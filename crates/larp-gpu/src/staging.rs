//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces are cut from arenas of [`ARENA`] bytes, and an arena
//! is cut from again once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). An arena made by a thread that another
//! thread's arena overtook meanwhile is a spare. Idle spares go back
//! after the load ([`Staging::trim`]).
//!
//! What the users keep for it: a later copy holds later bytes whichever
//! threads make them. The fed heap reads a piece's bytes and queues its copy
//! in one section of its lock, the cut included. The buffer objects' uploads
//! keep that order per copy (`crate::shadow`'s `owned_upload`) and write a
//! piece between the cut and the queueing with the lock let go: a piece is
//! its cutter's alone until it is queued, and an arena that a piece waits in
//! is not cut from again ([`Staging::cut`]) nor let go ([`Staging::trim`]).

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
pub(crate) const ARENA_PIECE_MOST: u64 = 4 << 20;
const IDLE_MS: u64 = 5_000;

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: UploadBuffer,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// The upload buffer a [`Piece`] is cut from. A buffer of its own is
/// owned. An arena's is the arena's, borrowed with no reference of its
/// own: every use of a piece (its bytes written, its copy recorded) ends
/// before the submission that takes it has finished, and an arena is let
/// go ([`Staging::trim`]) only once nothing waits in it and the highest
/// submission that took a piece of it has finished, the same gate behind
/// which its bytes are written again. A borrowed one that lives on past
/// that is not used.
pub(crate) struct UploadBuffer {
    buffer: std::mem::ManuallyDrop<ID3D12Resource>,
    owned: bool,
}

impl UploadBuffer {
    fn owned(buffer: ID3D12Resource) -> UploadBuffer {
        UploadBuffer { buffer: std::mem::ManuallyDrop::new(buffer), owned: true }
    }

    fn borrowed(buffer: &ID3D12Resource) -> UploadBuffer {
        // SAFETY: the same interface pointer with no reference taken, never
        // released (`owned` is false; above).
        UploadBuffer { buffer: unsafe { std::mem::transmute_copy(buffer) }, owned: false }
    }

    /// The buffer of its own, for the caller to retire; none for an
    /// arena's.
    pub(crate) fn into_owned(self) -> Option<ID3D12Resource> {
        let mut this = std::mem::ManuallyDrop::new(self);
        // SAFETY: taken once, from a value that is not dropped.
        this.owned.then(|| unsafe { std::mem::ManuallyDrop::take(&mut this.buffer) })
    }
}

impl std::ops::Deref for UploadBuffer {
    type Target = ID3D12Resource;

    fn deref(&self) -> &ID3D12Resource {
        &self.buffer
    }
}

impl Clone for UploadBuffer {
    fn clone(&self) -> UploadBuffer {
        if self.owned { UploadBuffer::owned((*self.buffer).clone()) } else { UploadBuffer::borrowed(&self.buffer) }
    }
}

impl PartialEq for UploadBuffer {
    fn eq(&self, other: &UploadBuffer) -> bool {
        *self.buffer == *other.buffer
    }
}

impl Drop for UploadBuffer {
    fn drop(&mut self) {
        if self.owned {
            // SAFETY: dropped once, here.
            unsafe { std::mem::ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

/// One arena of upload memory.
struct Arena {
    buffer: ID3D12Resource,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it is used again
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= IDLE_MS
    }
}

/// A user's arenas.
pub(crate) struct Staging {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock), or a piece by the
// thread that cut it until it is queued; D3D12 objects are free-threaded.
unsafe impl Send for Staging {}

impl Staging {
    /// No arenas yet.
    pub(crate) const fn new() -> Staging {
        Staging { arenas: Vec::new(), current: None }
    }

    /// The bytes a cut for `len` bytes holds: pieces lie on 16-byte bounds
    /// ([`Staging::cut_current`]), so a copy of `len` bytes has a pad of
    /// [`Staging::piece`]`(len) - len` bytes in its piece.
    pub(crate) fn piece(len: u64) -> u64 {
        len.max(1).next_multiple_of(16)
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let want = |own| Want { len, own };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = Self::piece(len);
        if !self.has_room(piece) {
            let finished = crate::host::finished();
            let free = self
                .arenas
                .iter()
                .position(|a| a.as_ref().is_some_and(|a| a.usage.reusable(finished)));
            if let Some(i) = free {
                self.arenas[i].as_mut().unwrap().used = 0;
                self.current = Some(i);
            } else if let Some((i, _)) = self
                .arenas
                .iter()
                .enumerate()
                .filter_map(|(i, slot)| {
                    let a = slot.as_ref()?;
                    Some((i, ARENA.checked_sub(a.used)?.checked_sub(piece)?))
                })
                .min_by_key(|&(_, slack)| slack)
            {
                // Append only to virgin bytes past `a.used`; never rewind an
                // in-flight arena while queued or in-flight copies read its prefix.
                self.current = Some(i);
            } else {
                return Err(want(false));
            }
        }
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            return Ok(Piece { buffer: UploadBuffer::owned(made.buffer), offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let arena = Some(Arena { buffer: made.buffer, data: made.data, used: 0, usage: Usage::default() });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = Self::piece(len);
        if !self.has_room(piece) {
            self.current = Some(i);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| self.arenas[i].as_ref().unwrap().used + piece <= ARENA)
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.used;
        a.used += piece;
        a.usage.waiting += 1;
        a.usage.idle_since = None;
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: UploadBuffer::borrowed(&a.buffer), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }

    /// A piece cut from arena `arena` (a [`Piece`]'s) is taken by
    /// submission `number`: the arena is used again once that one has
    /// finished. Nothing for a buffer of its own.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let usage = &mut self.arenas[i].as_mut().unwrap().usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
        }
    }

    /// Takes spare arenas no upload has used for a while. Keep the current
    /// arena ready for the next cut. The caller drops the returned buffers
    /// outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<ID3D12Resource> {
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) != self.current && slot.as_mut().is_some_and(|a| a.usage.expired(finished, now)) {
                released.push(slot.take().unwrap().buffer);
            }
        }
        released
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
}

impl Want {
    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let host = host()?;
        let bytes = if self.own { self.len } else { ARENA };
        let (buffer, data) = host.upload_buffer(bytes)?;
        Some(Made { buffer, data, own: self.own, len: bytes })
    }

    /// [`Want::make`], and where an arena cannot be made, a buffer of the
    /// piece's own size: what a close's bytes must reach the copy through
    /// (without one the copy keeps stale bytes).
    pub(crate) fn make_for_close(self) -> Option<Made> {
        if self.own {
            return self.make();
        }
        let len = self.len;
        self.make().or_else(|| Want { len, own: true }.make())
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
}

