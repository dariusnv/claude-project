//! Skipping the title's intro movie: the `skip_intro` option (on by
//! default). The title's own Bink DLL stays loaded and opens every movie as
//! before, but the intro is put on its last frame before its first one is
//! shown and no frame of it is decoded, so the title's own end-of-movie
//! check ends it at once and the start screen follows. The title opens its
//! movies from memory, so no name reaches the DLL: the intro is told by its
//! size and length ([`INTRO`]), which no other movie of the game's archives
//! has. No other movie is touched, and no file.
//!
//! Only the exports a player loop calls on an open movie are wrapped; they
//! all take the movie first and at most three integer or pointer arguments,
//! so a wrapper passes all four argument registers on unchanged. Opening,
//! frame buffers, sound and the decoding threads go straight to the DLL.
//!
//! From larpcity/larp's `crates/larp-hle/src/modules/bink.rs` (eaf0d1c26,
//! `LARP_SKIP_INTRO`), written by C-GDev (VIctory fork PR 613, the idea from
//! XCL PR #1053) as carried in lobomfz/VIctory-xmem. Here: the intro only,
//! as an F10 option in place of its switches, and one skipped movie at a
//! time in place of its table of movies.

use std::sync::atomic::{AtomicUsize, Ordering};

use larp_loader::{ImportResolver, Provenance, Resolution};
use larp_pe::ImportSymbol;

/// The intro's width, height and frame count (a 15 s movie at 30 frames a
/// second); the title's other movies are smaller.
const INTRO: (u32, u32, u32) = (3840, 2160, 450);

/// The start of the player's movie structure (`HBINK` points at it).
#[repr(C)]
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    /// The frame shown now, from 1.
    frame_num: u32,
    last_frame_num: u32,
}

/// The wrapped exports, in the order of [`WRAPPERS`].
const NAMES: [&str; 8] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
];
const CLOSE: usize = 0;

type Export = extern "system" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 8] =
    [close, wait, should_skip, do_frame, do_frame_async_multi, do_frame_async_wait, next_frame, goto];

/// The DLL's own address of each wrapped export (0 until bound).
static ORIGINALS: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
/// The intro being skipped (0 none).
static SKIPPED: AtomicUsize = AtomicUsize::new(0);

/// Calls the DLL's own export `i`.
fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

/// Whether `movie` is the intro being skipped; the intro is (kept) on its
/// last frame.
fn skipped(movie: *mut Movie) -> bool {
    let handle = movie as usize;
    if handle == 0 {
        return false;
    }
    if SKIPPED.load(Ordering::Relaxed) != handle {
        // SAFETY: the title passes the handle the DLL opened; it points at
        // the movie structure, which starts with `Movie`.
        let m = unsafe { &*movie };
        if (m.width, m.height, m.frames) != INTRO || !crate::settings::skip_intro() {
            return false;
        }
        SKIPPED.store(handle, Ordering::Relaxed);
    }
    // SAFETY: as above; the title reads these fields, and the DLL does not
    // run for this movie any more (except to close it).
    unsafe {
        let frames = (*movie).frames;
        (*movie).frame_num = frames;
        (*movie).last_frame_num = frames;
    }
    true
}

extern "system" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let handle = movie as usize;
    let _ = SKIPPED.compare_exchange(handle, 0, Ordering::Relaxed, Ordering::Relaxed);
    forward(CLOSE, movie, a, b, c)
}

/// Generates the wrapper of export `$i` (in [`NAMES`]): it answers
/// `$skipped` for the intro and calls the DLL for any other movie.
macro_rules! wrapper {
    ($name:ident, $i:literal, $skipped:expr) => {
        extern "system" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            if skipped(movie) {
                return $skipped;
            }
            forward($i, movie, a, b, c)
        }
    };
}

// No waiting for the frame's time; nothing to skip; decoding done at once
// (a started asynchronous decode is reported started and finished); no
// advancing or seeking off the last frame.
wrapper!(wait, 1, 0);
wrapper!(should_skip, 2, 0);
wrapper!(do_frame, 3, 0);
wrapper!(do_frame_async_multi, 4, 1);
wrapper!(do_frame_async_wait, 5, 1);
wrapper!(next_frame, 6, 0);
wrapper!(goto, 7, 0);

/// Resolves through `inner`, binding the title's Bink exports listed in
/// [`NAMES`] to the wrappers above (one Bink DLL: a second keeps its own).
pub struct SkipIntro<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipIntro<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let found = self.inner.resolve(dll, symbol);
        let (Resolution::Found { address, provenance: Provenance::Title }, ImportSymbol::Name { name, .. }) =
            (found, symbol)
        else {
            return found;
        };
        if !dll.get(..4).is_some_and(|start| start.eq_ignore_ascii_case("bink")) {
            return found;
        }
        let Some(i) = NAMES.iter().position(|n| n == name) else {
            return found;
        };
        let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
        if first.is_err_and(|bound| bound != address) {
            return found;
        }
        Resolution::Found { address: WRAPPERS[i] as usize, provenance: Provenance::Title }
    }
}
