//! Every pipeline the title creates, kept on disk as the title described
//! it with the containers of its shaders, so that the next start can make
//! the host pipeline of each before the title creates it (`make::listed`).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 in its first seconds, before its menu (54,474 vertex and
//! pixel pipelines, its 2,682 compute, 2,829 with a mesh stage), and some
//! 23,500 after the start is pressed, about 23 s before its world's first
//! frame (21,984 of them with a mesh stage: the world's materials); tens
//! more in minutes of play. It never says which of
//! them a place in the world draws with: its own are precompiled, so it
//! creates every permutation and binds what it needs. Compiled anew the
//! second batch takes minutes (3.5 of them on 32 threads) and
//! the title gives it 23 seconds; with this list they are compiled while
//! the menu shows.
//!
//! A record is one creation: its shaders by stage and container hash, then
//! the subobjects of its stream that the graphics state reads
//! (`GraphicsState::read`), as the title passed them, with an input
//! layout's elements and names written out in place of its pointers. A
//! record replayed goes through the same reading as the title's call, so
//! the list outlives a change to how those subobjects are read, and a
//! change to the translator. A subobject type the reading newly takes is
//! not in the records written before: the runs after such a change list
//! those creations again, and the files are then to be deleted for a run
//! to write anew.
//!
//! Three files beside the pipelines' blobs. [`FILE`]: [`TAG`], then each record
//! behind its length. [`SHADERS_FILE`]: the containers the records name.
//! [`QUADS_FILE`]: the keys of the pipelines a draw asked a quad mask
//! variant of, which the title says only at the draw ([`note_quad`]). A
//! run appends what the files lack; creations are told apart by the key a
//! title pipeline has across runs (`make::key_of`: the title's bytes can
//! differ in their padding). The creating thread only puts its record
//! aside ([`note`]); the files are read and written by whoever saves
//! ([`save`]: the blobs' writer, and the end). A run's first save scans the files
//! and works out every record's key, on the saving thread. A file's
//! reading ends at the first record that does not read (one a kill cut
//! short), and the next append writes over it.

use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, TryLockError};

use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::GraphicsState;

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"VICPSOS1";
/// The containers of the listed creations' shaders, each behind its length.
const SHADERS_FILE: &str = "created-shaders.bin";
const SHADERS_TAG: &[u8; 8] = b"VICPSHD1";
const CATALOG_BUFFER_CAPACITY: usize = 64 * 1024;
/// The keys of the pipelines a draw asked a quad mask variant of, a line each.
const QUADS_FILE: &str = "quad-pipelines.txt";
/// The keys of the graphics pipelines a draw actually used, a line each.
const DRAWN_FILE: &str = "drawn-pipelines.txt";

/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

/// The input layout's subobject type: the one whose data is pointers.
const INPUT_LAYOUT: u32 = 12;

/// One creation, taken down while the title's description is read.
pub(crate) struct Record {
    /// Per shader: its stage's number, then its container hash.
    shaders: Vec<u8>,
    count: u8,
    /// The subobjects of a stream, each as its type, its length and its
    /// data; `None` for a description that is no stream.
    state: Option<Vec<u8>>,
}

impl Record {
    pub(crate) fn new(stream: bool) -> Record {
        Record { shaders: Vec::new(), count: 0, state: stream.then(Vec::new) }
    }

    pub(crate) fn shader(&mut self, s: &Shader) {
        let (Some(stage), Ok(hash)) = (STAGES.iter().position(|&n| n == s.stage), u64::from_str_radix(&s.hash, 16))
        else {
            return;
        };
        self.shaders.push(stage as u8);
        self.shaders.extend_from_slice(&hash.to_le_bytes());
        self.count += 1;
    }

    /// Takes down a subobject the graphics state read.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`, `size` bytes long.
    pub(crate) unsafe fn subobject(&mut self, kind: u32, at: *const u8, size: usize) {
        let Some(state) = &mut self.state else { return };
        let mut data = Vec::new();
        if kind == INPUT_LAYOUT {
            // SAFETY: an input layout's description lies at +8; its
            // elements and their names are the title's, alive for the call.
            unsafe {
                let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                if layout.pInputElementDescs.is_null() {
                    return;
                }
                let elements = std::slice::from_raw_parts(layout.pInputElementDescs, layout.NumElements as usize);
                data.extend_from_slice(&layout.NumElements.to_le_bytes());
                for e in elements {
                    let name = CStr::from_ptr(e.SemanticName.0.cast()).to_bytes();
                    data.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    data.extend_from_slice(name);
                    for field in [
                        e.SemanticIndex,
                        e.Format.0 as u32,
                        e.InputSlot,
                        e.AlignedByteOffset,
                        e.InputSlotClass.0 as u32,
                        e.InstanceDataStepRate,
                    ] {
                        data.extend_from_slice(&field.to_le_bytes());
                    }
                }
            }
        } else {
            // SAFETY: the caller's subobject; its data begins at +4.
            data.extend_from_slice(unsafe { std::slice::from_raw_parts(at.add(4), size.saturating_sub(4)) });
        }
        state.extend_from_slice(&kind.to_le_bytes());
        state.extend_from_slice(&(data.len() as u32).to_le_bytes());
        state.extend_from_slice(&data);
    }

    fn body(&self) -> Vec<u8> {
        let mut body = vec![self.count];
        body.extend_from_slice(&self.shaders);
        body.push(u8::from(self.state.is_some()));
        body.extend_from_slice(self.state.as_deref().unwrap_or_default());
        body
    }
}

/// This run's creations: their keys and their shaders' hashes, and what
/// of them is not looked up in the files yet (records by key, containers
/// by hash); and the pipelines a draw asked a quad mask variant of.
#[derive(Default)]
struct Noted {
    keys: HashSet<String>,
    fresh: Vec<(String, Vec<u8>)>,
    shaders: HashSet<String>,
    fresh_shaders: Vec<Arc<Shader>>,
    quads: HashSet<String>,
    fresh_quads: Vec<String>,
    drawn: HashSet<String>,
    fresh_drawn: Vec<String>,
}

impl Noted {
    fn note(&mut self, key: &str, record: &Record, shaders: &[Arc<Shader>]) {
        if self.keys.insert(key.to_owned()) {
            self.fresh.push((key.to_owned(), record.body()));
            for shader in shaders {
                if self.shaders.insert(shader.hash.clone()) {
                    self.fresh_shaders.push(Arc::clone(shader));
                }
            }
        }
    }
}

static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

/// The title created the pipeline with `key`, described by `record`, of
/// `shaders`: put aside for the next save, with the containers of its
/// shaders, if this run has not seen the key. Nothing is kept without a
/// cache folder.
pub(crate) fn note(key: &str, record: &Record, shaders: &[Arc<Shader>]) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    noted.get_or_insert_with(Noted::default).note(key, record, shaders);
}

/// A draw asked for the quad mask variant of the pipeline with `key`.
pub(crate) fn note_quad(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.quads.insert(key.to_owned()) {
        noted.fresh_quads.push(key.to_owned());
    }
}

/// A draw asked for the graphics pipeline with `key` (called at most once per
/// pipeline per run from `make::ready`).
pub(crate) fn note_drawn(key: &str) {
    if super::blobs::dir().is_none() {
        return;
    }
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Noted::default);
    if noted.drawn.insert(key.to_owned()) {
        noted.fresh_drawn.push(key.to_owned());
    }
}

/// Whether anything waits for a save.
pub(crate) fn waiting() -> bool {
    NOTED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|n| {
            !n.fresh.is_empty()
                || !n.fresh_shaders.is_empty()
                || !n.fresh_quads.is_empty()
                || !n.fresh_drawn.is_empty()
        })
}

/// The files as the saves of this run know them: the keys of the list's
/// records, the hashes of the stored containers, each file's length up to
/// its last whole record, the pipelines with a quad mask variant, and the
/// graphics pipelines draws asked for.
struct Disk {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    quads: HashSet<String>,
    drawn: HashSet<String>,
    drawn_whole: u64,
    /// Seeded ([`Disk::seeded`]) and not yet checked against the files by
    /// a save ([`Disk::still_seeded`]): the content fingerprints as the seed read them.
    seed: Option<SeedFingerprints>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);

/// A catalog file as it was read, to tell later whether it still holds the
/// exact same bytes without re-parsing its records: missing, or its length
/// and BLAKE3 content hash ([`read_fingerprinted`]). Using a content digest
/// instead of filesystem metadata avoids timestamp-resolution and delayed-
/// write-time holes (such as FAT's 2 s granularity or same-length in-place
/// overwrites with an unchanged mtime).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FileFingerprint {
    Missing,
    Present { len: u64, hash: blake3::Hash },
}

impl FileFingerprint {
    /// Whether the file at `path` still matches `self` and ends at `whole`
    /// (no torn trailing bytes). Checks length before streaming the digest so
    /// grown, truncated, missing, or torn files reject without hashing.
    fn matches_at(self, path: &Path, whole: u64) -> bool {
        match self {
            Self::Missing => {
                whole == 0 && matches!(File::open(path), Err(error) if error.kind() == io::ErrorKind::NotFound)
            }
            Self::Present { len, hash } => {
                if len != whole {
                    return false;
                }
                let Ok(file) = File::open(path) else { return false };
                if file.metadata().ok().map(|meta| meta.len()) != Some(len) {
                    return false;
                }
                let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
                let mut hasher = blake3::Hasher::new();
                let mut read_len = 0u64;
                loop {
                    let chunk = match reader.fill_buf() {
                        Ok([]) => break,
                        Ok(chunk) => chunk,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => return false,
                    };
                    let n = chunk.len();
                    read_len = read_len.saturating_add(n as u64);
                    if read_len > len {
                        return false;
                    }
                    hasher.update(chunk);
                    reader.consume(n);
                }
                read_len == len && hasher.finalize() == hash
            }
        }
    }
}

/// Content fingerprints of the list and shader store as the listed thread
/// read them ([`read_listed`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SeedFingerprints {
    list: FileFingerprint,
    shaders: FileFingerprint,
}

impl Default for SeedFingerprints {
    fn default() -> Self {
        Self { list: FileFingerprint::Missing, shaders: FileFingerprint::Missing }
    }
}

/// The file's bytes and its content fingerprint from one open file: empty and
/// [`FileFingerprint::Missing`] for a missing file, any other error returned.
fn read_fingerprinted(path: &Path) -> io::Result<(Vec<u8>, FileFingerprint)> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((Vec::new(), FileFingerprint::Missing)),
        Err(error) => return Err(error),
    };
    let cap = file.metadata().ok().and_then(|meta| usize::try_from(meta.len()).ok()).unwrap_or(0);
    let mut bytes = Vec::with_capacity(cap);
    file.read_to_end(&mut bytes)?;
    let fingerprint = FileFingerprint::Present { len: bytes.len() as u64, hash: blake3::hash(&bytes) };
    Ok((bytes, fingerprint))
}

impl Disk {
    fn read(dir: &Path) -> io::Result<Self> {
        let bytes = list_bytes_in(dir)?;
        let mut keys = HashSet::new();
        let mut states = GraphicsStates::default();
        let whole = visit_listed(&bytes, |record| {
            keys.insert(record.key_cached(&mut states));
        });
        drop(states);
        drop(bytes);
        let (shaders, shaders_whole) = shader_index(&dir.join(SHADERS_FILE))?;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: read_key_file(dir, QUADS_FILE),
            // Index drawn keys on their first save, independently of the shader catalog.
            drawn: HashSet::new(),
            drawn_whole: 0,
            seed: None,
        })
    }

    /// Whether the list and the shader store still hold the exact bytes a seed
    /// read ([`Disk::seeded`]) and end at their last whole record (no torn
    /// record follows). Replaced or rewritten since (even with equal length
    /// and unchanged timestamp), appended to by another larp instance sharing
    /// the cache folder, or unreadable: changed. True for an index not seeded,
    /// or checked already.
    fn still_seeded(&self, dir: &Path) -> bool {
        let Some(seed) = self.seed else { return true };
        seed.list.matches_at(&dir.join(FILE), self.whole)
            && seed.shaders.matches_at(&dir.join(SHADERS_FILE), self.shaders_whole)
    }

    fn append_drawn(&mut self, path: &Path, pending: &mut Vec<String>) -> io::Result<()> {
        let mut file = OpenOptions::new().create(true).append(true).open(path)?;
        // A failed write can leave whole keys before a torn one. Re-index on the
        // first nonempty file or a changed length. Normal saves reuse the index.
        if file.metadata()?.len() != self.drawn_whole {
            let bytes = std::fs::read(path)?;
            let (keys, whole) = drawn_index(&bytes);
            let mut end = whole as u64;
            if whole != bytes.len() {
                // Windows append handles cannot truncate. Refuse to trim a file
                // that changed while we were reading it.
                let repair = OpenOptions::new().write(true).open(path)?;
                if repair.metadata()?.len() != bytes.len() as u64 {
                    return Err(io::Error::other("drawn pipeline history changed during recovery"));
                }
                repair.set_len(end)?;
            } else if !bytes.is_empty() && !bytes.ends_with(b"\n") {
                file.write_all(b"\n")?;
                end += 1;
            }
            self.drawn = keys;
            self.drawn_whole = end;
        }
        pending.retain(|key| !self.drawn.contains(key));
        let batch: String = pending.iter().map(|key| format!("{key}\n")).collect();
        file.write_all(batch.as_bytes())?;
        self.drawn_whole += batch.len() as u64;
        Ok(())
    }

    /// The files as [`Disk::read`] would know them, from what the listed
    /// thread read of them already (`make::listed`): the list's keys and
    /// boundary, the stored containers' hashes and boundary. The quad mask
    /// file is read here; an error other than a missing file is returned, so
    /// that the first save reads everything itself.
    ///
    /// The boundaries are those of the files when the listed thread read
    /// them at the start, not when the first save runs. A save writes at its
    /// boundary (`open_at`, `set_len`) and leaves out what the index holds,
    /// so the first save checks the files against what the listed thread
    /// read ([`Disk::still_seeded`]) and reads them again if either changed:
    /// records another larp instance sharing the cache folder appended since
    /// the start are kept, and a file replaced since is indexed anew, as
    /// without a seed. Two instances writing one cache folder at once can
    /// still lose each other's appends after that, as they could before
    /// seeding.
    fn seeded(dir: &Path, read: ListedRead) -> io::Result<Self> {
        let ListedRead { keys, whole, shaders, shaders_whole, fingerprints } = read;
        Ok(Self {
            keys,
            whole,
            shaders,
            shaders_whole,
            quads: try_read_key_file(dir, QUADS_FILE)?,
            // As in `Disk::read`: the first save indexes the drawn keys,
            // and repairs a torn drawn file then (#1313).
            drawn: HashSet::new(),
            drawn_whole: 0,
            seed: Some(fingerprints),
        })
    }
}

/// Hands the first save what the listed thread read of the files
/// (`make::listed`), so that the blobs' writer does not read and key them
/// again. Only into an empty index: one a save read already is newer, and
/// one being read (the lock taken) is left to that reading. Without a cache
/// folder, or if a key file does not read, nothing is seeded and the first
/// save reads the files as before. Seeding takes the files' boundaries at
/// the start rather than at the first save ([`Disk::seeded`] on what that
/// means, and how the first save checks them).
pub(crate) fn seed(read: ListedRead) -> bool {
    let Some(dir) = super::blobs::dir() else { return false };
    seed_into(&DISK, dir, read)
}

fn seed_into(disk: &Mutex<Option<Disk>>, dir: &Path, read: ListedRead) -> bool {
    let mut guard = match disk.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return false,
    };
    if guard.is_some() {
        return false;
    }
    match Disk::seeded(dir, read) {
        Ok(seeded) => {
            *guard = Some(seeded);
            true
        }
        Err(_) => false,
    }
}

fn open_at(path: &Path, whole: u64) -> io::Result<File> {
    let mut file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    file.set_len(whole)?;
    file.seek(SeekFrom::Start(whole))?;
    Ok(file)
}

fn buffered_writer<W: Write>(file: W) -> BufWriter<W> {
    BufWriter::with_capacity(CATALOG_BUFFER_CAPACITY, file)
}

/// Writes `bodies`, each behind its length, at `whole` of the file at
/// `path` (behind `tag` in a new file); the file's length then.
fn append<'a>(path: &Path, whole: u64, tag: &[u8; 8], bodies: impl Iterator<Item = &'a [u8]>) -> io::Result<u64> {
    let mut out = buffered_writer(open_at(path, whole)?);
    let end = write_records(&mut out, whole, tag, bodies).and_then(|end| {
        out.flush()?;
        Ok(end)
    });
    // Discard any unwritten buffer after an error. The next append starts
    // at the last synced boundary and rewrites the batch from there.
    let (file, _) = out.into_parts();
    let end = end?;
    file.sync_data()?;
    Ok(end)
}

fn write_records<'a>(
    out: &mut impl Write,
    mut whole: u64,
    tag: &[u8; 8],
    bodies: impl Iterator<Item = &'a [u8]>,
) -> io::Result<u64> {
    if whole == 0 {
        out.write_all(tag)?;
        whole = tag.len() as u64;
    }
    for body in bodies {
        let len = u32::try_from(body.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "pipeline catalog record exceeds u32 length"))?;
        out.write_all(&len.to_le_bytes())?;
        out.write_all(body)?;
        whole += 4 + u64::from(len);
    }
    Ok(whole)
}

fn append_shaders(path: &Path, whole: u64, shaders: &[Arc<Shader>]) -> io::Result<u64> {
    append(path, whole, SHADERS_TAG, shaders.iter().map(|shader| shader.container.as_slice()))
}

/// Appends what was put aside and the files lack: the containers first,
/// so that the list names no shader the store has not. How many creations
/// it wrote and how many the list holds then; `None` with no cache folder
/// or nothing put aside. What a failed write leaves unwritten is put aside
/// again.
pub(crate) fn save() -> Option<io::Result<(usize, usize)>> {
    let dir = super::blobs::dir()?;
    // Held over the writes: one save at a time.
    let mut disk = DISK.lock().unwrap_or_else(|e| e.into_inner());
    save_to(dir, &mut disk, &NOTED, append_shaders)
}

fn save_to(
    dir: &Path,
    disk: &mut Option<Disk>,
    noted: &Mutex<Option<Noted>>,
    append_shaders: impl FnOnce(&Path, u64, &[Arc<Shader>]) -> io::Result<u64>,
) -> Option<io::Result<(usize, usize)>> {
    let (fresh, fresh_shaders, fresh_quads, fresh_drawn) = {
        let mut noted = noted.lock().unwrap_or_else(|e| e.into_inner());
        let noted = noted.as_mut()?;
        (
            std::mem::take(&mut noted.fresh),
            std::mem::take(&mut noted.fresh_shaders),
            std::mem::take(&mut noted.fresh_quads),
            std::mem::take(&mut noted.fresh_drawn),
        )
    };
    if fresh.is_empty() && fresh_shaders.is_empty() && fresh_quads.is_empty() && fresh_drawn.is_empty() {
        return None;
    }
    let put_back = |new_shaders, new, new_quads: Vec<String>, new_drawn: Vec<String>| {
        if let Some(noted) = noted.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            noted.fresh_shaders.extend::<Vec<_>>(new_shaders);
            noted.fresh.extend::<Vec<_>>(new);
            noted.fresh_quads.extend(new_quads);
            noted.fresh_drawn.extend(new_drawn);
        }
    };
    // A seed's boundaries and hashes are the files' at the start: read the
    // files instead if they changed since, rather than cut what another
    // instance appended off at them, or leave out what a replaced file no
    // longer holds ([`Disk::seeded`]).
    if disk.as_ref().is_some_and(|seeded| !seeded.still_seeded(dir)) {
        *disk = None;
    }
    if let Some(seeded) = disk.as_mut() {
        seeded.seed = None;
    }
    let disk = match disk {
        Some(disk) => disk,
        slot => match Disk::read(dir) {
            Ok(index) => slot.insert(index),
            Err(error) => {
                put_back(fresh_shaders, fresh, fresh_quads, fresh_drawn);
                return Some(Err(error));
            }
        },
    };
    let new_shaders: Vec<_> = fresh_shaders.into_iter().filter(|s| !disk.shaders.contains(&s.hash)).collect();
    let new: Vec<_> = fresh.into_iter().filter(|(key, _)| !disk.keys.contains(key)).collect();
    let new_quads: Vec<_> = fresh_quads.into_iter().filter(|key| !disk.quads.contains(key)).collect();
    let mut new_drawn = fresh_drawn;
    if !new_shaders.is_empty() {
        match append_shaders(&dir.join(SHADERS_FILE), disk.shaders_whole, &new_shaders) {
            Ok(whole) => {
                disk.shaders_whole = whole;
                disk.shaders.extend(new_shaders.iter().map(|s| s.hash.clone()));
            }
            Err(e) => {
                put_back(new_shaders, new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if !new.is_empty() {
        match append(&dir.join(FILE), disk.whole, TAG, new.iter().map(|(_, body)| body.as_slice())) {
            Ok(whole) => disk.whole = whole,
            Err(e) => {
                put_back(Vec::new(), new, new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    let count = new.len();
    disk.keys.extend(new.into_iter().map(|(key, _)| key));
    if !new_quads.is_empty() {
        match append_quads(&dir.join(QUADS_FILE), &new_quads) {
            Ok(()) => disk.quads.extend(new_quads),
            Err(e) => {
                put_back(Vec::new(), Vec::new(), new_quads, new_drawn);
                return Some(Err(e));
            }
        }
    }
    if new_drawn.iter().any(|key| !disk.drawn.contains(key)) {
        if let Err(e) = disk.append_drawn(&dir.join(DRAWN_FILE), &mut new_drawn) {
            put_back(Vec::new(), Vec::new(), Vec::new(), new_drawn);
            return Some(Err(e));
        }
        disk.drawn.extend(new_drawn);
    }
    Some(Ok((count, disk.keys.len())))
}

fn append_quads(path: &Path, keys: &[String]) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).read(true).append(true).open(path)?;
    let mut batch = String::new();
    // Check the file on every append. A failed write since Disk::read
    // may have left the last key without its newline.
    if file.metadata()?.len() != 0 {
        file.seek(SeekFrom::End(-1))?;
        let mut last = [0];
        file.read_exact(&mut last)?;
        if last != *b"\n" {
            batch.push('\n');
        }
    }
    for key in keys {
        batch.push_str(key);
        batch.push('\n');
    }
    file.write_all(batch.as_bytes())
}

fn read_complete(input: &mut impl Read, bytes: &mut [u8]) -> io::Result<bool> {
    match input.read_exact(bytes) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
        Err(error) => Err(error),
    }
}

/// Hash the saved containers in place in the read buffer. Only complete
/// records advance the append boundary, even when a length was torn.
fn shader_index(path: &Path) -> io::Result<(HashSet<String>, u64)> {
    let mut shaders = HashSet::new();
    let file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok((shaders, 0)),
        Err(error) => return Err(error),
    };
    let mut reader = BufReader::with_capacity(CATALOG_BUFFER_CAPACITY, file);
    let mut tag = [0; SHADERS_TAG.len()];
    if !read_complete(&mut reader, &mut tag)? || &tag != SHADERS_TAG {
        return Ok((shaders, 0));
    }
    let mut whole = SHADERS_TAG.len() as u64;
    let mut length = [0; 4];
    while read_complete(&mut reader, &mut length)? {
        let len = u32::from_le_bytes(length);
        let mut left = len as usize;
        let mut hash = blake3::Hasher::new();
        while left > 0 {
            let bytes = reader.fill_buf()?;
            let count = left.min(bytes.len());
            if count == 0 {
                return Ok((shaders, whole));
            }
            hash.update(&bytes[..count]);
            reader.consume(count);
            left -= count;
        }
        shaders.insert(hash.finalize().to_hex()[..16].to_owned());
        whole += 4 + u64::from(len);
    }
    Ok((shaders, whole))
}

/// Collects complete container record slices without hashing yet, returning the append boundary.
fn collect_shader_slices<'a>(bytes: &'a [u8]) -> (Vec<&'a [u8]>, u64) {
    if !bytes.starts_with(SHADERS_TAG) {
        return (Vec::new(), 0);
    }
    let mut at = Reader(&bytes[SHADERS_TAG.len()..]);
    let mut whole = SHADERS_TAG.len();
    let mut records = Vec::new();
    while let Some(container) = at.u32().and_then(|len| at.bytes(len as usize)) {
        whole += 4 + container.len();
        records.push(container);
    }
    (records, whole as u64)
}

/// The file's bytes; none for a missing file, any other error returned.
fn read_or_empty(path: &Path) -> io::Result<Vec<u8>> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(bytes),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(error) => Err(error),
    }
}

/// The list of saved creations: empty without a file; an error other than a
/// missing file is returned.
fn list_bytes_in(dir: &Path) -> io::Result<Vec<u8>> {
    read_or_empty(&dir.join(FILE))
}

/// First 8 bytes of a BLAKE3 digest as big-endian `u64`, matching the 16
/// lowercase hex digits of `Shader::hash` without heap allocation.
fn short_hash(full: blake3::Hash) -> u64 {
    let bytes = full.as_bytes();
    u64::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]])
}

/// Lowercase 16-digit hex representation of a `u64` hash on the stack.
fn hex_u64(v: u64) -> [u8; 16] {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = [0u8; 16];
    for (i, byte) in v.to_be_bytes().into_iter().enumerate() {
        out[i * 2] = HEX[usize::from(byte >> 4)];
        out[i * 2 + 1] = HEX[usize::from(byte & 0x0f)];
    }
    out
}

/// The listed thread owns this index. Many recipes name the same shader: a
/// repeat should neither hash its bytes again nor contend with live creations.
pub(crate) struct ListedShaders<'a>(HashMap<u64, (blake3::Hash, &'a [u8], Option<Arc<Shader>>)>);

impl<'a> ListedShaders<'a> {
    /// The index, and the file's length up to its last whole record: the
    /// same keys and boundary as `shader_index` reads.
    pub(crate) fn new(bytes: &'a [u8]) -> (Self, u64) {
        Self::new_with_threads(
            bytes,
            8,
        )
    }

    fn new_with_threads(bytes: &'a [u8], max_threads: usize) -> (Self, u64) {
        let (records, whole) = collect_shader_slices(bytes);
        if records.is_empty() {
            return (Self(HashMap::new()), whole);
        }
        let threads = max_threads.min(records.len() / 64).max(1);
        let mut entries = HashMap::with_capacity(records.len());
        if threads <= 1 || bytes.len() < 256 * 1024 {
            for container in records {
                let full = blake3::hash(container);
                entries.insert(short_hash(full), (full, container, None));
            }
            return (Self(entries), whole);
        }
        let chunk_size = (records.len() / (threads * 4)).clamp(16, 256);
        let chunks: Vec<&[&'a [u8]]> = records.chunks(chunk_size).collect();
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<Mutex<Option<Vec<(u64, blake3::Hash)>>>> =
            (0..chunks.len()).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| loop {
                    let idx = next_chunk.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&chunk) = chunks.get(idx) else { break };
                    let mut hashed = Vec::with_capacity(chunk.len());
                    for &container in chunk {
                        let full = blake3::hash(container);
                        hashed.push((short_hash(full), full));
                    }
                    *results[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(hashed);
                });
            }
        });
        for (chunk, slot) in chunks.into_iter().zip(results) {
            let hashed = slot.into_inner().unwrap_or_else(|e| e.into_inner()).expect("all chunks hashed");
            for (&container, (short, full)) in chunk.iter().zip(hashed) {
                entries.insert(short, (full, container, None));
            }
        }
        (Self(entries), whole)
    }

    /// The hashes of the stored containers, as `shader_index` has them.
    pub(crate) fn hashes(&self) -> HashSet<String> {
        self.0.values().map(|(full, _, _)| full.to_hex()[..16].to_owned()).collect()
    }

    pub(crate) fn resolve(&mut self, stage: &'static str, short: u64) -> Option<Arc<Shader>> {
        let (full, bytes, held) = self.0.get_mut(&short)?;
        Some(held.get_or_insert_with(|| super::shader_hashed(stage, bytes, *full)).clone())
    }
}

/// Deduplicates identical raw graphics-state subobject slices across the
/// pipeline catalog into shared `Arc<GraphicsState>` instances paired with
/// their startup-scoped `GraphicsState::describe()` text. Both decoding and
/// formatting run once per distinct render state (~1.6k states across ~81k
/// graphics pipelines), `Pending` objects share the immutable state in memory,
/// and the temporary description strings are freed as soon as catalog loading
/// finishes (so cold-start unshared `GraphicsState`s never retain ~4 KiB each).
#[derive(Default)]
pub(crate) struct GraphicsStates<'a>(HashMap<&'a [u8], (Arc<GraphicsState>, String)>);

impl<'a> GraphicsStates<'a> {
    pub(crate) fn get(&mut self, raw: &'a [u8]) -> (Arc<GraphicsState>, &str) {
        let (state, described) = self.0.entry(raw).or_insert_with(|| {
            let built = decode_graphics_state(raw);
            let desc = built.describe();
            (Arc::new(built), desc)
        });
        (Arc::clone(state), described.as_str())
    }
}

/// Inline storage for a listed recipe's `(stage, short_hash)` pairs: avoids
/// heap allocation for all typical 1–4 stage pipelines while remaining
/// lossless for arbitrary stage counts.
#[derive(Clone)]
pub(crate) struct ShaderList {
    inline: [(&'static str, u64); 4],
    len: usize,
    overflow: Vec<(&'static str, u64)>,
}

impl ShaderList {
    const fn new() -> Self {
        Self { inline: [("", 0); 4], len: 0, overflow: Vec::new() }
    }

    fn push(&mut self, entry: (&'static str, u64)) {
        if self.overflow.is_empty() && self.len < self.inline.len() {
            self.inline[self.len] = entry;
            self.len += 1;
        } else {
            if self.overflow.is_empty() {
                self.overflow.extend_from_slice(&self.inline[..self.len]);
            }
            self.overflow.push(entry);
        }
    }

    pub(crate) fn as_slice(&self) -> &[(&'static str, u64)] {
        if self.overflow.is_empty() {
            &self.inline[..self.len]
        } else {
            self.overflow.as_slice()
        }
    }
}

/// The keys of the pipelines a draw of some run asked a quad mask variant
/// of.
pub(crate) fn quads() -> HashSet<String> {
    super::blobs::dir().map_or_else(HashSet::new, |dir| read_key_file(dir, QUADS_FILE))
}

/// The keys of the graphics pipelines draws of earlier runs asked for.
pub(crate) fn drawn() -> HashSet<String> {
    super::blobs::dir()
        .and_then(|dir| std::fs::read(dir.join(DRAWN_FILE)).ok())
        .map_or_else(HashSet::new, |bytes| drawn_index(&bytes).0)
}

/// make::key_of emits 32 hex digits. Only a short hex suffix is a torn key.
/// Preserve complete keys without LF and leave unfamiliar records intact.
fn drawn_index(bytes: &[u8]) -> (HashSet<String>, usize) {
    let start = bytes.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
    let tail = &bytes[start..];
    let partial = !tail.is_empty() && tail.len() < 32 && tail.iter().all(u8::is_ascii_hexdigit);
    let whole = if partial { start } else { bytes.len() };
    let keys = bytes[..whole]
        .split(|&b| b == b'\n')
        .filter_map(|line| std::str::from_utf8(line).ok())
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    (keys, whole)
}

fn read_key_file(dir: &Path, file: &str) -> HashSet<String> {
    try_read_key_file(dir, file).unwrap_or_default()
}

/// [`read_key_file`], with an error other than a missing file returned.
fn try_read_key_file(dir: &Path, file: &str) -> io::Result<HashSet<String>> {
    let listed = match std::fs::read_to_string(dir.join(file)) {
        Ok(listed) => listed,
        Err(error) if error.kind() == io::ErrorKind::NotFound => String::new(),
        Err(error) => return Err(error),
    };
    Ok(listed.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect())
}

/// One creation read back from the file, borrowing its raw subobject bytes
/// zero-copy from the catalog buffer.
pub(crate) struct Listed<'a> {
    /// Stage and container hash (first 8 bytes of BLAKE3 as big-endian `u64`).
    shaders: ShaderList,
    /// A stream's validated raw subobject bytes; `None` if it was no stream.
    state: Option<&'a [u8]>,
}

impl<'a> Listed<'a> {
    pub(crate) fn shaders(&self) -> &[(&'static str, u64)] {
        self.shaders.as_slice()
    }

    /// The graphics state the title's call made of these subobjects,
    /// deduplicated across identical raw subobject slices via `cache`, paired
    /// with its preformatted `describe()` string (empty when there is no state).
    pub(crate) fn graphics_cached<'c>(
        &self,
        cache: &'c mut GraphicsStates<'a>,
    ) -> (Option<Arc<GraphicsState>>, &'c str) {
        match self.state {
            Some(raw) => {
                let (state, described) = cache.get(raw);
                (Some(state), described)
            }
            None => (None, ""),
        }
    }

    /// The key the title pipeline has across runs (`make::key_of`), reusing
    /// decoded graphics states and cached descriptions from `cache`.
    pub(crate) fn key_cached(&self, cache: &mut GraphicsStates<'a>) -> String {
        let (_, described) = self.graphics_cached(cache);
        self.key_with(described)
    }

    fn key_with(&self, described: &str) -> String {
        let shaders = self.shaders();
        let mut stack = [[0u8; 16]; 4];
        let mut heap = Vec::new();
        let hexes: &[[u8; 16]] = if shaders.len() <= stack.len() {
            for (slot, &(_, h)) in stack.iter_mut().zip(shaders) {
                *slot = hex_u64(h);
            }
            &stack[..shaders.len()]
        } else {
            heap.extend(shaders.iter().map(|&(_, h)| hex_u64(h)));
            &heap
        };
        super::make::key_of_described(
            shaders.iter().zip(hexes).map(|(&(stage, _), buf)| {
                (stage, std::str::from_utf8(buf).expect("ASCII hex"))
            }),
            described,
        )
    }
}

fn decode_graphics_state(raw: &[u8]) -> GraphicsState {
    let mut graphics = GraphicsState::default();
    let mut at = Reader(raw);
    while !at.0.is_empty() {
        let (Some(kind), Some(len)) = (at.u32(), at.u32()) else { break };
        let Some(data) = at.bytes(len as usize) else { break };
        if kind == INPUT_LAYOUT {
            let Some((names, fields)) = input_layout(data) else { continue };
            graphics.set_input_layout(names, fields);
        } else {
            // The type, then the data as the title had it at +4; the
            // room of the largest subobject, so a short record reads
            // zeros.
            let mut subobject = [0u8; 4 + 336];
            subobject[..4].copy_from_slice(&kind.to_le_bytes());
            let copy_len = data.len().min(336);
            subobject[4..4 + copy_len].copy_from_slice(&data[..copy_len]);
            // SAFETY: a whole subobject of any type the state reads.
            unsafe { graphics.read(kind, subobject.as_ptr()) };
        }
    }
    graphics
}

/// An input layout's semantic names and raw element fields from a record's data.
fn input_layout(data: &[u8]) -> Option<(Vec<CString>, Vec<[u32; 6]>)> {
    let mut at = Reader(data);
    let count = at.u32()? as usize;
    // Each element takes at least 28 bytes (4-byte name length + six u32 fields);
    // bound the preallocation so a corrupt untrusted count cannot abort on OOM.
    let cap = count.min(at.0.len() / 28);
    let mut names = Vec::with_capacity(cap);
    let mut fields = Vec::with_capacity(cap);
    for _ in 0..count {
        let len = at.u32()? as usize;
        names.push(CString::new(at.bytes(len)?).ok()?);
        fields.push([at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?, at.u32()?]);
    }
    Some((names, fields))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let (taken, rest) = self.0.split_at_checked(len)?;
        self.0 = rest;
        Some(taken)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Option<u64> {
        self.bytes(8).and_then(|b| b.try_into().ok()).map(u64::from_le_bytes)
    }
}

/// One record's body, validated in place without copying subobject payloads.
fn listed(body: &[u8]) -> Option<Listed<'_>> {
    let mut at = Reader(body);
    let mut shaders = ShaderList::new();
    for _ in 0..at.u8()? {
        let stage = *STAGES.get(usize::from(at.u8()?))?;
        shaders.push((stage, at.u64()?));
    }
    let state = match at.u8()? {
        0 => None,
        _ => {
            let raw = at.0;
            while !at.0.is_empty() {
                let _kind = at.u32()?;
                let len = at.u32()? as usize;
                let _ = at.bytes(len)?;
            }
            Some(raw)
        }
    };
    Some(Listed { shaders, state })
}

/// Visits each valid recipe in file order, returning the append boundary.
/// Process one at a time so the decoded graphics state of every earlier
/// recipe does not accumulate while the pending pipelines are made.
pub(crate) fn visit_listed<'a>(bytes: &'a [u8], mut visit: impl FnMut(Listed<'a>)) -> u64 {
    if !bytes.starts_with(TAG) {
        return 0;
    }
    let mut at = Reader(&bytes[TAG.len()..]);
    let mut whole = TAG.len();
    while let Some(record) = at.u32().and_then(|len| Some((len, at.bytes(len as usize)?))).and_then(|(len, body)| {
        listed(body).map(|l| (len, l))
    }) {
        whole += 4 + record.0 as usize;
        visit(record.1);
    }
    whole as u64
}

/// What [`read_listed`] read of the files: the first save's index, keyed as
/// [`Disk::read`] keys it ([`seed`]).
pub(crate) struct ListedRead {
    keys: HashSet<String>,
    whole: u64,
    shaders: HashSet<String>,
    shaders_whole: u64,
    /// Content fingerprints of the files as read, for the first save to verify ([`Disk::still_seeded`]).
    fingerprints: SeedFingerprints,
}

/// Reads the stored containers and the list in `dir`, hands each record whose
/// shaders all resolve to `hand` as a `Pending`, and keys every record for the
/// first save. An error other than a missing file is returned.
pub(crate) fn read_listed(
    dir: &Path,
    mut hand: impl FnMut(super::make::Pending) -> Arc<super::make::Pending>,
) -> io::Result<ListedRead> {
    read_listed_batched(dir, 512, |batch| {
        for p in batch {
            let _ = hand(p);
        }
    })
}

/// Reads the stored containers and the list in `dir`, handing resolved
/// `Pending` pipelines in chunks of up to `batch_size` to `hand_batch`.
pub(crate) fn read_listed_batched(
    dir: &Path,
    batch_size: usize,
    mut hand_batch: impl FnMut(Vec<super::make::Pending>),
) -> io::Result<ListedRead> {
    let (bytes, shaders_fingerprint) = read_fingerprinted(&dir.join(SHADERS_FILE))?;
    let (mut stored, shaders_whole) = ListedShaders::new(&bytes);
    let (list, list_fingerprint) = read_fingerprinted(&dir.join(FILE))?;
    let mut states = GraphicsStates::default();
    let mut keys = HashSet::new();
    let batch_size = batch_size.max(1);
    let mut batch = Vec::with_capacity(batch_size);
    let whole = visit_listed(&list, |listed| {
        let shaders: Option<Vec<Arc<Shader>>> =
            listed.shaders().iter().map(|&(stage, hash)| stored.resolve(stage, hash)).collect();
        let (graphics, described) = listed.graphics_cached(&mut states);
        let Some(shaders) = shaders else {
            keys.insert(listed.key_with(described));
            return;
        };
        // A container first resolved under another stage keeps that stage.
        let same = shaders.iter().zip(listed.shaders()).all(|(s, &(stage, _))| s.stage == stage);
        let p = super::make::Pending::new_described(shaders, graphics, described);
        keys.insert(if same { p.key().to_owned() } else { listed.key_with(described) });
        batch.push(p);
        if batch.len() >= batch_size {
            hand_batch(std::mem::replace(&mut batch, Vec::with_capacity(batch_size)));
        }
    });
    if !batch.is_empty() {
        hand_batch(batch);
    }
    let fingerprints = SeedFingerprints { list: list_fingerprint, shaders: shaders_fingerprint };
    Ok(ListedRead { keys, whole, shaders: stored.hashes(), shaders_whole, fingerprints })
}

