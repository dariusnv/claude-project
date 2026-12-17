//! Compiled host pipelines kept on disk, one cached blob each.
//!
//! Each host pipeline's own cache, `GetCachedBlob`, is kept in a file of
//! its own, named by a hash of all that its host description holds
//! ([`name`]: kind, root signature, the translated shaders' code, which
//! changes when a translation does, and the graphics state), and handed
//! back at creation as `D3D12_CACHED_PIPELINE_STATE`. A pipeline is
//! written once, when it is made, and nothing written is written again.
//!
//! The host's pipeline library, which this replaced, is written whole at
//! every save, with the pipelines of earlier translations in it, and a run
//! that ended before a save did lost all it had compiled.
//!
//! - A directory for the adapter and driver holds them in 16 packs, by the
//!   name's first byte, with an index of where each entry is; without that
//!   identity none is kept. Each entry has a header of ours (a tag, the
//!   blob's length and a hash of it), then the host's blob. One that cannot
//!   be read whole or whose hash does not match the index is damaged.
//! - Entries are written once, by one writer thread below normal priority
//!   fed by a channel, appended to their pack; the index is written whole,
//!   to a temporary name renamed over it, and names only entries appended
//!   whole. The one lock shared with
//!   creation is the map of blobs still queued, held for a lookup, an
//!   insert or a removal and never over a disk call. What the queue holds
//!   when the process is killed is lost and compiled again by the next run.
//! - The host refuses a blob of another adapter or driver
//!   (`D3D12_ERROR_ADAPTER_NOT_FOUND`, `D3D12_ERROR_DRIVER_VERSION_MISMATCH`,
//!   also for a blob it finds damaged) or of another description
//!   (`E_INVALIDARG`). The pipeline is then created without it, and the
//!   entry replaced. Each adapter and driver has a folder of its own.
//! - The list of the title's creations (`created`) is appended to by the
//!   writer (at most every 20 s, from the sweep), and at the end.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;


/// The cache's folder for pipelines: driver blob directories under it, the
/// lists of the title's creations (`super::created`) beside them.
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps compiled pipelines and the lists of the title's creations in
/// `dir` from now on.
pub fn use_pipeline_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// The folder they are kept in, if any.
pub(crate) fn dir() -> Option<&'static PathBuf> {
    DIR.get()
}

/// The persistent properties of the device used to create native blobs.
#[derive(Clone, Copy)]
pub(crate) struct WindowsIdentity {
    pub(crate) adapter: [u8; 32],
    pub(crate) driver: u64,
}

static WINDOWS_IDENTITY: OnceLock<Option<WindowsIdentity>> = OnceLock::new();

/// Called once the native device has been selected.
pub(crate) fn set_windows_identity(identity: Option<WindowsIdentity>) {
    let _ = WINDOWS_IDENTITY.set(identity);
}

type Pending = Mutex<HashMap<Arc<str>, Arc<[u8]>>>;

const PACK_SHARDS: usize = 16;
const PACK_IDX_MAGIC: &[u8; 8] = b"LARPPK01";
const PACK_ENTRY_BYTES: usize = 45;

#[derive(Clone, Copy)]
struct PackLoc {
    shard: u8,
    offset: u64,
    len: u32,
    hash16: [u8; 16],
}

#[derive(Default)]
struct PackState {
    known: HashMap<[u8; 16], PackLoc>,
    readers: [Option<Arc<File>>; PACK_SHARDS],
}

pub(crate) struct Pack {
    dir: PathBuf,
    state: RwLock<PackState>,
    /// An entry was added since the index was last written: set after the
    /// entry is in `known`, cleared before the index is read from it.
    dirty: AtomicBool,
    write_lock: Mutex<[Option<File>; PACK_SHARDS]>,
}

fn parse_name_key(name: &str) -> Option<[u8; 16]> {
    let bytes = name.as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let hex = |b: u8| -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = (hex(bytes[i * 2])? << 4) | hex(bytes[i * 2 + 1])?;
    }
    Some(out)
}

fn shard_path(dir: &Path, shard: u8) -> PathBuf {
    dir.join(format!("pack-{shard:02x}.bin"))
}

fn index_path(dir: &Path) -> PathBuf {
    dir.join("pack.idx")
}

impl Pack {
    pub(crate) fn open(dir: &Path) -> Arc<Self> {
        let mut known = HashMap::new();
        if let Ok(bytes) = std::fs::read(index_path(dir))
            && bytes.len() >= PACK_IDX_MAGIC.len()
            && &bytes[..8] == PACK_IDX_MAGIC
        {
            for chunk in bytes[8..].chunks_exact(PACK_ENTRY_BYTES) {
                let key: [u8; 16] = chunk[0..16].try_into().unwrap();
                let shard = chunk[16];
                if (shard as usize) >= PACK_SHARDS {
                    continue;
                }
                let offset = u64::from_le_bytes(chunk[17..25].try_into().unwrap());
                let len = u32::from_le_bytes(chunk[25..29].try_into().unwrap());
                let hash16: [u8; 16] = chunk[29..45].try_into().unwrap();
                known.insert(key, PackLoc { shard, offset, len, hash16 });
            }
        }
        Arc::new(Self {
            dir: dir.to_path_buf(),
            state: RwLock::new(PackState {
                known,
                readers: std::array::from_fn(|_| None),
            }),
            dirty: AtomicBool::new(false),
            write_lock: Mutex::new(std::array::from_fn(|_| None)),
        })
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        let Some(key) = parse_name_key(name) else { return false };
        self.state.read().unwrap_or_else(|e| e.into_inner()).known.contains_key(&key)
    }

    fn read_blob(&self, name: &str) -> Option<Found> {
        let key = parse_name_key(name)?;
        let (loc, reader) = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let loc = *guard.known.get(&key)?;
            let reader = guard.readers[loc.shard as usize].clone();
            (loc, reader)
        };
        let file = match reader {
            Some(f) => f,
            None => {
                let opened = Arc::new(File::open(shard_path(&self.dir, loc.shard)).ok()?);
                let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                let slot = &mut guard.readers[loc.shard as usize];
                if let Some(existing) = slot {
                    existing.clone()
                } else {
                    *slot = Some(opened.clone());
                    opened
                }
            }
        };
        let mut buf = vec![0u8; loc.len as usize];
        let ok = {
            use std::os::windows::fs::FileExt;
            let mut done = 0usize;
            let mut res = Ok(());
            while done < buf.len() {
                match file.seek_read(&mut buf[done..], loc.offset + done as u64) {
                    Ok(0) => {
                        res = Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
                        break;
                    }
                    Ok(n) => done += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        res = Err(e);
                        break;
                    }
                }
            }
            res.is_ok()
        };
        if !ok {
            return Some(Found::Damaged);
        }
        if loc.hash16 != blake3::hash(&buf).as_bytes()[..16] {
            return Some(Found::Damaged);
        }
        Some(Found::Blob(Payload::Disk(buf)))
    }

    /// The entry named `name`, whole and as written; none when there is
    /// none or it cannot be read whole.
    pub(crate) fn bytes(&self, name: &str) -> Option<Vec<u8>> {
        match self.read_blob(name)? {
            Found::Blob(Payload::Disk(bytes)) => Some(bytes),
            Found::Blob(Payload::Queued(blob)) => Some(blob.to_vec()),
            Found::Absent | Found::Damaged => None,
        }
    }

    pub(crate) fn append(&self, name: &str, blob: &[u8], replace: bool) -> bool {
        let Some(key) = parse_name_key(name) else { return false };
        if !replace && self.state.read().unwrap_or_else(|e| e.into_inner()).known.contains_key(&key) {
            return true;
        }
        if !crate::cache_space::admit(&self.dir, HEADER + blob.len()) {
            return false;
        }
        let Ok(len_u32) = u32::try_from(blob.len()) else { return false };
        let shard = key[0] & ((PACK_SHARDS - 1) as u8);
        let hdr = header(blob);
        let hash16: [u8; 16] = hdr[16..HEADER].try_into().unwrap();
        let written = {
            let mut writers = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
            let _ = std::fs::create_dir_all(&self.dir);
            if writers[shard as usize].is_none() {
                writers[shard as usize] = OpenOptions::new()
                    .create(true)
                    .append(true)
                    .read(true)
                    .open(shard_path(&self.dir, shard))
                    .ok();
            }
            let Some(file) = writers[shard as usize].as_mut() else {
                return false;
            };
            file.seek(SeekFrom::End(0)).and_then(|end| {
                file.write_all(&hdr)?;
                file.write_all(blob)?;
                Ok(end + HEADER as u64)
            })
        };
        match written {
            Ok(payload_offset) => {
                {
                    let mut guard = self.state.write().unwrap_or_else(|e| e.into_inner());
                    guard.known.insert(
                        key,
                        PackLoc {
                            shard,
                            offset: payload_offset,
                            len: len_u32,
                            hash16,
                        },
                    );
                }
                self.dirty.store(true, Ordering::SeqCst);
                COUNTS.written.fetch_add(1, Relaxed);
                true
            }
            Err(e) => {
                if COUNTS.write_failed.fetch_add(1, Relaxed) == 0 {
                    tracing::warn!(error = %e, dir = %self.dir.display(), "pipeline blobs: pack write failed");
                }
                false
            }
        }
    }

    /// Writes the index if an entry was added since it was last written. It
    /// is read from `known` under the read lock: readers go on meanwhile, and
    /// an entry added after the dirty mark was cleared is in what is read or
    /// marks the index dirty again for the next flush.
    pub(crate) fn flush_index(&self) {
        if !self.dirty.swap(false, Ordering::SeqCst) {
            return;
        }
        let out = {
            let guard = self.state.read().unwrap_or_else(|e| e.into_inner());
            let mut out = Vec::with_capacity(PACK_IDX_MAGIC.len() + guard.known.len() * PACK_ENTRY_BYTES);
            out.extend_from_slice(PACK_IDX_MAGIC);
            for (key, loc) in &guard.known {
                out.extend_from_slice(key);
                out.push(loc.shard);
                out.extend_from_slice(&loc.offset.to_le_bytes());
                out.extend_from_slice(&loc.len.to_le_bytes());
                out.extend_from_slice(&loc.hash16);
            }
            out
        };
        let _ = std::fs::create_dir_all(&self.dir);
        let idx = index_path(&self.dir);
        let tmp = idx.with_extension(format!("{}.tmp", std::process::id()));
        if std::fs::write(&tmp, &out).is_ok() {
            // A rename another program refuses for a moment (a scanner or
            // the indexer holding the index) is tried again; the index is
            // never deleted for it: the old one names only entries written
            // whole, and with none every pipeline would be made again.
            let placed = (0..4).any(|i| {
                if i > 0 {
                    std::thread::sleep(Duration::from_millis(25 << i));
                }
                std::fs::rename(&tmp, &idx).is_ok()
            });
            if !placed {
                // Not written: the old index stays, the next flush tries again.
                let _ = std::fs::remove_file(&tmp);
                self.dirty.store(true, Ordering::SeqCst);
            }
        } else {
            let _ = std::fs::remove_file(&tmp);
            self.dirty.store(true, Ordering::SeqCst);
        }
    }
}

struct Store {
    pack: Arc<Pack>,
    /// Entries awaiting the writer.
    pending: Arc<Pending>,
}

impl Drop for Store {
    fn drop(&mut self) {
        self.pack.flush_index();
    }
}

impl Store {
    fn new(root: &Path, identity: WindowsIdentity) -> Self {
        let adapter = blake3::Hash::from_bytes(identity.adapter);
        let dir = root.join(format!("blobs-windows-v1-{adapter}-{:016x}-plain", identity.driver));
        Self { pack: Pack::open(&dir), pending: Arc::default() }
    }

    fn on_disk(&self, name: &str) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains_key(name) || self.pack.contains(name)
    }
}

fn store() -> Option<&'static Store> {
    static STORE: OnceLock<Option<Store>> = OnceLock::new();
    let dir = DIR.get()?;
    let identity = *WINDOWS_IDENTITY.get()?;
    STORE
        .get_or_init(|| identity.map(|identity| Store::new(dir, identity)))
        .as_ref()
}

/// Appends the title's creations the list on disk lacks
/// (`super::created::save`) and writes the warm manifest
/// (`super::manifest::flush`); says which is not saved.
pub(crate) fn save_created() {
    if let Some(Err(e)) = super::created::save() {
        tracing::warn!(error = %e, "pipeline creations: the list for the next start is not saved");
    }
    if let Some(Err(e)) = super::manifest::flush() {
        tracing::warn!(error = %e, "pipeline warm manifest: not saved");
    }
}

/// Host pipelines made, and created from their blobs, since the start.
pub(crate) static MADE: AtomicU64 = AtomicU64::new(0);
pub(crate) static LOADED: AtomicU64 = AtomicU64::new(0);

/// A pipeline's name on disk: the hash of what its host
/// description holds, its stages' code by their BLAKE3 (`code`).
pub(crate) fn name(kind: &str, root: &[u8], code: &[[u8; 32]], state: &str) -> String {
    let mut h = blake3::Hasher::new();
    for part in [kind.as_bytes(), root].into_iter().chain(code.iter().map(|d| &d[..])).chain([state.as_bytes()]) {
        h.update(&(part.len() as u64).to_le_bytes());
        h.update(part);
    }
    h.finalize().to_hex()[..32].to_owned()
}

/// An entry's header: [`TAG`], the blob's length (u64, little-endian) and
/// the first 16 bytes of its blake3 hash; the blob follows.
const TAG: &[u8; 8] = b"VICBLOB1";
const HEADER: usize = 8 + 8 + 16;

fn header(blob: &[u8]) -> [u8; HEADER] {
    let mut header = [0u8; HEADER];
    header[..8].copy_from_slice(TAG);
    header[8..16].copy_from_slice(&(blob.len() as u64).to_le_bytes());
    header[16..].copy_from_slice(&blake3::hash(blob).as_bytes()[..16]);
    header
}

thread_local! {
    /// This thread makes a pipeline only for its blob ([`unless_on_disk`]),
    /// and whether [`pipeline`] passed one over because it had one.
    static WARMING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
    /// The name of the pipeline [`pipeline`] was last asked for on this
    /// thread ([`take_last_name`]).
    static LAST_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// The name on disk of the pipeline [`pipeline`] was last asked for on this
/// thread, made, loaded or passed over, taken (so `None` until it is asked
/// for another): what `super::manifest` keeps against a title pipeline's key.
pub(crate) fn take_last_name() -> Option<String> {
    LAST_NAME.with(|name| name.borrow_mut().take())
}

/// The folder this run's blobs are kept in: `None` without a cache folder
/// or the device's identity.
pub(crate) fn entries_dir() -> Option<&'static Path> {
    Some(&store()?.pack.dir)
}

/// Whether the blob named `name` is queued for the writer or on disk
/// ([`Store::on_disk`]): what [`unless_on_disk`] passes a pipeline over for.
pub(crate) fn on_disk(name: &str) -> bool {
    store().is_some_and(|store| store.on_disk(name))
}

/// `make`'s result and whether it was passed over: with `warming`, a
/// graphics or mesh pipeline [`pipeline`] is asked for on this thread
/// meanwhile is not created if its entry is on disk or queued for the
/// writer ([`Store::on_disk`]); `make` then sees the creation fail, and says
/// nothing of it ([`passed_over`]). For a pipeline made at the menu for
/// its blob alone (`super::make`): at a start after the first, every one.
pub(crate) fn unless_on_disk<T>(warming: bool, make: impl FnOnce() -> T) -> (T, bool) {
    WARMING.set((warming, false));
    let made = make();
    let (_, passed) = WARMING.replace((false, false));
    (made, passed)
}

/// Whether [`pipeline`] passed over the creation it was last asked for on
/// this thread ([`unless_on_disk`]): not a failure, and not to be tried
/// another way.
pub(crate) fn passed_over() -> bool {
    WARMING.get().1
}

/// If this thread is warming a non-compute pipeline (`unless_on_disk`) and its
/// blob is already on disk or queued for the writer, records `name` as the last
/// pipeline name for [`take_last_name`], marks it passed over, and returns
/// `true`.
///
/// Lets [`super::host::HostPipeline::new`] bail out before looking up or
/// creating a D3D12 root signature and building D3D12 PSO descriptors.
pub(crate) fn skip_if_on_disk(name: &str) -> bool {
    skip_if_all_on_disk_in(store(), &[name])
}

/// Like [`skip_if_on_disk`], but only skips when every blob in `names` is
/// already on disk or queued for the writer (for rectangle pipelines that may
/// fall back from their geometry-shader variant to the non-GS variant).
/// Records `names[0]` (the primary variant) in [`take_last_name`] only when
/// every required variant is present.
pub(crate) fn skip_if_all_on_disk(names: &[&str]) -> bool {
    skip_if_all_on_disk_in(store(), names)
}

fn skip_if_on_disk_in(store: Option<&Store>, name: &str) -> bool {
    skip_if_all_on_disk_in(store, &[name])
}

fn skip_if_all_on_disk_in(store: Option<&Store>, names: &[&str]) -> bool {
    let Some((&primary, _)) = names.split_first() else { return false };
    if WARMING.get().0 && store.is_some_and(|store| names.iter().all(|name| store.on_disk(name))) {
        LAST_NAME.with(|last| *last.borrow_mut() = Some(primary.to_owned()));
        WARMING.set((true, true));
        return true;
    }
    false
}

/// A blob [`read`] found: one still in the writer's queue, shared with
/// it, or the bytes read from disk, which only the one creation reads.
enum Payload {
    Queued(Arc<[u8]>),
    Disk(Vec<u8>),
}

impl std::ops::Deref for Payload {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Queued(blob) => blob,
            Self::Disk(bytes) => bytes,
        }
    }
}

/// What [`read`] found for a pipeline.
enum Found {
    /// The host's blob.
    Blob(Payload),
    /// No entry.
    Absent,
    /// An entry that cannot be read whole or whose hash does not match.
    Damaged,
}

/// The entry named `name`: still in the writer's queue, or on disk.
fn read(store: &Store, name: &str) -> Found {
    if let Some(blob) = store.pending.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
        return Found::Blob(Payload::Queued(blob.clone()));
    }
    store.pack.read_blob(name).unwrap_or(Found::Absent)
}

struct Counts {
    /// Entries written; writes that failed.
    written: AtomicU64,
    write_failed: AtomicU64,
    /// Entries in the writer's queue now.
    queue: AtomicU64,
}

static COUNTS: Counts = Counts {
    written: AtomicU64::new(0),
    write_failed: AtomicU64::new(0),
    queue: AtomicU64::new(0),
};

/// The pipeline named `name`, of `kind`: by `create` with its cached blob
/// if there is one, else (or if the host refuses it) by `create(None)`,
/// its blob then queued for the writer. Returned at once in every case.
pub(crate) fn pipeline(
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<ID3D12PipelineState>,
) -> windows::core::Result<ID3D12PipelineState> {
    pipeline_in(store(), name, kind, create, cached_blob)
}

fn pipeline_in<T>(
    store: Option<&Store>,
    name: &str,
    kind: &str,
    create: impl Fn(Option<&[u8]>) -> windows::core::Result<T>,
    cached_blob: impl FnOnce(&T) -> windows::core::Result<Arc<[u8]>>,
) -> windows::core::Result<T> {
    LAST_NAME.with(|last| *last.borrow_mut() = Some(name.to_owned()));
    if kind != "compute" && skip_if_on_disk_in(store, name) {
        return Err(windows::core::Error::from(windows::Win32::Foundation::E_ABORT));
    }
    // The driver's background threads run while it makes the pipeline.
    let _creating = crate::bgidle::creating();
    let replace = match store.map_or(Found::Absent, |store| read(store, name)) {
        Found::Blob(blob) => {
            match create(Some(&blob)) {
                Ok(pso) => {
                    LOADED.fetch_add(1, Relaxed);
                    return Ok(pso);
                }
                Err(_) => true,
            }
        }
        Found::Absent => false,
        Found::Damaged => true,
    };
    let pso = create(None)?;
    MADE.fetch_add(1, Relaxed);
    let Some(store) = store else { return Ok(pso) };
    if let Ok(blob) = cached_blob(&pso)
        && !blob.is_empty()
    {
        keep(store, name, blob, replace);
    }
    Ok(pso)
}

fn cached_blob(pso: &ID3D12PipelineState) -> windows::core::Result<Arc<[u8]>> {
    // SAFETY: a live pipeline; the blob is copied out before it is released.
    let blob = unsafe { pso.GetCachedBlob()? };
    let size = unsafe { blob.GetBufferSize() };
    if size == 0 {
        return Ok(Arc::from([]));
    }
    // SAFETY: the nonempty blob owns these bytes until it is released.
    let bytes = unsafe { std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), size) };
    Ok(Arc::from(bytes))
}

/// What the writer is given.
enum Job {
    /// An entry: written unless one is there already, or over it
    /// (`replace`: the one there was refused or damaged).
    Entry { pack: Arc<Pack>, pending: Arc<Pending>, name: Arc<str>, blob: Arc<[u8]>, replace: bool },
    /// Flushes the pack index to disk.
    FlushIndex(Arc<Pack>),
    /// The list of the title's creations.
    Created,
}

/// Publishes the blob for this process and later runs.
fn keep(store: &Store, name: &str, blob: Arc<[u8]>, replace: bool) {
    let name: Arc<str> = name.into();
    let mut pending = store.pending.lock().unwrap_or_else(|e| e.into_inner());
    pending.insert(name.clone(), blob.clone());
    COUNTS.queue.fetch_add(1, Relaxed);
    if !send(Job::Entry {
        pack: store.pack.clone(),
        pending: store.pending.clone(),
        name: name.clone(),
        blob,
        replace,
    }) {
        pending.remove(&*name);
        COUNTS.queue.fetch_sub(1, Relaxed);
    }
}

/// Removes a completed job's blob if a later job has not replaced it.
fn forget(pending: &Pending, name: &str, blob: &Arc<[u8]>) {
    let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
    if pending.get(name).is_some_and(|entry| Arc::ptr_eq(entry, blob)) {
        pending.remove(name);
    }
    COUNTS.queue.fetch_sub(1, Relaxed);
}

/// Sends `job` to the writer, started on first use; whether it went.
fn send(job: Job) -> bool {
    static WRITER: OnceLock<Option<Mutex<Sender<Job>>>> = OnceLock::new();
    let writer = WRITER.get_or_init(|| {
        let (sender, jobs) = channel::<Job>();
        let spawned = std::thread::Builder::new().name("larp-pipeline-blobs".into()).spawn(move || {
            // Below the title's threads and ours that it waits for.
            // SAFETY: a plain call on our own thread.
            unsafe {
                use windows::Win32::System::Threading::*;
                let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
            }
            for job in jobs {
                match job {
                    Job::Entry { pack, pending, name, blob, replace } => {
                        pack.append(&name, &blob, replace);
                        forget(&pending, &name, &blob);
                    }
                    Job::FlushIndex(pack) => {
                        pack.flush_index();
                    }
                    Job::Created => {
                        if let Some(store) = store() {
                            store.pack.flush_index();
                        }
                        crate::shader_cache::flush_index();
                        save_created();
                    }
                }
            }
        });
        match spawned {
            Ok(_) => Some(Mutex::new(sender)),
            Err(e) => {
                tracing::warn!(error = %e, "pipeline blobs: no thread to write them, pipelines are not kept");
                None
            }
        }
    });
    writer
        .as_ref()
        .is_some_and(|sender| sender.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_ok())
}

/// Called once a second by the host's sweep: at most
/// every 20 s, when the title created pipelines the list lacks or
/// entries were written since the last time, the writer appends to the
/// list.
pub(crate) fn save_soon() {
    static LAST: AtomicU64 = AtomicU64::new(0);
    static WRITTEN: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    if now < LAST.load(Relaxed) + 20_000 {
        return;
    }
    let written = COUNTS.written.load(Relaxed);
    if !super::created::waiting() && WRITTEN.load(Relaxed) == written {
        return;
    }
    LAST.store(now, Relaxed);
    WRITTEN.store(written, Relaxed);
    send(Job::Created);
}

/// At the end (`end_title`): waits up to 2 s for the
/// writer's queue to be written.
pub(crate) fn end() {
    if let Some(store) = store() {
        let _ = send(Job::FlushIndex(store.pack.clone()));
    }
    let began = Instant::now();
    while COUNTS.queue.load(Relaxed) > 0 && began.elapsed() < Duration::from_secs(2) {
        std::thread::sleep(Duration::from_millis(10));
    }
    if let Some(store) = store() {
        store.pack.flush_index();
    }
    crate::shader_cache::flush_index();
}


#[cfg(test)]
mod tests {
    use super::Pack;

    #[test]
    fn a_pack_entry_is_read_back_after_the_index_is_written_and_reopened() {
        let dir = std::env::temp_dir().join(format!("larp-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let name = "00112233445566778899aabbccddeeff";
        let pack = Pack::open(&dir);
        assert!(pack.append(name, b"shader bytes", false));
        assert_eq!(pack.bytes(name).as_deref(), Some(&b"shader bytes"[..]));
        // Replaced, as an entry that cannot be read whole is.
        assert!(pack.append(name, b"again", true));
        pack.flush_index();
        drop(pack);
        let pack = Pack::open(&dir);
        assert!(pack.contains(name));
        assert_eq!(pack.bytes(name).as_deref(), Some(&b"again"[..]));
        assert_eq!(pack.bytes("ffffffffffffffffffffffffffffffff"), None);
        drop(pack);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
