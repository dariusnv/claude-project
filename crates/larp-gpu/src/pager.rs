//! The layer's allocator of streamed memory, in place of the title's pager.
//!
//! **What it replaces.** The title's pager hands streamed resources
//! address ranges in two windows (A for the CPU, B for the GPU) and
//! maps pool pages under them with page-mapping calls on its own copy
//! queue. Here the windows are one
//! arena of ordinary title memory, write-watched like any plain reservation
//! (`crate::watch`), and nothing is mapped or unmapped in it: the
//! front end replaces the pager's entry points whole (`apps/larp`
//! `hooks::stream_pager`) and they call this module. `xmem_pager_init`
//! publishes the arena as both windows, so every address the title derives
//! from them (window B to A and back) is the arena address itself; the
//! title's own windows stay reserved and idle.
//!
//! **The arena.** A reservation of the window's size in the title's own
//! window's address range, made by the runtime as the title's plain
//! reservations are (`larp_hle` xmem `XMemVirtualAlloc`, registered in
//! `crate::regions`). Its pages are committed where the title's pager
//! mapped pool pages and decommitted where it unmapped them: a block's
//! first pages, as many as its chunk's size rounded to 64 KiB (the title
//! maps no more of a block), and a small page, at the hand-out; all of them
//! when the block or the emptied small page goes back to the free ones
//! (one a storage read still writes: when it leaves its rest). So what the
//! process has committed of the arena is what is handed out, and a title
//! or layer access to memory given back faults as it would on the console
//! once the unmap ran, where it read whatever the next owner wrote. The
//! layer's own reads of title memory at an address it holds from before a
//! release go through the kernel and fail there (`crate::safecopy`). Two
//! of its accesses come after the recording. The rectangle expansion
//! (`crate::draw`) reads its vertices at the submission: a streamed
//! buffer's only where a pipeline got no rectangle stage and its vertex
//! buffer is a piece. It reads a piece's system copy with a copy that
//! fails instead of faulting (`crate::safecopy` `copy_known`): a page
//! decommitted by then leaves the rectangles zeroed and not drawn, and one
//! handed out again holds the next owner's bytes, as on the console. A
//! read-back's rows (`crate::host` `read_backs`) are written to the
//! address of the title's buffer object, which for a streamed buffer is
//! its piece's and no memory at all (`crate::pieces`).
//!
//! **The shapes.** As the title's pager hands them out:
//! - A chunk of over 61441 bytes gets a block of its own: 64 KiB pages, a
//!   power of two of them, aligned to the block's size, from a buddy
//!   allocator over the arena's pages ([`Buddy`]); the lowest free address
//!   that fits is taken.
//! - A smaller chunk gets 4 KiB slots in a small page (one 64 KiB page of 16
//!   slots); a chunk of the CPU (a resource map's virtual chunk) and one of
//!   the GPU (a physical chunk) never share a page. The first run of free
//!   slots that fits is taken, in the lowest page that has one.
//! - A map with a page count (`small_pages`, the trim of its last virtual
//!   chunk) gives back all of that chunk but its first slots: its page
//!   becomes a small page whose first `small_pages` slots stay handed out.
//!
//! **The budget.** The title's counter `g_mem_stream_pool_used` is kept as
//! the title's pager keeps it, under the title's own lock
//! (`g_xmem_pager_lock`, through the title's lock functions): a block adds
//! its chunk's size rounded to 64 KiB at the map's success, a new small
//! page adds 64 KiB, a small page emptied takes it back. A map whose
//! estimate does not fit under `g_mem_stream_pool_budget` is refused and
//! sets `g_mem_stream_starved`; a new small page is refused when the
//! counter stands at the budget. The peak is kept.
//!
//! **The GPU side.** Nothing of the arena is on the card: a buffer whose
//! memory lies in it has a piece of the layer's buffers (`crate::pieces`),
//! made from its bytes there and released when the memory comes back here
//! (a block, a small page's slots), and the ray-tracing structures named
//! in that memory end with it (`crate::rt::released`). Mip levels hold no
//! range of the arena: they are held under handles (`crate::mips`). A
//! loaded texture's bytes come with its chunk and go to the card under a
//! handle at the place; the pages that hold nothing else stay handed out
//! and committed, their content kept (`crate::streamed::placed`). Where
//! the title's pager would have unmapped pages of window B, the texture
//! events hear it (`crate::texevents::unmapped`).
//!
//! **Reads in flight.** The title's pager counts a block's users: a storage
//! read into a block holds it from its enqueue to its batch's poll, so a
//! block released meanwhile is not handed out again until the read is done.
//! Here a block or an emptied small page that a read the layer serves still
//! writes ([`install`]'s question, answered by the storage queue) rests
//! until it does not, and is looked at again before the next block is taken.
//! The title's count leaves at the release, as the title's does.
//!
//! **Checks.** A wrong hand-out corrupts memory silently. Every hand-out is
//! taken from free space only, so two live ones cannot overlap; every
//! release is checked against what is live there (a block of that shape, or
//! slots all handed out), and one that does not match is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{self, Relaxed}};
use std::sync::{Mutex, OnceLock};

/// The pager's page and a small page's slot.
pub const PAGE: usize = 64 << 10;
const SLOT: usize = 4 << 10;
/// The smallest chunk that gets a block of its own (the title's
/// `xmem_pager_alloc_resource_map`: a chunk of 0 to 61441 bytes gets slots).
const BIG: u64 = 61442;
/// Orders of the buddy allocator: blocks of 1 to 2^MAX_ORDER pages.
const MAX_ORDER: usize = 20;

/// Where the title keeps what the allocator works with: offsets resolved to
/// addresses in its image.
#[derive(Clone, Copy, Debug)]
pub struct Title {
    /// `g_xmem_pager_lock` and the title's functions that take and give
    /// it (`fn(&lock)`).
    pub lock: usize,
    pub lock_fn: usize,
    pub unlock_fn: usize,
    /// `g_mem_stream_pool_used`, `g_mem_stream_pool_budget` (eight bytes
    /// each), `g_mem_stream_starved` (a byte) and the peak of the used
    /// count (eight bytes).
    pub used: usize,
    pub budget: usize,
    pub starved: usize,
    pub peak: usize,
    /// `g_sys_pause_q`, the title's pause reasons (a byte), of which
    /// [`STREAMING_PAUSE`] is the one looked at.
    pub pause: usize,
}

/// The bit of `g_sys_pause_q` held while the title holds the game until the streaming around
/// a point is in: `sys_pause_update_q` holds a bit for each kind of pause request held, bit 1
/// for kind 2, and the title makes a request of kind 2 at that one site only.
pub const STREAMING_PAUSE: u8 = 1 << 1;

/// Where the title keeps the allocator's lock and counters ([`install`]).
static TITLE: OnceLock<Title> = OnceLock::new();
/// Whether a storage read the layer serves, not finished, writes each `[at,
/// at + len)` of a list, an answer each (`larp_hle` dstorage
/// `destinations_in_flight`).
static IN_FLIGHT: OnceLock<fn(&[(usize, usize)], &mut [bool])> = OnceLock::new();
/// The arena's start and length, from [`open`].
static ARENA: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
/// The length of the reservation [`open`] was given, which the title is told as its windows'
/// size (the arena is its whole 64 KiB pages).
static RESERVED: AtomicUsize = AtomicUsize::new(0);

/// Whether any of `[at, at + len)` lies in the address range of streamed memory: the
/// reservation published as the pager's windows, `[base, base + its size)` as the title tests
/// an address against them (false before [`open`]). No buffer of `crate::rt` that holds
/// ray-tracing structures has a card range that meets it, so a structure's card address is
/// never a prebuilt structure's title address, nor an address the title would rebase as one
/// of its windows'.
pub(crate) fn meets_window(at: u64, len: u64) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed) as u64, RESERVED.load(Relaxed) as u64);
    size != 0 && at < base + size && base < at.saturating_add(len.max(1))
}

/// Whether `[at, at + len)` lies in the arena (none before [`open`]).
pub(crate) fn in_arena(at: usize, len: usize) -> bool {
    let (base, size) = (ARENA[0].load(Relaxed), ARENA[1].load(Relaxed));
    size != 0 && at >= base && at.checked_add(len).is_some_and(|end| end <= base + size)
}

/// The front end replaced the pager's entry points; `title` is where the
/// title keeps its lock and counters, `in_flight` whether a storage read
/// still writes each of a list of ranges. Call before the title runs.
pub fn install(title: Title, in_flight: fn(&[(usize, usize)], &mut [bool])) {
    let _ = TITLE.set(title);
    let _ = IN_FLIGHT.set(in_flight);
}

/// The arena `[base, base + len)` was reserved (in place of
/// `xmem_pager_init`): hand-outs come from it from now on.
pub fn open(base: usize, len: usize) {
    let pages = (len / PAGE) as u32;
    RESERVED.store(len, Relaxed);
    ARENA[0].store(base, Relaxed);
    ARENA[1].store(pages as usize * PAGE, Relaxed);
    *state() = Some(State::new(base, pages));
}

/// The arena of `len` bytes could not be reserved: the pager's windows
/// stay unset (said).
pub fn not_reserved(len: usize) {
    tracing::error!(
        len = format_args!("{len:#x}"),
        "streamed memory: the arena could not be reserved; the pager's windows stay unset"
    );
}

fn title() -> &'static Title {
    TITLE.get().expect("the allocator is installed before the title runs")
}

/// The title's lock, held while this lives.
struct Locked(&'static Title);

impl Locked {
    fn take() -> Locked {
        let t = title();
        // SAFETY: the title's lock function on its lock, as its pager calls it.
        let lock: extern "system" fn(usize) = unsafe { std::mem::transmute(t.lock_fn) };
        lock(t.lock);
        Locked(t)
    }
}

impl Drop for Locked {
    fn drop(&mut self) {
        // SAFETY: as above.
        let unlock: extern "system" fn(usize) = unsafe { std::mem::transmute(self.0.unlock_fn) };
        unlock(self.0.lock);
    }
}

impl Locked {
    fn used(&self) -> u64 {
        // SAFETY: the title's counter, eight bytes in its image; written
        // under the lock this holds.
        unsafe { (self.0.used as *const u64).read_volatile() }
    }
    fn set_used(&self, v: u64) {
        // SAFETY: as above.
        unsafe { (self.0.used as *mut u64).write_volatile(v) }
    }
    fn budget(&self) -> u64 {
        // SAFETY: as above.
        unsafe { (self.0.budget as *const u64).read_volatile() }
    }
    fn starve(&self) {
        // SAFETY: the title's flag, a byte in its image.
        unsafe { (self.0.starved as *mut u8).write_volatile(1) }
    }
    /// Whether the title holds its streaming pause ([`STREAMING_PAUSE`]).
    fn streaming_pause(&self) -> bool {
        // SAFETY: the title's pause reasons, a byte in its image, written under the title's
        // own lock of its pause requests: a read without it sees the byte before or after a
        // change, either of which is a state the title was in.
        let reasons = unsafe { (self.0.pause as *const u8).read_volatile() };
        reasons & STREAMING_PAUSE != 0
    }
    fn peak(&self) {
        let used = self.used();
        // SAFETY: the title's peak, eight bytes in its image.
        unsafe {
            let peak = self.0.peak as *mut u64;
            if peak.read_volatile() < used {
                peak.write_volatile(used);
            }
        }
    }
}

/// What a block was handed out for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    /// A resource map's virtual chunk: the CPU's.
    Cpu,
    /// A physical chunk: the GPU's.
    Gpu,
}

#[derive(Clone, Copy, Debug)]
struct Block {
    order: u8,
    kind: Kind,
    /// Its first pages that are committed: its chunk's.
    committed: u32,
}

/// A small page: whether it holds GPU chunks, and which of its 16 slots are
/// handed out.
#[derive(Clone, Copy, Debug)]
struct Small {
    gpu: bool,
    used: u16,
}

/// The longest run of free slots in a small page's bitmap: its start and
/// length.
fn longest_free(used: u16) -> (u32, u32) {
    let (mut best, mut at, mut run) = ((0, 0), 0, 0);
    for slot in 0..16 {
        if used >> slot & 1 == 0 {
            if run == 0 {
                at = slot;
            }
            run += 1;
            if run > best.1 {
                best = (at, run);
            }
        } else {
            run = 0;
        }
    }
    best
}

/// The first run of `n` free slots in a small page's bitmap.
fn first_fit(used: u16, n: u32) -> Option<u32> {
    let mask = ((1u32 << n) - 1) as u16;
    (0..=16 - n).find(|&slot| used & (mask << slot) == 0)
}

/// The buddy allocator over the arena's pages: free blocks by order, each
/// at a page aligned to its size.
struct Buddy {
    free: Vec<BTreeSet<u32>>,
}

impl Buddy {
    fn new(pages: u32) -> Buddy {
        let mut free = vec![BTreeSet::new(); MAX_ORDER + 1];
        let mut at = 0u32;
        while at < pages {
            let order = (0..=MAX_ORDER as u32)
                .rev()
                .find(|&k| at % (1 << k) == 0 && at as u64 + (1u64 << k) <= pages as u64)
                .unwrap_or(0);
            free[order as usize].insert(at);
            at += 1 << order;
        }
        Buddy { free }
    }

    /// A block of 2^`order` pages: the lowest free one that fits.
    fn take(&mut self, order: usize) -> Option<u32> {
        let (mut k, at) =
            (order..=MAX_ORDER).filter_map(|k| Some((k, *self.free[k].first()?))).min_by_key(|&(_, at)| at)?;
        self.free[k].remove(&at);
        while k > order {
            k -= 1;
            self.free[k].insert(at + (1 << k));
        }
        Some(at)
    }

    fn give(&mut self, mut at: u32, mut order: usize) {
        while order < MAX_ORDER {
            let buddy = at ^ (1 << order);
            if !self.free[order].remove(&buddy) {
                break;
            }
            at = at.min(buddy);
            order += 1;
        }
        self.free[order].insert(at);
    }
}

/// The order of the block for `bytes`: the power of two of pages that holds
/// them.
fn order_for(bytes: u64) -> usize {
    let pages = bytes.div_ceil(PAGE as u64).max(1);
    pages.next_power_of_two().trailing_zeros() as usize
}

fn round64k(bytes: u64) -> u64 {
    bytes.wrapping_add(0xFFFF) & !0xFFFF
}

struct State {
    base: usize,
    pages: u32,
    buddy: Buddy,
    /// Live blocks by first page.
    blocks: BTreeMap<u32, Block>,
    /// Small pages by page, and per class (CPU 0, GPU 1) and longest free
    /// run (1 to 16) the pages that have it.
    small: BTreeMap<u32, Small>,
    runs: [[BTreeSet<u32>; 17]; 2],
    /// Per class, bit `run` set where `runs[class][run]` has a page.
    run_mask: [u32; 2],
    /// Blocks given back while a storage read still wrote them (first
    /// page, order and committed pages): free again once it does not
    /// ([`State::settle`]).
    resting: Vec<(u32, usize, u32)>,
    /// The pages given back but left committed ([`KEEP_PAGES`]), a bit
    /// each, and how many.
    kept_bits: Vec<u64>,
    kept: u32,
    /// Blocks given back whose pages go back to the system (first page, order and committed
    /// pages): in no one's hands and not among the free ones until [`finish_late`] has
    /// decommitted them with no lock held.
    late: Vec<(u32, usize, u32)>,
    /// Which arena this is, of those opened ([`open`]).
    opened: u64,
    /// A commit was refused for the system's commit limit since [`alloc_map_once`] last
    /// looked.
    commit_limit: bool,
}

/// Blocks of one arena on their way back to the system ([`State::take_late`]).
struct Late {
    base: usize,
    opened: u64,
    blocks: Vec<(u32, usize, u32)>,
}

/// The arenas opened, and the [`Late`] taken that [`finish_late`] has not ended.
static OPENED: AtomicU64 = AtomicU64::new(0);
static LATE_BATCHES: AtomicUsize = AtomicUsize::new(0);

/// Decommits `late`'s blocks and only then gives them to the free ones. Called with neither the
/// title's pager lock nor ours held: a decommit of a large block is a kernel call that flushes
/// every core's address cache, and under the locks every title thread that wanted memory or
/// gave some back waited for it (larpcity #6758).
///
/// Blocks whose committed pages meet (one's first page right after another's last committed
/// one) go back in one call: each call is a flush of every core's address cache. Only exact
/// neighbours join: past a block's committed pages lie pages of its own that may still be
/// kept committed ([`State::unkeep`] counts off only a hand-out's committed ones).
fn finish_late(late: Option<Late>) {
    let Some(late) = late else { return };
    let mut runs: Vec<(u32, u32)> = late.blocks.iter().map(|&(page, _, committed)| (page, committed)).collect();
    runs.sort_unstable();
    let mut run: Option<(u32, u32)> = None;
    for (page, committed) in runs {
        match run {
            Some((from, n)) if from + n == page => run = Some((from, n + committed)),
            _ => {
                if let Some((from, n)) = run {
                    State::decommit_at(late.base, from, n);
                }
                run = Some((page, committed));
            }
        }
    }
    if let Some((from, n)) = run {
        State::decommit_at(late.base, from, n);
    }
    // (An arena opened meanwhile has free ones of its own.)
    if let Some(st) = state().as_mut().filter(|st| st.opened == late.opened) {
        for &(page, order, _) in &late.blocks {
            st.buddy.give(page, order);
        }
    }
    LATE_BATCHES.fetch_sub(1, Ordering::AcqRel);
    notify_freed();
}

/// Waits, at most 50 ms, for the blocks on their way back to the system to be free ones.
fn wait_late() {
    let until = std::time::Instant::now() + std::time::Duration::from_millis(50);
    while LATE_BATCHES.load(Ordering::Acquire) != 0 && std::time::Instant::now() < until {
        std::thread::yield_now();
    }
}

/// Settles resting blocks in place, keeping the vector's allocation for later waits;
/// `written` is whether a read still writes each, in the same order.
fn settle_resting(
    resting: &mut Vec<(u32, usize, u32)>,
    written: &mut Vec<bool>,
    mut release: impl FnMut(u32, usize, u32),
) {
    let mut i = 0;
    while i < resting.len() {
        let (page, order, committed) = resting[i];
        if written[i] {
            i += 1;
        } else {
            // Resting ranges are independent; their order does not affect release.
            resting.swap_remove(i);
            written.swap_remove(i);
            release(page, order, committed);
        }
    }
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Pages of the arena given back that stay committed, without a decommit
/// and a fresh commit: 1 GiB.
const KEEP_PAGES: u32 = ((1u64 << 30) / PAGE as u64) as u32;

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    fn new(base: usize, pages: u32) -> State {
        State {
            base,
            pages,
            buddy: Buddy::new(pages),
            blocks: BTreeMap::new(),
            small: BTreeMap::new(),
            runs: std::array::from_fn(|_| std::array::from_fn(|_| BTreeSet::new())),
            run_mask: [0; 2],
            resting: Vec::new(),
            kept_bits: vec![0; (pages as usize).div_ceil(64)],
            kept: 0,
            late: Vec::new(),
            opened: OPENED.fetch_add(1, Ordering::Relaxed) + 1,
            commit_limit: false,
        }
    }

    fn address(&self, page: u32) -> usize {
        self.base + page as usize * PAGE
    }

    /// The arena page of `address`, if it lies in the arena.
    fn page_of(&self, address: usize) -> Option<u32> {
        let off = address.checked_sub(self.base)?;
        let page = (off / PAGE) as u32;
        (page < self.pages).then_some(page)
    }

    /// Whether a storage read still writes the block of 2^`order` pages at
    /// `page`. Asks the scheduler's destination index with the allocator's
    /// lock held.
    fn written(&self, page: u32, order: usize) -> bool {
        Self::written_at(self.base, page, order)
    }

    fn written_at(base: usize, page: u32, order: usize) -> bool {
        let Some(f) = IN_FLIGHT.get() else { return false };
        let mut written = [false];
        f(&[(base + page as usize * PAGE, PAGE << order)], &mut written);
        written[0]
    }

    /// A block nothing holds any more, its first `committed` pages
    /// committed, goes back to the free ones and its pages to the system,
    /// unless a storage read still writes it: then it rests as it is.
    fn give(&mut self, page: u32, order: usize, committed: u32) {
        if self.written(page, order) {
            self.resting.push((page, order, committed));
        } else {
            self.free(page, order, committed);
        }
    }

    /// A block no one holds and no read writes: one of the free ones at once where its pages
    /// stay committed ([`State::keep`]), else after its pages have gone back to the system
    /// with no lock held ([`State::take_late`], [`finish_late`]).
    fn free(&mut self, page: u32, order: usize, committed: u32) {
        if self.keep(page, committed) {
            self.buddy.give(page, order);
        } else {
            self.late.push((page, order, committed));
        }
    }

    /// The blocks whose pages go back to the system, for [`finish_late`] once the caller has
    /// let both locks go.
    fn take_late(&mut self) -> Option<Late> {
        if self.late.is_empty() {
            return None;
        }
        LATE_BATCHES.fetch_add(1, Ordering::AcqRel);
        Some(Late { base: self.base, opened: self.opened, blocks: std::mem::take(&mut self.late) })
    }

    /// The `pages` committed pages from `page`, of a block or small page
    /// going back to the free ones, are left committed while [`KEEP_PAGES`]
    /// has room: whether they were.
    fn keep(&mut self, page: u32, pages: u32) -> bool {
        if self.kept.saturating_add(pages) > KEEP_PAGES {
            return false;
        }
        for p in page..page.saturating_add(pages) {
            let (w, b) = ((p / 64) as usize, p % 64);
            if let Some(word) = self.kept_bits.get_mut(w)
                && *word & 1 << b == 0
            {
                *word |= 1 << b;
                self.kept += 1;
            }
        }
        true
    }

    /// Pages from `page` handed out again: those kept committed are no more
    /// counted as kept (their bytes stay as they were).
    fn unkeep(&mut self, page: u32, pages: u32) {
        if self.kept == 0 {
            return;
        }
        for p in page..page.saturating_add(pages) {
            let (w, b) = ((p / 64) as usize, p % 64);
            if let Some(word) = self.kept_bits.get_mut(w)
                && *word & 1 << b != 0
            {
                *word &= !(1 << b);
                self.kept -= 1;
            }
        }
    }

    /// The resting blocks whose reads are done go back to the free ones, as
    /// a block given back unwritten does ([`State::give`]). The scheduler's
    /// destination index is asked once for all of them.
    fn settle(&mut self) {
        if self.resting.is_empty() {
            return;
        }
        let base = self.base;
        let ranges: Vec<(usize, usize)> =
            self.resting.iter().map(|&(page, order, _)| (base + page as usize * PAGE, PAGE << order)).collect();
        let mut written = vec![false; ranges.len()];
        if let Some(f) = IN_FLIGHT.get() {
            f(&ranges, &mut written);
        }
        let mut done = Vec::new();
        settle_resting(&mut self.resting, &mut written, |page, order, committed| done.push((page, order, committed)));
        for (page, order, committed) in done {
            self.free(page, order, committed);
        }
    }

    /// Commits `pages` pages from `page`, which a hand-out takes from the
    /// free ones (none of them committed); false if the host refused.
    fn commit(&mut self, page: u32, pages: u32) -> bool {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        let (at, len) = (self.address(page), pages as usize * PAGE);
        // SAFETY: inside the arena's reservation, which is ours.
        let done = unsafe { VirtualAlloc(at as *const _, len, MEM_COMMIT, PAGE_READWRITE) };
        if done.is_null() {
            let error = std::io::Error::last_os_error();
            // ERROR_COMMITMENT_LIMIT, ERROR_NOT_ENOUGH_MEMORY, ERROR_OUTOFMEMORY.
            if matches!(error.raw_os_error(), Some(1455 | 8 | 14)) {
                self.commit_limit = true;
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::error!(
                        at = format_args!("{at:#x}"),
                        len = format_args!("{len:#x}"),
                        %error,
                        "streamed memory: Windows refused to commit pages of the arena at its commit limit; the \
                         hand-out is refused, the pages the arena left committed go back and the title is told to \
                         evict streamed data. Close other applications or make the Windows page file larger (the \
                         first of these said)"
                    );
                });
                return false;
            }
            tracing::error!(
                at = format_args!("{at:#x}"),
                len = format_args!("{len:#x}"),
                %error,
                "streamed memory: the host refused to commit pages of the arena; the hand-out is refused"
            );
            return false;
        }
        self.unkeep(page, pages);
        true
    }

    /// Every page left committed among the free ones ([`KEEP_PAGES`]) goes back to the system:
    /// whether any did. Under the lock (they are free ones a hand-out could take), which the
    /// system's commit limit is reason enough for.
    fn drain_kept(&mut self) -> bool {
        if self.kept == 0 {
            return false;
        }
        let mut run: Option<(u32, u32)> = None;
        for p in 0..self.pages {
            let on = self.kept_bits[(p / 64) as usize] & 1 << (p % 64) != 0;
            match (run, on) {
                (Some((from, n)), true) => run = Some((from, n + 1)),
                (None, true) => run = Some((p, 1)),
                (Some((from, n)), false) => {
                    Self::decommit_at(self.base, from, n);
                    run = None;
                }
                (None, false) => {}
            }
        }
        if let Some((from, n)) = run {
            Self::decommit_at(self.base, from, n);
        }
        self.kept_bits.fill(0);
        self.kept = 0;
        true
    }

    /// The `pages` committed pages from `page`, of a block that goes back
    /// to the free ones, go back to the system. Where the host refuses, they
    /// stay committed, and a later hand-out's commit finds them so.
    fn decommit_at(base: usize, page: u32, pages: u32) {
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        let (at, len) = (base + page as usize * PAGE, pages as usize * PAGE);
        // SAFETY: pages of the arena's reservation that nothing is handed
        // out in and no storage read writes (`give`, `settle`).
        unsafe { VirtualFree(at as *mut _, len, MEM_DECOMMIT) };
    }

    /// A block that holds `bytes` (a multiple of 64 KiB), handed out as
    /// `kind`. The resting blocks are settled first unless `settled` (once
    /// per map: [`alloc_map`]).
    fn block(&mut self, bytes: u64, kind: Kind, settled: &mut bool) -> Option<usize> {
        let order = order_for(bytes);
        if !std::mem::replace(settled, true) {
            self.settle();
        }
        let Some(page) = self.buddy.take(order) else {
            return None;
        };
        let committed = (round64k(bytes) / PAGE as u64) as u32;
        if !self.commit(page, committed) {
            self.buddy.give(page, order);
            return None;
        }
        self.blocks.insert(page, Block { order: order as u8, kind, committed });
        Some(self.address(page))
    }

    /// Gives back the block at `address` that was handed out as `kind` for
    /// `bytes`: the block, or None if no such block is live.
    fn unblock(&mut self, address: usize, bytes: u64, kind: Kind) -> Option<Block> {
        let page = self.page_of(address).filter(|&p| self.address(p) == address);
        let (page, b) = page.and_then(|p| Some((p, *self.blocks.get(&p)?)))?;
        if b.kind != kind || (PAGE << b.order) < round64k(bytes) as usize {
            return None;
        }
        self.blocks.remove(&page);
        self.give(page, b.order as usize, b.committed);
        // The buffers whose memory lies in it have their pieces released, and the
        // ray-tracing structures named in it end.
        crate::pieces::released(address, PAGE << b.order);
        crate::rt::released(address, PAGE << b.order);
        Some(b)
    }

    fn index(&mut self, page: u32, s: Small, on: bool) {
        let run = if s.used == u16::MAX { 0 } else { longest_free(s.used).1 } as usize;
        if run == 0 {
            return;
        }
        let set = &mut self.runs[usize::from(s.gpu)][run];
        if on {
            set.insert(page);
        } else {
            set.remove(&page);
        }
        let mask = &mut self.run_mask[usize::from(s.gpu)];
        if set.is_empty() {
            *mask &= !(1 << run);
        } else {
            *mask |= 1 << run;
        }
    }

    fn set_small(&mut self, page: u32, s: Small) {
        if let Some(old) = self.small.insert(page, s) {
            self.index(page, old, false);
        }
        self.index(page, s, true);
    }

    /// `n` slots (1 to 16) in a small page of the class, from an existing
    /// page if one has them; a new page adds 64 KiB to the title's count,
    /// unless it stands at the budget (the resting blocks settled first, as
    /// for [`State::block`]).
    fn slots(&mut self, t: &Locked, n: u32, gpu: bool, settled: &mut bool) -> Option<usize> {
        if n <= 15 {
            // Only the runs that have a page are looked in.
            let mask = self.run_mask[usize::from(gpu)];
            let found = (n as usize..=16)
                .filter(|&run| mask & 1 << run != 0)
                .filter_map(|run| self.runs[usize::from(gpu)][run].first().copied())
                .min();
            if let Some(page) = found {
                let mut s = self.small[&page];
                let slot = first_fit(s.used, n).expect("a page indexed by its longest free run has it");
                s.used |= (((1u32 << n) - 1) as u16) << slot;
                self.set_small(page, s);
                return Some(self.address(page) + slot as usize * SLOT);
            }
        }
        if t.used() == t.budget() {
            return None;
        }
        if !std::mem::replace(settled, true) {
            self.settle();
        }
        let Some(page) = self.buddy.take(0) else {
            return None;
        };
        if !self.commit(page, 1) {
            self.buddy.give(page, 0);
            return None;
        }
        t.set_used(t.used() + PAGE as u64);
        self.set_small(page, Small { gpu, used: ((1u32 << n) - 1) as u16 });
        Some(self.address(page))
    }

    /// Gives back `n` slots from `address` (the title's
    /// `xmem_pager_free_small`): a page handed out as a one-page block
    /// becomes a small page first, all of its slots handed out; a small page
    /// emptied goes back, and takes 64 KiB from the title's count.
    fn unslot(&mut self, t: &Locked, address: usize, n: u32) {
        let Some(page) = self.page_of(address) else {
            return;
        };
        let slot = ((address - self.address(page)) / SLOT) as u32;
        if n == 0 || slot + n > 16 || address % SLOT != 0 {
            return;
        }
        if !self.small.contains_key(&page) {
            match self.blocks.get(&page) {
                Some(b) if b.order == 0 => {
                    let gpu = b.kind == Kind::Gpu;
                    self.blocks.remove(&page);
                    // Its 64 KiB stay counted, as the small page's.
                    self.set_small(page, Small { gpu, used: u16::MAX });
                }
                _ => {
                    return;
                }
            }
        }
        let mut s = self.small[&page];
        let mask = (((1u32 << n) - 1) as u16) << slot;
        if s.used & mask != mask {
            return;
        }
        s.used &= !mask;
        // The buffers whose memory lies in the slots have their pieces
        // released, and the ray-tracing structures named in them end.
        crate::pieces::released(address, (n as usize) << 12);
        crate::rt::released(address, (n as usize) << 12);
        if s.used != 0 {
            self.set_small(page, s);
            return;
        }
        self.index(page, self.small[&page], false);
        self.small.remove(&page);
        self.give(page, 0, 1);
        t.set_used(t.used().wrapping_sub(PAGE as u64));
        // The title's pager unmaps it for both processors.
        let at = self.address(page);
        crate::texevents::unmapped(at, PAGE);
    }
}

/// A chunk of a resource map, 24 bytes from +16: `{source, destination,
/// size}`; the virtual chunks first.
///
/// # Safety
/// `map` is a live resource map with at least `i + 1` chunks.
unsafe fn chunk(map: *mut u8, i: usize) -> *mut u64 {
    // SAFETY: by the contract.
    unsafe { map.add(16 + 24 * i).cast::<u64>() }
}

/// Monotonic generation bumped by [`free_map`] after releasing the title's
/// pager lock: a refusal after it begins a new burst ([`backoff_refusal`]).
static FREE_GEN: AtomicU64 = AtomicU64::new(0);

/// Consecutive refusals on one thread without an intervening [`free_map`]
/// before the thread gives its core away; short bursts (e.g. probing
/// candidate LOD/mip sizes) return immediately.
const REFUSAL_SPIN_THRESHOLD: u32 = 16;

fn notify_freed() {
    FREE_GEN.fetch_add(1, Ordering::Release);
}

#[derive(Clone, Copy, Default)]
struct RefusalSpin {
    epoch: u64,
    streak: u32,
}

thread_local! {
    static REFUSAL_SPIN: std::cell::Cell<RefusalSpin> = const {
        std::cell::Cell::new(RefusalSpin { epoch: 0, streak: 0 })
    };
}

fn reset_refusal_spin() {
    let epoch = FREE_GEN.load(Ordering::Acquire);
    REFUSAL_SPIN.set(RefusalSpin { epoch, streak: 0 });
}

/// Eases tight title streaming loops that hammer [`alloc_map`] after the
/// pool budget is full (`g_xmem_pager_lock` contention + core burn). Must
/// be called AFTER dropping [`Locked`] and [`state()`].
///
/// Past the burst the thread gives its core away and asks again; it does
/// not park (larpcity #6659). The thread that asks may be the title's frame
/// thread waiting on a texture, and a timed park lasts at least a timer
/// tick (1 ms here, `larp_hle::runtime::use_console_timers`; 15.6 ms where
/// upstream measured freezes of 0.5-4 s from a few hundred refusals in a
/// row), each one out of the frame. A yield returns at once when nothing
/// else is ready to run, and hands the core to the threads that free
/// memory when something is.
fn backoff_refusal() {
    let epoch = FREE_GEN.load(Ordering::Acquire);
    let mut spin = REFUSAL_SPIN.take();
    if spin.epoch != epoch {
        spin.epoch = epoch;
        spin.streak = 1;
        REFUSAL_SPIN.set(spin);
        return;
    }
    spin.streak = spin.streak.saturating_add(1);
    REFUSAL_SPIN.set(spin);
    if spin.streak > REFUSAL_SPIN_THRESHOLD {
        std::thread::yield_now();
    }
}

/// In place of `xmem_pager_alloc_resource_map(cmds, map)`: every chunk of
/// the map gets its memory (the destination of each written in the map,
/// the map's base the first chunk's), or none does. True if they did.
///
/// # Safety
/// `map` is the title's resource map (`virtual_count` at +0,
/// `physical_count` at +1, the base at +8, the chunks from +16), alive and
/// the caller's for the call.
pub unsafe fn alloc_map(map: *mut u8) -> bool {
    // SAFETY: the caller's.
    match unsafe { alloc_map_once(map, true) } {
        Some(done) => done,
        None => {
            // Free blocks were on their way back to the system with no lock held
            // ([`finish_late`]): they are waited for, and the map asked once more.
            wait_late();
            // SAFETY: the caller's.
            unsafe { alloc_map_once(map, false) }.unwrap_or(false)
        }
    }
}

/// [`alloc_map`]; none (only with `again`): it found no room while blocks were on their way
/// back to the free ones, or some arrived meanwhile, and is to be asked again.
///
/// # Safety
/// As [`alloc_map`].
unsafe fn alloc_map_once(map: *mut u8, again: bool) -> Option<bool> {
    let arrived = FREE_GEN.load(Ordering::Acquire);
    let t = Locked::take();
    // SAFETY: the map's header and chunks, by the contract.
    let (virtuals, physicals) = unsafe { (usize::from(map.read()), usize::from(map.add(1).read())) };
    let count = virtuals + physicals;
    // SAFETY: as above.
    let size = |i: usize| unsafe { chunk(map, i).add(2).read_unaligned() };
    // The title's estimate before any hand-out: blocks by their 64 KiB, the
    // slots of the small chunks (4 KiB each, summed in 32 bits) by the 64
    // KiB pages they would fill together.
    let (mut slots, mut blocks) = (0u32, 0u64);
    for i in 0..count {
        let s = size(i);
        if s.wrapping_add(4095) < 0x10000 {
            slots = slots.wrapping_add((s.wrapping_add(4095) & 0xF000) as u32);
        } else {
            blocks = blocks.wrapping_add(round64k(s));
        }
    }
    let total = blocks.wrapping_add(u64::from(slots.wrapping_add(0xFFFF) & 0xFFFF_0000));
    if t.used().wrapping_add(total) > t.budget() {
        t.starve();
        drop(t);
        backoff_refusal();
        return Some(false);
    }
    let mut g = state();
    let Some(st) = g.as_mut() else {
        return Some(false);
    };
    let mut done = 0;
    // The resting blocks are settled at the first hand-out that takes free
    // pages, not again for this map.
    let mut settled = false;
    for i in 0..count {
        let s = size(i);
        let gpu = i >= virtuals;
        let at = if s < BIG {
            st.slots(&t, slots_for(s), gpu, &mut settled)
        } else {
            st.block(round64k(s), if gpu { Kind::Gpu } else { Kind::Cpu }, &mut settled)
        };
        let Some(at) = at else { break };
        // SAFETY: as above.
        unsafe { chunk(map, i).add(1).write_unaligned(at as u64) };
        done += 1;
    }
    if done < count {
        // What was handed out goes back, the last first; the title's count
        // keeps only what its small pages did.
        for i in (0..done).rev() {
            let s = size(i);
            // SAFETY: as above.
            let at = unsafe { chunk(map, i).add(1).read_unaligned() } as usize;
            if s < BIG {
                st.unslot(&t, at, slots_for(s));
            } else {
                let kind = if i >= virtuals { Kind::Gpu } else { Kind::Cpu };
                let _ = st.unblock(at, round64k(s), kind);
            }
        }
        // The system's commit limit (larpcity #6784): the pages the arena left committed go
        // back, and the title is told its pool is starved, so that it evicts and commit comes
        // back. Not inside its streaming pause: there the pool cannot evict, and starving it
        // for three looks walks the title into its streaming deadlock break.
        let mut drained = false;
        if std::mem::take(&mut st.commit_limit) {
            drained = st.drain_kept();
            if !t.streaming_pause() {
                t.starve();
            }
        }
        let late = st.take_late();
        drop(g);
        drop(t);
        let others = FREE_GEN.load(Ordering::Acquire) != arrived || LATE_BATCHES.load(Ordering::Acquire) > usize::from(late.is_some());
        finish_late(late);
        if again && (others || drained) {
            return None;
        }
        backoff_refusal();
        return Some(false);
    }
    for i in 0..count {
        let s = size(i);
        if s >= BIG {
            t.set_used(t.used().wrapping_add(round64k(s)));
        }
    }
    t.peak();
    // SAFETY: as above; the title's map takes its first chunk's address as
    // its base (whatever +24 holds when the map is empty).
    unsafe { map.add(8).cast::<u64>().write_unaligned(map.add(24).cast::<u64>().read_unaligned()) };
    let late = st.take_late();
    drop(g);
    drop(t);
    finish_late(late);
    reset_refusal_spin();
    Some(true)
}

/// The slots of a small chunk of `size` bytes; a chunk of no bytes takes
/// one, so that its address is its own.
fn slots_for(size: u64) -> u32 {
    (size.wrapping_add(4095) >> 12).clamp(1, 16) as u32
}

/// In place of `xmem_pager_free_resource_map(cmds, map)`: the map's chunks
/// go back, but with a page count at +2 (`small_pages`) the last virtual
/// chunk keeps its first `small_pages` slots (as a small page), and the
/// title's loop then walks one chunk fewer from the first.
///
/// # Safety
/// As [`alloc_map`].
pub unsafe fn free_map(map: *mut u8) {
    let t = Locked::take();
    // SAFETY: the map's header, by the contract.
    let (mut virtuals, physicals, kept) =
        unsafe { (usize::from(map.read()), usize::from(map.add(1).read()), map.add(2).cast::<u16>().read_unaligned()) };
    // SAFETY: the map's chunks.
    let field = |i: usize, f: usize| unsafe { chunk(map, i).add(f).read_unaligned() };
    let mut g = state();
    let Some(st) = g.as_mut() else {
        return;
    };
    // The first physical chunk, as the header says.
    let first_physical = virtuals;
    if kept != 0 && virtuals != 0 {
        let i = virtuals - 1;
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        trim(st, &t, at, size, kept);
        virtuals -= 1;
    }
    for i in 0..virtuals + physicals {
        let (at, size) = (field(i, 1) as usize, field(i, 2));
        let gpu = i >= first_physical;
        if size < BIG {
            st.unslot(&t, at, slots_for(size));
            continue;
        }
        let bytes = round64k(size);
        if st.unblock(at, bytes, if gpu { Kind::Gpu } else { Kind::Cpu }).is_none() {
            continue;
        }
        t.set_used(t.used().wrapping_sub(bytes));
        if gpu {
            crate::texevents::unmapped(at, bytes as usize);
        }
    }
    let late = st.take_late();
    drop(g);
    drop(t);
    finish_late(late);
    if virtuals + physicals > 0 || kept != 0 {
        notify_freed();
    }
}

/// The trim of the chunk at `at`, `size` bytes, to its first `kept` slots
/// (the title's release of a map with a page count): the 64 KiB pages past
/// the kept slots' go back (and leave the title's count), and the kept
/// slots' last page becomes a small page whose slots past them go back.
fn trim(st: &mut State, t: &Locked, at: usize, size: u64, kept: u16) {
    let keep = (u64::from(kept) << 12).wrapping_add(0xFFFF) & 0x1FFF_0000;
    let gone = (size.wrapping_add(4095) & !0xFFFF).wrapping_sub(keep);
    if size >= BIG {
        let Some(page) = st.page_of(at).filter(|&p| st.address(p) == at) else {
            return;
        };
        let Some(b) = st.blocks.get(&page).copied() else {
            return;
        };
        if b.order != 0 || gone != 0 {
            // The title's trim writer trims chunks of at most 64 KiB, which
            // are one page: any other shape is kept whole.
            return;
        }
        if kept & 0xF != 0 {
            st.unslot(t, at + (usize::from(kept) << 12), 16 - u32::from(kept & 0xF));
        }
        return;
    }
    // A chunk of slots: the slots past the kept ones go back. Under 61441
    // bytes the title's own arithmetic would also give back a range of
    // pages that is not there (its 64 KiB rounding of the size is 0 and of
    // the kept slots is not).
    let n = slots_for(size);
    if u32::from(kept) < n {
        st.unslot(t, at + (usize::from(kept) << 12), n - u32::from(kept));
    }
}

