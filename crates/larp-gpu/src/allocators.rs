//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset for reuse unless a
//! spike grew it past the list limit. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.
//!
//! A reset frees what the driver holds for the lists recorded and can take
//! hundreds of microseconds, so it is not made on the thread that gave the
//! last lease back (one that records, submits or lands): the allocator is
//! handed to a thread of its own ([`retire`]) and, reset, goes back to the
//! stock of the thread that took it ([`Home`]), which takes it again with
//! no lock another recording thread wants. Its memory has then the size
//! that thread's lists need.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: for the graphics queue's lists, the copy
/// queue's and the compute queue's.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] =
    [D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_LIST_TYPE_COPY, D3D12_COMMAND_LIST_TYPE_COMPUTE];

/// The kind for the lists of one of the two host queues (`crate::queues`).
pub(crate) const fn kind(compute: bool) -> usize {
    if compute { COMPUTE } else { DIRECT }
}

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// One of those lists is recording.
    recording: bool,
    /// In a thread's allocators for the frame ([`Taken`]): lists may still
    /// be opened on it.
    taken: bool,
    /// Lists opened since the last reset, including those closed and returned.
    lists: u32,
    /// The stock of the thread that took it last: where it goes once reset.
    home: Option<Weak<Home>>,
}

/// Reset allocators a thread keeps for itself, by kind: the ones it took
/// before, back from their resets.
#[derive(Default)]
struct Home {
    stock: Mutex<[Vec<Arc<Pooled>>; KINDS.len()]>,
}

/// The most reset allocators of a kind a thread's stock keeps; more go to
/// [`FREE`].
const KEEP: usize = 8;

impl Drop for Home {
    /// The thread ended: what it kept is for any thread.
    fn drop(&mut self) {
        let stock = self.stock.get_mut().unwrap_or_else(|e| e.into_inner());
        for (kind, kept) in stock.iter_mut().enumerate() {
            let excess = {
                let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
                free[kind].append(kept);
                trim_pool_to(&mut free[kind], MAX_FREE_ALLOCATORS)
            };
            drop(excess);
        }
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: Arc<AtomicBool>,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            lock(&self.pooled).recording = false;
        }
    }

    /// [`Lease::closed`] for a thread that closes the list later
    /// (`crate::record`): what it calls then.
    pub(crate) fn closer(&self) -> impl FnOnce() + Send + 'static {
        let (pooled, recording) = (self.pooled.clone(), self.recording.clone());
        move || {
            if recording.swap(false, Relaxed) {
                lock(&pooled).recording = false;
            }
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if self.recording.load(Relaxed) {
            state.recording = false;
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Maximum reset command allocators kept warm per kind
/// so bursts do not retain hundreds of heavyweight native command heaps in RAM
/// for the rest of the session.
const MAX_FREE_ALLOCATORS: usize = 32;

/// Allocators reset, with no list recorded from them, by kind.
static FREE: Mutex<[Vec<Arc<Pooled>>; KINDS.len()]> = Mutex::new([const { Vec::new() }; KINDS.len()]);

/// Keeps `pool` bounded to `max` entries, draining older excess entries into
/// the returned vector so D3D12 COM drops happen outside the [`FREE`] mutex.
fn trim_pool_to<T>(pool: &mut Vec<T>, max: usize) -> Vec<T> {
    if pool.len() <= max {
        return Vec::new();
    }
    let excess = pool.len() - max;
    let drained: Vec<T> = pool.drain(..excess).collect();
    if pool.capacity() > max.saturating_mul(4).max(32) {
        pool.shrink_to(max);
    }
    drained
}

/// An allocator no lease and no thread holds is to be reset and kept for
/// reuse: handed to the retire thread, or reset here when that thread
/// cannot take it (it is behind by [`DUE_MOST`], it did not start, or this
/// is it).
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    let pooled = match hand_over(pooled) {
        Ok(()) => return,
        Err(pooled) => pooled,
    };
    park(pooled);
}

/// Resets an allocator no lease and no thread holds.
fn reset(pooled: &Pooled) {
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
}

/// The most allocators that wait for their reset on the retire thread; one
/// more is reset by the thread that frees it.
const DUE_MOST: usize = 128;

/// Allocators that wait for their reset, by kind, oldest first, and
/// whether the retire thread was woken for them.
struct Due {
    by_kind: [VecDeque<Arc<Pooled>>; KINDS.len()],
    woken: bool,
}

static DUE: Mutex<Due> = Mutex::new(Due { by_kind: [const { VecDeque::new() }; KINDS.len()], woken: false });
static DUE_READY: Condvar = Condvar::new();

thread_local! {
    /// This thread is the retire thread.
    static RETIRING: Cell<bool> = const { Cell::new(false) };
}

fn due() -> std::sync::MutexGuard<'static, Due> {
    DUE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether the retire thread runs (started at the first ask).
fn retiring() -> bool {
    static STARTED: OnceLock<bool> = OnceLock::new();
    *STARTED.get_or_init(|| match std::thread::Builder::new().name("larp-retire".into()).spawn(retire) {
        Ok(_) => true,
        Err(e) => {
            tracing::warn!("no thread for command allocator resets ({e}): they are made in place");
            false
        }
    })
}

/// Gives `pooled` to the retire thread for its reset, or back when that
/// thread cannot take it.
fn hand_over(pooled: Arc<Pooled>) -> Result<(), Arc<Pooled>> {
    if RETIRING.try_with(Cell::get).unwrap_or(true) || !retiring() {
        return Err(pooled);
    }
    let mut due = due();
    if due.by_kind.iter().map(VecDeque::len).sum::<usize>() >= DUE_MOST {
        return Err(pooled);
    }
    let kind = pooled.kind;
    due.by_kind[kind].push_back(pooled);
    due.woken = true;
    drop(due);
    DUE_READY.notify_one();
    Ok(())
}

/// An allocator of `kind` that waits for its reset, for a thread that has
/// none reset to take: one that thread (`home`) took before, else one no
/// living thread's stock waits for. The taker resets it.
fn take_back(kind: usize, home: Option<&Arc<Home>>) -> Option<Arc<Pooled>> {
    let mut due = due();
    // Leave spike allocations for the retire thread to release.
    let available = |want: Option<&Arc<Home>>| {
        due.by_kind[kind].iter().position(|p| {
            let state = lock(p);
            state.lists <= SPIKE_LISTS && match (state.home.as_ref().and_then(Weak::upgrade), want) {
                (Some(own), Some(want)) => Arc::ptr_eq(&own, want),
                (None, None) => true,
                _ => false,
            }
        })
    };
    let at = home.and_then(|h| available(Some(h))).or_else(|| available(None))?;
    due.by_kind[kind].remove(at)
}

/// The retire thread: resets the allocators handed over and keeps them.
fn retire() {
    RETIRING.with(|r| r.set(true));
    loop {
        let next = {
            let mut due = due();
            loop {
                if let Some(next) = due.by_kind.iter_mut().find_map(VecDeque::pop_front) {
                    break next;
                }
                due.woken = false;
                while !due.woken {
                    due = DUE_READY.wait(due).unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        park(next);
    }
}

/// Reset retains the driver's peak allocation. Give back an allocator
/// after an unusually large batch, once all its leases are back.
const SPIKE_LISTS: u32 = 512;

/// Resets and keeps an allocator for reuse: in the stock of the thread that took
/// it last, if that thread lives and keeps fewer than [`KEEP`], else in
/// [`FREE`] up to [`MAX_FREE_ALLOCATORS`] per kind, releasing older excess
/// allocators back to D3D12.
fn park(pooled: Arc<Pooled>) {
    let kind = pooled.kind;
    let home = {
        let state = lock(&pooled);
        if state.lists > SPIKE_LISTS {
            return;
        }
        state.home.as_ref().and_then(Weak::upgrade)
    };
    reset(&pooled);
    if let Some(home) = home {
        let mut stock = home.stock.lock().unwrap_or_else(|e| e.into_inner());
        if stock[kind].len() < KEEP {
            stock[kind].push(pooled);
            return;
        }
    }
    let excess = {
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        free[kind].push(pooled);
        trim_pool_to(&mut free[kind], MAX_FREE_ALLOCATORS)
    };
    drop(excess);
}

/// A thread's allocators for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; KINDS.len()],
    /// The thread's stock of reset allocators, from its first take.
    home: Option<Arc<Home>>,
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

impl Taken {
    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken { frame: 0, by_kind: [const { Vec::new() }; KINDS.len()], home: None }) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            let found = taken.by_kind[kind].iter().find(|p| claim(p)).cloned();
            match found {
                Some(p) => Ok(p),
                None => {
                    let home = taken.home.get_or_insert_with(Arc::default).clone();
                    let p = take(kind, Some(&home))?;
                    claim(&p);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, None)?;
            claim(&p);
            Ok(p)
        })?;
    let lease = Lease { pooled, recording: Arc::new(AtomicBool::new(true)) };
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled) -> bool {
    let mut state = lock(pooled);
    if state.recording {
        return false;
    }
    state.recording = true;
    state.leases += 1;
    state.lists += 1;
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`home`,
/// its stock) or by one list alone: from the thread's stock, else from
/// [`FREE`], else one that waits for its reset, reset here.
fn take(kind: usize, home: Option<&Arc<Home>>) -> windows::core::Result<Arc<Pooled>> {
    let own = home.and_then(|h| h.stock.lock().unwrap_or_else(|e| e.into_inner())[kind].pop());
    let kept = own.or_else(|| FREE.lock().unwrap_or_else(|e| e.into_inner())[kind].pop()).or_else(|| {
        let back = take_back(kind, home)?;
        reset(&back);
        Some(back)
    });
    let pooled = match kept {
        Some(p) => p,
        None => {
            let Some(host) = crate::host::host() else {
                return Err(windows::core::Error::empty());
            };
            // SAFETY: plain object creation.
            let allocator: ID3D12CommandAllocator = unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }?;
            Arc::new(Pooled { allocator, kind, state: Mutex::default() })
        }
    };
    {
        let mut state = lock(&pooled);
        state.lists = 0;
        state.taken = home.is_some();
        state.home = home.map(Arc::downgrade);
    }
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}


