//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own
//! ([`Host::execute_late`]).

use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Devices::Display::{
    DISPLAYCONFIG_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DisplayConfigGetDeviceInfo,
};
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

use crate::pipeline::{WindowsIdentity, set_windows_identity};

pub(crate) mod sendprep;

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own host target views ([`Host::rtv`], [`Host::dsv`]):
/// [`TARGET_SLOTS`] render target slots and one depth slot, in heaps made
/// at the thread's first view. A view lives only until the command that
/// names it is recorded (`OMSetRenderTargets` or a `Clear*View`: D3D12
/// copies the descriptors at that call), and only the thread that owns a
/// slot writes it, so no other thread's view can take its place between
/// the making and the recording. Every caller records before it makes
/// another view at the same slot: the targets of a draw take one slot each,
/// by their place; a clear and a layer pass make one view and record it at
/// once. The heaps are released when the thread ends; the host device,
/// static, outlives them.
struct TargetViews {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
    uavs: ID3D12DescriptorHeap,
}

/// What this thread last made at each of its target slots
/// ([`TargetViews`]), the render target slots and then the depth slot: the
/// resource (held, so no other resource takes its address meanwhile) and
/// the description's words. A view asked again of the same resource with
/// the same description is the one in the slot.
type TargetMade = [Option<(Option<ID3D12Resource>, Option<[u32; 10]>)>; TARGET_SLOTS as usize + 1];

thread_local! {
    static TARGET_VIEWS: std::cell::OnceCell<TargetViews> = const { std::cell::OnceCell::new() };
    static TARGET_MADE: std::cell::RefCell<TargetMade> = const { std::cell::RefCell::new([const { None }; TARGET_SLOTS as usize + 1]) };
}

/// Whether this thread's target slot `at` ([`TARGET_MADE`]) holds the view
/// of `resource` with the description `words` already; if not, it is
/// noted as holding it, for the caller to make.
fn made_before(at: usize, resource: Option<&ID3D12Resource>, words: Option<[u32; 10]>) -> bool {
    TARGET_MADE.with_borrow_mut(|made| {
        let same = made[at]
            .as_ref()
            .is_some_and(|(r, w)| r.as_ref().map(Interface::as_raw) == resource.map(Interface::as_raw) && *w == words);
        if !same {
            made[at] = Some((resource.cloned(), words));
        }
        same
    })
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`]).
    copy_waited: Mutex<[u64; 2]>,
    /// Waited on under the submission lock, for `fences[GRAPHICS]`.
    event: HANDLE,
    /// The size of a render target descriptor, for the slots of the
    /// threads' own view heaps ([`TargetViews`]; the depth heap has one).
    rtv_size: u32,
    presenter: Mutex<Option<Presenter>>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// A 1x1 mid-grey texture of alpha 0 in the shader-read state, made with
    /// the device: what a plain 2D texture slot with no texture to show yet
    /// reads (`crate::descriptor::host` `neutral_for`).
    pub(crate) neutral: ID3D12Resource,
    /// The device as `ID3D12Device10`, whose creation calls take a
    /// resource's first layout (`crate::resource` `host_texture`).
    pub(crate) device10: ID3D12Device10,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Retirements<Retired>> = Mutex::new(Retirements::new());

/// Objects by the submission count they wait for, so a bury takes only the
/// entries that are due (in count order, and in arrival order within one)
/// instead of walking the whole list under its lock. Objects wait many
/// submissions, so the lists are long. From TrustNo1/Darner@497e8ac6
/// (`host/retirement.rs`), a port of its upstream 23a4cd0b0 (#274) by MystifiedSky
/// (GPL-3.0-or-later).
struct Retirements<T> {
    waiting: std::collections::BTreeMap<u64, Vec<T>>,
}

impl<T> Retirements<T> {
    const fn new() -> Self {
        Self { waiting: std::collections::BTreeMap::new() }
    }

    fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    fn push(&mut self, at: u64, object: T) {
        self.waiting.entry(at).or_default().push(object);
    }

    fn extend(&mut self, at: u64, objects: impl IntoIterator<Item = T>) {
        self.waiting.entry(at).or_default().extend(objects);
    }

    /// The objects waiting for `finished` or earlier, left to drop after
    /// the lock is given back.
    fn take_due(&mut self, finished: u64) -> Vec<T> {
        let mut due = Vec::new();
        while let Some(first) = self.waiting.first_entry()
            && *first.key() <= finished
        {
            due.extend(first.remove());
        }
        due
    }
}
/// Count of objects currently stored in [`RETIRED`] and [`RETIRED_RELEASE`],
/// updated under their mutexes so [`retired_waiting`] can return `0` lock-free
/// when truly idle.
static RETIRED_QUEUED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Packed pre-[`STARTED`] registration and idle retire-gate state:
/// - bits `0..40` (`& REG_TOKEN_MASK`): monotonic submit registration token issued atomically
///   with the active pre-[`STARTED`] submitter count increment on [`enter_submit_guard`] entry;
/// - bits `40..52` (`& REG_COUNT_MASK`, `>> REG_SHIFT`): count of [`Host::submit`] /
///   [`Host::execute_own`] calls currently between [`enter_submit_guard`] entry and post-stamp
///   completion;
/// - bits `52..64` (`& RETIRE_GATE_MASK`, `>> RETIRE_GATE_SHIFT`): re-entrant idle retire-gate
///   depth held across inline `drop(object)` in [`retire`] and [`retire_release`] (re-entrant so
///   completion drops such as `rt::Remake::drop` that recursively call [`retire`] stay lock-free
///   without self-deadlocking while keeping new submitters blocked until the outermost idle drop
///   finishes).
static REGISTERING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const REG_SHIFT: u32 = 40;
const REG_ONE: u64 = 1u64 << REG_SHIFT;
const REG_TOKEN_MASK: u64 = (1u64 << REG_SHIFT) - 1;
const REG_COUNT_MAX: u64 = (1u64 << 12) - 1;
const REG_COUNT_MASK: u64 = REG_COUNT_MAX << REG_SHIFT;
const RETIRE_GATE_SHIFT: u32 = 52;
const RETIRE_GATE_ONE: u64 = 1u64 << RETIRE_GATE_SHIFT;
const RETIRE_GATE_MAX: u64 = (1u64 << 12) - 1;
const RETIRE_GATE_MASK: u64 = RETIRE_GATE_MAX << RETIRE_GATE_SHIFT;
const _: () = {
    assert!((REG_TOKEN_MASK & REG_COUNT_MASK) == 0);
    assert!((REG_TOKEN_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_COUNT_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_TOKEN_MASK | REG_COUNT_MASK | RETIRE_GATE_MASK) == u64::MAX);
};

#[inline]
const fn reg_count(raw: u64) -> u64 {
    (raw & REG_COUNT_MASK) >> REG_SHIFT
}

#[inline]
const fn retire_gate_count(raw: u64) -> u64 {
    (raw & RETIRE_GATE_MASK) >> RETIRE_GATE_SHIFT
}

/// Panic-safe RAII guard holding one unit of [`RETIRE_GATE_ONE`] in [`REGISTERING`]
/// until the inline idle `drop(object)` has finished.
struct IdleRetireGateGuard;

impl Drop for IdleRetireGateGuard {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(RETIRE_GATE_ONE, Ordering::SeqCst);
    }
}

/// Lock-free idle retire gate acquisition.
///
/// Soundness under the `SeqCst` total order:
/// - `compare_exchange` increments `retire_gate_count` only when `reg_count == 0` (and below
///   [`RETIRE_GATE_MAX`]).
/// - Any submitter that exited `reg_count` earlier released [`DisarmRegisteringOnDrop`] strictly
///   after advancing [`STARTED`] in [`ActiveGuard::advance_started`] (or aborted in
///   [`ActiveGuard::drop`] under [`SUBMIT_WINDOW`] without submitting), so its [`STARTED`] update
///   is visible to the post-CAS `STARTED <= FINISHED` check.
/// - While `retire_gate_count > 0`, no new submitter can pass [`enter_submit_guard`]'s gate CAS,
///   so [`STARTED`] cannot advance and no new submission can begin using host resources until
///   [`IdleRetireGateGuard`] drops strictly after `drop(object)` completes.
#[inline]
fn try_enter_idle_retire_gate() -> Option<IdleRetireGateGuard> {
    if STARTED.load(Ordering::SeqCst) > FINISHED.load(Ordering::SeqCst) {
        return None;
    }
    let guard = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if reg_count(cur) != 0 || retire_gate_count(cur) >= RETIRE_GATE_MAX {
            return None;
        }
        if REGISTERING
            .compare_exchange(cur, cur + RETIRE_GATE_ONE, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break IdleRetireGateGuard;
        }
        std::hint::spin_loop();
    };
    if STARTED.load(Ordering::SeqCst) <= FINISHED.load(Ordering::SeqCst) {
        Some(guard)
    } else {
        drop(guard);
        None
    }
}

/// Moves the items of `list` that are ready to `done`, both in their order;
/// the rest stay in `list` (passing through `keep`, kept empty). Touches
/// nothing when none is ready.
fn drain_ready_in_place<T>(
    list: &mut Vec<T>,
    keep: &mut Vec<T>,
    done: &mut Vec<T>,
    mut is_ready: impl FnMut(&T) -> bool,
) {
    if list.is_empty() || !list.iter().any(&mut is_ready) {
        return;
    }
    keep.clear();
    for item in list.drain(..) {
        if is_ready(&item) {
            done.push(item);
        } else {
            keep.push(item);
        }
    }
    list.extend(keep.drain(..));
}

struct SubmitWindow {
    active: Vec<u64>,
    retired_contiguous: u64,
    retired_out_of_order: Vec<u64>,
    pending_retired: Vec<(u64, Retired)>,
    pending_release: Vec<ReleaseEntry>,
    /// [`drain_ready_in_place`]'s room for the pending lists' items that
    /// stay.
    keep_retired: Vec<(u64, Retired)>,
    keep_release: Vec<ReleaseEntry>,
}

impl SubmitWindow {
    const fn new() -> Self {
        Self {
            active: Vec::new(),
            retired_contiguous: 0,
            retired_out_of_order: Vec::new(),
            pending_retired: Vec::new(),
            pending_release: Vec::new(),
            keep_retired: Vec::new(),
            keep_release: Vec::new(),
        }
    }

    fn complete_token(&mut self, token: u64) {
        if let Some(pos) = self.active.iter().position(|&t| t == token) {
            self.active.swap_remove(pos);
        }
        if token == self.retired_contiguous + 1 {
            self.retired_contiguous = token;
            while let Some(pos) = self
                .retired_out_of_order
                .iter()
                .position(|&t| t == self.retired_contiguous + 1)
            {
                self.retired_out_of_order.swap_remove(pos);
                self.retired_contiguous += 1;
            }
        } else if token > self.retired_contiguous + 1 {
            self.retired_out_of_order.push(token);
        }
    }

    fn drain_ready(&mut self) -> (Vec<Retired>, Vec<ReleaseEntry>) {
        let settled = self.retired_contiguous;
        let ready_retired = if self.pending_retired.is_empty() {
            Vec::new()
        } else {
            let mut ready = Vec::new();
            drain_ready_in_place(
                &mut self.pending_retired,
                &mut self.keep_retired,
                &mut ready,
                |(need, _)| *need <= settled,
            );
            ready.into_iter().map(|(_, obj)| obj).collect()
        };
        let mut ready_release = Vec::new();
        drain_ready_in_place(
            &mut self.pending_release,
            &mut self.keep_release,
            &mut ready_release,
            |(need, ..)| *need <= settled,
        );
        (ready_retired, ready_release)
    }
}

static SUBMIT_WINDOW: Mutex<SubmitWindow> = Mutex::new(SubmitWindow::new());

struct DisarmRegisteringOnDrop;

impl Drop for DisarmRegisteringOnDrop {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(REG_ONE, Ordering::SeqCst);
    }
}

struct ActiveGuard {
    token: Option<u64>,
}

impl ActiveGuard {
    fn advance_started(mut self) -> u64 {
        let token = self.token.take().expect("active submit guard already consumed");
        let _disarm = DisarmRegisteringOnDrop;
        let (number, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            let number = STARTED.fetch_add(1, Ordering::SeqCst) + 1;
            win.complete_token(token);
            let (ready_retired, ready_release) = win.drain_ready();
            (number, ready_retired, ready_release)
        };
        stamp_ready_retirements(number, ready_retired, ready_release);
        number
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        let _disarm = DisarmRegisteringOnDrop;
        let (stamp, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            win.complete_token(token);
            let stamp = STARTED.load(Ordering::SeqCst);
            let (ready_retired, ready_release) = win.drain_ready();
            (stamp, ready_retired, ready_release)
        };
        if ready_retired.is_empty() && ready_release.is_empty() {
            return;
        }
        if stamp <= FINISHED.load(Ordering::SeqCst) {
            drop((ready_retired, ready_release));
        } else {
            stamp_ready_retirements(stamp, ready_retired, ready_release);
        }
    }
}

fn enter_submit_guard() -> ActiveGuard {
    let mut spins = 0u32;
    let token = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if retire_gate_count(cur) != 0 || reg_count(cur) >= REG_COUNT_MAX {
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        assert!((cur & REG_TOKEN_MASK) < REG_TOKEN_MASK, "REGISTERING token overflow");
        if REGISTERING
            .compare_exchange(cur, cur + REG_ONE + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break (cur & REG_TOKEN_MASK) + 1;
        }
        std::hint::spin_loop();
    };
    let guard = ActiveGuard { token: Some(token) };
    let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    win.active.push(token);
    drop(win);
    guard
}

fn stamp_ready_retirements(
    stamp: u64,
    ready_retired: Vec<Retired>,
    ready_release: Vec<ReleaseEntry>,
) {
    if !ready_retired.is_empty() {
        let drop_now = {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_retired
            } else {
                let count = ready_retired.len();
                retired.extend(stamp, ready_retired);
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
    if !ready_release.is_empty() {
        let drop_now = {
            let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_release
            } else {
                let count = ready_release.len();
                retired.extend(stamp, ready_release.into_iter().map(|(_, bytes, obj)| (stamp, bytes, obj)));
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
}

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// The graphics queue's lists of the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::small_send`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: Mutex<Vec<SmallList>> = Mutex::new(Vec::new());

/// The copy queue's lists ([`Host::copy_send`]), each with the submission
/// it went ahead of and the lease of the allocator it was recorded from:
/// given back, and the list used again, once that submission has finished
/// ([`FINISHED`]), which its queue ran behind the list's copies.
type CopyList = (u64, Option<crate::allocators::Lease>, ID3D12GraphicsCommandList);
static COPY_LISTS: Mutex<Vec<CopyList>> = Mutex::new(Vec::new());

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small(number: u64, (lease, list): Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    lease.closed();
    SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list, held));
}

/// Keeps `copy`, closed and sent ahead of submission `number` on the copy
/// queue ([`COPY_LISTS`]).
fn keep_copy(number: u64, (lease, list): Small) {
    lease.closed();
    COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list));
}

/// Copies were sent to the copy queue ([`Host::copy_send`]) that its fence
/// is not yet signalled behind: signalled where the next host submission's
/// queue goes behind them ([`Host::behind_copies`]).
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);


/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp {
    pub(crate) to: ID3D12Resource,
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// Disjoint ranges `[from, to)` of one buffer by their start, those that
/// touch joined.
/// Borrowed equivalent of [`CopyUp`] so callers can submit without cloning
/// `ID3D12Resource` COM pointers per copy.
pub(crate) struct CopyRef<'a> {
    pub(crate) to: &'a ID3D12Resource,
    pub(crate) from: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

#[derive(Default)]
struct Spans(std::collections::BTreeMap<u64, u64>);

impl Spans {
    /// Adds `[from, to)` unless one range already holds all of it (larpcity
    /// #2214): the range found for that answer is the one a new range joins
    /// on its left, and it grows where it lies.
    fn add_if_uncovered(&mut self, from: u64, mut to: u64, scratch: &mut Vec<u64>) -> bool {
        use std::ops::Bound::{Excluded, Included};
        let mut grown = None;
        if let Some((&left, end)) = self.0.range_mut(..=from).next_back() {
            if *end >= to {
                return false;
            }
            if *end >= from {
                *end = to;
                grown = Some(left);
            }
        }
        // Ranges never touch one another, so one taken in here reaches no
        // further one.
        scratch.clear();
        scratch.extend(self.0.range((Excluded(from), Included(to))).map(|(&a, _)| a));
        if grown.is_some() && scratch.is_empty() {
            return true;
        }
        for &a in scratch.iter() {
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(grown.unwrap_or(from), to);
        true
    }

    /// Adds `[from, to)` unless a range shares a byte with it, which leaves
    /// the ranges as they were. Only the two ranges next to it can touch it.
    fn add_if_apart(&mut self, from: u64, mut to: u64) -> bool {
        let start = match self.0.range(..to).next_back() {
            Some((_, &end)) if end > from => return false,
            Some((&left, &end)) if end == from => left,
            _ => from,
        };
        if let Some(right) = self.0.remove(&to) {
            to = right;
        }
        self.0.insert(start, to);
        true
    }
}

mod copy_plan;
pub(crate) mod priority;
mod copy_stream;
mod record;

/// The copies `copies` in the order they were taken, as the copy
/// queue's runs: indices into `copies`, in order. The same bytes are the
/// same offsets of the same buffer (the destinations are buffers of their
/// own: no two alias). A copy all of whose bytes later copies write is left
/// out (those hold later bytes); a copy that writes a byte an earlier copy
/// of the run writes begins the next run, which the queue runs after it.
fn copy_runs(copies: &[CopyRef<'_>]) -> Vec<Vec<usize>> {
    copy_runs_core(copies.len(), |i| {
        let c = &copies[i];
        (c.to.as_raw() as usize, c.at, c.len)
    })
}

#[derive(Default)]
struct GenSpans {
    gen_id: u32,
    spans: Spans,
}

// Adapted from CNF-Larp (72dadfb). Prove that each destination is written
// in ascending, disjoint spans. Different buffers may be interleaved.
// Bound the scan's per-item work and keep the existing planner for all
// other cases, including empty and overflowing spans.
fn ordered_copies(items: &[(usize, u64, u64, u32)]) -> bool {
    let mut ends = [(0usize, 0u64); 8];
    let mut used = 0;
    for &(id, at, end, _) in items {
        if end <= at || end == u64::MAX {
            return false;
        }
        if let Some((_, last)) = ends[..used].iter_mut().find(|(key, _)| *key == id) {
            if at < *last {
                return false;
            }
            *last = end;
        } else {
            if used == ends.len() {
                return false;
            }
            ends[used] = (id, end);
            used += 1;
        }
    }
    true
}

fn copy_runs_core(n: usize, get: impl Fn(usize) -> (usize, u64, u64)) -> Vec<Vec<usize>> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    thread_local! {
        static COPY_RUNS_SCRATCH: std::cell::RefCell<(
            Vec<(usize, u64, u64, u32)>,
            Vec<u8>,
            Spans,
            FastMap<usize, GenSpans>,
            Vec<u64>,
            u32,
        )> = std::cell::RefCell::new((
            Vec::new(),
            Vec::new(),
            Spans::default(),
            FastMap::default(),
            Vec::new(),
            0,
        ));
    }
    COPY_RUNS_SCRATCH.with(|cell| {
        let (items, state, cluster_spans, run_map, scratch, gen_ctr) = &mut *cell.borrow_mut();
        items.clear();
        if items.capacity() < n {
            items.reserve(n - items.capacity());
        }
        let mut any_zero = false;
        for i in 0..n {
            let (to, at, len) = get(i);
            if len == 0 {
                any_zero = true;
            }
            items.push((to, at, at.saturating_add(len), i as u32));
        }
        if n >= 16 && ordered_copies(items) {
            return vec![(0..n).collect()];
        }
        // Sort by (buffer, start offset) so overlapping intervals on the same
        // buffer are contiguous connected components.
        items.sort_unstable_by_key(|&(to, at, _, _)| (to, at));

        // 0 = dropped (covered by later copies), 1 = kept & disjoint, 2 = kept & clustered.
        state.clear();
        state.resize(n, 1);
        let mut any_clustered = false;
        let mut kept_count = n;

        let mut start = 0usize;
        while start < n {
            let to = items[start].0;
            let mut max_end = items[start].2;
            let mut end = start + 1;
            while end < n && items[end].0 == to {
                let cur_at = items[end].1;
                if cur_at < max_end || (any_zero && cur_at <= max_end) {
                    if items[end].2 > max_end {
                        max_end = items[end].2;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let clen = end - start;
            if clen == 1 {
                // Singleton: cannot be covered by or conflict with any other copy.
            } else if clen == 2 && !any_zero {
                let mut a = items[start];
                let mut b = items[start + 1];
                if a.3 > b.3 {
                    std::mem::swap(&mut a, &mut b);
                }
                // `a` is earlier than `b`.
                if b.1 <= a.1 && b.2 >= a.2 {
                    state[a.3 as usize] = 0;
                    kept_count -= 1;
                    // `b` is now alone in this component; stays `1` (disjoint).
                } else {
                    state[a.3 as usize] = 2;
                    state[b.3 as usize] = 2;
                    any_clustered = true;
                }
            } else if !any_zero
                && items[start].1 == items[end - 1].1
                && max_end != u64::MAX
                && items[start..end].iter().all(|item| item.2 == max_end)
            {
                // Sorted starts agree at both ends, and every write ends at
                // max_end. Only the last input write survives. The sort is
                // unstable, so take the greatest original index explicitly.
                let mut last = 0;
                for &(_, _, _, idx) in &items[start..end] {
                    state[idx as usize] = 0;
                    last = last.max(idx as usize);
                }
                state[last] = 1;
                kept_count -= clen - 1;
            } else {
                let cluster = &mut items[start..end];
                cluster.sort_unstable_by(|a, b| b.3.cmp(&a.3));
                cluster_spans.0.clear();
                let mut survivors = 0usize;
                let mut last_survivor = 0usize;
                for &(_, at, end_at, idx) in cluster.iter() {
                    if cluster_spans.add_if_uncovered(at, end_at, scratch) {
                        survivors += 1;
                        last_survivor = idx as usize;
                    } else {
                        state[idx as usize] = 0;
                        kept_count -= 1;
                    }
                }
                if survivors >= 2 {
                    for &(_, _, _, idx) in cluster.iter() {
                        if state[idx as usize] != 0 {
                            state[idx as usize] = 2;
                        }
                    }
                    any_clustered = true;
                } else if survivors == 1 {
                    // Only one copy survived in this component: disjoint in pass 2.
                    state[last_survivor] = 1;
                }
            }
            start = end;
        }

        if kept_count == 0 {
            return Vec::new();
        }
        if !any_clustered {
            let mut only = Vec::with_capacity(kept_count);
            for (i, &st) in state.iter().enumerate() {
                if st != 0 {
                    only.push(i);
                }
            }
            return vec![only];
        }

        // General pass 2: only clustered copies (`state == 2`) touch `run_map`.
        // Generation tagging avoids freeing `BTreeMap`s on every run split.
        *gen_ctr = gen_ctr.wrapping_add(1);
        if *gen_ctr == 0 {
            run_map.clear();
            *gen_ctr = 1;
        }
        // A copy was kept, so the first run has one.
        let mut runs = vec![Vec::new()];
        for i in 0..n {
            let st = state[i];
            if st == 0 {
                continue;
            }
            if st == 2 {
                let (to, at, len) = get(i);
                let end_at = at.saturating_add(len);
                let entry = run_map.entry(to).or_default();
                if entry.gen_id != *gen_ctr {
                    entry.spans.0.clear();
                    entry.gen_id = *gen_ctr;
                }
                if !entry.spans.add_if_apart(at, end_at) {
                    runs.push(Vec::new());
                    *gen_ctr = gen_ctr.wrapping_add(1);
                    if *gen_ctr == 0 {
                        run_map.clear();
                        *gen_ctr = 1;
                    }
                    let first = run_map.entry(to).or_default();
                    first.gen_id = *gen_ctr;
                    first.spans.0.clear();
                    first.spans.0.insert(at, end_at);
                }
            }
            runs.last_mut().unwrap().push(i);
        }
        if run_map.capacity().saturating_mul(std::mem::size_of::<(usize, GenSpans)>()) > KEEP_BYTES {
            run_map.clear();
            run_map.shrink_to_fit();
        }
        runs
    })
}

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission and at
/// every frame begun. 0: not moved yet. A host object is noted as used at
/// every bind that names it (a clock read each showed in profiles), for an
/// idle time of seconds.
static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Whether [`Host::sweep`] should run [`sweep`] before a submission starts.
#[inline]
fn should_sweep_before_submit(behind: bool, now: u64, last_swept: u64) -> bool {
    !behind || now > last_swept + SWEEP_SETTLE_MS
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::shadow::let_go_idle();
    // The card's use past the target: copies of title memory in it are let
    // go by that much (256 MiB a second at most), the least recently asked
    // for first; one asked for again is made again, in the PC's memory
    // while the card is still past it.
    let over = crate::cardmem::over_target();
    if over > 0 {
        crate::shadow::let_go_pressed(over.min(256 << 20));
    }
    let finished = finished();
    let_go_finished_small(finished);
    crate::resource::let_go_placed(finished);
    crate::shadow::trim_uploads(finished, now);
    crate::heaps::trim_idle();
    crate::ownedslab::trim_idle();
}

/// The small lists whose submission has finished ([`SMALL_LISTS`]) give
/// back their allocators and the copies they name, outside the pool's lock
/// (an allocator's drop resets it), so that those copies can go
/// (`crate::shadow::let_go_idle`) with no small list asked for.
fn let_go_finished_small(finished: u64) {
    let mut released = Vec::new();
    {
        let mut pool = SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner());
        for (_, lease, _, held) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
            if lease.is_some() || !held.is_empty() {
                released.push((lease.take(), std::mem::take(held)));
            }
        }
    }
    drop(released);
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// The fewest slots [`make_slots`] shares with a second thread: fewer cost
/// less than the thread's turn.
const SLOTS_SHARED_FEWEST: usize = 64;

/// Makes the host slots at `handles` with `make`, a drain's on the
/// submitting thread (vodka #949, larpcity #5698): a drain made 150 to 800
/// of them in a frame the title streamed in, one after another, the card
/// idle meanwhile. From [`SLOTS_SHARED_FEWEST`] on, one of the kept threads
/// (`crate::shadow::wide_run`) makes them too: each of the two takes the
/// next slot of the list, and this returns when all are made, so every slot
/// is made before anything the submission sends after, as before. Each is
/// made from its record under its slot's lock, as any thread's making is
/// (`crate::descriptor::host::HostHeap::make_from`).
///
/// The views a thread makes of placed textures for them are made once each
/// and copied to the slots that show the same one
/// (`crate::descriptor::host::remade_together`): the slots that show one
/// mip handle mostly ask for the same view of the same texture.
fn make_slots(handles: Vec<u64>, make: fn(u64)) {
    if handles.len() < SLOTS_SHARED_FEWEST {
        crate::descriptor::host::remade_together(|| {
            for handle in handles {
                make(handle);
            }
        });
        return;
    }
    let shared = std::sync::Arc::new((handles, std::sync::atomic::AtomicUsize::new(0)));
    let job = || {
        let shared = shared.clone();
        Box::new(move || {
            crate::descriptor::host::remade_together(|| {
                while let Some(&handle) = shared.0.get(shared.1.fetch_add(1, Ordering::Relaxed)) {
                    make(handle);
                }
            });
        }) as Box<dyn FnOnce() + Send>
    };
    // (This thread runs the first and, if no kept thread took it, the second.)
    crate::shadow::wide_run(crate::shadow::Work::UNPRICED, vec![job(), job()]);
}


/// [`retire`] for the upload buffers a drain's copies read, each held once.
/// The copies of a streaming burst are cut from a few upload buffers (an
/// arena of `crate::texevents` holds hundreds), and each copy names its
/// buffer: retired one by one, a burst's thousands of copies took the retire
/// lock once each for the same few buffers. One reference holds a buffer as
/// well as many: the others are dropped here, and the buffers go as one
/// entry.
fn retire_each_once(buffers: impl IntoIterator<Item = ID3D12Resource>) {
    let mut seen = FastSet::default();
    let once: Vec<ID3D12Resource> = buffers.into_iter().filter(|b| seen.insert(b.as_raw() as usize)).collect();
    if !once.is_empty() {
        retire(once);
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    retire_into(
        object,
        &RETIRED,
        |win, token, object| win.pending_retired.push((token, Retired(Box::new(object)))),
        |_, object| Retired(Box::new(object)),
    );
}

/// [`retire`]'s steps for one kind of retired list: dropped at once when no
/// submission is running; queued behind a submission still registering
/// (`pend`, under the submit window's lock); else queued in `list` behind
/// the last started, unless it finished meanwhile.
fn retire_into<T, E>(
    object: T,
    list: &Mutex<Retirements<E>>,
    pend: impl FnOnce(&mut SubmitWindow, u64, T),
    entry: impl FnOnce(u64, T) -> E,
) {
    if let Some(_gate) = try_enter_idle_retire_gate() {
        drop(object);
        return;
    }
    let started = {
        let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let last_token = REGISTERING.load(Ordering::SeqCst) & REG_TOKEN_MASK;
        if last_token > win.retired_contiguous {
            pend(&mut win, last_token, object);
            return;
        }
        STARTED.load(Ordering::SeqCst)
    };
    if started <= FINISHED.load(Ordering::SeqCst) {
        drop(object);
        return;
    }
    let drop_now = {
        let mut retired = list.lock().unwrap_or_else(|e| e.into_inner());
        if started <= FINISHED.load(Ordering::SeqCst) {
            Some(object)
        } else {
            retired.push(started, entry(started, object));
            RETIRED_QUEUED.fetch_add(1, Ordering::SeqCst);
            None
        }
    };
    if let Some(object) = drop_now {
        drop(object);
    }
}

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs) whose `Drop` performs only COM `Release()` / memory free —
/// never completion side effects such as `rt::Remake`.
type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
static RETIRED_RELEASE: Mutex<Retirements<ReleaseEntry>> = Mutex::new(Retirements::new());
/// Approximate upload bytes currently queued in `larp-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
static REAPER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const REAPER_BYTE_BUDGET: usize = 256 * 1024 * 1024;

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    retire_into(
        object,
        &RETIRED_RELEASE,
        |win, token, object| win.pending_release.push((token, bytes, Box::new(object))),
        |started, object| (started, bytes, Box::new(object) as Box<dyn std::any::Any + Send>),
    );
}

/// Raises the calling thread, one of the layer's own that the title's frame
/// waits for, to `THREAD_PRIORITY_HIGHEST`: where the title runs its
/// fourteen job threads and the layer the title's recording threads
/// (`crate::list`'s `recording_priority`), together more threads than the
/// machine has processors. Left at normal priority such a thread ran only
/// once one of those slept, and whoever waited for it (a recording thread
/// for the heap pass's jobs, the submit thread for a flight to land or a
/// list to come back) waited as long: in the profile of play a recording
/// thread stood 1 to 1.5 ms in `shadow::wide` on a third of the frames.
/// These threads sleep until they are given work, so they take no time
/// from the title's otherwise.
pub(crate) fn frame_priority() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST};
    // SAFETY: the pseudo-handle of this thread.
    let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
}

fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>> =
        OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<ReleaseEntry>)>(64);
        std::thread::Builder::new()
            .name("larp-reaper".into())
            .spawn(move || {
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                while let Ok((bytes, batch)) = rx.recv() {
                    let _span = crate::prof::span(crate::prof::Site::Reaper);
                    drop(batch);
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `larp-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise.
fn bury(finished: u64) {
    let done: Vec<Retired> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            Vec::new()
        } else {
            let done = retired.take_due(finished);
            if !done.is_empty() {
                RETIRED_QUEUED.fetch_sub(done.len(), Ordering::SeqCst);
            }
            done
        }
    };
    drop(done);
    let release_done: Vec<ReleaseEntry> = {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            return;
        }
        let done = retired.take_due(finished);
        if !done.is_empty() {
            RETIRED_QUEUED.fetch_sub(done.len(), Ordering::SeqCst);
        }
        done
    };
    if release_done.is_empty() {
        return;
    }
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    reap(batch_bytes, release_done);
}

/// Immediately offloads an already-settled release-only object to `larp-reaper`
/// when within budget; else drops inline.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    reap(bytes, vec![(0, bytes, Box::new(object))]);
}

/// Hands `batch` (`bytes` of uploads) to `larp-reaper` when within its
/// budget; else drops it inline.
fn reap(bytes: usize, batch: Vec<ReleaseEntry>) {
    if bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) <= REAPER_BYTE_BUDGET {
            if let Err(
                std::sync::mpsc::TrySendError::Full((bytes, batch))
                | std::sync::mpsc::TrySendError::Disconnected((bytes, batch)),
            ) = tx.try_send((bytes, batch))
            {
                if bytes != 0 {
                    REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(batch);
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}


/// What the runtime does when the host GPU fails for good: say why and end
/// the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (`larp_hle`'s ending of the run).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed and the removal reason.
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
        }
    }
    tracing::error!("{text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
static HOST: OnceLock<Option<Host>> = OnceLock::new();

pub(crate) fn initialized<T>(cell: &OnceLock<Option<T>>) -> Option<&T> {
    cell.get().and_then(Option::as_ref)
}

/// The host, if another caller has already created it.
pub(crate) fn host_if_initialized() -> Option<&'static Host> {
    initialized(&HOST)
}

pub(crate) fn host() -> Option<&'static Host> {
    let host = HOST
        .get_or_init(|| match create() {
            Ok(host) => {
                crate::query::prewarm(&host.device);
                Some(host)
            }
            Err(e) => {
                tracing::error!(error = %e, "host device: no D3D12 device; command lists will not run");
                None
            }
        })
        .as_ref();
    // The thread of memory made ahead starts once the host is published, so
    // its first jobs find it (and the card's budget) there.
    if host.is_some() {
        crate::ahead::start_once();
    }
    host
}

/// Native driver blob compatibility for the adapter selected by D3D12.
pub(crate) fn windows_pipeline_identity(adapter: &IDXGIAdapter3) -> Option<WindowsIdentity> {
    // SAFETY: the live adapter fills a descriptor with value fields.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    // The LUID addresses this adapter in the current boot. Windows returns a
    // device interface path, which identifies the instance across boots.
    let mut name = DISPLAYCONFIG_ADAPTER_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
            size: size_of::<DISPLAYCONFIG_ADAPTER_NAME>() as u32,
            adapterId: desc.AdapterLuid,
            id: 0,
        },
        ..Default::default()
    };
    // SAFETY: the header starts a writable packet of its declared size.
    let status = unsafe { DisplayConfigGetDeviceInfo((&raw mut name).cast()) };
    if status != 0 {
        return None;
    }
    let end = name.adapterDevicePath.iter().position(|&unit| unit == 0).filter(|&end| end != 0)?;
    let identity_name = &name.adapterDevicePath[..=end];
    // SAFETY: DXGI accepts this IID to report the selected adapter's driver
    // package version, shared by its D3D9, D3D11 and D3D12 UMDs since WDDM 2.3.
    let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .ok()? as u64;
    adapter_identity(&desc, identity_name, driver)
}

fn adapter_identity(desc: &DXGI_ADAPTER_DESC1, name: &[u16], driver: u64) -> Option<WindowsIdentity> {
    let end = name.iter().position(|&unit| unit == 0).filter(|&end| end != 0)?;
    let mut hash = blake3::Hasher::new();
    for id in [desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision] {
        hash.update(&id.to_le_bytes());
    }
    for &unit in &name[..end] {
        let unit = u8::try_from(unit).map_or(unit, |ascii| u16::from(ascii.to_ascii_lowercase()));
        hash.update(&unit.to_le_bytes());
    }
    Some(WindowsIdentity { adapter: *hash.finalize().as_bytes(), driver })
}

fn create() -> windows::core::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        let device = create_host_device()?;
        crate::bgidle::start();
        // Before anything else has a static sampler.
        crate::pipeline::samplers::prime(&device);
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::COMPUTE_TYPE,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_COPY,
            ..Default::default()
        })?;
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let event = CreateEventW(None, false, false, None)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        set_windows_identity(adapter.as_ref().and_then(|adapter| windows_pipeline_identity(adapter)));
        let neutral = make_neutral_texture(&device, &queue)?;
        let device10 = device.cast()?;
        Ok(Host {
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: Mutex::new([0; 2]),
            event,
            rtv_size,
            presenter: Mutex::new(None),
            adapter,
            neutral,
            device10,
        })
    }
}

/// [`Host::neutral`]: a 1x1 `R8G8B8A8_UNORM` texture of mid-grey (0x80)
/// with alpha 0, its texel copied on `queue` (the graphics queue, before anything else is
/// sent to it) and taken to the shader-read state there; waited for.
unsafe fn make_neutral_texture(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> windows::core::Result<ID3D12Resource> {
    const READ: D3D12_RESOURCE_STATES =
        D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);
    let buffer = |heap, state, len: u64| -> windows::core::Result<ID3D12Resource> {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: len,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                state,
                None,
                &mut made,
            )
        }?;
        made.ok_or_else(windows::core::Error::empty)
    };
    // SAFETY: objects made here, alive until the fence is reached.
    unsafe {
        let mut made: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 1,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST,
            None,
            &mut made,
        )?;
        let made = made.ok_or_else(windows::core::Error::empty)?;
        let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, 256)?;
        let mut data = std::ptr::null_mut();
        from.Map(0, None, Some(&mut data))?;
        // Grey with no alpha: a texture not there yet covers nothing.
        data.cast::<[u8; 4]>().write([0x80, 0x80, 0x80, 0x00]);
        from.Unmap(0, None);
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(made.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let source = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::ManuallyDrop::new(Some(from.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                        Width: 1,
                        Height: 1,
                        Depth: 1,
                        RowPitch: 256,
                    },
                },
            },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &source, None);
        drop(std::mem::ManuallyDrop::into_inner(to.pResource));
        drop(std::mem::ManuallyDrop::into_inner(source.pResource));
        list.ResourceBarrier(&[transition(&made, D3D12_RESOURCE_STATE_COPY_DEST, READ)]);
        list.Close()?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        crate::residency::gate(&queue);
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        queue.Signal(&fence, 1)?;
        // (No event: returns once the fence is reached.)
        fence.SetEventOnCompletion(1, HANDLE::default())?;
        Ok(made)
    }
}

/// The device on the high-performance adapter (the owner's RTX 5080).
unsafe fn create_host_device() -> windows::core::Result<ID3D12Device> {
    let factory = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }?;
    let adapter = unsafe { factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE) }?;
    let mut device: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }?;
    device.ok_or_else(windows::core::Error::empty)
}

/// Places of a list's `held_lately`. (At 8, by the address's bits above 6,
/// a list's copies fell on each other's places and most asks took the lock:
/// `hold_copy` was 1.5% of the recording threads' time in play.) Two places
/// for each of the 64 an address falls on, the copy held last first: two
/// copies on one place, asked for in turn, no longer take the lock at
/// every ask ([`held_lately`], [`held_now`]).
const HELD_LATELY: usize = 128;

/// Whether `copy` is at one of its two places in a list's `held_lately`
/// (or `read_lately`, laid out the same).
#[inline(always)]
fn held_lately(lately: &[std::sync::atomic::AtomicUsize; HELD_LATELY], copy: usize) -> bool {
    let place = place_of_64(copy) * 2;
    lately[place].load(Ordering::Relaxed) == copy || lately[place + 1].load(Ordering::Relaxed) == copy
}

/// `copy` is held (the list's `deferred` is locked and has it), or read
/// last (`read_lately`): it takes the first of its two places, and the copy
/// that was there the second.
#[inline]
fn held_now(lately: &[std::sync::atomic::AtomicUsize; HELD_LATELY], copy: usize) {
    let place = place_of_64(copy) * 2;
    let before = lately[place].load(Ordering::Relaxed);
    if before != 0 {
        lately[place + 1].store(before, Ordering::Relaxed);
    }
    lately[place].store(copy, Ordering::Relaxed);
}

/// Places of a list's `read_lately`: two for each of the 64 a copy's
/// address falls on, as in `held_lately`, so two textures read in turn that
/// fall on one place both skip the lock.
const READ_LATELY: usize = HELD_LATELY;

/// Places of a list's `kept_lately`.
const KEPT_LATELY: usize = 64;

/// The place among 64 of the thing at `address`.
fn place_of_64(address: usize) -> usize {
    address.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58
}
const _: () = assert!(HELD_LATELY == 2 * 64 && READ_LATELY == 2 * 64 && KEPT_LATELY == 64);

/// `states` as a barrier of a list names them: a list of the compute type
/// (`compute`) takes constant buffer, unordered access, non-pixel shader
/// read, indirect argument, the copies and ray tracing structures, and does
/// not close with any other.
fn listed(compute: bool, states: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_STATES {
    const COMPUTE_STATES: i32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;
    if compute { D3D12_RESOURCE_STATES(states.0 & COMPUTE_STATES) } else { states }
}

/// Whether a list of ours is of the compute type.
fn is_compute(list: &ID3D12GraphicsCommandList) -> bool {
    // SAFETY: a plain query on a live list.
    unsafe { list.GetType() == crate::queues::COMPUTE_TYPE }
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    /// The list, its prelude and its list behind are of the compute type,
    /// for host queue `crate::queues::COMPUTE` alone; else direct.
    pub(crate) compute: bool,
    /// The list; borrowed for calls by [`HostList::list`], which first has
    /// its captured commands issued (`record`).
    raw: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    raw7: ID3D12GraphicsCommandList7,
    /// The list's captured commands on their way to it (`crate::record`).
    stream: std::sync::Arc<crate::record::Stream>,
    /// Nothing recorded since the list's last copy between a depth texture
    /// and its twin can have changed a texture's contents: no draw, no
    /// dispatch, and no borrow of the list but that copy's own
    /// (`host::record`). While it holds, `twin_proofs` stand.
    unchanged: std::sync::atomic::AtomicBool,
    /// The ranges of depth textures and their twins the list's copies made
    /// equal ([`HostList::twin_copy`]).
    twin_proofs: Mutex<crate::twinproof::Proofs>,
    /// Work for submission time, in recorded order.
    deferred: Mutex<Deferred>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no lock. Written with `deferred` locked, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    held_lately: [std::sync::atomic::AtomicUsize; HELD_LATELY],
    /// Objects the list keeps (`Deferred::kept`), each at the place its
    /// interface pointer falls on, 0 for none: [`HostList::keep`] of one of
    /// them returns with no lock (a pipeline and its root signature are
    /// kept at every change of pipeline, the view heap at every change of
    /// heaps). Written and emptied as `held_lately` is.
    kept_lately: [std::sync::atomic::AtomicUsize; KEPT_LATELY],
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated_all`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    named: Mutex<FastMap<usize, Named>>,
    /// Textures whose last use by the list is a read (`Named::last` is
    /// [`TEXTURE_READ`]), each at one of the two places its copy's address
    /// falls on ([`held_lately`]), 0 for none: another read of one of them changes nothing, and
    /// [`HostList::uses`] returns with no lock (a write of any texture has
    /// every table that reads textures note its reads again, `crate::draw`'s
    /// `Seen`). Written by the thread that records the list; emptied with
    /// `named`.
    read_lately: [std::sync::atomic::AtomicUsize; READ_LATELY],
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: host copy, subresource range, host layout. Applied
    /// to the textures when the list is submitted
    /// ([`HostList::layouts_submitted`]).
    entries: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32)>>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    away: Mutex<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// True when `away` may be non-empty, so `own_back` skips locking `away`
    /// on lists that never moved an owned texture.
    has_away: std::sync::atomic::AtomicBool,
    /// True when `deferred.open_uses` may be non-empty, so `take_open_uses`
    /// skips locking `deferred` on lists with zero open write-lock uses.
    has_open_uses: std::sync::atomic::AtomicBool,
    /// Lock-free flag for [`HostList::end_at_write`] / [`HostList::ends_at_write`].
    has_ends_at_write: std::sync::atomic::AtomicBool,
    /// True after a buffer/global barrier was recorded on the list, so
    /// [`HostList::skippable_after_steps`] does not skip submitting a list that
    /// carries barriers.
    has_barrier: std::sync::atomic::AtomicBool,
    /// The list's last ray-tracing builds are owed their closing wait
    /// (`crate::rt::Owed`, in `rt_run`): recorded before anything else the
    /// list records ([`HostList::rt_settle`]). Only while the list records.
    pub(crate) rt_owed: std::sync::atomic::AtomicBool,
    pub(crate) rt_run: Mutex<crate::rt::Owed>,
    /// True for title-owned command lists created by `crate::list`; false for
    /// internal layer lists (`present`, `rt`), which
    /// record commands directly onto the host list without touching `deferred`.
    title: bool,
    /// True after the list has been opened for recording and not yet cleared
    /// by `clear()`, so `reset()` skips a redundant second `clear()` on lists
    /// already cleared in `release()`.
    dirty: std::sync::atomic::AtomicBool,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    twins: Mutex<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The twin `twins` took last, 0 for none: [`HostList::holds_twin`] of
    /// it returns with no lock. Written and emptied with `twins` locked.
    twin_lately: std::sync::atomic::AtomicUsize,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pass_state: std::sync::atomic::AtomicBool,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    uses_changed: std::sync::atomic::AtomicU64,
    texture_writes: std::sync::atomic::AtomicU64,
    /// The list that runs just before this one with the fills done on the
    /// card ([`fill_late`]), made when the list first has such fills:
    /// most lists never have one.
    prelude: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    behind: OnceLock<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list, its prelude and its list
    /// behind were last recorded from ([`LEASE_LIST`], [`LEASE_PRELUDE`],
    /// [`LEASE_BEHIND`]), held until that recording is done with: the list
    /// is opened again, given back ([`HostList::release`]) or dropped. The
    /// list's is `None` once given back: it holds nothing to run then.
    leases: Mutex<[Option<crate::allocators::Lease>; 3]>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// A device-local buffer constant buffer views of the list read, filled by copies on the card ([`HostList::card_constants`]):
    /// the buffer, the bytes used, and whether it is in the constant buffer
    /// state (it decays to the common state when a submission has run).
    card_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// As `card_constants`: the constants bound by address whose view ends before what the
    /// program reads, with zeros behind them ([`HostList::zero_tailed`]).
    tailed_constants: Mutex<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    card_reads: Held<(usize, usize, usize)>,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    repeat: std::sync::atomic::AtomicU8,
    /// With [`fill_late`]: fills of this submission done on the card, in its
    /// prelude: the scratch chunk and the offset in it, the host copy and
    /// the offset in its buffer, the bytes.
    card_fills: Mutex<Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    card_declared: Held<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    card_closed: Held<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    id: std::sync::atomic::AtomicU64,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    refresh_epoch: std::sync::atomic::AtomicU64,
    /// The title's occlusion queries recorded into it (`crate::query`).
    queries: crate::query::OnList,
    /// The pair of the card's timestamps that brackets the list's run, for
    /// the performance panel (`crate::hud`): taken where the list is opened
    /// while the panel shows, [`crate::hud::NO_STAMP`] for none.
    stamp: std::sync::atomic::AtomicU32,
    /// The list's block of the pass profiler's timestamps and the pass it
    /// is in (`crate::gpuprof`).
    prof: crate::gpuprof::OnList,
    /// Which groups of fields the recording since the last
    /// [`HostList::clear`] wrote ([`touched`] bits, [`HostList::touch`]): a
    /// clear empties those alone, and a reader of a group never written
    /// takes no lock ([`HostList::may_hold`]).
    touched: std::sync::atomic::AtomicU16,
    /// The bytes of ray-tracing structures the list's commands read and
    /// write (`crate::rt`), for the order between the host queues
    /// ([`Touch`]).
    structures: Mutex<StructureAccess>,
    /// The top level whose trace the list noted last (its card address, 0
    /// for none): [`HostList::structure_traced`] of it again takes no lock.
    /// Emptied with `structures`.
    traced_lately: std::sync::atomic::AtomicU64,
    /// What the list has to do with the buffer-view passes of the view
    /// heaps it reads by index (`crate::heappass`): per heap, the pass it
    /// ran, relied on or was recorded beside.
    heap_passes: Mutex<Vec<crate::heappass::Mark>>,
}

/// The joined byte ranges (card addresses) of the bottom levels a top
/// level's instances may name, with their positions' copies: what a trace
/// of the top level, or a build of it, may read under it.
pub(crate) type Under = std::sync::Arc<[(usize, usize)]>;

/// What a list's commands do with ray-tracing structure bytes
/// ([`HostList::structures`]): the card address ranges its builds, updates
/// and copies write, those its traces and copies read, and the bottom
/// levels under the top levels it traces or builds.
///
/// The structures lie in buffers both host queues use, and no state or
/// layout orders them: with submissions sent ahead on two queues, a trace on
/// one could start while a build on the other still writes the structure,
/// unless the title's own fences happened to order them.
#[derive(Default)]
struct StructureAccess {
    reads: Vec<(usize, usize)>,
    writes: Vec<(usize, usize)>,
    under: Vec<Under>,
}

/// [`StructureAccess`] of a submission's lists together ([`Touch`]), its
/// ranges sorted and joined.
#[derive(Default)]
struct StructureBytes {
    reads: Vec<(usize, usize)>,
    writes: Vec<(usize, usize)>,
    under: Vec<Under>,
}

impl StructureBytes {
    /// Whether one of the two writes structure bytes the other reads,
    /// writes or reaches under a top level. Two that only read meet
    /// nothing.
    fn meet(&self, other: &StructureBytes) -> bool {
        self.writes_into(other) || other.writes_into(self)
    }

    fn writes_into(&self, other: &StructureBytes) -> bool {
        self.writes.iter().any(|&(from, to)| {
            touches(&other.reads, from, to) || touches(&other.writes, from, to) || other.under.iter().any(|u| touches(u, from, to))
        })
    }
}

/// The groups of a list's fields a recording may write
/// ([`HostList::touched`]).
mod touched {
    /// `named` and `read_lately`.
    pub(super) const NAMED: u16 = 1 << 0;
    pub(super) const ENTRIES: u16 = 1 << 1;
    pub(super) const AWAY: u16 = 1 << 2;
    /// `twins` and `twin_lately`.
    pub(super) const TWINS: u16 = 1 << 3;
    pub(super) const CARD_FILLS: u16 = 1 << 4;
    pub(super) const CARD_CONSTANTS: u16 = 1 << 5;
    pub(super) const SCRATCH: u16 = 1 << 6;
    /// `held_lately` and `kept_lately`.
    pub(super) const LATELY: u16 = 1 << 7;
    /// `structures` and `traced_lately`.
    pub(super) const STRUCTURES: u16 = 1 << 8;
    pub(super) const HEAP_PASSES: u16 = 1 << 9;
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The places in [`HostList::leases`].
const LEASE_LIST: usize = 0;
const LEASE_PRELUDE: usize = 1;
const LEASE_BEHIND: usize = 2;


/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

/// What a list does with a title texture ([`HostList::named`]).
struct Named {
    /// Held until the list is reset.
    _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet.
    last: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    write: bool,
    /// The title texture of the list's last use of it that is in
    /// [`Deferred`]'s `wrote` (0: none yet).
    wrote_noted: usize,
    /// How often the list wrote it so far: a command's write, a barrier of
    /// the title's to a layout it is written in, a copy from its twin.
    writes: u32,
    /// For the texture of a view placed in another's memory
    /// (`crate::texture::alias`): the host copy the list copied into it
    /// last and that copy's `writes` then (0: none yet).
    aliased: (usize, u32),
}

impl Named {
    fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, write: false, wrote_noted: 0, writes: 0, aliased: (0, 0) }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(crate) const PLANE_STEPS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(crate) const PLANE_FLOATS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours. A view lasts until
/// its list has run: the list holds the slots it took ([`PlaneLease`])
/// and gives them back at its reset. (Before, a ring of 256 slots came
/// round under a list not yet run once enough slices and mips were in
/// flight, and that list read another subresource's twin.)
const PLANE_VIEWS: u32 = 4096;

/// Slots of the pass's heap a list took, given back when the list lets
/// go of what it holds (after it has run, or without running).
struct PlaneLease(Vec<u32>);

impl Drop for PlaneLease {
    fn drop(&mut self) {
        if let Some(pass) = plane_pass() {
            pass.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner).append(&mut self.0);
        }
    }
}

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    /// The heap's slots no list holds.
    free: Mutex<Vec<u32>>,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                free: Mutex::new((0..PLANE_VIEWS).rev().collect()),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler at optimization level 3, as the indirect-argument clamp is
/// (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::{D3DCompile, D3DCOMPILE_OPTIMIZATION_LEVEL3};
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("larp"),
            None,
            None,
            entry,
            target,
            D3DCOMPILE_OPTIMIZATION_LEVEL3,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("shaders of ours: one did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

/// The compute pipeline of our shader `source` (`main`, cs_5_1) with
/// `root`.
pub(crate) fn compute_pipeline(
    device: &ID3D12Device,
    source: &str,
    root: &ID3D12RootSignature,
) -> windows::core::Result<ID3D12PipelineState> {
    let code = compile(source, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
    let _creating = crate::bgidle::creating();
    // SAFETY: the code and the root signature live through the call.
    unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })
    }
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    ///
    /// Made outside the lock: the pipelines are made ahead on a thread of
    /// their own ([`warm_plane_pipelines`]), and a title thread that needs
    /// one of them must not wait behind that thread making another. Two
    /// threads that need the same one at once may both make it; the first
    /// kept is used.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let find = |made: &[(bool, i32, Option<PlanePipeline>)]| {
            made.iter().find(|m| (m.0, m.1) == (steps, format.0)).map(|m| m.2.clone())
        };
        if let Some(pipeline) = find(&self.made.lock().unwrap_or_else(|e| e.into_inner())) {
            return pipeline;
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "depth planes: no pipeline to draw one from its twin; such planes stay as they are"
                );
                None
            }
        };
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(kept) = find(&made) {
            return kept;
        }
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: `range` lives through serialization inside
        // `root_signature_from_params`; the PSO points at live data.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root = root_signature_from_params(device, &[param])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let _creating = crate::bgidle::creating();
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: the list records
/// nothing of the title's after it, or has the title's state set again
/// (`HostList::pass_state_left`).
fn record_plane_pass(
    host_list: &HostList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let list = &host_list.list();
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let slices = u32::from(of.DepthOrArraySize);
    let mips = u32::from(of.MipLevels);
    if slices == 0 || mips == 0 {
        return;
    }
    // A slot per subresource, held by the list until it has run; with too
    // few free (many passes in flight), a heap of the pass's own, which the
    // list keeps as long: no subresource is left out.
    let count = slices * mips;
    let taken = {
        let mut free = pass.free.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let left = free.len().checked_sub(count as usize);
        left.map(|left| free.split_off(left))
    };
    let (views, cpu_start, gpu_start, slots) = match taken {
        Some(slots) => {
            let lease = PlaneLease(slots);
            let slots = lease.0.clone();
            host_list.hold(Box::new(lease));
            (pass.views.clone(), pass.cpu, pass.gpu, slots)
        }
        None => {
            // SAFETY: plain heap creation and queries.
            let Ok(views) = (unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: count,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }) else {
                return;
            };
            host_list.keep(&views);
            // SAFETY: plain queries.
            let (cpu, gpu) =
                unsafe { (views.GetCPUDescriptorHandleForHeapStart().ptr, views.GetGPUDescriptorHandleForHeapStart().ptr) };
            (views, cpu, gpu, (0..count).collect())
        }
    };
    let mut slots = slots.into_iter();
    // Bind invariant descriptor heap, root signature, PSO and topology once
    // before the (slice, mip) loop instead of re-binding on every subresource.
    // SAFETY: an open list; the heap lives until the list has run, the
    // pass's root signature and pipeline for the process.
    unsafe {
        list.SetDescriptorHeaps(&[Some(views)]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    for slice in 0..slices {
        for mip in 0..mips {
            let Some(slot) = slots.next() else { return };
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: cpu_start + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: gpu_start + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            }
        }
    }
}

/// The subresources of a depth plane of `mips` by `slices` that a twin copy
/// of `sub` (a barrier's range, as the title gave it) names: an index, every
/// one for `u32::MAX`, or each mip and slice of a range. (Upstream
/// larpcity/larp `17ee07f4`, #5563 / #5576, by hand.)
///
/// A range's count may be `u32::MAX` (all that remain), so its end is clamped
/// to the shape, not added past it, as in `HostTexture::stated`; an index or
/// range outside the shape names none. Slice by slice, mip by mip in each;
/// an index or every one as the indices of one slice 0.
fn twin_copy_indices(sub: [u32; 6], mips: u32, slices: u32) -> impl Iterator<Item = u32> {
    let (indices, slice_range) = match mips.checked_mul(slices) {
        None => (0..0, 0..0),
        Some(count) if sub[1] == 0 => match sub[0] {
            u32::MAX => (0..count, 0..1),
            index if index < count => (index..index + 1, 0..1),
            _ => (0..0, 0..0),
        },
        Some(_) => (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3]).min(slices)),
    };
    slice_range.flat_map(move |slice| indices.clone().map(move |mip| mip + slice * mips))
}

/// Records into `list` the copy of the subresources `sub` (a barrier's
/// range) of depth texture `depth` into its colour twin (`colour`) or of
/// the twin's into the depth texture, each side where a copy may read or
/// write it: textures of one size in one format family, which the host
/// copies as they are; or, for the twin of a stencil plane, that plane
/// alone and whole, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &crate::resource::HostTexture,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) {
    let whole = sub == crate::barriers::WHOLE;
    let [mips, slices, _] = depth.shape();
    let depth = &depth.texture;
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its draws against
    // it only test), so the twin lacks nothing.
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures of one shape.
        unsafe {
            if whole {
                list.CopyResource(to, from);
            } else {
                for index in twin_copy_indices(sub, mips, slices) {
                    list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                }
            }
        }
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let rows = &twin.through_rows;
    let planes = rows.len() as u32;
    if planes == 0 {
        return;
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None);
        }
        list.ResourceBarrier(&[transition(through, source, common)]);
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(&mut self.chunks);
    }
}

pub(crate) const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 256 << 20;

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if let Some((buffer, data)) = host.card_mapped_buffer(size) {
        return Some((buffer, data, true));
    }
    host.upload_buffer(size).map(|(buffer, data)| (buffer, data, false))
}

/// Chunks of the two scratch sizes that nothing holds now, kept for whoever
/// next asks for one of the same size: a stack of each, the one given last
/// on top, with [`SPARE_MOST`] bytes in all.
struct Spare<T> {
    first: Vec<T>,
    full: Vec<T>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { first: Vec::new(), full: Vec::new(), bytes: 0 }
    }

    /// A kept chunk of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let chunk = match size {
            SCRATCH_FIRST => self.first.pop()?,
            SCRATCH_CHUNK => self.full.pop()?,
            _ => return None,
        };
        self.bytes -= size;
        Some(chunk)
    }

    /// Keeps `chunks` (each with its size) in their order while the kept
    /// bytes stay within [`SPARE_MOST`]; those that do not fit stay in
    /// `chunks`.
    fn give(&mut self, chunks: &mut Vec<(T, u64)>) {
        let kept = chunks.extract_if(.., |&mut (_, size)| {
            if !matches!(size, SCRATCH_FIRST | SCRATCH_CHUNK) || size > SPARE_MOST - self.bytes {
                return false;
            }
            self.bytes += size;
            true
        });
        for (chunk, size) in kept {
            if size == SCRATCH_FIRST {
                self.first.push(chunk);
            } else {
                self.full.push(chunk);
            }
        }
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        return Some(chunk);
    }
    let (buffer, data, card) = scratch_buffer(host, size)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool. `chunks` is left empty, its room kept for the list's
/// next chunks (up to four).
fn give_chunks(chunks: &mut Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    SPARE.lock().unwrap_or_else(|e| e.into_inner()).give(chunks);
    // Freed outside the lock.
    if chunks.capacity() > 4 {
        *chunks = Vec::new();
    } else {
        chunks.clear();
    }
}

/// The dwords of `CardWork::differs` (and of `CardInflight::table` past its
/// counter) taken by the plans whose results were not read yet, as a ring:
/// each plan takes one run of dwords, never around the end (a compare's
/// dispatch writes consecutive dwords), and gives it back when it is done
/// with ([`Host::card_done`]). So the area is half taken
/// ([`Host::card_results_low`]) only when the plans in the air hold that
/// much. Taken from the start only when no plan is out, it filled up
/// however little the plans in the air held, since with submissions sent
/// ahead one nearly always is out, and every time it was half taken the
/// submission waited for all the card's work.
struct Results {
    /// The area's dwords.
    cap: u32,
    /// Where the next plan's run starts.
    head: u32,
    /// The plans out, oldest first: its number, and its dwords `[from, to)`.
    live: std::collections::VecDeque<(u64, u32, u32)>,
    plans: u64,
}

impl Results {
    fn new(cap: u32) -> Results {
        Results { cap, head: 0, live: std::collections::VecDeque::new(), plans: 0 }
    }

    /// The free dwords `[from, to)` the next plan takes its run from: the
    /// larger of the two sides where the taken dwords lie in the middle.
    fn room(&self) -> (u32, u32) {
        let Some(&(_, tail, _)) = self.live.front() else {
            return (0, self.cap);
        };
        if self.head > tail {
            if self.cap - self.head >= tail { (self.head, self.cap) } else { (0, tail) }
        } else {
            // (`head == tail` with a plan out: all taken.)
            (self.head, tail)
        }
    }

    /// The dwords `[from, to)` of [`Results::room`] are a plan's from now
    /// on: its number for [`Results::give`] (0 for none taken).
    fn take(&mut self, from: u32, to: u32) -> u64 {
        if to <= from {
            return 0;
        }
        self.plans += 1;
        self.live.push_back((self.plans, from, to));
        self.head = to;
        self.plans
    }

    /// The plan `plan`'s dwords are free again.
    fn give(&mut self, plan: u64) {
        self.live.retain(|l| l.0 != plan);
        if self.live.is_empty() {
            self.head = 0;
        }
    }

    /// The dwords from the oldest plan's first to the newest's last.
    fn used(&self) -> u32 {
        match self.live.front() {
            None => 0,
            Some(&(_, tail, _)) if self.head > tail => self.head - tail,
            Some(&(_, tail, _)) if self.head < tail => self.cap - (tail - self.head),
            Some(_) => self.cap,
        }
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`Host::execute_late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// `differs`' GPU address, asked of the host once.
    differs_gpu: u64,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    results: Results,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// The GPU addresses of `table` and of `fetched`, asked of the host
    /// once.
    table_gpu: u64,
    fetched_gpu: u64,
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params` without relying on
/// HLSL `[RootSignature(...)]`.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there. A compile failure turns
/// copies in the card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]): 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s).
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
// By the loop's turn, alternately: a turn's slot is written again two
// turns later, after every thread passed the next turn's barrier, which
// each reaches only after reading it.
groupshared uint ticket[2];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint turn = 0u;
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket[turn & 1u] = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket[turn & 1u];
        turn += 1u;
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results; unused when
    /// `compared` is false.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// One compare (and in-flight fetch) for consecutive pieces of one copy in
/// the card's memory: the ranges whose pieces overlap or follow each other
/// share it, and their pieces' dwords in the compare's results.
struct PieceRun {
    /// The first range of the run, in `CardPlan::ranges`.
    owner: usize,
    skew: u32,
    first: u32,
    pieces: u32,
    /// Its first piece's dword in the compare's results.
    at: u32,
}

/// Places a range's pieces (`first`, `pieces`, at `skew`) in the runs of its
/// copy (those from `floor` on), from the dword `next` on, at most up to
/// `capacity` dwords. The range's first piece's dword, or `None` when the
/// results have no room for it.
fn plan_pieces(runs: &mut Vec<PieceRun>, floor: usize, owner: usize, skew: u32, first: u32, pieces: u32, next: &mut u32, capacity: u64) -> Option<u32> {
    let end = first + pieces;
    if runs.len() > floor
        && let Some(last) = runs.last_mut()
        && last.skew == skew
        && first <= last.first + last.pieces
    {
        let extra = end.saturating_sub(last.first + last.pieces);
        if u64::from(*next) + u64::from(extra) > capacity {
            return None;
        }
        last.pieces += extra;
        *next += extra;
        return Some(last.at + (first - last.first));
    }
    if u64::from(*next) + u64::from(pieces) > capacity {
        return None;
    }
    let at = *next;
    runs.push(PieceRun { owner, skew, first, pieces, at });
    *next += pieces;
    Some(at)
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`Host::execute_late`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
    /// Its dwords of the compare's results ([`Results::take`]).
    results: u64,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which later refreshes must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes).
    Fill(usize, usize, usize),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead ([`Host::execute_late`]) take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Pre-merged per-copy write-watch spans `(shadow_ptr, from, to)` built
    /// at [`HostList::close`] on recording threads so `Host::submit` skips
    /// scanning thousands of `Step` entries on the submitting thread.
    ask_spans: Vec<(usize, usize, usize)>,
    ask_spans_ready: bool,
    uploads: Vec<ID3D12Resource>,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The objects of `kept`, by interface pointer: each is kept once
    /// however often the list's commands name it.
    kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    held: Vec<Box<dyn std::any::Any + Send>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: Refreshed,
    /// Table constants filled into the list's scratch memory since its last
    /// step that writes title memory ([`HostList::table_fill`]): by title
    /// address and bytes, the scratch buffer (its interface pointer, held
    /// by the list until its reset) and the offset they are filled at.
    table_fills: FastMap<(usize, usize), (usize, u64)>,
    /// Textures the list has used ([`HostList::first_use`]).
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ReadBack, usize, [usize; 3])>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, held until it has run.
    texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    at_close: crate::fillclose::AtClose,
}

/// A refresh's key in [`Deferred::refreshed`]: host copy (its pointer),
/// address, bytes (the top bit set for `Step::Exact`).
type RefreshKey = (usize, usize, usize);

/// The keys [`Refreshed`] keeps beside its set.
const REFRESHED_RECENT: usize = 4;

/// [`Deferred`]'s set of the ranges refreshed since the last title copy,
/// with the last [`REFRESHED_RECENT`] keys asked of it kept beside the set:
/// repeated asks of the same few ranges are answered without hashing into the set.
#[derive(Default)]
struct Refreshed {
    set: FastSet<RefreshKey>,
    recent: [Option<RefreshKey>; REFRESHED_RECENT],
    next: usize,
}

impl Refreshed {
    #[inline]
    fn insert(&mut self, key: RefreshKey) -> bool {
        if self.recent.contains(&Some(key)) {
            return false;
        }
        let new = self.set.insert(key);
        self.recent[self.next] = Some(key);
        self.next = (self.next + 1) % REFRESHED_RECENT;
        new
    }

    fn clear(&mut self) {
        self.set.clear();
        self.recent = [None; REFRESHED_RECENT];
        self.next = 0;
    }
}

impl Reuse for Refreshed {
    fn reuse(&mut self) {
        self.set.reuse();
        self.recent = [None; REFRESHED_RECENT];
        self.next = 0;
    }
}

impl Deferred {
    /// Holds `buffer` (upload memory) until the list is reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource) {
        self.uploads.push(buffer);
    }
}

impl Deferred {
    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    fn clear(&mut self) {
        let Deferred {
            copies,
            ask_spans,
            ask_spans_ready,
            uploads,
            kept,
            kept_ids,
            copies_held,
            held,
            refreshed,
            table_fills,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            indirect_used,
            open_uses,
            at_close,
        } = self;
        copies.reuse();
        ask_spans.reuse();
        *ask_spans_ready = false;
        uploads.reuse();
        kept.reuse();
        kept_ids.reuse();
        copies_held.reuse();
        held.reuse();
        refreshed.reuse();
        table_fills.reuse();
        textures.reuse();
        writes.reuse();
        backs.reuse();
        wrote.reuse();
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
    }

    /// Merges adjacent/overlapping `Step::Refresh` ranges within barrier-free
    /// segments (`Step::Copy`, `Step::Run`, `Step::GpuWrite`) and precomputes
    /// `ask_spans` on parallel recording threads at [`HostList::close`].
    /// A `Step::GpuWrite` that repeats an earlier one of the same copy and
    /// range, with no refresh of that copy and no other kind of step between
    /// them, is dropped: at submission it would flush nothing and declare a
    /// range the copy holds pending already.
    fn compact_refreshes(&mut self) {
        self.ask_spans.clear();
        self.ask_spans_ready = true;
        if self.copies.is_empty() {
            return;
        }
        let mut ask_map: FastMap<usize, (usize, usize)> = FastMap::default();
        let mut refreshes = false;
        for step in &self.copies {
            if let Step::Refresh(shadow, address, len) = step {
                refreshes = true;
                if !shadow.unwatched() {
                    let key = std::sync::Arc::as_ptr(shadow) as usize;
                    let end = address.saturating_add(*len);
                    let span = ask_map.entry(key).or_insert((*address, end));
                    *span = (span.0.min(*address), span.1.max(end));
                }
            }
        }
        if !ask_map.is_empty() {
            self.ask_spans.reserve(ask_map.len());
            for (ptr, (a, b)) in ask_map {
                self.ask_spans.push((ptr, a, b));
            }
        }
        // Without a refresh every step stays as it is.
        if !refreshes {
            return;
        }
        let (mut out, mut seg_idx, mut seg, mut written, mut opened) = COMPACT.take();
        let mut raw = std::mem::take(&mut self.copies);
        out.reserve(raw.len());
        let emit_one = |shadow: std::sync::Arc<crate::shadow::Shadow>,
                        mut ranges: Vec<(usize, usize)>,
                        out: &mut Vec<Step>| {
            if ranges.len() == 1 {
                let (a, b) = ranges[0];
                if b > a {
                    out.push(Step::Refresh(shadow, a, b - a));
                }
                return;
            }
            ranges.sort_unstable();
            let mut cur: Option<(usize, usize)> = None;
            for (a, b) in ranges {
                if b <= a {
                    continue;
                }
                match &mut cur {
                    Some(prev) if a <= prev.1 => prev.1 = prev.1.max(b),
                    Some(prev) => {
                        let (pa, pb) = *prev;
                        out.push(Step::Refresh(shadow.clone(), pa, pb - pa));
                        *prev = (a, b);
                    }
                    None => cur = Some((a, b)),
                }
            }
            if let Some((pa, pb)) = cur {
                out.push(Step::Refresh(shadow, pa, pb - pa));
            }
        };
        let flush_all = |seg_idx: &mut FastMap<usize, usize>,
                         seg: &mut Vec<Option<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>>,
                         out: &mut Vec<Step>| {
            for entry in seg.drain(..).flatten() {
                emit_one(entry.0, entry.1, out);
            }
            seg_idx.clear();
        };
        for step in raw.drain(..) {
            match step {
                Step::Refresh(shadow, address, len) => {
                    if len == 0 {
                        continue;
                    }
                    let end = address.saturating_add(len);
                    let key = std::sync::Arc::as_ptr(&shadow) as usize;
                    match seg_idx.get(&key).copied() {
                        Some(at) => {
                            if let Some((_, ranges)) = &mut seg[at] {
                                ranges.push((address, end));
                            }
                        }
                        None => {
                            // A refresh of the copy between two of its
                            // writes: the later one stays.
                            if let Some(n) = opened.get_mut(&key) {
                                *n += 1;
                            }
                            seg_idx.insert(key, seg.len());
                            seg.push(Some((shadow, vec![(address, end)])));
                        }
                    }
                }
                Step::GpuWrite(shadow, address, len) => {
                    let key = std::sync::Arc::as_ptr(&shadow) as usize;
                    let refreshes = *opened.entry(key).or_insert(0);
                    let first = written.insert((key, address, len, refreshes));
                    if let Some(at) = seg_idx.remove(&key)
                        && let Some((s, ranges)) = seg[at].take()
                    {
                        emit_one(s, ranges, &mut out);
                    } else if !first {
                        continue;
                    }
                    out.push(Step::GpuWrite(shadow, address, len));
                }
                step @ (Step::Copy(..) | Step::Run(_)) => {
                    flush_all(&mut seg_idx, &mut seg, &mut out);
                    written.clear();
                    out.push(step);
                }
                other => {
                    flush_all(&mut seg_idx, &mut seg, &mut out);
                    written.clear();
                    out.push(other);
                }
            }
        }
        flush_all(&mut seg_idx, &mut seg, &mut out);
        self.copies = out;
        raw.reuse();
        written.clear();
        opened.clear();
        COMPACT.set((raw, seg_idx, seg, written, opened));
    }
}

thread_local! {
    /// A thread's containers for [`Deferred::compact_refreshes`], kept
    /// between lists it closes: the step list it builds, the refreshes
    /// of the segment it is in, the shader writes kept since the last step
    /// of another kind (copy, address, bytes, the copy's refreshes before
    /// it) and the refreshes of each copy written.
    #[allow(clippy::type_complexity)]
    static COMPACT: std::cell::RefCell<(
        Vec<Step>,
        FastMap<usize, usize>,
        Vec<Option<(std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>)>>,
        FastSet<(usize, usize, usize, u32)>,
        FastMap<usize, u32>,
    )> = std::cell::RefCell::default();
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again. The
/// bound keeps one large recording from holding its memory for the run on
/// a host list that later records little (host lists move between the
/// title's lists through `crate::list`'s idle ones), and bounds what
/// clearing a map costs (it walks the map's whole capacity). Not measured:
/// how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`].
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`Host::execute_late`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`Host::execute_late`]): who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`Host::execute_late`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Set and read with [`QUEUE_ORDER`] held.
struct FetchMark {
    fence: ID3D12Fence,
    value: u64,
    told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}
static RELAY_FETCH: Mutex<Option<FetchMark>> = Mutex::new(None);

/// After a fetch the old way taken with the queue's count at `after`, for
/// plans whose highest send is `landed`: up to which send the notes of
/// sends to card copies may go (`crate::shadow::relay_fetched`).
///
/// Without [`inflight_fetch`] every later merge is of a later fetch, whose
/// count is `after` or more: notes up to `after` are of no use, as before.
/// With it, a flight still in the air, sent before the fetch, merges its
/// own slot with "fetched after" its own send, which may be below `after`:
/// it needs the notes of the sends between, or it takes the title's bytes
/// that went up in them for its shaders' writes and puts its older card
/// bytes over them. (Flights 5, 6, 7 in the air; 5 lands the old way with
/// the count at 7; a title byte went up in send 7 into a piece 6's shaders
/// write; 6 lands from its slot, which holds that byte from before send 7.)
/// So the mark goes only to the landed plans' highest send: every flight
/// still to land was sent after it, and every later fetch the old way
/// takes a count at least that high. (`CardInflight::brought` is another
/// matter: the card's bytes the fetch put in the CPU's side, not the
/// title's.)
pub(crate) fn fallback_fetched_mark(inflight: bool, after: u64, landed: Option<u64>) -> u64 {
    match (inflight, landed) {
        (false, _) => after,
        (true, Some(landed)) => landed.min(after),
        (true, None) => 0,
    }
}

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// With [`inflight_fetch`], after a landing merged (either way): the tickets
/// these plans' fetches took are landed, and their slots may be written
/// over. Plans land in the line's order and tickets are taken in the
/// order the compares run (a UAV barrier opens every compare's list, and
/// two compares on different host queues are ordered by a wait, [`meet`]),
/// which is the line's, so every ticket of a plan in the air is ahead of
/// these.
///
/// The counter is never reset and wraps after 2^32 tickets: the mark is
/// raised in wrapping order ([`inflight_raise`]), and the slots are a power
/// of two, so `k % slots` runs on across the wrap. shortcut: ticket
/// 0xffff_ffff reads as [`INFLIGHT_NONE`]; a flagged piece that draws it
/// copies nothing and its landing goes the old way, once every 2^32.
fn inflight_tickets_landed(plans: &[&CardPlan]) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    // SAFETY: the mapping of the tickets; these plans' fetches have run.
    let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
    for plan in plans.iter().filter(|p| p.inflight) {
        for r in plan.ranges.iter().filter(|r| r.compared) {
            for p in 0..r.span.pieces {
                if let Some(&k) = table.get((r.at + p) as usize)
                    && k != INFLIGHT_NONE
                {
                    inflight.landed = inflight_raise(inflight.landed, k);
                }
            }
        }
    }
    // Every flight still to land was sent after these: what fetches the old
    // way brought up to them concerns none of them.
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// For one plan of copies in the card's memory, with [`Host::execute_late`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a copy that hold parts of the same
/// 64 KiB piece share one run of the compare ([`plan_pieces`]), which
/// hashes the piece once and gives both its one flag; a range the
/// results had no room for is not compared, and all its pieces are
/// flagged.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> FastSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (fewer than this stopped the submitting thread several times a
/// frame while the card stood idle): their dynamic descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
const LATE_MOST: usize = 256;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What a list holds for its card copies ([`HostList::card_declared`],
/// [`HostList::card_closed`]): empty on most lists, and looked at some
/// eight times a list and submission, so a flag says whether anything is
/// held and an empty one is passed without its lock.
struct Held<T> {
    any: std::sync::atomic::AtomicBool,
    held: Mutex<Vec<T>>,
}

impl<T> Default for Held<T> {
    fn default() -> Self {
        Held { any: std::sync::atomic::AtomicBool::new(false), held: Mutex::default() }
    }
}

impl<T> Held<T> {
    fn push(&self, one: T) {
        let mut held = self.held.lock().unwrap_or_else(|e| e.into_inner());
        held.push(one);
        self.any.store(true, Ordering::Release);
    }

    fn clear(&self) {
        if self.any.swap(false, Ordering::AcqRel) {
            self.held.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    fn each(&self, mut f: impl FnMut(&T)) {
        if self.any.load(Ordering::Acquire) {
            self.held.lock().unwrap_or_else(|e| e.into_inner()).iter().for_each(&mut f);
        }
    }
}

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// Adds ranges not already present, retaining a borrowed slice when no
/// new range is needed.
fn merge_release_ranges(
    into: &mut std::borrow::Cow<'_, [(usize, usize)]>,
    ranges: &[(usize, usize)],
) {
    for &range in ranges {
        if !into.contains(&range) {
            into.to_mut().push(range);
        }
    }
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
fn release(flight: &Flight) {
    // Borrow ranges in the common case; allocate only when ranges from
    // back and closed need to be merged for the same shadow.
    let mut all: Vec<(
        &std::sync::Arc<crate::shadow::Shadow>,
        std::borrow::Cow<'_, [(usize, usize)]>,
    )> = flight
        .back
        .iter()
        .map(|(shadow, ranges)| {
            (shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))
        })
        .collect();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => merge_release_ranges(list, ranges),
            None => all.push((shadow, std::borrow::Cow::Borrowed(ranges.as_slice()))),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    touch: Option<FlightTouch>,
}

/// A submission on the card that has not been waited for ([`Host::execute_late`]): its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    closed: Vec<Closed>,
    backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    touch: Option<FlightTouch>,
}

impl Flight {
    /// What this flight touches, materialized once on first cross-queue query.
    fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_build(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}

/// What a flight's lists touch: materialized eagerly when the other queue has
/// flights in the air, or deferred until a cross-queue check actually inspects it.
enum FlightTouch {
    Ready(Box<Touch>),
    Pending {
        noted: PreludeNotes,
        from: u64,
        built: std::sync::OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    fn get_or_build(&self, build: impl FnOnce(&PreludeNotes, u64) -> Touch) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Pending { noted, from, built } => built.get_or_init(|| Box::new(build(noted, *from))),
        }
    }
}

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
struct PreludeNotes {
    moves: Vec<usize>,
    read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    bracket: bool,
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
struct Touch {
    textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    reads: FastMap<usize, Vec<(usize, usize)>>,
    writes: FastMap<usize, Vec<(usize, usize)>>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    steps: FastMap<usize, Vec<(usize, usize)>>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    held: FastSet<usize>,
    /// The host copies the compare in the card's memory reads.
    card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    fills: FastSet<usize>,
    /// The ray-tracing structure bytes the lists read and write.
    structures: StructureBytes,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    from: u64,
}

impl Touch {
    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Touch {
        use std::sync::Arc;
        let mut t = Touch { from, ..Touch::default() };
        let add = |to: &mut FastMap<usize, Vec<(usize, usize)>>, shadow: usize, from: usize, end: usize| {
            to.entry(shadow).or_default().push((from, end));
        };
        for list in runs {
            if list.may_hold(touched::NAMED) {
                for (&key, n) in list.named.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                    t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).write |= n.write;
                }
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len) | Step::Exact(shadow, address, len) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                for &key in deferred.copies_held.keys() {
                    t.held.insert(key);
                }
            }
            list.card_declared.each(|(shadow, address, len)| {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
            });
            list.card_closed.each(|(shadow, address, len, from)| {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
            });
            list.card_reads.each(|&(shadow, from, end)| {
                add(&mut t.steps, shadow, from, end);
            });
            if list.may_hold(touched::STRUCTURES) {
                let s = list.structures.lock().unwrap_or_else(|e| e.into_inner());
                t.structures.reads.extend_from_slice(&s.reads);
                t.structures.writes.extend_from_slice(&s.writes);
                for under in &s.under {
                    if !t.structures.under.iter().any(|u| Arc::ptr_eq(u, under)) {
                        t.structures.under.push(under.clone());
                    }
                }
            }
        }
        for ranges in [&mut t.structures.reads, &mut t.structures.writes] {
            if ranges.len() > 1 {
                *ranges = crate::shadow::joined(std::mem::take(ranges));
            }
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card.extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            if ranges.len() > 1 {
                *ranges = crate::shadow::joined(std::mem::take(ranges));
            }
        }
        t
    }
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]);
/// - bytes of ray-tracing structures one writes and the other reads, writes
///   or reaches under a top level ([`StructureBytes::meet`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console.
fn meet(a: &Touch, b: &Touch) -> bool {
    // The first reason found answers: the cheapest asked first.
    if !a.card.is_empty() && !b.card.is_empty() {
        return true;
    }
    for (k, u) in &a.textures {
        let Some(v) = b.textures.get(k) else { continue };
        if u.write || v.write || u.bracket || v.bracket {
            return true;
        }
    }
    for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                return true;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                return true;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            return true;
        }
    }
    // Ray-tracing structure bytes one writes (a build, an update, a copy)
    // that the other reads (a trace, a copy, a top level's build over
    // them) or writes.
    a.structures.meet(&b.structures)
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures.iter().filter(|(k, u)| u.bracket && !u.write && !newest.textures.contains_key(*k)).count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures.iter().filter(|(k, u)| u.bracket && (into || !u.write) && !t.textures.contains_key(*k)).count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
fn across(
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    // The newest that meets, or whose touch is not known.
    let shared = flights.iter().rev().find(|(_, other)| other.is_none_or(|other| meet(t, other))).map_or(0, |f| f.0);
    let (mut latest, mut found) = (0, [0u32; 2]);
    for &(fence, other) in flights {
        let Some(other) = other else { continue };
        if fence > waited {
            let n = bracketed(t, other, floor);
            if n > 0 {
                latest = fence;
                found[1] += n;
            }
        }
    }
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether `ranges` (sorted and joined, of one host copy) meet any of
/// `other`'s.
fn ranges_meet(ranges: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    other.iter().any(|&(from, to)| touches(ranges, from, to))
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence signalled behind the flights before it.
    Signal(crate::fence::FenceRef, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of landed flights: reset and given back by the lander
    /// ([`lander`]), on no thread a settle or the frame waits for. Only the
    /// relay adds to it, once the card has run them.
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`Host::execute_late`]: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

impl Line {
    const fn new() -> Self {
        Self {
            line: Vec::new(),
            written: Vec::new(),
            by_copy: Vec::new(),
            lists: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
        }
    }

    /// Takes into `items` (empty) the first things of the line the card is
    /// done with when it has reached `completed` on each queue's fence:
    /// everything ahead of the first flight it has not run. A later flight
    /// never lands before an earlier one, whichever queue each ran on, and
    /// what follows a flight (its bottom-of-pipe writes, signals) never
    /// before the flight. If the first thing is a flight the card has not
    /// run, nothing is taken: its queue and the fence value to wait for.
    /// (vodka #678: no list of the line's fences is made to find that, and
    /// a line taken whole changes places with `items`.)
    fn take_ready(&mut self, completed: [u64; 2], items: &mut Vec<Late>) -> Result<(), (usize, u64)> {
        let mut ready = self.line.len();
        for (i, item) in self.line.iter().enumerate() {
            if let Late::Run(flight) = item
                && flight.fence > completed[flight.queue]
            {
                if i == 0 {
                    return Err((flight.queue, flight.fence));
                }
                ready = i;
                break;
            }
        }
        self.settling = true;
        if ready == self.line.len() {
            std::mem::swap(&mut self.line, items);
        } else {
            items.extend(self.line.drain(..ready));
        }
        self.in_hand.clear();
        self.in_hand.extend(items.iter().filter_map(|item| match item {
            Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
            _ => None,
        }));
        Ok(())
    }

    fn push_signal(&mut self, fence: crate::object::This, value: u64) -> bool {
        if self.line.is_empty() && !self.settling {
            return false;
        }
        self.line.push(Late::Signal(crate::fence::FenceRef::retain(fence), value));
        true
    }
}

fn settle_late_signal(fence: crate::fence::FenceRef, value: u64) {
    crate::fence::set(fence.as_this(), value);
}

static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;

/// With the present sent ahead ([`Host::execute_late`]): at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));

/// [`IN_AIR`] as the recording threads read it without its lock
/// (`crate::inair`): its bounds, and its ranges while they are few. Stored
/// with it under its lock.
static IN_AIR_PUBLISHED: crate::inair::Published = crate::inair::Published::new();

/// The line's `written` and `by_copy` are these now.
fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
    IN_AIR_PUBLISHED.publish(written, by_copy);
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with [`Host::execute_late`]).
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    if let Some(answer) = IN_AIR_PUBLISHED.written_meets(from, to) {
        return answer;
    }
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    let owner = copy as *const crate::shadow::Shadow as usize;
    if let Some(answer) = IN_AIR_PUBLISHED.copies_only(owner, from, to) {
        return answer;
    }
    crate::inair::copies_only(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).1, owner, from, to)
}


/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
struct CardCopy {
    src: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    dst: std::sync::Arc<crate::shadow::Shadow>,
    to: u64,
    len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The card copies of the submission the thread prepares, sent in a
    /// list of their own right behind the send-up of host copies' changes
    /// and ahead of the submission's lists ([`Host::card_before`]).
    static CARD_COPIES: std::cell::RefCell<Vec<CardCopy>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The submitting thread's plan for the submission it prepares.
    static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Whether the submission's plan takes `step` to the card.
fn planned(step: &Step) -> bool {
    PLANNED.with(|p| {
        let p = p.borrow();
        !p.is_empty() && p.contains_key(&(step as *const Step as usize))
    })
}


/// Clones the host copy named by step `step_idx` of `runs[list]`, only when
/// [`plan_card_order`] actually adds a card-planned copy or refresh for it.
fn clone_step_shadow(runs: &[&HostList], list: usize, step_idx: usize) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let deferred = runs.get(list)?.deferred();
    match deferred.copies.get(step_idx)? {
        Step::Refresh(shadow, ..) | Step::Exact(shadow, ..) | Step::GpuWrite(shadow, ..) => Some(shadow.clone()),
        _ => None,
    }
}

/// Before a submission sent ahead is checked against the flights: which of
/// its steps (copies, refreshes and fills) the card can do in queue order
/// instead.
fn plan_card_order(runs: &[&HostList]) {
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().clear());
    CARD_COPIES.with(|c| c.borrow_mut().clear());
    // The card copies go in a list of the card's own work.
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let (snapshot, owners) = {
        let line = line();
        if line.written.is_empty() {
            return;
        }
        // The copies `by_copy` names as writers, the only ones looked up.
        let mut keys: Vec<usize> = Vec::new();
        for &(o, _, _) in &line.by_copy {
            if o != 0 && !keys.contains(&o) {
                keys.push(o);
            }
        }
        let mut owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
        for item in &line.line {
            if owners.len() == keys.len() {
                break;
            }
            if let Late::Run(flight) = item {
                // (Closed ranges count as the copy's they came from.)
                for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                    let key = Arc::as_ptr(shadow) as usize;
                    if keys.contains(&key) && !owners.iter().any(|o| o.0 == key) {
                        owners.push((key, shadow.clone()));
                    }
                }
            }
        }
        (InAir::of(&line), owners)
    };
    let (written, by_copy) = (&snapshot.written[..], &snapshot.by_copy[..]);
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // The steps, one list after another: (list, step index, step address, kind,
    // the title bytes it touches, the copy pointer it names). Kinds: 0 copy
    // (and its source second), 1 fill, 2 refresh, 3 other reads, 4 shader
    // writes, 5 a step that may write title memory anywhere.
    struct Item {
        list: usize,
        step_idx: usize,
        at: usize,
        kind: u8,
        from: usize,
        to: usize,
        src: usize,
        shadow_ptr: usize,
    }
    let mut items: Vec<Item> = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        for (step_idx, step) in list.deferred().copies.iter().enumerate() {
            let at = step as *const Step as usize;
            let item = |kind, from, len, src, shadow_ptr| Item {
                list: i,
                step_idx,
                at,
                kind,
                from,
                to: from + len,
                src,
                shadow_ptr,
            };
            items.push(match step {
                &Step::Copy(dst, src, len) => item(0, dst, len, src, 0),
                &Step::Fill(dst, src, len) => item(1, src, len, dst, 0),
                Step::Refresh(shadow, address, len) => item(2, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                Step::Exact(shadow, address, len) => item(3, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                &Step::HostRead(src, len, _) => item(3, src, len, 0, 0),
                Step::GpuWrite(shadow, address, len) => item(4, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                Step::Run(_) => item(5, 0, 0, 0, 0),
                Step::Host(_) => continue,
            });
        }
    }
    // The ranges each copy's shaders write in this submission (`GpuWrite`
    // steps), by copy, as (list, from, to): asked for each fill and each
    // refresh below, where a search of all the steps each time was costly.
    let mut gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for t in items.iter().filter(|t| t.kind == 4 && t.shadow_ptr != 0) {
        gpu_writes.entry(t.shadow_ptr).or_default().push((t.list, t.from, t.to));
    }
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    // A step that may write title memory anywhere settles the submission
    // whatever is planned.
    if items.iter().any(|t| t.kind == 5) {
        return;
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    // Reuse `PLANNED`'s allocation (cleared at the top of `plan_card_order`).
    let mut plan: FastMap<usize, Planned> = PLANNED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            1 => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    plan.insert(t.at, Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan.insert(t.at, Planned::Wait(t.list, src, src + len));
                }
            }
            0 if card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(&written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == 0 && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, u.shadow_ptr) {
                            (2 | 4, c_ptr) if c_ptr != 0 && c_ptr == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (1, _) if m < n && !(any_written(u.from, u.to)) => {}
                            (2 | 3, _) if m < n => {}
                            (2, c_ptr) if c_ptr != 0 => {
                                if c_ptr == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == c_ptr) {
                                    continue;
                                }
                                let Some(c) = clone_step_shadow(runs, u.list, u.step_idx) else {
                                    return Err("another step of the submission touches its destination");
                                };
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(&c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c, a, b));
                            }
                            (4, _) => return Err("another copy's shaders write its destination in this submission"),
                            (0, _) => return Err("another title buffer copy writes its destination"),
                            (1, _) => return Err("a fill after it reads its destination"),
                            (3, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let from = key(&source);
                    let tos = || std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0)));
                    if writes.contains(&from) || tos().any(|to| to == from || reads.contains(&to)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    reads.push(from);
                    writes.extend(tos());
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                if let Ok(p) = why {
                    plan.insert(t.at, p);
                }
            }
            2 if card => {
                if t.shadow_ptr == 0 {
                    continue;
                }
                let (from, to) = (t.from, t.to);
                let mine = t.shadow_ptr;
                if !touches_other(&written, &by_copy, mine, from, to) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, t.list, t.step_idx) else {
                    continue;
                };
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.iter().find(|w| w.0 == o).map(|w| w.1.clone()).ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(&copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                if let Ok(p) = why {
                    plan.insert(t.at, p);
                }
            }
            _ => {}
        }
    }
    PLANNED.with(|p| *p.borrow_mut() = plan);
}

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
fn recheck_plan() -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them.
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize| w.stale_why(a, n).is_some();
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut waits = Vec::new();
        p.retain(|at, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len),
            &mut Planned::Fill(ref shadow, _, _, _, list, from, to) => {
                if stale(shadow, from, to - from) {
                    // On the CPU after all, once its flights have landed.
                    waits.push((*at, Planned::Wait(list, from, to)));
                    return false;
                }
                true
            }
            Planned::Refresh(pieces) => !pieces.iter().any(|(w, a, b)| stale(w, *a, b - a)),
            Planned::Wait(..) => true,
        });
        p.extend(waits);
        before > p.len()
    })
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    if !ranges.is_sorted() {
        ranges.sort_unstable();
    }
    // (in place: `b` is the range after `a`, the one kept)
    ranges.dedup_by(|b, a| {
        b.0 <= a.1 && {
            a.1 = a.1.max(b.1);
            true
        }
    });
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    if !ranges.is_sorted() {
        ranges.sort_unstable();
    }
    ranges.dedup_by(|b, a| {
        a.0 == b.0 && b.1 <= a.2 && {
            a.2 = a.2.max(b.2);
            true
        }
    });
}

/// Whether anything is in the air.
fn flying() -> bool {
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air ([`Host::execute_late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures, or
/// another host copy over the same bytes) and runs steps of ours that may
/// read or write it anywhere; what the flights write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let snapshot = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        InAir::of(&line)
    };
    blocked_by(&snapshot.written, &snapshot.by_copy, runs)
}

/// [`Host::submit`]'s lists, ends of groups and groups of runs.
type SubmitVecs = (Vec<Option<ID3D12CommandList>>, Vec<usize>, Vec<usize>);

thread_local! {
    /// The vectors of the thread's last submission, empty.
    static SUBMIT_VECS: std::cell::RefCell<SubmitVecs> = std::cell::RefCell::default();
}

/// The vectors of a submission, emptied, kept for the thread's next.
fn keep_submit_vecs((mut lists, mut ends, mut groups_of): SubmitVecs) {
    lists.reuse();
    ends.reuse();
    groups_of.reuse();
    SUBMIT_VECS.set((lists, ends, groups_of));
}

/// The line's `written` and `by_copy` as they were under its lock, in
/// vectors the thread keeps between snapshots ([`IN_AIR_KEPT`]).
struct InAir {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
}

thread_local! {
    /// The vectors of a thread's last [`InAir`], empty.
    #[allow(clippy::type_complexity)]
    static IN_AIR_KEPT: std::cell::RefCell<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> = std::cell::RefCell::default();
}

impl InAir {
    fn of(line: &Line) -> InAir {
        let (mut written, mut by_copy) = IN_AIR_KEPT.take();
        written.extend_from_slice(&line.written);
        by_copy.extend_from_slice(&line.by_copy);
        InAir { written, by_copy }
    }
}

impl Drop for InAir {
    fn drop(&mut self) {
        let (mut written, mut by_copy) = (std::mem::take(&mut self.written), std::mem::take(&mut self.by_copy));
        written.reuse();
        by_copy.reuse();
        IN_AIR_KEPT.set((written, by_copy));
    }
}

/// [`blocked_by`] over one slice of steps against `written` (joined) and
/// `by_copy` (per owner): the reason, with `WHY_RUN` taking precedence
/// over an earlier `WHY_READ`.
/// Merges #191 (aliased refreshes, read-backs, late writes) and #207
/// (`Step::HostRead`, run-first ordering).
fn blocked_by_steps<'a>(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    steps: impl IntoIterator<Item = &'a Step>,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let mut read = false;
    for step in steps {
        match step {
            &Step::Copy(dst, src, len) => {
                // Done on the card in queue order ([`copy_late`]).
                if planned(step) {
                    continue;
                }
                if !read && (any_written(src, src + len) || any_written(dst, dst + len)) {
                    read = true;
                }
            }
            &Step::Fill(_, src, len) => {
                // Done on the card in the list's prelude ([`fill_late`]).
                if !read && !planned(step) && any_written(src, src + len) {
                    read = true;
                }
            }
            &Step::HostRead(src, len, _) => {
                if !read && any_written(src, src + len) {
                    read = true;
                }
            }
            Step::Refresh(shadow, address, len) => {
                if !read && !planned(step) {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read = true;
                    }
                }
            }
            // A refresh of exactly a range reads title memory as a refresh does.
            Step::Exact(shadow, address, len) => {
                if !read {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read = true;
                    }
                }
            }
            Step::Run(_) => return Some(WHY_RUN),
            Step::GpuWrite(..) | Step::Host(_) => {}
        }
    }
    read.then_some(WHY_READ)
}

/// [`late_blocked`] against `written` (joined) and `by_copy` (per owner).
fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    runs: &[&HostList],
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut read = false;
    for list in runs {
        let deferred = list.deferred();
        if let Some(why) = blocked_by_steps(written, by_copy, &deferred.copies) {
            if why == WHY_RUN {
                return Some(WHY_RUN);
            }
            read = true;
        }
    }
    if read {
        return Some(WHY_READ);
    }
    None
}

/// Whether the title's submission `next` is sent apart from `earlier`, one
/// its queue holds right before it (`crate::queue` sends those it holds one
/// behind the other as one submission): where preparing `next` reads title
/// memory on the CPU that `earlier`'s lists write on the card, or runs a
/// step of ours that may. Sent apart, `earlier` is in the air when `next`
/// is prepared, and the read waits for its landing or is done on the card
/// behind it ([`late_blocked`], [`plan_card_order`]). In one submission
/// every list's steps are done before any of its lists runs
/// (`HostList::run_deferred`): the read would take the bytes from before
/// the write. Also where `earlier` wrote a texture read through a buffer or
/// a readback object: the copies of those go behind the submission that
/// wrote them (`crate::copyback::behind`).
pub(crate) fn sent_apart(earlier: &[&HostList], next: &[&HostList]) -> bool {
    if crate::copyback::wrote(earlier) {
        return true;
    }
    // What `earlier` would have in the air: the ranges its shaders write,
    // by copy, and the title memory its read-backs of textures write.
    let mut written: Vec<(usize, usize)> = Vec::new();
    let mut by_copy: Vec<(usize, usize, usize)> = Vec::new();
    for list in earlier {
        let deferred = list.deferred();
        for step in &deferred.copies {
            if let Step::GpuWrite(shadow, address, len) = step
                && *len > 0
            {
                written.push((*address, address.saturating_add(*len)));
                by_copy.push((std::sync::Arc::as_ptr(shadow) as usize, *address, address.saturating_add(*len)));
            }
        }
        for &(_, at, [row, rows, pitch]) in &deferred.backs {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                written.push((at, at.saturating_add(span)));
                by_copy.push((0, at, at.saturating_add(span)));
            }
        }
    }
    if written.is_empty() {
        return false;
    }
    join_ranges(&mut written, std::iter::empty());
    join_copy_ranges(&mut by_copy, std::iter::empty());
    // As [`blocked_by_steps`], with no plan: a step the plan would take to
    // the card behind `earlier` is one to send apart too.
    let any_written = |from: usize, len: usize| touches(&written, from, from.saturating_add(len));
    next.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            &Step::Copy(dst, src, len) => any_written(src, len) || any_written(dst, len),
            &Step::Fill(_, src, len) | &Step::HostRead(src, len, _) => any_written(src, len),
            Step::Refresh(shadow, address, len) | Step::Exact(shadow, address, len) => {
                let copy = std::sync::Arc::as_ptr(shadow) as usize;
                touches_other(&written, &by_copy, copy, *address, address.saturating_add(*len))
            }
            Step::Run(_) => true,
            Step::GpuWrite(..) | Step::Host(_) => false,
        })
    })
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
/// Where the title's bytes could not be put in beside the flights' writes
/// (`Shadow::merge_under_writes`): the spans (copy, as in `Line::by_copy`;
/// address, end) whose flights must land first. Every span is merged, not
/// only those up to the first that could not be.
fn stale_under_flights(runs: &[&HostList]) -> Vec<(usize, usize, usize)> {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            // A range brought up to date exactly by the engine's size
            // (`Step::Exact`) leaves what shaders may be writing alone just
            // as a plain refresh does.
            let refreshed = match step {
                Step::Refresh(shadow, address, len) => Some((shadow, address, len)),
                Step::Exact(shadow, address, len) => Some((shadow, address, len)),
                _ => None,
            };
            if let Some((shadow, address, len)) = refreshed
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    // The title's bytes are put in beside the flights' writes; a wait is
    // still due where that could not be done. At most this many changed
    // runs go up to copies in the card's memory, each a copy of its own
    // there.
    let mut runs_left = 512;
    spans
        .iter()
        .filter(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left))
        .map(|(shadow, from, to)| (Arc::as_ptr(shadow) as usize, *from, *to))
        .collect()
}

/// A fence signal on a queue ([`Host::execute_late`]): goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: crate::object::This, value: u64) -> bool {
    let mut line = line();
    if !line.push_signal(fence, value) {
        return false;
    }
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

/// A queue stands at `wait` for a title fence that is not there yet
/// ([`Host::execute_late`]): whether a signal of that fence in the line
/// gets it there. The signal is set once every flight ahead of it in the
/// line has landed, so what the queue holds behind the wait goes to the
/// card behind those flights and is not kept for the landing: per host
/// queue (`crate::queues`) the fence value behind the last of them (0:
/// none; the flights of a landing under way have run). On the queue's own
/// host queue that is the queue's order, on the other a wait for that
/// value of its fence. The fence itself is still set by the landing, in
/// the line's order, and what the queue sends and signals now joins the
/// line behind the signal.
pub(crate) fn late_fence_met(wait: &crate::fence::FenceWait) -> Option<[u64; 2]> {
    let (fence, value) = wait.asked();
    let mut after = [0; 2];
    for item in &line().line {
        match item {
            Late::Run(f) => after[f.queue] = after[f.queue].max(f.fence),
            Late::Signal(f, v) if f.as_this() == fence && *v >= value => return Some(after),
            Late::Write(..) | Late::Signal(..) => {}
        }
    }
    None
}

/// A queue stands at `wait`, which memory does not meet now ([`Host::execute_late`]):
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed, which
        // the card has run.)
        // A write of a flight in the air counts from its own mark: the value
        // of the flight's host queue fence signalled behind the list that
        // holds it, which is the flight's own fence unless that list ends
        // at the write.
        let mut flight = None;
        let writes = line.in_hand.iter().map(|(at, what, n)| (None, at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Run(f) => {
                flight = Some((f.queue, f.fence));
                None
            }
            Late::Write(at, what, n, mark) => Some((flight.map(|(q, f)| (q, f, *mark)), at, what, n)),
            Late::Signal(..) => None,
        }));
        for (by, at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    // Apply the same predicate as for the word in guest memory.
                    if wait.holds_for(*v) {
                        let mut after = [0; 2];
                        if let Some((queue, fence, mark)) = by {
                            after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                        }
                        return Some(after);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return None;
        }
    }
    settle_now();
    wait.met().then_some([0; 2])
}

/// Settles the flights in the air, if any ([`Host::settle`]). Not from
/// inside a submission.
pub(crate) fn settle_now() {
    let Some(host) = host() else {
        return;
    };
    // Held while settling: no submission starts meanwhile.
    let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle();
}

/// Waits for a title blocked on `fence` reaching `value`
/// (`SetEventOnCompletion` without an event): only until the fence has reached
/// `value` (or until the line is empty with nothing being landed), not until
/// every unrelated flight has landed. The relay sets `Late::Signal` before
/// taking `line()` and notifying `LINE_LANDED`, so a waiter that saw the old
/// value under `line()` is woken.
pub(crate) fn settle_for_fence_value(fence: crate::object::This, value: u64) {
    let Some(host) = host() else {
        return;
    };
    let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    relay_wait(|line| crate::fence::value(fence) >= value || (line.line.is_empty() && !line.settling));
}

/// The title makes its renderer's resources again for a new render size:
/// the flights in the air are settled first, so that nothing of ours still
/// holds, or holds in flight, targets of the old size (as before a swap
/// chain's resize).
pub fn renderer_resetting() {
    settle_now();
}

/// The lander ([`Host::execute_late`]): resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
fn lander() {
    frame_priority();
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        let _span = crate::prof::span(crate::prof::Site::Land);
        for (lists, order) in landed {
            crate::list::recycle(lists, &order);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls ([`Host::execute_late`]; it takes locks a waiter may
/// hold). It never ends; the process ends it.
fn late_helper() {
    frame_priority();
    priority::enter();
    loop {
        {
            let mut line = line();
            while !line.poke {
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        let _span = crate::prof::span(crate::prof::Site::LateWait);
        crate::queue::release_held(crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of [`Host::execute_late`], once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("larp-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("larp-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("larp-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
        if let Err(e) = std::thread::Builder::new().name("larp-plane-warm".into()).spawn(warm_plane_pipelines) {
            tracing::warn!(error = %e, "depth planes: no thread to make their pipelines ahead; made at first use");
        }
    });
}

/// Makes the depth-plane pass's pipelines ([`PlanePass::pipeline`]) for both
/// kinds of twin and the depth formats [`record_plane_pass`] names, on a
/// thread of its own once the title first submits. Made at first use
/// instead, each one compiled its shaders with FXC (never cached) and made
/// its pipeline on the title's recording thread.
fn warm_plane_pipelines() {
    let Some(pass) = plane_pass() else { return };
    let t = std::time::Instant::now();
    // D24_UNORM_S8_UINT, D32_FLOAT_S8X24_UINT, D32_FLOAT, D16_UNORM: the
    // depth-stencil formats `record_plane_pass` names.
    let mut made = 0;
    for steps in [false, true] {
        for format in [45, 20, 40, 55] {
            if pass.pipeline(steps, DXGI_FORMAT(format)).is_some() {
                made += 1;
            }
        }
    }
    tracing::info!(made, ms = t.elapsed().as_secs_f64() * 1000.0, "depth planes: pipelines made ahead, off the title's threads");
}

/// With [`Host::execute_late`]: waits until `done` says so of the line, looked at each
/// time flights have landed. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
fn relay_wait(done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    let _time = crate::perf::time(crate::perf::Work::Wait);
    crate::prof::note(crate::cpuprof::FLIGHTS, 0);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`Host::execute_late`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights ([`Host::execute_late`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
fn relay_worker() {
    let Some(host) = host() else {
        return;
    };
    frame_priority();
    priority::enter();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    let mut items = Vec::new();
    loop {
        let next = {
            let mut line = line();
            while line.line.is_empty() {
                line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            // SAFETY: plain queries.
            let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
            line.take_ready(completed, &mut items)
        };
        match next {
            Ok(()) => {
                let _span = crate::prof::span(crate::prof::Site::Relay);
                host.relay_land(&mut items, &mut fetch);
            }
            Err((queue, target)) => {
                // SAFETY: the flight's queue's fence and this thread's event.
                if let Err(e) = unsafe { host.fences[queue].SetEventOnCompletion(target, event) } {
                    fail(format_args!("the thread that lands submissions sent ahead could not wait for the card ({e})"));
                }
                wait_card(event, queue, target);
            }
        }
    }
}

/// [`Host::execute_late`]: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, _, _), found) in work.iter().zip(found) {
        for (at, n) in found {
            shadow.relay_merge(at, n, &mut now, &mut title);
        }
    }
}

/// Appends `range` to the slot for `key` in `out`, creating the slot via
/// `make` on first sight and deduplicating identical ranges within it.
fn push_declared_range<T>(
    out: &mut Vec<(T, Vec<(usize, usize)>)>,
    by_key: &mut FastMap<usize, usize>,
    key: usize,
    make: impl FnOnce() -> T,
    range: (usize, usize),
) {
    if let Some(&idx) = by_key.get(&key) {
        let ranges = &mut out[idx].1;
        if !ranges.contains(&range) {
            ranges.push(range);
        }
    } else {
        let idx = out.len();
        by_key.insert(key, idx);
        out.push((make(), vec![range]));
    }
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut by_shadow: FastMap<usize, usize> = FastMap::default();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        push_declared_range(
            &mut back,
            &mut by_shadow,
            std::sync::Arc::as_ptr(shadow) as usize,
            || shadow.clone(),
            (address, address + len),
        );
    };
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                add(shadow, *address, *len);
            }
        }
        // What the list's card copies write ([`copy_late`]).
        list.card_declared.each(|(shadow, address, len)| add(shadow, *address, *len));
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`Host::execute_late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    // The copies into textures' readback buffers have run: their buffers go.
    list.deferred().texture_backs.clear();
    let readback_backs = std::mem::take(&mut list.deferred().readback_backs);
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
fn hand_back(back: &[Declared]) {
    // Every range first (the pieces that differ, found on several threads),
    // then the merges, in order. Each byte compared once: the world
    // declares dozens of views of its 174 MB heap that overlap almost
    // entirely, and comparing every one whole was gigabytes a frame
    // (0.3-0.5 s) for the few MB shaders wrote. Only ranges that overlap or
    // touch are joined: what lies between two was not given to shaders
    // (the snapshot does not hold it).
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            continue;
        }
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    let found = crate::shadow::find_all_stretches(&work);
    for ((shadow, from, to), found) in work.iter().zip(found) {
        shadow.copy_back_with(*from, to - from, found);
    }
    for (shadow, declared) in back {
        shadow.copy_back_done(declared);
    }
}

impl Host {
    /// A new list, open for recording on one of this thread's allocators.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_for(false)
    }

    /// [`Host::new_list`], of the compute type where `compute`
    /// (`crate::queues::compute_list`).
    pub(crate) fn new_list_for(&self, compute: bool) -> windows::core::Result<HostList> {
        let list = self.make_list(true, compute)?;
        list.pass_open();
        Ok(list)
    }

    /// A new list, closed and on no allocator, as one given back is
    /// ([`HostList::release`]): [`HostList::reset`] opens it.
    pub(crate) fn new_closed_list(&self, compute: bool) -> windows::core::Result<HostList> {
        self.make_list(false, compute)
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    fn own_pair(&self) -> Option<Prelude> {
        self.own_pair_for(false)
    }

    /// [`Host::own_pair`], of the compute type where `compute`.
    fn own_pair_for(&self, compute: bool) -> Option<Prelude> {
        let kind = if compute { crate::queues::COMPUTE_TYPE } else { D3D12_COMMAND_LIST_TYPE_DIRECT };
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(kind)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, kind, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's prelude or list behind.
    fn prelude_list(&self, compute: bool) -> Option<ID3D12GraphicsCommandList> {
        self.closed_list(crate::allocators::kind(compute))
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    fn make_list(&self, open: bool, compute: bool) -> windows::core::Result<HostList> {
        let kind = crate::allocators::kind(compute);
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(kind, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(kind, &self.device)?)
        };
        let prelude = OnceLock::new();
        let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
        Ok(HostList {
            stream: crate::record::Stream::new(crate::record::Card(list7.clone())),
            unchanged: std::sync::atomic::AtomicBool::new(false),
            twin_proofs: Mutex::default(),
            raw: list,
            compute,
            raw7: list7,
            deferred: Mutex::default(),
            held_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; HELD_LATELY],
            kept_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; KEPT_LATELY],
            scratch: Mutex::default(),
            named: Mutex::default(),
            read_lately: [const { std::sync::atomic::AtomicUsize::new(0) }; READ_LATELY],
            touched: std::sync::atomic::AtomicU16::new(0),
            structures: Mutex::default(),
            traced_lately: std::sync::atomic::AtomicU64::new(0),
            heap_passes: Mutex::default(),
            entries: Mutex::default(),
            away: Mutex::default(),
            has_away: std::sync::atomic::AtomicBool::new(false),
            has_open_uses: std::sync::atomic::AtomicBool::new(false),
            has_ends_at_write: std::sync::atomic::AtomicBool::new(false),
            has_barrier: std::sync::atomic::AtomicBool::new(false),
            rt_owed: std::sync::atomic::AtomicBool::new(false),
            rt_run: Mutex::default(),
            title: false,
            dirty: std::sync::atomic::AtomicBool::new(lease.is_some()),
            twins: Mutex::default(),
            twin_lately: std::sync::atomic::AtomicUsize::new(0),
            pass_state: std::sync::atomic::AtomicBool::new(false),
            uses_changed: std::sync::atomic::AtomicU64::new(0),
            texture_writes: std::sync::atomic::AtomicU64::new(0),
            prelude,
            behind: OnceLock::new(),
            leases: Mutex::new([lease, None, None]),
            indirect_args: Mutex::default(),
            card_constants: Mutex::default(),
            tailed_constants: Mutex::default(),
            card_reads: Held::default(),
            repeat: std::sync::atomic::AtomicU8::new(0),
            card_fills: Mutex::default(),
            card_declared: Held::default(),
            card_closed: Held::default(),
            id: std::sync::atomic::AtomicU64::new(fresh_id()),
            refresh_epoch: std::sync::atomic::AtomicU64::new(0),
            queries: crate::query::OnList::default(),
            stamp: std::sync::atomic::AtomicU32::new(crate::hud::NO_STAMP),
            prof: crate::gpuprof::OnList::new(),
        })
    }

    /// A list for the sends ahead of a submission ([`Host::small_send`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    fn small_list(&self) -> Option<Small> {
        self.small_list_for(false)
    }

    /// [`Host::small_list`], of the compute type where `compute`: for a
    /// list sent among a compute submission's.
    fn small_list_for(&self, compute: bool) -> Option<Small> {
        let kind = crate::allocators::kind(compute);
        let finished = FINISHED.load(Ordering::Acquire);
        let mut released = Vec::new();
        let kept = {
            let mut pool = SMALL_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            // Those whose submission has finished give their allocators and
            // the copies they name back outside `SMALL_LISTS` (allocator drop
            // resets the allocator).
            for (_, lease, _, held) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if lease.is_some() || !held.is_empty() {
                    released.push((lease.take(), std::mem::take(held)));
                }
            }
            pool.iter()
                .position(|(n, _, list, _)| *n <= finished && is_compute(list) == compute)
                .map(|i| pool.swap_remove(i).2)
        };
        drop(released);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(kind)?,
        };
        match crate::allocators::open(kind, &list) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// A list of ours with the title's wait for earlier work as
    /// `crate::barriers::sync_wait` records it, for a title list submitted
    /// again with no reset since ([`Repeat`]): one of the small lists, kept
    /// until submission `number` has finished, so that no list is sent
    /// again while it may be on the card. `None` where no list could be
    /// had, the wait not be recorded or the list not be closed.
    fn sync_list(&self, number: u64, compute: bool) -> Option<ID3D12CommandList> {
        let (lease, list) = self.small_list_for(compute)?;
        let timed = crate::gpuprof::own(&list, crate::gpuprof::SYNC, false);
        let recorded = crate::barriers::sync_on(&list).is_ok();
        if recorded {
            timed.end(&list);
        } else {
            timed.unused();
        }
        // (A list not sent is not closed for the card's times: they are
        // not read.)
        // SAFETY: an open list of ours; closed also where nothing was
        // recorded, as a list kept is.
        let closed = unsafe { list.Close() }.is_ok();
        let out = if recorded && closed { list.cast().ok() } else { None };
        keep_small(number, (lease, list), Vec::new());
        out
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// (A buffer object's close whose copy lies in card memory the CPU maps
    /// is written into it in place where that is safe, with no upload:
    /// `crate::shadow`'s `in_place`.)
    /// Buffer objects' and taken buffers' go to the copy queue
    /// ([`Host::copy_send`]), in the order they were taken, and order
    /// neither host queue: every host submission from this one on goes
    /// behind them ([`Host::behind_copies`]). Each was taken at the title's
    /// event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that. Those are given back, for
    /// the caller to send once the submission's texture uploads are on the
    /// graphics queue ([`Host::readback_list`]).
    ///
    /// Drains disjoint `pieces_send` and `small_send` (non-readback)
    /// copies into a single `copy_send_refs` submission with zero
    /// per-copy COM clones and batched retirement.
    fn small_and_heap_send(&self, number: u64) -> Vec<crate::shadow::OwnedSend> {
        let crate::pieces::Taken { copies: pieces, refills } = crate::pieces::take();
        let owned_all = if crate::shadow::owned_sends_waiting() {
            crate::shadow::owned_sends(number)
        } else {
            Vec::new()
        };
        if pieces.is_empty() && owned_all.is_empty() {
            return Vec::new();
        }
        thread_local! {
            static SEND_SCRATCH: std::cell::RefCell<(
                Vec<crate::shadow::OwnedSend>,
                Vec<crate::shadow::OwnedSend>,
                Vec<ID3D12Resource>,
                Vec<std::sync::Arc<crate::shadow::Shadow>>,
            )> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
        }
        SEND_SCRATCH.with(|cell| {
            let (owned, up, retired_up, retired_shadows) = &mut *cell.borrow_mut();
            owned.clear();
            up.clear();
            retired_up.clear();
            retired_shadows.clear();
            for send in owned_all {
                if send.copy.readback().is_some() {
                    owned.push(send);
                } else {
                    up.push(send);
                }
            }
            let total = pieces.len() + up.len();
            if total > 0 {
                // The memory of the pieces the copies go into: each took its
                // chunks before its bytes were queued (`crate::pieces::make`).
                if !pieces.is_empty() {
                    crate::sparse::send(self);
                }
                if refills {
                    self.pieces_behind_queues();
                }
                let mut copies: Vec<CopyRef<'_>> = Vec::with_capacity(total);
                for c in &pieces {
                    copies.push(CopyRef {
                        to: &c.to,
                        from: &c.from,
                        offset: c.offset,
                        at: c.at,
                        len: c.len,
                    });
                }
                for send in &*up {
                    // (A buffer object's close: the parts that changed.)
                    for (at, offset, len) in send.copies() {
                        copies.push(CopyRef { to: &send.copy.buffer, from: &send.upload, offset, at, len });
                    }
                }
                self.copy_send_refs(number, &copies);
                drop(copies);
                let mut retired_bytes: usize = pieces
                    .iter()
                    .fold(0usize, |acc, c| acc.saturating_add(c.len as usize));
                for send in up.drain(..) {
                    if send.own_buffer() {
                        retired_bytes = retired_bytes.saturating_add(send.len as usize);
                        retired_up.extend(send.upload.into_owned());
                    }
                    retired_shadows.push(send.copy);
                }
                if !pieces.is_empty() || !retired_up.is_empty() || !retired_shadows.is_empty() {
                    retire_release(
                        retired_bytes,
                        (pieces, std::mem::take(retired_up), std::mem::take(retired_shadows)),
                    );
                }
            }
            if up.capacity() > 256 {
                up.shrink_to(256);
            }
            std::mem::take(owned)
        })
    }

    /// The readback objects' bytes [`Host::small_and_heap_send`] gave back
    /// for submission `number`, in the order they were taken, as a closed
    /// list for the graphics queue: [`Host::texture_send`] sends it behind
    /// the submission's texture uploads, as they always went, in the same
    /// call. `None` for none.
    fn readback_list(&self, number: u64, owned: Vec<crate::shadow::OwnedSend>) -> Option<ID3D12CommandList> {
        if owned.is_empty() {
            return None;
        }
        self.graphics_send();
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let closed = unsafe {
            (|| -> windows::core::Result<ID3D12CommandList> {
                let timed = crate::gpuprof::own(&list, crate::gpuprof::BUFFER_UPLOADS, false);
                scoped_uav_barriers(&list, owned.iter().map(|send| &send.copy.buffer));
                for send in &owned {
                    for (at, offset, len) in send.copies() {
                        list.CopyBufferRegion(&send.copy.buffer, at, &*send.upload, offset, len);
                    }
                }
                timed.end(&list);
                list.Close()?;
                list.cast()
            })()
        };
        let closed = match closed {
            Ok(closed) => closed,
            Err(e) => fail(format_args!("readback objects' bytes could not be sent up ({e})")),
        };
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::with_capacity(owned.len());
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_bytes: usize = 0;
        for send in owned {
            if send.own_buffer() {
                retired_bytes = retired_bytes.saturating_add(send.len as usize);
                retired_up.extend(send.upload.into_owned());
            }
            held.push(send.copy);
        }
        if !retired_up.is_empty() {
            retire_release(retired_bytes, retired_up);
        }
        keep_small(number, (lease, list), held);
        Some(closed)
    }

    /// A list of the copy queue's for [`Host::copy_send`], open on one of
    /// this thread's copy allocators: one whose submission has finished, or
    /// a new one. [`keep_copy`] keeps it once it is closed and sent.
    fn copy_list(&self) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut dropped_leases = Vec::new();
        let kept = {
            let mut pool = COPY_LISTS.lock().unwrap_or_else(|e| e.into_inner());
            // Those whose submission has finished give their allocators back
            // (dropped outside COPY_LISTS so allocator.Reset() does not hold the lock).
            for (_, lease, _) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if let Some(l) = lease.take() {
                    dropped_leases.push(l);
                }
            }
            pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i).2)
        };
        drop(dropped_leases);
        let list = match kept {
            Some(list) => list,
            None => self.closed_list(crate::allocators::COPY)?,
        };
        match crate::allocators::open(crate::allocators::COPY, &list) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "copy queue: no list");
                None
            }
        }
    }

    pub(crate) fn copy_send_refs(&self, number: u64, copies: &[CopyRef<'_>]) {
        if copies.is_empty() {
            return;
        }
        let info = |i: usize| {
            let c = &copies[i];
            (c.to.as_raw() as usize, c.from.as_raw() as usize, c.at, c.offset, c.len)
        };
        let mut runs = copy_stream::prepare(copies.len(), info, || copy_runs(copies));
        let count = runs.len();
        if count == 0 {
            return;
        }
        let mut emit_run = |list: &ID3D12GraphicsCommandList, k: usize| {
            runs.emit(k, info, |i, len| {
                let c = &copies[i];
                // SAFETY: the list is open and the caller keeps both buffers alive.
                // Emission joins only contiguous ranges in the same pair of buffers.
                unsafe { list.CopyBufferRegion(c.to, c.at, c.from, c.offset, len) };
            });
        };
        // Copies that write the same bytes: cut into pieces that share no
        // byte, each holding its last writer's bytes, so that one list holds
        // them all with no order among them and no barrier between runs.
        let pieces = (count > 1).then(|| {
            thread_local! {
                static PLANNER: std::cell::RefCell<copy_plan::Planner> = const { std::cell::RefCell::new(copy_plan::Planner::new()) };
            }
            let places: Vec<copy_plan::Place> = copies
                .iter()
                .map(|c| copy_plan::Place { to: c.to.as_raw() as usize, at: c.at, from: c.from.as_raw() as usize, offset: c.offset, len: c.len })
                .collect();
            let mut pieces = Vec::new();
            PLANNER.with(|p| p.borrow_mut().plan(&places, &mut pieces));
            pieces
        });
        let Some((lease, list)) = self.copy_list() else {
            fail(format_args!("no list for the copy queue"));
        };
        // SAFETY: the list's last submission finished; live buffers (the
        // caller keeps them until this one has). A piece lies inside its copy.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                let timed = crate::gpuprof::own(&list, crate::gpuprof::BUFFER_UPLOADS, true);
                match &pieces {
                    Some(pieces) => {
                        for piece in pieces {
                            let c = &copies[piece.copy as usize];
                            list.CopyBufferRegion(c.to, c.at + piece.skip, c.from, c.offset + piece.skip, piece.len);
                        }
                    }
                    None => emit_run(&list, 0),
                }
                timed.end(&list);
                list.Close()?;
                crate::residency::gate(&self.copy_queue);
                crate::calls::lists(&self.copy_queue, &[Some(list.cast()?)]);
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("copies could not be sent on the copy queue ({e})"));
        }
        keep_copy(number, (lease, list));
        COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    }

    /// Signals [`Host::copy_fence`] once behind any unsignalled copy-queue
    /// work so [`Host::copy_queue`] can advance and signal concurrently with
    /// CPU submission preparation. Called under the submission lock, as
    /// [`Host::copy_send`] is.
    fn signal_copies(&self) {
        if COPIES_UNSIGNALLED.swap(false, Ordering::Relaxed) {
            let value = self.copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our queue and its fence.
            const FAILED: &str = "the copy queue's fence could not be signalled";
            if let Err(e) = unsafe { crate::calls::signal(&self.copy_queue, &self.copy_fence, value, FAILED) } {
                fail(format_args!("{FAILED} ({e})"));
            }
            self.copy_sent.store(value, Ordering::Release);
        }
    }

    /// Ahead of a send that writes a live piece's bytes again (a vertex
    /// copy's fill, `crate::pieces::Taken::refills`): the copy queue runs
    /// nothing sent to it from here on before each host queue has run the
    /// lists sent to it so far, which may read those bytes: a wait on the
    /// copy queue for the queue's own fence at the value last signalled,
    /// unless it waits for that much already or the fence has reached it.
    /// Otherwise the copy may land while a list still reads the piece (a
    /// vertex buffer a draw or a structure build reads half old and half
    /// new). A piece's first bytes, and the buffer objects' uploads, go into
    /// memory no list sent before reads, and run beside the host queues as
    /// before, so streaming is not held behind the frame when nothing is
    /// refilled.
    ///
    /// Under the submission lock, as the sends and every signal of the host
    /// queues' fences are: the value waited for is already on its queue, and
    /// a host queue waits only for copy signals sent before this, so no
    /// queue waits for one behind its own wait.
    fn pieces_behind_queues(&self) {
        static WAITED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
        for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
            let value = self.signalled[queue].load(Ordering::Acquire);
            if value <= WAITED[queue].load(Ordering::Relaxed) {
                continue;
            }
            WAITED[queue].store(value, Ordering::Relaxed);
            // SAFETY: a plain query.
            if unsafe { self.fences[queue].GetCompletedValue() } >= value {
                continue;
            }
            // SAFETY: the copy queue and a host queue's fence, at a value
            // whose signal is on that queue.
            const FAILED: &str = "the copy queue could not be told to wait for a host queue";
            if let Err(e) = unsafe { crate::calls::wait(&self.copy_queue, &self.fences[queue], value, FAILED) } {
                fail(format_args!("{FAILED} ({e})"));
            }
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far ([`Host::copy_send`]):
    /// the copy queue's fence signalled behind what it was sent since its
    /// last signal, and a wait on the queue for that value, unless the
    /// queue was told to wait for that much before or the fence has reached
    /// it. Called under the submission lock, as [`Host::copy_send`] is; taken
    /// under the lock of [`Host::copy_waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the copies.
    fn behind_copies(&self, queue: usize) {
        self.signal_copies();
        let value = self.copy_sent.load(Ordering::Acquire);
        let mut waited = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if value <= waited[queue] {
            return;
        }
        waited[queue] = value;
        // SAFETY: a plain query.
        if unsafe { self.copy_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the copy queue's fence, at a value whose
        // signal is on the copy queue.
        const FAILED: &str = "a host queue could not be told to wait for the copy queue";
        if let Err(e) = unsafe { crate::calls::wait(&self.queues[queue], &self.copy_fence, value, FAILED) } {
            fail(format_args!("{FAILED} ({e})"));
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry. Behind the textures' lists, in the same call: the
    /// readback objects' bytes `readbacks` ([`Host::readback_list`]).
    fn texture_send(&self, number: u64, readbacks: Vec<crate::shadow::OwnedSend>) {
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        let (first, handles) = self.mips_send(number);
        let second = crate::texevents::take().and_then(|drained| self.texture_drain(number, drained));
        // The readback objects' bytes go behind the texture uploads, as
        // they always went (MrEikka/jaxe@c3a9cd2d, crates/jaxe-gpu/src/host.rs:
        // the readback list through `layer_execute`).
        let third = self.readback_list(number, readbacks);
        // The lists go to the queue in one call, in their order: nothing
        // is sent between them, and each call into the queue is a round
        // through the driver whatever the number of its lists.
        let mut lists = [const { None }; 3];
        let mut count = 0;
        for list in [first, second, third].into_iter().flatten() {
            lists[count] = Some(list);
            count += 1;
        }
        // A loaded handle's upload is on the queue ahead of anything sent
        // from here on (`crate::mips::level_image`, which reads the card's
        // copy on its own thread once it is told so: not before the call
        // that carries the lists has been asked for).
        //
        // In a submission to the graphics queue the lists need no call of
        // their own: they go first in the call of the submission's lists
        // (`crate::calls::Holding`). What they write is read by those
        // lists as it is by a list's prelude, which shares a call with its
        // list already: textures by their layouts, buffers of title memory
        // under the barriers both record.
        if count == 0 {
            crate::mips::sent(&handles);
        } else {
            crate::residency::gate(&self.queues[crate::queues::GRAPHICS]);
            // SAFETY: closed lists and our queue.
            unsafe { crate::calls::lists_held(&self.queues[crate::queues::GRAPHICS], &lists[..count], move || crate::mips::sent(&handles)) };
        }
        let due = crate::texevents::due();
        if !due.is_empty() {
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
        }
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            // (A slot shows only a texture that was made.)
            if let Some(texture) = hosted.made() {
                crate::descriptor::unmake_shown(handle, texture);
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued: its list,
    /// closed, for the caller to send (`None` with no upload).
    fn texture_drain(&self, number: u64, drained: crate::texevents::Drained) -> Option<ID3D12CommandList> {
        let mut closed = None;
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger`).
        for (handle, hosted) in drained.unbind {
            crate::texevents::linger(handle, hosted);
        }
        if !drained.uploads.is_empty() {
            // (Its textures are the title's streamed ones, named by views
            // in heaps: not tracked per flight.) One with no drain yet is
            // read by no list sent so far (`crate::texevents::hold`).
            if drained.uploads.iter().any(|u| u.hosted.ready()) {
                self.graphics_send();
            } else {
                self.sends_made.store(true, Ordering::Relaxed);
            }
            let read = crate::texevents::shader_read();
            let Some((lease, list)) = self.small_list() else {
                fail(format_args!("no host list for the texture events' uploads"));
            };
            // Each texture moves once to the copy state and once out of it,
            // however many uploads of it the drain has.
            let mut seen = FastSet::with_capacity_and_hasher(drained.uploads.len(), FastHash::default());
            // (Each with its texture, made here if neither the texture
            // thread nor a slot needed it yet; one the host had no memory
            // for has no copy and no state. In the order of their first
            // uploads.)
            let mut textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> =
                Vec::with_capacity(drained.uploads.len());
            textures.extend(
                drained
                    .uploads
                    .iter()
                    .map(|u| &*u.hosted)
                    .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
                    .filter_map(|h| Some((h, h.texture()?))),
            );
            let mut to_copy: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(textures.len());
            let mut to_read: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(textures.len());
            for (h, texture) in &textures {
                if h.ready() {
                    to_copy.push(transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST));
                }
                to_read.push(transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read));
            }
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held by the drain until then),
            // footprints inside them.
            let sent = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    let timed = crate::gpuprof::own(&list, crate::gpuprof::TEXTURE_UPLOADS, false);
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    // An upload the next one writes over is not copied (its
                    // buffer is still held below).
                    for (i, upload) in drained.uploads.iter().enumerate() {
                        if drained.uploads.get(i + 1).is_some_and(|next| upload.superseded_by(next)) {
                            continue;
                        }
                        let Some((buffer, copies)) = upload.copies() else { continue };
                        let Some(texture) = upload.hosted.made() else { continue };
                        for (subresource, footprint) in copies {
                            let to = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(texture),
                                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                            };
                            let from = D3D12_TEXTURE_COPY_LOCATION {
                                pResource: std::mem::transmute_copy(buffer),
                                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                            };
                            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        }
                    }
                    if !to_read.is_empty() {
                        list.ResourceBarrier(&to_read);
                    }
                    timed.end(&list);
                    list.Close()?;
                    list.cast()
                })()
            };
            match sent {
                Ok(list) => closed = Some(list),
                Err(e) => fail(format_args!("the texture events' uploads could not be sent ({e})")),
            }
            for (h, _) in &textures {
                h.set_sent(number);
            }
            keep_small(number, (lease, list), Vec::new());
        }
        // Until this submission has finished (it is counted started).
        retire_each_once(drained.uploads.into_iter().filter_map(|upload| upload.buffer()));
        make_slots(drained.mirrors, crate::descriptor::mirror_now);
        closed
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it). Gives its list, closed, for the caller to
    /// send (`None` with nothing to run), and the handles shown, which the
    /// caller tells `crate::mips::sent` of once the list is on the queue.
    fn mips_send(&self, number: u64) -> (Option<ID3D12CommandList>, Vec<u64>) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return (None, Vec::new());
        }
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
            wave: MipsWaveSlot,
        }
        enum WaveOp<'a> {
            Upload { into: usize, buffer: &'a ID3D12Resource, copies: &'a [(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)] },
            Copy { from: usize, into: usize, subresources: &'a [(u32, u32)] },
        }
        // (A texture the host had no memory for has no copy and no state.)
        fn find(
            seen: &mut Vec<Seen>,
            seen_idx: &mut FastMap<usize, usize>,
            hosted: &std::sync::Arc<Hosted>,
        ) -> Option<usize> {
            let key = std::sync::Arc::as_ptr(hosted) as usize;
            if let Some(&i) = seen_idx.get(&key) {
                return Some(i);
            }
            let texture = hosted.texture()?.clone();
            let state = if hosted.ready() { hosted.rest() } else { D3D12_RESOURCE_STATE_COPY_DEST };
            let i = seen.len();
            seen.push(Seen { hosted: hosted.clone(), texture, state, wave: MipsWaveSlot::new(state) });
            seen_idx.insert(key, i);
            Some(i)
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            // (A resting state that holds the copy's read needs no move.)
            if !seen[i].state.contains(state) {
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        // A flight in the air reads neither a texture with no drain yet
        // (`crate::texevents::handle_shows`) nor one being moved: a card
        // copy reads its source in its resting state, as the flight's
        // shaders do. Only a texture filled again goes behind the flights.
        if ops.iter().any(|op| matches!(op, Op::Upload { into, .. } | Op::Copy { into, .. } if into.ready())) {
            self.graphics_send();
        } else {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the mip handles' copies"));
        };
        let mut seen: Vec<Seen> = Vec::new();
        let mut seen_idx: FastMap<usize, usize> = FastMap::default();
        let mut shows = Vec::new();
        let mut buffers = Vec::new();
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints and
        // subresources inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<Option<ID3D12CommandList>> {
                let timed = crate::gpuprof::own(&list, crate::gpuprof::TEXTURE_UPLOADS, false);
                let mut barriers = Vec::new();
                let mut wave_ops: Vec<WaveOp<'_>> = Vec::new();
                let mut wave_gen: u32 = 1;
                // Whether the list has anything to run (a list of handles'
                // shows alone may not).
                let mut recorded = false;
                let mut flush_wave = |list: &ID3D12GraphicsCommandList,
                                      seen: &[Seen],
                                      barriers: &mut Vec<D3D12_RESOURCE_BARRIER>,
                                      wave_ops: &mut Vec<WaveOp<'_>>| {
                    recorded |= !barriers.is_empty() || !wave_ops.is_empty();
                    if !barriers.is_empty() {
                        list.ResourceBarrier(barriers);
                        barriers.clear();
                    }
                    for wop in wave_ops.drain(..) {
                        match wop {
                            WaveOp::Upload { into, buffer, copies } => {
                                for &(subresource, footprint) in copies {
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[into].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(buffer),
                                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                                    };
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            WaveOp::Copy { from: f, into, subresources } => {
                                for &(source, destination) in subresources {
                                    let to = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[into].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: destination },
                                    };
                                    let from = D3D12_TEXTURE_COPY_LOCATION {
                                        pResource: std::mem::transmute_copy(&seen[f].texture),
                                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: source },
                                    };
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                        }
                    }
                };
                for op in &ops {
                    match op {
                        Op::Upload { into, buffer, copies } => {
                            buffers.push(buffer.clone());
                            let Some(i) = find(&mut seen, &mut seen_idx, into) else { continue };
                            if seen[i].wave.conflicts(wave_gen, D3D12_RESOURCE_STATE_COPY_DEST) {
                                flush_wave(&list, &seen, &mut barriers, &mut wave_ops);
                                wave_gen += 1;
                            }
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            seen[i].wave.mark(wave_gen, D3D12_RESOURCE_STATE_COPY_DEST);
                            wave_ops.push(WaveOp::Upload { into: i, buffer, copies });
                        }
                        Op::Copy { from, into, subresources } => {
                            let (Some(f), Some(i)) = (find(&mut seen, &mut seen_idx, from), find(&mut seen, &mut seen_idx, into)) else {
                                continue;
                            };
                            if f == i {
                                continue;
                            }
                            if seen[f].wave.conflicts(wave_gen, D3D12_RESOURCE_STATE_COPY_SOURCE)
                                || seen[i].wave.conflicts(wave_gen, D3D12_RESOURCE_STATE_COPY_DEST)
                            {
                                flush_wave(&list, &seen, &mut barriers, &mut wave_ops);
                                wave_gen += 1;
                            }
                            move_to(&mut seen, f, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut barriers);
                            move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                            seen[f].wave.mark(wave_gen, D3D12_RESOURCE_STATE_COPY_SOURCE);
                            seen[i].wave.mark(wave_gen, D3D12_RESOURCE_STATE_COPY_DEST);
                            wave_ops.push(WaveOp::Copy { from: f, into: i, subresources });
                        }
                        Op::Shows { handle, hosted } => {
                            let _ = find(&mut seen, &mut seen_idx, hosted);
                            shows.push((*handle, hosted.clone()));
                        }
                    }
                }
                flush_wave(&list, &seen, &mut barriers, &mut wave_ops);
                for i in 0..seen.len() {
                    let rest = seen[i].hosted.rest();
                    move_to(&mut seen, i, rest, &mut barriers);
                }
                if !barriers.is_empty() {
                    list.ResourceBarrier(&barriers);
                    recorded = true;
                }
                if recorded {
                    timed.end(&list);
                } else {
                    timed.unused();
                }
                list.Close()?;
                if recorded { list.cast().map(Some) } else { Ok(None) }
            })()
        };
        let closed = match sent {
            Ok(closed) => closed,
            Err(e) => fail(format_args!("the mip handles' copies could not be sent ({e})")),
        };
        for s in &seen {
            s.hosted.drained();
        }
        for (_, hosted) in &shows {
            hosted.set_sent(number);
        }
        // One exchanged with no drain's copies behind it waited behind the
        // handle's entry: it is the entry from here on, before the handles'
        // slots are made again below.
        crate::texevents::handles_sent(&shows);
        let handles: Vec<u64> = shows.iter().map(|(handle, _)| *handle).collect();
        keep_small(number, (lease, list), Vec::new());
        // Until this submission has finished (it is counted started).
        retire_each_once(buffers);
        drop(seen);
        drop(ops);
        let (slots, created) = crate::texevents::mip_slots_to_remake(&handles);
        make_slots(slots, |slot| crate::descriptor::remake(slot, crate::descriptor::host::By::Drain));
        // Slots made null from a handle's record before its first texture.
        for slot in created {
            crate::descriptor::mirror_now(slot);
        }
        drop(shows);
        (closed, handles)
    }

    /// Before the uploads of [`Host::object_send`] go to the graphics
    /// queue: behind the newest compute flight in the air that names one of
    /// their textures (or whose touch is not known). A flight that reads one
    /// through a view picked from a heap is not asked about: the title
    /// writes the memory with its CPU, which on the console no work in the
    /// air is ordered against but by the title's own waits, and those have
    /// been met here too. A texture the card writes (its layout may hold
    /// more than its bytes) goes behind every flight, as other sends do.
    fn object_uploads_order(&self, uploads: &[crate::texevents::ObjectUpload]) {
        use crate::queues::{COMPUTE, GRAPHICS};
        // Render target, depth, unordered access.
        const CARD_WRITES: u32 = 0x1 | 0x2 | 0x4;
        if uploads.iter().any(|u| u.host.flags() & CARD_WRITES != 0) {
            return self.graphics_send();
        }
        self.sends_made.store(true, Ordering::Relaxed);
        let named = self.flights(COMPUTE, 0, |flights, _| {
            let names = |t: &Touch| uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize)));
            flights.iter().rev().find(|(_, touch)| touch.is_none_or(names)).map_or(0, |f| f.0)
        });
        if let Some(fence) = named {
            self.order(GRAPHICS, fence);
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket_into`),
    /// copies every upload in event order, and takes it back.
    fn object_send(&self, number: u64) {
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        self.object_uploads_order(&uploads);
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = std::collections::BTreeSet::new();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        for u in &uploads {
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            crate::barriers::bracket_into(&u.host, crate::barriers::ACCESS_COPY_DEST, &mut to_copy, &mut back);
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the texture events' uploads into texture objects"));
        };
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints
        // inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                let timed = crate::gpuprof::own(&list, crate::gpuprof::TEXTURE_UPLOADS, false);
                crate::barriers::record_textures(&list, &to_copy);
                for u in &uploads {
                    for &(subresource, footprint) in &u.copies {
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.host.texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                        };
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&u.buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                crate::barriers::record_textures(&list, &back);
                timed.end(&list);
                (|| -> windows::core::Result<()> {
                    list.Close()?;
                    crate::residency::gate(&self.queues[crate::queues::GRAPHICS]);
                    crate::calls::lists(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    Ok(())
                })()?;
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the texture events' uploads into texture objects could not be sent ({e})"));
        }
        keep_small(number, (lease, list), Vec::new());
        // Until this submission has finished (it is counted started).
        retire(uploads.into_iter().map(|u| (u.buffer, u.host)).collect::<Vec<_>>());
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: off; the compare pass could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        let list = || self.own_pair().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        let root = card_compare_root_signature(&self.device)?;
        let pso = compute_pipeline(&self.device, CARD_COMPARE_WIDE, &root)?;
        // SAFETY: a live buffer.
        let differs_gpu = unsafe { differs.GetGPUVirtualAddress() };
        Ok(CardWork {
            sync: vec![list()?],
            check: vec![list()?],
            fetch: list()?,
            root,
            pso,
            differs: (differs, data as usize, RESULTS),
            differs_gpu,
            fetched: None,
            results: Results::new((RESULTS / 4) as u32),
            out: 0,
            inflight: self.make_card_inflight(RESULTS),
        })
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        let made = (|| -> windows::core::Result<CardInflight> {
            let slots = inflight_slots(INFLIGHT_FETCH_BYTES);
            let (table, table_data) =
                self.shared_buffer(4 + results).ok_or_else(windows::core::Error::empty)?;
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) =
                self.shared_buffer(fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            let root = card_fetch_root_signature(&self.device)?;
            let pso = compute_pipeline(&self.device, CARD_FETCH, &root)?;
            // SAFETY: live buffers.
            let (table_gpu, fetched_gpu) = unsafe { (table.GetGPUVirtualAddress(), fetched.GetGPUVirtualAddress()) };
            Ok(CardInflight {
                root,
                pso,
                table: (table, table_data as usize, 4 + results),
                fetched: (fetched, fetched_data as usize, slots),
                table_gpu,
                fetched_gpu,
                landed: 0,
                brought: Vec::new(),
            })
        })();
        match made {
            Ok(inflight) => Some(inflight),
            Err(e) => {
                tracing::warn!(error = %e, "card copies' pieces: no fetch inside flights; they are fetched after their flight lands");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`Host::execute_late`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `crate::shadow`'s notes on the relay).
    ///
    /// `compute`: the submission's lists run on the compute queue, and so
    /// does the compare behind them.
    fn card_before(&self, back: &[Declared], flown: bool, compute: bool) -> Option<CardPlan> {
        use std::sync::Arc;
        // The ranges this submission's shaders may write, per copy in card memory.
        let declared: Vec<Declared> = back.iter().filter(|(s, _)| s.carded()).map(|(s, r)| (s.clone(), r.clone())).collect();
        // The submission's copies between host copies ([`copy_late`],
        // [`refresh_late`]).
        let copies = CARD_COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
        // Nothing declared, no copies, and no range marked or sent and not
        // merged: no send follows and the sweep would take and change
        // nothing, so no flight is looked up, no lock taken and no send
        // numbered (the numbers only order real sends against fetches).
        if declared.is_empty() && copies.is_empty() && !crate::shadow::card_dirty_pending() {
            return None;
        }
        // The newest compute flight in the air the sends below go behind
        // ([`Host::graphics_send`]). Taken before the order of the queue is
        // held, which the line's lock must not be taken under.
        let air = self.newest_flight(crate::queues::COMPUTE, 0);
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        *order += 1;
        let sent_as = *order;
        let mut dirty = crate::shadow::card_dirty(sent_as);
        if declared.is_empty() && dirty.is_empty() && copies.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in &declared {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        // The sends below behind the compute flights in the air, and
        // marked for the compute queue's lists ([`Host::sends_signal`]).
        if !dirty.is_empty() || !copies.is_empty() {
            self.sends_made.store(true, Ordering::Relaxed);
        }
        if let Some(latest) = air
            && (!dirty.is_empty() || !copies.is_empty())
        {
            self.order(crate::queues::GRAPHICS, latest);
        }
        // A copy between host copies may write or read a buffer the copy
        // queue was sent bytes for (a taken buffer's copy, a buffer
        // object's): the graphics queue, which runs them, goes behind
        // those first, as the submission's lists do.
        if !copies.is_empty() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        // The send-up's list and the copies' list, closed: sent together below.
        let mut both: [Option<ID3D12CommandList>; 2] = [None, None];
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    (|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })()?;
                    let timed = crate::gpuprof::own(list, crate::gpuprof::CARD_COPIES, false);
                    let copies = |shadow: &crate::shadow::Shadow, staging: &ID3D12Resource, ranges: &[(usize, usize)]| {
                        for &(a, b) in ranges {
                            list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                        }
                    };
                    // All copies first, then one barrier, then all passes.
                    let mut barriers = Vec::new();
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        copies(shadow, staging, ranges);
                        if before.is_some() && !ranges.is_empty() {
                            barriers.push(transition(
                                &shadow.buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            ));
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(&barriers);
                    }
                    // The pass's root signature, its pipeline and the
                    // results' buffer are set at the first copy hashed and
                    // stay set for the others: between their dispatches
                    // only a copy's own two buffers and the constants are
                    // set.
                    let mut bound = false;
                    for (shadow, ranges) in &dirty {
                        let Some((_, before, size)) = shadow.card_sides() else {
                            continue;
                        };
                        let Some(before) = before else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again):
                        // `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        if !bound {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                        }
                        list.SetComputeRootShaderResourceView(1, shadow.gpu(shadow.span().0));
                        list.SetComputeRootUnorderedAccessView(2, before);
                        if !bound {
                            list.SetComputeRootUnorderedAccessView(3, work.differs_gpu);
                            bound = true;
                        }
                        let hash = |run: crate::shadow::CardSpan| {
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(run.pieces, 1, 1);
                        };
                        if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            hash(shadow.card_run(0, usize::MAX));
                        } else {
                            for &(a, b) in ranges {
                                hash(shadow.card_run(a, b));
                            }
                        }
                    }
                    timed.end(list);
                    (|| -> windows::core::Result<()> {
                        list.Close()?;
                        both[0] = Some(list.cast()?);
                        Ok(())
                    })()?;
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        // Behind the send-up, in a list of their own (every buffer starts
        // it in the common state and is in one state there: a copy's
        // source, or its destination): the copies between host copies,
        // behind the flights' shader writes (the graphics queue's by its
        // order, the compute queue's by the wait above), ahead of the
        // submission's lists.
        if !copies.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair()) else {
                fail(format_args!("no host list for copies between host copies on the card"));
            };
            let (allocator, list) = &sync;
            // SAFETY: as for the send-up's list; the ranges lie in the
            // buffers (checked when they were planned).
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    (|| -> windows::core::Result<()> {
                        allocator.Reset()?;
                        list.Reset(allocator, None)
                    })()?;
                    let timed = crate::gpuprof::own(list, crate::gpuprof::CARD_COPIES, false);
                    for c in &copies {
                        list.CopyBufferRegion(&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len);
                    }
                    timed.end(list);
                    (|| -> windows::core::Result<()> {
                        list.Close()?;
                        both[1] = Some(list.cast()?);
                        Ok(())
                    })()?;
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("copies between host copies on the card could not be sent ({e})"));
            }
            used.push((false, sync));
        }
        // The two lists go to the queue in one call, in their order: nothing is sent
        // between them, and each call into the queue is a round through the driver
        // whatever the number of its lists (MrEikka/jaxe@c3a9cd2d,
        // crates/jaxe-gpu/src/host.rs, `layer_execute` of `card_before`'s lists).
        let sent = match (&both[0], &both[1]) {
            (None, None) => &both[..0],
            (Some(_), None) => &both[..1],
            (None, Some(_)) => &both[1..],
            (Some(_), Some(_)) => &both[..],
        };
        if !sent.is_empty() {
            // SAFETY: closed lists of our own and our queue.
            crate::residency::gate(&self.queues[crate::queues::GRAPHICS]);
            unsafe { crate::calls::lists(&self.queues[crate::queues::GRAPHICS], sent) };
        }
        // The copies' buffers live until the flight lands.
        let held: Vec<Arc<crate::shadow::Shadow>> = copies.into_iter().flat_map(|c| [c.src, c.dst]).collect();
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).chain(held).collect(),
            lists: used,
            sent_as,
            inflight: false,
            inflight_landed: 0,
            results: 0,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results go into dwords no plan still in the air holds.
        let (results_from, results_to) = work.results.room();
        let mut at = results_from;
        let mut compares: Vec<PieceRun> = Vec::new();
        for (shadow, ranges) in &declared {
            // Runs never cross copies.
            let floor = compares.len();
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let placed = if twin {
                    plan_pieces(&mut compares, floor, plan.ranges.len(), span.skew, span.first, span.pieces, &mut at, u64::from(results_to))
                } else {
                    None
                };
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    span,
                    at: placed.unwrap_or(0),
                    compared: placed.is_some(),
                });
            }
        }
        plan.results = work.results.take(results_from, at);
        if !compares.is_empty() {
            let kept = work.check.iter().rposition(|(_, list)| is_compute(list) == compute);
            let Some(check) = kept.map(|at| work.check.swap_remove(at)).or_else(|| self.own_pair_for(compute)) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::gpuprof::own(list, crate::gpuprof::CARD_COMPARE, false);
                    // What the submission's shaders wrote, first.
                    scoped_uav_barriers(
                        list,
                        plan.ranges.iter().filter(|r| r.compared).map(|r| &r.shadow.buffer),
                    );
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs_gpu);
                    for run in &compares {
                        let r = &plan.ranges[run.owner];
                        let Some((_, Some(before), size)) = r.shadow.card_sides() else {
                            continue;
                        };
                        let store = flown;
                        let constants = [run.first, run.skew, size as u32, run.pieces, run.at * 4, if store { 2 } else { 1 }];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.gpu(r.shadow.span().0));
                        list.SetComputeRootUnorderedAccessView(2, before);
                        list.Dispatch(run.pieces, 1, 1);
                    }
                    // The fetch inside the flight (`inflight_fetch`): behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory.
                    if flown && let Some(inflight) = &work.inflight {
                        scoped_uav_barriers(list, [&work.differs.0]);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs_gpu);
                        list.SetComputeRootUnorderedAccessView(3, inflight.table_gpu);
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched_gpu);
                        let mut every = true;
                        for run in &compares {
                            let r = &plan.ranges[run.owner];
                            let Some((_, Some(_), size)) = r.shadow.card_sides() else {
                                every = false;
                                continue;
                            };
                            let groups = run.pieces.clamp(1, 65535);
                            let constants =
                                [run.first, run.skew, size as u32, run.pieces, run.at * 4, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.gpu(r.shadow.span().0));
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                    }
                    timed.end(list);
                    list.Close()?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        work.out += 1;
        Some(plan)
    }

    /// With [`Host::execute_late`]: whether the compare's result area is half taken by
    /// plans in the air ([`Results`]): the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.results.used()) * 2 > u64::from(work.results.cap))
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists and its dwords of the compare's
    /// results are free for the next plan.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: only this plan's dwords are free.
        work.results.give(plan.results);
        if work.out == 0 {
            work.results.live.clear();
            work.results.head = 0;
        }
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.own_pair()?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// Copies subresources of `texture` (in a state a copy reads, with no
    /// move) into a read-back buffer at their footprints (`parts`, offsets
    /// from the buffer's start; `total` its bytes), on the graphics queue
    /// behind everything sent to it so far, with a list, a fence and an
    /// event of the layer's own (one such read at a time), and waits for it:
    /// what `with` makes of the buffer's bytes while they are mapped (no copy of the whole
    /// buffer is made for it). The layer's fences and submission numbers are
    /// not touched; the card's clock hears of the list as of any of ours.
    /// For `crate::mips::level_image`, on the thread that asks.
    pub(crate) fn read_now<R>(
        &self,
        texture: &ID3D12Resource,
        parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
        with: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        struct Own {
            list: Prelude,
            fence: ID3D12Fence,
            event: HANDLE,
            sent: u64,
        }
        // SAFETY: D3D12 objects and an event handle, used under the lock.
        unsafe impl Send for Own {}
        static OWN: Mutex<Option<Own>> = Mutex::new(None);
        let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if own.is_none() {
            let list = self.own_pair()?;
            // SAFETY: plain objects of our own.
            *own = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Own { list, fence, event, sent: 0 })
            };
        }
        let o = own.as_mut()?;
        let buffer = self.read_back_buffer(total)?;
        o.sent += 1;
        let ((allocator, list), fence, event, sent) = (&o.list, &o.fence, o.event, o.sent);
        // SAFETY: the list's last run was waited for under this lock; a live
        // texture and buffer, footprints inside the buffer, subresources of
        // the texture; the fence and the event are ours.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                let timed = crate::gpuprof::own(list, crate::gpuprof::READ_BACK, false);
                for (sub, footprint) in parts {
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&buffer),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
                    };
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *sub },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                timed.end(list);
                list.Close()?;
                let graphics = &self.queues[crate::queues::GRAPHICS];
                crate::residency::gate(&graphics);
                crate::calls::lists(graphics, &[Some(list.cast::<ID3D12CommandList>()?)]);
                crate::calls::signal(graphics, fence, sent, "a mip level's read back could not be signalled")?;
                fence.SetEventOnCompletion(sent, event)?;
                wait_card(event, OWN_FENCE, sent);
                Ok(())
            })()
        };
        if let Err(e) = ran {
            tracing::warn!(error = %e, "mips: a level could not be read back from the card");
            return None;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: 0, End: total as usize };
        /// Unmaps with nothing written, also where `with` unwinds.
        struct Mapped<'a>(&'a ID3D12Resource);
        impl Drop for Mapped<'_> {
            fn drop(&mut self) {
                let written = D3D12_RANGE::default();
                // SAFETY: mapped by the maker of this guard.
                unsafe { self.0.Unmap(0, Some(&raw const written)) };
            }
        }
        // SAFETY: a read-back buffer of `total` bytes the card has written
        // and finished with; mapped for reading until the guard drops, after `with`.
        unsafe {
            buffer.Map(0, Some(&raw const read), Some(&mut data)).ok()?;
            let _mapped = Mapped(&buffer);
            Some(with(std::slice::from_raw_parts(data.cast::<u8>(), total as usize)))
        }
    }

    /// [`Host::execute_late`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// With [`inflight_fetch`] the pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        {
            let landed = self.relay_card_inflight(plans);
            inflight_tickets_landed(plans);
            if landed {
                return;
            }
        }
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = FastSet::default();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                }
            }
        }
        if pieces.is_empty() {
            // The next merge may be of a flight in the air now, with
            // bytes from when it ran: only sends up to these plans' are
            // older than it.
            if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                crate::shadow::relay_fetched(last);
            }
            return;
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                let timed = crate::gpuprof::own(&list, crate::gpuprof::CARD_FETCH, false);
                for (shadow, lo, hi, at) in &pieces {
                    list.CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64);
                }
                timed.end(&list);
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the graphics queue, where every send
                // goes: the sends of title bytes so far are ahead of this
                // fetch, every later one behind it. Behind the compute
                // queue's work sent so far too: the copies it reads may be
                // written there; and the compute queue's lists sent after it
                // go behind it ([`Host::behind_fetch`]), so it never reads
                // a piece a later flight is writing.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let graphics = &self.queues[crate::queues::GRAPHICS];
                self.order(
                    crate::queues::GRAPHICS,
                    self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
                );
                crate::residency::gate(&graphics);
                crate::calls::lists(graphics, &lists);
                crate::calls::signal(graphics, &fence, sent, "the relay's fetch could not be signalled")?;
                {
                    let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
                    let told = mark.as_ref().map_or(0, |m| m.told);
                    *mark = Some(FetchMark { fence: fence.clone(), value: sent, told });
                }
                let after = *order;
                drop(order);
                fence.SetEventOnCompletion(sent, event)?;
                wait_card(event, OWN_FENCE, sent);
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        // The pieces' guards opened together, copy by copy, before any is
        // put back.
        for chunk in pieces.chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
            chunk[0].0.opening(chunk.iter().map(|(_, lo, hi, _)| (*lo, *hi - *lo)));
        }
        let mut title = Vec::new();
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            shadow.card_merge_relay(*lo, gpu, after, &mut title);
        }
        // Sends up to `after` are of no use to any later merge; with the
        // fetch inside flights only those up to these plans' are
        // (`fallback_fetched_mark`).
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(fallback_fetched_mark(true, after, landed));
    }

    /// [`Host::relay_card_back`] with [`inflight_fetch`]: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, as without the switch.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_ref() else {
                return false;
            };
            let Some(inflight) = &work.inflight else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(work.differs.1 as *const u32, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: FastMap<(usize, u32), u32> = FastMap::default();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = FastSet::default();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
        }
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed (`inflight_tickets_landed`, after this).
        let mut title = Vec::new();
        for (shadow, lo, hi, at, after) in &pieces {
            // SAFETY: inside the mapping of the slots (checked above); the
            // copy into it ran in the plan's flight, which the card has run.
            let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
            shadow.card_merge_relay(*lo, gpu, *after, &mut title);
        }
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// [`Host::execute_late`], on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: &mut Vec<Late>, fetch: &mut Option<RelayFetch>) {
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                self.relay_card_back(&plans, fetch);
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    release(flight);
                }
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items.drain(..) {
            match item {
                Late::Run(flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes, _) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => settle_late_signal(fence, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::SeqCst);
        }
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                ..
            } = &mut *line;
            kept.extend(landed);
            in_hand.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            by_copy.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut copy_ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    for (shadow, r) in &flight.back {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.extend(r.iter().copied());
                        copy_ranges.extend(r.iter().map(|&(a, b)| (owner, a, b)));
                    }
                    ranges.extend(flight.backs.iter().copied());
                    copy_ranges.extend(flight.backs.iter().map(|&(a, b)| (0, a, b)));
                    for (owner, a, b) in closed_in_line(&flight.closed) {
                        ranges.push((a, b));
                        copy_ranges.push((owner, a, b));
                    }
                }
            }
            join_ranges(written, ranges);
            join_copy_ranges(by_copy, copy_ranges);
            in_air_changed(written, by_copy);
            *settling = false;
            // What queues hold is looked at by the helper thread (it takes
            // locks a waiter may hold); the landed lists are reset by the
            // lander ([`lander`]), which this landing's notice wakes: not
            // here, where every settle waits for the landing to end.
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        // Only now, with no lock held and the waiters woken: the drops need
        // neither the line's lock nor the submission lock, and no waiter
        // counts on these objects being gone when it wakes (a settle is for
        // title memory, a fence, a value or the count of lists in the air,
        // all set above; the card's budget figures are read, not waited on).
        if last > 0 {
            bury(last);
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` holds the last values signalled on the queues' fences
    /// (the fetch goes to the graphics queue). `seen` holds the pieces
    /// fetched already since the card was last waited for (several
    /// submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut [u64; 2],
        seen: &mut FastSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(work.differs.1 as *const u32, (work.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        for (i, r) in plan.ranges.iter().enumerate() {
            for p in 0..r.span.pieces {
                if r.compared && differs[(r.at + p) as usize] == 0 {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
        }
        if !pieces.is_empty() {
            if work.fetched.as_ref().is_none_or(|f| f.2 < total) {
                let size = total.next_multiple_of(16 << 20);
                work.fetched =
                    self.shared_buffer(size).map(|(buffer, data)| (buffer, data as usize, size));
            }
            let Some((fetched, data, _)) = &work.fetched else {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
            };
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let timed = crate::gpuprof::own(list, crate::gpuprof::CARD_FETCH, false);
                    for &(i, lo, hi, at) in &pieces {
                        list.CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64);
                    }
                    timed.end(list);
                    list.Close()?;
                    crate::residency::gate(&self.queues[crate::queues::GRAPHICS]);
                    crate::calls::lists(&self.queues[crate::queues::GRAPHICS], &[Some(list.cast()?)]);
                    let value = self.signal(submitted, crate::queues::GRAPHICS)?;
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event)?;
                    wait_card(self.event, crate::queues::GRAPHICS, value);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            // The pieces' guards opened together, copy by copy, before
            // any is put back.
            for chunk in pieces.chunk_by(|a, b| a.0 == b.0) {
                plan.ranges[chunk[0].0].shadow.opening(chunk.iter().map(|&(_, lo, hi, _)| (lo, hi - lo)));
            }
            let mut title = Vec::new();
            for &(i, lo, hi, at) in &pieces {
                // SAFETY: the mapping of the fetched bytes, `total` of
                // them; the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
            }
        }
    }

    /// Runs closed lists and waits for them, and with [`Host::execute_late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false, false, crate::queues::GRAPHICS, [0; 2]);
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before; true if a wait was put on the queue.
    /// Taken under the lock of [`Host::waited`], so that whatever any thread
    /// sends to the queue after it returns is behind the wait. (Frame
    /// generation's dispatch, `crate::dlssfg::dispatched`, calls it from a
    /// list's deferred work, inside the submission that sends the list.)
    pub(crate) fn order(&self, queue: usize, value: u64) -> bool {
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        if value <= waited[queue] || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        const FAILED: &str = "a host queue could not be told to wait for the other";
        let other = &self.fences[crate::queues::other(queue)];
        if let Err(e) = unsafe { crate::calls::wait(&self.queues[queue], other, value, FAILED) } {
            fail(format_args!("{FAILED} ({e})"));
        }
        waited[queue] = value;
        true
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // SAFETY: our queue and its fence.
        unsafe {
            crate::calls::signal(&self.queues[queue], &self.fences[queue], value, "a host queue's fence could not be signalled")
        }?;
        // (Where the call is lined up, `crate::calls`, the value stands
        // here before the queue has it: its readers ask whether work is
        // signalled that the fence has not reached, which holds from now.)
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value.
    fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            // SAFETY: closed lists and our queue.
            crate::residency::gate(&self.queues[queue]);
            unsafe { crate::calls::lists(&self.queues[queue], lists) };
        }
        self.signal(submitted, queue)
    }

    /// [`Host::send_lists`] in groups: `lists` up to each of `ends` (places
    /// in `lists`, rising, each below its length) go to the queue with the
    /// fence signalled behind them, then the rest as `send_lists` sends
    /// them. The fence values behind the groups that `ends` closes, in
    /// order, and the value behind the last. A group's signal is reached
    /// once the card has run everything sent to the queue up to it: the
    /// mark from which a bottom-of-pipe write at the end of its last list
    /// counts ([`late_met`]).
    fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for &end in ends {
            // SAFETY: closed lists and our queue.
            crate::residency::gate(&self.queues[queue]);
            unsafe { crate::calls::lists(&self.queues[queue], &lists[start..end]) };
            marks.push(self.signal(submitted, queue)?);
            start = end;
        }
        let last = self.send_lists(submitted, queue, &lists[start..])?;
        Ok((marks, last))
    }

    /// Whether host queue `of` still has work signalled above `floor` that
    /// the card has not completed, checked without taking the `waited` or line locks.
    fn has_flights(&self, of: usize, floor: u64) -> bool {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return false;
        }
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        latest > floor.max(done)
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return None;
        }
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let mut flights = line.line.iter().filter_map(|item| match item {
            Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch_ref())),
            _ => None,
        });
        // A queue has a handful of flights in the air: up to 8 on the stack.
        let mut inline = [(0u64, None); 8];
        let mut n = 0;
        for flight in flights.by_ref().take(inline.len()) {
            inline[n] = flight;
            n += 1;
        }
        if n == 0 {
            return None;
        }
        let Some(next) = flights.next() else {
            return Some(f(&inline[..n], waited));
        };
        let mut all = inline.to_vec();
        all.push(next);
        all.extend(flights);
        Some(f(&all, waited))
    }

    /// The fence value of the newest of [`Host::flights`]' flights of host
    /// queue `of` above `floor` that is also above the value the other
    /// queue was told to wait for so far. `None` if there is none.
    fn newest_flight(&self, of: usize, floor: u64) -> Option<u64> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        line().line.iter().rev().find_map(|item| match item {
            Late::Run(flight) if flight.queue == of && flight.fence > floor && flight.fence > waited => Some(flight.fence),
            _ => None,
        })
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures filled again, tile mappings, copies on the card): behind
    /// every compute flight in the air, as what the title's shaders read
    /// through views picked from a heap is not tracked. (Textures filled for
    /// the first time and the title's texture objects need less:
    /// [`Host::mips_send`], [`Host::object_uploads_order`].) The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    fn graphics_send(&self) {
        self.sends_made.store(true, Ordering::Relaxed);
        if let Some(latest) = self.newest_flight(crate::queues::COMPUTE, 0) {
            self.order(crate::queues::GRAPHICS, latest);
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    fn sends_signal(&self, submitted: &mut [u64; 2], late: bool) {
        if !self.sends_made.swap(false, Ordering::Relaxed) || !late {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => self.sends_at.store(value, Ordering::Release),
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    /// Tile mappings of reserved buffers (`crate::sparse`) go to the
    /// graphics queue ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every copy-queue write sent so far and every compute
    /// flight ([`Host::behind_copies`], [`Host::graphics_send`]): a list
    /// that holds nothing of the tiles may still read or write them there.
    /// New mappings need no wait: nothing sent before them reaches their
    /// tiles. Either way the send is marked, so that every compute submission
    /// from here on goes behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        Self::send_tile_mappings(
            unmaps,
            || self.behind_copies(crate::queues::GRAPHICS),
            || self.graphics_send(),
            || self.sends_made.store(true, Ordering::Relaxed),
            || send(&self.queues[crate::queues::GRAPHICS]),
        );
    }

    /// Tile mappings of the reserved buffers the copy queue writes
    /// (`crate::sparse`) go to that queue: ahead of the copies sent to it
    /// after them, and, marked as copies are, ahead of every list sent from
    /// here on ([`Host::behind_copies`]).
    pub(crate) fn copy_tiles_send(&self, send: impl FnOnce(&ID3D12CommandQueue)) {
        send(&self.copy_queue);
        COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    }

    fn send_tile_mappings(
        unmaps: bool,
        wait_for_copies: impl FnOnce(),
        order_graphics_send: impl FnOnce(),
        mark_graphics_send: impl FnOnce(),
        send: impl FnOnce(),
    ) {
        if unmaps {
            wait_for_copies();
            order_graphics_send();
        } else {
            mark_graphics_send();
        }
        send();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights(COMPUTE, floor, |flights, waited| across(g, flights, waited, floor))
        else {
            return;
        };
        self.order(GRAPHICS, shared);
        if let Some((latest, _)) = untold {
            self.order(GRAPHICS, latest);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list),
    ///   or behind the last graphics flight ahead of the signal that met
    ///   its fence wait before them ([`late_fence_met`]);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// `floor` is the graphics queue's fence value the title's waits put
    /// them behind ([`Host::title_ordered`]).
    fn compute_lists(&self, c: &Touch, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = title;
        if setup {
            need = need.max(self.signalled[GRAPHICS].load(Ordering::Acquire));
        }
        need = need.max(self.sends_at.load(Ordering::Acquire));
        if let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| across(c, flights, waited, floor)) {
            need = need.max(shared);
            if let Some((latest, _)) = untold {
                need = need.max(latest);
            }
        }
        self.order(COMPUTE, need);
    }

    /// Fast path for [`Host::compute_lists`] when [`Host::has_flights`] saw
    /// no graphics flights above `floor`, avoiding building a [`Touch`].
    fn compute_lists_no_flights(&self, title: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = title;
        if setup {
            need = need.max(self.signalled[GRAPHICS].load(Ordering::Acquire));
        }
        need = need.max(self.sends_at.load(Ordering::Acquire));
        self.order(COMPUTE, need);
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue ([`RELAY_FETCH`]), if
    /// the card has not run it: a wait on the relay's own fence. Called
    /// with [`QUEUE_ORDER`] held up to the lists' `ExecuteCommandLists`, so
    /// that a fetch is either behind them (it waits for every compute flight
    /// sent before it) or ahead of them. (Not in the card's clock's waits:
    /// the compute queue counts as running while it stands there.)
    fn behind_fetch(&self) {
        let mark = {
            let mut mark = RELAY_FETCH.lock().unwrap_or_else(|e| e.into_inner());
            match mark.as_mut() {
                Some(m) if m.told < m.value => {
                    m.told = m.value;
                    Some((m.fence.clone(), m.value))
                }
                _ => None,
            }
        };
        let Some((fence, value)) = mark else { return };
        // SAFETY: a plain query.
        if unsafe { fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        const FAILED: &str = "the compute queue could not be told to wait for the relay's fetch";
        if let Err(e) = unsafe { crate::calls::wait(&self.queues[crate::queues::COMPUTE], &fence, value, FAILED) } {
            fail(format_args!("{FAILED} ({e})"));
        }
    }

    /// A queue's submission, sent to the card without a wait for it: the
    /// host lists `lists`, taken from the title's, go to the card in `order`
    /// on host queue `queue` (`crate::queues`), behind the flights whose
    /// fence values `after` names per host queue (the title's value waits
    /// before them met by those flights' bottom-of-pipe writes, its fence
    /// waits by signals behind those flights), and are not waited for. They
    /// join the line of flights and are settled, with the others in the air,
    /// at the next point where what they do can be observed (listed below);
    /// their host lists are reset and kept for reuse then, as a queue does
    /// for the lists it ran.
    ///
    /// Every submission was prepared, sent, waited for and copied back before
    /// the next one was looked at, so the card stood idle while we prepared
    /// and we stood idle while it ran: preparing, waiting and copying back
    /// came one after the other, on the one thread that submits.
    ///
    /// So a queue's submission is sent and joins a line of "flights"
    /// ([`Flight`]); the thread goes on to the next one while the card runs.
    /// A thread of its own ([`relay_worker`]) lands flights as soon as the
    /// card has run them, in the order they were sent and without the
    /// submission lock: it fetches and merges what their shaders wrote to
    /// copies in the card's memory, compares and merges the other copies,
    /// frees the flights' ranges, and then does their read-backs, their
    /// bottom-of-pipe writes and the fence signals behind them, in the line's
    /// order. The submitting thread meanwhile prepares and sends the next
    /// submissions. Where the title, or our own preparing, can observe what
    /// the flights do, [`Host::settle`] waits until that thread has landed
    /// what is in the air. Those points, exactly:
    ///
    /// 1. a synchronous submission of ours ([`Host::execute`]): a read-back or
    ///    map of a texture, a clear or upload run at once;
    /// 2. the next submission reads title memory that a flight's shaders may
    ///    write: a title buffer copy, a fill of upload memory, a texture's
    ///    memory, any step that runs code of ours on title memory
    ///    ([`late_blocked`]); a read that runs no code of ours waits only
    ///    until the flights that declared that memory have landed, not for
    ///    everything in the air (without this the first room's walls were
    ///    often not drawn);
    /// 3. the next submission refreshes a range of a host copy that a flight's
    ///    shaders may write, the title wrote a page of it since it was last
    ///    copied, and the bytes the title changed cannot be put in beside the
    ///    flights' writes ([`stale_under_flights`], below);
    /// 4. a queue stands at a wait for a memory value that no flight's
    ///    bottom-of-pipe write is known to satisfy, at an address a flight may
    ///    write ([`late_met`]);
    /// 5. the title blocks on a fence without an event;
    /// 6. the flights hold [`LATE_MOST`] host lists: it waits until there are
    ///    fewer, not until there are none.
    ///
    /// What the title is told (bottom-of-pipe writes, fence values) is told
    /// when the card has really run the work, later than before and never
    /// earlier; a fence signalled on a queue while flights are in the air is
    /// set behind them. A wait for a memory value that a flight's
    /// bottom-of-pipe write satisfies counts as met: the waiting part goes to
    /// the card behind the fence signal right after the list that ends at the
    /// write (the flight's own signal for a write no wait had named when it
    /// was recorded), which is the order the wait asks for. So does a
    /// queue's wait for a fence whose signal stands in the line: what the
    /// queue holds behind it goes to the card behind the flights ahead of
    /// the signal ([`late_fence_met`]).
    ///
    /// With every settle done on the thread that holds the submission lock
    /// (wait for everything in the air, copy back with the card standing, only
    /// then go on preparing) the frame stayed a relay: the card worked about
    /// half of it and one thread prepared, waited and copied back for the
    /// rest. What makes landing on another thread safe is in
    /// `crate::shadow`'s notes on the relay (ranges counted per flight; a merge that never
    /// stores into memory the card may be writing; sends to card copies
    /// numbered) and here: flights land in the order of [`LINE`] by one
    /// thread, so a later flight's results never reach title memory before an
    /// earlier flight's; the compare on the card stores the hash it made, so
    /// each flight's compare flags exactly what changed since the compare
    /// before it, however late the pieces are fetched; the fetch goes to the
    /// queue under [`QUEUE_ORDER`], which says which sends of title bytes the
    /// card had received when it ran.
    ///
    /// Where the title wrote a page that lies in a range a flight's shaders
    /// may write, the bytes the title changed are found (the page as it is now
    /// against what the copy held when the flight was prepared) and put into
    /// the copy, and only those: what the flight's shaders write beside them
    /// stays (`Shadow::merge_under_writes`). The flights are settled for it
    /// only where that cannot be done: memory that is not write-watched, or a
    /// copy in the card's memory with more changed runs than a submission
    /// should send up one by one. Settling there instead settled the flights
    /// several times a frame, each time with the card's work still to wait
    /// for, and kept most of the waiting. What
    /// differs from settling first: a byte both the title and a flight's
    /// shader wrote is the title's if the shader wrote it first, the shader's
    /// if it wrote it afterwards; settled first it was always the shader's.
    /// The title writing a byte a shader of its own is writing is a race on
    /// the console too.
    ///
    /// The present is no point where flights are settled either. The copy to
    /// the back buffer is sent as a flight of its own (`Host::execute_own`, a
    /// list of its own for each present in the air) and the swap chain is told
    /// to present behind it; the queue's call returns, and the card finishes
    /// the frame while the title records the next one. Once every second
    /// and a half a submission settles the flights all the same, for the
    /// sweep that lets idle host objects go (it needs nothing in the air).
    ///
    /// What it assumes beyond today: memory the title rewrites between two of
    /// its submissions, without waiting for the first, may be seen by the
    /// first's shaders (as on the console, where the card reads title memory
    /// when it runs, not when the list is submitted).
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true, false, queue, after)
        };
        let Some((submitted, sent)) = sent else {
            // (Not reached: a submission sent ahead always comes back.)
            crate::list::recycle(lists, &order);
            return;
        };
        let most = {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += order.len();
            items.push(Late::Run(Flight {
                number: sent.number,
                queue: sent.queue,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
            }));
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
            *flying >= LATE_MOST
        };
        // The flight and its writes are on the line (in `by_copy` for every
        // range its shaders hold open): under the cap the next submission
        // may begin at once. At the cap this one keeps the lock through its
        // wait, so only one submission is ever past LATE_MOST, as before.
        if !most {
            drop(submitted);
        }
        RELAY_MOVED.notify_one();
        if most {
            // Until there are fewer, not until there are none.
            relay_wait(|line| line.lists < LATE_MOST);
        } else {
            LINE_MOVED.notify_one();
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`Host::execute_late`]): not waited for, settled with the
    /// others. `textures` are the title textures the copy or plane draws
    /// read (and bracket if needed), so any active compute flight touching
    /// them finishes before the present copy runs. The caller keeps the
    /// list and does not reset it before the submission whose number comes
    /// back has finished ([`FINISHED`]).
    fn execute_own(&self, list: &HostList, textures: impl IntoIterator<Item = usize>) -> u64 {
        self.sweep(true);
        self.fly_own(list, textures).0
    }

    /// [`Host::execute_own`] without the sweep before it, for a list of
    /// frame generation's (`crate::dlssfg`), whose pacer sends between the
    /// title's submissions: the submission's number, and the graphics
    /// fence's value behind the list.
    pub(crate) fn fly_own(&self, list: &HostList, textures: impl IntoIterator<Item = usize>) -> (u64, u64) {
        late_threads();
        let active = enter_submit_guard();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let number = active.advance_started();
        // It takes no uploads: past that point at once (`crate::shadow::cut`).
        crate::shadow::cut(number);
        self.object_send(number);
        let from = submitted[crate::queues::GRAPHICS];
        let mut touch = Touch { from, ..Touch::default() };
        if self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire) > 0 {
            for key in textures {
                touch.textures.insert(key, TexUse { write: false, bracket: true });
            }
            self.graphics_lists(&touch, 0);
        }
        let fence = {
            self.send_lists(&mut submitted, crate::queues::GRAPHICS, &[Some(ID3D12CommandList::clone(&list.list()))])
        };
        let fence = match fence {
            Ok(fence) => fence,
            Err(e) => fail(format_args!("the present's copy could not be sent and followed by a signal ({e})")),
        };
        {
            let mut line = line();
            line.lists += 1;
            line.line.push(Late::Run(Flight {
                number,
                queue: crate::queues::GRAPHICS,
                fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: None,
                back: Vec::new(),
                closed: Vec::new(),
                backs: Vec::new(),
                touch: Some(FlightTouch::Ready(Box::new(touch))),
            }));
        }
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        (number, fence)
    }

    /// The graphics queue's fence, signalled behind what goes to it, and
    /// the value the card has reached.
    pub(crate) fn graphics_fence(&self) -> &ID3D12Fence {
        &self.fences[crate::queues::GRAPHICS]
    }

    pub(crate) fn graphics_done(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.graphics_fence().GetCompletedValue() }
    }

    /// For frame generation's evaluation (`crate::dlssfg`) where it reads
    /// textures a list on the compute queue wrote: the graphics queue runs
    /// nothing sent to it from here on before the compute queue has run
    /// all that was sent to it so far. Not from inside a submission.
    pub(crate) fn behind_compute(&self) {
        let submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE]);
    }

    /// Presents `swap_chain` for frame generation (`crate::dlssfg`), whose
    /// pacer presents from its own thread while the title's threads send
    /// lists: in turn with the submissions, since a present works on the
    /// graphics queue too. Not from inside a submission.
    pub(crate) fn present_in_turn(&self, swap_chain: &IDXGISwapChain3) {
        let _submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // (Behind every call lined up for the queue, `crate::calls`.)
        crate::calls::drain();
        let frame = crate::reflex::present_start();
        let start = crate::cpuprof::now();
        // SAFETY: the caller's swap chain, whose current buffer a list on
        // the queue has written.
        let _ = unsafe { swap_chain.Present(0, DXGI_PRESENT_ALLOW_TEARING) };
        crate::cpuprof::presented(start);
        crate::reflex::present_end(frame);
    }

    /// Runs [`sweep`] outside `self.submitted.lock()` before a submission starts:
    /// immediately when no flights are in the air, or after [`SWEEP_SETTLE_MS`]
    /// while flights stay in the air.
    pub(crate) fn sweep(&self, late: bool) {
        tick();
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        // When flights stay in the air beyond `SWEEP_SETTLE_MS`, run sweep
        // without draining the GPU pipeline: stage::sweep and shadow::let_go_idle
        // guard in-flight resources via IDLE_FRAMES, refcounts, and deferred
        // retirement (`retire_release`).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static SWEEPING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let now = now_ms();
        if should_sweep_before_submit(behind, now, SWEPT.load(Ordering::Relaxed))
            && let Some(_guard) = try_enter_sweep(&SWEEPING)
        {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air ([`Host::execute_late`]) and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// Nothing happens if nothing flies.
    fn settle(&self) {
        relay_wait(|line| line.line.is_empty() && !line.settling);
    }

    /// [`Host::execute`], or with `late` the first half of
    /// [`Host::execute_late`]: the lists are prepared and sent to host
    /// queue `queue` (the graphics queue without `late`), behind the flights
    /// `after` names, and what is to be done once they have run comes back
    /// with the submission lock still held.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        late: bool,
        own: bool,
        queue: usize,
        after: [u64; 2],
    ) -> Option<(std::sync::MutexGuard<'a, [u64; 2]>, Sent)> {
        let queue = if late { queue } else { crate::queues::GRAPHICS };
        // A list recorded while its frame's heap pass ran on another
        // thread: the pass's end first, with no lock held.
        // What was captured of the lists is issued and they are closed
        // (`crate::record`), before the submission lock is taken: no other
        // submission waits behind a list still being issued.
        for list in runs {
            list.settle_recording();
        }
        crate::heappass::wait(runs);
        self.sweep(late);
        let active = enter_submit_guard();
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // A submission sent ahead to the graphics queue lines its calls to
        // the queues up for their thread (`crate::calls`); any other has
        // the line drained and makes them in place, as its waits need.
        let _calls = crate::calls::Section::enter(late && !own && queue == crate::queues::GRAPHICS);
        let _held = crate::calls::Holding::enter(queue == crate::queues::GRAPHICS);
        // Lists that left the heap pass to a list not submitted yet take
        // its refreshes, before anything below reads what they refresh.
        crate::heappass::ahead(runs);
        // Flights in the air ([`Host::execute_late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        if late {
            plan_card_order(runs);
        } else {
            PLANNED.with(|p| p.borrow_mut().clear());
        }
        if !late {
            self.settle();
        } else if let Some(why) = late_blocked(runs) {
            if why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(|line| blocked_by(&line.written, &line.by_copy, runs).is_none());
            } else {
                self.settle();
            }
        }
        let behind = late && flying();
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        // The title's freed view slots whose lists have finished go back to its pool.
        crate::slotfree::send();
        let this_submission = active.advance_started();
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE]);
        }
        let floor = self.title_ordered(queue, after);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE]);
        }
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        self.object_send(this_submission);
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        // The submission's lists; where groups of them end
        // ([`Host::send_groups`]), and per run the group its list is in.
        let (mut lists, mut ends, mut groups_of) = SUBMIT_VECS.take();
        lists.reserve(2 * runs.len());
        groups_of.reserve(runs.len());
        // Reuse the submitting thread's `Batch` capacity across submissions.
        thread_local! {
            static BATCH_POOL: std::cell::RefCell<Batch> = std::cell::RefCell::new(Batch::default());
        }
        let mut batch = BATCH_POOL.with(|b| std::mem::take(&mut *b.borrow_mut()));
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            thread_local! {
                static ASK_SCRATCH: std::cell::RefCell<(FastMap<usize, (usize, usize)>, Vec<(usize, usize)>)> =
                    std::cell::RefCell::new((FastMap::default(), Vec::new()));
            }
            ASK_SCRATCH.with(|cell| {
                let (spans, ranges) = &mut *cell.borrow_mut();
                spans.reuse();
                ranges.reuse();
                for list in runs {
                    let deferred = list.deferred();
                    if deferred.ask_spans_ready {
                        for &(ptr, addr, end) in &deferred.ask_spans {
                            let span = spans.entry(ptr).or_insert((addr, end));
                            *span = (span.0.min(addr), span.1.max(end));
                        }
                    } else {
                        for step in &deferred.copies {
                            if let Step::Refresh(shadow, address, len) = step
                                && !shadow.unwatched()
                            {
                                let span = spans
                                    .entry(std::sync::Arc::as_ptr(shadow) as usize)
                                    .or_insert((*address, *address + *len));
                                *span = (span.0.min(*address), span.1.max(*address + *len));
                            }
                        }
                    }
                }
                // The sources of steps done on the card ([`copy_late`],
                // [`refresh_late`]): whether the title wrote them under the
                // flights' writes is told by this asking.
                let mut add_span = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a: usize, b: usize| {
                    if shadow.unwatched() {
                        return;
                    }
                    let span = spans.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert((a, b));
                    *span = (span.0.min(a), span.1.max(b));
                };
                PLANNED.with(|p| {
                    for planned in p.borrow().values() {
                        match planned {
                            Planned::Copy(source, _, src, len, _) => add_span(source, *src, *src + *len),
                            Planned::Refresh(pieces) => {
                                for (w, a, b) in pieces {
                                    add_span(w, *a, *b);
                                }
                            }
                            Planned::Fill(shadow, _, _, _, _, from, to) => add_span(shadow, *from, *to),
                            Planned::Wait(..) => {}
                        }
                    }
                });
                ranges.extend(spans.values().copied());
                crate::watch::ask_once(ranges);
                // Steps planned for the card whose source the title wrote under
                // the flights' writes: off the plan, and if that blocks the
                // submission now, the wait it would have had before its steps
                // (only for the flights that write what it reads), and the
                // asking again (the landing wrote title memory).
                if late && recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                    relay_wait(|line| blocked_by(&line.written, &line.by_copy, runs).is_none());
                    crate::watch::ask_once(ranges);
                }
                // Behind flights: the title wrote memory that a flight's shaders
                // may write too, and this submission refreshes it. Wait only
                // until the flights writing those overlapping spans have landed,
                // then ask again: the copy-back wrote title memory, which other
                // copies of it must see.
                let stale = if behind { stale_under_flights(runs) } else { Vec::new() };
                if !stale.is_empty() {
                    relay_wait(|line| {
                        !line
                            .by_copy
                            .iter()
                            .any(|&(owner, a, b)| stale.iter().any(|&(copy, from, to)| owner == copy && a < to && b > from))
                    });
                    crate::watch::ask_once(ranges);
                }
            });
        }
        let mut noted = PreludeNotes::default();
        let mut pending_preludes: Vec<(
            usize,
            usize,
            Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
        )> = Vec::new();
        // The plan's CPU waits by list, taken once: the plan only is read
        // from here on (`HostList::run_deferred` looks its steps up).
        let mut waits: Vec<(usize, usize, usize)> = PLANNED.with(|p| {
            p.borrow().values().filter_map(|v| match v {
                &Planned::Wait(l, a, b) => Some((l, a, b)),
                _ => None,
            }).collect()
        });
        waits.sort_unstable_by_key(|w| w.0);
        let mut waits = waits.as_slice();
        for (i, list) in runs.iter().enumerate() {
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            let (mine, rest) = waits.split_at(waits.partition_point(|w| w.0 <= i));
            waits = rest;
            if !mine.is_empty() {
                let met = |line: &Line| mine.iter().any(|&(_, a, b)| touches(&line.written, a, b));
                if met(&line()) {
                    relay_wait(|line| !met(line));
                }
            }
            let had_deferred = list.run_deferred(&mut batch);
            let repeat = list.repeat();
            if repeat.again
                && repeat.syncs
                && let Some(sync) = self.sync_list(this_submission, list.compute)
            {
                lists.push(Some(sync));
            }
            let fills = list.take_prelude_fills(&mut noted);
            if !fills.is_empty() {
                let slot = lists.len();
                lists.push(None);
                pending_preludes.push((slot, i, fills));
            }
            // A list given back with nothing recorded since (that of a
            // title list submitted again with no reset) is not run: its
            // allocator may have been reset since.
            if !list.released()
                && (own || !list.is_title() || had_deferred || !list.skippable_after_steps())
            {
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                list.layouts_submitted();
                // Base interface via Deref (one AddRef), avoiding COM QueryInterface.
                lists.push(Some(ID3D12CommandList::clone(&list.list())));
            }
            // A list that ends at a bottom-of-pipe value write a queue may
            // wait for ends a group: the fence is signalled behind it, and
            // the write counts from there, not from the end of the flight.
            groups_of.push(ends.len());
            if late && list.ends_at_write() {
                ends.push(lists.len());
            }
        }
        // Record queued card-fill preludes in parallel across worker threads
        // when more than one run needs a prelude, keeping exact list slot order.
        if pending_preludes.len() == 1 {
            let (slot, run_idx, fills) = pending_preludes.pop().unwrap();
            lists[slot] = runs[run_idx].record_prelude(fills);
        } else if pending_preludes.len() >= 2 {
            let n = pending_preludes.len();
            let slots: Vec<usize> = pending_preludes.iter().map(|&(slot, _, _)| slot).collect();
            let out: std::sync::Arc<Vec<std::sync::Mutex<Option<ID3D12CommandList>>>> =
                std::sync::Arc::new((0..n).map(|_| std::sync::Mutex::new(None)).collect());
            let jobs: Vec<Box<dyn FnOnce() + Send>> = pending_preludes
                .into_iter()
                .enumerate()
                .map(|(k, (_, run_idx, fills))| {
                    let list_addr = std::ptr::from_ref(runs[run_idx]) as usize;
                    let out = out.clone();
                    Box::new(move || {
                        // SAFETY: `runs[run_idx]` lives until `wide_run` joins below and each
                        // `HostList`'s `prelude` list/allocator is exclusive to that `HostList`.
                        let host_list = unsafe { &*(list_addr as *const HostList) };
                        let cmd = host_list.record_prelude(fills);
                        *out[k].lock().unwrap_or_else(|e| e.into_inner()) = cmd;
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(crate::shadow::Work::UNPRICED, jobs);
            for (k, slot) in slots.into_iter().enumerate() {
                lists[slot] = out[k].lock().unwrap_or_else(|e| e.into_inner()).take();
            }
        }
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if !own {
            if let Some(behind) = crate::copyback::behind(self, runs, this_submission, &mut noted.moves) {
                lists.push(Some(behind));
            }
        }
        batch.flush();
        batch.refreshes.reuse();
        batch.index.reuse();
        BATCH_POOL.with(|b| *b.borrow_mut() = batch);
        crate::watch::ask_once_end();
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        crate::shadow::take_snapshots();
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late;
        if flown && self.card_results_low() {
            // Wait only until the compare results area frees up (the relay
            // calls `card_done` before taking `line()` and notifying `LINE_LANDED`).
            relay_wait(|line| !self.card_results_low() || (line.line.is_empty() && !line.settling));
        }
        // An object a list used under an open write lock: the title wrote
        // the bytes the list reads before it recorded the use, and the
        // close that would send them up has not come or comes later. Its
        // bytes as they are now go up ahead of this submission, as the
        // console's GPU reads them when the list runs.
        // Each object goes up once a submission however many of its lists used it: every
        // upload lands ahead of all of them and reads the same title memory.
        let mut sent_objects: Option<FastSet<usize>> = None;
        for l in runs.iter() {
            let used = l.take_open_uses();
            if !used.is_empty() {
                let seen = sent_objects.get_or_insert_with(FastSet::default);
                for object in used.iter().filter(|o| o.in_class()) {
                    if !seen.insert(std::sync::Arc::as_ptr(object) as usize) {
                        continue;
                    }
                    crate::shadow::object_written(object);
                }
            }
        }
        // The copy queue's uploads go first (larpcity #2253), ahead of the
        // texture uploads, which read and write none of their buffers and
        // queue none (a drain makes no buffer view and no buffer's copy,
        // `HostHeap::make_from`): the copy queue runs them while the
        // textures' lists are recorded, and the lists of this submission
        // wait the less behind it ([`Host::behind_copies`]).
        let readbacks = self.small_and_heap_send(this_submission);
        // Past its take of the uploads: a buffer object's write in place from
        // here on is first seen by the next submission (`crate::shadow::cut`).
        crate::shadow::cut(this_submission);
        // Signal the copy fence immediately after all copy uploads for this
        // submission are sent so the copy queue completes and signals
        // concurrently with texture/sparse/card_before/Touch::of prep work.
        self.signal_copies();
        self.texture_send(this_submission, readbacks);
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, ahead of
        // them.
        crate::sparse::send(self);
        let back = declared_writes(runs);
        let card = self.card_before(&back, flown, queue == crate::queues::COMPUTE);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        self.sends_signal(&mut submitted, late);
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let touch = if late {
            let from = submitted[queue];
            if own {
                let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                if queue == crate::queues::GRAPHICS {
                    self.graphics_lists(&t, floor);
                } else {
                    self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup);
                }
                Some(FlightTouch::Ready(t))
            } else if queue == crate::queues::GRAPHICS {
                if self.has_flights(crate::queues::COMPUTE, floor) {
                    let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                    self.graphics_lists(&t, floor);
                    Some(FlightTouch::Ready(t))
                } else {
                    Some(FlightTouch::Pending {
                        noted,
                        from,
                        built: std::sync::OnceLock::new(),
                    })
                }
            } else if self.has_flights(crate::queues::GRAPHICS, floor) {
                let t = Box::new(Touch::of(runs, card.as_ref(), &noted, from));
                self.compute_lists(&t, after[crate::queues::GRAPHICS], floor, setup);
                Some(FlightTouch::Ready(t))
            } else {
                self.compute_lists_no_flights(after[crate::queues::GRAPHICS], setup);
                Some(FlightTouch::Pending {
                    noted,
                    from,
                    built: std::sync::OnceLock::new(),
                })
            }
        } else {
            None
        };
        if late {
            let signalled = {
                // The compute queue's lists and the relay's fetch go to the
                // queues one at a time ([`Host::behind_fetch`]).
                let _order = (queue == crate::queues::COMPUTE).then(|| {
                    let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                    self.behind_fetch();
                    order
                });
                // A group that would end with the submission's last list
                // is the submission itself.
                ends.retain(|&end| end < lists.len());
                // Behind every copy the copy queue was sent so far, whichever
                // thread queued it: the lists may read what any of them
                // copies.
                self.behind_copies(queue);
                self.send_groups(&mut submitted, queue, &lists, &ends)
            };
            let (marks, fence) = match signalled {
                Ok(sent) => sent,
                Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
            };
            let mut closed: Vec<Closed> = Vec::new();
            let mut backs: Vec<(usize, usize)> = Vec::new();
            let mut writes: Vec<(usize, crate::queue::Written, usize, u64)> = Vec::new();
            for (&list, &group) in runs.iter().zip(&groups_of) {
                list.card_closed.each(|(copy, address, len, from)| {
                    let range = (*address, *address + *len);
                    match closed
                        .iter_mut()
                        .find(|(c, _, f)| std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from))
                    {
                        Some((_, ranges, _)) => {
                            if !ranges.contains(&range) {
                                ranges.push(range);
                            }
                        }
                        None => closed.push((copy.clone(), vec![range], from.clone())),
                    }
                });
                // Each write counts from the signal behind its list's group.
                let mark = marks.get(group).copied().unwrap_or(fence);
                let deferred = list.deferred();
                for &(_, at, [row, rows, pitch]) in &deferred.backs {
                    if row > 0 && rows > 0 {
                        let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                        backs.push((at, at.saturating_add(span)));
                    }
                }
                for &(at, what, bytes) in &deferred.writes {
                    writes.push((at, what, bytes, mark));
                }
            }
            keep_submit_vecs((lists, ends, groups_of));
            let sent = Sent {
                number: this_submission,
                queue,
                fence,
                card,
                back,
                closed,
                backs,
                writes,
                touch,
            };
            return Some((submitted, sent));
        }
        let groups = [&lists[..]];
        // Behind every copy the copy queue was sent so far, as above.
        self.behind_copies(crate::queues::GRAPHICS);
        for group in groups.iter() {
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                let waited = self.send_lists(&mut submitted, crate::queues::GRAPHICS, group).and_then(|value| {
                    self.fences[crate::queues::GRAPHICS].SetEventOnCompletion(value, self.event).map(|()| value)
                });
                match waited {
                    Ok(value) => {
                        let _time = crate::perf::time(crate::perf::Work::Wait);
                        crate::prof::note(crate::cpuprof::CARD | (crate::queues::GRAPHICS as u64) << 8, value);
                        WaitForSingleObject(self.event, INFINITE);
                    }
                    // Not sent, or sent and not waited for: what follows
                    // counts this submission finished, and what it retired
                    // is freed on that count, under lists that may run.
                    Err(e) => fail(format_args!("a synchronous submission could not be sent and waited for ({e})")),
                }
            }
        }
        keep_submit_vecs((lists, ends, groups_of));
        FINISHED.store(this_submission, Ordering::SeqCst);
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut FastSet::default());
        }
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        for list in runs {
            // Read backs first: a value written at the bottom of the pipe
            // may be what tells the title that they are there.
            read_backs(list);
            for &(at, what, bytes) in &list.deferred().writes {
                what.write(at as *mut u8, bytes);
            }
        }
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        // What waited for this submission goes once the submission lock is
        // let go (the drops need no lock of ours, and no other submission
        // need wait for them), and still before the caller hears that the
        // submission is done.
        drop(submitted);
        bury(this_submission);
        None
    }

    /// This thread's own view heaps ([`TargetViews`]): the start of each,
    /// render target, depth, and unordered access.
    fn target_views(
        &self,
    ) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE) {
        TARGET_VIEWS.with(|views| {
            let views = views.get_or_init(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                TargetViews {
                    rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                    dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
                    uavs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1),
                }
            });
            // SAFETY: plain queries of live heaps.
            unsafe {
                (
                    views.rtvs.GetCPUDescriptorHandleForHeapStart(),
                    views.dsvs.GetCPUDescriptorHandleForHeapStart(),
                    views.uavs.GetCPUDescriptorHandleForHeapStart(),
                )
            }
        })
    }

    /// A host render target view of `resource` in this thread's render
    /// target slot `slot` (below [`TARGET_SLOTS`]), valid until it is
    /// recorded or this thread makes another view at that slot
    /// ([`TargetViews`]).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // (A list binds no more targets than there are slots.)
        let slot = slot % TARGET_SLOTS;
        let mut handle = self.target_views().0;
        handle.ptr += (slot * self.rtv_size) as usize;
        let words = desc.map(crate::descriptor::host::view_words);
        if made_before(slot as usize, resource, words) {
            return handle;
        }
        // A view of a mip or slice the host texture does not have is a
        // typed null view instead (`descriptor::host::in_texture`: a render
        // target view's description is laid out as an unordered access
        // view's): the host would draw into memory that is not the
        // texture's.
        let resource = match (resource, words) {
            (Some(texture), Some(words)) if !crate::descriptor::host::in_texture(texture, &words, 2, true) => None,
            _ => resource,
        };
        // SAFETY: a slot of this thread's heap and a live resource, or none
        // with a description (a typed null view).
        unsafe {
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
        }
        handle
    }

    /// A host depth view of `resource` in this thread's depth slot, valid
    /// until it is recorded or this thread makes another depth view
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let handle = self.target_views().1;
        if made_before(TARGET_SLOTS as usize, Some(resource), desc.map(crate::descriptor::host::view_words)) {
            return handle;
        }
        // SAFETY: this thread's depth slot and a live resource.
        unsafe {
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
        }
        handle
    }

    /// This thread's own non-shader-visible unordered access slot, valid until
    /// another UAV clear on this thread overwrites it.
    pub(crate) fn uav_slot(&self) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.target_views().2
    }
}

impl HostList {
    pub(crate) fn close(&self) {
        // Before anything the close itself records.
        self.rt_settle();
        crate::query::close(self);
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list, followed by refresh compaction for submission.
        {
            let mut deferred = self.deferred();
            deferred.at_close.run();
            deferred.compact_refreshes();
        }
        // After everything else the list records.
        self.own_back();
        let stamp = self.stamp.swap(crate::hud::NO_STAMP, Ordering::Relaxed);
        if stamp != crate::hud::NO_STAMP {
            crate::hud::list_closing(&self.list(), stamp);
        }
        self.pass_close();
        // Behind the commands still to be issued (`crate::record`), by the
        // thread that issues them; the allocator takes another list only
        // once the close is made.
        let deferred = self.close_deferred(|| {
            let closed = self.leases.lock().unwrap_or_else(|e| e.into_inner())[LEASE_LIST].as_ref().map(crate::allocators::Lease::closer);
            Box::new(move || {
                if let Some(closed) = closed {
                    closed();
                }
            })
        });
        if deferred {
            return;
        }
        self.settle_recording();
        // SAFETY: our list, with nothing captured left to issue.
        if let Err(e) = unsafe { self.raw.Close() } {
            self.close_failed(&e);
        }
        self.closed_side(LEASE_LIST);
    }

    /// The list's close failed: the run ends.
    fn close_failed(&self, e: &windows::core::Error) {
        fail(format_args!("a host command list did not close ({e})"));
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        if self.dirty.load(Ordering::Relaxed) {
            self.clear();
        }
        self.open();
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        if let Err(e) = self.open_side(LEASE_LIST, &self.list()) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
        if crate::hud::shown() {
            self.stamp.store(crate::hud::list_opened(&self.list()), Ordering::Relaxed);
        }
        // A title's list: its draw path's commands are issued by another
        // thread from here on (`crate::record`). The layer's own lists
        // record directly.
        if self.title {
            self.capture_begin();
        }
        self.pass_open();
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording, its prelude's and its list behind's give their
    /// allocators back. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release(&self) {
        self.clear();
        *self.leases.lock().unwrap_or_else(|e| e.into_inner()) = [None, None, None];
    }

    /// Whether the list was given back ([`HostList::release`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        self.leases.lock().unwrap_or_else(|e| e.into_inner())[LEASE_LIST].is_none()
    }

    /// Opens `list` (this list, its prelude or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    fn open_side(&self, side: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        let mut leases = self.leases.lock().unwrap_or_else(|e| e.into_inner());
        leases[side] = None;
        let lease = crate::allocators::open(crate::allocators::kind(self.compute), list)?;
        leases[side] = Some(lease);
        if side == LEASE_LIST {
            self.dirty.store(true, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.lock().unwrap_or_else(|e| e.into_inner())[side] {
            lease.closed();
        }
    }

    /// The recording is about to write the field groups `bits`
    /// ([`touched`]): said before every write of one, so that
    /// [`HostList::clear`] empties it.
    #[inline]
    fn touch(&self, bits: u16) {
        if self.touched.load(Ordering::Relaxed) & bits != bits {
            self.touched.fetch_or(bits, Ordering::Relaxed);
        }
    }

    /// Whether the recording wrote the field group `bit` since the last
    /// clear: if not, it is empty, and is not locked to be read.
    #[inline]
    fn may_hold(&self, bit: u16) -> bool {
        self.touched.load(Ordering::Relaxed) & bit != 0
    }

    /// The list met heap `pass`'s pass of a frame (`crate::draw`'s
    /// `heap_buffers`): the stamps of the pass it was recorded beside
    /// (`due`), left to another list (`relied`) or ran itself (`ran`), 0
    /// for none.
    pub(crate) fn heap_pass(&self, pass: &std::sync::Arc<crate::heappass::HeapPass>, due: u64, relied: u64, ran: u64) {
        self.touch(touched::HEAP_PASSES);
        let mut marks = self.heap_passes.lock().unwrap_or_else(|e| e.into_inner());
        let at = marks.iter().position(|m| std::sync::Arc::ptr_eq(&m.pass, pass)).unwrap_or_else(|| {
            marks.push(crate::heappass::Mark { pass: pass.clone(), due: 0, relied: 0, ran: 0 });
            marks.len() - 1
        });
        let mark = &mut marks[at];
        (mark.due, mark.relied, mark.ran) = (mark.due.max(due), mark.relied.max(relied), mark.ran.max(ran));
    }

    /// What [`HostList::heap_pass`] was told, per heap.
    pub(crate) fn heap_pass_marks(&self, mut f: impl FnMut(&crate::heappass::Mark)) {
        if !self.may_hold(touched::HEAP_PASSES) {
            return;
        }
        for mark in self.heap_passes.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            f(mark);
        }
    }

    /// Whether a submission that takes the list runs what it holds: not
    /// one given back or submitted again with no reset.
    pub(crate) fn fresh(&self) -> bool {
        !self.released() && !self.repeat().again
    }

    /// A command of the list reads `len` bytes of ray-tracing structures
    /// (or of the positions' pool) at card address `at`: a copy's source.
    pub(crate) fn structure_read(&self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.touch(touched::STRUCTURES);
        let range = (at as usize, at.saturating_add(len) as usize);
        let mut s = self.structures.lock().unwrap_or_else(|e| e.into_inner());
        if !s.reads.contains(&range) {
            s.reads.push(range);
        }
    }

    /// A command of the list writes `len` bytes of ray-tracing structures
    /// (or of the positions' pool) at card address `at`: a build, an
    /// update, a copy's destination.
    pub(crate) fn structure_write(&self, at: u64, len: u64) {
        if len == 0 {
            return;
        }
        self.touch(touched::STRUCTURES);
        let range = (at as usize, at.saturating_add(len) as usize);
        let mut s = self.structures.lock().unwrap_or_else(|e| e.into_inner());
        if s.writes.last() != Some(&range) {
            s.writes.push(range);
        }
    }

    /// A command of the list may read the bottom levels `under` a top
    /// level: a trace of it, or its build.
    pub(crate) fn structure_reach(&self, under: &Under) {
        if under.is_empty() {
            return;
        }
        self.touch(touched::STRUCTURES);
        let mut s = self.structures.lock().unwrap_or_else(|e| e.into_inner());
        if !s.under.iter().any(|u| std::sync::Arc::ptr_eq(u, under)) {
            s.under.push(under.clone());
        }
    }

    /// A program of the list traces the top level of `size` bytes at card
    /// address `gpu`, its instance array `array` (card address, length) and
    /// the bottom levels `under` it. A top level traced again with nothing
    /// else traced between (every dispatch of a pass) takes no lock.
    pub(crate) fn structure_traced(&self, gpu: u64, size: u64, array: Option<(u64, u64)>, under: Option<&Under>) {
        // (By the top level and the set of bottom levels under it: built again
        // over other bottom levels, it is noted again.)
        let key = gpu ^ (under.map_or(0, |u| u.as_ptr() as u64)).rotate_left(20);
        if self.traced_lately.load(Ordering::Relaxed) == key {
            return;
        }
        self.structure_read(gpu, size);
        if let Some((at, len)) = array {
            self.structure_read(at, len);
        }
        if let Some(under) = under {
            self.structure_reach(under);
        }
        self.traced_lately.store(key, Ordering::Relaxed);
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    fn clear(&self) {
        // Nothing is issued any more that names what the list kept.
        self.settle_recording();
        self.unchanged.store(false, Ordering::Relaxed);
        self.id.store(fresh_id(), Ordering::Relaxed);
        // Only what the recording wrote is emptied: most lists recycled
        // after their flight wrote few of these groups, and each is a lock
        // or a row of stores on the landing thread.
        let wrote = self.touched.swap(0, Ordering::Relaxed);
        {
            let mut deferred = self.deferred();
            deferred.clear();
            if wrote & touched::LATELY != 0 {
                for lately in self.held_lately.iter().chain(&self.kept_lately) {
                    lately.store(0, Ordering::Relaxed);
                }
            }
        }
        crate::query::reset(self);
        if wrote & touched::NAMED != 0 {
            self.named.lock().unwrap_or_else(|e| e.into_inner()).clear();
            for read in &self.read_lately {
                read.store(0, Ordering::Relaxed);
            }
        }
        if wrote & touched::ENTRIES != 0 {
            self.entries.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if wrote & touched::AWAY != 0 {
            self.away.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.has_away.store(false, Ordering::Relaxed);
        self.has_open_uses.store(false, Ordering::Relaxed);
        self.has_ends_at_write.store(false, Ordering::Relaxed);
        self.has_barrier.store(false, Ordering::Relaxed);
        self.rt_owed.store(false, Ordering::Relaxed);
        self.dirty.store(false, Ordering::Relaxed);
        if wrote & touched::TWINS != 0 {
            let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            twins.clear();
            self.twin_lately.store(0, Ordering::Relaxed);
        }
        self.pass_state.store(false, Ordering::Relaxed);
        self.card_reads.clear();
        if wrote & touched::CARD_FILLS != 0 {
            self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.card_declared.clear();
        self.card_closed.clear();
        self.repeat.store(0, Ordering::Relaxed);
        if wrote & touched::CARD_CONSTANTS != 0 {
            // Every submission of the list has run: the buffers are free, and
            // in the common state again.
            for run in [&self.card_constants, &self.tailed_constants] {
                if let Some(c) = run.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    (c.1, c.2) = (0, false);
                }
            }
        }
        if wrote & touched::STRUCTURES != 0 {
            let mut s = self.structures.lock().unwrap_or_else(|e| e.into_inner());
            s.reads.clear();
            s.writes.clear();
            s.under.clear();
            self.traced_lately.store(0, Ordering::Relaxed);
        }
        if wrote & touched::HEAP_PASSES != 0 {
            self.heap_passes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if wrote & touched::SCRATCH == 0 {
            return;
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        (scratch.current, scratch.used) = (0, 0);
        // Every submission of the list has run: nothing reads its
        // scratch memory any more, and the next list to ask takes it.
        give_chunks(&mut scratch.chunks);
    }

    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    pub(crate) fn uses(&self, resource: crate::object::This, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> bool {
        let legal = legal_for(copy.flags(), wanted);
        if copy.rest().is_some() {
            self.own_use(copy, wanted);
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let write = wanted & WRITE_STATES != 0;
        let class = use_class(wanted);
        // A read of a texture the list read last: the same use again. (A
        // write for the copy back is never a read.)
        let key = std::sync::Arc::as_ptr(copy) as usize;
        if class == TEXTURE_READ && held_lately(&self.read_lately, key) {
            return false;
        }
        self.touch(touched::NAMED);
        let (before, note) = {
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            let n = named.entry(key).or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            n.write |= write;
            n.writes = n.writes.wrapping_add(u32::from(write));
            let note = crate::copyback::writes(legal) && n.wrote_noted != resource as usize;
            if note {
                n.wrote_noted = resource as usize;
            }
            (before, note)
        };
        if note {
            self.deferred().wrote.entry(resource as usize).or_insert_with(|| copy.clone());
        }
        if class == TEXTURE_READ {
            // (Not at its places: a read of it found there returned above.)
            held_now(&self.read_lately, key);
        } else {
            let place = place_of_64(key) * 2;
            for lately in &self.read_lately[place..place + 2] {
                if lately.load(Ordering::Relaxed) == key {
                    lately.store(0, Ordering::Relaxed);
                }
            }
        }
        if before == class {
            return false;
        }
        // A write of a picture the title presents: the list is on the way
        // to the present, and is recorded directly from here on.
        if write && crate::record::sensitive::holds(key) {
            self.record_directly();
        }
        self.uses_changed.fetch_add(1, Ordering::Relaxed);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.fetch_add(1, Ordering::Relaxed);
        }
        true
    }

    /// Whether the list wrote host copy `source` since it last copied it
    /// into `alias`, the host copy of a view placed in its memory, or never
    /// copied it there (`crate::texture::alias`). By [`Named::writes`], not
    /// the last use: a shader's read of `source` after the write leaves its
    /// last use a read, as the copy's own is.
    pub(crate) fn alias_behind(&self, alias: usize, source: usize) -> bool {
        let named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        let now = (source, named.get(&source).map_or(0, |n| n.writes));
        named.get(&alias).is_none_or(|n| n.aliased != now)
    }

    /// The list copies `source` into `alias` here
    /// ([`HostList::alias_behind`]).
    pub(crate) fn alias_copied(&self, alias: usize, source: usize) {
        let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
        let now = (source, named.get(&source).map_or(0, |n| n.writes));
        if let Some(n) = named.get_mut(&alias) {
            n.aliased = now;
        }
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.load(Ordering::Relaxed)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.load(Ordering::Relaxed))
    }

    /// A barrier call of the title's just read for this list leaves, for
    /// each of `stated`, the subresources `sub` of host texture `copy` in
    /// host layout `layout` (none: as they were; `crate::barriers`
    /// `title_groups`); `written`:
    /// the title writes the texture in the layout the entry goes to. Kept
    /// for the list's submission ([`HostList::layouts_submitted`]); the
    /// list names the textures for the order between the host queues
    /// ([`Touch`]), as written where the entry says so.
    pub(crate) fn stated_all<'a>(
        &self,
        stated: impl Iterator<Item = (&'a std::sync::Arc<crate::resource::HostTexture>, [u32; 6], Option<u32>, bool)> + Clone,
    ) {
        self.touch(touched::NAMED | touched::ENTRIES);
        {
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            for (copy, _, _, written) in stated.clone() {
                let n = named.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| Named::of(copy));
                n.write |= written;
                n.writes = n.writes.wrapping_add(u32::from(written));
            }
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.extend(stated.filter_map(|(copy, sub, layout, _)| Some((copy.clone(), sub, layout?))));
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    fn layouts_submitted(&self) {
        if !self.may_hold(touched::ENTRIES) {
            return;
        }
        for (copy, sub, layout) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            copy.stated(*sub, *layout);
        }
    }

    /// The last barrier on mip, slice and plane zero, without copying the other layouts.
    pub(crate) fn first_layout_now(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        for (held, sub, layout) in entries.iter().rev() {
            let [mip, mips, slice, slices, plane, planes] = *sub;
            let covers = if mips == 0 {
                matches!(mip, 0 | u32::MAX)
            } else {
                mip == 0 && slice == 0 && plane == 0 && slices != 0 && planes != 0
            };
            if covers && std::sync::Arc::ptr_eq(held, copy) {
                return Some(*layout);
            }
        }
        drop(entries);
        copy.first_layout()
    }

    /// Current per-subresource layouts of `copy` at this point in the list's
    /// recording: submitted layouts with this list's barrier entries applied.
    pub(crate) fn layouts_now(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> crate::resource::Layouts {
        let mut layouts = copy.snapshot_layouts();
        let shape = copy.shape();
        for (held, sub, stated) in self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter() {
            if std::sync::Arc::ptr_eq(held, copy) {
                layouts.apply(shape, *sub, *stated);
            }
        }
        layouts
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        let Some(rest) = copy.rest() else { return };
        let wanted = legal_for(copy.flags(), wanted);
        let to = if wanted & !rest == 0 { rest } else { wanted };
        let from = {
            let mut away = self.away.lock().unwrap_or_else(|e| e.into_inner());
            let at = away.iter().position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest, |at| away[at].1);
            match at {
                _ if from == to => return,
                Some(at) if to == rest => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => {
                    self.touch(touched::AWAY);
                    away.push((copy.clone(), to));
                    self.has_away.store(true, Ordering::Relaxed);
                }
            }
            from
        };
        let Some(barrier) = self.own_move(copy, from, to) else { return };
        // SAFETY: an open list and a live texture.
        unsafe { self.list().ResourceBarrier(&[barrier]) };
    }

    /// The barrier that moves `copy` between two legacy states, as this
    /// list may name them ([`listed`]); none where they are then the same.
    fn own_move(&self, copy: &crate::resource::HostTexture, from: u32, to: u32) -> Option<D3D12_RESOURCE_BARRIER> {
        let [from, to] = [from, to].map(|state| listed(self.compute, D3D12_RESOURCE_STATES(state as i32)));
        (from != to).then(|| transition(&copy.texture, from, to))
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    fn own_back(&self) {
        if !self.has_away.swap(false, Ordering::Relaxed) {
            return;
        }
        let away = std::mem::take(&mut *self.away.lock().unwrap_or_else(|e| e.into_inner()));
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| self.own_move(copy, *state, copy.rest()?))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list().ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        let key = std::sync::Arc::as_ptr(twin) as usize;
        if self.twin_lately.load(Ordering::Relaxed) == key {
            return;
        }
        self.touch(touched::TWINS);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        twins.entry(key).or_insert_with(|| twin.clone());
        self.twin_lately.store(key, Ordering::Relaxed);
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False for a range of a depth texture with a stencil plane: its
    /// planes' twins are copied whole.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() && sub != crate::barriers::WHOLE {
            return false;
        }
        // What the list's earlier copies made equal and nothing recorded
        // since can have changed is not copied again (`crate::twinproof`):
        // all of it, or all but the part this copy adds.
        let shape = depth.shape();
        let (depth_raw, colour_raw) = (depth.texture.as_raw() as usize, twin.colour.texture.as_raw() as usize);
        let made = crate::twinproof::Proof::of_copy((depth_raw, colour_raw), sub, shape, twin.plane.is_some());
        let (mut proof, mut sub) = (made, sub);
        {
            let mut proofs = self.twin_proofs.lock().unwrap_or_else(|e| e.into_inner());
            if !self.unchanged.load(Ordering::Relaxed) {
                proofs.clear();
            } else if let Some(next) = made {
                if proofs.covers(next) {
                    return false;
                }
                if twin.through.is_none()
                    && shape[2] == 1
                    && let Some((both, past)) = proofs.extend(next)
                {
                    (proof, sub) = (Some(both), past);
                }
            }
        }
        if made.is_some_and(|p| p.is_whole(shape)) && proof == made {
            sub = crate::barriers::WHOLE;
        }
        self.holds_twin(twin);
        if !colour {
            self.touch(touched::NAMED);
            let mut named = self.named.lock().unwrap_or_else(|e| e.into_inner());
            let n = named.entry(std::sync::Arc::as_ptr(depth) as usize).or_insert_with(|| Named::of(depth));
            n.write = true;
            n.writes = n.writes.wrapping_add(1);
        }
        let _pass = self.pass_own(crate::gpuprof::TWINS);
        self.own_use(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE });
        record_twin_copy(&self.list(), depth, twin, sub, colour);
        self.own_use(&twin.colour, UNORDERED_ACCESS);
        {
            let mut proofs = self.twin_proofs.lock().unwrap_or_else(|e| e.into_inner());
            // The side written holds something new: of another pair it is
            // in, nothing is known.
            proofs.forget(if colour { colour_raw } else { depth_raw });
            if let Some(proof) = proof {
                proofs.record(proof);
            }
            // (The copy's own borrows of the list are behind it.)
            if !proofs.is_empty() {
                self.unchanged.store(true, Ordering::Relaxed);
            }
        }
        true
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        self.twin_copy(depth, twin, sub, true);
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the whole texture taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if !self.twin_copy(depth, twin, sub, false) {
            return;
        }
        let Some(plane) = &twin.plane else { return };
        if self.compute {
            // The pass draws, which a compute list cannot.
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!("depth planes: written by a compute queue's list and left as they were (said once)");
            });
            return;
        }
        let _pass = self.pass_own(crate::gpuprof::TWINS);
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(depth);
            crate::barriers::record_textures7(&self.list7(), &[write]);
            self.own_use(plane, PIXEL_SHADER_RESOURCE);
            record_plane_pass(self, &depth.texture, &plane.texture);
            self.own_use(plane, UNORDERED_ACCESS);
            crate::barriers::record_textures7(&self.list7(), &[back]);
        });
        self.pass_state.store(true, Ordering::Relaxed);
    }

    /// Before a draw or dispatch sets anything on the list: whether the
    /// list holds the state of the pass that draws a depth plane's twin
    /// into the plane ([`HostList::twin_out`]), which the caller replaces
    /// with the title's.
    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.load(Ordering::Relaxed) && self.pass_state.swap(false, Ordering::Relaxed)
    }

    /// Takes this list's card fills for submission-time prelude recording and
    /// records the read copies into `noted`.
    fn take_prelude_fills(
        &self,
        noted: &mut PreludeNotes,
    ) -> Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)> {
        let fills = std::mem::take(&mut *self.card_fills.lock().unwrap_or_else(|e| e.into_inner()));
        noted.read.extend(fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
        fills
    }

    /// At submission: records the list that runs just before this list with the
    /// fills done on the card ([`fill_late`]).
    fn record_prelude(
        &self,
        fills: Vec<(ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    ) -> Option<ID3D12CommandList> {
        if fills.is_empty() {
            return None;
        }
        let Some(list) = self.prelude.get_or_init(|| host().and_then(|h| h.prelude_list(self.compute))).as_ref() else {
            fail(format_args!("no host list for a prelude"));
        };
        // SAFETY: the prelude's last submission has finished (the list's
        // has: a host list is submitted again only after that); the
        // buffers are live.
        let recorded = unsafe {
            self.open_side(LEASE_PRELUDE, list).and_then(|()| {
                let timed = crate::gpuprof::own(list, crate::gpuprof::FILLS, false);
                // The fills read what shaders wrote: a buffer barrier names
                // those writes and the copy (`crate::barriers::copy_reads`).
                crate::barriers::copy_reads(list, fills.iter().map(|(_, _, shadow, _, _)| &shadow.buffer));
                let mut chunks: Vec<&ID3D12Resource> = Vec::new();
                for (chunk, at, shadow, from, len) in &fills {
                    list.CopyBufferRegion(chunk, *at, &shadow.buffer, *from, *len);
                    if !chunks.iter().any(|c| c.as_raw() == chunk.as_raw()) {
                        chunks.push(chunk);
                    }
                }
                let read: Vec<D3D12_RESOURCE_BARRIER> = chunks
                    .iter()
                    .map(|c| transition(c, D3D12_RESOURCE_STATE_COPY_DEST, listed(self.compute, D3D12_RESOURCE_STATE_GENERIC_READ)))
                    .collect();
                list.ResourceBarrier(&read);
                timed.end(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host prelude did not record ({e})"));
        }
        self.closed_side(LEASE_PRELUDE);
        // The copies are held by the list's steps until it is reset.
        drop(fills);
        Some(ID3D12CommandList::clone(list))
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.store(bits, Ordering::Relaxed);
    }

    /// What [`HostList::mark`] was told.
    fn repeat(&self) -> Repeat {
        let bits = self.repeat.load(Ordering::Relaxed);
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// Marks this host list as title-owned so `Host::submit` may skip it when untouched.
    pub(crate) fn mark_title(&mut self) {
        self.title = true;
        self.pass_title();
    }

    /// Whether this host list is owned by a title command list (`crate::list`).
    pub(crate) fn is_title(&self) -> bool {
        self.title
    }

    /// Notes that a buffer or global barrier was recorded on this list.
    /// Before the list records anything but ray-tracing builds: the wait
    /// its last builds are owed, if any (`crate::rt::settle`).
    #[inline]
    pub(crate) fn rt_settle(&self) {
        if self.rt_owed.load(Ordering::Relaxed) {
            crate::rt::settle(self);
        }
    }

    pub(crate) fn noted_barrier(&self) {
        self.has_barrier.store(true, Ordering::Relaxed);
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        !self.may_hold(touched::NAMED) || self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether nothing recorded since the list was opened does any work
    /// (see [`HostList::untouched`]), and no buffer or global barrier or
    /// occlusion query was recorded either: the list may be left out of its
    /// submission. Checked in [`Host::submit`] alongside `had_deferred` from
    /// [`HostList::run_deferred`] to avoid re-locking `self.deferred` after
    /// `at_close.run(false)`.
    fn skippable_after_steps(&self) -> bool {
        !self.has_barrier.load(Ordering::Relaxed)
            && !self.queries.has_work()
            && (!self.may_hold(touched::NAMED) || self.named.lock().unwrap_or_else(|e| e.into_inner()).is_empty())
    }

    fn deferred(&self) -> std::sync::MutexGuard<'_, Deferred> {
        self.deferred.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, thousands of times a
    /// frame.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        deferred.ask_spans_ready = false;
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.refreshed.clear();
        deferred.table_fills.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(&self, shadow: &crate::shadow::Shadow, address: u64, len: u64) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`). The buffer is lent, not counted:
    /// the list makes it once and keeps it while it lives.
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)> {
        const SIZE: u64 = 1 << 20;
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        self.touch(touched::CARD_CONSTANTS);
        let mut c = self.card_constants.lock().unwrap_or_else(|e| e.into_inner());
        if c.is_none() {
            let buffer = host.uav_buffer(SIZE)?;
            *c = Some((buffer, 0, false));
        }
        let (buffer, used, readable) = c.as_mut()?;
        let buffer: &ID3D12Resource = buffer;
        if *used + room > SIZE {
            return None;
        }
        let at = *used;
        *used += room;
        let _pass = self.pass_own(crate::gpuprof::CONSTANTS);
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above).
        unsafe {
            crate::barriers::card_copy_before(self, Some(&shadow.buffer), buffer, *readable);
            self.list().CopyBufferRegion(buffer, at, &shadow.buffer, offset, len);
            // Zeros between the title's bytes and the view's end, as `constants_scratch` has:
            // the buffer is the list's last recording's otherwise.
            if len < room
                && let Some(zeros) = crate::shadow::zeros_buffer()
            {
                self.list().CopyBufferRegion(buffer, at + len, zeros, 0, room - len);
            }
            crate::barriers::card_copy_after(self, Some(&shadow.buffer), buffer);
            *readable = true;
            self.card_reads.push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            // SAFETY: the list's buffer, kept while the list lives.
            Some((windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw())), at))
        }
    }

    /// The first `have` bytes at byte `offset` of `src` with zeros behind them up to `len`,
    /// copied on the card where the list stands: the GPU address of the copy, on 256 bytes. A
    /// constant buffer bound by address has no end, and the title's view reads zeros past its
    /// own. `lasting`: shaders and copies of any list may write `src`, a host copy's buffer;
    /// else it is the list's own.
    pub(crate) fn zero_tailed(&self, src: &ID3D12Resource, offset: u64, have: u64, len: u64, lasting: bool) -> Option<u64> {
        const SIZE: u64 = 1 << 20;
        let host = host()?;
        let zeros = crate::shadow::zeros_buffer()?;
        self.touch(touched::CARD_CONSTANTS);
        // (The list's scratch memory is written by the CPU alone, its constants buffer by copies.)
        let copied = |c: &Option<(ID3D12Resource, u64, bool)>| c.as_ref().is_some_and(|c| c.0 == *src);
        let written = lasting || copied(&self.card_constants.lock().unwrap_or_else(|e| e.into_inner()));
        let mut c = self.tailed_constants.lock().unwrap_or_else(|e| e.into_inner());
        if c.is_none() {
            *c = Some((host.uav_buffer(SIZE)?, 0, false));
        }
        let (buffer, used, readable) = c.as_mut()?;
        let (at, room) = (*used, len.next_multiple_of(256));
        if at + room > SIZE {
            return None;
        }
        *used += room;
        let _pass = self.pass_own(crate::gpuprof::CONSTANTS);
        let source = written.then_some(src);
        // SAFETY: an open list; live buffers the list or the process holds, and ranges inside
        // them (the zeros are 64 KiB, more than any constant buffer's reach).
        unsafe {
            crate::barriers::card_copy_before(self, source, buffer, *readable);
            if have != 0 {
                self.list().CopyBufferRegion(&*buffer, at, src, offset, have);
            }
            self.list().CopyBufferRegion(&*buffer, at + have, zeros, 0, room - have);
            crate::barriers::card_copy_after(self, source, buffer);
            *readable = true;
            Some(buffer.GetGPUVirtualAddress() + at)
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64)) else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len);
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len);
        batch.flush_one(dest);
        dest.writing(dst, len);
        self.card_declared.push((dest.clone(), dst, len));
        CARD_COPIES.with(|c| {
            c.borrow_mut().push(CardCopy {
                src: source.clone(),
                from,
                dst: dest.clone(),
                to,
                len: len as u64,
            })
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        let s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view, `table`, whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, table: bool) {
        Self::fill_in(&mut self.deferred(), dst, src, len, table);
    }

    /// [`Self::defer_fill`] done now, for a source the title may write again
    /// before the submission.
    pub(crate) fn fill_now(&self, dst: *mut u8, src: *const u8, len: usize) {
        copy_mapped(dst, crate::pieces::readable(src as u64) as *const u8, len, false);
    }

    fn fill_in(deferred: &mut Deferred, dst: *mut u8, src: *const u8, len: usize, table: bool) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64) as *const u8;
        if table && deferred.at_close.hold(dst as usize, src as usize, len) {
            return;
        }
        deferred.copies.push(Step::Fill(dst as usize, src as usize, len));
    }

    /// `len` bytes of a table's constants at title address `src` in the
    /// list's scratch memory, filled from title memory at its submission
    /// or close ([`HostList::defer_fill`]): the buffer, lent as
    /// [`Self::scratch_view`] lends it, and the offset. The same `(src,
    /// len)` asked again before the list records a step that writes title
    /// memory ([`HostList::defer_copy`], [`HostList::defer`]) gets the place
    /// the first ask filled: both fills would read the same bytes (steps
    /// keep their order, and a close's fills read memory no step writes),
    /// so one scratch take and one fill do for all the binds.
    pub(crate) fn table_fill(&self, src: *const u8, len: usize) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)> {
        let key = (src as usize, len);
        if let Some(&(raw, offset)) = self.deferred().table_fills.get(&key) {
            // SAFETY: a scratch buffer of this list, held until its reset,
            // which empties `table_fills` (lent as `scratch_view` lends it).
            let buffer = unsafe { windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(raw as *mut std::ffi::c_void)) };
            return Some((buffer, offset));
        }
        let (buffer, offset, to) = self.constants_scratch(len)?;
        let mut deferred = self.deferred();
        Self::fill_in(&mut deferred, to, src, len, true);
        deferred.table_fills.insert(key, (buffer.as_raw() as usize, offset));
        Some((buffer, offset))
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        deferred.ask_spans_ready = false;
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.refreshed.insert(key) {
            deferred
                .copies
                .push(Step::Refresh(shadow.clone(), address, len));
        }
    }

    /// Queues all heap-view span refreshes and holds under a single
    /// `deferred` lock instead of locking per copy in `State::heap_buffers`.
    pub(crate) fn defer_heap_refreshes(&self, items: &[(std::sync::Arc<crate::shadow::Shadow>, u64, u64)]) {
        if items.is_empty() {
            return;
        }
        let mut specials: Vec<usize> = Vec::new();
        {
            let mut deferred = self.deferred();
            deferred.ask_spans_ready = false;
            for (i, (shadow, address, len)) in items.iter().enumerate() {
                let clamped = shadow.clamp_len(*address, *len);
                if shadow.only_held() {
                    if !shadow.is_simple_owned() {
                        specials.push(i);
                        continue;
                    }
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if !held_lately(&self.held_lately, copy) {
                        deferred.copies_held.entry(copy).or_insert_with(|| shadow.clone());
                        self.touch(touched::LATELY);
                        held_now(&self.held_lately, copy);
                    }
                } else {
                    let addr = *address as usize;
                    let bytes = clamped as usize;
                    let key = (std::sync::Arc::as_ptr(shadow) as usize, addr, bytes);
                    if deferred.refreshed.insert(key) {
                        deferred.copies.push(Step::Refresh(
                            shadow.clone(),
                            addr,
                            bytes,
                        ));
                    }
                }
            }
        }
        for i in specials {
            items[i].0.owned_use(self);
        }
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len | 1 << 63);
        if deferred.refreshed.insert(key) {
            deferred.copies.push(Step::Exact(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        deferred.ask_spans_ready = false;
        deferred
            .copies
            .push(Step::GpuWrite(shadow.clone(), address, len));
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ReadBack, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// For `crate::copyback`: visits the textures the list moved into a write
    /// state since its reset without allocating a temporary `Vec`.
    pub(crate) fn for_each_wrote(&self, mut f: impl FnMut(usize, &std::sync::Arc<crate::resource::HostTexture>)) {
        let d = self.deferred();
        for (&k, c) in &d.wrote {
            f(k, c);
        }
    }

    /// For `crate::copyback`: records the list that runs behind the
    /// submission this list ends (`record` fills it) and returns it closed.
    /// As for the prelude, the list is not executing: a host list is
    /// submitted again only once its last submission has run.
    pub(crate) fn record_behind(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Option<ID3D12CommandList> {
        let list = self.behind.get_or_init(|| host().and_then(|h| h.prelude_list(self.compute))).as_ref()?;
        // SAFETY: as above; the caller records commands on live objects.
        let recorded = unsafe {
            self.open_side(LEASE_BEHIND, list).and_then(|()| {
                let timed = crate::gpuprof::own(list, crate::gpuprof::COPY_BACK, false);
                record(list);
                timed.end(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host list of texture copies back did not record ({e})"));
        }
        self.closed_side(LEASE_BEHIND);
        Some(ID3D12CommandList::clone(list))
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, held until it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(backs);
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d.readbacks.iter_mut().find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: visits the readback objects' ranges the list
    /// declared written since its reset without cloning the vector or its ranges.
    pub(crate) fn for_each_readback_write(&self, mut f: impl FnMut(&crate::copyback::readbacks::Writes)) {
        let d = self.deferred();
        for w in &d.readbacks {
            f(w);
        }
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(backs);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// [`HostList::defer_write`] of each of `writes` (`(dst, what, bytes)`),
    /// in order.
    pub(crate) fn defer_writes(&self, writes: impl Iterator<Item = (usize, crate::queue::Written, usize)>) {
        self.deferred().writes.extend(writes);
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.has_ends_at_write.store(true, Ordering::Release);
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    #[inline]
    pub(crate) fn ends_at_write(&self) -> bool {
        self.has_ends_at_write.load(Ordering::Acquire)
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset: one buffer per call, for a buffer-to-texture copy larger than
    /// a scratch chunk (smaller ones are staged in [`Self::scratch_view`]).
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(size)?;
        crate::perf::flow(crate::perf::Flow::Textures, size);
        self.deferred().hold_upload(buffer.clone());
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at(len, false).map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds changed).
    /// The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(&self, len: u64) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// [`Self::scratch_view`] for the `len` bytes (not 0) of a constant
    /// view: the buffer, the offset and the CPU's pointer. The title's views
    /// hold whole 16s, and the console reads zeros past them; the host's
    /// hold whole 256s, so the bytes between are zeros, not what an earlier
    /// list left there.
    pub(crate) fn constants_scratch(&self, len: usize) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, *mut u8)> {
        let (buffer, offset, _, to) = self.scratch_view(len as u64)?;
        // SAFETY: the place just lent is whole 256s, `len` and more.
        unsafe { std::ptr::write_bytes(to.add(len), 0, len.next_multiple_of(256) - len) };
        Some((buffer, offset, to))
    }

    /// [`Self::scratch`]; with `place`, also the buffer, lent as
    /// [`Self::scratch_view`] says, and the offset in it.
    #[allow(clippy::type_complexity)]
    fn scratch_at(&self, len: u64, place: bool) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        // SAFETY: a buffer the list holds until its reset or release, which
        // a recording call that borrows the list does not see happen
        // ([`Self::scratch_view`]).
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        self.touch(touched::SCRATCH);
        let mut s = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            let (buffer, data, _) = scratch_buffer(host, len)?;
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer);
            return Some((place, gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        let at = s.used;
        s.used += len;
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
        Some((place, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
        // of it before the execution it is for fetches there.
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::Card,
            alloc,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(alloc))?;
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }

    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) {
        let mut d = self.deferred();
        if !d.open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object)) {
            d.open_uses.push(object.clone());
            self.has_open_uses.store(true, Ordering::Release);
        }
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        if !self.has_open_uses.load(Ordering::Acquire) {
            return Vec::new();
        }
        let mut d = self.deferred();
        self.has_open_uses.store(false, Ordering::Release);
        std::mem::take(&mut d.open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.load(Ordering::Relaxed))
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        let first = if held_lately(&self.held_lately, copy) {
            false
        } else {
            let mut deferred = self.deferred();
            let first = match deferred.copies_held.entry(copy) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(shadow.clone());
                    true
                }
                std::collections::hash_map::Entry::Occupied(_) => false,
            };
            self.touch(touched::LATELY);
            held_now(&self.held_lately, copy);
            first
        };
        first
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        let raw = object.as_raw();
        if self.kept_lately_has(raw) {
            return;
        }
        self.keep_locked(&mut self.deferred(), raw);
    }

    /// Keeps a pipeline and its root signature alive until the list is
    /// reset, under one lock when either is new to the list lately.
    pub(crate) fn keep_pipeline(&self, pipeline: &impl Interface, root: &impl Interface) {
        let (pipeline, root) = (pipeline.as_raw(), root.as_raw());
        let (pipeline_new, root_new) = (!self.kept_lately_has(pipeline), !self.kept_lately_has(root));
        if !pipeline_new && !root_new {
            return;
        }
        let mut deferred = self.deferred();
        if pipeline_new {
            self.keep_locked(&mut deferred, pipeline);
        }
        if root_new {
            self.keep_locked(&mut deferred, root);
        }
    }

    /// Whether `raw` is in its place of `kept_lately`: kept by the list
    /// since its reset.
    fn kept_lately_has(&self, raw: *mut std::ffi::c_void) -> bool {
        self.kept_lately[place_of_64(raw as usize)].load(Ordering::Relaxed) == raw as usize
    }

    /// [`HostList::keep`]'s hold of the interface pointer `raw` (alive
    /// with the caller), under the `deferred` lock (which `clear` empties
    /// `kept_lately` under).
    /// [`HostList::keep`] by interface pointer, of an object alive here.
    fn keep_raw(&self, raw: *mut std::ffi::c_void) {
        if raw.is_null() || self.kept_lately_has(raw) {
            return;
        }
        self.keep_locked(&mut self.deferred(), raw);
    }

    fn keep_locked(&self, deferred: &mut Deferred, raw: *mut std::ffi::c_void) {
        // Once per list: a pipeline and its root signature are named at
        // every change of pipeline, and one hold keeps them. The hold is a
        // count taken through the interface the caller has (every COM
        // interface begins with IUnknown's three), not a query for another.
        // SAFETY: `raw` is the caller's object's interface pointer, alive here.
        if deferred.kept_ids.insert(raw as usize)
            && let Some(object) = unsafe { windows::core::IUnknown::from_raw_borrowed(&raw) }
        {
            deferred.kept.push(object.clone());
        }
        self.touch(touched::LATELY);
        self.kept_lately[place_of_64(raw as usize)].store(raw as usize, Ordering::Relaxed);
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    pub(crate) fn first(&self, id: usize) -> bool {
        self.deferred().kept_ids.insert(id)
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    pub(crate) fn id(&self) -> u64 {
        self.id.load(Ordering::Relaxed)
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.ask_spans_ready = false;
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        deferred.table_fills.clear();
        self.refresh_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(&self, src: *const u8, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    /// Runs deferred host steps on this list and returns whether `deferred`
    /// contained any queued work (checked before `at_close.run(false)` clears
    /// close-time fills).
    fn run_deferred(&self, batch: &mut Batch) -> bool {
        let had_deferred = {
            let mut deferred = self.deferred();
            let had_work = !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty());
            // Fills held for a close that did not come; with the check,
            // those done at the close against their sources now.
            deferred.at_close.run();
            had_work
        };
        self.card_declared.clear();
        self.card_closed.clear();
        if !had_deferred {
            return false;
        }
        // Nothing planned for the card (the common submission): no step
        // looks itself up in the plan.
        let any_planned = PLANNED.with(|p| !p.borrow().is_empty());
        for step in &self.deferred().copies {
            match step {
                &Step::Copy(dst, src, len) => {
                    // On the card, behind the flights ([`copy_late`]).
                    if let Some((source, dest, extra)) = any_planned.then(|| PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Copy(a, b, _, _, extra)) => Some((a.clone(), b.clone(), extra.clone())),
                        _ => None,
                    })).flatten() {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                        }
                        continue;
                    }
                    batch.title_written();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                }
                &Step::Fill(dst, src, len) => {
                    // On the card, in the list's prelude ([`fill_late`]).
                    if let Some((shadow, chunk, at, from)) = any_planned.then(|| PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                        Some(Planned::Fill(shadow, chunk, at, from, ..)) => Some((shadow.clone(), chunk.clone(), *at, *from)),
                        _ => None,
                    })).flatten() {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len);
                        self.touch(touched::CARD_FILLS);
                        self.card_fills.lock().unwrap_or_else(|e| e.into_inner()).push((chunk, at, shadow, from, len as u64));
                        continue;
                    }
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
                Step::Refresh(shadow, address, len) => {
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    PLANNED.with(|p| {
                        if !any_planned {
                            return;
                        }
                        if let Some(Planned::Refresh(pieces)) = p.borrow().get(&(step as *const Step as usize)) {
                            for (source, a, b) in pieces {
                                if let (Some(from), Some(to)) = (source.offset_in(*a as u64), shadow.offset_in(*a as u64)) {
                                    shadow.closing(*a, b - a);
                                    self.card_closed.push((shadow.clone(), *a, b - a, source.clone()));
                                    CARD_COPIES.with(|c| {
                                        c.borrow_mut().push(CardCopy {
                                            src: source.clone(),
                                            from,
                                            dst: shadow.clone(),
                                            to,
                                            len: (b - a) as u64,
                                        })
                                    });
                                }
                            }
                        }
                    });
                    batch.add(shadow, *address, *len);
                }
                Step::Exact(shadow, address, len) => {
                    batch.add_exact(shadow, *address, *len);
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    work();
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    if batch.has(shadow) {
                        batch.flush_one(shadow);
                    }
                    shadow.writing(*address, *len);
                }
            }
        }
        had_deferred
    }
}

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
const WIDE_FROM: usize = 4;
/// Jobs a batch's refreshes are shared among ([`Batch::flush`]): the kept
/// threads of `crate::shadow::wide_run` (at most six) and the caller.
const WIDE_JOBS: usize = 7;

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<Gathered>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FastMap<usize, usize>,
}

/// What a batch has gathered for one copy.
struct Gathered {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    from: usize,
    to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    exact: Vec<(usize, usize)>,
}

impl Batch {
    /// The copy's entry, made if it has none.
    fn entry(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                self.index.insert(key, self.refreshes.len());
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                });
                self.refreshes.len() - 1
            }
        };
        &mut self.refreshes[at]
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    fn add_exact(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
    }

    /// Whether a refresh of `shadow`'s copy is gathered.
    fn has(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        self.index.contains_key(&(std::sync::Arc::as_ptr(shadow) as usize))
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        Self::update(gathered);
    }

    /// Brings what was gathered for a copy up to date.
    fn update(gathered: Gathered) {
        let Gathered { shadow, from, to, exact, .. } = gathered;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            shadow.update(from, to - from);
        }
        if !exact.is_empty() {
            shadow.take_exact(exact);
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    fn title_written(&mut self) {
        self.flush();
    }

    fn flush(&mut self) {
        self.index.clear();
        // One write-watch asking for the copies that lie close together,
        // not one per copy (skipped when `ask_once` already covers the submission).
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // A few jobs take the next copy from one count until none is
            // left, not a job (two boxes and two locks) per copy: most
            // refreshes find nothing to do and cost less than their job did.
            let bytes = self
                .refreshes
                .iter()
                .map(|r| r.to.saturating_sub(r.from) + r.exact.iter().map(|e| e.1.saturating_sub(e.0)).sum::<usize>())
                .sum();
            let work = crate::shadow::Work::refreshes(self.refreshes.len(), bytes);
            let refreshes: std::sync::Arc<[Mutex<Option<Gathered>>]> =
                self.refreshes.drain(..).map(|gathered| Mutex::new(Some(gathered))).collect();
            let next = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let jobs: Vec<Box<dyn FnOnce() + Send>> = (0..WIDE_JOBS.min(refreshes.len()))
                .map(|_| {
                    let (refreshes, next) = (refreshes.clone(), next.clone());
                    Box::new(move || {
                        while let Some(slot) = refreshes.get(next.fetch_add(1, Ordering::Relaxed)) {
                            // (Each index is taken once: the lock is never waited on.)
                            if let Some(gathered) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                                Self::update(gathered);
                            }
                        }
                    }) as Box<dyn FnOnce() + Send>
                })
                .collect();
            crate::shadow::wide_run(work, jobs);
        } else {
            for gathered in self.refreshes.drain(..) {
                Self::update(gathered);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst && (crate::pieces::holds(dst as u64) || crate::pieces::holds(src as u64)) {
        return;
    }
    if len == 0 {
        return;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay. The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// A fence of the waiter's own, for [`wait_card`].
const OWN_FENCE: usize = 0xff;

/// Waits for `event`, which the card sets when the fence of queue `queue`
/// ([`OWN_FENCE`]: one of the waiter's own, signalled on the graphics
/// queue) reaches `value`. While the profiler runs the wait is timed for
/// its file, with what it waits for (`crate::cpuprof`).
fn wait_card(event: HANDLE, queue: usize, value: u64) {
    let _span = crate::gpuprof::runs().then(|| {
        crate::prof::note(crate::cpuprof::CARD | (queue as u64) << 8, value);
        crate::prof::span(crate::prof::Site::CardWait)
    });
    // SAFETY: an event of ours.
    unsafe { WaitForSingleObject(event, INFINITE) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    read(src, dst.as_mut_ptr(), dst.len())
}

/// [`read_title`] of `len` bytes into `dst`, emptied first and given its
/// length only once the read has written all of them: nothing is written
/// into it before the read. Empty if the read fails.
pub(crate) fn read_title_into(src: *const u8, dst: &mut Vec<u8>, len: usize) -> bool {
    dst.clear();
    dst.reserve(len);
    let ok = read(src, dst.as_mut_ptr(), len);
    if ok {
        // SAFETY: the read wrote all `len` bytes, in room reserved for them.
        unsafe { dst.set_len(len) };
    }
    ok
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        // With the kernel's own call (`NtWriteVirtualMemory`) and not
        // `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe { NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                write(at, n);
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

/// Read-back buffers that lists gave back ([`ReadBack`]), with their sizes:
/// the title reads two small float targets back every frame. At most
/// [`READ_BACKS_KEPT`].
static READ_BACKS: Mutex<Vec<(u64, ID3D12Resource)>> = Mutex::new(Vec::new());
const READ_BACKS_KEPT: usize = 8;

/// A read-back buffer of [`Host::kept_read_back`], held by the list that
/// copies into it until the list is reset: then the list has run and its
/// bytes have been read, and the buffer goes back to [`READ_BACKS`].
pub(crate) struct ReadBack {
    size: u64,
    buffer: std::mem::ManuallyDrop<ID3D12Resource>,
}

impl std::ops::Deref for ReadBack {
    type Target = ID3D12Resource;
    fn deref(&self) -> &ID3D12Resource {
        &self.buffer
    }
}

impl Drop for ReadBack {
    fn drop(&mut self) {
        // SAFETY: taken once, here; the field is not used after.
        let buffer = unsafe { std::mem::ManuallyDrop::take(&mut self.buffer) };
        let mut kept = READ_BACKS.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < READ_BACKS_KEPT {
            kept.push((self.size, buffer));
        } else {
            drop(kept);
            drop(buffer);
        }
    }
}

impl Host {
    /// [`Host::read_back_buffer`] of `size` bytes for a list's read back of
    /// a texture: one a list gave back with that size, else a new one.
    pub(crate) fn kept_read_back(&self, size: u64) -> Option<ReadBack> {
        let kept = {
            let mut kept = READ_BACKS.lock().unwrap_or_else(|e| e.into_inner());
            kept.iter().position(|&(s, _)| s == size).map(|i| kept.swap_remove(i).1)
        };
        let buffer = match kept {
            Some(buffer) => buffer,
            None => self.read_back_buffer(size)?,
        };
        Some(ReadBack { size, buffer: std::mem::ManuallyDrop::new(buffer) })
    }

    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            return Some(buffer);
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
        let state = D3D12_RESOURCE_STATE_COPY_DEST;
        self.committed_buffer(heap, size, D3D12_RESOURCE_FLAG_NONE, state, false, "read-back buffer").map(|(b, _)| b)
    }

    /// [`Host::upload_buffer`] in the upload heaps there are only
    /// (`crate::heaps::buffer_existing`): no heap is made for it and nothing
    /// is committed; a mapping the host refuses is `Failed`. For memory made
    /// ahead (`crate::texevents`).
    pub(crate) fn upload_buffer_existing(&self, size: u64) -> crate::heaps::Existing<(ID3D12Resource, *mut u8)> {
        use crate::heaps::Existing;
        let buffer = match crate::heaps::buffer_existing(
            &self.device,
            crate::heaps::Kind::Upload,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            Existing::Placed(buffer) => buffer,
            Existing::NoRoom => return Existing::NoRoom,
            Existing::Failed => return Existing::Failed,
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: a live upload buffer, mapped whole.
        if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_err() {
            return Existing::Failed;
        }
        Existing::Placed((buffer, data.cast()))
    }

    /// A buffer in the upload heap, mapped for writing.
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() };
        let state = D3D12_RESOURCE_STATE_GENERIC_READ;
        self.committed_buffer(heap, size, D3D12_RESOURCE_FLAG_NONE, state, true, "upload buffer")
    }

    /// A committed buffer of `size` bytes in `heap`, in `state`, mapped whole
    /// if `map`; `what` names it in the
    /// warning when the host makes none. Buffers in the card's memory are
    /// kept resident ahead of those in system memory.
    fn committed_buffer(
        &self,
        heap: D3D12_HEAP_PROPERTIES,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
        map: bool,
        what: &str,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        self.committed_buffer_in(heap, D3D12_HEAP_FLAG_NONE, size, flags, state, map, what)
    }

    /// [`Host::committed_buffer`] with the heap's flags `heap_flags`.
    #[allow(clippy::too_many_arguments)]
    fn committed_buffer_in(
        &self,
        heap: D3D12_HEAP_PROPERTIES,
        heap_flags: D3D12_HEAP_FLAGS,
        size: u64,
        flags: D3D12_RESOURCE_FLAGS,
        state: D3D12_RESOURCE_STATES,
        map: bool,
        what: &str,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        let desc = buffer_desc(size.max(1), flags);
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation of a buffer, and mapping of a CPU-visible one.
        let made = unsafe {
            self.device.CreateCommittedResource(&heap, heap_flags, &desc, state, None, &mut buffer).and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                if map { b.Map(0, None, Some(&mut data)) } else { Ok(()) }
            })
        };
        match made {
            Ok(()) => {
                let buffer = buffer?;
                let priority = if matches!(heap.Type, D3D12_HEAP_TYPE_DEFAULT | D3D12_HEAP_TYPE_GPU_UPLOAD) {
                    crate::residency::Priority::Elevated
                } else {
                    crate::residency::Priority::Low
                };
                crate::residency::set_resource(&self.device, &buffer, priority);
                Some((buffer, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no {what}");
                None
            }
        }
    }
}

/// The description of a buffer of `width` bytes with `flags`.
pub(crate) fn buffer_desc(width: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// The swap chain's back buffers.
const BUFFERS: u32 = 2;

struct Presenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`Host::execute_late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
}

/// Computes the swap-chain back buffer's end-of-present transitions around
/// `overlay::record`: `(to_overlay, to_present)`, where `to_overlay` moves
/// `back` into `COPY_DEST` only when `overlay_shown` is true, and
/// `to_present` returns `back` to `PRESENT` from `COPY_DEST` (when the
/// overlay ran) or directly from `state` (otherwise).
fn present_back_end_transitions(
    state: D3D12_RESOURCE_STATES,
    overlay_shown: bool,
) -> (
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
) {
    if overlay_shown {
        let to_overlay =
            (state != D3D12_RESOURCE_STATE_COPY_DEST).then_some((state, D3D12_RESOURCE_STATE_COPY_DEST));
        // `overlay::record` expects `back` in `COPY_DEST` and leaves it there.
        let to_present = Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
        (to_overlay, to_present)
    } else {
        let to_present =
            (state != D3D12_RESOURCE_STATE_PRESENT).then_some((state, D3D12_RESOURCE_STATE_PRESENT));
        (None, to_present)
    }
}

fn try_enter_sweep(flag: &std::sync::atomic::AtomicBool) -> Option<SweepGuard<'_>> {
    if flag.swap(true, Ordering::Acquire) {
        None
    } else {
        Some(SweepGuard(flag))
    }
}

struct SweepGuard<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for SweepGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl Host {
    /// Shows `shown`, a title texture's host copy, with
    /// the planes `over` laid over it in their
    /// order (`crate::planes`), at the selected output size or, without an
    /// override, the size of the largest plane. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. `None` if nothing was shown.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[std::sync::Arc<crate::resource::HostTexture>],
    ) -> Option<()> {
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "present: a picture of this format cannot be presented");
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it; a plane of another format is
        // not shown.
        let over: Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)> = over
            .iter()
            .filter_map(|plane| {
                // SAFETY: a live resource.
                let of = unsafe { plane.texture.GetDesc() };
                let viewed = swap_format(of.Format)?;
                Some((&**plane, viewed, of.Width as u32, of.Height))
            })
            .collect();
        let own = (desc.Width as u32, desc.Height);
        let (width, height) = crate::output_mode::for_planes(own, over.iter().map(|p| (p.2, p.3)));
        // The first plane is copied where it has the picture's size;
        // otherwise it is drawn through `planes`.
        let whole = own == (width, height);
        crate::record::sensitive::presented(
            std::iter::once(std::ptr::from_ref(shown) as usize).chain(over.iter().map(|plane| std::ptr::from_ref(plane.0) as usize)),
        );
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        // Frame generation, while it is on (`crate::dlssfg`): the picture
        // is shown by it, behind the frames generated before it.
        if crate::dlss::EXTRAS.load(Ordering::Relaxed) & crate::dlss::EXTRA_FRAMES != 0
            && self.present_generated(&mut presenter, shown, &over, (width, height), format, whole)
        {
            return Some(());
        }
        // The window the swap chain was made for can be destroyed after it
        // (#1325: the title's first window went at frame 3 and another took
        // its place). Presents to a dead window show nothing, so the visible
        // one stayed white: make the swap chain again for the current window.
        if let Some(p) = presenter.as_ref()
            && !window_alive(p.hwnd)
        {
            // As before a resize: nothing of ours still holds a back buffer.
            settle_now();
            // Not the window shown in any more: until a swap chain is made
            // for another, the helpers that read it find none.
            SHOWN_IN.store(0, Ordering::Release);
            *presenter = None;
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING)
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    return None;
                }
            }
        }
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`Host::execute_late`]): a list of its own, one whose last
            // flight has finished or a new one.
            let finished = FINISHED.load(Ordering::Acquire);
            crate::shot::land(finished);
            let slot = p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                let list = self.new_list().ok()?;
                list.close();
                p.ahead.push((list, 0));
                Some(p.ahead.len() - 1)
            });
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.pass(crate::gpuprof::PRESENT);
            let list = copy.own();
            // The card's stamps of the frame for the frame log.
            let stamped = crate::cardtime::begin(list);
            // One interface plane over the picture (every frame below 4K):
            // both in one draw, where the picture was copied (or drawn) first
            // and the plane blended over it.
            let composed = over.len() == 1 && crate::planes::composes(format);
            let whole = whole && !composed;
            let reads = if whole { crate::barriers::ACCESS_COPY_SOURCE } else { crate::barriers::ACCESS_SHADER_RESOURCE };
            let mut read = Vec::new();
            let mut unread = Vec::new();
            crate::barriers::bracket_into(shown, reads, &mut read, &mut unread);
            for plane in &over {
                crate::barriers::bracket_into(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE, &mut read, &mut unread);
            }
            crate::barriers::record_textures7(&copy.list7(), &read);
            // The picture: the first plane, then the others over it.
            let drawn = !whole || !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            if whole {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyResource(&back, texture);
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                let one_draw = composed
                    && crate::planes::record_composite(self, list, &back, [width, height], format, texture, &over[0].0.texture, over[0].1);
                if !one_draw {
                    if !whole {
                        crate::planes::record(self, list, &back, [width, height], format, texture, format, false);
                    }
                    for plane in &over {
                        crate::planes::record(self, list, &back, [width, height], format, &plane.0.texture, plane.1, true);
                    }
                }
            }
            // The picture for a file, before the panels are over it (F11).
            let shot = if slot.is_some() && crate::shot::asked() {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                crate::shot::copy(self, list, &back, format, width, height)
            } else {
                None
            };
            // The performance panel, drawn over the frame (F9).
            if crate::hud::shown() {
                if state != D3D12_RESOURCE_STATE_RENDER_TARGET {
                    to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                }
                crate::hud::output(width, height);
                crate::overlay::record_hud(self, list, &back, format, width, height);
            }
            let overlay_shown = crate::overlay::shown();
            let (to_overlay, to_present) = present_back_end_transitions(state, overlay_shown);
            if let Some((before, after)) = to_overlay {
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            // The layer's panel over the frame, if one shows.
            if overlay_shown {
                crate::overlay::record(self, list, &back, format, width, height);
            }
            crate::barriers::record_textures7(&copy.list7(), &unread);
            if let Some((before, after)) = to_present {
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            if let Some(at) = stamped {
                crate::cardtime::end(list, at);
            }
            copy.close();
            match slot {
                Some(i) => {
                    let textures = std::iter::once(std::ptr::from_ref(shown) as usize)
                        .chain(over.iter().map(|plane| std::ptr::from_ref(plane.0) as usize));
                    p.ahead[i].1 = self.execute_own(copy, textures);
                    if let Some(shot) = shot {
                        crate::shot::sent(shot, p.ahead[i].1);
                    }
                }
                None => self.execute(&[copy]),
            }
            // The frame's last list is sent: its submission ends here, and
            // the present below is its own (`crate::reflex`).
            crate::reflex::submit_end();
            // (Behind every call lined up for the queue, `crate::calls`.)
            crate::calls::drain();
            if let Some(at) = stamped {
                crate::cardtime::sent(at);
            }
            let frame = crate::reflex::present_start();
            let start = crate::cpuprof::now();
            let _ = p.swap_chain.Present(0, DXGI_PRESENT_ALLOW_TEARING);
            crate::cpuprof::presented(start);
            crate::reflex::present_end(frame);
            Some(())
        }
    }

    /// [`Host::present`] with frame generation on: true if it showed the
    /// picture. Where the swap chain is not there yet or is about to be
    /// made again (another window, size or format), frame generation lets
    /// go of it and the plain present makes it.
    #[cold]
    fn present_generated(
        &self,
        presenter: &mut Option<Presenter>,
        shown: &crate::resource::HostTexture,
        over: &[crate::dlssfg::Over],
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        whole: bool,
    ) -> bool {
        let Some(p) = presenter.as_mut().filter(|p| window_alive(p.hwnd) && (p.width, p.height, p.format) == (width, height, format))
        else {
            crate::dlssfg::before_resize();
            return false;
        };
        if !crate::dlssfg::present(self, &p.swap_chain, shown, over, [width, height], format, whole) {
            return false;
        }
        true
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Tearing allowed (named again at every resize), and presents at
            // interval 0 name it: one goes to the screen when it is made, which
            // a screen of variable refresh follows (G-SYNC), and is not held to
            // the fixed refresh.
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING.0 as u32,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queues[crate::queues::GRAPHICS], hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. So DXGI leaves the key alone. On the factory
            // the swap chain names as its parent, which is the one whose
            // association counts.
            let _ = swap_chain
                .GetParent::<IDXGIFactory1>()
                .and_then(|parent| parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
            SHOWN_IN.store(hwnd.0 as usize, Ordering::Release);
            // Borderless full screen, asked of the window thread (PostMessageW)
            // so the render thread never deadlocks its message loop.
            let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(
                Some(hwnd),
                WM_APP_BORDERLESS,
                windows::Win32::Foundation::WPARAM(0),
                windows::Win32::Foundation::LPARAM(0),
            );
            let copy = self.new_list()?;
            copy.close();
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
            })
        }
    }
}

/// A visible top-level window of this process: the one the title made, if
/// it made one.
/// Whether `hwnd` still names a window (`IsWindow`).
fn window_alive(hwnd: HWND) -> bool {
    // SAFETY: `IsWindow` takes any handle and only asks whether it is a window.
    unsafe { IsWindow(Some(hwnd)) }.as_bool()
}

fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        use windows::Win32::UI::WindowsAndMessaging::{GetClientRect, IsIconic};
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            // A window of no size is not the title's: a process started under a
            // pseudoconsole (a terminal's, or a launcher's script) can own a
            // visible 0x0 `PseudoConsoleWindow` above the title's, and a swap
            // chain bound to it shows nothing. A minimized window reports no
            // size too, and may be the title's.
            let mut client = windows::Win32::Foundation::RECT::default();
            let mut sized = || {
                IsIconic(hwnd).as_bool()
                    || (GetClientRect(hwnd, &mut client).is_ok() && client.right > client.left && client.bottom > client.top)
            };
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
                && sized()
            {
                *(found.0 as *mut Option<HWND>) = Some(hwnd);
                return false.into();
            }
        }
        true.into()
    }
    let mut found: Option<HWND> = None;
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found
}

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
    use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(monitor: *mut std::ffi::c_void, kind: u32, x: *mut u32, y: *mut u32) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0, EFFECTIVE, &mut x, &mut y);
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top).then(|| (y, (client.bottom - client.top) as u32))
    }
}

/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let [budget, used] = self.card_memory()?;
        let adapter = self.adapter.as_ref()?;
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: a plain query that fills our structure.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        Some([budget, used, shared.Budget, shared.CurrentUsage])
    }

    /// The budget and the use of the card's own memory alone
    /// ([`Host::video_memory`]'s first two): one query, for the
    /// once-a-frame look (`crate::cardmem`).
    pub(crate) fn card_memory(&self) -> Option<[u64; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: a plain query that fills our structure.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
        }
        Some([own.Budget, own.CurrentUsage])
    }

    /// The graphics, the compute and the copy queue, as the pass profiler
    /// numbers them (`crate::gpuprof`).
    pub(crate) fn card_queues(&self) -> [&ID3D12CommandQueue; 3] {
        [&self.queues[crate::queues::GRAPHICS], &self.queues[crate::queues::COMPUTE], &self.copy_queue]
    }

    /// Ticks per second of the card's timestamps on the graphics queue.
    pub(crate) fn timestamp_frequency(&self) -> Option<u64> {
        // SAFETY: a plain query of our queue.
        unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency() }.ok()
    }

    /// Converts the UMD version returned by DXGI to NVIDIA's public driver version.
    fn nvidia_driver_version_from_umd(umd: u64) -> u32 {
        let build = ((umd >> 16) & 0xffff) as u32;
        let revision = (umd & 0xffff) as u32;
        (build % 10) * 10_000 + revision
    }

    /// NVIDIA display driver version (e.g. `61664` for `616.64`) of the
    /// adapter, via `IDXGIAdapter::CheckInterfaceSupport`.
    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        static VERSION: OnceLock<Option<u32>> = OnceLock::new();
        *VERSION.get_or_init(|| {
            let adapter = self.adapter.as_ref()?;
            // SAFETY: queries the UMD version for IDXGIDevice on this adapter.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()? as u64;
            Some(Self::nvidia_driver_version_from_umd(umd))
        })
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    pub(crate) fn shared_scratch(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(size)
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// committed, so zeroed.
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        self.committed_buffer(heap, size, flags, D3D12_RESOURCE_STATE_COMMON, true, "shared buffer")
    }

    /// A buffer as [`Host::shared_buffer`]'s of `size` bytes (same
    /// description and state, mapped whole) placed at byte `from` (a multiple
    /// of 64 KiB) of `heap`, a heap of the same memory
    /// (`crate::ownedslab`): it takes no memory of its own and shows the
    /// heap's bytes from `from` on. `None` where the host places or maps
    /// none: the caller commits one.
    pub(crate) fn shared_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let desc = buffer_desc(size.max(1), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation in a live heap the CPU maps, and the buffer mapped whole.
        let made = unsafe {
            self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer).and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                b.Map(0, None, Some(&mut data))
            })
        };
        match made {
            Ok(()) if !data.is_null() => buffer.map(|b| (b, data.cast())),
            _ => None,
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// (a GPU upload heap: the owner's card has Resizable BAR). Starts in the
    /// common state.
    pub(crate) fn card_mapped_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(size, false)
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let flags = if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE };
        let what = "buffer in the card's memory that the CPU maps";
        self.committed_buffer(heap, size, flags, D3D12_RESOURCE_STATE_COMMON, true, what)
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        self.committed_buffer(heap, size, flags, D3D12_RESOURCE_STATE_COMMON, false, "unordered-access buffer")
            .map(|(b, _)| b)
    }

    /// [`Host::uav_buffer`] as a piece of a heap of ours that there is
    /// (`crate::heaps::buffer_existing`): placed, with no memory made by the
    /// kernel, and not zeroed (it holds what the buffer before it held), for
    /// a taker that writes every byte before it is read. `None` where no
    /// heap has the piece: no heap is made for it and nothing is committed.
    pub(crate) fn uav_buffer_existing(&self, size: u64) -> Option<ID3D12Resource> {
        match crate::heaps::buffer_existing(
            &self.device,
            crate::heaps::Kind::Card,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            crate::heaps::Existing::Placed(buffer) => Some(buffer),
            crate::heaps::Existing::NoRoom | crate::heaps::Existing::Failed => None,
        }
    }

    /// [`Host::uav_buffer`] whose memory the host need not zero
    /// (`D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`: "committed resources and heaps
    /// are almost always zeroed upon creation", which the flag lets it leave
    /// out), for a buffer whose bytes are written before they are read: its
    /// making writes none of them.
    pub(crate) fn uav_buffer_not_zeroed(&self, size: u64) -> Option<ID3D12Resource> {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let what = "unordered-access buffer";
        self.committed_buffer_in(heap, D3D12_HEAP_FLAG_CREATE_NOT_ZEROED, size, flags, D3D12_RESOURCE_STATE_COMMON, false, what)
            .map(|(b, _)| b)
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = &self.device10;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::residency::set_resource(&self.device, buffer, crate::residency::Priority::Elevated);
                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// [`Host::uav_buffer_in_heap_of`], the heap in the card's memory that the
    /// CPU maps ([`Host::card_mapped_buffer`]) and the buffer mapped: with
    /// its first byte for the CPU, write-combined (to be written, not
    /// read). The buffers placed in the heap from other lines show the same
    /// bytes, as in the other heap.
    pub(crate) fn uav_buffer_in_mapped_heap(&self, size: u64, lead: u64) -> Option<(ID3D12Resource, ID3D12Heap, *mut u8)> {
        let (buffer, heap) = self.uav_buffer_in_heap_of(D3D12_HEAP_TYPE_GPU_UPLOAD, size, lead)?;
        let mut data = std::ptr::null_mut();
        // SAFETY: a buffer of a heap the CPU maps, mapped for the run.
        let mapped = unsafe { buffer.Map(0, None, Some(&mut data)) };
        match mapped {
            Ok(()) if !data.is_null() => Some((buffer, heap, data.cast())),
            _ => {
                tracing::warn!(size, "host buffers: a buffer in the card's memory that the CPU maps could not be mapped");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed at byte `lead` (a multiple of 64 KiB) of a heap of its
    /// own of type `kind`, `lead + size` bytes, running to its end, with the
    /// heap: the buffer's bytes are the heap's, so a further buffer placed in
    /// the heap shows the same bytes from another first byte
    /// ([`Host::uav_buffer_from`]), also one from below the buffer's.
    /// Zeroed, as a committed buffer is: the heap is new and made zeroed.
    fn uav_buffer_in_heap_of(&self, kind: D3D12_HEAP_TYPE, size: u64, lead: u64) -> Option<(ID3D12Resource, ID3D12Heap)> {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: lead.saturating_add(size).max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: kind,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Elevated);
        let buffer = self.uav_buffer_from(&heap, lead, size)?;
        Some((buffer, heap))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap_of`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = buffer_desc(size.max(1), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(_) => None,
        }
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Emits deduplicated per-resource UAV barriers so only the listed buffers
/// flush prior unordered-access writes instead of stalling the whole GPU.
///
/// # Safety
/// Every resource yielded by `resources` must outlive this `ResourceBarrier` call,
/// and `list` must be in the recording state.
unsafe fn scoped_uav_barriers<'a>(
    list: &ID3D12GraphicsCommandList,
    resources: impl IntoIterator<Item = &'a ID3D12Resource>,
) {
    let resources = resources.into_iter();
    let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(resources.size_hint().0);
    for resource in resources {
        let ptr = resource.as_raw();
        // SAFETY: every barrier pushed is a UAV barrier; its resource is
        // read as the pointer it holds.
        let seen = barriers
            .iter()
            .any(|b| unsafe { std::mem::transmute_copy::<_, *mut std::ffi::c_void>(&b.Anonymous.UAV.pResource) } == ptr);
        if !seen {
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    // SAFETY: a borrowed pointer; the barrier never releases it.
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(resource) },
                    }),
                },
            });
        }
    }
    if !barriers.is_empty() {
        // SAFETY: caller guarantees `list` is open and every resource is live.
        unsafe { list.ResourceBarrier(&barriers) };
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("larp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

/// The mouse cursor is not shown over the picture of a window of ours that
/// is in front (the title is played with a pad): true when `message` asked
/// for the cursor there and it was taken away.
pub fn hide_cursor(hwnd: *mut std::ffi::c_void, message: u32, lparam: isize) -> bool {
    // SAFETY: plain queries.
    if message != WM_SETCURSOR
        || lparam as u16 != HTCLIENT as u16
        || hwnd.is_null()
        || unsafe { GetForegroundWindow() }.0 != hwnd
    {
        return false;
    }
    // SAFETY: no cursor is a valid cursor.
    unsafe { SetCursor(None) };
    true
}

fn handle_presenter_window_proc(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    // Suppress keyboard menu activation (Alt / F10) so Windows never stalls
    // the presenter window thread in a modal menu loop (mirroring `lifecycle.rs`).
    if message == WM_SYSCOMMAND && (wparam & 0xFFF0) == SC_KEYMENU as usize {
        return true;
    }
    if window_message(hwnd, message) {
        return true;
    }
    hide_cursor(hwnd, message, lparam)
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if handle_presenter_window_proc(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Private message posted from the render thread to make the shown window
/// borderless over its monitor, on the window's own message-loop thread.
const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), before anything else sees `message`: true if it is the layer's
/// [`WM_APP_BORDERLESS`], which then goes no further.
pub fn window_message(hwnd: *mut std::ffi::c_void, message: u32) -> bool {
    if message == WM_APP_BORDERLESS {
        make_borderless(HWND(hwnd));
        return true;
    }
    false
}

/// Makes `hwnd` a borderless window over the monitor it is on. On the
/// window's thread.
fn make_borderless(hwnd: HWND) {
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        let mut monitor = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor).as_bool() {
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0 as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOP),
            m.left,
            m.top,
            m.right - m.left,
            m.bottom - m.top,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("larp");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("larp"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// Per-texture wave usage tracker for [`Host::mips_send`]: batches disjoint
/// `Op::Upload`/`Op::Copy` transitions into a single `ResourceBarrier` wave
/// and splits a new wave whenever a texture is needed in a different state
/// within the same wave (e.g., `COPY_DEST -> COPY_SOURCE` chained mip copy).
#[derive(Clone, Copy)]
struct MipsWaveSlot {
    wave: u32,
    state: D3D12_RESOURCE_STATES,
}

impl MipsWaveSlot {
    fn new(state: D3D12_RESOURCE_STATES) -> Self {
        Self { wave: 0, state }
    }

    #[inline]
    fn conflicts(&self, wave_gen: u32, needed: D3D12_RESOURCE_STATES) -> bool {
        self.wave == wave_gen && self.state != needed
    }

    #[inline]
    fn mark(&mut self, wave_gen: u32, state: D3D12_RESOURCE_STATES) {
        self.wave = wave_gen;
        self.state = state;
    }
}

