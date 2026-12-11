//! Diagnostics: our calls into the system's virtual-memory functions (the
//! write watch, protection changes, queries, reads and writes of our own
//! process) and the phases of a submission they are made in.
//!
//! Under Wine every one of these calls takes the process's one lock over
//! its memory map, which the title's changes of mapping hold across their
//! wineserver requests (2,400 changes a frame while the world streams, 1.9 s
//! a frame "under way" in one run). A call that walks a handful of pages
//! then waits a millisecond or more. What a submission costs is then the
//! number of such calls rather than the bytes copied: in that run the process ran
//! 1.5 s of processor time in a 3.6 s frame. These counters say how much of
//! each phase of a submission is spent in those calls, and how many there
//! are, so that what an engine hook would spare can be counted in calls.
//!
//! Without the `diagnostics` feature [`timed`] is the call alone and the
//! phases are nothing.

/// The calls counted.
#[derive(Clone, Copy)]
pub(crate) enum Vm {
    /// `GetWriteWatch` that answered (with or without reset).
    Watch,
    /// `GetWriteWatch` that failed: the range is not write-watched memory
    /// of one reservation (a view, or across reservations).
    WatchFailed,
    /// `VirtualProtect` (guarding, opening).
    Protect,
    /// `VirtualQuery`.
    Query,
    /// `ReadProcessMemory` of our own process.
    Read,
    /// `NtWriteVirtualMemory` / `WriteProcessMemory`.
    Write,
    /// The runtime's changes of mapping (`larp-hle` xmem): mapping a view
    /// into a placeholder (the split before it is [`Vm::Split`]).
    Map,
    /// Taking a view away (back to a placeholder).
    Unmap,
    /// Splitting a placeholder around the range of a view about to be
    /// mapped, that succeeded.
    Split,
    /// A split that failed: the range was one placeholder already, or lay
    /// over several.
    SplitFailed,
    /// A read of title memory in place (`crate::safecopy`): no call into
    /// the system, counted beside the kernel's reads it spares.
    ReadInPlace,
}

/// Where a call is made: the phase of a submission on the submitting
/// thread, or anything else.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    /// A submission before its preparing: flights settled, the sweep, slots
    /// made.
    Begin,
    /// The one write-watch asking for the submission (`crate::watch::ask_once`).
    AskOnce,
    /// The lists' deferred steps and the refreshes of host copies (what is
    /// not counted under the phases below).
    Refresh,
    /// Snapshots of ranges shaders may write.
    Snapshot,
    /// Sending changed ranges of card copies up, and settles for it.
    CardBefore,
    /// Waiting for the card.
    Card,
    /// Copying back what shaders wrote, read backs, writes at the bottom of
    /// the pipe.
    Back,
    /// The pass over the view heap's buffers and textures for shaders that
    /// pick them by index (`draw::State::heap_buffers`), on a thread that
    /// records the frame.
    HeapPass,
    /// A submission waiting for the relay thread to land what is in the
    /// air (every settle).
    RelayWait,
    /// The relay thread landing flights: copy-back, read backs,
    /// bottom-of-pipe writes.
    RelayLand,
    /// Inside [`Phase::Refresh`]: the refresh of one copy before ranges of
    /// it are declared written by shaders (`Batch::flush_one` at a
    /// `Step::GpuWrite`), on the submitting thread.
    RefreshOne,
    /// Inside [`Phase::Refresh`]: flushes of fewer than four copies' refreshes
    /// on the submitting
    /// thread, with their write-watch asking.
    RefreshSmall,
    /// Inside [`Phase::Refresh`]: flushes spread over the kept threads (wall
    /// time; the calls are the submitting thread's own jobs), with their
    /// write-watch asking.
    RefreshWide,
    /// Inside [`Phase::Refresh`]: steps of ours (`Step::Run`, `Step::Host`,
    /// `Step::HostRead`), the title's buffer copies and fills done on the
    /// CPU.
    Steps,
    /// Inside [`Phase::Snapshot`]: ranges declared written by shaders
    /// (`Shadow::writing`), as the lists' steps come; [`Phase::Snapshot`]
    /// is then the taking of the snapshots alone.
    Declare,
}

/// `f`, a call of kind `kind(&result)`, timed and counted in the thread's
/// phase.
#[inline]
pub(crate) fn timed<T>(f: impl FnOnce() -> T, kind: impl FnOnce(&T) -> Vm) -> T {
    let _ = kind;
    f()
}

/// The phase entered by [`enter`]; the one before it again when dropped.
pub(crate) struct Entered();

/// The submitting thread enters phase `p` until the result is dropped.
#[inline]
pub(crate) fn enter(p: Phase) -> Entered {
    let _ = p;
    Entered()
}

/// The submitting thread goes on to phase `p` (in place of the one it is in).
#[inline]
pub(crate) fn set(p: Phase) {
    let _ = p;
}

impl Drop for Entered {
    fn drop(&mut self) {
    }
}

