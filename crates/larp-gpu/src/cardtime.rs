//! The card's side of each frame for the frame log (`crate::perf`), with
//! the profiler off: whether the card or the processor held a stretch back.
//!
//! The present's list (`Host::present`, the frame's last list on the
//! graphics queue) takes two timestamps of the card's: one at its start,
//! which the card writes once all the work sent before it has finished
//! (Microsoft's "Timing (Direct3D 12 Graphics)"), and one at its end. The
//! performance counter is read when the list has gone to its queue. Per
//! frame that is two queries and their resolve in a list the layer records
//! anyway, two stores and one read of the counter; nothing else runs on the
//! title's or the layer's threads. The frame log's thread reads them back
//! (they come a few frames later) and ties the card's clock to the
//! performance counter once a second (`GetClockCalibration`).
//!
//! From them, per frame ([`Card`]):
//! - `gpu_ms`: from the end of the last frame's present list to this one's,
//!   the card's time for the frame where it was never idle;
//! - `gpu_lag_ms`: how long after its list was sent the card came to the
//!   present: the work of the frame the card still had to do once the
//!   processor was done with it. Near 0 the card waited for the processor;
//!   large, the card was the limit.
//!
//! The frames frame generation presents (`crate::dlssfg`) take no stamps:
//! their columns are empty.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;

/// Frames whose stamps are kept: the frame log's thread, below every other,
/// can come to a frame's row seconds after it.
const RING: u64 = 1024;

struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The read-back buffer, mapped: per frame of the ring its two stamps.
    data: usize,
    queue: ID3D12CommandQueue,
    /// The card's timestamps' and the performance counter's ticks per second.
    card_hz: u64,
    counter_hz: u64,
    /// Per place in the ring: the frame that took it, and the performance
    /// counter when its list went to the queue (0: not yet).
    frame: Box<[AtomicU64]>,
    sent: Box<[AtomicU64]>,
}

// SAFETY: D3D12 objects are free-threaded; `data` is the mapped buffer: a
// frame's two slots are zeroed by the present that takes them and read by
// the frame log's thread.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();

fn make() -> Option<Stamps> {
    use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
    let host = crate::host::host()?;
    let queue = host.card_queues()[0].clone();
    let card_hz = host.timestamp_frequency().filter(|&hz| hz != 0)?;
    let mut counter_hz = 0i64;
    // SAFETY: a number to fill.
    unsafe { QueryPerformanceFrequency(&mut counter_hz) };
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = crate::host::buffer_desc(RING * 16, D3D12_RESOURCE_FLAG_NONE);
    let queries = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: RING as u32 * 2, NodeMask: 0 };
    // SAFETY: plain object creation; the read-back buffer stays mapped.
    unsafe {
        host.device
            .CreateQueryHeap(&queries, &mut heap)
            .and_then(|()| {
                host.device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            })
            .and_then(|()| back.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
            .ok()?;
    }
    Some(Stamps {
        heap: heap?,
        back: back?,
        data: data as usize,
        queue,
        card_hz,
        counter_hz: counter_hz as u64,
        frame: (0..RING).map(|_| AtomicU64::new(u64::MAX)).collect(),
        sent: (0..RING).map(|_| AtomicU64::new(0)).collect(),
    })
}

fn counter() -> u64 {
    let mut now = 0i64;
    // SAFETY: a number to fill.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now) };
    now as u64
}

/// At the start of the present's list: the first stamp of the frame that
/// ends now. Its place in the ring.
pub(crate) fn begin(list: &ID3D12GraphicsCommandList) -> Option<usize> {
    let s = STAMPS.get_or_init(make).as_ref()?;
    let frame = crate::prof::frame_now();
    let at = (frame % RING) as usize;
    s.sent[at].store(0, Relaxed);
    // SAFETY: the place's two slots, inside the mapped buffer; the card
    // wrote them RING frames ago.
    unsafe { std::ptr::write_bytes((s.data as *mut u64).add(at * 2), 0, 2) };
    s.frame[at].store(frame, Relaxed);
    // SAFETY: an open list; a query of our heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32 * 2) };
    Some(at)
}

/// At the end of the present's list: the second stamp, and both resolved.
pub(crate) fn end(list: &ID3D12GraphicsCommandList, at: usize) {
    let Some(Some(s)) = STAMPS.get() else { return };
    // SAFETY: an open list; queries of our heap, the first written earlier
    // in it; the buffer is in the copy destination's state for good (a
    // read-back one) and has room for every place.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32 * 2 + 1);
        list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, at as u32 * 2, 2, &s.back, at as u64 * 16);
    }
}

/// The present's list has gone to its queue.
pub(crate) fn sent(at: usize) {
    if let Some(Some(s)) = STAMPS.get() {
        s.sent[at].store(counter(), Relaxed);
    }
}

/// A frame's figures, ms.
#[derive(Clone, Copy)]
pub(crate) struct Card {
    pub(crate) gpu: f64,
    pub(crate) lag: f64,
}

/// What the frame log's thread knows of the card's clock and of the frame
/// before.
pub(crate) struct Reader {
    /// The card's timestamp and the performance counter at one moment, and
    /// when that was asked (the performance counter).
    calibration: Option<(u64, u64)>,
    calibrated: u64,
    /// The last frame read, and its present list's end.
    last: Option<(u64, u64)>,
}

/// What [`Reader::read`] found of a frame.
pub(crate) enum Read {
    /// Its stamps are not back yet.
    Waiting,
    /// It took none, or its place in the ring was taken again.
    None,
    Card(Option<Card>),
}

impl Reader {
    pub(crate) fn new() -> Self {
        Reader { calibration: None, calibrated: 0, last: None }
    }

    /// Frame `index`'s figures; `gpu_ms` needs the frame before it read too.
    pub(crate) fn read(&mut self, index: u64) -> Read {
        let Some(Some(s)) = STAMPS.get() else { return Read::None };
        let at = (index % RING) as usize;
        if s.frame[at].load(Relaxed) != index {
            return Read::None;
        }
        // SAFETY: the place's slots in the mapped buffer; the card writes
        // each whole.
        let [start, end] = unsafe { [0, 1].map(|i| std::ptr::read_volatile((s.data as *const u64).add(at * 2 + i))) };
        let sent = s.sent[at].load(Relaxed);
        if start == 0 || end == 0 || sent == 0 {
            return Read::Waiting;
        }
        let now = counter();
        if self.calibration.is_none() || now.saturating_sub(self.calibrated) >= s.counter_hz {
            let (mut card, mut cpu) = (0, 0);
            // SAFETY: a plain query of our queue.
            if unsafe { s.queue.GetClockCalibration(&mut card, &mut cpu) }.is_ok() {
                self.calibration = Some((card, cpu));
                self.calibrated = now;
            }
        }
        let last = self.last.replace((index, end));
        let Some((card, cpu)) = self.calibration else { return Read::Card(None) };
        let card_ms = |ticks: f64| ticks * 1e3 / s.card_hz as f64;
        // The present list's start on the performance counter's clock.
        let started = cpu as f64 + (start as f64 - card as f64) * s.counter_hz as f64 / s.card_hz as f64;
        let lag = ((started - sent as f64) * 1e3 / s.counter_hz as f64).max(0.0);
        let gpu = match last {
            Some((before, then)) if before + 1 == index && end > then => card_ms((end - then) as f64),
            _ => return Read::Card(Some(Card { gpu: f64::NAN, lag })),
        };
        Read::Card(Some(Card { gpu, lag }))
    }
}
