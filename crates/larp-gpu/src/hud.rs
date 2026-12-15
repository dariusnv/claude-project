//! The performance panel over the game (F9, [`key`]): how the frames go,
//! to try settings while playing. It shows with or without the settings
//! menu and takes no input: the title keeps the pad and the keys.
//!
//! Its numbers are the frame log's (`crate::perf`), kept per frame in a
//! ring of the last [`FRAMES`]. The card's time is measured apart: while
//! the panel shows, every host list opened gets a timestamp of the card's
//! at its start and one at its end, which the list resolves itself into a
//! read-back buffer ([`list_opened`], [`list_closing`]); the card's busy
//! time is the union of the spans that came back since the panel was last
//! made, which is a frame or two behind the present. The panel is made
//! again at most every [`EVERY`], on the present's thread, and drawn by the
//! overlay's thread (`crate::overlay::show_hud`). Under the numbers it
//! lists the settings set above the title's own values ([`above`]), whose
//! rows are made when the settings change.
//!
//! Hidden, it costs the load of one flag at each present, at each frame's
//! end and at each host list opened.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;

use crate::overlay::{Band, Panel, Row, Span, Tone};

static SHOWN: AtomicBool = AtomicBool::new(false);
/// Whether F9 was held at the last poll.
static HELD: AtomicBool = AtomicBool::new(false);
/// The title's frame-rate cap as its settings last had it, 0 before.
static CAP: AtomicU32 = AtomicU32::new(0);
/// The size presented last while the panel showed: width above, height
/// below.
static OUTPUT: AtomicU64 = AtomicU64::new(0);

/// Whether the panel shows.
pub(crate) fn shown() -> bool {
    SHOWN.load(Relaxed)
}

/// F9 is `held` or not at a poll of the keyboard: a press shows or hides
/// the panel.
pub fn key(held: bool) {
    if HELD.swap(held, Relaxed) || !held {
        return;
    }
    if shown() {
        SHOWN.store(false, Relaxed);
        crate::overlay::hide_hud();
    } else {
        // Counted afresh from the next frame on.
        *stats() = None;
        SHOWN.store(true, Relaxed);
    }
}

/// The title's frame-rate cap as its settings now have it (`larp_hle`'s
/// settings, at each of the title's applies).
pub fn frame_cap(fps: u32) {
    CAP.store(fps, Relaxed);
    crate::frame::host_rate(fps);
}

/// The rows of the list under the panel's numbers: the settings the owner
/// runs above the title's own values ([`above`]).
static ABOVE: Mutex<Vec<Row>> = Mutex::new(Vec::new());

/// The settings now set above the title's own values, each its name and
/// its value (`larp_hle`'s settings, at each change): made into the rows
/// of the list under the panel's numbers, one a setting, the values in a
/// column, under a header; none for an empty list.
pub fn above(list: &[(String, String)]) {
    let at = list.iter().map(|(name, _)| name.chars().count()).max().unwrap_or(0) as u16 + 1;
    let mut rows = Vec::with_capacity(list.len() + 1);
    if !list.is_empty() {
        let header = match crate::console::current() {
            crate::console::Console::SeriesX => "ABOVE SERIES X",
            crate::console::Console::SeriesS => "ABOVE SERIES S",
        };
        rows.push(Line::new().put(header, Tone::Dim).row());
    }
    for (name, value) in list {
        let span = |column, text: &String, tone| Span { column, text: text.clone(), tone };
        rows.push(Row { band: Band::Plain, spans: vec![span(0, name, Tone::Dim), span(at, value, Tone::Value)] });
    }
    *ABOVE.lock().unwrap_or_else(|e| e.into_inner()) = rows;
}

/// The present's output size while the panel shows.
pub(crate) fn output(width: u32, height: u32) {
    OUTPUT.store(u64::from(width) << 32 | u64::from(height), Relaxed);
}

/// A frame's numbers (`crate::perf`): times in ms.
#[derive(Clone, Copy, Default)]
pub(crate) struct Sample {
    pub(crate) frame: f32,
    pub(crate) pace: f32,
    pub(crate) busy: f32,
    pub(crate) cpu: f32,
    pub(crate) layer: f32,
    pub(crate) draws: u32,
    pub(crate) dispatches: u32,
    pub(crate) translations: u32,
}

/// Frames kept: five seconds at up to 200 a second.
const FRAMES: usize = 1024;
/// How often the panel is made again, at most.
const EVERY: Duration = Duration::from_millis(250);
/// How often the card's memory is asked for, at most.
const MEMORY_EVERY: Duration = Duration::from_millis(500);
/// Frames in the graph, its top (30 a second) and its marks (60 and 48 a
/// second), in ms.
const GRAPH: usize = 120;
const GRAPH_TOP: f32 = 1000.0 / 30.0;
const MARKS: [(f32, [u8; 3]); 2] = [(1000.0 / 60.0, [150, 210, 160]), (1000.0 / 48.0, [220, 196, 110])];
const COLUMNS: u16 = 50;

struct Stats {
    began: Instant,
    /// Each frame's end in seconds from `began`, and its numbers; the
    /// newest just before `at`.
    ring: Vec<(f64, Sample)>,
    at: usize,
    filled: usize,
    /// When the panel was made last, and the frames since.
    made: Option<Instant>,
    frames: u32,
    /// The card's memory (`Host::video_memory`) and when it was asked.
    memory: Option<[u64; 4]>,
    asked: Option<Instant>,
    /// Room for the frame times of the last five seconds, sorted, and for
    /// the card's spans: kept so that nothing is allocated to make a panel
    /// but its text.
    sorted: Vec<f32>,
    spans: Vec<(u64, u64)>,
    /// The spans that came back first after a show are from before it.
    stale: bool,
}

impl Stats {
    fn new(now: Instant) -> Stats {
        Stats {
            began: now,
            ring: vec![(0.0, Sample::default()); FRAMES],
            at: 0,
            filled: 0,
            made: None,
            frames: 0,
            memory: None,
            asked: None,
            sorted: Vec::with_capacity(FRAMES),
            spans: Vec::with_capacity(PAIRS as usize),
            stale: true,
        }
    }

    /// The `k`th frame back, 0 the newest.
    fn back(&self, k: usize) -> (f64, Sample) {
        self.ring[(self.at + FRAMES - 1 - k) % FRAMES]
    }
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

fn stats() -> std::sync::MutexGuard<'static, Option<Stats>> {
    STATS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A frame ended at `now` (`crate::perf::frame`, while the panel shows).
pub(crate) fn frame(now: Instant, sample: Sample) {
    let mut guard = stats();
    let st = guard.get_or_insert_with(|| Stats::new(now));
    st.ring[st.at] = ((now - st.began).as_secs_f64(), sample);
    st.at = (st.at + 1) % FRAMES;
    st.filled = (st.filled + 1).min(FRAMES);
    st.frames += 1;
    if st.made.is_some_and(|made| now - made < EVERY) {
        return;
    }
    let panel = make(st, now);
    st.made = Some(now);
    st.frames = 0;
    drop(guard);
    if shown() {
        crate::overlay::show_hud(panel);
    }
}

/// A row of spans laid one after the other.
struct Line(Vec<Span>, u16);

impl Line {
    fn new() -> Line {
        Line(Vec::new(), 0)
    }

    fn put(mut self, text: impl Into<String>, tone: Tone) -> Line {
        let text = text.into();
        let column = self.1;
        self.1 += text.chars().count() as u16;
        self.0.push(Span { column, text, tone });
        self
    }

    fn row(self) -> Row {
        Row { band: Band::Plain, spans: self.0 }
    }
}

/// The value at fraction `p` of `sorted`.
fn percentile(sorted: &[f32], p: f64) -> f32 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// The DLSS mode of render scale `scale`.
fn mode(scale: f32) -> String {
    const MODES: [(f32, &str); 6] = [
        (1.0, "DLAA"),
        (0.77, "DLSS Ultra Quality"),
        (2.0 / 3.0, "DLSS Quality"),
        (0.58, "DLSS Balanced"),
        (0.5, "DLSS Performance"),
        (1.0 / 3.0, "DLSS Ultra Perf"),
    ];
    match MODES.iter().find(|m| (m.0 - scale).abs() < 0.005) {
        Some(m) => m.1.to_owned(),
        None => format!("DLSS x{scale:.2}"),
    }
}

fn make(st: &mut Stats, now: Instant) -> Panel {
    let newest = st.back(0).0;
    // The last half second: rates and per-frame means.
    let (mut n, mut frame, mut pace, mut busy, mut cpu, mut layer) = (0u32, 0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut draws, mut dispatches, mut translated) = (0u64, 0u64, 0u64);
    let (mut worst, mut long) = (0f32, 0u32);
    st.sorted.clear();
    for k in 0..st.filled {
        let (end, s) = st.back(k);
        let age = newest - end;
        if age > 5.0 {
            break;
        }
        st.sorted.push(s.frame);
        worst = worst.max(s.frame);
        long += u32::from(s.frame > 25.0);
        if age <= 1.0 {
            translated += u64::from(s.translations);
        }
        if age <= 0.5 {
            n += 1;
            frame += f64::from(s.frame);
            pace += f64::from(s.pace);
            busy += f64::from(s.busy);
            cpu += f64::from(s.cpu);
            layer += f64::from(s.layer);
            draws += u64::from(s.draws);
            dispatches += u64::from(s.dispatches);
        }
    }
    let per = f64::from(n.max(1));
    let fps = if frame > 0.0 { f64::from(n) * 1e3 / frame } else { 0.0 };
    st.sorted.sort_unstable_by(f32::total_cmp);
    let low = |p: f64| if st.sorted.is_empty() { 0.0 } else { 1e3 / percentile(&st.sorted, p) };
    let (low1, low01) = (low(0.99), low(0.999));
    // The card's busy time over the spans that came back since the last
    // panel, per frame presented meanwhile and as a share of the time.
    let since = st.made.map(|made| (now - made).as_secs_f64());
    let gpu = busy_seconds(&mut st.spans).zip(since).filter(|_| st.frames > 0);
    let gpu = if std::mem::take(&mut st.stale) { None } else { gpu };
    let gpu = gpu.map(|(busy, since)| (busy * 1e3 / f64::from(st.frames), (busy / since).min(1.0)));
    if st.asked.is_none_or(|asked| now - asked >= MEMORY_EVERY) {
        st.asked = Some(now);
        st.memory = crate::host::host().and_then(|host| host.video_memory());
    }
    let (pace, busy) = (pace / per, busy / per);
    let bound = match gpu {
        Some((_, share)) if share >= 0.9 => "GPU",
        _ if pace >= 1.0 => "cap",
        _ => "CPU",
    };
    let mark = |what: &str| if bound == what { Tone::Changed } else { Tone::Value };
    let (v, d) = (Tone::Value, Tone::Dim);
    let mut rows = vec![
        Line::new()
            .put(format!("{fps:.1}"), v)
            .put(" fps  ", d)
            .put(format!("{:.2}", frame / per), v)
            .put(" ms  1% low ", d)
            .put(format!("{low1:.1}"), v)
            .put("  0.1% low ", d)
            .put(format!("{low01:.1}"), v)
            .row(),
        Line::new()
            .put("worst ", d)
            .put(format!("{worst:.1}"), v)
            .put(" ms  >25ms ", d)
            .put(long.to_string(), if long > 0 { Tone::Changed } else { v })
            .put("  pace ", d)
            .put(format!("{pace:.1}"), mark("cap"))
            .put(" ms  shaders ", d)
            .put(translated.to_string(), if translated > 0 { Tone::Changed } else { v })
            .put("/s", d)
            .row(),
        Line::new()
            .put("CPU ", d)
            .put(format!("{busy:.1}"), mark("CPU"))
            .put(" ms  layer ", d)
            .put(format!("{:.1}", layer / per), v)
            .put("  all threads ", d)
            .put(format!("{:.1}", cpu / per), v)
            .put(" ms", d)
            .row(),
    ];
    let line = Line::new().put("GPU ", d);
    let line = match gpu {
        Some((ms, share)) => {
            line.put(format!("{ms:.1}"), mark("GPU")).put(" ms  ", d).put(format!("{:.0}%", share * 100.0), v).put(" busy", d)
        }
        None => line.put("-", d),
    };
    rows.push(line.put("  bound ", d).put(bound, Tone::Changed).put("  Reflex ", d).put(crate::reflex::asked_name(), v).row());
    let output = OUTPUT.load(Relaxed);
    let (ow, oh) = ((output >> 32) as i32, output as u32 as i32);
    let line = match crate::dlss::answered(ow, oh) {
        Some(((rw, rh), scale)) => Line::new()
            .put(format!("{rw}x{rh}"), v)
            .put(" > ", d)
            .put(format!("{ow}x{oh}"), v)
            .put("  ", d)
            .put(mode(scale), v),
        None => Line::new().put(format!("{ow}x{oh}"), v).put("  title's upscaler", d),
    };
    let cap = CAP.load(Relaxed);
    rows.push(line.put("  cap ", d).put(if cap == 0 { "-".to_owned() } else { cap.to_string() }, v).row());
    let gb = |bytes: u64| bytes as f64 / f64::from(1u32 << 30);
    let line = match st.memory {
        Some([budget, used, ..]) => Line::new()
            .put("VRAM ", d)
            .put(format!("{:.1}", gb(used)), if used > budget { Tone::Changed } else { v })
            .put(" / ", d)
            .put(format!("{:.1}", gb(budget)), v)
            .put(" GiB", d),
        None => Line::new().put("VRAM -", d),
    };
    rows.push(
        line.put("  draws ", d)
            .put((draws / u64::from(n.max(1))).to_string(), v)
            .put("  disp ", d)
            .put((dispatches / u64::from(n.max(1))).to_string(), v)
            .row(),
    );
    // The crowd and traffic density applied, when not the title's own.
    let density = crate::density::now();
    if density.iter().any(|&scale| scale != 1.0) {
        let mut line = Line::new().put("density", d);
        for (scale, what) in density.into_iter().zip(["  crowd ", "  traffic "]) {
            line = line.put(what, d).put(format!("{:.0}%", scale * 100.0), if scale != 1.0 { Tone::Changed } else { v });
        }
        rows.push(line.row());
    }
    // The graph: the last frames, the oldest on the left.
    let part = |ms: f32| ((ms / GRAPH_TOP).clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let bars = (0..GRAPH)
        .rev()
        .map(|k| {
            if k >= st.filled {
                return (0, [0; 3]);
            }
            let ms = st.back(k).1.frame;
            let colour = match ms {
                ms if ms <= 17.0 => [110, 200, 130],
                ms if ms <= 21.0 => [220, 196, 90],
                ms if ms <= 25.0 => [236, 150, 70],
                _ => [236, 90, 80],
            };
            (part(ms), colour)
        })
        .collect();
    let marks = MARKS.iter().map(|&(ms, colour)| (part(ms), colour)).collect();
    rows.push(Row { band: Band::Graph { bars, marks, high: 36 }, spans: Vec::new() });
    rows.extend(ABOVE.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned());
    Panel { columns: COLUMNS, rows }
}

/// No pair of timestamps.
pub(crate) const NO_STAMP: u32 = u32::MAX;
/// Pairs of timestamps in the ring the host lists take theirs from.
const PAIRS: u32 = 16384;

/// The card's timestamps of the host lists: a heap of [`PAIRS`] pairs, the
/// read-back buffer the lists resolve them into (mapped), and the
/// timestamps' ticks per second.
struct Stamps {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    data: usize,
    frequency: u64,
}

// SAFETY: D3D12 objects are free-threaded; `data` is the mapped buffer's
// address, read and cleared only on the present's thread.
unsafe impl Send for Stamps {}
// SAFETY: as above.
unsafe impl Sync for Stamps {}

static STAMPS: OnceLock<Option<Stamps>> = OnceLock::new();
static NEXT: AtomicU32 = AtomicU32::new(0);

fn make_stamps() -> Option<Stamps> {
    let host = crate::host::host()?;
    let device = &host.device;
    let frequency = host.timestamp_frequency()?;
    let mut heap: Option<ID3D12QueryHeap> = None;
    let mut back: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
    let desc = crate::host::buffer_desc(u64::from(PAIRS) * 16, D3D12_RESOURCE_FLAG_NONE);
    // SAFETY: plain object creation; the read-back buffer stays mapped.
    unsafe {
        device
            .CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2 * PAIRS, NodeMask: 0 },
                &mut heap,
            )
            .and_then(|()| {
                device.CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back)
            })
            .and_then(|()| back.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut data)))
            .ok()?;
        // Zero is a pair not come back yet.
        std::ptr::write_bytes(data.cast::<u8>(), 0, PAIRS as usize * 16);
    }
    Some(Stamps { heap: heap?, back: back?, data: data as usize, frequency })
}

/// A host list was opened while the panel shows: the card's timestamp at
/// its start goes into it; the pair it takes, or [`NO_STAMP`].
pub(crate) fn list_opened(list: &ID3D12GraphicsCommandList) -> u32 {
    let Some(s) = STAMPS.get_or_init(make_stamps) else { return NO_STAMP };
    let slot = NEXT.fetch_add(1, Relaxed) % PAIRS;
    // SAFETY: an open list; a query of our heap.
    unsafe { list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot) };
    slot
}

/// A host list that took pair `slot` ([`list_opened`]) is about to close:
/// the card's timestamp at its end, and both resolved into the read-back
/// buffer.
pub(crate) fn list_closing(list: &ID3D12GraphicsCommandList, slot: u32) {
    let Some(Some(s)) = STAMPS.get() else { return };
    // SAFETY: an open list; queries of our heap, the first written earlier
    // in the same list; the buffer is in the copy destination's state for
    // good (a read-back one) and has room for every pair.
    unsafe {
        list.EndQuery(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot + 1);
        list.ResolveQueryData(&s.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot, 2, &s.back, u64::from(slot) * 16);
    }
}

/// The card's busy time, in seconds, over the pairs that came back since
/// the last call (each is cleared once read): the union of their spans, so
/// that lists that ran at the same time on the two queues count once.
fn busy_seconds(spans: &mut Vec<(u64, u64)>) -> Option<f64> {
    let s = STAMPS.get()?.as_ref()?;
    spans.clear();
    let data = s.data as *mut u64;
    for i in (0..2 * PAIRS as usize).step_by(2) {
        // SAFETY: inside the mapped buffer; the card writes a pair only by
        // a list's resolve, and a pair read whole is cleared once.
        unsafe {
            let (begin, end) = (data.add(i).read_volatile(), data.add(i + 1).read_volatile());
            if begin != 0 && end != 0 {
                if end > begin {
                    spans.push((begin, end));
                }
                data.add(i).write_volatile(0);
                data.add(i + 1).write_volatile(0);
            }
        }
    }
    spans.sort_unstable_by_key(|span| span.0);
    let (mut ticks, mut open) = (0u64, None::<(u64, u64)>);
    for &(begin, end) in spans.iter() {
        open = match open {
            Some((from, to)) if begin <= to => Some((from, to.max(end))),
            Some((from, to)) => {
                ticks += to - from;
                Some((begin, end))
            }
            None => Some((begin, end)),
        };
    }
    if let Some((from, to)) = open {
        ticks += to - from;
    }
    Some(ticks as f64 / s.frequency as f64)
}
