//! The frame log: what each frame of a session cost, to measure a build in
//! play. Per frame (present to present): its time; how long the title slept
//! on its frame clock before presenting (`pace`, the headroom under the
//! frame-rate cap, so `busy` = frame - pace); the process's CPU time over all
//! its threads (its cycles, at the rate the time-stamp counter ran over the
//! frame: the process times Windows keeps move in 15.6 ms steps); and the
//! layer's own CPU time by kind of work ([`Work`]), summed over the threads
//! that did it, each timer's time without that of the timers that ran inside
//! it; with the frame's counts ([`Count`]); last the card's time for the
//! frame and how far it was behind (`gpu_ms`, `gpu_lag_ms`:
//! `crate::cardtime`), a row waiting up to [`HOLD`] rows for them.
//!
//! One CSV row per frame goes to `perf-<date>-<time>.csv` in the folder
//! [`start`] is given (the launcher's `logs\`). Every 10 seconds a line sums
//! up that stretch, and every minute another the session so far: frame rate,
//! 1% low (the rate of the 99th percentile frame time) and 0.1% low.
//!
//! Timers read the time-stamp counter, the cheapest clock, whose ticks are
//! turned into time at the rate it ran over the frame. A thread keeps its
//! own sums and adds them to the shared ones at most every [`FLUSH`] ticks,
//! so a little of one frame's work can fall in the next. A thread of ours,
//! below all others, writes the file and the summaries: its numbers with
//! three decimals at most and no zeros at their end, into a buffer written
//! out every [`WRITE_EVERY`] and when the process ends ([`end`]), so that
//! the log takes little of the disk the title streams from.

use std::cell::Cell;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

pub use crate::persecond::{Flow, Place, asks_for_place, disk_read, flow, place};
pub(crate) use crate::persecond::pipeline;

/// What the layer spends its time on.
#[derive(Clone, Copy)]
pub(crate) enum Work {
    /// Draws and dispatches (mesh and indirect ones too): their translation
    /// onto the host list.
    Draw,
    /// The other recorded commands, which set what draws use, and DLSS.
    State,
    /// Copies, barriers, clears, resolves and discards.
    Copy,
    /// Closing and resetting lists.
    List,
    /// `ExecuteCommandLists`.
    Submit,
    /// The present, with the held submissions it runs and the host's
    /// `Present` (which waits when the card is behind).
    Present,
    /// A title thread waiting for a pipeline to be compiled.
    Stall,
    /// Translating a shader that was not in the cache, on any thread.
    Translate,
    /// A submission or a present waiting for the card: for the flights in
    /// the air to land, or for a submission that is waited for to finish.
    /// Not part of `submit` or `present`, inside which it runs.
    Wait,
    /// The title sleeping on its frame clock: not the layer's work.
    Pace,
}
pub(crate) const WORKS: usize = 10;
/// The layer's kinds of work in the order of the file's columns.
const LAYER: [(Work, &str); 9] = [
    (Work::Draw, "draw"),
    (Work::State, "state"),
    (Work::Copy, "copy"),
    (Work::List, "list"),
    (Work::Submit, "submit"),
    (Work::Present, "present"),
    (Work::Stall, "stall"),
    (Work::Translate, "translate"),
    (Work::Wait, "wait"),
];

/// What is counted per frame. The rare ones, from `Stalls` on, are given
/// over the whole stretch in the 10 s lines.
#[derive(Clone, Copy)]
pub(crate) enum Count {
    /// Draws, mesh dispatches among them.
    Draws,
    Dispatches,
    /// `ExecuteIndirect` calls.
    Indirect,
    /// Lists closed.
    Lists,
    /// `ExecuteCommandLists` calls.
    Submits,
    /// Waits for a pipeline.
    Stalls,
    Translations,
}
const COUNTED_NAMES: [&str; 7] = ["draws", "dispatches", "indirect", "lists", "submits", "stalls", "translations"];

/// How often a thread adds its sums to the shared ones, at most, in ticks
/// of the time-stamp counter (1 to 4 ms at its 1 to 4 GHz).
const FLUSH: u64 = 1 << 22;

struct Local {
    ticks: [Cell<u64>; WORKS],
    counts: [Cell<u64>; COUNTED_NAMES.len()],
    /// Ticks of the timers that ended inside the one running on this thread.
    nested: Cell<u64>,
    flushed: Cell<u64>,
}

thread_local! {
    static LOCAL: Local = const {
        Local {
            ticks: [const { Cell::new(0) }; WORKS],
            counts: [const { Cell::new(0) }; COUNTED_NAMES.len()],
            nested: Cell::new(0),
            flushed: Cell::new(0),
        }
    };
}

static TICKS: [AtomicU64; WORKS] = [const { AtomicU64::new(0) }; WORKS];
static COUNTED: [AtomicU64; COUNTED_NAMES.len()] = [const { AtomicU64::new(0) }; COUNTED_NAMES.len()];

/// Times one piece of work until it is dropped.
pub(crate) struct Timer {
    work: Work,
    start: u64,
    /// The nested ticks of the timer this one runs inside.
    outer: u64,
}

pub(crate) fn time(work: Work) -> Timer {
    let outer = LOCAL.with(|l| l.nested.replace(0));
    let start = ticks();
    crate::prof::open(work as usize, start);
    Timer { work, start, outer }
}

/// The time-stamp counter.
pub(crate) fn ticks() -> u64 {
    // SAFETY: reads the time-stamp counter, which every x86-64 has.
    unsafe { std::arch::x86_64::_rdtsc() }
}

/// Counts one `what` and times its work.
pub(crate) fn timed(work: Work, what: Count) -> Timer {
    let outer = LOCAL.with(|l| {
        add(&l.counts[what as usize], 1);
        l.nested.replace(0)
    });
    let start = ticks();
    crate::prof::open(work as usize, start);
    Timer { work, start, outer }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let now = ticks();
        let spent = now.saturating_sub(self.start);
        crate::prof::close(self.work as usize, self.start, now);
        LOCAL.with(|l| {
            add(&l.ticks[self.work as usize], spent.saturating_sub(l.nested.get()));
            l.nested.set(self.outer + spent);
            if now.saturating_sub(l.flushed.get()) >= FLUSH {
                flush(l, now);
            }
        });
    }
}

fn add(cell: &Cell<u64>, n: u64) {
    cell.set(cell.get() + n);
}

fn flush(l: &Local, now: u64) {
    l.flushed.set(now);
    for (mine, shared) in l.ticks.iter().zip(&TICKS).chain(l.counts.iter().zip(&COUNTED)) {
        let n = mine.take();
        if n != 0 {
            shared.fetch_add(n, Relaxed);
        }
    }
}

struct Row {
    /// The frame's number and the time-stamp counter at its end, for the
    /// spike profiler (`crate::prof`).
    index: u64,
    end_tsc: u64,
    end: Instant,
    frame: Duration,
    /// The process's cycles and the time-stamp counter's ticks over the
    /// frame.
    cycles: u64,
    tsc: u64,
    ticks: [u64; WORKS],
    counts: [u64; COUNTED_NAMES.len()],
}

/// What the frame log's thread is sent: a frame's row, or the process's
/// end, after which it writes what it holds and says so.
enum Message {
    Row(Row),
    End,
}

static LOG: OnceLock<mpsc::Sender<Message>> = OnceLock::new();
/// Set by the frame log's thread once it has written everything at the end.
static ENDED: (Mutex<bool>, std::sync::Condvar) = (Mutex::new(false), std::sync::Condvar::new());
/// How long the end waits for the frame log's thread at most.
const END_WAIT: Duration = Duration::from_secs(1);
/// The files' buffer, and how often they are written out at most: few and
/// large writes while the title streams the city from the same disk.
const BUFFER: usize = 256 << 10;
const WRITE_EVERY: Duration = Duration::from_secs(5);
/// The last frame's end, the process's cycles then and the time-stamp
/// counter.
static LAST: Mutex<Option<(Instant, u64, u64)>> = Mutex::new(None);

/// Starts the frame log in `dir`.
pub fn start(dir: &Path) {
    let path = dir.join(format!("perf-{}.csv", stamp()));
    let (send, rows) = mpsc::channel();
    match std::thread::Builder::new().name("larp-perf".into()).spawn(move || write(&path, rows)) {
        Ok(_) => {
            let _ = LOG.set(send);
            crate::prof::start();
        }
        Err(e) => tracing::warn!(error = %e, "frame log: no thread to write it"),
    }
}

/// The process ends: the frame log's thread writes the rows it holds, and
/// this waits for it ([`END_WAIT`] at most).
pub fn end() {
    let Some(log) = LOG.get() else { return };
    if log.send(Message::End).is_err() {
        return;
    }
    let (ended, done) = &ENDED;
    let ended = ended.lock().unwrap_or_else(|e| e.into_inner());
    let _ = done.wait_timeout_while(ended, END_WAIT, |ended| !*ended);
}

/// Ends a frame; the present calls it after its own work.
pub(crate) fn frame() {
    let (now, tsc) = (Instant::now(), ticks());
    LOCAL.with(|l| flush(l, tsc));
    let index = crate::prof::frame_end();
    crate::cpuprof::frame_ended(index);
    let hud = crate::hud::shown();
    let log = LOG.get();
    if log.is_none() && !hud {
        return;
    }
    // (A range capture of the profiler's goes on from frame to frame here.)
    crate::nvperf::ranges::frame();
    let spent = TICKS.each_ref().map(|n| n.swap(0, Relaxed));
    let counts = COUNTED.each_ref().map(|n| n.swap(0, Relaxed));
    crate::reflex::frame_drawn(counts[Count::Draws as usize]);
    let cycles = process_cycles();
    let last = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace((now, cycles, tsc));
    if let Some((then, cycles_then, tsc_then)) = last {
        let end_tsc = tsc;
        let (cycles, tsc) = (cycles - cycles_then, tsc - tsc_then);
        let row = Row { index, end_tsc, end: now, frame: now - then, cycles, tsc, ticks: spent, counts };
        if hud {
            crate::hud::frame(now, sample(&row));
        }
        if let Some(log) = log {
            let _ = log.send(Message::Row(row));
        }
    }
}

/// A frame's numbers for the performance panel (`crate::hud`), worked out
/// as the file's row is.
fn sample(row: &Row) -> crate::hud::Sample {
    let frame = row.frame.as_secs_f64() * 1e3;
    let per_ms = row.tsc as f64 / frame;
    let ms = |w: Work| row.ticks[w as usize] as f64 / per_ms;
    let pace = ms(Work::Pace);
    crate::hud::Sample {
        frame: frame as f32,
        pace: pace as f32,
        busy: (frame - pace).max(0.0) as f32,
        cpu: (row.cycles as f64 / per_ms) as f32,
        layer: LAYER.iter().map(|&(w, _)| ms(w)).sum::<f64>() as f32,
        draws: row.counts[Count::Draws as usize] as u32,
        dispatches: row.counts[Count::Dispatches as usize] as u32,
        translations: row.counts[Count::Translations as usize] as u32,
    }
}

/// The cycles the process's threads have run so far.
fn process_cycles() -> u64 {
    let mut cycles = 0;
    // SAFETY: a count to fill, of our own process.
    unsafe {
        windows_sys::Win32::System::WindowsProgramming::QueryProcessCycleTime(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            &mut cycles,
        )
    };
    cycles
}

/// The local time as `yyyyMMdd-HHmmss`, as the launcher names its log.
fn stamp() -> String {
    // SAFETY: an all-zero SYSTEMTIME is valid, and the call fills it.
    let mut t: windows_sys::Win32::Foundation::SYSTEMTIME = unsafe { std::mem::zeroed() };
    // SAFETY: a SYSTEMTIME to fill.
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
    format!("{:04}{:02}{:02}-{:02}{:02}{:02}", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

/// Sums over a stretch of frames.
#[derive(Default)]
struct Sums {
    /// Frame times, ms.
    frames: Vec<f64>,
    busy: f64,
    cpu: f64,
    work: [f64; WORKS],
    counts: [u64; COUNTED_NAMES.len()],
    /// Of the frames with the card's figures (`crate::cardtime`): their
    /// count, the sums of `gpu_ms` and `gpu_lag_ms`, and those the card held
    /// back ([`CARD_BOUND_MS`]).
    carded: u64,
    gpu: f64,
    lag: f64,
    card_bound: u64,
}

/// A frame whose present the card came to this long after its list was
/// sent or later was held back by the card (`gpu_lag_ms`).
const CARD_BOUND_MS: f64 = 1.0;
/// Rows that wait for their frame's card figures at most.
const HOLD: usize = 8;

/// Writes the rows held for their card figures: those whose figures are
/// back, in order, and all of them where `all` or more than [`HOLD`] wait.
fn release(held: &mut std::collections::VecDeque<(u64, Vec<u8>)>, card: &mut crate::cardtime::Reader, out: &mut impl Write, stretch: &mut Sums, all: bool) {
    while let Some((index, _)) = held.front() {
        let figures = match card.read(*index) {
            crate::cardtime::Read::Waiting if !all && held.len() <= HOLD => break,
            crate::cardtime::Read::Card(Some(c)) => Some(c),
            _ => None,
        };
        let (_, mut line) = held.pop_front().expect("a front");
        match figures {
            Some(c) => {
                if c.gpu.is_nan() {
                    line.push(b',');
                } else {
                    num(&mut line, c.gpu, 2);
                }
                num(&mut line, c.lag, 2);
                if !c.gpu.is_nan() {
                    stretch.carded += 1;
                    stretch.gpu += c.gpu;
                    stretch.lag += c.lag;
                    stretch.card_bound += u64::from(c.lag >= CARD_BOUND_MS);
                }
            }
            None => line.extend_from_slice(b",,"),
        }
        line.push(b'\n');
        let _ = out.write_all(&line);
    }
}

fn write(path: &Path, rows: mpsc::Receiver<Message>) {
    // Keep log formatting and symbol lookup below all title and layer threads.
    // SAFETY: pseudo-handle of the current thread.
    unsafe {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST,
        };
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
    }
    let file = match std::fs::File::create(path) {
        Ok(file) => file,
        Err(e) => {
            tracing::warn!(file = %path.display(), error = %e, "frame log: not written");
            return;
        }
    };
    println!("perf           frame log: {}", path.display());
    let mut spikes = crate::prof::Spikes::new(path.with_extension("spikes.txt"));
    let mut passes = crate::gpuprof::Passes::new(path);
    let mut counters = crate::nvperf::Counters::new(path);
    let mut threads = crate::cpuprof::Threads::new(path);
    let mut seconds = crate::persecond::Seconds::new(path);
    let mut out = std::io::BufWriter::with_capacity(BUFFER, file);
    let layer: Vec<String> = LAYER.iter().map(|(_, name)| format!("{name}_ms")).collect();
    let _ = writeln!(out, "frame,t_s,frame_ms,pace_ms,busy_ms,cpu_ms,{},{},gpu_ms,gpu_lag_ms", layer.join(","), COUNTED_NAMES.join(","));
    let mut stretch = Sums::default();
    // Rows waiting for their frame's card figures, and the reader of those.
    let mut held = std::collections::VecDeque::new();
    let mut card = crate::cardtime::Reader::new();
    // Frame and busy times of the session, ms (reordered by each session line).
    let (mut session, mut session_busy): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut began = None;
    let (mut flushed, mut summed, mut minutes) = (Instant::now(), Duration::ZERO, 0);
    loop {
        let row = match rows.recv_timeout(Duration::from_secs(1)) {
            Ok(Message::Row(row)) => row,
            Ok(Message::End) => {
                release(&mut held, &mut card, &mut out, &mut stretch, true);
                let _ = out.flush();
                spikes.flush();
                passes.flush();
                threads.flush();
                seconds.flush();
                if let Some(counters) = counters.as_mut() {
                    counters.flush();
                }
                let (ended, done) = &ENDED;
                *ended.lock().unwrap_or_else(|e| e.into_inner()) = true;
                done.notify_all();
                return;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                // (No frames come: the last rows go without waiting.)
                release(&mut held, &mut card, &mut out, &mut stretch, true);
                if flushed.elapsed() >= WRITE_EVERY {
                    let _ = out.flush();
                    spikes.flush();
                    passes.flush();
                    threads.flush();
                seconds.flush();
                    flushed = Instant::now();
                }
                if let Some(counters) = counters.as_mut() {
                    counters.idle();
                }
                continue;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        };
        let began = *began.get_or_insert(row.end - row.frame);
        let frame = row.frame.as_secs_f64() * 1e3;
        let per_ms = row.tsc as f64 / frame;
        let work = row.ticks.map(|t| t as f64 / per_ms);
        let busy = (frame - work[Work::Pace as usize]).max(0.0);
        let cpu = row.cycles as f64 / per_ms;
        let at = row.end - began;
        let late = spikes.row(row.index, row.end_tsc, frame, busy, at.as_secs_f64(), per_ms);
        passes.row(row.index, row.end_tsc, at.as_secs_f64(), frame, late);
        threads.row(row.index, row.end_tsc, at.as_secs_f64(), frame);
        seconds.row(at.as_secs_f64(), session.len() as u64 + 1, per_ms);
        if let Some(counters) = counters.as_mut() {
            counters.row(at.as_secs_f64());
        }
        let mut line = Vec::with_capacity(160);
        let _ = write!(line, "{}", session.len() + 1);
        for v in [at.as_secs_f64(), frame, work[Work::Pace as usize], busy, cpu] {
            num(&mut line, v, 3);
        }
        for (w, _) in LAYER {
            num(&mut line, work[w as usize], 3);
        }
        for n in row.counts {
            let _ = write!(line, ",{n}");
        }
        held.push_back((row.index, line));
        release(&mut held, &mut card, &mut out, &mut stretch, false);
        session.push(frame);
        session_busy.push(busy);
        stretch.frames.push(frame);
        stretch.busy += busy;
        stretch.cpu += cpu;
        for (sum, w) in stretch.work.iter_mut().zip(work) {
            *sum += w;
        }
        for (sum, n) in stretch.counts.iter_mut().zip(row.counts) {
            *sum += n;
        }
        if at >= summed + Duration::from_secs(10) {
            summed = at;
            println!(
                "perf           {}{}{}{}",
                stretch_line(&std::mem::take(&mut stretch)),
                seconds.stretch(),
                crate::dlss::resets_line(),
                crate::rr::misses_line()
            );
            if at >= Duration::from_secs(60 * (minutes + 1)) {
                minutes = at.as_secs() / 60;
                println!("perf           {}", session_line(&mut session, &mut session_busy, at));
            }
        }
        if flushed.elapsed() >= WRITE_EVERY {
            let _ = out.flush();
            spikes.flush();
            passes.flush();
            threads.flush();
            seconds.flush();
            if let Some(counters) = counters.as_mut() {
                counters.flush();
            }
            flushed = Instant::now();
        }
    }
}

/// `,` and `v` with `decimals` decimals at most and none of their zeros at
/// the end ("16.7", "0"): the file is a tenth smaller than with all three.
fn num(out: &mut impl Write, v: f64, decimals: usize) {
    let mut text = [0u8; 40];
    let left = {
        let mut at = &mut text[..];
        let _ = write!(at, ",{v:.decimals$}");
        at.len()
    };
    let mut n = text.len() - left;
    if text[..n].contains(&b'.') {
        while text[n - 1] == b'0' {
            n -= 1;
        }
        if text[n - 1] == b'.' {
            n -= 1;
        }
    }
    let _ = out.write_all(if &text[..n] == b",-0" { b",0" } else { &text[..n] });
}

/// The value at fraction `p` of `sorted`.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn sorted(values: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    values
}

/// A stretch's frame rate, 1% low and worst frame, then per frame its busy
/// and CPU time, the layer's time by kind of work and the counts; pipeline
/// waits and translations, rare, are counted over the stretch.
fn stretch_line(s: &Sums) -> String {
    let n = s.frames.len() as f64;
    let frames = sorted(s.frames.iter().copied());
    let mut line = format!(
        "10 s: {:.1} fps, 1% low {:.1}, worst {:.1} ms; per frame: busy {:.1} ms, cpu {:.1} ms",
        n * 1e3 / frames.iter().sum::<f64>(),
        1e3 / percentile(&frames, 0.99),
        frames[frames.len() - 1],
        s.busy / n,
        s.cpu / n,
    );
    if s.carded > 0 {
        let carded = s.carded as f64;
        line += &format!(
            ", card {:.1} ms, lag {:.1} ms, card-bound {:.0}%",
            s.gpu / carded,
            s.lag / carded,
            s.card_bound as f64 * 100.0 / carded
        );
    }
    line += "; layer ms";
    for (w, name) in LAYER {
        line += &format!(" {name} {:.2}", s.work[w as usize] / n);
    }
    line += "; per frame";
    let rare = Count::Stalls as usize;
    for (count, name) in s.counts.iter().zip(COUNTED_NAMES).take(rare) {
        line += &format!(" {:.1} {name}", *count as f64 / n);
    }
    line += "; in the 10 s";
    for (count, name) in s.counts.iter().zip(COUNTED_NAMES).skip(rare) {
        line += &format!(" {count} {name}");
    }
    line
}

/// The value at fraction `p` of `values`, which are reordered.
fn select(values: &mut [f64], p: f64) -> f64 {
    let at = ((values.len() - 1) as f64 * p).round() as usize;
    *values.select_nth_unstable_by(at, f64::total_cmp).1
}

/// The session's frame rate, lows, frame and busy percentiles, and the
/// frames longer than two at 60 per second.
fn session_line(frames: &mut [f64], busy: &mut [f64], at: Duration) -> String {
    let sum = frames.iter().sum::<f64>();
    let long = frames.iter().filter(|&&f| f > 1e3 / 30.0).count();
    let (p99, p999, p50) = (select(frames, 0.99), select(frames, 0.999), select(frames, 0.5));
    format!(
        "session {:.1} min, {} frames: {:.1} fps, 1% low {:.1}, 0.1% low {:.1}; frame p50 {:.1} p99 {:.1} ms; busy p50 {:.1} p99 {:.1} ms; {long} frames over 33.3 ms",
        at.as_secs_f64() / 60.0,
        frames.len(),
        frames.len() as f64 * 1e3 / sum,
        1e3 / p99,
        1e3 / p999,
        p50,
        p99,
        select(busy, 0.5),
        select(busy, 0.99),
    )
}
