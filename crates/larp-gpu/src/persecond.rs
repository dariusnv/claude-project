//! The frame log's once-a-second record: what moves slowly, kept out of the
//! frame log's rows. Read on the frame log's thread (below every other)
//! once a second of the session, one line each to
//! `perf-<date>-<time>.sec.csv` beside the frame log (about 0.5 MB an
//! hour), and summed into the frame log's 10 s line ([`Seconds::stretch`]).
//!
//! The columns, after the seconds into the session and the frame:
//! - where the player is, as the title's own script natives said at most
//!   a second before (`larp_hle::cheats` asks for it on a script thread
//!   once a second, [`asks_for_place`]): x, y, z (m), speed (km/h, the
//!   vehicle's when in one), in a vehicle, inside an interior, and the
//!   game's clock; empty while there is no player (loading);
//! - what streamed in the second: the title's DirectStorage reads (MB,
//!   count, those that took 250 ms or more from its Submit to their end),
//!   the files it read through the layer (MB), the textures' and the
//!   buffers' bytes the layer sent up to the card (MB); the pipelines made
//!   and those loaded from the layer's store, and their time (ms);
//! - the processor time per frame of the title's threads, the layer's,
//!   the driver's and the others' (`crate::threadcpu`), ms;
//! - the card's memory as the system accounts it to the process, MB: its
//!   own in use and its budget, the PC's memory shared with the card in
//!   use (`QueryVideoMemoryInfo`); the process's private bytes and working
//!   set, and the system's commit charge and its limit, MB.

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Where the player is: the title's script natives' answers.
#[derive(Clone, Copy, Default)]
pub struct Place {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    /// m/s, the vehicle's when the player is in one.
    pub speed: f32,
    pub vehicle: bool,
    pub interior: bool,
    /// The game's clock.
    pub hour: u8,
    pub minute: u8,
}

/// What streams in, counted where it happens with two relaxed adds.
#[derive(Clone, Copy)]
pub enum Flow {
    /// The title's DirectStorage reads.
    Disk,
    /// The title's reads of files (`ReadFile`, `fread`).
    Files,
    /// Textures' bytes the layer sends up to the card.
    Textures,
    /// Buffers' bytes the layer sends up to the card.
    Buffers,
}
const FLOWS: usize = 4;
/// Per [`Flow`]: its count and bytes since the last reading.
static FLOWED: [[AtomicU64; 2]; FLOWS] = [const { [const { AtomicU64::new(0) }; 2] }; FLOWS];
/// DirectStorage reads that took [`LATE_MS`] or more from the title's
/// Submit to their end, and of all reads the longest, the longest wait for
/// a worker (ms) and the most reads queued behind one: since the last
/// reading.
static LATE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const LATE_MS: u64 = 250;
/// Pipelines made and loaded from the layer's store, and their time (µs),
/// since the last reading.
static PIPELINES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `bytes` of `flow` came in.
pub fn flow(flow: Flow, bytes: u64) {
    FLOWED[flow as usize][0].fetch_add(1, Relaxed);
    FLOWED[flow as usize][1].fetch_add(bytes, Relaxed);
}

/// A DirectStorage read of `bytes` ended: it `waited` for a worker, then
/// `ran`, with `queued` reads behind it.
pub fn disk_read(bytes: u64, waited: Duration, ran: Duration, queued: usize) {
    flow(Flow::Disk, bytes);
    let whole = (waited + ran).as_millis() as u64;
    if whole >= LATE_MS {
        LATE[0].fetch_add(1, Relaxed);
    }
    LATE[1].fetch_max(whole, Relaxed);
    LATE[2].fetch_max(waited.as_millis() as u64, Relaxed);
    LATE[3].fetch_max(queued as u64, Relaxed);
}

/// A pipeline was made (`loaded`: from the layer's store) in `took`.
pub(crate) fn pipeline(loaded: bool, took: Duration) {
    PIPELINES[usize::from(loaded)].fetch_add(1, Relaxed);
    PIPELINES[2].fetch_add(took.as_micros() as u64, Relaxed);
}

/// What streamed since the last reading.
#[derive(Clone, Copy, Default)]
struct Flows {
    flowed: [[u64; 2]; FLOWS],
    late: [u64; 4],
    pipelines: [u64; 3],
}

impl Flows {
    fn take() -> Flows {
        Flows {
            flowed: FLOWED.each_ref().map(|f| f.each_ref().map(|n| n.swap(0, Relaxed))),
            late: LATE.each_ref().map(|n| n.swap(0, Relaxed)),
            pipelines: PIPELINES.each_ref().map(|n| n.swap(0, Relaxed)),
        }
    }

    fn add(&mut self, o: &Flows) {
        for (mine, theirs) in self.flowed.iter_mut().flatten().zip(o.flowed.iter().flatten()) {
            *mine += theirs;
        }
        self.late[0] += o.late[0];
        for i in 1..4 {
            self.late[i] = self.late[i].max(o.late[i]);
        }
        for (mine, theirs) in self.pipelines.iter_mut().zip(o.pipelines) {
            *mine += theirs;
        }
    }

    fn mb(&self, flow: Flow) -> f64 {
        self.flowed[flow as usize][1] as f64 / MB
    }
}

/// The last place told, and when.
static PLACE: Mutex<Option<(Place, Instant)>> = Mutex::new(None);
/// A place older than this is not the player's any more (loading).
const PLACE_KEPT: Duration = Duration::from_secs(3);
/// What asks the title for the place: run once a second.
static ASK: OnceLock<fn()> = OnceLock::new();

/// `ask` asks the title for the player's place, which it then gives
/// [`place`]; the frame log's thread runs it once a second.
pub fn asks_for_place(ask: fn()) {
    let _ = ASK.set(ask);
}

/// The player's place, from the title's script thread.
pub fn place(p: Place) {
    *PLACE.lock().unwrap_or_else(|e| e.into_inner()) = Some((p, Instant::now()));
}

fn placed() -> Option<Place> {
    let place = *PLACE.lock().unwrap_or_else(|e| e.into_inner());
    place.filter(|(_, when)| when.elapsed() < PLACE_KEPT).map(|(p, _)| p)
}

const MB: f64 = (1u64 << 20) as f64;
/// The threads the 10 s line names, the busiest first.
const BUSIEST: usize = 3;

/// One second's reading.
#[derive(Clone, Copy, Default)]
struct Reading {
    place: Option<Place>,
    flows: Flows,
    /// The card's own memory in use and its budget, the shared memory in
    /// use; the process's private bytes and working set; the system's
    /// commit charge and limit: bytes.
    vram: u64,
    budget: u64,
    shared: u64,
    private: u64,
    working: u64,
    commit: u64,
    limit: u64,
}

fn read() -> Reading {
    use windows_sys::Win32::System::ProcessStatus::{K32GetPerformanceInfo, K32GetProcessMemoryInfo, PERFORMANCE_INFORMATION, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let card = crate::host::host().and_then(|host| host.video_memory()).unwrap_or([0; 4]);
    // SAFETY: plain data the calls fill in, of our own process and the system.
    let (memory, system) = unsafe {
        let mut memory: PROCESS_MEMORY_COUNTERS_EX = std::mem::zeroed();
        K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut memory).cast(), size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32);
        let mut system: PERFORMANCE_INFORMATION = std::mem::zeroed();
        K32GetPerformanceInfo(&mut system, size_of::<PERFORMANCE_INFORMATION>() as u32);
        (memory, system)
    };
    let page = system.PageSize as u64;
    Reading {
        place: placed(),
        flows: Flows::take(),
        vram: card[1],
        budget: card[0],
        shared: card[3],
        private: memory.PrivateUsage as u64,
        working: memory.WorkingSetSize as u64,
        commit: system.CommitTotal as u64 * page,
        limit: system.CommitLimit as u64 * page,
    }
}

/// The record's writer, on the frame log's thread.
pub(crate) struct Seconds {
    out: Option<std::io::BufWriter<std::fs::File>>,
    /// When the next reading is due, seconds into the session.
    next: f64,
    /// The stretch's last reading and the most card memory in use in it.
    last: Reading,
    most_vram: u64,
    readings: u32,
    /// What streamed in the stretch.
    flows: Flows,
    threads: crate::threadcpu::Threads,
    /// The frame at the last reading; the stretch's frames, its cycles per
    /// class of thread and per thread.
    frame: u64,
    frames: u64,
    classes: [u64; crate::threadcpu::CLASSES],
    each: HashMap<u32, u64>,
    /// The time-stamp counter's ticks per ms (thread cycles are its ticks).
    per_ms: f64,
}

impl Seconds {
    /// The record beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        let out = std::fs::File::create(csv.with_extension("sec.csv")).ok().map(|file| {
            let mut out = std::io::BufWriter::with_capacity(64 << 10, file);
            let _ = writeln!(out, "t_s,frame,x,y,z,speed_kmh,vehicle,interior,clock,disk_mb,disk_reads,disk_late,file_mb,texture_up_mb,buffer_up_mb,pipelines_made,pipelines_loaded,pipeline_ms,title_cpu_ms,layer_cpu_ms,driver_cpu_ms,other_cpu_ms,vram_mb,vram_budget_mb,shared_mb,private_mb,working_mb,commit_mb,commit_limit_mb");
            out
        });
        Seconds {
            out,
            next: 0.0,
            last: Reading::default(),
            most_vram: 0,
            readings: 0,
            flows: Flows::default(),
            threads: crate::threadcpu::Threads::new(),
            frame: 0,
            frames: 0,
            classes: [0; crate::threadcpu::CLASSES],
            each: HashMap::new(),
            per_ms: 0.0,
        }
    }

    /// A frame's row, `at` seconds into the session, with the time-stamp
    /// counter's ticks per ms over it: the second's reading once a second.
    pub(crate) fn row(&mut self, at: f64, frame: u64, per_ms: f64) {
        if at < self.next {
            return;
        }
        self.per_ms = per_ms;
        self.next = at.floor() + 1.0;
        if let Some(&ask) = ASK.get() {
            // At the title's priority while it runs: it takes a lock the
            // title's script thread takes too, which must not wait for this
            // thread, the lowest of all, to get a processor back.
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_LOWEST, THREAD_PRIORITY_NORMAL};
            // SAFETY: the current thread's own handle.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
            ask();
            // SAFETY: as above.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST) };
        }
        let r = read();
        self.last = r;
        self.most_vram = self.most_vram.max(r.vram);
        self.flows.add(&r.flows);
        let ran = self.threads.read();
        let frames = frame.saturating_sub(self.frame).max(1);
        self.frame = frame;
        self.frames += frames;
        for (sum, cycles) in self.classes.iter_mut().zip(ran.classes) {
            *sum += cycles;
        }
        for (id, cycles) in ran.threads {
            *self.each.entry(id).or_default() += cycles;
        }
        let per_frame = |cycles: u64| cycles as f64 / per_ms / frames as f64;
        self.readings += 1;
        let Some(out) = self.out.as_mut() else { return };
        let mb = |bytes: u64| (bytes as f64 / MB).round() as u64;
        let _ = write!(out, "{at:.1},{frame},");
        let _ = match r.place {
            Some(p) => write!(
                out,
                "{:.0},{:.0},{:.0},{:.0},{},{},{:02}:{:02},",
                p.x,
                p.y,
                p.z,
                p.speed * 3.6,
                u8::from(p.vehicle),
                u8::from(p.interior),
                p.hour,
                p.minute
            ),
            None => write!(out, ",,,,,,,"),
        };
        let f = &r.flows;
        let _ = write!(
            out,
            "{:.1},{},{},{:.1},{:.1},{:.1},{},{},{:.0},",
            f.mb(Flow::Disk),
            f.flowed[Flow::Disk as usize][0],
            f.late[0],
            f.mb(Flow::Files),
            f.mb(Flow::Textures),
            f.mb(Flow::Buffers),
            f.pipelines[0],
            f.pipelines[1],
            f.pipelines[2] as f64 / 1e3
        );
        for cycles in ran.classes {
            let _ = write!(out, "{:.1},", per_frame(cycles));
        }
        let _ = writeln!(
            out,
            "{},{},{},{},{},{},{}",
            mb(r.vram),
            mb(r.budget),
            mb(r.shared),
            mb(r.private),
            mb(r.working),
            mb(r.commit),
            mb(r.limit)
        );
    }

    pub(crate) fn flush(&mut self) {
        if let Some(out) = self.out.as_mut() {
            let _ = out.flush();
        }
    }

    /// The 10 s line's part: what the stretch's seconds read; then a new
    /// stretch.
    pub(crate) fn stretch(&mut self) -> String {
        if self.readings == 0 {
            return String::new();
        }
        let gb = |bytes: u64| bytes as f64 / (MB * 1024.0);
        let r = self.last;
        let mut line = match r.place {
            Some(p) => format!(
                "; player at ({:.0}, {:.0}, {:.0}) {}{}, {:.0} km/h, {:02}:{:02} in the game",
                p.x,
                p.y,
                p.z,
                if p.vehicle { "in a vehicle" } else { "on foot" },
                if p.interior { " indoors" } else { "" },
                p.speed * 3.6,
                p.hour,
                p.minute
            ),
            None => String::from("; no player"),
        };
        line += &format!(
            "; memory: card {:.1} of {:.1} GB (most {:.1}), shared {:.1} GB, private {:.1} GB, commit {:.1} of {:.1} GB",
            gb(r.vram),
            gb(r.budget),
            gb(self.most_vram),
            gb(r.shared),
            gb(r.private),
            gb(r.commit),
            gb(r.limit)
        );
        let f = std::mem::take(&mut self.flows);
        line += &format!(
            "; streamed: disk {:.0} MB in {} reads ({} late, longest {} ms, waited {} ms, {} queued), files {:.0} MB; up: textures {:.0} MB, buffers {:.0} MB; pipelines {} made, {} loaded, {:.0} ms",
            f.mb(Flow::Disk),
            f.flowed[Flow::Disk as usize][0],
            f.late[0],
            f.late[1],
            f.late[2],
            f.late[3],
            f.mb(Flow::Files),
            f.mb(Flow::Textures),
            f.mb(Flow::Buffers),
            f.pipelines[0],
            f.pipelines[1],
            f.pipelines[2] as f64 / 1e3
        );
        let frames = self.frames.max(1) as f64;
        let per_frame = |cycles: u64| cycles as f64 / self.per_ms / frames;
        line += "; cpu per frame:";
        for (cycles, name) in self.classes.iter().zip(crate::threadcpu::CLASS_NAMES) {
            line += &format!(" {name} {:.1}", per_frame(*cycles));
        }
        let mut each: Vec<(u32, u64)> = self.each.drain().collect();
        each.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        let busiest: Vec<String> = each
            .iter()
            .take(BUSIEST)
            .map(|&(id, cycles)| {
                let (name, class) = self.threads.name(id).unwrap_or(("", crate::threadcpu::Class::Other));
                let name = if name.is_empty() { format!("thread {id}") } else { name.to_owned() };
                format!("{name} ({}) {:.1}", crate::threadcpu::CLASS_NAMES[class as usize], per_frame(cycles))
            })
            .collect();
        line += &format!(" ms; busiest: {} ms", busiest.join(", "));
        self.classes = [0; crate::threadcpu::CLASSES];
        self.frames = 0;
        self.most_vram = 0;
        self.readings = 0;
        line
    }
}
