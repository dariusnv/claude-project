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
//! - the card's memory as the system accounts it to the process, MB: its
//!   own in use and its budget, the PC's memory shared with the card in
//!   use (`QueryVideoMemoryInfo`); the process's private bytes and working
//!   set, and the system's commit charge and its limit, MB.

use std::io::Write;
use std::path::Path;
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

/// One second's reading.
#[derive(Clone, Copy, Default)]
struct Reading {
    place: Option<Place>,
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
}

impl Seconds {
    /// The record beside the frame log at `csv`.
    pub(crate) fn new(csv: &Path) -> Self {
        let out = std::fs::File::create(csv.with_extension("sec.csv")).ok().map(|file| {
            let mut out = std::io::BufWriter::with_capacity(64 << 10, file);
            let _ = writeln!(out, "t_s,frame,x,y,z,speed_kmh,vehicle,interior,clock,vram_mb,vram_budget_mb,shared_mb,private_mb,working_mb,commit_mb,commit_limit_mb");
            out
        });
        Seconds { out, next: 0.0, last: Reading::default(), most_vram: 0, readings: 0 }
    }

    /// A frame's row, `at` seconds into the session: the second's reading
    /// once a second.
    pub(crate) fn row(&mut self, at: f64, frame: u64) {
        if at < self.next {
            return;
        }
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
        self.most_vram = 0;
        self.readings = 0;
        line
    }
}
