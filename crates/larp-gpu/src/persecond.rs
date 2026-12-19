//! The frame log's once-a-second record: what moves slowly, kept out of the
//! frame log's rows. Read on the frame log's thread (below every other)
//! once a second of the session, one line each to
//! `perf-<date>-<time>.sec.csv` beside the frame log (about 0.5 MB an
//! hour), and summed into the frame log's 10 s line ([`Seconds::stretch`]).
//!
//! The columns, after the seconds into the session and the frame:
//! - the card's memory as the system accounts it to the process, MB: its
//!   own in use and its budget, the PC's memory shared with the card in
//!   use (`QueryVideoMemoryInfo`); the process's private bytes and working
//!   set, and the system's commit charge and its limit, MB.

use std::io::Write;
use std::path::Path;

const MB: f64 = (1u64 << 20) as f64;

/// One second's reading.
#[derive(Clone, Copy, Default)]
struct Reading {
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
            let _ = writeln!(out, "t_s,frame,vram_mb,vram_budget_mb,shared_mb,private_mb,working_mb,commit_mb,commit_limit_mb");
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
        let r = read();
        self.last = r;
        self.most_vram = self.most_vram.max(r.vram);
        self.readings += 1;
        let Some(out) = self.out.as_mut() else { return };
        let mb = |bytes: u64| (bytes as f64 / MB).round() as u64;
        let _ = writeln!(
            out,
            "{at:.1},{frame},{},{},{},{},{},{},{}",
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
        let line = format!(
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
