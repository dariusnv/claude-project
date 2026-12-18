//! Reads of the title that took long, said in the log of every build: a player who drives
//! fast into blurred roads, or whose car stands still while the map arrives, sends a log that
//! shows whether the storage side was behind, and where (waiting for a free worker, or in the
//! read and its decoding). One line at most every [`EVERY`], and none while reads are in time.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// A read later than this from Submit to its end is counted as late.
const LATE: Duration = Duration::from_millis(250);
/// At most one line in this time.
const EVERY: Duration = Duration::from_secs(5);

#[derive(Default, Debug, Clone, Copy, PartialEq)]
struct Window {
    reads: u32,
    bytes: u64,
    late: u32,
    worst: Duration,
    /// Of the worst read: its wait for a worker.
    worst_wait: Duration,
    worst_bytes: u64,
    deepest: usize,
}

struct Late {
    since: Option<Instant>,
    window: Window,
}

impl Late {
    /// A read ended: `waited` for a worker, then `ran`. The window that ended with it, when it
    /// is to be said: it lasted [`EVERY`] and a read in it was late.
    fn add(&mut self, now: Instant, waited: Duration, ran: Duration, bytes: u64, waiting: usize) -> Option<(Duration, Window)> {
        let since = *self.since.get_or_insert(now);
        let w = &mut self.window;
        w.reads += 1;
        w.bytes += bytes;
        w.deepest = w.deepest.max(waiting);
        let whole = waited + ran;
        w.late += u32::from(whole >= LATE);
        if whole > w.worst {
            (w.worst, w.worst_wait, w.worst_bytes) = (whole, waited, bytes);
        }
        let lasted = now.saturating_duration_since(since);
        if lasted < EVERY {
            return None;
        }
        self.since = Some(now);
        let ended = std::mem::take(&mut self.window);
        (ended.late != 0).then_some((lasted, ended))
    }
}

static STATE: Mutex<Late> = Mutex::new(Late {
    since: None,
    window: Window { reads: 0, bytes: 0, late: 0, worst: Duration::ZERO, worst_wait: Duration::ZERO, worst_bytes: 0, deepest: 0 },
});

/// A worker ended a read of `bytes` that waited `waited` for it and ran `ran`, with `waiting`
/// reads still in the queues.
pub(super) fn read(waited: Duration, ran: Duration, bytes: u64, waiting: usize) {
    let ended = STATE.lock().unwrap_or_else(|e| e.into_inner()).add(Instant::now(), waited, ran, bytes, waiting);
    let Some((lasted, w)) = ended else { return };
    tracing::info!(
        late = w.late,
        reads = w.reads,
        mb = w.bytes >> 20,
        seconds = format_args!("{:.1}", lasted.as_secs_f32()),
        worst_ms = w.worst.as_millis() as u64,
        worst_waited_ms = w.worst_wait.as_millis() as u64,
        worst_kb = w.worst_bytes >> 10,
        most_waiting = w.deepest,
        "dstorage: reads of the title ended late (over 250 ms from its Submit)"
    );
}

#[test]
fn a_window_is_said_once_and_only_with_a_late_read() {
    let ms = Duration::from_millis;
    let start = Instant::now();
    let mut l = Late { since: None, window: Window::default() };
    assert_eq!(l.add(start, ms(1), ms(2), 100, 3), None);
    assert_eq!(l.add(start + EVERY, ms(1), ms(2), 100, 0), None, "all in time");
    assert_eq!(l.window, Window::default(), "and the next window starts empty");
    assert_eq!(l.add(start + EVERY + ms(10), ms(700), ms(300), 4096, 40), None, "not yet");
    let (lasted, w) = l.add(start + EVERY * 2, ms(1), ms(2), 100, 5).unwrap();
    assert_eq!(lasted, EVERY);
    assert_eq!((w.reads, w.late, w.deepest, w.bytes), (2, 1, 40, 4196));
    assert_eq!((w.worst, w.worst_wait, w.worst_bytes), (ms(1000), ms(700), 4096));
}
