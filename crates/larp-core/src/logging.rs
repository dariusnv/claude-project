//! One tracing setup for every binary: info and above, to stderr.
//!
//! The launchers read stderr through a pipe (PowerShell, line by line, into
//! the log file), and a write to a full pipe waits for its reader. So the
//! thread that logs only formats its line and queues it; one thread
//! (`larp-log`) writes the lines, in order. No line is dropped: a full queue
//! makes the logging thread wait, as the write itself did before. Whatever
//! ends the process calls [`shutdown`] first (every exit path, the console's
//! close, an unhandled exception), a panic's message waits for the lines
//! before it ([`flush`]), and a thread that logs an error waits until it is
//! written, so code that says why it stops and then stops loses nothing.

use std::io::Write;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, Instant};

use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// Lines that can wait for the writer before a logging thread waits too.
const QUEUE: usize = 4096;
/// Bytes written to stderr in one write when lines have queued up.
const BATCH: usize = 64 << 10;
/// Longest wait for the queued lines when the process ends: a reader that
/// stopped reading must not keep the process from ending.
const DEADLINE: Duration = Duration::from_secs(2);

static TX: OnceLock<SyncSender<Vec<u8>>> = OnceLock::new();
/// Lines handed to the queue, and lines the writer has written.
static QUEUED: AtomicU64 = AtomicU64::new(0);
static WRITTEN: AtomicU64 = AtomicU64::new(0);
/// Set by [`shutdown`]: lines are written by the thread that logs them.
static DIRECT: AtomicBool = AtomicBool::new(false);
/// The writer's thread id; 0 while there is none.
static WRITER: AtomicU32 = AtomicU32::new(0);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn SetUnhandledExceptionFilter(
        filter: Option<unsafe extern "system" fn(*const core::ffi::c_void) -> i32>,
    ) -> usize;
}

pub fn init() {
    let made = tracing_subscriber::registry()
        .with(LevelFilter::INFO)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_writer(Lines),
        )
        .try_init();
    if made.is_err() {
        return;
    }
    let (tx, rx) = sync_channel(QUEUE);
    let writer = std::thread::Builder::new()
        .name("larp-log".into())
        .spawn(move || write_lines(rx));
    // Without the thread every line is written by the thread that logs it.
    if writer.is_ok() {
        let _ = TX.set(tx);
    }
    // A panic's message is written straight to stderr: after the lines
    // logged before it.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        flush();
        report(info)
    }));
    // SAFETY: a filter that only waits on atomics; the title's own filter
    // replaces it through `larp_hle`, which calls `shutdown` the same way.
    unsafe { SetUnhandledExceptionFilter(Some(unhandled)) };
}

/// An exception nothing handled ends the process: the queued lines first.
unsafe extern "system" fn unhandled(_: *const core::ffi::c_void) -> i32 {
    shutdown();
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// Waits (up to [`DEADLINE`]) until the lines logged so far are written.
/// Takes no lock and does not use the heap.
pub fn flush() {
    let until = Instant::now() + DEADLINE;
    while WRITTEN.load(SeqCst) < QUEUED.load(SeqCst) && Instant::now() < until {
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// For whatever ends the process: from now on a line is written by the
/// thread that logs it, and the queued ones are waited for as [`flush`]
/// does. Safe to call again, from an exception filter, and after other
/// threads were ended: but for the first call's [`at_shutdown`] it takes no
/// lock and does not use the heap.
pub fn shutdown() {
    let then = AT_SHUTDOWN.swap(0, SeqCst);
    if then != 0 {
        // SAFETY: a `fn()` stored by `at_shutdown`.
        unsafe { std::mem::transmute::<usize, fn()>(then)() };
    }
    DIRECT.store(true, SeqCst);
    flush();
}

/// What [`shutdown`] runs first, once (0: nothing).
static AT_SHUTDOWN: AtomicUsize = AtomicUsize::new(0);

/// `then` runs at the first [`shutdown`], before the queued lines are
/// waited for: the frame log's last rows are written there.
pub fn at_shutdown(then: fn()) {
    AT_SHUTDOWN.store(then as usize, SeqCst);
}

/// The writer's thread id (0: none). The exit code that ends the other
/// threads leaves it: ended in a write it would keep stderr's lock.
pub fn writer_thread() -> u32 {
    WRITER.load(SeqCst)
}

struct Lines;

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Lines {
    type Writer = Line;

    fn make_writer(&'a self) -> Line {
        Line { error: false }
    }

    fn make_writer_for(&'a self, meta: &tracing::Metadata<'_>) -> Line {
        Line { error: *meta.level() == tracing::Level::ERROR }
    }
}

/// One formatted event: the fmt layer writes each with one `write_all`.
struct Line {
    error: bool,
}

impl Write for Line {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        if let Some(tx) = TX.get() {
            // Counted before `DIRECT` is read, so `shutdown` waits for a
            // line that is being queued while it runs.
            QUEUED.fetch_add(1, SeqCst);
            if !DIRECT.load(SeqCst) && tx.send(line.to_vec()).is_ok() {
                if self.error {
                    flush();
                }
                return Ok(line.len());
            }
            QUEUED.fetch_sub(1, SeqCst);
        }
        let _ = std::io::stderr().write_all(line);
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn write_lines(rx: Receiver<Vec<u8>>) {
    // SAFETY: a plain query of the calling thread.
    WRITER.store(unsafe { GetCurrentThreadId() }, SeqCst);
    let mut batch = Vec::with_capacity(BATCH);
    while let Ok(line) = rx.recv() {
        batch.clear();
        batch.extend_from_slice(&line);
        let mut lines = 1;
        while batch.len() < BATCH
            && let Ok(line) = rx.try_recv()
        {
            batch.extend_from_slice(&line);
            lines += 1;
        }
        let _ = std::io::stderr().write_all(&batch);
        WRITTEN.fetch_add(lines, SeqCst);
    }
}
