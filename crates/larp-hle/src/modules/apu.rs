//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted), driven by a pitch that ramps toward a target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. A command is run on a thread of ours (`super::offload`; four
//! threads at most, one stream's commands in order), not inside the title's
//! call: its result is ready when that thread is done, and until then the
//! title is told there is none yet, which it polls for. The order of
//! results is the order of commands: a result that is ready waits behind an
//! earlier one that is not (from fablinoo/kelvaroq@0.3.1-test.46,
//! `crates/kelvaroq-hle/src/modules/media/apu.rs`, GPL-3.0-or-later, the
//! Kelvaroq contributors).
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, MutexGuard};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::offload;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds (`XApuProcessType`).
const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    per_stream: u32,
    shared: Arc<Shared>,
    lanes: Box<[Arc<StreamLane>]>,
}

/// What a connection's streams share with the threads that run their
/// commands.
struct Shared {
    /// The result event's handle, or 0.
    event: usize,
    options: u32,
    /// `XApuProcessType`, and the frames of each converted output.
    process: u32,
    chunk: usize,
    results: Mutex<Results>,
}

struct Results {
    /// A place per command not yet dequeued, in the order queued.
    entries: VecDeque<Entry>,
    /// The ordinal of `entries`' first.
    first: u64,
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    commands: u32,
    dequeued: u32,
}

struct Entry {
    result: ApuResult,
    /// The command has run and `result` is its result.
    ready: bool,
    /// The command asked for the connection's event, and it was set for it.
    signal: bool,
    signalled: bool,
}

/// One stream: its commands run in order, on one thread at a time.
struct StreamLane {
    shared: Arc<Shared>,
    state: Mutex<LaneState>,
    jobs: offload::Jobs<Job>,
}

struct LaneState {
    /// The stream, while the title has it active.
    stream: Option<Stream>,
    /// The stream the title deactivated last, kept for the next activation:
    /// a stream is a decoder of about 10 KiB and its converter's queues,
    /// and the title starts and stops one with every sound.
    spare: Option<Stream>,
    /// Reusable Opus decode scratch buffer.
    pcm_scratch: Vec<f32>,
}

/// A queued command, with its place among the results.
struct Job {
    ordinal: u64,
    command: Command,
    result: ApuResult,
}

// SAFETY: the raw pointers (in a process command and the result) are title
// addresses in the connection's memory, which outlives the commands.
unsafe impl Send for Job {}

#[derive(Clone, Copy)]
enum Command {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset { decoder_only: bool },
    Notify,
    Process(Process),
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The threads that run the streams' commands (what one for every 4 of this
/// PC's 16 logical processors, at most 4, gave).
static POOL: offload::Pool = offload::Pool::new("Opus decoder", 4);

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: unknown processing kind");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    let shared = Arc::new(Shared {
        event: event as usize,
        options: input.options,
        process: input.process,
        chunk: input.frames_per_output as usize,
        results: Mutex::new(Results {
            // As many as the title may have queued at once: it never grows.
            entries: VecDeque::with_capacity(streams * input.commands_per_stream as usize),
            first: 0,
            queued: vec![0; streams],
            commands: 0,
            dequeued: 0,
        }),
    });
    let lanes = (0..streams)
        .map(|_| {
            Arc::new(StreamLane {
                shared: shared.clone(),
                state: Mutex::new(LaneState { stream: None, spare: None, pcm_scratch: Vec::new() }),
                jobs: offload::Jobs::default(),
            })
        })
        .collect();
    let connection = Box::new(Connection {
        memory,
        layout,
        per_stream: input.commands_per_stream,
        shared,
        lanes,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    // Queued commands read and write the connection's memory and set its
    // event: all done before either goes.
    for lane in &connection.lanes {
        lane.jobs.wait_below(0);
    }
    if connection.shared.event != 0 {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.shared.event as HANDLE) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let stream = id.stream as usize;
    let Some(lane) = connection.lanes.get(stream) else {
        return INVALID_STREAM;
    };
    let shared = &connection.shared;
    let mut results = lock(&shared.results);
    if results.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let read = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let activate = unsafe { command.cast::<Activate>().read_unaligned() };
            Command::Activate { channels: activate.channels, start_pitch: activate.start_pitch }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset { decoder_only: id.options & RESET_DECODER != 0 },
        NOTIFY => Command::Notify,
        // SAFETY: a process command is this struct.
        PROCESS => Command::Process(unsafe { command.cast::<Process>().read_unaligned() }),
        _ => return INVALID_COMMAND,
    };
    let ordinal = results.first + results.entries.len() as u64;
    let result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    results.entries.push_back(Entry { result, ready: false, signal: id.options & SIGNAL != 0, signalled: false });
    results.queued[stream] += 1;
    results.commands = results.commands.wrapping_add(1);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(results.commands) };
    }
    // Queued under the results' lock: a stream's commands run in the order
    // of their places.
    let schedule = lane.jobs.push(Job { ordinal, command: read, result });
    drop(results);
    if schedule {
        POOL.schedule(lane.clone());
    }
    S_OK
}

impl offload::Lane for StreamLane {
    fn run_one(&self) -> bool {
        if let Some(Job { ordinal, command, mut result }) = self.jobs.pop() {
            self.run(&command, &mut result);
            self.shared.complete(ordinal, result);
        }
        self.jobs.finish()
    }
}

impl StreamLane {
    /// Runs one command of the stream into `result`.
    fn run(&self, command: &Command, result: &mut ApuResult) {
        let shared = &*self.shared;
        let mut state = lock(&self.state);
        let LaneState { stream: slot, spare, pcm_scratch } = &mut *state;
        match *command {
            Command::Activate { channels, start_pitch } => {
                result.error = if slot.is_some() {
                    ALREADY_ACTIVE
                } else if let Some(mut kept) = spare.take_if(|kept| kept.channels == channels as usize) {
                    // The stream of the activation before, as a new one
                    // would be: nothing is allocated.
                    kept.restart(start_pitch);
                    *slot = Some(kept);
                    S_OK
                } else {
                    match Stream::new(shared.process, channels, start_pitch) {
                        Some(s) => {
                            *slot = Some(s);
                            S_OK
                        }
                        None => {
                            tracing::warn!(stream = { result.id.stream }, channels, process = shared.process, "audio decoder: a stream of these channels is not taken");
                            E_INVALIDARG
                        }
                    }
                };
            }
            Command::Deactivate => {
                if let Some(kept) = slot.take() {
                    *spare = Some(kept);
                }
            }
            Command::Reset { decoder_only } => {
                if let Some(s) = slot {
                    s.reset(decoder_only);
                }
            }
            Command::Notify => {}
            Command::Process(command) => match slot {
                Some(Stream { decoder: Some(d), converter: None, .. }) => {
                    process(d, shared.options, &command, pcm_scratch, result);
                }
                Some(s) => s.convert(shared, &command, pcm_scratch, result),
                None => result.error = INVALID_STREAM,
            },
        }
    }
}

impl Results {
    /// Puts the result of the command at `ordinal` in its place; true if
    /// the connection's event is to be set: a command that asked for it has
    /// its result ready with all before it.
    fn store(&mut self, ordinal: u64, result: ApuResult) -> bool {
        let Some(entry) = ordinal.checked_sub(self.first).and_then(|i| self.entries.get_mut(i as usize)) else {
            return false;
        };
        entry.result = result;
        entry.ready = true;
        let mut fire = false;
        for entry in self.entries.iter_mut().take_while(|e| e.ready) {
            if entry.signal && !entry.signalled {
                entry.signalled = true;
                fire = true;
            }
        }
        fire
    }
}

impl Shared {
    fn complete(&self, ordinal: u64, result: ApuResult) {
        let fire = lock(&self.results).store(ordinal, result);
        // The result is in its place: a waiter the event wakes finds it,
        // and does not wait for the lock.
        if fire && self.event != 0 {
            // SAFETY: our event, open until the connection's commands are done.
            unsafe { SetEvent(self.event as HANDLE) };
        }
    }
}

/// An active stream: its Opus decoder (decoding kinds) and its converter
/// (converting kinds).
struct Stream {
    channels: usize,
    decoder: Option<Decoder>,
    converter: Option<Converter>,
}

impl Stream {
    fn new(process: u32, channels: u32, start_pitch: f32) -> Option<Stream> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        let decoder = match process {
            CONVERT_PCM => None,
            _ => Some(Decoder::new(channels)?),
        };
        let converter = (process != DECODE_OPUS).then(|| Converter::new(channels, start_pitch));
        Some(Stream { channels, decoder, converter })
    }

    /// A deactivated stream made as [`Stream::new`] makes one, for an
    /// activation with the same channels: the decoder's history, the
    /// converter's queues and cursors and its pitch all start over; the
    /// queues keep their room.
    fn restart(&mut self, start_pitch: f32) {
        if let Some(c) = &mut self.converter {
            c.start_pitch = Converter::first_pitch(start_pitch);
        }
        self.reset(false);
    }

    /// Back to as activated: the decoder and the converter, or with
    /// `XApuCommandOptions::Decoder` the decoder only.
    fn reset(&mut self, decoder_only: bool) {
        if let Some(d) = &mut self.decoder {
            d.reset();
        }
        if let Some(c) = &mut self.converter
            && !decoder_only
        {
            c.reset();
        }
    }

    /// One command of a converting kind: its frames (an Opus packet decoded,
    /// from `first_frame` on and at most `frame_count`, or the title's float
    /// PCM) go into the converter, and a whole output of converted frames
    /// comes out once there is one (all there is, with `Flush`).
    fn convert(
        &mut self,
        connection: &Shared,
        command: &Process,
        pcm: &mut Vec<f32>,
        result: &mut ApuResult,
    ) {
        let Some(converter) = &mut self.converter else {
            result.error = INVALID_STREAM;
            return;
        };
        let channels = converter.channels;
        let (input, input_length) = (command.input, command.input_length);
        let (output, output_length) = (command.output, command.output_length);
        (result.input, result.input_length, result.output) = (input, input_length, output);
        if output.is_null() || (input_length > 0 && input.is_null()) {
            result.error = E_INVALIDARG;
            return;
        }
        let chunk = connection.chunk;
        let (target, ramp, max_held) = (command.target_pitch, command.pitch_ramp, chunk.max(1).saturating_mul(HELD_OUTPUTS));
        let used_here = if input_length > 0 {
            // SAFETY: non-null `input` in the title's connection memory with `input_length > 0`.
            let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
            match &mut self.decoder {
                Some(decoder) => {
                    let Some(kept) = decode_into_scratch(
                        decoder,
                        bytes,
                        pcm,
                        command.first_frame,
                        command.frame_count as usize,
                    ) else {
                        result.error = BAD_PACKET;
                        return;
                    };
                    let frames = |r: std::ops::Range<usize>, input: &mut Vec<f32>| {
                        input.extend_from_slice(&kept[r.start * channels..r.end * channels]);
                    };
                    converter.feed(kept.len() / channels, frames, target, ramp, max_held)
                }
                None => {
                    let chunks = bytes.as_chunks::<4>().0;
                    let count = chunks.len() / channels;
                    if connection.options & DEINTERLEAVED_INPUT != 0 && channels == 2 {
                        let frames = |r: std::ops::Range<usize>, input: &mut Vec<f32>| {
                            for i in r {
                                input.push(f32::from_le_bytes(chunks[i]));
                                input.push(f32::from_le_bytes(chunks[count + i]));
                            }
                        };
                        converter.feed(count, frames, target, ramp, max_held)
                    } else {
                        let frames = |r: std::ops::Range<usize>, input: &mut Vec<f32>| {
                            input.extend(
                                chunks[r.start * channels..r.end * channels]
                                    .iter()
                                    .map(|b| f32::from_le_bytes(*b)),
                            );
                        };
                        converter.feed(count, frames, target, ramp, max_held)
                    }
                }
            }
        } else {
            converter.run(target, ramp, max_held)
        };

        let deinterleaved = connection.options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
        let ready = converter.output_frames();
        let flush = command.id.options & FLUSH != 0;
        let mut give = if ready >= chunk { chunk } else if flush { ready } else { 0 };
        // Room: a deinterleaved output has its second channel at `chunk`.
        let room = output_length as usize / 4;
        give = give.min(if deinterleaved { room.saturating_sub(chunk).min(chunk) } else { room / channels });
        // SAFETY: inside the title's output buffer of `output_length` bytes
        // (checked against `room` above), written as bytes: it need not be
        // aligned.
        let write = |at: usize, v: f32| unsafe { output.add(at * 4).cast::<[u8; 4]>().write_unaligned(v.to_le_bytes()) };
        // `give` is at most `ready`: that many frames are kept.
        let n = give * channels;
        let given = &converter.output[converter.output_head..][..n];
        if deinterleaved {
            for (i, pair) in given.chunks_exact(2).enumerate() {
                write(i, pair[0]);
                write(chunk + i, pair[1]);
            }
        } else {
            // The kept samples' bytes in order: on this little-endian
            // machine `to_le_bytes` of an `f32` is its bytes in memory.
            // SAFETY: the title's output has room for `n` samples (checked
            // against `room` above), as bytes.
            unsafe { std::ptr::copy_nonoverlapping(given.as_ptr().cast::<u8>(), output, n * 4) };
        }
        converter.output_head += n;
        compact(&mut converter.output, &mut converter.output_head);
        let left = converter.output_frames();
        result.frames = give as u32;
        result.output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => ((chunk + give) * 4) as u32,
            _ => (give * channels * 4) as u32,
        };
        result.pitch = converter.pitch;
        result.state = (u32::from(give > 0) * OUTPUT_READY)
            | if left >= chunk { MORE_OUTPUT_AVAILABLE } else { NEED_MORE_INPUT };
        // As u16s: converted frames kept, input frames converted by this
        // command, an internal value, input frames kept unconverted.
        let kept = converter.input_frames() as u64;
        result.state_data = (left as u64).min(0xffff) | (used_here as u64).min(0xffff) << 16 | kept.min(0xffff) << 48;
    }
}

/// `XApuStateOptions`.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;
/// Whole outputs a stream converts ahead of the title; past them its input
/// waits unconverted.
const HELD_OUTPUTS: usize = 8;
/// Input frames a stream holds unconverted (a second at 48 kHz); a
/// command's frames past them are dropped ([`Converter::feed`]).
const HELD_INPUT_FRAMES: usize = 48_000;

/// A stream's sample-rate converter: `pitch` input frames per output frame,
/// read between neighbouring input frames (linear), the pitch moving toward
/// each command's target by its ramp rate per output frame.
///
/// What it holds is bounded: converted frames up to [`HELD_OUTPUTS`]
/// outputs (`run` stops there; the rest of the input waits), input up to
/// [`HELD_INPUT_FRAMES`]. A title that sends input faster than it takes
/// outputs out (or at a pitch that makes more frames than it takes) fills
/// both; then a command's input frames that do not fit are dropped, the
/// newest. A command's input is converted as it is taken, so only what is
/// left with both full is dropped. The dropped frames count as taken (the
/// command succeeds); none of them is converted or kept.
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved, starting at `input_head`),
    /// and where in them the next output frame is read.
    input: Vec<f32>,
    input_head: usize,
    pos: f64,
    /// Converted frames not given out yet (interleaved, starting at
    /// `output_head`).
    output: Vec<f32>,
    output_head: usize,
}

impl Converter {
    /// The pitch a stream starts at for the one the title gave.
    fn first_pitch(start_pitch: f32) -> f32 {
        if start_pitch.is_finite() { start_pitch.clamp(*PITCHES.start(), *PITCHES.end()) } else { 1.0 }
    }

    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = Self::first_pitch(start_pitch);
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::new(),
            input_head: 0,
            pos: 0.0,
            output: Vec::new(),
            output_head: 0,
        }
    }

    fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.input_head = 0;
        self.pos = 0.0;
        self.output.clear();
        self.output_head = 0;
    }

    fn input_frames(&self) -> usize {
        (self.input.len() - self.input_head) / self.channels
    }

    fn output_frames(&self) -> usize {
        (self.output.len() - self.output_head) / self.channels
    }

    /// Takes a command's `count` input frames (`frames` appends a range of
    /// them to the held input) and converts ([`Converter::run`]) as it goes:
    /// as many frames as the held input has room for, a run, and again,
    /// until all are taken or a run leaves the held input full (the
    /// converted frames are at `max_held`). The frames left then are
    /// dropped. The input frames used up.
    fn feed(
        &mut self,
        count: usize,
        mut frames: impl FnMut(std::ops::Range<usize>, &mut Vec<f32>),
        target: f32,
        ramp: f32,
        max_held: usize,
    ) -> usize {
        let (mut next, mut used) = (0, 0);
        loop {
            let fit = HELD_INPUT_FRAMES.saturating_sub(self.input_frames()).min(count - next);
            self.input.reserve(fit * self.channels);
            frames(next..next + fit, &mut self.input);
            next += fit;
            used += self.run(target, ramp, max_held);
            // All taken, or no room made by the run: nothing more will be.
            if next == count || self.input_frames() >= HELD_INPUT_FRAMES {
                return used;
            }
        }
    }

    /// Converts as far as the input reaches (an output frame needs the
    /// input frame after its position) while fewer than `max_held` frames
    /// wait to be given out; the input frames used up. A target that is no
    /// finite number keeps the pitch; such a ramp is none (the pitch goes
    /// straight to the target).
    // shortcut: linear interpolation, not the hardware's filter.
    fn run(&mut self, target: f32, ramp: f32, max_held: usize) -> usize {
        let channels = self.channels;
        let active = &self.input[self.input_head..];
        let frames = active.len() / channels;
        let target = if target.is_finite() { target.clamp(*PITCHES.start(), *PITCHES.end()) } else { self.pitch };
        let ramp = if ramp.is_finite() { ramp.abs() } else { 0.0 };
        let max_samples = max_held.saturating_mul(channels);
        // At pitch 1 from a whole frame, with no ramp, every output frame is
        // the input frame at its position: the loop's arithmetic over the
        // span at once, the position and pitch left as the loop leaves them.
        if self.pitch == 1.0 && target == 1.0 && ramp == 0.0 && self.pos.to_bits() == 0 && frames > 1 {
            let held = self.output.len() - self.output_head;
            let used = (frames - 1).min(max_samples.saturating_sub(held).div_ceil(channels));
            self.output.extend_from_slice(&active[..used * channels]);
            self.input_head += used * channels;
            compact(&mut self.input, &mut self.input_head);
            return used;
        }
        // The loop with the channel count a constant for mono and stereo.
        match channels {
            1 => self.interpolate(1, frames, target, ramp, max_samples),
            2 => self.interpolate(2, frames, target, ramp, max_samples),
            n => self.interpolate(n, frames, target, ramp, max_samples),
        }
        let used = (self.pos as usize).min(frames);
        self.input_head += used * channels;
        self.pos -= used as f64;
        compact(&mut self.input, &mut self.input_head);
        used
    }

    /// [`Converter::run`]'s loop: an output frame read between the input
    /// frames either side of the position, which moves on by the pitch,
    /// while the input reaches and fewer than `max_samples` wait. The
    /// output has room reserved first for every frame the input reaches at
    /// the slowest pitch the ramp passes, so a push does not grow it.
    #[inline(always)]
    fn interpolate(&mut self, channels: usize, frames: usize, target: f32, ramp: f32, max_samples: usize) {
        let active = &self.input[self.input_head..];
        let (mut pos, mut pitch) = (self.pos, self.pitch);
        let max_len = self.output_head.saturating_add(max_samples);
        let slowest = f64::from(pitch.min(target).max(*PITCHES.start()));
        let ahead = (((frames as f64 - 1.0 - pos) / slowest).max(0.0) as usize).saturating_add(2);
        self.output.reserve(ahead.saturating_mul(channels).min(max_len.saturating_sub(self.output.len())));
        while (pos as usize) + 1 < frames && self.output.len() < max_len {
            let i = pos as usize;
            let t = (pos - i as f64) as f32;
            for c in 0..channels {
                let (a, b) = (active[i * channels + c], active[(i + 1) * channels + c]);
                self.output.push(a + (b - a) * t);
            }
            pos += f64::from(pitch);
            // No ramp: straight to the target.
            pitch = if ramp == 0.0 {
                target
            } else if pitch < target {
                (pitch + ramp).min(target)
            } else {
                (pitch - ramp).max(target)
            };
        }
        (self.pos, self.pitch) = (pos, pitch);
    }
}

/// Reclaims the used-up prefix of `buf` (before `head`) without shifting on
/// every command: clears it when all is used up, or moves the rest down
/// once at least half is.
fn compact(buf: &mut Vec<f32>, head: &mut usize) {
    if *head == 0 {
        return;
    }
    let remaining = buf.len() - *head;
    if remaining == 0 {
        buf.clear();
        *head = 0;
    } else if *head * 2 >= buf.len() {
        buf.copy_within(*head.., 0);
        buf.truncate(remaining);
        *head = 0;
    }
}

/// A stream's Opus decoder, which looks a packet up first among those
/// decoded before after the same packets since a reset ([`DECODED`]).
///
/// What a packet decodes to depends on the packet and the decoder's history
/// alone, and the history is the packets decoded since the decoder was made
/// or reset (`OpusDecoder::reset_state` is a new decoder, opus-pure's
/// documentation says). The title starts a stream with every sound and
/// plays the same sounds again and again: a flight on the heavy GPU track
/// had it activate about 420 streams and decode 8,600 packets a second,
/// 176 streams' worth of 48 kHz audio, a quarter of a processor in all.
/// A packet found is copied, not decoded; the decoder decodes the packets it
/// skipped (`behind`) only when a packet is not found and its history is
/// needed.
struct Decoder {
    opus: OpusDecoder,
    /// The node of [`DECODED`] the history stands at, while every packet
    /// since the reset was found there or put there.
    at: Option<u32>,
    /// The packets found since the decoder last decoded, in order.
    behind: Vec<Arc<[u8]>>,
}

/// Packets decoded, by the history they were decoded after: a tree whose
/// root for a channel count is a new decoder (node `channels - 1`), and
/// whose child of a node for a packet is the history with that packet
/// added, with what the packet decoded to. Shared by every connection's
/// streams; it stops growing at [`DECODED_MOST`] bytes.
struct Decoded {
    nodes: Vec<std::collections::HashMap<Arc<[u8]>, Child>>,
    bytes: usize,
}

struct Child {
    node: u32,
    pcm: Arc<[f32]>,
}

/// The decoded samples and packets [`DECODED`] keeps, at most.
const DECODED_MOST: usize = 256 << 20;
/// A node's own bytes beside its samples and packet: its map, its entry in
/// its parent's, and the two allocations' headers.
const NODE_BYTES: usize = 128;

static DECODED: std::sync::LazyLock<Mutex<Decoded>> = std::sync::LazyLock::new(|| {
    Mutex::new(Decoded { nodes: vec![Default::default(), Default::default()], bytes: 0 })
});

impl Decoder {
    fn new(channels: usize) -> Option<Decoder> {
        let opus = OpusDecoder::new(48_000, channels).ok()?;
        Some(Decoder { opus, at: Some(channels as u32 - 1), behind: Vec::new() })
    }

    fn channels(&self) -> usize {
        self.opus.channels()
    }

    /// Back to a new decoder's history.
    fn reset(&mut self) {
        let _ = self.opus.reset_state();
        self.at = Some(self.channels() as u32 - 1);
        self.behind.clear();
    }

    /// Decodes `packet` into `pcm` (room for [`MAX_FRAMES`]); the frames it
    /// gave, or `None` for a bad packet.
    fn decode(&mut self, packet: &[u8], pcm: &mut [f32]) -> Option<usize> {
        let channels = self.channels();
        if let Some(at) = self.at {
            let decoded = lock(&DECODED);
            if let Some((key, child)) = decoded.nodes[at as usize].get_key_value(packet) {
                pcm[..child.pcm.len()].copy_from_slice(&child.pcm);
                self.behind.push(key.clone());
                self.at = Some(child.node);
                return Some(child.pcm.len() / channels);
            }
        }
        // Not found: the decoder takes the packets it skipped (each decoded
        // before after the same history, so as then), then this one.
        for skipped in self.behind.drain(..) {
            let _ = self.opus.decode(&skipped, MAX_FRAMES, pcm);
        }
        let Ok(frames) = self.opus.decode(packet, MAX_FRAMES, pcm) else {
            self.at = None;
            return None;
        };
        if let Some(at) = self.at {
            let pcm = &pcm[..frames * channels];
            let mut decoded = lock(&DECODED);
            let Decoded { nodes, bytes } = &mut *decoded;
            self.at = if let Some(child) = nodes[at as usize].get(packet) {
                // Another stream put it there meanwhile.
                Some(child.node)
            } else if *bytes + pcm.len() * 4 + packet.len() + NODE_BYTES <= DECODED_MOST {
                *bytes += pcm.len() * 4 + packet.len() + NODE_BYTES;
                let node = nodes.len() as u32;
                nodes.push(Default::default());
                nodes[at as usize].insert(packet.into(), Child { node, pcm: pcm.into() });
                Some(node)
            } else {
                None
            };
        }
        Some(frames)
    }
}

/// Decodes one Opus packet into `pcm`, returning the requested frame slice
/// (`first_frame..`, at most `max_frames` frames), or `None` on a bad packet.
fn decode_into_scratch<'a>(
    decoder: &mut Decoder,
    packet: &[u8],
    pcm: &'a mut Vec<f32>,
    first_frame: u32,
    max_frames: usize,
) -> Option<&'a [f32]> {
    let channels = decoder.channels();
    let needed = MAX_FRAMES * channels;
    if pcm.len() < needed {
        pcm.resize(needed, 0.0);
    }
    let decoded = decoder.decode(packet, &mut pcm[..needed])?;
    let first = (first_frame as usize).min(decoded);
    let count = (decoded - first).min(max_frames);
    Some(&pcm[first * channels..(first + count) * channels])
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut Decoder,
    options: u32,
    command: &Process,
    pcm: &mut Vec<f32>,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let max_frames = (command.frame_count as usize).min(output_length as usize / (4 * channels));
    let Some(kept) = decode_into_scratch(decoder, packet, pcm, command.first_frame, max_frames) else {
        result.error = BAD_PACKET;
        return;
    };
    let frames = kept.len() / channels;
    let bytes = kept.len() * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut results = lock(&unsafe { &*handle }.shared.results);
    // In the order queued: none while the first is still running.
    if !results.entries.front().is_some_and(|e| e.ready) {
        return PENDING_RESULTS;
    }
    let Some(Entry { result, .. }) = results.entries.pop_front() else {
        return PENDING_RESULTS;
    };
    results.first += 1;
    let stream = result.id.stream as usize;
    results.queued[stream] -= 1;
    results.dequeued = results.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let results = lock(&unsafe { &*handle }.shared.results);
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(results.dequeued) };
    }
    results.entries.iter().take_while(|e| e.ready).count() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `count` packets of 20 ms at 48 kHz: a tone of `hz` with a little
    /// noise, coded for `application`.
    fn packets(channels: usize, hz: f32, application: opus_pure::Application, count: usize) -> Vec<Vec<u8>> {
        let mut encoder = opus_pure::OpusEncoder::new(48_000, channels, application).unwrap();
        let mut seed = 1u32;
        let mut out = Vec::new();
        for p in 0..count {
            let pcm: Vec<f32> = (0..960 * channels)
                .map(|i| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let t = (p * 960 + i / channels) as f32 / 48_000.0;
                    0.4 * (t * hz * std::f32::consts::TAU).sin() + (seed >> 8) as f32 / (1u32 << 24) as f32 * 0.05
                })
                .collect();
            let mut packet = vec![0u8; 1500];
            let len = encoder.encode(&pcm, 960, &mut packet).unwrap();
            packet.truncate(len);
            out.push(packet);
        }
        out
    }

    /// What a new `OpusDecoder` gives for `packets`, in order.
    fn plain(channels: usize, packets: &[Vec<u8>]) -> Vec<Vec<f32>> {
        let mut d = OpusDecoder::new(48_000, channels).unwrap();
        let mut pcm = vec![0.0; MAX_FRAMES * channels];
        packets
            .iter()
            .map(|p| {
                let frames = d.decode(p, MAX_FRAMES, &mut pcm).unwrap();
                pcm[..frames * channels].to_vec()
            })
            .collect()
    }

    /// Packets found in [`DECODED`] give what decoding gives, bit for bit:
    /// a sound played again (found throughout), one that shares the start of
    /// another and then parts from it (the decoder catches up on the packets
    /// it skipped), and the same after a reset.
    #[test]
    fn found_packets_decode_as_decoded() {
        for (channels, application) in [(1, opus_pure::Application::Voip), (2, opus_pure::Application::Audio)] {
            let a = packets(channels, 440.0, application, 24);
            let b = packets(channels, 660.0, application, 24);
            let parted: Vec<Vec<u8>> = a[..12].iter().chain(&b[12..]).cloned().collect();
            let mut decoder = Decoder::new(channels).unwrap();
            let mut pcm = vec![0.0; MAX_FRAMES * channels];
            for sound in [&a, &a, &parted, &parted, &a] {
                decoder.reset();
                for (packet, want) in sound.iter().zip(plain(channels, sound)) {
                    let frames = decoder.decode(packet, &mut pcm).unwrap();
                    assert!(pcm[..frames * channels].iter().map(|s| s.to_bits()).eq(want.iter().map(|s| s.to_bits())));
                }
            }
        }
    }
}
