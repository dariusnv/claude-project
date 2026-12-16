//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. A convolution stream's commands complete on a thread of ours
//! (`super::offload`; two threads at most, a stream's blocks in order),
//! not inside the title's submission: the title's thread copies the input
//! and goes on, and waits only while two of the stream's blocks are still
//! not done (from fablinoo/kelvaroq@0.3.1-test.46,
//! `crates/kelvaroq-hle/src/modules/media/dsp.rs`, GPL-3.0-or-later, the
//! Kelvaroq contributors). The other streams' commands, which only write
//! silence, complete when submitted.
//!
//! Mono 1024-sample convolution streams are computed on the CPU using
//! partitioned frequency-domain convolution ([`convolution`]) with a 1024-point
//! real-to-complex and complex-to-real FFT ([`fft`]). Unsupported stream kinds,
//! channel counts, or block sizes output silence.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

mod convolution;
mod fft;

use convolution::ConvolutionState;

use super::offload;
use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

const BLOCK_SIZE: usize = 1024;

/// The most blocks of one stream queued and not done: a submission past
/// them waits for one.
const IN_FLIGHT_MOST: usize = 2;

/// The threads that convolve: one for every 8 logical processors, at most 2.
static POOL: offload::Pool = offload::Pool::new("DSP convolver", 8, 2);

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls from other threads: atomics, so
/// a poll never races a submission.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: AtomicU32,
    result: AtomicI32,
}

const _: () = {
    assert!(size_of::<Status>() == 16);
    assert!(std::mem::offset_of!(Status, completed) == 4);
    assert!(std::mem::offset_of!(Status, result) == 12);
};

pub struct Stream {
    dsp: *mut Dsp,
    lane: Arc<StreamLane>,
}

/// A stream's state, shared with the thread that computes its blocks.
struct StreamLane {
    frames: u32,
    channels: u32,
    /// The stream convolves: its blocks are computed on a thread of ours.
    offload: bool,
    /// The last ticket handed out. Submissions of one stream from several
    /// threads take turns: tickets go up one by one and are queued in that
    /// order.
    last: Mutex<u32>,
    /// One block at a time: the convolution's state is never raced, and
    /// each output is whole before `completed` says so.
    convolution: Mutex<Option<ConvolutionState>>,
    status: Box<Status>,
    jobs: offload::Jobs<Block>,
}

/// A submitted block waiting for its thread: the input copied (the title
/// may reuse its buffer once the submission returns), the output where the
/// title wants it.
struct Block {
    ticket: u32,
    input: Option<Box<[f32]>>,
    output: usize,
    gains: [f32; 2],
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let convolution = ConvolutionState::from_desc(desc);
    let new = Box::new(Stream {
        dsp,
        lane: Arc::new(StreamLane {
            frames: desc.frames,
            channels: desc.channels,
            offload: convolution.is_some(),
            last: Mutex::new(0),
            convolution: Mutex::new(convolution),
            status: Box::new(Status {
                submitted: AtomicU32::new(0),
                completed: AtomicU32::new(0),
                reserved: AtomicU32::new(0),
                result: AtomicI32::new(S_OK),
            }),
            jobs: offload::Jobs::default(),
        }),
    });
    let status_block = std::ptr::from_ref::<Status>(&new.lane.status);
    // SAFETY: checked non-null; the stream lives until `XDspDeactivate`,
    // and the status block is its lane's own box, which lives as long.
    unsafe {
        status.write(status_block);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // Its queued blocks write into the title's buffers and its status
    // block: all done before either goes.
    stream.lane.jobs.wait_below(0, "a DSP stream's deactivation");
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Takes one block: a mono 1024-sample convolution is queued for a thread
/// of ours, which computes it and publishes completion; unsupported modes
/// write silence and complete here.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    super::audio::flush_denormals();
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command; shared, as
    // other threads poll its status.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let lane = &stream.lane;
    let mut last = lane.last.lock().unwrap_or_else(|e| e.into_inner());
    let next = last.wrapping_add(1);
    *last = next;
    lane.status.submitted.store(next, Ordering::Release);
    // SAFETY: mono 1024-sample convolution stream; the title provides one
    // `BLOCK_SIZE` input block.
    let input = (!command.input.is_null() && lane.offload)
        .then(|| unsafe { std::slice::from_raw_parts(command.input, BLOCK_SIZE) });
    if lane.offload {
        lane.jobs.wait_below(IN_FLIGHT_MOST, "a DSP submit");
        let block = Block { ticket: next, input: input.map(Into::into), output: command.output as usize, gains: command.gains };
        if lane.jobs.push(block) && !POOL.schedule(lane.clone()) {
            // No thread of ours: computed here, as it always was.
            while offload::Lane::run_one(&**lane) {}
        }
    } else {
        lane.compute(None, command.output, command.gains);
        lane.publish(next);
    }
    drop(last);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

impl StreamLane {
    /// One block into `output`: the convolution of `input`, or silence
    /// (no convolution, or no input).
    fn compute(&self, input: Option<&[f32]>, output: *mut f32, gains: [f32; 2]) {
        if output.is_null() {
            return;
        }
        let mut convolution = self.convolution.lock().unwrap_or_else(|e| e.into_inner());
        match (convolution.as_mut(), input) {
            (Some(conv), Some(input)) => {
                // SAFETY: mono 1024-sample convolution stream; the title
                // provides one `BLOCK_SIZE` output block, its own until the
                // command completes.
                let output = unsafe { std::slice::from_raw_parts_mut(output, BLOCK_SIZE) };
                conv.process(input, output, gains);
            }
            _ => {
                let samples = (self.frames * self.channels) as usize;
                // SAFETY: the title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, samples) };
            }
        }
    }

    fn publish(&self, ticket: u32) {
        self.status.result.store(S_OK, Ordering::Relaxed);
        // Release: the output and the result are seen before the ticket is.
        self.status.completed.store(ticket, Ordering::Release);
    }
}

impl offload::Lane for StreamLane {
    fn run_one(&self) -> bool {
        if let Some(block) = self.jobs.pop() {
            let output = block.output as *mut f32;
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.compute(block.input.as_deref(), output, block.gains);
            }));
            if ran.is_err() && !output.is_null() {
                tracing::error!("audio DSP: a block panicked on its thread; it goes out silent");
                // SAFETY: the title's output buffer holds one block of the stream.
                unsafe { std::ptr::write_bytes(output, 0, (self.frames * self.channels) as usize) };
            }
            self.publish(block.ticket);
        }
        self.jobs.finish()
    }
}

pub(crate) fn module() -> HleModule {
    HleModule {
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

