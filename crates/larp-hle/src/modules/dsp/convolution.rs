//! Partitioned overlap-save frequency-domain convolution for mono 1024-sample
//! `chad.dll` reverb streams.
//!
//! The impulse response's layout is read, not documented: each 1024-frame
//! partition is 2048 floats, bins 0 to 1023 of the 2048-point spectrum of
//! that partition zero-padded, real and imaginary interleaved, with bin 0's
//! imaginary slot holding the real Nyquist bin (a real partition's DC has no
//! imaginary part; packed real spectra keep Nyquist there). Each block is
//! transformed with the block before it (`[previous, input]`) and the second
//! half of the inverse kept, which is the whole linear convolution of the
//! stream with that response (overlap-save).

use super::fft::{
    CFFT_HALF, FFT_SIZE, HALF_BINS, IFFT_SCALE, Spectrum, bit_reverse_swap, c2r_pack, fft_plan,
    fft1024, pack_input, r2c_unpack,
};
use super::{BLOCK_SIZE, CONVOLUTION, StreamDesc};

const IR_SENTINEL: u32 = 0xFFFF_ACE1;

/// The longest impulse response read, in floats (2 MiB: 256 partitions,
/// 5.4 s at 48 kHz; the title's longest is 243,712 floats, 2.5 s). A
/// stream that says it has more is not convolved and gives silence,
/// instead of a read of up to 16 GiB past the response.
const MAX_IR_FLOATS: u32 = 0x8_0000;

/// Circular ring index `delay` partitions behind `head` (`0 <= delay < len`).
#[inline(always)]
fn ring_slot(head: usize, len: usize, delay: usize) -> usize {
    if head >= delay {
        head - delay
    } else {
        head + len - delay
    }
}

#[inline(always)]
fn ring_next(head: usize, len: usize) -> usize {
    if head + 1 == len { 0 } else { head + 1 }
}

pub(super) struct ConvolutionState {
    ir_partitions: Vec<Spectrum>,
    num_partitions: usize,
    ring: Vec<Spectrum>,
    ring_head: usize,
    fft_buf: Box<Spectrum>,
    /// The last block processed: the first half of the next transform.
    previous: Box<[f32; BLOCK_SIZE]>,
}

impl ConvolutionState {
    /// Parses a partitioned frequency-domain IR for mono 1024-sample convolution.
    pub(super) fn from_desc(desc: &StreamDesc) -> Option<Self> {
        let (kind, frames, channels, ir_floats, ir) = (
            desc.kind,
            desc.frames,
            desc.channels,
            desc.ir_floats,
            desc.ir,
        );
        if kind != CONVOLUTION
            || channels != 1
            || frames != BLOCK_SIZE as u32
            || ir.is_null()
            || ir_floats > MAX_IR_FLOATS
        {
            return None;
        }
        let mut num_partitions = (ir_floats as usize) / FFT_SIZE;
        if num_partitions == 0 {
            return None;
        }
        // The title's IR is f32-aligned, the same contract as Command.input/output.
        // SAFETY: num_partitions * FFT_SIZE floats of the title's, per StreamDesc.
        let ir_slice = unsafe { std::slice::from_raw_parts(ir, num_partitions * FFT_SIZE) };
        if ir_slice[(num_partitions - 1) * FFT_SIZE].to_bits() == IR_SENTINEL {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let mut ir_partitions = Vec::with_capacity(num_partitions);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            let mut spec = Spectrum::ZERO;
            for b in 0..HALF_BINS {
                spec.re[b] = part[2 * b];
                spec.im[b] = part[2 * b + 1];
            }
            ir_partitions.push(spec);
        }
        Some(Self {
            ir_partitions,
            num_partitions,
            ring: vec![Spectrum::ZERO; num_partitions],
            ring_head: 0,
            fft_buf: Box::new(Spectrum::ZERO),
            previous: Box::new([0.0; BLOCK_SIZE]),
        })
    }

    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let input: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
        let output: &mut [f32; BLOCK_SIZE] = (&mut output[..BLOCK_SIZE]).try_into().unwrap();

        let plan = fft_plan();
        // A sample that is not finite is silence: once in the spectra ring
        // it would turn every output sample to NaN for as many blocks as the
        // response has partitions.
        let mut clean = [0.0f32; BLOCK_SIZE];
        for (c, &s) in clean.iter_mut().zip(input) {
            *c = if s.is_finite() { s } else { 0.0 };
        }
        pack_input(&self.previous, &clean, &mut self.fft_buf, plan);
        *self.previous = clean;
        fft1024::<false, true>(&mut self.fft_buf, plan);
        r2c_unpack(&self.fft_buf, &mut self.ring[self.ring_head], plan);

        let n = self.num_partitions;
        let head = self.ring_head;
        // Bin 0 holds two real bins (DC, and Nyquist in its imaginary
        // slot): each is multiplied on its own, not as one complex bin.
        let (mut dc, mut nyquist);
        {
            let x0 = &self.ring[head];
            let h0 = &self.ir_partitions[0];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] = x0.re[b] * h0.re[b] - x0.im[b] * h0.im[b];
                self.fft_buf.im[b] = x0.re[b] * h0.im[b] + x0.im[b] * h0.re[b];
            }
            (dc, nyquist) = (x0.re[0] * h0.re[0], x0.im[0] * h0.im[0]);
        }
        for k in 1..n {
            let x_part = &self.ring[ring_slot(head, n, k)];
            let ir_part = &self.ir_partitions[k];
            for b in 0..HALF_BINS {
                self.fft_buf.re[b] += x_part.re[b] * ir_part.re[b] - x_part.im[b] * ir_part.im[b];
                self.fft_buf.im[b] += x_part.re[b] * ir_part.im[b] + x_part.im[b] * ir_part.re[b];
            }
            dc += x_part.re[0] * ir_part.re[0];
            nyquist += x_part.im[0] * ir_part.im[0];
        }
        (self.fft_buf.re[0], self.fft_buf.im[0]) = (dc, nyquist);
        self.ring_head = ring_next(head, n);

        c2r_pack(&mut self.fft_buf, plan);
        bit_reverse_swap(&mut self.fft_buf, plan);
        fft1024::<true, false>(&mut self.fft_buf, plan);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK_SIZE as f32);
        for j in 0..CFFT_HALF {
            let i0 = 2 * j;
            let i1 = i0 + 1;
            let g0 = gain_start + gain_step * (i0 as f32);
            let g1 = gain_start + gain_step * (i1 as f32);
            output[i0] = self.fft_buf.re[CFFT_HALF + j] * IFFT_SCALE * g0;
            output[i1] = self.fft_buf.im[CFFT_HALF + j] * IFFT_SCALE * g1;
        }
    }
}

