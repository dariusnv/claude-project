//! Partitioned overlap-save frequency-domain convolution for mono 1024-sample
//! `chad.dll` reverb streams.
//!
//! The impulse response's layout is read, not documented: each partition is
//! 2048 floats, bins 0 to 1023 of the 2048-point spectrum of a 2048-frame
//! piece of the response, real and imaginary interleaved, with bin 0's
//! imaginary slot the real Nyquist bin (0 in the title's responses). The
//! pieces overlap by half: partition 0's second half is partition 1's first
//! (measured on the title's responses in larpcity/larp#5131). So each block
//! is transformed alone, zero-padded, and the second half of the inverse
//! kept: every lag of the response is used once. A frame of the block before
//! and this one would use each overlapping half twice.

use super::fft::{
    CFFT_HALF, FFT_SIZE, HALF_BINS, IFFT_SCALE, Spectrum, bit_reverse_swap, c2r_pack, fft_plan,
    fft1024, pack_zero_padded_input, r2c_unpack,
};
use super::{BLOCK_SIZE, CONVOLUTION, StreamDesc};
use std::arch::x86_64::*;

const IR_SENTINEL: u32 = 0xFFFF_ACE1;

// The transforms, input sanitize and sums assume Zen 4 (AVX-512F/DQ, AVX2, FMA).
const _: () = assert!(
    cfg!(target_feature = "avx2")
        && cfg!(target_feature = "fma")
        && cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512dq")
);

/// The longest impulse response read, in floats (2 MiB: 256 partitions,
/// 5.4 s at 48 kHz; the title's longest is 243,712 floats, 2.5 s). A
/// stream that says it has more is not convolved and gives silence,
/// instead of a read of up to 16 GiB past the response.
const MAX_IR_FLOATS: u32 = 0x8_0000;

/// A block whose loudest sample is under this (-80 dBFS) is quiet. A
/// title's silent emitters carry a noise floor, not exact zeros.
const QUIET: f32 = 1e-4;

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
    /// The partitions with a bin that is not zero, in order: the others add
    /// nothing to the sum and are not multiplied.
    active: Vec<usize>,
    num_partitions: usize,
    ring: Vec<Spectrum>,
    ring_head: usize,
    fft_buf: Box<Spectrum>,
    /// Quiet blocks in a row, this one included.
    quiet_blocks: usize,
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
        let mut active = Vec::with_capacity(num_partitions);
        for p in 0..num_partitions {
            let part = &ir_slice[p * FFT_SIZE..(p + 1) * FFT_SIZE];
            let mut spec = Spectrum::ZERO;
            for b in 0..HALF_BINS {
                spec.re[b] = part[2 * b];
                spec.im[b] = part[2 * b + 1];
            }
            if part.iter().any(|&f| f != 0.0) {
                active.push(p);
            }
            ir_partitions.push(spec);
        }
        // An all-zero response still multiplies one partition, giving zeros.
        if active.is_empty() {
            active.push(0);
        }
        Some(Self {
            ir_partitions,
            active,
            num_partitions,
            ring: vec![Spectrum::ZERO; num_partitions],
            ring_head: 0,
            fft_buf: Box::new(Spectrum::ZERO),
            quiet_blocks: 0,
        })
    }

    pub(super) fn process(&mut self, input: &[f32], output: &mut [f32], gains: [f32; 2]) {
        let input: &[f32; BLOCK_SIZE] = input[..BLOCK_SIZE].try_into().unwrap();
        let output: &mut [f32; BLOCK_SIZE] = (&mut output[..BLOCK_SIZE]).try_into().unwrap();
        // SAFETY: the build targets a processor with AVX2 and FMA (asserted
        // above).
        unsafe { self.block(input, output, gains) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn block(
        &mut self,
        input: &[f32; BLOCK_SIZE],
        output: &mut [f32; BLOCK_SIZE],
        gains: [f32; 2],
    ) {
        let plan = fft_plan();
        // A sample that is not finite is silence: once in the spectra ring
        // it would turn every output sample to NaN for as many blocks as the
        // response has partitions.
        let mut clean = [0.0f32; BLOCK_SIZE];
        let peak = clean_and_peak(input, &mut clean);
        // Once every block the output reaches (one per partition, and one
        // more) is quiet, the output is silence and the transforms and sums
        // are not run. The ring slot takes zeros, so a later sound convolves
        // nothing older.
        if peak < QUIET {
            self.quiet_blocks += 1;
            if self.quiet_blocks > self.num_partitions + 1 {
                let slot = &mut self.ring[self.ring_head];
                slot.re.fill(0.0);
                slot.im.fill(0.0);
                self.ring_head = ring_next(self.ring_head, self.num_partitions);
                output.fill(0.0);
                return;
            }
        } else {
            self.quiet_blocks = 0;
        }
        pack_zero_padded_input(&clean, &mut self.fft_buf, plan);
        fft1024::<false, true>(&mut self.fft_buf, plan);
        r2c_unpack(&self.fft_buf, &mut self.ring[self.ring_head], plan);

        let n = self.num_partitions;
        let head = self.ring_head;
        // Partitions two at a time, so the 8 KiB sum is read and written
        // once per pair while the ring and the response stream past it.
        let slots = |k: usize| (&self.ring[ring_slot(head, n, k)], &self.ir_partitions[k]);
        let sum = &mut *self.fft_buf;
        let mut pairs = self.active.chunks_exact(2);
        for (i, pair) in pairs.by_ref().enumerate() {
            let (a, b) = (slots(pair[0]), slots(pair[1]));
            if i == 0 {
                multiply_add::<false>(sum, a, Some(b));
            } else {
                multiply_add::<true>(sum, a, Some(b));
            }
        }
        if let &[k] = pairs.remainder() {
            if self.active.len() == 1 {
                multiply_add::<false>(sum, slots(k), None);
            } else {
                multiply_add::<true>(sum, slots(k), None);
            }
        }
        // Bin 0 holds two real bins (DC, and Nyquist in its imaginary
        // slot): each is multiplied on its own, not as one complex bin.
        let (mut dc, mut nyquist) = (0.0f32, 0.0f32);
        for &k in &self.active {
            let (x, h) = slots(k);
            dc = x.re[0].mul_add(h.re[0], dc);
            nyquist = x.im[0].mul_add(h.im[0], nyquist);
        }
        (sum.re[0], sum.im[0]) = (dc, nyquist);
        self.ring_head = ring_next(head, n);

        c2r_pack(&mut self.fft_buf, plan);
        bit_reverse_swap(&mut self.fft_buf, plan);
        fft1024::<true, false>(&mut self.fft_buf, plan);

        // Sample `i` is the second half's `i`th real sample times the gain
        // ramped from `gains[0]` by `(gains[1] - gains[0]) / BLOCK_SIZE` per
        // sample: even samples are in `re`, odd ones in `im`.
        let start = _mm256_set1_ps(gains[0]);
        let step = _mm256_set1_ps((gains[1] - gains[0]) / (BLOCK_SIZE as f32));
        let scale = _mm256_set1_ps(IFFT_SCALE);
        let sixteen = _mm256_set1_ps(16.0);
        let mut even = _mm256_setr_ps(0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0);
        let mut odd = _mm256_add_ps(even, _mm256_set1_ps(1.0));
        let (re, im) = (&self.fft_buf.re[CFFT_HALF..], &self.fft_buf.im[CFFT_HALF..]);
        for (j, out) in (0..CFFT_HALF).step_by(8).zip(output.chunks_exact_mut(16)) {
            // SAFETY: j + 8 <= CFFT_HALF floats of `re` and `im`, and 16 of `out`.
            unsafe {
                let r = _mm256_mul_ps(_mm256_loadu_ps(re.as_ptr().add(j)), scale);
                let i = _mm256_mul_ps(_mm256_loadu_ps(im.as_ptr().add(j)), scale);
                let r = _mm256_mul_ps(r, _mm256_fmadd_ps(step, even, start));
                let i = _mm256_mul_ps(i, _mm256_fmadd_ps(step, odd, start));
                let (lo, hi) = (_mm256_unpacklo_ps(r, i), _mm256_unpackhi_ps(r, i));
                let out = out.as_mut_ptr();
                _mm256_storeu_ps(out, _mm256_permute2f128_ps::<0x20>(lo, hi));
                _mm256_storeu_ps(out.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
            }
            even = _mm256_add_ps(even, sixteen);
            odd = _mm256_add_ps(odd, sixteen);
        }
    }
}

/// Replaces non-finite samples in `input` with `0.0` into `clean` and returns
/// the maximum absolute sample value, 16 floats per iteration via AVX-512DQ.
#[inline]
fn clean_and_peak(input: &[f32; BLOCK_SIZE], clean: &mut [f32; BLOCK_SIZE]) -> f32 {
    const _: () = assert!(BLOCK_SIZE.is_multiple_of(16));
    let ip = input.as_ptr();
    let cp = clean.as_mut_ptr();
    // SAFETY: `input` and `clean` both hold `BLOCK_SIZE` (a multiple of 16) floats,
    // and AVX-512F/DQ are asserted for the build above.
    unsafe {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
        let mut vmax = _mm512_setzero_ps();
        for i in (0..BLOCK_SIZE).step_by(16) {
            let v = _mm512_loadu_ps(ip.add(i));
            // 0x99 = qNaN (0x01) | +Inf (0x08) | -Inf (0x10) | sNaN (0x80).
            let ok = !_mm512_fpclass_ps_mask::<0x99>(v);
            let c = _mm512_maskz_mov_ps(ok, v);
            _mm512_storeu_ps(cp.add(i), c);
            let a = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(c), abs_mask));
            vmax = _mm512_max_ps(vmax, a);
        }
        _mm512_reduce_max_ps(vmax)
    }
}

/// `sum = x * h` over every complex bin (`sum += x * h` when `ADD`), plus
/// a second pair's product in the same pass when there is one.
#[inline(always)]
fn multiply_add<const ADD: bool>(
    sum: &mut Spectrum,
    (x, h): (&Spectrum, &Spectrum),
    second: Option<(&Spectrum, &Spectrum)>,
) {
    for b in 0..HALF_BINS {
        let (mut re, mut im) = if ADD {
            (
                x.re[b].mul_add(h.re[b], sum.re[b]),
                x.re[b].mul_add(h.im[b], sum.im[b]),
            )
        } else {
            (x.re[b] * h.re[b], x.re[b] * h.im[b])
        };
        re = (-x.im[b]).mul_add(h.im[b], re);
        im = x.im[b].mul_add(h.re[b], im);
        if let Some((y, g)) = second {
            re = y.re[b].mul_add(g.re[b], re);
            re = (-y.im[b]).mul_add(g.im[b], re);
            im = y.re[b].mul_add(g.im[b], im);
            im = y.im[b].mul_add(g.re[b], im);
        }
        sum.re[b] = re;
        sum.im[b] = im;
    }
}

