//! 2048-point real-to-complex and complex-to-real transforms built on a
//! 1024-point radix-2 decimation-in-time complex FFT over split SoA arrays,
//! in AVX2 and FMA (the build targets Zen 4, which has both).

use std::arch::x86_64::*;
use std::sync::OnceLock;

pub(super) const FFT_SIZE: usize = 2048;
pub(super) const HALF_BINS: usize = FFT_SIZE / 2;
pub(super) const CFFT_SIZE: usize = FFT_SIZE / 2;
pub(super) const CFFT_HALF: usize = CFFT_SIZE / 2;
pub(super) const CFFT_LOG2: u32 = CFFT_SIZE.trailing_zeros();
pub(super) const IFFT_SCALE: f32 = 2.0 / (FFT_SIZE as f32);

const SWAP_PAIR_COUNT: usize = (CFFT_SIZE - (1 << (CFFT_LOG2 / 2))) / 2;

const _: () = assert!(FFT_SIZE.is_power_of_two() && CFFT_SIZE >= 8);
const _: () = assert!(HALF_BINS == CFFT_SIZE);
const _: () = assert!(super::BLOCK_SIZE == CFFT_SIZE);

/// SoA spectrum of `HALF_BINS` complex frequency bins (`0..HALF_BINS`),
/// also used as the 1024-point complex FFT working buffer (`CFFT_SIZE == HALF_BINS`).
#[repr(C, align(32))]
#[derive(Clone)]
pub(super) struct Spectrum {
    pub(super) re: [f32; HALF_BINS],
    pub(super) im: [f32; HALF_BINS],
}

impl Spectrum {
    pub(super) const ZERO: Self = Self {
        re: [0.0; HALF_BINS],
        im: [0.0; HALF_BINS],
    };
}

pub(super) struct FftPlan {
    bit_rev_9: [u16; CFFT_HALF],
    swap_pairs: [(u16, u16); SWAP_PAIR_COUNT],
    /// Entries `half..2 * half` hold `W_{2 * half}^k` for `stage in 2..CFFT_LOG2`.
    fwd_twiddles: Spectrum,
    inv_twiddles: Spectrum,
    /// Unpack/pack twiddle `T_k = -i * W_{FFT_SIZE}^k` for `k in 0..CFFT_HALF`.
    r2c_re: [f32; CFFT_HALF],
    r2c_im: [f32; CFFT_HALF],
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

pub(super) fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev_9 = [0u16; CFFT_HALF];
        let shift9 = u16::BITS - (CFFT_LOG2 - 1);
        for (q, slot) in bit_rev_9.iter_mut().enumerate() {
            *slot = (q as u16).reverse_bits() >> shift9;
        }

        let mut swap_pairs = [(0u16, 0u16); SWAP_PAIR_COUNT];
        let mut pair_idx = 0usize;
        let shift10 = u16::BITS - CFFT_LOG2;
        for i in 0..CFFT_SIZE {
            let j = ((i as u16).reverse_bits() >> shift10) as usize;
            if i < j {
                swap_pairs[pair_idx] = (i as u16, j as u16);
                pair_idx += 1;
            }
        }
        assert_eq!(pair_idx, SWAP_PAIR_COUNT);

        let mut fwd_twiddles = Spectrum::ZERO;
        let mut inv_twiddles = Spectrum::ZERO;
        for stage in 2..CFFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_twiddles.re[half + k] = c;
                fwd_twiddles.im[half + k] = -s;
                inv_twiddles.re[half + k] = c;
                inv_twiddles.im[half + k] = s;
            }
        }

        let mut r2c_re = [0.0f32; CFFT_HALF];
        let mut r2c_im = [0.0f32; CFFT_HALF];
        for k in 0..CFFT_HALF {
            let angle = std::f64::consts::PI * (k as f64) / (CFFT_SIZE as f64);
            let (sin, cos) = angle.sin_cos();
            r2c_re[k] = (-sin) as f32;
            r2c_im[k] = (-cos) as f32;
        }

        FftPlan {
            bit_rev_9,
            swap_pairs,
            fwd_twiddles,
            inv_twiddles,
            r2c_re,
            r2c_im,
        }
    })
}

/// Packs the 2048 real samples `previous` then `input` (an overlap-save
/// frame: the last block, then this one) into `z[j] = x[2j] + i * x[2j + 1]`
/// in 10-bit bit-reversed order, with the stage-0 (`half = 1`) butterflies
/// pre-applied: bit-reversed slots `2q` and `2q + 1` hold `z[j]` (from
/// `previous`) and `z[j + CFFT_HALF]` (from `input`), `j` the 9-bit reversal
/// of `q`, so the butterfly is their sum and difference.
#[inline]
pub(super) fn pack_input(
    previous: &[f32; super::BLOCK_SIZE],
    input: &[f32; super::BLOCK_SIZE],
    dst: &mut Spectrum,
    plan: &FftPlan,
) {
    for q in 0..CFFT_HALF {
        let j = plan.bit_rev_9[q] as usize;
        let (ar, ai) = (previous[2 * j], previous[2 * j + 1]);
        let (br, bi) = (input[2 * j], input[2 * j + 1]);
        dst.re[2 * q] = ar + br;
        dst.re[2 * q + 1] = ar - br;
        dst.im[2 * q] = ai + bi;
        dst.im[2 * q + 1] = ai - bi;
    }
}

#[inline]
pub(super) fn bit_reverse_swap(buf: &mut Spectrum, plan: &FftPlan) {
    for &(i, j) in &plan.swap_pairs {
        buf.re.swap(i as usize, j as usize);
        buf.im.swap(i as usize, j as usize);
    }
}

/// In-place 1024-point radix-2 DIT FFT on bit-reversed SoA buffers (unnormalized).
/// When `SKIP_STAGE0` is true, the caller already folded stage 0 during input
/// packing. Stages 0 to 2 work inside one 8-float lane (shuffles), the rest
/// on whole lanes.
#[target_feature(enable = "avx2,fma")]
pub(super) fn fft1024<const INVERSE: bool, const SKIP_STAGE0: bool>(
    buf: &mut Spectrum,
    plan: &FftPlan,
) {
    let re = buf.re.as_mut_ptr();
    let im = buf.im.as_mut_ptr();
    let tw = if INVERSE {
        &plan.inv_twiddles
    } else {
        &plan.fwd_twiddles
    };
    // SAFETY: every load and store is 8 floats at an offset that is a
    // multiple of 8 below CFFT_SIZE, into 32-byte aligned arrays of CFFT_SIZE
    // floats (`Spectrum` is `align(32)`); the 4-float twiddle load at 4 is
    // 16-byte aligned.
    unsafe {
        // Stage 0: half = 1, twiddle 1.
        if !SKIP_STAGE0 {
            let sign_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            for i in (0..CFFT_SIZE).step_by(8) {
                let r = _mm256_load_ps(re.add(i));
                let v = _mm256_xor_ps(_mm256_movehdup_ps(r), sign_odd);
                _mm256_store_ps(re.add(i), _mm256_add_ps(_mm256_moveldup_ps(r), v));
                let x = _mm256_load_ps(im.add(i));
                let v = _mm256_xor_ps(_mm256_movehdup_ps(x), sign_odd);
                _mm256_store_ps(im.add(i), _mm256_add_ps(_mm256_moveldup_ps(x), v));
            }
        }

        // Stage 1: half = 2, twiddles 1 and -i (i inverse): in each group of
        // four, `[u0 + v0, u1 + t, u0 - v0, u1 - t]` with `t = ∓i * v1`.
        {
            let (sign_re, sign_im) = if INVERSE {
                (
                    _mm256_setr_ps(0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0),
                    _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0),
                )
            } else {
                (
                    _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0),
                    _mm256_setr_ps(0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0, 0.0),
                )
            };
            for i in (0..CFFT_SIZE).step_by(8) {
                let r = _mm256_load_ps(re.add(i));
                let x = _mm256_load_ps(im.add(i));
                let ur = _mm256_shuffle_ps::<0x44>(r, r);
                let ui = _mm256_shuffle_ps::<0x44>(x, x);
                let r_mix = _mm256_blend_ps::<0x88>(r, x);
                let i_mix = _mm256_blend_ps::<0x88>(x, r);
                let tr = _mm256_xor_ps(_mm256_shuffle_ps::<0xEE>(r_mix, r_mix), sign_re);
                let ti = _mm256_xor_ps(_mm256_shuffle_ps::<0xEE>(i_mix, i_mix), sign_im);
                _mm256_store_ps(re.add(i), _mm256_add_ps(ur, tr));
                _mm256_store_ps(im.add(i), _mm256_add_ps(ui, ti));
            }
        }

        // Stage 2: half = 4; two groups of eight at a time, their halves
        // gathered into whole lanes.
        {
            let wr = _mm_load_ps(tw.re.as_ptr().add(4));
            let wi = _mm_load_ps(tw.im.as_ptr().add(4));
            let wr = _mm256_set_m128(wr, wr);
            let wi = _mm256_set_m128(wi, wi);
            for i in (0..CFFT_SIZE).step_by(16) {
                let r0 = _mm256_load_ps(re.add(i));
                let r1 = _mm256_load_ps(re.add(i + 8));
                let i0 = _mm256_load_ps(im.add(i));
                let i1 = _mm256_load_ps(im.add(i + 8));
                let ur = _mm256_permute2f128_ps::<0x20>(r0, r1);
                let vr = _mm256_permute2f128_ps::<0x31>(r0, r1);
                let ui = _mm256_permute2f128_ps::<0x20>(i0, i1);
                let vi = _mm256_permute2f128_ps::<0x31>(i0, i1);
                let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
                let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));
                let (nr_u, nr_v) = (_mm256_add_ps(ur, tr), _mm256_sub_ps(ur, tr));
                let (ni_u, ni_v) = (_mm256_add_ps(ui, ti), _mm256_sub_ps(ui, ti));
                _mm256_store_ps(re.add(i), _mm256_permute2f128_ps::<0x20>(nr_u, nr_v));
                _mm256_store_ps(re.add(i + 8), _mm256_permute2f128_ps::<0x31>(nr_u, nr_v));
                _mm256_store_ps(im.add(i), _mm256_permute2f128_ps::<0x20>(ni_u, ni_v));
                _mm256_store_ps(im.add(i + 8), _mm256_permute2f128_ps::<0x31>(ni_u, ni_v));
            }
        }

        // Stages 3 on: `half` is 8 to 512, whole lanes.
        for stage in 3..CFFT_LOG2 {
            let half = 1usize << stage;
            let tw_re = tw.re.as_ptr().add(half);
            let tw_im = tw.im.as_ptr().add(half);
            for base in (0..CFFT_SIZE).step_by(half << 1) {
                for k in (0..half).step_by(8) {
                    let (a, b) = (base + k, base + k + half);
                    let ur = _mm256_load_ps(re.add(a));
                    let ui = _mm256_load_ps(im.add(a));
                    let vr = _mm256_load_ps(re.add(b));
                    let vi = _mm256_load_ps(im.add(b));
                    let wr = _mm256_load_ps(tw_re.add(k));
                    let wi = _mm256_load_ps(tw_im.add(k));
                    let tr = _mm256_fmsub_ps(vr, wr, _mm256_mul_ps(vi, wi));
                    let ti = _mm256_fmadd_ps(vr, wi, _mm256_mul_ps(vi, wr));
                    _mm256_store_ps(re.add(a), _mm256_add_ps(ur, tr));
                    _mm256_store_ps(im.add(a), _mm256_add_ps(ui, ti));
                    _mm256_store_ps(re.add(b), _mm256_sub_ps(ur, tr));
                    _mm256_store_ps(im.add(b), _mm256_sub_ps(ui, ti));
                }
            }
        }
    }
}

/// Bins `k..k + 8` and their mirrors `CFFT_SIZE - k - 7..=CFFT_SIZE - k`
/// (reversed into lane order) of a split spectrum.
///
/// # Safety
/// `1 <= k` and `k + 8 <= CFFT_HALF`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_pair(re: *const f32, im: *const f32, k: usize) -> [__m256; 4] {
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let nk = CFFT_SIZE - k - 7;
    // SAFETY: both ranges lie inside 0..CFFT_SIZE, per the contract.
    unsafe {
        [
            _mm256_loadu_ps(re.add(k)),
            _mm256_loadu_ps(im.add(k)),
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(re.add(nk)), rev),
            _mm256_permutevar8x32_ps(_mm256_loadu_ps(im.add(nk)), rev),
        ]
    }
}

/// Stores `(r, i)` to bins `k..k + 8` and `(mr, mi)` to their mirrors, the
/// inverse of [`load_pair`].
///
/// # Safety
/// As [`load_pair`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_pair(re: *mut f32, im: *mut f32, k: usize, [r, i, mr, mi]: [__m256; 4]) {
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let nk = CFFT_SIZE - k - 7;
    // SAFETY: both ranges lie inside 0..CFFT_SIZE, per the contract.
    unsafe {
        _mm256_storeu_ps(re.add(k), r);
        _mm256_storeu_ps(im.add(k), i);
        _mm256_storeu_ps(re.add(nk), _mm256_permutevar8x32_ps(mr, rev));
        _mm256_storeu_ps(im.add(nk), _mm256_permutevar8x32_ps(mi, rev));
    }
}

/// Unpacks a 1024-point complex DFT of `z[n] = x[2n] + i * x[2n + 1]` into bins
/// `0..HALF_BINS` of the 2048-point real DFT, packed as the title's IR
/// partitions are read: bin 0's imaginary slot holds the real Nyquist bin
/// (`HALF_BINS`), as a real signal's DC has no imaginary part.
#[target_feature(enable = "avx2,fma")]
pub(super) fn r2c_unpack(src: &Spectrum, dst: &mut Spectrum, plan: &FftPlan) {
    dst.re[0] = src.re[0] + src.im[0];
    dst.im[0] = src.re[0] - src.im[0];
    dst.re[CFFT_HALF] = src.re[CFFT_HALF];
    dst.im[CFFT_HALF] = -src.im[CFFT_HALF];
    let half = _mm256_set1_ps(0.5);
    let mut k = 1;
    while k + 8 <= CFFT_HALF {
        // SAFETY: 1 <= k and k + 8 <= CFFT_HALF.
        let [ar, ai, br, bi] = unsafe { load_pair(src.re.as_ptr(), src.im.as_ptr(), k) };
        let er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
        let ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
        let dr = _mm256_mul_ps(half, _mm256_sub_ps(ar, br));
        let di = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));
        // SAFETY: k + 8 <= CFFT_HALF floats of each table.
        let (tr, ti) = unsafe {
            (
                _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k)),
                _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k)),
            )
        };
        let pr = _mm256_fmsub_ps(tr, dr, _mm256_mul_ps(ti, di));
        let pi = _mm256_fmadd_ps(tr, di, _mm256_mul_ps(ti, dr));
        let out = [
            _mm256_add_ps(er, pr),
            _mm256_add_ps(ei, pi),
            _mm256_sub_ps(er, pr),
            _mm256_sub_ps(pi, ei),
        ];
        // SAFETY: as the load.
        unsafe { store_pair(dst.re.as_mut_ptr(), dst.im.as_mut_ptr(), k, out) };
        k += 8;
    }
    for k in k..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (src.re[k], src.im[k]);
        let (br, bi) = (src.re[nk], src.im[nk]);
        let er = 0.5 * (ar + br);
        let ei = 0.5 * (ai - bi);
        let dr = 0.5 * (ar - br);
        let di = 0.5 * (ai + bi);
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr - ti * di;
        let pi = tr * di + ti * dr;
        dst.re[k] = er + pr;
        dst.im[k] = ei + pi;
        dst.re[nk] = er - pr;
        dst.im[nk] = pi - ei;
    }
}

/// Packs conjugate-symmetric bins `0..HALF_BINS` (bin 0's imaginary slot the
/// real Nyquist bin, as [`r2c_unpack`] leaves it) in-place into `2 * Z[k]` so
/// an unnormalized 1024-point inverse FFT yields `2 * x[2n]` in `re` and
/// `2 * x[2n + 1]` in `im`, matching `IFFT_SCALE = 2.0 / FFT_SIZE`.
#[target_feature(enable = "avx2,fma")]
pub(super) fn c2r_pack(buf: &mut Spectrum, plan: &FftPlan) {
    let (dc, nyquist) = (buf.re[0], buf.im[0]);
    buf.re[0] = dc + nyquist;
    buf.im[0] = dc - nyquist;
    buf.re[CFFT_HALF] *= 2.0;
    buf.im[CFFT_HALF] *= -2.0;
    let mut k = 1;
    while k + 8 <= CFFT_HALF {
        // SAFETY: 1 <= k and k + 8 <= CFFT_HALF; bins k..k + 8 and their
        // mirrors do not overlap, and both are read before either is written.
        let [ar, ai, br, bi] = unsafe { load_pair(buf.re.as_ptr(), buf.im.as_ptr(), k) };
        let er = _mm256_add_ps(ar, br);
        let ei = _mm256_sub_ps(ai, bi);
        let dr = _mm256_sub_ps(ar, br);
        let di = _mm256_add_ps(ai, bi);
        // SAFETY: k + 8 <= CFFT_HALF floats of each table.
        let (tr, ti) = unsafe {
            (
                _mm256_loadu_ps(plan.r2c_re.as_ptr().add(k)),
                _mm256_loadu_ps(plan.r2c_im.as_ptr().add(k)),
            )
        };
        let pr = _mm256_fmadd_ps(tr, dr, _mm256_mul_ps(ti, di));
        let pi = _mm256_fmsub_ps(tr, di, _mm256_mul_ps(ti, dr));
        let out = [
            _mm256_add_ps(er, pr),
            _mm256_add_ps(ei, pi),
            _mm256_sub_ps(er, pr),
            _mm256_sub_ps(pi, ei),
        ];
        // SAFETY: as the load.
        unsafe { store_pair(buf.re.as_mut_ptr(), buf.im.as_mut_ptr(), k, out) };
        k += 8;
    }
    for k in k..CFFT_HALF {
        let nk = CFFT_SIZE - k;
        let (ar, ai) = (buf.re[k], buf.im[k]);
        let (br, bi) = (buf.re[nk], buf.im[nk]);
        let er = ar + br;
        let ei = ai - bi;
        let dr = ar - br;
        let di = ai + bi;
        let (tr, ti) = (plan.r2c_re[k], plan.r2c_im[k]);
        let pr = tr * dr + ti * di;
        let pi = tr * di - ti * dr;
        buf.re[k] = er + pr;
        buf.im[k] = ei + pi;
        buf.re[nk] = er - pr;
        buf.im[nk] = pi - ei;
    }
}

