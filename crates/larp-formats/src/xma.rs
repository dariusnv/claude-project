//! XMA2, the console's hardware audio codec: mono or stereo WMA Pro frames of
//! 512 samples per channel, packed into 2048-byte packets.
//!
//! A packet starts with a 32-bit header (MSB first): the number of frames
//! that begin in it (6 bits), the number of bits that finish the previous
//! frame before the first new one (15), metadata (3) and how many packets of
//! other streams follow before this stream's next packet (8). Every frame
//! starts with its length in bits (15) and ends with a "more frames" bit.
//!
//! The frame decoder follows FFmpeg's `wmaprodec.c` (LGPL-2.1-or-later, used
//! under GPL-3.0-or-later) restricted to what XMA needs: at most two
//! channels, four subframe sizes (512 down to 128), no LFE channel.

mod tables;

use std::arch::x86_64::*;
use std::sync::OnceLock;

use tables::*;

pub const PACKET_BYTES: usize = 2048;
const PACKET_BITS: usize = PACKET_BYTES * 8;
const HEADER_BITS: usize = 32;
/// Samples per channel in one frame.
pub const FRAME_SAMPLES: usize = 512;
/// Samples per channel in one subframe, the unit of skips and loop ends.
pub const SUBFRAME_SAMPLES: usize = 128;
const LENGTH_BITS: u32 = 15;
/// 512 >> 2: the smallest subframe.
const MIN_SUBFRAME: usize = SUBFRAME_SAMPLES;
const BLOCK_SIZES: usize = 3;
const MAX_BANDS: usize = 29;
const MAX_SUBFRAMES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "XMA: {}", self.0)
    }
}

impl std::error::Error for Error {}

// Packets.

/// A packet's header fields.
#[derive(Debug, Clone, Copy)]
pub struct Packet {
    pub frames: u32,
    pub first_frame_bit: u32,
    pub skip: u32,
}

pub fn packet(data: &[u8], index: usize) -> Option<Packet> {
    let start = index.checked_mul(PACKET_BYTES)?;
    let b = data.get(start..)?.get(..4)?;
    let h = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
    Some(Packet {
        frames: h >> 26,
        first_frame_bit: (h >> 11) & 0x7fff,
        skip: h & 0xff,
    })
}

/// Metadata returned by [`read_frame_into`].
#[derive(Debug, Clone, Copy)]
pub struct FrameMeta {
    pub bits: usize,
    /// Bit offset in the buffer where it starts, and where the next frame
    /// starts (`None` when the buffer has no further frame).
    pub start: usize,
    pub next: Option<usize>,
}

/// Bit positions in a buffer of packets, skipping each packet's header and
/// the packets of other streams.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    /// The packet where a second input buffer begins in `data`
    /// ([`read_frame_across`]; [`NO_SEAM`] for one buffer): the stream goes
    /// on there only if the first buffer's packets lead to it exactly.
    seam: usize,
}

/// [`Cursor::seam`] of one buffer.
const NO_SEAM: usize = usize::MAX;

/// The packet the stream goes on in after packet `previous - 1`, which
/// says `skip` packets of other streams follow it; `None` when that jumps
/// over the seam. Where an interleaved stream goes on in the next buffer
/// when its last packet in the first says other streams' packets follow
/// is not documented, so such a frame is not read across ([`Across::Skip`]).
/// A skip that lands on the seam itself goes on there. With one buffer,
/// always `previous + skip`.
fn next_packet(previous: usize, skip: usize, seam: usize) -> Option<usize> {
    let next = previous + skip;
    (previous > seam || next <= seam).then_some(next)
}

impl Cursor<'_> {
    fn bit(&mut self) -> Option<u32> {
        if self.pos.is_multiple_of(PACKET_BITS) {
            // Leaving a packet: jump over the other streams' packets.
            let previous = self.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(self.data, previous - 1)?.skip as usize;
                self.pos = next_packet(previous, skip, self.seam)? * PACKET_BITS;
            }
            self.pos += HEADER_BITS;
        }
        let byte = *self.data.get(self.pos / 8)?;
        let bit = (byte >> (7 - self.pos % 8)) & 1;
        self.pos += 1;
        Some(bit as u32)
    }

    #[inline(always)]
    fn bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let in_packet = self.pos % PACKET_BITS;
        if n <= 24
            && in_packet > 0
            && in_packet + (n as usize) <= PACKET_BITS
            && let Some(chunk) = self.data.get((self.pos >> 3)..(self.pos >> 3) + 4)
        {
            let shift = self.pos & 7;
            let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.pos += n as usize;
            return Some((raw << shift) >> (32 - n));
        }
        (0..n).try_fold(0, |v, _| Some(v << 1 | self.bit()?))
    }
}

/// Reads the frame starting at bit `start` into `out` (cleared and reused),
/// returning its length and next-frame offset.
pub fn read_frame_into(data: &[u8], start: usize, out: &mut Vec<u8>) -> Option<FrameMeta> {
    read_frame_in(data, start, NO_SEAM, out).map(|(frame, _)| frame)
}

/// [`read_frame_into`] in `data` with a second buffer from packet `seam` on;
/// also the bit after the frame's last.
fn read_frame_in(data: &[u8], start: usize, seam: usize, out: &mut Vec<u8>) -> Option<(FrameMeta, usize)> {
    out.clear();
    let mut cursor = Cursor { data, pos: start, seam };
    let bits = cursor.bits(LENGTH_BITS)? as usize;
    if bits <= LENGTH_BITS as usize || bits == 0x7fff {
        return None;
    }
    let need = bits.div_ceil(8);
    out.reserve(need);
    let mut cursor = Cursor { data, pos: start, seam };
    let mut rem_bytes = bits / 8;
    while rem_bytes > 0 {
        let in_packet = cursor.pos % PACKET_BITS;
        if in_packet == 0 {
            let previous = cursor.pos / PACKET_BITS;
            if previous > 0 {
                let skip = packet(data, previous - 1)?.skip as usize;
                cursor.pos = next_packet(previous, skip, seam)? * PACKET_BITS;
            }
            cursor.pos += HEADER_BITS;
        }
        let in_packet = cursor.pos % PACKET_BITS;
        let avail_bytes = (PACKET_BITS - in_packet) / 8;
        if avail_bytes == 0 {
            out.push(cursor.bits(8)? as u8);
            rem_bytes -= 1;
            continue;
        }
        let n = rem_bytes.min(avail_bytes);
        let at = cursor.pos / 8;
        let shift = cursor.pos & 7;
        if shift == 0 {
            out.extend_from_slice(data.get(at..at + n)?);
        } else {
            let src = data.get(at..at + n + 1)?;
            let rshift = 8 - shift;
            // Each byte out is a byte shifted up with the next one's top bits
            // under it: eight at a time, then the rest one by one.
            let whole = n / 8 * 8;
            for i in (0..whole).step_by(8) {
                let eight = u64::from_be_bytes(src[i..i + 8].try_into().unwrap());
                out.extend_from_slice(&((eight << shift) | (src[i + 8] >> rshift) as u64).to_be_bytes());
            }
            out.extend(src[whole..].windows(2).map(|pair| (pair[0] << shift) | (pair[1] >> rshift)));
        }
        cursor.pos += n * 8;
        rem_bytes -= n;
    }
    let tail = (bits % 8) as u32;
    if tail != 0 {
        out.push((cursor.bits(tail)? << (8 - tail)) as u8);
    }
    let end = cursor.pos;
    let next = next_frame(data, start, end, seam);
    Some((FrameMeta { bits, start, next }, end))
}

/// Whether the frame at bit `start` of `data` runs past the end of `data`,
/// where [`read_frame_into`] gives `None` as it does past the last frame:
/// its length field is cut by the end, or the field is a frame's and its
/// bits are not all there. Such a frame goes on in the next input buffer
/// ([`read_frame_across`]). A cut field of ones only is padding. `out` is
/// working memory.
pub fn crosses_end(data: &[u8], start: usize, out: &mut Vec<u8>) -> bool {
    crosses_end_in(data, start, NO_SEAM, out)
}

/// [`crosses_end`] of `data` with a second buffer from packet `seam` on.
fn crosses_end_in(data: &[u8], start: usize, seam: usize, out: &mut Vec<u8>) -> bool {
    if start >= data.len().saturating_mul(8) {
        return false;
    }
    let mut cursor = Cursor { data, pos: start, seam };
    let mut length = 0u32;
    for i in 0..LENGTH_BITS {
        match cursor.bit() {
            Some(bit) => length = length << 1 | bit,
            None => return length != (1 << i) - 1,
        }
    }
    length as usize > LENGTH_BITS as usize && length != 0x7fff && read_frame_in(data, start, seam, out).is_none()
}

/// Why [`read_frame_across`] did not read a frame across two buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Across {
    /// A packet of the first buffer the frame runs through says other
    /// streams' packets follow it past the buffer's end: where the stream
    /// goes on in the next buffer is not known ([`next_packet`]).
    Skip,
    /// The frame runs past the end of the next buffer too.
    Short,
    /// The next buffer does not go on with the frame: its headers say
    /// otherwise (another stream, the same one from elsewhere, memory that
    /// holds no stream), or what is read there is no frame.
    Other,
}

/// The frame that begins at bit `start` of a buffer and runs past its end
/// ([`crosses_end`]), read on into the next buffer into `out`: `joined` is
/// the first buffer's packets from the frame's own on (`seam` of them,
/// `start` a bit in them), then the next buffer's. The stream goes on at
/// the next buffer's first packet, after its header, when the first
/// buffer's packets lead there exactly. Positions, `next` too, are in
/// `joined`.
///
/// Only when the next buffer's headers continue the frame: each of its
/// packets the frame runs through whole has no frame start, and the one it
/// ends in either has a frame start exactly where this one ends, or has
/// none and is padding (ones) from there to its end. Another stream, the
/// same one from elsewhere, or a buffer of zeros is not taken for the rest.
pub fn read_frame_across(joined: &[u8], start: usize, seam: usize, out: &mut Vec<u8>) -> Result<FrameMeta, Across> {
    let seam_bits = seam.checked_mul(PACKET_BITS).ok_or(Across::Other)?;
    if start >= seam_bits {
        return Err(Across::Other);
    }
    // The first buffer's packets the frame runs through, as the cursor
    // leaves them.
    let mut p = start / PACKET_BITS;
    while p < seam {
        let skip = packet(joined, p).ok_or(Across::Other)?.skip as usize;
        p = next_packet(p + 1, skip, seam).ok_or(Across::Skip)?;
    }
    let Some((frame, end)) = read_frame_in(joined, start, seam, out) else {
        return Err(if crosses_end_in(joined, start, seam, out) {
            Across::Short
        } else {
            Across::Other
        });
    };
    if end <= seam_bits + HEADER_BITS {
        return Err(Across::Other);
    }
    let mut p = seam;
    loop {
        let header = packet(joined, p).ok_or(Across::Other)?;
        let packet_end = (p + 1) * PACKET_BITS;
        if end <= packet_end {
            let continues = if header.frames == 0 {
                ones(joined, end, packet_end)
            } else {
                end == p * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize
            };
            return if continues { Ok(frame) } else { Err(Across::Other) };
        }
        if header.frames != 0 {
            return Err(Across::Other);
        }
        p = next_packet(p + 1, header.skip as usize, NO_SEAM).ok_or(Across::Other)?;
    }
}

/// Whether bits `from..to` of `data` are all ones (none: true).
fn ones(data: &[u8], from: usize, to: usize) -> bool {
    (from..to).all(|p| data.get(p / 8).is_some_and(|byte| byte >> (7 - p % 8) & 1 == 1))
}

/// Where the frame after the one at `start`..`end` begins: right after it,
/// unless it was the last frame to begin in its packet and the rest of that
/// packet is padding. `seam` as [`Cursor::seam`].
fn next_frame(data: &[u8], start: usize, end: usize, seam: usize) -> Option<usize> {
    let index = start / PACKET_BITS;
    let header = packet(data, index)?;
    let mut at = index * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    let mut number = 0;
    let packet_end = (index + 1) * PACKET_BITS;
    while at < start {
        let bits = if at + LENGTH_BITS as usize <= packet_end
            && let Some(chunk) = data.get(at >> 3..(at >> 3) + 4)
        {
            let raw = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            ((raw << (at & 7)) >> (32 - LENGTH_BITS)) as usize
        } else {
            let mut cursor = Cursor { data, pos: at, seam };
            cursor.bits(LENGTH_BITS)? as usize
        };
        // The same rule as `read_frame_into`: a length that does not cover its
        // own field is not a frame, and `0x7fff` is the end-of-packet sentinel.
        // A zero length would never move `at`, so a damaged packet would loop
        // here for good.
        if bits <= LENGTH_BITS as usize || bits == 0x7fff {
            return None;
        }
        at += bits;
        number += 1;
    }
    let last = number + 1 >= header.frames;
    let mut end = end;
    let end_packet = end / PACKET_BITS;
    // A frame that ends in a packet where no frame begins (the tail of a frame
    // that crossed packets, then padding) is the last one before the next
    // packet that has frames.
    let ends_in_packet_without_frames =
        end_packet != index && !end.is_multiple_of(PACKET_BITS) && packet(data, end_packet)?.frames == 0;
    if end.is_multiple_of(PACKET_BITS) || (last && end_packet == index) || ends_in_packet_without_frames {
        // The next frame begins in the next packet of this stream that has one;
        // a packet with none (a frame spans all of it) holds no start.
        let last_packet = (end - 1) / PACKET_BITS;
        let skip = if last_packet == index {
            header.skip
        } else {
            packet(data, last_packet)?.skip
        } as usize;
        let mut next = next_packet(last_packet + 1, skip, seam)?;
        let mut header = packet(data, next)?;
        while header.frames == 0 {
            next = next_packet(next + 1, header.skip as usize, seam)?;
            header = packet(data, next)?;
        }
        end = next * PACKET_BITS + HEADER_BITS + header.first_frame_bit as usize;
    }
    (end / 8 < data.len()).then_some(end)
}

// Bitstream reading inside a frame.

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
    /// The bit `window` starts at, on a byte boundary.
    window_at: usize,
    /// The eight bytes of `data` from `window_at` on, big-endian, zeros
    /// past its end.
    window: u64,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], end: usize) -> Bits<'a> {
        let mut b = Bits { data, pos: 0, end, window_at: 0, window: 0 };
        b.window = b.eight(0);
        b
    }

    /// The 32 bits from `pos` on (zeros past the data), from the window
    /// while they lie in it, else from a window moved to `pos`'s byte.
    #[inline(always)]
    fn peek32(&mut self) -> u32 {
        let mut off = self.pos.wrapping_sub(self.window_at);
        if off > 32 {
            let byte = self.pos >> 3;
            self.window_at = byte << 3;
            self.window = self.eight(byte);
            off = self.pos & 7;
        }
        ((self.window << off) >> 32) as u32
    }

    /// The eight bytes of `data` from `byte` on, big-endian, zeros past
    /// its end.
    #[inline(always)]
    fn eight(&self, byte: usize) -> u64 {
        match self.data.get(byte..byte + 8) {
            Some(chunk) => u64::from_be_bytes(chunk.try_into().unwrap()),
            None => self.eight_tail(byte),
        }
    }

    #[cold]
    #[inline(never)]
    fn eight_tail(&self, byte: usize) -> u64 {
        let mut buf = [0u8; 8];
        if let Some(tail) = self.data.get(byte..) {
            let n = tail.len().min(8);
            buf[..n].copy_from_slice(&tail[..n]);
        }
        u64::from_be_bytes(buf)
    }

    #[inline(always)]
    fn read(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek32() >> (32 - n);
        self.pos += n as usize;
        v
    }

    #[inline(always)]
    fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    #[inline(always)]
    fn signed(&mut self, n: u32) -> i32 {
        ((self.read(n) << (32 - n)) as i32) >> (32 - n)
    }

    fn consumed(&self) -> usize {
        self.pos
    }

    fn overread(&self) -> bool {
        self.pos > self.end
    }
}

/// First-level VLC lookup width in bits (2048 entries x 2 bytes = 4 KiB/table:
/// the seven tables' 28 KiB fit the decoder threads' 32 KiB L1 data cache).
const VLC_PRIMARY_BITS: usize = 11;
const VLC_SUBTABLE_FLAG: u16 = 0x8000;
/// The tables' symbols are -60 (scale) to 271 (COEF0); vec4's are indices.
const VLC_SYM_BIAS: i32 = 60;

/// A two-level O(1) prefix code table built like FFmpeg's `ff_vlc_init_from_lengths`:
/// codes are handed out in table order, each the next free one of its length.
/// `VEC4`: the symbols are places in `VEC4_SYMS` (its packed vectors do not
/// fit a leaf's ten symbol bits), and `read` gives the vector.
struct Vlc<const VEC4: bool = false> {
    /// Primary entries: a leaf `(len << 10) | (sym + VLC_SYM_BIAS)` (a code
    /// that fits the eleven bits), or `VLC_SUBTABLE_FLAG | i` for the
    /// longer codes of subtable `i` of `sub_meta`.
    primary: [u16; 1 << VLC_PRIMARY_BITS],
    /// Each subtable's start in `sub` and its width in bits.
    sub_meta: Vec<(u32, u8)>,
    /// Subtable leaves `(len << 24) | (sym + VLC_SYM_BIAS)`.
    sub: Vec<u32>,
}

impl<const VEC4: bool> Vlc<VEC4> {
    fn new(entries: impl Iterator<Item = (i32, u8)>) -> Self {
        let mut code = 0u64;
        let mut codes = Vec::new();
        for (symbol, len) in entries {
            codes.push((code as u32, len, symbol));
            code += 1 << (32 - len);
        }
        let mut primary = [0u16; 1 << VLC_PRIMARY_BITS];
        let mut sub_meta = Vec::new();
        let mut sub = Vec::new();
        let pack_leaf = |sym: i32, len: u8| -> u32 {
            let biased = sym + VLC_SYM_BIAS;
            (u32::from(len) << 24) | (biased as u32)
        };
        let n = codes.len();
        let bucket_shift = 32 - VLC_PRIMARY_BITS;
        let mut idx = 0usize;
        for (p, slot) in primary.iter_mut().enumerate() {
            let lo = (p as u64) << bucket_shift;
            let hi = ((p + 1) as u64) << bucket_shift;
            while idx + 1 < n && u64::from(codes[idx + 1].0) <= lo {
                idx += 1;
            }
            let next_start = if idx + 1 < n {
                u64::from(codes[idx + 1].0)
            } else {
                1u64 << 32
            };
            if next_start >= hi {
                // (One code over the whole bucket: at most eleven bits.)
                let (_, len, symbol) = codes[idx];
                *slot = (u16::from(len) << 10) | (symbol + VLC_SYM_BIAS) as u16;
                continue;
            }
            let mut j = idx;
            let mut max_len = 0u8;
            while j < n && u64::from(codes[j].0) < hi {
                max_len = max_len.max(codes[j].1);
                j += 1;
            }
            let sub_bits = usize::from(max_len) - VLC_PRIMARY_BITS;
            let sub_len = 1usize << sub_bits;
            let base = sub.len();
            sub.resize(base + sub_len, 0);
            let sub_shift = 32 - usize::from(max_len);
            let mut k = idx;
            while k < j {
                let start = u64::from(codes[k].0).max(lo);
                let end = if k + 1 < n {
                    u64::from(codes[k + 1].0)
                } else {
                    1u64 << 32
                }
                .min(hi);
                let a = ((start - lo) >> sub_shift) as usize;
                let b = ((end - lo) >> sub_shift) as usize;
                let entry = pack_leaf(codes[k].2, codes[k].1);
                sub[base + a..base + b].fill(entry);
                k += 1;
            }
            *slot = VLC_SUBTABLE_FLAG | sub_meta.len() as u16;
            sub_meta.push((base as u32, sub_bits as u8));
        }
        Self { primary, sub_meta, sub }
    }

    /// The length and symbol of a code longer than the primary's eleven
    /// bits, at the top of `v`, from subtable `index`.
    #[cold]
    fn read_sub(&self, v: u32, index: usize) -> (u32, i32) {
        let (base, width) = self.sub_meta[index];
        let suffix = (v << VLC_PRIMARY_BITS) >> (32 - u32::from(width));
        let e = self.sub[base as usize + suffix as usize];
        (e >> 24, (e & 0x00ff_ffff) as i32 - VLC_SYM_BIAS)
    }

    /// The length and symbol of the code at the top of `v`.
    #[inline(always)]
    fn lookup(&self, v: u32) -> (u32, i32) {
        let e = self.primary[(v >> (32 - VLC_PRIMARY_BITS)) as usize];
        if e & VLC_SUBTABLE_FLAG == 0 {
            (u32::from(e >> 10), i32::from(e & 1023) - VLC_SYM_BIAS)
        } else {
            self.read_sub(v, usize::from(e & !VLC_SUBTABLE_FLAG))
        }
    }

    #[inline(always)]
    fn read(&self, bits: &mut Bits) -> i32 {
        let (len, sym) = self.lookup(bits.peek32());
        bits.pos += len as usize;
        if VEC4 { i32::from(VEC4_SYMS[sym as usize]) - 1 } else { sym }
    }
}

impl Vlc {
    /// A run-level code and, for a code above 1, the sign bit that follows
    /// it (true for negative), both from one peek: the coefficient tables'
    /// codes are at most 22 bits, so the sign lies in the same 32 bits.
    /// Escape (0) and end of block (1) have no sign.
    #[inline(always)]
    fn read_run(&self, bits: &mut Bits) -> (usize, bool) {
        let v = bits.peek32();
        let (len, code) = self.lookup(v);
        let code = code as usize;
        bits.pos += len as usize + usize::from(code > 1);
        (code, (v << len) >> 31 == 0)
    }
}

struct Codes {
    scale: Vlc,
    scale_rl: Vlc,
    coef: [Vlc; 2],
    vec4: Vlc<true>,
    vec2: Vlc,
    vec1: Vlc,
}

fn codes() -> &'static Codes {
    static CODES: OnceLock<Codes> = OnceLock::new();
    CODES.get_or_init(|| {
        let pairs = |t: &'static [(u16, u8)], offset: i32| {
            Vlc::new(t.iter().map(move |&(s, l)| (s as i32 + offset, l)))
        };
        Codes {
            scale: pairs(&SCALE, -60),
            scale_rl: pairs(&SCALE_RL, 0),
            coef: [
                Vlc::new(COEF0_SYMS.iter().zip(COEF0_LENS).map(|(&s, l)| (s as i32, l))),
                pairs(&COEF1, 0),
            ],
            vec4: Vlc::new(VEC4_LENS.into_iter().enumerate().map(|(i, l)| (i as i32, l))),
            vec2: pairs(&VEC2, -1),
            vec1: pairs(&VEC1, 0),
        }
    })
}

/// `ff_wma_get_large_val`.
fn large_value(bits: &mut Bits) -> u32 {
    let mut n = 8;
    if bits.bit() {
        n += 8;
        if bits.bit() {
            n += 8;
            if bits.bit() {
                n += 7;
            }
        }
    }
    bits.read(n)
}

fn log2(v: usize) -> u32 {
    usize::BITS - 1 - v.max(1).leading_zeros()
}

// The inverse transform.

/// Half-length inverse MDCT as FFmpeg defines it (`av_tx` MDCT, inverse):
/// `n` coefficients to the middle `n` samples of the 2n-sample window,
/// negated and scaled by `scale`. Computed as a DCT-IV through an
/// n/2-point complex FFT, in `f32` with fused multiply-adds as FFmpeg's
/// own transform is.
///
/// The rotations come from [`Rotations`], built once per subframe size, so
/// a subframe costs no sines or cosines and no allocation. `re` and `im`
/// are working memory ([`Scratch`]): every point is written before it is
/// read.
fn imdct_half(input: &[f32], out: &mut [f32], scale: f32, re: &mut [f32; 256], im: &mut [f32; 256]) {
    let n = input.len();
    if n < 2 {
        return;
    }
    let m = n / 2;
    let built;
    let rotations = match rotations().get(log2(n).wrapping_sub(7) as usize) {
        Some(r) if r.pre_re.len() == m => r,
        _ => {
            built = Rotations::new(n);
            &built
        }
    };
    match m {
        64 => imdct_half_inner(input, out, scale, rotations, &mut re[..64], &mut im[..64]),
        128 => imdct_half_inner(input, out, scale, rotations, &mut re[..128], &mut im[..128]),
        256 => imdct_half_inner(input, out, scale, rotations, &mut re[..], &mut im[..]),
        _ => imdct_half_heap(input, out, scale, rotations, m),
    }
}

#[cold]
#[inline(never)]
fn imdct_half_heap(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    m: usize,
) {
    let mut re = vec![0f32; m];
    let mut im = vec![0f32; m];
    imdct_half_inner(input, out, scale, rotations, &mut re, &mut im);
}

#[inline(always)]
fn imdct_half_inner(
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    rotations: &Rotations,
    re: &mut [f32],
    im: &mut [f32],
) {
    let m = re.len();
    let n = m * 2;
    let input = &input[..n];
    let out = &mut out[..n];
    let im = &mut im[..m];
    // Pre-rotation, each point stored at its bit-reversed place, which is
    // where the FFT's input permutation would move it.
    let pre = rotations
        .pre_re
        .iter()
        .zip(&rotations.pre_im)
        .zip(&rotations.reversed);
    for ((front, back), ((&c, &s), &to)) in input
        .chunks_exact(2)
        .zip(input.chunks_exact(2).rev())
        .zip(pre)
    {
        let (a, b) = (front[0], back[1]);
        let to = to as usize;
        re[to] = a.mul_add(c, -(b * s));
        im[to] = a.mul_add(s, b * c);
    }
    rotations.butterflies(re, im);
    if m >= 16 && m.is_multiple_of(16) {
        // SAFETY: the build targets Zen 4 (AVX2 + FMA, asserted below).
        unsafe { imdct_post_avx2(out, re, im, &rotations.post_re[..m], &rotations.post_im[..m], scale) };
    } else if m.is_multiple_of(2) {
        let half = m / 2;
        let (out_lo, out_hi) = out.split_at_mut(m);
        let (re0, re1) = re.split_at(half);
        let (im0, im1) = im.split_at(half);
        let (pr0, pr1) = rotations.post_re[..m].split_at(half);
        let (pi0, pi1) = rotations.post_im[..m].split_at(half);
        for ((((lo, hi), (&re_k, &im_k)), &c), &s) in out_lo
            .chunks_exact_mut(2)
            .zip(out_hi.chunks_exact_mut(2).rev())
            .zip(re0.iter().zip(im0))
            .zip(pr0)
            .zip(pi0)
        {
            let (wr, wi) = (re_k.mul_add(c, -(im_k * s)), re_k.mul_add(s, im_k * c));
            // DCT-IV: c[2k] = Re, c[n-1-2k] = -Im; output j is c[n-1-j].
            hi[1] = wr * scale;
            lo[0] = -wi * scale;
        }
        for ((((hi, lo), (&re_k, &im_k)), &c), &s) in out_hi
            .chunks_exact_mut(2)
            .zip(out_lo.chunks_exact_mut(2).rev())
            .zip(re1.iter().zip(im1))
            .zip(pr1)
            .zip(pi1)
        {
            let (wr, wi) = (re_k.mul_add(c, -(im_k * s)), re_k.mul_add(s, im_k * c));
            lo[1] = wr * scale;
            hi[0] = -wi * scale;
        }
    } else {
        let post = rotations.post_re.iter().zip(&rotations.post_im);
        for (k, ((&re_k, &im_k), (&c, &s))) in re.iter().zip(im.iter()).zip(post).enumerate() {
            let (wr, wi) = (re_k.mul_add(c, -(im_k * s)), re_k.mul_add(s, im_k * c));
            out[n - 1 - 2 * k] = wr * scale;
            out[2 * k] = -wi * scale;
        }
    }
}

/// Vectorized IMDCT post-rotation for `m >= 16` a multiple of 16: pairs
/// `k` in `0..m/2` with `m/2 - 1 - k` so both `out[..m]` and `out[m..]`
/// receive contiguous 8-float interleaved stores.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn imdct_post_avx2(out: &mut [f32], re: &[f32], im: &[f32], pr: &[f32], pi: &[f32], scale: f32) {
    let m = re.len();
    let half = m / 2;
    let rev = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    let vscale = _mm256_set1_ps(scale);
    let sign = _mm256_set1_ps(-0.0);
    let op = out.as_mut_ptr();
    let rp = re.as_ptr();
    let ip = im.as_ptr();
    let prp = pr.as_ptr();
    let pip = pi.as_ptr();
    let mut k = 0usize;
    while k + 8 <= half {
        let rk = half - 8 - k;
        // SAFETY: `m` is a multiple of 16 (`half` is a multiple of 8),
        // `re`/`im`/`pr`/`pi` have `m` elements, and `out` has `2 * m` elements.
        unsafe {
            let r0 = _mm256_loadu_ps(rp.add(k));
            let i0 = _mm256_loadu_ps(ip.add(k));
            let c0 = _mm256_loadu_ps(prp.add(k));
            let s0 = _mm256_loadu_ps(pip.add(k));
            let wr0 = _mm256_fmsub_ps(r0, c0, _mm256_mul_ps(i0, s0));
            let wi0 = _mm256_fmadd_ps(r0, s0, _mm256_mul_ps(i0, c0));

            let r1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(rp.add(half + rk)), rev);
            let i1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(ip.add(half + rk)), rev);
            let c1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(prp.add(half + rk)), rev);
            let s1 = _mm256_permutevar8x32_ps(_mm256_loadu_ps(pip.add(half + rk)), rev);
            let wr1 = _mm256_fmsub_ps(r1, c1, _mm256_mul_ps(i1, s1));
            let wi1 = _mm256_fmadd_ps(r1, s1, _mm256_mul_ps(i1, c1));

            let lo_even = _mm256_mul_ps(_mm256_xor_ps(wi0, sign), vscale);
            let lo_odd = _mm256_mul_ps(wr1, vscale);
            let lo_u0 = _mm256_unpacklo_ps(lo_even, lo_odd);
            let lo_u1 = _mm256_unpackhi_ps(lo_even, lo_odd);
            _mm256_storeu_ps(op.add(2 * k), _mm256_permute2f128_ps::<0x20>(lo_u0, lo_u1));
            _mm256_storeu_ps(op.add(2 * k + 8), _mm256_permute2f128_ps::<0x31>(lo_u0, lo_u1));

            let hi_even = _mm256_permutevar8x32_ps(_mm256_mul_ps(_mm256_xor_ps(wi1, sign), vscale), rev);
            let hi_odd = _mm256_permutevar8x32_ps(_mm256_mul_ps(wr0, vscale), rev);
            let hi_u0 = _mm256_unpacklo_ps(hi_even, hi_odd);
            let hi_u1 = _mm256_unpackhi_ps(hi_even, hi_odd);
            _mm256_storeu_ps(op.add(m + 2 * rk), _mm256_permute2f128_ps::<0x20>(hi_u0, hi_u1));
            _mm256_storeu_ps(op.add(m + 2 * rk + 8), _mm256_permute2f128_ps::<0x31>(hi_u0, hi_u1));
        }
        k += 8;
    }
}

/// Everything [`imdct_half`] needs for one size `n` that does not depend on
/// the coefficients: the pre-rotation `exp(-iπk/n)` and post-rotation
/// `exp(-iπ(4k+1)/4n)` of each of the n/2 FFT points, the FFT's bit-reversed
/// order and its butterfly rotations. Each is worked out in `f64` (the
/// butterflies' as a running product) and rounded to `f32` once.
struct Rotations {
    pre_re: Vec<f32>,
    pre_im: Vec<f32>,
    post_re: Vec<f32>,
    post_im: Vec<f32>,
    /// Where the bit-reversal permutation puts each point.
    reversed: Vec<u16>,
    /// The butterfly rotations of every stage, the stage of length `len`
    /// starting at `len / 2 - 1`.
    twiddle_re: Vec<f32>,
    twiddle_im: Vec<f32>,
}

impl Rotations {
    fn new(n: usize) -> Rotations {
        let m = n / 2;
        let (pre_re, pre_im) = (0..m)
            .map(|k| {
                let (s, c) = (-std::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (c as f32, s as f32)
            })
            .unzip();
        let (post_re, post_im) = (0..m)
            .map(|k| {
                let (s, c) =
                    (-std::f64::consts::PI * (4 * k + 1) as f64 / (4 * n) as f64).sin_cos();
                (c as f32, s as f32)
            })
            .unzip();
        // The swaps of the in-place bit-reversal, applied to the identity.
        let mut reversed: Vec<u16> = (0..m as u16).collect();
        let mut j = 0;
        for i in 1..m {
            let mut bit = m >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                reversed.swap(i, j);
            }
        }
        let mut twiddle_re = Vec::with_capacity(m.saturating_sub(1));
        let mut twiddle_im = Vec::with_capacity(m.saturating_sub(1));
        let mut len = 2;
        while len <= m {
            let (ws, wc) = (-2.0 * std::f64::consts::PI / len as f64).sin_cos();
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for _ in 0..len / 2 {
                twiddle_re.push(cr as f32);
                twiddle_im.push(ci as f32);
                (cr, ci) = (cr * wc - ci * ws, cr * ws + ci * wc);
            }
            len <<= 1;
        }
        Rotations {
            pre_re,
            pre_im,
            post_re,
            post_im,
            reversed,
            twiddle_re,
            twiddle_im,
        }
    }

    /// The butterfly stages of an in-place radix-2 forward DFT
    /// (`exp(-2πi nk/N)`) on points already in bit-reversed order.
    fn butterflies(&self, re: &mut [f32], im: &mut [f32]) {
        let m = re.len().min(im.len());
        if m < 2 {
            return;
        }
        let re = &mut re[..m];
        let im = &mut im[..m];
        if m >= 16 && m.is_power_of_two() && self.twiddle_re.len() >= m - 1 && self.twiddle_im.len() >= m - 1 {
            // SAFETY: the build targets Zen 4 (AVX2 + FMA, asserted below).
            unsafe { self.butterflies_avx2(re, im) };
            return;
        }
        // Stage len = 2 (half = 1): twiddle is (1.0, 0.0).
        for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
            let (ar, br) = (rc[0], rc[1]);
            let (ai, bi) = (ic[0], ic[1]);
            rc[0] = ar + br;
            rc[1] = ar - br;
            ic[0] = ai + bi;
            ic[1] = ai - bi;
        }
        let mut len = 4;
        if len <= m {
            // Stage len = 4 (half = 2): two butterflies per block.
            let (cr0, ci0) = (self.twiddle_re[1], self.twiddle_im[1]);
            let (cr1, ci1) = (self.twiddle_re[2], self.twiddle_im[2]);
            for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
                let (tr0, ti0) = (rc[2].mul_add(cr0, -(ic[2] * ci0)), rc[2].mul_add(ci0, ic[2] * cr0));
                let (tr1, ti1) = (rc[3].mul_add(cr1, -(ic[3] * ci1)), rc[3].mul_add(ci1, ic[3] * cr1));
                let (ar0, ai0) = (rc[0], ic[0]);
                let (ar1, ai1) = (rc[1], ic[1]);
                rc[0] = ar0 + tr0;
                ic[0] = ai0 + ti0;
                rc[2] = ar0 - tr0;
                ic[2] = ai0 - ti0;
                rc[1] = ar1 + tr1;
                ic[1] = ai1 + ti1;
                rc[3] = ar1 - tr1;
                ic[3] = ai1 - ti1;
            }
            len = 8;
        }
        while len <= m {
            let half = len / 2;
            let wr = &self.twiddle_re[half - 1..][..half];
            let wi = &self.twiddle_im[half - 1..][..half];
            for (rc, ic) in re.chunks_exact_mut(len).zip(im.chunks_exact_mut(len)) {
                let (are, bre) = rc.split_at_mut(half);
                let (aim, bim) = ic.split_at_mut(half);
                butterfly_block(are, aim, bre, bim, wr, wi);
            }
            len <<= 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn butterflies_avx2(&self, re: &mut [f32], im: &mut [f32]) {
        let m = re.len();
        let rp = re.as_mut_ptr();
        let ip = im.as_mut_ptr();
        let tw_re = self.twiddle_re.as_ptr();
        let tw_im = self.twiddle_im.as_ptr();
        // SAFETY: `m >= 16` is a power of two, `re` and `im` have length `m`,
        // and `twiddle_re`/`twiddle_im` have at least `m - 1` elements.
        unsafe {
            // Stage len = 2 (half = 1): twiddle (1, 0).
            let sign_odd = _mm256_setr_ps(0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0);
            for i in (0..m).step_by(8) {
                let r = _mm256_loadu_ps(rp.add(i));
                let x = _mm256_loadu_ps(ip.add(i));
                let vr = _mm256_xor_ps(_mm256_movehdup_ps(r), sign_odd);
                let vx = _mm256_xor_ps(_mm256_movehdup_ps(x), sign_odd);
                _mm256_storeu_ps(rp.add(i), _mm256_add_ps(_mm256_moveldup_ps(r), vr));
                _mm256_storeu_ps(ip.add(i), _mm256_add_ps(_mm256_moveldup_ps(x), vx));
            }
            // Stage len = 4 (half = 2): twiddles at indices 1 and 2.
            let (cr0, cr1) = (*tw_re.add(1), *tw_re.add(2));
            let (ci0, ci1) = (*tw_im.add(1), *tw_im.add(2));
            let cr = _mm256_setr_ps(cr0, cr1, cr0, cr1, cr0, cr1, cr0, cr1);
            let ci = _mm256_setr_ps(ci0, ci1, ci0, ci1, ci0, ci1, ci0, ci1);
            let sign_hi = _mm256_setr_ps(0.0, 0.0, -0.0, -0.0, 0.0, 0.0, -0.0, -0.0);
            for i in (0..m).step_by(8) {
                let r = _mm256_loadu_ps(rp.add(i));
                let x = _mm256_loadu_ps(ip.add(i));
                let ar = _mm256_shuffle_ps::<0x44>(r, r);
                let ai = _mm256_shuffle_ps::<0x44>(x, x);
                let br = _mm256_shuffle_ps::<0xEE>(r, r);
                let bi = _mm256_shuffle_ps::<0xEE>(x, x);
                let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                _mm256_storeu_ps(rp.add(i), _mm256_add_ps(ar, _mm256_xor_ps(tr, sign_hi)));
                _mm256_storeu_ps(ip.add(i), _mm256_add_ps(ai, _mm256_xor_ps(ti, sign_hi)));
            }
            // Stage len = 8 (half = 4): two 8-float groups at a time.
            let wr4 = _mm_loadu_ps(tw_re.add(3));
            let wi4 = _mm_loadu_ps(tw_im.add(3));
            let wr = _mm256_set_m128(wr4, wr4);
            let wi = _mm256_set_m128(wi4, wi4);
            for i in (0..m).step_by(16) {
                let r0 = _mm256_loadu_ps(rp.add(i));
                let r1 = _mm256_loadu_ps(rp.add(i + 8));
                let i0 = _mm256_loadu_ps(ip.add(i));
                let i1 = _mm256_loadu_ps(ip.add(i + 8));
                let ar = _mm256_permute2f128_ps::<0x20>(r0, r1);
                let br = _mm256_permute2f128_ps::<0x31>(r0, r1);
                let ai = _mm256_permute2f128_ps::<0x20>(i0, i1);
                let bi = _mm256_permute2f128_ps::<0x31>(i0, i1);
                let tr = _mm256_fmsub_ps(br, wr, _mm256_mul_ps(bi, wi));
                let ti = _mm256_fmadd_ps(br, wi, _mm256_mul_ps(bi, wr));
                let (nr_a, nr_b) = (_mm256_add_ps(ar, tr), _mm256_sub_ps(ar, tr));
                let (ni_a, ni_b) = (_mm256_add_ps(ai, ti), _mm256_sub_ps(ai, ti));
                _mm256_storeu_ps(rp.add(i), _mm256_permute2f128_ps::<0x20>(nr_a, nr_b));
                _mm256_storeu_ps(rp.add(i + 8), _mm256_permute2f128_ps::<0x31>(nr_a, nr_b));
                _mm256_storeu_ps(ip.add(i), _mm256_permute2f128_ps::<0x20>(ni_a, ni_b));
                _mm256_storeu_ps(ip.add(i + 8), _mm256_permute2f128_ps::<0x31>(ni_a, ni_b));
            }
            // Stages len >= 16 (half >= 8): whole 8-float lanes.
            let mut len = 16usize;
            while len <= m {
                let half = len / 2;
                let wrp = tw_re.add(half - 1);
                let wip = tw_im.add(half - 1);
                for base in (0..m).step_by(len) {
                    for k in (0..half).step_by(8) {
                        let a = base + k;
                        let b = a + half;
                        let ar = _mm256_loadu_ps(rp.add(a));
                        let ai = _mm256_loadu_ps(ip.add(a));
                        let br = _mm256_loadu_ps(rp.add(b));
                        let bi = _mm256_loadu_ps(ip.add(b));
                        let wr = _mm256_loadu_ps(wrp.add(k));
                        let wi = _mm256_loadu_ps(wip.add(k));
                        let tr = _mm256_fmsub_ps(br, wr, _mm256_mul_ps(bi, wi));
                        let ti = _mm256_fmadd_ps(br, wi, _mm256_mul_ps(bi, wr));
                        _mm256_storeu_ps(rp.add(a), _mm256_add_ps(ar, tr));
                        _mm256_storeu_ps(ip.add(a), _mm256_add_ps(ai, ti));
                        _mm256_storeu_ps(rp.add(b), _mm256_sub_ps(ar, tr));
                        _mm256_storeu_ps(ip.add(b), _mm256_sub_ps(ai, ti));
                    }
                }
                len <<= 1;
            }
        }
    }
}

/// One block of butterflies: `a + w·b` into `a`, `a − w·b` into `b`.
#[inline(always)]
fn butterfly_block(
    are: &mut [f32],
    aim: &mut [f32],
    bre: &mut [f32],
    bim: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let (tr, ti) = (br.mul_add(cr, -(bi * ci)), br.mul_add(ci, bi * cr));
        bre[k] = ar - tr;
        bim[k] = ai - ti;
        are[k] = ar + tr;
        aim[k] = ai + ti;
    }
}

/// [`Rotations`] for subframes of 128, 256 and 512 samples.
fn rotations() -> &'static [Rotations; 3] {
    static ROTATIONS: OnceLock<[Rotations; 3]> = OnceLock::new();
    ROTATIONS.get_or_init(|| {
        [
            Rotations::new(128),
            Rotations::new(256),
            Rotations::new(512),
        ]
    })
}

const QUANT_MIN: i32 = -64;
const QUANT_LEN: usize = 320;

fn quant_table() -> &'static [f32; QUANT_LEN] {
    static QUANT: OnceLock<[f32; QUANT_LEN]> = OnceLock::new();
    QUANT.get_or_init(|| {
        std::array::from_fn(|i| 10f32.powf((i as i32 + QUANT_MIN) as f32 / 20.0))
    })
}

/// `ff_sine_windows`: the rising half of a sine window of length `n`.
fn sine_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f64 + 0.5) * std::f64::consts::PI / (2.0 * n as f64)).sin() as f32)
        .collect()
}

// The frame decoder.

#[derive(Clone)]
struct Channel {
    prev_block_len: usize,
    transmit_coefs: bool,
    num_subframes: usize,
    subframe_len: [usize; MAX_SUBFRAMES],
    cur_subframe: usize,
    decoded_samples: usize,
    quant_step: i32,
    reuse_sf: bool,
    scale_factor_step: i32,
    max_scale_factor: i32,
    saved_scale_factors: [[i32; MAX_BANDS]; 2],
    scale_factor_idx: usize,
    /// Which of the two saved sets is in use for this subframe.
    scale_factors: usize,
    table_idx: usize,
    num_vec_coeffs: usize,
    coeffs: [f32; FRAME_SAMPLES],
    /// The frame's output, then half a frame of overlap for the next one.
    out: [f32; FRAME_SAMPLES + FRAME_SAMPLES / 2],
}

impl Channel {
    fn new() -> Self {
        Channel {
            prev_block_len: FRAME_SAMPLES,
            transmit_coefs: false,
            num_subframes: 0,
            subframe_len: [0; MAX_SUBFRAMES],
            cur_subframe: 0,
            decoded_samples: 0,
            quant_step: 0,
            reuse_sf: false,
            scale_factor_step: 1,
            max_scale_factor: 0,
            saved_scale_factors: [[0; MAX_BANDS]; 2],
            scale_factor_idx: 0,
            scale_factors: 0,
            table_idx: 0,
            num_vec_coeffs: 0,
            coeffs: [0.0; FRAME_SAMPLES],
            out: [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2],
        }
    }
}

/// What a [`Decoder`] carries from one frame into the next.
#[derive(Debug, Clone, PartialEq)]
pub struct Carry {
    /// Each channel's last block length (unused channels as new).
    pub block_len: [u16; 2],
    /// Half a frame per channel, interleaved, at the decoder's own
    /// precision: the tail before its window can exceed full scale.
    pub samples: Vec<f32>,
}

/// The scale factor band layout of a sample rate, for each block size:
/// how many bands, where each starts, and which band of each other block
/// size a band's middle falls in.
struct Bands {
    num_sfb: [usize; BLOCK_SIZES],
    sfb_offsets: [[usize; MAX_BANDS + 1]; BLOCK_SIZES],
    sf_offsets: [[[usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES],
}

impl Bands {
    const fn new(rate: usize) -> Bands {
        let mut sfb_offsets = [[0usize; MAX_BANDS + 1]; BLOCK_SIZES];
        let mut num_sfb = [0usize; BLOCK_SIZES];
        let mut i = 0;
        while i < BLOCK_SIZES {
            let subframe_len = FRAME_SAMPLES >> i;
            let offsets = &mut sfb_offsets[i];
            let mut band = 1;
            let mut f = 0;
            while f < CRITICAL_FREQ.len() && f < MAX_BANDS - 1 {
                if offsets[band - 1] >= subframe_len {
                    break;
                }
                let offset = ((subframe_len * 2 * CRITICAL_FREQ[f] as usize) / rate + 2) & !3;
                if offset > offsets[band - 1] {
                    offsets[band] = offset;
                    band += 1;
                }
                if offset >= subframe_len {
                    break;
                }
                f += 1;
            }
            offsets[band - 1] = subframe_len;
            num_sfb[i] = band - 1;
            i += 1;
        }
        let mut sf_offsets = [[[0usize; MAX_BANDS]; BLOCK_SIZES]; BLOCK_SIZES];
        let mut i = 0;
        while i < BLOCK_SIZES {
            let mut b = 0;
            while b < num_sfb[i] {
                let offset = ((sfb_offsets[i][b] + sfb_offsets[i][b + 1] - 1) << i) >> 1;
                let mut x = 0;
                while x < BLOCK_SIZES {
                    let mut v = 0;
                    while v + 1 < MAX_BANDS && (sfb_offsets[x][v + 1] << x) < offset {
                        v += 1;
                    }
                    sf_offsets[i][x][b] = v;
                    x += 1;
                }
                b += 1;
            }
            i += 1;
        }
        Bands { num_sfb, sfb_offsets, sf_offsets }
    }
}

/// [`Bands`] of the four rates a stream decodes at, worked out when compiled.
static BANDS: [Bands; 4] = [Bands::new(24_000), Bands::new(32_000), Bands::new(44_100), Bands::new(48_000)];

/// Decodes the frames of one mono or stereo stream.
#[derive(Clone)]
pub struct Decoder {
    channels: usize,
    bands: &'static Bands,
    ch: [Channel; 2],
    // Per subframe.
    subframe_len: usize,
    channels_for_cur_subframe: usize,
    channel_indexes: [usize; 2],
    num_bands: usize,
    table_idx: usize,
    esc_len: u32,
    transmit_num_vec_coeffs: bool,
    transform: bool,
    transform_band: [bool; MAX_BANDS],
    parsed_all_subframes: bool,
    scratch: Box<Scratch>,
}

/// A subframe's working memory: its dequantised coefficients (`tmp`) and
/// the transform's points (`re`, `im`, [`imdct_half`]). Each use writes
/// every element it reads first, so nothing flows from one use to the next.
#[derive(Clone)]
struct Scratch {
    re: [f32; 256],
    im: [f32; 256],
    tmp: [f32; FRAME_SAMPLES],
}

/// What the decoder needs from the stream format: the channel count and
/// the sample rate, which sets the scale factor band layout.
impl Decoder {
    pub fn new(channels: usize, sample_rate: u32) -> Decoder {
        let channels = channels.clamp(1, 2);
        let rate = match sample_rate {
            r if r > 44_100 => 3,
            r if r > 32_000 => 2,
            r if r > 24_000 => 1,
            _ => 0,
        };
        Decoder {
            channels,
            bands: &BANDS[rate],
            ch: [Channel::new(), Channel::new()],
            subframe_len: FRAME_SAMPLES,
            channels_for_cur_subframe: 0,
            channel_indexes: [0, 1],
            num_bands: 0,
            table_idx: 0,
            esc_len: 0,
            transmit_num_vec_coeffs: false,
            transform: false,
            transform_band: [false; MAX_BANDS],
            parsed_all_subframes: false,
            scratch: Box::new(Scratch { re: [0.0; 256], im: [0.0; 256], tmp: [0.0; FRAME_SAMPLES] }),
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Forgets the overlap with earlier frames (a new stream or a seek).
    pub fn reset(&mut self) {
        self.ch = [Channel::new(), Channel::new()];
    }

    /// Decodes one frame (`frame.data`, `frame.bits`) and appends
    /// `FRAME_SAMPLES` interleaved samples per channel to `out`.
    pub fn decode(&mut self, data: &[u8], bits: usize, out: &mut Vec<i16>) -> Result<(), Error> {
        // Past the data there are only zeros to read. A count beyond it
        // would never let a stereo tile header overread, and its loop
        // takes no subframe on zero bits, so it would spin for good.
        let mut b = Bits::new(data, bits.min(data.len().saturating_mul(8)));
        let len = b.read(LENGTH_BITS) as usize;
        let result = self.frame(&mut b, len);
        if result.is_err() {
            // Whatever the frame held is lost; keep the stream's timing.
            for c in 0..self.channels {
                self.ch[c].out = [0.0; FRAME_SAMPLES + FRAME_SAMPLES / 2];
            }
        }
        // SAFETY: the build targets a processor with AVX2 (asserted at
        // `push_pcm`).
        unsafe {
            if self.channels == 2 {
                push_pcm_stereo(&self.ch[0].out[..FRAME_SAMPLES], &self.ch[1].out[..FRAME_SAMPLES], out);
            } else {
                push_pcm(&self.ch[0].out[..FRAME_SAMPLES], out);
            }
        }
        for c in 0..self.channels {
            self.ch[c].out.copy_within(FRAME_SAMPLES.., 0);
        }
        result
    }

    /// What this decoder carries into its next frame, for a stream that
    /// goes on in another decoder (the console's XMA contexts of one voice
    /// chain through an overlap buffer): each channel's last block length
    /// and the half frame of overlap still to be added to.
    pub fn carry(&self) -> Carry {
        let mut samples = Vec::with_capacity(FRAME_SAMPLES / 2 * self.channels);
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                samples.push(self.ch[c].out[i]);
            }
        }
        Carry {
            block_len: [0, 1].map(|c| self.ch[c].prev_block_len as u16),
            samples,
        }
    }

    /// Goes on from what another decoder of the same channels carried
    /// ([`Decoder::carry`]); one of other channels, or with a sample that is
    /// not finite, is not taken.
    pub fn resume(&mut self, carry: &Carry) -> bool {
        if carry.samples.len() != FRAME_SAMPLES / 2 * self.channels
            || carry.samples.iter().any(|sample| !sample.is_finite())
            || (0..self.channels).any(|c| {
                let len = usize::from(carry.block_len[c]);
                !(MIN_SUBFRAME..=FRAME_SAMPLES).contains(&len) || !len.is_power_of_two()
            })
        {
            return false;
        }
        self.reset();
        for c in 0..self.channels {
            self.ch[c].prev_block_len = usize::from(carry.block_len[c]);
            for i in 0..FRAME_SAMPLES / 2 {
                self.ch[c].out[i] = carry.samples[i * self.channels + c];
            }
        }
        true
    }

    /// The overlap left after the last frame, then silence: half a frame of
    /// samples per channel.
    pub fn flush(&mut self, out: &mut Vec<i16>) {
        for i in 0..FRAME_SAMPLES / 2 {
            for c in 0..self.channels {
                out.push(to_i16(self.ch[c].out[i]));
            }
        }
        self.reset();
    }

    fn frame(&mut self, b: &mut Bits, len: usize) -> Result<(), Error> {
        self.tile_header(b)?;
        // Post-processing transform.
        if self.channels > 1 && b.bit() && b.bit() {
            b.read((self.channels * self.channels * 4) as u32);
        }
        // Dynamic range compression gain, unused.
        b.read(8);
        if b.bit() {
            // Trim at start and end, which only WMA Pro files apply.
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
            if b.bit() {
                b.read(log2(FRAME_SAMPLES * 2));
            }
        }
        self.parsed_all_subframes = false;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            ch.decoded_samples = 0;
            ch.cur_subframe = 0;
            ch.reuse_sf = false;
        }
        while !self.parsed_all_subframes {
            self.subframe(b)?;
        }
        // FFmpeg flags `len != consumed + 2` but keeps the samples; so do we.
        if b.overread() || b.consumed() > len {
            return Err(Error("frame overread"));
        }
        Ok(())
    }

    fn subframe_length(&self, b: &mut Bits, offset: usize) -> Result<usize, Error> {
        if offset == FRAME_SAMPLES - MIN_SUBFRAME {
            return Ok(MIN_SUBFRAME);
        }
        // Four subframe sizes: a 1-bit "not maximal", then 1 bit of shift.
        let shift = if b.bit() { 1 + b.read(1) } else { 0 };
        let len = FRAME_SAMPLES >> shift;
        if len < MIN_SUBFRAME {
            return Err(Error("subframe length"));
        }
        Ok(len)
    }

    fn tile_header(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut num_samples = [0usize; 2];
        let mut contains = [false; 2];
        let mut channels_for_cur_subframe = self.channels;
        let mut min_channel_len = 0;
        for c in 0..self.channels {
            self.ch[c].num_subframes = 0;
        }
        let fixed = b.bit();
        loop {
            for c in 0..self.channels {
                contains[c] = num_samples[c] == min_channel_len
                    && (fixed
                        || channels_for_cur_subframe == 1
                        || min_channel_len == FRAME_SAMPLES - MIN_SUBFRAME
                        || b.bit());
            }
            let subframe_len = self.subframe_length(b, min_channel_len)?;
            min_channel_len += subframe_len;
            for c in 0..self.channels {
                let ch = &mut self.ch[c];
                if contains[c] {
                    if ch.num_subframes >= MAX_SUBFRAMES {
                        return Err(Error("too many subframes"));
                    }
                    ch.subframe_len[ch.num_subframes] = subframe_len;
                    num_samples[c] += subframe_len;
                    ch.num_subframes += 1;
                    if num_samples[c] > FRAME_SAMPLES {
                        return Err(Error("channel longer than a frame"));
                    }
                } else if num_samples[c] <= min_channel_len {
                    if num_samples[c] < min_channel_len {
                        channels_for_cur_subframe = 0;
                        min_channel_len = num_samples[c];
                    }
                    channels_for_cur_subframe += 1;
                }
            }
            if min_channel_len >= FRAME_SAMPLES || b.overread() {
                break;
            }
        }
        if b.overread() {
            return Err(Error("tile header"));
        }
        Ok(())
    }

    fn channel_transform(&mut self, b: &mut Bits) -> Result<(), Error> {
        self.transform = false;
        if self.channels == 1 {
            return Ok(());
        }
        if b.bit() {
            return Err(Error("channel transform bit"));
        }
        // One group holding every channel of the subframe.
        if self.channels_for_cur_subframe == 2 {
            if b.bit() {
                if b.bit() {
                    return Err(Error("channel transform type"));
                }
            } else {
                self.transform = true;
            }
        }
        if self.transform {
            if !b.bit() {
                for i in 0..self.num_bands {
                    self.transform_band[i] = b.bit();
                }
            } else {
                self.transform_band = [true; MAX_BANDS];
            }
        }
        Ok(())
    }

    fn coefficients(&mut self, b: &mut Bits, c: usize) -> Result<(), Error> {
        let codes = codes();
        let table = b.bit() as usize;
        let (run, level): (&[u16], &[f32]) = if table == 1 {
            (&COEF1_RUN, &COEF1_LEVEL)
        } else {
            (&COEF0_RUN, &COEF0_LEVEL)
        };
        let subframe_len = self.subframe_len;
        let ch = &mut self.ch[c];
        let mut rl_mode = false;
        let mut cur = 0;
        let mut num_zeros = 0;
        while (self.transmit_num_vec_coeffs || !rl_mode) && cur + 3 < ch.num_vec_coeffs {
            let mut vals = [0u32; 4];
            let idx = codes.vec4.read(b);
            if idx < 0 {
                for i in (0..4).step_by(2) {
                    let idx = codes.vec2.read(b);
                    if idx < 0 {
                        for v in &mut vals[i..i + 2] {
                            let mut x = codes.vec1.read(b) as u32;
                            if x as usize == VEC1.len() - 1 {
                                x += large_value(b);
                            }
                            *v = x;
                        }
                    } else {
                        vals[i] = (idx >> 4) as u32;
                        vals[i + 1] = (idx & 0xf) as u32;
                    }
                }
            } else {
                vals = [
                    (idx >> 12) as u32,
                    ((idx >> 8) & 0xf) as u32,
                    ((idx >> 4) & 0xf) as u32,
                    (idx & 0xf) as u32,
                ];
            }
            for v in vals {
                if v != 0 {
                    let negative = !b.bit();
                    ch.coeffs[cur] = if negative { -(v as f32) } else { v as f32 };
                    num_zeros = 0;
                } else {
                    ch.coeffs[cur] = 0.0;
                    num_zeros += 1;
                    rl_mode |= num_zeros > subframe_len >> 8;
                }
                cur += 1;
            }
            if b.overread() {
                return Err(Error("vector coefficients"));
            }
        }
        if cur < subframe_len {
            ch.coeffs[cur..subframe_len].fill(0.0);
            // `ff_wma_run_level_decode`, version 1.
            let mask = subframe_len - 1;
            let mut offset = cur;
            while offset < subframe_len {
                let (code, negative) = codes.coef[table].read_run(b);
                if code > 1 {
                    offset += run[code] as usize;
                    let v = level[code];
                    ch.coeffs[offset & mask] = if negative { -v } else { v };
                } else if code == 1 {
                    break;
                } else {
                    let value = large_value(b) as i32;
                    if b.bit() {
                        if b.bit() {
                            if b.bit() {
                                // A broken escape ends the channel's
                                // coefficients, as in FFmpeg.
                                break;
                            }
                            offset += b.read(self.esc_len) as usize + 4;
                        } else {
                            offset += b.read(2) as usize + 1;
                        }
                    }
                    let negative = !b.bit();
                    ch.coeffs[offset & mask] = if negative { -value } else { value } as f32;
                }
                if b.overread() {
                    return Err(Error("run level coefficients"));
                }
                offset += 1;
            }
        }
        Ok(())
    }

    fn scale_factors(&mut self, b: &mut Bits) -> Result<(), Error> {
        let codes = codes();
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            let sf_offsets = &self.bands.sf_offsets[self.table_idx][self.ch[c].table_idx];
            let ch = &mut self.ch[c];
            let target = 1 - ch.scale_factor_idx;
            ch.scale_factors = target;
            if ch.reuse_sf {
                let from = ch.saved_scale_factors[ch.scale_factor_idx];
                for (sf, &offset) in ch.saved_scale_factors[target].iter_mut().zip(sf_offsets).take(self.num_bands) {
                    *sf = from[offset];
                }
            }
            if ch.cur_subframe == 0 || b.bit() {
                if !ch.reuse_sf {
                    ch.scale_factor_step = b.read(2) as i32 + 1;
                    let mut val = 45 / ch.scale_factor_step;
                    for band in 0..self.num_bands {
                        val += codes.scale.read(b);
                        ch.saved_scale_factors[target][band] = val;
                    }
                } else {
                    let mut band = 0;
                    while band < self.num_bands {
                        let idx = codes.scale_rl.read(b);
                        let (skip, val, negative) = match idx {
                            0 => {
                                let code = b.read(14);
                                ((code & 0x3f) >> 1, (code >> 6) as i32, code & 1 == 0)
                            }
                            1 => break,
                            _ => (
                                SCALE_RL_RUN[idx as usize] as u32,
                                SCALE_RL_LEVEL[idx as usize] as i32,
                                !b.bit(),
                            ),
                        };
                        band += skip as usize;
                        if band >= self.num_bands {
                            return Err(Error("scale factor run"));
                        }
                        ch.saved_scale_factors[target][band] += if negative { -val } else { val };
                        band += 1;
                    }
                }
                ch.scale_factor_idx = target;
                ch.table_idx = self.table_idx;
                ch.reuse_sf = true;
            }
            let sf = &ch.saved_scale_factors[ch.scale_factors][..self.num_bands];
            ch.max_scale_factor = sf.iter().copied().max().unwrap_or(0);
        }
        Ok(())
    }

    fn subframe(&mut self, b: &mut Bits) -> Result<(), Error> {
        let mut offset = FRAME_SAMPLES;
        let mut subframe_len = FRAME_SAMPLES;
        let mut total_samples = FRAME_SAMPLES * self.channels;
        for c in 0..self.channels {
            let ch = &self.ch[c];
            if offset > ch.decoded_samples {
                offset = ch.decoded_samples;
                subframe_len = ch.subframe_len[ch.cur_subframe.min(MAX_SUBFRAMES - 1)];
            }
        }
        self.channels_for_cur_subframe = 0;
        for c in 0..self.channels {
            let ch = &mut self.ch[c];
            total_samples -= ch.decoded_samples;
            if offset == ch.decoded_samples
                && ch.cur_subframe < ch.num_subframes
                && subframe_len == ch.subframe_len[ch.cur_subframe]
            {
                total_samples -= subframe_len;
                ch.decoded_samples += subframe_len;
                self.channel_indexes[self.channels_for_cur_subframe] = c;
                self.channels_for_cur_subframe += 1;
            }
        }
        if self.channels_for_cur_subframe == 0 {
            return Err(Error("no channel in subframe"));
        }
        if total_samples == 0 {
            self.parsed_all_subframes = true;
        }
        self.table_idx = log2(FRAME_SAMPLES / subframe_len) as usize;
        self.num_bands = self.bands.num_sfb[self.table_idx];
        self.subframe_len = subframe_len;
        self.esc_len = log2(subframe_len - 1) + 1;

        // Extended header: fill bits.
        if b.bit() {
            let mut fill = b.read(2) as usize;
            if fill == 0 {
                let len = b.read(4);
                fill = b.read(len) as usize + 1;
            }
            b.pos += fill;
        }
        if b.bit() {
            return Err(Error("reserved bit"));
        }
        self.channel_transform(b)?;

        let mut transmit_coeffs = false;
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            self.ch[c].transmit_coefs = b.bit();
            transmit_coeffs |= self.ch[c].transmit_coefs;
        }
        if transmit_coeffs {
            self.transmit_num_vec_coeffs = b.bit();
            if self.transmit_num_vec_coeffs {
                let num_bits = log2(subframe_len.div_ceil(4)) + 1;
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    let n = (b.read(num_bits) << 2) as usize;
                    if n > subframe_len {
                        return Err(Error("vector coefficient count"));
                    }
                    self.ch[c].num_vec_coeffs = n;
                }
            } else {
                for i in 0..self.channels_for_cur_subframe {
                    self.ch[self.channel_indexes[i]].num_vec_coeffs = subframe_len;
                }
            }
            // Quantisation step (16-bit samples: 90 * 16 >> 4).
            let mut quant_step = 90;
            let step = b.signed(6);
            quant_step += step;
            if step == -32 || step == 31 {
                let negative = step == -32;
                let mut quant = 0;
                while b.pos + 5 <= b.end {
                    let ext = b.read(5) as i32;
                    quant += ext;
                    if ext != 31 {
                        break;
                    }
                }
                quant_step += if negative { -quant } else { quant };
            }
            if self.channels_for_cur_subframe == 1 {
                self.ch[self.channel_indexes[0]].quant_step = quant_step;
            } else {
                let modifier_len = b.read(3);
                for i in 0..self.channels_for_cur_subframe {
                    let c = self.channel_indexes[i];
                    self.ch[c].quant_step = quant_step;
                    if b.bit() {
                        self.ch[c].quant_step += if modifier_len > 0 {
                            b.read(modifier_len) as i32 + 1
                        } else {
                            1
                        };
                    }
                }
            }
            self.scale_factors(b)?;
        }

        // The coefficients are read only when some channel transmits.
        for i in 0..self.channels_for_cur_subframe {
            let c = self.channel_indexes[i];
            if self.ch[c].transmit_coefs && b.pos < b.end {
                self.coefficients(b, c)?;
            } else if transmit_coeffs {
                self.ch[c].coeffs[..subframe_len].fill(0.0);
            }
        }

        // Where this subframe's samples go in the channel output.
        let at = offset + FRAME_SAMPLES / 2;
        if transmit_coeffs {
            self.inverse_channel_transform();
            // Output in [-1, 1] for 16-bit streams.
            let scale = 2.0 / subframe_len as f32 / 32768.0;
            let sfb = &self.bands.sfb_offsets[self.table_idx];
            // The bands cover `..subframe_len` with no gap: `tmp` is written
            // there before the transform reads it.
            let Scratch { re, im, tmp } = &mut *self.scratch;
            let quants = quant_table();
            for i in 0..self.channels_for_cur_subframe {
                let ch = &mut self.ch[self.channel_indexes[i]];
                let sf = ch.saved_scale_factors[ch.scale_factors];
                for band in 0..self.num_bands {
                    let end = sfb[band + 1].min(subframe_len);
                    let exp = ch.quant_step - (ch.max_scale_factor - sf[band]) * ch.scale_factor_step;
                    let quant = quants
                        .get((exp - QUANT_MIN) as usize)
                        .copied()
                        .unwrap_or_else(|| 10f32.powf(exp as f32 / 20.0));
                    for (t, &c) in tmp[sfb[band]..end].iter_mut().zip(&ch.coeffs[sfb[band]..end]) {
                        *t = c * quant;
                    }
                }
                imdct_half(&tmp[..subframe_len], &mut ch.out[at..at + subframe_len], scale, re, im);
            }
        } else {
            for i in 0..self.channels_for_cur_subframe {
                self.ch[self.channel_indexes[i]].out[at..at + subframe_len].fill(0.0);
            }
        }

        // Window and overlap-add with the previous block.
        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            let mut winlen = ch.prev_block_len;
            let mut start = at - winlen / 2;
            if subframe_len < winlen {
                start += (winlen - subframe_len) / 2;
                winlen = subframe_len;
            }
            // SAFETY: the build targets a processor with AVX2 (asserted at
            // `push_pcm`).
            unsafe {
                window_overlap(&mut ch.out[start..start + winlen], &windows()[log2(winlen) as usize - 7]);
            }
            ch.prev_block_len = subframe_len;
        }

        for i in 0..self.channels_for_cur_subframe {
            let ch = &mut self.ch[self.channel_indexes[i]];
            if ch.cur_subframe >= ch.num_subframes {
                return Err(Error("subframe overrun"));
            }
            ch.cur_subframe += 1;
        }
        if b.overread() {
            return Err(Error("subframe overread"));
        }
        Ok(())
    }

    fn inverse_channel_transform(&mut self) {
        if !self.transform || self.channels_for_cur_subframe != 2 {
            return;
        }
        let sfb = &self.bands.sfb_offsets[self.table_idx];
        let [a, b] = &mut self.ch;
        for band in 0..self.num_bands {
            let range = sfb[band]..sfb[band + 1].min(self.subframe_len);
            if self.transform_band[band] {
                for y in range {
                    let (l, r) = (a.coeffs[y], b.coeffs[y]);
                    (a.coeffs[y], b.coeffs[y]) = (l - r, l + r);
                }
            } else {
                for y in range {
                    a.coeffs[y] *= 181.0 / 128.0;
                    b.coeffs[y] *= 181.0 / 128.0;
                }
            }
        }
    }
}

/// Sine windows for blocks of 128, 256 and 512 samples.
fn windows() -> &'static [Vec<f32>; 3] {
    static WINDOWS: OnceLock<[Vec<f32>; 3]> = OnceLock::new();
    WINDOWS.get_or_init(|| [sine_window(128), sine_window(256), sine_window(512)])
}

/// FFmpeg's `vector_fmul_window` in place: the first half of `block` holds
/// the previous block's tail, the second half the current block's head.
/// Sixteen samples at a time from each end, the second half's in reverse
/// lane order; separate multiplies and adds, as one at a time.
#[target_feature(enable = "avx512f")]
fn window_overlap(block: &mut [f32], window: &[f32]) {
    let len = block.len() / 2;
    let (b0, b1) = block[..len * 2].split_at_mut(len);
    let (w0, w1) = window[..len * 2].split_at(len);
    let rev = _mm512_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let mut i = 0;
    while i + 16 <= len {
        let j = len - 16 - i;
        // SAFETY: i + 16 <= len and j + 16 <= len, the length of each half.
        unsafe {
            let a = _mm512_loadu_ps(b0.as_ptr().add(i));
            let b = _mm512_permutexvar_ps(rev, _mm512_loadu_ps(b1.as_ptr().add(j)));
            let wi = _mm512_loadu_ps(w0.as_ptr().add(i));
            let wj = _mm512_permutexvar_ps(rev, _mm512_loadu_ps(w1.as_ptr().add(j)));
            let s0 = _mm512_sub_ps(_mm512_mul_ps(a, wj), _mm512_mul_ps(b, wi));
            let s1 = _mm512_add_ps(_mm512_mul_ps(a, wi), _mm512_mul_ps(b, wj));
            _mm512_storeu_ps(b0.as_mut_ptr().add(i), s0);
            _mm512_storeu_ps(b1.as_mut_ptr().add(j), _mm512_permutexvar_ps(rev, s1));
        }
        i += 16;
    }
    for k in i..len {
        let j = len - 1 - k;
        let (a, b) = (b0[k], b1[j]);
        let (wi, wj) = (w0[k], w1[j]);
        b0[k] = a * wj - b * wi;
        b1[j] = a * wi + b * wj;
    }
}

fn to_i16(v: f32) -> i16 {
    (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}

// The transform, window overlap and PCM pack assume Zen 4 (AVX-512F/DQ/BW + FMA).
const _: () = assert!(
    cfg!(target_feature = "avx512f")
        && cfg!(target_feature = "avx512dq")
        && cfg!(target_feature = "avx512bw")
        && cfg!(target_feature = "fma")
);

/// Sixteen samples to 16-bit exactly as [`to_i16`]: scaled, clamped, rounded
/// half away from zero (adding the largest float under one half, with the
/// sample's sign, then truncating), NaN to 0.
#[inline]
#[target_feature(enable = "avx512f,avx512dq")]
fn pcm16(v: __m512) -> __m512i {
    let scaled = _mm512_mul_ps(v, _mm512_set1_ps(32768.0));
    let clamped = _mm512_min_ps(scaled, _mm512_set1_ps(32767.0));
    let clamped = _mm512_max_ps(clamped, _mm512_set1_ps(-32768.0));
    let sign = _mm512_and_ps(clamped, _mm512_set1_ps(-0.0));
    let half = _mm512_or_ps(sign, _mm512_set1_ps(f32::from_bits(0x3eff_ffff)));
    let ord = _mm512_cmp_ps_mask::<_CMP_ORD_Q>(v, v);
    _mm512_maskz_cvttps_epi32(ord, _mm512_add_ps(clamped, half))
}

/// Appends `src` as 16-bit samples ([`to_i16`]).
#[target_feature(enable = "avx512f,avx512dq")]
fn push_pcm(src: &[f32], out: &mut Vec<i16>) {
    let base = out.len();
    out.resize(base + src.len(), 0);
    let dst = &mut out[base..];
    let mut i = 0;
    while i + 16 <= src.len() {
        // SAFETY: i + 16 <= src.len() == dst.len().
        unsafe {
            let a = pcm16(_mm512_loadu_ps(src.as_ptr().add(i)));
            let packed = _mm512_cvtepi32_epi16(a);
            _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), packed);
        }
        i += 16;
    }
    for (d, &s) in dst[i..].iter_mut().zip(&src[i..]) {
        *d = to_i16(s);
    }
}

/// Appends `left` and `right` interleaved as 16-bit samples ([`to_i16`]).
#[target_feature(enable = "avx512f,avx512bw,avx512dq")]
fn push_pcm_stereo(left: &[f32], right: &[f32], out: &mut Vec<i16>) {
    let n = left.len().min(right.len());
    let base = out.len();
    out.resize(base + 2 * n, 0);
    let dst = &mut out[base..];
    let mut i = 0;
    while i + 16 <= n {
        // SAFETY: i + 16 <= n, and 2 * (i + 16) <= dst.len().
        unsafe {
            let l = _mm512_cvtepi32_epi16(pcm16(_mm512_loadu_ps(left.as_ptr().add(i))));
            let r = _mm512_cvtepi32_epi16(pcm16(_mm512_loadu_ps(right.as_ptr().add(i))));
            let lo = _mm256_unpacklo_epi16(l, r);
            let hi = _mm256_unpackhi_epi16(l, r);
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i).cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
            _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i + 16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
        }
        i += 16;
    }
    for k in i..n {
        (dst[2 * k], dst[2 * k + 1]) = (to_i16(left[k]), to_i16(right[k]));
    }
}

