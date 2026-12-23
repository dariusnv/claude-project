//! The 32-bit half of 64-bit address arithmetic, and byte offsets turned back into indices.
//!
//! The console reads a table that lies behind its code through a 64-bit address made from the
//! index: sign extended, times four, added to the program's address. The lowering reads the
//! table as an array of words, so it takes the low half of that sum and divides it by four
//! again. Only the low half is read, and the low 32 bits of a sum, a product, a left shift
//! and the bitwise operations are made of the operands' low 32 bits alone: the arithmetic is
//! done in 32 bits ([`Module::low_word`]). A right shift that undoes a left shift, or the sum
//! of one and a constant that has none of the bits shifted out, is the index itself less the
//! bits the left shift lost ([`Module::shifted_back`]). Both give the same bits for every input.

use super::*;

impl Module {
    fn place(&mut self, out: &mut Vec<u32>, op: Op) -> V {
        let i = self.insts.len() as u32;
        let ty = self.int(32);
        self.insts.push(Inst { ty, op });
        out.push(i);
        V::Inst(i)
    }

    /// The low 32 bits of the `i64` `v`, made of 32-bit values; new instructions go to `out`.
    fn low_word(&mut self, v: V, depth: u32, out: &mut Vec<u32>) -> Option<V> {
        if let Some((64, k)) = self.int_k(v) {
            return Some(self.i32(k as u32));
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        match self.insts[i as usize].op {
            Op::Cast(Cast::ZExt | Cast::SExt, x) if self.int_bits(self.type_of(x)) == Some(32) => Some(x),
            Op::Bin(Bin::Shl, x, s) => match self.int_k(s)?.1 {
                32..64 => Some(self.i32(0)),
                s @ 0..32 => {
                    let x = self.low_word(x, depth, out)?;
                    let s = self.i32(s as u32);
                    Some(self.place(out, Op::Bin(Bin::Shl, x, s)))
                }
                _ => None,
            },
            Op::Bin(op @ (Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor), a, b) => {
                let a = self.low_word(a, depth, out)?;
                let b = self.low_word(b, depth, out)?;
                Some(self.place(out, Op::Bin(op, a, b)))
            }
            _ => None,
        }
    }

    /// `(x << l) >> r` or `((x << l) + k) >> r`, `l >= r`, `k` a multiple of `1 << r`: the
    /// operation that gives it without the shift there and back.
    fn shifted_back(&mut self, v: V, r: V, out: &mut Vec<u32>) -> Option<Op> {
        let (32, r @ 1..32) = self.int_k(r)? else { return None };
        let (shl, k) = match self.split_add_sub_k(32, v) {
            Some((x, k)) => (x, k & 0xFFFF_FFFF),
            None => (v, 0),
        };
        let V::Inst(s) = shl else { return None };
        let Op::Bin(Bin::Shl, x, l) = self.insts[s as usize].op else {
            return None;
        };
        let (32, l) = self.int_k(l)? else { return None };
        if l < r || l >= 32 || k & ((1 << r) - 1) != 0 {
            return None;
        }
        let mut x = x;
        if l > r {
            let by = self.i32((l - r) as u32);
            x = self.place(out, Op::Bin(Bin::Shl, x, by));
        }
        if k != 0 {
            let k = self.i32((k >> r) as u32);
            x = self.place(out, Op::Bin(Bin::Add, x, k));
        }
        let kept = self.i32(u32::MAX >> r);
        Some(Op::Bin(Bin::And, x, kept))
    }

    /// Both rewrites over the program; whether one was made.
    pub(super) fn narrow_addresses(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut next = Vec::with_capacity(body.len());
            for i in body {
                let mut made = Vec::new();
                let ty = self.insts[i as usize].ty;
                let op = match self.insts[i as usize].op {
                    Op::Cast(Cast::Trunc, x)
                        if self.int_bits(ty) == Some(32) && matches!(x, V::Inst(j) if matches!(self.insts[j as usize].op, Op::Bin(..))) =>
                    {
                        let zero = self.i32(0);
                        self.low_word(x, 8, &mut made).map(|v| Op::Bin(Bin::Or, v, zero))
                    }
                    Op::Bin(Bin::LShr, x, s) if self.int_bits(ty) == Some(32) => self.shifted_back(x, s, &mut made),
                    _ => None,
                };
                if let Some(op) = op {
                    self.insts[i as usize].op = op;
                    next.append(&mut made);
                    changed = true;
                }
                next.push(i);
            }
            self.blocks[b].body = next;
        }
        changed
    }
}
