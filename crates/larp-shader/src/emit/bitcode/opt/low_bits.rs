//! Integer work around values of which only the low bits are read.
//!
//! - A conversion of the f16 in a word's low half (`legacyF16ToF32`, or a `trunc` to 16 bits)
//!   does not see what the console's register held above it: the `or` that kept the high half
//!   there, and the mask before it, go.
//! - The f32 of such a half made through 16-bit types (`fpext` of the `trunc`) is
//!   `legacyF16ToF32` of the word: the same value, one instruction for three, and one with the
//!   other conversions of that word.
//! - `(x << k) >> k` is `x` without its top `k` bits: one mask.

use super::*;

impl Module {
    /// Whether the low 16 bits of `v` are zero.
    fn no_low_half(&self, v: V) -> bool {
        let k = |v: V| self.int_k(v).map(|(_, k)| k as u32);
        if let Some(k) = k(v) {
            return k & 0xFFFF == 0;
        }
        let V::Inst(i) = v else { return false };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => [a, b].into_iter().any(|v| k(v).is_some_and(|k| k & 0xFFFF == 0)),
            Op::Bin(Bin::Shl, _, s) => k(s).is_some_and(|s| (16..32).contains(&s)),
            _ => false,
        }
    }

    /// A word with the low 16 bits of the i32 `v`, made of less.
    fn low_half_of(&self, mut v: V) -> V {
        while let V::Inst(i) = v {
            v = match self.insts[i as usize].op {
                Op::Bin(Bin::Or | Bin::Add | Bin::Xor, a, b) if self.no_low_half(b) => a,
                Op::Bin(Bin::Or | Bin::Add | Bin::Xor, a, b) if self.no_low_half(a) => b,
                Op::Bin(Bin::And, a, b) if self.int_k(b).is_some_and(|(_, k)| k & 0xFFFF == 0xFFFF) => a,
                Op::Bin(Bin::And, a, b) if self.int_k(a).is_some_and(|(_, k)| k & 0xFFFF == 0xFFFF) => b,
                _ => break,
            };
        }
        v
    }

    /// The i32 whose low half is the f16 `v`.
    fn word_of_half(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Cast(Cast::Bitcast, bits) = self.insts[i as usize].op else { return None };
        let V::Inst(i) = bits else { return None };
        let Op::Cast(Cast::Trunc, x) = self.insts[i as usize].op else { return None };
        let halves = self.int_bits(self.type_of(bits)) == Some(16) && self.int_bits(self.type_of(x)) == Some(32);
        halves.then_some(x)
    }

    pub(super) fn read_low_bits(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n] as usize;
                let ty = self.insts[i].ty;
                let op = match self.insts[i].op {
                    Op::Call(f, ref args) if self.funcs[f as usize].name == "dx.op.legacyF16ToF32" => {
                        let low = self.low_half_of(args[1]);
                        (low != args[1]).then(|| Op::Call(f, vec![args[0], low]))
                    }
                    Op::Cast(Cast::Trunc, x) if self.int_bits(ty) == Some(16) && self.int_bits(self.type_of(x)) == Some(32) => {
                        let low = self.low_half_of(x);
                        (low != x).then_some(Op::Cast(Cast::Trunc, low))
                    }
                    Op::Cast(Cast::FpExt, h) if matches!(self.types[ty.0 as usize], TypeDef::Float) => {
                        self.word_of_half(h).map(|x| {
                            let low = self.low_half_of(x);
                            let i32t = self.int(32);
                            let fty = self.func_ty(ty, vec![i32t, i32t]);
                            self.ptr(fty);
                            let V::Func(f) = self.function("dx.op.legacyF16ToF32", fty, Some(Attr::ReadNone), false) else {
                                unreachable!()
                            };
                            Op::Call(f, vec![self.i32(131), low])
                        })
                    }
                    Op::Bin(Bin::LShr, V::Inst(l), s) if self.int_bits(ty) == Some(32) => {
                        match (self.int_k(s), &self.insts[l as usize].op) {
                            (Some((_, k)), &Op::Bin(Bin::Shl, x, left)) if left == s && (1..32).contains(&k) => {
                                Some(Op::Bin(Bin::And, x, self.i32(u32::MAX >> k)))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                if let Some(op) = op {
                    self.insts[i].op = op;
                    changed = true;
                }
            }
        }
        changed
    }
}
