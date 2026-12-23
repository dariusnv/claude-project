//! `|r|` where `r = 1 / d` is an infinity, else `r`: the same quotient with no `-0` below it.
//!
//! The compiler asks this of a reciprocal (`v_cmp_class` for both infinities, then a select) so
//! that 1/-0 is +infinity too. [`super::finite`] bounds the quotient, and the test behind the
//! bound could never hold: 1/-0 stayed negative. A divisor that is never `-0` needs no test, and
//! `d + 0.0` is one: it makes `-0` (and a flushed denormal) `+0`, and leaves every other `d`.

use super::*;

impl Module {
    /// `v` before the casts of its bits.
    fn bare(&self, mut v: V) -> V {
        while let V::Inst(i) = v
            && let Op::Cast(Cast::Bitcast, x) = self.insts[i as usize].op
        {
            v = x;
        }
        v
    }

    /// Whether `d` is a sum with a constant so large that a zero result is exact, and `+0`.
    fn tested_never_minus_zero(&self, d: V) -> bool {
        let V::Inst(i) = d else { return false };
        let k = |v: V| self.float_k(v).is_some_and(|k| k.is_finite() && k.abs() >= 1.0 / 1024.0);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub, a, b) => k(a) || k(b),
            _ => false,
        }
    }

    /// The quotient `r` where `op` is `select(|r| == infinity, |r|, r)`.
    fn folded_infinity(&self, op: &Op) -> Option<u32> {
        let &Op::Select(V::Inst(test), size, r) = op else { return None };
        let Op::Cmp(pred::EQ, a, b) = self.insts[test as usize].op else { return None };
        let infinity = |v: V| self.int_k(v) == Some((32, 0x7F80_0000));
        let tested = if infinity(b) { a } else if infinity(a) { b } else { return None };
        let size = self.bare(size);
        if self.bare(tested) != size {
            return None;
        }
        let (V::Inst(size), V::Inst(r)) = (size, self.bare(r)) else { return None };
        let Op::Bin(Bin::And, a, b) = self.insts[size as usize].op else { return None };
        let magnitude = |v: V| self.int_k(v) == Some((32, 0x7FFF_FFFF));
        let word = if magnitude(b) { a } else if magnitude(a) { b } else { return None };
        let Op::Bin(Bin::SDiv, one, _) = self.insts[r as usize].op else { return None };
        (self.bare(word) == V::Inst(r) && self.float_k(one) == Some(1.0)).then_some(r)
    }

    pub(super) fn drop_infinity_tests(&mut self) -> bool {
        let float = self.float();
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for i in std::mem::take(&mut self.blocks[b].body) {
                if let Some(r) = self.folded_infinity(&self.insts[i as usize].op) {
                    let Op::Bin(_, one, d) = self.insts[r as usize].op else { unreachable!() };
                    let d = if self.tested_never_minus_zero(d) {
                        d
                    } else {
                        let zero = self.f32(0);
                        self.bin(b, Bin::Add, d, zero)
                    };
                    if self.insts[i as usize].ty == float {
                        self.insts[i as usize].op = Op::Bin(Bin::SDiv, one, d);
                    } else {
                        let q = self.bin(b, Bin::SDiv, one, d);
                        self.insts[i as usize].op = Op::Cast(Cast::Bitcast, q);
                    }
                    changed = true;
                }
                self.blocks[b].body.push(i);
            }
        }
        changed
    }
}
