//! A float rounded to a half and widened again, kept as the float.
//!
//! The lowering makes a 16-bit interpolation with its low 13 mantissa bits cleared, then narrows
//! it (`legacyF32ToF16`): what a half cannot hold is gone before the conversion. Widened again it
//! is the float it was, so where the program only computes with it neither conversion is needed.
//! Below 2^-14 the float keeps up to ten bits under the half's last place, less than 2^-24.

use super::*;

impl Module {
    /// `x` where `v` is `x op k`, `k` a constant that `fits`.
    fn beside_k(&self, op: Bin, v: V, fits: impl Fn(u32) -> bool) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(o, a, b) = self.insts[i as usize].op else { return None };
        let k = |v: V| self.int_k(v).is_some_and(|(bits, k)| bits == 32 && fits(k as u32));
        match o == op {
            true if k(b) => Some(a),
            true if k(a) && op != Bin::Shl && op != Bin::LShr => Some(b),
            _ => None,
        }
    }

    /// The float whose half the 16 bits of `v` from bit 16 (`high`) or bit 0 up are.
    fn half_source(&self, v: V, high: bool, depth: u32) -> Option<V> {
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return None };
        let bits = if high { 0xFFFF_0000 } else { 0xFFFF };
        if let Some(x) = self.beside_k(Bin::And, v, |k| k & bits == bits) {
            return self.half_source(x, high, depth);
        }
        if high && let Some(x) = self.beside_k(Bin::Shl, v, |k| k == 16) {
            return self.half_source(x, false, depth);
        }
        if !high && let Some(x) = self.beside_k(Bin::LShr, v, |k| k == 16) {
            return self.half_source(x, true, depth);
        }
        let clear = |v: V| match high {
            true => self.unsigned_max(v, 32, 6) <= 0xFFFF,
            false => {
                self.int_k(v).is_some_and(|(_, k)| k & 0xFFFF == 0)
                    || self.beside_k(Bin::And, v, |k| k & 0xFFFF == 0).is_some()
                    || self.beside_k(Bin::Shl, v, |k| (16..32).contains(&k)).is_some()
            }
        };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Or, a, b) if clear(*a) => self.half_source(*b, high, depth),
            Op::Bin(Bin::Or, a, b) if clear(*b) => self.half_source(*a, high, depth),
            Op::Call(f, args) if !high && self.funcs[*f as usize].name == "dx.op.legacyF32ToF16" => {
                let V::Inst(cast) = args[1] else { return None };
                let Op::Cast(Cast::Bitcast, word) = self.insts[cast as usize].op else { return None };
                self.beside_k(Bin::And, word, |k| k & 0x1FFF == 0).map(|_| args[1])
            }
            _ => None,
        }
    }

    pub(super) fn drop_half_trips(&mut self) -> bool {
        if !self.funcs.iter().any(|f| f.name == "dx.op.legacyF32ToF16") {
            return false;
        }
        let float = self.float();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for b in &self.blocks {
            for &i in &b.body {
                let inst = &self.insts[i as usize];
                let word = match &inst.op {
                    Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.legacyF16ToF32" => args[1],
                    Op::Cast(Cast::FpExt, V::Inst(half)) if inst.ty == float => {
                        let Op::Cast(Cast::Bitcast, V::Inst(low)) = self.insts[*half as usize].op else { continue };
                        let Op::Cast(Cast::Trunc, word) = self.insts[low as usize].op else { continue };
                        if self.int_bits(self.type_of(word)) != Some(32) {
                            continue;
                        }
                        word
                    }
                    _ => continue,
                };
                repl[i as usize] = self.half_source(word, false, 12);
            }
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
