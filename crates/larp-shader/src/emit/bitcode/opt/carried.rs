//! Conditions carried through a register.
//!
//! The console keeps a condition as 0 or 1, or 0 or -1, and tests it again later. A compare of
//! `select(c, k1, k2)` with a constant is `c`, its opposite or a constant.

use super::*;

/// What `p` says of two constants of `bits` bits.
fn compared(p: u8, bits: u32, a: u64, b: u64) -> Option<bool> {
    let (sa, sb) = (signed(bits, a), signed(bits, b));
    Some(match p {
        pred::EQ => a == b,
        pred::NE => a != b,
        pred::IUGT => a > b,
        pred::IUGE => a >= b,
        pred::IULT => a < b,
        pred::IULE => a <= b,
        pred::SGT => sa > sb,
        pred::SGE => sa >= sb,
        pred::SLT => sa < sb,
        pred::SLE => sa <= sb,
        _ => return None,
    })
}

impl Module {
    /// Compares of a choice between two constants with a third; whether anything changed.
    pub(super) fn fold_carried_conditions(&mut self) -> bool {
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for k in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[k] as usize;
                let Op::Cmp(p, a, b) = self.insts[i].op else { continue };
                let (s, k, k_first) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some(k)) => (a, k, false),
                    (Some(k), None) => (b, k, true),
                    _ => continue,
                };
                let V::Inst(s) = s else { continue };
                let Op::Select(c, t, f) = self.insts[s as usize].op else { continue };
                let holds = |x: V| {
                    let (bits, x) = self.int_k(x)?;
                    if k_first { compared(p, bits, k.1, x) } else { compared(p, bits, x, k.1) }
                };
                let (Some(t), Some(f)) = (holds(t), holds(f)) else { continue };
                changed = true;
                match (t, f) {
                    (true, false) => repl[i] = Some(c),
                    (false, true) => {
                        let yes = self.bool(true);
                        self.insts[i].op = Op::Bin(Bin::Xor, c, yes);
                    }
                    _ => repl[i] = Some(self.bool(t)),
                }
            }
        }
        if changed {
            for b in &mut self.blocks {
                b.body.retain(|&i| repl[i as usize].is_none());
            }
            self.substitute(&repl);
        }
        changed
    }
}
