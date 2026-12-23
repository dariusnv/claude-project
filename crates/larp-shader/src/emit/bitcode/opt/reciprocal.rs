//! Reciprocals: of a power, one power of the negated exponent; of a sum that cannot be `-0`, no
//! infinity below.

use super::*;

impl Module {
    /// `1 / exp2(x)`, where nothing else reads the power, is `exp2(-x)`: a program that divides
    /// by a `pow` pays one trip to the card's unit for such functions, not two. The two differ
    /// by the rounding of the reciprocal, less than two hosts' `exp2` do. The ends agree: an
    /// exponent of `-Inf` gives `+Inf`, of `+Inf` zero, and a NaN stays one.
    pub(super) fn reciprocals_of_powers(&mut self) -> bool {
        let mut readers = vec![0u32; self.insts.len()];
        let mut found = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                let inst = &self.insts[i as usize];
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize] += 1;
                    }
                });
                if let Op::Bin(Bin::SDiv, one, V::Inst(e)) = inst.op
                    && self.float_k(one) == Some(1.0)
                    && let Some((21, x)) = self.unary_code(&self.insts[e as usize].op)
                {
                    found.push((b, i, e, x));
                }
            }
        }
        found.retain(|f| readers[f.2 as usize] == 1);
        for &(b, i, e, x) in &found {
            let minus = self.f32(0x8000_0000);
            let ty = self.insts[i as usize].ty;
            let negated = self.insts.len() as u32;
            self.insts.push(Inst { ty, op: Op::Bin(Bin::Sub, minus, x) });
            let mut power = self.insts[e as usize].op.clone();
            if let Op::Call(_, args) = &mut power {
                args[1] = V::Inst(negated);
            }
            self.insts[i as usize].op = power;
            let at = self.blocks[b].body.iter().position(|&n| n == i).unwrap();
            self.blocks[b].body.insert(at, negated);
        }
        !found.is_empty()
    }

    /// Whether `v` is a sum with a constant that is well off zero, or a whole number. Such a
    /// value is `+0` where it is zero (equal numbers of opposite sign add up to `+0`), and no
    /// smaller than the constant's last bits where it is not: its reciprocal is `+Inf` or
    /// below `2^60`, never `-Inf`.
    pub(super) fn never_minus_zero(&self, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let off = |v: V, least: f32| self.float_k(v).is_some_and(|k| k.is_finite() && k.abs() >= least);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub, a, b) => off(*a, 2f32.powi(-30)) || off(*b, 2f32.powi(-30)),
            Op::Cast(Cast::SiToFp, _) => true,
            // (one rounding: the product's own last bits count)
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.tertiary.f32" => {
                self.int_k(args[0]) == Some((32, 46)) && off(args[3], 2f32.powi(-10))
            }
            _ => false,
        }
    }
}
