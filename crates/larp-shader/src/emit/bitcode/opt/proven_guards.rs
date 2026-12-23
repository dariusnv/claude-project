//! Zero guards of legacy multiplies taken off where the values prove them needless.
//!
//! The console's legacy multiply gives `+0` where a factor is zero. The plain product differs
//! from it in two ways: `0 * Inf` and `0 * NaN` are NaN, and a zero product takes the sign of
//! its factors. So a guard goes where both hold:
//!
//! - the factor beside the zero is finite. Only a proof counts ([`super::flm_bounds`]): what a
//!   program loads or samples may be anything, and an assumption that it is finite once hid the
//!   player's body in reflections and left black squares on the water;
//! - nothing the product reaches can tell `-0` from `+0` ([`Module::zero_signs_seen`]).
//!
//! With one factor proven finite, only that one is tested for zero: where the other is zero, the
//! product with a finite factor is zero by itself.

use super::*;

/// What an instruction can tell of the sign of a zero operand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sees {
    /// Nothing: its result is the same for both.
    Never,
    /// Only the sign of a zero (or its bits) in its own result.
    Through,
    Always,
}

impl Module {
    /// How the instruction `op` reads its operand `v`.
    fn sees_zero_sign(&self, op: &Op, v: V) -> Sees {
        use Sees::*;
        let float = |v: V| matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float | TypeDef::Half);
        match op {
            Op::Phi(_) => Through,
            Op::Select(c, _, _) if *c != v => Through,
            // Float compares take the two zeros as equal.
            Op::Cmp(_, a, _) if float(*a) => Never,
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, _) if float(*a) => Through,
            // The numerator's sign goes to a zero quotient, the denominator's to an infinity.
            Op::Bin(Bin::SDiv, a, b) if float(*a) && *b != v => Through,
            Op::Bin(Bin::And, a, b) if [a, b].iter().any(|&&k| self.int_k(k) == Some((32, 0x7fff_ffff))) => Never,
            Op::Cast(Cast::Bitcast, _) => Through,
            Op::Cast(Cast::FpToUi | Cast::FpToSi, _) => Never,
            Op::Cast(Cast::FpTrunc | Cast::FpExt, _) => Through,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = args.first().and_then(|&k| self.int_k(k)).map(|(_, k)| k);
                match (name, code) {
                    // FAbs, Cos, Exp, Log.
                    ("dx.op.unary.f32", Some(6 | 12 | 21 | 23)) => Never,
                    // Saturate, Sin, Frc, Sqrt, the roundings.
                    ("dx.op.unary.f32", Some(7 | 13 | 22 | 24 | 26..=29)) => Through,
                    ("dx.op.binary.f32", Some(35 | 36)) | ("dx.op.tertiary.f32", Some(46)) => Through,
                    ("dx.op.isSpecialFloat.f32", _) => Never,
                    // Coordinates, levels, gradients and compared depths of a texture read.
                    (s, _) if s.starts_with("dx.op.sample") || s.starts_with("dx.op.textureGather") => Never,
                    // Derivatives, and reads of one other lane.
                    (_, Some(83..=86 | 117 | 118 | 122)) => Through,
                    _ => Always,
                }
            }
            _ => Always,
        }
    }

    /// For each instruction, whether something the program does can depend on the sign of its
    /// result where that is zero. Whatever is not known to ignore it counts as seeing it: a
    /// store of any kind, an integer operation on the bits, a division by the value.
    pub(super) fn zero_signs_seen(&self) -> Vec<bool> {
        let mut seen = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mark = |v: V, seen: &mut Vec<bool>, work: &mut Vec<u32>| {
            if let V::Inst(i) = v
                && !std::mem::replace(&mut seen[i as usize], true)
            {
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                let op = &self.insts[i as usize].op;
                for_each_operand(op, |v| {
                    if self.sees_zero_sign(op, v) == Sees::Always {
                        mark(v, &mut seen, &mut work);
                    }
                });
            }
        }
        while let Some(i) = work.pop() {
            let op = &self.insts[i as usize].op;
            for_each_operand(op, |v| {
                if self.sees_zero_sign(op, v) == Sees::Through {
                    mark(v, &mut seen, &mut work);
                }
            });
        }
        seen
    }

    /// Takes the zero guards off that the values prove needless, or narrows them to the factor
    /// that needs one (see the module's notes).
    pub(super) fn drop_proven_guards(&mut self) -> bool {
        let guards: Vec<(usize, u32, V, V, V, bool)> = (0..self.blocks.len())
            .flat_map(|b| self.blocks[b].body.iter().map(move |&i| (b, i)))
            .filter_map(|(b, i)| {
                let Op::Select(c, t, f) = self.insts[i as usize].op else { return None };
                let (x, y, single) = self.match_legacy_mul_select(c, t, f)?;
                Some((b, i, f, x, y, single))
            })
            .collect();
        if guards.is_empty() {
            return false;
        }
        let bounds = self.exp_bounds();
        let seen = self.zero_signs_seen();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut narrowed: FxHashMap<u32, (usize, V)> = FxHashMap::default();
        for (b, i, product, x, y, single) in guards {
            if seen[i as usize] {
                continue;
            }
            let (fx, fy) = (self.bounded_finite(x, &bounds), self.bounded_finite(y, &bounds));
            // A guard for `x` alone needs `y` finite; the lowering leaves `y` out only where it
            // is a normal constant, or where this pass proved `x` finite.
            if fy && (single || fx) {
                repl[i as usize] = Some(product);
            } else if !single && (fx || fy) {
                narrowed.insert(i, (b, if fx { x } else { y }));
            }
        }
        if narrowed.is_empty() && repl.iter().all(Option::is_none) {
            return false;
        }
        let zero = self.f32(0);
        let i1 = self.int(1);
        for b in 0..self.blocks.len() {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut new = Vec::with_capacity(body.len());
            for i in body {
                if repl[i as usize].is_some() {
                    continue;
                }
                if let Some(&(_, x)) = narrowed.get(&i) {
                    let test = self.insts.len() as u32;
                    self.insts.push(Inst { ty: i1, op: Op::Cmp(pred::OEQ, x, zero) });
                    new.push(test);
                    if let Op::Select(c, ..) = &mut self.insts[i as usize].op {
                        *c = V::Inst(test);
                    }
                }
                new.push(i);
            }
            self.blocks[b].body = new;
        }
        repl.resize(self.insts.len(), None);
        self.substitute(&repl);
        true
    }

    /// Every use of a replaced instruction reads its replacement.
    pub(super) fn substitute(&mut self, repl: &[Option<V>]) {
        for b in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = b.term {
                b.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
            for &i in b.phis.iter().chain(&b.body) {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }
}
