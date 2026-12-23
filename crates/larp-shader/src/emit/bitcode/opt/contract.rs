//! Float products and sums made one `FMad`.
//!
//! Not bit-exact: a contracted sum rounds once where the console rounds twice, so it stays off
//! the values that must be the same in every program or that a NaN test reads
//! ([`Module::strict_floats`]). `FMad` assumes nothing of its operands: a NaN or an infinity
//! goes through it as through the product and the sum.
//!
//! It stands in for fast-math flags. NVIDIA's D3D12 compiler (621.40, RTX 5080) makes the same
//! code of a flagged product and sum as of an `FMad`, and nothing of `arcp` on a reciprocal.
//! What else the flags give it is leave to reorder sums and to drop `+ 0.0`, which is how
//! [`Module::add_zero_to_legacy_muls`] keeps the console's zeros.

use super::*;

/// A product to contract: its factors, and the test of a legacy multiply's guard over it.
struct Product {
    x: V,
    y: V,
    zero_test: Option<V>,
    /// `FMad(x, y, +0.0)`: `+0` where a factor is zero ([`super::finite`]).
    plus_zero: bool,
}

impl Module {
    /// The instructions whose floats keep the console's roundings: whatever the outputs
    /// [`Module::strict_outputs`] (position, depth, clip and cull distances) are made of, through
    /// group-shared memory too, and whatever a NaN or infinity test reads.
    fn strict_floats(&self) -> Vec<bool> {
        let mut strict = vec![false; self.insts.len()];
        let mut work = Vec::new();
        let mark = |v: V, strict: &mut Vec<bool>, work: &mut Vec<u32>| {
            if let V::Inst(i) = v
                && !std::mem::replace(&mut strict[i as usize], true)
            {
                work.push(i);
            }
        };
        let insts = || {
            self.blocks.iter().flat_map(|b| &b.body).map(|&i| &self.insts[i as usize].op)
        };
        for op in insts() {
            match op {
                Op::Cmp(pred::ORD | pred::UNO, a, b) => {
                    mark(*a, &mut strict, &mut work);
                    mark(*b, &mut strict, &mut work);
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let output = || {
                        self.int_k(args[1]).is_some_and(|(_, id)| self.strict_outputs.contains(&(id as u32)))
                    };
                    if name.starts_with("dx.op.isSpecialFloat.") {
                        mark(args[1], &mut strict, &mut work);
                    } else if (name.starts_with("dx.op.storeOutput.") || name.starts_with("dx.op.storeVertexOutput."))
                        && output()
                    {
                        mark(args[4], &mut strict, &mut work);
                    }
                }
                _ => {}
            }
        }
        let mut shared = false;
        while let Some(i) = work.pop() {
            let op = &self.insts[i as usize].op;
            if matches!(op, Op::Load(..)) && !std::mem::replace(&mut shared, true) {
                for op in insts() {
                    if let Op::Store(_, v) = op {
                        mark(*v, &mut strict, &mut work);
                    }
                }
            }
            for_each_operand(op, |v| mark(v, &mut strict, &mut work));
        }
        strict
    }

    /// Whether `v` may be `-0.0` other than by an underflow.
    fn maybe_neg_zero(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k == 0.0 && k.is_sign_negative();
        }
        let V::Inst(i) = v else { return true };
        if depth == 0 {
            return true;
        }
        match self.insts[i as usize].op {
            // A sum is `-0.0` only where both terms are.
            Op::Bin(Bin::Add, a, b) => self.maybe_neg_zero(a, depth - 1) && self.maybe_neg_zero(b, depth - 1),
            Op::Select(c, t, f) => match self.match_legacy_mul_select(c, t, f) {
                Some((_, _, single)) => single,
                None => self.maybe_neg_zero(t, depth - 1) || self.maybe_neg_zero(f, depth - 1),
            },
            Op::Call(f, ref args) => match (self.funcs[f as usize].name.as_str(), args.first().and_then(|&k| self.int_k(k))) {
                // FAbs, Exp.
                ("dx.op.unary.f32", Some((_, 6 | 21))) => false,
                ("dx.op.tertiary.f32", Some((_, 46))) => self.maybe_neg_zero(args[3], depth - 1),
                _ => true,
            },
            _ => true,
        }
    }

    /// The product `v` is, if this block makes it for one reader only and it is not strict.
    fn product(&self, v: V, own: &dyn Fn(u32) -> bool) -> Option<Product> {
        let V::Inst(i) = v else { return None };
        if !own(i) {
            return None;
        }
        match self.insts[i as usize].op {
            Op::Bin(Bin::Mul, x, y) => Some(Product { x, y, zero_test: None, plus_zero: false }),
            Op::Call(f, ref args)
                if self.funcs[f as usize].name == "dx.op.tertiary.f32"
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                    && self.is_pos_zero_f32_const(args[3]) =>
            {
                Some(Product { x: args[1], y: args[2], zero_test: None, plus_zero: true })
            }
            Op::Select(c, t, f) => {
                let _ = self.match_legacy_mul_select(c, t, f)?;
                let V::Inst(m) = f else { return None };
                let Op::Bin(Bin::Mul, x, y) = self.insts[m as usize].op else { return None };
                own(m).then_some(Product { x, y, zero_test: Some(c), plus_zero: false })
            }
            _ => None,
        }
    }

    /// The factors of the product `v` is, whoever reads it.
    fn factors(&self, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Mul, x, y) => Some((x, y)),
            Op::Bin(Bin::Sub, z, x) if self.float_k(z) == Some(0.0) => self.factors(x),
            Op::Select(c, t, f) if self.match_legacy_mul_select(c, t, f).is_some() => self.factors(f),
            Op::Call(f, ref args)
                if self.funcs[f as usize].name == "dx.op.tertiary.f32"
                    && self.int_k(args[0]).is_some_and(|(_, k)| k == 46)
                    && self.is_pos_zero_f32_const(args[3]) =>
            {
                Some((args[1], args[2]))
            }
            _ => None,
        }
    }

    /// `x * y + c` as one `FMad`, where the product has no other reader. A legacy multiply's
    /// guard moves over the sum: where a factor is zero the sum is `c` itself, unless `c` may be
    /// `-0.0` and something can tell. `a * b - b * a` stays two roundings: it is exactly zero,
    /// and one rounding would leave a residue of either sign for a square root to trip over.
    pub(super) fn contract_products(&mut self) {
        let strict = self.strict_floats();
        let seen = self.zero_signs_seen();
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
        }
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut fmad = None;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            let mut body = Vec::with_capacity(self.blocks[b].body.len());
            for i in std::mem::take(&mut self.blocks[b].body) {
                home[i as usize] = b;
                let own = |m: u32| {
                    home.get(m as usize) == Some(&b) && uses[m as usize] == 1 && !strict[m as usize]
                };
                let float = matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float);
                let sum = match self.insts[i as usize].op {
                    _ if !float || strict[i as usize] => None,
                    Op::Bin(Bin::Add, p, q) => {
                        [(p, q), (q, p)].into_iter().find_map(|(m, c)| Some((self.product(m, &own)?, c, false)))
                    }
                    Op::Bin(Bin::Sub, p, q) => {
                        let less_k = self.float_k(q).filter(|k| k.is_finite()).and_then(|k| {
                            let m = self.product(p, &own)?;
                            Some((m, self.f32((-k).to_bits()), false))
                        });
                        // `c - x * k`: the constant takes the sign.
                        less_k.or_else(|| Some((self.product(q, &own)?, p, true)))
                    }
                    _ => None,
                };
                let Some((Product { mut x, mut y, zero_test, plus_zero: signed }, c, negated)) = sum else {
                    body.push(i);
                    continue;
                };
                let same = self.factors(c).is_some_and(|(p, q)| (p, q) == (x, y) || (q, p) == (x, y));
                let plus_zero = self.float_k(c) == Some(0.0);
                let guard_ok = zero_test.is_none() && !signed || !seen[i as usize] || !self.maybe_neg_zero(c, 6);
                if same || plus_zero || !guard_ok {
                    body.push(i);
                    continue;
                }
                if negated {
                    if let Some(k) = self.float_k(x).filter(|k| k.is_finite()) {
                        x = self.f32((-k).to_bits());
                    } else if let Some(k) = self.float_k(y).filter(|k| k.is_finite()) {
                        y = self.f32((-k).to_bits());
                    } else {
                        body.push(i);
                        continue;
                    }
                }
                let (f, code) = *fmad.get_or_insert_with(|| {
                    let (f32t, i32t) = (self.float(), self.int(32));
                    let ty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
                    self.ptr(ty);
                    let V::Func(f) = self.function("dx.op.tertiary.f32", ty, Some(Attr::ReadNone), false) else {
                        unreachable!()
                    };
                    (f, self.i32(46))
                });
                let sum = Op::Call(f, vec![code, x, y, c]);
                if let Some(z) = zero_test {
                    let ty = self.insts[i as usize].ty;
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst { ty, op: sum });
                    body.push(id);
                    self.insts[i as usize].op = Op::Select(z, c, V::Inst(id));
                } else {
                    self.insts[i as usize].op = sum;
                }
                body.push(i);
            }
            self.blocks[b].body = body;
        }
    }
}
