//! Zero guards of legacy multiplies taken off by keeping infinities out of the arithmetic.
//!
//! The console's legacy multiply gives `+0` where a factor is zero, whatever the other is. The
//! plain product gives a NaN there if the other is an infinity or a NaN, so each guarded product
//! costs two compares, an `or` and a select. But a program makes those values in few places: a
//! reciprocal, a reciprocal square root or a logarithm of zero, a root of a negative number, an
//! exponential that overflows. Bounded there ([`BOUND`]), `0 * x` is zero by itself, and the
//! guards behind them go.
//!
//! What the bound changes: a product of an infinity and a number is a very large number instead,
//! which compares, clamps and saturates the same way. Compares and tests of the value itself read
//! it as it was. What a program loads is taken as finite. The sign of a zero stays the console's
//! where something can tell it (`FMad(x, y, +0.0)`). Guards of factors whose own arithmetic can
//! overflow all the same, as a product of three reciprocals, stay.

use super::*;

/// `2^50`: the product of two, times a number a program loads, is still finite.
const BOUND: f32 = (1u64 << flm_bounds::SOURCE) as f32;

/// How a value that may be infinite or a NaN is bounded.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Clamp {
    /// Above and below.
    Both,
    /// Above: it is never negative, nor a NaN.
    Above,
    /// Below: a logarithm.
    Below,
    /// A NaN is zero: a root.
    Zero,
    /// A NaN is zero, and above.
    ZeroAbove,
}

impl Module {
    pub(super) fn unary_code(&self, op: &Op) -> Option<(u64, V)> {
        let Op::Call(f, args) = op else { return None };
        if self.funcs[*f as usize].name != "dx.op.unary.f32" {
            return None;
        }
        Some((self.int_k(args[0])?.1 as u64, args[1]))
    }

    /// Whether `v` is at least `1 / BOUND`.
    fn off_zero(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k >= 1.0 / BOUND;
        }
        let (V::Inst(i), true) = (v, depth > 0) else { return false };
        let off = |v: V| self.off_zero(v, depth - 1);
        let nonneg = |v: V| self.float_nonneg_info(v, 8).nonneg_zero;
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => off(*a) && (nonneg(*b) || off(*b)) || nonneg(*a) && off(*b),
            Op::Select(_, a, b) => off(*a) && off(*b),
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.binary.f32" => {
                match self.int_k(args[0]) {
                    Some((_, 35)) => off(args[1]) || off(args[2]),
                    Some((_, 36)) => off(args[1]) && off(args[2]),
                    _ => false,
                }
            }
            _ => self.unary_code(&self.insts[i as usize].op).is_some_and(|(code, x)| code == 24 && off(x)),
        }
    }

    /// Whether `i` makes infinities or NaNs of finite operands in ordinary use, and its bound.
    fn makes_infinite(&self, i: u32, bounds: &[Option<flm_bounds::ExpBound>]) -> Option<Clamp> {
        if self.bounded_finite(V::Inst(i), bounds) {
            return None;
        }
        let inst = &self.insts[i as usize];
        if let Op::Bin(Bin::SDiv, _, d) = inst.op {
            let float = matches!(self.types[inst.ty.0 as usize], TypeDef::Float);
            let clamp = if self.float_nonneg_info(d, 8).nonneg_zero { Clamp::Above } else { Clamp::Both };
            return (float && self.float_k(d).is_none() && !self.off_zero(d, 6)).then_some(clamp);
        }
        let (code, x) = self.unary_code(&inst.op)?;
        let nonneg = self.float_nonneg_info(x, 8).nonneg_zero;
        match code {
            21 => {
                let fits = matches!(x, V::Inst(j) if bounds[j as usize].is_some_and(|b| b.finite_exp()));
                (!fits).then_some(Clamp::Above)
            }
            23 | 25 if self.off_zero(x, 6) => None,
            23 => Some(Clamp::Below),
            24 => (!nonneg).then_some(Clamp::Zero),
            25 => Some(if nonneg { Clamp::Above } else { Clamp::ZeroAbove }),
            _ => None,
        }
    }

    /// The operands whose infinities and NaNs `op` hands on.
    pub(super) fn hands_on(&self, op: &Op, mut f: impl FnMut(V)) {
        match op {
            Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
            Op::Select(_, a, b) => {
                f(*a);
                f(*b);
            }
            Op::Cast(Cast::Bitcast | Cast::FpTrunc | Cast::FpExt, _) => for_each_operand(op, f),
            // Integers made of bits are no floats, but where only the sign is changed.
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => {
                let sign = |v: V| matches!(self.int_k(v), Some((32, k)) if [0x7fff_ffff, 0x8000_0000].contains(&(k as u32)));
                match (sign(*a), sign(*b)) {
                    (_, true) => f(*a),
                    (true, _) => f(*b),
                    _ => {}
                }
            }
            Op::Bin(_, a, _) if matches!(self.types[self.type_of(*a).0 as usize], TypeDef::Float) => for_each_operand(op, f),
            Op::Call(g, _) => {
                let name = self.funcs[*g as usize].name.as_str();
                let lanes = name.starts_with("dx.op.quad") || name.starts_with("dx.op.wave");
                let sums = ["dx.op.unary.f32", "dx.op.binary.f32", "dx.op.tertiary.f32", "dx.op.dot"];
                if lanes || sums.iter().any(|p| name.starts_with(p)) {
                    for_each_operand(op, f);
                }
            }
            _ => {}
        }
    }

    /// `product`'s factors as `FMad(x, y, +0.0)`: one rounding, so an underflow keeps its sign.
    pub(super) fn signed_product(&mut self, product: V) -> Op {
        let V::Inst(p) = product else { unreachable!() };
        let Op::Bin(Bin::Mul, x, y) = self.insts[p as usize].op else { unreachable!() };
        let (f32t, i32t) = (self.float(), self.int(32));
        let ty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(ty);
        let V::Func(f) = self.function("dx.op.tertiary.f32", ty, Some(Attr::ReadNone), false) else { unreachable!() };
        Op::Call(f, vec![self.i32(46), x, y, self.f32(0)])
    }

    /// Bounds what can be infinite and takes off the guards that leaves needless.
    pub(super) fn finite_sources(&mut self) -> bool {
        let mut guards = Vec::new();
        for b in &self.blocks {
            for &i in &b.body {
                if let Op::Select(c, t, f) = self.insts[i as usize].op
                    && let Some((x, y, _)) = self.match_legacy_mul_select(c, t, f)
                {
                    guards.push((i, f, x, y));
                }
            }
        }
        if guards.is_empty() {
            return false;
        }
        let bounds = self.exp_bounds();
        let usual = self.usual_bounds();
        let seen = self.zero_signs_seen();

        // What an infinite constant goes into: those guards stay. (NaN bits, all of them -1, are a
        // whole number in a register that holds a float elsewhere.)
        let n = self.insts.len();
        let mut readers: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut dirty = vec![false; n];
        let mut work = Vec::new();
        let bad = |v: V| {
            let bits = match self.int_k(v) {
                Some((32, k)) => Some(f32::from_bits(k as u32)),
                _ => self.float_k(v),
            };
            bits.is_some_and(f32::is_infinite)
        };
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                let float = |v: V| matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float);
                let op = &self.insts[i as usize].op;
                let joins = matches!(op, Op::Phi(_) | Op::Select(..) | Op::Cast(Cast::Bitcast, _));
                self.hands_on(op, |v| match v {
                    V::Inst(j) => readers[j as usize].push(i),
                    _ if (joins || float(v)) && bad(v) && !dirty[i as usize] => {
                        dirty[i as usize] = true;
                        work.push(i);
                    }
                    _ => {}
                });
            }
        }
        while let Some(i) = work.pop() {
            for &r in &readers[i as usize] {
                if !std::mem::replace(&mut dirty[r as usize], true) {
                    work.push(r);
                }
            }
        }
        let clean = |v: V| match v {
            V::Inst(i) => {
                !dirty[i as usize] && self.bounded_finite(v, &usual) || self.bounded_finite(v, &bounds)
            }
            _ => !bad(v),
        };
        guards.retain(|&(_, _, x, y)| clean(x) && clean(y));
        if guards.is_empty() {
            return false;
        }

        // What their factors are made of, back to what makes infinities.
        let mut met = vec![false; n];
        let mut clamps: FxHashMap<u32, Clamp> = FxHashMap::default();
        let mut stack: Vec<V> = guards.iter().flat_map(|g| [g.2, g.3]).collect();
        while let Some(v) = stack.pop() {
            let V::Inst(i) = v else { continue };
            if std::mem::replace(&mut met[i as usize], true) {
                continue;
            }
            if let Some(clamp) = self.makes_infinite(i, &bounds) {
                clamps.insert(i, clamp);
            }
            self.hands_on(&self.insts[i as usize].op, |v| stack.push(v));
        }

        let f32t = self.float();
        let mut bounded: FxHashMap<u32, V> = FxHashMap::default();
        for b in 0..self.blocks.len() {
            for i in std::mem::take(&mut self.blocks[b].body) {
                self.blocks[b].body.push(i);
                let Some(&clamp) = clamps.get(&i) else { continue };
                let mut v = V::Inst(i);
                let (low, high) = match clamp {
                    Clamp::Both => (Some(-BOUND), true),
                    Clamp::Above => (None, true),
                    Clamp::Below => (Some(-BOUND), false),
                    Clamp::Zero => (Some(0.0), false),
                    Clamp::ZeroAbove => (Some(0.0), true),
                };
                let mut limit = |m: &mut Self, code: u32, k: f32| {
                    let i32t = m.int(32);
                    let ty = m.func_ty(f32t, vec![i32t, f32t, f32t]);
                    m.ptr(ty);
                    let f = m.function("dx.op.binary.f32", ty, Some(Attr::ReadNone), false);
                    let args = vec![m.i32(code), v, m.f32(k.to_bits())];
                    v = m.call(b, f, args);
                };
                if let Some(k) = low {
                    limit(self, 35, k);
                }
                if high {
                    limit(self, 36, BOUND);
                }
                bounded.insert(i, v);
            }
        }
        // Tests of the value itself, its bits and what is stored of it read it as it was.
        let limits: FxHashMap<u32, ()> = (n as u32..self.insts.len() as u32).map(|i| (i, ())).collect();
        for b in 0..self.blocks.len() {
            for k in 0..self.blocks[b].phis.len() + self.blocks[b].body.len() {
                let phis = self.blocks[b].phis.len();
                let i = if k < phis { self.blocks[b].phis[k] } else { self.blocks[b].body[k - phis] };
                let mut reads = false;
                self.hands_on(&self.insts[i as usize].op, |_| reads = true);
                if !reads || limits.contains_key(&i) {
                    continue;
                }
                map_operands(&mut self.insts[i as usize].op, |v| match v {
                    V::Inst(j) => bounded.get(&j).copied().unwrap_or(v),
                    _ => v,
                });
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for (i, product, ..) in guards {
            if seen[i as usize] {
                self.insts[i as usize].op = self.signed_product(product);
            } else {
                repl[i as usize] = Some(product);
            }
        }
        repl.resize(self.insts.len(), None);
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
