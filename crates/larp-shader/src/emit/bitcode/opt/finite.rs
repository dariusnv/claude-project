//! Zero guards of legacy multiplies taken off by keeping infinities out of the arithmetic.
//!
//! The console's legacy multiply gives `+0` where a factor is zero, whatever the other is. The
//! plain product gives a NaN there if the other is an infinity or a NaN, so each guarded product
//! costs two compares, an `or` and a select. But a program makes those values in few places: a
//! reciprocal, a reciprocal square root or a logarithm of zero, a root of a negative number, an
//! exponential that overflows. Bounded there ([`BOUND`]), `0 * x` is zero by itself, and the
//! guards behind them go.
//!
//! Only what a guard needs is bounded. [`Module::specials`] says which of an infinity of either sign
//! and a NaN each value can be; from the factors whose other factor may be zero, `Module::needs` goes
//! back to which of them a value must not be. A quotient takes an infinite denominator (it is zero),
//! an exponential an argument of minus infinity, a maximum, a minimum or a saturate what the other
//! side hides: there the console's own value goes on, unbounded.
//!
//! What the bound changes: a product of an infinity and a number is a very large number instead,
//! which compares, clamps and saturates the same way. Compares and tests of the value itself read
//! it as it was. What a program loads is taken as finite. The sign of a zero stays the console's
//! where something can tell it (`FMad(x, y, +0.0)`). A sum or product that can overflow all the
//! same, as one of three reciprocals, makes infinities too.

use super::*;

/// `2^50`: the product of two, times a number a program loads, is still finite.
const BOUND: f32 = (1u64 << flm_bounds::SOURCE) as f32;

/// Plus infinity, minus infinity and a NaN, as bits of a set.
const POS: u8 = 1;
const NEG: u8 = 2;
const NAN: u8 = 4;
const INF: u8 = POS | NEG;
const ALL: u8 = INF | NAN;

/// The set for the value with its sign changed.
fn flipped(s: u8) -> u8 {
    s & NAN | (s & POS) << 1 | (s & NEG) >> 1
}

/// `s`, or `ALL` of it if it has any.
fn any(s: u8) -> u8 {
    if s != 0 { ALL } else { 0 }
}

/// The set for a sum's: opposite infinities make a NaN.
fn summed(a: u8, b: u8) -> u8 {
    a | b | if clash(a, b) { NAN } else { 0 }
}

fn clash(a: u8, b: u8) -> bool {
    a & flipped(b) & INF != 0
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

    fn never_zero(&self, v: V) -> bool {
        self.float_k(v).is_some_and(f32::is_normal) || self.off_zero(v, 6)
    }

    fn nonneg(&self, v: V) -> bool {
        self.float_nonneg_info(v, 8).nonneg_zero
    }

    /// Whether what is divided by `d` where it is zero has the numerator's sign.
    fn no_minus_zero(&self, d: V) -> bool {
        self.nonneg(d) || self.never_minus_zero(d)
    }

    /// A change of sign (`-x`), or of the sign bit alone: the value, and what it does to a set.
    fn sign_change(&self, op: &Op) -> Option<(V, fn(u8) -> u8)> {
        let (a, b) = match op {
            Op::Bin(Bin::Sub, z, x) if self.float_k(*z) == Some(0.0) => return Some((*x, flipped)),
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => (*a, *b),
            _ => return None,
        };
        let bit = |v: V| match self.int_k(v) {
            Some((32, k)) => Some(k as u32),
            _ => None,
        };
        let (x, k) = match (bit(a), bit(b)) {
            (_, Some(k)) => (a, k),
            (Some(k), _) => (b, k),
            _ => return None,
        };
        match (op, k) {
            (Op::Bin(Bin::Xor, ..), 0x8000_0000) => Some((x, flipped)),
            (Op::Bin(Bin::And, ..), 0x7fff_ffff) => Some((x, |s| s & NAN | if s & INF != 0 { POS } else { 0 })),
            (Op::Bin(Bin::Or, ..), 0x8000_0000) => Some((x, |s| s & NAN | if s & INF != 0 { NEG } else { 0 })),
            _ => None,
        }
    }

    /// What the product of `a` and `b` can be.
    fn product_specials(&self, a: V, b: V, of: &dyn Fn(V) -> u8) -> u8 {
        let (sa, sb) = (of(a), of(b));
        let mut s = (sa | sb) & NAN;
        if (sa | sb) & INF != 0 {
            s |= if a == b || self.nonneg(a) && self.nonneg(b) { POS } else { INF };
            if a != b && (sa & INF != 0 && !self.never_zero(b) || sb & INF != 0 && !self.never_zero(a)) {
                s |= NAN;
            }
        }
        s
    }

    /// Which infinities and NaNs `op` can give in ordinary use, of operands that can be `of`.
    fn specials_of(&self, i: u32, bounds: &[Option<flm_bounds::ExpBound>], of: &dyn Fn(V) -> u8) -> u8 {
        if self.bounded_finite(V::Inst(i), bounds) {
            return 0;
        }
        let op = &self.insts[i as usize].op;
        if let Some((x, change)) = self.sign_change(op) {
            return change(of(x));
        }
        let float = matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float);
        match op {
            Op::Bin(Bin::Add, a, b) if float => return summed(of(*a), of(*b)),
            Op::Bin(Bin::Sub, a, b) if float => return summed(of(*a), flipped(of(*b))),
            Op::Bin(Bin::Mul, a, b) if float => return self.product_specials(*a, *b, of),
            Op::Bin(Bin::SDiv, n, d) if float => {
                let mut s = any(of(*n)) | of(*d) & NAN;
                if self.float_k(*d).is_none() && !self.off_zero(*d, 6) {
                    s |= if self.nonneg(*n) && self.no_minus_zero(*d) { POS } else { INF };
                    s |= if self.never_zero(*n) { 0 } else { NAN };
                }
                return s;
            }
            Op::Phi(_) | Op::Select(..) | Op::Cast(..) => {
                let mut s = 0;
                self.hands_on(op, |v| s |= of(v));
                return s;
            }
            _ => {}
        }
        let Op::Call(f, args) = op else { return 0 };
        let code = self.int_k(args[0]).map_or(u64::MAX, |(_, k)| k as u64);
        match (self.funcs[*f as usize].name.as_str(), code) {
            ("dx.op.unary.f32", code) => {
                let (x, s) = (args[1], of(args[1]));
                match code {
                    6 => s & NAN | if s & INF != 0 { POS } else { 0 },
                    7 => 0,
                    21 => {
                        let fits = matches!(x, V::Inst(j) if bounds[j as usize].is_some_and(|b| b.finite_exp()));
                        s & NAN | if fits { 0 } else { POS }
                    }
                    23 | 25 if self.off_zero(x, 6) => s & if code == 23 { ALL } else { NAN },
                    23 => s & (POS | NAN) | NEG | if self.nonneg(x) { 0 } else { NAN },
                    24 => s & (POS | NAN) | if self.nonneg(x) { 0 } else { NAN },
                    25 => s & NAN | POS | if self.nonneg(x) { 0 } else { NEG | NAN },
                    26..=29 => s,
                    _ => any(s),
                }
            }
            ("dx.op.binary.f32", 35 | 36) => {
                let (mut a, mut b) = (of(args[1]), of(args[2]));
                if code == 36 {
                    (a, b) = (flipped(a), flipped(b));
                }
                // The maximum: a NaN gives the other side.
                let low = a & (NEG | NAN) != 0 && b & (NEG | NAN) != 0 && (a | b) & NEG != 0;
                let s = (a | b) & POS | a & b & NAN | if low { NEG } else { 0 };
                if code == 36 { flipped(s) } else { s }
            }
            ("dx.op.tertiary.f32", 46) => summed(self.product_specials(args[1], args[2], of), of(args[3])),
            (_, 117 | 118 | 122 | 123) => of(args[1]),
            _ => {
                let mut s = 0;
                self.hands_on(op, |v| s |= any(of(v)));
                s
            }
        }
    }

    /// [`Self::specials_of`] of every instruction.
    fn specials(&self, bounds: &[Option<flm_bounds::ExpBound>], over: &[bool], readers: &[Vec<u32>]) -> Vec<u8> {
        let mut set = vec![0u8; self.insts.len()];
        let mut work: Vec<u32> = self.blocks.iter().rev().flat_map(|b| b.phis.iter().chain(&b.body).rev().copied()).collect();
        while let Some(i) = work.pop() {
            let own = match over[i as usize] && !self.bounded_finite(V::Inst(i), bounds) {
                true if self.nonneg(V::Inst(i)) => POS,
                true => INF,
                false => 0,
            };
            let new = set[i as usize] | own | self.specials_of(i, bounds, &|v| self.special_operand(v, &set));
            if new != set[i as usize] {
                set[i as usize] = new;
                work.extend(&readers[i as usize]);
            }
        }
        set
    }

    fn special_operand(&self, v: V, set: &[u8]) -> u8 {
        match v {
            V::Inst(i) => set[i as usize],
            _ => match self.float_k(v) {
                Some(k) if k == f32::INFINITY => POS,
                Some(k) if k == f32::NEG_INFINITY => NEG,
                _ => 0,
            },
        }
    }

    /// What the factors `a` and `b` must not be for their product not to be any of `need`.
    fn product_needs(&self, a: V, b: V, need: u8, of: &dyn Fn(V) -> u8, f: &mut dyn FnMut(V, u8)) {
        for (x, y) in [(a, b), (b, a)] {
            let mut n = need & NAN;
            if need & INF != 0 && !(a == b && need & POS == 0) {
                n |= if a != b && self.nonneg(y) { need & INF } else { INF };
            }
            if a != b && need & NAN != 0 && !self.never_zero(y) {
                n |= INF;
            }
            f(x, n & of(x));
        }
    }

    /// What the terms `a` and `b` must not be for their sum not to be any of `need`.
    fn sum_needs(a: u8, b: u8, need: u8) -> (u8, u8) {
        let need = need | if need & NAN != 0 && clash(a, b) { INF } else { 0 };
        (need & a, need & b)
    }

    /// What the operands of `i` must not be for it not to be any of `need`, once `i` itself is
    /// bounded ([`Self::limits_of`]).
    fn operand_needs(&self, i: u32, need: u8, of: &dyn Fn(V) -> u8, f: &mut dyn FnMut(V, u8)) {
        let op = &self.insts[i as usize].op;
        if let Some((x, change)) = self.sign_change(op) {
            let n = [POS, NEG, NAN].into_iter().filter(|&s| change(s) & need != 0).fold(0, |n, s| n | s);
            return f(x, n & of(x));
        }
        let float = matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float);
        match op {
            Op::Bin(Bin::Add, a, b) if float => {
                let (na, nb) = Self::sum_needs(of(*a), of(*b), need);
                f(*a, na);
                return f(*b, nb);
            }
            Op::Bin(Bin::Sub, a, b) if float => {
                let (na, nb) = Self::sum_needs(of(*a), flipped(of(*b)), need);
                f(*a, na);
                return f(*b, flipped(nb));
            }
            Op::Bin(Bin::Mul, a, b) if float => return self.product_needs(*a, *b, need, of, f),
            Op::Bin(Bin::SDiv, n, d) if float => {
                f(*n, of(*n));
                return f(*d, need & NAN & of(*d));
            }
            Op::Phi(_) | Op::Select(..) | Op::Cast(..) => return self.hands_on(op, |v| f(v, need & of(v))),
            _ => {}
        }
        let Op::Call(g, args) = op else { return };
        let code = self.int_k(args[0]).map_or(u64::MAX, |(_, k)| k as u64);
        match (self.funcs[*g as usize].name.as_str(), code) {
            ("dx.op.unary.f32", code) => {
                let n = match code {
                    6 => need & NAN | if need & POS != 0 { INF } else { 0 },
                    7 => 0,
                    21 | 25 => need & NAN,
                    23 | 24 => need & (POS | NAN),
                    26..=29 => need,
                    _ => ALL,
                };
                f(args[1], n & of(args[1]));
            }
            ("dx.op.binary.f32", 35 | 36) => {
                let turn = |s: u8| if code == 36 { flipped(s) } else { s };
                let (a, b, need) = (turn(of(args[1])), turn(of(args[2])), turn(need));
                let mut n = need & POS;
                if need & NEG != 0 && a & (NEG | NAN) != 0 && b & (NEG | NAN) != 0 {
                    n |= NEG;
                }
                if need & NAN != 0 && a & b & NAN != 0 {
                    n |= NAN;
                }
                f(args[1], turn(n & a));
                f(args[2], turn(n & b));
            }
            ("dx.op.tertiary.f32", 46) => {
                let (np, nc) = Self::sum_needs(self.product_specials(args[1], args[2], of), of(args[3]), need);
                f(args[3], nc);
                self.product_needs(args[1], args[2], np, of, f);
            }
            (_, 117 | 118 | 122 | 123) => f(args[1], need & of(args[1])),
            _ => self.hands_on(op, |v| f(v, of(v))),
        }
    }

    /// The limits below and above that keep `i` from being any of `need` of ordinary operands.
    fn limits_of(&self, i: u32, need: u8) -> (Option<f32>, bool) {
        let op = &self.insts[i as usize].op;
        if let Op::Bin(Bin::SDiv, n, d) = op {
            let makes = matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                && self.float_k(*d).is_none()
                && !self.off_zero(*d, 6);
            let low = need & NEG != 0 && !(self.nonneg(*n) && self.no_minus_zero(*d));
            let nan = need & NAN != 0 && !self.never_zero(*n);
            return ((makes && low).then_some(-BOUND), makes && (need & POS != 0 || nan && !low));
        }
        let Some((code, x)) = self.unary_code(op) else { return (None, false) };
        let nan = need & NAN != 0 && !self.nonneg(x);
        match code {
            21 => (None, need & POS != 0),
            23 | 25 if self.off_zero(x, 6) => (None, false),
            23 => ((need & NEG != 0 || nan).then_some(-BOUND), false),
            24 => (nan.then_some(0.0), false),
            25 => ((nan || need & NEG != 0).then_some(0.0), need & POS != 0),
            _ => (None, false),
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
        let over = self.overflows();
        let ranges = self.float_ranges();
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
            V::Inst(i) => !dirty[i as usize] || self.bounded_finite(v, &bounds),
            _ => !bad(v),
        };
        guards.retain(|&(_, _, x, y)| clean(x) && clean(y));
        if guards.is_empty() {
            return false;
        }

        // What their factors must not be, and back from there to what makes it.
        let set = self.specials(&bounds, &over, &readers);
        let of = |v: V| self.special_operand(v, &set);
        let mut needs = vec![0u8; n];
        let mut work = Vec::new();
        let need = |v: V, s: u8, needs: &mut Vec<u8>, work: &mut Vec<u32>| {
            if let V::Inst(i) = v
                && s & !needs[i as usize] != 0
            {
                needs[i as usize] |= s;
                work.push(i);
            }
        };
        for &(_, _, x, y) in guards.iter().filter(|g| g.2 != g.3) {
            for (x, y) in [(x, y), (y, x)] {
                if !self.never_zero(y) {
                    need(x, of(x), &mut needs, &mut work);
                }
            }
        }
        while let Some(i) = work.pop() {
            self.operand_needs(i, needs[i as usize], &of, &mut |v, s| need(v, s, &mut needs, &mut work));
        }

        let f32t = self.float();
        let mut bounded: FxHashMap<u32, V> = FxHashMap::default();
        for b in 0..self.blocks.len() {
            for i in std::mem::take(&mut self.blocks[b].body) {
                self.blocks[b].body.push(i);
                let (low, high) = match needs[i as usize] {
                    0 => (None, false),
                    _ if self.within_bound(i, &ranges) => (None, false),
                    need if over[i as usize] => ((need & NEG != 0).then_some(-BOUND), need & POS != 0),
                    need => self.limits_of(i, need),
                };
                if low.is_none() && !high {
                    continue;
                }
                let mut v = V::Inst(i);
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
            let V::Inst(p) = product else { unreachable!() };
            if seen[i as usize] && matches!(self.insts[p as usize].op, Op::Bin(..)) {
                self.insts[p as usize].op = self.signed_product(product);
            }
            repl[i as usize] = Some(bounded.get(&p).copied().unwrap_or(product));
        }
        repl.resize(self.insts.len(), None);
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
