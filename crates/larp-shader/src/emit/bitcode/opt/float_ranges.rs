//! What the values' own ranges prove of float arithmetic.
//!
//! Each number gets the interval it lies in and the least magnitude it can have, from its
//! operands, in one walk in the order the program runs. Two uses:
//!
//! - an infinity is not bounded ([`super::finite`]) where the bound cannot change the value: `2^x`
//!   of an `x` never above zero, the length of a normal unpacked from bytes (`n * 2 / 255 - 1` is
//!   zero for no whole `n`), a root of `max(0, x)`;
//! - a median of three (`min(min(max(x, l), max(x, h)), max(l, h))`) whose limits are in order for
//!   every value they can take is `min(max(x, l), h)`, with any others the maximum of two is one of
//!   their minimum (which the colours of one clamp then share), and a mask of bits a number made of
//!   a float cannot have goes.
//!
//! The ends are rounded as the card rounds: float sums and products keep the order of their
//! operands, so the ends of the result are the results of the ends, for a fused `a * b + c` and for
//! one rounded twice. A NaN is in no interval; the folds ask for its absence where it matters.

use super::*;

/// `lo..=hi`, and no value in it closer to zero than `mag`. A 32-bit integer is in it as itself,
/// signed or not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Range {
    lo: f64,
    hi: f64,
    mag: f64,
}

/// The least normal number: anything smaller may be taken as zero.
const NORMAL: f64 = f32::MIN_POSITIVE as f64;
/// How far a function the card approximates may be off, relative to its result.
const SLACK: f64 = 1.0 / 1_048_576.0;
/// Well inside the bound of [`super::finite`], `2^60`.
const LARGE: f64 = 1e15;

const REAL: Range = Range { lo: f64::NEG_INFINITY, hi: f64::INFINITY, mag: 0.0 };
const WORD: Range = Range { lo: -2_147_483_648.0, hi: 4_294_967_295.0, mag: 0.0 };

/// Zero times an infinity is zero here: the infinity is an end no value reaches.
fn times(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 { 0.0 } else { a * b }
}

fn round(x: f64) -> f64 {
    f64::from(x as f32)
}

impl Range {
    fn new(lo: f64, hi: f64) -> Self {
        Self { lo, hi, mag: 0.0 }.tight()
    }

    fn at(k: f64) -> Self {
        Self::new(k, k)
    }

    /// The magnitude and the ends told from each other.
    fn tight(mut self) -> Self {
        if self.lo.is_nan() || self.hi.is_nan() {
            return REAL;
        }
        self.mag = self.mag.max(self.lo).max(-self.hi).max(0.0);
        if self.lo >= 0.0 {
            self.lo = self.lo.max(self.mag);
        }
        if self.hi <= 0.0 {
            self.hi = self.hi.min(-self.mag);
        }
        self
    }

    /// A float operation's result: rounded, and a denormal may be a zero.
    fn rounded(self) -> Self {
        let lo = round(self.lo);
        let hi = round(self.hi);
        let mag = round(self.mag);
        Self {
            lo: if lo > 0.0 && lo < NORMAL { 0.0 } else { lo },
            hi: if hi < 0.0 && hi > -NORMAL { 0.0 } else { hi },
            mag: if mag < NORMAL { 0.0 } else { mag },
        }
        .tight()
    }

    /// The result of an approximated function.
    fn loose(self) -> Self {
        let out = |x: f64, up: f64| if x.is_finite() { x + up * x.abs() * SLACK } else { x };
        Self { lo: out(self.lo, -1.0), hi: out(self.hi, 1.0), mag: self.mag * (1.0 - SLACK) }.rounded()
    }

    fn union(self, o: Self) -> Self {
        Self { lo: self.lo.min(o.lo), hi: self.hi.max(o.hi), mag: self.mag.min(o.mag) }
    }

    fn negated(self) -> Self {
        Self { lo: -self.hi, hi: -self.lo, mag: self.mag }
    }

    fn abs(self) -> Self {
        Self::new(self.mag, self.lo.abs().max(self.hi.abs()))
    }

    fn plus(self, o: Self) -> Self {
        Self::new(self.lo + o.lo, self.hi + o.hi)
    }

    fn by(self, o: Self) -> Self {
        let ends = [times(self.lo, o.lo), times(self.lo, o.hi), times(self.hi, o.lo), times(self.hi, o.hi)];
        let lo = ends.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = ends.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self { lo, hi, mag: times(self.mag, o.mag) }.tight()
    }

    /// The square: the same operand twice.
    fn squared(self) -> Self {
        let a = self.abs();
        Self::new(times(a.lo, a.lo), times(a.hi, a.hi))
    }

    /// The function `f`, which never falls.
    fn map(self, f: impl Fn(f64) -> f64) -> Self {
        Self::new(f(self.lo), f(self.hi))
    }

    /// Whether every value is a word below `2^31`, and not negative.
    fn is_count(self) -> bool {
        self.lo >= 0.0 && self.hi <= 2_147_483_647.0
    }

    fn is_signed(self) -> bool {
        self.lo >= -2_147_483_648.0 && self.hi <= 2_147_483_647.0
    }
}

impl Module {
    fn range_at(&self, v: V, st: &[Range]) -> Range {
        if let V::Inst(i) = v {
            return st[i as usize];
        }
        if let Some(k) = self.float_k(v) {
            return if k.is_nan() { REAL } else { Range::at(f64::from(k)) };
        }
        match self.int_k(v) {
            Some((32, k)) => Range::at(f64::from(k as u32)),
            Some((1, k)) => Range::at((k & 1) as f64),
            _ => REAL,
        }
    }

    /// The least magnitude of `n * k + c`, `n` a whole number in `whole`, fused or not.
    fn nearest_to_zero(whole: Range, k: f32, c: f32) -> f64 {
        if whole.lo < 0.0 || whole.hi > 16_777_216.0 || !k.is_normal() || !c.is_finite() {
            return 0.0;
        }
        let root = (-f64::from(c) / f64::from(k)).clamp(whole.lo, whole.hi).floor();
        let least = (-1..=2)
            .map(|d| (root + f64::from(d)).clamp(whole.lo, whole.hi) as f32)
            .flat_map(|n| [n.mul_add(k, c), n * k + c])
            .fold(f32::INFINITY, |m, x| m.min(x.abs()));
        f64::from(least)
    }

    /// The number `c` is the sign of, 1 or -1: their sum is at least 1 in magnitude.
    fn sign_of(&self, c: V) -> Option<V> {
        let V::Inst(s) = c else { return None };
        let Op::Select(V::Inst(t), one, minus) = self.insts[s as usize].op else { return None };
        let Op::Cmp(p, x, y) = self.insts[t as usize].op else { return None };
        let zero = |v: V| self.float_k(v) == Some(0.0);
        let of = match p {
            pred::OLE | pred::OLT if zero(x) => y,
            pred::OGE | pred::OGT if zero(y) => x,
            _ => return None,
        };
        (self.float_k(one) == Some(1.0) && self.float_k(minus) == Some(-1.0)).then_some(of)
    }

    /// Whether `c` is the sign of the product of `a` and `b`.
    fn is_sign_of_product(&self, c: V, a: V, b: V) -> bool {
        let zero = |v: V| self.float_k(v) == Some(0.0);
        let Some(V::Inst(mut m)) = self.sign_of(c) else { return false };
        // A legacy product, its guard still round it: +0 where a factor is zero, as the sum has it.
        if let Op::Select(guard, t, f @ V::Inst(plain)) = self.insts[m as usize].op
            && self.match_legacy_mul_select(guard, t, f).is_some()
        {
            m = plain;
        }
        match &self.insts[m as usize].op {
            Op::Bin(Bin::Mul, d, e) => (*d, *e) == (a, b) || (*d, *e) == (b, a),
            Op::Call(_, args) if self.dx_float(&self.insts[m as usize].op) == Some(46) => {
                zero(args[3]) && ((args[1], args[2]) == (a, b) || (args[1], args[2]) == (b, a))
            }
            _ => false,
        }
    }

    /// The opcode of a call that computes on floats.
    fn dx_float(&self, op: &Op) -> Option<u64> {
        let Op::Call(f, args) = op else { return None };
        let name = self.funcs[*f as usize].name.as_str();
        let float = matches!(name, "dx.op.unary.f32" | "dx.op.binary.f32" | "dx.op.tertiary.f32");
        float.then(|| self.int_k(args[0]).map(|(_, k)| k)).flatten()
    }

    fn float_range(&self, i: u32, st: &[Range]) -> Range {
        let get = |v: V| self.range_at(v, st);
        let op = &self.insts[i as usize].op;
        match op {
            Op::Phi(inc) => inc.iter().map(|x| get(x.0)).reduce(Range::union).unwrap_or(REAL),
            Op::Select(_, a, b) => get(*a).union(get(*b)),
            Op::Bin(Bin::Add, a, b) => {
                let mut r = get(*a).plus(get(*b)).rounded();
                if self.sign_of(*a) == Some(*b) || self.sign_of(*b) == Some(*a) {
                    r.mag = r.mag.max(1.0);
                }
                r.tight()
            }
            Op::Bin(Bin::Sub, a, b) => get(*a).plus(get(*b).negated()).rounded(),
            Op::Bin(Bin::Mul, a, b) if a == b => get(*a).squared().rounded(),
            Op::Bin(Bin::Mul, a, b) => get(*a).by(get(*b)).rounded(),
            Op::Bin(Bin::SDiv, a, b) => {
                let (a, b) = (get(*a), get(*b));
                if b.mag == 0.0 {
                    // A quotient of numbers of one sign keeps it.
                    let positive = a.lo >= 0.0 && b.lo >= 0.0 && b.hi > 0.0;
                    return if positive { Range::new(0.0, f64::INFINITY) } else { REAL };
                }
                let most = 1.0 / b.mag;
                let least = 1.0 / b.abs().hi;
                let r = if b.lo > 0.0 {
                    Range::new(least, most)
                } else if b.hi < 0.0 {
                    Range::new(-most, -least)
                } else {
                    Range { lo: -most, hi: most, mag: least }
                };
                a.by(r).loose()
            }
            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(1) => Range::new(0.0, 1.0),
                Some(32) if get(*x).lo >= 0.0 => get(*x).rounded(),
                Some(32) => Range::new(0.0, 4_294_967_296.0),
                _ => REAL,
            },
            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(32) if get(*x).is_signed() => get(*x).rounded(),
                Some(32) => Range::new(-2_147_483_648.0, 2_147_483_648.0),
                _ => REAL,
            },
            Op::Call(_, args) => match (self.dx_float(op), &args[1..]) {
                (Some(6), [x]) => get(*x).abs(),
                (Some(7), [x]) => get(*x).map(|x| x.clamp(0.0, 1.0)),
                (Some(21), [x]) => get(*x).map(f64::exp2).loose(),
                (Some(22), [_]) => Range::new(0.0, 1.0),
                (Some(23), [x]) => {
                    let x = get(*x);
                    let r = Range::new(if x.lo > 0.0 { x.lo.log2() } else { f64::NEG_INFINITY }, x.hi.max(0.0).log2());
                    Range { lo: r.lo - SLACK, hi: r.hi + SLACK, mag: 0.0 }.loose()
                }
                (Some(24), [x]) => get(*x).map(|x| x.max(0.0).sqrt()).loose(),
                (Some(25), [x]) => {
                    let x = get(*x);
                    let most = if x.lo > 0.0 { 1.0 / x.lo.sqrt() } else { f64::INFINITY };
                    Range::new(1.0 / x.hi.max(0.0).sqrt(), most).loose()
                }
                (Some(26), [x]) => get(*x).map(f64::round_ties_even),
                (Some(27), [x]) => get(*x).map(f64::floor),
                (Some(28), [x]) => get(*x).map(f64::ceil),
                (Some(29), [x]) => get(*x).map(f64::trunc),
                (Some(35), [a, b]) => {
                    let (a, b) = (get(*a), get(*b));
                    Range { lo: a.lo.max(b.lo), hi: a.hi.max(b.hi), mag: a.mag.min(b.mag) }.tight()
                }
                (Some(36), [a, b]) => {
                    let (a, b) = (get(*a), get(*b));
                    Range { lo: a.lo.min(b.lo), hi: a.hi.min(b.hi), mag: a.mag.min(b.mag) }.tight()
                }
                (Some(46), [a, b, c]) => {
                    let p = if a == b { get(*a).squared() } else { get(*a).by(get(*b)) };
                    let k = get(*c);
                    // Fused, and rounded twice.
                    let mut r = p.plus(k).rounded().union(p.rounded().plus(k).rounded());
                    let whole = |v: V| match v {
                        V::Inst(j) => match self.insts[j as usize].op {
                            Op::Cast(Cast::UiToFp, n) if self.int_bits(self.type_of(n)) == Some(32) => Some(get(n)),
                            _ => None,
                        },
                        _ => None,
                    };
                    for (n, by) in [(*a, *b), (*b, *a)] {
                        if let (Some(n), Some(by), Some(c)) = (whole(n), self.float_k(by), self.float_k(*c)) {
                            r.mag = r.mag.max(Self::nearest_to_zero(n, by, c));
                        }
                    }
                    if self.is_sign_of_product(*c, *a, *b) {
                        r.mag = r.mag.max(1.0);
                    }
                    r.tight()
                }
                _ => REAL,
            },
            _ => REAL,
        }
    }

    fn word_range(&self, i: u32, st: &[Range]) -> Range {
        let get = |v: V| self.range_at(v, st);
        let k = |v: V| self.int_k(v).map(|(_, k)| k as u32);
        let held = |r: Range| if r.is_signed() { r } else { WORD };
        let op = &self.insts[i as usize].op;
        match op {
            Op::Phi(inc) => inc.iter().map(|x| get(x.0)).reduce(Range::union).unwrap_or(WORD),
            Op::Select(_, a, b) => get(*a).union(get(*b)),
            Op::Bin(Bin::Add, a, b) => held(get(*a).plus(get(*b))),
            Op::Bin(Bin::Sub, a, b) => held(get(*a).plus(get(*b).negated())),
            Op::Bin(Bin::And, a, b) => {
                let most = |v: V| if get(v).lo >= 0.0 { get(v).hi } else { WORD.hi };
                Range::new(0.0, most(*a).min(most(*b)))
            }
            Op::Bin(Bin::LShr, a, s) if get(*s).lo >= 0.0 && get(*s).hi <= 31.0 => {
                let (a, s) = (get(*a), get(*s));
                let a = if a.lo >= 0.0 { a } else { Range::new(0.0, WORD.hi) };
                Range::new((a.lo / s.hi.exp2()).floor(), (a.hi / s.lo.exp2()).floor())
            }
            Op::Cast(Cast::ZExt, x) if self.int_bits(self.type_of(*x)) == Some(1) => Range::new(0.0, 1.0),
            // A NaN is 0.
            Op::Cast(Cast::FpToUi, x) if self.is_float(*x) => {
                Range::new(0.0, get(*x).hi.clamp(0.0, WORD.hi).floor())
            }
            Op::Cast(Cast::FpToSi, x) if self.is_float(*x) => {
                let x = get(*x).map(|x| x.clamp(-2_147_483_648.0, 2_147_483_647.0).trunc());
                Range::new(x.lo.min(0.0), x.hi.max(0.0))
            }
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), k(args[0]), &args[1..]) {
                // Ubfe: width, offset, value.
                ("dx.op.tertiary.i32", Some(52), [w, _, _]) => match k(*w) {
                    Some(w @ 1..=31) => Range::new(0.0, f64::from((1u32 << w) - 1)),
                    _ => WORD,
                },
                ("dx.op.binary.i32", Some(code @ 37..=40), [a, b]) => {
                    let (a, b) = (get(*a), get(*b));
                    let fits = if code <= 38 { a.is_signed() && b.is_signed() } else { a.is_count() && b.is_count() };
                    match code {
                        // UMin with one side known.
                        40 if !fits && b.lo >= 0.0 => Range::new(0.0, b.hi),
                        40 if !fits && a.lo >= 0.0 => Range::new(0.0, a.hi),
                        _ if !fits => WORD,
                        37 | 39 => Range::new(a.lo.max(b.lo), a.hi.max(b.hi)),
                        _ => Range::new(a.lo.min(b.lo), a.hi.min(b.hi)),
                    }
                }
                _ => WORD,
            },
            _ => WORD,
        }
    }

    fn is_float(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Float)
    }

    /// The range of each instruction. What a loop brings back to its head may be anything.
    pub(super) fn float_ranges(&self) -> Vec<Range> {
        let mut st = vec![REAL; self.insts.len()];
        if self.blocks.is_empty() {
            return st;
        }
        for &b in &self.dominator_tree().order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let ty = self.insts[i as usize].ty;
                st[i as usize] = if matches!(self.types[ty.0 as usize], TypeDef::Float) {
                    self.float_range(i, &st)
                } else if self.int_bits(ty) == Some(32) {
                    self.word_range(i, &st)
                } else {
                    REAL
                };
            }
        }
        st
    }

    /// Whether `i`, a quotient, root, logarithm or power, lies within the bound of
    /// [`super::finite`] by its operands' ranges, so that the bound is the value itself.
    pub(super) fn within_bound(&self, i: u32, st: &[Range]) -> bool {
        let get = |v: V| self.range_at(v, st);
        let op = &self.insts[i as usize].op;
        match op {
            Op::Bin(Bin::SDiv, a, b) => {
                let b = get(*b).mag;
                b > 0.0 && get(*a).abs().hi / b <= LARGE
            }
            Op::Call(_, args) => match self.dx_float(op) {
                Some(21) => get(args[1]).hi <= 49.0,
                Some(23 | 25) => get(args[1]).lo >= 1.0 / LARGE,
                Some(24) => get(args[1]).lo >= 0.0,
                _ => false,
            },
            _ => false,
        }
    }

    /// Medians whose limits' ranges are in order, and masks of bits a value cannot have.
    pub(super) fn fold_float_ranges(&mut self) -> bool {
        let st = self.float_ranges();
        let bounds = self.exp_bounds();
        let pair = |v: V, code: u64| match v {
            V::Inst(i) => match &self.insts[i as usize].op {
                op @ Op::Call(_, args) if self.dx_float(op) == Some(code) => Some((args[1], args[2])),
                _ => None,
            },
            _ => None,
        };
        // Whether `l <= h` always, neither of them a NaN.
        let ordered = |l: V, h: V| {
            self.bounded_finite(l, &bounds)
                && self.bounded_finite(h, &bounds)
                && self.range_at(l, &st).hi <= self.range_at(h, &st).lo
        };
        let uses = self.use_counts();
        let once = |v: V| matches!(v, V::Inst(i) if uses[i as usize] == 1);
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        // `min(max(x, l), max(x, h))` as `max(x, min(l, h))`, of a NaN `x` too: the block, the
        // place in it, and `x`, `l`, `h`.
        let mut medians: Vec<(usize, usize, [V; 3])> = Vec::new();
        for (home, b) in self.blocks.iter().enumerate() {
            for (at, &i) in b.body.iter().enumerate() {
                let v = V::Inst(i);
                let r = &mut repl[i as usize];
                if let Some((l, h)) = pair(v, 35) {
                    *r = [(l, h), (h, l)].into_iter().find(|&(l, h)| ordered(l, h)).map(|p| p.1);
                } else if let Some((p, q)) = pair(v, 36)
                    && let (Some((a, b)), Some((c, d))) = (pair(p, 35), pair(q, 35))
                {
                    // `min(max(x, l), max(x, h))` is `max(x, l)`, of a NaN too.
                    let ends = [(a, b, c, d), (b, a, c, d), (a, b, d, c), (b, a, d, c)];
                    let ends = ends.into_iter().filter(|e| e.0 == e.2);
                    *r = ends.clone().find_map(|(_, l, _, h)| {
                        if ordered(l, h) {
                            Some(p)
                        } else {
                            ordered(h, l).then_some(q)
                        }
                    });
                    if r.is_none() && once(p) && once(q) {
                        let number = |v: V| self.a_number(v, &bounds, 8);
                        let end = ends.clone().find(|e| number(e.1) && number(e.3));
                        medians.extend(end.map(|(x, l, _, h)| (home, at, [x, l, h])));
                    }
                } else if let Op::Bin(Bin::And, a, b) = self.insts[i as usize].op
                    && self.int_bits(self.insts[i as usize].ty) == Some(32)
                {
                    *r = [(a, b), (b, a)].into_iter().find_map(|(x, k)| {
                        let k = self.int_k(k)?.1;
                        let x_at = self.range_at(x, &st);
                        ((k & (k + 1)) == 0 && x_at.lo >= 0.0 && x_at.hi <= k as f64).then_some(x)
                    });
                }
            }
        }
        if medians.is_empty() && repl.iter().all(Option::is_none) {
            return false;
        }
        for (b, at, [x, l, h]) in medians.into_iter().rev() {
            let i = self.blocks[b].body[at] as usize;
            let Op::Call(f, args) = &self.insts[i].op else { unreachable!() };
            let (f, min, V::Inst(p)) = (*f, args[0], args[1]) else { unreachable!() };
            let Op::Call(_, args) = &self.insts[p as usize].op else { unreachable!() };
            let max = args[0];
            let limit = self.insts.len() as u32;
            self.insts.push(Inst { ty: self.insts[i].ty, op: Op::Call(f, vec![min, l, h]) });
            self.insts[i].op = Op::Call(f, vec![max, x, V::Inst(limit)]);
            self.blocks[b].body.insert(at, limit);
            repl.push(None);
        }
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
