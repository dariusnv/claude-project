use super::*;

const ZERO: i16 = -256;
const LEAST: i16 = -150;
const UNBOUNDED: i16 = 128;
const WIDEN_AFTER: u8 = 3;
/// The exponents [`Module::usual_bounds`] takes for granted.
const LOADED: i16 = 4;
pub(super) const SOURCE: i16 = 50;
const LOOPED: i16 = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ExpBound {
    pos: i16,
    neg: i16,
    nan: bool,
}

impl ExpBound {
    const TOP: Self = Self {
        pos: UNBOUNDED,
        neg: UNBOUNDED,
        nan: true,
    };

    fn of(k: f32) -> Self {
        if k.is_nan() {
            return Self {
                pos: ZERO,
                neg: ZERO,
                nan: true,
            };
        }
        let e = ceil_exp(k.abs());
        if k.is_sign_negative() {
            Self {
                pos: ZERO,
                neg: e,
                nan: false,
            }
        } else {
            Self {
                pos: e,
                neg: ZERO,
                nan: false,
            }
        }
    }

    /// Whether two to the power of it is finite.
    pub(super) fn finite_exp(self) -> bool {
        self.pos <= 6
    }

    pub(super) fn finite(self) -> bool {
        !self.nan && self.pos < UNBOUNDED && self.neg < UNBOUNDED
    }

    fn infinite(self) -> bool {
        self.pos == UNBOUNDED || self.neg == UNBOUNDED
    }

    fn magnitude(self) -> i16 {
        self.pos.max(self.neg)
    }

    fn join(self, o: Self) -> Self {
        Self {
            pos: self.pos.max(o.pos),
            neg: self.neg.max(o.neg),
            nan: self.nan || o.nan,
        }
    }

    fn negated(self) -> Self {
        Self {
            pos: self.neg,
            neg: self.pos,
            nan: self.nan,
        }
    }

    fn abs(self) -> Self {
        Self {
            pos: self.magnitude(),
            neg: ZERO,
            nan: self.nan,
        }
    }

    fn sides(self, f: impl Fn(i16) -> i16) -> Self {
        Self {
            pos: f(self.pos),
            neg: f(self.neg),
            nan: self.nan,
        }
    }

    fn add(self, o: Self) -> Self {
        let nan = self.nan
            || o.nan
            || (self.pos == UNBOUNDED && o.neg == UNBOUNDED)
            || (self.neg == UNBOUNDED && o.pos == UNBOUNDED);
        Self {
            pos: side_add(self.pos, o.pos),
            neg: side_add(self.neg, o.neg),
            nan,
        }
    }

    fn mul(self, o: Self) -> Self {
        Self {
            pos: side_mul(self.pos, o.pos).max(side_mul(self.neg, o.neg)),
            neg: side_mul(self.pos, o.neg).max(side_mul(self.neg, o.pos)),
            nan: self.nan || o.nan || self.infinite() || o.infinite(),
        }
    }

    fn min(self, o: Self) -> Self {
        let pos = match (self.nan, o.nan) {
            (false, false) => self.pos.min(o.pos),
            (true, false) => o.pos,
            (false, true) => self.pos,
            (true, true) => self.pos.max(o.pos),
        };
        Self {
            pos,
            neg: self.neg.max(o.neg),
            nan: self.nan && o.nan,
        }
    }

    fn max(self, o: Self) -> Self {
        self.negated().min(o.negated()).negated()
    }

    fn saturated(self) -> Self {
        let pos = if self.pos == ZERO {
            ZERO
        } else {
            self.pos.min(0)
        };
        Self {
            pos,
            neg: ZERO,
            nan: false,
        }
    }

    fn widened(self, old: Self) -> Self {
        Self {
            pos: if self.pos > old.pos {
                UNBOUNDED
            } else {
                self.pos
            },
            neg: if self.neg > old.neg {
                UNBOUNDED
            } else {
                self.neg
            },
            nan: self.nan,
        }
    }
}

fn clamp_exp(e: i32) -> i16 {
    if e >= i32::from(UNBOUNDED) {
        UNBOUNDED
    } else {
        e.max(i32::from(LEAST)) as i16
    }
}

fn side_add(a: i16, b: i16) -> i16 {
    if a == ZERO {
        return b;
    }
    if b == ZERO {
        return a;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a.max(b)) + 1)
}

fn side_mul(a: i16, b: i16) -> i16 {
    if a == ZERO || b == ZERO {
        return ZERO;
    }
    if a == UNBOUNDED || b == UNBOUNDED {
        return UNBOUNDED;
    }
    clamp_exp(i32::from(a) + i32::from(b))
}

fn side_shift(a: i16, by: i32) -> i16 {
    match a {
        ZERO | UNBOUNDED => a,
        _ => clamp_exp(i32::from(a) + by),
    }
}

fn ceil_exp(m: f32) -> i16 {
    if m == 0.0 {
        return ZERO;
    }
    if !m.is_finite() {
        return UNBOUNDED;
    }
    let bits = m.to_bits();
    let field = (bits >> 23) as i32;
    if field == 0 {
        return -126;
    }
    clamp_exp(field - 127 + i32::from(bits & 0x007f_ffff != 0))
}

fn floor_exp(m: f32) -> Option<i32> {
    m.is_normal()
        .then(|| ((m.abs().to_bits() >> 23) as i32) - 127)
}

fn ceil_log2(e: i16) -> i16 {
    let e = i32::from(e.max(1));
    (32 - (e - 1).leading_zeros()) as i16
}

impl Module {
    fn const_bound(&self, v: V) -> ExpBound {
        if let Some(k) = self.float_k(v) {
            return ExpBound::of(k);
        }
        match self.int_k(v) {
            Some((32, x)) => ExpBound::of(f32::from_bits(x as u32)),
            _ => ExpBound::TOP,
        }
    }

    fn bound_of(&self, v: V, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        match v {
            V::Inst(i) => st[i as usize],
            V::Const(_) => Some(self.const_bound(v)),
            _ => Some(ExpBound::TOP),
        }
    }

    pub(super) fn bounded_finite(&self, v: V, st: &[Option<ExpBound>]) -> bool {
        match v {
            V::Inst(i) => st[i as usize].is_some_and(ExpBound::finite),
            V::Const(_) => self.const_bound(v).finite(),
            _ => false,
        }
    }

    fn bits_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        let k = |v: V| self.int_k(v).map(|(_, x)| x);
        Some(match &self.insts[i].op {
            Op::Cast(Cast::Bitcast, x) if self.is_f32(self.type_of(*x)) => get(*x)?,
            Op::Bin(Bin::And, a, b) if k(*b) == Some(0x7fff_ffff) => get(*a)?.abs(),
            Op::Bin(Bin::And, a, b) if k(*a) == Some(0x7fff_ffff) => get(*b)?.abs(),
            Op::Bin(Bin::Xor, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.negated(),
            Op::Bin(Bin::Xor, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.negated(),
            Op::Bin(Bin::Or, a, b) if k(*b) == Some(0x8000_0000) => get(*a)?.abs().negated(),
            Op::Bin(Bin::Or, a, b) if k(*a) == Some(0x8000_0000) => get(*b)?.abs().negated(),
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*b) == Some(0) => get(*a)?,
            Op::Bin(Bin::Xor | Bin::Or, a, b) if k(*a) == Some(0) => get(*b)?,
            Op::Call(_, args) => match (args.first().and_then(|&c| k(c)), &args[1..]) {
                (Some(117 | 118 | 122 | 123), [x, ..])
                    if self.int_bits(self.type_of(*x)) == Some(32) =>
                {
                    get(*x)?
                }
                _ => ExpBound::TOP,
            },
            _ => ExpBound::TOP,
        })
    }

    fn float_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let get = |v: V| self.bound_of(v, st);
        Some(match &self.insts[i].op {
            Op::Bin(Bin::Add, a, b) => get(*a)?.add(get(*b)?),
            Op::Bin(Bin::Sub, a, b) => get(*a)?.add(get(*b)?.negated()),
            Op::Bin(Bin::Mul, a, b) => get(*a)?.mul(get(*b)?),
            Op::Bin(Bin::SDiv, a, b) => match self.float_k(*b).and_then(floor_exp) {
                Some(f) => {
                    let q = get(*a)?.sides(|s| side_shift(s, -f));
                    if self.float_k(*b).is_some_and(|k| k < 0.0) {
                        q.negated()
                    } else {
                        q
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::Bitcast, x) if self.int_bits(self.type_of(*x)) == Some(32) => get(*x)?,
            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => ExpBound {
                    pos: clamp_exp(w as i32),
                    neg: ZERO,
                    nan: false,
                },
                None => ExpBound::TOP,
            },
            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(w) => {
                    let e = clamp_exp(w as i32 - 1);
                    ExpBound {
                        pos: e,
                        neg: e,
                        nan: false,
                    }
                }
                None => ExpBound::TOP,
            },
            Op::Call(_, args) => {
                let Some((_, code)) = args.first().and_then(|&c| self.int_k(c)) else {
                    return Some(ExpBound::TOP);
                };
                match (code, &args[1..]) {
                    (6, [x]) => get(*x)?.abs(),
                    (7, [x]) => get(*x)?.saturated(),
                    (12 | 13, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: 1,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    (22, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: 1,
                            neg: ZERO,
                            nan: x.nan || x.infinite(),
                        }
                    }
                    (26..=29, [x]) => get(*x)?.sides(|s| if s == ZERO { ZERO } else { s.max(0) }),
                    (21, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO => 1,
                            p if p < 0 => 2,
                            p if p <= 6 => (1 << p) + 1,
                            _ => UNBOUNDED,
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan,
                        }
                    }
                    (23, [x]) => {
                        let x = get(*x)?;
                        let pos = if x.pos == UNBOUNDED {
                            UNBOUNDED
                        } else if x.pos <= 0 {
                            ZERO
                        } else {
                            ceil_log2(x.pos) + 1
                        };
                        ExpBound {
                            pos,
                            neg: UNBOUNDED,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (24, [x]) => {
                        let x = get(*x)?;
                        let pos = match x.pos {
                            ZERO | UNBOUNDED => x.pos,
                            p => clamp_exp(i32::from(p).div_euclid(2) + 2),
                        };
                        ExpBound {
                            pos,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (25, [x]) => {
                        let x = get(*x)?;
                        ExpBound {
                            pos: UNBOUNDED,
                            neg: ZERO,
                            nan: x.nan || x.neg != ZERO,
                        }
                    }
                    (35, [a, b]) => get(*a)?.max(get(*b)?),
                    (36, [a, b]) => get(*a)?.min(get(*b)?),
                    (46, [a, b, c]) => get(*a)?.mul(get(*b)?).add(get(*c)?),
                    (83..=86, [x, ..]) => {
                        let x = get(*x)?;
                        x.add(x.negated())
                    }
                    (117 | 118 | 122 | 123, [x, ..]) => get(*x)?,
                    _ => ExpBound::TOP,
                }
            }
            Op::Extract(..) => ExpBound::TOP,
            _ => ExpBound::TOP,
        })
    }

    fn is_f32(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Float)
    }

    fn inst_bound(&self, i: usize, st: &[Option<ExpBound>]) -> Option<ExpBound> {
        let ty = self.insts[i].ty;
        let float = self.is_f32(ty);
        if !float && self.int_bits(ty) != Some(32) {
            return Some(ExpBound::TOP);
        }
        match &self.insts[i].op {
            Op::Phi(inc) => inc
                .iter()
                .filter_map(|&(x, _)| self.bound_of(x, st))
                .reduce(ExpBound::join),
            Op::Select(_, a, b) => Some(self.bound_of(*a, st)?.join(self.bound_of(*b, st)?)),
            _ if float => self.float_bound(i, st),
            _ => self.bits_bound(i, st),
        }
    }

    pub(super) fn exp_bounds(&self) -> Vec<Option<ExpBound>> {
        self.exp_bounds_where(false)
    }

    /// The bounds in ordinary use, once what makes infinities is bounded (`finite.rs`): what is
    /// loaded is about [`LOADED`], a bounded source under [`SOURCE`], a loop's sum under
    /// [`LOOPED`]. Whether each instruction is a sum or product that can overflow all the same, as
    /// one of three bounded sources; what reads it takes it as bounded like a source.
    pub(super) fn overflows(&self) -> Vec<bool> {
        let st = self.exp_bounds_where(true);
        let over = |i: usize| self.arithmetic(i) && self.inst_bound(i, &st).is_some_and(ExpBound::infinite);
        (0..self.insts.len()).map(over).collect()
    }

    /// Whether `i` is a float sum or product.
    fn arithmetic(&self, i: usize) -> bool {
        match &self.insts[i].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, ..) => self.is_f32(self.insts[i].ty),
            Op::Call(f, args) if self.funcs[*f as usize].name == "dx.op.tertiary.f32" => {
                self.int_k(args[0]) == Some((32, 46))
            }
            _ => false,
        }
    }

    fn usual(&self, i: usize, b: ExpBound) -> ExpBound {
        let top = |e: i16| ExpBound { pos: b.pos.min(e), neg: b.neg.min(e), nan: false };
        match &self.insts[i].op {
            Op::Phi(_) if b.infinite() => top(LOOPED),
            _ if b.infinite() && self.arithmetic(i) => top(SOURCE),
            Op::Bin(Bin::SDiv, _, d) if self.is_f32(self.insts[i].ty) && self.float_k(*d).is_none() => top(SOURCE),
            op => match self.unary_code(op) {
                Some((21 | 23..=25, _)) => top(SOURCE),
                _ => {
                    let mut hands_on = false;
                    self.hands_on(op, |_| hands_on = true);
                    if hands_on { b } else { top(LOADED) }
                }
            },
        }
    }

    fn exp_bounds_where(&self, usual: bool) -> Vec<Option<ExpBound>> {
        let n = self.insts.len();
        let mut st: Vec<Option<ExpBound>> = vec![None; n];
        if self.blocks.is_empty() {
            return st;
        }
        let order = self.dominator_tree().order;
        let phis: usize = order.iter().map(|&b| self.blocks[b].phis.len()).sum();
        let mut bumps = vec![0u8; n];
        for _ in 0..(64 + 8 * phis) {
            let mut changed = false;
            for &b in &order {
                let blk = &self.blocks[b];
                for &i in blk.phis.iter().chain(&blk.body) {
                    let idx = i as usize;
                    let Some(mut new) = self.inst_bound(idx, &st) else {
                        continue;
                    };
                    if usual {
                        new = self.usual(idx, new);
                    }
                    let next = match st[idx] {
                        None => new,
                        Some(old) => {
                            let grown = old.join(new);
                            if grown != old && matches!(self.insts[idx].op, Op::Phi(_)) {
                                bumps[idx] = bumps[idx].saturating_add(1);
                                if bumps[idx] > WIDEN_AFTER {
                                    let wide = grown.widened(old);
                                    if usual { self.usual(idx, wide) } else { wide }
                                } else {
                                    grown
                                }
                            } else {
                                grown
                            }
                        }
                    };
                    if st[idx] == Some(next) {
                        continue;
                    }
                    st[idx] = Some(next);
                    changed = true;
                }
            }
            if !changed {
                return st;
            }
        }
        vec![Some(ExpBound::TOP); n]
    }
}

