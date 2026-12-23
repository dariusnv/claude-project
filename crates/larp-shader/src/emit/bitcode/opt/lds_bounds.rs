//! Bounds checks of the group's memory that the index's range proves needless.
//!
//! An access past the console program's group memory reads 0 and writes nothing, so each one
//! compares its index, holds it at the last dword, and a store branches. A program that keeps
//! a tile of its threads' values there indexes it by the thread's place in the group and a small
//! constant offset, which cannot leave it. [`ranges`](super::ranges) knows no negative numbers
//! (an offset of -1 to a neighbour), no constant tables' contents and no counters that end by an
//! order; this does, for the compares that guard group memory and for the ways round a loop.
//!
//! A range here is of the 32 bits read as signed. What cannot be told is the whole range. Every
//! range holds for the value wherever it is asked at a block: the branches that lead there count.

use super::*;

/// A signed range, both ends in it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Span(i64, i64);

const LEAST: i64 = i32::MIN as i64;
const MOST: i64 = i32::MAX as i64;
const FULL: Span = Span(LEAST, MOST);
/// The most values looked at for one question.
const EFFORT: u32 = 2000;
/// The longest way back from a value to what it is made of.
const DEPTH: u32 = 48;

impl Span {
    /// The range, if 32 bits hold all of it without wrapping.
    fn fits(self) -> Span {
        if self.0 >= LEAST && self.1 <= MOST { self } else { FULL }
    }

    fn union(self, o: Span) -> Span {
        Span(self.0.min(o.0), self.1.max(o.1))
    }

    fn meet(self, o: Span) -> Option<Span> {
        let s = Span(self.0.max(o.0), self.1.min(o.1));
        (s.0 <= s.1).then_some(s)
    }
}

/// What a branch tells of a value. `.2`: only if the value is not negative (an unsigned order
/// that holds for the negative numbers too).
type Fact = (V, Span, bool);

struct Bounds<'a> {
    m: &'a Module,
    tree: Tree,
    home: Vec<usize>,
    /// Per block: what the branch into it tells, where it has one way in.
    facts: Vec<Vec<Fact>>,
    /// Loop joins being asked about, with the range assumed of them.
    assumed: Vec<(u32, Span)>,
    /// Conditions taken as told, for a store that is made only where they hold.
    given: Vec<(V, bool)>,
    known: FxHashMap<(V, usize), Option<Span>>,
    effort: u32,
    depth: u32,
}

impl Bounds<'_> {
    /// What `c` being `holds` tells of values.
    fn told(m: &Module, c: V, holds: bool, out: &mut Vec<Fact>, depth: u32) {
        let (V::Inst(i), true) = (c, depth > 0) else { return };
        match m.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                Self::told(m, a, true, out, depth - 1);
                Self::told(m, b, true, out, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                Self::told(m, a, false, out, depth - 1);
                Self::told(m, b, false, out, depth - 1);
            }
            Op::Bin(Bin::Xor, ..) => {
                if let Some(x) = m.is_i1_not(c) {
                    Self::told(m, x, !holds, out, depth - 1);
                }
            }
            Op::Cmp(p, a, b) if (pred::EQ..=pred::SLE).contains(&p) => {
                let swapped = |p| match p {
                    pred::IUGT => pred::IULT,
                    pred::IULT => pred::IUGT,
                    pred::IUGE => pred::IULE,
                    pred::IULE => pred::IUGE,
                    pred::SGT => pred::SLT,
                    pred::SLT => pred::SGT,
                    pred::SGE => pred::SLE,
                    pred::SLE => pred::SGE,
                    p => p,
                };
                let (x, k, p) = match (m.int_k(a), m.int_k(b)) {
                    (None, Some((32, k))) => (a, k as u32, p),
                    (Some((32, k)), None) => (b, k as u32, swapped(p)),
                    _ => return,
                };
                let opposite = match p {
                    pred::EQ => pred::NE,
                    pred::NE => pred::EQ,
                    pred::IUGT => pred::IULE,
                    pred::IULE => pred::IUGT,
                    pred::IUGE => pred::IULT,
                    pred::IULT => pred::IUGE,
                    pred::SGT => pred::SLE,
                    pred::SLE => pred::SGT,
                    pred::SGE => pred::SLT,
                    _ => pred::SGE,
                };
                let p = if holds { p } else { opposite };
                let s = i64::from(k as i32);
                // An unsigned order is a signed range where it leaves out one half of the numbers.
                let above = match p {
                    pred::IUGT if s >= 0 => Some(s + 1),
                    pred::IUGE if s >= 0 => Some(s),
                    _ => None,
                };
                if let Some(least) = above {
                    out.push((x, Span(least, MOST), true));
                    return;
                }
                let span = match p {
                    pred::EQ => Span(s, s),
                    pred::IULT if s >= 0 => Span(0, s - 1),
                    pred::IULE if s >= 0 => Span(0, s),
                    pred::IUGT if s < 0 => Span(s + 1, -1),
                    pred::IUGE if s < 0 => Span(s, -1),
                    pred::SGT => Span(s + 1, MOST),
                    pred::SGE => Span(s, MOST),
                    pred::SLT => Span(LEAST, s - 1),
                    pred::SLE => Span(LEAST, s),
                    _ => return,
                };
                out.push((x, span, false));
                // Of `x + k`, so of `x`.
                if let V::Inst(j) = x
                    && let Op::Bin(Bin::Add, a, b) = m.insts[j as usize].op
                    && let Some((y, k)) = match (m.int_k(a), m.int_k(b)) {
                        (None, Some((_, k))) => Some((a, k)),
                        (Some((_, k)), None) => Some((b, k)),
                        _ => None,
                    }
                {
                    let k = i64::from(k as u32 as i32);
                    let of = Span(span.0 - k, span.1 - k).fits();
                    if of != FULL {
                        out.push((y, of, false));
                    }
                }
            }
            _ => {}
        }
    }

    /// The range of `v` at `b`, or `None` where nothing can come to `b` with it.
    fn at(&mut self, v: V, b: usize) -> Option<Span> {
        if let Some((bits, k)) = self.m.int_k(v) {
            return Some(if bits == 32 { Span(i64::from(k as u32 as i32), i64::from(k as u32 as i32)) } else { FULL });
        }
        let V::Inst(i) = v else { return Some(FULL) };
        if self.m.int_bits(self.m.insts[i as usize].ty) != Some(32) {
            return Some(FULL);
        }
        if let Some(&s) = self.known.get(&(v, b)) {
            return s;
        }
        if self.effort == 0 || self.depth == DEPTH {
            return Some(FULL);
        }
        self.effort -= 1;
        self.depth += 1;
        let mut span = self.made(i, b);
        self.depth -= 1;
        // The branches between the value and `b`.
        let (home, mut d) = (self.home[i as usize], b);
        let mut above = None;
        while let Some(s) = span {
            for &(_, f, unsigned) in self.facts[d].iter().filter(|f| f.0 == v) {
                if unsigned {
                    above = above.max(Some(f.0));
                } else {
                    span = span.and_then(|s| s.meet(f));
                }
            }
            if d == home || d == 0 || s.0 == s.1 {
                break;
            }
            d = self.tree.idom[d];
        }
        if let (Some(s), Some(least)) = (span, above)
            && s.0 >= 0
        {
            span = s.meet(Span(least, MOST));
        }
        self.known.insert((v, b), span);
        span
    }

    /// [`Self::at`] behind the edge from `from` to `to`.
    fn over(&mut self, v: V, from: usize, to: usize) -> Option<Span> {
        let mut span = self.at(v, from)?;
        if let Some(Term::CondBr(c, t, f)) = self.m.blocks[from].term
            && t != f
        {
            let mut facts = Vec::new();
            Self::told(self.m, c, to == t, &mut facts, 6);
            // The edge is taken only where all it tells can be.
            for (x, s, unsigned) in facts {
                let of = self.at(x, from)?;
                if unsigned && of.0 < 0 {
                    continue;
                }
                let of = of.meet(s)?;
                if x == v {
                    span = span.meet(of)?;
                }
            }
        }
        Some(span)
    }

    /// The range of what instruction `i` makes, from what its operands are at `b`: they are the
    /// ones it was made of, and the branches on the way to `b` tell of them too.
    fn made(&mut self, i: u32, b: usize) -> Option<Span> {
        let home = self.home[i as usize];
        if home == usize::MAX {
            return Some(FULL);
        }
        let m = self.m;
        let zero = Span(0, 0);
        Some(match &m.insts[i as usize].op {
            Op::Phi(inc) => return self.join(i, home, inc),
            Op::Bin(op, x, y) => {
                // `((x >> 2) + k) & 0x3fff_ffff` is `(x + 4k) >> 2`, the sum wrapping.
                if let (Bin::And, Some((_, 0x3fff_ffff))) = (op, m.int_k(*y))
                    && let V::Inst(j) = *x
                    && let Op::Bin(Bin::Add, s, k) = m.insts[j as usize].op
                    && let (V::Inst(s), Some((_, k))) = (s, m.int_k(k))
                    && let Op::Bin(Bin::LShr, a, two) = m.insts[s as usize].op
                    && m.int_k(two).is_some_and(|k| k.1 == 2)
                    && k < 1 << 28
                {
                    let a = self.at(a, b)?;
                    let k = 4 * k as i64;
                    if a.0 + k >= 0 && a.1 + k <= MOST {
                        return Some(Span((a.0 + k) >> 2, (a.1 + k) >> 2));
                    }
                }
                let (p, q) = (self.at(*x, b)?, self.at(*y, b)?);
                let amount = (q.0 == q.1 && (0..32).contains(&q.0)).then_some(q.0);
                let whole = |s: Span| if s.0 >= 0 { s.1 } else { MOST };
                match op {
                    Bin::Add => Span(p.0 + q.0, p.1 + q.1).fits(),
                    Bin::Sub => Span(p.0 - q.1, p.1 - q.0).fits(),
                    Bin::Mul => {
                        let all = [p.0 * q.0, p.0 * q.1, p.1 * q.0, p.1 * q.1];
                        Span(all.into_iter().min().unwrap_or(LEAST), all.into_iter().max().unwrap_or(MOST)).fits()
                    }
                    Bin::And if p.0 >= 0 || q.0 >= 0 => Span(0, whole(p).min(whole(q))),
                    Bin::Or | Bin::Xor if p.0 >= 0 && q.0 >= 0 => {
                        Span(0, (p.1.max(q.1) as u64 + 1).next_power_of_two() as i64 - 1)
                    }
                    Bin::Shl => match amount {
                        Some(k) => Span(p.0 << k, p.1 << k).fits(),
                        None => FULL,
                    },
                    Bin::AShr => match amount {
                        Some(k) => Span(p.0 >> k, p.1 >> k),
                        None => FULL,
                    },
                    Bin::LShr => match amount {
                        Some(k) if p.0 >= 0 => Span(p.0 >> k, p.1 >> k),
                        Some(k) if k > 0 => Span(0, i64::from(u32::MAX) >> k),
                        _ => FULL,
                    },
                    _ => FULL,
                }
            }
            Op::Select(c, x, y) => {
                let told = |c: V| self.given.iter().find(|g| g.0 == c).map(|g| g.1);
                if let Some(holds) = told(*c).or_else(|| m.is_i1_not(*c).and_then(told).map(|x| !x)) {
                    return self.at(if holds { *x } else { *y }, b);
                }
                // A compare the ranges decide leaves one side.
                if let V::Inst(j) = *c
                    && let Op::Cmp(p, l, r) = m.insts[j as usize].op
                    && m.int_bits(m.type_of(l)) == Some(32)
                    && let Some(holds) = self.answer(p, l, r, b)
                {
                    return self.at(if holds { *x } else { *y }, b);
                }
                let mut arm = |v: V, holds: bool| {
                    let mut facts = Vec::new();
                    Self::told(m, *c, holds, &mut facts, 4);
                    let s = self.at(v, b)?;
                    facts.iter().filter(|f| f.0 == v && (!f.2 || s.0 >= 0)).try_fold(s, |s, f| s.meet(f.1))
                };
                match (arm(*x, true), arm(*y, false)) {
                    (Some(p), Some(q)) => p.union(q),
                    (p, q) => p.or(q).unwrap_or(FULL),
                }
            }
            Op::Cast(Cast::Trunc, x) => return self.low(*x, b, 4),
            Op::Load(p) => {
                // A constant table: what lies where the index can be.
                let V::Inst(g) = *p else { return Some(FULL) };
                let Op::Gep(_, V::Global(table), at) = &m.insts[g as usize].op else { return Some(FULL) };
                let Some(init) = m.globals[*table as usize].init else { return Some(FULL) };
                let (Const::Aggregate(all), &[first, index]) = (&m.consts[init as usize].1, &at[..]) else {
                    return Some(FULL);
                };
                if m.int_k(first).is_none_or(|k| k.1 != 0) {
                    return Some(FULL);
                }
                let s = self.at(index, b)?;
                if s.0 < 0 || s.1 >= all.len() as i64 {
                    return Some(FULL);
                }
                let mut span: Option<Span> = None;
                for &e in &all[s.0 as usize..=s.1 as usize] {
                    let Const::Int(k) = m.consts[e as usize].1 else { return Some(FULL) };
                    let k = i64::from(k as i32);
                    span = Some(span.map_or(Span(k, k), |s| s.union(Span(k, k))));
                }
                span.unwrap_or(FULL)
            }
            Op::Call(f, args) => match (m.funcs[*f as usize].name.as_str(), args.first().and_then(|&a| m.int_k(a))) {
                ("dx.op.threadIdInGroup.i32", _) => match (m.threads, args.get(1).and_then(|&a| m.int_k(a))) {
                    (Some(t), Some((_, axis))) if axis < 3 => Span(0, i64::from(t[axis as usize].max(1)) - 1),
                    _ => FULL,
                },
                ("dx.op.flattenedThreadIdInGroup.i32", _) => match m.threads {
                    Some(t) => Span(0, t.iter().map(|&n| i64::from(n)).product::<i64>().max(1) - 1),
                    None => FULL,
                },
                // Another lane's, where it is read.
                ("dx.op.waveReadLaneFirst.i32", _) => return self.at(args[1], home),
                ("dx.op.binary.i32", Some((_, 40))) => {
                    let (p, q) = (self.at(args[1], b)?, self.at(args[2], b)?);
                    match (p.0 >= 0, q.0 >= 0) {
                        (true, true) => Span(p.0.min(q.0), p.1.min(q.1)),
                        (true, false) => Span(0, p.1),
                        (false, true) => Span(0, q.1),
                        _ => FULL,
                    }
                }
                _ => FULL,
            },
            Op::Cast(Cast::ZExt, x) if m.int_bits(m.type_of(*x)) == Some(1) => zero.union(Span(1, 1)),
            _ => FULL,
        })
    }

    /// The low half of a 64-bit value.
    fn low(&mut self, v: V, b: usize, depth: u32) -> Option<Span> {
        let m = self.m;
        let V::Inst(i) = v else { return Some(FULL) };
        if m.int_bits(m.insts[i as usize].ty) != Some(64) || depth == 0 {
            return Some(FULL);
        }
        match m.insts[i as usize].op {
            Op::Cast(Cast::ZExt, x) => self.at(x, b),
            Op::Bin(Bin::Shl, x, k) => {
                let Some((_, k)) = m.int_k(k) else { return Some(FULL) };
                match k {
                    0..32 => {
                        let s = self.low(x, b, depth - 1)?;
                        Some(Span(s.0 << k, s.1 << k).fits())
                    }
                    32..64 => Some(Span(0, 0)),
                    _ => Some(FULL),
                }
            }
            Op::Bin(Bin::Or, x, y) => {
                let (p, q) = (self.low(x, b, depth - 1)?, self.low(y, b, depth - 1)?);
                Some(match (p, q) {
                    (p, Span(0, 0)) => p,
                    (Span(0, 0), q) => q,
                    _ => FULL,
                })
            }
            _ => Some(FULL),
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        while b != a && b != 0 {
            b = self.tree.idom[b];
        }
        a == b
    }

    /// Whether no lane comes from block `b` for which what is given holds.
    fn never_from(&self, mut b: usize) -> bool {
        while !self.given.is_empty() && b != 0 {
            if let [p] = self.tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.m.blocks[p].term
                && t != f
            {
                let (c, holds) = self.m.is_i1_not(c).map_or((c, b == t), |x| (x, b != t));
                if self.given.contains(&(c, !holds)) {
                    return true;
                }
            }
            b = self.tree.idom[b];
        }
        false
    }

    fn join(&mut self, i: u32, b: usize, inc: &[(V, usize)]) -> Option<Span> {
        if let Some(a) = self.assumed.iter().find(|a| a.0 == i) {
            return Some(a.1);
        }
        let union = |a: Option<Span>, s: Option<Span>| match (a, s) {
            (Some(a), Some(s)) => Some(a.union(s)),
            (a, s) => a.or(s),
        };
        let reached = inc.iter().copied().filter(|x| x.1 == 0 || self.tree.idom[x.1] != usize::MAX);
        let (round, entry): (Vec<_>, Vec<_>) = reached.partition(|x| self.dominates(b, x.1));
        let mut first = None;
        for &(v, from) in &entry {
            if round.is_empty() && self.never_from(from) {
                continue;
            }
            let s = self.over(v, from, b);
            first = union(first, s);
        }
        if round.is_empty() || first.is_none_or(|s| s == FULL) {
            return first;
        }
        let start = first?;
        // By induction over the turns: a range that holds the start, and that every way round
        // keeps where it holds the turn before, holds in every turn. First any number from the
        // least start up; then what that leaves of the ways round, twice.
        let step = match round[..] {
            [(V::Inst(n), _), ref more @ ..] if more.iter().all(|x| x.0 == V::Inst(n)) => match self.m.insts[n as usize].op {
                Op::Bin(Bin::Add, x, k) if x == V::Inst(i) => self.m.int_k(k),
                Op::Bin(Bin::Add, k, x) if x == V::Inst(i) => self.m.int_k(k),
                _ => None,
            },
            _ => None,
        };
        let mut guess = Span(start.0, MOST);
        let mut found = FULL;
        for _ in 0..3 {
            let known = std::mem::take(&mut self.known);
            self.assumed.push((i, guess));
            let mut next = None;
            for &(v, from) in &round {
                let s = self.over(v, from, b);
                next = union(next, s);
            }
            self.assumed.pop();
            self.known = known;
            let mut all = next.map_or(start, |s| s.union(start));
            // One start and one step: only whole steps from it.
            if let Some((_, k)) = step
                && start.0 == start.1
                && (1..1 << 30).contains(&k)
            {
                all.1 = all.1 - (all.1 - start.0) % k as i64;
            }
            if all.0 < guess.0 || all.1 > guess.1 {
                break;
            }
            // It holds what every way round makes of `guess`, so `guess` holds in every turn,
            // and so does `all`.
            found = all;
            if all == guess {
                break;
            }
            guess = all;
        }
        Some(found)
    }

    /// Whether compare `c` at `b` has one answer.
    fn answer(&mut self, p: u8, x: V, y: V, b: usize) -> Option<bool> {
        let (s, t) = (self.at(x, b)?, self.at(y, b)?);
        // Unsigned: each range on one side of zero, in the order of its bits.
        let bits = |s: Span| match s {
            Span(0.., _) => Some(s),
            Span(_, ..=-1) => Some(Span(s.0 + (1 << 32), s.1 + (1 << 32))),
            _ => None,
        };
        let less = |s: Span, t: Span| match (s.1 < t.0, s.0 >= t.1) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        };
        match p {
            pred::IULT => less(bits(s)?, bits(t)?),
            pred::IUGT => less(bits(t)?, bits(s)?),
            pred::IUGE => less(bits(s)?, bits(t)?).map(|x| !x),
            pred::IULE => less(bits(t)?, bits(s)?).map(|x| !x),
            _ => None,
        }
    }
}

impl Module {
    /// Answers the bounds checks of group memory, and the compares that end loops which never
    /// go round, that the ranges decide. Whether any was.
    pub(super) fn drop_lds_bounds(&mut self) -> bool {
        let mut asked = Vec::new();
        let mut uses = vec![0u32; self.insts.len()];
        let mut masks = Vec::new();
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] += 1;
                    }
                });
                if let Op::Gep(_, V::Global(g), at) = &self.insts[i as usize].op
                    && self.globals[*g as usize].space == 3
                    && let Some(&V::Inst(s)) = at.last()
                    && let Op::Select(V::Inst(c), index, _) = self.insts[s as usize].op
                    && let Op::Cmp(pred::IULT, x, _) = self.insts[c as usize].op
                    && x == index
                {
                    asked.push(c);
                    if let V::Inst(x) = x
                        && let Op::Bin(Bin::And, y, k) = self.insts[x as usize].op
                        && self.int_k(k) == Some((32, 0x3fff_ffff))
                    {
                        masks.push((x, y));
                    }
                }
            }
        }
        if asked.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut facts = vec![Vec::new(); self.blocks.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
            if let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                Bounds::told(self, c, b == t, &mut facts[b], 6);
            }
        }
        for &b in &tree.order {
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term
                && matches!(self.insts[c as usize].op, Op::Cmp(pred::IUGT..=pred::IULE, ..))
            {
                asked.push(c);
            }
        }
        asked.sort_unstable();
        asked.dedup();
        // Stores behind a lane's own condition and the check at once: (their test, the condition,
        // the check, the index held in bounds, the index).
        let mut stores = Vec::new();
        for &b in &tree.order {
            let [p] = tree.preds[b][..] else { continue };
            let Some(Term::CondBr(V::Inst(test), t, f)) = self.blocks[p].term else { continue };
            let Op::Bin(Bin::And, x, y) = self.insts[test as usize].op else { continue };
            if t != b || t == f {
                continue;
            }
            for &i in &self.blocks[b].body {
                if let Op::Store(V::Inst(g), _) = self.insts[i as usize].op
                    && let Op::Gep(_, V::Global(_), at) = &self.insts[g as usize].op
                    && let Some(&V::Inst(s)) = at.last()
                    && let Op::Select(c, index, _) = self.insts[s as usize].op
                    && matches!(c, V::Inst(c) if asked.contains(&c))
                    && (c == x || c == y)
                    && uses[g as usize] == 1
                    && uses[s as usize] == 1
                {
                    stores.push((test, if c == x { y } else { x }, c, s, index));
                }
            }
        }
        let mut answers = Vec::new();
        let mut bare = Vec::new();
        let mut bounds =
            Bounds { m: self, tree, home, facts, assumed: Vec::new(), given: Vec::new(), known: FxHashMap::default(), effort: 0, depth: 0 };
        for c in asked {
            let Op::Cmp(p, x, y) = bounds.m.insts[c as usize].op else { continue };
            let b = bounds.home[c as usize];
            if b == usize::MAX || bounds.m.int_bits(bounds.m.type_of(x)) != Some(32) {
                continue;
            }
            bounds.effort = EFFORT;
            // (no answer rests on a question cut short: that gives the whole range)
            if let Some(a) = bounds.answer(p, x, y, b) {
                answers.push((c, a));
            }
        }
        for (x, y) in masks {
            let b = bounds.home[x as usize];
            bounds.effort = EFFORT;
            if b != usize::MAX && bounds.at(y, b).is_some_and(|s| s.0 >= 0 && s.1 <= 0x3fff_ffff) {
                bare.push((x, y));
            }
        }
        // What only lanes with the condition do is in bounds if it is for them.
        let mut held = Vec::new();
        for (test, when, c, s, index) in stores {
            let V::Inst(c) = c else { continue };
            let Op::Cmp(p, x, y) = bounds.m.insts[c as usize].op else { continue };
            let b = bounds.home[c as usize];
            if b == usize::MAX || answers.iter().any(|a| a.0 == c) {
                continue;
            }
            let plain = match bounds.m.is_i1_not(when) {
                Some(x) => (x, false),
                None => (when, true),
            };
            bounds.known.clear();
            bounds.given.push(plain);
            bounds.effort = EFFORT;
            if bounds.answer(p, x, y, b) == Some(true) {
                let mut index = index;
                if let V::Inst(i) = index
                    && let Op::Bin(Bin::And, whole, k) = bounds.m.insts[i as usize].op
                    && bounds.m.int_k(k) == Some((32, 0x3fff_ffff))
                    && bounds.at(whole, b).is_some_and(|s| s.0 >= 0 && s.1 <= 0x3fff_ffff)
                {
                    index = whole;
                }
                held.push((test, when, s, index));
            }
            bounds.given.pop();
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &(test, when, s, index) in &held {
            repl[test as usize] = Some(when);
            repl[s as usize] = Some(index);
        }
        for &(c, a) in &answers {
            repl[c as usize] = Some(self.bool(a));
        }
        for &(x, y) in &bare {
            repl[x as usize] = Some(y);
        }
        if answers.is_empty() && bare.is_empty() && held.is_empty() {
            return false;
        }
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
