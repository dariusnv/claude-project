//! Truth the console keeps in numbers, worked out as truth.
//!
//! A shadow filter asks of each texel whether it is behind, near and in front, and the console
//! joins the answers in registers: `c ? -1 : 0`, `& (d ? 1 : 0)`, `0 - x`, `x == 0`, or 1.0 and
//! 0.0 chosen between twice. Every step is a select or whole-number arithmetic here. A value that
//! is one of two constants is the condition it was chosen by: sums, masks and compares of such
//! values with constants are that condition or its opposite, an `and` of two is the `and` of the
//! conditions, and a choice between two of them one condition.
//!
//! Exact: each value stays the number it was, for every input, NaNs included (the opposite of an
//! ordered compare is the unordered one). But for a weight times such a 1 or 0: chosen instead of
//! multiplied, a weight that is infinite or a NaN gives 0 at 0, as the console's legacy product.

use super::*;

/// `if .0 { .1 } else { .2 }`, of constants.
type Two = (V, V, V);

struct Truths<'a> {
    m: &'a mut Module,
    uses: Vec<u32>,
    body: Vec<u32>,
    /// Values that are a factor of a product: a compare of one with zero may be the product's
    /// guard, which other passes know by its shape.
    factors: Vec<bool>,
}

impl Truths<'_> {
    fn bits(&self, v: V) -> Option<u32> {
        match self.m.int_k(v) {
            Some((32, k)) => Some(k as u32),
            Some(_) => None,
            None => self.m.float_k(v).map(f32::to_bits),
        }
    }

    fn two(&self, v: V) -> Option<Two> {
        let V::Inst(i) = v else { return None };
        let Op::Select(c, a, b) = self.m.insts[i as usize].op else { return None };
        (self.bits(a)? != self.bits(b)?).then_some((c, a, b))
    }

    fn make(&mut self, op: Op) -> V {
        let ty = self.m.int(1);
        for_each_operand(&op, |v| {
            if let V::Inst(i) = v {
                self.uses[i as usize] += 1;
            }
        });
        let i = self.m.insts.len() as u32;
        self.m.insts.push(Inst { ty, op });
        self.uses.push(0);
        self.body.push(i);
        V::Inst(i)
    }

    /// What nothing reads once `op` is gone, in the order it goes.
    fn dead_without(&self, op: &Op) -> Vec<u32> {
        let mut less: FxHashMap<u32, u32> = FxHashMap::default();
        let mut dead = Vec::new();
        let mut next = 0;
        let mut op = op;
        loop {
            for_each_operand(op, |v| {
                let V::Inst(i) = v else { return };
                let n = less.entry(i).or_default();
                *n += 1;
                let plain = matches!(self.m.insts[i as usize].op, Op::Select(..) | Op::Bin(..) | Op::Cmp(..));
                if *n == self.uses[i as usize] && plain {
                    dead.push(i);
                }
            });
            let Some(&i) = dead.get(next) else { return dead };
            next += 1;
            op = &self.m.insts[i as usize].op;
        }
    }

    fn unread(&mut self, op: &Op) {
        for_each_operand(op, |v| {
            if let V::Inst(i) = v {
                self.uses[i as usize] -= 1;
            }
        });
    }

    fn not(&mut self, c: V) -> V {
        if let Some(x) = self.m.is_i1_not(c) {
            return x;
        }
        // A compare nothing else reads is asked the other way round.
        if let V::Inst(i) = c
            && self.uses[i as usize] <= 1
            && let Op::Cmp(p, a, b) = self.m.insts[i as usize].op
            && let Some(p) = match p {
                pred::OEQ..=pred::UNE => Some(p ^ 15),
                pred::EQ => Some(pred::NE),
                pred::NE => Some(pred::EQ),
                _ => None,
            }
        {
            return self.make(Op::Cmp(p, a, b));
        }
        let yes = self.m.bool(true);
        self.make(Op::Bin(Bin::Xor, c, yes))
    }

    /// `c`, a tree of `and`s, where `p` does not hold: without its parts that say so. `None`:
    /// nothing is left of it.
    fn beside(&mut self, c: V, p: V, depth: u32) -> Option<V> {
        if self.m.is_i1_not(c) == Some(p) {
            return None;
        }
        if let V::Inst(i) = c
            && depth > 0
            && let Op::Bin(Bin::And, a, b) = self.m.insts[i as usize].op
        {
            let (x, y) = (self.beside(a, p, depth - 1), self.beside(b, p, depth - 1));
            return match (x, y) {
                (Some(x), Some(y)) if (x, y) == (a, b) => Some(c),
                (Some(x), Some(y)) => Some(self.make(Op::Bin(Bin::And, x, y))),
                (x, y) => x.or(y),
            };
        }
        Some(c)
    }

    fn or(&mut self, a: V, b: V) -> V {
        let Some(b) = self.beside(b, a, 6) else { return self.m.bool(true) };
        let Some(a) = self.beside(a, b, 6) else { return self.m.bool(true) };
        self.make(Op::Bin(Bin::Or, a, b))
    }

    /// `c ? x : y`, of conditions.
    fn choose(&mut self, c: V, x: V, y: V) -> V {
        if x == y {
            return x;
        }
        let known = |s: &Self, v: V| s.m.int_k(v).map(|k| k.1 != 0);
        match (known(self, x), known(self, y)) {
            (Some(true), Some(false)) => c,
            (Some(false), Some(true)) => self.not(c),
            (Some(true), _) => self.or(c, y),
            (Some(false), _) => {
                let c = self.not(c);
                self.make(Op::Bin(Bin::And, c, y))
            }
            (_, Some(true)) => {
                let c = self.not(c);
                self.or(c, x)
            }
            (_, Some(false)) => self.make(Op::Bin(Bin::And, c, x)),
            _ => {
                if let V::Inst(i) = x
                    && let Op::Bin(Bin::Or, p, q) = self.m.insts[i as usize].op
                    && (p == y || q == y)
                {
                    let more = self.make(Op::Bin(Bin::And, c, if p == y { q } else { p }));
                    return self.make(Op::Bin(Bin::Or, y, more));
                }
                self.make(Op::Select(c, x, y))
            }
        }
    }

    /// The constants a tree of selects chooses from, if they are two.
    fn leaves(&self, v: V, found: &mut Vec<V>, depth: u32) -> bool {
        if let Some(k) = self.bits(v) {
            if !found.iter().any(|&f| self.bits(f) == Some(k)) {
                found.push(v);
            }
            return found.len() <= 2;
        }
        let (V::Inst(i), true) = (v, depth > 0) else { return false };
        let Op::Select(_, a, b) = self.m.insts[i as usize].op else { return false };
        self.leaves(a, found, depth - 1) && self.leaves(b, found, depth - 1)
    }

    /// When such a tree gives `yes`.
    fn when(&mut self, v: V, yes: V) -> V {
        if let V::Inst(i) = v
            && let Op::Select(c, a, b) = self.m.insts[i as usize].op
        {
            let (a, b) = (self.when(a, yes), self.when(b, yes));
            return self.choose(c, a, b);
        }
        let is = self.bits(v) == self.bits(yes);
        self.m.bool(is)
    }

    fn holds(&self, p: u8, a: V, b: V) -> Option<bool> {
        if let (Some(x), Some(y)) = (self.m.float_k(a), self.m.float_k(b)) {
            if p > pred::TRUE || x.is_subnormal() || y.is_subnormal() {
                return None;
            }
            return Some(if x.is_nan() || y.is_nan() {
                p & 8 != 0
            } else {
                (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
            });
        }
        let (x, y) = (self.m.int_k(a)?.1, self.m.int_k(b)?.1);
        match p {
            pred::EQ => Some(x == y),
            pred::NE => Some(x != y),
            _ => None,
        }
    }

    /// What `op` of type `ty` is instead: another operation, or a value.
    fn instead(&mut self, op: &Op, ty: Ty) -> Option<Result<Op, V>> {
        match *op {
            Op::Cmp(p, a, b) => {
                let ((c, yes, no), first) = match (self.two(a), self.two(b)) {
                    (Some(t), None) if self.bits(b).is_some() => (t, true),
                    (None, Some(t)) if self.bits(a).is_some() => (t, false),
                    _ => return None,
                };
                let v = if first { a } else { b };
                let zero = p == pred::OEQ && self.bits(if first { b } else { a })? << 1 == 0;
                if zero && matches!(v, V::Inst(i) if self.factors.get(i as usize) == Some(&true)) {
                    return None;
                }
                let ask = |x: V| if first { self.holds(p, x, b) } else { self.holds(p, a, x) };
                Some(Err(match (ask(yes)?, ask(no)?) {
                    (true, false) => c,
                    (false, true) => self.not(c),
                    (x, _) => self.m.bool(x),
                }))
            }
            Op::Bin(o @ (Bin::And | Bin::Sub), a, b) if self.m.int_bits(ty) == Some(32) => {
                let apply = |x: u32, y: u32| if o == Bin::And { x & y } else { x.wrapping_sub(y) };
                let (c, yes, no) = match (self.two(a), self.two(b)) {
                    (Some((c, x, z)), None) => {
                        let k = self.bits(b)?;
                        (c, apply(self.bits(x)?, k), apply(self.bits(z)?, k))
                    }
                    (None, Some((c, x, z))) => {
                        let k = self.bits(a)?;
                        (c, apply(k, self.bits(x)?), apply(k, self.bits(z)?))
                    }
                    (Some((c, x, z)), Some((d, y, w))) if o == Bin::And => {
                        if self.bits(z)? != 0 || self.bits(w)? != 0 {
                            return None;
                        }
                        let both = self.bits(x)? & self.bits(y)?;
                        (self.make(Op::Bin(Bin::And, c, d)), both, 0)
                    }
                    _ => return None,
                };
                let (yes, no) = (self.m.i32(yes), self.m.i32(no));
                Some(if yes == no { Err(no) } else { Ok(Op::Select(c, yes, no)) })
            }
            Op::Select(c, x, y) => {
                let mut of = Vec::new();
                let deeper = self.bits(x).is_none() || self.bits(y).is_none();
                if !deeper || !self.leaves(x, &mut of, 3) || !self.leaves(y, &mut of, 3) {
                    return None;
                }
                let &[yes, no] = &of[..] else { return None };
                let (a, b) = (self.when(x, yes), self.when(y, yes));
                Some(Ok(Op::Select(self.choose(c, a, b), yes, no)))
            }
            // `x * (c ? 1 : 0) + 0`, of a product that had its own `+ 0`: `c ? x : 0`.
            Op::Call(..) => {
                let (x, y) = self.plain_product(op)?;
                let (x, (c, yes, no)) = match (self.two(x), self.two(y)) {
                    (None, Some(t)) => (x, t),
                    (Some(t), None) => (y, t),
                    _ => return None,
                };
                let V::Inst(i) = x else { return None };
                self.plain_product(&self.m.insts[i as usize].op)?;
                const ONE: u32 = 1.0f32.to_bits();
                Some(Ok(match (self.bits(yes)?, self.bits(no)?) {
                    (ONE, 0) => Op::Select(c, x, no),
                    (0, ONE) => Op::Select(c, yes, x),
                    _ => return None,
                }))
            }
            _ => None,
        }
    }

    /// The factors where `op` is `FMad(x, y, +0.0)`.
    fn plain_product(&self, op: &Op) -> Option<(V, V)> {
        let Op::Call(f, args) = op else { return None };
        let &[code, x, y, z] = &args[..] else { return None };
        (self.m.funcs[*f as usize].name == "dx.op.tertiary.f32"
            && self.m.int_k(code) == Some((32, 46))
            && self.bits(z) == Some(0))
        .then_some((x, y))
    }
}

impl Module {
    /// Whether anything changed.
    pub(super) fn fold_truths(&mut self) -> bool {
        let mut uses = vec![0u32; self.insts.len()];
        for b in &self.blocks {
            let mut read = |v: V| {
                if let V::Inst(i) = v {
                    uses[i as usize] += 1;
                }
            };
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, &mut read);
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                read(c);
            }
        }
        let mut factors = vec![false; self.insts.len()];
        for b in &self.blocks {
            for &i in &b.body {
                if let Op::Bin(Bin::Mul, x, y) = self.insts[i as usize].op {
                    for v in [x, y] {
                        if let V::Inst(j) = v {
                            factors[j as usize] = true;
                        }
                    }
                }
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        let mut t = Truths { m: self, uses, body: Vec::new(), factors };
        for b in 0..t.m.blocks.len() {
            for i in std::mem::take(&mut t.m.blocks[b].body) {
                repl.resize(t.m.insts.len(), None);
                map_operands(&mut t.m.insts[i as usize].op, |v| resolve(&repl, v));
                let asked = matches!(t.m.insts[i as usize].op, Op::Cmp(..) | Op::Bin(..) | Op::Select(..) | Op::Call(..));
                if !asked || t.uses[i as usize] == 0 {
                    t.body.push(i);
                    continue;
                }
                let (op, ty) = (t.m.insts[i as usize].op.clone(), t.m.insts[i as usize].ty);
                let (old, kept) = (t.m.insts.len(), t.body.len());
                let new = t.instead(&op, ty);
                // Only where it takes no more instructions than nothing reads any longer.
                let mut results = Vec::new();
                let mut result = |v: V| {
                    if let V::Inst(j) = v {
                        results.push(j as usize);
                    }
                };
                match &new {
                    Some(Ok(op)) => for_each_operand(op, result),
                    Some(Err(v)) => result(*v),
                    None => {}
                }
                for &j in &results {
                    t.uses[j] += 1;
                }
                let mut made = Vec::new();
                for n in (old..t.m.insts.len()).rev() {
                    if t.uses[n] == 0 {
                        let op = t.m.insts[n].op.clone();
                        t.unread(&op);
                    } else {
                        made.push(n);
                    }
                }
                let dead = t.dead_without(&op);
                let own = usize::from(matches!(new, Some(Err(_))));
                if new.is_none() || made.len() > dead.len() + own {
                    for n in made {
                        let op = t.m.insts[n].op.clone();
                        t.unread(&op);
                    }
                    for &j in &results {
                        t.uses[j] -= 1;
                    }
                    t.m.insts.truncate(old);
                    t.uses.truncate(old);
                    t.body.truncate(kept);
                    t.body.push(i);
                    continue;
                }
                changed = true;
                match new {
                    Some(Ok(op)) => {
                        t.m.insts[i as usize].op = op;
                        t.body.push(i);
                    }
                    Some(Err(v)) => {
                        if let V::Inst(j) = v {
                            t.uses[j as usize] += t.uses[i as usize] - 1;
                        }
                        repl[i as usize] = Some(v);
                    }
                    None => {}
                }
                t.unread(&op);
                for d in dead {
                    let op = t.m.insts[d as usize].op.clone();
                    t.unread(&op);
                }
            }
            t.m.blocks[b].body = std::mem::take(&mut t.body);
        }
        if !changed {
            return false;
        }
        repl.resize(self.insts.len(), None);
        self.substitute(&repl);
        true
    }
}
