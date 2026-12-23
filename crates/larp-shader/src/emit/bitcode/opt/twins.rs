//! Two regions that do the same work on different ways through the program made one.
//!
//! A program that treats a pixel by one of two rules often holds its long part twice: once in
//! the branch of the first rule, once in that of the second, the same instructions on the same
//! or on other inputs. No lane runs both, but a wave whose lanes part there runs one after the
//! other, and the card holds both. Here both ways lead into one copy ([`Module::join_twins`]):
//!
//! - The two regions are the blocks two entries dominate; neither entry leads to the other, each
//!   has one way in, and both lie in the same loops. They are walked side by side
//!   ([`Pairing`]): two blocks are one if every instruction of the one has its like in the other
//!   (the same operation on values already paired, on one value, or on two values from before
//!   the regions, which a join at the entry then picks) and their branches ask the same.
//! - Where the regions differ the copy ends in a branch on the way the lane came, into what is
//!   left of each.
//!
//! Each lane runs the instructions it ran, on the values it ran them on. More lanes run the copy
//! together than ran either region, so nothing in it may depend on which lanes run: a read of a
//! fixed lane stays the read of that lane (one that did not run beside the reader gave no defined
//! value, and may now give its own), the wave's sums, votes and first lanes keep two regions two,
//! as do stores, atomics and barriers, and views or constant rows chosen by a value that
//! differs between the two.

use super::*;

/// The fewest instructions a pairing must save.
const WORTH: usize = 24;
/// The most values a join at the entry may pick.
const PICKED: usize = 12;
/// The most pairs of regions one program has tried in a round, and the most rounds.
const TRIES: usize = 256;
const ROUNDS: usize = 8;

/// Two regions walked side by side: the first's blocks and values, and what each is in the second.
#[derive(Default)]
struct Pairing {
    block: FxHashMap<usize, usize>,
    block_back: FxHashMap<usize, usize>,
    value: FxHashMap<u32, u32>,
    back: FxHashMap<u32, u32>,
    /// Values that may differ between a lane of the first and one of the second.
    differs: FxHashMap<u32, bool>,
    /// Operands (instruction, place) that are two values from before the regions.
    picks: Vec<(u32, usize, V, V)>,
    /// Values of a join (join, place) that are neither one nor both from before the regions: picked
    /// where the way leaves its block.
    mixed: Vec<(u32, usize, V, V)>,
    /// The same as `picks` for the branch of a block.
    branch: Vec<(usize, V, V)>,
}

struct Region<'a> {
    tree: &'a Tree,
    home: &'a [usize],
    effects: &'a [Effect],
    a0: usize,
    b0: usize,
}

impl Region<'_> {
    fn first(&self, b: usize) -> bool {
        dominates(&self.tree.idom, self.a0, b)
    }
    fn second(&self, b: usize) -> bool {
        dominates(&self.tree.idom, self.b0, b)
    }
    fn inside(&self, v: V, entry: usize) -> Option<u32> {
        match v {
            V::Inst(i) if dominates(&self.tree.idom, entry, self.home[i as usize]) => Some(i),
            _ => None,
        }
    }
}

/// What pairing two operands takes.
enum Like {
    Same,
    /// Two joins of paired blocks, not paired yet.
    Joins(u32, u32),
    /// Two values from before the regions.
    Picked,
}

fn operands(op: &Op) -> Vec<V> {
    let mut all = Vec::new();
    for_each_operand(op, |v| all.push(v));
    all
}

/// `op` without its operands.
fn bare(op: &Op) -> Op {
    let mut op = op.clone();
    map_operands(&mut op, |_| V::Const(0));
    op
}

impl Module {
    fn like(&self, r: &Region, p: &Pairing, new: &[(u32, u32)], x: V, y: V) -> Option<Like> {
        let (i, j) = (r.inside(x, r.a0), r.inside(y, r.b0));
        match (i, j) {
            (None, None) if x == y => Some(Like::Same),
            (None, None) => {
                let number = |v: V| {
                    !matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
                        && matches!(self.types[self.type_of(v).0 as usize], TypeDef::Int(1 | 32) | TypeDef::Float)
                };
                (number(x) && number(y) && self.type_of(x) == self.type_of(y)).then_some(Like::Picked)
            }
            (Some(i), Some(j)) => {
                if new.contains(&(i, j)) {
                    return Some(Like::Same);
                }
                if new.iter().any(|n| n.0 == i || n.1 == j) {
                    return None;
                }
                match (p.value.get(&i), p.back.get(&j)) {
                    (Some(&k), _) if k == j => Some(Like::Same),
                    (None, None) => {
                        let joins = matches!(self.insts[i as usize].op, Op::Phi(_))
                            && matches!(self.insts[j as usize].op, Op::Phi(_))
                            && self.insts[i as usize].ty == self.insts[j as usize].ty;
                        let (a, b) = (r.home[i as usize], r.home[j as usize]);
                        (joins && p.block.get(&a) == Some(&b)).then_some(Like::Joins(i, j))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// How far two values are from being made the same way, joins followed `depth` deep: to choose
    /// among joins that could all be the like of one.
    fn unlike(&self, p: &Pairing, v: V, w: V, depth: u32) -> usize {
        if v == w {
            return 0;
        }
        let (V::Inst(i), V::Inst(j)) = (v, w) else { return 1 };
        if let Some(&k) = p.value.get(&i) {
            return usize::from(k != j);
        }
        match (&self.insts[i as usize].op, &self.insts[j as usize].op) {
            (Op::Phi(x), Op::Phi(y)) if x.len() == y.len() => {
                let Some(depth) = depth.checked_sub(1) else { return 0 };
                let pairs = x.iter().enumerate().map(|(k, &(v, from))| {
                    let theirs = p.block.get(&from).and_then(|b| y.iter().find(|e| e.1 == *b)).unwrap_or(&y[k]);
                    self.unlike(p, v, theirs.0, depth)
                });
                pairs.sum()
            }
            (x, y) => usize::from(bare(x) != bare(y)),
        }
    }

    /// The operands of `y` in the order that makes it `x`'s operation, first as it stands.
    fn orders(&self, x: &Op, y: &Op) -> Vec<Vec<V>> {
        let straight = operands(y);
        let mut all = Vec::new();
        if bare(x) == bare(y) {
            all.push(straight.clone());
        }
        let swapped = |k: usize| {
            let mut s = straight.clone();
            s.swap(k, k + 1);
            s
        };
        match (x, y) {
            (Op::Bin(p, ..), Op::Bin(q, ..))
                if p == q && matches!(p, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor) =>
            {
                all.push(swapped(0));
            }
            // (`a < b` is `b > a`: both have the same one form)
            (Op::Cmp(p, ..), Op::Cmp(q, ..)) => {
                let (c, d) = (V::Const(0), V::Const(1));
                if canonical_cmp(*q, c, d) == canonical_cmp(*p, d, c) {
                    all.push(swapped(0));
                }
            }
            (Op::Call(f, a), Op::Call(g, b)) if f == g && a.first() == b.first() => {
                let name = self.funcs[*f as usize].name.as_str();
                let code = a.first().and_then(|&v| self.int_k(v)).map(|k| k.1);
                let turns = name.starts_with("dx.op.binary.") && matches!(code, Some(35..=40))
                    || name.starts_with("dx.op.tertiary.") && matches!(code, Some(46..=49));
                if turns {
                    all.push(swapped(1));
                }
            }
            _ => {}
        }
        all
    }

    /// Whether instruction `i` may have a like at all.
    fn may_pair(&self, r: &Region, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
            Op::Call(f, _) => match r.effects[*f as usize] {
                Effect::Pure | Effect::Reads => true,
                Effect::Lanes => {
                    let name = self.funcs[*f as usize].name.as_str();
                    ["dx.op.waveGetLaneIndex", "dx.op.waveReadLaneAt.", "dx.op.quadReadLaneAt.", "dx.op.quadOp."]
                        .iter()
                        .any(|n| name.starts_with(n))
                }
                Effect::Writes => false,
            },
            _ => true,
        }
    }

    /// Whether blocks `a` and `b` are one; if so they and their values are paired in `p`.
    fn pair_blocks(&self, r: &Region, p: &mut Pairing, a: usize, b: usize) -> bool {
        let (x, y) = (&self.blocks[a], &self.blocks[b]);
        if x.body.len() != y.body.len() || self.whole_quad.contains(&a) != self.whole_quad.contains(&b) {
            return false;
        }
        // (its own joins may pair)
        p.block.insert(a, b);
        p.block_back.insert(b, a);
        let mut new: Vec<(u32, u32)> = Vec::new();
        let picks = p.picks.len();
        let fits = self.pair_bodies(r, p, a, b, &mut new);
        if !fits {
            p.block.remove(&a);
            p.block_back.remove(&b);
            for (i, j) in new {
                p.value.remove(&i);
                p.back.remove(&j);
                p.differs.remove(&i);
            }
            p.picks.truncate(picks);
        }
        fits
    }

    /// [`Self::pair_blocks`] for what blocks `a` and `b` hold; what it pairs is in `new` too.
    fn pair_bodies(&self, r: &Region, p: &mut Pairing, a: usize, b: usize, new: &mut Vec<(u32, u32)>) -> bool {
        let (x, y) = (&self.blocks[a], &self.blocks[b]);
        let pair = |p: &mut Pairing, new: &mut Vec<(u32, u32)>, i: u32, j: u32, differs: bool| {
            p.value.insert(i, j);
            p.back.insert(j, i);
            p.differs.insert(i, differs);
            new.push((i, j));
        };
        let mut left: Vec<u32> = y.body.clone();
        for &i in &x.body {
            let inst = &self.insts[i as usize];
            let op = &inst.op;
            if !self.may_pair(r, i) {
                return false;
            }
            let mine = operands(op);
            let mut best: Option<(usize, usize, Vec<(u32, u32)>, Vec<(u32, usize, V, V)>)> = None;
            for (at, &j) in left.iter().enumerate() {
                let other = &self.insts[j as usize];
                if inst.ty != other.ty || std::mem::discriminant(op) != std::mem::discriminant(&other.op) {
                    continue;
                }
                for theirs in self.orders(op, &other.op) {
                    let (mut joins, mut pick) = (Vec::new(), Vec::new());
                    let like = mine.iter().zip(&theirs).enumerate().all(|(k, (&v, &w))| {
                        match self.like(r, p, &joins, v, w) {
                            Some(Like::Same) => {}
                            Some(Like::Joins(v, w)) => joins.push((v, w)),
                            Some(Like::Picked) => pick.push((i, k, v, w)),
                            None => return false,
                        }
                        true
                    });
                    if !like || !pick.is_empty() && !self.may_pick(op, &pick) {
                        continue;
                    }
                    // The fewest new facts first, and of joins those made of the like.
                    let far: usize = joins.iter().map(|&(v, w)| self.unlike(p, V::Inst(v), V::Inst(w), 4)).sum();
                    let cost = (pick.len() * 4 + joins.len()) * 64 + far.min(63);
                    if best.as_ref().is_none_or(|b| cost < b.0) {
                        best = Some((cost, at, joins, pick));
                    }
                }
                if best.as_ref().is_some_and(|b| b.0 == 0) {
                    break;
                }
            }
            let Some((_, at, joins, pick)) = best else { return false };
            for (i, j) in joins {
                pair(p, new, i, j, true);
            }
            let differs = !pick.is_empty()
                || mine.iter().any(|v| matches!(v, V::Inst(v) if p.differs.get(v).copied().unwrap_or(false)));
            if differs && !self.may_differ(op) {
                return false;
            }
            pair(p, new, i, left.remove(at), differs);
            p.picks.extend(pick);
        }
        match (x.term, y.term) {
            (Some(Term::Br(_)), Some(Term::Br(_))) | (Some(Term::Ret), Some(Term::Ret)) => true,
            (Some(Term::CondBr(c, t, f)), Some(Term::CondBr(d, u, g))) if t != f && u != g => {
                match self.like(r, p, &[], c, d) {
                    Some(Like::Same) => {}
                    Some(Like::Joins(c, d)) => pair(p, new, c, d, true),
                    Some(Like::Picked) => p.branch.push((a, c, d)),
                    None => return false,
                }
                true
            }
            _ => false,
        }
    }

    /// Whether the operands `pick` of `op` may come from a join.
    fn may_pick(&self, op: &Op, pick: &[(u32, usize, V, V)]) -> bool {
        match op {
            Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..) => true,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                let arithmetic = ["dx.op.unary.", "dx.op.binary.", "dx.op.tertiary."].iter().any(|n| name.starts_with(n));
                // (the operation's own number, and whatever else has to be a constant)
                pick.iter().all(|&(_, k, v, w)| k > 0 && (arithmetic || !matches!((v, w), (V::Const(_), _) | (_, V::Const(_)))))
            }
            _ => false,
        }
    }

    /// Whether `op` may read a value that is one thing for the first region's lanes and another
    /// for the second's: not to choose a view or a row of constants.
    fn may_differ(&self, op: &Op) -> bool {
        match op {
            Op::Gep(..) | Op::Load(_) => true,
            Op::Call(f, _) => {
                let name = self.funcs[*f as usize].name.as_str();
                !["dx.op.createHandle", "dx.op.annotateHandle", "dx.op.cbufferLoad"].iter().any(|n| name.starts_with(n))
            }
            _ => true,
        }
    }

    /// The regions of `a0` and `b0` side by side, as far as they are alike.
    fn pair_regions(&self, r: &Region, number: &[usize]) -> Option<Pairing> {
        let mut p = Pairing::default();
        let mut open = vec![(r.a0, r.b0)];
        let mut tried: Vec<(usize, usize)> = Vec::new();
        while !open.is_empty() {
            // The next in the program's order: what a block reads is paired before it.
            let at = (0..open.len()).min_by_key(|&k| number[open[k].0])?;
            let (a, b) = open.swap_remove(at);
            if tried.contains(&(a, b)) || p.block.contains_key(&a) || p.block_back.contains_key(&b) {
                continue;
            }
            tried.push((a, b));
            if !self.pair_blocks(r, &mut p, a, b) {
                continue;
            }
            for (&s, &t) in successors(self.blocks[a].term).iter().zip(successors(self.blocks[b].term).iter()) {
                if r.first(s) && r.second(t) {
                    open.push((s, t));
                }
            }
        }
        if p.block.is_empty() {
            return None;
        }
        // The joins that were taken to be one take one value on each way they share.
        let mut check: Vec<(u32, u32)> =
            p.value.iter().map(|(&i, &j)| (i, j)).filter(|x| matches!(self.insts[x.0 as usize].op, Op::Phi(_))).collect();
        check.sort_unstable();
        while let Some((i, j)) = check.pop() {
            let (Op::Phi(x), Op::Phi(y)) = (&self.insts[i as usize].op, &self.insts[j as usize].op) else { return None };
            for (k, &(v, from)) in x.iter().enumerate() {
                let Some(&their) = p.block.get(&from) else { continue };
                if !self.edge_shared(&p, from, r.home[i as usize]) {
                    continue;
                }
                let w = y.iter().find(|e| e.1 == their)?.0;
                match self.like(r, &p, &[], v, w) {
                    Some(Like::Same) => {}
                    Some(Like::Joins(v, w)) => {
                        p.value.insert(v, w);
                        p.back.insert(w, v);
                        p.differs.insert(v, true);
                        check.push((v, w));
                    }
                    Some(Like::Picked) => p.picks.push((i, k, v, w)),
                    None if self.joinable(self.insts[i as usize].ty) => p.mixed.push((i, k, v, w)),
                    None => return None,
                }
            }
        }
        Some(p)
    }

    /// Whether the way from paired block `a` to `to` leads to the pair of `to` in the second region.
    fn edge_shared(&self, p: &Pairing, a: usize, to: usize) -> bool {
        let Some(&b) = p.block.get(&a) else { return false };
        successors(self.blocks[a].term)
            .iter()
            .zip(successors(self.blocks[b].term).iter())
            .any(|(&s, t)| s == to && p.block.get(&s) == Some(t))
    }

    /// The best pair of regions of the program, if one is worth it.
    fn find_twins(&self, tree: &Tree, home: &[usize], effects: &[Effect], number: &[usize]) -> Option<(usize, usize, Pairing)> {
        // Entries by what they hold.
        let mut alike: Vec<(u64, usize)> = Vec::new();
        for &b in &tree.order {
            let blk = &self.blocks[b];
            if b == 0 || tree.preds[b].len() != 1 || blk.body.len() < 4 || !blk.phis.is_empty() {
                continue;
            }
            let mut sum = blk.body.len() as u64;
            for &i in &blk.body {
                let mut h = FxHasher::default();
                let inst = &self.insts[i as usize];
                inst.ty.hash(&mut h);
                std::mem::discriminant(&inst.op).hash(&mut h);
                match &inst.op {
                    Op::Bin(o, ..) => o.hash(&mut h),
                    Op::Call(f, _) => f.hash(&mut h),
                    Op::Extract(_, k) => k.hash(&mut h),
                    _ => {}
                }
                sum = sum.wrapping_add(h.finish());
            }
            alike.push((sum, b));
        }
        let loops = self.loops(tree);
        let mut best: Option<(usize, usize, usize, Pairing)> = None;
        let mut tries = 0;
        for (n, &(sum, a)) in alike.iter().enumerate() {
            for &(_, b) in alike[n + 1..].iter().filter(|x| x.0 == sum) {
                if best.as_ref().is_some_and(|x| x.3.block.contains_key(&a)) || tries == TRIES {
                    break;
                }
                if loops.iter().any(|(_, l)| l[a] != l[b]) || self.leads_to(a, b) || self.leads_to(b, a) {
                    continue;
                }
                tries += 1;
                let r = Region { tree, home, effects, a0: a, b0: b };
                let Some(p) = self.pair_regions(&r, number) else { continue };
                // Blocks that are one lie in loops that are one.
                let around = |b: usize| loops.iter().filter(move |(_, l)| l[b]).map(|x| x.0);
                let nested = p.block.iter().all(|(&a, &b)| {
                    let ours: Vec<usize> = around(a).map(|h| p.block.get(&h).copied().unwrap_or(h)).collect();
                    ours.len() == around(b).count() && around(b).all(|h| ours.contains(&h))
                });
                if !nested || self.strands_a_view(&r) {
                    continue;
                }
                let saved: usize = p.block.keys().map(|&a| self.blocks[a].body.len()).sum();
                let mut picked: Vec<(V, V)> = p.picks.iter().map(|x| (x.2, x.3)).chain(p.branch.iter().map(|x| (x.1, x.2))).collect();
                picked.sort_unstable();
                picked.dedup();
                let saved = saved.saturating_sub(2 * (picked.len() + p.mixed.len()));
                if picked.len() <= PICKED && saved >= WORTH && best.as_ref().is_none_or(|x| saved > x.0) {
                    best = Some((saved, a, b, p));
                }
            }
        }
        best.map(|(_, a, b, p)| (a, b, p))
    }

    fn leads_to(&self, from: usize, to: usize) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if s == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[s], true) {
                    stack.push(s);
                }
            }
        }
        false
    }

    pub(super) fn join_twins(&mut self) -> bool {
        let mut changed = false;
        for _ in 0..ROUNDS {
            self.drop_dead_insts();
            let tree = self.dominator_tree();
            let mut number = vec![usize::MAX; self.blocks.len()];
            tree.order.iter().enumerate().for_each(|(k, &b)| number[b] = k);
            let mut home = vec![usize::MAX; self.insts.len()];
            for &b in &tree.order {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    home[i as usize] = b;
                }
            }
            let effects = self.effects();
            let Some((a0, b0, p)) = self.find_twins(&tree, &home, &effects, &number) else { break };
            self.join_pair(&Region { tree: &tree, home: &home, effects: &effects, a0, b0 }, &p);
            changed = true;
        }
        changed
    }

    fn join_pair(&mut self, r: &Region, p: &Pairing) {
        let (a0, b0) = (r.a0, r.b0);
        let pa = r.tree.preds[a0][0];
        let old_pb = r.tree.preds[b0][0];
        // The second way in, a block of its own where both branch from one.
        let pb = if pa == old_pb {
            let e = self.new_block();
            self.blocks[e].term = Some(Term::Br(b0));
            e
        } else {
            old_pb
        };
        let to_first = |t: Option<Term>, from: usize, to: usize| {
            t.map(|t| match t {
                Term::Br(b) => Term::Br(if b == from { to } else { b }),
                Term::CondBr(c, x, y) => Term::CondBr(c, if x == from { to } else { x }, if y == from { to } else { y }),
                Term::Ret => Term::Ret,
            })
        };
        if pb != old_pb {
            self.blocks[old_pb].term = to_first(self.blocks[old_pb].term, b0, pb);
        }
        self.blocks[pb].term = to_first(self.blocks[pb].term, b0, a0);
        let mut meet = pa;
        while !dominates(&r.tree.idom, meet, old_pb) {
            meet = r.tree.idom[meet];
        }

        let (yes, no) = (self.bool(true), self.bool(false));
        let mut joins: FxHashMap<(V, V), V> = FxHashMap::default();
        let bit = self.int(1);
        let flag = self.phi(a0, bit);
        self.set_phi(flag, vec![(yes, pa), (no, pb)]);
        let mut pick = |m: &mut Self, x: V, y: V| {
            *joins.entry((x, y)).or_insert_with(|| {
                let ty = m.type_of(x);
                let q = m.phi(a0, ty);
                m.set_phi(q, vec![(x, pa), (y, pb)]);
                q
            })
        };

        // Values from before the regions that only one way in has.
        let in_a: Vec<usize> = r.tree.order.iter().copied().filter(|&b| r.first(b)).collect();
        let in_b: Vec<usize> = r.tree.order.iter().copied().filter(|&b| r.second(b)).collect();
        for (blocks, entry, first) in [(&in_a, a0, true), (&in_b, b0, false)] {
            let mut own = |m: &mut Self, v: V| match v {
                V::Inst(i)
                    if (i as usize) < r.home.len()
                        && r.inside(v, entry).is_none()
                        && r.home[i as usize] != usize::MAX
                        && !dominates(&r.tree.idom, r.home[i as usize], meet) =>
                {
                    let ty = m.type_of(v);
                    let none = m.undef(ty);
                    if first { pick(m, v, none) } else { pick(m, none, v) }
                }
                _ => v,
            };
            for &b in blocks {
                for i in self.blocks[b].body.clone() {
                    let mut op = self.insts[i as usize].op.clone();
                    map_operands(&mut op, |v| own(self, v));
                    self.insts[i as usize].op = op;
                }
                if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                    let c = own(self, c);
                    self.blocks[b].term = Some(Term::CondBr(c, t, f));
                }
                for &s in successors(self.blocks[b].term).iter() {
                    for q in self.blocks[s].phis.clone() {
                        if let Op::Phi(mut inc) = self.insts[q as usize].op.clone() {
                            for x in inc.iter_mut().filter(|x| x.1 == b) {
                                x.0 = own(self, x.0);
                            }
                            self.insts[q as usize].op = Op::Phi(inc);
                        }
                    }
                }
            }
        }

        // Operands that are one value or another.
        for &(i, k, x, y) in &p.picks {
            if matches!(self.insts[i as usize].op, Op::Phi(_)) {
                continue;
            }
            let q = pick(self, x, y);
            let mut at = 0;
            let mut op = self.insts[i as usize].op.clone();
            map_operands(&mut op, |v| {
                at += 1;
                if at == k + 1 { q } else { v }
            });
            self.insts[i as usize].op = op;
        }
        for &(b, x, y) in &p.branch {
            let q = pick(self, x, y);
            if let Some(Term::CondBr(_, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(q, t, f));
            }
        }

        // The ways on from each pair: shared, to one place outside, or parting.
        let mut pairs: Vec<(usize, usize)> = p.block.iter().map(|(&a, &b)| (a, b)).collect();
        pairs.sort_unstable();
        // (from the first's block, from the second's, to: the first's, the second's; through)
        let mut parted: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut outside: Vec<(usize, usize, usize)> = Vec::new();
        for &(a, b) in &pairs {
            let (x, y) = (successors(self.blocks[a].term), successors(self.blocks[b].term));
            let ways: Vec<(usize, usize)> = x.iter().copied().zip(y.iter().copied()).collect();
            let mut through = Vec::new();
            for (s, t) in ways {
                if p.block.get(&s) == Some(&t) {
                    through.push(s);
                } else if s == t {
                    outside.push((a, b, s));
                    through.push(s);
                } else {
                    let d = self.new_block();
                    self.blocks[d].term = Some(Term::CondBr(flag, s, t));
                    parted.push((a, b, s, t, d));
                    through.push(d);
                }
            }
            self.blocks[a].term = Some(match (self.blocks[a].term, &through[..]) {
                (Some(Term::Br(_)), &[s]) => Term::Br(s),
                (Some(Term::CondBr(c, ..)), &[s, t]) => Term::CondBr(c, s, t),
                (t, _) => t.unwrap_or(Term::Ret),
            });
        }

        // The joins behind those ways. First the paired blocks' own.
        for &(a, b) in &pairs {
            if a == a0 {
                continue;
            }
            let (ours, theirs) = (self.blocks[a].phis.clone(), self.blocks[b].phis.clone());
            // A way in by its new name: `None` where the second's is the first's.
            let name = |from: usize, second: bool| -> Option<usize> {
                if let Some(d) =
                    parted.iter().find(|d| if second { d.1 == from && d.3 == b } else { d.0 == from && d.2 == a })
                {
                    return Some(d.4);
                }
                if second && p.block_back.contains_key(&from) { None } else { Some(from) }
            };
            let of = |m: &Self, q: u32| match &m.insts[q as usize].op {
                Op::Phi(inc) => inc.clone(),
                _ => Vec::new(),
            };
            let first_ways: Vec<usize> = ours.first().map(|&q| of(self, q)).unwrap_or_default().iter().map(|x| x.1).collect();
            let ways_a: Vec<usize> = if first_ways.is_empty() { r.tree.preds[a].clone() } else { first_ways };
            let ways_b: Vec<usize> = r.tree.preds[b].clone();
            for &q in &ours {
                let mut inc: Vec<(V, usize)> = Vec::new();
                for (k, (mut v, from)) in of(self, q).into_iter().enumerate() {
                    if let Some(x) = p.picks.iter().find(|x| x.0 == q && x.1 == k) {
                        v = pick(self, x.2, x.3);
                    } else if let Some(&(.., w)) = p.mixed.iter().find(|x| x.0 == q && x.1 == k) {
                        // (no value at all is whatever the other is)
                        let none = |m: &Self, v: V| matches!(v, V::Const(c) if matches!(m.consts[c as usize].1, Const::Undef));
                        v = if none(self, v) {
                            w
                        } else if none(self, w) {
                            v
                        } else {
                            self.select(from, flag, v, w)
                        };
                    }
                    inc.extend(name(from, false).map(|n| (v, n)));
                }
                let twin = p.value.get(&q).map(|&t| of(self, t));
                for &from in &ways_b {
                    if let Some(n) = name(from, true) {
                        let ty = self.insts[q as usize].ty;
                        let v = match &twin {
                            Some(t) => t.iter().find(|x| x.1 == from).map(|x| x.0),
                            None => None,
                        };
                        let v = v.unwrap_or_else(|| self.undef(ty));
                        inc.push((v, n));
                    }
                }
                self.insts[q as usize].op = Op::Phi(inc);
            }
            // The second's joins without a like stand beside them.
            for &q in theirs.iter().filter(|q| !p.back.contains_key(q)) {
                let ty = self.insts[q as usize].ty;
                let mut inc: Vec<(V, usize)> = of(self, q)
                    .into_iter()
                    .map(|(v, from)| {
                        (v, name(from, true).unwrap_or_else(|| p.block_back[&from]))
                    })
                    .collect();
                for &from in &ways_a {
                    if let Some(n) = name(from, false)
                        && !inc.iter().any(|x| x.1 == n)
                    {
                        let none = self.undef(ty);
                        inc.push((none, n));
                    }
                }
                self.insts[q as usize].op = Op::Phi(inc);
                self.blocks[a].phis.push(q);
            }
        }
        // Then those of blocks that are not paired, inside the regions or behind them.
        for &(a, b, s, t, d) in &parted {
            for (from, to) in [(a, s), (b, t)] {
                if p.block.contains_key(&to) || p.block_back.contains_key(&to) {
                    continue;
                }
                for q in self.blocks[to].phis.clone() {
                    if let Op::Phi(inc) = &mut self.insts[q as usize].op {
                        inc.iter_mut().filter(|x| x.1 == from).for_each(|x| x.1 = d);
                    }
                }
            }
        }
        let back = |v: V| match v {
            V::Inst(j) => p.back.get(&j).map_or(v, |&i| V::Inst(i)),
            _ => v,
        };
        for &(a, b, s) in &outside {
            for q in self.blocks[s].phis.clone() {
                let Op::Phi(mut inc) = self.insts[q as usize].op.clone() else { continue };
                let theirs = inc.iter().find(|x| x.1 == b).map(|x| back(x.0));
                let ours = inc.iter().find(|x| x.1 == a).map(|x| x.0);
                if let (Some(x), Some(y)) = (ours, theirs) {
                    let v = if x == y { x } else { self.select(a, flag, x, y) };
                    inc.retain(|x| x.1 != b);
                    inc.iter_mut().filter(|x| x.1 == a).for_each(|e| e.0 = v);
                    self.insts[q as usize].op = Op::Phi(inc);
                }
            }
        }

        // What is left of the second region goes back into the one copy.
        let kept = |b: usize| p.block_back.get(&b).copied().unwrap_or(b);
        for b in &mut self.blocks {
            b.term = b.term.map(|t| match t {
                Term::Br(s) => Term::Br(kept(s)),
                Term::CondBr(c, s, t) => Term::CondBr(c, kept(s), kept(t)),
                Term::Ret => Term::Ret,
            });
        }
        for &(_, b) in &pairs {
            self.blocks[b] = crate::emit::bitcode::Block { term: Some(Term::Ret), ..Default::default() };
        }
        let mut repl = vec![None; self.insts.len()];
        for (&j, &i) in &p.back {
            repl[j as usize] = Some(V::Inst(i));
        }
        self.substitute(&repl);
        self.mend();
    }

    fn joinable(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double)
    }

    /// Whether the one copy would have to join a value that cannot be joined (a view, a read's
    /// four words, a place in memory): one that only one of the ways in has, read in or behind
    /// the regions.
    fn strands_a_view(&self, r: &Region) -> bool {
        let idom = &r.tree.idom;
        let (pa, pb) = (r.tree.preds[r.a0][0], r.tree.preds[r.b0][0]);
        let mut behind = vec![false; self.blocks.len()];
        let mut stack = vec![r.a0, r.b0];
        while let Some(b) = stack.pop() {
            if !std::mem::replace(&mut behind[b], true) {
                stack.extend(successors(self.blocks[b].term).iter());
            }
        }
        let stranded = |v: V, at: usize| {
            let V::Inst(i) = v else { return false };
            let home = r.home[i as usize];
            let one_way = dominates(idom, home, pa) != dominates(idom, home, pb);
            home != at && one_way && !self.joinable(self.insts[i as usize].ty)
        };
        r.tree.order.iter().filter(|&&b| behind[b]).any(|&b| {
            self.blocks[b].body.iter().any(|&i| {
                let mut found = false;
                for_each_operand(&self.insts[i as usize].op, |v| found |= stranded(v, b));
                found
            })
        })
    }

    /// Joins for values read where not every way has passed them any more: a lane that comes the
    /// other way does not read them.
    fn mend(&mut self) {
        let tree = self.dominator_tree();
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let mut met: FxHashMap<(u32, usize), V> = FxHashMap::default();
        let mut open: Vec<(u32, usize, u32)> = Vec::new();
        for &b in &tree.order {
            let list: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in list {
                let mut op = std::mem::replace(&mut self.insts[i as usize].op, Op::Phi(Vec::new()));
                if let Op::Phi(inc) = &mut op {
                    for (v, from) in inc.iter_mut() {
                        *v = self.value_at(*v, *from, &tree, &home, &mut met, &mut open);
                    }
                } else {
                    map_operands(&mut op, |v| self.value_at(v, b, &tree, &home, &mut met, &mut open));
                }
                self.insts[i as usize].op = op;
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = self.value_at(c, b, &tree, &home, &mut met, &mut open);
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
        }
        while let Some((v, b, q)) = open.pop() {
            let inc = tree.preds[b]
                .iter()
                .map(|&from| (self.value_at(V::Inst(v), from, &tree, &home, &mut met, &mut open), from))
                .collect();
            self.insts[q as usize].op = Op::Phi(inc);
        }
    }

    /// `v` at the end of `b`, by joins ([`Self::mend`]) where its own block is not above `b`.
    fn value_at(
        &mut self,
        v: V,
        mut b: usize,
        tree: &Tree,
        home: &[usize],
        met: &mut FxHashMap<(u32, usize), V>,
        open: &mut Vec<(u32, usize, u32)>,
    ) -> V {
        let V::Inst(i) = v else { return v };
        let Some(&at) = home.get(i as usize).filter(|&&at| at != usize::MAX) else { return v };
        loop {
            if dominates(&tree.idom, at, b) {
                return v;
            }
            if let Some(&q) = met.get(&(i, b)) {
                return q;
            }
            let ty = self.insts[i as usize].ty;
            match tree.preds[b][..] {
                [] => return self.undef(ty),
                [one] => b = one,
                _ => {
                    let q = self.phi(b, ty);
                    let V::Inst(j) = q else { unreachable!() };
                    met.insert((i, b), q);
                    open.push((i, b, j));
                    return q;
                }
            }
        }
    }
}
