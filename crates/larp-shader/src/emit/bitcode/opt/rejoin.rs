//! Two branches in a row on what one condition decides become one.
//!
//! The console runs `if (c) { A } else { B }` as "mask on, A, mask flipped, B, mask back", and what
//! is made of it branches on `c`, joins, and branches on `c` again. The join holds a phi for every
//! register either side changed, most of them values the other side never reads, and every lane
//! takes a branch whose answer it had. Where the first branch's side decides the second branch,
//! the join goes: each side goes on to where it was going, and only a value read behind both is
//! joined, there.
//!
//! Exact: each lane runs the same instructions in the same order with the same values. The join
//! may hold only arithmetic that can be done before the first branch, which every lane that
//! reaches it runs either way. Not where a block between the join and the one where all ways on from
//! it meet again reads other lanes or waits for them: there the lanes of the two sides would no
//! longer be together. From the meeting block on the same lanes are. (A read of
//! one named lane, or of the lane's own number, does not ask which others run beside it.) Nor
//! across a loop's edge.

use super::*;

/// The most instructions moved from the join to before the first branch.
const MOVED: usize = 8;
/// The most joins taken out of one program.
const JOINS: usize = 256;

struct Split {
    head: usize,
    join: usize,
    /// The blocks before the join, by the side of the first branch they are on.
    ways: [Vec<usize>; 2],
    /// Where each side goes on to: known, or still to be asked.
    to: [Option<usize>; 2],
}

impl Module {
    fn side_facts(&self, v: V, holds: bool, facts: &mut Vec<(V, bool)>) {
        facts.push((v, holds));
        let V::Inst(i) = v else { return };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.side_facts(a, true, facts);
                self.side_facts(b, true, facts);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.side_facts(a, false, facts);
                self.side_facts(b, false, facts);
            }
            _ => {
                if let Some(x) = self.is_i1_not(v) {
                    self.side_facts(x, !holds, facts);
                }
            }
        }
    }

    /// What `v` is where `facts` hold, if they tell.
    fn told(&self, v: V, facts: &[(V, bool)], depth: u32) -> Option<bool> {
        if let Some((1, k)) = self.int_k(v) {
            return Some(k != 0);
        }
        if let Some(f) = facts.iter().find(|f| f.0 == v) {
            return Some(f.1);
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return None };
        if let Some(x) = self.is_i1_not(v) {
            return self.told(x, facts, depth).map(|k| !k);
        }
        match self.insts[i as usize].op {
            Op::Bin(op @ (Bin::And | Bin::Or), a, b) => {
                let decides = op == Bin::Or;
                match (self.told(a, facts, depth), self.told(b, facts, depth)) {
                    (Some(k), _) | (_, Some(k)) if k == decides => Some(k),
                    (Some(_), Some(_)) => Some(!decides),
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) => facts.iter().find_map(|&(w, holds)| {
                let V::Inst(j) = w else { return None };
                let Op::Cmp(q, x, y) = self.insts[j as usize].op else { return None };
                let asked = canonical_cmp(p, a, b);
                if canonical_cmp(q, x, y) == asked {
                    return Some(holds);
                }
                if canonical_cmp(opposite(q), x, y) == asked {
                    return Some(!holds);
                }
                // `x` is one number, so it is no other.
                let other = matches!((self.int_k(b), self.int_k(y)), (Some(m), Some(n)) if m != n);
                let equal = q == pred::EQ && holds || q == pred::NE && !holds;
                (a == x && other && equal && matches!(p, pred::EQ | pred::NE)).then_some(p == pred::NE)
            }),
            _ => None,
        }
    }

    fn split_at(&self, join: usize, tree: &Tree, effects: &[Effect], loops: &[(usize, Vec<bool>)], home: &[usize], number: &[usize]) -> Option<Split> {
        let Some(Term::CondBr(c, t, f)) = self.blocks[join].term else { return None };
        let preds = &tree.preds[join];
        if join == 0 || t == f || preds.len() < 2 || self.blocks[join].body.len() > MOVED {
            return None;
        }
        let under = |a: usize, b: usize| dominates(&tree.idom, a, b);
        if under(t, join) || under(f, join) || preds.iter().any(|&p| under(join, p)) {
            return None;
        }
        let head = tree.idom[join];
        let Some(Term::CondBr(first, yes, no)) = self.blocks[head].term else { return None };
        if yes == no || loops.iter().any(|(_, l)| [join, t, f].iter().any(|&b| l[b] != l[head])) {
            return None;
        }
        for &i in &self.blocks[join].body {
            let mut there = self.class(effects, i) == Effect::Pure && self.speculable(effects, i);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(j) = v {
                    let at = home[j as usize];
                    there &= at != usize::MAX && (under(at, head) || at == join && !matches!(self.insts[j as usize].op, Op::Phi(_)));
                }
            });
            if !there {
                return None;
            }
        }
        let mut ways = [Vec::new(), Vec::new()];
        for &p in preds {
            let side = [yes, no].iter().position(|&s| if p == head { s == join } else { tree.preds[s] == [head] && under(s, p) })?;
            ways[side].push(p);
        }
        let mut to = [None, None];
        for (side, holds) in [(0, true), (1, false)] {
            let mut facts = Vec::new();
            self.side_facts(first, holds, &mut facts);
            let of = |p: usize| match c {
                V::Inst(i) if self.blocks[join].phis.contains(&i) => {
                    let Op::Phi(inc) = &self.insts[i as usize].op else { return None };
                    self.told(inc.iter().find(|x| x.1 == p)?.0, &facts, 4)
                }
                _ => self.told(c, &facts, 4),
            };
            let k = of(*ways[side].first()?);
            if ways[side].iter().all(|&p| of(p) == k) {
                to[side] = k.map(|k| if k { t } else { f });
            }
        }
        match to {
            [None, None] => return None,
            // A side that skips what the other still asks for: only past it, to where both meet.
            [Some(k), None] | [None, Some(k)] if tree.idom[k] != join || tree.preds[k].len() < 2 => return None,
            _ => {}
        }
        // What runs before the sides meet again must not look at other lanes.
        let quad = self.quad_funcs();
        let lanes = |&i: &u32| match &self.insts[i as usize].op {
            Op::Call(f, args) => {
                let name = &self.funcs[*f as usize].name;
                let slope = name.starts_with("dx.op.unary.") && matches!(self.int_k(args[0]), Some((_, 83..=86)));
                let named = lanes::fixed_lane_read(name) || name == "dx.op.waveGetLaneIndex";
                let lanes = quad[*f as usize] || effects[*f as usize] == Effect::Lanes;
                slope || lanes && !named || name.starts_with("dx.op.barrier")
            }
            _ => false,
        };
        // In the order of `order` the one block left to visit is the one every way passes. (A way
        // that ends leaves none.)
        let mut ends = false;
        let mut left = std::collections::BTreeSet::from([number[join]]);
        while let Some(k) = left.pop_first() {
            let b = tree.order[k];
            if b != join && left.is_empty() && !ends {
                break;
            }
            if self.blocks[b].body.iter().any(lanes) {
                return None;
            }
            let next = successors(self.blocks[b].term);
            ends |= next.is_empty();
            left.extend(next.iter().map(|&s| number[s]).filter(|&n| n > k));
        }
        Some(Split { head, join, ways, to })
    }

    fn split(&mut self, s: Split) {
        let j = s.join;
        let Some(Term::CondBr(c, t, f)) = self.blocks[j].term else { return };
        let mut moved = std::mem::take(&mut self.blocks[j].body);
        self.blocks[s.head].body.append(&mut moved);
        let phis = std::mem::take(&mut self.blocks[j].phis);
        self.blocks[j].term = Some(Term::Ret);
        let sides = [self.new_block(), self.new_block()];
        if self.whole_quad.contains(&j) {
            self.whole_quad.extend(sides);
        }
        // Each join's value on each side.
        let mut on: FxHashMap<u32, [V; 2]> = FxHashMap::default();
        for &p in &phis {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else { continue };
            let ty = self.insts[p as usize].ty;
            let mut v = [V::Inst(p); 2];
            for k in 0..2 {
                let inc: Vec<_> = inc.iter().copied().filter(|x| s.ways[k].contains(&x.1)).collect();
                v[k] = if inc.iter().all(|x| x.0 == inc[0].0) {
                    inc[0].0
                } else {
                    let q = self.phi(sides[k], ty);
                    self.set_phi(q, inc);
                    q
                };
            }
            on.insert(p, v);
        }
        let side = |v: V, k: usize| match v {
            V::Inst(i) => on.get(&i).map_or(v, |x| x[k]),
            _ => v,
        };
        for k in 0..2 {
            self.blocks[sides[k]].term = Some(match s.to[k] {
                Some(to) => Term::Br(to),
                None => Term::CondBr(side(c, k), t, f),
            });
            for &p in &s.ways[k] {
                let to = |b: usize| if b == j { sides[k] } else { b };
                self.blocks[p].term = self.blocks[p].term.map(|x| match x {
                    Term::Br(b) => Term::Br(to(b)),
                    Term::CondBr(c, a, b) => Term::CondBr(c, to(a), to(b)),
                    Term::Ret => Term::Ret,
                });
            }
        }
        for to in [t, f] {
            for p in self.blocks[to].phis.clone() {
                let Op::Phi(inc) = &mut self.insts[p as usize].op else { continue };
                let Some(at) = inc.iter().position(|x| x.1 == j) else { continue };
                let (v, _) = inc.swap_remove(at);
                for k in 0..2 {
                    if s.to[k].is_none_or(|x| x == to) {
                        inc.push((side(v, k), sides[k]));
                    }
                }
            }
        }

        // What still reads the join's values does so behind it: the side's, or a join of both
        // where the sides meet.
        let reached = self.reached();
        let preds = self.reached_preds(&reached);
        let mut met: FxHashMap<(u32, usize), V> = FxHashMap::default();
        let mut open: Vec<(u32, usize, u32)> = Vec::new();
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            let list: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in list {
                let mut op = std::mem::replace(&mut self.insts[i as usize].op, Op::Phi(Vec::new()));
                if let Op::Phi(inc) = &mut op {
                    for (v, from) in inc.iter_mut() {
                        *v = self.behind(*v, *from, &on, sides, &preds, &mut met, &mut open);
                    }
                } else {
                    map_operands(&mut op, |v| self.behind(v, b, &on, sides, &preds, &mut met, &mut open));
                }
                self.insts[i as usize].op = op;
            }
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = self.behind(c, b, &on, sides, &preds, &mut met, &mut open);
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
        }
        while let Some((p, b, q)) = open.pop() {
            let inc = preds[b].iter().map(|&from| (self.behind(V::Inst(p), from, &on, sides, &preds, &mut met, &mut open), from)).collect();
            self.insts[q as usize].op = Op::Phi(inc);
        }
    }

    /// The value at the end of `b` of `v`, if it is one of the join's that went.
    #[allow(clippy::too_many_arguments)]
    fn behind(
        &mut self,
        v: V,
        mut b: usize,
        on: &FxHashMap<u32, [V; 2]>,
        sides: [usize; 2],
        preds: &[Vec<usize>],
        met: &mut FxHashMap<(u32, usize), V>,
        open: &mut Vec<(u32, usize, u32)>,
    ) -> V {
        let V::Inst(p) = v else { return v };
        let Some(values) = on.get(&p) else { return v };
        loop {
            if let Some(k) = sides.iter().position(|&s| s == b) {
                return values[k];
            }
            if let Some(&q) = met.get(&(p, b)) {
                return q;
            }
            if let [one] = preds[b][..] {
                b = one;
                continue;
            }
            let ty = self.insts[p as usize].ty;
            let q = self.phi(b, ty);
            let V::Inst(i) = q else { unreachable!() };
            met.insert((p, b), q);
            open.push((p, b, i));
            return q;
        }
    }

    pub(super) fn rejoin(&mut self) -> bool {
        let mut changed = false;
        for _ in 0..JOINS {
            let shape = |b: &crate::emit::bitcode::Block| matches!(b.term, Some(Term::CondBr(..))) && b.body.len() <= MOVED && !b.phis.is_empty();
            if !self.blocks.iter().any(shape) {
                break;
            }
            let tree = self.dominator_tree();
            let effects = self.effects();
            let loops = self.loops(&tree);
            let mut home = vec![usize::MAX; self.insts.len()];
            let mut number = vec![usize::MAX; self.blocks.len()];
            for (k, &b) in tree.order.iter().enumerate() {
                number[b] = k;
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    home[i as usize] = b;
                }
            }
            let found = tree.order.iter().find_map(|&b| self.split_at(b, &tree, &effects, &loops, &home, &number));
            let Some(s) = found else { break };
            self.split(s);
            changed = true;
        }
        changed
    }
}
