//! One counter for a loop that counts its own turns.
//!
//! The iteration limit (`lower::LOOP_LIMIT`) counts every loop's turns from 0. A loop that runs
//! `i` from 0 to a bound counts them already: the two joins hold the same number in every turn,
//! a register and an add for nothing, and each turn tests the one number twice.
//!
//! - [`Module::join_twin_counters`]: two joins of a loop's header that start alike and step alike
//!   are equal in every turn, by induction. The merge cannot see it: each join is equal only if
//!   the other is.
//! - [`Module::join_limits`]: `n >= bound || n >= LIMIT` is `n >= min(bound, LIMIT)`, with the
//!   minimum made once before the loop.

use super::*;

impl Module {
    /// Two joins of one block with the same start on every way in, and the same constant added
    /// to each on every way round, become one. Whether any did.
    pub(super) fn join_twin_counters(&mut self) -> bool {
        let reached = self.reached();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            let mut kept: Vec<u32> = Vec::new();
            let mut phis = std::mem::take(&mut self.blocks[b].phis);
            phis.retain(|&p| {
                if self.int_bits(self.insts[p as usize].ty) != Some(32) {
                    return true;
                }
                if let Some(&k) = kept.iter().find(|&&k| self.counters_alike(k, p)) {
                    repl[p as usize] = Some(V::Inst(k));
                    any = true;
                    return false;
                }
                kept.push(p);
                true
            });
            self.blocks[b].phis = phis;
        }
        if any {
            self.read_instead(&repl);
        }
        any
    }

    fn counters_alike(&self, a: u32, b: u32) -> bool {
        let (Op::Phi(x), Op::Phi(y)) = (&self.insts[a as usize].op, &self.insts[b as usize].op) else {
            return false;
        };
        let mut steps = false;
        x.len() == y.len()
            && x.iter().all(|&(v, from)| {
                let Some(&(w, _)) = y.iter().find(|w| w.1 == from) else { return false };
                let step = self.step_of(v, a);
                steps |= step.is_some();
                v == w || step.is_some() && step == self.step_of(w, b)
            })
            && steps
    }

    /// `k` where `v` is `phi + k`.
    fn step_of(&self, v: V, phi: u32) -> Option<u64> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, p, k) if p == V::Inst(phi) => self.int_k(k).map(|k| k.1),
            Op::Bin(Bin::Add, k, p) if p == V::Inst(phi) => self.int_k(k).map(|k| k.1),
            _ => None,
        }
    }

    /// Every reader of a value `repl` replaces reads what it is replaced by.
    pub(super) fn read_instead(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(repl, v));
            }
            if let Some(Term::CondBr(c, _, _)) = &mut blk.term {
                *c = resolve(repl, *c);
            }
        }
    }

    /// The one branch back of a loop leaves where the turns done, `n`, reach the loop's own bound
    /// or the limit. Both compares of `n` become one with the lesser bound.
    ///
    /// `n` is a join plus 1, the join starts at 0 and takes `n` only from this branch, which goes
    /// round only while `n` is below the limit. So `n` lies from 1 to the limit and is as large
    /// signed as unsigned; `n >= bound || n >= limit` is `n >= min(bound, limit)` in the bound's
    /// own signedness.
    pub(super) fn join_limits(&mut self) -> bool {
        if self.blocks.is_empty() || self.loop_limit_guards.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let loops = self.loops(&tree);
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
            }
        }
        let mut any = false;
        for (h, inside) in &loops {
            let h = *h;
            let mut outside = tree.preds[h].iter().copied().filter(|&p| !inside[p]);
            let (Some(pre), None) = (outside.next(), outside.next()) else { continue };
            let mut round = tree.preds[h].iter().copied().filter(|&p| inside[p]);
            let (Some(latch), None) = (round.next(), round.next()) else { continue };
            if !matches!(self.blocks[pre].term, Some(Term::Br(_))) {
                continue;
            }
            let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[latch].term else { continue };
            if (t == h) == (f == h) {
                continue;
            }
            let leaves = f == h;
            let (x, y) = match self.insts[c as usize].op {
                Op::Bin(Bin::Or, x, y) if leaves => (x, y),
                Op::Bin(Bin::And, x, y) if !leaves => (x, y),
                _ => continue,
            };
            let guard = |v: V| matches!(v, V::Inst(g) if self.loop_limit_guards.contains(&g));
            let (own, limit) = match (guard(x), guard(y)) {
                (false, true) => (x, y),
                (true, false) => (y, x),
                _ => continue,
            };
            let (V::Inst(own), V::Inst(limit)) = (own, limit) else { continue };
            // Both as compares of `n` on the left.
            let (Op::Cmp(lp, n, k), Op::Cmp(op, a, b)) = (&self.insts[limit as usize].op, &self.insts[own as usize].op)
            else {
                continue;
            };
            let (lp, n, k, op, a, b) = (*lp, *n, *k, *op, *a, *b);
            let (op, bound) = if a == n {
                (op, b)
            } else if b == n {
                let turned = match op {
                    pred::SLE => pred::SGE,
                    pred::IULE => pred::IUGE,
                    pred::SGT => pred::SLT,
                    pred::IUGT => pred::IULT,
                    _ => continue,
                };
                (turned, a)
            } else {
                continue;
            };
            let least = match (leaves, lp, op) {
                (true, pred::IUGE, pred::SGE) | (false, pred::IULT, pred::SLT) => 38,
                (true, pred::IUGE, pred::IUGE) | (false, pred::IULT, pred::IULT) => 40,
                _ => continue,
            };
            // The bound is made before the loop; a constant one is the ranges' to compare.
            let V::Inst(bi) = bound else { continue };
            let at = home[bi as usize];
            if at == usize::MAX || inside[at] || !dominates(&tree.idom, at, pre) {
                continue;
            }
            if !self.int_k(k).is_some_and(|(bits, k)| bits == 32 && k > 0 && k < 1 << 31) {
                continue;
            }
            let counts = self.blocks[h].phis.iter().any(|&p| {
                self.step_of(n, p) == Some(1)
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if inc.iter().all(|&(v, from)| {
                        if from == latch { v == n } else { self.int_k(v) == Some((32, 0)) }
                    }))
            });
            if !counts {
                continue;
            }
            let i32t = self.int(32);
            let ty = self.func_ty(i32t, vec![i32t, i32t, i32t]);
            self.ptr(ty);
            let min = self.function("dx.op.binary.i32", ty, Some(Attr::ReadNone), false);
            let code = self.i32(least);
            let bound = self.call(pre, min, vec![code, bound, k]);
            let one = self.cmp(latch, op, n, bound);
            self.blocks[latch].term = Some(Term::CondBr(one, t, f));
            self.loop_limit_guards.retain(|&g| g != limit);
            any = true;
        }
        any
    }
}
