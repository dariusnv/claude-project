// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! [`FLAT`]: a branch around a few instructions that may run either way becomes selects
//! (`Module::flatten`). From Kelvaroq (`emit/bitcode/opt/flow.rs`, on by default there). Its
//! `chain`, which joins a block to the one block before it, is [`super::FOLD`]'s
//! `merge_linear_blocks` here, run again after this pass.
//!
//! A block `h` that ends in a two-way branch, where each side is either the join itself or
//! one block that only `h` enters, holds no join of its own and goes on to the join: the
//! sides' instructions move to the end of `h`, `h` goes straight to the join, and each value
//! the join took from the two ways is a select on the branch's condition. That holds when
//!
//! - every instruction of the sides may run where the console would not have run it
//!   ([`Module::speculable`]): arithmetic on numbers with nothing to trap and nothing read
//!   from memory or from other lanes;
//! - the condition does not come from a wave operation, so no lane's result comes to depend
//!   on values other lanes made where they did not run;
//! - the sides weigh at most [`SIDES`] (a call counts 2, anything else 1, dead ones 0) and
//!   at most [`JOINS`] joins need a select, each of a number.
//!
//! Unlike `fold_simple_diamonds` this also takes a branch with one side (a skip), calls of
//! pure arithmetic operations, and any condition.

use super::{Bin, Cast, Effect, Module, Op, Term, Ty, TypeDef, V, for_each_operand, successors};

/// The most the two sides of a flattened branch weigh together.
const SIDES: usize = 6;
/// The most selects a flattened branch leaves at its join.
const JOINS: usize = 6;
/// The most times the pass goes over the blocks (a flattened branch can make the one
/// around it flat).
const ROUNDS: usize = 8;

/// Whether the `dx.op` function `name` called with operation `op` is arithmetic on its
/// arguments alone.
fn arithmetic(name: &str, op: Option<i64>) -> bool {
    let Some(rest) = name.strip_prefix("dx.op.") else {
        return false;
    };
    let family = rest.split('.').next().unwrap_or_default();
    let known = matches!(
        family,
        "unary"
            | "binary"
            | "tertiary"
            | "quaternary"
            | "isSpecialFloat"
            | "unaryBits"
            | "binaryWithTwoOuts"
            | "binaryWithCarryOrBorrow"
            | "dot2"
            | "dot3"
            | "dot4"
            | "makeDouble"
            | "splitDouble"
            | "legacyF32ToF16"
            | "legacyF16ToF32"
    );
    known && matches!(op, Some(6..=42 | 44..=56 | 101 | 102 | 130 | 131))
}

impl Module {
    /// [`FLAT`] until nothing changes; whether a branch went.
    pub(super) fn flow(&mut self) -> bool {
        let mut flat = 0;
        for _ in 0..ROUNDS {
            let now = self.flatten();
            flat += now;
            if now == 0 {
                break;
            }
        }
        flat > 0
    }

    /// The blocks that branch to each block, among those `reached`.
    pub(super) fn reached_preds(&self, reached: &[bool]) -> Vec<Vec<usize>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for (b, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &s in successors(blk.term).iter() {
                preds[s].push(b);
            }
        }
        preds
    }

    /// Per instruction, whether its value comes from a wave operation, directly or through
    /// what it reads.
    fn lane_dependent(&self, effects: &[Effect]) -> Vec<bool> {
        let lanes = |op: &Op| matches!(op, Op::Call(f, _) if effects[*f as usize] == Effect::Lanes);
        let mut from: Vec<bool> = self.insts.iter().map(|inst| lanes(&inst.op)).collect();
        loop {
            let mut changed = false;
            for i in 0..self.insts.len() {
                if from[i] {
                    continue;
                }
                let mut any = false;
                for_each_operand(&self.insts[i].op, |v| {
                    any |= matches!(v, V::Inst(j) if from[j as usize]);
                });
                if any {
                    from[i] = true;
                    changed = true;
                }
            }
            if !changed {
                return from;
            }
        }
    }

    fn number(&self, ty: Ty) -> bool {
        matches!(self.types[ty.0 as usize], TypeDef::Int(_) | TypeDef::Float | TypeDef::Double)
    }

    /// Whether a shift by `by` of a `bits`-wide integer is known to stay inside it: a
    /// constant below `bits`, or a value masked with one.
    fn shift_within(&self, by: V, bits: u32) -> bool {
        let below = |v: V| self.int_k(v).is_some_and(|(_, k)| k < u64::from(bits));
        if below(by) {
            return true;
        }
        let V::Inst(i) = by else { return false };
        matches!(self.insts[i as usize].op, Op::Bin(Bin::And, a, b) if below(a) || below(b))
    }

    /// Whether instruction `i` may run where the program would not have run it: it reads
    /// nothing but its operands, writes nothing, and no operand value makes it trap or
    /// leaves its result undefined in a way a select does not drop.
    pub(super) fn speculable(&self, effects: &[Effect], i: u32) -> bool {
        let inst = &self.insts[i as usize];
        match &inst.op {
            Op::Phi(_) => false,
            Op::Bin(op, _, by) => match (op, self.int_bits(inst.ty)) {
                (Bin::UDiv | Bin::SDiv | Bin::URem, Some(_)) => false,
                (Bin::Shl | Bin::LShr | Bin::AShr, Some(bits)) => self.shift_within(*by, bits),
                _ => self.number(inst.ty),
            },
            Op::Cast(op, _) => !matches!(op, Cast::FpToUi | Cast::FpToSi) && self.number(inst.ty),
            Op::Cmp(..) => true,
            Op::Select(..) => self.number(inst.ty),
            Op::Extract(..) => true,
            Op::Call(f, args) => {
                effects[*f as usize] == Effect::Pure
                    && arithmetic(&self.funcs[*f as usize].name, args.first().and_then(|&a| self.int_value(a)))
            }
            _ => false,
        }
    }

    /// The sides of the branch of `h` to `t` and `f` (each the block of that side, or none
    /// where that way goes straight to the join) and the join, where the branch has that
    /// shape.
    fn sides(&self, h: usize, t: usize, f: usize, preds: &[Vec<usize>]) -> Option<([Option<usize>; 2], usize)> {
        if t == f {
            return None;
        }
        let goes = |x: usize| -> Option<usize> {
            if x == h || x == 0 || preds[x].as_slice() != [h] || !self.blocks[x].phis.is_empty() {
                return None;
            }
            match self.blocks[x].term {
                Some(Term::Br(j)) if j != x && j != h => Some(j),
                _ => None,
            }
        };
        let (sides, join) = match (goes(t), goes(f)) {
            (Some(j), Some(k)) if j == k => ([Some(t), Some(f)], j),
            (Some(j), _) if j == f => ([Some(t), None], f),
            (_, Some(k)) if k == t => ([None, Some(f)], t),
            _ => return None,
        };
        (join != 0 && join != h).then_some((sides, join))
    }

    /// One go over the blocks; the number of branches made flat.
    fn flatten(&mut self) -> u32 {
        let effects = self.effects();
        let mut reached = self.reached();
        let live = self.alive(&effects, &reached);
        let is_live = |i: u32| live.get(i as usize).copied().unwrap_or(true);
        let from = self.lane_dependent(&effects);
        let lanes = |v: V| matches!(v, V::Inst(i) if from.get(i as usize).copied().unwrap_or(true));
        let mut preds = self.reached_preds(&reached);
        let mut made = 0;
        for h in 0..self.blocks.len() {
            if !reached[h] {
                continue;
            }
            let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else {
                continue;
            };
            let Some((sides, join)) = self.sides(h, t, f, &preds) else {
                continue;
            };
            if lanes(c) {
                continue;
            }
            let mut weight = 0;
            let mut fits = true;
            for &x in sides.iter().flatten() {
                for &i in &self.blocks[x].body {
                    if !self.speculable(&effects, i) {
                        fits = false;
                    } else if is_live(i) {
                        weight += if matches!(self.insts[i as usize].op, Op::Call(..)) { 2 } else { 1 };
                    }
                }
            }
            if !fits || weight > SIDES {
                continue;
            }
            let from = [sides[0].unwrap_or(h), sides[1].unwrap_or(h)];
            let mut joins = Vec::new();
            let mut selects = 0;
            for &p in &self.blocks[join].phis {
                let Op::Phi(incoming) = &self.insts[p as usize].op else {
                    fits = false;
                    break;
                };
                let value = |b: usize| incoming.iter().find(|x| x.1 == b).map(|x| x.0);
                let (Some(yes), Some(no)) = (value(from[0]), value(from[1])) else {
                    fits = false;
                    break;
                };
                if yes != no {
                    if !self.number(self.insts[p as usize].ty) {
                        fits = false;
                        break;
                    }
                    selects += usize::from(is_live(p));
                }
                joins.push((p, yes, no));
            }
            if !fits || selects > JOINS {
                continue;
            }
            let mut moved = Vec::new();
            for &x in sides.iter().flatten() {
                moved.append(&mut self.blocks[x].body);
                self.blocks[x].term = Some(Term::Ret);
                reached[x] = false;
                preds[x].clear();
            }
            self.blocks[h].body.append(&mut moved);
            for (p, yes, no) in joins {
                let v = if yes == no { yes } else { self.select(h, c, yes, no) };
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|x| x.1 != from[0] && x.1 != from[1]);
                    incoming.push((v, h));
                }
            }
            self.blocks[h].term = Some(Term::Br(join));
            preds[join].retain(|&b| b != from[0] && b != from[1]);
            preds[join].push(h);
            made += 1;
        }
        made
    }
}
