// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Scalars a per-lane lowering would take apart ([`lane_varying`]), and the form that keeps
//! them the wave's ([`for_the_wave`]). From Kelvaroq (`lane_varying` in `emit/lower.rs`,
//! `scalars_for_the_wave` in `emit/mod.rs`; on for compute by default there).
//!
//! The console has one value of a scalar register per wave. A branch on a lane mask is lowered
//! as each lane's own branch, so a scalar written on one side of it, or in a loop each lane
//! leaves on its own, and read after the two ways meet, can be one value in some lanes and
//! another in others, where the console's wave had one. Those branches are taken by the whole
//! wave instead ([`crate::structure::structure_wide`]), as the console takes them, when the
//! branch has a known wave-wide meaning; the loops that lanes outside EXEC could then not
//! leave ([`exec_clear_loops`]) are taken the same way. Only for compute programs in groups of
//! one console wave on a 32-lane host, or whose waves are the host's: other groups' waves
//! would meet at barriers inside such branches.

use std::collections::{HashMap, HashSet};

use crate::ir::{EXEC, Inst, Program, Reg, Value};
use crate::native::{HwStage, NativeProgram};
use crate::resource::{self, Waterfall};
use crate::structure::{self, Atom, Bool, LaneExit, Structured};

use super::lower::lane_regions;

/// What [`lane_varying`] found.
#[derive(Debug, Default)]
struct LaneVarying {
    /// Scalars that may hold different values in different lanes.
    values: HashSet<Value>,
    /// Per-lane branches after which a scalar written on one side differs at the join, or
    /// that close a loop whose scalars are read after it: those to take by the whole wave.
    branches: Vec<usize>,
}

/// The scalars of `p` (lowered by `st`) that a per-lane lowering may give different values
/// in different lanes, and the branches that make them so.
fn lane_varying(p: &Program, st: &Structured, falls: &Waterfall) -> LaneVarying {
    let waterfall = &falls.reads[..];
    let waterfall_loops: Vec<usize> = falls.compares.iter().map(|s| s.0).collect();
    let n = p.blocks.len();
    let mask = |v: Value| st.masks.contains_key(&v) || st.highs.contains_key(&v) || st.scc_some.contains_key(&v);
    let scalar = |r: Reg| match r {
        Reg::S(c) => c != EXEC && c != EXEC + 1,
        Reg::Scc => true,
        Reg::V(_) => false,
    };
    let mut read: HashSet<Value> = p.blocks.iter().flat_map(|b| b.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1))).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &p.blocks {
            for phi in &blk.phis {
                if read.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= read.insert(a);
                    }
                }
            }
        }
    }
    let mut out = LaneVarying::default();
    let seed = |out: &mut LaneVarying, v: Value| -> bool {
        if mask(v) || !read.contains(&v) {
            return false;
        }
        out.values.insert(v);
        true
    };
    let mut bools: Option<structure::Bools> = None;
    let def: HashMap<Value, &Inst> =
        p.blocks.iter().flat_map(|b| b.insts.iter()).flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect();
    let same_in_every_lane = |a: &Atom| match *a {
        Atom::Uniform(_) => true,
        Atom::Lane(v) => def.get(&v).is_some_and(|i| {
            i.reads.iter().all(|r| match r.0 {
                Reg::V(_) => false,
                Reg::S(c) => c == EXEC || c == EXEC + 1 || !waterfall.contains(&r.1),
                Reg::Scc => true,
            })
        }),
        _ => false,
    };
    for (b, region) in lane_regions(st).unwrap_or_default() {
        let LaneExit::Branch { when, .. } = st.exits[b] else { continue };
        // (block, value, kind): 0 a scalar joined after the region, 1 one a loop wrote,
        // 3 one a waterfall loop wrote (each lane's own descriptor: no branch to widen)
        let mut found: Vec<(Value, u8)> = Vec::new();
        for j in (0..n).filter(|&j| !region[j] && j != b) {
            let blk = &p.blocks[j];
            if !blk.preds.iter().any(|&q| region[q] || q == b) {
                continue;
            }
            for phi in blk.phis.iter().filter(|q| scalar(q.reg)) {
                let arm: Vec<Value> = blk.preds.iter().zip(&phi.args).filter(|(q, _)| region[**q]).map(|(_, a)| *a).collect();
                let other: Vec<Value> = blk.preds.iter().zip(&phi.args).filter(|(q, _)| !region[**q]).map(|(_, a)| *a).collect();
                if arm.iter().any(|a| other.iter().any(|o| o != a)) {
                    found.push((phi.value, 0));
                }
            }
        }
        let mut back = vec![false; n];
        back[b] = true;
        let mut grew = true;
        while grew {
            grew = false;
            for x in 0..n {
                if region[x] && !back[x] && p.blocks[x].exit.successors().iter().any(|&t| back[t]) {
                    back[x] = true;
                    grew = true;
                }
            }
        }
        if p.blocks[b].exit.successors().iter().any(|&t| back[t]) {
            let in_loop = |x: usize| back[x] && (region[x] || x == b);
            let kind = if waterfall_loops.contains(&b) { 3 } else { 1 };
            let mut written: HashSet<Value> = HashSet::new();
            for x in (0..n).filter(|&x| in_loop(x)) {
                for i in &p.blocks[x].insts {
                    written.extend(i.writes.iter().filter(|w| scalar(w.0)).map(|w| w.1));
                }
                written.extend(p.blocks[x].phis.iter().filter(|q| scalar(q.reg)).map(|q| q.value));
            }
            for (_, blk) in p.blocks.iter().enumerate().filter(|(x, _)| !in_loop(*x)) {
                for i in &blk.insts {
                    for r in i.reads.iter().filter(|r| scalar(r.0) && written.contains(&r.1)) {
                        found.push((r.1, kind));
                    }
                }
                for phi in &blk.phis {
                    for (q, a) in blk.preds.iter().zip(&phi.args) {
                        if in_loop(*q) && written.contains(a) {
                            found.push((*a, kind));
                        }
                    }
                }
            }
        }
        if !found.iter().any(|&(v, _)| !mask(v) && read.contains(&v)) {
            continue;
        }
        // A branch every lane takes the same way where it is reached parts nothing.
        let bools = bools.get_or_insert_with(|| st.bools.clone());
        let here = bools.decided(when, st.reach[b]);
        if bools.support(here).iter().all(same_in_every_lane) {
            continue;
        }
        for (v, kind) in found {
            if seed(&mut out, v) && kind < 3 && !out.branches.contains(&b) {
                out.branches.push(b);
            }
        }
    }
    out.branches.sort_unstable();
    for &w in waterfall {
        let _ = seed(&mut out, w);
    }
    let mut changed = true;
    while changed {
        changed = false;
        for blk in &p.blocks {
            for phi in blk.phis.iter().filter(|q| scalar(q.reg) && !mask(q.value)) {
                if !out.values.contains(&phi.value) && phi.args.iter().any(|a| out.values.contains(a)) {
                    out.values.insert(phi.value);
                    changed = true;
                }
            }
            for i in &blk.insts {
                if i.reads.iter().any(|r| scalar(r.0) && out.values.contains(&r.1)) {
                    for w in i.writes.iter().filter(|w| scalar(w.0) && !mask(w.1)) {
                        changed |= out.values.insert(w.1);
                    }
                }
            }
        }
    }
    out
}

/// Loops of `p` (lowered by `st`) that a lane outside EXEC at the loop's entry could not
/// leave once the branches in `st.wide` are taken by the whole wave: every way out is a
/// per-lane branch that lane never takes. Their closing branches, to take by the whole wave
/// as well.
fn exec_clear_loops(p: &Program, st: &Structured) -> Vec<usize> {
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        rpo[b] = i;
    }
    let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
    for &latch in &order {
        for head in p.blocks[latch].exit.successors() {
            if rpo[head] > rpo[latch] {
                continue;
            }
            let k = match loops.iter().position(|l| l.0 == head) {
                Some(k) => k,
                None => {
                    let mut body = vec![false; n];
                    body[head] = true;
                    loops.push((head, body));
                    loops.len() - 1
                }
            };
            let body = &mut loops[k].1;
            let mut stack = vec![latch];
            while let Some(b) = stack.pop() {
                if body[b] || rpo[b] == usize::MAX {
                    continue;
                }
                body[b] = true;
                stack.extend(p.blocks[b].preds.iter().copied());
            }
        }
    }
    if loops.is_empty() {
        return Vec::new();
    }
    let mask = |v: Value| st.masks.get(&v).copied();
    // EXEC as a lane bit where block `b` ends.
    let exec_at = |mut b: usize| -> Option<Bool> {
        let at = |i: &Inst, r: Reg| i.write(r).or_else(|| i.read(r));
        for _ in 0..n {
            if let Some(inst) = p.blocks[b].insts.iter().rev().find(|i| at(i, Reg::S(EXEC)).is_some()) {
                let lo = at(inst, Reg::S(EXEC))?;
                let hi = if p.wave64 { Some(at(inst, Reg::S(EXEC + 1))?) } else { None };
                return st.mask_bits(lo, hi);
            }
            if let Some(phi) = p.blocks[b].phis.iter().find(|f| f.reg == Reg::S(EXEC)) {
                return mask(phi.value);
            }
            let [q] = p.blocks[b].preds[..] else { return None };
            b = q;
        }
        None
    };
    let edge = |q: usize, t: usize| match st.exits[q] {
        LaneExit::Branch { when, taken, not_taken } if taken != not_taken && !st.wide.contains(&q) => {
            Some((when, taken == t))
        }
        _ => None,
    };
    let mut seen = structure::Meets::default();
    let meet = |all: &[(Bool, bool)], seen: &mut structure::Meets| st.bools.meet_seen(all, seen);
    let mut out = Vec::new();
    for (head, body) in &loops {
        let head = *head;
        // Lane masks joined in the loop that are its lanes still in it.
        let joins: Vec<(usize, usize, Bool)> = (0..n)
            .filter(|&y| body[y])
            .flat_map(|y| {
                p.blocks[y].phis.iter().enumerate().filter_map(move |(i, f)| {
                    let m = mask(f.value)?;
                    matches!(st.bools.node(m), Some((Atom::Phi(_), Bool::FALSE, Bool::TRUE))).then_some((y, i, m))
                })
            })
            .collect();
        for q0 in p.blocks[head].preds.iter().copied().filter(|&q| !body[q] && rpo[q] != usize::MAX) {
            let Some(entry) = exec_at(q0) else { continue };
            // a lane not in EXEC where the loop is entered
            let mut lane = vec![(entry, false)];
            let mut came = lane.clone();
            came.push((st.reach[q0], true));
            came.extend(edge(q0, head));
            if !meet(&came, &mut seen) {
                continue;
            }
            let mut held: Vec<usize> = (0..joins.len()).collect();
            loop {
                let assumed: Vec<(Bool, bool)> = held.iter().map(|&j| (joins[j].2, false)).collect();
                let before = held.len();
                held.retain(|&j| {
                    let (y, i, _) = joins[j];
                    let phi = &p.blocks[y].phis[i];
                    p.blocks[y].preds.iter().enumerate().all(|(k, &q)| {
                        if rpo[q] == usize::MAX || (!body[q] && q != q0) {
                            return true;
                        }
                        let Some(m) = phi.args.get(k).and_then(|&a| mask(a)) else { return false };
                        let mut c = lane.clone();
                        c.push((st.reach[q], true));
                        c.extend(edge(q, y));
                        if body[q] {
                            c.extend(assumed.iter().copied());
                        }
                        c.push((m, true));
                        !meet(&c, &mut seen)
                    })
                });
                if held.len() == before {
                    break;
                }
            }
            lane.extend(held.iter().map(|&j| (joins[j].2, false)));
            let (mut leaves, mut kept) = (false, Vec::new());
            for x in (0..n).filter(|&x| body[x]) {
                let mut at = lane.clone();
                at.push((st.reach[x], true));
                match st.exits[x] {
                    LaneExit::Jump(t) if !body[t] => leaves |= meet(&at, &mut seen),
                    LaneExit::End | LaneExit::Indirect => leaves |= meet(&at, &mut seen),
                    LaneExit::Branch { when, taken, not_taken } if !(body[taken] && body[not_taken]) => {
                        if !meet(&at, &mut seen) {
                            continue;
                        }
                        at.push((when, !body[taken]));
                        if st.wide.contains(&x) || meet(&at, &mut seen) {
                            leaves = true;
                        } else {
                            kept.push(x);
                        }
                    }
                    _ => {}
                }
            }
            if !leaves {
                for x in kept {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// The structure and resources of `p` with the branches [`lane_varying`] names taken by
/// the whole wave, where there are any and that form exists; `None` where no scalar comes
/// apart. Compute programs only, in groups of one console wave (or of host-sized waves).
pub(super) fn for_the_wave(
    native: &NativeProgram,
    p: &crate::ir::Program,
    st: &Structured,
    res: &resource::Resources,
) -> Option<(Structured, resource::Resources)> {
    if native.stage != HwStage::Cs {
        return None;
    }
    let mut branches = lane_varying(p, st, &res.waterfall).branches;
    if branches.is_empty() {
        return None;
    }
    if native.wave64 && !super::one_console_wave(native) {
        return None;
    }
    let mut wide: HashSet<usize> = st.wide.clone();
    let mut cur = st.clone();
    let mut traced = None;
    for _ in 0..64 {
        let new: Vec<usize> = branches.iter().copied().filter(|b| !wide.contains(b)).collect();
        if new.is_empty() {
            break;
        }
        if new.iter().any(|&b| cur.wave_any.get(b).copied().flatten().is_none()) {
            return None;
        }
        wide.extend(new);
        loop {
            cur = structure::structure_wide(p, &wide).ok()?;
            let loops: Vec<usize> = exec_clear_loops(p, &cur).into_iter().filter(|b| !wide.contains(b)).collect();
            if loops.is_empty() {
                break;
            }
            if loops.iter().any(|&b| cur.wave_any.get(b).copied().flatten().is_none()) {
                return None;
            }
            wide.extend(loops);
        }
        let t = resource::track(p, &native.layout, native.stage, Some(&cur)).ok()?;
        branches = lane_varying(p, &cur, &t.waterfall).branches;
        traced = Some(t);
    }
    if branches.iter().any(|b| !wide.contains(b)) {
        return None;
    }
    Some((cur, traced?))
}
