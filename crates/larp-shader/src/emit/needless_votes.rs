//! Wave-wide branches whose vote is not needed: the block behind one is short, changes nothing
//! when no lane is in EXEC, and closes with a vote of its own that then goes the same way.
//!
//! The console compiler tests EXEC after every condition it adds (`s_cbranch_execz` behind "in
//! front of the layer" and again behind "inside the volume", a few compares later, both to the
//! same block). On the console such a test costs nothing. For a console wave in two host waves
//! each is a ballot and an exchange through group memory with its barriers
//! (`Lower::wave_wide`), more than the few operations it skips. The first is then left out: the
//! wave always goes on into the short block, whose own vote sends it past the rest.
//!
//! What is proved, for a wave none of whose lanes asks for the work behind the first branch:
//!
//! - the second branch leads to the same block, because a lane that asks there asked at the
//!   first one too;
//! - nothing the short block does is seen: it holds only register arithmetic (no memory, no
//!   lane operation), and each register joined where the two ways meet either is not read
//!   from there on, or holds the same over both: a VGPR because every write to it on the way
//!   has a guard no such lane passes, a lane mask because its bit is the same in every lane.

use std::collections::{HashMap, HashSet};

use crate::gfx10::Fields;
use crate::ir::{Inst, Program, Reg, Value};
use crate::structure::{Bool, LaneExit, Structured};

/// Instructions of the short block at most: they now run where the console skips them.
const SHORT: usize = 16;

/// A wave-wide branch: the lane's own word for the work behind it (`Bool` with the value that
/// asks for it), the block of the work and the block that skips it.
fn vote(st: &Structured, b: usize) -> Option<((Bool, bool), usize, usize)> {
    let LaneExit::Branch { when, taken, not_taken } = st.exits[b] else { return None };
    if !st.wide.contains(&b) || taken == not_taken {
        return None;
    }
    Some(match st.wave_any.get(b).copied().flatten()? {
        true => ((when, true), taken, not_taken),
        false => ((when, false), not_taken, taken),
    })
}

/// Whether `inst` only computes registers from registers, each lane for itself.
fn plain(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(f) => f.dpp.is_none() && !name.contains("lane") && !name.contains("movrel"),
        Fields::Sop { .. } => {
            !["movrel", "getreg", "setreg", "pc_b64", "wqm", "quadmask"].iter().any(|n| name.contains(n))
        }
        Fields::Sopp { .. } => matches!(name, "s_nop" | "s_waitcnt"),
        _ => false,
    }
}

/// Values an instruction may read, directly or through joins.
fn read_values(p: &Program) -> HashSet<Value> {
    let mut args: HashMap<Value, &[Value]> = HashMap::new();
    let mut live: HashSet<Value> = HashSet::new();
    for block in &p.blocks {
        args.extend(block.phis.iter().map(|phi| (phi.value, phi.args.as_slice())));
        live.extend(block.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)));
    }
    let mut work: Vec<Value> = live.iter().copied().collect();
    while let Some(v) = work.pop() {
        for &a in args.get(&v).copied().unwrap_or_default() {
            if live.insert(a) {
                work.push(a);
            }
        }
    }
    live
}

/// The blocks closed by such a branch.
pub(super) fn find(p: &Program, st: &Structured) -> HashSet<usize> {
    let live = read_values(p);
    (0..p.blocks.len()).filter(|&b| needless(p, st, &live, b).is_some()).collect()
}

fn needless(p: &Program, st: &Structured, live: &HashSet<Value>, b: usize) -> Option<()> {
    let ((asks, set), short, past) = vote(st, b)?;
    let ((asks_there, set_there), _, past_there) = vote(st, short)?;
    let block = &p.blocks[short];
    let (_, body) = block.insts.split_last()?;
    if past != past_there
        || short == b
        || past == b
        || past == short
        || block.preds != [b]
        || !block.phis.is_empty()
        || body.len() > SHORT
        || !body.iter().all(plain)
    {
        return None;
    }
    // a lane of such a wave in the short block
    let idle = [(st.reach[b], true), (st.reach[short], true), (asks, !set)];
    let never = |more: &[(Bool, bool)]| !st.bools.meet(&[&idle[..], more].concat());
    // (one the conditions there have no room for would make every answer "never")
    if never(&[]) || !never(&[(asks_there, set_there)]) {
        return None;
    }
    let preds = &p.blocks[past].preds;
    let edge = |q: usize| {
        let mut at = (0..preds.len()).filter(|&k| preds[k] == q);
        at.next().filter(|_| at.next().is_none())
    };
    let (from_b, from_short) = (edge(b)?, edge(short)?);
    let phis = &p.blocks[past].phis;
    let same = |phi: &crate::ir::Phi| {
        let (old, mut new) = (phi.args[from_b], phi.args[from_short]);
        if old == new || !live.contains(&phi.value) {
            return true;
        }
        if let Reg::V(_) = phi.reg {
            // back through the writes that keep it in these lanes
            while new != old {
                let Some((i, reg)) = body
                    .iter()
                    .enumerate()
                    .find_map(|(i, inst)| inst.writes.iter().find(|w| w.1 == new).map(|w| (i, w.0)))
                else {
                    return false;
                };
                match (st.guards[short][i], body[i].read(reg)) {
                    (Some(g), Some(kept)) if never(&[(g, true)]) => new = kept,
                    _ => return false,
                }
            }
            return true;
        }
        // a lane mask, by its low dword's join
        let low = st.highs.get(&phi.value).copied().unwrap_or(phi.value);
        phis.iter().any(|x| x.value == low)
            && st.phi_masks.get(&low).is_some_and(|edges| {
                edges.len() == preds.len()
                    && never(&[(edges[from_b], true), (edges[from_short], false)])
                    && never(&[(edges[from_b], false), (edges[from_short], true)])
            })
    };
    phis.iter().all(same).then_some(())
}
