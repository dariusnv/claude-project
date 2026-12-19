//! Jump threading for uniform diamonds. One arm can set a flag that fixes
//! the join's next branch. Registers recycled on that arm then never reach
//! the other successor, even if an ordinary SSA phi joins their values.
use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Exit, Program, Reg, Value};
use crate::structure::{Atom, Bool, Bools, LaneExit, Structured};
use std::borrow::Cow;
use std::collections::HashMap;

fn plain(v: &Valu) -> bool {
    v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

pub(super) fn constant_edges(p: &Program, st: &Structured) -> Vec<(usize, usize, usize)> {
    let mut constants = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_mov_b32"
                && st.guards[b][i].is_none()
                && let Fields::Valu(v) = &inst.fields
                && plain(v)
                && let [src] = v.src.as_slice()
                && let Some(word) = immediate(*src)
                && let [(_, dst)] = inst.writes.as_slice()
            {
                constants.insert(*dst, word);
            }
        }
    }
    let mut edges = Vec::new();
    // (the table, copied once a proof needs a node it lacks)
    let mut bools = Cow::Borrowed(&st.bools);
    for (join, block) in p.blocks.iter().enumerate() {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[join]
        else {
            continue;
        };
        if when == Bool::TRUE || when == Bool::FALSE {
            continue;
        }
        // Keep memory accesses and wave operations at their original
        // reconvergence point. Only duplicate scalar ALU and comparisons.
        if !block.insts.iter().all(|i| match &i.fields {
            Fields::Sop { .. } => true,
            Fields::Sopp { .. } => i.name().starts_with("s_cbranch_"),
            Fields::Valu(_) => i.name().starts_with("v_cmp_"),
            _ => false,
        }) {
            continue;
        }
        let [a, b] = block.preds.as_slice() else {
            continue;
        };
        // A triangle has a direct edge from the fork to the join. A full
        // diamond has an unconditional jump at the end of each arm.
        let arm_from = |arm: usize| match p.blocks[arm].preds.as_slice() {
            &[fork] if p.blocks[arm].exit == Exit::Jump(join) => Some(fork),
            _ => None,
        };
        let fork = match (arm_from(*a), arm_from(*b)) {
            (Some(f), Some(g)) if f == g => f,
            (_, Some(f)) if f == *a => f,
            (Some(f), _) if f == *b => f,
            _ => continue,
        };
        if fork == join || a == b {
            continue;
        }
        let LaneExit::Branch { when: entry, .. } = st.exits[fork] else {
            continue;
        };
        if !st
            .bools
            .support(entry)
            .iter()
            .all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue;
        }
        for (edge, &pred) in block.preds.iter().enumerate() {
            let value = |v: Value| {
                let input = block
                    .phis
                    .iter()
                    .find(|p| p.value == v)
                    .map_or(v, |p| p.args[edge]);
                constants.get(&input).copied()
            };
            let known = |id: Value| {
                let inst = block
                    .insts
                    .iter()
                    .find(|i| i.writes.iter().any(|&(_, v)| v == id))?;
                let Fields::Valu(v) = &inst.fields else { return None };
                let [left, right] = v.src.as_slice() else { return None };
                let operand = |op| match op {
                    Operand::Vector { reg, dwords: 1 } => value(inst.read(Reg::V(reg))?),
                    _ => immediate(op),
                };
                let (x, y) = (operand(*left)?, operand(*right)?);
                if !plain(v) {
                    return None;
                }
                match inst.name() {
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" => Some(x == y),
                    "v_cmp_ne_u32" | "v_cmp_ne_i32" => Some(x != y),
                    _ => None,
                }
            };
            // Keep the original join for the other arm, which may still go either way.
            if let Some(yes) = decided(&mut bools, when, known) {
                edges.push((pred, join, if yes { taken } else { not_taken }));
                break;
            }
        }
    }
    edges
}

/// What `when` comes to with the comparisons that `known` tells (by the mask each writes),
/// tested the earliest first whatever the order of the table. The first test it does not
/// tell stops the proof.
fn decided(bools: &mut Cow<'_, Bools>, when: Bool, known: impl Fn(Value) -> Option<bool>) -> Option<bool> {
    let mut cond = when;
    while let Some(first @ Atom::Lane(id)) = bools.support(cond).first().copied() {
        let yes = known(id)?;
        cond = match bools.node(cond) {
            // (the test at the top: its side, with no new node)
            Some((top, lo, hi)) if top == first => if yes { hi } else { lo },
            _ => bools.to_mut().with(cond, first, yes),
        };
    }
    match cond {
        Bool::TRUE => Some(true),
        Bool::FALSE => Some(false),
        _ => None,
    }
}
