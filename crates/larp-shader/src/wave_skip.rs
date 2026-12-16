// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The scalar part of a region a wave skips when none of its lanes is left, run by the wave.
//!
//! `s_cbranch_execz` over a region that only goes on to the branch's target skips it for a
//! wave with no lane in EXEC. In the per-lane form every lane decides for itself, so the
//! region's scalar code (the loads of table entries and constants, and the arithmetic on
//! them) sits behind each lane's own test: one branch per lane where the console has one
//! per wave.
//!
//! [`applied`] moves that scalar code out of the region, in front of the branch; the
//! lowering runs the moved loads where any lane of the host wave goes into the region
//! (`lower.rs`, `wave_skip_vote`), so they are one value for the wave as on the console,
//! and a wave none of whose lanes goes in still skips them. A region is taken only where
//! that changes nothing a lane can see ([`check`]): it holds scalar loads, plain scalar
//! arithmetic and plain vector instructions only, no scalar instruction reads what a vector
//! one of the region wrote, EXEC is saved before the branch and restored first thing after
//! the region, and nothing the scalar code writes is read past the region by a lane that
//! skipped it.
//!
//! Only for the programs `emit::by_hash` names (the terrain's producers), in vertex, mesh
//! and compute programs. From Kelvaroq (`wave_skip.rs`, its mode "auto").

use std::collections::HashSet;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, EXEC, Exit, Inst, M0, Program, Reg, VCC, Value};
use crate::native::HwStage;

/// One region taken: the block the branch closes, the region, and which of the region's
/// instructions are its scalar part.
struct Skip {
    block: usize,
    region: usize,
    scalars: Vec<usize>,
}

/// The regions of `p` that can be taken.
fn find(p: &Program) -> Vec<Skip> {
    let live = live_values(p);
    (0..p.blocks.len())
        .filter_map(|b| {
            let (region, join) = outline(p, b)?;
            check(p, b, region, join, &live)
        })
        .collect()
}

/// `p` with the scalar part of each region of `skips` moved in front of its branch.
fn hoisted(p: &Program, skips: &[Skip]) -> Program {
    let mut q = p.clone();
    for s in skips {
        let moved: Vec<Inst> = s.scalars.iter().map(|&i| p.blocks[s.region].insts[i].clone()).collect();
        let kept: Vec<Inst> = p.blocks[s.region]
            .insts
            .iter()
            .enumerate()
            .filter(|(i, _)| !s.scalars.contains(i))
            .map(|(_, inst)| inst.clone())
            .collect();
        q.blocks[s.region].insts = kept;
        let block = &mut q.blocks[s.block].insts;
        let branch = block.pop().expect("a branch block ends in its branch");
        block.extend(moved);
        block.push(branch);
    }
    q
}

/// `p` with the scalar part of every region that can be taken moved in front of the
/// region's branch (the module's text); `p` itself for a pixel program or where no region
/// can be.
pub fn applied(p: Program, stage: HwStage) -> Program {
    if !matches!(stage, HwStage::Vs | HwStage::Ms | HwStage::Cs) {
        return p;
    }
    let skips = find(&p);
    if skips.is_empty() { p } else { hoisted(&p, &skips) }
}

/// Whether instruction `i` of `block` is one [`applied`] moved there: it stands before the
/// block's `s_cbranch_execz` and its code lies after the branch's.
pub fn moved(block: &Block, i: usize) -> bool {
    let Some(last) = block.insts.last() else { return false };
    last.name() == "s_cbranch_execz"
        && i + 1 < block.insts.len()
        && block.insts[i].machine.offset > last.machine.offset
}

/// The region and the target of block `b`'s `s_cbranch_execz`, where the region is one
/// block entered from `b` alone that goes on to the target.
fn outline(p: &Program, b: usize) -> Option<(usize, usize)> {
    let Exit::Branch { taken, not_taken } = p.blocks[b].exit else { return None };
    if p.blocks[b].insts.last()?.name() != "s_cbranch_execz" {
        return None;
    }
    let (region, join) = (not_taken, taken);
    let r = &p.blocks[region];
    let single = region != join && region != b && join != b && r.preds == [b] && r.phis.is_empty();
    (single && r.exit == Exit::Jump(join)).then_some((region, join))
}

/// The region as a [`Skip`], if it can be taken (the module's text says when).
fn check(p: &Program, b: usize, region: usize, join: usize, live: &HashSet<Value>) -> Option<Skip> {
    let insts = &p.blocks[region].insts;
    let mut scalars = Vec::new();
    let mut loads = 0;
    let mut vector: HashSet<Value> = HashSet::new();
    let mut order = false;
    for (i, inst) in insts.iter().enumerate() {
        match kind(inst) {
            Some(Kind::Vector) => vector.extend(inst.writes.iter().map(|w| w.1)),
            Some(k) => {
                order |= inst.reads.iter().any(|r| vector.contains(&r.1));
                scalars.push(i);
                loads += usize::from(k == Kind::Load);
            }
            None => return None,
        }
    }
    if loads == 0 || order {
        return None;
    }
    let saved = saved_exec(p, b)?;
    if !restores(p, join, &saved) {
        return None;
    }
    let written: HashSet<Value> = scalars
        .iter()
        .flat_map(|&i| insts[i].writes.iter().map(|w| w.1))
        .collect();
    let from_region = p.blocks[join].preds.iter().position(|&q| q == region).expect("the region goes to the target");
    let escapes = p.blocks[join]
        .phis
        .iter()
        .any(|phi| written.contains(&phi.args[from_region]) && live.contains(&phi.value));
    (!escapes).then_some(Skip { block: b, region, scalars })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Load,
    Scalar,
    Vector,
}

const SCALAR_OPS: &[&str] = &[
    "s_mov_b32",
    "s_mov_b64",
    "s_movk_i32",
    "s_cmov_b32",
    "s_cmovk_i32",
    "s_cselect_b32",
    "s_add_u32",
    "s_add_i32",
    "s_addc_u32",
    "s_sub_u32",
    "s_sub_i32",
    "s_subb_u32",
    "s_addk_i32",
    "s_mul_i32",
    "s_mulk_i32",
    "s_mul_hi_u32",
    "s_mul_hi_i32",
    "s_lshl_b32",
    "s_lshl_b64",
    "s_lshr_b32",
    "s_lshr_b64",
    "s_ashr_i32",
    "s_lshl1_add_u32",
    "s_lshl2_add_u32",
    "s_lshl3_add_u32",
    "s_lshl4_add_u32",
    "s_and_b32",
    "s_or_b32",
    "s_xor_b32",
    "s_andn2_b32",
    "s_orn2_b32",
    "s_nand_b32",
    "s_nor_b32",
    "s_xnor_b32",
    "s_not_b32",
    "s_bfe_u32",
    "s_bfe_i32",
    "s_bfm_b32",
    "s_min_u32",
    "s_min_i32",
    "s_max_u32",
    "s_max_i32",
    "s_abs_i32",
    "s_absdiff_i32",
    "s_sext_i32_i8",
    "s_sext_i32_i16",
    "s_pack_ll_b32_b16",
    "s_pack_lh_b32_b16",
    "s_pack_hh_b32_b16",
    "s_cmp_eq_u32",
    "s_cmp_lg_u32",
    "s_cmp_gt_u32",
    "s_cmp_ge_u32",
    "s_cmp_lt_u32",
    "s_cmp_le_u32",
    "s_cmp_eq_i32",
    "s_cmp_lg_i32",
    "s_cmp_gt_i32",
    "s_cmp_ge_i32",
    "s_cmp_lt_i32",
    "s_cmp_le_i32",
];

fn lane_op(name: &str) -> bool {
    ["v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt", "v_movrel", "v_swaprel", "v_interp"]
        .iter()
        .any(|p| name.starts_with(p))
}

/// What `inst` is to a region, `None` for an instruction a taken region cannot hold.
fn kind(inst: &Inst) -> Option<Kind> {
    let name = inst.name();
    let masks = |r: &(Reg, Value)| matches!(r.0, Reg::S(c) if c == EXEC || c == EXEC + 1 || c == VCC || c == VCC + 1);
    match &inst.fields {
        Fields::Smem { .. } => {
            let load = name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword");
            let clean = !inst.reads.iter().chain(&inst.writes).any(masks);
            (load && clean).then_some(Kind::Load)
        }
        Fields::Sop { dst, src, .. } => {
            let listed = SCALAR_OPS.contains(&name);
            let special = src.iter().chain(dst.iter()).any(|o| matches!(o, Operand::Const(251..=254)));
            let clean = !inst.reads.iter().chain(&inst.writes).any(masks) && inst.write(Reg::S(M0)).is_none();
            (listed && !special && clean).then_some(Kind::Scalar)
        }
        Fields::Valu(v) => {
            let plain = v.dpp.is_none() && !lane_op(name);
            let special = v.src.iter().any(|o| matches!(o, Operand::Const(251..=254)));
            let exec = inst.writes.iter().any(|w| matches!(w.0, Reg::S(c) if c == EXEC || c == EXEC + 1));
            (plain && !special && !exec).then_some(Kind::Vector)
        }
        _ => None,
    }
}

/// The scalar registers that hold EXEC as it was before the instruction that narrows it for
/// the branch of block `b` (`s_and_saveexec`, or a `v_cmpx` after a copy of EXEC).
fn saved_exec(p: &Program, b: usize) -> Option<Vec<Value>> {
    let insts = &p.blocks[b].insts;
    let branch = insts.last()?;
    let halves: &[u8] = if p.wave64 { &[EXEC, EXEC + 1] } else { &[EXEC] };
    let set = insts.iter().rev().skip(1).find(|i| i.write(Reg::S(EXEC)).is_some())?;
    if halves.iter().any(|&h| set.write(Reg::S(h)).is_none() || set.write(Reg::S(h)) != branch.read(Reg::S(h))) {
        return None;
    }
    let sgprs = |i: &Inst| -> Vec<Value> {
        i.writes.iter().filter(|w| matches!(w.0, Reg::S(c) if c != EXEC && c != EXEC + 1)).map(|w| w.1).collect()
    };
    let saved = if set.name().starts_with("s_and_saveexec_b") {
        sgprs(set)
    } else if set.name().starts_with("v_cmpx_") {
        let copy = insts.iter().find(|i| {
            matches!(i.name(), "s_mov_b32" | "s_mov_b64")
                && halves.iter().all(|&h| i.read(Reg::S(h)).is_some() && i.read(Reg::S(h)) == set.read(Reg::S(h)))
        })?;
        sgprs(copy)
    } else {
        return None;
    };
    (saved.len() == halves.len()).then_some(saved)
}

/// Whether the first instruction of `join` that touches EXEC sets it back from `saved`.
fn restores(p: &Program, join: usize, saved: &[Value]) -> bool {
    let first = p.blocks[join]
        .insts
        .iter()
        .find(|i| i.read(Reg::S(EXEC)).is_some() || i.write(Reg::S(EXEC)).is_some());
    let Some(first) = first else { return false };
    let name = first.name();
    let restore = matches!(name, "s_or_b32" | "s_or_b64" | "s_mov_b32" | "s_mov_b64");
    let reads_saved = saved.iter().all(|&v| first.reads.iter().any(|r| r.1 == v));
    restore && first.write(Reg::S(EXEC)).is_some() && reads_saved
}

/// The values some instruction reads, directly or through joins.
fn live_values(p: &Program) -> HashSet<Value> {
    let mut live: HashSet<Value> = p
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter().flat_map(|i| i.reads.iter().map(|r| r.1)))
        .collect();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if live.contains(&phi.value) {
                    for &a in &phi.args {
                        changed |= live.insert(a);
                    }
                }
            }
        }
    }
    live
}
