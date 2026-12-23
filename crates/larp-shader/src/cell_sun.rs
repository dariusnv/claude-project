//! The sun on a cell of the irradiance cache as a share, where the title's programs only ask
//! whether there is any.
//!
//! The irradiance cache is a grid around the camera. `CS_IrradianceCache_ShadowTrace` writes one
//! number a cell: 0.5 where the sun reaches it, 0 where it does not, 1 for a cell it did not
//! look at. Whatever a ray hits (reflections, bounced light) that has no sun shadow ray of its
//! own takes one of the cells around it and its number, and every program does that the same way:
//!
//! ```text
//! buffer_load_format_x vP, vI, ...      the cell's probe
//! buffer_load_format_x vR, vI, ...      its sun
//! v_lshrrev_b32 _, 29, vP               (or v_bfe_u32 _, vP, 29, 1: a flag of the probe's)
//! v_cmp_gt_f32 sA, 1.0, vR              was looked at
//! v_cmp_lt_f32 sB, 0, vR                has sun
//! v_cndmask_b32 vX, 0, 1.0, sB          the light it gets: none, or all of it
//! ```
//!
//! The layer's writer (`shaders/replace/cell_sun.hlsli`) looks at the sun from many points of a
//! cell and stores the part of them that sees it, from 0 to 0.5. Read as above, one leaf out of
//! the way of one of them would light the whole cell. So here the select becomes
//! `v_add_f32 vX, vR, vR clamp`: twice the number, 1 at most. For the title's own three numbers
//! that is what the select gives, so a program reads right with either writer.
//!
//! It is done on the SSA form: in the loops that look for a cell the compiler uses vR again
//! before the select, which then still reads the value the cell had.

use crate::gfx10::{Encoding, Fields, Instruction, Operand, Valu};
use crate::ir::{Inst, Program, Reg, Value};

const ZERO: Operand = Operand::Const(128);
const ONE: Operand = Operand::Const(242);
/// The inline constants 1 and 29.
const BIT_1: Operand = Operand::Const(129);
const BIT_29: Operand = Operand::Const(157);

/// A vector instruction's operands, if none of them is changed on the way in or out.
fn plain(inst: &Inst) -> Option<(&Valu, &[Operand])> {
    let Fields::Valu(v) = &inst.fields else { return None };
    let changed = v.abs != 0
        || v.neg != 0
        || v.opsel != 0
        || v.clamp
        || v.omod != 0
        || v.sdwa.is_some()
        || v.dpp.is_some();
    (!changed).then_some((v, v.src.as_slice()))
}

fn vector(inst: &Inst, op: &Operand) -> Option<(u8, Value)> {
    match *op {
        Operand::Vector { reg, dwords: 1 } => Some((reg, inst.read(Reg::V(reg))?)),
        _ => None,
    }
}

/// The values of a lane mask: one, or two with waves of 64.
fn mask_values(op: &Operand, regs: &[(Reg, Value)]) -> Option<Vec<Value>> {
    let Operand::Scalar { code, dwords } = *op else { return None };
    (0..dwords)
        .map(|i| regs.iter().find(|r| r.0 == Reg::S(code + i)).map(|r| r.1))
        .collect()
}

/// Read the fraction of a cell that sees the sun in each matching select.
pub(crate) fn take_shares(p: &mut Program) {
    // (index, loaded), values with their bit 29 read, values compared with 1, and
    // (value compared with 0, its register, the mask)
    let mut loads = Vec::new();
    let mut flags = Vec::new();
    let mut looked_at = Vec::new();
    let mut lit = Vec::new();
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        match inst.name() {
            "buffer_load_format_x" => {
                if let Fields::Buffer { data: Some(data), addr, idxen: true, .. } = &inst.fields
                    && let (Operand::Vector { reg: to, .. }, Operand::Vector { reg: at, .. }) = (*data, *addr)
                    && let (Some(index), Some(loaded)) = (inst.read(Reg::V(at)), inst.write(Reg::V(to)))
                {
                    loads.push((index, loaded));
                }
            }
            "v_lshrrev_b32" => {
                if let Some((_, [BIT_29, from])) = plain(inst)
                    && let Some((_, v)) = vector(inst, from)
                {
                    flags.push(v);
                }
            }
            "v_bfe_u32" => {
                if let Some((_, [from, BIT_29, BIT_1])) = plain(inst)
                    && let Some((_, v)) = vector(inst, from)
                {
                    flags.push(v);
                }
            }
            "v_cmp_gt_f32" => {
                if let Some((_, [ONE, from])) = plain(inst)
                    && let Some((_, v)) = vector(inst, from)
                {
                    looked_at.push(v);
                }
            }
            "v_cmp_lt_f32" => {
                if let Some((valu, [ZERO, from])) = plain(inst)
                    && let Some((reg, v)) = vector(inst, from)
                    && let Some(mask) = valu.dst.as_ref().and_then(|d| mask_values(d, &inst.writes))
                {
                    lit.push((v, reg, mask));
                }
            }
            _ => {}
        }
    }
    lit.retain(|(sun, ..)| {
        looked_at.contains(sun)
            && loads.iter().any(|&(index, loaded)| {
                loaded == *sun
                    && loads
                        .iter()
                        .any(|&(i, probe)| i == index && probe != *sun && flags.contains(&probe))
            })
    });
    if lit.is_empty() {
        return;
    }

    for inst in p.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Some((valu, [ZERO, ONE, by])) = plain(inst) else { continue };
        let (Some(Operand::Vector { reg: to, .. }), Some(mask)) = (valu.dst, mask_values(by, &inst.reads)) else {
            continue;
        };
        let Some(&(sun, reg, _)) = lit.iter().find(|l| l.2 == mask) else { continue };
        let by = |reg: Reg| matches!((reg, by), (Reg::S(s), Operand::Scalar { code, dwords }) if (*code..code + dwords).contains(&s));
        *inst = twice(inst, to, reg, sun, by);
    }
}

/// `v_add_f32 to, from, from clamp` in the place of `inst`, which writes `to`; `sun` is the
/// value to read, which `from` held once, and `by` tells the registers of the select's mask.
fn twice(inst: &Inst, to: u8, from: u8, sun: Value, by: impl Fn(Reg) -> bool) -> Inst {
    // Lanes out of EXEC keep what `to` holds, which every write of a VGPR reads.
    let kept = inst.read(Reg::V(to));
    // An instruction's reads go by register: `to` may be the register `sun` was in, and hold
    // another value by now. Any other name does for `sun` then.
    let from = if from == to && kept != Some(sun) { if to == 0 { 1 } else { to - 1 } } else { from };
    let machine = Instruction {
        offset: inst.machine.offset,
        encoding: Encoding::Vop3,
        opcode: 0x103,
        words: vec![
            0xd503_8000 | u32::from(to),
            (0x100 + u32::from(from)) | (0x100 + u32::from(from)) << 9,
        ],
    };
    let mut reads = vec![(Reg::V(from), sun)];
    reads.extend(inst.reads.iter().filter(|&&(reg, _)| !by(reg) && reg != Reg::V(from)));
    Inst { fields: machine.fields(false), machine, reads, writes: inst.writes.clone() }
}
