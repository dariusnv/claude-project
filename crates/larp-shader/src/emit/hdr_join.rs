//! Runtime hooks for composite grading and the output shoulder.

use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{Inst, Program, Reg, Value};
use std::sync::atomic::{AtomicBool, Ordering};

const PROGRAMS: &[u64] = &[
    0x7c64_9c42_2f62_08e4,
    0x0416_2eae_d327_d750,
    0x0d51_6ef9_c316_e80e,
    0x21da_915f_3071_c7a5,
    0x31d2_5b75_128c_30a0,
    0x5970_ee6d_bc47_ec61,
    0x6318_f669_e4f1_7d65,
    0x7a5b_7c59_1df6_8abf,
    0x7e42_3c68_e634_6a24,
    0xbe9c_4e35_19c1_360a,
    0xbfd6_18d6_a92d_6fbd,
    0xedc1_d860_ca8c_db6f,
];

const BLITS: &[u64] = &[0x76cf_2130_6691_cd0c, 0x6c94_8c6e_5643_0fb7];

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Set once before opening the shader cache. SDR uses the original programs.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

pub fn joined(hash: u64) -> bool {
    ENABLED.load(Ordering::Relaxed) && (PROGRAMS.contains(&hash) || BLITS.contains(&hash))
}

type Place = (usize, usize);

#[derive(Default)]
pub(super) struct Sites {
    pub lut: Option<Site>,
    pub blit: Option<Blit>,
    pub bloom: Option<Place>,
    pub finite_adds: Option<[Place; 3]>,
}

pub(super) fn sites(p: &Program, hash: u64) -> Sites {
    if !joined(hash) {
        return Sites::default();
    }
    let code = Code::new(p);
    if BLITS.contains(&hash) {
        return Sites { blit: find_blit(&code, hash).ok(), ..Sites::default() };
    }
    let mut sites = Sites::default();
    if let Ok((lut, adds)) = find(&code) {
        sites.lut = Some(lut);
        if matches!(hash, 0x6318_f669_e4f1_7d65 | 0x7c64_9c42_2f62_08e4) {
            sites.finite_adds = Some(adds);
            sites.bloom = unique(code.insts().filter_map(|(b, i, inst)| {
                let Fields::Image {
                    rsrc,
                    dim: 1,
                    dmask,
                    ..
                } = inst.fields
                else {
                    return None;
                };
                (inst.name() == "image_sample"
                    && dmask & 7 == 7
                    && descriptor(&code, inst, scalar(rsrc)?, 0x4e0).is_some())
                .then_some((b, i))
            }));
        }
    }
    sites
}

struct Code<'a> {
    p: &'a Program,
    defs: std::collections::HashMap<Value, Place>,
    idoms: Vec<usize>,
}

impl<'a> Code<'a> {
    fn new(p: &'a Program) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        let defs = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| {
                block.insts.iter().enumerate().flat_map(move |(i, inst)| {
                    inst.writes.iter().map(move |&(_, value)| (value, (b, i)))
                })
            })
            .collect();
        Self {
            p,
            defs,
            idoms: crate::ir::idoms(&p.blocks, &order, &index),
        }
    }

    fn insts(&self) -> impl Iterator<Item = (usize, usize, &'a Inst)> {
        self.p.blocks.iter().enumerate().flat_map(|(b, block)| {
            block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst))
        })
    }

    fn dominates(&self, (from, i): Place, (mut to, j): Place) -> bool {
        if from == to {
            return i < j;
        }
        loop {
            let next = self.idoms[to];
            if next == usize::MAX || next == to {
                return false;
            }
            if next == from {
                return true;
            }
            to = next;
        }
    }
}

fn unique<T>(mut items: impl Iterator<Item = T>) -> Option<T> {
    let first = items.next()?;
    items.next().is_none().then_some(first)
}

fn scalar(op: Operand) -> Option<u8> {
    match op {
        Operand::Scalar { code, .. } => Some(code),
        _ => None,
    }
}

fn s_load(inst: &Inst, name: &str, byte: i32) -> Option<(u8, u8)> {
    let Fields::Smem {
        base,
        data: Some(data),
        offset,
        soffset,
        ..
    } = inst.fields
    else {
        return None;
    };
    if inst.name() == name && offset == byte && scalar(soffset) == Some(NULL) {
        Some((scalar(base)?, scalar(data)?))
    } else {
        None
    }
}

/// All four descriptor dwords must come from the same table load.
fn descriptor(code: &Code, inst: &Inst, base: u8, byte: i32) -> Option<[Value; 2]> {
    let &(b, i) = code.defs.get(&inst.read(Reg::S(base))?)?;
    let load = &code.p.blocks[b].insts[i];
    let (table, dest) =
        s_load(load, "s_load_dwordx4", byte).or_else(|| s_load(load, "s_load_dwordx8", byte))?;
    for n in 0..4 {
        if inst.read(Reg::S(base + n))? != load.write(Reg::S(dest + n))? {
            return None;
        }
    }
    Some([load.read(Reg::S(table))?, load.read(Reg::S(table + 1))?])
}

fn find_cb_load(
    code: &Code,
    descriptor_byte: i32,
    name: &str,
    load_byte: i32,
    table: Option<[Value; 2]>,
) -> Option<(Place, Value, [Value; 2])> {
    unique(code.insts().filter_map(|(b, i, inst)| {
        let (base, data) = s_load(inst, name, load_byte)?;
        let actual = descriptor(code, inst, base, descriptor_byte)?;
        if table.is_some_and(|table| actual != table) {
            return None;
        }
        Some(((b, i), inst.write(Reg::S(data))?, actual))
    }))
}

/// The blit's shoulder: the instruction (block, place) that makes the factor the picture is
/// scaled by, the register it writes, and the title's transfer mode (0 gamma, 1 sRGB, 2 scRGB,
/// 3 PQ).
///
/// The shape, as in 76cf21306691cd0c: `v_mul_legacy_f32 f, a, b` whose result the next three
/// instructions each multiply a channel by (`v_mul_legacy_f32 x, f, c`), and the mode the
/// first dword of `s_buffer_load_dwordx2 .., .., 0x000058`.
#[derive(Clone, Copy)]
pub(super) struct Blit {
    pub shoulder: Place,
    pub reg: u8,
    pub mode: Value,
    pub dither_flag: Option<Value>,
}

fn find_blit(code: &Code, hash: u64) -> Result<Blit, &'static str> {
    let (mode_place, mode, table) = find_cb_load(code, 0, "s_buffer_load_dwordx2", 0x58, None)
        .ok_or("output mode does not come from the display view")?;
    // Calibration and display controls come from different entries in that same table.
    if !code.insts().any(|(_, _, inst)| {
        s_load(inst, "s_load_dwordx4", 0x60)
            .or_else(|| s_load(inst, "s_load_dwordx8", 0x60))
            .is_some_and(|(base, _)| {
                [inst.read(Reg::S(base)), inst.read(Reg::S(base + 1))] == table.map(Some)
            })
    }) {
        return Err("output display and calibration views do not share a table");
    }
    let (shoulder, reg) = unique(code.insts().filter_map(|(b, i, inst)| {
        if inst.name() != "v_mul_legacy_f32" || !code.dominates(mode_place, (b, i)) {
            return None;
        }
        let Fields::Valu(v) = &inst.fields else { return None };
        let Operand::Vector { reg, .. } = v.dst? else { return None };
        let factor = inst.write(Reg::V(reg))?;
        let next = code.p.blocks[b].insts.get(i + 1..i + 4)?;
        next.iter()
            .all(|n| {
                n.name() == "v_mul_legacy_f32"
                    && n.read(Reg::V(reg)) == Some(factor)
                    && n.write(Reg::V(reg)).is_none()
            })
            .then_some(((b, i), reg))
    }))
    .ok_or("expected one output shoulder")?;
    let dither_flag = if hash == BLITS[1] {
        [
            "s_buffer_load_dwordx4",
            "s_buffer_load_dwordx2",
            "s_buffer_load_dword",
            "s_buffer_load_dwordx8",
        ]
        .into_iter()
        .find_map(|name| find_cb_load(code, 0x80, name, 32, Some(table)))
        .filter(|(flag, _, _)| {
            code.insts()
                .filter(|(_, _, inst)| matches!(inst.fields, Fields::Exp { target: 0, .. }))
                .all(|(b, i, _)| {
                    code.dominates(*flag, (b, i)) && code.dominates(mode_place, (b, i))
                })
        })
        .map(|(_, value, _)| value)
    } else {
        None
    };
    Ok(Blit {
        shoulder,
        reg,
        mode,
        dither_flag,
    })
}

/// Where the join goes in a composite and what it is handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Site {
    /// The LUT's sample (`image_sample_lz`, 3-D).
    pub sample: Place,
    /// The picture before the grade: red, green, blue.
    pub ungraded: [Value; 3],
    /// The three values scaled by 14 on the way to the LUT's coordinates.
    pub grade_log: [Value; 3],
    /// The coordinate's scale and offset.
    pub lut_scale: Value,
    pub lut_offset: Value,
    /// The composite's own read of its HDR flag (`s_buffer_load_dword`, byte 12 of the
    /// constants at table +0x500): block and place.
    pub hdr_flag: Place,
}

/// The join's site in `p`, read from its code, or why it is not found.
///
/// The shape, as in 7c649c422f6208e4: three `v_add_f32 d, lit(0x3b4b7e21), s` (the ungraded
/// picture plus a constant: red, blue, green in that order); three
/// `v_mul_legacy_f32 d, lit(0x41600000), s` (times 14); then in the same block the 3-D
/// `image_sample_lz` whose first coordinate was last written by `v_fma_f32 c, scale, t, offset`.
fn find(code: &Code) -> Result<(Site, [Place; 3]), &'static str> {
    let p = code.p;
    let mut found = None;
    let mut scaled = Vec::with_capacity(3);
    for (b, block) in p.blocks.iter().enumerate() {
        scaled.clear();
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_mul_legacy_f32"
                && let Fields::Valu(v) = &inst.fields
                && let [Operand::Literal(0x41600000), _] = v.src[..]
                && let Some(Operand::Vector { reg, .. }) = v.dst
            {
                scaled.push(inst.write(Reg::V(reg)).ok_or("grading scale is not written")?);
            }
            if let Fields::Image { dim, .. } = inst.fields {
                if inst.name() == "image_sample_lz" && dim == 2 && scaled.len() == 3 {
                    if found.is_some() {
                        return Err("expected one grading LUT sample");
                    }
                    found = Some((b, i, [scaled[0], scaled[1], scaled[2]]));
                }
                scaled.clear();
            }
        }
    }
    let (sb, si, scaled) = found.ok_or("the HDR join: no sample of the grading LUT's shape")?;
    let sample = &p.blocks[sb].insts[si];
    let Fields::Image { addr, .. } = &sample.fields else { unreachable!() };
    let Some(&Operand::Vector { reg: coord, .. }) = addr.first() else {
        return Err("missing LUT coordinates");
    };
    let fma = p.blocks[sb].insts[..si]
        .iter()
        .rev()
        .find(|x| x.write(Reg::V(coord)).is_some())
        .ok_or("missing LUT coordinate calculation")?;
    let Fields::Valu(v) = &fma.fields else { return Err("missing LUT multiply-add") };
    let [Operand::Vector { reg: scale, .. }, _, Operand::Vector { reg: offset, .. }] = v.src[..] else {
        return Err("missing LUT scale or offset");
    };
    if fma.name() != "v_fma_f32" {
        return Err("expected LUT multiply-add");
    }
    let lut_scale = fma.read(Reg::V(scale)).ok_or("missing LUT scale")?;
    let lut_offset = fma.read(Reg::V(offset)).ok_or("missing LUT offset")?;
    // The ungraded picture: the adds of 0.003105..., as they come: red, blue, green.
    let mut adds = Vec::with_capacity(3);
    let mut dominators = vec![sb];
    while let Some(&last) = dominators.last() {
        let parent = code.idoms[last];
        if parent == last || parent == usize::MAX {
            break;
        }
        dominators.push(parent);
    }
    for b in dominators.into_iter().rev() {
        let insts = &p.blocks[b].insts;
        let end = if b == sb { si } else { insts.len() };
        for (i, inst) in insts[..end].iter().enumerate() {
            if inst.name() == "v_add_f32"
                && let Fields::Valu(v) = &inst.fields
                && let [Operand::Literal(0x3b4b7e21), Operand::Vector { reg, .. }] = v.src[..]
            {
                adds.push(((b, i), inst.read(Reg::V(reg)).ok_or("missing ungraded input")?));
            }
        }
    }
    let [(r, red), (b, blue), (g, green)] = adds[..] else {
        return Err("expected three dominating ungraded inputs");
    };
    Ok((
        Site {
            sample: (sb, si),
            ungraded: [red, green, blue],
            grade_log: scaled,
            lut_scale,
            lut_offset,
            hdr_flag: find_cb_load(code, 0x500, "s_buffer_load_dword", 12, None)
                .ok_or("missing composite HDR flag")?.0,
        },
        [r, g, b],
    ))
}
