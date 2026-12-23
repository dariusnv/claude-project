//! Dwords beside each other in a raw view, each loaded at an offset of its own that is held
//! below the views' end, loaded at once.
//!
//! The lowering reads `n` bytes past a base through a view that begins `shift` bytes early at
//! `min(base + n, room) + shift`, with `room` the greatest offset less `shift`
//! (`Lower::shifted_at`). A program that reads three dwords of a material that way loads three
//! times and holds three offsets. Where the bases differ by constants, one load at the lowest
//! offset has all the dwords.
//!
//! The same values: where no offset is held back, the dwords are the same ones. Where one is, it
//! lies past every host view and reads 0, and so does what the wide load has there (each dword
//! of a raw load that lies outside the view reads 0 by itself, as [`Module::coalesce_raw_loads`]
//! has it). Only a base in the last 12 bytes below 2^32 would tell them apart, its sum with `n`
//! wrapping to the view's first bytes: the first dword of such a read lies outside every view.

use super::*;

/// How far apart in a block two loads may be: the later one's dword is held from the first on.
const NEAR: usize = 128;

struct Load {
    id: u32,
    at: usize,
    func: u32,
    handle: V,
    shift: V,
    room: V,
    base: V,
    delta: u32,
}

impl Module {
    /// The parts of offset `v`, `min(base + delta, room) + shift`.
    fn held_offset(&self, v: V) -> Option<(V, V, V, u32)> {
        let bin = |v: V, op: Bin| match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Bin(o, a, b) if o == op => Some((a, b)),
                _ => None,
            },
            _ => None,
        };
        let (held, shift) = bin(v, Bin::Add)?;
        let V::Inst(i) = held else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let (at, room) = self.umin_args(*f, args)?;
        // (A constant one, for a shift of a few bytes, is past every host view too.)
        let far = |v: V| self.int_k(v).is_some_and(|(_, k)| k as u32 >= crate::emit::shader::RAW_MOST - 128);
        if !far(room) && !bin(room, Bin::Sub).is_some_and(|(most, less)| less == shift && far(most)) {
            return None;
        }
        let (base, delta) = self.decompose_raw_offset(at);
        Some((base?, shift, room, delta))
    }

    pub(super) fn merge_clamped_loads(&mut self) -> bool {
        let effects = self.effects();
        // The dwords read of each result; anything else that reads one: all bits.
        let mut read = vec![0u8; self.insts.len()];
        for blk in &self.blocks {
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => read[*src as usize] |= 1,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            read[src as usize] = u8::MAX;
                        }
                    }),
                }
            }
        }

        // Per load taken into another: that one, and the dword of it.
        let mut moved: FxHashMap<u32, (u32, u32)> = FxHashMap::default();
        let mut widths: Vec<(u32, u8)> = Vec::new();
        let mut take = |loads: &mut Vec<Load>| {
            for (i, first) in loads.iter().enumerate() {
                if moved.contains_key(&first.id) {
                    continue;
                }
                let mut width = 1;
                while width < 4 {
                    let mut any = false;
                    for l in &loads[i + 1..] {
                        let same = l.func == first.func
                            && l.handle == first.handle
                            && l.shift == first.shift
                            && l.room == first.room
                            && l.base == first.base
                            && l.at - first.at <= NEAR;
                        if same && l.delta == first.delta.wrapping_add(4 * width) && !moved.contains_key(&l.id) {
                            moved.insert(l.id, (first.id, width));
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                    width += 1;
                }
                if width > 1 {
                    widths.push((first.id, (1 << width) - 1));
                }
            }
            loads.clear();
        };
        for blk in &self.blocks {
            let mut loads = Vec::new();
            for (at, &id) in blk.body.iter().enumerate() {
                if self.class(&effects, id) == Effect::Writes {
                    take(&mut loads);
                    continue;
                }
                let Op::Call(func, args) = &self.insts[id as usize].op else { continue };
                if read[id as usize] != 1
                    || !self.funcs[*func as usize].name.starts_with("dx.op.rawBufferLoad.")
                    || args.len() != 6
                    || !self.is_undef(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                {
                    continue;
                }
                if let Some((base, shift, room, delta)) = self.held_offset(args[2]) {
                    loads.push(Load { id, at, func: *func, handle: args[1], shift, room, base, delta });
                }
            }
            take(&mut loads);
        }
        if widths.is_empty() {
            return false;
        }

        for (id, mask) in widths {
            let mask = self.i8(mask);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[4] = mask;
            }
        }
        for b in 0..self.blocks.len() {
            self.blocks[b].body.retain(|i| !moved.contains_key(i));
            for k in 0..self.blocks[b].body.len() {
                let u = self.blocks[b].body[k] as usize;
                if let Op::Extract(V::Inst(src), 0) = self.insts[u].op
                    && let Some(&(load, dword)) = moved.get(&src)
                {
                    self.insts[u].op = Op::Extract(V::Inst(load), dword);
                }
            }
        }
        true
    }
}
