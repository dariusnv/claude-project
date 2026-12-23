// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Reads of per-ray textures screened by the ray's ID (`by_hash::RAY_ID_READS`): a read the
//! table names gives zeros at a texel whose ray ID has the no-ray bit, where it gave whatever
//! the texture held there. A texel no ray wrote holds nothing the program means to read on
//! the console; here it holds what an earlier frame left, which showed as stale ray results
//! where no ray was traced.

use super::{Attr, Bin, Fields, Inst, Lower, V, Why, pred};

const TEXTURE_LOAD: u32 = 66;

impl Lower<'_> {
    /// For a read the table names: whether the ray of the texel at `coords` hit, from the
    /// ray-ID view read again there. `None` for every other read.
    pub(super) fn ray_written(
        &mut self,
        inst: &Inst,
        kind: u32,
        uav: bool,
        coords: &[V],
    ) -> Result<Option<V>, Why> {
        let Some(entry) = super::super::by_hash::ray_id_reads() else {
            return Ok(None);
        };
        if !entry.reads.contains(&inst.machine.offset) {
            return Ok(None);
        }
        if inst.name() != "image_load" || kind != 2 || uav {
            return Err("a screened read that is not a 2D texture load");
        }
        let p = self.x.p;
        let site = (0..p.blocks.len())
            .find_map(|b| {
                p.blocks[b]
                    .insts
                    .iter()
                    .position(|i| i.machine.offset == entry.id_read)
                    .map(|i| (b, i))
            })
            .ok_or("the ray-ID read of a screened read")?;
        let id_inst = &p.blocks[site.0].insts[site.1];
        let Fields::Image { dim: 1, d16, .. } = &id_inst.fields else {
            return Err("a ray-ID read that is not a 2D image read");
        };
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked ray-ID view")?;
        // Declared as the ray-ID read itself declares it, so both take the same binding.
        let as_int = !*d16 && self.image_load_read_as_int(id_inst);
        let h = self.handle(src, false, (2, if as_int { 0x405 } else { 0x409 }))?;
        let c = self.cur;
        let iu = self.s.m.undef(self.s.t.i32);
        let level = self.s.m.i32(0);
        let args = [h, level, coords[0], coords[1], iu, iu, iu, iu];
        let id = if as_int {
            let i32t = self.s.t.i32;
            let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
            let r = self.s.op(c, "textureLoad.i32", Attr::ReadOnly, ret, TEXTURE_LOAD, &args);
            self.s.m.extract(c, r, 0)
        } else {
            let r = self.s.op(
                c,
                "textureLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                TEXTURE_LOAD,
                &args,
            );
            let id = self.s.m.extract(c, r, 0);
            self.as_int(id)
        };
        let no_ray = self.s.m.i32(entry.no_ray);
        let no_ray = self.s.m.bin(c, Bin::And, id, no_ray);
        let zero = self.s.m.i32(0);
        Ok(Some(self.s.m.cmp(c, pred::EQ, no_ray, zero)))
    }
}
