//! What a program reads of its view tables without the way through the view heap: which of a
//! table's constant views it reads through a root constant buffer view
//! ([`super::super::PromoCbv`]), which tables' lists it reads as constant buffers
//! ([`super::super::HostShader::flat_tables`]), which views it reads through a descriptor
//! table of its own ([`super::super::StaticView`]), and the shifts of raw views the host gives
//! in the user data ([`super::super::HostShader::view_shifts`]). After LMB.

use super::super::by_hash::{self, StaticViews};
use super::super::shader::{
    FLAT_TABLE_MAX_ENTRIES, MAX_FLAT_TABLES_COMPUTE, MAX_FLAT_TABLES_GRAPHICS, MAX_STATIC_SRVS_CS, MAX_STATIC_SRVS_PS,
    MAX_STATIC_UAVS, PROMO_CBV_MAX_BYTES, ROOT_ENTRY, USER_PROMO_DELTAS, USER_VIEW_SHIFTS,
};
use super::super::{Direct, PromoCbv, StaticView};
use super::*;

/// A view of a table at a place fixed in the code: the table's root parameter and the entry.
pub(super) type Place = (u8, u16);

thread_local! {
    static DIRECT: std::cell::Cell<Direct> = const { std::cell::Cell::new(Direct::All) };
    static MOST_OF: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_PROMOS) };
}

/// Runs `f` with programs lowered to bind at most `most` views by address.
pub(in super::super) fn with_most_promos<R>(most: usize, f: impl FnOnce() -> R) -> R {
    let was = MOST_OF.replace(most);
    let r = f();
    MOST_OF.set(was);
    r
}

/// Whether a program of `stage` has the title's user data in as few dwords as it reads, not at
/// the places the title gives them: in a graphics pipeline, whose stages share a root signature.
/// (A replacement's code, bound as [`Direct::None`], reads the title's places; so do the
/// compute programs whose dwords the host changes by their number.)
pub(super) fn user_data_packed(stage: HwStage) -> bool {
    stage != HwStage::Cs && DIRECT.get() != Direct::None
}

/// Runs `f` with programs lowered to bind what `direct` says.
pub(in super::super) fn with_direct<R>(direct: Direct, f: impl FnOnce() -> R) -> R {
    let was = DIRECT.replace(direct);
    let r = f();
    DIRECT.set(was);
    r
}

/// The raw views whose shifts the user data holds: three dwords of them.
const MOST_SHIFTS: usize = 48;

/// The place of the view `src` names: none where the code computes it, where each lane has its
/// own, or where it lies past what a constant buffer of list words shows.
fn place_of(x: &Parts, scalar: &HashMap<Site, Address>, src: &Source) -> Option<Place> {
    let Source::Loaded { load, first } = src else {
        return None;
    };
    let a = scalar.get(load).filter(|a| a.dynamic.is_none())?;
    let rp = x.native.layout.get(a.param).filter(|p| p.root == RootType::Table)?;
    let at = a.offset.checked_add(4 * u32::from(*first))?;
    let entry = at / 32;
    if at % 32 != 0 || entry >= FLAT_TABLE_MAX_ENTRIES || x.res.waterfall.loads.contains(load) {
        return None;
    }
    Some((rp.slot, entry as u16))
}

/// The place of what the program may bind by address: [`place_of`], or a buffer the title
/// gives as a root view ([`ROOT_ENTRY`]), with the byte in it that `src` begins at.
fn address_place(x: &Parts, scalar: &HashMap<Site, Address>, src: &Source) -> Option<(Place, u32)> {
    let Source::Built { address, .. } = src else {
        return Some((place_of(x, scalar, src)?, 0));
    };
    let rp = x.native.layout.get(address.param).filter(|p| p.root == RootType::Descriptor)?;
    address.dynamic.is_none().then_some(((rp.slot, ROOT_ENTRY), address.offset))
}

/// The kind the used-resource list gives the view at `place`.
fn kind_of(x: &Parts, place: Place) -> Option<ResourceType> {
    if place.1 == ROOT_ENTRY {
        let rp = x.native.layout.iter().find(|p| p.root == RootType::Descriptor && p.slot == place.0)?;
        // (A constant view the title gives by address is one already.)
        let kind = x.native.used.iter().find(|u| u.user_data == rp.user_data)?.kind;
        return (kind == ResourceType::Srv).then_some(kind);
    }
    let dword = u32::from(place.1) * 8;
    let user_data = x.native.layout.iter().find(|p| p.root == RootType::Table && p.slot == place.0)?.user_data;
    x.native
        .used
        .iter()
        .filter(|u| u.root == RootType::Table && u.user_data == user_data && u.table_offset_dwords <= dword)
        .max_by_key(|u| u.table_offset_dwords)
        .map(|u| u.kind)
}

/// The dwords of user data the layout's own parameters take.
fn layout_dwords(x: &Parts) -> u32 {
    let ends = x.native.layout.iter().filter_map(|p| match p.root {
        RootType::Constants => Some(u32::from(p.user_data) + p.sgprs),
        RootType::Table => Some(u32::from(p.user_data) + 1),
        _ => None,
    });
    ends.max().unwrap_or(0).next_multiple_of(4)
}

fn most_flat_tables(stage: HwStage) -> usize {
    if stage == HwStage::Cs { MAX_FLAT_TABLES_COMPUTE } else { MAX_FLAT_TABLES_GRAPHICS }
}

/// Every instruction that reads or writes through a view at a fixed place, with the place.
fn accesses<'x>(
    x: &'x Parts,
    descriptors: &'x HashMap<(Site, bool), &'x Source>,
    scalar: &'x HashMap<Site, Address>,
    sampler: bool,
) -> impl Iterator<Item = (&'x Inst, Place)> {
    x.p.blocks.iter().enumerate().flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| ((b, i), inst)))
        .filter_map(move |(site, inst)| {
            let src = descriptors.get(&(site, sampler))?;
            Some((inst, place_of(x, scalar, src)?))
        })
}

/// The dwords of the 64 of a root signature that a program of `stage` may take with what it
/// binds by address: a mesh and a pixel program share one.
pub(in super::super) fn root_room(stage: HwStage) -> u32 {
    match stage {
        HwStage::Cs => 60,
        HwStage::Ps => 30,
        _ => 34,
    }
}

/// The most views a program binds by address: two rows to a dword of [`USER_PROMO_DELTAS`].
pub(in super::super) const MOST_PROMOS: usize = 8;

/// The constant views and buffers the program reads through root constant buffer views: those
/// it reads at the most offsets fixed in its code, as many as [`with_most_promos`] and the
/// card's uniform registers have room for. (LMB binds constant views alone, and none in the
/// stages before the pixel program. An RTX 5080 reads a value all threads share from a constant
/// buffer for nothing and from a raw buffer at the price of any load, and the title keeps most
/// of what a draw's threads share, materials and frame constants, in buffers.)
pub(super) fn select_promo_cbvs(
    x: &Parts,
    descriptors: &HashMap<(Site, bool), &Source>,
    scalar: &HashMap<Site, Address>,
    static_views: bool,
) -> BTreeMap<Place, PromoCbv> {
    let most = MOST_OF.get();
    let narrow = super::super::tmp_off() & 2 != 0;
    if narrow && !matches!(x.native.stage, HwStage::Cs | HwStage::Ps) {
        return BTreeMap::new();
    }
    if DIRECT.get() != Direct::All {
        return BTreeMap::new();
    }
    // Load sites, dwords read, the end of the bytes read.
    let mut found: BTreeMap<Place, (u32, u32, u32)> = BTreeMap::new();
    let mut refused: HashSet<Place> = HashSet::new();
    let through = x.p.blocks.iter().enumerate().flat_map(|(b, block)| {
        block.insts.iter().enumerate().map(move |(i, inst)| ((b, i), inst))
    });
    for (site, inst) in through {
        let Some((place, base)) = descriptors.get(&(site, false)).and_then(|s| address_place(x, scalar, s)) else {
            continue;
        };
        let writes = || inst.name().contains("store") || inst.name().contains("atomic");
        match &inst.fields {
            _ if !matches!(kind_of(x, place), Some(ResourceType::Cbv | ResourceType::Srv))
                || narrow && kind_of(x, place) != Some(ResourceType::Cbv) =>
            {
                refused.insert(place);
            }
            Fields::Buffer { .. } if writes() => {
                refused.insert(place);
            }
            Fields::Smem { data: Some(Operand::Scalar { .. }), offset, soffset: Operand::Scalar { code: NULL, .. }, .. } => {
                let count = match inst.name().strip_prefix("s_buffer_load_dword") {
                    Some("") => 1,
                    Some("x2") => 2,
                    Some("x4") => 4,
                    Some("x8") => 8,
                    Some("x16") => 16,
                    _ => continue,
                };
                let at = (*offset as u32).wrapping_add(base);
                if let Some(end) = at.checked_add(4 * count).filter(|&e| at % 4 == 0 && e <= PROMO_CBV_MAX_BYTES) {
                    let f = found.entry(place).or_default();
                    *f = (f.0 + 1, f.1 + count, f.2.max(end));
                }
            }
            _ => {}
        }
    }
    let mut ranked: Vec<_> = found.into_iter().filter(|(place, _)| !refused.contains(place)).collect();
    ranked.sort_by_key(|&(place, (sites, dwords, _))| (std::cmp::Reverse((sites, dwords)), place));

    let user = layout_dwords(x);
    let of = |root| x.native.layout.iter().filter(move |p| p.root == root).map(|p| p.slot);
    let tables: HashSet<u8> = of(RootType::Table).collect();
    let flat = 2 * tables.len().min(most_flat_tables(x.native.stage)) as u32;
    let table = u32::from(static_views);
    // The uniform registers an RTX 50 card has for a program before it spills to vector ones.
    let registers = u32::saturating_sub(44, flat + (user / 2).min(16) + 2 * table) / 4;
    ranked
        .into_iter()
        .take(most.min(registers as usize))
        .enumerate()
        .map(|(reg, (place, (_, _, max_bytes)))| {
            let raw = kind_of(x, place) == Some(ResourceType::Srv);
            (place, PromoCbv { table_slot: place.0, entry_idx: place.1, reg: reg as u8, max_bytes, raw })
        })
        .collect()
}

/// The views a program may read through its own descriptor table.
#[derive(Default)]
pub(super) struct StaticPlan {
    pub places: HashSet<Place>,
    /// Neither raw buffers nor UAVs.
    typed_only: bool,
}

/// How an instruction goes through a view: as a raw buffer, a typed buffer, an image.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Raw,
    Typed,
    Image,
}

/// The views the program reads through a descriptor table of its own: in a long program with
/// many of them, where the table costs the host less than the heap's descriptors the card.
/// Each is of one kind and accessed in one way in the whole program.
pub(super) fn select_static_views(
    x: &Parts,
    descriptors: &HashMap<(Site, bool), &Source>,
    scalar: &HashMap<Site, Address>,
) -> StaticPlan {
    let mut out = StaticPlan::default();
    let rules = by_hash::current_lowering();
    // (A rasterizer ordered view is made of the heap's.)
    if DIRECT.get() == Direct::None || rules.ordered_views {
        return out;
    }
    let most_used = match rules.static_views {
        Some(StaticViews::Most(n)) => Some(usize::from(n)),
        _ => None,
    };
    let mut partial = None;
    let (least_insts, least_views, most_srvs) = match &x.native.io {
        StageIo::Cs(_) => (700, 12, MAX_STATIC_SRVS_CS),
        StageIo::Ps { inputs, .. } => {
            if inputs.len() > 3 {
                partial = most_used;
                if partial.is_none() {
                    return out;
                }
            }
            (250, 8, MAX_STATIC_SRVS_PS)
        }
        _ => return out,
    };
    if x.p.blocks.iter().map(|b| b.insts.len()).sum::<usize>() < least_insts {
        return out;
    }
    let mut refused: HashSet<Place> = accesses(x, descriptors, scalar, true).map(|a| a.1).collect();
    let mut found: BTreeMap<Place, (ResourceType, Option<Access>, u32)> = BTreeMap::new();
    for (inst, place) in accesses(x, descriptors, scalar, false) {
        let name = inst.name();
        let kind = match kind_of(x, place) {
            Some(kind @ (ResourceType::Srv | ResourceType::Uav))
                if !name.contains("_d16_") && !(name.contains("_atomic_") && name.contains("_x2")) =>
            {
                kind
            }
            _ => {
                refused.insert(place);
                continue;
            }
        };
        let access = match inst.fields {
            Fields::Image { .. } => Some(Access::Image),
            Fields::Buffer { .. } if name.contains("_format_") => Some(Access::Typed),
            Fields::Buffer { .. } | Fields::Smem { .. } => Some(Access::Raw),
            _ => None,
        };
        let f = found.entry(place).or_insert((kind, access, 0));
        if f.1.is_some() && access.is_some() && f.1 != access {
            refused.insert(place);
        }
        f.1 = f.1.or(access);
        f.2 += 1;
    }
    let mut srvs = Vec::new();
    let mut uavs = Vec::new();
    for (place, (kind, access, uses)) in found {
        if !refused.contains(&place) {
            if kind == ResourceType::Uav { &mut uavs } else { &mut srvs }.push((place, access, uses));
        }
    }
    if uavs.len() > MAX_STATIC_UAVS {
        return out;
    }
    if srvs.len() > most_srvs {
        partial = most_used;
        if x.native.stage != HwStage::Cs || partial.is_none() {
            return out;
        }
        out.typed_only = true;
    }
    srvs.sort_by_key(|&(place, _, uses)| (std::cmp::Reverse(uses), place));
    let few = srvs.len() + uavs.len() < least_views;
    if let Some(most) = partial {
        if !few {
            let typed_only = out.typed_only;
            let used = srvs.into_iter().filter(|&(_, access, uses)| {
                uses > 1 && access.is_some_and(|a| a != Access::Raw || !typed_only)
            });
            out.places = used.take(most).map(|v| v.0).collect();
        }
        return out;
    }
    if few {
        let uses: u32 = srvs.iter().map(|v| v.2).sum();
        let tile_pass = matches!(x.native.io, StageIo::Cs(cs) if cs.group_threads() == 64)
            && x.native.vgprs <= 64
            && srvs.len() >= 2
            && !uavs.is_empty()
            && srvs.len() + uavs.len() >= 4
            && uses as usize >= 2 * srvs.len();
        match rules.static_views {
            Some(StaticViews::Few) if tile_pass => {}
            Some(StaticViews::FewSrvs(most)) if tile_pass => {
                srvs.truncate(most.into());
                uavs.clear();
            }
            _ => return out,
        }
    }
    out.places = srvs.iter().chain(&uavs).map(|v| v.0).collect();
    out
}

impl Lower<'_> {
    pub(super) fn place(&self, src: &Source) -> Option<Place> {
        place_of(self.x, self.scalar, src)
    }

    /// The list word of entry `entry` of the table of root parameter `slot`, read from the list
    /// as a constant buffer, in the current block; none where the program has no room for the
    /// table there.
    pub(super) fn flat_word(&mut self, slot: u8, entry: u32) -> Option<V> {
        if DIRECT.get() == Direct::None || entry >= FLAT_TABLE_MAX_ENTRIES {
            return None;
        }
        let s = &self.s;
        if !s.flat_tables.iter().any(|t| t.0 == slot) {
            let views = s.root_srvs.len() + s.root_uavs.len() + s.flat_tables.len() + 1;
            let budget = if self.x.native.stage == HwStage::Cs { 60 } else { 32 };
            if s.flat_tables.len() >= most_flat_tables(self.x.native.stage)
                || layout_dwords(self.x) + 4 + 2 * views as u32 > budget
            {
                return None;
            }
        }
        let h = self.s.flat_table_handle(slot, entry + 1);
        let row = self.s.m.i32(entry / 4);
        let row = self.past_user_zero(row);
        let r = self.s.op(self.cur, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.s.t.cbuf_ret, 59, &[h, row]);
        Some(self.s.m.extract(self.cur, r, entry % 4))
    }

    /// The `count` dwords from byte `from` of the constant view `src`, in the current block, if
    /// it is bound by address and they lie in what the host was told of it.
    pub(super) fn promoted(&mut self, src: &Source, from: u32, count: u32) -> Option<Vec<V>> {
        let cbv = *self.promo_plan.get(&address_place(self.x, self.scalar, src)?.0)?;
        let end = from.checked_add(4 * count)?;
        if from % 4 != 0 || end > cbv.max_bytes {
            return None;
        }
        if !cbv.raw {
            self.note_constants(src, Some(end));
        }
        let delta = match self.promo_deltas.get(&cbv.reg) {
            Some(&delta) => delta,
            None => {
                let word = self.host_word(RootType::Other(USER_PROMO_DELTAS), 0, u32::from(cbv.reg / 2));
                let entry = self.s.entry;
                let at = self.s.m.i32(12 * u32::from(cbv.reg % 2));
                let mask = self.s.m.i32(0xfff);
                let delta = self.s.m.bin(entry, Bin::LShr, word, at);
                let delta = self.s.m.bin(entry, Bin::And, delta, mask);
                self.promo_deltas.insert(cbv.reg, delta);
                delta
            }
        };
        let h = self.s.promo_cbv_handle(cbv);
        let c = self.cur;
        let mut row = None;
        let mut out = Vec::new();
        for byte in (from..end).step_by(4) {
            let r = match row {
                Some((n, r)) if n == byte / 16 => r,
                _ => {
                    let k = self.s.m.i32(byte / 16);
                    let at = self.s.m.bin(c, Bin::Add, delta, k);
                    self.s.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.s.t.cbuf_ret, 59, &[h, at])
                }
            };
            row = Some((byte / 16, r));
            out.push(self.s.m.extract(c, r, byte / 4 % 4));
        }
        Some(out)
    }

    /// The handle with `props` of the view `src` in the program's own descriptor table; none
    /// where it does not go there, or is there as another kind of view.
    pub(super) fn static_view(&mut self, src: &Source, props: (u32, u32)) -> Option<V> {
        let place = self.place(src).filter(|p| self.static_plan.places.contains(p))?;
        if self.half_views.contains(&(place.0, u32::from(place.1) * 8)) {
            return None;
        }
        if let Some(&(known, h)) = self.static_views.get(&place) {
            return (known == props).then_some(h);
        }
        let uav = props.0 & 0x1000 != 0;
        let shape = (props.0 & 0xff) as u8;
        let raw = shape == 11;
        let (comp_ty, comp_count) = if raw { (0, 0) } else { ((props.1 & 0xff) as u8, (props.1 >> 8 & 0xf) as u8) };
        // (0x6000: globally coherent and rasterizer ordered; UAVs of texture arrays stay in the
        // heap, as in LMB)
        let fits = props.0 & 0x6000 == 0
            && matches!(shape, 1 | 2 | 4 | 5 | 6 | 7 | 9 | 10 | 11)
            && !(uav && matches!(shape, 6 | 7))
            && (raw || matches!(comp_ty, 4 | 5 | 9) && (1..=4).contains(&comp_count))
            && !(self.static_plan.typed_only && (uav || raw));
        let taken = self.s.static_views.iter().filter(|v| v.0.uav == uav).count();
        let most = match (uav, self.x.native.stage) {
            (true, _) => MAX_STATIC_UAVS,
            (_, HwStage::Cs) => MAX_STATIC_SRVS_CS,
            _ => MAX_STATIC_SRVS_PS,
        };
        if !fits || taken >= most {
            return None;
        }
        self.note_slot(src);
        let view = StaticView {
            reg: taken as u8,
            table_slot: place.0,
            entry_idx: place.1,
            uav,
            shape,
            comp_ty,
            comp_count,
        };
        let h = self.s.static_view_handle(view, props);
        self.static_views.insert(place, (props, h));
        Some(h)
    }

    /// The shift ([`super::super::shader::SLOT_SHIFTS`]) of the raw view `src` from the user
    /// data, in the entry block; none for a view at no fixed place, and past the views the
    /// user data has room for.
    pub(super) fn user_shift(&mut self, src: &Source) -> Option<V> {
        if DIRECT.get() == Direct::None {
            return None;
        }
        let (slot, entry) = self.place(src)?;
        let place = (slot, u32::from(entry));
        let n = match self.view_shifts.iter().position(|&p| p == place) {
            Some(n) => n,
            None if self.view_shifts.len() < MOST_SHIFTS => {
                self.view_shifts.push(place);
                self.view_shifts.len() - 1
            }
            None => return None,
        } as u32;
        let word = self.host_word(RootType::Other(USER_VIEW_SHIFTS), 0, n / 16);
        let entry = self.s.entry;
        // (the two bits to bits 2 and 3)
        let word = match 2 * (n % 16) {
            0 => {
                let two = self.s.m.i32(2);
                self.s.m.bin(entry, Bin::Shl, word, two)
            }
            2 => word,
            at => {
                let at = self.s.m.i32(at - 2);
                self.s.m.bin(entry, Bin::LShr, word, at)
            }
        };
        let mask = self.s.m.i32(12);
        Some(self.s.m.bin(entry, Bin::And, word, mask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::{ComputeIo, PsInput, RootParam, Usage};
    use crate::{io, ir, resource, structure};

    /// `s_load_dword` (count 1 << `log`) of `at` bytes into the table at s4, to s16.
    fn load(log: u32, at: u32) -> [u32; 2] {
        [0x3D << 26 | log << 18 | 16 << 6 | 4 >> 1, 0xFA << 24 | at]
    }
    /// `s_buffer_load_dword` from the view at s16, to s8; `at` past s4 when `computed`.
    fn constant(at: u32, computed: bool) -> [u32; 2] {
        [0x3D << 26 | 8 << 18 | 8 << 6 | 16 >> 1, if computed { 4 << 25 } else { 0xFA << 24 } | at]
    }
    /// `image_load` of a 2D image at s16.
    const IMAGE: [u32; 2] = [0x3C << 26 | 1 << 8 | 1 << 3, (16 >> 2) << 16 | 1];
    /// `buffer_store_dword` to the buffer at s16.
    const STORE: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (16 >> 2) << 16];

    /// A program of `code` and `padding` more instructions, with one table at s4 whose entries
    /// are of `kinds`.
    fn program(stage: HwStage, kinds: &[ResourceType], code: &[[u32; 2]], padding: usize) -> NativeProgram {
        // (s5 = 0, v1 = v2 = 0)
        let mut words = vec![0xBE85_0380, 0x7E02_0280, 0x7E04_0280];
        words.extend(code.iter().flatten());
        words.extend(std::iter::repeat_n(0x7E06_0280, padding));
        words.push(0xBF81_0000);
        let used = kinds.iter().enumerate().map(|(n, &kind)| UsedResource {
            kind,
            root: RootType::Table,
            table_offset_dwords: 8 * n as u32,
            lower_bound: n as u32,
            stride: 0,
            dwords: 8,
            user_data: 4,
            slot: 0,
        });
        NativeProgram {
            stage,
            wave64: false,
            vgprs: 8,
            layout: vec![RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 0,
            }],
            used: used.collect(),
            io: if stage == HwStage::Ps {
                StageIo::Ps { inputs: vec![], input_addr: 0, db_shader_control: 0, cb_shader_mask: 0, patches: vec![] }
            } else {
                StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [32, 1, 1] })
            },
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    fn lowered(native: &NativeProgram, direct: Direct) -> Lowered {
        let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let st = structure::structure(&p).unwrap();
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = io::raise(&p, native).unwrap();
        let (inputs, outputs) = (vec![], vec![]);
        let parts = Parts { native, p: &p, st: &st, io: &io, res: &res, inputs, outputs, mesh_stride: 0 };
        with_direct(direct, || lower(&parts).unwrap())
    }

    /// A program that stores a constant of view 0 at `at`.
    fn reads_constant(kind: ResourceType, at: u32, computed: bool) -> NativeProgram {
        // (v0 = s8)
        let code = [load(2, 0), constant(at, computed), [0x7E00_0208, 0xBF80_0000], load(2, 32), STORE];
        program(HwStage::Cs, &[kind, ResourceType::Uav], &code, 0)
    }

    #[test]
    fn a_constant_view_read_at_fixed_offsets_is_bound_by_address() {
        let l = lowered(&reads_constant(ResourceType::Cbv, 0x44, false), Direct::All);
        assert_eq!(l.promo_cbvs, [PromoCbv { table_slot: 0, entry_idx: 0, reg: 0, max_bytes: 0x48, raw: false }]);
        let l = lowered(&reads_constant(ResourceType::Srv, 0x44, false), Direct::All);
        assert_eq!(l.promo_cbvs, [PromoCbv { table_slot: 0, entry_idx: 0, reg: 0, max_bytes: 0x48, raw: true }]);
        // Read at an offset the code computes, or past what a constant buffer shows.
        for (kind, at, computed) in [
            (ResourceType::Cbv, 0x44, true),
            (ResourceType::Cbv, PROMO_CBV_MAX_BYTES, false),
        ] {
            assert!(lowered(&reads_constant(kind, at, computed), Direct::All).promo_cbvs.is_empty());
        }
        let l = lowered(&reads_constant(ResourceType::Cbv, 0x44, false), Direct::NoConstants);
        assert!(l.promo_cbvs.is_empty() && !l.flat_tables.is_empty());
    }

    #[test]
    fn a_table_read_at_fixed_entries_is_bound_as_constants() {
        use super::super::super::shader::SLOT_TABLES;
        let near = program(HwStage::Cs, &[ResourceType::Uav; 4], &[load(2, 3 * 32), STORE], 0);
        let l = lowered(&near, Direct::All);
        assert_eq!((&l.flat_tables[..], &l.view_shifts[..]), (&[(0, 4)][..], &[(0, 3)][..]));
        assert!(l.root_srvs.is_empty());
        // Past what a constant buffer of words shows, and with nothing bound directly.
        let far = program(HwStage::Cs, &[ResourceType::Uav], &[load(2, 32 * FLAT_TABLE_MAX_ENTRIES), STORE], 0);
        for l in [lowered(&far, Direct::All), lowered(&near, Direct::None)] {
            assert!(l.flat_tables.is_empty() && l.view_shifts.is_empty());
            assert!(l.root_srvs.contains(&SLOT_TABLES));
        }
    }

    #[test]
    fn a_long_program_of_many_views_has_them_in_a_table_of_its_own() {
        let images = |stage, n: usize, padding| {
            let mut kinds = vec![ResourceType::Srv; n];
            kinds.push(ResourceType::Uav);
            let mut code: Vec<_> = (0..n as u32).flat_map(|n| [load(3, 32 * n), IMAGE]).collect();
            code.extend([load(2, 32 * n as u32), STORE]);
            program(stage, &kinds, &code, padding)
        };
        let l = lowered(&images(HwStage::Cs, 11, 700), Direct::All);
        assert_eq!(l.static_views.len(), 12);
        assert!(l.static_views.iter().all(|v| l.slot_views.contains(&(0, v.entry_idx.into()))));
        assert!(l.static_views[..11].iter().all(|v| !v.uav && v.shape == 2) && l.static_views[11].uav);
        assert_eq!(lowered(&images(HwStage::Ps, 64, 150), Direct::All).static_views.len(), 65);
        // Too short, too few views, more than a table holds.
        for p in [
            images(HwStage::Cs, 11, 100),
            images(HwStage::Cs, 10, 700),
            images(HwStage::Cs, 33, 700),
            images(HwStage::Ps, 65, 150),
        ] {
            assert!(lowered(&p, Direct::All).static_views.is_empty());
        }
        // A pixel program of meshes, whose table the host would fill for every draw.
        let mut mesh = images(HwStage::Ps, 20, 300);
        let StageIo::Ps { inputs, .. } = &mut mesh.io else { unreachable!() };
        let input = PsInput {
            usage: Usage::Generic,
            row: 0,
            mask: 15,
            attr: 0,
            flat: false,
            fp16: false,
            pack2: false,
            row2: 0,
        };
        inputs.extend([input; 4]);
        assert!(lowered(&mesh, Direct::All).static_views.is_empty());
    }
}
