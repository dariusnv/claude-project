//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again, and a
//! translation whose entry cannot be written is used all the same.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;

use larp_pipeline::{Cache, CacheKey};
use larp_shader::emit::{Direct, HostShader, PromoCbv, StaticSampler, StaticView, UserData};
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();

/// The translations, in the packs of `pack` under the cache's folder
/// (`crate::pipeline::blobs::Pack`, as the pipelines' blobs are kept): some
/// 19,000 files of their own made a cold start open, and the scanner look
/// at, each of them. An entry still in a file of its own from an earlier
/// run is read there and added to the packs.
static PACK: OnceLock<std::sync::Arc<crate::pipeline::blobs::Pack>> = OnceLock::new();

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    if crate::hdr::display_info().is_some() {
        larp_shader::emit::hdr_join::enable();
    }
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = PACK.set(crate::pipeline::blobs::Pack::open(&cache.root().join("pack")));
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// What identifies this translator: the BLAKE3 of the code of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]) and of this file (the entries' encoding), and of
/// the translation settings it runs with (the loop limit and the clean-up passes). The code
/// alone (`larp_shader::code_only`): an edit of a comment or of the layout of a source, and a
/// new package version over the same code, translate the same, so they keep every entry.
fn build_hash_with(limit: u32, shader_opt: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
        let code = larp_shader::code_only::code_only(source);
        hash.update(&(code.len() as u64).to_le_bytes());
        hash.update(&code);
    }
    hash.update(&limit.to_le_bytes());
    // And which clean-up passes ran over the translated code.
    hash.update(&shader_opt.to_le_bytes());
    *hash.finalize().as_bytes()
}

fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        build_hash_with(limit, larp_shader::emit::shader_opt() ^ larp_shader::emit::tmp_off().wrapping_mul(0x9e37_79b1))
    })
}

/// The translation of a console shader container, from the cache when
/// there is one; `rules` gives the digest of the rules by hash that apply
/// to it (`larp_shader::emit::rules_for`). With `quad_masked`, a pixel program's quad mask
/// variant (`larp_shader::emit::translate_quad_masked`); with `floats` not 0, the variant
/// for float targets at those slots (`larp_shader::emit::with_float_exports`). Each
/// variant is an entry of its own, beside the program's translation, and so is a program
/// that binds less than it could by `direct` (`larp_shader::emit::with_direct`).
pub(crate) fn host_shader(
    container: &[u8],
    rules: impl FnOnce() -> [u8; 32],
    quad_masked: bool,
    floats: u16,
    direct: Direct,
) -> Result<HostShader, String> {
    let translate = |c: &[u8]| {
        timed(c, |c| {
            larp_shader::emit::with_direct(direct, || {
                larp_shader::emit::with_float_exports(floats, || {
                    if quad_masked {
                        larp_shader::emit::translate_quad_masked(c)
                    } else {
                        larp_shader::emit::translate(c)
                    }
                })
            })
            .map_err(|e| e.to_string())
        })
    };
    let id = match (quad_masked, floats) {
        (false, 0) => "shader".to_owned(),
        (true, 0) => "shader-quad-mask".to_owned(),
        (false, mask) => format!("shader-floats-{mask:04x}"),
        (true, mask) => format!("shader-quad-mask-floats-{mask:04x}"),
    } + match direct {
        Direct::All => ".dxil",
        Direct::NoConstants => "-no-constants.dxil",
        Direct::None => "-heap.dxil",
    };
    translation(container, rules, &id, translate)
}

fn translation(
    container: &[u8],
    rules: impl FnOnce() -> [u8; 32],
    id: &str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            &rules(),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// `translate`, counted and timed for the frame log.
fn timed(c: &[u8], translate: impl Fn(&[u8]) -> Result<HostShader, String>) -> Result<HostShader, String> {
    let _time = crate::perf::timed(crate::perf::Work::Translate, crate::perf::Count::Translations);
    translate(c)
}

/// `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`). The entry's key: `id` (the
/// translation or its quad mask variant), the build, the rules and the container.
fn cached(
    cache: &Cache,
    id: &str,
    build: &[u8; 32],
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String>,
) -> Result<HostShader, String> {
    // Version 1 did not distinguish translations made for 32-lane hosts.
    let key = CacheKey::new(id, 2, &[&build[..], &rules[..], container]);
    let pack = PACK.get();
    let name = &key.to_hex()[..32];
    if let Some(shader) = pack.and_then(|pack| pack.bytes(name)).and_then(decode) {
        return Ok(shader);
    }
    // In a file of its own (an earlier run's): moved into the packs.
    if let Some((bytes, shader)) = std::fs::read(cache.path_for(&key)).ok().and_then(|b| decode(b.clone()).map(|s| (b, s))) {
        if let Some(pack) = pack {
            pack.append(name, &bytes, pack.contains(name));
        }
        return Ok(shader);
    }
    // The translation is the caller's whether or not its entry can be written: a shader
    // without one has its pipelines' draws dropped until the game ends (`pipeline`), and a
    // write may fail for a moment (a full disk, a scanner holding the file).
    let shader = translate(container)?;
    let entry = encode(&shader);
    if let Some(pack) = pack {
        // (One there that cannot be read whole is written over.)
        pack.append(name, &entry, pack.contains(name));
    } else if let Err(e) = cache.store(&key, &entry) {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(error = %format!("{e:#}"), "shader cache: an entry was not written, the translation is used without it")
        });
    }
    Ok(shader)
}

/// Writes the packs' index if an entry was added since it was last
/// written (with the pipelines' blobs' index).
pub(crate) fn flush_index() {
    if let Some(pack) = PACK.get() {
        pack.flush_index();
    }
}

const MAGIC: &[u8; 4] = b"VSH3";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// The DXIL first, so that a read entry's buffer becomes the DXIL where it
/// is ([`decode`]); then the other fields as little-endian words and
/// length-prefixed lists; last the DXIL's length and [`MAGIC`].
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = s.dxil.clone();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    for list in [&s.flat_tables, &s.view_shifts] {
        word(&mut out, list.len() as u32);
        for &(slot, n) in list {
            word(&mut out, u32::from(slot));
            word(&mut out, n);
        }
    }
    word(&mut out, s.promo_cbvs.len() as u32);
    for c in &s.promo_cbvs {
        for v in [u32::from(c.table_slot), u32::from(c.entry_idx), u32::from(c.reg), c.max_bytes, u32::from(c.raw)] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_views.len() as u32);
    for v in &s.static_views {
        out.extend([v.reg, v.table_slot, u8::from(v.uav), v.shape, v.comp_ty, v.comp_count]);
        out.extend(v.entry_idx.to_le_bytes());
    }
    word(&mut out, s.dxil.len() as u32);
    out.extend(MAGIC);
    out
}

fn decode(mut bytes: Vec<u8>) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let (rest, magic) = bytes.split_last_chunk::<4>()?;
    let (rest, len) = rest.split_last_chunk::<4>()?;
    let len = u32::from_le_bytes(*len) as usize;
    if magic != MAGIC || len > rest.len() {
        return None;
    }
    let mut r = Reader(&rest[len..]);
    let stage = *STAGES.get(r.word()? as usize)?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let mut lists = [Vec::new(), Vec::new()];
    for list in &mut lists {
        for _ in 0..r.word()? {
            list.push((u8::try_from(r.word()?).ok()?, r.word()?));
        }
    }
    let [flat_tables, view_shifts] = lists;
    let mut promo_cbvs = Vec::new();
    for _ in 0..r.word()? {
        promo_cbvs.push(PromoCbv {
            table_slot: u8::try_from(r.word()?).ok()?,
            entry_idx: u16::try_from(r.word()?).ok()?,
            reg: u8::try_from(r.word()?).ok()?,
            max_bytes: r.word()?,
            raw: r.word()? != 0,
        });
    }
    let mut static_views = Vec::new();
    for _ in 0..r.word()? {
        let &[reg, table_slot, uav, shape, comp_ty, comp_count, lo, hi] = r.take(8)? else {
            return None;
        };
        let entry_idx = u16::from_le_bytes([lo, hi]);
        static_views.push(StaticView { reg, table_slot, entry_idx, uav: uav != 0, shape, comp_ty, comp_count });
    }
    if !r.0.is_empty() {
        return None;
    }
    bytes.truncate(len);
    Some(HostShader {
        stage,
        dxil: bytes,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        half_views,
        constant_reads,
        slot_views,
        flat_tables,
        promo_cbvs,
        static_views,
        view_shifts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_keeps_what_the_program_binds_without_the_view_heap() {
        let shader = HostShader {
            stage: HwStage::Cs,
            dxil: vec![1, 2, 3],
            user_data: vec![UserData { index: 4, slot: 0, root: RootType::Other(larp_shader::emit::USER_PROMO_DELTAS), dword: 1 }],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: vec![1],
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            half_views: Vec::new(),
            constant_reads: Vec::new(),
            slot_views: vec![(2, 7)],
            flat_tables: vec![(2, 41), (3, 1)],
            promo_cbvs: vec![PromoCbv { table_slot: 2, entry_idx: 40, reg: 3, max_bytes: 65_280, raw: true }],
            static_views: vec![
                StaticView { reg: 0, table_slot: 2, entry_idx: 300, uav: false, shape: 11, comp_ty: 0, comp_count: 0 },
                StaticView { reg: 0, table_slot: 3, entry_idx: 0, uav: true, shape: 2, comp_ty: 9, comp_count: 4 },
            ],
            view_shifts: vec![(2, 300)],
        };
        assert_eq!(decode(encode(&shader)), Some(shader));
    }
}
