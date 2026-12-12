//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. Entries go through
//! `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{DirectConstant, HostShader, StaticSampler, UserData};
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`larp_shader::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the translation settings it runs with (the loop limit and the
/// clean-up passes).
fn build_hash_with(limit: u32, shader_opt: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for source in larp_shader::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
        hash.update(&(source.len() as u64).to_le_bytes());
        hash.update(source.as_bytes());
    }
    hash.update(env!("CARGO_PKG_VERSION").as_bytes());
    hash.update(&limit.to_le_bytes());
    // And which clean-up passes ran over the translated code.
    hash.update(&shader_opt.to_le_bytes());
    *hash.finalize().as_bytes()
}

fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = larp_shader::emit::loop_limit();
        build_hash_with(limit, larp_shader::emit::shader_opt())
    })
}

/// The translation of a console shader container, from the cache when
/// there is one; `rules` gives the digest of the rules by hash that apply
/// to it (`larp_shader::emit::rules_for`).
pub(crate) fn host_shader(container: &[u8], rules: impl FnOnce() -> [u8; 32]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| timed(c, |c| larp_shader::emit::translate(c).map_err(|e| e.to_string()));
    translation(container, rules, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(
    container: &[u8],
    rules: impl FnOnce() -> [u8; 32],
) -> Result<HostShader, String> {
    let translate = |c: &[u8]| timed(c, |c| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string()));
    translation(container, rules, "shader-quad-mask.dxil", translate)
}

/// The translation of a console shader container with every table constant
/// view read through the lists (`larp_shader::emit::translate_with_lists`),
/// from the cache when there is one: an entry of its own, beside the
/// program's translation.
pub(crate) fn host_shader_with_lists(container: &[u8], rules: impl FnOnce() -> [u8; 32]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| timed(c, |c| larp_shader::emit::translate_with_lists(c).map_err(|e| e.to_string()));
    translation(container, rules, "shader-lists.dxil", translate)
}

fn translation(
    container: &[u8],
    rules: impl FnOnce() -> [u8; 32],
    id: &'static str,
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

/// The cache entry's converter: the build, rules and
/// container in ([`KEYED`] bytes before the container), the encoded
/// translation out.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts; 2 had no
        // `direct_constants`.
        3
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build and the rules.
const KEYED: usize = 32 + 32;

/// `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &rules[..], container];
    let converter = Translate {
        id,
        translate,
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(decode) {
            return Ok(shader);
        }
        let _ = std::fs::remove_file(&path);
    }
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH2";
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
    word(&mut out, s.direct_constants.len() as u32);
    for d in &s.direct_constants {
        for value in [u32::from(d.root_slot), u32::from(d.table_param), d.entry, d.end] {
            word(&mut out, value);
        }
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
    let n = r.word()? as usize;
    let mut direct_constants = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        direct_constants.push(DirectConstant {
            root_slot: u8::try_from(r.word()?).ok().filter(|&s| larp_shader::emit::is_direct_constant_slot(s))?,
            table_param: u8::try_from(r.word()?).ok()?,
            entry: r.word()?,
            // (The host keeps that many bytes readable: none read is no entry's.)
            end: r.word().filter(|end| (1..=1 << 16).contains(end))?,
        });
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
        direct_constants,
    })
}

