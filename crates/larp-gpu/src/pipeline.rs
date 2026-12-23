//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use larp_shader::emit::Direct;

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// A program in the title's dependent depth/culling chain
    /// (`crate::cullfirst`).
    pub(crate) cull: bool,
    /// It draws the title's shadows (`crate::cullfirst::draws_shadows`).
    pub(crate) shadow: bool,
    container: Vec<u8>,
    translated: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
    /// The translations that bind less by themselves ([`Shader::bound_as`]): the program's and
    /// its quad mask variant's, each without constants bound by address, then with nothing.
    less: [[OnceLock<Option<Translated>>; 2]; 2],
    /// Not 0 in a pixel program's variant for float render targets at these slots
    /// ([`float_variant`]): its translations make their exports there as the console's.
    pub(crate) floats: u16,
    /// The digest of the rules by hash that apply to it ([`Shader::rules`]).
    rules: OnceLock<[u8; 32]>,
    /// Whether this compute shader is one of the ray-tracing structure builder's
    /// ([`of_builder`]), cached once on first pipeline creation.
    builder: OnceLock<bool>,
    /// Whether its code can store anything ([`Shader::stores_anything`]).
    stores_any: OnceLock<bool>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);


/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shader_hashed(stage, bytes, blake3::hash(bytes))
}

/// `full` was computed from these bytes, not from a pipeline's short recorded name.
fn shader_hashed(stage: &'static str, bytes: &[u8], full: blake3::Hash) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                cull: crate::cullfirst::of_container(stage, bytes),
                shadow: crate::cullfirst::draws_shadows(bytes),
                container: bytes.to_vec(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                less: Default::default(),
                floats: 0,
                rules: OnceLock::new(),
                builder: OnceLock::new(),
                stores_any: OnceLock::new(),
            })
        })
        .clone()
}

/// The variants of pixel programs for float targets, by program hash and slots.
static FLOAT_VARIANTS: Mutex<Option<HashMap<(String, u16), Arc<Shader>>>> = Mutex::new(None);

/// The variant of pixel program `ps` for a pipeline whose render targets at the slots in
/// `mask` hold floats (16-bit ones in its low byte, 32-bit ones in its high byte): the same
/// program (same hash, so the same rules and replacement), translated for those targets
/// (`larp_shader::emit::with_float_exports`). Shared by every pipeline with that program
/// and those slots. From Kelvaroq (`pipeline/host/fp16_exports.rs`).
pub(crate) fn float_variant(ps: &Arc<Shader>, mask: u16) -> Arc<Shader> {
    let mut variants = FLOAT_VARIANTS.lock().unwrap_or_else(|e| e.into_inner());
    variants
        .get_or_insert_with(HashMap::new)
        .entry((ps.hash.clone(), mask))
        .or_insert_with(|| {
            Arc::new(Shader {
                stage: ps.stage,
                hash: ps.hash.clone(),
                cull: ps.cull,
                shadow: ps.shadow,
                container: ps.container.clone(),
                translated: OnceLock::new(),
                quad: OnceLock::new(),
                less: Default::default(),
                floats: mask,
                rules: OnceLock::new(),
                builder: OnceLock::new(),
                stores_any: OnceLock::new(),
            })
        })
        .clone()
}

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Binding plan derived from this translated shader, initialized lazily
    /// after any `shader_replace::apply` mutation and shared across pipelines.
    plan: OnceLock<Arc<host::Plan>>,
    /// The BLAKE3 of `host.dxil` ([`Translated::dxil_digest`]).
    dxil_digest: OnceLock<[u8; 32]>,
}

impl Translated {
    /// Returns the shared binding [`host::Plan`] for this shader, building it
    /// once on first use (after any `shader_replace::apply` mutation).
    /// `hash`: the title's program's ([`Shader::hash`]).
    pub(crate) fn plan(&self, hash: &str) -> Arc<host::Plan> {
        Arc::clone(self.plan.get_or_init(|| Arc::new(host::Plan::of(self, hash))))
    }

    /// The BLAKE3 of its DXIL, made once on first use (after any
    /// `shader_replace::apply` mutation), for the names of its pipelines.
    pub(crate) fn dxil_digest(&self) -> [u8; 32] {
        *self.dxil_digest.get_or_init(|| *blake3::hash(&self.host.dxil).as_bytes())
    }
}

impl Shader {
    /// The name of its program, as the title's container has it (`crate::cullfirst`).
    pub(crate) fn program(&self) -> Option<&str> {
        crate::cullfirst::program_name(&self.container).map(crate::cullfirst::bare)
    }

    /// Whether its code can store anything a later pass, a later frame or
    /// the title's CPU may read: a store or atomic to a buffer, to title
    /// memory by address, or to a texture through unordered access
    /// ([`classify_stores`]); true when its code is not known. From the
    /// translation when that is made, else from the console programs alone,
    /// so asking makes no translation.
    pub(crate) fn stores_anything(&self) -> bool {
        *self.stores_any.get_or_init(|| match self.translated.get() {
            Some(Some(t)) => t.stores || t.stores_by_address || t.stores_images,
            _ => container_stores(&self.container),
        })
    }

    /// The digest of the rules by hash that apply to its program
    /// (`larp_shader::emit::rules_for`), made on first use from its
    /// container's console programs. (A made stage's name is not a hash; it
    /// has no container, so no rules.)
    fn rules(&self, programs: &[larp_shader::NativeProgram]) -> [u8; 32] {
        *self.rules.get_or_init(|| {
            let h = u64::from_str_radix(&self.hash, 16).unwrap_or_default();
            larp_shader::emit::rules_for(&self.container, h, programs)
        })
    }

    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let mut done = translate(self, false, self.direct());
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(_) = &done
                    && let Some(t) = untranslated(&self.container, &self.hash, self.stage)
                {
                    done = Ok(t);
                    without = true;
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        let applied = crate::shader_replace::apply(&self.hash, self.stage, &mut t.host);
                        t.replaced = applied.is_some();
                        if without && applied.is_none() {
                            done = Err("it does not translate, and its replacement was refused".to_owned());
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                match &done {
                    Ok(_) => (),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole.
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        self.quad
            .get_or_init(|| {
                if self.stage != "pixel" || self.translated()?.replaced {
                    return None;
                }
                translate(self, true, self.direct()).ok()
            })
            .as_ref()
    }

    /// What its first translation may bind without the view heap: everything, but for a
    /// program with a replacement (`shader_replace::replaces`).
    fn direct(&self) -> Direct {
        if crate::shader_replace::replaces(&self.hash, self.stage) { Direct::None } else { Direct::All }
    }

    /// [`Shader::translated`], or with `quad` [`Shader::quad_translated`], that binds no more
    /// than `direct` says: what a pipeline whose root signature has no room for all its
    /// stages bind runs (`host::HostPipeline::new`).
    pub(crate) fn bound_as(&self, quad: bool, direct: Direct) -> Option<&Translated> {
        let t = if quad { self.quad_translated() } else { self.translated() }?;
        let h = &t.host;
        let constants = !h.promo_cbvs.is_empty();
        let (more, k) = match direct {
            Direct::All => (false, 0),
            Direct::NoConstants => (constants, 0),
            Direct::None => (
                constants || !h.flat_tables.is_empty() || !h.static_views.is_empty() || !h.view_shifts.is_empty(),
                1,
            ),
        };
        if !more {
            return Some(t);
        }
        self.less[usize::from(quad)][k].get_or_init(|| translate(self, quad, direct).ok()).as_ref()
    }
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let host = match larp_shader::emit::quad_mask_ps(&first.translated()?.host.dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        plan: OnceLock::new(),
        dxil_digest: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        cull: false,
        shadow: false,
        container: Vec::new(),
        translated,
        quad: OnceLock::new(),
        less: Default::default(),
        floats: 0,
        rules: OnceLock::new(),
        builder: OnceLock::new(),
        stores_any: OnceLock::new(),
    }))
}

/// [`Shader::stores_anything`] of a container not translated: whether its
/// console programs can store anything ([`classify_stores`]); true when
/// they cannot be read, as [`translate`] takes a container without them.
fn container_stores(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC};
    let Ok(c) = Container::parse(container) else {
        return true;
    };
    let Some(part) = c.part(FourCC::DXIL) else {
        return true;
    };
    let Ok(programs) = larp_shader::native_programs(part.data) else {
        return true;
    };
    let (stores, stores_by_address, stores_images) = classify_stores(&programs);
    stores || stores_by_address || stores_images
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(container: &[u8], hash: &str, stage: &str) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `s`'s container, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`); either for the float targets `s`
/// is the variant of ([`float_variant`]). `direct`: what it may bind without the view heap.
fn translate(s: &Shader, quad_masked: bool, direct: Direct) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    let container = &s.container[..];
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container, || s.rules(&programs), quad_masked, s.floats, direct)?;
    Ok(native_half(host, programs))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let (stores, stores_by_address, stores_images) = classify_stores(&programs);
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated {
        host,
        used,
        stores,
        stores_by_address,
        stores_images,
        threads,
        replaced: false,
        plan: OnceLock::new(),
        dxil_digest: OnceLock::new(),
    }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use larp_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    *shader.builder.get_or_init(|| {
        let Ok(c) = Container::parse(&shader.container) else {
            return false;
        };
        c.part(FourCC::DXIL)
            .and_then(|part| larp_shader::native_programs(part.data).ok())
            .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
    })
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Single-pass classification of all three write properties across a container's
/// console programs: `(stores, stores_by_address, stores_images)`.
///
/// Decodes each program's GFX10 bytecode once (instead of three separate full
/// decodes), skips opcode-name lookup on encodings that can never store, and
/// short-circuits as soon as all three flags are `true`.
///
/// - `stores`: buffer, typed-buffer, scalar-memory, flat or global store/atomic
///   (excluding scratch), an indirect jump (`s_setpc_b64` / `s_swappc_b64`), or
///   unknown/undecodable instructions.
/// - `stores_by_address`: scalar-memory, flat or global store/atomic (excluding
///   scratch), an indirect jump, or unknown/undecodable instructions.
/// - `stores_images`: image (`Mimg`) store/atomic, or unknown/undecodable
///   instructions.
fn classify_stores(programs: &[larp_shader::NativeProgram]) -> (bool, bool, bool) {
    if programs.is_empty() {
        return (true, true, true);
    }
    let (mut buf_stores, mut addr_stores, mut img_stores) = (false, false, false);
    for program in programs {
        let (b, a, im) = classify_program_stores(&program.code);
        buf_stores |= b;
        addr_stores |= a;
        img_stores |= im;
        if buf_stores && addr_stores && img_stores {
            break;
        }
    }
    (buf_stores, addr_stores, img_stores)
}

fn classify_program_stores(code: &[u8]) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(decoded) = decode(code) else {
        return (true, true, true);
    };
    let (mut buf_stores, mut addr_stores, mut img_stores) = (false, false, false);
    for i in &decoded {
        match i.encoding {
            Encoding::Smem | Encoding::Flat | Encoding::Global if !addr_stores => {
                let writes = i.name().is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                });
                if writes {
                    buf_stores = true;
                    addr_stores = true;
                }
            }
            Encoding::Mubuf | Encoding::Mtbuf if !buf_stores => {
                let writes = i.name().is_none_or(|n| {
                    (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
                });
                if writes {
                    buf_stores = true;
                }
            }
            Encoding::Sop1 if !addr_stores => {
                let indirect = i.name().is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64"));
                if indirect {
                    buf_stores = true;
                    addr_stores = true;
                }
            }
            Encoding::Mimg if !img_stores => {
                let writes = i.name().is_none_or(|n| n.contains("store") || n.contains("atomic"));
                if writes {
                    img_stores = true;
                }
            }
            _ => {}
        }
        if buf_stores && addr_stores && img_stores {
            break;
        }
    }
    (buf_stores, addr_stores, img_stores)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline(this: This) -> Option<Arc<host::HostPipeline>> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Whether the quad mask variant of a title pipeline, asked for before
/// ([`quad_pipeline`]), cannot be made: that answer is final.
pub(crate) fn quad_refused(this: This) -> bool {
    pipeline(this).quad.get().is_some_and(|p| p.refused())
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
    });
    object::hand_out(pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes before the next subobject.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Bytes of a subobject the reader uses, excluding its trailing alignment.
/// Blend and sample-description subobjects are padded to 8 bytes for the next
/// subobject, but the final subobject need not include that padding.
fn subobject_data_size(kind: u32, padded_size: usize) -> usize {
    let data_size = match kind {
        8 => std::mem::size_of::<windows::Win32::Graphics::Direct3D12::D3D12_BLEND_DESC>(),
        17 => std::mem::size_of::<windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC>(),
        _ => return padded_size,
    };
    4 + data_size
}

/// The exclusive end of a subobject. A missing alignment tail is allowed
/// only when the subobject's data ends exactly at the end of the stream.
fn subobject_end(at: usize, padded_size: usize, data_size: usize, total: usize) -> Option<usize> {
    let data_end = at.checked_add(data_size)?;
    let padded_end = at.checked_add(padded_size)?;
    if padded_end <= total {
        Some(padded_end)
    } else {
        (data_end == total).then_some(data_end)
    }
}
/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while desc
        .size
        .checked_sub(at)
        .is_some_and(|remaining| remaining >= 8)
    {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        let data_size = subobject_data_size(kind, size);
        let Some(end) = subobject_end(at, size, data_size, desc.size) else {
            tracing::warn!(
                kind,
                at,
                size,
                data_size,
                total = desc.size,
                "pipeline subobject: truncated, the description is rejected"
            );
            return E_INVALIDARG;
        };
        if let Some(stage) = stage {
            // SAFETY: `subobject_end` checked that the shader subobject fits
            // in the stream, with its bytecode at +8 (which the stream does
            // not align: read unaligned, larpcity@e221ce2ad, #5473).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: the subobject's data bytes, `data_size`, were checked above.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), data_size);
            }
        }
        at = end;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

pub(crate) mod blobs;
pub(crate) use blobs::{WindowsIdentity, set_windows_identity};
mod created;
mod firstbind;
pub(crate) mod host;
mod make;
mod manifest;
mod roots;

/// Whether a pipeline contains any shader in the dependent culling chain.
pub(crate) fn requires_cull_wait(shaders: &[Arc<Shader>]) -> bool {
    shaders.iter().any(|shader| shader.cull)
}
pub(crate) mod samplers;

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}



/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

/// Whether the title is kept at its menu while its pipelines are made
/// (`make::holding_input`).
pub fn holding_input() -> bool {
    make::holding_input()
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

