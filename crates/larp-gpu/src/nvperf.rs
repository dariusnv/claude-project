//! The card's own counters over a session: how busy each of its units was
//! (shader cores, texture units, both caches, memory, ray tracing cores,
//! raster and output), as a share of what the unit can do, every
//! [`INTERVAL_NS`] of the card's time. With the pass profiler's times
//! ([`crate::gpuprof`]) this says whether a slow stretch was the card at
//! its limit, and which limit, or the card waiting.
//!
//! The numbers come from NVIDIA's Nsight Perf library, which is not ours
//! and is not in the repository: `nvperf_grfx_host.dll` is looked for in
//! `nvperf\` beside `larp.exe`, and where the folder is absent nothing
//! here runs. This file declares, from the library's headers, only the
//! calls it makes; each takes one structure whose first member is the
//! structure's size up to its last member.
//!
//! The card samples itself on its own clock, and no call is made from the
//! threads that record or present. The frame log's thread reads what the
//! card wrote a few times a second, turns the card to its next set of
//! counters (see [`Sampler`]: every metric the card has is read, a set at
//! a time) and writes
//! `perf-<date>-<time>.hw.bin` beside the log (`tools/gpuprof.py` reads
//! it):
//!
//! ```text
//! "LARPHW01", u32 interval in ns, u32 values, then per value u16 length
//! and its name; u32 turns, then per turn u32 count and the u32 numbers
//! of the values its samples hold; then records, each u8 kind, u32
//! length and its body:
//!   1 clock   f64 seconds into the session, u64 the card's clock (ns)
//!   2 sample  u16 turn, u64 start and u64 end on the card's clock, f32
//!             per value of the turn
//! ```
//!
//! The sampler says how busy the card was at each moment, not what for,
//! and takes only the metrics that fit one configuration each. A range
//! capture ([`ranges`], F8) is the other half: every metric the card has
//! for each pass and each draw of a frame, the sampler's session lent to
//! it for the seconds it takes.
//!
//! The driver lets one program at a time read the counters, and only an
//! administrator unless NVIDIA Control Panel's "Manage GPU Performance
//! Counters" (Developer) allows all users.

use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// The card's time between samples, ns.
const INTERVAL_NS: u32 = 1_000_000;
/// Samples the card may hold unread, and ours: two seconds.
const SAMPLES: u32 = 2000;
/// Frames between reads.
const EVERY: u32 = 32;

/// A structure of the library's: `size` first, then the members named,
/// the last apart since the size runs to its end.
macro_rules! params {
    ($name:ident { $($field:ident: $kind:ty),* } $last:ident: $last_kind:ty) => {
        #[repr(C)]
        struct $name {
            size: usize,
            $($field: $kind,)*
            $last: $last_kind,
        }
        impl $name {
            fn new() -> Self {
                // SAFETY: numbers and pointers only, for which all zeroes is a value.
                let mut p: Self = unsafe { std::mem::zeroed() };
                p.size = std::mem::offset_of!($name, $last) + std::mem::size_of::<$last_kind>();
                p
            }
        }
    };
}

pub(crate) mod ranges;

// `nvperf_host.h`, `nvperf_target.h`, `nvperf_device_host.h` and
// `nvperf_device_target.h` of 2026.3, the `_Params` structure of the call
// named beside each. A device left at zero is the one card.
params!(Init {} private: usize); // InitializeHost, InitializeTarget, D3D12_LoadDriver
params!(Names { private: usize, device: usize, device_name: *const c_char } chip: *const c_char);
params!(Supported { private: usize, device: usize, supported: u8, architecture: u32, sli: u32, vgpu: u32, confidential: u32, cmp: u32, wsl: u32 } sku: u32);
params!(Availability { private: usize, device: usize, bytes: usize } image: *mut u8);
params!(Device { private: usize } device: usize); // StartSampling, StopSampling, EndSession
params!(RecordSize { private: usize, device: usize, config: *const u8, config_bytes: usize, samples: usize } bytes: usize);
params!(Begin { private: usize, device: usize, ranges: usize, triggers: *const u32, trigger_count: usize, interval: u64, record_bytes: usize } append: u32);
params!(SetConfig { private: usize, device: usize, config: *const u8, config_bytes: usize } pass: usize);
params!(Status { private: usize, device: usize, ask_unread: u8, ask_overflow: u8, ask_write: u8, ask_read: u8, total: usize, unread: usize, overflow: u8, write: usize } read: usize);
params!(Decode { private: usize, device: usize, image: *mut u8, image_bytes: usize, bytes: usize, from: u64, to: u64, stopped: u32, merged: usize } consumed: usize);
params!(Acknowledge { private: usize, device: usize } bytes: usize);
params!(GpuTime { private: usize, device: usize } timestamp: u64);
params!(ImageOptions { prefix: *const u8, prefix_bytes: usize, samples: u32 } append: u32);
params!(ImageSize { private: usize, device: usize, options: *const ImageOptions } bytes: usize);
params!(ImageInit { private: usize, device: usize, options: *const ImageOptions, image: *mut u8 } bytes: usize);
params!(SampleTime { private: usize, image: *const u8, range: usize, start: u64 } end: u64);
params!(Info { private: usize, image: *const u8, bytes: usize, total: usize, populated: usize } completed: usize);
params!(TriggerCount { private: usize, image: *const u8, bytes: usize, range: usize } count: u32);
params!(ConfigCreate { private: usize, chip: *const c_char, activity: u32 } config: *mut c_void);
params!(ConfigAvailability { private: usize, config: *mut c_void } image: *const u8);
params!(Domains { private: usize, config: *mut c_void, count: usize } domains: *mut u32); // also Begin- and EndPassGroup
params!(AddCounters { private: usize, to: *mut c_void, request_bytes: usize, count: usize } requests: *const CounterRequest);
params!(Handle { private: usize } handle: *mut c_void); // GenerateConfigImage and the three Destroy
params!(Bytes { private: usize, handle: *mut c_void, allocated: usize, buffer: *mut u8 } copied: usize);
params!(BuilderCreate { private: usize, builder: *mut c_void } chip: *const c_char);
params!(Passes { private: usize, config: *const u8 } passes: usize);
params!(Schedulable { private: usize, config: *mut c_void, request_bytes: usize, count: usize, requests: *const CounterRequest, no_more_passes: u8 } schedulable: u8);
params!(ScratchSize { private: usize, chip: *const c_char, bytes: usize } cached: usize);
params!(EvaluatorInit { private: usize, scratch: *mut u8, scratch_bytes: usize, chip: *const c_char, image: *const u8, image_bytes: usize, evaluator: *mut c_void, cached: usize, availability: *const u8 } availability_bytes: usize);
params!(MetricNames { private: usize, evaluator: *mut c_void, kind: u8, names: *const c_char, begins: *const usize } count: usize);
params!(Dependencies { private: usize, evaluator: *mut c_void, requests: *const EvalRequest, count: usize, request_bytes: usize, stride: usize, raw: *mut *const c_char, raw_count: usize, optional: *mut *const c_char } optional_count: usize);
params!(Attributes { private: usize, evaluator: *mut c_void, image: *const u8 } bytes: usize);
params!(Evaluate { private: usize, evaluator: *mut c_void, requests: *const EvalRequest, count: usize, request_bytes: usize, stride: usize, image: *const u8, image_bytes: usize, range: usize, reserved: u8 } values: *mut f64);

/// `NVPW_MetricEvalRequest`: a metric as the evaluator knows it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EvalRequest {
    index: usize,
    kind: u8,
    rollup: u8,
    submetric: u16,
}
const EVAL_REQUEST_BYTES: usize = std::mem::offset_of!(EvalRequest, submetric) + 2;

/// `NVPW_RawCounterRequest`: a counter a metric is made from.
#[repr(C)]
struct CounterRequest {
    private: usize,
    name: *const c_char,
    /// 0: the library chooses where it is counted.
    domain: u32,
    keep_instances: u8,
}
const COUNTER_REQUEST_BYTES: usize = std::mem::offset_of!(CounterRequest, keep_instances) + 1;

/// The forms a metric of each of the library's three kinds is written in
/// (rollup, submetric and the library's suffix for the two): a counter as
/// its count and as a share of its peak, a ratio as it is, a throughput
/// as a share of its peak.
const FORMS: [&[(u8, u16, &str)]; 3] =
    [&[(3, 0, ".sum"), (0, 16, ".avg.pct_of_peak_sustained_elapsed")], &[(0, 21, ".ratio")], &[(0, 16, ".avg.pct_of_peak_sustained_elapsed")]];

/// `NVPA_ACTIVITY_KIND_REALTIME_SAMPLED`.
const SAMPLED: u32 = 2;
/// `NVPW_GPU_PERIODIC_SAMPLER_TRIGGER_SOURCE_GPU_TIME_INTERVAL`.
const BY_GPU_TIME: u32 = 3;
/// `NVPW_PERIODIC_SAMPLER_COUNTER_DATA_APPEND_MODE_CIRCULAR`.
const CIRCULAR: u32 = 1;

/// The loaded library.
#[derive(Clone, Copy)]
struct Library(usize);

impl Library {
    /// Makes the call `name` with `p`. Err: the call and its status.
    fn call<P>(&self, name: &CStr, p: &mut P) -> Result<(), String> {
        use windows_sys::Win32::System::LibraryLoader::GetProcAddress;
        let name_text = name.to_string_lossy();
        // SAFETY: a loaded module and a terminated name.
        let f = unsafe { GetProcAddress(self.0 as _, name.as_ptr().cast()) }.ok_or_else(|| format!("the library has no {name_text}"))?;
        // SAFETY: every call of the library has this shape (`nvperf_common.h`).
        let f: unsafe extern "C" fn(*mut P) -> u32 = unsafe { std::mem::transmute(f) };
        // SAFETY: `p` is the call's own structure with its size set.
        match unsafe { f(p) } {
            0 => Ok(()),
            // NVPA_STATUS_INSUFFICIENT_PRIVILEGE and _PROFILING_NOT_ALLOWED.
            status @ (17 | 25) => Err(format!(
                "{name_text}: status {status}; the driver keeps the card's counters to administrators (NVIDIA Control Panel, Developer, Manage GPU Performance Counters)"
            )),
            status => Err(format!("{name_text}: status {status}")),
        }
    }

    /// The bytes a call gives in two goes: asked with no buffer for their
    /// count, then for them.
    fn bytes(&self, name: &CStr, handle: *mut c_void) -> Result<Vec<u8>, String> {
        let mut p = Bytes::new();
        p.handle = handle;
        self.call(name, &mut p)?;
        let mut out = vec![0u8; p.copied];
        (p.allocated, p.buffer) = (out.len(), out.as_mut_ptr());
        self.call(name, &mut p)?;
        Ok(out)
    }
}

/// The metrics read all the time, every other turn (see [`Sampler`]): what
/// the card worked on, and how near each of its units was to its peak.
const HEADLINE: [&str; 27] = [
    // What the card worked on: drawing, compute on both queues, copies.
    "fe__cycles_active_queue_sync_subchannel_3d",
    "gr__compute_cycles_active_queue_sync",
    "gr__compute_cycles_active_queue_async",
    "gpu__engine_cycles_active_any_syncce",
    // The front end: commands taken, and waits for the pipeline to drain.
    "fe__output_ops",
    "fe__cycles_stalled_cmd_wfi_queue_sync",
    // Shader cores.
    "sm__inst_executed_realtime",
    "sm__inst_executed_pipe_aluheavy_realtime",
    "sm__inst_executed_pipe_fma_realtime",
    "sm__pipe_fma_cycles_active_realtime",
    "sm__inst_executed_pipe_fmaheavy_realtime",
    "sm__inst_executed_pipe_xu_realtime",
    // Texture units and the first cache.
    "l1tex__data_pipe_tex_wavefronts",
    "l1tex__data_pipe_lsu_wavefronts",
    "l1tex__f_wavefronts_realtime",
    // The second cache.
    "lts__t_sectors_realtime",
    "lts__t_sectors_srcunit_tex_realtime",
    "lts__average_t_sector_hit_rate_realtime",
    // The card's memory and the bus.
    "dram__bytes",
    "dram__sectors_op_read",
    "dram__sectors_op_write",
    "pcie__throughput",
    // Ray tracing cores.
    "rtcore__cycles_executed",
    // Raster and output.
    "raster__throughput_realtime",
    "prop__throughput",
    "zrop__throughput",
    "crop__throughput",
];

/// One configuration of the card's counters the sampler turns to: the
/// first has the headline.
struct Turn {
    /// The card's configuration for its counters, of one pass.
    config: Vec<u8>,
    /// The values it gives: their numbers among [`Sampler::names`], and
    /// the same as the evaluator takes them.
    values: Vec<u32>,
    requests: Vec<EvalRequest>,
    /// What a sample of its counters looks like, for the ring.
    prefix: Vec<u8>,
}

/// A metric of the library's: its forms' place among the values, and the
/// counters it is made from.
struct Metric {
    name: String,
    first: u32,
    forms: u32,
    counters: Vec<u32>,
}

/// Every metric the card has, as an evaluator of the library's has them
/// for the counters at hand: the sampler's, or the range profiler's.
struct Catalogue {
    library: Library,
    /// The library's name for the card.
    chip: *const c_char,
    evaluator: *mut c_void,
    /// What the evaluator was given and may still read: its scratch, and
    /// the counters this card and driver have.
    _scratch: Vec<u8>,
    availability: Vec<u8>,
    /// In the library's order.
    metrics: Vec<Metric>,
    /// Each value as the evaluator takes it, and its name; a value's
    /// number is its place.
    requests: Vec<EvalRequest>,
    names: Vec<String>,
    /// The counters the metrics are made from, by the library's names.
    counters: Vec<*const c_char>,
}

/// One configuration of the card's counters ([`Catalogue::configuration`]).
struct Configuration {
    /// The library's image of it, and the passes it takes.
    image: Vec<u8>,
    passes: usize,
    /// The numbers of the values it gives, in their order.
    values: Vec<u32>,
    /// What counter data of its counters looks like: the data is decoded
    /// into an image made for exactly the counters it has.
    prefix: Vec<u8>,
}

impl Catalogue {
    /// The metrics of the card `chip` for the counters in `availability`,
    /// with an evaluator from the calls `sized` and `made` (the device's or
    /// D3D12's).
    fn new(library: Library, chip: *const c_char, availability: Vec<u8>, sized: &CStr, made: &CStr) -> Result<Catalogue, String> {
        let mut p = ScratchSize::new();
        p.chip = chip;
        library.call(sized, &mut p)?;
        let mut scratch = vec![0u8; p.bytes];
        let mut p = EvaluatorInit::new();
        (p.scratch, p.scratch_bytes, p.chip) = (scratch.as_mut_ptr(), scratch.len(), chip);
        (p.availability, p.availability_bytes) = (availability.as_ptr(), availability.len());
        library.call(made, &mut p)?;
        let evaluator = p.evaluator;

        // Every metric, with the counters each is made from.
        let mut metrics: Vec<Metric> = Vec::new();
        let mut requests: Vec<EvalRequest> = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut counters: Vec<*const c_char> = Vec::new();
        let mut numbered: HashMap<String, u32> = HashMap::new();
        for (kind, forms) in FORMS.iter().enumerate() {
            let mut p = MetricNames::new();
            (p.evaluator, p.kind) = (evaluator, kind as u8);
            library.call(c"NVPW_MetricsEvaluator_GetMetricNames", &mut p)?;
            for index in 0..p.count {
                // SAFETY: the library's table of `count` names, each terminated.
                let name = unsafe { CStr::from_ptr(p.names.add(*p.begins.add(index))) }.to_string_lossy().into_owned();
                // Each form has counters of its own: a share of a peak
                // needs the cycles it is a share of.
                let asked: Vec<EvalRequest> = forms.iter().map(|&(rollup, submetric, _)| EvalRequest { index, kind: kind as u8, rollup, submetric }).collect();
                let mut d = Dependencies::new();
                (d.evaluator, d.requests, d.count) = (evaluator, asked.as_ptr(), asked.len());
                (d.request_bytes, d.stride) = (EVAL_REQUEST_BYTES, std::mem::size_of::<EvalRequest>());
                if library.call(c"NVPW_MetricsEvaluator_GetMetricRawDependencies", &mut d).is_err() {
                    continue;
                }
                let mut raw = vec![std::ptr::null::<c_char>(); d.raw_count];
                let mut optional = vec![std::ptr::null::<c_char>(); d.optional_count];
                (d.raw, d.optional) = (raw.as_mut_ptr(), optional.as_mut_ptr());
                library.call(c"NVPW_MetricsEvaluator_GetMetricRawDependencies", &mut d)?;
                let made_from = raw
                    .iter()
                    .map(|&counter| {
                        // SAFETY: a terminated name of the library's.
                        let text = unsafe { CStr::from_ptr(counter) }.to_string_lossy().into_owned();
                        *numbered.entry(text).or_insert_with(|| {
                            counters.push(counter);
                            counters.len() as u32 - 1
                        })
                    })
                    .collect();
                metrics.push(Metric { name: name.clone(), first: requests.len() as u32, forms: forms.len() as u32, counters: made_from });
                for &(rollup, submetric, form) in *forms {
                    requests.push(EvalRequest { index, kind: kind as u8, rollup, submetric });
                    names.push(format!("{name}{form}"));
                }
            }
        }
        Ok(Catalogue { library, chip, evaluator, _scratch: scratch, availability, metrics, requests, names, counters })
    }

    /// One configuration for `activity`, from the call `create`: each
    /// metric of `order` not yet `placed` goes into it whole where its
    /// counters still fit (`one_pass`: without a pass more), and is placed
    /// then. None: no metric went in.
    fn configuration(&self, create: &CStr, activity: u32, order: &[usize], placed: &mut [bool], one_pass: bool) -> Result<Option<Configuration>, String> {
        let library = &self.library;
        let mut p = ConfigCreate::new();
        (p.chip, p.activity) = (self.chip, activity);
        library.call(create, &mut p)?;
        let config = p.config;
        let mut p = ConfigAvailability::new();
        (p.config, p.image) = (config, self.availability.as_ptr());
        library.call(c"NVPW_RawCounterConfig_SetCounterAvailability", &mut p)?;
        let mut domains = Domains::new();
        domains.config = config;
        library.call(c"NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains", &mut domains)?;
        let mut all = vec![0u32; domains.count];
        domains.domains = all.as_mut_ptr();
        library.call(c"NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains", &mut domains)?;
        library.call(c"NVPW_RawCounterConfig_BeginPassGroup", &mut domains)?;
        let mut counted = vec![false; self.counters.len()];
        let mut inside: Vec<usize> = Vec::new();
        for &m in order {
            if placed[m] {
                continue;
            }
            let new: Vec<u32> = self.metrics[m].counters.iter().copied().filter(|&c| !counted[c as usize]).collect();
            if !new.is_empty() {
                let asked: Vec<CounterRequest> = new.iter().map(|&c| CounterRequest { private: 0, name: self.counters[c as usize], domain: 0, keep_instances: 0 }).collect();
                let mut fits = Schedulable::new();
                (fits.config, fits.request_bytes, fits.count, fits.requests, fits.no_more_passes) = (config, COUNTER_REQUEST_BYTES, asked.len(), asked.as_ptr(), u8::from(one_pass));
                if library.call(c"NVPW_RawCounterConfig_AreRawCountersSchedulable", &mut fits).is_err() || fits.schedulable == 0 {
                    continue;
                }
                let mut add = AddCounters::new();
                (add.to, add.request_bytes, add.count, add.requests) = (config, COUNTER_REQUEST_BYTES, asked.len(), asked.as_ptr());
                library.call(c"NVPW_RawCounterConfig_AddRawCounters", &mut add)?;
                for c in new {
                    counted[c as usize] = true;
                }
            }
            placed[m] = true;
            inside.push(m);
        }
        library.call(c"NVPW_RawCounterConfig_EndPassGroup", &mut domains)?;
        let mut handle = Handle::new();
        handle.handle = config;
        if inside.is_empty() {
            library.call(c"NVPW_RawCounterConfig_Destroy", &mut handle)?;
            return Ok(None);
        }
        library.call(c"NVPW_RawCounterConfig_GenerateConfigImage", &mut handle)?;
        let image = library.bytes(c"NVPW_RawCounterConfig_GetConfigImage", config)?;
        library.call(c"NVPW_RawCounterConfig_Destroy", &mut handle)?;
        let mut p = Passes::new();
        p.config = image.as_ptr();
        library.call(c"NVPW_Config_GetNumPasses_V2", &mut p)?;
        let passes = p.passes;

        let asked: Vec<CounterRequest> =
            (0..self.counters.len()).filter(|&c| counted[c]).map(|c| CounterRequest { private: 0, name: self.counters[c], domain: 0, keep_instances: 0 }).collect();
        let mut p = BuilderCreate::new();
        p.chip = self.chip;
        library.call(c"NVPW_CounterDataBuilder_Create", &mut p)?;
        let builder = p.builder;
        let mut add = AddCounters::new();
        (add.to, add.request_bytes, add.count, add.requests) = (builder, COUNTER_REQUEST_BYTES, asked.len(), asked.as_ptr());
        library.call(c"NVPW_CounterDataBuilder_AddRawCounters", &mut add)?;
        let prefix = library.bytes(c"NVPW_CounterDataBuilder_GetCounterDataPrefix", builder)?;
        let mut handle = Handle::new();
        handle.handle = builder;
        library.call(c"NVPW_CounterDataBuilder_Destroy", &mut handle)?;

        inside.sort_unstable();
        let values = inside.iter().flat_map(|&m| self.metrics[m].first..self.metrics[m].first + self.metrics[m].forms).collect();
        Ok(Some(Configuration { image, passes, values, prefix }))
    }
}

impl Drop for Catalogue {
    fn drop(&mut self) {
        let mut handle = Handle::new();
        handle.handle = self.evaluator;
        let _ = self.library.call(c"NVPW_MetricsEvaluator_Destroy", &mut handle);
    }
}

/// A running session of the card's sampler.
///
/// The card counts a few hundred things at once and has thousands, so its
/// whole set of metrics takes many configurations and a sampler holds one
/// at a time. This one turns: the headline's configuration, then another,
/// the headline's again, the next. Half the session has the headline, and
/// every metric the sampler can take is read for a stretch each time
/// round.
pub(crate) struct Sampler {
    all: Catalogue,
    /// The turn's samples decoded, a ring of [`SAMPLES`].
    image: Vec<u8>,
    /// The bytes the card's samples of a session wait in.
    record_bytes: usize,
    turns: Vec<Turn>,
    /// The turn sampled now, and how many were taken.
    turn: usize,
    taken: usize,
    /// Metrics of the card's the sampler takes in no configuration.
    left_out: Vec<String>,
    /// The last sample given: its place in the ring and its number.
    given: Option<(u32, u32)>,
    values: Vec<f64>,
}

impl Sampler {
    /// Loads the library from `folder` and starts the card sampling. Err:
    /// why it does not.
    pub(crate) fn start(folder: &Path) -> Result<Sampler, String> {
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;
        let path = folder.join("nvperf_grfx_host.dll");
        let wide: Vec<u16> = path.as_os_str().to_string_lossy().encode_utf16().chain([0]).collect();
        // SAFETY: a terminated path.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            return Err(format!("{} does not load", path.display()));
        }
        let library = Library(module as usize);
        library.call(c"NVPW_InitializeHost", &mut Init::new())?;
        library.call(c"NVPW_InitializeTarget", &mut Init::new())?;
        library.call(c"NVPW_D3D12_LoadDriver", &mut Init::new())?;
        let mut names = Names::new();
        library.call(c"NVPW_Device_GetNames", &mut names)?;
        let chip = names.chip;
        let mut supported = Supported::new();
        library.call(c"NVPW_GPU_PeriodicSampler_IsGpuSupported", &mut supported)?;
        if supported.supported == 0 {
            return Err("the library does not sample this card".into());
        }
        // The counters this card and driver have.
        let mut p = Availability::new();
        library.call(c"NVPW_GPU_PeriodicSampler_GetCounterAvailability", &mut p)?;
        let mut availability = vec![0u8; p.bytes];
        p.image = availability.as_mut_ptr();
        library.call(c"NVPW_GPU_PeriodicSampler_GetCounterAvailability", &mut p)?;
        let all = Catalogue::new(library, chip, availability, c"NVPW_Device_MetricsEvaluator_CalculateScratchBufferSize", c"NVPW_Device_MetricsEvaluator_Initialize")?;

        // The turns. The library packs counters into passes for a frame
        // that is replayed, a metric's counters in any of them; a sampler
        // sees each moment once, so here every metric goes whole into one
        // configuration of one pass: the headline first, then each metric
        // into the first configuration that still has room for it.
        let metrics = &all.metrics;
        let mut order: Vec<usize> = (0..metrics.len()).filter(|&m| HEADLINE.contains(&metrics[m].name.as_str())).collect();
        order.extend((0..metrics.len()).filter(|&m| !HEADLINE.contains(&metrics[m].name.as_str())));
        let mut placed = vec![false; metrics.len()];
        let mut turns: Vec<Turn> = Vec::new();
        let mut record_bytes = 0;
        while let Some(made) = all.configuration(c"NVPW_Device_RawCounterConfig_Create", SAMPLED, &order, &mut placed, true)? {
            if made.passes != 1 {
                return Err(format!("a configuration made for one pass has {}", made.passes));
            }
            let mut p = RecordSize::new();
            (p.config, p.config_bytes, p.samples) = (made.image.as_ptr(), made.image.len(), SAMPLES as usize);
            library.call(c"NVPW_GPU_PeriodicSampler_CalculateRecordBufferSize", &mut p)?;
            record_bytes = record_bytes.max(p.bytes);
            turns.push(Turn { requests: made.values.iter().map(|&v| all.requests[v as usize]).collect(), config: made.image, values: made.values, prefix: made.prefix });
        }
        if turns.is_empty() {
            return Err("the sampler takes none of the card's metrics".into());
        }
        let left_out: Vec<String> = (0..metrics.len()).filter(|&m| !placed[m]).map(|m| metrics[m].name.clone()).collect();

        let values = vec![0.0; turns.iter().map(|t| t.values.len()).max().unwrap_or(0)];
        let mut sampler = Sampler { all, image: Vec::new(), record_bytes, turns, turn: 0, taken: 0, left_out, given: None, values };
        sampler.session()?;
        sampler.begin()?;
        Ok(sampler)
    }

    /// Begins the sampler's session with the driver.
    fn session(&self) -> Result<(), String> {
        let triggers = [BY_GPU_TIME];
        let mut begin = Begin::new();
        (begin.ranges, begin.triggers, begin.trigger_count) = (1, triggers.as_ptr(), 1);
        (begin.interval, begin.record_bytes) = (u64::from(INTERVAL_NS), self.record_bytes);
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_BeginSession_V2", &mut begin)
    }

    /// Ends the session: the driver has one for the whole system.
    fn end(&self) {
        let _ = self.all.library.call(c"NVPW_GPU_PeriodicSampler_StopSampling", &mut Device::new());
        let _ = self.all.library.call(c"NVPW_GPU_PeriodicSampler_EndSession", &mut Device::new());
    }

    /// Sets the card to the turn's configuration and starts it sampling
    /// into an empty ring.
    fn begin(&mut self) -> Result<(), String> {
        let turn = &self.turns[self.turn];
        let mut p = SetConfig::new();
        (p.config, p.config_bytes) = (turn.config.as_ptr(), turn.config.len());
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_SetConfig", &mut p)?;
        let mut options = ImageOptions::new();
        (options.prefix, options.prefix_bytes, options.samples, options.append) = (turn.prefix.as_ptr(), turn.prefix.len(), SAMPLES, CIRCULAR);
        let mut p = ImageSize::new();
        p.options = &raw const options;
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_CounterDataImage_CalculateSize", &mut p)?;
        self.image.resize(p.bytes, 0);
        let mut p = ImageInit::new();
        (p.options, p.image, p.bytes) = (&raw const options, self.image.as_mut_ptr(), self.image.len());
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_CounterDataImage_Initialize", &mut p)?;
        let mut p = Attributes::new();
        (p.evaluator, p.image, p.bytes) = (self.all.evaluator, self.image.as_ptr(), self.image.len());
        self.all.library.call(c"NVPW_MetricsEvaluator_SetDeviceAttributes", &mut p)?;
        self.given = None;
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_StartSampling", &mut Device::new())
    }

    /// The name of every value, a value's number its place.
    pub(crate) fn names(&self) -> &[String] {
        &self.all.names
    }

    /// The metrics of the card's that are not sampled.
    pub(crate) fn left_out(&self) -> &[String] {
        &self.left_out
    }

    /// The numbers of the values each turn's samples hold, in their order.
    pub(crate) fn turns(&self) -> impl Iterator<Item = &[u32]> {
        self.turns.iter().map(|t| &t.values[..])
    }

    /// The card's clock now, ns.
    pub(crate) fn clock(&self) -> Result<u64, String> {
        let mut p = GpuTime::new();
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_GetGpuTimestamp", &mut p)?;
        Ok(p.timestamp)
    }

    /// Stops the turn, gives `each` every sample of it not yet given (the
    /// turn, the sample's start and end on the card's clock, its values),
    /// and starts the next: the headline's after a pass of the whole set,
    /// the next pass after the headline's.
    pub(crate) fn turn(&mut self, each: impl FnMut(usize, u64, u64, &[f64])) -> Result<(), String> {
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_StopSampling", &mut Device::new())?;
        let read = self.read(each);
        self.taken += 1;
        self.turn = if self.taken % 2 == 0 || self.turns.len() == 1 { 0 } else { 1 + (self.taken / 2) % (self.turns.len() - 1) };
        read.and(self.begin())
    }

    /// Gives `each` every sample the card took since the last call.
    pub(crate) fn read(&mut self, mut each: impl FnMut(usize, u64, u64, &[f64])) -> Result<(), String> {
        let mut status = Status::new();
        status.ask_unread = 1;
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2", &mut status)?;
        if status.unread == 0 {
            return Ok(());
        }
        let mut p = Decode::new();
        (p.image, p.image_bytes, p.bytes) = (self.image.as_mut_ptr(), self.image.len(), status.unread);
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_DecodeCounters_V3", &mut p)?;
        let mut done = Acknowledge::new();
        done.bytes = p.consumed;
        self.all.library.call(c"NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer", &mut done)?;

        let mut info = Info::new();
        (info.image, info.bytes) = (self.image.as_ptr(), self.image.len());
        self.all.library.call(c"NVPW_PeriodicSampler_CounterData_GetInfo", &mut info)?;
        if info.completed == 0 {
            return Ok(());
        }
        let last = info.completed as u32 - 1;
        let mut count = TriggerCount::new();
        (count.image, count.bytes, count.range) = (self.image.as_ptr(), self.image.len(), last as usize);
        self.all.library.call(c"NVPW_PeriodicSampler_CounterData_GetTriggerCount", &mut count)?;
        // The samples not yet given: all up to the last on the first read,
        // then those numbered after the one given last, at most a ring.
        let (mut at, new) = match self.given {
            None => (0, last + 1),
            Some((place, number)) => ((place + 1) % SAMPLES, count.count.wrapping_sub(number).min(SAMPLES)),
        };
        if new == SAMPLES {
            at = (last + 1) % SAMPLES;
        }
        let turn = &self.turns[self.turn];
        for _ in 0..new {
            let mut time = SampleTime::new();
            (time.image, time.range) = (self.image.as_ptr(), at as usize);
            self.all.library.call(c"NVPW_PeriodicSampler_CounterData_GetSampleTime", &mut time)?;
            let mut p = Evaluate::new();
            (p.evaluator, p.requests, p.count) = (self.all.evaluator, turn.requests.as_ptr(), turn.requests.len());
            (p.request_bytes, p.stride) = (EVAL_REQUEST_BYTES, std::mem::size_of::<EvalRequest>());
            (p.image, p.image_bytes, p.range, p.values) = (self.image.as_ptr(), self.image.len(), at as usize, self.values.as_mut_ptr());
            self.all.library.call(c"NVPW_MetricsEvaluator_EvaluateToGpuValues", &mut p)?;
            each(self.turn, time.start, time.end, &self.values[..turn.requests.len()]);
            at = (at + 1) % SAMPLES;
        }
        self.given = Some((last, count.count));
        Ok(())
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        self.end();
    }
}

const CLOCK: u8 = 1;
const SAMPLE: u8 = 2;

/// The writer of the session's file; on the frame log's thread.
pub(crate) struct Counters {
    sampler: Sampler,
    out: std::io::BufWriter<std::fs::File>,
    frames: u32,
    record: Vec<u8>,
    /// The file's path: a range capture's file goes beside it.
    path: PathBuf,
    /// A range capture has the driver's session, and nothing is sampled.
    lent: bool,
}

impl Counters {
    /// Starts the card sampling into the file beside the frame log at
    /// `csv`, where the pass profiler is asked for and the library's
    /// folder is beside the program; none otherwise.
    pub(crate) fn new(csv: &Path) -> Option<Counters> {
        if !crate::gpuprof::asked() {
            return None;
        }
        let folder = std::env::current_exe().ok()?.parent()?.join("nvperf");
        if !folder.is_dir() {
            return None;
        }
        let sampler = match Sampler::start(&folder) {
            Ok(sampler) => sampler,
            Err(why) => {
                println!("perf           the card's counters: not read: {why}");
                return None;
            }
        };
        Counters::to(sampler, &csv.with_extension("hw.bin"))
    }

    /// Writes `sampler`'s samples to the file at `path`.
    fn to(sampler: Sampler, path: &Path) -> Option<Counters> {
        let mut out = std::io::BufWriter::new(std::fs::File::create(path).ok()?);
        let names = sampler.names();
        let _ = out.write_all(b"LARPHW01");
        let _ = out.write_all(&INTERVAL_NS.to_le_bytes());
        let _ = out.write_all(&(names.len() as u32).to_le_bytes());
        for name in names {
            let _ = out.write_all(&(name.len() as u16).to_le_bytes());
            let _ = out.write_all(name.as_bytes());
        }
        let _ = out.write_all(&(sampler.turns().count() as u32).to_le_bytes());
        for values in sampler.turns() {
            let _ = out.write_all(&(values.len() as u32).to_le_bytes());
            for v in values {
                let _ = out.write_all(&v.to_le_bytes());
            }
        }
        println!(
            "perf           the card's counters: {} values over {} turns ({} metrics not sampled), {}; F8 takes a range capture",
            names.len(),
            sampler.turns().count(),
            sampler.left_out().len(),
            path.display()
        );
        ranges::arm();
        Some(Counters { sampler, out, frames: 0, record: Vec::new(), path: path.to_path_buf(), lent: false })
    }

    /// A frame of the log, ended `at` seconds into the session.
    pub(crate) fn row(&mut self, at: f64) {
        self.capture();
        self.frames += 1;
        if self.frames % EVERY == 0 {
            self.read(Some(at));
        }
    }

    /// A second without a frame: the card's samples are taken off it all
    /// the same, since it holds [`SAMPLES`] of them.
    pub(crate) fn idle(&mut self) {
        self.capture();
        self.read(None);
        self.flush();
    }

    /// The steps of a range capture that are this thread's ([`ranges`]):
    /// the capture has the driver's one session while it runs, and its
    /// file is written when it is over.
    fn capture(&mut self) {
        match ranges::state() {
            ranges::PREPARE => {
                self.read(None);
                self.sampler.end();
                self.lent = true;
                ranges::prepare(self.sampler.all.library, self.sampler.all.chip);
            }
            ranges::DONE => {
                match self.sampler.session().and_then(|()| self.sampler.begin()) {
                    Ok(()) => self.lent = false,
                    Err(why) => println!("perf           the card's counters: not read from here on: {why}"),
                }
                ranges::write(&self.path);
            }
            _ => {}
        }
    }

    /// Writes the samples the card took, after the card's clock at `at`
    /// seconds into the session where there is a frame to say so.
    fn read(&mut self, at: Option<f64>) {
        if self.lent {
            return;
        }
        if let (Some(at), Ok(clock)) = (at, self.sampler.clock()) {
            let _ = self.out.write_all(&[CLOCK]);
            let _ = self.out.write_all(&16u32.to_le_bytes());
            let _ = self.out.write_all(&at.to_le_bytes());
            let _ = self.out.write_all(&clock.to_le_bytes());
        }
        let (out, record) = (&mut self.out, &mut self.record);
        let _ = self.sampler.turn(|turn, start, end, values| {
            record.clear();
            record.extend_from_slice(&(turn as u16).to_le_bytes());
            record.extend_from_slice(&start.to_le_bytes());
            record.extend_from_slice(&end.to_le_bytes());
            for &v in values {
                record.extend_from_slice(&(v as f32).to_le_bytes());
            }
            let _ = out.write_all(&[SAMPLE]);
            let _ = out.write_all(&(record.len() as u32).to_le_bytes());
            let _ = out.write_all(record);
        });
    }

    pub(crate) fn flush(&mut self) {
        let _ = self.out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Samples the card for three seconds through the library in `nvperf\`
    /// beside the test program. Left out of a plain run: it needs the
    /// library, the card and leave to read its counters.
    #[test]
    #[ignore = "needs NVIDIA's library beside the test and leave to read the card's counters"]
    fn samples_the_card() {
        let folder = std::env::current_exe().expect("a path").parent().expect("a folder").join("nvperf");
        let began = std::time::Instant::now();
        let mut sampler = Sampler::start(&folder).expect("the sampler starts");
        let turns: Vec<usize> = sampler.turns().map(<[u32]>::len).collect();
        let covered: std::collections::HashSet<u32> = sampler.turns().flatten().copied().collect();
        println!(
            "started in {:.2} s: {} values, {} of them in some turn, {} turns (the first {} values, the rest {} to {}), {} metrics not sampled",
            began.elapsed().as_secs_f64(),
            sampler.names().len(),
            covered.len(),
            turns.len(),
            turns[0],
            turns[1..].iter().min().expect("passes"),
            turns[1..].iter().max().expect("passes"),
            sampler.left_out().len()
        );
        for name in sampler.left_out() {
            println!("not sampled: {name}");
        }
        let before = sampler.clock().expect("the card's clock");
        let began = std::time::Instant::now();
        let mut samples = vec![0u32; turns.len()];
        let (mut finite, mut values_seen, mut last) = (0usize, 0usize, 0u64);
        let mut headline = vec![0.0f64; turns[0]];
        // Three seconds of the first turn alone: more samples than the ring holds, so it wraps.
        let mut reading = std::time::Duration::ZERO;
        for _ in 0..12 {
            std::thread::sleep(std::time::Duration::from_millis(250));
            let from = std::time::Instant::now();
            sampler
                .read(|turn, start, end, values| {
                    assert!(turn == 0 && end > start && start >= last, "the headline's samples, in the card's order");
                    last = end;
                    samples[0] += 1;
                    for (sum, v) in headline.iter_mut().zip(values) {
                        *sum += v;
                    }
                })
                .expect("the samples read");
            reading += from.elapsed();
        }
        println!("reading took {:.3} s of it", reading.as_secs_f64());
        println!("{} samples in {:.3} s; the card's clock moved {} ns", samples[0], began.elapsed().as_secs_f64(), sampler.clock().expect("the card's clock") - before);
        // 1000 a second at 1 ms.
        let rate = f64::from(samples[0]) / began.elapsed().as_secs_f64();
        assert!((950.0..=1010.0).contains(&rate), "{rate:.0} samples a second");
        let names: Vec<String> = sampler.turns().next().expect("the headline").iter().map(|&v| sampler.names()[v as usize].clone()).collect();
        for (name, sum) in names.iter().zip(&headline).filter(|(name, _)| HEADLINE.iter().any(|h| name.strip_prefix(h).is_some_and(|form| form == ".ratio" || form.starts_with(".avg")))) {
            println!("{:8.3}  {name}", sum / f64::from(samples[0]));
        }
        // Then every turn twice round, 60 ms each.
        let began = std::time::Instant::now();
        let mut switches = 0;
        for _ in 0..turns.len() * 4 {
            std::thread::sleep(std::time::Duration::from_millis(60));
            sampler
                .turn(|turn, start, end, values| {
                    assert!(end > start, "a sample ends after it starts");
                    assert_eq!(values.len(), turns[turn]);
                    samples[turn] += 1;
                    values_seen += values.len();
                    finite += values.iter().filter(|v| v.is_finite()).count();
                })
                .expect("the card turns");
            switches += 1;
        }
        let took = began.elapsed().as_secs_f64();
        let unread = samples.iter().filter(|&&n| n == 0).count();
        for (turn, _) in samples.iter().enumerate().filter(|&(_, &n)| n == 0) {
            println!("no sample: turn {turn} of {} values", turns[turn]);
        }
        println!(
            "{switches} turns in {took:.2} s ({:.1} ms a turn over the 60 slept); {unread} turns gave no sample; {finite} of {values_seen} values finite",
            (took / f64::from(switches) - 0.060) * 1e3
        );
        assert_eq!(unread, 0, "every turn gives samples");

        // And a file of two seconds of frames, for tools/gpuprof.py.
        let path = folder.with_file_name("nvperf-test.hw.bin");
        let mut counters = Counters::to(sampler, &path).expect("the file opens");
        let began = std::time::Instant::now();
        for _ in 0..180 {
            std::thread::sleep(std::time::Duration::from_millis(11));
            counters.row(began.elapsed().as_secs_f64());
        }
        counters.flush();
        println!("wrote {} ({} bytes)", path.display(), std::fs::metadata(&path).expect("the file").len());
    }
}
