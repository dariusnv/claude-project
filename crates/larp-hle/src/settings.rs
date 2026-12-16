//! The layer's settings for the title (`larp_game::settings`): the
//! settings file beside the saves, the values it gives put into the
//! title's settings blocks at the title's own points, and the menu over
//! the game that changes them (F10, [`input`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`larp_game::settings::When::Reset`).

mod file;
mod menu;

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use larp_game::hooks::SettingsManager;
use larp_game::settings::{BLOCK_SIZE, Kind, SETTINGS, Setting, Target, When, size, size_of};

pub use menu::{APPLY, CLOSE, DOWN, LEFT, RIGHT, TOGGLE, UP, input, is_open};

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.running.map(|i| self.def.choices[i].value)
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        match self.def.when {
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset if matches!(self.def.target, Target::Upscaler | Target::UpscalerScale) && !larp_gpu::dlss::live() => {
                When::Start("DLSS is not there, or no hook of the title's frame reset")
            }
            When::Reset if self.def.key == GI_QUALITY && GI_RESOLVE_PLACED.load(Ordering::Relaxed) => {
                When::Start("the reflections' direct resolve was placed at the start for ultra, and fits no other level")
            }
            When::Now if density_group(self.def.target).is_some_and(|g| !larp_gpu::density::live(g)) => {
                When::Start("its hooks are placed at the start when a density other than 100% is set; the log says if they were not")
            }
            w => w,
        }
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        if let Target::OutputSize { .. } = self.def.target {
            let (w, h) = size_of(v);
            return format!("{w}x{h}");
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);
/// The world LOD scale the `lod_scale` option asked for, as f32 bits (`0` =
/// nothing asked): the title's LOD start-up stores 1.0 over it and a
/// subsystem init 0.0, and its per-frame consumer divides by it, so
/// [`lod_scale_once`] puts the asked value back.
static LOD_WANT: AtomicU32 = AtomicU32::new(0);
/// Where the title keeps that scale in the image (the table's global; `0`
/// until `apps/larp` `hooks.rs` `lod_scale` installed it).
static LOD_SCALE_AT: AtomicUsize = AtomicUsize::new(0);
/// Whether the settings menu is open (read without the state's lock).
static MENU_OPEN: AtomicBool = AtomicBool::new(false);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The group of getters a density option scales.
fn density_group(target: Target) -> Option<larp_gpu::density::Group> {
    match target {
        Target::CrowdDensity => Some(larp_gpu::density::Group::Crowd),
        Target::TrafficDensity => Some(larp_gpu::density::Group::Traffic),
        _ => None,
    }
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is (`85%` is 0.85); `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(value))
    {
        return Some(Some(i));
    }
    let n = match value.strip_suffix('%') {
        Some(percent) => percent.trim().parse::<f64>().ok()? / 100.0,
        None => value.parse::<f64>().ok()?,
    };
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (`None`: its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    use larp_gpu::reflex::{self, Mode};
    match target {
        Target::Reflex => reflex::set(match value {
            Some(1.0) => Mode::On,
            Some(2.0) => Mode::Boost,
            _ => Mode::Off,
        }),
        Target::FrameGeneration => larp_gpu::dlssfg::ask(value.unwrap_or(0.0) as u32),
        Target::Upscaler => larp_gpu::dlss::ask_upscaler(value.map(|v| v as u32)),
        Target::UpscalerScale => larp_gpu::dlss::ask_scale(value.unwrap_or(0.5)),
        Target::ReactiveMask => larp_gpu::dlss::ask_reactive(value != Some(0.0)),
        Target::Sharpening => larp_gpu::sharpen::ask(value.unwrap_or(0.0)),
        Target::RayReconstruction => larp_gpu::rr::ask(value != Some(0.0)),
        Target::RayReconstructionPreset => larp_gpu::rr::ask_preset(value.unwrap_or(0.0) as u32),
        Target::TextureBias => larp_gpu::sampler::ask_bias_offset(value.unwrap_or(0.0) as f32),
        Target::CrowdDensity => larp_gpu::density::set(larp_gpu::density::Group::Crowd, value),
        Target::TrafficDensity => larp_gpu::density::set(larp_gpu::density::Group::Traffic, value),
        Target::Vignette => larp_gpu::set_vignette(value != Some(0.0)),
        Target::DepthOfField => larp_gpu::set_depth_of_field(value != Some(0.0)),
        Target::HeatHaze => HEAT_HAZE_OFF.store(value == Some(0.0), Ordering::Relaxed),
        Target::AimVignette => {
            AIM_VIGNETTE_OFF.store(value == Some(0.0), Ordering::Relaxed);
            if let Some(switch) = AIM_VIGNETTE_SWITCH.get() {
                switch(value != Some(0.0));
            }
        }
        Target::FilmGrain => FILM_GRAIN_OFF.store(value == Some(0.0), Ordering::Relaxed),
        Target::LensFlare => LENS_FLARE_OFF.store(value == Some(0.0), Ordering::Relaxed),
        Target::WeatherFix => crate::weather::set(value != Some(0.0)),
        Target::RainFix => crate::rain::set(value != Some(0.0)),
        Target::SkipIntro => SKIP_INTRO_OFF.store(value == Some(0.0), Ordering::Relaxed),
        Target::Field { .. } | Target::OutputSize { .. } => {}
    }
}

/// The option whose ultra level traces the reflections at the screen's size.
const GI_QUALITY: &str = "global_illumination_quality";
/// The reflections' direct resolve is placed for this run ([`ultra_gi_kept_for_run`]).
static GI_RESOLVE_PLACED: AtomicBool = AtomicBool::new(false);

/// Whether this run writes `global_illumination_quality` ultra into the title at its start:
/// the one level the reflections' direct resolve is for (`apps/larp` `hooks.rs`
/// `reflections`). Call after [`load`].
pub fn ultra_gi_at_start() -> bool {
    const ULTRA: f64 = 3.0;
    state().as_ref().is_some_and(|s| s.opts.iter().any(|o| o.def.key == GI_QUALITY && o.written() == Some(ULTRA)))
}

/// The reflections' direct resolve is placed: `global_illumination_quality` then takes
/// effect at the next start, since the resolve fits ultra's grid alone.
pub fn ultra_gi_kept_for_run() {
    GI_RESOLVE_PLACED.store(true, Ordering::Relaxed);
}

/// The `film_grain` and `lens_flare` options are off.
static FILM_GRAIN_OFF: AtomicBool = AtomicBool::new(false);
static LENS_FLARE_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the title's film grain is drawn (the `film_grain` option). For the hook on its
/// post-processing settings build (`apps/larp` `hooks.rs` `screen_fx`).
pub fn film_grain() -> bool {
    !FILM_GRAIN_OFF.load(Ordering::Relaxed)
}

/// Whether the title's lens flares are drawn (the `lens_flare` option), for the same hook.
pub fn lens_flare() -> bool {
    !LENS_FLARE_OFF.load(Ordering::Relaxed)
}

/// The `heat_haze` option is off.
static HEAT_HAZE_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the title's heat haze is left to the title (the `heat_haze` option; off: never
/// active). For the hook on the title's question (`apps/larp` `hooks.rs` `heat_haze`).
pub fn heat_haze() -> bool {
    !HEAT_HAZE_OFF.load(Ordering::Relaxed)
}

/// The `skip_intro` option is off.
static SKIP_INTRO_OFF: AtomicBool = AtomicBool::new(false);

/// Whether the title's intro movie is skipped (the `skip_intro` option; `modules::bink`).
pub(crate) fn skip_intro() -> bool {
    !SKIP_INTRO_OFF.load(Ordering::Relaxed)
}

/// The `aim_vignette` option is off.
static AIM_VIGNETTE_OFF: AtomicBool = AtomicBool::new(false);
/// Turns the title's aim vignette on (true) or off in its code (`apps/larp` `hooks.rs`
/// `aim_vignette`), once that hook is placed.
static AIM_VIGNETTE_SWITCH: std::sync::OnceLock<fn(bool)> = std::sync::OnceLock::new();

/// Gives the `aim_vignette` option the hook that applies it, and applies the option's value
/// as it stands. The option calls `switch` at each change from then on.
pub fn set_aim_vignette_switch(switch: fn(bool)) {
    if AIM_VIGNETTE_SWITCH.set(switch).is_ok() {
        switch(!AIM_VIGNETTE_OFF.load(Ordering::Relaxed));
    }
}

/// Gives the performance panel (F9, `larp_gpu::hud::above`) the options the
/// file sets above the title's own values, each by its value in the file
/// (one that takes effect at the next start too): DLSS at native size, whose
/// title renders below the output size, then each option whose value
/// ranks above the title's (`Setting::rank`); one whose title's value is
/// not known yet is listed unless it is the lowest offered.
fn show_above(opts: &[Opt]) {
    let wanted = |key: &str| {
        let o = opts.iter().find(|o| o.def.key == key)?;
        o.wanted.map(|i| o.def.choices[i].value)
    };
    let mut list = Vec::new();
    if wanted("upscaler") != Some(0.0) && wanted("upscaler_mode") == Some(1.0) {
        list.push(("DLSS".to_owned(), "NATIVE".to_owned()));
    }
    for o in opts {
        let Some(i) = o.wanted else { continue };
        let choice = o.def.choices[i];
        let Some(rank) = o.def.rank(choice.value) else { continue };
        let above = match o.title.and_then(|t| o.def.rank(t)) {
            Some(title) => rank > title + 1e-4,
            None => o.def.choices.iter().filter_map(|c| o.def.rank(c.value)).any(|r| r < rank - 1e-4),
        };
        if above {
            let value = match o.def.target {
                Target::OutputSize { .. } => choice.text.to_owned(),
                _ => choice.text.to_uppercase(),
            };
            list.push((o.def.short(), value));
        }
    }
    larp_gpu::hud::above(&list);
}

/// Writes the file's text, through a new file put in its place.
///
/// The new file's name carries our process id and is made only if no such
/// file exists, so two writers (a second instance, a stale file of an
/// earlier run) never share one. A virus scanner or an indexer that has
/// the settings file open for a moment refuses the rename with access
/// denied or a sharing or lock violation: that is tried again after 1, 2
/// and 4 ms, where one attempt used to drop the change without a word in
/// play. The new file is removed when the save fails.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    use std::io::Write;
    const ACCESS_DENIED: i32 = 5;
    const SHARING_VIOLATION: i32 = 32;
    const LOCK_VIOLATION: i32 = 33;
    let (new, mut file) = (0u32..)
        .find_map(|n| {
            let mut name = path.as_os_str().to_owned();
            name.push(format!(".{}.{n}.new", std::process::id()));
            let new = PathBuf::from(name);
            match std::fs::File::create_new(&new) {
                Ok(file) => Some(Ok((new, file))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => None,
                Err(e) => Some(Err(e)),
            }
        })
        .expect("the counter does not end")?;
    let written = file.write_all(text.as_bytes());
    drop(file);
    let mut waits = [1, 2, 4].into_iter();
    let result = written.and_then(|()| {
        loop {
            let Err(e) = std::fs::rename(&new, path) else {
                return Ok(());
            };
            let brief = matches!(e.raw_os_error(), Some(ACCESS_DENIED | SHARING_VIOLATION | LOCK_VIOLATION));
            match waits.next() {
                Some(ms) if brief => std::thread::sleep(std::time::Duration::from_millis(ms)),
                _ => return Err(e),
            }
        }
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&new);
    }
    result
}

/// Returns the explicitly requested output resolution `(width, height)` from
/// `settings.ini`, or `None` when left at default.
pub fn requested_resolution() -> Option<(u32, u32)> {
    let guard = state();
    let s = guard.as_ref()?;
    for o in &s.opts {
        if matches!(o.def.target, Target::OutputSize { .. }) {
            if let Some(v) = o.written() {
                return Some(size_of(v));
            }
        }
    }
    None
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none. Call before the title runs.
pub fn load(path: PathBuf) {
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            if let Err(e) = save(&path, &text) {
                tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                );
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used",
                path.display()
            );
            String::new()
        }
    };
    let file = file::File::parse(&text);
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
        })
        .collect();
    for e in file.entries() {
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            continue;
        };
        if let Some(pick) = parse(o.def, e.value) {
            o.wanted = pick;
        }
    }
    for o in &mut opts {
        o.running = o.wanted;
        ours(o.def.target, o.written());
    }
    for o in opts.iter().filter(|o| matches!(o.def.target, Target::OutputSize { .. })) {
        if let Some(value) = o.written() {
            let (width, height) = size_of(value);
            larp_gpu::set_present_size(width, height);
        }
    }
    show_above(&opts);
    *state() = Some(State {
        path,
        file,
        opts,
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    });
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
    }
}

/// Where the title keeps its world LOD scale, in the image
/// (`larp_game::hooks::LodScale`).
pub fn lod_scale_at(at: usize) {
    LOD_SCALE_AT.store(at, Ordering::Relaxed);
}

/// The value the `lod_scale` option asks this run for, `None` for the
/// title's own: as much of it as the hold needs (`0` = nothing asked).
fn lod_want(want: Option<f64>) {
    LOD_WANT.store(want.map_or(0, |v| (v as f32).to_bits()), Ordering::Relaxed);
}

/// One look at the title's world LOD scale and its correction: the value
/// found before the write, when it wrote. Nothing is touched while nothing
/// is asked for, and an equal value is not written again.
fn lod_hold(want: u32, at: usize) -> Option<u32> {
    if want == 0 || at == 0 {
        return None;
    }
    // SAFETY: the global the table names, in the image at `at` (the caller
    // stored the table's RVA plus the base, before the title ran): a f32,
    // read and written here as the u32 the title's own store makes it.
    let was = unsafe { (at as *const u32).read_volatile() };
    if was == want {
        return None;
    }
    // SAFETY: as above; the same width and alignment the title stores it
    // with.
    unsafe { (at as *mut u32).write_volatile(want) };
    Some(was)
}

/// One hold of the title's world LOD scale: what the `lod_scale` option
/// asked for is put back whenever the title has replaced it (its LOD
/// start-up stores 1.0 at +0x1df504d, a subsystem init 0.0 at +0x5c7c855,
/// and the per-frame consumer divides by it, so 0.0 is worse than 1.0).
///
/// Called at the entry of the settings manager update's condition, which
/// the title asks every frame in the world, so the correction lands before
/// the next frame.
pub fn lod_scale_once() {
    let want = LOD_WANT.load(Ordering::Relaxed);
    lod_hold(want, LOD_SCALE_AT.load(Ordering::Relaxed));
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::OutputSize { width_at, height_at } => Some(size(
                read(block, width_at, Kind::U32) as u32,
                read(block, height_at, Kind::U32) as u32,
            )),
            Target::UpscalerScale
            | Target::Reflex
            | Target::FrameGeneration
            | Target::Upscaler
            | Target::ReactiveMask
            | Target::Sharpening
            | Target::RayReconstruction
            | Target::RayReconstructionPreset
            | Target::TextureBias
            | Target::CrowdDensity
            | Target::TrafficDensity
            | Target::Vignette
            | Target::DepthOfField
            | Target::HeatHaze
            | Target::AimVignette
            | Target::FilmGrain
            | Target::LensFlare
            | Target::WeatherFix
            | Target::RainFix
            | Target::SkipIntro => None,
        }
    }
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::OutputSize { width_at, height_at } => {
                let (w, h) = size_of(v);
                write(block, width_at, Kind::U32, f64::from(w));
                write(block, height_at, Kind::U32, f64::from(h));
                // When rendering below 4K (e.g. 2560x1440 or 1920x1080 on Series X), enable
                // the title's legacy 4K UI layout flag (+0x638) and size (+0x63C/+0x640) so
                // HUD/menus scale properly and match the patched UI memory pool (Issues #7, #14).
                if (w, h) != (3840, 2160) {
                    write(block, 0x638, Kind::Bool, 1.0);
                    write(block, 0x63C, Kind::U32, 3840.0);
                    write(block, 0x640, Kind::U32, 2160.0);
                }
            }
            Target::UpscalerScale
            | Target::Reflex
            | Target::FrameGeneration
            | Target::Upscaler
            | Target::ReactiveMask
            | Target::Sharpening
            | Target::RayReconstruction
            | Target::RayReconstructionPreset
            | Target::TextureBias
            | Target::CrowdDensity
            | Target::TrafficDensity
            | Target::Vignette
            | Target::DepthOfField
            | Target::HeatHaze
            | Target::AimVignette
            | Target::FilmGrain
            | Target::LensFlare
            | Target::WeatherFix
            | Target::RainFix
            | Target::SkipIntro => {}
        }
    }
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
pub unsafe fn applying(block: *mut u8) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = !s.applied;
    s.applied = true;
    for o in &mut s.opts {
        if o.def.key == "object_detail_distance" {
            lod_want(o.written());
        }
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        let mut written = o.written();
        // `taa = 0` under DLSS turns nothing off (the title runs its
        // FidelityFX path, which DLSS answers) but freezes the frame index
        // its ray-traced shadow tracers vary their samples by, so their
        // noise stands still on screen: keep the title's value then.
        if o.def.key == "taa" && written == Some(0.0) && larp_gpu::dlss::asked() {
            written = None;
        }
        match written {
            None => o.title = Some(was),
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
            }
        }
        // The cap the block now has, for the performance panel (F9) and the
        // frame clock (above 60 its interval paces the frames).
        if o.def.key == "frame_rate" {
            // SAFETY: the caller's block.
            if let Some(fps) = unsafe { get(block, o.def.target) } {
                larp_gpu::hud::frame_cap(fps as u32);
            }
        }
    }
    // The title's values are known from its first apply on.
    if first {
        show_above(&s.opts);
    }
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`larp_game::settings::When::Reset`).
///
/// The frame's ask is also where the world LOD scale is held
/// ([`lod_scale_once`]): before any return, so a frame that hands nothing
/// over still corrects the scale the title's LOD start-up or its
/// subsystem init has replaced.
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
pub unsafe fn asking(manager: usize) {
    lod_scale_once();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let mut given = false;
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        if o.def.target.in_block()
            && let Some(v) = pick.map(|i| o.def.choices[i].value).or(o.title)
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            given = true;
        }
    }
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if !given {
        return;
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize);
    }
    drop(copy);
}

