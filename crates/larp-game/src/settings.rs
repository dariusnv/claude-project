//! The title's graphics settings the layer offers the player (the
//! settings file and the menu over the game, `larp_hle::settings`):
//! where each lies in the title's settings block, its type, the values
//! offered, and when a change reaches the picture.
//!
//! The block (0x6F8 bytes) is the one `frame_settings_mgr_apply` takes
//! and makes current: a profile part at +0x10 and the system part at
//! +0x450, whose graphics part is at +0x460, its advanced graphics part
//! at +0x4E0 and its video part at +0x628. Offsets here are of the
//! block, as read in the title's code.

/// The size of a settings block.
pub const BLOCK_SIZE: usize = 0x6F8;

/// How a field is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One byte, 0 or 1.
    Bool,
    U32,
    I32,
    F32,
}

/// What an option sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// A field of the title's settings block, at this offset.
    Field { at: usize, kind: Kind },
    /// The render size while DLSS answers the title's upscaler, as a part
    /// of the output size (`apps/larp` `fsr_render_size`).
    UpscalerScale,
    /// The driver's low latency mode (`larp_gpu::reflex`): 0 off, 1 on,
    /// 2 on with boost.
    Reflex,
    /// DLSS frame generation (`larp_gpu::dlssfg`): how many frames are
    /// generated to each of the title's, 0 none.
    FrameGeneration,
    /// What answers the title's upscaler (`larp_gpu::dlss`): 0 the
    /// title's own, 1 DLSS.
    Upscaler,
    /// Whether DLSS is given the title's reactive mask
    /// (`larp_gpu::dlss::ask_reactive`): 0 not, 1 given.
    ReactiveMask,
    /// Sharpening of DLSS's picture (`larp_gpu::sharpen`): its strength,
    /// 0 none to 1.
    Sharpening,
    /// Whether DLSS Ray Reconstruction answers the title's upscaler
    /// dispatches where it can (`larp_gpu::rr::ask`): 0 not, 1 it does.
    RayReconstruction,
    /// The preset of DLSS Ray Reconstruction's model (`larp_gpu::rr::ask_preset`): 0 the
    /// layer's choice (F), 4 D, 5 E, 6 F.
    RayReconstructionPreset,
    /// How far the title's texture bias for its upscaler is eased toward none
    /// (`larp_gpu::sampler::ask_bias_offset`): 0 the title's own, a negative
    /// number by the render scale, else levels.
    TextureBias,
    /// The title's vignette in its composite pixel programs
    /// (`larp_shader::emit::set_vignette`): 0 skipped, 1 kept.
    Vignette,
    /// The title's depth of field in its pixel and compute programs
    /// (`larp_shader::emit::set_depth_of_field`): 0 everything in focus, 1 kept.
    DepthOfField,
    /// The title's heat haze (`apps/larp` `hooks.rs` `heat_haze`): 0 never
    /// active, 1 as the title decides.
    HeatHaze,
    /// The title's dark vignette when aiming or moving fast (`apps/larp`
    /// `hooks.rs` `aim_vignette`): 0 skipped, 1 kept.
    AimVignette,
    /// The title's film grain and lens flares (`apps/larp` `hooks.rs`
    /// `screen_fx`): 0 skipped, 1 kept.
    FilmGrain,
    LensFlare,
    /// The layer's fix of the title's stuck weather and season
    /// (`larp_hle::weather`): 0 off, 1 on.
    WeatherFix,
    /// The layer's rain for the season cycles' wet weather types
    /// (`larp_hle::rain`): 0 off, 1 on.
    RainFix,
    /// The title's intro movie at start (`larp_hle::modules::bink`): 0
    /// played, 1 skipped.
    SkipIntro,
    /// A size, two u32 fields of the title's settings block: the width at
    /// `width_at`, the height at `height_at`. Its choices' values are
    /// [`size`]'s.
    OutputSize { width_at: usize, height_at: usize },
    /// The title's people and vehicles as a part of its own
    /// (`larp_gpu::density`): a scale.
    CrowdDensity,
    TrafficDensity,
    /// The profiler (`larp_gpu::gpuprof`, `larp_gpu::nvperf`): 0 off, 1 the
    /// card's time per pass and its counters are written beside the frame
    /// log.
    GpuProfiler,
}

impl Target {
    /// The text of what the layer does with one of its own options left
    /// at default; `None` for a field of the title's, whose default is
    /// [`Setting::built_in`]'s value or else the title's own.
    pub const fn layer_default(self) -> Option<&'static str> {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => None,
            Target::Upscaler => Some("dlss"),
            Target::UpscalerScale => Some("performance"),
            Target::Reflex | Target::FrameGeneration | Target::Sharpening => Some("off"),
            Target::CrowdDensity | Target::TrafficDensity => Some("100%"),
            Target::RayReconstructionPreset => Some("auto"),
            Target::TextureBias => Some("game"),
            Target::ReactiveMask | Target::RayReconstruction | Target::HeatHaze | Target::FilmGrain
            | Target::LensFlare | Target::WeatherFix | Target::RainFix | Target::SkipIntro => Some("on"),
            Target::Vignette | Target::DepthOfField | Target::AimVignette | Target::GpuProfiler => Some("off"),
        }
    }

    /// Whether it sets fields of the title's settings block (else it is one
    /// of the layer's own options).
    pub const fn in_block(self) -> bool {
        match self {
            Target::Field { .. } | Target::OutputSize { .. } => true,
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
            | Target::SkipIntro
            | Target::GpuProfiler => false,
        }
    }
}

/// A size as one number, a [`Choice`]'s value for [`Target::OutputSize`]:
/// width x 65536 + height. Both sides are below 65536, so the number is
/// below 2^32 and an f64 holds it exactly; [`size_of`] gives the two back.
pub const fn size(width: u32, height: u32) -> f64 {
    (width as u64 * 65536 + height as u64) as f64
}

/// The width and the height of a number made by [`size`].
pub fn size_of(v: f64) -> (u32, u32) {
    let n = v as u64;
    ((n >> 16) as u32, (n & 0xFFFF) as u32)
}

/// When a changed value reaches the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// While it runs: the title does not list the field among those
    /// whose change needs a restart (`frame_settings_needs_restart_cmp`),
    /// and the change goes the way the title's own changes go (its
    /// settings manager's set, then its commit at the manager's update).
    Now,
    /// While it runs, by the title's frame reset: the title lists the
    /// field among those whose change it keeps apart
    /// (`frame_settings_needs_restart_cmp`). Its settings manager's set
    /// puts such a change into its restart-pending block and asks for a
    /// frame reset; at the next frame boundary the render thread commits
    /// the block, gives the alias pool back, runs the 48 callbacks that
    /// make the targets, pools and passes again from the current
    /// settings, and builds the pool anew (the frame reset).
    /// The change goes to the same set as one that takes
    /// effect at once.
    Reset,
    /// At the next start, for the reason given: the field's only reader
    /// runs once.
    Start(&'static str),
}

/// The page of the menu and the section of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// Fields whose effect was read in the title's code, and the layer's
    /// own option.
    Picture,
    /// Fields the title reads whose effect on this host is not known.
    Untested,
}

/// One value offered: its text in the file and the menu, and the number
/// stored (as the field's kind; for one of the layer's own options, as its
/// [`Target`] says).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

/// One option of the file and the menu.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// The file's key (ours, not the title's).
    pub key: &'static str,
    pub page: Page,
    pub label: &'static str,
    /// What it does, in one line.
    pub about: &'static str,
    pub target: Target,
    pub choices: &'static [Choice],
    pub when: When,
}

impl Setting {
    /// The choice a field of the title's block has while the file does not
    /// set it: the PS5 Pro's level where that console's settings differ from
    /// the Series X's, and the player's own picture preferences. `None`
    /// leaves the field to the title.
    pub fn built_in(&self) -> Option<usize> {
        let text = match self.key {
            // The PS5 Pro's.
            "directional_shadow_quality" | "local_shadow_quality" => "low",
            "rt_directional_shadows" | "rt_local_shadows" | "global_illumination_quality" | "shadow_alpha_shadow_quality" => "high",
            "rt_lod_light_shadows" => "on",
            "bvh_quality" => "ultra",
            // The player's.
            "shadow_long_shadows" | "map_msaa" | "volumetrics_raymarch_resolution_unclamped" => "on",
            "fur_display_quality" => "high",
            "people_texture_limit" | "people_props_texture_limit" => "ultra",
            "motion_blur" => "off",
            _ => return None,
        };
        self.choices.iter().position(|c| c.text == text)
    }

    /// The text of the value `default` stands for; `None` where that is the
    /// title's own.
    pub fn default_text(&self) -> Option<&'static str> {
        self.target.layer_default().or_else(|| self.built_in().map(|i| self.choices[i].text))
    }

    /// How good a value of the option is for the picture, higher better,
    /// to tell a value above the title's own (the performance panel's list,
    /// `larp_gpu::hud`); `None` for an option that is not about the
    /// picture's quality, or has no such order. A size ranks by its pixels.
    /// An option not named here ranks by its number.
    pub fn rank(&self, v: f64) -> Option<f64> {
        match self.key {
            // The layer's upscaler is ranked apart (`larp_hle::settings`);
            // the others are a matter of taste, of pacing, or of the work's
            // order on the card, or have no reader.
            "upscaler" | "upscaler_mode" | "dlss_reactive_mask" | "dlss_sharpening" | "dlss_ray_reconstruction" | "dlss_rr_preset" | "texture_bias" | "reflex" | "frame_generation" | "scaling_mode" | "taa" | "motion_blur" | "motion_blur_limit"
            | "motion_blur_scale" | "gamma" | "sync_interval" | "desired_fps" | "graphics_quality_preset"
            | "async_compute_enabled" | "damage_models_enabled" | "texture_upgrades_a_frame" | "sharpen_intensity"
            | "transfer_queues_enabled" | "texture_level_bias" | "crowd_density" | "traffic_density" | "vignette" | "depth_of_field" | "heat_haze"
            | "aim_vignette" | "film_grain" | "lens_flare" | "weather_fix" | "rain_fix" | "skip_intro" | "gpu_profiler" => None,
            // Lower is more detail.
            "decoration_texture_shift" | "lens_flares_screen_res_div_exponent" | "small_cull_threshold" | "vrs_enabled" => {
                Some(-v)
            }
            _ if let Target::OutputSize { .. } = self.target => {
                let (w, h) = size_of(v);
                Some(f64::from(w) * f64::from(h))
            }
            _ => Some(v),
        }
    }

    /// Its name in the performance panel's list: short, in capitals.
    pub fn short(&self) -> String {
        let name = match self.key {
            "frame_rate" => "fps cap",
            "directional_shadow_quality" => "sun shadows",
            "local_shadow_quality" => "local shadows",
            "mirror_quality" => "mirrors",
            "particle_quality" => "particles",
            "reflection_quality" => "reflections",
            "texture_quality" => "textures",
            "pom_quality" => "parallax occlusion",
            "rt_directional_shadows" => "rt sun shadows",
            "rt_local_shadows" => "rt local shadows",
            "rt_lod_light_shadows" => "rt distant lights",
            "rt_dynamic_shadows" => "rt moving shadows",
            "shadow_alpha_shadow_quality" => "see-through shadows",
            "timecycle_quality" => "time of day",
            _ => self.label.strip_suffix(" quality").unwrap_or(self.label),
        };
        name.to_uppercase()
    }
}

const fn c(text: &'static str, value: f64) -> Choice {
    Choice { text, value }
}

const SWITCH: &[Choice] = &[c("off", 0.0), c("on", 1.0)];
/// The title's quality levels (its enum table 0x146D70D18 also has
/// Custom 4 and Special 5, which are not offered).
const QUALITY: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0), c("ultra", 3.0)];
/// The crowd and traffic densities offered (vodka's).
const DENSITY: &[Choice] = &[
    c("0%", 0.0),
    c("10%", 0.1),
    c("25%", 0.25),
    c("40%", 0.4),
    c("50%", 0.5),
    c("65%", 0.65),
    c("75%", 0.75),
    c("85%", 0.85),
    c("100%", 1.0),
    c("125%", 1.25),
    c("150%", 1.5),
];

const fn field(at: usize, kind: Kind) -> Target {
    Target::Field { at, kind }
}

const fn untested(
    key: &'static str,
    label: &'static str,
    about: &'static str,
    at: usize,
    kind: Kind,
    choices: &'static [Choice],
    when: When,
) -> Setting {
    Setting { key, page: Page::Untested, label, about, target: field(at, kind), choices, when }
}

/// Every option, in the order of the file and the menu. Left out of the
/// title's graphics, advanced graphics and video parts: what the layer's
/// presentation decides on this host (adapter and output, the other
/// resolutions, refresh rate, the window, triple buffering) and the HDR
/// fields (Windows HDR decides, and the layer's levels are fixed).
pub const SETTINGS: &[Setting] = &[
    Setting {
        key: "resolution",
        page: Page::Picture,
        label: "Resolution",
        about: "Output size the title renders at: its window, its back buffers and the targets sized from the output (the render size is a part of it).",
        // video.resolutionFullscreen: frame_settings_fill_device_cfg copies
        // it into the device config and takes the mode of that size from
        // the title's own fixed list (these five sizes; one not in it
        // becomes a listed one there, while the frame resets take the
        // setting as it is). rdev_init makes the window and the back
        // buffers at the config's size, once; nothing makes the back
        // buffers again for a changed size.
        target: Target::OutputSize { width_at: 0x654, height_at: 0x658 },
        choices: &[
            c("3840x2160", size(3840, 2160)),
            c("2560x1440", size(2560, 1440)),
            c("1920x1080", size(1920, 1080)),
            c("1664x936", size(1664, 936)),
            c("1280x720", size(1280, 720)),
        ],
        when: When::Start("the title makes its window and back buffers at this size once, at start"),
    },
    Setting {
        key: "frame_rate",
        page: Page::Picture,
        label: "Frame-rate cap",
        about: "Frames a second the title aims for: the frame interval it asks for and the least step of its game clock.",
        // video.frameRateLimit: frame_settings_apply_display_q makes the
        // target interval and the game timer's least step from it at
        // every apply.
        target: field(0x660, Kind::U32),
        choices: &[c("30", 30.0), c("40", 40.0), c("60", 60.0), c("90", 90.0)],
        when: When::Now,
    },
    Setting {
        key: "upscaler",
        page: Page::Picture,
        label: "Upscaler",
        about: "What upscales the picture: NVIDIA DLSS in place of the title's own, which renders at its render scale.",
        target: Target::Upscaler,
        choices: &[c("off", 0.0), c("dlss", 1.0)],
        when: When::Reset,
    },
    Setting {
        key: "upscaler_mode",
        page: Page::Picture,
        label: "DLSS mode",
        about: "Render size while DLSS upscales, each side as a part of the output's: native 1 (DLAA, anti-aliasing alone), ultra quality 0.77, quality 0.667, balanced 0.58, performance 0.5, ultra performance 0.333.",
        target: Target::UpscalerScale,
        choices: &[
            c("native", 1.0),
            c("ultra quality", 0.77),
            c("quality", 2.0 / 3.0),
            c("balanced", 0.58),
            c("performance", 0.5),
            c("ultra performance", 1.0 / 3.0),
        ],
        when: When::Reset,
    },
    Setting {
        key: "dlss_reactive_mask",
        page: Page::Picture,
        label: "DLSS reactive mask",
        about: "DLSS is given the title's mask of fog, particles and water, where the frame's own colour is to win over the frames before, as the title's own upscaler is on the console: off leaves DLSS to blend them over time by itself.",
        target: Target::ReactiveMask,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "dlss_sharpening",
        page: Page::Picture,
        label: "DLSS sharpening",
        about: "DLSS's picture is sharpened after the upscale (AMD FidelityFX CAS), by this strength. DLSS has no sharpening of its own, and the title's belongs to its own anti-aliasing, which does not run under DLSS. Off costs nothing.",
        target: Target::Sharpening,
        choices: &[
            c("off", 0.0),
            c("0.1", 0.1),
            c("0.2", 0.2),
            c("0.3", 0.3),
            c("0.4", 0.4),
            c("0.5", 0.5),
            c("0.6", 0.6),
            c("0.7", 0.7),
            c("0.8", 0.8),
            c("0.9", 0.9),
            c("1", 1.0),
        ],
        when: When::Now,
    },
    Setting {
        key: "dlss_ray_reconstruction",
        page: Page::Picture,
        label: "DLSS Ray Reconstruction",
        about: "While ray tracing is on, NVIDIA's Ray Reconstruction answers in DLSS's place: one model that denoises what the rays lit and upscales the picture, given the surfaces' albedo, normals and roughness from the title's G-buffer. It needs NVIDIA's model nvngx_dlssd.dll beside DLSS's; without it, with ray tracing off or where its inputs are missing, DLSS Super Resolution answers as before. Heavier on the card than Super Resolution.",
        target: Target::RayReconstruction,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "dlss_rr_preset",
        page: Page::Picture,
        label: "Ray Reconstruction preset",
        about: "Which of the Ray Reconstruction model's presets answers. Auto asks F, the newest model (DLSS 4.5), at every mode; it keeps more detail while the camera moves than E. D, E and F ask that one at every mode. A change makes the feature again at the next frame.",
        target: Target::RayReconstructionPreset,
        choices: &[c("auto", 0.0), c("d", 4.0), c("e", 5.0), c("f", 6.0)],
        when: When::Now,
    },
    Setting {
        key: "texture_bias",
        page: Page::Picture,
        label: "Texture bias under the upscaler",
        about: "The title samples textures sharper while an upscaler runs (by NVIDIA's rule for DLSS: the render scale's levels and one more, -1.58 at quality), which can shimmer in fine patterns. Game keeps the title's bias, as the console has it. Auto eases it by the render scale (to -1 at quality); 0.25 to 1 ease it by that many levels. Never past none. Applies at once.",
        target: Target::TextureBias,
        choices: &[c("game", 0.0), c("auto", -1.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0)],
        when: When::Now,
    },
    Setting {
        key: "reflex",
        page: Page::Picture,
        label: "NVIDIA Reflex",
        about: "The driver starts each frame's game tick as late as the card can take the frame, so what the pad does shows sooner. Boost also holds the card at its highest clock. While the card is the limit it costs frame rate (3 to 6 fps downtown), so it is off unless asked for; frame generation turns it on while it runs.",
        target: Target::Reflex,
        choices: &[c("off", 0.0), c("on", 1.0), c("boost", 2.0)],
        when: When::Now,
    },
    Setting {
        key: "frame_generation",
        page: Page::Picture,
        label: "DLSS frame generation",
        about: "One, two or three frames are generated between each two of the game's (2x, 3x, 4x) and shown in step, never more than the screen's refresh rate takes; the pad is felt a frame later, less with NVIDIA Reflex, which it turns on while it runs. It needs DLSS as the upscaler and the model nvngx_dlssg.dll beside larp.exe or in its dlss folder. Off costs nothing.",
        target: Target::FrameGeneration,
        choices: &[c("off", 0.0), c("2x", 1.0), c("3x", 2.0), c("4x", 3.0)],
        when: When::Now,
    },
    Setting {
        key: "scaling_mode",
        page: Page::Picture,
        label: "Render scale (title's)",
        about: "The title's own render size as a part of the output size; while DLSS upscales its size is used instead.",
        // advancedGraphics.scalingMode: frame_render_ratio_by_mode_q.
        target: field(0x594, Kind::I32),
        choices: &[
            c("1/1", 0.0),
            c("1/2", 1.0),
            c("2/3", 2.0),
            c("3/4", 3.0),
            c("4/5", 4.0),
            c("5/6", 5.0),
            c("7/8", 6.0),
            c("9/10", 7.0),
            c("11/12", 8.0),
            c("14/15", 9.0),
            c("29/30", 10.0),
        ],
        when: When::Reset,
    },
    Setting {
        key: "taa",
        page: Page::Picture,
        label: "Temporal anti-aliasing",
        about: "The title's temporal anti-aliasing: 0 turns it off, above 0 on. Under DLSS the title runs its FidelityFX path instead of its own TAA2 pass and 0 is ignored: it would freeze the noise of the ray-traced shadows.",
        // graphics.taa: frame_settings_apply_sharpen_taa_fsr (> 0, == 1).
        target: field(0x4CC, Kind::I32),
        choices: &[c("0", 0.0), c("1", 1.0), c("2", 2.0)],
        when: When::Reset,
    },
    Setting {
        key: "motion_blur",
        page: Page::Picture,
        label: "Motion blur",
        about: "The title's motion blur.",
        // advancedGraphics.motionBlur: frame_settings_apply_motion_blur.
        target: field(0x56C, Kind::Bool),
        choices: SWITCH,
        when: When::Reset,
    },
    Setting {
        key: "motion_blur_limit",
        page: Page::Picture,
        label: "Motion blur limit",
        about: "Longest blur, the limit of the motion blur's length (the title's default is 16).",
        // advancedGraphics.motionBlurLimit: read every frame by
        // frame_settings_apply_motion_blur.
        target: field(0x570, Kind::F32),
        choices: &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0)],
        when: When::Now,
    },
    Setting {
        key: "motion_blur_scale",
        page: Page::Picture,
        label: "Motion blur scale",
        about: "Strength of the motion blur, a factor on its length (the title's default is 1).",
        target: field(0x574, Kind::F32),
        choices: &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0)],
        when: When::Now,
    },
    Setting {
        key: "vignette",
        page: Page::Picture,
        label: "Vignette",
        about: "The title's darkening toward the screen's edges, the last step of its final picture: off skips it in the 13 composite shaders, which saves a little work on the card.",
        target: Target::Vignette,
        choices: SWITCH,
        when: When::Start("the composite shaders are translated once, at their first use"),
    },
    Setting {
        key: "depth_of_field",
        page: Page::Picture,
        label: "Depth of field",
        about: "The title's depth of field, the blur of what the camera has out of focus: off keeps everything in focus (the passes still run, with nothing to blur).",
        target: Target::DepthOfField,
        choices: SWITCH,
        when: When::Start("the depth of field's shaders are translated once, at their first use"),
    },
    Setting {
        key: "heat_haze",
        page: Page::Picture,
        label: "Heat haze",
        about: "The title's heat haze, the shimmer of hot air: off never renders it, so its pass costs the card nothing.",
        target: Target::HeatHaze,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "aim_vignette",
        page: Page::Picture,
        label: "Aim vignette",
        about: "The title's dark vignette when aiming or moving fast, which also moves the spot the exposure is metered on: off skips both, as when standing still.",
        target: Target::AimVignette,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "film_grain",
        page: Page::Picture,
        label: "Film grain",
        about: "The title's film grain, the noise its time of day lays over the picture: off sets its strength to 0 for the frame's post-processing settings.",
        target: Target::FilmGrain,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "lens_flare",
        page: Page::Picture,
        label: "Lens flare",
        about: "The title's lens flares, the streaks and rings bright lights such as the sun leave on the screen: off sets their intensity to 0 for the frame's post-processing settings.",
        target: Target::LensFlare,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "weather_fix",
        page: Page::Picture,
        label: "Weather fix",
        about: "Moves a season stuck in the first chapter's winter on to the story's, lets go of weather a script left forced, and clears expired holds, so showers and storms come back; off leaves the weather to the game (a season already moved stays).",
        target: Target::WeatherFix,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "rain_fix",
        page: Page::Picture,
        label: "Rain fix",
        about: "Makes the season cycles' rain, drizzle, shower, heavy rain, thunderstorm and tropical storm weather actually rain, with the game's own rain of that kind; off leaves those clouded skies dry, as the game has them.",
        target: Target::RainFix,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "skip_intro",
        page: Page::Picture,
        label: "Skip intro",
        about: "Skips the intro movie at start, straight on to the start screen; no other movie is skipped.",
        target: Target::SkipIntro,
        choices: SWITCH,
        when: When::Start("the intro movie plays once, at start"),
    },
    Setting {
        key: "gpu_profiler",
        page: Page::Picture,
        label: "GPU profiler",
        about: "For a session that is to be looked into, not for play: it costs frame time. Writes what each of the game's passes and of the layer's own cost on the card, frame by frame (perf-*.gpu.bin), what every thread did on the processor (perf-*.cpu.bin), and, where NVIDIA's Nsight Perf library is in nvperf\\ beside larp.exe, every counter of the card's the library samples, a thousand times a second (perf-*.hw.bin, some gigabytes an hour); F8 then takes every counter per pass and per draw of a frame (perf-*.ranges-N.bin; stand still until the console says its frames are done, and keep the game open until it says taken). tools/gpuprof.py reads them and compares two sessions. Off, none of it runs. The passes apply to the lists opened from then on, the counters from the next start.",
        target: Target::GpuProfiler,
        choices: SWITCH,
        when: When::Now,
    },
    Setting {
        key: "gamma",
        page: Page::Picture,
        label: "Gamma",
        about: "The picture's gamma, 2.4 at the title's default of 15 (gamma x 0.0533 + 1.6).",
        // graphics.gamma: frame_render_settings_init_q at the renderer's
        // start, and frame_settings_listener_gamma_q, a listener of the
        // settings manager's, at every apply that changes it.
        target: field(0x490, Kind::U32),
        choices: &[
            c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("5", 5.0), c("6", 6.0), c("7", 7.0),
            c("8", 8.0), c("9", 9.0), c("10", 10.0), c("11", 11.0), c("12", 12.0), c("13", 13.0), c("14", 14.0),
            c("15", 15.0), c("16", 16.0), c("17", 17.0), c("18", 18.0), c("19", 19.0), c("20", 20.0), c("21", 21.0),
            c("22", 22.0), c("23", 23.0), c("24", 24.0), c("25", 25.0), c("26", 26.0), c("27", 27.0), c("28", 28.0),
            c("29", 29.0), c("30", 30.0),
        ],
        when: When::Now,
    },
    Setting {
        key: "sync_interval",
        page: Page::Picture,
        label: "Sync interval",
        about: "Display refreshes a frame; it sets the frame rate only while the frame-rate cap is 0.",
        // video.vSync: frame_settings_target_fps.
        target: field(0x664, Kind::U32),
        choices: &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)],
        when: When::Reset,
    },
    Setting {
        key: "crowd_density",
        page: Page::Picture,
        label: "Crowd density",
        about: "People walking about and at scenario points, as a part of the title's own (fewer cost less CPU). Changes go at once, but a density other than 100% at the start places its hooks.",
        target: Target::CrowdDensity,
        choices: DENSITY,
        when: When::Now,
    },
    Setting {
        key: "traffic_density",
        page: Page::Picture,
        label: "Traffic density",
        about: "Vehicles on the roads and parked, as a part of the title's own (fewer cost less CPU). Changes go at once, but a density other than 100% at the start places its hooks.",
        target: Target::TrafficDensity,
        choices: DENSITY,
        when: When::Now,
    },
    untested("desired_fps", "Desired frame rate", "A frame rate the title keeps beside the cap; no reader of it was found.", 0x49c, Kind::U32, &[c("30", 30.0), c("40", 40.0), c("60", 60.0)], When::Now),
    untested("directional_shadow_quality", "Sun shadow quality", "Quality of the sun's shadows.", 0x4a0, Kind::I32, QUALITY, When::Reset),
    untested("global_illumination_quality", "Global illumination quality", "Quality of the global illumination.", 0x4a8, Kind::I32, QUALITY, When::Reset),
    untested("graphics_quality_preset", "Graphics quality preset", "The title's graphics preset number; no reader of it was found.", 0x4ac, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    untested("lighting_quality", "Lighting quality", "Quality of the lighting.", 0x4b4, Kind::I32, QUALITY, When::Now),
    untested("local_shadow_quality", "Local shadow quality", "Quality of the shadows of local lights.", 0x4b8, Kind::I32, QUALITY, When::Reset),
    untested("mirror_quality", "Mirror quality", "Quality of mirror reflections.", 0x4bc, Kind::I32, QUALITY, When::Reset),
    untested("particle_quality", "Particle quality", "Quality of particles.", 0x4c0, Kind::I32, QUALITY, When::Now),
    untested("reflection_quality", "Reflection quality", "Quality of reflections.", 0x4c4, Kind::I32, QUALITY, When::Reset),
    untested("subsurface_scatter_quality", "Subsurface scattering", "Quality of subsurface scattering (skin and the like).", 0x4c8, Kind::I32, QUALITY, When::Reset),
    untested("tessellation", "Tessellation", "Tessellation level.", 0x4d0, Kind::I32, QUALITY, When::Now),
    untested("texture_quality", "Texture quality", "Texture quality; no reader of it was found.", 0x4d4, Kind::I32, QUALITY, When::Now),
    untested("volumetrics_quality", "Volumetrics quality", "Quality of volumetric effects (fog, light shafts).", 0x4d8, Kind::I32, QUALITY, When::Now),
    untested("water_quality", "Water quality", "Quality of water.", 0x4dc, Kind::I32, QUALITY, When::Now),
    untested("async_compute_enabled", "Asynchronous compute", "Lets the title run work on its asynchronous compute queue.", 0x4f0, Kind::Bool, SWITCH, When::Now),
    // Binary test (`test ecx, ecx; cmove` at +0x224372D -> +0x58A5900): off (0) vs on (non-zero).
    untested("alpha_transmission", "Light through thin surfaces", "Quality of light through thin surfaces (leaves, cloth).", 0x4f4, Kind::I32, SWITCH, When::Now),
    // Written via +0x2243751 -> +0x5ED8050 but absent from frame_settings_needs_restart_cmp
    // (+0x22448C0); BVH tier distances (+0x5C137B0) and arena budget (+0x325E740) rebuild at start / reset.
    untested("bvh_quality", "Ray-tracing structure quality", "Quality of the ray-tracing structures.", 0x4f8, Kind::I32, QUALITY, When::Start("ray-tracing BVH tiers are rebuilt at startup or on a frame reset")),
    untested("damage_models_enabled", "Damage models", "Damage models of vehicles and objects.", 0x4fc, Kind::Bool, SWITCH, When::Now),
    untested("decal_quality", "Decal quality", "Quality of decals.", 0x500, Kind::I32, QUALITY, When::Now),
    untested("decoration_texture_shift", "Decoration texture shift", "Resolution of decoration textures, as a power-of-two shift down.", 0x504, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Reset),
    untested("deepsurface_quality", "Deep surface quality", "Quality of deep surfaces (snow, mud, sand that deforms).", 0x508, Kind::I32, QUALITY, When::Reset),
    // Clamped to [0.0, 1.0] in +0x5AD0A66 -> +0x5AD0B50 (interpolates screen-space shadow params).
    untested("directional_screen_space_shadow_quality", "Sun screen-space shadows", "Quality of the sun's screen-space shadows.", 0x50c, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0)], When::Now),
    untested("fur_display_quality", "Fur display quality", "Quality of fur.", 0x514, Kind::I32, QUALITY, When::Now),
    untested("grass_lod", "Grass detail distance", "Distance scale of grass detail.", 0x518, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("hair_gpu_memory_budget", "Hair memory budget", "Memory budget of hair on the card.", 0x51c, Kind::I32, QUALITY, When::Now),
    untested("hair_simulation_quality", "Hair simulation quality", "Quality of the hair simulation.", 0x520, Kind::I32, QUALITY, When::Now),
    untested("object_detail_distance", "Object detail distance", "Distance scale of object detail.", 0x524, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_all", "Texture distance, all", "Texture detail distance scale, all textures.", 0x528, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_high_mat", "Texture distance, high mat.", "Texture detail distance scale, high-detail materials.", 0x52c, Kind::F32, &[c("0.0625", 0.0625), c("0.125", 0.125), c("0.1875", 0.1875), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("texture_distance_medium_mat", "Texture distance, medium mat.", "Texture detail distance scale, medium-detail materials.", 0x530, Kind::F32, &[c("0.125", 0.125), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("2", 2.0)], When::Now),
    untested("texture_distance_low_mat", "Texture distance, low mat.", "Texture detail distance scale, low-detail materials.", 0x534, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_buildings", "Texture distance, buildings", "Texture detail distance scale, buildings.", 0x538, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_objects", "Texture distance, objects", "Texture detail distance scale, objects.", 0x53c, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_hd_models", "Texture distance, HD models", "Texture detail distance scale, high-detail models.", 0x540, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_lone_hd", "Texture distance, lone HD", "Texture detail distance scale, high-detail models without a parent.", 0x544, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_distant", "Texture distance, distant", "Texture detail distance scale, distant models.", 0x548, Kind::F32, &[c("0.5", 0.5), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("texture_distance_far_1", "Texture distance, far 1", "Texture detail distance scale, far models, level 1.", 0x54c, Kind::F32, &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("16", 16.0)], When::Now),
    untested("texture_distance_far_2", "Texture distance, far 2", "Texture detail distance scale, far models, level 2.", 0x550, Kind::F32, &[c("2", 2.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("32", 32.0)], When::Now),
    untested("texture_distance_far_3", "Texture distance, far 3", "Texture detail distance scale, far models, level 3.", 0x554, Kind::F32, &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("64", 64.0)], When::Now),
    untested("texture_distance_far_4", "Texture distance, far 4", "Texture detail distance scale, far models, level 4.", 0x558, Kind::F32, &[c("8", 8.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("48", 48.0), c("64", 64.0), c("128", 128.0)], When::Now),
    untested("small_cull_threshold", "Small object cull size", "Size under which small objects are not drawn.", 0x55c, Kind::F32, &[c("0", 0.0), c("0.5", 0.5), c("1", 1.0), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_upgrades_a_frame", "Texture upgrades a frame", "Texture detail upgrades the streamer makes a frame at most.", 0x560, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("5", 5.0), c("10", 10.0), c("20", 20.0), c("40", 40.0)], When::Now),
    untested("texture_streaming_quality", "Texture streaming quality", "Quality of texture streaming.", 0x564, Kind::I32, QUALITY, When::Now),
    untested("lens_flares_screen_res_div_exponent", "Lens flare resolution shift", "Resolution of lens flares, as a power-of-two division of the screen.", 0x568, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)], When::Now),
    untested("people_texture_limit", "People texture limit", "Highest texture quality of people.", 0x57c, Kind::I32, QUALITY, When::Now),
    untested("people_props_texture_limit", "People props texture limit", "Highest texture quality of people's props.", 0x580, Kind::I32, QUALITY, When::Now),
    untested("pom_quality", "Parallax occlusion quality", "Quality of parallax occlusion mapping.", 0x584, Kind::I32, QUALITY, When::Now),
    untested("rt_directional_shadows", "Ray-traced sun shadows", "Ray-traced shadows of the sun.", 0x588, Kind::I32, QUALITY, When::Now),
    untested("rt_local_shadows", "Ray-traced local shadows", "Ray-traced shadows of local lights.", 0x58c, Kind::I32, QUALITY, When::Now),
    untested("rt_lod_light_shadows", "Ray-traced distant lights", "Ray-traced shadows of distant lights.", 0x590, Kind::Bool, SWITCH, When::Now),
    untested("rt_dynamic_shadows", "Ray-traced moving shadows", "Ray-traced shadows of moving objects.", 0x591, Kind::Bool, SWITCH, When::Now),
    untested("shadow_alpha_shadow_quality", "See-through shadow quality", "Quality of shadows of see-through surfaces.", 0x59c, Kind::I32, QUALITY, When::Now),
    untested("shadow_alpha_tinted_shadows", "Tinted see-through shadows", "Tinted shadows of see-through surfaces.", 0x5a0, Kind::Bool, SWITCH, When::Now),
    // Binary check in +0x22436F4 -> +0x58CB810: <= 0 off, > 0 clamped to 1.
    untested("shadow_grass_shadows", "Grass shadows", "Quality of grass shadows.", 0x5a4, Kind::I32, SWITCH, When::Now),
    untested("shadow_long_shadows", "Long shadows", "Long shadows.", 0x5a8, Kind::Bool, SWITCH, When::Now),
    untested("shadow_particle_shadows", "Particle shadows", "Shadows of particles.", 0x5a9, Kind::Bool, SWITCH, When::Now),
    untested("shadow_soft_shadows", "Soft shadows", "Soft shadows.", 0x5ac, Kind::I32, QUALITY, When::Reset),
    untested("sharpen_intensity", "Sharpening strength (adv.)", "A second sharpening strength, of the advanced part; no reader of it was found.", 0x5b4, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.25", 1.25), c("1.5", 1.5), c("2", 2.0)], When::Now),
    untested("ssro_sample_count", "Screen-space samples", "Samples of the screen-space reflection and occlusion.", 0x5b8, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("transfer_queues_enabled", "Transfer queues", "Lets the title use its transfer queues.", 0x5c4, Kind::Bool, SWITCH, When::Now),
    untested("tree_quality", "Tree quality", "Quality of trees.", 0x5c8, Kind::I32, QUALITY, When::Now),
    untested("tree_tessellation_enabled", "Tree tessellation", "Tessellation of trees.", 0x5cc, Kind::Bool, SWITCH, When::Now),
    untested("imposter_quality", "Imposter quality", "Quality of imposters (flat stand-ins for distant objects).", 0x5d0, Kind::I32, QUALITY, When::Now),
    // +0x551879A multiplies vehicle LOD distance by `(bias + 1.0f)`; floor at -0.75 (0.25x) so -1.0 cannot zero distances.
    untested("vehicle_lod_bias", "Vehicle detail bias", "Detail bias of vehicles.", 0x5d4, Kind::F32, &[c("-0.75", -0.75), c("-0.5", -0.5), c("-0.25", -0.25), c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("vehicle_texture_limit", "Vehicle texture limit", "Highest texture quality of vehicles.", 0x5d8, Kind::I32, QUALITY, When::Now),
    untested("vehicle_hd_count", "High-detail vehicles", "Vehicles in high detail at once.", 0x5dc, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0)], When::Now),
    untested("volumetrics_lighting_quality", "Volumetric lighting quality", "Quality of the lighting of volumetric effects.", 0x5e0, Kind::I32, QUALITY, When::Reset),
    untested("volumetrics_raymarch_resolution_unclamped", "Volumetric full resolution", "Ray marching of volumetric effects at an unclamped resolution.", 0x5e8, Kind::Bool, SWITCH, When::Reset),
    untested("water_lighting_quality", "Water lighting quality", "Quality of the lighting of water.", 0x5ec, Kind::I32, QUALITY, When::Reset),
    untested("water_reflection_res_x", "Water reflection width", "Width of the water reflection.", 0x5f0, Kind::I32, &[c("256", 256.0), c("512", 512.0), c("1024", 1024.0), c("2048", 2048.0)], When::Now),
    untested("water_reflection_res_y", "Water reflection height", "Height of the water reflection.", 0x5f4, Kind::I32, &[c("128", 128.0), c("256", 256.0), c("512", 512.0), c("1024", 1024.0)], When::Now),
    untested("water_reflection_ssr", "Water screen-space reflection", "Screen-space reflections on water.", 0x5f8, Kind::Bool, SWITCH, When::Now),
    untested("water_simulation_quality", "Water simulation quality", "Quality of the water simulation.", 0x604, Kind::I32, QUALITY, When::Reset),
    untested("water_surface_wave_sim_quality", "Water wave simulation", "Quality of the water surface wave simulation.", 0x608, Kind::I32, QUALITY, When::Now),
    untested("water_tessellation_quality", "Water tessellation", "Tessellation of water.", 0x60c, Kind::I32, QUALITY, When::Now),
    untested("weapon_texture_limit", "Weapon texture limit", "Highest texture quality of weapons.", 0x610, Kind::I32, QUALITY, When::Now),
    // Clamped to [0.0, 1.0] in +0x5AD09FD..+0x5AD0A5E (interpolates world height shadow params).
    untested("world_height_shadow_quality", "Height-map shadow quality", "Quality of the world height-map shadows.", 0x614, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0)], When::Now),
    untested("map_msaa", "Map multisampling", "Multisampling of the map.", 0x618, Kind::Bool, SWITCH, When::Now),
    untested("vrs_enabled", "Variable-rate shading", "Variable-rate shading.", 0x619, Kind::Bool, SWITCH, When::Now),
    untested("timecycle_quality", "Time-of-day quality", "Quality of the time-of-day effects.", 0x61c, Kind::I32, QUALITY, When::Now),
    untested("texture_level_bias", "Texture level bias", "Texture level bias added by hand (below 0 sharper, above 0 blurrier).", 0x620, Kind::F32, &[c("-2", -2.0), c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
];

