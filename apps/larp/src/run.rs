use std::path::Path;

use anyhow::{Context, Result};

use crate::Console;

pub fn run(exe: &Path, execute: bool, console: Option<Console>, title_args: &[String]) -> Result<()> {
    use std::sync::Arc;
    use larp_hle::{HleResolver, HostPolicy};
    use larp_loader::WithTitleDlls;

    // A title that relaunched itself: the old process must be gone first.
    larp_hle::modules::lifecycle::wait_for_previous();
    if execute {
        // Before the graphics driver and its caches take the low 4 GiB.
        larp_hle::modules::xmem::hold_low_memory_before_device();
    }
    let cfg = larp_core::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = larp_loader::prepare_owned(original)?;
    let hash = prepared.original_hash.to_hex();

    let title_dir = exe.parent().unwrap_or(Path::new("."));
    // A missing manifest leaves id 0 and no storage quota.
    let manifest =
        std::fs::read_to_string(title_dir.join("MicrosoftGame.config")).unwrap_or_default();
    let title = larp_hle::runtime::Title::from_manifest(&manifest);
    let images = cfg.cache_subdir("images")?;
    larp_hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, cfg.cache_subdir("pipelines")?);
    // Our replacement shaders, before the title starts.
    larp_hle::modules::d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    larp_hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    // Keep an owner in this scope until the watchdog guard has joined its worker.
    let image = Arc::new(larp_loader::load(&prepared, &images)?);
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`larp_gpu::pipeline`, "wait for every pipeline").
    larp_hle::modules::d3d12x::feed_watchdog_at(larp_loader::watchdog_heartbeat(image.base()));

    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks the size of the title's image, in physical
    // memory).
    drop(prepared);
    larp_hle::runtime::set_main_image(image.base());
    larp_hle::runtime::set_image_path(image.base(), exe);
    larp_hle::modules::kernel::set_title_args(exe, title_args);
    let resolver = HleResolver::new(HostPolicy::default());
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    larp_hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    larp_hle::modules::files::mount_at('T', &temp);
    larp_hle::runtime::set_title(larp_hle::runtime::Title { storage, ..title });
    // The command line's console, else Series X: before any title code asks.
    let series_s = console == Some(Console::SeriesS);
    if series_s {
        larp_hle::console::set(larp_hle::console::Console::SeriesS);
        println!("console        {}", larp_hle::console::current().name());
    }
    let dlls = larp_loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        larp_hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    // The title's Bink exports go through the intro skipper (the `skip_intro` option, read
    // when the intro opens).
    let with_dlls = larp_hle::modules::bink::SkipIntro { inner: &with_dlls };
    for (_, dll) in &dlls {
        dll.bind_imports(&with_dlls)?;
    }
    image.bind_imports(&with_dlls)?;
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }
    larp_hle::modules::xmem::hold_low_memory();
    // The package's size, which the title asks for with an installation's
    // progress, is counted now off the title's threads.
    std::thread::spawn(larp_hle::modules::xpackage::package_bytes);
    // The frame log goes beside the launcher's log, in `logs` next to the
    // cache folder, or in the cache folder when there is none.
    let logs = cfg.cache_dir.parent().map(|p| p.join("logs")).filter(|d| d.is_dir());
    larp_hle::perf::start(&logs.unwrap_or_else(|| cfg.cache_dir.clone()));

    larp_hle::modules::gameinput::stop_rumble_on_console_close();
    // Stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            larp_hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    // The settings file before the hooks that read it.
    larp_hle::settings::load(larp_hle::runtime::title().settings_file());
    if let Some(res) = larp_hle::settings::requested_resolution() {
        crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
    } else if series_s {
        // Its own output is 1920x1080, under an interface plane of 3840x2160.
        larp_hle::modules::d3d12x::set_default_present_cap(1920, 1080);
    }
    larp_hle::runtime::use_console_timers();
    larp_hle::runtime::use_game_priority();
    // What this PC lacks for a session, said in the log and on the screen.
    crate::startcheck::run();
    larp_hle::aslr::report();
    // The driver's shader cache file of the game, before the device maps it.
    crate::drivercache::at_start(&cfg.cache_dir);
    // Before any hook: it aims the title's instructions at moved arrays, and a detour's copy of some would not follow.
    crate::subrender::recording_threads(&hash, image.base()).map_err(anyhow::Error::msg)?;
    // The water disturbers' order against their rotation (build 1.0.2.1 only). Ahead of the other hooks: it compares
    // the title's bytes as shipped before it places anything.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::water_order::install(&hash, image.base(), image.info().size_of_image as usize) };
    crate::title_patches::add_loops(&hash, image.base());
    crate::title_patches::slot_sweep(&hash, image.base());
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::frame_stall_break(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    crate::hooks::pool_walk(&hash, image.base());
    crate::hooks::pool_take_trap(&hash, image.base());
    crate::hooks::job_pool(&hash, image.base());
    crate::record_pools::install(&hash, image.base());
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { larp_hle::childguard::install(&hash, image.base()) };
    crate::hooks::record_set_guard(&hash, image.base(), image.info().size_of_image as usize);
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::reflex(&hash, image.base());
    crate::join_wake::install(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image, series_s)?;
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::lod_scale(&hash, image.base());
    crate::hooks::tex_job_limits(&hash, image.base());
    crate::hooks::population(&hash, image.base());
    larp_hle::cheats::install(&hash, image.base(), image.info().size_of_image as usize);
    crate::hooks::turn_limit(&hash, image.base());
    crate::hooks::hair_box(&hash, image.base());
    crate::hooks::heat_haze(&hash, image.base());
    crate::hooks::reflections(&hash, image.base(), series_s);
    crate::hooks::aim_vignette(&hash, image.base());
    crate::hooks::screen_fx(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    larp_hle::weather::install(&hash, image.base(), image.info().size_of_image as usize);
    larp_hle::rtguards::install(&hash, image.base(), image.info().size_of_image as usize);
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { image.clone().spawn_main(dlls)? };
    main.join().map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    Ok(())
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `larp_gpu::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &larp_loader::LoadedImage, hash: &str) -> Result<()> {
    use larp_hle::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// The title's FidelityFX upscaler is answered
/// by DLSS (`larp_gpu::dlss`): the four FidelityFX imports go to the layer
/// and the title's upscaler pick is detoured to the FidelityFX path.
/// Everything is checked first (the build's hooks, the imports, NGX on the
/// host device); what is missing is said, and the title is then left as it
/// is, but for a Series S's pick: the title picks FidelityFX there by
/// itself, which nothing answers then, so the pick alone is detoured and
/// gives the title's own upscaler.
fn dlss(hash: &str, image: &larp_loader::LoadedImage, series_s: bool) -> Result<()> {
    use larp_hle::dlss;
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let mode = larp_game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used();
        if let (true, Some(mode)) = (series_s, &mode) {
            crate::hooks::upscaler_mode_pick_only(image.base(), mode);
        }
    };
    let Some(mode) = mode else {
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    if let Err(why) = dlss::prepare() {
        not_used(&format!("DLSS is not there: {why}"));
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
    }
    // The title's camera, for frame generation (off until asked for in
    // the settings menu).
    if crate::hooks::upscaler_mode(image.base(), &mode) {
        crate::hooks::camera_source(hash, image.base());
    }
    Ok(())
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &larp_hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !larp_hle::registry().iter().any(|m| m.serves(dll))
}
