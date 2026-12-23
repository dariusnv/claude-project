//! Keep the title's dependent culling pipeline chain available before its draws.
//!
//! The title builds a depth pyramid, resets culling counters, and then fills
//! those counters with visibility results consumed by indirect mesh dispatches.
//! If one of those pipelines is skipped or its first draw returns before the
//! host pipeline exists, later draws can consume stale counters from another
//! frame and make trees or objects flicker. Culling-chain pipelines therefore
//! wait for creation on first use: a compute one always did
//! (`crate::pipeline`'s `effective_wait_budget`), and a pixel-stage one (the
//! depth pyramid's downsample) is neither skipped while new to the cache nor
//! dropped when the frame's wait budget runs out.

/// The title's entry-point name from a shader container, including `_Wrapped`.
fn entry_name(container: &[u8]) -> Option<&str> {
    const END: &[u8] = b"_Wrapped";
    let end = container.windows(END.len()).position(|w| w == END)? + END.len();
    let start = container[..end]
        .iter()
        .rposition(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
        .map_or(0, |i| i + 1);
    std::str::from_utf8(&container[start..end]).ok()
}

/// The program name embedded in a shader container, without its group or
/// wrapper suffix.
pub(crate) fn program_name(container: &[u8]) -> Option<&str> {
    let name = entry_name(container)?.strip_suffix("_Wrapped")?;
    (name.len() >= 4).then_some(name)
}

/// Remove an optional eight-digit hash suffix.
pub(crate) fn bare(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((head, tail)) if tail.len() == 8 && tail.bytes().all(|byte| byte.is_ascii_hexdigit()) => head,
        _ => name,
    }
}

/// Whether a program builds the depth pyramid, resets culling counts, or
/// produces the visibility results consumed by indirect mesh dispatches.
fn in_chain(name: &str) -> bool {
    let name = bare(name);
    let has = |part: &str| name.contains(part);
    has("DepthPyramid")
        || has("DownsampleMinDepth")
        || has("HiZ")
        || has("Hiz")
        || has("BatchCull")
        || has("CullMeshlets")
        || has("CulledMeshlet")
        || has("BatchCSCull")
        || has("BatchNoCull")
        || has("CullMaskPass")
        || name == "CS_Visibility"
}

/// Whether the title's name says the program draws shadows
/// (`MS_VS_CascadeShadows_draw`, ...). A far cascade is drawn once and kept:
/// a caster skipped there stays missing until the cascade is drawn again.
pub(crate) fn draws_shadows(container: &[u8]) -> bool {
    program_name(container).is_some_and(|name| name.contains("Shadow"))
}

/// Only compute and pixel shaders in the original console container participate.
pub(crate) fn of_container(stage: &str, container: &[u8]) -> bool {
    matches!(stage, "compute" | "pixel") && program_name(container).is_some_and(in_chain)
}
