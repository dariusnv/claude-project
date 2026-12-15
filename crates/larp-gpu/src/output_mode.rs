//! The output mode and the sizes of the display planes composited into it
//! are independent. In particular a 1080p scene can carry a 4K UI plane.
use std::sync::OnceLock;

type Size = (u32, u32);
static SELECTED: OnceLock<Size> = OnceLock::new();
static MAX_IMPLICIT: OnceLock<Size> = OnceLock::new();

/// Set at launch only; the title's resolution setting requires a restart.
pub fn set_present_size(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = SELECTED.set((width, height));
    }
}

/// The output size this run put into the title's settings, if it put one
/// (else the title's own, which is not known here).
pub(crate) fn selected() -> Option<Size> {
    SELECTED.get().copied()
}

/// The most a picture sized by the title's planes may be (no output size was
/// put into the title's settings): set at launch for the Series S, whose
/// 1920x1080 scene carries a 3840x2160 interface plane that would otherwise
/// make the picture 3840x2160.
pub fn set_default_present_cap(width: u32, height: u32) {
    if width != 0 && height != 0 {
        let _ = MAX_IMPLICIT.set((width, height));
    }
}

pub(crate) fn for_planes(scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    resolve(SELECTED.get().copied(), MAX_IMPLICIT.get().copied(), scene, overlays)
}

fn resolve(selected: Option<Size>, cap: Option<Size>, scene: Size, overlays: impl Iterator<Item = Size>) -> Size {
    selected.unwrap_or_else(|| {
        let (w, h) = overlays.fold(scene, |(w, h), (x, y)| (w.max(x), h.max(y)));
        match cap {
            Some((cw, ch)) => (w.min(cw), h.min(ch)),
            None => (w, h),
        }
    })
}

