// Adapted from LarpSandwich 0.1.7 experimental (GPL-3.0).
//! The reflection programs that read an extra user-data word in the translator's
//! by_hash/code.rs rules. Zero keeps the title's filter, 31 shifts its weight away.
//! Water takes a sample-table offset instead. Its pattern moves every eight frames.

use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Program {
    Filter,
    Distance,
    Budget,
    OpaqueRays,
    WaterRays,
    Opaque,
    Water,
    Glass,
}

impl Program {
    pub(crate) fn of(hash: &str, words: &[larp_shader::emit::UserData]) -> Option<Self> {
        let program = match hash {
            "63381c3250b287fa" | "ff6fdf23ce0b9048" | "dce085c07b9414b6" => Self::Filter,
            crate::rrhit::RESOLVE => Self::Distance,
            "03e3e26783a5799b" | "f0c91b4d2578f5bf" => Self::Budget,
            "7168dd781ca7efb9" | "fd8393c7f4e0e3da" => Self::OpaqueRays,
            "049459e0c78e0d50" | "11276d0c8bbe180a" => Self::WaterRays,
            "4031c6c05fa7ec48" => Self::Opaque,
            "441c0b3940ddfa2d" => Self::Water,
            "1069ceb574bc92ca" => Self::Glass,
            _ => return None,
        };
        let index = program.index();
        words.iter().any(|u| u.index == index && u.root == larp_shader::RootType::Constants
            && u.slot == 2 && u.dword == index - 6).then_some(program)
    }

    fn index(self) -> u32 {
        if matches!(self, Self::Filter | Self::Distance) { 6 } else { 7 }
    }

    pub(crate) fn write(self, values: &mut [u32]) {
        values[self.index() as usize] = if !active() {
            0
        } else if self == Self::WaterRays {
            ((crate::queue::presented() >> 3) & 31) as u32
        } else if self == Self::Filter || FULL_RES_REFLECTIONS.load(Relaxed) {
            31
        } else {
            0
        };
    }
}

// Bypass filtering only after NGX took a frame without resetting its history.
static HISTORY: AtomicBool = AtomicBool::new(false);

pub(crate) fn history(ready: bool) {
    HISTORY.store(ready, Relaxed);
}

fn active() -> bool {
    HISTORY.load(Relaxed) && WATCH.load(Relaxed)
        && crate::frame::current().saturating_sub(LAST_READY.load(Relaxed)) <= 1
}
