//! The crowd and traffic density options (`crowd_density`,
//! `traffic_density`; `larp_hle`'s settings, F10): the title's population
//! density getters (`larp_game::hooks::Population`) return a multiplier in
//! xmm0, and `apps/larp` `hooks.rs` `population` detours them to multiply
//! it by [`CROWD`], [`CROWD_POOL`] or [`TRAFFIC`] on its way back. From
//! vodka (skuza-oss, 225e47f8), itself larpcity/larp PR #2563: its getters,
//! its scales (0 to 1.5, the people pool's share held to 1) and its rule
//! that a group whose getters were not all hooked stays at the title's own.
//!
//! Ours, after dilih's port: the hooks are placed only when a density other
//! than 100% is set at the start, so the default runs the title's code as
//! it was. The getters only steer how many people and vehicles the title
//! spawns and keeps around: none is taken away by the layer.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

const ONE: u32 = 1.0_f32.to_bits();

/// The scales the hooks' `vmulss` reads, as f32 bits: 1.0 (the title's own)
/// until a group's hooks are all placed.
pub static CROWD: AtomicU32 = AtomicU32::new(ONE);
/// The people pool's share to fill: the crowd's scale, at most 1.
pub static CROWD_POOL: AtomicU32 = AtomicU32::new(ONE);
pub static TRAFFIC: AtomicU32 = AtomicU32::new(ONE);

/// The two groups of getters.
#[derive(Clone, Copy)]
pub enum Group {
    Crowd,
    Traffic,
}

/// What is asked of each group, as f32 bits.
static ASKED: [AtomicU32; 2] = [AtomicU32::new(ONE), AtomicU32::new(ONE)];
/// Which groups had every getter hooked.
static HOOKED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
fn load(a: &AtomicU32) -> f32 {
    f32::from_bits(a.load(Relaxed))
}

/// The scale a group's hooks multiply by.
fn effective(group: Group) -> f32 {
    let i = group as usize;
    if !HOOKED[i].load(Relaxed) {
        return 1.0;
    }
    load(&ASKED[i])
}

fn sync() {
    let crowd = effective(Group::Crowd);
    CROWD.store(crowd.to_bits(), Relaxed);
    CROWD_POOL.store(crowd.min(1.0).to_bits(), Relaxed);
    TRAFFIC.store(effective(Group::Traffic).to_bits(), Relaxed);
}

/// The density asked of `group`: a choice's value, or `None`, the title's
/// own.
pub fn set(group: Group, value: Option<f64>) {
    let v = match value {
        Some(v) if v.is_finite() => v.clamp(0.0, 1.5) as f32,
        _ => 1.0,
    };
    ASKED[group as usize].store(v.to_bits(), Relaxed);
    sync();
}

/// Whether the start should place the hooks: a density other than 100% is
/// asked of either group.
pub fn placing() -> bool {
    ASKED.iter().any(|a| a.load(Relaxed) != ONE)
}

/// Which groups had every getter hooked (`apps/larp` `hooks.rs`
/// `population`); the others stay at the title's own.
pub fn hooked(crowd: bool, traffic: bool) {
    HOOKED[0].store(crowd, Relaxed);
    HOOKED[1].store(traffic, Relaxed);
    sync();
}

/// Whether a change of `group`'s density takes effect in this run.
pub fn live(group: Group) -> bool {
    HOOKED[group as usize].load(Relaxed)
}

/// The scales now applied, crowd and traffic (the performance panel,
/// `crate::hud`).
pub(crate) fn now() -> [f32; 2] {
    [Group::Crowd, Group::Traffic].map(effective)
}
