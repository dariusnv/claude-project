//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
mod cell_sun;
pub mod code_only;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;
pub mod wave_skip;

pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

/// The translator's own sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1), and so does one that changed only comments or white space,
/// since the key takes each text through [`code_only::code_only`]. Every
/// source file of the crate but the data files of the
/// rules by hash (`emit/by_hash/*.rs` and `emit/sites/table.rs`, the
/// tables read by the code of `emit::by_hash` and `emit::sites`): each
/// translation is kept by what of them applies to its program instead
/// ([`emit::rules_for`]).
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("cell_sun.rs"),
        include_str!("code_only.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/alike.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/bitcode/opt/bitcode_passes.rs"),
        include_str!("emit/bitcode/opt/bounded_loops.rs"),
        include_str!("emit/bitcode/opt/clamped_loads.rs"),
        include_str!("emit/bitcode/opt/carried.rs"),
        include_str!("emit/bitcode/opt/contract.rs"),
        include_str!("emit/bitcode/opt/cube.rs"),
        include_str!("emit/bitcode/opt/counters.rs"),
        include_str!("emit/bitcode/opt/guarded.rs"),
        include_str!("emit/bitcode/opt/guarded_joins.rs"),
        include_str!("emit/bitcode/opt/flm_bounds.rs"),
        include_str!("emit/bitcode/opt/guarded_facts.rs"),
        include_str!("emit/bitcode/opt/half_trips.rs"),
        include_str!("emit/bitcode/opt/inf_tests.rs"),
        include_str!("emit/bitcode/opt/lanes.rs"),
        include_str!("emit/bitcode/opt/ladder.rs"),
        include_str!("emit/bitcode/opt/low_bits.rs"),
        include_str!("emit/bitcode/opt/lds_bounds.rs"),
        include_str!("emit/bitcode/opt/mesh_counts.rs"),
        include_str!("emit/bitcode/opt/finite.rs"),
        include_str!("emit/bitcode/opt/float_ranges.rs"),
        include_str!("emit/bitcode/opt/hold_less.rs"),
        include_str!("emit/bitcode/opt/float_folds.rs"),
        include_str!("emit/bitcode/opt/once.rs"),
        include_str!("emit/bitcode/opt/picks.rs"),
        include_str!("emit/bitcode/opt/proven_guards.rs"),
        include_str!("emit/bitcode/opt/quads.rs"),
        include_str!("emit/bitcode/opt/ranges.rs"),
        include_str!("emit/bitcode/opt/rejoin.rs"),
        include_str!("emit/bitcode/opt/reciprocal.rs"),
        include_str!("emit/bitcode/opt/retype.rs"),
        include_str!("emit/bitcode/opt/flow.rs"),
        include_str!("emit/bitcode/opt/table.rs"),
        include_str!("emit/bitcode/opt/turns.rs"),
        include_str!("emit/bitcode/opt/truths.rs"),
        include_str!("emit/bitcode/opt/own_table.rs"),
        include_str!("emit/bitcode/opt/quad_slope.rs"),
        include_str!("emit/bitcode/opt/twins.rs"),
        include_str!("emit/bitcode/opt/road.rs"),
        include_str!("emit/bitcode/opt/udiv.rs"),
        include_str!("emit/bitcode/opt/votes.rs"),
        include_str!("emit/bitcode/opt/waterfall.rs"),
        include_str!("emit/bitcode/pairs.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/counted.rs"),
        include_str!("emit/exchanges.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/hdr_join.rs"),
        include_str!("emit/intersect.rs"),
        include_str!("emit/join.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/lower/direct.rs"),
        include_str!("emit/lower/perm.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/needless_votes.rs"),
        include_str!("emit/out_rows.rs"),
        include_str!("emit/own_bits.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/ray_id_reads.rs"),
        include_str!("emit/rayquery.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/scalar_wave.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/sites.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/wave.rs"),
        include_str!("gfx10/fields.rs"),
        include_str!("gfx10/mod.rs"),
        include_str!("gfx10/opcodes.rs"),
        include_str!("io.rs"),
        include_str!("ir.rs"),
        include_str!("lib.rs"),
        include_str!("native.rs"),
        include_str!("resource.rs"),
        include_str!("spill.rs"),
        include_str!("structure.rs"),
        include_str!("wave_skip.rs"),
    ]
}
