//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share.

mod allocators;
mod texheap;
mod barriers;
mod byteviews;
mod calls;
mod cardtime;
pub mod cpuprof;
mod cullfirst;
mod darkedges;
mod ahead;
mod heaps;
mod sparse;
pub mod cardmem;
mod bgidle;
mod bufahead;
mod ownedslab;
pub mod heapfeed;
pub mod pager;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
pub mod bvh;
pub mod dlss;
pub mod dlssfg;
pub mod copyback;
pub mod density;
pub mod descriptor;
pub mod device;
mod draw;
mod drivercache;
pub mod dxgi;
pub mod fence;
pub mod frame;
pub mod hdr;
pub mod hud;
mod finals;
mod fillclose;
mod formatviews;
pub mod gpuprof;
mod hairtables;
mod halves;
mod heappass;
mod host;
mod inair;
mod indirect;
pub mod list;
pub mod object;
pub mod overlay;
pub mod perf;
mod persecond;
mod threadcpu;
mod prof;
mod output_mode;
pub mod pipeline;
mod primitive;
pub mod query;
pub mod queue;
mod record;
mod queues;
#[cfg(feature = "inspect")]
mod inspect;
mod nativecolour;
mod nvperf;
pub mod reflex;
mod resethold;
pub mod rr;
mod rrhit;
pub mod regions;
mod residency;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
pub mod sampler;
pub mod shader_cache;
pub mod shader_replace;
mod memory;
mod shadow;
pub mod shot;
pub mod sharpen;
mod safecopy;
mod staging;
pub mod signature;
pub mod texevents;
pub mod texjobs;
mod texture;
mod titleviews;
mod twinproof;
pub mod planes;
pub mod streamed;
pub mod tablefill;
mod watch;
pub mod wcheap;
pub mod wcdemand;

pub use host::{hide_cursor, on_failure, renderer_resetting, window_message};
pub use output_mode::set_present_size;
pub use titleviews::title_memory_view;
/// The F10 `vignette` option, for the translator (`larp_shader::emit::set_vignette`).
pub use larp_shader::emit::set_vignette;
/// The F10 `depth_of_field` option, for the translator (`larp_shader::emit::set_depth_of_field`).
pub use larp_shader::emit::set_depth_of_field;
pub use watch::{
    kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped, title_memory_remapping,
    title_memory_view_again,
};

