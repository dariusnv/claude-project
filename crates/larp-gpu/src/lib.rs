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
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod allocators;
mod texheap;
mod barriers;
mod byteviews;
mod pix;
mod made;
mod ahead;
mod heaps;
mod sparse;
pub mod cardmem;
mod hostmem;
mod drivercache;
mod poolheap;
mod ownedslab;
pub mod heapfeed;
pub mod pager;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
pub mod bvh;
pub mod dlss;
/// The programs of the title's depth of field, listed; nothing acts on them yet.
pub mod capture;
pub mod console;
pub mod copyback;
pub mod descriptor;
pub mod device;
mod draw;
mod perf_flags;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod finals;
mod fillclose;
mod formatviews;
mod halves;
mod host;
mod indirect;
pub mod list;
pub mod object;
pub mod overlay;
mod output_mode;
pub mod pipeline;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
pub mod reflex;
pub mod regions;
mod residency;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
mod sampler;
pub mod shader_cache;
pub mod shader_replace;
mod memory;
mod shadow;
mod safecopy;
mod staging;
pub mod signature;
pub mod texevents;
mod tdr;
mod texture;
mod titleviews;
pub mod planes;
mod stall;
pub mod streamed;
pub mod tablefill;
mod watch;
pub mod wcheap;
pub mod wcdemand;

pub use host::{
    alt_enter, hide_cursor, on_alt_enter, on_every_report,
    on_failure, on_frame_thread, on_recording_thread, on_report, set_borderless,
};
pub use output_mode::{set_default_present_cap, set_output_sizes, set_present_size};
pub use hostmem::title_wc_heap;
pub use tdr::{REMOVAL_MARK as TDR_REMOVAL_MARK, ROOMY_DELAY as TDR_ROOMY_DELAY};
pub use titleviews::title_memory_view;
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};

