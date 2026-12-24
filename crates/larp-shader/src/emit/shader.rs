//! A DXIL vertex, pixel, compute or mesh shader under construction: the module,
//! the `dx.op` declarations it calls, its signatures and bound resources,
//! and the metadata and container that wrap it up (SM 6.6, validator 1.6).

use super::bitcode::{Attr, Md, Module, Ty, V};
use super::container::{self, Binding, Psv, SigElement};

/// Where the shader reads its user data: `b0` in this space.
pub const USER_DATA_SPACE: u32 = 0;
/// Where immediate samplers are bound: `s<n>` in this space.
pub const SAMPLER_SPACE: u32 = 0;
/// Where root CBVs and SRVs are bound: `b<root parameter index>` and
/// `t<root parameter index>` in this space.
pub const ROOT_CBV_SPACE: u32 = 1;

/// Where a table's constant views the host binds by address are: `b<reg>` in this space
/// ([`PromoCbv`]).
pub const PROMO_CBV_SPACE: u32 = 2;
/// The end of the rows a program may read through a [`PromoCbv`]: a constant buffer shows
/// 64 KiB, and the view may begin up to 255 bytes before the constants (a root constant
/// buffer view begins on 256 bytes).
pub const PROMO_CBV_MAX_BYTES: u32 = 65_280;
/// Where the lists of the stage's view tables ([`SLOT_TABLES`]) are bound a second time, as
/// constant buffers: `b<root parameter index>` in this space
/// ([`super::HostShader::flat_tables`]).
pub const FLAT_TABLE_SPACE: u32 = 3;
/// The table entries a constant buffer of list words shows.
pub const FLAT_TABLE_MAX_ENTRIES: u32 = 1 << 14;
/// The most tables a graphics stage reads so.
pub const MAX_FLAT_TABLES_GRAPHICS: usize = 3;
/// The most tables a compute program reads so.
pub const MAX_FLAT_TABLES_COMPUTE: usize = 4;
/// Where views of a table the host copies into a descriptor table of the program's own are:
/// `t<reg>` and `u<reg>` in this space ([`StaticView`]).
pub const STATIC_VIEW_SPACE: u32 = 4;
/// The most shader resource views a compute program has there.
pub const MAX_STATIC_SRVS_CS: usize = 32;
/// The most shader resource views a pixel program has there.
pub const MAX_STATIC_SRVS_PS: usize = 64;
/// The most unordered access views a program has there.
pub const MAX_STATIC_UAVS: usize = 16;

/// See [`PromoCbv::entry_idx`]: no entry of a table ([`FLAT_TABLE_MAX_ENTRIES`]).
pub const ROOT_ENTRY: u16 = u16::MAX;

/// A constant view or a buffer of a table that the program reads through a root constant buffer view of
/// its own, `b<reg>` in [`PROMO_CBV_SPACE`]. The host binds the 256 bytes the constants begin
/// in, or an earlier address, and gives the 16-byte rows between the two in the
/// [`USER_PROMO_DELTAS`] dwords.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PromoCbv {
    /// The table's root parameter and the view's entry in it; [`ROOT_ENTRY`] for the buffer
    /// that root parameter itself gives.
    pub table_slot: u8,
    pub entry_idx: u16,
    pub reg: u8,
    /// The end of the bytes the program reads through it.
    pub max_bytes: u32,
    /// The view is a buffer's, a shader resource view.
    pub raw: bool,
}

/// A view of a table at a place fixed in the code that the program reads or writes through a
/// descriptor of its own, `t<reg>` or `u<reg>` in [`STATIC_VIEW_SPACE`]: the host copies the
/// view into a descriptor table bound for the program. Never a view the list may give as
/// bytes in the heap view: its entry is among [`super::HostShader::slot_views`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StaticView {
    pub reg: u8,
    /// The table's root parameter and the view's entry in it.
    pub table_slot: u8,
    pub entry_idx: u16,
    pub uav: bool,
    /// The DXIL resource kind of the handle (2 a 2D texture, 10 a typed buffer, 11 a raw one).
    pub shape: u8,
    /// The DXIL component type (4 signed, 5 unsigned, 9 float; 0 of a raw buffer).
    pub comp_ty: u8,
    pub comp_count: u8,
}

pub const LAYER_CONSTANTS_REGISTER: u32 = 13;
pub const LAYER_CONSTANTS_SPACE: u32 = 50;
pub const LAYER_CONSTANTS_BYTES: u32 = 128;

/// The root SRV `t<SLOT_STRIDES>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads buffers through descriptors it picks from the view heap at an
/// index it computes (SM 6.6 dynamic resources): a raw buffer of
/// [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the bytes per
/// element of the buffer view at heap slot `i` (0: none or not a buffer).
/// The console's descriptor holds that stride and its hardware multiplies
/// the element index by it; the program's code does not say it, and the
/// used-resource list only names what tables hold. A shader that has this
/// root SRV also tells the host that the buffer views of the whole heap
/// must be ready when it runs, not only those its tables name. The dword's
/// top bits say more of a typed buffer view ([`VIEW_INTEGER`],
/// [`VIEW_SIGNED`]): a reader of the stride takes [`VIEW_STRIDE_BITS`].
pub const SLOT_STRIDES: u8 = 255;
/// Dwords of the [`SLOT_STRIDES`] buffer: heap indices are clamped to it.
pub const SLOT_STRIDES_COUNT: u32 = 1 << 21;
/// The bits of a [`SLOT_STRIDES`] dword that hold the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// Sentinel written into [`SLOT_STRIDES`] (`t255`) for a constant buffer view
/// (`View::Constant`), distinguishing a genuine CBV from a non-buffer / null /
/// texture slot (`0`) in shaders that index `ResourceHeap`. Fits inside
/// [`VIEW_STRIDE_BITS`] so [`VIEW_INTEGER`] / [`VIEW_SIGNED`] stay clear and
/// `slot_stride()` preserves it verbatim (real buffer strides are at most 2048).
pub const SLOT_STRIDE_CBV: u32 = VIEW_STRIDE_BITS;
/// In a [`SLOT_STRIDES`] dword: a typed buffer view of an integer format
/// (`UINT` or `SINT`), whose 16-bit typed accesses (`_d16`) move the
/// channels' low 16 bits, not halves converted to and from floats (the
/// face network keeps its tensors in `R16G16B16A16_UINT` and `R16_UINT`
/// views). After VIctory 4243a96a (by cool_fox 9a6c829d6).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed (`SINT`) format.
pub const VIEW_SIGNED: u32 = 1 << 30;

/// The root SRV `t<SLOT_SHIFTS>` in [`ROOT_CBV_SPACE`] of a shader that
/// reads a buffer through a descriptor from a table or the view heap: a raw
/// buffer of [`SLOT_STRIDES_COUNT`] dwords the host keeps, dword `i` the
/// bytes (0, 4, 8 or 12) by which the raw view at host view heap slot `i`
/// begins before the console's view it was made from (0 for any other
/// kind of view). D3D12 requires a raw view to begin on 16 bytes; the
/// console's untyped views (structured and raw) begin on any dword (the
/// instance culling's index lists), so the host makes each from
/// the 16 bytes at or below its start. The shader adds the dword to every
/// byte offset through such a view, except where the sum passes 2^32 (an
/// offset the console finds outside the view stays outside it), and takes
/// it from the bytes a size query reports. Root views have their own
/// dword for it ([`USER_VIEW_BIAS`]).
///
/// A slot that shows a host ray-tracing structure has [`SHIFT_STRUCTURE`]
/// there instead.
pub const SLOT_SHIFTS: u8 = 253;

/// The [`SLOT_SHIFTS`] dword of a host view heap slot that shows a host
/// ray-tracing structure (`larp_gpu::rt::show`), and of no other slot. A
/// replacement that picks a structure from the view heap by a slot it reads
/// from memory (a light record's) traces only a slot with it
/// (`shaders/replace/trace_shadow_rays.hlsli` `shows_structure`): any other
/// descriptor read as a structure is undefined, and on AMD RDNA 2 the walk
/// took its bytes as a node address, page-faulted in the descriptor range
/// and removed the device, or never ended and hung the GPU, at the world's
/// first frames. No raw read goes through such a slot, so no offset takes it.
pub const SHIFT_STRUCTURE: u32 = 0x80;

/// `t<SLOT_TABLES>` in [`ROOT_CBV_SPACE`] is a raw buffer of host view
/// slots the host binds for the stage: a view table's user-data dword is
/// the byte offset of the table's list there times 8, and the descriptor at
/// byte `b` of the table (its address as the console code computes it) is
/// the view at the heap slot in dword `b / 32` of the list. A stage that
/// reads a view table's descriptor lists the slot in
/// [`super::HostShader::root_srvs`]. Sampler tables are not read through
/// lists.
///
/// The dword of a constant view says where its constants lie, and the
/// shader reads them as raw bytes: with [`CONSTANTS_IN_HEAP`] set, at the
/// offset in its low 28 bits, in units of 16 bytes, of the raw view at
/// heap slot [`heap_view_slot`]; otherwise at byte 0 of the raw view at the
/// heap slot the dword names.
///
/// The same dword also says where a constant buffer view of them is, which
/// rows at offsets fixed in the code are read through
/// ([`CONSTANT_WINDOW`]): with [`CONSTANTS_IN_HEAP`] set, in window `offset
/// / CONSTANT_WINDOW` ([`constant_window_slot`]), at `offset %
/// CONSTANT_WINDOW`; a dword that names a single slot ([`SINGLE_SLOTS`]),
/// at byte 0 of the view in the slot after it; any other dword, the null
/// view at [`null_constants_slot`] (zeros).
///
/// The dword of a buffer view may say the same of the view's bytes
/// ([`BYTES_IN_HEAP`]), except where the shader takes the dword as a slot
/// alone ([`super::HostShader::slot_views`]): the host then makes no view
/// of them.
pub const SLOT_TABLES: u8 = 252;

/// The bit of a constant view's dword in a table's list ([`SLOT_TABLES`])
/// that says its constants lie in title memory the card reads in place.
pub const CONSTANTS_IN_HEAP: u32 = 1 << 31;

/// The bit of a buffer view's dword in a table's list ([`SLOT_TABLES`])
/// that says its bytes lie in title memory the card reads in place, in the
/// form of [`CONSTANTS_IN_HEAP`]: the view's first byte is at the offset in
/// the dword's low 28 bits, in units of 16 bytes, of the raw view at heap
/// slot [`heap_view_slot`], and [`BYTES_PLACE`] steps of 4 bytes into that
/// unit. The view has no end there: a read past its bytes reads what lies
/// after them in the title's memory. At no entry of
/// [`super::HostShader::slot_views`].
pub const BYTES_IN_HEAP: u32 = CONSTANTS_IN_HEAP;

/// The bits of a [`BYTES_IN_HEAP`] dword that say how many steps of 4 bytes
/// into its first 16-byte unit the view's bytes begin (the host sets them
/// at shader resource view entries only). Clear in a [`CONSTANTS_IN_HEAP`]
/// dword: constants begin on 16 bytes.
pub const BYTES_PLACE: u32 = 0x3000_0000;

/// The most bytes the view at [`heap_view_slot`] may show: a list's dword
/// names an offset in 28 bits of 16 bytes ([`CONSTANTS_IN_HEAP`]), and the
/// translation keeps the byte offset of every raw load below 2^31 - 64.
pub const CONSTANTS_REACH: u64 = 0x7fff_0000;

/// The largest byte offset a raw buffer access is given (`Shader::op`
/// bounds every raw offset by it): past every host view, below 2^31.
pub const RAW_MOST: u32 = 0x7fff_ffc0;

/// The view-heap slot of the raw view of the title memory the card reads
/// in place (the title's graphics heap), which a table's constants are
/// read through by offset ([`CONSTANTS_IN_HEAP`]): the first slot past the
/// null slot that ends the title's slots ([`VIEW_TITLE_LIMIT`]), the same
/// in every shader. The host makes the view
/// there once and never again.
pub fn heap_view_slot() -> u32 {
    VIEW_TITLE_LIMIT + 1
}

/// A row of a table's constants read at an offset fixed in the code, in
/// their first `CONSTANT_WINDOW` bytes, is read with `cbufferLoadLegacy`
/// through a constant buffer view, not with a raw load: the console reads
/// such a row once per wave with a scalar load, and a constant buffer has a
/// cache and a path of its own on the card where a raw load takes the
/// path of buffers. Reads at offsets the code computes, fixed rows further
/// on and entries that differ between lanes stay raw.
///
/// Over the memory that [`heap_view_slot`] shows raw the views are windows:
/// view `i`, at heap slot [`constant_window_slot`] + `i`, shows the 64 KiB
/// (the most a constant buffer view may) from byte `i * CONSTANT_WINDOW`
/// on. A row at byte `b` < `CONSTANT_WINDOW` of constants that begin in a
/// window's first `CONSTANT_WINDOW` bytes lies in the window whole; the
/// host names a place in the heap view for constants only where its window
/// shows all 64 KiB (larp-gpu `HostHeap::window_whole`), so the row is the
/// raw view's row there, byte for byte.
pub const CONSTANT_WINDOW: u32 = 1 << 15;
/// The windows there is room for (256 MiB of memory).
pub const CONSTANT_WINDOWS: u32 = 1 << 13;

/// The host's single slots, from [`heap_view_slot`] on (the host makes as
/// many): those a list names for constants that lie elsewhere than in the
/// heap view. The host takes them two at a time, and the second of each is
/// a constant buffer view: of the constants the first shows raw, else null.
pub const SINGLE_SLOTS: u32 = 1 << 17;

/// The view-heap slot of the first of [`CONSTANT_WINDOWS`], behind the heap
/// view's.
pub fn constant_window_slot() -> u32 {
    heap_view_slot() + 1
}

/// The view-heap slot of a null constant buffer view, behind the windows:
/// what the constants of an entry that names no place for them are read
/// through (zeros), and a window index past the windows.
pub fn null_constants_slot() -> u32 {
    constant_window_slot() + CONSTANT_WINDOWS
}

/// The channels of a null buffer view ([`NullBuffer`]): a raw view, or a
/// typed one whose channels are unsigned, signed or float.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NullChannels {
    Raw,
    Unsigned,
    Signed,
    Float,
}

/// A null buffer view the host keeps for one kind of buffer handle, at
/// [`null_buffer_slot`]: a buffer access through a view-heap slot that
/// holds no buffer view reads it instead. GPU-based validation checks the
/// view under a handle: a shader resource handle wants a shader resource
/// view and an unordered one an unordered view, a raw handle a raw view, a
/// typed one a typed view whose channels are of the handle's class. So
/// there is one null view for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NullBuffer {
    pub unordered: bool,
    pub channels: NullChannels,
}

/// Every [`NullBuffer`], in the order of their slots.
pub const NULL_BUFFERS: [NullBuffer; 8] = [
    NullBuffer::new(false, NullChannels::Raw),
    NullBuffer::new(false, NullChannels::Unsigned),
    NullBuffer::new(false, NullChannels::Signed),
    NullBuffer::new(false, NullChannels::Float),
    NullBuffer::new(true, NullChannels::Raw),
    NullBuffer::new(true, NullChannels::Unsigned),
    NullBuffer::new(true, NullChannels::Signed),
    NullBuffer::new(true, NullChannels::Float),
];

/// How many slots past [`heap_view_slot`] the first [`NullBuffer`] is: the
/// heap view's slot, the constant windows ([`CONSTANT_WINDOWS`]) and the
/// null constant buffer view ([`null_constants_slot`]) come first.
pub const NULL_BUFFERS_PAST_HEAP_VIEW: u32 = CONSTANT_WINDOWS + 2;

impl NullBuffer {
    const fn new(unordered: bool, channels: NullChannels) -> NullBuffer {
        NullBuffer {
            unordered,
            channels,
        }
    }

    /// The null view a buffer handle of `props` (as [`Shader::heap_handle`]
    /// takes them) reads: kind 11 is raw and kind 10 typed, with the DXIL
    /// component type (4 signed, 5 unsigned, 9 float) in the low byte of
    /// `props.1`; bit 12 of `props.0` is an unordered handle. `None` for a
    /// handle of no buffer, or of other channels.
    pub fn for_handle(props: (u32, u32)) -> Option<NullBuffer> {
        let channels = match (props.0 & 0xff, props.1 & 0xff) {
            (11, _) => NullChannels::Raw,
            (10, 5) => NullChannels::Unsigned,
            (10, 4) => NullChannels::Signed,
            (10, 9) => NullChannels::Float,
            _ => return None,
        };
        Some(NullBuffer {
            unordered: props.0 & 0x1000 != 0,
            channels,
        })
    }
}

/// The view-heap slot of the null buffer view `view`, past the null
/// constant buffer view ([`NULL_BUFFERS_PAST_HEAP_VIEW`]); the same in
/// every shader. The host makes the views there when it makes a view heap
/// and never hands those slots out.
pub fn null_buffer_slot(view: NullBuffer) -> u32 {
    let at = NULL_BUFFERS.iter().position(|&v| v == view).unwrap_or(0) as u32;
    heap_view_slot() + NULL_BUFFERS_PAST_HEAP_VIEW + at
}

/// Title memory by address (`resource::MEMORY`): console code reads and
/// writes through raw 40-bit addresses it takes from root constants,
/// descriptors and other memory (the ray-tracing structure builder and the
/// programs that walk its structures). The host keeps copies of the title
/// memory shaders use; a shader with such an access finds the copy by the
/// address:
///
/// - the root SRV `t<SLOT_MEMORY>` in [`ROOT_CBV_SPACE`] is a directory of
///   [`MEMORY_PAGES`] entries of two dwords, one per 64 KiB of title
///   address space: the number of the host copy holding that page (0: none
///   yet) and the page's byte offset in that copy;
/// - copy `n` is the raw buffer view at view-heap slot `base + n`, `base`
///   the user-data dword of kind [`USER_MEMORY_BASE`]; slot `base` itself
///   reads zeros and drops writes;
/// - the root UAV `u<SLOT_FAULTS>` takes the page numbers of accesses that
///   found no copy ([`MEMORY_FAULTS`] dwords, dword 0 a sink), which the
///   host reads afterwards to make those copies for the frames to come.
pub const SLOT_MEMORY: u8 = 254;
/// See [`SLOT_MEMORY`].
pub const SLOT_FAULTS: u8 = 253;
/// Entries of the [`SLOT_MEMORY`] directory: title addresses below 128 GiB.
pub const MEMORY_PAGES: u32 = 1 << 21;
/// Dwords of the [`SLOT_FAULTS`] buffer.
pub const MEMORY_FAULTS: u32 = 4096;
/// `RootType::Other` code of a user-data dword the host computes: the view
/// heap slot of the memory copies' views ([`SLOT_MEMORY`]).
pub const USER_MEMORY_BASE: u32 = 0x100;
/// `RootType::Other` code of a user-data dword the host computes: the low
/// 32 bits of the title address of the buffer view at dword `dword` of the
/// descriptor table of root parameter `slot`; [`USER_VIEW_ADDRESS`] + 1:
/// its bits from 32 up. (Console code reads the address out of a buffer
/// descriptor and uses it as a pointer.)
pub const USER_VIEW_ADDRESS: u32 = 0x101;
/// `RootType::Other` code of a user-data dword the host computes: the
/// bytes (0 to 15) by which the raw view the host binds for the root view
/// of root parameter `slot` begins before the title's address. A raw view
/// begins on 16 bytes of its host buffer; the console's root views begin
/// anywhere (the structure builder's counters sit at addresses ending in
/// 4 and c). The shader adds the dword to every byte offset through that
/// view. Asked for every root UAV.
pub const USER_VIEW_BIAS: u32 = 0x103;
/// `RootType::Other` code of a user-data dword the host sets: the number of
/// the first thread group in x. The console dispatches any number of groups
/// in one dimension; the host at most 65,535, so a larger dispatch runs in
/// parts, each with the groups before it here. Asked for by compute programs
/// that are told the x number alone (the one-dimensional ones).
pub const USER_GROUP_BASE: u32 = 0x104;
/// `RootType::Other` code of a user-data dword the host sets: the pixels of
/// a 2 x 2 quad the draw enables (the title's quad sample mask), bit
/// `(x & 1) | (y & 1) << 1` for the pixel at window position (x, y). Asked
/// for by the quad mask variant of a pixel program
/// (`super::translate_quad_masked`) and by the pixel stage a pipeline
/// without one gets in its variant (`super::quad_mask_ps`).
/// (`sites::USER_RTAS` takes 0x105 to 0x108.)
pub const USER_QUAD_MASK: u32 = 0x109;
/// `RootType::Other` code of a user-data dword the host sets to 0. On NVIDIA,
/// every other user-data read of a graphics stage adds it to its row
/// (`lower.rs` `user_at`, `user_zero_wanted`), so the
/// row is one the driver cannot know when it compiles the program: NVIDIA
/// drivers (seen on generations 20 to 50, drivers 566 to 621) return stale
/// values for some reads of root constants at a row the code names, in pixel
/// programs of mesh-shader pipelines (objects drawn black or flashing). The
/// same rows read at an unknown row are always right.
pub const USER_ZERO: u32 = 0x10a;

/// `RootType::Other` code of user-data dwords the host sets: where the constants of the
/// program's [`PromoCbv`]s begin in what is bound for them, in 16-byte rows, twelve bits each,
/// two a dword (`b<reg>` in dword `reg / 2`, the odd one from bit 12 up).
pub const USER_PROMO_DELTAS: u32 = 0x10b;
/// `RootType::Other` code of user-data dwords the host sets: the [`SLOT_SHIFTS`] of the views
/// at the table entries [`super::HostShader::view_shifts`] names, in steps of 4 bytes, two
/// bits each, sixteen a dword (0 where the list gives the view's bytes in the heap view).
pub const USER_VIEW_SHIFTS: u32 = 0x10c;

/// `ShaderFlags` bits (metadata) and their `SFI0` feature bits.
pub(crate) mod flags {
    pub const RAW_BUFFERS: u64 = 1 << 4;
    pub const DOUBLES: u64 = 1 << 2;
    /// ForceEarlyDepthStencil (no `SFI0` bit).
    pub const EARLY_DEPTH: u64 = 1 << 3;
    pub const STENCIL_REF: u64 = 1 << 11;
    pub const TYPED_UAV_LOADS: u64 = 1 << 13;
    /// More than eight UAVs declared.
    pub const UAVS_64: u64 = 1 << 15;
    pub const WAVE_OPS: u64 = 1 << 19;
    pub const BARYCENTRICS: u64 = 1 << 22;
    /// Native SM 6.2 16-bit types: `LowPrecisionPresent` (bit 5) + `UseNativeLowPrecision` (bit 23).
    pub const NATIVE_LOW_PRECISION: u64 = (1 << 5) | (1 << 23);
    pub const INT64: u64 = 1 << 20;
    pub const ATOMIC_TYPED64: u64 = 1 << 27;
    pub const ATOMIC_HEAP64: u64 = 1 << 32;
    /// Inline ray queries (`crate::emit::sites`).
    pub const RAYTRACING_TIER_1_1: u64 = 1 << 25;
    /// Rasterizer-ordered views (`Shader::ordered_views`).
    pub const ROVS: u64 = 1 << 18;
    pub const RESOURCE_HEAP: u64 = 1 << 30;
    pub const SAMPLER_HEAP: u64 = 1 << 31;
}

pub(crate) struct Types {
    pub void: Ty,
    pub i1: Ty,
    pub i32: Ty,
    pub f32: Ty,
    pub handle: Ty,
    pub props: Ty,
    pub bind: Ty,
    pub cbuf_ret: Ty,
    pub res_ret: Ty,
}

/// What a mesh shader declares beyond its thread-group size.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mesh {
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
}

/// What a geometry shader declares: triangles in, triangle strips out on
/// stream 0, one instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Geometry {
    pub max_vertices: u32,
}

/// The null slot every host view heap keeps at its end: the heaps hold 1,000,000 views,
/// NVIDIA's limit for shader-visible view heaps (larp-gpu `descriptor/host.rs`). Shaders read
/// that slot for any view index at or past it. A read past a heap's end is undefined: NVIDIA
/// hung on a view index past the heap (GPU-based validation: "descriptor heap index out of
/// bounds"; a compute program reads view slot 16,777,088, 0xffff80, on entering the world).
pub const VIEW_HEAP_LIMIT: u32 = 999_999;

/// The end of the title's slots in the host's view heap, itself a null
/// slot. The host's own regions lie past it, up to [`VIEW_HEAP_LIMIT`] (larp-gpu
/// `descriptor/host.rs`), so an index a program computes into the heap (root type `ResourceHeap`)
/// is clamped to it; indices read from a table's list are not.
pub const VIEW_TITLE_LIMIT: u32 = 606_782;

pub(crate) struct Shader {
    pub m: Module,
    pub t: Types,
    pub pixel: bool,
    pub inputs: Vec<SigElement>,
    pub outputs: Vec<SigElement>,
    /// A mesh shader (`threads` is its thread-group size).
    pub mesh: Option<Mesh>,
    /// A geometry shader (the rectangle stage, `rect.rs`); `pixel` is false.
    pub geometry: Option<Geometry>,
    /// Dwords of user data the shader reads (0: no user-data buffer).
    pub user_data: u32,
    /// Immediate samplers, bound as `s0..` in [`SAMPLER_SPACE`].
    pub samplers: u32,
    /// Bit n: immediate sampler n is a comparison sampler.
    pub cmp_samplers: u64,
    /// The handles made for immediate samplers, by sampler.
    sampler_handles: Vec<(u32, V)>,
    /// Root CBVs read, by root parameter index, with their handles.
    /// Root SRVs (raw buffers) read, likewise.
    pub root_srvs: Vec<(u8, V)>,
    layer_cbv: Option<V>,
    /// Lists of view tables read as constant buffers ([`FLAT_TABLE_SPACE`]): root parameter,
    /// the entries read, handle.
    pub flat_tables: Vec<(u8, u32, V)>,
    pub promo_cbvs: Vec<(PromoCbv, V)>,
    pub static_views: Vec<(StaticView, V)>,
    /// Root UAVs (raw buffers) read or written, likewise.
    pub root_uavs: Vec<(u8, V)>,
    pub flags: u64,
    /// Every UAV heap handle is rasterizer ordered (`by_hash::ORDERED_VIEWS`).
    pub ordered_views: bool,
    /// A compute shader with this thread-group size.
    pub threads: Option<[u32; 3]>,
    /// The wave size a compute shader requires (`WaveSize`).
    pub wave_size: Option<u32>,
    /// Thread-group shared memory, in dwords.
    pub lds_dwords: u32,
    lds: Option<V>,
    /// Whether the user-data buffer's handle was made (its annotation awaits its size).
    user_data_annotated: bool,
    main: V,
    pub entry: usize,
    /// Raw byte offsets already at most [`RAW_MOST`] (`lower.rs`
    /// `shifted_at` outside compute programs): [`Shader::op`] adds no bound
    /// of its own to them.
    pub capped: std::collections::HashSet<V>,
}

impl Shader {
    /// Whether a compute shader's thread group is declared as one row (see
    /// [`Shader::host_threads`]).
    pub fn flat_group(&self) -> bool {
        match (self.threads, self.wave_size, self.mesh) {
            (Some(t), Some(wave), None) => {
                wave != 0 && t[0] % wave != 0 && t.iter().product::<u32>() % wave == 0
            }
            _ => false,
        }
    }

    /// The thread group the DXIL declares: the console's, except that a
    /// compute shader requiring a wave size its group's width is not a
    /// multiple of (8x4 threads in waves of 32) declares the same threads
    /// in one row, and takes each thread's place in the console's group
    /// from its flat index.
    ///
    /// Such a shader takes a host wave to hold a wave-aligned run of the
    /// group's flat thread indices (`Lower::thread_id`). D3D12 drivers form
    /// waves that way. Vulkan promises full subgroups only to a compute
    /// shader whose group width is a multiple of the subgroup size, and
    /// vkd3d-proton asks for them only then (`state.c`: `cs_workgroup_size[0]
    /// % subgroup_size_alignment`); otherwise the lanes of a wave are the
    /// driver's choice, two threads can take the same place in the group,
    /// and the title's ray-tracing programs, which keep a stack per thread
    /// in shared memory, never finish (seen
    /// under Proton on an NVIDIA GPU: the submission stood on
    /// the card until the title's watchdog ended the run).
    pub fn host_threads(&self) -> Option<[u32; 3]> {
        let t = self.threads?;
        Some(if self.flat_group() { [t.iter().product(), 1, 1] } else { t })
    }

    pub fn new(pixel: bool) -> Self {
        let mut m = Module::default();
        let void = m.void();
        let i1 = m.int(1);
        let i8 = m.int(8);
        let i32 = m.int(32);
        let f32 = m.float();
        let i8p = m.ptr(i8);
        let handle = m.named_struct("dx.types.Handle", vec![i8p]);
        let props = m.named_struct("dx.types.ResourceProperties", vec![i32, i32]);
        let bind = m.named_struct("dx.types.ResBind", vec![i32, i32, i32, i8]);
        let cbuf_ret = m.named_struct("dx.types.CBufRet.i32", vec![i32, i32, i32, i32]);
        let res_ret = m.named_struct("dx.types.ResRet.f32", vec![f32, f32, f32, f32, i32]);
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        // Denormals flush to zero in every translated program, as on the console: a value the
        // console takes as zero does not live on to feed a division or a comparison here.
        let main = m.function("main", main_ty, Some(Attr::Ftz), true);
        let entry = m.new_block();
        Shader {
            m,
            t: Types {
                void,
                i1,
                i32,
                f32,
                handle,
                props,
                bind,
                cbuf_ret,
                res_ret,
            },
            pixel,
            inputs: Vec::new(),
            outputs: Vec::new(),
            mesh: None,
            geometry: None,
            user_data: 0,
            samplers: 0,
            cmp_samplers: 0,
            sampler_handles: Vec::new(),
            root_srvs: Vec::new(),
            layer_cbv: None,
            flat_tables: Vec::new(),
            promo_cbvs: Vec::new(),
            static_views: Vec::new(),
            root_uavs: Vec::new(),
            flags: 0,
            ordered_views: false,
            threads: None,
            wave_size: None,
            lds_dwords: 0,
            lds: None,
            user_data_annotated: false,
            main,
            entry,
            capped: Default::default(),
        }
    }

    /// A compute shader written for waves of 64 lanes, rewritten for host waves of 32 whose
    /// threads each carry console lanes `n` and `n + 32` ([`super::bitcode`]'s lane pairs): it
    /// then requires waves of 32 and declares half the console's threads, in one row (a
    /// width that is a multiple of the wave size, so the host fills its waves). A group of
    /// several console waves gets one dword of group memory, from which its host waves take
    /// their console wave's number behind a group barrier of `mode` in the entry block, and
    /// can have no other group memory. A group of one console wave may have it: that group is
    /// one host wave, which holds all of the wave's lanes.
    pub fn pair_lanes(&mut self, mode: u32) -> Result<(), &'static str> {
        let threads = self.threads.map(|t| t.iter().product::<u32>());
        let no_memory = self.lds_dwords == 0 && self.lds.is_none();
        let group = match (threads, self.wave_size, self.mesh) {
            (Some(g), Some(64), None) if g % 64 == 0 && (no_memory || g == 64) => g,
            _ => return Err("lane pairs: not a compute program of whole 64-lane waves, with group memory only in one wave"),
        };
        let counter = if group > 64 {
            self.lds_dwords = 1;
            Some((self.lds(), 0, mode))
        } else {
            None
        };
        self.m.pair_lanes(counter)?;
        self.threads = Some([group / 2, 1, 1]);
        self.wave_size = Some(32);
        self.flags |= flags::WAVE_OPS;
        Ok(())
    }

    /// The thread-group shared memory: `[lds_dwords x i32]` in address
    /// space 3.
    pub fn lds(&mut self) -> V {
        if let Some(g) = self.lds {
            return g;
        }
        let arr = self.m.array(self.lds_dwords, self.t.i32);
        let g = self.m.global("lds", arr, 3);
        self.lds = Some(g);
        g
    }

    /// Calls `dx.op.<name>` (class and overload) with `opcode` and `args`.
    pub fn op(
        &mut self,
        block: usize,
        name: &str,
        attr: Attr,
        ret: Ty,
        opcode: u32,
        args: &[V],
    ) -> V {
        // A buffer offset or element index stays below 2 GiB of bytes.
        // Offsets the title computes from data wrap to near 2^32 (a record
        // before the first, `(x - 1) * stride`); the console reads zeros
        // there and so does a host that bounds the access, but NVIDIA's
        // card under vkd3d-proton adds such an offset to the buffer's
        // address without bounding it: an MMU fault on memory that is no
        // buffer's, a submission that never ends, and the title's watchdog
        // (the base project's pull requests 526 and 542 found the same).
        // Clamped, the access is still past every host buffer, which is
        // bounded as before.
        let mut bounded_stack = [V::Const(0); 16];
        let bounded_heap: Vec<V>;
        let args = match opcode {
            // rawBufferLoad, rawBufferStore: bytes. bufferLoad, bufferStore:
            // elements of at most 16 bytes. atomicCompareExchange, atomicBinOp:
            // the first coordinate.
            139 | 140 | 68 | 69 | 79 | 78 => {
                let at = if opcode == 78 { 2 } else { 1 };
                let most = if matches!(opcode, 68 | 69) { 0x07ff_ffff } else { RAW_MOST };
                let i32t = self.t.i32;
                if args.len() > at
                    && self.m.type_of(args[at]) == i32t
                    && !(most == RAW_MOST && self.capped.contains(&args[at]))
                {
                    let last = self.m.i32(most);
                    let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[args[at], last]);
                    if args.len() <= bounded_stack.len() {
                        bounded_stack[..args.len()].copy_from_slice(args);
                        bounded_stack[at] = v;
                        &bounded_stack[..args.len()]
                    } else {
                        let mut all = args.to_vec();
                        all[at] = v;
                        bounded_heap = all;
                        &bounded_heap[..]
                    }
                } else {
                    args
                }
            }
            _ => args,
        };
        let f = if let Some(f) = self.m.existing_dx_op(name, ret, self.t.i32, args) {
            f
        } else {
            let mut params = Vec::with_capacity(1 + args.len());
            params.push(self.t.i32);
            params.extend(args.iter().map(|&a| self.m.type_of(a)));
            let fty = self.m.func_ty(ret, params);
            self.m.ptr(fty);
            self.m
                .function(&format!("dx.op.{name}"), fty, Some(attr), false)
        };
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(self.m.i32(opcode));
        all.extend_from_slice(args);
        self.m.call(block, f, all)
    }

    /// The handle of the user-data constant buffer, made in the entry block.
    pub fn user_data_handle(&mut self) -> V {
        let bind = [
            self.m.i32(0),
            self.m.i32(0),
            self.m.i32(USER_DATA_SPACE),
            self.m.i8(2), // CBV
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let block = self.entry;
        let (i, f) = (self.m.i32(0), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        // The size is known in `finish`, which fixes this placeholder.
        self.user_data_annotated = true;
        self.annotate(block, h, 13, u32::MAX)
    }

    /// The handle of the layer's constants, `b13 space50` (the HDR tone mapping's settings,
    /// larp-gpu `hdr`: a root CBV the host adds to the pipelines
    /// of a program translated with [`super::hdr_join`]), made in the entry block.
    pub fn layer_constants_handle(&mut self) -> V {
        if let Some(h) = self.layer_cbv {
            return h;
        }
        let r = self.m.i32(LAYER_CONSTANTS_REGISTER);
        let bind = [r, r, self.m.i32(LAYER_CONSTANTS_SPACE), self.m.i8(2)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        let h = self.annotate(block, h, 13, LAYER_CONSTANTS_BYTES);
        self.layer_cbv = Some(h);
        h
    }

    /// The handle of register `reg` of `class` (0 an SRV, 1 a UAV, 2 a constant buffer) in
    /// `space`, annotated with `props`, made in the entry block.
    fn bound_handle(&mut self, space: u32, class: u8, reg: u8, props: (u32, u32)) -> V {
        let r = self.m.i32(u32::from(reg));
        let bind = [r, r, self.m.i32(space), self.m.i8(class)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(block, "createHandleFromBinding", Attr::ReadNone, self.t.handle, 217, &[bind, r, f]);
        self.annotate(block, h, props.0, props.1)
    }

    /// The handle of the list of the view table of root parameter `slot`, read as a constant
    /// buffer up to `entries` words.
    pub fn flat_table_handle(&mut self, slot: u8, entries: u32) -> V {
        if let Some(t) = self.flat_tables.iter_mut().find(|t| t.0 == slot) {
            t.1 = t.1.max(entries);
            return t.2;
        }
        let h = self.bound_handle(FLAT_TABLE_SPACE, 2, slot, (13, 0x1_0000));
        self.flat_tables.push((slot, entries, h));
        h
    }

    /// The handle of a constant view bound by address.
    pub fn promo_cbv_handle(&mut self, cbv: PromoCbv) -> V {
        if let Some(&(_, h)) = self.promo_cbvs.iter().find(|c| c.0.reg == cbv.reg) {
            return h;
        }
        let h = self.bound_handle(PROMO_CBV_SPACE, 2, cbv.reg, (13, 0x1_0000));
        self.promo_cbvs.push((cbv, h));
        h
    }

    /// The handle, with `props`, of a view in the program's own descriptor table.
    pub fn static_view_handle(&mut self, view: StaticView, props: (u32, u32)) -> V {
        let h = self.bound_handle(STATIC_VIEW_SPACE, u8::from(view.uav), view.reg, props);
        self.static_views.push((view, h));
        h
    }

    /// The type the metadata names for a [`StaticView`], as the HLSL compiler names it.
    fn static_view_type(&mut self, view: StaticView) -> Ty {
        let rw = if view.uav { "RW" } else { "" };
        if view.shape == 11 {
            return self.m.named_struct(&format!("struct.{rw}ByteAddressBuffer"), vec![self.t.i32]);
        }
        let (scalar, name) = match view.comp_ty {
            4 => (self.t.i32, "int"),
            5 => (self.t.i32, "uint"),
            _ => (self.t.f32, "float"),
        };
        let (element, name) = match view.comp_count {
            1 => (scalar, name.to_string()),
            n => (self.m.vector(n.into(), scalar), format!("vector<{name}, {n}>")),
        };
        let kind = match view.shape {
            1 => "Texture1D",
            2 => "Texture2D",
            4 => "Texture3D",
            5 => "TextureCube",
            6 => "Texture1DArray",
            7 => "Texture2DArray",
            9 => "TextureCubeArray",
            _ => "Buffer",
        };
        self.m.named_struct(&format!("class.{rw}{kind}<{name}>"), vec![element])
    }

    /// The handle of the root SRV (a raw buffer) of root parameter `slot`.
    pub fn root_srv_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the host ray-tracing structure `t<slot>` in [`ROOT_CBV_SPACE`]
    /// (`crate::emit::sites::SLOT_RTAS`), made in the entry block.
    pub fn rtas_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_srvs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(0)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        // (shape 16: a ray-tracing structure)
        let h = self.annotate(block, h, 16, 0);
        self.flags |= flags::RAW_BUFFERS | flags::RAYTRACING_TIER_1_1;
        self.root_srvs.push((slot, h));
        h
    }

    /// The handle of the root UAV (a raw buffer) of root parameter `slot`:
    /// `u<slot>` in [`ROOT_CBV_SPACE`].
    pub fn root_uav_handle(&mut self, slot: u8) -> V {
        if let Some(&(_, h)) = self.root_uavs.iter().find(|r| r.0 == slot) {
            return h;
        }
        let r = self.m.i32(u32::from(slot));
        let bind = [r, r, self.m.i32(ROOT_CBV_SPACE), self.m.i8(1)];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let f = self.m.bool(false);
        let block = self.entry;
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, r, f],
        );
        let h = self.annotate(block, h, 11 | 0x1000, 0);
        self.flags |= flags::RAW_BUFFERS;
        self.root_uavs.push((slot, h));
        h
    }

    /// The handle of immediate sampler `n` (a comparison sampler when its
    /// bit in `cmp_samplers` is set, which it is from the sampler's first
    /// use on): made once, in the entry block, for every sample that reads
    /// through it.
    pub fn sampler_handle(&mut self, n: u32) -> V {
        if let Some(&(_, h)) = self.sampler_handles.iter().find(|&&(made, _)| made == n) {
            return h;
        }
        let block = self.entry;
        let bind = [
            self.m.i32(n),
            self.m.i32(n),
            self.m.i32(SAMPLER_SPACE),
            self.m.i8(3), // sampler
        ];
        let bind = self.m.aggregate(self.t.bind, &bind);
        let (i, f) = (self.m.i32(n), self.m.bool(false));
        let h = self.op(
            block,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t.handle,
            217,
            &[bind, i, f],
        );
        let cmp = if self.cmp_samplers >> n & 1 != 0 {
            0x8000
        } else {
            0
        };
        let h = self.annotate(block, h, 14 | cmp, 0);
        self.sampler_handles.push((n, h));
        h
    }

    pub fn annotate(&mut self, block: usize, h: V, props0: u32, props1: u32) -> V {
        let p = [self.m.i32(props0), self.m.i32(props1)];
        let p = self.m.aggregate(self.t.props, &p);
        self.op(
            block,
            "annotateHandle",
            Attr::ReadNone,
            self.t.handle,
            216,
            &[h, p],
        )
    }

    /// A descriptor heap handle, annotated with `props`; `nonuniform` when
    /// the index may differ between lanes (`NonUniformResourceIndex`).
    pub fn heap_handle(
        &mut self,
        block: usize,
        index: V,
        sampler: bool,
        nonuniform: bool,
        props: (u32, u32),
    ) -> V {
        // a view index past the host heap ([`VIEW_HEAP_LIMIT`]) reads its null slot instead
        // (as `dx.op.binary` UMin: a compare and select emitted here made the bitcode invalid)
        let index = if !sampler {
            let null = self.m.i32(VIEW_HEAP_LIMIT);
            let i32t = self.t.i32;
            let v = self.op(block, "binary.i32", Attr::ReadNone, i32t, 40, &[index, null]);
            v
        } else {
            index
        };
        self.flags |= if sampler {
            flags::SAMPLER_HEAP
        } else {
            flags::RESOURCE_HEAP
        };
        let (s, n) = (self.m.bool(sampler), self.m.bool(nonuniform));
        let h = self.op(
            block,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t.handle,
            218,
            &[index, s, n],
        );
        // a UAV (bit 12) of a program of ordered views: rasterizer ordered (bit 13)
        let props0 = if self.ordered_views && props.0 & 0x1000 != 0 {
            self.flags |= flags::ROVS;
            props.0 | 0x2000
        } else {
            props.0
        };
        self.annotate(block, h, props0, props.1)
    }

    /// Kills the pixel in `block` when its bit of `mask` (a [`USER_QUAD_MASK`]
    /// dword) is clear: bit `(x & 1) | (y & 1) << 1` of its window position,
    /// read from input element `position` (`SV_Position`, the pixel's
    /// centre). A killed pixel goes on as a helper of its quad: it writes no
    /// target, no depth or stencil and stores nothing.
    pub fn kill_by_quad_mask(&mut self, block: usize, position: usize, mask: V) {
        use super::bitcode::{Bin, Cast, pred};
        self.inputs[position].usage |= 0b11;
        let one = self.m.i32(1);
        let parity = |s: &mut Self, col: u8| {
            let args = [s.m.i32(position as u32), s.m.i32(0), s.m.i8(col), s.m.undef(s.t.i32)];
            let f = s.op(block, "loadInput.f32", Attr::ReadNone, s.t.f32, 4, &args);
            let i = s.m.cast(block, Cast::FpToUi, f, s.t.i32);
            s.m.bin(block, Bin::And, i, one)
        };
        let x = parity(self, 0);
        let y = parity(self, 1);
        let y = self.m.bin(block, Bin::Shl, y, one);
        let bit = self.m.bin(block, Bin::Or, x, y);
        let shifted = self.m.bin(block, Bin::LShr, mask, bit);
        let keep = self.m.bin(block, Bin::And, shifted, one);
        let zero = self.m.i32(0);
        let kill = self.m.cmp(block, pred::EQ, keep, zero);
        self.op(block, "discard", Attr::NoUnwind, self.t.void, 82, &[kill]);
    }

    /// A triangle mesh shader of 64, 96 or 128 lanes whose lanes never meet (no LDS,
    /// barriers, quad or wave exchanges but `waveReadLaneFirst`, no memory writes) runs as one
    /// wave of 32 that takes the lanes 32 at a time ([`super::bitcode::Module::fold_mesh_wave32`]),
    /// each pass the lanes one host wave of the group had: a group holds one wave, not two to
    /// four. Host waves are 32 lanes here.
    fn try_fold_mesh_wave32(&mut self, passes: u32) {
        let Some(mesh) = self.mesh else {
            return;
        };
        if mesh.topology != 2 || self.lds_dwords != 0 || self.lds.is_some() || self.wave_size.is_some_and(|w| w != 32) {
            return;
        }
        let Some([threads, 1, 1]) = self.threads else {
            return;
        };
        if threads <= 32 || threads % 32 != 0 || threads > 128 {
            return;
        }
        let dead = passes & super::bitcode::opt::DEAD != 0;
        if self.m.fold_mesh_wave32(threads / 32, self.t.i32, dead) {
            self.threads = Some([32, 1, 1]);
        }
    }

    /// A pixel program's inputs, once its reads are known: one interpolation mode per packed
    /// row (`out_rows`). The elements the program reads decide: where they agree, an
    /// unread element of the row takes their mode (a float one any mode, another only the
    /// constant mode); where they differ the row is left as it is. A row nothing reads
    /// that holds two modes becomes constant.
    pub fn one_mode_per_row(&mut self) {
        let rows: std::collections::BTreeSet<u32> =
            self.inputs.iter().filter(|e| super::out_rows::packs(e.kind)).filter_map(|e| e.row).collect();
        for r in rows {
            let of_row = |e: &SigElement| super::out_rows::packs(e.kind) && e.row == Some(r);
            let read: Vec<u8> = self.inputs.iter().filter(|e| of_row(e) && e.usage != 0).map(|e| e.interp).collect();
            let mode = match read.split_first() {
                Some((&m, rest)) if rest.iter().all(|&x| x == m) => m,
                Some(_) => continue,
                None => {
                    let mut all = self.inputs.iter().filter(|e| of_row(e)).map(|e| e.interp);
                    let first = all.next();
                    if all.all(|x| Some(x) == first) {
                        continue;
                    }
                    1
                }
            };
            for e in self.inputs.iter_mut().filter(|e| of_row(e) && e.usage == 0) {
                if (mode == 1 || e.comp == 9) && e.interp != mode {
                    e.interp = mode;
                }
            }
        }
    }

    /// The finished container.
    pub fn finish(self) -> Vec<u8> {
        self.finish_with(&mut [])
    }

    /// [`Self::finish`], and the ends of what the finished program reads through `promoted`, the
    /// constant views bound by address.
    pub fn finish_with(mut self, promoted: &mut [PromoCbv]) -> Vec<u8> {
        let ud_size = (self.user_data * 4).next_multiple_of(16);
        self.fix_user_data_size(ud_size);
        // The clean-up, before anything is declared about the code: a
        // feature whose last use it removed must not be declared (the
        // validator compares the flags with what the code uses).
        let passes = super::shader_opt() & super::bitcode::opt::MODULE;
        // Told now: the clean-up drops the functions a handle nothing reads was made with.
        let bindings_of: Vec<Option<V>> = promoted
            .iter()
            .map(|p| self.promo_cbvs.iter().find(|c| c.0.reg == p.reg).and_then(|c| self.m.handle_binding(c.1)))
            .collect();
        if passes != 0 {
            self.m.pixel = self.pixel;
            self.m.threads = self.threads;
            // Position, clip and cull distance, and the depths.
            let strict = |e: &SigElement| matches!(e.kind, 3 | 6 | 7 | 17 | 18 | 19);
            self.m.strict_outputs = (0u32..).zip(&self.outputs).filter(|(_, e)| strict(e)).map(|(i, _)| i).collect();
            self.m.optimise(passes);
            // A program whose every read of its group-shared memory folded away: no stores to it
            // and none declared.
            if self.threads.is_some() && self.lds.is_some() && self.m.strip_write_only_lds() {
                self.lds = None;
                self.lds_dwords = 0;
            }
            // After every pass that would make selects of the branches again.
            if self.threads.is_some() && self.mesh.is_none() {
                self.m.guard_joined_work();
            }
            if self.threads.is_some() && self.mesh.is_none() && self.m.guard_select_work() != 0 {
                self.flags |= flags::WAVE_OPS;
            }
            let used = self.m.usage();
            if used.wave_ops {
                self.flags |= flags::WAVE_OPS;
            }
            for (flag, used) in [
                (flags::WAVE_OPS, used.wave_ops),
                (flags::INT64, used.int64),
                (flags::NATIVE_LOW_PRECISION, used.native_low_precision),
                (flags::TYPED_UAV_LOADS, used.typed_uav_loads),
                (flags::RESOURCE_HEAP, used.heap_views),
                (flags::SAMPLER_HEAP, used.heap_samplers),
                (flags::ATOMIC_TYPED64 | flags::ATOMIC_HEAP64, used.atomic64),
            ] {
                if !used {
                    self.flags &= !flag;
                }
            }
        }
        // After the clean-up and before the metadata and PSV0, which name the group size the
        // fold may change.
        self.try_fold_mesh_wave32(passes);
        for (p, own) in promoted.iter_mut().zip(bindings_of) {
            if let Some(end) = own.and_then(|own| self.m.constant_bytes_read(own)) {
                p.max_bytes = p.max_bytes.min(end);
            }
        }
        // The last passes can leave a declaration without its last call.
        self.m.drop_unused_functions();
        self.m.native_low_precision = self.flags & flags::NATIVE_LOW_PRECISION != 0;
        let mut resources = None;
        let mut bindings = Vec::new();
        let i32c = |s: &mut Self, v: u32| {
            let c = s.m.i32(v);
            s.m.md_value(c)
        };
        if self.user_data > 0
            || self.samplers > 0
            || self.layer_cbv.is_some()
            || !self.flat_tables.is_empty()
            || !self.promo_cbvs.is_empty()
            || !self.static_views.is_empty()
            || !self.root_srvs.is_empty()
            || !self.root_uavs.is_empty()
        {
            let empty = self.m.md_str("");
            let mut cbvs = None;
            let mut cbv_list = Vec::new();
            if self.user_data > 0 {
                let arr = self.m.array(self.user_data.next_multiple_of(4), self.t.i32);
                let ty = self.m.named_struct("UserData", vec![arr]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, 0)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, USER_DATA_SPACE)),
                    Some(i32c(&mut self, 0)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, ud_size)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: USER_DATA_SPACE,
                    register: 0,
                    dxil_kind: 13,
                });
            }
            // (made as they always were: the output keeps them)
            let blob = self.m.array(16384, self.t.i32);
            let ty = self.m.named_struct("RootCbv", vec![blob]);
            let p = self.m.ptr(ty);
            let u = self.m.undef(p);
            let mut direct: Vec<(u32, u8)> = self.promo_cbvs.iter().map(|c| (PROMO_CBV_SPACE, c.0.reg)).collect();
            direct.extend(self.flat_tables.iter().map(|t| (FLAT_TABLE_SPACE, t.0)));
            direct.sort_unstable();
            for (space, reg) in direct {
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, space)),
                    Some(i32c(&mut self, reg.into())),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, 0x1_0000)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding { kind: 2, space, register: reg.into(), dxil_kind: 13 });
            }
            if self.layer_cbv.is_some() {
                let blob = self.m.array(LAYER_CONSTANTS_BYTES / 4, self.t.i32);
                let ty = self.m.named_struct("LayerConstants", vec![blob]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let ops = vec![
                    Some(i32c(&mut self, cbv_list.len() as u32)),
                    Some(self.m.md_value(u)),
                    Some(empty),
                    Some(i32c(&mut self, LAYER_CONSTANTS_SPACE)),
                    Some(i32c(&mut self, LAYER_CONSTANTS_REGISTER)),
                    Some(i32c(&mut self, 1)),
                    Some(i32c(&mut self, LAYER_CONSTANTS_BYTES)),
                    None,
                ];
                cbv_list.push(Some(self.m.md_node(ops)));
                bindings.push(Binding {
                    kind: 2,
                    space: LAYER_CONSTANTS_SPACE,
                    register: LAYER_CONSTANTS_REGISTER,
                    dxil_kind: 13,
                });
            }
            if !cbv_list.is_empty() {
                cbvs = Some(self.m.md_node(cbv_list));
            }
            // Each with its place's type and extra properties (tag 0: the component type).
            let mut own: Vec<StaticView> = self.static_views.iter().map(|v| v.0).collect();
            own.sort_unstable_by_key(|v| v.reg);
            let mut own_views = |s: &mut Self, uav: bool, first: usize| -> Vec<Option<Md>> {
                let views: Vec<StaticView> = own.iter().copied().filter(|v| v.uav == uav).collect();
                let mut list = Vec::new();
                for (n, v) in views.into_iter().enumerate() {
                    let raw = v.shape == 11;
                    let ty = s.static_view_type(v);
                    let p = s.m.ptr(ty);
                    let u = s.m.undef(p);
                    let extra = (!raw).then(|| {
                        let tag = [i32c(s, 0), i32c(s, v.comp_ty.into())];
                        s.m.md_node(tag.map(Some).to_vec())
                    });
                    let mut ops = vec![
                        Some(i32c(s, (first + n) as u32)),
                        Some(s.m.md_value(u)),
                        Some(empty),
                        Some(i32c(s, STATIC_VIEW_SPACE)),
                        Some(i32c(s, v.reg.into())),
                        Some(i32c(s, 1)),
                        Some(i32c(s, v.shape.into())),
                    ];
                    if uav {
                        // (globally coherent, counter, rasterizer ordered)
                        let no = s.m.bool(false);
                        ops.extend([Some(s.m.md_value(no)); 3]);
                    } else {
                        // (samples)
                        ops.push(Some(i32c(s, 0)));
                    }
                    ops.push(extra);
                    list.push(Some(s.m.md_node(ops)));
                    let kind = match (uav, raw) {
                        (false, false) => 3,
                        (false, true) => 4,
                        (true, false) => 6,
                        (true, true) => 7,
                    };
                    bindings.push(Binding {
                        kind,
                        space: STATIC_VIEW_SPACE,
                        register: v.reg.into(),
                        dxil_kind: v.shape.into(),
                    });
                }
                list
            };
            let (srvs_before, uavs_before) = (self.root_srvs.len(), self.root_uavs.len());
            let own_srvs = own_views(&mut self, false, srvs_before);
            let own_uavs = own_views(&mut self, true, uavs_before);
            let mut srvs = None;
            if !own_srvs.is_empty() && self.root_srvs.is_empty() {
                srvs = Some(self.m.md_node(own_srvs));
            } else if !self.root_srvs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.ByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_srvs.clone().into_iter().enumerate() {
                    // A host ray-tracing structure (`crate::emit::sites`): shape 16, its element
                    // type (tag 0) i32 (4), as the HLSL compiler declares one.
                    let rtas = super::sites::is_rtas_slot(slot);
                    let (u, shape, extra) = if rtas {
                        let ty = self.m.named_struct("struct.RaytracingAccelerationStructure", vec![self.t.i32]);
                        let p = self.m.ptr(ty);
                        let extra = vec![Some(i32c(&mut self, 0)), Some(i32c(&mut self, 4))];
                        (self.m.undef(p), 16, Some(self.m.md_node(extra)))
                    } else {
                        (u, 11, None)
                    };
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, shape)),
                        Some(i32c(&mut self, 0)),
                        extra,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 4,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: shape,
                    });
                }
                list.extend(own_srvs);
                srvs = Some(self.m.md_node(list));
            }
            let mut uavs = None;
            if !own_uavs.is_empty() && self.root_uavs.is_empty() {
                uavs = Some(self.m.md_node(own_uavs));
            } else if !self.root_uavs.is_empty() {
                let ty = self
                    .m
                    .named_struct("struct.RWByteAddressBuffer", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let no = self.m.bool(false);
                let no = self.m.md_value(no);
                let mut list = Vec::new();
                for (n, (slot, _)) in self.root_uavs.clone().into_iter().enumerate() {
                    // Id, variable, name, space, lower bound, range size,
                    // shape (11: raw buffer), globally coherent, counter,
                    // rasterizer ordered, no extra properties.
                    let ops = vec![
                        Some(i32c(&mut self, n as u32)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, ROOT_CBV_SPACE)),
                        Some(i32c(&mut self, u32::from(slot))),
                        Some(i32c(&mut self, 1)),
                        Some(i32c(&mut self, 11)),
                        Some(no),
                        Some(no),
                        Some(no),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 7,
                        space: ROOT_CBV_SPACE,
                        register: u32::from(slot),
                        dxil_kind: 11,
                    });
                }
                list.extend(own_uavs);
                uavs = Some(self.m.md_node(list));
            }
            let mut samplers = None;
            if self.samplers > 0 {
                let ty = self.m.named_struct("struct.SamplerState", vec![self.t.i32]);
                let p = self.m.ptr(ty);
                let u = self.m.undef(p);
                let mut list = Vec::new();
                for n in 0..self.samplers {
                    let kind = (self.cmp_samplers >> n & 1) as u32;
                    let ops = vec![
                        Some(i32c(&mut self, n)),
                        Some(self.m.md_value(u)),
                        Some(empty),
                        Some(i32c(&mut self, SAMPLER_SPACE)),
                        Some(i32c(&mut self, n)),
                        Some(i32c(&mut self, 1)),
                        // Sampler kind: 1 comparison.
                        Some(i32c(&mut self, kind)),
                        None,
                    ];
                    list.push(Some(self.m.md_node(ops)));
                    bindings.push(Binding {
                        kind: 1,
                        space: SAMPLER_SPACE,
                        register: n,
                        dxil_kind: 14,
                    });
                }
                samplers = Some(self.m.md_node(list));
            }
            resources = Some(self.m.md_node(vec![srvs, uavs, cbvs, samplers]));
            // PSV0 lists them as the module does: CBVs, samplers, SRVs, UAVs.
            // (the program's own views after the root ones, as in the lists above)
            bindings.sort_by_key(|b| {
                let class = match b.kind {
                    2 => 0,
                    1 => 1,
                    6 | 7 => 3,
                    _ => 2,
                };
                (class, b.space == STATIC_VIEW_SPACE)
            });
        }
        // Raw views and the number of UAVs, as declared.
        let raw = !self.root_uavs.is_empty()
            || self.root_srvs.iter().any(|r| !super::sites::is_rtas_slot(r.0))
            || self.static_views.iter().any(|v| v.0.shape == 11);
        self.flags = self.flags & !flags::RAW_BUFFERS | if raw { flags::RAW_BUFFERS } else { 0 };
        if self.root_uavs.len() + self.static_views.iter().filter(|v| v.0.uav).count() > 8 {
            self.flags |= flags::UAVS_64;
        }
        if let Some(r) = resources {
            self.m.named_md("dx.resources", vec![r]);
        }

        let graphics = self.threads.is_none() || self.mesh.is_some();
        if graphics {
            // shortcut: every output is declared to depend on every input; the
            // exact sets need a dependence pass. Drivers read this state.
            let scalars = |els: &[SigElement]| {
                els.iter()
                    .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                    .max()
                    .unwrap_or(0)
            };
            let (ni, no) = (scalars(&self.inputs), scalars(&self.outputs));
            let mut view = vec![ni, no];
            // Mesh shaders have no inputs: then the primitive outputs' count
            // (none).
            if self.mesh.is_some() {
                view.push(0);
            }
            for _ in 0..ni {
                for k in 0..no.div_ceil(32) {
                    let bits = (no - 32 * k).min(32);
                    view.push(if bits == 32 {
                        u32::MAX
                    } else {
                        (1 << bits) - 1
                    });
                }
            }
            // A geometry shader lists four streams: the other three have
            // no outputs.
            if self.geometry.is_some() {
                view.extend([0, 0, 0]);
            }
            let arr = self.m.array(view.len() as u32, self.t.i32);
            let elems: Vec<V> = view.iter().map(|&v| self.m.i32(v)).collect();
            let arr = self.m.aggregate(arr, &elems);
            let arr = self.m.md_value(arr);
            let view_node = self.m.md_node(vec![Some(arr)]);
            self.m.named_md("dx.viewIdState", vec![view_node]);
        }

        let sigs = if graphics {
            let ins = self.signature_md(self.inputs.clone());
            let outs = self.signature_md(self.outputs.clone());
            let prims = self.signature_md(Vec::new());
            Some(self.m.md_node(vec![ins, outs, prims]))
        } else {
            None
        };
        // A pixel shader with an SV_StencilRef output (as DXC collects it).
        if self.pixel && self.outputs.iter().any(|o| o.kind == 20) {
            self.flags |= flags::STENCIL_REF;
        }
        // Entry properties: shader flags (tag 0), geometry state (1),
        // thread-group size (4), wave size (11).
        let mut props = Vec::new();
        if self.flags != 0 {
            props.push(i32c(&mut self, 0));
            let i64t = self.m.int(64);
            let f = self.m.int_const(i64t, self.flags as i64);
            props.push(self.m.md_value(f));
        }
        if let Some(g) = self.geometry {
            // Input primitive (3: triangles), maximum vertices, stream
            // mask, output topology (5: triangle strips), instances.
            props.push(i32c(&mut self, 1));
            let state = [3, g.max_vertices, 1, 5, 1].map(|n| Some(i32c(&mut self, n)));
            props.push(self.m.md_node(state.to_vec()));
        }
        if let Some(threads) = self.host_threads() {
            let t = threads.map(|n| Some(i32c(&mut self, n)));
            let t = self.m.md_node(t.to_vec());
            match self.mesh {
                // Mesh state (tag 9): threads, maximum vertices and
                // primitives, topology, payload bytes.
                Some(mesh) => {
                    props.push(i32c(&mut self, 9));
                    let state = [
                        mesh.max_vertices,
                        mesh.max_primitives,
                        mesh.topology.into(),
                        0,
                    ]
                    .map(|n| Some(i32c(&mut self, n)));
                    let mut node = vec![Some(t)];
                    node.extend(state);
                    props.push(self.m.md_node(node));
                }
                None => {
                    props.push(i32c(&mut self, 4));
                    props.push(t);
                }
            }
        }
        if let Some(n) = self.wave_size {
            props.push(i32c(&mut self, 11));
            let n = Some(i32c(&mut self, n));
            props.push(self.m.md_node(vec![n]));
        }
        let props =
            (!props.is_empty()).then(|| self.m.md_node(props.into_iter().map(Some).collect()));
        let main = self.m.md_value(self.main);
        let name = self.m.md_str("main");
        let entry = self
            .m
            .md_node(vec![Some(main), Some(name), sigs, resources, props]);

        let ident = self.m.md_str("larp");
        let ident = self.m.md_node(vec![Some(ident)]);
        self.m.named_md("llvm.ident", vec![ident]);
        let one = i32c(&mut self, 1);
        let six = i32c(&mut self, 6);
        let version = self.m.md_node(vec![Some(one), Some(six)]);
        self.m.named_md("dx.version", vec![version]);
        self.m.named_md("dx.valver", vec![version]);
        // Program kinds: 0 pixel, 1 vertex, 2 geometry, 5 compute, 13 mesh.
        let (name, kind) = match (self.threads, self.pixel) {
            _ if self.mesh.is_some() => ("ms", 13u32),
            _ if self.geometry.is_some() => ("gs", 2),
            (Some(_), _) => ("cs", 5u32),
            (None, true) => ("ps", 0),
            (None, false) => ("vs", 1),
        };
        let name = self.m.md_str(name);
        let sm = self.m.md_node(vec![Some(name), Some(six), Some(six)]);
        self.m.named_md("dx.shaderModel", vec![sm]);
        self.m.named_md("dx.entryPoints", vec![entry]);

        // One exit block for a loop whose exits all lead to one join, as DXC writes them;
        // before the latches are made one.
        self.m.skip_empty_edges();
        // dxil-spirv's structurizer (vkd3d-proton v3.1-83 and later) takes
        // the module as the lowering made it, once every loop has one latch.
        self.m.single_latches();
        let bitcode = self.m.write();
        let mut dxil = Vec::with_capacity(24 + bitcode.len());
        dxil.extend((kind << 16 | 0x66).to_le_bytes());
        dxil.extend((((24 + bitcode.len()) / 4) as u32).to_le_bytes());
        dxil.extend(b"DXIL");
        dxil.extend(0x106u32.to_le_bytes());
        dxil.extend(16u32.to_le_bytes());
        dxil.extend((bitcode.len() as u32).to_le_bytes());
        dxil.extend(&bitcode);

        let mut features = 0u64;
        if self.flags & flags::DOUBLES != 0 {
            features |= 0x1;
        }
        if self.flags & flags::UAVS_64 != 0 {
            features |= 0x8;
        }
        if self.flags & flags::STENCIL_REF != 0 {
            features |= 0x200;
        }
        if self.flags & flags::TYPED_UAV_LOADS != 0 {
            features |= 0x800;
        }
        if self.flags & flags::ROVS != 0 {
            features |= 0x1000;
        }
        if self.flags & flags::WAVE_OPS != 0 {
            features |= 0x4000;
        }
        if self.flags & flags::INT64 != 0 {
            features |= 0x8000;
        }
        if self.flags & flags::BARYCENTRICS != 0 {
            features |= 0x2_0000;
        }
        if self.flags & flags::NATIVE_LOW_PRECISION != 0 {
            features |= 0x4_0000;
        }
        if self.flags & flags::RESOURCE_HEAP != 0 {
            features |= 0x200_0000;
        }
        if self.flags & flags::SAMPLER_HEAP != 0 {
            features |= 0x400_0000;
        }
        if self.flags & flags::ATOMIC_TYPED64 != 0 {
            features |= 0x40_0000;
        }
        if self.flags & flags::ATOMIC_HEAP64 != 0 {
            features |= 0x1000_0000;
        }
        if self.flags & flags::RAYTRACING_TIER_1_1 != 0 {
            features |= 0x10_0000;
        }
        let sfi0 = features.to_le_bytes();
        let isg1 = container::signature(&self.inputs, true);
        let osg1 = container::signature(&self.outputs, false);
        let flag = if self.pixel {
            self.outputs.iter().any(|o| (17..=19).contains(&o.kind))
        } else {
            self.outputs.iter().any(|o| o.kind == 3)
        };
        let psv0 = container::psv(&Psv {
            stage: kind as u8,
            flag: flag && self.threads.is_none(),
            inputs: &self.inputs,
            outputs: &self.outputs,
            mesh: self.mesh.map(|m| (m, self.lds_dwords * 4)),
            geometry: self.geometry.map(|g| g.max_vertices),
            bindings: &bindings,
            threads: self.host_threads().unwrap_or_default(),
            wave_size: self.wave_size,
        });
        let hash = [0u8; 20];
        let psg1 = container::signature(&[], false);
        let mut parts: Vec<(&[u8; 4], &[u8])> =
            vec![(b"SFI0", &sfi0), (b"ISG1", &isg1), (b"OSG1", &osg1)];
        if self.mesh.is_some() {
            parts.push((b"PSG1", &psg1));
        }
        parts.extend([(b"PSV0", &psv0[..]), (b"HASH", &hash), (b"DXIL", &dxil)]);
        container::build(&parts)
    }

    /// The user-data buffer's annotation carries its size, known only now (where the
    /// handle was made).
    fn fix_user_data_size(&mut self, size: u32) {
        if !self.user_data_annotated {
            return;
        }
        let old = [self.m.i32(13), self.m.i32(u32::MAX)];
        let old = self.m.aggregate(self.t.props, &old);
        let new = [self.m.i32(13), self.m.i32(size)];
        self.m.set_aggregate(old, &new);
    }

    fn signature_md(&mut self, elements: Vec<SigElement>) -> Option<Md> {
        if elements.is_empty() {
            return None;
        }
        let mut list = Vec::new();
        for (id, e) in elements.iter().enumerate() {
            let c32 = |s: &mut Self, v: u32| {
                let c = s.m.i32(v);
                Some(s.m.md_value(c))
            };
            let c8 = |s: &mut Self, v: u8| {
                let c = s.m.i8(v);
                Some(s.m.md_value(c))
            };
            let idx = c32(self, e.index);
            let indices = Some(self.m.md_node(vec![idx]));
            let usage = if e.usage != 0 {
                let (tag, mask) = (c32(self, 3), c32(self, u32::from(e.usage)));
                Some(self.m.md_node(vec![tag, mask]))
            } else {
                None
            };
            let ops = vec![
                c32(self, id as u32),
                Some(self.m.md_str(&e.name)),
                c8(self, e.comp),
                c8(self, e.kind),
                indices,
                c8(self, e.interp),
                c32(self, 1),
                c8(self, e.cols),
                c32(self, e.row.unwrap_or(u32::MAX)),
                c8(self, if e.row.is_some() { e.col } else { u8::MAX }),
                usage,
            ];
            list.push(Some(self.m.md_node(ops)));
        }
        Some(self.m.md_node(list))
    }
}

