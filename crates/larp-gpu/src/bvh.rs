//! The console's ray-tracing structure builder (`XboxBvhBuilder.dll`) at its API boundary:
//! the title's calls into it, hooked at the title's imports (`apps/larp` places them), and
//! the two title functions every block of structure memory comes from and goes back through
//! (`xmem_alloc_wc_256_or_break`, `xmem_free_bvh`), detoured beside them. The DLL's prebuild,
//! build, rehydrate and copy are not called while the host has ray tracing: the prebuild is
//! answered with the host device's sizes, so every size the title holds for a structure and
//! its scratch is the host's, and the other three with host structures alone (`crate::rt`).
//! The title's structure memory is then the layer's buffers on the card: each block the title
//! asks for is a host buffer and its card address ([`structure_block`]), and a free of one
//! releases it ([`structure_freed`]); the title's own allocator over its arena's block runs
//! unchanged, over a card address. Of the DLL only its constructor, its destructor and
//! `Set64BitMortonCodes` run. Without host ray tracing the prebuild is the DLL's own and the two
//! memory functions run as they were: the title then sizes, allocates and calls as on the
//! console, and the calls make nothing. The imports and the two detours are placed together
//! or not at all (`apps/larp` `bvh_builder`); without them nothing builds the title's
//! structures, and the builder's own programs never run (`crate::pipeline`, `of_builder`).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Set once the four are in place (see [`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// The DLL's `GetRaytracingAccelerationStructurePrebuildInfo`, as the title's import was bound.
static CONSOLE_PREBUILD: AtomicUsize = AtomicUsize::new(0);

/// Whether the calls are hooked: only then are host structures built.
pub(crate) fn hooked() -> bool {
    HOOKED.load(Ordering::Relaxed)
}

/// Reads a `T` of title memory at `at` (any title address); None if it is
/// not readable.
fn read<T: Copy + Default>(at: u64) -> Option<T> {
    if at == 0 {
        return None;
    }
    let mut v = T::default();
    // SAFETY: `v` is plain data of that many bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut((&raw mut v).cast::<u8>(), size_of::<T>()) };
    crate::host::read_title(at as *const u8, bytes).then_some(v)
}

/// The bytes of an index buffer in the console's packed format (DXGI
/// format 53 in a geometry description), at `ib`, as the builder's
/// triangle loaders read it (`ReloadTriangles.ll`, `LoadTriangles.ll`): a
/// 12-byte header whose first dword's low 17 bits count 16-byte block
/// records after it, then a dword per triangle (the second header dword
/// counts them), then 16-bit indices, which a block record places at up
/// to 2 × 0x1FFFF bytes and a triangle's dword up to 254 bytes further.
/// The end is taken from the block records (all of them read); 0 if the
/// header cannot be read. The bytes are read from the system copy of a
/// piece's address.
pub(crate) fn packed_indices(ib: u64) -> u64 {
    // A piece's address is not memory: its system copy is read
    // (`crate::pieces`).
    let ib = crate::pieces::readable(ib);
    let Some([d0, d1]) = read::<[u32; 2]>(ib) else {
        return 0;
    };
    thread_local! {
        /// The thread's room for block records, grown (zeroed) as needed:
        /// a read writes every byte it reports.
        static RECORDS: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let len = (u64::from(d0 & 0x1FFFF) * 16) as usize;
    RECORDS.with_borrow_mut(|room| {
        if room.len() < len {
            room.resize(len, 0);
        }
        let records = &mut room[..len];
        if records.is_empty() || crate::host::read_title((ib + 12) as *const u8, records) {
            packed_indices_len(d0, d1, records)
        } else {
            // The records could not be read: the furthest placement falls back
            // to the format's maximum.
            packed_indices_len(d0, d1, &[])
        }
    })
}

/// The header and block-record arithmetic of [`packed_indices`], pure: the
/// length of a packed index buffer with header dwords `d0`, `d1` and its
/// block records read (empty where there are none or they could not be
/// read, in which case the furthest placement is the format's maximum).
fn packed_indices_len(d0: u32, d1: u32, records: &[u8]) -> u64 {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_loadu_si512, _mm512_max_epu64, _mm512_reduce_max_epu64, _mm512_rol_epi64,
        _mm512_set4_epi64, _mm512_setzero_si512,
    };
    const _: () = assert!(cfg!(target_feature = "avx512f"));

    let blocks = u64::from(d0 & 0x1FFFF);
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    // A record's placement is 17 bits: bit 14 of its first dword above the
    // low 16 of its second. Four records a step: those bits of each one's
    // first quadword, its halves swapped, are a number that is greater
    // exactly when the placement is (bit 46 over bits 0 to 15), so the
    // greatest of them is the furthest placement's.
    let (fours, rest) = records.as_chunks::<64>();
    // SAFETY: AVX-512F is enabled for the build (asserted above), and each
    // load is of one whole 64-byte chunk of `records`.
    let greatest = unsafe {
        let bits = _mm512_set4_epi64(0, 0xFFFF_0000_4000, 0, 0xFFFF_0000_4000);
        let mut greatest = _mm512_setzero_si512();
        for four in fours {
            let r = _mm512_and_si512(_mm512_loadu_si512(four.as_ptr().cast()), bits);
            greatest = _mm512_max_epu64(greatest, _mm512_rol_epi64::<32>(r));
        }
        _mm512_reduce_max_epu64(greatest)
    };
    let mut furthest = ((greatest >> 30) as u32 & 0x1_0000) | (greatest as u32 & 0xFFFF);
    for r in rest.chunks_exact(16) {
        let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
        let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
        furthest = furthest.max(((x << 2) & 0x1_0000) | (y & 0xFFFF));
    }
    let mut furthest = u64::from(furthest);
    // (No records read: the format's furthest, unless there is nothing to
    // place, larpcity@de4ae5b48.)
    if records.is_empty() && (blocks > 0 || d1 > 0) {
        furthest = 0x1FFFF;
    }
    indices + 2 * furthest + 256 + 4
}

/// The address a view of a ray-tracing structure names, for a shader that takes it as
/// numbers (`draw.rs` `host_word`) or for the host structure mapped there (`crate::rt`): a
/// shader resource view of dimension
/// `D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE` (11), no resource, its `Location`
/// in the description's dwords 4 and 5. Only with the builder's calls hooked: without them no
/// structure is built, and a program is given 0.
pub(crate) fn structure_view(view: &crate::descriptor::View) -> Option<u64> {
    if !hooked() {
        return None;
    }
    let crate::descriptor::View::Shader(_, Some(d)) = view else {
        return None;
    };
    if d[1] != 11 {
        return None;
    }
    let at = u64::from(d[4]) | u64::from(d[5]) << 32;
    (at != 0).then_some(at)
}

/// In place of `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo(inputs,
/// stream, info)`: `info` (result, scratch and update scratch sizes, 24 bytes) is the host's
/// answer for the D3D12 inputs at `inputs` (`crate::rt`), or without host ray tracing the
/// DLL's own.
pub extern "system" fn prebuild(this: usize, inputs: *const u8, stream: *const u8, info: *mut u8) {
    match crate::rt::prebuild(inputs as u64) {
        Some(sizes) if !info.is_null() => {
            // SAFETY: the title's out-parameter, 24 bytes it gave for the answer.
            unsafe { info.cast::<[u64; 3]>().write_unaligned(sizes) };
        }
        Some(_) => {}
        None => {
            // Nothing bound yet (a call between the detour's placing and
            // `now_hooked`): sizes of nothing, not a call of address 0
            // (larpcity@de4ae5b48, #4927).
            let at = CONSOLE_PREBUILD.load(Ordering::Acquire);
            if at == 0 {
                if !info.is_null() {
                    // SAFETY: the title's out-parameter, 24 bytes it gave for the answer.
                    unsafe { info.cast::<[u64; 3]>().write_unaligned([0; 3]) };
                }
                return;
            }
            // SAFETY: the DLL's function as the title's import was bound,
            // called as the title calls it.
            let console: extern "system" fn(usize, *const u8, *const u8, *mut u8) = unsafe { std::mem::transmute(at) };
            console(this, inputs, stream, info);
        }
    }
}

/// In place of `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(
/// list, count, descs)`: the host structures alone.
pub extern "system" fn build(_this: usize, list: usize, count: u32, descs: *const u8) {
    crate::rt::built(list, count, descs);
}

/// In place of `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X(
/// list, count, descs, cpu addresses of the sources)`: the host structures alone. The DLL's
/// call is an HRESULT (E_INVALIDARG for a source that is not dehydrated); the host
/// build does not read the source, and answers S_OK.
pub extern "system" fn rehydrate(_this: usize, list: usize, count: u32, descs: *const u8, _cpu: *const u64) -> i32 {
    crate::rt::rehydrated(list, count, descs);
    0
}

/// In place of `XboxBvhBuilder::CopyRaytracingAccelerationStructure(list, destination,
/// source, mode)` (the title compacts with it): the host structures alone (a compaction
/// compacts the host's).
pub extern "system" fn copy(_this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    crate::rt::copied(list, dest, source, mode);
}

/// In place of `xmem_alloc_wc_256_or_break(size)`: a block of structure memory of `size`
/// bytes, a host buffer's card address (`crate::rt::block`); the title's own function (`title`)
/// makes it without host ray tracing, or where no buffer could be made.
pub fn structure_block(size: u64, title: impl FnOnce(u64) -> u64) -> u64 {
    crate::rt::block(size, title)
}

/// In place of `xmem_free_bvh(memory)`: the title gives back the structure memory at `at`
/// (`crate::rt::freed`). True: the title's own function is to run as well (a range its arena
/// handed out goes back to the arena; memory the layer did not make goes where the title sends
/// it).
pub fn structure_freed(at: u64) -> bool {
    crate::rt::freed(at)
}

/// The hooks are in place (`apps/larp` detoured the two memory functions, then wrote the
/// title's imports); `console_prebuild` is what the prebuild's import was bound to, called when
/// the host has no ray tracing. Before this, the detoured memory functions run as they were.
pub fn now_hooked(console_prebuild: usize) {
    CONSOLE_PREBUILD.store(console_prebuild, Ordering::Release);
    HOOKED.store(true, Ordering::Release);
}

/// The title's global that holds its ray-tracing structure arena (`g_mem_bvh_arena_q`, an
/// allocator object or null), in the image (0: not known for this build).
static ARENA: AtomicUsize = AtomicUsize::new(0);

/// The address of the title's `g_mem_bvh_arena_q`.
pub fn arena_at(global: usize) {
    ARENA.store(global, Ordering::Release);
}

/// Whether `at` lies in the title's structure arena's block (its vtable's +0xC0, (this,
/// address), what `xmem_free_bvh` asks), and if so the size of the range the arena handed out
/// at `at` (on its 256 bytes), 0 for an address it did not hand out, by the allocator's own
/// size entry (its vtable's +0x48, (this, address)), asked second. `(false, 0)` without an
/// arena (not known for this build, none made yet, or after the device's end). Both entries
/// take a lock of the title's: call it with no lock of the layer held.
pub(crate) fn arena_range(at: u64) -> (bool, u64) {
    let global = ARENA.load(Ordering::Acquire) as u64;
    let Some(arena) = read::<u64>(global).filter(|&a| a != 0) else { return (false, 0) };
    let Some(vtable) = read::<u64>(arena) else { return (false, 0) };
    let Some(owns) = read::<u64>(vtable + 0xC0).filter(|&f| f != 0) else { return (false, 0) };
    // SAFETY: the title's allocator's owns entry, called as `xmem_free_bvh` calls it.
    let owns: extern "system" fn(u64, u64) -> u8 = unsafe { std::mem::transmute(owns as usize) };
    if owns(arena, at) == 0 {
        return (false, 0);
    }
    let Some(size) = read::<u64>(vtable + 0x48).filter(|&f| f != 0) else { return (true, 0) };
    // SAFETY: the title's allocator's size entry, called as the title calls it.
    let size: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(size as usize) };
    (true, size(arena, at))
}

