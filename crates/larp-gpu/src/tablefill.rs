//! Descriptor tables as the title describes them: what a table bound by
//! address holds, told where the title makes it.
//!
//! The title's unit is the fill. A flush that needs a table allocates it in
//! the context's transient page, fills it whole in one call
//! (`descriptor_table_fill`, `cctx_descriptor_table_fill_impl`: the table's
//! address and its layout) and binds it in the same call, on the same
//! thread. Nothing writes the table after the fill, and a table bound again
//! with no fill is the same table: the title forgets its cached tables at
//! every list begin and kick.
//! The front end detours both fill functions; after the
//! title's own fill each leaves a note for its thread ([`filled`]), which
//! the bind call of that very address takes ([`noted`]).
//!
//! The persistent tables of the title's global blocks are bound by address
//! with no fill before the bind. Each is a table object made once at the
//! title's init with its address and its layout (the same layout type), and
//! the objects stand in one array of the title's, read here once the title
//! has made them ([`persistent`]). Their entries are written only through
//! the device's `CopyDescriptorsSimple` (`crate::descriptor::copy_simple`),
//! which tells each write here ([`written`]): a table's count of writes is
//! what a list built from it stands under.
//!
//! A bind call's address is so described in one of two ways or not at all
//! ([`Described`]); the lists made from a description are `crate::draw`'s
//! (`State::table_lists`), which drops a draw that reads a table nothing
//! described: there is no derivation from title memory to fall back on.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::OnceLock;

/// What describes a table bound by address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Described {
    /// Nothing: not the table of the thread's last fill, not a persistent
    /// table.
    #[default]
    None,
    /// The table of a fill, with the layout the fill was given (title data,
    /// `rage_desc_table_layout`).
    Transient(u64),
    /// Persistent table `i` of the title's array.
    Persistent(u32),
}

/// An entry's class in a layout: its run of words (shader resource views,
/// unordered access views, constant buffer views), in the order the title
/// lays them out. An entry of [`entries`] is its index in the table with
/// the class at [`CLASS_SHIFT`].
pub(crate) const SRV: u32 = 0;
pub(crate) const UAV: u32 = 1;
pub(crate) const CBV: u32 = 2;
pub(crate) const CLASS_SHIFT: u32 = 16;
/// The entry's index in the table.
pub(crate) const INDEX: u32 = 0xFFFF;

thread_local! {
    /// The thread's last fill no bind has taken: the table's address and
    /// its layout (0: none).
    static NOTE: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The title has filled the table at `table` (its CPU address, which is the
/// address its bind passes: the layer's heaps have one address for the CPU
/// and the GPU) whole, as `layout` lays it out. Called by the front end's
/// detour of each fill function after the function returned, on the thread
/// that filled; a fill with no bind after it (a table of no slots on a
/// compute flush) leaves a note the next fill replaces.
///
/// The transient fill reads the shader resource views' words by the count
/// at +11 and the unordered access views' by +13; the persistent tables'
/// writer adds +10 and +12 to those runs.
pub fn filled(table: u64, layout: u64) {
    NOTE.set((table, layout));
}

/// The layout of the calling thread's last fill, if it filled the table at
/// `table`, which the thread binds now: the note is taken. A table with a
/// note is a table just filled, whatever was bound at its address before.
pub(crate) fn noted(table: u64) -> Option<u64> {
    let (at, layout) = NOTE.get();
    (at == table && layout != 0).then(|| {
        NOTE.set((0, 0));
        layout
    })
}

/// What describes `table`, bound with no fill of the calling thread's
/// before it: the persistent table at that address, else nothing.
pub(crate) fn unfilled(table: u64) -> Described {
    persistent().and_then(|p| p.at(table)).map_or(Described::None, Described::Persistent)
}

/// The size in slots of the table `described` describes, with its entries
/// put into `out` (each its index in the table, its class at
/// [`CLASS_SHIFT`]), read from its layout now. None for no description or
/// no layout. An entry at or past the table's size is left out.
pub(crate) fn entries(described: Described, out: &mut Vec<u32>) -> Option<u32> {
    let (layout, persistent) = match described {
        Described::None => return None,
        Described::Transient(layout) => (layout, false),
        Described::Persistent(i) => (*persistent()?.layouts.get(i as usize)?, true),
    };
    if layout == 0 {
        return None;
    }
    let byte = |at: u64| -> u32 {
        // SAFETY: a layout the title's fill or table object names, title
        // data that lives as long as the program or the object using it.
        u32::from(unsafe { ((layout + at) as *const u8).read() })
    };
    // SAFETY: as above, its slot count.
    let count = u32::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
    // The runs as the title's code that fills such a table reads them.
    let runs = if persistent {
        [(SRV, byte(10) + byte(11)), (UAV, byte(12) + byte(13)), (CBV, byte(15))]
    } else {
        [(SRV, byte(11)), (UAV, byte(13)), (CBV, byte(15))]
    };
    let total: usize = runs.iter().map(|r| r.1 as usize).sum();
    let at = (layout + 24) as *const u32;
    if total >= 16 {
        // SAFETY: `at` points to `total` readable `u32` layout words of the title's.
        unsafe { entries_avx512(at, runs, count, total, out) };
    } else {
        let mut p = at;
        out.reserve(total);
        for (class, n) in runs {
            for _ in 0..n {
                // SAFETY: as above, the layout's words.
                let word = unsafe { p.read_unaligned() };
                // SAFETY: advancing across the `total` words of the layout.
                p = unsafe { p.add(1) };
                let k = word >> 16 & 0x3FF;
                if k >= count {
                    continue;
                }
                out.push(k | class << CLASS_SHIFT);
            }
        }
    }
    Some(count)
}

/// Unpacks `runs` (`total` layout words starting at `at`) into `out` using
/// AVX-512F register-to-register `vpcompressd` for runs of 8+ words and scalar
/// for short tails.
///
/// # Safety
/// `at` must be readable for `total` `u32` words.
#[target_feature(enable = "avx512f,popcnt")]
unsafe fn entries_avx512(
    mut at: *const u32,
    runs: [(u32, u32); 3],
    count: u32,
    total: usize,
    out: &mut Vec<u32>,
) {
    use std::arch::x86_64::{
        _mm512_and_si512, _mm512_cmplt_epu32_mask, _mm512_loadu_si512,
        _mm512_mask_cmplt_epu32_mask, _mm512_maskz_compress_epi32, _mm512_maskz_loadu_epi32,
        _mm512_or_si512, _mm512_set1_epi32, _mm512_srli_epi32, _mm512_storeu_si512,
    };
    const _: () = assert!(cfg!(target_feature = "avx512f") && cfg!(target_feature = "popcnt"));
    // Reserve +16 slack so full 64-byte stores after reg-to-reg compress never
    // write past `out`'s allocation (avoids Zen 4's slow memory-dest vpcompressd).
    out.reserve(total + 16);
    let vmask = _mm512_set1_epi32(0x3FF);
    let vcount = _mm512_set1_epi32(count as i32);
    let mut len = out.len();
    let base = out.as_mut_ptr();
    // SAFETY: `at` covers `total` words (caller contract), masked loads suppress
    // faults on inactive lanes, and `base` has room for `orig_len + total + 16` words.
    unsafe {
        for (class, n) in runs {
            if n == 0 {
                continue;
            }
            let vclass = _mm512_set1_epi32((class << CLASS_SHIFT) as i32);
            let mut left = n as usize;
            while left >= 16 {
                let w = _mm512_loadu_si512(at.cast());
                at = at.add(16);
                let k = _mm512_and_si512(_mm512_srli_epi32::<16>(w), vmask);
                let keep = _mm512_cmplt_epu32_mask(k, vcount);
                if keep == u16::MAX {
                    _mm512_storeu_si512(base.add(len).cast(), _mm512_or_si512(k, vclass));
                    len += 16;
                } else if keep != 0 {
                    let vals = _mm512_or_si512(k, vclass);
                    let comp = _mm512_maskz_compress_epi32(keep, vals);
                    _mm512_storeu_si512(base.add(len).cast(), comp);
                    len += keep.count_ones() as usize;
                }
                left -= 16;
            }
            if left >= 8 {
                let lane_mask = ((1u32 << left) - 1) as u16;
                let w = _mm512_maskz_loadu_epi32(lane_mask, at.cast());
                at = at.add(left);
                let k = _mm512_and_si512(_mm512_srli_epi32::<16>(w), vmask);
                let keep = _mm512_mask_cmplt_epu32_mask(lane_mask, k, vcount);
                if keep != 0 {
                    let vals = _mm512_or_si512(k, vclass);
                    let comp = if keep == lane_mask {
                        vals
                    } else {
                        _mm512_maskz_compress_epi32(keep, vals)
                    };
                    _mm512_storeu_si512(base.add(len).cast(), comp);
                    len += keep.count_ones() as usize;
                }
            } else {
                for _ in 0..left {
                    let word = at.read_unaligned();
                    at = at.add(1);
                    let k = word >> 16 & 0x3FF;
                    if k < count {
                        base.add(len).write(k | class << CLASS_SHIFT);
                        len += 1;
                    }
                }
            }
        }
        out.set_len(len);
    }
}

/// The front end's place of the title's array of persistent table objects
/// ([`persistent_tables`]): the array's address, its count, the address of
/// the byte that says they are made, and in an object the offsets of the
/// layout pointer and of the table's address.
static OBJECTS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];

/// Where the title keeps its persistent tables: `count` pointers from
/// `array` to table objects, each with its layout pointer at `layout_at`
/// (the low two bits the table's root index) and its table's address at
/// `table_at`; an object is null for a block that has no layout. The title
/// makes them all in one call at its init and then sets the byte at `made`:
/// the array is read once that byte is set. Called by the front end before
/// the title runs.
pub fn persistent_tables(array: usize, count: usize, made: usize, layout_at: usize, table_at: usize) {
    for (slot, value) in OBJECTS.iter().zip([array, count, made, layout_at, table_at]) {
        slot.store(value, Relaxed);
    }
}

/// One persistent table.
struct Table {
    start: u64,
    end: u64,
    index: u32,
}

/// The persistent tables, by address, and by its index in the title's
/// array each one's layout (0: no table there) and count of writes.
struct Persistent {
    tables: Vec<Table>,
    layouts: Box<[u64]>,
    writes: Box<[AtomicU64]>,
    /// The first table's start and the last one's end.
    low: u64,
    high: u64,
}

impl Persistent {
    /// The index of the table that begins at `table`.
    fn at(&self, table: u64) -> Option<u32> {
        let i = self.tables.partition_point(|t| t.start < table);
        self.tables.get(i).filter(|t| t.start == table).map(|t| t.index)
    }
}

static PERSISTENT: OnceLock<Persistent> = OnceLock::new();

/// The persistent tables, read from the title's array once the title has
/// made its objects; none before (or without the front end's place of it).
fn persistent() -> Option<&'static Persistent> {
    if let Some(p) = PERSISTENT.get() {
        return Some(p);
    }
    let [array, count, made, layout_at, table_at] = OBJECTS.each_ref().map(|a| a.load(Relaxed));
    // SAFETY: a byte of the title's image, which the front end placed.
    if array == 0 || count == 0 || made == 0 || unsafe { (made as *const u8).read_volatile() } == 0 {
        return None;
    }
    let mut tables = Vec::with_capacity(count);
    let mut layouts = vec![0u64; count].into_boxed_slice();
    for i in 0..count {
        // SAFETY: the title's array of `count` pointers, in its image.
        let object = unsafe { ((array + 8 * i) as *const usize).read_volatile() };
        if object == 0 {
            continue;
        }
        // SAFETY: a table object the title made, which lives until its
        // shutdown.
        let (layout, start) = unsafe {
            (((object + layout_at) as *const u64).read() & !3, ((object + table_at) as *const u64).read())
        };
        if layout == 0 || start == 0 {
            continue;
        }
        // SAFETY: the object's layout, title data.
        let slots = u64::from(unsafe { ((layout + 8) as *const u16).read_unaligned() });
        layouts[i] = layout;
        tables.push(Table { start, end: start + 32 * slots, index: i as u32 });
    }
    tables.sort_by_key(|t| t.start);
    let (low, high) = (tables.first().map_or(0, |t| t.start), tables.iter().map(|t| t.end).max().unwrap_or(0));
    let writes = (0..count).map(|_| AtomicU64::new(0)).collect();
    let p = PERSISTENT.get_or_init(|| Persistent { tables, layouts, writes, low, high });
    Some(p)
}

/// The count of writes into persistent table `i` so far.
pub(crate) fn writes(i: u32) -> u64 {
    PERSISTENT.get().and_then(|p| p.writes.get(i as usize)).map_or(0, |w| w.load(Relaxed))
}

/// The device wrote the view descriptors `[dst, dst + len)` (bytes): each
/// persistent table it meets has its count of writes moved. A write of no
/// bytes meets none.
pub(crate) fn written(dst: u64, len: u64) {
    if len == 0 {
        return;
    }
    let Some(p) = PERSISTENT.get() else {
        return;
    };
    let end = dst + len;
    if end <= p.low || dst >= p.high {
        return;
    }
    // Tables are disjoint: from the last that begins at or before `dst`.
    let from = p.tables.partition_point(|t| t.start <= dst).saturating_sub(1);
    for t in p.tables[from..].iter().take_while(|t| t.start < end) {
        if t.end > dst {
            p.writes[t.index as usize].fetch_add(1, Relaxed);
        }
    }
}



