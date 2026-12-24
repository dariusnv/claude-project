//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input.
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not). A group barrier of
//!   the same mode as the one before it in its block, with only such
//!   instructions between, goes.
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. So do integer
//!   identities with more terms: constants added in a row, a value less
//!   itself, a shift of a shift by constants, an unsigned division by a
//!   power of two, `dx.op` integer arithmetic on constants, a `UMax` with
//!   zero or of a value and itself, a constant
//!   word an f16 conversion reads as its low half alone; and, from a
//!   bound on a value ([`Module::known_u32_max`]), a `UMin` it cannot pass,
//!   a mask of bits it cannot have, a shift there and back that loses no
//!   bit, an unsigned compare with a constant it cannot reach, the bits of
//!   `(1 << s) - 1`. In a module of 32-lane waves a lane's index is below
//!   32 and a ballot's other words are zero. Float
//!   arithmetic is left alone: `x + 0.0` and `x * 1.0` are not `x` for
//!   every `x`; but a legacy multiply's zero guard
//!   (`select(a == 0 || b == 0, +0.0, a * b)`) is the product where the
//!   factors' signs and bounds make it give the same bits with and
//!   without denormals flushed, and, once the rounds are done, the product
//!   plus +0.0 where the other factor is a normal constant above 1 in
//!   magnitude (an `fadd` nothing here folds away); a float is not equal to
//!   zero where it cannot be zero or a denormal (at least a positive normal
//!   constant).
//!   A join whose values are all float bits (a float register carried
//!   round a loop as an integer) joins the floats, and a bitcast of a
//!   select nothing else reads, of values already in the other type,
//!   selects those: the bits are the same. An integer constant with a
//!   signalling NaN's bits is not made a float constant. A block whose
//!   one way in is an unconditional branch continues the block it comes
//!   from. What only one side of a select reads, through instructions read
//!   once that cannot trap, takes that side of a select on the same
//!   condition among them. An `i64` equality of two values built from
//!   `i32` halves compares the halves. `waveReadLaneFirst` of a value the
//!   same in every lane where it is read is the value, and a view taken from
//!   the heap at such an index is not marked non-uniform. The console
//!   compiler's reciprocal-built unsigned divide is `udiv`/`urem` again
//!   ([`udiv`]).
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which). So does a read of a raw buffer through a view that
//!   cannot write, of the same read in a block above it, where no way
//!   between them passes such an instruction (a loop's header and a block
//!   where ways meet that do begin a new stretch). Last, a read moves down
//!   into the block below its own where its readers are, never into a
//!   loop, while no write lies on a way between (`Module::sink`). Then a
//!   constant buffer's read whose fields a loop it is not in reads is
//!   done again in the other blocks that read them, with the arithmetic
//!   made of them alone, so the fields stop holding registers across the
//!   loop (`Module::reload_at_readers`).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`HOIST`]: a read of the host's own tables that a loop repeats, in a
//!   block every way out of the loop passes, moves before the loop with
//!   the handle and the arithmetic it is made from, where those depend on
//!   nothing the loop makes (`Module::hoist`). The loop then reads the
//!   table once, not once per turn; the driver's compiler cannot do this
//!   itself, since it cannot tell that nothing writes the table.
//!   A read of the title's buffers and textures moves too, where nothing in
//!   the program, or nothing in the loop, can change what it reads.
//! - [`HEAP_SIGN`] and [`TABLE_BASE`]: see `opt/table.rs`.
//! - [`FLAT`]: see `opt/flow.rs`.
//!
//! Which passes run is `emit::shader_opt()`, part of the translation and so
//! of the shader cache's key.

use std::hash::{Hash, Hasher};

mod bitcode_passes;
mod bounded_loops;
mod clamped_loads;
mod carried;
mod contract;
mod cube;
mod counters;
mod guarded;
mod guarded_joins;
mod flm_bounds;
mod flow;
mod guarded_facts;
mod half_trips;
mod inf_tests;
mod ladder;
mod lanes;
mod low_bits;
mod lds_bounds;
mod mesh_counts;
mod finite;
mod float_ranges;
mod hold_less;
mod float_folds;
mod once;
mod picks;
mod proven_guards;
mod quads;
mod ranges;
mod rejoin;
mod reciprocal;
mod retype;
mod road;
mod table;
mod turns;
mod truths;
mod own_table;
mod quad_slope;
mod twins;
#[cfg(test)]
mod tests;
mod udiv;
mod votes;
mod waterfall;

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, heap_view_slot,
};

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, or of a
/// texture where it stores to none, over the blocks above it.
pub const FIXED: u32 = 64;
/// Not a pass over the module: the lowering of a first-lane read in a
/// wave64 program run as two host waves skips the exchange that asks which
/// half has a lane where every lane is in EXEC (`lower.rs`,
/// `v_readfirstlane_b32`).
pub const FIRST: u32 = 32;
/// A read that gives the same value in every turn of a loop, done once before the loop.
pub const HOIST: u32 = 128;
/// A heap word's top bit tested by a signed compare (`opt/table.rs`).
pub const HEAP_SIGN: u32 = 256;
/// Table addresses of one base in a block share its shift (`opt/table.rs`).
pub const TABLE_BASE: u32 = 512;
/// The passes over the module.
/// A branch around a few instructions that may run either way becomes selects (`flow`).
pub const FLAT: u32 = 1024;
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | HOIST | HEAP_SIGN | TABLE_BASE | FLAT;
/// Every pass.
pub const ALL: u32 = MODULE | FIRST;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A native 16-bit value (`half` or `i16`), as a result or an operand.
    pub native_low_precision: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// What is known of an `f32` value for [`Module::fold_legacy_mul_select`].
#[derive(Clone, Copy, Default)]
struct FloatNonNeg {
    /// `Some(e)`: the value is finite (never an infinity or a NaN) with
    /// `|v| <= 2^e`.
    bound: Option<f32>,
    /// The sign bit is 0 for every outcome that is not a NaN (never `-0.0`,
    /// never negative, never a negative denormal that flushes to `-0.0`).
    nonneg_zero: bool,
    /// The value is finite in `[+0.0, 1.0]` with the sign bit 0.
    unit_interval: bool,
}

/// One `i32` half of an `i64` value ([`Module::i64_halves`]).
#[derive(Clone, Copy)]
enum Half {
    Val(V),
    K(u32),
}

/// How many instructions deep [`Module::known_u32_max`] looks for a fold.
const BOUND_DEPTH: u32 = 12;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[inline]
fn inst_key_hash(insts: &[Inst], types: &[TypeDef], i: u32) -> Option<u64> {
    let inst = &insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            for a in args {
                a.hash(&mut h);
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(insts: &[Inst], types: &[TypeDef], a_idx: u32, b_idx: u32) -> bool {
    let ia = &insts[a_idx as usize];
    let ib = &insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => f1 == f2 && args1 == args2,
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, insts: &[Inst], types: &[TypeDef], i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(insts, types, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(insts, types, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// The views [`Module::coalesce_raw_loads`] reads several dwords of at once.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CoalesceHandle {
    /// The host's own tables (`t252`, `t253`, `t255`).
    HostTable,
    /// The memory directory (`t254`) or the raw view of the title's graphics heap
    /// ([`heap_view_slot`]): only within one 16-byte-aligned granule.
    AlignedGranule16,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
}

/// A loop [`Module::hoist`] takes only the host's own tables out of, by its instructions.
const MEGA_LOOP: usize = 1500;

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
    /// Immediate dominator per block (`usize::MAX` if unreachable).
    idom: Vec<usize>,
}

/// Which values are the same in every lane of a wave that runs them
/// ([`Module::wave_uniformity`]). A value the same where it is made stays so
/// where its block dominates, unless it is read after leaving a loop that
/// lanes can leave in different rounds.
struct WaveUniformity {
    uni: Vec<bool>,
    def_block: Vec<usize>,
    /// The blocks of each loop whose lanes can leave it in different rounds
    /// (or that has more than one way in).
    div_exit_loops: Vec<Vec<bool>>,
}

impl WaveUniformity {
    fn is_uniform_at(&self, v: V, use_block: usize) -> bool {
        match v {
            V::Const(_) | V::Global(_) | V::Func(_) => true,
            V::Inst(id) => {
                let idx = id as usize;
                if !self.uni[idx] {
                    return false;
                }
                let def_b = self.def_block[idx];
                if def_b == use_block || def_b == usize::MAX {
                    return true;
                }
                if use_block == usize::MAX {
                    return false;
                }
                !self.div_exit_loops.iter().any(|in_loop| in_loop[def_b] && !in_loop[use_block])
            }
        }
    }
}

pub(super) fn dominates(idom: &[usize], a: usize, mut b: usize) -> bool {
    if a == usize::MAX || b == usize::MAX {
        return false;
    }
    loop {
        if b == a {
            return true;
        }
        if b == 0 {
            return false;
        }
        let d = *idom.get(b).unwrap_or(&usize::MAX);
        if d == b || d == usize::MAX {
            return false;
        }
        b = d;
    }
}

/// One form for the comparisons that are the same: the operands of a
/// symmetric predicate in order, a greater-than turned into a less-than of
/// the operands the other way round (ordered and unordered float
/// predicates stay so, as a NaN does).
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    match p {
        pred::EQ | pred::NE | pred::OEQ | pred::ONE | pred::UEQ | pred::UNE | pred::ORD | pred::UNO => {
            if b < a { (p, b, a) } else { (p, a, b) }
        }
        pred::IUGT => (pred::IULT, b, a),
        pred::IUGE => (pred::IULE, b, a),
        pred::SGT => (pred::SLT, b, a),
        pred::SGE => (pred::SLE, b, a),
        pred::OGT => (pred::OLT, b, a),
        pred::OGE => (pred::OLE, b, a),
        pred::UGT => (pred::ULT, b, a),
        pred::UGE => (pred::ULE, b, a),
        _ => (p, a, b),
    }
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// Whether `f32` bits are a signalling NaN.
fn signalling_f32(b: u32) -> bool {
    b & 0x7fc0_0000 == 0x7f80_0000 && b & 0x003f_ffff != 0
}

/// Whether `f16` bits are a signalling NaN.
fn signalling_f16(b: u16) -> bool {
    b & 0x7e00 == 0x7c00 && b & 0x01ff != 0
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            *a = f(*a);
            *b = f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => *v = f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            *a = f(*a);
            *b = f(*b);
            *c = f(*c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(|a| *a = f(*a)),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| x.0 = f(x.0)),
        Op::Gep(_, p, idx) => {
            *p = f(*p);
            idx.iter_mut().for_each(|i| *i = f(*i));
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`ALL`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        // Cube samples at a direction the program had whole ([`cube`]): before the facts of
        // branches take faces out that a sample's direction cannot be on, which hides its shape.
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && self.samples_cube_faces() {
            self.merge(passes & !FACTS);
            self.merge(passes & !FACTS);
            self.cube_directions();
        }
        self.rounds(passes);
        // Floats made halves and floats again ([`half_trips`]).
        if passes & FOLD != 0 && self.drop_half_trips() {
            self.rounds(passes);
        }
        // Counts that need no group memory ([`mesh_counts`]).
        if passes & FOLD != 0 && self.counts_in_every_thread() {
            self.rounds(passes);
        }
        // A flattened branch leaves its block to continue into the join, and its selects to
        // the folds.
        if passes & FLAT != 0 && self.flow() {
            self.rounds(passes);
        }
        // Selects whose other arm no use can see, and joins of float bits kept as floats
        // ([`bitcode_passes`]): what they leave goes round once more.
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
            self.drop_dead_insts();
            let mut post = self.remove_guarded_selects();
            post |= self.retype_float_joins();
            post |= self.retype_half_joins();
            if post {
                self.rounds(passes);
            }
            // Loops whose own exit comes before the iteration limit lose its counter
            // ([`bounded_loops`]); the rounds and `drop_dead` take what is left of it.
            if self.strip_bounded_loop_guards() {
                self.rounds(passes);
            }
            // Compares and clamps the values' ranges decide ([`ranges`]).
            if self.fold_ranges() {
                self.rounds(passes);
            }
            // Bounds checks of group memory the index's range makes needless ([`lds_bounds`]).
            if self.drop_lds_bounds() {
                self.rounds(passes);
            }
            // The limit's counter is the loop's own where it has one ([`counters`]).
            if self.join_twin_counters() {
                self.rounds(passes);
            }
            if self.join_limits() {
                self.rounds(passes);
            }
            // Compares of a number that selects picked ([`picks`]).
            if self.read_picks() {
                self.rounds(passes);
            }
            // Ladders of tests that pick a constant ([`ladder`]), and branches a branch before them
            // decides ([`rejoin`]).
            self.drop_dead_insts();
            if self.ladders() {
                self.rounds(passes);
                self.drop_dead_insts();
            }
            if self.rejoin() {
                self.rounds(passes);
            }
        }
        // Waterfall loops, one pass each ([`waterfall`]); the rounds take what is left of them.
        if passes & FOLD != 0 && self.collapse_waterfalls() {
            self.rounds(passes);
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 && passes & FOLD != 0 {
            if self.fold_simple_diamonds() {
                self.merge_linear_blocks();
            }
        }
        // After the rounds: what moved before a loop may be the value of a read above it.
        if passes & HOIST != 0 && self.hoist() && passes & (REUSE | FIXED) != 0 {
            self.merge(passes);
        }
        // Reads of a fixed lane across blocks ([`lanes`]); what was made of a read removed is
        // then made again of the one kept, which the merge takes.
        if passes & REUSE != 0 && self.dedup_lane_reads() {
            self.merge(passes);
        }
        // The cube samples whose shape shows only now.
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && self.cube_directions() {
            self.drop_dead_insts();
            self.rounds(passes);
        }
        // Reciprocals tested for an infinity ([`inf_tests`]), before those have a bound.
        if passes & FOLD != 0 && self.drop_infinity_tests() {
            self.rounds(passes);
        }
        // Dwords beside each other, each loaded at a bounded offset of its own ([`clamped_loads`]).
        if passes & (LOADS | DEAD) == (LOADS | DEAD) && self.merge_clamped_loads() {
            self.rounds(passes);
        }
        // Integer work above the bits that are read ([`low_bits`]).
        if passes & FOLD != 0 && self.read_low_bits() {
            self.rounds(passes);
        }
        if passes & FOLD != 0 {
            self.reciprocals_of_powers();
        }
        // One vote for a mask ([`votes`]).
        if passes & REUSE != 0 && self.dedup_votes() {
            self.rounds(passes);
        }
        // Infinities bounded where they are made, and the zero guards that leaves needless ([`finite`]).
        if passes & FOLD != 0 && !self.blocks.is_empty() && self.finite_sources() {
            self.rounds(passes);
        }
        // Bare clamps written as the maximum of a value with itself ([`float_folds`]).
        if passes & FOLD != 0 && !self.blocks.is_empty() && self.drop_self_maxima() {
            self.rounds(passes);
        }
        // Zero guards of legacy multiplies the values prove needless ([`proven_guards`]).
        if passes & FOLD != 0 && !self.blocks.is_empty() && self.drop_proven_guards() {
            self.rounds(passes);
        }
        // Corrections of fractions and turns ([`turns`]).
        if passes & FOLD != 0 && !self.blocks.is_empty() && self.drop_turn_fixes() {
            self.rounds(passes);
        }
        // Medians with ordered limits ([`float_ranges`]).
        if passes & FOLD != 0 && !self.blocks.is_empty() && self.fold_float_ranges() {
            self.rounds(passes);
        }
        // Truth kept in numbers ([`truths`]), once the products' guards are told by their shape.
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && self.fold_truths() {
            self.rounds(passes);
        }
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 && passes & FOLD != 0 {
            self.add_zero_to_legacy_muls();
            self.contract_products();
        }
        if passes & DEAD != 0 {
            if passes & (HEAP_SIGN | TABLE_BASE) != 0 {
                self.table_words(passes);
            }
            // Derivatives that follow from the lane's number ([`quad_slope`]).
            if passes & FOLD != 0 && !self.blocks.is_empty() {
                self.quad_slopes();
            }
            if passes & FOLD != 0 && !self.whole_quad.is_empty() {
                self.fold_quad_derivatives();
                self.read_lanes_late();
            }
            self.dedup_discards();
            self.drop_dead();
            self.dedup_barriers();
        }
        // One type for each join and constant read, and joins of joins made one ([`retype`]).
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() {
            self.share_work();
            self.merge_joins();
            // Two regions that do the same work on different ways made one ([`twins`]).
            if self.join_twins() {
                self.rounds(passes);
                self.merge_joins();
            }
            self.retype_words();
            // Products now part of a sum, and values that lost their casts, have fewer readers.
            for _ in 0..4 {
                if !self.simplify_guarded_uses() {
                    break;
                }
                self.prune();
                // Not REUSE: it would make the adds of [`Self::add_zero_to_legacy_muls`] one.
                self.merge(passes & FOLD);
                self.drop_dead_insts();
            }
            self.merge_joins();
            self.drop_dead_insts();
        }
        // Road normal maps read with gradients from above their branches ([`road`]).
        if passes & (FOLD | DEAD) == (FOLD | DEAD) && !self.blocks.is_empty() && self.road_normal_gradients() {
            self.drop_dead_insts();
        }
        if passes & LOADS != 0 {
            self.hold_less();
            self.sink();
            if self.reload_at_readers() {
                self.drop_dead_insts();
            }
        }
    }

    /// The passes that go round until nothing changes.
    fn rounds(&mut self, passes: u32) {
        if passes & (FOLD | REUSE | FACTS | LOADS | FIXED) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            let effects = self.effects();
            for _ in 0..8 {
                let mut changed = false;
                if passes & FOLD != 0 {
                    changed |= self.factor_select_i1();
                    changed |= self.simplify_select_trees();
                    changed |= self.gather_nots();
                }
                changed |= self.merge(passes);
                if passes & LOADS != 0 {
                    changed |= self.coalesce_raw_loads(&effects);
                }
                if passes & FOLD != 0 {
                    changed |= self.revert_udiv();
                    changed |= self.retype_float_phis();
                    changed |= self.bitcast_selects();
                    changed |= self.split_i64_pairs();
                    changed |= self.narrow_addresses();
                    changed |= self.simplify_guarded_uses();
                    changed |= self.prune();
                    changed |= self.merge_linear_blocks();
                    changed |= self.narrow_guarded_selects();
                    changed |= self.fold_uniform_wave_reads();
                    changed |= self.fold_carried_conditions();
                }
                if !changed {
                    break;
                }
            }
        }
    }

    /// [`FOLD`], once the rounds are done (where [`Self::fold_legacy_mul_select`]
    /// has had every chance): a legacy multiply by a normal constant above 1
    /// in magnitude, guarded for the other factor alone, is the product plus
    /// +0.0 (`fadd`, no fast-math flags). A zero factor, or a denormal one
    /// that the compare and the multiply both flush, gives `±0 + +0 = +0`;
    /// any other gives a product that cannot be zero, unchanged by the add.
    ///
    /// By a normal constant `k` of at most 1 in magnitude (where the product can
    /// underflow, and the sum would make its `-0.0` a `+0.0`), it is the other
    /// factor's zero made `+0.0` first, times `k`: `(x + 0.0) * k`, or
    /// `(0.0 - x) * -k` for a negative `k`. A zero or flushed `x` gives `+0.0`
    /// times a positive constant, `+0.0`; any other `x` is unchanged by the add
    /// (or exactly negated), so the product is `x * k`'s own, an underflow's
    /// `-0.0` and NaNs included. One add, for a compare and a select, shared
    /// by a run of guards of `x` in a block that nothing else reads `x` between
    /// (the guards' own compares and multiplies by constants aside). An add
    /// shared past such a read lives beside `x` from the first guard to the
    /// last, one more register over that span: the hot ray-gathering program's
    /// peak went 247 to 255 live values with one add per `x` and block. It
    /// runs after the last merge, which would make the adds of a block one.
    fn add_zero_to_legacy_muls(&mut self) {
        let reached = self.reached();
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            let mut zeroed: FxHashMap<(V, bool), V> = FxHashMap::default();
            let mut body = Vec::with_capacity(self.blocks[b].body.len());
            for n in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[n];
                if let Op::Select(c, t, f) = self.insts[i as usize].op
                    && matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float)
                    && let Some((x, k, true)) = self.match_legacy_mul_select(c, t, f)
                    && let Some(kv) = self.float_k(k).filter(|k| k.is_normal())
                    && self.fold_legacy_mul_select(c, t, f).is_none()
                {
                    if kv.abs() > 1.0 {
                        self.insts[i as usize].op = Op::Bin(Bin::Add, f, t);
                    } else {
                        let ty = self.insts[i as usize].ty;
                        let negative = kv < 0.0;
                        let z = match zeroed.get(&(x, negative)) {
                            Some(&z) => z,
                            None => {
                                let id = self.insts.len() as u32;
                                let op = if negative { Op::Bin(Bin::Sub, t, x) } else { Op::Bin(Bin::Add, x, t) };
                                self.insts.push(Inst { ty, op });
                                body.push(id);
                                zeroed.insert((x, negative), V::Inst(id));
                                V::Inst(id)
                            }
                        };
                        let k = if negative { self.f32((-kv).to_bits()) } else { k };
                        self.insts[i as usize].op = Op::Bin(Bin::Mul, z, k);
                    }
                } else if !zeroed.is_empty() {
                    let guard_part = match self.insts[i as usize].op {
                        Op::Cmp(pred::OEQ, l, r) => self.is_pos_zero_f32_const(l) || self.is_pos_zero_f32_const(r),
                        Op::Bin(Bin::Mul, l, r) => self.float_k(l).is_some() || self.float_k(r).is_some(),
                        _ => false,
                    };
                    if !guard_part {
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            zeroed.remove(&(v, false));
                            zeroed.remove(&(v, true));
                        });
                    }
                }
                body.push(i);
            }
            self.blocks[b].body = body;
        }
    }

    /// `x`, an `i32`, and the quad lane, where `v` is the float bits of `quadReadLaneAt.i32(x,
    /// lane)` with a constant lane, a read in `reads`.
    fn quad_float_read(&self, v: V, reads: &std::collections::HashSet<V>) -> Option<(V, u64)> {
        let V::Inst(cast) = v else { return None };
        let Op::Cast(Cast::Bitcast, read) = self.insts[cast as usize].op else {
            return None;
        };
        if !reads.contains(&read) {
            return None;
        }
        let V::Inst(read) = read else { return None };
        let Op::Call(_, args) = &self.insts[read as usize].op else {
            return None;
        };
        let [code, x, lane] = args.as_slice() else {
            return None;
        };
        let (32, lane) = self.int_k(*lane)? else {
            return None;
        };
        (self.int_k(*code) == Some((32, 122))).then_some((*x, lane))
    }

    /// Instruction `i` as the difference of `x` between two lanes of the quad side by side
    /// (lane 1 less lane 0, or 3 less 2: across x; 2 less 0, or 3 less 1: across y): `x`, the
    /// fine derivative across that way (DXIL opcode 85 or 86), and the lower lane.
    fn quad_difference(&self, i: u32, reads: &std::collections::HashSet<V>) -> Option<(V, u32, u32)> {
        let inst = &self.insts[i as usize];
        let Op::Bin(Bin::Sub, a, b) = inst.op else {
            return None;
        };
        if self.types[inst.ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let (x, a) = self.quad_float_read(a, reads)?;
        let (y, b) = self.quad_float_read(b, reads)?;
        if x != y {
            return None;
        }
        let opcode = match (a, b) {
            (1, 0) | (3, 2) => 85,
            (2, 0) | (3, 1) => 86,
            _ => return None,
        };
        Some((x, opcode, b as u32))
    }

    /// In a pixel block the whole quad runs ([`Module::mark_whole_quad`]), the console's coarse
    /// derivative (two reads of fixed quad lanes and their difference) becomes the host's
    /// fine derivative read from the lower lane: the same subtraction of the same two values,
    /// one quad read fewer. (A coarse derivative of DXIL may take either row or column, so
    /// the fine one and the lane read name the pair.) Reads before a discard are not taken
    /// past it. (mandy 17a545b63.)
    fn fold_quad_derivatives(&mut self) {
        for block in 0..self.blocks.len() {
            if !self.whole_quad.contains(&block) {
                continue;
            }
            let mut reads = std::collections::HashSet::new();
            let mut floats = FxHashMap::default();
            for i in std::mem::take(&mut self.blocks[block].body) {
                if let Some((x, opcode, lane)) = self.quad_difference(i, &reads) {
                    let (float, i32t) = (self.float(), self.int(32));
                    let input = *floats.entry(x).or_insert_with(|| {
                        if let V::Inst(xi) = x
                            && let Op::Cast(Cast::Bitcast, f) = self.insts[xi as usize].op
                            && self.type_of(f) == float
                        {
                            f
                        } else {
                            self.cast(block, Cast::Bitcast, x, float)
                        }
                    });
                    let ty = self.func_ty(float, vec![i32t, float]);
                    self.ptr(ty);
                    let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
                    let code = self.i32(opcode);
                    let fine = self.call(block, f, vec![code, input]);
                    let ty = self.func_ty(float, vec![i32t, float, i32t]);
                    self.ptr(ty);
                    let V::Func(f) = self.function("dx.op.quadReadLaneAt.f32", ty, Some(Attr::NoUnwind), false) else {
                        unreachable!()
                    };
                    let (code, lane) = (self.i32(122), self.i32(lane));
                    self.insts[i as usize].op = Op::Call(f, vec![code, fine, lane]);
                } else if let Op::Call(f, _) = self.insts[i as usize].op {
                    match self.funcs[f as usize].name.as_str() {
                        "dx.op.quadReadLaneAt.i32" => {
                            reads.insert(V::Inst(i));
                        }
                        "dx.op.discard" => reads.clear(),
                        _ => {}
                    }
                }
                self.blocks[block].body.push(i);
            }
        }
    }

    /// Drops a `dx.op.discard` of a condition a discard before it in its block already took,
    /// and one of constant `false`: a lane once discarded stays discarded. The first keeps its
    /// place among the side effects. (VODKA's `dedup_discards`, #2512.)
    fn dedup_discards(&mut self) {
        let Some(discard) = self.funcs.iter().position(|f| f.name == "dx.op.discard") else {
            return;
        };
        let mut seen = Vec::new();
        for b in 0..self.blocks.len() {
            seen.clear();
            let mut body = std::mem::take(&mut self.blocks[b].body);
            body.retain(|&id| {
                let Op::Call(f, args) = &self.insts[id as usize].op else { return true };
                if *f as usize != discard {
                    return true;
                }
                let cond = args[1];
                if self.int_k(cond) == Some((1, 0)) || seen.contains(&cond) {
                    return false;
                }
                seen.push(cond);
                true
            });
            self.blocks[b].body = body;
        }
    }

    /// [`DEAD`]: a group barrier goes when an earlier one already did its work: every
    /// thread that runs the earlier one runs this one next and nothing between them reads or
    /// writes memory (arithmetic, constant reads and wave operations may lie between), so
    /// every thread has already met there and nothing between has anything to order. The
    /// earlier one is before it in its block, or in a block that dominates it, with every
    /// way from there leading to it, none back to the earlier one first and none round from
    /// it to itself without the earlier one. The kept barrier takes both modes. (After
    /// GimzzyLarp v5's D2 barrier pass, `emit/bitcode/d2.rs`, which finds these with its
    /// own uniformity analysis.)
    fn dedup_barriers(&mut self) {
        use std::collections::{BTreeMap, HashSet};
        let Some(barrier) = self.funcs.iter().position(|f| f.name == "dx.op.barrier") else {
            return;
        };
        let effects = self.effects();
        let tree = self.dominator_tree();
        let mode_of = |m: &Self, i: u32| match &m.insts[i as usize].op {
            Op::Call(f, args) if *f as usize == barrier => args.get(1).and_then(|&a| m.int_k(a)).map(|k| k.1),
            _ => None,
        };
        let mut gone: HashSet<u32> = HashSet::new();
        let mut modes: BTreeMap<u32, u64> = BTreeMap::new();
        let quiet = |m: &Self, gone: &HashSet<u32>, i: u32| {
            gone.contains(&i) || matches!(m.class(&effects, i), Effect::Pure | Effect::Lanes)
        };
        // Blocks reached from `from`'s successors without entering `stop`, or `None` if one
        // ends the program or `from` itself is among them.
        let between = |m: &Self, from: usize, stop: usize| {
            let mut seen = HashSet::new();
            let mut work: Vec<usize> = successors(m.blocks[from].term).to_vec();
            while let Some(b) = work.pop() {
                if b == stop || !seen.insert(b) {
                    continue;
                }
                let next = successors(m.blocks[b].term);
                if b == from || next.is_empty() {
                    return None;
                }
                work.extend(next.iter().copied());
            }
            Some(seen)
        };
        for &b in &tree.order {
            let body = self.blocks[b].body.clone();
            let mut last: Option<u32> = None;
            let mut first = true;
            for i in body {
                let Some(mode) = mode_of(self, i) else {
                    if !quiet(self, &gone, i) {
                        last = None;
                        first = false;
                    }
                    continue;
                };
                let earlier = match last {
                    Some(e) => Some(e),
                    None if first => self.barrier_before(b, &tree, &gone, &mode_of, &quiet, &between),
                    None => None,
                };
                first = false;
                match earlier {
                    Some(e) => {
                        let m = modes.get(&e).copied().or_else(|| mode_of(self, e)).unwrap_or(0);
                        modes.insert(e, m | mode);
                        gone.insert(i);
                        last = Some(e);
                    }
                    None => last = Some(i),
                }
            }
        }
        if gone.is_empty() {
            return;
        }
        for (e, mode) in modes {
            if mode_of(self, e) != Some(mode) {
                let k = self.i32(mode as u32);
                if let Op::Call(_, args) = &mut self.insts[e as usize].op {
                    args[1] = k;
                }
            }
        }
        for b in 0..self.blocks.len() {
            self.blocks[b].body.retain(|i| !gone.contains(i));
        }
    }

    /// For a barrier at block `b` with only quiet instructions before it: the barrier of a
    /// dominating block that it can go for ([`Self::dedup_barriers`]).
    #[allow(clippy::type_complexity)]
    fn barrier_before(
        &self,
        b: usize,
        tree: &Tree,
        gone: &std::collections::HashSet<u32>,
        mode_of: &dyn Fn(&Self, u32) -> Option<u64>,
        quiet: &dyn Fn(&Self, &std::collections::HashSet<u32>, u32) -> bool,
        between: &dyn Fn(&Self, usize, usize) -> Option<std::collections::HashSet<usize>>,
    ) -> Option<u32> {
        let mut d = b;
        let earlier = loop {
            if d == 0 {
                return None;
            }
            d = tree.idom[d];
            if d == usize::MAX {
                return None;
            }
            let body = &self.blocks[d].body;
            match body.iter().rposition(|&i| !gone.contains(&i) && mode_of(self, i).is_some()) {
                Some(at) if body[at + 1..].iter().all(|&i| quiet(self, gone, i)) => break body[at],
                Some(_) => return None,
                None if body.iter().all(|&i| quiet(self, gone, i)) => {}
                None => return None,
            }
        };
        // Every way from `d` leads to `b` through quiet blocks, none back to `d`, and none
        // from `b` round to itself without `d`.
        let region = between(self, d, b)?;
        if region.iter().any(|&r| !self.blocks[r].body.iter().all(|&i| quiet(self, gone, i))) {
            return None;
        }
        let mut seen = std::collections::HashSet::new();
        let mut work: Vec<usize> = successors(self.blocks[b].term).to_vec();
        while let Some(x) = work.pop() {
            if x == d || !seen.insert(x) {
                continue;
            }
            if x == b {
                return None;
            }
            work.extend(successors(self.blocks[x].term).iter().copied());
        }
        Some(earlier)
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        // Reverse postorder, as `write` lays the blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let order = post;
        let mut number = vec![usize::MAX; n];
        for (k, &b) in order.iter().enumerate() {
            number[b] = k;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &order {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        // Immediate dominators (Cooper, Harvey and Kennedy's iteration).
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &order[1..] {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new == usize::MAX {
                        new = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new);
                    while x != y {
                        while number[x] > number[y] {
                            x = idom[x];
                        }
                        while number[y] > number[x] {
                            y = idom[y];
                        }
                    }
                    new = x;
                }
                if idom[b] != new {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        let mut children = vec![Vec::new(); n];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
            idom,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, repl: &[Option<V>], v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let v = resolve(repl, v);
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(repl, a, true, facts, depth - 1);
                self.learn(repl, b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(repl, a, false, facts, depth - 1);
                self.learn(repl, b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(repl, x, holds != (k != 0), facts, depth - 1);
            }
            Op::Select(c, t, f) if self.int_bits(self.insts[i as usize].ty) == Some(1) => {
                let (c, t, f) = (resolve(repl, c), resolve(repl, t), resolve(repl, f));
                // An arm that is the constant `!holds` is not the one taken.
                let is_k = |x: V, k: bool| self.int_k(x) == Some((1, u64::from(k)));
                match (is_k(t, !holds), is_k(f, !holds)) {
                    (true, false) => {
                        self.learn(repl, c, false, facts, depth - 1);
                        self.learn(repl, f, holds, facts, depth - 1);
                    }
                    (false, true) => {
                        self.learn(repl, c, true, facts, depth - 1);
                        self.learn(repl, t, holds, facts, depth - 1);
                    }
                    (false, false) => {
                        if t == f {
                            self.learn(repl, t, holds, facts, depth - 1);
                        } else if !holds && t == c {
                            self.learn(repl, c, false, facts, depth - 1);
                            self.learn(repl, f, false, facts, depth - 1);
                        } else if holds && f == c {
                            self.learn(repl, c, true, facts, depth - 1);
                            self.learn(repl, t, true, facts, depth - 1);
                        } else {
                            // What both arms imply (a term of an `and` both are, when the
                            // select holds; of an `or`, when it does not) holds either way.
                            let want = if holds { Bin::And } else { Bin::Or };
                            let terms = |x: V| -> [Option<V>; 3] {
                                if let V::Inst(j) = x
                                    && let Op::Bin(op, y, z) = self.insts[j as usize].op
                                    && op == want
                                {
                                    [Some(x), Some(resolve(repl, y)), Some(resolve(repl, z))]
                                } else {
                                    [Some(x), None, None]
                                }
                            };
                            let fs = terms(f);
                            for tv in terms(t).into_iter().flatten() {
                                if fs.contains(&Some(tv)) {
                                    self.learn(repl, tv, holds, facts, depth - 1);
                                }
                            }
                        }
                    }
                    (true, true) => {}
                }
            }
            // The comparison and its opposite of the same operands, each in
            // its one form (`b > a` is `a < b`).
            Op::Cmp(p, a, b) => {
                let (a, b) = (resolve(repl, a), resolve(repl, b));
                for (key, val) in [
                    (canonical_cmp(p, a, b), holds),
                    (canonical_cmp(opposite(p), a, b), !holds),
                ] {
                    if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                        e.insert(val);
                        facts.compares_undo.push(key);
                    }
                }
            }
            _ => {}
        }
    }

    /// Whether `v` is a positive normal finite `f32` constant: never `±0.0`
    /// (flushed or not), never negative, an infinity or a NaN.
    fn is_pos_normal_f32_const(&self, v: V) -> bool {
        matches!(
            v,
            V::Const(c) if matches!(
                self.consts[c as usize].1,
                Const::Float(bits) if (0x0080_0000..0x7f80_0000).contains(&bits)
            )
        )
    }

    /// The exponent `e` of the least power of two `2^e >= |x|` for a finite
    /// `x` (a rounded logarithm can miss the bit just above a power of two);
    /// every denormal is bounded by `2^-126`.
    fn magnitude_ceiling(x: f32) -> f32 {
        let bits = x.abs().to_bits();
        let biased = bits >> 23;
        if biased == 0 {
            return -126.0;
        }
        (biased + u32::from(bits & 0x7f_ffff != 0)) as f32 - 127.0
    }

    /// Whether the `f32` value `v` is never `±0.0` nor a denormal (so never
    /// equal to zero, denormals flushed or not), looking `depth`
    /// instructions deep: a normal constant, `FMax` with a positive normal
    /// constant (at least that constant, of a NaN too), and `FMax`, `FMin`,
    /// a select, `FAbs` or a negation of such values.
    fn never_zero_f32(&self, v: V, depth: u32) -> bool {
        if let Some(k) = self.float_k(v) {
            return k.is_normal();
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else {
            return false;
        };
        let of = |x: V| self.never_zero_f32(x, depth);
        match &self.insts[i as usize].op {
            Op::Select(_, a, b) => of(*a) && of(*b),
            // `-0.0 - x`: the negation.
            Op::Bin(Bin::Sub, z, x) if self.float_k(*z).is_some_and(|k| k.to_bits() == 0x8000_0000) => {
                of(*x)
            }
            Op::Call(f, args) => match (self.funcs[*f as usize].name.as_str(), &args[..]) {
                ("dx.op.unary.f32", &[op, x]) if self.int_k(op) == Some((32, 6)) => of(x),
                ("dx.op.binary.f32", &[op, a, b]) => match self.int_k(op) {
                    Some((32, 35)) => {
                        self.is_pos_normal_f32_const(a) || self.is_pos_normal_f32_const(b) || (of(a) && of(b))
                    }
                    Some((32, 36)) => of(a) && of(b),
                    _ => false,
                },
                _ => false,
            },
            _ => false,
        }
    }

    /// Whether `v` is the constant `+0.0` (not `-0.0`).
    fn is_pos_zero_f32_const(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts[c as usize].1, Const::Float(0)))
    }

    /// What holds of the `f32` value `v` whether denormals are flushed or
    /// not, looking `depth` instructions deep.
    fn float_nonneg_info(&self, v: V, depth: u32) -> FloatNonNeg {
        if let V::Const(c) = v {
            if let Const::Float(bits) = self.consts[c as usize].1 {
                let f = f32::from_bits(bits);
                let sign0 = (bits >> 31) == 0;
                if f.is_finite() {
                    return FloatNonNeg {
                        bound: Some(Self::magnitude_ceiling(f)),
                        nonneg_zero: sign0,
                        unit_interval: sign0 && f <= 1.0,
                    };
                }
                return FloatNonNeg {
                    bound: None,
                    nonneg_zero: !f.is_nan() && sign0,
                    unit_interval: false,
                };
            }
            return FloatNonNeg::default();
        }
        let V::Inst(i) = v else {
            return FloatNonNeg::default();
        };
        if !matches!(self.types[self.insts[i as usize].ty.0 as usize], TypeDef::Float) {
            return FloatNonNeg::default();
        }
        let Some(depth) = depth.checked_sub(1) else {
            return FloatNonNeg::default();
        };
        let info = |x: V| self.float_nonneg_info(x, depth);
        // Computed bounds stay below 2^126: no sum or product of them
        // reaches an infinity.
        let held = |e: f32| (e < 126.0).then_some(e);
        match &self.insts[i as usize].op {
            Op::Cast(Cast::UiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits <= 64 => FloatNonNeg {
                    bound: Some(bits as f32),
                    nonneg_zero: true,
                    unit_interval: bits == 1,
                },
                _ => FloatNonNeg::default(),
            },
            Op::Cast(Cast::SiToFp, x) => match self.int_bits(self.type_of(*x)) {
                Some(bits) if bits <= 64 => FloatNonNeg {
                    bound: Some(bits as f32),
                    nonneg_zero: false,
                    unit_interval: false,
                },
                _ => FloatNonNeg::default(),
            },
            Op::Cast(Cast::Bitcast, x) => {
                if let V::Inst(j) = *x
                    && let Op::Cast(Cast::Bitcast, y) = self.insts[j as usize].op
                    && self.type_of(y) == self.insts[i as usize].ty
                {
                    return info(y);
                }
                FloatNonNeg::default()
            }
            Op::Bin(Bin::Add, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Sub, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                // `k - u` with `k >= 1` and `u` in `[0, 1]`.
                if pb.unit_interval
                    && let Some(ka) = self.float_k(*a)
                    && ka.is_finite()
                    && ka >= 1.0
                {
                    return FloatNonNeg {
                        bound: pa.bound,
                        nonneg_zero: true,
                        unit_interval: ka == 1.0,
                    };
                }
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea.max(eb) + 1.0)),
                    nonneg_zero: false,
                    unit_interval: false,
                }
            }
            Op::Bin(Bin::Mul, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                let same = a == b;
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).and_then(|(ea, eb)| held(ea + eb)),
                    nonneg_zero: same || (pa.nonneg_zero && pb.nonneg_zero),
                    unit_interval: (pa.unit_interval && pb.unit_interval)
                        || (same && pa.bound.is_some_and(|e| e <= 0.0)),
                }
            }
            // A float division (`SDiv` of floats).
            Op::Bin(Bin::SDiv, a, b) => {
                let Some(k) = self.float_k(*b).filter(|k| k.is_normal()) else {
                    return FloatNonNeg::default();
                };
                // The exponent field: the power of two at or below `|k|`.
                let lower = (k.abs().to_bits() >> 23) as f32 - 127.0;
                let bound = info(*a).bound.and_then(|e| held(e - lower));
                // A whole number (an unsigned conversion, `+0.0` or at least
                // 1) over `k < 2^125`: a quotient that is not zero is normal,
                // so no flush makes it `-0.0` or `+0.0`.
                let whole = match *a {
                    V::Inst(i) => matches!(self.insts[i as usize].op, Op::Cast(Cast::UiToFp, _)),
                    _ => self.float_k(*a).is_some_and(|x| x.to_bits() == 0 || x >= 1.0),
                };
                FloatNonNeg {
                    bound,
                    nonneg_zero: bound.is_some() && whole && k > 0.0 && lower < 125.0,
                    unit_interval: false,
                }
            }
            Op::Select(_, a, b) => {
                let (pa, pb) = (info(*a), info(*b));
                FloatNonNeg {
                    bound: pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb)),
                    nonneg_zero: pa.nonneg_zero && pb.nonneg_zero,
                    unit_interval: pa.unit_interval && pb.unit_interval,
                }
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || incoming.len() > 8 {
                    return FloatNonNeg::default();
                }
                let mut acc = info(incoming[0].0);
                for &(val, _) in &incoming[1..] {
                    let p = info(val);
                    acc.bound = acc.bound.zip(p.bound).map(|(ea, eb)| ea.max(eb));
                    acc.nonneg_zero &= p.nonneg_zero;
                    acc.unit_interval &= p.unit_interval;
                    if acc.bound.is_none() && !acc.nonneg_zero {
                        return FloatNonNeg::default();
                    }
                }
                acc
            }
            Op::Call(f, args) => {
                let Some((_, code)) = args.first().and_then(|&a| self.int_k(a)) else {
                    return FloatNonNeg::default();
                };
                match (self.funcs[*f as usize].name.as_str(), code, &args[1..]) {
                    // Saturate: `[+0.0, 1.0]`, a NaN and `-0.0` give `+0.0`.
                    ("dx.op.unary.f32", 7, [_]) => FloatNonNeg {
                        bound: Some(0.0),
                        nonneg_zero: true,
                        unit_interval: true,
                    },
                    // FAbs clears the sign bit.
                    ("dx.op.unary.f32", 6, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound,
                            nonneg_zero: true,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // Exp (`2^x`): never negative; `|x| <= 2^e <= 64` bounds it
                    // by `2^(2^e)`.
                    ("dx.op.unary.f32", 21, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.and_then(|e| (e <= 6.0).then(|| 2f32.powf(e).ceil())),
                            nonneg_zero: true,
                            unit_interval: false,
                        }
                    }
                    // Rsqrt: of `-0.0` it is `-inf`, so only of a value
                    // already known not negative.
                    ("dx.op.unary.f32", 25, [x]) => FloatNonNeg {
                        bound: None,
                        nonneg_zero: info(*x).nonneg_zero,
                        unit_interval: false,
                    },
                    // Sqrt: of `-0.0` it is `-0.0`, likewise.
                    ("dx.op.unary.f32", 24, [x]) => {
                        let px = info(*x);
                        if px.nonneg_zero {
                            FloatNonNeg {
                                bound: px.bound.map(|e| (e * 0.5).ceil()),
                                nonneg_zero: true,
                                unit_interval: px.unit_interval,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Frc of a finite value: `[+0.0, 1.0)`.
                    ("dx.op.unary.f32", 22, [x]) => {
                        let px = info(*x);
                        if px.bound.is_some() {
                            FloatNonNeg {
                                bound: Some(0.0),
                                nonneg_zero: px.nonneg_zero,
                                unit_interval: px.nonneg_zero,
                            }
                        } else {
                            FloatNonNeg::default()
                        }
                    }
                    // Cos, Sin of a finite value: `[-1.0, 1.0]`.
                    ("dx.op.unary.f32", 12 | 13, [x]) => FloatNonNeg {
                        bound: info(*x).bound.map(|_| 0.0),
                        nonneg_zero: false,
                        unit_interval: false,
                    },
                    // Round_ne, Round_ni, Round_pi, Round_z.
                    ("dx.op.unary.f32", 26..=29, [x]) => {
                        let px = info(*x);
                        FloatNonNeg {
                            bound: px.bound.map(|e| e.ceil().max(0.0)),
                            nonneg_zero: px.nonneg_zero,
                            unit_interval: px.unit_interval,
                        }
                    }
                    // FMax, FMin. FMax with a positive normal constant is at
                    // least that constant (of `-0.0`, `-inf` or a NaN too);
                    // FMax with `+0.0` is not taken as not negative.
                    ("dx.op.binary.f32", 35 | 36, [a, b]) => {
                        let (pa, pb) = (info(*a), info(*b));
                        let mut bound = pa.bound.zip(pb.bound).map(|(ea, eb)| ea.max(eb));
                        let mut clamp_unit = false;
                        if bound.is_none() {
                            // A clamp between two finite constants.
                            let other = if code == 35 { 36 } else { 35 };
                            let (inner, outer_k) =
                                if self.float_k(*b).is_some() { (*a, *b) } else { (*b, *a) };
                            if let Some(ko) = self.float_k(outer_k).filter(|k| k.is_finite())
                                && let V::Inst(j) = inner
                                && let Op::Call(ifn, iargs) = &self.insts[j as usize].op
                                && self.funcs[*ifn as usize].name == "dx.op.binary.f32"
                                && iargs.first().and_then(|&x| self.int_k(x)).map(|x| x.1)
                                    == Some(other)
                                && let Some(&inner_k) =
                                    iargs[1..].iter().find(|&&x| self.float_k(x).is_some())
                                && let Some(ki) = self.float_k(inner_k).filter(|k| k.is_finite())
                            {
                                let eo = Self::magnitude_ceiling(ko);
                                let ei = Self::magnitude_ceiling(ki);
                                bound = Some(eo.max(ei));
                                clamp_unit = self.is_pos_normal_f32_const(outer_k)
                                    && self.is_pos_normal_f32_const(inner_k)
                                    && ko <= 1.0
                                    && ki <= 1.0;
                            }
                        }
                        let nonneg_zero = if code == 35 {
                            (pa.nonneg_zero && pb.nonneg_zero)
                                || self.is_pos_normal_f32_const(*a)
                                || self.is_pos_normal_f32_const(*b)
                        } else {
                            pa.nonneg_zero && pb.nonneg_zero
                        };
                        FloatNonNeg {
                            bound,
                            nonneg_zero,
                            unit_interval: (pa.unit_interval && pb.unit_interval) || clamp_unit,
                        }
                    }
                    // FMad: `a * b + c`.
                    ("dx.op.tertiary.f32", 46, [a, b, c]) => {
                        let (pa, pb, pc) = (info(*a), info(*b), info(*c));
                        let ab_nonneg = (a == b) || (pa.nonneg_zero && pb.nonneg_zero);
                        FloatNonNeg {
                            bound: pa
                                .bound
                                .zip(pb.bound)
                                .zip(pc.bound)
                                .and_then(|((ea, eb), ec)| held((ea + eb).max(ec) + 1.0)),
                            nonneg_zero: ab_nonneg && pc.nonneg_zero,
                            unit_interval: false,
                        }
                    }
                    _ => FloatNonNeg::default(),
                }
            }
            _ => FloatNonNeg::default(),
        }
    }

    /// A legacy multiply's zero guard `select(z, +0.0, fmul(a, b))`:
    /// `(x, other, true)` for one factor's guard `fcmp oeq x, +0.0`, and
    /// `(a, b, false)` for both factors' `(a == +0.0) || (b == +0.0)`.
    fn match_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<(V, V, bool)> {
        if !self.is_pos_zero_f32_const(t) {
            return None;
        }
        let V::Inst(mul_id) = f else { return None };
        if self.types[self.insts[mul_id as usize].ty.0 as usize] != TypeDef::Float {
            return None;
        }
        let Op::Bin(Bin::Mul, a, b) = self.insts[mul_id as usize].op else {
            return None;
        };
        let is_oeq_zero = |v: V| -> Option<V> {
            let V::Inst(id) = v else { return None };
            let Op::Cmp(pred::OEQ, x, y) = self.insts[id as usize].op else {
                return None;
            };
            if self.is_pos_zero_f32_const(y) {
                Some(x)
            } else if self.is_pos_zero_f32_const(x) {
                Some(y)
            } else {
                None
            }
        };
        if let Some(asked) = is_oeq_zero(cond) {
            if asked == a || asked == b {
                let (x, other) = if asked == a { (a, b) } else { (b, a) };
                return Some((x, other, true));
            }
            return None;
        }
        if let V::Inst(cid) = cond
            && let Op::Bin(Bin::Or, c1, c2) = self.insts[cid as usize].op
            && let (Some(x1), Some(x2)) = (is_oeq_zero(c1), is_oeq_zero(c2))
            && ((x1 == a && x2 == b) || (x1 == b && x2 == a))
        {
            return Some((a, b, false));
        }
        None
    }

    /// A legacy multiply's zero guard `select(z, +0.0, fmul(a, b))` is
    /// `fmul(a, b)` where every input gives the same bits both ways, with
    /// denormals flushed and without (the sign of a zero, denormals,
    /// infinities and NaNs included).
    fn fold_legacy_mul_select(&self, cond: V, t: V, f: V) -> Option<V> {
        let (a, b, single) = self.match_legacy_mul_select(cond, t, f)?;
        if a == b {
            return Some(f);
        }
        const DEPTH: u32 = 8;
        let pa = self.float_nonneg_info(a, DEPTH);
        let pb = self.float_nonneg_info(b, DEPTH);
        let safe = if single {
            pa.nonneg_zero && pb.nonneg_zero && pb.bound.is_some()
        } else {
            (pa.nonneg_zero && pa.bound.is_some() && pb.nonneg_zero && pb.bound.is_some())
                || (self.is_pos_normal_f32_const(a) && pb.nonneg_zero)
                || (self.is_pos_normal_f32_const(b) && pa.nonneg_zero)
        };
        safe.then_some(f)
    }

    /// `select(frc(x) >= 1.0, k, frc(x))` is `frc(x)` where `x` is not below zero: the guard is
    /// for a tiny negative `x`, whose fraction rounds to 1. Of any other it is exact and under 1
    /// (or a NaN, which the compare lets through too).
    fn fold_fract_select(&self, cond: V, f: V) -> Option<V> {
        let (V::Inst(c), V::Inst(r)) = (cond, f) else { return None };
        let Op::Cmp(pred::OGE, l, k) = self.insts[c as usize].op else { return None };
        let Op::Call(g, args) = &self.insts[r as usize].op else { return None };
        let fract = self.funcs[*g as usize].name == "dx.op.unary.f32" && self.int_k(args[0]) == Some((32, 22));
        (fract && l == f && self.float_k(k) == Some(1.0) && self.not_below_zero(args[1])).then_some(f)
    }

    /// Whether `v` is at least zero, of either sign, or a NaN.
    fn not_below_zero(&self, v: V) -> bool {
        if self.float_nonneg_info(v, 8).nonneg_zero {
            return true;
        }
        let V::Inst(i) = v else { return false };
        let Op::Call(g, args) = &self.insts[i as usize].op else { return false };
        // A maximum with a constant.
        self.funcs[*g as usize].name == "dx.op.binary.f32"
            && self.int_k(args[0]) == Some((32, 35))
            && args[1..].iter().any(|&k| self.float_k(k).is_some_and(|k| k >= 0.0))
    }

    /// Whether constant `v` of type `from` has a constant of type `to` with
    /// its bits. An integer with a signalling NaN's bits has none: a float
    /// constant with them may come out quieted.
    fn const_bitcasts(&self, v: V, from: Ty, to: Ty) -> bool {
        let V::Const(c) = v else { return false };
        let to_def = &self.types[to.0 as usize];
        match self.consts[c as usize].1 {
            Const::Int(bits)
                if matches!(to_def, TypeDef::Float) && self.int_bits(from) == Some(32) =>
            {
                !signalling_f32(bits as u32)
            }
            Const::Int(bits)
                if matches!(to_def, TypeDef::Half) && self.int_bits(from) == Some(16) =>
            {
                !signalling_f16(bits as u16)
            }
            Const::Float(_) => self.int_bits(to) == Some(32),
            Const::Half(_) => self.int_bits(to) == Some(16),
            Const::Undef => true,
            _ => false,
        }
    }

    /// Constant `v` of type `from` as the constant of type `to` with its
    /// bits, where [`Self::const_bitcasts`] holds.
    fn const_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        if !self.const_bitcasts(v, from, to) {
            return None;
        }
        let V::Const(c) = v else { return None };
        Some(match self.consts[c as usize].1 {
            Const::Int(bits) if matches!(self.types[to.0 as usize], TypeDef::Float) => {
                self.f32(bits as u32)
            }
            Const::Int(bits) => self.f16(bits as u16),
            Const::Float(bits) => self.int_const(to, i64::from(bits as i32)),
            Const::Half(bits) => self.int_const(to, i64::from(bits as i16)),
            _ => self.undef(to),
        })
    }

    /// The value of type `to` that `v` is a bitcast of.
    fn bitcast_source(&self, v: V, to: Ty) -> Option<V> {
        let V::Inst(j) = v else { return None };
        match self.insts[j as usize].op {
            Op::Cast(Cast::Bitcast, z) if self.type_of(z) == to => Some(z),
            _ => None,
        }
    }

    /// Whether `v` of type `from` is a value of type `to` without an
    /// instruction: a bitcast of one, or a constant.
    fn free_bitcasts(&self, v: V, from: Ty, to: Ty) -> bool {
        self.bitcast_source(v, to).is_some() || self.const_bitcasts(v, from, to)
    }

    /// `v` of type `from` as that value of type `to`, where
    /// [`Self::free_bitcasts`] holds.
    fn free_bitcast(&mut self, v: V, from: Ty, to: Ty) -> Option<V> {
        match self.bitcast_source(v, to) {
            Some(z) => Some(z),
            None => self.const_bitcast(v, from, to),
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    /// Whether `f` with `args` is `dx.op.binary.i32` `UMin` (opcode 40): its two operands.
    fn umin_args(&self, f: u32, args: &[V]) -> Option<(V, V)> {
        (args.len() == 3
            && self.int_k(args[0]) == Some((32, 40))
            && self.funcs[f as usize].name == "dx.op.binary.i32")
            .then(|| (args[1], args[2]))
    }

    /// Whether `v` is an undefined value.
    fn is_undef(&self, v: V) -> bool {
        matches!(v, V::Const(i) if self.consts[i as usize].1 == Const::Undef)
    }

    /// `x` where `v` is the `i1` `not` of `x` (`xor x, true`).
    fn is_i1_not(&self, v: V) -> Option<V> {
        let V::Inst(j) = v else { return None };
        let inst = &self.insts[j as usize];
        if self.int_bits(inst.ty) != Some(1) {
            return None;
        }
        let Op::Bin(Bin::Xor, a, b) = inst.op else {
            return None;
        };
        if self.int_k(b) == Some((1, 1)) {
            Some(a)
        } else if self.int_k(a) == Some((1, 1)) {
            Some(b)
        } else {
            None
        }
    }

    /// [`FOLD`]: `!a & !b` of two bits is `!(a | b)`, and `!a | !b` is `!(a & b)`: a chain of
    /// them is one test of the plain bits, the same value a chain made of those is.
    fn gather_nots(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let mut k = 0;
            while k < self.blocks[b].body.len() {
                let i = self.blocks[b].body[k];
                k += 1;
                let Op::Bin(op @ (Bin::And | Bin::Or), x, y) = self.insts[i as usize].op else {
                    continue;
                };
                let (Some(x), Some(y)) = (self.is_i1_not(x), self.is_i1_not(y)) else {
                    continue;
                };
                let ty = self.insts[i as usize].ty;
                let other = if op == Bin::And { Bin::Or } else { Bin::And };
                let inner = self.insts.len() as u32;
                self.insts.push(Inst { ty, op: Op::Bin(other, x, y) });
                self.blocks[b].body.insert(k - 1, inner);
                k += 1;
                let yes = self.bool(true);
                self.insts[i as usize].op = Op::Bin(Bin::Xor, V::Inst(inner), yes);
                changed = true;
            }
        }
        changed
    }

    /// [`FOLD`] of `and`, `or` and `xor` of integers beyond [`Module::simplify`]'s
    /// identities: absorption (`a & (a | y)` is `a`, `a & (a & y)` is `a & y`), a value
    /// with its complement, and two `xor`s with constants in a row. `None` where none
    /// applies; else what [`Module::simplify`] gives.
    fn fold_logic(&mut self, i: u32, op: Bin, a: V, b: V, bits: u32, changed: &mut bool) -> Option<Option<V>> {
        let ty = self.insts[i as usize].ty;
        let all = mask(bits);
        // `inner` is `op2` of `needle` and a defined value (`needle` defined too unless
        // `any_undef`).
        let has = |m: &Self, inner: V, op2: Bin, needle: V, any_undef: bool| -> bool {
            (any_undef || !m.is_undef(needle))
                && matches!(inner, V::Inst(j) if matches!(
                    m.insts[j as usize].op,
                    Op::Bin(o, x, y) if o == op2
                        && ((x == needle && (any_undef || !m.is_undef(y)))
                            || (y == needle && (any_undef || !m.is_undef(x))))
                ))
        };
        // `v` is `target ^ all ones`.
        let is_not_of = |m: &Self, v: V, target: V| -> bool {
            if m.is_undef(target) {
                return false;
            }
            let V::Inst(j) = v else { return false };
            let Op::Bin(Bin::Xor, x, y) = m.insts[j as usize].op else {
                return false;
            };
            (x == target && m.int_k(y).is_some_and(|(_, k)| k == all))
                || (y == target && m.int_k(x).is_some_and(|(_, k)| k == all))
        };
        match op {
            Bin::And | Bin::Or => {
                let other = if op == Bin::And { Bin::Or } else { Bin::And };
                if has(self, b, op, a, true) {
                    return Some(Some(b));
                }
                if has(self, a, op, b, true) {
                    return Some(Some(a));
                }
                if has(self, b, other, a, false) {
                    return Some(Some(a));
                }
                if has(self, a, other, b, false) {
                    return Some(Some(b));
                }
                if is_not_of(self, b, a) || is_not_of(self, a, b) {
                    return Some(Some(self.k(ty, bits, if op == Bin::And { 0 } else { all })));
                }
                None
            }
            Bin::Xor => {
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let (other, k_outer) = match (ka, kb) {
                    (None, Some(k)) => (a, k),
                    (Some(k), None) => (b, k),
                    _ => return None,
                };
                let V::Inst(j) = other else { return None };
                let Op::Bin(Bin::Xor, x, y) = self.insts[j as usize].op else {
                    return None;
                };
                let (base, k_inner) = match (self.int_k(x), self.int_k(y)) {
                    (None, Some((_, k))) => (x, k),
                    (Some((_, k)), None) => (y, k),
                    _ => return None,
                };
                let combined = (k_outer ^ k_inner) & all;
                if combined == 0 {
                    return Some(Some(base));
                }
                let kc = self.k(ty, bits, combined);
                self.insts[i as usize].op = Op::Bin(Bin::Xor, base, kc);
                *changed = true;
                Some(None)
            }
            _ => None,
        }
    }

    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let Some(bits) = self.int_bits(ty) else { return self.fold_float_bin(op, a, b) };
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => Some(a),
                    (Bin::Mul, Some(1), _) => Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => Some(a),
                    (Bin::And, _, Some(m)) if m == all => Some(a),
                    (Bin::And, Some(m), _) if m == all => Some(b),
                    (Bin::Or, _, Some(m)) if m == all => Some(b),
                    (Bin::Or, Some(m), _) if m == all => Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => Some(a),
                    (Bin::LShr, _, Some(sh)) if sh > 0 && sh < u64::from(bits) => {
                        // Extracting the upper half of a packed pair `lo | (hi << 16)` where
                        // `lo` fits strictly in the lower `sh` bits gives `hi` directly when
                        // `hi` already fits in `bits - sh` bits.
                        let sh32 = sh as u32;
                        let fits_below = |v: V, width: u32| -> bool {
                            let limit = mask(width);
                            if let Some((_, k)) = self.int_k(v) {
                                return k <= limit;
                            }
                            let V::Inst(idx) = v else { return false };
                            match self.insts[idx as usize].op {
                                Op::Cast(Cast::ZExt, inner) => {
                                    self.int_bits(self.type_of(inner)).is_some_and(|w| w <= width)
                                }
                                Op::Bin(Bin::And, lhs, rhs) => {
                                    self.int_k(lhs).is_some_and(|(_, k)| k <= limit)
                                        || self.int_k(rhs).is_some_and(|(_, k)| k <= limit)
                                }
                                _ => false,
                            }
                        };
                        if let V::Inst(oi) = a
                            && let Op::Bin(Bin::Or, x, y) = self.insts[oi as usize].op
                        {
                            let check_pair = |lo: V, hi: V| -> Option<V> {
                                if !fits_below(lo, sh32) {
                                    return None;
                                }
                                let V::Inst(si) = hi else { return None };
                                let Op::Bin(Bin::Shl, val, s) = self.insts[si as usize].op else {
                                    return None;
                                };
                                (self.int_k(s).is_some_and(|(_, k)| k == sh)
                                    && fits_below(val, bits - sh32))
                                .then_some(val)
                            };
                            if let Some(v) = check_pair(x, y).or_else(|| check_pair(y, x)) {
                                return Some(v);
                            }
                        }
                        self.fold_int_bin(i, op, a, b, bits, changed)
                    }
                    _ => match self.fold_logic(i, op, a, b, bits, changed) {
                        Some(r) => r,
                        None => self.fold_int_bin(i, op, a, b, bits, changed),
                    },
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // A value that is never zero nor a denormal is not equal to
                // zero.
                let zero = |v: V| self.float_k(v).is_some_and(|k| k.to_bits() & 0x7fff_ffff == 0);
                if p == pred::OEQ
                    && ((zero(b) && self.never_zero_f32(a, 4)) || (zero(a) && self.never_zero_f32(b, 4)))
                {
                    return Some(self.bool(false));
                }
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A value that cannot reach the constant it is compared with
                // (a lane's index with a wave's size).
                if let Some((bits, k)) = self.int_k(b)
                    && bits <= 32
                    && matches!(p, pred::EQ | pred::NE | pred::IUGT | pred::IUGE | pred::IULT | pred::IULE)
                {
                    let max = u64::from(self.known_u32_max(a, BOUND_DEPTH));
                    let below = match p {
                        pred::IUGT | pred::IULE => max <= k,
                        _ => max < k,
                    };
                    if below {
                        return Some(self.bool(matches!(p, pred::NE | pred::IULT | pred::IULE)));
                    }
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1)
                    && self.int_k(t) == Some((1, 1))
                    && self.int_k(f) == Some((1, 0))
                {
                    return Some(c);
                }
                let mut inner = false;
                // Invert `select(xor(c, true), t, f)` -> `select(c, f, t)` for any type.
                while let Some(inner_c) = self.is_i1_not(c) {
                    if inner_c == c {
                        break;
                    }
                    c = inner_c;
                    std::mem::swap(&mut t, &mut f);
                    inner = true;
                }
                if let Some((_, c_val)) = self.int_k(c) {
                    return Some(if c_val != 0 { t } else { f });
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                // The side that is no value is never the one that is read, and validation refuses it.
                if self.is_undef(t) {
                    return Some(f);
                }
                if self.is_undef(f) {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    if !self.is_undef(c) {
                        // Under `c == true`: `and(c, x) == x` and `or(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = t else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, t2, _) if c2 == c => Some(t2),
                                Op::Bin(Bin::And, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::And, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::Or, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != t => {
                                    t = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == false`: `or(c, x) == x` and `and(!c, x) == x`.
                        for _ in 0..8 {
                            let V::Inst(x) = f else { break };
                            let next = match self.insts[x as usize].op {
                                Op::Select(c2, _, f2) if c2 == c => Some(f2),
                                Op::Bin(Bin::Or, a, b) if a == c && !self.is_undef(b) => Some(b),
                                Op::Bin(Bin::Or, a, b) if b == c && !self.is_undef(a) => Some(a),
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(a) == Some(c) && !self.is_undef(b) =>
                                {
                                    Some(b)
                                }
                                Op::Bin(Bin::And, a, b)
                                    if self.is_i1_not(b) == Some(c) && !self.is_undef(a) =>
                                {
                                    Some(a)
                                }
                                _ => None,
                            };
                            match next {
                                Some(n) if n != f => {
                                    f = n;
                                    inner = true;
                                }
                                _ => break,
                            }
                        }
                        // Under `c == true`: `c` and `or(c, x)` evaluate to `true`.
                        let t_implied_true = t == c
                            || matches!(
                                t,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::Or, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if t_implied_true {
                            t = self.bool(true);
                            inner = true;
                        }
                        // Under `c == false`: `c` and `and(c, x)` evaluate to `false`.
                        let f_implied_false = f == c
                            || matches!(
                                f,
                                V::Inst(x) if matches!(
                                    self.insts[x as usize].op,
                                    Op::Bin(Bin::And, a, b)
                                        if (a == c && !self.is_undef(b))
                                            || (b == c && !self.is_undef(a))
                                )
                            );
                        if f_implied_false {
                            f = self.bool(false);
                            inner = true;
                        }
                        if t == f {
                            return Some(t);
                        }
                    }
                    let t_true = self.int_k(t) == Some((1, 1));
                    let t_false = self.int_k(t) == Some((1, 0));
                    let f_true = self.int_k(f) == Some((1, 1));
                    let f_false = self.int_k(f) == Some((1, 0));
                    if t_true && f_false {
                        return Some(c);
                    }
                    if t_false && f_true {
                        let yes = self.bool(true);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if !self.is_undef(c) {
                        // `select(c, !c, f)` / `select(c, and(!c, x), f)` -> `and(!c, f)`
                        // (zero-alloc: `!c` already exists).
                        let t_not_c = if self.is_i1_not(t) == Some(c) {
                            Some(t)
                        } else if let V::Inst(x) = t
                            && let Op::Bin(Bin::And, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = t_not_c
                            && !self.is_undef(f)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::And, not_c, f);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                        // `select(c, t, !c)` / `select(c, t, or(!c, x))` -> `or(t, !c)`
                        // (zero-alloc: `!c` already exists).
                        let f_not_c = if self.is_i1_not(f) == Some(c) {
                            Some(f)
                        } else if let V::Inst(x) = f
                            && let Op::Bin(Bin::Or, a, b) = self.insts[x as usize].op
                        {
                            if self.is_i1_not(a) == Some(c) && !self.is_undef(b) {
                                Some(a)
                            } else if self.is_i1_not(b) == Some(c) && !self.is_undef(a) {
                                Some(b)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some(not_c) = f_not_c
                            && !self.is_undef(t)
                        {
                            self.insts[i as usize].op = Op::Bin(Bin::Or, t, not_c);
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                    if f_false && !self.is_undef(t) {
                        if t == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::And, c, t);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                    if t_true && !self.is_undef(f) {
                        if f == c {
                            return Some(c);
                        }
                        self.insts[i as usize].op = Op::Bin(Bin::Or, c, f);
                        *changed = true;
                        return self.simplify(i, changed);
                    }
                }
                if matches!(self.types[ty.0 as usize], TypeDef::Float)
                    && let Some(prod) = self.fold_legacy_mul_select(c, t, f).or_else(|| self.fold_fract_select(c, f))
                {
                    return Some(prod);
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        self.const_bitcast(x, from, ty)
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        // Widened and narrowed again.
                        if op == Cast::Trunc
                            && let Some((Cast::ZExt | Cast::SExt, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        // Truncating a packed pair `lo | (hi << k)` (with `k >= to`) or a value
                        // masked with all low `to` bits set preserves only `lo`.
                        if op == Cast::Trunc
                            && let V::Inst(y) = x
                        {
                            let to_mask = mask(to);
                            let inner = match self.insts[y as usize].op {
                                Op::Bin(Bin::And, v, m)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::And, m, v)
                                    if self.int_k(m).is_some_and(|(_, k)| k & to_mask == to_mask) =>
                                {
                                    Some(v)
                                }
                                Op::Bin(Bin::Or, a, b) => {
                                    let high_only = |v: V| -> bool {
                                        let V::Inst(si) = v else { return false };
                                        let Op::Bin(Bin::Shl, _, s) = self.insts[si as usize].op else {
                                            return false;
                                        };
                                        self.int_k(s).is_some_and(|(_, k)| k >= u64::from(to))
                                    };
                                    if high_only(b) {
                                        Some(a)
                                    } else if high_only(a) {
                                        Some(b)
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            if let Some(inner) = inner {
                                if let V::Inst(z) = inner
                                    && let Op::Cast(Cast::ZExt | Cast::SExt, src) = self.insts[z as usize].op
                                    && self.type_of(src) == ty
                                {
                                    return Some(src);
                                }
                                self.insts[i as usize].op = Op::Cast(Cast::Trunc, inner);
                                *changed = true;
                                return None;
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            // A ballot of 32 lanes (every host wave) has no bits in its other words.
            Op::Extract(x, 1..=3)
                if let V::Inst(c) = x
                    && let Op::Call(f, _) = self.insts[c as usize].op
                    && self.funcs[f as usize].name == "dx.op.waveActiveBallot" =>
            {
                Some(self.k(ty, 32, 0))
            }
            Op::Call(..) => self.fold_call(i, changed),
            _ => None,
        }
    }

    /// Gives instruction `i` the operation `op` (simpler, of the same value).
    fn rewrite(&mut self, i: u32, op: Op, changed: &mut bool) -> Option<V> {
        self.insts[i as usize].op = op;
        *changed = true;
        None
    }

    /// `(x, k)` where `v` is `x + k` or `x - (-k)`, `k` a constant of `bits`
    /// bits.
    fn split_add_sub_k(&self, bits: u32, v: V) -> Option<(V, u64)> {
        let V::Inst(i) = v else { return None };
        let k = |v: V| self.int_k(v).filter(|k| k.0 == bits).map(|k| k.1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, x, y) => match (k(x), k(y)) {
                (_, Some(k)) => Some((x, k)),
                (Some(k), _) => Some((y, k)),
                _ => None,
            },
            Op::Bin(Bin::Sub, x, y) => Some((x, k(y)?.wrapping_neg())),
            _ => None,
        }
    }

    /// [`FOLD`] of an integer operation `i` (`op` of `a` and `b`, of `bits`
    /// bits, not both constants) beyond [`Module::simplify`]'s identities.
    fn fold_int_bin(
        &mut self,
        i: u32,
        op: Bin,
        a: V,
        b: V,
        bits: u32,
        changed: &mut bool,
    ) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
        match (op, ka, kb) {
            (Bin::Sub | Bin::Xor, _, _) if a == b => Some(self.k(ty, bits, 0)),
            // Constants added in a row: one sum.
            (Bin::Add | Bin::Sub, _, Some(k)) | (Bin::Add, Some(k), _) => {
                let (x, k) = match (op, kb) {
                    (Bin::Sub, _) => (a, k.wrapping_neg()),
                    (_, Some(_)) => (a, k),
                    _ => (b, k),
                };
                let (y, inner) = self.split_add_sub_k(bits, x)?;
                let net = inner.wrapping_add(k) & mask(bits);
                if net == 0 {
                    return Some(y);
                }
                let net = self.k(ty, bits, net);
                self.rewrite(i, Op::Bin(Bin::Add, y, net), changed)
            }
            // Unsigned division by a power of two: a shift, a mask.
            (Bin::UDiv, _, Some(k)) if k.is_power_of_two() => {
                let s = self.k(ty, bits, u64::from(k.trailing_zeros()));
                self.rewrite(i, Op::Bin(Bin::LShr, a, s), changed)
            }
            (Bin::URem, _, Some(k)) if k.is_power_of_two() => {
                let m = self.k(ty, bits, k - 1);
                self.rewrite(i, Op::Bin(Bin::And, a, m), changed)
            }
            // A shift of a shift the same way: one shift by the sum, while
            // the sum is below the width (no bit is left otherwise).
            (Bin::Shl | Bin::LShr, _, Some(s2)) => {
                let V::Inst(inner) = a else { return None };
                let Op::Bin(op1, x, s1) = self.insts[inner as usize].op else {
                    return None;
                };
                let (_, s1) = self.int_k(s1)?;
                if op1 == op && s1 + s2 < u64::from(bits) {
                    let s = self.k(ty, bits, s1 + s2);
                    return self.rewrite(i, Op::Bin(op, x, s), changed);
                }
                // Shifted back right by at least as much as left, where the
                // left shift lost no bit: one shift right by the rest.
                if op1 != Bin::Shl
                    || op != Bin::LShr
                    || bits != 32
                    || s1 == 0
                    || s1 > s2
                    || s2 >= 32
                    || self.known_u32_max(x, BOUND_DEPTH) > u32::MAX >> s1
                {
                    return None;
                }
                if s1 == s2 {
                    return Some(x);
                }
                let s = self.k(ty, bits, s2 - s1);
                self.rewrite(i, Op::Bin(Bin::LShr, x, s), changed)
            }
            (Bin::And, _, Some(m)) | (Bin::And, Some(m), _) if bits == 32 => {
                let (x, m_v) = if kb.is_some() { (a, b) } else { (b, a) };
                let m = m as u32;
                // `((y << s) >> s) & m` with no bit of `m` from `32 - s` up:
                // `y & m`.
                if let V::Inst(l) = x
                    && let Op::Bin(Bin::LShr, shl, s) = self.insts[l as usize].op
                    && let Some((32, s)) = self.int_k(s)
                    && (1..32).contains(&s)
                    && let V::Inst(shl) = shl
                    && let Op::Bin(Bin::Shl, y, s2) = self.insts[shl as usize].op
                    && self.int_k(s2) == Some((32, s))
                    && m >> (32 - s) == 0
                {
                    return self.rewrite(i, Op::Bin(Bin::And, y, m_v), changed);
                }
                // The low bits of a value that has no other.
                (m.wrapping_add(1).is_power_of_two() && self.known_u32_max(x, BOUND_DEPTH) <= m)
                    .then_some(x)
            }
            _ => None,
        }
    }

    /// [`FOLD`] of the call `i`: `dx.op` integer arithmetic on constants,
    /// and `UMin` of a value that cannot pass the other operand.
    fn fold_call(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        let name = self.funcs[*f as usize].name.as_str();
        if matches!(name, "dx.op.unary.f32" | "dx.op.binary.f32") {
            let (name, args) = (name.to_string(), args.clone());
            return self.fold_float_call(&name, &args);
        }
        let k = |v: V| self.int_k(v).filter(|k| k.0 == 32).map(|k| k.1 as u32);
        let r = match (name, &args[..]) {
            // Countbits, FirstbitLo (-1 for none), Bfrev.
            ("dx.op.unaryBits.i32", &[op, x]) => match (k(op), k(x)) {
                (Some(31), Some(x)) => Some(x.count_ones()),
                (Some(32), Some(0)) => Some(u32::MAX),
                (Some(32), Some(x)) => Some(x.trailing_zeros()),
                // The bits of `(1 << s) - 1` with `s` below 32: `s`.
                (Some(31), None)
                    if let V::Inst(m) = x
                        && let Op::Bin(Bin::Sub, sh, one) = self.insts[m as usize].op
                        && k(one) == Some(1)
                        && let V::Inst(sh) = sh
                        && let Op::Bin(Bin::Shl, one, s) = self.insts[sh as usize].op
                        && k(one) == Some(1)
                        && self.known_u32_max(s, BOUND_DEPTH) < 32 =>
                {
                    return Some(s);
                }
                _ => None,
            },
            ("dx.op.unary.i32", &[op, x]) if k(op) == Some(30) => k(x).map(u32::reverse_bits),
            // LegacyF16ToF32 reads the low 16 bits of its word: a constant word becomes those
            // bits alone, so that conversions of one half are one value.
            ("dx.op.legacyF16ToF32", &[_, x]) if let Some(w) = k(x).filter(|&w| w > 0xFFFF) => {
                let t = self.type_of(x);
                let low = self.k(t, 32, u64::from(w & 0xFFFF));
                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                    args[1] = low;
                }
                *changed = true;
                return None;
            }
            // IMax, IMin, UMax, UMin.
            ("dx.op.binary.i32", &[op, a, b]) => match (k(op), k(a), k(b)) {
                (Some(37), Some(a), Some(b)) => Some((a as i32).max(b as i32) as u32),
                (Some(38), Some(a), Some(b)) => Some((a as i32).min(b as i32) as u32),
                (Some(39), Some(a), Some(b)) => Some(a.max(b)),
                (Some(40), Some(a), Some(b)) => Some(a.min(b)),
                (Some(39), Some(0), _) => return Some(b),
                (Some(39), _, Some(0)) => return Some(a),
                (Some(39), _, _) if a == b => return Some(a),
                (Some(40), _, _) if self.int_bits(ty) == Some(32) => {
                    return self.fold_umin(i, a, b, changed);
                }
                _ => None,
            },
            // Another lane's constant is this lane's.
            ("dx.op.quadOp.i32" | "dx.op.quadReadLaneAt.i32", &[_, x, _]) => k(x),
            _ => None,
        };
        r.map(|r| self.k(ty, 32, u64::from(r)))
    }

    /// [`FOLD`] of `i`, `UMin(a, b)` of 32-bit values, not both constants:
    /// the operand the other cannot be below, or a nested constant bound
    /// made the smaller one.
    fn fold_umin(&mut self, i: u32, a: V, b: V, changed: &mut bool) -> Option<V> {
        if a == b {
            return Some(a);
        }
        let (ka, kb) = (self.int_k(a).map(|k| k.1 as u32), self.int_k(b).map(|k| k.1 as u32));
        if kb == Some(0) {
            return Some(b);
        }
        if ka == Some(0) {
            return Some(a);
        }
        if let Some(k) = kb
            && self.known_u32_max(a, BOUND_DEPTH) <= k
        {
            return Some(a);
        }
        if let Some(k) = ka
            && self.known_u32_max(b, BOUND_DEPTH) <= k
        {
            return Some(b);
        }
        // `UMin(UMin(x, k1), k2)` with `k2 < k1`: `UMin(x, k2)`.
        let inner_k = |v: V| -> Option<(V, u32)> {
            let V::Inst(j) = v else { return None };
            let Op::Call(f, args) = &self.insts[j as usize].op else {
                return None;
            };
            let &[op, x, y] = &args[..] else { return None };
            if self.funcs[*f as usize].name != "dx.op.binary.i32" || self.int_k(op) != Some((32, 40)) {
                return None;
            }
            match (self.int_k(x), self.int_k(y)) {
                (_, Some((_, k))) => Some((x, k as u32)),
                (Some((_, k)), _) => Some((y, k as u32)),
                _ => None,
            }
        };
        for (n, k, other) in [(1, kb, a), (2, ka, b)] {
            if let Some(k) = k
                && let Some((x, kc)) = inner_k(other)
                && k < kc
            {
                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                    args[n] = x;
                }
                *changed = true;
                return None;
            }
        }
        None
    }

    /// Whether a `dx.op.*` name and arguments represent a pure value-only math
    /// intrinsic safe to execute speculatively (never accesses descriptors,
    /// resources, inputs, memory, or neighbor quad lanes, and never traps on
    /// any bit pattern).
    pub(super) fn is_speculatable_pure_call(&self, name: &str, args: &[V]) -> bool {
        let base = name.split('.').next().unwrap_or(name);
        if base == "unary" {
            // Allow only pure per-lane math opcodes (6..=30); screen
            // derivatives (`DerivCoarseX/Y` = 83..=84, `DerivFineX/Y` = 85..=86)
            // read neighbor quad lanes and must not unwrap guarded operands.
            let Some(&V::Const(c)) = args.first() else {
                return false;
            };
            return matches!(
                self.consts.get(c as usize),
                Some((_, Const::Int(op))) if (6..=30).contains(op)
            );
        }
        matches!(
            base,
            "unaryBits"
                | "binary"
                | "tertiary"
                | "quaternary"
                | "isSpecialFloat"
                | "legacyF16ToF32"
                | "legacyF32ToF16"
                | "bitcastI16toF16"
                | "bitcastF16toI16"
                | "makeDouble"
                | "splitDouble"
                | "dot2AddHalf"
                | "dot2"
                | "dot3"
                | "dot4"
        )
    }

    /// What kind of instruction `i` is for merging.
    pub(super) fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    /// Whether the program holds a store to a texture or an atomic.
    fn stores_to_textures(&self) -> bool {
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            let Op::Call(f, _) = self.insts[i as usize].op else {
                return false;
            };
            let name = &self.funcs[f as usize].name;
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            name.starts_with("textureStore") || name.starts_with("atomic")
        })
    }

    /// [`FIXED`] for textures, where the program stores to none: whether `i` is a texture read
    /// with its coordinates given (no implicit derivatives) through a shader resource view.
    /// D3D12 has no view of a resource read and written in one draw or dispatch, so such a read
    /// gives the same values wherever it is made.
    fn fixed_texture_read(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        let name = &self.funcs[*f as usize].name;
        let name = name.strip_prefix("dx.op.").unwrap_or(name);
        let texture = ["textureLoad.", "sampleLevel.", "sampleGrad.", "sampleCmpLevelZero.", "textureGather."];
        texture.iter().any(|t| name.starts_with(t)) && args.get(1).is_some_and(|&h| self.is_annotated_srv(h))
    }

    /// Whether `handle` is annotated as a shader resource view (neither the UAV bit `0x1000`
    /// nor the ROV bit `0x2000` of its properties).
    fn is_annotated_srv(&self, handle: V) -> bool {
        let V::Inst(a) = handle else { return false };
        let Op::Call(f, args) = &self.insts[a as usize].op else {
            return false;
        };
        if self.funcs[*f as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = args.get(2) else {
            return false;
        };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        fields.first().and_then(|&w| self.int_k(V::Const(w))).is_some_and(|(_, kind)| kind & 0x3000 == 0)
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_MEMORY, SLOT_STRIDES].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`LOADS`] across blocks: per block, the stretch of memory it begins
    /// in. A block continues the stretch its blocks before it all end in; a
    /// loop's header (a way in not walked yet) and a block where ways from
    /// different stretches meet begin their own (the block's number). An
    /// instruction with an effect ends a stretch and begins the next (its
    /// number past the blocks').
    fn memory_regions(&self, tree: &Tree, effects: &[Effect]) -> Vec<usize> {
        let n = self.blocks.len();
        let mut entry: Vec<usize> = (0..n).collect();
        let mut exit = vec![None; n];
        for &b in &tree.order {
            if let Some((&p, rest)) = tree.preds[b].split_first()
                && let Some(region) = exit[p]
                && rest.iter().all(|&q| exit[q] == Some(region))
            {
                entry[b] = region;
            }
            let last = self.blocks[b].body.iter().rev().find(|&&i| self.class(effects, i) == Effect::Writes);
            exit[b] = Some(last.map_or(entry[b], |&i| n + i as usize));
        }
        entry
    }

    /// Whether `i` is a read of a raw buffer through a view that cannot
    /// write (a `rawBufferLoad` of a handle annotated as a raw SRV).
    fn raw_srv_load(&self, i: u32) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !self.funcs[*f as usize].name.starts_with("dx.op.rawBufferLoad.") {
            return false;
        }
        let Some(&V::Inst(h)) = args.get(1) else { return false };
        let Op::Call(annotate, a) = &self.insts[h as usize].op else {
            return false;
        };
        if self.funcs[*annotate as usize].name != "dx.op.annotateHandle" {
            return false;
        }
        let Some(&V::Const(props)) = a.get(2) else { return false };
        let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
            return false;
        };
        // Kind 11, a raw buffer, without the UAV bit.
        fields.first().is_some_and(|&k| self.int_k(V::Const(k)) == Some((32, 11)))
    }

    /// The value `v` reads where it is `waveReadLaneFirst` of it.
    fn wave_rlf_arg(&self, v: V) -> Option<V> {
        let V::Inst(id) = v else { return None };
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name.starts_with("dx.op.waveReadLaneFirst.")
            && args.first().is_some_and(|&op| self.int_k(op) == Some((32, 118)))
        {
            args.get(1).copied()
        } else {
            None
        }
    }

    /// Whether lanes that reach block `b` came to its join by the same way in (`is_u(v, block)`:
    /// `v` is the same in all of them, read there).
    fn joined_alike(&self, tree: &Tree, b: usize, incoming: &[(V, usize)], is_u: &dyn Fn(V, usize) -> bool) -> bool {
        if b == usize::MAX || b == 0 || tree.idom[b] == usize::MAX {
            return false;
        }
        // Every branch on the ways from the join's dominator (or,
        // round a loop, from its header) to each way in is on such
        // a value, or its two sides meet again before the join.
        let n_blocks = self.blocks.len();
        let mut visited = vec![false; n_blocks];
        let mut can_escape = vec![false; n_blocks];
        let mut region = Vec::new();
        let mut stack = Vec::new();
        for &(_, pred) in incoming {
            if pred >= n_blocks || tree.idom[pred] == usize::MAX {
                return false;
            }
            let stop = if dominates(&tree.idom, b, pred) { b } else { tree.idom[b] };
            for &u in &region {
                visited[u] = false;
                can_escape[u] = false;
            }
            region.clear();
            stack.clear();
            stack.push(pred);
            visited[pred] = true;
            region.push(pred);
            while let Some(x) = stack.pop() {
                if x == stop {
                    continue;
                }
                if x == 0 {
                    return false;
                }
                for &p in &tree.preds[x] {
                    if !visited[p] {
                        visited[p] = true;
                        region.push(p);
                        stack.push(p);
                    }
                }
            }
            let mut changed_esc = true;
            while changed_esc {
                changed_esc = false;
                for &u in &region {
                    if u == pred || u == stop || can_escape[u] {
                        continue;
                    }
                    let escapes = successors(self.blocks[u].term).iter().any(|&s| {
                        !visited[s]
                            || (stop == b && s == stop)
                            || (s != pred && s != stop && can_escape[s])
                    });
                    if escapes {
                        can_escape[u] = true;
                        changed_esc = true;
                    }
                }
            }
            for &x in &region {
                let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                    continue;
                };
                if is_u(c, x) {
                    continue;
                }
                if x == pred || x == stop {
                    return false;
                }
                if !visited[t]
                    || !visited[f]
                    || (stop == b && (t == stop || f == stop))
                    || can_escape[t]
                    || can_escape[f]
                {
                    return false;
                }
            }
        }
        true
    }

    /// Which values are the same in every lane of a wave that runs them,
    /// where they are read: the group's index, wave results, constant-buffer
    /// and read-only buffer reads and arithmetic of such values, and a join
    /// of such values where every branch on the ways into it is such a
    /// value. A value made in a loop that lanes can leave in different
    /// rounds (a branch out of it on a value that is not, or a loop with
    /// more than one way in) is not, read after the loop.
    fn wave_uniformity(&self) -> WaveUniformity {
        self.uniformity(false)
    }

    /// [`Self::wave_uniformity`], or with `group` the same of every thread of the group: a
    /// wave's result is then no such value, but for the first lane's read of one.
    fn uniformity(&self, group: bool) -> WaveUniformity {
        let mut uni = vec![false; self.insts.len()];
        let tree = (!self.blocks.is_empty()).then(|| self.dominator_tree());
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &p in &blk.phis {
                def_block[p as usize] = b;
            }
            for &id in &blk.body {
                def_block[id as usize] = b;
            }
        }

        struct LoopInfo {
            in_loop: Vec<bool>,
            exit_branches: Vec<(usize, V)>,
            always_divergent: bool,
        }

        let mut loops: Vec<LoopInfo> = Vec::new();
        if let Some(ref tree) = tree {
            let n = self.blocks.len();
            let mut latches_by_hdr: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
            for &u in &tree.order {
                for &h in successors(self.blocks[u].term).iter() {
                    if dominates(&tree.idom, h, u) {
                        latches_by_hdr.entry(h).or_default().push(u);
                    }
                }
            }
            for &h in &tree.order {
                let Some(latches) = latches_by_hdr.get(&h) else {
                    continue;
                };
                let mut in_loop = vec![false; n];
                in_loop[h] = true;
                let mut work = Vec::new();
                for &l in latches {
                    if !in_loop[l] {
                        in_loop[l] = true;
                        work.push(l);
                    }
                }
                while let Some(x) = work.pop() {
                    for &p in &tree.preds[x] {
                        if !in_loop[p] {
                            in_loop[p] = true;
                            work.push(p);
                        }
                    }
                }
                // The blocks of the loop that can leave it in the same round
                // (not back across its header).
                let mut can_exit = vec![false; n];
                let mut exit_work = Vec::new();
                for &b in &tree.order {
                    if !in_loop[b] {
                        continue;
                    }
                    if successors(self.blocks[b].term).iter().any(|&s| !in_loop[s]) {
                        can_exit[b] = true;
                        if b != h {
                            exit_work.push(b);
                        }
                    }
                }
                while let Some(x) = exit_work.pop() {
                    for &p in &tree.preds[x] {
                        if in_loop[p] && !can_exit[p] {
                            can_exit[p] = true;
                            if p != h {
                                exit_work.push(p);
                            }
                        }
                    }
                }
                // The blocks of the loop that can reach a branch back to its
                // header in the same round.
                let mut can_latch = vec![false; n];
                let mut latch_work = Vec::new();
                for &l in latches {
                    if !can_latch[l] {
                        can_latch[l] = true;
                        if l != h {
                            latch_work.push(l);
                        }
                    }
                }
                while let Some(x) = latch_work.pop() {
                    for &p in &tree.preds[x] {
                        if in_loop[p] && !can_latch[p] {
                            can_latch[p] = true;
                            if p != h {
                                latch_work.push(p);
                            }
                        }
                    }
                }
                let mut exit_branches = Vec::new();
                for &x in &tree.order {
                    if !in_loop[x] {
                        continue;
                    }
                    let Some(Term::CondBr(c, t, f)) = self.blocks[x].term else {
                        continue;
                    };
                    let direct_exit = !in_loop[t] || !in_loop[f];
                    let split_exit = (in_loop[t] && can_exit[t] && in_loop[f] && can_latch[f])
                        || (in_loop[f] && can_exit[f] && in_loop[t] && can_latch[t]);
                    if direct_exit || split_exit {
                        exit_branches.push((x, c));
                    }
                }
                loops.push(LoopInfo { in_loop, exit_branches, always_divergent: false });
            }

            // A cycle no block of which dominates the others (more than one
            // way in; Tarjan's strongly connected components) is left by
            // lanes in different rounds.
            let mut disc = vec![0u32; n];
            let mut low = vec![0u32; n];
            let mut on_stack = vec![false; n];
            let mut scc_stack: Vec<usize> = Vec::new();
            let mut time = 0u32;
            let mut dfs_stack: Vec<(usize, usize)> = Vec::new();
            for &start in &tree.order {
                if disc[start] != 0 {
                    continue;
                }
                time += 1;
                disc[start] = time;
                low[start] = time;
                scc_stack.push(start);
                on_stack[start] = true;
                dfs_stack.push((start, 0));
                while let Some((u, k)) = dfs_stack.last_mut() {
                    let u = *u;
                    let succs = successors(self.blocks[u].term);
                    if *k < succs.len() {
                        let v = succs[*k];
                        *k += 1;
                        if disc[v] == 0 {
                            time += 1;
                            disc[v] = time;
                            low[v] = time;
                            scc_stack.push(v);
                            on_stack[v] = true;
                            dfs_stack.push((v, 0));
                        } else if on_stack[v] && disc[v] < low[u] {
                            low[u] = disc[v];
                        }
                    } else {
                        dfs_stack.pop();
                        if let Some(&(parent, _)) = dfs_stack.last()
                            && low[u] < low[parent]
                        {
                            low[parent] = low[u];
                        }
                        if low[u] == disc[u] {
                            let mut comp = Vec::new();
                            while let Some(w) = scc_stack.pop() {
                                on_stack[w] = false;
                                comp.push(w);
                                if w == u {
                                    break;
                                }
                            }
                            if comp.len() > 1 {
                                let has_dom_header =
                                    comp.iter().any(|&h| comp.iter().all(|&b| dominates(&tree.idom, h, b)));
                                if !has_dom_header {
                                    let mut mask = vec![false; n];
                                    for b in comp {
                                        mask[b] = true;
                                    }
                                    loops.push(LoopInfo {
                                        in_loop: mask,
                                        exit_branches: Vec::new(),
                                        always_divergent: true,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        let is_u_at = |v: V, use_b: usize, uni: &[bool], loop_div_exit: &[bool]| -> bool {
            match v {
                V::Const(_) | V::Global(_) | V::Func(_) => true,
                V::Inst(src) => {
                    if !uni[src as usize] {
                        return false;
                    }
                    let def_b = def_block[src as usize];
                    if def_b == use_b || def_b == usize::MAX {
                        return true;
                    }
                    if use_b == usize::MAX {
                        return false;
                    }
                    !loops
                        .iter()
                        .enumerate()
                        .any(|(li, lp)| loop_div_exit[li] && lp.in_loop[def_b] && !lp.in_loop[use_b])
                }
            }
        };

        let op_uniform = |id: u32, use_b: usize, uni: &[bool], loop_div_exit: &[bool]| -> bool {
            let is_u = |v: V| is_u_at(v, use_b, uni, loop_div_exit);
            match &self.insts[id as usize].op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) => is_u(*a) && is_u(*b),
                Op::Cast(_, v) | Op::Extract(v, _) => is_u(*v),
                // A place in the program's own constant table, and what lies there.
                Op::Gep(_, p, index) => is_u(*p) && index.iter().all(|&v| is_u(v)),
                Op::Load(p) => self.in_constant_table(*p) && is_u(*p),
                Op::Select(c, t, f) => {
                    (is_u(*t) && is_u(*f))
                        && (is_u(*c) || !group && (self.wave_rlf_arg(*t) == Some(*f) || self.wave_rlf_arg(*f) == Some(*t)))
                }
                Op::Phi(incoming) => {
                    let Some(ref tree) = tree else {
                        return false;
                    };
                    incoming.iter().all(|&(v, pred)| is_u_at(v, pred, uni, loop_div_exit) && is_u(v))
                        && self.joined_alike(tree, use_b, incoming, &|v, at| is_u_at(v, at, uni, loop_div_exit))
                }
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    let short = name.strip_prefix("dx.op.").unwrap_or(name);
                    if group && short.starts_with("wave") {
                        short.starts_with("waveReadLaneFirst.") && args.get(1).is_some_and(|&v| is_u(v))
                    } else if short.starts_with("groupId.")
                        || short.starts_with("waveReadLaneFirst.")
                        || short.starts_with("waveActiveAllEqual.")
                        || short.starts_with("waveActiveOp.")
                        || short.starts_with("waveActiveBit.")
                        || short == "waveAnyTrue"
                        || short == "waveAllTrue"
                        || short == "waveActiveBallot"
                        || short == "createHandleFromBinding"
                    {
                        true
                    } else if short.starts_with("cbufferLoadLegacy.") {
                        args.get(1).is_some_and(|&h| is_u(h)) && args.get(2).is_some_and(|&row| is_u(row))
                    } else if short == "createHandleFromHeap" {
                        !group && args.get(3).is_some_and(|&nu| self.int_k(nu) == Some((1, 0)))
                            || args.get(1).is_some_and(|&idx| is_u(idx))
                    } else if short == "annotateHandle" {
                        args.get(1).is_some_and(|&h| is_u(h))
                    } else if short.starts_with("waveReadLaneAt.") {
                        args.get(2).is_some_and(|&lane| is_u(lane))
                    } else if short.starts_with("rawBufferLoad.") {
                        self.raw_srv_load(id)
                            && args.get(1).is_some_and(|&h| is_u(h))
                            && args.get(2).is_some_and(|&idx| is_u(idx))
                            && args.get(3).is_none_or(|&off| {
                                matches!(off, V::Const(c) if matches!(self.consts[c as usize].1, Const::Undef))
                                    || is_u(off)
                            })
                    } else if short.starts_with("unary.")
                        || short.starts_with("unaryBits.")
                        || short.starts_with("binary.")
                        || short.starts_with("tertiary.")
                        || short.starts_with("isSpecialFloat.")
                        || short.starts_with("dot")
                    {
                        args.iter().skip(1).all(|&a| is_u(a))
                    } else {
                        false
                    }
                }
                _ => false,
            }
        };

        // Not what is in no block: it may name a function that is gone.
        for id in (0..self.insts.len() as u32).filter(|&id| def_block[id as usize] != usize::MAX) {
            if matches!(
                self.insts[id as usize].op,
                Op::Bin(..)
                    | Op::Cmp(..)
                    | Op::Cast(..)
                    | Op::Extract(..)
                    | Op::Select(..)
                    | Op::Phi(..)
                    | Op::Call(..)
                    | Op::Gep(..)
                    | Op::Load(..)
            ) {
                uni[id as usize] = true;
            }
        }
        let mut loop_div_exit: Vec<bool> = loops.iter().map(|lp| lp.always_divergent).collect();
        loop {
            let mut changed = false;
            for (li, lp) in loops.iter().enumerate() {
                if !loop_div_exit[li]
                    && lp.exit_branches.iter().any(|&(xb, cond)| !is_u_at(cond, xb, &uni, &loop_div_exit))
                {
                    loop_div_exit[li] = true;
                    changed = true;
                }
            }
            for id in 0..self.insts.len() as u32 {
                if uni[id as usize] && !op_uniform(id, def_block[id as usize], &uni, &loop_div_exit) {
                    uni[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let div_exit_loops =
            loops.into_iter().zip(loop_div_exit).filter_map(|(lp, div)| div.then_some(lp.in_loop)).collect();
        WaveUniformity { uni, def_block, div_exit_loops }
    }

    /// Whether `p` points into a constant table of the program's own.
    fn in_constant_table(&self, p: V) -> bool {
        match p {
            V::Global(g) => self.globals[g as usize].init.is_some(),
            V::Inst(i) => matches!(self.insts[i as usize].op, Op::Gep(_, base, _) if self.in_constant_table(base)),
            _ => false,
        }
    }

    /// [`FOLD`]: `waveReadLaneFirst`, `waveReadLaneAt`, `waveAnyTrue` and the wave's `and`,
    /// `or`, `min` and `max` of a value the same in every lane where it is read
    /// ([`Self::wave_uniformity`]) are the value (the last four after GimzzyLarp v5's D2
    /// `WAVESPLIT` pass, `emit/bitcode/d2.rs`), and a view taken
    /// from the heap at such an index is marked uniform (`nonUniformIndex`
    /// false) unless the view is read after leaving a loop that lanes leave
    /// in different rounds. Returns whether one changed.
    fn fold_uniform_wave_reads(&mut self) -> bool {
        // The wave operation (opcode, operation-kind values) whose result is its operand
        // when that is the same in every lane.
        let same_as_operand = |m: &Self, args: &[V]| {
            let k = |a: Option<&V>| a.and_then(|&a| m.int_k(a)).map(|k| k.1);
            match k(args.first()) {
                Some(117 | 118 | 113) => true,
                Some(120) => matches!(k(args.get(2)), Some(0 | 1)),
                Some(119) => matches!(k(args.get(2)), Some(2 | 3)),
                _ => false,
            }
        };
        let wave_read = |name: &str| {
            ["dx.op.waveReadLaneFirst.", "dx.op.waveReadLaneAt.", "dx.op.waveActiveBit.", "dx.op.waveActiveOp."]
                .iter()
                .any(|p| name.starts_with(p))
                || name == "dx.op.waveAnyTrue"
        };
        if !self.funcs.iter().any(|f| wave_read(&f.name) || f.name == "dx.op.createHandleFromHeap") {
            return false;
        }
        let uni = self.wave_uniformity();
        let mut users: Vec<Vec<(usize, u32)>> = vec![Vec::new(); self.insts.len()];
        if !uni.div_exit_loops.is_empty() {
            for (b, blk) in self.blocks.iter().enumerate() {
                for &id in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            users[src as usize].push((b, id));
                        }
                    });
                }
            }
        }
        let handle_escapes_div_loop = |root_id: u32, def_b: usize| -> bool {
            if !uni.div_exit_loops.iter().any(|in_loop| in_loop[def_b]) {
                return false;
            }
            let mut work = vec![root_id];
            let mut seen = vec![root_id];
            while let Some(cur) = work.pop() {
                for &(use_b, user_id) in &users[cur as usize] {
                    if uni.div_exit_loops.iter().any(|in_loop| in_loop[def_b] && !in_loop[use_b]) {
                        return true;
                    }
                    let passes = match &self.insts[user_id as usize].op {
                        Op::Call(f, _) => self.funcs[*f as usize].name == "dx.op.annotateHandle",
                        Op::Phi(..) | Op::Select(..) => true,
                        _ => false,
                    };
                    if passes && !seen.contains(&user_id) {
                        seen.push(user_id);
                        work.push(user_id);
                    }
                }
            }
            false
        };
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut clear_nu: Vec<usize> = Vec::new();
        let mut any_repl = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            for &id in &blk.body {
                if let Op::Call(f, args) = &self.insts[id as usize].op {
                    let name = self.funcs[*f as usize].name.as_str();
                    if wave_read(name)
                        && same_as_operand(self, args)
                        && let Some(&arg) = args.get(1)
                        && uni.is_uniform_at(arg, b)
                    {
                        repl[id as usize] = Some(arg);
                        any_repl = true;
                    } else if name == "dx.op.createHandleFromHeap"
                        && let Some(&idx) = args.get(1)
                        && let Some(&nu) = args.get(3)
                        && self.int_k(nu) == Some((1, 1))
                        && uni.is_uniform_at(idx, b)
                        && !handle_escapes_div_loop(id, b)
                    {
                        clear_nu.push(id as usize);
                    }
                }
            }
        }
        if !any_repl && clear_nu.is_empty() {
            return false;
        }
        if !clear_nu.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nu {
                if let Op::Call(_, ref mut args) = self.insts[id].op {
                    args[3] = f_false;
                }
            }
        }
        if any_repl {
            for inst in &mut self.insts {
                map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            // The replaced reads have no reader left.
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        true
    }

    /// Extracts `((func_id, handle, index, elem_off), mask)` from a
    /// `dx.op.rawBufferLoad.*` (opcode 139) call with a valid constant mask `1..=15`.
    fn raw_load_info(&self, i: u32, raw_buf_load_fn: &[bool]) -> Option<((u32, V, V, V), u8)> {
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return None;
        };
        if !raw_buf_load_fn[*f as usize] || args.len() != 6 {
            return None;
        }
        if self.int_k(args[0]) != Some((32, 139)) {
            return None;
        }
        let (_, m) = self.int_k(args[4])?;
        let m = m as u8;
        if m == 0 || m > 15 {
            return None;
        }
        Some(((*f, args[1], args[2], args[3]), m))
    }

    /// Classifies handles provably safe from straddling for same-BB scalar
    /// `rawBufferLoad.i32(mask=1)` coalescing.
    fn coalesce_handle_kind(
        &self,
        h: V,
        ff: &FixedFuncs,
        heap_fn: Option<u32>,
    ) -> Option<CoalesceHandle> {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let annotated = call(h, ff.annotate)?;
        let raw_h = *annotated.get(1)?;
        if let Some(made) = call(raw_h, ff.binding) {
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            if field(2)? != u64::from(ROOT_CBV_SPACE) || field(3)? != 0 {
                return None;
            }
            let slot = field(0)?;
            if slot == u64::from(SLOT_TABLES)
                || slot == u64::from(SLOT_SHIFTS)
                || slot == u64::from(SLOT_STRIDES)
            {
                return Some(CoalesceHandle::HostTable);
            }
            if slot == u64::from(SLOT_MEMORY) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
            return None;
        }
        if let Some(made) = call(raw_h, heap_fn) {
            // Must be view heap (`sampler == false`) and raw SRV (`props0 == 11`, not UAV).
            if self.int_k(*made.get(2)?) != Some((1, 0)) {
                return None;
            }
            let V::Const(props) = *annotated.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let props0 = match self.consts[*fields.first()? as usize].1 {
                Const::Int(x) => x as u64 & 0xffff_ffff,
                _ => return None,
            };
            if props0 != 11 {
                return None;
            }
            let heap_slot = u64::from(heap_view_slot());
            let mut idx = *made.get(1)?;
            // Unwrap optional `UMin(idx, VIEW_LIMIT)` clamp emitted by `Shader::heap_handle`.
            if let V::Inst(u) = idx
                && let Op::Call(uf, uargs) = &self.insts[u as usize].op
                && let Some((a, b)) = self.umin_args(*uf, uargs)
            {
                if self.int_k(b).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = a;
                } else if self.int_k(a).is_some_and(|(_, lim)| lim >= heap_slot) {
                    idx = b;
                }
            }
            if self.int_k(idx) == Some((32, heap_slot)) {
                return Some(CoalesceHandle::AlignedGranule16);
            }
        }
        None
    }

    /// Decomposes a post-clamp byte offset into `(base, delta)` by unwrapping
    /// only `Bin::Add` with a constant and `Bin::Or` with a constant strictly
    /// below the base's provable alignment (NEVER looking through `UMin` or
    /// `Select`/`shifted` clamps).
    fn decompose_raw_offset(&self, mut v: V) -> (Option<V>, u32) {
        let mut delta = 0u32;
        for _ in 0..8 {
            if let Some((32, k)) = self.int_k(v) {
                return (None, delta.wrapping_add(k as u32));
            }
            let V::Inst(idx) = v else {
                return (Some(v), delta);
            };
            match self.insts[idx as usize].op {
                Op::Bin(Bin::Add, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        delta = delta.wrapping_add(k as u32);
                        v = a;
                    } else if let Some((32, k)) = self.int_k(a) {
                        delta = delta.wrapping_add(k as u32);
                        v = b;
                    } else {
                        return (Some(v), delta);
                    }
                }
                Op::Bin(Bin::Or, a, b) => {
                    if let Some((32, k)) = self.int_k(b) {
                        let k32 = k as u32;
                        if k32 < self.known_align(a, 12) {
                            delta = delta.wrapping_add(k32);
                            v = a;
                            continue;
                        }
                    } else if let Some((32, k)) = self.int_k(a) {
                        let k32 = k as u32;
                        if k32 < self.known_align(b, 12) {
                            delta = delta.wrapping_add(k32);
                            v = b;
                            continue;
                        }
                    }
                    return (Some(v), delta);
                }
                _ => return (Some(v), delta),
            }
        }
        (Some(v), delta)
    }

    /// [`LOADS`]: raw loads of one to three dwords (`mask = 1/3/7`, read only by
    /// `extractvalue` of the dwords they load) at adjoining offsets of the same view in one
    /// block become one load of 2 to 4 dwords (`mask = 3/7/15`) at the first one's place,
    /// with the alignment the offset is known to have. The loads may come in any order: one
    /// below the first joins where its offset is computed before the first one. Nothing that
    /// may write a view lies between them (a store call, a barrier, an output); a store to
    /// the program's own memory (LDS, a local array) writes no view. Only views that cannot
    /// end inside such a load ([`CoalesceHandle`]).
    fn coalesce_raw_loads(&mut self, effects: &[Effect]) -> bool {
        let raw_load_fn: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| matches!(f.name.as_str(), "dx.op.rawBufferLoad.i32" | "dx.op.rawBufferLoad.f32"))
            .collect();
        if !raw_load_fn.iter().any(|&x| x) {
            return false;
        }
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let n_insts = self.insts.len();
        // Per load: read other than by `extractvalue` of a data dword, and the dwords read.
        let mut unsafe_coalesce = vec![false; n_insts];
        let mut read_lanes = vec![0u8; n_insts];
        // Where an instruction is: its block, and its place in the body plus one (0: a phi).
        let mut place = vec![(usize::MAX, 0usize); n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            for &u in &blk.phis {
                place[u as usize] = (b, 0);
            }
            for (pos, &u) in blk.body.iter().enumerate() {
                place[u as usize] = (b, pos + 1);
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), k @ 0..=3) => read_lanes[*src as usize] |= 1 << k,
                    Op::Extract(V::Inst(src), _) => unsafe_coalesce[*src as usize] = true,
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            unsafe_coalesce[src as usize] = true;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                unsafe_coalesce[src as usize] = true;
            }
        }

        const COALESCE_MAX_DIST: usize = 24;

        #[derive(Clone, Copy)]
        struct Cand {
            id: u32,
            func: u32,
            pos: usize,
            handle: V,
            elem_off: V,
            off: V,
            base: Option<V>,
            delta: u32,
            /// Dwords loaded.
            width: u32,
            orig_align: u32,
            kind: CoalesceHandle,
        }

        /// A load made wider: its id, mask, alignment and offset operand.
        struct Wide {
            id: u32,
            mask: u8,
            align: u32,
            off: V,
        }

        let reached = self.reached();
        let mut widened: Vec<Wide> = Vec::new();
        // Per load taken into another: gone from its block.
        let mut gone = vec![false; n_insts];
        // Per load of a merge: the load its dwords are read from and the first of them there.
        let mut moved: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        let mut seg: Vec<Cand> = Vec::new();

        let flush_seg = |m: &Self,
                         b: usize,
                         seg: &mut Vec<Cand>,
                         widened: &mut Vec<Wide>,
                         gone: &mut [bool],
                         moved: &mut [Option<(u32, u32)>]| {
            if seg.len() < 2 {
                seg.clear();
                return;
            }
            let mut consumed = vec![false; seg.len()];
            for i in 0..seg.len() {
                if consumed[i] {
                    continue;
                }
                let c0 = seg[i];
                if c0.kind == CoalesceHandle::AlignedGranule16
                    && c0.base.is_some_and(|b| m.known_align(b, 12) < 16)
                {
                    continue;
                }
                // The loads after `c0` that read the same view from the same base.
                let near = |j: usize, consumed: &[bool]| {
                    !consumed[j]
                        && seg[j].pos - c0.pos <= COALESCE_MAX_DIST
                        && seg[j].func == c0.func
                        && seg[j].handle == c0.handle
                        && seg[j].elem_off == c0.elem_off
                        && seg[j].base == c0.base
                };
                // `total` dwords from offset `start` of the base stay inside what the view
                // surely holds.
                let fits = |start: u32, total: u32| {
                    total <= 4 && (c0.kind != CoalesceHandle::AlignedGranule16 || (start % 16) + 4 * total <= 16)
                };
                // An operand of a load after `c0` computed before `c0`.
                let before = |v: V| match v {
                    V::Inst(x) => place[x as usize].0 != b || place[x as usize].1 <= c0.pos,
                    _ => true,
                };
                let (mut start, mut total, mut off, mut align) = (c0.delta, c0.width, c0.off, c0.orig_align);
                // Upwards: the widest load that begins where the dwords so far end.
                loop {
                    let end = start.wrapping_add(4 * total);
                    let next = ((i + 1)..seg.len())
                        .filter(|&j| near(j, &consumed) && seg[j].delta == end && fits(start, total + seg[j].width))
                        .map(|j| seg[j].width)
                        .max();
                    let Some(w) = next else { break };
                    total += w;
                }
                // Downwards: the widest load that ends where they begin, its offset known
                // before `c0`.
                loop {
                    let next = ((i + 1)..seg.len())
                        .filter(|&j| {
                            near(j, &consumed)
                                && seg[j].delta.wrapping_add(4 * seg[j].width) == start
                                && fits(seg[j].delta, total + seg[j].width)
                                && before(seg[j].off)
                        })
                        .max_by_key(|&j| seg[j].width);
                    let Some(j) = next else { break };
                    start = seg[j].delta;
                    total += seg[j].width;
                    off = seg[j].off;
                    align = seg[j].orig_align;
                }
                if total == c0.width || m.known_u32_max(off, 12) > 0x7fff_ffc0 {
                    continue;
                }
                consumed[i] = true;
                moved[c0.id as usize] = Some((c0.id, c0.delta.wrapping_sub(start) / 4));
                // Every load after `c0` whose dwords are among them is read from it.
                for j in (i + 1)..seg.len() {
                    let at = seg[j].delta.wrapping_sub(start);
                    if near(j, &consumed) && at % 4 == 0 && at / 4 + seg[j].width <= total {
                        consumed[j] = true;
                        gone[seg[j].id as usize] = true;
                        moved[seg[j].id as usize] = Some((c0.id, at / 4));
                    }
                }
                let prov_align = m.known_align(off, 12).max(align);
                let align = if prov_align >= 16 {
                    16
                } else if prov_align >= 8 {
                    8
                } else {
                    4
                };
                widened.push(Wide { id: c0.id, mask: (1u8 << total) - 1, align, off });
            }
            seg.clear();
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            seg.clear();
            for (pos, &id) in blk.body.iter().enumerate() {
                if self.class(effects, id) == Effect::Writes {
                    // (a store to the program's own memory writes no view)
                    if !matches!(self.insts[id as usize].op, Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                        flush_seg(self, b, &mut seg, &mut widened, &mut gone, &mut moved);
                    }
                    continue;
                }
                if unsafe_coalesce[id as usize] {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                if !raw_load_fn[*f as usize]
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef(args[3])
                {
                    continue;
                }
                let width = match self.int_k(args[4]) {
                    Some((8, 1)) => 1,
                    Some((8, 3)) => 2,
                    Some((8, 7)) => 3,
                    _ => continue,
                };
                // Read, and only in the dwords it loads.
                let lanes = read_lanes[id as usize];
                if lanes == 0 || lanes >> width != 0 {
                    continue;
                }
                let Some(kind) = self.coalesce_handle_kind(args[1], &ff, heap_fn) else {
                    continue;
                };
                let orig_align = self.int_k(args[5]).map_or(4, |(_, a)| a as u32);
                let (base, delta) = self.decompose_raw_offset(args[2]);
                seg.push(Cand {
                    id,
                    func: *f,
                    pos,
                    handle: args[1],
                    elem_off: args[3],
                    off: args[2],
                    base,
                    delta,
                    width,
                    orig_align,
                    kind,
                });
            }
            flush_seg(self, b, &mut seg, &mut widened, &mut gone, &mut moved);
        }

        if widened.is_empty() {
            return false;
        }
        for Wide { id, mask, align, off } in widened {
            let m_val = self.i8(mask);
            let a_val = self.i32(align);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[2] = off;
                args[4] = m_val;
                args[5] = a_val;
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| !gone[id as usize]);
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &u in &blk.body {
                if let Op::Extract(V::Inst(src), k) = insts[u as usize].op
                    && let Some((target, first)) = moved[src as usize]
                {
                    insts[u as usize].op = Op::Extract(V::Inst(target), first + k);
                }
            }
        }
        true
    }

    /// Rewrites single-use `select i1 (c, a, and(a, b))` into `and(a, or(c, b))`
    /// and `select i1 (c, or(a, b), a)` into `or(a, and(c, b))` in place (2 -> 2
    /// ops, zero new allocations) when the inner `and`/`or` is in the same block
    /// and `c` dominates it, unlocking `FACTS` `learn(And/Or)` and CSE.
    fn factor_select_i1(&mut self) -> bool {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return false;
        }
        let reached = self.reached();
        let mut use_count = vec![0u32; n_insts];
        for blk in &self.blocks {
            for &id in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_count[src as usize] = use_count[src as usize].saturating_add(1);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = blk.term {
                use_count[c as usize] = use_count[c as usize].saturating_add(1);
            }
        }
        let mut def_block = vec![usize::MAX; n_insts];
        let mut def_pos = vec![0usize; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                def_block[p as usize] = b;
                def_pos[p as usize] = 0;
            }
            for (k, &id) in blk.body.iter().enumerate() {
                def_block[id as usize] = b;
                def_pos[id as usize] = k + 1;
            }
        }

        let mut mutated = vec![false; n_insts];
        let mut changed = false;

        for b in 0..self.blocks.len() {
            if !reached[b] {
                continue;
            }
            let body_len = self.blocks[b].body.len();
            for idx in 0..body_len {
                let id = self.blocks[b].body[idx];
                let ty = self.insts[id as usize].ty;
                if mutated[id as usize] || self.int_bits(ty) != Some(1) {
                    continue;
                }
                let Op::Select(c, t, f) = self.insts[id as usize].op else {
                    continue;
                };
                if self.is_undef(c)
                    || self.int_k(c).is_some()
                    || self.is_undef(t)
                    || self.is_undef(f)
                {
                    continue;
                }
                let c_doms_u = |u: u32| -> bool {
                    match c {
                        V::Inst(cid) => {
                            let cb = def_block[cid as usize];
                            if cb == usize::MAX {
                                false
                            } else if cb == b {
                                def_pos[cid as usize] < def_pos[u as usize]
                            } else {
                                true
                            }
                        }
                        _ => true,
                    }
                };

                // Pattern 1: `select(c, a, u)` where single-use `u = and(a, b)` ->
                // `u = or(c, b)`, `id = and(a, u)`.
                if let V::Inst(u) = f
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::And, x, y) = self.insts[u as usize].op
                {
                    let other = if x == t {
                        Some(y)
                    } else if y == t {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::Or, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::And, t, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                        continue;
                    }
                }

                // Pattern 2: `select(c, u, a)` where single-use `u = or(a, b)` ->
                // `u = and(c, b)`, `id = or(a, u)`.
                if let V::Inst(u) = t
                    && u != id
                    && use_count[u as usize] == 1
                    && !mutated[u as usize]
                    && def_block[u as usize] == b
                    && self.insts[u as usize].ty == ty
                    && c_doms_u(u)
                    && let Op::Bin(Bin::Or, x, y) = self.insts[u as usize].op
                {
                    let other = if x == f {
                        Some(y)
                    } else if y == f {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(other) = other
                        && !self.is_undef(other)
                    {
                        self.insts[u as usize].op = Op::Bin(Bin::And, c, other);
                        self.insts[id as usize].op = Op::Bin(Bin::Or, f, V::Inst(u));
                        mutated[u as usize] = true;
                        mutated[id as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let fixed_ctx =
            (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let fixed_textures = passes & FIXED != 0 && !self.stores_to_textures();
        // [`LOADS`] over the blocks below a read: a raw SRV read gives the
        // result of the same read above it in the same stretch of memory (no
        // instruction with an effect on any way between them). Not needed
        // where [`FIXED`] takes every buffer read.
        let regions = (passes & LOADS != 0
            && !fixed_ctx.as_ref().is_some_and(|(every, _)| *every)
            && self.funcs.iter().any(|f| f.name.starts_with("dx.op.rawBufferLoad.")))
        .then(|| self.memory_regions(&tree, &effects));
        let mut dom_reads: FxHashMap<(usize, Vec<V>), V> = FxHashMap::default();
        let mut dom_undo: Vec<(usize, Vec<V>)> = Vec::new();
        // Raw loads that read fewer dwords than one before them at the same place give its
        // dwords; not one that reads the access status (`extractvalue` 4) or is read but by
        // `extractvalue`, as the status of a wider access can differ.
        let raw_load_fn: Vec<bool> =
            self.funcs.iter().map(|f| f.name.starts_with("dx.op.rawBufferLoad.")).collect();
        let has_raw_load = raw_load_fn.iter().any(|&x| x);
        let mut narrow_unsafe = vec![false; if has_raw_load { self.insts.len() } else { 0 }];
        if has_raw_load {
            for blk in &self.blocks {
                for &u in blk.phis.iter().chain(&blk.body) {
                    match &self.insts[u as usize].op {
                        Op::Extract(V::Inst(src), lane) => {
                            if *lane >= 4 {
                                narrow_unsafe[*src as usize] = true;
                            }
                        }
                        op => for_each_operand(op, |v| {
                            if let V::Inst(src) = v {
                                narrow_unsafe[src as usize] = true;
                            }
                        }),
                    }
                }
                if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                    narrow_unsafe[src as usize] = true;
                }
            }
        }
        type RawKey = (u32, V, V, V);
        let mut known_raw: FxHashMap<RawKey, (u8, u32)> = FxHashMap::default();
        let mut known_raw_undo: Vec<(RawKey, Option<(u8, u32)>)> = Vec::new();
        let mut read_raw: FxHashMap<RawKey, (u8, u32)> = FxHashMap::default();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark, dom_mark, raw_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for (key, prev) in known_raw_undo.drain(raw_mark..).rev() {
                        match prev {
                            Some(val) => known_raw.insert(key, val),
                            None => known_raw.remove(&key),
                        };
                    }
                    for k in dom_undo.drain(dom_mark..) {
                        dom_reads.remove(&k);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            let dom_mark = dom_undo.len();
            let raw_mark = known_raw_undo.len();
            let mut region = regions.as_ref().map_or(0, |r| r[b]);
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(&repl, c, b == t, &mut facts, 32);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            read_raw.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&canonical_cmp(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify_integer(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => passes & FIXED != 0
                        && (fixed_ctx
                            .as_ref()
                            .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff))
                            || fixed_textures && self.fixed_texture_read(i)),
                    _ => false,
                };
                let raw = if has_raw_load && class == Effect::Reads {
                    self.raw_load_info(i, &raw_load_fn)
                } else {
                    None
                };
                // an earlier raw load of these dwords and more
                let wider = |loads: &FxHashMap<RawKey, (u8, u32)>| {
                    let (key, mask) = raw?;
                    let &(prev, id) = loads.get(&key)?;
                    (prev & mask == mask && (prev == mask || !narrow_unsafe[i as usize])).then_some(id)
                };
                if unchanging {
                    if let Some(id) = wider(&known_raw) {
                        repl[i as usize] = Some(V::Inst(id));
                        changed = true;
                        continue;
                    }
                    match known.get_or_insert(&self.insts, &self.types, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                    if let Some((key, mask)) = raw {
                        let prev = known_raw.get(&key).copied();
                        if prev.is_none_or(|(pm, _)| mask.count_ones() > pm.count_ones()) {
                            known_raw.insert(key, (mask, i));
                            known_raw_undo.push((key, prev));
                        }
                    }
                } else if regions.is_some() && class == Effect::Reads && self.raw_srv_load(i) {
                    let Op::Call(f, args) = &self.insts[i as usize].op else {
                        unreachable!()
                    };
                    let mut key = Vec::with_capacity(args.len() + 1);
                    key.push(V::Func(*f));
                    key.extend_from_slice(args);
                    let key = (region, key);
                    if let Some(&first) = dom_reads.get(&key) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    dom_reads.insert(key.clone(), V::Inst(i));
                    dom_undo.push(key);
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0 && matches!(class, Effect::Reads | Effect::Lanes) {
                    if let Some(id) = wider(&read_raw) {
                        repl[i as usize] = Some(V::Inst(id));
                        changed = true;
                        continue;
                    }
                    if let Lookup::Hit(first) = read.get_or_insert(&self.insts, &self.types, i) {
                        repl[i as usize] = Some(first);
                        changed = true;
                        continue;
                    }
                    if let Some((key, mask)) = raw {
                        let prev = read_raw.get(&key).copied();
                        if prev.is_none_or(|(pm, _)| mask.count_ones() > pm.count_ones()) {
                            read_raw.insert(key, (mask, i));
                        }
                    }
                }
                if class == Effect::Writes {
                    read.clear();
                    read_raw.clear();
                    region = self.blocks.len() + i as usize;
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, mut t, mut f)) = self.blocks[b].term {
                let mut c = resolve(&repl, c);
                if has_bits {
                    c = known_bit(&facts.bits, c);
                }
                // A branch on `not x` is one on `x` the other way round.
                if passes & FOLD != 0 {
                    while let Some(x) = self.is_i1_not(c) {
                        let mut x = resolve(&repl, x);
                        if has_bits {
                            x = known_bit(&facts.bits, x);
                        }
                        if x == c {
                            break;
                        }
                        c = x;
                        std::mem::swap(&mut t, &mut f);
                        changed = true;
                    }
                }
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark, dom_mark, raw_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Everything that read a replaced value reads its replacement
        // (joins read values from blocks walked after them).
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: an `i32` join whose every value is float bits (a bitcast
    /// of a float, a constant that is not a signalling NaN, undef, or
    /// another such join) and whose every reader is a bitcast to `f32` or
    /// another such join becomes an `f32` join of the floats, and those
    /// bitcasts read it instead. A join counts only where a bitcast reads
    /// it or a join it feeds. Returns whether a join changed.
    fn retype_float_phis(&mut self) -> bool {
        let (Some(i32t), Some(f32t)) = (self.ty_i32, self.ty_f32) else {
            return false;
        };
        let n = self.insts.len();
        let mut cand = vec![false; n];
        let mut first: Vec<u32> = Vec::new();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if self.insts[p as usize].ty == i32t
                    && matches!(&self.insts[p as usize].op, Op::Phi(inc) if !inc.is_empty())
                {
                    cand[p as usize] = true;
                    first.push(p);
                }
            }
        }
        if first.is_empty() {
            return false;
        }

        // Who reads each candidate: instructions, and joins (both ways).
        let mut readers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut consumers: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut inputs: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for blk in &self.blocks {
            for &p in &blk.phis {
                if let Op::Phi(inc) = &self.insts[p as usize].op {
                    for &(v, _) in inc {
                        if let V::Inst(src) = v
                            && cand[src as usize]
                        {
                            consumers.entry(src).or_default().push(p);
                            if cand[p as usize] {
                                inputs.entry(p).or_default().push(src);
                            }
                        }
                    }
                }
            }
            for &id in &blk.body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v
                        && cand[src as usize]
                    {
                        readers.entry(src).or_default().push(id);
                    }
                });
            }
        }

        let to_float = |m: &Self, u: u32, p: u32| {
            m.insts[u as usize].ty == f32t
                && matches!(m.insts[u as usize].op, Op::Cast(Cast::Bitcast, V::Inst(x)) if x == p)
        };
        for &p in &first {
            if !readers.get(&p).is_none_or(|us| us.iter().all(|&u| to_float(self, u, p))) {
                cand[p as usize] = false;
            }
        }

        // Drops candidates until every one left has only float bits coming
        // in and only candidates reading it as a join.
        let settle = |m: &Self, cand: &mut [bool]| {
            let mut work: Vec<u32> = first.iter().copied().filter(|&p| cand[p as usize]).collect();
            while let Some(p) = work.pop() {
                if !cand[p as usize] {
                    continue;
                }
                let read_ok = consumers
                    .get(&p)
                    .is_none_or(|qs| qs.iter().all(|&q| cand[q as usize]));
                let Op::Phi(inc) = &m.insts[p as usize].op else { continue };
                let ok = read_ok
                    && inc.iter().all(|&(v, _)| match v {
                        V::Inst(src) => cand[src as usize] || m.bitcast_source(v, f32t).is_some(),
                        V::Const(c) => match m.consts[c as usize].1 {
                            Const::Int(bits) => !signalling_f32(bits as u32),
                            Const::Undef => true,
                            _ => false,
                        },
                        _ => false,
                    });
                if !ok {
                    cand[p as usize] = false;
                    let near = consumers.get(&p).into_iter().chain(inputs.get(&p)).flatten();
                    work.extend(near.copied().filter(|&q| cand[q as usize]));
                }
            }
        };
        settle(self, &mut cand);

        // Only joins a bitcast reads, directly or through other joins.
        let mut read = vec![false; n];
        let mut work: Vec<u32> = Vec::new();
        for &p in &first {
            if cand[p as usize] && readers.get(&p).is_some_and(|us| !us.is_empty()) {
                read[p as usize] = true;
                work.push(p);
            }
        }
        while let Some(q) = work.pop() {
            for &src in inputs.get(&q).into_iter().flatten() {
                if cand[src as usize] && !read[src as usize] {
                    read[src as usize] = true;
                    work.push(src);
                }
            }
        }
        for &p in &first {
            cand[p as usize] &= read[p as usize];
        }
        settle(self, &mut cand);

        let chosen: Vec<u32> = first.iter().copied().filter(|&p| cand[p as usize]).collect();
        if chosen.is_empty() {
            return false;
        }
        let mut repl: Vec<Option<V>> = vec![None; n];
        for &p in &chosen {
            for &u in readers.get(&p).into_iter().flatten() {
                repl[u as usize] = Some(V::Inst(p));
            }
        }
        for &p in &chosen {
            let Op::Phi(inc) = self.insts[p as usize].op.clone() else {
                continue;
            };
            let mut next = Vec::with_capacity(inc.len());
            for (v, from) in inc {
                let v = match v {
                    V::Inst(src) if cand[src as usize] => v,
                    V::Const(c) => match self.consts[c as usize].1 {
                        Const::Int(bits) => self.f32(bits as u32),
                        _ => self.undef(f32t),
                    },
                    _ => resolve(&repl, self.bitcast_source(v, f32t).expect("float bits")),
                };
                next.push((v, from));
            }
            self.insts[p as usize] = Inst { ty: f32t, op: Op::Phi(next) };
        }
        for blk in &mut self.blocks {
            blk.body.retain(|&id| repl[id as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a block whose one way in is an unconditional branch
    /// continues the block it comes from: its joins (each of the one value
    /// on that way) give that value, and the joins after it take their
    /// values from the block it went into. Returns whether a block went.
    fn merge_linear_blocks(&mut self) -> bool {
        if self.blocks.len() < 2 {
            return false;
        }
        let reached = self.reached();
        let mut ways_in = vec![0u32; self.blocks.len()];
        for blk in &self.blocks {
            for &s in successors(blk.term).iter() {
                ways_in[s] += 1;
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            while let Some(Term::Br(to)) = self.blocks[b].term {
                let one_way = |p: &u32| match &self.insts[*p as usize].op {
                    Op::Phi(inc) => matches!(inc[..], [(_, from)] if from == b),
                    _ => false,
                };
                if to == 0
                    || to == b
                    || ways_in[to] != 1
                    || !self.blocks[to].phis.iter().all(one_way)
                {
                    break;
                }
                let next = std::mem::take(&mut self.blocks[to]);
                for p in next.phis {
                    if let Op::Phi(inc) = &self.insts[p as usize].op {
                        repl[p as usize] = Some(inc[0].0);
                    }
                }
                self.blocks[b].body.extend(next.body);
                self.blocks[b].term = next.term;
                for &s in successors(next.term).iter() {
                    for &p in &self.blocks[s].phis {
                        if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                            for x in inc.iter_mut().filter(|x| x.1 == to) {
                                x.1 = b;
                            }
                        }
                    }
                }
                changed = true;
            }
        }
        if !changed {
            return false;
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`], once the rounds are done: a branch whose two arms hold four
    /// instructions at most between them, none with an effect and none that
    /// can trap (extracts, casts, compares, selects and arithmetic but
    /// division: no call, so no wave operation, read or barrier), one of them
    /// an extract or the branch a test of a value below 0, and lead to one
    /// join: the arms run in the branching block and the join's values are
    /// selects on the branch's condition there. Both arms' values are
    /// computed and the select takes the one the branch would have reached.
    /// Returns whether one changed. (After Darner 2ddc5c8f, its pass 524288,
    /// from Vodka's `fold_simple_diamonds`.)
    fn fold_simple_diamonds(&mut self) -> bool {
        let mut any = false;
        for _ in 0..8 {
            if self.blocks.len() < 3 {
                break;
            }
            let reached = self.reached();
            let mut ways_in = vec![0usize; self.blocks.len()];
            for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
                for &to in successors(blk.term).iter() {
                    ways_in[to] += 1;
                }
            }
            let mut touched = vec![false; self.blocks.len()];
            let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
            let mut changed = false;
            for entry in 0..self.blocks.len() {
                if !reached[entry] || touched[entry] {
                    continue;
                }
                let Some(Term::CondBr(cond, t, f)) = self.blocks[entry].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let Some(Term::Br(m)) = self.blocks[t].term else {
                    continue;
                };
                let is_arm = |b: usize| {
                    b != 0
                        && b != entry
                        && b != m
                        && !touched[b]
                        && ways_in[b] == 1
                        && self.blocks[b].phis.is_empty()
                        && matches!(self.blocks[b].term, Some(Term::Br(x)) if x == m)
                };
                if m == 0 || m == entry || touched[m] || !is_arm(t) || !is_arm(f) {
                    continue;
                }
                let pure = |i: &u32| match &self.insts[*i as usize].op {
                    Op::Extract(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) => true,
                    Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
                    _ => false,
                };
                let (tb, fb) = (&self.blocks[t].body, &self.blocks[f].body);
                if tb.len() + fb.len() > 4 || !tb.iter().all(pure) || !fb.iter().all(pure) {
                    continue;
                }
                let extracts = tb.iter().chain(fb).any(|&i| matches!(self.insts[i as usize].op, Op::Extract(..)));
                let below_zero = matches!(cond, V::Inst(ci)
                    if matches!(self.insts[ci as usize].op, Op::Cmp(pred::SLT, _, zero) if self.int_k(zero) == Some((32, 0))));
                if !extracts && !below_zero {
                    continue;
                }
                // The join's values by the two arms; a value that is not a
                // number takes no select.
                let mut pairs = Vec::with_capacity(self.blocks[m].phis.len());
                let mut joins = true;
                for &p in &self.blocks[m].phis {
                    let Op::Phi(inc) = &self.insts[p as usize].op else {
                        joins = false;
                        break;
                    };
                    let by = |arm: usize| inc.iter().rfind(|&&(_, from)| from == arm).map(|&(v, _)| v);
                    let (Some(vt), Some(vf)) = (by(t), by(f)) else {
                        joins = false;
                        break;
                    };
                    let number = matches!(
                        self.types[self.insts[p as usize].ty.0 as usize],
                        TypeDef::Int(_) | TypeDef::Float | TypeDef::Double
                    );
                    if vt != vf && !number {
                        joins = false;
                        break;
                    }
                    pairs.push((p, vt, vf));
                }
                if !joins {
                    continue;
                }
                let arm_t = std::mem::take(&mut self.blocks[t]);
                self.blocks[entry].body.extend(arm_t.body);
                let arm_f = std::mem::take(&mut self.blocks[f]);
                self.blocks[entry].body.extend(arm_f.body);
                touched[t] = true;
                touched[f] = true;
                let mut left = Vec::new();
                for (p, vt, vf) in pairs {
                    let sel = if vt == vf { vt } else { self.select(entry, cond, vt, vf) };
                    let Op::Phi(inc) = &mut self.insts[p as usize].op else {
                        unreachable!("a join")
                    };
                    inc.retain(|&(_, from)| reached[from] && from != t && from != f);
                    if inc.is_empty() {
                        repl[p as usize] = Some(sel);
                    } else {
                        inc.push((sel, entry));
                        left.push(p);
                    }
                }
                self.blocks[m].phis = left;
                self.blocks[entry].term = Some(Term::Br(m));
                ways_in[m] = ways_in[m].saturating_sub(1);
                touched[entry] = true;
                touched[m] = true;
                changed = true;
            }
            if !changed {
                break;
            }
            any = true;
            if repl.iter().any(Option::is_some) {
                repl.resize(self.insts.len(), None);
                for blk in &mut self.blocks {
                    blk.phis.retain(|&p| repl[p as usize].is_none());
                    if let Some(Term::CondBr(c, t, f)) = blk.term {
                        blk.term = Some(Term::CondBr(resolve(&repl, c), t, f));
                    }
                }
                let (blocks, insts) = (&self.blocks, &mut self.insts);
                for blk in blocks {
                    for &i in blk.phis.iter().chain(&blk.body) {
                        map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
                    }
                }
            }
        }
        any
    }

    /// [`FOLD`]: `select(c1, select(c2, a, b), b)` is `select(c1 & c2, a, b)`
    /// and `select(c1, a, select(c2, a, b))` is `select(c1 | c2, a, b)`,
    /// where nothing else reads the inner select; and what both sides of a
    /// select share comes out of it, where nothing else reads one of them:
    /// two selects on one condition with one side the same
    /// (`select(c, select(d, k, a), select(d, k, b))` is
    /// `select(d, k, select(c, a, b))`), and an `and` or `or` with one
    /// operand the same (`select(c, k & a, k & b)` is `k & select(c, a, b)`).
    /// Returns whether one changed. (After Darner 2ddc5c8f, its pass
    /// 2097152, from Vodka's `simplify_select_trees`.)
    fn simplify_select_trees(&mut self) -> bool {
        let mut any = false;
        let i1t = self.int(1);
        for _ in 0..4 {
            let reached = self.reached();
            let mut uses = vec![0u32; self.insts.len()];
            for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
                for &i in blk.phis.iter().chain(&blk.body) {
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        if let V::Inst(u) = v {
                            uses[u as usize] += 1;
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                    uses[u as usize] += 1;
                }
            }
            let mut changed = false;
            for b in 0..self.blocks.len() {
                if !reached[b] || self.blocks[b].body.is_empty() {
                    continue;
                }
                let old = std::mem::take(&mut self.blocks[b].body);
                let mut body = Vec::with_capacity(old.len());
                for i in old {
                    let ty = self.insts[i as usize].ty;
                    let Op::Select(c, t, f) = self.insts[i as usize].op else {
                        body.push(i);
                        continue;
                    };
                    // One new instruction before the select (its type and
                    // what it is), and the select's own new form: which
                    // kind, with two of its operands.
                    let mut rewrite: Option<(Ty, Op, u8, V, V)> = None;
                    if let V::Inst(ti) = t
                        && uses[ti as usize] == 1
                        && let Op::Select(c2, a, b2) = self.insts[ti as usize].op
                        && b2 == f
                    {
                        rewrite = Some((i1t, Op::Bin(Bin::And, c, c2), 0, a, f));
                        uses[ti as usize] = 0;
                    } else if let V::Inst(fi) = f
                        && uses[fi as usize] == 1
                        && let Op::Select(c2, a, b2) = self.insts[fi as usize].op
                        && a == t
                    {
                        rewrite = Some((i1t, Op::Bin(Bin::Or, c, c2), 0, t, b2));
                        uses[fi as usize] = 0;
                    } else if let (V::Inst(ti), V::Inst(fi)) = (t, f)
                        && ti != fi
                        && (uses[ti as usize] == 1 || uses[fi as usize] == 1)
                    {
                        match (&self.insts[ti as usize].op, &self.insts[fi as usize].op) {
                            (&Op::Select(d1, a1, b1), &Op::Select(d2, a2, b2)) if d1 == d2 && a1 == a2 => {
                                rewrite = Some((ty, Op::Select(c, b1, b2), 1, d1, a1));
                            }
                            (&Op::Select(d1, a1, b1), &Op::Select(d2, a2, b2)) if d1 == d2 && b1 == b2 => {
                                rewrite = Some((ty, Op::Select(c, a1, a2), 2, d1, b1));
                            }
                            (&Op::Bin(op1, a1, b1), &Op::Bin(op2, a2, b2))
                                if op1 == op2 && matches!(op1, Bin::And | Bin::Or) && self.int_bits(ty).is_some() =>
                            {
                                let shared = if a1 == a2 {
                                    Some((a1, b1, b2))
                                } else if a1 == b2 {
                                    Some((a1, b1, a2))
                                } else if b1 == a2 {
                                    Some((b1, a1, b2))
                                } else if b1 == b2 {
                                    Some((b1, a1, a2))
                                } else {
                                    None
                                };
                                if let Some((k, o1, o2)) = shared {
                                    let kind = if op1 == Bin::And { 3 } else { 4 };
                                    rewrite = Some((ty, Op::Select(c, o1, o2), kind, k, k));
                                }
                            }
                            _ => {}
                        }
                        if rewrite.is_some() {
                            uses[ti as usize] -= 1;
                            uses[fi as usize] -= 1;
                        }
                    }
                    if let Some((inner_ty, inner_op, kind, x, y)) = rewrite {
                        let id = self.insts.len() as u32;
                        self.insts.push(Inst { ty: inner_ty, op: inner_op });
                        uses.push(1);
                        body.push(id);
                        let inner = V::Inst(id);
                        self.insts[i as usize].op = match kind {
                            0 => Op::Select(inner, x, y),
                            1 => Op::Select(x, y, inner),
                            2 => Op::Select(x, inner, y),
                            3 => Op::Bin(Bin::And, x, inner),
                            _ => Op::Bin(Bin::Or, x, inner),
                        };
                        changed = true;
                    }
                    body.push(i);
                }
                self.blocks[b].body = body;
            }
            if !changed {
                break;
            }
            any = true;
        }
        any
    }

    /// [`FOLD`]: a bitcast between `i32` and `f32` of a select nothing else
    /// reads, whose values are already in the other type (bitcasts from it,
    /// or constants [`Self::const_bitcasts`] allows), becomes the select of
    /// those, and the select it read goes. Returns whether one changed.
    fn bitcast_selects(&mut self) -> bool {
        let (Some(i32t), Some(f32t)) = (self.ty_i32, self.ty_f32) else {
            return false;
        };
        let mut reads = vec![0u32; self.insts.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        reads[j as usize] += 1;
                    }
                });
            }
        }
        let mut changed = false;
        for b in 0..self.blocks.len() {
            for k in 0..self.blocks[b].body.len() {
                let i = self.blocks[b].body[k];
                let to = self.insts[i as usize].ty;
                let Op::Cast(Cast::Bitcast, V::Inst(s)) = self.insts[i as usize].op else {
                    continue;
                };
                let Op::Select(c, x, y) = self.insts[s as usize].op else {
                    continue;
                };
                let from = self.insts[s as usize].ty;
                if reads[s as usize] != 1
                    || !((from == i32t && to == f32t) || (from == f32t && to == i32t))
                    || !self.free_bitcasts(x, from, to)
                    || !self.free_bitcasts(y, from, to)
                {
                    continue;
                }
                let (Some(x), Some(y)) =
                    (self.free_bitcast(x, from, to), self.free_bitcast(y, from, to))
                else {
                    continue;
                };
                self.insts[i as usize].op = Op::Select(c, x, y);
                changed = true;
            }
        }
        changed
    }

    /// The `i32` halves (low, high) of the `i64` value `v` where it is made
    /// of them without a carry: `zext lo | zext hi << 32` (or `+`), either
    /// half alone (the other zero), a half joined with a constant whose bits
    /// in that half are zero, or a constant.
    fn i64_halves(&self, v: V) -> Option<(Half, Half)> {
        let zext = |m: &Self, v: V| match v {
            V::Inst(i) => match m.insts[i as usize].op {
                Op::Cast(Cast::ZExt, x) if m.int_bits(m.type_of(x)) == Some(32) => Some(x),
                _ => None,
            },
            _ => None,
        };
        let high = |m: &Self, v: V| match v {
            V::Inst(i) => match m.insts[i as usize].op {
                Op::Bin(Bin::Shl, x, s) if m.int_k(s) == Some((64, 32)) => zext(m, x),
                _ => None,
            },
            _ => None,
        };
        if let Some((64, k)) = self.int_k(v) {
            return Some((Half::K(k as u32), Half::K((k >> 32) as u32)));
        }
        if let Some(lo) = zext(self, v) {
            return Some((Half::Val(lo), Half::K(0)));
        }
        if let Some(hi) = high(self, v) {
            return Some((Half::K(0), Half::Val(hi)));
        }
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Or | Bin::Add, x, y) = self.insts[i as usize].op else {
            return None;
        };
        let ordered = |a: V, b: V| {
            if let (Some(lo), Some(hi)) = (zext(self, a), high(self, b)) {
                return Some((Half::Val(lo), Half::Val(hi)));
            }
            match (zext(self, a), high(self, a), self.int_k(b)) {
                (_, Some(hi), Some((64, k))) if k >> 32 == 0 => Some((Half::K(k as u32), Half::Val(hi))),
                (Some(lo), _, Some((64, k))) if k & 0xffff_ffff == 0 => Some((Half::Val(lo), Half::K((k >> 32) as u32))),
                _ => None,
            }
        };
        ordered(x, y).or_else(|| ordered(y, x))
    }

    /// [`FOLD`]: an `i64` equality (or inequality) of two values made of
    /// `i32` halves ([`Self::i64_halves`]) compares the halves: both equal
    /// (either different), or the one half where the other is the same
    /// value. Returns whether one changed.
    fn split_i64_pairs(&mut self) -> bool {
        let reached = self.reached();
        let mut changed = false;
        for b in (0..self.blocks.len()).filter(|&b| reached[b]) {
            if !self.blocks[b].body.iter().any(|&i| {
                matches!(self.insts[i as usize].op, Op::Cmp(pred::EQ | pred::NE, a, _) if self.int_bits(self.type_of(a)) == Some(64))
            }) {
                continue;
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut next = Vec::with_capacity(body.len());
            for i in body {
                if let Op::Cmp(p @ (pred::EQ | pred::NE), a, c) = self.insts[i as usize].op
                    && self.int_bits(self.type_of(a)) == Some(64)
                    && (self.int_k(a).is_none() || self.int_k(c).is_none())
                    && let Some(h1) = self.i64_halves(a)
                    && let Some(h2) = self.i64_halves(c)
                {
                    let mut value = |h: Half| match h {
                        Half::Val(v) => v,
                        Half::K(k) => self.i32(k),
                    };
                    let (lo1, hi1, lo2, hi2) = (value(h1.0), value(h1.1), value(h2.0), value(h2.1));
                    let ty = self.insts[i as usize].ty;
                    if hi1 == hi2 {
                        self.insts[i as usize].op = Op::Cmp(p, lo1, lo2);
                    } else if lo1 == lo2 {
                        self.insts[i as usize].op = Op::Cmp(p, hi1, hi2);
                    } else {
                        let lo = self.insts.len() as u32;
                        self.insts.push(Inst { ty, op: Op::Cmp(p, lo1, lo2) });
                        let hi = self.insts.len() as u32;
                        self.insts.push(Inst { ty, op: Op::Cmp(p, hi1, hi2) });
                        let both = if p == pred::EQ { Bin::And } else { Bin::Or };
                        self.insts[i as usize].op = Op::Bin(both, V::Inst(lo), V::Inst(hi));
                        next.extend([lo, hi]);
                    }
                    changed = true;
                }
                next.push(i);
            }
            self.blocks[b].body = next;
        }
        changed
    }

    /// [`FOLD`]: what one side of a select reads alone, through
    /// instructions that one reader each has, that have no effect and cannot
    /// trap (no division), counts only where the select's condition picks
    /// that side; a select on the same condition among them gives that
    /// side's operand there. Returns whether an instruction changed.
    fn narrow_guarded_selects(&mut self) -> bool {
        let reached = self.reached();
        let mut conds: FxHashMap<V, u32> = FxHashMap::default();
        let mut shared = false;
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in &blk.body {
                if let Op::Select(c, _, _) = self.insts[i as usize].op {
                    let n = conds.entry(c).or_insert(0);
                    *n += 1;
                    shared |= *n == 2;
                }
            }
        }
        if !shared {
            return false;
        }
        let effects = self.effects();
        let mut uses = vec![0u32; self.insts.len()];
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), _, _)) = blk.term {
                uses[u as usize] += 1;
            }
        }
        let passes_through = |insts: &[Inst], i: u32| match insts[i as usize].op {
            Op::Bin(op, ..) => !matches!(op, Bin::SDiv | Bin::UDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
            Op::Call(f, _) => effects[f as usize] == Effect::Pure,
            _ => false,
        };
        // An instruction no one reads any more no longer reads its operands.
        let drop_dead = |dead: &mut Vec<u32>, uses: &mut [u32], insts: &[Inst]| {
            while let Some(d) = dead.pop() {
                let pure = match &insts[d as usize].op {
                    Op::Call(f, _) => effects[*f as usize] == Effect::Pure,
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => false,
                    _ => true,
                };
                if !pure {
                    continue;
                }
                for_each_operand(&insts[d as usize].op, |v| {
                    if let V::Inst(o) = v
                        && uses[o as usize] > 0
                    {
                        uses[o as usize] -= 1;
                        if uses[o as usize] == 0 {
                            dead.push(o);
                        }
                    }
                });
            }
        };
        let mut changed = false;
        let mut dead = Vec::new();
        let mut seen = vec![0u32; self.insts.len()];
        let mut stamp = 0u32;
        let mut stack: Vec<(V, bool)> = Vec::new();
        for b in (0..self.blocks.len()).rev().filter(|&b| reached[b]) {
            for k in (0..self.blocks[b].body.len()).rev() {
                let s = self.blocks[b].body[k];
                // Nothing reads it any more: the one read left of what it read is another's.
                if uses[s as usize] == 0 {
                    continue;
                }
                let Op::Select(cond, t, f) = self.insts[s as usize].op else {
                    continue;
                };
                if conds.get(&cond).copied().unwrap_or(0) < 2 {
                    continue;
                }
                stamp += 1;
                stack.clear();
                stack.push((t, true));
                stack.push((f, false));
                while let Some((v, side)) = stack.pop() {
                    let V::Inst(u) = v else { continue };
                    if uses[u as usize] != 1 || seen[u as usize] == stamp || !passes_through(&self.insts, u) {
                        continue;
                    }
                    seen[u as usize] = stamp;
                    // The operand a select on `cond` gives on this side.
                    let picked = |insts: &[Inst], x: V| match x {
                        V::Inst(j) => match insts[j as usize].op {
                            Op::Select(c2, t2, f2) if c2 == cond => {
                                let p = if side { t2 } else { f2 };
                                (p != x).then_some((j, p))
                            }
                            _ => None,
                        },
                        _ => None,
                    };
                    let mut op = self.insts[u as usize].op.clone();
                    let mut narrowed = false;
                    map_operands(&mut op, |x| {
                        let Some((j, p)) = picked(&self.insts, x) else {
                            if matches!(x, V::Inst(_)) {
                                stack.push((x, side));
                            }
                            return x;
                        };
                        if uses[j as usize] > 0 {
                            uses[j as usize] -= 1;
                            if uses[j as usize] == 0 {
                                dead.push(j);
                            }
                        }
                        if let V::Inst(n) = p {
                            uses[n as usize] += 1;
                            stack.push((p, side));
                        }
                        drop_dead(&mut dead, &mut uses, &self.insts);
                        narrowed = true;
                        p
                    });
                    if narrowed {
                        self.insts[u as usize].op = op;
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether `p` points, through `getelementptr`s, into a variable of the
    /// thread's own or of the group's shared memory (no view reads it).
    fn private_or_shared(&self, mut p: V) -> bool {
        loop {
            match p {
                V::Global(g) => {
                    let g = &self.globals[g as usize];
                    return g.init.is_none() && matches!(g.space, 0 | 3);
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return false,
                },
                _ => return false,
            }
        }
    }

    /// [`HOIST`]: a read of one of the host's own tables ([`Self::fixed_read`], not `every`)
    /// in a loop, in a block every way out of the loop passes, whose operands are made
    /// outside the loop or from instructions without an effect that can move too
    /// ([`Self::movable`]), moves with those to the end of the one block the loop is entered
    /// from. That block must end in a plain branch to the loop's header, so everything
    /// moved runs exactly when the loop is entered; the read ran at least once in every run
    /// of the loop that ends, and the tables do not change, so it gives the same value
    /// there. Innermost loops first: a read invariant in an outer loop too moves again.
    /// Whether anything moved. (From Kelvaroq, `emit/bitcode/opt.rs` `hoist`.)
    ///
    /// So does a read of the title's buffers and textures that gives the same value in every
    /// turn: one the program cannot change ([`FIXED`]'s), or one through a read-only view in a
    /// loop that writes nothing and meets no barrier. The driver's compiler moves arithmetic
    /// out of a loop but no such read: on an RTX 5080 (621.40) a loop of 200 turns round one
    /// took 219 us with it inside and 79 us with it before. Not out of a loop of
    /// [`MEGA_LOOP`] instructions or more, where what is held across it costs registers.
    fn hoist(&mut self) -> bool {
        use std::collections::HashSet;
        if self.blocks.is_empty() {
            return false;
        }
        let effects = self.effects();
        let ff = self.fixed_funcs();
        let (every, no_texture_stores) = (!self.stores_to_buffers(), !self.stores_to_textures());
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let mut block_of = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                block_of[i as usize] = b;
            }
        }
        // The blocks of each loop, by header.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &h in &tree.order {
            let latches: Vec<usize> =
                tree.preds[h].iter().copied().filter(|&p| dominates(&tree.idom, h, p)).collect();
            if latches.is_empty() {
                continue;
            }
            let mut inside = vec![false; n];
            inside[h] = true;
            let mut stack = latches;
            while let Some(x) = stack.pop() {
                if !inside[x] {
                    inside[x] = true;
                    stack.extend(tree.preds[x].iter().copied());
                }
            }
            loops.push((h, inside));
        }
        loops.sort_by_key(|(h, inside)| (inside.iter().filter(|&&x| x).count(), *h));
        let mut moved = false;
        for (h, inside) in &loops {
            let h = *h;
            // One way in, from a block that goes nowhere else.
            let mut outside = tree.preds[h].iter().copied().filter(|&p| !inside[p]);
            let (Some(pre), None) = (outside.next(), outside.next()) else {
                continue;
            };
            if !matches!(self.blocks[pre].term, Some(Term::Br(to)) if to == h) {
                continue;
            }
            // The blocks the loop is left from (a return or the like counts).
            let exits: Vec<usize> = tree
                .order
                .iter()
                .copied()
                .filter(|&x| inside[x])
                .filter(|&x| {
                    let term = self.blocks[x].term;
                    !matches!(term, Some(Term::Br(_) | Term::CondBr(..)))
                        || successors(term).iter().any(|&s| !inside[s])
                })
                .collect();
            if exits.is_empty() {
                continue;
            }
            let blocks: Vec<usize> = tree.order.iter().copied().filter(|&b| inside[b]).collect();
            let size: usize = blocks.iter().map(|&b| self.blocks[b].body.len()).sum();
            let quiet = !blocks.iter().flat_map(|&b| &self.blocks[b].body).any(|&i| self.class(&effects, i) == Effect::Writes);
            let same_each_turn = |i: u32| {
                self.fixed_read(i, every, &ff)
                    || no_texture_stores && self.fixed_texture_read(i)
                    || quiet && (self.raw_srv_load(i) || self.fixed_texture_read(i))
            };
            let reads: Vec<u32> = blocks
                .iter()
                .filter(|&&b| exits.iter().all(|&x| dominates(&tree.idom, b, x)))
                .flat_map(|&b| self.blocks[b].body.iter().copied())
                .filter(|&i| {
                    self.class(&effects, i) == Effect::Reads
                        && (self.fixed_read(i, false, &ff) || size < MEGA_LOOP && same_each_turn(i))
                })
                .collect();
            if reads.is_empty() {
                continue;
            }
            // What the reads are made from, inside the loop.
            let mut feeds: HashSet<u32> = HashSet::new();
            let mut stack: Vec<u32> = reads.clone();
            while let Some(i) = stack.pop() {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v
                        && block_of[j as usize] != usize::MAX
                        && inside[block_of[j as usize]]
                        && self.movable(&effects, j)
                        && feeds.insert(j)
                    {
                        stack.push(j);
                    }
                });
            }
            let reads: HashSet<u32> = reads.into_iter().collect();
            // What has moved out, and with it what is made of it alone.
            let mut out: HashSet<u32> = HashSet::new();
            loop {
                let mut again = false;
                for &b in &blocks {
                    let body = std::mem::take(&mut self.blocks[b].body);
                    let mut kept = Vec::with_capacity(body.len());
                    for i in body {
                        let (mut invariant, mut made_from_out) = (true, false);
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(j) = v {
                                let at = block_of[j as usize];
                                invariant &= at == usize::MAX || !inside[at];
                                made_from_out |= out.contains(&j);
                            }
                        });
                        let goes = invariant
                            && (reads.contains(&i)
                                || self.movable(&effects, i) && (feeds.contains(&i) || made_from_out));
                        if goes {
                            self.blocks[pre].body.push(i);
                            block_of[i as usize] = pre;
                            out.insert(i);
                            again = true;
                        } else {
                            kept.push(i);
                        }
                    }
                    self.blocks[b].body = kept;
                }
                if !again {
                    break;
                }
                moved = true;
            }
        }
        moved
    }

    /// [`Self::hoist`]: whether `i` may run where it did not (it has no effect and cannot
    /// trap) and is of the kinds a table read is made from or made into.
    fn movable(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                effects[*f as usize] == Effect::Pure
                    && matches!(
                        self.funcs[*f as usize].name.as_str(),
                        "dx.op.binary.i32"
                            | "dx.op.tertiary.i32"
                            | "dx.op.binary.f32"
                            | "dx.op.tertiary.f32"
                            | "dx.op.cbufferLoadLegacy.i32"
                            | "dx.op.cbufferLoadLegacy.f32"
                            | "dx.op.createHandleFromHeap"
                            | "dx.op.createHandleFromBinding"
                            | "dx.op.annotateHandle"
                    )
            }
            _ => false,
        }
    }

    /// The blocks of each loop, one set per header (a block a branch back to it dominates).
    fn loops(&self, tree: &Tree) -> Vec<(usize, Vec<bool>)> {
        let n = self.blocks.len();
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut blocks = vec![false; n];
                        blocks[h] = true;
                        loops.push((h, blocks));
                        loops.len() - 1
                    }
                };
                let mut stack = vec![b];
                while let Some(x) = stack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        stack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        loops
    }

    /// Per function: a quad, derivative or wave operation (one that reads
    /// other lanes' values, or depends on the lanes running it).
    fn quad_funcs(&self) -> Vec<bool> {
        self.funcs
            .iter()
            .map(|func| {
                let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                let base = name.split('.').next().unwrap_or(name);
                matches!(base, "sample" | "sampleBias" | "sampleCmp" | "calculateLOD" | "checkAccessFullyMapped")
                    || ["deriv", "quad", "wave"].iter().any(|p| name.starts_with(p))
            })
            .collect()
    }

    /// [`LOADS`], last: a constant buffer's read is done again in each other
    /// block that reads its fields, before the first reader there, and those
    /// readers take the new fields; so is arithmetic made of such fields
    /// alone (and constants), which cannot trap (no division), done again
    /// after them. The values then live only in their own block, and the
    /// read's handle and address live in their place: it is done for a read
    /// whose fields (or values made of them) a loop it is not in reads,
    /// where at least two more of them than address operands are read in
    /// other blocks. A value made of several reads is made again where each
    /// of them is. The read's operands are those of the first read where the
    /// new one runs (they dominate it). Not for a reader that is a quad,
    /// derivative or wave operation (it reads the value of lanes that may
    /// not run its block), a join or a branch. The driver keeps such values
    /// in registers from the read to the last reader.
    ///
    /// Not a raw buffer's read, though one that nothing changes gives the
    /// same value too: that is a trip to memory and its instructions each
    /// time. Done again, such reads made the terrain's mesh programs
    /// (a6a6702e5c2a8ba9, df4b2c7798c14c90) 1.7 times their size.
    fn reload_at_readers(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let loops = self.loops(&tree);
        let quad = self.quad_funcs();
        let effects = self.effects();
        let cbuffer: Vec<bool> =
            self.funcs.iter().map(|f| f.name.starts_with("dx.op.cbufferLoadLegacy.")).collect();
        let math: Vec<bool> = self
            .funcs
            .iter()
            .enumerate()
            .map(|(f, func)| {
                effects[f] == Effect::Pure
                    && ["dx.op.unary.", "dx.op.binary.", "dx.op.tertiary."].iter().any(|p| func.name.starts_with(p))
            })
            .collect();
        let mut home = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
            }
        }
        // Per value made of such reads alone: the reads.
        let mut made_of: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let reads = match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(c), _) => match self.insts[*c as usize].op {
                        Op::Call(f, _)
                            if home[*c as usize] != usize::MAX
                                && cbuffer[f as usize] =>
                        {
                            Some(vec![*c])
                        }
                        _ => None,
                    },
                    op @ (Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Call(..)) => {
                        let cheap = match op {
                            Op::Bin(o, ..) => !matches!(o, Bin::UDiv | Bin::SDiv | Bin::URem),
                            Op::Call(f, _) => math[*f as usize],
                            _ => true,
                        };
                        let mut reads = Vec::new();
                        let mut alone = cheap;
                        for_each_operand(op, |v| match v {
                            V::Inst(j) => match made_of.get(&j) {
                                Some(r) => reads.extend_from_slice(r),
                                None => alone = false,
                            },
                            V::Const(_) => {}
                            _ => alone = false,
                        });
                        reads.sort_unstable();
                        reads.dedup();
                        (alone && !reads.is_empty()).then_some(reads)
                    }
                    _ => None,
                };
                if let Some(reads) = reads {
                    made_of.insert(i, reads);
                }
            }
        }
        if made_of.is_empty() {
            return false;
        }
        // The readers in other blocks: (block, value, reader).
        let mut uses: Vec<(usize, u32, u32)> = Vec::new();
        for &b in &tree.order {
            for &u in &self.blocks[b].body {
                if matches!(self.insts[u as usize].op, Op::Call(f, _) if quad[f as usize]) {
                    continue;
                }
                for_each_operand(&self.insts[u as usize].op, |v| {
                    if let V::Inst(e) = v
                        && made_of.contains_key(&e)
                        && home[e as usize] != b
                    {
                        uses.push((b, e, u));
                    }
                });
            }
        }
        // Per read: whether a loop it is not in reads its values, and how many are read elsewhere.
        let mut per_read: FxHashMap<u32, (bool, Vec<u32>)> = FxHashMap::default();
        for &(b, e, _) in &uses {
            let crosses = loops.iter().any(|l| l.1[b] && !l.1[home[e as usize]]);
            for &c in &made_of[&e] {
                let r = per_read.entry(c).or_default();
                r.0 |= crosses;
                if !r.1.contains(&e) {
                    r.1.push(e);
                }
            }
        }
        let again: Vec<u32> = per_read
            .iter()
            .filter(|(c, (crosses, values))| {
                let Op::Call(_, args) = &self.insts[**c as usize].op else { return false };
                let address = args.iter().skip(2).filter(|a| matches!(a, V::Inst(_))).count();
                *crosses && values.len() >= address + 2
            })
            .map(|(c, _)| *c)
            .collect();
        uses.retain(|(_, e, _)| made_of[e].iter().all(|c| again.contains(c)));
        if uses.is_empty() {
            return false;
        }
        uses.sort_by_key(|u| u.0);
        for group in uses.chunk_by(|a, b| a.0 == b.0) {
            let b = group[0].0;
            let mut memo: FxHashMap<u32, u32> = FxHashMap::default();
            let mut new = Vec::new();
            for &(_, e, _) in group {
                self.make_again(e, &made_of, &mut memo, &mut new);
            }
            // Each new instruction goes before the first that reads it, in the block's order: what
            // it is made of before it (`new` holds them in that order).
            let body = std::mem::take(&mut self.blocks[b].body);
            let place: FxHashMap<u32, usize> = body.iter().enumerate().map(|(p, &x)| (x, p)).collect();
            let mut need: FxHashMap<u32, usize> = FxHashMap::default();
            for &(_, e, u) in group {
                let at = need.entry(memo[&e]).or_insert(usize::MAX);
                *at = (*at).min(place[&u]);
            }
            for &n in new.iter().rev() {
                let at = need[&n];
                for_each_operand(&self.insts[n as usize].op, |v| {
                    if let V::Inst(j) = v
                        && new.contains(&j)
                    {
                        let x = need.entry(j).or_insert(usize::MAX);
                        *x = (*x).min(at);
                    }
                });
            }
            for &(_, _, u) in group {
                map_operands(&mut self.insts[u as usize].op, |v| match v {
                    V::Inst(e) => V::Inst(memo.get(&e).copied().unwrap_or(e)),
                    v => v,
                });
            }
            let mut out = Vec::with_capacity(body.len() + new.len());
            let mut by_place = new;
            by_place.sort_by_key(|n| need[n]);
            let mut next = by_place.iter().peekable();
            for (p, &x) in body.iter().enumerate() {
                while let Some(&&n) = next.peek()
                    && need[&n] == p
                {
                    out.push(n);
                    next.next();
                }
                out.push(x);
            }
            self.blocks[b].body = out;
        }
        true
    }

    /// [`Self::reload_at_readers`]: a new instruction for value `v`, made of reads alone, and for what it is made
    /// of (`memo`: those made already), in `new` in their order.
    fn make_again(&mut self, v: u32, made_of: &FxHashMap<u32, Vec<u32>>, memo: &mut FxHashMap<u32, u32>, new: &mut Vec<u32>) -> u32 {
        if let Some(&n) = memo.get(&v) {
            return n;
        }
        let mut inst = self.insts[v as usize].clone();
        if made_of.contains_key(&v) {
            let mut parts = Vec::new();
            for_each_operand(&inst.op, |x| {
                if let V::Inst(j) = x {
                    parts.push(j);
                }
            });
            for j in parts {
                self.make_again(j, made_of, memo, new);
            }
            map_operands(&mut inst.op, |x| match x {
                V::Inst(j) => V::Inst(memo[&j]),
                x => x,
            });
        }
        let n = self.insts.len() as u32;
        self.insts.push(inst);
        new.push(n);
        memo.insert(v, n);
        n
    }

    /// [`LOADS`]: reads of constant buffers, stage inputs and view sizes,
    /// system values of constant arguments, and reads of buffers and images
    /// (`rawBufferLoad`, `bufferLoad`, `textureLoad`, `sampleLevel`,
    /// `textureGather`), with the casts and fields taken of them, move down
    /// into the block below theirs that every reader lies in or below,
    /// before the first reader there. Never into a loop they were not in;
    /// not where a quad, derivative or wave operation reads them, directly
    /// or through others (a lane that does not run the block would not have
    /// the value); a read of memory not where a write (a store, atomic,
    /// barrier or other call with an effect, but for outputs, a fence of
    /// shared memory alone, and stores to the thread's or group's own
    /// memory) lies after it in its block, before the reader in the block
    /// it goes to, or in a block on a way between.
    fn sink(&mut self) {
        /// Where a value is read: by an instruction, or at the end of a
        /// block (a join's value from it, its branch's condition).
        #[derive(Clone, Copy)]
        enum Reader {
            Inst(u32),
            End(usize),
        }
        if self.blocks.is_empty() {
            return;
        }
        let effects = self.effects();
        let tree = self.dominator_tree();
        let n = self.blocks.len();
        let loops = self.loops(&tree);
        let mut depth = vec![0usize; n];
        for &b in &tree.order[1..] {
            depth[b] = depth[tree.idom[b]] + 1;
        }
        // Per function: moved, a read of memory, a system value, a quad,
        // derivative or wave operation.
        let mut moved = vec![false; self.funcs.len()];
        let mut reads = vec![false; self.funcs.len()];
        let mut sysval = vec![false; self.funcs.len()];
        let quad = self.quad_funcs();
        for (f, func) in self.funcs.iter().enumerate() {
            let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
            let base = name.split('.').next().unwrap_or(name);
            match effects[f] {
                Effect::Pure if matches!(base, "cbufferLoadLegacy" | "getDimensions" | "loadInput") => {
                    moved[f] = true;
                }
                Effect::Pure
                    if matches!(
                        base,
                        "threadId"
                            | "threadIdInGroup"
                            | "groupId"
                            | "flattenedThreadIdInGroup"
                            | "coverage"
                            | "sampleIndex"
                            | "isFrontFace"
                    ) =>
                {
                    moved[f] = true;
                    sysval[f] = true;
                }
                Effect::Reads
                    if ["rawBufferLoad", "bufferLoad", "textureLoad", "sampleLevel", "textureGather"]
                        .iter()
                        .any(|r| name.starts_with(r)) =>
                {
                    moved[f] = true;
                    reads[f] = true;
                }
                _ => {}
            }
        }
        let output = |f: usize| {
            let name = self.funcs[f].name.strip_prefix("dx.op.").unwrap_or(&self.funcs[f].name);
            [
                "storeOutput",
                "storePatchConstant",
                "storeVertexOutput",
                "storePrimitiveOutput",
                "emitIndices",
                "setMeshOutputCounts",
            ]
            .iter()
            .any(|o| name.starts_with(o))
        };
        let mut is_write = vec![false; self.insts.len()];
        let mut has_write = vec![false; n];
        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                let write = match &self.insts[i as usize].op {
                    Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => !self.private_or_shared(*p),
                    Op::Call(f, args) => {
                        effects[*f as usize] == Effect::Writes
                            && !output(*f as usize)
                            && !(self.funcs[*f as usize].name == "dx.op.barrier"
                                && matches!(args[..], [op, mode] if self.int_k(op).is_some_and(|k| k.1 == 80)
                                    && self.int_k(mode).is_some_and(|k| k.1 == 8)))
                    }
                    _ => false,
                };
                is_write[i as usize] = write;
                has_write[b] |= write;
            }
        }
        let movable = |op: &Op| match op {
            Op::Cast(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                moved[*f as usize] && (!sysval[*f as usize] || args.iter().all(|&a| matches!(a, V::Const(_))))
            }
            _ => false,
        };
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut readers: Vec<Vec<Reader>> = vec![Vec::new(); self.insts.len()];
        // Read on a way in from a block the entry does not reach: stays.
        let mut pinned = vec![false; self.insts.len()];
        let mut feeds_quad = vec![false; self.insts.len()];
        let mut work = Vec::new();
        for &b in &tree.order {
            let blk = &self.blocks[b];
            for &i in blk.phis.iter().chain(&blk.body) {
                home[i as usize] = b;
                if let Op::Call(f, _) = self.insts[i as usize].op
                    && quad[f as usize]
                {
                    feeds_quad[i as usize] = true;
                    work.push(i);
                }
            }
            for &i in &blk.phis {
                if let Op::Phi(inc) = &self.insts[i as usize].op {
                    for &(v, from) in inc {
                        if let V::Inst(j) = v {
                            readers[j as usize].push(Reader::End(from));
                            pinned[j as usize] |= tree.idom[from] == usize::MAX;
                        }
                    }
                }
            }
            for &i in &blk.body {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(Reader::Inst(i));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = blk.term {
                readers[j as usize].push(Reader::End(b));
            }
        }
        while let Some(u) = work.pop() {
            for_each_operand(&self.insts[u as usize].op, |v| {
                if let V::Inst(j) = v
                    && !feeds_quad[j as usize]
                {
                    feeds_quad[j as usize] = true;
                    work.push(j);
                }
            });
        }
        let common = |mut a: usize, mut b: usize| {
            while depth[a] > depth[b] {
                a = tree.idom[a];
            }
            while depth[b] > depth[a] {
                b = tree.idom[b];
            }
            while a != b {
                a = tree.idom[a];
                b = tree.idom[b];
            }
            a
        };
        let mut seen = vec![0u32; n];
        let mut mark = 0u32;
        let mut stack = Vec::new();
        // Readers before what they read: a value goes after its readers did.
        for &b in tree.order.iter().rev() {
            for i in self.blocks[b].body.clone().into_iter().rev() {
                if !movable(&self.insts[i as usize].op)
                    || readers[i as usize].is_empty()
                    || pinned[i as usize]
                    || feeds_quad[i as usize]
                {
                    continue;
                }
                let at = |r: &Reader| match *r {
                    Reader::Inst(u) => home[u as usize],
                    Reader::End(e) => e,
                };
                let rs = &readers[i as usize];
                let mut to = rs[1..].iter().fold(at(&rs[0]), |t, r| common(t, at(r)));
                while loops.iter().any(|l| l.1[to] && !l.1[b]) {
                    to = tree.idom[to];
                }
                if to == b {
                    continue;
                }
                let Some(cur) = self.blocks[b].body.iter().position(|&x| x == i) else {
                    continue;
                };
                let pos = rs
                    .iter()
                    .filter_map(|r| match *r {
                        Reader::Inst(u) if home[u as usize] == to => {
                            self.blocks[to].body.iter().position(|&x| x == u)
                        }
                        _ => None,
                    })
                    .min()
                    .unwrap_or(self.blocks[to].body.len());
                if matches!(self.insts[i as usize].op, Op::Call(f, _) if reads[f as usize]) {
                    if self.blocks[b].body[cur + 1..].iter().any(|&x| is_write[x as usize])
                        || self.blocks[to].body[..pos].iter().any(|&x| is_write[x as usize])
                    {
                        continue;
                    }
                    // The blocks on a way from `b` to `to`.
                    if !tree.preds[to].iter().all(|&p| p == b) {
                        mark += 1;
                        seen[b] = mark;
                        seen[to] = mark;
                        stack.clear();
                        stack.extend(tree.preds[to].iter().copied());
                        let mut blocked = false;
                        while let Some(u) = stack.pop() {
                            if seen[u] == mark {
                                continue;
                            }
                            seen[u] = mark;
                            if has_write[u] {
                                blocked = true;
                                break;
                            }
                            stack.extend(tree.preds[u].iter().copied());
                        }
                        if blocked {
                            continue;
                        }
                    }
                }
                self.blocks[b].body.remove(cur);
                self.blocks[to].body.insert(pos, i);
                home[i as usize] = to;
            }
        }
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    pub(super) fn drop_dead(&mut self) {
        self.drop_dead_insts();
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// The instructions of [`Self::drop_dead`] alone: the functions and tables stay as they
    /// are, so instructions left out of every block keep naming theirs (for passes that
    /// still go round).
    fn drop_dead_insts(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let live = self.alive(&effects, &reached);
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
    }

    /// Per instruction, whether [`Self::drop_dead`] keeps it.
    fn alive(&self, effects: &[Effect], reached: &[bool]) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let low16 = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Half | TypeDef::Int(16));
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
            }
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // bit; the second: the component type and count.
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            if *f != target {
                return None;
            }
            let V::Const(props) = *args.get(2)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            match (
                &self.consts[fields[0] as usize].1,
                &self.consts[fields[1] as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.native_low_precision |= low16(inst.ty);
                for_each_operand(&inst.op, |v| {
                    let vt = self.type_of(v);
                    u.int64 |= wide(vt);
                    u.native_low_precision |= low16(vt);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        self.drop_unused_globals(|g| g.init.is_none());
    }

    /// The binding the annotated handle `h` was made of.
    pub(crate) fn handle_binding(&self, h: V) -> Option<V> {
        let first = |v: V, name: &str| match v {
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Call(f, args) if self.funcs[*f as usize].name == name => Some(args[1]),
                _ => None,
            },
            _ => None,
        };
        first(first(h, "dx.op.annotateHandle")?, "dx.op.createHandleFromBinding")
    }

    /// The end of the bytes read through the constant buffer bound at `own` ([`Self::handle_binding`]),
    /// whose reads are of rows `x + k`, `k` a constant, `x` where the bytes begin; none where a read has
    /// another form or there is no read. (The compiler loads four dwords where the program uses three.)
    pub(crate) fn constant_bytes_read(&self, own: V) -> Option<u32> {
        let mut rows: FxHashMap<u32, u32> = FxHashMap::default();
        for &i in self.blocks.iter().flat_map(|b| &b.body) {
            let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
            if !self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoadLegacy") || self.handle_binding(args[1])? != own {
                continue;
            }
            // (`x` is a field of a word of the user data.)
            let field = |v: V| matches!(v, V::Inst(x) if matches!(self.insts[x as usize].op, Op::Bin(Bin::And | Bin::LShr, ..)));
            let k = match args[2] {
                x if field(x) => 0,
                V::Inst(at) => match self.insts[at as usize].op {
                    Op::Bin(Bin::Add, x, k) if field(x) => self.int_k(k)?.1,
                    _ => return None,
                },
                k => self.int_k(k)?.1,
            };
            rows.insert(i, k as u32);
        }
        let mut end = 0;
        for &i in self.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body)) {
            match self.insts[i as usize].op {
                Op::Extract(V::Inst(r), n) if rows.contains_key(&r) => end = end.max(rows[&r] * 16 + 4 * (n as u32 + 1)),
                Op::Extract(..) => {}
                ref op => {
                    let mut whole = false;
                    for_each_operand(op, |v| whole |= matches!(v, V::Inst(r) if rows.contains_key(&r)));
                    if whole {
                        return None;
                    }
                }
            }
        }
        (end > 0).then_some(end)
    }

    /// Group-shared memory the program only ever stores to (every read of it folded away):
    /// the stores and the memory leave the module, which then declares none. True if it did.
    /// Only one block of shared memory, addressed by element pointers alone, each of them
    /// only a store's address.
    pub(crate) fn strip_write_only_lds(&mut self) -> bool {
        let lds: Vec<usize> = (0..self.globals.len()).filter(|&g| self.globals[g].space == 3 && self.globals[g].init.is_none()).collect();
        let &[g] = &lds[..] else { return false };
        let gv = V::Global(g as u32);
        if self.mds.iter().any(|md| matches!(md, MdDef::Value(_, v) if *v == gv)) {
            return false;
        }
        let mut geps = std::collections::HashSet::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let mut names = false;
                for_each_operand(&self.insts[i as usize].op, |v| names |= v == gv);
                if !names {
                    continue;
                }
                match &self.insts[i as usize].op {
                    Op::Gep(_, base, _) if *base == gv => {
                        geps.insert(i);
                    }
                    _ => return false,
                }
            }
        }
        let gep = |v: V| matches!(v, V::Inst(u) if geps.contains(&u));
        let mut stores = std::collections::HashSet::new();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                let mut uses = false;
                for_each_operand(op, |v| uses |= gep(v));
                if !uses {
                    continue;
                }
                match op {
                    Op::Store(at, value) if gep(*at) && !gep(*value) => {
                        stores.insert(i);
                    }
                    _ => return false,
                }
            }
        }
        for blk in &mut self.blocks {
            blk.body.retain(|i| !stores.contains(i));
        }
        self.drop_dead();
        self.drop_unused_globals(|_| false);
        !self.globals.iter().any(|g| g.space == 3 && g.init.is_none())
    }

    /// The globals not named by an instruction or metadata leave the module, but for those
    /// `kept` keeps.
    fn drop_unused_globals(&mut self, kept: impl Fn(&super::Global) -> bool) {
        let mut used: Vec<bool> = self.globals.iter().map(kept).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// How many operands and branches read each value.
    fn use_counts(&self) -> Vec<u32> {
        let mut uses = vec![0u32; self.insts.len()];
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = b.term {
                uses[u as usize] += 1;
            }
        }
        uses
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    pub(in crate::emit) fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Instructions that left their block keep a stale number, which a
        // later run may not look up either: nothing reads them again.
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = &mut self.insts[i as usize].op {
                    *f = new[*f as usize];
                }
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }

}

