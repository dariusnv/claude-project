//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub mod opt;
mod pairs;

/// Fast, deterministic non-cryptographic hasher (FxHash) for internal lookup
/// tables that are never iterated (so output ordering never depends on hashes).
#[derive(Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    pub(super) fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().expect("8 bytes"));
            self.add(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().expect("4 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().expect("2 bytes"));
            self.add(u64::from(w));
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }
    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.add(i as u64);
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Half,
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Vector(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Half(u16),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    FpTrunc = 7,
    FpExt = 8,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    // FALSE and TRUE are not emitted: WARP removes its device on them (and
    // DXC folds them away), so constant compares lower as constants.
    /// Matched by the optimizer only (`opt::bounded_loops`), never emitted.
    pub const FALSE: u8 = 0;
    pub const OEQ: u8 = 1;
    pub const OGT: u8 = 2;
    pub const OGE: u8 = 3;
    pub const OLT: u8 = 4;
    pub const OLE: u8 = 5;
    pub const ONE: u8 = 6;
    pub const ORD: u8 = 7;
    pub const UNO: u8 = 8;
    pub const UEQ: u8 = 9;
    pub const UGT: u8 = 10;
    pub const UGE: u8 = 11;
    pub const ULT: u8 = 12;
    pub const ULE: u8 = 13;
    pub const UNE: u8 = 14;
    pub const TRUE: u8 = 15;
    pub const EQ: u8 = 32;
    pub const NE: u8 = 33;
    pub const IUGT: u8 = 34;
    pub const IUGE: u8 = 35;
    pub const IULT: u8 = 36;
    pub const IULE: u8 = 37;
    pub const SGT: u8 = 38;
    pub const SGE: u8 = 39;
    pub const SLT: u8 = 40;
    pub const SLE: u8 = 41;
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
    /// The program's own function: `"fp32-denorm-mode"="ftz"`, 32-bit float operations take
    /// and give a denormal as zero, as the console's do. Without it the mode is "any" and
    /// the driver chooses.
    Ftz = 5,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Md(u32);

#[derive(Clone, PartialEq, Eq, Hash)]
enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: FxHashMap<TypeDef, u32>,
    /// Cached primitive type ids, populated on first insertion so `types` order
    /// is unchanged while hot queries (`i32`, `bool`, `void`, `f32`) avoid hashing.
    ty_void: Option<Ty>,
    ty_i1: Option<Ty>,
    ty_i8: Option<Ty>,
    ty_i16: Option<Ty>,
    ty_i32: Option<Ty>,
    ty_f16: Option<Ty>,
    ty_f32: Option<Ty>,
    /// Whether the module declares SM 6.2 native 16-bit types (`i8:8-i16:16-f16:16`
    /// data layout instead of `i8:32-i16:32-f16:32`).
    pub(crate) native_low_precision: bool,
    consts: Vec<(Ty, Const)>,
    const_ids: FxHashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: FxHashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    mds: Vec<MdDef>,
    /// Each node by its content: two nodes with the same content are one.
    md_ids: FxHashMap<MdDef, Md>,
    named: Vec<(String, Vec<Md>)>,
    /// The compares of the iteration limit (`lower::LOOP_LIMIT`), which
    /// `opt::bounded_loops` may take off a loop whose own exit comes first.
    loop_limit_guards: Vec<u32>,
    /// Reciprocals the lowerer corrected to the rounded result (`Lower::rcp_rounded`): result
    /// to operand. `opt::udiv` knows a divide's reciprocal by it, not by the correction's shape.
    exact_rcps: FxHashMap<u32, V>,
    /// The output signature's elements whose values must be the same in every program that
    /// makes them (position, depth, clip and cull distances): `opt::contract` leaves what they
    /// are made of alone.
    pub(crate) strict_outputs: Vec<u32>,
    /// Whether the module is a pixel program (helper lanes: `opt::bounded_loops` proves no
    /// first-lane loop bound there).
    pub(crate) pixel: bool,
    /// The thread group's size, if the program has one (`opt::ranges` bounds the thread's
    /// index in the group by it).
    pub(crate) threads: Option<[u32; 3]>,
    /// The NaN tests `opt::redo` made: they ask nothing of how a value is rounded.
    redo_tests: std::collections::HashSet<u32>,
    /// Pixel blocks the lowering proved to run for whole quads (`opt::fold_quad_derivatives`).
    whole_quad: std::collections::HashSet<usize>,
    /// First console threads of host waves of 32, multiples of 32 (`opt::quad_slope`).
    wave_bases: std::collections::HashSet<u32>,
}

impl Module {
    pub fn mark_whole_quad(&mut self, block: usize) {
        self.whole_quad.insert(block);
    }
    /// Notes `v` as the compare of an iteration limit (see `loop_limit_guards`).
    pub(crate) fn mark_loop_limit_guard(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.loop_limit_guards.push(i);
        }
    }
    /// Notes that `r` holds the rounded reciprocal of `a` (see `exact_rcps`).
    pub(crate) fn mark_exact_rcp(&mut self, r: V, a: V) {
        if let V::Inst(i) = r {
            self.exact_rcps.insert(i, a);
        }
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = Ty(self.types.len() as u32);
        match def {
            TypeDef::Void => self.ty_void = Some(t),
            TypeDef::Int(1) => self.ty_i1 = Some(t),
            TypeDef::Int(8) => self.ty_i8 = Some(t),
            TypeDef::Int(16) => self.ty_i16 = Some(t),
            TypeDef::Int(32) => self.ty_i32 = Some(t),
            TypeDef::Half => self.ty_f16 = Some(t),
            TypeDef::Float => self.ty_f32 = Some(t),
            _ => {}
        }
        self.types.push(def.clone());
        self.type_ids.insert(def, t.0);
        t
    }

    pub fn void(&mut self) -> Ty {
        if let Some(t) = self.ty_void {
            return t;
        }
        self.ty(TypeDef::Void)
    }
    pub fn int(&mut self, bits: u32) -> Ty {
        match bits {
            1 => {
                if let Some(t) = self.ty_i1 {
                    return t;
                }
            }
            8 => {
                if let Some(t) = self.ty_i8 {
                    return t;
                }
            }
            16 => {
                if let Some(t) = self.ty_i16 {
                    return t;
                }
            }
            32 => {
                if let Some(t) = self.ty_i32 {
                    return t;
                }
            }
            _ => {}
        }
        self.ty(TypeDef::Int(bits))
    }
    pub fn half(&mut self) -> Ty {
        if let Some(t) = self.ty_f16 {
            return t;
        }
        self.ty(TypeDef::Half)
    }
    pub fn float(&mut self) -> Ty {
        if let Some(t) = self.ty_f32 {
            return t;
        }
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn vector(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Vector(n, of))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        let key = (ty, c);
        if let Some(&i) = self.const_ids.get(&key) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push(key.clone());
        self.const_ids.insert(key, i);
        V::Const(i)
    }

    pub fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f16(&mut self, bits: u16) -> V {
        let t = self.half();
        self.constant(t, Const::Half(bits))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// The value of an `f32` constant; `None` for anything else.
    pub fn float_k(&self, v: V) -> Option<f32> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Float(bits) => Some(f32::from_bits(bits)),
                _ => None,
            },
            _ => None,
        }
    }

    /// The alignment in bytes `v` is known to have (a power of two, at most 16), looking
    /// `depth` instructions deep.
    pub(crate) fn known_align(&self, v: V, depth: u32) -> u32 {
        self.known_align_in(v, depth, &mut Vec::new())
    }

    fn known_align_in(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return if k == 0 { 16 } else { 1u32 << k.trailing_zeros().min(4) };
        }
        let (V::Inst(idx), Some(next)) = (v, depth.checked_sub(1)) else {
            return 1;
        };
        let mut of = |x: V| self.known_align_in(x, next, visiting);
        match &self.insts[idx as usize].op {
            Op::Bin(Bin::Shl, x, y) => {
                let (x, y) = (*x, *y);
                match self.int_k(y) {
                    Some((_, s)) => (of(x) << s.min(4)).min(16),
                    None => of(x),
                }
            }
            Op::Bin(Bin::And, x, y) => {
                let (x, y) = (*x, *y);
                of(x).max(of(y))
            }
            Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, x, y) | Op::Select(_, x, y) => {
                let (x, y) = (*x, *y);
                of(x).min(of(y))
            }
            Op::Bin(Bin::Mul, x, y) => {
                let (x, y) = (*x, *y);
                (of(x) * of(y)).min(16)
            }
            // UMax, UMin: one of the two.
            Op::Call(f, args)
                if self.funcs[*f as usize].name == "dx.op.binary.i32"
                    && args.len() == 3
                    && matches!(self.int_value(args[0]), Some(39 | 40)) =>
            {
                let (x, y) = (args[1], args[2]);
                of(x).min(of(y))
            }
            Op::Phi(incoming) => {
                if incoming.is_empty() || visiting.contains(&idx) {
                    return 1;
                }
                let values: Vec<V> = incoming.iter().map(|&(x, _)| x).collect();
                visiting.push(idx);
                let mut best = 16;
                for x in values {
                    best = best.min(self.known_align_in(x, next, visiting));
                    if best == 1 {
                        break;
                    }
                }
                visiting.pop();
                best
            }
            _ => 1,
        }
    }

    /// A bound the unsigned value of the integer `v` (of at most 32 bits)
    /// does not pass, looking `depth` instructions deep; `u32::MAX` when
    /// none is known.
    pub(crate) fn known_u32_max(&self, v: V, depth: u32) -> u32 {
        self.known_u32_max_in(v, depth, &mut Vec::new())
    }

    fn known_u32_max_in(&self, v: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        if let Some((bits, k)) = self.int_k(v) {
            return if bits <= 32 { k as u32 } else { u32::MAX };
        }
        let (V::Inst(idx), Some(next)) = (v, depth.checked_sub(1)) else {
            return u32::MAX;
        };
        let TypeDef::Int(bits) = self.types[self.insts[idx as usize].ty.0 as usize] else {
            return u32::MAX;
        };
        if bits > 32 {
            return u32::MAX;
        }
        let type_max = if bits < 32 { (1u32 << bits) - 1 } else { u32::MAX };
        let mut of = |v: V| self.known_u32_max_in(v, next, visiting);
        let bound = match &self.insts[idx as usize].op {
            Op::Cast(Cast::ZExt, x) => match self.types[self.type_of(*x).0 as usize] {
                TypeDef::Int(b) if b < 32 => of(*x).min((1u32 << b) - 1),
                _ => type_max,
            },
            Op::Cast(Cast::Trunc, x) => of(*x),
            Op::Bin(Bin::And, x, y) => of(*x).min(of(*y)),
            Op::Bin(Bin::LShr, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => of(*x).min(type_max) >> s,
                Some(_) => type_max,
                // Shifted right by any amount: no larger.
                None => of(*x),
            },
            Op::Bin(Bin::Shl, x, y) => match self.int_k(*y) {
                Some((_, s)) if s < u64::from(bits) => {
                    let shifted = u64::from(of(*x)) << s;
                    if shifted <= u64::from(type_max) {
                        shifted as u32
                    } else {
                        // The low `s` bits are zero whatever else.
                        type_max & !((1u32 << s) - 1)
                    }
                }
                _ => type_max,
            },
            Op::Bin(Bin::Add, x, y) => {
                let sum = u64::from(of(*x)) + u64::from(of(*y));
                if sum <= u64::from(type_max) { sum as u32 } else { type_max }
            }
            Op::Bin(Bin::Sub, x, y) => {
                if self.int_k(*y).is_some_and(|(_, k)| k == 0) {
                    of(*x)
                } else if self.int_k(*y).is_some_and(|(_, k)| k == 1)
                    && let V::Inst(sx) = *x
                    && let Op::Bin(Bin::Shl, one, w) = self.insts[sx as usize].op
                    && self.int_k(one).is_some_and(|(_, k)| k == 1)
                {
                    // `(1 << w) - 1`.
                    let mw = of(w);
                    if mw < bits { (1u32 << mw) - 1 } else { type_max }
                } else {
                    type_max
                }
            }
            Op::Bin(Bin::Mul, x, y) => {
                let prod = u64::from(of(*x)) * u64::from(of(*y));
                if prod <= u64::from(type_max) { prod as u32 } else { type_max }
            }
            Op::Bin(Bin::Or, x, y) => {
                let (ma, mb) = (of(*x), of(*y));
                if ma == 0 {
                    mb
                } else if mb == 0 {
                    ma
                } else {
                    u32::MAX >> (ma | mb).leading_zeros()
                }
            }
            Op::Bin(Bin::UDiv, x, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => of(*x) / d as u32,
                _ => type_max,
            },
            Op::Bin(Bin::URem, _, y) => match self.int_k(*y) {
                Some((_, d)) if d > 0 && d <= u64::from(type_max) => d as u32 - 1,
                _ => type_max,
            },
            Op::Select(cond, x, y) => {
                if let Some((1, k)) = self.int_k(*cond) {
                    if k != 0 { of(*x) } else { of(*y) }
                } else if let V::Inst(ci) = *cond
                    && let Op::Cmp(p @ (pred::IUGE | pred::IULT), ca, cb) = self.insts[ci as usize].op
                    && let Some((cb_bits, k)) = self.int_k(cb)
                    && cb_bits <= 32
                    && of(ca) < k as u32
                {
                    // `ca < k` holds: the side it chooses.
                    if p == pred::IUGE { of(*y) } else { of(*x) }
                } else {
                    of(*x).max(of(*y))
                }
            }
            Op::Phi(inc) => {
                if inc.is_empty() || visiting.contains(&idx) {
                    return type_max;
                }
                visiting.push(idx);
                let mut most = 0u32;
                for &(val, _) in inc {
                    most = most.max(self.known_u32_max_in(val, next, visiting));
                    if most >= type_max {
                        break;
                    }
                }
                visiting.pop();
                most
            }
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.as_str();
                let op = args.first().and_then(|&a| self.int_value(a));
                match (name, op, &args[..]) {
                    // UMin, UMax.
                    ("dx.op.binary.i32", Some(40), &[_, a, b]) => of(a).min(of(b)),
                    ("dx.op.binary.i32", Some(39), &[_, a, b]) => of(a).max(of(b)),
                    // Ibfe (51) and Ubfe (52) of width 0 give 0; Ubfe of a
                    // width below 32 has that many bits. Ibfe sign-extends.
                    ("dx.op.tertiary.i32", Some(51 | 52), &[_, w, _, _]) => {
                        match self.int_k(w) {
                            Some((_, 0)) => 0,
                            Some((_, w)) if op == Some(52) && w < 32 => (1u32 << w) - 1,
                            _ => type_max,
                        }
                    }
                    // A group has at most 1024 threads, a host wave 32 lanes.
                    ("dx.op.flattenedThreadIdInGroup.i32", Some(96), _)
                    | ("dx.op.threadIdInGroup.i32", Some(95), _) => 1023,
                    ("dx.op.waveGetLaneIndex", Some(111), _) => 31,
                    // Countbits.
                    ("dx.op.unaryBits.i32", Some(31), _) => 32,
                    _ => type_max,
                }
            }
            _ => type_max,
        };
        bound.min(type_max)
    }

    /// Gives the constant aggregate `old` the constant `fields` in place (no new row).
    pub fn set_aggregate(&mut self, old: V, fields: &[V]) {
        let V::Const(o) = old else { return };
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        let ty = self.consts[o as usize].0;
        let key = std::mem::replace(&mut self.consts[o as usize], (ty, Const::Aggregate(ids)));
        if self.const_ids.get(&key) == Some(&o) {
            self.const_ids.remove(&key);
        }
        self.const_ids.entry(self.consts[o as usize].clone()).or_insert(o);
    }

    /// Looks up an already-declared `dx.op.<name>` function without allocating
    /// a `String` or parameter `Vec<Ty>` on hit, verifying its stored signature
    /// matches `(ret, [opcode_ty, args...])` so no type-table side effect is
    /// ever bypassed on a mismatch.
    pub(crate) fn existing_dx_op(
        &self,
        name: &str,
        ret: Ty,
        opcode_ty: Ty,
        args: &[V],
    ) -> Option<V> {
        let mut buf = [0u8; 64];
        let id = if 6 + name.len() <= buf.len() {
            buf[..6].copy_from_slice(b"dx.op.");
            buf[6..6 + name.len()].copy_from_slice(name.as_bytes());
            let key = std::str::from_utf8(&buf[..6 + name.len()]).ok()?;
            *self.func_ids.get(key)?
        } else {
            let full = format!("dx.op.{name}");
            *self.func_ids.get(&full)?
        };
        let fty = self.funcs[id as usize].ty;
        let TypeDef::Func(f_ret, ref f_params) = self.types[fty.0 as usize] else {
            return None;
        };
        if f_ret != ret || f_params.len() != 1 + args.len() || f_params[0] != opcode_ty {
            return None;
        }
        for (&p, &a) in f_params[1..].iter().zip(args) {
            if p != self.type_of(a) {
                return None;
            }
        }
        Some(V::Func(id))
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    /// An internal constant global initialised with the constant `init`.
    pub fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    /// Whether tests `a` and `b` are the same: one value, or the `and` of the same two.
    fn same_test(&self, a: V, b: V) -> bool {
        match (a, b) {
            _ if a == b => true,
            (V::Inst(x), V::Inst(y)) => match (&self.insts[x as usize].op, &self.insts[y as usize].op) {
                (Op::Bin(Bin::And, p, q), Op::Bin(Bin::And, r, s)) => p == r && q == s,
                _ => false,
            },
            _ => false,
        }
    }

    /// The constant `v` is wherever `guard` holds, if it is one: a constant, a select on
    /// `guard` of one, or a sum of such (no wrap), at most eight deep.
    pub(crate) fn fixed_when(&self, guard: V, v: V) -> Option<u32> {
        self.fixed_when_within(guard, v, 8)
    }

    fn fixed_when_within(&self, guard: V, v: V, depth: u32) -> Option<u32> {
        if let Some((_, k)) = self.int_k(v) {
            return u32::try_from(k).ok();
        }
        let (V::Inst(i), true) = (v, depth > 0) else { return None };
        match self.insts[i as usize].op {
            Op::Select(when, held, _) if self.same_test(guard, when) => self.fixed_when_within(guard, held, depth - 1),
            Op::Bin(Bin::Add, a, b) => {
                self.fixed_when_within(guard, a, depth - 1)?.checked_add(self.fixed_when_within(guard, b, depth - 1)?)
            }
            _ => None,
        }
    }

    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// How `block` ends, once it does.
    pub fn term(&self, block: usize) -> Option<Term> {
        self.blocks[block].term
    }

    fn md(&mut self, def: MdDef) -> Md {
        if let Some(&m) = self.md_ids.get(&def) {
            return m;
        }
        let m = Md(self.mds.len() as u32);
        self.mds.push(def.clone());
        self.md_ids.insert(def, m);
        m
    }
    pub fn md_str(&mut self, s: &str) -> Md {
        self.md(MdDef::Str(s.into()))
    }
    pub fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.md(MdDef::Value(ty, v))
    }
    pub fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.md(MdDef::Node(ops))
    }
    pub fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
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
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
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

    /// Leaves out every block with no phi and no instruction that only jumps on and has one
    /// way in: the block before it goes straight to the target, and the target's phis name
    /// that block. The lowering gives every forward edge into a join a block of its own, for
    /// what it computes on that edge, and most stay empty; a loop whose exits all lead to one
    /// join then has one exit block, as DXC's code has, not one empty block per exit. Not
    /// where the block before already reaches the target (its two edges would be one, with
    /// two values for a phi), nor the entry. Exact: no instruction moves and every phi takes
    /// the value it took. A block left out keeps no way in, and [`Self::write`] lays out
    /// only the blocks reached from the entry. Before [`Self::single_latches`], which gives
    /// a block that now jumps back to two loops its latch again.
    pub fn skip_empty_edges(&mut self) {
        let n = self.blocks.len();
        let succs = |blocks: &[Block], b: usize| successors(blocks[b].term);
        let mut reached = vec![false; n];
        let mut stack = Vec::new();
        if n > 0 {
            reached[0] = true;
            stack.push(0usize);
        }
        while let Some(b) = stack.pop() {
            for &s in succs(&self.blocks, b).iter() {
                if !reached[s] {
                    reached[s] = true;
                    stack.push(s);
                }
            }
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for b in (0..n).filter(|&b| reached[b]) {
            for &s in succs(&self.blocks, b).iter() {
                preds[s].push(b);
            }
        }
        for t in 1..n {
            if !reached[t] || !self.blocks[t].phis.is_empty() || !self.blocks[t].body.is_empty() {
                continue;
            }
            let Some(Term::Br(target)) = self.blocks[t].term else { continue };
            let [p] = preds[t][..] else { continue };
            if target == t || p == t || succs(&self.blocks, p).contains(&target) {
                continue;
            }
            let to = |x: usize| if x == t { target } else { x };
            self.blocks[p].term = match self.blocks[p].term {
                Some(Term::Br(x)) => Some(Term::Br(to(x))),
                Some(Term::CondBr(c, x, y)) => Some(Term::CondBr(c, to(x), to(y))),
                other => other,
            };
            for &id in &self.blocks[target].phis {
                if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                    for (_, from) in incoming.iter_mut().filter(|(_, from)| *from == t) {
                        *from = p;
                    }
                }
            }
            preds[t].clear();
            if let Some(k) = preds[target].iter().position(|&q| q == t) {
                preds[target][k] = p;
            }
            // (no way in: not written)
            self.blocks[t].term = Some(Term::Ret);
        }
    }

    /// Gives every loop one latch ([`Self::split_shared_latches`],
    /// [`Self::unify_latches`]) and changes nothing else: no value is
    /// rerouted or left undefined. dxil-spirv's structurizer (vkd3d-proton
    /// v3.1-83 and later) converts programs with several returns and loops
    /// of several exits as they are, but never finishes on a header with two
    /// back edges.
    pub fn single_latches(&mut self) {
        let analysis = self.analyze();
        let split = self.split_shared_latches(&analysis.0, &analysis.2);
        if split {
            let analysis = self.analyze();
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        } else {
            self.unify_latches(&analysis.0, &analysis.1, &analysis.2);
        }
    }

    /// A block that branches back to two loop headers (the inner loop's,
    /// and the outer's: "continue the outer loop" from inside the inner one)
    /// gets a latch block of its own for the outer loop, so each loop has
    /// one. dxil-spirv's structurizer never finished on a compute program
    /// with such a block. Returns whether any latch was split.
    fn split_shared_latches(&mut self, rpo: &[usize], idom: &[usize]) -> bool {
        let mut changed = false;
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &u in rpo {
            let Some(Term::CondBr(c, t, f)) = self.blocks[u].term else { continue };
            if t == f || !dominates(t, u) || !dominates(f, u) {
                continue;
            }
            // The outer header dominates the inner one.
            let outer_is_t = dominates(t, f);
            let outer = if outer_is_t { t } else { f };
            let latch = self.new_block();
            self.terminate(latch, Term::Br(outer));
            for p in self.blocks[outer].phis.clone() {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for x in inc.iter_mut().filter(|x| x.1 == u) {
                        x.1 = latch;
                    }
                }
            }
            self.blocks[u].term = Some(if outer_is_t {
                Term::CondBr(c, latch, f)
            } else {
                Term::CondBr(c, t, latch)
            });
            changed = true;
        }
        changed
    }

    /// A loop header reached by two or more back edges ("continue" from
    /// two places) gets one latch block they all go through, as DXC's loops
    /// have (LLVM's loop-simplify). dxil-spirv's structurizer never finished
    /// on compute programs with such a header (the title's
    /// irradiance cache shading).
    fn unify_latches(&mut self, rpo: &[usize], preds: &[Vec<usize>], idom: &[usize]) {
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        for &h in rpo {
            let mut back: Vec<usize> = preds[h].iter().copied().filter(|&u| dominates(h, u)).collect();
            back.sort_unstable();
            back.dedup();
            if back.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            self.terminate(latch, Term::Br(h));
            for p in self.blocks[h].phis.clone() {
                let ty = self.insts[p as usize].ty;
                let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { continue };
                let (round, mut kept): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| back.contains(&x.1));
                let Some(&(first, _)) = round.first() else { continue };
                let v = if round.iter().all(|x| x.0 == first) {
                    first
                } else {
                    let q = self.phi(latch, ty);
                    self.set_phi(q, round);
                    q
                };
                kept.push((v, latch));
                self.set_phi(V::Inst(p), kept);
            }
            let to = |b: usize| if b == h { latch } else { b };
            for &u in &back {
                self.blocks[u].term = match self.blocks[u].term {
                    Some(Term::Br(t)) => Some(Term::Br(to(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, to(t), to(f))),
                    other => other,
                };
            }
        }
    }

    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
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
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    /// A mesh shader of `32 * passes` lanes (`passes` 2 to 4) whose lanes never meet, as one
    /// wave of 32 that runs them 32 at a time (`Shader::try_fold_mesh_wave32`): pass `k` runs
    /// lanes `32k..32k + 31`, the lanes host wave `k` of the group had, and each lane computes
    /// what it did. The code up to `setMeshOutputCounts` runs once, before the loop, and so do
    /// the invariant pure instructions right after the call; what the loop takes from before
    /// the call that depends on the lane is computed again at the top of each pass. When every
    /// output is written at the lane's own index, only the passes that reach the larger of the
    /// two counts run (none for a culled meshlet): the lanes past both write nothing that counts.
    ///
    /// Refused, leaving the module as it was: LDS, memory writes, barriers, discards, quad
    /// and wave operations but `waveReadLaneFirst` and `waveAnyTrue`, `threadId`, `threadIdInGroup` but its x,
    /// outputs written before the counts, counts or branches before them that depend on the
    /// lane, a count call not made exactly once, and `waveReadLaneFirst` beside two returns
    /// that lanes of one pass may reach apart (a lane that returns goes on to its next pass,
    /// and D3D12 does not hold it until the others leave this one). With `dead`, what the
    /// fold leaves unused is dropped ([`opt::DEAD`]); declarations left unused always are.
    pub(crate) fn fold_mesh_wave32(&mut self, passes: u32, i32t: Ty, dead: bool) -> bool {
        use std::collections::HashSet;
        if !(2..=4).contains(&passes) || self.blocks.is_empty() || !self.blocks[0].phis.is_empty() {
            return false;
        }
        if self.globals.iter().any(|g| g.init.is_none()) {
            return false;
        }
        let n = self.blocks.len();
        let reached = self.reached();
        if (0..n).any(|b| reached[b] && successors(self.blocks[b].term).contains(&0)) {
            return false;
        }
        let effects = self.effects();
        let mut counts: Option<(usize, usize)> = None;
        let mut tids: HashSet<u32> = HashSet::new();
        let mut first_lane = false;
        let mut written_at: Vec<Option<V>> = Vec::new();
        for b in (0..n).filter(|&b| reached[b]) {
            for (at, &i) in self.blocks[b].body.iter().enumerate() {
                match &self.insts[i as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return false,
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        let short = name.strip_prefix("dx.op.").unwrap_or(name);
                        let code = args.first().and_then(|&a| self.int_value(a));
                        if code == Some(80)
                            || ["barrier", "discard", "bufferStore", "rawBufferStore", "textureStore", "atomic", "quad"]
                                .iter()
                                .any(|p| short.starts_with(p))
                            || short.starts_with("wave") && !matches!(code, Some(113 | 118))
                            || code == Some(93)
                        {
                            return false;
                        }
                        first_lane |= code == Some(118);
                        if self.class(&effects, i) == opt::Effect::Writes
                            && !matches!(code, Some(168 | 169))
                            && !short.starts_with("storeVertexOutput")
                            && !short.starts_with("storePrimitiveOutput")
                        {
                            return false;
                        }
                        if code == Some(169) {
                            written_at.push(args.get(1).copied());
                        } else if short.starts_with("storeVertexOutput") || short.starts_with("storePrimitiveOutput") {
                            written_at.push(args.get(5).copied());
                        }
                        match code {
                            Some(95) if args.get(1).and_then(|&a| self.int_value(a)) != Some(0) => return false,
                            Some(95 | 96) => {
                                tids.insert(i);
                            }
                            Some(168) if counts.is_some() => return false,
                            Some(168) => counts = Some((b, at)),
                            _ => {}
                        }
                    }
                    _ => {}
                }
            }
        }
        let Some((cb, cat)) = counts else {
            return false;
        };
        if tids.is_empty() {
            return false;
        }
        // What depends on the lane through its operands.
        let mut dep = vec![false; self.insts.len()];
        for &i in &tids {
            dep[i as usize] = true;
        }
        loop {
            let mut changed = false;
            for b in (0..n).filter(|&b| reached[b]) {
                for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                    let mut d = dep[i as usize];
                    for_each_operand(&self.insts[i as usize].op, |v| {
                        d |= matches!(v, V::Inst(j) if dep[j as usize]);
                    });
                    if d && !dep[i as usize] {
                        dep[i as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let is_dep = |v: V| matches!(v, V::Inst(j) if dep[j as usize]);
        // Before the call: the blocks the entry reaches without the call's block, which must
        // all lead to it. In the loop: what the call's block leads to, which must not lead
        // back.
        let mut before = vec![false; n];
        if cb != 0 {
            let mut stack = vec![0usize];
            before[0] = true;
            while let Some(b) = stack.pop() {
                for &s in successors(self.blocks[b].term).iter() {
                    if s != cb && !before[s] {
                        before[s] = true;
                        stack.push(s);
                    }
                }
            }
        }
        let mut inside = vec![false; n];
        let mut stack = vec![cb];
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !inside[s] {
                    inside[s] = true;
                    stack.push(s);
                }
            }
        }
        if inside[cb] || (0..n).any(|b| inside[b] && before[b]) {
            return false;
        }
        let mut prefix = vec![false; self.insts.len()];
        for b in (0..n).filter(|&b| before[b]) {
            match self.blocks[b].term {
                Some(Term::Ret) | None => return false,
                Some(Term::CondBr(c, ..)) if is_dep(c) => return false,
                _ => {}
            }
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                prefix[i as usize] = true;
            }
        }
        for &i in self.blocks[cb].phis.iter().chain(&self.blocks[cb].body[..cat]) {
            prefix[i as usize] = true;
        }
        let call = self.blocks[cb].body[cat];
        let Op::Call(_, args) = &self.insts[call as usize].op else {
            return false;
        };
        if args.len() != 3 || args.iter().any(|&a| is_dep(a)) {
            return false;
        }
        let (vertices, primitives) = (args[1], args[2]);
        // Every output written at the lane's own index: a lane at or past both counts
        // writes nothing that counts, so passes whose lanes all are need not run.
        let by_lane = !written_at.is_empty()
            && written_at.iter().all(|w| matches!(w, Some(V::Inst(j)) if tids.contains(j)));
        let writes_before = (0..self.insts.len())
            .any(|i| prefix[i] && self.class(&effects, i as u32) == opt::Effect::Writes);
        if writes_before {
            return false;
        }
        // The returns lanes of one pass may reach apart: blocks entered by every lane of a
        // pass at once or by none are those whose ways in all come from such blocks, by
        // branches on values that are the same in every lane.
        let tail: Vec<u32> = self.blocks[cb].body[cat + 1..].to_vec();
        let in_loop = |b: usize| b == cb || inside[b];
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for p in (0..n).filter(|&p| in_loop(p)) {
            for &s in successors(self.blocks[p].term).iter() {
                preds[s].push(p);
            }
        }
        let mut apart = vec![false; n];
        let mut varying = dep.clone();
        loop {
            let mut changed = false;
            for b in (0..n).filter(|&b| inside[b]) {
                let mut a = apart[b];
                for &p in &preds[b] {
                    a |= apart[p]
                        || matches!(self.blocks[p].term, Some(Term::CondBr(V::Inst(j), ..)) if varying[j as usize]);
                }
                if a && !apart[b] {
                    apart[b] = true;
                    changed = true;
                }
            }
            for b in (0..n).filter(|&b| in_loop(b)) {
                let body: &[u32] = if b == cb { &tail } else { &self.blocks[b].body };
                let phis: &[u32] = if b == cb { &[] } else { &self.blocks[b].phis };
                for &i in phis.iter().chain(body) {
                    let mut v = varying[i as usize] || apart[b] && phis.contains(&i);
                    for_each_operand(&self.insts[i as usize].op, |o| {
                        v |= matches!(o, V::Inst(j) if varying[j as usize]);
                    });
                    if v && !varying[i as usize] {
                        varying[i as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let rets = |all: bool| {
            (0..n)
                .filter(|&b| in_loop(b) && (all || apart[b]) && matches!(self.blocks[b].term, Some(Term::Ret)))
                .count()
        };
        if rets(true) == 0 || first_lane && rets(false) > 1 {
            return false;
        }
        // What the loop takes from before the call that depends on the lane, in an order
        // that has operands first; the lane itself becomes `flat`.
        let mut roots: Vec<u32> = Vec::new();
        let take = |op: &Op, roots: &mut Vec<u32>| {
            for_each_operand(op, |v| {
                if let V::Inst(j) = v
                    && prefix[j as usize]
                    && dep[j as usize]
                    && !tids.contains(&j)
                {
                    roots.push(j);
                }
            });
        };
        for b in (0..n).filter(|&b| in_loop(b)) {
            let body: &[u32] = if b == cb { &tail } else { &self.blocks[b].body };
            let phis: &[u32] = if b == cb { &[] } else { &self.blocks[b].phis };
            for &i in phis.iter().chain(body) {
                take(&self.insts[i as usize].op, &mut roots);
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = self.blocks[b].term
                && prefix[j as usize]
                && dep[j as usize]
                && !tids.contains(&j)
            {
                roots.push(j);
            }
        }
        let mut order: Vec<u32> = Vec::new();
        let mut placed: HashSet<u32> = HashSet::new();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut stack: Vec<(u32, bool)> = roots.iter().map(|&j| (j, false)).collect();
        while let Some((j, ready)) = stack.pop() {
            if ready {
                if placed.insert(j) {
                    order.push(j);
                }
                continue;
            }
            if placed.contains(&j) || !seen.insert(j) {
                continue;
            }
            // Phis and calls with effects cannot be computed again.
            let class = self.class(&effects, j);
            if matches!(self.insts[j as usize].op, Op::Phi(_)) || class == opt::Effect::Writes {
                return false;
            }
            stack.push((j, true));
            let mut ops = Vec::new();
            take(&self.insts[j as usize].op, &mut ops);
            stack.extend(ops.into_iter().filter(|k| !placed.contains(k)).map(|k| (k, false)));
        }

        // Checked: from here on the module changes.
        let top = self.new_block();
        let header = self.new_block();
        let latch = self.new_block();
        let exit = self.new_block();
        self.blocks[cb].body.truncate(cat + 1);
        self.blocks[top].term = self.blocks[cb].term.take();
        for b in (0..n).filter(|&b| inside[b]) {
            for &p in &self.blocks[b].phis {
                if let Op::Phi(inc) = &mut self.insts[p as usize].op {
                    for (_, from) in inc.iter_mut() {
                        if *from == cb {
                            *from = top;
                        }
                    }
                }
            }
        }
        let first_block: &[u32] = if cb == 0 { &self.blocks[0].body[..cat] } else { &self.blocks[0].body };
        let found = first_block.iter().copied().find(|i| {
            tids.contains(i) && matches!(&self.insts[*i as usize].op, Op::Call(_, a) if self.int_value(a[0]) == Some(96))
        });
        let lane = match found {
            Some(i) => V::Inst(i),
            None => {
                let fty = self.func_ty(i32t, vec![i32t]);
                self.ptr(fty);
                let f = self.function("dx.op.flattenedThreadIdInGroup.i32", fty, Some(Attr::ReadNone), false);
                let op96 = self.i32(96);
                self.call(cb, f, vec![op96])
            }
        };
        let mut kept: HashSet<u32> = HashSet::new();
        for i in tail {
            let mut invariant = !dep[i as usize] && self.class(&effects, i) == opt::Effect::Pure;
            for_each_operand(&self.insts[i as usize].op, |v| {
                invariant &= !matches!(v, V::Inst(j) if kept.contains(&j));
            });
            if invariant {
                self.blocks[cb].body.push(i);
            } else {
                kept.insert(i);
                self.blocks[top].body.push(i);
            }
        }
        // The passes: all of them, or with outputs written by lane those that reach the
        // larger count, none for a culled meshlet.
        let (limit, entry) = match (by_lane, self.int_value(vertices), self.int_value(primitives)) {
            (false, ..) => (self.i32(passes), cb),
            (true, Some(v), Some(p)) => {
                let lanes = (v.max(p).max(0) as u32).min(passes * 32);
                (self.i32(lanes.div_ceil(32).max(1)), cb)
            }
            (true, ..) => {
                let entry = self.new_block();
                let more = self.cmp(cb, pred::IUGT, vertices, primitives);
                let most = self.select(cb, more, vertices, primitives);
                let cap = self.i32(passes * 32);
                let under = self.cmp(cb, pred::IULT, most, cap);
                let lanes = self.select(cb, under, most, cap);
                let k31 = self.i32(31);
                let up = self.bin(cb, Bin::Add, lanes, k31);
                let k5 = self.i32(5);
                let limit = self.bin(cb, Bin::LShr, up, k5);
                let zero = self.i32(0);
                let any = self.cmp(cb, pred::NE, limit, zero);
                self.terminate(cb, Term::CondBr(any, entry, exit));
                self.terminate(entry, Term::Br(header));
                (limit, entry)
            }
        };
        if entry == cb {
            self.terminate(cb, Term::Br(header));
        }
        let iter = self.phi(header, i32t);
        let five = self.i32(5);
        let base = self.bin(header, Bin::Shl, iter, five);
        let flat = self.bin(header, Bin::Add, lane, base);
        let mut map: HashMap<u32, V> = tids.iter().map(|&t| (t, flat)).collect();
        for j in order {
            let mut op = self.insts[j as usize].op.clone();
            map_operands(&mut op, |v| {
                if let V::Inst(k) = *v
                    && let Some(&r) = map.get(&k)
                {
                    *v = r;
                }
            });
            let ty = self.insts[j as usize].ty;
            let c = self.push(header, ty, op);
            map.insert(j, c);
        }
        self.terminate(header, Term::Br(top));
        let one = self.i32(1);
        let next = self.bin(latch, Bin::Add, iter, one);
        let again = self.cmp(latch, pred::IULT, next, limit);
        self.terminate(latch, Term::CondBr(again, header, exit));
        self.terminate(exit, Term::Ret);
        let zero = self.i32(0);
        self.set_phi(iter, vec![(zero, entry), (next, latch)]);
        for b in (0..n).filter(|&b| inside[b]).chain([top]) {
            self.blocks[b].body.retain(|i| !tids.contains(i));
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in ids {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    if let V::Inst(k) = *v
                        && let Some(&r) = map.get(&k)
                    {
                        *v = r;
                    }
                });
            }
            match &mut self.blocks[b].term {
                Some(t @ Term::Ret) => *t = Term::Br(latch),
                Some(Term::CondBr(c, ..)) => {
                    if let V::Inst(k) = *c
                        && let Some(&r) = map.get(&k)
                    {
                        *c = r;
                    }
                }
                _ => {}
            }
        }
        if dead {
            self.drop_dead();
        } else {
            self.drop_unused_functions();
        }
        true
    }

    pub fn write(&self) -> Vec<u8> {
        let est_words = self
            .insts
            .len()
            .saturating_mul(4)
            .saturating_add(self.consts.len().saturating_mul(2))
            .saturating_add(self.mds.len().saturating_mul(4))
            .saturating_add(256);
        let mut w = Writer::with_capacity(est_words);
        // Reusable scratch buffer for variable-length records across all blocks.
        let mut r: Vec<u64> = Vec::with_capacity(16);
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 (and 5 where used) and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            r.clear();
            r.extend([id, 0xFFFF_FFFF]);
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        // Group 5 ([`Attr::Ftz`]), a key and value as strings (kind 4), each ended by a zero.
        let ftz = self.funcs.iter().any(|f| f.attr == Some(Attr::Ftz));
        if ftz {
            r.clear();
            r.extend([5, 0xFFFF_FFFF, 4]);
            r.extend(b"fp32-denorm-mode".iter().map(|&b| u64::from(b)));
            r.push(0);
            r.extend(b"ftz".iter().map(|&b| u64::from(b)));
            r.push(0);
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=(if ftz { 5 } else { 4 }) {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Half => w.record(10, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Vector(n, e) => w.record(12, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    r.clear();
                    r.push(0);
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record_bytes(19, &[], n.as_bytes());
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    r.clear();
                    r.extend([0, u64::from(ret.0)]);
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record_bytes(2, &[], b"dxil-ms-dx");
        w.record_bytes(
            3,
            &[],
            if self.native_low_precision {
                b"e-m:e-p:32:32-i1:32-i8:8-i16:16-i32:32-i64:64-f16:16-f32:32-f64:64-n8:16:32:64"
            } else {
                b"e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64"
            },
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (1, first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Half(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    r.clear();
                    r.extend(ids.iter().map(|&i| const_id(i)));
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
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
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.is_empty() && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
                // Not into the latch of another loop: one block would close
                // two loops (see `split_shared_latches`).
                && !succs(*p).iter().any(|&s| s != b && pos[s] <= pos[*p])
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record_bytes(1, &[], s.as_bytes()),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    r.clear();
                    r.extend(ops.iter().map(|o| o.map_or(0, |m| u64::from(m.0) + 1)));
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record_bytes(4, &[], name.as_bytes());
            r.clear();
            r.extend(nodes.iter().map(|m| u64::from(m.0)));
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            w.record_bytes(6, &[id as u64], kind.as_bytes());
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            w.record_bytes(1, &[i as u64], name.as_bytes());
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn with_capacity(words: usize) -> Self {
        Self {
            words: Vec::with_capacity(words),
            cur: 0,
            bits: 0,
            stack: Vec::with_capacity(4),
        }
    }

    #[inline]
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    #[inline]
    fn emit(&mut self, v: u64, width: u32) {
        self.cur |= v << self.bits;
        self.bits += width;
        if self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    #[inline]
    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        if v < hi {
            self.emit(v, width);
            return;
        }
        while v >= hi {
            self.emit((v & (hi - 1)) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    /// An unabbreviated record with `prefix` operands followed by raw bytes
    /// encoded as VBR6 operands (bit-exact with `chars()` without allocating).
    fn record_bytes(&mut self, code: u64, prefix: &[u64], bytes: &[u8]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr((prefix.len() + bytes.len()) as u64, 6);
        for &o in prefix {
            self.vbr(o, 6);
        }
        for &b in bytes {
            self.vbr(u64::from(b), 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

