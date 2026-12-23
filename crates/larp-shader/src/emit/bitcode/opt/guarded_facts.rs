//! [`FOLD`](super::FOLD): monotone guarded-demand simplification of `select`
//! chains and `and`/`or` guards (`Module::simplify_guarded_uses`).
//!
//! A value's demand is two small sets of `i1` values: those known `true` and
//! those known `false` in every lane where the value is read. Using a monotone
//! lattice instead of a single-polar domain preserves facts when a `select`
//! is reached both as the false arm of another `select` and unguarded.
//!
//! Transfer, from a demand `d = (T, F)`:
//! - `select(c, t, f)`: `c` gets `d`; `t` gets `(T + conj(c), F)`; `f` gets
//!   `(T, F + disj(c))`, where `conj` splits an `and` tree into its leaves and
//!   `disj` an `or` tree. When `c` is `xor(x, true)`, `t` also gets `x` and
//!   `disj(x)` as false and `f` gets `x` as true. When `d` already says
//!   which way `c` goes, only that arm is read, with `d`, and `c` gets nothing
//!   known.
//! - `and(a, b)` (`i1`): `a` gets `d`, `b` gets `(T + conj(a), F)` (operands
//!   in program order) when `b` is a defined value in every lane ([`defined`]);
//!   `or(a, b)` the same with `(T, F + disj(a))`, since `b` matters only where
//!   `a` is false.
//! - a phi: the facts whose definition strictly dominates the phi's block
//!   (`gb != b`), and what the branches above say in the block the value comes
//!   from.
//! - a pure per-lane operation that cannot trap or touch neighbor lanes: `d` on
//!   every operand; any other: nothing.
//!
//! Every operand also gets what the branches above its reader say ([`branch_facts`]):
//! the lanes that run a block are those its branches let in. Not the operand of an
//! operation that takes other lanes' values (waves, quads, derivatives). The coordinates of
//! a read get those facts alone, not `d`: a lane whose result nobody wants still reads, and
//! must not do so from a place it did not read before.
//!
//! Every transfer only adds facts up to [`MAX_SET`], computing a sound,
//! deterministic post-fixpoint (work-list order matters only when [`MAX_SET`]
//! saturates, and termination is guaranteed because each value's demand strictly
//! shrinks).

use super::super::{Bin, Cast, Func, Module, Op, Term, TypeDef, V, for_each_operand};
use super::{Effect, dominates, map_operands};

const MAX_SET: usize = 32;
/// How deep a mask made of masks is followed.
const DEPTH: u8 = 24;

/// Small sorted set of `i1` instruction ids; an insert into a full set is
/// dropped (fewer facts: still exact).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Set {
    items: [u32; MAX_SET],
    len: u8,
}

impl Set {
    const EMPTY: Self = Self {
        items: [0; MAX_SET],
        len: 0,
    };

    fn as_slice(&self) -> &[u32] {
        &self.items[..self.len as usize]
    }

    fn contains(&self, id: u32) -> bool {
        self.as_slice().binary_search(&id).is_ok()
    }

    fn insert(&mut self, id: u32) {
        if let Err(pos) = self.as_slice().binary_search(&id)
            && (self.len as usize) < MAX_SET
        {
            let len = self.len as usize;
            self.items.copy_within(pos..len, pos + 1);
            self.items[pos] = id;
            self.len += 1;
        }
    }

    /// The leaves of `v`'s tree of `bin` (`and` or `or`), at most [`DEPTH`] deep.
    fn leaves(insts: &[super::super::Inst], v: V, bin: Bin) -> Self {
        let mut out = Self::EMPTY;
        let mut stack = [(v, DEPTH); 32];
        let mut sp = 1usize;
        while sp > 0 {
            sp -= 1;
            let (cur, depth) = stack[sp];
            let V::Inst(id) = cur else { continue };
            match insts[id as usize].op {
                Op::Bin(b, x, y) if b == bin && depth > 0 && sp + 2 <= stack.len() => {
                    stack[sp] = (y, depth - 1);
                    stack[sp + 1] = (x, depth - 1);
                    sp += 2;
                }
                _ => out.insert(id),
            }
        }
        out
    }

    fn intersect(self, other: Self) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            if other.contains(id) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }

    fn union(mut self, other: Self) -> Self {
        for &id in other.as_slice() {
            self.insert(id);
        }
        self
    }

    fn filter_dom(self, def_block: &[usize], idom: &[usize], b: usize) -> Self {
        let mut out = Self::EMPTY;
        for &id in self.as_slice() {
            let gb = def_block[id as usize];
            if gb != usize::MAX && gb != b && dominates(idom, gb, b) {
                out.items[out.len as usize] = id;
                out.len += 1;
            }
        }
        out
    }
}

/// What is known where a value is read: `None` = not read at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Facts {
    t: Set,
    f: Set,
}

impl Facts {
    const NONE: Self = Self {
        t: Set::EMPTY,
        f: Set::EMPTY,
    };

    fn union(self, other: Self) -> Self {
        Self {
            t: self.t.union(other.t),
            f: self.f.union(other.f),
        }
    }

    fn known(&self) -> bool {
        self.t.len > 0 || self.f.len > 0
    }
}

fn join(a: Option<Facts>, b: Facts) -> Facts {
    match a {
        None => b,
        Some(a) => Facts {
            t: a.t.intersect(b.t),
            f: a.f.intersect(b.f),
        },
    }
}

type Insts = [super::super::Inst];

fn implied_true(insts: &Insts, v: V, s: &Set, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if s.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match insts[id as usize].op {
        Op::Bin(Bin::And, a, b) => {
            implied_true(insts, a, s, depth - 1) && implied_true(insts, b, s, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_true(insts, a, s, depth - 1) || implied_true(insts, b, s, depth - 1)
        }
        _ => false,
    }
}

/// `v` is false: one of its `and` leaves is a known-false value, all of its
/// `or` leaves are, or it is `xor(x, true)` with `x` known true.
fn implied_false(m: &Module, v: V, d: &Facts, depth: u8) -> bool {
    let V::Inst(id) = v else { return false };
    if d.f.contains(id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::And, a, b) => {
            implied_false(m, a, d, depth - 1) || implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Or, a, b) => {
            implied_false(m, a, d, depth - 1) && implied_false(m, b, d, depth - 1)
        }
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            (is_true(m, b) && implied_true(&m.insts, a, &d.t, depth - 1))
                || (is_true(m, a) && implied_true(&m.insts, b, &d.t, depth - 1))
        }
        _ => false,
    }
}

/// `v` is the `i1` constant `true`.
fn is_true(m: &Module, v: V) -> bool {
    match v {
        V::Const(c) => matches!(
            m.consts.get(c as usize),
            Some((t, super::super::Const::Int(k)))
                if matches!(m.types[t.0 as usize], TypeDef::Int(1)) && (*k & 1) != 0
        ),
        _ => false,
    }
}

/// `x` when `c` is `xor(x, true)` of type `i1`, that is `not x`.
fn negated(m: &Module, c: V) -> Option<V> {
    let V::Inst(id) = c else { return None };
    let inst = &m.insts[id as usize];
    match inst.op {
        Op::Bin(Bin::Xor, a, b) if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(1)) => {
            if is_true(m, b) {
                Some(a)
            } else if is_true(m, a) {
                Some(b)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn implied_cond(m: &Module, c: V, d: &Facts) -> Option<bool> {
    if !d.known() {
        return None;
    }
    if implied_true(&m.insts, c, &d.t, DEPTH) {
        Some(true)
    } else if implied_false(m, c, d, DEPTH) {
        Some(false)
    } else {
        None
    }
}

/// `c` itself first (a set that is full keeps it), then its leaves.
fn atoms(insts: &Insts, c: V, bin: Bin) -> Set {
    let mut s = Set::EMPTY;
    if let V::Inst(id) = c {
        s.insert(id);
    }
    s.union(Set::leaves(insts, c, bin))
}

/// Where `c` is true: `c` and its `and` leaves are true; when `c` is
/// `not x`, `x` and its `or` leaves are false.
fn arm_true(m: &Module, d: Facts, c: V) -> Facts {
    let f = match negated(m, c) {
        Some(x) => d.f.union(atoms(&m.insts, x, Bin::Or)),
        None => d.f,
    };
    Facts {
        t: d.t.union(atoms(&m.insts, c, Bin::And)),
        f,
    }
}

/// Where `c` is false: `c` and its `or` leaves are false; when `c` is
/// `not x`, `x` is true.
fn arm_false(m: &Module, d: Facts, c: V) -> Facts {
    let mut t = d.t;
    if let Some(V::Inst(x)) = negated(m, c) {
        t.insert(x);
    }
    Facts {
        t,
        f: d.f.union(atoms(&m.insts, c, Bin::Or)),
    }
}

/// An `i1` `and` or `or`: the operation and its operands.
fn is_i1_and_or(m: &Module, i: u32) -> Option<(Bin, V, V)> {
    match m.insts[i as usize].op {
        Op::Bin(bin @ (Bin::And | Bin::Or), a, b)
            if matches!(m.types[m.insts[i as usize].ty.0 as usize], TypeDef::Int(1)) =>
        {
            Some((bin, a, b))
        }
        _ => None,
    }
}

/// What the second operand of `bin(first, second)` may assume: `first` is
/// true where an `and`'s second operand matters, false where an `or`'s does.
fn second_arm(m: &Module, bin: Bin, d: Facts, first: V) -> Facts {
    if bin == Bin::And {
        arm_true(m, d, first)
    } else {
        arm_false(m, d, first)
    }
}

fn can_propagate(m: &Module, funcs: &[Func], effects: &[Effect], i: u32) -> bool {
    let inst = &m.insts[i as usize];
    match &inst.op {
        Op::Bin(op, _, _) => match m.types[inst.ty.0 as usize] {
            TypeDef::Float | TypeDef::Double => {
                matches!(op, Bin::Add | Bin::Sub | Bin::Mul | Bin::SDiv | Bin::URem)
            }
            TypeDef::Int(_) => {
                !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem)
            }
            _ => false,
        },
        Op::Cast(cast, _) => matches!(
            cast,
            Cast::Trunc
                | Cast::ZExt
                | Cast::SExt
                | Cast::UiToFp
                | Cast::SiToFp
                | Cast::FpToUi
                | Cast::FpToSi
                | Cast::Bitcast
        ),
        Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => true,
        Op::Call(f, args) => {
            if effects[*f as usize] != Effect::Pure {
                return false;
            }
            let name = funcs[*f as usize].name.as_str();
            let name = name.strip_prefix("dx.op.").unwrap_or(name);
            m.is_speculatable_pure_call(name, args)
        }
        _ => false,
    }
}

/// Whether an operation reads or writes for its own lane alone, at operands of its own.
fn own_lane_access(m: &Module, effects: &[Effect], i: u32) -> bool {
    match &m.insts[i as usize].op {
        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
        Op::Call(f, _) => {
            let name = m.funcs[*f as usize].name.as_str();
            let base = name.strip_prefix("dx.op.").unwrap_or(name).split('.').next().unwrap_or("");
            matches!(effects[*f as usize], Effect::Reads | Effect::Writes)
                && matches!(
                    base,
                    "textureLoad" | "sampleLevel" | "sampleCmpLevelZero" | "textureGather" | "textureGatherCmp"
                        | "bufferLoad" | "rawBufferLoad" | "textureStore" | "bufferStore" | "rawBufferStore"
                )
        }
        _ => false,
    }
}

/// Which instructions give a defined value in every lane, whatever the lane holds: not an
/// undefined constant, a shift by the width or more or a whole division, nor what is computed
/// of one. What is read, from memory or another lane, is defined, and so is a float made an
/// integer: D3D's conversions saturate, which the lowering counts on.
fn defined(m: &Module, effects: &[Effect], order: &[usize]) -> Vec<bool> {
    let mut ok = vec![true; m.insts.len()];
    loop {
        let mut changed = false;
        for &b in order {
            for &i in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
                if !ok[i as usize] {
                    continue;
                }
                let inst = &m.insts[i as usize];
                let whole = matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_));
                let (mut holds, computed) = match &inst.op {
                    Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, by) => {
                        let bits = m.int_bits(inst.ty).unwrap_or(0);
                        (m.unsigned_max(*by, bits, 4) < u64::from(bits), true)
                    }
                    Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) if whole => (false, true),
                    Op::Call(f, args) => {
                        let name = m.funcs[*f as usize].name.as_str();
                        let name = name.strip_prefix("dx.op.").unwrap_or(name);
                        let pure = effects[*f as usize] == Effect::Pure;
                        (true, pure && m.is_speculatable_pure_call(name, args))
                    }
                    Op::Load(_) | Op::Gep(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => (true, false),
                    _ => (true, true),
                };
                if computed && holds {
                    for_each_operand(&inst.op, |v| {
                        holds &= match v {
                            V::Inst(j) => ok[j as usize],
                            V::Const(c) => !matches!(m.consts[c as usize].1, super::super::Const::Undef),
                            _ => true,
                        };
                    });
                }
                if !holds {
                    ok[i as usize] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return ok;
        }
    }
}

/// What a way from block `p` to block `b` adds to the facts `d` of `p`, in each lane that goes
/// it: the branch's condition and, of a vote, every lane's own (all held, or none did). A pixel's
/// helper lanes run on without a vote of their own: there (`votes` false) a vote says nothing.
fn along(m: &Module, d: Facts, p: usize, b: usize, votes: bool) -> Facts {
    let Some(Term::CondBr(c, t, f)) = m.blocks[p].term else { return d };
    if t == f {
        return d;
    }
    let vote = |name: &str| match c {
        V::Inst(i) if votes => match &m.insts[i as usize].op {
            Op::Call(f, args) if m.funcs[*f as usize].name == name => args.last().copied(),
            _ => None,
        },
        _ => None,
    };
    if b == t {
        let d = arm_true(m, d, c);
        vote("dx.op.waveAllTrue").map_or(d, |x| arm_true(m, d, x))
    } else {
        let d = arm_false(m, d, c);
        vote("dx.op.waveAnyTrue").map_or(d, |x| arm_false(m, d, x))
    }
}

/// Per block, what the branches on every way to it say in each lane that runs it.
fn branch_facts(m: &Module, tree: &super::Tree, votes: bool) -> Vec<Facts> {
    let mut facts = vec![Facts::NONE; m.blocks.len()];
    for &b in tree.order.iter().skip(1) {
        facts[b] = match tree.preds[b][..] {
            [p] => along(m, facts[p], p, b, votes),
            _ => facts[tree.idom[b]],
        };
    }
    facts
}

impl Module {
    /// Monotone guarded-demand simplification over `select` chains and `and`/`or` guards.
    pub(super) fn simplify_guarded_uses(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let effects = self.effects();
        let mut def_block = vec![usize::MAX; self.insts.len()];
        // Where each value is made, in program order: of an `and`'s two sides the one made first
        // is the outer mask, as the lowering nests them.
        let mut place = vec![0u32; self.insts.len()];
        let mut count = 0;
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                def_block[i as usize] = b;
                count += 1;
                place[i as usize] = count;
            }
        }
        let place = |v: V| match v {
            V::Inst(i) => place[i as usize],
            _ => 0,
        };

        let defined = defined(self, &effects, &tree.order);
        let defined = |m: &Self, v: V| match v {
            V::Inst(i) => defined[i as usize],
            V::Const(c) => !matches!(m.consts[c as usize].1, super::super::Const::Undef),
            _ => true,
        };
        let votes = !self.funcs.iter().any(|f| f.name.starts_with("dx.op.storeOutput"));
        let branches = branch_facts(self, &tree, votes);
        // What the operands of `i` (no select, `and`, `or` or phi) may assume.
        let handed = |m: &Self, i: u32, d: Facts| {
            if can_propagate(m, &m.funcs, &effects, i) {
                d.union(branches[def_block[i as usize]])
            } else if own_lane_access(m, &effects, i) {
                branches[def_block[i as usize]]
            } else {
                Facts::NONE
            }
        };

        let mut demand: Vec<Option<Facts>> = vec![None; self.insts.len()];
        let mut in_work = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let push = |demand: &mut [Option<Facts>],
                    in_work: &mut [bool],
                    work: &mut Vec<u32>,
                    v: V,
                    d: Facts| {
            if let V::Inst(idx) = v {
                let u = idx as usize;
                if def_block[u] != usize::MAX {
                    let merged = join(demand[u], d);
                    if Some(merged) != demand[u] {
                        demand[u] = Some(merged);
                        if !in_work[u] {
                            in_work[u] = true;
                            work.push(idx);
                        }
                    }
                }
            }
        };

        for &b in &tree.order {
            for &i in &self.blocks[b].body {
                if self.has_effect(&effects, i) {
                    push(&mut demand, &mut in_work, &mut work, V::Inst(i), Facts::NONE);
                }
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
            }
        }

        while let Some(i) = work.pop() {
            in_work[i as usize] = false;
            let Some(own) = demand[i as usize] else { continue };
            let d = own.union(branches[def_block[i as usize]]);
            if let Some((bin, a, b)) = is_i1_and_or(self, i) {
                let (first, second) = if place(a) <= place(b) { (a, b) } else { (b, a) };
                let sd = if defined(self, second) {
                    second_arm(self, bin, d, first)
                } else {
                    d
                };
                // Once a fact set is full the queue order decides which facts
                // survive: `and` queues its operands by place, `or` in operand
                // order as every other operation does.
                let (da, db) = if a == first { (d, sd) } else { (sd, d) };
                if bin == Bin::And {
                    push(&mut demand, &mut in_work, &mut work, first, d);
                    push(&mut demand, &mut in_work, &mut work, second, sd);
                } else {
                    push(&mut demand, &mut in_work, &mut work, a, da);
                    push(&mut demand, &mut in_work, &mut work, b, db);
                }
                continue;
            }
            match &self.insts[i as usize].op {
                &Op::Select(c, t, f) => {
                    if let Some(want) = implied_cond(self, c, &d) {
                        push(&mut demand, &mut in_work, &mut work, c, Facts::NONE);
                        push(&mut demand, &mut in_work, &mut work, if want { t } else { f }, d);
                    } else {
                        push(&mut demand, &mut in_work, &mut work, c, d);
                        let td = arm_true(self, d, c);
                        let fd = arm_false(self, d, c);
                        push(&mut demand, &mut in_work, &mut work, t, td);
                        push(&mut demand, &mut in_work, &mut work, f, fd);
                    }
                }
                Op::Phi(inc) => {
                    let pb = def_block[i as usize];
                    let prop = Facts {
                        t: own.t.filter_dom(&def_block, &tree.idom, pb),
                        f: own.f.filter_dom(&def_block, &tree.idom, pb),
                    };
                    for &(v, p) in inc {
                        let prop = along(self, prop.union(branches[p]), p, pb, votes);
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    }
                }
                op => {
                    let prop = handed(self, i, own);
                    for_each_operand(op, |v| {
                        push(&mut demand, &mut in_work, &mut work, v, prop);
                    });
                }
            }
        }

        let (true_k, false_k) = (self.bool(true), self.bool(false));
        let subst = |m: &Module, mut v: V, d: &Facts| -> V {
            if !d.known() {
                return v;
            }
            while let V::Inst(s) = v
                && let Op::Select(c, t, f) = m.insts[s as usize].op
                && let Some(want) = implied_cond(m, c, d)
            {
                v = if want { t } else { f };
            }
            match implied_cond(m, v, d) {
                Some(true) => true_k,
                Some(false) => false_k,
                None => v,
            }
        };
        let mut changed = false;

        // Phis first, then bodies in reverse dominator order and reverse
        // instruction order: every consumer reads a select's operands before
        // that select is rewritten.
        for &b in &tree.order {
            for n in 0..self.blocks[b].phis.len() {
                let p = self.blocks[b].phis[n];
                let Some(d) = demand[p as usize] else { continue };
                let pd = Facts {
                    t: d.t.filter_dom(&def_block, &tree.idom, b),
                    f: d.f.filter_dom(&def_block, &tree.idom, b),
                };
                let Op::Phi(ref inc) = self.insts[p as usize].op else {
                    continue;
                };
                let mut updated: Option<Vec<(V, usize)>> = None;
                for (idx, &(v, p)) in inc.iter().enumerate() {
                    let nv = subst(self, v, &along(self, pd.union(branches[p]), p, b, votes));
                    if nv != v {
                        updated.get_or_insert_with(|| inc.clone())[idx].0 = nv;
                    }
                }
                if let Some(buf) = updated {
                    self.insts[p as usize].op = Op::Phi(buf);
                    changed = true;
                }
            }
        }

        for &b in tree.order.iter().rev() {
            for n in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[n];
                let Some(own) = demand[i as usize] else { continue };
                let d = own.union(branches[b]);
                if let Some((bin, a, b2)) = is_i1_and_or(self, i) {
                    let (a_first, first, second) =
                        if place(a) <= place(b2) { (true, a, b2) } else { (false, b2, a) };
                    let sd = if defined(self, second) {
                        second_arm(self, bin, d, first)
                    } else {
                        d
                    };
                    let nfirst = subst(self, first, &d);
                    let nsecond = subst(self, second, &sd);
                    let (na, nb) = if a_first {
                        (nfirst, nsecond)
                    } else {
                        (nsecond, nfirst)
                    };
                    if (na, nb) != (a, b2) {
                        self.insts[i as usize].op = Op::Bin(bin, na, nb);
                        changed = true;
                    }
                    continue;
                }
                match self.insts[i as usize].op {
                    Op::Select(c, t, f) => {
                        if let Some(want) = implied_cond(self, c, &branches[b]) {
                            // One way in every lane that runs the block.
                            if t != f {
                                let v = subst(self, if want { t } else { f }, &d);
                                self.insts[i as usize].op = Op::Select(c, v, v);
                                changed = true;
                            }
                            continue;
                        }
                        if implied_cond(self, c, &d).is_some() {
                            // The consumers unwrap `i` directly.
                            continue;
                        }
                        let td = arm_true(self, d, c);
                        let fd = arm_false(self, d, c);
                        let nc = subst(self, c, &d);
                        let nt = subst(self, t, &td);
                        let nf = subst(self, f, &fd);
                        if (nc, nt, nf) != (c, t, f) {
                            self.insts[i as usize].op = Op::Select(nc, nt, nf);
                            changed = true;
                        }
                    }
                    _ => {
                        let d = handed(self, i, own);
                        if !d.known() {
                            continue;
                        }
                        let mut op = self.insts[i as usize].op.clone();
                        let mut inst_changed = false;
                        map_operands(&mut op, |v| {
                            let nv = subst(self, v, &d);
                            inst_changed |= nv != v;
                            nv
                        });
                        if inst_changed {
                            self.insts[i as usize].op = op;
                            changed = true;
                        }
                    }
                }
            }
        }
        changed
    }
}
