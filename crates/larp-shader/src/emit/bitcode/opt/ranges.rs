//! Unsigned value ranges, from GimzzyLarp v5's D2 `LDSRANGE` pass (`emit/bitcode/d2.rs`,
//! `pass_ldsrange`, GPL-3.0-or-later): over the dominator tree, each integer gets the range
//! its operands, the thread's place in the group and the branches taken into its block allow;
//! an unsigned compare those ranges decide becomes its answer, and a `umin` or `umax` one
//! side always wins becomes that side (the bounds checks of LDS and table indices).

use std::collections::HashMap;

use super::*;

const DXOP_FLATTENED_TID: u64 = 96;
const DXOP_THREAD_ID_IN_GROUP: u64 = 95;
const DXOP_WAVE_LANE_INDEX: u64 = 111;
const DXOP_COUNTBITS: u64 = 31;
const DXOP_UMAX: u64 = 39;
const DXOP_UMIN: u64 = 40;

impl Module {
    fn dx_name(&self, f: u32) -> &str {
        let name = self.funcs.get(f as usize).map_or("", |func| func.name.as_str());
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    fn call_opcode(&self, args: &[V]) -> Option<u64> {
        self.int_k(*args.first()?).map(|(_, k)| k)
    }

    /// Drops what `repl` replaces and makes every use read the replacement.
    fn apply_rewrites(&mut self, repl: &[Option<V>]) {
        for blk in &mut self.blocks {
            blk.phis.retain(|&p| repl[p as usize].is_none());
            blk.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = blk.term {
                blk.term = Some(Term::CondBr(resolve(repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for blk in blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(repl, v));
            }
        }
    }

    /// The folds ([`FOLD`]); whether anything changed.
    pub(super) fn fold_ranges(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let tree = self.dominator_tree();
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        let threads = self.threads;
        // The host (an RTX 5080) runs waves of 32 lanes, `WaveSize(32)` or not.
        let max_wave: u64 = 32;

        // Scoped ranges for SSA instructions during dominator-tree walk.
        let mut ranges: HashMap<V, URange> = HashMap::new();
        let yes = self.bool(true);
        let no = self.bool(false);

        enum Step {
            Enter(usize),
            Leave(Vec<(V, Option<URange>)>),
        }
        let mut steps = vec![Step::Enter(0)];

        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(undo) => {
                    for (v, old) in undo.into_iter().rev() {
                        match old {
                            Some(r) => {
                                ranges.insert(v, r);
                            }
                            None => {
                                ranges.remove(&v);
                            }
                        }
                    }
                    continue;
                }
            };

            let mut undo: Vec<(V, Option<URange>)> = Vec::new();

            // Dominator branch-condition refinement: single predecessor with CondBr.
            if let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.refine_from_cond(c, b == t, &mut ranges, &mut undo, 4);
            }

            let mut set_range = |ranges: &mut HashMap<V, URange>, v: V, r: URange| {
                let prev = ranges.insert(v, r);
                undo.push((v, prev));
            };

            // Phis: union incoming ranges when all incoming values already have
            // known ranges (acyclic joins); loop phis stay full-width unless
            // counted ([`Module::counted_range`]) or refined by a dominating guard.
            let phis = self.blocks[b].phis.clone();
            for p in phis {
                let Some(bits) = self.int_bits(self.insts[p as usize].ty) else {
                    continue;
                };
                let Op::Phi(inc) = &self.insts[p as usize].op else {
                    continue;
                };
                let mut acc: Option<URange> = None;
                let mut all_known = !inc.is_empty();
                for &(v, _) in inc {
                    let v = resolve(&repl, v);
                    if let Some(r) = self.range_of(v, &ranges) {
                        acc = Some(match acc {
                            None => r,
                            Some(a) => a.union(r),
                        });
                    } else {
                        all_known = false;
                        break;
                    }
                }
                let r = if all_known {
                    acc.unwrap_or_else(|| URange::full(bits))
                } else {
                    self.counted_range(p, b, bits).unwrap_or_else(|| URange::full(bits))
                };
                set_range(&mut ranges, V::Inst(p), r);
            }

            let body = self.blocks[b].body.clone();
            for i in body {
                let inst_ty = self.insts[i as usize].ty;
                let op = self.insts[i as usize].op.clone();
                match op {
                    Op::Cmp(p, a, b_val) if (pred::EQ..=pred::IULE).contains(&p) => {
                        let (a, b_val) = (resolve(&repl, a), resolve(&repl, b_val));
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                            && let Some(holds) = eval_ucmp_range(p, ra, rb)
                        {
                            repl[i as usize] = Some(if holds { yes } else { no });
                            changed = true;
                            continue;
                        }
                    }
                    // The low bits of a value that has no other.
                    Op::Bin(Bin::And, x, y) => {
                        let (x, y) = (resolve(&repl, x), resolve(&repl, y));
                        let whole = [(x, y), (y, x)].into_iter().find(|&(x, k)| {
                            self.int_k(k).is_some_and(|(_, k)| {
                                k & k.wrapping_add(1) == 0 && self.range_of(x, &ranges).is_some_and(|r| r.hi <= k)
                            })
                        });
                        if let Some((x, _)) = whole {
                            repl[i as usize] = Some(x);
                            changed = true;
                            continue;
                        }
                    }
                    Op::Call(f, ref args) if self.dx_name(f) == "binary.i32" && args.len() == 3 => {
                        let opcode = self.call_opcode(args);
                        let a = resolve(&repl, args[1]);
                        let b_val = resolve(&repl, args[2]);
                        if let (Some(ra), Some(rb)) =
                            (self.range_of(a, &ranges), self.range_of(b_val, &ranges))
                        {
                            if opcode == Some(DXOP_UMIN) {
                                if ra.hi <= rb.lo {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.hi <= ra.lo {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            } else if opcode == Some(DXOP_UMAX) {
                                if ra.lo >= rb.hi {
                                    repl[i as usize] = Some(a);
                                    changed = true;
                                    continue;
                                }
                                if rb.lo >= ra.hi {
                                    repl[i as usize] = Some(b_val);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                    _ => {}
                }

                if let Some(bits) = self.int_bits(inst_ty) {
                    let r = self.compute_inst_range(i, bits, &repl, &ranges, threads, max_wave);
                    set_range(&mut ranges, V::Inst(i), r);
                }
            }

            steps.push(Step::Leave(undo));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }

        if changed {
            self.apply_rewrites(&repl);
        }
        changed
    }

    /// The range of loop phi `p` of block `header` of `bits` bits where it counts: it starts at
    /// a constant, its next value is it plus a constant step, and the one back edge's block
    /// leaves the loop when that next value equals a constant end (a compare EQ or NE) that
    /// the steps reach from the start, or is past an end (unsigned). The phi then holds the start
    /// up to the end less a step, or up to the end (an exit elsewhere only stops it earlier).
    fn counted_range(&self, p: u32, header: usize, bits: u32) -> Option<URange> {
        let Op::Phi(inc) = &self.insts[p as usize].op else {
            return None;
        };
        let &[x, y] = &inc[..] else {
            return None;
        };
        [(x, y), (y, x)].into_iter().find_map(|((start, _), (next, latch))| {
            let (_, first) = self.int_k(start)?;
            let V::Inst(n) = next else {
                return None;
            };
            let Op::Bin(Bin::Add, a, k) = self.insts[n as usize].op else {
                return None;
            };
            let step = if a == V::Inst(p) {
                self.int_k(k)?.1
            } else if k == V::Inst(p) {
                self.int_k(a)?.1
            } else {
                return None;
            };
            let Some(Term::CondBr(V::Inst(c), taken, not_taken)) = self.blocks[latch].term else {
                return None;
            };
            let Op::Cmp(pr, l, r) = self.insts[c as usize].op else {
                return None;
            };
            let (_, end) = self.int_k(r)?;
            let (leaves, stays) = match pr {
                pred::EQ | pred::IUGT | pred::IUGE => (taken, not_taken),
                pred::NE | pred::IULE | pred::IULT => (not_taken, taken),
                _ => return None,
            };
            // A loop left once the next value is past a limit: the header holds the start or
            // a value that was not. (No wrap: the limit and a step more fit the type.)
            if !matches!(pr, pred::EQ | pred::NE) {
                let most = if matches!(pr, pred::IUGT | pred::IULE) { Some(end) } else { end.checked_sub(1) }?;
                let counts = l == next && stays == header && leaves != header && step > 0;
                return (counts && most.checked_add(step)? <= mask(bits))
                    .then(|| URange::interval(bits, first, most.max(first)));
            }
            let counts = l == next
                && stays == header
                && leaves != header
                && step > 0
                && end > first
                && (end - first).is_multiple_of(step);
            counts.then(|| URange::interval(bits, first, end - step))
        })
    }

    fn range_of(&self, v: V, ranges: &HashMap<V, URange>) -> Option<URange> {
        if let Some((bits, k)) = self.int_k(v) {
            return Some(URange::constant(bits, k));
        }
        ranges.get(&v).copied()
    }

    fn refine_from_cond(
        &self,
        cond: V,
        holds: bool,
        ranges: &mut HashMap<V, URange>,
        undo: &mut Vec<(V, Option<URange>)>,
        depth: u32,
    ) {
        if depth == 0 {
            return;
        }
        let V::Inst(i) = cond else { return };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.refine_from_cond(a, true, ranges, undo, depth - 1);
                self.refine_from_cond(b, true, ranges, undo, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.refine_from_cond(a, false, ranges, undo, depth - 1);
                self.refine_from_cond(b, false, ranges, undo, depth - 1);
            }
            Op::Cmp(p, a, b) if (pred::EQ..=pred::IULE).contains(&p) => {
                let eff_p = if holds { p } else { invert_ucmp(p) };
                let (var, k_bits, k, pred_eff) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((bits, k))) => (a, bits, k, eff_p),
                    (Some((bits, k)), None) => (b, bits, k, swap_ucmp(eff_p)),
                    _ => return,
                };
                let cur = self
                    .range_of(var, ranges)
                    .unwrap_or_else(|| URange::full(k_bits));
                let refined = match pred_eff {
                    pred::IULT if k > 0 => cur.intersect(URange::interval(k_bits, 0, k - 1)),
                    pred::IULE => cur.intersect(URange::interval(k_bits, 0, k)),
                    pred::IUGE => cur.intersect(URange::interval(k_bits, k, mask(k_bits))),
                    pred::IUGT if k < mask(k_bits) => {
                        cur.intersect(URange::interval(k_bits, k + 1, mask(k_bits)))
                    }
                    pred::EQ => cur.intersect(URange::constant(k_bits, k)),
                    _ => None,
                };
                if let Some(nr) = refined
                    && nr != cur
                {
                    let prev = ranges.insert(var, nr);
                    undo.push((var, prev));
                }
            }
            _ => {}
        }
    }

    fn compute_inst_range(
        &self,
        i: u32,
        bits: u32,
        repl: &[Option<V>],
        ranges: &HashMap<V, URange>,
        threads: Option<[u32; 3]>,
        max_wave: u64,
    ) -> URange {
        let full = URange::full(bits);
        let get = |v: V| -> URange {
            let v = resolve(repl, v);
            self.range_of(v, ranges)
                .unwrap_or_else(|| URange::full(self.int_bits(self.type_of(v)).unwrap_or(bits)))
        };
        let m = mask(bits);
        match &self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                let (ra, rb) = (get(*a), get(*b));
                match op {
                    Bin::Add => {
                        if u128::from(ra.hi) + u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo + rb.lo, ra.hi + rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::Sub => {
                        if ra.lo >= rb.hi {
                            URange::interval(bits, ra.lo - rb.hi, ra.hi - rb.lo)
                        } else {
                            full
                        }
                    }
                    Bin::Mul => {
                        if u128::from(ra.hi) * u128::from(rb.hi) <= u128::from(m) {
                            URange::interval(bits, ra.lo * rb.lo, ra.hi * rb.hi)
                        } else {
                            full
                        }
                    }
                    Bin::And => {
                        let kz = (ra.known_zeros | rb.known_zeros) & m;
                        let ko = ra.known_ones & rb.known_ones & m;
                        let max_by_bits = m & !kz;
                        let hi = ra.hi.min(rb.hi).min(max_by_bits);
                        let lo = ko.min(hi);
                        URange {
                            bits,
                            lo,
                            hi,
                            known_zeros: kz | known_zeros_from_hi(bits, hi),
                            known_ones: ko,
                        }
                    }
                    Bin::Or => {
                        let pos_a = m & !ra.known_zeros;
                        let pos_b = m & !rb.known_zeros;
                        if (pos_a & pos_b) == 0 {
                            // Disjoint bits: exact sum!
                            URange {
                                bits,
                                lo: ra.lo + rb.lo,
                                hi: (ra.hi + rb.hi).min(m),
                                known_zeros: (ra.known_zeros & rb.known_zeros) & m,
                                known_ones: (ra.known_ones | rb.known_ones) & m,
                            }
                        } else {
                            let kz = (ra.known_zeros & rb.known_zeros) & m;
                            let ko = (ra.known_ones | rb.known_ones) & m;
                            let hi = (m & !kz).min(m);
                            let lo = ra.lo.max(rb.lo).max(ko).min(hi);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: kz,
                                known_ones: ko,
                            }
                        }
                    }
                    Bin::Shl => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            if (u128::from(ra.hi) << s) <= u128::from(m) {
                                let lo = ra.lo << s;
                                let hi = ra.hi << s;
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo,
                                    hi,
                                    known_zeros: ((ra.known_zeros << s)
                                        | low_zeros
                                        | known_zeros_from_hi(bits, hi))
                                        & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            } else {
                                let low_zeros = if s == 0 { 0 } else { (1u64 << s) - 1 };
                                URange {
                                    bits,
                                    lo: 0,
                                    hi: m & !low_zeros,
                                    known_zeros: ((ra.known_zeros << s) | low_zeros) & m,
                                    known_ones: (ra.known_ones << s) & m,
                                }
                            }
                        } else {
                            full
                        }
                    }
                    Bin::LShr => {
                        if rb.lo == rb.hi && rb.lo < u64::from(bits) {
                            let s = rb.lo as u32;
                            let lo = ra.lo >> s;
                            let hi = ra.hi >> s;
                            let high_zeros = m & !(m >> s);
                            URange {
                                bits,
                                lo,
                                hi,
                                known_zeros: ((ra.known_zeros >> s)
                                    | high_zeros
                                    | known_zeros_from_hi(bits, hi))
                                    & m,
                                known_ones: (ra.known_ones >> s) & m,
                            }
                        } else {
                            URange::interval(bits, 0, ra.hi)
                        }
                    }
                    Bin::UDiv if rb.lo >= 1 => URange::interval(bits, ra.lo / rb.hi, ra.hi / rb.lo),
                    Bin::URem if rb.lo >= 1 => {
                        URange::interval(bits, 0, ra.hi.min(rb.hi.saturating_sub(1)))
                    }
                    _ => full,
                }
            }
            Op::Cast(Cast::ZExt, x) => {
                let rx = get(*x);
                URange::interval(bits, rx.lo, rx.hi)
            }
            Op::Cast(Cast::Trunc, x) => {
                let rx = get(*x);
                if rx.hi <= m {
                    URange::interval(bits, rx.lo, rx.hi)
                } else {
                    full
                }
            }
            Op::Select(c, t, f) => {
                let mut rt = get(*t);
                let mut rf = get(*f);
                // Recognize inline bounds-clamp select: `select (x < K), x, fallback`.
                let c = resolve(repl, *c);
                let (t_r, f_r) = (resolve(repl, *t), resolve(repl, *f));
                if let V::Inst(ci) = c
                    && let Op::Cmp(p, ca, cb) = self.insts[ci as usize].op
                    && (pred::IUGT..=pred::IULE).contains(&p)
                    && let Some((_, k)) = self.int_k(cb)
                {
                    if ca == t_r {
                        if p == pred::IULT && k > 0 {
                            rt.hi = rt.hi.min(k - 1);
                            rt.lo = rt.lo.min(rt.hi);
                        } else if p == pred::IULE {
                            rt.hi = rt.hi.min(k);
                            rt.lo = rt.lo.min(rt.hi);
                        }
                    }
                    if ca == f_r {
                        if p == pred::IUGE && k > 0 {
                            rf.hi = rf.hi.min(k - 1);
                            rf.lo = rf.lo.min(rf.hi);
                        } else if p == pred::IUGT {
                            rf.hi = rf.hi.min(k);
                            rf.lo = rf.lo.min(rf.hi);
                        }
                    }
                }
                rt.union(rf)
            }
            Op::Call(f, args) => {
                let name = self.dx_name(*f);
                let opcode = self.call_opcode(args);
                if name == "flattenedThreadIdInGroup.i32" && opcode == Some(DXOP_FLATTENED_TID) {
                    if let Some(t) = threads {
                        let total = u64::from(t[0]) * u64::from(t[1]) * u64::from(t[2]);
                        if total >= 1 {
                            return URange::interval(bits, 0, (total - 1).min(m));
                        }
                    }
                } else if name == "threadIdInGroup.i32"
                    && opcode == Some(DXOP_THREAD_ID_IN_GROUP)
                    && let Some(t) = threads
                    && let Some((_, comp)) = args.get(1).and_then(|&v| self.int_k(v))
                    && (comp as usize) < 3
                {
                    let dim = u64::from(t[comp as usize]);
                    if dim >= 1 {
                        return URange::interval(bits, 0, (dim - 1).min(m));
                    }
                } else if name == "waveGetLaneIndex" && opcode == Some(DXOP_WAVE_LANE_INDEX) {
                    return URange::interval(bits, 0, max_wave.saturating_sub(1).min(m));
                } else if name == "binary.i32" && args.len() == 3 {
                    let ra = get(args[1]);
                    let rb = get(args[2]);
                    if opcode == Some(DXOP_UMIN) {
                        return URange::interval(bits, ra.lo.min(rb.lo), ra.hi.min(rb.hi));
                    }
                    if opcode == Some(DXOP_UMAX) {
                        return URange::interval(bits, ra.lo.max(rb.lo), ra.hi.max(rb.hi));
                    }
                } else if name == "unaryBits.i32"
                    && args.len() == 2
                    && opcode == Some(DXOP_COUNTBITS)
                {
                    return URange::interval(bits, 0, 32);
                }
                full
            }
            _ => full,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct URange {
    bits: u32,
    lo: u64,
    hi: u64,
    known_zeros: u64,
    known_ones: u64,
}

impl URange {
    fn full(bits: u32) -> Self {
        let m = mask(bits);
        Self {
            bits,
            lo: 0,
            hi: m,
            known_zeros: 0,
            known_ones: 0,
        }
    }

    fn constant(bits: u32, k: u64) -> Self {
        let m = mask(bits);
        let k = k & m;
        Self {
            bits,
            lo: k,
            hi: k,
            known_zeros: m & !k,
            known_ones: k,
        }
    }

    fn interval(bits: u32, lo: u64, hi: u64) -> Self {
        let m = mask(bits);
        let lo = lo.min(m);
        let hi = hi.min(m).max(lo);
        Self {
            bits,
            lo,
            hi,
            known_zeros: known_zeros_from_hi(bits, hi),
            known_ones: if lo == hi { lo } else { 0 },
        }
    }

    fn union(self, other: Self) -> Self {
        let lo = self.lo.min(other.lo);
        let hi = self.hi.max(other.hi);
        Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros & other.known_zeros)
                | known_zeros_from_hi(self.bits, hi),
            known_ones: self.known_ones & other.known_ones,
        }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo > hi {
            return None;
        }
        Some(Self {
            bits: self.bits,
            lo,
            hi,
            known_zeros: (self.known_zeros
                | other.known_zeros
                | known_zeros_from_hi(self.bits, hi))
                & mask(self.bits),
            known_ones: (self.known_ones | other.known_ones) & mask(self.bits),
        })
    }
}

fn known_zeros_from_hi(bits: u32, hi: u64) -> u64 {
    let m = mask(bits);
    if hi == 0 {
        return m;
    }
    let lead = hi.leading_zeros();
    let keep = if lead == 0 {
        u64::MAX
    } else {
        u64::MAX >> lead
    };
    m & !keep
}

fn invert_ucmp(p: u8) -> u8 {
    match p {
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        _ => p,
    }
}

fn swap_ucmp(p: u8) -> u8 {
    match p {
        pred::IUGT => pred::IULT,
        pred::IULT => pred::IUGT,
        pred::IUGE => pred::IULE,
        pred::IULE => pred::IUGE,
        _ => p,
    }
}

fn eval_ucmp_range(p: u8, a: URange, b: URange) -> Option<bool> {
    match p {
        pred::IULT => {
            if a.hi < b.lo {
                Some(true)
            } else if a.lo >= b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IULE => {
            if a.hi <= b.lo {
                Some(true)
            } else if a.lo > b.hi {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGT => {
            if a.lo > b.hi {
                Some(true)
            } else if a.hi <= b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::IUGE => {
            if a.lo >= b.hi {
                Some(true)
            } else if a.hi < b.lo {
                Some(false)
            } else {
                None
            }
        }
        pred::EQ => {
            if a.hi < b.lo || b.hi < a.lo {
                Some(false)
            } else if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo {
                Some(true)
            } else {
                None
            }
        }
        pred::NE => eval_ucmp_range(pred::EQ, a, b).map(|e| !e),
        _ => None,
    }
}
