//! [`super::FOLD`]: a waterfall loop is one pass (`Module::collapse_waterfalls`). After Bandaid's
//! reverter rule 4 (`opt/revert.rs`, `revert_waterfall`), for the loops this lowering writes.
//!
//! The console compiler runs an instruction that wants one value for the whole wave (a descriptor
//! taken from a table at an offset) once per distinct value where the lanes hold different ones:
//! read the first lane's value, serve the lanes that hold the same, go round with the rest. The
//! descriptor loads whose loop the lowering can prove are one access already (`resource::Waterfall`);
//! the others reach the module as loops of one block (or of three, below), in two forms:
//!
//! - every lane (`first_lane` with no guard): `r = WaveReadLaneFirst(v)`; a lane leaves when
//!   `r == v` (for each of several values, where the loop compares several);
//! - some lanes (the loop inside a branch the lowering made a guard): the block carries `todo`,
//!   a lane's "still to do", from the guard; a pass's value is `v` of the lowest lane still to do,
//!   `p = select(any, WaveReadLaneAt(v, FirstbitLo(WaveActiveBallot(todo))), WaveReadLaneFirst(v))`;
//!   a lane goes round while `todo` and `p != v`, and is then still to do.
//!
//! In a pixel program the value compared is `select(IsHelperLane, v, p)` (`helper_reads_own`): the
//! wave operations leave helper lanes out, so a helper lane takes its own value and leaves in the
//! first pass. Each value the loop carries is `select(served, new, old)`, `served` being the
//! compares (and `todo`); the lowering's bound on the passes may still be there, a count compared
//! with a limit of 128 or more.
//!
//! Why one pass is the same. The lane the pass's value is read from holds that value, so it is
//! served and leaves: every pass takes at least one lane out, there are no more passes than lanes
//! (128 at most on any host), and the bound is never what ends the loop. A lane that takes part is
//! served in exactly one pass, the one where the pass's value is its own (in a helper lane, the
//! first), which is the pass it leaves in; until then its carried values are the ones from before
//! the loop. A lane that does not take part leaves after the first pass with its carried values as
//! they came in, and its body ran on the first pass's value. So with a body that computes the same
//! from the same operands whenever it runs, and changes nothing, every value of a lane's last pass
//! (the only one read after the loop) is what the block computes once with
//!
//! - the pass's value `select(takes part, v, the first pass's value)`: `v` itself where every lane
//!   takes part, else the loop's own expression with `todo` as it was before the loop;
//! - each carried value `select(takes part, new, value from before)`.
//!
//! What steers the loop (the count, the ballot of the lanes still to do, and what is made of them)
//! differs between the passes in ways one pass does not keep, so none of it may be read after the
//! loop or reach a carried value. No lane makes a descriptor from a value no lane made one from
//! before; the descriptors made from the pass's value are marked as differing between lanes.
//!
//! A sample that takes its level from the quad's coordinates (and a screen derivative) reads the
//! other lanes of its quad. In the loop that is defined by D3D in the first pass alone: a later
//! pass runs with lanes of the quad gone, where the console still reads their registers. Such an
//! instruction is taken only with operands (but its views) that are the same in every pass, made
//! before the loop or of such values alone: the one pass then computes, in every lane, what the
//! first pass computed and the console computes in all of them.
//!
//! The loop of three blocks is the same loop with a branch in it: the head branches round a block
//! (a load through a descriptor, where the table's entry may be none) to the block that goes
//! round. The wave is read in the head, where every lane of the pass is; the side block and the
//! joins after it are part of what a pass computes for a lane, a join being of its values and of
//! the branch that chose between them. One pass then takes, in each lane, the branch the lane's
//! last pass took.
//!
//! Left as loops: the ones the lanes leave together (`WaveAnyTrue` of "still to do" in the
//! branch), whose result every lane reads from the wave's last pass and not from its own.
//!
//! A collapsed loop over some lanes inside the body leaves `select(guard, own, fallback)`, with
//! `fallback` the value in the lowest lane where `guard` holds; where `guard` is this loop's
//! `served`, that select is `own` in a lane's own pass, and in a lane that does not take part the
//! value of the first lane that does, in the loop's first pass and in the one pass alike (that lane
//! is served in the first pass, and is the lowest that takes part).

use super::{Bin, Effect, Inst, Module, Op, Term, TypeDef, V, effect, for_each_operand, map_operands, pred, resolve};

/// The lowering's bound on a loop's passes is at least this where it is still there: a wave has no
/// more lanes, so a waterfall has no more passes.
const MOST_LANES: u64 = 128;

/// A value a waterfall loop compares with a lane's own.
struct Pass {
    /// `WaveReadLaneFirst(own)`, or the read of the lowest lane still to do.
    inst: u32,
    own: V,
    /// The "still to do" its ballot is of, and whether the ballot's second word is read.
    of: Option<(V, bool)>,
}

/// A waterfall loop that one pass replaces.
struct Plan {
    /// The loop's head, and the block that goes round (the head itself in a loop of one block).
    block: usize,
    latch: usize,
    exit: usize,
    /// The "still to do" join and its value from before the loop: the lanes that take part.
    todo: Option<(u32, V)>,
    /// The pass counter of the lowering's bound, and counts whose bound is gone already.
    counters: Vec<(u32, V)>,
    passes: Vec<(u32, V)>,
    /// The carried joins and their values from before the loop.
    carried: Vec<(u32, V)>,
    /// Each `select(served, new, old)` of a carried value: `(select, new, value from before)`.
    taken: Vec<(u32, V, V)>,
    /// What an inner loop over some lanes left, where every lane's last pass is its own:
    /// `(select, own)`.
    owns: Vec<(u32, V)>,
    /// Descriptors made in the block from what differs between the lanes now.
    handles: Vec<u32>,
}

/// What a waterfall loop's branch is made of: the compares of the pass's values, the "still to
/// do" join, the bound's compare. A condition over them is a truth table, one bit per assignment.
struct Atoms {
    of: Vec<u32>,
}

impl Atoms {
    fn all(&self) -> u64 {
        if self.of.len() >= 6 { u64::MAX } else { (1u64 << (1u32 << self.of.len())) - 1 }
    }

    /// The table of atom `k` alone.
    fn atom(&self, k: usize) -> u64 {
        let mut t = 0u64;
        for a in 0..1u32 << self.of.len() {
            if a >> k & 1 != 0 {
                t |= 1 << a;
            }
        }
        t
    }
}

impl Module {
    fn wf_is_i1(&self, v: V) -> bool {
        matches!(self.types[self.type_of(v).0 as usize], TypeDef::Int(1))
    }

    /// The `dx.op` call `v` of the function `name`: its operation and its other operands.
    fn wf_dx(&self, v: V, name: &str) -> Option<(u64, &[V])> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        if self.funcs[*f as usize].name != name {
            return None;
        }
        Some((self.int_k(*args.first()?)?.1, &args[1..]))
    }

    /// `w != 0` as `c`: the instruction and `w`.
    fn wf_not_zero(&self, c: V) -> Option<(u32, V)> {
        let V::Inst(ci) = c else { return None };
        match self.insts[ci as usize].op {
            Op::Cmp(pred::NE, w, zero) if self.int_k(zero) == Some((32, 0)) => Some((ci, w)),
            Op::Cmp(pred::NE, zero, w) if self.int_k(zero) == Some((32, 0)) => Some((ci, w)),
            _ => None,
        }
    }

    /// Word `n` of a lane ballot as `w`: the extract, the ballot and what it is of.
    fn wf_ballot_word(&self, w: V, n: u32) -> Option<([u32; 2], V)> {
        let V::Inst(wi) = w else { return None };
        let Op::Extract(ballot, k) = self.insts[wi as usize].op else { return None };
        let V::Inst(bi) = ballot else { return None };
        let Some((116, [of])) = self.wf_dx(ballot, "dx.op.waveActiveBallot") else { return None };
        (k == n).then_some(([wi, bi], *of))
    }

    /// `x` as `FirstbitLo(w)`.
    fn wf_lowest_bit(&self, x: V, w: V) -> Option<u32> {
        let V::Inst(xi) = x else { return None };
        matches!(self.wf_dx(x, "dx.op.unaryBits.i32"), Some((32, [y])) if *y == w).then_some(xi)
    }

    /// `any` as "a lane where `of` holds is running" and `lane` as "the lowest such lane", from
    /// `WaveActiveBallot(of)` as `first_lane` in `lower.rs` writes them: from the ballot's first
    /// word alone in a module of 32-lane waves (the second is folded away there), else from its
    /// first two. `(of, the instructions, whether from two words)`.
    fn wf_lowest_lane(&self, any: V, lane: V) -> Option<(V, Vec<u32>, bool)> {
        if let Some((any_i, lo)) = self.wf_not_zero(any) {
            let ([word_i, ballot_i], of) = self.wf_ballot_word(lo, 0)?;
            return Some((of, vec![any_i, word_i, ballot_i, self.wf_lowest_bit(lane, lo)?], false));
        }
        let V::Inst(any_i) = any else { return None };
        let Op::Bin(Bin::Or, x, y) = self.insts[any_i as usize].op else { return None };
        let V::Inst(lane_i) = lane else { return None };
        let Op::Select(c, low, high) = self.insts[lane_i as usize].op else { return None };
        let (in_lo, in_hi) = if c == x { (x, y) } else { (y, x) };
        if c != in_lo {
            return None;
        }
        let ((lo_i, lo), (hi_i, hi)) = (self.wf_not_zero(in_lo)?, self.wf_not_zero(in_hi)?);
        let V::Inst(high_i) = high else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[high_i as usize].op else { return None };
        let high_of = match (self.int_k(a), self.int_k(b)) {
            (Some((32, 32)), None) => b,
            (None, Some((32, 32))) => a,
            _ => return None,
        };
        let (([w0, b0], of), ([w1, b1], of1)) = (self.wf_ballot_word(lo, 0)?, self.wf_ballot_word(hi, 1)?);
        if of != of1 {
            return None;
        }
        let parts = vec![
            any_i,
            lo_i,
            hi_i,
            lane_i,
            high_i,
            w0,
            b0,
            w1,
            b1,
            self.wf_lowest_bit(low, lo)?,
            self.wf_lowest_bit(high_of, hi)?,
        ];
        Some((of, parts, true))
    }

    /// `p` as "what `x` is in the lowest lane where `of` holds, and in the wave's first lane where
    /// it holds in none": `select(any, WaveReadLaneAt(x, select(any, lowest lane, _)),
    /// WaveReadLaneFirst(x))`. `(x, of, the instructions it is made of with p among them, whether
    /// the ballot's second word is read)`.
    fn wf_lane_read(&self, p: V) -> Option<(V, V, Vec<u32>, bool)> {
        let V::Inst(pi) = p else { return None };
        let Op::Select(any, at, first) = self.insts[pi as usize].op else { return None };
        let (V::Inst(at_i), V::Inst(first_i)) = (at, first) else { return None };
        let Some((117, [read, lane])) = self.wf_dx(at, "dx.op.waveReadLaneAt.i32") else { return None };
        let V::Inst(lane_i) = *lane else { return None };
        let Op::Select(lane_any, lowest, _) = self.insts[lane_i as usize].op else { return None };
        let Some((118, [first_of])) = self.wf_dx(first, "dx.op.waveReadLaneFirst.i32") else { return None };
        if read != first_of || lane_any != any {
            return None;
        }
        let (of, mut made_of, wide) = self.wf_lowest_lane(any, lowest)?;
        made_of.extend([pi, at_i, first_i, lane_i]);
        Some((*read, of, made_of, wide))
    }

    /// `w` as a pass's value of the lane's own `own`: the first lane's, or the lowest lane's
    /// still to do; in a pixel program, behind the select that gives a helper lane its own.
    fn wf_pass(&self, w: V, own: V) -> Option<Pass> {
        let p = if self.pixel {
            let V::Inst(wi) = w else { return None };
            let Op::Select(helper, mine, p) = self.insts[wi as usize].op else { return None };
            if mine != own || !matches!(self.wf_dx(helper, "dx.op.isHelperLane.i1"), Some((221, []))) {
                return None;
            }
            p
        } else {
            w
        };
        let V::Inst(inst) = p else { return None };
        if matches!(self.wf_dx(p, "dx.op.waveReadLaneFirst.i32"), Some((118, [x])) if *x == own) {
            return Some(Pass { inst, own, of: None });
        }
        let (x, of, _, wide) = self.wf_lane_read(p)?;
        (x == own).then_some(Pass { inst, own, of: Some((of, wide)) })
    }

    /// The compare `i` as "the pass's value is the lane's own": the pass, and whether the
    /// compare is the opposite.
    fn wf_match(&self, i: u32) -> Option<(Pass, bool)> {
        let (not, a, b) = match self.insts[i as usize].op {
            Op::Cmp(pred::EQ, a, b) => (false, a, b),
            Op::Cmp(pred::NE, a, b) => (true, a, b),
            _ => return None,
        };
        self.wf_pass(a, b).or_else(|| self.wf_pass(b, a)).map(|p| (p, not))
    }

    /// The compare `i` as the lowering's bound on the passes of the loop of head `l`, `count + 1 < limit` or
    /// its opposite `count + 1 >= limit`: the counter's join, and whether it is the opposite.
    fn wf_bound(&self, i: u32, l: usize, latch: usize) -> Option<(u32, bool)> {
        let (not, next, limit) = match self.insts[i as usize].op {
            Op::Cmp(pred::IULT, next, limit) => (false, next, limit),
            Op::Cmp(pred::IUGE, next, limit) => (true, next, limit),
            _ => return None,
        };
        if self.int_k(limit).is_none_or(|k| k.0 != 32 || k.1 < MOST_LANES) {
            return None;
        }
        let V::Inst(ni) = next else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[ni as usize].op else { return None };
        let phi = match (self.int_k(a), self.int_k(b)) {
            (Some((32, 1)), None) => b,
            (None, Some((32, 1))) => a,
            _ => return None,
        };
        let V::Inst(pi) = phi else { return None };
        if !self.blocks[l].phis.contains(&pi) {
            return None;
        }
        let Op::Phi(incoming) = &self.insts[pi as usize].op else { return None };
        let ok = incoming.len() == 2
            && incoming.iter().all(|&(value, from)| if from == latch { value == next } else { self.int_k(value) == Some((32, 0)) });
        ok.then_some((pi, not))
    }

    /// The join `p` of a loop's head as a count nothing but itself reads: `p + k` round the loop.
    fn wf_count(&self, p: u32, latch: usize) -> bool {
        let Op::Phi(incoming) = &self.insts[p as usize].op else { return false };
        incoming.iter().filter(|x| x.1 == latch).all(|&(back, _)| {
            matches!(back, V::Inst(n) if matches!(self.insts[n as usize].op,
                Op::Bin(Bin::Add, a, b) if (a == V::Inst(p) && self.int_k(b).is_some()) || (b == V::Inst(p) && self.int_k(a).is_some())))
        })
    }

    /// The leaves of the condition `v`: what its `and`s, `or`s, `xor`s and selects in the loop
    /// `l` are of (twelve at most).
    fn wf_leaves(&self, v: V, l: &[usize], def_block: &[usize], leaves: &mut Vec<u32>, seen: &mut Vec<u32>) -> bool {
        let V::Inst(i) = v else { return self.int_k(v).is_some() };
        if seen.contains(&i) {
            return true;
        }
        seen.push(i);
        if l.contains(&def_block[i as usize]) && self.wf_is_i1(v) && !self.blocks[l[0]].phis.contains(&i) {
            match self.insts[i as usize].op {
                Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => {
                    return self.wf_leaves(a, l, def_block, leaves, seen) && self.wf_leaves(b, l, def_block, leaves, seen);
                }
                Op::Select(c, a, b) => {
                    return self.wf_leaves(c, l, def_block, leaves, seen)
                        && self.wf_leaves(a, l, def_block, leaves, seen)
                        && self.wf_leaves(b, l, def_block, leaves, seen);
                }
                _ => {}
            }
        }
        leaves.push(i);
        leaves.len() <= 12
    }

    /// The truth table of the condition `v` over `atoms`, if it is made of them alone.
    fn wf_table(&self, v: V, l: &[usize], def_block: &[usize], atoms: &Atoms, depth: u32) -> Option<u64> {
        let all = atoms.all();
        let V::Inst(i) = v else {
            return match self.int_k(v)? {
                (1, 0) => Some(0),
                (1, _) => Some(all),
                _ => None,
            };
        };
        if let Some(k) = atoms.of.iter().position(|&a| a == i) {
            return Some(atoms.atom(k));
        }
        if depth == 0 || !l.contains(&def_block[i as usize]) || !self.wf_is_i1(v) {
            return None;
        }
        let t = |x: V| self.wf_table(x, l, def_block, atoms, depth - 1);
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, a, b) => Some(t(a)? & t(b)?),
            Op::Bin(Bin::Or, a, b) => Some(t(a)? | t(b)?),
            Op::Bin(Bin::Xor, a, b) => Some((t(a)? ^ t(b)?) & all),
            Op::Select(c, a, b) => {
                let c = t(c)?;
                Some((c & t(a)?) | (!c & all & t(b)?))
            }
            _ => None,
        }
    }

    /// Whether instruction `i` of a waterfall's body computes the same from the same operands
    /// whenever and for whichever lanes it runs, and changes nothing: arithmetic, a lane's own
    /// index and kind, and reads through the `dx.op` calls that only read. Not group memory
    /// (another thread may write it between two passes), not anything that looks at other lanes;
    /// what reads the lane's quad only where `invariant` holds of its operands.
    fn wf_repeatable(&self, i: u32, invariant: impl Fn(V) -> bool) -> bool {
        match &self.insts[i as usize].op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let func = &self.funcs[*f as usize];
                let name = func.name.strip_prefix("dx.op.").unwrap_or(&func.name);
                let code = args.first().and_then(|&code| self.int_k(code)).map(|k| k.1);
                if name == "waveGetLaneIndex" {
                    return code == Some(111);
                }
                if name.starts_with("wave") || name.starts_with("quad") || !matches!(effect(func), Effect::Pure | Effect::Reads) {
                    return false;
                }
                // Sample, SampleBias, SampleCmp, CalculateLOD, the four derivatives, SampleCmpBias.
                let Some(code) = code else { return false };
                if !matches!(code, 60 | 61 | 64 | 81 | 83..=86 | 255) {
                    return true;
                }
                let view = |x: V| {
                    self.wf_dx(x, "dx.op.annotateHandle").is_some() || self.wf_dx(x, "dx.op.createHandleFromHeap").is_some()
                };
                self.pixel && args[1..].iter().all(|&x| view(x) || invariant(x))
            }
            _ => false,
        }
    }

    /// The loop of head `l`, where it is one block, or three: the head, a block the lanes of a
    /// pass run or not (a load through a descriptor that may be none), and the block they meet
    /// in, which goes round. `(the blocks, the condition of the last, where it leaves to, whether
    /// it goes round where the condition holds)`.
    fn wf_loop(&self, l: usize, preds: &[Vec<usize>]) -> Option<(Vec<usize>, V, usize, bool)> {
        let round = |term: Option<Term>| match term {
            Some(Term::CondBr(c, t, f)) if t == l && f != l => Some((c, f, true)),
            Some(Term::CondBr(c, t, f)) if f == l && t != l => Some((c, t, false)),
            _ => None,
        };
        if let Some((c, exit, stays_on)) = round(self.blocks[l].term) {
            return Some((vec![l], c, exit, stays_on));
        }
        let Some(Term::CondBr(_, t, f)) = self.blocks[l].term else { return None };
        let goes_to = |a: usize, b: usize| matches!(self.blocks[a].term, Some(Term::Br(x)) if x == b);
        let (side, meet) = if goes_to(t, f) { (t, f) } else { (f, t) };
        let three = goes_to(side, meet)
            && side != meet
            && preds[side] == [l]
            && self.blocks[side].phis.is_empty()
            && preds[meet].len() == 2
            && preds[meet].contains(&l)
            && preds[meet].contains(&side);
        if !three {
            return None;
        }
        let (c, exit, stays_on) = round(self.blocks[meet].term)?;
        Some((vec![l, side, meet], c, exit, stays_on))
    }

    /// The waterfall loop of head `l`, if one pass replaces it exactly.
    fn wf_plan(&self, l: usize, preds: &[Vec<usize>], def_block: &[usize], used_outside: &[bool]) -> Option<Plan> {
        let (region, cond, exit, stays_on) = self.wf_loop(l, preds)?;
        let region = &region[..];
        let latch = region[region.len() - 1];
        let block = &self.blocks[l];
        let inside = |i: u32| region.contains(&def_block[i as usize]);
        let first_lane = |i: u32| matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.waveReadLaneFirst.i32");
        if !block.body.iter().any(|&i| first_lane(i)) {
            return None;
        }
        // From here on it is a loop around a first-lane read. What it computes, in order: the
        // head's instructions, the side block's, the joins and the instructions of the last.
        let body: Vec<u32> =
            block.body.iter().chain(region[1..].iter().flat_map(|&b| self.blocks[b].phis.iter().chain(&self.blocks[b].body))).copied().collect();
        // Read outside the loop.
        let read_after;
        let used_outside = if region.len() == 1 {
            used_outside
        } else {
            let mut used = vec![false; self.insts.len()];
            for (b, other) in self.blocks.iter().enumerate() {
                if region.contains(&b) {
                    continue;
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = other.term {
                    used[c as usize] = true;
                }
                for &i in other.phis.iter().chain(&other.body) {
                    for_each_operand(&self.insts[i as usize].op, |x| {
                        if let V::Inst(d) = x {
                            used[d as usize] = true;
                        }
                    });
                }
            }
            read_after = used;
            &read_after[..]
        };
        let (mut leaves, mut seen) = (Vec::new(), Vec::new());
        if !self.wf_leaves(cond, region, def_block, &mut leaves, &mut seen) {
            return None;
        }
        let (mut passes, mut matches, mut todo, mut bound) = (Vec::<Pass>::new(), Vec::new(), None, None);
        let mut atoms = Atoms { of: Vec::new() };
        let mut at = 0;
        while at < leaves.len() {
            let leaf = leaves[at];
            at += 1;
            if !inside(leaf) {
                return None;
            }
            if block.phis.contains(&leaf) {
                if todo.replace(leaf).is_some() {
                    return None;
                }
            } else if let Some((pass, not)) = self.wf_match(leaf) {
                // The wave is read in the head, where every lane of the pass is.
                if def_block[pass.inst as usize] != l {
                    return None;
                }
                passes.push(pass);
                matches.push((atoms.of.len(), not));
            } else if let Some((counter, not)) = self.wf_bound(leaf, l, latch) {
                if bound.replace((atoms.of.len(), counter, not)).is_some() {
                    return None;
                }
            } else {
                return None;
            }
            atoms.of.push(leaf);
        }
        if passes.is_empty() || atoms.of.len() > 6 {
            return None;
        }
        let all = atoms.all();
        // served: every compare holds (and the lane was still to do).
        let mut served = all;
        for &(k, not) in &matches {
            served &= if not { !atoms.atom(k) & all } else { atoms.atom(k) };
        }
        let todo_at = todo.map(|phi| atoms.of.iter().position(|&a| a == phi).expect("an atom"));
        if let Some(k) = todo_at {
            served &= atoms.atom(k);
        }
        // The passes are all of one kind, over the one "still to do".
        let wide = passes[0].of.map(|(_, wide)| wide);
        for pass in &passes {
            match (pass.of, todo) {
                (None, None) => {}
                (Some((of, w)), Some(phi)) if of == V::Inst(phi) && Some(w) == wide => {}
                _ => return None,
            }
        }
        let table = self.wf_table(cond, region, def_block, &atoms, 16)?;
        let stays = if stays_on { table } else { !table & all };
        // A lane goes round while it is to do and was not served, and the bound allows.
        let mut goes_on = !served & all;
        if let Some(k) = todo_at {
            goes_on &= atoms.atom(k);
        }
        if let Some((k, _, not)) = bound {
            goes_on &= if not { !atoms.atom(k) & all } else { atoms.atom(k) };
        }
        // One way in, one way round.
        if stays != goes_on || preds[l].len() != 2 || !preds[l].contains(&latch) {
            return None;
        }
        let incoming = |p: u32| -> Option<(V, V)> {
            let Op::Phi(incoming) = &self.insts[p as usize].op else { return None };
            let before = incoming.iter().find(|&&(_, from)| from != latch)?.0;
            let back = incoming.iter().find(|&&(_, from)| from == latch)?.0;
            (incoming.len() == 2).then_some((before, back))
        };
        let mut plan = Plan {
            block: l,
            latch,
            exit,
            todo: None,
            counters: Vec::new(),
            passes: passes.iter().map(|p| (p.inst, p.own)).collect(),
            carried: Vec::new(),
            taken: Vec::new(),
            owns: Vec::new(),
            handles: Vec::new(),
        };
        if let Some((_, counter, _)) = bound {
            plan.counters.push((counter, incoming(counter)?.0));
        }
        if let Some(phi) = todo {
            let (held, back) = incoming(phi)?;
            // Still to do after a pass that keeps the lane: true (what the others carry round
            // is never read; the join's value after the loop is the one of the lane's last pass).
            let next = self.wf_table(back, region, def_block, &atoms, 16)?;
            if stays & !next != 0 {
                return None;
            }
            plan.todo = Some((phi, held));
        }
        for &p in &block.phis {
            if Some(p) == todo || plan.counters.iter().any(|&(c, _)| c == p) {
                continue;
            }
            let (before, back) = incoming(p)?;
            if self.wf_count(p, latch) {
                plan.counters.push((p, before));
                continue;
            }
            plan.carried.push((p, before));
            if back == V::Inst(p) {
                continue;
            }
            let V::Inst(s) = back else { return None };
            if !inside(s) || block.phis.contains(&s) {
                return None;
            }
            let Op::Select(take, a, b) = self.insts[s as usize].op else { return None };
            let take = self.wf_table(take, region, def_block, &atoms, 16)?;
            if take == served && b == V::Inst(p) {
                plan.taken.push((s, a, before));
            } else if take == !served & all && a == V::Inst(p) {
                plan.taken.push((s, b, before));
            } else {
                return None;
            }
        }
        // What an inner loop over some lanes left: `select(guard, own, f)`, `f` the value in the
        // lowest lane where the guard holds, the guard this loop's "served".
        let (mut owns, mut fallbacks, mut reads) = (Vec::new(), Vec::new(), Vec::new());
        for &i in &body {
            let Op::Select(guard, own, fallback) = self.insts[i as usize].op else { continue };
            if self.wf_table(guard, region, def_block, &atoms, 16) != Some(served) {
                continue;
            }
            let Some((x, of, parts, w)) = self.wf_lane_read(fallback) else { continue };
            if of != guard || x != own || parts.iter().any(|&part| def_block[part as usize] != l) || wide.is_some_and(|wide| wide != w) {
                continue;
            }
            owns.push(i);
            fallbacks.extend(parts);
            reads.push(x);
        }
        if plan.passes.iter().any(|&(p, _)| fallbacks.contains(&p)) {
            return None;
        }
        // The body: what steers the loop (everything computed from `todo`, the counter or the
        // other lanes) and what a pass computes for a lane. The second must not read the first,
        // but the carried selects their condition. A join where the lanes meet is of its values
        // and of the head's branch, which chose between them.
        let way = match block.term {
            Some(Term::CondBr(way, ..)) if region.len() > 1 => Some(way),
            _ => None,
        };
        let n = self.insts.len();
        let (mut steering, mut from_pass, mut invariant) = (vec![false; n], vec![false; n], vec![false; n]);
        for phi in todo.into_iter().chain(plan.counters.iter().map(|&(c, _)| c)) {
            steering[phi as usize] = true;
        }
        let is = |set: &[bool], x: V| matches!(x, V::Inst(d) if set[d as usize]);
        for &i in &body {
            let op = &self.insts[i as usize].op;
            if plan.passes.iter().any(|&(p, _)| p == i) {
                from_pass[i as usize] = true;
                continue;
            }
            if fallbacks.contains(&i) {
                continue;
            }
            if owns.contains(&i) {
                let Op::Select(_, own, _) = *op else { unreachable!("a select") };
                if is(&steering, own) {
                    return None;
                }
                continue;
            }
            if let Some(&(_, new, _)) = plan.taken.iter().find(|&&(s, ..)| s == i) {
                if is(&steering, new) {
                    return None;
                }
                continue;
            }
            let lanes = matches!(op, Op::Call(f, _) if matches!(
                self.funcs[*f as usize].name.as_str(),
                "dx.op.waveActiveBallot" | "dx.op.waveReadLaneAt.i32" | "dx.op.waveReadLaneFirst.i32"
            ));
            if lanes && def_block[i as usize] != l {
                return None;
            }
            let same = |x: V| match x {
                V::Inst(d) => !inside(d) || invariant[d as usize],
                _ => true,
            };
            let join = matches!(op, Op::Phi(_));
            if !lanes && !join && !self.wf_repeatable(i, same) {
                return None;
            }
            let (mut steers, mut passes, mut every) = (lanes, false, !lanes);
            let mut read = |x: V| {
                steers |= is(&steering, x);
                passes |= is(&from_pass, x);
                every &= same(x);
            };
            for_each_operand(op, &mut read);
            if let Some(way) = way.filter(|_| join) {
                read(way);
            }
            if steers {
                steering[i as usize] = true;
            } else if passes {
                from_pass[i as usize] = true;
            } else if every {
                invariant[i as usize] = true;
            }
        }
        // A lane's own value is the same in every pass.
        for &x in plan.passes.iter().map(|(_, own)| own).chain(&reads) {
            if matches!(x, V::Inst(d) if inside(d) && !invariant[d as usize]) {
                return None;
            }
        }
        // An instruction of a fallback is read by its read and its select's third place alone.
        // In a pixel program a pass's value is read by the helper lanes' select alone.
        for &i in block.phis.iter().chain(&body) {
            let inner = fallbacks.contains(&i);
            let mut place = 0;
            let mut bad = false;
            for_each_operand(&self.insts[i as usize].op, |x| {
                let V::Inst(d) = x else {
                    place += 1;
                    return;
                };
                if fallbacks.contains(&d) && !inner && !(owns.contains(&i) && place == 2) {
                    bad = true;
                }
                if self.pixel && plan.passes.iter().any(|&(p, _)| p == d) {
                    let helper = matches!(self.insts[i as usize].op, Op::Select(h, _, p) if p == x && self.wf_dx(h, "dx.op.isHelperLane.i1").is_some());
                    bad |= !(helper && place == 2);
                }
                place += 1;
            });
            if bad {
                return None;
            }
        }
        if fallbacks.iter().any(|&i| used_outside[i as usize]) || (self.pixel && plan.passes.iter().any(|&(p, _)| used_outside[p as usize])) {
            return None;
        }
        // Nothing that steers the loop is read after it. `todo` itself is, in a lane's last pass,
        // what it was before the loop.
        if body.iter().any(|&i| steering[i as usize] && used_outside[i as usize]) || plan.counters.iter().any(|&(c, _)| used_outside[c as usize]) {
            return None;
        }
        if todo.is_none() {
            // Every lane's last pass is its own: what an inner loop left is the lane's own.
            for &i in &owns {
                let Op::Select(_, own, _) = self.insts[i as usize].op else { unreachable!("a select") };
                plan.owns.push((i, own));
            }
        }
        for &i in &body {
            if let Some((218, [index, ..])) = self.wf_dx(V::Inst(i), "dx.op.createHandleFromHeap")
                && matches!(*index, V::Inst(d) if inside(d) && !invariant[d as usize])
            {
                plan.handles.push(i);
            }
        }
        Some(plan)
    }

    /// One round: every waterfall loop [`Self::wf_plan`] accepts becomes its body, once.
    fn collapse_waterfalls_once(&mut self) -> bool {
        let reached = self.reached();
        let preds = self.dominator_tree().preds;
        let mut def_block = vec![usize::MAX; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            for &i in block.phis.iter().chain(&block.body) {
                def_block[i as usize] = b;
            }
        }
        let mut used_outside = vec![false; self.insts.len()];
        for (b, block) in self.blocks.iter().enumerate() {
            if let Some(Term::CondBr(V::Inst(c), ..)) = block.term {
                used_outside[c as usize] |= def_block[c as usize] != b;
            }
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |x| {
                    if let V::Inst(d) = x {
                        used_outside[d as usize] |= def_block[d as usize] != b;
                    }
                });
            }
        }
        let mut plans = Vec::new();
        for l in 0..self.blocks.len() {
            if !reached[l] {
                continue;
            }
            plans.extend(self.wf_plan(l, &preds, &def_block, &used_outside));
        }
        if plans.is_empty() {
            return false;
        }
        let differs = self.bool(true);
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for plan in plans {
            let l = plan.block;
            let every = plan.todo.is_none_or(|(_, held)| self.int_k(held) == Some((1, 1)));
            for &(p, own) in &plan.passes {
                if every {
                    repl[p as usize] = Some(own);
                    continue;
                }
                // The first pass's value, then the pass's value itself: the lane's own where it
                // takes part.
                let (_, held) = plan.todo.expect("some lanes");
                let Inst { ty, op } = self.insts[p as usize].clone();
                let first_pass = self.insts.len() as u32;
                self.insts.push(Inst { ty, op });
                repl.push(None);
                let at = self.blocks[l].body.iter().position(|&i| i == p).expect("the pass's value is in the block");
                self.blocks[l].body.insert(at, first_pass);
                self.insts[p as usize].op = Op::Select(held, own, V::Inst(first_pass));
            }
            for &(s, new, before) in &plan.taken {
                match plan.todo {
                    Some((_, held)) if !every => self.insts[s as usize].op = Op::Select(held, new, before),
                    _ => repl[s as usize] = Some(new),
                }
            }
            for &(own, value) in &plan.owns {
                repl[own as usize] = Some(value);
            }
            for &(phi, before) in &plan.carried {
                repl[phi as usize] = Some(before);
            }
            if let Some((phi, held)) = plan.todo {
                repl[phi as usize] = Some(held);
            }
            for &(counter, before) in &plan.counters {
                repl[counter as usize] = Some(before);
            }
            for &i in &plan.handles {
                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                    args[3] = differs;
                }
            }
            self.blocks[l].phis.clear();
            self.blocks[plan.latch].term = Some(Term::Br(plan.exit));
        }
        // A carried value's replacement may itself be a carried value of the same or another loop.
        for block in &mut self.blocks {
            block.body.retain(|&i| repl[i as usize].is_none());
            if let Some(Term::CondBr(c, t, f)) = block.term {
                block.term = Some(Term::CondBr(resolve(&repl, c), t, f));
            }
        }
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for block in blocks {
            for &i in block.phis.iter().chain(&block.body) {
                map_operands(&mut insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`super::FOLD`]: waterfall loops become one pass each, a loop around another once the
    /// inner one is its body. Returns whether one changed.
    pub(super) fn collapse_waterfalls(&mut self) -> bool {
        if self.blocks.is_empty() || !self.funcs.iter().any(|f| f.name == "dx.op.waveReadLaneFirst.i32") {
            return false;
        }
        let mut changed = false;
        while self.collapse_waterfalls_once() {
            changed = true;
            // A loop that held the collapsed one is one block now.
            self.merge_linear_blocks();
        }
        changed
    }
}
