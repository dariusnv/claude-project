//! Legacy multiplies as plain ones, and the program run again as it was where that shows.
//!
//! The console's legacy multiply gives `+0` where a factor is zero. Written out it is a product,
//! two compares, an `or` and a select, about three times a plain product on an RTX 5080 whichever
//! way it is spelt. It differs from the plain product in two cases only: the sign of a zero, which
//! `FMad(x, y, +0.0)` gives as the console does, and `0 * Inf` or `0 * NaN`, which are NaN.
//!
//! A NaN stays one through sums, products and most functions. So the program runs with plain
//! products and tests for a NaN only where one could be lost: a compare, a minimum, a conversion,
//! an address, an output. Where a test hits, what the lane made so far may be wrong, and at its
//! end the program runs once more with the guards ([`Module::redo_on_nan`]). Without a hit every
//! value was the console's. A program with operations that cannot be done twice is cut at them, and
//! each part between ([`Module::parts`]) is run and tested by itself. Measured on a program of
//! multiply-adds: 0.438 ms guarded, 0.142 ms this way, 0.135 ms with no test at all.
//!
//! What cannot be repeated or taken back:
//! - a discard, and a store to a buffer or a texture, run only while no test has hit; the second
//!   run does those left out, and the others again with the same values;
//! - atomics, barriers, counters and the counts of a mesh program's outputs lie between the parts,
//!   and so do stores where the program also reads memory it can write;
//! - a loop whose exit a wrong value could decide ends once a test has hit;
//! - wave operations give the same in the second run only if the whole wave makes it, and
//!   derivatives only if the whole quad does, so the wave or the quad decides together. In a pixel
//!   program wave operations other than the first lane's read lie between the parts: helper lanes
//!   take no part in a vote. A part with derivatives must be one every lane comes to.
//!
//! A reciprocal, a reciprocal square root and a logarithm are infinite in ordinary use (a zero
//! vector normalised), so a product with one keeps the test of its other factor.

use super::super::Block;
use super::*;

/// What an instruction does with a NaN operand.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Nan {
    /// Its result is a NaN too.
    Kept,
    /// Its result is the operand or another value.
    Passed,
    /// Its result may not tell.
    Lost,
}

/// What a guard becomes.
#[derive(Clone, Copy)]
enum Plain {
    /// The product, with the console's zero where something can tell its sign.
    Product { signed: bool },
    /// The product with only this factor tested, with the console's zero as above.
    Tests { factor: V, signed: bool },
}

struct Plan {
    guards: Vec<(u32, Plain)>,
    /// The values to test.
    tests: Vec<bool>,
    /// Whatever a plain product goes into.
    reached: Vec<bool>,
    /// The values something behind the part reads, joins at its end aside.
    out: Vec<u32>,
    /// Whether the wave or the quad has to decide together.
    together: bool,
}

/// What of the program is asked for every part, as it was before the first of them changed.
struct Known {
    bounds: Vec<Option<flm_bounds::ExpBound>>,
    seen: Vec<bool>,
}

/// The part from the block `start` to before the block `end`: every way in comes to `start`, and
/// every way out to `end`.
struct Part {
    start: usize,
    end: usize,
    inside: Vec<bool>,
    /// Whether every lane of the program comes to it, once.
    by_all: bool,
}

impl Module {
    fn short_name(&self, f: u32) -> &str {
        let name = self.funcs[f as usize].name.as_str();
        name.strip_prefix("dx.op.").unwrap_or(name)
    }

    fn nan_through(&self, op: &Op) -> Nan {
        match op {
            Op::Phi(_) | Op::Select(..) => Nan::Passed,
            Op::Bin(..) | Op::Cast(Cast::FpTrunc | Cast::FpExt, _) => Nan::Kept,
            Op::Call(f, args) => {
                let code = args.first().and_then(|&k| self.int_k(k)).map(|(_, k)| k);
                match (self.short_name(*f), code) {
                    // Every float function of one operand but Saturate, and the derivatives.
                    ("unary.f32" | "unary.f16", Some(6 | 12..=29 | 83..=86)) => Nan::Kept,
                    ("tertiary.f32" | "tertiary.f16", Some(46 | 47)) => Nan::Kept,
                    ("dot2.f32" | "dot3.f32" | "dot4.f32", _) => Nan::Kept,
                    ("quadReadLaneAt.f32" | "quadOp.f32" | "waveReadLaneFirst.f32", _) => Nan::Passed,
                    _ => Nan::Lost,
                }
            }
            _ => Nan::Lost,
        }
    }

    /// Whether `v` is infinite in ordinary use.
    fn often_infinite(&self, v: V, depth: u32) -> bool {
        let (V::Inst(i), true) = (v, depth > 0) else { return false };
        match &self.insts[i as usize].op {
            Op::Bin(Bin::SDiv, _, d) => self.float_k(*d).is_none(),
            Op::Bin(Bin::Mul | Bin::Sub, a, b) => {
                self.often_infinite(*a, depth - 1) || self.often_infinite(*b, depth - 1)
            }
            Op::Select(_, a, b) => self.often_infinite(*a, depth - 1) || self.often_infinite(*b, depth - 1),
            Op::Call(f, args) if self.short_name(*f) == "unary.f32" => {
                match self.int_k(args[0]).map(|(_, k)| k) {
                    // Log, Rsqrt.
                    Some(23 | 25) => true,
                    Some(6) => self.often_infinite(args[1], depth - 1),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// Whether `i` can be in no part.
    fn cuts(&self, i: u32, effects: &[Effect], stores_cut: bool) -> bool {
        match &self.insts[i as usize].op {
            Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Store(..) => true,
            Op::Call(f, _) => {
                let name = self.short_name(*f);
                match effects[*f as usize] {
                    Effect::Pure | Effect::Reads => false,
                    Effect::Lanes => self.pixel && name.starts_with("wave") && !name.starts_with("waveReadLaneFirst"),
                    Effect::Writes => {
                        let stores = ["textureStore", "bufferStore", "rawBufferStore"];
                        let again = [
                            "storeOutput",
                            "storeVertexOutput",
                            "storePrimitiveOutput",
                            "emitIndices",
                            "discard",
                            "rayQuery",
                            "allocateRayQuery",
                        ];
                        if stores.iter().any(|p| name.starts_with(p)) {
                            stores_cut
                        } else {
                            !again.iter().any(|p| name.starts_with(p))
                        }
                    }
                }
            }
            _ => false,
        }
    }

    /// Whether the program stores and also reads memory it can write.
    fn reads_what_it_writes(&self, effects: &[Effect]) -> bool {
        let live = self.reached();
        let (mut stores, mut reads) = (false, false);
        for i in (0..self.blocks.len()).filter(|&b| live[b]).flat_map(|b| self.blocks[b].body.iter().copied()) {
            match &self.insts[i as usize].op {
                Op::Store(..) => stores = true,
                Op::Load(_) => reads |= self.class(effects, i) == Effect::Reads,
                Op::Call(f, args) => {
                    let name = self.short_name(*f);
                    let given = ["sample", "calculateLOD", "rayQuery"].iter().any(|p| name.starts_with(p));
                    stores |= ["textureStore", "bufferStore", "rawBufferStore"].iter().any(|p| name.starts_with(p));
                    reads |= effects[*f as usize] == Effect::Reads
                        && !given
                        && !args.get(1).is_some_and(|&h| self.is_annotated_srv(h));
                }
                _ => {}
            }
        }
        stores && reads
    }

    /// Every instruction `cut` holds for in a block of its own, and one block that returns.
    fn cut_blocks(&mut self, cut: impl Fn(&Self, u32) -> bool) -> Vec<bool> {
        let live = self.reached();
        let mut alone = vec![false; self.blocks.len()];
        let split = |m: &mut Self, alone: &mut Vec<bool>, b: usize, at: usize| {
            let tail = m.blocks[b].body.split_off(at);
            let next = m.new_block();
            alone.push(false);
            let term = m.blocks[b].term.replace(Term::Br(next));
            for &s in successors(term).iter() {
                m.phis_from(s, b, next);
            }
            m.blocks[next] = Block { phis: Vec::new(), body: tail, term };
            if m.whole_quad.contains(&b) {
                m.whole_quad.insert(next);
            }
            next
        };
        for first in (0..live.len()).filter(|&b| live[b]) {
            let mut b = first;
            while let Some(at) = self.blocks[b].body.iter().position(|&i| cut(self, i)) {
                if at > 0 || !self.blocks[b].phis.is_empty() {
                    b = split(self, &mut alone, b, at);
                }
                let run = self.blocks[b].body.iter().take_while(|&&i| cut(self, i)).count();
                alone[b] = true;
                b = split(self, &mut alone, b, run);
            }
        }
        let end = self.new_block();
        alone.push(true);
        for b in 0..end {
            if matches!(self.blocks[b].term, Some(Term::Ret)) {
                self.blocks[b].term = Some(Term::Br(end));
            }
        }
        self.blocks[end].term = Some(Term::Ret);
        alone
    }

    /// The parts of the program that hold no block of `alone`, each as long as it can be, from
    /// the entry on.
    fn parts(&self, alone: &[bool]) -> Vec<Part> {
        let n = self.blocks.len();
        let end = n - 1;
        let (order, preds, idom) = self.analyze();
        // The block every way from each one comes to next, from the end back.
        let mut next = vec![usize::MAX; n];
        next[end] = end;
        let mut depth = vec![0u32; n];
        loop {
            let mut changed = false;
            for &b in order.iter().rev().filter(|&&b| b != end) {
                let mut to = usize::MAX;
                for &s in successors(self.blocks[b].term).iter().filter(|&&s| next[s] != usize::MAX) {
                    to = if to == usize::MAX {
                        s
                    } else {
                        let (mut x, mut y) = (to, s);
                        while x != y {
                            if depth[x] < depth[y] {
                                std::mem::swap(&mut x, &mut y);
                            }
                            x = next[x];
                        }
                        x
                    };
                }
                if to != usize::MAX && (next[b] != to || depth[b] != depth[to] + 1) {
                    next[b] = to;
                    depth[b] = depth[to] + 1;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut by_all = vec![false; n];
        let mut b = 0;
        while b != end && b != usize::MAX {
            by_all[b] = true;
            b = next[b];
        }
        let under = |mut b: usize, top: usize| loop {
            if b == top {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        let mut taken = vec![false; n];
        let mut parts = Vec::new();
        for &start in &order {
            if taken[start] || alone[start] || next[start] == usize::MAX {
                continue;
            }
            let mut best = None;
            let mut to = next[start];
            loop {
                let mut inside = vec![false; n];
                inside[start] = true;
                let mut stack = vec![start];
                let mut whole = true;
                while let Some(b) = stack.pop() {
                    whole &= !alone[b] && !taken[b] && under(b, start);
                    if !whole {
                        break;
                    }
                    for &s in successors(self.blocks[b].term).iter().filter(|&&s| s != to) {
                        if !std::mem::replace(&mut inside[s], true) {
                            stack.push(s);
                        }
                    }
                }
                if !whole || inside[to] {
                    break;
                }
                // (a longer part may hold the rest of a loop this one has only some of)
                if (0..n).all(|b| !inside[b] || b == start || preds[b].iter().all(|&p| inside[p])) {
                    best = Some((to, inside));
                }
                if to == end {
                    break;
                }
                to = next[to];
            }
            if let Some((end, inside)) = best {
                (0..n).filter(|&b| inside[b]).for_each(|b| taken[b] = true);
                // (a loop's own blocks run more than once)
                let once = by_all[start] && !self.comes_to(end, start, |_| true);
                parts.push(Part { start, end, inside, by_all: once });
            }
        }
        parts
    }

    /// Whether a way of at least one step through blocks `within` holds for leads from `from` to `to`.
    fn comes_to(&self, from: usize, to: usize, within: impl Fn(usize) -> bool) -> bool {
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![from];
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter().filter(|&&s| within(s)) {
                if s == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[s], true) {
                    stack.push(s);
                }
            }
        }
        false
    }

    /// The part's values that are the same in both runs: made once, of nothing a plain product
    /// goes into, and no joins, which tell the way taken.
    fn same_in_both(&self, part: &Part, reached: &[bool], effects: &[Effect]) -> Vec<bool> {
        let inside = |b: usize| part.inside.get(b).copied().unwrap_or(false);
        let mut own = vec![false; self.insts.len()];
        let mut same = vec![false; self.insts.len()];
        let (order, _, _) = self.analyze();
        for &b in order.iter().filter(|&&b| inside(b)) {
            self.blocks[b].phis.iter().chain(&self.blocks[b].body).for_each(|&i| own[i as usize] = true);
            if self.comes_to(b, b, inside) {
                continue;
            }
            for &i in &self.blocks[b].body {
                let mut all = !reached[i as usize] && self.class(effects, i) != Effect::Writes && !self.of_a_query(i);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    all &= !matches!(v, V::Inst(j) if own[j as usize] && !same[j as usize]);
                });
                same[i as usize] = all;
            }
        }
        same
    }

    /// Whether `i` makes, moves or reads a ray query.
    fn of_a_query(&self, i: u32) -> bool {
        matches!(self.insts[i as usize].op, Op::Call(f, _)
            if ["rayQuery", "allocateRayQuery"].iter().any(|p| self.short_name(f).starts_with(p)))
    }

    /// Whether a part can hold `i` though it is done twice: a ray query has to begin in it, and a
    /// mesh program's outputs go to the same places.
    fn repeats(&self, i: u32, own: &[bool], reached: &[bool]) -> bool {
        let Op::Call(f, args) = &self.insts[i as usize].op else { return true };
        let name = self.short_name(*f);
        if name.starts_with("rayQuery") {
            return matches!(args[1], V::Inst(q) if own[q as usize] && self.of_a_query(q));
        }
        if ["storeVertexOutput", "storePrimitiveOutput", "emitIndices"].iter().any(|p| name.starts_with(p)) {
            let wrong = |v: V| matches!(v, V::Inst(j) if reached[j as usize]);
            // (a triangle's number, or a store's row and vertex: not its corners or value)
            return if name.starts_with("emit") { !wrong(args[1]) } else { !wrong(args[2]) && !wrong(args[5]) };
        }
        true
    }

    fn plan_redo(&self, part: &Part, known: &Known, least: usize) -> Option<Plan> {
        let n = self.blocks.len();
        let live = self.reached();
        let inside = |b: usize| part.inside.get(b).copied().unwrap_or(false);
        let body = |b: usize| &self.blocks[b].body[..];
        let phis = |b: usize| &self.blocks[b].phis[..];
        let blocks = || (0..n).filter(|&b| inside(b));
        let effects = self.effects();
        let mut together = false;
        for i in blocks().flat_map(|b| body(b).iter().copied()) {
            let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
            let name = self.short_name(*f);
            let code = args.first().and_then(|&k| self.int_k(k)).map(|(_, k)| k);
            // Samples that take their own derivatives, and derivatives.
            let slopes = matches!(code, Some(60 | 61 | 64 | 81 | 83..=86));
            together |= slopes || effects[*f as usize] == Effect::Lanes && !(self.pixel && name.starts_with("wave"));
        }
        if self.pixel && together && !part.by_all {
            return None;
        }

        // The guards, and what each becomes.
        let finite = |v: V| match v {
            V::Inst(i) => (i as usize) < known.bounds.len() && self.bounded_finite(v, &known.bounds),
            _ => self.bounded_finite(v, &known.bounds),
        };
        let mut guards = Vec::new();
        let mut replaced = vec![false; self.insts.len()];
        // Where a plain product can be a NaN that the console's is not.
        let mut from: Vec<u32> = Vec::new();
        for i in blocks().flat_map(|b| body(b).iter().copied()) {
            let Op::Select(c, t, f) = self.insts[i as usize].op else { continue };
            let Some((x, y, single)) = self.match_legacy_mul_select(c, t, f) else { continue };
            let fixed = |v: V| self.float_k(v).is_some_and(f32::is_normal);
            let signed = known.seen.get(i as usize).copied().unwrap_or(true);
            let plain = if fixed(x) || fixed(y) {
                // Zero times a constant: no NaN.
                Plain::Product { signed }
            } else {
                let often = |v: V| !finite(v) && self.often_infinite(v, 4);
                let plain = match (often(x), often(y)) {
                    (true, true) => continue,
                    (true, false) if !single => Plain::Tests { factor: y, signed },
                    (false, true) if !single => Plain::Tests { factor: x, signed },
                    // (a guard of one factor has the other proven finite)
                    (true, _) | (_, true) => continue,
                    _ => Plain::Product { signed },
                };
                from.push(i);
                plain
            };
            replaced[i as usize] = true;
            guards.push((i, plain));
        }
        if from.is_empty() {
            return None;
        }

        // The compares only the guards read go with them.
        let mut uses = vec![0u32; self.insts.len()];
        for b in (0..n).filter(|&b| live[b]) {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = self.blocks[b].term {
                uses[j as usize] += 1;
            }
        }
        let mut gone = vec![false; self.insts.len()];
        let mut saved = 0;
        let mut drop: Vec<V> = Vec::new();
        for &(i, plain) in &guards {
            let Op::Select(c, ..) = self.insts[i as usize].op else { unreachable!() };
            drop.push(c);
            // (one that keeps a test loses a compare and an `or`, counted below)
            saved += usize::from(matches!(plain, Plain::Product { .. }));
        }
        while let Some(v) = drop.pop() {
            let V::Inst(j) = v else { continue };
            uses[j as usize] -= 1;
            if uses[j as usize] == 0 && matches!(self.insts[j as usize].op, Op::Cmp(..) | Op::Bin(Bin::Or, ..)) {
                gone[j as usize] = true;
                saved += 1;
                for_each_operand(&self.insts[j as usize].op, |v| drop.push(v));
            }
        }
        for &(_, plain) in &guards {
            saved -= usize::from(matches!(plain, Plain::Tests { .. }) && saved > 0);
        }

        // Where a NaN of theirs can get to, and everything they go into.
        let mut readers: Vec<Vec<u32>> = vec![Vec::new(); self.insts.len()];
        let mut own = vec![false; self.insts.len()];
        let mut decides = vec![false; self.insts.len()];
        for b in (0..n).filter(|&b| live[b]) {
            if let (Some(Term::CondBr(V::Inst(j), ..)), false) = (self.blocks[b].term, inside(b)) {
                decides[j as usize] = true;
            }
            for &i in phis(b).iter().chain(body(b)).filter(|&&i| !gone[i as usize]) {
                own[i as usize] = inside(b);
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(i);
                    }
                });
            }
        }
        let through = |r: u32| if own[r as usize] { self.nan_through(&self.insts[r as usize].op) } else { Nan::Lost };
        let mut nan = vec![false; self.insts.len()];
        let mut work = from.clone();
        from.iter().for_each(|&i| nan[i as usize] = true);
        while let Some(i) = work.pop() {
            for &r in &readers[i as usize] {
                if through(r) != Nan::Lost && !std::mem::replace(&mut nan[r as usize], true) {
                    work.push(r);
                }
            }
        }
        let mut reached = vec![false; self.insts.len()];
        let mut work = from.clone();
        from.iter().for_each(|&i| reached[i as usize] = true);
        while let Some(i) = work.pop() {
            for &r in &readers[i as usize] {
                if own[r as usize] && !std::mem::replace(&mut reached[r as usize], true) {
                    work.push(r);
                }
            }
        }

        // The values to test: those a reader can lose, but where a test further down the block
        // is of a value that is a NaN whenever they are.
        let mut tests = vec![false; self.insts.len()];
        let mut found = 0;
        for b in blocks() {
            let whole = !body(b).iter().any(|&i| self.waits_for_tests(i));
            let mut covered: FxHashMap<u32, ()> = FxHashMap::default();
            for &i in body(b).iter().rev().chain(phis(b)) {
                if !nan[i as usize] {
                    continue;
                }
                if whole
                    && readers[i as usize].iter().any(|r| {
                        covered.contains_key(r) && through(*r) == Nan::Kept
                    })
                {
                    covered.insert(i, ());
                } else if readers[i as usize].iter().any(|&r| through(r) == Nan::Lost) {
                    tests[i as usize] = true;
                    covered.insert(i, ());
                    found += 1;
                }
            }
        }
        let size: usize = blocks().map(|b| body(b).len()).sum();
        let cost = found + 8;
        if saved < cost + least || (saved - cost) * 33 < size * usize::from(least > 0) {
            return None;
        }
        if !blocks().flat_map(|b| body(b)).all(|&i| self.repeats(i, &own, &reached)) {
            return None;
        }
        let same = self.same_in_both(part, &reached, &effects);
        let out: Vec<u32> = blocks()
            .flat_map(|b| phis(b).iter().chain(body(b)).copied())
            .filter(|&i| {
                !same[i as usize]
                    && (decides[i as usize]
                        || readers[i as usize].iter().any(|&r| {
                            !own[r as usize]
                                && (!self.blocks[part.end].phis.contains(&r) || self.reads_from_elsewhere(r, i, &inside))
                        }))
            })
            .collect();
        // Only a number can be joined.
        let number = |i: u32| {
            matches!(
                self.types[self.insts[i as usize].ty.0 as usize],
                TypeDef::Int(_) | TypeDef::Half | TypeDef::Float | TypeDef::Double
            )
        };
        if !out.iter().all(|&i| number(i) && !self.of_a_query(i)) {
            return None;
        }
        Some(Plan { guards, tests, reached, out, together })
    }

    /// Whether `i` must not run once a test has hit.
    fn waits_for_tests(&self, i: u32) -> bool {
        matches!(self.insts[i as usize].op, Op::Call(f, _)
            if ["discard", "textureStore", "bufferStore", "rawBufferStore"].iter().any(|p| self.short_name(f).starts_with(p)))
    }

    /// Whether the join `phi` takes `i` from a block outside the part.
    fn reads_from_elsewhere(&self, phi: u32, i: u32, inside: &impl Fn(usize) -> bool) -> bool {
        matches!(&self.insts[phi as usize].op, Op::Phi(incoming)
            if incoming.iter().any(|&(v, b)| v == V::Inst(i) && !inside(b)))
    }

    /// The program's parts with plain products, and behind each, for where one of them made a
    /// NaN that could have been lost, the part as it was (see the module's notes). A part where
    /// that saves fewer than `least` instructions is left alone.
    pub(super) fn redo_on_nan(&mut self, least: usize) -> bool {
        let live = self.reached();
        if (0..self.blocks.len()).any(|b| live[b] && successors(self.blocks[b].term).contains(&0)) {
            return false;
        }
        let known = Known { bounds: self.exp_bounds(), seen: self.zero_signs_seen() };
        let effects = self.effects();
        let stores_cut = self.reads_what_it_writes(&effects);
        let alone = self.cut_blocks(|m, i| m.cuts(i, &effects, stores_cut));
        let mut changed = false;
        for part in self.parts(&alone) {
            changed |= self.redo_part(&part, &known, least);
        }
        self.merge_linear_blocks();
        changed
    }

    /// A block before `start` that every way into the part comes through, and `start`'s joins
    /// left with the ways of a loop inside the part.
    fn way_in(&mut self, part: &Part) {
        let start = part.start;
        let inside = |b: usize| part.inside.get(b).copied().unwrap_or(false);
        if start == 0 {
            return;
        }
        let before = self.new_block();
        for b in (0..before).filter(|&b| !inside(b)) {
            let to = |s: usize| if s == start { before } else { s };
            self.blocks[b].term = self.blocks[b].term.map(|t| match t {
                Term::Br(s) => Term::Br(to(s)),
                Term::CondBr(c, s, e) => Term::CondBr(c, to(s), to(e)),
                Term::Ret => Term::Ret,
            });
        }
        self.blocks[before].term = Some(Term::Br(start));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for p in std::mem::take(&mut self.blocks[start].phis) {
            let ty = self.insts[p as usize].ty;
            let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { unreachable!() };
            let (within, outside): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| inside(x.1));
            let first = match outside.as_slice() {
                [one] => one.0,
                _ => {
                    let join = self.phi(before, ty);
                    self.set_phi(join, outside);
                    join
                }
            };
            if within.is_empty() {
                repl[p as usize] = Some(first);
            } else {
                self.blocks[start].phis.push(p);
                self.insts[p as usize].op = Op::Phi(within.into_iter().chain([(first, before)]).collect());
            }
        }
        repl.resize(self.insts.len(), None);
        self.substitute(&repl);
    }

    fn redo_part(&mut self, part: &Part, known: &Known, least: usize) -> bool {
        if self.plan_redo(part, known, least).is_none() {
            return false;
        }
        self.way_in(part);
        let Some(Plan { guards, tests, reached, out, together }) = self.plan_redo(part, known, 0) else {
            return false;
        };
        let (start, end) = (part.start, part.end);
        let members: Vec<usize> = (0..part.inside.len()).filter(|&b| part.inside[b]).collect();
        let (slow, copies) = self.copy_blocks(&members);
        let (check, slow_end, join) = (self.new_block(), self.new_block(), self.new_block());
        self.blocks[slow_end].term = Some(Term::Br(join));
        self.blocks[join].term = Some(Term::Br(end));
        // What the joins at the end take from the part, from each of the two runs.
        for p in self.blocks[end].phis.clone() {
            let ty = self.insts[p as usize].ty;
            let Op::Phi(incoming) = self.insts[p as usize].op.clone() else { unreachable!() };
            let (within, outside): (Vec<_>, Vec<_>) = incoming.into_iter().partition(|x| slow.contains_key(&x.1));
            let copied = |v: V| match v {
                V::Inst(i) => V::Inst(copies.get(&i).copied().unwrap_or(i)),
                other => other,
            };
            let theirs: Vec<_> = within.iter().map(|x| (copied(x.0), slow[&x.1])).collect();
            let (a, b, c) = (self.phi(check, ty), self.phi(slow_end, ty), self.phi(join, ty));
            self.set_phi(a, within);
            self.set_phi(b, theirs);
            self.set_phi(c, vec![(a, check), (b, slow_end)]);
            self.insts[p as usize].op = Op::Phi(outside.into_iter().chain([(c, join)]).collect());
        }
        for &b in slow.values() {
            self.blocks[b].term = redirect(self.blocks[b].term, end, slow_end);
        }
        // What is read behind the part comes from the run that counts.
        let mut from_part: Vec<Option<V>> = vec![None; self.insts.len()];
        for &i in &out {
            let ty = self.insts[i as usize].ty;
            let v = self.phi(join, ty);
            self.set_phi(v, vec![(V::Inst(i), check), (V::Inst(copies[&i]), slow_end)]);
            from_part[i as usize] = Some(v);
        }
        from_part.resize(self.insts.len(), None);
        let ours = |b: usize| slow.contains_key(&b) || [check, slow_end, join].contains(&b);
        let copied: std::collections::HashSet<usize> = slow.values().copied().collect();
        for b in (0..self.blocks.len()).filter(|&b| !ours(b) && !copied.contains(&b)) {
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                self.blocks[b].term = Some(Term::CondBr(resolve(&from_part, c), t, f));
            }
            for i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                map_operands(&mut self.insts[*i as usize].op, |v| resolve(&from_part, v));
            }
        }

        // The guards of the first run.
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut tested: FxHashMap<u32, (V, bool)> = FxHashMap::default();
        for (i, plain) in guards {
            let Op::Select(_, _, product) = self.insts[i as usize].op else { unreachable!() };
            match plain {
                Plain::Product { signed: false } => repl[i as usize] = Some(product),
                Plain::Product { signed: true } => {
                    self.insts[i as usize].op = self.signed_product(product);
                }
                Plain::Tests { factor, signed } => {
                    tested.insert(i, (factor, signed));
                }
            }
        }
        // (a product that stands for its guard is what the guard's tests now read)
        let mut tests = tests;
        for (i, r) in repl.iter().enumerate() {
            if let (Some(V::Inst(p)), true) = (r, tests.get(i).copied().unwrap_or(false)) {
                tests[*p as usize] = true;
            }
        }

        let hit = self.test_and_wait(start, &members, &tests, &reached, &repl, &tested, (end, check));
        repl.resize(self.insts.len(), None);
        self.substitute(&repl);

        let mut hit = hit;
        if hit == self.bool(false) {
        } else if self.pixel && together {
            // Helper lanes too: a neighbour's derivative reads what they made.
            let (i32t, i8t) = (self.int(32), self.int(8));
            let one = self.cast(check, Cast::ZExt, hit, i32t);
            let mut any = one;
            for across in [0, 1] {
                let (code, across) = (self.i32(123), self.i8(across));
                let other = self.dx_op(check, "dx.op.quadOp.i32", i32t, &[i32t, i32t, i8t], vec![code, any, across]);
                any = self.bin(check, Bin::Or, any, other);
            }
            let none = self.i32(0);
            hit = self.cmp(check, pred::NE, any, none);
        } else if together {
            let (i32t, i1t) = (self.int(32), self.int(1));
            let code = self.i32(113);
            hit = self.dx_op(check, "dx.op.waveAnyTrue", i1t, &[i32t, i1t], vec![code, hit]);
        }
        self.blocks[check].term = Some(Term::CondBr(hit, slow[&start], join));
        // The second run starts where the first did.
        if start != 0 {
            for p in self.blocks[slow[&start]].phis.clone() {
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.iter_mut().filter(|x| !copied.contains(&x.1)).for_each(|x| x.1 = check);
                }
            }
        }
        true
    }

    /// `product`'s factors as `FMad(x, y, +0.0)`: one rounding, so an underflow keeps its sign.
    pub(super) fn signed_product(&mut self, product: V) -> Op {
        let V::Inst(p) = product else { unreachable!() };
        let Op::Bin(Bin::Mul, x, y) = self.insts[p as usize].op else { unreachable!() };
        let (f32t, i32t) = (self.float(), self.int(32));
        let ty = self.func_ty(f32t, vec![i32t, f32t, f32t, f32t]);
        self.ptr(ty);
        let V::Func(f) = self.function("dx.op.tertiary.f32", ty, Some(Attr::ReadNone), false) else { unreachable!() };
        Op::Call(f, vec![self.i32(46), x, y, self.f32(0)])
    }

    fn dx_op(&mut self, block: usize, name: &str, ret: Ty, params: &[Ty], args: Vec<V>) -> V {
        let ty = self.func_ty(ret, params.to_vec());
        self.ptr(ty);
        let f = self.function(name, ty, Some(Attr::NoUnwind), false);
        self.call(block, f, args)
    }

    /// The joins of `block` take from `new` what they took from `old`.
    fn phis_from(&mut self, block: usize, old: usize, new: usize) {
        for &p in &self.blocks[block].phis {
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                incoming.iter_mut().filter(|x| x.1 == old).for_each(|x| x.1 = new);
            }
        }
    }

    /// Copies of the blocks `members` and of what they hold, by the block copied. What they read
    /// from before them stays shared.
    fn copy_blocks(&mut self, members: &[usize]) -> (FxHashMap<usize, usize>, FxHashMap<u32, u32>) {
        let mut to_block: FxHashMap<usize, usize> = FxHashMap::default();
        let mut to_inst: FxHashMap<u32, u32> = FxHashMap::default();
        for &b in members {
            let copy = self.new_block();
            to_block.insert(b, copy);
            for i in self.blocks[b].phis.clone().into_iter().chain(self.blocks[b].body.clone()) {
                to_inst.insert(i, self.insts.len() as u32);
                let inst = self.insts[i as usize].clone();
                self.insts.push(inst);
            }
        }
        let value = |v: V| match v {
            V::Inst(i) => V::Inst(to_inst.get(&i).copied().unwrap_or(i)),
            other => other,
        };
        let there = |b: usize| to_block.get(&b).copied().unwrap_or(b);
        for &b in members {
            let mut block = self.blocks[b].clone();
            for i in block.phis.iter_mut().chain(&mut block.body) {
                *i = to_inst[i];
                let op = &mut self.insts[*i as usize].op;
                map_operands(op, value);
                if let Op::Phi(incoming) = op {
                    incoming.iter_mut().for_each(|x| x.1 = to_block.get(&x.1).copied().unwrap_or(x.1));
                }
            }
            block.term = block.term.map(|t| match t {
                Term::Br(s) => Term::Br(there(s)),
                Term::CondBr(c, s, e) => Term::CondBr(value(c), there(s), there(e)),
                Term::Ret => Term::Ret,
            });
            self.blocks[to_block[&b]] = block;
            if self.whole_quad.contains(&b) {
                self.whole_quad.insert(to_block[&b]);
            }
        }
        for (&i, &copy) in &to_inst {
            if let Some(&a) = self.exact_rcps.get(&i) {
                self.exact_rcps.insert(copy, value(a));
            }
        }
        (to_block, to_inst)
    }

    /// Puts the tests into the first run and keeps what must wait for them; every way to `end`
    /// goes to `check`. Returns whether a test hit, as `check` has it.
    #[allow(clippy::too_many_arguments)]
    fn test_and_wait(
        &mut self,
        start: usize,
        members: &[usize],
        tests: &[bool],
        reached: &[bool],
        repl: &[Option<V>],
        tested: &FxHashMap<u32, (V, bool)>,
        (end, check): (usize, usize),
    ) -> V {
        let (order, _, _) = self.analyze();
        let mut place = vec![usize::MAX; self.blocks.len()];
        order.iter().enumerate().for_each(|(at, &b)| place[b] = at);
        let mut members = members.to_vec();
        members.sort_by_key(|&b| place[b]);
        let mut preds: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &p in &members {
            for &s in successors(self.blocks[p].term).iter() {
                preds.entry(s).or_default().push(p);
            }
        }
        let leaves = self.loop_exits(&members, &preds, &place);
        let (no, yes, i1t) = (self.bool(false), self.bool(true), self.int(1));
        let zero = self.f32(0);
        // Whether a test hit by a block's end, and the block that end is in now.
        let mut after: FxHashMap<usize, (V, usize)> = FxHashMap::default();
        let mut joins: Vec<(u32, usize)> = Vec::new();
        let mut returns: Vec<usize> = Vec::new();
        for &b in &members {
            let mut hit = match preds.get(&b).map(Vec::as_slice) {
                _ if b == start => no,
                Some([p]) => after[p].0,
                _ => {
                    let join = self.phi(b, i1t);
                    let V::Inst(j) = join else { unreachable!() };
                    joins.push((j, b));
                    join
                }
            };
            let Block { phis, body, term } = std::mem::take(&mut self.blocks[b]);
            self.blocks[b].phis = phis.clone();
            let mut at = b;
            let mut waiting: Option<V> = None;
            // Tests go two to a compare: `uno` holds where either is a NaN.
            let test = |m: &mut Module, at: usize, hit: &mut V, x: V, y: V| {
                // TEMP: plain products and no tests, to see what the tests and second runs cost.
                if crate::emit::tmp_off() & 16 != 0 {
                    return;
                }
                let t = m.cmp(at, pred::UNO, x, y);
                if let V::Inst(i) = t {
                    m.redo_tests.insert(i);
                }
                *hit = if *hit == no { t } else { m.bin(at, Bin::Or, *hit, t) };
            };
            let take = |m: &mut Module, at: usize, hit: &mut V, waiting: &mut Option<V>, v: V| match *waiting {
                Some(w) if m.type_of(w) == m.type_of(v) => {
                    test(m, at, hit, w, v);
                    *waiting = None;
                }
                Some(w) => {
                    test(m, at, hit, w, w);
                    *waiting = Some(v);
                }
                None => *waiting = Some(v),
            };
            for p in phis {
                if tests.get(p as usize).copied().unwrap_or(false) {
                    take(self, at, &mut hit, &mut waiting, V::Inst(p));
                }
            }
            let mut k = 0;
            while k < body.len() {
                let i = body[k];
                if repl.get(i as usize).copied().flatten().is_some() {
                    k += 1;
                    continue;
                }
                if self.waits_for_tests(i) {
                    if let Some(w) = waiting.take() {
                        test(self, at, &mut hit, w, w);
                    }
                    let run = body[k..].iter().take_while(|&&j| self.waits_for_tests(j)).count();
                    if hit == no {
                        self.blocks[at].body.extend(&body[k..k + run]);
                        k += run;
                        continue;
                    }
                    if matches!(self.insts[i as usize].op, Op::Call(f, _) if self.short_name(f).starts_with("discard")) {
                        let Op::Call(_, args) = &self.insts[i as usize].op else { unreachable!() };
                        let kill = args[1];
                        let none = self.bin(at, Bin::Xor, hit, yes);
                        let kill = self.bin(at, Bin::And, kill, none);
                        if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                            args[1] = kill;
                        }
                        self.blocks[at].body.push(i);
                        k += 1;
                        continue;
                    }
                    let run = body[k..k + run]
                        .iter()
                        .take_while(|&&j| !matches!(self.insts[j as usize].op, Op::Call(f, _) if self.short_name(f).starts_with("discard")))
                        .count();
                    let (store, next) = (self.new_block(), self.new_block());
                    self.blocks[at].term = Some(Term::CondBr(hit, next, store));
                    self.blocks[store].body.extend(&body[k..k + run]);
                    self.blocks[store].term = Some(Term::Br(next));
                    at = next;
                    k += run;
                    continue;
                }
                if let (Some(&(v, signed)), Op::Select(_, _, product)) = (tested.get(&i), &self.insts[i as usize].op) {
                    let product = *product;
                    let made = if signed {
                        let op = self.signed_product(product);
                        let ty = self.float();
                        self.push(at, ty, op)
                    } else {
                        product
                    };
                    let c = self.cmp(at, pred::OEQ, v, zero);
                    if let Op::Select(asked, _, other) = &mut self.insts[i as usize].op {
                        *asked = c;
                        *other = made;
                    }
                }
                self.blocks[at].body.push(i);
                if tests.get(i as usize).copied().unwrap_or(false) {
                    take(self, at, &mut hit, &mut waiting, V::Inst(i));
                }
                k += 1;
            }
            if let Some(w) = waiting {
                test(self, at, &mut hit, w, w);
            }
            self.blocks[at].term = match term {
                Some(Term::CondBr(c, t, f))
                    if hit != no && matches!(c, V::Inst(i) if reached.get(i as usize).copied().unwrap_or(false)) =>
                {
                    match leaves.get(&b) {
                        Some(true) => Some(Term::CondBr(self.bin(at, Bin::Or, c, hit), t, f)),
                        Some(false) => {
                            let none = self.bin(at, Bin::Xor, hit, yes);
                            Some(Term::CondBr(self.bin(at, Bin::And, c, none), t, f))
                        }
                        None => Some(Term::CondBr(c, t, f)),
                    }
                }
                other => other,
            };
            if successors(self.blocks[at].term).contains(&end) {
                returns.push(b);
                self.blocks[at].term = redirect(self.blocks[at].term, end, check);
            }
            after.insert(b, (hit, at));
        }
        for &b in &members {
            let at = after[&b].1;
            if at != b {
                for &s in successors(self.blocks[at].term).iter() {
                    self.phis_from(s, b, at);
                }
            }
        }
        for &(j, b) in &joins {
            self.insts[j as usize].op = Op::Phi(preds[&b].iter().map(|p| after[p]).collect());
        }
        let hit = match returns.as_slice() {
            [b] => after[b].0,
            _ => {
                let join = self.phi(check, i1t);
                let V::Inst(j) = join else { unreachable!() };
                self.insts[j as usize].op = Op::Phi(returns.iter().map(|b| after[b]).collect());
                join
            }
        };
        // Joins of one value.
        let mut same: Vec<Option<V>> = vec![None; self.insts.len()];
        loop {
            let mut changed = false;
            for &(j, _) in joins.iter().filter(|(j, _)| same[*j as usize].is_none()).collect::<Vec<_>>() {
                let Op::Phi(incoming) = &self.insts[j as usize].op else { unreachable!() };
                let mut others = incoming.iter().map(|x| resolve(&same, x.0)).filter(|&v| v != V::Inst(j));
                if let Some(first) = others.next()
                    && others.all(|v| v == first)
                {
                    same[j as usize] = Some(first);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for &(j, b) in joins.iter().filter(|(j, _)| same[*j as usize].is_some()) {
            self.blocks[b].phis.retain(|&p| p != j);
        }
        self.substitute(&same);
        resolve(&same, hit)
    }

    /// The blocks whose branch can leave a loop they are in, with whether it leaves when its
    /// condition holds.
    fn loop_exits(
        &self,
        members: &[usize],
        preds: &FxHashMap<usize, Vec<usize>>,
        place: &[usize],
    ) -> FxHashMap<usize, bool> {
        let mut exits = FxHashMap::default();
        for &latch in members {
            for &head in successors(self.blocks[latch].term).iter().filter(|&&h| place[h] <= place[latch] && members.contains(&h)) {
                let mut inside = std::collections::HashSet::from([head]);
                let mut stack = vec![latch];
                while let Some(b) = stack.pop() {
                    if inside.insert(b) {
                        stack.extend(preds.get(&b).into_iter().flatten());
                    }
                }
                for &b in &inside {
                    if let Some(Term::CondBr(_, t, f)) = self.blocks[b].term
                        && inside.contains(&t) != inside.contains(&f)
                    {
                        exits.insert(b, !inside.contains(&t));
                    }
                }
            }
        }
        exits
    }
}

/// `term` with its ways to `from` gone to `to`.
fn redirect(term: Option<Term>, from: usize, to: usize) -> Option<Term> {
    let go = |s: usize| if s == from { to } else { s };
    term.map(|t| match t {
        Term::Br(s) => Term::Br(go(s)),
        Term::CondBr(_, s, e) if go(s) == go(e) => Term::Br(go(s)),
        Term::CondBr(c, s, e) => Term::CondBr(c, go(s), go(e)),
        Term::Ret => Term::Ret,
    })
}
