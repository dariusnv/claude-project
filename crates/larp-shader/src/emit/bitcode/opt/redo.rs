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
//! value was the console's. Measured on a program of multiply-adds: 0.438 ms guarded, 0.142 ms
//! this way, 0.135 ms with no test at all.
//!
//! What cannot be repeated or taken back:
//! - a discard, and a store to a buffer or a texture, run only while no test has hit; the second
//!   run does those left out, and the others again with the same values;
//! - programs with atomics, group-shared memory, barriers or counters are left as they are, and
//!   so are those that store and also read through a view that can write;
//! - a loop whose exit a wrong value could decide ends once a test has hit;
//! - wave operations give the same in the second run only if the whole wave makes it, and
//!   derivatives only if the whole quad does, so the wave or the quad decides together. A pixel
//!   program with wave operations other than the first lane's read is left as it is: helper lanes
//!   take no part in a vote.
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
    /// Whether each block is in the part that runs twice.
    region: Vec<bool>,
    /// The part's first block, and how many of its instructions come before the part.
    start: usize,
    skip: usize,
    guards: Vec<(u32, Plain)>,
    /// The values to test.
    tests: Vec<bool>,
    /// Whatever a plain product goes into.
    reached: Vec<bool>,
    /// Whether the wave or the quad has to decide together.
    together: bool,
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

    fn plan_redo(&self, least: usize) -> Option<Plan> {
        let n = self.blocks.len();
        let live = self.reached();
        // A mesh program's outputs are counted once: the part starts after that.
        let mut counts = None;
        for b in (0..n).filter(|&b| live[b]) {
            for (at, &i) in self.blocks[b].body.iter().enumerate() {
                if matches!(self.insts[i as usize].op, Op::Call(f, _) if self.short_name(f) == "setMeshOutputCounts")
                    && counts.replace((b, at + 1)).is_some()
                {
                    return None;
                }
            }
        }
        let (start, skip) = counts.unwrap_or((0, 0));
        let mut region = vec![false; n];
        region[start] = true;
        let mut stack = vec![start];
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if s == start {
                    return None;
                }
                if !std::mem::replace(&mut region[s], true) {
                    stack.push(s);
                }
            }
        }
        // Every way into the part goes through its start.
        if (0..n).any(|b| live[b] && !region[b] && successors(self.blocks[b].term).iter().any(|&s| region[s] && s != start))
            || start == 0 && !self.blocks[0].phis.is_empty()
        {
            return None;
        }
        let body = |b: usize| &self.blocks[b].body[if b == start { skip } else { 0 }..];
        let phis = |b: usize| if b == start { &[][..] } else { &self.blocks[b].phis[..] };
        let blocks = || (0..n).filter(|&b| region[b]);

        let effects = self.effects();
        let (mut stores, mut reads_writable, mut together) = (false, false, false);
        for i in blocks().flat_map(|b| body(b).iter().copied()) {
            let Op::Call(f, args) = &self.insts[i as usize].op else {
                if matches!(self.insts[i as usize].op, Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                    return None;
                }
                continue;
            };
            let name = self.short_name(*f);
            match effects[*f as usize] {
                Effect::Pure => {}
                Effect::Reads => {
                    if name.starts_with("sample") || name.starts_with("calculateLOD") || name.starts_with("rayQuery") {
                        continue;
                    }
                    reads_writable |= !args.get(1).is_some_and(|&h| self.is_annotated_srv(h));
                }
                Effect::Lanes => {
                    if name.starts_with("wave") && self.pixel && !name.starts_with("waveReadLaneFirst") {
                        return None;
                    }
                    together = true;
                }
                Effect::Writes => {
                    let output = ["storeOutput", "storeVertexOutput", "storePrimitiveOutput", "emitIndices"];
                    if ["textureStore", "bufferStore", "rawBufferStore"].iter().any(|p| name.starts_with(p)) {
                        stores = true;
                    } else if !output.iter().any(|p| name.starts_with(p))
                        && !name.starts_with("discard")
                        && !name.starts_with("rayQuery")
                        && !name.starts_with("allocateRayQuery")
                    {
                        return None;
                    }
                }
            }
        }
        if stores && reads_writable {
            return None;
        }

        // The guards, and what each becomes.
        let bounds = self.exp_bounds();
        let seen = self.zero_signs_seen();
        let mut guards = Vec::new();
        let mut replaced = vec![false; self.insts.len()];
        // Where a plain product can be a NaN that the console's is not.
        let mut from: Vec<u32> = Vec::new();
        for i in blocks().flat_map(|b| body(b).iter().copied()) {
            let Op::Select(c, t, f) = self.insts[i as usize].op else { continue };
            let Some((x, y, single)) = self.match_legacy_mul_select(c, t, f) else { continue };
            let fixed = |v: V| self.float_k(v).is_some_and(f32::is_normal);
            let signed = seen[i as usize];
            let plain = if fixed(x) || fixed(y) {
                // Zero times a constant: no NaN.
                Plain::Product { signed }
            } else {
                let often = |v: V| !self.bounded_finite(v, &bounds) && self.often_infinite(v, 4);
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
        for b in blocks() {
            for &i in phis(b).iter().chain(body(b)).filter(|&&i| !gone[i as usize]) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(i);
                    }
                });
            }
        }
        let mut nan = vec![false; self.insts.len()];
        let mut work = from.clone();
        from.iter().for_each(|&i| nan[i as usize] = true);
        while let Some(i) = work.pop() {
            for &r in &readers[i as usize] {
                if self.nan_through(&self.insts[r as usize].op) != Nan::Lost && !std::mem::replace(&mut nan[r as usize], true) {
                    work.push(r);
                }
            }
        }
        let mut reached = vec![false; self.insts.len()];
        let mut work = from.clone();
        from.iter().for_each(|&i| reached[i as usize] = true);
        while let Some(i) = work.pop() {
            for &r in &readers[i as usize] {
                if !std::mem::replace(&mut reached[r as usize], true) {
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
                        covered.contains_key(r) && self.nan_through(&self.insts[*r as usize].op) == Nan::Kept
                    })
                {
                    covered.insert(i, ());
                } else if readers[i as usize].iter().any(|&r| self.nan_through(&self.insts[r as usize].op) == Nan::Lost) {
                    tests[i as usize] = true;
                    covered.insert(i, ());
                    found += 1;
                }
            }
        }
        let size: usize = blocks().map(|b| body(b).len()).sum();
        let cost = found + 8;
        if saved < cost + least || (saved - cost) * 20 < size * usize::from(least > 0) {
            return None;
        }
        Some(Plan { region, start, skip, guards, tests, reached, together })
    }

    /// Whether `i` must not run once a test has hit.
    fn waits_for_tests(&self, i: u32) -> bool {
        matches!(self.insts[i as usize].op, Op::Call(f, _)
            if ["discard", "textureStore", "bufferStore", "rawBufferStore"].iter().any(|p| self.short_name(f).starts_with(p)))
    }

    /// The program with plain products, and behind it, for where one of them made a NaN that
    /// could have been lost, the program as it was (see the module's notes). Left alone where
    /// that saves fewer than `least` instructions.
    pub(super) fn redo_on_nan(&mut self, least: usize) -> bool {
        let Some(plan) = self.plan_redo(least) else { return false };
        let Plan { mut region, mut start, skip, guards, tests, reached, together } = plan;
        if skip > 0 {
            let tail = self.blocks[start].body.split_off(skip);
            let first = self.new_block();
            let term = self.blocks[start].term.replace(Term::Br(first));
            for &s in successors(term).iter() {
                self.phis_from(s, start, first);
            }
            self.blocks[first] = Block { phis: Vec::new(), body: tail, term };
            region[start] = false;
            region.push(true);
            start = first;
        }
        let members: Vec<usize> = (0..self.blocks.len()).filter(|&b| region[b]).collect();
        let slow = self.copy_blocks(&members);
        let (check, end) = (self.new_block(), self.new_block());
        self.blocks[end].term = Some(Term::Ret);
        for &b in slow.values() {
            if matches!(self.blocks[b].term, Some(Term::Ret)) {
                self.blocks[b].term = Some(Term::Br(end));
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

        let hit = self.test_and_wait(start, &members, &tests, &reached, &repl, &tested, check);
        repl.resize(self.insts.len(), None);
        self.substitute(&repl);

        let mut hit = hit;
        if self.pixel {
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
        self.blocks[check].term = Some(Term::CondBr(hit, slow[&start], end));
        true
    }

    /// `product`'s factors as `FMad(x, y, +0.0)`: one rounding, so an underflow keeps its sign.
    fn signed_product(&mut self, product: V) -> Op {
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
    fn copy_blocks(&mut self, members: &[usize]) -> FxHashMap<usize, usize> {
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
                Term::Br(s) => Term::Br(to_block[&s]),
                Term::CondBr(c, s, e) => Term::CondBr(value(c), to_block[&s], to_block[&e]),
                Term::Ret => Term::Ret,
            });
            self.blocks[to_block[&b]] = block;
            if self.whole_quad.contains(&b) {
                self.whole_quad.insert(to_block[&b]);
            }
        }
        for (&i, &copy) in &to_inst {
            if self.hoisted.contains(&i) {
                self.hoisted.insert(copy);
            }
            if let Some(&a) = self.exact_rcps.get(&i) {
                self.exact_rcps.insert(copy, value(a));
            }
        }
        to_block
    }

    /// Puts the tests into the first run and keeps what must wait for them; every return goes to
    /// `check`. Returns whether a test hit, as `check` has it.
    #[allow(clippy::too_many_arguments)]
    fn test_and_wait(
        &mut self,
        start: usize,
        members: &[usize],
        tests: &[bool],
        reached: &[bool],
        repl: &[Option<V>],
        tested: &FxHashMap<u32, (V, bool)>,
        check: usize,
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
                Some(Term::Ret) => {
                    returns.push(b);
                    Some(Term::Br(check))
                }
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
            for &head in successors(self.blocks[latch].term).iter().filter(|&&h| place[h] <= place[latch]) {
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
