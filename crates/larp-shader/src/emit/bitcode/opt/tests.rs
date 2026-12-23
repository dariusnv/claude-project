//! The passes against an interpreter: the interpreter, the generator of random programs, and
//! one test a pass where a program shaped for it shows more. (After larpmorebetter's tests in
//! `emit/bitcode/opt.rs`. This file is left out of `larp_shader::sources`: it makes no code.)

use super::*;

/// `main` with one block and a function of each kind of effect.
struct Kit {
    m: Module,
    b: usize,
    pure: V,
    reads: V,
    writes: V,
}

fn kit() -> Kit {
    let mut m = Module::default();
    let i32t = m.int(32);
    let void = m.void();
    let fty = m.func_ty(i32t, vec![i32t, i32t]);
    m.ptr(fty);
    let pure = m.function("dx.op.pure.i32", fty, Some(Attr::ReadNone), false);
    let reads = m.function("dx.op.bufferLoad.i32", fty, Some(Attr::ReadOnly), false);
    let writes = m.function("dx.op.bufferStore.i32", fty, Some(Attr::NoUnwind), false);
    let main_ty = m.func_ty(void, vec![]);
    m.ptr(main_ty);
    m.function("main", main_ty, None, true);
    let b = m.new_block();
    Kit {
        m,
        b,
        pure,
        reads,
        writes,
    }
}

/// Runs `m` on `inputs`: the stores it makes, in order (and how it
/// ended). Reads a value before its definition ran: a panic.
pub(super) fn run(m: &Module, inputs: &[u32]) -> Vec<(String, Vec<u64>)> {
    let mut vals: Vec<Option<u64>> = vec![None; m.insts.len()];
    let mut memory = [0u64; 16];
    let mut trace = Vec::new();
    let eval = |vals: &[Option<u64>], v: V| -> u64 {
        match v {
            V::Inst(i) => vals[i as usize].expect("a value defined before its use"),
            V::Const(c) => {
                match (&m.consts[c as usize].1, m.int_bits(m.consts[c as usize].0)) {
                    (Const::Int(x), Some(bits)) => *x as u64 & mask(bits),
                    (Const::Half(bits), _) => u64::from(*bits),
                    (Const::Float(bits), _) => u64::from(*bits),
                    _ => 0,
                }
            }
            _ => panic!("a global or function as a value"),
        }
    };
    let (mut b, mut from) = (0usize, usize::MAX);
    for _ in 0..4000 {
        let blk = &m.blocks[b];
        // Joins take their values together, before any is assigned.
        let joined: Vec<(u32, u64)> = blk
            .phis
            .iter()
            .map(|&p| {
                let Op::Phi(incoming) = &m.insts[p as usize].op else {
                    panic!("a join")
                };
                let v = incoming
                    .iter()
                    .find(|x| x.1 == from)
                    .expect("a value for the edge taken");
                (p, eval(&vals, v.0))
            })
            .collect();
        for (p, x) in joined {
            vals[p as usize] = Some(x);
        }
        for &i in &blk.body {
            let inst = &m.insts[i as usize];
            let bits = m.int_bits(inst.ty);
            let float = |x: u64| f32::from_bits(x as u32);
            let r = match &inst.op {
                Op::Bin(op, x, y) => {
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    match bits {
                        Some(bits) => {
                            let r = match op {
                                Bin::Add => x.wrapping_add(y),
                                Bin::Sub => x.wrapping_sub(y),
                                Bin::Mul => x.wrapping_mul(y),
                                Bin::And => x & y,
                                Bin::Or => x | y,
                                Bin::Xor => x ^ y,
                                Bin::Shl => x << y,
                                Bin::LShr => x >> y,
                                Bin::AShr => (signed(bits, x) >> y) as u64,
                                _ => panic!("no divisions here"),
                            };
                            r & mask(bits)
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            let r = match op {
                                Bin::Add => x + y,
                                Bin::Sub => x - y,
                                Bin::SDiv => x / y,
                                _ => x * y,
                            };
                            u64::from(r.to_bits())
                        }
                    }
                }
                Op::Cmp(p, x, y) => {
                    let wide = m.int_bits(m.type_of(*x));
                    let (x, y) = (eval(&vals, *x), eval(&vals, *y));
                    let holds = match wide {
                        Some(bits) => {
                            let (sx, sy) = (signed(bits, x), signed(bits, y));
                            match *p {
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
                        }
                        None => {
                            let (x, y) = (float(x), float(y));
                            if x.is_nan() || y.is_nan() {
                                p & 8 != 0
                            } else {
                                (p & 1 != 0 && x == y)
                                    || (p & 2 != 0 && x > y)
                                    || (p & 4 != 0 && x < y)
                            }
                        }
                    };
                    u64::from(holds)
                }
                Op::Select(c, t, f) => {
                    if eval(&vals, *c) != 0 {
                        eval(&vals, *t)
                    } else {
                        eval(&vals, *f)
                    }
                }
                Op::Cast(op, x) => {
                    let from_bits = m.int_bits(m.type_of(*x));
                    let x = eval(&vals, *x);
                    match (op, from_bits, bits) {
                        (Cast::Bitcast, _, _) => x,
                        (Cast::ZExt, _, _) => x,
                        (Cast::SExt, Some(f), Some(t)) => signed(f, x) as u64 & mask(t),
                        (Cast::Trunc, _, Some(t)) => x & mask(t),
                        (Cast::UiToFp, Some(_), None) => u64::from((x as f32).to_bits()),
                        (Cast::SiToFp, Some(f), None) => {
                            u64::from((signed(f, x) as f32).to_bits())
                        }
                        _ => panic!("a cast the generator does not make"),
                    }
                }
                Op::Call(f, args) => {
                    let a: Vec<u64> = args.iter().map(|&v| eval(&vals, v)).collect();
                    let name = m.funcs[*f as usize].name.as_str();
                    match name {
                        "dx.op.flattenedThreadIdInGroup.i32" => u64::from(inputs[0]),
                        "dx.op.loadInput.i32" | "dx.op.groupId.i32" => {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()])
                        }
                        "dx.op.loadInput.f16" => {
                            u64::from(inputs[(a[0] ^ a[1]) as usize % inputs.len()] as u16)
                        }
                        "dx.op.unaryBits.i32" if a[0] == 31 => {
                            u64::from((a[1] as u32).count_ones())
                        }
                        "dx.op.pure.i32" => a[0].min(a[1]),
                        "dx.op.cbufferLoadLegacy.i32" => u64::from(
                            inputs[a[0] as usize % inputs.len()].rotate_left(a[1] as u32 & 31),
                        ),
                        "dx.op.bufferLoad.i32" => memory[(a[0] ^ a[1]) as usize % 16],
                        "dx.op.waveReadLaneFirst.i32" => a[0] ^ a[1],
                        "dx.op.createHandle" | "dx.op.annotateHandle" => 0,
                        "dx.op.waveAnyTrue" => a[1],
                        "dx.op.rawBufferLoad.i32" => u64::from(inputs[a[2] as usize % inputs.len()]),
                        "dx.op.loadInput.f32" | "dx.op.sampleLevel.f32" => {
                            u64::from(inputs[a[1] as usize % inputs.len()])
                        }
                        "dx.op.unary.f32" | "dx.op.binary.f32" | "dx.op.tertiary.f32" => {
                            u64::from(float_op(a[0], &a[1..]).to_bits())
                        }
                        _ => {
                            memory[a[0] as usize % 16] = a[1];
                            trace.push((name.to_owned(), a));
                            0
                        }
                    }
                }
                Op::Extract(x, _) => eval(&vals, *x),
                _ => panic!("an instruction the generator does not make"),
            };
            vals[i as usize] = Some(r);
        }
        from = b;
        b = match blk.term.expect("a terminator") {
            Term::Ret => {
                trace.push(("ret".into(), Vec::new()));
                return trace;
            }
            Term::Br(t) => t,
            Term::CondBr(c, t, f) => {
                if eval(&vals, c) != 0 {
                    t
                } else {
                    f
                }
            }
        };
    }
    trace.push(("still running".into(), Vec::new()));
    trace
}

fn float_op(code: u64, a: &[u64]) -> f32 {
    let f: Vec<f32> = a.iter().map(|&x| f32::from_bits(x as u32)).collect();
    match (code, f.as_slice()) {
        (6, [x]) => x.abs(),
        (7, [x]) if x.is_nan() => 0.0,
        // (Of -0 too it is +0, on the card.)
        (7, [x]) if *x <= 0.0 => 0.0,
        (7, [x]) => x.min(1.0),
        (24, [x]) => x.sqrt(),
        (25, [x]) => 1.0 / x.sqrt(),
        (35, [x, y]) => x.max(*y),
        (36, [x, y]) => x.min(*y),
        (46, [x, y, z]) if *z == 0.0 => x.mul_add(*y, *z),
        (46, [x, y, z]) => x * y + z,
        _ => panic!("a float operation the interpreter does not run"),
    }
}

/// A random structured program over a few registers, as the lowering
/// makes them: every register joined at every join, conditions tested
/// again behind their branch, values computed again.
struct Gen {
    k: Kit,
    rng: u64,
    regs: Vec<V>,
    conds: Vec<V>,
    cur: usize,
    input: V,
    table: V,
    wave: V,
    /// The operands of the block's last read (to read the place again,
    /// and to store to it).
    last: Option<(V, V)>,
}

impl Gen {
    fn next(&mut self, n: u64) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 11) % n
    }

    fn reg(&mut self) -> V {
        let n = self.next(self.regs.len() as u64) as usize;
        self.regs[n]
    }

    /// A register or a small constant.
    fn value(&mut self) -> V {
        match self.next(4) {
            0 => {
                let k = [0u32, 1, 2, 31, u32::MAX, 0x8000_0000, 7][self.next(7) as usize];
                self.k.m.i32(k)
            }
            _ => self.reg(),
        }
    }

    fn cond(&mut self) -> V {
        let c = self.cur;
        let made = match self.next(6) {
            0 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                return self.conds[n];
            }
            1 if self.conds.len() > 1 => {
                let (a, b) = (
                    self.next(self.conds.len() as u64),
                    self.next(self.conds.len() as u64),
                );
                let op = [Bin::And, Bin::Or, Bin::Xor][self.next(3) as usize];
                self.k
                    .m
                    .bin(c, op, self.conds[a as usize], self.conds[b as usize])
            }
            2 if !self.conds.is_empty() => {
                let n = self.next(self.conds.len() as u64) as usize;
                let t = self.k.m.bool(true);
                self.k.m.bin(c, Bin::Xor, self.conds[n], t)
            }
            _ => {
                let p = pred::EQ + self.next(10) as u8;
                let (x, y) = (self.reg(), self.value());
                self.k.m.cmp(c, p, x, y)
            }
        };
        self.conds.push(made);
        made
    }

    fn statement(&mut self) {
        let c = self.cur;
        let d = self.next(self.regs.len() as u64) as usize;
        let i32t = self.k.m.int(32);
        let f32t = self.k.m.float();
        let r = match self.next(14) {
            0..=3 => {
                let op = [Bin::Add, Bin::Sub, Bin::Mul, Bin::And, Bin::Or, Bin::Xor]
                    [self.next(6) as usize];
                let (x, y) = (self.value(), self.value());
                self.k.m.bin(c, op, x, y)
            }
            4 => {
                let op = [Bin::Shl, Bin::LShr, Bin::AShr][self.next(3) as usize];
                let x = self.value();
                let by = self.next(32) as u32;
                let by = self.k.m.i32(by);
                self.k.m.bin(c, op, x, by)
            }
            5 | 6 => {
                // A guarded write: the old value where the guard fails.
                let g = self.cond();
                let x = self.value();
                self.k.m.select(self.cur, g, x, self.regs[d])
            }
            7 => {
                let (x, y) = (self.value(), self.value());
                let f = [self.k.pure, self.input, self.table, self.wave][self.next(4) as usize];
                self.k.m.call(c, f, vec![x, y])
            }
            8 | 9 => {
                let again = self.next(2) == 0;
                let (x, y) = match self.last {
                    Some(last) if again => last,
                    _ => (self.value(), self.value()),
                };
                self.last = Some((x, y));
                self.k.m.call(c, self.k.reads, vec![x, y])
            }
            10 => {
                // A store, half the time to the place read last.
                let (mut x, y) = (self.value(), self.value());
                let there = self.next(2) == 0;
                if let Some((a, b)) = self.last
                    && there
                {
                    x = self.k.m.bin(c, Bin::Xor, a, b);
                }
                self.k.m.call(c, self.k.writes, vec![x, y]);
                return;
            }
            11 => {
                // Float arithmetic, read back as bits.
                let (x, y) = (self.value(), self.value());
                let (x, y) = (
                    self.k.m.cast(c, Cast::Bitcast, x, f32t),
                    self.k.m.cast(c, Cast::Bitcast, y, f32t),
                );
                let op = [Bin::Add, Bin::Sub, Bin::Mul][self.next(3) as usize];
                let f = self.k.m.bin(c, op, x, y);
                if self.next(2) == 0 {
                    let p = self.next(16) as u8;
                    let t = self.k.m.cmp(c, p, f, y);
                    self.conds.push(t);
                }
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
            12 => {
                let g = self.cond();
                self.k.m.cast(self.cur, Cast::ZExt, g, i32t)
            }
            _ => {
                let x = self.value();
                let f = self.k.m.cast(c, Cast::Bitcast, x, f32t);
                self.k.m.cast(c, Cast::Bitcast, f, i32t)
            }
        };
        self.regs[d] = r;
    }

    fn code(&mut self, depth: u32) {
        for _ in 0..1 + self.next(6) {
            match self.next(8) {
                0 | 1 if depth > 0 => self.branch(depth - 1),
                2 if depth > 0 => self.repeat(depth - 1),
                _ => self.statement(),
            }
        }
    }

    /// if / else, every register joined.
    fn branch(&mut self, depth: u32) {
        let c = self.cond();
        let i32t = self.k.m.int(32);
        let (then, other, join) = (
            self.k.m.new_block(),
            self.k.m.new_block(),
            self.k.m.new_block(),
        );
        self.k.m.terminate(self.cur, Term::CondBr(c, then, other));
        let (before, known) = (self.regs.clone(), self.conds.len());
        self.cur = then;
        self.last = None;
        self.code(depth);
        let (then_regs, then_end) = (std::mem::replace(&mut self.regs, before), self.cur);
        self.k.m.terminate(then_end, Term::Br(join));
        self.conds.truncate(known);
        self.cur = other;
        self.last = None;
        if self.next(3) != 0 {
            self.code(depth);
        }
        let other_end = self.cur;
        self.k.m.terminate(other_end, Term::Br(join));
        self.conds.truncate(known);
        for (r, &t) in then_regs.iter().enumerate() {
            let p = self.k.m.phi(join, i32t);
            self.k
                .m
                .set_phi(p, vec![(t, then_end), (self.regs[r], other_end)]);
            self.regs[r] = p;
        }
        self.cur = join;
        self.last = None;
    }

    /// A loop that runs at most a few times, every register joined at
    /// its head.
    fn repeat(&mut self, depth: u32) {
        let i32t = self.k.m.int(32);
        let (head, exit) = (self.k.m.new_block(), self.k.m.new_block());
        let before = self.cur;
        self.k.m.terminate(before, Term::Br(head));
        let entering = self.regs.clone();
        let joins: Vec<V> = (0..self.regs.len())
            .map(|_| self.k.m.phi(head, i32t))
            .collect();
        let count = self.k.m.phi(head, i32t);
        self.regs = joins.clone();
        let known = self.conds.len();
        self.cur = head;
        self.last = None;
        self.code(depth);
        let one = self.k.m.i32(1);
        let next = self.k.m.bin(self.cur, Bin::Add, count, one);
        let limit = 1 + self.next(3) as u32;
        let limit = self.k.m.i32(limit);
        let mut more = self.k.m.cmp(self.cur, pred::IULT, next, limit);
        if self.next(2) == 0 {
            let c = self.cond();
            more = self.k.m.bin(self.cur, Bin::And, more, c);
        }
        let latch = self.cur;
        self.k.m.terminate(latch, Term::CondBr(more, head, exit));
        for (r, &p) in joins.iter().enumerate() {
            self.k
                .m
                .set_phi(p, vec![(entering[r], before), (self.regs[r], latch)]);
        }
        let zero = self.k.m.i32(0);
        self.k.m.set_phi(count, vec![(zero, before), (next, latch)]);
        self.conds.truncate(known);
        self.cur = exit;
        self.last = None;
    }
}

fn random_program(seed: u64) -> Module {
    let mut k = kit();
    let i32t = k.m.int(32);
    let fty = k.m.func_ty(i32t, vec![i32t, i32t]);
    let input =
        k.m.function("dx.op.loadInput.i32", fty, Some(Attr::ReadNone), false);
    let table = k.m.function(
        "dx.op.cbufferLoadLegacy.i32",
        fty,
        Some(Attr::ReadOnly),
        false,
    );
    let wave = k.m.function(
        "dx.op.waveReadLaneFirst.i32",
        fty,
        Some(Attr::NoUnwind),
        false,
    );
    let b = k.b;
    let mut g = Gen {
        k,
        rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
        regs: Vec::new(),
        conds: Vec::new(),
        cur: b,
        input,
        table,
        wave,
        last: None,
    };
    for r in 0..5 {
        let (x, y) = (g.k.m.i32(r), g.k.m.i32(r * 3));
        let v = g.k.m.call(b, input, vec![x, y]);
        g.regs.push(v);
    }
    g.code(3);
    g.code(2);
    // Every register is read at the end.
    for r in 0..g.regs.len() {
        let at = g.k.m.i32(r as u32);
        g.k.m.call(g.cur, g.k.writes, vec![at, g.regs[r]]);
    }
    g.k.m.terminate(g.cur, Term::Ret);
    g.k.m
}

fn body_ops(m: &Module) -> usize {
    m.blocks.iter().map(|b| b.body.len() + b.phis.len()).sum()
}

fn inputs(seed: u32) -> Vec<Vec<u32>> {
    let word = |n: u32, i: u32| match n {
        0 => 0,
        1 => i,
        2 => u32::MAX - i,
        _ => (seed ^ n).wrapping_mul(0x9E37_79B9).rotate_left(i * 5) ^ (i << 28),
    };
    (0..6).map(|n| (0..7).map(|i| word(n, i)).collect()).collect()
}

#[test]
fn every_pass_leaves_what_random_programs_store() {
    let mut removed = 0;
    for seed in 1..=400u64 {
        let plain = random_program(seed);
        let inputs = inputs(seed as u32);
        let expected: Vec<_> = inputs.iter().map(|i| run(&plain, i)).collect();
        for passes in [DEAD, FOLD, REUSE, FACTS, LOADS, FIXED, HOIST, FLAT, FOLD | FACTS, FOLD | REUSE | DEAD, ALL] {
            let mut m = random_program(seed);
            m.optimise(passes);
            for (i, want) in inputs.iter().zip(&expected) {
                assert_eq!(&run(&m, i), want, "seed {seed}, passes {passes}");
            }
            if passes == ALL {
                removed += body_ops(&plain) - body_ops(&m);
            }
            m.write();
        }
    }
    assert!(removed > 4000, "{removed} instructions removed");
}

/// A program of floats: `loadInput.f32` in, `storeOutput.f32` out.
struct Floats {
    m: Module,
    b: usize,
    input: V,
    output: V,
}

impl Floats {
    fn new() -> Self {
        let Kit { mut m, b, .. } = kit();
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let ty = m.func_ty(f32t, vec![i32t, i32t]);
        m.ptr(ty);
        let input = m.function("dx.op.loadInput.f32", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, f32t]);
        m.ptr(ty);
        let output = m.function("dx.op.storeOutput.f32", ty, Some(Attr::NoUnwind), false);
        Self { m, b, input, output }
    }
    fn input(&mut self, slot: u32) -> V {
        let args = vec![self.m.i32(4), self.m.i32(slot)];
        self.m.call(self.b, self.input, args)
    }
    fn op(&mut self, name: &str, code: u32, args: &[V]) -> V {
        let (i32t, f32t) = (self.m.int(32), self.m.float());
        let ty = self.m.func_ty(f32t, std::iter::once(i32t).chain(args.iter().map(|_| f32t)).collect());
        self.m.ptr(ty);
        let f = self.m.function(name, ty, Some(Attr::ReadNone), false);
        let code = self.m.i32(code);
        self.m.call(self.b, f, std::iter::once(code).chain(args.iter().copied()).collect())
    }
    fn saturate(&mut self, x: V) -> V {
        self.op("dx.op.unary.f32", 7, &[x])
    }
    /// The lowering's legacy multiply.
    fn legacy_mul(&mut self, x: V, y: V) -> V {
        let (b, zero) = (self.b, self.m.f32(0));
        let product = self.m.bin(b, Bin::Mul, x, y);
        let (p, q) = (self.m.cmp(b, pred::OEQ, x, zero), self.m.cmp(b, pred::OEQ, y, zero));
        let any = self.m.bin(b, Bin::Or, p, q);
        self.m.select(b, any, zero, product)
    }
    /// Stores `v` to column 0 of the output `id`.
    fn store(&mut self, id: u32, v: V) {
        let zero = self.m.i32(0);
        let args = vec![self.m.i32(5), self.m.i32(id), zero, zero, v];
        self.m.call(self.b, self.output, args);
    }
    fn done(mut self) -> Module {
        self.m.terminate(self.b, Term::Ret);
        self.m
    }
}

fn guards(m: &Module) -> usize {
    let ops = m.blocks.iter().flat_map(|b| &b.body).map(|&i| &m.insts[i as usize].op);
    ops.filter(|op| matches!(op, Op::Cmp(pred::OEQ, ..))).count()
}

fn fmads(m: &Module) -> usize {
    let ops = m.blocks.iter().flat_map(|b| &b.body).map(|&i| &m.insts[i as usize].op);
    ops.filter(|op| matches!(op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.tertiary.f32")).count()
}

/// `shape` stores the same optimised as not, on every triple of awkward floats a program may load
/// (`finite.rs`: numbers; one NaN is as good as another), and the optimised module.
fn same_on_awkward_floats(shape: fn() -> Module) -> Module {
    const AWKWARD: [f32; 9] = [0.0, -0.0, 1.0, -5.0, 0.1, -0.333, 1e-30, 1e30, -3e38];
    let (plain, mut m) = (shape(), shape());
    m.optimise(ALL);
    let stored = |m: &Module, inputs: &[u32]| -> Vec<u32> {
        let word = |x: u64| if f32::from_bits(x as u32).is_nan() { 0x7FC0_0000 } else { x as u32 };
        run(m, inputs).iter().filter(|(_, a)| a.len() == 5).map(|(_, a)| word(a[4])).collect()
    };
    for x in AWKWARD {
        for y in AWKWARD {
            for z in AWKWARD {
                let inputs = [x, y, z].map(f32::to_bits);
                assert_eq!(stored(&m, &inputs), stored(&plain, &inputs), "{x} {y} {z}");
            }
        }
    }
    m.write();
    m
}

#[test]
fn a_guard_of_two_numbers_goes_and_the_sign_of_its_zero_stays_where_it_shows() {
    // Two saturated factors into a sum with 1: nothing sees the product's zero.
    let m = same_on_awkward_floats(|| {
        let mut s = Floats::new();
        let (x, y) = (s.input(0), s.input(1));
        let (x, y) = (s.saturate(x), s.saturate(y));
        let p = s.legacy_mul(x, y);
        let p = s.op("dx.op.unary.f32", 6, &[p]);
        s.store(0, p);
        s.done()
    });
    assert_eq!(guards(&m), 0);
    // One factor as it was read, a number too.
    let m = same_on_awkward_floats(|| {
        let mut s = Floats::new();
        let (x, y) = (s.input(0), s.input(1));
        let x = s.saturate(x);
        let p = s.legacy_mul(x, y);
        let p = s.op("dx.op.unary.f32", 6, &[p]);
        s.store(0, p);
        s.done()
    });
    assert_eq!((guards(&m), fmads(&m)), (0, 0));
    // Both as read, and stored: 0 x -5 must stay +0.
    let m = same_on_awkward_floats(|| {
        let mut s = Floats::new();
        let (x, y) = (s.input(0), s.input(1));
        let p = s.legacy_mul(x, y);
        s.store(0, p);
        s.done()
    });
    assert_eq!((guards(&m), fmads(&m)), (0, 1));
}

#[test]
fn products_contract_but_not_into_strict_outputs_nor_against_themselves() {
    // `store` 1 is a position; 2 is `x*z - z*x`, exactly zero.
    fn shape() -> Module {
        let mut s = Floats::new();
        let (x, y, z) = (s.input(0), s.input(1), s.input(2));
        for id in 0..2 {
            let (x, b) = (s.op("dx.op.binary.f32", 35 + id, &[x, z]), s.b);
            let m = s.m.bin(b, Bin::Mul, x, y);
            let sum = s.m.bin(b, Bin::Add, m, z);
            s.store(id, sum);
        }
        let b = s.b;
        let (p, q) = (s.m.bin(b, Bin::Mul, x, z), s.legacy_mul(z, x));
        let minus = s.m.f32(0x8000_0000);
        let q = s.m.bin(b, Bin::Sub, minus, q);
        let r = s.m.bin(b, Bin::Add, p, q);
        s.store(2, r);
        s.m.strict_outputs = vec![1];
        s.done()
    }
    // (One is a sum's, one keeps the sign of `z*x`'s zero.)
    assert_eq!(fmads(&same_on_awkward_floats(shape)), 2);
}

#[test]
fn a_guard_moves_over_the_sum_where_the_addend_cannot_be_minus_zero() {
    fn mac(z_is_abs: bool) -> Module {
        let mut s = Floats::new();
        let (x, y, z) = (s.input(0), s.input(1), s.input(2));
        let z = if z_is_abs { s.op("dx.op.unary.f32", 6, &[z]) } else { z };
        let p = s.legacy_mul(x, y);
        let sum = s.m.bin(s.b, Bin::Add, p, z);
        s.store(0, sum);
        s.done()
    }
    let m = same_on_awkward_floats(|| mac(true));
    assert_eq!((fmads(&m), guards(&m)), (1, 0));
    // A sum with -0 shows the sign of the product's zero: not one operation.
    let m = same_on_awkward_floats(|| mac(false));
    assert_eq!((fmads(&m), guards(&m)), (1, 0));
}

/// A loop of four turns that sums a raw buffer's word 1, through a view that can be written or
/// not, and stores the sum after it, or in each turn too. How many reads its body keeps.
fn reads_left_in_the_loop(props: u32, store_inside: bool) -> usize {
    let shape = || {
        let Kit { mut m, b, writes, .. } = kit();
        let i32t = m.int(32);
        let handle = m.ptr(i32t);
        let pair = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ty = m.func_ty(handle, vec![i32t]);
        m.ptr(ty);
        let create = m.function("dx.op.createHandle", ty, Some(Attr::ReadOnly), false);
        let ty = m.func_ty(handle, vec![i32t, handle, pair]);
        m.ptr(ty);
        let annotate = m.function("dx.op.annotateHandle", ty, Some(Attr::ReadNone), false);
        let ty = m.func_ty(i32t, vec![i32t, handle, i32t]);
        m.ptr(ty);
        let load = m.function("dx.op.rawBufferLoad.i32", ty, Some(Attr::ReadOnly), false);
        let [zero, one, four, op, kind] = [0, 1, 4, 139, props].map(|k| m.i32(k));
        let props = m.aggregate(pair, &[kind, zero]);
        let h = m.call(b, create, vec![zero]);
        let h = m.call(b, annotate, vec![op, h, props]);
        let (head, exit) = (m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let (count, sum) = (m.phi(head, i32t), m.phi(head, i32t));
        let word = m.call(head, load, vec![op, h, one]);
        let total = m.bin(head, Bin::Add, sum, word);
        let next = m.bin(head, Bin::Add, count, one);
        if store_inside {
            m.call(head, writes, vec![count, total]);
        }
        let more = m.cmp(head, pred::IULT, next, four);
        m.terminate(head, Term::CondBr(more, head, exit));
        m.set_phi(count, vec![(zero, b), (next, head)]);
        m.set_phi(sum, vec![(zero, b), (total, head)]);
        m.call(exit, writes, vec![zero, total]);
        m.terminate(exit, Term::Ret);
        m
    };
    let (plain, mut m) = (shape(), shape());
    m.optimise(HOIST);
    let inputs = [3, 5, 7];
    assert_eq!(run(&m, &inputs), run(&plain, &inputs));
    let is_read = |&&i: &&u32| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32");
    m.blocks[1].body.iter().filter(is_read).count()
}

#[test]
fn a_read_leaves_a_loop_only_where_nothing_in_it_can_change_the_buffer() {
    assert_eq!(reads_left_in_the_loop(11, false), 0);
    assert_eq!(reads_left_in_the_loop(11, true), 1);
    assert_eq!(reads_left_in_the_loop(11 | 0x1000, false), 1);
}

/// Statements over a few float registers, legacy multiplies most of all, with branches, a loop
/// a compare of floats leaves, and stores between them.
/// With `cuts`, atomics of a value and barriers stand anywhere in it.
fn legacy_program(seed: u64, cuts: bool) -> Module {
    struct Prog {
        s: Floats,
        rng: u64,
        regs: Vec<V>,
        cuts: bool,
    }
    impl Prog {
        fn next(&mut self, n: u64) -> u64 {
            self.rng ^= self.rng << 13;
            self.rng ^= self.rng >> 7;
            self.rng ^= self.rng << 17;
            (self.rng >> 11) % n
        }
        fn reg(&mut self) -> V {
            let n = self.next(self.regs.len() as u64) as usize;
            self.regs[n]
        }
        fn block(&mut self, len: u64) {
            for _ in 0..len {
                if self.cuts && self.next(9) == 0 {
                    let (i32t, f32t, void) = (self.s.m.int(32), self.s.m.float(), self.s.m.void());
                    let ty = self.s.m.func_ty(void, vec![i32t, i32t, f32t]);
                    self.s.m.ptr(ty);
                    let f = self.s.m.function("dx.op.atomicBinOp.f32", ty, Some(Attr::NoUnwind), false);
                    let args = vec![self.s.m.i32(78), self.s.m.i32(0), self.reg()];
                    self.s.m.call(self.s.b, f, args);
                }
                let (x, y) = (self.reg(), self.reg());
                let to = self.next(self.regs.len() as u64) as usize;
                let b = self.s.b;
                self.regs[to] = match self.next(12) {
                    0..=4 => self.s.legacy_mul(x, y),
                    5 | 6 => self.s.m.bin(b, Bin::Add, x, y),
                    7 => self.s.op("dx.op.binary.f32", 35, &[x, y]),
                    8 => self.s.saturate(x),
                    // Roots of absolute values only. A negative number over infinity is -0, over the
                    // bound a tiny negative number, whose root is no number: the limits do change that.
                    9 => {
                        let size = self.s.op("dx.op.unary.f32", 6, &[x]);
                        self.s.op("dx.op.unary.f32", 25, &[size])
                    }
                    10 => {
                        let c = self.s.m.cmp(b, pred::OLT, x, y);
                        self.s.m.select(b, c, y, x)
                    }
                    _ => {
                        let k = self.s.m.f32((-2.5f32).to_bits());
                        self.s.m.bin(b, Bin::SDiv, k, x)
                    }
                };
            }
        }
        fn join(&mut self, at: usize, ways: &[(usize, Vec<V>)]) {
            let f32t = self.s.m.float();
            for r in 0..self.regs.len() {
                let p = self.s.m.phi(at, f32t);
                let V::Inst(i) = p else { unreachable!() };
                self.s.m.insts[i as usize].op = Op::Phi(ways.iter().map(|w| (w.1[r], w.0)).collect());
                self.regs[r] = p;
            }
        }
    }
    let mut s = Floats::new();
    let regs = (0..5).map(|k| s.input(k)).collect();
    let mut p = Prog { s, rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1, regs, cuts };
    p.block(4);
    for part in 0..3 {
        let (x, y) = (p.reg(), p.reg());
        let before = p.s.b;
        let c = p.s.m.cmp(before, pred::OGT, x, y);
        if p.next(3) > 0 {
            let (then, after) = (p.s.m.new_block(), p.s.m.new_block());
            p.s.m.terminate(before, Term::CondBr(c, then, after));
            let kept = p.regs.clone();
            p.s.b = then;
            p.block(6);
            p.s.m.terminate(then, Term::Br(after));
            let made = p.regs.clone();
            p.s.b = after;
            p.join(after, &[(before, kept), (then, made)]);
        } else {
            // At most three turns, fewer where the compare says so.
            let (head, after) = (p.s.m.new_block(), p.s.m.new_block());
            p.s.m.terminate(before, Term::Br(head));
            let i32t = p.s.m.int(32);
            let kept = p.regs.clone();
            let turn = p.s.m.phi(head, i32t);
            p.join(head, &[(before, kept.clone()), (head, kept.clone())]);
            let joins = p.regs.clone();
            p.s.b = head;
            p.block(5);
            let (one, three) = (p.s.m.i32(1), p.s.m.i32(3));
            let next = p.s.m.bin(head, Bin::Add, turn, one);
            let first = p.s.m.i32(0);
            let V::Inst(t) = turn else { unreachable!() };
            p.s.m.insts[t as usize].op = Op::Phi(vec![(first, before), (next, head)]);
            for (r, j) in joins.iter().enumerate() {
                let V::Inst(j) = *j else { unreachable!() };
                p.s.m.insts[j as usize].op = Op::Phi(vec![(kept[r], before), (p.regs[r], head)]);
            }
            let (x, y) = (p.reg(), p.reg());
            let more = p.s.m.cmp(head, pred::OLT, x, y);
            let left = p.s.m.cmp(head, pred::IULT, next, three);
            let more = p.s.m.bin(head, Bin::And, more, left);
            p.s.m.terminate(head, Term::CondBr(more, head, after));
            p.s.b = after;
        }
        if part == 1 {
            // A store the second run may have to do in the first's place.
            let (i32t, f32t, void) = (p.s.m.int(32), p.s.m.float(), p.s.m.void());
            let ty = p.s.m.func_ty(void, vec![i32t, i32t, i32t, i32t, f32t]);
            p.s.m.ptr(ty);
            let f = p.s.m.function("dx.op.rawBufferStore.f32", ty, Some(Attr::NoUnwind), false);
            let v = p.reg();
            let (code, slot, zero) = (p.s.m.i32(140), p.s.m.i32(9), p.s.m.i32(0));
            let b = p.s.b;
            p.s.m.call(b, f, vec![code, slot, zero, zero, v]);
        }
        p.block(5);
    }
    for r in 0..5 {
        let v = p.regs[r];
        p.s.store(r as u32, v);
    }
    p.s.done()
}

/// Finite inputs into guarded programs with reciprocals and roots of zero in them: bounded at the
/// source they make no NaN the guarded ones do not, and the same values where no infinity comes up.
#[test]
fn bounded_sources_make_no_nan_the_guards_kept_out() {
    const INPUTS: [f32; 8] = [0.0, -0.0, 1.0, -5.0, 0.1, 30.0, -0.25, 2.0];
    let stored = |m: &Module, inputs: &[u32]| {
        let mut last = std::collections::BTreeMap::new();
        for (_, a) in run(m, inputs) {
            if let [_, id, _, _, v] = a.as_slice() {
                last.insert(*id, f32::from_bits(*v as u32));
            }
        }
        last
    };
    let (mut runs, mut wrong, mut differ) = (0, 0, 0);
    for seed in 1..=1200u64 {
        let plain = legacy_program(seed, false);
        let mut m = legacy_program(seed, false);
        m.finite_sources();
        m.drop_dead();
        for k in 0..40u64 {
            let inputs: Vec<u32> = (0..5u64)
                .map(|n| INPUTS[((seed * 7 + k * 31 + n * (k + 3)) * 0x9E37 >> 5) as usize % 8].to_bits())
                .collect();
            let (want, got) = (stored(&plain, &inputs), stored(&m, &inputs));
            runs += 1;
            let new_nan = want.iter().any(|(id, w)| !w.is_nan() && got[id].is_nan());
            wrong += u32::from(new_nan);
            differ += u32::from(!new_nan && want.iter().any(|(id, w)| w.is_finite() && w.to_bits() != got[id].to_bits()));
        }
    }
    println!("{wrong} new NaNs and {differ} other differences in {runs} runs");
    assert_eq!(wrong, 0);
}

/// Eighteen multiply-adds one side of a select reads, on a condition of the lane's own or of the
/// wave, with or without a store between them. The blocks and votes the branch round them makes.
fn branches_round_work(when: bool, uniform: bool, store_between: bool) -> (usize, usize) {
    let shape = || {
        let mut s = Floats::new();
        let (b, i32t) = (s.b, s.m.int(32));
        let ty = s.m.func_ty(i32t, vec![i32t, i32t]);
        s.m.ptr(ty);
        let name = if uniform { "dx.op.groupId.i32" } else { "dx.op.loadInput.i32" };
        let read = s.m.function(name, ty, Some(Attr::ReadNone), false);
        let zero = s.m.i32(0);
        let word = s.m.call(b, read, vec![zero, zero]);
        let c = s.m.cmp(b, pred::NE, word, zero);
        let x = s.input(1);
        let work = (0..18).fold(x, |a, _| s.op("dx.op.tertiary.f32", 46, &[a, x, x]));
        if store_between {
            s.store(1, x);
        }
        let r = if when { s.m.select(b, c, work, x) } else { s.m.select(b, c, x, work) };
        s.store(0, r);
        s.done()
    };
    let (plain, mut m) = (shape(), shape());
    m.guard_select_work();
    for word in [0, 1] {
        let inputs = [word, 0.5f32.to_bits()];
        assert_eq!(run(&m, &inputs), run(&plain, &inputs));
    }
    m.write();
    let votes = m.blocks.iter().flat_map(|b| &b.body).filter(
        |&&i| matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.waveAnyTrue"),
    );
    (m.blocks.len(), votes.count())
}

#[test]
fn work_only_a_select_needs_goes_behind_a_branch_but_not_over_a_store() {
    for when in [true, false] {
        assert_eq!(branches_round_work(when, true, false), (3, 0));
        assert_eq!(branches_round_work(when, false, false), (3, 1));
        assert_eq!(branches_round_work(when, false, true), (1, 0));
    }
}

/// A mesh program whose vertex count is read at the thread's index, behind a branch on the group's
/// index or the thread's, and shared from thread 0 through group memory. Whether the memory went,
/// and the module.
fn counts_shared(branch_on_thread: bool) -> (bool, Module) {
    let Kit { mut m, b, .. } = kit();
    let (i32t, void) = (m.int(32), m.void());
    let call = |m: &mut Module, b: usize, name: &str, ret: Ty, attr: Attr, args: &[V]| {
        let ty = m.func_ty(ret, args.iter().map(|_| i32t).collect());
        m.ptr(ty);
        let f = m.function(name, ty, Some(attr), false);
        m.call(b, f, args.to_vec())
    };
    let (zero, one, code) = (m.i32(0), m.i32(1), m.i32(80));
    let thread = call(&mut m, b, "dx.op.flattenedThreadIdInGroup.i32", i32t, Attr::ReadNone, &[zero]);
    let group = call(&mut m, b, "dx.op.groupId.i32", i32t, Attr::ReadNone, &[one, zero]);
    let c = m.cmp(b, pred::NE, if branch_on_thread { thread } else { group }, zero);
    let (then, join) = (m.new_block(), m.new_block());
    m.terminate(b, Term::CondBr(c, then, join));
    let at = m.bin(then, Bin::Add, thread, one);
    let read = call(&mut m, then, "dx.op.rawBufferLoad.i32", i32t, Attr::ReadOnly, &[zero, zero, at]);
    m.terminate(then, Term::Br(join));
    let count = m.phi(join, i32t);
    m.set_phi(count, vec![(thread, b), (read, then)]);
    let count = call(&mut m, join, "dx.op.waveReadLaneFirst.i32", i32t, Attr::NoUnwind, &[zero, count]);

    let (store, after) = (m.new_block(), m.new_block());
    let words = m.array(1, i32t);
    let lds = m.global("lds", words, 3);
    let c = m.cmp(join, pred::EQ, thread, zero);
    m.terminate(join, Term::CondBr(c, store, after));
    let place = m.element(store, lds, zero);
    m.store(store, place, count);
    m.terminate(store, Term::Br(after));
    call(&mut m, after, "dx.op.barrier", void, Attr::NoUnwind, &[code, one]);
    let place = m.element(after, lds, zero);
    let count = m.load(after, place);
    call(&mut m, after, "dx.op.setMeshOutputCounts", void, Attr::NoUnwind, &[code, count, thread]);
    m.terminate(after, Term::Ret);
    (m.counts_in_every_thread(), m)
}

#[test]
fn every_thread_makes_thread_zeros_counts_where_the_way_there_is_the_groups() {
    let (went, mut m) = counts_shared(false);
    assert!(went);
    m.optimise(ALL);
    // Words 0 and 1 are the thread's index and the group's; thread 0 reads word 1 where the
    // group's is not zero, and its own index, 0, where it is.
    for (thread, group, count) in [(0, 0, 0), (2, 0, 0), (0, 9, 9), (2, 9, 9)] {
        let trace = run(&m, &[thread, group, 5, 6]);
        assert_eq!(trace[0], ("dx.op.setMeshOutputCounts".into(), vec![80, count, u64::from(thread)]));
    }
    assert!(!counts_shared(true).0);
}
