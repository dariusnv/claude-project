//! Fewer values held in registers across loops.
//!
//! What a program makes before a loop and reads only after it holds a register in every turn.
//! The driver's compiler keeps the program's order here, and the card runs fewer waves at once
//! the more registers a program takes. Two shapes of it go, where what is held instead is held
//! already:
//!
//! - arithmetic on values that live across the loop anyway (or on constants) moves behind it;
//! - a join of `0` and `x * k`, `k` made of constants, beside the join of `0` and `x`: the
//!   product is made of the latter join where it is read.
//!
//! Nothing runs in a loop it was not in.

use super::*;
use std::rc::Rc;

/// Where a value is read: by an instruction, or at the end of a block (a join's value from it,
/// its branch's condition).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reader {
    Inst(u32),
    End(usize),
}

/// Where values are made and read.
struct Places {
    tree: Tree,
    loops: Vec<(usize, Vec<bool>)>,
    /// Per value: its block, and its readers.
    home: Vec<usize>,
    readers: Vec<Vec<Reader>>,
    /// Per value: made of constant buffers' fields and constants alone. The card reads those as
    /// operands or keeps them once for the wave.
    fixed: Vec<bool>,
    /// The blocks a value of a block can be read in from a loop's header on.
    reach: FxHashMap<(usize, usize), Rc<Vec<bool>>>,
    /// Fixed values made again: by block and value; and how many instructions of each block
    /// they are, at its start.
    again: FxHashMap<(usize, u32), V>,
    heads: FxHashMap<usize, usize>,
}

impl Places {
    fn at(&self, r: Reader) -> usize {
        match r {
            Reader::Inst(i) => self.home[i as usize],
            Reader::End(b) => b,
        }
    }

    /// Whether `v` lives into the loop header `h`, its reader `but` aside.
    fn lives(&mut self, m: &Module, v: u32, h: usize, but: Option<u32>) -> bool {
        let from = self.home[v as usize];
        let reach = self.reach.entry((h, from)).or_insert_with(|| {
            let mut seen = vec![false; m.blocks.len()];
            let mut stack = vec![h];
            while let Some(b) = stack.pop() {
                if b != from && !std::mem::replace(&mut seen[b], true) {
                    stack.extend(successors(m.blocks[b].term).iter().copied());
                }
            }
            Rc::new(seen)
        });
        let reach = reach.clone();
        self.readers[v as usize].iter().any(|&r| but.is_none_or(|i| r != Reader::Inst(i)) && reach[self.at(r)])
    }

    /// The headers of the loops `v` lives across: made before them, read in none of them.
    fn crossed(&mut self, m: &Module, v: u32) -> Vec<usize> {
        let b = self.home[v as usize];
        let around: Vec<usize> = (0..self.loops.len())
            .filter(|&l| {
                let (h, inside) = &self.loops[l];
                !inside[b]
                    && dominates(&self.tree.idom, b, *h)
                    && !self.readers[v as usize].iter().any(|&r| inside[self.at(r)])
            })
            .map(|l| self.loops[l].0)
            .collect();
        around.into_iter().filter(|&h| self.lives(m, v, h, None)).collect()
    }

    fn enters_loop(&self, from: usize, to: usize) -> bool {
        self.loops.iter().any(|l| l.1[to] && !l.1[from])
    }
}

impl Module {
    pub(super) fn hold_less(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        let tree = self.dominator_tree();
        let loops = self.loops(&tree);
        if loops.is_empty() {
            return;
        }
        if let Some(places) = self.places(tree, loops)
            && self.products_of_joins(places)
        {
            self.drop_dead_insts();
        }
        let tree = self.dominator_tree();
        let loops = self.loops(&tree);
        if let Some(places) = self.places(tree, loops) {
            self.behind_loops(places);
        }
    }

    /// `None` for a program that reads other lanes' values of its quad (a lane that does not
    /// run a block would not have what is made there).
    fn places(&self, tree: Tree, loops: Vec<(usize, Vec<bool>)>) -> Option<Places> {
        let n = self.insts.len();
        let quad = self.quad_funcs();
        let mut home = vec![usize::MAX; n];
        let mut readers = vec![Vec::new(); n];
        let mut fixed = vec![false; n];
        for &b in &tree.order {
            let block = &self.blocks[b];
            for &i in &block.phis {
                home[i as usize] = b;
                if let Op::Phi(incoming) = &self.insts[i as usize].op {
                    for &(v, from) in incoming {
                        if let V::Inst(j) = v {
                            readers[j as usize].push(Reader::End(from));
                        }
                    }
                }
            }
            for &i in &block.body {
                home[i as usize] = b;
                let op = &self.insts[i as usize].op;
                let mut of_fixed = true;
                for_each_operand(op, |v| {
                    if let V::Inst(j) = v {
                        readers[j as usize].push(Reader::Inst(i));
                        of_fixed &= fixed[j as usize];
                    }
                });
                fixed[i as usize] = of_fixed
                    && match op {
                        Op::Call(f, _) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            if quad[*f as usize] && !name.starts_with("dx.op.wave") {
                                return None;
                            }
                            ["dx.op.cbufferLoadLegacy.", "dx.op.createHandleFrom", "dx.op.annotateHandle"]
                                .iter()
                                .any(|p| name.starts_with(p))
                                || self.cheap(i)
                        }
                        Op::Extract(..) => true,
                        _ => self.cheap(i),
                    };
            }
            if let Some(Term::CondBr(V::Inst(j), ..)) = block.term {
                readers[j as usize].push(Reader::End(b));
            }
        }
        Some(Places { tree, loops, home, readers, fixed, reach: FxHashMap::default(), again: FxHashMap::default(), heads: FxHashMap::default() })
    }

    /// Whether `i` is a sum, product, bound or the like of 32 bits: no trip to the unit for
    /// roots and powers, no division.
    fn cheap(&self, i: u32) -> bool {
        let inst = &self.insts[i as usize];
        let word = matches!(self.types[inst.ty.0 as usize], TypeDef::Float) || self.int_bits(inst.ty) == Some(32);
        word && match &inst.op {
            Op::Bin(op, ..) => !matches!(op, Bin::UDiv | Bin::SDiv | Bin::URem),
            Op::Cast(Cast::Bitcast, _) => true,
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                "dx.op.unary.f32" => matches!(self.int_k(args[0]), Some((_, 6 | 7))),
                "dx.op.binary.f32" | "dx.op.binary.i32" | "dx.op.tertiary.f32" | "dx.op.tertiary.i32" => true,
                _ => false,
            },
            _ => false,
        }
    }

    /// Where among `block`'s instructions the first of `readers` stands, or their end.
    fn first_reader(&self, p: &Places, block: usize, readers: &[Reader]) -> usize {
        let body = &self.blocks[block].body;
        let here = |r: &Reader| matches!(*r, Reader::Inst(i) if p.home[i as usize] == block);
        let first = readers.iter().filter(|r| here(r)).filter_map(|&r| body.iter().position(|&x| r == Reader::Inst(x)));
        first.min().unwrap_or(body.len())
    }

    /// Moves arithmetic behind the loops it is only read after.
    fn behind_loops(&mut self, mut p: Places) {
        let order = p.tree.order.clone();
        let mut depth = vec![0usize; self.blocks.len()];
        for &b in &order[1..] {
            depth[b] = depth[p.tree.idom[b]] + 1;
        }
        // Readers before what they read.
        for &b in order.iter().rev() {
            // Values that would hold one other, the same, in their place.
            let mut trades: Vec<((u32, Vec<usize>), Vec<(u32, usize)>)> = Vec::new();
            for i in self.blocks[b].body.clone().into_iter().rev() {
                if !self.cheap(i) || p.fixed[i as usize] || p.readers[i as usize].is_empty() {
                    continue;
                }
                let mut to = p.readers[i as usize].iter().map(|&r| p.at(r)).fold(usize::MAX, |a, b| {
                    let (mut a, mut b) = (if a == usize::MAX { b } else { a }, b);
                    while a != b {
                        if depth[a] >= depth[b] {
                            a = p.tree.idom[a];
                        } else {
                            b = p.tree.idom[b];
                        }
                    }
                    a
                });
                while p.enters_loop(b, to) {
                    to = p.tree.idom[to];
                }
                if to == b {
                    continue;
                }
                let mut crossed = p.crossed(self, i);
                // (it still lives into a loop between its new place and its readers)
                crossed.retain(|&h| !dominates(&p.tree.idom, to, h));
                if crossed.is_empty() {
                    continue;
                }
                let mut held = Vec::new();
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v
                        && !p.fixed[j as usize]
                        && !held.contains(&j)
                    {
                        held.push(j);
                    }
                });
                held.retain(|&j| crossed.iter().any(|&h| !p.lives(self, j, h, Some(i))));
                match held[..] {
                    [] => self.move_down(&mut p, i, b, to),
                    [j] => match trades.iter_mut().find(|t| t.0.0 == j && t.0.1 == crossed) {
                        Some(trade) => trade.1.push((i, to)),
                        None => trades.push(((j, crossed), vec![(i, to)])),
                    },
                    _ => {}
                }
            }
            for (_, values) in trades.into_iter().filter(|t| t.1.len() > 1) {
                for (i, to) in values {
                    self.move_down(&mut p, i, b, to);
                }
            }
        }
    }

    fn move_down(&mut self, p: &mut Places, i: u32, from: usize, to: usize) {
        let at = self.first_reader(p, to, &p.readers[i as usize]);
        self.blocks[from].body.retain(|&x| x != i);
        self.blocks[to].body.insert(at, i);
        p.home[i as usize] = to;
    }

    /// `v` as `x * k`, `k` fixed: an `FMad` with `+0`, which gives `+0` for a zero `x`.
    fn fixed_product(&self, p: &Places, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let fixed = |v: V| matches!(v, V::Inst(j) if p.fixed[j as usize]);
        if self.funcs[*f as usize].name != "dx.op.tertiary.f32"
            || self.int_k(args[0]) != Some((32, 46))
            || !self.is_pos_zero_f32_const(args[3])
        {
            return None;
        }
        match (fixed(args[1]), fixed(args[2])) {
            (false, true) => Some((args[1], args[2])),
            (true, false) => Some((args[2], args[1])),
            _ => None,
        }
    }

    /// Joins of `0` and `x * k` that live across a loop, made of the join of `0` and `x` where
    /// they are read. What a constant buffer holds is taken as finite, as [`finite`] takes it:
    /// `0 * k + 0` is the `+0` the join had.
    fn products_of_joins(&mut self, mut p: Places) -> bool {
        let mut changed = false;
        for j in p.tree.order.clone() {
            // Per join of `0` and `x`: the joins of its products, with the product and `k`.
            let mut of: Vec<(u32, Vec<(u32, u32, V)>)> = Vec::new();
            for &i in &self.blocks[j].phis {
                let Op::Phi(incoming) = &self.insts[i as usize].op else { continue };
                let mut arms = incoming.iter().filter(|a| !self.is_pos_zero_f32_const(a.0));
                let (Some(&(V::Inst(product), from)), None) = (arms.next(), arms.next()) else { continue };
                let Some((x, k)) = self.fixed_product(&p, V::Inst(product)) else { continue };
                let same = |&q: &u32| {
                    matches!(&self.insts[q as usize].op, Op::Phi(other) if other.len() == incoming.len()
                        && other.iter().all(|&(v, b)| if b == from { v == x } else { self.is_pos_zero_f32_const(v) }))
                };
                let Some(&q) = self.blocks[j].phis.iter().find(|q| same(q)) else { continue };
                match of.iter_mut().find(|o| o.0 == q) {
                    Some(o) => o.1.push((i, product, k)),
                    None => of.push((q, vec![(i, product, k)])),
                }
            }
            for (q, mut joins) in of {
                let mut held: FxHashMap<usize, usize> = FxHashMap::default();
                joins.retain(|&(i, ..)| {
                    let crossed = p.crossed(self, i);
                    let blocks: Vec<usize> = p.readers[i as usize].iter().map(|&r| p.at(r)).collect();
                    let fits = !crossed.is_empty()
                        && !blocks.iter().any(|&b| {
                            b == j || p.enters_loop(j, b) || crossed.iter().any(|&h| dominates(&p.tree.idom, b, h))
                        });
                    if fits {
                        crossed.iter().for_each(|&h| *held.entry(h).or_default() += 1);
                    }
                    fits
                });
                let gains = held.iter().all(|(&h, &n)| n > usize::from(!p.lives(self, q, h, None)));
                if joins.is_empty() || !gains {
                    continue;
                }
                for (i, product, k) in joins {
                    self.product_where_read(&mut p, i, q, product, k);
                    changed = true;
                }
            }
        }
        changed
    }

    /// The readers of the join `i` take `q * k`, made in the blocks that read it.
    fn product_where_read(&mut self, p: &mut Places, i: u32, q: u32, product: u32, k: V) {
        let readers = std::mem::take(&mut p.readers[i as usize]);
        let mut blocks: Vec<usize> = readers.iter().map(|&r| p.at(r)).collect();
        blocks.sort_unstable();
        blocks.dedup();
        let all = blocks.clone();
        // One a way: none where a block above has made it.
        blocks.retain(|&b| !all.iter().any(|&a| a != b && dominates(&p.tree.idom, a, b)));
        for b in blocks {
            let k = self.fixed_again(p, k, b);
            let mut op = self.insts[product as usize].op.clone();
            if let Op::Call(_, args) = &mut op {
                (args[1], args[2]) = (V::Inst(q), k);
            }
            let new = self.insts.len() as u32;
            self.insts.push(Inst { ty: self.insts[i as usize].ty, op });
            let at = self.first_reader(p, b, &readers).max(p.heads.get(&b).copied().unwrap_or(0));
            self.blocks[b].body.insert(at, new);
            self.placed(p, new, b, false);
            for &r in &readers {
                if !dominates(&p.tree.idom, b, p.at(r)) {
                    continue;
                }
                match r {
                    Reader::Inst(u) => map_operands(&mut self.insts[u as usize].op, |v| if v == V::Inst(i) { V::Inst(new) } else { v }),
                    Reader::End(e) => {
                        for s in successors(self.blocks[e].term).iter().copied().collect::<Vec<_>>() {
                            for &phi in &self.blocks[s].phis {
                                if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                                    incoming.iter_mut().filter(|a| a.1 == e && a.0 == V::Inst(i)).for_each(|a| a.0 = V::Inst(new));
                                }
                            }
                        }
                    }
                }
                p.readers[new as usize].push(r);
            }
        }
    }

    /// Notes the new instruction `n` of block `b`.
    fn placed(&self, p: &mut Places, n: u32, b: usize, fixed: bool) {
        p.home.push(b);
        p.readers.push(Vec::new());
        p.fixed.push(fixed);
        for_each_operand(&self.insts[n as usize].op, |v| {
            if let V::Inst(x) = v {
                p.readers[x as usize].push(Reader::Inst(n));
            }
        });
    }

    /// The fixed value `v` in block `b`: as it is where its block is above, or made again at
    /// the start of `b`.
    fn fixed_again(&mut self, p: &mut Places, v: V, b: usize) -> V {
        let V::Inst(i) = v else { return v };
        let home = p.home[i as usize];
        if home != b && dominates(&p.tree.idom, home, b) {
            return v;
        }
        if let Some(&v) = p.again.get(&(b, i)) {
            return v;
        }
        let mut inst = self.insts[i as usize].clone();
        let mut parts = Vec::new();
        for_each_operand(&inst.op, |x| parts.push(x));
        let parts: Vec<(V, V)> = parts.into_iter().map(|x| (x, self.fixed_again(p, x, b))).collect();
        map_operands(&mut inst.op, |x| parts.iter().find(|part| part.0 == x).map_or(x, |part| part.1));
        let new = self.insts.len() as u32;
        self.insts.push(inst);
        let at = p.heads.entry(b).or_default();
        self.blocks[b].body.insert(*at, new);
        *at += 1;
        self.placed(p, new, b, true);
        p.again.insert((b, i), V::Inst(new));
        V::Inst(new)
    }
}
