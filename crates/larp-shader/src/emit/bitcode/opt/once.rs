//! Work several parts of a program do alike, done once before them.
//!
//! The merge ([`Module::merge`]) keeps one of two equal values only where the one's block
//! dominates the other's. A program that shades with one light after another works the same
//! surface out again in each light's branch: none dominates the next. Such a value moves up to
//! the end of the last block that dominates all of its copies, where its operands are there too.
//!
//! Only what a lane may then do once instead of several times moves: one of the copies can run
//! after another, or every way on from that block comes to one. Sides of a branch that exclude
//! each other keep their own, or a lane would do the work of a side it does not take. Nothing
//! moves into a loop its copies are not in, and only what has no effect and reads no memory.
//!
//! And only what saves enough: a value that moves holds a register for longer.

use super::*;

/// The fewest operations a value that moves spares, over all its copies but one. Sharing
/// everything took 8,000 instructions off the 14 heaviest programs and cost 0.55 ms a frame over
/// sharing nothing.
const WORTH: u32 = 9;

impl Module {
    pub(super) fn share_work(&mut self) -> bool {
        let tree = self.dominator_tree();
        let order = tree.order.clone();
        let n = self.blocks.len();
        if order.len() < 4 {
            return false;
        }
        let effects = self.effects();
        let mut at = vec![usize::MAX; n];
        order.iter().enumerate().for_each(|(k, &b)| at[b] = k);
        let mut level = vec![0u32; n];
        for &b in order.iter().skip(1) {
            level[b] = level[tree.idom[b]] + 1;
        }
        let meet = |mut a: usize, mut b: usize| {
            while a != b {
                if level[a] >= level[b] {
                    a = tree.idom[a];
                } else {
                    b = tree.idom[b];
                }
            }
            a
        };
        let dominates = |a: usize, b: usize| level[a] <= level[b] && meet(a, b) == a;
        // The loops each block is in, by how many.
        let mut depth = vec![0u32; n];
        for &h in &order {
            let mut inside = vec![false; n];
            let mut stack: Vec<usize> = tree.preds[h].iter().copied().filter(|&p| dominates(h, p)).collect();
            if stack.is_empty() {
                continue;
            }
            inside[h] = true;
            depth[h] += 1;
            while let Some(b) = stack.pop() {
                if !std::mem::replace(&mut inside[b], true) {
                    depth[b] += 1;
                    stack.extend(&tree.preds[b]);
                }
            }
        }

        // Equal values: the class of each is its first copy.
        let mut class: Vec<u32> = (0..self.insts.len() as u32).collect();
        let mut home = vec![0usize; self.insts.len()];
        let mut keys: FxHashMap<(Ty, Op), u32> = FxHashMap::default();
        let mut copies: FxHashMap<u32, Vec<u32>> = FxHashMap::default();
        let mut classes = Vec::new();
        for &b in &order {
            for &i in &self.blocks[b].phis {
                home[i as usize] = b;
            }
            for &i in &self.blocks[b].body {
                home[i as usize] = b;
                let inst = &self.insts[i as usize];
                // (a whole number's division by zero is no value to make ahead of its test)
                let divides = matches!(inst.op, Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, ..))
                    && self.int_bits(inst.ty).is_some();
                if divides || self.class(&effects, i) != Effect::Pure || matches!(inst.op, Op::Load(_)) {
                    continue;
                }
                let mut op = inst.op.clone();
                map_operands(&mut op, |v| match v {
                    V::Inst(j) => V::Inst(class[j as usize]),
                    _ => v,
                });
                let first = *keys.entry((inst.ty, op)).or_insert(i);
                class[i as usize] = first;
                let all = copies.entry(first).or_default();
                if all.is_empty() {
                    classes.push(first);
                }
                all.push(i);
            }
        }

        let mut worth: FxHashMap<(usize, Vec<usize>), bool> = FxHashMap::default();
        // The values that can move: the first copy, where to, and what it is made of there.
        let mut found: Vec<(u32, usize, Op)> = Vec::new();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for first in classes {
            let all = &copies[&first];
            if all.len() < 2 {
                continue;
            }
            let mut blocks: Vec<usize> = all.iter().map(|&i| home[i as usize]).collect();
            blocks.sort_unstable();
            blocks.dedup();
            let mut to = blocks.iter().copied().reduce(meet).unwrap();
            let shallow = blocks.iter().map(|&b| depth[b]).min().unwrap();
            while depth[to] > shallow {
                to = tree.idom[to];
            }
            if blocks.contains(&to) {
                continue;
            }
            // The operands as they are now: those that moved already are in their new place.
            let mut op = self.insts[first as usize].op.clone();
            let mut there = true;
            map_operands(&mut op, |v| match resolve(&repl, v) {
                V::Inst(j) => {
                    there &= dominates(home[j as usize], to);
                    V::Inst(j)
                }
                v => v,
            });
            if !there {
                continue;
            }
            let fits = *worth.entry((to, blocks)).or_insert_with_key(|(to, blocks)| {
                // Forward from each copy: whether another comes behind it.
                let mut last = blocks.clone();
                last.sort_unstable_by_key(|&b| at[b]);
                let far = at[*last.last().unwrap()];
                let ahead = |b: usize, f: &mut dyn FnMut(usize)| {
                    for &s in successors(self.blocks[b].term).iter() {
                        if at[s] > at[b] && at[s] <= far {
                            f(s);
                        }
                    }
                };
                let follows = last.iter().any(|&b| {
                    let mut seen = std::collections::HashSet::new();
                    let mut stack = vec![b];
                    while let Some(x) = stack.pop() {
                        let mut found = false;
                        ahead(x, &mut |s| {
                            found |= last.contains(&s);
                            if seen.insert(s) {
                                stack.push(s);
                            }
                        });
                        if found {
                            return true;
                        }
                    }
                    false
                });
                follows || {
                    // Every way on from `to` comes to a copy.
                    let mut seen = std::collections::HashSet::new();
                    let mut stack = vec![*to];
                    let mut every = true;
                    while let Some(x) = stack.pop() {
                        let next = successors(self.blocks[x].term);
                        every &= !next.is_empty();
                        for &s in next.iter() {
                            every &= at[s] > at[x];
                            if !last.contains(&s) && seen.insert(s) {
                                stack.push(s);
                            }
                        }
                        if !every {
                            break;
                        }
                    }
                    every
                }
            });
            if !fits {
                continue;
            }
            for &i in all.iter().filter(|&&i| i != first) {
                repl[i as usize] = Some(V::Inst(first));
            }
            home[first as usize] = to;
            found.push((first, to, op));
        }
        self.worth_holding(&mut found, &copies);
        if found.is_empty() {
            return false;
        }
        let mut moved: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut gone = vec![false; self.insts.len()];
        repl.fill(None);
        for (first, to, op) in found {
            for &i in &copies[&first] {
                gone[i as usize] = true;
                if i != first {
                    repl[i as usize] = Some(V::Inst(first));
                }
            }
            self.insts[first as usize].op = op;
            moved[to].push(first);
        }
        for b in 0..n {
            self.blocks[b].body.retain(|&i| !gone[i as usize]);
            self.blocks[b].body.append(&mut moved[b]);
        }
        self.substitute(&repl);
        true
    }

    /// Leaves in `found` the values that save enough. One that moves is held in a register from
    /// there to its last reader, which costs the card more than a sum or two worked out again: a
    /// value no other of `found` is made of stays with its copies unless it, with what is only
    /// there for it, spares [`WORTH`] operations.
    fn worth_holding(&self, found: &mut Vec<(u32, usize, Op)>, copies: &FxHashMap<u32, Vec<u32>>) {
        let mut place: FxHashMap<u32, usize> = FxHashMap::default();
        for (k, (first, ..)) in found.iter().enumerate() {
            place.extend(copies[first].iter().map(|&i| (i, k)));
        }
        let parts = |op: &Op| {
            let mut parts = Vec::new();
            for_each_operand(op, |v| {
                if let V::Inst(i) = v
                    && let Some(&k) = place.get(&i)
                {
                    parts.push(k);
                }
            });
            parts.sort_unstable();
            parts.dedup();
            parts
        };
        // Whether something that stays reads the value, and how many that move do.
        let mut read = vec![false; found.len()];
        let mut readers = vec![0u32; found.len()];
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body).filter(|&i| !place.contains_key(i)) {
                parts(&self.insts[i as usize].op).into_iter().for_each(|k| read[k] = true);
            }
            if let Some(Term::CondBr(V::Inst(i), ..)) = &blk.term
                && let Some(&k) = place.get(i)
            {
                read[k] = true;
            }
        }
        let made: Vec<Vec<usize>> = found.iter().map(|f| parts(&f.2)).collect();
        made.iter().flatten().for_each(|&k| readers[k] += 1);
        let mut kept = vec![true; found.len()];
        for k in (0..found.len()).rev() {
            if readers[k] != 0 {
                continue;
            }
            let (mut saved, mut stack) = (0, vec![k]);
            while let Some(k) = stack.pop() {
                let spared = copies[&found[k].0].len() as u32 - 1;
                saved += spared * u32::from(!matches!(found[k].2, Op::Cast(Cast::Bitcast, _)));
                stack.extend(made[k].iter().copied().filter(|&p| !read[p] && readers[p] == 1));
            }
            if saved < WORTH {
                kept[k] = false;
                for &p in &made[k] {
                    readers[p] -= 1;
                    read[p] = true;
                }
            }
        }
        let mut kept = kept.into_iter();
        found.retain(|_| kept.next().unwrap());
    }
}
