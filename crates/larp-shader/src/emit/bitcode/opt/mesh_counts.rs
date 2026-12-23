//! A mesh program's counts worked out by every thread instead of shared through group memory.
//!
//! DXIL wants the same counts from every thread of the group, and the console takes thread 0's.
//! Where the lowering cannot tell that all threads compute the same, thread 0 stores its counts
//! to group memory and the rest read them behind a barrier. But what thread 0 computes any
//! thread can: the same instructions with the thread's index 0, beside its own, as long as the
//! way to them does not depend on the thread. That is a few instructions and seldom more than
//! one read, for a barrier; and a group whose threads no longer meet can run as one wave
//! (`Shader::try_fold_mesh_wave32`).
//!
//! Exact: every branch on the ways to a value made again is on a value the whole group shares,
//! so each thread runs it where thread 0 did, and the program writes no memory, so a read gives
//! what it gave thread 0. `waveReadLaneFirst` gives thread 0 its own value: it is the first lane
//! of its wave, as on the console.

use std::collections::HashSet;

use super::{Effect, FxHashMap, Module, Op, Term, V, for_each_operand, map_operands, pred};

/// More than this many instructions made again are not worth the barrier.
const MOST: usize = 256;

impl Module {
    /// Drops the group memory that carries thread 0's counts to the rest of a mesh group;
    /// whether it did.
    pub(super) fn counts_in_every_thread(&mut self) -> bool {
        if self.blocks.is_empty() || !self.funcs.iter().any(|f| f.name == "dx.op.setMeshOutputCounts") {
            return false;
        }
        let Some(shared) = self.shared_from_thread_zero() else { return false };
        if self.stores_to_buffers() || self.stores_to_textures() {
            return false;
        }
        let Some(again) = self.made_for_thread_zero(shared.pairs.iter().map(|p| p.1)) else { return false };

        // What thread 0 has where this thread has `v`.
        let zero = self.i32(0);
        let mut at_zero: FxHashMap<u32, V> = FxHashMap::default();
        let mut follows: FxHashMap<u32, u32> = FxHashMap::default();
        let mut firsts = Vec::new();
        for &i in &again {
            match self.thread_zero_form(i) {
                Some(Form::Zero) => {
                    at_zero.insert(i, zero);
                }
                Some(Form::Operand(v)) => firsts.push((i, v)),
                _ => {
                    let new = self.insts.len() as u32;
                    self.insts.push(self.insts[i as usize].clone());
                    at_zero.insert(i, V::Inst(new));
                    follows.insert(i, new);
                }
            }
        }
        // A first lane's read of another first lane's read, and so on, ends at a value above.
        let operand: FxHashMap<u32, V> = firsts.iter().copied().collect();
        for &(i, mut v) in &firsts {
            while let V::Inst(x) = v
                && let Some(&next) = operand.get(&x)
            {
                v = next;
            }
            let v = if let V::Inst(x) = v { at_zero.get(&x).copied().unwrap_or(v) } else { v };
            at_zero.insert(i, v);
        }
        let zeroed = |v: V| if let V::Inst(x) = v { at_zero.get(&x).copied().unwrap_or(v) } else { v };
        for &new in follows.values() {
            map_operands(&mut self.insts[new as usize].op, zeroed);
        }
        for blk in &mut self.blocks {
            for list in [&mut blk.phis, &mut blk.body] {
                if list.iter().any(|i| follows.contains_key(i)) {
                    *list = list.iter().flat_map(|&i| [Some(i), follows.get(&i).copied()]).flatten().collect();
                }
            }
        }

        let loads: FxHashMap<u32, V> = shared.pairs.iter().map(|&(load, v)| (load, zeroed(v))).collect();
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| if let V::Inst(x) = v { loads.get(&x).copied().unwrap_or(v) } else { v });
        }
        for blk in &mut self.blocks {
            blk.body.retain(|i| !shared.gone.contains(i));
        }
        self.blocks[shared.from].term = Some(Term::Br(shared.to));
        true
    }

    /// The program's group memory, where all it does is carry values from thread 0 to the group.
    fn shared_from_thread_zero(&self) -> Option<Shared> {
        let mut globals = (0..self.globals.len()).filter(|&g| self.globals[g].space == 3 && self.globals[g].init.is_none());
        let (Some(g), None) = (globals.next(), globals.next()) else { return None };
        let lds = V::Global(g as u32);
        let mut place: FxHashMap<u32, u64> = FxHashMap::default();
        let reached = self.reached();
        let blocks = || (0..self.blocks.len()).filter(|&b| reached[b]);
        for b in blocks() {
            for &i in &self.blocks[b].body {
                if let Op::Gep(_, base, at) = &self.insts[i as usize].op
                    && *base == lds
                {
                    place.insert(i, self.int_k(*at.last()?)?.1);
                }
            }
        }
        let (mut stores, mut loads, mut barriers) = (Vec::new(), Vec::new(), Vec::new());
        for b in blocks() {
            for (n, &i) in self.blocks[b].phis.iter().chain(&self.blocks[b].body).enumerate() {
                let key = |v: &V| if let V::Inst(x) = v { place.get(x).copied() } else { None };
                match &self.insts[i as usize].op {
                    Op::Store(p, v) => stores.push((key(p)?, *v, b, i)),
                    Op::Load(p) if key(p).is_some() => loads.push((key(p)?, b, n, i)),
                    Op::AtomicRmw(..) | Op::CmpXchg(..) => return None,
                    Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.barrier" => barriers.push((b, n, i)),
                    Op::Gep(_, base, _) if *base == lds => {}
                    op => {
                        let mut other = false;
                        for_each_operand(op, |v| other |= v == lds || key(&v).is_some());
                        if other {
                            return None;
                        }
                    }
                }
            }
        }
        // Thread 0's block, the block after it, and the branch round it.
        let (&[(to, sync, barrier)], Some(&(_, _, only, _))) = (&barriers[..], stores.first()) else { return None };
        if self.blocks[only].term.is_none_or(|t| !matches!(t, Term::Br(x) if x == to)) || !self.blocks[to].phis.is_empty() {
            return None;
        }
        let into = |x: usize| blocks().filter(move |&b| super::successors(self.blocks[b].term).contains(&x));
        let mut before = into(only);
        let (Some(from), None) = (before.next(), before.next()) else { return None };
        let Some(Term::CondBr(V::Inst(c), yes, no)) = self.blocks[from].term else { return None };
        let Op::Cmp(pred::EQ, a, z) = self.insts[c as usize].op else { return None };
        let thread = |v: V| matches!(v, V::Inst(i) if self.call_name(i) == Some("dx.op.flattenedThreadIdInGroup.i32"));
        let zero = |v: V| self.int_k(v) == Some((32, 0));
        if (yes, no) != (only, to)
            || !(thread(a) && zero(z) || thread(z) && zero(a))
            || into(to).count() != 2
            || stores.iter().any(|s| s.2 != only)
            || loads.iter().any(|l| l.1 != to || l.2 < sync)
        {
            return None;
        }
        let mut pairs = Vec::new();
        for &(key, _, _, load) in &loads {
            let mut of_key = stores.iter().filter(|s| s.0 == key);
            let (Some(s), None) = (of_key.next(), of_key.next()) else { return None };
            if matches!(s.1, V::Inst(x) if self.blocks[only].body.contains(&x)) {
                return None;
            }
            pairs.push((load, s.1));
        }
        let gone = stores.iter().map(|s| s.3).chain(loads.iter().map(|l| l.3)).chain(place.into_keys()).chain([barrier]);
        Some(Shared { from, to, pairs, gone: gone.collect() })
    }

    /// The instructions to make again for thread 0's `values`; `None` where one of them cannot
    /// be, or its way there depends on the thread.
    fn made_for_thread_zero(&self, values: impl Iterator<Item = V>) -> Option<Vec<u32>> {
        let group = self.uniformity(true);
        let tree = self.dominator_tree();
        let effects = self.effects();
        let (mut again, mut seen) = (Vec::new(), HashSet::new());
        let mut work: Vec<V> = values.collect();
        while let Some(v) = work.pop() {
            let V::Inst(i) = v else { continue };
            if !seen.insert(i) {
                continue;
            }
            let b = group.def_block[i as usize];
            // A loop that threads leave in different turns.
            if b == usize::MAX || group.div_exit_loops.iter().any(|l| l[b]) {
                return None;
            }
            if group.uni[i as usize] {
                continue;
            }
            again.push(i);
            if again.len() > MOST {
                return None;
            }
            match (&self.insts[i as usize].op, self.thread_zero_form(i)?) {
                (_, Form::Zero) => {}
                (_, Form::Operand(v)) => work.push(v),
                (Op::Phi(incoming), _) => {
                    if !self.joined_alike(&tree, b, incoming, &|v, at| group.is_uniform_at(v, at)) {
                        return None;
                    }
                    work.extend(incoming.iter().map(|x| x.0));
                }
                (op, _) => {
                    if !matches!(self.class(&effects, i), Effect::Pure | Effect::Reads) {
                        return None;
                    }
                    for_each_operand(op, |v| work.push(v));
                }
            }
        }
        Some(again)
    }

    /// What instruction `i` is for thread 0; `None` where that is not known.
    fn thread_zero_form(&self, i: u32) -> Option<Form> {
        let Op::Call(_, args) = &self.insts[i as usize].op else {
            return (!matches!(self.insts[i as usize].op, Op::Load(_))).then_some(Form::Same);
        };
        let name = self.call_name(i)?.strip_prefix("dx.op.")?;
        match name.split('.').next()? {
            "flattenedThreadIdInGroup" | "threadIdInGroup" => Some(Form::Zero),
            "waveReadLaneFirst" => Some(Form::Operand(*args.get(1)?)),
            n if n.starts_with("wave") || n.starts_with("quad") || n == "threadId" => None,
            _ => Some(Form::Same),
        }
    }

    fn call_name(&self, i: u32) -> Option<&str> {
        let Op::Call(f, _) = &self.insts[i as usize].op else { return None };
        Some(&self.funcs[*f as usize].name)
    }
}

/// See [`Module::shared_from_thread_zero`].
struct Shared {
    /// The block that branches round thread 0's stores, and the one after them.
    from: usize,
    to: usize,
    /// Per load: the value thread 0 stored there.
    pairs: Vec<(u32, V)>,
    /// The memory's instructions and the barrier.
    gone: HashSet<u32>,
}

/// What an instruction is for thread 0.
enum Form {
    /// The same instruction of thread 0's operands.
    Same,
    Zero,
    /// Thread 0's value of an operand.
    Operand(V),
}
