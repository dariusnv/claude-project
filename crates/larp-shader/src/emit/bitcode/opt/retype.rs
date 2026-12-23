//! Joins, selects and constant-buffer reads in the type their readers want, and joins of joins.
//!
//! A console register has no type, so the lowering keeps one as an integer and casts it wherever
//! a float reads it. Here each join, select and constant-buffer read is a float or an integer,
//! whichever leaves fewer casts, and every value has at most one cast, beside it.

use super::super::Block;
use super::*;

/// A join, a select, or a constant-buffer read with its fields: what changes type as one.
struct Group {
    /// The read; for the others the value itself.
    head: u32,
    values: Vec<u32>,
    inputs: Vec<V>,
}

struct Casts {
    float: Vec<bool>,
    /// How many readers take each value as an integer and as a float.
    read: Vec<[u32; 2]>,
}

impl Casts {
    fn cost(&self, i: u32) -> i32 {
        i32::from(self.read[i as usize][usize::from(!self.float[i as usize])] > 0)
    }

    fn turn(&mut self, g: &Group) {
        let was = usize::from(self.float[g.values[0] as usize]);
        for &v in &g.values {
            self.float[v as usize] = was == 0;
        }
        for v in &g.inputs {
            if let V::Inst(i) = v {
                self.read[*i as usize][was] -= 1;
                self.read[*i as usize][1 - was] += 1;
            }
        }
    }

    /// Turns `groups` over if that leaves fewer casts.
    fn try_turn(&mut self, groups: &[&Group]) -> bool {
        let mut touched: Vec<u32> = groups
            .iter()
            .flat_map(|g| {
                g.values.iter().copied().chain(g.inputs.iter().filter_map(|v| match v {
                    V::Inst(i) => Some(*i),
                    _ => None,
                }))
            })
            .collect();
        touched.sort_unstable();
        touched.dedup();
        let before: i32 = touched.iter().map(|&i| self.cost(i)).sum();
        groups.iter().for_each(|g| self.turn(g));
        if touched.iter().map(|&i| self.cost(i)).sum::<i32>() < before {
            return true;
        }
        groups.iter().for_each(|g| self.turn(g));
        false
    }
}

impl Module {
    /// `v` before any casts between `i32` and `f32`.
    fn uncast(&self, mut v: V, word: &dyn Fn(Ty) -> bool) -> V {
        while let V::Inst(i) = v
            && let Op::Cast(Cast::Bitcast, x) = self.insts[i as usize].op
            && word(self.insts[i as usize].ty)
            && word(self.type_of(x))
        {
            v = x;
        }
        v
    }

    pub(super) fn retype_words(&mut self) {
        let (i32t, f32t) = (self.int(32), self.float());
        let word = move |t: Ty| t == i32t || t == f32t;
        let n = self.insts.len();
        let is_cast = |m: &Module, i: u32| {
            matches!(m.insts[i as usize].op, Op::Cast(Cast::Bitcast, x) if word(m.insts[i as usize].ty) && word(m.type_of(x)))
        };
        let read_name = "dx.op.cbufferLoadLegacy.i32";
        let mut groups: Vec<Group> = Vec::new();
        let mut of = vec![usize::MAX; n];
        let mut fields: FxHashMap<u32, usize> = FxHashMap::default();
        let reached = self.reached();
        let live: Vec<usize> = (0..self.blocks.len()).filter(|&b| reached[b]).collect();
        for &b in &live {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let inst = &self.insts[i as usize];
                let quiet = |v: &V| match *v {
                    V::Const(_) => {
                        let from = self.type_of(*v);
                        self.const_bitcasts(*v, from, if from == i32t { f32t } else { i32t })
                    }
                    _ => true,
                };
                let inputs: Vec<V> = match &inst.op {
                    Op::Phi(inc) if word(inst.ty) => inc.iter().map(|x| x.0).collect(),
                    Op::Select(_, a, b) if word(inst.ty) => vec![*a, *b],
                    Op::Call(f, _) if self.funcs[*f as usize].name == read_name => {
                        fields.insert(i, groups.len());
                        groups.push(Group { head: i, values: Vec::new(), inputs: Vec::new() });
                        continue;
                    }
                    _ => continue,
                };
                if inputs.iter().all(quiet) {
                    let inputs = inputs.into_iter().map(|v| self.uncast(v, &word)).collect();
                    of[i as usize] = groups.len();
                    groups.push(Group { head: i, values: vec![i], inputs });
                }
            }
        }
        for &b in &live {
            for &i in &self.blocks[b].body {
                if let Op::Extract(V::Inst(r), _) = self.insts[i as usize].op
                    && let Some(&g) = fields.get(&r)
                {
                    of[i as usize] = g;
                    groups[g].values.push(i);
                }
            }
        }
        groups.retain(|g| !g.values.is_empty());
        of.iter_mut().for_each(|g| *g = usize::MAX);
        for (g, group) in groups.iter().enumerate() {
            group.values.iter().for_each(|&v| of[v as usize] = g);
        }

        let mut casts = Casts { float: self.insts.iter().map(|i| i.ty == f32t).collect(), read: vec![[0; 2]; n] };
        for &b in &live {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                if is_cast(self, i) {
                    continue;
                }
                for_each_operand(&self.insts[i as usize].op, |v| {
                    let ty = self.type_of(v);
                    if word(ty)
                        && let V::Inst(r) = self.uncast(v, &word)
                    {
                        casts.read[r as usize][usize::from(ty == f32t)] += 1;
                    }
                });
            }
        }

        // What is joined with each other, all at once, then one by one.
        let mut seen = vec![false; groups.len()];
        let mut near: Vec<Vec<usize>> = vec![Vec::new(); groups.len()];
        for (g, group) in groups.iter().enumerate() {
            for v in &group.inputs {
                if let V::Inst(i) = v
                    && of[*i as usize] != usize::MAX
                {
                    near[g].push(of[*i as usize]);
                    near[of[*i as usize]].push(g);
                }
            }
        }
        for g in 0..groups.len() {
            if std::mem::replace(&mut seen[g], true) {
                continue;
            }
            let mut all = vec![g];
            let mut at = 0;
            while at < all.len() {
                for &m in &near[all[at]] {
                    if !std::mem::replace(&mut seen[m], true) {
                        all.push(m);
                    }
                }
                at += 1;
            }
            for float in [false, true] {
                let turned: Vec<&Group> = all
                    .iter()
                    .map(|&g| &groups[g])
                    .filter(|g| casts.float[g.values[0] as usize] != float)
                    .collect();
                if !turned.is_empty() {
                    casts.try_turn(&turned);
                }
            }
        }
        for _ in 0..8 {
            let mut changed = false;
            for g in 0..groups.len() {
                changed |= casts.try_turn(&[&groups[g]]);
                // With each of those beside it that has its type.
                for &m in &near[g] {
                    if m != g && casts.float[groups[m].values[0] as usize] == casts.float[groups[g].values[0] as usize] {
                        changed |= casts.try_turn(&[&groups[g], &groups[m]]);
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // The program with those types.
        let mut op_type = vec![None; n];
        for g in &groups {
            let ty = if casts.float[g.values[0] as usize] { f32t } else { i32t };
            if !matches!(self.insts[g.head as usize].op, Op::Call(..)) {
                op_type[g.head as usize] = Some(ty);
            }
        }
        let new_type = |m: &Module, i: u32| match of.get(i as usize) {
            Some(&g) if g != usize::MAX => if casts.float[i as usize] { f32t } else { i32t },
            _ => m.insts[i as usize].ty,
        };
        let mut cast: FxHashMap<u32, V> = FxHashMap::default();
        for &b in &live {
            let ids: Vec<u32> = self.blocks[b].phis.iter().chain(&self.blocks[b].body).copied().collect();
            for i in ids {
                if is_cast(self, i) {
                    continue;
                }
                let mut op = self.insts[i as usize].op.clone();
                let whole = op_type[i as usize];
                map_operands(&mut op, |v| {
                    let ty = self.type_of(v);
                    if !word(ty) {
                        return v;
                    }
                    let to = whole.unwrap_or(ty);
                    match self.uncast(v, &word) {
                        V::Inst(r) if new_type(self, r) == to => V::Inst(r),
                        V::Inst(r) => *cast.entry(r).or_insert_with(|| {
                            let id = self.insts.len() as u32;
                            self.insts.push(Inst { ty: to, op: Op::Cast(Cast::Bitcast, V::Inst(r)) });
                            V::Inst(id)
                        }),
                        k if self.type_of(k) == to => k,
                        k => {
                            let from = self.type_of(k);
                            self.const_bitcast(k, from, to).unwrap_or(v)
                        }
                    }
                });
                self.insts[i as usize].op = op;
            }
        }
        let mut float_read = None;
        for g in &groups {
            let float = casts.float[g.values[0] as usize];
            for &v in &g.values {
                self.insts[v as usize].ty = if float { f32t } else { i32t };
            }
            if !float || !matches!(self.insts[g.head as usize].op, Op::Call(..)) {
                continue;
            }
            let V::Func(f) = *float_read.get_or_insert_with(|| {
                let row = self.named_struct("dx.types.CBufRet.f32", vec![f32t; 4]);
                let Op::Call(old, _) = self.insts[g.head as usize].op else { unreachable!() };
                let TypeDef::Func(_, params) = self.types[self.funcs[old as usize].ty.0 as usize].clone() else {
                    unreachable!()
                };
                let ty = self.func_ty(row, params);
                self.ptr(ty);
                self.function("dx.op.cbufferLoadLegacy.f32", ty, Some(Attr::ReadOnly), false)
            }) else {
                unreachable!()
            };
            let TypeDef::Func(row, _) = self.types[self.funcs[f as usize].ty.0 as usize] else { unreachable!() };
            let inst = &mut self.insts[g.head as usize];
            inst.ty = row;
            if let Op::Call(old, _) = &mut inst.op {
                *old = f;
            }
        }
        for &b in &live {
            let Block { phis, body, term } = std::mem::take(&mut self.blocks[b]);
            let mut new: Vec<u32> = Vec::with_capacity(body.len());
            let beside = |i: u32, new: &mut Vec<u32>| {
                if let Some(&V::Inst(c)) = cast.get(&i) {
                    new.push(c);
                }
            };
            phis.iter().for_each(|&p| beside(p, &mut new));
            for i in body {
                if !is_cast(self, i) {
                    new.push(i);
                    beside(i, &mut new);
                }
            }
            self.blocks[b] = Block { phis, body: new, term };
        }
        self.drop_dead_insts();
    }

    /// A block of joins only, which only the joins of the block behind it read, goes: its ways in
    /// lead on, and those joins take its values themselves.
    pub(super) fn merge_joins(&mut self) -> bool {
        let mut changed = false;
        let mut uses = vec![0u32; self.insts.len()];
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = b.term {
                uses[u as usize] += 1;
            }
        }
        let tree = self.dominator_tree();
        let mut preds = tree.preds.clone();
        let under = |mut b: usize, top: usize| loop {
            if b == top {
                return true;
            }
            if b == 0 || tree.idom[b] == usize::MAX {
                return false;
            }
            b = tree.idom[b];
        };
        for &j in &tree.order {
            let Some(Term::Br(to)) = self.blocks[j].term else { continue };
            if j == 0 || to == j || !self.blocks[j].body.is_empty() || preds[j].is_empty() {
                continue;
            }
            // Not a loop's first block, nor the way back to one.
            if tree.preds[to].iter().chain(&tree.preds[j]).any(|&p| under(p, to) || under(p, j)) {
                continue;
            }
            if preds[j].iter().any(|p| preds[to].contains(p)) || self.whole_quad.contains(&j) != self.whole_quad.contains(&to) {
                continue;
            }
            let mut inside = 0;
            for &p in &self.blocks[to].phis {
                let Op::Phi(inc) = &self.insts[p as usize].op else { unreachable!() };
                inside += inc
                    .iter()
                    .filter(|x| x.1 == j && matches!(x.0, V::Inst(i) if self.blocks[j].phis.contains(&i)))
                    .count();
            }
            let read: usize = self.blocks[j].phis.iter().map(|&p| uses[p as usize] as usize).sum();
            if read != inside {
                continue;
            }
            let ways: Vec<usize> = preds[j].clone();
            let phis = std::mem::take(&mut self.blocks[j].phis);
            for p in self.blocks[to].phis.clone() {
                let Op::Phi(inc) = self.insts[p as usize].op.clone() else { unreachable!() };
                let mut new = Vec::with_capacity(inc.len() + ways.len());
                for (v, from) in inc {
                    match v {
                        _ if from != j => new.push((v, from)),
                        V::Inst(i) if phis.contains(&i) => {
                            let Op::Phi(theirs) = &self.insts[i as usize].op else { unreachable!() };
                            new.extend(theirs.iter().copied());
                        }
                        _ => new.extend(ways.iter().map(|&w| (v, w))),
                    }
                }
                self.insts[p as usize].op = Op::Phi(new);
            }
            for &w in &ways {
                self.blocks[w].term = self.blocks[w].term.map(|t| match t {
                    Term::Br(_) => Term::Br(to),
                    Term::CondBr(c, a, b) => {
                        Term::CondBr(c, if a == j { to } else { a }, if b == j { to } else { b })
                    }
                    Term::Ret => Term::Ret,
                });
            }
            preds[to].retain(|&p| p != j);
            preds[to].extend(ways);
            preds[j].clear();
            changed = true;
        }
        changed
    }
}
