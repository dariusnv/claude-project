//! Work only a select needs, where a branch stands in the middle of it.
//!
//! `x = 1; if (any weight) x = a texture's; r = c ? f(x) : y`: the weights, the texture and the
//! branch between them are for `c` alone, but [`Module::guard_select_work`] sees one block, and
//! stops at the join. Here the branch is found from its join: where every value it joins is read
//! (through arithmetic) by selects on one condition alone, all on one side, that condition is
//! worked out before the branch, and the branch with the work for it goes behind it.
//!
//! Every lane gets the bits it had: what is skipped has no effect, no derivative and no exchange
//! with another lane, and no lane that skips it reads it. Compute programs only, as there.

use super::guarded::TEXTURE_COST;
use super::*;

const MAX_BRANCHES: usize = 8;
/// How far above the branch the work for it is looked for, in instructions.
const REACH: usize = 192;
/// The most instructions a join's values are followed through, and the most a condition is
/// made of below the branch.
const FOLLOWED: usize = 64;
const CONDITION: usize = 16;

/// Who reads each instruction: instructions (once per operand), and branches (counted).
struct Readers {
    insts: Vec<Vec<u32>>,
    terms: Vec<usize>,
}

/// `at` goes to `join`, round an arm or through it; what only that needs goes behind
/// `condition` (being `when`), whose parts below the branch are `parts`.
struct Skipped {
    at: usize,
    join: usize,
    condition: V,
    when: bool,
    parts: Vec<u32>,
    work: Vec<u32>,
}

impl Module {
    /// Puts branches only selects need, and the work for them, behind the selects' condition;
    /// how many.
    pub(crate) fn guard_joined_work(&mut self) -> usize {
        // (an edge into a join has an empty block of its own until here)
        self.skip_empty_edges();
        let effects = self.effects();
        let mut made = 0;
        while made < MAX_BRANCHES
            && let Some(s) = self.find_skipped(&effects)
        {
            self.skip_branch(s);
            made += 1;
        }
        made
    }

    fn find_skipped(&self, effects: &[Effect]) -> Option<Skipped> {
        if self.blocks.is_empty() {
            return None;
        }
        let tree = self.dominator_tree();
        let mut home = vec![usize::MAX; self.insts.len()];
        let mut readers = Readers { insts: vec![Vec::new(); self.insts.len()], terms: vec![0; self.insts.len()] };
        for &b in &tree.order {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                home[i as usize] = b;
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        readers.insts[x as usize].push(i);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = self.blocks[b].term {
                readers.terms[x as usize] += 1;
            }
        }
        tree.order.iter().find_map(|&b| self.skipped_at(b, &tree, &home, &readers, effects))
    }

    fn skipped_at(&self, at: usize, tree: &Tree, home: &[usize], readers: &Readers, effects: &[Effect]) -> Option<Skipped> {
        let Some(Term::CondBr(test, x, y)) = self.blocks[at].term else { return None };
        let goes_to = |a: usize, j: usize| matches!(self.blocks[a].term, Some(Term::Br(t)) if t == j);
        let (arm, join) = if goes_to(x, y) { (x, y) } else if goes_to(y, x) { (y, x) } else { return None };
        if tree.preds[arm] != [at] || tree.preds[join].len() != 2 || !self.blocks[arm].phis.is_empty() {
            return None;
        }
        let mut cost = 0;
        let mut reads = 0;
        let mut count = |c: u32, i: u32| {
            cost += c;
            reads += u32::from(c == TEXTURE_COST) * 3 + u32::from(self.class(effects, i) == Effect::Reads);
        };
        for &i in &self.blocks[arm].body {
            count(self.cost_if_movable(i, effects)?, i);
        }
        let (condition, when) = self.wanted_when(&self.blocks[join].phis, readers)?;
        let parts = self.parts_below(condition, at, tree, home, effects)?;

        // What only the arm, the values the join takes and the branch's own test read.
        let mut needed: FxHashMap<u32, usize> = FxHashMap::default();
        let mut need = |v: V| {
            if let V::Inst(x) = v {
                *needed.entry(x).or_default() += 1;
            }
        };
        need(test);
        for &i in &self.blocks[arm].body {
            for_each_operand(&self.insts[i as usize].op, &mut need);
        }
        for &p in &self.blocks[join].phis {
            for_each_operand(&self.insts[p as usize].op, &mut need);
        }
        let mut work = Vec::new();
        for &i in self.blocks[at].body.iter().rev().take(REACH) {
            let Some(c) = self.cost_if_movable(i, effects) else { break };
            let all = readers.insts[i as usize].len() + readers.terms[i as usize];
            // (a part of the condition is read by it, so never all its readers are here)
            if V::Inst(i) == condition || needed.get(&i) != Some(&all) {
                continue;
            }
            work.push(i);
            count(c, i);
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(x) = v {
                    *needed.entry(x).or_default() += 1;
                }
            });
        }
        work.reverse();
        // (the arm alone is behind a branch already)
        (!work.is_empty() && cost >= 24 && reads >= 3)
            .then_some(Skipped { at, join, condition, when, parts, work })
    }

    /// The condition, and its side, of the selects that alone read `values`, through arithmetic.
    fn wanted_when(&self, values: &[u32], readers: &Readers) -> Option<(V, bool)> {
        let mut found: Option<(V, bool)> = None;
        let mut seen = values.to_vec();
        let mut k = 0;
        while k < seen.len() {
            let i = seen[k];
            k += 1;
            if readers.terms[i as usize] != 0 || seen.len() > FOLLOWED {
                return None;
            }
            for &r in &readers.insts[i as usize] {
                let v = V::Inst(i);
                match self.insts[r as usize].op {
                    Op::Select(c, t, f) if c != v && (t == v) != (f == v) && matches!(c, V::Inst(_)) => {
                        if found.is_some_and(|x| x != (c, t == v)) {
                            return None;
                        }
                        found = Some((c, t == v));
                    }
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) => {
                        if !seen.contains(&r) {
                            seen.push(r);
                        }
                    }
                    Op::Call(f, _)
                        if matches!(self.funcs[f as usize].name.as_str(), "dx.op.unary.f32" | "dx.op.binary.f32" | "dx.op.tertiary.f32") =>
                    {
                        if !seen.contains(&r) {
                            seen.push(r);
                        }
                    }
                    _ => return None,
                }
            }
        }
        found
    }

    /// The instructions `condition` is made of that do not stand at or above the end of block
    /// `at`, in order: arithmetic and constant buffer reads, which may be made there instead.
    fn parts_below(&self, condition: V, at: usize, tree: &Tree, home: &[usize], effects: &[Effect]) -> Option<Vec<u32>> {
        let mut parts: Vec<u32> = Vec::new();
        let mut stack = vec![(condition, false)];
        while let Some((v, made)) = stack.pop() {
            let V::Inst(i) = v else { continue };
            if made {
                if !parts.contains(&i) {
                    parts.push(i);
                }
                continue;
            }
            let b = home[i as usize];
            if parts.contains(&i) || dominates(&tree.idom, b, at) {
                continue;
            }
            let reads = self.class(effects, i) == Effect::Reads && !self.is_cbuffer_read(i);
            if stack.len() + parts.len() > CONDITION || !dominates(&tree.idom, at, b) || reads {
                return None;
            }
            self.cost_if_movable(i, effects)?;
            stack.push((v, true));
            for_each_operand(&self.insts[i as usize].op, |v| stack.push((v, false)));
        }
        Some(parts)
    }

    fn skip_branch(&mut self, s: Skipped) {
        for b in &mut self.blocks {
            b.body.retain(|i| !s.parts.contains(i));
        }
        let mut moving = s.work.iter().copied().peekable();
        self.blocks[s.at].body.retain(|i| moving.next_if_eq(i).is_none());
        self.blocks[s.at].body.extend(&s.parts);
        let work = self.new_block();
        self.blocks[work].body = s.work;
        let (yes, no) = if s.when { (work, s.join) } else { (s.join, work) };
        self.blocks[work].term = self.blocks[s.at].term.replace(Term::CondBr(s.condition, yes, no));
        for p in self.blocks[s.join].phis.clone() {
            let ty = self.insts[p as usize].ty;
            let skipped = match self.types[ty.0 as usize] {
                TypeDef::Float => self.f32(0),
                TypeDef::Int(bits) => self.k(ty, bits, 0),
                _ => self.undef(ty),
            };
            if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                incoming.iter_mut().filter(|x| x.1 == s.at).for_each(|x| x.1 = work);
                incoming.push((skipped, s.at));
            }
        }
    }
}
