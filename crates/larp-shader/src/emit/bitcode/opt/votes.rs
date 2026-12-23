//! One vote for a mask, not one each time the program asks.
//!
//! A console program tests EXEC before each stretch of work it can skip, often the same mask
//! again and again. Each test is a vote of the wave here (`waveAllTrue`, `waveAnyTrue`). The
//! later vote gives what the earlier one gave where the earlier one's block dominates its own
//! and the same lanes take part in both. That holds where neither block lies behind a branch at
//! which lanes may part, up to where they meet again: every lane of the wave then runs both, and
//! as often. A lane that ends the program behind such a branch never meets the others again, so
//! nothing after that branch counts.
//!
//! Not in pixel programs, whose lanes can be discarded between two votes.

use super::super::pairs::idoms;
use super::{FxHashMap, Module, Op, Term, V, dominates, resolve, successors};

impl Module {
    /// Per block, whether every lane of the wave runs it together.
    fn whole_wave_blocks(&self, order: &[usize]) -> Vec<bool> {
        let n = self.blocks.len();
        let uniformity = self.wave_uniformity();
        // The graph the other way round, from an exit behind every return.
        let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &b in order {
            let next = successors(self.blocks[b].term);
            if next.is_empty() {
                back[n].push(b);
            }
            for &s in next.iter() {
                back[s].push(b);
            }
        }
        let meet = idoms(&back, n);
        let mut whole = vec![true; n];
        for &h in order {
            let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else { continue };
            if t == f || uniformity.is_uniform_at(c, h) {
                continue;
            }
            let mut seen = vec![false; n];
            let mut work = vec![t, f];
            while let Some(b) = work.pop() {
                if b == meet[h] || std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                whole[b] = false;
                work.extend(successors(self.blocks[b].term).iter());
            }
        }
        whole
    }

    /// See the module's notes. Returns whether a vote went.
    pub(super) fn dedup_votes(&mut self) -> bool {
        let votes: Vec<bool> =
            self.funcs.iter().map(|f| matches!(f.name.as_str(), "dx.op.waveAllTrue" | "dx.op.waveAnyTrue")).collect();
        let pixel = self.funcs.iter().any(|f| f.name.starts_with("dx.op.storeOutput") || f.name == "dx.op.discard");
        if self.blocks.is_empty() || pixel || !votes.contains(&true) {
            return false;
        }
        let tree = self.dominator_tree();
        let whole = self.whole_wave_blocks(&tree.order);
        let mut asked: FxHashMap<(u32, Vec<V>), Vec<(u32, usize)>> = FxHashMap::default();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        for &b in tree.order.iter().filter(|&&b| whole[b]) {
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if !votes[*f as usize] {
                    continue;
                }
                let args = args.iter().map(|&v| resolve(&repl, v)).collect();
                let earlier = asked.entry((*f, args)).or_default();
                match earlier.iter().find(|e| dominates(&tree.idom, e.1, b)) {
                    Some(&(first, _)) => repl[i as usize] = Some(V::Inst(first)),
                    None => earlier.push((i, b)),
                }
            }
        }
        if repl.iter().all(Option::is_none) {
            return false;
        }
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        true
    }
}
