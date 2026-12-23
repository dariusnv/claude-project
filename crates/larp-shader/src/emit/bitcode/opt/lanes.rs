// Copyright (C) 2026 the Tequila contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! [`super::REUSE`] across blocks for reads of a fixed lane: one read of another lane's value
//! for one value and lane (`Module::dedup_lane_reads`). From Tequila (`opt/lanes.rs`,
//! `LARP_DEDUP_QUAD_LANES`, on by default there).
//!
//! The lowering of a compute program's sample with derivatives reads each coordinate from
//! lanes 0, 1 and 2 of its quad (`lower.rs`, `Lower::quad_lanes`), once per sample, in the
//! sample's block. Samples of the same coordinates in several blocks read them again in each,
//! and the value reuse ([`Module::merge`]) keeps operations that depend on the running lanes
//! to their block. A read of a fixed lane (`quadReadLaneAt`, `quadOp`, `waveReadLaneAt`) of one
//! value is the same read wherever the lanes that run it ran the dominating one with it:
//!
//! - The later read `U` is dominated by the earlier `D` with the same function and operands:
//!   the value read, and the lane, where a lane computed from `waveGetLaneIndex` alone (the
//!   quad's first lane and its neighbours, `quad_lanes` asks for the index in each block) is
//!   the same lane in every block.
//! - Every natural loop that holds `D` holds `U`: in one pass of the loops, each lane at `U`
//!   came through `D` in the same pass with every other lane at `U`, so the lanes running `U`
//!   are among those that ran `D` and the value read is the one `D` read. (`U` after a loop
//!   that holds `D` would take, in each lane, `D` of the pass the lane left in, while the
//!   source lane may have left in another: kept.)
//!
//! A source lane that runs `U` then ran `D`, and `D` gave its value; one that does not run `U`
//! gives no defined value to `U` (D3D: undefined), and `D`'s is one value it may give.
//! Operations whose result depends on which lanes run (`waveReadLaneFirst`, the wave sums,
//! votes and ballots) are not reads of a fixed lane and are left alone.

use super::{FxHashMap, Module, Op, Tree, V, dominates, resolve};

/// Whether a function reads a fixed lane of its value operand: the lane is an operand (a
/// constant quad lane, a quad exchange, or a wave lane index).
pub(super) fn fixed_lane_read(name: &str) -> bool {
    let Some(short) = name.strip_prefix("dx.op.") else { return false };
    matches!(short.split('.').next(), Some("quadReadLaneAt" | "quadOp" | "waveReadLaneAt"))
}

/// An operand of a read, as the key compares it: a value, or a lane computed from the
/// lane's index alone (with constants or values the key names), the same in every block.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Arg {
    Val(V),
    Lane,
    Bin(u8, Box<Arg>, Box<Arg>),
}

impl Module {
    /// Each natural loop's header, for each block it holds.
    fn loops_of(&self, tree: &Tree) -> Vec<Vec<usize>> {
        let n = self.blocks.len();
        let mut loops = vec![Vec::new(); n];
        let mut seen = vec![usize::MAX; n];
        for &header in &tree.order {
            let tails: Vec<usize> = tree.preds[header].iter().copied().filter(|&p| dominates(&tree.idom, header, p)).collect();
            if tails.is_empty() {
                continue;
            }
            let mut work = vec![header];
            seen[header] = header;
            for t in tails {
                if seen[t] != header {
                    seen[t] = header;
                    work.push(t);
                }
            }
            while let Some(b) = work.pop() {
                loops[b].push(header);
                if b == header {
                    continue;
                }
                for &p in &tree.preds[b] {
                    if seen[p] != header {
                        seen[p] = header;
                        work.push(p);
                    }
                }
            }
        }
        loops
    }

    /// `v` as a read's key takes it ([`Arg`]).
    fn lane_arg(&self, lane_index: &[bool], v: V, depth: u32) -> Arg {
        let V::Inst(i) = v else { return Arg::Val(v) };
        match &self.insts[i as usize].op {
            Op::Call(f, _) if lane_index[*f as usize] => Arg::Lane,
            &Op::Bin(b, x, y) if depth < 4 => {
                let (x, y) = (self.lane_arg(lane_index, x, depth + 1), self.lane_arg(lane_index, y, depth + 1));
                if matches!((&x, &y), (Arg::Val(_), Arg::Val(_))) {
                    Arg::Val(v)
                } else {
                    Arg::Bin(b as u8, Box::new(x), Box::new(y))
                }
            }
            _ => Arg::Val(v),
        }
    }

    /// See the module documentation. Returns whether a read was replaced.
    pub(super) fn dedup_lane_reads(&mut self) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let reads: Vec<bool> = self.funcs.iter().map(|f| fixed_lane_read(&f.name)).collect();
        if !reads.iter().any(|&r| r) {
            return false;
        }
        let lane_index: Vec<bool> = self.funcs.iter().map(|f| f.name == "dx.op.waveGetLaneIndex").collect();
        let tree = self.dominator_tree();
        let loops = self.loops_of(&tree);
        // Every loop holding `d` holds `u`.
        let within = |d: usize, u: usize| loops[d].iter().all(|h| loops[u].contains(h));
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        // Scoped by the dominator tree: what each block's dominators read.
        let mut table: FxHashMap<(u32, Vec<Arg>), (u32, usize)> = FxHashMap::default();
        let mut undo: Vec<((u32, Vec<Arg>), Option<(u32, usize)>)> = Vec::new();
        // (block, undo mark, children walked)
        let mut stack: Vec<(usize, usize, bool)> = vec![(0, 0, false)];
        let mut removed = false;
        while let Some(top) = stack.last_mut() {
            let (b, _, walked) = *top;
            if walked {
                let (_, mark, _) = stack.pop().expect("top");
                while undo.len() > mark {
                    let (key, old) = undo.pop().expect("above the mark");
                    match old {
                        Some(o) => table.insert(key, o),
                        None => table.remove(&key),
                    };
                }
                continue;
            }
            top.2 = true;
            top.1 = undo.len();
            for &i in &self.blocks[b].body {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if !reads[*f as usize] {
                    continue;
                }
                let key = (*f, args.iter().map(|&a| self.lane_arg(&lane_index, resolve(&repl, a), 0)).collect::<Vec<_>>());
                match table.get(&key) {
                    Some(&(d, db)) if within(db, b) => {
                        repl[i as usize] = Some(V::Inst(d));
                        removed = true;
                    }
                    old => {
                        let old = old.copied();
                        table.insert(key.clone(), (i, b));
                        undo.push((key, old));
                    }
                }
            }
            for &c in tree.children[b].iter().rev() {
                stack.push((c, 0, false));
            }
        }
        if removed {
            for inst in &mut self.insts {
                super::map_operands(&mut inst.op, |v| resolve(&repl, v));
            }
            for blk in &mut self.blocks {
                blk.body.retain(|&i| repl[i as usize].is_none());
                if let Some(super::Term::CondBr(c, t, f)) = blk.term {
                    blk.term = Some(super::Term::CondBr(resolve(&repl, c), t, f));
                }
            }
        }
        removed
    }
}
