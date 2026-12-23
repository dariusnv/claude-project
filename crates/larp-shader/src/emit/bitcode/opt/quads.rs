//! Reads of one quad lane, made after the arithmetic on them instead of before.
//!
//! `read(a, k) + read(b, k)` is `read(a + b, k)`: lane `k` makes the same sum of the same values.
//! The coarse derivatives of a vector, squared and summed, so take one read for all of them.

use super::*;

impl Module {
    /// The value and the lane where `v` is `quadReadLaneAt.f32` of a constant lane.
    fn lane_read(&self, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let read = self.funcs[*f as usize].name == "dx.op.quadReadLaneAt.f32" && self.int_k(args[2]).is_some();
        read.then(|| (args[1], args[2]))
    }

    /// In blocks the whole quad runs ([`Module::mark_whole_quad`]): an operation whose operands
    /// are constants and reads of one lane that nothing else reads.
    pub(super) fn read_lanes_late(&mut self) {
        let Some(read) = self.funcs.iter().position(|f| f.name == "dx.op.quadReadLaneAt.f32") else { return };
        let float = self.float();
        let mut uses = vec![0u32; self.insts.len()];
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(j) = v {
                        uses[j as usize] += 1;
                    }
                });
            }
        }
        for block in (0..self.blocks.len()).filter(|b| self.whole_quad.contains(b)).collect::<Vec<_>>() {
            let mut here = std::collections::HashSet::new();
            for i in std::mem::take(&mut self.blocks[block].body) {
                let op = self.insts[i as usize].op.clone();
                let works = self.insts[i as usize].ty == float
                    && match &op {
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, ..) => true,
                        Op::Call(f, _) => self.funcs[*f as usize].name == "dx.op.tertiary.f32",
                        _ => false,
                    };
                let mut lanes = Vec::new();
                let mut fits = works;
                for_each_operand(&op, |v| match v {
                    V::Inst(j) => match self.lane_read(v) {
                        Some((_, lane)) if here.contains(&j) => lanes.push((j, lane)),
                        _ => fits = false,
                    },
                    V::Const(_) | V::Func(_) => {}
                    V::Global(_) => fits = false,
                });
                let own = |j: u32| lanes.iter().filter(|l| l.0 == j).count() as u32 == uses[j as usize];
                if fits && !lanes.is_empty() && lanes.iter().all(|l| l.1 == lanes[0].1 && own(l.0)) {
                    let mut early = op;
                    map_operands(&mut early, |v| self.lane_read(v).map_or(v, |r| r.0));
                    let made = self.insts.len() as u32;
                    self.insts.push(Inst { ty: float, op: early });
                    self.blocks[block].body.push(made);
                    let code = self.i32(122);
                    self.insts[i as usize].op = Op::Call(read as u32, vec![code, V::Inst(made), lanes[0].1]);
                }
                if self.lane_read(V::Inst(i)).is_some() {
                    here.insert(i);
                }
                if matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name == "dx.op.discard") {
                    here.clear();
                }
                self.blocks[block].body.push(i);
            }
        }
    }
}
