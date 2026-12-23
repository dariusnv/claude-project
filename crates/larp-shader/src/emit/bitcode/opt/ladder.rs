//! A ladder of tests of one small number that only picks constants becomes one table read.
//!
//! The console writes `switch (material) { case 0: flags = 0; case 1: flags = 1; ... }` as one
//! mask test after another, each a branch here. Where the number is known to be small (it was
//! masked), every way through the ladder is walked for each value it can have, and what the join
//! after it takes is a constant table indexed by the number. Exact: the table holds what the walk
//! found for every value there is, and the blocks walked do nothing but test the number.

use super::*;

/// The largest number a table is made for.
const MOST: u32 = 63;
/// The tests a ladder must have for each value the join takes.
const TESTS: usize = 4;

impl Module {
    /// The bits of `v` where `x` is `k`: arithmetic on `x` and constants alone.
    fn bits_at(&self, v: V, x: V, k: u32, joins: &FxHashMap<u32, u32>, depth: u32) -> Option<u32> {
        if v == x {
            return Some(k);
        }
        if let Some((bits, n)) = self.int_k(v) {
            return (bits <= 32).then_some(n as u32);
        }
        if let Some(f) = self.float_k(v) {
            return Some(f.to_bits());
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return None };
        let inst = &self.insts[i as usize];
        let of = |v: V| self.bits_at(v, x, k, joins, depth);
        match inst.op {
            Op::Phi(_) => joins.get(&i).copied(),
            Op::Cast(Cast::Bitcast, a) if matches!(self.types[self.type_of(a).0 as usize], TypeDef::Int(32) | TypeDef::Float) => of(a),
            Op::Select(c, a, b) => if of(c)? != 0 { of(a) } else { of(b) },
            Op::Cmp(p, a, b) if self.int_bits(self.type_of(a)) == Some(32) => {
                let (a, b) = (of(a)?, of(b)?);
                let (s, t) = (a as i32, b as i32);
                Some(u32::from(match p {
                    pred::EQ => a == b,
                    pred::NE => a != b,
                    pred::IUGT => a > b,
                    pred::IUGE => a >= b,
                    pred::IULT => a < b,
                    pred::IULE => a <= b,
                    pred::SGT => s > t,
                    pred::SGE => s >= t,
                    pred::SLT => s < t,
                    pred::SLE => s <= t,
                    _ => return None,
                }))
            }
            Op::Bin(op, a, b) => {
                let bits = self.int_bits(inst.ty).filter(|b| [1, 32].contains(b))?;
                let (a, b) = (of(a)?, of(b)?);
                let r = match op {
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    Bin::Xor => a ^ b,
                    Bin::Add => a.wrapping_add(b),
                    Bin::Sub => a.wrapping_sub(b),
                    Bin::Shl if b < bits => a << b,
                    Bin::LShr if b < bits => a >> b,
                    _ => return None,
                };
                Some(if bits == 1 { r & 1 } else { r })
            }
            _ => None,
        }
    }

    /// The number a branch's condition compares with a constant.
    fn tested(&self, c: V, depth: u32) -> Option<V> {
        let (V::Inst(i), Some(depth)) = (c, depth.checked_sub(1)) else { return None };
        match self.insts[i as usize].op {
            Op::Cmp(_, a, b) if self.int_bits(self.type_of(a)) == Some(32) => match (self.int_k(a), self.int_k(b)) {
                (None, Some(_)) => Some(a),
                (Some(_), None) => Some(b),
                _ => None,
            },
            Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => self.tested(a, depth).or_else(|| self.tested(b, depth)),
            _ => None,
        }
    }

    /// What each join of `j` takes for every value up to `most` of `x`, walking from `h`.
    fn walk_ladder(&self, h: usize, j: usize, x: V, most: u32) -> Option<Vec<Vec<u32>>> {
        let mut rows = vec![Vec::new(); self.blocks[j].phis.len()];
        let mut met = std::collections::HashSet::new();
        for k in 0..=most {
            let mut joins = FxHashMap::default();
            let mut b = h;
            for step in 0.. {
                if step > 4 * MOST {
                    return None;
                }
                let next = match self.blocks[b].term? {
                    Term::Br(to) => to,
                    Term::CondBr(c, t, f) => {
                        met.insert(b);
                        if self.bits_at(c, x, k, &joins, 12)? != 0 { t } else { f }
                    }
                    Term::Ret => return None,
                };
                let mut taken = Vec::with_capacity(self.blocks[next].phis.len());
                for &p in &self.blocks[next].phis {
                    let Op::Phi(inc) = &self.insts[p as usize].op else { return None };
                    let v = inc.iter().find(|w| w.1 == b)?.0;
                    taken.push(self.bits_at(v, x, k, &joins, 12)?);
                }
                if next == j {
                    rows.iter_mut().zip(taken).for_each(|(row, v)| row.push(v));
                    break;
                }
                let plain = |&i: &u32| {
                    matches!(self.insts[i as usize].op, Op::Bin(..) | Op::Cmp(..) | Op::Select(..) | Op::Cast(..))
                };
                if next == h || !self.blocks[next].body.iter().all(plain) {
                    return None;
                }
                joins.extend(self.blocks[next].phis.iter().copied().zip(taken));
                b = next;
            }
        }
        (met.len() >= TESTS * rows.len()).then_some(rows)
    }

    pub(super) fn ladders(&mut self) -> bool {
        let tree = self.dominator_tree();
        let mut changed = false;
        // The tables read so far: number, contents, where, value.
        let mut read: Vec<(V, V, usize, V)> = Vec::new();
        for &j in &tree.order {
            let h = tree.idom[j];
            if j == 0 || tree.preds[j].len() < TESTS || self.blocks[j].phis.is_empty() {
                continue;
            }
            let Some(Term::CondBr(c, ..)) = self.blocks[h].term else { continue };
            // (a way back to `j` is no way through a ladder)
            if tree.preds[j].iter().any(|&p| dominates(&tree.idom, j, p)) {
                continue;
            }
            let words = self.blocks[j].phis.iter().all(|&p| {
                matches!(self.types[self.insts[p as usize].ty.0 as usize], TypeDef::Int(32) | TypeDef::Float)
            });
            let Some(x) = self.tested(c, 4).filter(|_| words) else { continue };
            let most = self.known_u32_max(x, 8);
            if most > MOST {
                continue;
            }
            let Some(rows) = self.walk_ladder(h, j, x, most) else { continue };
            for (p, row) in std::mem::take(&mut self.blocks[j].phis).into_iter().zip(rows) {
                let ty = self.insts[p as usize].ty;
                let float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                let fields: Vec<V> = row.iter().map(|&w| if float { self.f32(w) } else { self.i32(w) }).collect();
                let v = if fields.iter().all(|&f| f == fields[0]) {
                    fields[0]
                } else {
                    let array = self.array(fields.len() as u32, ty);
                    let table = self.aggregate(array, &fields);
                    let made = read.iter().find(|r| r.0 == x && r.1 == table && dominates(&tree.idom, r.2, h));
                    match made {
                        Some(r) => r.3,
                        None => {
                            let name = format!("ladder{}", self.globals.len());
                            let global = self.constant_global(&name, table);
                            let at = self.element(h, global, x);
                            let v = self.load(h, at);
                            read.push((x, table, h, v));
                            v
                        }
                    }
                };
                // One way in now.
                self.insts[p as usize].op = Op::Phi(vec![(v, h)]);
                self.blocks[j].phis.push(p);
            }
            self.blocks[h].term = Some(Term::Br(j));
            changed = true;
        }
        changed
    }
}
