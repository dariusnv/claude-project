//! Derivatives of a compute program's samples worked out instead of read from other lanes.
//!
//! A sample with derivatives takes each coordinate from lanes 0, 1 and 2 of its quad
//! (`lower.rs`, `Lower::quad_lanes`): three reads of other lanes and two differences for each
//! coordinate, again in every turn of a loop that steps the coordinate along. Most such
//! coordinates are the pixel's place, made from the lane's own number, scaled by and moved by
//! values every lane has alike. The difference between two lanes of a quad is then known:
//! a value all lanes share differs by nothing, a sum by the sum of the differences, a product
//! with a shared factor by that factor times the difference, and the lane's number itself by
//! the distance of the two lanes ([`Module::lane_step`]).
//!
//! Where every lane of the quad runs the sample this is the difference the reads give, but for
//! the rounding of the coordinate's own last sum (a part in some thousands of the distance to
//! the next pixel, which the choice of a mip level does not see). Where a lane of the quad does
//! not run it, the read has no defined value and this is the difference the lane would have made.

use super::*;

/// How a value differs between lanes of one quad.
#[derive(Clone, Copy)]
enum Slope {
    Zero,
    Of(V),
}

struct Slopes<'a> {
    alike: &'a WaveUniformity,
    made: FxHashMap<(u32, u32), Option<Slope>>,
    /// What was made for the difference of a value, which goes right after the value.
    after: FxHashMap<u32, Vec<u32>>,
}

impl Module {
    /// Notes `v` as the first console thread of a host wave of 32: a multiple of 32.
    pub(crate) fn mark_wave_base(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.wave_bases.insert(i);
        }
    }

    /// How many low bits of `v` are known to be zero.
    fn zero_low_bits(&self, v: V, depth: u32) -> u32 {
        if let Some((_, k)) = self.int_k(v) {
            return k.trailing_zeros().min(32);
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return 0 };
        if self.wave_bases.contains(&i) {
            return 5;
        }
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Or, a, b) => self.zero_low_bits(a, depth).min(self.zero_low_bits(b, depth)),
            Op::Bin(Bin::And, a, b) => self.zero_low_bits(a, depth).max(self.zero_low_bits(b, depth)),
            Op::Bin(Bin::Shl, a, s) => self.int_k(s).map_or(0, |(_, s)| self.zero_low_bits(a, depth).saturating_add(s as u32).min(32)),
            _ => 0,
        }
    }

    /// `(step, zeros)` where the `i32` `v` is, in the lane at place `p` (0 to 3) of a quad,
    /// `r + step * p` with an `r` the quad's lanes share whose low `zeros` bits are zero.
    fn lane_step(&self, v: V, at: usize, alike: &WaveUniformity, depth: u32) -> Option<(u32, u32)> {
        if alike.is_uniform_at(v, at) {
            return Some((0, self.zero_low_bits(v, 6)));
        }
        let V::Inst(i) = v else { return None };
        let depth = depth.checked_sub(1)?;
        let at = alike.def_block[i as usize];
        let of = |v: V| self.lane_step(v, at, alike, depth);
        // Whether the lane's part lies wholly in the zero bits of the shared part.
        let apart = |(step, zeros): (u32, u32)| zeros >= 32 || 3 * u64::from(step) < 1 << zeros;
        match self.insts[i as usize].op {
            Op::Call(f, _) if self.funcs[f as usize].name == "dx.op.waveGetLaneIndex" => Some((1, 2)),
            Op::Bin(Bin::Add, a, b) => {
                let (a, b) = (of(a)?, of(b)?);
                Some((a.0.checked_add(b.0).filter(|&s| s < 1 << 16)?, a.1.min(b.1)))
            }
            Op::Bin(Bin::Shl, a, s) => {
                let (a, (_, s)) = (of(a)?, self.int_k(s)?);
                (s < 16 && a.0 < 1 << 8).then(|| (a.0 << s, (a.1 + s as u32).min(32)))
            }
            Op::Bin(Bin::LShr, a, s) => {
                let (a, (_, s)) = (of(a)?, self.int_k(s)?);
                if s >= 32 || !apart(a) {
                    return None;
                }
                let zeros = a.1.saturating_sub(s as u32);
                if 3 * u64::from(a.0) < 1 << s {
                    Some((0, zeros))
                } else {
                    u64::from(a.0).is_multiple_of(1 << s).then(|| (a.0 >> s, zeros))
                }
            }
            Op::Bin(Bin::And, a, b) => {
                let (a, k) = match (self.int_k(a), self.int_k(b)) {
                    (_, Some((_, k))) => (a, k as u32),
                    (Some((_, k)), _) => (b, k as u32),
                    _ => return None,
                };
                let a = of(a)?;
                if !apart(a) {
                    return None;
                }
                let part = |p: u32| a.0 * p & k;
                if (1..4).all(|p| part(p) == a.0 * p) {
                    Some(a)
                } else {
                    (1..4).all(|p| part(p) == 0).then_some((0, a.1))
                }
            }
            _ => None,
        }
    }

    /// The `f32` `v` in the lane at place `lane` of its quad less `v` in the lane at place 0,
    /// where that needs no lane read.
    fn slope(&mut self, v: V, at: usize, lane: u32, s: &mut Slopes, depth: u32) -> Option<Slope> {
        if s.alike.is_uniform_at(v, at) {
            return Some(Slope::Zero);
        }
        let V::Inst(i) = v else { return None };
        if let Some(&known) = s.made.get(&(i, lane)) {
            return known;
        }
        let r = self.slope_of(i, lane, s, depth.checked_sub(1)?);
        s.made.insert((i, lane), r);
        r
    }

    fn slope_of(&mut self, i: u32, lane: u32, s: &mut Slopes, depth: u32) -> Option<Slope> {
        let b = s.alike.def_block[i as usize];
        // Made at the end of the block, and kept for its place after `i`.
        let make = |m: &mut Self, s: &mut Slopes, op: Bin, x: V, y: V| {
            let len = m.blocks[b].body.len();
            let v = m.bin(b, op, x, y);
            s.after.entry(i).or_default().extend(m.blocks[b].body.drain(len..));
            v
        };
        let product = |m: &mut Self, s: &mut Slopes, x: V, y: V| {
            let (by, of) = if s.alike.is_uniform_at(x, b) {
                (x, y)
            } else if s.alike.is_uniform_at(y, b) {
                (y, x)
            } else {
                return None;
            };
            Some(match m.slope(of, b, lane, s, depth)? {
                Slope::Zero => Slope::Zero,
                Slope::Of(d) if m.float_k(d) == Some(1.0) => Slope::Of(by),
                Slope::Of(d) => Slope::Of(make(m, s, Bin::Mul, by, d)),
            })
        };
        let sum = |m: &mut Self, s: &mut Slopes, x: Slope, y: Slope| match (x, y) {
            (Slope::Zero, d) | (d, Slope::Zero) => d,
            (Slope::Of(x), Slope::Of(y)) => Slope::Of(make(m, s, Bin::Add, x, y)),
        };
        match self.insts[i as usize].op.clone() {
            Op::Bin(Bin::Add, x, y) => {
                let (x, y) = (self.slope(x, b, lane, s, depth)?, self.slope(y, b, lane, s, depth)?);
                Some(sum(self, s, x, y))
            }
            Op::Bin(Bin::Sub, x, y) => match (self.slope(x, b, lane, s, depth)?, self.slope(y, b, lane, s, depth)?) {
                (d, Slope::Zero) => Some(d),
                _ => None,
            },
            Op::Bin(Bin::Mul, x, y) => product(self, s, x, y),
            Op::Call(f, args) if self.funcs[f as usize].name == "dx.op.tertiary.f32" => {
                let &[code, x, y, z] = &args[..] else { return None };
                if self.int_k(code) != Some((32, 46)) {
                    return None;
                }
                let x = product(self, s, x, y)?;
                let z = self.slope(z, b, lane, s, depth)?;
                Some(sum(self, s, x, z))
            }
            Op::Cast(Cast::UiToFp | Cast::SiToFp, x) if self.int_bits(self.type_of(x)) == Some(32) => {
                let (step, _) = self.lane_step(x, b, s.alike, 12)?;
                Some(match step * lane {
                    0 => Slope::Zero,
                    d => Slope::Of(self.f32((d as f32).to_bits())),
                })
            }
            _ => None,
        }
    }

    /// `(x, lane)` where `v` is the `f32` `x` read from the lane at place `lane` of its quad.
    fn quad_wave_read(&self, v: V) -> Option<(V, u32)> {
        let inst = |v: V| match v {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        };
        let Some(&Op::Cast(Cast::Bitcast, read)) = inst(v) else { return None };
        let Some(Op::Call(f, args)) = inst(read) else { return None };
        if self.funcs[*f as usize].name != "dx.op.waveReadLaneAt.i32" {
            return None;
        }
        let Some(&Op::Cast(Cast::Bitcast, x)) = inst(*args.get(1)?) else { return None };
        // `index & -4`: the quad's first lane.
        let first = |v: V| {
            matches!(inst(v), Some(&Op::Bin(Bin::And, a, b)) if [(a, b), (b, a)].into_iter().any(|(l, k)| {
                self.int_k(k) == Some((32, 0xFFFF_FFFC))
                    && matches!(inst(l), Some(Op::Call(g, _)) if self.funcs[*g as usize].name == "dx.op.waveGetLaneIndex")
            }))
        };
        let lane = *args.get(2)?;
        if first(lane) {
            return Some((x, 0));
        }
        let Some(&Op::Bin(Bin::Or, a, b)) = inst(lane) else { return None };
        [(a, b), (b, a)].into_iter().find_map(|(l, k)| match self.int_k(k) {
            Some((32, k @ 1..4)) if first(l) => Some((x, k as u32)),
            _ => None,
        })
    }

    /// Adds to `alike` the counters of loops, and what is made of them: a constant on the way in
    /// and a constant more on the one way round is the same in all lanes that are in one turn
    /// of the loop together, also where lanes leave the loop in different turns.
    fn count_alike(&self, alike: &mut WaveUniformity) {
        let tree = self.dominator_tree();
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                let Op::Phi(inc) = &self.insts[p as usize].op else { continue };
                let &[x, y] = &inc[..] else { continue };
                alike.uni[p as usize] |= [(x, y), (y, x)].into_iter().any(|((start, enter), (next, latch))| {
                    self.int_k(start).is_some()
                        && !dominates(&tree.idom, b, enter)
                        && dominates(&tree.idom, b, latch)
                        && matches!(next, V::Inst(n) if matches!(self.insts[n as usize].op,
                            Op::Bin(Bin::Add, a, k) if a == V::Inst(p) && self.int_k(k).is_some()))
                });
            }
            for &i in &self.blocks[b].body {
                if alike.uni[i as usize] {
                    continue;
                }
                let made = match &self.insts[i as usize].op {
                    Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Gep(..) => true,
                    Op::Load(p) => self.in_constant_table(*p),
                    _ => false,
                };
                let mut all = made;
                for_each_operand(&self.insts[i as usize].op, |v| all &= alike.is_uniform_at(v, b));
                alike.uni[i as usize] = all;
            }
        }
    }

    pub(super) fn quad_slopes(&mut self) -> bool {
        let f32t = self.float();
        let found: Vec<(usize, u32, V, u32)> = self
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, blk)| blk.body.iter().map(move |&i| (b, i)))
            .filter_map(|(b, i)| {
                let Op::Bin(Bin::Sub, x, y) = self.insts[i as usize].op else { return None };
                if self.insts[i as usize].ty != f32t {
                    return None;
                }
                let ((x, lane), (y, 0)) = (self.quad_wave_read(x)?, self.quad_wave_read(y)?) else { return None };
                (x == y && lane != 0).then_some((b, i, x, lane))
            })
            .collect();
        if found.is_empty() {
            return false;
        }
        let mut alike = self.wave_uniformity();
        self.count_alike(&mut alike);
        let mut s = Slopes { alike: &alike, made: FxHashMap::default(), after: FxHashMap::default() };
        let mut repl = vec![None; self.insts.len()];
        let mut changed = false;
        for (b, i, x, lane) in found {
            if let Some(d) = self.slope(x, b, lane, &mut s, 12) {
                repl[i as usize] = Some(match d {
                    Slope::Zero => self.f32(0),
                    Slope::Of(d) => d,
                });
                changed = true;
            }
        }
        for blk in &mut self.blocks {
            if blk.body.iter().any(|i| s.after.contains_key(i)) {
                blk.body = blk.body.iter().flat_map(|&i| std::iter::once(i).chain(s.after.remove(&i).unwrap_or_default())).collect();
            }
        }
        if changed {
            repl.resize(self.insts.len(), None);
            self.substitute(&repl);
        }
        changed
    }
}
