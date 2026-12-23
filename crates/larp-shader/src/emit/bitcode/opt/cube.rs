//! A cube sample's direction as the program had it.
//!
//! The console samples a cube by a face and a place on it, which a program makes of a direction
//! with four instructions (`v_cubeid`, `v_cubesc`, `v_cubetc`, `v_cubema`), a reciprocal and two
//! sums. The host samples by a direction, so the lowering makes one of the face and the place
//! again (`cube_direction`): some 40 operations a sample that end where they began, but for the
//! length. Where the three coordinates are nothing but a direction's own components over the
//! largest of them, the sample takes the components: a cube sample does not see the length of its
//! direction. (One with gradients does; those stay.)
//!
//! The rewrite is not matched by shape, which the folds change: the coordinates are worked out
//! for directions on every face, with every sign, and compared with the components.
//!
//! What can differ: the last bits of the place on the face, which the detour rounds a few times
//! more, and a direction of length zero, which has no texel of its own on either side.

use super::*;

/// The component each coordinate is, and whether it is its negative.
type Turn = [(usize, bool); 3];

impl Module {
    fn unary_operand(&self, v: V, code: i64) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
        let hit = self.funcs[*f as usize].name == "dx.op.unary.f32" && self.int_k(args[0]).is_some_and(|(_, k)| k as i64 == code);
        hit.then(|| args[1])
    }

    /// The three values the face number behind the coordinate `v` compares the sizes of.
    fn cube_components(&self, v: V) -> Option<[V; 3]> {
        let mut found: Vec<V> = Vec::new();
        let mut met: FxHashMap<V, ()> = FxHashMap::default();
        let mut in_face = false;
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            let V::Inst(i) = v else { continue };
            if met.insert(v, ()).is_some() {
                continue;
            }
            match self.insts[i as usize].op {
                Op::Select(c, a, b) => stack.extend([c, a, b]),
                Op::Bin(Bin::And | Bin::Or | Bin::Xor, a, b) => stack.extend([a, b]),
                Op::Cast(Cast::FpToUi, face) if !in_face => {
                    in_face = true;
                    stack = vec![face];
                }
                Op::Cast(Cast::Bitcast, x) if in_face => stack.push(x),
                Op::Cmp(_, a, b) if in_face => {
                    if let (Some(a), Some(b)) = (self.unary_operand(a, 6), self.unary_operand(b, 6)) {
                        for x in [a, b] {
                            if !found.contains(&x) {
                                found.push(x);
                            }
                        }
                    }
                }
                Op::Cmp(pred::EQ | pred::NE, a, b) => stack.extend([a, b]),
                _ => {}
            }
        }
        found.try_into().ok()
    }

    /// The bits of `v` where the values in `known` are as given, if nothing else goes into it.
    fn value_for_face(&self, v: V, known: &mut FxHashMap<V, u32>, depth: u32) -> Option<u32> {
        if let Some(&x) = known.get(&v) {
            return Some(x);
        }
        let V::Inst(i) = v else {
            return self.float_k(v).map(f32::to_bits).or_else(|| self.int_k(v).map(|(_, k)| k as u32));
        };
        let depth = depth.checked_sub(1)?;
        let inst = &self.insts[i as usize];
        let is_float = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Float);
        let float = is_float(inst.ty);
        let mut at = |v: V| self.value_for_face(v, known, depth);
        let mut num = |v: V| at(v).map(f32::from_bits);
        let x = match &inst.op {
            Op::Select(c, a, b) => {
                let c = at(*c)?;
                at(if c != 0 { *a } else { *b })?
            }
            Op::Bin(op, a, b) if float => {
                let (a, b) = (num(*a)?, num(*b)?);
                match op {
                    Bin::Add => a + b,
                    Bin::Sub => a - b,
                    Bin::Mul => a * b,
                    Bin::SDiv => a / b,
                    _ => return None,
                }
                .to_bits()
            }
            Op::Bin(op, a, b) => {
                let (a, b) = (at(*a)?, at(*b)?);
                match op {
                    Bin::And => a & b,
                    Bin::Or => a | b,
                    Bin::Xor => a ^ b,
                    _ => return None,
                }
            }
            Op::Cmp(p @ (pred::EQ | pred::NE), a, b) => u32::from((at(*a)? == at(*b)?) == (*p == pred::EQ)),
            Op::Cmp(p, a, b) if is_float(self.type_of(*a)) => {
                let (a, b) = (num(*a)?, num(*b)?);
                u32::from(match *p {
                    pred::OEQ | pred::UEQ => a == b,
                    pred::ONE | pred::UNE => a != b,
                    pred::OGT | pred::UGT => a > b,
                    pred::OGE | pred::UGE => a >= b,
                    pred::OLT | pred::ULT => a < b,
                    pred::OLE | pred::ULE => a <= b,
                    _ => return None,
                })
            }
            Op::Cast(Cast::Bitcast, x) => at(*x)?,
            Op::Cast(Cast::FpToUi, x) => num(*x)? as u32,
            Op::Call(f, args) => {
                let code = self.int_k(args[0])?.1 as u64;
                match (self.funcs[*f as usize].name.as_str(), code) {
                    ("dx.op.unary.f32", 6) => num(args[1])?.abs(),
                    ("dx.op.unary.f32", 26) => num(args[1])?.round_ties_even(),
                    ("dx.op.unary.f32", 27) => num(args[1])?.floor(),
                    ("dx.op.binary.f32", 35) => num(args[1])?.max(num(args[2])?),
                    ("dx.op.binary.f32", 36) => num(args[1])?.min(num(args[2])?),
                    ("dx.op.tertiary.f32", 46) => num(args[1])? * num(args[2])? + num(args[3])?,
                    _ => return None,
                }
                .to_bits()
            }
            _ => return None,
        };
        known.insert(v, x);
        Some(x)
    }

    /// The components `of` the coordinates `dir` are over the largest, on every face.
    fn cube_turn(&self, dir: [V; 3], of: [V; 3]) -> Option<Turn> {
        let mut turn: Option<Turn> = None;
        for n in 0..48 {
            let sizes = [[1.7f32, 0.45, 0.83], [5.0, 4.1, 0.6]][n / 24];
            let mut x = [0.0f32; 3];
            for (k, x) in x.iter_mut().enumerate() {
                let size = sizes[(k + n / 8) % 3];
                *x = if n >> k & 1 != 0 { -size } else { size };
            }
            let mut known: FxHashMap<V, u32> = of.into_iter().zip(x.map(f32::to_bits)).collect();
            let mut d = [0.0f32; 3];
            for (d, v) in d.iter_mut().zip(dir) {
                *d = f32::from_bits(self.value_for_face(v, &mut known, 64)?) * sizes[0];
            }
            let near = |a: f32, b: f32| (a - b).abs() < 1e-4;
            if turn.is_none() {
                let mut t = [(0, false); 3];
                for (t, d) in t.iter_mut().zip(d) {
                    let k = x.iter().position(|x| near(x.abs(), d.abs()))?;
                    *t = (k, (x[k] < 0.0) != (d < 0.0));
                }
                turn = Some(t);
            }
            let holds = turn?.iter().zip(d).all(|(&(k, minus), d)| near(d, if minus { -x[k] } else { x[k] }));
            if !holds {
                return None;
            }
        }
        turn
    }

    /// Whether a sample's first coordinate is picked by a face number made of a float.
    pub(super) fn samples_cube_faces(&self) -> bool {
        let calls = self.blocks.iter().flat_map(|b| &b.body).filter_map(|&i| match &self.insts[i as usize].op {
            Op::Call(f, args) if self.at_given_level(*f) => Some(args[3]),
            _ => None,
        });
        calls.into_iter().any(|mut v| {
            while let V::Inst(i) = v {
                match self.insts[i as usize].op {
                    Op::Select(c, ..) => v = c,
                    Op::Cmp(pred::EQ, a, _) => v = a,
                    Op::Bin(Bin::And, a, _) => v = a,
                    Op::Cast(Cast::FpToUi, _) => return true,
                    _ => return false,
                }
            }
            false
        })
    }

    /// Whether `f` samples at a level the program gives: SampleLevel and SampleCmpLevelZero.
    fn at_given_level(&self, f: u32) -> bool {
        ["dx.op.sampleLevel.f32", "dx.op.sampleCmpLevelZero.f32"].contains(&self.funcs[f as usize].name.as_str())
    }

    /// Cube samples at a direction that was taken apart and put together again take it whole.
    pub(super) fn cube_directions(&mut self) -> bool {
        let mut hits = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            for (at, &i) in block.body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                if !self.at_given_level(*f) {
                    continue;
                }
                let dir = [args[3], args[4], args[5]];
                if let Some(of) = self.cube_components(dir[0])
                    && let Some(turn) = self.cube_turn(dir, of)
                {
                    hits.push((b, at, i, of, turn));
                }
            }
        }
        let f32t = self.float();
        for &(b, at, i, of, turn) in hits.iter().rev() {
            for (j, (k, minus)) in turn.into_iter().enumerate() {
                let mut v = of[k];
                if minus {
                    let zero = self.f32(0x8000_0000);
                    let id = self.insts.len() as u32;
                    self.insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Sub, zero, v) });
                    self.blocks[b].body.insert(at, id);
                    v = V::Inst(id);
                }
                if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                    args[3 + j] = v;
                }
            }
        }
        !hits.is_empty()
    }
}
