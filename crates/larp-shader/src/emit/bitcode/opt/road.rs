//! The normal maps of road materials read with gradients taken above the layers' branches.
//!
//! A road material (`PS_TexturedDeferred` d4f7cbbbf181e452 and its like) reads the normal map of
//! each of its two or four layers inside a branch of the layer's own, at one of two coordinate
//! pairs that join above the branches. The sampler takes its gradients from the four pixels of a
//! quad, and a neighbour that skips the layer never worked out its coordinates: the gradient is
//! then undefined, and one pixel gets a normal of the wrong level, a bright or dark speck under
//! headlights. Here the fine derivatives of both pairs are taken where the pairs join, which every
//! pixel passes, and each layer is read with those of the pair it chose. A bias of the sample
//! scales them by 2^bias, which is the level it moves to.
//!
//! After Coroq's `opt/road.rs` (github.com/EternalEXE/coroq 1fedaf02, 66e943d4, GPL-3.0); the
//! bias is our own.

use super::*;

impl Module {
    /// `v`, or the word it is a bitcast of.
    fn bits_of(&self, v: V) -> V {
        match v {
            V::Inst(i) => match self.insts[i as usize].op {
                Op::Cast(Cast::Bitcast, bits) => bits,
                _ => v,
            },
            _ => v,
        }
    }

    fn unary_f32(&mut self, block: usize, code: u32, x: V) -> V {
        let (float, int) = (self.float(), self.int(32));
        let ty = self.func_ty(float, vec![int, float]);
        self.ptr(ty);
        let f = self.function("dx.op.unary.f32", ty, Some(Attr::ReadNone), false);
        let code = self.i32(code);
        self.call(block, f, vec![code, x])
    }

    pub(super) fn road_normal_gradients(&mut self) -> bool {
        // The arguments of the two samples: opcode, view, sampler, four coordinates, three
        // offsets, (bias,) least level.
        let kinds = [("dx.op.sample.f32", 11), ("dx.op.sampleBias.f32", 12)]
            .map(|(name, args)| (self.func_ids.get(name).copied(), args));
        if kinds.iter().all(|k| k.0.is_none()) {
            return false;
        }
        let reached = self.reached();
        let mut joins = FxHashMap::default();
        let mut channels = FxHashMap::<u32, u32>::default();
        for (block, b) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            joins.extend(b.phis.iter().map(|&i| (V::Inst(i), block)));
            for &i in &b.body {
                if let Op::Extract(V::Inst(read), channel) = self.insts[i as usize].op {
                    *channels.entry(read).or_default() |= 1 << channel;
                }
            }
        }
        let mut sites = Vec::new();
        for (block, b) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for (at, &i) in b.body.iter().enumerate() {
                let Op::Call(f, args) = &self.insts[i as usize].op else { continue };
                // A normal map: two channels read.
                if !kinds.contains(&(Some(*f), args.len())) || channels.get(&i) != Some(&3) {
                    continue;
                }
                let chosen = [args[3], args[4]].map(|x| match self.bits_of(x) {
                    V::Inst(i) => match self.insts[i as usize].op {
                        Op::Select(c, x, y) => Some((c, x, y)),
                        _ => None,
                    },
                    _ => None,
                });
                let [Some((cond, u, s)), Some((other, v, t))] = chosen else { continue };
                let uv = [u, v, s, t].map(|x| self.bits_of(x));
                let Some(&join) = joins.get(&uv[0]) else { continue };
                if cond == other && uv.iter().all(|x| joins.get(x) == Some(&join)) {
                    sites.push((block, at, i, cond, join, uv));
                }
            }
        }
        let Some(&(.., join, uv)) = sites.first() else { return false };
        let tree = self.dominator_tree();
        if !sites
            .iter()
            .all(|&(block, .., j, pairs)| j == join && pairs == uv && block != join && dominates(&tree.idom, join, block))
        {
            return false;
        }
        let float = self.float();
        let uv = uv.map(|x| if self.type_of(x) == float { x } else { self.cast(join, Cast::Bitcast, x, float) });
        // DerivFineX, DerivFineY.
        let gradients = [85, 86].map(|fine| uv.map(|x| self.unary_f32(join, fine, x)));
        let undef = self.undef(float);
        // From the last on, so that the places of the others in their blocks hold.
        for &(block, at, i, cond, ..) in sites.iter().rev() {
            let rest = self.blocks[block].body.split_off(at);
            let Op::Call(_, args) = &self.insts[i as usize].op else { unreachable!() };
            let args = args.clone();
            let scale = (args.len() == 12).then(|| self.unary_f32(block, 21, args[10])); // 2^bias
            let axes = gradients.map(|[u, v, s, t]| {
                let xy = [(u, s), (v, t)].map(|(a, b)| {
                    let x = self.select(block, cond, a, b);
                    scale.map_or(x, |by| self.bin(block, Bin::Mul, x, by))
                });
                [xy[0], xy[1], undef]
            });
            let mut args: Vec<V> = args[1..10].iter().copied().chain(axes.into_iter().flatten()).chain(args.last().copied()).collect();
            args.insert(0, self.i32(63));
            let ret = self.insts[i as usize].ty;
            let params = args.iter().map(|&a| self.type_of(a)).collect();
            let ty = self.func_ty(ret, params);
            self.ptr(ty);
            let V::Func(f) = self.function("dx.op.sampleGrad.f32", ty, Some(Attr::ReadOnly), false) else { unreachable!() };
            self.insts[i as usize].op = Op::Call(f, args);
            self.blocks[block].body.extend(rest);
        }
        self.drop_unused_functions();
        true
    }
}
