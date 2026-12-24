//! Corrections of `Frc` and of the reduction before a sine that the values make needless.
//!
//! - `r = Frc(x)`, and the largest float under 1 where the host gives 1.0: one minimum where
//!   `x` is a number. One that may be a NaN keeps the compare and the select.
//! - `x - round_even(x)`, and `x` itself where it is zero, which only keeps the sign of `-0`:
//!   the difference alone where nothing can tell that sign.
//!
//! As in [`super::finite`], what a program loads is taken as finite.

use super::*;

impl Module {
    pub(super) fn a_number(&self, v: V, bounds: &[Option<flm_bounds::ExpBound>], depth: u32) -> bool {
        if self.bounded_finite(v, bounds) {
            return true;
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return false };
        let of = |v: V| self.a_number(v, bounds, depth);
        match &self.insts[i as usize].op {
            Op::Bin(Bin::Add | Bin::Sub | Bin::Mul, a, b) => of(*a) && of(*b),
            // (a loaded float, read as a word)
            Op::Cast(Cast::Bitcast, V::Inst(x)) => {
                matches!(self.insts[*x as usize].op, Op::Extract(..)) && of(V::Inst(*x))
            }
            Op::Extract(V::Inst(load), _) => match &self.insts[*load as usize].op {
                Op::Call(f, _) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    ["cbufferLoad", "sample", "textureLoad", "textureGather", "bufferLoad", "rawBufferLoad"]
                        .iter()
                        .any(|p| name.strip_prefix("dx.op.").is_some_and(|n| n.starts_with(p)))
                }
                _ => false,
            },
            Op::Call(f, args) => {
                let code = args.first().and_then(|&k| self.int_k(k)).map(|(_, k)| k);
                match (self.funcs[*f as usize].name.as_str(), code) {
                    ("dx.op.loadInput.f32" | "dx.op.legacyF16ToF32", _) => true,
                    // FAbs, Saturate, Cos, Sin, Frc and the roundings; FMax, FMin; FMad.
                    ("dx.op.unary.f32", Some(6 | 7 | 12 | 13 | 22 | 26..=29))
                    | ("dx.op.binary.f32", Some(35 | 36))
                    | ("dx.op.tertiary.f32", Some(46)) => args[1..].iter().all(|&a| of(a)),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    pub(super) fn drop_turn_fixes(&mut self) -> bool {
        let under_one = |v: V| self.float_k(v).is_some_and(|k| k.to_bits() == 0x3F7F_FFFF);
        let unary = |v: V, code: u64| {
            let V::Inst(i) = v else { return None };
            let Op::Call(f, args) = &self.insts[i as usize].op else { return None };
            let is = self.funcs[*f as usize].name == "dx.op.unary.f32" && self.int_k(args[0]) == Some((32, code));
            is.then(|| args[1])
        };
        // (the select, `Frc`, its operand) and (the select, the difference)
        let (mut fracts, mut parts) = (Vec::new(), Vec::new());
        for b in &self.blocks {
            for &i in &b.body {
                let Op::Select(V::Inst(test), t, f) = self.insts[i as usize].op else { continue };
                let Op::Cmp(p, l, r) = self.insts[test as usize].op else { continue };
                let is = |v: V, k: f32| self.float_k(v) == Some(k);
                if under_one(t)
                    && (p == pred::OGE && l == f && is(r, 1.0) || p == pred::OLE && r == f && is(l, 1.0))
                    && let Some(x) = unary(f, 22)
                {
                    fracts.push((i, f, t, x));
                } else if p == pred::OEQ
                    && (l == t && is(r, 0.0) || r == t && is(l, 0.0))
                    && let V::Inst(d) = f
                    && let Op::Bin(Bin::Sub, x, whole) = self.insts[d as usize].op
                    && x == t
                    && unary(whole, 26) == Some(x)
                {
                    parts.push((i, f));
                }
            }
        }
        if fracts.is_empty() && parts.is_empty() {
            return false;
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        if !parts.is_empty() {
            let seen = self.zero_signs_seen();
            for (i, d) in parts {
                if !seen[i as usize] {
                    repl[i as usize] = Some(d);
                }
            }
        }
        let bounds = self.exp_bounds();
        let mut least = Vec::new();
        for (i, r, k, x) in fracts {
            if self.a_number(x, &bounds, 8) {
                least.push((i, r, k));
            }
        }
        if !least.is_empty() {
            let (f32t, i32t) = (self.float(), self.int(32));
            let ty = self.func_ty(f32t, vec![i32t, f32t, f32t]);
            self.ptr(ty);
            let V::Func(min) = self.function("dx.op.binary.f32", ty, Some(Attr::ReadNone), false) else { unreachable!() };
            let code = self.i32(36);
            for &(i, r, k) in &least {
                self.insts[i as usize].op = Op::Call(min, vec![code, r, k]);
            }
        }
        let replaced = repl.iter().any(Option::is_some);
        for b in &mut self.blocks {
            b.body.retain(|&i| repl[i as usize].is_none());
        }
        self.substitute(&repl);
        replaced || !least.is_empty()
    }
}
