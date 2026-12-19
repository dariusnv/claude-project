//! Unsigned divides put back, from Bandaid 0.0.4 (`emit/bitcode/opt/revert.rs`, rule `UDIV`).
//!
//! The console compiler has no integer divide. LLVM's AMD GPU back end (`AMDGPUCodeGenPrepare.cpp`,
//! `expandDivRem32`) and Mesa (`nir_lower_idiv.c`, `emit_udiv`) lower `x / y` and `x % y` to
//!
//! ```text
//! z  = fptoui((2^32 - 512) * rcp(uitofp(y)))        0x4F7FFFFE
//! z += umulh(z, -y * z)
//! q  = umulh(x, z);  r = x - q * y
//! if (r >= y) { q += 1; r -= y }                     twice
//! ```
//!
//! and the lifter hands all of it to the host: the reciprocal as a float divide, the scale as a
//! legacy multiply, both high halves as 64-bit products. Here the final quotient and remainder of
//! such a sequence become `udiv` and `urem`.
//!
//! Exact: for `y != 0` the sequence is the true quotient and remainder wherever the reciprocal is
//! the float nearest to `1 / uitofp(y)` or the one below it (the scale's `-512` keeps the estimate
//! `z` at or under `2^32 / y`, the Newton step leaves it at most a few units under, so `q` is at most
//! two under the quotient and the two steps finish it). With the float just above, the estimate is
//! too high for 34 divisors between 24.6 and 104.8 million (where `uitofp` rounded `y` down) and the
//! quotient comes out about double. LLVM's comment says its bound was checked on the hardware, and
//! the console's compiler emitted this for a divide, so on the console it is a divide. The host's
//! float divide is only held to 2.5 units in the last place, so the lifted sequence can miss there
//! and the divide cannot. For `y == 0` the console still has a value (`rcp(0) = +inf`, the
//! conversion saturates to `0xFFFFFFFF`, both steps are taken): `q = x + 1`, or 2 where `x == 0`,
//! and `r = x`. A host divide by zero has no defined value, so that case stays behind a select, and
//! the divide is by `UMax(y, 1)`, a divisor a host compiler cannot take for zero (Bandaid saw a
//! desktop driver drop the select's zero arm when the divisor was `y` itself). A constant divisor
//! needs neither.

use super::*;

/// `(2^32 - 512)` as an `f32`: the scale of the reciprocal estimate.
const RCP_SCALE: u32 = 0x4F7F_FFFE;
/// `dx.op.binary.i32` `UMax`.
const UMAX: u32 = 39;

/// The pieces of one matched divide: numerator, denominator, the first quotient estimate and the
/// first remainder.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Div {
    x: V,
    y: V,
    q0: V,
    r0: V,
}

impl Module {
    /// `v` behind any bitcast round trips (`bitcast(bitcast(u))` back to `u`'s own type).
    fn ud_plain(&self, mut v: V) -> V {
        loop {
            let V::Inst(i) = v else { return v };
            let Op::Cast(Cast::Bitcast, w) = self.insts[i as usize].op else { return v };
            let V::Inst(j) = w else { return v };
            let Op::Cast(Cast::Bitcast, u) = self.insts[j as usize].op else { return v };
            if self.type_of(u) != self.insts[i as usize].ty {
                return v;
            }
            v = u;
        }
    }

    fn ud_op(&self, v: V) -> Option<&Op> {
        match self.ud_plain(v) {
            V::Inst(i) => Some(&self.insts[i as usize].op),
            _ => None,
        }
    }

    fn ud_is_int(&self, v: V, bits: u32) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Int(bits)
    }

    fn ud_is_f32(&self, v: V) -> bool {
        self.types[self.type_of(v).0 as usize] == TypeDef::Float
    }

    fn ud_f32_bits(&self, v: V) -> Option<u32> {
        self.float_k(v).map(f32::to_bits)
    }

    /// The operands of an `i32` `op`, as written.
    fn ud_int_bin(&self, v: V, op: Bin) -> Option<(V, V)> {
        let v = self.ud_plain(v);
        match self.ud_op(v)? {
            &Op::Bin(o, a, b) if o == op && self.ud_is_int(v, 32) => Some((self.ud_plain(a), self.ud_plain(b))),
            _ => None,
        }
    }

    /// `a` where `v` is `a + 1` in either order.
    fn ud_plus_one(&self, v: V) -> Option<V> {
        let (a, b) = self.ud_int_bin(v, Bin::Add)?;
        match (self.int_value(a), self.int_value(b)) {
            (Some(1), None) => Some(b),
            (None, Some(1)) => Some(a),
            _ => None,
        }
    }

    /// The operands of the unsigned high half of a 32 × 32-bit product, as the lowerer writes it:
    /// `trunc(lshr(zext a * zext b, 32))`.
    fn ud_umulh(&self, v: V) -> Option<(V, V)> {
        let v = self.ud_plain(v);
        let &Op::Cast(Cast::Trunc, hi) = self.ud_op(v)? else { return None };
        if !self.ud_is_int(v, 32) {
            return None;
        }
        let &Op::Bin(Bin::LShr, m, k) = self.ud_op(hi)? else { return None };
        if self.int_value(k) != Some(32) || !self.ud_is_int(m, 64) {
            return None;
        }
        let &Op::Bin(Bin::Mul, a, b) = self.ud_op(m)? else { return None };
        let wide = |w: V| match self.ud_op(w)? {
            &Op::Cast(Cast::ZExt, n) if self.ud_is_int(n, 32) => Some(self.ud_plain(n)),
            _ => None,
        };
        Some((wide(a)?, wide(b)?))
    }

    fn ud_select(&self, v: V) -> Option<(V, V, V)> {
        match self.ud_op(v)? {
            &Op::Select(c, t, f) => Some((c, self.ud_plain(t), self.ud_plain(f))),
            _ => None,
        }
    }

    /// Whether `c` is `y <= r`, unsigned, in either spelling.
    fn ud_is_ule(&self, c: V, y: V, r: V) -> bool {
        let Some(&Op::Cmp(p, a, b)) = self.ud_op(c) else { return false };
        let (a, b) = (self.ud_plain(a), self.ud_plain(b));
        (p == pred::IULE && a == y && b == r) || (p == pred::IUGE && a == r && b == y)
    }

    /// `rcp` where `s` is `RCP_SCALE * rcp`: the plain product, the legacy multiply's zero-guarded
    /// one (`select(rcp == 0, +0.0, product)`), or the product plus `+0.0` the guard folds to. The
    /// guard and the add only make a zero `+0.0`, and `fptoui` makes both zeros 0.
    fn ud_scaled(&self, s: V) -> Option<V> {
        let s = self.ud_plain(s);
        if !self.ud_is_f32(s) {
            return None;
        }
        let product = match *self.ud_op(s)? {
            Op::Bin(Bin::Mul, ..) => s,
            Op::Bin(Bin::Add, p, zero) if self.is_pos_zero_f32_const(zero) => self.ud_plain(p),
            Op::Select(c, t, f) if self.match_legacy_mul_select(c, t, f).is_some() => f,
            _ => return None,
        };
        let &Op::Bin(Bin::Mul, s0, s1) = self.ud_op(product)? else { return None };
        let (s0, s1) = (self.ud_plain(s0), self.ud_plain(s1));
        match (self.ud_f32_bits(s0), self.ud_f32_bits(s1)) {
            (Some(RCP_SCALE), None) => Some(s1),
            (None, Some(RCP_SCALE)) => Some(s0),
            _ => None,
        }
    }

    /// `y` where `z` is the refined reciprocal estimate of `y`:
    /// `z0 + umulh(z0, -y * z0)` with `z0 = fptoui(RCP_SCALE * (1.0 / uitofp(y)))`.
    fn ud_reciprocal(&self, z: V) -> Option<V> {
        let (a, b) = self.ud_int_bin(z, Bin::Add)?;
        [(a, b), (b, a)].into_iter().find_map(|(z0, h)| {
            let &Op::Cast(Cast::FpToUi, scaled) = self.ud_op(z0)? else { return None };
            if !self.ud_is_int(z0, 32) {
                return None;
            }
            let f = self.ud_reciprocal_of(self.ud_scaled(scaled)?)?;
            let &Op::Cast(Cast::UiToFp, y) = self.ud_op(f)? else { return None };
            let y = self.ud_plain(y);
            if !self.ud_is_int(y, 32) {
                return None;
            }
            // h = umulh(z0, t), t = -y * z0
            let (h0, h1) = self.ud_umulh(h)?;
            let t = if h0 == z0 {
                h1
            } else if h1 == z0 {
                h0
            } else {
                return None;
            };
            let (t0, t1) = self.ud_int_bin(t, Bin::Mul)?;
            let neg = if t0 == z0 {
                t1
            } else if t1 == z0 {
                t0
            } else {
                return None;
            };
            self.ud_negates(neg, y).then_some(y)
        })
    }

    /// Whether `neg` is `-y` (mod 2^32): their sum, as terms through adds, subtracts, `not`s
    /// and multiplies and left shifts by constants, is zero. Besides `0 - y` the console writes
    /// `~a` for `-(a + 1)` and `6 - 6a` for `-(6a - 6)`.
    fn ud_negates(&self, neg: V, y: V) -> bool {
        let mut terms = FxHashMap::default();
        let mut k = 0u32;
        self.ud_linear(neg, 1, 4, &mut terms, &mut k);
        self.ud_linear(y, 1, 4, &mut terms, &mut k);
        k == 0 && terms.values().all(|&c| c == 0)
    }

    /// Adds `scale * v` to `terms` and `k`, following `depth` operations down.
    fn ud_linear(&self, v: V, scale: u32, depth: u32, terms: &mut FxHashMap<V, u32>, k: &mut u32) {
        let v = self.ud_plain(v);
        let konst = |w: V| self.int_value(self.ud_plain(w)).map(|c| c as u32);
        if let Some(c) = konst(v) {
            *k = k.wrapping_add(scale.wrapping_mul(c));
            return;
        }
        if depth > 0
            && self.ud_is_int(v, 32)
            && let Some(&Op::Bin(op, a, b)) = self.ud_op(v)
        {
            let d = depth - 1;
            match (op, konst(a), konst(b)) {
                (Bin::Add, ..) => {
                    self.ud_linear(a, scale, d, terms, k);
                    return self.ud_linear(b, scale, d, terms, k);
                }
                (Bin::Sub, ..) => {
                    self.ud_linear(a, scale, d, terms, k);
                    return self.ud_linear(b, scale.wrapping_neg(), d, terms, k);
                }
                (Bin::Mul, _, Some(c)) => return self.ud_linear(a, scale.wrapping_mul(c), d, terms, k),
                (Bin::Mul, Some(c), _) => return self.ud_linear(b, scale.wrapping_mul(c), d, terms, k),
                (Bin::Shl, _, Some(s)) if s < 32 => return self.ud_linear(a, scale << s, d, terms, k),
                // `!x` is `-x - 1`.
                (Bin::Xor, _, Some(u32::MAX)) | (Bin::Xor, Some(u32::MAX), _) => {
                    let x = if konst(b) == Some(u32::MAX) { a } else { b };
                    *k = k.wrapping_sub(scale);
                    return self.ud_linear(x, scale.wrapping_neg(), d, terms, k);
                }
                _ => {}
            }
        }
        let c = terms.entry(v).or_insert(0);
        *c = c.wrapping_add(scale);
    }

    /// `f` where `rcp` is the console's `1.0 / f`: the float divide (which shares its code with
    /// `SDiv`), or the lowerer's rounded correction of it ([`Module::mark_exact_rcp`]).
    fn ud_reciprocal_of(&self, rcp: V) -> Option<V> {
        let rcp = self.ud_plain(rcp);
        if let V::Inst(i) = rcp
            && let Some(&f) = self.exact_rcps.get(&i)
        {
            return Some(self.ud_plain(f));
        }
        let &Op::Bin(Bin::SDiv, one, f) = self.ud_op(rcp)? else { return None };
        (self.ud_is_f32(rcp) && self.ud_f32_bits(self.ud_plain(one)) == Some(1.0f32.to_bits())).then(|| self.ud_plain(f))
    }

    /// `(x, y)` where `q0` is the first quotient estimate `umulh(x, reciprocal(y))`.
    fn ud_estimate(&self, q0: V) -> Option<(V, V)> {
        let (a, b) = self.ud_umulh(q0)?;
        [(a, b), (b, a)].into_iter().find_map(|(x, z)| self.ud_reciprocal(z).map(|y| (x, y)))
    }

    /// The divide whose first remainder `r0 = x - q0 * y` is `r0`.
    fn ud_first_remainder(&self, r0: V) -> Option<Div> {
        let r0 = self.ud_plain(r0);
        let (x, p) = self.ud_int_bin(r0, Bin::Sub)?;
        let (p0, p1) = self.ud_int_bin(p, Bin::Mul)?;
        [(p0, p1), (p1, p0)]
            .into_iter()
            .find_map(|(q0, y)| (self.ud_estimate(q0)? == (x, y)).then_some(Div { x, y, q0, r0 }))
    }

    /// The divide whose remainder after one step, `r0 >= y ? r0 - y : r0`, is `r1`.
    fn ud_second_remainder(&self, r1: V) -> Option<Div> {
        let (c, taken, r0) = self.ud_select(r1)?;
        let d = self.ud_first_remainder(r0)?;
        (self.ud_int_bin(taken, Bin::Sub)? == (d.r0, d.y) && self.ud_is_ule(c, d.y, d.r0)).then_some(d)
    }

    /// The divide whose quotient after one step, `r0 >= y ? q0 + 1 : q0`, is `q1`.
    fn ud_second_quotient(&self, q1: V) -> Option<Div> {
        let (c, taken, q0) = self.ud_select(q1)?;
        if self.ud_plus_one(taken)? != q0 {
            return None;
        }
        let (x, y) = self.ud_estimate(q0)?;
        // The condition names the first remainder.
        let &Op::Cmp(p, a, b) = self.ud_op(c)? else { return None };
        let (a, b) = (self.ud_plain(a), self.ud_plain(b));
        let r0 = match p {
            pred::IULE if a == y => b,
            pred::IUGE if b == y => a,
            _ => return None,
        };
        let d = self.ud_first_remainder(r0)?;
        (d == Div { x, y, q0, r0: d.r0 }).then_some(d)
    }

    /// The second step's condition `y <= r1`, with `r1` the remainder after the first step of `d`.
    fn ud_second_step(&self, c: V, d: Div) -> Option<V> {
        let &Op::Cmp(p, a, b) = self.ud_op(c)? else { return None };
        let (a, b) = (self.ud_plain(a), self.ud_plain(b));
        let r1 = match p {
            pred::IULE if a == d.y => b,
            pred::IUGE if b == d.y => a,
            _ => return None,
        };
        (self.ud_second_remainder(r1)? == d).then_some(r1)
    }

    /// `(divide, true)` where `v` is the final quotient of a reciprocal divide, `(divide, false)`
    /// where it is the final remainder.
    fn ud_divide(&self, v: V) -> Option<(Div, bool)> {
        let (c, taken, kept) = self.ud_select(v)?;
        if let Some(q1) = self.ud_plus_one(taken).filter(|&q1| q1 == kept) {
            let d = self.ud_second_quotient(q1)?;
            self.ud_second_step(c, d)?;
            return Some((d, true));
        }
        let d = self.ud_second_remainder(kept)?;
        let r1 = self.ud_second_step(c, d)?;
        (r1 == kept && self.ud_int_bin(taken, Bin::Sub)? == (r1, d.y)).then_some((d, false))
    }

    /// Puts `ty op` before position `*pos` of `block` and moves `*pos` past it.
    fn ud_insert(&mut self, block: usize, pos: &mut usize, ty: Ty, op: Op) -> V {
        let id = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        self.blocks[block].body.insert(*pos, id);
        *pos += 1;
        V::Inst(id)
    }

    /// Every final quotient and remainder of a reciprocal divide becomes `udiv` / `urem` (module
    /// doc). The rest of the sequence is left to the dead-code passes.
    pub(super) fn revert_udiv(&mut self) -> bool {
        if self.blocks.is_empty() || !(0..self.consts.len() as u32).any(|k| self.ud_f32_bits(V::Const(k)) == Some(RCP_SCALE)) {
            return false;
        }
        let reached = self.reached();
        let mut plans: Vec<(usize, u32, Div, bool)> = Vec::new();
        for (b, block) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &block.body {
                if !matches!(self.insts[i as usize].op, Op::Select(..)) || !self.ud_is_int(V::Inst(i), 32) {
                    continue;
                }
                if let Some((d, quotient)) = self.ud_divide(V::Inst(i))
                    && self.int_value(d.y) != Some(0)
                {
                    plans.push((b, i, d, quotient));
                }
            }
        }
        if plans.is_empty() {
            return false;
        }
        let (i1, i32t) = (self.int(1), self.int(32));
        let (zero, one, two) = (self.i32(0), self.i32(1), self.i32(2));
        let umax_ty = self.func_ty(i32t, vec![i32t; 3]);
        let V::Func(umax) = self.function("dx.op.binary.i32", umax_ty, Some(Attr::ReadNone), false) else {
            return false;
        };
        let umax_code = self.i32(UMAX);
        for (b, i, d, quotient) in plans {
            let op = if quotient { Bin::UDiv } else { Bin::URem };
            if self.int_value(d.y).is_some() {
                self.insts[i as usize].op = Op::Bin(op, d.x, d.y);
                continue;
            }
            let Some(mut pos) = self.blocks[b].body.iter().position(|&n| n == i) else { continue };
            let by_zero = self.ud_insert(b, &mut pos, i1, Op::Cmp(pred::EQ, d.y, zero));
            let safe = self.ud_insert(b, &mut pos, i32t, Op::Call(umax, vec![umax_code, d.y, one]));
            let divided = self.ud_insert(b, &mut pos, i32t, Op::Bin(op, d.x, safe));
            // The console's value for a zero divisor.
            let console = if quotient {
                let none = self.ud_insert(b, &mut pos, i1, Op::Cmp(pred::EQ, d.x, zero));
                let next = self.ud_insert(b, &mut pos, i32t, Op::Bin(Bin::Add, d.x, one));
                self.ud_insert(b, &mut pos, i32t, Op::Select(none, two, next))
            } else {
                d.x
            };
            self.insts[i as usize].op = Op::Select(by_zero, console, divided);
        }
        true
    }
}
