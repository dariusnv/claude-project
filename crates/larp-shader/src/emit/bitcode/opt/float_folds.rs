//! Float arithmetic on constants, and a maximum or minimum of a value with itself.
//!
//! A program inlines its helpers with constant arguments (a colour packer given black), and the
//! console's compiler writes a bare clamp as `v_max_f32 x, x` with the clamp bit. The first is a
//! constant here; the second leaves the saturate alone.

use super::*;

/// Zero or a normal number: what the host's flushing of denormals cannot touch.
fn plain(x: f32) -> bool {
    x == 0.0 || x.is_normal()
}

impl Module {
    /// `op` of two float constants where the result is exact in the sense that every host rounds
    /// it the same: normal numbers (or zeros) in, one out.
    pub(super) fn fold_float_bin(&mut self, op: Bin, a: V, b: V) -> Option<V> {
        let (x, y) = (self.float_k(a)?, self.float_k(b)?);
        let r = match op {
            Bin::Add => x + y,
            Bin::Sub => x - y,
            Bin::Mul => x * y,
            _ => return None,
        };
        // (a product that underflows to zero is left to the host)
        let zero = r != 0.0 || op != Bin::Mul || x == 0.0 || y == 0.0;
        (plain(x) && plain(y) && plain(r) && zero).then(|| self.f32(r.to_bits()))
    }

    /// Saturate, FMax and FMin of constants. -0 is below +0, as the card has it
    /// (`Lower::max_min`).
    pub(super) fn fold_float_call(&mut self, name: &str, args: &[V]) -> Option<V> {
        let code = self.int_k(*args.first()?)?.1;
        let k = |m: &Self, v: V| m.float_k(v).filter(|&x| plain(x));
        let r = match (name, code, args) {
            ("dx.op.unary.f32", 7, &[_, x]) => {
                let x = k(self, x)?;
                if x > 0.0 { x.min(1.0) } else { 0.0 }
            }
            ("dx.op.binary.f32", 35 | 36, &[_, a, b]) => {
                let (x, y) = (k(self, a)?, k(self, b)?);
                let above = x.total_cmp(&y).is_gt();
                if above == (code == 35) { x } else { y }
            }
            _ => return None,
        };
        Some(self.f32(r.to_bits()))
    }

    /// FMax and FMin of a value with itself give the value: its readers take it as it is where
    /// each is arithmetic or a saturate, which does to a NaN or a denormal what the maximum did.
    pub(super) fn drop_self_maxima(&mut self) -> bool {
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut any = false;
        for b in &self.blocks {
            for &i in &b.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && self.funcs[*f as usize].name == "dx.op.binary.f32"
                    && let &[code, x, y] = args.as_slice()
                    && x == y
                    && matches!(self.int_k(code), Some((_, 35 | 36)))
                {
                    repl[i as usize] = Some(x);
                    any = true;
                }
            }
        }
        if !any {
            return false;
        }
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                let inst = &self.insts[i as usize];
                let arithmetic = match &inst.op {
                    Op::Bin(..) => true,
                    Op::Call(f, _) => matches!(self.funcs[*f as usize].name.as_str(), "dx.op.unary.f32" | "dx.op.tertiary.f32"),
                    _ => false,
                };
                if !arithmetic {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v {
                            repl[j as usize] = None;
                        }
                    });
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
