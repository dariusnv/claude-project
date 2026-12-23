//! "Which of n" numbers read back by compares.
//!
//! A search for the least of a few registers keeps the number of the least so far
//! (`n = a < b ? 1 : 0; n = c < m ? 2 : n; ...`) and then picks by it (`n == 2 ? c : ...`). The
//! compare of `n` with a constant asks again what the select that made `n` was told: `n == 1`
//! of `a < b ? 1 : 0` is `a < b`. In an arm of a select on a condition, that condition is known,
//! and the number is that arm's. The picks then are the values the search already holds, and the
//! merge makes them one.
//!
//! Exact: only conditions change, each for one that is equal wherever the select is read.

use super::*;

/// How many selects deep a number, or a tree of picks, is followed.
const DEEP: usize = 8;

impl Module {
    /// Whether a compare or a select changed; what is left of them is the rounds'.
    pub(super) fn read_picks(&mut self) -> bool {
        let reached = self.reached();
        let mut uses = vec![0u32; self.insts.len()];
        let mut order: Vec<u32> = Vec::new();
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(u) = v {
                        uses[u as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(u), ..)) = blk.term {
                uses[u as usize] += 1;
            }
            order.extend(&blk.body);
        }
        // Selects read once, by an arm of a select, are seen from that one.
        let mut within = vec![false; self.insts.len()];
        for &i in &order {
            if let Op::Select(_, t, f) = self.insts[i as usize].op {
                for v in [t, f] {
                    if let V::Inst(a) = v
                        && uses[a as usize] == 1
                    {
                        within[a as usize] = true;
                    }
                }
            }
        }
        let mut any = false;
        for &i in &order {
            if matches!(self.insts[i as usize].op, Op::Select(..)) && !within[i as usize] {
                any |= self.read_picks_under(i, &uses, &mut Vec::new());
            }
        }
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut again = false;
        for &i in &order {
            if let Some((c, holds)) = self.told_pick(V::Inst(i), &[]) {
                if holds {
                    repl[i as usize] = Some(c);
                    again = true;
                } else {
                    let yes = self.bool(true);
                    self.insts[i as usize].op = Op::Bin(Bin::Xor, c, yes);
                    any = true;
                }
            }
        }
        if again {
            self.read_instead(&repl);
        }
        any | again
    }

    /// The conditions of select `i` and of the selects only it reads, where `known` holds.
    fn read_picks_under(&mut self, i: u32, uses: &[u32], known: &mut Vec<(V, bool)>) -> bool {
        let Op::Select(mut c, mut t, mut f) = self.insts[i as usize].op else { return false };
        let mut any = false;
        if !known.is_empty()
            && let Some((c2, holds)) = self.told_pick(c, known)
        {
            c = c2;
            if !holds {
                std::mem::swap(&mut t, &mut f);
            }
            self.insts[i as usize].op = Op::Select(c, t, f);
            any = true;
        }
        if known.len() < DEEP && t != f {
            for (arm, holds) in [(t, true), (f, false)] {
                if let V::Inst(a) = arm
                    && uses[a as usize] == 1
                {
                    known.push((c, holds));
                    any |= self.read_picks_under(a, uses, known);
                    known.pop();
                }
            }
        }
        any
    }

    /// Where `v` compares a number picked by selects with a constant, and `known` holds: the
    /// condition that decides it, and whether `v` is it (or its opposite).
    fn told_pick(&self, v: V, known: &[(V, bool)]) -> Option<(V, bool)> {
        let V::Inst(i) = v else { return None };
        let Op::Cmp(p @ (pred::EQ | pred::NE), a, b) = self.insts[i as usize].op else { return None };
        let (mut n, k) = match (self.int_k(a), self.int_k(b)) {
            (None, Some(k)) => (a, k),
            (Some(k), None) => (b, k),
            _ => return None,
        };
        for _ in 0..DEEP {
            let V::Inst(s) = n else { return None };
            let Op::Select(c, t, f) = self.insts[s as usize].op else { return None };
            if let Some(&(_, holds)) = known.iter().find(|x| x.0 == c) {
                n = if holds { t } else { f };
                continue;
            }
            let (always, never) = (self.is_number(t, k), self.is_number(f, k));
            return match (always?, never?) {
                (true, false) => Some((c, p == pred::EQ)),
                (false, true) => Some((c, p == pred::NE)),
                _ => None,
            };
        }
        None
    }

    /// Whether `v`, a constant or selects of constants, is `k` whatever is picked (`Some(true)`)
    /// or never (`Some(false)`).
    fn is_number(&self, v: V, k: (u32, u64)) -> Option<bool> {
        let mut found: Option<bool> = None;
        let mut stack = vec![v];
        for _ in 0..2 * DEEP {
            let Some(v) = stack.pop() else { return found };
            let is = match (self.int_k(v), v) {
                (Some(x), _) => x == k,
                (None, V::Inst(s)) => {
                    let Op::Select(_, t, f) = self.insts[s as usize].op else { return None };
                    stack.extend([t, f]);
                    continue;
                }
                _ => return None,
            };
            if found.is_some_and(|f| f != is) {
                return None;
            }
            found = Some(is);
        }
        None
    }
}
