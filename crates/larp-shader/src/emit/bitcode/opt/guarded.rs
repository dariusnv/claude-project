//! Work only a select needs, behind a branch: a run of selects on one condition, one side of
//! which costs much to make and is read by nothing else, becomes a branch round that work.
//!
//! The console's compiler turned short branches into selects, for a machine where that was
//! cheaper; the reads and the arithmetic of the side not taken then run in every lane. Where the
//! condition is one for the wave, the branch is on it. Where it is each lane's own, the branch
//! asks whether any lane wants the work (`waveAnyTrue`), and the lanes that do not still select.
//! Every lane gets the bits it had: what moves has no effect, no derivative and no exchange with
//! another lane, and nothing with an effect stands between it and the selects.
//!
//! Compute programs only: a pixel's helper lanes do not vote. (From larpmorebetter,
//! `emit/bitcode/opt/guarded.rs`, itself after Whiskey.)


use super::{Attr, Bin, Effect, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand, successors};

const MAX_BLOCKS: usize = 2048;
const MAX_BRANCHES: usize = 16;
const MAX_SELECTS: usize = 16;
/// How far above the selects the work is looked for, in instructions.
const REACH: usize = 192;

/// A run of selects `start..end` of a block, and the work to put behind a branch.
struct Guarded {
    cost: u32,
    condition: V,
    /// Whether the work is for the lanes where the condition holds, or for the others.
    when: bool,
    uniform: bool,
    start: usize,
    end: usize,
    work: Vec<u32>,
}

impl Module {
    /// Puts work only selects need behind branches; how many branches.
    pub(crate) fn guard_select_work(&mut self) -> usize {
        if self.blocks.is_empty() || self.blocks.len() > MAX_BLOCKS {
            return 0;
        }
        let uniformity = self.wave_uniformity();
        let effects = self.effects();
        let mut uses = vec![0usize; self.insts.len()];
        for block in &self.blocks {
            for &i in block.phis.iter().chain(&block.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(x) = v {
                        uses[x as usize] += 1;
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(x), ..)) = block.term {
                uses[x as usize] += 1;
            }
        }
        let mut made = 0;
        for b in 0..self.blocks.len() {
            if made == MAX_BRANCHES {
                break;
            }
            if self.blocks[b].term.is_none() {
                continue;
            }
            let body = &self.blocks[b].body;
            let mut best: Option<Guarded> = None;
            let mut start = 0;
            while start < body.len() {
                let Op::Select(condition @ V::Inst(_), ..) = self.insts[body[start] as usize].op else {
                    start += 1;
                    continue;
                };
                let same = |&&i: &&u32| matches!(self.insts[i as usize].op, Op::Select(c, ..) if c == condition);
                let end = start + body[start..].iter().take(MAX_SELECTS).take_while(same).count();
                let joinable = body[start..end].iter().all(|&i| {
                    matches!(
                        self.types[self.insts[i as usize].ty.0 as usize],
                        TypeDef::Int(32) | TypeDef::Int(1) | TypeDef::Float
                    )
                });
                if joinable {
                    let uniform = uniformity.is_uniform_at(condition, b);
                    for when in [true, false] {
                        if let Some((cost, work)) =
                            self.work_for_selects(body, start..end, condition, when, uniform, &uses, &effects)
                            && best.as_ref().is_none_or(|g| cost > g.cost)
                        {
                            best = Some(Guarded { cost, condition, when, uniform, start, end, work });
                        }
                    }
                }
                start = end;
            }
            if let Some(g) = best {
                self.branch_round_work(b, g);
                made += 1;
            }
        }
        made
    }

    /// The instructions of `body` that only the `when` side of the selects reads, in order, and
    /// what they cost, where that is worth a branch.
    #[allow(clippy::too_many_arguments)]
    fn work_for_selects(
        &self,
        body: &[u32],
        selects: std::ops::Range<usize>,
        condition: V,
        when: bool,
        uniform: bool,
        uses: &[usize],
        effects: &[Effect],
    ) -> Option<(u32, Vec<u32>)> {
        let start = selects.start;
        let selects = &body[selects];
        // Per value: how many of its uses are in the work found so far.
        let mut needed: FxHashMap<u32, usize> = FxHashMap::default();
        for &i in selects {
            let Op::Select(_, t, f) = self.insts[i as usize].op else { return None };
            // The selects become joins, which take their values together.
            if [t, f].iter().any(|v| matches!(v, V::Inst(x) if selects.contains(x))) {
                return None;
            }
            if let V::Inst(x) = if when { t } else { f } {
                *needed.entry(x).or_default() += 1;
            }
        }
        let mut work = Vec::new();
        let (mut cost, mut textures, mut reads) = (0, 0, 0);
        for &i in body[..start].iter().rev().take(REACH) {
            // Nothing moves over an instruction that is not free to move itself.
            let Some(c) = self.cost_if_movable(i, effects) else { break };
            if V::Inst(i) == condition || needed.get(&i) != Some(&uses[i as usize]) {
                continue;
            }
            work.push(i);
            cost += c;
            if self.class(effects, i) == Effect::Reads || self.is_cbuffer_read(i) {
                reads += 1;
                textures += u32::from(c == TEXTURE_COST);
            }
            for_each_operand(&self.insts[i as usize].op, |v| {
                if let V::Inst(x) = v {
                    *needed.entry(x).or_default() += 1;
                }
            });
        }
        let worth = if uniform {
            cost >= 16 && (reads >= 1 || work.len() >= 10)
        } else {
            cost >= 24 && (textures >= 1 || reads >= 3 || work.len() >= 18)
        };
        work.reverse();
        worth.then_some((cost, work))
    }

    pub(super) fn is_cbuffer_read(&self, i: u32) -> bool {
        matches!(&self.insts[i as usize].op, Op::Call(f, _) if self.funcs[*f as usize].name.starts_with("dx.op.cbufferLoad"))
    }

    /// What instruction `i` costs, about; `None` if it has an effect or reads another lane, or
    /// is not known to be free of both.
    pub(super) fn cost_if_movable(&self, i: u32, effects: &[Effect]) -> Option<u32> {
        if matches!(self.class(effects, i), Effect::Writes | Effect::Lanes) {
            return None;
        }
        let (f, args) = match &self.insts[i as usize].op {
            Op::Bin(Bin::SDiv | Bin::UDiv | Bin::URem, ..) => return Some(2),
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Extract(..) | Op::Select(..) => return Some(1),
            Op::Call(f, args) => (*f, args),
            _ => return None,
        };
        let name = self.funcs[f as usize].name.strip_prefix("dx.op.")?;
        let family = name.split('.').next()?;
        Some(match family {
            // Reads with a level of their own; `sample` and its like take derivatives.
            "textureLoad" | "sampleLevel" | "sampleCmpLevelZero" | "textureGather" | "textureGatherCmp" => TEXTURE_COST,
            "rawBufferLoad" | "bufferLoad" => 4,
            "cbufferLoadLegacy" | "cbufferLoad" => 2,
            "createHandleFromBinding" | "createHandleFromHeap" | "annotateHandle" | "getDimensions" => 1,
            "dot2" | "dot3" | "dot4" => 2,
            "legacyF16ToF32" | "legacyF32ToF16" | "makeDouble" | "splitDouble" => 1,
            _ => match name {
                "tertiary.f32" => 2,
                "unary.f32" => match args.first().and_then(|&v| self.int_k(v)) {
                    // Derivatives.
                    Some((_, 83..=86)) | None => return None,
                    Some((_, 12..=25)) => 2,
                    _ => 1,
                },
                "binary.f32" | "unary.i32" | "binary.i32" | "tertiary.i32" | "unaryBits.i32" | "isSpecialFloat.f32" => 1,
                _ => return None,
            },
        })
    }

    /// Splits block `b` at the selects: the work in a block of its own, the selects joins.
    fn branch_round_work(&mut self, b: usize, g: Guarded) {
        let (arm, join) = (self.new_block(), self.new_block());
        let mut body = std::mem::take(&mut self.blocks[b].body);
        self.blocks[join].body = body.split_off(g.end);
        let selects = body.split_off(g.start);
        let mut moving = g.work.iter().copied().peekable();
        body.retain(|i| moving.next_if_eq(i).is_none());
        self.blocks[b].body = body;
        self.blocks[arm].body = g.work;
        // What followed `b` now follows the join (`b` itself, where it is a loop).
        let term = self.blocks[b].term.take();
        for &s in successors(term).iter() {
            for &p in &self.blocks[s].phis {
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.iter_mut().filter(|(_, from)| *from == b).for_each(|(_, from)| *from = join);
                }
            }
        }
        self.blocks[join].term = term;
        self.blocks[arm].term = Some(Term::Br(join));
        if g.uniform {
            let (yes, no) = if g.when { (arm, join) } else { (join, arm) };
            self.blocks[b].term = Some(Term::CondBr(g.condition, yes, no));
        } else {
            let wants = if g.when {
                g.condition
            } else {
                let holds = self.bool(true);
                self.bin(b, Bin::Xor, g.condition, holds)
            };
            let (i1, i32t) = (self.int(1), self.int(32));
            let ty = self.func_ty(i1, vec![i32t, i1]);
            self.ptr(ty);
            let any = self.function("dx.op.waveAnyTrue", ty, Some(Attr::NoUnwind), false);
            let code = self.i32(113);
            let any = self.call(b, any, vec![code, wants]);
            self.blocks[b].term = Some(Term::CondBr(any, arm, join));
        }
        for &i in &selects {
            let Op::Select(c, t, f) = self.insts[i as usize].op else { unreachable!() };
            let (worked, other) = if g.when { (t, f) } else { (f, t) };
            let worked = if g.uniform { worked } else { self.select(arm, c, t, f) };
            self.insts[i as usize].op = Op::Phi(vec![(worked, arm), (other, b)]);
        }
        self.blocks[join].phis = selects;
    }
}

pub(super) const TEXTURE_COST: u32 = 10;
