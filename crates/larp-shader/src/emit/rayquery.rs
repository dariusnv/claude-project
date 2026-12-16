//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; t min <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{self, Kind, Meaning, RTAS_VIEWS, SLOT_RTAS, SPARES, Synthetic, Tmin, USER_RTAS};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Shader, Term, V, Why, pred};
use crate::native::RootType;

/// Emergency TDR guard on `rayQuery_Proceed` iterations per `body: None` query.
///
/// All `body: None` sites in [`sites`] carry `FORCE_OPAQUE` and `emit_ray_query` adds
/// [`RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES`], so hardware DXR traversal resolves opaque
/// triangles inside a single `rayQuery_Proceed` call (`<= 1` step on normal scenes).
/// `65_536` (16x above the original `4_096` guard) gives generous headroom past the
/// title's `0xfffe` / `65_535`-step software traversal ceiling (`sites/table.rs`
/// `LaserLightShadowRaytracing`) while breaking pathological driver/BLAS hang loops
/// before Windows TDR (`2s`). Reaching the limit emits `rayQuery_Abort` and still
/// reads `CommittedStatus` / `CommittedRayT` in `done` rather than forcing a miss:
/// under the DXIL RayQuery contract, `rayQuery_Abort` halts traversal while
/// preserving any triangle hit already committed (`COMMITTED_TRIANGLE_HIT` = `1`),
/// whereas an uncommitted query keeps `COMMITTED_NOTHING` (`0`, clean miss).
///
/// Not where translated loops have no limit (`super::super::loop_limit` 0, bench mode): the
/// walk then goes on until the query has no candidate left, with no count of its steps and
/// no abort.
const RAY_PROCEED_LIMIT: u32 = 65_536;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `larp-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let site = sites::site(s.site).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                for k in 0..SPARES {
                    self.write_placed(inst, Reg::V(s.spare + k), zero, None);
                }
                Ok(())
            }
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, site, guard)?;
                for &(reg, meaning) in site.outputs {
                    let v = self.output(inst, reg, meaning, q.hit, q.t)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, site),
            Kind::Commit => self.ray_commit(inst, b, i, s, site),
            Kind::Committed => self.ray_committed(inst, b, i, s, site),
        }
    }

    /// The value of output `reg` with this meaning after the query: `hit` and the committed
    /// t (when the site gives it), the register's value at E read from `inst`.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, hit: V, t: Option<V>) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = inst.read(Reg::V(reg)).ok_or("an unread committed-t output")?;
                let entry = self.i32_of(entry)?;
                let t = t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, hit, t, entry)
            }
            _ => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, tmax, origin, direction, tmin, ray: _ } = self.site_ray(inst, s, site)?;
        let fls = self.s.m.bool(false);
        let no_t = self.s.m.f32(0);
        let gate = self.begin_guarded(guard);
        let (hit, t, join) = emit_ray_query(
            &mut self.s,
            self.cur,
            handle,
            site.flags,
            site.mask,
            tmin,
            tmax,
            origin,
            direction,
            site.needs_t(),
        );
        self.cur = join;
        let mut values = vec![(hit, fls)];
        if let Some(t) = t {
            values.push((t, no_t));
        }
        let out = self.end_guarded(gate, &values);
        Ok(Traced { hit: out[0], t: t.map(|_| out[1]) })
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &sites::Site) -> Result<Ray, Why> {
        let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
        if k >= u32::from(RTAS_VIEWS) {
            return Err("more structure views in a program than structure slots");
        }
        // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
        // user-data dword tells the host which view that is.
        let (slot, dword) = self.rtas_view(site.view)?;
        self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
        let handle = self.s.rtas_handle(SLOT_RTAS + k as u8);
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
        };
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        // A t min below the smallest normal float is zero to the console, which flushes
        // denormals; the host's ray query takes the float as given, so it is made zero here.
        let tmin = match site.tmin {
            Tmin::Reg { .. } => {
                let c = self.cur;
                let normal = self.s.m.f32(f32::MIN_POSITIVE.to_bits());
                let under = self.s.m.cmp(c, pred::OLT, x[7], normal);
                let zero = self.s.m.f32(0);
                self.s.m.select(c, under, zero, x[7])
            }
            Tmin::Const(f) if f.to_bits() != 0 && f < f32::MIN_POSITIVE => self.s.m.f32(0),
            Tmin::Const(_) => x[7],
        };
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
        })
    }

    /// Whether the ray is valid: `tmin`, `origin`, and `direction` are finite,
    /// `tmax` is non-NaN and not `-Inf`, and `max(tmin, 0.0) <= tmax` (allowing
    /// `TMax = +Inf` and `TMin == TMax` per DXR), returning `(valid, clamped_tmin)`.
    fn ray_valid(&mut self, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, tmax, origin, direction, tmin, ray } = self.site_ray(inst, s, site)?;
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let flags = self.s.m.i32(site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let (valid, tmin) = self.ray_valid(tmin, tmax, origin, direction);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.s.m.i32(site.mask);
        let mut args = vec![rq, handle, flags, mask];
        args.extend(origin);
        args.push(tmin);
        args.extend(direction);
        args.push(tmax);
        self.s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray });
        Ok(())
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8]), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let into = vec![(fls, c), (more, step)];
        self.s.m.terminate(step, Term::Br(join));
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| query_barycentrics(&mut self.s, c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(query_fields(&mut self.s, c, rq, false)) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _) = self.open_query(s)?;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let (p, value) = match body.commit {
            sites::Commit::Eq(k) => (pred::EQ, k),
            sites::Commit::Ne(k) => (pred::NE, k),
        };
        let want = self.s.m.i32(value);
        let yes = self.s.m.cmp(c, p, d, want);
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (_, join) = emit_ray_commit(&mut self.s, c, rq, yes, site.flags);
        self.cur = join;
        Ok(())
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &sites::Site) -> Result<(), Why> {
        let (rq, traced, _) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let bary_words = 2 * usize::from(needs_bary);
        let (after, read) = committed_reads(&mut self.s, d, hit, |s, b| {
            let t = s.op(b, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
            let front = s.op(b, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
            let bary = needs_bary.then(|| query_barycentrics(s, b, rq, true));
            let fields = query_fields(s, b, rq, true);
            // (for the samples: the geometry index itself)
            let geometry = s.op(b, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq]);
            let (fls, zero, no_t) = (s.m.bool(false), s.m.i32(0), s.m.f32(0));
            let mut values = vec![(t, no_t), (front, fls), (geometry, zero)];
            values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
            values.extend(fields.iter().map(|&v| (v, zero)));
            values
        });
        self.cur = after;
        let (fls, zero, no_t) = (self.s.m.bool(false), self.s.m.i32(0), self.s.m.f32(0));
        let mut values = vec![(hit, fls), (read[0], no_t), (read[1], fls), (read[2], zero)];
        values.extend(read[3..3 + bary_words].iter().map(|&v| (v, no_t)));
        values.extend(read[3 + bary_words..].iter().map(|&v| (v, zero)));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front) = (out[0], self.as_int(out[1]), out[2]);
        let bary: Vec<V> = out[4..4 + 2 * usize::from(needs_bary)].iter().map(|&v| self.as_int(v)).collect();
        let fields: Vec<V> = out[4 + 2 * usize::from(needs_bary)..].iter().map(|&v| self.s.m.select(j, hit, v, zero)).collect();
        let kind = self.hit_kind(j, front);
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit | Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        regs.extend(s.committed_fields());
        vals.extend(fields.iter().copied());
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

}

/// The field registers' values from the query's getters (`committed`: the committed
/// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`.
fn query_fields(s: &mut Shader, c: usize, rq: V, committed: bool) -> Vec<V> {
    let i32t = s.t.i32;
    // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
    // InstanceIndex, GeometryIndex, PrimitiveIndex)
    let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
    let mut out = Vec::with_capacity(ops.len());
    for (slot, &(candidate, commit)) in ops.iter().enumerate() {
        let op = if committed { commit } else { candidate };
        let mut v = s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
        if slot == 3 {
            // (the geometry's word holds its index from bit 8)
            let eight = s.m.i32(8);
            v = s.m.bin(c, Bin::Shl, v, eight);
        }
        out.push(v);
    }
    out
}

/// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
fn query_barycentrics(s: &mut Shader, c: usize, rq: V, committed: bool) -> [V; 2] {
    let f32t = s.t.f32;
    let op = if committed { 194 } else { 193 };
    let (i, j) = (s.m.i8(0), s.m.i8(1));
    let bi = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
    let bj = s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
    [bi, bj]
}

/// The committed hit's values read in a block of their own that `d` enters only on `hit`:
/// `read` makes them there, each with the value a miss gives, and the two are joined in the
/// block returned with them. A query that committed nothing is not asked for a hit's fields.
fn committed_reads(
    s: &mut Shader,
    d: usize,
    hit: V,
    read: impl FnOnce(&mut Shader, usize) -> Vec<(V, V)>,
) -> (usize, Vec<V>) {
    let (get, join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(d, Term::CondBr(hit, get, join));
    let values = read(s, get);
    s.m.terminate(get, Term::Br(join));
    let joined = values
        .into_iter()
        .map(|(v, miss)| {
            let ty = s.m.type_of(v);
            let phi = s.m.phi(join, ty);
            s.m.set_phi(phi, vec![(v, get), (miss, d)]);
            phi
        })
        .collect();
    (join, joined)
}

/// Emits an inline opaque-only ray query in `block`, returning `(hit, t, join)`.
#[allow(clippy::too_many_arguments)]
fn emit_ray_query(
    s: &mut Shader,
    block: usize,
    handle: V,
    flags: u32,
    mask: u32,
    tmin: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    needs_t: bool,
) -> (V, Option<V>, usize) {
    let (i1, i32t, f32t, void) = (s.t.i1, s.t.i32, s.t.f32, s.t.void);
    let fls = s.m.bool(false);
    let no_t = s.m.f32(0);
    let (valid, tmin) = emit_ray_valid(s, block, tmin, tmax, origin, direction);
    // (the two blocks of the step limit only where there is one)
    let capped = super::super::loop_limit() != 0;
    let (trace, walk) = (s.m.new_block(), s.m.new_block());
    let limited = capped.then(|| (s.m.new_block(), s.m.new_block()));
    let (done, join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::CondBr(valid, trace, join));
    let flags = s.m.i32(flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
    let rq = s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
    let mask = s.m.i32(mask);
    let mut args = vec![rq, handle, flags, mask];
    args.extend(origin);
    args.push(tmin);
    args.extend(direction);
    args.push(tmax);
    s.op(trace, "rayQuery_TraceRayInline", Attr::NoUnwind, void, 179, &args);
    s.m.terminate(trace, Term::Br(walk));
    // Every candidate is an opaque triangle: nothing to decide between the steps.
    let one;
    if let Some((check, abort)) = limited {
        let iter = s.m.phi(walk, i32t);
        let zero = s.m.i32(0);
        one = s.m.i32(1);
        let limit = s.m.i32(RAY_PROCEED_LIMIT);
        let next = s.m.bin(walk, Bin::Add, iter, one);
        let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        s.m.terminate(walk, Term::CondBr(more, check, done));
        let below = s.m.cmp(check, pred::IULT, next, limit);
        s.m.terminate(check, Term::CondBr(below, walk, abort));
        s.op(abort, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
        s.m.terminate(abort, Term::Br(done));
        s.m.set_phi(iter, vec![(zero, trace), (next, check)]);
        super::super::note_abort_tail();
    } else {
        // No step limit: the walk goes on while the query has a candidate.
        one = s.m.i32(1);
        let more = s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        s.m.terminate(walk, Term::CondBr(more, walk, done));
    }
    // Per the DXIL RayQuery spec contract, `rayQuery_Abort` (181) stops further traversal
    // while keeping committed hit state intact: `done` reads `CommittedStatus` (`184`,
    // `COMMITTED_TRIANGLE_HIT = 1`) and `CommittedRayT` (`200`) safely after abort so any
    // already-committed hit is preserved rather than forced into a synthetic miss.
    let status = s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
    // (COMMITTED_TRIANGLE_HIT)
    let hit = s.m.cmp(done, pred::EQ, status, one);
    // (CommittedRayT)
    let (end, t) = if needs_t {
        let (end, t) = committed_reads(s, done, hit, |s, b| {
            vec![(s.op(b, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]), no_t)]
        });
        (end, t.first().copied())
    } else {
        (done, None)
    };
    s.m.terminate(end, Term::Br(join));
    let phi = s.m.phi(join, i1);
    s.m.set_phi(phi, vec![(hit, end), (fls, block)]);
    let phi_t = t.map(|t| {
        let phi_t = s.m.phi(join, f32t);
        s.m.set_phi(phi_t, vec![(t, end), (no_t, block)]);
        phi_t
    });
    (phi, phi_t, join)
}

/// Emits the conditional non-opaque triangle commit in `block`, plus `rayQuery_Abort`
/// when `ACCEPT_FIRST_HIT_AND_END_SEARCH` is set in `flags`. Returns `(commit_block, join_block)`.
fn emit_ray_commit(s: &mut Shader, block: usize, rq: V, yes: V, flags: u32) -> (usize, usize) {
    let void = s.t.void;
    let (commit, join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::CondBr(yes, commit, join));
    s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
    if flags & sites::ACCEPT_FIRST_HIT_AND_END_SEARCH != 0 {
        s.op(commit, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[rq]);
    }
    s.m.terminate(commit, Term::Br(join));
    (commit, join)
}

/// Emits ray-validity checks in `block`: `tmin`, `origin`, and `direction` must be
/// finite (not NaN/Inf, tested in integer arithmetic so host drivers cannot fold it
/// away under fast-math: the largest magnitude's bits are below infinity's) and `max(tmin, 0.0) <= tmax` (accepting `tmax = +Inf` and
/// `tmin == tmax`, rejecting `tmax = NaN` or `tmax = -Inf`), returning `(valid, clamped_tmin)`.
fn emit_ray_valid(s: &mut Shader, block: usize, tmin: V, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
    let zero = s.m.f32(0);
    let t0 = s.op(block, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[tmin, zero]);
    // Ordered `<=`: rejects NaN / -Inf `tmax`, while preserving `+Inf` `tmax` and `tmin == tmax`.
    let mut valid = s.m.cmp(block, pred::OLE, t0, tmax);
    let mut largest = None;
    for &v in [tmin].iter().chain(&origin).chain(&direction) {
        if s.m.float_k(v).is_some_and(f32::is_finite) {
            continue;
        }
        let bits = s.m.cast(block, Cast::Bitcast, v, s.t.i32);
        let mask = s.m.i32(0x7FFF_FFFF);
        let abs = s.m.bin(block, Bin::And, bits, mask);
        largest = Some(match largest {
            // UMax.
            Some(m) => s.op(block, "binary.i32", Attr::ReadNone, s.t.i32, 39, &[m, abs]),
            None => abs,
        });
    }
    if let Some(largest) = largest {
        let inf = s.m.i32(0x7F80_0000);
        let finite = s.m.cmp(block, pred::IULT, largest, inf);
        valid = s.m.bin(block, Bin::And, valid, finite);
    }
    (valid, t0)
}

