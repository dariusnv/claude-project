//! A function of our own joined into a translated program: its DXIL, as dxc prints it
//! (`dxc -Fc`), replayed instruction by instruction into the module the translator is
//! building, with the function's parameters taken from the program's own values.
//!
//! This is how a title program gets code of ours in the middle of it without a replacement
//! shader: the program is translated on the player's PC from the player's copy, and only our
//! function (compiled from `shaders/hdr/join.hlsl`, no line of which is the title's) is shipped.
//!
//! The function is compiled as the body of a probe pixel shader (`shaders/hdr/join_probe.hlsl`)
//! whose inputs are the parameters: `loadInput` of input signature element n is parameter n,
//! `storeOutput` is the result, and its three resources are the texture, the sampler and the
//! constants the caller hands over. The text is `join/hdr_join.ll`; it is data, read here, and part of the cache key of the
//! programs it is joined into (`by_hash::rules_for`).
//!
//! What is read of LLVM's text: `call` of `dx.op.*`, `fadd fsub fmul fdiv`, `add and or xor`,
//! `fcmp`, `icmp`, `select`, `bitcast`, `fptosi fptoui sitofp uitofp zext`, `extractvalue`,
//! `phi`, `br`, `ret void`. Anything else is an error, and the program is then translated
//! without the join.

use std::collections::HashMap;

use super::bitcode::{Attr, Bin, Cast, Term, Ty, V, pred};
use super::shader::Shader;

/// The HDR tone mapping's function (`shaders/hdr/join.hlsl`, `larp_hdr_join`).
pub(super) const HDR: &str = include_str!("join/hdr_join.ll");

/// What the function is called with: the program's values.
pub(super) struct Args {
    /// Input signature element -> its components (f32, or i32 for an integer parameter).
    pub inputs: Vec<Vec<V>>,
    /// The texture (resource class 0), the sampler (class 3) and the constants (class 2).
    pub texture: V,
    pub sampler: V,
    pub constants: V,
}

#[derive(Debug, Clone, PartialEq)]
enum Operand {
    Value(u32),
    Int(i64),
    Float(u32),
    Undef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Float,
    I32,
    I8,
    I1,
    Handle,
    Other,
}

#[derive(Debug, Clone)]
enum Line {
    Label(u32),
    /// result, dx.op name, typed arguments (the opcode first)
    Call(Option<u32>, String, Vec<(Kind, Operand)>),
    Bin(u32, String, Kind, Operand, Operand),
    Cmp(u32, bool, String, Kind, Operand, Operand),
    Select(u32, Operand, Kind, Operand, Operand),
    Cast(u32, String, Kind, Operand, Kind),
    Extract(u32, u32, u32),
    Phi(u32, Kind, Vec<(Operand, u32)>),
    Br(u32),
    CondBr(Operand, u32, u32),
    Ret,
}

fn kind(t: &str) -> Kind {
    match t {
        "float" => Kind::Float,
        "i32" => Kind::I32,
        "i8" => Kind::I8,
        "i1" => Kind::I1,
        "%dx.types.Handle" => Kind::Handle,
        _ => Kind::Other,
    }
}

fn operand(s: &str) -> Result<Operand, String> {
    let s = s.trim();
    if let Some(n) = s.strip_prefix('%') {
        return n
            .parse()
            .map(Operand::Value)
            .map_err(|_| format!("not a value: {s:?}"));
    }
    match s {
        "undef" => return Ok(Operand::Undef),
        "true" => return Ok(Operand::Int(1)),
        "false" => return Ok(Operand::Int(0)),
        _ => {}
    }
    // (LLVM writes a float that has no short decimal form as the bits of the double)
    if let Some(h) = s.strip_prefix("0x") {
        let bits = u64::from_str_radix(h, 16).map_err(|_| format!("not a number: {s:?}"))?;
        return Ok(Operand::Float((f64::from_bits(bits) as f32).to_bits()));
    }
    if s.contains('e') || s.contains('.') {
        return s
            .parse::<f64>()
            .map(|f| Operand::Float((f as f32).to_bits()))
            .map_err(|_| format!("not a number: {s:?}"));
    }
    s.parse::<i64>()
        .map(Operand::Int)
        .map_err(|_| format!("not a number: {s:?}"))
}

/// `type value` (a type may be `%dx.types.X`).
fn typed(s: &str) -> Result<(Kind, Operand), String> {
    let (t, v) = s
        .trim()
        .rsplit_once(' ')
        .ok_or_else(|| format!("not a typed value: {s:?}"))?;
    Ok((kind(t.trim()), operand(v)?))
}

fn label(s: &str) -> Result<u32, String> {
    s.trim()
        .strip_prefix("label %")
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| format!("not a label: {s:?}"))
}

fn parse_line(text: &str) -> Result<Option<Line>, String> {
    // (dxc's note after an instruction: `  ; Name(parameters)`)
    let t = if text.trim_start().starts_with(';') {
        text.trim()
    } else {
        text.split("  ; ").next().unwrap_or("").trim()
    };
    // (metadata after an instruction, such as a branch's hint, says nothing the join keeps)
    let t = t.split(", !").next().unwrap_or("").trim();
    if t.is_empty() || t == "}" || t.starts_with("define ") {
        return Ok(None);
    }
    if let Some(n) = t.strip_prefix("; <label>:") {
        return n
            .trim()
            .parse()
            .map(|n| Some(Line::Label(n)))
            .map_err(|_| format!("not a label: {t:?}"));
    }
    if t.starts_with(';') {
        return Ok(None);
    }
    if t == "ret void" {
        return Ok(Some(Line::Ret));
    }
    if let Some(rest) = t.strip_prefix("br ") {
        return Ok(Some(match rest.strip_prefix("i1 ") {
            Some(c) => {
                let parts: Vec<&str> = c.split(", ").collect();
                let [c, a, b] = parts[..] else {
                    return Err(format!("not a branch: {t:?}"));
                };
                Line::CondBr(operand(c)?, label(a)?, label(b)?)
            }
            None => Line::Br(label(rest)?),
        }));
    }
    let (result, rhs) = match t.split_once(" = ") {
        Some((r, rhs)) => (
            Some(
                r.trim()
                    .strip_prefix('%')
                    .and_then(|n| n.parse::<u32>().ok())
                    .ok_or_else(|| format!("not a result: {t:?}"))?,
            ),
            rhs,
        ),
        None => (None, t),
    };
    let (op, rest) = rhs
        .split_once(' ')
        .ok_or_else(|| format!("not an instruction: {t:?}"))?;
    let need = || result.ok_or_else(|| format!("no result: {t:?}"));
    Ok(Some(match op {
        "call" => {
            let at = rest
                .find("@dx.op.")
                .ok_or_else(|| format!("a call of something other than dx.op: {t:?}"))?;
            let (name, args) = rest[at + 7..]
                .split_once('(')
                .ok_or_else(|| format!("not a call: {t:?}"))?;
            let args = args
                .trim_end()
                .strip_suffix(')')
                .ok_or_else(|| format!("not a call: {t:?}"))?;
            Line::Call(
                result,
                name.to_string(),
                args.split(", ").map(typed).collect::<Result<_, _>>()?,
            )
        }
        "fadd" | "fsub" | "fmul" | "fdiv" | "add" | "sub" | "mul" | "and" | "or" | "xor"
        | "shl" | "lshr" => {
            let rest = ["fast ", "nsw ", "nuw "]
                .iter()
                .fold(rest, |r, f| r.strip_prefix(f).unwrap_or(r));
            let (ty, ops) = rest
                .split_once(' ')
                .ok_or_else(|| format!("not an operation: {t:?}"))?;
            let (a, b) = ops
                .split_once(", ")
                .ok_or_else(|| format!("not an operation: {t:?}"))?;
            Line::Bin(need()?, op.to_string(), kind(ty), operand(a)?, operand(b)?)
        }
        "fcmp" | "icmp" => {
            let rest = rest.strip_prefix("fast ").unwrap_or(rest);
            let mut parts = rest.splitn(3, ' ');
            let (p, ty, ops) = (
                parts.next().unwrap_or(""),
                parts.next().unwrap_or(""),
                parts.next().unwrap_or(""),
            );
            let (a, b) = ops
                .split_once(", ")
                .ok_or_else(|| format!("not a compare: {t:?}"))?;
            Line::Cmp(
                need()?,
                op == "fcmp",
                p.to_string(),
                kind(ty),
                operand(a)?,
                operand(b)?,
            )
        }
        "select" => {
            let parts: Vec<&str> = rest.split(", ").collect();
            let [c, a, b] = parts[..] else {
                return Err(format!("not a select: {t:?}"));
            };
            let (ty, a) = typed(a)?;
            Line::Select(need()?, typed(c)?.1, ty, a, typed(b)?.1)
        }
        "bitcast" | "fptosi" | "fptoui" | "sitofp" | "uitofp" | "zext" => {
            let (from, to) = rest
                .split_once(" to ")
                .ok_or_else(|| format!("not a cast: {t:?}"))?;
            let (ty, v) = typed(from)?;
            Line::Cast(need()?, op.to_string(), ty, v, kind(to.trim()))
        }
        "extractvalue" => {
            let (agg, index) = rest
                .rsplit_once(", ")
                .ok_or_else(|| format!("not an extract: {t:?}"))?;
            let Operand::Value(v) = typed(agg)?.1 else {
                return Err(format!("not an extract: {t:?}"));
            };
            Line::Extract(
                need()?,
                v,
                index
                    .trim()
                    .parse()
                    .map_err(|_| format!("not an index: {t:?}"))?,
            )
        }
        "phi" => {
            let (ty, arms) = rest
                .split_once(' ')
                .ok_or_else(|| format!("not a phi: {t:?}"))?;
            let mut incoming = Vec::new();
            for arm in arms.split("], ") {
                let arm = arm
                    .trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .trim();
                let (v, from) = arm
                    .rsplit_once(", %")
                    .ok_or_else(|| format!("not a phi arm: {arm:?}"))?;
                incoming.push((
                    operand(v)?,
                    from.trim()
                        .parse()
                        .map_err(|_| format!("not a block: {arm:?}"))?,
                ));
            }
            Line::Phi(need()?, kind(ty), incoming)
        }
        other => {
            return Err(format!(
                "an instruction the join does not read: {other} in {t:?}"
            ));
        }
    }))
}

/// The function's blocks, by label, in the text's order: each its lines.
fn parse(text: &str) -> Result<Vec<(u32, Vec<Line>)>, String> {
    let mut blocks: Vec<(u32, Vec<Line>)> = vec![(0, Vec::new())];
    for l in text.lines() {
        match parse_line(l)? {
            Some(Line::Label(n)) => blocks.push((n, Vec::new())),
            Some(line) => blocks.last_mut().expect("the entry").1.push(line),
            None => {}
        }
    }
    Ok(blocks)
}

/// Resolve the compiler's class-local range IDs through its resource table.
type Resource = (u8, u32, u32);

fn resources(text: &str) -> Result<HashMap<(u8, u32), Resource>, String> {
    let mut ranges = HashMap::default();
    for line in text.lines().take_while(|line| !line.starts_with("define ")) {
        let columns: Vec<_> = line.split_whitespace().collect();
        let [";", _, class, _, _, id, binding, count] = columns[..] else {
            continue;
        };
        let (class, prefix, id_prefix) = match class {
            "texture" => (0, "t", "T"),
            "UAV" => (1, "u", "U"),
            "cbuffer" => (2, "cb", "CB"),
            "sampler" => (3, "s", "S"),
            _ => continue,
        };
        let number = |n: &str| {
            n.parse::<u32>()
                .map_err(|_| format!("invalid resource declaration: {line}"))
        };
        let range = number(id.strip_prefix(id_prefix).unwrap_or(""))?;
        let (register, space) = binding.split_once(",space").unwrap_or((binding, "0"));
        let register = number(register.strip_prefix(prefix).unwrap_or(""))?;
        let space = number(space)?;
        if count != "1"
            || ranges
                .insert((class, range), (class, space, register))
                .is_some()
        {
            return Err(format!("unsupported resource declaration: {line}"));
        }
    }
    Ok(ranges)
}

fn kind_type(s: &mut Shader, kind: Kind) -> Result<Ty, String> {
    Ok(match kind {
        Kind::Float => s.t.f32,
        Kind::I32 => s.t.i32,
        Kind::I8 => s.m.int(8),
        Kind::I1 => s.t.i1,
        Kind::Handle => s.t.handle,
        Kind::Other => return Err("unsupported join value type".into()),
    })
}

/// The blocks in an order in which each comes after the blocks that dominate it: reverse
/// post-order from the entry.
fn order(blocks: &[(u32, Vec<Line>)]) -> Result<Vec<usize>, String> {
    let at: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    let target = |label| {
        at.get(label)
            .copied()
            .ok_or_else(|| format!("unknown branch target {label}"))
    };
    if at.len() != blocks.len() {
        return Err("duplicate join block label".into());
    }
    let next = |k: usize| -> Result<Vec<usize>, String> {
        Ok(match blocks[k].1.last() {
            Some(Line::Br(a)) => vec![target(a)?],
            Some(Line::CondBr(_, a, b)) => vec![target(a)?, target(b)?],
            Some(Line::Ret) => Vec::new(),
            _ => return Err("join block has no terminator".into()),
        })
    };
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::with_capacity(blocks.len());
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some((k, i)) = stack.pop() {
        let n = next(k)?;
        if i < n.len() {
            stack.push((k, i + 1));
            if !seen[n[i]] {
                seen[n[i]] = true;
                stack.push((n[i], 0));
            }
        } else {
            post.push(k);
        }
    }
    post.reverse();
    Ok(post)
}

/// Emits the function of `text` from `block` on, called with `args`. Gives the block the
/// program goes on in and the result's components (as `storeOutput` wrote them, by column).
pub(super) fn emit(
    s: &mut Shader,
    block: usize,
    text: &str,
    args: &Args,
) -> Result<(usize, Vec<V>), String> {
    let blocks = parse(text)?;
    let ranges = resources(text)?;
    let ordered = order(&blocks)?;
    let label_at: HashMap<u32, usize> = blocks.iter().enumerate().map(|(k, b)| (b.0, k)).collect();
    if ordered.len() != blocks.len()
        || blocks
            .iter()
            .filter(|(_, lines)| matches!(lines.last(), Some(Line::Ret)))
            .count()
            != 1
    {
        return Err("join requires fully reachable blocks and one return".into());
    }
    // Leave the caller open until we have a complete, connected function.
    let host: Vec<_> = blocks.iter().map(|_| s.m.new_block()).collect();
    let exit = s.m.new_block();
    let mut vals: HashMap<u32, V> = HashMap::default();
    // (constants read from the i32 form of the constant view: its results are i32)
    let mut cbuf: Vec<u32> = Vec::new();
    let mut phis: Vec<(V, Kind, Vec<(Operand, u32)>)> = Vec::new();
    let mut out: Vec<Option<V>> = Vec::new();
    fn value(s: &mut Shader, vals: &HashMap<u32, V>, k: Kind, o: &Operand) -> Result<V, String> {
        Ok(match (o, k) {
            (Operand::Value(n), _) => *vals
                .get(n)
                .ok_or_else(|| format!("%{n} used before it is made"))?,
            (Operand::Float(bits), _) => s.m.f32(*bits),
            (Operand::Int(v), Kind::Float) => s.m.f32((*v as f32).to_bits()),
            (Operand::Int(v), Kind::I1) => s.m.bool(*v != 0),
            (Operand::Int(v), Kind::I8) => s.m.i8(*v as u8),
            (Operand::Int(v), _) => s.m.i32(*v as u32),
            (Operand::Undef, kind) => {
                let t = kind_type(s, kind)?;
                s.m.undef(t)
            }
        })
    }
    for k in ordered {
        let b = host[k];
        for line in &blocks[k].1 {
            match line {
                Line::Label(_) => {}
                Line::Phi(r, kd, incoming) => {
                    let t = kind_type(s, *kd)?;
                    let phi = s.m.phi(b, t);
                    vals.insert(*r, phi);
                    phis.push((phi, *kd, incoming.clone()));
                }
                Line::Bin(r, op, kd, x, y) => {
                    let code = match op.as_str() {
                        "fadd" | "add" => Bin::Add,
                        "fsub" | "sub" => Bin::Sub,
                        "fmul" | "mul" => Bin::Mul,
                        // (LLVM's one code for a signed or a float division)
                        "fdiv" => Bin::SDiv,
                        "and" => Bin::And,
                        "or" => Bin::Or,
                        "xor" => Bin::Xor,
                        "shl" => Bin::Shl,
                        "lshr" => Bin::LShr,
                        other => {
                            return Err(format!("an operation the join does not make: {other}"));
                        }
                    };
                    let (x, y) = (value(s, &vals, *kd, x)?, value(s, &vals, *kd, y)?);
                    vals.insert(*r, s.m.bin(b, code, x, y));
                }
                Line::Cmp(r, float, p, kd, x, y) => {
                    let code = match (float, p.as_str()) {
                        (true, "oeq") => pred::OEQ,
                        (true, "ogt") => pred::OGT,
                        (true, "oge") => pred::OGE,
                        (true, "olt") => pred::OLT,
                        (true, "ole") => pred::OLE,
                        (true, "ugt") => pred::UGT,
                        (true, "uge") => pred::UGE,
                        (true, "ult") => pred::ULT,
                        (true, "ule") => pred::ULE,
                        (true, "une") => pred::UNE,
                        (true, "ueq") => pred::UEQ,
                        (true, "ord") => pred::ORD,
                        (true, "uno") => pred::UNO,
                        (false, "eq") => 32,
                        (false, "ne") => 33,
                        (false, "ugt") => 34,
                        (false, "uge") => 35,
                        (false, "ult") => 36,
                        (false, "ule") => 37,
                        (false, "sgt") => 38,
                        (false, "sge") => 39,
                        (false, "slt") => 40,
                        (false, "sle") => 41,
                        _ => return Err(format!("a compare the join does not make: {p}")),
                    };
                    let (x, y) = (value(s, &vals, *kd, x)?, value(s, &vals, *kd, y)?);
                    vals.insert(*r, s.m.cmp(b, code, x, y));
                }
                Line::Select(r, c, kd, x, y) => {
                    let c = value(s, &vals, Kind::I1, c)?;
                    let (x, y) = (value(s, &vals, *kd, x)?, value(s, &vals, *kd, y)?);
                    vals.insert(*r, s.m.select(b, c, x, y));
                }
                Line::Cast(r, op, from, v, to) => {
                    let code = match op.as_str() {
                        "bitcast" => Cast::Bitcast,
                        "fptosi" => Cast::FpToSi,
                        "fptoui" => Cast::FpToUi,
                        "sitofp" => Cast::SiToFp,
                        "uitofp" => Cast::UiToFp,
                        "zext" => Cast::ZExt,
                        other => return Err(format!("a cast the join does not make: {other}")),
                    };
                    let v = value(s, &vals, *from, v)?;
                    let t = kind_type(s, *to)?;
                    vals.insert(*r, s.m.cast(b, code, v, t));
                }
                Line::Extract(r, agg, index) => {
                    let a = *vals
                        .get(agg)
                        .ok_or_else(|| format!("%{agg} used before it is made"))?;
                    let e = s.m.extract(b, a, *index);
                    let e = if cbuf.contains(agg) {
                        let t = s.t.f32;
                        s.m.cast(b, Cast::Bitcast, e, t)
                    } else {
                        e
                    };
                    vals.insert(*r, e);
                }
                Line::Call(r, name, a) => {
                    let Some((_, Operand::Int(opcode))) = a.first() else {
                        return Err(format!("dx.op.{name} without its opcode"));
                    };
                    let int = |o: Option<&(Kind, Operand)>| match o {
                        Some((_, Operand::Int(v))) => Ok(*v),
                        _ => Err(format!("dx.op.{name}: a number expected")),
                    };
                    match (name.as_str(), *opcode) {
                        ("createHandle", 57) => {
                            let class = int(a.get(1))? as u8;
                            let range = int(a.get(2))? as u32;
                            let index = int(a.get(3))? as u32;
                            let resource = ranges
                                .get(&(class, range))
                                .copied()
                                .ok_or("unknown join resource range")?;
                            let h = match (resource, index, int(a.get(4))?) {
                                ((0, 0, 0), 0, 0) => args.texture,
                                ((3, 0, 0), 0, 0) => args.sampler,
                                ((2, 50, 13), 13, 0) => args.constants,
                                _ => {
                                    return Err(format!(
                                        "unsupported join resource {resource:?}, index {index}"
                                    ));
                                }
                            };
                            vals.insert(r.ok_or("createHandle without a result")?, h);
                        }
                        ("loadInput.f32" | "loadInput.i32", 4) => {
                            let (element, column) =
                                (int(a.get(1))? as usize, int(a.get(3))? as usize);
                            let v = args.inputs.get(element).and_then(|e| e.get(column)).ok_or_else(|| format!("the join reads parameter {element}.{column}, which it is not given"))?;
                            vals.insert(r.ok_or("loadInput without a result")?, *v);
                        }
                        ("storeOutput.f32", 5) => {
                            let column = int(a.get(3))? as usize;
                            let v = value(
                                s,
                                &vals,
                                Kind::Float,
                                &a.get(4).ok_or("storeOutput without a value")?.1,
                            )?;
                            if out.len() <= column {
                                out.resize(column + 1, None);
                            }
                            out[column] = Some(v);
                        }
                        ("cbufferLoadLegacy.f32", 59) => {
                            let h = value(
                                s,
                                &vals,
                                Kind::Handle,
                                &a.get(1).ok_or("cbufferLoadLegacy without a handle")?.1,
                            )?;
                            let row = s.m.i32(int(a.get(2))? as u32);
                            let ret = s.t.cbuf_ret;
                            let v = s.op(
                                b,
                                "cbufferLoadLegacy.i32",
                                Attr::ReadOnly,
                                ret,
                                59,
                                &[h, row],
                            );
                            let r = r.ok_or("cbufferLoadLegacy without a result")?;
                            cbuf.push(r);
                            vals.insert(r, v);
                        }
                        _ => {
                            let (ret, attr) = match name.as_str() {
                                "unary.f32" | "binary.f32" | "tertiary.f32" | "dot2.f32"
                                | "dot3.f32" | "dot4.f32" => (s.t.f32, Attr::ReadNone),
                                "isSpecialFloat.f32" => (s.t.i1, Attr::ReadNone),
                                "sampleLevel.f32" => (s.t.res_ret, Attr::ReadOnly),
                                other => return Err(format!("dx.op.{other} in the join")),
                            };
                            let mut vs = Vec::with_capacity(a.len() - 1);
                            for (kd, o) in &a[1..] {
                                vs.push(value(s, &vals, *kd, o)?);
                            }
                            let v = s.op(b, name, attr, ret, *opcode as u32, &vs);
                            vals.insert(
                                r.ok_or_else(|| format!("dx.op.{name} without a result"))?,
                                v,
                            );
                        }
                    }
                }
                Line::Br(a) => s.m.terminate(b, Term::Br(host[label_at[a]])),
                Line::CondBr(c, x, y) => {
                    let c = value(s, &vals, Kind::I1, c)?;
                    s.m.terminate(b, Term::CondBr(c, host[label_at[x]], host[label_at[y]]));
                }
                Line::Ret => s.m.terminate(b, Term::Br(exit)),
            }
        }
    }
    for (phi, kd, incoming) in phis {
        let mut arms = Vec::with_capacity(incoming.len());
        for (o, from) in &incoming {
            arms.push((
                value(s, &vals, kd, o)?,
                host[*label_at
                    .get(from)
                    .ok_or_else(|| format!("a phi from block {from}, which is not one"))?],
            ));
        }
        s.m.set_phi(phi, arms);
    }
    let out: Vec<V> = out
        .into_iter()
        .collect::<Option<_>>()
        .ok_or("the join leaves a column of its result unwritten")?;
    if out.len() != 4 {
        return Err("the join requires four output columns".into());
    }
    s.m.terminate(block, Term::Br(host[0]));
    Ok((exit, out))
}
