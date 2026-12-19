//! The title's compare-and-swap loops that add a constant to a dword, as
//! one locked add.
//!
//! The title takes and gives back a count in the high bits of a word with a
//! loop: `mov r, [m]; L: lea n, [r + d]; mov eax, r; lock cmpxchg [m], n;
//! cmp r, eax; mov r, eax; jne L` (all 32-bit). The loop ends when the
//! exchange has stored the value it read plus `d`, so its whole effect on
//! memory is that of `lock add dword [m], d`, which is as ordered (both are
//! locked read-modify-writes). What differs is what the loop leaves in its
//! registers and flags: the value it added to in `eax` and `r`, that plus
//! `d` in `n` (all three 32-bit writes), and the flags of comparing two
//! equal values. Where its code reads none of them before writing it, on
//! every path from its end (below), the loop becomes the locked add; where
//! it does, the same add that leaves them all as the loop does: `mov eax,
//! d; lock xadd [m], eax; mov r, eax; lea n, [rax + d]; cmp` as the loop
//! compares (Bandaid's rage_opt.rs `XaddFull`). Either only where no branch
//! enters the loop but at its start, and the rewrite fits in its bytes.

use std::collections::HashMap;

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
    RflagsBits,
};

use crate::relocate::{Layout, layout};

/// The constants the title's loops add.
const DELTAS: [i32; 2] = [0x0400_0000, -0x0400_0000];

/// The arithmetic flags, which `cmp` and `add` both write.
const FLAGS: u32 = RflagsBits::OF | RflagsBits::SF | RflagsBits::ZF | RflagsBits::AF | RflagsBits::CF | RflagsBits::PF;

/// The registers a call may change (Windows x64).
const VOLATILE: [Register; 7] =
    [Register::RAX, Register::RCX, Register::RDX, Register::R8, Register::R9, Register::R10, Register::R11];

/// The registers a call takes its arguments in.
const ARGUMENTS: [Register; 4] = [Register::RCX, Register::RDX, Register::R8, Register::R9];

/// The instructions on one path from a loop's end within which what the
/// loop leaves must be written, and on all paths together.
const PATH: u32 = 32;
const PATHS: u32 = 256;

/// Each such loop of the image at `base` that can be rewritten: its offset
/// in the image, its bytes, and the bytes in their place (the locked add,
/// or the exchanging add that leaves what the loop leaves, then no-ops).
/// Where only the jump at its end branches to the loop, the load before it
/// goes too.
///
/// For the plain locked add, what is left after a loop must be dead on
/// every path from its end: read by no instruction before one writes all of
/// it (a 32- or 64-bit write of a register, any write of a flag), within
/// [`PATH`] instructions on each path.
/// A call reads no register but its arguments, which a direct call's
/// callee is followed for (an indirect call keeps them read), and changes
/// the volatile registers and the flags; a return reads `rax` and must
/// leave every register that is not volatile as it was. A path that meets
/// anything else it cannot follow (an indirect jump, an interrupt) keeps
/// the loop as it is.
///
/// # Safety
/// `base` is a mapped PE32+ image.
pub unsafe fn add_loops(base: usize) -> Vec<(u32, Vec<u8>, Vec<u8>)> {
    // SAFETY: by contract.
    let Some(layout) = (unsafe { layout(base) }) else { return Vec::new() };
    // SAFETY: by contract, the image's code and function table, as the
    // headers place them.
    let bytes = |rva: u32, len: usize| unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, len) };
    let table = bytes(layout.table.0, layout.table.1 as usize / 12 * 12);
    let entries: Vec<(u32, u32, u32)> = table
        .chunks_exact(12)
        .map(|e| {
            let at = |i: usize| u32::from_le_bytes([e[i], e[i + 1], e[i + 2], e[i + 3]]);
            (at(0), at(4), at(8))
        })
        .filter(|&(b, e, _)| b < e && layout.code.iter().any(|r| r.start <= b && e <= r.end))
        .collect();
    // The first part of the function each entry is a part of: an entry
    // whose unwind information is chained (UNW_FLAG_CHAININFO) is a part of
    // the entry it names.
    let by_begin: HashMap<u32, usize> = entries.iter().enumerate().map(|(i, &(b, ..))| (b, i)).collect();
    let first = |mut i: usize| {
        for _ in 0..32 {
            let unwind = entries[i].2 as usize;
            // SAFETY: the unwind information the table names.
            let head = unsafe { std::slice::from_raw_parts((base + unwind) as *const u8, 4) };
            if (head[0] >> 3) & 4 == 0 {
                return Some(entries[i].0);
            }
            let chained = unwind + 4 + 2 * ((head[2] as usize + 1) & !1);
            // SAFETY: the chained entry, after the unwind codes.
            let parent = unsafe { ((base + chained) as *const u32).read_unaligned() };
            i = *by_begin.get(&parent)?;
        }
        None
    };

    // The functions with a candidate: the constant's bytes, then a lock
    // prefix and `cmpxchg` within 16 bytes.
    let mut sorted: Vec<usize> = (0..entries.len()).collect();
    sorted.sort_unstable_by_key(|&i| entries[i].0);
    let mut functions: Vec<u32> = Vec::new();
    for range in &layout.code {
        let code = bytes(range.start, range.len());
        for p in 0..code.len().saturating_sub(20) {
            if code[p] != 0 || code[p + 1] != 0 || code[p + 2] != 0 || !matches!(code[p + 3], 0x04 | 0xFC) {
                continue;
            }
            let after = &code[p + 4..p + 20];
            if !after.contains(&0xF0) || !after.windows(2).any(|w| w == [0x0F, 0xB1]) {
                continue;
            }
            let rva = range.start + p as u32;
            let i = sorted.partition_point(|&i| entries[i].0 <= rva);
            let Some(&i) = sorted.get(i.wrapping_sub(1)) else { continue };
            if rva < entries[i].1
                && let Some(f) = first(i)
            {
                functions.push(f);
            }
        }
    }
    functions.sort_unstable();
    functions.dedup();
    let mut parts: HashMap<u32, Vec<(u32, u32)>> = functions.iter().map(|&f| (f, Vec::new())).collect();
    for (i, &(b, e, _)) in entries.iter().enumerate() {
        if let Some(f) = first(i)
            && let Some(p) = parts.get_mut(&f)
        {
            p.push((b, e));
        }
    }

    let mut factory = InstructionInfoFactory::new();
    let mut rewrites = Vec::new();
    for f in functions {
        // Every part of the function, decoded, and the branches into it.
        let mut decoded: Vec<Vec<Instruction>> = Vec::new();
        let mut targets: HashMap<u64, usize> = HashMap::new();
        for &(b, e) in &parts[&f] {
            let mut decoder = Decoder::with_ip(64, bytes(b, (e - b) as usize), b as u64, DecoderOptions::NONE);
            let mut insns = Vec::new();
            while decoder.can_decode() {
                let ins = decoder.decode();
                if ins.is_invalid() {
                    break;
                }
                if matches!(ins.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch)
                    && ins.op0_kind() == OpKind::NearBranch64
                {
                    *targets.entry(ins.near_branch_target()).or_insert(0) += 1;
                }
                insns.push(ins);
            }
            decoded.push(insns);
        }
        for insns in &decoded {
            for k in 2..insns.len().saturating_sub(3) {
                let Some(found) = add_loop(insns, k, &targets) else {
                    continue;
                };
                let end = insns[k + 3].next_ip();
                let kept = [found.r, Register::RAX, found.n.full_register()];
                let mut budget = PATHS;
                let add = if dead(base, &layout, end, &kept, FLAGS, PATH, &mut budget, &mut factory) {
                    lock_add(found.word, found.delta)
                } else {
                    xadd(&found)
                };
                let start = found.start;
                let span = (end - start) as usize;
                if add.len() > span {
                    continue;
                }
                let mut new = vec![0; span];
                new[..add.len()].copy_from_slice(&add);
                nops(&mut new[add.len()..]);
                rewrites.push((start as u32, bytes(start as u32, span).to_vec(), new));
            }
        }
    }
    rewrites
}

/// A loop [`add_loop`] found.
struct Found {
    /// Where its rewrite starts: the loop's load, or else the no-ops that
    /// pad its head, when only its own jump branches to the loop and nothing
    /// into them; else its `lea`.
    start: u64,
    /// The constant it adds.
    delta: i32,
    /// The register that addresses the word.
    word: Register,
    /// `r` (64-bit) and `n` (32-bit), as the module notes name them.
    r: Register,
    n: Register,
    /// Its `cmp` takes `r` first (else `eax`).
    r_first: bool,
}

/// Whether `insns[k]` is the `lock cmpxchg` of such a loop that no branch
/// enters but at its start, and what it is.
fn add_loop(insns: &[Instruction], k: usize, targets: &HashMap<u64, usize>) -> Option<Found> {
    let [lea, mov, cmpxchg, cmp, back, jne] = &insns[k - 2..k + 4] else { return None };
    let r = lea.memory_base();
    let n = lea.op0_register();
    let word = cmpxchg.memory_base();
    let is_r = |reg: Register| reg.is_gpr32() && reg.full_register() == r;
    let delta = lea.memory_displacement32() as i32;
    let same = lea.mnemonic() == Mnemonic::Lea
        && r.is_gpr64()
        && n.is_gpr32()
        && lea.memory_index() == Register::None
        && DELTAS.contains(&delta)
        && mov.mnemonic() == Mnemonic::Mov
        && mov.op0_register() == Register::EAX
        && mov.op1_kind() == OpKind::Register
        && is_r(mov.op1_register())
        && cmpxchg.mnemonic() == Mnemonic::Cmpxchg
        && cmpxchg.has_lock_prefix()
        && cmpxchg.op0_kind() == OpKind::Memory
        && cmpxchg.segment_prefix() == Register::None
        && word.is_gpr64()
        && cmpxchg.memory_index() == Register::None
        && cmpxchg.memory_displacement64() == 0
        && cmpxchg.op1_kind() == OpKind::Register
        && cmpxchg.op1_register() == n
        && ![r, Register::RAX, n.full_register()].contains(&word)
        && n != Register::EAX
        && r != Register::RAX
        && r != n.full_register()
        && cmp.mnemonic() == Mnemonic::Cmp
        && cmp.op0_kind() == OpKind::Register
        && cmp.op1_kind() == OpKind::Register
        && ((is_r(cmp.op0_register()) && cmp.op1_register() == Register::EAX)
            || (cmp.op0_register() == Register::EAX && is_r(cmp.op1_register())))
        && back.mnemonic() == Mnemonic::Mov
        && back.op0_kind() == OpKind::Register
        && is_r(back.op0_register())
        && back.op1_kind() == OpKind::Register
        && back.op1_register() == Register::EAX
        && jne.mnemonic() == Mnemonic::Jne
        && jne.near_branch_target() == lea.ip();
    if !same || targets.keys().any(|&t| t > lea.ip() && t < jne.next_ip()) {
        return None;
    }
    // The load before the loop, with a no-op between them or none.
    let load = match k.checked_sub(3).map(|i| &insns[i]) {
        Some(nop) if nop.mnemonic() == Mnemonic::Nop => k.checked_sub(4).map(|i| &insns[i]),
        other => other,
    };
    let start = load
        .filter(|load| {
            load.mnemonic() == Mnemonic::Mov
                && load.op0_kind() == OpKind::Register
                && is_r(load.op0_register())
                && load.op1_kind() == OpKind::Memory
                && load.segment_prefix() == Register::None
                && load.memory_base() == word
                && load.memory_index() == Register::None
                && load.memory_displacement64() == 0
                && targets.get(&lea.ip()) == Some(&1)
                && !targets.keys().any(|&t| t > load.ip() && t < lea.ip())
        })
        .map(|load| load.ip())
        .or_else(|| {
            // Else the no-ops that pad the loop's head, on the same terms:
            // entered only at the first of them.
            let mut i = k - 2;
            while i > 0 && insns[i - 1].mnemonic() == Mnemonic::Nop {
                i -= 1;
            }
            let first = insns[i].ip();
            (i < k - 2
                && targets.get(&lea.ip()) == Some(&1)
                && !targets.keys().any(|&t| t > first && t < lea.ip()))
            .then_some(first)
        })
        .unwrap_or(lea.ip());
    Some(Found { start, delta, word, r, n, r_first: is_r(cmp.op0_register()) })
}

/// Whether `regs` (full registers) and `flags` are dead at `at` (see
/// [`add_loops`]), looking at `steps` instructions at most on this path
/// and `budget` on all.
#[allow(clippy::too_many_arguments)]
fn dead(
    base: usize,
    layout: &Layout,
    mut at: u64,
    regs: &[Register],
    mut flags: u32,
    steps: u32,
    budget: &mut u32,
    factory: &mut InstructionInfoFactory,
) -> bool {
    let mut regs = regs.to_vec();
    for step in 0..steps {
        if regs.is_empty() && flags == 0 {
            return true;
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        let Some(range) = layout.code.iter().find(|r| (r.start as u64) <= at && at < r.end as u64) else {
            return false;
        };
        // SAFETY: the image's code, by the caller's word.
        let code = unsafe { std::slice::from_raw_parts((base + at as usize) as *const u8, (range.end as u64 - at).min(15) as usize) };
        let ins = Decoder::with_ip(64, code, at, DecoderOptions::NONE).decode();
        if ins.is_invalid() {
            return false;
        }
        let info = factory.info(&ins);
        let reads = |access: OpAccess| {
            matches!(access, OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite)
        };
        if info.used_registers().iter().any(|u| reads(u.access()) && regs.contains(&u.register().full_register()))
            || ins.rflags_read() & flags != 0
        {
            return false;
        }
        for u in info.used_registers() {
            if u.access() == OpAccess::Write && (u.register().is_gpr32() || u.register().is_gpr64()) {
                regs.retain(|&r| r != u.register().full_register());
            }
        }
        flags &= !ins.rflags_modified();
        match ins.flow_control() {
            FlowControl::Next => at = ins.next_ip(),
            FlowControl::UnconditionalBranch if ins.op0_kind() == OpKind::NearBranch64 => at = ins.near_branch_target(),
            FlowControl::ConditionalBranch if ins.op0_kind() == OpKind::NearBranch64 => {
                if !dead(base, layout, ins.near_branch_target(), &regs, flags, steps - step - 1, budget, factory) {
                    return false;
                }
                at = ins.next_ip();
            }
            FlowControl::Call | FlowControl::IndirectCall => {
                // The argument registers left must be dead in the callee.
                let arguments: Vec<Register> = regs.iter().copied().filter(|r| ARGUMENTS.contains(r)).collect();
                if !arguments.is_empty()
                    && (ins.op0_kind() != OpKind::NearBranch64
                        || !dead(base, layout, ins.near_branch_target(), &arguments, 0, steps - step - 1, budget, factory))
                {
                    return false;
                }
                regs.retain(|r| !VOLATILE.contains(r));
                flags = 0;
                at = ins.next_ip();
            }
            FlowControl::Return => return regs.iter().all(|r| VOLATILE.contains(r) && *r != Register::RAX),
            _ => return false,
        }
    }
    regs.is_empty() && flags == 0
}

/// `lock add dword [base], delta`, 7 to 9 bytes.
fn lock_add(base: Register, delta: i32) -> Vec<u8> {
    let mut out = locked(&[0x81], base);
    out.extend(delta.to_le_bytes());
    out
}

/// What `found` leaves, from one locked add: `mov eax, d; lock xadd
/// [word], eax; mov r32, eax; lea n, [rax + d]; cmp` (`r32, eax` or `eax,
/// r32` as the loop's), 19 to 24 bytes.
fn xadd(found: &Found) -> Vec<u8> {
    let (r, n) = (found.r.number() as u8, found.n.number() as u8);
    let mut out = vec![0xB8];
    out.extend(found.delta.to_le_bytes());
    out.extend(locked(&[0x0F, 0xC1], found.word));
    // mov r32, eax (89 /r, eax in the reg field).
    if r >= 8 {
        out.push(0x41);
    }
    out.extend([0x89, 0xC0 | (r & 7)]);
    // lea n, [rax + disp32].
    if n >= 8 {
        out.push(0x44);
    }
    out.extend([0x8D, 0x80 | (n & 7) << 3]);
    out.extend(found.delta.to_le_bytes());
    // cmp r/m32, r32 (39 /r).
    match (found.r_first, r >= 8) {
        (true, true) => out.extend([0x41, 0x39, 0xC0 | (r & 7)]),
        (true, false) => out.extend([0x39, 0xC0 | r]),
        (false, true) => out.extend([0x44, 0x39, 0xC0 | (r & 7) << 3]),
        (false, false) => out.extend([0x39, 0xC0 | r << 3]),
    }
    out
}

/// A lock prefix, `op` and its dword operand `[base]`, `eax` (or /0) in the
/// ModRM byte's reg field.
fn locked(op: &[u8], base: Register) -> Vec<u8> {
    let number = base.number() as u8;
    let mut out = vec![0xF0];
    if number >= 8 {
        out.push(0x41);
    }
    out.extend(op);
    match number & 7 {
        // [rsp] and [r12] take a SIB byte.
        4 => out.extend([0x04, 0x24]),
        // [rbp] and [r13] take a zero 8-bit displacement.
        5 => out.extend([0x45, 0x00]),
        low => out.push(low),
    }
    out
}

/// Fills `out` with the fewest no-ops.
fn nops(out: &mut [u8]) {
    const NOPS: [&[u8]; 9] = [
        &[0x90],
        &[0x66, 0x90],
        &[0x0F, 0x1F, 0x00],
        &[0x0F, 0x1F, 0x40, 0x00],
        &[0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
        &[0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00],
        &[0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
        &[0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00],
    ];
    for chunk in out.chunks_mut(9) {
        chunk.copy_from_slice(NOPS[chunk.len() - 1]);
    }
}
