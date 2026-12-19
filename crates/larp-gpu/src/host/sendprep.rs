//! Group-wise submission pipelining (`sendprep`): splits a large title
//! submission's command lists at safe closed prefix boundaries so each group
//! goes to the host GPU queue as soon as it is prepared while the CPU prepares
//! the next group in parallel.
//!
//! A cut between `lists[..j]` and `lists[j..]` is taken only when the suffix
//! cannot invalidate or depend on the prefix's preparation:
//! - No `Step::Run` (arbitrary title memory write) in the suffix;
//! - No title buffer copy (`Step::Copy`) in the suffix overlapping any range
//!   read by the prefix;
//! - No read in the suffix overlapping any write (GPU write, readback, or
//!   in-flight card copy) produced by the prefix (with same-copy refreshes
//!   distinguished via `touches_other`).

use crate::object::This;

/// Number of target groups for a large submission (2 groups -> single cut at 50%
/// weight, balancing CPU/GPU overlap against per-group `heap_scatter` overhead).
const PARTS: usize = 2;
/// Minimum total submission weight before splitting is worthwhile.
const MIN_WEIGHT: u64 = 96;
/// Maximum failed cut checks before sending the remainder as one group.
const MAX_TRIES: usize = 4;

const K_REFRESH: u8 = 0;
const K_COPY: u8 = 1;
const K_FILL: u8 = 2;
const K_HOST: u8 = 3;

#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere (`Step::Run`).
    run: bool,
    /// What its steps read: `(copy_ptr for Refresh/Exact else 0, from, to, kind)`.
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: `(owner_copy_ptr else 0, from, to)`.
    writes: Vec<(usize, usize, usize)>,
    /// Title memory ranges its buffer copies write: `(from, to)`.
    title_writes: Vec<(usize, usize)>,
}

/// `s` made the summary of `hosts` (its lists emptied first, their room
/// kept).
fn summarize<'a>(
    s: &mut Summary,
    hosts: impl IntoIterator<Item = &'a super::HostList>,
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
) {
    use super::Step;
    s.weight = 0;
    s.run = false;
    s.reads.clear();
    s.writes.clear();
    s.title_writes.clear();
    for h in hosts {
        let d = h.deferred();
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_COPY));
                    s.reads.push((0, dst, dst + len, K_COPY));
                    s.title_writes.push((dst, dst + len));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src + len) || super::touches(w, dst, dst + len))
                    {
                        s.writes.push((0, dst, dst + len));
                    }
                }
                &Step::Fill(_, src, len) => {
                    s.weight += (len >> 16) as u64;
                    s.reads.push((0, src, src + len, K_FILL));
                }
                &Step::HostRead(src, len, _) => s.reads.push((0, src, src + len, K_HOST)),
                Step::Refresh(copy, address, len) | Step::Exact(copy, address, len) => {
                    let (from, to) = (*address, *address + *len);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, from, to, K_REFRESH));
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            s.writes.push((o, a.max(from), b.min(to)));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, *address, *address + *len));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        for &(_, at, [row, rows, pitch]) in d.backs.iter() {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                s.writes.push((0, at, at.saturating_add(span)));
            }
        }
    }
}

#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
}

impl Prefix {
    /// `sums` joined in. Their reads only if `reads`: they are checked
    /// against later title writes alone ([`is_cut_safe`]), so once no later
    /// summary has one they are not joined (a submission with many
    /// refreshes has thousands).
    fn take(&mut self, sums: &[Summary], reads: bool) {
        super::join_ranges(&mut self.written, sums.iter().flat_map(|s| s.writes.iter().map(|&(_, a, b)| (a, b))));
        super::join_copy_ranges(&mut self.by_copy, sums.iter().flat_map(|s| s.writes.iter().copied()));
        if !reads {
            return;
        }
        super::join_ranges(&mut self.read, sums.iter().flat_map(|s| s.reads.iter().map(|&(_, a, b, _)| (a, b))));
    }
}

/// Returns `true` if `rest`, which has no `Step::Run`, is closed against `p`
/// (safe to cut before `rest`).
fn is_cut_safe(p: &Prefix, rest: &[Summary]) -> bool {
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return false;
    }
    if p.written.is_empty() {
        return true;
    }
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            let hit = match kind {
                K_REFRESH => super::touches_other(&p.written, &p.by_copy, copy, a, b),
                _ => super::touches(&p.written, a, b),
            };
            if hit {
                return false;
            }
        }
    }
    true
}

/// Whether the weight [`summary`] gives the host lists of `lists` reaches
/// [`MIN_WEIGHT`]: the same sum, stopped as soon as it does.
fn reaches_min_weight(lists: &[This]) -> bool {
    use super::Step;
    let mut weight = 0u64;
    for h in lists.iter().flat_map(|&l| crate::list::host_lists_of(l)) {
        let d = h.deferred();
        weight += 1 + d.copies.len() as u64;
        if weight >= MIN_WEIGHT {
            return true;
        }
        for step in &d.copies {
            if let &Step::Copy(_, _, len) | &Step::Fill(_, _, len) = step {
                weight += (len >> 16) as u64;
                if weight >= MIN_WEIGHT {
                    return true;
                }
            }
        }
    }
    false
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums`.
fn plan_bounds(sums: &[Summary]) -> Vec<usize> {
    let n = sums.len();
    if n < 2 {
        return vec![0, n];
    }
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let targets: [u64; PARTS - 1] = [total >> 1];
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    // (the summaries before `taken` are in `prefix`)
    let mut taken = 0;
    let last_run = sums.iter().rposition(|s| s.run);
    let last_title_write = sums.iter().rposition(|s| !s.title_writes.is_empty());
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        if weight < targets[t] {
            continue;
        }
        let safe = !last_run.is_some_and(|r| r >= j) && {
            prefix.take(&sums[taken..j], last_title_write.is_some_and(|w| w >= j));
            taken = j;
            is_cut_safe(&prefix, &sums[j..])
        };
        if safe {
            bounds.push(j);
            while t < targets.len() && weight >= targets[t] {
                t += 1;
            }
            if t >= targets.len() {
                break;
            }
        } else {
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    bounds
}

/// Splits `lists` into safe closed groups when worthwhile and sends each group
/// through `Host::execute_late` as soon as it is prepared. Splits only while
/// the target host queue has nothing in flight: with work already in flight the
/// card is not idle waiting for the first draws, so splitting would only
/// multiply the per-submit cost. The first group goes behind the flights
/// `after` names (`Host::execute_late`), and the others behind it on the same
/// host queue: whether one went to the card (the lists have a host list).
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize, after: [u64; 2]) -> bool {
    let n = lists.len();
    // Whether the submission names a list twice: by a scan for a few lists,
    // by a sorted copy for many (up to hundreds a submission).
    let dup = if n <= 32 {
        (1..n).any(|i| !lists[i].is_null() && lists[..i].contains(&lists[i]))
    } else {
        let mut named: Vec<This> = lists.iter().copied().filter(|l| !l.is_null()).collect();
        named.sort_unstable();
        named.windows(2).any(|pair| pair[0] == pair[1])
    };
    if n < 2 || dup || host.has_flights(queue, 0) || !reaches_min_weight(lists) {
        let (taken, order) = crate::list::detach(lists, !dup);
        let sent = !order.is_empty();
        host.execute_late(taken, order, queue, after);
        return sent;
    }
    // The flights' written ranges as they are now and the lists' summaries,
    // in this thread's lists kept from call to call (not new ones, and three
    // new lists of ranges per list, at every call).
    type Scratch = (Vec<(usize, usize)>, Vec<(usize, usize, usize)>, Vec<Summary>);
    thread_local! {
        static SCRATCH: std::cell::RefCell<Scratch> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    let (mut written, mut by_copy, mut sums) = SCRATCH.take();
    {
        let line = super::line();
        written.extend_from_slice(&line.written);
        by_copy.extend_from_slice(&line.by_copy);
    }
    if sums.len() < n {
        sums.resize_with(n, Summary::default);
    }
    for (&l, s) in lists.iter().zip(&mut sums) {
        summarize(s, crate::list::host_lists_of(l), Some((&written, &by_copy)));
    }
    written.clear();
    by_copy.clear();
    let bounds = plan_bounds(&sums[..n]);
    // The summaries' room kept up to [`super::KEEP_BYTES`] in all.
    let kept: usize = sums.capacity() * size_of::<Summary>()
        + sums
            .iter()
            .map(|s| {
                s.reads.capacity() * size_of::<(usize, usize, usize, u8)>()
                    + s.writes.capacity() * size_of::<(usize, usize, usize)>()
                    + s.title_writes.capacity() * size_of::<(usize, usize)>()
            })
            .sum::<usize>();
    if kept > super::KEEP_BYTES {
        sums = Vec::new();
    }
    SCRATCH.set((written, by_copy, sums));
    // (A group has a host list: its weight counts them, and a cut is made
    // only behind some.)
    for (i, pair) in bounds.windows(2).enumerate() {
        let (taken, order) = crate::list::detach(&lists[pair[0]..pair[1]], !dup);
        host.execute_late(taken, order, queue, if i == 0 { after } else { [0; 2] });
    }
    true
}

