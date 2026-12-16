// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Refused reads of placed textures, tried again. A placed texture whose
//! upload memory was refused, or whose pages were not all there at the
//! read, showed zeros until a later event at its address or its release:
//! black or blank while the object stayed in view (Kelvaroq met it on
//! vehicles). Such a read leaves a ticket at the texture's address
//! ([`finished`]). While a draw still reads the texture ([`drawn`]) and,
//! for missing pages, once they are all there, its upload is queued again,
//! one texture a frame and each at most every [`INTERVAL`] frames
//! ([`schedule`]). A read that ends whole takes the ticket away, as does
//! the entry's end.
//!
//! With no ticket, a read's end, a draw and a drain each cost one load of
//! [`COUNT`].

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;

use super::{BUFFER, Hosted, Late, Pending as Queued, Registry, View, address, send_late, with_queue, with_registry};

/// Tickets held at most: past it the one least lately drawn goes.
const CAPACITY: usize = 256;
/// Frames between two tries of one texture.
const INTERVAL: u64 = 8;

/// Why a read left its texture without all its bytes ([`Late::refused`]).
pub(super) const UPLOAD: u8 = 1;
pub(super) const PAGES: u8 = 2;

/// Tickets held, and how many in each bucket of addresses: what a draw
/// asks before it takes the registry's lock.
static COUNT: AtomicUsize = AtomicUsize::new(0);
static WATCH: [AtomicU16; 2048] = [const { AtomicU16::new(0) }; 2048];

fn bucket(at: u64) -> &'static AtomicU16 {
    &WATCH[((at >> 8) ^ (at >> 16) ^ (at >> 24)) as usize % WATCH.len()]
}

struct Ticket {
    /// The entry's texture when the read was refused (never read through:
    /// compared with the entry's).
    hosted: *const Hosted,
    cause: u8,
    /// The frame from which it may be tried again.
    next: u64,
    /// The last frame a draw read it.
    drawn: Option<u64>,
}

/// The tickets, by the texture's address (a part of the registry).
#[derive(Default)]
pub(super) struct Tickets(BTreeMap<u64, Ticket>);
// SAFETY: the pointer is only compared.
unsafe impl Send for Tickets {}

impl Tickets {
    /// The ticket at `at`, if any, is no more.
    pub(super) fn forget(&mut self, at: u64) {
        if !self.0.is_empty() && self.0.remove(&at).is_some() {
            bucket(at).fetch_sub(1, Relaxed);
            COUNT.fetch_sub(1, Relaxed);
        }
    }

    fn register(&mut self, at: u64, hosted: *const Hosted, cause: u8, now: u64) {
        if self.0.len() >= CAPACITY
            && !self.0.contains_key(&at)
            && let Some((&old, _)) = self.0.iter().min_by_key(|(_, t)| (t.drawn, t.next))
        {
            self.forget(old);
        }
        let drawn = self.0.get(&at).and_then(|t| t.drawn);
        if self.0.insert(at, Ticket { hosted, cause, next: now.saturating_add(INTERVAL), drawn }).is_none() {
            bucket(at).fetch_add(1, Relaxed);
            COUNT.fetch_add(1, Relaxed);
        }
    }
}

/// `late`'s read has ended, at a drain: `whole`, with every byte of the
/// texture in upload memory, or refused (`late.refused`).
pub(super) fn finished(late: &Late, whole: bool) {
    let cause = if whole { 0 } else { late.refused.load(Relaxed) };
    if cause == 0 && (COUNT.load(Relaxed) == 0 || bucket(late.address).load(Relaxed) == 0) {
        return;
    }
    let now = crate::frame::current();
    with_registry(|r| {
        let its = r.entries.get(&late.address).is_some_and(|e| Arc::ptr_eq(&e.hosted, &late.hosted));
        if !its {
            return;
        }
        if cause == 0 {
            r.retries.forget(late.address);
        } else {
            r.retries.register(late.address, Arc::as_ptr(&late.hosted), cause, now);
        }
    });
}

/// A draw reads `view`: a ticket of the texture it shows is still wanted.
pub(crate) fn drawn(view: &View) {
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    let View::Placed(false, resource, desc) = view else { return };
    let at = address(desc);
    if resource[0] == BUFFER || at == 0 || bucket(at).load(Relaxed) == 0 {
        return;
    }
    let now = crate::frame::current();
    with_registry(|r: &mut Registry| {
        if let Some(t) = r.retries.0.get_mut(&at)
            && let Some(e) = r.entries.get(&at)
            && std::ptr::eq(t.hosted, Arc::as_ptr(&e.hosted))
            && e.key == crate::resource::placed_desc_key(resource)
        {
            t.drawn = Some(now);
        }
    });
}

/// Once a frame, at a drain: the ticket longest due, of a texture a draw
/// read in this frame or the last, has its upload queued again if its bytes
/// can be read now.
pub(super) fn schedule() {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    if COUNT.load(Relaxed) == 0 {
        return;
    }
    let now = crate::frame::current();
    if NEXT.fetch_max(now.saturating_add(1), Relaxed) > now {
        return;
    }
    let due = with_registry(|r| {
        let (&at, t) = r
            .retries
            .0
            .iter_mut()
            .filter(|(_, t)| t.next <= now && t.drawn.is_some_and(|f| f.saturating_add(1) >= now))
            .min_by_key(|(_, t)| t.next)?;
        t.next = now.saturating_add(INTERVAL);
        let e = r.entries.get(&at)?;
        std::ptr::eq(t.hosted, Arc::as_ptr(&e.hosted)).then(|| (at, t.cause, e.hosted.clone(), e.shape.clone()))
    });
    let Some((at, cause, hosted, shape)) = due else { return };
    // Memory a texture object has now is that object's, and its events'.
    // (Asked with no lock of the registry held.)
    if crate::resource::object_at(at).is_some() {
        return;
    }
    if cause == PAGES && !crate::texture::committed(at as *const u8, shape.size) {
        return;
    }
    with_registry(|r| {
        // (The entry as it stands now: an event or a release since has its
        // own upload, or none.)
        if !r.entries.get(&at).is_some_and(|e| Arc::ptr_eq(&e.hosted, &hosted)) {
            return;
        }
        let late = Late::new(hosted, shape, at);
        with_queue(|q| q.enqueue(Queued { late: late.clone(), address: at }));
        send_late(&late);
    });
}
