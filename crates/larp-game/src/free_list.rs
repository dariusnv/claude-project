// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! The free-block lists of the title's 16-bit range allocator, walked the
//! way the title's two fit searches walk them but with an end: at most as
//! many steps as the pool has nodes.
//!
//! The title's own walks stop only at a block large enough or at the list's
//! end node, which they compare as a signed 16-bit value. A cycle, a link
//! outside the array or an end node past 0x7FFF makes them spin for good
//! (the title's watchdog then stops the game). `hooks::RangeAllocator`
//! closes the race that is known to break the lists; this catches a list
//! broken any other way before the title walks it.

/// Bytes of one node: four 16-bit links, then (at `SIZE_AT`) its size.
pub const NODE_BYTES: usize = 20;
pub const SIZE_AT: usize = 0xC;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Node {
    pub links: [u16; 4],
    pub size: u32,
}

impl Node {
    const FREE_NEXT: usize = 2;
    const FREE_PREVIOUS: usize = 3;
}

/// Which of the title's two searches: the first fit from the list's head, or
/// from its end node backwards.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Direction {
    FromHead,
    FromTail,
}

/// How a walk would go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Walk {
    /// As the title expects: at a block that fits, or at the end with none.
    Ends(Option<u16>),
    /// Node `from` links to `link`, which is no node of the array.
    Outside { from: u16, link: u16 },
    /// No fit and no end after as many steps as there are nodes.
    Endless { steps: u32, last: u16 },
    /// A fit whose own links leave the array: the title would unlink it
    /// through them.
    Broken { node: u16, link: u16 },
}

/// Walks the free list of a pool of `count` nodes for a block of `size`,
/// reading nodes with `node`.
pub fn walk(
    head: u16,
    sentinel: u16,
    count: u32,
    size: u32,
    direction: Direction,
    node: impl Fn(u16) -> Node,
) -> Walk {
    let (start, end, along) = match direction {
        Direction::FromHead => (head, sentinel, Node::FREE_NEXT),
        Direction::FromTail => (sentinel, head, Node::FREE_PREVIOUS),
    };
    let inside = |i: u16| u32::from(i) < count;
    if !inside(start) {
        return Walk::Outside {
            from: start,
            link: start,
        };
    }
    let mut at = node(start).links[along];
    if at == end {
        return Walk::Ends(None);
    }
    let mut from = start;
    for _ in 0..count {
        if !inside(at) {
            return Walk::Outside { from, link: at };
        }
        let n = node(at);
        if n.size >= size {
            return match n.links.iter().find(|&&l| l > 0x7FFF || !inside(l)) {
                Some(&link) => Walk::Broken { node: at, link },
                None => Walk::Ends(Some(at)),
            };
        }
        let next = n.links[along];
        // The title's comparison: the link sign-extended against the end
        // zero-extended, so an end past 0x7FFF is never seen.
        if i32::from(next as i16) == i32::from(end) {
            return Walk::Ends(None);
        }
        (from, at) = (at, next);
    }
    Walk::Endless {
        steps: count,
        last: at,
    }
}
