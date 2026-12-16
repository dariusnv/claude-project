// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! One interpolation mode per packed signature row. DXIL packs several elements into one
//! register row and wants every element of a row to carry the same mode; the console's
//! container declares each element's own (PSV0), and they can differ within a row. A row
//! so mixed fails validation, or the creation of a pipeline that uses it.

use std::collections::BTreeSet;

use super::container::SigElement;

/// Whether an element of semantic `kind` is packed into rows with others (arbitrary, and
/// the clip and cull distances and the like, kinds 4 to 7).
pub(crate) fn packs(kind: u8) -> bool {
    matches!(kind, 0 | 4..=7)
}

/// Gives each row of the outputs `elements` that holds two modes one: constant (1) where
/// any element of the row is not a float (component type 9), which cannot be interpolated;
/// else the mode of the row's first column. How many elements changed.
pub(crate) fn one_mode_per_row(elements: &mut [SigElement]) -> usize {
    let rows: BTreeSet<u32> = elements.iter().filter(|e| packs(e.kind)).filter_map(|e| e.row).collect();
    let mut changed = 0;
    for r in rows {
        let in_row = |e: &SigElement| packs(e.kind) && e.row == Some(r);
        let modes: BTreeSet<u8> = elements.iter().filter(|e| in_row(e)).map(|e| e.interp).collect();
        if modes.len() < 2 {
            continue;
        }
        let mode = if elements.iter().any(|e| in_row(e) && e.comp != 9) {
            1
        } else {
            elements.iter().filter(|e| in_row(e)).min_by_key(|e| e.col).map_or(1, |e| e.interp)
        };
        for e in elements.iter_mut().filter(|e| in_row(e) && e.interp != mode) {
            e.interp = mode;
            changed += 1;
        }
    }
    changed
}
