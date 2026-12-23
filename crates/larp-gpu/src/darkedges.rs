//! The title's dark screen edges, never drawn: in its final picture's
//! programs a gradient from each of the four edges (three colours, where
//! each ends, and how far the exposure moves them) that the picture is
//! multiplied by, and a tint of the picture by a round falloff.
//!
//! Both come from constants, so the programs run as they are and read a
//! copy of that constant view in which these rows make every factor 1
//! (`draw.rs` `State::stage_lists`): the gradient's colours 1, its places,
//! exposure weights, blends and floor 0, and the tint 1. The rest of the
//! view, the grading and the falloff's own rows among it, are the title's:
//! the falloff's weight also blends a texture into the picture, which stays.
//!
//! The luminance grid of the title's local exposure
//! (`CS_ComputeLuminanceBilateralGrid_fd055897`) multiplies the picture it
//! measures by the same gradient. It has to be 1 there too: a grid measured
//! under a gradient the picture does not have shows its tiles.

/// The root table whose constant view the programs below read these rows from.
pub(crate) const SLOT: u8 = 1;

/// The rows of one program's constant view.
pub(crate) struct Edges {
    /// The view's entry in its table.
    pub(crate) entry: u32,
    /// Byte offsets in the view, ascending, and what the program reads there.
    pub(crate) rows: &'static [(usize, &'static [f32])],
}

const TINT: &[f32] = &[1.0, 1.0, 1.0];

/// 0x290 to 0x324 of the composite programs' view.
#[rustfmt::skip]
const GRADIENT: &[f32] = &[
    // The vertical gradient: the colours at the top, the middle and the
    // bottom, each with a place on the screen behind it.
    1.0, 1.0, 1.0, 0.0,
    1.0, 1.0, 1.0, 0.0,
    1.0, 1.0, 1.0, 0.0,
    // Its places' scale and its exposure weights, the last in the next row.
    0.0, 0.0, 0.0, 0.0,
    // The horizontal gradient: left, middle and right, a place before the
    // last two.
    0.0, 1.0, 1.0, 1.0,
    0.0, 1.0, 1.0, 1.0,
    0.0, 1.0, 1.0, 1.0,
    // Its places, its exposure weights, and both gradients' blends to the
    // middle colour.
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    // The least either gradient gives.
    0.0,
];

/// `PS_Composite` and its variants (`_97148495`).
const COMPOSITE: Edges = Edges { entry: 0x540 / 32, rows: &[(0x260, TINT), (0x290, GRADIENT)] };
/// The four composites with a smaller table, which do not read the tint.
const SMALL_120: Edges = Edges { entry: 0x120 / 32, rows: &[(0x290, GRADIENT)] };
const SMALL_140: Edges = Edges { entry: 0x140 / 32, rows: &[(0x290, GRADIENT)] };
/// The luminance grid: a view of its own, the same rows from 0x50 on.
const GRID: Edges = Edges { entry: 0x80 / 32, rows: &[(0x50, GRADIENT)] };

/// The rows of the program of this hash, if it draws the edges.
pub(crate) fn of(hash: &str) -> Option<&'static Edges> {
    Some(match hash {
        "04162eaed327d750" | "0d516ef9c316e80e" | "21da915f3071c7a5" | "31d25b75128c30a0" | "5970ee6dbc47ec61"
        | "6318f669e4f17d65" | "7a5b7c591df68abf" | "7c649c422f6208e4" | "7e423c68e6346a24" | "be9c4e3519c1360a"
        | "bfd618d6a92d6fbd" | "edc1d860ca8cdb6f" => &COMPOSITE,
        "2ec90dde3a54bd61" | "82d44f765c54eb89" => &SMALL_120,
        "1965252b040ab7a1" | "6866a329e6c04b06" => &SMALL_140,
        "fd46520032208bed" => &GRID,
        _ => return None,
    })
}
