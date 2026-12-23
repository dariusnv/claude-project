// The entries of `by_hash::UNBIASED_SAMPLES`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`).
//
// From skuza-oss/vodka 1951ae2 and 31f7b40 (GPL-3.0-or-later), which replace the whole program.
&[
    // PS_TexturedDeferred (62941270): the four-layer ground material that draws the concrete road of
    // the bridge decks. The samples are the four layers' normal maps (three channels each, sampler
    // entry 75 of the table at s16). Colour, masks and the tiled detail array keep the bias. The
    // load at 0x5f1c is the frame's constants, entry 55 of the table at s8: the render width is the
    // last dword of row 124, the output width that of row 125.
    (0xd4f7_cbbb_f181_e452, UnbiasedSamples { samples: &[0x45b4, 0x4c0c, 0x5258, 0x58ac], constants: 0x5f1c, widths: [1996, 2012] }),
]
