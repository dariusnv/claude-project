// The entries of `by_hash::LOCAL_WAVE_BODY`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // CS_GenerateShadowMasks_HairOnly, CS_GenerateShadowMasks and
    // CS_GenerateShadowMasks_Raytraced (`whole.rs`, `Rule::WaveWide`): the light loop, from
    // the block behind the "no lights in this tile" branch (0x10ac / 0x107c / 0x124c) to the
    // block where the tile's EXEC is restored in front of the bounding-box reductions
    // (0x7048 / 0x7018 / 0x6fb8). From vodka pull request 1850 (skuza-oss/vodka,
    // GPL-3.0-or-later), which measured CS_GenerateShadowMasks_HairOnly at 65.9-71.7 ms a
    // frame before and 0.26 ms after in a hair close-up on an RTX 3080 Ti: every branch of
    // the loop taken by the whole console wave makes each thread walk every path any of the
    // tile's 64 pixels takes.
    //
    // The wave-wide values in the range, of HairOnly (the others' at other offsets):
    // - 0x1138 / 0x1140 and 0x6bc8 / 0x6bd0: two scalars kept in lanes 0 and 1 of v73 across
    //   the loop; each host wave keeps them in its own first two lanes.
    // - `s_bcnt1_i32_b64` of a mask ANDed with EXEC, as "some pixel of the tile" (0x1ba4,
    //   0x69f0) and as "every pixel of the tile" (0x1bd0, and the loop tests at 0x27e4,
    //   0x380c, 0x3fa4, 0x4d94, 0x5da4, 0x653c).
    // - 0x2ef4-0x2f10 and 0x5478-0x5498: "every pixel of the tile got the same value from the
    //   first shadow sample as the first one did" (`v_readlane_b32` of the first lane of
    //   EXEC, `v_cmp_eq_f32`, `s_bcnt1_i32_b64` of the lanes that differ), which skips the
    //   filtered samples for the whole tile.
    // With the range local the tile is two tiles of 8 x 4 pixels for these: where the two
    // halves of a tile answer differently (the edge of a shadow through one half only), the
    // half that is all alike takes its first sample unfiltered where the console filters it.
    (0x0a5ecfee6b79e13b, 0x10b0, 0x7048), // CS_GenerateShadowMasks_HairOnly
    (0xbc76_c37f_9fa3_672b, 0x1080, 0x7018), // CS_GenerateShadowMasks
    (0x12b0_005a_30bc_18a9, 0x1250, 0x6fb8), // CS_GenerateShadowMasks_Raytraced
]
