// The entries of `by_hash::LDS_BYTES`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // The reflections' temporal resolves, whose cache of reflection texels `by_hash::CODE`
    // widens from 8 to 16 entries a column (the layout and the reason: with the rules there).
    // LDS[0] is the group's flag or mask, the colours are at 260 + 12 * entry and the positions
    // at 3332 + 4 * entry, for entries 0..255: 4,356 bytes, in the 512-byte steps of a header.
    // Both headers allocate 1,536 (the 8 x 8 entries end at byte 1028).
    // 71883e40620a567a, CS_TemporalResolve2_Opaque_FrameStatistics
    (8512, 0x425f_4f8e_ab8c_7578, 4608),
    // 34992f2b65a789a5, TemporalResolve1_Alpha
    (9728, 0x4a91_3b36_d8c4_f41d, 4608),
    // 0ffd3b911e35e7d0, CS_TemporalResolve1_Opaque_FrameStatistics
    (8512, 0x7e3c_ed6b_269c_dc97, 4608),
    // 6547aeeef562cc81, CS_TemporalResolve1_Opaque (no LDS[0] word: colours from 256)
    (7168, 0x1b47_fc62_14f0_1eab, 4608),
    // cdaa46da629ca631, CS_TemporalResolve1_Water (no LDS[0] word: colours from 256)
    (6272, 0x9182_a516_b505_e2ab, 4608),
]
