// The entries of `by_hash::NO_DOF`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`), and only with the depth of field off.
//
// The programs that need a pixel's circle of confusion work it out inline and end with a clamp
// to 23 pixels, `v_med3_f32 coc, x, low, 23.0` (three dwords, the literal last), `low` being
// -23.0 (an earlier `s_mov_b32 low, -23.0`) or 0 where one side only is wanted. Found by that
// shape (skuza-oss/vodka's `emit/postfx.rs` `dof_clamps`) in every pixel and compute program of
// the title's 19,083 containers its pipelines are created with: these twelve, all of them
// depth-of-field programs by name. Each entry: the length and the FNV-1a of the program's code
// as stored, and the byte offsets of its clamps.
&[
    (1920, 0x6271_9571_cce2_0a3d, &[0x0320, 0x0520]), // CS_TileClassificationDownsample8x8, 317f9d22d946ff2e
    (1920, 0xe78d_36f3_6163_d2c2, &[0x0320, 0x0520]), // CS_DOF2TileClassificationDownsample8x8, 291822a279c07067
    (1920, 0x1be1_db24_ca52_8265, &[0x0358, 0x0418]), // CS_Composite, 8bdf68156179f2a0
    (3968, 0xfd7c_22f9_bcf4_7182, &[0x03b0]), // CS_SceneColorTemporalResolveDOFAware, 83d6b67393c1aa6d
    (4160, 0xf934_e33b_137c_11cc, &[0x03b8]), // CS_SceneColorTemporalResolveWithLumaDOFAware, 857144d087e8dbcb
    (4160, 0x8e9a_37d4_b4eb_e0ef, &[0x03b0]), // CS_SceneColorTemporalResolveDualOutputDOFAware, c89f7bd38af4f529
    (4352, 0x08b1_f959_69ef_d6ee, &[0x03b8]), // CS_SceneColorTemporalResolveDualOutputWithLumaDOFAware, b2b1ea29bc3987db
    (1152, 0x8d2b_a078_709e_197d, &[0x03a0]), // PS_DownsampleColorAndCoC, f987c56098b9faff
    (960, 0xbe47_f59f_dfad_4600, &[0x02f8]), // PS_CopyColorAndCoC, 4786c6423491f17d
    (896, 0x90a1_779c_69f3_8800, &[0x0238, 0x0264, 0x0274, 0x0290]), // PS_ClassificationTileDownsampleHorizontal, 1dca253e4b0cc674
    (1856, 0xf209_82a0_780d_04f9, &[0x02f0, 0x03b8]), // PS_Composite, fc1d3a0b71275bae
    (1792, 0x8c74_87a9_9ca5_af8d, &[0x02d8, 0x03a0]), // PS_CompositeIndirectDrawBlend, 456f02b52910aabc
]
