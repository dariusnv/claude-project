// The entries of `by_hash::CUBE_ARRAYS`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`).
//
// From PandaChanMan (skuza-oss/vodka #1221, in vodka v0.8.0 599d6c41e, GPL-3.0-or-later). The
// light programs of the point and capsule lamps read the far lamp's light profile with one
// `image_sample_lz` of the 2D array dimension at the offset given: the face of `v_cubeid` plus
// 8 times the profile (`v_mac_f32 ..., 8.0` just before), with the face coordinates of
// `v_cubesc`/`v_cubetc` over `v_cubema`. The view the title binds there is a cube array.
&[
    // PSPointLight, PSCapsuleLight: on surfaces
    (0x55e5_2a40_b5d7_9b20, 0x1600),
    (0xa885_ba5d_98ce_46bf, 0x1720),
    // PSPointLightAtmosphericVolumetric, PSCapsuleLightAtmosphericVolumetric: in mist
    (0x5d43_8990_2b7a_1230, 0x1844),
    (0x84d6_9062_8d0f_4d29, 0x195c),
    // PSPointLightUnderwaterVolumetric, PSCapsuleLightUnderwaterVolumetric
    (0x3418_d12b_aef0_2f3c, 0x08cc),
    (0x9ef4_880c_6edb_2123, 0x0adc),
]
