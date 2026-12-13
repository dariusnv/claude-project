// The entries of `by_hash::NO_VIGNETTE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each program's
// cache key takes what applies to it (`crate::emit::rules_for`), and only with the vignette off.
//
// The thirteen composite pixel programs (PS_Composite, its DM, NMB, Noise and MaskedLUTs
// variants, and PS_LateComposite) end with the title's radial vignette, applied after the
// local exposure behind one guard: `s_buffer_load_dwordx4 s[d:d+3]` of the constants at 0x220,
// `s_waitcnt`, `s_cmp_eq_u32 s[d+3], 0`, then `s_cbranch_scc1 +83` (0xbf85_0053), the skip the
// title itself takes with a strength of 0. Each entry: the length and the FNV-1a of the
// program's code as stored, and the byte offset of that branch.
&[
    (5888, 0x87a3_6d85_8d6f_0e95, 0x1208), // PS_Composite, 7c649c422f6208e4
    (5888, 0x92cc_9787_45d9_ff21, 0x1210), // PS_CompositeDM, bfd618d6a92d6fbd
    (5952, 0xd615_4469_48ff_59d1, 0x1250), // PS_CompositeNMB, 6318f669e4f17d65
    (5952, 0x5d31_187e_e21e_0397, 0x1268), // PS_CompositeNMBDM, 04162eaed327d750
    (7296, 0x647f_88fb_e0eb_82e7, 0x1280), // PS_CompositeNoise, 21da915f3071c7a5
    (7360, 0x33ee_0c14_5610_ff30, 0x12b8), // PS_CompositeNoiseDM, 0d516ef9c316e80e
    (7360, 0x832f_8a4f_aac4_f4bf, 0x12c8), // PS_CompositeNMBNoise, 5970ee6dbc47ec61
    (7424, 0xdb43_9906_ab2e_fc9e, 0x1308), // PS_CompositeNMBNoiseDM, edc1d860ca8cdb6f
    (8768, 0x4948_6e8e_ead0_229b, 0x1858), // PS_CompositeMaskedLUTs, be9c4e3519c1360a
    (8832, 0x39bc_c800_033a_8770, 0x1890), // PS_CompositeDMMaskedLUTs, 7e423c68e6346a24
    (8832, 0x4d6c_466f_1806_0f0a, 0x18a0), // PS_CompositeNMBMaskedLUTs, 31d25b75128c30a0
    (8896, 0x6946_e105_aa2f_10b3, 0x18e0), // PS_CompositeNMBDMMaskedLUTs, 7a5b7c591df68abf
    (1920, 0x4944_f6f2_af4f_0c8e, 0x0084), // PS_LateComposite, 5b9ee9555f84d178
]
