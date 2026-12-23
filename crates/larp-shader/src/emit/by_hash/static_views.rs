// The entries of `by_hash::STATIC_VIEWS`: data only, read by the code there (which says what an
// entry means); not part of the translator's identity (`crate::sources`): each program's cache
// key takes what applies to it (`crate::emit::rules_for`).
//
// From LMB (its `lower.rs` `partial_srv_cap` and `low_view_plan`), measured there on RTX 50
// cards.
&[
    // The resolve programs, whose views are more than a table holds.
    (0x072f_5fe9_6efd_27e1, StaticViews::Most(2)),
    (0x1c02_f813_1c50_8c75, StaticViews::Most(2)),
    (0x2bf9_1065_944b_cff4, StaticViews::Most(2)),
    (0x3e7e_04c0_3727_b40c, StaticViews::Most(2)),
    (0x7fb2_16a0_c6de_e3a9, StaticViews::Most(2)),
    (0xa4df_980a_1c65_fdbe, StaticViews::Most(2)),
    (0xdf1c_34cb_6d9d_bcfa, StaticViews::Most(2)),
    (0x1e49_47ea_da3d_9ee3, StaticViews::Most(4)),
    (0x231d_2daa_6678_9312, StaticViews::Most(4)),
    (0x3a65_9496_1b92_47e7, StaticViews::Most(4)),
    (0x61d7_c333_3b73_892d, StaticViews::Most(4)),
    (0xd013_0073_bb6f_7a7d, StaticViews::Most(4)),
    (0xdbba_7e08_0e26_ec20, StaticViews::Most(4)),
    (0xa5dc_db5a_b74b_eaeb, StaticViews::Most(7)),
    (0xeb47_e845_b2cb_0eba, StaticViews::Most(8)),
    (0x88f6_e5d9_3449_43be, StaticViews::Most(16)),
    // Pixel programs of mesh pipelines with few draws, past the inputs a pixel program may have.
    (0x3711_fdad_4565_38a1, StaticViews::Most(5)),
    (0x64ea_0f34_28db_6a24, StaticViews::Most(5)),
    (0x2af1_5279_e972_b948, StaticViews::Most(8)),
    (0xd4f7_cbbb_f181_e452, StaticViews::Most(8)),
    // Tile passes that run once a frame, with fewer views than a program needs.
    (0x03c0_1507_703d_7449, StaticViews::Few),
    (0x0b92_2bb7_5dab_88ed, StaticViews::Few),
    (0x42f7_17f1_b4d1_8e94, StaticViews::Few),
    (0x9209_777e_8fac_e9dd, StaticViews::Few),
    (0xb968_8048_2a17_f632, StaticViews::Few),
    (0xcc7b_23cc_0b6a_8eba, StaticViews::Few),
    (0xe24d_ff38_7942_41ab, StaticViews::Few),
    (0x1171_43a2_78e9_a631, StaticViews::FewSrvs(2)),
]
