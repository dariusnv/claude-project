// The entries of `by_hash::FIRE_LISTS`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
&[
    // Each walks the fire volumes' linked list in its only loops that are not counted (title
    // build 1.0.2.1): the next node's low 16 bits are compared with 0xFFFF behind the body,
    // and nothing else but the intensity reaching 1 leaves the loop.
    0x2e92491c2ae5472b, // firevbuffer:CS_EntityFireResolve_Scalarized (64 x 1 x 1, a fire tile's 8 x 8 pixels)
    0xf8b9b39e20d59780, // firevbuffer:CS_EntityFireResolve_Vectorized
    0xda903250b26c2b55, // firevbuffer_emissive:CS_EntityFireResolve_Scalarized
    0xe9067a02d77c7de4, // firevbuffer_emissive:CS_EntityFireResolve_Vectorized
    0xff8fe948b132510f, // firevbuffer:CS_EntityFireReduceClassification_Scalarized
    0xe5ac0f572b96838e, // firevbuffer:CS_EntityFireReduceClassification_Vectorized
    0xe99d19aac5b0bcb4, // smh_modify:CS_CalculateFireVolumes (two walks)
]
