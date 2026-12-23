// The R32_UINT tile list at table 0 + 0x780 holds packed coordinates and
// flags. Classifiers, raster and ray passes and spatial filters share it.
&[
    // Tiled shadow writers
    0x804b342cb4b9d1e9, 0x65de113e23fa4fdd, 0x466ec41d3f9d24c0, 0x56f3bf2d9388e5a7,
    0x31d703207b51549a, 0x240cb516c1af0bc3, 0x1d44a723bdebbf27, 0xb4b0427232707598,
    0xabd7a22106898c66, 0xab5455fc6abb804f, 0xd7db57731ada919b, 0xce79e9eba7ae0348,
    0xfa0bd10a35bfef3c, 0x922e1d0ee1e19a85, 0xbe6ce5d849d51127, 0xf133e35efed2a48a,
    0x20b78ee12ecdb57d, 0x191ecaed66eea3b1,
    // Classification, scheduling and clears
    0x9991e29feaa26e3e, 0x67353810417f6c19, 0x4e9b58cc637d9272, 0xeae3498e6553afa8,
    0xb8f3f7979d6bbc50, 0x7b2c3c1db2298f44, 0x0c028454b58543f0, 0x1580e5a72e54fcdf,
    0xeab96ed5d1684967,
    // Spatial filters
    0x3e55d5ea47dbcfb1, 0x58eaf4a171102e0a,
    // Distant tracers
    0xa1b20bc47e3c9597, 0xe8c962358d862e3f, 0x17829ac71aab4e8d, 0xafeea48bbb9913ad,
    // HQ and temporal HQ tracers
    0x1250dc0656b3c091, 0x221925bf9ed4e06e, 0x22f3f0f74693bff9, 0x534b3645dd344ab2,
    0x693d1d787d4a22eb, 0x7ec122fc9eedf367, 0x813783478ebb80e6, 0xa41f0b553a07e79d,
    0xfb515ca95d694c18, 0xffd9788ba9fec033,
]
