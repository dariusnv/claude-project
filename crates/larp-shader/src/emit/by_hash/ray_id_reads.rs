// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

&[
    // A ray-tracing program that reads the ray's ID at 0x5cc and, far below, ten per-ray
    // textures: each of the ten counts only where the ID has bit 29 clear, as the program's
    // other reads test it (0x5f8). The ray budget sets it where it leaves a ray out, and an
    // ID of all ones (no ray) has it too.
    (
        0x9a33_a94e_2820_9a2f,
        RayIdReads {
            id_read: 0x5cc,
            no_ray: 1 << 29,
            reads: &[
                0x12244, 0x12294, 0x122d0, 0x12314, 0x1236c, 0x1246c, 0x124bc, 0x124f8, 0x1253c,
                0x12594,
            ],
        },
    ),
]
