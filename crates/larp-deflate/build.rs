//! Builds libdeflate's decompression (Eric Biggers, MIT; `libdeflate/COPYING`) from `libdeflate/`, the
//! upstream v1.27 files unchanged: the DEFLATE and zlib decompressors, Adler-32, its utilities and its processors'
//! feature detection (the fast paths are chosen at run time, so one binary suits every processor). No
//! compression, no gzip, no CRC-32.

fn main() {
    println!("cargo:rerun-if-changed=libdeflate");
    cc::Build::new()
        .include("libdeflate")
        // Its atomics (`stdatomic.h`) need C11: `/std:c11` under MSVC.
        .std("c11")
        .files([
            "libdeflate/lib/utils.c",
            "libdeflate/lib/x86/cpu_features.c",
            "libdeflate/lib/arm/cpu_features.c",
            "libdeflate/lib/deflate_decompress.c",
            "libdeflate/lib/zlib_decompress.c",
            "libdeflate/lib/adler32.c",
        ])
        .warnings(false)
        .opt_level(2)
        .compile("larp_deflate");
}
