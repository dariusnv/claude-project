//! libdeflate's whole-buffer zlib decompression (libdeflate 1.27, Eric Biggers, MIT), built from `libdeflate/`
//! by `build.rs`, behind a small safe type: one decompressor per thread. From gimzzy/GimzzyLarp@d9fd3b1
//! (`crates/larp-deflate`).

use std::ffi::c_void;
use std::mem::MaybeUninit;

unsafe extern "C" {
    fn libdeflate_alloc_decompressor() -> *mut c_void;
    fn libdeflate_free_decompressor(d: *mut c_void);
    fn libdeflate_zlib_decompress_ex(
        d: *mut c_void,
        input: *const c_void,
        in_nbytes: usize,
        out: *mut c_void,
        out_nbytes_avail: usize,
        actual_in_nbytes_ret: *mut usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> i32;
}

/// What a decompression ended with (`enum libdeflate_result`): 1 bad data, 2 short output (not given when the
/// actual size is asked for), 3 insufficient space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub i32);

/// A decompressor (a few KB of tables); not shared between threads.
pub struct Decompressor(*mut c_void);

impl Decompressor {
    pub fn new() -> Option<Decompressor> {
        // SAFETY: a plain call; null when out of memory.
        let d = unsafe { libdeflate_alloc_decompressor() };
        (!d.is_null()).then_some(Decompressor(d))
    }

    /// Decompresses the zlib stream at the start of `input` into `out`: the bytes written (the stream may be
    /// shorter than `out`; bytes after the stream in `input` are left alone). Its Adler-32 is checked.
    pub fn zlib(&mut self, input: &[u8], out: &mut [u8]) -> Result<usize, Error> {
        // SAFETY: MaybeUninit<u8> has u8's layout, and the decoder only writes bytes, so `out` stays initialized.
        let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), out.len()) };
        self.zlib_uninit(input, out)
    }

    /// [`Self::zlib`] into storage that need not be initialized: only an `Ok(n)` says the first `n` bytes are
    /// written (a failed decode may have written part of `out`).
    pub fn zlib_uninit(&mut self, input: &[u8], out: &mut [MaybeUninit<u8>]) -> Result<usize, Error> {
        let (mut used, mut written) = (0usize, 0usize);
        // SAFETY: a live decompressor; the input and output hold what is passed, and libdeflate reads nothing
        // of the output before it writes it.
        let r = unsafe {
            libdeflate_zlib_decompress_ex(
                self.0,
                input.as_ptr().cast(),
                input.len(),
                out.as_mut_ptr().cast(),
                out.len(),
                &mut used,
                &mut written,
            )
        };
        if r == 0 { Ok(written) } else { Err(Error(r)) }
    }
}

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: the decompressor this owns.
        unsafe { libdeflate_free_decompressor(self.0) };
    }
}
