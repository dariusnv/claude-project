// Copyright (C) 2026 the experiment contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! F11: the shown picture as a PNG in `screenshots\` beside `bin\`, without the layer's panels.
//! An HDR10 picture is mapped to an ordinary one, so it looks right on any screen and in any app.
//! The present copies the back buffer on the card; a later present that finds the copy done hands
//! it to a thread, which writes the file.
//!
//! The way from the HDR10 words to a PNG is after larp-nerr's `hdrshot.rs` and `capture.rs` (GPL).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Whether F11 was held at the last poll.
static HELD: AtomicBool = AtomicBool::new(false);
/// F11 was pressed and no present has copied its picture yet.
static ASKED: AtomicBool = AtomicBool::new(false);
/// A copy is on its way: [`COPY`] holds it.
static WAITING: AtomicBool = AtomicBool::new(false);
static COPY: Mutex<Option<(u64, Copied)>> = Mutex::new(None);

/// A picture the card copies, or has copied, into memory we read.
pub(crate) struct Copied {
    buffer: ID3D12Resource,
    format: DXGI_FORMAT,
    hdr: bool,
    width: usize,
    height: usize,
    pitch: usize,
}

/// F11 is `held` or not at a poll of the keyboard: a press asks for a picture.
pub fn key(held: bool) {
    if !HELD.swap(held, Relaxed) && held {
        ASKED.store(true, Relaxed);
    }
}

/// Whether the present is to copy its picture ([`copy`]).
pub(crate) fn asked() -> bool {
    ASKED.load(Relaxed) && !WAITING.load(Relaxed)
}

/// Records the copy of `back`, which is in `COPY_SOURCE`.
pub(crate) fn copy(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Option<Copied> {
    ASKED.store(false, Relaxed);
    // Four bytes a pixel, the formats [`rgb`] reads.
    if !matches!(format, DXGI_FORMAT_R10G10B10A2_UNORM | DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_B8G8R8A8_UNORM) {
        crate::overlay::note("Screenshot not saved: unknown picture format".into());
        return None;
    }
    let pitch = (width * 4).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    let buffer = host.read_back_buffer(u64::from(pitch) * u64::from(height))?;
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: borrowed for the call below, not released.
        pResource: unsafe { std::mem::transmute_copy(&buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: width, Height: height, Depth: 1, RowPitch: pitch },
            },
        },
    };
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(back) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: an open list of ours; both resources outlive its run (`COPY` keeps the buffer, the
    // swap chain is settled before it lets go of a back buffer).
    unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
    Some(Copied {
        buffer,
        format,
        hdr: crate::hdr::active(),
        width: width as usize,
        height: height as usize,
        pitch: pitch as usize,
    })
}

/// The list with the copy was sent as submission `flown`.
pub(crate) fn sent(copied: Copied, flown: u64) {
    *COPY.lock().unwrap_or_else(|e| e.into_inner()) = Some((flown, copied));
    WAITING.store(true, Relaxed);
}

/// Hands a copy whose submission is among the `finished` to a thread that writes it.
pub(crate) fn land(finished: u64) {
    if !WAITING.load(Relaxed) {
        return;
    }
    let copied = COPY.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(flown, _)| *flown <= finished);
    let Some((_, copied)) = copied else { return };
    WAITING.store(false, Relaxed);
    std::thread::spawn(move || {
        crate::overlay::note(match save(&copied) {
            Ok(path) => format!("Screenshot saved: screenshots\\{}", path.file_name().unwrap_or_default().display()),
            Err(e) => format!("Screenshot not saved: {e}"),
        });
    });
}

fn save(copied: &Copied) -> anyhow::Result<PathBuf> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a live read-back buffer whose copy has run, `pitch * height` bytes.
    let rgb = unsafe {
        copied.buffer.Map(0, None, Some(&mut data))?;
        let rgb = rgb(copied, std::slice::from_raw_parts(data.cast(), copied.pitch * copied.height));
        copied.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        rgb
    };
    let exe = std::env::current_exe()?;
    let folder = exe.parent().and_then(Path::parent).unwrap_or(Path::new(".")).join("screenshots");
    std::fs::create_dir_all(&folder)?;
    // SAFETY: a plain query.
    let t = unsafe {
        let mut t = std::mem::zeroed();
        windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t);
        t
    };
    let path = folder.join(format!(
        "larp {:04}-{:02}-{:02} {:02}-{:02}-{:02}.{:03}.png",
        t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond, t.wMilliseconds
    ));
    std::fs::write(&path, png(copied.width, copied.height, &rgb))?;
    Ok(path)
}

/// The picture's rows as 8-bit RGB.
fn rgb(copied: &Copied, bytes: &[u8]) -> Vec<u8> {
    let nits: Vec<f32> = (0..1024).map(|code| crate::hdr::pq_nits(code as f32 / 1023.0)).collect();
    let mut out = Vec::with_capacity(copied.width * copied.height * 3);
    for row in bytes.chunks_exact(copied.pitch) {
        for texel in row[..copied.width * 4].chunks_exact(4) {
            let word = u32::from_le_bytes([texel[0], texel[1], texel[2], texel[3]]);
            let ten = [word & 0x3ff, word >> 10 & 0x3ff, word >> 20 & 0x3ff];
            out.extend(match copied.format {
                DXGI_FORMAT_R10G10B10A2_UNORM if copied.hdr => crate::hdr::to_sdr(ten.map(|code| nits[code as usize])),
                DXGI_FORMAT_R10G10B10A2_UNORM => ten.map(|code| ((code * 255 + 511) / 1023) as u8),
                DXGI_FORMAT_B8G8R8A8_UNORM => [texel[2], texel[1], texel[0]],
                _ => [texel[0], texel[1], texel[2]],
            });
        }
    }
    out
}

fn png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    // Each row is stored as its difference to the row above (filter 2), which packs better.
    let row = width * 3;
    let mut raw = Vec::with_capacity((row + 1) * height);
    for y in 0..height {
        raw.push(2);
        let this = &rgb[y * row..][..row];
        match y.checked_sub(1) {
            Some(above) => raw.extend(this.iter().zip(&rgb[above * row..][..row]).map(|(a, b)| a.wrapping_sub(*b))),
            None => raw.extend_from_slice(this),
        }
    }
    let mut packed = vec![0; zlib_rs::compress_bound(raw.len())];
    let (packed, _) = zlib_rs::compress_slice(&mut packed, &raw, zlib_rs::DeflateConfig::new(6));
    let mut header = [(width as u32).to_be_bytes(), (height as u32).to_be_bytes()].concat();
    header.extend([8, 2, 0, 0, 0]);
    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    for (kind, body) in [(b"IHDR", &header[..]), (b"IDAT", &*packed), (b"IEND", Default::default())] {
        png.extend((body.len() as u32).to_be_bytes());
        let from = png.len();
        png.extend(kind);
        png.extend(body);
        let sum = png[from..].iter().fold(!0u32, |sum, &byte| {
            (0..8).fold(sum ^ u32::from(byte), |s, _| if s & 1 != 0 { s >> 1 ^ 0xedb8_8320 } else { s >> 1 })
        });
        png.extend((!sum).to_be_bytes());
    }
    png
}
