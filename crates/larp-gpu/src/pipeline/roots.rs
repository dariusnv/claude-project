//! The list of the host pipelines' root signatures, in the order a run
//! first made them, kept on disk beside the pipelines' blobs ([`FILE`]: a
//! tag, then each serialized root signature behind its length).
//!
//! What the driver's shader cache has of a pipeline depends on the root
//! signatures alive when the pipeline is made and the order they were made
//! in, not on the pipeline alone. A run makes the listed ones first, in
//! that order, before its first pipeline (`super::host::cached_root`), and
//! appends each it meets new.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::{ID3D12Device, ID3D12RootSignature};

const FILE: &str = "root-signatures.bin";
const TAG: &[u8; 8] = b"LARPRTS1";

/// The file's writes, one at a time.
static WRITING: Mutex<()> = Mutex::new(());

/// The serialized root signatures listed in `bytes`, in order, and the
/// length of the list's whole records (a kill can leave half of the last).
fn parse(bytes: &[u8]) -> (Vec<&[u8]>, usize) {
    let Some(mut rest) = bytes.strip_prefix(TAG) else {
        return (Vec::new(), 0);
    };
    let (mut list, mut whole) = (Vec::new(), TAG.len());
    while let Some((len, after)) = rest.split_first_chunk::<4>() {
        let Some((root, after)) = after.split_at_checked(u32::from_le_bytes(*len) as usize) else {
            break;
        };
        list.push(root);
        whole += 4 + root.len();
        rest = after;
    }
    (list, whole)
}

/// The list's file at `path`, cut back to its whole records (the tag
/// written to an empty one) and open at its end; none when `has` finds
/// what is to be appended listed already.
fn open_cut(path: &Path, has: impl FnOnce(&[&[u8]]) -> bool) -> std::io::Result<Option<std::fs::File>> {
    let mut file =
        std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let (listed, whole) = parse(&bytes);
    if has(&listed) {
        return Ok(None);
    }
    file.set_len(whole as u64)?;
    file.seek(SeekFrom::Start(whole as u64))?;
    if whole == 0 {
        file.write_all(TAG)?;
    }
    Ok(Some(file))
}

/// The listed root signatures, made with `device` in the list's order
/// (those the device refuses left out), and the file cut back to its whole
/// records. None listed with no pipelines' blobs folder.
pub(super) fn listed(device: &ID3D12Device) -> Vec<(Vec<u8>, ID3D12RootSignature)> {
    let Some(dir) = super::blobs::dir() else {
        return Vec::new();
    };
    let path = dir.join(FILE);
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = std::fs::read(&path).unwrap_or_default();
    let made: Vec<_> = parse(&bytes)
        .0
        .into_iter()
        .filter_map(|root| {
            // SAFETY: a serialized root signature a run wrote whole.
            let again: Option<ID3D12RootSignature> = unsafe { device.CreateRootSignature(0, root) }.ok();
            again.map(|again| (root.to_vec(), again))
        })
        .collect();
    if let Err(e) = open_cut(&path, |_| false) {
        tracing::warn!(error = %e, path = %path.display(), "host root signatures: the list cannot be written");
    }
    made
}

/// Appends the serialized root signature `root` to the list, unless it is
/// listed already.
pub(super) fn append(root: &[u8]) {
    let Some(dir) = super::blobs::dir() else {
        return;
    };
    let _writing = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(e) = append_to(&dir.join(FILE), root) {
        tracing::warn!(error = %e, "host root signatures: the list is not written, the next run makes them in another order");
    }
}

fn append_to(path: &Path, root: &[u8]) -> std::io::Result<()> {
    if let Some(mut file) = open_cut(path, |listed| listed.contains(&root))? {
        let mut record = (root.len() as u32).to_le_bytes().to_vec();
        record.extend_from_slice(root);
        file.write_all(&record)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_keeps_order_once_each_and_drops_a_torn_tail() {
        let dir = std::env::temp_dir().join(format!("larp-roots-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(FILE);
        for root in [&b"one"[..], b"two", b"one", b"three"] {
            append_to(&path, root).unwrap();
        }
        // A kill in the middle of a record.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(b"hal");
        std::fs::write(&path, &bytes).unwrap();
        append_to(&path, b"four").unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let (listed, whole) = parse(&bytes);
        assert_eq!(listed, [&b"one"[..], b"two", b"three", b"four"]);
        assert_eq!(whole, bytes.len());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
