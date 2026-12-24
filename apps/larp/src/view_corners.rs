//! The far corners of the title's view, solved in double precision.
//!
//! The title unprojects a screen point to the near and far plane
//! (`CORNER`) by inverting its view, projection and viewport in single
//! precision. The far plane is about 10,000 units away, and the far point
//! moves by hundreds of units from one frame to the next with the camera
//! still, as the jitter changes the last bits. The area the title keeps in
//! full detail is made from those corners at the eight calls in `CALLS`,
//! so small things near the player could be left out for a frame. Here the
//! title's function runs as it was, then the far point is solved again.
//!
//! The fault, the sites and the method are Coroq's
//! (`hooks/near_detail.rs`, c8852c36).

use std::sync::atomic::{AtomicUsize, Ordering};

/// `(view, x, y, near, far)`: the screen point at depth 0 and at depth 1,
/// in the world.
const CORNER: usize = 0x55C_A220;
const CALLS: [usize; 8] = [0xA1_C6C9, 0xA1_C6E6, 0xA1_C703, 0xA1_C720, 0xA1_C8AB, 0xA1_C8CD, 0xA1_C8EF, 0xA1_C914];

/// The matrices in the view (row vectors): world to camera, projection,
/// viewport.
const CAMERA: usize = 0x40;
const PROJECTION: usize = 0x80;
const VIEWPORT: usize = 0x200;

type Corner = extern "system" fn(*const u8, f32, f32, *mut [f32; 4], *mut [f32; 4]);
type Matrix = [[f64; 4]; 4];

static TITLE: AtomicUsize = AtomicUsize::new(0);

fn times(a: &Matrix, b: &Matrix) -> Matrix {
    a.map(|row| std::array::from_fn(|c| (0..4).map(|k| row[k] * b[k][c]).sum()))
}

/// The point `p` with `p * m = screen`, divided by its w. `None` where `m`
/// has no inverse or the point is not finite.
fn unproject(m: &Matrix, screen: [f64; 4]) -> Option<[f32; 4]> {
    let mut rows: [[f64; 5]; 4] = std::array::from_fn(|r| [m[0][r], m[1][r], m[2][r], m[3][r], screen[r]]);
    for k in 0..4 {
        let pivot = (k..4).max_by(|&a, &b| rows[a][k].abs().total_cmp(&rows[b][k].abs()))?;
        rows.swap(k, pivot);
        let lead = rows[k];
        if lead[k] == 0.0 {
            return None;
        }
        for (r, row) in rows.iter_mut().enumerate() {
            if r != k {
                let share = row[k] / lead[k];
                row.iter_mut().zip(lead).for_each(|(v, l)| *v -= share * l);
            }
        }
    }
    let w = rows[3][4] / rows[3][3];
    let point: [f32; 4] = std::array::from_fn(|r| (rows[r][4] / rows[r][r] / w) as f32);
    point.iter().all(|v| v.is_finite()).then_some(point)
}

/// In place of the title's function at `CALLS`.
extern "system" fn corner(view: *const u8, x: f32, y: f32, near: *mut [f32; 4], far: *mut [f32; 4]) {
    // SAFETY: the title's function, stored before a call was aimed here,
    // with its own arguments; the view holds the three matrices it reads.
    unsafe {
        let title: Corner = std::mem::transmute(TITLE.load(Ordering::Relaxed));
        title(view, x, y, near, far);
        let matrix =
            |at: usize| view.add(at).cast::<[[f32; 4]; 4]>().read_unaligned().map(|row| row.map(f64::from));
        let to_screen = times(&times(&matrix(CAMERA), &matrix(PROJECTION)), &matrix(VIEWPORT));
        if let Some(point) = unproject(&to_screen, [f64::from(x), f64::from(y), 1.0, 1.0]) {
            far.write_unaligned(point);
        }
    }
}

/// Aims the title's eight calls at [`corner`]. Call before the title runs.
pub fn install(blake3_hex: &str, base: usize) {
    if !blake3_hex.eq_ignore_ascii_case(crate::title_patches::BUILD) {
        return;
    }
    TITLE.store(base + CORNER, Ordering::Relaxed);
    for at in CALLS {
        let to = ((CORNER - at - 5) as u32).to_le_bytes();
        // SAFETY: a direct call of the build's code (compared before the
        // write) to a function of `corner`'s signature; no title code runs
        // yet.
        let _ = unsafe {
            larp_loader::call_site(base + at, &[0xE8, to[0], to[1], to[2], to[3]], corner as *const () as usize)
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera as in the city: the far corner lies where the lens puts it,
    /// and stays there while the jitter changes.
    #[test]
    fn far_corner_holds_still_under_jitter() {
        let (sin, cos) = 0.7f64.sin_cos();
        let axes = [[cos, sin, 0.0], [0.0, 0.0, 1.0], [sin, -cos, 0.0]];
        let eye = [-3805.5, -6096.5, 2592.5];
        let mut camera: Matrix = std::array::from_fn(|r| std::array::from_fn(|c| if r < 3 && c < 3 { axes[c][r] } else { 0.0 }));
        for c in 0..3 {
            camera[3][c] = -(0..3).map(|k| eye[k] * axes[c][k]).sum::<f64>();
        }
        camera[3][3] = 1.0;
        let viewport = [[1280.0, 0.0, 0.0, 0.0], [0.0, -720.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1280.0, 720.0, 0.0, 1.0]];
        let single = |m: Matrix| m.map(|row| row.map(|v| f64::from(v as f32)));
        let far = |jitter: f64| {
            let projection =
                [[1.21875, 0.0, 0.0, 0.0], [0.0, 2.166667, 0.0, 0.0], [jitter, jitter, -1.000005, -1.0], [0.0, 0.0, -0.05000025, 0.0]];
            unproject(&times(&times(&single(camera), &single(projection)), &viewport), [0.0, 0.0, 1.0, 1.0]).unwrap()
        };
        let still = far(0.0);
        let depth = f64::from(-0.05000025f32) / (1.0 + f64::from(-1.000005f32));
        let distance = (0..3).map(|k| (f64::from(still[k]) - eye[k]).powi(2)).sum::<f64>().sqrt();
        let expected = depth.abs() * (1.0 + 1.21875f64.powi(-2) + 2.166667f64.powi(-2)).sqrt();
        assert!((distance - expected).abs() < 0.1, "{distance} and not {expected}");
        let moved = far(1e-6);
        assert!((0..3).all(|k| (moved[k] - still[k]).abs() < 0.1), "{moved:?} and not {still:?}");
    }
}
