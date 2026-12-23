//! The pad's four motors, set as the title asks. `Windows.Gaming.Input`
//! drives them: XInput has no trigger motors. While Windows has no pad there,
//! or more than one, so that nothing says which is the title's, XInput sets
//! the two grip motors. Only one of the two holds levels at a time.

use std::sync::Mutex;

use windows::Gaming::Input::{Gamepad, GamepadVibration};
use windows::Win32::System::Com::{COINIT_MULTITHREADED, CoInitializeEx};

use super::{PADS, host, lock};

/// Low frequency (left grip), high frequency (right grip), left and right
/// trigger.
pub(super) type Levels = [u16; 4];

static MOTORS: Mutex<Motors> = Mutex::new(Motors { set: [[0; 4]; PADS], windows: false, xinput: false, stopped: false });

struct Motors {
    /// Per slot the levels set last. They hold until the next.
    set: [Levels; PADS],
    /// `Windows.Gaming.Input` was given levels.
    windows: bool,
    /// XInput holds levels.
    xinput: bool,
    /// The process is ending: the motors stay at rest.
    stopped: bool,
}

/// Readies the rumble thread. Windows lists its pads some time after it is
/// first asked for them, so it is asked here, before the first rumble.
pub(super) fn start() {
    // SAFETY: the rumble thread is ours and lives as long as the process.
    let _ = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
    let _ = only_pad();
}

/// Sets the motors of the pad in `slot` if `levels` are not what they have.
/// The calls can block: the rumble thread makes them.
pub(super) fn set(slot: usize, levels: Levels) {
    let mut motors = lock(&MOTORS);
    if motors.stopped || motors.set[slot] == levels {
        return;
    }
    motors.set[slot] = levels;
    if let Some(pad) = only_pad() {
        if std::mem::take(&mut motors.xinput) {
            host::rumble(slot, 0, 0);
        }
        if vibrate(&pad, levels) {
            motors.windows = true;
            return;
        }
    }
    let [low, high, ..] = levels;
    host::rumble(slot, low, high);
    motors.xinput = true;
}

/// Stops the motors for good, when the process ends.
pub(super) fn stop() {
    let mut motors = lock(&MOTORS);
    if std::mem::replace(&mut motors.stopped, true) {
        return;
    }
    if motors.windows
        && let Some(pad) = only_pad()
    {
        vibrate(&pad, [0; 4]);
    }
    host::stop_xinput_rumble();
}

/// The pad Windows has, when it has one.
fn only_pad() -> Option<Gamepad> {
    let pads = Gamepad::Gamepads().ok()?;
    (pads.Size().ok()? == 1).then(|| pads.GetAt(0).ok())?
}

fn vibrate(pad: &Gamepad, levels: Levels) -> bool {
    let [low, high, left, right] = levels.map(|level| f64::from(level) / f64::from(u16::MAX));
    pad.SetVibration(GamepadVibration { LeftMotor: low, RightMotor: high, LeftTrigger: left, RightTrigger: right })
        .is_ok()
}
