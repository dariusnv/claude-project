//! The settings menu over the game: a plain list of every option of the
//! settings file and its value, first those whose effect is known, then the
//! title's own that are untested on this host.
//!
//! F10 opens and closes it (View + Menu on a pad). Up and Down move the
//! cursor, Left and Right pick a value for the row it is on, Enter applies
//! every value picked (to the settings file, and to the game at once where
//! the option takes it), Escape closes without applying. The d-pad, A and B
//! do the same on a pad.

use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use larp_game::settings::{Page, When};
use larp_gpu::overlay::{self, Band, Panel, Row, Span, Tone};

use super::{MENU_OPEN, Pick, QUEUED, State, save, state};

/// What a poll's keys and buttons ask of the menu.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const APPLY: u32 = 0x10;
pub const CLOSE: u32 = 0x20;
pub const TOGGLE: u32 = 0x40;

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A held direction acts again after this long, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);

const COLUMNS: u16 = 62;
const VALUE_AT: u16 = 32;
/// Options shown at a time.
const VISIBLE: usize = 20;

#[derive(Default)]
pub(super) struct Menu {
    open: bool,
    /// What the last poll held, and the pads' buttons then.
    held: u32,
    buttons: u32,
    /// What was held when the menu closed: the title gets no input until
    /// all of it is let go.
    letting_go: (u32, u32),
    /// The direction held and when it acts again.
    repeat: Option<(u32, Instant)>,
    /// The option the cursor is on, and the first one shown.
    cursor: usize,
    top: usize,
    /// Values picked and not applied: the option and its value.
    picked: Vec<(usize, Pick)>,
    note: String,
}

/// Whether the menu is open.
pub fn is_open() -> bool {
    MENU_OPEN.load(Ordering::Relaxed)
}

/// The menu's share of a poll of the input: the actions `held`, and the
/// digital `buttons` held on the pads. True if the title is to get no input
/// from this poll.
pub fn input(held: u32, buttons: u32) -> bool {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return false;
    };
    let now = Instant::now();
    let m = &mut s.menu;
    let pressed = held & !m.held;
    (m.held, m.buttons) = (held, buttons);
    if pressed & TOGGLE != 0 && !m.open {
        m.open = true;
        m.note = "Left/Right pick a value, Enter applies, Esc closes".to_owned();
        MENU_OPEN.store(true, Ordering::Relaxed);
        show(s);
        return true;
    }
    if !m.open {
        if m.letting_go.0 & held == 0 && m.letting_go.1 & buttons == 0 {
            m.letting_go = (0, 0);
        }
        return m.letting_go != (0, 0);
    }
    let mut act = pressed;
    match m.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            m.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => m.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            m.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    if act & (TOGGLE | CLOSE) != 0 {
        *m = Menu { letting_go: (held, buttons), held, buttons, cursor: m.cursor, top: m.top, ..Menu::default() };
        MENU_OPEN.store(false, Ordering::Relaxed);
        overlay::hide();
    } else if act != 0 {
        let write = act_on(s, act);
        show(s);
        // The file is written with the state let go: the title's thread
        // takes the state on its next frame to fetch what was applied.
        if let Some((path, text)) = write {
            drop(guard);
            if let Err(e) = save(&path, &text)
                && let Some(s) = state().as_mut()
                && s.menu.open
            {
                s.menu.note.push_str(&format!("; {} not written ({e})", path.display()));
                show(s);
            }
        }
    }
    true
}

/// Acts on each of the menu's keys in `act` (Left and Right on the row the
/// cursor was on); the settings file's path and text to write when values
/// were applied.
fn act_on(s: &mut State, act: u32) -> Option<(PathBuf, String)> {
    let (n, o) = (s.opts.len(), s.menu.cursor);
    if act & (UP | DOWN) != 0 {
        let m = &mut s.menu;
        m.cursor = (o + if act & UP != 0 { n - 1 } else { 1 }) % n;
        m.top = m.top.min(m.cursor).max((m.cursor + 1).saturating_sub(VISIBLE));
    }
    if act & (LEFT | RIGHT) != 0 {
        let opt = &s.opts[o];
        // The default, then the option's choices, around.
        let n = opt.def.choices.len() + 1;
        let now = picked(&s.menu, o).unwrap_or(opt.wanted).map_or(0, |i| i + 1);
        let to = ((if act & LEFT != 0 { now + n - 1 } else { now + 1 }) % n).checked_sub(1);
        let wanted = opt.wanted;
        let m = &mut s.menu;
        m.picked.retain(|p| p.0 != o);
        if to != wanted {
            m.picked.push((o, to));
        }
        m.note.clear();
    }
    if act & APPLY != 0 {
        return apply(s);
    }
    None
}

/// The value picked for option `o` and not applied yet.
fn picked(m: &Menu, o: usize) -> Option<Pick> {
    m.picked.iter().find(|p| p.0 == o).map(|p| p.1)
}

/// Every value picked becomes the file's: given to the title at once or at
/// the next start. Returns the file's path and text for the caller to
/// write.
fn apply(s: &mut State) -> Option<(PathBuf, String)> {
    let picked = std::mem::take(&mut s.menu.picked);
    if picked.is_empty() {
        s.menu.note = "Nothing picked: Left/Right pick a value first".to_owned();
        return None;
    }
    let later = picked.iter().filter(|&&(o, to)| matches!(change(s, o, to), When::Start(_))).count();
    s.menu.note = match (picked.len() - later, later) {
        (now, 0) => format!("Applied {now}"),
        (0, later) => format!("Saved {later} for the next start"),
        (now, later) => format!("Applied {now}, saved {later} for the next start"),
    };
    super::show_above(&s.opts);
    Some((s.path.clone(), s.file.text()))
}

/// The file's value of option `o` becomes `to`, and goes to the title at
/// once where the option takes it; when it takes effect.
fn change(s: &mut State, o: usize, to: Pick) -> When {
    let opt = &mut s.opts[o];
    let def = opt.def;
    opt.wanted = to;
    s.file.set(def.key, to.map_or("default", |i| def.choices[i].text), def.page);
    let when = opt.when(s.live);
    match when {
        When::Now | When::Reset if !def.target.in_block() => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
        }
        When::Now | When::Reset => {
            opt.queued = Some(to);
            QUEUED.store(true, Ordering::Release);
        }
        When::Start(_) => {}
    }
    when
}

fn row(band: Band, spans: Vec<(u16, String, Tone)>) -> Row {
    Row { band, spans: spans.into_iter().map(|(column, text, tone)| Span { column, text, tone }).collect() }
}

fn show(s: &State) {
    let m = &s.menu;
    let page = match s.opts[m.cursor].def.page {
        Page::Picture => "Picture",
        Page::Untested => "Untested: the title's own, effect not known",
    };
    let mut rows = vec![
        row(Band::Plain, vec![(0, "larp settings".into(), Tone::Heading), (COLUMNS - page.len() as u16, page.into(), Tone::Dim)]),
        row(Band::Plain, vec![(0, "-".repeat(COLUMNS.into()), Tone::Dim)]),
    ];
    for (o, opt) in s.opts.iter().enumerate().skip(m.top).take(VISIBLE) {
        let (value, tone) = match picked(m, o) {
            Some(pick) => (opt.text(pick), Tone::Changed),
            None if opt.wanted.is_some() => (opt.text(opt.wanted), Tone::Value),
            None => (opt.text(None), Tone::Dim),
        };
        rows.push(row(
            if o == m.cursor { Band::Selected } else { Band::Plain },
            vec![(0, opt.def.label.into(), Tone::Text), (VALUE_AT, value, tone)],
        ));
    }
    rows.push(row(Band::Plain, vec![(0, m.note.clone(), Tone::Text)]));
    overlay::show(Panel { columns: COLUMNS, rows });
}

