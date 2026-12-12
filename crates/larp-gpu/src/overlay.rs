//! Panels of text the layer draws over the frame it presents: the settings
//! menu (`larp_hle::settings`) in the top left corner and the pipelines'
//! progress (`crate::pipeline`) in the middle of the top, each shown and
//! hidden on its own.
//! Drawn on the host side, at the output size, after the title's frame is
//! copied into the swap chain's buffer.
//!
//! A panel is opaque. It is drawn into pixels on the processor once per
//! change of its content, into an upload buffer of its own, by a drawing
//! thread of its own, and each present while it shows copies the last
//! buffer drawn into the back buffer (`CopyTextureRegion`): a changed panel
//! shows from the present after its drawing is done. With none shown, the
//! present reads one flag and nothing else is done; nothing runs on the
//! recording threads.

mod font;

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The colour of a span of text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Heading,
    Text,
    Dim,
    /// A value as it stands.
    Value,
    /// A value picked and not applied yet.
    Changed,
}

/// What a row is, which sets its height and its background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Band {
    Plain,
    /// The row the cursor is on.
    Selected,
    /// A thin bar across the row, `thick` pixels high before scaling, a
    /// pixel below the row's top: a dim track and the parts laid on it from
    /// the left (each's length in 65,535ths of the track, and its colour).
    /// The row is three pixels higher than the bar. Its spans are not drawn.
    Meter { parts: Vec<(u16, [u8; 3])>, thick: u8 },
}

/// Text at a column of the panel's grid.
#[derive(Debug, Clone, PartialEq)]
pub struct Span {
    pub column: u16,
    pub text: String,
    pub tone: Tone,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub band: Band,
    pub spans: Vec<Span>,
}

/// A panel: rows of spans on a grid `columns` characters wide (what is
/// past the edge is cut).
#[derive(Debug, Clone, PartialEq)]
pub struct Panel {
    pub columns: u16,
    pub rows: Vec<Row>,
}

/// A place a panel is drawn at, each with a panel of its own: the top left
/// corner of the output (the menu's, [`show`]) and the middle of its top
/// ([`show_at_top`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Place {
    Corner = 0,
    Top = 1,
}

const PLACES: [Place; 2] = [Place::Corner, Place::Top];

/// A place's panel: whether it shows, and the panel with its number (one
/// more at each show, over all places).
struct Slot {
    shown: AtomicBool,
    panel: Mutex<Option<(u64, Panel)>>,
}

static SLOTS: [Slot; 2] = [const { Slot { shown: AtomicBool::new(false), panel: Mutex::new(None) } }; 2];
/// Whether any panel shows: the one thing the present reads while none does.
static SHOWN: AtomicBool = AtomicBool::new(false);
/// Held while a place's flag and [`SHOWN`] change together, so that one
/// place hiding does not clear [`SHOWN`] while the other is being shown.
static CHANGING: Mutex<()> = Mutex::new(());
static NUMBER: AtomicU64 = AtomicU64::new(0);

fn put(place: Place, panel: Panel) {
    let slot = &SLOTS[place as usize];
    let number = NUMBER.fetch_add(1, Ordering::Relaxed) + 1;
    *slot.panel.lock().unwrap_or_else(|e| e.into_inner()) = Some((number, panel));
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    slot.shown.store(true, Ordering::Release);
    SHOWN.store(true, Ordering::Release);
}

fn take_away(place: Place) {
    let _changing = CHANGING.lock().unwrap_or_else(|e| e.into_inner());
    SLOTS[place as usize].shown.store(false, Ordering::Release);
    SHOWN.store(SLOTS.iter().any(|s| s.shown.load(Ordering::Acquire)), Ordering::Release);
}

/// Shows `panel` in the top left corner from the next present on, in place
/// of the one shown there.
pub fn show(panel: Panel) {
    put(Place::Corner, panel);
}

/// Shows no panel in the corner from the next present on.
pub fn hide() {
    take_away(Place::Corner);
}

/// Shows `panel` in the middle of the top from the next present on, in
/// place of the one shown there.
pub(crate) fn show_at_top(panel: Panel) {
    put(Place::Top, panel);
}

/// Shows no panel at the top from the next present on.
pub(crate) fn hide_top() {
    take_away(Place::Top);
}

/// Whether a panel is to be drawn.
pub(crate) fn shown() -> bool {
    SHOWN.load(Ordering::Acquire)
}

/// A cell of the grid before scaling: the smoothed glyph (10 x 18) and a
/// pixel of space on either side and below it.
const CELL_W: u32 = 12;
const GLYPH_H: u32 = 18;
/// Before scaling: a row's height, and the space around the rows and
/// between the panel's sides and its text.
const ROW_H: u32 = 22;
const MARGIN: u32 = 12;

const BACKGROUND: [u8; 3] = [16, 18, 24];
const SELECTED_BAND: [u8; 3] = [36, 54, 86];
const TRACK: [u8; 3] = [46, 54, 70];

fn tone(tone: Tone) -> [u8; 3] {
    match tone {
        Tone::Heading => [238, 241, 246],
        Tone::Text => [214, 220, 230],
        Tone::Dim => [128, 138, 152],
        Tone::Value => [132, 204, 148],
        Tone::Changed => [240, 120, 110],
    }
}

fn row_height(band: &Band) -> u32 {
    match band {
        Band::Meter { thick, .. } => u32::from(*thick) + 3,
        Band::Plain | Band::Selected => ROW_H,
    }
}

/// The panel's size in pixels before scaling.
fn size(panel: &Panel) -> (u32, u32) {
    let width = 2 * MARGIN + u32::from(panel.columns) * CELL_W;
    let height = 2 * MARGIN + panel.rows.iter().map(|r| row_height(&r.band)).sum::<u32>();
    (width, height)
}

/// A panel drawn: `width` x `height` pixels, RGB, rows top to bottom.
pub(crate) struct Picture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<[u8; 3]>,
}

/// Draws `panel` at `scale` pixels of the picture for one before scaling
/// (it need not be whole). An edge is its place before scaling times the
/// scale, rounded to a pixel. A glyph's pixels are laid over the picture by
/// how much of each of the picture's they cover, so text keeps its shape at
/// a scale that is not whole; at a whole scale every pixel is covered wholly
/// or not at all.
fn raster(panel: &Panel, scale: f32) -> Picture {
    let (w, h) = size(panel);
    let px = |v: u32| (v as f32 * scale).round() as u32;
    let (width, height) = (px(w).max(1), px(h).max(1));
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    let mut fill = |x0: u32, y0: u32, x1: u32, y1: u32, colour: [u8; 3]| {
        let (x0, x1) = (x0.min(width), x1.min(width));
        for y in y0..y1.min(height) {
            let row = (y * width) as usize;
            if x0 < x1 {
                pixels[row + x0 as usize..row + x1 as usize].fill(colour);
            }
        }
    };
    let mut y = MARGIN;
    // Text, drawn once the bands are down: column, top before scaling, text,
    // colour.
    let mut texts: Vec<(u32, u32, &str, [u8; 3])> = Vec::new();
    for row in &panel.rows {
        let rh = row_height(&row.band);
        match &row.band {
            Band::Meter { parts, thick } => {
                let (left, right) = (px(MARGIN), px(w - MARGIN));
                let (top, bottom) = (px(y + 1), px(y + 1 + u32::from(*thick)));
                let bottom = bottom.max(top + 1);
                fill(left, top, right, bottom, TRACK);
                let along = |at: u64| left + (at * u64::from(right - left) / u64::from(u16::MAX)) as u32;
                let mut at = 0u64;
                for &(len, colour) in parts {
                    let next = (at + u64::from(len)).min(u64::from(u16::MAX));
                    fill(along(at), top, along(next), bottom, colour);
                    at = next;
                }
                y += rh;
                continue;
            }
            Band::Selected => fill(px(MARGIN / 2), px(y), width - px(MARGIN / 2), px(y + rh), SELECTED_BAND),
            Band::Plain => {}
        }
        // Glyphs sit in the middle of their row.
        let first = y + rh.saturating_sub(GLYPH_H) / 2;
        for span in &row.spans {
            texts.push((u32::from(span.column), first, span.text.as_str(), tone(span.tone)));
        }
        y += rh;
    }
    for (column, top, text, colour) in texts {
        for (col, c) in (column..u32::from(panel.columns)).zip(text.chars()) {
            if c == ' ' {
                continue;
            }
            let glyph = font::glyph(c);
            let left = MARGIN + col * CELL_W + 1;
            // The picture's pixels for one of the glyph's.
            let k = scale;
            let (x0, y0) = (px(left), px(top));
            let x1 = px(left + glyph[0].len() as u32).min(width);
            let y1 = px(top + GLYPH_H).min(height);
            for y in y0..y1 {
                let (v0, v1) = ((y - y0) as f32 / k, (y + 1 - y0) as f32 / k);
                for x in x0..x1 {
                    let (u0, u1) = ((x - x0) as f32 / k, (x + 1 - x0) as f32 / k);
                    let mut cover = 0.0f32;
                    for gy in (v0 as usize)..glyph.len().min(v1.ceil() as usize) {
                        let tall = v1.min(gy as f32 + 1.0) - v0.max(gy as f32);
                        for gx in (u0 as usize)..glyph[gy].len().min(u1.ceil() as usize) {
                            if glyph[gy][gx] {
                                cover += tall * (u1.min(gx as f32 + 1.0) - u0.max(gx as f32));
                            }
                        }
                    }
                    let cover = (cover / ((u1 - u0) * (v1 - v0))).clamp(0.0, 1.0);
                    if cover > 0.0 {
                        let at = (y * width + x) as usize;
                        let under = pixels[at];
                        pixels[at] = std::array::from_fn(|n| {
                            (f32::from(under[n]) + (f32::from(colour[n]) - f32::from(under[n])) * cover).round() as u8
                        });
                    }
                }
            }
        }
    }
    Picture { width, height, pixels }
}

/// How a back buffer's texel is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Texel {
    Rgba8,
    /// Four half floats; the colours are made linear.
    Rgba16f,
}

impl Texel {
    pub(crate) fn bytes(self) -> usize {
        if self == Texel::Rgba16f { 8 } else { 4 }
    }
}

/// An f32 in [0, 1] as an IEEE half (normal values and zero only).
fn half(v: f32) -> u16 {
    if v <= 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    if exp <= 0 {
        return 0;
    }
    ((exp as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
}

/// Writes `picture` into `to`, rows `pitch` bytes apart, as `texel`s.
/// The colours are display values: stored as they are in the eight-bit
/// format (which the title's frame fills with display values), made linear
/// for the float one.
///
/// # Safety
/// `to` must be writable for `pitch * picture.height` bytes, and `pitch`
/// at least `picture.width * texel.bytes()`.
pub(crate) unsafe fn encode(picture: &Picture, texel: Texel, to: *mut u8, pitch: usize) {
    let linear = |v: u8| {
        let c = f32::from(v) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    };
    // Every byte's half for the float format, made once; opaque alpha.
    let halves: [u16; 256] =
        if texel == Texel::Rgba16f { std::array::from_fn(|v| half(linear(v as u8))) } else { [0; 256] };
    let opaque = half(1.0);
    for y in 0..picture.height as usize {
        let row = &picture.pixels[y * picture.width as usize..(y + 1) * picture.width as usize];
        // SAFETY: inside the caller's rows.
        let out = unsafe { to.add(y * pitch) };
        for (x, &[r, g, b]) in row.iter().enumerate() {
            // SAFETY: as above; `x` is below the width.
            unsafe {
                match texel {
                    Texel::Rgba8 => out
                        .add(4 * x)
                        .cast::<[u8; 4]>()
                        .write_unaligned([r, g, b, 255]),
                    Texel::Rgba16f => {
                        let v = [halves[usize::from(r)], halves[usize::from(g)], halves[usize::from(b)], opaque];
                        out.add(8 * x).cast::<[u16; 4]>().write_unaligned(v);
                    }
                }
            }
        }
    }
}

pub(crate) use copy::record;

/// The copy of the drawn panel into the back buffer (D3D12).
mod copy {
    use std::sync::{Mutex, OnceLock, mpsc};

    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    use super::{PLACES, Panel, Place, SLOTS, Texel, encode, raster, size};

    /// A place's drawn panel: an upload buffer laid out as a texture of the
    /// back buffer's format, for one output, and the number of the panel in
    /// it. A changed panel is drawn into a new buffer; the one before is
    /// retired as it is replaced (`crate::host::retire`), so it lives on
    /// with the lists that copied from it.
    struct Drawn {
        output: (u32, u32, i32),
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        /// How far the picture stands in from the output's edges.
        inset: u32,
        /// The number of the panel the drawing thread was sent last, 0 for none.
        drawing: u64,
    }

    /// A changed panel for the drawing thread: `place`'s, at `scale`, for
    /// `output`.
    struct Job {
        place: Place,
        number: u64,
        panel: Panel,
        scale: f32,
        texel: Texel,
        output: (u32, u32, i32),
    }

    /// A panel the drawing thread drew, until a present takes it: as
    /// [`Drawn`]'s, `None` where no upload buffer was had.
    struct Ready {
        output: (u32, u32, i32),
        buffer: Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
        number: u64,
        inset: u32,
    }

    static READY: [Mutex<Option<Ready>>; 2] = [const { Mutex::new(None) }; 2];

    /// Draws `job`'s panel into a new upload buffer.
    fn draw(host: &crate::host::Host, job: Job) -> Ready {
        let picture = raster(&job.panel, job.scale);
        let inset = (INSET as f32 * job.scale).round() as u32;
        let pitch = (picture.width as u64 * job.texel.bytes() as u64)
            .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
        let buffer = host.upload_buffer(pitch * u64::from(picture.height)).map(|(resource, data)| {
            let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: DXGI_FORMAT(job.output.2),
                    Width: picture.width,
                    Height: picture.height,
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            };
            // SAFETY: the new buffer, mapped, is `pitch` bytes a row for the
            // picture's rows, and nothing reads it yet.
            unsafe { encode(&picture, job.texel, data, pitch as usize) };
            (resource, footprint)
        });
        Ready { output: job.output, buffer, number: job.number, inset }
    }

    /// Hands `job` to the drawing thread, started at the first; drawn here
    /// where there is none.
    fn send(host: &crate::host::Host, job: Job) {
        static DRAWING: OnceLock<Option<mpsc::Sender<Job>>> = OnceLock::new();
        let drawing = DRAWING.get_or_init(|| {
            let (send, jobs) = mpsc::channel::<Job>();
            let work = move || {
                for job in jobs {
                    let Some(host) = crate::host::host() else { continue };
                    let place = job.place as usize;
                    let ready = draw(host, job);
                    // One drawn before and not taken is let go after the lock.
                    let _before = READY[place].lock().unwrap_or_else(|e| e.into_inner()).replace(ready);
                }
            };
            std::thread::Builder::new().name("larp-overlay".into()).spawn(work).ok().map(|_| send)
        });
        let job = match drawing {
            Some(send) => match send.send(job) {
                Ok(()) => return,
                Err(e) => e.0,
            },
            None => job,
        };
        let place = job.place as usize;
        let ready = draw(host, job);
        let _before = READY[place].lock().unwrap_or_else(|e| e.into_inner()).replace(ready);
    }

    /// Between a panel and the output's edges, before scaling.
    const INSET: u32 = 16;

    /// The scale a panel is drawn at: the monitor's scale for text (its DPI
    /// over 96) times how much the picture is stretched into the window, so
    /// that the panel is as large on the screen as the system's setting asks
    /// of text, times `at_96_dpi`. In eighths, so that the panel's edges fall
    /// the same from one drawing to the next.
    fn scale(back_height: u32, at_96_dpi: f32) -> f32 {
        let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, back_height));
        let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
        ((dpi as f32 / 96.0 * at_96_dpi * stretch * 8.0).round() / 8.0).clamp(0.5, 4.0)
    }

    static DRAWN: [Mutex<Option<Drawn>>; 2] = [const { Mutex::new(None) }; 2];

    fn texel(format: DXGI_FORMAT) -> Option<Texel> {
        Some(match format {
            DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
            DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
            _ => return None,
        })
    }

    /// Records into `list` the copies of the panels shown into `back` (in
    /// the copy-destination state, `width` x `height` of `format`), sending
    /// a changed panel to be drawn and taking one drawn.
    pub(crate) fn record(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        width: u32,
        height: u32,
    ) {
        let Some(texel) = texel(format) else { return };
        for &place in &PLACES {
            if SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire) {
                record_one(host, list, back, format, texel, width, height, place);
            }
        }
    }

    /// [`record`] for the panel at `place`.
    #[allow(clippy::too_many_arguments)]
    fn record_one(
        host: &crate::host::Host,
        list: &ID3D12GraphicsCommandList,
        back: &ID3D12Resource,
        format: DXGI_FORMAT,
        texel: Texel,
        width: u32,
        height: u32,
        place: Place,
    ) {
        let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
        let output = (width, height, format.0);
        if drawn.as_ref().is_some_and(|d| d.output != output)
            && let Some((old, _)) = drawn.take().and_then(|d| d.buffer)
        {
            crate::host::retire(old);
        }
        let d = drawn.get_or_insert_with(|| Drawn { output, buffer: None, number: 0, inset: 0, drawing: 0 });
        // Drawn outside the place's lock, which a show takes.
        let (current, changed) = {
            let panel = SLOTS[place as usize].panel.lock().unwrap_or_else(|e| e.into_inner());
            let current = panel.as_ref().map(|(number, _)| *number);
            (current, panel.as_ref().filter(|(number, _)| *number != d.number && *number != d.drawing).cloned())
        };
        if let Some((number, panel)) = changed {
            // The menu's text at the font's own size, the progress a little smaller.
            let scale = scale(height, if place == Place::Corner { 1.0 } else { 0.75 });
            let px = |v: u32| (v as f32 * scale).round() as u32;
            let (w, h) = size(&panel);
            if px(w + 2 * INSET) > width || px(h + 2 * INSET) > height {
                // Not shown, and not tried again until it changes.
                if let Some((old, _)) = d.buffer.take() {
                    crate::host::retire(old);
                }
                d.number = number;
                return;
            }
            d.drawing = number;
            send(host, Job { place, number, panel, scale, texel, output });
        }
        // A drawn panel is shown if it is still the one to show.
        let ready = READY[place as usize].lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(ready) = ready
            && ready.output == output
            && Some(ready.number) == current
        {
            match ready.buffer {
                Some(buffer) => {
                    if let Some((old, _)) = d.buffer.replace(buffer) {
                        crate::host::retire(old);
                    }
                    d.number = ready.number;
                    d.inset = ready.inset;
                }
                // No upload buffer: drawn again at the next present.
                None => d.drawing = 0,
            }
        }
        let Some((buffer, footprint)) = d.buffer.as_ref() else { return };
        let f = footprint.Footprint;
        let inset = d.inset;
        if f.Width + inset > width || f.Height + inset > height {
            return;
        }
        let (x, y) = match place {
            Place::Corner => (inset, inset),
            Place::Top => ((width - f.Width) / 2, inset),
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(back) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list; the back buffer is a copy destination and
        // holds the footprint at (x, y); the buffer is retired only when it
        // is replaced, after this list is sent.
        unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
    }
}

