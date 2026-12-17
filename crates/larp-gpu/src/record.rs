// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! Deferred list recording.
//!
//! A title thread that records a list made every command's call into the
//! driver itself. The commands of the draw path (binds, constants, input
//! buffers, fixed-function state, draws and dispatches) are captured
//! instead, as plain values in chunks of [`CHUNK`]; a full chunk is handed
//! to a small pool of threads, where one thread at a time makes that list's
//! calls in the order they were captured, and at last closes the list. The
//! driver's share of a draw moves off the title's render threads.
//!
//! Everything else that records into a list borrows it
//! (`crate::host::HostList::list`): the borrow first waits until all that
//! was captured has been issued ([`Stream::enter_native`]), and while it
//! lasts nothing is captured, so the list's commands stay in the order
//! they were recorded in. A thread that waits for a list issues what is
//! still queued itself if no worker has taken it yet.
//!
//! A captured command names objects by address: the list keeps each one
//! until it is reset (`HostList::keep`), which is after its submission ran.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

/// The commands of a chunk handed to the workers.
pub(crate) const CHUNK: usize = 256;

/// Emptied chunks a stream keeps for its next ones.
const SPARE_CHUNKS: usize = 4;

/// Items of a chunk's data: where they start, in its words, and how many.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    from: u32,
    count: u32,
}

/// The kinds of root argument that are one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum View {
    Srv,
    Cbv,
    Uav,
    Table,
}

/// One captured command. `bool`: for compute, else for graphics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Command {
    /// `SetDescriptorHeaps` of the first so many heaps, by address.
    Heaps([usize; 2], u8),
    Root(bool, usize),
    Pipeline(usize),
    View(bool, View, u32, u64),
    /// Root parameter, the words, the offset of the first.
    Constants(bool, u32, Span, u32),
    /// Compute root parameter, value, offset.
    Word(u32, u32, u32),
    Dispatch(u32, u32, u32),
    Draw(u32, u32, u32, u32),
    DrawIndexed(u32, u32, u32, i32, u32),
    Mesh(u32, u32, u32),
    Topology(i32),
    VertexBuffers(u32, Span),
    /// Address, size, format.
    IndexBuffer(u64, u32, i32),
    Viewports(Span),
    Scissors(Span),
    BlendFactor(Option<[f32; 4]>),
    StencilRef(u32),
    DepthBounds(f32, f32),
    /// One `Barrier` call: the global barriers and the texture barriers.
    Barriers(Span, Span),
    /// The card's timestamp into a slot of the pass profiler's
    /// (`crate::gpuprof`), and the resolve of a block's first so many.
    Stamp(u32),
    Resolve(u32, u32),
    /// A range of a range capture begins (`crate::nvperf::ranges`: the
    /// pass's of that number, or a draw's), and the one begun last ends.
    RangePush(u32),
    RangePop,
    /// One `ExecuteIndirect`, an [`Indirect`] in the chunk's data.
    Indirect(Span),
    /// `OMSetRenderTargets`: the [`Rtv`]s, and the [`Dsv`] if any.
    Targets(Span, Span),
    /// `ClearRenderTargetView`: a [`ClearTarget`], the rectangles (none: all).
    ClearTarget(Span, Span),
    /// `ClearDepthStencilView`: a [`ClearDepth`], the rectangles (none: all).
    ClearDepth(Span, Span),
}

/// A render target view the issuing thread makes in its own slot
/// (`crate::host::Host::rtv`), which lives only until the call that names
/// it is made: the texture by interface pointer (0: a typed null view),
/// which the title keeps until the list has run, and the description.
#[derive(Clone, Copy)]
pub(crate) struct Rtv {
    pub(crate) resource: usize,
    pub(crate) desc: Option<D3D12_RENDER_TARGET_VIEW_DESC>,
}

/// A depth view, as an [`Rtv`] is made (`crate::host::Host::dsv`).
#[derive(Clone, Copy)]
pub(crate) struct Dsv {
    pub(crate) resource: usize,
    pub(crate) desc: Option<D3D12_DEPTH_STENCIL_VIEW_DESC>,
}

#[derive(Clone, Copy)]
pub(crate) struct ClearTarget {
    pub(crate) view: Rtv,
    pub(crate) color: [f32; 4],
}

#[derive(Clone, Copy)]
pub(crate) struct ClearDepth {
    pub(crate) view: Dsv,
    pub(crate) flags: i32,
    pub(crate) depth: f32,
    pub(crate) stencil: u8,
}

/// `OMSetRenderTargets` of views this thread makes now.
///
/// # Safety
/// An open list this thread records into, and live textures.
pub(crate) unsafe fn set_targets(l: &ID3D12GraphicsCommandList, rtvs: &[Rtv], depth: Option<&Dsv>) {
    let Some(host) = crate::host::host() else { return };
    let mut handles = [D3D12_CPU_DESCRIPTOR_HANDLE::default(); D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT as usize];
    let n = rtvs.len().min(handles.len());
    // SAFETY: as the caller promises (the textures by their interface
    // pointers); the views are made before the call that names them.
    unsafe {
        for (i, (handle, v)) in handles.iter_mut().zip(rtvs).enumerate() {
            let resource = v.resource as *mut std::ffi::c_void;
            *handle = host.rtv(i as u32, ID3D12Resource::from_raw_borrowed(&resource), v.desc.as_ref());
        }
        let dsv = depth.and_then(|d| {
            let resource = d.resource as *mut std::ffi::c_void;
            Some(host.dsv(ID3D12Resource::from_raw_borrowed(&resource)?, d.desc.as_ref()))
        });
        l.OMSetRenderTargets(n as u32, (n > 0).then_some(handles.as_ptr()), false, dsv.as_ref().map(std::ptr::from_ref));
    }
}

/// `ClearRenderTargetView` of a view this thread makes now.
///
/// # Safety
/// As [`set_targets`].
pub(crate) unsafe fn clear_target(l: &ID3D12GraphicsCommandList, clear: &ClearTarget, rects: &[windows::Win32::Foundation::RECT]) {
    let Some(host) = crate::host::host() else { return };
    let resource = clear.view.resource as *mut std::ffi::c_void;
    // SAFETY: as [`set_targets`].
    unsafe {
        let rtv = host.rtv(0, ID3D12Resource::from_raw_borrowed(&resource), clear.view.desc.as_ref());
        l.ClearRenderTargetView(rtv, &clear.color, (!rects.is_empty()).then_some(rects));
    }
}

/// `ClearDepthStencilView` of a view this thread makes now.
///
/// # Safety
/// As [`set_targets`].
pub(crate) unsafe fn clear_depth(l: &ID3D12GraphicsCommandList, clear: &ClearDepth, rects: &[windows::Win32::Foundation::RECT]) {
    let Some(host) = crate::host::host() else { return };
    let resource = clear.view.resource as *mut std::ffi::c_void;
    // SAFETY: as [`set_targets`].
    unsafe {
        let Some(texture) = ID3D12Resource::from_raw_borrowed(&resource) else { return };
        let dsv = host.dsv(texture, clear.view.desc.as_ref());
        l.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(clear.flags), clear.depth, clear.stencil, (!rects.is_empty()).then_some(rects));
    }
}

/// An `ExecuteIndirect`'s arguments, objects by interface pointer (the
/// list keeps the buffers, and the signature is cached for the session);
/// `counter` 0 for none.
#[derive(Clone, Copy)]
pub(crate) struct Indirect {
    pub(crate) signature: usize,
    pub(crate) arguments: usize,
    pub(crate) offset: u64,
    pub(crate) counter: usize,
    pub(crate) counter_offset: u64,
    pub(crate) max: u32,
}

/// Captured commands and the data they name.
#[derive(Default)]
pub(crate) struct Chunk {
    pub(crate) commands: Vec<Command>,
    data: Vec<u64>,
}

impl Chunk {
    /// Copies `items` into the chunk's data: where they are.
    pub(crate) fn stash<T: Copy>(&mut self, items: &[T]) -> Span {
        const { assert!(align_of::<T>() <= 8) };
        let from = self.data.len();
        let bytes = size_of_val(items);
        self.data.resize(from + bytes.div_ceil(8), 0);
        // SAFETY: the data was just grown to hold `bytes` more bytes, and
        // plain values are copied.
        unsafe {
            std::ptr::copy_nonoverlapping(items.as_ptr().cast::<u8>(), self.data.as_mut_ptr().add(from).cast::<u8>(), bytes);
        }
        Span { from: from as u32, count: items.len() as u32 }
    }

    /// What [`Chunk::stash`] copied.
    pub(crate) fn items<T: Copy>(&self, span: Span) -> &[T] {
        const { assert!(align_of::<T>() <= 8) };
        // SAFETY: a span this chunk gave for items of this type; the data
        // is aligned for it.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().add(span.from as usize).cast::<T>(), span.count as usize) }
    }

    fn clear(&mut self) {
        self.commands.clear();
        self.data.clear();
    }
}

/// Where a stream's commands go: the list, or a test's record.
pub(crate) trait Sink: Send + Sync + 'static {
    fn issue(&self, chunk: &Chunk);
    fn close(&self) -> windows::core::Result<()>;
}

/// The host list a stream issues into.
pub(crate) struct Card(pub(crate) ID3D12GraphicsCommandList7);

// SAFETY: a list is used by one thread at a time: the stream's owner while
// it issues, else the thread that records (see [`Stream`]).
unsafe impl Send for Card {}
// SAFETY: as above.
unsafe impl Sync for Card {}

impl Sink for Card {
    fn issue(&self, chunk: &Chunk) {
        let l = &self.0;
        for command in &chunk.commands {
            // SAFETY: an open list no other thread records into now, and
            // commands that were valid where they were captured; the
            // objects they name by address are kept by the list.
            unsafe {
                match *command {
                    Command::Heaps(heaps, n) => {
                        // (An interface pointer, or none: the same bits.)
                        let heaps: std::mem::ManuallyDrop<[Option<ID3D12DescriptorHeap>; 2]> = std::mem::transmute(heaps);
                        l.SetDescriptorHeaps(&heaps[..n as usize]);
                    }
                    Command::Root(compute, root) => {
                        let root = root as *mut std::ffi::c_void;
                        let Some(root) = ID3D12RootSignature::from_raw_borrowed(&root) else { continue };
                        if compute { l.SetComputeRootSignature(root) } else { l.SetGraphicsRootSignature(root) }
                    }
                    Command::Pipeline(pso) => {
                        let pso = pso as *mut std::ffi::c_void;
                        let Some(pso) = ID3D12PipelineState::from_raw_borrowed(&pso) else { continue };
                        l.SetPipelineState(pso);
                    }
                    Command::View(compute, kind, p, v) => match (kind, compute) {
                        (View::Srv, false) => l.SetGraphicsRootShaderResourceView(p, v),
                        (View::Srv, true) => l.SetComputeRootShaderResourceView(p, v),
                        (View::Cbv, false) => l.SetGraphicsRootConstantBufferView(p, v),
                        (View::Cbv, true) => l.SetComputeRootConstantBufferView(p, v),
                        (View::Uav, false) => l.SetGraphicsRootUnorderedAccessView(p, v),
                        (View::Uav, true) => l.SetComputeRootUnorderedAccessView(p, v),
                        (View::Table, false) => l.SetGraphicsRootDescriptorTable(p, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v }),
                        (View::Table, true) => l.SetComputeRootDescriptorTable(p, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: v }),
                    },
                    Command::Constants(compute, p, span, at) => {
                        let words = chunk.items::<u32>(span);
                        if compute {
                            l.SetComputeRoot32BitConstants(p, words.len() as u32, words.as_ptr().cast(), at);
                        } else {
                            l.SetGraphicsRoot32BitConstants(p, words.len() as u32, words.as_ptr().cast(), at);
                        }
                    }
                    Command::Word(p, v, at) => l.SetComputeRoot32BitConstant(p, v, at),
                    Command::Dispatch(x, y, z) => l.Dispatch(x, y, z),
                    Command::Draw(count, instances, first, first_instance) => {
                        l.DrawInstanced(count, instances, first, first_instance);
                    }
                    Command::DrawIndexed(count, instances, first, base, first_instance) => {
                        l.DrawIndexedInstanced(count, instances, first, base, first_instance);
                    }
                    Command::Mesh(x, y, z) => l.DispatchMesh(x, y, z),
                    Command::Topology(t) => {
                        l.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(t));
                    }
                    Command::VertexBuffers(slot, span) => {
                        l.IASetVertexBuffers(slot, Some(chunk.items::<D3D12_VERTEX_BUFFER_VIEW>(span)));
                    }
                    Command::IndexBuffer(at, size, format) => l.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW {
                        BufferLocation: at,
                        SizeInBytes: size,
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(format),
                    })),
                    Command::Viewports(span) => l.RSSetViewports(chunk.items::<D3D12_VIEWPORT>(span)),
                    Command::Scissors(span) => l.RSSetScissorRects(chunk.items::<windows::Win32::Foundation::RECT>(span)),
                    Command::BlendFactor(factor) => l.OMSetBlendFactor(factor.as_ref()),
                    Command::StencilRef(reference) => l.OMSetStencilRef(reference),
                    Command::DepthBounds(min, max) => l.OMSetDepthBounds(min, max),
                    Command::Barriers(globals, textures) => crate::barriers::record(
                        l,
                        chunk.items::<crate::barriers::Global>(globals),
                        chunk.items::<crate::barriers::Texture>(textures),
                    ),
                    Command::Stamp(slot) => crate::gpuprof::stamp(l, slot),
                    Command::Resolve(block, used) => crate::gpuprof::resolve(l, block, used),
                    Command::RangePush(name) => crate::nvperf::ranges::push(l.as_raw(), name),
                    Command::RangePop => crate::nvperf::ranges::pop(l.as_raw()),
                    Command::Indirect(span) => {
                        let i = chunk.items::<Indirect>(span)[0];
                        let (signature, arguments, counter) =
                            (i.signature as *mut std::ffi::c_void, i.arguments as *mut std::ffi::c_void, i.counter as *mut std::ffi::c_void);
                        let Some(signature) = ID3D12CommandSignature::from_raw_borrowed(&signature) else { continue };
                        let Some(arguments) = ID3D12Resource::from_raw_borrowed(&arguments) else { continue };
                        l.ExecuteIndirect(signature, i.max, arguments, i.offset, ID3D12Resource::from_raw_borrowed(&counter), i.counter_offset);
                    }
                    Command::Targets(rtvs, depth) => {
                        set_targets(l, chunk.items::<Rtv>(rtvs), chunk.items::<Dsv>(depth).first());
                    }
                    Command::ClearTarget(clear, rects) => {
                        clear_target(l, &chunk.items::<ClearTarget>(clear)[0], chunk.items(rects));
                    }
                    Command::ClearDepth(clear, rects) => {
                        clear_depth(l, &chunk.items::<ClearDepth>(clear)[0], chunk.items(rects));
                    }
                }
            }
        }
    }

    fn close(&self) -> windows::core::Result<()> {
        // SAFETY: our list, which no other thread records into now.
        unsafe { self.0.Close() }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Mode {
    /// Nothing is captured: every command is a call where it is recorded.
    #[default]
    Direct,
    Capturing,
    /// The close was handed to the stream; until [`Stream::join`].
    Closing,
}

/// The recording thread's side.
#[derive(Default)]
struct Front {
    mode: Mode,
    open: Chunk,
    /// Borrows of the list that last ([`Stream::enter_native`]).
    native: u32,
}

#[derive(Default)]
enum Close {
    #[default]
    None,
    Asked,
    Done(windows::core::Result<()>),
}

/// The issuing side.
#[derive(Default)]
struct Back {
    queued: VecDeque<Chunk>,
    /// Chunks or a close were handed over and are not all issued yet; and a
    /// thread has taken them to issue (a worker, or a thread that waits).
    busy: bool,
    draining: bool,
    /// The worker that issues, for its priority while a thread waits.
    drainer: Option<usize>,
    close: Close,
    /// Run once the list is closed, on the thread that closed it.
    closed: Option<Box<dyn FnOnce() + Send>>,
    spare: Vec<Chunk>,
}

/// One list's captured commands on their way to it.
///
/// The list is used by one thread at a time: while `Back::busy`, by the
/// thread that took the queue (`Back::draining`); otherwise by the thread
/// that records, which waits for the queue to be idle before it calls the
/// list itself.
pub(crate) struct Stream<S: Sink = Card> {
    sink: S,
    front: Mutex<Front>,
    back: Mutex<Back>,
    idle: Condvar,
    /// The mode is not [`Mode::Direct`]: read with no lock by a borrow of
    /// the list. Written by the thread that records or, once the list is
    /// closed, by the one that joins it.
    active: AtomicBool,
}

impl<S: Sink> Stream<S> {
    pub(crate) fn new(sink: S) -> Arc<Self> {
        Arc::new(Self {
            sink,
            front: Mutex::default(),
            back: Mutex::default(),
            idle: Condvar::new(),
            active: AtomicBool::new(false),
        })
    }

    fn front(&self) -> MutexGuard<'_, Front> {
        self.front.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn back(&self) -> MutexGuard<'_, Back> {
        self.back.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mode(&self, front: &mut Front, mode: Mode) {
        front.mode = mode;
        self.active.store(mode != Mode::Direct, Relaxed);
    }

    /// Until nothing handed over is left to issue. A thread that waits
    /// issues the queue itself if no worker has taken it; if one has, that
    /// worker's priority is raised until it is done.
    fn wait_idle<'a>(&'a self, mut back: MutexGuard<'a, Back>) -> MutexGuard<'a, Back> {
        while back.busy {
            if !back.draining {
                back.draining = true;
                self.drain_taken(back);
                back = self.back();
                continue;
            }
            if let Some(slot) = back.drainer {
                raise(slot);
            }
            back = self.idle.wait(back).unwrap_or_else(|e| e.into_inner());
        }
        back
    }

    /// The list was opened: its commands are captured from here on.
    pub(crate) fn begin(&self) {
        let mut front = self.front();
        if front.mode == Mode::Closing {
            drop(self.wait_idle(self.back()));
        }
        front.native = 0;
        front.open.clear();
        self.mode(&mut front, Mode::Capturing);
    }

    /// Captures the command `make` gives, unless the list is recorded
    /// directly now (false: the caller makes the call itself).
    #[inline]
    pub(crate) fn capture(self: &Arc<Self>, make: impl FnOnce(&mut Chunk) -> Command) -> bool {
        if !self.active.load(Relaxed) {
            return false;
        }
        let mut front = self.front();
        if front.mode != Mode::Capturing || front.native > 0 {
            return false;
        }
        let command = make(&mut front.open);
        front.open.commands.push(command);
        if front.open.commands.len() >= CHUNK {
            self.hand(&mut front, false);
        }
        true
    }

    /// Hands the open chunk over, with the close if `close`.
    fn hand(self: &Arc<Self>, front: &mut Front, close: bool) {
        let start = {
            let mut back = self.back();
            let next = back.spare.pop().unwrap_or_default();
            let chunk = std::mem::replace(&mut front.open, next);
            if chunk.commands.is_empty() {
                back.spare.push(chunk);
            } else {
                back.queued.push_back(chunk);
            }
            if close {
                back.close = Close::Asked;
            }
            let start = (!back.queued.is_empty() || close) && !back.busy;
            back.busy |= start;
            start
        };
        if start {
            let stream = Arc::clone(self);
            run(Box::new(move || stream.drain()));
        }
    }

    /// A worker's turn: the queue, unless a thread that waits took it.
    fn drain(&self) {
        let mut back = self.back();
        if back.busy && !back.draining {
            back.draining = true;
            self.drain_taken(back);
            drain_ended();
        }
    }

    /// Issues the queue until it is empty, and closes the list if asked.
    fn drain_taken<'a>(&'a self, mut back: MutexGuard<'a, Back>) {
        back.drainer = SLOT.get();
        loop {
            if let Some(mut chunk) = back.queued.pop_front() {
                drop(back);
                self.sink.issue(&chunk);
                chunk.clear();
                back = self.back();
                if back.spare.len() < SPARE_CHUNKS {
                    back.spare.push(chunk);
                }
                continue;
            }
            if matches!(back.close, Close::Asked) {
                let closed = back.closed.take();
                drop(back);
                let result = self.sink.close();
                if let Some(closed) = closed {
                    closed();
                }
                back = self.back();
                back.close = Close::Done(result);
                continue;
            }
            (back.busy, back.draining, back.drainer) = (false, false, None);
            drop(back);
            self.idle.notify_all();
            return;
        }
    }

    /// All that was captured is issued, the open chunk on this thread.
    fn sync(&self, front: &mut Front) {
        let mut back = self.wait_idle(self.back());
        let next = back.spare.pop().unwrap_or_default();
        drop(back);
        let mut chunk = std::mem::replace(&mut front.open, next);
        if !chunk.commands.is_empty() {
            self.sink.issue(&chunk);
            chunk.clear();
        }
        let mut back = self.back();
        if back.spare.len() < SPARE_CHUNKS {
            back.spare.push(chunk);
        }
    }

    /// A borrow of the list starts: all that was captured is issued first,
    /// and nothing is captured until [`Stream::leave_native`] (true: the
    /// caller calls it). With the close handed over, the list is joined:
    /// how its close went, once.
    #[inline]
    pub(crate) fn enter_native(&self) -> (bool, Option<windows::core::Result<()>>) {
        if !self.active.load(Relaxed) {
            return (false, None);
        }
        self.enter_native_active()
    }

    fn enter_native_active(&self) -> (bool, Option<windows::core::Result<()>>) {
        let mut front = self.front();
        match front.mode {
            Mode::Capturing => {
                if front.native == 0 {
                    self.sync(&mut front);
                }
                front.native += 1;
                (true, None)
            }
            Mode::Closing => (false, self.join_closing(&mut front)),
            Mode::Direct => (false, None),
        }
    }

    pub(crate) fn leave_native(&self) {
        let mut front = self.front();
        front.native = front.native.saturating_sub(1);
    }

    /// The rest of the list is recorded directly: all that was captured is
    /// issued first.
    pub(crate) fn direct(&self) {
        if !self.active.load(Relaxed) {
            return;
        }
        let mut front = self.front();
        if front.mode == Mode::Capturing {
            if front.native == 0 {
                self.sync(&mut front);
            }
            self.mode(&mut front, Mode::Direct);
        }
    }

    /// Hands the list's close to the stream, with `closed` to run behind it
    /// (true), unless the list is recorded directly now or nothing of it
    /// waits to be issued: then the caller closes it (false).
    pub(crate) fn close(self: &Arc<Self>, closed: impl FnOnce() -> Box<dyn FnOnce() + Send>) -> bool {
        if !self.active.load(Relaxed) {
            return false;
        }
        let mut front = self.front();
        if front.mode != Mode::Capturing || front.native > 0 {
            return false;
        }
        if front.open.commands.is_empty() && !self.back().busy {
            self.mode(&mut front, Mode::Direct);
            return false;
        }
        self.back().closed = Some(closed());
        self.hand(&mut front, true);
        self.mode(&mut front, Mode::Closing);
        true
    }

    fn join_closing(&self, front: &mut Front) -> Option<windows::core::Result<()>> {
        let closed = std::mem::take(&mut self.wait_idle(self.back()).close);
        self.mode(front, Mode::Direct);
        match closed {
            Close::Done(result) => Some(result),
            _ => None,
        }
    }

    /// Everything captured is issued, and the list closed if its close was
    /// handed over: how that went, once. Nothing is captured after.
    pub(crate) fn join(&self) -> Option<windows::core::Result<()>> {
        if !self.active.load(Relaxed) {
            return None;
        }
        let mut front = self.front();
        match front.mode {
            Mode::Closing => self.join_closing(&mut front),
            Mode::Capturing => {
                if front.native == 0 {
                    self.sync(&mut front);
                }
                self.mode(&mut front, Mode::Direct);
                None
            }
            Mode::Direct => None,
        }
    }
}

/// A borrow of a host list for calls made directly: while it lasts, the
/// list's commands are not captured (`crate::host::HostList::list`).
pub(crate) struct Native<'a, T> {
    pub(crate) list: &'a T,
    pub(crate) stream: Option<&'a Stream>,
}

impl<T> std::ops::Deref for Native<'_, T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        self.list
    }
}

impl<T> Drop for Native<'_, T> {
    #[inline]
    fn drop(&mut self) {
        if let Some(stream) = self.stream {
            stream.leave_native();
        }
    }
}

type Job = Box<dyn FnOnce() + Send>;

/// The threads that issue: a third of the processors, between 2 and 6.
struct Pool {
    jobs: Mutex<VecDeque<Job>>,
    moved: Condvar,
    /// The workers' thread handles, for [`raise`].
    threads: Vec<(usize, AtomicBool)>,
}

thread_local! {
    /// This worker's place in [`Pool::threads`].
    static SLOT: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Workers started so far (the pool is made at the first job).
static STARTED: AtomicUsize = AtomicUsize::new(0);

fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        use std::os::windows::io::IntoRawHandle;
        let processors = std::thread::available_parallelism().map_or(4, std::num::NonZeroUsize::get);
        let count = (processors / 3).clamp(2, 6);
        let mut threads = Vec::new();
        for index in 0..count {
            let spawned = std::thread::Builder::new().name(format!("larp-record-{index}")).spawn(move || {
                SLOT.set(Some(index));
                let pool = pool();
                loop {
                    let job = {
                        let mut jobs = pool.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(job) = jobs.pop_front() {
                                break job;
                            }
                            jobs = pool.moved.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    job();
                }
            });
            match spawned {
                // (The handle is kept for the run: the thread never ends.)
                Ok(thread) => threads.push((thread.into_raw_handle() as usize, AtomicBool::new(false))),
                Err(_) => break,
            }
        }
        STARTED.store(threads.len(), Relaxed);
        Pool { jobs: Mutex::default(), moved: Condvar::new(), threads }
    })
}

/// Runs `job` on a worker; here if there is none.
fn run(job: Job) {
    let pool = pool();
    if pool.threads.is_empty() {
        return job();
    }
    pool.jobs.lock().unwrap_or_else(|e| e.into_inner()).push_back(job);
    pool.moved.notify_one();
}

/// A thread waits for what worker `slot` issues: the worker runs at that
/// thread's priority, at least above the other workers', until it is done
/// ([`drain_ended`]), so that no thread of the title's keeps it from the
/// processor while one of them waits for it.
fn raise(slot: usize) {
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY, THREAD_PRIORITY_ABOVE_NORMAL,
        THREAD_PRIORITY_TIME_CRITICAL,
    };
    let Some((handle, raised)) = pool().threads.get(slot) else { return };
    if !raised.swap(true, Relaxed) {
        // SAFETY: this thread, and a worker's thread handle, kept open for
        // the run.
        unsafe {
            // (An error reads as a large value: held to the range.)
            let own = GetThreadPriority(GetCurrentThread());
            let to = own.clamp(THREAD_PRIORITY_ABOVE_NORMAL.0, THREAD_PRIORITY_TIME_CRITICAL.0 - 1);
            let _ = SetThreadPriority(HANDLE(*handle as *mut std::ffi::c_void), THREAD_PRIORITY(to));
        }
    }
}

/// This worker has issued a queue: back to its own priority.
fn drain_ended() {
    use windows::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_NORMAL};
    let Some(slot) = SLOT.get() else { return };
    if STARTED.load(Relaxed) > slot && pool().threads[slot].1.swap(false, Relaxed) {
        // SAFETY: this thread.
        let _ = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL) };
    }
}

/// The pictures the title presented lately. A list that writes one is on
/// the way to the present: from that write on it is recorded directly, so
/// that its submission waits for no other thread.
pub(crate) mod sensitive {
    use std::sync::RwLock;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    /// A picture counts for this many presents after its last.
    const KEEP: u64 = 8;
    /// With this many noted, those no longer counted are dropped.
    const PRUNE: usize = 64;

    pub(super) struct Noted {
        presents: u64,
        /// Host copies (their addresses), each with its last present.
        at: Vec<(usize, u64)>,
    }

    impl Noted {
        pub(super) const fn new() -> Self {
            Self { presents: 0, at: Vec::new() }
        }

        pub(super) fn presented(&mut self, pictures: impl IntoIterator<Item = usize>) {
            self.presents += 1;
            let now = self.presents;
            for picture in pictures {
                if let Some(entry) = self.at.iter_mut().find(|(p, _)| *p == picture) {
                    entry.1 = now;
                    continue;
                }
                if self.at.len() >= PRUNE {
                    self.at.retain(|&(_, at)| now - at < KEEP);
                }
                self.at.push((picture, now));
            }
        }

        pub(super) fn holds(&self, picture: usize) -> bool {
            self.at.iter().any(|&(p, at)| p == picture && self.presents - at < KEEP)
        }
    }

    static NOTED: RwLock<Noted> = RwLock::new(Noted::new());
    static ANY: AtomicBool = AtomicBool::new(false);

    /// The title presented `pictures` (host copies, by address).
    pub(crate) fn presented(pictures: impl IntoIterator<Item = usize>) {
        NOTED.write().unwrap_or_else(|e| e.into_inner()).presented(pictures);
        ANY.store(true, Relaxed);
    }

    /// Whether `picture` was presented lately.
    pub(crate) fn holds(picture: usize) -> bool {
        ANY.load(Relaxed) && NOTED.read().unwrap_or_else(|e| e.into_inner()).holds(picture)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_counts_for_eight_presents() {
        let mut noted = sensitive::Noted::new();
        noted.presented([1, 2]);
        assert!(noted.holds(1) && noted.holds(2) && !noted.holds(3));
        for _ in 0..7 {
            noted.presented([2]);
        }
        assert!(noted.holds(1) && noted.holds(2));
        noted.presented([2]);
        assert!(!noted.holds(1) && noted.holds(2));
    }

    /// Records what a stream issues.
    #[derive(Default)]
    struct Log {
        seen: Mutex<Vec<Command>>,
        words: Mutex<Vec<u32>>,
        closed: AtomicUsize,
    }

    impl Sink for Arc<Log> {
        fn issue(&self, chunk: &Chunk) {
            for command in &chunk.commands {
                if let Command::Constants(_, _, span, _) = command {
                    self.words.lock().unwrap().extend_from_slice(chunk.items::<u32>(*span));
                }
            }
            self.seen.lock().unwrap().extend_from_slice(&chunk.commands);
        }

        fn close(&self) -> windows::core::Result<()> {
            self.closed.fetch_add(1, Relaxed);
            Ok(())
        }
    }

    #[test]
    fn commands_are_issued_in_order_around_borrows_and_closed_once() {
        let log = Arc::new(Log::default());
        let stream = Stream::new(log.clone());
        // Direct until begun.
        assert!(!stream.capture(|_| Command::StencilRef(0)));
        stream.begin();
        let mut n = 0;
        for round in 0..5 {
            for _ in 0..CHUNK + 17 {
                assert!(stream.capture(|_| Command::Draw(n, 1, 0, 0)));
                n += 1;
            }
            assert!(stream.capture(|chunk| Command::Constants(false, 0, chunk.stash(&[round, round + 100]), 0)));
            // A borrow: everything captured so far is there, and nothing
            // is captured while it lasts.
            let (entered, closed) = stream.enter_native();
            assert!(entered && closed.is_none());
            assert_eq!(log.seen.lock().unwrap().len() as u32, n + round + 1);
            assert!(!stream.capture(|_| Command::StencilRef(1)));
            stream.leave_native();
        }
        assert!(stream.capture(|_| Command::Draw(n, 1, 0, 0)));
        let ran = Arc::new(AtomicUsize::new(0));
        let behind = ran.clone();
        assert!(stream.close(move || {
            Box::new(move || {
                behind.fetch_add(1, Relaxed);
            })
        }));
        assert!(!stream.capture(|_| Command::StencilRef(2)));
        assert!(matches!(stream.join(), Some(Ok(()))));
        assert!(stream.join().is_none());
        assert_eq!((log.closed.load(Relaxed), ran.load(Relaxed)), (1, 1));
        let draws: Vec<u32> = log
            .seen
            .lock()
            .unwrap()
            .iter()
            .filter_map(|c| if let Command::Draw(i, ..) = c { Some(*i) } else { None })
            .collect();
        assert_eq!(draws, (0..=n).collect::<Vec<_>>());
        assert_eq!(*log.words.lock().unwrap(), vec![0, 100, 1, 101, 2, 102, 3, 103, 4, 104]);
    }

    #[test]
    fn a_list_with_nothing_captured_is_closed_by_its_caller() {
        let log = Arc::new(Log::default());
        let stream = Stream::new(log.clone());
        stream.begin();
        assert!(!stream.close(|| Box::new(|| {})));
        assert!(stream.join().is_none());
        assert_eq!(log.closed.load(Relaxed), 0);
        // Begun again, with commands, then recorded directly.
        stream.begin();
        assert!(stream.capture(|_| Command::Dispatch(1, 2, 3)));
        stream.direct();
        assert!(!stream.capture(|_| Command::Dispatch(4, 5, 6)));
        assert_eq!(*log.seen.lock().unwrap(), vec![Command::Dispatch(1, 2, 3)]);
        assert!(!stream.close(|| Box::new(|| {})));
    }
}
