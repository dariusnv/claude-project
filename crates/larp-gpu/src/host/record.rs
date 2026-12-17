// Copyright (C) 2026 the Kelvaroq contributors.
// SPDX-License-Identifier: GPL-3.0-or-later

//! A host list's two ways in: borrowed for calls made directly
//! ([`HostList::list`]), or given the draw path's commands, which are
//! captured and issued by another thread (`crate::record`). Each method
//! here makes its call itself where the list is recorded directly now.

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::HostList;
use crate::record::{Command, Native, View};

impl Drop for HostList {
    /// Nothing is issued any more that names what the list kept, and its
    /// allocator is not given back under a thread that still records.
    fn drop(&mut self) {
        self.settle_recording();
    }
}

/// A list's ranges of a range capture (`crate::gpuprof::OnList::ranges`):
/// a pass's is open, a draw's is, the list marks them for the library, and
/// from there up the number of its draws so far.
const RANGE_PASS: u32 = 1;
const RANGE_DRAW: u32 = 2;
const RANGE_LIVE: u32 = 4;
const RANGE_ONE: u32 = 8;

/// A list in a pass of the layer's own ([`HostList::pass_own`]): back in
/// the pass it was in before when this is dropped.
pub(crate) struct OwnPass<'a> {
    /// `None` for a list that takes no timestamps.
    list: Option<&'a HostList>,
    before: u32,
}

impl Drop for OwnPass<'_> {
    fn drop(&mut self) {
        if let Some(list) = self.list {
            list.pass_changed(self.before, false);
        }
    }
}

impl HostList {
    /// A borrow starts: what was captured is issued first, and a close
    /// handed to the stream has been made.
    #[inline]
    fn native(&self) -> Option<&crate::record::Stream> {
        // What the borrower records may write a texture.
        self.contents_may_change();
        let (entered, closed) = self.stream.enter_native();
        if let Some(Err(e)) = closed {
            self.close_failed(&e);
        }
        entered.then_some(&*self.stream)
    }

    /// A command that may write a texture is recorded: what the list knew
    /// of textures' contents (`HostList::twin_proofs`) no longer stands.
    #[inline]
    fn contents_may_change(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.unchanged.load(Relaxed) {
            self.unchanged.store(false, Relaxed);
        }
    }

    /// The list, for calls made directly: every command captured before is
    /// issued first, and none is captured while the borrow lasts.
    #[inline]
    pub(crate) fn list(&self) -> Native<'_, ID3D12GraphicsCommandList> {
        Native { stream: self.native(), list: &self.raw }
    }

    /// The list, of a list of the layer's own: nothing of those is ever
    /// captured, so the borrow has nothing to wait for or to hold off.
    pub(crate) fn own(&self) -> &ID3D12GraphicsCommandList {
        debug_assert!(!self.title, "a title's list is borrowed by `list`");
        &self.raw
    }

    /// [`HostList::list`], as `ID3D12GraphicsCommandList7`.
    #[inline]
    pub(crate) fn list7(&self) -> Native<'_, ID3D12GraphicsCommandList7> {
        Native { stream: self.native(), list: &self.raw7 }
    }

    /// The list's commands are captured from here on (a title's list, just
    /// opened).
    pub(super) fn capture_begin(&self) {
        self.stream.begin();
    }

    /// The rest of the list is recorded directly: for a caller that hands
    /// the list to code of another's (NGX), which leaves it in a state the
    /// layer does not know.
    pub(crate) fn record_directly(&self) {
        self.stream.direct();
    }

    /// Everything captured is issued, and a close handed to the stream has
    /// been made: before the list is run, reset or let go.
    pub(super) fn settle_recording(&self) {
        if let Some(Err(e)) = self.stream.join() {
            self.close_failed(&e);
        }
    }

    /// Hands the close to the stream, behind what it still has to issue
    /// (true), with the allocator told behind it; false: the caller closes.
    pub(super) fn close_deferred(&self, closed: impl FnOnce() -> Box<dyn FnOnce() + Send>) -> bool {
        self.stream.close(closed)
    }

    /// Who records the list, for the pass profiler.
    fn pass_who(&self) -> u8 {
        if self.title { crate::gpuprof::TITLE } else { crate::gpuprof::LAYER }
    }

    /// The list was opened: it takes a block of the pass profiler's
    /// timestamps (`crate::gpuprof`) while that runs, and the first of them.
    /// The blocks of its last recording are done with if it never went to a
    /// queue (a list a submission left out).
    pub(super) fn pass_open(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.prof.pass.store(crate::gpuprof::UNNAMED, Relaxed);
        let block = if crate::gpuprof::runs() {
            crate::gpuprof::block(self.pass_who(), crate::gpuprof::NO_BLOCK)
        } else {
            crate::gpuprof::NO_BLOCK
        };
        self.prof.block.store(block, Relaxed);
        let last = self.prof.first.swap(block, Relaxed);
        if last != crate::gpuprof::NO_BLOCK {
            crate::gpuprof::opened_again(last);
        }
        self.prof.used.store(0, Relaxed);
        self.prof.ranges.store(0, Relaxed);
        if block != crate::gpuprof::NO_BLOCK {
            self.pass_stamp(crate::gpuprof::UNNAMED);
            if crate::nvperf::ranges::marks() {
                self.prof.pass.store(crate::gpuprof::UNNAMED | crate::gpuprof::RANGED, Relaxed);
                self.pass_ranges(Some(crate::gpuprof::UNNAMED), false, false);
            }
        }
    }

    /// What the list records from here on is of pass `id`
    /// (`crate::gpuprof`): at a draw's or dispatch's bind, at the title's
    /// copies, clears and resolves, and in the layer's own lists.
    #[inline]
    pub(crate) fn pass(&self, id: u32) {
        if self.prof.pass.load(std::sync::atomic::Ordering::Relaxed) != id {
            self.pass_changed(id, true);
        }
    }

    /// [`HostList::pass`] for work of the layer's own inside a list, until
    /// what it gives is dropped: the list is in the pass it was in again
    /// then, so that what the title records next is not counted as the
    /// layer's. While the profiler does not run, one load.
    #[inline]
    pub(crate) fn pass_own(&self, id: u32) -> OwnPass<'_> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.prof.block.load(Relaxed) == crate::gpuprof::NO_BLOCK {
            return OwnPass { list: None, before: 0 };
        }
        let before = self.prof.pass.load(Relaxed) & !crate::gpuprof::RANGED;
        self.pass_changed(id, false);
        OwnPass { list: Some(self), before }
    }

    /// The list goes on in pass `id`: another pass begins where the list
    /// keeps a different one, and where the list marks ranges for a range
    /// capture (`crate::nvperf::ranges`; it keeps [`crate::gpuprof::RANGED`]
    /// in its pass then, so that every bind comes here) a range does.
    /// `unit`: a draw, a dispatch or a copy of its own begins, not work of
    /// the layer's in the middle of one or the rest of one after it.
    fn pass_changed(&self, id: u32, unit: bool) {
        use crate::gpuprof::RANGED;
        use std::sync::atomic::Ordering::Relaxed;
        let before = self.prof.pass.load(Relaxed);
        if self.prof.block.load(Relaxed) == crate::gpuprof::NO_BLOCK {
            self.prof.pass.store(id, Relaxed);
            return;
        }
        let changed = before & !RANGED != id;
        if changed {
            self.pass_stamp(id);
        }
        let marks = crate::nvperf::ranges::marks();
        self.prof.pass.store(if marks { id | RANGED } else { id }, Relaxed);
        if marks {
            self.pass_ranges(Some(id), changed, unit);
        } else if before & RANGED != 0 {
            self.pass_ranges(None, true, false);
        }
    }

    /// The list's ranges where it goes on in pass `to`, or with none where
    /// it marks no more: the range of the draw before ends, and the pass's
    /// where the pass `changed`; the pass's begins where none is open, and
    /// a draw's, named by its number among the list's, while the capture
    /// takes draws (`ranges::draws`). A `unit` has the
    /// next number; the layer's work in the middle of one, and the rest of
    /// the one after it, the number of the one they are in, so that a draw
    /// has the same number in every frame whatever the layer did about it.
    ///
    /// The list marks for the library from a pass's range to its end or
    /// not at all ([`RANGE_LIVE`]): its marks are then as many ends as
    /// beginnings, whenever the capture begins and ends.
    fn pass_ranges(&self, to: Option<u32>, changed: bool, unit: bool) {
        use crate::nvperf::ranges;
        use std::sync::atomic::Ordering::Relaxed;
        let mut open = self.prof.ranges.load(Relaxed);
        let live = open & RANGE_LIVE != 0;
        if open & RANGE_DRAW != 0 {
            self.range(None, live);
            open &= !RANGE_DRAW;
        }
        if open & RANGE_PASS != 0 && changed {
            self.range(None, live);
            open &= !RANGE_PASS;
        }
        if let Some(pass) = to {
            if open & RANGE_PASS == 0 {
                open = if ranges::live() { open | RANGE_LIVE } else { open & !RANGE_LIVE };
                self.range(Some(pass), open & RANGE_LIVE != 0);
            }
            if unit {
                open += RANGE_ONE;
            }
            open |= RANGE_PASS;
            if ranges::draws() {
                self.range(Some(ranges::DRAW | open / RANGE_ONE), open & RANGE_LIVE != 0);
                open |= RANGE_DRAW;
            }
        }
        self.prof.ranges.store(open, Relaxed);
    }

    /// Begins the range `name` in the list, or ends the one begun last;
    /// for the library where the list's marks are `live`.
    fn range(&self, name: Option<u32>, live: bool) {
        use crate::nvperf::ranges;
        if let Some(name) = name {
            ranges::begun(name & ranges::DRAW != 0);
        }
        if !live {
            return;
        }
        match name {
            Some(name) => {
                if !self.stream.capture(|_| Command::RangePush(name)) {
                    ranges::push(self.raw.as_raw(), name);
                }
            }
            None => {
                if !self.stream.capture(|_| Command::RangePop) {
                    ranges::pop(self.raw.as_raw());
                }
            }
        }
    }

    /// The card's timestamp where pass `id` begins; in another block if
    /// only the place of this one's end is left.
    fn pass_stamp(&self, id: u32) {
        use std::sync::atomic::Ordering::Relaxed;
        let (mut block, mut used) = (self.prof.block.load(Relaxed), self.prof.used.load(Relaxed));
        if used == crate::gpuprof::BLOCK - 1 {
            self.pass_end(block, used);
            block = crate::gpuprof::block(self.pass_who(), self.prof.first.load(Relaxed));
            used = 0;
            self.prof.block.store(block, Relaxed);
        }
        self.prof.used.store(used + 1, Relaxed);
        self.pass_query(crate::gpuprof::slot(block, used, id));
    }

    /// Ends block `block` after its `used` timestamps: the one that ends
    /// its last pass, and the resolve of them all.
    fn pass_end(&self, block: u32, used: u32) {
        self.pass_query(crate::gpuprof::slot(block, used, crate::gpuprof::END));
        if !self.stream.capture(|_| Command::Resolve(block, used + 1)) {
            crate::gpuprof::resolve(&self.raw, block, used + 1);
        }
        crate::gpuprof::closed(block, used + 1);
    }

    fn pass_query(&self, slot: u32) {
        if !self.stream.capture(|_| Command::Stamp(slot)) {
            crate::gpuprof::stamp(&self.raw, slot);
        }
    }

    /// The list is about to close: its block of timestamps ends, and the
    /// profiler is told the list waits for its call to a queue.
    pub(super) fn pass_close(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let block = self.prof.block.swap(crate::gpuprof::NO_BLOCK, Relaxed);
        if block != crate::gpuprof::NO_BLOCK {
            if self.prof.ranges.load(Relaxed) & (RANGE_PASS | RANGE_DRAW) != 0 {
                self.pass_ranges(None, true, false);
            }
            self.pass_end(block, self.prof.used.load(Relaxed));
            crate::gpuprof::waits(&self.raw, self.prof.first.load(Relaxed));
        }
    }

    /// The list is a title's from here on: so is the block it has open.
    pub(super) fn pass_title(&self) {
        let first = self.prof.first.load(std::sync::atomic::Ordering::Relaxed);
        if first != crate::gpuprof::NO_BLOCK {
            crate::gpuprof::of_title(first);
        }
    }

    /// One `Barrier` call of `globals` and `textures` (not both empty,
    /// `crate::barriers::record`). The list keeps the textures.
    pub(crate) fn barrier_groups(&self, globals: &[crate::barriers::Global], textures: &[crate::barriers::Texture]) {
        if self.stream.capture(|chunk| Command::Barriers(chunk.stash(globals), chunk.stash(textures))) {
            // (Alive here: the caller holds them. Issued later, they are
            // the list's.)
            for texture in textures {
                self.keep_raw(texture.resource());
            }
            return;
        }
        crate::barriers::record(&self.raw7, globals, textures);
    }

    pub(crate) fn set_heaps(&self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        let mut raw = [0usize; 2];
        for (to, heap) in raw.iter_mut().zip(heaps) {
            *to = heap.as_ref().map_or(0, |h| h.as_raw() as usize);
        }
        if self.stream.capture(|_| Command::Heaps(raw, heaps.len() as u8)) {
            return;
        }
        // SAFETY: an open list and live heaps.
        unsafe { self.list().SetDescriptorHeaps(heaps) };
    }

    /// The root signature for compute or graphics. The list keeps it
    /// (`HostList::keep_pipeline`).
    pub(crate) fn set_root(&self, compute: bool, root: &ID3D12RootSignature) {
        if self.stream.capture(|_| Command::Root(compute, root.as_raw() as usize)) {
            return;
        }
        // SAFETY: an open list and a live root signature.
        unsafe {
            if compute { self.raw.SetComputeRootSignature(root) } else { self.raw.SetGraphicsRootSignature(root) }
        }
    }

    /// A pipeline bound before (`HostPipeline::first_bind`'s first one is
    /// made by the thread that records). The list keeps it.
    pub(crate) fn set_pipeline(&self, pso: &ID3D12PipelineState) {
        if self.stream.capture(|_| Command::Pipeline(pso.as_raw() as usize)) {
            return;
        }
        // SAFETY: an open list and a live pipeline.
        unsafe { self.raw.SetPipelineState(pso) };
    }

    pub(crate) fn root_view(&self, compute: bool, kind: View, param: u32, value: u64) {
        if self.stream.capture(|_| Command::View(compute, kind, param, value)) {
            return;
        }
        let l = &self.raw;
        // SAFETY: the caller's: an open list with the parameter's root
        // signature set, and a view that fits it.
        unsafe {
            match (kind, compute) {
                (View::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (View::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (View::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (View::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (View::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (View::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (View::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (View::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
            }
        }
    }

    /// `words` of root parameter `param`, from its word `offset` on.
    pub(crate) fn root_constants(&self, compute: bool, param: u32, words: &[u32], offset: u32) {
        if self.stream.capture(|chunk| Command::Constants(compute, param, chunk.stash(words), offset)) {
            return;
        }
        let l = &self.raw;
        // SAFETY: the caller's: the words are inside the parameter.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, words.len() as u32, words.as_ptr().cast(), offset);
            } else {
                l.SetGraphicsRoot32BitConstants(param, words.len() as u32, words.as_ptr().cast(), offset);
            }
        }
    }

    /// One word of compute root parameter `param`.
    pub(crate) fn compute_constant(&self, param: u32, value: u32, offset: u32) {
        if self.stream.capture(|_| Command::Word(param, value, offset)) {
            return;
        }
        // SAFETY: the caller's: the word is inside the parameter.
        unsafe { self.raw.SetComputeRoot32BitConstant(param, value, offset) };
    }

    pub(crate) fn dispatch(&self, x: u32, y: u32, z: u32) {
        self.contents_may_change();
        if self.stream.capture(|_| Command::Dispatch(x, y, z)) {
            return;
        }
        // SAFETY: an open list with a compute pipeline and its arguments.
        unsafe { self.raw.Dispatch(x, y, z) };
    }

    pub(crate) fn dispatch_mesh(&self, x: u32, y: u32, z: u32) {
        self.contents_may_change();
        if self.stream.capture(|_| Command::Mesh(x, y, z)) {
            return;
        }
        // SAFETY: an open list with a mesh pipeline and its arguments.
        unsafe { self.raw7.DispatchMesh(x, y, z) };
    }

    pub(crate) fn draw(&self, count: u32, instances: u32, first: u32, first_instance: u32) {
        self.contents_may_change();
        if self.stream.capture(|_| Command::Draw(count, instances, first, first_instance)) {
            return;
        }
        // SAFETY: an open list with a graphics pipeline and its arguments.
        unsafe { self.raw.DrawInstanced(count, instances, first, first_instance) };
    }

    pub(crate) fn draw_indexed(&self, count: u32, instances: u32, first: u32, base: i32, first_instance: u32) {
        self.contents_may_change();
        if self.stream.capture(|_| Command::DrawIndexed(count, instances, first, base, first_instance)) {
            return;
        }
        // SAFETY: as [`HostList::draw`], with an index buffer set.
        unsafe { self.raw.DrawIndexedInstanced(count, instances, first, base, first_instance) };
    }

    /// An `ExecuteIndirect` of `max` records at `offset` in `arguments`,
    /// with the count at the offset in `counter` if given: buffers the list
    /// keeps until it is reset, and a signature made for the session.
    pub(crate) fn execute_indirect(
        &self,
        signature: &ID3D12CommandSignature,
        max: u32,
        arguments: &ID3D12Resource,
        offset: u64,
        counter: Option<(&ID3D12Resource, u64)>,
    ) {
        self.contents_may_change();
        let indirect = crate::record::Indirect {
            signature: signature.as_raw() as usize,
            arguments: arguments.as_raw() as usize,
            offset,
            counter: counter.map_or(0, |(c, _)| c.as_raw() as usize),
            counter_offset: counter.map_or(0, |(_, at)| at),
            max,
        };
        if self.stream.capture(|chunk| Command::Indirect(chunk.stash(&[indirect]))) {
            return;
        }
        // SAFETY: an open list with a pipeline and arguments that fit the
        // signature, and live buffers.
        unsafe { self.raw.ExecuteIndirect(signature, max, arguments, offset, counter.map(|(c, _)| c), counter.map_or(0, |(_, at)| at)) };
    }

    /// Render targets and depth, as views the thread that issues the call
    /// makes ([`crate::record::Rtv`]).
    pub(crate) fn targets(&self, rtvs: &[crate::record::Rtv], depth: Option<crate::record::Dsv>) {
        if self.stream.capture(|chunk| Command::Targets(chunk.stash(rtvs), chunk.stash(depth.as_slice()))) {
            return;
        }
        // SAFETY: an open list and live textures.
        unsafe { crate::record::set_targets(&self.raw, rtvs, depth.as_ref()) };
    }

    /// A render target cleared, whole where no rectangles are given.
    pub(crate) fn clear_target(&self, clear: crate::record::ClearTarget, rects: &[RECT]) {
        self.contents_may_change();
        if self.stream.capture(|chunk| Command::ClearTarget(chunk.stash(&[clear]), chunk.stash(rects))) {
            return;
        }
        // SAFETY: an open list and a live texture.
        unsafe { crate::record::clear_target(&self.raw, &clear, rects) };
    }

    /// A depth target cleared, whole where no rectangles are given.
    pub(crate) fn clear_depth(&self, clear: crate::record::ClearDepth, rects: &[RECT]) {
        self.contents_may_change();
        if self.stream.capture(|chunk| Command::ClearDepth(chunk.stash(&[clear]), chunk.stash(rects))) {
            return;
        }
        // SAFETY: an open list and a live texture.
        unsafe { crate::record::clear_depth(&self.raw, &clear, rects) };
    }

    pub(crate) fn topology(&self, topology: i32) {
        if self.stream.capture(|_| Command::Topology(topology)) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(topology)) };
    }

    pub(crate) fn vertex_buffers(&self, slot: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]) {
        if self.stream.capture(|chunk| Command::VertexBuffers(slot, chunk.stash(views))) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.IASetVertexBuffers(slot, Some(views)) };
    }

    pub(crate) fn index_buffer(&self, view: &D3D12_INDEX_BUFFER_VIEW) {
        if self.stream.capture(|_| Command::IndexBuffer(view.BufferLocation, view.SizeInBytes, view.Format.0)) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.IASetIndexBuffer(Some(view)) };
    }

    pub(crate) fn viewports(&self, viewports: &[D3D12_VIEWPORT]) {
        if self.stream.capture(|chunk| Command::Viewports(chunk.stash(viewports))) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.RSSetViewports(viewports) };
    }

    pub(crate) fn scissors(&self, rects: &[RECT]) {
        if self.stream.capture(|chunk| Command::Scissors(chunk.stash(rects))) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.RSSetScissorRects(rects) };
    }

    pub(crate) fn blend_factor(&self, factor: Option<&[f32; 4]>) {
        if self.stream.capture(|_| Command::BlendFactor(factor.copied())) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.OMSetBlendFactor(factor) };
    }

    pub(crate) fn stencil_ref(&self, reference: u32) {
        if self.stream.capture(|_| Command::StencilRef(reference)) {
            return;
        }
        // SAFETY: an open list.
        unsafe { self.raw.OMSetStencilRef(reference) };
    }

    pub(crate) fn depth_bounds(&self, min: f32, max: f32) {
        if self.stream.capture(|_| Command::DepthBounds(min, max)) {
            return;
        }
        // SAFETY: an open list7 (inherits ID3D12GraphicsCommandList1); the
        // card has the depth bounds test.
        unsafe { self.raw7.OMSetDepthBounds(min, max) };
    }
}
