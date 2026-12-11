//! Diagnostics: why the refreshes of host copies ask what was written
//! (`LARP_ASK_WHY=1`, diagnostics builds; off by default). Nothing here
//! changes what the layer does.
//!
//! The unit is one call of `Shadow::update` (or `Shadow::take_exact`, the
//! by-size path, which never asks) from the submission's batch
//! (`crate::host`'s `Batch::update`). The batch merges every refresh step
//! of one copy between two flushes into one span: those steps are the
//! unit's *members*. Each step carries who scheduled it and how many bytes
//! the title's call declares the reader may read ([`Ask`], given to
//! `Shadow::refresh` by every caller); a unit's tag is its first member's.
//!
//! Per unit: the reservation of its span (`crate::regions`), whether and how
//! often it asked (`watch::writes`, beside `regions::asked`), the ranges it
//! asked about and their time, the bytes said written (pages copied as never
//! copied or written since), or why it asked nothing; the bytes asked about
//! split by the members' declared bytes and by what the title's events say
//! about them (the write-combined heap's buffers, from a registry kept from
//! the hooks of `crate::wcheap`; the coherent heap's by the creation holding
//! them, `crate::bufobj::seen`), and the one reason. Per host copy the same classes, and the
//! creation at its start in either heap (bind, mem_flags with the GPU's kind
//! and the readback mark, a ring member, what became of it, the buffer
//! object there, its creator); every copy that asked about 0.1 MB a frame
//! or more is listed, and every copy that asked at all by the kind of
//! creation at its start. Logged in the frame lines ([`report`]).
//!
//! Outside diagnostics builds only [`Who`] and a zero-sized [`Ask`] exist,
//! so that the callers need no conditions.


/// Who scheduled a refresh of a host copy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub(crate) enum Who {
    /// A root shader resource view the engine's setter gave a size.
    RootSrvSized,
    /// A root shader resource view without one.
    RootSrv,
    RootCbv,
    RootUav,
    Vertex,
    Index,
    /// A view in a descriptor table, by kind.
    TableSrv,
    TableUav,
    TableCbv,
    TableOther,
    /// The views of the view heap that shaders pick by index
    /// (`draw.rs` `heap_buffers`), per copy the span of its views.
    HeapViews,
    /// Indirect arguments (records and counts).
    Indirect,
    /// The source of a title copy.
    CopySource,
    /// The destination of a title copy (or of a read back).
    CopyDest,
    /// A fill of the list's upload memory or a copy taken to the card.
    Fill,
    /// A range of a call of the ray-tracing structure builder.
    RtRange,
    /// A whole copy of title memory a program reaches by address (`crate::memory`).
    RtWhole,
}


/// What a refresh was scheduled for: who, and the bytes from its address
/// the title's call declares (`None`: no size is known). Zero-sized
/// outside diagnostics builds.
#[derive(Clone, Copy)]
pub(crate) struct Ask {
}

impl Ask {
    #[inline]
    pub(crate) fn new(who: Who, declared: Option<u64>) -> Ask {
        let _ = (who, declared);
        Ask {}
    }

    /// Declaring `bytes`.
    #[inline]
    pub(crate) fn sized(who: Who, bytes: u64) -> Ask {
        Ask::new(who, Some(bytes))
    }

    /// With no size known.
    #[inline]
    pub(crate) fn sizeless(who: Who) -> Ask {
        Ask::new(who, None)
    }

}

