//! Views of a texture in another format. The
//! title packs light as R9G9B9E5 into R32_UINT textures with compute
//! shaders and reads them through shader views it places at the textures'
//! addresses in R9G9B9E5. Such a texture's host copy is made castable to
//! the other format (`crate::resource` `host_texture`), and the placed view
//! is made a view of it (`crate::resource::cast_at`,
//! `crate::descriptor::host::placed_texture`): the view names the texture
//! the shaders write, whose state the title's own barriers set.

/// The pairs (format written, format read through a placed view): the
/// title states one (R32_UINT written, R9G9B9E5 read).
/// A pair is added only when a copy's first line ("read
/// from that texture by a copy on the host") names it.
const CASTS: [(u32, u32); 1] = [(42, 67)];

/// Whether the pair table casts textures written as `written` to `read`.
pub(crate) fn pair(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read))
}

/// The formats outside its family a host texture of `format` (the host's),
/// with resource `flags` and `samples`, is made castable to: those the pair
/// table pairs with its format, for a texture shaders write (unordered
/// access) that is no depth texture and has one sample; and the title's own
/// castable list `title` (`crate::resource::create_committed3`), in the
/// host's formats.
pub(crate) fn casts_for(format: u32, flags: u32, samples: u32, title: &[u32]) -> Vec<u32> {
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    let mut casts: Vec<u32> = if flags & UNORDERED != 0 && flags & DEPTH == 0 && samples <= 1 {
        CASTS.iter().filter(|c| c.0 == format).map(|c| c.1).collect()
    } else {
        Vec::new()
    };
    for f in title.iter().map(|&f| crate::resource::pc_format(f)) {
        if f != 0 && f != format && !casts.contains(&f) {
            casts.push(f);
        }
    }
    casts
}

