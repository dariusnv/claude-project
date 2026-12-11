//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them, decoded by the fast-bcpack crate. The
//! format's constant tables are `bcpack-tables.bin` beside this file. BC2 needs
//! tables of its own, which larp does not ship (no title data uses it).

pub use fast_bcpack::Error;

const TABLE_FILE: &[u8] = include_bytes!("bcpack-tables.bin");

/// What decides this decoder's output: the crate's version and the tables.
/// The storage module's store of decoded results is emptied when it changes.
pub const IDENTITY: [&[u8]; 2] = [fast_bcpack::VERSION.as_bytes(), TABLE_FILE];

pub struct Tables(fast_bcpack::Tables);

impl Tables {
    pub fn builtin() -> Result<Tables, Error> {
        Tables::parse(TABLE_FILE)
    }

    pub fn parse(bytes: &[u8]) -> Result<Tables, Error> {
        fast_bcpack::Tables::parse(bytes).map(Tables)
    }
}

/// Unpacks `src`, a stream of BC format `bc`, into `dst`, whose length gives
/// the block count. `dst` is left untouched on an error.
pub fn decode(bc: u8, src: &[u8], dst: &mut [u8], tables: &Tables) -> Result<(), Error> {
    fast_bcpack::decode(bc, src, dst, &tables.0)
}

