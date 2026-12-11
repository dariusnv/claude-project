//! BCPack: lossless packing of BC1-BC7 block streams, as the console's
//! DirectStorage hardware unpacks them, decoded by the fast-bcpack crate. The
//! format's constant tables are `bcpack-tables.bin` beside this file. BC2 needs
//! tables of its own, which larp does not ship (no title data uses it).

pub use fast_bcpack::{Error, TABLES_SIZE};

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

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    const BC1: &str = "101010101010101003030303030303030101204020204020010104100404100400000000000000000202051105051105101010100303030301010101010101010000000002020202";
    const BC4: &str = "101010101010101003030303030303030101010140404040010101011010101000000000000000000202020211111111101010100303030340404040101010100000000011111111";

    /// #1855's streams, refused by the decoder before this one; the expected
    /// blocks are GDK `BCPackDecompress` output.
    #[test]
    fn decodes_the_bc1_and_bc4_streams_of_issue_1855() {
        let tables = Tables::builtin().unwrap();
        for (bc, packed, expected) in [(1, BC1, "00000000aaaaaaaa"), (4, BC4, "8080499224499224")] {
            let mut out = [0; 8];
            decode(bc, &unhex(packed), &mut out, &tables).unwrap();
            assert_eq!(out[..], unhex(expected)[..], "BC{bc}");
        }
    }

    #[test]
    fn refuses_a_nonzero_byte_after_the_stream() {
        let tables = Tables::builtin().unwrap();
        let mut packed = unhex(BC1);
        packed.push(1);
        let mut out = [7; 8];
        assert!(decode(1, &packed, &mut out, &tables).is_err());
        assert_eq!(out, [7; 8]);
    }
}
