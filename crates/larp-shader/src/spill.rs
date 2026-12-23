//! The spilled user-data table of a compute program.
//!
//! A compute program has as many user SGPRs as `COMPUTE_PGM_RSRC2` says. A
//! root signature that needs more dwords than that keeps none of its
//! parameters in registers: user-data dwords 0 and 1 then hold the 40-bit
//! address of a table in memory (`s0`, and `s1 & 0xff` as bits 32-39), and
//! the parameter the layout declares at user-data index N (16 or above) is
//! at byte `4 * (N - 16)` of that table. The code reads it with
//! `s_load_dword*` through that pointer. (Every compute program of the
//! console's ray-tracing structure builder, `XboxBvhBuilder.dll`, is of this
//! kind; there every such load lands on a declared parameter.)
//!
//! Those programs never run (their pipelines get no host pipeline: `larp-gpu`
//! `pipeline`), so [`build`] refuses them; [`is_spilled`] is how the host
//! knows a pipeline of the structure builder.

use crate::ShaderError;
use crate::ir::{self, Program};
use crate::native::{HwStage, NativeProgram, StageIo};

/// The user-data index of the table's first dword.
const FIRST: u32 = 16;

/// [`ir::build`] of `native`'s code as the hardware runs it; a program with a
/// spilled user-data table is refused.
pub fn build(native: &NativeProgram) -> Result<Program, ShaderError> {
    if is_spilled(native) {
        return Err(ShaderError::Unsupported {
            offset: 0,
            what: "a spilled user-data table",
        });
    }
    let mut p = ir::build(&native.patched_code(), native.wave64, native.vgprs)?;
    crate::cell_sun::take_shares(&mut p);
    Ok(p)
}

/// Whether `native` is a compute program that keeps its root parameters in
/// a spilled user-data table (see the module): its layout has entries no
/// register holds, the first at index 16, and the program has the two
/// registers of the table's address. (In the title exactly the compute
/// programs of the console's ray-tracing structure builder do.)
pub fn is_spilled(native: &NativeProgram) -> bool {
    let StageIo::Cs(cs) = &native.io else {
        return false;
    };
    if native.stage != HwStage::Cs {
        return false;
    }
    let registers = u32::from(cs.user_sgprs());
    let first = native
        .layout
        .iter()
        .filter(|e| e.sgprs > 0 && u32::from(e.user_data) >= registers)
        .map(|e| u32::from(e.user_data))
        .min();
    // Only the one arrangement seen: the table starts at index 16.
    first == Some(FIRST) && registers >= 2
}
