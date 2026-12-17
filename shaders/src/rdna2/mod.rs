//! Pure-Rust AMD RDNA2 (GFX10.3 / Xbox Series Scarlett) ISA decoder and
//! control-flow / export / resource analyzer.
//!
//! Decodes standard little-endian 32-bit and 64-bit (plus 96-bit literal/NSA)
//! RDNA2 machine-code instruction streams without invoking any external tools,
//! with zero `unsafe` code and guaranteed panic-free behavior on arbitrary,
//! truncated, or misaligned inputs.
//!
//! Primary purpose (Track 4 / S14):
//! * Decode console-compiled RDNA2 shader binaries directly into structured
//!   instructions and human-readable disassembly.
//! * Classify shader stage (`Vertex`, `Pixel`, `Compute`, `Unknown`) from
//!   `EXP` (`pos*`/`param*` vs `mrt*`/`mrtz`), `VINTRP`, and memory usage.
//! * Extract `EXP` targets, `SMEM` descriptor base SGPR pairs, `MIMG`/`MUBUF`/
//!   `MTBUF` resource references, control-flow branch targets, register
//!   high-water marks, and deterministic FNV-1a 64-bit hashes.
//! * Emit strictly sanitized text and JSON summaries (never host paths or raw
//!   bytecode dumps).

mod analysis;
mod classify;
mod decode;
mod decode_mem;
mod decode_scalar;
mod decode_vector;
mod format;
mod opcodes;
mod operands;
mod types;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_robustness;

pub use self::analysis::{analyze_instructions, analyze_program};
pub use self::classify::extract_mesh_metadata;
pub use self::decode::{
    XBOX_SHADER_PREAMBLE_LEN, XBOX_SHADER_SHORT_PREAMBLE_LEN, decode_instruction, decode_program,
    decode_program_limited, detect_non_rdna2_container, rdna2_code_start_offset,
};
pub use self::format::{format_disasm, format_disasm_with_summary, to_json, to_json_with_disasm};
pub use self::opcodes::{mimg_addr_vgpr, mimg_bvh_addr_vgpr_count};
pub(crate) use self::opcodes::{
    decode_vop3_interp_attr, vop2_is_co_ci, vop2_is_madk, vop2_reads_vdst, vop3_is_interp_f16,
};
pub use self::operands::{
    DEFAULT_MAX_INSTRUCTIONS, MAX_RDNA2_INST_BYTES, MIN_RDNA2_INST_BYTES,
    SENDMSG_ID_GET_DOORBELL, SENDMSG_ID_GS, SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE,
    SENDMSG_ID_INTERRUPT, SENDMSG_ID_SYSMSG, decode_sendmsg, format_sendmsg, sendmsg_id,
};
pub(crate) use self::operands::{
    sop1_src_is_pair_narrow_dst, sop2_src_pair_widths, sopc_src_pair_widths,
};
pub use self::types::{
    FLAT_SADDR_NULL_GFX10, FLAT_SADDR_OFF_GFX9, Rdna2AtomicDomain, Rdna2AtomicInfo, Rdna2AtomicOp,
    Rdna2BranchRef, Rdna2Detail, Rdna2DsOpInfo, Rdna2DsOpKind, Rdna2Encoding, Rdna2ExportSummary,
    Rdna2ExportTarget, Rdna2InferredStage, Rdna2Instruction, Rdna2MeshMetadata,
    Rdna2ProgramSummary, Rdna2ResourceRef, Rdna2SmemRef, Rdna2SwizzleMode, Rdna2SendMsgInfo,
    Rdna2WaitcntInfo, Rdna2WaveOpInfo, Rdna2WaveOpKind, decode_ds_swizzle_offset,
    is_flat_saddr_off,
};
