//! Top-level RDNA2 instruction dispatch, Xbox Series preamble detection, and program decoding.

use super::decode_mem::{
    decode_ds, decode_exp, decode_flat, decode_mimg, decode_mtbuf, decode_mubuf,
};
use super::decode_scalar::{
    decode_smem, decode_sop1, decode_sop2, decode_sopc, decode_sopk, decode_sopp,
};
use super::decode_vector::{
    decode_vintrp, decode_vop1, decode_vop2, decode_vop3, decode_vop3p, decode_vopc,
};
use super::operands::{
    DEFAULT_MAX_INSTRUCTIONS, MIN_RDNA2_INST_BYTES, checked_step_offset, read_inst_word,
    read_u32_le,
};
use super::types::{Rdna2Detail, Rdna2Encoding, Rdna2Instruction};

// ---------------------------------------------------------------------------
// Core single-instruction and stream decoders
// ---------------------------------------------------------------------------

/// Decode a single RDNA2 (GFX10.3) instruction starting at byte `offset`.
///
/// Returns `None` if fewer than 4 bytes remain at `offset`.
/// Never panics on arbitrary, truncated, or misaligned byte slices.
pub fn decode_instruction(bytes: &[u8], offset: usize) -> Option<Rdna2Instruction> {
    let w0 = read_u32_le(bytes, offset)?;

    // 1. Bit 31 == 0: VOP1, VOPC, VOP2 (check 7-bit VOP1/VOPC before 1-bit VOP2)
    if (w0 >> 31) == 0 {
        let top7 = w0 >> 25;
        if top7 == 0b0111_111 {
            return Some(decode_vop1(bytes, offset, w0));
        }
        if top7 == 0b0111_110 {
            return Some(decode_vopc(bytes, offset, w0));
        }
        return Some(decode_vop2(bytes, offset, w0));
    }

    // 2. Bits [31:30] == 0b10: SOPP, SOPC, SOP1, SOPK, SOP2
    if (w0 >> 30) == 0b10 {
        let top9 = w0 >> 23;
        if top9 == 0b1011_1111_1 {
            return Some(decode_sopp(offset, w0));
        }
        if top9 == 0b1011_1111_0 {
            return Some(decode_sopc(bytes, offset, w0));
        }
        if top9 == 0b1011_1110_1 {
            return Some(decode_sop1(bytes, offset, w0));
        }
        if (w0 >> 28) == 0b1011 {
            return Some(decode_sopk(bytes, offset, w0));
        }
        return Some(decode_sop2(bytes, offset, w0));
    }

    // 3. Bits [31:30] == 0b11: 6-bit prefixed encodings
    let prefix6 = (w0 >> 26) as u8;
    match prefix6 {
        0b110010 => Some(decode_vintrp(offset, w0)),
        0b110011 => Some(decode_vop3p(bytes, offset, w0)),
        0b110101 => Some(decode_vop3(bytes, offset, w0)),
        0b110110 => Some(decode_ds(bytes, offset, w0)),
        0b110111 => Some(decode_flat(bytes, offset, w0)),
        0b111000 => Some(decode_mubuf(bytes, offset, w0)),
        0b111010 => Some(decode_mtbuf(bytes, offset, w0)),
        0b111100 => Some(decode_mimg(bytes, offset, w0)),
        0b111101 => Some(decode_smem(bytes, offset, w0)),
        0b111110 => Some(decode_exp(bytes, offset, w0)),
        other => Some(Rdna2Instruction {
            offset,
            size: 4,
            encoding: Rdna2Encoding::Unknown,
            mnemonic: format!("unknown_enc_{other:#04x}"),
            operands: String::new(),
            truncated: false,
            detail: Rdna2Detail::Unknown { prefix: other },
        }),
    }
}

/// Size in bytes of the standard 3-record Xbox Series (Scarlett / RDNA2) shader microcode preamble.
pub const XBOX_SHADER_PREAMBLE_LEN: usize = 0x24;

/// Size in bytes of the short 2-record Xbox Series (Scarlett / RDNA2) shader microcode preamble.
pub const XBOX_SHADER_SHORT_PREAMBLE_LEN: usize = 0x18;

/// Size in bytes of one Xbox Series shader preamble metadata carrier record (3 dwords).
const XBOX_PREAMBLE_RECORD_LEN: usize = 0x0c;

/// Fixed bits of word 0 in each 12-byte Xbox preamble metadata record:
/// VOP3 encoding (`0b110101` in `[31:26]`) with opcode `0x180` (`v_nop` in `[25:16]`).
/// The low 16 bits carry embedded metadata payload.
pub(super) const XBOX_PREAMBLE_RECORD_W0_MASK: u32 = 0xFFFF_0000;
const XBOX_PREAMBLE_RECORD_W0_VAL: u32 = 0xd580_0000;

/// Fixed bits of word 1 in each 12-byte Xbox preamble metadata record:
/// `neg = 0` (`[31:29]`), `omod = 0` (`[28:27]`), `src2 = 0xFF` literal (`[26:18]`),
/// `src1[8] = 1` VGPR select (bit 17), and `src0[8] = 1` VGPR select (bit 8).
/// The remaining 16 bits (`[16:9]` and `[7:0]`) carry embedded metadata payload.
pub(super) const XBOX_PREAMBLE_RECORD_W1_MASK: u32 = 0xFFFE_0100;
const XBOX_PREAMBLE_RECORD_W1_VAL: u32 = 0x03fe_0100;

/// Fixed trailing dwords of the 36-byte Xbox Series shader preamble at byte offsets `0x18..0x24`.
pub(super) const XBOX_SHADER_PREAMBLE_TAIL: [u32; 3] = [0xd580_0000, 0x03fe_0100, 0x0000_0ac0];

/// `s_inst_prefetch 0x3`: the first real instruction following the Xbox preamble.
const XBOX_SHADER_ENTRY_INST: u32 = 0xbfa0_0003;

/// Whether `word` encodes `s_swappc_b64 sdst, ssrc0` (SOP1 `[31:23]=0b101111101`, `op=0x21`).
/// Unlinked Xbox Series FSSM vertex shaders emit this fetch-shader call at `+0x18` right
/// before `s_inst_prefetch 0x3` at `+0x1c`.
const fn is_s_swappc_b64_word(word: u32) -> bool {
    (word & 0xFF80_FF00) == 0xBE80_2100
}

/// Whether `bytes[offset..offset + 12]` matches one 3-dword Xbox Scarlett `v_nop_e64`
/// preamble metadata carrier record.
fn is_xbox_preamble_record(bytes: &[u8], offset: usize) -> bool {
    let Some(end) = offset.checked_add(XBOX_PREAMBLE_RECORD_LEN) else {
        return false;
    };
    if end > bytes.len() {
        return false;
    }
    let Some(w0) = read_inst_word(bytes, offset, 0) else {
        return false;
    };
    let Some(w1) = read_inst_word(bytes, offset, 1) else {
        return false;
    };
    (w0 & XBOX_PREAMBLE_RECORD_W0_MASK) == XBOX_PREAMBLE_RECORD_W0_VAL
        && (w1 & XBOX_PREAMBLE_RECORD_W1_MASK) == XBOX_PREAMBLE_RECORD_W1_VAL
}

/// Byte offset at which the machine code of `bytes` starts.
///
/// Native Xbox Series shader blobs begin with either:
/// * A 36-byte (`0x24`) 3-record header whose last three dwords at `0x18..0x24` are always
///   `[0xd5800000, 0x03fe0100, 0x00000ac0]`, followed by `s_inst_prefetch 0x3` (`0xbfa00003`)
///   at `0x24`.
/// * A 24-byte (`0x18`) 2-record header consisting of two 12-byte `v_nop_e64` metadata carrier
///   records (`(w0 & 0xffff0000) == 0xd5800000`, `(w1 & 0xfffe0100) == 0x03fe0100`, arbitrary
///   32-bit literal `w2`) at `0x00..0x0c` and `0x0c..0x18`, followed directly by
///   `s_inst_prefetch 0x3` (`0xbfa00003`) at `0x18`, OR by an unlinked FSSM vertex fetch call
///   `s_swappc_b64` at `0x18` + `s_inst_prefetch 0x3` at `0x1c`.
///
/// Decoding either header as instructions would misdecode metadata payload words as bogus
/// instructions (clobbering registers or fabricating inputs), so it is skipped when the exact
/// signature matches. Returns `0` for every other input (bare synthetic programs are unchanged).
pub fn rdna2_code_start_offset(bytes: &[u8]) -> usize {
    if bytes.len() >= XBOX_SHADER_PREAMBLE_LEN + MIN_RDNA2_INST_BYTES {
        let tail_matches = XBOX_SHADER_PREAMBLE_TAIL
            .iter()
            .enumerate()
            .all(|(i, &word)| read_inst_word(bytes, 0x18, i) == Some(word));
        let three_records_match = is_xbox_preamble_record(bytes, 0)
            && is_xbox_preamble_record(bytes, XBOX_PREAMBLE_RECORD_LEN)
            && is_xbox_preamble_record(bytes, XBOX_PREAMBLE_RECORD_LEN * 2);
        if (tail_matches || three_records_match)
            && read_u32_le(bytes, XBOX_SHADER_PREAMBLE_LEN) == Some(XBOX_SHADER_ENTRY_INST)
        {
            return XBOX_SHADER_PREAMBLE_LEN;
        }
    }
    if bytes.len() >= XBOX_SHADER_SHORT_PREAMBLE_LEN + MIN_RDNA2_INST_BYTES
        && is_xbox_preamble_record(bytes, 0)
        && is_xbox_preamble_record(bytes, XBOX_PREAMBLE_RECORD_LEN)
    {
        let at_18 = read_u32_le(bytes, XBOX_SHADER_SHORT_PREAMBLE_LEN);
        if at_18 == Some(XBOX_SHADER_ENTRY_INST)
            || (at_18.is_some_and(is_s_swappc_b64_word)
                && read_u32_le(bytes, XBOX_SHADER_SHORT_PREAMBLE_LEN + 4)
                    == Some(XBOX_SHADER_ENTRY_INST))
        {
            return XBOX_SHADER_SHORT_PREAMBLE_LEN;
        }
    }
    0
}

/// Detect well-known non-RDNA2 shader container formats (`"DXBC"`, `"SPIR-V"`) so callers
/// never silently misdecode container headers / LLVM bitcode / SPIR-V bytecode as raw RDNA2 ISA.
pub fn detect_non_rdna2_container(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= crate::dxbc::DXBC_HEADER_BYTES
        && bytes[..4] == crate::dxbc::DXBC_MAGIC
        && crate::dxbc::parse_dxbc(bytes).is_ok()
    {
        return Some("DXBC");
    }
    if bytes.len() >= crate::convert::SPIRV_HEADER_BYTES
        && bytes.len().is_multiple_of(4)
        && read_u32_le(bytes, 0) == Some(crate::convert::SPIRV_MAGIC)
        && read_u32_le(bytes, 16) == Some(0)
    {
        return Some("SPIR-V");
    }
    None
}

/// Decode all RDNA2 instructions in `bytes` up to `max_instructions` (capped by
/// [`DEFAULT_MAX_INSTRUCTIONS`]).
///
/// Decoding starts at [`rdna2_code_start_offset`] (skipping the Xbox Series preamble when
/// present); instruction offsets stay absolute within `bytes`.
///
/// Returns an empty vector when `bytes` is a recognized non-RDNA2 container (`DXBC` or `SPIR-V`),
/// preventing silent misdecoding of DXIL/SPIR-V bytes into bogus/unknown instructions.
///
/// Enforces checked instruction-word stepping, monotonic forward progress, and bounded
/// iteration so empty, odd-length, truncated, or malformed buffers can never panic or loop.
pub fn decode_program_limited(
    bytes: &[u8],
    max_instructions: Option<usize>,
) -> Vec<Rdna2Instruction> {
    if detect_non_rdna2_container(bytes).is_some() {
        return Vec::new();
    }
    let mut offset = rdna2_code_start_offset(bytes);
    if offset >= bytes.len() {
        return Vec::new();
    }

    let requested_limit = max_instructions.unwrap_or(DEFAULT_MAX_INSTRUCTIONS);
    let max_possible = bytes.len() / MIN_RDNA2_INST_BYTES;
    let limit = requested_limit
        .min(DEFAULT_MAX_INSTRUCTIONS)
        .min(max_possible);
    let est_cap = ((bytes.len() - offset) / 6 + 1).min(limit).min(65_536);
    let mut out = Vec::with_capacity(est_cap);

    while out.len() < limit {
        let Some(inst) = decode_instruction(bytes, offset) else {
            break;
        };
        let was_truncated = inst.truncated;
        let next_offset = checked_step_offset(offset, inst.size, bytes.len());
        out.push(inst);
        if was_truncated {
            break;
        }
        match next_offset {
            Some(next) => offset = next,
            None => break,
        }
    }

    out
}

/// Decode all RDNA2 instructions in `bytes`.
pub fn decode_program(bytes: &[u8]) -> Vec<Rdna2Instruction> {
    decode_program_limited(bytes, None)
}
