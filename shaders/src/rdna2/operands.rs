//! Low-level instruction word readers, bounds guards, operand formatters, and `s_sendmsg` helpers.

use super::types::Rdna2SendMsgInfo;

// ---------------------------------------------------------------------------
// Low-level decoding helpers & bounds/stepping guards
// ---------------------------------------------------------------------------

/// Minimum size in bytes of any encoded RDNA2 instruction (one 32-bit dword).
pub const MIN_RDNA2_INST_BYTES: usize = 4;

/// Maximum size in bytes of any encoded RDNA2 instruction (64-bit `MIMG` + 3 NSA dwords).
pub const MAX_RDNA2_INST_BYTES: usize = 20;

/// Default hard upper bound on decoded instructions per program to prevent unbounded
/// work or memory growth on adversarial or corrupted shader blobs (1M instructions = 4+ MiB).
pub const DEFAULT_MAX_INSTRUCTIONS: usize = 1_048_576;

pub(super) fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(MIN_RDNA2_INST_BYTES)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

/// Read the `word_index`-th 32-bit little-endian instruction word starting at `offset`
/// using overflow-checked byte arithmetic and bounds-checked slice access.
pub(super) fn read_inst_word(bytes: &[u8], offset: usize, word_index: usize) -> Option<u32> {
    let byte_delta = word_index.checked_mul(MIN_RDNA2_INST_BYTES)?;
    let word_offset = offset.checked_add(byte_delta)?;
    read_u32_le(bytes, word_offset)
}

/// Advance an instruction byte cursor while guaranteeing strict forward progress
/// (`next > offset`), valid 4-byte-aligned RDNA2 instruction sizing, overflow safety,
/// and `next <= buf_len`.
pub(super) fn checked_step_offset(offset: usize, inst_size: usize, buf_len: usize) -> Option<usize> {
    let step = if (MIN_RDNA2_INST_BYTES..=MAX_RDNA2_INST_BYTES).contains(&inst_size)
        && inst_size % MIN_RDNA2_INST_BYTES == 0
    {
        inst_size
    } else {
        MIN_RDNA2_INST_BYTES
    };
    let next = offset.checked_add(step)?;
    if next <= offset || next > buf_len {
        return None;
    }
    Some(next)
}

/// Compute relative SOPP/SOPK branch target byte offset: `pc + 4 + sext(simm16) * 4`.
pub(super) fn compute_branch_target(offset: usize, simm16: u16) -> i64 {
    let base = i64::try_from(offset).unwrap_or(i64::MAX);
    let rel_dwords = i64::from(simm16 as i16);
    base.saturating_add(4)
        .saturating_add(rel_dwords.saturating_mul(4))
}

/// Sign-extend a 21-bit signed SMEM offset to `i32`.
pub(super) fn sign_extend_21(raw: u32) -> i32 {
    let masked = raw & 0x001F_FFFF;
    if (masked & 0x0010_0000) != 0 {
        (masked | 0xFFE0_0000) as i32
    } else {
        masked as i32
    }
}

/// Sign-extend a 12-bit signed FLAT/GLOBAL/SCRATCH offset to `i16`.
pub(super) fn sign_extend_12(raw: u16) -> i16 {
    let masked = raw & 0x0FFF;
    if (masked & 0x0800) != 0 {
        (masked | 0xF000) as i16
    } else {
        masked as i16
    }
}

/// Whether a 9-bit vector/scalar source operand consumes an extra 32-bit word
/// (`0xFF` literal constant, `0xF9` SDWA, `0xFA` DPP16, `0xE9` DPP8, `0xEA` DPP8FI).
pub(super) const fn src_uses_extra_word(src: u16) -> bool {
    matches!(src, 0xFF | 0xF9 | 0xFA | 0xE9 | 0xEA)
}

/// Format a 7-bit scalar destination register (`sdst`).
pub(super) fn format_sdst(sdst: u8) -> String {
    match sdst {
        0..=105 => format!("s{sdst}"),
        106 => "vcc_lo".to_string(),
        107 => "vcc_hi".to_string(),
        108..=123 => format!("ttmp{}", sdst - 108),
        124 => "m0".to_string(),
        125 => "null".to_string(),
        126 => "exec_lo".to_string(),
        127 => "exec_hi".to_string(),
        other => format!("s_unk_{other}"),
    }
}

/// Format a 64-bit SGPR pair destination (`s[lo:hi]` or special 64-bit pair).
pub(super) fn format_sdst_pair(sdst: u8) -> String {
    match sdst {
        0..=104 => format!("s[{}:{}]", sdst, sdst + 1),
        106 => "vcc".to_string(),
        125 => "null".to_string(),
        126 => "exec".to_string(),
        other => format_sdst(other),
    }
}

/// Format an SGPR range `s[base:base+count-1]` (or single `sN` when `count == 1`).
pub(super) fn format_sgpr_range(base: u8, count: u8) -> String {
    if count <= 1 {
        format_sdst(base)
    } else if base <= 105 && base.saturating_add(count - 1) <= 105 {
        format!("s[{}:{}]", base, base + count - 1)
    } else if base == 106 && count == 2 {
        "vcc".to_string()
    } else if base == 126 && count == 2 {
        "exec".to_string()
    } else if base == 125 {
        "null".to_string()
    } else {
        format!("s[{}:{}]", base, base.saturating_add(count - 1))
    }
}

/// Format a 9-bit source operand (covers 8-bit `ssrc` as well as `v0..v255` at `256..511`).
pub(super) fn format_src_operand(src: u16, literal: Option<u32>) -> String {
    match src {
        0..=105 => format!("s{src}"),
        106 => "vcc_lo".to_string(),
        107 => "vcc_hi".to_string(),
        108..=123 => format!("ttmp{}", src - 108),
        124 => "m0".to_string(),
        125 => "null".to_string(),
        126 => "exec_lo".to_string(),
        127 => "exec_hi".to_string(),
        128..=192 => format!("{}", src - 128),
        193..=208 => format!("-{}", src - 192),
        240 => "0.5".to_string(),
        241 => "-0.5".to_string(),
        242 => "1.0".to_string(),
        243 => "-1.0".to_string(),
        244 => "2.0".to_string(),
        245 => "-2.0".to_string(),
        246 => "4.0".to_string(),
        247 => "-4.0".to_string(),
        248 => "0.15915494".to_string(),
        251 => "src_vccz".to_string(),
        252 => "src_execz".to_string(),
        253 => "src_scc".to_string(),
        254 => "src_lds_direct".to_string(),
        255 => match literal {
            Some(lit) => format!("0x{lit:08x}"),
            None => "<lit>".to_string(),
        },
        0xF9 => "sdwa".to_string(),
        0xFA => "dpp16".to_string(),
        0xE9 => "dpp8".to_string(),
        0xEA => "dpp8fi".to_string(),
        256..=511 => format!("v{}", src - 256),
        other => format!("src_{other}"),
    }
}

/// Format a VOP3 source operand with optional `abs` (`|x|`) and `neg` (`-x`) modifiers.
pub(super) fn format_vop3_src(src: u16, literal: Option<u32>, abs: bool, neg: bool) -> String {
    let base = format_src_operand(src, literal);
    match (neg, abs) {
        (true, true) => format!("-|{base}|"),
        (true, false) => format!("-{base}"),
        (false, true) => format!("|{base}|"),
        (false, false) => base,
    }
}

/// Format an 8-bit scalar source, as a 64-bit SGPR pair (`s[n:n+1]`, `vcc`, `exec`) when
/// `is_pair` is set and the operand names a register pair; constants/literals stay scalar.
pub(super) fn format_ssrc_maybe_pair(src: u8, literal: Option<u32>, is_pair: bool) -> String {
    if is_pair && (src <= 104 || matches!(src, 106 | 126)) {
        format_sdst_pair(src)
    } else {
        format_src_operand(u16::from(src), literal)
    }
}

/// Which SOP2 sources are 64-bit SGPR pairs: `(src0_is_64, src1_is_64)`.
///
/// Bitwise/select `*_b64` ops read two pairs; 64-bit shifts and `s_bfe_*64` read a 64-bit
/// `src0` plus a 32-bit shift/field operand in `src1`; `s_bfm_b64` reads two 32-bit sources.
pub(crate) const fn sop2_src_pair_widths(op: u8) -> (bool, bool) {
    match op {
        0x0B | 0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D => (true, true),
        0x1F | 0x21 | 0x23 | 0x29 | 0x2A => (true, false),
        _ => (false, false),
    }
}

/// Whether an SOP1 opcode reads a 64-bit SGPR pair (`s[n:n+1]`, `vcc`, `exec`) in `ssrc0`
/// while writing a 32-bit scalar result (`s_bcnt*_i32_b64`, `s_ff*_i32_b64`, `s_flbit_i32_*64`).
pub(crate) const fn sop1_src_is_pair_narrow_dst(op: u8) -> bool {
    matches!(op, 0x0E | 0x10 | 0x12 | 0x14 | 0x16 | 0x18)
}

/// Which SOPC sources are 64-bit SGPR pairs: `(src0_is_64, src1_is_64)`.
///
/// `s_bitcmp{0,1}_b64` test a bit of a 64-bit `src0` (32-bit bit index in `src1`);
/// `s_cmp_{eq,lg}_u64` compare two 64-bit pairs.
pub(crate) const fn sopc_src_pair_widths(op: u8) -> (bool, bool) {
    match op {
        0x0E | 0x0F => (true, false),
        0x12 | 0x13 => (true, true),
        _ => (false, false),
    }
}

pub(super) fn format_waitcnt(simm16: u16) -> String {
    let vmcnt = (simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4);
    let expcnt = (simm16 >> 4) & 0x7;
    let lgkmcnt = (simm16 >> 8) & 0x3F;
    let mut parts = Vec::new();
    if vmcnt != 0x3F {
        parts.push(format!("vmcnt({vmcnt})"));
    }
    if expcnt != 0x7 {
        parts.push(format!("expcnt({expcnt})"));
    }
    if lgkmcnt != 0x3F {
        parts.push(format!("lgkmcnt({lgkmcnt})"));
    }
    if parts.is_empty() {
        "0".to_string()
    } else {
        parts.join(" ")
    }
}

/// GFX10.3 `s_sendmsg` message IDs (`simm16[3:0]`).
pub const SENDMSG_ID_INTERRUPT: u8 = 1;
pub const SENDMSG_ID_GS: u8 = 2;
pub const SENDMSG_ID_GS_DONE: u8 = 3;
pub const SENDMSG_ID_GS_ALLOC_REQ: u8 = 9;
pub const SENDMSG_ID_GET_DOORBELL: u8 = 10;
pub const SENDMSG_ID_SYSMSG: u8 = 15;

/// Extract the 4-bit message ID (`simm16[3:0]`) from an `s_sendmsg` / `s_sendmsghalt` immediate.
#[inline]
pub const fn sendmsg_id(simm16: u16) -> u8 {
    (simm16 & 0x000F) as u8
}

/// Decode all GFX10.3 `s_sendmsg` / `s_sendmsghalt` immediate fields (`msg_id`, `op`, `stream`).
#[inline]
pub const fn decode_sendmsg(simm16: u16, is_halt: bool) -> Rdna2SendMsgInfo {
    let msg_id = sendmsg_id(simm16);
    let op = ((simm16 >> 4) & 0x7) as u8;
    let stream = ((simm16 >> 8) & 0x3) as u8;
    Rdna2SendMsgInfo {
        msg_id,
        op,
        stream,
        is_halt,
        is_gs_alloc_req: msg_id == SENDMSG_ID_GS_ALLOC_REQ,
        is_gs_done: msg_id == SENDMSG_ID_GS_DONE,
    }
}

/// Format an `s_sendmsg` / `s_sendmsghalt` `simm16` operand into sanitized GFX10.3 assembly text.
pub fn format_sendmsg(simm16: u16) -> String {
    let msg_id = sendmsg_id(simm16);
    let op = ((simm16 >> 4) & 0x7) as u8;
    let stream = ((simm16 >> 8) & 0x3) as u8;
    match msg_id {
        SENDMSG_ID_INTERRUPT => "sendmsg(MSG_INTERRUPT)".to_string(),
        SENDMSG_ID_GS | SENDMSG_ID_GS_DONE => {
            let msg_name = if msg_id == SENDMSG_ID_GS {
                "MSG_GS"
            } else {
                "MSG_GS_DONE"
            };
            let op_name = match op {
                0 => "GS_OP_NOP",
                1 => "GS_OP_CUT",
                2 => "GS_OP_EMIT",
                3 => "GS_OP_EMIT_CUT",
                _ => return format!("0x{simm16:04x}"),
            };
            if stream == 0 {
                format!("sendmsg({msg_name}, {op_name})")
            } else {
                format!("sendmsg({msg_name}, {op_name}, {stream})")
            }
        }
        SENDMSG_ID_GS_ALLOC_REQ => "sendmsg(MSG_GS_ALLOC_REQ)".to_string(),
        SENDMSG_ID_GET_DOORBELL => "sendmsg(MSG_GET_DOORBELL)".to_string(),
        SENDMSG_ID_SYSMSG => format!("sendmsg(MSG_SYSMSG, {op})"),
        _ => format!("0x{simm16:04x}"),
    }
}
