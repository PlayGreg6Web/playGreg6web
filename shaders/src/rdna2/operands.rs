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

/// Append a decimal `u8` (`0..=255`) directly into `out` without `std::fmt` overhead.
#[inline]
pub(super) fn push_u8(out: &mut String, v: u8) {
    if v < 10 {
        out.push((b'0' + v) as char);
    } else if v < 100 {
        let buf = [b'0' + (v / 10), b'0' + (v % 10)];
        out.push_str(std::str::from_utf8(&buf).expect("ASCII digits"));
    } else {
        let buf = [b'0' + (v / 100), b'0' + ((v / 10) % 10), b'0' + (v % 10)];
        out.push_str(std::str::from_utf8(&buf).expect("ASCII digits"));
    }
}

/// Append a decimal `u16` (`0..=65535`) directly into `out` without `std::fmt` overhead.
#[inline]
pub(super) fn push_u16(out: &mut String, mut v: u16) {
    if v < 256 {
        push_u8(out, v as u8);
        return;
    }
    let mut buf = [0u8; 5];
    let mut pos = 5usize;
    while v > 0 {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.push_str(std::str::from_utf8(&buf[pos..]).expect("ASCII digits"));
}

/// Append a signed decimal `i16` (`-32768..=32767`) directly into `out`.
#[inline]
pub(super) fn push_i16(out: &mut String, v: i16) {
    if v < 0 {
        out.push('-');
    }
    push_u16(out, v.unsigned_abs());
}

/// Append `0x{:04x}` directly into `out` without `std::fmt` overhead.
#[inline]
pub(super) fn push_hex_u16_04(out: &mut String, v: u16) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [
        b'0',
        b'x',
        HEX[((v >> 12) & 0xF) as usize],
        HEX[((v >> 8) & 0xF) as usize],
        HEX[((v >> 4) & 0xF) as usize],
        HEX[(v & 0xF) as usize],
    ];
    out.push_str(std::str::from_utf8(&buf).expect("ASCII hex"));
}

/// Append `0x{:08x}` directly into `out` without `std::fmt` overhead.
#[inline]
pub(super) fn push_hex_u32_08(out: &mut String, v: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let buf = [
        b'0',
        b'x',
        HEX[((v >> 28) & 0xF) as usize],
        HEX[((v >> 24) & 0xF) as usize],
        HEX[((v >> 20) & 0xF) as usize],
        HEX[((v >> 16) & 0xF) as usize],
        HEX[((v >> 12) & 0xF) as usize],
        HEX[((v >> 8) & 0xF) as usize],
        HEX[((v >> 4) & 0xF) as usize],
        HEX[(v & 0xF) as usize],
    ];
    out.push_str(std::str::from_utf8(&buf).expect("ASCII hex"));
}

/// Append a VGPR operand (`v{reg}`) directly into `out`.
#[inline]
pub(super) fn push_vgpr(out: &mut String, reg: u8) {
    out.push('v');
    push_u8(out, reg);
}

/// Append a 7-bit scalar destination register (`sdst`) directly into `out`.
pub(super) fn write_sdst(out: &mut String, sdst: u8) {
    match sdst {
        0..=105 => {
            out.push('s');
            push_u8(out, sdst);
        }
        106 => out.push_str("vcc_lo"),
        107 => out.push_str("vcc_hi"),
        108..=123 => {
            out.push_str("ttmp");
            push_u8(out, sdst - 108);
        }
        124 => out.push_str("m0"),
        125 => out.push_str("null"),
        126 => out.push_str("exec_lo"),
        127 => out.push_str("exec_hi"),
        other => {
            out.push_str("s_unk_");
            push_u8(out, other);
        }
    }
}

/// Append a 64-bit SGPR pair destination (`s[lo:hi]` or special 64-bit pair) directly into `out`.
pub(super) fn write_sdst_pair(out: &mut String, sdst: u8) {
    match sdst {
        0..=104 => {
            out.push_str("s[");
            push_u8(out, sdst);
            out.push(':');
            push_u8(out, sdst + 1);
            out.push(']');
        }
        106 => out.push_str("vcc"),
        125 => out.push_str("null"),
        126 => out.push_str("exec"),
        other => write_sdst(out, other),
    }
}

/// Append an SGPR range `s[base:base+count-1]` (or single `sN` when `count == 1`) directly into `out`.
pub(super) fn write_sgpr_range(out: &mut String, base: u8, count: u8) {
    if count <= 1 {
        write_sdst(out, base);
    } else if base <= 105 && base.saturating_add(count - 1) <= 105 {
        out.push_str("s[");
        push_u8(out, base);
        out.push(':');
        push_u8(out, base + count - 1);
        out.push(']');
    } else if base == 106 && count == 2 {
        out.push_str("vcc");
    } else if base == 126 && count == 2 {
        out.push_str("exec");
    } else if base == 125 {
        out.push_str("null");
    } else {
        out.push_str("s[");
        push_u8(out, base);
        out.push(':');
        push_u8(out, base.saturating_add(count - 1));
        out.push(']');
    }
}

/// Append a 9-bit source operand (covers 8-bit `ssrc` as well as `v0..v255` at `256..511`) into `out`.
pub(super) fn write_src_operand(out: &mut String, src: u16, literal: Option<u32>) {
    match src {
        0..=105 => {
            out.push('s');
            push_u8(out, src as u8);
        }
        106 => out.push_str("vcc_lo"),
        107 => out.push_str("vcc_hi"),
        108..=123 => {
            out.push_str("ttmp");
            push_u8(out, (src - 108) as u8);
        }
        124 => out.push_str("m0"),
        125 => out.push_str("null"),
        126 => out.push_str("exec_lo"),
        127 => out.push_str("exec_hi"),
        128..=192 => push_u8(out, (src - 128) as u8),
        193..=208 => {
            out.push('-');
            push_u8(out, (src - 192) as u8);
        }
        240 => out.push_str("0.5"),
        241 => out.push_str("-0.5"),
        242 => out.push_str("1.0"),
        243 => out.push_str("-1.0"),
        244 => out.push_str("2.0"),
        245 => out.push_str("-2.0"),
        246 => out.push_str("4.0"),
        247 => out.push_str("-4.0"),
        248 => out.push_str("0.15915494"),
        251 => out.push_str("src_vccz"),
        252 => out.push_str("src_execz"),
        253 => out.push_str("src_scc"),
        254 => out.push_str("src_lds_direct"),
        255 => match literal {
            Some(lit) => push_hex_u32_08(out, lit),
            None => out.push_str("<lit>"),
        },
        0xF9 => out.push_str("sdwa"),
        0xFA => out.push_str("dpp16"),
        0xE9 => out.push_str("dpp8"),
        0xEA => out.push_str("dpp8fi"),
        256..=511 => {
            out.push('v');
            push_u8(out, (src - 256) as u8);
        }
        other => {
            out.push_str("src_");
            push_u16(out, other);
        }
    }
}

/// Append a VOP3 source operand with optional `abs` (`|x|`) and `neg` (`-x`) modifiers into `out`.
pub(super) fn write_vop3_src(
    out: &mut String,
    src: u16,
    literal: Option<u32>,
    abs: bool,
    neg: bool,
) {
    if neg {
        out.push('-');
    }
    if abs {
        out.push('|');
    }
    write_src_operand(out, src, literal);
    if abs {
        out.push('|');
    }
}

/// Append an 8-bit scalar source, as a 64-bit SGPR pair (`s[n:n+1]`, `vcc`, `exec`) when
/// `is_pair` is set and the operand names a register pair; constants/literals stay scalar.
pub(super) fn write_ssrc_maybe_pair(
    out: &mut String,
    src: u8,
    literal: Option<u32>,
    is_pair: bool,
) {
    if is_pair && (src <= 104 || matches!(src, 106 | 126)) {
        write_sdst_pair(out, src);
    } else {
        write_src_operand(out, u16::from(src), literal);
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

pub(super) fn write_waitcnt(out: &mut String, simm16: u16) {
    let vmcnt = ((simm16 & 0xF) | (((simm16 >> 14) & 0x3) << 4)) as u8;
    let expcnt = ((simm16 >> 4) & 0x7) as u8;
    let lgkmcnt = ((simm16 >> 8) & 0x3F) as u8;
    let mut wrote = false;
    if vmcnt != 0x3F {
        out.push_str("vmcnt(");
        push_u8(out, vmcnt);
        out.push(')');
        wrote = true;
    }
    if expcnt != 0x7 {
        if wrote {
            out.push(' ');
        }
        out.push_str("expcnt(");
        push_u8(out, expcnt);
        out.push(')');
        wrote = true;
    }
    if lgkmcnt != 0x3F {
        if wrote {
            out.push(' ');
        }
        out.push_str("lgkmcnt(");
        push_u8(out, lgkmcnt);
        out.push(')');
        wrote = true;
    }
    if !wrote {
        out.push('0');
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

/// Append an `s_sendmsg` / `s_sendmsghalt` `simm16` operand into `out`.
pub(super) fn write_sendmsg(out: &mut String, simm16: u16) {
    let msg_id = sendmsg_id(simm16);
    let op = ((simm16 >> 4) & 0x7) as u8;
    let stream = ((simm16 >> 8) & 0x3) as u8;
    match msg_id {
        SENDMSG_ID_INTERRUPT => out.push_str("sendmsg(MSG_INTERRUPT)"),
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
                _ => {
                    push_hex_u16_04(out, simm16);
                    return;
                }
            };
            out.push_str("sendmsg(");
            out.push_str(msg_name);
            out.push_str(", ");
            out.push_str(op_name);
            if stream != 0 {
                out.push_str(", ");
                push_u8(out, stream);
            }
            out.push(')');
        }
        SENDMSG_ID_GS_ALLOC_REQ => out.push_str("sendmsg(MSG_GS_ALLOC_REQ)"),
        SENDMSG_ID_GET_DOORBELL => out.push_str("sendmsg(MSG_GET_DOORBELL)"),
        SENDMSG_ID_SYSMSG => {
            out.push_str("sendmsg(MSG_SYSMSG, ");
            push_u8(out, op);
            out.push(')');
        }
        _ => push_hex_u16_04(out, simm16),
    }
}

/// Format an `s_sendmsg` / `s_sendmsghalt` `simm16` operand into sanitized GFX10.3 assembly text.
pub fn format_sendmsg(simm16: u16) -> String {
    let mut out = String::with_capacity(32);
    write_sendmsg(&mut out, simm16);
    out
}
