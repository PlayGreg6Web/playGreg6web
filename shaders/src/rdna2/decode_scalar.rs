//! Scalar RDNA2 instruction decoders (`SOPP`, `SOPC`, `SOP1`, `SOPK`, `SOP2`, `SMEM`).

use std::fmt::Write as _;

use super::opcodes::{
    smem_info, sop1_mnemonic, sop2_mnemonic, sopc_mnemonic, sopk_mnemonic, sopp_mnemonic,
};
use super::operands::{
    compute_branch_target, push_hex_u16_04, push_hex_u32_08, push_i16, read_inst_word,
    sign_extend_21, sop2_src_pair_widths, sopc_src_pair_widths, write_sdst, write_sdst_pair,
    write_sendmsg, write_sgpr_range, write_src_operand, write_ssrc_maybe_pair, write_waitcnt,
};
use super::sop1_src_is_pair_narrow_dst;
use super::types::{Rdna2Detail, Rdna2Encoding, Rdna2Instruction};

pub(super) fn decode_sopp(offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 16) & 0x7F) as u8;
    let simm16 = (w0 & 0xFFFF) as u16;
    let (mnemonic, is_branch, _) = sopp_mnemonic(op);
    let branch_target = if is_branch {
        Some(compute_branch_target(offset, simm16))
    } else {
        None
    };

    let operands = if let Some(target) = branch_target {
        let rel = simm16 as i16;
        let mut s = String::with_capacity(20);
        if target >= 0 {
            let _ = write!(s, "0x{target:04x} ({rel:+})");
        } else {
            let _ = write!(s, "{target} ({rel:+})");
        }
        s
    } else if op == 0x0C {
        let mut s = String::with_capacity(28);
        write_waitcnt(&mut s, simm16);
        s
    } else if matches!(op, 0x10 | 0x11) {
        let mut s = String::with_capacity(32);
        write_sendmsg(&mut s, simm16);
        s
    } else if matches!(op, 0x01 | 0x03 | 0x0A | 0x13 | 0x1B | 0x1C | 0x1E | 0x1F | 0x22) {
        String::new()
    } else {
        let mut s = String::with_capacity(6);
        push_hex_u16_04(&mut s, simm16);
        s
    };

    Rdna2Instruction {
        offset,
        size: 4,
        encoding: Rdna2Encoding::Sopp,
        mnemonic,
        operands,
        truncated: false,
        detail: Rdna2Detail::Sopp {
            op,
            simm16,
            branch_target,
        },
    }
}

pub(super) fn decode_sopc(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 16) & 0x7F) as u8;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u8;
    let ssrc0 = (w0 & 0xFF) as u8;
    let needs_lit = ssrc0 == 0xFF || ssrc1 == 0xFF;
    let (literal, size, truncated) = if needs_lit {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let mnemonic = sopc_mnemonic(op);
    let (src0_is_64, src1_is_64) = sopc_src_pair_widths(op);
    let mut operands = String::with_capacity(20);
    write_ssrc_maybe_pair(&mut operands, ssrc0, literal, src0_is_64);
    operands.push_str(", ");
    write_ssrc_maybe_pair(&mut operands, ssrc1, literal, src1_is_64);

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Sopc,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Sopc {
            op,
            ssrc0,
            ssrc1,
            literal,
        },
    }
}

pub(super) fn decode_sop1(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let op = ((w0 >> 8) & 0xFF) as u8;
    let ssrc0 = (w0 & 0xFF) as u8;
    let needs_lit = ssrc0 == 0xFF;
    let (literal, size, truncated) = if needs_lit {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let (mnemonic, is_64) = sop1_mnemonic(op);
    let src_is_pair = sop1_src_is_pair_narrow_dst(op);
    let mut operands = String::with_capacity(20);
    if op == 0x1F {
        // s_getpc_b64 sdst
        if is_64 {
            write_sdst_pair(&mut operands, sdst);
        } else {
            write_sdst(&mut operands, sdst);
        }
    } else if op == 0x20 || op == 0x22 {
        // s_setpc_b64 ssrc0 / s_rfe_b64 ssrc0
        write_src_operand(&mut operands, u16::from(ssrc0), literal);
    } else {
        if is_64 {
            write_sdst_pair(&mut operands, sdst);
        } else {
            write_sdst(&mut operands, sdst);
        }
        operands.push_str(", ");
        write_ssrc_maybe_pair(&mut operands, ssrc0, literal, src_is_pair);
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Sop1,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Sop1 {
            op,
            sdst,
            ssrc0,
            literal,
        },
    }
}

pub(super) fn decode_sopk(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 23) & 0x1F) as u8;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let simm16 = (w0 & 0xFFFF) as u16;
    let (mnemonic, has_imm32, is_branch) = sopk_mnemonic(op);

    let (literal, size, truncated) = if has_imm32 {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let branch_target = if is_branch {
        Some(compute_branch_target(offset, simm16))
    } else {
        None
    };

    let mut operands = String::with_capacity(24);
    if has_imm32 {
        operands.push_str("hwreg(");
        push_hex_u16_04(&mut operands, simm16);
        operands.push_str("), ");
        match literal {
            Some(lit) => push_hex_u32_08(&mut operands, lit),
            None => operands.push_str("<lit>"),
        }
    } else {
        if op == 0x16 {
            write_sdst_pair(&mut operands, sdst);
        } else {
            write_sdst(&mut operands, sdst);
        }
        operands.push_str(", ");
        if let Some(target) = branch_target {
            let rel = simm16 as i16;
            if target >= 0 {
                let _ = write!(operands, "0x{target:04x} ({rel:+})");
            } else {
                let _ = write!(operands, "{target} ({rel:+})");
            }
        } else if matches!(op, 0x17..=0x1A) {
            push_hex_u16_04(&mut operands, simm16);
        } else {
            push_i16(&mut operands, simm16 as i16);
        }
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Sopk,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Sopk {
            op,
            sdst,
            simm16,
            literal,
            branch_target,
        },
    }
}

pub(super) fn decode_sop2(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 23) & 0x7F) as u8;
    let sdst = ((w0 >> 16) & 0x7F) as u8;
    let ssrc1 = ((w0 >> 8) & 0xFF) as u8;
    let ssrc0 = (w0 & 0xFF) as u8;
    let needs_lit = ssrc0 == 0xFF || ssrc1 == 0xFF;
    let (literal, size, truncated) = if needs_lit {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let (mnemonic, is_64) = sop2_mnemonic(op);
    let (src0_is_64, src1_is_64) = sop2_src_pair_widths(op);
    let mut operands = String::with_capacity(28);
    if is_64 {
        write_sdst_pair(&mut operands, sdst);
    } else {
        write_sdst(&mut operands, sdst);
    }
    operands.push_str(", ");
    write_ssrc_maybe_pair(&mut operands, ssrc0, literal, src0_is_64);
    operands.push_str(", ");
    write_ssrc_maybe_pair(&mut operands, ssrc1, literal, src1_is_64);

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Sop2,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Sop2 {
            op,
            sdst,
            ssrc0,
            ssrc1,
            literal,
        },
    }
}

pub(super) fn decode_smem(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 18) & 0xFF) as u8;
    let glc = ((w0 >> 16) & 0x1) != 0;
    let dlc = ((w0 >> 14) & 0x1) != 0;
    let sdata = ((w0 >> 6) & 0x7F) as u8;
    let sbase = (w0 & 0x3F) as u8;
    let (mnemonic, sdata_count, is_buffer) = smem_info(op);

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let soffset = ((w1 >> 25) & 0x7F) as u8;
    let byte_offset = sign_extend_21(w1 & 0x001F_FFFF);
    let base_reg = sbase.saturating_mul(2);
    let base_count = if is_buffer { 4 } else { 2 };

    let operands = if sdata_count == 0 {
        String::new()
    } else {
        let mut s = String::with_capacity(32);
        write_sgpr_range(&mut s, sdata, sdata_count);
        s.push_str(", ");
        write_sgpr_range(&mut s, base_reg, base_count);
        if soffset != 0x7D && !truncated {
            s.push_str(", ");
            write_sdst(&mut s, soffset);
        }
        if byte_offset != 0 || soffset == 0x7D {
            let _ = write!(s, ", {byte_offset:#x}");
        }
        if glc {
            s.push_str(" glc");
        }
        if dlc {
            s.push_str(" dlc");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Smem,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Smem {
            op,
            sdata,
            sbase,
            soffset,
            offset: byte_offset,
            glc,
            dlc,
        },
    }
}
