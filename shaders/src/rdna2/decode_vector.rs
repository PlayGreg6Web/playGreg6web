//! Vector ALU and interpolation RDNA2 decoders (`VOP1`, `VOPC`, `VOP2`, `VOP3`, `VOP3P`, `VINTRP`).

use super::opcodes::{
    decode_vop3_interp_attr, vop1_mnemonic, vop2_info, vop2_is_co_ci, vop3_info,
    vop3_is_interp_f16, vop3p_mnemonic, vop3p_num_srcs, vopc_mnemonic,
};
use super::operands::{
    push_hex_u32_08, push_u8, push_vgpr, read_inst_word, src_uses_extra_word, write_sdst,
    write_src_operand, write_vop3_src,
};
use super::types::{Rdna2Detail, Rdna2Encoding, Rdna2Instruction};

#[inline]
fn write_vop3p_bitmask(out: &mut String, label: &str, mask: u8, num_srcs: u8) {
    out.push_str(label);
    out.push((b'0' + (mask & 1)) as char);
    out.push(',');
    out.push((b'0' + ((mask >> 1) & 1)) as char);
    if num_srcs >= 3 {
        out.push(',');
        out.push((b'0' + ((mask >> 2) & 1)) as char);
    }
    out.push(']');
}

pub(super) fn decode_vop1(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let op = ((w0 >> 9) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let needs_extra = src_uses_extra_word(src0);
    let (literal, size, truncated) = if needs_extra {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let mnemonic = vop1_mnemonic(op);
    let operands = if op == 0x00 || op == 0x1B || op == 0x41 {
        String::new()
    } else {
        let mut s = String::with_capacity(20);
        if op == 0x02 {
            // v_readfirstlane_b32 sdst, vsrc0
            write_sdst(&mut s, vdst & 0x7F);
        } else {
            push_vgpr(&mut s, vdst);
        }
        s.push_str(", ");
        write_src_operand(&mut s, src0, literal);
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Vop1,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Vop1 {
            op,
            vdst,
            src0,
            literal,
        },
    }
}

pub(super) fn decode_vopc(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 17) & 0xFF) as u8;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let needs_extra = src_uses_extra_word(src0);
    let (literal, size, truncated) = if needs_extra {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let mnemonic = vopc_mnemonic(op);
    let mut operands = String::with_capacity(24);
    if (op & 0x10) != 0 {
        operands.push_str("exec");
    } else if src0 == 0xF9
        && let Some(w1) = literal
        && ((w1 >> 15) & 1) != 0
    {
        let sdst = ((w1 >> 8) & 0x7F) as u8;
        if sdst == 106 {
            operands.push_str("vcc");
        } else {
            operands.push('s');
            push_u8(&mut operands, sdst);
        }
    } else {
        operands.push_str("vcc");
    }
    operands.push_str(", ");
    write_src_operand(&mut operands, src0, literal);
    operands.push_str(", ");
    push_vgpr(&mut operands, vsrc1);

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Vopc,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Vopc {
            op,
            vsrc1,
            src0,
            literal,
        },
    }
}

pub(super) fn decode_vop2(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 25) & 0x3F) as u8;
    let vdst = ((w0 >> 17) & 0xFF) as u8;
    let vsrc1 = ((w0 >> 9) & 0xFF) as u8;
    let src0 = (w0 & 0x1FF) as u16;
    let (mnemonic, always_lit) = vop2_info(op);
    let needs_extra = always_lit || src_uses_extra_word(src0);

    let (literal, size, truncated) = if needs_extra {
        match read_inst_word(bytes, offset, 1) {
            Some(lit) => (Some(lit), 8, false),
            None => (None, 4, true),
        }
    } else {
        (None, 4, false)
    };

    let mut operands = String::with_capacity(if always_lit { 32 } else { 24 });
    push_vgpr(&mut operands, vdst);
    if always_lit {
        operands.push_str(", ");
        write_src_operand(&mut operands, src0, None);
        if matches!(op, 0x20 | 0x2C | 0x37) {
            // v_madmk_f32 / v_fmamk_f32 / v_fmamk_f16: vdst, src0, K, vsrc1
            operands.push_str(", ");
            match literal {
                Some(lit) => push_hex_u32_08(&mut operands, lit),
                None => operands.push_str("<lit>"),
            }
            operands.push_str(", ");
            push_vgpr(&mut operands, vsrc1);
        } else {
            // v_madak_f32 / v_fmaak_f32 / v_fmaak_f16: vdst, src0, vsrc1, K
            operands.push_str(", ");
            push_vgpr(&mut operands, vsrc1);
            operands.push_str(", ");
            match literal {
                Some(lit) => push_hex_u32_08(&mut operands, lit),
                None => operands.push_str("<lit>"),
            }
        }
    } else if matches!(op, 0x00 | 0x01) {
        // v_cndmask_b32 vdst, src0, vsrc1, vcc
        operands.push_str(", ");
        write_src_operand(&mut operands, src0, literal);
        operands.push_str(", ");
        push_vgpr(&mut operands, vsrc1);
        operands.push_str(", vcc");
    } else if vop2_is_co_ci(op) {
        // v_{add,sub,subrev}_co_ci_u32 vdst, vcc, src0, vsrc1, vcc (carry-out, carry-in)
        operands.push_str(", vcc, ");
        write_src_operand(&mut operands, src0, literal);
        operands.push_str(", ");
        push_vgpr(&mut operands, vsrc1);
        operands.push_str(", vcc");
    } else {
        operands.push_str(", ");
        write_src_operand(&mut operands, src0, literal);
        operands.push_str(", ");
        push_vgpr(&mut operands, vsrc1);
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Vop2,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Vop2 {
            op,
            vdst,
            vsrc1,
            src0,
            literal,
        },
    }
}

pub(super) fn decode_vop3(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 16) & 0x3FF) as u16;
    let clamp = ((w0 >> 15) & 0x1) != 0;
    let op_sel = ((w0 >> 11) & 0xF) as u8;
    let abs_or_sdst_raw = ((w0 >> 8) & 0x7F) as u8;
    let vdst = (w0 & 0xFF) as u8;

    let (mnemonic, num_srcs, is_vop3b) = vop3_info(op);
    let (abs, sdst) = if is_vop3b {
        (0u8, Some(abs_or_sdst_raw))
    } else {
        (abs_or_sdst_raw & 0x7, None)
    };

    let (w1, mut size, mut truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8usize, false),
        None => (0, 4usize, true),
    };

    let neg = ((w1 >> 29) & 0x7) as u8;
    let omod = ((w1 >> 27) & 0x3) as u8;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src0 = (w1 & 0x1FF) as u16;

    let is_interp_f16 = vop3_is_interp_f16(op);
    // In GFX10.3 / Xbox Series Scarlett, `v_nop_e64` (`VOP3 op=0x180`) is used as a 3-dword
    // metadata carrier with `src2 = 0xFF` (literal constant in the 3rd dword) even though
    // `v_nop` takes no real ALU operands. Always consume the literal word when `op == 0x180`
    // encodes `0xFF` in `src0`, `src1`, or `src2`.
    let uses_lit = !truncated
        && ((!is_interp_f16 && src0 == 0xFF)
            || ((num_srcs >= 2 || op == 0x180) && src1 == 0xFF)
            || ((num_srcs >= 3 || op == 0x180) && src2 == 0xFF));
    let literal = if uses_lit {
        match read_inst_word(bytes, offset, 2) {
            Some(lit) => {
                size = 12;
                Some(lit)
            }
            None => {
                truncated = true;
                None
            }
        }
    } else {
        None
    };

    let mut operands = String::with_capacity(32);
    if op <= 0xFF || op == 0x360 || op == 0x182 {
        // VOPC promoted to VOP3 / v_readlane_b32 / v_readfirstlane_b32 write SGPR in vdst[6:0]
        write_sdst(&mut operands, vdst & 0x7F);
    } else if let Some(sd) = sdst {
        push_vgpr(&mut operands, vdst);
        operands.push_str(", ");
        write_sdst(&mut operands, sd);
    } else {
        push_vgpr(&mut operands, vdst);
    }

    if !truncated {
        if is_interp_f16 {
            let (attr, attrchan, high) = decode_vop3_interp_attr(src0);
            let chan = match attrchan {
                0 => 'x',
                1 => 'y',
                2 => 'z',
                _ => 'w',
            };
            operands.push_str(", ");
            write_vop3_src(&mut operands, src1, literal, (abs & 2) != 0, (neg & 2) != 0);
            operands.push_str(", attr");
            push_u8(&mut operands, attr);
            operands.push('.');
            operands.push(chan);
            if num_srcs >= 3 {
                operands.push_str(", ");
                write_vop3_src(&mut operands, src2, literal, (abs & 4) != 0, (neg & 4) != 0);
            }
            if high {
                operands.push_str(" high");
            }
            if op == 0x35A && (op_sel & 0x8) != 0 {
                operands.push_str(" op_sel:[0,0,0,1]");
            }
        } else {
            operands.push_str(", ");
            write_vop3_src(&mut operands, src0, literal, (abs & 1) != 0, (neg & 1) != 0);
            if num_srcs >= 2 {
                operands.push_str(", ");
                write_vop3_src(&mut operands, src1, literal, (abs & 2) != 0, (neg & 2) != 0);
            }
            if num_srcs >= 3 {
                operands.push_str(", ");
                write_vop3_src(&mut operands, src2, literal, (abs & 4) != 0, (neg & 4) != 0);
            }
        }
        if clamp {
            operands.push_str(" clamp");
        }
        match omod {
            1 => operands.push_str(" mul:2"),
            2 => operands.push_str(" mul:4"),
            3 => operands.push_str(" div:2"),
            _ => {}
        }
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Vop3,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Vop3 {
            op,
            vdst,
            sdst,
            src0,
            src1,
            src2,
            clamp,
            omod,
            abs,
            neg,
            op_sel,
            literal,
        },
    }
}

pub(super) fn decode_vop3p(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 16) & 0x7F) as u8;
    let clamp = ((w0 >> 15) & 0x1) != 0;
    let op_sel = ((w0 >> 11) & 0x7) as u8;
    let neg_hi = ((w0 >> 8) & 0x7) as u8;
    let vdst = (w0 & 0xFF) as u8;
    let mnemonic = vop3p_mnemonic(op);

    let (w1, mut size, mut truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8usize, false),
        None => (0, 4usize, true),
    };

    let neg_lo = ((w1 >> 29) & 0x7) as u8;
    let op_sel_hi = (((w1 >> 27) & 0x3) | (((w0 >> 14) & 0x1) << 2)) as u8;
    let src2 = ((w1 >> 18) & 0x1FF) as u16;
    let src1 = ((w1 >> 9) & 0x1FF) as u16;
    let src0 = (w1 & 0x1FF) as u16;

    let num_srcs = vop3p_num_srcs(op);
    let uses_lit = !truncated && (src0 == 0xFF || src1 == 0xFF || (num_srcs >= 3 && src2 == 0xFF));
    let literal = if uses_lit {
        match read_inst_word(bytes, offset, 2) {
            Some(lit) => {
                size = 12;
                Some(lit)
            }
            None => {
                truncated = true;
                None
            }
        }
    } else {
        None
    };

    let mut operands = String::with_capacity(40);
    push_vgpr(&mut operands, vdst);
    if !truncated {
        operands.push_str(", ");
        write_src_operand(&mut operands, src0, literal);
        operands.push_str(", ");
        write_src_operand(&mut operands, src1, literal);
        if num_srcs >= 3 {
            operands.push_str(", ");
            write_src_operand(&mut operands, src2, literal);
        }
        let src_mask = if num_srcs >= 3 { 0x7u8 } else { 0x3u8 };
        let eff_op_sel = op_sel & src_mask;
        if eff_op_sel != 0 {
            write_vop3p_bitmask(&mut operands, " op_sel:[", eff_op_sel, num_srcs);
        }
        let eff_op_sel_hi = op_sel_hi & src_mask;
        let is_fma_mix = matches!(op, 0x20..=0x22);
        let default_hi = if is_fma_mix { 0 } else { src_mask };
        if eff_op_sel_hi != default_hi {
            write_vop3p_bitmask(&mut operands, " op_sel_hi:[", eff_op_sel_hi, num_srcs);
        }
        let eff_neg_lo = neg_lo & src_mask;
        if eff_neg_lo != 0 {
            write_vop3p_bitmask(&mut operands, " neg_lo:[", eff_neg_lo, num_srcs);
        }
        let eff_neg_hi = neg_hi & src_mask;
        if eff_neg_hi != 0 {
            write_vop3p_bitmask(&mut operands, " neg_hi:[", eff_neg_hi, num_srcs);
        }
        if clamp {
            operands.push_str(" clamp");
        }
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Vop3P,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Vop3P {
            op,
            vdst,
            src0,
            src1,
            src2,
            clamp,
            op_sel,
            op_sel_hi,
            neg_lo,
            neg_hi,
            literal,
        },
    }
}

pub(super) fn decode_vintrp(offset: usize, w0: u32) -> Rdna2Instruction {
    let vdst = ((w0 >> 18) & 0xFF) as u8;
    let op = ((w0 >> 16) & 0x3) as u8;
    let attr = ((w0 >> 10) & 0x3F) as u8;
    let attrchan = ((w0 >> 8) & 0x3) as u8;
    let vsrc = (w0 & 0xFF) as u8;

    let chan = match attrchan {
        0 => 'x',
        1 => 'y',
        2 => 'z',
        _ => 'w',
    };
    let mut operands = String::with_capacity(20);
    push_vgpr(&mut operands, vdst);
    operands.push_str(", ");
    let mnemonic = match op {
        0 => {
            push_vgpr(&mut operands, vsrc);
            "v_interp_p1_f32".to_string()
        }
        1 => {
            push_vgpr(&mut operands, vsrc);
            "v_interp_p2_f32".to_string()
        }
        2 => {
            match vsrc {
                0 => operands.push_str("p10"),
                1 => operands.push_str("p20"),
                2 => operands.push_str("p0"),
                other => {
                    operands.push('p');
                    push_u8(&mut operands, other);
                }
            }
            "v_interp_mov_f32".to_string()
        }
        other => {
            push_vgpr(&mut operands, vsrc);
            let mut m = String::with_capacity(12);
            m.push_str("vintrp_op_");
            push_u8(&mut m, other);
            m
        }
    };
    operands.push_str(", attr");
    push_u8(&mut operands, attr);
    operands.push('.');
    operands.push(chan);

    Rdna2Instruction {
        offset,
        size: 4,
        encoding: Rdna2Encoding::Vintrp,
        mnemonic,
        operands,
        truncated: false,
        detail: Rdna2Detail::Vintrp {
            op,
            vdst,
            attr,
            attrchan,
            vsrc,
        },
    }
}
