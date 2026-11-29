//! Vector ALU and interpolation RDNA2 decoders (`VOP1`, `VOPC`, `VOP2`, `VOP3`, `VOP3P`, `VINTRP`).

use std::fmt::Write as _;

use super::opcodes::{
    decode_vop3_interp_attr, vop1_mnemonic, vop2_info, vop2_is_co_ci, vop3_info,
    vop3_is_interp_f16, vop3p_mnemonic, vop3p_num_srcs, vopc_mnemonic,
};
use super::operands::{
    format_sdst, format_src_operand, format_vop3_src, read_inst_word, src_uses_extra_word,
};
use super::types::{Rdna2Detail, Rdna2Encoding, Rdna2Instruction};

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
    } else if op == 0x02 {
        // v_readfirstlane_b32 sdst, vsrc0
        format!("{}, {}", format_sdst(vdst & 0x7F), format_src_operand(src0, literal))
    } else {
        format!("v{vdst}, {}", format_src_operand(src0, literal))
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
    let dst_str;
    let dst: &str = if (op & 0x10) != 0 {
        "exec"
    } else if src0 == 0xF9
        && let Some(w1) = literal
        && ((w1 >> 15) & 1) != 0
    {
        let sdst = ((w1 >> 8) & 0x7F) as u8;
        if sdst == 106 {
            "vcc"
        } else {
            dst_str = format!("s{sdst}");
            &dst_str
        }
    } else {
        "vcc"
    };
    let operands = format!("{dst}, {}, v{vsrc1}", format_src_operand(src0, literal));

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

    let operands = if always_lit {
        let lit_str = match literal {
            Some(lit) => format!("0x{lit:08x}"),
            None => "<lit>".to_string(),
        };
        if matches!(op, 0x20 | 0x2C | 0x37) {
            // v_madmk_f32 / v_fmamk_f32 / v_fmamk_f16: vdst, src0, K, vsrc1
            format!(
                "v{vdst}, {}, {lit_str}, v{vsrc1}",
                format_src_operand(src0, None)
            )
        } else {
            // v_madak_f32 / v_fmaak_f32 / v_fmaak_f16: vdst, src0, vsrc1, K
            format!(
                "v{vdst}, {}, v{vsrc1}, {lit_str}",
                format_src_operand(src0, None)
            )
        }
    } else if matches!(op, 0x00 | 0x01) {
        // v_cndmask_b32 vdst, src0, vsrc1, vcc
        format!(
            "v{vdst}, {}, v{vsrc1}, vcc",
            format_src_operand(src0, literal)
        )
    } else if vop2_is_co_ci(op) {
        // v_{add,sub,subrev}_co_ci_u32 vdst, vcc, src0, vsrc1, vcc (carry-out, carry-in)
        format!(
            "v{vdst}, vcc, {}, v{vsrc1}, vcc",
            format_src_operand(src0, literal)
        )
    } else {
        format!("v{vdst}, {}, v{vsrc1}", format_src_operand(src0, literal))
    };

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

    let mut operands = if op <= 0xFF {
        // VOPC promoted to VOP3 writes SGPR mask in vdst[6:0]
        format_sdst(vdst & 0x7F)
    } else if op == 0x360 || op == 0x182 {
        // v_readlane_b32 sdst, vsrc0, ssrc1 / v_readfirstlane_b32 (VOP3) sdst, vsrc0
        format_sdst(vdst & 0x7F)
    } else if let Some(sd) = sdst {
        format!("v{vdst}, {}", format_sdst(sd))
    } else {
        format!("v{vdst}")
    };

    if !truncated {
        if is_interp_f16 {
            let (attr, attrchan, high) = decode_vop3_interp_attr(src0);
            let chan = match attrchan {
                0 => 'x',
                1 => 'y',
                2 => 'z',
                _ => 'w',
            };
            let s1 = format_vop3_src(src1, literal, (abs & 2) != 0, (neg & 2) != 0);
            let _ = write!(operands, ", {s1}, attr{attr}.{chan}");
            if num_srcs >= 3 {
                let s2 = format_vop3_src(src2, literal, (abs & 4) != 0, (neg & 4) != 0);
                let _ = write!(operands, ", {s2}");
            }
            if high {
                operands.push_str(" high");
            }
            if op == 0x35A && (op_sel & 0x8) != 0 {
                operands.push_str(" op_sel:[0,0,0,1]");
            }
        } else {
            let s0 = format_vop3_src(src0, literal, (abs & 1) != 0, (neg & 1) != 0);
            let _ = write!(operands, ", {s0}");
            if num_srcs >= 2 {
                let s1 = format_vop3_src(src1, literal, (abs & 2) != 0, (neg & 2) != 0);
                let _ = write!(operands, ", {s1}");
            }
            if num_srcs >= 3 {
                let s2 = format_vop3_src(src2, literal, (abs & 4) != 0, (neg & 4) != 0);
                let _ = write!(operands, ", {s2}");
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

    let mut operands = format!("v{vdst}");
    if !truncated {
        let _ = write!(
            operands,
            ", {}, {}",
            format_src_operand(src0, literal),
            format_src_operand(src1, literal),
        );
        if num_srcs >= 3 {
            let _ = write!(operands, ", {}", format_src_operand(src2, literal));
        }
        let src_mask = if num_srcs >= 3 { 0x7u8 } else { 0x3u8 };
        let eff_op_sel = op_sel & src_mask;
        if eff_op_sel != 0 {
            if num_srcs >= 3 {
                let _ = write!(
                    operands,
                    " op_sel:[{},{},{}]",
                    eff_op_sel & 1,
                    (eff_op_sel >> 1) & 1,
                    (eff_op_sel >> 2) & 1
                );
            } else {
                let _ = write!(
                    operands,
                    " op_sel:[{},{}]",
                    eff_op_sel & 1,
                    (eff_op_sel >> 1) & 1
                );
            }
        }
        let eff_op_sel_hi = op_sel_hi & src_mask;
        let is_fma_mix = matches!(op, 0x20..=0x22);
        let default_hi = if is_fma_mix { 0 } else { src_mask };
        if eff_op_sel_hi != default_hi {
            if num_srcs >= 3 {
                let _ = write!(
                    operands,
                    " op_sel_hi:[{},{},{}]",
                    eff_op_sel_hi & 1,
                    (eff_op_sel_hi >> 1) & 1,
                    (eff_op_sel_hi >> 2) & 1
                );
            } else {
                let _ = write!(
                    operands,
                    " op_sel_hi:[{},{}]",
                    eff_op_sel_hi & 1,
                    (eff_op_sel_hi >> 1) & 1
                );
            }
        }
        let eff_neg_lo = neg_lo & src_mask;
        if eff_neg_lo != 0 {
            if num_srcs >= 3 {
                let _ = write!(
                    operands,
                    " neg_lo:[{},{},{}]",
                    eff_neg_lo & 1,
                    (eff_neg_lo >> 1) & 1,
                    (eff_neg_lo >> 2) & 1
                );
            } else {
                let _ = write!(
                    operands,
                    " neg_lo:[{},{}]",
                    eff_neg_lo & 1,
                    (eff_neg_lo >> 1) & 1
                );
            }
        }
        let eff_neg_hi = neg_hi & src_mask;
        if eff_neg_hi != 0 {
            if num_srcs >= 3 {
                let _ = write!(
                    operands,
                    " neg_hi:[{},{},{}]",
                    eff_neg_hi & 1,
                    (eff_neg_hi >> 1) & 1,
                    (eff_neg_hi >> 2) & 1
                );
            } else {
                let _ = write!(
                    operands,
                    " neg_hi:[{},{}]",
                    eff_neg_hi & 1,
                    (eff_neg_hi >> 1) & 1
                );
            }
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
    let (mnemonic, operands) = match op {
        0 => (
            "v_interp_p1_f32".to_string(),
            format!("v{vdst}, v{vsrc}, attr{attr}.{chan}"),
        ),
        1 => (
            "v_interp_p2_f32".to_string(),
            format!("v{vdst}, v{vsrc}, attr{attr}.{chan}"),
        ),
        2 => {
            let param = match vsrc {
                0 => "p10".to_string(),
                1 => "p20".to_string(),
                2 => "p0".to_string(),
                other => format!("p{other}"),
            };
            (
                "v_interp_mov_f32".to_string(),
                format!("v{vdst}, {param}, attr{attr}.{chan}"),
            )
        }
        other => (
            format!("vintrp_op_{other}"),
            format!("v{vdst}, v{vsrc}, attr{attr}.{chan}"),
        ),
    };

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
