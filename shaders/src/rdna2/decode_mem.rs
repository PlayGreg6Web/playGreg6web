//! Memory, image, LDS, and export RDNA2 decoders (`EXP`, `MUBUF`, `MTBUF`, `MIMG`, `FLAT`, `DS`).

use super::classify::classify_buf_or_flat_atomic_op;
use super::opcodes::{ds_mnemonic, flat_mnemonic, mimg_info, mtbuf_mnemonic, mubuf_mnemonic};
use super::operands::{
    MIN_RDNA2_INST_BYTES, push_hex_u16_04, push_i16, push_u8, push_u16, push_vgpr, read_inst_word,
    sign_extend_12, write_sdst_pair, write_sgpr_range, write_src_operand,
};
use super::types::{Rdna2Detail, Rdna2Encoding, Rdna2ExportTarget, Rdna2Instruction};

pub(super) fn decode_exp(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let vm = ((w0 >> 12) & 0x1) != 0;
    let done = ((w0 >> 11) & 0x1) != 0;
    let compr = ((w0 >> 10) & 0x1) != 0;
    let target_raw = ((w0 >> 4) & 0x3F) as u8;
    let en = (w0 & 0xF) as u8;
    let target = Rdna2ExportTarget::from_raw(target_raw);

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let vsrc = [
        (w1 & 0xFF) as u8,
        ((w1 >> 8) & 0xFF) as u8,
        ((w1 >> 16) & 0xFF) as u8,
        ((w1 >> 24) & 0xFF) as u8,
    ];

    let mut operands = String::with_capacity(if truncated { 10 } else { 36 });
    target.write_name(&mut operands);
    if !truncated {
        if compr {
            operands.push(' ');
            if (en & 0b0001) != 0 {
                push_vgpr(&mut operands, vsrc[0]);
            } else {
                operands.push_str("off");
            }
            operands.push_str(", ");
            if (en & 0b0100) != 0 {
                push_vgpr(&mut operands, vsrc[1]);
            } else {
                operands.push_str("off");
            }
            operands.push_str(", off, off");
        } else {
            for (i, &reg) in vsrc.iter().enumerate() {
                operands.push_str(if i == 0 { " " } else { ", " });
                if (en & (1 << i)) != 0 {
                    push_vgpr(&mut operands, reg);
                } else {
                    operands.push_str("off");
                }
            }
        }
        if done {
            operands.push_str(" done");
        }
        if compr {
            operands.push_str(" compr");
        }
        if vm {
            operands.push_str(" vm");
        }
    }

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Exp,
        mnemonic: "exp".to_string(),
        operands,
        truncated,
        detail: Rdna2Detail::Exp {
            target,
            en,
            compr,
            done,
            vm,
            vsrc,
        },
    }
}

pub(super) fn decode_mubuf(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 18) & 0x7F) as u8;
    let lds = ((w0 >> 16) & 0x1) != 0;
    let dlc = ((w0 >> 15) & 0x1) != 0;
    let glc = ((w0 >> 14) & 0x1) != 0;
    let idxen = ((w0 >> 13) & 0x1) != 0;
    let offen = ((w0 >> 12) & 0x1) != 0;
    let inst_offset = (w0 & 0xFFF) as u16;
    let mnemonic = mubuf_mnemonic(op);

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let soffset = ((w1 >> 24) & 0xFF) as u8;
    let tfe = ((w1 >> 23) & 0x1) != 0;
    let slc = ((w1 >> 22) & 0x1) != 0;
    let srsrc = ((w1 >> 16) & 0x1F) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let vaddr = (w1 & 0xFF) as u8;

    let operands = if truncated {
        String::new()
    } else {
        let mut s = String::with_capacity(44);
        let srsrc_reg = srsrc.saturating_mul(4);
        push_vgpr(&mut s, vdata);
        s.push_str(", ");
        if offen || idxen {
            push_vgpr(&mut s, vaddr);
        } else {
            s.push_str("off");
        }
        s.push_str(", ");
        write_sgpr_range(&mut s, srsrc_reg, 4);
        s.push_str(", ");
        write_src_operand(&mut s, u16::from(soffset), None);
        if offen {
            s.push_str(" offen");
        }
        if idxen {
            s.push_str(" idxen");
        }
        if inst_offset != 0 {
            s.push_str(" offset:");
            push_u16(&mut s, inst_offset);
        }
        if glc {
            s.push_str(" glc");
        }
        if slc {
            s.push_str(" slc");
        }
        if dlc {
            s.push_str(" dlc");
        }
        if lds {
            s.push_str(" lds");
        }
        if tfe {
            s.push_str(" tfe");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Mubuf,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Mubuf {
            op,
            offset: inst_offset,
            offen,
            idxen,
            glc,
            dlc,
            slc,
            lds,
            tfe,
            vaddr,
            vdata,
            srsrc,
            soffset,
        },
    }
}

pub(super) fn decode_mtbuf(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let format = ((w0 >> 19) & 0x7F) as u8;
    let op_lo = ((w0 >> 16) & 0x7) as u8;
    let dlc = ((w0 >> 15) & 0x1) != 0;
    let glc = ((w0 >> 14) & 0x1) != 0;
    let idxen = ((w0 >> 13) & 0x1) != 0;
    let offen = ((w0 >> 12) & 0x1) != 0;
    let inst_offset = (w0 & 0xFFF) as u16;

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let soffset = ((w1 >> 24) & 0xFF) as u8;
    let tfe = ((w1 >> 23) & 0x1) != 0;
    let slc = ((w1 >> 22) & 0x1) != 0;
    let op_hi = ((w1 >> 21) & 0x1) as u8;
    let op = op_lo | (op_hi << 3);
    let srsrc = ((w1 >> 16) & 0x1F) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let vaddr = (w1 & 0xFF) as u8;
    let mnemonic = mtbuf_mnemonic(op);

    let operands = if truncated {
        String::new()
    } else {
        let mut s = String::with_capacity(52);
        let srsrc_reg = srsrc.saturating_mul(4);
        push_vgpr(&mut s, vdata);
        s.push_str(", ");
        if offen || idxen {
            push_vgpr(&mut s, vaddr);
        } else {
            s.push_str("off");
        }
        s.push_str(", ");
        write_sgpr_range(&mut s, srsrc_reg, 4);
        s.push_str(", ");
        write_src_operand(&mut s, u16::from(soffset), None);
        s.push_str(" format:");
        push_u8(&mut s, format);
        if offen {
            s.push_str(" offen");
        }
        if idxen {
            s.push_str(" idxen");
        }
        if inst_offset != 0 {
            s.push_str(" offset:");
            push_u16(&mut s, inst_offset);
        }
        if glc {
            s.push_str(" glc");
        }
        if slc {
            s.push_str(" slc");
        }
        if dlc {
            s.push_str(" dlc");
        }
        if tfe {
            s.push_str(" tfe");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Mtbuf,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Mtbuf {
            op,
            format,
            offset: inst_offset,
            offen,
            idxen,
            glc,
            dlc,
            slc,
            tfe,
            vaddr,
            vdata,
            srsrc,
            soffset,
        },
    }
}

pub(super) fn decode_mimg(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let slc = ((w0 >> 25) & 0x1) != 0;
    let op = ((((w0 >> 18) & 0x7F) | ((w0 & 0x1) << 7)) & 0xFF) as u8;
    let lwe = ((w0 >> 17) & 0x1) != 0;
    let tfe = ((w0 >> 16) & 0x1) != 0;
    let r128 = ((w0 >> 15) & 0x1) != 0;
    let glc = ((w0 >> 13) & 0x1) != 0;
    let unrm = ((w0 >> 12) & 0x1) != 0;
    let dmask = ((w0 >> 8) & 0xF) as u8;
    let dlc = ((w0 >> 7) & 0x1) != 0;
    let dim = ((w0 >> 3) & 0x7) as u8;
    let nsize = ((w0 >> 1) & 0x3) as u8;

    let (mnemonic, uses_sampler) = mimg_info(op);

    let (w1, mut size, mut truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8usize, false),
        None => (0, 4usize, true),
    };

    // Consume GFX10 NSA extra address words if present (nsize in 1..=3) via checked word reads.
    let mut nsa_vaddrs = [0u8; 12];
    if !truncated && nsize > 0 {
        for extra_idx in 0..usize::from(nsize) {
            if let Some(word) = read_inst_word(bytes, offset, 2 + extra_idx) {
                let base = extra_idx * 4;
                nsa_vaddrs[base..base + 4].copy_from_slice(&word.to_le_bytes());
                size = size.saturating_add(MIN_RDNA2_INST_BYTES);
            } else {
                truncated = true;
                break;
            }
        }
    }

    let d16 = ((w1 >> 31) & 0x1) != 0;
    let a16 = ((w1 >> 30) & 0x1) != 0;
    let ssamp = ((w1 >> 21) & 0x1F) as u8;
    let srsrc = ((w1 >> 16) & 0x1F) as u8;
    let vdata = ((w1 >> 8) & 0xFF) as u8;
    let vaddr = (w1 & 0xFF) as u8;

    let operands = if truncated {
        String::new()
    } else {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut s = String::with_capacity(52);
        let srsrc_reg = srsrc.saturating_mul(4);
        let is_bvh = matches!(op, 0xE6 | 0xE7);
        let srsrc_count = if r128 || is_bvh { 4 } else { 8 };
        push_vgpr(&mut s, vdata);
        s.push_str(", ");
        push_vgpr(&mut s, vaddr);
        s.push_str(", ");
        write_sgpr_range(&mut s, srsrc_reg, srsrc_count);
        if uses_sampler {
            let ssamp_reg = ssamp.saturating_mul(4);
            s.push_str(", ");
            write_sgpr_range(&mut s, ssamp_reg, 4);
        }
        s.push_str(" dmask:0x");
        s.push(HEX[(dmask & 0xF) as usize] as char);
        s.push_str(" dim:");
        s.push((b'0' + (dim & 0x7)) as char);
        if unrm {
            s.push_str(" unorm");
        }
        if glc {
            s.push_str(" glc");
        }
        if slc {
            s.push_str(" slc");
        }
        if dlc {
            s.push_str(" dlc");
        }
        if r128 {
            s.push_str(" r128");
        }
        if a16 {
            s.push_str(" a16");
        }
        if d16 {
            s.push_str(" d16");
        }
        if lwe {
            s.push_str(" lwe");
        }
        if tfe {
            s.push_str(" tfe");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Mimg,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Mimg {
            op,
            dmask,
            dim,
            unrm,
            glc,
            dlc,
            slc,
            r128,
            tfe,
            lwe,
            a16,
            d16,
            nsize,
            vaddr,
            nsa_vaddrs,
            vdata,
            srsrc,
            ssamp,
        },
    }
}

pub(super) fn decode_flat(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 18) & 0x7F) as u8;
    let slc = ((w0 >> 17) & 0x1) != 0;
    let glc = ((w0 >> 16) & 0x1) != 0;
    let seg = ((w0 >> 14) & 0x3) as u8;
    let lds = ((w0 >> 13) & 0x1) != 0;
    let dlc = ((w0 >> 12) & 0x1) != 0;
    let raw_off = (w0 & 0xFFF) as u16;
    let inst_offset = if seg == 0 {
        raw_off as i16
    } else {
        sign_extend_12(raw_off)
    };
    let mnemonic = flat_mnemonic(seg, op);

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let vdst = ((w1 >> 24) & 0xFF) as u8;
    let saddr = ((w1 >> 16) & 0x7F) as u8;
    let data = ((w1 >> 8) & 0xFF) as u8;
    let addr = (w1 & 0xFF) as u8;

    let operands = if truncated {
        String::new()
    } else {
        let mut s = String::with_capacity(36);
        let is_store = matches!(op, 0x18..=0x1F);
        let is_atomic = classify_buf_or_flat_atomic_op(op).is_some();
        if is_store {
            push_vgpr(&mut s, addr);
            s.push_str(", ");
            push_vgpr(&mut s, data);
        } else if is_atomic {
            if glc {
                push_vgpr(&mut s, vdst);
                s.push_str(", ");
            }
            push_vgpr(&mut s, addr);
            s.push_str(", ");
            push_vgpr(&mut s, data);
        } else {
            push_vgpr(&mut s, vdst);
            s.push_str(", ");
            push_vgpr(&mut s, addr);
        }
        if seg != 0 {
            if super::types::is_flat_saddr_off(saddr) {
                s.push_str(", off");
            } else {
                s.push_str(", ");
                write_sdst_pair(&mut s, saddr);
            }
        }
        if inst_offset != 0 {
            s.push_str(" offset:");
            push_i16(&mut s, inst_offset);
        }
        if glc {
            s.push_str(" glc");
        }
        if slc {
            s.push_str(" slc");
        }
        if dlc {
            s.push_str(" dlc");
        }
        if lds {
            s.push_str(" lds");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Flat,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Flat {
            seg,
            op,
            offset: inst_offset,
            glc,
            slc,
            dlc,
            lds,
            addr,
            data,
            saddr,
            vdst,
        },
    }
}

pub(super) fn decode_ds(bytes: &[u8], offset: usize, w0: u32) -> Rdna2Instruction {
    let op = ((w0 >> 18) & 0xFF) as u8;
    let gds = ((w0 >> 17) & 0x1) != 0;
    let offset1 = ((w0 >> 8) & 0xFF) as u8;
    let offset0 = (w0 & 0xFF) as u8;
    let mnemonic = ds_mnemonic(op);

    let (w1, size, truncated) = match read_inst_word(bytes, offset, 1) {
        Some(w1) => (w1, 8, false),
        None => (0, 4, true),
    };

    let vdst = ((w1 >> 24) & 0xFF) as u8;
    let data1 = ((w1 >> 16) & 0xFF) as u8;
    let data0 = ((w1 >> 8) & 0xFF) as u8;
    let addr = (w1 & 0xFF) as u8;

    let operands = if truncated {
        String::new()
    } else {
        let mut s = String::with_capacity(32);
        let offset16 = u16::from(offset0) | (u16::from(offset1) << 8);
        if matches!(op, 0x0E | 0x0F) {
            push_vgpr(&mut s, vdst);
            s.push_str(", ");
            push_vgpr(&mut s, addr);
            s.push_str(", ");
            push_vgpr(&mut s, data0);
            s.push_str(", ");
            push_vgpr(&mut s, data1);
            if offset0 != 0 {
                s.push_str(" offset0:");
                push_u8(&mut s, offset0);
            }
            if offset1 != 0 {
                s.push_str(" offset1:");
                push_u8(&mut s, offset1);
            }
        } else if matches!(op, 0x35 | 0x3D) {
            push_vgpr(&mut s, vdst);
            s.push_str(", ");
            push_vgpr(&mut s, addr);
            if offset16 != 0 {
                s.push_str(" offset:");
                push_hex_u16_04(&mut s, offset16);
            }
        } else if matches!(op, 0xB2 | 0xB3 | 0xB5 | 0xB6) {
            push_vgpr(&mut s, vdst);
            s.push_str(", ");
            push_vgpr(&mut s, addr);
            s.push_str(", ");
            push_vgpr(&mut s, data0);
            if offset16 != 0 {
                s.push_str(" offset:");
                push_u16(&mut s, offset16);
            }
        } else if matches!(op, 0xDE | 0xDF) {
            let hi = data0.saturating_add(if op == 0xDE { 2 } else { 3 });
            push_vgpr(&mut s, addr);
            s.push_str(", v[");
            push_u8(&mut s, data0);
            s.push(':');
            push_u8(&mut s, hi);
            s.push(']');
            if offset16 != 0 {
                s.push_str(" offset:");
                push_u16(&mut s, offset16);
            }
        } else if matches!(op, 0xFE | 0xFF) {
            let hi = vdst.saturating_add(if op == 0xFE { 2 } else { 3 });
            s.push_str("v[");
            push_u8(&mut s, vdst);
            s.push(':');
            push_u8(&mut s, hi);
            s.push_str("], ");
            push_vgpr(&mut s, addr);
            if offset16 != 0 {
                s.push_str(" offset:");
                push_u16(&mut s, offset16);
            }
        } else {
            push_vgpr(&mut s, vdst);
            s.push_str(", ");
            push_vgpr(&mut s, addr);
            s.push_str(", ");
            push_vgpr(&mut s, data0);
            if offset0 != 0 {
                s.push_str(" offset0:");
                push_u8(&mut s, offset0);
            }
            if offset1 != 0 {
                s.push_str(" offset1:");
                push_u8(&mut s, offset1);
            }
        }
        if gds {
            s.push_str(" gds");
        }
        s
    };

    Rdna2Instruction {
        offset,
        size,
        encoding: Rdna2Encoding::Ds,
        mnemonic,
        operands,
        truncated,
        detail: Rdna2Detail::Ds {
            op,
            gds,
            offset0,
            offset1,
            addr,
            data0,
            data1,
            vdst,
        },
    }
}
