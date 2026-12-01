
use naga::{
    BinaryOperator, Expression, Handle, Literal, MathFunction, Span, Statement, UnaryOperator,
};

use crate::convert::ShaderStage;
use crate::rdna2::{SENDMSG_ID_GS, SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE, sendmsg_id};

use super::ir_state::IrEmitter;
use super::isa_helpers::{Shift64Kind, checked_vgpr_reg};
use super::origin_lattice::decode_inline_u32_src;

impl IrEmitter {
    // -- SOPP / SOPC / SOP1 / SOPK / SOP2 / SMEM --

    pub(super) fn translate_sopp(&mut self, op: u8, simm16: u16, offset: usize) -> bool {
        match op {
            // s_nop, s_endpgm, s_waitcnt, s_setprio (scheduling priority hint),
            // s_endpgm_saved, s_endpgm_ordered_ps_done, s_code_end,
            // s_inst_prefetch, s_clause, s_wait_idle, s_waitcnt_depctr, s_round_mode
            0x00 | 0x01 | 0x03 | 0x0C | 0x0D | 0x0E | 0x0F | 0x13 | 0x14 | 0x15 | 0x16 | 0x1B
            | 0x1C | 0x1E | 0x1F | 0x20 | 0x21 | 0x22 | 0x23 | 0x24 | 0x25 | 0x28 => {
                true
            }
            // s_branch / s_cbranch_{scc0,scc1,vccz,vccnz,execz,execnz}: lifted into structured
            // WGSL control flow by `rdna2_cfg` (the branch itself emits no statement).
            0x02 | 0x04..=0x09 => self.structured_cf,
            // s_barrier: `workgroupBarrier()` in compute; WGSL/WebGPU forbids it in vertex and
            // fragment stages (no workgroups there), so it lowers to a documented no-op.
            0x0A => {
                if self.stage == ShaderStage::Compute {
                    self.func.body.push(
                        Statement::ControlBarrier(naga::Barrier::WORK_GROUP | naga::Barrier::STORAGE),
                        Span::UNDEFINED,
                    );
                } else {
                    self.note_comments.push(format!(
                        "// note [0x{offset:04x}] s_barrier: no-op in {} stage (workgroupBarrier is compute-only)",
                        self.stage.as_str()
                    ));
                }
                true
            }
            // s_sendmsg / s_sendmsghalt: GFX10.3 NGG/Mesh SetMeshOutputCounts (`MSG_GS_ALLOC_REQ`)
            // writes `m0[10:0]` (vertex count) and `m0[22:12]` (primitive count) to words 0..1 of
            // the group's record in `ms_out`. `MSG_GS` / `MSG_GS_DONE` are hardware no-ops here.
            0x10 | 0x11 => match sendmsg_id(simm16) {
                SENDMSG_ID_GS_ALLOC_REQ => {
                    if let (Some(layout), Some(ms_global)) = (self.mesh_output, self.mesh_out_global)
                    {
                        let (rec, rec_ok) = self.mesh_record_base_and_ok(layout, ms_global);
                        let local_idx = self.raw_expr(Expression::FunctionArgument(3));
                        let zero = self.lit_u32(0);
                        let is_lane0 = self.emit_bin(BinaryOperator::Equal, local_idx, zero);
                        let mut cond = self.emit_bin(BinaryOperator::LogicalAnd, is_lane0, rec_ok);
                        if self.exec_local.is_some() {
                            let exec = self.load_exec();
                            let active = self.emit_bin(BinaryOperator::NotEqual, exec, zero);
                            cond = self.emit_bin(BinaryOperator::LogicalAnd, cond, active);
                        }
                        let accept = self.lower_nested(|s| {
                            let m0 = s.load_m0();
                            let mask11 = s.lit_u32(0x7FF);
                            let shift12 = s.lit_u32(12);
                            let raw_verts = s.emit_bin(BinaryOperator::And, m0, mask11);
                            let max_v = s.lit_u32(layout.max_vertices);
                            let verts = s.emit_expr(Expression::Math {
                                fun: MathFunction::Min,
                                arg: raw_verts,
                                arg1: Some(max_v),
                                arg2: None,
                                arg3: None,
                            });
                            let shifted = s.emit_bin(BinaryOperator::ShiftRight, m0, shift12);
                            let raw_prims = s.emit_bin(BinaryOperator::And, shifted, mask11);
                            let max_p = s.lit_u32(layout.max_primitives);
                            let prims = s.emit_expr(Expression::Math {
                                fun: MathFunction::Min,
                                arg: raw_prims,
                                arg1: Some(max_p),
                                arg2: None,
                                arg3: None,
                            });
                            let c1 = s.lit_u32(1);
                            let c2 = s.lit_u32(2);
                            let c3 = s.lit_u32(3);
                            let w1 = s.emit_bin(BinaryOperator::Add, rec, c1);
                            let w2 = s.emit_bin(BinaryOperator::Add, rec, c2);
                            let w3 = s.emit_bin(BinaryOperator::Add, rec, c3);
                            let z = s.lit_u32(0);
                            s.emit_mesh_store_u32(ms_global, rec, verts);
                            s.emit_mesh_store_u32(ms_global, w1, prims);
                            s.emit_mesh_store_u32(ms_global, w2, z);
                            s.emit_mesh_store_u32(ms_global, w3, z);
                        });
                        self.push_stmt(Statement::If {
                            condition: cond,
                            accept,
                            reject: naga::Block::new(),
                        });
                    }
                    true
                }
                SENDMSG_ID_GS | SENDMSG_ID_GS_DONE => true,
                _ => false,
            },
            _ => false,
        }
    }

    pub(super) fn translate_sopc(&mut self, op: u8, ssrc0: u8, ssrc1: u8, literal: Option<u32>) -> bool {
        match op {
            // s_bitcmp0_b32 / s_bitcmp1_b32: scc = (src0 & (1u << (src1 & 31u))) ==/!= 0u
            0x0C | 0x0D => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let idx_raw = self.read_src_u32(u16::from(ssrc1), literal);
                let mask31 = self.lit_u32(31);
                let idx = self.emit_bin(BinaryOperator::And, idx_raw, mask31);
                let one = self.lit_u32(1);
                let bit_mask = self.emit_bin(BinaryOperator::ShiftLeft, one, idx);
                let bit = self.emit_bin(BinaryOperator::And, v, bit_mask);
                let zero = self.lit_u32(0);
                let cmp_op = if op == 0x0C {
                    BinaryOperator::Equal
                } else {
                    BinaryOperator::NotEqual
                };
                let cmp = self.emit_bin(cmp_op, bit, zero);
                self.store_scc(cmp);
                return true;
            }
            // s_bitcmp0_b64 / s_bitcmp1_b64: test bit (src1 & 63) of the 64-bit src0 pair
            0x0E | 0x0F => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let idx_raw = self.read_src_u32(u16::from(ssrc1), literal);
                let zero = self.lit_u32(0);
                let cmp_op = if op == 0x0E {
                    BinaryOperator::Equal
                } else {
                    BinaryOperator::NotEqual
                };
                let bit = if let Expression::Literal(Literal::U32(raw_i)) =
                    self.func.expressions[idx_raw]
                {
                    let b = raw_i & 63;
                    let word = if b >= 32 { hi } else { lo };
                    let bit_mask = self.lit_u32(1u32 << (b & 31));
                    self.emit_bin(BinaryOperator::And, word, bit_mask)
                } else {
                    let mask63 = self.lit_u32(63);
                    let mask31 = self.lit_u32(31);
                    let c32 = self.lit_u32(32);
                    let idx = self.emit_bin(BinaryOperator::And, idx_raw, mask63);
                    let in_hi = self.emit_bin(BinaryOperator::GreaterEqual, idx, c32);
                    let word = self.emit_select(in_hi, hi, lo);
                    let sh = self.emit_bin(BinaryOperator::And, idx_raw, mask31);
                    let one = self.lit_u32(1);
                    let bit_mask = self.emit_bin(BinaryOperator::ShiftLeft, one, sh);
                    self.emit_bin(BinaryOperator::And, word, bit_mask)
                };
                let cmp = self.emit_bin(cmp_op, bit, zero);
                self.store_scc(cmp);
                return true;
            }
            // s_cmp_eq_u64 / s_cmp_lg_u64 on SGPR pairs
            0x12 | 0x13 => {
                let (a_lo, a_hi) = self.read_ssrc_pair(ssrc0, literal);
                let (b_lo, b_hi) = self.read_ssrc_pair(ssrc1, literal);
                let single_lane_exec =
                    self.exec_local.is_some() && (ssrc0 == 126 || ssrc1 == 126);
                let cmp = if single_lane_exec {
                    let one = self.lit_u32(1);
                    let a_bit = self.emit_bin(BinaryOperator::And, a_lo, one);
                    let b_bit = self.emit_bin(BinaryOperator::And, b_lo, one);
                    let cmp_op = if op == 0x12 {
                        BinaryOperator::Equal
                    } else {
                        BinaryOperator::NotEqual
                    };
                    self.emit_bin(cmp_op, a_bit, b_bit)
                } else if op == 0x12 {
                    let eq_lo = self.emit_bin(BinaryOperator::Equal, a_lo, b_lo);
                    let eq_hi = self.emit_bin(BinaryOperator::Equal, a_hi, b_hi);
                    self.emit_bin(BinaryOperator::LogicalAnd, eq_lo, eq_hi)
                } else {
                    let ne_lo = self.emit_bin(BinaryOperator::NotEqual, a_lo, b_lo);
                    let ne_hi = self.emit_bin(BinaryOperator::NotEqual, a_hi, b_hi);
                    self.emit_bin(BinaryOperator::LogicalOr, ne_lo, ne_hi)
                };
                self.store_scc(cmp);
                return true;
            }
            _ => {}
        }
        let bin_op = match op {
            0x00 | 0x06 => BinaryOperator::Equal,
            0x01 | 0x07 => BinaryOperator::NotEqual,
            0x02 | 0x08 => BinaryOperator::Greater,
            0x03 | 0x09 => BinaryOperator::GreaterEqual,
            0x04 | 0x0A => BinaryOperator::Less,
            0x05 | 0x0B => BinaryOperator::LessEqual,
            _ => return false,
        };
        let is_signed = op <= 0x05;
        let (left, right) = if is_signed {
            (
                self.read_src_i32(u16::from(ssrc0), literal),
                self.read_src_i32(u16::from(ssrc1), literal),
            )
        } else {
            (
                self.read_src_u32(u16::from(ssrc0), literal),
                self.read_src_u32(u16::from(ssrc1), literal),
            )
        };
        let cmp = self.emit_expr(Expression::Binary {
            op: bin_op,
            left,
            right,
        });
        self.store_scc(cmp);
        true
    }

    pub(super) fn translate_sop1(
        &mut self,
        op: u8,
        sdst: u8,
        ssrc0: u8,
        literal: Option<u32>,
        next_pc: u32,
    ) -> bool {
        match op {
            // s_getpc_b64: returns byte PC of the next instruction (`inst.offset + inst.size`)
            0x1F => {
                let lo = self.lit_u32(next_pc);
                let hi = self.lit_u32(0);
                self.store_sdst_pair(sdst, lo, hi);
                true
            }
            // s_mov_b32 / s_wqm_b32 (whole-quad-mode exec mask setup is identity in WGSL)
            0x03 | 0x09 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                self.store_sgpr_u32(sdst, v);
                if op == 0x09 {
                    self.update_scc_nonzero(v);
                }
                true
            }
            // s_mov_b64 / s_wqm_b64: 64-bit scalar register-pair move (evaluate both halves before storing)
            0x04 | 0x0A => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                match sdst {
                    0..=104 => {
                        self.store_sgpr_u32(sdst, lo);
                        self.store_sgpr_u32(sdst + 1, hi);
                    }
                    105 => {
                        self.store_sgpr_u32(105, lo);
                    }
                    106 => {
                        let combined = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::InclusiveOr,
                            left: lo,
                            right: hi,
                        });
                        let zero = self.lit_u32(0);
                        let cond = self.emit_expr(Expression::Binary {
                            op: BinaryOperator::NotEqual,
                            left: combined,
                            right: zero,
                        });
                        self.store_vcc(cond);
                    }
                    126 => self.store_exec_lane_bit(lo),
                    _ => {}
                }
                true
            }
            // s_cmov_b32
            0x05 => {
                let cond = self.load_scc();
                let accept = self.read_src_u32(u16::from(ssrc0), literal);
                let reject = self.load_sgpr_u32(sdst);
                let res = self.emit_expr(Expression::Select {
                    condition: cond,
                    accept,
                    reject,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_cmov_b64: scc ? src0[0:1] : sdst[0:1]
            0x06 => {
                let cond = self.load_scc();
                let (a_lo, a_hi) = self.read_ssrc_pair(ssrc0, literal);
                let (r_lo, r_hi) = self.read_ssrc_pair(sdst, None);
                let lo = self.emit_select(cond, a_lo, r_lo);
                let hi = self.emit_select(cond, a_hi, r_hi);
                self.store_sdst_pair(sdst, lo, hi);
                true
            }
            // s_not_b32
            0x07 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: v,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_not_b64: 64-bit bitwise NOT on SGPR pair; SCC = ((lo | hi) != 0).
            // For single-lane `exec` / non-subgroup `vcc` lane masks, mask to bit 0 with `hi = 0u`
            // so upper lane bits `[63:1]` never pin `scc = true` when lane 0 becomes 0.
            0x08 => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let single_lane_mask =
                    (self.exec_local.is_some() && (sdst == 126 || ssrc0 == 126))
                        || (sdst == 106 && !self.subgroups_active());
                if single_lane_mask {
                    let nlo_raw = self.emit_bit_not(lo);
                    let one = self.lit_u32(1);
                    let nlo = self.emit_bin(BinaryOperator::And, nlo_raw, one);
                    let zero = self.lit_u32(0);
                    self.store_sdst_pair(sdst, nlo, zero);
                    self.update_scc_nonzero(nlo);
                } else {
                    let nlo = self.emit_bit_not(lo);
                    let nhi = self.emit_bit_not(hi);
                    self.store_sdst_pair(sdst, nlo, nhi);
                    self.update_scc_nonzero_pair(nlo, nhi);
                }
                true
            }
            // s_brev_b32
            0x0B => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::ReverseBits,
                    arg: v,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_brev_b64: 64-bit bit-reversal across SGPR pair
            0x0C => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let rev_lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::ReverseBits,
                    arg: hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let rev_hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::ReverseBits,
                    arg: lo,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_sdst_pair(sdst, rev_lo, rev_hi);
                true
            }
            // s_bcnt0_i32_b32: count zero bits in 32-bit src0; scc = (res != 0)
            0x0D => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let inv = self.emit_bit_not(v);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: inv,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_bcnt0_i32_b64 (0x0E) / s_bcnt1_i32_b64 (0x10): count 0/1 bits in 64-bit src0; scc = (res != 0)
            0x0E | 0x10 => {
                let (lo_raw, hi_raw) = self.read_ssrc_pair(ssrc0, literal);
                let (lo, hi) = if op == 0x0E {
                    (self.emit_bit_not(lo_raw), self.emit_bit_not(hi_raw))
                } else {
                    (lo_raw, hi_raw)
                };
                let c_lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: lo,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c_hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let res = self.emit_bin(BinaryOperator::Add, c_lo, c_hi);
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_bcnt1_i32_b32
            0x0F => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountOneBits,
                    arg: v,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_ff0_i32_b32: find first 0 bit from LSB; returns -1 (0xFFFFFFFF) when src0 == ~0
            0x11 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let inv = self.emit_bit_not(v);
                let ctz = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountTrailingZeros,
                    arg: inv,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, inv, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, ctz);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_ff0_i32_b64 (0x12) / s_ff1_i32_b64 (0x14): find first 0/1 bit from LSB in 64-bit src0
            0x12 | 0x14 => {
                let (lo_raw, hi_raw) = self.read_ssrc_pair(ssrc0, literal);
                let (lo, hi) = if op == 0x12 {
                    (self.emit_bit_not(lo_raw), self.emit_bit_not(hi_raw))
                } else {
                    (lo_raw, hi_raw)
                };
                let ctz_lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountTrailingZeros,
                    arg: lo,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let ctz_hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountTrailingZeros,
                    arg: hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c32 = self.lit_u32(32);
                let hi_pos = self.emit_bin(BinaryOperator::Add, ctz_hi, c32);
                let zero = self.lit_u32(0);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let hi_nz = self.emit_bin(BinaryOperator::NotEqual, hi, zero);
                let from_hi = self.emit_select(hi_nz, hi_pos, neg_one);
                let lo_nz = self.emit_bin(BinaryOperator::NotEqual, lo, zero);
                let res = self.emit_select(lo_nz, ctz_lo, from_hi);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_ff1_i32_b32: find first 1 bit from LSB; returns -1 (0xFFFFFFFF) when src0 == 0
            0x13 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let ctz = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountTrailingZeros,
                    arg: v,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, v, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, ctz);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_flbit_i32_b32: count leading zeros from MSB; returns -1 (0xFFFFFFFF) when src0 == 0
            0x15 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let clz = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: v,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, v, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, clz);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_flbit_i32_b64: count leading zeros from MSB in 64-bit src0; -1 when 0
            0x16 => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let clz_hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let clz_lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: lo,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c32 = self.lit_u32(32);
                let lo_pos = self.emit_bin(BinaryOperator::Add, clz_lo, c32);
                let zero = self.lit_u32(0);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let lo_nz = self.emit_bin(BinaryOperator::NotEqual, lo, zero);
                let from_lo = self.emit_select(lo_nz, lo_pos, neg_one);
                let hi_nz = self.emit_bin(BinaryOperator::NotEqual, hi, zero);
                let res = self.emit_select(hi_nz, clz_hi, from_lo);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_flbit_i32: count leading bits matching MSB sign bit; -1 when 0 or -1
            0x17 => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = self.emit_ffbh_i32(v);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_flbit_i32_i64: count leading bits matching MSB sign bit of 64-bit src0; -1 when 0 or -1
            0x18 => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let hi_i = self.bitcast_u32_to_i32(hi);
                let sh31 = self.lit_u32(31);
                let sign_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, sh31);
                let sign_mask = self.bitcast_i32_to_u32(sign_i);
                let x_lo = self.emit_bin(BinaryOperator::ExclusiveOr, lo, sign_mask);
                let x_hi = self.emit_bin(BinaryOperator::ExclusiveOr, hi, sign_mask);
                let clz_hi = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: x_hi,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let clz_lo = self.emit_expr(Expression::Math {
                    fun: MathFunction::CountLeadingZeros,
                    arg: x_lo,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c32 = self.lit_u32(32);
                let lo_pos = self.emit_bin(BinaryOperator::Add, clz_lo, c32);
                let zero = self.lit_u32(0);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let lo_nz = self.emit_bin(BinaryOperator::NotEqual, x_lo, zero);
                let from_lo = self.emit_select(lo_nz, lo_pos, neg_one);
                let hi_nz = self.emit_bin(BinaryOperator::NotEqual, x_hi, zero);
                let res = self.emit_select(hi_nz, clz_hi, from_lo);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_sext_i32_i8 / s_sext_i32_i16
            0x19 | 0x1A => {
                let v = self.read_src_i32(u16::from(ssrc0), literal);
                let shift_bits = if op == 0x19 { 24u32 } else { 16u32 };
                let sh = self.lit_u32(shift_bits);
                let left = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: v,
                    right: sh,
                });
                let sext = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left,
                    right: sh,
                });
                let u = self.bitcast_i32_to_u32(sext);
                self.store_sgpr_u32(sdst, u);
                true
            }
            // s_bitset0_b32 (0x1B) / s_bitset1_b32 (0x1D): clear/set bit (src0 & 31) in sdst
            0x1B | 0x1D => {
                let idx_raw = self.read_src_u32(u16::from(ssrc0), literal);
                let mask31 = self.lit_u32(31);
                let idx = self.emit_bin(BinaryOperator::And, idx_raw, mask31);
                let one = self.lit_u32(1);
                let bit = self.emit_bin(BinaryOperator::ShiftLeft, one, idx);
                let cur = self.load_sgpr_u32(sdst);
                let res = if op == 0x1D {
                    self.emit_bin(BinaryOperator::InclusiveOr, cur, bit)
                } else {
                    let nbit = self.emit_bit_not(bit);
                    self.emit_bin(BinaryOperator::And, cur, nbit)
                };
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_bitset0_b64 (0x1C) / s_bitset1_b64 (0x1E): clear/set bit (src0 & 63) in 64-bit sdst
            0x1C | 0x1E => {
                let idx_raw = self.read_src_u32(u16::from(ssrc0), literal);
                let (cur_lo, cur_hi) = self.read_ssrc_pair(sdst, None);
                let (out_lo, out_hi) = if let Expression::Literal(Literal::U32(raw_i)) =
                    self.func.expressions[idx_raw]
                {
                    let b = raw_i & 63;
                    let mask = 1u32 << (b & 31);
                    let target = if b >= 32 { cur_hi } else { cur_lo };
                    let updated = if op == 0x1E {
                        let m = self.lit_u32(mask);
                        self.emit_bin(BinaryOperator::InclusiveOr, target, m)
                    } else {
                        let m = self.lit_u32(!mask);
                        self.emit_bin(BinaryOperator::And, target, m)
                    };
                    if b >= 32 {
                        (cur_lo, updated)
                    } else {
                        (updated, cur_hi)
                    }
                } else {
                    let mask63 = self.lit_u32(63);
                    let mask31 = self.lit_u32(31);
                    let c32 = self.lit_u32(32);
                    let one = self.lit_u32(1);
                    let idx = self.emit_bin(BinaryOperator::And, idx_raw, mask63);
                    let in_hi = self.emit_bin(BinaryOperator::GreaterEqual, idx, c32);
                    let sh = self.emit_bin(BinaryOperator::And, idx_raw, mask31);
                    let bit = self.emit_bin(BinaryOperator::ShiftLeft, one, sh);
                    let (mod_lo, mod_hi) = if op == 0x1E {
                        (
                            self.emit_bin(BinaryOperator::InclusiveOr, cur_lo, bit),
                            self.emit_bin(BinaryOperator::InclusiveOr, cur_hi, bit),
                        )
                    } else {
                        let nbit = self.emit_bit_not(bit);
                        (
                            self.emit_bin(BinaryOperator::And, cur_lo, nbit),
                            self.emit_bin(BinaryOperator::And, cur_hi, nbit),
                        )
                    };
                    (
                        self.emit_select(in_hi, cur_lo, mod_lo),
                        self.emit_select(in_hi, mod_hi, cur_hi),
                    )
                };
                self.store_sdst_pair(sdst, out_lo, out_hi);
                true
            }
            // s_swappc_b64: Xbox FSSM driver-generated vertex fetch shader call.
            // Populate the target VGPRs from synthesized `VsIn` `@location(k)` attributes.
            0x21 if self.stage == ShaderStage::Vertex => {
                if let Some(arg_idx) = self.vs_in_arg
                    && !self.swappc_fetch_loads.is_empty()
                {
                    let vs_in = self.raw_expr(Expression::FunctionArgument(arg_idx));
                    for i in 0..self.swappc_fetch_loads.len() {
                        let (member_idx, attr) = self.swappc_fetch_loads[i];
                        let attr_val = self.emit_expr(Expression::AccessIndex {
                            base: vs_in,
                            index: member_idx,
                        });
                        if attr.components == 1 {
                            if self.vgpr_locals.contains_key(&attr.base_vgpr) {
                                match attr.component_type {
                                    "u32" => self.store_vgpr_u32(attr.base_vgpr, attr_val),
                                    "i32" => self.store_vgpr_i32(attr.base_vgpr, attr_val),
                                    _ => self.store_vgpr_f32(attr.base_vgpr, attr_val),
                                }
                            }
                        } else {
                            for lane in 0..attr.components {
                                if (attr.mask & (1u8 << lane)) == 0 {
                                    continue;
                                }
                                if let Some(reg) = checked_vgpr_reg(attr.base_vgpr, lane)
                                    && self.vgpr_locals.contains_key(&reg)
                                {
                                    let comp = self.emit_expr(Expression::AccessIndex {
                                        base: attr_val,
                                        index: u32::from(lane),
                                    });
                                    match attr.component_type {
                                        "u32" => self.store_vgpr_u32(reg, comp),
                                        "i32" => self.store_vgpr_i32(reg, comp),
                                        _ => self.store_vgpr_f32(reg, comp),
                                    }
                                }
                            }
                        }
                    }
                }
                true
            }
            // s_quadmask_b32: bit q (0..7) = (any bit in src0[4q+3:4q] != 0); scc = (res != 0)
            0x2C => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = self.emit_quadmask_word(v);
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_quadmask_b64: bit q (0..15) = (any bit in src0[4q+3:4q] != 0); scc = (res != 0)
            0x2D => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let q_lo = self.emit_quadmask_word(lo);
                let q_hi = self.emit_quadmask_word(hi);
                let c8 = self.lit_u32(8);
                let q_hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, q_hi, c8);
                let res_lo = self.emit_bin(BinaryOperator::InclusiveOr, q_lo, q_hi_sh);
                let res_hi = self.lit_u32(0);
                self.store_sdst_pair(sdst, res_lo, res_hi);
                self.update_scc_nonzero_pair(res_lo, res_hi);
                true
            }
            // s_abs_i32
            0x34 => {
                let v = self.read_src_i32(u16::from(ssrc0), literal);
                let a = self.emit_expr(Expression::Math {
                    fun: MathFunction::Abs,
                    arg: v,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let u = self.bitcast_i32_to_u32(a);
                self.store_sgpr_u32(sdst, u);
                true
            }
            _ => false,
        }
    }

    pub(super) fn translate_sopk(&mut self, op: u8, sdst: u8, simm16: u16) -> bool {
        let imm_u32 = (simm16 as i16 as i32) as u32;
        match op {
            // s_movk_i32
            0x00 => {
                let v = self.lit_u32(imm_u32);
                self.store_sgpr_u32(sdst, v);
                true
            }
            // s_version: ISA version metadata hint (no-op)
            0x01 => true,
            // s_cmovk_i32: scc ? sext16(simm16) : sdst
            0x02 => {
                let cond = self.load_scc();
                let accept = self.lit_u32(imm_u32);
                let reject = self.load_sgpr_u32(sdst);
                let res = self.emit_select(cond, accept, reject);
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_cmpk_{eq,lg,gt,ge,lt,le}_{i32,u32}: compare sdst against sign/zero-extended simm16 -> SCC
            0x03..=0x0E => {
                let is_signed = op <= 0x08;
                let cc = if is_signed { op - 0x03 } else { op - 0x09 };
                let bin_op = match cc {
                    0 => BinaryOperator::Equal,
                    1 => BinaryOperator::NotEqual,
                    2 => BinaryOperator::Greater,
                    3 => BinaryOperator::GreaterEqual,
                    4 => BinaryOperator::Less,
                    _ => BinaryOperator::LessEqual,
                };
                let (lhs, rhs) = if is_signed {
                    (
                        self.read_src_i32(u16::from(sdst), None),
                        self.lit_i32(i32::from(simm16 as i16)),
                    )
                } else {
                    (
                        self.read_src_u32(u16::from(sdst), None),
                        self.lit_u32(u32::from(simm16)),
                    )
                };
                let cmp = self.emit_bin(bin_op, lhs, rhs);
                self.store_scc(cmp);
                true
            }
            // s_addk_i32
            0x0F => {
                let lhs = self.load_sgpr_u32(sdst);
                let rhs = self.lit_u32(imm_u32);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: lhs,
                    right: rhs,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_mulk_i32
            0x10 => {
                let lhs = self.load_sgpr_u32(sdst);
                let rhs = self.lit_u32(imm_u32);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: lhs,
                    right: rhs,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_setreg_b32 / s_setreg_imm32_b32 (hardware mode/config hints) &
            // s_waitcnt_vscnt / vmcnt / expcnt / lgkmcnt
            0x12 | 0x15 | 0x17..=0x1A => true,
            _ => false,
        }
    }

    pub(super) fn translate_sop2(
        &mut self,
        op: u8,
        sdst: u8,
        ssrc0: u8,
        ssrc1: u8,
        literal: Option<u32>,
    ) -> bool {
        let s0_u = || u16::from(ssrc0);
        let s1_u = || u16::from(ssrc1);
        match op {
            // s_add_u32 / s_add_i32
            0x00 | 0x02 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: l,
                    right: r,
                });
                self.store_sgpr_u32(sdst, res);
                if op == 0x00 && self.scc_local.is_some() {
                    let carry = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: res,
                        right: l,
                    });
                    self.store_scc(carry);
                }
                true
            }
            // s_sub_u32 / s_sub_i32
            0x01 | 0x03 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: l,
                    right: r,
                });
                self.store_sgpr_u32(sdst, res);
                if op == 0x01 && self.scc_local.is_some() {
                    let borrow = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: l,
                        right: r,
                    });
                    self.store_scc(borrow);
                }
                true
            }
            // s_addc_u32: ssrc0 + ssrc1 + scc (sets scc = carry-out)
            0x04 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let scc_in = self.load_scc();
                let one = self.lit_u32(1);
                let zero = self.lit_u32(0);
                let cin = self.emit_select(scc_in, one, zero);
                let sum1 = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: l,
                    right: r,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: sum1,
                    right: cin,
                });
                self.store_sgpr_u32(sdst, res);
                if self.scc_local.is_some() {
                    let c1 = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: sum1,
                        right: l,
                    });
                    let c2 = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: res,
                        right: sum1,
                    });
                    let carry = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::LogicalOr,
                        left: c1,
                        right: c2,
                    });
                    self.store_scc(carry);
                }
                true
            }
            // s_subb_u32: ssrc0 - ssrc1 - scc (sets scc = borrow-out)
            0x05 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let scc_in = self.load_scc();
                let one = self.lit_u32(1);
                let zero = self.lit_u32(0);
                let bin = self.emit_select(scc_in, one, zero);
                let diff1 = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: l,
                    right: r,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: diff1,
                    right: bin,
                });
                self.store_sgpr_u32(sdst, res);
                if self.scc_local.is_some() {
                    let b1 = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: l,
                        right: r,
                    });
                    let b2 = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Less,
                        left: diff1,
                        right: bin,
                    });
                    let borrow = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::LogicalOr,
                        left: b1,
                        right: b2,
                    });
                    self.store_scc(borrow);
                }
                true
            }
            // s_min_i32 / s_max_i32
            0x06 | 0x08 => {
                let l = self.read_src_i32(s0_u(), literal);
                let r = self.read_src_i32(s1_u(), literal);
                let fun = if op == 0x06 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                let u = self.bitcast_i32_to_u32(res);
                self.store_sgpr_u32(sdst, u);
                true
            }
            // s_min_u32 / s_max_u32
            0x07 | 0x09 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let fun = if op == 0x07 {
                    MathFunction::Min
                } else {
                    MathFunction::Max
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_cselect_b32: scc ? ssrc0 : ssrc1
            0x0A => {
                let cond = self.load_scc();
                let accept = self.read_src_u32(s0_u(), literal);
                let reject = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Select {
                    condition: cond,
                    accept,
                    reject,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_cselect_b64: scc ? src0[0:1] : src1[0:1]
            0x0B => {
                let cond = self.load_scc();
                let (a_lo, a_hi) = self.read_ssrc_pair(ssrc0, literal);
                let (b_lo, b_hi) = self.read_ssrc_pair(ssrc1, literal);
                let lo = self.emit_select(cond, a_lo, b_lo);
                let hi = self.emit_select(cond, a_hi, b_hi);
                self.store_sdst_pair(sdst, lo, hi);
                true
            }
            // s_{and,or,xor,andn2,orn2,nand,nor,xnor}_b64 on SGPR pairs; scc = ((lo | hi) != 0u).
            // In single-lane `exec_mask` mode (`exec` is 1-bit `0u`/`1u` with zero high dword),
            // any 64-bit bitwise op touching `exec` (or writing single-lane `vcc` without
            // subgroups) operates on lane 0: masking `lo` to bit 0 with `hi = 0u` prevents
            // inverted upper bits `[63:1]` from keeping `scc` permanently true on `s_andn2_b64` /
            // `s_orn2_b64` / `s_nand_b64` / `s_nor_b64` loop-exit checks (#663).
            0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D => {
                let (l_lo, l_hi) = self.read_ssrc_pair(ssrc0, literal);
                let (r_lo, r_hi) = self.read_ssrc_pair(ssrc1, literal);
                let single_lane_mask = (self.exec_local.is_some()
                    && (sdst == 126 || ssrc0 == 126 || ssrc1 == 126))
                    || (sdst == 106 && !self.subgroups_active());
                if single_lane_mask {
                    let raw_lo = self.emit_sop2_bitwise_half(op, l_lo, r_lo);
                    let one = self.lit_u32(1);
                    let lo = self.emit_bin(BinaryOperator::And, raw_lo, one);
                    let zero = self.lit_u32(0);
                    self.store_sdst_pair(sdst, lo, zero);
                    self.update_scc_nonzero(lo);
                } else {
                    let lo = self.emit_sop2_bitwise_half(op, l_lo, r_lo);
                    let hi = self.emit_sop2_bitwise_half(op, l_hi, r_hi);
                    self.store_sdst_pair(sdst, lo, hi);
                    self.update_scc_nonzero_pair(lo, hi);
                }
                true
            }
            // s_lshl_b64 / s_lshr_b64 / s_ashr_i64: 64-bit pair shift by (src1 & 63); scc = result != 0
            0x1F | 0x21 | 0x23 => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let amount = self.read_src_u32(s1_u(), literal);
                let kind = match op {
                    0x1F => Shift64Kind::Left,
                    0x21 => Shift64Kind::LogicalRight,
                    _ => Shift64Kind::ArithmeticRight,
                };
                let (rlo, rhi) = self.emit_shift64(kind, lo, hi, amount);
                self.store_sdst_pair(sdst, rlo, rhi);
                self.update_scc_nonzero_pair(rlo, rhi);
                true
            }
            // s_mul_hi_u32 / s_mul_hi_i32: exact high 32 bits of the 64-bit product
            0x35 | 0x36 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = if op == 0x35 {
                    self.emit_mul_hi_u32(l, r)
                } else {
                    self.emit_mul_hi_i32(l, r)
                };
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_and_b32 / s_or_b32 / s_xor_b32
            0x0E | 0x10 | 0x12 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let bin = match op {
                    0x0E => BinaryOperator::And,
                    0x10 => BinaryOperator::InclusiveOr,
                    _ => BinaryOperator::ExclusiveOr,
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: l,
                    right: r,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_andn2_b32 / s_orn2_b32: s0 & ~s1 / s0 | ~s1
            0x14 | 0x16 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let nr = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: r,
                });
                let bin = if op == 0x14 {
                    BinaryOperator::And
                } else {
                    BinaryOperator::InclusiveOr
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: l,
                    right: nr,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_nand_b32 / s_nor_b32 / s_xnor_b32: ~(s0 op s1)
            0x18 | 0x1A | 0x1C => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let bin = match op {
                    0x18 => BinaryOperator::And,
                    0x1A => BinaryOperator::InclusiveOr,
                    _ => BinaryOperator::ExclusiveOr,
                };
                let inner = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: l,
                    right: r,
                });
                let res = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::BitwiseNot,
                    expr: inner,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_lshl_b32 / s_lshr_b32
            0x1E | 0x20 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let mask = self.lit_u32(31);
                let shift = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: r,
                    right: mask,
                });
                let bin = if op == 0x1E {
                    BinaryOperator::ShiftLeft
                } else {
                    BinaryOperator::ShiftRight
                };
                let res = self.emit_expr(Expression::Binary {
                    op: bin,
                    left: l,
                    right: shift,
                });
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_ashr_i32
            0x22 => {
                let l = self.read_src_i32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let mask = self.lit_u32(31);
                let shift = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: r,
                    right: mask,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: l,
                    right: shift,
                });
                let u = self.bitcast_i32_to_u32(res);
                self.store_sgpr_u32(sdst, u);
                self.update_scc_nonzero(u);
                true
            }
            // s_bfm_b32: ((1u << (s0 & 31)) - 1u) << (s1 & 31)
            0x24 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let mask31 = self.lit_u32(31);
                let width = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: l,
                    right: mask31,
                });
                let offset = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::And,
                    left: r,
                    right: mask31,
                });
                let one = self.lit_u32(1);
                let sh_w = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: one,
                    right: width,
                });
                let base_mask = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: sh_w,
                    right: one,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: base_mask,
                    right: offset,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_bfm_b64: ((1u64 << (s0 & 63)) - 1u64) << (s1 & 63) -> s[sdst:sdst+1]
            0x25 => {
                if let (Some(w_i), Some(o_i)) = (
                    decode_inline_u32_src(s0_u(), literal),
                    decode_inline_u32_src(s1_u(), literal),
                ) {
                    let w = (w_i as u32) & 63;
                    let o = (o_i as u32) & 63;
                    let base: u64 = if w == 0 {
                        0
                    } else if w >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << w) - 1
                    };
                    let val = base.wrapping_shl(o);
                    let lo = self.lit_u32(val as u32);
                    let hi = self.lit_u32((val >> 32) as u32);
                    self.store_sgpr_u32(sdst, lo);
                    if sdst <= 104 {
                        self.store_sgpr_u32(sdst + 1, hi);
                    }
                } else {
                    // Dynamic width/offset: compute 32-bit low half and zero-extended high half.
                    let l = self.read_src_u32(s0_u(), literal);
                    let r = self.read_src_u32(s1_u(), literal);
                    let mask31 = self.lit_u32(31);
                    let width = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: l,
                        right: mask31,
                    });
                    let offset = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: r,
                        right: mask31,
                    });
                    let one = self.lit_u32(1);
                    let sh_w = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: one,
                        right: width,
                    });
                    let base_mask = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::Subtract,
                        left: sh_w,
                        right: one,
                    });
                    let lo = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: base_mask,
                        right: offset,
                    });
                    let zero = self.lit_u32(0);
                    self.store_sgpr_u32(sdst, lo);
                    if sdst <= 104 {
                        self.store_sgpr_u32(sdst + 1, zero);
                    }
                }
                true
            }
            // s_mul_i32
            0x26 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Multiply,
                    left: l,
                    right: r,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_bfe_u32: unsigned bitfield extract
            //   offset = src1[4:0], width = src1[22:16]
            //   sdst = (width == 0) ? 0 : ((src0 >> offset) & mask(width))
            0x27 => {
                let s0 = self.read_src_u32(s0_u(), literal);
                let s1 = self.read_src_u32(s1_u(), literal);
                let res = if let Expression::Literal(Literal::U32(spec)) = self.func.expressions[s1]
                {
                    let offset = spec & 31;
                    let width = (spec >> 16) & 0x7F;
                    if width == 0 {
                        self.lit_u32(0)
                    } else {
                        let shifted = if offset == 0 {
                            s0
                        } else {
                            let off = self.lit_u32(offset);
                            self.emit_bin(BinaryOperator::ShiftRight, s0, off)
                        };
                        if offset + width >= 32 {
                            shifted
                        } else {
                            let mask = self.lit_u32((1u32 << width) - 1);
                            self.emit_bin(BinaryOperator::And, shifted, mask)
                        }
                    }
                } else {
                    let mask31 = self.lit_u32(31);
                    let offset = self.emit_bin(BinaryOperator::And, s1, mask31);
                    let shift16 = self.lit_u32(16);
                    let s1_hi = self.emit_bin(BinaryOperator::ShiftRight, s1, shift16);
                    let mask7f = self.lit_u32(0x7F);
                    let width = self.emit_bin(BinaryOperator::And, s1_hi, mask7f);
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, s0, offset);
                    let safe_w = self.emit_expr(Expression::Math {
                        fun: MathFunction::Min,
                        arg: width,
                        arg1: Some(mask31),
                        arg2: None,
                        arg3: None,
                    });
                    let one = self.lit_u32(1);
                    let one_shl = self.emit_bin(BinaryOperator::ShiftLeft, one, safe_w);
                    let narrow_mask = self.emit_bin(BinaryOperator::Subtract, one_shl, one);
                    let lit32 = self.lit_u32(32);
                    let wide = self.emit_bin(BinaryOperator::GreaterEqual, width, lit32);
                    let all_ones = self.lit_u32(0xFFFF_FFFF);
                    let eff_mask = self.emit_select(wide, all_ones, narrow_mask);
                    let extracted = self.emit_bin(BinaryOperator::And, shifted, eff_mask);
                    let zero = self.lit_u32(0);
                    let is_zero_w = self.emit_bin(BinaryOperator::Equal, width, zero);
                    self.emit_select(is_zero_w, zero, extracted)
                };
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_bfe_i32: signed bitfield extract (offset = src1[4:0], width = src1[22:16])
            0x28 => {
                let s0_i = self.read_src_i32(s0_u(), literal);
                let s1 = self.read_src_u32(s1_u(), literal);
                let (offset, width) =
                    if let Expression::Literal(Literal::U32(spec)) = self.func.expressions[s1] {
                        (self.lit_u32(spec & 31), self.lit_u32((spec >> 16) & 0x7F))
                    } else {
                        let mask31 = self.lit_u32(31);
                        let offset = self.emit_bin(BinaryOperator::And, s1, mask31);
                        let shift16 = self.lit_u32(16);
                        let s1_hi = self.emit_bin(BinaryOperator::ShiftRight, s1, shift16);
                        let mask7f = self.lit_u32(0x7F);
                        let width = self.emit_bin(BinaryOperator::And, s1_hi, mask7f);
                        (offset, width)
                    };
                let res_i = self.emit_bfe_i32(s0_i, offset, width);
                let res_u = self.bitcast_i32_to_u32(res_i);
                self.store_sgpr_u32(sdst, res_u);
                self.update_scc_nonzero(res_u);
                true
            }
            // s_bfe_u64: unsigned 64-bit bitfield extract (offset = src1[5:0], width = src1[22:16])
            0x29 => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let s1 = self.read_src_u32(s1_u(), literal);
                let (r_lo, r_hi) = if let Expression::Literal(Literal::U32(spec)) =
                    self.func.expressions[s1]
                {
                    let offset = spec & 63;
                    let width = (spec >> 16) & 0x7F;
                    if width == 0 {
                        (self.lit_u32(0), self.lit_u32(0))
                    } else {
                        let off_lit = self.lit_u32(offset);
                        let (s_lo, s_hi) =
                            self.emit_shift64(Shift64Kind::LogicalRight, lo, hi, off_lit);
                        let mask64: u64 = if width >= 64 {
                            u64::MAX
                        } else {
                            (1u64 << width) - 1
                        };
                        let m_lo = self.lit_u32(mask64 as u32);
                        let m_hi = self.lit_u32((mask64 >> 32) as u32);
                        (
                            self.emit_bin(BinaryOperator::And, s_lo, m_lo),
                            self.emit_bin(BinaryOperator::And, s_hi, m_hi),
                        )
                    }
                } else {
                    let mask63 = self.lit_u32(63);
                    let mask31 = self.lit_u32(31);
                    let mask7f = self.lit_u32(0x7F);
                    let shift16 = self.lit_u32(16);
                    let c32 = self.lit_u32(32);
                    let c64 = self.lit_u32(64);
                    let zero = self.lit_u32(0);
                    let one = self.lit_u32(1);
                    let all_ones = self.lit_u32(0xFFFF_FFFF);
                    let offset = self.emit_bin(BinaryOperator::And, s1, mask63);
                    let s1_hi = self.emit_bin(BinaryOperator::ShiftRight, s1, shift16);
                    let width = self.emit_bin(BinaryOperator::And, s1_hi, mask7f);
                    let (s_lo, s_hi) =
                        self.emit_shift64(Shift64Kind::LogicalRight, lo, hi, offset);

                    let w_lo_safe = self.emit_bin(BinaryOperator::And, width, mask31);
                    let sh_lo = self.emit_bin(BinaryOperator::ShiftLeft, one, w_lo_safe);
                    let m_lo_part = self.emit_bin(BinaryOperator::Subtract, sh_lo, one);
                    let ge32 = self.emit_bin(BinaryOperator::GreaterEqual, width, c32);
                    let mask_lo = self.emit_select(ge32, all_ones, m_lo_part);

                    let w_hi_raw = self.emit_bin(BinaryOperator::Subtract, width, c32);
                    let w_hi_safe = self.emit_bin(BinaryOperator::And, w_hi_raw, mask31);
                    let sh_hi = self.emit_bin(BinaryOperator::ShiftLeft, one, w_hi_safe);
                    let m_hi_part = self.emit_bin(BinaryOperator::Subtract, sh_hi, one);
                    let le32 = self.emit_bin(BinaryOperator::LessEqual, width, c32);
                    let ge64 = self.emit_bin(BinaryOperator::GreaterEqual, width, c64);
                    let m_hi_nz = self.emit_select(ge64, all_ones, m_hi_part);
                    let mask_hi = self.emit_select(le32, zero, m_hi_nz);

                    (
                        self.emit_bin(BinaryOperator::And, s_lo, mask_lo),
                        self.emit_bin(BinaryOperator::And, s_hi, mask_hi),
                    )
                };
                self.store_sdst_pair(sdst, r_lo, r_hi);
                self.update_scc_nonzero_pair(r_lo, r_hi);
                true
            }
            // s_bfe_i64: signed 64-bit bitfield extract (offset = src1[5:0], width = src1[22:16])
            0x2A => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let s1 = self.read_src_u32(s1_u(), literal);
                let (r_lo, r_hi) = if let Expression::Literal(Literal::U32(spec)) =
                    self.func.expressions[s1]
                {
                    let offset = spec & 63;
                    let width = (spec >> 16) & 0x7F;
                    if width == 0 {
                        (self.lit_u32(0), self.lit_u32(0))
                    } else if offset + width >= 64 {
                        let off_lit = self.lit_u32(offset);
                        self.emit_shift64(Shift64Kind::ArithmeticRight, lo, hi, off_lit)
                    } else {
                        let lsh = self.lit_u32(64 - (offset + width));
                        let rsh = self.lit_u32(64 - width);
                        let (t_lo, t_hi) = self.emit_shift64(Shift64Kind::Left, lo, hi, lsh);
                        self.emit_shift64(Shift64Kind::ArithmeticRight, t_lo, t_hi, rsh)
                    }
                } else {
                    let mask63 = self.lit_u32(63);
                    let mask7f = self.lit_u32(0x7F);
                    let shift16 = self.lit_u32(16);
                    let c64 = self.lit_u32(64);
                    let zero = self.lit_u32(0);
                    let offset = self.emit_bin(BinaryOperator::And, s1, mask63);
                    let s1_hi = self.emit_bin(BinaryOperator::ShiftRight, s1, shift16);
                    let width = self.emit_bin(BinaryOperator::And, s1_hi, mask7f);
                    let sum = self.emit_bin(BinaryOperator::Add, offset, width);
                    let is_wide = self.emit_bin(BinaryOperator::GreaterEqual, sum, c64);
                    let is_zero = self.emit_bin(BinaryOperator::Equal, width, zero);
                    let (w_lo, w_hi) =
                        self.emit_shift64(Shift64Kind::ArithmeticRight, lo, hi, offset);
                    let lsh_raw = self.emit_bin(BinaryOperator::Subtract, c64, sum);
                    let lsh = self.emit_bin(BinaryOperator::And, lsh_raw, mask63);
                    let rsh_raw = self.emit_bin(BinaryOperator::Subtract, c64, width);
                    let rsh = self.emit_bin(BinaryOperator::And, rsh_raw, mask63);
                    let (t_lo, t_hi) = self.emit_shift64(Shift64Kind::Left, lo, hi, lsh);
                    let (n_lo, n_hi) =
                        self.emit_shift64(Shift64Kind::ArithmeticRight, t_lo, t_hi, rsh);
                    let nz_lo = self.emit_select(is_wide, w_lo, n_lo);
                    let nz_hi = self.emit_select(is_wide, w_hi, n_hi);
                    (
                        self.emit_select(is_zero, zero, nz_lo),
                        self.emit_select(is_zero, zero, nz_hi),
                    )
                };
                self.store_sdst_pair(sdst, r_lo, r_hi);
                self.update_scc_nonzero_pair(r_lo, r_hi);
                true
            }
            // s_absdiff_i32: unsigned |i32(src0) - i32(src1)|; scc = (res != 0)
            0x2C => {
                let a_i = self.read_src_i32(s0_u(), literal);
                let b_i = self.read_src_i32(s1_u(), literal);
                let a_u = self.bitcast_i32_to_u32(a_i);
                let b_u = self.bitcast_i32_to_u32(b_i);
                let a_ge_b = self.emit_bin(BinaryOperator::GreaterEqual, a_i, b_i);
                let ab = self.emit_bin(BinaryOperator::Subtract, a_u, b_u);
                let ba = self.emit_bin(BinaryOperator::Subtract, b_u, a_u);
                let res = self.emit_select(a_ge_b, ab, ba);
                self.store_sgpr_u32(sdst, res);
                self.update_scc_nonzero(res);
                true
            }
            // s_lshl{1,2,3,4}_add_u32
            0x2E..=0x31 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let sh = self.lit_u32(u32::from(op - 0x2D));
                let shifted = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::ShiftLeft,
                    left: l,
                    right: sh,
                });
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: shifted,
                    right: r,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            // s_pack_ll_b32_b16 / s_pack_lh_b32_b16 / s_pack_hh_b32_b16
            0x32..=0x34 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let mask_lo = self.lit_u32(0x0000_FFFF);
                let mask_hi = self.lit_u32(0xFFFF_0000);
                let sh16 = self.lit_u32(16);
                let lo_half = if op == 0x34 {
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftRight,
                        left: l,
                        right: sh16,
                    })
                } else {
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: l,
                        right: mask_lo,
                    })
                };
                let hi_half = if op == 0x32 {
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: r,
                        right: sh16,
                    })
                } else {
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::And,
                        left: r,
                        right: mask_hi,
                    })
                };
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::InclusiveOr,
                    left: lo_half,
                    right: hi_half,
                });
                self.store_sgpr_u32(sdst, res);
                true
            }
            _ => false,
        }
    }

    /// Bit-exact SWAR 8-quad collapse for `s_quadmask_b32` / `s_quadmask_b64`:
    /// output bit `q` (`0..8`) = `(word[4q+3 : 4q] != 0)` in 10 ops instead of 28.
    fn emit_quadmask_word(&mut self, word: Handle<Expression>) -> Handle<Expression> {
        let c1 = self.lit_u32(1);
        let c2 = self.lit_u32(2);
        let c3 = self.lit_u32(3);
        let c6 = self.lit_u32(6);
        let c12 = self.lit_u32(12);
        let m_nibble = self.lit_u32(0x1111_1111);
        let m_pair = self.lit_u32(0x0303_0303);
        let m_quad = self.lit_u32(0x000F_000F);
        let m_byte = self.lit_u32(0x0000_00FF);

        // OR every 4-bit nibble down into bit 4*q.
        let r1 = self.emit_bin(BinaryOperator::ShiftRight, word, c1);
        let t1 = self.emit_bin(BinaryOperator::InclusiveOr, word, r1);
        let r2 = self.emit_bin(BinaryOperator::ShiftRight, t1, c2);
        let t2 = self.emit_bin(BinaryOperator::InclusiveOr, t1, r2);
        let b0 = self.emit_bin(BinaryOperator::And, t2, m_nibble);

        // Compact bits {0,4,8,12,16,20,24,28} -> {0..7} via 3 SWAR shift-or-mask steps.
        let b0_s = self.emit_bin(BinaryOperator::ShiftRight, b0, c3);
        let b1_raw = self.emit_bin(BinaryOperator::InclusiveOr, b0, b0_s);
        let b1 = self.emit_bin(BinaryOperator::And, b1_raw, m_pair);

        let b1_s = self.emit_bin(BinaryOperator::ShiftRight, b1, c6);
        let b2_raw = self.emit_bin(BinaryOperator::InclusiveOr, b1, b1_s);
        let b2 = self.emit_bin(BinaryOperator::And, b2_raw, m_quad);

        let b2_s = self.emit_bin(BinaryOperator::ShiftRight, b2, c12);
        let b3_raw = self.emit_bin(BinaryOperator::InclusiveOr, b2, b2_s);
        self.emit_bin(BinaryOperator::And, b3_raw, m_byte)
    }
}
