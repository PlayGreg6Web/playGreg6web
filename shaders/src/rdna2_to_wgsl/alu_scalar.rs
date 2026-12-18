
use naga::{
    BinaryOperator, Expression, Handle, Literal, MathFunction, Span, Statement, UnaryOperator,
};

use crate::convert::ShaderStage;
use crate::rdna2::{SENDMSG_ID_GS, SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE, sendmsg_id};

use super::ir_state::IrEmitter;
use super::isa_helpers::{Shift64Kind, checked_vgpr_reg};
use super::origin_lattice::decode_inline_u32_src;

impl IrEmitter {
    /// Store a wave-bitmask result (`s_brev_b32/b64`, `s_bitreplicate_b64_b32`, `s_bfm_b32/b64`).
    /// When writing directly to `exec` (126) or `vcc` (106) under per-lane compute exec tracking,
    /// slice the bitmask at this lane's wave index instead of storing bit 0 (`res & 1u`) into the
    /// per-lane boolean predicate.
    fn store_wave_bitmask_dst(
        &mut self,
        sdst: u8,
        lo: Handle<Expression>,
        hi: Option<Handle<Expression>>,
    ) {
        if self.wave_lane_exec_active() && (sdst == 126 || sdst == 106) {
            let hi_val = hi.unwrap_or_else(|| self.lit_u32(0));
            if sdst == 126 {
                self.store_exec_from_wave_bitmask(lo, hi_val);
            } else {
                let bit = self.extract_compute_lane_bit_from_mask(lo, hi_val);
                let zero = self.lit_u32(0);
                let cond = self.emit_bin(BinaryOperator::NotEqual, bit, zero);
                self.store_vcc(cond);
            }
        } else if let Some(hi_val) = hi {
            self.store_sdst_pair(sdst, lo, hi_val);
        } else {
            self.store_sgpr_u32(sdst, lo);
        }
    }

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
                        let cond = self.emit_bin(BinaryOperator::LogicalAnd, is_lane0, rec_ok);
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
                let single_lane_exec = !self.subgroups_active() && !self.cur_inst_reads_wave_exec_ballot()
                    && self.exec_local.is_some() && (ssrc0 == 126 || ssrc1 == 126);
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
                let src_ballot = self.ssrc_is_wave_ballot_or_exec(ssrc0, false);
                let src_lane = self.ssrc_is_wave_lane_idx(ssrc0);
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                if (sdst == 126 || sdst == 127) && self.is_wave_bitmask_ssrc(ssrc0, false) {
                    self.store_compute_exec_half_from_wave_bitmask(ssrc0, v, sdst == 127);
                } else if (sdst == 106 || sdst == 107)
                    && !self.vcc_is_u32
                    && self.is_wave_bitmask_ssrc(ssrc0, false)
                {
                    self.store_compute_vcc_half_from_wave_bitmask(v, sdst == 107);
                } else {
                    self.store_sgpr_u32(sdst, v);
                    if src_ballot && sdst <= 105 { self.mark_wave_ballot_sgpr(sdst, false); }
                    if src_lane && sdst <= 105 { self.mark_wave_lane_idx_sgpr(sdst); }
                }
                if op == 0x09 {
                    self.update_scc_nonzero(v);
                }
                true
            }
            // s_mov_b64 / s_wqm_b64: 64-bit scalar register-pair move (evaluate both halves before storing).
            // s_wqm_b64 (0x0A) also updates SCC = (D.u64 != 0).
            0x04 | 0x0A => {
                let src_ballot = self.ssrc_is_wave_ballot_or_exec(ssrc0, true);
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let single_lane_mask = !self.subgroups_active() && !src_ballot
                    && ((self.exec_local.is_some() && (sdst == 126 || ssrc0 == 126))
                        || sdst == 106);
                match sdst {
                    0..=104 => {
                        self.store_sgpr_u32(sdst, lo);
                        self.store_sgpr_u32(sdst + 1, hi);
                        if src_ballot { self.mark_wave_ballot_sgpr(sdst, true); }
                    }
                    105 => {
                        self.store_sgpr_u32(105, lo);
                    }
                    106 if self.subgroups_active() => self.store_vcc_from_mask(lo, hi),
                    106 if self.is_wave_bitmask_ssrc(ssrc0, true) => {
                        self.store_compute_vcc_from_wave_bitmask(lo, hi);
                        if src_ballot && self.vcc_is_u32 { self.mark_wave_ballot_sgpr(106, !self.is_wave32); }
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
                    126 => {
                        if self.is_wave_bitmask_ssrc(ssrc0, true) {
                            if ssrc0 == 193 {
                                if let Some(local) = self.exec_local {
                                    let one = self.lit_u32(1);
                                    self.store_local(local, one);
                                }
                            } else {
                                self.store_exec_from_wave_bitmask(lo, hi);
                            }
                        } else {
                            self.store_exec_from_mask(lo, hi);
                        }
                    }
                    _ => {}
                }
                if op == 0x0A {
                    if single_lane_mask {
                        let one = self.lit_u32(1);
                        let lo_bit = self.emit_bin(BinaryOperator::And, lo, one);
                        self.update_scc_nonzero(lo_bit);
                    } else {
                        self.update_scc_nonzero_pair(lo, hi);
                    }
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
                let single_lane_mask = !self.subgroups_active()
                    && ((self.exec_local.is_some() && (sdst == 126 || ssrc0 == 126))
                        || sdst == 106);
                if single_lane_mask {
                    let nlo_raw = self.emit_bit_not(lo);
                    let one = self.lit_u32(1);
                    let nlo = self.emit_bin(BinaryOperator::And, nlo_raw, one);
                    let zero = self.lit_u32(0);
                    self.store_sdst_pair(sdst, nlo, zero);
                    self.update_scc_nonzero(nlo);
                } else {
                    let nlo_raw = self.emit_bit_not(lo);
                    let nhi_raw = self.emit_bit_not(hi);
                    let (nlo, nhi) = if self.subgroups_active()
                        && (sdst == 126 || ssrc0 == 126 || sdst == 106)
                    {
                        self.mask_to_active_subgroup_lanes(nlo_raw, nhi_raw, true)
                    } else {
                        (nlo_raw, nhi_raw)
                    };
                    self.store_sdst_pair(sdst, nlo, nhi);
                    self.update_scc_nonzero_pair(nlo, nhi);
                }
                true
            }
            // s_brev_b32
            0x0B => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let res = if let Expression::Literal(Literal::U32(raw)) = self.func.expressions[v] {
                    self.lit_u32(raw.reverse_bits())
                } else {
                    self.emit_expr(Expression::Math {
                        fun: MathFunction::ReverseBits,
                        arg: v,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    })
                };
                self.store_wave_bitmask_dst(sdst, res, None);
                true
            }
            // s_brev_b64: 64-bit bit-reversal across SGPR pair
            0x0C => {
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let lit_pair = match (&self.func.expressions[lo], &self.func.expressions[hi]) {
                    (
                        Expression::Literal(Literal::U32(lo_raw)),
                        Expression::Literal(Literal::U32(hi_raw)),
                    ) => Some((*lo_raw, *hi_raw)),
                    _ => None,
                };
                let (rev_lo, rev_hi) = if let Some((lo_raw, hi_raw)) = lit_pair {
                    (
                        self.lit_u32(hi_raw.reverse_bits()),
                        self.lit_u32(lo_raw.reverse_bits()),
                    )
                } else {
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
                    (rev_lo, rev_hi)
                };
                self.store_wave_bitmask_dst(sdst, rev_lo, Some(rev_hi));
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
                let is_ballot = self.ssrc_is_wave_ballot_or_exec(ssrc0, false);
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let inv = self.emit_bit_not(v);
                let ctz = self.emit_math(MathFunction::CountTrailingZeros, inv, None, None);
                let zero = self.lit_u32(0);
                let is_zero = self.emit_bin(BinaryOperator::Equal, inv, zero);
                let neg_one = self.lit_u32(0xFFFF_FFFF);
                let res = self.emit_select(is_zero, neg_one, ctz);
                self.store_sgpr_u32(sdst, res);
                if is_ballot { self.mark_wave_lane_idx_sgpr(sdst); }
                true
            }
            // s_ff0_i32_b64 (0x12) / s_ff1_i32_b64 (0x14): find first 0/1 bit from LSB in 64-bit src0
            0x12 | 0x14 => {
                let is_ballot = self.ssrc_is_wave_ballot_or_exec(ssrc0, true);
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
                if is_ballot { self.mark_wave_lane_idx_sgpr(sdst); }
                true
            }
            // s_ff1_i32_b32: find first 1 bit from LSB; returns -1 (0xFFFFFFFF) when src0 == 0
            0x13 => {
                let is_ballot = self.ssrc_is_wave_ballot_or_exec(ssrc0, false);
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
                if is_ballot { self.mark_wave_lane_idx_sgpr(sdst); }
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
                let makes_mask = op == 0x1D && self.ssrc_is_wave_lane_idx(ssrc0);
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
                if makes_mask { self.mark_wave_ballot_sgpr(sdst, false); }
                true
            }
            // s_bitset0_b64 (0x1C) / s_bitset1_b64 (0x1E): clear/set bit (src0 & 63) in 64-bit sdst
            0x1C | 0x1E => {
                let makes_mask = op == 0x1E && self.ssrc_is_wave_lane_idx(ssrc0);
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
                if makes_mask { self.mark_wave_ballot_sgpr(sdst, true); }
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
            // s_abs_i32: D.i32 = abs(S0.i32); SCC = (D != 0)
            0x34 => {
                let v = self.read_src_i32(u16::from(ssrc0), literal);
                let u = if let Expression::Literal(Literal::I32(raw)) = self.func.expressions[v] {
                    self.lit_u32(raw.wrapping_abs() as u32)
                } else {
                    let a = self.emit_expr(Expression::Math {
                        fun: MathFunction::Abs,
                        arg: v,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    self.bitcast_i32_to_u32(a)
                };
                self.store_sgpr_u32(sdst, u);
                self.update_scc_nonzero(u);
                true
            }
            // s_bitreplicate_b64_b32: replicate each bit i (0..31) of 32-bit src0 into
            // adjacent bit pair (2*i, 2*i + 1) of 64-bit sdst
            0x3B => {
                let v = self.read_src_u32(u16::from(ssrc0), literal);
                let (lo, hi) = if let Expression::Literal(Literal::U32(raw)) =
                    self.func.expressions[v]
                {
                    let mut out = 0u64;
                    for i in 0..32u32 {
                        if ((raw >> i) & 1) != 0 {
                            out |= 3u64 << (i * 2);
                        }
                    }
                    (self.lit_u32(out as u32), self.lit_u32((out >> 32) as u32))
                } else {
                    let mask16 = self.lit_u32(0x0000_FFFF);
                    let sh16 = self.lit_u32(16);
                    let lo_in = self.emit_bin(BinaryOperator::And, v, mask16);
                    let hi_in = self.emit_bin(BinaryOperator::ShiftRight, v, sh16);
                    let lo = self.emit_bitreplicate_half(lo_in);
                    let hi = self.emit_bitreplicate_half(hi_in);
                    (lo, hi)
                };
                self.store_wave_bitmask_dst(sdst, lo, Some(hi));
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
            // s_addk_i32: D.i32 = D.i32 + sext16(simm16); SCC = signed overflow
            0x0F => {
                let lhs = self.load_sgpr_u32(sdst);
                let rhs = self.lit_u32(imm_u32);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: lhs,
                    right: rhs,
                });
                let scc = self
                    .scc_local
                    .is_some()
                    .then(|| self.emit_signed_add_overflow(lhs, rhs, res));
                self.store_sgpr_u32(sdst, res);
                if let Some(scc) = scc {
                    self.store_scc(scc);
                }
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
            // s_add_u32 / s_add_i32: SCC = unsigned carry (0x00) / signed overflow (0x02)
            0x00 | 0x02 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Add,
                    left: l,
                    right: r,
                });
                let scc = self.scc_local.is_some().then(|| {
                    if op == 0x00 {
                        self.emit_bin(BinaryOperator::Less, res, l)
                    } else {
                        self.emit_signed_add_overflow(l, r, res)
                    }
                });
                self.store_sgpr_u32(sdst, res);
                if let Some(scc) = scc {
                    self.store_scc(scc);
                }
                true
            }
            // s_sub_u32 / s_sub_i32: SCC = unsigned borrow (0x01) / signed overflow (0x03)
            0x01 | 0x03 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let res = self.emit_expr(Expression::Binary {
                    op: BinaryOperator::Subtract,
                    left: l,
                    right: r,
                });
                let scc = self.scc_local.is_some().then(|| {
                    if op == 0x01 {
                        self.emit_bin(BinaryOperator::Less, l, r)
                    } else {
                        self.emit_signed_sub_overflow(l, r, res)
                    }
                });
                self.store_sgpr_u32(sdst, res);
                if let Some(scc) = scc {
                    self.store_scc(scc);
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
            // s_min_i32 / s_max_i32: SCC = (S0.i32 < S1.i32) / (S0.i32 > S1.i32)
            0x06 | 0x08 => {
                let l = self.read_src_i32(s0_u(), literal);
                let r = self.read_src_i32(s1_u(), literal);
                let (fun, cmp_op) = if op == 0x06 {
                    (MathFunction::Min, BinaryOperator::Less)
                } else {
                    (MathFunction::Max, BinaryOperator::Greater)
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                let u = self.bitcast_i32_to_u32(res);
                let scc = self
                    .scc_local
                    .is_some()
                    .then(|| self.emit_bin(cmp_op, l, r));
                self.store_sgpr_u32(sdst, u);
                if let Some(scc) = scc {
                    self.store_scc(scc);
                }
                true
            }
            // s_min_u32 / s_max_u32: SCC = (S0.u32 < S1.u32) / (S0.u32 > S1.u32)
            0x07 | 0x09 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let (fun, cmp_op) = if op == 0x07 {
                    (MathFunction::Min, BinaryOperator::Less)
                } else {
                    (MathFunction::Max, BinaryOperator::Greater)
                };
                let res = self.emit_expr(Expression::Math {
                    fun,
                    arg: l,
                    arg1: Some(r),
                    arg2: None,
                    arg3: None,
                });
                let scc = self
                    .scc_local
                    .is_some()
                    .then(|| self.emit_bin(cmp_op, l, r));
                self.store_sgpr_u32(sdst, res);
                if let Some(scc) = scc {
                    self.store_scc(scc);
                }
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
                self.maybe_mark_cselect64_wave_ballot(sdst, ssrc0, ssrc1);
                true
            }
            // s_{and,or,xor,andn2,orn2,nand,nor,xnor}_b64 on SGPR pairs; scc = ((lo | hi) != 0u).
            // In single-lane `exec_mask` mode (`exec` is 1-bit `0u`/`1u` with zero high dword),
            // any 64-bit bitwise op touching `exec` (or writing single-lane `vcc` without
            // subgroups) operates on lane 0: masking `lo` to bit 0 with `hi = 0u` prevents
            // inverted upper bits `[63:1]` from keeping `scc` permanently true on `s_andn2_b64` /
            // `s_orn2_b64` / `s_nand_b64` / `s_nor_b64` loop-exit checks (#663).
            0x0F | 0x11 | 0x13 | 0x15 | 0x17 | 0x19 | 0x1B | 0x1D => {
                if self.try_translate_sop2_bitwise64_wave(op, sdst, ssrc0, ssrc1, literal) { return true; }
                let (l_lo, l_hi) = self.read_ssrc_pair(ssrc0, literal);
                let (r_lo, r_hi) = self.read_ssrc_pair(ssrc1, literal);
                let single_lane_mask = !self.subgroups_active()
                    && ((self.exec_local.is_some()
                        && (sdst == 126 || ssrc0 == 126 || ssrc1 == 126))
                        || sdst == 106);
                if single_lane_mask {
                    let raw_lo = self.emit_sop2_bitwise_half(op, l_lo, r_lo);
                    let one = self.lit_u32(1);
                    let lo = self.emit_bin(BinaryOperator::And, raw_lo, one);
                    let zero = self.lit_u32(0);
                    self.store_sdst_pair(sdst, lo, zero);
                    self.update_scc_nonzero(lo);
                } else {
                    let lo_raw = self.emit_sop2_bitwise_half(op, l_lo, r_lo);
                    let hi_raw = self.emit_sop2_bitwise_half(op, l_hi, r_hi);
                    let (lo, hi) = if self.subgroups_active()
                        && (sdst == 126 || ssrc0 == 126 || ssrc1 == 126 || sdst == 106)
                        && matches!(op, 0x15 | 0x17 | 0x19 | 0x1B | 0x1D)
                    {
                        self.mask_to_active_subgroup_lanes(lo_raw, hi_raw, true)
                    } else {
                        (lo_raw, hi_raw)
                    };
                    self.store_sdst_pair(sdst, lo, hi);
                    self.update_scc_nonzero_pair(lo, hi);
                }
                true
            }
            // s_lshl_b64 / s_lshr_b64 / s_ashr_i64: 64-bit pair shift by (src1 & 63); scc = result != 0
            0x1F | 0x21 | 0x23 => {
                let makes_mask = op == 0x1F && ssrc0 == 129 && self.ssrc_is_wave_lane_idx(ssrc1);
                let (lo, hi) = self.read_ssrc_pair(ssrc0, literal);
                let amount = self.read_src_u32(s1_u(), literal);
                let kind = match op {
                    0x1F => Shift64Kind::Left,
                    0x21 => Shift64Kind::LogicalRight,
                    _ => Shift64Kind::ArithmeticRight,
                };
                let (rlo, rhi) = self.emit_shift64(kind, lo, hi, amount);
                self.store_sdst_pair(sdst, rlo, rhi);
                if makes_mask { self.mark_wave_ballot_sgpr(sdst, true); }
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
                self.translate_sop2_bitwise32_wave(op, sdst, ssrc0, ssrc1, literal);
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
                let makes_mask = op == 0x1E && ssrc0 == 129 && self.ssrc_is_wave_lane_idx(ssrc1);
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
                if makes_mask { self.mark_wave_ballot_sgpr(sdst, false); }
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
                let res = if let (Some(w_i), Some(o_i)) = (
                    decode_inline_u32_src(s0_u(), literal),
                    decode_inline_u32_src(s1_u(), literal),
                ) {
                    let w = (w_i as u32) & 31;
                    let o = (o_i as u32) & 31;
                    let base = (1u32 << w).wrapping_sub(1);
                    self.lit_u32(base.wrapping_shl(o))
                } else {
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
                    self.emit_expr(Expression::Binary {
                        op: BinaryOperator::ShiftLeft,
                        left: base_mask,
                        right: offset,
                    })
                };
                self.store_wave_bitmask_dst(sdst, res, None);
                true
            }
            // s_bfm_b64: ((1u64 << (s0 & 63)) - 1u64) << (s1 & 63) -> s[sdst:sdst+1]
            0x25 => {
                let (lo, hi) = if let (Some(w_i), Some(o_i)) = (
                    decode_inline_u32_src(s0_u(), literal),
                    decode_inline_u32_src(s1_u(), literal),
                ) {
                    let w = (w_i as u32) & 63;
                    let o = (o_i as u32) & 63;
                    let base: u64 = (1u64 << w) - 1;
                    let val = base.wrapping_shl(o);
                    (self.lit_u32(val as u32), self.lit_u32((val >> 32) as u32))
                } else {
                    let l = self.read_src_u32(s0_u(), literal);
                    let r = self.read_src_u32(s1_u(), literal);
                    // Build base64 = (1u64 << count) - 1u64 where count = l & 63u (0..=63):
                    //   count == 0  -> (0, 0)
                    //   1..=31      -> ((1u << count) - 1u, 0)
                    //   count == 32 -> (0xFFFF_FFFFu, 0)
                    //   33..=63     -> (0xFFFF_FFFFu, (1u << (count - 32)) - 1u)
                    let (base_lo, base_hi) = if let Expression::Literal(Literal::U32(raw_w)) =
                        self.func.expressions[l]
                    {
                        let base = (1u64 << (raw_w & 63)) - 1;
                        (self.lit_u32(base as u32), self.lit_u32((base >> 32) as u32))
                    } else {
                        let mask63 = self.lit_u32(63);
                        let mask31 = self.lit_u32(31);
                        let c32 = self.lit_u32(32);
                        let zero = self.lit_u32(0);
                        let one = self.lit_u32(1);
                        let all_ones = self.lit_u32(0xFFFF_FFFF);
                        let count = self.emit_bin(BinaryOperator::And, l, mask63);
                        let c5 = self.emit_bin(BinaryOperator::And, count, mask31);
                        let ge32 = self.emit_bin(BinaryOperator::GreaterEqual, count, c32);
                        let sh = self.emit_bin(BinaryOperator::ShiftLeft, one, c5);
                        let part = self.emit_bin(BinaryOperator::Subtract, sh, one);
                        let base_lo = self.emit_select(ge32, all_ones, part);
                        let base_hi = self.emit_select(ge32, part, zero);
                        (base_lo, base_hi)
                    };
                    self.emit_shift64(Shift64Kind::Left, base_lo, base_hi, r)
                };
                self.store_wave_bitmask_dst(sdst, lo, Some(hi));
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
            // s_lshl{1,2,3,4}_add_u32: D = (S0 << k) + S1; SCC = (((u64(S0) << k) + u64(S1)) >= 2^32)
            0x2E..=0x31 => {
                let l = self.read_src_u32(s0_u(), literal);
                let r = self.read_src_u32(s1_u(), literal);
                let k = u32::from(op - 0x2D);
                let sh = self.lit_u32(k);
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
                let scc = self.scc_local.is_some().then(|| {
                    let hi_sh = self.lit_u32(32 - k);
                    let shifted_out = self.emit_bin(BinaryOperator::ShiftRight, l, hi_sh);
                    let zero = self.lit_u32(0);
                    let shift_ovf = self.emit_bin(BinaryOperator::NotEqual, shifted_out, zero);
                    let add_ovf = self.emit_bin(BinaryOperator::Less, res, shifted);
                    self.emit_bin(BinaryOperator::LogicalOr, shift_ovf, add_ovf)
                });
                self.store_sgpr_u32(sdst, res);
                if let Some(scc) = scc {
                    self.store_scc(scc);
                }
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

    /// Bit-exact SWAR 16-bit -> 32-bit bit replication for `s_bitreplicate_b64_b32`:
    /// given `half16` with bits `[31:16] == 0`, replicates each bit `i` (`0..16`) into
    /// adjacent output bits `(2*i, 2*i + 1)`.
    fn emit_bitreplicate_half(&mut self, half16: Handle<Expression>) -> Handle<Expression> {
        let mut x = half16;
        for (shift, mask) in [
            (8u32, 0x00FF_00FFu32),
            (4u32, 0x0F0F_0F0Fu32),
            (2u32, 0x3333_3333u32),
            (1u32, 0x5555_5555u32),
        ] {
            let sh = self.lit_u32(shift);
            let m = self.lit_u32(mask);
            let shifted = self.emit_bin(BinaryOperator::ShiftLeft, x, sh);
            let ored = self.emit_bin(BinaryOperator::InclusiveOr, x, shifted);
            x = self.emit_bin(BinaryOperator::And, ored, m);
        }
        let one = self.lit_u32(1);
        let x_sh1 = self.emit_bin(BinaryOperator::ShiftLeft, x, one);
        self.emit_bin(BinaryOperator::InclusiveOr, x, x_sh1)
    }

    /// Signed 32-bit addition overflow flag (`SCC` for `s_add_i32` / `s_addk_i32`):
    /// `(((res ^ lhs) & (res ^ rhs)) & 0x8000_0000u) != 0u`.
    fn emit_signed_add_overflow(
        &mut self,
        lhs: Handle<Expression>,
        rhs: Handle<Expression>,
        res: Handle<Expression>,
    ) -> Handle<Expression> {
        let sign_bit = self.lit_u32(0x8000_0000);
        let zero = self.lit_u32(0);
        let xor_l = self.emit_bin(BinaryOperator::ExclusiveOr, res, lhs);
        let xor_r = self.emit_bin(BinaryOperator::ExclusiveOr, res, rhs);
        let both = self.emit_bin(BinaryOperator::And, xor_l, xor_r);
        let msb = self.emit_bin(BinaryOperator::And, both, sign_bit);
        self.emit_bin(BinaryOperator::NotEqual, msb, zero)
    }

    /// Signed 32-bit subtraction overflow flag (`SCC` for `s_sub_i32`):
    /// `(((lhs ^ rhs) & (lhs ^ res)) & 0x8000_0000u) != 0u`.
    fn emit_signed_sub_overflow(
        &mut self,
        lhs: Handle<Expression>,
        rhs: Handle<Expression>,
        res: Handle<Expression>,
    ) -> Handle<Expression> {
        let sign_bit = self.lit_u32(0x8000_0000);
        let zero = self.lit_u32(0);
        let diff_signs = self.emit_bin(BinaryOperator::ExclusiveOr, lhs, rhs);
        let flipped_sign = self.emit_bin(BinaryOperator::ExclusiveOr, lhs, res);
        let both = self.emit_bin(BinaryOperator::And, diff_signs, flipped_sign);
        let msb = self.emit_bin(BinaryOperator::And, both, sign_bit);
        self.emit_bin(BinaryOperator::NotEqual, msb, zero)
    }
}

#[cfg(test)]
mod tests_alu_scalar_fixes {
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    use crate::rdna2_to_wgsl::{
        Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl,
    };
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn enc_sopp(op: u8, simm16: i16) -> u32 {
        (0b1011_1111_1u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16 as u16)
    }

    fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
        (0b1011_1110_1u32 << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(op) << 8)
            | u32::from(ssrc0)
    }

    fn enc_sopk(op: u8, sdst: u8, simm16: i16) -> u32 {
        (0b1011u32 << 28)
            | (u32::from(op & 0x1F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | u32::from(simm16 as u16)
    }

    fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
        (0b10u32 << 30)
            | (u32::from(op & 0x7F) << 23)
            | (u32::from(sdst & 0x7F) << 16)
            | (u32::from(ssrc1) << 8)
            | u32::from(ssrc0)
    }

    fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
        (0b0111_111u32 << 25)
            | (u32::from(vdst) << 17)
            | (u32::from(op) << 9)
            | u32::from(src0 & 0x1FF)
    }

    fn enc_smem(op: u8, sdata: u8, sbase: u8, soffset: u8, offset: u32) -> [u32; 2] {
        let w0 = (0b1111_01u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from(sbase & 0x3F);
        let w1 = (u32::from(soffset & 0x7F) << 25) | (offset & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
        let w0 = (0b1110_00u32 << 26)
            | (u32::from(op & 0x7F) << 18)
            | u32::from(offset & 0x0FFF);
        let w1 = (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn validate_wgsl_roundtrip(wgsl: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("WGSL parse failed:\n{wgsl}\nerror: {e}"));
        Validator::new(ValidationFlags::all(), Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("Naga validation failed:\n{wgsl}\nerror: {e}"));
        module
    }

    /// Build a compute shader that loads `(s20, s21)` from storage buffer dwords `[0, 1]`,
    /// runs `body` (which writes outputs to `s22`, `s23`, `s24`), and stores `(s22, s23, s24)`
    /// to storage buffer dwords `[2, 3, 4]`.
    fn compile_scalar_probe(body: &[u32]) -> (naga::Module, String, String) {
        let mut words = Vec::new();
        // s[10:11] = Table(s4, 0) -> load V# into s[16:19]
        words.push(enc_sop1(0x03, 10, 4));
        words.push(enc_sop1(0x03, 11, 128));
        words.extend_from_slice(&enc_smem(0x02, 16, 5, 0x7D, 0));
        words.push(enc_vop1(0x01, 1, 128)); // v1 = 0
        words.extend_from_slice(&enc_mubuf(0x0C, 0, 2, 1, 4)); // v2 = buf[0]
        words.extend_from_slice(&enc_mubuf(0x0C, 4, 3, 1, 4)); // v3 = buf[1]
        words.push(enc_vop1(0x02, 20, 256 + 2)); // v_readfirstlane_b32 s20, v2
        words.push(enc_vop1(0x02, 21, 256 + 3)); // v_readfirstlane_b32 s21, v3
        words.push(enc_sop1(0x03, 22, 128)); // s22 = 0
        words.push(enc_sop1(0x03, 23, 128)); // s23 = 0
        words.push(enc_sop1(0x03, 24, 128)); // s24 = 0
        words.extend_from_slice(body);
        words.push(enc_vop1(0x01, 4, 22)); // v4 = s22
        words.push(enc_vop1(0x01, 5, 23)); // v5 = s23
        words.push(enc_vop1(0x01, 6, 24)); // v6 = s24
        words.extend_from_slice(&enc_mubuf(0x1C, 8, 4, 1, 4)); // buf[2] = s22
        words.extend_from_slice(&enc_mubuf(0x1C, 12, 5, 1, 4)); // buf[3] = s23
        words.extend_from_slice(&enc_mubuf(0x1C, 16, 6, 1, 4)); // buf[4] = s24
        words.push(enc_sopp(0x01, 0)); // s_endpgm

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            workgroup_size: [1, 1, 1],
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
            .unwrap_or_else(|e| panic!("translation failed: {e}"));
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        let module = validate_wgsl_roundtrip(&out.wgsl);
        let buf_name = module
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                (g.space == naga::AddressSpace::Storage { access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE })
                    .then(|| g.name.clone())
                    .flatten()
            })
            .expect("read_write storage buffer");
        (module, buf_name, out.wgsl)
    }

    fn run_probe(module: &naga::Module, buf_name: &str, in0: u32, in1: u32) -> (u32, u32, u32) {
        let mem = Memory::new(module);
        let mut data = vec![Val::U(0); 8];
        data[0] = Val::U(in0);
        data[1] = Val::U(in1);
        mem.set(module, buf_name, Val::C(data));
        run_compute(module, &mem, "cs_main", [1, 1, 1]);
        let out = mem.get(module, buf_name);
        let c = out.comps();
        (c[2].u(), c[3].u(), c[4].u())
    }

    fn ref_bitreplicate(v: u32) -> (u32, u32) {
        let mut out = 0u64;
        for i in 0..32u32 {
            if ((v >> i) & 1) != 0 {
                out |= 3u64 << (i * 2);
            }
        }
        (out as u32, (out >> 32) as u32)
    }

    fn ref_bfm_b64(count: u32, offset: u32) -> (u32, u32) {
        let base = (1u64 << (count & 63)) - 1;
        let val = base.wrapping_shl(offset & 63);
        (val as u32, (val >> 32) as u32)
    }

    #[test]
    fn s_bitreplicate_b64_b32_dynamic_and_constant_bit_exact() {
        // Dynamic runtime SGPR path: s_bitreplicate_b64_b32 s[22:23], s20
        let (module, buf, _wgsl) = compile_scalar_probe(&[enc_sop1(0x3B, 22, 20)]);
        let mut cases = vec![
            0x0000_0000u32,
            0xFFFF_FFFF,
            0x0000_0001,
            0x8000_0000,
            0xA5A5_5A5A,
            0x0001_8000,
            0x0000_8000,
            0x0001_0000,
            0x1234_5678,
            0xF00D_CAFE,
        ];
        for bit in 0..32u32 {
            cases.push(1u32 << bit);
        }
        for v in cases {
            let (got_lo, got_hi, _) = run_probe(&module, &buf, v, 0);
            let (exp_lo, exp_hi) = ref_bitreplicate(v);
            assert_eq!(
                (got_lo, got_hi),
                (exp_lo, exp_hi),
                "dynamic s_bitreplicate_b64_b32({v:#010x})"
            );
        }

        // Constant literal path: s_bitreplicate_b64_b32 s[22:23], literal
        for &v in &[
            0x0000_0000u32,
            0xFFFF_FFFF,
            0x0000_0001,
            0x8000_0000,
            0xA5A5_5A5A,
            0x0001_8000,
        ] {
            let (cmod, cbuf, _) = compile_scalar_probe(&[enc_sop1(0x3B, 22, 0xFF), v]);
            let (got_lo, got_hi, _) = run_probe(&cmod, &cbuf, 0, 0);
            let (exp_lo, exp_hi) = ref_bitreplicate(v);
            assert_eq!(
                (got_lo, got_hi),
                (exp_lo, exp_hi),
                "literal s_bitreplicate_b64_b32({v:#010x})"
            );
        }
    }

    #[test]
    fn s_bfm_b64_dynamic_mixed_and_constant_bit_exact() {
        // 1. Both count and offset dynamic: s_bfm_b64 s[22:23], s20, s21
        let (module, buf, _wgsl) = compile_scalar_probe(&[enc_sop2(0x25, 22, 20, 21)]);
        let counts = [
            0u32, 1, 2, 15, 16, 31, 32, 33, 48, 62, 63, 64, 65, 95, 96, 127, u32::MAX,
        ];
        let offsets = [
            0u32, 1, 2, 15, 16, 24, 31, 32, 33, 48, 62, 63, 64, 65, 96, 127, u32::MAX,
        ];
        for &c in &counts {
            for &o in &offsets {
                let (got_lo, got_hi, _) = run_probe(&module, &buf, c, o);
                let (exp_lo, exp_hi) = ref_bfm_b64(c, o);
                assert_eq!(
                    (got_lo, got_hi),
                    (exp_lo, exp_hi),
                    "dynamic s_bfm_b64(count={c}, offset={o})"
                );
            }
        }

        // 2. Constant count (inline 0, 16, 32, 48, 63) + dynamic offset
        for c in [0u8, 16, 32, 48, 63] {
            let (cmod, cbuf, _) = compile_scalar_probe(&[enc_sop2(0x25, 22, 128 + c, 21)]);
            for &o in &[0u32, 1, 16, 31, 32, 48, 63, 64, 95] {
                let (got_lo, got_hi, _) = run_probe(&cmod, &cbuf, 0, o);
                let (exp_lo, exp_hi) = ref_bfm_b64(u32::from(c), o);
                assert_eq!(
                    (got_lo, got_hi),
                    (exp_lo, exp_hi),
                    "const-count s_bfm_b64(count={c}, offset={o})"
                );
            }
        }

        // 3. Dynamic count + constant offset (inline 0, 16, 31, 32, 48, 63)
        for o in [0u8, 16, 31, 32, 48, 63] {
            let (omod, obuf, _) = compile_scalar_probe(&[enc_sop2(0x25, 22, 20, 128 + o)]);
            for &c in &[0u32, 1, 16, 31, 32, 48, 63, 64, 96] {
                let (got_lo, got_hi, _) = run_probe(&omod, &obuf, c, 0);
                let (exp_lo, exp_hi) = ref_bfm_b64(c, u32::from(o));
                assert_eq!(
                    (got_lo, got_hi),
                    (exp_lo, exp_hi),
                    "const-offset s_bfm_b64(count={c}, offset={o})"
                );
            }
        }

        // 4. Both constant (inline)
        for c in [0u8, 1, 31, 32, 48, 63] {
            for o in [0u8, 1, 16, 31, 32, 48, 63] {
                let (bmod, bbuf, _) =
                    compile_scalar_probe(&[enc_sop2(0x25, 22, 128 + c, 128 + o)]);
                let (got_lo, got_hi, _) = run_probe(&bmod, &bbuf, 0, 0);
                let (exp_lo, exp_hi) = ref_bfm_b64(u32::from(c), u32::from(o));
                assert_eq!(
                    (got_lo, got_hi),
                    (exp_lo, exp_hi),
                    "both-const s_bfm_b64(count={c}, offset={o})"
                );
            }
        }
    }

    #[test]
    fn s_add_i32_and_s_sub_i32_emit_exact_signed_overflow_scc() {
        // s_add_i32 s22, s20, s21; s_cselect_b32 s24, 1, 0
        let (add_mod, add_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x02, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        // Also test in-place destination aliasing (sdst == ssrc0): s_add_i32 s20, s20, s21
        let (add_alias_mod, add_alias_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x02, 20, 20, 21),
            enc_sop1(0x03, 22, 20),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        // s_sub_i32 s22, s20, s21; s_cselect_b32 s24, 1, 0
        let (sub_mod, sub_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x03, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        // In-place destination aliasing (sdst == ssrc0): s_sub_i32 s20, s20, s21
        let (sub_alias_mod, sub_alias_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x03, 20, 20, 21),
            enc_sop1(0x03, 22, 20),
            enc_sop2(0x0A, 24, 129, 128),
        ]);

        let vals = [0i32, 1, -1, 42, -42, i32::MAX, i32::MAX - 1, i32::MIN, i32::MIN + 1];
        for &a in &vals {
            for &b in &vals {
                let (exp_add, exp_add_ov) = a.overflowing_add(b);
                let (got_res, _, got_scc) = run_probe(&add_mod, &add_buf, a as u32, b as u32);
                assert_eq!(
                    (got_res, got_scc),
                    (exp_add as u32, u32::from(exp_add_ov)),
                    "s_add_i32({a}, {b})"
                );
                let (got_res_a, _, got_scc_a) =
                    run_probe(&add_alias_mod, &add_alias_buf, a as u32, b as u32);
                assert_eq!(
                    (got_res_a, got_scc_a),
                    (exp_add as u32, u32::from(exp_add_ov)),
                    "s_add_i32 aliased({a}, {b})"
                );

                let (exp_sub, exp_sub_ov) = a.overflowing_sub(b);
                let (got_sres, _, got_sscc) = run_probe(&sub_mod, &sub_buf, a as u32, b as u32);
                assert_eq!(
                    (got_sres, got_sscc),
                    (exp_sub as u32, u32::from(exp_sub_ov)),
                    "s_sub_i32({a}, {b})"
                );
                let (got_sres_a, _, got_sscc_a) =
                    run_probe(&sub_alias_mod, &sub_alias_buf, a as u32, b as u32);
                assert_eq!(
                    (got_sres_a, got_sscc_a),
                    (exp_sub as u32, u32::from(exp_sub_ov)),
                    "s_sub_i32 aliased({a}, {b})"
                );
            }
        }
    }

    #[test]
    fn s_addk_i32_emits_exact_signed_overflow_scc() {
        let imms = [0i16, 1, -1, i16::MAX, i16::MIN];
        let inputs = [
            0i32,
            1,
            -1,
            i32::MAX,
            i32::MAX - i32::from(i16::MAX),
            i32::MAX - i32::from(i16::MAX) + 1,
            i32::MIN,
            i32::MIN - i32::from(i16::MIN),
            i32::MIN - i32::from(i16::MIN) - 1,
        ];
        for &imm in &imms {
            // s_mov_b32 s22, s20; s_addk_i32 s22, imm; s_cselect_b32 s24, 1, 0
            let (module, buf, _) = compile_scalar_probe(&[
                enc_sop1(0x03, 22, 20),
                enc_sopk(0x0F, 22, imm),
                enc_sop2(0x0A, 24, 129, 128),
            ]);
            for &a in &inputs {
                let (exp_res, exp_ov) = a.overflowing_add(i32::from(imm));
                let (got_res, _, got_scc) = run_probe(&module, &buf, a as u32, 0);
                assert_eq!(
                    (got_res, got_scc),
                    (exp_res as u32, u32::from(exp_ov)),
                    "s_addk_i32({a}, {imm})"
                );
            }
        }
    }

    #[test]
    fn s_min_and_s_max_emit_exact_scc_for_signed_and_unsigned() {
        let (min_i_mod, min_i_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x06, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        let (max_i_mod, max_i_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x08, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        let (min_u_mod, min_u_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x07, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        let (max_u_mod, max_u_buf, _) = compile_scalar_probe(&[
            enc_sop2(0x09, 22, 20, 21),
            enc_sop2(0x0A, 24, 129, 128),
        ]);

        let i_vals = [i32::MIN, -100, -1, 0, 1, 100, i32::MAX];
        for &a in &i_vals {
            for &b in &i_vals {
                let (g_min, _, g_min_scc) = run_probe(&min_i_mod, &min_i_buf, a as u32, b as u32);
                assert_eq!(
                    (g_min, g_min_scc),
                    (a.min(b) as u32, u32::from(a < b)),
                    "s_min_i32({a}, {b})"
                );
                let (g_max, _, g_max_scc) = run_probe(&max_i_mod, &max_i_buf, a as u32, b as u32);
                assert_eq!(
                    (g_max, g_max_scc),
                    (a.max(b) as u32, u32::from(a > b)),
                    "s_max_i32({a}, {b})"
                );
            }
        }

        let u_vals = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX - 1, u32::MAX];
        for &a in &u_vals {
            for &b in &u_vals {
                let (g_min, _, g_min_scc) = run_probe(&min_u_mod, &min_u_buf, a, b);
                assert_eq!(
                    (g_min, g_min_scc),
                    (a.min(b), u32::from(a < b)),
                    "s_min_u32({a:#x}, {b:#x})"
                );
                let (g_max, _, g_max_scc) = run_probe(&max_u_mod, &max_u_buf, a, b);
                assert_eq!(
                    (g_max, g_max_scc),
                    (a.max(b), u32::from(a > b)),
                    "s_max_u32({a:#x}, {b:#x})"
                );
            }
        }
    }

    #[test]
    fn s_abs_i32_emits_exact_nonzero_scc_including_int_min() {
        // Dynamic path: s_abs_i32 s22, s20; s_cselect_b32 s24, 1, 0
        // Also verify in-place destination aliasing: s_abs_i32 s20, s20
        let (module, _buf, wgsl) = compile_scalar_probe(&[
            enc_sop1(0x34, 22, 20),
            enc_sop2(0x0A, 24, 129, 128),
        ]);
        assert!(wgsl.contains("abs("), "expected abs() in WGSL:\n{wgsl}");
        // Verify `wave_emul::interp` execution by replacing WGSL `abs(x)` with bit-exact
        // `bitcast<i32>(select(bitcast<u32>(x), 0u - bitcast<u32>(x), x < 0i))` in a test-only
        // WGSL copy (interp does not implement MathFunction::Abs directly).
        let (abs_start, _) = wgsl.match_indices("abs(").next().expect("abs call");
        let after_abs = &wgsl[abs_start + 4..];
        let mut depth = 1usize;
        let mut arg_end = 0usize;
        for (idx, ch) in after_abs.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        arg_end = idx;
                        break;
                    }
                }
                _ => {}
            }
        }
        let abs_arg = &after_abs[..arg_end];
        let polyfill_wgsl = format!(
            "{}bitcast<i32>(select(bitcast<u32>({abs_arg}), (0u - bitcast<u32>({abs_arg})), ({abs_arg} < 0i))){}",
            &wgsl[..abs_start],
            &after_abs[arg_end + 1..]
        );
        let poly_mod = validate_wgsl_roundtrip(&polyfill_wgsl);
        let poly_buf = poly_mod
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                (g.space
                    == naga::AddressSpace::Storage {
                        access: naga::StorageAccess::LOAD | naga::StorageAccess::STORE,
                    })
                    .then(|| g.name.clone())
                    .flatten()
            })
            .expect("read_write storage buffer");
        // Keep `module` used so we assert the original unpatched Naga module also validated.
        assert!(!module.entry_points.is_empty());

        for &a in &[0i32, 1, -1, 42, -42, i32::MAX, i32::MIN] {
            let exp_res = a.wrapping_abs() as u32;
            let exp_scc = u32::from(exp_res != 0);
            let (got_res, _, got_scc) = run_probe(&poly_mod, &poly_buf, a as u32, 0);
            assert_eq!(
                (got_res, got_scc),
                (exp_res, exp_scc),
                "dynamic s_abs_i32({a})"
            );
        }

        // Literal edge cases (0, -1, INT_MAX, INT_MIN) validate and execute directly.
        for &lit in &[0u32, 1u32, 0x8000_0000u32, 0xFFFF_FFFFu32, 0x7FFF_FFFFu32] {
            let (lmod, lbuf, _) = compile_scalar_probe(&[
                enc_sop1(0x34, 22, 0xFF),
                lit,
                enc_sop2(0x0A, 24, 129, 128),
            ]);
            let exp_res = (lit as i32).wrapping_abs() as u32;
            let exp_scc = u32::from(exp_res != 0);
            let (got_res, _, got_scc) = run_probe(&lmod, &lbuf, 0, 0);
            assert_eq!(
                (got_res, got_scc),
                (exp_res, exp_scc),
                "literal s_abs_i32({lit:#010x})"
            );
        }
    }

    #[test]
    fn s_lshl1_to_4_add_u32_updates_scc_for_shift_and_add_overflow() {
        for (op, k) in [(0x2Eu8, 1u32), (0x2Fu8, 2), (0x30u8, 3), (0x31u8, 4)] {
            // Test aliased sdst == ssrc0 (s20) and capture SCC via s_cselect_b32 s24, 1, 0.
            let (module, buf, _wgsl) = compile_scalar_probe(&[
                enc_sop2(op, 20, 20, 21),     // s20 = (s20 << k) + s21; scc = 64-bit overflow
                enc_sop2(0x0A, 24, 129, 128), // s24 = scc ? 1 : 0
                enc_sop1(0x03, 22, 20),       // s22 = s20
            ]);
            let top_bit = 1u32 << (32 - k);
            let cases: &[(u32, u32)] = &[
                (0, 0),
                (1, 2),
                // Shift overflows while low-32 add does not wrap: SCC must still be 1.
                (top_bit, 0),
                (top_bit, 7),
                // Shift does not overflow while add wraps: SCC must be 1.
                (top_bit - 1, 0xFFFF_FFFF),
                (1, 0xFFFF_FFFF),
                // Exact boundary without overflow vs +1 overflow.
                (top_bit - 1, (1u32 << k) - 1),
                (top_bit - 1, 1u32 << k),
                (0xFFFF_FFFF, 0xFFFF_FFFF),
            ];
            for &(a, b) in cases {
                let (got_res, _, got_scc) = run_probe(&module, &buf, a, b);
                let wide = (u64::from(a) << k) + u64::from(b);
                let exp_res = wide as u32;
                let exp_scc = u32::from(wide >= 0x1_0000_0000);
                assert_eq!(
                    (got_res, got_scc),
                    (exp_res, exp_scc),
                    "SOP2 0x{op:02X} (k={k}) a=0x{a:08X} b=0x{b:08X}"
                );
            }
        }
    }

    #[test]
    fn s_wqm_b64_updates_scc_nonzero() {
        let (module, buf, _wgsl) = compile_scalar_probe(&[
            enc_sop1(0x0A, 22, 20),       // s_wqm_b64 s[22:23], s[20:21]
            enc_sop2(0x0A, 24, 129, 128), // s24 = scc ? 1 : 0
        ]);
        for &(lo, hi, exp_scc) in &[
            (0u32, 0u32, 0u32),
            (1, 0, 1),
            (0, 1, 1), // only high dword non-zero -> SCC must be 1
            (0x8000_0000, 0, 1),
            (0, 0x8000_0000, 1),
            (0xDEAD_BEEF, 0xCAFE_BABE, 1),
        ] {
            let (got_lo, got_hi, got_scc) = run_probe(&module, &buf, lo, hi);
            assert_eq!((got_lo, got_hi, got_scc), (lo, hi, exp_scc));
        }
    }
}
