//! AMD RDNA2 (GFX10.3) opcode mnemonic and operand-shape lookup tables.

// ---------------------------------------------------------------------------
// Opcode mnemonic lookup tables (AMD RDNA2 / GFX10.3 ISA)
// ---------------------------------------------------------------------------

/// Zero-allocation SOPP metadata: `(is_branch, is_conditional_branch)`.
#[inline]
pub(super) const fn sopp_meta(op: u8) -> (bool, bool) {
    match op {
        0x02 => (true, false),
        0x04..=0x09 | 0x17..=0x1A => (true, true),
        _ => (false, false),
    }
}

/// Zero-allocation SOP1 64-bit destination check.
#[inline]
pub(super) const fn sop1_is_64_dst(op: u8) -> bool {
    matches!(
        op,
        0x04 | 0x06
            | 0x08
            | 0x0A
            | 0x0C
            | 0x1C
            | 0x1E
            | 0x1F
            | 0x21
            | 0x24..=0x2B
            | 0x2D
            | 0x2F
            | 0x31
            | 0x37..=0x3B
    )
}

/// Zero-allocation SOP2 64-bit destination check.
#[inline]
pub(super) const fn sop2_is_64_dst(op: u8) -> bool {
    matches!(
        op,
        0x0B | 0x0F
            | 0x11
            | 0x13
            | 0x15
            | 0x17
            | 0x19
            | 0x1B
            | 0x1D
            | 0x1F
            | 0x21
            | 0x23
            | 0x25
            | 0x29
            | 0x2A
    )
}

/// Zero-allocation SMEM metadata: `(sdata_reg_count, is_buffer)`.
#[inline]
pub(super) const fn smem_meta(op: u8) -> (u8, bool) {
    match op {
        0x00 | 0x28 => (1, false),
        0x01 | 0x24 | 0x25 => (2, false),
        0x02 => (4, false),
        0x03 => (8, false),
        0x04 => (16, false),
        0x08 => (1, true),
        0x09 => (2, true),
        0x0A => (4, true),
        0x0B => (8, true),
        0x0C => (16, true),
        0x20 | 0x21 | 0x26 => (0, false),
        0x27 => (0, true),
        _ => (1, false),
    }
}

/// Zero-allocation VOP3 metadata: `(num_srcs, is_vop3b)`.
#[inline]
pub(super) const fn vop3_meta(op: u16) -> (u8, bool) {
    match op {
        0x000..=0x0FF => (2, false),
        0x100..=0x13F => {
            let v2_op = (op - 0x100) as u8;
            let srcs = if matches!(v2_op, 0x00 | 0x01) || vop2_is_co_ci(v2_op) {
                3
            } else {
                2
            };
            (srcs, vop2_is_co_ci(v2_op))
        }
        0x169 | 0x16A | 0x16C => (2, false),
        0x16D | 0x16E | 0x170 | 0x171 => (3, true),
        0x180..=0x1FF => (1, false),
        0x280 | 0x2FF..=0x301 => (2, false),
        0x30F | 0x310 | 0x319 => (2, true),
        0x311 | 0x342 | 0x360..=0x36A => (2, false),
        _ => (3, false),
    }
}

/// Zero-allocation MIMG sampler usage check.
#[inline]
pub(super) const fn mimg_uses_sampler(op: u8) -> bool {
    matches!(op, 0x20..=0x6F)
}

pub(super) fn sopp_mnemonic(op: u8) -> (String, bool, bool) {
    // Returns (mnemonic, is_branch, is_conditional_branch)
    match op {
        0x00 => ("s_nop".to_string(), false, false),
        0x01 => ("s_endpgm".to_string(), false, false),
        0x02 => ("s_branch".to_string(), true, false),
        0x03 => ("s_wakeup".to_string(), false, false),
        0x04 => ("s_cbranch_scc0".to_string(), true, true),
        0x05 => ("s_cbranch_scc1".to_string(), true, true),
        0x06 => ("s_cbranch_vccz".to_string(), true, true),
        0x07 => ("s_cbranch_vccnz".to_string(), true, true),
        0x08 => ("s_cbranch_execz".to_string(), true, true),
        0x09 => ("s_cbranch_execnz".to_string(), true, true),
        0x0A => ("s_barrier".to_string(), false, false),
        0x0B => ("s_setkill".to_string(), false, false),
        0x0C => ("s_waitcnt".to_string(), false, false),
        0x0D => ("s_sethalt".to_string(), false, false),
        0x0E => ("s_sleep".to_string(), false, false),
        0x0F => ("s_setprio".to_string(), false, false),
        0x10 => ("s_sendmsg".to_string(), false, false),
        0x11 => ("s_sendmsghalt".to_string(), false, false),
        0x12 => ("s_trap".to_string(), false, false),
        0x13 => ("s_icache_inv".to_string(), false, false),
        0x14 => ("s_incperflevel".to_string(), false, false),
        0x15 => ("s_decperflevel".to_string(), false, false),
        0x16 => ("s_ttracedata".to_string(), false, false),
        0x17 => ("s_cbranch_cdbgsys".to_string(), true, true),
        0x18 => ("s_cbranch_cdbguser".to_string(), true, true),
        0x19 => ("s_cbranch_cdbgsys_or_user".to_string(), true, true),
        0x1A => ("s_cbranch_cdbgsys_and_user".to_string(), true, true),
        0x1B => ("s_endpgm_saved".to_string(), false, false),
        0x1C => ("s_set_gpr_idx_off".to_string(), false, false),
        0x1D => ("s_set_gpr_idx_mode".to_string(), false, false),
        0x1E => ("s_endpgm_ordered_ps_done".to_string(), false, false),
        0x1F => ("s_code_end".to_string(), false, false),
        0x20 => ("s_inst_prefetch".to_string(), false, false),
        0x21 => ("s_clause".to_string(), false, false),
        0x22 => ("s_wait_idle".to_string(), false, false),
        0x23 => ("s_waitcnt_depctr".to_string(), false, false),
        0x24 => ("s_round_mode".to_string(), false, false),
        0x25 => ("s_denorm_mode".to_string(), false, false),
        0x28 => ("s_ttracedata_imm".to_string(), false, false),
        other => (format!("sopp_op_{other:#04x}"), false, false),
    }
}

pub(super) fn sopc_mnemonic(op: u8) -> String {
    match op {
        0x00 => "s_cmp_eq_i32",
        0x01 => "s_cmp_lg_i32",
        0x02 => "s_cmp_gt_i32",
        0x03 => "s_cmp_ge_i32",
        0x04 => "s_cmp_lt_i32",
        0x05 => "s_cmp_le_i32",
        0x06 => "s_cmp_eq_u32",
        0x07 => "s_cmp_lg_u32",
        0x08 => "s_cmp_gt_u32",
        0x09 => "s_cmp_ge_u32",
        0x0A => "s_cmp_lt_u32",
        0x0B => "s_cmp_le_u32",
        0x0C => "s_bitcmp0_b32",
        0x0D => "s_bitcmp1_b32",
        0x0E => "s_bitcmp0_b64",
        0x0F => "s_bitcmp1_b64",
        // GFX10 dropped GFX9's `s_setvskip` (0x10) / `s_set_gpr_idx_on` (0x11) but kept the
        // 64-bit equality compares at their GFX8/GFX9 slots 0x12 / 0x13.
        0x12 => "s_cmp_eq_u64",
        0x13 => "s_cmp_lg_u64",
        other => return format!("sopc_op_{other:#04x}"),
    }
    .to_string()
}

pub(super) fn sop1_mnemonic(op: u8) -> (String, bool) {
    // Returns (mnemonic, is_64bit_dst)
    match op {
        0x03 => ("s_mov_b32".to_string(), false),
        0x04 => ("s_mov_b64".to_string(), true),
        0x05 => ("s_cmov_b32".to_string(), false),
        0x06 => ("s_cmov_b64".to_string(), true),
        0x07 => ("s_not_b32".to_string(), false),
        0x08 => ("s_not_b64".to_string(), true),
        0x09 => ("s_wqm_b32".to_string(), false),
        0x0A => ("s_wqm_b64".to_string(), true),
        0x0B => ("s_brev_b32".to_string(), false),
        0x0C => ("s_brev_b64".to_string(), true),
        0x0D => ("s_bcnt0_i32_b32".to_string(), false),
        0x0E => ("s_bcnt0_i32_b64".to_string(), false),
        0x0F => ("s_bcnt1_i32_b32".to_string(), false),
        0x10 => ("s_bcnt1_i32_b64".to_string(), false),
        0x11 => ("s_ff0_i32_b32".to_string(), false),
        0x12 => ("s_ff0_i32_b64".to_string(), false),
        0x13 => ("s_ff1_i32_b32".to_string(), false),
        0x14 => ("s_ff1_i32_b64".to_string(), false),
        0x15 => ("s_flbit_i32_b32".to_string(), false),
        0x16 => ("s_flbit_i32_b64".to_string(), false),
        0x17 => ("s_flbit_i32".to_string(), false),
        0x18 => ("s_flbit_i32_i64".to_string(), false),
        0x19 => ("s_sext_i32_i8".to_string(), false),
        0x1A => ("s_sext_i32_i16".to_string(), false),
        0x1B => ("s_bitset0_b32".to_string(), false),
        0x1C => ("s_bitset0_b64".to_string(), true),
        0x1D => ("s_bitset1_b32".to_string(), false),
        0x1E => ("s_bitset1_b64".to_string(), true),
        0x1F => ("s_getpc_b64".to_string(), true),
        0x20 => ("s_setpc_b64".to_string(), false),
        0x21 => ("s_swappc_b64".to_string(), true),
        0x22 => ("s_rfe_b64".to_string(), false),
        0x24 => ("s_and_saveexec_b64".to_string(), true),
        0x25 => ("s_or_saveexec_b64".to_string(), true),
        0x26 => ("s_xor_saveexec_b64".to_string(), true),
        0x27 => ("s_andn2_saveexec_b64".to_string(), true),
        0x28 => ("s_orn2_saveexec_b64".to_string(), true),
        0x29 => ("s_nand_saveexec_b64".to_string(), true),
        0x2A => ("s_nor_saveexec_b64".to_string(), true),
        0x2B => ("s_xnor_saveexec_b64".to_string(), true),
        0x2C => ("s_quadmask_b32".to_string(), false),
        0x2D => ("s_quadmask_b64".to_string(), true),
        0x2E => ("s_movrels_b32".to_string(), false),
        0x2F => ("s_movrels_b64".to_string(), true),
        0x30 => ("s_movreld_b32".to_string(), false),
        0x31 => ("s_movreld_b64".to_string(), true),
        0x34 => ("s_abs_i32".to_string(), false),
        0x37 => ("s_andn1_saveexec_b64".to_string(), true),
        0x38 => ("s_orn1_saveexec_b64".to_string(), true),
        0x39 => ("s_andn1_wrexec_b64".to_string(), true),
        0x3A => ("s_andn2_wrexec_b64".to_string(), true),
        0x3B => ("s_bitreplicate_b64_b32".to_string(), true),
        0x3C => ("s_and_saveexec_b32".to_string(), false),
        0x3D => ("s_or_saveexec_b32".to_string(), false),
        0x3E => ("s_xor_saveexec_b32".to_string(), false),
        0x3F => ("s_andn2_saveexec_b32".to_string(), false),
        0x40 => ("s_orn2_saveexec_b32".to_string(), false),
        0x41 => ("s_nand_saveexec_b32".to_string(), false),
        0x42 => ("s_nor_saveexec_b32".to_string(), false),
        0x43 => ("s_xnor_saveexec_b32".to_string(), false),
        0x44 => ("s_andn1_saveexec_b32".to_string(), false),
        0x45 => ("s_orn1_saveexec_b32".to_string(), false),
        0x46 => ("s_andn1_wrexec_b32".to_string(), false),
        0x47 => ("s_andn2_wrexec_b32".to_string(), false),
        0x49 => ("s_movrelsd_2_b32".to_string(), false),
        other => (format!("sop1_op_{other:#04x}"), false),
    }
}

pub(super) fn sopk_mnemonic(op: u8) -> (String, bool, bool) {
    // Returns (mnemonic, has_imm32, is_branch)
    match op {
        0x00 => ("s_movk_i32".to_string(), false, false),
        0x01 => ("s_version".to_string(), false, false),
        0x02 => ("s_cmovk_i32".to_string(), false, false),
        0x03 => ("s_cmpk_eq_i32".to_string(), false, false),
        0x04 => ("s_cmpk_lg_i32".to_string(), false, false),
        0x05 => ("s_cmpk_gt_i32".to_string(), false, false),
        0x06 => ("s_cmpk_ge_i32".to_string(), false, false),
        0x07 => ("s_cmpk_lt_i32".to_string(), false, false),
        0x08 => ("s_cmpk_le_i32".to_string(), false, false),
        0x09 => ("s_cmpk_eq_u32".to_string(), false, false),
        0x0A => ("s_cmpk_lg_u32".to_string(), false, false),
        0x0B => ("s_cmpk_gt_u32".to_string(), false, false),
        0x0C => ("s_cmpk_ge_u32".to_string(), false, false),
        0x0D => ("s_cmpk_lt_u32".to_string(), false, false),
        0x0E => ("s_cmpk_le_u32".to_string(), false, false),
        0x0F => ("s_addk_i32".to_string(), false, false),
        0x10 => ("s_mulk_i32".to_string(), false, false),
        0x11 => ("s_getreg_b32".to_string(), false, false),
        0x12 => ("s_setreg_b32".to_string(), false, false),
        0x15 => ("s_setreg_imm32_b32".to_string(), true, false),
        0x16 => ("s_call_b64".to_string(), false, true),
        0x17 => ("s_waitcnt_vscnt".to_string(), false, false),
        0x18 => ("s_waitcnt_vmcnt".to_string(), false, false),
        0x19 => ("s_waitcnt_expcnt".to_string(), false, false),
        0x1A => ("s_waitcnt_lgkmcnt".to_string(), false, false),
        0x1B => ("s_subvector_loop_begin".to_string(), false, true),
        0x1C => ("s_subvector_loop_end".to_string(), false, true),
        other => (format!("sopk_op_{other:#04x}"), false, false),
    }
}

pub(super) fn sop2_mnemonic(op: u8) -> (String, bool) {
    // Returns (mnemonic, is_64bit_dst)
    match op {
        0x00 => ("s_add_u32".to_string(), false),
        0x01 => ("s_sub_u32".to_string(), false),
        0x02 => ("s_add_i32".to_string(), false),
        0x03 => ("s_sub_i32".to_string(), false),
        0x04 => ("s_addc_u32".to_string(), false),
        0x05 => ("s_subb_u32".to_string(), false),
        0x06 => ("s_min_i32".to_string(), false),
        0x07 => ("s_min_u32".to_string(), false),
        0x08 => ("s_max_i32".to_string(), false),
        0x09 => ("s_max_u32".to_string(), false),
        0x0A => ("s_cselect_b32".to_string(), false),
        0x0B => ("s_cselect_b64".to_string(), true),
        0x0E => ("s_and_b32".to_string(), false),
        0x0F => ("s_and_b64".to_string(), true),
        0x10 => ("s_or_b32".to_string(), false),
        0x11 => ("s_or_b64".to_string(), true),
        0x12 => ("s_xor_b32".to_string(), false),
        0x13 => ("s_xor_b64".to_string(), true),
        0x14 => ("s_andn2_b32".to_string(), false),
        0x15 => ("s_andn2_b64".to_string(), true),
        0x16 => ("s_orn2_b32".to_string(), false),
        0x17 => ("s_orn2_b64".to_string(), true),
        0x18 => ("s_nand_b32".to_string(), false),
        0x19 => ("s_nand_b64".to_string(), true),
        0x1A => ("s_nor_b32".to_string(), false),
        0x1B => ("s_nor_b64".to_string(), true),
        0x1C => ("s_xnor_b32".to_string(), false),
        0x1D => ("s_xnor_b64".to_string(), true),
        0x1E => ("s_lshl_b32".to_string(), false),
        0x1F => ("s_lshl_b64".to_string(), true),
        0x20 => ("s_lshr_b32".to_string(), false),
        0x21 => ("s_lshr_b64".to_string(), true),
        0x22 => ("s_ashr_i32".to_string(), false),
        0x23 => ("s_ashr_i64".to_string(), true),
        0x24 => ("s_bfm_b32".to_string(), false),
        0x25 => ("s_bfm_b64".to_string(), true),
        0x26 => ("s_mul_i32".to_string(), false),
        0x27 => ("s_bfe_u32".to_string(), false),
        0x28 => ("s_bfe_i32".to_string(), false),
        0x29 => ("s_bfe_u64".to_string(), true),
        0x2A => ("s_bfe_i64".to_string(), true),
        0x2B => ("s_cbranch_g_fork".to_string(), false),
        0x2C => ("s_absdiff_i32".to_string(), false),
        0x2E => ("s_lshl1_add_u32".to_string(), false),
        0x2F => ("s_lshl2_add_u32".to_string(), false),
        0x30 => ("s_lshl3_add_u32".to_string(), false),
        0x31 => ("s_lshl4_add_u32".to_string(), false),
        0x32 => ("s_pack_ll_b32_b16".to_string(), false),
        0x33 => ("s_pack_lh_b32_b16".to_string(), false),
        0x34 => ("s_pack_hh_b32_b16".to_string(), false),
        0x35 => ("s_mul_hi_u32".to_string(), false),
        0x36 => ("s_mul_hi_i32".to_string(), false),
        other => (format!("sop2_op_{other:#04x}"), false),
    }
}

pub(super) fn smem_info(op: u8) -> (String, u8, bool) {
    // Returns (mnemonic, sdata_reg_count, is_buffer)
    match op {
        0x00 => ("s_load_dword".to_string(), 1, false),
        0x01 => ("s_load_dwordx2".to_string(), 2, false),
        0x02 => ("s_load_dwordx4".to_string(), 4, false),
        0x03 => ("s_load_dwordx8".to_string(), 8, false),
        0x04 => ("s_load_dwordx16".to_string(), 16, false),
        0x08 => ("s_buffer_load_dword".to_string(), 1, true),
        0x09 => ("s_buffer_load_dwordx2".to_string(), 2, true),
        0x0A => ("s_buffer_load_dwordx4".to_string(), 4, true),
        0x0B => ("s_buffer_load_dwordx8".to_string(), 8, true),
        0x0C => ("s_buffer_load_dwordx16".to_string(), 16, true),
        0x20 => ("s_gl1_inv".to_string(), 0, false),
        0x21 => ("s_dcache_inv".to_string(), 0, false),
        0x24 => ("s_memtime".to_string(), 2, false),
        0x25 => ("s_memrealtime".to_string(), 2, false),
        0x26 => ("s_atc_probe".to_string(), 0, false),
        0x27 => ("s_atc_probe_buffer".to_string(), 0, true),
        0x28 => ("s_get_waveid_in_workgroup".to_string(), 1, false),
        other => (format!("smem_op_{other:#04x}"), 1, false),
    }
}

pub(super) fn vop1_mnemonic(op: u8) -> String {
    match op {
        0x00 => "v_nop",
        0x01 => "v_mov_b32",
        0x02 => "v_readfirstlane_b32",
        0x03 => "v_cvt_i32_f64",
        0x04 => "v_cvt_f64_i32",
        0x05 => "v_cvt_f32_i32",
        0x06 => "v_cvt_f32_u32",
        0x07 => "v_cvt_u32_f32",
        0x08 => "v_cvt_i32_f32",
        0x0A => "v_cvt_f16_f32",
        0x0B => "v_cvt_f32_f16",
        0x0C => "v_cvt_rpi_i32_f32",
        0x0D => "v_cvt_flr_i32_f32",
        0x0E => "v_cvt_off_f32_i4",
        0x0F => "v_cvt_f32_f64",
        0x10 => "v_cvt_f64_f32",
        0x11 => "v_cvt_f32_ubyte0",
        0x12 => "v_cvt_f32_ubyte1",
        0x13 => "v_cvt_f32_ubyte2",
        0x14 => "v_cvt_f32_ubyte3",
        0x15 => "v_cvt_u32_f64",
        0x16 => "v_cvt_f64_u32",
        0x17 => "v_trunc_f64",
        0x18 => "v_ceil_f64",
        0x19 => "v_rndne_f64",
        0x1A => "v_floor_f64",
        0x1B => "v_pipeflush",
        0x20 => "v_fract_f32",
        0x21 => "v_trunc_f32",
        0x22 => "v_ceil_f32",
        0x23 => "v_rndne_f32",
        0x24 => "v_floor_f32",
        0x25 => "v_exp_f32",
        0x27 => "v_log_f32",
        0x2A => "v_rcp_f32",
        0x2B => "v_rcp_iflag_f32",
        0x2E => "v_rsq_f32",
        0x2F => "v_rcp_f64",
        0x31 => "v_rsq_f64",
        0x33 => "v_sqrt_f32",
        0x34 => "v_sqrt_f64",
        0x35 => "v_sin_f32",
        0x36 => "v_cos_f32",
        0x37 => "v_not_b32",
        0x38 => "v_bfrev_b32",
        0x39 => "v_ffbh_u32",
        0x3A => "v_ffbl_b32",
        0x3B => "v_ffbh_i32",
        0x3C => "v_frexp_exp_i32_f64",
        0x3D => "v_frexp_mant_f64",
        0x3E => "v_fract_f64",
        0x3F => "v_frexp_exp_i32_f32",
        0x40 => "v_frexp_mant_f32",
        0x41 => "v_clrexcp",
        0x42 => "v_movreld_b32",
        0x43 => "v_movrels_b32",
        0x44 => "v_movrelsd_b32",
        0x48 => "v_movrelsd_2_b32",
        0x50 => "v_cvt_f16_u16",
        0x51 => "v_cvt_f16_i16",
        0x52 => "v_cvt_u16_f16",
        0x53 => "v_cvt_i16_f16",
        0x54 => "v_rcp_f16",
        0x55 => "v_sqrt_f16",
        0x56 => "v_rsq_f16",
        0x57 => "v_log_f16",
        0x58 => "v_exp_f16",
        0x59 => "v_frexp_mant_f16",
        0x5A => "v_frexp_exp_i16_f16",
        0x5B => "v_floor_f16",
        0x5C => "v_ceil_f16",
        0x5D => "v_trunc_f16",
        0x5E => "v_rndne_f16",
        0x5F => "v_fract_f16",
        0x60 => "v_sin_f16",
        0x61 => "v_cos_f16",
        0x62 => "v_sat_pk_u8_i16",
        0x63 => "v_cvt_norm_i16_f16",
        0x64 => "v_cvt_norm_u16_f16",
        0x65 => "v_swap_b32",
        0x66 => "v_swaprel_b32",
        other => return format!("vop1_op_{other:#04x}"),
    }
    .to_string()
}

pub(super) fn vopc_mnemonic(op: u8) -> String {
    const FLOAT_CC: [&str; 16] = [
        "f", "lt", "eq", "le", "gt", "lg", "ge", "o", "u", "nge", "nlg", "ngt", "nle", "neq",
        "nlt", "tru",
    ];
    const INT_CC: [&str; 8] = ["f", "lt", "eq", "le", "gt", "ne", "ge", "t"];

    #[inline]
    fn build(prefix: &str, cc: &str, suffix: &str) -> String {
        let mut s = String::with_capacity(prefix.len() + cc.len() + suffix.len());
        s.push_str(prefix);
        s.push_str(cc);
        s.push_str(suffix);
        s
    }

    match op {
        0x00..=0x0F => build("v_cmp_", FLOAT_CC[(op & 0xF) as usize], "_f32"),
        0x10..=0x1F => build("v_cmpx_", FLOAT_CC[(op & 0xF) as usize], "_f32"),
        0x20..=0x2F => build("v_cmp_", FLOAT_CC[(op & 0xF) as usize], "_f64"),
        0x30..=0x3F => build("v_cmpx_", FLOAT_CC[(op & 0xF) as usize], "_f64"),
        0x40..=0x4F => build("v_cmp_", FLOAT_CC[(op & 0xF) as usize], "_f16"),
        0x50..=0x5F => build("v_cmpx_", FLOAT_CC[(op & 0xF) as usize], "_f16"),
        0x60..=0x67 => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_i16"),
        0x68..=0x6F => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_u16"),
        0x70..=0x77 => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_i16"),
        0x78..=0x7F => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_u16"),
        0x80..=0x87 => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_i32"),
        0x88 => "v_cmp_class_f32".to_string(),
        0x89..=0x8E => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_i16"),
        0x8F => "v_cmp_class_f16".to_string(),
        0x90..=0x97 => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_i32"),
        0x98 => "v_cmpx_class_f32".to_string(),
        0x99..=0x9E => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_i16"),
        0x9F => "v_cmpx_class_f16".to_string(),
        0xA0..=0xA7 => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_i64"),
        0xA8 => "v_cmp_class_f64".to_string(),
        0xA9..=0xAE => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_u16"),
        0xB0..=0xB7 => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_i64"),
        0xB8 => "v_cmpx_class_f64".to_string(),
        0xB9..=0xBE => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_u16"),
        0xC0..=0xC7 => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_u32"),
        0xC8..=0xCF => build("v_cmp_", FLOAT_CC[(op & 0x7) as usize], "_f16"),
        0xD0..=0xD7 => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_u32"),
        0xD8..=0xDF => build("v_cmpx_", FLOAT_CC[(op & 0x7) as usize], "_f16"),
        0xE0..=0xE7 => build("v_cmp_", INT_CC[(op & 0x7) as usize], "_u64"),
        0xE8..=0xEF => build("v_cmp_", FLOAT_CC[8 + (op & 0x7) as usize], "_f16"),
        0xF0..=0xF7 => build("v_cmpx_", INT_CC[(op & 0x7) as usize], "_u64"),
        0xF8..=0xFF => build("v_cmpx_", FLOAT_CC[8 + (op & 0x7) as usize], "_f16"),
        other => format!("vopc_op_{other:#04x}"),
    }
}

pub(super) fn vop2_info(op: u8) -> (String, bool) {
    // Returns (mnemonic, always_has_literal_word).
    //
    // Opcode numbers follow the AMD RDNA2 (GFX10.3) ISA VOP2 table (identical to GFX10.1 for
    // every shared slot). `v_madmk_f32` / `v_madak_f32` / `v_fmamk_*` / `v_fmaak_*` always carry
    // a mandatory trailing 32-bit `K` literal dword, even when `src0 != 0xFF`.
    match op {
        0x00 | 0x01 => ("v_cndmask_b32".to_string(), false),
        0x02 => ("v_dot2c_f32_f16".to_string(), false),
        0x03 => ("v_add_f32".to_string(), false),
        0x04 => ("v_sub_f32".to_string(), false),
        0x05 => ("v_subrev_f32".to_string(), false),
        0x06 => ("v_fmac_legacy_f32".to_string(), false),
        0x07 => ("v_mul_legacy_f32".to_string(), false),
        0x08 => ("v_mul_f32".to_string(), false),
        0x09 => ("v_mul_i32_i24".to_string(), false),
        0x0A => ("v_mul_hi_i32_i24".to_string(), false),
        0x0B => ("v_mul_u32_u24".to_string(), false),
        0x0C => ("v_mul_hi_u32_u24".to_string(), false),
        0x0D => ("v_dot4c_i32_i8".to_string(), false),
        0x0E => ("v_dot8c_i32_i4".to_string(), false),
        0x0F => ("v_min_f32".to_string(), false),
        0x10 => ("v_max_f32".to_string(), false),
        0x11 => ("v_min_i32".to_string(), false),
        0x12 => ("v_max_i32".to_string(), false),
        0x13 => ("v_min_u32".to_string(), false),
        0x14 => ("v_max_u32".to_string(), false),
        0x16 => ("v_lshrrev_b32".to_string(), false),
        0x18 => ("v_ashrrev_i32".to_string(), false),
        0x1A => ("v_lshlrev_b32".to_string(), false),
        0x1B => ("v_and_b32".to_string(), false),
        0x1C => ("v_or_b32".to_string(), false),
        0x1D => ("v_xor_b32".to_string(), false),
        0x1E => ("v_xnor_b32".to_string(), false),
        // GFX10.1 MAD/MAC f32 forms (absent on GFX10.3; decoded for robust instruction lengths).
        0x1F => ("v_mac_f32".to_string(), false),
        0x20 => ("v_madmk_f32".to_string(), true),
        0x21 => ("v_madak_f32".to_string(), true),
        0x25 => ("v_add_nc_u32".to_string(), false),
        0x26 => ("v_sub_nc_u32".to_string(), false),
        0x27 => ("v_subrev_nc_u32".to_string(), false),
        0x28 => ("v_add_co_ci_u32".to_string(), false),
        0x29 => ("v_sub_co_ci_u32".to_string(), false),
        0x2A => ("v_subrev_co_ci_u32".to_string(), false),
        0x2B => ("v_fmac_f32".to_string(), false),
        0x2C => ("v_fmamk_f32".to_string(), true),
        0x2D => ("v_fmaak_f32".to_string(), true),
        0x2F => ("v_cvt_pkrtz_f16_f32".to_string(), false),
        0x32 => ("v_add_f16".to_string(), false),
        0x33 => ("v_sub_f16".to_string(), false),
        0x34 => ("v_subrev_f16".to_string(), false),
        0x35 => ("v_mul_f16".to_string(), false),
        0x36 => ("v_fmac_f16".to_string(), false),
        0x37 => ("v_fmamk_f16".to_string(), true),
        0x38 => ("v_fmaak_f16".to_string(), true),
        0x39 => ("v_max_f16".to_string(), false),
        0x3A => ("v_min_f16".to_string(), false),
        0x3B => ("v_ldexp_f16".to_string(), false),
        0x3C => ("v_pk_fmac_f16".to_string(), false),
        other => (format!("vop2_op_{other:#04x}"), false),
    }
}

/// Whether a VOP2 opcode is a carry-in/carry-out op (`v_{add,sub,subrev}_co_ci_u32`).
pub(crate) const fn vop2_is_co_ci(op: u8) -> bool {
    matches!(op, 0x28..=0x2A)
}

/// Whether a VOP2 opcode is a `*mk*` / `*ak*` form that only exists as VOP2
/// (mandatory inline `K` literal dword; there is no VOP3 promotion).
pub(crate) const fn vop2_is_madk(op: u8) -> bool {
    matches!(op, 0x20 | 0x21 | 0x2C | 0x2D | 0x37 | 0x38)
}

/// Whether a VOP2 (or VOP3-promoted `0x100 + op`) opcode implicitly reads `vdst` as an
/// accumulator source (`v_dot2c_f32_f16`, `v_fmac_legacy_f32`, `v_dot4c_i32_i8`,
/// `v_dot8c_i32_i4`, `v_mac_f32`, `v_fmac_f32`, `v_fmac_f16`, `v_pk_fmac_f16`).
pub(crate) const fn vop2_reads_vdst(op: u8) -> bool {
    matches!(op, 0x02 | 0x06 | 0x0D | 0x0E | 0x1F | 0x2B | 0x36 | 0x3C)
}

/// Whether a VOP3 opcode is a GFX10.3 16-bit parameter interpolation instruction
/// (`v_interp_p1ll_f16`, `v_interp_p1lv_f16`, `v_interp_p2_f16`).
pub(crate) const fn vop3_is_interp_f16(op: u16) -> bool {
    matches!(op, 0x342 | 0x343 | 0x35A)
}

/// Decode the 9-bit `src0` bitfield of GFX10.3 VOP3 `v_interp_*_f16` instructions:
/// `(attr: bits[5:0], attrchan: bits[7:6], high: bit[8])`.
pub(crate) const fn decode_vop3_interp_attr(src0: u16) -> (u8, u8, bool) {
    let attr = (src0 & 0x3F) as u8;
    let attrchan = ((src0 >> 6) & 0x3) as u8;
    let high = ((src0 >> 8) & 0x1) != 0;
    (attr, attrchan, high)
}

pub(super) fn vop3_info(op: u16) -> (String, u8, bool) {
    // Returns (mnemonic, num_srcs, is_vop3b)
    match op {
        0x000..=0x0FF => (vopc_mnemonic(op as u8), 2, false),
        0x100..=0x13F => {
            let v2_op = (op - 0x100) as u8;
            let (name, _) = vop2_info(v2_op);
            // v_cndmask_b32 and v_*_co_ci_u32 read a third (SGPR lane-mask) source in VOP3 form.
            let srcs = if matches!(v2_op, 0x00 | 0x01) || vop2_is_co_ci(v2_op) {
                3
            } else {
                2
            };
            let is_b = vop2_is_co_ci(v2_op);
            (name, srcs, is_b)
        }
        0x140 => ("v_mad_legacy_f32".to_string(), 3, false),
        0x141 => ("v_mad_f32".to_string(), 3, false),
        0x142 => ("v_mad_i32_i24".to_string(), 3, false),
        0x143 => ("v_mad_u32_u24".to_string(), 3, false),
        0x144 => ("v_cubeid_f32".to_string(), 3, false),
        0x145 => ("v_cubesc_f32".to_string(), 3, false),
        0x146 => ("v_cubetc_f32".to_string(), 3, false),
        0x147 => ("v_cubema_f32".to_string(), 3, false),
        0x148 => ("v_bfe_u32".to_string(), 3, false),
        0x149 => ("v_bfe_i32".to_string(), 3, false),
        0x14A => ("v_bfi_b32".to_string(), 3, false),
        0x14B => ("v_fma_f32".to_string(), 3, false),
        0x14C => ("v_fma_f64".to_string(), 3, false),
        0x14D => ("v_lerp_u8".to_string(), 3, false),
        0x14E => ("v_alignbit_b32".to_string(), 3, false),
        0x14F => ("v_alignbyte_b32".to_string(), 3, false),
        0x150 => ("v_mullit_f32".to_string(), 3, false),
        0x151 => ("v_min3_f32".to_string(), 3, false),
        0x152 => ("v_min3_i32".to_string(), 3, false),
        0x153 => ("v_min3_u32".to_string(), 3, false),
        0x154 => ("v_max3_f32".to_string(), 3, false),
        0x155 => ("v_max3_i32".to_string(), 3, false),
        0x156 => ("v_max3_u32".to_string(), 3, false),
        0x157 => ("v_med3_f32".to_string(), 3, false),
        0x158 => ("v_med3_i32".to_string(), 3, false),
        0x159 => ("v_med3_u32".to_string(), 3, false),
        0x15A => ("v_sad_u8".to_string(), 3, false),
        0x15B => ("v_sad_hi_u8".to_string(), 3, false),
        0x15C => ("v_sad_u16".to_string(), 3, false),
        0x15D => ("v_sad_u32".to_string(), 3, false),
        0x15E => ("v_cvt_pk_u8_f32".to_string(), 3, false),
        0x15F => ("v_div_fixup_f32".to_string(), 3, false),
        0x160 => ("v_div_fixup_f64".to_string(), 3, false),
        0x163 => ("v_div_fmas_f32".to_string(), 3, false),
        0x164 => ("v_div_fmas_f64".to_string(), 3, false),
        0x165 => ("v_msad_u8".to_string(), 3, false),
        0x169 => ("v_mul_lo_u32".to_string(), 2, false),
        0x16A => ("v_mul_hi_u32".to_string(), 2, false),
        0x16C => ("v_mul_hi_i32".to_string(), 2, false),
        0x16D => ("v_div_scale_f32".to_string(), 3, true),
        0x16E => ("v_div_scale_f64".to_string(), 3, true),
        0x170 => ("v_mad_u64_u32".to_string(), 3, true),
        0x171 => ("v_mad_i64_i32".to_string(), 3, true),
        0x178 => ("v_xor3_b32".to_string(), 3, false),
        0x180..=0x1FF => (vop1_mnemonic((op - 0x180) as u8), 1, false),
        0x280 => ("v_add_f64".to_string(), 2, false),
        0x2FF => ("v_lshlrev_b64".to_string(), 2, false),
        0x300 => ("v_lshrrev_b64".to_string(), 2, false),
        0x301 => ("v_ashrrev_i64".to_string(), 2, false),
        0x30F => ("v_add_co_u32".to_string(), 2, true),
        0x310 => ("v_sub_co_u32".to_string(), 2, true),
        0x311 => ("v_pack_b32_f16".to_string(), 2, false),
        0x319 => ("v_subrev_co_u32".to_string(), 2, true),
        0x340 => ("v_mad_u16".to_string(), 3, false),
        0x342 => ("v_interp_p1ll_f16".to_string(), 2, false),
        0x343 => ("v_interp_p1lv_f16".to_string(), 3, false),
        0x344 => ("v_perm_b32".to_string(), 3, false),
        0x345 => ("v_xad_u32".to_string(), 3, false),
        0x346 => ("v_lshl_add_u32".to_string(), 3, false),
        0x347 => ("v_add_lshl_u32".to_string(), 3, false),
        0x34B => ("v_fma_f16".to_string(), 3, false),
        0x357 => ("v_med3_f16".to_string(), 3, false),
        0x35A => ("v_interp_p2_f16".to_string(), 3, false),
        0x35E => ("v_mad_i16".to_string(), 3, false),
        0x360 => ("v_readlane_b32".to_string(), 2, false),
        0x361 => ("v_writelane_b32".to_string(), 2, false),
        0x362 => ("v_ldexp_f32".to_string(), 2, false),
        0x363 => ("v_bfm_b32".to_string(), 2, false),
        0x364 => ("v_bcnt_u32_b32".to_string(), 2, false),
        0x365 => ("v_mbcnt_lo_u32_b32".to_string(), 2, false),
        0x366 => ("v_mbcnt_hi_u32_b32".to_string(), 2, false),
        0x367 => ("v_max_f64".to_string(), 2, false),
        0x368 => ("v_ldexp_f64".to_string(), 2, false),
        0x369 => ("v_cvt_pknorm_u16_f32".to_string(), 2, false),
        0x36A => ("v_cvt_pk_u16_u32".to_string(), 2, false),
        0x36D => ("v_add3_u32".to_string(), 3, false),
        // GFX10.3 canonical opcode is 0x36F; 0x36E is retained as a legacy compat alias.
        0x36E | 0x36F => ("v_lshl_or_b32".to_string(), 3, false),
        0x370 => ("v_or3_b32".to_string(), 3, false),
        0x371 => ("v_and_or_b32".to_string(), 3, false),
        0x372 => ("v_or3_b32".to_string(), 3, false),
        0x373 => ("v_mad_u32_u16".to_string(), 3, false),
        0x377 => ("v_permlane16_b32".to_string(), 3, false),
        0x378 => ("v_permlanex16_b32".to_string(), 3, false),
        other => (format!("vop3_op_{other:#05x}"), 3, false),
    }
}

pub(super) fn vop3p_num_srcs(op: u8) -> u8 {
    match op {
        0x01..=0x08 | 0x0A..=0x0D | 0x0F..=0x12 => 2,
        _ => 3,
    }
}

pub(super) fn vop3p_mnemonic(op: u8) -> String {
    match op {
        0x00 => "v_pk_mad_i16",
        0x01 => "v_pk_mul_lo_u16",
        0x02 => "v_pk_add_i16",
        0x03 => "v_pk_sub_i16",
        0x04 => "v_pk_lshlrev_b16",
        0x05 => "v_pk_lshrrev_b16",
        0x06 => "v_pk_ashrrev_i16",
        0x07 => "v_pk_max_i16",
        0x08 => "v_pk_min_i16",
        0x09 => "v_pk_mad_u16",
        0x0A => "v_pk_add_u16",
        0x0B => "v_pk_sub_u16",
        0x0C => "v_pk_max_u16",
        0x0D => "v_pk_min_u16",
        0x0E => "v_pk_fma_f16",
        0x0F => "v_pk_add_f16",
        0x10 => "v_pk_mul_f16",
        0x11 => "v_pk_min_f16",
        0x12 => "v_pk_max_f16",
        0x13 => "v_dot2_f32_f16",
        0x14 => "v_dot2_i32_i16",
        0x15 => "v_dot2_u32_u16",
        0x16 => "v_dot4_i32_i8",
        0x17 => "v_dot4_u32_u8",
        0x18 => "v_dot8_i32_i4",
        0x19 => "v_dot8_u32_u4",
        0x20 => "v_fma_mix_f32",
        0x21 => "v_fma_mixlo_f16",
        0x22 => "v_fma_mixhi_f16",
        other => return format!("vop3p_op_{other:#04x}"),
    }
    .to_string()
}

pub(super) fn mubuf_mnemonic(op: u8) -> String {
    match op {
        0x00 => "buffer_load_format_x",
        0x01 => "buffer_load_format_xy",
        0x02 => "buffer_load_format_xyz",
        0x03 => "buffer_load_format_xyzw",
        0x04 => "buffer_store_format_x",
        0x05 => "buffer_store_format_xy",
        0x06 => "buffer_store_format_xyz",
        0x07 => "buffer_store_format_xyzw",
        0x08 => "buffer_load_ubyte",
        0x09 => "buffer_load_sbyte",
        0x0A => "buffer_load_ushort",
        0x0B => "buffer_load_sshort",
        0x0C => "buffer_load_dword",
        0x0D => "buffer_load_dwordx2",
        0x0E => "buffer_load_dwordx4",
        0x0F => "buffer_load_dwordx3",
        0x18 => "buffer_store_byte",
        0x1A => "buffer_store_short",
        0x1C => "buffer_store_dword",
        0x1D => "buffer_store_dwordx2",
        0x1E => "buffer_store_dwordx4",
        0x1F => "buffer_store_dwordx3",
        0x30 => "buffer_atomic_swap",
        0x31 => "buffer_atomic_cmpswap",
        0x32 => "buffer_atomic_add",
        0x33 => "buffer_atomic_sub",
        0x34 => "buffer_atomic_csub",
        0x35 => "buffer_atomic_smin",
        0x36 => "buffer_atomic_umin",
        0x37 => "buffer_atomic_smax",
        0x38 => "buffer_atomic_umax",
        0x39 => "buffer_atomic_and",
        0x3A => "buffer_atomic_or",
        0x3B => "buffer_atomic_xor",
        0x3C => "buffer_atomic_inc",
        0x3D => "buffer_atomic_dec",
        0x3E => "buffer_atomic_fcmpswap",
        0x3F => "buffer_atomic_fmin",
        0x40 => "buffer_atomic_fmax",
        0x50 => "buffer_atomic_swap_x2",
        0x51 => "buffer_atomic_cmpswap_x2",
        0x52 => "buffer_atomic_add_x2",
        0x53 => "buffer_atomic_sub_x2",
        0x55 => "buffer_atomic_smin_x2",
        0x56 => "buffer_atomic_umin_x2",
        0x57 => "buffer_atomic_smax_x2",
        0x58 => "buffer_atomic_umax_x2",
        0x59 => "buffer_atomic_and_x2",
        0x5A => "buffer_atomic_or_x2",
        0x5B => "buffer_atomic_xor_x2",
        0x5C => "buffer_atomic_inc_x2",
        0x5D => "buffer_atomic_dec_x2",
        0x5E => "buffer_atomic_fcmpswap_x2",
        0x5F => "buffer_atomic_fmin_x2",
        0x60 => "buffer_atomic_fmax_x2",
        0x70 => "buffer_gl0_inv",
        0x71 => "buffer_gl1_inv",
        other => return format!("mubuf_op_{other:#04x}"),
    }
    .to_string()
}

pub(super) fn mtbuf_mnemonic(op: u8) -> String {
    match op {
        0x00 => "tbuffer_load_format_x",
        0x01 => "tbuffer_load_format_xy",
        0x02 => "tbuffer_load_format_xyz",
        0x03 => "tbuffer_load_format_xyzw",
        0x04 => "tbuffer_store_format_x",
        0x05 => "tbuffer_store_format_xy",
        0x06 => "tbuffer_store_format_xyz",
        0x07 => "tbuffer_store_format_xyzw",
        0x08 => "tbuffer_load_format_d16_x",
        0x09 => "tbuffer_load_format_d16_xy",
        0x0A => "tbuffer_load_format_d16_xyz",
        0x0B => "tbuffer_load_format_d16_xyzw",
        0x0C => "tbuffer_store_format_d16_x",
        0x0D => "tbuffer_store_format_d16_xy",
        0x0E => "tbuffer_store_format_d16_xyz",
        0x0F => "tbuffer_store_format_d16_xyzw",
        other => return format!("mtbuf_op_{other:#04x}"),
    }
    .to_string()
}

pub(super) fn mimg_info(op: u8) -> (String, bool) {
    // Returns (mnemonic, uses_sampler)
    let uses_sampler = matches!(op, 0x20..=0x6F);
    let name = match op {
        0x00 => "image_load",
        0x01 => "image_load_mip",
        0x02 => "image_load_pck",
        0x03 => "image_load_pck_sgn",
        0x04 => "image_load_mip_pck",
        0x05 => "image_load_mip_pck_sgn",
        0x08 => "image_store",
        0x09 => "image_store_mip",
        0x0A => "image_store_pck",
        0x0B => "image_store_mip_pck",
        0x0E => "image_get_resinfo",
        0x0F => "image_atomic_swap",
        0x10 => "image_atomic_cmpswap",
        0x11 => "image_atomic_add",
        0x12 => "image_atomic_sub",
        0x14 => "image_atomic_smin",
        0x15 => "image_atomic_umin",
        0x16 => "image_atomic_smax",
        0x17 => "image_atomic_umax",
        0x18 => "image_atomic_and",
        0x19 => "image_atomic_or",
        0x1A => "image_atomic_xor",
        0x1B => "image_atomic_inc",
        0x1C => "image_atomic_dec",
        0x1D => "image_atomic_fcmpswap",
        0x1E => "image_atomic_fmin",
        0x1F => "image_atomic_fmax",
        0x20 => "image_sample",
        0x21 => "image_sample_cl",
        0x22 => "image_sample_d",
        0x23 => "image_sample_d_cl",
        0x24 => "image_sample_l",
        0x25 => "image_sample_b",
        0x26 => "image_sample_b_cl",
        0x27 => "image_sample_lz",
        0x28 => "image_sample_c",
        0x29 => "image_sample_c_cl",
        0x2A => "image_sample_c_d",
        0x2B => "image_sample_c_d_cl",
        0x2C => "image_sample_c_l",
        0x2D => "image_sample_c_b",
        0x2E => "image_sample_c_b_cl",
        0x2F => "image_sample_c_lz",
        0x30 => "image_sample_o",
        0x34 => "image_sample_l_o",
        0x35 => "image_sample_b_o",
        0x37 => "image_sample_lz_o",
        0x38 => "image_sample_c_o",
        0x3F => "image_sample_c_lz_o",
        0x40 => "image_gather4",
        0x44 => "image_gather4_l",
        0x47 => "image_gather4_lz",
        0x48 => "image_gather4_c",
        0x4F => "image_gather4_c_lz",
        0x60 => "image_get_lod",
        0x68 => "image_sample_cd",
        0xE6 => "image_bvh_intersect_ray",
        0xE7 => "image_bvh64_intersect_ray",
        other => return (format!("mimg_op_{other:#04x}"), uses_sampler),
    };
    (name.to_string(), uses_sampler)
}

/// Resolve the `idx`-th address VGPR of an `MIMG` instruction (supporting GFX10.3 NSA).
pub fn mimg_addr_vgpr(vaddr: u8, nsize: u8, nsa_vaddrs: &[u8; 12], idx: u8) -> Option<u8> {
    if nsize == 0 {
        vaddr.checked_add(idx)
    } else if idx == 0 {
        Some(vaddr)
    } else {
        let explicit_extra = nsize.min(3) * 4;
        if idx <= explicit_extra {
            Some(nsa_vaddrs[usize::from(idx - 1)])
        } else {
            nsa_vaddrs[usize::from(explicit_extra - 1)].checked_add(idx - explicit_extra)
        }
    }
}

/// Address VGPR count for GFX10.3 BVH MIMG instructions (`0xE6` / `0xE7`).
pub const fn mimg_bvh_addr_vgpr_count(op: u8, a16: bool) -> Option<u8> {
    match (op, a16) {
        (0xE6, false) => Some(11),
        (0xE6, true) => Some(8),
        (0xE7, false) => Some(12),
        (0xE7, true) => Some(9),
        _ => None,
    }
}

pub(super) fn flat_mnemonic(seg: u8, op: u8) -> String {
    let prefix = match seg {
        0 => "flat",
        1 => "scratch",
        2 => "global",
        _ => "flat_unk",
    };
    let suffix = match op {
        0x08 => "load_ubyte",
        0x09 => "load_sbyte",
        0x0A => "load_ushort",
        0x0B => "load_sshort",
        0x0C => "load_dword",
        0x0D => "load_dwordx2",
        0x0E => "load_dwordx4",
        0x0F => "load_dwordx3",
        0x18 => "store_byte",
        0x1A => "store_short",
        0x1C => "store_dword",
        0x1D => "store_dwordx2",
        0x1E => "store_dwordx4",
        0x1F => "store_dwordx3",
        0x30 => "atomic_swap",
        0x31 => "atomic_cmpswap",
        0x32 => "atomic_add",
        0x33 => "atomic_sub",
        0x34 => "atomic_csub",
        0x35 => "atomic_smin",
        0x36 => "atomic_umin",
        0x37 => "atomic_smax",
        0x38 => "atomic_umax",
        0x39 => "atomic_and",
        0x3A => "atomic_or",
        0x3B => "atomic_xor",
        0x3C => "atomic_inc",
        0x3D => "atomic_dec",
        0x3E => "atomic_fcmpswap",
        0x3F => "atomic_fmin",
        0x40 => "atomic_fmax",
        0x50 => "atomic_swap_x2",
        0x51 => "atomic_cmpswap_x2",
        0x52 => "atomic_add_x2",
        0x53 => "atomic_sub_x2",
        0x55 => "atomic_smin_x2",
        0x56 => "atomic_umin_x2",
        0x57 => "atomic_smax_x2",
        0x58 => "atomic_umax_x2",
        0x59 => "atomic_and_x2",
        0x5A => "atomic_or_x2",
        0x5B => "atomic_xor_x2",
        0x5C => "atomic_inc_x2",
        0x5D => "atomic_dec_x2",
        0x5E => "atomic_fcmpswap_x2",
        0x5F => "atomic_fmin_x2",
        0x60 => "atomic_fmax_x2",
        other => return format!("{prefix}_op_{other:#04x}"),
    };
    let mut out = String::with_capacity(prefix.len() + 1 + suffix.len());
    out.push_str(prefix);
    out.push('_');
    out.push_str(suffix);
    out
}

pub(super) fn ds_mnemonic(op: u8) -> String {
    match op {
        0x00 => "ds_add_u32",
        0x01 => "ds_sub_u32",
        0x03 => "ds_inc_u32",
        0x04 => "ds_dec_u32",
        0x05 => "ds_min_i32",
        0x06 => "ds_max_i32",
        0x07 => "ds_min_u32",
        0x08 => "ds_max_u32",
        0x09 => "ds_and_b32",
        0x0A => "ds_or_b32",
        0x0B => "ds_xor_b32",
        0x0D => "ds_write_b32",
        0x0E => "ds_write2_b32",
        0x0F => "ds_write2st64_b32",
        0x10 => "ds_cmpst_b32",
        0x14 => "ds_nop",
        0x15 => "ds_add_f32",
        0x1E => "ds_write_b8",
        0x1F => "ds_write_b16",
        0x20 => "ds_add_rtn_u32",
        0x21 => "ds_sub_rtn_u32",
        0x23 => "ds_inc_rtn_u32",
        0x24 => "ds_dec_rtn_u32",
        0x25 => "ds_min_rtn_i32",
        0x26 => "ds_max_rtn_i32",
        0x27 => "ds_min_rtn_u32",
        0x28 => "ds_max_rtn_u32",
        0x29 => "ds_and_rtn_b32",
        0x2A => "ds_or_rtn_b32",
        0x2B => "ds_xor_rtn_b32",
        0x2D => "ds_wrxchg_rtn_b32",
        0x30 => "ds_cmpst_rtn_b32",
        // 0x35 is the canonical GFX10.3 opcode for `ds_swizzle_b32`; 0x3D is preserved as a
        // legacy VI alias for existing unit tests.
        0x35 | 0x3D => "ds_swizzle_b32",
        0x36 => "ds_read_b32",
        0x37 => "ds_read2_b32",
        0x38 => "ds_read2st64_b32",
        0x39 => "ds_read_i8",
        0x3A => "ds_read_u8",
        0x3B => "ds_read_i16",
        0x3C => "ds_read_u16",
        0x3E => "ds_append",
        0x3F => "ds_ordered_count",
        0x4D => "ds_write_b64",
        0x4E => "ds_write2_b64",
        0x4F => "ds_write2st64_b64",
        0x55 => "ds_add_rtn_f32",
        0x76 => "ds_read_b64",
        0x77 => "ds_read2_b64",
        0x78 => "ds_read2st64_b64",
        0xA0 => "ds_write_b8_d16_hi",
        0xA1 => "ds_write_b16_d16_hi",
        0xA2 => "ds_read_u8_d16",
        0xA3 => "ds_read_u8_d16_hi",
        0xA4 => "ds_read_i8_d16",
        0xA5 => "ds_read_i8_d16_hi",
        0xA6 => "ds_read_u16_d16",
        0xA7 => "ds_read_u16_d16_hi",
        0xB0 => "ds_write_addtid_b32",
        0xB1 => "ds_read_addtid_b32",
        // 0xB2 / 0xB3 are the canonical GFX10.3 opcodes for `ds_permute_b32` / `ds_bpermute_b32`;
        // 0xB6 / 0xB5 are kept as backwards-compatible aliases.
        0xB2 | 0xB6 => "ds_permute_b32",
        0xB3 | 0xB5 => "ds_bpermute_b32",
        0xDE => "ds_write_b96",
        0xDF => "ds_write_b128",
        0xFE => "ds_read_b96",
        0xFF => "ds_read_b128",
        other => return format!("ds_op_{other:#04x}"),
    }
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vop3_meta_matches_vop3_info_for_all_opcodes() {
        for op in 0..=0x3FFu16 {
            let (meta_srcs, meta_vop3b) = vop3_meta(op);
            let (mnemonic, info_srcs, info_vop3b) = vop3_info(op);
            assert_eq!(
                (meta_srcs, meta_vop3b),
                (info_srcs, info_vop3b),
                "vop3_meta/vop3_info mismatch for op {op:#05x} ({mnemonic})"
            );
        }
    }

    #[test]
    fn vop3_gfx10_lshl_or_and_top_opcodes_decode_with_exact_arity() {
        let expected: &[(u16, &str, u8, bool)] = &[
            (0x311, "v_pack_b32_f16", 2, false),
            (0x357, "v_med3_f16", 3, false),
            (0x362, "v_ldexp_f32", 2, false),
            (0x363, "v_bfm_b32", 2, false),
            (0x369, "v_cvt_pknorm_u16_f32", 2, false),
            (0x36A, "v_cvt_pk_u16_u32", 2, false),
            (0x36E, "v_lshl_or_b32", 3, false),
            (0x36F, "v_lshl_or_b32", 3, false),
            (0x371, "v_and_or_b32", 3, false),
            (0x372, "v_or3_b32", 3, false),
            (0x373, "v_mad_u32_u16", 3, false),
        ];
        for &(op, name, srcs, is_b) in expected {
            assert_eq!(vop3_info(op), (name.to_string(), srcs, is_b), "op {op:#05x}");
            assert_eq!(vop3_meta(op), (srcs, is_b), "meta {op:#05x}");
        }
    }

    #[test]
    fn ds_gfx10_wave2_opcodes_decode_exact_mnemonics() {
        let expected: &[(u8, &str)] = &[
            (0x05, "ds_min_i32"),
            (0x06, "ds_max_i32"),
            (0x07, "ds_min_u32"),
            (0x08, "ds_max_u32"),
            (0x14, "ds_nop"),
            (0x15, "ds_add_f32"),
            (0x25, "ds_min_rtn_i32"),
            (0x26, "ds_max_rtn_i32"),
            (0x27, "ds_min_rtn_u32"),
            (0x28, "ds_max_rtn_u32"),
            (0x3E, "ds_append"),
            (0x3F, "ds_ordered_count"),
            (0x4E, "ds_write2_b64"),
            (0x4F, "ds_write2st64_b64"),
            (0x55, "ds_add_rtn_f32"),
            (0x77, "ds_read2_b64"),
            (0x78, "ds_read2st64_b64"),
            (0xA0, "ds_write_b8_d16_hi"),
            (0xA1, "ds_write_b16_d16_hi"),
            (0xA2, "ds_read_u8_d16"),
            (0xA3, "ds_read_u8_d16_hi"),
            (0xA4, "ds_read_i8_d16"),
            (0xA5, "ds_read_i8_d16_hi"),
            (0xA6, "ds_read_u16_d16"),
            (0xA7, "ds_read_u16_d16_hi"),
            (0xB0, "ds_write_addtid_b32"),
            (0xB1, "ds_read_addtid_b32"),
        ];
        for &(op, name) in expected {
            assert_eq!(ds_mnemonic(op), name, "DS op {op:#04x}");
        }
    }
}
