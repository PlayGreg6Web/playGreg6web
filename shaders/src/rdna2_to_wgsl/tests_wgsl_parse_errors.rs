//! Regression tests for WGSL parse errors reported on issue #663 (pack7):
//! 1. Unresolved identifier in shift/or expressions (e.g., SSA expressions forwarded/CSE'd
//!    across paired branch barriers split by `split_paired_branch_barriers`).
//! 2. NaN / Inf / `-0.0` / non-representable `f32` literals and const-eval `bitcast<f32>(...)` /
//!    `unpack2x16float(...)` expressions.

use naga::{
    AddressSpace, BinaryOperator, Block, Expression, Function, FunctionArgument, FunctionResult,
    GlobalVariable, Handle, Literal, LocalVariable, MathFunction, Module, Range, ResourceBinding,
    Scalar, ScalarKind, ShaderStage, Span, Statement, StorageAccess, Type, TypeInner, VectorSize,
};

use super::ir_state::IrEmitter;
use super::plan::plan_program;
use super::tests::{
    assert_naga_wgsl_valid, enc_exp, enc_mubuf, enc_sop1, enc_sop2, enc_sopp, enc_vop1, enc_vop2,
    enc_vop3, enc_vopc, words_to_bytes,
};
use super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
use super::wgsl_emit::{translate_rdna2_to_wgsl, validate_emitted_wgsl_structure};
use crate::ir_opt::{
    optimize_module, sanitize_module_float_literals_and_const_bitcasts,
    validate_module_expression_scopes,
};
use crate::rdna2::{analyze_instructions, decode_program};

fn branch_simm(inst_byte: usize, target_byte: usize) -> u16 {
    let delta_bytes = target_byte as isize - (inst_byte as isize + 4);
    assert_eq!(delta_bytes % 4, 0);
    (delta_bytes / 4) as i16 as u16
}

fn validate_and_emit_naga_module(module: &Module) -> String {
    validate_module_expression_scopes(module).expect("module expression scopes must be valid");
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(module)
    .expect("Naga validator must accept module");
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL backend must emit module");
    assert_naga_wgsl_valid(&wgsl);
    wgsl
}

#[test]
fn paired_branch_barrier_with_shift_or_across_barrier_has_no_unresolved_value() {
    // Compute shader with a divergent branch where both arms execute `s_barrier`, and the
    // then-arm computes a shift before the barrier and consumes that register in a bitwise OR
    // after the barrier:
    //   0:  v_cmp_eq_u32 vcc, 1, v0
    //   4:  s_cbranch_vccz L_ELSE (byte 32)
    //   8:  v_lshlrev_b32 v1, 2, v0
    //   12: s_barrier
    //   16: v_or_b32 v2, 1, v1
    //   20: buffer_store_dword v2, v0, s[8:11]   (8 bytes)
    //   28: s_branch L_END (byte 48)
    //   32: (L_ELSE) s_barrier ...
    let mut words = Vec::new();
    // 0: v_cmp_eq_u32 vcc, 1, v0 (VOPC op 0xC1: eq_u32, src0 = 128+1, vsrc1 = 0)
    words.push(enc_vopc(0xC1, 128 + 1, 0));
    // 4: s_cbranch_vccz -> L_ELSE (byte 32)
    words.push(enc_sopp(0x06, branch_simm(4, 32)));
    // 8: v_lshlrev_b32 v1, 2, v0 (VOP2 op 0x18: src0 = 128+2, vsrc1 = 0, vdst = 1)
    words.push(enc_vop2(0x18, 1, 128 + 2, 0));
    // 12: s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 16: v_or_b32 v2, 1, v1 (VOP2 op 0x1C: src0 = 128+1, vsrc1 = 1, vdst = 2)
    words.push(enc_vop2(0x1C, 2, 128 + 1, 1));
    // 20..28: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 28: s_branch -> L_END (byte 48)
    words.push(enc_sopp(0x02, branch_simm(28, 48)));
    // 32 (L_ELSE): s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 36: v_mov_b32 v2, 2
    words.push(enc_vop1(0x01, 2, 128 + 2));
    // 40..48: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 48 (L_END): s_endpgm
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("paired branch barrier with shift/or across barrier must produce valid WGSL");
    assert_eq!(out.barriers_split, 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn paired_branch_barrier_with_cse_shift_or_across_barrier_has_no_unresolved_value() {
    // Both pre-barrier and post-barrier inside the same branch compute the identical shift
    // `(v0 << 2u)`, which CSE would deduplicate across the barrier if unguarded.
    let mut words = Vec::new();
    // 0: v_cmp_eq_u32 vcc, 1, v0
    words.push(enc_vopc(0xC1, 128 + 1, 0));
    // 4: s_cbranch_vccz -> L_ELSE (byte 44)
    words.push(enc_sopp(0x06, branch_simm(4, 44)));
    // 8: v_lshlrev_b32 v1, 2, v0
    words.push(enc_vop2(0x18, 1, 128 + 2, 0));
    // 12..20: buffer_store_dword v1, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 1, 0, 2, false));
    // 20: s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 24: v_lshlrev_b32 v3, 2, v0  (identical pure expression after barrier!)
    words.push(enc_vop2(0x18, 3, 128 + 2, 0));
    // 28: v_or_b32 v2, 1, v3
    words.push(enc_vop2(0x1C, 2, 128 + 1, 3));
    // 32..40: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 40: s_branch -> L_END (byte 60)
    words.push(enc_sopp(0x02, branch_simm(40, 60)));
    // 44 (L_ELSE): s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 48: v_mov_b32 v2, 2
    words.push(enc_vop1(0x01, 2, 128 + 2));
    // 52..60: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 60 (L_END): s_endpgm
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("paired branch barrier with CSE shift/or across barrier must produce valid WGSL");
    assert_eq!(out.barriers_split, 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn paired_branch_barrier_preserves_dominating_outer_shift_while_scoping_inner_or() {
    // An outer-scope shift computed BEFORE the divergent branch dominates both split arms, while
    // an inner-arm shift computed before `s_barrier` and OR'd after `s_barrier` must stay scoped.
    let mut words = Vec::new();
    // 0: v_lshlrev_b32 v4, 3, v0  (outer scope, dominates everything)
    words.push(enc_vop2(0x18, 4, 128 + 3, 0));
    // 4: v_cmp_eq_u32 vcc, 1, v0
    words.push(enc_vopc(0xC1, 128 + 1, 0));
    // 8: s_cbranch_vccz -> L_ELSE (byte 40)
    words.push(enc_sopp(0x06, branch_simm(8, 40)));
    // 12: v_lshlrev_b32 v1, 1, v0
    words.push(enc_vop2(0x18, 1, 128 + 1, 0));
    // 16: s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 20: v_or_b32 v2, v4, v1
    words.push(enc_vop2(0x1C, 2, 256 + 4, 1));
    // 24..32: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 32: s_branch -> L_END (byte 56)
    words.push(enc_sopp(0x02, branch_simm(32, 56)));
    // 36: s_nop 0 (align to 40)
    words.push(enc_sopp(0x00, 0));
    // 40 (L_ELSE): s_barrier
    words.push(enc_sopp(0x0A, 0));
    // 44: v_or_b32 v2, 1, v4
    words.push(enc_vop2(0x1C, 2, 128 + 1, 4));
    // 48..56: buffer_store_dword v2, v0, s[8:11]
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 2, 0, 2, false));
    // 56 (L_END): s_endpgm
    words.push(enc_sopp(0x01, 0));

    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        strict_barrier_uniformity: true,
        ..Default::default()
    };
    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &opts)
        .expect("outer + inner shift/or across paired barrier must produce valid WGSL");
    assert_eq!(out.barriers_split, 1, "WGSL:\n{}", out.wgsl);
    assert_eq!(out.barriers_dropped, 0, "WGSL:\n{}", out.wgsl);
    assert_naga_wgsl_valid(&out.wgsl);
}

#[test]
fn scope_validator_rejects_out_of_scope_shift_or_duplicate_emit_and_post_continue_use() {
    // 1. Out-of-scope operand in a shift/or expression across split `If` blocks:
    //    Naga 30's Validator accepts this IR (and `wgsl::Writer` emits an unresolved `_e`!),
    //    whereas `validate_module_expression_scopes` must reject it.
    let mut module = Module::default();
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let bool_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::BOOL),
        },
        Span::UNDEFINED,
    );
    let buf_gv = module.global_variables.append(
        GlobalVariable {
            name: Some("buf".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: u32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut f = Function {
        name: Some("main".into()),
        ..Function::default()
    };
    let cond_lv = f.local_variables.append(
        LocalVariable {
            name: Some("cond".into()),
            ty: bool_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let cond_ptr = f
        .expressions
        .append(Expression::LocalVariable(cond_lv), Span::UNDEFINED);
    let cond_load = f
        .expressions
        .append(Expression::Load { pointer: cond_ptr }, Span::UNDEFINED);
    let buf_ptr = f
        .expressions
        .append(Expression::GlobalVariable(buf_gv), Span::UNDEFINED);
    let buf_load = f
        .expressions
        .append(Expression::Load { pointer: buf_ptr }, Span::UNDEFINED);
    let c2 = f
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
    let c1 = f
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let shifted = f.expressions.append(
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: buf_load,
            right: c2,
        },
        Span::UNDEFINED,
    );
    let ored = f.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: shifted,
            right: c1,
        },
        Span::UNDEFINED,
    );

    let mut arm1 = Block::new();
    arm1.push(
        Statement::Emit(Range::new_from_bounds(buf_load, buf_load)),
        Span::UNDEFINED,
    );
    arm1.push(
        Statement::Emit(Range::new_from_bounds(shifted, shifted)),
        Span::UNDEFINED,
    );
    arm1.push(
        Statement::Store {
            pointer: buf_ptr,
            value: shifted,
        },
        Span::UNDEFINED,
    );

    let mut arm2 = Block::new();
    arm2.push(
        Statement::Emit(Range::new_from_bounds(ored, ored)),
        Span::UNDEFINED,
    );
    arm2.push(
        Statement::Store {
            pointer: buf_ptr,
            value: ored,
        },
        Span::UNDEFINED,
    );

    f.body.push(
        Statement::Emit(Range::new_from_bounds(cond_load, cond_load)),
        Span::UNDEFINED,
    );
    f.body.push(
        Statement::If {
            condition: cond_load,
            accept: arm1,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    f.body.push(
        Statement::If {
            condition: cond_load,
            accept: arm2,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: f,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    // Confirm Naga 30's own validator missed this bug, while our scope validator catches it!
    assert!(
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .is_ok(),
        "Naga 30's validator historically accepts cross-If SSA leaks"
    );
    let err = validate_module_expression_scopes(&module)
        .expect_err("scope validator must reject out-of-scope shift operand in OR expression");
    assert!(
        err.contains("out-of-scope"),
        "unexpected error message: {err}"
    );

    // 2. Duplicate emission across sibling `If` arms must be rejected.
    let mut dup_mod = module.clone();
    let f2 = &mut dup_mod.entry_points[0].function;
    f2.body = Block::new();
    let mut a1 = Block::new();
    a1.push(
        Statement::Emit(Range::new_from_bounds(buf_load, buf_load)),
        Span::UNDEFINED,
    );
    let mut a2 = Block::new();
    a2.push(
        Statement::Emit(Range::new_from_bounds(buf_load, buf_load)),
        Span::UNDEFINED,
    );
    f2.body.push(
        Statement::Emit(Range::new_from_bounds(cond_load, cond_load)),
        Span::UNDEFINED,
    );
    f2.body.push(
        Statement::If {
            condition: cond_load,
            accept: a1,
            reject: a2,
        },
        Span::UNDEFINED,
    );
    let dup_err = validate_module_expression_scopes(&dup_mod)
        .expect_err("scope validator must reject duplicate emission of the same handle");
    assert!(
        dup_err.contains("more than once"),
        "unexpected error message: {dup_err}"
    );

    // 3. Using an expression emitted after `continue` inside `Loop.continuing` must be rejected.
    let mut loop_mod = module.clone();
    let f3 = &mut loop_mod.entry_points[0].function;
    f3.body = Block::new();
    let mut loop_body = Block::new();
    loop_body.push(
        Statement::Emit(Range::new_from_bounds(cond_load, cond_load)),
        Span::UNDEFINED,
    );
    let mut if_cont = Block::new();
    if_cont.push(Statement::Continue, Span::UNDEFINED);
    loop_body.push(
        Statement::If {
            condition: cond_load,
            accept: if_cont,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    loop_body.push(
        Statement::Emit(Range::new_from_bounds(buf_load, buf_load)),
        Span::UNDEFINED,
    );
    loop_body.push(
        Statement::Emit(Range::new_from_bounds(shifted, shifted)),
        Span::UNDEFINED,
    );
    loop_body.push(Statement::Break, Span::UNDEFINED);

    let mut continuing = Block::new();
    continuing.push(
        Statement::Emit(Range::new_from_bounds(ored, ored)),
        Span::UNDEFINED,
    );
    continuing.push(
        Statement::Store {
            pointer: buf_ptr,
            value: ored,
        },
        Span::UNDEFINED,
    );

    f3.body.push(
        Statement::Loop {
            body: loop_body,
            continuing,
            break_if: None,
        },
        Span::UNDEFINED,
    );
    let loop_err = validate_module_expression_scopes(&loop_mod)
        .expect_err("scope validator must reject post-continue expression used in continuing");
    assert!(
        loop_err.contains("out-of-scope"),
        "unexpected error message: {loop_err}"
    );
}

#[test]
fn forwarded_nan_inf_neg_zero_and_cvt_overflow_never_emit_const_bitcast_f32() {
    // Reproduces local_forward forwarding NaN / Inf / -0.0 / cvt-overflow bit patterns into
    // bitwise/cvt ops whose result is stored into a VGPR (`bitcast<f32>(...)`), which previously
    // created Tint-rejected const-eval `bitcast<f32>(2143289344u | ...)` / `bitcast<f32>(4294967295u)`.
    let mut words = vec![
        // s_mov_b32 s0, 0x7fc00000  (quiet NaN bit pattern)
        enc_sop1(0x03, 0, 255),
        0x7FC0_0000,
        // v_mov_b32 v1, 1.0  (safe f32 literal 1f -> bitcast<u32>(1f) folds to 0x3f800000u)
        enc_vop1(0x01, 1, 242),
        // v_or_b32 v0, s0, v1 -> bitcast<f32>(2143289344u | 1065353216u)
        enc_vop2(0x1C, 0, 0, 1),
        // s_or_b32 s1, s0, 1 -> 0x7fc00001 (exact NaN payload)
        enc_sop2(0x10, 1, 0, 128 + 1),
        // v_mov_b32 v2, s1
        enc_vop1(0x01, 2, 1),
        // s_mov_b32 s2, 0x4f800000 (2^32 as f32 -> overflows v_cvt_u32_f32 to 0xFFFFFFFF NaN!)
        enc_sop1(0x03, 2, 255),
        0x4F80_0000,
        // v_cvt_u32_f32 v3, s2
        enc_vop1(0x07, 3, 2),
        // s_mov_b32 s3, 0x80000000 (-0.0f) and s_mov_b32 s4, 0x7f800000 (+Inf)
        enc_sop1(0x03, 3, 255),
        0x8000_0000,
        enc_sop1(0x03, 4, 255),
        0x7F80_0000,
        // v_or_b32 v1, s3, s4 -> -Inf (0xff800000)
        enc_vop2(0x1C, 1, 3, 1),
    ];
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 2, 3]));
    words.push(enc_sopp(0x01, 0));

    let out = translate_rdna2_to_wgsl(&words_to_bytes(&words), &Rdna2TranslateOptions::default())
        .expect("forwarded NaN/Inf/-0.0/overflow bit patterns must produce valid WGSL");
    assert_naga_wgsl_valid(&out.wgsl);
    for forbidden in [
        "bitcast<f32>(2143289344u",
        "bitcast<f32>(2143289345u",
        "bitcast<f32>(4294967295u",
        "bitcast<f32>(select(4294967295u",
        "bitcast<f32>(2147483648u",
        "bitcast<f32>(2139095040u",
        "NaNf",
        "inff",
    ] {
        assert!(
            !out.wgsl.contains(forbidden),
            "forbidden const NaN/Inf/-0.0 pattern `{forbidden}` appeared in WGSL:\n{}",
            out.wgsl
        );
    }
    assert!(
        out.wgsl.contains("pg6_runtime_uint") || out.wgsl.contains("pg6_u32_bits_to_float"),
        "expected runtime bitcast wrapper in WGSL:\n{}",
        out.wgsl
    );
}

#[test]
fn sanitize_module_preserves_exact_nan_payload_inf_neg_zero_and_subnormal_in_entry_and_helper() {
    let mut module = Module::default();
    let f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::F32),
        },
        Span::UNDEFINED,
    );
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let vec2f_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            },
        },
        Span::UNDEFINED,
    );
    let vec2u_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    let out_gv = module.global_variables.append(
        GlobalVariable {
            name: Some("out_f".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: f32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    // Helper function at index 0 (tests LocalSpill fallback so callee-before-caller holds!).
    let mut helper = Function {
        name: Some("helper_fn".into()),
        arguments: vec![FunctionArgument {
            name: Some("a".into()),
            ty: f32_ty,
            binding: None,
        }],
        result: Some(FunctionResult {
            ty: f32_ty,
            binding: None,
        }),
        ..Function::default()
    };
    let h_arg = helper
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let h_nan_lit = helper.expressions.append(
        Expression::Literal(Literal::F32(f32::from_bits(0x7FC0_0001))),
        Span::UNDEFINED,
    );
    let h_u_nan = helper
        .expressions
        .append(Expression::Literal(Literal::U32(0x7FC0_0000)), Span::UNDEFINED);
    let h_u_one = helper
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
    let h_or = helper.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: h_u_nan,
            right: h_u_one,
        },
        Span::UNDEFINED,
    );
    let h_cast = helper.expressions.append(
        Expression::As {
            expr: h_or,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let h_sum1 = helper.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: h_arg,
            right: h_nan_lit,
        },
        Span::UNDEFINED,
    );
    let h_sum2 = helper.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: h_sum1,
            right: h_cast,
        },
        Span::UNDEFINED,
    );
    helper.body.push(
        Statement::Emit(Range::new_from_bounds(h_or, h_sum2)),
        Span::UNDEFINED,
    );
    helper.body.push(
        Statement::Return {
            value: Some(h_sum2),
        },
        Span::UNDEFINED,
    );
    let helper_h = module.functions.append(helper, Span::UNDEFINED);

    // Entry point with:
    // - NaN payload 0x7FC0_1234, +Inf 0x7F80_0000, -Inf 0xFF80_0000, -0.0 0x8000_0000,
    //   f32::MAX 0x7F7F_FFFF, subnormal 0x0000_0001
    // - compound `LocalVariable.init = vec2<f32>(NaN, -0.0)`
    // - const `bitcast<vec2<f32>>(vec2<u32>(0x7fc00000u, 0x80000000u))`
    // - const `unpack2x16float(0x7e00u | 1u)`
    // - dead non-emitted `bitcast<f32>(0x7fc00000u)` (must NOT cause UnvisitedExpression)
    let mut ep = Function {
        name: Some("main".into()),
        ..Function::default()
    };
    let lit_nan = ep.expressions.append(
        Expression::Literal(Literal::F32(f32::from_bits(0x7FC0_1234))),
        Span::UNDEFINED,
    );
    let lit_pos_inf = ep
        .expressions
        .append(Expression::Literal(Literal::F32(f32::INFINITY)), Span::UNDEFINED);
    let lit_neg_inf = ep.expressions.append(
        Expression::Literal(Literal::F32(f32::NEG_INFINITY)),
        Span::UNDEFINED,
    );
    let lit_neg_zero = ep
        .expressions
        .append(Expression::Literal(Literal::F32(-0.0_f32)), Span::UNDEFINED);
    let lit_max = ep
        .expressions
        .append(Expression::Literal(Literal::F32(f32::MAX)), Span::UNDEFINED);
    let lit_sub = ep.expressions.append(
        Expression::Literal(Literal::F32(f32::from_bits(0x0000_0001))),
        Span::UNDEFINED,
    );
    let init_vec = ep.expressions.append(
        Expression::Compose {
            ty: vec2f_ty,
            components: vec![lit_nan, lit_neg_zero],
        },
        Span::UNDEFINED,
    );
    let lv_vec = ep.local_variables.append(
        LocalVariable {
            name: Some("lv_vec".into()),
            ty: vec2f_ty,
            init: Some(init_vec),
        },
        Span::UNDEFINED,
    );
    let lv_ptr = ep
        .expressions
        .append(Expression::LocalVariable(lv_vec), Span::UNDEFINED);
    let lv_val = ep
        .expressions
        .append(Expression::Load { pointer: lv_ptr }, Span::UNDEFINED);
    let lv_x = ep.expressions.append(
        Expression::AccessIndex {
            base: lv_val,
            index: 0,
        },
        Span::UNDEFINED,
    );

    let u_nan = ep
        .expressions
        .append(Expression::Literal(Literal::U32(0x7FC0_0000)), Span::UNDEFINED);
    let u_negz = ep
        .expressions
        .append(Expression::Literal(Literal::U32(0x8000_0000)), Span::UNDEFINED);
    // Dead non-emitted const bitcast (should be ignored cleanly):
    let _dead_bitcast = ep.expressions.append(
        Expression::As {
            expr: u_nan,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let vec2u_const = ep.expressions.append(
        Expression::Compose {
            ty: vec2u_ty,
            components: vec![u_nan, u_negz],
        },
        Span::UNDEFINED,
    );
    let vec2f_cast = ep.expressions.append(
        Expression::As {
            expr: vec2u_const,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let vec2f_x = ep.expressions.append(
        Expression::AccessIndex {
            base: vec2f_cast,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let u_half_nan = ep
        .expressions
        .append(Expression::Literal(Literal::U32(0x7E00)), Span::UNDEFINED);
    let u_one = ep
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let half_or = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: u_half_nan,
            right: u_one,
        },
        Span::UNDEFINED,
    );
    let unpacked = ep.expressions.append(
        Expression::Math {
            fun: MathFunction::Unpack2x16float,
            arg: half_or,
            arg1: None,
            arg2: None,
            arg3: None,
        },
        Span::UNDEFINED,
    );
    let unpacked_x = ep.expressions.append(
        Expression::AccessIndex {
            base: unpacked,
            index: 0,
        },
        Span::UNDEFINED,
    );

    let call_res = ep
        .expressions
        .append(Expression::CallResult(helper_h), Span::UNDEFINED);
    let add1 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: lv_x,
            right: lit_pos_inf,
        },
        Span::UNDEFINED,
    );
    let add2 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add1,
            right: lit_neg_inf,
        },
        Span::UNDEFINED,
    );
    let add3 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add2,
            right: lit_max,
        },
        Span::UNDEFINED,
    );
    let add4 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add3,
            right: lit_sub,
        },
        Span::UNDEFINED,
    );
    let add5 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add4,
            right: vec2f_x,
        },
        Span::UNDEFINED,
    );
    let add6 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add5,
            right: unpacked_x,
        },
        Span::UNDEFINED,
    );
    let add7 = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: add6,
            right: call_res,
        },
        Span::UNDEFINED,
    );
    let out_ptr = ep
        .expressions
        .append(Expression::GlobalVariable(out_gv), Span::UNDEFINED);
    let _ = u32_ty;

    ep.body.push(
        Statement::Emit(Range::new_from_bounds(lv_val, lv_x)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(vec2u_const, vec2f_x)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(half_or, unpacked_x)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Call {
            function: helper_h,
            arguments: vec![lit_nan],
            result: Some(call_res),
        },
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(add1, add7)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Store {
            pointer: out_ptr,
            value: add7,
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ep,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    sanitize_module_float_literals_and_const_bitcasts(&mut module);
    let wgsl = validate_and_emit_naga_module(&module);
    validate_emitted_wgsl_structure(&wgsl, "main")
        .expect("sanitized WGSL must pass structural validation");

    // Verify exact IEEE-754 bit patterns are preserved verbatim in u32 form:
    for expected_bits in [
        "2143294004u", // 0x7FC0_1234 exact NaN payload
        "2143289345u", // 0x7FC0_0001 helper NaN payload
        "2139095040u", // 0x7F80_0000 +Inf
        "4286578688u", // 0xFF80_0000 -Inf
        "2147483648u", // 0x8000_0000 -0.0
        "2139095039u", // 0x7F7F_FFFF f32::MAX
    ] {
        assert!(
            wgsl.contains(expected_bits),
            "expected exact bit pattern `{expected_bits}` in WGSL:\n{wgsl}"
        );
    }
    for forbidden in ["NaNf", "inff", "-0f", "-0.0f", "34028235"] {
        assert!(
            !wgsl.contains(forbidden),
            "forbidden float literal `{forbidden}` appeared in WGSL:\n{wgsl}"
        );
    }
    assert!(
        wgsl.contains("pg6_u32_bits_to_float")
            && wgsl.contains("pg6_runtime_vec2u")
            && wgsl.contains("pg6_runtime_uint"),
        "expected runtime helpers in sanitized WGSL:\n{wgsl}"
    );
}

#[test]
fn optimize_module_never_folds_chained_bitcast_or_unpack_into_unsafe_const_eval() {
    let mut module = Module::default();
    let f32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::F32),
        },
        Span::UNDEFINED,
    );
    let out_gv = module.global_variables.append(
        GlobalVariable {
            name: Some("out_f".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: f32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut ep = Function {
        name: Some("main".into()),
        ..Function::default()
    };
    let u_nan = ep
        .expressions
        .append(Expression::Literal(Literal::U32(0x7FC0_0000)), Span::UNDEFINED);
    let u_one = ep
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let or_nan = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: u_nan,
            right: u_one,
        },
        Span::UNDEFINED,
    );
    let as_i32 = ep.expressions.append(
        Expression::As {
            expr: or_nan,
            kind: ScalarKind::Sint,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let as_f32 = ep.expressions.append(
        Expression::As {
            expr: as_i32,
            kind: ScalarKind::Float,
            convert: None,
        },
        Span::UNDEFINED,
    );
    let u_half = ep
        .expressions
        .append(Expression::Literal(Literal::U32(0x7C00)), Span::UNDEFINED);
    let half_or = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: u_half,
            right: u_one,
        },
        Span::UNDEFINED,
    );
    let unpack = ep.expressions.append(
        Expression::Math {
            fun: MathFunction::Unpack2x16float,
            arg: half_or,
            arg1: None,
            arg2: None,
            arg3: None,
        },
        Span::UNDEFINED,
    );
    let unpack_x = ep.expressions.append(
        Expression::AccessIndex {
            base: unpack,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let sum = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: as_f32,
            right: unpack_x,
        },
        Span::UNDEFINED,
    );
    let out_ptr = ep
        .expressions
        .append(Expression::GlobalVariable(out_gv), Span::UNDEFINED);
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(or_nan, sum)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Store {
            pointer: out_ptr,
            value: sum,
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ep,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    optimize_module(&mut module);
    let wgsl = validate_and_emit_naga_module(&module);
    validate_emitted_wgsl_structure(&wgsl, "main")
        .expect("optimized WGSL must pass structural validation");
    assert!(
        !wgsl.contains("bitcast<f32>(2143289345u)")
            && !wgsl.contains("bitcast<f32>(2143289344u")
            && !wgsl.contains("unpack2x16float(31745u)")
            && !wgsl.contains("NaNf"),
        "raw const-eval NaN/Inf bitcast or unpack must not appear in WGSL:\n{wgsl}"
    );
}

#[test]
fn wgsl_structure_validator_rejects_suffixed_nonfinite_float_tokens() {
    for tok in [
        "NaNf",
        "inff",
        "-inff",
        "NaNh",
        "infh",
        "NaNlf",
        "inflf",
        "infinityf",
    ] {
        let wgsl = format!("@compute @workgroup_size(1, 1, 1)\nfn main() {{\nlet x = {tok};\n}}\n");
        assert!(
            validate_emitted_wgsl_structure(&wgsl, "main").is_err(),
            "non-finite float literal `{tok}` must be rejected by validate_emitted_wgsl_structure"
        );
    }
}

#[test]
fn const_shift_left_overflow_in_vgpr_bitcast_never_fails_wgsl_parse() {
    // Reproduces both unsigned and signed const-eval `<<` overflow patterns:
    //   v_lshl_or_b32 v0, -1, 16, 0      -> (0xFFFF_FFFFu << (16u & 31u)) | 0u
    //   s_sext_i32_i16 s0, 0x8000        -> (0x8000i << 16u) >> 16u
    //   v_mov_b32 v1, s0
    //   exp mrt0, v0, v1, v0, v1 done
    //   s_endpgm
    let mut words = Vec::new();
    // v_lshl_or_b32 v0, -1 (inline 193), 16 (inline 128+16), 0 (inline 128)
    words.extend_from_slice(&enc_vop3(0x36F, 0, 193, 128 + 16, 128, false, 0, 0, 0));
    // s_sext_i32_i16 s0, 0x8000 (SOP1 op 0x1A, ssrc0 = 255 + literal word)
    words.push(enc_sop1(0x1A, 0, 255));
    words.push(0x0000_8000u32);
    // v_mov_b32 v1, s0
    words.push(enc_vop1(0x01, 1, 0));
    // exp mrt0, v0, v1, v0, v1 done
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, false, [0, 1, 0, 1]));
    // s_endpgm
    words.push(enc_sopp(0x01, 0));

    let bytes = words_to_bytes(&words);
    let opts = Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Pixel,
        ..Default::default()
    };

    // 1. Full pipeline (with `optimize_module` + `wgsl_safety`).
    let out = translate_rdna2_to_wgsl(&bytes, &opts)
        .expect("optimized RDNA2 translation with const shift-left overflow must succeed");
    assert_naga_wgsl_valid(&out.wgsl);

    // 2. Unoptimized lowering + `wgsl_safety` alone (without `optimize_module`).
    let instructions = decode_program(&bytes);
    let summary = analyze_instructions(&bytes, &instructions);
    let plan = plan_program(&bytes, &summary, &instructions, &opts);
    let active = &instructions[..plan.active_inst_count];
    let mut emitter = IrEmitter::new(&plan);
    for (inst_idx, inst) in active.iter().enumerate() {
        emitter.translate_instruction(inst_idx, inst);
    }
    let (mut unopt_module, ..) = emitter.finish(plan.entry_point.clone());
    sanitize_module_float_literals_and_const_bitcasts(&mut unopt_module);
    let unopt_wgsl = validate_and_emit_naga_module(&unopt_module);
    validate_emitted_wgsl_structure(&unopt_wgsl, &plan.entry_point)
        .expect("unoptimized sanitized WGSL must pass structural validation");
}

#[test]
fn wgsl_safety_sanitizes_const_shift_overflow_and_div_overflow_in_entry_and_helper() {
    fn build_unsafe_ops_body(
        f: &mut Function,
        runtime_x: Handle<Expression>,
        vec2_u32_ty: Handle<Type>,
    ) -> Handle<Expression> {
        let u_all1 = f
            .expressions
            .append(Expression::Literal(Literal::U32(0xFFFF_FFFF)), Span::UNDEFINED);
        let u16 = f
            .expressions
            .append(Expression::Literal(Literal::U32(16)), Span::UNDEFINED);
        let u31 = f
            .expressions
            .append(Expression::Literal(Literal::U32(31)), Span::UNDEFINED);
        let u_msb = f
            .expressions
            .append(Expression::Literal(Literal::U32(0x8000_0000)), Span::UNDEFINED);
        let u_one = f
            .expressions
            .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let u_two = f
            .expressions
            .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
        let i_one = f
            .expressions
            .append(Expression::Literal(Literal::I32(1)), Span::UNDEFINED);
        let i_8000 = f
            .expressions
            .append(Expression::Literal(Literal::I32(0x8000)), Span::UNDEFINED);
        let i_min = f
            .expressions
            .append(Expression::Literal(Literal::I32(i32::MIN)), Span::UNDEFINED);
        let i_neg1 = f
            .expressions
            .append(Expression::Literal(Literal::I32(-1)), Span::UNDEFINED);

        // 0xFFFF_FFFFu << 16u
        let shl_u = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: u_all1,
                right: u16,
            },
            Span::UNDEFINED,
        );
        // 1i << 31u
        let shl_i1 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: i_one,
                right: u31,
            },
            Span::UNDEFINED,
        );
        // 0x8000i << 16u
        let shl_i2 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: i_8000,
                right: u16,
            },
            Span::UNDEFINED,
        );
        // vec2<u32>(0x8000_0000u, 1u) * vec2<u32>(2u)
        let v_lhs = f.expressions.append(
            Expression::Compose {
                ty: vec2_u32_ty,
                components: vec![u_msb, u_one],
            },
            Span::UNDEFINED,
        );
        let v_rhs = f.expressions.append(
            Expression::Splat {
                size: VectorSize::Bi,
                value: u_two,
            },
            Span::UNDEFINED,
        );
        let v_mul = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left: v_lhs,
                right: v_rhs,
            },
            Span::UNDEFINED,
        );
        let v_mul_x = f.expressions.append(
            Expression::AccessIndex {
                base: v_mul,
                index: 0,
            },
            Span::UNDEFINED,
        );
        let v_mul_y = f.expressions.append(
            Expression::AccessIndex {
                base: v_mul,
                index: 1,
            },
            Span::UNDEFINED,
        );
        // x << (16u + 16u)
        let sh32_a = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: u16,
                right: u16,
            },
            Span::UNDEFINED,
        );
        let x_shl = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: runtime_x,
                right: sh32_a,
            },
            Span::UNDEFINED,
        );
        // x >> (16u + 16u)
        let sh32_b = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Add,
                left: u16,
                right: u16,
            },
            Span::UNDEFINED,
        );
        let x_shr = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: runtime_x,
                right: sh32_b,
            },
            Span::UNDEFINED,
        );
        // i32::MIN / -1i
        let div_ovf = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Divide,
                left: i_min,
                right: i_neg1,
            },
            Span::UNDEFINED,
        );
        // i32::MIN % -1i
        let mod_ovf = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Modulo,
                left: i_min,
                right: i_neg1,
            },
            Span::UNDEFINED,
        );

        let i_xor1 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: shl_i1,
                right: shl_i2,
            },
            Span::UNDEFINED,
        );
        let i_xor2 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: i_xor1,
                right: div_ovf,
            },
            Span::UNDEFINED,
        );
        let i_xor3 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: i_xor2,
                right: mod_ovf,
            },
            Span::UNDEFINED,
        );
        let i_as_u = f.expressions.append(
            Expression::As {
                expr: i_xor3,
                kind: ScalarKind::Uint,
                convert: None,
            },
            Span::UNDEFINED,
        );
        let u1 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: shl_u,
                right: v_mul_x,
            },
            Span::UNDEFINED,
        );
        let u2 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: u1,
                right: v_mul_y,
            },
            Span::UNDEFINED,
        );
        let u3 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: u2,
                right: x_shl,
            },
            Span::UNDEFINED,
        );
        let u4 = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: u3,
                right: x_shr,
            },
            Span::UNDEFINED,
        );
        let acc = f.expressions.append(
            Expression::Binary {
                op: BinaryOperator::ExclusiveOr,
                left: u4,
                right: i_as_u,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Emit(Range::new_from_bounds(shl_u, acc)),
            Span::UNDEFINED,
        );
        acc
    }

    let mut module = Module::default();
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let vec2_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    let buf_gv = module.global_variables.append(
        GlobalVariable {
            name: Some("buf".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: u32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut helper = Function {
        name: Some("helper_unsafe_const_ops".into()),
        arguments: vec![FunctionArgument {
            name: Some("x".into()),
            ty: u32_ty,
            binding: None,
        }],
        result: Some(FunctionResult {
            ty: u32_ty,
            binding: None,
        }),
        ..Function::default()
    };
    let helper_arg = helper
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let helper_ret = build_unsafe_ops_body(&mut helper, helper_arg, vec2_u32_ty);
    helper.body.push(
        Statement::Return {
            value: Some(helper_ret),
        },
        Span::UNDEFINED,
    );
    let helper_h = module.functions.append(helper, Span::UNDEFINED);

    let mut ep = Function {
        name: Some("main".into()),
        ..Function::default()
    };
    let buf_ptr = ep
        .expressions
        .append(Expression::GlobalVariable(buf_gv), Span::UNDEFINED);
    let runtime_x = ep
        .expressions
        .append(Expression::Load { pointer: buf_ptr }, Span::UNDEFINED);
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(runtime_x, runtime_x)),
        Span::UNDEFINED,
    );
    let helper_res = ep
        .expressions
        .append(Expression::CallResult(helper_h), Span::UNDEFINED);
    ep.body.push(
        Statement::Call {
            function: helper_h,
            arguments: vec![runtime_x],
            result: Some(helper_res),
        },
        Span::UNDEFINED,
    );
    let ep_res = build_unsafe_ops_body(&mut ep, runtime_x, vec2_u32_ty);
    let combined = ep.expressions.append(
        Expression::Binary {
            op: BinaryOperator::ExclusiveOr,
            left: ep_res,
            right: helper_res,
        },
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Emit(Range::new_from_bounds(combined, combined)),
        Span::UNDEFINED,
    );
    ep.body.push(
        Statement::Store {
            pointer: buf_ptr,
            value: combined,
        },
        Span::UNDEFINED,
    );

    module.entry_points.push(naga::EntryPoint {
        name: "main".into(),
        stage: ShaderStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: ep,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    // 1. Direct sanitizer-only validation (exercises every const shift/div wrap in entry + helper).
    let mut raw = module.clone();
    sanitize_module_float_literals_and_const_bitcasts(&mut raw);
    let raw_wgsl = validate_and_emit_naga_module(&raw);
    validate_emitted_wgsl_structure(&raw_wgsl, "main")
        .expect("sanitized raw WGSL must pass structural validation");
    assert!(
        raw_wgsl.contains("pg6_runtime_uint")
            && raw_wgsl.contains("pg6_runtime_sint")
            && raw_wgsl.contains("_pg6_rt_spill_"),
        "expected runtime identity helpers in entry point and spill locals in helper:\n{raw_wgsl}"
    );

    // 2. Full `optimize_module` + scope validation + Naga validation + WGSL round-trip parse+validate.
    optimize_module(&mut module);
    let opt_wgsl = validate_and_emit_naga_module(&module);
    validate_emitted_wgsl_structure(&opt_wgsl, "main")
        .expect("optimized WGSL must pass structural validation");
}
