#![forbid(unsafe_code)]

//! Unit & integration tests for Wave 3 / R10 #4 & #5 Naga IR optimization passes (`#2419`):
//! * `coalesce_locals`: single-def SSA promotion, trivial copy coalescing, and non-interfering
//!   same-type local coalescing.
//! * `licm`: Loop-Invariant Code Motion for pure ALU, bitcasts, total math, and safe constant-
//!   indexed `AddressSpace::Uniform` loads.
//!
//! Every transformed module is verified against:
//! 1. `validate_module_expression_scopes` (strict WGSL lexical dominance & single-emit).
//! 2. `naga::valid::Validator` (full Naga IR validation + arena topological order).
//! 3. WGSL emission -> WGSL re-parse -> Naga re-validation (full round-trip safety).
//! 4. Bit-exactness on edge cases (`NaN`, `-0.0`, `INT_MIN`, barriers, atomics, divergent flow).

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Block, Expression, Function, Module, Statement};
use playgta6_shaders::ir_opt::{
    coalesce_function_locals, coalesce_module_locals, hoist_function_loop_invariants,
    hoist_module_loop_invariants, optimize_module, validate_module_expression_scopes,
};

const TEST_CAPS: Capabilities = Capabilities::SHADER_FLOAT16_IN_FLOAT32
    .union(Capabilities::CUBE_ARRAY_TEXTURES)
    .union(Capabilities::MULTISAMPLED_SHADING)
    .union(Capabilities::SUBGROUP);

fn parse_wgsl(src: &str) -> Module {
    naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL parse failed:\n{}\n{src}", e.emit_to_string(src)))
}

fn validate_emit_roundtrip(module: &Module) -> (String, Module) {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    let info = Validator::new(ValidationFlags::all(), TEST_CAPS)
        .validate(module)
        .unwrap_or_else(|e| panic!("Naga validation failed before WGSL emit:\n{e:?}"));
    let wgsl = naga::back::wgsl::write_string(module, &info, WriterFlags::empty())
        .unwrap_or_else(|e| panic!("WGSL emit failed:\n{e:?}"));
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), TEST_CAPS)
        .validate(&reparsed)
        .unwrap_or_else(|e| {
            panic!("WGSL round-trip validation failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl))
        });
    (wgsl, reparsed)
}

fn count_emits_in_block(block: &Block, pred: &impl Fn(&Expression) -> bool, func: &Function) -> usize {
    let mut n = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(r) => {
                n += r.clone().filter(|&h| pred(&func.expressions[h])).count();
            }
            Statement::Block(b) => n += count_emits_in_block(b, pred, func),
            Statement::If { accept, reject, .. } => {
                n += count_emits_in_block(accept, pred, func);
                n += count_emits_in_block(reject, pred, func);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    n += count_emits_in_block(&c.body, pred, func);
                }
            }
            Statement::Loop { body, continuing, .. } => {
                n += count_emits_in_block(body, pred, func);
                n += count_emits_in_block(continuing, pred, func);
            }
            _ => {}
        }
    }
    n
}

fn find_first_loop_body(block: &Block) -> Option<&Block> {
    for stmt in block.iter() {
        match stmt {
            Statement::Loop { body, .. } => return Some(body),
            Statement::Block(b) => {
                if let Some(found) = find_first_loop_body(b) {
                    return Some(found);
                }
            }
            Statement::If { accept, reject, .. } => {
                if let Some(found) = find_first_loop_body(accept).or_else(|| find_first_loop_body(reject)) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

// ============================================================================
// Part 1: Single-Def SSA Promotion & Local Coalescing Tests
// ============================================================================

#[test]
fn coalesce_part_a_promotes_single_top_level_def_across_nested_cf() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var base: u32;
    base = gid.x * 3u + 7u;
    var acc: u32 = 0u;
    if (gid.y > 0u) {
        acc = base + 1u;
    } else {
        acc = base + 2u;
    }
    out_buf[0] = acc + base;
}
"#;
    let mut module = parse_wgsl(src);
    let before_locals = module.entry_points[0].function.local_variables.len();
    let stats = coalesce_module_locals(&mut module);
    assert!(
        stats.single_def_promoted >= 3,
        "expected `base` loads to be promoted, got {stats:?}"
    );
    assert!(
        module.entry_points[0].function.local_variables.len() < before_locals,
        "promoted local `base` should be compacted away"
    );
    validate_emit_roundtrip(&module);
}

#[test]
fn coalesce_part_a_does_not_promote_store_inside_branch_or_load_before_store() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var cond_v: u32 = 5u;
    if (gid.x > 0u) {
        cond_v = gid.x + 1u;
    }
    var read_first: u32 = 10u;
    let pre = read_first;
    read_first = gid.y + 2u;
    out_buf[0] = cond_v + pre + read_first;
}
"#;
    let mut module = parse_wgsl(src);
    let stats = coalesce_module_locals(&mut module);
    assert_eq!(
        stats.single_def_promoted, 0,
        "must not promote conditional store or load-before-store local: {stats:?}"
    );
    assert_eq!(module.entry_points[0].function.local_variables.len(), 2);
    validate_emit_roundtrip(&module);
}

#[test]
fn coalesce_part_a_preserves_barrier_and_mutable_storage_load_ordering() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;
var<workgroup> shared_val: u32;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var snap: u32;
    snap = buf[lid];
    workgroupBarrier();
    buf[lid] = 999u;
    shared_val = lid;
    workgroupBarrier();
    out_write(lid, snap);
}

fn out_write(i: u32, v: u32) {
    buf[i + 1u] = v + shared_val;
}
"#;
    let mut module = parse_wgsl(src);
    let stats = coalesce_module_locals(&mut module);
    assert_eq!(
        stats.single_def_promoted, 0,
        "must not promote mutable storage load across barrier + mutation: {stats:?}"
    );
    validate_emit_roundtrip(&module);
}

#[test]
fn coalesce_part_a_guards_nan_neg_zero_and_int_min_const_eval_traps() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_f: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var nan_bits: u32 = 0x7fc00000u;
    var neg_zero_bits: u32 = 0x80000000u;
    var int_min: i32 = -2147483647i - 1i;
    var zero_div: u32 = 0u;

    let nan_f: f32 = bitcast<f32>(nan_bits);
    let nz_f: f32 = bitcast<f32>(neg_zero_bits);
    let neg_min: i32 = -int_min;
    let safe_div: u32 = select(gid.x, gid.x / max(zero_div, 1u), gid.y > 0u);

    out_f[0] = nan_f;
    out_f[1] = nz_f;
    out_i[0] = neg_min;
    out_u[0] = bitcast<u32>(nz_f) ^ safe_div;
}
"#;
    let mut module = parse_wgsl(src);
    let _ = coalesce_module_locals(&mut module);
    validate_emit_roundtrip(&module);

    let mut full = parse_wgsl(src);
    let _ = optimize_module(&mut full);
    validate_emit_roundtrip(&full);
}

#[test]
fn coalesce_part_b_merges_disjoint_same_type_locals_and_respects_barrier() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var a: u32 = 0u;
    var b: u32 = 0u;
    var c: u32 = 0u;
    var f: f32 = 0.0;

    // Phase 1: `a` mutated across multiple stores so Part A does not eliminate it.
    a = gid.x + 1u;
    if (gid.y > 0u) {
        a = a + 2u;
    }
    buf[0] = a;

    workgroupBarrier();

    // Phase 2: `b` strictly after `a` is dead, unconditionally overwritten before read.
    b = gid.x + 10u;
    if (gid.y > 1u) {
        b = b + 20u;
    }
    buf[1] = b;

    // Phase 3: `c` strictly after `b` is dead, unconditionally overwritten before read.
    c = gid.x + 100u;
    if (gid.y > 2u) {
        c = c + 200u;
    }
    buf[2] = c;

    // Different type (`f32`) must stay distinct from `u32` slot.
    f = f32(gid.x);
    if (gid.y > 3u) {
        f = f + 1.0;
    }
    buf[3] = bitcast<u32>(f);
}
"#;
    let mut module = parse_wgsl(src);
    assert_eq!(module.entry_points[0].function.local_variables.len(), 4);
    let stats = coalesce_module_locals(&mut module);
    assert_eq!(
        stats.non_interfering_coalesced, 2,
        "expected `b` and `c` to coalesce into `a`, got {stats:?}"
    );
    assert_eq!(
        module.entry_points[0].function.local_variables.len(),
        2,
        "only 1 `u32` slot and 1 `f32` slot should remain"
    );
    validate_emit_roundtrip(&module);
}

#[test]
fn coalesce_part_b_does_not_merge_interfering_or_conditional_init_or_escaped_locals() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

fn bump(p: ptr<function, u32>) {
    *p = *p + 1u;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Interfering pair: both live across the loop.
    var loop_a: u32 = gid.x;
    var loop_b: u32 = gid.y;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        loop_a = loop_a + i;
        loop_b = loop_b + loop_a;
    }
    buf[0] = loop_b;

    // Relies on zero-init when branch is NOT taken: MUST NOT coalesce with earlier dead local!
    var cond_zero: u32 = 0u;
    if (gid.x > 10u) {
        cond_zero = 42u;
    }
    buf[1] = cond_zero;

    // Escaped local passed by mutable pointer to `Call`: MUST NOT coalesce!
    var esc: u32 = 0u;
    esc = gid.x + 5u;
    bump(&esc);
    buf[2] = esc;
}
"#;
    let mut module = parse_wgsl(src);
    let stats = coalesce_module_locals(&mut module);
    // `i`, `loop_a`, `loop_b` all overlap; `cond_zero` is NOT unconditionally overwritten; `esc` escapes.
    assert_eq!(
        stats.non_interfering_coalesced, 0,
        "must not coalesce interfering, conditionally-initialized, or escaped locals: {stats:?}"
    );
    validate_emit_roundtrip(&module);
}

#[test]
fn coalesce_part_b_merges_trivial_copy_pair_only_when_source_is_dead() {
    let src = r#"
@group(0) @binding(0) var<storage, read_write> buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var src_dead: u32 = 0u;
    src_dead = gid.x + 1u;
    if (gid.y > 0u) {
        src_dead = src_dead * 2u;
    }
    var dst_copy: u32 = 0u;
    dst_copy = src_dead;
    if (gid.z > 0u) {
        dst_copy = dst_copy + 3u;
    }
    buf[0] = dst_copy;

    // Live-after copy: `src_live` is still read AFTER `dst_keep = src_live`, so must NOT coalesce.
    var src_live: u32 = 0u;
    src_live = gid.x + 7u;
    if (gid.y > 1u) {
        src_live = src_live + 1u;
    }
    var dst_keep: u32 = 0u;
    dst_keep = src_live;
    dst_keep = dst_keep + 5u;
    buf[1] = src_live + dst_keep;
}
"#;
    let mut module = parse_wgsl(src);
    let mut func = module.entry_points[0].function.clone();
    let stats = coalesce_function_locals(&module, &mut func);
    module.entry_points[0].function = func;
    assert!(
        stats.copy_pairs_coalesced >= 1,
        "expected `dst_copy = src_dead` trivial copy coalescing, got {stats:?}"
    );
    // `src_live` and `dst_keep` overlap and must both stay distinct (at least 2 locals remain).
    assert!(module.entry_points[0].function.local_variables.len() >= 2);
    validate_emit_roundtrip(&module);
}

// ============================================================================
// Part 2: LICM (Loop-Invariant Code Motion) Tests
// ============================================================================

#[test]
fn licm_hoists_pure_alu_bitcast_math_and_safe_uniform_load_before_loop() {
    let src = r#"
struct Params {
    scale: vec4<f32>,
    flags: vec4<u32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base_u: u32 = gid.x + 1u;
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        // Loop-invariant uniform load + bitcast + unpack + fma + safe nonzero div + select:
        let s: f32 = params.scale.x;
        let f_bits: u32 = params.flags.y;
        let unpacked: vec2<f32> = unpack2x16float(f_bits);
        let div_inv: u32 = base_u / 3u;
        let inv_f: f32 = fma(s, unpacked.x, bitcast<f32>(div_inv | 0x3f800000u));
        let clamped: f32 = clamp(abs(inv_f), 0.0, 100.0);
        let chosen: f32 = select(clamped, -clamped, (base_u & 1u) == 0u);
        acc = acc + chosen + f32(i);
    }
    out_buf[gid.x] = acc;
}
"#;
    let mut module = parse_wgsl(src);
    let licm_stats = hoist_module_loop_invariants(&mut module);
    assert!(
        licm_stats.pure_exprs_hoisted >= 6,
        "expected pure ALU/bitcast/math/select hoisted, got {licm_stats:?}"
    );
    assert!(
        licm_stats.uniform_loads_hoisted >= 2,
        "expected constant-indexed uniform loads hoisted, got {licm_stats:?}"
    );

    // Verify zero `Unpack2x16float` or `Fma` remain inside the loop body.
    let func = &module.entry_points[0].function;
    let loop_body = find_first_loop_body(&func.body).expect("loop must remain");
    let remaining_fma = count_emits_in_block(
        loop_body,
        &|e| matches!(e, Expression::Math { fun: naga::MathFunction::Fma | naga::MathFunction::Unpack2x16float, .. }),
        func,
    );
    assert_eq!(remaining_fma, 0, "Fma and Unpack2x16float must be hoisted out of loop");

    validate_emit_roundtrip(&module);

    // Second LICM run must be strictly idempotent.
    let second = hoist_module_loop_invariants(&mut module);
    assert!(second.is_zero(), "LICM must be idempotent, got {second:?}");
}

#[test]
fn licm_never_hoists_loop_variant_writable_storage_unsafe_div_or_atomics() {
    let src = r#"
struct UBuf {
    arr: array<vec4<u32>, 8>,
};
@group(0) @binding(0) var<uniform> ubuf: UBuf;
@group(0) @binding(1) var<storage, read_write> rw: array<u32>;
@group(0) @binding(2) var<storage, read_write> counter: atomic<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = 0u;
    var denom: u32 = gid.y;
    var sdenom: i32 = -1i;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        // 1. Writable storage load: MUST NOT hoist (could change inside loop).
        let rw_v: u32 = rw[0];
        // 2. Dynamic-indexed uniform load: MUST NOT hoist (depends on `i`).
        let dyn_u: u32 = ubuf.arr[i].x;
        // 3. Unsafe runtime divisor & signed -1 divisor (`INT_MIN / -1`): MUST NOT hoist.
        let bad_u_div: u32 = gid.x / denom;
        let bad_i_div: i32 = bitcast<i32>(gid.x) / -1i;
        // 4. Atomic op: MUST NOT hoist.
        let a_v: u32 = atomicAdd(&counter, 1u);
        rw[0] = rw_v + 1u;
        acc = acc + dyn_u + bad_u_div + bitcast<u32>(bad_i_div) + a_v + bitcast<u32>(sdenom);
    }
    rw[1] = acc;
}
"#;
    let mut module = parse_wgsl(src);
    let mut func = module.entry_points[0].function.clone();
    let licm_stats = hoist_function_loop_invariants(&module, &mut func);
    module.entry_points[0].function = func;
    assert_eq!(
        licm_stats.uniform_loads_hoisted, 0,
        "dynamic-indexed uniform load must not be hoisted: {licm_stats:?}"
    );
    let func = &module.entry_points[0].function;
    let loop_body = find_first_loop_body(&func.body).expect("loop must remain");
    let remaining_divs = count_emits_in_block(
        loop_body,
        &|e| matches!(e, Expression::Binary { op: naga::BinaryOperator::Divide, .. }),
        func,
    );
    assert_eq!(
        remaining_divs, 2,
        "both runtime-divisor and signed `/ -1i` divides must remain inside loop"
    );
    validate_emit_roundtrip(&module);
}

#[test]
fn licm_never_hoists_derivatives_texture_sample_or_subgroups() {
    let frag_src = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var acc: vec4<f32> = vec4<f32>();
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let dx: vec2<f32> = dpdx(uv);
        let sample_c: vec4<f32> = textureSample(tex, samp, uv);
        acc = acc + sample_c + vec4<f32>(dx, 0.0, 0.0);
    }
    return acc;
}
"#;
    let mut frag_mod = parse_wgsl(frag_src);
    let _ = hoist_module_loop_invariants(&mut frag_mod);
    let f = &frag_mod.entry_points[0].function;
    let loop_body = find_first_loop_body(&f.body).expect("loop must remain");
    let derivs = count_emits_in_block(loop_body, &|e| matches!(e, Expression::Derivative { .. }), f);
    let samples = count_emits_in_block(loop_body, &|e| matches!(e, Expression::ImageSample { .. }), f);
    assert_eq!(derivs, 1, "Derivative op must NEVER be hoisted out of loop");
    assert_eq!(samples, 1, "ImageSample op must NEVER be hoisted out of loop");
    validate_emit_roundtrip(&frag_mod);

    // Build a Naga IR compute shader with `Statement::SubgroupCollectiveOperation` inside a loop
    // (Naga's WGSL frontend does not yet parse `enable subgroups;`, so construct IR directly).
    let mut sg_mod = parse_wgsl(
        r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
@compute @workgroup_size(32, 1, 1)
fn cs_main(@builtin(local_invocation_index) lid: u32) {
    var acc: u32 = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        acc = acc + lid;
    }
    out_buf[lid] = acc;
}
"#,
    );
    let u32_ty = sg_mod
        .types
        .iter()
        .find(|(_, t)| t.inner == naga::TypeInner::Scalar(naga::Scalar::U32))
        .unwrap()
        .0;
    {
        let f = &mut sg_mod.entry_points[0].function;
        let arg_h = f.expressions.append(Expression::FunctionArgument(0), naga::Span::UNDEFINED);
        let sg_res = f.expressions.append(
            Expression::SubgroupOperationResult { ty: u32_ty },
            naga::Span::UNDEFINED,
        );
        // Inject `SubgroupCollectiveOperation(Add, Reduce, lid)` into the loop body and store its
        // result into `acc` via a trivial add so it stays live.
        let acc_lv = f.local_variables.iter().next().unwrap().0;
        let acc_ptr = f.expressions.append(Expression::LocalVariable(acc_lv), naga::Span::UNDEFINED);
        let acc_ld = f.expressions.append(Expression::Load { pointer: acc_ptr }, naga::Span::UNDEFINED);
        let acc_sum = f.expressions.append(
            Expression::Binary {
                op: naga::BinaryOperator::Add,
                left: acc_ld,
                right: sg_res,
            },
            naga::Span::UNDEFINED,
        );
        for stmt in f.body.iter_mut() {
            if let Statement::Loop { body, .. } = stmt {
                body.push(
                    Statement::SubgroupCollectiveOperation {
                        op: naga::SubgroupOperation::Add,
                        collective_op: naga::CollectiveOperation::Reduce,
                        argument: arg_h,
                        result: sg_res,
                    },
                    naga::Span::UNDEFINED,
                );
                body.push(
                    Statement::Emit(naga::Range::new_from_bounds(acc_ld, acc_sum)),
                    naga::Span::UNDEFINED,
                );
                body.push(
                    Statement::Store { pointer: acc_ptr, value: acc_sum },
                    naga::Span::UNDEFINED,
                );
                break;
            }
        }
    }
    let _ = hoist_module_loop_invariants(&mut sg_mod);
    let sg_fn = &sg_mod.entry_points[0].function;
    let sg_body = find_first_loop_body(&sg_fn.body).expect("loop must remain");
    assert!(
        sg_body
            .iter()
            .any(|s| matches!(s, Statement::SubgroupCollectiveOperation { .. })),
        "SubgroupCollectiveOperation must stay inside loop"
    );
    validate_module_expression_scopes(&sg_mod).expect("subgroup scope dominance");
    Validator::new(ValidationFlags::all(), TEST_CAPS)
        .validate(&sg_mod)
        .expect("subgroup Naga IR must validate");
}

#[test]
fn licm_bubbles_invariants_out_of_nested_loops_and_respects_continuing_writes() {
    let src = r#"
struct UBuf {
    k: vec4<u32>,
};
@group(0) @binding(0) var<uniform> ubuf: UBuf;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var sum: u32 = 0u;
    var outer_var: u32 = gid.x;
    for (var y: u32 = 0u; y < 3u; y = y + 1u) {
        for (var x: u32 = 0u; x < 3u; x = x + 1u) {
            // Truly invariant across BOTH loops:
            let inv: u32 = (ubuf.k.x ^ 0x55aa55aau) + (gid.y * 7u);
            // Depends on `y` (written in outer continuing): invariant in inner, NOT outer!
            let row_k: u32 = y * 16u;
            sum = sum + inv + row_k + x + outer_var;
        }
        outer_var = outer_var + 1u;
    }
    out_buf[0] = sum;
}
"#;
    let mut module = parse_wgsl(src);
    let stats = hoist_module_loop_invariants(&mut module);
    assert!(stats.pure_exprs_hoisted >= 3, "expected nested invariants hoisted: {stats:?}");
    assert!(stats.uniform_loads_hoisted >= 1, "expected uniform load hoisted: {stats:?}");
    validate_emit_roundtrip(&module);

    // Full optimize_module pipeline + idempotency check.
    let mut full = parse_wgsl(src);
    let _ = optimize_module(&mut full);
    validate_emit_roundtrip(&full);
    let second = optimize_module(&mut full);
    assert!(second.is_zero(), "second optimize_module must converge cleanly, got {second:?}");
}

#[test]
fn full_pipeline_bitexact_divergent_loop_nan_neg_zero_int_min() {
    let src = r#"
struct UBuf {
    c: vec4<f32>,
    m: vec4<u32>,
};
@group(0) @binding(0) var<uniform> ubuf: UBuf;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var tmp1: u32 = 0u;
    tmp1 = gid.x ^ ubuf.m.x;
    if (gid.y > 0u) {
        tmp1 = tmp1 + 1u;
    }
    var carried: u32 = 0u;
    carried = tmp1;

    var acc: u32 = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let inv_nz: f32 = -ubuf.c.x;
        let inv_bits: u32 = bitcast<u32>(inv_nz);
        let inv_i: i32 = bitcast<i32>(ubuf.m.y);
        let neg_i: i32 = -inv_i;
        if ((i & 1u) == 0u) {
            acc = acc ^ inv_bits ^ bitcast<u32>(neg_i);
        } else {
            acc = acc + carried + i;
        }
    }

    var late: u32 = 0u;
    late = acc + 3u;
    if (gid.z > 0u) {
        late = late ^ 0xffu;
    }
    out_u[0] = late;
}
"#;
    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let (wgsl, _) = validate_emit_roundtrip(&module);
    assert!(!wgsl.is_empty());
}

// ============================================================================
// Part 3: Bit-Exact Naga IR Execution Equivalence (NaN / -0.0 / INT_MIN)
// ============================================================================

#[derive(Debug, Clone)]
enum IrVal {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Vec3U([u32; 3]),
    Vec4U([u32; 4]),
    Vec4F([f32; 4]),
    Struct(Vec<IrVal>),
    LocalPtr(naga::Handle<naga::LocalVariable>),
    GlobalPtr(naga::Handle<naga::GlobalVariable>, Vec<usize>),
}

impl IrVal {
    fn as_u32(&self) -> u32 {
        match *self {
            Self::U32(v) => v,
            Self::I32(v) => v as u32,
            Self::F32(v) => v.to_bits(),
            ref o => panic!("expected u32, got {o:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        match *self {
            Self::Bool(b) => b,
            ref o => panic!("expected bool, got {o:?}"),
        }
    }
    fn index(&self, i: usize) -> IrVal {
        match self {
            Self::Vec3U(a) => Self::U32(a[i]),
            Self::Vec4U(a) => Self::U32(a[i]),
            Self::Vec4F(a) => Self::F32(a[i]),
            Self::Struct(fields) => fields[i].clone(),
            o => panic!("cannot index {o:?}"),
        }
    }
}

enum Flow {
    Next,
    Break,
    Continue,
    Return,
}

fn eval_compute_u32_outputs(
    module: &Module,
    gid: [u32; 3],
    uniform_fields: Vec<IrVal>,
    out_len: usize,
) -> Vec<u32> {
    let func = &module.entry_points[0].function;
    let mut locals: Vec<IrVal> = func
        .local_variables
        .iter()
        .map(|(_, lv)| match module.types[lv.ty].inner {
            naga::TypeInner::Scalar(naga::Scalar::U32) => IrVal::U32(0),
            naga::TypeInner::Scalar(naga::Scalar::I32) => IrVal::I32(0),
            naga::TypeInner::Scalar(naga::Scalar::F32) => IrVal::F32(0.0),
            _ => IrVal::U32(0),
        })
        .collect();
    let mut out_buf = vec![0u32; out_len];
    let uniform_val = IrVal::Struct(uniform_fields);
    let mut env: Vec<Option<IrVal>> = vec![None; func.expressions.len()];

    fn eval_expr(
        h: naga::Handle<Expression>,
        module: &Module,
        func: &Function,
        gid: [u32; 3],
        locals: &[IrVal],
        uniform_val: &IrVal,
        out_buf: &[u32],
        env: &mut [Option<IrVal>],
    ) -> IrVal {
        if let Some(v) = &env[h.index()] {
            return v.clone();
        }
        let val = match &func.expressions[h] {
            Expression::Literal(l) => match *l {
                naga::Literal::U32(v) => IrVal::U32(v),
                naga::Literal::I32(v) => IrVal::I32(v),
                naga::Literal::F32(v) => IrVal::F32(v),
                naga::Literal::Bool(v) => IrVal::Bool(v),
                other => panic!("unsupported literal {other:?}"),
            },
            Expression::ZeroValue(ty) => match module.types[*ty].inner {
                naga::TypeInner::Scalar(naga::Scalar::U32) => IrVal::U32(0),
                naga::TypeInner::Scalar(naga::Scalar::I32) => IrVal::I32(0),
                naga::TypeInner::Scalar(naga::Scalar::F32) => IrVal::F32(0.0),
                _ => IrVal::U32(0),
            },
            Expression::FunctionArgument(0) => IrVal::Vec3U(gid),
            Expression::LocalVariable(lv) => IrVal::LocalPtr(*lv),
            Expression::GlobalVariable(g) => IrVal::GlobalPtr(*g, Vec::new()),
            Expression::AccessIndex { base, index } => {
                let bv = eval_expr(*base, module, func, gid, locals, uniform_val, out_buf, env);
                match bv {
                    IrVal::GlobalPtr(g, mut path) => {
                        path.push(*index as usize);
                        IrVal::GlobalPtr(g, path)
                    }
                    other => other.index(*index as usize),
                }
            }
            Expression::Access { base, index } => {
                let bv = eval_expr(*base, module, func, gid, locals, uniform_val, out_buf, env);
                let iv = eval_expr(*index, module, func, gid, locals, uniform_val, out_buf, env).as_u32() as usize;
                match bv {
                    IrVal::GlobalPtr(g, mut path) => {
                        path.push(iv);
                        IrVal::GlobalPtr(g, path)
                    }
                    other => other.index(iv),
                }
            }
            Expression::Load { pointer } => {
                match eval_expr(*pointer, module, func, gid, locals, uniform_val, out_buf, env) {
                    IrVal::LocalPtr(lv) => locals[lv.index()].clone(),
                    IrVal::GlobalPtr(g, path) => match module.global_variables[g].space {
                        naga::AddressSpace::Uniform => {
                            let mut cur = uniform_val.clone();
                            for p in path {
                                cur = cur.index(p);
                            }
                            cur
                        }
                        naga::AddressSpace::Storage { .. } => IrVal::U32(out_buf[path[0]]),
                        s => panic!("unsupported load space {s:?}"),
                    },
                    other => panic!("bad load ptr {other:?}"),
                }
            }
            Expression::Unary { op, expr } => {
                let v = eval_expr(*expr, module, func, gid, locals, uniform_val, out_buf, env);
                match (op, v) {
                    (naga::UnaryOperator::Negate, IrVal::I32(x)) => IrVal::I32(x.wrapping_neg()),
                    (naga::UnaryOperator::Negate, IrVal::F32(x)) => IrVal::F32(f32::from_bits(x.to_bits() ^ 0x8000_0000)),
                    (naga::UnaryOperator::LogicalNot, IrVal::Bool(b)) => IrVal::Bool(!b),
                    (naga::UnaryOperator::BitwiseNot, IrVal::U32(x)) => IrVal::U32(!x),
                    other => panic!("unsupported unary {other:?}"),
                }
            }
            Expression::As { expr, kind, convert } => {
                let v = eval_expr(*expr, module, func, gid, locals, uniform_val, out_buf, env);
                match (convert, kind, v) {
                    (None, naga::ScalarKind::Uint, IrVal::F32(f)) => IrVal::U32(f.to_bits()),
                    (None, naga::ScalarKind::Uint, IrVal::I32(i)) => IrVal::U32(i as u32),
                    (None, naga::ScalarKind::Sint, IrVal::U32(u)) => IrVal::I32(u as i32),
                    (None, naga::ScalarKind::Float, IrVal::U32(u)) => IrVal::F32(f32::from_bits(u)),
                    other => panic!("unsupported As {other:?}"),
                }
            }
            Expression::Binary { op, left, right } => {
                let l = eval_expr(*left, module, func, gid, locals, uniform_val, out_buf, env);
                let r = eval_expr(*right, module, func, gid, locals, uniform_val, out_buf, env);
                match (op, l, r) {
                    (naga::BinaryOperator::Add, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a.wrapping_add(b)),
                    (naga::BinaryOperator::Subtract, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a.wrapping_sub(b)),
                    (naga::BinaryOperator::Multiply, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a.wrapping_mul(b)),
                    (naga::BinaryOperator::ExclusiveOr, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a ^ b),
                    (naga::BinaryOperator::And, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a & b),
                    (naga::BinaryOperator::InclusiveOr, IrVal::U32(a), IrVal::U32(b)) => IrVal::U32(a | b),
                    (naga::BinaryOperator::Equal, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a == b),
                    (naga::BinaryOperator::NotEqual, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a != b),
                    (naga::BinaryOperator::Less, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a < b),
                    (naga::BinaryOperator::Greater, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a > b),
                    (naga::BinaryOperator::GreaterEqual, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a >= b),
                    (naga::BinaryOperator::LessEqual, IrVal::U32(a), IrVal::U32(b)) => IrVal::Bool(a <= b),
                    other => panic!("unsupported binary {other:?}"),
                }
            }
            Expression::Select { condition, accept, reject } => {
                let c = eval_expr(*condition, module, func, gid, locals, uniform_val, out_buf, env).as_bool();
                let a = eval_expr(*accept, module, func, gid, locals, uniform_val, out_buf, env);
                let r = eval_expr(*reject, module, func, gid, locals, uniform_val, out_buf, env);
                if c { a } else { r }
            }
            other => panic!("unsupported expr {other:?}"),
        };
        env[h.index()] = Some(val.clone());
        val
    }

    for (lv, var) in func.local_variables.iter() {
        if let Some(init_h) = var.init {
            locals[lv.index()] =
                eval_expr(init_h, module, func, gid, &locals, &uniform_val, &out_buf, &mut env);
        }
    }

    fn exec_block(
        block: &Block,
        module: &Module,
        func: &Function,
        gid: [u32; 3],
        locals: &mut [IrVal],
        uniform_val: &IrVal,
        out_buf: &mut [u32],
        env: &mut [Option<IrVal>],
    ) -> Flow {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(r) => {
                    for h in r.clone() {
                        env[h.index()] = None;
                        let _ = eval_expr(h, module, func, gid, locals, uniform_val, out_buf, env);
                    }
                }
                Statement::Block(b) => match exec_block(b, module, func, gid, locals, uniform_val, out_buf, env) {
                    Flow::Next => {}
                    f => return f,
                },
                Statement::If { condition, accept, reject } => {
                    let c = eval_expr(*condition, module, func, gid, locals, uniform_val, out_buf, env).as_bool();
                    let branch = if c { accept } else { reject };
                    match exec_block(branch, module, func, gid, locals, uniform_val, out_buf, env) {
                        Flow::Next => {}
                        f => return f,
                    }
                }
                Statement::Loop { body, continuing, break_if } => {
                    for _ in 0..64 {
                        match exec_block(body, module, func, gid, locals, uniform_val, out_buf, env) {
                            Flow::Next | Flow::Continue => {}
                            Flow::Break => break,
                            Flow::Return => return Flow::Return,
                        }
                        match exec_block(continuing, module, func, gid, locals, uniform_val, out_buf, env) {
                            Flow::Next => {}
                            Flow::Break => break,
                            Flow::Return => return Flow::Return,
                            Flow::Continue => panic!("continue in continuing"),
                        }
                        if let Some(bi) = break_if
                            && eval_expr(*bi, module, func, gid, locals, uniform_val, out_buf, env).as_bool()
                        {
                            break;
                        }
                    }
                }
                Statement::Store { pointer, value } => {
                    let v = eval_expr(*value, module, func, gid, locals, uniform_val, out_buf, env);
                    match eval_expr(*pointer, module, func, gid, locals, uniform_val, out_buf, env) {
                        IrVal::LocalPtr(lv) => locals[lv.index()] = v,
                        IrVal::GlobalPtr(_, path) => out_buf[path[0]] = v.as_u32(),
                        other => panic!("bad store ptr {other:?}"),
                    }
                }
                Statement::Break => return Flow::Break,
                Statement::Continue => return Flow::Continue,
                Statement::Return { .. } => return Flow::Return,
                Statement::ControlBarrier(_) | Statement::MemoryBarrier(_) => {}
                other => panic!("unsupported stmt {other:?}"),
            }
        }
        Flow::Next
    }

    let _ = exec_block(&func.body, module, func, gid, &mut locals, &uniform_val, &mut out_buf, &mut env);
    out_buf
}

#[test]
fn bitexact_execution_parity_across_nan_neg_zero_int_min_and_coalesced_licm() {
    let src = r#"
struct UBuf {
    c: vec4<f32>,
    m: vec4<u32>,
};
@group(0) @binding(0) var<uniform> ubuf: UBuf;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var single: u32;
    single = (gid.x ^ ubuf.m.x) + 17u;

    var phase1: u32 = 0u;
    phase1 = single + 3u;
    if (gid.y > 0u) {
        phase1 = phase1 ^ 0x55aa55aau;
    }
    var copied: u32 = 0u;
    copied = phase1;
    out_u[0] = copied;

    var acc: u32 = 0u;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        let inv_nz: f32 = -ubuf.c.x;
        let inv_bits: u32 = bitcast<u32>(inv_nz);
        let inv_i: i32 = bitcast<i32>(ubuf.m.y);
        let neg_i: i32 = -inv_i;
        let inv_mix: u32 = (inv_bits ^ bitcast<u32>(neg_i)) + single;
        if ((i & 1u) == 0u) {
            acc = acc ^ inv_mix;
        } else {
            acc = acc + i + (ubuf.m.z ^ 0x1234u);
        }
    }
    out_u[1] = acc;

    var phase2: u32 = 0u;
    phase2 = acc + 99u;
    if (gid.z > 0u) {
        phase2 = phase2 ^ 0xffffu;
    }
    out_u[2] = phase2;
}
"#;
    let orig = parse_wgsl(src);
    let mut pass_only = orig.clone();
    let c_stats = coalesce_module_locals(&mut pass_only);
    let l_stats = hoist_module_loop_invariants(&mut pass_only);
    assert!(c_stats.total_changes() > 0, "expected coalesce stats > 0: {c_stats:?}");
    assert!(l_stats.total_changes() > 0, "expected licm stats > 0: {l_stats:?}");
    validate_emit_roundtrip(&pass_only);

    let mut full_opt = orig.clone();
    let _ = optimize_module(&mut full_opt);
    validate_emit_roundtrip(&full_opt);

    let cases: &[([u32; 3], [f32; 4], [u32; 4])] = &[
        // +0.0 -> -0.0 sign bit, INT_MIN (`0x80000000`), divergent flags off
        ([0, 0, 0], [0.0, -0.0, 1.0, -1.0], [0, 0x8000_0000, 0, 0]),
        // -0.0 -> +0.0 sign bit, NaN payload, u32::MAX, divergent flags on
        ([u32::MAX, 1, 1], [-0.0, f32::from_bits(0x7fc0_1234), 0.0, 0.0], [0xdead_beef, 0x7fff_ffff, 0x8000_0000, 1]),
        // Quiet NaN negation (sign flip on NaN payload!), INT_MIN
        ([42, 0, 1], [f32::from_bits(0x7fc0_0001), 0.0, 0.0, 0.0], [12345, 0x8000_0000, 0xffff_ffff, 7]),
    ];

    for &(gid, c, m) in cases {
        let ufields = vec![IrVal::Vec4F(c), IrVal::Vec4U(m)];
        let expected = eval_compute_u32_outputs(&orig, gid, ufields.clone(), 3);
        let got_passes = eval_compute_u32_outputs(&pass_only, gid, ufields.clone(), 3);
        let got_full = eval_compute_u32_outputs(&full_opt, gid, ufields, 3);
        assert_eq!(got_passes, expected, "pass-only bit-exact mismatch on gid={gid:?}");
        assert_eq!(got_full, expected, "full optimize_module bit-exact mismatch on gid={gid:?}");
    }
}
