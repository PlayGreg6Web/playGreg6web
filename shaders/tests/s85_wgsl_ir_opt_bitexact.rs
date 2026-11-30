#![forbid(unsafe_code)]

//! S85 (Refs #663, #2419): Bit-exact Naga IR optimization & WGSL compaction tests:
//! 1. Structured-CFG Dead Store Elimination (`dead_stores.rs`) across straight-line blocks,
//!    `If`/`Else`, `Switch` (including `fall_through`), `Loop` (`body`/`continuing`/`break_if`),
//!    barriers, and escaped pointer locals + cascading dead non-escaped local `Load` trimming.
//! 2. Cross-block (`Block`/`If`/`Switch`) and loop-invariant (`Loop`) local forwarding +
//!    redundant identical store (`v = v`) elimination with strict divergence/aliasing/CF-sensitive
//!    guards.
//! 3. Bitcast-through-`Select` cancellation (`bitcast<T>(select(bitcast<U>(r), bitcast<U>(a), c))`)
//!    and post-CSE single-use transitive bitcast collapsing (`bitcast<i32>(bitcast<u32>(f))`) with
//!    strict `NaN` payload, `-0.0`, `i32::MIN`, and Tint const-eval safety guards.
//! 4. Scalar `bool` algebraic identities, `select(const, const, c)` exec-mask/comparison folds,
//!    and associative wrapping `u32`/`i32` constant merging (strictly NEVER applied to floats!).
//! 5. Post-Naga anonymous temp identifier compaction (`compact_wgsl_temp_names`) preserving
//!    comments, numeric literals, dot-member accesses, existing identifiers, and Naga validity.
//! 6. End-to-end RDNA2 -> WGSL compute shader optimization, size reduction, and determinism.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, BinaryOperator, Binding, Block, BuiltIn, EntryPoint, Expression, Function,
    FunctionArgument, GlobalVariable, Literal, LocalVariable, Module, Range, ResourceBinding,
    Scalar, ShaderStage as NagaStage, Span, Statement, StorageAccess, SwitchCase, SwitchValue,
    Type, TypeInner,
};
use playgta6_shaders::ir_opt::{IrOptStats, optimize_module};
use playgta6_shaders::rdna2_to_wgsl::{
    Rdna2StageOverride, Rdna2TranslateOptions, compact_wgsl_temp_names, translate_rdna2_to_wgsl,
};

const BASELINE_WEBGPU_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn parse_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "input WGSL validation failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    module
}

fn validate_and_emit_wgsl(module: &Module) -> String {
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed:\n{}", e.emit_to_string("")));
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    revalidator.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    wgsl
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    (0b011_1110_u32 << 25)
        | (u32::from(op) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_mubuf(op: u8, offset: u16, vdata: u8, vaddr: u8, srsrc_q: u8) -> [u32; 2] {
    let w0 = (0b11_1000_u32 << 26) | (u32::from(op & 0x7F) << 18) | u32::from(offset & 0xFFF);
    let w1 = u32::from(vaddr)
        | (u32::from(vdata) << 8)
        | (u32::from(srsrc_q & 0x1F) << 16)
        | (0x80u32 << 24);
    [w0, w1]
}

#[test]
fn dse_eliminates_overwritten_and_exit_dead_stores_and_cascades_dead_local_loads() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let a = in_u[idx];
    let b = in_u[idx + 1u];

    // Overwritten straight-line stores whose intermediate loads are never observable.
    var live_v: u32 = 0u;
    var cascade_dead: u32 = 0u;
    var scc_flag: bool = false;

    cascade_dead = a ^ 0x5555u;
    live_v = cascade_dead + 11u;   // DEAD: overwritten below before any read!
    scc_flag = (a == 0u);          // DEAD: overwritten below!
    scc_flag = (b != 0u);          // LIVE: read by branch below!
    if (scc_flag) {
        live_v = a + b;
    } else {
        live_v = a - b;
    }
    out_u[idx] = live_v;

    // Trailing dead stores right before function exit (even on live locals).
    live_v = a * 9u;
    scc_flag = (a > b);
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert!(
        stats.dead_stores_eliminated >= 4,
        "expected overwritten + trailing dead stores eliminated, got {stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("cascade_dead"),
        "cascading dead local-load trimming must eliminate `cascade_dead`:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("0x5555") && !wgsl.contains("21845u"),
        "dead expression feeding overwritten store must be trimmed:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("* 9u"),
        "trailing dead store before exit must be eliminated:\n{wgsl}"
    );
    // Live branch computation must remain intact.
    assert!(wgsl.contains("out_u["), "WGSL:\n{wgsl}");
}

#[test]
fn dse_preserves_live_stores_across_if_switch_fallthrough_loop_barriers_and_escaped_ptrs() {
    // 1. WGSL test covering if/else single-arm read, loop accumulator, barrier, and escaped ptr.
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
var<workgroup> wg_shared: array<u32, 64>;

fn mutate_ptr(p: ptr<function, u32>, x: u32) {
    *p = *p + x;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let x = in_u[gid.x];

    // Store before `if` read ONLY in else branch -> MUST survive!
    var cond_v: u32 = 0u;
    cond_v = x + 7u;
    if ((x & 1u) != 0u) {
        cond_v = x + 13u;
    }

    // Store before barrier read after barrier -> MUST survive!
    var across_bar: u32 = 0u;
    across_bar = cond_v ^ 3u;
    wg_shared[lid] = across_bar;
    workgroupBarrier();
    let peer = wg_shared[(lid + 1u) & 63u];

    // Loop accumulator updated at tail of body and read on next iteration -> MUST survive!
    var acc: u32 = across_bar;
    var i: u32 = 0u;
    loop {
        if (i >= 4u) {
            break;
        }
        acc = acc + in_u[i] + peer;
        continuing {
            i = i + 1u;
        }
    }

    // Escaped pointer local -> store MUST NEVER be eliminated by DSE!
    var esc: u32 = 0u;
    esc = acc;
    mutate_ptr(&esc, 5u);
    out_u[gid.x] = esc;
}
"#;

    let mut module = parse_wgsl(src);
    let _stats = optimize_module(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert!(wgsl.contains("+ 7u"), "pre-if store read on fallthrough path must survive:\n{wgsl}");
    assert!(wgsl.contains("+ 13u"), "then-arm store must survive:\n{wgsl}");
    assert!(wgsl.contains("workgroupBarrier()"), "barrier must survive:\n{wgsl}");
    assert!(wgsl.contains("loop {"), "loop must survive:\n{wgsl}");
    assert!(wgsl.contains("mutate_ptr("), "escaped pointer call must survive:\n{wgsl}");
    assert!(wgsl.contains("var esc"), "escaped pointer local must survive:\n{wgsl}");

    // 2. Direct Naga IR test for `SwitchCase { fall_through: true }`:
    //    Case 0 writes `acc = 111u` and falls through into Default which reads `acc` -> MUST keep `acc = 111u`!
    let mut m = Module::default();
    let u32_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let vec3_u32_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Vector {
                size: naga::VectorSize::Tri,
                scalar: Scalar::U32,
            },
        },
        Span::UNDEFINED,
    );
    let arr_u32_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: u32_ty,
                size: naga::ArraySize::Dynamic,
                stride: 4,
            },
        },
        Span::UNDEFINED,
    );
    let out_g = m.global_variables.append(
        GlobalVariable {
            name: Some("out_u".to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: arr_u32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut f = Function {
        name: Some("cs_fallthrough".to_string()),
        arguments: vec![FunctionArgument {
            name: Some("gid".to_string()),
            ty: vec3_u32_ty,
            binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
        }],
        ..Function::default()
    };
    let acc_lv = f.local_variables.append(
        LocalVariable {
            name: Some("acc".to_string()),
            ty: u32_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let gid = f.expressions.append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let out_ptr = f.expressions.append(Expression::GlobalVariable(out_g), Span::UNDEFINED);
    let acc_ptr = f.expressions.append(Expression::LocalVariable(acc_lv), Span::UNDEFINED);
    let lit_111 = f.expressions.append(Expression::Literal(Literal::U32(111)), Span::UNDEFINED);
    let lit_222 = f.expressions.append(Expression::Literal(Literal::U32(222)), Span::UNDEFINED);
    let lit_5 = f.expressions.append(Expression::Literal(Literal::U32(5)), Span::UNDEFINED);

    let sel = f.expressions.append(
        Expression::AccessIndex { base: gid, index: 0 },
        Span::UNDEFINED,
    );
    f.body.push(Statement::Emit(Range::new_from_bounds(sel, sel)), Span::UNDEFINED);
    // Initial store `acc = 222u` is live on default path (when sel != 0)!
    f.body.push(
        Statement::Store {
            pointer: acc_ptr,
            value: lit_222,
        },
        Span::UNDEFINED,
    );

    let mut case0_body = Block::new();
    case0_body.push(
        Statement::Store {
            pointer: acc_ptr,
            value: lit_111,
        },
        Span::UNDEFINED,
    );

    let mut def_body = Block::new();
    let load_acc = f.expressions.append(Expression::Load { pointer: acc_ptr }, Span::UNDEFINED);
    let added = f.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: load_acc,
            right: lit_5,
        },
        Span::UNDEFINED,
    );
    let elem_ptr = f.expressions.append(
        Expression::Access {
            base: out_ptr,
            index: sel,
        },
        Span::UNDEFINED,
    );
    def_body.push(
        Statement::Emit(Range::new_from_bounds(load_acc, elem_ptr)),
        Span::UNDEFINED,
    );
    def_body.push(
        Statement::Store {
            pointer: elem_ptr,
            value: added,
        },
        Span::UNDEFINED,
    );

    f.body.push(
        Statement::Switch {
            selector: sel,
            cases: vec![
                SwitchCase {
                    value: SwitchValue::U32(0),
                    body: case0_body,
                    fall_through: true,
                },
                SwitchCase {
                    value: SwitchValue::Default,
                    body: def_body,
                    fall_through: false,
                },
            ],
        },
        Span::UNDEFINED,
    );
    f.body.push(Statement::Return { value: None }, Span::UNDEFINED);

    m.entry_points.push(EntryPoint {
        name: "cs_fallthrough".to_string(),
        stage: NagaStage::Compute,
        early_depth_test: None,
        workgroup_size: [1, 1, 1],
        workgroup_size_overrides: None,
        function: f,
        mesh_info: None,
        task_payload: None,
        incoming_ray_payload: None,
    });

    let _ = optimize_module(&mut m);
    // Validate optimized Naga IR directly (Naga's WGSL backend does not emit non-empty switch
    // fallthrough blocks, which exist in SPIR-V/Naga IR). Verify both `111u` (fallthrough case 0)
    // and `222u` (pre-switch store read on default path) survived DSE intact.
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_WEBGPU_CAPABILITIES);
    validator
        .validate(&m)
        .unwrap_or_else(|e| panic!("fallthrough switch module failed Naga validation:\n{}", e.emit_to_string("")));
    let func = &m.entry_points[0].function;
    let has_lit_u32 = |v: u32| {
        func.expressions
            .iter()
            .any(|(_, e)| matches!(e, Expression::Literal(Literal::U32(k)) if *k == v))
    };
    assert!(
        has_lit_u32(111) && has_lit_u32(222),
        "fallthrough switch case store (`111u`) and pre-switch store (`222u`) MUST both survive DSE"
    );
}

#[test]
fn cross_block_and_loop_invariant_forwarding_respects_aliasing_and_loop_mutations() {
    let src = r#"
@group(0) @binding(0) var<uniform> cb0: array<vec4<u32>, 4>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;

    // Loop-invariant & branch-invariant local initialized from uniform buffer.
    var inv_k: u32 = 0u;
    inv_k = cb0[0].x;
    // Redundant identical store (`inv_k = inv_k`) -> eliminated!
    inv_k = inv_k;

    // Loop-variant accumulator -> MUST NOT forward pre-loop `0u` into the loop!
    var sum: u32 = 0u;
    var i: u32 = 0u;
    loop {
        if (i >= 4u) {
            break;
        }
        // Reading `inv_k` inside loop & nested `if` should forward the uniform load directly!
        if ((i & 1u) == 0u) {
            sum = sum + inv_k + i;
        } else {
            sum = sum + (inv_k ^ 3u);
        }
        i = i + 1u;
    }

    out_u[idx] = sum;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert!(
        stats.locals_forwarded >= 2,
        "expected loop/branch-invariant forwarding of `inv_k`, got {stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(
        stats.dead_stores_eliminated >= 1,
        "expected redundant self-store elimination, got {stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("var inv_k"),
        "loop/branch-invariant local `inv_k` should forward and prune completely:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var sum") && wgsl.contains("var i"),
        "loop-variant accumulators `sum` and `i` MUST remain mutable locals:\n{wgsl}"
    );
}

#[test]
fn bitcast_through_select_and_single_use_chained_bitcasts_preserve_nan_negzero_intmin() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_f: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(4) var<storage, read_write> out_f: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let a = in_u[idx];
    let b = in_u[idx + 1u];
    let f = in_f[idx];
    let cond = (idx & 1u) != 0u;

    // 1. Bitcast-through-Select: eliminates all 3 bitcasts (100% bit-exact on NaN payloads & -0.0!).
    let sel_both = bitcast<u32>(select(bitcast<f32>(a), bitcast<f32>(b), cond));

    // 2. Bitcast-through-Select with safe 0.0 literal arm -> `select(0u, a, cond)`.
    let sel_lit = bitcast<u32>(select(0.0, bitcast<f32>(a), cond));

    // 3. Single-use chained bitcast `bitcast<i32>(bitcast<u32>(f))` -> `bitcast<i32>(f)`.
    let chained_single = bitcast<i32>(bitcast<u32>(f));

    // 4. Shared intermediate bitcast `bitcast<f32>(a)` used twice -> stays CSE'd!
    let shared_f = bitcast<f32>(a);
    let shared_i = bitcast<i32>(shared_f);

    // 5. Adversarial NaN payload (0x7fc01234u) and -0.0 (0x80000000u) passed through runtime select:
    //    must remain valid WGSL without triggering Tint const-eval rejection!
    let nan_sel = bitcast<u32>(select(bitcast<f32>(0x7fc01234u ^ a), bitcast<f32>(0x80000000u | b), cond));

    out_u[idx] = sel_both ^ sel_lit ^ nan_sel;
    out_i[idx] = chained_single + shared_i;
    out_f[idx] = shared_f;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert!(
        stats.bitcasts_cancelled >= 4,
        "expected bitcast-through-select + single-use chained bitcasts cancelled, got {stats:?}\nWGSL:\n{wgsl}"
    );
    // Only 3 bitcasts should survive: `bitcast<i32>(f)`, `bitcast<f32>(a)`, and `bitcast<i32>(shared_f)`.
    let bc_count = wgsl.matches("bitcast<").count();
    assert_eq!(
        bc_count, 3,
        "expected exactly 3 surviving bitcasts (got {bc_count}):\n{wgsl}"
    );
    assert!(
        !wgsl.contains("bitcast<i32>(bitcast<u32>"),
        "single-use `bitcast<i32>(bitcast<u32>(f))` must collapse to `bitcast<i32>(f)`:\n{wgsl}"
    );
}

#[test]
fn boolean_select_exec_mask_and_associative_int_identities_never_break_floats_or_intmin() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read> in_f: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_i: array<i32>;
@group(0) @binding(5) var<storage, read_write> out_f: array<f32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let u = in_u[idx];
    let s = in_i[idx];
    let f = in_f[idx];
    let c = (u & 2u) != 0u;

    // 1. Boolean algebraic identities & bool select identities.
    let b1 = (c && true) || false;
    let b2 = select(false, true, b1);
    let b3 = (b2 == true) && (b2 != false);

    // 2. RDNA2 exec_mask / vcc pattern: `(select(0u, 1u, c) & 1u) != 0u` -> `c`.
    let exec_bit = select(0u, 1u, b3) & 1u;
    let exec_nz = exec_bit != 0u;
    let exec_z = (select(0u, 1u, c) & 1u) == 0u;

    // 3. Associative wrapping u32/i32 constant reassociation (including INT_MIN wrapping!).
    let u_assoc = (((u + 4u) + 8u) - 2u) & 0xffu & 0x0fu;
    let i_assoc = ((s + 2147483647i) + 1i) - 0i; // wraps to `s + (-2147483648i)` (INT_MIN!)

    // 4. NEGATIVE FLOAT GUARDS: MUST NEVER fold `f + 0.0`, `f * 0.0`, or reassociate `(f + 1.0) + 2.0`!
    let f_negzero_guard = (f + 0.0) + (f * 0.0);
    let f_assoc_guard = (f + 1.0) + 2.0;

    out_u[idx] = select(0u, u_assoc, exec_nz) + select(0u, 1u, exec_z);
    out_i[idx] = i_assoc;
    out_f[idx] = f_negzero_guard + f_assoc_guard;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    let wgsl = validate_and_emit_wgsl(&module);

    assert!(
        stats.identities_simplified >= 10,
        "expected >= 10 boolean/select/associative identities simplified, got {stats:?}\nWGSL:\n{wgsl}"
    );
    // Associative u32 merges `((u + 4u) + 8u) - 2u` -> `u + 10u` and `& 0xffu & 0x0fu` -> `& 15u`.
    assert!(wgsl.contains("+ 10u"), "expected `+ 10u` in:\n{wgsl}");
    assert!(wgsl.contains("& 15u"), "expected `& 15u` in:\n{wgsl}");
    // Exec-mask redundant `& 1u` and `!= 0u` over `select(0u, 1u, c)` must vanish.
    assert!(
        !wgsl.contains("& 1u"),
        "redundant `& 1u` on `select(0u, 1u, ...)` must be eliminated:\n{wgsl}"
    );
    // Float negative guards MUST survive verbatim!
    assert!(
        wgsl.contains("+ 0f") && wgsl.contains("* 0f"),
        "float `+ 0.0` and `* 0.0` must NEVER be folded:\n{wgsl}"
    );
    assert!(
        wgsl.contains("+ 1f") && wgsl.contains("+ 2f"),
        "float `(f + 1.0) + 2.0` must NEVER be reassociated:\n{wgsl}"
    );
}

#[test]
fn compact_wgsl_temp_names_is_collision_free_comment_and_literal_safe_and_naga_valid() {
    let raw = r#"// keep _e100000 and _e200000 in line comment verbatim
/* nested /* _e100000 */ block comment */
struct S {
    _e100000: u32,
}
@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var _a: u32 = 1u;
    var s: S;
    s._e100000 = gid.x;
    let _e100000 = (s._e100000 + 1u);
    let _e200000 = (_e100000 + _e100000 + _a);
    let lit_check = f32(1e5f) + f32(0x10u);
    out_u[gid.x] = (_e200000 + u32(lit_check));
}
"#;
    let compacted = compact_wgsl_temp_names(raw);
    assert!(
        compacted.len() < raw.len(),
        "expected temp compaction to shrink WGSL ({} -> {}):\n{compacted}",
        raw.len(),
        compacted.len()
    );
    // Determinism.
    assert_eq!(compacted, compact_wgsl_temp_names(raw));
    // Comments, numeric literals, struct member `_e100000`, and colliding user local `_a` preserved!
    assert!(compacted.contains("// keep _e100000 and _e200000 in line comment verbatim"));
    assert!(compacted.contains("/* nested /* _e100000 */ block comment */"));
    assert!(compacted.contains("_e100000: u32,"));
    assert!(compacted.contains("s._e100000 = gid.x;"));
    assert!(compacted.contains("var _a: u32 = 1u;"));
    assert!(compacted.contains("1e5f") && compacted.contains("0x10u"));
    // `_e200000` (pure temp) must be compacted without colliding with `var _a`, while `_e100000`
    // (also used as a struct field name) is safely left unrenamed so struct access stays valid.
    assert!(!compacted.contains("let _a ="));
    assert!(!compacted.contains("let _e200000 ="));

    // Must parse and validate cleanly under Naga!
    let _ = parse_wgsl(&compacted);
}

#[test]
fn end_to_end_rdna2_compute_shader_eliminates_dead_stores_and_shrinks_wgsl() {
    // Synthetic RDNA2 compute shader with:
    //  - 40 overwritten dead VGPR/SGPR/SCC computations
    //  - Live branch (`s_cbranch_scc0`) + buffer store
    let mut words = Vec::new();
    for k in 1u8..=20 {
        words.push(enc_sop2(0x00, 2, 0, 128 + k)); // s_add_u32 s2, s0, k (sets s2 + scc — overwritten!)
        words.push(enc_vop1(0x01, 1, 2));          // v_mov_b32 v1, s2 (overwritten!)
        words.push(enc_vop2(0x1B, 1, 128 + 15, 1)); // v_and_b32 v1, 15, v1 (overwritten!)
    }
    // Live comparison & store:
    words.push(enc_vopc(0x01, 240, 0));            // v_cmp_lt_f32 vcc, 0.5, v0
    words.push(enc_sop1(0x3C, 3, 106));            // s_and_saveexec_b32 s3, vcc_lo
    words.push(enc_vop1(0x01, 4, 242));            // v_mov_b32 v4, 1.0
    words.extend_from_slice(&enc_mubuf(0x1C, 0, 4, 0, 2)); // buffer_store_dword v4, v0, s[8:11]
    words.push(enc_sopp(0x01, 0));                 // s_endpgm

    let bytes = words_to_bytes(&words);
    let out1 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("compute shader must translate cleanly");
    let out2 = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("second translation must succeed");

    assert!(out1.naga_validated);
    assert_eq!(out1.unsupported_op_count, 0);
    assert_eq!(out1.wgsl, out2.wgsl, "translation must be deterministic");
    assert_eq!(out1.ir_opt, out2.ir_opt, "IrOptStats must be deterministic");
    assert!(
        out1.ir_opt.dead_stores_eliminated >= 20,
        "expected >= 20 dead overwritten stores eliminated, got {:?}\nWGSL:\n{}",
        out1.ir_opt,
        out1.wgsl
    );
    assert!(
        out1.wgsl.len() < 900,
        "dead-store-eliminated compute shader should be tiny (<900 bytes, got {}):\n{}",
        out1.wgsl.len(),
        out1.wgsl
    );
    let _ = parse_wgsl(&out1.wgsl);

    // Sanity check `IrOptStats` helper methods include `dead_stores_eliminated`.
    let mut s = IrOptStats::default();
    assert!(s.is_zero());
    s.dead_stores_eliminated = 7;
    assert!(!s.is_zero());
    assert_eq!(s.total_changes(), 7);
    let mut merged = IrOptStats::default();
    merged.merge_from(s);
    assert_eq!(merged.dead_stores_eliminated, 7);
}
