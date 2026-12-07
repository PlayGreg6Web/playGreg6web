//! Unit tests for multi-def reaching-definitions SSA promotion & baked-SSA forwarding
//! (`ssa_promote`).
//!
//! Every test validates the resulting `naga::Module` with:
//! 1. `validate_module_expression_scopes` (strict WGSL lexical scope dominance),
//! 2. `naga::valid::Validator`,
//! 3. `naga::back::wgsl::write_string`, and
//! 4. `naga::front::wgsl::parse_str` + re-validation of the emitted WGSL.

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    AddressSpace, Block, EntryPoint, Expression, Function, GlobalVariable, Handle, Literal,
    LocalVariable, Module, Range, ResourceBinding, Scalar, ShaderStage, Span, Statement,
    StorageAccess, SwitchCase, SwitchValue, Type, TypeInner,
};

use super::dead_locals::prune_dead_locals;
use super::dead_stores::eliminate_dead_stores;
use super::ssa_promote::promote_reaching_local_defs;
use super::{IrOptStats, ModuleContext, validate_module_expression_scopes};

fn validate_and_emit(module: &Module) -> String {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}"));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, WriterFlags::empty()).expect("WGSL emit");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL re-parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("WGSL re-validation failed: {e:?}\n{wgsl}"));
    wgsl
}

fn run_on_entry_point(module: &mut Module) -> usize {
    let func_ret_types: Vec<Option<Handle<Type>>> = module
        .functions
        .iter()
        .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
        .collect();
    let pure_const_helpers = vec![false; module.functions.len()];
    let func_has_barrier_or_uniform_op = vec![false; module.functions.len()];
    let u32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::U32))
        .map(|(h, _)| h);
    let f32_ty = module
        .types
        .iter()
        .find(|(_, t)| t.inner == TypeInner::Scalar(Scalar::F32))
        .map(|(h, _)| h);
    let ctx = ModuleContext {
        types: &module.types,
        constants: &module.constants,
        overrides: &module.overrides,
        global_variables: &module.global_variables,
        func_ret_types: &func_ret_types,
        pure_const_helpers: &pure_const_helpers,
        func_has_barrier_or_uniform_op: &func_has_barrier_or_uniform_op,
        u32_ty,
        f32_ty,
    };
    promote_reaching_local_defs(&ctx, &mut module.entry_points[0].function)
}

fn run_wgsl(src: &str) -> (usize, String, Module) {
    let mut module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("parse failed:\n{}", e.emit_to_string(src)));
    validate_and_emit(&module);
    let promoted = run_on_entry_point(&mut module);
    let wgsl = validate_and_emit(&module);
    (promoted, wgsl, module)
}

fn count_loads_of_local(func: &Function, local_name: &str) -> usize {
    let Some((target_lv, _)) = func
        .local_variables
        .iter()
        .find(|(_, lv)| lv.name.as_deref() == Some(local_name))
    else {
        return 0;
    };
    let mut count = 0usize;
    fn walk(block: &Block, func: &Function, target_lv: Handle<LocalVariable>, count: &mut usize) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Expression::Load { pointer } = func.expressions[h]
                            && matches!(func.expressions[pointer], Expression::LocalVariable(lv) if lv == target_lv)
                        {
                            *count += 1;
                        }
                    }
                }
                Statement::Block(b) => walk(b, func, target_lv, count),
                Statement::If { accept, reject, .. } => {
                    walk(accept, func, target_lv, count);
                    walk(reject, func, target_lv, count);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk(&c.body, func, target_lv, count);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    walk(body, func, target_lv, count);
                    walk(continuing, func, target_lv, count);
                }
                _ => {}
            }
        }
    }
    walk(&func.body, func, target_lv, &mut count);
    count
}

const COMPUTE_HDR: &str = "@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;\n\
@compute @workgroup_size(1)\n\
fn main(@builtin(local_invocation_index) i: u32) {\n";

fn compute(body: &str) -> String {
    format!("{COMPUTE_HDR}{body}}}\n")
}

#[test]
fn multi_def_straight_line_and_nested_branches() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var x: u32 = 0u;
    x = buf[0] + 1u;
    buf[1] = x;
    if (i > 1u) {
        buf[2] = x;
        x = buf[3] + 2u;
        buf[4] = x;
    } else {
        buf[5] = x;
    }
    buf[6] = x;
    x = buf[7] + 3u;
    buf[0] = x;
",
    ));
    // Forwarded loads: buf[1]=x, buf[2]=x, buf[4]=x, buf[5]=x, buf[0]=x (5 loads).
    // Preserved load: buf[6]=x (modified in `if` arm -> ambiguous at join).
    assert_eq!(promoted, 5, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        1,
        "only the post-if join load should remain\n{wgsl}"
    );
}

#[test]
fn untouched_local_survives_if_and_switch_while_modified_local_invalidates() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var untouched: u32 = 0u;
    var modified: u32 = 0u;
    untouched = buf[0] + i;
    modified = buf[1] + i;
    if (i > 0u) {
        buf[2] = untouched;
        modified = buf[3];
    }
    switch (i) {
        case 0u: { buf[4] = untouched; }
        default: { buf[5] = untouched; }
    }
    buf[6] = untouched;
    buf[7] = modified;
",
    ));
    // All 4 loads of `untouched` are forwarded; `modified` post-if load stays.
    assert_eq!(promoted, 4, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "untouched"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "modified"),
        1,
        "{wgsl}"
    );
}

#[test]
fn if_with_terminating_arm_propagates_outer_def_but_not_inner_scoped_def() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    let outer_v = buf[0] + i;
    var x: u32 = 0u;
    var y: u32 = 0u;
    if (i > 0u) {
        let inner_v = buf[1] + 5u;
        x = outer_v;
        y = inner_v;
    } else {
        return;
    }
    buf[2] = x;
    buf[3] = y;
",
    ));
    // `x` holds `outer_v` (in scope after `if`) -> forwarded!
    // `y` holds `inner_v` (emitted inside `if`, popped on exit) -> MUST NOT forward!
    assert_eq!(promoted, 1, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "y"),
        1,
        "{wgsl}"
    );
}

#[test]
fn oneshot_breakable_loop_forwards_entry_defs_without_preflushing() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var x: u32 = 0u;
    x = buf[0] + i;
    loop {
        buf[1] = x;
        if (i > 2u) {
            x = buf[2] + 9u;
            buf[3] = x;
            break;
        }
        buf[4] = x;
        break;
    }
    buf[5] = x;
",
    ));
    // Inside one-shot loop:
    // - buf[1] = x -> forwarded to `buf[0] + i` (entry value NOT pre-flushed!)
    // - buf[3] = x -> forwarded to `buf[2] + 9u`
    // - buf[4] = x -> forwarded to `buf[0] + i` (accept arm terminated with `break`)
    // After one-shot loop:
    // - buf[5] = x -> NOT forwarded (`x` was written inside the loop body!)
    assert_eq!(promoted, 3, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        1,
        "{wgsl}"
    );
}

#[test]
fn loop_with_direct_continue_is_not_treated_as_oneshot() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var x: u32 = 1u;
    var n: u32 = 0u;
    loop {
        buf[0] = x;
        if (n < 2u) {
            x = buf[1] + 5u;
            n = n + 1u;
            continue;
        }
        break;
    }
    buf[2] = x;
",
    ));
    // `x` is written before `continue`, so `buf[0] = x` observes back-edge values and MUST NOT be
    // forwarded to `1u` (both loads of `x` survive). Meanwhile `n = n + 1u` safely reuses the
    // intra-iteration load `n` from `if (n < 2u)` (1 load-to-load forward).
    assert_eq!(promoted, 1, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        2,
        "{wgsl}"
    );
}

#[test]
fn real_loop_forwards_invariants_and_intra_iteration_defs_but_not_carried_vars() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var acc: u32 = 1u;
    var inv: u32 = 0u;
    inv = buf[0] + i;
    loop {
        buf[1] = acc;
        buf[2] = inv;
        acc = acc + 2u;
        buf[3] = acc;
        if (acc >= 10u) { break; }
        continuing {
            buf[4] = inv;
        }
    }
    buf[5] = acc;
    buf[6] = inv;
",
    ));
    // Forwarded:
    // - `inv` in body (`buf[2]`), `continuing` (`buf[4]`), and after loop (`buf[6]`) -> 3 loads.
    // - `acc`: `acc = acc + 2u` reuses the already-loaded `acc` from `buf[1] = acc` (load-to-load!),
    //   and `buf[3] = acc` forwards to `acc + 2u` -> 2 loads; `if (acc >= 10u)` forwards -> 1 load.
    // Preserved:
    // - `buf[1] = acc` (first load of loop-carried `acc` in body -> 1 load).
    // - `buf[5] = acc` (post-loop load of loop-modified `acc` -> 1 load).
    assert_eq!(promoted, 6, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "inv"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "acc"),
        2,
        "{wgsl}"
    );
}

#[test]
fn baked_texture_sample_and_derivative_forwarded_into_divergent_branch_once() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var c: vec4<f32>;
    var d: f32;
    var out: vec4<f32>;
    out = vec4<f32>(0.0);
    c = textureSample(t, s, uv);
    d = dpdx(uv.x);
    if (uv.x > 0.5) {
        out = c * d;
    }
    c = c + vec4<f32>(d);
    return out + c;
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    // Multi-def `c` (2 stores, 3 loads) + `d` (1 store, 2 loads) + `out` (read in return not
    // forwarded because modified in `if`): 5 loads forwarded!
    assert_eq!(promoted, 5, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "c"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "d"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        wgsl.matches("textureSample(").count(),
        1,
        "textureSample must be baked once, never duplicated\n{wgsl}"
    );
    assert_eq!(
        wgsl.matches("dpdx(").count(),
        1,
        "dpdx must be baked once, never duplicated\n{wgsl}"
    );
}

#[test]
fn baked_texture_load_forwarded_across_storage_writes() {
    let src = "@group(0) @binding(0) var tex: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> buf: array<vec4<u32>, 4>;
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var px: vec4<u32>;
    px = textureLoad(tex, vec2<i32>(i32(i), 0), 0);
    buf[0] = vec4<u32>(99u);
    if (i == 0u) {
        buf[1] = px;
    }
    buf[2] = px + vec4<u32>(1u);
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    assert_eq!(promoted, 2, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "px"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        wgsl.matches("textureLoad(").count(),
        1,
        "textureLoad must be baked once\n{wgsl}"
    );
}

#[test]
fn baked_call_result_forwarded_across_subsequent_calls_without_reexecuting() {
    let src = "@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;
fn bump() -> u32 {
    buf[0] = buf[0] + 1u;
    return buf[0];
}
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var x: u32 = 0u;
    x = bump();
    let second = bump();
    if (i == 0u) {
        buf[1] = x;
    }
    buf[2] = x + second;
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    assert_eq!(promoted, 2, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        0,
        "{wgsl}"
    );
    // `bump()` appears once in `fn bump()` signature + 2 call sites = 3 occurrences total.
    assert_eq!(
        wgsl.matches("bump()").count(),
        3,
        "bump() must not be re-invoked\n{wgsl}"
    );
}

#[test]
fn baked_atomic_workgroup_uniform_load_and_array_length_forwarded_across_top_level_barrier() {
    let src = "var<workgroup> wg_val: u32;
@group(0) @binding(0) var<storage, read_write> atom: atomic<u32>;
@group(0) @binding(1) var<storage, read_write> buf: array<u32>;
@compute @workgroup_size(4)
fn main(@builtin(local_invocation_index) i: u32) {
    var a: u32;
    var w: u32;
    var n: u32;
    a = atomicAdd(&atom, 1u);
    w = workgroupUniformLoad(&wg_val);
    n = arrayLength(&buf);
    workgroupBarrier();
    if (i == 0u) {
        buf[0] = a + w + n;
    }
    buf[1] = a + n;
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    assert_eq!(promoted, 5, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "a"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "w"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "n"),
        0,
        "{wgsl}"
    );
    assert_eq!(wgsl.matches("atomicAdd(").count(), 1, "{wgsl}");
    assert_eq!(wgsl.matches("workgroupUniformLoad(").count(), 1, "{wgsl}");
}

#[test]
fn baked_storage_and_local_loads_preserve_old_value_across_mutation_even_at_refcount_one() {
    // Verify that even AFTER `eliminate_dead_stores` + `prune_dead_locals` drop `var x` and its
    // store (leaving ref_count == 1 on the forwarded `Load`), Naga's WGSL backend STILL bakes the
    // original `buf[0]` and `y` loads into immutable `let`s BEFORE the intervening mutations!
    let src = compute(
        "    var x: u32 = 0u;
    var y: u32 = 1u;
    if (i > 0u) {
        y = buf[3];
    }
    x = buf[0];
    buf[0] = 7u;
    buf[1] = x;

    x = y;
    if (i > 1u) {
        y = 99u;
    }
    buf[2] = x;
    buf[4] = y;
",
    );
    let mut module = naga::front::wgsl::parse_str(&src).expect("parse");
    let promoted = run_on_entry_point(&mut module);
    // Forwarded: `buf[1] = x`, `buf[2] = x` (`y` is conditionally overwritten so `buf[4] = y` stays).
    assert_eq!(promoted, 2);

    let mut stats = IrOptStats::default();
    eliminate_dead_stores(&mut module.entry_points[0].function, &mut stats);
    prune_dead_locals(&mut module.entry_points[0].function, &mut stats);
    let wgsl = validate_and_emit(&module);

    assert!(!wgsl.contains("var x"), "x should be fully eliminated\n{wgsl}");
    let load_buf0_pos = wgsl
        .find("= buf[0];")
        .unwrap_or_else(|| panic!("expected baked `let ... = buf[0];`\n{wgsl}"));
    let store_buf0_pos = wgsl
        .find("buf[0] = 7u;")
        .unwrap_or_else(|| panic!("expected `buf[0] = 7u;`\n{wgsl}"));
    assert!(
        load_buf0_pos < store_buf0_pos,
        "buf[0] load must be baked BEFORE `buf[0] = 7u;`\n{wgsl}"
    );

    let load_y_pos = wgsl
        .find("= y;")
        .unwrap_or_else(|| panic!("expected baked `let ... = y;`\n{wgsl}"));
    let store_y_pos = wgsl
        .find("y = 99u;")
        .unwrap_or_else(|| panic!("expected `y = 99u;`\n{wgsl}"));
    assert!(
        load_y_pos < store_y_pos,
        "y load must be baked BEFORE `y = 99u;`\n{wgsl}"
    );
}

#[test]
fn nested_control_barrier_blocks_same_depth_but_allows_outer_depth_and_literals() {
    let src = "var<workgroup> lds: array<u32, 64>;
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
    var outer_x: u32 = 0u;
    var inner_x: u32 = 0u;
    var lit_x: u32 = 0u;
    outer_x = buf[1] + i;
    if (buf[0] != 0u) {
        inner_x = buf[2] + i;
        lit_x = 42u;
        lds[i & 63u] = outer_x + inner_x + lit_x;
        workgroupBarrier();
        buf[3] = outer_x;
        buf[4] = inner_x;
        buf[5] = lit_x;
    }
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    // Before barrier: outer_x, inner_x, lit_x all forwarded (3).
    // After barrier at cf_depth == 1:
    // - outer_x (expr_depth == 0 < 1) -> forwarded! (4)
    // - inner_x (expr_depth == 1 == cf_depth) -> BLOCKED!
    // - lit_x (pre-emitted literal) -> forwarded! (5)
    assert_eq!(promoted, 5, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "outer_x"),
        0,
        "{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "inner_x"),
        1,
        "same-depth binding must not cross nested ControlBarrier\n{wgsl}"
    );
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "lit_x"),
        0,
        "{wgsl}"
    );
}

#[test]
fn escaped_and_sub_accessed_locals_are_never_forwarded() {
    let src = "@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;
fn mutate_ptr(p: ptr<function, u32>) {
    *p = *p + 10u;
}
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var esc: u32 = 1u;
    esc = buf[0];
    mutate_ptr(&esc);
    buf[1] = esc;

    var vec_sub: vec2<u32> = vec2<u32>(i, i);
    vec_sub.y = 9u;
    buf[2] = vec_sub.x + vec_sub.y;
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    assert_eq!(promoted, 0, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "esc"),
        1,
        "{wgsl}"
    );
}

#[test]
fn switch_multi_selector_empty_fallthrough_forwards_but_mutating_fallthrough_invalidates() {
    // Part A: WGSL multi-selector `case 0u, 1u:` lowers to an empty `fall_through: true` case.
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    var x: u32 = 0u;
    x = buf[0] + i;
    switch (i) {
        case 0u, 1u: { buf[1] = x; }
        default: { buf[2] = x; }
    }
",
    ));
    assert_eq!(promoted, 2, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        0,
        "{wgsl}"
    );

    // Part B: Hand-crafted Naga IR with a non-empty `fall_through: true` case mutating `x` but not `y`.
    let mut m = Module::default();
    let u32_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let arr_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: u32_ty,
                size: naga::ArraySize::Constant(std::num::NonZeroU32::new(4).unwrap()),
                stride: 4,
            },
        },
        Span::UNDEFINED,
    );
    let buf_g = m.global_variables.append(
        GlobalVariable {
            name: Some("buf".into()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: 0,
                binding: 0,
            }),
            ty: arr_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    let mut f = Function {
        name: Some("main".into()),
        ..Function::default()
    };
    let lit1 = f
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let lit2 = f
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
    let lit9 = f
        .expressions
        .append(Expression::Literal(Literal::U32(9)), Span::UNDEFINED);
    let lv_x = f.local_variables.append(
        LocalVariable {
            name: Some("x".into()),
            ty: u32_ty,
            init: Some(lit1),
        },
        Span::UNDEFINED,
    );
    let lv_y = f.local_variables.append(
        LocalVariable {
            name: Some("y".into()),
            ty: u32_ty,
            init: Some(lit2),
        },
        Span::UNDEFINED,
    );
    let ptr_buf = f
        .expressions
        .append(Expression::GlobalVariable(buf_g), Span::UNDEFINED);
    let p0 = f.expressions.append(
        Expression::AccessIndex {
            base: ptr_buf,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let p1 = f.expressions.append(
        Expression::AccessIndex {
            base: ptr_buf,
            index: 1,
        },
        Span::UNDEFINED,
    );
    let p2 = f.expressions.append(
        Expression::AccessIndex {
            base: ptr_buf,
            index: 2,
        },
        Span::UNDEFINED,
    );
    let sel = f
        .expressions
        .append(Expression::Load { pointer: p0 }, Span::UNDEFINED);
    let ptr_x = f
        .expressions
        .append(Expression::LocalVariable(lv_x), Span::UNDEFINED);
    let ptr_y = f
        .expressions
        .append(Expression::LocalVariable(lv_y), Span::UNDEFINED);
    let load_x = f
        .expressions
        .append(Expression::Load { pointer: ptr_x }, Span::UNDEFINED);
    let load_y = f
        .expressions
        .append(Expression::Load { pointer: ptr_y }, Span::UNDEFINED);

    f.body.push(
        Statement::Emit(Range::new_from_bounds(p0, sel)),
        Span::UNDEFINED,
    );

    let mut case0_body = Block::new();
    case0_body.push(
        Statement::Store {
            pointer: ptr_x,
            value: lit9,
        },
        Span::UNDEFINED,
    );

    let mut def_body = Block::new();
    def_body.push(
        Statement::Emit(Range::new_from_bounds(load_x, load_y)),
        Span::UNDEFINED,
    );
    def_body.push(
        Statement::Store {
            pointer: p1,
            value: load_x,
        },
        Span::UNDEFINED,
    );
    def_body.push(
        Statement::Store {
            pointer: p2,
            value: load_y,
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

    m.entry_points.push(EntryPoint {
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

    // Note: WGSL syntax itself does not allow non-empty switch fallthrough, so Naga's validator
    // accepts IR fallthrough while WGSL emission rejects non-empty fallthrough; check scope +
    // Naga Validator + exact load counts directly here!
    validate_module_expression_scopes(&m).expect("scopes valid before");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&m)
        .expect("naga valid before");
    let promoted_ft = run_on_entry_point(&mut m);
    validate_module_expression_scopes(&m).expect("scopes valid after");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&m)
        .expect("naga valid after");
    // `y` (untouched by case 0) IS forwarded; `x` (mutated by fallthrough case 0) MUST NOT forward!
    assert_eq!(promoted_ft, 1);
    assert_eq!(count_loads_of_local(&m.entry_points[0].function, "x"), 1);
    assert_eq!(count_loads_of_local(&m.entry_points[0].function, "y"), 0);
}

#[test]
fn wgsl_const_eval_guards_block_unsafe_literals_and_allow_safe_ones() {
    let src = "@group(0) @binding(0) var<storage, read_write> ubuf: array<u32, 8>;
@group(0) @binding(1) var<storage, read_write> fbuf: array<f32, 4>;
@group(0) @binding(2) var<storage, read_write> ibuf: array<i32, 4>;
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) i: u32) {
    var d_zero: u32 = 0u;
    var sh_oob: u32 = 32u;
    var nan_bits: u32 = 0x7fc00000u;
    var neg_zero_bits: u32 = 0x80000000u;
    var min_i: i32 = -2147483647i - 1i;
    var d_ok: u32 = 4u;
    var sh_ok: u32 = 3u;
    var one_bits: u32 = 0x3f800000u;

    ubuf[0] = i / d_zero;
    ubuf[1] = i << sh_oob;
    fbuf[0] = bitcast<f32>(nan_bits);
    fbuf[1] = bitcast<f32>(neg_zero_bits);
    ibuf[0] = -min_i;

    ubuf[2] = i / d_ok;
    ubuf[3] = i << sh_ok;
    fbuf[2] = bitcast<f32>(one_bits);
}
";
    let (promoted, wgsl, module) = run_wgsl(src);
    // Only the 3 safe literals (`d_ok`, `sh_ok`, `one_bits`) are forwarded; all 5 unsafe ones are
    // blocked so Tint/Naga const-eval never rejects the emitted WGSL!
    assert_eq!(promoted, 3, "{wgsl}");
    let f = &module.entry_points[0].function;
    assert_eq!(count_loads_of_local(f, "d_zero"), 1, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "sh_oob"), 1, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "nan_bits"), 1, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "neg_zero_bits"), 1, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "min_i"), 1, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "d_ok"), 0, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "sh_ok"), 0, "{wgsl}");
    assert_eq!(count_loads_of_local(f, "one_bits"), 0, "{wgsl}");
}

#[test]
fn topological_arena_order_guard_rejects_higher_index_target() {
    // Construct valid Naga IR where `LocalVariable.init` is a pre-emitted Literal appended AFTER
    // the `Load` expression handle (`init.index() > load.index()`). Forwarding would violate Naga's
    // arena topological ordering invariant for consumers of `load`.
    let mut m = Module::default();
    let u32_ty = m.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let buf_g = m.global_variables.append(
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
    let lv_x = f.local_variables.append(
        LocalVariable {
            name: Some("x".into()),
            ty: u32_ty,
            init: None,
        },
        Span::UNDEFINED,
    );
    let ptr_x = f
        .expressions
        .append(Expression::LocalVariable(lv_x), Span::UNDEFINED);
    let load_x = f
        .expressions
        .append(Expression::Load { pointer: ptr_x }, Span::UNDEFINED);
    let ptr_buf = f
        .expressions
        .append(Expression::GlobalVariable(buf_g), Span::UNDEFINED);
    // Append the init literal AFTER `load_x` so `late_lit.index() > load_x.index()`.
    let late_lit = f
        .expressions
        .append(Expression::Literal(Literal::U32(7)), Span::UNDEFINED);
    assert!(late_lit.index() > load_x.index());
    f.local_variables[lv_x].init = Some(late_lit);

    f.body.push(
        Statement::Emit(Range::new_from_bounds(load_x, load_x)),
        Span::UNDEFINED,
    );
    f.body.push(
        Statement::Store {
            pointer: ptr_buf,
            value: load_x,
        },
        Span::UNDEFINED,
    );

    m.entry_points.push(EntryPoint {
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

    validate_and_emit(&m);
    let promoted = run_on_entry_point(&mut m);
    let wgsl = validate_and_emit(&m);
    assert_eq!(promoted, 0, "{wgsl}");
    assert_eq!(count_loads_of_local(&m.entry_points[0].function, "x"), 1);
}

#[test]
fn identical_outer_scope_value_on_both_if_arms_survives_join() {
    let (promoted, wgsl, module) = run_wgsl(&compute(
        "    let v = buf[0] + i;
    var x: u32 = 0u;
    if (i > 0u) {
        x = v;
    } else {
        x = v;
    }
    buf[1] = x;
",
    ));
    assert_eq!(promoted, 1, "{wgsl}");
    assert_eq!(
        count_loads_of_local(&module.entry_points[0].function, "x"),
        0,
        "{wgsl}"
    );
}

#[test]
fn multi_def_var_fully_eliminated_after_dse_and_prune() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var acc: vec4<f32> = vec4<f32>(0.0);
    acc = textureSample(t, s, uv);
    acc = acc * 2.0 + vec4<f32>(1.0);
    return acc;
}
";
    let mut module = naga::front::wgsl::parse_str(src).expect("parse");
    let promoted = run_on_entry_point(&mut module);
    assert_eq!(promoted, 2);

    let mut stats = IrOptStats::default();
    eliminate_dead_stores(&mut module.entry_points[0].function, &mut stats);
    prune_dead_locals(&mut module.entry_points[0].function, &mut stats);
    let wgsl = validate_and_emit(&module);

    assert!(
        module.entry_points[0].function.local_variables.is_empty(),
        "multi-def local `acc` should be completely pruned\n{wgsl}"
    );
    assert!(!wgsl.contains("var acc"), "{wgsl}");
    assert_eq!(wgsl.matches("textureSample(").count(), 1, "{wgsl}");
}
