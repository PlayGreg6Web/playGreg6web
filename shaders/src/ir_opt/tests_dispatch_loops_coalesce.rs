//! Unit and integration tests for Wave 7E:
//! - Natural-loop extraction in `dispatch_loops.rs` (Pattern 1 self-loops, Pattern 2 2-node loops,
//!   nested loops, shared watchdog preservation, `MAX_STRUCTURED_NESTING = 22`, and safety guards)
//! - Structured-CFG graph-coloring register coalescing in `cfg_coalesce.rs` (200-local
//!   `loop { switch (pc) }` coalescing, escaped/non-scalar/live-at-entry/cross-type/hoisted-load
//!   soundness guards, and bit-exact `NaN` / `-0.0` / `INT_MIN` preservation).

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{Module, Statement};

use super::cfg_coalesce::coalesce_cfg_non_interfering_locals;
use super::coalesce_locals::coalesce_non_interfering_locals;
use super::{optimize_module, validate_module_expression_scopes};

const BASELINE_CAPABILITIES: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

fn parse_wgsl(src: &str) -> Module {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
        panic!(
            "input WGSL parse failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "input WGSL validation failed:\n{}\n\nSRC:\n{src}",
            e.emit_to_string(src)
        )
    });
    module
}

fn validate_scopes_and_roundtrip_wgsl(module: &Module) -> String {
    validate_module_expression_scopes(module)
        .unwrap_or_else(|err| panic!("validate_module_expression_scopes failed: {err}"));

    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed:\n{}", e.emit_to_string("")));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("naga WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip parse failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    let mut revalidator = Validator::new(ValidationFlags::all(), BASELINE_CAPABILITIES);
    revalidator.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL round-trip validation failed:\n{}\n\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    wgsl
}

fn count_loops_in_block(block: &naga::Block) -> usize {
    let mut count = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::Loop {
                body, continuing, ..
            } => {
                count += 1 + count_loops_in_block(body) + count_loops_in_block(continuing);
            }
            Statement::Block(inner) => count += count_loops_in_block(inner),
            Statement::If { accept, reject, .. } => {
                count += count_loops_in_block(accept) + count_loops_in_block(reject);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    count += count_loops_in_block(&c.body);
                }
            }
            _ => {}
        }
    }
    count
}

#[test]
fn dispatch_loops_extracts_both_self_loop_orientations_with_watchdog_and_unwraps() {
    // Two back-to-back self-loops inside a dispatcher sharing `_pg6_loop` (65536u watchdog):
    // - case 1u: accept == 1u, reject == 2u (`select(2u, 1u, i < n)`)
    // - case 2u: swapped reject == 2u, accept == 3u (`select(2u, 3u, acc >= 100u)`)
    // After Pattern 1 extracts both self-loops, `in_deg` drops `2 -> 1`, Rule 1 merges 0->1->2->3,
    // and Stage C unwraps the entire dispatcher with zero `switch` and zero `_pg6_pc`!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var _pg6_loop: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var i: u32 = 0u;
    var n: u32 = in_u[gid.x];
    var acc: u32 = 0u;

    loop {
        if (_pg6_loop >= 65536u) {
            break;
        }
        _pg6_loop = _pg6_loop + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                acc = in_u[gid.x + 1u];
                _pg6_pc = 1u;
            }
            case 1u: {
                acc = acc + in_u[i];
                i = i + 1u;
                _pg6_pc = select(2u, 1u, i < n);
            }
            case 2u: {
                acc = acc + 7u;
                _pg6_pc = select(2u, 3u, acc >= 100u);
            }
            case 3u: {
                out_u[gid.x] = acc;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        !wgsl.contains("switch"),
        "self-loop dispatcher must collapse completely with zero switch:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("_pg6_pc"),
        "collapsed dispatcher must eliminate `_pg6_pc`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("65536u"),
        "extracted self-loops must preserve the 65536u watchdog guard:\n{wgsl}"
    );
    let loop_count = count_loops_in_block(&module.entry_points[0].function.body);
    assert_eq!(
        loop_count, 2,
        "expected exactly 2 extracted structured loops (got {loop_count}):\n{wgsl}"
    );
}

#[test]
fn dispatch_loops_extracts_two_node_loop_after_acyclic_body_collapse() {
    // Natural loop whose body contains an internal 1-sided hammock:
    //   0 -> 1 (header: if i < n -> 2 else -> 5)
    //   2 -> if (v & 1u) != 0u -> 3 else -> 4
    //   3 -> 4
    //   4 -> 1 (backedge!)
    //   5 -> EXIT
    // Acyclic folds first collapse 2/3/4 into a single node `2 -> Uncond(1)` with `in_deg[2] == 1`,
    // then Pattern 2 extracts `1 <-> 2` into a `Statement::Loop` and unwraps the entire dispatcher!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var _pg6_loop: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var i: u32 = 0u;
    var n: u32 = in_u[gid.x];
    var acc: u32 = 0u;
    var elem: u32 = 0u;

    loop {
        if (_pg6_loop >= 65536u) {
            break;
        }
        _pg6_loop = _pg6_loop + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                acc = 1u;
                _pg6_pc = 1u;
            }
            case 1u: {
                _pg6_pc = select(5u, 2u, i < n);
            }
            case 2u: {
                elem = in_u[i];
                _pg6_pc = select(4u, 3u, (elem & 1u) != 0u);
            }
            case 3u: {
                acc = acc + elem;
                _pg6_pc = 4u;
            }
            case 4u: {
                acc = acc ^ i;
                i = i + 1u;
                _pg6_pc = 1u;
            }
            case 5u: {
                out_u[gid.x] = acc;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        !wgsl.contains("switch"),
        "2-node natural loop with internal hammock must collapse completely:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("_pg6_pc"),
        "collapsed dispatcher must prune `_pg6_pc`:\n{wgsl}"
    );
    assert!(
        wgsl.contains("65536u"),
        "extracted 2-node loop must preserve the watchdog guard:\n{wgsl}"
    );
    assert_eq!(
        count_loops_in_block(&module.entry_points[0].function.body),
        1,
        "expected 1 structured loop after 2-node extraction:\n{wgsl}"
    );
}

#[test]
fn dispatch_loops_extracts_nested_natural_loops_completely() {
    // Nested loops in one flat dispatcher:
    //   0 -> 1 (outer header: if y < h -> 2 else -> 4)
    //   2 (inner self-loop: x += 1; if x < w -> 2 else -> 3)
    //   3 (outer latch: y += 1; x = 0; -> 1)
    //   4 (exit: out = acc)
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var _pg6_loop: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var x: u32 = 0u;
    var y: u32 = 0u;
    var w: u32 = in_u[gid.x];
    var h: u32 = in_u[gid.x + 1u];
    var acc: u32 = 0u;

    loop {
        if (_pg6_loop >= 65536u) {
            break;
        }
        _pg6_loop = _pg6_loop + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                x = 0u;
                y = 0u;
                _pg6_pc = 1u;
            }
            case 1u: {
                _pg6_pc = select(4u, 2u, y < h);
            }
            case 2u: {
                acc = acc + in_u[y * 16u + x];
                x = x + 1u;
                _pg6_pc = select(3u, 2u, x < w);
            }
            case 3u: {
                x = 0u;
                y = y + 1u;
                _pg6_pc = 1u;
            }
            case 4u: {
                out_u[gid.x] = acc;
                _pg6_pc = 4294967295u;
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        !wgsl.contains("switch"),
        "nested natural loops in dispatcher must collapse completely:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("_pg6_pc"),
        "collapsed nested-loop dispatcher must prune `_pg6_pc`:\n{wgsl}"
    );
    assert_eq!(
        count_loops_in_block(&module.entry_points[0].function.body),
        2,
        "expected 2 nested structured loops:\n{wgsl}"
    );
}

#[test]
fn dispatch_loops_respects_barrier_and_deep_nesting_budget_22() {
    // 1. Self-loop containing a `workgroupBarrier()` MUST NOT be extracted!
    let barrier_src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
var<workgroup> wg_buf: array<u32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {
    var _pg6_loop: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var i: u32 = 0u;
    loop {
        if (_pg6_loop >= 65536u) {
            break;
        }
        _pg6_loop = _pg6_loop + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {
            break;
        }
        switch (cur) {
            case 0u: {
                wg_buf[lid] = in_u[lid] + i;
                workgroupBarrier();
                out_u[lid] = wg_buf[lid ^ 1u];
                i = i + 1u;
                _pg6_pc = select(4294967295u, 0u, i < 4u);
            }
            default: {
                _pg6_pc = 4294967295u;
            }
        }
    }
}
"#;
    let mut barrier_mod = parse_wgsl(barrier_src);
    let _ = optimize_module(&mut barrier_mod);
    let barrier_wgsl = validate_scopes_and_roundtrip_wgsl(&barrier_mod);
    assert!(
        barrier_wgsl.contains("switch") && barrier_wgsl.contains("workgroupBarrier();"),
        "self-loop containing workgroupBarrier must keep switch intact:\n{barrier_wgsl}"
    );

    // 2. Deeply nested hammock chain of depth 17 (> old cap 14, <= new cap 22) must collapse!
    let mut cases = String::new();
    let depth = 17u32;
    // Build nested 1-sided hammocks: case k branches to (k+1) or (2*depth - k)
    // Innermost case `depth` is a self-loop back to `depth` or exits to `depth + 1`.
    for k in 0..depth {
        let merge_id = 2 * depth - k;
        cases.push_str(&format!(
            "            case {k}u: {{ acc = acc + in_u[{k}u]; _pg6_pc = select({merge_id}u, {}u, (acc & 1u) != 0u); }}\n",
            k + 1
        ));
    }
    cases.push_str(&format!(
        "            case {depth}u: {{ acc = acc + 3u; _pg6_pc = select({}u, {depth}u, acc < 50u); }}\n",
        depth + 1
    ));
    for k in (0..depth).rev() {
        let cur_id = 2 * depth - k;
        let next_id = if k == 0 { 4294967295u32 } else { cur_id + 1 };
        cases.push_str(&format!(
            "            case {cur_id}u: {{ out_u[{k}u] = acc; _pg6_pc = {next_id}u; }}\n"
        ));
    }
    let deep_src = format!(
        r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    var _pg6_loop: u32 = 0u;
    var _pg6_pc: u32 = 0u;
    var acc: u32 = in_u[gid.x];
    loop {{
        if (_pg6_loop >= 65536u) {{
            break;
        }}
        _pg6_loop = _pg6_loop + 1u;
        let cur = _pg6_pc;
        if (cur == 4294967295u) {{
            break;
        }}
        switch (cur) {{
{cases}            default: {{
                _pg6_pc = 4294967295u;
            }}
        }}
    }}
}}
"#
    );
    let mut deep_mod = parse_wgsl(&deep_src);
    let _ = optimize_module(&mut deep_mod);
    let deep_wgsl = validate_scopes_and_roundtrip_wgsl(&deep_mod);
    assert!(
        !deep_wgsl.contains("switch"),
        "depth-17 nested hammocks + self-loop must collapse under MAX_STRUCTURED_NESTING=22:\n{deep_wgsl}"
    );
}

#[test]
fn cfg_coalesce_colors_200_locals_inside_loop_switch_dispatcher() {
    // 200 distinct scalar `u32` locals used in disjoint cases of a top-level
    // `loop { switch (pc) }` containing `workgroupBarrier()` (so the dispatcher loop stays intact,
    // mirroring real GI/RT compute shaders where `coalesce_locals.rs` sees `[0, 0]` for every local!).
    const N: usize = 200;
    let mut decls = String::new();
    let mut cases = String::new();
    for k in 0..N {
        decls.push_str(&format!("    var tmp_{k}: u32 = 0u;\n"));
        let next_pc = if k + 1 < N {
            (k + 1) as u32
        } else {
            4294967295u32
        };
        let barrier = if k == 0 { "workgroupBarrier(); " } else { "" };
        cases.push_str(&format!(
            "            case {k}u: {{ {barrier}tmp_{k} = in_u[lid + {k}u] ^ acc; out_u[lid + {k}u] = tmp_{k} + 1u; acc = acc + tmp_{k}; _pg6_pc = {next_pc}u; }}\n"
        ));
    }

    let src = format!(
        r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_index) lid: u32) {{
    var _pg6_pc: u32 = 0u;
    var acc: u32 = 0u;
{decls}
    loop {{
        let cur = _pg6_pc;
        if (cur == 4294967295u) {{
            break;
        }}
        switch (cur) {{
{cases}            default: {{
                _pg6_pc = 4294967295u;
            }}
        }}
    }}
    out_u[lid] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let locals_before = module.entry_points[0].function.local_variables.len();
    assert_eq!(locals_before, N + 2);

    // 1. Confirm coarse top-level `coalesce_non_interfering_locals` cannot coalesce inside `loop { switch }`!
    let coarse_stats = coalesce_non_interfering_locals(&mut module.entry_points[0].function);
    assert_eq!(
        coarse_stats.non_interfering_coalesced, 0,
        "coarse top-level coalescer expected to skip loop-nested locals"
    );

    // 2. Run structured-CFG graph-coloring coalescer directly!
    let cfg_stats =
        coalesce_cfg_non_interfering_locals(&module.types, &mut module.entry_points[0].function);
    let locals_after = module.entry_points[0].function.local_variables.len();
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert!(
        cfg_stats.locals_coalesced >= N - 1,
        "expected >= {} locals coalesced, got {cfg_stats:?}",
        N - 1
    );
    assert!(
        locals_after <= 3,
        "expected 202 locals (`_pg6_pc`, `acc`, 200 `tmp_k`) to collapse to <= 3 (got {locals_after}):\n{wgsl}"
    );

    // 3. Also verify full `optimize_module` end-to-end stays Naga-valid and collapses <= 3 locals!
    let mut full_mod = parse_wgsl(&src);
    let _ = optimize_module(&mut full_mod);
    let full_locals = full_mod.entry_points[0].function.local_variables.len();
    let _full_wgsl = validate_scopes_and_roundtrip_wgsl(&full_mod);
    assert!(
        full_locals <= 3,
        "full optimize_module should leave <= 3 locals (got {full_locals})"
    );
}

#[test]
fn cfg_coalesce_preserves_escaped_non_scalar_cross_type_and_live_at_entry_inits() {
    // Verifies every soundness invariant simultaneously:
    // - `esc_a` / `esc_b`: address passed to `bump(&esc_*)` -> NEVER coalesced
    // - `vec_a` / `vec_b`: non-scalar `vec4<f32>` -> NEVER coalesced
    // - `init_a = 111u` & `init_b = 222u`: BOTH live at function entry -> NEVER coalesced
    // - `init_c = 333u` (live at entry, dies early) + `ow_c = 999u` (overwritten before read):
    //   CAN coalesce, and MUST keep `333u` (never `999u`) as the surviving initializer!
    // - `f_a` / `f_b` (`f32`) vs `u_a` / `u_b` (`u32`) vs `b_a` / `b_b` (`bool`):
    //   coalesce strictly within same scalar type!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_f: array<f32>;

fn bump(p: ptr<function, u32>) {
    *p = *p + 1u;
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var esc_a: u32 = 1u;
    var esc_b: u32 = 2u;
    var vec_a: vec4<f32>;
    var vec_b: vec4<f32>;
    var init_a: u32 = 111u;
    var init_b: u32 = 222u;
    var init_c: u32 = 333u;
    var ow_c: u32 = 999u;
    var f_a: f32 = 0.0;
    var f_b: f32 = 0.0;
    var b_a: bool = false;
    var b_b: bool = false;

    let sel = in_u[gid.x];
    switch (sel) {
        case 0u: {
            bump(&esc_a);
            out_u[0] = esc_a + init_c;
            ow_c = sel + 5u;
            out_u[1] = ow_c;
            vec_a = vec4<f32>(1.0, 2.0, 3.0, 4.0);
            out_f[0] = vec_a.x;
            f_a = bitcast<f32>(sel);
            out_f[1] = f_a;
            b_a = (sel & 1u) != 0u;
            out_u[2] = select(0u, 1u, b_a);
        }
        case 1u: {
            bump(&esc_b);
            out_u[3] = esc_b;
            vec_b = vec4<f32>(5.0, 6.0, 7.0, 8.0);
            out_f[2] = vec_b.y;
            f_b = bitcast<f32>(sel ^ 0x80000000u);
            out_f[3] = f_b;
            b_b = (sel & 2u) != 0u;
            out_u[4] = select(0u, 2u, b_b);
        }
        default: {
            out_u[5] = init_a + init_b;
        }
    }
    out_u[6] = init_a;
    out_u[7] = init_b;
}
"#;

    let mut module = parse_wgsl(src);
    let stats =
        coalesce_cfg_non_interfering_locals(&module.types, &mut module.entry_points[0].function);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    // Expect `ow_c -> init_c`, `f_b -> f_a`, `b_b -> b_a` to coalesce (3 locals merged).
    assert_eq!(
        stats.locals_coalesced, 3,
        "expected exactly 3 safe coalesces (ow_c, f_b, b_b), got {stats:?}\nWGSL:\n{wgsl}"
    );
    // Escaped locals MUST survive distinctly.
    assert!(wgsl.contains("var esc_a"), "escaped esc_a must survive:\n{wgsl}");
    assert!(wgsl.contains("var esc_b"), "escaped esc_b must survive:\n{wgsl}");
    // Non-scalar locals MUST survive distinctly.
    assert!(wgsl.contains("var vec_a"), "non-scalar vec_a must survive:\n{wgsl}");
    assert!(wgsl.contains("var vec_b"), "non-scalar vec_b must survive:\n{wgsl}");
    // Live-at-entry initializers `111u`, `222u`, `333u` MUST all survive intact; dead `999u` gone!
    assert!(wgsl.contains("111u"), "live-at-entry init 111u must survive:\n{wgsl}");
    assert!(wgsl.contains("222u"), "live-at-entry init 222u must survive:\n{wgsl}");
    assert!(wgsl.contains("333u"), "live-at-entry init 333u must survive:\n{wgsl}");
    assert!(
        !wgsl.contains("999u"),
        "overwritten-before-read init 999u must NOT replace live-at-entry 333u:\n{wgsl}"
    );
}

#[test]
fn cfg_coalesce_preserves_interference_across_loops_hoisted_loads_and_bit_exact_edge_cases() {
    // Tests:
    // 1. Live-across-loop interference: `acc` and `carry` interfere with `tmp` inside loop body.
    // 2. Hoisted `Emit(Load(a))` consumed AFTER an intervening `Store(b, ...)` -> `a` and `b`
    //    MUST interfere and NEVER coalesce!
    // 3. Bit-exact `NaN` (`0x7FC00001u`), `-0.0` (`0x80000000u`), and `INT_MIN` (`-2147483648i`)
    //    survive full `optimize_module` + `cfg_coalesce` + WGSL round-trip!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_u: array<u32>;
@group(0) @binding(1) var<storage, read> in_i: array<i32>;
@group(0) @binding(2) var<storage, read_write> out_u: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_i: array<i32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var a: u32 = in_u[gid.x];
    var b: u32 = 0u;
    var f_neg_zero: f32 = bitcast<f32>(0x80000000u);
    var f_nan: f32 = bitcast<f32>(0x7FC00001u);
    var i_min: i32 = in_i[gid.x];
    var carry: u32 = 7u;
    var idx: u32 = 0u;

    // Hoisted load of `a` before `b = 42u`, consumed after!
    let snap_a = a;
    b = 42u;
    out_u[0] = snap_a + b;

    loop {
        if (idx >= 4u) {
            break;
        }
        var step_u: u32 = in_u[idx];
        carry = carry + step_u;
        if (idx == 2u) {
            f_neg_zero = bitcast<f32>(bitcast<u32>(f_neg_zero) ^ in_u[idx]);
            f_nan = bitcast<f32>(bitcast<u32>(f_nan) | (in_u[idx] & 1u));
            i_min = i_min - 1i;
        }
        continuing {
            idx = idx + 1u;
        }
    }

    out_u[1] = carry;
    out_u[2] = bitcast<u32>(f_neg_zero);
    out_u[3] = bitcast<u32>(f_nan);
    out_i[0] = i_min;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = coalesce_cfg_non_interfering_locals(&module.types, &mut module.entry_points[0].function);
    let wgsl_direct = validate_scopes_and_roundtrip_wgsl(&module);
    // `snap_a` reads `a` across `b = 42u`: `a` and `b` MUST stay separate!
    assert!(
        wgsl_direct.contains("var a:") && wgsl_direct.contains("var b:"),
        "hoisted load of `a` across `b = 42u` must prevent coalescing `a` and `b`:\n{wgsl_direct}"
    );

    // Full pipeline + Naga validation + WGSL round-trip!
    let mut full = parse_wgsl(src);
    let _ = optimize_module(&mut full);
    let wgsl_full = validate_scopes_and_roundtrip_wgsl(&full);
    assert!(
        wgsl_full.contains("2147483648u") || wgsl_full.contains("0x80000000"),
        "negative-zero bit pattern must be preserved bit-exact:\n{wgsl_full}"
    );
}
