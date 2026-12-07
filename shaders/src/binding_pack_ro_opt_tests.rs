use std::collections::BTreeSet;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{BinaryOperator, Block, Expression, Function, Literal, MathFunction, Module, Statement};

use crate::binding_pack::{StageBindingLimits, compact_module_bindings_with_packs};
use crate::binding_pack_ro_hoist::{
    MAX_HOISTED_CONST_READS, RO_PACK_FN_VEC4_PRE,
    hoist_ro_pack_directory_and_dedup_const_reads,
};
use crate::binding_pack_ro_opt::{RoPackOptStats, optimize_ro_pack_calls};
use crate::ir_opt::validate_module_expression_scopes;
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

const PRE_HELPERS_WGSL: &str = r#"
@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_u32_pre(base: u32, len: u32, word_idx: u32) -> u32 {
    if (word_idx < len) {
        return pg6_ro_pack[base + word_idx];
    }
    return 0u;
}

fn pg6_ro_pack_vec4_pre(base: u32, len: u32, vec_idx: u32) -> vec4<u32> {
    let w = vec_idx * 4u;
    if ((len >= 4u) && (w <= (len - 4u))) {
        let b = base + w;
        return vec4<u32>(
            pg6_ro_pack[b],
            pg6_ro_pack[b + 1u],
            pg6_ro_pack[b + 2u],
            pg6_ro_pack[b + 3u],
        );
    }
    if (w >= len) {
        return vec4<u32>(0u);
    }
    let last = len - 1u;
    let rem = len - w;
    let t0 = pg6_ro_pack[base + w];
    let t1 = select(0u, pg6_ro_pack[base + min(w + 1u, last)], 1u < rem);
    let t2 = select(0u, pg6_ro_pack[base + min(w + 2u, last)], 2u < rem);
    return vec4<u32>(t0, t1, t2, 0u);
}
"#;

fn parse_wgsl(src: &str) -> Module {
    naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("WGSL fixture parse failed:\n{e}\nSRC:\n{src}"))
}

fn validate_and_roundtrip(module: &Module) -> String {
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("Naga validation failed:\n{}", e.emit_to_string("")));
    validate_module_expression_scopes(module)
        .unwrap_or_else(|e| panic!("lexical scope validation failed: {e}"));
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL round-trip parse failed:\n{e}\nWGSL:\n{wgsl}"));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&reparsed)
        .unwrap_or_else(|e| {
            panic!(
                "WGSL round-trip validation failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string("")
            )
        });
    wgsl
}

fn entry_wgsl(wgsl: &str) -> &str {
    let start = wgsl.find("fn main").expect("main entry point in WGSL");
    &wgsl[start..]
}

fn count_ifs_in_block(block: &Block) -> usize {
    let mut n = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::If { accept, reject, .. } => {
                n += 1 + count_ifs_in_block(accept) + count_ifs_in_block(reject);
            }
            Statement::Block(b) => n += count_ifs_in_block(b),
            Statement::Switch { cases, .. } => {
                for c in cases {
                    n += count_ifs_in_block(&c.body);
                }
            }
            Statement::Loop { body, continuing, .. } => {
                n += count_ifs_in_block(body) + count_ifs_in_block(continuing);
            }
            _ => {}
        }
    }
    n
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalVal {
    U32(u32),
    Bool(bool),
    Vec4([u32; 4]),
    PackPtr(u32),
}

impl EvalVal {
    fn as_u32(self) -> u32 {
        match self {
            Self::U32(v) => v,
            other => panic!("expected U32, got {other:?}"),
        }
    }
    fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
}

fn eval_vec4_pre(func: &Function, base: u32, len: u32, vec_idx: u32, pack: &[u32]) -> ([u32; 4], usize) {
    let args = [base, len, vec_idx];
    let mut vals: Vec<Option<EvalVal>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        vals[h.index()] = match *expr {
            Expression::FunctionArgument(i) => Some(EvalVal::U32(args[i as usize])),
            Expression::Literal(Literal::U32(v)) => Some(EvalVal::U32(v)),
            Expression::ZeroValue(_) => Some(EvalVal::Vec4([0, 0, 0, 0])),
            _ => None,
        };
    }

    let valid_end = (base as u64).saturating_add(len as u64);
    let mut loads = 0usize;

    fn run(
        block: &Block,
        func: &Function,
        vals: &mut [Option<EvalVal>],
        pack: &[u32],
        valid_end: u64,
        loads: &mut usize,
    ) -> Option<EvalVal> {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let v = match &func.expressions[h] {
                            Expression::Binary { op, left, right } => match op {
                                BinaryOperator::LogicalAnd => EvalVal::Bool(
                                    vals[left.index()].unwrap().as_bool()
                                        && vals[right.index()].unwrap().as_bool(),
                                ),
                                _ => {
                                    let l = vals[left.index()].unwrap().as_u32();
                                    let r = vals[right.index()].unwrap().as_u32();
                                    match op {
                                        BinaryOperator::Add => EvalVal::U32(l.wrapping_add(r)),
                                        BinaryOperator::Subtract => EvalVal::U32(l.wrapping_sub(r)),
                                        BinaryOperator::Multiply => EvalVal::U32(l.wrapping_mul(r)),
                                        BinaryOperator::Less => EvalVal::Bool(l < r),
                                        BinaryOperator::LessEqual => EvalVal::Bool(l <= r),
                                        BinaryOperator::GreaterEqual => EvalVal::Bool(l >= r),
                                        other => panic!("unexpected binary op {other:?}"),
                                    }
                                }
                            },
                            Expression::Math { fun, arg, arg1, .. } => {
                                let a = vals[arg.index()].unwrap().as_u32();
                                let b = vals[arg1.unwrap().index()].unwrap().as_u32();
                                match fun {
                                    MathFunction::Min => EvalVal::U32(a.min(b)),
                                    MathFunction::Max => EvalVal::U32(a.max(b)),
                                    other => panic!("unexpected math {other:?}"),
                                }
                            }
                            Expression::Select { condition, accept, reject } => {
                                if vals[condition.index()].unwrap().as_bool() {
                                    vals[accept.index()].unwrap()
                                } else {
                                    vals[reject.index()].unwrap()
                                }
                            }
                            Expression::Access { index, .. } => {
                                EvalVal::PackPtr(vals[index.index()].unwrap().as_u32())
                            }
                            Expression::Load { pointer } => {
                                let EvalVal::PackPtr(idx) = vals[pointer.index()].unwrap() else {
                                    panic!("expected PackPtr");
                                };
                                assert!(
                                    u64::from(idx) < valid_end,
                                    "OOB load idx={idx} valid_end={valid_end}"
                                );
                                *loads += 1;
                                // Support synthetic huge-`len` tests (e.g. len == u32::MAX) cleanly.
                                let val = pack.get(idx as usize).copied().unwrap_or(idx ^ 0xA5A5_5A5A);
                                EvalVal::U32(val)
                            }
                            Expression::Compose { components, .. } => EvalVal::Vec4([
                                vals[components[0].index()].unwrap().as_u32(),
                                vals[components[1].index()].unwrap().as_u32(),
                                vals[components[2].index()].unwrap().as_u32(),
                                vals[components[3].index()].unwrap().as_u32(),
                            ]),
                            other => panic!("unexpected expr {other:?}"),
                        };
                        vals[h.index()] = Some(v);
                    }
                }
                Statement::If { condition, accept, reject } => {
                    let branch = if vals[condition.index()].unwrap().as_bool() { accept } else { reject };
                    if let Some(ret) = run(branch, func, vals, pack, valid_end, loads) {
                        return Some(ret);
                    }
                }
                Statement::Return { value: Some(v) } => return Some(vals[v.index()].unwrap()),
                other => panic!("unexpected stmt {other:?}"),
            }
        }
        None
    }

    let EvalVal::Vec4(v) = run(&func.body, func, &mut vals, pack, valid_end, &mut loads)
        .expect("helper must return")
    else {
        panic!("expected Vec4");
    };
    (v, loads)
}

#[test]
fn vec4_pre_is_2_if_low_cfg_and_overflow_safe_for_all_lengths_and_u32_max() {
    let src = r#"
@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {
    let d = slot * 2u;
    let base = pg6_ro_pack[d];
    let len = pg6_ro_pack[d + 1u];
    if (word_idx < len) {
        return pg6_ro_pack[base + word_idx];
    }
    return 0u;
}

fn pg6_ro_pack_vec4(slot: u32, vec_idx: u32) -> vec4<u32> {
    let w = vec_idx * 4u;
    return vec4<u32>(
        pg6_ro_pack_u32(slot, w),
        pg6_ro_pack_u32(slot, w + 1u),
        pg6_ro_pack_u32(slot, w + 2u),
        pg6_ro_pack_u32(slot, w + 3u),
    );
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = pg6_ro_pack_vec4(0u, gid.x);
    out_buf[0] = v.x + v.y + v.z + v.w;
}
"#;
    let mut module = parse_wgsl(src);
    let _ = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let _wgsl = validate_and_roundtrip(&module);

    let fn_vec4_pre = module
        .functions
        .iter()
        .find_map(|(_, f)| (f.name.as_deref() == Some(RO_PACK_FN_VEC4_PRE)).then_some(f))
        .expect("pg6_ro_pack_vec4_pre must be generated");

    // Must have exactly 2 `if` statements (3 basic blocks), down from 4 `if`s / 5 BBs.
    assert_eq!(count_ifs_in_block(&fn_vec4_pre.body), 2);

    let base = 8u32;
    let mut pack = vec![0xDEAD_BEEFu32; 32];
    for k in 0..16u32 {
        pack[(base + k) as usize] = 0x2000 + k;
    }

    let ref_word = |b: u32, len: u32, w: u32| -> u32 {
        if w < len {
            let idx = b.wrapping_add(w);
            pack.get(idx as usize).copied().unwrap_or(idx ^ 0xA5A5_5A5A)
        } else {
            0
        }
    };

    // Exhaustive len = 0, 1, 2, 3, 4, 5, 7, 8 with base = 8 (including len == 0 OOB with 0 loads).
    for len in [0u32, 1, 2, 3, 4, 5, 7, 8] {
        for vidx in [0u32, 1, 2, 3, 0x3FFF_FFFF, 0x4000_0000, u32::MAX] {
            let (got, loads) = eval_vec4_pre(fn_vec4_pre, base, len, vidx, &pack);
            let w = vidx.wrapping_mul(4);
            let expected = [
                ref_word(base, len, w),
                ref_word(base, len, w.wrapping_add(1)),
                ref_word(base, len, w.wrapping_add(2)),
                ref_word(base, len, w.wrapping_add(3)),
            ];
            assert_eq!(got, expected, "mismatch len={len} vidx={vidx:#x}");
            if w >= len {
                assert_eq!(loads, 0, "OOB must do 0 loads for len={len} vidx={vidx:#x}");
            } else if len >= 4 && w <= len - 4 {
                assert_eq!(loads, 4, "fast path must do 4 loads for len={len} vidx={vidx:#x}");
            } else {
                assert_eq!(loads, 3, "branchless tail does 3 in-bounds loads for len={len} vidx={vidx:#x}");
            }
        }
    }

    // Extreme boundary: len == u32::MAX, base == 0, vidx == 0x3FFF_FFFF (w = 0xFFFF_FFFC) and u32::MAX.
    // `w = 0xFFFF_FFFC`, `len = 0xFFFF_FFFF`: words 0, 1, 2 in-bounds, word 3 == len (OOB -> 0u).
    for vidx in [0x3FFF_FFFFu32, u32::MAX] {
        let (got, loads) = eval_vec4_pre(fn_vec4_pre, 0, u32::MAX, vidx, &pack);
        let w = vidx.wrapping_mul(4);
        let expected = [
            ref_word(0, u32::MAX, w),
            ref_word(0, u32::MAX, w + 1),
            ref_word(0, u32::MAX, w + 2),
            0u32,
        ];
        assert_eq!(got, expected, "u32::MAX overflow parity failed for vidx={vidx:#x}");
        assert_eq!(loads, 3);
    }

    // Verify fast-path predicate `len >= 4u && w <= len - 4u` itself never overflows even for w == u32::MAX.
    for len in [0u32, 1, 2, 3, 4, u32::MAX] {
        let fast = len >= 4 && u32::MAX <= len.wrapping_sub(4);
        assert!(!fast, "w == u32::MAX must never take fast path for len={len}");
    }
}

#[test]
fn folds_redundant_select_min_max_guard_around_u32_pre() {
    let src = format!(
        r#"{PRE_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let base = pg6_ro_pack[0u];
    let len = pg6_ro_pack[1u];
    let i0 = gid.x;
    let i1 = gid.x + 1u;
    let i2 = gid.x + 2u;
    let i3 = gid.x + 3u;
    let i4 = gid.x + 4u;
    let i5 = gid.x + 5u;

    // 1. Canonical translator form: min(i, max(len, 1u) - 1u)
    let r0 = pg6_ro_pack_u32_pre(base, len, min(i0, max(len, 1u) - 1u));
    let v0 = select(0u, r0, i0 < len);

    // 2. Commuted min and max: min(max(1u, len) - 1u, i)
    let r1 = pg6_ro_pack_u32_pre(base, len, min(max(1u, len) - 1u, i1));
    let v1 = select(0u, r1, i1 < len);

    // 3. Direct len - 1u clamp without max(..., 1u)
    let r2 = pg6_ro_pack_u32_pre(base, len, min(i2, len - 1u));
    let v2 = select(0u, r2, i2 < len);

    // 4. clamp(i, 0u, max(len, 1u) - 1u)
    let r3 = pg6_ro_pack_u32_pre(base, len, clamp(i3, 0u, max(len, 1u) - 1u));
    let v3 = select(0u, r3, i3 < len);

    // 5. Already-unclamped call still wrapped in redundant select(0u, r, i < len)
    let r4 = pg6_ro_pack_u32_pre(base, len, i4);
    let v4 = select(0u, r4, i4 < len);

    // 6. Unclamped call with second non-guard use: select still folds safely!
    let r5 = pg6_ro_pack_u32_pre(base, len, i5);
    let v5 = select(0u, r5, i5 < len);

    out_buf[gid.x] = v0 + v1 + v2 + v3 + v4 + v5 + r5;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(stats.redundant_guards_folded, 6, "stats={stats:?}\nWGSL:\n{wgsl}");
    assert_eq!(stats.dynamic_calls_cse, 0);
    assert!(!ep.contains("select("), "all redundant selects should be folded:\n{ep}");
    assert!(!ep.contains("min("), "all dead min clamps should be pruned:\n{ep}");
    assert!(!ep.contains("max("), "all dead max clamps should be pruned:\n{ep}");
    assert!(!ep.contains("clamp("), "all dead clamp calls should be pruned:\n{ep}");

    // Idempotent on second run.
    assert_eq!(optimize_ro_pack_calls(&mut module), RoPackOptStats::default());
}

#[test]
fn folds_commuted_and_negated_zero_oob_guards() {
    let src = format!(
        r#"{PRE_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let base = pg6_ro_pack[0u];
    let len = pg6_ro_pack[1u];
    let last = max(len, 1u) - 1u;

    let i0 = gid.x;
    let r0 = pg6_ro_pack_u32_pre(base, len, min(i0, last));
    let v0 = select(r0, 0u, i0 >= len);

    let i1 = gid.x + 1u;
    let r1 = pg6_ro_pack_u32_pre(base, len, min(i1, last));
    let v1 = select(r1, 0u, len <= i1);

    let i2 = gid.x + 2u;
    let r2 = pg6_ro_pack_u32_pre(base, len, min(i2, last));
    let v2 = select(r2, 0u, !(i2 < len));

    let i3 = gid.x + 3u;
    let r3 = pg6_ro_pack_u32_pre(base, len, min(i3, last));
    let v3 = select(r3, 0u, !(len > i3));

    let i4 = gid.x + 4u;
    let r4 = pg6_ro_pack_u32_pre(base, len, min(i4, last));
    let v4 = select(0u, r4, len > i4);

    let i5 = gid.x + 5u;
    let r5 = pg6_ro_pack_u32_pre(base, len, min(i5, last));
    let v5 = select(0u, r5, !(i5 >= len));

    let i6 = gid.x + 6u;
    let r6 = pg6_ro_pack_u32_pre(base, len, min(i6, last));
    let v6 = select(0u, r6, !(len <= i6));

    // Nested double redundant guard.
    let i7 = gid.x + 7u;
    let r7 = pg6_ro_pack_u32_pre(base, len, min(i7, last));
    let v7a = select(0u, r7, i7 < len);
    let v7 = select(0u, v7a, i7 < len);

    out_buf[gid.x] = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(stats.redundant_guards_folded, 9, "stats={stats:?}\nWGSL:\n{wgsl}");
    assert!(!ep.contains("select("), "all commuted/negated selects must fold:\n{ep}");
    assert!(!ep.contains("min("), "all dead clamps must be pruned:\n{ep}");
    assert!(!ep.contains("max("), "all dead max calls must be pruned:\n{ep}");
    assert_eq!(optimize_ro_pack_calls(&mut module), RoPackOptStats::default());
}

#[test]
fn preserves_non_redundant_and_multi_use_clamped_guards() {
    let src = format!(
        r#"{PRE_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let base0 = pg6_ro_pack[0u];
    let len0 = pg6_ro_pack[1u];
    let len1 = pg6_ro_pack[3u];
    let i = gid.x;

    // 1. Clamped call result ALSO used directly outside the guard: must NOT retarget!
    let r_multi = pg6_ro_pack_u32_pre(base0, len0, min(i, max(len0, 1u) - 1u));
    let v_multi = select(0u, r_multi, i < len0);

    // 2. Guard compares against a DIFFERENT buffer length `len1 != len0`: must NOT fold!
    let r_other_len = pg6_ro_pack_u32_pre(base0, len0, i + 1u);
    let v_other_len = select(0u, r_other_len, (i + 1u) < len1);

    // 3. Non-zero fallback `1u`: must NOT fold!
    let r_nonzero = pg6_ro_pack_u32_pre(base0, len0, i + 2u);
    let v_nonzero = select(1u, r_nonzero, (i + 2u) < len0);

    // 4. Guard compares wrong index `i + 9u` vs call index `i + 3u`: must NOT fold!
    let r_other_idx = pg6_ro_pack_u32_pre(base0, len0, i + 3u);
    let v_other_idx = select(0u, r_other_idx, (i + 9u) < len0);

    out_buf[i] = r_multi + v_multi + v_other_len + v_nonzero + v_other_idx;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(stats, RoPackOptStats::default(), "none of these guards may fold:\n{ep}");
    assert_eq!(ep.matches("select(").count(), 4, "all 4 selects must remain:\n{ep}");
    assert!(ep.contains("min("), "multi-use clamped call must retain clamp:\n{ep}");
}

#[test]
fn cse_deduplicates_dynamic_calls_across_straight_line_and_dominating_blocks() {
    let src = format!(
        r#"{PRE_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let base = pg6_ro_pack[0u];
    let len = pg6_ro_pack[1u];
    let idx = gid.x + 3u;

    // Straight-line duplicate u32_pre (with commuted `3u + gid.x`) and vec4_pre.
    let a0 = pg6_ro_pack_u32_pre(base, len, idx);
    let a1 = pg6_ro_pack_u32_pre(base, len, 3u + gid.x);
    let v0 = pg6_ro_pack_vec4_pre(base, len, gid.x);
    let v1 = pg6_ro_pack_vec4_pre(base, len, gid.x);

    // Pass A + Pass B synergy: clamped guarded call unfolds to `idx`, then CSEs to `a0`!
    let r_clamped = pg6_ro_pack_u32_pre(base, len, min(idx, max(len, 1u) - 1u));
    let a2 = select(0u, r_clamped, idx < len);

    // Chained dependent dynamic calls: `b1` CSEs to `b0` once `a_dup` maps to `a0`.
    let b0 = pg6_ro_pack_u32_pre(base, len, a0);
    let b1 = pg6_ro_pack_u32_pre(base, len, a1);

    var acc = a0 + a1 + a2 + b0 + b1 + v0.x + v1.y;

    // Dominating outer calls reused inside nested If, Else, Switch, and Loop.
    if (gid.x > 0u) {{
        let inside_if = pg6_ro_pack_u32_pre(base, len, idx);
        let inside_if_v = pg6_ro_pack_vec4_pre(base, len, gid.x);
        acc += inside_if + inside_if_v.z;
    }} else {{
        let inside_else = pg6_ro_pack_u32_pre(base, len, idx);
        acc += inside_else;
    }}

    switch (gid.x & 1u) {{
        case 0u: {{
            acc += pg6_ro_pack_u32_pre(base, len, idx);
        }}
        default: {{
            acc += pg6_ro_pack_u32_pre(base, len, a0);
        }}
    }}

    var it = 0u;
    loop {{
        if (it >= 2u) {{
            break;
        }}
        acc += pg6_ro_pack_u32_pre(base, len, idx);
        it += 1u;
    }}

    out_buf[gid.x] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(stats.redundant_guards_folded, 1, "stats={stats:?}\n{ep}");
    // Duplicates CSE'd: a1, v1, r_clamped, b1, inside_if, inside_if_v, inside_else, switch0, switch1, loop = 10
    assert_eq!(stats.dynamic_calls_cse, 10, "stats={stats:?}\n{ep}");
    // Only 2 u32_pre calls (`a0`, `b0`) and 1 vec4_pre call (`v0`) should survive!
    assert_eq!(ep.matches("pg6_ro_pack_u32_pre(").count(), 2, "WGSL:\n{ep}");
    assert_eq!(ep.matches("pg6_ro_pack_vec4_pre(").count(), 1, "WGSL:\n{ep}");
    assert!(!ep.contains("select("), "WGSL:\n{ep}");
    assert!(!ep.contains("min("), "WGSL:\n{ep}");
    assert_eq!(optimize_ro_pack_calls(&mut module), RoPackOptStats::default());
}

#[test]
fn cse_respects_non_dominating_siblings_mutable_locals_and_barriers() {
    let src = format!(
        r#"{PRE_HELPERS_WGSL}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let base = pg6_ro_pack[0u];
    let len = pg6_ro_pack[1u];
    let outer = pg6_ro_pack_u32_pre(base, len, gid.x);
    var acc = outer;

    // 1. Sibling If/Else arms: `gid.x + 1u` is NOT dominating across arms -> must stay 2 calls.
    if (gid.x > 0u) {{
        acc += pg6_ro_pack_u32_pre(base, len, gid.x + 1u);
    }} else {{
        acc += pg6_ro_pack_u32_pre(base, len, gid.x + 1u);
    }}
    // 2. Call after If: NOT dominated by either branch arm -> must stay separate (3rd call).
    acc += pg6_ro_pack_u32_pre(base, len, gid.x + 1u);

    // 3. Sibling Switch cases: must NOT CSE across cases.
    switch (gid.x & 1u) {{
        case 0u: {{
            acc += pg6_ro_pack_u32_pre(base, len, gid.x + 2u);
        }}
        default: {{
            acc += pg6_ro_pack_u32_pre(base, len, gid.x + 2u);
        }}
    }}

    // 4. Mutable local modified between calls: must NOT CSE.
    var k = gid.x + 10u;
    acc += pg6_ro_pack_u32_pre(base, len, k);
    k = k + 1u;
    acc += pg6_ro_pack_u32_pre(base, len, k);

    // 5. ControlBarrier inside nested If:
    //    - Branch-local call before barrier (`gid.x + 3u`) must NOT be CSE'd across barrier!
    //    - Top-level dominating call (`outer`, index `gid.x`) IS safely CSE'd after barrier!
    if (len > 0u) {{
        let before_bar = pg6_ro_pack_u32_pre(base, len, gid.x + 3u);
        workgroupBarrier();
        let after_bar_local = pg6_ro_pack_u32_pre(base, len, gid.x + 3u);
        let after_bar_outer = pg6_ro_pack_u32_pre(base, len, gid.x);
        acc += before_bar + after_bar_local + after_bar_outer;
    }}

    out_buf[gid.x] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(stats.redundant_guards_folded, 0);
    // ONLY `after_bar_outer` (reusing dominating top-level `outer`) should be CSE'd!
    assert_eq!(stats.dynamic_calls_cse, 1, "only dominating outer call may CSE:\n{ep}");
    // Total original calls = 11; 1 CSE'd -> 10 remaining calls.
    assert_eq!(ep.matches("pg6_ro_pack_u32_pre(").count(), 10, "WGSL:\n{ep}");
}

#[test]
fn cse_deduplicates_const_reads_beyond_ro_hoist_cap() {
    let count = MAX_HOISTED_CONST_READS + 6;
    let mut body = String::from("var acc = 0u;\n");
    for k in 0..count {
        body.push_str(&format!(
            "    acc += pg6_ro_pack_u32(0u, {k}u) + pg6_ro_pack_u32(0u, {k}u);\n"
        ));
    }
    let src = format!(
        r#"
@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {{
    let d = slot * 2u;
    let base = pg6_ro_pack[d];
    let len = pg6_ro_pack[d + 1u];
    if (word_idx < len) {{
        return pg6_ro_pack[base + word_idx];
    }}
    return 0u;
}}

@compute @workgroup_size(1, 1, 1)
fn main() {{
    {body}
    out_buf[0] = acc;
}}
"#
    );

    let mut module = parse_wgsl(&src);
    let hoist = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    assert_eq!(hoist.const_reads_deduplicated, MAX_HOISTED_CONST_READS);

    let opt = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);
    let ep = entry_wgsl(&wgsl);

    assert_eq!(opt.dynamic_calls_cse, 6, "overflow const reads must CSE:\n{ep}");
    assert_eq!(ep.matches("pg6_ro_pack_u32_pre(").count(), count, "WGSL:\n{ep}");
}

#[test]
fn end_to_end_ro_pack_ro_hoist_ro_opt_pipeline_roundtrip() {
    let mut src = String::from("struct Rdna2Cbv4 { data: array<vec4<u32>, 4>, };\n");
    let mut bindings = Vec::new();
    for i in 0..16u32 {
        src.push_str(&format!("@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv4;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(3),
            source: Some(WgslBindingSource::Table { user_sgpr: 0, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..15u32 {
        let b = 16 + i;
        src.push_str(&format!("@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("rw{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table { user_sgpr: 2, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..2u32 {
        let b = 31 + i;
        src.push_str(&format!("@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;\n"));
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("ro{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table { user_sgpr: 4, table_byte_offset: i * 16 }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    src.push_str("@compute @workgroup_size(64, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    src.push_str("    let idx = gid.x;\n    var acc = 0u;\n");
    for i in 0..16u32 {
        src.push_str(&format!("    acc += cb{i}.data[0].x + cb{i}.data[idx & 3u].y + cb{i}.data[idx & 3u].y;\n"));
    }
    // Translator-style guarded dynamic read from packed RO storage buffer, repeated twice.
    src.push_str("    let len0 = arrayLength(&ro0);\n");
    src.push_str("    let r0a = select(0u, ro0[min(idx, max(len0, 1u) - 1u)], idx < len0);\n");
    src.push_str("    let r0b = select(0u, ro0[min(idx, max(len0, 1u) - 1u)], idx < len0);\n");
    src.push_str("    let len1 = arrayLength(&ro1);\n");
    src.push_str("    let r1a = select(0u, ro1[min(idx, max(len1, 1u) - 1u)], idx < len1);\n");
    src.push_str("    let r1b = select(0u, ro1[min(idx, max(len1, 1u) - 1u)], idx < len1);\n");
    src.push_str("    acc += r0a + r0b + r1a + r1b;\n");
    for i in 0..15u32 {
        src.push_str(&format!("    rw{i}[idx] = acc + {i}u;\n"));
    }
    src.push_str("}\n");

    let mut module = parse_wgsl(&src);
    let (_pack_stats, ro_pack, _st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert!(ro_pack.is_some(), "over-limit module must activate ro_pack");

    let _hoist_stats = hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    let opt_stats = optimize_ro_pack_calls(&mut module);
    let wgsl = validate_and_roundtrip(&module);

    let ep = entry_wgsl(&wgsl);
    assert!(
        opt_stats.redundant_guards_folded >= 4,
        "expected all 4 guarded RO storage reads folded: {opt_stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(
        opt_stats.dynamic_calls_cse >= 6,
        "expected repeated dynamic calls CSE'd: {opt_stats:?}\nWGSL:\n{wgsl}"
    );
    assert!(!ep.contains("select("), "redundant selects should vanish:\n{ep}");
    assert!(!ep.contains("min("), "redundant min clamps should vanish:\n{ep}");
    assert!(!ep.contains("max("), "redundant max clamps should vanish:\n{ep}");
    assert_eq!(optimize_ro_pack_calls(&mut module), RoPackOptStats::default());
}
