//! Unit tests for `bounds_guard_opt.rs` (`#2419`):
//! - Stage 1: overflow-free unsigned wraparound comparison folding via `KnownZeroBits`
//!   (`buffer_load_dwordx4`, `buffer_store_dwordx4`, offset comparisons, and constant `If`s),
//!   plus strict non-folding on unbounded `u32` bases.
//! - Stage 2: 100% bit-exact wraparound-guard collapse
//!   `((base + k) < len) && ((base + k) >= base) <==> base < (max(len, k) - k)` on both
//!   boolean conjunctions and nested `select`s (runtime & literal `len`), verified by executing
//!   the optimized Naga IR across all `u32` boundary cases (`0`, `k`, `k+1`, `len-k-1`, `len-k`,
//!   `u32::MAX`).
//! - Partial-OOB safety: `buffer_load_dwordx4` at `base = 8, len = 10` returns
//!   `(buf[8], buf[9], 0u, 0u)`.
//! - Stage 3: safe adjacent identical-condition `If` and `Switch` merging (4 dispatched loads
//!   collapse into 1), strictly refusing merges across `Return`/`Break`/`Continue`/barriers or
//!   hoisting an intervening `Load` of a local mutated in the first branch.

use std::collections::HashMap;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, MathFunction,
    Module, Statement, UnaryOperator,
};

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

fn count_ifs_in_block(block: &Block) -> usize {
    let mut count = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::If { accept, reject, .. } => {
                count += 1 + count_ifs_in_block(accept) + count_ifs_in_block(reject);
            }
            Statement::Block(inner) => count += count_ifs_in_block(inner),
            Statement::Switch { cases, .. } => {
                for c in cases {
                    count += count_ifs_in_block(&c.body);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                count += count_ifs_in_block(body) + count_ifs_in_block(continuing);
            }
            _ => {}
        }
    }
    count
}

fn count_switches_in_block(block: &Block) -> usize {
    let mut count = 0;
    for stmt in block.iter() {
        match stmt {
            Statement::Switch { cases, .. } => {
                count += 1;
                for c in cases {
                    count += count_switches_in_block(&c.body);
                }
            }
            Statement::Block(inner) => count += count_switches_in_block(inner),
            Statement::If { accept, reject, .. } => {
                count += count_switches_in_block(accept) + count_switches_in_block(reject);
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                count += count_switches_in_block(body) + count_switches_in_block(continuing);
            }
            _ => {}
        }
    }
    count
}

fn count_expr_matches(func: &Function, pred: impl Fn(&Expression) -> bool) -> usize {
    func.expressions.iter().filter(|(_, e)| pred(e)).count()
}

/// Minimal bit-exact Naga IR interpreter for `u32` / `bool` compute shaders reading from a
/// read-only `in_buf: array<u32>` and writing to `out_buf: array<u32>`, used to verify exact
/// runtime behavior of optimized Naga IR across boundary values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvalVal {
    U32(u32),
    Bool(bool),
    Vec3U32([u32; 3]),
    GlobalBuf(usize),
    BufElem(usize, usize),
    LocalPtr(Handle<LocalVariable>),
}

impl EvalVal {
    fn as_u32(self) -> u32 {
        match self {
            EvalVal::U32(v) => v,
            other => panic!("expected U32, got {other:?}"),
        }
    }

    fn as_bool(self) -> bool {
        match self {
            EvalVal::Bool(b) => b,
            other => panic!("expected Bool, got {other:?}"),
        }
    }
}

fn eval_compute_entry_point(
    module: &Module,
    gid: [u32; 3],
    in_buf: &[u32],
    out_len: usize,
) -> Vec<u32> {
    let func = &module.entry_points[0].function;
    let mut bufs: Vec<Vec<u32>> = Vec::new();
    let mut global_to_buf: HashMap<Handle<naga::GlobalVariable>, usize> = HashMap::new();
    for (gh, gv) in module.global_variables.iter() {
        let idx = bufs.len();
        if gv.name.as_deref() == Some("out_buf") {
            bufs.push(vec![0u32; out_len]);
        } else {
            bufs.push(in_buf.to_vec());
        }
        global_to_buf.insert(gh, idx);
    }

    let mut env: HashMap<Handle<Expression>, EvalVal> = HashMap::new();
    let mut locals: HashMap<Handle<LocalVariable>, EvalVal> = HashMap::new();

    fn eval_expr(
        func: &Function,
        h: Handle<Expression>,
        gid: [u32; 3],
        global_to_buf: &HashMap<Handle<naga::GlobalVariable>, usize>,
        bufs: &[Vec<u32>],
        locals: &HashMap<Handle<LocalVariable>, EvalVal>,
        env: &HashMap<Handle<Expression>, EvalVal>,
    ) -> EvalVal {
        if let Some(&v) = env.get(&h) {
            return v;
        }
        let get = |c: Handle<Expression>| eval_expr(func, c, gid, global_to_buf, bufs, locals, env);
        match func.expressions[h] {
            Expression::Literal(Literal::U32(k)) => EvalVal::U32(k),
            Expression::Literal(Literal::Bool(b)) => EvalVal::Bool(b),
            Expression::ZeroValue(_) => EvalVal::U32(0),
            Expression::FunctionArgument(0) => EvalVal::Vec3U32(gid),
            Expression::GlobalVariable(g) => EvalVal::GlobalBuf(global_to_buf[&g]),
            Expression::LocalVariable(lv) => EvalVal::LocalPtr(lv),
            Expression::ArrayLength(ptr) => {
                let EvalVal::GlobalBuf(bi) = get(ptr) else {
                    panic!("ArrayLength on non-global");
                };
                EvalVal::U32(bufs[bi].len() as u32)
            }
            Expression::AccessIndex { base, index } => match get(base) {
                EvalVal::Vec3U32(v) => EvalVal::U32(v[index as usize]),
                EvalVal::GlobalBuf(bi) => EvalVal::BufElem(bi, index as usize),
                other => panic!("unexpected AccessIndex base {other:?}"),
            },
            Expression::Access { base, index } => {
                let idx = get(index).as_u32() as usize;
                match get(base) {
                    EvalVal::GlobalBuf(bi) => EvalVal::BufElem(bi, idx),
                    other => panic!("unexpected Access base {other:?}"),
                }
            }
            Expression::Load { pointer } => match get(pointer) {
                EvalVal::BufElem(bi, idx) => {
                    // WebGPU bounds-clamped buffer load for zero-length/in-bounds buffers.
                    let buf = &bufs[bi];
                    if buf.is_empty() {
                        EvalVal::U32(0)
                    } else {
                        EvalVal::U32(buf[idx.min(buf.len() - 1)])
                    }
                }
                EvalVal::LocalPtr(lv) => *locals.get(&lv).unwrap_or(&EvalVal::U32(0)),
                other => panic!("unexpected Load pointer {other:?}"),
            },
            Expression::Unary { op, expr } => match op {
                UnaryOperator::LogicalNot => EvalVal::Bool(!get(expr).as_bool()),
                UnaryOperator::BitwiseNot => EvalVal::U32(!get(expr).as_u32()),
                other => panic!("unsupported Unary {other:?}"),
            },
            Expression::Binary { op, left, right } => {
                let l = get(left);
                let r = get(right);
                match (op, l, r) {
                    (BinaryOperator::Add, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a.wrapping_add(b))
                    }
                    (BinaryOperator::Subtract, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a.wrapping_sub(b))
                    }
                    (BinaryOperator::ShiftRight, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a.wrapping_shr(b & 31))
                    }
                    (BinaryOperator::ShiftLeft, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a.wrapping_shl(b & 31))
                    }
                    (BinaryOperator::And, EvalVal::U32(a), EvalVal::U32(b)) => EvalVal::U32(a & b),
                    (BinaryOperator::InclusiveOr, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a | b)
                    }
                    (BinaryOperator::ExclusiveOr, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::U32(a ^ b)
                    }
                    (BinaryOperator::Equal, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a == b)
                    }
                    (BinaryOperator::NotEqual, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a != b)
                    }
                    (BinaryOperator::Less, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a < b)
                    }
                    (BinaryOperator::LessEqual, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a <= b)
                    }
                    (BinaryOperator::Greater, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a > b)
                    }
                    (BinaryOperator::GreaterEqual, EvalVal::U32(a), EvalVal::U32(b)) => {
                        EvalVal::Bool(a >= b)
                    }
                    (BinaryOperator::LogicalAnd | BinaryOperator::And, EvalVal::Bool(a), EvalVal::Bool(b)) => {
                        EvalVal::Bool(a && b)
                    }
                    (BinaryOperator::LogicalOr | BinaryOperator::InclusiveOr, EvalVal::Bool(a), EvalVal::Bool(b)) => {
                        EvalVal::Bool(a || b)
                    }
                    other => panic!("unsupported Binary {other:?}"),
                }
            }
            Expression::Math {
                fun,
                arg,
                arg1: Some(a1),
                ..
            } => {
                let x = get(arg).as_u32();
                let y = get(a1).as_u32();
                match fun {
                    MathFunction::Min => EvalVal::U32(x.min(y)),
                    MathFunction::Max => EvalVal::U32(x.max(y)),
                    other => panic!("unsupported Math {other:?}"),
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if get(condition).as_bool() {
                    get(accept)
                } else {
                    get(reject)
                }
            }
            ref other => panic!("unsupported expression in test evaluator: {other:?}"),
        }
    }

    for (lv, local) in func.local_variables.iter() {
        let init = local
            .init
            .map(|h| eval_expr(func, h, gid, &global_to_buf, &bufs, &locals, &env))
            .unwrap_or(EvalVal::U32(0));
        locals.insert(lv, init);
    }

    fn exec_block(
        func: &Function,
        block: &Block,
        gid: [u32; 3],
        global_to_buf: &HashMap<Handle<naga::GlobalVariable>, usize>,
        bufs: &mut [Vec<u32>],
        locals: &mut HashMap<Handle<LocalVariable>, EvalVal>,
        env: &mut HashMap<Handle<Expression>, EvalVal>,
    ) -> bool {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        let v = eval_expr(func, h, gid, global_to_buf, bufs, locals, env);
                        env.insert(h, v);
                    }
                }
                Statement::Store { pointer, value } => {
                    let val = eval_expr(func, *value, gid, global_to_buf, bufs, locals, env);
                    match eval_expr(func, *pointer, gid, global_to_buf, bufs, locals, env) {
                        EvalVal::BufElem(bi, idx) => {
                            if idx < bufs[bi].len() {
                                bufs[bi][idx] = val.as_u32();
                            }
                        }
                        EvalVal::LocalPtr(lv) => {
                            locals.insert(lv, val);
                        }
                        other => panic!("unexpected Store pointer {other:?}"),
                    }
                }
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    let cond = eval_expr(func, *condition, gid, global_to_buf, bufs, locals, env)
                        .as_bool();
                    let returned = if cond {
                        exec_block(func, accept, gid, global_to_buf, bufs, locals, env)
                    } else {
                        exec_block(func, reject, gid, global_to_buf, bufs, locals, env)
                    };
                    if returned {
                        return true;
                    }
                }
                Statement::Block(inner) => {
                    if exec_block(func, inner, gid, global_to_buf, bufs, locals, env) {
                        return true;
                    }
                }
                Statement::Return { value: None } => return true,
                other => panic!("unsupported statement in test evaluator: {other:?}"),
            }
        }
        false
    }

    let _ = exec_block(
        func,
        &func.body,
        gid,
        &global_to_buf,
        &mut bufs,
        &mut locals,
        &mut env,
    );

    let out_gh = module
        .global_variables
        .iter()
        .find(|(_, gv)| gv.name.as_deref() == Some("out_buf"))
        .map(|(h, _)| h)
        .expect("test shader must define out_buf");
    bufs[global_to_buf[&out_gh]].clone()
}

// ============================================================================
// Stage 1 Tests: Overflow-Free Unsigned Wraparound Folding
// ============================================================================

#[test]
fn stage1_overflow_free_buffer_load_dwordx4_eliminates_outer_selects() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let eff_byte_addr = gid.x;
    let base_dword = eff_byte_addr >> 2u;
    let buf_len = arrayLength(&in_buf);
    let max_idx = max(buf_len, 1u) - 1u;

    let idx0 = base_dword;
    let w0 = select(0u, in_buf[min(idx0, max_idx)], idx0 < buf_len);

    let idx1 = base_dword + 1u;
    let l1 = select(0u, in_buf[min(idx1, max_idx)], idx1 < buf_len);
    let w1 = select(0u, l1, idx1 >= base_dword);

    let idx2 = base_dword + 2u;
    let l2 = select(0u, in_buf[min(idx2, max_idx)], idx2 < buf_len);
    let w2 = select(0u, l2, idx2 >= base_dword);

    let idx3 = base_dword + 3u;
    let l3 = select(0u, in_buf[min(idx3, max_idx)], idx3 < buf_len);
    let w3 = select(0u, l3, idx3 >= base_dword);

    out_buf[0u] = w0;
    out_buf[1u] = w1;
    out_buf[2u] = w2;
    out_buf[3u] = w3;
}
"#;

    let mut module = parse_wgsl(src);
    let stats = optimize_module(&mut module);
    assert!(stats.total_changes() > 0);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    let ge_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                ..
            }
        )
    });
    let select_count = count_expr_matches(func, |e| matches!(e, Expression::Select { .. }));
    let min_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Math {
                fun: MathFunction::Min,
                ..
            }
        )
    });

    assert_eq!(
        ge_count, 0,
        "all 3 overflow-free `idx_k >= base_dword` guards must fold away:\n{wgsl}"
    );
    assert_eq!(
        select_count, 4,
        "all 3 outer wraparound `select`s must fold away, leaving only 4 OOB selects:\n{wgsl}"
    );
    assert_eq!(
        min_count, 4,
        "index clamp `min(idx_k, max_idx)` must remain intact:\n{wgsl}"
    );
}

#[test]
fn stage1_overflow_free_buffer_store_dwordx4_eliminates_wrap_and_branches() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base_dword = gid.x >> 2u;
    let buf_len = arrayLength(&out_buf);
    let v0 = in_buf[0u];
    let v1 = in_buf[1u];
    let v2 = in_buf[2u];
    let v3 = in_buf[3u];

    if (base_dword < buf_len) {
        out_buf[base_dword] = v0;
    }
    let idx1 = base_dword + 1u;
    if ((idx1 < buf_len) && (idx1 >= base_dword)) {
        out_buf[idx1] = v1;
    }
    let idx2 = base_dword + 2u;
    if ((idx2 < buf_len) && (idx2 >= base_dword)) {
        out_buf[idx2] = v2;
    }
    let idx3 = base_dword + 3u;
    if ((idx3 < buf_len) && (idx3 >= base_dword)) {
        out_buf[idx3] = v3;
    }
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    let ge_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                ..
            }
        )
    });
    let and_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::LogicalAnd | BinaryOperator::And,
                ..
            }
        )
    });

    assert_eq!(
        ge_count, 0,
        "all 3 `idx_k >= base_dword` guards on buffer_store_dwordx4 must fold:\n{wgsl}"
    );
    assert_eq!(
        and_count, 0,
        "all 3 `&&` wraparound conjunctions on buffer_store_dwordx4 must simplify away:\n{wgsl}"
    );
    assert_eq!(
        count_ifs_in_block(&func.body),
        4,
        "all 4 OOB store guards must remain:\n{wgsl}"
    );
}

#[test]
fn stage1_folds_same_base_offset_comparisons_and_constant_ifs() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = in_buf[gid.x] >> 2u;
    let s1 = base + 1u;
    let s3 = base + 3u;
    if ((s1 < s3) && (base <= s1)) {
        out_buf[0u] = s1;
    } else {
        out_buf[0u] = 999u;
    }
    if (s3 < base) {
        out_buf[1u] = 888u;
    } else {
        out_buf[1u] = s3;
    }
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    assert_eq!(
        count_ifs_in_block(&func.body),
        0,
        "both overflow-free constant `If`s must splice away:\n{wgsl}"
    );
    assert!(
        !wgsl.contains("999u") && !wgsl.contains("888u"),
        "dead branches must be removed:\n{wgsl}"
    );
}

#[test]
fn stage1_does_not_fold_unbounded_base_wraparound() {
    // `base = in_buf[gid.x]` has ZERO known-zero high bits: `base = u32::MAX` wraps `base + 1u`
    // to `0u`, making `(base + 1u) >= base` FALSE! Stage 1 MUST NOT fold this to `true`!
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = in_buf[gid.x];
    let s1 = base + 1u;
    let s3 = base + 3u;
    out_buf[0u] = select(0u, 1u, s1 >= base);
    out_buf[1u] = select(0u, 1u, s1 < s3);
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    let ge_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                ..
            }
        )
    });
    assert_eq!(
        ge_count, 1,
        "unbounded `(base + 1u) >= base` MUST NOT fold to true:\n{wgsl}"
    );

    // Execute optimized IR at `base = u32::MAX`: `(u32::MAX + 1) = 0`, so `0 >= u32::MAX` is false!
    let out_wrap = eval_compute_entry_point(&module, [0, 0, 0], &[u32::MAX], 2);
    assert_eq!(out_wrap, vec![0, 1]);

    // Execute at `base = u32::MAX - 2`: `s1 = u32::MAX - 1`, `s3 = 0`, so `s1 < s3` is false!
    let out_wrap2 = eval_compute_entry_point(&module, [0, 0, 0], &[u32::MAX - 2], 2);
    assert_eq!(out_wrap2, vec![1, 0]);
}

// ============================================================================
// Stage 2 Tests: Exact Wraparound-Guard Collapse (`base < (max(len, k) - k)`)
// ============================================================================

#[test]
fn stage2_collapses_unbounded_and_and_nested_select_guards() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x;
    let len = arrayLength(&in_buf);
    let max_idx = max(len, 1u) - 1u;

    // Form 2A: boolean `&&` guard with runtime `len`
    let idx1 = base + 1u;
    let ok1 = (idx1 < len) && (idx1 >= base);
    out_buf[0u] = select(0u, 111u, ok1);

    // Form 2B: nested `select` guard with runtime `len`
    let idx2 = base + 2u;
    let word2 = in_buf[min(idx2, max_idx)];
    let inner2 = select(0u, word2, idx2 < len);
    let outer2 = select(0u, inner2, idx2 >= base);
    out_buf[1u] = outer2;

    // Form 2B (reversed nesting): inner `>= base`, outer `< len`
    let idx3 = base + 3u;
    let word3 = in_buf[min(idx3, max_idx)];
    let inner3 = select(0u, word3, idx3 >= base);
    let outer3 = select(0u, inner3, idx3 < len);
    out_buf[2u] = outer3;

    // Form 2A with literal `len = 16u`, `k = 3u` -> `base < 13u` (zero extra `max`/`sub`!)
    let ok_lit = (idx3 < 16u) && (idx3 >= base);
    out_buf[3u] = select(0u, 222u, ok_lit);

    // Form 2B with literal `len = 2u <= k = 3u` -> always `0u`!
    let inner_oob = select(0u, word3, idx3 < 2u);
    let outer_oob = select(0u, inner_oob, idx3 >= base);
    out_buf[4u] = outer_oob;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    let ge_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                ..
            }
        )
    });
    let and_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::LogicalAnd | BinaryOperator::And,
                ..
            }
        )
    });
    assert_eq!(
        ge_count, 0,
        "Stage 2 must collapse every `(base + k) >= base` wrap guard:\n{wgsl}"
    );
    assert_eq!(
        and_count, 0,
        "Stage 2 must collapse every `&&` wraparound conjunction:\n{wgsl}"
    );

    // Verify 100% bit-exact evaluation of the optimized IR across ALL critical edge cases!
    let test_lens = [0usize, 1, 2, 3, 4, 10, 16];
    for &len in &test_lens {
        let in_buf: Vec<u32> = (0..len).map(|i| 1000u32 + i as u32).collect();
        let len_u = len as u32;
        let test_bases = [
            0u32,
            1,
            len_u.saturating_sub(4),
            len_u.saturating_sub(3),
            len_u.saturating_sub(2),
            len_u.saturating_sub(1),
            len_u,
            12,
            13,
            14,
            u32::MAX - 3,
            u32::MAX - 2,
            u32::MAX - 1,
            u32::MAX,
        ];
        for &base in &test_bases {
            let got = eval_compute_entry_point(&module, [base, 0, 0], &in_buf, 5);

            let ref_guard = |k: u32, l: u32| -> bool {
                let s = base.wrapping_add(k);
                s < l && s >= base
            };
            let exp0 = if ref_guard(1, len_u) { 111 } else { 0 };
            let exp1 = if ref_guard(2, len_u) {
                in_buf[base.wrapping_add(2) as usize]
            } else {
                0
            };
            let exp2 = if ref_guard(3, len_u) {
                in_buf[base.wrapping_add(3) as usize]
            } else {
                0
            };
            let exp3 = if ref_guard(3, 16) { 222 } else { 0 };
            let exp4 = 0u32;

            assert_eq!(
                got,
                vec![exp0, exp1, exp2, exp3, exp4],
                "Stage 2 mismatch at len={len}, base={base:#x}"
            );
        }
    }
}

// ============================================================================
// Partial-OOB Safety Test (`buffer_load_dwordx4` at `base = 8, len = 10`)
// ============================================================================

#[test]
fn partial_oob_buffer_load_dwordx4_preserves_exact_words() {
    let src = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base_dword = gid.x >> 2u;
    let buf_len = arrayLength(&in_buf);
    let max_idx = max(buf_len, 1u) - 1u;

    let w0 = select(0u, in_buf[min(base_dword, max_idx)], base_dword < buf_len);

    let idx1 = base_dword + 1u;
    let l1 = select(0u, in_buf[min(idx1, max_idx)], idx1 < buf_len);
    let w1 = select(0u, l1, idx1 >= base_dword);

    let idx2 = base_dword + 2u;
    let l2 = select(0u, in_buf[min(idx2, max_idx)], idx2 < buf_len);
    let w2 = select(0u, l2, idx2 >= base_dword);

    let idx3 = base_dword + 3u;
    let l3 = select(0u, in_buf[min(idx3, max_idx)], idx3 < buf_len);
    let w3 = select(0u, l3, idx3 >= base_dword);

    out_buf[0u] = w0;
    out_buf[1u] = w1;
    out_buf[2u] = w2;
    out_buf[3u] = w3;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let _wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let in_buf: Vec<u32> = (0u32..10u32).map(|i| 100u32 + i).collect();

    // `eff_byte_addr = 32` -> `base_dword = 8`, `len = 10`: MUST return `(buf[8], buf[9], 0u, 0u)`.
    let partial = eval_compute_entry_point(&module, [32, 0, 0], &in_buf, 4);
    assert_eq!(partial, vec![108, 109, 0, 0]);

    // Fully in-bounds: `eff_byte_addr = 24` -> `base_dword = 6`: `(buf[6], buf[7], buf[8], buf[9])`.
    let full_in = eval_compute_entry_point(&module, [24, 0, 0], &in_buf, 4);
    assert_eq!(full_in, vec![106, 107, 108, 109]);

    // Fully OOB: `eff_byte_addr = 40` -> `base_dword = 10`: `(0u, 0u, 0u, 0u)`.
    let full_oob = eval_compute_entry_point(&module, [40, 0, 0], &in_buf, 4);
    assert_eq!(full_oob, vec![0, 0, 0, 0]);
}

// ============================================================================
// Stage 3 Tests: Safe Adjacent Identical-Condition `If` & `Switch` Merging
// ============================================================================

#[test]
fn stage3_merges_four_dispatched_if_loads_into_one() {
    let src = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sel = gid.y;
    let base_dword = gid.x >> 2u;

    var r0: u32 = 0u;
    if (sel == 0u) {
        let len0 = arrayLength(&buf0);
        let max0 = max(len0, 1u) - 1u;
        r0 = select(0u, buf0[min(base_dword, max0)], base_dword < len0);
    } else {
        let len1 = arrayLength(&buf1);
        let max1 = max(len1, 1u) - 1u;
        r0 = select(0u, buf1[min(base_dword, max1)], base_dword < len1);
    }
    let w0 = r0;

    let idx1 = base_dword + 1u;
    var r1: u32 = 0u;
    if (sel == 0u) {
        let len0 = arrayLength(&buf0);
        let max0 = max(len0, 1u) - 1u;
        r1 = select(0u, buf0[min(idx1, max0)], idx1 < len0);
    } else {
        let len1 = arrayLength(&buf1);
        let max1 = max(len1, 1u) - 1u;
        r1 = select(0u, buf1[min(idx1, max1)], idx1 < len1);
    }
    let w1 = select(0u, r1, idx1 >= base_dword);

    let idx2 = base_dword + 2u;
    var r2: u32 = 0u;
    if (sel == 0u) {
        let len0 = arrayLength(&buf0);
        let max0 = max(len0, 1u) - 1u;
        r2 = select(0u, buf0[min(idx2, max0)], idx2 < len0);
    } else {
        let len1 = arrayLength(&buf1);
        let max1 = max(len1, 1u) - 1u;
        r2 = select(0u, buf1[min(idx2, max1)], idx2 < len1);
    }
    let w2 = select(0u, r2, idx2 >= base_dword);

    let idx3 = base_dword + 3u;
    var r3: u32 = 0u;
    if (sel == 0u) {
        let len0 = arrayLength(&buf0);
        let max0 = max(len0, 1u) - 1u;
        r3 = select(0u, buf0[min(idx3, max0)], idx3 < len0);
    } else {
        let len1 = arrayLength(&buf1);
        let max1 = max(len1, 1u) - 1u;
        r3 = select(0u, buf1[min(idx3, max1)], idx3 < len1);
    }
    let w3 = select(0u, r3, idx3 >= base_dword);

    out_buf[0u] = w0;
    out_buf[1u] = w1;
    out_buf[2u] = w2;
    out_buf[3u] = w3;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    assert_eq!(
        count_ifs_in_block(&func.body),
        1,
        "4 consecutive identical dispatched `If` loads must merge into 1:\n{wgsl}"
    );
    let ge_count = count_expr_matches(func, |e| {
        matches!(
            e,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                ..
            }
        )
    });
    assert_eq!(
        ge_count, 0,
        "overflow-free wrap guards on dispatched load must also fold away:\n{wgsl}"
    );
}

#[test]
fn stage3_merges_four_dispatched_switch_loads_into_one() {
    let src = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read> buf2: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sel = gid.y;
    let base_dword = gid.x >> 2u;

    var r0: u32 = 0u;
    switch (sel) {
        case 0u: { r0 = buf0[min(base_dword, max(arrayLength(&buf0), 1u) - 1u)]; }
        case 1u: { r0 = buf1[min(base_dword, max(arrayLength(&buf1), 1u) - 1u)]; }
        case 2u: { r0 = buf2[min(base_dword, max(arrayLength(&buf2), 1u) - 1u)]; }
        default: {}
    }
    let w0 = r0;

    let idx1 = base_dword + 1u;
    var r1: u32 = 0u;
    switch (sel) {
        case 0u: { r1 = buf0[min(idx1, max(arrayLength(&buf0), 1u) - 1u)]; }
        case 1u: { r1 = buf1[min(idx1, max(arrayLength(&buf1), 1u) - 1u)]; }
        case 2u: { r1 = buf2[min(idx1, max(arrayLength(&buf2), 1u) - 1u)]; }
        default: {}
    }
    let w1 = r1;

    let idx2 = base_dword + 2u;
    var r2: u32 = 0u;
    switch (sel) {
        case 0u: { r2 = buf0[min(idx2, max(arrayLength(&buf0), 1u) - 1u)]; }
        case 1u: { r2 = buf1[min(idx2, max(arrayLength(&buf1), 1u) - 1u)]; }
        case 2u: { r2 = buf2[min(idx2, max(arrayLength(&buf2), 1u) - 1u)]; }
        default: {}
    }
    let w2 = r2;

    let idx3 = base_dword + 3u;
    var r3: u32 = 0u;
    switch (sel) {
        case 0u: { r3 = buf0[min(idx3, max(arrayLength(&buf0), 1u) - 1u)]; }
        case 1u: { r3 = buf1[min(idx3, max(arrayLength(&buf1), 1u) - 1u)]; }
        case 2u: { r3 = buf2[min(idx3, max(arrayLength(&buf2), 1u) - 1u)]; }
        default: {}
    }
    let w3 = r3;

    out_buf[0u] = w0;
    out_buf[1u] = w1;
    out_buf[2u] = w2;
    out_buf[3u] = w3;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    let func = &module.entry_points[0].function;
    assert_eq!(
        count_switches_in_block(&func.body),
        1,
        "4 consecutive identical dispatched `Switch` loads must merge into 1:\n{wgsl}"
    );
}

#[test]
fn stage3_blocks_merge_on_return_break_continue_and_barriers() {
    // 1. Return in `a1`
    let src_return = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cond = gid.x == 0u;
    if (cond) {
        out_buf[0u] = in_buf[0u];
        return;
    } else {
        out_buf[0u] = 1u;
    }
    if (cond) {
        out_buf[1u] = 2u;
    } else {
        out_buf[1u] = 3u;
    }
}
"#;
    let mut m_ret = parse_wgsl(src_return);
    let _ = optimize_module(&mut m_ret);
    let wgsl_ret = validate_scopes_and_roundtrip_wgsl(&m_ret);
    // Note: `dead_branch` records `cond == false` after an always-returning `accept` and folds the
    // second `if` to its `reject` branch — either way `out_buf[1u] = 2u` must NEVER be merged into
    // `accept` after `return`!
    assert!(
        !wgsl_ret.contains("out_buf[1u] = 2u"),
        "second branch accept must never run when first accept returns:\n{wgsl_ret}"
    );

    // 2. Conditional `break` inside `a1` inside a loop (cannot fold away in `dead_branch`!)
    let src_break = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i: u32 = 0u;
    loop {
        if (i >= 4u) {
            break;
        }
        let cond = in_buf[i] == 0u;
        if (cond) {
            out_buf[i] = 10u;
            if (gid.x == 7u) {
                break;
            }
        } else {
            out_buf[i] = 20u;
        }
        if (cond) {
            out_buf[i + 4u] = 30u;
        } else {
            out_buf[i + 4u] = 40u;
        }
        i = i + 1u;
    }
}
"#;
    let mut m_brk = parse_wgsl(src_break);
    let _ = optimize_module(&mut m_brk);
    let wgsl_brk = validate_scopes_and_roundtrip_wgsl(&m_brk);
    // Expected `If`s inside loop: loop exit `i >= 4u`, first `if (cond)`, inner `if (gid.x == 7u)`,
    // second `if (cond)` -> 4 total (the two `if (cond)` MUST NOT merge!).
    assert_eq!(
        count_ifs_in_block(&m_brk.entry_points[0].function.body),
        4,
        "must NOT merge `If` when `a1` contains a nested `break`:\n{wgsl_brk}"
    );

    // 3. Conditional `continue` inside `a1` inside a loop
    let src_cont = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var i: u32 = 0u;
    loop {
        if (i >= 4u) {
            break;
        }
        let cond = in_buf[i] == 0u;
        if (cond) {
            out_buf[i] = 10u;
            if (gid.x == 7u) {
                i = i + 1u;
                continue;
            }
        } else {
            out_buf[i] = 20u;
        }
        if (cond) {
            out_buf[i + 4u] = 30u;
        } else {
            out_buf[i + 4u] = 40u;
        }
        i = i + 1u;
    }
}
"#;
    let mut m_cont = parse_wgsl(src_cont);
    let _ = optimize_module(&mut m_cont);
    let wgsl_cont = validate_scopes_and_roundtrip_wgsl(&m_cont);
    assert_eq!(
        count_ifs_in_block(&m_cont.entry_points[0].function.body),
        4,
        "must NOT merge `If` when `a1` contains a nested `continue`:\n{wgsl_cont}"
    );

    // 4. `workgroupBarrier()` inside `a1`
    let src_barrier = r#"
@group(0) @binding(0) var<storage, read> in_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cond = in_buf[0u] == 0u;
    if (cond) {
        out_buf[gid.x] = 1u;
        workgroupBarrier();
    } else {
        out_buf[gid.x] = 2u;
    }
    if (cond) {
        out_buf[gid.x + 64u] = 3u;
    } else {
        out_buf[gid.x + 64u] = 4u;
    }
}
"#;
    let mut m_bar = parse_wgsl(src_barrier);
    let _ = optimize_module(&mut m_bar);
    let wgsl_bar = validate_scopes_and_roundtrip_wgsl(&m_bar);
    assert_eq!(
        count_ifs_in_block(&m_bar.entry_points[0].function.body),
        2,
        "must NOT merge `If` when `a1` contains `workgroupBarrier()`:\n{wgsl_bar}"
    );
}

#[test]
fn stage3_does_not_hoist_intervening_load_of_mutated_local() {
    // Intervening `let loaded = tmp;` reads a local mutated in `If #1` AND is consumed inside
    // `If #2` (so it can NEITHER be hoisted before `If #1` NOR sunk after `If #2`!).
    let src_used = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cond = gid.y == 0u;
    var tmp: u32 = 77u;
    if (cond) {
        tmp = buf0[gid.x];
    } else {
        tmp = buf1[gid.x];
    }
    let loaded = tmp;
    if (cond) {
        out_buf[0u] = loaded + 1u;
    } else {
        out_buf[0u] = loaded + 2u;
    }
}
"#;
    let mut m_used = parse_wgsl(src_used);
    let _ = optimize_module(&mut m_used);
    let wgsl_used = validate_scopes_and_roundtrip_wgsl(&m_used);
    assert_eq!(
        count_ifs_in_block(&m_used.entry_points[0].function.body),
        2,
        "must NOT hoist intervening Load of local mutated in `a1` when used by `a2`:\n{wgsl_used}"
    );

    // Also verify runtime value: `gid.y == 0` -> `tmp = buf0[0] = 42`, `out_buf[0] = 43` (NOT 78!).
    let out = eval_compute_entry_point(&m_used, [0, 0, 0], &[42], 1);
    assert_eq!(out, vec![43]);

    // Second variant: `loaded = tmp` is NOT used inside `If #2`, BUT `If #2` overwrites `tmp`!
    // Sinking `loaded = tmp` past `If #2` would read the overwritten value, so merge MUST NOT run!
    let src_overwrite = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cond = gid.y == 0u;
    var tmp: u32 = 77u;
    if (cond) {
        tmp = buf0[gid.x];
    } else {
        tmp = buf1[gid.x];
    }
    let loaded = tmp;
    if (cond) {
        tmp = buf0[gid.x + 1u];
    } else {
        tmp = buf1[gid.x + 1u];
    }
    out_buf[0u] = loaded;
    out_buf[1u] = tmp;
}
"#;
    let mut m_ov = parse_wgsl(src_overwrite);
    let _ = optimize_module(&mut m_ov);
    let wgsl_ov = validate_scopes_and_roundtrip_wgsl(&m_ov);
    assert_eq!(
        count_ifs_in_block(&m_ov.entry_points[0].function.body),
        2,
        "must NOT merge when `If #2` overwrites the local loaded between `If #1` and `If #2`:\n{wgsl_ov}"
    );
    let out_ov = eval_compute_entry_point(&m_ov, [0, 0, 0], &[11, 22], 2);
    assert_eq!(out_ov, vec![11, 22]);
}

#[test]
fn stage3_blocks_switch_merge_when_cases_differ() {
    let src = r#"
@group(0) @binding(0) var<storage, read> buf0: array<u32>;
@group(0) @binding(1) var<storage, read> buf1: array<u32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sel = gid.y;
    var r0: u32 = 0u;
    switch (sel) {
        case 0u: { r0 = buf0[gid.x]; }
        default: {}
    }
    var r1: u32 = 0u;
    switch (sel) {
        case 0u: { r1 = buf0[gid.x + 1u]; }
        case 1u: { r1 = buf1[gid.x + 1u]; }
        default: {}
    }
    out_buf[0u] = r0;
    out_buf[1u] = r1;
}
"#;

    let mut module = parse_wgsl(src);
    let _ = optimize_module(&mut module);
    let wgsl = validate_scopes_and_roundtrip_wgsl(&module);

    assert_eq!(
        count_switches_in_block(&module.entry_points[0].function.body),
        2,
        "switches with different case sets must NOT merge:\n{wgsl}"
    );
}
