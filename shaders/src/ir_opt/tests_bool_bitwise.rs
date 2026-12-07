//! Tests for the `||` / `&&` -> `|` / `&` rewrite (`bool_bitwise`, `#2419`).
//!
//! Naga's WGSL frontend lowers `||` / `&&` into an `if` and a local, so each case parses synthetic
//! WGSL written with `|` / `&` on `bool`, turns those into `LogicalOr` / `LogicalAnd` the way the
//! translator emits them, and checks that the pass restores them. Every module goes through the
//! lexical scope check, the full Naga validator, and a WGSL emit/re-parse round trip.

use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{BinaryOperator, Expression, Function, Module, Scalar, TypeInner};

use super::bool_bitwise::lower_module_logical_ops_to_bitwise;
use super::validate_module_expression_scopes;

fn validate(module: &Module) -> ModuleInfo {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}"))
}

fn validate_and_emit(module: &Module) -> String {
    let info = validate(module);
    let wgsl =
        naga::back::wgsl::write_string(module, &info, WriterFlags::empty()).expect("WGSL emit");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("re-parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    validate(&reparsed);
    wgsl
}

/// Turns `bool & bool` / `bool | bool` into `LogicalAnd` / `LogicalOr`; returns the count.
fn to_logical(func: &mut Function, info: &naga::valid::FunctionInfo, module: &Module) -> usize {
    let mut n = 0;
    let handles: Vec<_> = func.expressions.iter().map(|(h, _)| h).collect();
    for h in handles {
        let Expression::Binary { op, left, .. } = func.expressions[h] else {
            continue;
        };
        let is_bool = *info[left].ty.inner_with(&module.types) == TypeInner::Scalar(Scalar::BOOL);
        let logical = match op {
            BinaryOperator::And if is_bool => BinaryOperator::LogicalAnd,
            BinaryOperator::InclusiveOr if is_bool => BinaryOperator::LogicalOr,
            _ => continue,
        };
        if let Expression::Binary { op, .. } = &mut func.expressions[h] {
            *op = logical;
            n += 1;
        }
    }
    n
}

/// Returns (logical ops planted, ops rewritten by the pass, WGSL before, WGSL after).
fn run(src: &str) -> (usize, usize, String, String) {
    let mut module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("parse failed:\n{}", e.emit_to_string(src)));
    let info = validate(&module);
    let mut planted = 0;
    let fn_handles: Vec<_> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let mut func = module.functions[fh].clone();
        planted += to_logical(&mut func, &info[fh], &module);
        module.functions[fh] = func;
    }
    for i in 0..module.entry_points.len() {
        let mut func = module.entry_points[i].function.clone();
        planted += to_logical(&mut func, info.get_entry_point(i), &module);
        module.entry_points[i].function = func;
    }
    let before = validate_and_emit(&module);
    let rewritten = lower_module_logical_ops_to_bitwise(&mut module);
    (planted, rewritten, before, validate_and_emit(&module))
}

const HEADER: &str = "@group(0) @binding(0) var<storage, read_write> buf: array<f32>;\n\
    @group(0) @binding(1) var<storage, read_write> ubuf: array<u32>;\n";

#[test]
fn legacy_mul_guard_uses_bitwise_or() {
    let (planted, rewritten, before, wgsl) = run(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let a = buf[g.x];
    let b = buf[g.x + 1u];
    buf[g.x] = select(a * b, 0f, (a == 0f) | (b == 0f));
}}
"
    ));
    assert_eq!((planted, rewritten), (1, 1));
    assert!(before.contains("((a == 0f) || (b == 0f))"), "{before}");
    assert!(wgsl.contains("select((a * b), 0f, ((a == 0f) | (b == 0f)))"), "{wgsl}");
    assert!(!wgsl.contains("||"), "{wgsl}");
}

#[test]
fn bounds_guard_and_nested_mix_use_bitwise_ops() {
    let (planted, rewritten, before, wgsl) = run(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let n = arrayLength(&ubuf);
    let i = g.x * 4u;
    let ok = (i < n) & (i + 3u >= i);
    let w = select(0u, ubuf[min(i, n - 1u)], ok);
    if (ok & ((w == 0u) | !(g.y > 2u))) {{
        ubuf[i] = w + 1u;
    }}
}}
"
    ));
    assert_eq!((planted, rewritten), (3, 3));
    assert!(before.contains("&&") && before.contains("||"), "{before}");
    assert!(!wgsl.contains("&&") && !wgsl.contains("||"), "{wgsl}");
    assert!(wgsl.contains("((i < n) & ((i + 3u) >= i))"), "{wgsl}");
    assert!(wgsl.contains("(ok & ((w == 0u) | !((g.y > 2u))))"), "{wgsl}");
}

#[test]
fn helper_functions_are_rewritten_and_integer_ops_kept() {
    let (planted, rewritten, _, wgsl) = run(&format!(
        "{HEADER}fn either_zero(a: f32, b: f32) -> bool {{
    return (a == 0f) | (b == 0f);
}}
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    let m = ubuf[g.x] & 255u;
    let z = either_zero(buf[g.x], f32(m | 1u));
    ubuf[g.x] = select(m, 0u, z & (g.x != 0u));
}}
"
    ));
    assert_eq!((planted, rewritten), (2, 2));
    assert!(wgsl.contains("return ((a == 0f) | (b == 0f));"), "{wgsl}");
    assert!(wgsl.contains("& 255u)") && wgsl.contains("(m | 1u)"), "{wgsl}");
    assert!(!wgsl.contains("&&") && !wgsl.contains("||"), "{wgsl}");
}

#[test]
fn module_without_logical_ops_is_unchanged() {
    let (planted, rewritten, before, wgsl) = run(&format!(
        "{HEADER}@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
    ubuf[g.x] = (ubuf[g.x] & 7u) | (g.y ^ 1u);
}}
"
    ));
    assert_eq!((planted, rewritten), (0, 0));
    assert_eq!(before, wgsl);
}
