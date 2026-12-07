//! Non-short-circuit boolean operators: `a || b` -> `a | b`, `a && b` -> `a & b` (`#2419`).
//!
//! Tint lowers every WGSL `||` / `&&` to an `if`/`else` that writes a fresh `bool` function-scope
//! `var` (`v = true` / `v = rhs`), so each one becomes a branch diamond and an alloca in the HLSL
//! that DXC then has to clean up. The translator emits thousands of them per large compute shader,
//! mostly in `v_mul_legacy_f32`'s `select(a * b, 0f, (a == 0f) || (b == 0f))` and in bounds
//! guards. WGSL's `|` / `&` on `bool` evaluate both operands and give the same value, and Tint
//! keeps them as flat HLSL `|` / `&`.
//!
//! The rewrite is exact on Naga IR: both operands of a `Binary` are expression handles that Naga
//! evaluates where they are emitted, not inside the operator, and WGSL expressions cannot trap
//! (division by zero and out-of-bounds accesses are defined), so short-circuiting never skips an
//! observable effect. It also never makes control flow less uniform for Tint's analysis.
//!
//! It runs after `optimize_module`, whose passes match `LogicalAnd` / `LogicalOr` patterns.

use naga::{BinaryOperator, Expression, Function, Module};

/// Rewrites every `LogicalAnd` / `LogicalOr` in `func` to `And` / `InclusiveOr`; returns the count.
pub fn lower_function_logical_ops_to_bitwise(func: &mut Function) -> usize {
    let mut rewritten = 0;
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::Binary { op, .. } = expr {
            let bitwise = match *op {
                BinaryOperator::LogicalAnd => BinaryOperator::And,
                BinaryOperator::LogicalOr => BinaryOperator::InclusiveOr,
                _ => continue,
            };
            *op = bitwise;
            rewritten += 1;
        }
    }
    rewritten
}

/// [`lower_function_logical_ops_to_bitwise`] over every entry point and helper function.
pub fn lower_module_logical_ops_to_bitwise(module: &mut Module) -> usize {
    let mut rewritten = 0;
    for ep in &mut module.entry_points {
        rewritten += lower_function_logical_ops_to_bitwise(&mut ep.function);
    }
    for (_, func) in module.functions.iter_mut() {
        rewritten += lower_function_logical_ops_to_bitwise(func);
    }
    rewritten
}
