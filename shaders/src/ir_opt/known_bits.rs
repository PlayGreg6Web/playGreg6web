//! Sound, bit-exact known-zero-bits analysis for scalar `u32` expressions and non-escaped
//! `LocalVariable`s.
//!
//! For each expression handle `h` of type `Scalar::U32`, bit `i` of `expr_zero[h.index()]` is `1`
//! ONLY when bit `i` of `h` is provably `0` in all executions (e.g. `exec_mask`, `select(0u, 1u, c)`,
//! `u32(bool)`, `x & mask`, `x >> k`, `x << k`, `countOneBits(x)`).
//!
//! Uses a bounded monotone greatest-fixpoint iteration over non-escaped `u32` locals (`Tarski`
//! soundness): if any local does not stabilize within [`MAX_KNOWN_BITS_ITERS`], all non-converged
//! locals conservatively fall back to `0` (no bits assumed zero) before a final re-evaluation.

use std::collections::HashSet;

use naga::{
    BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable, MathFunction,
    Scalar, ScalarKind, Statement, TypeInner,
};

use super::ModuleContext;
use super::ir_helpers::{compute_escaped_locals, compute_local_ptr_origins};

const MAX_KNOWN_BITS_ITERS: usize = 16;

/// Known-zero bitmasks for all expressions and non-escaped scalar `u32` locals in a [`Function`].
pub(super) struct KnownZeroBits {
    pub(super) expr_zero: Vec<u32>,
    pub(super) local_zero: Vec<u32>,
}

impl KnownZeroBits {
    #[inline]
    pub(super) fn local(&self, lv: Handle<LocalVariable>) -> u32 {
        self.local_zero.get(lv.index()).copied().unwrap_or(0)
    }

    /// Returns `true` iff non-escaped `u32` local `lv` is provably always `0u` or `1u`.
    #[inline]
    pub(super) fn is_bool_u32_local(&self, lv: Handle<LocalVariable>) -> bool {
        (self.local(lv) & !1u32) == !1u32
    }
}

/// Bitmask of all bits strictly above the highest set bit of `max_val` (all guaranteed zero for
/// any `u32 <= max_val`).
#[inline]
const fn leading_zero_mask(max_val: u32) -> u32 {
    let lz = max_val.leading_zeros();
    if lz == 32 {
        u32::MAX
    } else if lz == 0 {
        0
    } else {
        !(u32::MAX >> lz)
    }
}

/// Evaluate known-zero bitmask for a single `Scalar::U32` expression given already-computed
/// `expr_zero` for all lower handles and current `local_zero` for locals.
#[inline]
fn eval_expr_known_zero(
    ctx: &ModuleContext<'_>,
    func: &Function,
    resolved: &[Option<TypeInner>],
    expr_zero: &[u32],
    local_zero: &[u32],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    h: Handle<Expression>,
) -> u32 {
    if resolved[h.index()].as_ref() != Some(&TypeInner::Scalar(Scalar::U32)) {
        return 0;
    }
    let exprs = &func.expressions;
    match exprs[h] {
        Expression::Literal(Literal::U32(k)) => !k,
        Expression::ZeroValue(ty) => {
            if ctx.types[ty].inner == TypeInner::Scalar(Scalar::U32) {
                u32::MAX
            } else {
                0
            }
        }
        Expression::Load { pointer } => match exprs[pointer] {
            Expression::LocalVariable(lv) if !escaped_locals.contains(&lv) => {
                local_zero[lv.index()]
            }
            _ => 0,
        },
        Expression::Binary { op, left, right } => {
            let l_is_u32 = resolved[left.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::U32));
            let r_is_u32 =
                resolved[right.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::U32));
            if !l_is_u32 || !r_is_u32 {
                return 0;
            }
            let l_kz = expr_zero[left.index()];
            let r_kz = expr_zero[right.index()];
            match op {
                BinaryOperator::And => l_kz | r_kz,
                BinaryOperator::InclusiveOr => l_kz & r_kz,
                BinaryOperator::ShiftRight => {
                    if let Expression::Literal(Literal::U32(k)) = exprs[right]
                        && k < 32
                    {
                        if k == 0 {
                            l_kz
                        } else {
                            (l_kz >> k) | !(u32::MAX >> k)
                        }
                    } else {
                        0
                    }
                }
                BinaryOperator::ShiftLeft => {
                    if let Expression::Literal(Literal::U32(k)) = exprs[right]
                        && k < 32
                    {
                        if k == 0 {
                            l_kz
                        } else {
                            (l_kz << k) | !(u32::MAX << k)
                        }
                    } else {
                        0
                    }
                }
                BinaryOperator::Add => {
                    let max_l = !l_kz;
                    let max_r = !r_kz;
                    let hi_zeros = max_l.checked_add(max_r).map_or(0, leading_zero_mask);
                    // Preserve common trailing zero bits (e.g. aligned addresses + aligned offsets).
                    let tz = l_kz.trailing_ones().min(r_kz.trailing_ones());
                    let lo_zeros = if tz == 32 {
                        u32::MAX
                    } else if tz == 0 {
                        0
                    } else {
                        (1u32 << tz) - 1
                    };
                    hi_zeros | lo_zeros
                }
                BinaryOperator::Divide => {
                    if let Expression::Literal(Literal::U32(k)) = exprs[right]
                        && k > 0
                    {
                        leading_zero_mask((!l_kz) / k)
                    } else {
                        0
                    }
                }
                BinaryOperator::Modulo => {
                    if let Expression::Literal(Literal::U32(k)) = exprs[right]
                        && k > 0
                    {
                        leading_zero_mask((k - 1).min(!l_kz))
                    } else {
                        0
                    }
                }
                _ => 0,
            }
        }
        Expression::Select { accept, reject, .. } => {
            expr_zero[accept.index()] & expr_zero[reject.index()]
        }
        Expression::As {
            expr,
            kind: ScalarKind::Uint,
            convert: Some(4),
        } => {
            if resolved[expr.index()].as_ref() == Some(&TypeInner::Scalar(Scalar::BOOL)) {
                !1u32
            } else {
                0
            }
        }
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            ..
        } => match fun {
            MathFunction::CountOneBits
            | MathFunction::CountLeadingZeros
            | MathFunction::CountTrailingZeros => !0x3Fu32,
            MathFunction::Min => {
                if let Some(b) = arg1 {
                    leading_zero_mask((!expr_zero[arg.index()]).min(!expr_zero[b.index()]))
                } else {
                    0
                }
            }
            MathFunction::Max => {
                if let Some(b) = arg1 {
                    leading_zero_mask((!expr_zero[arg.index()]).max(!expr_zero[b.index()]))
                } else {
                    0
                }
            }
            MathFunction::Clamp => {
                if let (Some(lo), Some(hi)) = (arg1, arg2)
                    && let (
                        Expression::Literal(Literal::U32(lo_v)),
                        Expression::Literal(Literal::U32(hi_v)),
                    ) = (&exprs[lo], &exprs[hi])
                    && lo_v <= hi_v
                {
                    leading_zero_mask((!expr_zero[arg.index()]).min(*hi_v))
                } else {
                    0
                }
            }
            MathFunction::ExtractBits => {
                if let Some(cnt_h) = arg2
                    && let Expression::Literal(Literal::U32(c)) = exprs[cnt_h]
                    && c < 32
                {
                    if c == 0 {
                        u32::MAX
                    } else {
                        !((1u32 << c) - 1)
                    }
                } else {
                    0
                }
            }
            _ => 0,
        },
        _ => 0,
    }
}

fn collect_local_stores(
    block: &Block,
    func: &Function,
    local_origins: &[Option<Handle<LocalVariable>>],
    escaped_locals: &HashSet<Handle<LocalVariable>>,
    has_partial_store: &mut [bool],
    store_vals: &mut [Vec<Handle<Expression>>],
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Store { pointer, value } => {
                if let Some(lv) = local_origins[pointer.index()]
                    && !escaped_locals.contains(&lv)
                {
                    if matches!(func.expressions[*pointer], Expression::LocalVariable(_)) {
                        store_vals[lv.index()].push(*value);
                    } else {
                        has_partial_store[lv.index()] = true;
                    }
                }
            }
            Statement::Block(inner) => collect_local_stores(
                inner,
                func,
                local_origins,
                escaped_locals,
                has_partial_store,
                store_vals,
            ),
            Statement::If { accept, reject, .. } => {
                collect_local_stores(
                    accept,
                    func,
                    local_origins,
                    escaped_locals,
                    has_partial_store,
                    store_vals,
                );
                collect_local_stores(
                    reject,
                    func,
                    local_origins,
                    escaped_locals,
                    has_partial_store,
                    store_vals,
                );
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    collect_local_stores(
                        &c.body,
                        func,
                        local_origins,
                        escaped_locals,
                        has_partial_store,
                        store_vals,
                    );
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                collect_local_stores(
                    body,
                    func,
                    local_origins,
                    escaped_locals,
                    has_partial_store,
                    store_vals,
                );
                collect_local_stores(
                    continuing,
                    func,
                    local_origins,
                    escaped_locals,
                    has_partial_store,
                    store_vals,
                );
            }
            _ => {}
        }
    }
}

/// Compute sound known-zero bitmasks for every scalar `u32` expression and non-escaped scalar `u32`
/// local variable in `func`, reusing an already-computed `resolved` type table.
pub(super) fn compute_known_zero_bits_with_types(
    ctx: &ModuleContext<'_>,
    func: &Function,
    resolved: &[Option<TypeInner>],
) -> KnownZeroBits {
    let n = func.expressions.len();
    let num_locals = func.local_variables.len();
    let mut expr_zero = vec![0u32; n];
    let mut local_zero = vec![0u32; num_locals];

    if n == 0 {
        return KnownZeroBits {
            expr_zero,
            local_zero,
        };
    }

    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);

    let mut has_partial_store = vec![false; num_locals];
    let mut store_vals: Vec<Vec<Handle<Expression>>> = vec![Vec::new(); num_locals];
    if num_locals > 0 {
        collect_local_stores(
            &func.body,
            func,
            &local_origins,
            &escaped_locals,
            &mut has_partial_store,
            &mut store_vals,
        );
    }

    // Track which locals are eligible for greatest-fixpoint known-zero tracking.
    let mut eligible = vec![false; num_locals];
    let mut any_eligible = false;
    for (lv, local) in func.local_variables.iter() {
        let idx = lv.index();
        if !escaped_locals.contains(&lv)
            && !has_partial_store[idx]
            && ctx.types[local.ty].inner == TypeInner::Scalar(Scalar::U32)
        {
            eligible[idx] = true;
            local_zero[idx] = u32::MAX;
            any_eligible = true;
        }
    }

    let eval_all = |expr_zero: &mut [u32], local_zero: &[u32]| {
        for (h, _) in func.expressions.iter() {
            expr_zero[h.index()] = eval_expr_known_zero(
                ctx,
                func,
                resolved,
                expr_zero,
                local_zero,
                &escaped_locals,
                h,
            );
        }
    };

    if !any_eligible {
        eval_all(&mut expr_zero, &local_zero);
        return KnownZeroBits {
            expr_zero,
            local_zero,
        };
    }

    let mut converged = false;
    let mut changed_locals = vec![false; num_locals];

    for _ in 0..MAX_KNOWN_BITS_ITERS {
        eval_all(&mut expr_zero, &local_zero);
        let mut any_changed = false;
        changed_locals.fill(false);

        for (lv, local) in func.local_variables.iter() {
            let idx = lv.index();
            if !eligible[idx] {
                continue;
            }
            let mut next_kz = match local.init {
                None => u32::MAX, // WGSL zero-initializes uninitialized `var`s.
                Some(init_h) => expr_zero[init_h.index()],
            };
            for &val_h in &store_vals[idx] {
                next_kz &= expr_zero[val_h.index()];
                if next_kz == 0 {
                    break;
                }
            }
            // Enforce monotone descent (`next_kz <= local_zero[idx]` bitwise).
            next_kz &= local_zero[idx];
            if next_kz != local_zero[idx] {
                local_zero[idx] = next_kz;
                changed_locals[idx] = true;
                any_changed = true;
            }
        }

        if !any_changed {
            converged = true;
            break;
        }
    }

    if !converged {
        // Sound fallback: drop every still-shrinking local to `0` and converge to a true fixpoint.
        for _ in 0..4 {
            for idx in 0..num_locals {
                if changed_locals[idx] {
                    local_zero[idx] = 0;
                }
            }
            eval_all(&mut expr_zero, &local_zero);
            let mut any_changed = false;
            changed_locals.fill(false);
            for (lv, local) in func.local_variables.iter() {
                let idx = lv.index();
                if !eligible[idx] || local_zero[idx] == 0 {
                    continue;
                }
                let mut next_kz = match local.init {
                    None => u32::MAX,
                    Some(init_h) => expr_zero[init_h.index()],
                };
                for &val_h in &store_vals[idx] {
                    next_kz &= expr_zero[val_h.index()];
                }
                next_kz &= local_zero[idx];
                if next_kz != local_zero[idx] {
                    local_zero[idx] = 0;
                    changed_locals[idx] = true;
                    any_changed = true;
                }
            }
            if !any_changed {
                converged = true;
                break;
            }
        }
        if !converged {
            local_zero.fill(0);
            eval_all(&mut expr_zero, &local_zero);
        }
    }

    KnownZeroBits {
        expr_zero,
        local_zero,
    }
}
