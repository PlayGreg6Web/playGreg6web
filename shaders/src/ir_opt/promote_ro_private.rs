//! Module-scope read-only `var<private>` promotion (`#2419`).
//!
//! Detects `AddressSpace::Private` module-scope globals (`module.global_variables`) that:
//! 1. Have a compile-time constant initializer (`init.is_some()` with no `Override` or non-const
//!    global expressions, and a constructible non-atomic value type).
//! 2. Are NEVER written to and NEVER escape by pointer anywhere in any entry point or helper
//!    function (zero `Statement::Store`, `Statement::Atomic`, `Statement::Call` pointer arguments,
//!    `Statement::WorkGroupUniformLoad`, `ArrayLength`, `Cooperative*`, `RayQuery*`, etc. targeting
//!    any pointer derived from that global via `Access`/`AccessIndex`).
//!
//! For every qualifying read-only private global:
//! - Constant-indexed `Expression::Load` reads (e.g. `pg6_rodata_0[2]` or scalar reads) are folded
//!   directly to their exact scalar `Literal` / `ZeroValue` / `Constant` expression.
//! - Any remaining dynamic-indexed or composite reads promote the global to a named module-scope
//!   `Constant` (`const pg6_rodata_0: array<u32, N> = ...;`) and rewrite `GlobalVariable(g)` ->
//!   `Constant(c)` with `Load { pointer }` bypassed to the value expression `pointer`.
//! - The promoted `var<private>` global becomes unreachable and is subsequently removed by
//!   `dead_module_items::prune_dead_module_items`.

use std::collections::HashSet;

use naga::{
    AddressSpace, ArraySize, Constant, Expression, Function, GlobalVariable, Handle, Literal,
    Module, Scalar, ScalarKind, Span, Type, TypeInner, UniqueArena,
};

use super::IrOptStats;
use super::compact::compact_live_expressions_and_emits;
use super::ir_helpers::{
    StmtRef, remap_block_exprs, remap_expr_children, resolve_remap, visit_block_stmt_exprs,
    visit_expr_children,
};

/// Summary counters for [`promote_readonly_private_globals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PromoteRoPrivateStats {
    /// Number of read-only `var<private>` globals promoted to `const` / folded away.
    pub globals_promoted: usize,
    /// Number of constant-indexed `Load` reads folded directly to scalar/zero constant values.
    pub const_reads_folded: usize,
    /// Number of dynamic/composite `Load` reads rewritten to `Expression::Constant` value accesses.
    pub dynamic_reads_promoted: usize,
}

fn is_promotable_type(types: &UniqueArena<Type>, ty: Handle<Type>, depth: usize) -> bool {
    if depth > 32 {
        return false;
    }
    match types[ty].inner {
        TypeInner::Scalar(_) | TypeInner::Vector { .. } | TypeInner::Matrix { .. } => true,
        TypeInner::Array { base, size: ArraySize::Constant(_), .. } => {
            is_promotable_type(types, base, depth + 1)
        }
        TypeInner::Struct { ref members, .. } => {
            members.iter().all(|m| is_promotable_type(types, m.ty, depth + 1))
        }
        _ => false,
    }
}

/// Verify that `init` in `module.global_expressions` is a fully-evaluated compile-time constant
/// expression acceptable as `Constant.init` by Naga's validator (no `Override`, no abstract
/// literals, no non-finite floats).
fn is_valid_constant_init(module: &Module, init: Handle<Expression>) -> bool {
    let mut visited: HashSet<Handle<Expression>> = HashSet::new();
    let mut stack = vec![init];
    while let Some(h) = stack.pop() {
        if !visited.insert(h) {
            continue;
        }
        let Ok(expr) = module.global_expressions.try_get(h) else {
            return false;
        };
        match *expr {
            Expression::Literal(Literal::F32(f)) if !f.is_finite() => return false,
            Expression::Literal(Literal::F64(f)) if !f.is_finite() => return false,
            Expression::Literal(Literal::F16(f)) if !f.is_finite() => return false,
            Expression::Literal(Literal::AbstractInt(_) | Literal::AbstractFloat(_)) => {
                return false;
            }
            Expression::Literal(_) => {}
            Expression::Constant(c) => match module.constants.try_get(c) {
                Ok(constant) => stack.push(constant.init),
                Err(_) => return false,
            },
            Expression::ZeroValue(ty) => {
                if !is_promotable_type(&module.types, ty, 0) {
                    return false;
                }
            }
            Expression::Compose { ty, ref components } => {
                if !is_promotable_type(&module.types, ty, 0) {
                    return false;
                }
                stack.extend_from_slice(components);
            }
            Expression::Splat { value, .. } => stack.push(value),
            _ => return false,
        }
    }
    true
}

fn compute_global_ptr_origins(func: &Function) -> Vec<Option<Handle<GlobalVariable>>> {
    let mut origins = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        origins[h.index()] = match *expr {
            Expression::GlobalVariable(g) => Some(g),
            Expression::Access { base, .. } | Expression::AccessIndex { base, .. } => {
                origins[base.index()]
            }
            _ => None,
        };
    }
    origins
}

fn scan_function_global_uses(
    func: &Function,
    origins: &[Option<Handle<GlobalVariable>>],
    disqualified: &mut [bool],
    has_load: &mut [bool],
) {
    let mark = |h: Handle<Expression>, disq: &mut [bool]| {
        if let Some(g) = origins[h.index()] {
            disq[g.index()] = true;
        }
    };
    for (_, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(_) | Expression::AccessIndex { .. } => {}
            Expression::Access { index, .. } => mark(index, disqualified),
            Expression::Load { pointer } => {
                if let Some(g) = origins[pointer.index()] {
                    has_load[g.index()] = true;
                }
            }
            ref other => visit_expr_children(other, |c| mark(c, disqualified)),
        }
    }
    for (_, local) in func.local_variables.iter() {
        if let Some(init_h) = local.init {
            mark(init_h, disqualified);
        }
    }
    visit_block_stmt_exprs(&func.body, false, |ev| {
        if let StmtRef::Expr(h) = ev {
            mark(h, disqualified);
        }
    });
}

fn scalar_zero_literal(scalar: Scalar) -> Option<Literal> {
    match (scalar.kind, scalar.width) {
        (ScalarKind::Uint, 4) => Some(Literal::U32(0)),
        (ScalarKind::Sint, 4) => Some(Literal::I32(0)),
        (ScalarKind::Float, 4) => Some(Literal::F32(0.0)),
        (ScalarKind::Bool, _) => Some(Literal::Bool(false)),
        (ScalarKind::Uint, 8) => Some(Literal::U64(0)),
        (ScalarKind::Sint, 8) => Some(Literal::I64(0)),
        (ScalarKind::Float, 8) => Some(Literal::F64(0.0)),
        _ => None,
    }
}

/// If `pointer` is a purely constant index chain (`GlobalVariable(g)` + zero or more
/// `AccessIndex` / constant-literal `Access`), evaluate that path inside `gv.init` and return a
/// pre-emitted function `Expression` (`Literal`, `ZeroValue`, or `Constant`) when exact.
fn try_fold_const_load(
    module: &Module,
    func: &Function,
    mut ptr: Handle<Expression>,
    target_g: Handle<GlobalVariable>,
) -> Option<Expression> {
    let mut indices: Vec<u32> = Vec::new();
    for _ in 0..32 {
        match func.expressions[ptr] {
            Expression::GlobalVariable(g) if g == target_g => break,
            Expression::AccessIndex { base, index } => {
                indices.push(index);
                ptr = base;
            }
            Expression::Access { base, index } => {
                let const_idx = match func.expressions[index] {
                    Expression::Literal(Literal::U32(u)) => u,
                    Expression::Literal(Literal::I32(i)) if i >= 0 => i as u32,
                    _ => return None,
                };
                indices.push(const_idx);
                ptr = base;
            }
            _ => return None,
        }
    }
    if !matches!(func.expressions[ptr], Expression::GlobalVariable(g) if g == target_g) {
        return None;
    }
    indices.reverse();

    let gv = &module.global_variables[target_g];
    let mut cur_expr = gv.init?;
    let mut cur_ty = gv.ty;
    let mut cur_zero = false;

    let unwrap_const = |mut e: Handle<Expression>, mut ty: Handle<Type>| {
        for _ in 0..16 {
            if let Expression::Constant(c) = module.global_expressions[e] {
                e = module.constants[c].init;
                ty = module.constants[c].ty;
            } else {
                break;
            }
        }
        (e, ty)
    };

    (cur_expr, cur_ty) = unwrap_const(cur_expr, cur_ty);
    if let Expression::ZeroValue(zty) = module.global_expressions[cur_expr] {
        cur_zero = true;
        cur_ty = zty;
    }

    for (step, &idx) in indices.iter().enumerate() {
        let is_last = step + 1 == indices.len();
        if cur_zero {
            match module.types[cur_ty].inner {
                TypeInner::Array { base, size: ArraySize::Constant(len), .. } if idx < len.get() => {
                    cur_ty = base;
                }
                TypeInner::Struct { ref members, .. } if (idx as usize) < members.len() => {
                    cur_ty = members[idx as usize].ty;
                }
                TypeInner::Vector { size, scalar } if idx < size as u32 && is_last => {
                    return scalar_zero_literal(scalar).map(Expression::Literal);
                }
                _ => return None,
            }
            continue;
        }

        match (&module.global_expressions[cur_expr], &module.types[cur_ty].inner) {
            (
                Expression::Compose { components, .. },
                TypeInner::Array { base, size: ArraySize::Constant(len), .. },
            ) if idx < len.get() && (idx as usize) < components.len() => {
                cur_expr = components[idx as usize];
                cur_ty = *base;
            }
            (Expression::Compose { components, .. }, TypeInner::Struct { members, .. })
                if (idx as usize) < members.len() && (idx as usize) < components.len() =>
            {
                cur_expr = components[idx as usize];
                cur_ty = members[idx as usize].ty;
            }
            (Expression::Compose { components, .. }, TypeInner::Vector { size, .. })
                if components.len() == *size as usize
                    && (idx as usize) < components.len()
                    && is_last =>
            {
                cur_expr = components[idx as usize];
            }
            (Expression::Splat { size, value }, TypeInner::Vector { .. })
                if idx < *size as u32 && is_last =>
            {
                cur_expr = *value;
            }
            _ => return None,
        }

        (cur_expr, cur_ty) = unwrap_const(cur_expr, cur_ty);
        if let Expression::ZeroValue(zty) = module.global_expressions[cur_expr] {
            cur_zero = true;
            cur_ty = zty;
        }
    }

    if cur_zero {
        return Some(Expression::ZeroValue(cur_ty));
    }
    match module.global_expressions[cur_expr] {
        Expression::Literal(lit) => Some(Expression::Literal(lit)),
        Expression::ZeroValue(ty) => Some(Expression::ZeroValue(ty)),
        Expression::Constant(c) => Some(Expression::Constant(c)),
        _ => None,
    }
}

fn rewrite_function_for_promoted_globals(
    module: &Module,
    func: &mut Function,
    origins: &[Option<Handle<GlobalVariable>>],
    promoted: &[bool],
    global_consts: &[Option<Handle<Constant>>],
    stats: &mut PromoteRoPrivateStats,
    ir_stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let mut fold_plan: Vec<(Handle<Expression>, Option<Expression>, Handle<Expression>)> = Vec::new();
    let mut touches_promoted = false;
    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g) if promoted[g.index()] => {
                touches_promoted = true;
            }
            Expression::Load { pointer }
                if origins[pointer.index()].is_some_and(|g| promoted[g.index()]) =>
            {
                touches_promoted = true;
                let g = origins[pointer.index()].unwrap();
                let folded = try_fold_const_load(module, func, pointer, g);
                fold_plan.push((h, folded, pointer));
            }
            _ => {}
        }
    }
    if !touches_promoted {
        return;
    }

    let mut remap: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();
    let mut neutralize: Vec<Handle<Expression>> = Vec::new();

    for (load_h, folded, ptr_h) in fold_plan {
        if let Some(folded_expr) = folded {
            // Overwrite `load_h` in place with a pre-emitted constant/literal/zero value so
            // handle indices stay strictly topological (`operand < user`).
            func.expressions[load_h] = folded_expr;
            func.named_expressions.shift_remove(&load_h);
            stats.const_reads_folded += 1;
            ir_stats.constants_folded += 1;
        } else {
            // `ptr_h` is an operand of `load_h` (`ptr_h < load_h`), preserving topological order.
            remap[load_h.index()] = ptr_h;
            neutralize.push(load_h);
            stats.dynamic_reads_promoted += 1;
        }
    }

    // Rewrite `GlobalVariable(g)` -> `Constant(c)` (or neutralize when all reads were folded).
    for (h, expr) in func.expressions.iter_mut() {
        match *expr {
            Expression::GlobalVariable(g) if promoted[g.index()] => {
                if let Some(c) = global_consts[g.index()] {
                    *expr = Expression::Constant(c);
                } else {
                    neutralize.push(h);
                }
            }
            Expression::Access { .. } | Expression::AccessIndex { .. }
                if h.index() < origins.len()
                    && origins[h.index()]
                        .is_some_and(|g| promoted[g.index()] && global_consts[g.index()].is_none()) =>
            {
                neutralize.push(h);
            }
            _ => {}
        }
    }

    for &h in &neutralize {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
        func.named_expressions.shift_remove(&h);
    }

    let map = |h: Handle<Expression>| resolve_remap(&remap, h);
    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, map);
    }
    remap_block_exprs(&mut func.body, false, &map);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = map(*init_h);
        }
    }
    compact_live_expressions_and_emits(func, ir_stats);
}

/// Promote read-only constant-initialized `AddressSpace::Private` globals across `module`.
pub fn promote_readonly_private_globals(
    module: &mut Module,
    ir_stats: &mut IrOptStats,
) -> PromoteRoPrivateStats {
    let mut stats = PromoteRoPrivateStats::default();
    let num_globals = module.global_variables.len();
    if num_globals == 0 {
        return stats;
    }

    let mut disqualified = vec![false; num_globals];
    let mut has_load = vec![false; num_globals];
    for (gh, gv) in module.global_variables.iter() {
        let eligible = gv.space == AddressSpace::Private
            && gv.binding.is_none()
            && is_promotable_type(&module.types, gv.ty, 0)
            && gv.init.is_some_and(|init| is_valid_constant_init(module, init));
        if !eligible {
            disqualified[gh.index()] = true;
        }
    }
    for ep in &module.entry_points {
        for g in ep
            .task_payload
            .into_iter()
            .chain(ep.incoming_ray_payload)
            .chain(ep.mesh_info.as_ref().map(|mi| mi.output_variable))
        {
            disqualified[g.index()] = true;
        }
    }
    if disqualified.iter().all(|&d| d) {
        return stats;
    }

    let ep_origins: Vec<_> = module.entry_points.iter().map(|ep| compute_global_ptr_origins(&ep.function)).collect();
    for (ep, origins) in module.entry_points.iter().zip(&ep_origins) {
        scan_function_global_uses(&ep.function, origins, &mut disqualified, &mut has_load);
    }
    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    let fn_origins: Vec<_> = fn_handles.iter().map(|&fh| compute_global_ptr_origins(&module.functions[fh])).collect();
    for (&fh, origins) in fn_handles.iter().zip(&fn_origins) {
        scan_function_global_uses(&module.functions[fh], origins, &mut disqualified, &mut has_load);
    }

    let promoted: Vec<bool> = (0..num_globals).map(|i| !disqualified[i] && has_load[i]).collect();
    stats.globals_promoted = promoted.iter().filter(|&&p| p).count();
    if stats.globals_promoted == 0 {
        return stats;
    }

    // Only allocate a module-scope `Constant` when at least one load cannot be constant-folded.
    let mut needs_const = vec![false; num_globals];
    let check_needs_const = |func: &Function, origins: &[Option<Handle<GlobalVariable>>], needs: &mut [bool]| {
        for (_, expr) in func.expressions.iter() {
            if let Expression::Load { pointer } = *expr
                && let Some(g) = origins[pointer.index()]
                && promoted[g.index()]
                && !needs[g.index()]
                && try_fold_const_load(module, func, pointer, g).is_none()
            {
                needs[g.index()] = true;
            }
        }
    };
    for (ep, origins) in module.entry_points.iter().zip(&ep_origins) {
        check_needs_const(&ep.function, origins, &mut needs_const);
    }
    for (&fh, origins) in fn_handles.iter().zip(&fn_origins) {
        check_needs_const(&module.functions[fh], origins, &mut needs_const);
    }

    let mut global_consts: Vec<Option<Handle<Constant>>> = vec![None; num_globals];
    let global_handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
    for gh in global_handles {
        let i = gh.index();
        if !promoted[i] || !needs_const[i] {
            continue;
        }
        let gv = &module.global_variables[gh];
        let init_h = gv.init.unwrap();
        let c = match module.global_expressions[init_h] {
            Expression::Constant(c)
                if module.constants[c].ty == gv.ty && module.constants[c].name.is_some() =>
            {
                c
            }
            _ => {
                let name = gv.name.clone().unwrap_or_else(|| format!("pg6_const_priv_{i}"));
                module.constants.append(
                    Constant { name: Some(name), ty: gv.ty, init: init_h },
                    Span::UNDEFINED,
                )
            }
        };
        global_consts[i] = Some(c);
    }

    // Rewrite every entry point and helper function using the precomputed origins.
    for (idx, origins) in ep_origins.iter().enumerate() {
        let mut func = std::mem::take(&mut module.entry_points[idx].function);
        rewrite_function_for_promoted_globals(
            module, &mut func, origins, &promoted, &global_consts, &mut stats, ir_stats,
        );
        module.entry_points[idx].function = func;
    }
    for (&fh, origins) in fn_handles.iter().zip(&fn_origins) {
        let mut func = std::mem::take(&mut module.functions[fh]);
        rewrite_function_for_promoted_globals(
            module, &mut func, origins, &promoted, &global_consts, &mut stats, ir_stats,
        );
        module.functions[fh] = func;
    }

    stats
}
