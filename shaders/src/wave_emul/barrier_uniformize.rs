//! Compute `s_barrier` hoisting & LDS-guard uniformization.
//!
//! RDNA2 compute shaders routinely place `s_barrier` inside:
//! 1. **Two-armed wave-split branches** (`if c { A0; barrier; A1 } else { B0; barrier; B1 }`),
//! 2. **One-armed / asymmetric exec-predicated branches** (`if (in_bounds) { A0; barrier; A1; ... }`,
//!    such as 256-thread LDS tree reductions where out-of-bounds lanes skip the work while active
//!    waves synchronize across LDS), and
//! 3. **LDS-loaded workgroup-uniform guards** (`let f = atomicLoad(&lds[0]); if (f != 0u) { ... }`
//!    or `if (!(z >= hiz)) { break; }` in 128-thread GPU mesh-record writers), where every thread
//!    in the workgroup observes the same LDS value at runtime, yet WGSL/Tint classifies plain
//!    `var<workgroup>` loads and `atomicLoad(&lds[...])` as non-uniform.
//!
//! This module transforms those shapes into 100% standard WGSL 1.0 workgroup-uniform control flow
//! (`workgroupUniformLoad` on a constructible scalar `var<workgroup> _pg6_wg_cond: u32` and hoisted
//! top-level `workgroupBarrier()`s), gated per rewrite by Naga validation and WebGPU's 16 KiB
//! baseline workgroup storage limit.

use std::collections::BTreeSet;

use naga::{
    AddressSpace, BinaryOperator, Binding, Block, BuiltIn, Expression, Function, GlobalVariable,
    Handle, Literal, LocalVariable, Module, Range, Scalar, Span, Statement, Type, TypeInner,
    valid::{Capabilities, ValidationFlags, Validator},
};

use super::ir_analysis::{barriers_are_workgroup_uniform, run_if_uniformity};
use super::types::WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE;

/// Maximum iterative uniformize/split rounds per module to guarantee termination.
const MAX_UNIFORMIZE_ROUNDS: usize = 16;

/// Hoist barriers out of two-armed branches whose arms each contain the same number of top-level
/// barriers and no other barrier:
///
/// `if c { A0; barrier; A1 } else { B0; barrier; B1 }` becomes
/// `if c { A0 } else { B0 }; barrier; if c { A1 } else { B1 }`.
pub(crate) fn split_paired_branch_barriers(module: &mut Module) -> usize {
    let mut split = 0;
    for (_, function) in module.functions.iter_mut() {
        split += split_paired_block(&mut function.body);
    }
    for entry in &mut module.entry_points {
        split += split_paired_block(&mut entry.function.body);
    }
    split
}

/// Iteratively uniformize LDS-derived barrier guards (via `workgroupUniformLoad`) and split
/// one-armed/asymmetric `if` branches containing top-level `Barrier::STORAGE` barriers in compute
/// entry points so `s_barrier`s stay workgroup-uniform under Tint/Dawn instead of being dropped.
///
/// Every rewrite is validated with Naga before committing; if a candidate fails validation (for
/// example due to an SSA expression crossing a split barrier), that specific site is skipped and
/// left intact.
pub(crate) fn uniformize_and_split_barriers(module: &mut Module) -> usize {
    let mut changed_total = 0usize;
    let mut skipped_if_ordinals: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut skipped_split_ordinals: BTreeSet<(usize, usize)> = BTreeSet::new();

    for _ in 0..MAX_UNIFORMIZE_ROUNDS {
        if barriers_are_workgroup_uniform(module) {
            break;
        }
        let mut progress = false;

        for ep_idx in 0..module.entry_points.len() {
            if module.entry_points[ep_idx].stage != naga::ShaderStage::Compute {
                continue;
            }
            if !block_has_storage_barrier(&module.entry_points[ep_idx].function.body) {
                continue;
            }

            // 1. Try uniformizing an LDS-derived `if` guard via `workgroupUniformLoad`.
            if let Some((if_ord, candidate)) =
                try_uniformize_one_lds_guard(module, ep_idx, &skipped_if_ordinals)
            {
                if naga_validates(&candidate) {
                    *module = candidate;
                    changed_total += 1;
                    progress = true;
                    // Ordinals shift after inserting an `if (lane0)` guard; clear skip cache.
                    skipped_if_ordinals.clear();
                    skipped_split_ordinals.clear();
                    break;
                } else {
                    skipped_if_ordinals.insert((ep_idx, if_ord));
                    progress = true;
                    break;
                }
            }

            // 2. Try splitting one-armed / asymmetric `if` blocks that contain top-level
            //    `Barrier::STORAGE` barriers.
            if let Some((if_ord, candidate)) =
                try_split_one_asymmetric_if(module, ep_idx, &skipped_split_ordinals)
            {
                if naga_validates(&candidate) {
                    *module = candidate;
                    changed_total += 1;
                    progress = true;
                    skipped_if_ordinals.clear();
                    skipped_split_ordinals.clear();
                    break;
                } else {
                    skipped_split_ordinals.insert((ep_idx, if_ord));
                    progress = true;
                    break;
                }
            }
        }

        if !progress {
            break;
        }
    }

    changed_total
}

fn naga_validates(module: &Module) -> bool {
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .is_ok()
}

fn block_has_storage_barrier(block: &Block) -> bool {
    for stmt in block.iter() {
        match *stmt {
            Statement::ControlBarrier(flags) if flags.contains(naga::Barrier::STORAGE) => {
                return true;
            }
            Statement::Block(ref inner) => {
                if block_has_storage_barrier(inner) {
                    return true;
                }
            }
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                if block_has_storage_barrier(accept) || block_has_storage_barrier(reject) {
                    return true;
                }
            }
            Statement::Switch { ref cases, .. } => {
                if cases.iter().any(|c| block_has_storage_barrier(&c.body)) {
                    return true;
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                if block_has_storage_barrier(body) || block_has_storage_barrier(continuing) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// Collect for each `Statement::If` in DFS order whether it guards a `Barrier::STORAGE`
/// (either directly inside its arms, or by exiting with `break`/`return`/`kill` while a
/// subsequent sibling statement in the enclosing block contains a `Barrier::STORAGE`).
fn collect_if_guards_barrier(block: &Block, out: &mut Vec<bool>, has_barrier_after: bool) {
    let stmts: Vec<&Statement> = block.iter().collect();
    for (idx, stmt) in stmts.iter().enumerate() {
        let sibling_after_has_barrier = has_barrier_after
            || stmts[idx + 1..]
                .iter()
                .any(|s| stmt_has_storage_barrier(s));
        match **stmt {
            Statement::Block(ref inner) => {
                collect_if_guards_barrier(inner, out, sibling_after_has_barrier);
            }
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                let inside = block_has_storage_barrier(accept) || block_has_storage_barrier(reject);
                let exits_before_barrier = sibling_after_has_barrier
                    && (block_exits_construct(accept) || block_exits_construct(reject));
                out.push(inside || exits_before_barrier);
                collect_if_guards_barrier(accept, out, sibling_after_has_barrier);
                collect_if_guards_barrier(reject, out, sibling_after_has_barrier);
            }
            Statement::Switch { ref cases, .. } => {
                for case in cases {
                    collect_if_guards_barrier(&case.body, out, false);
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                collect_if_guards_barrier(body, out, false);
                collect_if_guards_barrier(continuing, out, false);
            }
            _ => {}
        }
    }
}

fn stmt_has_storage_barrier(stmt: &Statement) -> bool {
    match *stmt {
        Statement::ControlBarrier(flags) => flags.contains(naga::Barrier::STORAGE),
        Statement::Block(ref inner) => block_has_storage_barrier(inner),
        Statement::If {
            ref accept,
            ref reject,
            ..
        } => block_has_storage_barrier(accept) || block_has_storage_barrier(reject),
        Statement::Switch { ref cases, .. } => {
            cases.iter().any(|c| block_has_storage_barrier(&c.body))
        }
        Statement::Loop {
            ref body,
            ref continuing,
            ..
        } => block_has_storage_barrier(body) || block_has_storage_barrier(continuing),
        _ => false,
    }
}

fn block_exits_construct(block: &Block) -> bool {
    block.iter().any(|s| barrier_and_exit(s, false).1)
}

fn estimate_workgroup_bytes(module: &Module) -> u64 {
    let mut total = 0u64;
    for (_, gv) in module.global_variables.iter() {
        if gv.space == AddressSpace::WorkGroup {
            total = total.saturating_add(type_byte_size(module, gv.ty));
        }
    }
    total
}

fn type_byte_size(module: &Module, ty: Handle<Type>) -> u64 {
    match module.types[ty].inner {
        TypeInner::Scalar(s) | TypeInner::Atomic(s) => u64::from(s.width),
        TypeInner::Vector { size, scalar } => u64::from(size as u8) * u64::from(scalar.width),
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            let col_stride = match rows {
                naga::VectorSize::Bi => 2 * u64::from(scalar.width),
                naga::VectorSize::Tri | naga::VectorSize::Quad => 4 * u64::from(scalar.width),
            };
            u64::from(columns as u8) * col_stride
        }
        TypeInner::Array {
            size: naga::ArraySize::Constant(n),
            stride,
            ..
        } => u64::from(n.get()) * u64::from(stride),
        TypeInner::Struct { span, .. } => u64::from(span),
        _ => 4,
    }
}

fn find_lane0_builtin(func: &Function) -> Option<(u32, bool)> {
    // Prefer LocalInvocationIndex (u32), else LocalInvocationId (vec3<u32>).
    for (i, arg) in func.arguments.iter().enumerate() {
        if matches!(arg.binding, Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex))) {
            return Some((i as u32, true));
        }
    }
    for (i, arg) in func.arguments.iter().enumerate() {
        if matches!(arg.binding, Some(Binding::BuiltIn(BuiltIn::LocalInvocationId))) {
            return Some((i as u32, false));
        }
    }
    None
}

fn ensure_wg_cond_global(module: &mut Module) -> Option<(Handle<GlobalVariable>, Handle<Type>)> {
    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    for (h, gv) in module.global_variables.iter() {
        if gv.space == AddressSpace::WorkGroup && gv.name.as_deref() == Some("_pg6_wg_cond") {
            return Some((h, u32_ty));
        }
    }
    if estimate_workgroup_bytes(module).saturating_add(4)
        > u64::from(WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE)
    {
        return None;
    }
    let gv = module.global_variables.append(
        GlobalVariable {
            name: Some("_pg6_wg_cond".into()),
            space: AddressSpace::WorkGroup,
            binding: None,
            ty: u32_ty,
            init: None,
            memory_decorations: naga::MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );
    Some((gv, u32_ty))
}

fn try_uniformize_one_lds_guard(
    module: &Module,
    ep_idx: usize,
    skipped: &BTreeSet<(usize, usize)>,
) -> Option<(usize, Module)> {
    let func = &module.entry_points[ep_idx].function;
    let lane0_arg = find_lane0_builtin(func)?;
    let normal_ifs = run_if_uniformity(module, func, true, false);
    let lds_ifs = run_if_uniformity(module, func, true, true);
    let mut guards = Vec::new();
    collect_if_guards_barrier(&func.body, &mut guards, false);

    if normal_ifs.len() != lds_ifs.len() || normal_ifs.len() != guards.len() {
        return None;
    }

    let target_ord = normal_ifs
        .iter()
        .zip(&lds_ifs)
        .zip(&guards)
        .enumerate()
        .find_map(|(ord, ((&(cf_u, cond_u), &(_l_cf_u, l_cond_u)), &is_guard))| {
            if cf_u && !cond_u && l_cond_u && is_guard && !skipped.contains(&(ep_idx, ord)) {
                Some(ord)
            } else {
                None
            }
        })?;

    let mut candidate = module.clone();
    let (wg_cond_gv, u32_ty) = ensure_wg_cond_global(&mut candidate)?;
    let ep_func = &mut candidate.entry_points[ep_idx].function;
    let mut cur_ord = 0usize;
    let mut body = std::mem::take(&mut ep_func.body);
    let rewrote = rewrite_if_ordinal(
        ep_func,
        &mut body,
        target_ord,
        &mut cur_ord,
        wg_cond_gv,
        u32_ty,
        lane0_arg,
    );
    ep_func.body = body;
    rewrote.then_some((target_ord, candidate))
}

fn rewrite_if_ordinal(
    func: &mut Function,
    block: &mut Block,
    target_ord: usize,
    cur_ord: &mut usize,
    wg_cond_gv: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    lane0_arg: (u32, bool),
) -> bool {
    let old = std::mem::take(block);
    let mut found = false;
    for (mut stmt, span) in old.span_into_iter() {
        if found {
            block.push(stmt, span);
            continue;
        }
        match stmt {
            Statement::Block(ref mut inner) => {
                found = rewrite_if_ordinal(
                    func, inner, target_ord, cur_ord, wg_cond_gv, u32_ty, lane0_arg,
                );
                block.push(stmt, span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                let ord = *cur_ord;
                *cur_ord += 1;
                if ord == target_ord {
                    let u_cond = emit_workgroup_uniform_bool(
                        func, block, condition, wg_cond_gv, u32_ty, lane0_arg, span,
                    );
                    block.push(
                        Statement::If {
                            condition: u_cond,
                            accept,
                            reject,
                        },
                        span,
                    );
                    found = true;
                } else {
                    found = rewrite_if_ordinal(
                        func, &mut accept, target_ord, cur_ord, wg_cond_gv, u32_ty, lane0_arg,
                    );
                    if !found {
                        found = rewrite_if_ordinal(
                            func, &mut reject, target_ord, cur_ord, wg_cond_gv, u32_ty, lane0_arg,
                        );
                    }
                    block.push(
                        Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    );
                }
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    if !found {
                        found = rewrite_if_ordinal(
                            func,
                            &mut case.body,
                            target_ord,
                            cur_ord,
                            wg_cond_gv,
                            u32_ty,
                            lane0_arg,
                        );
                    }
                }
                block.push(stmt, span);
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                found = rewrite_if_ordinal(
                    func, body, target_ord, cur_ord, wg_cond_gv, u32_ty, lane0_arg,
                );
                if !found {
                    found = rewrite_if_ordinal(
                        func, continuing, target_ord, cur_ord, wg_cond_gv, u32_ty, lane0_arg,
                    );
                }
                block.push(stmt, span);
            }
            _ => block.push(stmt, span),
        }
    }
    found
}

fn emit_workgroup_uniform_bool(
    func: &mut Function,
    out: &mut Block,
    cond: Handle<Expression>,
    wg_cond_gv: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    lane0_arg: (u32, bool),
    span: Span,
) -> Handle<Expression> {
    let arg_expr = func
        .expressions
        .append(Expression::FunctionArgument(lane0_arg.0), span);
    let zero = func.expressions.append(Expression::Literal(Literal::U32(0)), span);
    let one = func.expressions.append(Expression::Literal(Literal::U32(1)), span);
    let wg_ptr = func
        .expressions
        .append(Expression::GlobalVariable(wg_cond_gv), span);

    let lane0_cond = if lane0_arg.1 {
        let eq = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Equal,
                left: arg_expr,
                right: zero,
            },
            span,
        );
        out.push(Statement::Emit(Range::new_from_bounds(eq, eq)), span);
        eq
    } else {
        let ax = func.expressions.append(
            Expression::AccessIndex {
                base: arg_expr,
                index: 0,
            },
            span,
        );
        let ay = func.expressions.append(
            Expression::AccessIndex {
                base: arg_expr,
                index: 1,
            },
            span,
        );
        let az = func.expressions.append(
            Expression::AccessIndex {
                base: arg_expr,
                index: 2,
            },
            span,
        );
        let or_xy = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: ax,
                right: ay,
            },
            span,
        );
        let or_xyz = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: or_xy,
                right: az,
            },
            span,
        );
        let eq = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Equal,
                left: or_xyz,
                right: zero,
            },
            span,
        );
        out.push(Statement::Emit(Range::new_from_bounds(ax, eq)), span);
        eq
    };

    let mut accept = Block::new();
    let sel = func.expressions.append(
        Expression::Select {
            condition: cond,
            accept: one,
            reject: zero,
        },
        span,
    );
    accept.push(Statement::Emit(Range::new_from_bounds(sel, sel)), span);
    accept.push(
        Statement::Store {
            pointer: wg_ptr,
            value: sel,
        },
        span,
    );
    out.push(
        Statement::If {
            condition: lane0_cond,
            accept,
            reject: Block::new(),
        },
        span,
    );

    let wul_res = func
        .expressions
        .append(Expression::WorkGroupUniformLoadResult { ty: u32_ty }, span);
    out.push(
        Statement::WorkGroupUniformLoad {
            pointer: wg_ptr,
            result: wul_res,
        },
        span,
    );
    let u_cond = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::NotEqual,
            left: wul_res,
            right: zero,
        },
        span,
    );
    out.push(Statement::Emit(Range::new_from_bounds(u_cond, u_cond)), span);
    u_cond
}

fn try_split_one_asymmetric_if(
    module: &Module,
    ep_idx: usize,
    skipped: &BTreeSet<(usize, usize)>,
) -> Option<(usize, Module)> {
    let func = &module.entry_points[ep_idx].function;
    let if_states = run_if_uniformity(module, func, true, false);
    let mut target_ord = None;
    let mut cur_ord = 0usize;
    find_asymmetric_if_ordinal(
        &func.body,
        ep_idx,
        &if_states,
        skipped,
        &mut cur_ord,
        &mut target_ord,
    );
    let ord = target_ord?;

    let mut candidate = module.clone();
    let bool_ty = candidate.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::BOOL),
        },
        Span::UNDEFINED,
    );
    let ep_func = &mut candidate.entry_points[ep_idx].function;
    let mut walk_ord = 0usize;
    let mut body = std::mem::take(&mut ep_func.body);
    let did = split_asymmetric_ordinal(ep_func, &mut body, ord, &mut walk_ord, bool_ty);
    ep_func.body = body;
    did.then_some((ord, candidate))
}

fn find_asymmetric_if_ordinal(
    block: &Block,
    ep_idx: usize,
    if_states: &[(bool, bool)],
    skipped: &BTreeSet<(usize, usize)>,
    cur_ord: &mut usize,
    out: &mut Option<usize>,
) {
    for stmt in block.iter() {
        if out.is_some() {
            return;
        }
        match *stmt {
            Statement::Block(ref inner) => {
                find_asymmetric_if_ordinal(inner, ep_idx, if_states, skipped, cur_ord, out);
            }
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                let ord = *cur_ord;
                *cur_ord += 1;
                let (cf_u, cond_u) = if_states.get(ord).copied().unwrap_or((false, false));
                if cf_u
                    && !cond_u
                    && !skipped.contains(&(ep_idx, ord))
                    && is_asymmetric_splittable(accept, reject)
                {
                    *out = Some(ord);
                    return;
                }
                find_asymmetric_if_ordinal(accept, ep_idx, if_states, skipped, cur_ord, out);
                find_asymmetric_if_ordinal(reject, ep_idx, if_states, skipped, cur_ord, out);
            }
            Statement::Switch { ref cases, .. } => {
                for case in cases {
                    find_asymmetric_if_ordinal(
                        &case.body, ep_idx, if_states, skipped, cur_ord, out,
                    );
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                find_asymmetric_if_ordinal(body, ep_idx, if_states, skipped, cur_ord, out);
                find_asymmetric_if_ordinal(continuing, ep_idx, if_states, skipped, cur_ord, out);
            }
            _ => {}
        }
    }
}

fn is_asymmetric_splittable(accept: &Block, reject: &Block) -> bool {
    let (Some(a), Some(r)) = (barrier_cuts(accept), barrier_cuts(reject)) else {
        return false;
    };
    if a.is_empty() && r.is_empty() {
        return false;
    }
    let has_storage = a
        .iter()
        .any(|&i| barrier_flags(&accept[i]).contains(naga::Barrier::STORAGE))
        || r.iter()
            .any(|&i| barrier_flags(&reject[i]).contains(naga::Barrier::STORAGE));
    has_storage
}

fn split_asymmetric_ordinal(
    func: &mut Function,
    block: &mut Block,
    target_ord: usize,
    cur_ord: &mut usize,
    bool_ty: Handle<Type>,
) -> bool {
    let old = std::mem::take(block);
    let mut found = false;
    for (mut stmt, span) in old.span_into_iter() {
        if found {
            block.push(stmt, span);
            continue;
        }
        match stmt {
            Statement::Block(ref mut inner) => {
                found = split_asymmetric_ordinal(func, inner, target_ord, cur_ord, bool_ty);
                block.push(stmt, span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                let ord = *cur_ord;
                *cur_ord += 1;
                if ord == target_ord {
                    let (Some(a_cuts), Some(r_cuts)) = (barrier_cuts(&accept), barrier_cuts(&reject))
                    else {
                        block.push(
                            Statement::If {
                                condition,
                                accept,
                                reject,
                            },
                            span,
                        );
                        continue;
                    };
                    let max_cuts = a_cuts.len().max(r_cuts.len());
                    let mut flags = Vec::with_capacity(max_cuts);
                    for k in 0..max_cuts {
                        let fa = a_cuts
                            .get(k)
                            .map_or(naga::Barrier::empty(), |&i| barrier_flags(&accept[i]));
                        let fr = r_cuts
                            .get(k)
                            .map_or(naga::Barrier::empty(), |&i| barrier_flags(&reject[i]));
                        flags.push(fa | fr);
                    }
                    let mut a_segs = cut_segments(accept, &a_cuts);
                    let mut r_segs = cut_segments(reject, &r_cuts);
                    a_segs.resize_with(max_cuts + 1, Block::new);
                    r_segs.resize_with(max_cuts + 1, Block::new);

                    // Save `condition` into a local bool once so mutations inside an earlier
                    // segment cannot alter the predicate evaluated by later segments.
                    let cond_local = func.local_variables.append(
                        LocalVariable {
                            name: Some(format!("_pg6_bcond_{ord}")),
                            ty: bool_ty,
                            init: None,
                        },
                        span,
                    );
                    let cond_ptr = func
                        .expressions
                        .append(Expression::LocalVariable(cond_local), span);
                    block.push(
                        Statement::Store {
                            pointer: cond_ptr,
                            value: condition,
                        },
                        span,
                    );

                    for (k, (a, r)) in a_segs.into_iter().zip(r_segs).enumerate() {
                        if k > 0 {
                            block.push(Statement::ControlBarrier(flags[k - 1]), span);
                        }
                        if !a.is_empty() || !r.is_empty() {
                            let c_load = func
                                .expressions
                                .append(Expression::Load { pointer: cond_ptr }, span);
                            block.push(
                                Statement::Emit(Range::new_from_bounds(c_load, c_load)),
                                span,
                            );
                            block.push(
                                Statement::If {
                                    condition: c_load,
                                    accept: a,
                                    reject: r,
                                },
                                span,
                            );
                        }
                    }
                    found = true;
                } else {
                    found =
                        split_asymmetric_ordinal(func, &mut accept, target_ord, cur_ord, bool_ty);
                    if !found {
                        found = split_asymmetric_ordinal(
                            func, &mut reject, target_ord, cur_ord, bool_ty,
                        );
                    }
                    block.push(
                        Statement::If {
                            condition,
                            accept,
                            reject,
                        },
                        span,
                    );
                }
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    if !found {
                        found = split_asymmetric_ordinal(
                            func,
                            &mut case.body,
                            target_ord,
                            cur_ord,
                            bool_ty,
                        );
                    }
                }
                block.push(stmt, span);
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                found = split_asymmetric_ordinal(func, body, target_ord, cur_ord, bool_ty);
                if !found {
                    found =
                        split_asymmetric_ordinal(func, continuing, target_ord, cur_ord, bool_ty);
                }
                block.push(stmt, span);
            }
            _ => block.push(stmt, span),
        }
    }
    found
}

fn split_paired_block(block: &mut Block) -> usize {
    let mut split = 0;
    let old = std::mem::take(block);
    for (mut statement, span) in old.span_into_iter() {
        match statement {
            Statement::Block(ref mut inner) => split += split_paired_block(inner),
            Statement::If {
                ref mut accept,
                ref mut reject,
                ..
            } => {
                split += split_paired_block(accept);
                split += split_paired_block(reject);
            }
            Statement::Switch { ref mut cases, .. } => {
                for case in cases {
                    split += split_paired_block(&mut case.body);
                }
            }
            Statement::Loop {
                ref mut body,
                ref mut continuing,
                ..
            } => {
                split += split_paired_block(body);
                split += split_paired_block(continuing);
            }
            _ => {}
        }
        let Statement::If {
            condition,
            accept,
            reject,
        } = statement
        else {
            block.push(statement, span);
            continue;
        };
        let (accept_cuts, reject_cuts) = match (barrier_cuts(&accept), barrier_cuts(&reject)) {
            (Some(a), Some(r)) if !a.is_empty() && a.len() == r.len() => (a, r),
            _ => {
                block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
                continue;
            }
        };
        split += 1;
        let flags: Vec<naga::Barrier> = accept_cuts
            .iter()
            .zip(&reject_cuts)
            .map(|(&a, &r)| barrier_flags(&accept[a]) | barrier_flags(&reject[r]))
            .collect();
        let accept_segments = cut_segments(accept, &accept_cuts);
        let reject_segments = cut_segments(reject, &reject_cuts);
        for (k, (a, r)) in accept_segments.into_iter().zip(reject_segments).enumerate() {
            if k > 0 {
                block.push(Statement::ControlBarrier(flags[k - 1]), span);
            }
            if !a.is_empty() || !r.is_empty() {
                block.push(
                    Statement::If {
                        condition,
                        accept: a,
                        reject: r,
                    },
                    span,
                );
            }
        }
    }
    split
}

fn barrier_flags(statement: &Statement) -> naga::Barrier {
    match *statement {
        Statement::ControlBarrier(flags) => flags,
        _ => naga::Barrier::empty(),
    }
}

/// Indices of `block`'s top-level barriers, or `None` when a barrier is nested deeper or a
/// pre-barrier segment can leave the construct.
fn barrier_cuts(block: &Block) -> Option<Vec<usize>> {
    let mut cuts = Vec::new();
    let mut segment_exits = false;
    for (index, statement) in block.iter().enumerate() {
        if let Statement::ControlBarrier(_) = *statement {
            if segment_exits {
                return None;
            }
            cuts.push(index);
            continue;
        }
        let (has_barrier, exits) = barrier_and_exit(statement, false);
        if has_barrier {
            return None;
        }
        segment_exits |= exits;
    }
    Some(cuts)
}

/// Whether `statement` contains a barrier, and whether it can leave the enclosing construct
/// (`break` / `continue` count only outside nested loops and switches).
fn barrier_and_exit(statement: &Statement, in_breakable: bool) -> (bool, bool) {
    let block = |body: &Block, breakable: bool| {
        body.iter().fold((false, false), |(barrier, exit), s| {
            let (b, e) = barrier_and_exit(s, breakable);
            (barrier | b, exit | e)
        })
    };
    match *statement {
        Statement::ControlBarrier(_) => (true, false),
        Statement::Return { .. } | Statement::Kill => (false, true),
        Statement::Break | Statement::Continue => (false, !in_breakable),
        Statement::Block(ref inner) => block(inner, in_breakable),
        Statement::If {
            ref accept,
            ref reject,
            ..
        } => {
            let (b1, e1) = block(accept, in_breakable);
            let (b2, e2) = block(reject, in_breakable);
            (b1 | b2, e1 | e2)
        }
        Statement::Switch { ref cases, .. } => {
            cases.iter().fold((false, false), |(barrier, exit), case| {
                let (b, e) = block(&case.body, true);
                (barrier | b, exit | e)
            })
        }
        Statement::Loop {
            ref body,
            ref continuing,
            ..
        } => {
            let (b1, e1) = block(body, true);
            let (b2, e2) = block(continuing, true);
            (b1 | b2, e1 | e2)
        }
        _ => (false, false),
    }
}

/// Split `block` at the top-level statement indices in `cuts`, dropping the statements there.
fn cut_segments(block: Block, cuts: &[usize]) -> Vec<Block> {
    let mut segments = vec![Block::new()];
    let mut next_cut = cuts.iter().copied().peekable();
    for (index, (statement, span)) in block.span_into_iter().enumerate() {
        if next_cut.peek() == Some(&index) {
            next_cut.next();
            segments.push(Block::new());
        } else {
            segments.last_mut().unwrap().push(statement, span);
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::{barriers_are_workgroup_uniform, uniformize_and_split_barriers};

    fn parse_and_uniformize(wgsl: &str) -> (usize, String, bool) {
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("input WGSL must parse");
        let fixed = uniformize_and_split_barriers(&mut module);
        let uniform = barriers_are_workgroup_uniform(&module);
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("rewritten module must validate");
        let emitted = naga::back::wgsl::write_string(
            &module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL emission must succeed");
        (fixed, emitted, uniform)
    }

    #[test]
    fn uniformizes_lds_guard_and_oneshot_loop_with_pure_callee() {
        let src = r#"
@group(0) @binding(0) var hiz_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<u32>;
var<workgroup> lds: array<atomic<u32>, 64>;
fn bits_to_f32(x: u32) -> f32 { return bitcast<f32>(x); }
@compute @workgroup_size(128, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let _o = atomicOr(&lds[0], select(0u, 1u, lid.x == 0u));
    storageBarrier();
    let flag = atomicLoad(&lds[0]);
    if ((flag & 1u) != 0u) {
        loop {
            storageBarrier();
            let bias = bits_to_f32(0x3f800000u);
            let hiz = textureLoad(hiz_tex, vec2<i32>(0, 0), 0).x + bias;
            let z = bitcast<f32>(atomicLoad(&lds[1]));
            if (!(z >= hiz)) {
                break;
            }
            let _o2 = atomicOr(&lds[2], 1u);
            storageBarrier();
            let vis = atomicLoad(&lds[2]);
            if (lid.x != 0u || vis == 0u) {
                break;
            }
            out_buf[0] = vis;
            break;
        }
    }
    return;
}
"#;
        let (fixed, wgsl, uniform) = parse_and_uniformize(src);
        assert!(fixed >= 2, "expected both LDS guards uniformized, got {fixed}:\n{wgsl}");
        assert!(uniform, "all barriers must be proven workgroup-uniform:\n{wgsl}");
        assert!(wgsl.contains("workgroupUniformLoad"), "WGSL:\n{wgsl}");
        assert_eq!(wgsl.matches("storageBarrier()").count(), 3, "WGSL:\n{wgsl}");
    }

    #[test]
    fn splits_one_armed_lds_reduction_across_multiple_barriers() {
        let src = r#"
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
var<workgroup> lds: array<u32, 64>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    lds[lid.x] = 0u;
    if (lid.x < 48u) {
        lds[lid.x] = lid.x;
        storageBarrier();
        if (lid.x < 32u) {
            lds[lid.x] = lds[lid.x] + lds[lid.x + 32u];
        }
        storageBarrier();
        if (lid.x == 0u) {
            out_buf[0] = lds[0];
        }
    }
    return;
}
"#;
        let (fixed, wgsl, uniform) = parse_and_uniformize(src);
        assert!(fixed >= 1, "expected one-armed split, got {fixed}:\n{wgsl}");
        assert!(uniform, "all barriers must be proven uniform after split:\n{wgsl}");
        assert!(!wgsl.contains("_pg6_wg_cond"), "must not broadcast non-LDS lane cond:\n{wgsl}");
        assert_eq!(wgsl.matches("storageBarrier()").count(), 2, "WGSL:\n{wgsl}");
    }

    #[test]
    fn does_not_broadcast_lane_dependent_early_return_guard() {
        let src = r#"
var<workgroup> lds: array<u32, 64>;
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x > 10u) {
        return;
    }
    lds[lid.x] = 1u;
    workgroupBarrier();
}
"#;
        let (fixed, wgsl, uniform) = parse_and_uniformize(src);
        assert_eq!(fixed, 0, "lane-dependent early return must not be rewritten:\n{wgsl}");
        assert!(!uniform, "barrier after divergent return must stay unproven:\n{wgsl}");
        assert!(!wgsl.contains("workgroupUniformLoad"), "WGSL:\n{wgsl}");
    }
}
