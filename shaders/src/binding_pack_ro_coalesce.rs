//! Read-only `array<u32>` storage-buffer coalescing with constant word offsets.

use std::collections::BTreeMap;

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, FastIndexMap, Function,
    GlobalVariable, Handle, Literal, Module, Range, Scalar, ScalarKind, Span, Statement,
    StorageAccess, Type, TypeInner, VectorSize,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimits,
    classify_cbv_chains_in_function, collect_array_length_globals, collect_call_arg_globals,
    is_pre_emitted_expr, is_rdna2_cbv_vec4_u32_struct, is_runtime_u32_storage_array,
    rebuild_globals_with_remap,
    remap_block_with_emit, remap_expr_handles, rewrite_folded_cbvs_in_function,
    sync_bindings_with_module,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

/// Rewrite `Access` / `AccessIndex` expressions targeting read-only `array<u32>` storage globals
/// listed in `sbuf_to_base` (`Some((base_global, word_offset))`) to index `base_global` with
/// `+ word_offset` added.
pub(super) fn rewrite_offset_u32_sbufs_in_function(
    func: &mut Function,
    sbuf_to_base: &[Option<(Handle<GlobalVariable>, u32)>],
) {
    let mut has_any = false;
    for (_, expr) in func.expressions.iter() {
        if let Expression::GlobalVariable(g) = *expr
            && sbuf_to_base.get(g.index()).copied().flatten().is_some()
        {
            has_any = true;
            break;
        }
    }
    if !has_any {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];
    let mut ptr_source: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        if let Expression::GlobalVariable(g) = *expr
            && let Some((base_g, word_offset)) = sbuf_to_base.get(g.index()).copied().flatten()
        {
            let new_g = new_exprs.append(
                Expression::GlobalVariable(base_g),
                func.expressions.get_span(old_h),
            );
            old_to_new[old_idx] = Some(new_g);
            ptr_source[old_idx] = Some((base_g, word_offset));
            continue;
        }
        match *expr {
            Expression::AccessIndex { base, index }
                if ptr_source[base.index()].is_some() =>
            {
                let (_, word_offset) = ptr_source[base.index()].expect("mapped sbuf ptr");
                let new_base = old_to_new[base.index()].expect("mapped base");
                let new_h = new_exprs.append(
                    Expression::AccessIndex {
                        base: new_base,
                        index: index.saturating_add(word_offset),
                    },
                    func.expressions.get_span(old_h),
                );
                old_to_new[old_idx] = Some(new_h);
                continue;
            }
            Expression::Access { base, index }
                if ptr_source[base.index()].is_some() =>
            {
                let (_, word_offset) = ptr_source[base.index()].expect("mapped sbuf ptr");
                let new_base = old_to_new[base.index()].expect("mapped base");
                let new_idx_raw = old_to_new[index.index()].expect("mapped index");
                if word_offset == 0 {
                    let new_h = new_exprs.append(
                        Expression::Access {
                            base: new_base,
                            index: new_idx_raw,
                        },
                        func.expressions.get_span(old_h),
                    );
                    old_to_new[old_idx] = Some(new_h);
                    continue;
                }
                let off_lit = new_exprs.append(
                    Expression::Literal(Literal::U32(word_offset)),
                    Span::UNDEFINED,
                );
                let idx_u32 = new_exprs.append(
                    Expression::As {
                        expr: new_idx_raw,
                        kind: ScalarKind::Uint,
                        convert: Some(4),
                    },
                    Span::UNDEFINED,
                );
                let shifted_idx = new_exprs.append(
                    Expression::Binary {
                        op: BinaryOperator::Add,
                        left: idx_u32,
                        right: off_lit,
                    },
                    Span::UNDEFINED,
                );
                let access = new_exprs.append(
                    Expression::Access {
                        base: new_base,
                        index: shifted_idx,
                    },
                    func.expressions.get_span(old_h),
                );
                extra_emits[old_idx] = Some(Range::new_from_bounds(idx_u32, access));
                old_to_new[old_idx] = Some(access);
                continue;
            }
            _ => {}
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new[old_idx] = Some(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()].expect("mapped handle");
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        let mut run: Option<(Handle<Expression>, Handle<Expression>)> = None;
        let flush = |run: &mut Option<(Handle<Expression>, Handle<Expression>)>,
                     out_block: &mut Block| {
            if let Some((first, last)) = run.take() {
                out_block.push(Statement::Emit(Range::new_from_bounds(first, last)), span);
            }
        };
        for old_h in range {
            if let Some(sub) = extra_emits[old_h.index()].clone() {
                flush(&mut run, out_block);
                out_block.push(Statement::Emit(sub), span);
                continue;
            }
            if let Some(new_h) = old_to_new[old_h.index()] {
                if is_pre_emitted_expr(&new_exprs[new_h]) {
                    continue;
                }
                match run {
                    Some((first, last)) if last.index() + 1 == new_h.index() => {
                        run = Some((first, new_h));
                    }
                    Some(_) => {
                        flush(&mut run, out_block);
                        run = Some((new_h, new_h));
                    }
                    None => {
                        run = Some((new_h, new_h));
                    }
                }
            }
        }
        flush(&mut run, out_block);
    };

    remap_block_with_emit(&mut func.body, &map_h, &emit_fn);

    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = map_h(*init);
        }
    }
    if !func.named_expressions.is_empty() {
        let old_named = std::mem::take(&mut func.named_expressions);
        let mut new_named = FastIndexMap::default();
        for (old_h, name) in old_named {
            if let Some(new_h) = old_to_new.get(old_h.index()).copied().flatten() {
                new_named.insert(new_h, name);
            }
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
}

/// Losslessly coalesce read-only storage buffer bindings (`dup_slot`) into a target `array<u32>`
/// storage buffer (`base_slot`) with constant `word_offset` addition (`dup[i] -> base[i + offset]`,
/// `dup.data[v].c -> base[v * 4 + c + offset]`).
///
/// Each entry in `merges` is `(dup_slot, base_slot, word_offset)`. Only coalesces read-only,
/// non-runtime-owned globals that are not passed as pointer `Call` arguments (and for `array<u32>`
/// sources, do not depend on `arrayLength`). Prunes every coalesced global from `module` and
/// `bindings`.
///
/// Returns the number of coalesced storage buffer bindings.
pub fn coalesce_readonly_storage_buffers_with_offsets(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    merges: &[((u32, u32), (u32, u32), u32)],
) -> usize {
    if merges.is_empty() || module.global_variables.len() < 2 {
        return 0;
    }
    let num_globals = module.global_variables.len();
    let call_args = collect_call_arg_globals(module);
    let array_len_globals = collect_array_length_globals(module);

    let mut handle_by_slot: BTreeMap<(u32, u32), Handle<GlobalVariable>> = BTreeMap::new();
    for (h, var) in module.global_variables.iter() {
        if let Some(rb) = var.binding {
            handle_by_slot.insert((rb.group, rb.binding), h);
        }
    }

    let mut cbv_targets: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut u32_targets: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
    let mut any_cbv = false;
    let mut any_u32 = false;

    for &(dup_slot, base_slot, word_offset) in merges {
        if dup_slot == base_slot
            || dup_slot.0 == RUNTIME_OWNED_GROUP
            || base_slot.0 == RUNTIME_OWNED_GROUP
        {
            continue;
        }
        let (Some(&dup_h), Some(&base_h)) = (
            handle_by_slot.get(&dup_slot),
            handle_by_slot.get(&base_slot),
        ) else {
            continue;
        };
        if dup_h == base_h || call_args[dup_h.index()] {
            continue;
        }
        let base_var = &module.global_variables[base_h];
        if !matches!(base_var.space, AddressSpace::Storage { .. })
            || !is_runtime_u32_storage_array(module, base_var.ty)
        {
            continue;
        }
        let dup_var = &module.global_variables[dup_h];
        if !matches!(
            dup_var.space,
            AddressSpace::Storage { access } if access == StorageAccess::LOAD
        ) {
            continue;
        }
        if is_rdna2_cbv_vec4_u32_struct(module, dup_var.ty).is_some() {
            cbv_targets[dup_h.index()] = Some((base_h, word_offset));
            any_cbv = true;
        } else if is_runtime_u32_storage_array(module, dup_var.ty)
            && !array_len_globals[dup_h.index()]
        {
            u32_targets[dup_h.index()] = Some((base_h, word_offset));
            any_u32 = true;
        }
    }

    if !any_cbv && !any_u32 {
        return 0;
    }

    // Disqualify any Rdna2Cbv candidate used in an unsupported pointer form.
    if any_cbv {
        let cand_bits: Vec<bool> = cbv_targets.iter().map(Option::is_some).collect();
        let mut disq = vec![false; num_globals];
        for ep in &module.entry_points {
            let _ = classify_cbv_chains_in_function(&ep.function, &cand_bits, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            let _ = classify_cbv_chains_in_function(func, &cand_bits, &mut disq);
        }
        any_cbv = false;
        for (i, slot) in cbv_targets.iter_mut().enumerate() {
            if disq[i] {
                *slot = None;
            } else if slot.is_some() {
                any_cbv = true;
            }
        }
    }

    // Disqualify any `array<u32>` candidate whose pointer is used outside `Access`/`AccessIndex` -> `Load`.
    if any_u32 {
        let mut disq = vec![false; num_globals];
        let check_fn = |func: &Function, disq: &mut [bool]| {
            let mut is_cand_ptr: Vec<Option<Handle<GlobalVariable>>> =
                vec![None; func.expressions.len()];
            for (h, expr) in func.expressions.iter() {
                match *expr {
                    Expression::GlobalVariable(g) if u32_targets[g.index()].is_some() => {
                        is_cand_ptr[h.index()] = Some(g);
                    }
                    Expression::Access { base, index } => {
                        if let Some(g) = is_cand_ptr[index.index()] {
                            disq[g.index()] = true;
                        }
                        if is_cand_ptr[base.index()].is_some() {
                            // Element pointer; only `Load` may consume it.
                        }
                    }
                    Expression::AccessIndex { .. } => {}
                    _ => {
                        let mut tmp = expr.clone();
                        remap_expr_handles(&mut tmp, &mut |c| {
                            if let Some(g) = is_cand_ptr[c.index()] {
                                disq[g.index()] = true;
                            }
                            c
                        });
                    }
                }
            }
        };
        for ep in &module.entry_points {
            check_fn(&ep.function, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            check_fn(func, &mut disq);
        }
        any_u32 = false;
        for (i, slot) in u32_targets.iter_mut().enumerate() {
            if disq[i] {
                *slot = None;
            } else if slot.is_some() {
                any_u32 = true;
            }
        }
    }

    if !any_cbv && !any_u32 {
        return 0;
    }

    let mut actions = vec![GlobalAction::Keep; num_globals];
    let mut coalesced = 0usize;
    for i in 0..num_globals {
        if cbv_targets[i].is_some() || u32_targets[i].is_some() {
            actions[i] = GlobalAction::Prune;
            coalesced += 1;
        }
    }
    if coalesced == 0 {
        return 0;
    }

    if any_cbv {
        let vec4_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        );
        for ep in &mut module.entry_points {
            rewrite_folded_cbvs_in_function(&mut ep.function, &cbv_targets, vec4_u32_ty);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_folded_cbvs_in_function(func, &cbv_targets, vec4_u32_ty);
        }
    }
    if any_u32 {
        for ep in &mut module.entry_points {
            rewrite_offset_u32_sbufs_in_function(&mut ep.function, &u32_targets);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_offset_u32_sbufs_in_function(func, &u32_targets);
        }
    }

    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);
    coalesced
}

/// When `storage_buffers > limits.max_storage_buffers`, coalesce multiple read-only storage CBVs
/// sourced from the same contiguous `RootConstants` user-data block (`user_sgpr` offsets) into
/// the lowest-SGPR `array<u32>` storage buffer with `+ (sgpr - base_sgpr)` word-offset addition.
pub(super) fn coalesce_root_constant_readonly_storage_buffers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if counts.storage_buffers <= limits.max_storage_buffers {
        return 0;
    }
    let slot_index = SlotIndex::new(bindings);
    let mut rc_sbufs: Vec<(u32, (u32, u32), bool)> = Vec::new();
    for (_, var) in module.global_variables.iter() {
        let AddressSpace::Storage { access } = var.space else {
            continue;
        };
        if access != StorageAccess::LOAD {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if rb.group == RUNTIME_OWNED_GROUP {
            continue;
        }
        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
            continue;
        };
        let Some(WgslBindingSource::RootConstants { user_sgpr }) = bindings[b_idx].source else {
            continue;
        };
        let is_u32_arr = is_runtime_u32_storage_array(module, var.ty);
        let is_cbv = is_rdna2_cbv_vec4_u32_struct(module, var.ty).is_some();
        if is_u32_arr || is_cbv {
            rc_sbufs.push((user_sgpr, (rb.group, rb.binding), is_u32_arr));
        }
    }
    if rc_sbufs.len() < 2 {
        return 0;
    }
    // Sort by ascending `(user_sgpr, slot)` preferring an existing `array<u32>` base at the
    // lowest `user_sgpr`.
    rc_sbufs.sort_unstable_by_key(|&(sgpr, slot, is_arr)| (sgpr, !is_arr, slot));
    let (base_sgpr, base_slot, base_is_arr) = rc_sbufs[0];
    if !base_is_arr {
        // Convert the lowest-SGPR `Rdna2Cbv` base in place to `array<u32>` so all subsequent
        // constant-offset `RootConstants` CBVs can coalesce into it with `+ (sgpr - base_sgpr)`.
        let base_h = module
            .global_variables
            .iter()
            .find_map(|(h, v)| (v.binding.map(|rb| (rb.group, rb.binding)) == Some(base_slot)).then_some(h));
        let Some(base_h) = base_h else {
            return 0;
        };
        let num_globals = module.global_variables.len();
        let mut cand_bits = vec![false; num_globals];
        cand_bits[base_h.index()] = true;
        let mut disq = vec![false; num_globals];
        for ep in &module.entry_points {
            let _ = classify_cbv_chains_in_function(&ep.function, &cand_bits, &mut disq);
        }
        for (_, func) in module.functions.iter() {
            let _ = classify_cbv_chains_in_function(func, &cand_bits, &mut disq);
        }
        if disq[base_h.index()] {
            return 0;
        }
        let u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::U32),
            },
            Span::UNDEFINED,
        );
        let arr_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: u32_ty,
                    size: ArraySize::Dynamic,
                    stride: 4,
                },
            },
            Span::UNDEFINED,
        );
        let vec4_u32_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        );
        let mut base_self: Vec<Option<(Handle<GlobalVariable>, u32)>> = vec![None; num_globals];
        base_self[base_h.index()] = Some((base_h, 0));
        module.global_variables[base_h].ty = arr_u32_ty;
        for ep in &mut module.entry_points {
            rewrite_folded_cbvs_in_function(&mut ep.function, &base_self, vec4_u32_ty);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_folded_cbvs_in_function(func, &base_self, vec4_u32_ty);
        }
    }
    let mut merges = Vec::new();
    for &(sgpr, slot, _) in &rc_sbufs[1..] {
        if let Some(word_off) = sgpr.checked_sub(base_sgpr) {
            merges.push((slot, base_slot, word_off));
        }
    }
    coalesce_readonly_storage_buffers_with_offsets(module, bindings, &merges)
}
