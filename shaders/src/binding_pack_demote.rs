//! Reverse spillover of static read-only storage buffers to `var<uniform>` and
//! demotion of read-only storage textures to sampled textures (`textureLoad(..., 0)`).

use std::collections::BTreeMap;
use std::num::NonZeroU32;

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, FastIndexMap, Function,
    GlobalVariable, Handle, ImageClass, ImageDimension, Literal, MathFunction, Module, Range,
    Scalar, ScalarKind, Span, Statement, StorageAccess, StorageFormat, StructMember, Type,
    TypeInner, VectorSize,
};

use super::{
    GlobalAction, KnownTableSgprs, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts,
    StageBindingLimitAudit, StageBindingLimits, collect_call_arg_globals,
    collect_written_image_globals, dedup_alias_source, is_pre_emitted_expr,
    is_runtime_u32_storage_array, merge_lane_max_count, module_has_local_pointer_in_space,
    rebuild_globals_with_remap, remap_block_with_emit, remap_expr_handles,
    sync_bindings_with_module, trace_root_global_in_func, visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{MAX_CBV_VEC4_COUNT, WgslBindingInfo, WgslBindingSource};

pub(super) const fn storage_format_to_sampled_scalar_kind(format: StorageFormat) -> Option<ScalarKind> {
    match format {
        StorageFormat::R8Uint
        | StorageFormat::R16Uint
        | StorageFormat::Rg8Uint
        | StorageFormat::R32Uint
        | StorageFormat::Rg16Uint
        | StorageFormat::Rgba8Uint
        | StorageFormat::Rg32Uint
        | StorageFormat::Rgba16Uint
        | StorageFormat::Rgba32Uint
        | StorageFormat::Rgb10a2Uint => Some(ScalarKind::Uint),
        StorageFormat::R8Sint
        | StorageFormat::R16Sint
        | StorageFormat::Rg8Sint
        | StorageFormat::R32Sint
        | StorageFormat::Rg16Sint
        | StorageFormat::Rgba8Sint
        | StorageFormat::Rg32Sint
        | StorageFormat::Rgba16Sint
        | StorageFormat::Rgba32Sint => Some(ScalarKind::Sint),
        StorageFormat::R64Uint => None,
        _ => Some(ScalarKind::Float),
    }
}

#[inline]
pub(super) const fn sampled_texture_kind_str(dim: ImageDimension, arrayed: bool) -> &'static str {
    match (dim, arrayed) {
        (ImageDimension::D1, _) => "texture_1d",
        (ImageDimension::D2, false) => "texture_2d",
        (ImageDimension::D2, true) => "texture_2d_array",
        (ImageDimension::D3, _) => "texture_3d",
        (ImageDimension::Cube, false) => "texture_cube",
        (ImageDimension::Cube, true) => "texture_cube_array",
    }
}

// Static-only `cb_buf*: array<u32>` reverse-spillover back to `var<uniform>`
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum StaticCbBufExpr {
    Global(Handle<GlobalVariable>),
    ArrLen(Handle<GlobalVariable>),
    ClampedLen(Handle<GlobalVariable>),
    MaxIdx(Handle<GlobalVariable>),
    InBounds(Handle<GlobalVariable>, u32),
    SafeIdx(Handle<GlobalVariable>, u32),
    ElemPtr(Handle<GlobalVariable>, u32),
    RawLoad(Handle<GlobalVariable>, u32),
    GuardedVal(Handle<GlobalVariable>, u32),
    DirectLoad(Handle<GlobalVariable>, u32),
}

fn classify_static_cb_buf_in_func(
    func: &Function,
    candidates: &[bool],
    disqualified: &mut [bool],
    max_word: &mut [Option<u32>],
) -> Vec<Option<StaticCbBufExpr>> {
    let n = func.expressions.len();
    let mut kinds: Vec<Option<StaticCbBufExpr>> = vec![None; n];

    let owner = |k: StaticCbBufExpr| -> Handle<GlobalVariable> {
        match k {
            StaticCbBufExpr::Global(g)
            | StaticCbBufExpr::ArrLen(g)
            | StaticCbBufExpr::ClampedLen(g)
            | StaticCbBufExpr::MaxIdx(g)
            | StaticCbBufExpr::InBounds(g, _)
            | StaticCbBufExpr::SafeIdx(g, _)
            | StaticCbBufExpr::ElemPtr(g, _)
            | StaticCbBufExpr::RawLoad(g, _)
            | StaticCbBufExpr::GuardedVal(g, _)
            | StaticCbBufExpr::DirectLoad(g, _) => g,
        }
    };
    let is_value_result = |k: StaticCbBufExpr| -> bool {
        matches!(
            k,
            StaticCbBufExpr::GuardedVal(_, _) | StaticCbBufExpr::DirectLoad(_, _)
        )
    };
    let mark_bad = |h: Handle<Expression>,
                    kinds: &[Option<StaticCbBufExpr>],
                    disq: &mut [bool]| {
        if let Some(k) = kinds.get(h.index()).copied().flatten()
            && !is_value_result(k)
        {
            disq[owner(k).index()] = true;
        }
    };
    let lit_u32 = |h: Handle<Expression>| -> Option<u32> {
        match func.expressions.try_get(h).ok()? {
            Expression::Literal(Literal::U32(v)) => Some(*v),
            _ => None,
        }
    };

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g) if candidates.get(g.index()).copied().unwrap_or(false) => {
                kinds[h.index()] = Some(StaticCbBufExpr::Global(g));
            }
            Expression::ArrayLength(base) => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    kinds[h.index()] = Some(StaticCbBufExpr::ArrLen(g));
                } else {
                    mark_bad(base, &kinds, disqualified);
                }
            }
            Expression::Math {
                fun: MathFunction::Max,
                arg,
                arg1: Some(a1),
                arg2: None,
                arg3: None,
            } => {
                if let Some(StaticCbBufExpr::ArrLen(g)) = kinds[arg.index()]
                    && lit_u32(a1) == Some(1)
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::ClampedLen(g));
                } else {
                    mark_bad(arg, &kinds, disqualified);
                    mark_bad(a1, &kinds, disqualified);
                }
            }
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left,
                right,
            } => {
                if let Some(StaticCbBufExpr::ClampedLen(g)) = kinds[left.index()]
                    && lit_u32(right) == Some(1)
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::MaxIdx(g));
                } else {
                    mark_bad(left, &kinds, disqualified);
                    mark_bad(right, &kinds, disqualified);
                }
            }
            Expression::Binary {
                op: BinaryOperator::Less,
                left,
                right,
            } => {
                if let (Some(k), Some(StaticCbBufExpr::ArrLen(g))) =
                    (lit_u32(left), kinds[right.index()])
                    && k < MAX_CBV_VEC4_COUNT * 4
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::InBounds(g, k));
                } else {
                    mark_bad(left, &kinds, disqualified);
                    mark_bad(right, &kinds, disqualified);
                }
            }
            Expression::Math {
                fun: MathFunction::Min,
                arg,
                arg1: Some(a1),
                arg2: None,
                arg3: None,
            } => {
                if let (Some(k), Some(StaticCbBufExpr::MaxIdx(g))) =
                    (lit_u32(arg), kinds[a1.index()])
                    && k < MAX_CBV_VEC4_COUNT * 4
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::SafeIdx(g, k));
                } else {
                    mark_bad(arg, &kinds, disqualified);
                    mark_bad(a1, &kinds, disqualified);
                }
            }
            Expression::Access { base, index } => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    if let Some(StaticCbBufExpr::SafeIdx(g2, k)) = kinds[index.index()]
                        && g2 == g
                    {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, k));
                    } else if let Some(k) = lit_u32(index)
                        && k < MAX_CBV_VEC4_COUNT * 4
                    {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, k));
                    } else {
                        disqualified[g.index()] = true;
                        mark_bad(index, &kinds, disqualified);
                    }
                } else {
                    mark_bad(base, &kinds, disqualified);
                    mark_bad(index, &kinds, disqualified);
                }
            }
            Expression::AccessIndex { base, index } => {
                if let Some(StaticCbBufExpr::Global(g)) = kinds[base.index()] {
                    if index < MAX_CBV_VEC4_COUNT * 4 {
                        kinds[h.index()] = Some(StaticCbBufExpr::ElemPtr(g, index));
                    } else {
                        disqualified[g.index()] = true;
                    }
                } else {
                    mark_bad(base, &kinds, disqualified);
                }
            }
            Expression::Load { pointer } => {
                if let Some(StaticCbBufExpr::ElemPtr(g, k)) = kinds[pointer.index()] {
                    // Check whether `pointer` was built from `SafeIdx` (guarded) or direct constant.
                    let is_guarded = matches!(
                        func.expressions[pointer],
                        Expression::Access { index, .. }
                            if matches!(kinds[index.index()], Some(StaticCbBufExpr::SafeIdx(_, _)))
                    );
                    let cur = max_word[g.index()].unwrap_or(0);
                    max_word[g.index()] = Some(cur.max(k));
                    if is_guarded {
                        kinds[h.index()] = Some(StaticCbBufExpr::RawLoad(g, k));
                    } else {
                        kinds[h.index()] = Some(StaticCbBufExpr::DirectLoad(g, k));
                    }
                } else {
                    mark_bad(pointer, &kinds, disqualified);
                }
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if let (
                    Some(StaticCbBufExpr::InBounds(g1, k1)),
                    Some(StaticCbBufExpr::RawLoad(g2, k2)),
                    Some(0),
                ) = (kinds[condition.index()], kinds[accept.index()], lit_u32(reject))
                    && g1 == g2
                    && k1 == k2
                {
                    kinds[h.index()] = Some(StaticCbBufExpr::GuardedVal(g1, k1));
                } else {
                    mark_bad(condition, &kinds, disqualified);
                    mark_bad(accept, &kinds, disqualified);
                    mark_bad(reject, &kinds, disqualified);
                }
            }
            _ => {
                visit_expr_children_bp(expr, |c| mark_bad(c, &kinds, disqualified));
            }
        }
    }

    // Any intermediate helper expression referenced directly by a statement disqualifies the global.
    fn check_block_stmts(
        block: &Block,
        kinds: &[Option<StaticCbBufExpr>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<StaticCbBufExpr>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_) => {}
                Statement::Block(inner) => check_block_stmts(inner, kinds, disq, mark_bad),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_bad(*condition, kinds, disq);
                    check_block_stmts(accept, kinds, disq, mark_bad);
                    check_block_stmts(reject, kinds, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, kinds, disq);
                    for c in cases {
                        check_block_stmts(&c.body, kinds, disq, mark_bad);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, kinds, disq);
                    }
                    check_block_stmts(body, kinds, disq, mark_bad);
                    check_block_stmts(continuing, kinds, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, kinds, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, kinds, disq);
                    mark_bad(*value, kinds, disq);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_bad(*pointer, kinds, disq);
                    mark_bad(*value, kinds, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, kinds, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark_bad(*pointer, kinds, disq),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, kinds, disq);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_bad(*image, kinds, disq);
                    mark_bad(*coordinate, kinds, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, kinds, disq);
                    }
                    mark_bad(*value, kinds, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    value,
                    ..
                } => {
                    mark_bad(*image, kinds, disq);
                    mark_bad(*coordinate, kinds, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, kinds, disq);
                    }
                    mark_bad(*value, kinds, disq);
                }
                _ => {}
            }
        }
    }
    check_block_stmts(&func.body, &kinds, disqualified, &mark_bad);
    kinds
}

fn rewrite_demoted_static_cb_bufs_in_func(func: &mut Function, demoted: &[bool]) {
    let mut disq = vec![false; demoted.len()];
    let mut max_w = vec![None; demoted.len()];
    let kinds = classify_static_cb_buf_in_func(func, demoted, &mut disq, &mut max_w);
    if kinds.iter().all(Option::is_none) {
        return;
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut extra_emits: Vec<Option<Range<Expression>>> = vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        match kinds[old_idx] {
            Some(StaticCbBufExpr::GuardedVal(g, k) | StaticCbBufExpr::DirectLoad(g, k)) => {
                let cb_ptr = new_exprs.append(Expression::GlobalVariable(g), Span::UNDEFINED);
                let data_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: cb_ptr,
                        index: 0,
                    },
                    Span::UNDEFINED,
                );
                let vec_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: data_ptr,
                        index: k / 4,
                    },
                    Span::UNDEFINED,
                );
                let comp_ptr = new_exprs.append(
                    Expression::AccessIndex {
                        base: vec_ptr,
                        index: k % 4,
                    },
                    Span::UNDEFINED,
                );
                let val = new_exprs.append(Expression::Load { pointer: comp_ptr }, Span::UNDEFINED);
                extra_emits[old_idx] = Some(Range::new_from_bounds(data_ptr, val));
                old_to_new[old_idx] = Some(val);
                continue;
            }
            Some(_) => {
                // Elide dead intermediate `ArrayLength` / bounds-check / `Access` nodes.
                continue;
            }
            None => {}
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
                    None => run = Some((new_h, new_h)),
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

/// Reverse-spill static-only promoted CBV storage buffers (`cb_buf*: array<u32>`) back to
/// `var<uniform> Rdna2Cbv` when `storage_buffers > limits.max_storage_buffers` and uniform
/// buffer headroom exists.
pub(super) fn demote_static_cb_buf_to_uniform(
    module: &mut Module,
    bindings: &mut [WgslBindingInfo],
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if counts.storage_buffers <= limits.max_storage_buffers
        || counts.uniform_buffers >= limits.max_uniform_buffers
        || module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        return 0;
    }
    let budget = (counts.storage_buffers - limits.max_storage_buffers)
        .min(limits.max_uniform_buffers - counts.uniform_buffers);
    let num_globals = module.global_variables.len();
    let call_args = collect_call_arg_globals(module);

    let mut candidate_bits = vec![false; num_globals];
    let mut candidate_meta: Vec<((u32, u32), Handle<GlobalVariable>, usize)> = Vec::new();
    {
        let slot_index = SlotIndex::new(bindings);
        for (h, var) in module.global_variables.iter() {
            let AddressSpace::Storage { access } = var.space else {
                continue;
            };
            if access != StorageAccess::LOAD || call_args[h.index()] {
                continue;
            }
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP || !is_runtime_u32_storage_array(module, var.ty) {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            if bindings[b_idx].kind != "read-only-storage"
                || !bindings[b_idx].name.starts_with("cb_buf")
            {
                continue;
            }
            candidate_bits[h.index()] = true;
            candidate_meta.push(((rb.group, rb.binding), h, b_idx));
        }
    }
    if candidate_meta.is_empty() {
        return 0;
    }

    let mut disqualified = vec![false; num_globals];
    let mut max_word: Vec<Option<u32>> = vec![None; num_globals];
    for ep in &module.entry_points {
        let _ = classify_static_cb_buf_in_func(
            &ep.function,
            &candidate_bits,
            &mut disqualified,
            &mut max_word,
        );
    }
    for (_, func) in module.functions.iter() {
        let _ = classify_static_cb_buf_in_func(
            func,
            &candidate_bits,
            &mut disqualified,
            &mut max_word,
        );
    }

    // Demote highest `(group, binding)` slots first for deterministic layouts.
    candidate_meta.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut demoted_bits = vec![false; num_globals];
    let mut demoted = 0usize;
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

    for (_, h, b_idx) in candidate_meta {
        if demoted >= budget {
            break;
        }
        if disqualified[h.index()] {
            continue;
        }
        let Some(max_w) = max_word[h.index()] else {
            continue;
        };
        let vec4_count = (max_w / 4) + 1;
        if vec4_count == 0 || vec4_count > MAX_CBV_VEC4_COUNT {
            continue;
        }
        let Some(nz) = NonZeroU32::new(vec4_count) else {
            continue;
        };
        let byte_size = vec4_count * 16;
        let arr_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Array {
                    base: vec4_u32_ty,
                    size: ArraySize::Constant(nz),
                    stride: 16,
                },
            },
            Span::UNDEFINED,
        );
        let struct_name = format!("Rdna2CbvDemoted_{}_{}", bindings[b_idx].group, bindings[b_idx].binding);
        let struct_ty = module.types.insert(
            Type {
                name: Some(struct_name),
                inner: TypeInner::Struct {
                    members: vec![StructMember {
                        name: Some("data".to_string()),
                        ty: arr_ty,
                        binding: None,
                        offset: 0,
                    }],
                    span: byte_size,
                },
            },
            Span::UNDEFINED,
        );
        module.global_variables[h].space = AddressSpace::Uniform;
        module.global_variables[h].ty = struct_ty;
        bindings[b_idx].kind = "uniform";
        bindings[b_idx].min_binding_size_bytes = Some(byte_size);
        bindings[b_idx].highest_vec4_offset = Some(vec4_count - 1);
        demoted_bits[h.index()] = true;
        demoted += 1;
    }

    if demoted > 0 {
        for ep in &mut module.entry_points {
            rewrite_demoted_static_cb_bufs_in_func(&mut ep.function, &demoted_bits);
        }
        for (_, func) in module.functions.iter_mut() {
            rewrite_demoted_static_cb_bufs_in_func(func, &demoted_bits);
        }
    }
    demoted
}

/// Conservative check for whether a Naga type is 100% valid in WebGPU baseline `var<uniform>`
/// (no runtime-sized arrays, atomics, or opaque types; 16-byte array strides and struct member
/// alignment rules; total byte size `1..=65536`).
pub(super) fn is_strict_uniform_compatible_type(module: &Module, ty: Handle<Type>, depth: usize) -> Option<u32> {
    const MAX_UNIFORM_BYTES: u32 = 65_536;
    if depth > 32 || ty.index() >= module.types.len() {
        return None;
    }
    match &module.types[ty].inner {
        TypeInner::Scalar(s) => match s.kind {
            ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint if s.width == 4 => Some(4),
            _ => None,
        },
        TypeInner::Vector { size, scalar } => match scalar.kind {
            ScalarKind::Float | ScalarKind::Sint | ScalarKind::Uint if scalar.width == 4 => {
                Some((*size as u32) * 4)
            }
            _ => None,
        },
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => {
            if scalar.kind != ScalarKind::Float || scalar.width != 4 {
                return None;
            }
            let col_stride = match rows {
                VectorSize::Bi => 8u32,
                VectorSize::Tri | VectorSize::Quad => 16u32,
            };
            let bytes = (*columns as u32).checked_mul(col_stride)?;
            (bytes <= MAX_UNIFORM_BYTES).then_some(bytes)
        }
        TypeInner::Array {
            base,
            size: ArraySize::Constant(count),
            stride,
        } => {
            if *stride == 0 || !stride.is_multiple_of(16) {
                return None;
            }
            let _ = is_strict_uniform_compatible_type(module, *base, depth + 1)?;
            let bytes = stride.checked_mul(count.get())?;
            (bytes <= MAX_UNIFORM_BYTES).then_some(bytes)
        }
        TypeInner::Struct { members, span } => {
            if members.is_empty() || *span == 0 || *span > MAX_UNIFORM_BYTES {
                return None;
            }
            for (idx, m) in members.iter().enumerate() {
                let m_size = is_strict_uniform_compatible_type(module, m.ty, depth + 1)?;
                let is_struct_or_array = matches!(
                    module.types[m.ty].inner,
                    TypeInner::Struct { .. } | TypeInner::Array { .. }
                );
                if is_struct_or_array && !m.offset.is_multiple_of(16) {
                    return None;
                }
                if matches!(module.types[m.ty].inner, TypeInner::Struct { .. }) {
                    let padded = m_size.checked_add(15)? & !15;
                    let next_off = members.get(idx + 1).map_or(*span, |n| n.offset);
                    if next_off < m.offset.checked_add(padded)? {
                        return None;
                    }
                }
            }
            Some(*span)
        }
        _ => None,
    }
}

/// Ensure a `Literal::I32(0)` expression exists in `func.expressions` at an index strictly `< min_idx`.
/// Reuses an existing `Literal::I32(0)` if one already precedes `min_idx`; otherwise inserts a new
/// `Literal::I32(0)` at index `0` and shifts all existing expression handles by `+1`.
fn ensure_i32_zero_before(func: &mut Function, min_idx: usize) -> Handle<Expression> {
    for (h, expr) in func.expressions.iter() {
        if h.index() >= min_idx {
            break;
        }
        if matches!(expr, Expression::Literal(Literal::I32(0))) {
            return h;
        }
    }

    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let zero_h = new_exprs.append(Expression::Literal(Literal::I32(0)), Span::UNDEFINED);
    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(old_len);
    for (old_h, expr) in func.expressions.iter() {
        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| old_to_new[child.index()]);
        let new_h = new_exprs.append(cloned, func.expressions.get_span(old_h));
        old_to_new.push(new_h);
    }

    let map_h = |h: Handle<Expression>| old_to_new[h.index()];
    let emit_fn = |range: Range<Expression>, out_block: &mut Block, span: Span| {
        if let Some((first, last)) = range.first_and_last() {
            out_block.push(
                Statement::Emit(Range::new_from_bounds(map_h(first), map_h(last))),
                span,
            );
        }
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
            new_named.insert(map_h(old_h), name);
        }
        func.named_expressions = new_named;
    }
    func.expressions = new_exprs;
    zero_h
}

/// Patch `ImageLoad { level: None }` on any global whose bit is set in `patched_globals` to
/// `level: Some(0i32)` across all entry points and helper functions.
fn patch_image_load_level_zero(module: &mut Module, patched_globals: &[bool]) {
    let patch_fn = |func: &mut Function| {
        let mut min_load_idx: Option<usize> = None;
        for (expr_h, expr) in func.expressions.iter() {
            if let Expression::ImageLoad {
                image,
                level: None,
                ..
            } = *expr
                && let Some(g) = trace_root_global_in_func(func, image)
                && patched_globals.get(g.index()).copied().unwrap_or(false)
            {
                min_load_idx = Some(min_load_idx.map_or(expr_h.index(), |m| m.min(expr_h.index())));
            }
        }
        let Some(earliest) = min_load_idx else {
            return;
        };
        let zero_i32 = ensure_i32_zero_before(func, earliest);
        let mut to_patch = Vec::new();
        for (expr_h, expr) in func.expressions.iter() {
            if let Expression::ImageLoad {
                image,
                level: None,
                ..
            } = *expr
                && let Some(g) = trace_root_global_in_func(func, image)
                && patched_globals.get(g.index()).copied().unwrap_or(false)
            {
                to_patch.push(expr_h);
            }
        }
        for expr_h in to_patch {
            if let Expression::ImageLoad { ref mut level, .. } = func.expressions[expr_h] {
                *level = Some(zero_i32);
            }
        }
    };
    for ep in &mut module.entry_points {
        patch_fn(&mut ep.function);
    }
    for (_, func) in module.functions.iter_mut() {
        patch_fn(func);
    }
}

/// Demote strictly read-only storage textures (`ImageClass::Storage` with zero `ImageStore` or
/// `ImageAtomic` uses) to sampled textures (`ImageClass::Sampled`) when `storage_textures` exceed
/// `limits.max_storage_textures`.
///
/// First folds any read-only storage texture whose canonical alias source + `(dim, arrayed,
/// scalar_kind)` already matches an existing sampled texture (consuming zero extra sampled
/// texture slots, even when `sampled_textures >= limits.max_sampled_textures`), then demotes
/// remaining candidates within `sampled_textures` headroom.
pub(super) fn demote_readonly_storage_textures(
    module: &mut Module,
    mut bindings: Option<&mut Vec<WgslBindingInfo>>,
    skip_runtime_group: bool,
    limits: StageBindingLimits,
) -> usize {
    let mut total_reduced = 0usize;

    // Phase 1: Fold read-only storage textures into an existing compatible sampled texture
    // sharing the exact same canonical alias source (0 extra sampled texture slots).
    if let Some(bvec) = bindings.as_deref_mut() {
        let counts = StageBindingCounts::from_wgsl_bindings(bvec, false, false);
        if counts.storage_textures > limits.max_storage_textures {
            let known_table_sgprs = KnownTableSgprs::from_bindings(bvec);
            let mut sampled_by_key: BTreeMap<
                (WgslBindingSource, ImageDimension, bool, ScalarKind),
                ((u32, u32), Handle<GlobalVariable>, usize),
            > = BTreeMap::new();
            let mut lane_merges: Vec<(usize, WgslBindingSource)> = Vec::new();
            let mut actions: Vec<GlobalAction> = Vec::new();
            let mut patched_bits: Vec<bool> = Vec::new();
            let mut folded_here = 0usize;
            {
                let slot_index = SlotIndex::new(bvec);
                for (h, var) in module.global_variables.iter() {
                    if var.space != AddressSpace::Handle {
                        continue;
                    }
                    let Some(rb) = var.binding else {
                        continue;
                    };
                    if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
                        continue;
                    }
                    let TypeInner::Image {
                        dim,
                        arrayed,
                        class:
                            ImageClass::Sampled {
                                kind: scalar_kind,
                                multi: false,
                            },
                    } = module.types[var.ty].inner
                    else {
                        continue;
                    };
                    let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                        continue;
                    };
                    let Some(raw_src) = bvec[b_idx].source else {
                        continue;
                    };
                    let canon =
                        dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
                    let slot = (rb.group, rb.binding);
                    sampled_by_key
                        .entry((canon, dim, arrayed, scalar_kind))
                        .and_modify(|cur| {
                            if slot < cur.0 {
                                *cur = (slot, h, b_idx);
                            }
                        })
                        .or_insert((slot, h, b_idx));
                }
                if !sampled_by_key.is_empty() {
                    let written = collect_written_image_globals(module);
                    let call_args = collect_call_arg_globals(module);
                    let num_globals = module.global_variables.len();
                    patched_bits.resize(num_globals, false);
                    for (h, var) in module.global_variables.iter() {
                        if var.space != AddressSpace::Handle
                            || written[h.index()]
                            || call_args[h.index()]
                        {
                            continue;
                        }
                        let Some(rb) = var.binding else {
                            continue;
                        };
                        if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
                            continue;
                        }
                        let TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Storage { format, access },
                        } = module.types[var.ty].inner
                        else {
                            continue;
                        };
                        if access.contains(StorageAccess::ATOMIC) || dim == ImageDimension::Cube {
                            continue;
                        }
                        let Some(scalar_kind) = storage_format_to_sampled_scalar_kind(format) else {
                            continue;
                        };
                        let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                            continue;
                        };
                        let Some(raw_src) = bvec[b_idx].source else {
                            continue;
                        };
                        let canon =
                            dedup_alias_source(raw_src, &|sgpr| known_table_sgprs.contains(sgpr));
                        if let Some(&(_, target_h, target_bidx)) =
                            sampled_by_key.get(&(canon, dim, arrayed, scalar_kind))
                            && target_h != h
                        {
                            if actions.is_empty() {
                                actions.resize(num_globals, GlobalAction::Keep);
                            }
                            actions[h.index()] = GlobalAction::Redirect(target_h);
                            patched_bits[h.index()] = true;
                            lane_merges.push((target_bidx, raw_src));
                            folded_here += 1;
                        }
                    }
                }
            }
            if folded_here > 0 {
                for (target_bidx, src) in lane_merges {
                    merge_lane_max_count(&mut bvec[target_bidx].source, Some(src));
                }
                patch_image_load_level_zero(module, &patched_bits);
                rebuild_globals_with_remap(module, &actions);
                sync_bindings_with_module(module, bvec);
                total_reduced += folded_here;
            }
        }
    }

    // Phase 2: Demote remaining strictly read-only storage textures within sampled-texture headroom.
    let counts = match bindings.as_deref() {
        Some(b) => StageBindingCounts::from_wgsl_bindings(b, false, false),
        None => StageBindingCounts::from_naga_module(module),
    };
    if counts.storage_textures <= limits.max_storage_textures
        || counts.sampled_textures >= limits.max_sampled_textures
    {
        return total_reduced;
    }
    let budget = (counts.storage_textures - limits.max_storage_textures)
        .min(limits.max_sampled_textures - counts.sampled_textures);

    let written = collect_written_image_globals(module);
    let call_args = collect_call_arg_globals(module);
    let mut candidates: Vec<(
        (u32, u32),
        Handle<GlobalVariable>,
        ImageDimension,
        bool,
        StorageFormat,
        ScalarKind,
    )> = Vec::new();
    for (h, var) in module.global_variables.iter() {
        if var.space != AddressSpace::Handle {
            continue;
        }
        let Some(rb) = var.binding else {
            continue;
        };
        if skip_runtime_group && rb.group == RUNTIME_OWNED_GROUP {
            continue;
        }
        if written[h.index()] || call_args[h.index()] {
            continue;
        }
        let TypeInner::Image {
            dim,
            arrayed,
            class: ImageClass::Storage { format, access },
        } = module.types[var.ty].inner
        else {
            continue;
        };
        if access.contains(StorageAccess::ATOMIC) || dim == ImageDimension::Cube {
            continue;
        }
        let Some(scalar_kind) = storage_format_to_sampled_scalar_kind(format) else {
            continue;
        };
        candidates.push(((rb.group, rb.binding), h, dim, arrayed, format, scalar_kind));
    }
    if candidates.is_empty() {
        return total_reduced;
    }

    // Demote highest `(group, binding)` slots first for deterministic layouts.
    candidates.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let mut demoted_bits = vec![false; module.global_variables.len()];
    let mut demoted = 0usize;

    for (slot, h, dim, arrayed, format, scalar_kind) in candidates.into_iter().take(budget) {
        let sampled_ty = module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Image {
                    dim,
                    arrayed,
                    class: ImageClass::Sampled {
                        kind: scalar_kind,
                        multi: false,
                    },
                },
            },
            Span::UNDEFINED,
        );
        module.global_variables[h].ty = sampled_ty;
        demoted_bits[h.index()] = true;
        if let Some(ref mut bvec) = bindings {
            if let Some(b) = bvec
                .iter_mut()
                .find(|b| b.group == slot.0 && b.binding == slot.1)
            {
                b.kind = sampled_texture_kind_str(dim, arrayed);
                b.storage_format = None;
                b.sample_type = match scalar_kind {
                    ScalarKind::Uint => Some("uint"),
                    ScalarKind::Sint => Some("sint"),
                    ScalarKind::Float => match format {
                        StorageFormat::R32Float
                        | StorageFormat::Rg32Float
                        | StorageFormat::Rgba32Float => Some("unfilterable-float"),
                        _ => None,
                    },
                    _ => None,
                };
            }
        }
        demoted += 1;
    }

    if demoted > 0 {
        patch_image_load_level_zero(module, &demoted_bits);
        total_reduced += demoted;
    }

    total_reduced
}

fn type_contains_atomic(module: &Module, ty: Handle<Type>, depth: usize) -> bool {
    if depth > 32 || ty.index() >= module.types.len() {
        return true;
    }
    match &module.types[ty].inner {
        TypeInner::Atomic(_) => true,
        TypeInner::Array { base, .. } | TypeInner::BindingArray { base, .. } => {
            type_contains_atomic(module, *base, depth + 1)
        }
        TypeInner::Struct { members, .. } => members
            .iter()
            .any(|m| type_contains_atomic(module, m.ty, depth + 1)),
        _ => false,
    }
}

fn is_runtime_atomic_u32_storage_array(module: &Module, ty: Handle<Type>) -> bool {
    if ty.index() >= module.types.len() {
        return false;
    }
    let TypeInner::Array {
        base,
        size: ArraySize::Dynamic,
        stride: 4,
    } = module.types[ty].inner
    else {
        return false;
    };
    base.index() < module.types.len()
        && matches!(module.types[base].inner, TypeInner::Atomic(Scalar::U32))
}

fn collect_written_storage_globals(module: &Module) -> Vec<bool> {
    let mut written = vec![false; module.global_variables.len()];
    fn mark_ptr(expr: Handle<Expression>, func: &Function, written: &mut [bool]) {
        if let Some(g) = trace_root_global_in_func(func, expr)
            && g.index() < written.len()
        {
            written[g.index()] = true;
        }
    }
    fn scan_block(block: &Block, func: &Function, written: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, .. } | Statement::Atomic { pointer, .. } => {
                    mark_ptr(*pointer, func, written);
                }
                Statement::CooperativeStore { target, data } => {
                    mark_ptr(*target, func, written);
                    mark_ptr(data.pointer, func, written);
                }
                Statement::Block(inner) => scan_block(inner, func, written),
                Statement::If { accept, reject, .. } => {
                    scan_block(accept, func, written);
                    scan_block(reject, func, written);
                }
                Statement::Switch { cases, .. } => {
                    for case in cases {
                        scan_block(&case.body, func, written);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan_block(body, func, written);
                    scan_block(continuing, func, written);
                }
                _ => {}
            }
        }
    }
    for ep in &module.entry_points {
        scan_block(&ep.function.body, &ep.function, &mut written);
    }
    for (_, func) in module.functions.iter() {
        scan_block(&func.body, func, &mut written);
    }
    written
}

fn audit_atomic_array_plain_loads_in_func(
    func: &Function,
    is_atomic_cand: &[bool],
    disqualified: &mut [bool],
) {
    #[derive(Clone, Copy)]
    enum PtrKind {
        Root(Handle<GlobalVariable>),
        Elem(Handle<GlobalVariable>),
    }
    impl PtrKind {
        const fn global(self) -> Handle<GlobalVariable> {
            match self {
                Self::Root(g) | Self::Elem(g) => g,
            }
        }
    }

    let n = func.expressions.len();
    let mut ptr_kinds: Vec<Option<PtrKind>> = vec![None; n];
    let mut any_cand = false;
    for (h, expr) in func.expressions.iter() {
        if let Expression::GlobalVariable(g) = *expr
            && is_atomic_cand.get(g.index()).copied().unwrap_or(false)
        {
            ptr_kinds[h.index()] = Some(PtrKind::Root(g));
            any_cand = true;
        }
    }
    if !any_cand {
        return;
    }

    let mark_bad = |h: Handle<Expression>, ptrs: &[Option<PtrKind>], disq: &mut [bool]| {
        if let Some(p) = ptrs.get(h.index()).copied().flatten() {
            disq[p.global().index()] = true;
        }
    };

    for (h, expr) in func.expressions.iter() {
        if ptr_kinds[h.index()].is_some() {
            continue;
        }
        match *expr {
            Expression::Access { base, index } => {
                if let Some(PtrKind::Root(g)) = ptr_kinds[base.index()] {
                    ptr_kinds[h.index()] = Some(PtrKind::Elem(g));
                    mark_bad(index, &ptr_kinds, disqualified);
                } else {
                    mark_bad(base, &ptr_kinds, disqualified);
                    mark_bad(index, &ptr_kinds, disqualified);
                }
            }
            Expression::AccessIndex { base, .. } => {
                if let Some(PtrKind::Root(g)) = ptr_kinds[base.index()] {
                    ptr_kinds[h.index()] = Some(PtrKind::Elem(g));
                } else {
                    mark_bad(base, &ptr_kinds, disqualified);
                }
            }
            Expression::ArrayLength(base) => {
                if !matches!(ptr_kinds[base.index()], Some(PtrKind::Root(_))) {
                    mark_bad(base, &ptr_kinds, disqualified);
                }
            }
            Expression::Load { pointer } => {
                if !matches!(ptr_kinds[pointer.index()], Some(PtrKind::Elem(_))) {
                    mark_bad(pointer, &ptr_kinds, disqualified);
                }
            }
            _ => {
                visit_expr_children_bp(expr, |c| mark_bad(c, &ptr_kinds, disqualified));
            }
        }
    }

    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark_bad(init, &ptr_kinds, disqualified);
        }
    }

    fn check_block(
        block: &Block,
        ptrs: &[Option<PtrKind>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<PtrKind>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => check_block(inner, ptrs, disq, mark_bad),
                Statement::If { condition, accept, reject } => {
                    mark_bad(*condition, ptrs, disq);
                    check_block(accept, ptrs, disq, mark_bad);
                    check_block(reject, ptrs, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, ptrs, disq);
                    for c in cases {
                        check_block(&c.body, ptrs, disq, mark_bad);
                    }
                }
                Statement::Loop { body, continuing, break_if } => {
                    if let Some(c) = break_if { mark_bad(*c, ptrs, disq); }
                    check_block(body, ptrs, disq, mark_bad);
                    check_block(continuing, ptrs, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value { mark_bad(*v, ptrs, disq); }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, ptrs, disq);
                    mark_bad(*value, ptrs, disq);
                }
                Statement::Atomic { pointer, fun, value, .. } => {
                    mark_bad(*pointer, ptrs, disq);
                    mark_bad(*value, ptrs, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, ptrs, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark_bad(*pointer, ptrs, disq),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments { mark_bad(arg, ptrs, disq); }
                }
                Statement::ImageStore { image, coordinate, array_index, value } => {
                    mark_bad(*image, ptrs, disq);
                    mark_bad(*coordinate, ptrs, disq);
                    if let Some(a) = array_index { mark_bad(*a, ptrs, disq); }
                    mark_bad(*value, ptrs, disq);
                }
                Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
                    mark_bad(*image, ptrs, disq);
                    mark_bad(*coordinate, ptrs, disq);
                    if let Some(a) = array_index { mark_bad(*a, ptrs, disq); }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, ptrs, disq);
                    }
                    mark_bad(*value, ptrs, disq);
                }
                Statement::RayQuery { query, fun } => {
                    mark_bad(*query, ptrs, disq);
                    match fun {
                        naga::RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                            mark_bad(*acceleration_structure, ptrs, disq);
                            mark_bad(*descriptor, ptrs, disq);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_bad(*hit_t, ptrs, disq);
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate { mark_bad(*p, ptrs, disq); }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_bad(*argument, ptrs, disq);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_bad(*argument, ptrs, disq);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark_bad(*idx, ptrs, disq),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_bad(*target, ptrs, disq);
                    mark_bad(data.pointer, ptrs, disq);
                    mark_bad(data.stride, ptrs, disq);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure, descriptor, payload,
                }) => {
                    mark_bad(*acceleration_structure, ptrs, disq);
                    mark_bad(*descriptor, ptrs, disq);
                    mark_bad(*payload, ptrs, disq);
                }
            }
        }
    }
    check_block(&func.body, &ptr_kinds, disqualified, &mark_bad);
}

/// Downgrade unwritten `var<storage, read_write>` buffers (zero `Store`, `Atomic`, or
/// `CooperativeStore` writes) to `var<storage, read>` (`"read-only-storage"`) ONLY when the stage
/// exceeds [`StageBindingLimits`] (including `ST > max_st && SB >= max_sb`), unlocking downstream
/// deduplication, unresolved collapse, reverse spillover, and `ro_pack`.
pub(super) fn demote_unwritten_storage_buffers_to_readonly(
    module: &mut Module,
    bindings: &mut [WgslBindingInfo],
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> usize {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let over_limits = !StageBindingLimitAudit::from_counts(counts, limits).within_limits();
    let st_needs_sb = counts.storage_textures > limits.max_storage_textures
        && counts.storage_buffers >= limits.max_storage_buffers;
    if (!over_limits && !st_needs_sb)
        || module.global_variables.is_empty()
        || module_has_local_pointer_in_space(module, |s| matches!(s, AddressSpace::Storage { .. }))
    {
        return 0;
    }

    let num_globals = module.global_variables.len();
    let call_args = collect_call_arg_globals(module);
    let written = collect_written_storage_globals(module);

    let mut plain_cands: Vec<(Handle<GlobalVariable>, usize)> = Vec::new();
    let mut atomic_cands: Vec<(Handle<GlobalVariable>, usize)> = Vec::new();
    let mut is_atomic_cand = vec![false; num_globals];
    {
        let slot_index = SlotIndex::new(bindings);
        for (h, var) in module.global_variables.iter() {
            let AddressSpace::Storage { access } = var.space else {
                continue;
            };
            if !access.contains(StorageAccess::STORE)
                || call_args[h.index()]
                || written[h.index()]
            {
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
            if bindings[b_idx].kind != "storage" {
                continue;
            }
            if !type_contains_atomic(module, var.ty, 0) {
                plain_cands.push((h, b_idx));
            } else if is_runtime_atomic_u32_storage_array(module, var.ty) {
                is_atomic_cand[h.index()] = true;
                atomic_cands.push((h, b_idx));
            }
        }
    }

    if plain_cands.is_empty() && atomic_cands.is_empty() {
        return 0;
    }

    let mut demoted = 0usize;
    for (h, b_idx) in plain_cands {
        module.global_variables[h].space = AddressSpace::Storage {
            access: StorageAccess::LOAD,
        };
        bindings[b_idx].kind = "read-only-storage";
        demoted += 1;
    }

    if !atomic_cands.is_empty() {
        let mut atomic_disq = vec![false; num_globals];
        for ep in &module.entry_points {
            audit_atomic_array_plain_loads_in_func(&ep.function, &is_atomic_cand, &mut atomic_disq);
        }
        for (_, func) in module.functions.iter() {
            audit_atomic_array_plain_loads_in_func(func, &is_atomic_cand, &mut atomic_disq);
        }
        let mut arr_u32_ty: Option<Handle<Type>> = None;
        for (h, b_idx) in atomic_cands {
            if atomic_disq[h.index()] {
                continue;
            }
            let ty = *arr_u32_ty.get_or_insert_with(|| {
                let u32_ty = module.types.insert(
                    Type {
                        name: None,
                        inner: TypeInner::Scalar(Scalar::U32),
                    },
                    Span::UNDEFINED,
                );
                module.types.insert(
                    Type {
                        name: None,
                        inner: TypeInner::Array {
                            base: u32_ty,
                            size: ArraySize::Dynamic,
                            stride: 4,
                        },
                    },
                    Span::UNDEFINED,
                )
            });
            module.global_variables[h].ty = ty;
            module.global_variables[h].space = AddressSpace::Storage {
                access: StorageAccess::LOAD,
            };
            bindings[b_idx].kind = "read-only-storage";
            demoted += 1;
        }
    }

    demoted
}
