//! Over-limit write-only storage-texture compaction (`st_spill`, `@group(3) @binding(6)`) (`#2419`, `#663`).
//!
//! When a shader stage still exceeds `limits.max_storage_textures` (8) after dead pruning,
//! deduplication, read-only storage-texture demotion, and `ro_pack`, and has at least one free
//! storage-buffer slot (`counts.storage_buffers + 1 <= limits.max_storage_buffers`), this pass
//! losslessly spills the minimal excess (`overflow = ST - max_storage_textures`) of write-only-in-
//! practice `texture_storage_2d` / `texture_storage_3d` bindings (including `read_write` UAVs with
//! zero `textureLoad`/`ImageAtomic` uses and optional `textureDimensions` queries) into a single
//! runtime-managed atomic storage buffer at `@group(3) @binding(6)`:
//!
//! ```wgsl
//! @group(3) @binding(6) var<storage, read_write> pg6_st_spill: array<atomic<u32>>;
//! ```
//!
//! Buffer layout contract (shared byte-for-byte with `runtime/gpu` `st_spill` bridge):
//! * Per-slot 8-word header at `hdr = slot * 8u`:
//!   - `pg6_st_spill[hdr + 0u]` = `width`
//!   - `pg6_st_spill[hdr + 1u]` = `height`
//!   - `pg6_st_spill[hdr + 2u]` = `depth` (`1u` for `2d`)
//!   - `pg6_st_spill[hdr + 3u]` = `data_word_base` (`u32` word index for texel `(0,0,0)`'s 4-word `vec4<u32>` payload)
//!   - `pg6_st_spill[hdr + 4u]` = `dirty_word_base` (`u32` word index for the 1-bit-per-texel dirty bitmask)
//!   - `pg6_st_spill[hdr + 5..7]` = reserved (`0u`)
//! * Consumes `+1 SB` and `+0 UB` (safe even when `UB == 12`).
//! * Selection priority: spills `3d` storage textures first (highest `(group, binding)` first),
//!   then highest `(group, binding)` `2d` storage textures, keeping all 8 `2d` UAVs direct on the
//!   dominant `8×2D + 2×3D` compute stages.

use std::cmp::Reverse;

use naga::{
    AddressSpace, Arena, ArraySize, AtomicFunction, BinaryOperator, Block, Expression,
    FastIndexMap, Function, FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageClass,
    ImageDimension, Literal, MemoryDecorations, Module, Range, ResourceBinding, Scalar, ScalarKind,
    Span, Statement, StorageAccess, StorageFormat, Type, TypeInner, VectorSize,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimits,
    collect_call_arg_globals, is_pre_emitted_expr, rebuild_globals_with_remap,
    remap_block_with_emit, remap_expr_handles, sync_bindings_with_module, visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};
use crate::reflect::{
    ST_SPILL_BIND_GROUP, ST_SPILL_BINDING, SidecarBindingSource, StSpillEntry, StageStSpill,
};

/// WGSL global variable name for `@group(3) @binding(6)`.
pub const ST_SPILL_GLOBAL_NAME: &str = "pg6_st_spill";

/// WGSL helper function name for spilled storage-texture writes.
pub const ST_SPILL_FN_STORE_RAW: &str = "pg6_st_spill_store_raw";

/// WGSL helper function name for spilled 2D `textureDimensions` queries.
pub const ST_SPILL_FN_DIMS_2D: &str = "pg6_st_spill_dims_2d";

/// WGSL helper function name for spilled 3D `textureDimensions` queries.
pub const ST_SPILL_FN_DIMS_3D: &str = "pg6_st_spill_dims_3d";

struct StSpillCandidate {
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    slot_key: (u32, u32),
    dim: ImageDimension,
    scalar_kind: ScalarKind,
    storage_format: u8,
}

#[derive(Clone, Copy, Default)]
struct StSpillDimsNeeds {
    need_2d_fn: bool,
    need_3d_fn: bool,
    any_2d_query: bool,
    any_3d_query: bool,
}

#[derive(Clone, Copy)]
struct StSpillHelpers {
    fn_store_raw: Handle<Function>,
    fn_dims_2d: Option<Handle<Function>>,
    fn_dims_3d: Option<Handle<Function>>,
}

/// Mapping from Naga [`StorageFormat`] to WebGPU v2 texture format enum code
/// (`pso::WgpuTextureFormat` in `runtime/gpu/pso_cache.h`).
pub const fn naga_storage_format_to_wgpu_code(format: StorageFormat) -> u8 {
    match format {
        StorageFormat::R8Unorm => 1,
        StorageFormat::R8Snorm => 2,
        StorageFormat::R8Uint => 3,
        StorageFormat::R8Sint => 4,
        StorageFormat::R16Unorm => 5,
        StorageFormat::R16Snorm => 6,
        StorageFormat::R16Uint => 7,
        StorageFormat::R16Sint => 8,
        StorageFormat::R16Float => 9,
        StorageFormat::Rg8Unorm => 10,
        StorageFormat::Rg8Snorm => 11,
        StorageFormat::Rg8Uint => 12,
        StorageFormat::Rg8Sint => 13,
        StorageFormat::R32Uint => 14,
        StorageFormat::R32Sint => 15,
        StorageFormat::R32Float => 16,
        StorageFormat::Rg16Unorm => 17,
        StorageFormat::Rg16Snorm => 18,
        StorageFormat::Rg16Uint => 19,
        StorageFormat::Rg16Sint => 20,
        StorageFormat::Rg16Float => 21,
        StorageFormat::Rgba8Unorm => 22,
        StorageFormat::Rgba8Snorm => 24,
        StorageFormat::Rgba8Uint => 25,
        StorageFormat::Rgba8Sint => 26,
        StorageFormat::Bgra8Unorm => 27,
        StorageFormat::Rgb10a2Uint => 30,
        StorageFormat::Rgb10a2Unorm => 31,
        StorageFormat::Rg11b10Ufloat => 32,
        StorageFormat::Rg32Uint => 33,
        StorageFormat::Rg32Sint => 34,
        StorageFormat::Rg32Float => 35,
        StorageFormat::Rgba16Unorm => 36,
        StorageFormat::Rgba16Snorm => 37,
        StorageFormat::Rgba16Uint => 38,
        StorageFormat::Rgba16Sint => 39,
        StorageFormat::Rgba16Float => 40,
        StorageFormat::Rgba32Uint => 41,
        StorageFormat::Rgba32Sint => 42,
        StorageFormat::Rgba32Float => 43,
        _ => 0,
    }
}

const fn dim_to_view_dimension(dim: ImageDimension) -> &'static str {
    match dim {
        ImageDimension::D2 => "2d",
        ImageDimension::D3 => "3d",
        ImageDimension::D1 => "1d",
        ImageDimension::Cube => "cube",
    }
}

/// Disqualify any candidate storage-texture global used in any expression other than
/// `ImageQuery { query: Size { level: None } }` (`textureDimensions`), or any statement other than
/// a non-arrayed `Statement::ImageStore`.
fn audit_st_spill_uses_in_function(
    func: &Function,
    is_candidate: &[bool],
    disqualified: &mut [bool],
) {
    let n = func.expressions.len();
    let mut global_exprs: Vec<Option<Handle<GlobalVariable>>> = vec![None; n];
    let mut any_cand = false;
    for (h, expr) in func.expressions.iter() {
        if let Expression::GlobalVariable(g) = *expr
            && is_candidate.get(g.index()).copied().unwrap_or(false)
        {
            global_exprs[h.index()] = Some(g);
            any_cand = true;
        }
    }
    if !any_cand {
        return;
    }

    let mark_bad = |h: Handle<Expression>,
                    global_exprs: &[Option<Handle<GlobalVariable>>],
                    disq: &mut [bool]| {
        if let Some(g) = global_exprs.get(h.index()).copied().flatten() {
            disq[g.index()] = true;
        }
    };

    // Any expression taking a candidate storage texture as a child (`ImageLoad`, `ImageSample`,
    // `ImageQuery` other than `Size { level: None }`, `Load`, `Access`, etc.) disqualifies it.
    for (h, expr) in func.expressions.iter() {
        if global_exprs[h.index()].is_some() {
            continue;
        }
        if let Expression::ImageQuery {
            image,
            query: naga::ImageQuery::Size { level: None },
        } = *expr
            && global_exprs.get(image.index()).copied().flatten().is_some()
        {
            continue;
        }
        visit_expr_children_bp(expr, |child| mark_bad(child, &global_exprs, disqualified));
    }

    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark_bad(init, &global_exprs, disqualified);
        }
    }

    fn check_block_stmts(
        block: &Block,
        global_exprs: &[Option<Handle<GlobalVariable>>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<Handle<GlobalVariable>>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => check_block_stmts(inner, global_exprs, disq, mark_bad),
                Statement::If { condition, accept, reject } => {
                    mark_bad(*condition, global_exprs, disq);
                    check_block_stmts(accept, global_exprs, disq, mark_bad);
                    check_block_stmts(reject, global_exprs, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, global_exprs, disq);
                    for c in cases {
                        check_block_stmts(&c.body, global_exprs, disq, mark_bad);
                    }
                }
                Statement::Loop { body, continuing, break_if } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, global_exprs, disq);
                    }
                    check_block_stmts(body, global_exprs, disq, mark_bad);
                    check_block_stmts(continuing, global_exprs, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, global_exprs, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, global_exprs, disq);
                    mark_bad(*value, global_exprs, disq);
                }
                Statement::Atomic { pointer, fun, value, .. } => {
                    mark_bad(*pointer, global_exprs, disq);
                    mark_bad(*value, global_exprs, disq);
                    if let AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, global_exprs, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => {
                    mark_bad(*pointer, global_exprs, disq);
                }
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, global_exprs, disq);
                    }
                }
                Statement::ImageStore { image, coordinate, array_index, value } => {
                    // Non-arrayed `ImageStore` is permitted for a spilled UAV.
                    if let Some(a) = array_index {
                        mark_bad(*image, global_exprs, disq);
                        mark_bad(*a, global_exprs, disq);
                    }
                    mark_bad(*coordinate, global_exprs, disq);
                    mark_bad(*value, global_exprs, disq);
                }
                Statement::ImageAtomic { image, coordinate, array_index, fun, value } => {
                    mark_bad(*image, global_exprs, disq);
                    mark_bad(*coordinate, global_exprs, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, global_exprs, disq);
                    }
                    if let AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, global_exprs, disq);
                    }
                    mark_bad(*value, global_exprs, disq);
                }
                Statement::RayQuery { query, fun } => {
                    mark_bad(*query, global_exprs, disq);
                    match fun {
                        naga::RayQueryFunction::Initialize { acceleration_structure, descriptor } => {
                            mark_bad(*acceleration_structure, global_exprs, disq);
                            mark_bad(*descriptor, global_exprs, disq);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_bad(*hit_t, global_exprs, disq);
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_bad(*p, global_exprs, disq);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_bad(*argument, global_exprs, disq);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_bad(*argument, global_exprs, disq);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => {
                            mark_bad(*idx, global_exprs, disq);
                        }
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_bad(*target, global_exprs, disq);
                    mark_bad(data.pointer, global_exprs, disq);
                    mark_bad(data.stride, global_exprs, disq);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure, descriptor, payload,
                }) => {
                    mark_bad(*acceleration_structure, global_exprs, disq);
                    mark_bad(*descriptor, global_exprs, disq);
                    mark_bad(*payload, global_exprs, disq);
                }
            }
        }
    }

    check_block_stmts(&func.body, &global_exprs, disqualified, &mark_bad);
}

/// Build the single Naga helper function:
/// ```wgsl
/// fn pg6_st_spill_store_raw(slot: u32, x: u32, y: u32, z: u32, val: vec4<u32>) {
///     let hdr: u32 = slot * 8u;
///     let w: u32 = atomicLoad(&pg6_st_spill[hdr + 0u]);
///     let h: u32 = atomicLoad(&pg6_st_spill[hdr + 1u]);
///     let d: u32 = atomicLoad(&pg6_st_spill[hdr + 2u]);
///     if (x >= w || y >= h || z >= d) { return; }
///     let data_base: u32 = atomicLoad(&pg6_st_spill[hdr + 3u]);
///     let dirty_base: u32 = atomicLoad(&pg6_st_spill[hdr + 4u]);
///     let idx: u32 = (z * h + y) * w + x;
///     let off: u32 = data_base + idx * 4u;
///     atomicStore(&pg6_st_spill[off + 0u], val.x);
///     atomicStore(&pg6_st_spill[off + 1u], val.y);
///     atomicStore(&pg6_st_spill[off + 2u], val.z);
///     atomicStore(&pg6_st_spill[off + 3u], val.w);
///     atomicOr(&pg6_st_spill[dirty_base + (idx >> 5u)], 1u << (idx & 31u));
/// }
/// ```
fn build_fn_pg6_st_spill_store_raw(
    spill_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
) -> Function {
    let arg = |name: &str, ty: Handle<Type>| FunctionArgument {
        name: Some(name.to_string()),
        ty,
        binding: None,
    };
    let mut func = Function {
        name: Some(ST_SPILL_FN_STORE_RAW.to_string()),
        arguments: vec![
            arg("slot", u32_ty),
            arg("x", u32_ty),
            arg("y", u32_ty),
            arg("z", u32_ty),
            arg("val", vec4_u32_ty),
        ],
        result: None,
        ..Function::default()
    };

    let push = |exprs: &mut Arena<Expression>, e: Expression| exprs.append(e, Span::UNDEFINED);
    let bin = |exprs: &mut Arena<Expression>, op, left, right| {
        push(exprs, Expression::Binary { op, left, right })
    };
    let acc = |exprs: &mut Arena<Expression>, base, index| {
        push(exprs, Expression::Access { base, index })
    };
    let ld = |exprs: &mut Arena<Expression>, pointer| push(exprs, Expression::Load { pointer });

    let exprs = &mut func.expressions;
    // Pre-emitted expressions (never inside `Statement::Emit`).
    let e_slot = push(exprs, Expression::FunctionArgument(0));
    let e_x = push(exprs, Expression::FunctionArgument(1));
    let e_y = push(exprs, Expression::FunctionArgument(2));
    let e_z = push(exprs, Expression::FunctionArgument(3));
    let e_val = push(exprs, Expression::FunctionArgument(4));
    let e_spill = push(exprs, Expression::GlobalVariable(spill_global));
    let e_1 = push(exprs, Expression::Literal(Literal::U32(1)));
    let e_2 = push(exprs, Expression::Literal(Literal::U32(2)));
    let e_3 = push(exprs, Expression::Literal(Literal::U32(3)));
    let e_4 = push(exprs, Expression::Literal(Literal::U32(4)));
    let e_5 = push(exprs, Expression::Literal(Literal::U32(5)));
    let e_8 = push(exprs, Expression::Literal(Literal::U32(8)));
    let e_31 = push(exprs, Expression::Literal(Literal::U32(31)));

    // Emit range 1: header bounds lookup (`w`, `h`, `d`) and OOB check (`x >= w || y >= h || z >= d`).
    let e_hdr = bin(exprs, BinaryOperator::Multiply, e_slot, e_8);
    let e_w_ptr = acc(exprs, e_spill, e_hdr);
    let e_w = ld(exprs, e_w_ptr);
    let e_h_idx = bin(exprs, BinaryOperator::Add, e_hdr, e_1);
    let e_h_ptr = acc(exprs, e_spill, e_h_idx);
    let e_h = ld(exprs, e_h_ptr);
    let e_d_idx = bin(exprs, BinaryOperator::Add, e_hdr, e_2);
    let e_d_ptr = acc(exprs, e_spill, e_d_idx);
    let e_d = ld(exprs, e_d_ptr);
    let e_oob_x = bin(exprs, BinaryOperator::GreaterEqual, e_x, e_w);
    let e_oob_y = bin(exprs, BinaryOperator::GreaterEqual, e_y, e_h);
    let e_oob_xy = bin(exprs, BinaryOperator::LogicalOr, e_oob_x, e_oob_y);
    let e_oob_z = bin(exprs, BinaryOperator::GreaterEqual, e_z, e_d);
    let e_oob = bin(exprs, BinaryOperator::LogicalOr, e_oob_xy, e_oob_z);

    // Emit range 2 (strictly after OOB early return): data/dirty bases, linear texel index,
    // 4 payload pointers + components, and dirty bitmask word pointer + bit mask.
    let e_data_base_idx = bin(exprs, BinaryOperator::Add, e_hdr, e_3);
    let e_data_base_ptr = acc(exprs, e_spill, e_data_base_idx);
    let e_data_base = ld(exprs, e_data_base_ptr);
    let e_dirty_base_idx = bin(exprs, BinaryOperator::Add, e_hdr, e_4);
    let e_dirty_base_ptr = acc(exprs, e_spill, e_dirty_base_idx);
    let e_dirty_base = ld(exprs, e_dirty_base_ptr);
    let e_zh = bin(exprs, BinaryOperator::Multiply, e_z, e_h);
    let e_zhy = bin(exprs, BinaryOperator::Add, e_zh, e_y);
    let e_zhyw = bin(exprs, BinaryOperator::Multiply, e_zhy, e_w);
    let e_idx = bin(exprs, BinaryOperator::Add, e_zhyw, e_x);
    let e_idx4 = bin(exprs, BinaryOperator::Multiply, e_idx, e_4);
    let e_off0 = bin(exprs, BinaryOperator::Add, e_data_base, e_idx4);
    let e_off1 = bin(exprs, BinaryOperator::Add, e_off0, e_1);
    let e_off2 = bin(exprs, BinaryOperator::Add, e_off0, e_2);
    let e_off3 = bin(exprs, BinaryOperator::Add, e_off0, e_3);
    let e_ptr0 = acc(exprs, e_spill, e_off0);
    let e_ptr1 = acc(exprs, e_spill, e_off1);
    let e_ptr2 = acc(exprs, e_spill, e_off2);
    let e_ptr3 = acc(exprs, e_spill, e_off3);
    let e_vx = push(exprs, Expression::AccessIndex { base: e_val, index: 0 });
    let e_vy = push(exprs, Expression::AccessIndex { base: e_val, index: 1 });
    let e_vz = push(exprs, Expression::AccessIndex { base: e_val, index: 2 });
    let e_vw = push(exprs, Expression::AccessIndex { base: e_val, index: 3 });
    let e_dirty_word_off = bin(exprs, BinaryOperator::ShiftRight, e_idx, e_5);
    let e_dirty_word_idx = bin(exprs, BinaryOperator::Add, e_dirty_base, e_dirty_word_off);
    let e_dirty_ptr = acc(exprs, e_spill, e_dirty_word_idx);
    let e_dirty_bit = bin(exprs, BinaryOperator::And, e_idx, e_31);
    let e_dirty_mask = bin(exprs, BinaryOperator::ShiftLeft, e_1, e_dirty_bit);

    let mut oob_accept = Block::new();
    oob_accept.push(Statement::Return { value: None }, Span::UNDEFINED);

    func.body
        .push(Statement::Emit(Range::new_from_bounds(e_hdr, e_oob)), Span::UNDEFINED);
    func.body.push(
        Statement::If {
            condition: e_oob,
            accept: oob_accept,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_data_base_idx, e_dirty_mask)),
        Span::UNDEFINED,
    );
    for (pointer, value) in [
        (e_ptr0, e_vx),
        (e_ptr1, e_vy),
        (e_ptr2, e_vz),
        (e_ptr3, e_vw),
    ] {
        func.body
            .push(Statement::Store { pointer, value }, Span::UNDEFINED);
    }
    func.body.push(
        Statement::Atomic {
            pointer: e_dirty_ptr,
            fun: AtomicFunction::InclusiveOr,
            value: e_dirty_mask,
            result: None,
        },
        Span::UNDEFINED,
    );

    func
}

/// Build `pg6_st_spill_dims_2d(slot: u32) -> vec2<u32>` or
/// `pg6_st_spill_dims_3d(slot: u32) -> vec3<u32>` reading `[width, height (, depth)]` from
/// `pg6_st_spill[slot * 8u + 0..2]`.
fn build_fn_pg6_st_spill_dims(
    spill_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    result_vec_ty: Handle<Type>,
    is_3d: bool,
) -> Function {
    let mut func = Function {
        name: Some(if is_3d { ST_SPILL_FN_DIMS_3D } else { ST_SPILL_FN_DIMS_2D }.to_string()),
        arguments: vec![FunctionArgument {
            name: Some("slot".to_string()),
            ty: u32_ty,
            binding: None,
        }],
        result: Some(FunctionResult {
            ty: result_vec_ty,
            binding: None,
        }),
        ..Function::default()
    };

    let push = |exprs: &mut Arena<Expression>, e: Expression| exprs.append(e, Span::UNDEFINED);
    let bin = |exprs: &mut Arena<Expression>, op, left, right| {
        push(exprs, Expression::Binary { op, left, right })
    };
    let acc = |exprs: &mut Arena<Expression>, base, index| {
        push(exprs, Expression::Access { base, index })
    };
    let ld = |exprs: &mut Arena<Expression>, pointer| push(exprs, Expression::Load { pointer });

    let exprs = &mut func.expressions;
    // Pre-emitted expressions (never inside `Statement::Emit`).
    let e_slot = push(exprs, Expression::FunctionArgument(0));
    let e_spill = push(exprs, Expression::GlobalVariable(spill_global));
    let e_1 = push(exprs, Expression::Literal(Literal::U32(1)));
    let e_2 = is_3d.then(|| push(exprs, Expression::Literal(Literal::U32(2))));
    let e_8 = push(exprs, Expression::Literal(Literal::U32(8)));

    // Emitted header reads and vector compose.
    let e_hdr = bin(exprs, BinaryOperator::Multiply, e_slot, e_8);
    let e_w_ptr = acc(exprs, e_spill, e_hdr);
    let e_w = ld(exprs, e_w_ptr);
    let e_h_idx = bin(exprs, BinaryOperator::Add, e_hdr, e_1);
    let e_h_ptr = acc(exprs, e_spill, e_h_idx);
    let e_h = ld(exprs, e_h_ptr);
    let components = if let Some(lit_2) = e_2 {
        let e_d_idx = bin(exprs, BinaryOperator::Add, e_hdr, lit_2);
        let e_d_ptr = acc(exprs, e_spill, e_d_idx);
        let e_d = ld(exprs, e_d_ptr);
        vec![e_w, e_h, e_d]
    } else {
        vec![e_w, e_h]
    };
    let e_vec = push(
        exprs,
        Expression::Compose {
            ty: result_vec_ty,
            components,
        },
    );

    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_hdr, e_vec)),
        Span::UNDEFINED,
    );
    func.body
        .push(Statement::Return { value: Some(e_vec) }, Span::UNDEFINED);

    func
}

fn collect_emitted_exprs(func: &Function) -> Vec<bool> {
    let mut emitted = vec![false; func.expressions.len()];
    fn scan(block: &Block, emitted: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if h.index() < emitted.len() {
                            emitted[h.index()] = true;
                        }
                    }
                }
                Statement::Block(inner) => scan(inner, emitted),
                Statement::If { accept, reject, .. } => {
                    scan(accept, emitted);
                    scan(reject, emitted);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        scan(&c.body, emitted);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    scan(body, emitted);
                    scan(continuing, emitted);
                }
                _ => {}
            }
        }
    }
    scan(&func.body, &mut emitted);
    emitted
}

fn scan_st_spill_dims_needs(
    func: &Function,
    spilled_slots: &[Option<(u32, ImageDimension, ScalarKind)>],
    needs: &mut StSpillDimsNeeds,
) {
    let mut emitted: Option<Vec<bool>> = None;
    for (h, expr) in func.expressions.iter() {
        if let Expression::ImageQuery {
            image,
            query: naga::ImageQuery::Size { level: None },
        } = *expr
            && let Ok(Expression::GlobalVariable(g)) = func.expressions.try_get(image)
            && let Some((_, dim, _)) = spilled_slots.get(g.index()).copied().flatten()
        {
            let is_emitted = emitted.get_or_insert_with(|| collect_emitted_exprs(func))[h.index()];
            match dim {
                ImageDimension::D2 => {
                    needs.any_2d_query = true;
                    if is_emitted {
                        needs.need_2d_fn = true;
                    }
                }
                ImageDimension::D3 => {
                    needs.any_3d_query = true;
                    if is_emitted {
                        needs.need_3d_fn = true;
                    }
                }
                _ => {}
            }
        }
    }
}

fn remap_function_handles_in_block(block: &mut Block, fn_map: &[Handle<Function>]) {
    for stmt in block.iter_mut() {
        match stmt {
            Statement::Call { function, .. } => {
                *function = fn_map[function.index()];
            }
            Statement::Block(inner) => remap_function_handles_in_block(inner, fn_map),
            Statement::If { accept, reject, .. } => {
                remap_function_handles_in_block(accept, fn_map);
                remap_function_handles_in_block(reject, fn_map);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    remap_function_handles_in_block(&mut c.body, fn_map);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                remap_function_handles_in_block(body, fn_map);
                remap_function_handles_in_block(continuing, fn_map);
            }
            _ => {}
        }
    }
}

fn remap_function_handles_in_func(func: &mut Function, fn_map: &[Handle<Function>]) {
    for (_, expr) in func.expressions.iter_mut() {
        if let Expression::CallResult(ref mut fh) = *expr {
            *fh = fn_map[fh.index()];
        }
    }
    remap_function_handles_in_block(&mut func.body, fn_map);
}

/// Insert `pg6_st_spill_store_raw` (and optional `pg6_st_spill_dims_{2d,3d}`) at the start of
/// `module.functions` so every pre-existing helper function (including `pg6_ro_pack_*`) and entry
/// point can call them in valid topological order.
fn prepend_st_spill_helpers(
    module: &mut Module,
    spill_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
    vec2_u32_ty: Option<Handle<Type>>,
    vec3_u32_ty: Option<Handle<Type>>,
    needs: StSpillDimsNeeds,
) -> (StSpillHelpers, usize) {
    let mut new_funcs: Arena<Function> = Arena::new();
    let fn_store_raw = new_funcs.append(
        build_fn_pg6_st_spill_store_raw(spill_global, u32_ty, vec4_u32_ty),
        Span::UNDEFINED,
    );
    let fn_dims_2d = needs.need_2d_fn.then(|| {
        new_funcs.append(
            build_fn_pg6_st_spill_dims(
                spill_global,
                u32_ty,
                vec2_u32_ty.expect("vec2<u32> type required for 2D dims helper"),
                false,
            ),
            Span::UNDEFINED,
        )
    });
    let fn_dims_3d = needs.need_3d_fn.then(|| {
        new_funcs.append(
            build_fn_pg6_st_spill_dims(
                spill_global,
                u32_ty,
                vec3_u32_ty.expect("vec3<u32> type required for 3D dims helper"),
                true,
            ),
            Span::UNDEFINED,
        )
    });
    let helper_count = new_funcs.len();

    let old_funcs = std::mem::take(&mut module.functions);
    if !old_funcs.is_empty() {
        let mut fn_map: Vec<Handle<Function>> = Vec::with_capacity(old_funcs.len());
        for (old_h, func) in old_funcs.iter() {
            let new_h = new_funcs.append(func.clone(), old_funcs.get_span(old_h));
            fn_map.push(new_h);
        }
        for (fh, func) in new_funcs.iter_mut() {
            if fh.index() >= helper_count {
                remap_function_handles_in_func(func, &fn_map);
            }
        }
        for ep in &mut module.entry_points {
            remap_function_handles_in_func(&mut ep.function, &fn_map);
        }
    }
    module.functions = new_funcs;

    (
        StSpillHelpers {
            fn_store_raw,
            fn_dims_2d,
            fn_dims_3d,
        },
        helper_count,
    )
}

fn rewrite_st_spill_block(
    block: &mut Block,
    exprs: &mut Arena<Expression>,
    spilled_slots: &[Option<(u32, ImageDimension, ScalarKind)>],
    fn_store_raw: Handle<Function>,
) {
    let old = std::mem::replace(block, Block::new());
    for (mut stmt, span) in old.span_into_iter() {
        match &mut stmt {
            Statement::ImageStore {
                image,
                coordinate,
                array_index: None,
                value,
            } => {
                let target_slot = match exprs.try_get(*image).ok() {
                    Some(Expression::GlobalVariable(g)) => {
                        spilled_slots.get(g.index()).copied().flatten()
                    }
                    _ => None,
                };
                if let Some((slot, dim, scalar_kind)) = target_slot {
                    let coord_h = *coordinate;
                    let val_h = *value;
                    // Append pre-emitted literals FIRST so the emitted ops remain one contiguous range.
                    let e_slot = exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
                    let e_z_const = (dim == ImageDimension::D2)
                        .then(|| exprs.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED));

                    let e_cx_raw = exprs.append(
                        Expression::AccessIndex {
                            base: coord_h,
                            index: 0,
                        },
                        span,
                    );
                    let e_cy_raw = exprs.append(
                        Expression::AccessIndex {
                            base: coord_h,
                            index: 1,
                        },
                        span,
                    );
                    let e_cx = exprs.append(
                        Expression::As {
                            expr: e_cx_raw,
                            kind: ScalarKind::Uint,
                            convert: Some(4),
                        },
                        span,
                    );
                    let e_cy = exprs.append(
                        Expression::As {
                            expr: e_cy_raw,
                            kind: ScalarKind::Uint,
                            convert: Some(4),
                        },
                        span,
                    );
                    let (e_cz, mut last_emitted) = if dim == ImageDimension::D3 {
                        let e_cz_raw = exprs.append(
                            Expression::AccessIndex {
                                base: coord_h,
                                index: 2,
                            },
                            span,
                        );
                        let e_cz = exprs.append(
                            Expression::As {
                                expr: e_cz_raw,
                                kind: ScalarKind::Uint,
                                convert: Some(4),
                            },
                            span,
                        );
                        (e_cz, e_cz)
                    } else {
                        (e_z_const.expect("2D spill must have literal z=0u"), e_cy)
                    };
                    // Avoid an identity `bitcast<vec4<u32>>(vec4<u32>)` when the storage texture's
                    // value is already `vec4<u32>` (e.g. `r32uint`, `rg32uint`, `rgba32uint`).
                    let e_val_u32 = if scalar_kind == ScalarKind::Uint {
                        val_h
                    } else {
                        let casted = exprs.append(
                            Expression::As {
                                expr: val_h,
                                kind: ScalarKind::Uint,
                                convert: None,
                            },
                            span,
                        );
                        last_emitted = casted;
                        casted
                    };

                    block.push(
                        Statement::Emit(Range::new_from_bounds(e_cx_raw, last_emitted)),
                        span,
                    );
                    block.push(
                        Statement::Call {
                            function: fn_store_raw,
                            arguments: vec![e_slot, e_cx, e_cy, e_cz, e_val_u32],
                            result: None,
                        },
                        span,
                    );
                    continue;
                }
            }
            Statement::Block(inner) => {
                rewrite_st_spill_block(inner, exprs, spilled_slots, fn_store_raw);
            }
            Statement::If { accept, reject, .. } => {
                rewrite_st_spill_block(accept, exprs, spilled_slots, fn_store_raw);
                rewrite_st_spill_block(reject, exprs, spilled_slots, fn_store_raw);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    rewrite_st_spill_block(&mut c.body, exprs, spilled_slots, fn_store_raw);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                rewrite_st_spill_block(body, exprs, spilled_slots, fn_store_raw);
                rewrite_st_spill_block(continuing, exprs, spilled_slots, fn_store_raw);
            }
            _ => {}
        }
        block.push(stmt, span);
    }
}

fn rewrite_st_spill_dims_in_function(
    func: &mut Function,
    spilled_slots: &[Option<(u32, ImageDimension, ScalarKind)>],
    helpers: StSpillHelpers,
    vec2_u32_ty: Option<Handle<Type>>,
    vec3_u32_ty: Option<Handle<Type>>,
) {
    let has_dims_query = func.expressions.iter().any(|(_, expr)| {
        matches!(
            *expr,
            Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level: None },
            } if matches!(
                func.expressions.try_get(image),
                Ok(Expression::GlobalVariable(g)) if spilled_slots.get(g.index()).copied().flatten().is_some()
            )
        )
    });
    if !has_dims_query {
        return;
    }

    let emitted = collect_emitted_exprs(func);
    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut call_replacements: Vec<Option<(Handle<Function>, Handle<Expression>, Handle<Expression>)>> =
        vec![None; old_len];

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        let span = func.expressions.get_span(old_h);
        if let Expression::ImageQuery {
            image,
            query: naga::ImageQuery::Size { level: None },
        } = *expr
            && let Ok(Expression::GlobalVariable(g)) = func.expressions.try_get(image)
            && let Some((slot, dim, _)) = spilled_slots.get(g.index()).copied().flatten()
        {
            if !emitted[old_idx] {
                let z_ty = if dim == ImageDimension::D3 {
                    vec3_u32_ty.expect("vec3<u32> type must exist for 3D dims query")
                } else {
                    vec2_u32_ty.expect("vec2<u32> type must exist for 2D dims query")
                };
                let zero = new_exprs.append(Expression::ZeroValue(z_ty), span);
                old_to_new[old_idx] = Some(zero);
                continue;
            }
            let fn_dims = if dim == ImageDimension::D3 {
                helpers
                    .fn_dims_3d
                    .expect("pg6_st_spill_dims_3d helper must exist")
            } else {
                helpers
                    .fn_dims_2d
                    .expect("pg6_st_spill_dims_2d helper must exist")
            };
            let slot_lit =
                new_exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
            let call_res = new_exprs.append(Expression::CallResult(fn_dims), span);
            call_replacements[old_idx] = Some((fn_dims, slot_lit, call_res));
            old_to_new[old_idx] = Some(call_res);
            continue;
        }

        let mut cloned = expr.clone();
        remap_expr_handles(&mut cloned, &mut |child| {
            old_to_new[child.index()].expect("referenced expression must be mapped")
        });
        let new_h = new_exprs.append(cloned, span);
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
            if let Some((function, slot_lit, result)) = call_replacements[old_h.index()] {
                flush(&mut run, out_block);
                out_block.push(
                    Statement::Call {
                        function,
                        arguments: vec![slot_lit],
                        result: Some(result),
                    },
                    span,
                );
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

fn rewrite_st_spill_in_function(
    func: &mut Function,
    spilled_slots: &[Option<(u32, ImageDimension, ScalarKind)>],
    helpers: StSpillHelpers,
    vec2_u32_ty: Option<Handle<Type>>,
    vec3_u32_ty: Option<Handle<Type>>,
) {
    let mut body = std::mem::take(&mut func.body);
    rewrite_st_spill_block(
        &mut body,
        &mut func.expressions,
        spilled_slots,
        helpers.fn_store_raw,
    );
    func.body = body;
    rewrite_st_spill_dims_in_function(func, spilled_slots, helpers, vec2_u32_ty, vec3_u32_ty);
}

fn collect_eligible_st_spill_candidates(
    module: &Module,
    bindings: &[WgslBindingInfo],
) -> Vec<StSpillCandidate> {
    // Do not double-spill or collide if `@group(3) @binding(6)` is already declared.
    if module.global_variables.iter().any(|(_, v)| {
        v.binding
            .is_some_and(|rb| rb.group == ST_SPILL_BIND_GROUP && rb.binding == ST_SPILL_BINDING)
    }) || bindings
        .iter()
        .any(|b| b.group == ST_SPILL_BIND_GROUP && b.binding == ST_SPILL_BINDING)
    {
        return Vec::new();
    }

    let num_globals = module.global_variables.len();
    if num_globals == 0 {
        return Vec::new();
    }

    let call_args = collect_call_arg_globals(module);
    let mut is_candidate = vec![false; num_globals];
    let mut raw_candidates: Vec<StSpillCandidate> = Vec::new();
    {
        let slot_index = SlotIndex::new(bindings);
        for (handle, var) in module.global_variables.iter() {
            if var.space != AddressSpace::Handle || call_args[handle.index()] {
                continue;
            }
            let Some(rb) = var.binding else {
                continue;
            };
            if rb.group == RUNTIME_OWNED_GROUP {
                continue;
            }
            let TypeInner::Image {
                dim,
                arrayed: false,
                class: ImageClass::Storage { format, access },
            } = module.types[var.ty].inner
            else {
                continue;
            };
            if !matches!(dim, ImageDimension::D2 | ImageDimension::D3)
                || !access.contains(StorageAccess::STORE)
                || access.contains(StorageAccess::ATOMIC)
            {
                continue;
            }
            let Some(b_idx) = slot_index.get(rb.group, rb.binding) else {
                continue;
            };
            let binfo = &bindings[b_idx];
            if binfo.kind != "storage-texture" {
                continue;
            }
            let storage_format = binfo
                .storage_format
                .unwrap_or_else(|| naga_storage_format_to_wgpu_code(format));
            is_candidate[handle.index()] = true;
            raw_candidates.push(StSpillCandidate {
                handle,
                b_idx,
                slot_key: (rb.group, rb.binding),
                dim,
                scalar_kind: Scalar::from(format).kind,
                storage_format,
            });
        }
    }

    if raw_candidates.is_empty() {
        return Vec::new();
    }

    // Disqualify any candidate with `ImageLoad`, `ImageAtomic`, unsupported `ImageQuery`,
    // arrayed `ImageStore`, escaping call argument, or any other non-permitted use.
    let mut disqualified = vec![false; num_globals];
    for ep in &module.entry_points {
        audit_st_spill_uses_in_function(&ep.function, &is_candidate, &mut disqualified);
    }
    for (_, func) in module.functions.iter() {
        audit_st_spill_uses_in_function(func, &is_candidate, &mut disqualified);
    }

    raw_candidates
        .into_iter()
        .filter(|c| !disqualified[c.handle.index()])
        .collect()
}

/// Returns `true` iff `module` has at least one storage-texture binding eligible for `st_spill`
/// compaction (without mutating `module` or `bindings`).
pub(super) fn has_spillable_storage_texture(module: &Module, bindings: &[WgslBindingInfo]) -> bool {
    !collect_eligible_st_spill_candidates(module, bindings).is_empty()
}

/// Losslessly spill excess write-only-in-practice `texture_storage_2d` / `texture_storage_3d`
/// globals into `@group(3) @binding(6)` (`pg6_st_spill: array<atomic<u32>>`) ONLY when
/// `counts.storage_textures > limits.max_storage_textures` AND
/// `counts.storage_buffers + 1 <= limits.max_storage_buffers`.
///
/// Consumes `+1 SB` and `+0 UB`. Returns `Some(StageStSpill)` when compaction fired, or `None`
/// when within limits, out of SB headroom, or no eligible write-only storage textures exist.
pub(super) fn spill_over_limit_storage_textures(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> Option<StageStSpill> {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    if counts.storage_textures <= limits.max_storage_textures
        || counts.storage_buffers.saturating_add(1) > limits.max_storage_buffers
    {
        return None;
    }
    let overflow = counts.storage_textures - limits.max_storage_textures;

    let mut eligible = collect_eligible_st_spill_candidates(module, bindings);
    if eligible.is_empty() {
        return None;
    }

    let num_globals = module.global_variables.len();
    let spill_count = overflow.min(eligible.len());
    // Selection priority: prefer spilling `3d` storage textures first (highest `(group, binding)`
    // first), then highest `(group, binding)` `2d` storage textures so all 8 `2d` UAVs remain
    // direct on the dominant `8×2D + 2×3D` stages.
    eligible.sort_unstable_by_key(|c| (c.dim != ImageDimension::D3, Reverse(c.slot_key)));
    let mut chosen: Vec<StSpillCandidate> = eligible.into_iter().take(spill_count).collect();
    // Assign deterministic contiguous slots `0..M-1` in ascending `(group, binding)` order.
    chosen.sort_unstable_by_key(|c| c.slot_key);

    let mut spilled_slots: Vec<Option<(u32, ImageDimension, ScalarKind)>> = vec![None; num_globals];
    let mut entries: Vec<StSpillEntry> = Vec::with_capacity(chosen.len());
    for (slot_idx, cand) in chosen.iter().enumerate() {
        let slot = slot_idx as u32;
        spilled_slots[cand.handle.index()] = Some((slot, cand.dim, cand.scalar_kind));
        let binfo = &bindings[cand.b_idx];
        entries.push(StSpillEntry {
            slot,
            view_dimension: dim_to_view_dimension(cand.dim),
            storage_format: cand.storage_format,
            source: binfo.source.map(SidecarBindingSource::from),
        });
    }

    let mut dims_needs = StSpillDimsNeeds::default();
    for ep in &module.entry_points {
        scan_st_spill_dims_needs(&ep.function, &spilled_slots, &mut dims_needs);
    }
    for (_, func) in module.functions.iter() {
        scan_st_spill_dims_needs(func, &spilled_slots, &mut dims_needs);
    }

    let u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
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
    let vec2_u32_ty = dims_needs.any_2d_query.then(|| {
        module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Bi,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        )
    });
    let vec3_u32_ty = dims_needs.any_3d_query.then(|| {
        module.types.insert(
            Type {
                name: None,
                inner: TypeInner::Vector {
                    size: VectorSize::Tri,
                    scalar: Scalar::U32,
                },
            },
            Span::UNDEFINED,
        )
    });
    let atomic_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Atomic(Scalar::U32),
        },
        Span::UNDEFINED,
    );
    let arr_atomic_u32_ty = module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Array {
                base: atomic_u32_ty,
                size: ArraySize::Dynamic,
                stride: 4,
            },
        },
        Span::UNDEFINED,
    );

    let spill_global = module.global_variables.append(
        GlobalVariable {
            name: Some(ST_SPILL_GLOBAL_NAME.to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD | StorageAccess::STORE,
            },
            binding: Some(ResourceBinding {
                group: ST_SPILL_BIND_GROUP,
                binding: ST_SPILL_BINDING,
            }),
            ty: arr_atomic_u32_ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    // Prepend `pg6_st_spill_*` helpers at the start so any pre-existing helper can call them cleanly.
    let (helpers, helper_count) = prepend_st_spill_helpers(
        module,
        spill_global,
        u32_ty,
        vec4_u32_ty,
        vec2_u32_ty,
        vec3_u32_ty,
        dims_needs,
    );

    // Extend `spilled_slots` for the newly appended `spill_global` (`None`).
    spilled_slots.resize(module.global_variables.len(), None);

    for ep in &mut module.entry_points {
        rewrite_st_spill_in_function(
            &mut ep.function,
            &spilled_slots,
            helpers,
            vec2_u32_ty,
            vec3_u32_ty,
        );
    }
    for (fh, func) in module.functions.iter_mut() {
        if fh.index() >= helper_count {
            rewrite_st_spill_in_function(func, &spilled_slots, helpers, vec2_u32_ty, vec3_u32_ty);
        }
    }

    let mut actions = vec![GlobalAction::Keep; module.global_variables.len()];
    for cand in &chosen {
        actions[cand.handle.index()] = GlobalAction::Prune;
    }
    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);

    bindings.push(WgslBindingInfo {
        group: ST_SPILL_BIND_GROUP,
        binding: ST_SPILL_BINDING,
        kind: "storage",
        name: ST_SPILL_GLOBAL_NAME.to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::StSpill),
        unresolved_reason: None,
        sample_type: None,
    });

    Some(StageStSpill {
        group: ST_SPILL_BIND_GROUP,
        binding: ST_SPILL_BINDING,
        entries,
    })
}

#[cfg(test)]
#[path = "binding_pack_st_spill_tests.rs"]
mod tests;
