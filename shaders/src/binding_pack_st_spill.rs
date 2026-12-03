//! Over-limit write-only storage-texture compaction (`st_spill`, `@group(3) @binding(6)`) (`#2419`, `#663`).
//!
//! When a shader stage still exceeds `limits.max_storage_textures` (8) after dead pruning,
//! deduplication, read-only storage-texture demotion, and `ro_pack`, and has at least one free
//! storage-buffer slot (`counts.storage_buffers + 1 <= limits.max_storage_buffers`), this pass
//! losslessly spills the minimal excess (`overflow = ST - max_storage_textures`) of strictly
//! write-only `texture_storage_2d` / `texture_storage_3d` bindings into a single runtime-managed
//! atomic storage buffer at `@group(3) @binding(6)`:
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
    AddressSpace, Arena, ArraySize, AtomicFunction, BinaryOperator, Block, Expression, Function,
    FunctionArgument, GlobalVariable, Handle, ImageClass, ImageDimension, Literal,
    MemoryDecorations, Module, Range, ResourceBinding, Scalar, ScalarKind, Span, Statement,
    StorageAccess, StorageFormat, Type, TypeInner, VectorSize,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimits,
    collect_call_arg_globals, rebuild_globals_with_remap, sync_bindings_with_module,
    visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};
use crate::reflect::{
    ST_SPILL_BIND_GROUP, ST_SPILL_BINDING, SidecarBindingSource, StSpillEntry, StageStSpill,
};

/// WGSL global variable name for `@group(3) @binding(6)`.
pub const ST_SPILL_GLOBAL_NAME: &str = "pg6_st_spill";

/// WGSL helper function name for spilled storage-texture writes.
pub const ST_SPILL_FN_STORE_RAW: &str = "pg6_st_spill_store_raw";

struct StSpillCandidate {
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    slot_key: (u32, u32),
    dim: ImageDimension,
    scalar_kind: ScalarKind,
    storage_format: u8,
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

/// Disqualify any candidate storage-texture global used in any expression (including `ImageLoad`,
/// `ImageQuery` / `textureDimensions`, `ImageSample`, etc.) or any statement other than a
/// non-arrayed `Statement::ImageStore`.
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

    // Any expression taking a candidate storage texture as a child (`ImageLoad`, `ImageQuery`,
    // `ImageSample`, `Load`, `Access`, etc.) disqualifies it immediately.
    for (h, expr) in func.expressions.iter() {
        if global_exprs[h.index()].is_some() {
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
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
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
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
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
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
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
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    // Non-arrayed `ImageStore` is the one permitted use of a spilled UAV.
                    if let Some(a) = array_index {
                        mark_bad(*image, global_exprs, disq);
                        mark_bad(*a, global_exprs, disq);
                    }
                    mark_bad(*coordinate, global_exprs, disq);
                    mark_bad(*value, global_exprs, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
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
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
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
                    acceleration_structure,
                    descriptor,
                    payload,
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
    let mut func = Function {
        name: Some(ST_SPILL_FN_STORE_RAW.to_string()),
        arguments: vec![
            FunctionArgument {
                name: Some("slot".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("x".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("y".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("z".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("val".to_string()),
                ty: vec4_u32_ty,
                binding: None,
            },
        ],
        result: None,
        ..Function::default()
    };

    // Pre-emitted expressions (never inside `Statement::Emit`).
    let e_slot = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let e_x = func
        .expressions
        .append(Expression::FunctionArgument(1), Span::UNDEFINED);
    let e_y = func
        .expressions
        .append(Expression::FunctionArgument(2), Span::UNDEFINED);
    let e_z = func
        .expressions
        .append(Expression::FunctionArgument(3), Span::UNDEFINED);
    let e_val = func
        .expressions
        .append(Expression::FunctionArgument(4), Span::UNDEFINED);
    let e_spill = func
        .expressions
        .append(Expression::GlobalVariable(spill_global), Span::UNDEFINED);
    let e_1 = func
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let e_2 = func
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
    let e_3 = func
        .expressions
        .append(Expression::Literal(Literal::U32(3)), Span::UNDEFINED);
    let e_4 = func
        .expressions
        .append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED);
    let e_5 = func
        .expressions
        .append(Expression::Literal(Literal::U32(5)), Span::UNDEFINED);
    let e_8 = func
        .expressions
        .append(Expression::Literal(Literal::U32(8)), Span::UNDEFINED);
    let e_31 = func
        .expressions
        .append(Expression::Literal(Literal::U32(31)), Span::UNDEFINED);

    // Emit range 1: header bounds lookup (`w`, `h`, `d`) and OOB check (`x >= w || y >= h || z >= d`).
    let e_hdr = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_slot,
            right: e_8,
        },
        Span::UNDEFINED,
    );
    let e_w_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_hdr,
        },
        Span::UNDEFINED,
    );
    let e_w = func.expressions.append(
        Expression::Load { pointer: e_w_ptr },
        Span::UNDEFINED,
    );
    let e_h_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_hdr,
            right: e_1,
        },
        Span::UNDEFINED,
    );
    let e_h_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_h_idx,
        },
        Span::UNDEFINED,
    );
    let e_h = func.expressions.append(
        Expression::Load { pointer: e_h_ptr },
        Span::UNDEFINED,
    );
    let e_d_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_hdr,
            right: e_2,
        },
        Span::UNDEFINED,
    );
    let e_d_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_d_idx,
        },
        Span::UNDEFINED,
    );
    let e_d = func.expressions.append(
        Expression::Load { pointer: e_d_ptr },
        Span::UNDEFINED,
    );
    let e_oob_x = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::GreaterEqual,
            left: e_x,
            right: e_w,
        },
        Span::UNDEFINED,
    );
    let e_oob_y = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::GreaterEqual,
            left: e_y,
            right: e_h,
        },
        Span::UNDEFINED,
    );
    let e_oob_xy = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::LogicalOr,
            left: e_oob_x,
            right: e_oob_y,
        },
        Span::UNDEFINED,
    );
    let e_oob_z = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::GreaterEqual,
            left: e_z,
            right: e_d,
        },
        Span::UNDEFINED,
    );
    let e_oob = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::LogicalOr,
            left: e_oob_xy,
            right: e_oob_z,
        },
        Span::UNDEFINED,
    );

    // Emit range 2 (strictly after OOB early return): data/dirty bases, linear texel index,
    // 4 payload pointers + components, and dirty bitmask word pointer + bit mask.
    let e_data_base_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_hdr,
            right: e_3,
        },
        Span::UNDEFINED,
    );
    let e_data_base_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_data_base_idx,
        },
        Span::UNDEFINED,
    );
    let e_data_base = func.expressions.append(
        Expression::Load {
            pointer: e_data_base_ptr,
        },
        Span::UNDEFINED,
    );
    let e_dirty_base_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_hdr,
            right: e_4,
        },
        Span::UNDEFINED,
    );
    let e_dirty_base_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_dirty_base_idx,
        },
        Span::UNDEFINED,
    );
    let e_dirty_base = func.expressions.append(
        Expression::Load {
            pointer: e_dirty_base_ptr,
        },
        Span::UNDEFINED,
    );
    let e_zh = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_z,
            right: e_h,
        },
        Span::UNDEFINED,
    );
    let e_zhy = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_zh,
            right: e_y,
        },
        Span::UNDEFINED,
    );
    let e_zhyw = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_zhy,
            right: e_w,
        },
        Span::UNDEFINED,
    );
    let e_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_zhyw,
            right: e_x,
        },
        Span::UNDEFINED,
    );
    let e_idx4 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_idx,
            right: e_4,
        },
        Span::UNDEFINED,
    );
    let e_off0 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_data_base,
            right: e_idx4,
        },
        Span::UNDEFINED,
    );
    let e_off1 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_off0,
            right: e_1,
        },
        Span::UNDEFINED,
    );
    let e_off2 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_off0,
            right: e_2,
        },
        Span::UNDEFINED,
    );
    let e_off3 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_off0,
            right: e_3,
        },
        Span::UNDEFINED,
    );
    let e_ptr0 = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_off0,
        },
        Span::UNDEFINED,
    );
    let e_ptr1 = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_off1,
        },
        Span::UNDEFINED,
    );
    let e_ptr2 = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_off2,
        },
        Span::UNDEFINED,
    );
    let e_ptr3 = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_off3,
        },
        Span::UNDEFINED,
    );
    let e_vx = func.expressions.append(
        Expression::AccessIndex {
            base: e_val,
            index: 0,
        },
        Span::UNDEFINED,
    );
    let e_vy = func.expressions.append(
        Expression::AccessIndex {
            base: e_val,
            index: 1,
        },
        Span::UNDEFINED,
    );
    let e_vz = func.expressions.append(
        Expression::AccessIndex {
            base: e_val,
            index: 2,
        },
        Span::UNDEFINED,
    );
    let e_vw = func.expressions.append(
        Expression::AccessIndex {
            base: e_val,
            index: 3,
        },
        Span::UNDEFINED,
    );
    let e_dirty_word_off = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::ShiftRight,
            left: e_idx,
            right: e_5,
        },
        Span::UNDEFINED,
    );
    let e_dirty_word_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_dirty_base,
            right: e_dirty_word_off,
        },
        Span::UNDEFINED,
    );
    let e_dirty_ptr = func.expressions.append(
        Expression::Access {
            base: e_spill,
            index: e_dirty_word_idx,
        },
        Span::UNDEFINED,
    );
    let e_dirty_bit = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::And,
            left: e_idx,
            right: e_31,
        },
        Span::UNDEFINED,
    );
    let e_dirty_mask = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::ShiftLeft,
            left: e_1,
            right: e_dirty_bit,
        },
        Span::UNDEFINED,
    );

    let mut oob_accept = Block::new();
    oob_accept.push(Statement::Return { value: None }, Span::UNDEFINED);

    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_hdr, e_oob)),
        Span::UNDEFINED,
    );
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
    func.body.push(
        Statement::Store {
            pointer: e_ptr0,
            value: e_vx,
        },
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Store {
            pointer: e_ptr1,
            value: e_vy,
        },
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Store {
            pointer: e_ptr2,
            value: e_vz,
        },
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Store {
            pointer: e_ptr3,
            value: e_vw,
        },
        Span::UNDEFINED,
    );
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

/// Insert `pg6_st_spill_store_raw` at index `0` of `module.functions` so every pre-existing helper
/// function (including `pg6_ro_pack_*`) and entry point can call it in valid topological order.
fn prepend_st_spill_helper(
    module: &mut Module,
    spill_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
) -> Handle<Function> {
    let mut new_funcs: Arena<Function> = Arena::new();
    let fn_store_raw = new_funcs.append(
        build_fn_pg6_st_spill_store_raw(spill_global, u32_ty, vec4_u32_ty),
        Span::UNDEFINED,
    );

    let old_funcs = std::mem::take(&mut module.functions);
    if !old_funcs.is_empty() {
        let mut fn_map: Vec<Handle<Function>> = Vec::with_capacity(old_funcs.len());
        for (old_h, func) in old_funcs.iter() {
            let new_h = new_funcs.append(func.clone(), old_funcs.get_span(old_h));
            fn_map.push(new_h);
        }
        for (fh, func) in new_funcs.iter_mut() {
            if fh != fn_store_raw {
                remap_function_handles_in_func(func, &fn_map);
            }
        }
        for ep in &mut module.entry_points {
            remap_function_handles_in_func(&mut ep.function, &fn_map);
        }
    }
    module.functions = new_funcs;
    fn_store_raw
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

fn rewrite_st_spill_in_function(
    func: &mut Function,
    spilled_slots: &[Option<(u32, ImageDimension, ScalarKind)>],
    fn_store_raw: Handle<Function>,
) {
    let mut body = std::mem::take(&mut func.body);
    rewrite_st_spill_block(&mut body, &mut func.expressions, spilled_slots, fn_store_raw);
    func.body = body;
}

/// Losslessly spill excess strictly write-only `texture_storage_2d` / `texture_storage_3d` globals
/// into `@group(3) @binding(6)` (`pg6_st_spill: array<atomic<u32>>`) ONLY when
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

    // Do not double-spill or collide if `@group(3) @binding(6)` is already declared.
    if module.global_variables.iter().any(|(_, v)| {
        v.binding
            .is_some_and(|rb| rb.group == ST_SPILL_BIND_GROUP && rb.binding == ST_SPILL_BINDING)
    }) || bindings
        .iter()
        .any(|b| b.group == ST_SPILL_BIND_GROUP && b.binding == ST_SPILL_BINDING)
    {
        return None;
    }

    let num_globals = module.global_variables.len();
    if num_globals == 0 {
        return None;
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
                || access != StorageAccess::STORE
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
        return None;
    }

    // Disqualify any candidate with `ImageLoad`, `ImageQuery` (`textureDimensions`), `ImageAtomic`,
    // escaping call argument, or any other non-`ImageStore` use.
    let mut disqualified = vec![false; num_globals];
    for ep in &module.entry_points {
        audit_st_spill_uses_in_function(&ep.function, &is_candidate, &mut disqualified);
    }
    for (_, func) in module.functions.iter() {
        audit_st_spill_uses_in_function(func, &is_candidate, &mut disqualified);
    }

    let mut eligible: Vec<StSpillCandidate> = raw_candidates
        .into_iter()
        .filter(|c| !disqualified[c.handle.index()])
        .collect();
    if eligible.is_empty() {
        return None;
    }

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

    // Prepend `pg6_st_spill_store_raw` at index 0 so any pre-existing helper can call it cleanly.
    let fn_store_raw = prepend_st_spill_helper(module, spill_global, u32_ty, vec4_u32_ty);

    // Extend `spilled_slots` for the newly appended `spill_global` (`None`).
    spilled_slots.resize(module.global_variables.len(), None);

    for ep in &mut module.entry_points {
        rewrite_st_spill_in_function(&mut ep.function, &spilled_slots, fn_store_raw);
    }
    for (fh, func) in module.functions.iter_mut() {
        if fh != fn_store_raw {
            rewrite_st_spill_in_function(func, &spilled_slots, fn_store_raw);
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
mod tests {
    use std::collections::BTreeSet;
    use std::fmt::Write as _;

    use naga::valid::{Capabilities, ValidationFlags, Validator};

    use super::*;
    use crate::binding_pack::{
        RT_ARENA_STORAGE_BUFFER_COUNT, StageBindingLimitAudit, compact_module_bindings_with_packs,
    };
    use crate::convert::ShaderStage;
    use crate::ir_opt::validate_module_expression_scopes;
    use crate::rdna2_to_wgsl::{
        CbvIndexedHeapSource, CbvRefSource, WGPU_STORAGE_FORMAT_RGBA8_UNORM,
    };
    use crate::reflect::{
        RO_PACK_BIND_GROUP, RO_PACK_BINDING, SidecarBinding, SidecarBindingKind,
        SidecarBuildOptions, SidecarStageEntry, SidecarStageInput, StageReflectionSidecar,
    };

    fn validate_and_roundtrip(module: &Module) -> String {
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
        let info = validator
            .validate(module)
            .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
        validate_module_expression_scopes(module)
            .unwrap_or_else(|e| panic!("expression scope validation failed: {e}"));
        let wgsl = naga::back::wgsl::write_string(
            module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("naga WGSL emit failed");
        let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
            panic!(
                "WGSL reparse failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string(&wgsl)
            )
        });
        let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
        rev.validate(&reparsed).unwrap_or_else(|e| {
            panic!(
                "WGSL revalidate failed:\n{}\nWGSL:\n{wgsl}",
                e.emit_to_string(&wgsl)
            )
        });
        wgsl
    }

    fn make_st_binding(
        group: u32,
        binding: u32,
        name: String,
        dim: &'static str,
        storage_format: u8,
        source: Option<WgslBindingSource>,
    ) -> WgslBindingInfo {
        WgslBindingInfo {
            group,
            binding,
            kind: "storage-texture",
            name,
            view_dimension: Some(dim),
            storage_format: Some(storage_format),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source,
            unresolved_reason: None,
            sample_type: None,
        }
    }

    fn make_cbv_binding(
        group: u32,
        binding: u32,
        name: String,
        vec4_count: u32,
        source: Option<WgslBindingSource>,
    ) -> WgslBindingInfo {
        WgslBindingInfo {
            group,
            binding,
            kind: "uniform",
            name,
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(vec4_count * 16),
            highest_vec4_offset: Some(vec4_count.saturating_sub(1)),
            source,
            unresolved_reason: None,
            sample_type: None,
        }
    }

    fn make_sb_binding(
        group: u32,
        binding: u32,
        writable: bool,
        name: String,
        source: Option<WgslBindingSource>,
    ) -> WgslBindingInfo {
        WgslBindingInfo {
            group,
            binding,
            kind: if writable {
                "storage"
            } else {
                "read-only-storage"
            },
            name,
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source,
            unresolved_reason: None,
            sample_type: None,
        }
    }

    #[test]
    fn spills_two_3d_uavs_and_keeps_all_8_2d_uavs_direct() {
        // Place the 2 3D UAVs at LOW bindings (0, 1) and the 8 2D UAVs at HIGHER bindings (2..9)
        // to prove 3D spill priority wins over binding index and keeps all 8 2D UAVs 100% direct.
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..2u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var uav3d_{i}: texture_storage_3d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                i,
                format!("uav3d_{i}"),
                "3d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..8u32 {
            let b = 2 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav2d_{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav2d_{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: b * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(8, 8, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
               let p3 = vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z));\n\
               let c = vec4<f32>(f32(gid.x), f32(gid.y), 0.5, 1.0);\n",
        );
        for i in 0..2u32 {
            let _ = writeln!(wgsl, "  textureStore(uav3d_{i}, p3, c);");
        }
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(uav2d_{i}, p2, c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_none());
        let sp = st_spill.expect("st_spill must fire on 8x2D + 2x3D");
        assert_eq!((sp.group, sp.binding), (ST_SPILL_BIND_GROUP, ST_SPILL_BINDING));
        assert_eq!(sp.entries.len(), 2);
        for (idx, e) in sp.entries.iter().enumerate() {
            assert_eq!(e.slot, idx as u32);
            assert_eq!(e.view_dimension, "3d");
            assert_eq!(e.storage_format, WGPU_STORAGE_FORMAT_RGBA8_UNORM);
            assert_eq!(
                e.source,
                Some(SidecarBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: (idx as u32) * 32,
                })
            );
        }

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.storage_buffers, 1);
        assert_eq!(audit.counts.uniform_buffers, 0);
        // Every single 2D UAV remains direct.
        for i in 0..8u32 {
            assert!(
                bindings.iter().any(|b| b.name == format!("uav2d_{i}")),
                "uav2d_{i} must remain direct"
            );
        }
        assert!(bindings.iter().any(|b| {
            b.group == ST_SPILL_BIND_GROUP
                && b.binding == ST_SPILL_BINDING
                && b.kind == "storage"
                && b.source == Some(WgslBindingSource::StSpill)
        }));

        let emitted = validate_and_roundtrip(&module);
        assert!(
            emitted.contains("@group(3) @binding(6)")
                && emitted.contains("var<storage, read_write> pg6_st_spill: array<atomic<u32>>;"),
            "missing exact pg6_st_spill declaration in WGSL:\n{emitted}"
        );
        assert!(
            emitted.contains("fn pg6_st_spill_store_raw(slot: u32, x: u32, y: u32, z: u32, val: vec4<u32>)"),
            "missing exact helper signature in WGSL:\n{emitted}"
        );
        for needle in ["atomicLoad", "atomicStore", "atomicOr", ">> 5u", "& 31u", "1u <<", "* 8u", "* 4u"] {
            assert!(emitted.contains(needle), "missing `{needle}` in WGSL:\n{emitted}");
        }
    }

    #[test]
    fn spills_10_3d_uavs_down_to_8_st_and_roundtrips() {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..10u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var vol{i}: texture_storage_3d<rgba16float, write>;"
            );
            bindings.push(make_st_binding(
                0,
                i,
                format!("vol{i}"),
                "3d",
                40, // Rgba16Float
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(4, 4, 4)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               let p = vec3<u32>(gid.x, gid.y, gid.z);\n\
               let c = vec4<f32>(1.0, 2.0, 3.0, 4.0);\n",
        );
        for i in 0..10u32 {
            let _ = writeln!(wgsl, "  textureStore(vol{i}, p, c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_none());
        let sp = st_spill.expect("st_spill must fire on 10x3D");
        assert_eq!(sp.entries.len(), 2);
        // Highest 2 slots (8 and 9) spilled, assigned contiguous slots 0 and 1 in ascending order.
        assert_eq!(sp.entries[0].slot, 0);
        assert_eq!(sp.entries[0].view_dimension, "3d");
        assert_eq!(sp.entries[0].storage_format, 40);
        assert_eq!(
            sp.entries[0].source,
            Some(SidecarBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 8 * 32,
            })
        );
        assert_eq!(sp.entries[1].slot, 1);
        assert_eq!(
            sp.entries[1].source,
            Some(SidecarBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 9 * 32,
            })
        );

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.storage_buffers, 1);
        assert_eq!(audit.counts.uniform_buffers, 0);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn spills_11_2d_uavs_with_12_ub_consuming_zero_extra_ub() {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                4,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..11u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(8, 8, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
               var acc: u32 = 0u;\n",
        );
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  acc = acc ^ cb{i}.data[0].x;");
        }
        wgsl.push_str("  let c = vec4<f32>(bitcast<f32>(acc), 0.0, 0.0, 1.0);\n");
        for i in 0..11u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, p, c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_none());
        let sp = st_spill.expect("st_spill must spill 3 of 11 2D UAVs");
        assert_eq!(sp.entries.len(), 3);
        // Bindings 28, 29, 30 (uav8, uav9, uav10) spilled; uav0..7 remain direct.
        for (slot, orig_idx) in [8u32, 9, 10].into_iter().enumerate() {
            assert_eq!(sp.entries[slot].slot, slot as u32);
            assert_eq!(sp.entries[slot].view_dimension, "2d");
            assert_eq!(
                sp.entries[slot].source,
                Some(SidecarBindingSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: orig_idx * 32,
                })
            );
        }

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12, "MUST consume +0 UB");
        assert_eq!(audit.counts.storage_textures, 8);
        assert_eq!(audit.counts.storage_buffers, 1);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn handles_signed_coords_all_value_types_and_coexists_with_ro_pack_and_rt_arena() {
        // Combine:
        // - `rt_arena = true` (+6 SB in group 3 bindings 16..21)
        // - 14 UB + 8 RO-SB -> Step 5 promotes 2 UB to RO-SB (12 UB, 16 SB) -> wait: to leave 1 SB
        //   slot for `st_spill` AND trigger `ro_pack`, use 15 UB + 9 SB (incl. 6 rt_arena + 3 RW SB
        //   + 5 RO-SB -> 14 SB total, so Step 5 promotes 2 UB -> 13 UB, 16 SB, then Step 8 packs
        //   1 UB + 1 RO-SB into ro_pack -> 12 UB, 16 SB).
        //   To have BOTH `ro_pack` AND `st_spill` fire on the same stage:
        //   Start with 15 UB, 6 rt_arena SB + 8 RO-SB = 14 SB (Wait: Step 5 promotes 2 UB -> 13 UB,
        //   16 SB, then Step 8 needs 1 UB + 1 RO-SB -> 12 UB, 16 SB, leaving 0 free SB).
        //   With `limits.max_storage_buffers = 16`, how can BOTH `ro_pack` and `st_spill` fire?
        //   Start with 13 UB + 8 RW-SB + 6 rt_arena (= 14 SB) + 2 RO-SB = 16 SB? No, then after
        //   ro_pack SB is still 16.
        //   Start with 14 UB + 6 rt_arena + 11 RO-SB = 17 SB (> 16 SB)!
        //   Step 8 packs 2 UB + 2 RO-SB -> 12 UB, 16 SB. Still 16!
        //   Wait: if `max_storage_buffers = 16`, whenever `ro_pack` fires on UB/SB overflow, `SB`
        //   starts at 16 (after Step 5 fills SB to 16) and `ro_pack` packs the minimal `need_sb_pack`
        //   so `SB` lands at 16 — EXCEPT when `ro_pack` packs a pure `UB > 12` stage where `SB < 15`
        //   and Step 5 couldn't promote because of a local `ptr<uniform>` or when `ro_pack` ran
        //   first on a custom stage!
        //   Let's test BOTH:
        //   1. A stage with `rt_arena = true`, a pre-existing `pg6_ro_pack` helper + global at
        //      `@group(3) @binding(5)`, user helper function calling `textureStore` with signed
        //      `vec2<i32>` / `vec3<i32>` coords (including negative coords) and `vec4<f32>`,
        //      `vec4<i32>`, `vec4<u32>` values!
        let mut wgsl = String::from(
            "@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;\n\
             fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {\n\
               let base = pg6_ro_pack[slot * 2u];\n\
               let len = pg6_ro_pack[slot * 2u + 1u];\n\
               if (word_idx < len) { return pg6_ro_pack[base + word_idx]; }\n\
               return 0u;\n\
             }\n",
        );
        let mut bindings = vec![make_sb_binding(
            RO_PACK_BIND_GROUP,
            RO_PACK_BINDING,
            false,
            "pg6_ro_pack".to_string(),
            Some(WgslBindingSource::RoPack),
        )];

        // 8 direct 2D UAVs (bindings 0..7) + 3 spilled 3D UAVs with f32, i32, u32 formats (8, 9, 10).
        for i in 0..8u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var d2_{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                i,
                format!("d2_{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@group(0) @binding(8) var spill_f32: texture_storage_3d<rgba32float, write>;\n\
             @group(0) @binding(9) var spill_i32: texture_storage_3d<rgba32sint, write>;\n\
             @group(0) @binding(10) var spill_u32: texture_storage_3d<rgba32uint, write>;\n",
        );
        bindings.push(make_st_binding(
            0,
            8,
            "spill_f32".to_string(),
            "3d",
            43, // Rgba32Float
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 8 * 32,
            }),
        ));
        bindings.push(make_st_binding(
            0,
            9,
            "spill_i32".to_string(),
            "3d",
            42, // Rgba32Sint
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 9 * 32,
            }),
        ));
        bindings.push(make_st_binding(
            0,
            10,
            "spill_u32".to_string(),
            "3d",
            41, // Rgba32Uint
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                    byte_offset: 16,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 0,
                    index_offset: None,
                },
            )),
        ));

        // User helper function calling `pg6_ro_pack_u32` AND writing to all 3 spilled UAVs
        // (exercising signed negative coords, NaN, -0.0, and INT_MIN bit-exact bitcasts).
        wgsl.push_str(
            "fn write_helper(gid: vec3<u32>) {\n\
               let w = pg6_ro_pack_u32(0u, 0u);\n\
               let neg_p3 = vec3<i32>(i32(gid.x) - 1, i32(gid.y), i32(gid.z));\n\
               let vf = vec4<f32>(bitcast<f32>(w), -0.0, bitcast<f32>(0x7fc00000u), 2.0);\n\
               let vi = vec4<i32>(bitcast<i32>(0x80000000u), -1i, 0i, 42i);\n\
               let vu = vec4<u32>(w, 1u, 2u, 3u);\n\
               textureStore(spill_f32, neg_p3, vf);\n\
               textureStore(spill_i32, neg_p3, vi);\n\
               textureStore(spill_u32, neg_p3, vu);\n\
             }\n\
             @compute @workgroup_size(4, 4, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
               let c = vec4<f32>(0.25, 0.5, 0.75, 1.0);\n",
        );
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(d2_{i}, p2, c);");
        }
        wgsl.push_str("  write_helper(gid);\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            true, // rt_arena = true (+6 SB)
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_none());
        let sp = st_spill.expect("st_spill must spill all 3 3D UAVs alongside ro_pack + rt_arena");
        assert_eq!(sp.entries.len(), 3);
        assert_eq!(sp.entries[0].storage_format, 43);
        assert_eq!(sp.entries[1].storage_format, 42);
        assert_eq!(sp.entries[2].storage_format, 41);

        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, true, false, limits);
        assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
        assert_eq!(audit.counts.storage_textures, 8);
        // 6 rt_arena + 1 ro_pack + 1 st_spill = 8 SB
        assert_eq!(audit.counts.storage_buffers, RT_ARENA_STORAGE_BUFFER_COUNT + 2);

        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("pg6_ro_pack"), "WGSL:\n{emitted}");
        assert!(emitted.contains("pg6_st_spill"), "WGSL:\n{emitted}");
        assert!(emitted.contains("bitcast<vec4<u32>>"), "WGSL:\n{emitted}");
        // Ensure `pg6_st_spill_store_raw` was emitted before `write_helper`.
        let helper_pos = emitted
            .find("fn pg6_st_spill_store_raw")
            .expect("helper present");
        let caller_pos = emitted.find("fn write_helper").expect("caller present");
        assert!(helper_pos < caller_pos, "topological order violated");
    }

    #[test]
    fn skips_read_write_loaded_queried_and_within_limit_stages() {
        // Case 1: Within limit (8 ST) -> untouched (`st_spill: None`).
        {
            let mut wgsl = String::new();
            let mut bindings = Vec::new();
            for i in 0..8u32 {
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({i}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
                );
                bindings.push(make_st_binding(
                    0,
                    i,
                    format!("uav{i}"),
                    "2d",
                    WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    }),
                ));
            }
            wgsl.push_str(
                "@compute @workgroup_size(1, 1, 1)\nfn main() {\n\
                   let p = vec2<i32>(0, 0);\n\
                   let c = vec4<f32>(1.0);\n",
            );
            for i in 0..8u32 {
                let _ = writeln!(wgsl, "  textureStore(uav{i}, p, c);");
            }
            wgsl.push_str("}\n");

            let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
            let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
                &mut module,
                &mut bindings,
                false,
                false,
                &BTreeSet::new(),
                StageBindingLimits::webgpu_d3d12(),
            );
            assert!(ro_pack.is_none());
            assert!(st_spill.is_none(), "within-limit stage must not spill");
            assert_eq!(bindings.len(), 8);
            validate_and_roundtrip(&module);
        }

        // Case 2: 10 ST where 2 are disqualified (`textureDimensions` on one, `read_write` +
        // `textureLoad` on the other) -> ONLY eligible strictly write-only UAVs are spilled!
        {
            let mut wgsl = String::new();
            let mut bindings = Vec::new();
            for i in 0..8u32 {
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({i}) var wo{i}: texture_storage_2d<rgba8unorm, write>;"
                );
                bindings.push(make_st_binding(
                    0,
                    i,
                    format!("wo{i}"),
                    "2d",
                    WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    }),
                ));
            }
            // Highest bindings (8, 9) are 3D, which would normally be picked FIRST — except
            // `dim_q` uses `textureDimensions` and `rw_load` uses `read_write` + `textureLoad`!
            wgsl.push_str(
                "@group(0) @binding(8) var dim_q: texture_storage_3d<rgba8unorm, write>;\n\
                 @group(0) @binding(9) var rw_load: texture_storage_3d<r32uint, read_write>;\n",
            );
            bindings.push(make_st_binding(
                0,
                8,
                "dim_q".to_string(),
                "3d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 8 * 32,
                }),
            ));
            bindings.push(make_st_binding(
                0,
                9,
                "rw_load".to_string(),
                "3d",
                14,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 9 * 32,
                }),
            ));
            wgsl.push_str(
                "@compute @workgroup_size(1, 1, 1)\n\
                 fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
                   let dims = textureDimensions(dim_q);\n\
                   let prev = textureLoad(rw_load, vec3<i32>(0, 0, 0));\n\
                   textureStore(rw_load, vec3<i32>(0, 0, 0), prev + vec4<u32>(1u));\n\
                   let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
                   let p3 = vec3<i32>(i32(dims.x), 0, 0);\n\
                   let c = vec4<f32>(f32(prev.x), 0.0, 0.0, 1.0);\n\
                   textureStore(dim_q, p3, c);\n",
            );
            for i in 0..8u32 {
                let _ = writeln!(wgsl, "  textureStore(wo{i}, p2, c);");
            }
            wgsl.push_str("}\n");

            let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
            let limits = StageBindingLimits::webgpu_d3d12();
            let (_stats, _ro_pack, st_spill) = compact_module_bindings_with_packs(
                &mut module,
                &mut bindings,
                false,
                false,
                &BTreeSet::new(),
                limits,
            );
            let sp = st_spill.expect("must spill 2 eligible write-only 2D UAVs");
            assert_eq!(sp.entries.len(), 2);
            // Both `dim_q` and `rw_load` MUST survive direct; `wo6` and `wo7` are spilled instead.
            assert!(bindings.iter().any(|b| b.name == "dim_q"));
            assert!(bindings.iter().any(|b| b.name == "rw_load"));
            assert!(!bindings.iter().any(|b| b.name == "wo6"));
            assert!(!bindings.iter().any(|b| b.name == "wo7"));
            assert_eq!(sp.entries[0].view_dimension, "2d");
            assert_eq!(sp.entries[1].view_dimension, "2d");
            let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
            assert!(audit.within_limits(), "audit: {audit:?}");
            validate_and_roundtrip(&module);
        }

        // Case 3: No SB headroom (`SB == 16`, all writable) -> aborts cleanly without overflowing SB.
        {
            let mut wgsl = String::new();
            let mut bindings = Vec::new();
            for i in 0..16u32 {
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({i}) var<storage, read_write> rw{i}: array<u32>;"
                );
                bindings.push(make_sb_binding(
                    0,
                    i,
                    true,
                    format!("rw{i}"),
                    Some(WgslBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: i * 32,
                    }),
                ));
            }
            for i in 0..9u32 {
                let b = 20 + i;
                let _ = writeln!(
                    wgsl,
                    "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
                );
                bindings.push(make_st_binding(
                    0,
                    b,
                    format!("uav{i}"),
                    "2d",
                    WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                    Some(WgslBindingSource::Table {
                        user_sgpr: 6,
                        table_byte_offset: i * 32,
                    }),
                ));
            }
            wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n");
            for i in 0..16u32 {
                let _ = writeln!(wgsl, "  rw{i}[0] = {i}u;");
            }
            for i in 0..9u32 {
                let _ = writeln!(wgsl, "  textureStore(uav{i}, vec2<i32>(0, 0), vec4<f32>(1.0));");
            }
            wgsl.push_str("}\n");

            let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
            let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
                &mut module,
                &mut bindings,
                false,
                false,
                &BTreeSet::new(),
                StageBindingLimits::webgpu_d3d12(),
            );
            assert!(ro_pack.is_none());
            assert!(st_spill.is_none(), "must abort when SB == 16 has 0 free slots");
            let counts = StageBindingCounts::from_wgsl_bindings(&bindings, false, false);
            assert_eq!(counts.storage_buffers, 16);
            assert_eq!(counts.storage_textures, 9);
            validate_and_roundtrip(&module);
        }
    }

    #[test]
    fn sidecar_st_spill_json_roundtrip_and_validation() {
        let bindings = vec![
            make_st_binding(
                0,
                0,
                "uav0".to_string(),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                }),
            ),
            WgslBindingInfo {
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
            },
        ];
        let st_spill = StageStSpill {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            entries: vec![
                StSpillEntry {
                    slot: 0,
                    view_dimension: "2d",
                    storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                    source: Some(SidecarBindingSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 256,
                    }),
                },
                StSpillEntry {
                    slot: 1,
                    view_dimension: "3d",
                    storage_format: 40,
                    source: Some(SidecarBindingSource::RootDescriptor {
                        user_sgpr: 6,
                        table_byte_offset: Some(64),
                    }),
                },
            ],
        };

        let sidecar = StageReflectionSidecar::build(
            &[SidecarStageInput {
                hash: 0xDEAD_BEEF_CAFE_0001,
                stage: ShaderStage::Compute,
                bindings: &bindings,
                vertex_inputs: &[],
                vertex_input_mode: "none",
                vs_outputs: &[],
                ps_inputs: &[],
                mesh_output: None,
                rt_arena: false,
                rect_list_expanded: false,
                ro_pack: None,
                st_spill: Some(&st_spill),
            }],
            &SidecarBuildOptions::default(),
        );
        assert_eq!(sidecar.validate(), Vec::<String>::new());
        // `RootDescriptor { table_byte_offset: Some(64) }` inside `st_spill` bumps required version to v2.
        assert_eq!(sidecar.version, 2);

        let json = sidecar.render_json();
        assert!(json.contains("\"st_spill\": true"), "JSON:\n{json}");
        assert!(json.contains("\"st_spill\": {"), "JSON:\n{json}");
        assert!(json.contains("\"view_dimension\": \"2d\""), "JSON:\n{json}");
        assert!(json.contains("\"view_dimension\": \"3d\""), "JSON:\n{json}");
        assert!(json.contains("\"storage_format\": 22"), "JSON:\n{json}");
        assert!(json.contains("\"storage_format\": 40"), "JSON:\n{json}");

        let reparsed = StageReflectionSidecar::parse_json(&json).expect("parse sidecar JSON");
        assert_eq!(reparsed.validate(), Vec::<String>::new());
        assert_eq!(reparsed.stages, sidecar.stages);
        assert_eq!(reparsed.render_json(), json);

        // Verify `"source": null` round-trips cleanly through `render_json` <-> `parse_json` <-> `validate`.
        let mut null_src_sidecar = StageReflectionSidecar::default();
        null_src_sidecar.insert_stage(SidecarStageEntry {
            hash: 0x1111_2222_3333_4444,
            stage: ShaderStage::Compute,
            bindings: vec![SidecarBinding {
                group: ST_SPILL_BIND_GROUP,
                binding: ST_SPILL_BINDING,
                kind: SidecarBindingKind::Storage,
                view_dimension: None,
                sample_type: None,
                multisampled: false,
                storage_format: None,
                min_binding_size_bytes: None,
                source: SidecarBindingSource::StSpill,
            }],
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: Some(StageStSpill {
                group: ST_SPILL_BIND_GROUP,
                binding: ST_SPILL_BINDING,
                entries: vec![StSpillEntry {
                    slot: 0,
                    view_dimension: "2d",
                    storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                    source: None,
                }],
            }),
        });
        assert_eq!(null_src_sidecar.validate(), Vec::<String>::new());
        let null_json = null_src_sidecar.render_json();
        assert!(null_json.contains("\"source\": null"), "JSON:\n{null_json}");
        let reparsed_null =
            StageReflectionSidecar::parse_json(&null_json).expect("parse null source st_spill");
        assert_eq!(reparsed_null.stages, null_src_sidecar.stages);
        assert_eq!(reparsed_null.validate(), Vec::<String>::new());

        // Verify `validate` catches mismatched kind/slot/entries.
        let mut bad = null_src_sidecar.clone();
        bad.stages
            .get_mut(&0x1111_2222_3333_4444)
            .unwrap()
            .bindings[0]
            .kind = SidecarBindingKind::ReadOnlyStorage;
        bad.stages
            .get_mut(&0x1111_2222_3333_4444)
            .unwrap()
            .st_spill
            .as_mut()
            .unwrap()
            .entries[0]
            .slot = 3;
        let errs = bad.validate();
        assert!(
            errs.iter().any(|e| e.contains("must have kind storage")),
            "errs: {errs:?}"
        );
        assert!(
            errs.iter().any(|e| e.contains("non-contiguous slot")),
            "errs: {errs:?}"
        );
    }
}
