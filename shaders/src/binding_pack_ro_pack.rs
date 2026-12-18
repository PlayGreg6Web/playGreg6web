//! Over-limit read-only buffer compaction (`ro_pack`, `@group(3) @binding(5)`) (`#2419`, `#663`).
//!
//! When a shader stage still exceeds `limits.max_uniform_buffers` (12) or
//! `limits.max_storage_buffers` (16) after dead pruning, deduplication, CBV/storage folding,
//! unresolved collapse, uniform spillover, and reverse spillover, this pass losslessly packs the
//! minimal set of excess non-`RootConstants` uniform buffers and/or read-only storage buffers into
//! a single runtime-managed read-only storage arena at `@group(3) @binding(5)`:
//!
//! ```wgsl
//! @group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;
//! ```
//!
//! Buffer layout contract (shared byte-for-byte with `runtime/gpu` `ro_pack` bridge):
//! * Directory header at `pg6_ro_pack[0 .. 2*N - 1]`:
//!   - `pg6_ro_pack[2u * slot + 0u]` = `word_offset` (base `u32` word index of `slot`'s data)
//!   - `pg6_ro_pack[2u * slot + 1u]` = `word_len` (`u32` word count of valid bound data; `0u` when unbound)
//! * Helper functions emitted into the module when referenced:
//!   - `pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32` (guarded `if (word_idx < len)` so OOB
//!     reads never speculatively index past a tiny/empty buffer and always return `0u`)
//!   - `pg6_ro_pack_vec4(slot: u32, vec_idx: u32) -> vec4<u32>` (loads 4 words via `pg6_ro_pack_u32`)
//!   - `pg6_ro_pack_len(slot: u32) -> u32` (returns `pg6_ro_pack[slot * 2u + 1u]` for `arrayLength`)
//!
//! Safety invariants:
//! * Never fires on stages already within `limits.max_uniform_buffers` and `limits.max_storage_buffers`.
//! * Never packs writable storage buffers (`StorageAccess::STORE` / `ATOMIC`), group-3 runtime
//!   bindings (`rt_arena`, `ms_out`), `RootConstants` uniforms, or globals whose pointers escape
//!   into helper function calls or unsupported expressions.
//! * Aborts (no-op) if adding `@group(3) @binding(5)` cannot strictly reduce total UB+SB overflow
//!   without worsening SB overflow.

use std::cmp::Reverse;

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Block, Expression, FastIndexMap, Function,
    FunctionArgument, FunctionResult, GlobalVariable, Handle, Literal, MemoryDecorations, Module,
    Range, ResourceBinding, Scalar, ScalarKind, Span, Statement, StorageAccess, Type, TypeInner,
    VectorSize,
};

use super::{
    GlobalAction, RUNTIME_OWNED_GROUP, SlotIndex, StageBindingCounts, StageBindingLimits,
    collect_call_arg_globals, is_pre_emitted_expr, is_rdna2_cbv_vec4_u32_struct,
    is_runtime_u32_storage_array, is_runtime_u32_struct, rebuild_globals_with_remap,
    remap_block_with_emit, remap_expr_handles, sync_bindings_with_module, visit_expr_children_bp,
};
use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};
use crate::reflect::{
    RO_PACK_BIND_GROUP, RO_PACK_BINDING, RoPackEntry, SidecarBindingKind, SidecarBindingSource,
    StageRoPack,
};

/// WGSL global variable name for `@group(3) @binding(5)`.
pub const RO_PACK_GLOBAL_NAME: &str = "pg6_ro_pack";

/// WGSL helper function name for guarded `u32` word reads from `pg6_ro_pack`.
pub const RO_PACK_FN_U32: &str = "pg6_ro_pack_u32";

/// WGSL helper function name for guarded `vec4<u32>` reads from `pg6_ro_pack`.
pub const RO_PACK_FN_VEC4: &str = "pg6_ro_pack_vec4";

/// WGSL helper function name for `arrayLength` queries on packed storage buffers.
pub const RO_PACK_FN_LEN: &str = "pg6_ro_pack_len";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackedBufShape {
    /// `struct Rdna2Cbv* { data: array<vec4<u32>, N> }` (uniform or read-only storage).
    CbvVec4Struct(u32),
    /// `array<u32>` (runtime-sized read-only storage buffer).
    RuntimeU32Array,
    /// `struct S { data: array<u32> }` (runtime-sized single-field `u32` storage struct).
    RuntimeU32Struct,
}

#[derive(Clone, Copy)]
enum RoIdx {
    Const(u32),
    Dyn(Handle<Expression>),
}

#[derive(Clone, Copy)]
enum RoChain {
    Global(Handle<GlobalVariable>),
    CbvDataPtr(Handle<GlobalVariable>),
    CbvVecPtr {
        g: Handle<GlobalVariable>,
        vec_idx: RoIdx,
    },
    CbvCompPtr {
        g: Handle<GlobalVariable>,
        vec_idx: RoIdx,
        comp: RoIdx,
    },
    StructU32DataPtr(Handle<GlobalVariable>),
    U32ElemPtr {
        g: Handle<GlobalVariable>,
        word_idx: RoIdx,
    },
}

impl RoChain {
    #[inline]
    const fn global(self) -> Handle<GlobalVariable> {
        match self {
            Self::Global(g)
            | Self::CbvDataPtr(g)
            | Self::CbvVecPtr { g, .. }
            | Self::CbvCompPtr { g, .. }
            | Self::StructU32DataPtr(g)
            | Self::U32ElemPtr { g, .. } => g,
        }
    }
}

struct RoPackCandidate {
    handle: Handle<GlobalVariable>,
    b_idx: usize,
    slot_key: (u32, u32),
    is_uniform: bool,
    shape: PackedBufShape,
    min_binding_size_bytes: u32,
}

#[derive(Clone, Copy, Default)]
struct HelperNeed {
    need_u32: bool,
    need_vec4: bool,
    need_len: bool,
}

#[derive(Clone, Copy)]
struct RoPackHelpers {
    fn_u32: Option<Handle<Function>>,
    fn_vec4: Option<Handle<Function>>,
    fn_len: Option<Handle<Function>>,
}

struct CallReplacement {
    arg_emit: Option<Range<Expression>>,
    function: Handle<Function>,
    arguments: Vec<Handle<Expression>>,
    result: Handle<Expression>,
}

fn classify_ro_pack_chains_in_function(
    func: &Function,
    shapes: &[Option<PackedBufShape>],
    disqualified: &mut [bool],
) -> Vec<Option<RoChain>> {
    let n = func.expressions.len();
    let mut chains: Vec<Option<RoChain>> = vec![None; n];

    let mark_bad = |h: Handle<Expression>, chains: &[Option<RoChain>], disq: &mut [bool]| {
        if let Some(ch) = chains.get(h.index()).copied().flatten() {
            disq[ch.global().index()] = true;
        }
    };

    let const_u32_lit = |h: Handle<Expression>| -> Option<u32> {
        match func.expressions.try_get(h).ok()? {
            Expression::Literal(Literal::U32(v)) => Some(*v),
            _ => None,
        }
    };

    for (h, expr) in func.expressions.iter() {
        match *expr {
            Expression::GlobalVariable(g)
                if shapes.get(g.index()).copied().flatten().is_some() =>
            {
                chains[h.index()] = Some(RoChain::Global(g));
            }
            Expression::AccessIndex { base, index } => {
                match chains.get(base.index()).copied().flatten() {
                    Some(RoChain::Global(g)) => match shapes[g.index()] {
                        Some(PackedBufShape::CbvVec4Struct(_)) if index == 0 => {
                            chains[h.index()] = Some(RoChain::CbvDataPtr(g));
                        }
                        Some(PackedBufShape::RuntimeU32Struct) if index == 0 => {
                            chains[h.index()] = Some(RoChain::StructU32DataPtr(g));
                        }
                        Some(PackedBufShape::RuntimeU32Array) => {
                            chains[h.index()] = Some(RoChain::U32ElemPtr {
                                g,
                                word_idx: RoIdx::Const(index),
                            });
                        }
                        _ => disqualified[g.index()] = true,
                    },
                    Some(RoChain::CbvDataPtr(g)) => {
                        chains[h.index()] = Some(RoChain::CbvVecPtr {
                            g,
                            vec_idx: RoIdx::Const(index),
                        });
                    }
                    Some(RoChain::CbvVecPtr { g, vec_idx }) if index < 4 => {
                        chains[h.index()] = Some(RoChain::CbvCompPtr {
                            g,
                            vec_idx,
                            comp: RoIdx::Const(index),
                        });
                    }
                    Some(RoChain::StructU32DataPtr(g)) => {
                        chains[h.index()] = Some(RoChain::U32ElemPtr {
                            g,
                            word_idx: RoIdx::Const(index),
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Access { base, index } => {
                mark_bad(index, &chains, disqualified);
                let idx_val = const_u32_lit(index).map_or(RoIdx::Dyn(index), RoIdx::Const);
                match chains.get(base.index()).copied().flatten() {
                    Some(RoChain::Global(g))
                        if matches!(shapes[g.index()], Some(PackedBufShape::RuntimeU32Array)) =>
                    {
                        chains[h.index()] = Some(RoChain::U32ElemPtr {
                            g,
                            word_idx: idx_val,
                        });
                    }
                    Some(RoChain::StructU32DataPtr(g)) => {
                        chains[h.index()] = Some(RoChain::U32ElemPtr {
                            g,
                            word_idx: idx_val,
                        });
                    }
                    Some(RoChain::CbvDataPtr(g)) => {
                        chains[h.index()] = Some(RoChain::CbvVecPtr {
                            g,
                            vec_idx: idx_val,
                        });
                    }
                    Some(RoChain::CbvVecPtr { g, vec_idx }) => {
                        chains[h.index()] = Some(RoChain::CbvCompPtr {
                            g,
                            vec_idx,
                            comp: idx_val,
                        });
                    }
                    Some(_) => mark_bad(base, &chains, disqualified),
                    None => {}
                }
            }
            Expression::Load { pointer } => {
                match chains.get(pointer.index()).copied().flatten() {
                    Some(
                        RoChain::CbvVecPtr { .. }
                        | RoChain::CbvCompPtr { .. }
                        | RoChain::U32ElemPtr { .. },
                    ) => {}
                    Some(_) => mark_bad(pointer, &chains, disqualified),
                    None => {}
                }
            }
            Expression::ArrayLength(base) => match chains.get(base.index()).copied().flatten() {
                Some(RoChain::Global(g))
                    if matches!(shapes[g.index()], Some(PackedBufShape::RuntimeU32Array)) => {}
                Some(RoChain::StructU32DataPtr(_)) => {}
                Some(_) => mark_bad(base, &chains, disqualified),
                None => {}
            },
            _ => {
                visit_expr_children_bp(expr, |child| mark_bad(child, &chains, disqualified));
            }
        }
    }

    for (_, lv) in func.local_variables.iter() {
        if let Some(init) = lv.init {
            mark_bad(init, &chains, disqualified);
        }
    }

    fn check_block_stmts(
        block: &Block,
        chains: &[Option<RoChain>],
        disq: &mut [bool],
        mark_bad: &impl Fn(Handle<Expression>, &[Option<RoChain>], &mut [bool]),
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(_)
                | Statement::Break
                | Statement::Continue
                | Statement::Kill
                | Statement::ControlBarrier(_)
                | Statement::MemoryBarrier(_) => {}
                Statement::Block(inner) => check_block_stmts(inner, chains, disq, mark_bad),
                Statement::If {
                    condition,
                    accept,
                    reject,
                } => {
                    mark_bad(*condition, chains, disq);
                    check_block_stmts(accept, chains, disq, mark_bad);
                    check_block_stmts(reject, chains, disq, mark_bad);
                }
                Statement::Switch { selector, cases } => {
                    mark_bad(*selector, chains, disq);
                    for c in cases {
                        check_block_stmts(&c.body, chains, disq, mark_bad);
                    }
                }
                Statement::Loop {
                    body,
                    continuing,
                    break_if,
                } => {
                    if let Some(c) = break_if {
                        mark_bad(*c, chains, disq);
                    }
                    check_block_stmts(body, chains, disq, mark_bad);
                    check_block_stmts(continuing, chains, disq, mark_bad);
                }
                Statement::Return { value } => {
                    if let Some(v) = value {
                        mark_bad(*v, chains, disq);
                    }
                }
                Statement::Store { pointer, value } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                }
                Statement::Atomic {
                    pointer,
                    fun,
                    value,
                    ..
                } => {
                    mark_bad(*pointer, chains, disq);
                    mark_bad(*value, chains, disq);
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, chains, disq);
                    }
                }
                Statement::WorkGroupUniformLoad { pointer, .. } => mark_bad(*pointer, chains, disq),
                Statement::Call { arguments, .. } => {
                    for &arg in arguments {
                        mark_bad(arg, chains, disq);
                    }
                }
                Statement::ImageStore {
                    image,
                    coordinate,
                    array_index,
                    value,
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun,
                    value,
                } => {
                    mark_bad(*image, chains, disq);
                    mark_bad(*coordinate, chains, disq);
                    if let Some(a) = array_index {
                        mark_bad(*a, chains, disq);
                    }
                    if let naga::AtomicFunction::Exchange { compare: Some(c) } = fun {
                        mark_bad(*c, chains, disq);
                    }
                    mark_bad(*value, chains, disq);
                }
                Statement::RayQuery { query, fun } => {
                    mark_bad(*query, chains, disq);
                    match fun {
                        naga::RayQueryFunction::Initialize {
                            acceleration_structure,
                            descriptor,
                        } => {
                            mark_bad(*acceleration_structure, chains, disq);
                            mark_bad(*descriptor, chains, disq);
                        }
                        naga::RayQueryFunction::GenerateIntersection { hit_t } => {
                            mark_bad(*hit_t, chains, disq);
                        }
                        naga::RayQueryFunction::Proceed { .. }
                        | naga::RayQueryFunction::ConfirmIntersection
                        | naga::RayQueryFunction::Terminate => {}
                    }
                }
                Statement::SubgroupBallot { predicate, .. } => {
                    if let Some(p) = predicate {
                        mark_bad(*p, chains, disq);
                    }
                }
                Statement::SubgroupCollectiveOperation { argument, .. } => {
                    mark_bad(*argument, chains, disq);
                }
                Statement::SubgroupGather { mode, argument, .. } => {
                    mark_bad(*argument, chains, disq);
                    match mode {
                        naga::GatherMode::Broadcast(idx)
                        | naga::GatherMode::Shuffle(idx)
                        | naga::GatherMode::ShuffleDown(idx)
                        | naga::GatherMode::ShuffleUp(idx)
                        | naga::GatherMode::ShuffleXor(idx)
                        | naga::GatherMode::QuadBroadcast(idx) => mark_bad(*idx, chains, disq),
                        naga::GatherMode::BroadcastFirst | naga::GatherMode::QuadSwap(_) => {}
                    }
                }
                Statement::CooperativeStore { target, data } => {
                    mark_bad(*target, chains, disq);
                    mark_bad(data.pointer, chains, disq);
                    mark_bad(data.stride, chains, disq);
                }
                Statement::RayPipelineFunction(naga::RayPipelineFunction::TraceRay {
                    acceleration_structure,
                    descriptor,
                    payload,
                }) => {
                    mark_bad(*acceleration_structure, chains, disq);
                    mark_bad(*descriptor, chains, disq);
                    mark_bad(*payload, chains, disq);
                }
            }
        }
    }
    check_block_stmts(&func.body, &chains, disqualified, &mark_bad);

    chains
}

fn collect_emitted_exprs(func: &Function) -> Vec<bool> {
    let mut emitted = vec![false; func.expressions.len()];
    fn walk(block: &Block, emitted: &mut [bool]) {
        for stmt in block.iter() {
            match stmt {
                Statement::Emit(range) => {
                    for h in range.clone() {
                        if let Some(slot) = emitted.get_mut(h.index()) {
                            *slot = true;
                        }
                    }
                }
                Statement::Block(inner) => walk(inner, emitted),
                Statement::If { accept, reject, .. } => {
                    walk(accept, emitted);
                    walk(reject, emitted);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk(&c.body, emitted);
                    }
                }
                Statement::Loop {
                    body, continuing, ..
                } => {
                    walk(body, emitted);
                    walk(continuing, emitted);
                }
                _ => {}
            }
        }
    }
    walk(&func.body, &mut emitted);
    emitted
}

fn scan_helper_needs_in_function(
    func: &Function,
    selected_shapes: &[Option<PackedBufShape>],
    needs: &mut HelperNeed,
) {
    let mut disq = vec![false; selected_shapes.len()];
    let chains = classify_ro_pack_chains_in_function(func, selected_shapes, &mut disq);
    if chains.iter().all(Option::is_none) {
        return;
    }
    let emitted = collect_emitted_exprs(func);
    for (h, expr) in func.expressions.iter() {
        if !emitted[h.index()] {
            continue;
        }
        match *expr {
            Expression::Load { pointer } => match chains[pointer.index()] {
                Some(RoChain::CbvVecPtr { .. }) => {
                    needs.need_vec4 = true;
                    needs.need_u32 = true;
                }
                Some(RoChain::CbvCompPtr { .. } | RoChain::U32ElemPtr { .. }) => {
                    needs.need_u32 = true;
                }
                _ => {}
            },
            Expression::ArrayLength(base) if chains[base.index()].is_some() => {
                needs.need_len = true;
            }
            _ => {}
        }
    }
}

fn build_fn_pg6_ro_pack_u32(
    pack_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
) -> Function {
    let mut func = Function {
        name: Some(RO_PACK_FN_U32.to_string()),
        arguments: vec![
            FunctionArgument {
                name: Some("slot".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("word_idx".to_string()),
                ty: u32_ty,
                binding: None,
            },
        ],
        result: Some(FunctionResult {
            ty: u32_ty,
            binding: None,
        }),
        ..Function::default()
    };

    // Pre-emitted expressions (never inside `Statement::Emit`).
    let e_slot = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let e_word_idx = func
        .expressions
        .append(Expression::FunctionArgument(1), Span::UNDEFINED);
    let e_pack = func
        .expressions
        .append(Expression::GlobalVariable(pack_global), Span::UNDEFINED);
    let e_zero = func
        .expressions
        .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
    let e_one = func
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let e_two = func
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);

    // Header lookup: `base = pg6_ro_pack[slot * 2u]`, `len = pg6_ro_pack[slot * 2u + 1u]`.
    let e_dir_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_slot,
            right: e_two,
        },
        Span::UNDEFINED,
    );
    let e_base_ptr = func.expressions.append(
        Expression::Access {
            base: e_pack,
            index: e_dir_idx,
        },
        Span::UNDEFINED,
    );
    let e_base = func.expressions.append(
        Expression::Load {
            pointer: e_base_ptr,
        },
        Span::UNDEFINED,
    );
    let e_len_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_dir_idx,
            right: e_one,
        },
        Span::UNDEFINED,
    );
    let e_len_ptr = func.expressions.append(
        Expression::Access {
            base: e_pack,
            index: e_len_idx,
        },
        Span::UNDEFINED,
    );
    let e_len = func.expressions.append(
        Expression::Load { pointer: e_len_ptr },
        Span::UNDEFINED,
    );
    let e_in_bounds = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Less,
            left: e_word_idx,
            right: e_len,
        },
        Span::UNDEFINED,
    );

    // Guarded data load strictly inside `if (word_idx < len)` so OOB indices are never evaluated.
    let e_data_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_base,
            right: e_word_idx,
        },
        Span::UNDEFINED,
    );
    let e_data_ptr = func.expressions.append(
        Expression::Access {
            base: e_pack,
            index: e_data_idx,
        },
        Span::UNDEFINED,
    );
    let e_val = func.expressions.append(
        Expression::Load {
            pointer: e_data_ptr,
        },
        Span::UNDEFINED,
    );

    let mut accept = Block::new();
    accept.push(
        Statement::Emit(Range::new_from_bounds(e_data_idx, e_val)),
        Span::UNDEFINED,
    );
    accept.push(Statement::Return { value: Some(e_val) }, Span::UNDEFINED);

    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_dir_idx, e_in_bounds)),
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::If {
            condition: e_in_bounds,
            accept,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Return {
            value: Some(e_zero),
        },
        Span::UNDEFINED,
    );

    func
}

fn build_fn_pg6_ro_pack_vec4(
    fn_u32: Handle<Function>,
    u32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
) -> Function {
    let mut func = Function {
        name: Some(RO_PACK_FN_VEC4.to_string()),
        arguments: vec![
            FunctionArgument {
                name: Some("slot".to_string()),
                ty: u32_ty,
                binding: None,
            },
            FunctionArgument {
                name: Some("vec_idx".to_string()),
                ty: u32_ty,
                binding: None,
            },
        ],
        result: Some(FunctionResult {
            ty: vec4_u32_ty,
            binding: None,
        }),
        ..Function::default()
    };

    // Pre-emitted expressions.
    let e_slot = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let e_vec_idx = func
        .expressions
        .append(Expression::FunctionArgument(1), Span::UNDEFINED);
    let e_one = func
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let e_two = func
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);
    let e_three = func
        .expressions
        .append(Expression::Literal(Literal::U32(3)), Span::UNDEFINED);
    let e_four = func
        .expressions
        .append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED);
    let e_r0 = func
        .expressions
        .append(Expression::CallResult(fn_u32), Span::UNDEFINED);
    let e_r1 = func
        .expressions
        .append(Expression::CallResult(fn_u32), Span::UNDEFINED);
    let e_r2 = func
        .expressions
        .append(Expression::CallResult(fn_u32), Span::UNDEFINED);
    let e_r3 = func
        .expressions
        .append(Expression::CallResult(fn_u32), Span::UNDEFINED);

    let e_w0 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_vec_idx,
            right: e_four,
        },
        Span::UNDEFINED,
    );
    let e_w1 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_w0,
            right: e_one,
        },
        Span::UNDEFINED,
    );
    let e_w2 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_w0,
            right: e_two,
        },
        Span::UNDEFINED,
    );
    let e_w3 = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_w0,
            right: e_three,
        },
        Span::UNDEFINED,
    );
    let e_vec = func.expressions.append(
        Expression::Compose {
            ty: vec4_u32_ty,
            components: vec![e_r0, e_r1, e_r2, e_r3],
        },
        Span::UNDEFINED,
    );

    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_w0, e_w3)),
        Span::UNDEFINED,
    );
    for (w, r) in [(e_w0, e_r0), (e_w1, e_r1), (e_w2, e_r2), (e_w3, e_r3)] {
        func.body.push(
            Statement::Call {
                function: fn_u32,
                arguments: vec![e_slot, w],
                result: Some(r),
            },
            Span::UNDEFINED,
        );
    }
    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_vec, e_vec)),
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Return { value: Some(e_vec) },
        Span::UNDEFINED,
    );

    func
}

fn build_fn_pg6_ro_pack_len(
    pack_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
) -> Function {
    let mut func = Function {
        name: Some(RO_PACK_FN_LEN.to_string()),
        arguments: vec![FunctionArgument {
            name: Some("slot".to_string()),
            ty: u32_ty,
            binding: None,
        }],
        result: Some(FunctionResult {
            ty: u32_ty,
            binding: None,
        }),
        ..Function::default()
    };

    let e_slot = func
        .expressions
        .append(Expression::FunctionArgument(0), Span::UNDEFINED);
    let e_pack = func
        .expressions
        .append(Expression::GlobalVariable(pack_global), Span::UNDEFINED);
    let e_one = func
        .expressions
        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
    let e_two = func
        .expressions
        .append(Expression::Literal(Literal::U32(2)), Span::UNDEFINED);

    let e_dir_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Multiply,
            left: e_slot,
            right: e_two,
        },
        Span::UNDEFINED,
    );
    let e_len_idx = func.expressions.append(
        Expression::Binary {
            op: BinaryOperator::Add,
            left: e_dir_idx,
            right: e_one,
        },
        Span::UNDEFINED,
    );
    let e_len_ptr = func.expressions.append(
        Expression::Access {
            base: e_pack,
            index: e_len_idx,
        },
        Span::UNDEFINED,
    );
    let e_len = func.expressions.append(
        Expression::Load { pointer: e_len_ptr },
        Span::UNDEFINED,
    );

    func.body.push(
        Statement::Emit(Range::new_from_bounds(e_dir_idx, e_len)),
        Span::UNDEFINED,
    );
    func.body.push(
        Statement::Return { value: Some(e_len) },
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

/// Insert the required `pg6_ro_pack_*` helpers at the START of `module.functions` so any
/// pre-existing helper function in `module.functions` can call them without violating Naga's
/// topological function-call ordering (`callee.index() < caller.index()`).
///
/// Returns `(helpers, helper_count)` where `0..helper_count` are the newly inserted helpers.
fn prepend_ro_pack_helpers(
    module: &mut Module,
    pack_global: Handle<GlobalVariable>,
    u32_ty: Handle<Type>,
    vec4_u32_ty: Handle<Type>,
    needs: HelperNeed,
) -> (RoPackHelpers, usize) {
    let mut new_funcs: Arena<Function> = Arena::new();
    let fn_u32 = if needs.need_u32 || needs.need_vec4 {
        Some(new_funcs.append(
            build_fn_pg6_ro_pack_u32(pack_global, u32_ty),
            Span::UNDEFINED,
        ))
    } else {
        None
    };
    let fn_vec4 = if needs.need_vec4 {
        let u32_fn = fn_u32.expect("pg6_ro_pack_vec4 requires pg6_ro_pack_u32");
        Some(new_funcs.append(
            build_fn_pg6_ro_pack_vec4(u32_fn, u32_ty, vec4_u32_ty),
            Span::UNDEFINED,
        ))
    } else {
        None
    };
    let fn_len = if needs.need_len {
        Some(new_funcs.append(
            build_fn_pg6_ro_pack_len(pack_global, u32_ty),
            Span::UNDEFINED,
        ))
    } else {
        None
    };
    let helper_count = new_funcs.len();

    let old_funcs = std::mem::take(&mut module.functions);
    if !old_funcs.is_empty() {
        let mut fn_map: Vec<Handle<Function>> = Vec::with_capacity(old_funcs.len());
        for (old_h, func) in old_funcs.iter() {
            let new_h = new_funcs.append(func.clone(), old_funcs.get_span(old_h));
            fn_map.push(new_h);
        }
        // Remap function handles inside all moved original functions and all entry points.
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
        RoPackHelpers {
            fn_u32,
            fn_vec4,
            fn_len,
        },
        helper_count,
    )
}

fn rewrite_ro_pack_in_function(
    func: &mut Function,
    packed_slots: &[Option<(u32, PackedBufShape)>],
    helpers: RoPackHelpers,
    vec4_u32_ty: Handle<Type>,
) {
    let shapes: Vec<Option<PackedBufShape>> = packed_slots
        .iter()
        .map(|o| o.map(|(_, shape)| shape))
        .collect();
    let mut disq = vec![false; shapes.len()];
    let chains = classify_ro_pack_chains_in_function(func, &shapes, &mut disq);
    if chains.iter().all(Option::is_none) {
        return;
    }

    let emitted = collect_emitted_exprs(func);
    let old_len = func.expressions.len();
    let mut new_exprs: Arena<Expression> = Arena::new();
    let mut old_to_new: Vec<Option<Handle<Expression>>> = vec![None; old_len];
    let mut call_replacements: Vec<Option<CallReplacement>> =
        (0..old_len).map(|_| None).collect();

    for (old_h, expr) in func.expressions.iter() {
        let old_idx = old_h.index();
        if chains[old_idx].is_some() {
            // Pointer expression into a packed global: elide completely.
            continue;
        }
        let span = func.expressions.get_span(old_h);

        if let Expression::ArrayLength(base) = *expr
            && let Some(chain) = chains[base.index()]
        {
            let g = chain.global();
            let (slot, _) = packed_slots[g.index()].expect("packed global must have slot");
            if !emitted[old_idx] {
                let zero = new_exprs.append(Expression::Literal(Literal::U32(0)), span);
                old_to_new[old_idx] = Some(zero);
                continue;
            }
            let fn_len = helpers.fn_len.expect("pg6_ro_pack_len helper must exist");
            let slot_lit = new_exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
            let call_res = new_exprs.append(Expression::CallResult(fn_len), span);
            call_replacements[old_idx] = Some(CallReplacement {
                arg_emit: None,
                function: fn_len,
                arguments: vec![slot_lit],
                result: call_res,
            });
            old_to_new[old_idx] = Some(call_res);
            continue;
        }

        if let Expression::Load { pointer } = *expr
            && let Some(chain) = chains[pointer.index()]
        {
            match chain {
                RoChain::U32ElemPtr { g, word_idx } => {
                    let (slot, _) = packed_slots[g.index()].expect("packed global must have slot");
                    if !emitted[old_idx] {
                        let zero = new_exprs.append(Expression::Literal(Literal::U32(0)), span);
                        old_to_new[old_idx] = Some(zero);
                        continue;
                    }
                    let fn_u32 = helpers.fn_u32.expect("pg6_ro_pack_u32 helper must exist");
                    let slot_lit =
                        new_exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
                    let (word_h, arg_emit) = match word_idx {
                        RoIdx::Const(k) => (
                            new_exprs
                                .append(Expression::Literal(Literal::U32(k)), Span::UNDEFINED),
                            None,
                        ),
                        RoIdx::Dyn(idx_h) => {
                            let mapped = old_to_new[idx_h.index()].expect("mapped word index");
                            let as_u32 = new_exprs.append(
                                Expression::As {
                                    expr: mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            (as_u32, Some(Range::new_from_bounds(as_u32, as_u32)))
                        }
                    };
                    let call_res = new_exprs.append(Expression::CallResult(fn_u32), span);
                    call_replacements[old_idx] = Some(CallReplacement {
                        arg_emit,
                        function: fn_u32,
                        arguments: vec![slot_lit, word_h],
                        result: call_res,
                    });
                    old_to_new[old_idx] = Some(call_res);
                    continue;
                }
                RoChain::CbvCompPtr { g, vec_idx, comp } => {
                    let (slot, _) = packed_slots[g.index()].expect("packed global must have slot");
                    if !emitted[old_idx] {
                        let zero = new_exprs.append(Expression::Literal(Literal::U32(0)), span);
                        old_to_new[old_idx] = Some(zero);
                        continue;
                    }
                    let fn_u32 = helpers.fn_u32.expect("pg6_ro_pack_u32 helper must exist");
                    // Append all pre-emitted literals FIRST so non-pre-emitted ops stay contiguous.
                    let slot_lit =
                        new_exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
                    let const_four = matches!(vec_idx, RoIdx::Dyn(_))
                        .then(|| new_exprs.append(Expression::Literal(Literal::U32(4)), Span::UNDEFINED));
                    let const_word_lit = match (vec_idx, comp) {
                        (RoIdx::Const(k), RoIdx::Const(c)) => Some(new_exprs.append(
                            Expression::Literal(Literal::U32(k.saturating_mul(4).saturating_add(c))),
                            Span::UNDEFINED,
                        )),
                        (RoIdx::Const(k), RoIdx::Dyn(_)) => (k > 0).then(|| {
                            new_exprs.append(
                                Expression::Literal(Literal::U32(k.saturating_mul(4))),
                                Span::UNDEFINED,
                            )
                        }),
                        (RoIdx::Dyn(_), RoIdx::Const(c)) => (c > 0).then(|| {
                            new_exprs.append(Expression::Literal(Literal::U32(c)), Span::UNDEFINED)
                        }),
                        (RoIdx::Dyn(_), RoIdx::Dyn(_)) => None,
                    };

                    let (word_h, arg_emit) = match (vec_idx, comp) {
                        (RoIdx::Const(_), RoIdx::Const(_)) => {
                            (const_word_lit.expect("const word lit"), None)
                        }
                        (RoIdx::Const(_), RoIdx::Dyn(c_h)) => {
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            if let Some(base_lit) = const_word_lit {
                                let sum = new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: base_lit,
                                        right: c_u32,
                                    },
                                    Span::UNDEFINED,
                                );
                                (sum, Some(Range::new_from_bounds(c_u32, sum)))
                            } else {
                                (c_u32, Some(Range::new_from_bounds(c_u32, c_u32)))
                            }
                        }
                        (RoIdx::Dyn(v_h), RoIdx::Const(_)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            if let Some(add_lit) = const_word_lit {
                                let sum = new_exprs.append(
                                    Expression::Binary {
                                        op: BinaryOperator::Add,
                                        left: base_w,
                                        right: add_lit,
                                    },
                                    Span::UNDEFINED,
                                );
                                (sum, Some(Range::new_from_bounds(v_u32, sum)))
                            } else {
                                (base_w, Some(Range::new_from_bounds(v_u32, base_w)))
                            }
                        }
                        (RoIdx::Dyn(v_h), RoIdx::Dyn(c_h)) => {
                            let v_mapped = old_to_new[v_h.index()].expect("mapped vec idx");
                            let c_mapped = old_to_new[c_h.index()].expect("mapped comp idx");
                            let v_u32 = new_exprs.append(
                                Expression::As {
                                    expr: v_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let c_u32 = new_exprs.append(
                                Expression::As {
                                    expr: c_mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            let base_w = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Multiply,
                                    left: v_u32,
                                    right: const_four.expect("const four"),
                                },
                                Span::UNDEFINED,
                            );
                            let sum = new_exprs.append(
                                Expression::Binary {
                                    op: BinaryOperator::Add,
                                    left: base_w,
                                    right: c_u32,
                                },
                                Span::UNDEFINED,
                            );
                            (sum, Some(Range::new_from_bounds(v_u32, sum)))
                        }
                    };
                    let call_res = new_exprs.append(Expression::CallResult(fn_u32), span);
                    call_replacements[old_idx] = Some(CallReplacement {
                        arg_emit,
                        function: fn_u32,
                        arguments: vec![slot_lit, word_h],
                        result: call_res,
                    });
                    old_to_new[old_idx] = Some(call_res);
                    continue;
                }
                RoChain::CbvVecPtr { g, vec_idx } => {
                    let (slot, _) = packed_slots[g.index()].expect("packed global must have slot");
                    if !emitted[old_idx] {
                        let zero_v = new_exprs.append(Expression::ZeroValue(vec4_u32_ty), span);
                        old_to_new[old_idx] = Some(zero_v);
                        continue;
                    }
                    let fn_vec4 = helpers
                        .fn_vec4
                        .expect("pg6_ro_pack_vec4 helper must exist");
                    let slot_lit =
                        new_exprs.append(Expression::Literal(Literal::U32(slot)), Span::UNDEFINED);
                    let (vec_h, arg_emit) = match vec_idx {
                        RoIdx::Const(k) => (
                            new_exprs
                                .append(Expression::Literal(Literal::U32(k)), Span::UNDEFINED),
                            None,
                        ),
                        RoIdx::Dyn(v_h) => {
                            let mapped = old_to_new[v_h.index()].expect("mapped vec index");
                            let as_u32 = new_exprs.append(
                                Expression::As {
                                    expr: mapped,
                                    kind: ScalarKind::Uint,
                                    convert: Some(4),
                                },
                                Span::UNDEFINED,
                            );
                            (as_u32, Some(Range::new_from_bounds(as_u32, as_u32)))
                        }
                    };
                    let call_res = new_exprs.append(Expression::CallResult(fn_vec4), span);
                    call_replacements[old_idx] = Some(CallReplacement {
                        arg_emit,
                        function: fn_vec4,
                        arguments: vec![slot_lit, vec_h],
                        result: call_res,
                    });
                    old_to_new[old_idx] = Some(call_res);
                    continue;
                }
                _ => {}
            }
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
            if let Some(ref call) = call_replacements[old_h.index()] {
                flush(&mut run, out_block);
                if let Some(ref arg_range) = call.arg_emit {
                    out_block.push(Statement::Emit(arg_range.clone()), span);
                }
                out_block.push(
                    Statement::Call {
                        function: call.function,
                        arguments: call.arguments.clone(),
                        result: Some(call.result),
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

/// Losslessly pack excess read-only buffers (`var<uniform> Rdna2Cbv` and/or `var<storage, read>`)
/// into a single runtime-managed storage buffer at `@group(3) @binding(5)` (`pg6_ro_pack`) ONLY
/// when `counts.uniform_buffers > limits.max_uniform_buffers` or
/// `counts.storage_buffers > limits.max_storage_buffers`.
///
/// Returns `Some(StageRoPack)` when compaction fired, or `None` when within limits or unable to
/// strictly improve total buffer overflow.
pub(super) fn pack_over_limit_readonly_buffers(
    module: &mut Module,
    bindings: &mut Vec<WgslBindingInfo>,
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
) -> Option<StageRoPack> {
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let ub_over_before = counts
        .uniform_buffers
        .saturating_sub(limits.max_uniform_buffers);
    let sb_over_before = counts
        .storage_buffers
        .saturating_sub(limits.max_storage_buffers);
    if ub_over_before == 0 && sb_over_before == 0 {
        return None;
    }

    // Do not double-pack or collide if `@group(3) @binding(5)` is already declared.
    if module.global_variables.iter().any(|(_, v)| {
        v.binding
            .is_some_and(|rb| rb.group == RO_PACK_BIND_GROUP && rb.binding == RO_PACK_BINDING)
    }) || bindings
        .iter()
        .any(|b| b.group == RO_PACK_BIND_GROUP && b.binding == RO_PACK_BINDING)
    {
        return None;
    }

    let num_globals = module.global_variables.len();
    if num_globals == 0 {
        return None;
    }

    let call_args = collect_call_arg_globals(module);
    let mut candidate_shapes: Vec<Option<PackedBufShape>> = vec![None; num_globals];
    let mut raw_candidates: Vec<RoPackCandidate> = Vec::new();
    {
        let slot_index = SlotIndex::new(bindings);
        for (handle, var) in module.global_variables.iter() {
            if call_args[handle.index()] {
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
            let binfo = &bindings[b_idx];
            match var.space {
                AddressSpace::Uniform if binfo.kind == "uniform" => {
                    if matches!(binfo.source, Some(WgslBindingSource::RootConstants { .. } | WgslBindingSource::SbufStrideTable)) {
                        continue;
                    }
                    let Some(vec4_cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) else {
                        continue;
                    };
                    let shape = PackedBufShape::CbvVec4Struct(vec4_cnt);
                    candidate_shapes[handle.index()] = Some(shape);
                    let min_bytes = binfo
                        .min_binding_size_bytes
                        .unwrap_or_else(|| vec4_cnt.saturating_mul(16));
                    raw_candidates.push(RoPackCandidate {
                        handle,
                        b_idx,
                        slot_key: (rb.group, rb.binding),
                        is_uniform: true,
                        shape,
                        min_binding_size_bytes: min_bytes,
                    });
                }
                AddressSpace::Storage { access }
                    if access == StorageAccess::LOAD && binfo.kind == "read-only-storage" =>
                {
                    if matches!(binfo.source, Some(WgslBindingSource::CubeArrayLut | WgslBindingSource::TexBankLut(_))) {
                        continue;
                    }
                    let (shape, min_bytes) =
                        if let Some(vec4_cnt) = is_rdna2_cbv_vec4_u32_struct(module, var.ty) {
                            let bytes = binfo
                                .min_binding_size_bytes
                                .unwrap_or_else(|| vec4_cnt.saturating_mul(16));
                            (PackedBufShape::CbvVec4Struct(vec4_cnt), bytes)
                        } else if is_runtime_u32_storage_array(module, var.ty) {
                            (
                                PackedBufShape::RuntimeU32Array,
                                binfo.min_binding_size_bytes.unwrap_or(0),
                            )
                        } else if is_runtime_u32_struct(module, var.ty) {
                            (
                                PackedBufShape::RuntimeU32Struct,
                                binfo.min_binding_size_bytes.unwrap_or(0),
                            )
                        } else {
                            continue;
                        };
                    candidate_shapes[handle.index()] = Some(shape);
                    raw_candidates.push(RoPackCandidate {
                        handle,
                        b_idx,
                        slot_key: (rb.group, rb.binding),
                        is_uniform: false,
                        shape,
                        min_binding_size_bytes: min_bytes,
                    });
                }
                _ => {}
            }
        }
    }

    if raw_candidates.is_empty() {
        return None;
    }

    // Disqualify any candidate whose pointer is used in an unsupported way (helper call arg,
    // whole-struct load, unexpected expression, etc.) and count load sites per global so
    // high-load compute shaders keep their hottest read-only buffers unpacked instead of routing
    // hundreds of loads through a 15-way `pg6_ro_direct_*` switch (which blows up DXC compile
    // time and memory, #3380).
    let mut disqualified = vec![false; num_globals];
    let mut load_counts = vec![0usize; num_globals];
    let mut count_loads = |func: &Function, chains: &[Option<RoChain>]| {
        for (_, expr) in func.expressions.iter() {
            if let Expression::Load { pointer } = expr
                && let Some(chain) = chains.get(pointer.index()).and_then(|c| *c)
            {
                load_counts[chain.global().index()] += 1;
            }
        }
    };
    for ep in &module.entry_points {
        let chains = classify_ro_pack_chains_in_function(
            &ep.function,
            &candidate_shapes,
            &mut disqualified,
        );
        count_loads(&ep.function, &chains);
    }
    for (_, func) in module.functions.iter() {
        let chains =
            classify_ro_pack_chains_in_function(func, &candidate_shapes, &mut disqualified);
        count_loads(func, &chains);
    }

    let mut ub_cands: Vec<RoPackCandidate> = Vec::new();
    let mut sb_cands: Vec<RoPackCandidate> = Vec::new();
    for cand in raw_candidates {
        if disqualified[cand.handle.index()] {
            continue;
        }
        if cand.is_uniform {
            ub_cands.push(cand);
        } else {
            sb_cands.push(cand);
        }
    }

    // Minimal selection & exact budget math:
    // Adding `pg6_ro_pack` consumes +1 SB and +0 UB.
    let k_ub = ub_over_before.min(ub_cands.len());
    let need_sb_pack = counts
        .storage_buffers
        .saturating_add(1)
        .saturating_sub(limits.max_storage_buffers);
    // A compute stage over the storage limit packs read-only storage candidates so Step 10
    // (`binding_pack_ro_direct`) can bind large views directly without copies. On high-load
    // compute stages (>64 RO-SB loads, e.g. deferred lighting ubershaders with 300-700+ loads),
    // inlining a 13-15-way switch at every call site causes DXC to take 180s+ and >8 GiB RAM;
    // keeping the hottest `(avail_slots - 5)` RO-SBs statically direct and reserving 5 dynamic
    // `pg6_ro_direct_*` alternates (each shared per `buffer_id`) for the remaining cold packed
    // slots keeps the switch compact while eliminating >4 MiB spills on scene dispatches (#3380).
    const RO_PACK_HOT_DIRECT_LOAD_THRESHOLD: usize = 64;
    const RO_PACK_HOT_DIRECT_DYN_SLOTS: usize = 5;
    let all_sb = need_sb_pack > 0
        && module.entry_points.len() == 1
        && module.entry_points[0].stage == naga::ShaderStage::Compute;
    let total_sb_loads: usize = sb_cands
        .iter()
        .map(|c| load_counts[c.handle.index()])
        .sum();
    let non_packed_sb = counts.storage_buffers.saturating_sub(sb_cands.len());
    let avail_slots = limits
        .max_storage_buffers
        .saturating_sub(non_packed_sb.saturating_add(1));
    let keep_hot_direct = if all_sb
        && total_sb_loads > RO_PACK_HOT_DIRECT_LOAD_THRESHOLD
        && avail_slots > RO_PACK_HOT_DIRECT_DYN_SLOTS
    {
        avail_slots - RO_PACK_HOT_DIRECT_DYN_SLOTS
    } else {
        0
    };
    let k_sb = if all_sb {
        sb_cands
            .len()
            .saturating_sub(keep_hot_direct)
            .max(need_sb_pack)
            .min(sb_cands.len())
    } else {
        need_sb_pack.min(sb_cands.len())
    };

    if k_ub + k_sb == 0 {
        return None;
    }

    let final_ub = counts.uniform_buffers - k_ub;
    let final_sb = counts.storage_buffers - k_sb + 1;
    let ub_over_after = final_ub.saturating_sub(limits.max_uniform_buffers);
    let sb_over_after = final_sb.saturating_sub(limits.max_storage_buffers);

    // Abort (no-op) unless packing strictly reduces total UB+SB overflow without worsening SB.
    if sb_over_after > sb_over_before
        || (ub_over_after + sb_over_after) >= (ub_over_before + sb_over_before)
    {
        return None;
    }

    // Prefer smallest `min_binding_size_bytes` (so runtime CopyBufferToBuffer stays tiny), breaking
    // ties by highest `(group, binding)` so hot low-slot CBVs remain direct.
    ub_cands.sort_unstable_by_key(|c| {
        let is_lane = matches!(
            bindings[c.b_idx].source,
            Some(
                WgslBindingSource::LaneIndexedResourceHeap(_)
                    | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { .. }
            )
        );
        (is_lane, c.min_binding_size_bytes, Reverse(c.slot_key))
    });
    // For RO-SBs, when `keep_hot_direct > 0`, pack the coldest buffers (fewest load sites) first
    // so the hottest buffers remain zero-overhead direct bindings; otherwise prefer single-descriptor
    // bindings before lane-indexed heap windows, `Rdna2Cbv` structs before raw `array<u32>`, then
    // smallest known size, then highest slot.
    sb_cands.sort_unstable_by_key(|c| {
        let is_lane = matches!(
            bindings[c.b_idx].source,
            Some(
                WgslBindingSource::LaneIndexedResourceHeap(_)
                    | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { .. }
            )
        );
        let is_not_cbv = !matches!(c.shape, PackedBufShape::CbvVec4Struct(_));
        let hot_key = if keep_hot_direct > 0 {
            load_counts[c.handle.index()]
        } else {
            0
        };
        (
            hot_key,
            is_lane,
            is_not_cbv,
            c.min_binding_size_bytes,
            Reverse(c.slot_key),
        )
    });

    let mut chosen: Vec<RoPackCandidate> = Vec::with_capacity(k_ub + k_sb);
    chosen.extend(ub_cands.into_iter().take(k_ub));
    chosen.extend(sb_cands.into_iter().take(k_sb));
    // Assign deterministic contiguous slots 0..N-1 in ascending `(group, binding)` order.
    chosen.sort_unstable_by_key(|c| c.slot_key);

    let mut selected_shapes: Vec<Option<PackedBufShape>> = vec![None; num_globals];
    let mut packed_slots: Vec<Option<(u32, PackedBufShape)>> = vec![None; num_globals];
    let mut entries: Vec<RoPackEntry> = Vec::with_capacity(chosen.len());

    for (slot_idx, cand) in chosen.iter().enumerate() {
        let slot = slot_idx as u32;
        selected_shapes[cand.handle.index()] = Some(cand.shape);
        packed_slots[cand.handle.index()] = Some((slot, cand.shape));
        let binfo = &bindings[cand.b_idx];
        let kind = if cand.is_uniform {
            SidecarBindingKind::Uniform
        } else {
            SidecarBindingKind::ReadOnlyStorage
        };
        let source = match binfo.source {
            Some(src) => SidecarBindingSource::from(src),
            None => SidecarBindingSource::Unresolved {
                reason: binfo.unresolved_reason.map(str::to_string),
            },
        };
        entries.push(RoPackEntry {
            slot,
            kind,
            min_binding_size_bytes: cand.min_binding_size_bytes,
            source,
        });
    }

    // Determine which helper functions are actually referenced by emitted loads / arrayLength ops.
    let mut needs = HelperNeed::default();
    for ep in &module.entry_points {
        scan_helper_needs_in_function(&ep.function, &selected_shapes, &mut needs);
    }
    for (_, func) in module.functions.iter() {
        scan_helper_needs_in_function(func, &selected_shapes, &mut needs);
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

    let pack_global = module.global_variables.append(
        GlobalVariable {
            name: Some(RO_PACK_GLOBAL_NAME.to_string()),
            space: AddressSpace::Storage {
                access: StorageAccess::LOAD,
            },
            binding: Some(ResourceBinding {
                group: RO_PACK_BIND_GROUP,
                binding: RO_PACK_BINDING,
            }),
            ty: arr_u32_ty,
            init: None,
            memory_decorations: MemoryDecorations::empty(),
        },
        Span::UNDEFINED,
    );

    // Prepend helpers so pre-existing module helper functions can call them in topological order.
    let (helpers, helper_count) =
        prepend_ro_pack_helpers(module, pack_global, u32_ty, vec4_u32_ty, needs);

    // Extend `packed_slots` for the newly appended `pack_global` (`None`).
    packed_slots.resize(module.global_variables.len(), None);

    for ep in &mut module.entry_points {
        rewrite_ro_pack_in_function(&mut ep.function, &packed_slots, helpers, vec4_u32_ty);
    }
    for (fh, func) in module.functions.iter_mut() {
        if fh.index() >= helper_count {
            rewrite_ro_pack_in_function(func, &packed_slots, helpers, vec4_u32_ty);
        }
    }

    let mut actions = vec![GlobalAction::Keep; module.global_variables.len()];
    for cand in &chosen {
        actions[cand.handle.index()] = GlobalAction::Prune;
    }
    rebuild_globals_with_remap(module, &actions);
    sync_bindings_with_module(module, bindings);

    bindings.push(WgslBindingInfo {
        group: RO_PACK_BIND_GROUP,
        binding: RO_PACK_BINDING,
        kind: "read-only-storage",
        name: RO_PACK_GLOBAL_NAME.to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::RoPack),
        unresolved_reason: None,
        sample_type: None,
    });

    Some(StageRoPack {
        group: RO_PACK_BIND_GROUP,
        binding: RO_PACK_BINDING,
        direct: Vec::new(),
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
        RT_ARENA_STORAGE_BUFFER_COUNT, StageBindingLimitAudit, compact_module_bindings_with_ro_pack,
    };
    use crate::convert::ShaderStage;
    use crate::ir_opt::validate_module_expression_scopes;
    use crate::rdna2_to_wgsl::{CbvIndexedHeapSource, CbvRefSource};
    use crate::reflect::{
        STAGE_REFLECTION_VERSION_V3, SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar,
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

    fn make_cbv_binding(
        group: u32,
        binding: u32,
        name: String,
        vec4_count: u32,
        source: Option<WgslBindingSource>,
        unresolved_reason: Option<&'static str>,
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
            unresolved_reason,
            sample_type: None,
        }
    }

    fn make_sb_binding(
        group: u32,
        binding: u32,
        writable: bool,
        name: String,
        source: Option<WgslBindingSource>,
        unresolved_reason: Option<&'static str>,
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
            unresolved_reason,
            sample_type: None,
        }
    }

    #[test]
    fn packs_16_ub_16_sb_to_within_limits_and_roundtrips() {
        // Mirrors real over-limit shader shape `0x4411943a1cce23a9`: 16 UB + 16 SB.
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 16> }\n");
        let mut bindings = Vec::new();
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                16,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..16u32 {
            let b = 20 + i;
            let writable = i < 12;
            let access = if writable { "read_write" } else { "read" };
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                writable,
                format!("sb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             var acc: u32 = 0u;\n\
             let dyn_i = gid.x & 3u;\n",
        );
        for i in 0..16u32 {
            if i == 15 {
                let _ = writeln!(wgsl, "  let v15 = cb{i}.data[dyn_i]; acc = acc + v15.x + v15.w;");
            } else {
                let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x + cb{i}.data[dyn_i].y;");
            }
        }
        for i in 12..16u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0] + sb{i}[dyn_i];");
        }
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must fire on 16 UB + 16 SB");
        assert_eq!(rp.group, 3);
        assert_eq!(rp.binding, 5);
        // 4 excess UBs + all 4 RO-SBs (compute): 12 RW + pg6_ro_pack leave 3 direct alternates.
        assert_eq!(rp.entries.len(), 8);
        assert_eq!(rp.direct, vec![40, 41, 42]);
        for (idx, e) in rp.entries.iter().enumerate() {
            assert_eq!(e.slot, idx as u32);
        }
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 13); // alternates live only in the ro_pack table
        let mod_counts = StageBindingCounts::from_naga_module(&module);
        assert_eq!(mod_counts.uniform_buffers, 12);
        assert_eq!(mod_counts.storage_buffers, 16);

        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("pg6_ro_pack"), "WGSL:\n{emitted}");
        assert!(emitted.contains("fn pg6_ro_pack_u32"), "WGSL:\n{emitted}");
        assert!(emitted.contains("fn pg6_ro_pack_vec4"), "WGSL:\n{emitted}");
        assert!(!emitted.contains("fn pg6_ro_pack_len"), "WGSL:\n{emitted}");
        assert!(emitted.contains("@group(3) @binding(42)"), "WGSL:\n{emitted}");
    }

    #[test]
    fn packs_15_rw_sb_7_ro_sb_to_16_sb() {
        // Mirrors real shader shape `0xfdf5837c3c9eec63`: 15 RW-SB + 7 RO-SB = 22 SB -> 16 SB.
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..15u32 {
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
                None,
            ));
        }
        for i in 0..7u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var s: u32 = 0u;\n");
        for i in 0..7u32 {
            let _ = writeln!(wgsl, "  s = s + ro{i}[{i}u];");
        }
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = s;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must pack all 7 RO-SBs");
        assert_eq!(rp.entries.len(), 7);
        assert!(
            rp.entries
                .iter()
                .all(|e| e.kind == SidecarBindingKind::ReadOnlyStorage)
        );
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.storage_buffers, 16);
        // All 15 writable buffers remain untouched.
        assert_eq!(bindings.iter().filter(|b| b.kind == "storage").count(), 15);
        assert!(bindings.iter().any(|b| {
            b.group == 3 && b.binding == 5 && b.source == Some(WgslBindingSource::RoPack)
        }));
        validate_and_roundtrip(&module);
    }

    #[test]
    fn packs_33_ub_38_sb_to_12_ub_16_sb() {
        // Mirrors extreme shader shape `0xe17338e01088ce23`: 33 UB + 38 SB (15 RW + 23 RO).
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 8> }\n");
        let mut bindings = Vec::new();
        for i in 0..33u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                8,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..38u32 {
            let b = 40 + i;
            let writable = i < 15;
            let access = if writable { "read_write" } else { "read" };
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                writable,
                format!("sb{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
        for i in 0..33u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[1].z;");
        }
        for i in 15..38u32 {
            let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
        }
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must compact 33 UB + 38 SB");
        assert_eq!(rp.entries.len(), 21 + 23);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        let mod_counts = StageBindingCounts::from_naga_module(&module);
        assert_eq!(mod_counts.uniform_buffers, 12);
        assert_eq!(mod_counts.storage_buffers, 16);
        validate_and_roundtrip(&module);
    }

    #[test]
    fn coexists_with_rt_arena_leaving_group3_16_to_21_untouched() {
        // rt_arena (6 SB at @group(3) @binding(16..21)) + 9 RW-SB + 11 RO-SB = 26 SB -> 16 SB!
        let mut wgsl = String::from(
            "@group(3) @binding(16) var<storage, read_write> pg6_arena0: array<u32>;\n\
             @group(3) @binding(20) var<storage, read> pg6_arena_dir: array<u32>;\n",
        );
        let mut bindings = Vec::new();
        for i in 0..9u32 {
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
                None,
            ));
        }
        for i in 0..11u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = pg6_arena_dir[0];\n",
        );
        for i in 0..11u32 {
            let _ = writeln!(wgsl, "  acc = acc + ro{i}[0];");
        }
        for i in 0..9u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc;");
        }
        wgsl.push_str("  pg6_arena0[0] = acc;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            true, // rt_arena = true (+6 SBs)
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must compact 11 RO-SBs alongside rt_arena");
        assert_eq!(rp.entries.len(), 11);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, true, false, limits);
        assert!(audit.within_limits(), "audit must pass: {audit:?}");
        assert_eq!(
            audit.counts.storage_buffers,
            RT_ARENA_STORAGE_BUFFER_COUNT + 9 + 1
        );
        assert_eq!(audit.counts.storage_buffers, 16);
        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("@group(3) @binding(5)"));
        assert!(emitted.contains("@group(3) @binding(16)"));
        assert!(emitted.contains("@group(3) @binding(20)"));
    }

    #[test]
    fn rewrites_array_length_on_packed_ro_storage_buffer_to_pg6_ro_pack_len() {
        // 15 RW-SB + 3 RO-SB = 18 SB -> packs 3 RO-SBs into pg6_ro_pack (16 SB);
        // `arrayLength(&ro2)` must lower to `pg6_ro_pack_len(slot)`.
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..15u32 {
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
                None,
            ));
        }
        for i in 0..3u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n\
               let len0 = arrayLength(&ro0);\n\
               let len2 = arrayLength(&ro2);\n\
               var acc: u32 = len0 + len2 + ro0[0] + ro1[1] + ro2[2];\n",
        );
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must fire");
        assert_eq!(rp.entries.len(), 3);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits());
        assert_eq!(audit.counts.storage_buffers, 16);

        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("fn pg6_ro_pack_len("));
        assert!(emitted.contains("pg6_ro_pack_len(0u)"));
        assert!(emitted.contains("pg6_ro_pack_len(2u)"));
        assert!(!emitted.contains("arrayLength"));
    }

    #[test]
    fn leaves_within_limit_stages_untouched_with_ro_pack_none() {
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
                None,
            ));
        }
        for i in 0..16u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var s: u32 = 0u;\n");
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  s = s + cb{i}.data[0].x;");
        }
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  s = s + ro{i}[0];");
        }
        wgsl.push_str("  let _keep = s;\n}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(stats.is_zero());
        assert!(ro_pack.is_none());
        assert_eq!(bindings.len(), 28);
        let emitted = validate_and_roundtrip(&module);
        assert!(!emitted.contains("pg6_ro_pack"));
    }

    #[test]
    fn rewrites_packed_loads_in_existing_helper_functions_and_keeps_root_constants_direct() {
        // 14 UB (cb0 is RootConstants, cb1..cb13 are Table) + 16 SB (14 RW + 2 RO)
        // plus an existing helper function that reads `cb13` and `ro1`!
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            let source = if i == 0 {
                WgslBindingSource::RootConstants { user_sgpr: 4 }
            } else {
                WgslBindingSource::Table {
                    user_sgpr: 8,
                    table_byte_offset: i * 32,
                }
            };
            bindings.push(make_cbv_binding(0, i, format!("cb{i}"), 4, Some(source), None));
        }
        for i in 0..14u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 9,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..2u32 {
            let b = 40 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 10,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl.push_str(
            "fn helper_read(idx: u32) -> u32 {\n\
               return cb13.data[idx].x + ro1[idx] + arrayLength(&ro1);\n\
             }\n\
             @compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               var acc: u32 = helper_read(gid.x & 3u) + ro0[0];\n",
        );
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
        }
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must fire");
        assert_eq!(rp.entries.len(), 4); // cb12, cb13 + ro0, ro1 (compute packs every RO-SB)
        assert_eq!(rp.direct, vec![40]); // 14 RW + pg6_ro_pack leave one slot
        // RootConstants cb0 must stay direct, never packed into ro_pack.
        assert!(bindings.iter().any(|b| {
            b.name == "cb0"
                && b.kind == "uniform"
                && b.source == Some(WgslBindingSource::RootConstants { user_sgpr: 4 })
        }));
        assert!(
            !rp.entries
                .iter()
                .any(|e| matches!(e.source, SidecarBindingSource::RootConstants { .. }))
        );
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits());
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 15);
        assert_eq!(StageBindingCounts::from_naga_module(&module).storage_buffers, 16);
        // Must validate topological call order (`pg6_ro_pack_*` before `helper_read`) and round-trip!
        validate_and_roundtrip(&module);
    }

    #[test]
    fn sidecar_json_roundtrip_for_ro_pack_and_ro_pack_binding_source() {
        let ro_pack = StageRoPack {
            group: RO_PACK_BIND_GROUP,
            binding: RO_PACK_BINDING,
            direct: Vec::new(),
            entries: vec![
                RoPackEntry {
                    slot: 0,
                    kind: SidecarBindingKind::Uniform,
                    min_binding_size_bytes: 256,
                    source: SidecarBindingSource::Table {
                        user_sgpr: 8,
                        table_byte_offset: 64,
                    },
                },
                RoPackEntry {
                    slot: 1,
                    kind: SidecarBindingKind::ReadOnlyStorage,
                    min_binding_size_bytes: 0,
                    source: SidecarBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 10 },
                        byte_offset: 16,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 0,
                        index_offset: None,
                    }),
                },
                RoPackEntry {
                    slot: 2,
                    kind: SidecarBindingKind::ReadOnlyStorage,
                    min_binding_size_bytes: 0,
                    source: SidecarBindingSource::Unresolved {
                        reason: Some("dynamic_offset_unbounded".to_string()),
                    },
                },
            ],
        };

        let bindings = vec![
            make_cbv_binding(
                0,
                0,
                "cb0".to_string(),
                4,
                Some(WgslBindingSource::RootConstants { user_sgpr: 4 }),
                None,
            ),
            WgslBindingInfo {
                group: RO_PACK_BIND_GROUP,
                binding: RO_PACK_BINDING,
                kind: "read-only-storage",
                name: RO_PACK_GLOBAL_NAME.to_string(),
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::RoPack),
                unresolved_reason: None,
                sample_type: None,
            },
        ];

        let sidecar = StageReflectionSidecar::build(
            &[SidecarStageInput {
                hash: 0x4411_943a_1cce_23a9,
                stage: ShaderStage::Compute,
                bindings: &bindings,
                vertex_inputs: &[],
                vertex_input_mode: "none",
                vs_outputs: &[],
                ps_inputs: &[],
                mesh_output: None,
                rt_arena: false,
                rect_list_expanded: false,
                ro_pack: Some(&ro_pack),
                st_spill: None,
            }],
            &SidecarBuildOptions::default(),
        );

        assert_eq!(sidecar.version, STAGE_REFLECTION_VERSION_V3);
        assert!(
            sidecar.validate().is_empty(),
            "sidecar validation errors: {:?}",
            sidecar.validate()
        );

        let json = sidecar.render_json();
        assert!(json.contains("\"source\": {\"ro_pack\": true}"));
        assert!(json.contains("\"ro_pack\": {"));
        assert!(json.contains("\"slot\": 0, \"kind\": \"uniform\", \"min_binding_size_bytes\": 256"));
        assert!(json.contains("\"unresolved\": \"dynamic_offset_unbounded\""));

        let parsed = StageReflectionSidecar::parse_json(&json).expect("parse rendered sidecar JSON");
        assert_eq!(parsed.version, sidecar.version);
        assert_eq!(parsed.stages, sidecar.stages);
        assert!(
            parsed.validate().is_empty(),
            "parsed sidecar validation errors: {:?}",
            parsed.validate()
        );

        // Also verify `parse_json` accepts `"source": null` on a `ro_pack` entry as Unresolved.
        let json_with_null = json.replace(
            "{\"unresolved\": \"dynamic_offset_unbounded\"}",
            "null",
        );
        let parsed_null =
            StageReflectionSidecar::parse_json(&json_with_null).expect("parse null ro_pack source");
        let st = &parsed_null.stages[&0x4411_943a_1cce_23a9];
        assert_eq!(
            st.ro_pack.as_ref().unwrap().entries[2].source,
            SidecarBindingSource::Unresolved { reason: None }
        );
    }

    #[test]
    fn aborts_without_modifying_module_when_ro_pack_cannot_strictly_improve() {
        // Case 1: 16 RW-SB + 1 RO-SB = 17 SB -> packing 1 RO-SB into 1 pg6_ro_pack leaves 17 SB (no gain).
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
                None,
            ));
        }
        wgsl.push_str("@group(0) @binding(20) var<storage, read> ro0: array<u32>;\n");
        bindings.push(make_sb_binding(
            0,
            20,
            false,
            "ro0".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 5,
                table_byte_offset: 0,
            }),
            None,
        ));
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  let v = ro0[0];\n");
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = v;");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, ro_pack) = compact_module_bindings_with_ro_pack(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        assert!(ro_pack.is_none());
        assert_eq!(bindings.len(), 17);
        assert!(!validate_and_roundtrip(&module).contains("pg6_ro_pack"));

        // Case 2: 14 UB + 16 RW-SB (0 RO-SB) -> packing 2 UBs would push SB 16 -> 17 (worsens SB!).
        let mut wgsl2 = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings2 = Vec::new();
        for i in 0..14u32 {
            let _ = writeln!(wgsl2, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings2.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                4,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        for i in 0..16u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl2,
                "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings2.push(make_sb_binding(
                0,
                b,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
                None,
            ));
        }
        wgsl2.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var s: u32 = 0u;\n");
        for i in 0..14u32 {
            let _ = writeln!(wgsl2, "  s = s + cb{i}.data[0].x;");
        }
        for i in 0..16u32 {
            let _ = writeln!(wgsl2, "  rw{i}[0] = s;");
        }
        wgsl2.push_str("}\n");

        let mut module2 = naga::front::wgsl::parse_str(&wgsl2).expect("parse input 2");
        let (_stats2, ro_pack2) = compact_module_bindings_with_ro_pack(
            &mut module2,
            &mut bindings2,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        assert!(ro_pack2.is_none());
        assert_eq!(bindings2.len(), 30);
        assert!(!validate_and_roundtrip(&module2).contains("pg6_ro_pack"));
    }
}
