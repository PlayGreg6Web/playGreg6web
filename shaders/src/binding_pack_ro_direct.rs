//! Direct alternates for `ro_pack` slots (`@group(3) @binding(40 + j)`, `#2419`).
//!
//! `ro_pack` (Step 8) removes every packed buffer's own binding, so the runtime has to copy each
//! packed view into the `pg6_ro_pack` slice per dispatch. Large views (up to ~174 MB in game) do
//! not fit the slice, get truncated, and cost gigabytes of copies per present. This step runs last
//! (after `st_spill` took any slot it needs) and spends the stage's remaining storage-buffer slots
//! on `D` spare bindings
//!
//! ```wgsl
//! @group(3) @binding(40 + j) var<storage, read> pg6_ro_direct_j: array<u32>;
//! ```
//!
//! which the runtime points at the largest packed views of each dispatch instead of copying them.
//! Header contract per slot `k` (backward compatible: a packed slot never sets bit 31):
//! * packed: `hdr[2k] = word_offset`, `hdr[2k + 1] = word_len`
//! * direct: `hdr[2k] = (j << 28) | rel_word_offset` (4-bit direct slot `j` in `0..14`, 28-bit
//!   relative word offset up to 1 GiB inside the shared 256-byte-aligned binding),
//!   `hdr[2k + 1] = 0x80000000 | word_len`
//!
//! `pg6_ro_pack_u32` branches on the slot's header, which is the same for every invocation of a
//! dispatch (dynamically uniform), and `pg6_ro_pack_len` masks the flag. Only single-entry compute
//! stages get alternates: every packed set seen in game comes from a compute dispatch, and a
//! render pipeline would need both stages to agree on the group-3 layout.

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Block, Expression, Function, GlobalVariable, Handle,
    Literal, MemoryDecorations, Module, Range, ResourceBinding, Scalar, ShaderStage, Span,
    Statement, StorageAccess, SwitchCase, SwitchValue, Type, TypeInner,
};

use super::{RO_PACK_FN_LEN, RO_PACK_FN_U32, StageBindingCounts, StageBindingLimits};
use crate::rdna2_to_wgsl::WgslBindingInfo;
use crate::reflect::{
    RO_PACK_BIND_GROUP, RO_PACK_BINDING, RO_PACK_DIRECT_BINDING_BASE, RO_PACK_MAX_DIRECT,
    SidecarBindingKind, StageRoPack,
};

/// WGSL name prefix of the direct alternates (`pg6_ro_direct_0`, `pg6_ro_direct_1`, ...).
pub const RO_DIRECT_GLOBAL_PREFIX: &str = "pg6_ro_direct_";

/// Header length-word flag of a slot served by a direct alternate.
pub const RO_DIRECT_FLAG: u32 = 0x8000_0000;

/// Bit shift of the 4-bit direct alternate index `j` (`0..14`) inside `hdr[2k]`.
pub const RO_DIRECT_SLOT_SHIFT: u32 = 28;

/// Mask of the 28-bit relative word offset inside `hdr[2k]` (up to 1 GiB window).
pub const RO_DIRECT_REL_WORD_MASK: u32 = 0x0fff_ffff;

/// Number of direct alternates a stage can declare: its free storage-buffer slots, at most one per
/// packed read-only storage slot and at most [`RO_PACK_MAX_DIRECT`].
pub(super) fn direct_alternate_count(
    free_storage_slots: usize,
    packed_read_only_storage_slots: usize,
) -> u32 {
    free_storage_slots
        .min(packed_read_only_storage_slots)
        .min(RO_PACK_MAX_DIRECT as usize) as u32
}

/// Declares the direct alternates for a compute stage that `ro_pack` packed, rewrites the
/// `pg6_ro_pack_u32` / `pg6_ro_pack_len` helpers to honor them, and records their bindings in
/// `ro_pack.direct`. Returns the number of alternates (`0` leaves the module untouched).
pub(super) fn add_ro_pack_direct_alternates(
    module: &mut Module,
    bindings: &[WgslBindingInfo],
    rt_arena: bool,
    has_mesh_output: bool,
    limits: StageBindingLimits,
    ro_pack: &mut StageRoPack,
) -> u32 {
    // Single-entry compute stages (including RT-arena and mesh-output compute stages, whose group-3
    // layouts and bind-group builders all carry `ro_pack_direct` alongside `rt_arena`/`ms_out`)
    // spend any remaining storage-buffer headroom on direct alternates; render pipelines skip
    // because vertex and fragment would need matching group-3 direct counts.
    if module.entry_points.len() != 1
        || module.entry_points[0].stage != ShaderStage::Compute
        || !ro_pack.direct.is_empty()
    {
        return 0;
    }
    let counts = StageBindingCounts::from_wgsl_bindings(bindings, rt_arena, has_mesh_output);
    let ro_storage_slots = ro_pack
        .entries
        .iter()
        .filter(|e| e.kind == SidecarBindingKind::ReadOnlyStorage)
        .count();
    let d = direct_alternate_count(
        limits
            .max_storage_buffers
            .saturating_sub(counts.storage_buffers),
        ro_storage_slots,
    );
    let find_fn = |name: &str| {
        module
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some(name))
            .map(|(h, _)| h)
    };
    let (Some(fn_u32), fn_len) = (find_fn(RO_PACK_FN_U32), find_fn(RO_PACK_FN_LEN)) else {
        return 0; // no packed word is ever read
    };
    let Some(pack_global) = module.global_variables.iter().find_map(|(h, v)| {
        v.binding
            .is_some_and(|rb| rb.group == RO_PACK_BIND_GROUP && rb.binding == RO_PACK_BINDING)
            .then_some(h)
    }) else {
        return 0;
    };
    let taken = |b: u32| {
        module.global_variables.iter().any(|(_, v)| {
            v.binding
                .is_some_and(|rb| rb.group == RO_PACK_BIND_GROUP && rb.binding == b)
        })
    };
    if d == 0 || (0..d).any(|j| taken(RO_PACK_DIRECT_BINDING_BASE + j)) {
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
    let direct: Vec<Handle<GlobalVariable>> = (0..d)
        .map(|j| {
            module.global_variables.append(
                GlobalVariable {
                    name: Some(format!("{RO_DIRECT_GLOBAL_PREFIX}{j}")),
                    space: AddressSpace::Storage {
                        access: StorageAccess::LOAD,
                    },
                    binding: Some(ResourceBinding {
                        group: RO_PACK_BIND_GROUP,
                        binding: RO_PACK_DIRECT_BINDING_BASE + j,
                    }),
                    ty: arr_u32_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            )
        })
        .collect();

    module.functions[fn_u32] = build_fn_u32_with_direct(pack_global, &direct, u32_ty);
    if let Some(fn_len) = fn_len {
        module.functions[fn_len] = build_fn_len_masked(pack_global, u32_ty);
    }
    ro_pack.direct = (0..d).map(|j| RO_PACK_DIRECT_BINDING_BASE + j).collect();
    d
}

fn u32_args(names: &[&str], u32_ty: Handle<Type>) -> Function {
    Function {
        arguments: names
            .iter()
            .map(|n| naga::FunctionArgument {
                name: Some((*n).to_string()),
                ty: u32_ty,
                binding: None,
            })
            .collect(),
        result: Some(naga::FunctionResult {
            ty: u32_ty,
            binding: None,
        }),
        ..Function::default()
    }
}

fn push(func: &mut Function, expr: Expression) -> Handle<Expression> {
    func.expressions.append(expr, Span::UNDEFINED)
}

fn bin(
    func: &mut Function,
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
) -> Handle<Expression> {
    push(func, Expression::Binary { op, left, right })
}

fn load_at(
    func: &mut Function,
    base: Handle<Expression>,
    index: Handle<Expression>,
) -> Handle<Expression> {
    let ptr = push(func, Expression::Access { base, index });
    push(func, Expression::Load { pointer: ptr })
}

fn emit(block: &mut Block, first: Handle<Expression>, last: Handle<Expression>) {
    block.push(
        Statement::Emit(Range::new_from_bounds(first, last)),
        Span::UNDEFINED,
    );
}

/// ```wgsl
/// fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {
///   let base = pg6_ro_pack[slot * 2u];
///   let len = pg6_ro_pack[slot * 2u + 1u];
///   if (word_idx < (len & 0x7fffffffu)) {
///     if ((len & 0x80000000u) == 0u) { return pg6_ro_pack[base + word_idx]; }
///     let i = (base & 0x0fffffffu) + word_idx;
///     switch (base >> 28u) { case 0u: { return pg6_ro_direct_0[i]; } ... default: {} }
///   }
///   return 0u;
/// }
/// ```
fn build_fn_u32_with_direct(
    pack_global: Handle<GlobalVariable>,
    direct: &[Handle<GlobalVariable>],
    u32_ty: Handle<Type>,
) -> Function {
    let mut f = u32_args(&["slot", "word_idx"], u32_ty);
    f.name = Some(RO_PACK_FN_U32.to_string());
    // Pre-emitted expressions.
    let slot = push(&mut f, Expression::FunctionArgument(0));
    let word = push(&mut f, Expression::FunctionArgument(1));
    let pack = push(&mut f, Expression::GlobalVariable(pack_global));
    let direct_exprs: Vec<_> = direct
        .iter()
        .map(|&g| push(&mut f, Expression::GlobalVariable(g)))
        .collect();
    let lit = |f: &mut Function, v: u32| push(f, Expression::Literal(Literal::U32(v)));
    let zero = lit(&mut f, 0);
    let one = lit(&mut f, 1);
    let two = lit(&mut f, 2);
    let len_mask = lit(&mut f, !RO_DIRECT_FLAG);
    let flag = lit(&mut f, RO_DIRECT_FLAG);
    let rel_mask = lit(&mut f, RO_DIRECT_REL_WORD_MASK);
    let slot_shift = lit(&mut f, RO_DIRECT_SLOT_SHIFT);

    // Header lookup and bounds check.
    let dir_idx = bin(&mut f, BinaryOperator::Multiply, slot, two);
    let base = load_at(&mut f, pack, dir_idx);
    let len_idx = bin(&mut f, BinaryOperator::Add, dir_idx, one);
    let len = load_at(&mut f, pack, len_idx);
    let words = bin(&mut f, BinaryOperator::And, len, len_mask);
    let in_bounds = bin(&mut f, BinaryOperator::Less, word, words);

    // Packed slot: read the pack.
    let flag_bits = bin(&mut f, BinaryOperator::And, len, flag);
    let is_packed = bin(&mut f, BinaryOperator::Equal, flag_bits, zero);
    let data_idx = bin(&mut f, BinaryOperator::Add, base, word);
    let packed_val = load_at(&mut f, pack, data_idx);
    let mut packed = Block::new();
    emit(&mut packed, data_idx, packed_val);
    packed.push(
        Statement::Return {
            value: Some(packed_val),
        },
        Span::UNDEFINED,
    );

    // Direct slot: read alternate `base >> 28` at `(base & 0x0fffffff) + word_idx`.
    let rel = bin(&mut f, BinaryOperator::And, base, rel_mask);
    let idx = bin(&mut f, BinaryOperator::Add, rel, word);
    let sel = bin(&mut f, BinaryOperator::ShiftRight, base, slot_shift);
    let mut cases: Vec<SwitchCase> = Vec::with_capacity(direct.len() + 1);
    for (j, &g) in direct_exprs.iter().enumerate() {
        let ptr = push(
            &mut f,
            Expression::Access {
                base: g,
                index: idx,
            },
        );
        let val = push(&mut f, Expression::Load { pointer: ptr });
        let mut body = Block::new();
        emit(&mut body, ptr, val);
        body.push(Statement::Return { value: Some(val) }, Span::UNDEFINED);
        cases.push(SwitchCase {
            value: SwitchValue::U32(j as u32),
            body,
            fall_through: false,
        });
    }
    cases.push(SwitchCase {
        value: SwitchValue::Default,
        body: Block::new(),
        fall_through: false,
    });

    let mut accept = Block::new();
    emit(&mut accept, flag_bits, is_packed);
    accept.push(
        Statement::If {
            condition: is_packed,
            accept: packed,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    emit(&mut accept, rel, sel);
    accept.push(
        Statement::Switch {
            selector: sel,
            cases,
        },
        Span::UNDEFINED,
    );

    emit(&mut f.body, dir_idx, in_bounds);
    f.body.push(
        Statement::If {
            condition: in_bounds,
            accept,
            reject: Block::new(),
        },
        Span::UNDEFINED,
    );
    f.body
        .push(Statement::Return { value: Some(zero) }, Span::UNDEFINED);
    f
}

/// `fn pg6_ro_pack_len(slot: u32) -> u32 { return pg6_ro_pack[slot * 2u + 1u] & 0x7fffffffu; }`
fn build_fn_len_masked(pack_global: Handle<GlobalVariable>, u32_ty: Handle<Type>) -> Function {
    let mut f = u32_args(&["slot"], u32_ty);
    f.name = Some(RO_PACK_FN_LEN.to_string());
    let slot = push(&mut f, Expression::FunctionArgument(0));
    let pack = push(&mut f, Expression::GlobalVariable(pack_global));
    let one = push(&mut f, Expression::Literal(Literal::U32(1)));
    let two = push(&mut f, Expression::Literal(Literal::U32(2)));
    let mask = push(&mut f, Expression::Literal(Literal::U32(!RO_DIRECT_FLAG)));
    let dir_idx = bin(&mut f, BinaryOperator::Multiply, slot, two);
    let len_idx = bin(&mut f, BinaryOperator::Add, dir_idx, one);
    let len = load_at(&mut f, pack, len_idx);
    let words = bin(&mut f, BinaryOperator::And, len, mask);
    emit(&mut f.body, dir_idx, words);
    f.body
        .push(Statement::Return { value: Some(words) }, Span::UNDEFINED);
    f
}

#[cfg(test)]
#[path = "binding_pack_ro_direct_tests.rs"]
mod tests;
