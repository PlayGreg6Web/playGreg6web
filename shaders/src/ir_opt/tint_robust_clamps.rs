//! Drop index clamps that only duplicate Tint's robustness transform (`#2419`).
//!
//! The translator guards every dynamic runtime-sized storage-array access as
//! `buf[min(i, max(arrayLength(&buf), 1u) - 1u)]`. That clamp exists only for memory safety: its
//! out-of-bounds result (the last element) is not the RDNA2/D3D12 result (`0u`) either. Wherever
//! an access must read `0u` out of bounds, the translator wraps the load in a separate
//! `select(0u, load, i < arrayLength(&buf))` guard (or an `if (i < len)` for stores), and those
//! guards are left untouched here.
//!
//! In the browser every WGSL module goes through Tint's robustness transform, which bounds every
//! runtime-sized array index the same way (WebGPU requires a runtime-sized binding to hold at least
//! one element, so `max(len, 1u)` is a no-op there). Dropping our copy is therefore equivalent
//! under Tint and removes the clamp, its `arrayLength` / `max` / `- 1u` temporaries and their lets
//! from the emitted WGSL.
//!
//! Kept on purpose:
//! * `select(0u, ..)` / `if (i < len)` zero-OOB guards (D3D12/RDNA2 semantics).
//! * Clamps on fixed-size arrays (`min(i, N - 1u)`): a constant out-of-range index would turn into
//!   a WGSL shader-creation error once the clamp is gone.
//! * Clamps inside `pg6_ro_pack_*` helper calls: the packed buffer is shared by several slots, so
//!   the clamp keeps a read inside its own slot, which Tint cannot know about.
//! * Value clamps (`clamp(x, lo, hi)`, texel/mip/layer clamps), which change results, not just
//!   memory safety.

use naga::{
    AddressSpace, Arena, ArraySize, BinaryOperator, Expression, Function, GlobalVariable, Handle,
    Literal, MathFunction, Module, Type, TypeInner, UniqueArena,
};

use super::IrOptStats;
use super::compact::compact_live_expressions_and_emits;

/// Canonical identity of a runtime-sized `AddressSpace::Storage` array pointer: either a bare
/// `var<storage> buf: array<T>` or a struct-wrapped `var<storage> s: S` field `s.arr: array<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StorageArrayTarget {
    Direct(Handle<GlobalVariable>),
    StructField {
        global: Handle<GlobalVariable>,
        field: u32,
    },
}

#[inline]
fn is_ro_pack_name(name: Option<&str>) -> bool {
    name.is_some_and(|n| n.starts_with("pg6_ro_pack"))
}

/// Rewrite `buf[min(i, max(arrayLength(&buf), 1u) - 1u)]` and
/// `s.arr[min(i, max(arrayLength(&s.arr), 1u) - 1u)]` to `buf[i]` / `s.arr[i]` for every
/// runtime-sized `AddressSpace::Storage` array (excluding `pg6_ro_pack`) in every function and
/// entry point, then drop the dead temporaries. Returns the number of accesses rewritten.
pub fn drop_tint_redundant_index_clamps(module: &mut Module) -> usize {
    let types = &module.types;
    let globals = &module.global_variables;
    let mut total = 0;
    for (_, func) in module.functions.iter_mut() {
        if is_ro_pack_name(func.name.as_deref()) {
            continue;
        }
        total += drop_in_function(func, types, globals);
    }
    for ep in module.entry_points.iter_mut() {
        if is_ro_pack_name(ep.function.name.as_deref()) {
            continue;
        }
        total += drop_in_function(&mut ep.function, types, globals);
    }
    total
}

fn drop_in_function(
    func: &mut Function,
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
) -> usize {
    let mut rewrites = Vec::new();
    for (h, expr) in func.expressions.iter() {
        if let Expression::Access { base, index } = *expr
            && let Some(target) = storage_runtime_array_target(func, types, globals, base)
            && let Some(raw) = unclamped_index(func, types, globals, index, target)
        {
            rewrites.push((h, base, raw));
        }
    }
    for &(h, base, index) in &rewrites {
        func.expressions[h] = Expression::Access { base, index };
    }
    if !rewrites.is_empty() {
        compact_live_expressions_and_emits(func, &mut IrOptStats::default());
    }
    rewrites.len()
}

/// Resolve `h` to a runtime-sized `AddressSpace::Storage` array target (direct global or
/// struct-member `AccessIndex`), strictly excluding `pg6_ro_pack`, non-Storage globals, and
/// fixed-size arrays.
fn storage_runtime_array_target(
    func: &Function,
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    h: Handle<Expression>,
) -> Option<StorageArrayTarget> {
    match func.expressions[h] {
        Expression::GlobalVariable(g) => {
            let gv = &globals[g];
            if !matches!(gv.space, AddressSpace::Storage { .. })
                || is_ro_pack_name(gv.name.as_deref())
            {
                return None;
            }
            matches!(
                types[gv.ty].inner,
                TypeInner::Array {
                    size: ArraySize::Dynamic,
                    ..
                }
            )
            .then_some(StorageArrayTarget::Direct(g))
        }
        Expression::AccessIndex { base, index } => {
            let Expression::GlobalVariable(g) = func.expressions[base] else {
                return None;
            };
            let gv = &globals[g];
            if !matches!(gv.space, AddressSpace::Storage { .. })
                || is_ro_pack_name(gv.name.as_deref())
            {
                return None;
            }
            let TypeInner::Struct { ref members, .. } = types[gv.ty].inner else {
                return None;
            };
            let member = members.get(index as usize)?;
            matches!(
                types[member.ty].inner,
                TypeInner::Array {
                    size: ArraySize::Dynamic,
                    ..
                }
            )
            .then_some(StorageArrayTarget::StructField {
                global: g,
                field: index,
            })
        }
        _ => None,
    }
}

fn is_u32(func: &Function, h: Handle<Expression>, v: u32) -> bool {
    matches!(func.expressions[h], Expression::Literal(Literal::U32(x)) if x == v)
}

/// `Some(i)` when `index` is `min(i, max(arrayLength(&target), 1u) - 1u)` (either operand order).
fn unclamped_index(
    func: &Function,
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    index: Handle<Expression>,
    target: StorageArrayTarget,
) -> Option<Handle<Expression>> {
    let Expression::Math {
        fun: MathFunction::Min,
        arg,
        arg1: Some(arg1),
        arg2: None,
        arg3: None,
    } = func.expressions[index]
    else {
        return None;
    };
    if is_last_index_of(func, types, globals, arg1, target) {
        Some(arg)
    } else if is_last_index_of(func, types, globals, arg, target) {
        Some(arg1)
    } else {
        None
    }
}

/// `max(arrayLength(&target), 1u) - 1u`
fn is_last_index_of(
    func: &Function,
    types: &UniqueArena<Type>,
    globals: &Arena<GlobalVariable>,
    h: Handle<Expression>,
    target: StorageArrayTarget,
) -> bool {
    let Expression::Binary {
        op: BinaryOperator::Subtract,
        left,
        right,
    } = func.expressions[h]
    else {
        return false;
    };
    if !is_u32(func, right, 1) {
        return false;
    }
    let Expression::Math {
        fun: MathFunction::Max,
        arg,
        arg1: Some(arg1),
        arg2: None,
        arg3: None,
    } = func.expressions[left]
    else {
        return false;
    };
    let len = if is_u32(func, arg1, 1) {
        arg
    } else if is_u32(func, arg, 1) {
        arg1
    } else {
        return false;
    };
    matches!(
        func.expressions[len],
        Expression::ArrayLength(p) if storage_runtime_array_target(func, types, globals, p) == Some(target)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::{
        AddressSpace, Block, EntryPoint, Range, ResourceBinding, Scalar, ShaderStage, Span,
        Statement, StorageAccess, Type,
    };

    /// `@compute fn main(@builtin(local_invocation_index) i: u32)` with `out[0] = src[clamped i]`,
    /// optionally also guarded `select(0u, .., i < arrayLength(&src))`.
    fn module_with_clamped_load(zero_oob: bool) -> Module {
        let mut m = Module::default();
        let u32_ty = m.types.insert(
            Type {
                name: None,
                inner: TypeInner::Scalar(Scalar::U32),
            },
            Span::UNDEFINED,
        );
        let arr = m.types.insert(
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
        let mut global = |name: &str, binding: u32, access: StorageAccess| {
            m.global_variables.append(
                GlobalVariable {
                    name: Some(name.into()),
                    space: AddressSpace::Storage { access },
                    binding: Some(ResourceBinding { group: 0, binding }),
                    ty: arr,
                    init: None,
                    memory_decorations: naga::MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            )
        };
        let src = global("src", 0, StorageAccess::LOAD);
        let out = global("out", 1, StorageAccess::LOAD | StorageAccess::STORE);
        let mut f = Function {
            arguments: vec![naga::FunctionArgument {
                name: Some("i".into()),
                ty: u32_ty,
                binding: Some(naga::Binding::BuiltIn(naga::BuiltIn::LocalInvocationIndex)),
            }],
            ..Function::default()
        };
        let e = &mut f.expressions;
        let i = e.append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let src_p = e.append(Expression::GlobalVariable(src), Span::UNDEFINED);
        let out_p = e.append(Expression::GlobalVariable(out), Span::UNDEFINED);
        let one = e.append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
        let zero = e.append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        let first = e.append(Expression::ArrayLength(src_p), Span::UNDEFINED);
        let len_max = e.append(
            Expression::Math {
                fun: MathFunction::Max,
                arg: first,
                arg1: Some(one),
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        let last = e.append(
            Expression::Binary {
                op: BinaryOperator::Subtract,
                left: len_max,
                right: one,
            },
            Span::UNDEFINED,
        );
        let safe = e.append(
            Expression::Math {
                fun: MathFunction::Min,
                arg: i,
                arg1: Some(last),
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        let ptr = e.append(
            Expression::Access {
                base: src_p,
                index: safe,
            },
            Span::UNDEFINED,
        );
        let word = e.append(Expression::Load { pointer: ptr }, Span::UNDEFINED);
        let mut value = word;
        let emit_end;
        if zero_oob {
            let in_bounds = e.append(
                Expression::Binary {
                    op: BinaryOperator::Less,
                    left: i,
                    right: first,
                },
                Span::UNDEFINED,
            );
            value = e.append(
                Expression::Select {
                    condition: in_bounds,
                    accept: word,
                    reject: zero,
                },
                Span::UNDEFINED,
            );
            emit_end = value;
        } else {
            emit_end = word;
        }
        let dst = e.append(
            Expression::Access {
                base: out_p,
                index: zero,
            },
            Span::UNDEFINED,
        );
        let mut body = Block::new();
        body.push(
            Statement::Emit(Range::new_from_bounds(first, emit_end)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Emit(Range::new_from_bounds(dst, dst)),
            Span::UNDEFINED,
        );
        body.push(
            Statement::Store {
                pointer: dst,
                value,
            },
            Span::UNDEFINED,
        );
        f.body = body;
        m.entry_points.push(EntryPoint {
            name: "main".into(),
            stage: ShaderStage::Compute,
            early_depth_test: None,
            workgroup_size: [64, 1, 1],
            workgroup_size_overrides: None,
            function: f,
            mesh_info: None,
            task_payload: None,
            incoming_ray_payload: None,
        });
        m
    }

    fn validated_wgsl(m: &Module) -> String {
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(m)
        .expect("module must validate");
        naga::back::wgsl::write_string(m, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emission")
    }

    #[test]
    fn drops_runtime_array_clamp_and_its_temporaries() {
        let mut m = module_with_clamped_load(false);
        assert!(validated_wgsl(&m).contains("min("));
        assert_eq!(drop_tint_redundant_index_clamps(&mut m), 1);
        let wgsl = validated_wgsl(&m);
        assert!(wgsl.contains("src[i]"), "{wgsl}");
        assert!(
            !wgsl.contains("min(") && !wgsl.contains("arrayLength"),
            "{wgsl}"
        );
    }

    #[test]
    fn keeps_zero_oob_guard() {
        let mut m = module_with_clamped_load(true);
        assert_eq!(drop_tint_redundant_index_clamps(&mut m), 1);
        let wgsl = validated_wgsl(&m);
        assert!(!wgsl.contains("min("), "{wgsl}");
        assert!(
            wgsl.contains("select(0u, ") && wgsl.contains("arrayLength((&src))"),
            "{wgsl}"
        );
    }

    #[test]
    fn ignores_clamp_against_another_buffer() {
        let mut m = module_with_clamped_load(false);
        let f = &mut m.entry_points[0].function;
        let other = m.global_variables.iter().nth(1).map(|(h, _)| h).unwrap();
        let (h, _) = f
            .expressions
            .iter()
            .find(|(_, e)| matches!(e, Expression::ArrayLength(_)))
            .unwrap();
        let p = f
            .expressions
            .iter()
            .find(|(_, e)| matches!(e, Expression::GlobalVariable(g) if *g == other))
            .unwrap()
            .0;
        f.expressions[h] = Expression::ArrayLength(p);
        assert_eq!(drop_tint_redundant_index_clamps(&mut m), 0);
        assert!(validated_wgsl(&m).contains("min("));
    }
}
