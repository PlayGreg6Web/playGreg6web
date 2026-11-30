//! Pass 4: Intra-block Common Subexpression Elimination (CSE) for pure expressions and
//! immutable read-only global loads (`#2164`, `#2178`).

use std::collections::HashMap;

use naga::{
    BinaryOperator, Block, Constant, Expression, Function, GlobalVariable, Handle, Literal,
    LocalVariable, MathFunction, Override, RelationalFunction, ScalarKind, Statement,
    SwizzleComponent, Type, TypeInner, UnaryOperator, VectorSize,
};

use super::ir_helpers::{
    is_immutable_readonly_global, remap_block_exprs, remap_expr_children, resolve_remap,
};
use super::type_infer::{infer_all_expr_types, value_shape};
use super::{IrOptStats, ModuleContext};

/// Canonical operand identity for CSE keys: merges duplicate pre-emitted handles (`Literal`,
/// `Constant`, `Override`, `ZeroValue`, `FunctionArgument`, `GlobalVariable`, `LocalVariable`)
/// while preserving bit-exact IEEE-754 float representations (`-0.0` != `+0.0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum CseOperand {
    Handle(Handle<Expression>),
    LitF64(u64),
    LitF32(u32),
    LitF16(u16),
    LitU32(u32),
    LitI32(i32),
    LitU16(u16),
    LitI16(i16),
    LitU64(u64),
    LitI64(i64),
    LitBool(bool),
    LitAbstractInt(i64),
    LitAbstractFloat(u64),
    Constant(Handle<Constant>),
    Override(Handle<Override>),
    ZeroValue(Handle<Type>),
    FunctionArgument(u32),
    GlobalVariable(Handle<GlobalVariable>),
    LocalVariable(Handle<LocalVariable>),
}

/// Canonical step along a read-only global pointer chain (`AccessIndex` / `Access`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum PtrStep {
    Index(u32),
    Dynamic(CseOperand),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CseKey {
    Access {
        base: CseOperand,
        index: CseOperand,
    },
    AccessIndex {
        base: CseOperand,
        index: u32,
    },
    Splat {
        size: VectorSize,
        value: CseOperand,
    },
    Swizzle {
        size: VectorSize,
        vector: CseOperand,
        pattern: [u8; 4],
    },
    Compose {
        ty: Handle<Type>,
        components: Vec<CseOperand>,
    },
    Unary {
        op: UnaryOperator,
        expr: CseOperand,
    },
    Binary {
        op: BinaryOperator,
        left: CseOperand,
        right: CseOperand,
    },
    Select {
        condition: CseOperand,
        accept: CseOperand,
        reject: CseOperand,
    },
    Relational {
        fun: RelationalFunction,
        argument: CseOperand,
    },
    Math {
        fun: MathFunction,
        arg: CseOperand,
        arg1: Option<CseOperand>,
        arg2: Option<CseOperand>,
        arg3: Option<CseOperand>,
    },
    As {
        expr: CseOperand,
        kind: ScalarKind,
        convert: Option<u8>,
    },
    /// Immutable `Load` from a read-only `@group/@binding` global (`Uniform` or `Storage(LOAD)`)
    /// along a canonical pure pointer chain (`GlobalVariable` + `AccessIndex`/`Access` steps).
    ReadOnlyLoad {
        global: Handle<GlobalVariable>,
        steps: Vec<PtrStep>,
    },
}

fn canonicalize_cse_operand(func: &Function, h: Handle<Expression>) -> CseOperand {
    match func.expressions[h] {
        Expression::Literal(lit) => match lit {
            Literal::F64(v) => CseOperand::LitF64(v.to_bits()),
            Literal::F32(v) => CseOperand::LitF32(v.to_bits()),
            Literal::F16(v) => CseOperand::LitF16(v.to_bits()),
            Literal::U32(v) => CseOperand::LitU32(v),
            Literal::I32(v) => CseOperand::LitI32(v),
            Literal::U16(v) => CseOperand::LitU16(v),
            Literal::I16(v) => CseOperand::LitI16(v),
            Literal::U64(v) => CseOperand::LitU64(v),
            Literal::I64(v) => CseOperand::LitI64(v),
            Literal::Bool(v) => CseOperand::LitBool(v),
            Literal::AbstractInt(v) => CseOperand::LitAbstractInt(v),
            Literal::AbstractFloat(v) => CseOperand::LitAbstractFloat(v.to_bits()),
        },
        Expression::Constant(c) => CseOperand::Constant(c),
        Expression::Override(o) => CseOperand::Override(o),
        Expression::ZeroValue(ty) => CseOperand::ZeroValue(ty),
        Expression::FunctionArgument(idx) => CseOperand::FunctionArgument(idx),
        Expression::GlobalVariable(g) => CseOperand::GlobalVariable(g),
        Expression::LocalVariable(lv) => CseOperand::LocalVariable(lv),
        _ => CseOperand::Handle(h),
    }
}

/// Returns `true` iff `(left op right) == (right op left)` is provably bit-exact and type-preserving
/// (strictly matching integer or boolean scalar/vector operands; never floats or matrices).
fn is_safe_commutative_cse_op(
    op: BinaryOperator,
    left: Handle<Expression>,
    right: Handle<Expression>,
    resolved: &[Option<TypeInner>],
) -> bool {
    let (Some(lt), Some(rt)) = (resolved[left.index()].as_ref(), resolved[right.index()].as_ref())
    else {
        return false;
    };
    if lt != rt {
        return false;
    }
    let Some((_, scalar)) = value_shape(lt) else {
        return false;
    };
    match op {
        BinaryOperator::Add
        | BinaryOperator::Multiply
        | BinaryOperator::And
        | BinaryOperator::InclusiveOr
        | BinaryOperator::ExclusiveOr => matches!(scalar.kind, ScalarKind::Uint | ScalarKind::Sint),
        BinaryOperator::Equal | BinaryOperator::NotEqual => {
            matches!(
                scalar.kind,
                ScalarKind::Uint | ScalarKind::Sint | ScalarKind::Bool
            )
        }
        _ => false,
    }
}

/// Canonicalize a pointer chain rooted in an immutable read-only global (`AddressSpace::Uniform`
/// or `AddressSpace::Storage { access: StorageAccess::LOAD }`) with pure `AccessIndex`/`Access`
/// index steps. Returns `None` for any mutable global (`Storage` with `STORE`, `WorkGroup`,
/// `Private`), local variable, or non-chain pointer.
fn canonicalize_readonly_ptr_chain(
    ctx: &ModuleContext<'_>,
    func: &Function,
    ptr: Handle<Expression>,
    remap: &[Handle<Expression>],
) -> Option<(Handle<GlobalVariable>, Vec<PtrStep>)> {
    const MAX_CHAIN_DEPTH: usize = 64;
    let mut cur = resolve_remap(remap, ptr);
    let mut steps: Vec<PtrStep> = Vec::new();
    for _ in 0..MAX_CHAIN_DEPTH {
        match func.expressions[cur] {
            Expression::GlobalVariable(g) => {
                if is_immutable_readonly_global(&ctx.global_variables[g]) {
                    steps.reverse();
                    return Some((g, steps));
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                steps.push(PtrStep::Index(index));
                cur = resolve_remap(remap, base);
            }
            Expression::Access { base, index } => {
                let r_idx = resolve_remap(remap, index);
                let step = match func.expressions[r_idx] {
                    Expression::Literal(Literal::U32(k)) => PtrStep::Index(k),
                    _ => PtrStep::Dynamic(canonicalize_cse_operand(func, r_idx)),
                };
                steps.push(step);
                cur = resolve_remap(remap, base);
            }
            _ => return None,
        }
    }
    None
}

fn build_cse_key(
    ctx: &ModuleContext<'_>,
    h: Handle<Expression>,
    func: &Function,
    resolved: &[Option<TypeInner>],
    remap: &[Handle<Expression>],
) -> Option<CseKey> {
    let op_of = |c: Handle<Expression>| canonicalize_cse_operand(func, resolve_remap(remap, c));
    match &func.expressions[h] {
        // Value-typed `Access`/`AccessIndex` only — never CSE pointer / `ValuePointer` accesses,
        // because baking a `ValuePointer` (e.g. `&vec.x`) into a WGSL `let` is illegal in WGSL.
        Expression::Access { base, index } => {
            match resolved[h.index()].as_ref()? {
                TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. } => return None,
                _ => {}
            }
            Some(CseKey::Access {
                base: op_of(*base),
                index: op_of(*index),
            })
        }
        Expression::AccessIndex { base, index } => {
            match resolved[h.index()].as_ref()? {
                TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. } => return None,
                _ => {}
            }
            Some(CseKey::AccessIndex {
                base: op_of(*base),
                index: *index,
            })
        }
        Expression::Splat { size, value } => Some(CseKey::Splat {
            size: *size,
            value: op_of(*value),
        }),
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => {
            // Canonicalize unused trailing pattern lanes past `size`.
            let mut norm_pattern = [0u8; 4];
            let count = *size as usize;
            for i in 0..count {
                norm_pattern[i] = match pattern[i] {
                    SwizzleComponent::X => 0,
                    SwizzleComponent::Y => 1,
                    SwizzleComponent::Z => 2,
                    SwizzleComponent::W => 3,
                };
            }
            Some(CseKey::Swizzle {
                size: *size,
                vector: op_of(*vector),
                pattern: norm_pattern,
            })
        }
        Expression::Compose { ty, components } => Some(CseKey::Compose {
            ty: *ty,
            components: components.iter().map(|&c| op_of(c)).collect(),
        }),
        Expression::Unary { op, expr } => Some(CseKey::Unary {
            op: *op,
            expr: op_of(*expr),
        }),
        Expression::Binary { op, left, right } => {
            let rl = resolve_remap(remap, *left);
            let rr = resolve_remap(remap, *right);
            let lop = canonicalize_cse_operand(func, rl);
            let rop = canonicalize_cse_operand(func, rr);
            let (a, b) = if is_safe_commutative_cse_op(*op, rl, rr, resolved) && rop < lop {
                (rop, lop)
            } else {
                (lop, rop)
            };
            Some(CseKey::Binary {
                op: *op,
                left: a,
                right: b,
            })
        }
        Expression::Select {
            condition,
            accept,
            reject,
        } => Some(CseKey::Select {
            condition: op_of(*condition),
            accept: op_of(*accept),
            reject: op_of(*reject),
        }),
        Expression::Relational { fun, argument } => Some(CseKey::Relational {
            fun: *fun,
            argument: op_of(*argument),
        }),
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => Some(CseKey::Math {
            fun: *fun,
            arg: op_of(*arg),
            arg1: arg1.map(op_of),
            arg2: arg2.map(op_of),
            arg3: arg3.map(op_of),
        }),
        Expression::As {
            expr,
            kind,
            convert,
        } => Some(CseKey::As {
            expr: op_of(*expr),
            kind: *kind,
            convert: *convert,
        }),
        // Immutable read-only `@group/@binding` global loads (`Uniform` / `Storage(LOAD)` only!).
        Expression::Load { pointer } => {
            let (global, steps) = canonicalize_readonly_ptr_chain(ctx, func, *pointer, remap)?;
            Some(CseKey::ReadOnlyLoad { global, steps })
        }
        // Never CSE mutable loads, texture ops, derivatives, statement results, or pre-emitted handles.
        _ => None,
    }
}

struct CseContext<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a Function,
    resolved: &'a [Option<TypeInner>],
    table: HashMap<CseKey, Handle<Expression>>,
    undo_stack: Vec<CseKey>,
    remap: Vec<Handle<Expression>>,
    cse_dropped: Vec<Handle<Expression>>,
    readonly_loads_dropped: Vec<Handle<Expression>>,
}

impl CseContext<'_> {
    fn pop_to_mark(&mut self, mark: usize) {
        while self.undo_stack.len() > mark {
            if let Some(key) = self.undo_stack.pop() {
                self.table.remove(&key);
            }
        }
    }

    fn walk_scoped(&mut self, block: &Block, cf_depth: usize, stats: &mut IrOptStats) {
        let mark = self.undo_stack.len();
        walk_cse_block(block, self, cf_depth, mark, stats);
        self.pop_to_mark(mark);
    }
}

fn walk_cse_block(
    block: &Block,
    cctx: &mut CseContext<'_>,
    cf_depth: usize,
    scope_mark: usize,
    stats: &mut IrOptStats,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    if let Some(key) =
                        build_cse_key(cctx.ctx, h, cctx.func, cctx.resolved, &cctx.remap)
                    {
                        if let Some(&canon) = cctx.table.get(&key) {
                            if canon != h && canon.index() < h.index() {
                                cctx.remap[h.index()] = canon;
                                if matches!(key, CseKey::ReadOnlyLoad { .. }) {
                                    cctx.readonly_loads_dropped.push(h);
                                    stats.readonly_loads_cse += 1;
                                } else {
                                    cctx.cse_dropped.push(h);
                                    stats.cse_eliminated += 1;
                                }
                            }
                        } else {
                            cctx.table.insert(key.clone(), h);
                            cctx.undo_stack.push(key);
                        }
                    }
                }
            }
            Statement::ControlBarrier(_) if cf_depth > 0 => {
                // Inside nested control flow, a subsequent `split_paired_branch_barriers` pass
                // may split the branch at this barrier into two separate lexical blocks. Pop
                // CSE entries added earlier in this branch arm while keeping dominating outer
                // scope entries intact.
                cctx.pop_to_mark(scope_mark);
            }
            Statement::Block(inner) => {
                cctx.walk_scoped(inner, cf_depth + 1, stats);
            }
            Statement::If { accept, reject, .. } => {
                cctx.walk_scoped(accept, cf_depth + 1, stats);
                cctx.walk_scoped(reject, cf_depth + 1, stats);
            }
            Statement::Switch { cases, .. } => {
                for case in cases {
                    cctx.walk_scoped(&case.body, cf_depth + 1, stats);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                cctx.walk_scoped(body, cf_depth + 1, stats);
                cctx.walk_scoped(continuing, cf_depth + 1, stats);
            }
            _ => {}
        }
    }
}

pub(super) fn eliminate_common_subexpressions(
    ctx: &ModuleContext<'_>,
    func: &mut Function,
    stats: &mut IrOptStats,
) {
    let n = func.expressions.len();
    if n == 0 {
        return;
    }

    let resolved = infer_all_expr_types(ctx, func);
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();

    let (remap, cse_dropped, readonly_loads_dropped) = {
        let mut cctx = CseContext {
            ctx,
            func,
            resolved: &resolved,
            table: HashMap::new(),
            undo_stack: Vec::new(),
            remap: handles.clone(),
            cse_dropped: Vec::new(),
            readonly_loads_dropped: Vec::new(),
        };
        walk_cse_block(&func.body, &mut cctx, 0, 0, stats);
        (cctx.remap, cctx.cse_dropped, cctx.readonly_loads_dropped)
    };

    if cse_dropped.is_empty() && readonly_loads_dropped.is_empty() {
        return;
    }

    let flat_remap: Vec<Handle<Expression>> = handles
        .iter()
        .map(|&h| resolve_remap(&remap, h))
        .collect();

    for (_, expr) in func.expressions.iter_mut() {
        remap_expr_children(expr, |c| flat_remap[c.index()]);
    }
    remap_block_exprs(&mut func.body, false, &|h| flat_remap[h.index()]);
    for (_, local) in func.local_variables.iter_mut() {
        if let Some(ref mut init_h) = local.init {
            *init_h = flat_remap[init_h.index()];
        }
    }
    for h in cse_dropped {
        func.named_expressions.shift_remove(&h);
    }
    // Neutralize deduplicated read-only `Load` handles so `collect_live_expressions` and
    // `compact_live_expressions_and_emits` drop both the duplicate `Load` and its dead pointer
    // chain cleanly from `Statement::Emit` and the expression arena.
    for h in readonly_loads_dropped {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
        func.named_expressions.shift_remove(&h);
    }
}
