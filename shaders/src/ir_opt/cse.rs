//! Pass 4: Intra-block Common Subexpression Elimination (CSE) for pure expressions and
//! immutable read-only global loads (`#2164`, `#2178`).

use std::collections::HashMap;

use naga::{
    AddressSpace, BinaryOperator, Block, Constant, Expression, Function, GlobalVariable, Handle,
    Literal, LocalVariable, MathFunction, Override, RelationalFunction, ScalarKind, Statement,
    SwizzleComponent, Type, TypeInner, UnaryOperator, VectorSize,
};

use super::dead_branch::block_always_terminates;
use super::ir_helpers::{
    compute_escaped_locals, compute_local_ptr_origins, compute_uniform_ptr_origins,
    is_immutable_readonly_global, is_pure_expr_node, remap_block_exprs, remap_expr_children,
    resolve_remap, visit_expr_children,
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
    /// Immutable `arrayLength(&storage_buf)` for any `@group/@binding` storage buffer (the buffer's
    /// bound length is constant for the entire dispatch even when its elements are read-write).
    ArrayLength {
        global: Handle<GlobalVariable>,
        fields: Vec<u32>,
    },
    /// Call to a verified pure, side-effect-free runtime helper function (`Statement::Call` +
    /// `Expression::CallResult`) with canonicalized dominating SSA value arguments.
    PureCall {
        callee: Handle<Function>,
        args: Vec<CseOperand>,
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

/// Returns `true` iff `left` and `right` have identical integer scalar/vector types (`u32`/`i32`).
fn are_matching_int_operands(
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
    value_shape(lt)
        .is_some_and(|(_, scalar)| matches!(scalar.kind, ScalarKind::Uint | ScalarKind::Sint))
}

/// Canonicalize a pointer chain rooted in any `AddressSpace::Storage` global with `AccessIndex`
/// struct-field steps (used for `Expression::ArrayLength`, which is dispatch-invariant even on
/// read-write storage buffers).
fn canonicalize_storage_array_length_chain(
    ctx: &ModuleContext<'_>,
    func: &Function,
    ptr: Handle<Expression>,
    remap: &[Handle<Expression>],
) -> Option<(Handle<GlobalVariable>, Vec<u32>)> {
    const MAX_CHAIN_DEPTH: usize = 32;
    let mut cur = resolve_remap(remap, ptr);
    let mut fields: Vec<u32> = Vec::new();
    for _ in 0..MAX_CHAIN_DEPTH {
        match func.expressions[cur] {
            Expression::GlobalVariable(g) => {
                if matches!(ctx.global_variables[g].space, AddressSpace::Storage { .. }) {
                    fields.reverse();
                    return Some((g, fields));
                }
                return None;
            }
            Expression::AccessIndex { base, index } => {
                fields.push(index);
                cur = resolve_remap(remap, base);
            }
            _ => return None,
        }
    }
    None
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
                    Expression::Literal(Literal::I32(k)) if k >= 0 => PtrStep::Index(k as u32),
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
            // Canonicalize `a > b` -> `b < a` and `a >= b` -> `b <= a` strictly for integer types.
            let (norm_op, a, b) = if matches!(
                op,
                BinaryOperator::Greater | BinaryOperator::GreaterEqual
            ) && are_matching_int_operands(rl, rr, resolved)
            {
                let flipped = if *op == BinaryOperator::Greater {
                    BinaryOperator::Less
                } else {
                    BinaryOperator::LessEqual
                };
                (flipped, rop, lop)
            } else if is_safe_commutative_cse_op(*op, rl, rr, resolved) && rop < lop {
                (*op, rop, lop)
            } else {
                (*op, lop, rop)
            };
            Some(CseKey::Binary {
                op: norm_op,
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
        } => {
            // Commutative integer `min(a, b)` / `max(a, b)` canonicalization (NEVER float!).
            if matches!(fun, MathFunction::Min | MathFunction::Max)
                && let (Some(a1), None, None) = (*arg1, *arg2, *arg3)
            {
                let r0 = resolve_remap(remap, *arg);
                let r1 = resolve_remap(remap, a1);
                let op0 = canonicalize_cse_operand(func, r0);
                let op1 = canonicalize_cse_operand(func, r1);
                let (a, b) = if are_matching_int_operands(r0, r1, resolved) && op1 < op0 {
                    (op1, op0)
                } else {
                    (op0, op1)
                };
                return Some(CseKey::Math {
                    fun: *fun,
                    arg: a,
                    arg1: Some(b),
                    arg2: None,
                    arg3: None,
                });
            }
            Some(CseKey::Math {
                fun: *fun,
                arg: op_of(*arg),
                arg1: arg1.map(op_of),
                arg2: arg2.map(op_of),
                arg3: arg3.map(op_of),
            })
        }
        Expression::As {
            expr,
            kind,
            convert,
        } => Some(CseKey::As {
            expr: op_of(*expr),
            kind: *kind,
            convert: *convert,
        }),
        // Immutable `arrayLength(&storage_buf)` across read-only and read-write storage buffers.
        Expression::ArrayLength(ptr) => {
            let (global, fields) = canonicalize_storage_array_length_chain(ctx, func, *ptr, remap)?;
            Some(CseKey::ArrayLength { global, fields })
        }
        // Immutable read-only `@group/@binding` global loads (`Uniform` / `Storage(LOAD)` only!).
        Expression::Load { pointer } => {
            let (global, steps) = canonicalize_readonly_ptr_chain(ctx, func, *pointer, remap)?;
            Some(CseKey::ReadOnlyLoad { global, steps })
        }
        // Never CSE mutable loads, texture ops, derivatives, statement results, or pre-emitted handles.
        _ => None,
    }
}

fn expr_is_wgsl_const_cse(expr: &Expression, is_const: &[bool]) -> bool {
    match expr {
        Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
        Expression::Compose { .. }
        | Expression::Splat { .. }
        | Expression::Swizzle { .. }
        | Expression::AccessIndex { .. }
        | Expression::Select { .. }
        | Expression::As { .. }
        | Expression::Binary { .. }
        | Expression::Unary { .. }
        | Expression::Math { .. }
        | Expression::Relational { .. } => {
            let mut all_const = true;
            visit_expr_children(expr, |c| {
                if !is_const[c.index()] {
                    all_const = false;
                }
            });
            all_const
        }
        _ => false,
    }
}

fn is_value_cse_arg(ty: Option<&TypeInner>) -> bool {
    matches!(
        ty,
        Some(
            TypeInner::Scalar(_)
                | TypeInner::Vector { .. }
                | TypeInner::Matrix { .. }
                | TypeInner::Array { .. }
                | TypeInner::Struct { .. }
        )
    )
}

fn build_pure_call_cse_key(
    ctx: &ModuleContext<'_>,
    callee: Handle<Function>,
    arguments: &[Handle<Expression>],
    result: Handle<Expression>,
    func: &Function,
    resolved: &[Option<TypeInner>],
    remap: &[Handle<Expression>],
) -> Option<CseKey> {
    if !ctx.pure_const_helpers.get(callee.index()).copied().unwrap_or(false) {
        return None;
    }
    if ctx
        .func_has_barrier_or_uniform_op
        .get(callee.index())
        .copied()
        .unwrap_or(true)
    {
        return None;
    }
    if !matches!(func.expressions[result], Expression::CallResult(f) if f == callee) {
        return None;
    }
    let mut args = Vec::with_capacity(arguments.len());
    for &arg in arguments {
        let r_arg = resolve_remap(remap, arg);
        if !is_value_cse_arg(resolved[r_arg.index()].as_ref()) {
            return None;
        }
        args.push(canonicalize_cse_operand(func, r_arg));
    }
    Some(CseKey::PureCall { callee, args })
}

struct CseContext<'a> {
    ctx: &'a ModuleContext<'a>,
    func: &'a Function,
    resolved: &'a [Option<TypeInner>],
    pure: &'a [bool],
    is_const: &'a [bool],
    table: HashMap<CseKey, Handle<Expression>>,
    undo_stack: Vec<CseKey>,
    known_bool: HashMap<Handle<Expression>, bool>,
    bool_undo: Vec<Handle<Expression>>,
    remap: Vec<Handle<Expression>>,
    cse_dropped: Vec<Handle<Expression>>,
    readonly_loads_dropped: Vec<Handle<Expression>>,
    calls_dropped: Vec<Handle<Expression>>,
}

impl CseContext<'_> {
    fn pop_to_mark(&mut self, mark: usize) {
        while self.undo_stack.len() > mark {
            if let Some(key) = self.undo_stack.pop() {
                self.table.remove(&key);
            }
        }
    }

    fn pop_bool_to_mark(&mut self, mark: usize) {
        while self.bool_undo.len() > mark {
            if let Some(h) = self.bool_undo.pop() {
                self.known_bool.remove(&h);
            }
        }
    }

    fn record_bool_fact(&mut self, h: Handle<Expression>, val: bool, depth: usize) {
        if depth >= 4 {
            return;
        }
        let rh = resolve_remap(&self.remap, h);
        if let std::collections::hash_map::Entry::Vacant(entry) = self.known_bool.entry(rh) {
            entry.insert(val);
            self.bool_undo.push(rh);
        }
        match self.func.expressions[rh] {
            Expression::Unary {
                op: UnaryOperator::LogicalNot,
                expr: inner,
            } => self.record_bool_fact(inner, !val, depth + 1),
            Expression::Binary {
                op: BinaryOperator::LogicalAnd,
                left,
                right,
            } if val => {
                self.record_bool_fact(left, true, depth + 1);
                self.record_bool_fact(right, true, depth + 1);
            }
            Expression::Binary {
                op: BinaryOperator::LogicalOr,
                left,
                right,
            } if !val => {
                self.record_bool_fact(left, false, depth + 1);
                self.record_bool_fact(right, false, depth + 1);
            }
            _ => {}
        }
    }

    fn eval_known_bool(&self, h: Handle<Expression>, depth: usize) -> Option<bool> {
        if depth >= 4 {
            return None;
        }
        let rh = resolve_remap(&self.remap, h);
        if let Some(&b) = self.known_bool.get(&rh) {
            return Some(b);
        }
        if let Expression::Unary {
            op: UnaryOperator::LogicalNot,
            expr: inner,
        } = self.func.expressions[rh]
        {
            return self.eval_known_bool(inner, depth + 1).map(|b| !b);
        }
        None
    }

    fn walk_scoped(&mut self, block: &Block, cf_depth: usize, stats: &mut IrOptStats) {
        let mark = self.undo_stack.len();
        let b_mark = self.bool_undo.len();
        walk_cse_block(block, self, cf_depth, mark, stats);
        self.pop_to_mark(mark);
        self.pop_bool_to_mark(b_mark);
    }
}

fn walk_cse_block(
    block: &Block,
    cctx: &mut CseContext<'_>,
    cf_depth: usize,
    scope_mark: usize,
    stats: &mut IrOptStats,
) {
    let block_bool_mark = cctx.bool_undo.len();
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for h in range.clone() {
                    // Path-sensitive `Select` folding when `condition` is provably known from
                    // a dominating `If` branch (only redirecting to non-const runtime arms so
                    // this never introduces a WGSL/Tint const-eval error, and strictly reusing
                    // `Select`'s own already-in-scope operand handles!).
                    if let Expression::Select {
                        condition,
                        accept,
                        reject,
                    } = cctx.func.expressions[h]
                        && let Some(b) = cctx.eval_known_bool(condition, 0)
                    {
                        let (target_raw, discarded_raw) =
                            if b { (accept, reject) } else { (reject, accept) };
                        let target = resolve_remap(&cctx.remap, target_raw);
                        let discarded = resolve_remap(&cctx.remap, discarded_raw);
                        if target != h
                            && target.index() < h.index()
                            && cctx.pure[discarded.index()]
                            && !cctx.is_const[target.index()]
                        {
                            cctx.remap[h.index()] = target;
                            cctx.cse_dropped.push(h);
                            stats.identities_simplified += 1;
                            continue;
                        }
                    }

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
            Statement::Call {
                function,
                arguments,
                result: Some(res),
            } => {
                if let Some(key) = build_pure_call_cse_key(
                    cctx.ctx,
                    *function,
                    arguments,
                    *res,
                    cctx.func,
                    cctx.resolved,
                    &cctx.remap,
                ) {
                    if let Some(&canon) = cctx.table.get(&key) {
                        if canon != *res && canon.index() < res.index() {
                            cctx.remap[res.index()] = canon;
                            cctx.calls_dropped.push(*res);
                            stats.cse_eliminated += 1;
                        }
                    } else {
                        cctx.table.insert(key.clone(), *res);
                        cctx.undo_stack.push(key);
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
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let mark_acc = cctx.undo_stack.len();
                let b_mark_acc = cctx.bool_undo.len();
                cctx.record_bool_fact(*condition, true, 0);
                walk_cse_block(accept, cctx, cf_depth + 1, mark_acc, stats);
                cctx.pop_to_mark(mark_acc);
                cctx.pop_bool_to_mark(b_mark_acc);

                let mark_rej = cctx.undo_stack.len();
                let b_mark_rej = cctx.bool_undo.len();
                cctx.record_bool_fact(*condition, false, 0);
                walk_cse_block(reject, cctx, cf_depth + 1, mark_rej, stats);
                cctx.pop_to_mark(mark_rej);
                cctx.pop_bool_to_mark(b_mark_rej);

                let acc_term = block_always_terminates(accept);
                let rej_term = block_always_terminates(reject);
                if acc_term && !rej_term {
                    cctx.record_bool_fact(*condition, false, 0);
                } else if rej_term && !acc_term {
                    cctx.record_bool_fact(*condition, true, 0);
                }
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
    cctx.pop_bool_to_mark(block_bool_mark);
}

fn drop_cse_calls_in_block(block: &mut Block, dropped_calls: &[bool]) {
    let old_block = std::mem::replace(block, Block::new());
    let mut new_block = Block::with_capacity(old_block.len());
    for (stmt, span) in old_block.span_into_iter() {
        match stmt {
            Statement::Call {
                result: Some(res), ..
            } if dropped_calls[res.index()] => {}
            Statement::Block(mut inner) => {
                drop_cse_calls_in_block(&mut inner, dropped_calls);
                new_block.push(Statement::Block(inner), span);
            }
            Statement::If {
                condition,
                mut accept,
                mut reject,
            } => {
                drop_cse_calls_in_block(&mut accept, dropped_calls);
                drop_cse_calls_in_block(&mut reject, dropped_calls);
                new_block.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch { selector, mut cases } => {
                for c in &mut cases {
                    drop_cse_calls_in_block(&mut c.body, dropped_calls);
                }
                new_block.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                mut body,
                mut continuing,
                break_if,
            } => {
                drop_cse_calls_in_block(&mut body, dropped_calls);
                drop_cse_calls_in_block(&mut continuing, dropped_calls);
                new_block.push(
                    Statement::Loop {
                        body,
                        continuing,
                        break_if,
                    },
                    span,
                );
            }
            other => {
                new_block.push(other, span);
            }
        }
    }
    *block = new_block;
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
    let local_origins = compute_local_ptr_origins(func);
    let escaped_locals = compute_escaped_locals(func, &local_origins);
    let uniform_ptr_origins = compute_uniform_ptr_origins(ctx, func);
    let mut pure = vec![false; n];
    let mut is_const = vec![false; n];
    for (h, expr) in func.expressions.iter() {
        let node_ok = match expr {
            Expression::Load { pointer } => {
                uniform_ptr_origins[pointer.index()]
                    || local_origins[pointer.index()]
                        .is_some_and(|lv| !escaped_locals.contains(&lv))
            }
            other => is_pure_expr_node(other),
        };
        if node_ok {
            let mut all_ok = true;
            visit_expr_children(expr, |c| {
                if !pure[c.index()] {
                    all_ok = false;
                }
            });
            pure[h.index()] = all_ok;
        }
        is_const[h.index()] = expr_is_wgsl_const_cse(expr, &is_const);
    }
    let handles: Vec<Handle<Expression>> = func.expressions.iter().map(|(h, _)| h).collect();

    let (remap, cse_dropped, readonly_loads_dropped, calls_dropped) = {
        let mut cctx = CseContext {
            ctx,
            func,
            resolved: &resolved,
            pure: &pure,
            is_const: &is_const,
            table: HashMap::new(),
            undo_stack: Vec::new(),
            known_bool: HashMap::new(),
            bool_undo: Vec::new(),
            remap: handles.clone(),
            cse_dropped: Vec::new(),
            readonly_loads_dropped: Vec::new(),
            calls_dropped: Vec::new(),
        };
        walk_cse_block(&func.body, &mut cctx, 0, 0, stats);
        (
            cctx.remap,
            cctx.cse_dropped,
            cctx.readonly_loads_dropped,
            cctx.calls_dropped,
        )
    };

    if cse_dropped.is_empty() && readonly_loads_dropped.is_empty() && calls_dropped.is_empty() {
        return;
    }

    if !calls_dropped.is_empty() {
        let mut dropped_calls = vec![false; n];
        for &h in &calls_dropped {
            dropped_calls[h.index()] = true;
        }
        drop_cse_calls_in_block(&mut func.body, &dropped_calls);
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
    // Neutralize deduplicated read-only `Load` and pure `CallResult` handles so
    // `collect_live_expressions` and `compact_live_expressions_and_emits` drop both the duplicate
    // operations and their dead operand trees cleanly from `Statement::Emit` and the arena.
    for h in readonly_loads_dropped.into_iter().chain(calls_dropped) {
        func.expressions[h] = Expression::Literal(Literal::Bool(false));
        func.named_expressions.shift_remove(&h);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use naga::valid::{Capabilities, ValidationFlags, Validator};

    fn parse_and_validate_wgsl(src: &str) -> naga::Module {
        let module = naga::front::wgsl::parse_str(src).expect("WGSL parse must succeed");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&module)
            .expect("input WGSL must validate");
        module
    }

    fn emit_validated_wgsl(module: &naga::Module) -> String {
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(module)
            .expect("optimized Naga module must validate");
        let wgsl = naga::back::wgsl::write_string(
            module,
            &info,
            naga::back::wgsl::WriterFlags::empty(),
        )
        .expect("WGSL write must succeed");
        let reparsed = naga::front::wgsl::parse_str(&wgsl).expect("round-trip WGSL must parse");
        Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&reparsed)
            .expect("round-trip WGSL must validate");
        wgsl
    }

    #[test]
    fn cse_multi_arg_pure_helpers_when_allowlisted_in_context() {
        let src = r#"
@group(0) @binding(0) var<storage, read> src_buf: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst_buf: array<u32>;

fn pg6_perm_b32(a: u32, b: u32, sel: u32) -> u32 {
    return (a & sel) | (b & ~sel);
}

fn pg6_pack_half_pair(v: vec2<f32>) -> u32 {
    return pack2x16float(v);
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let a = src_buf[i];
    let b = src_buf[i + 1u];
    let s = src_buf[i + 2u];
    let p0 = pg6_perm_b32(a, b, s);
    let p1 = pg6_perm_b32(a, b, s);
    let vf = vec2<f32>(bitcast<f32>(p0), bitcast<f32>(p1));
    let h0 = pg6_pack_half_pair(vf);
    let h1 = pg6_pack_half_pair(vf);
    var branch_out: u32 = 0u;
    if (a > 0u) {
        branch_out = pg6_perm_b32(a, b, s + 1u);
    } else {
        branch_out = pg6_perm_b32(a, b, s + 1u);
    }
    dst_buf[i] = p0 + p1 + h0 + h1 + branch_out;
}
"#;
        let mut module = parse_and_validate_wgsl(src);
        let func_ret_types: Vec<Option<Handle<Type>>> = module
            .functions
            .iter()
            .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
            .collect();
        let pure_helpers: Vec<bool> = module
            .functions
            .iter()
            .map(|(_, f)| {
                matches!(
                    f.name.as_deref(),
                    Some("pg6_perm_b32" | "pg6_pack_half_pair")
                )
            })
            .collect();
        let no_barriers = vec![false; module.functions.len()];
        let ctx = ModuleContext {
            types: &module.types,
            constants: &module.constants,
            overrides: &module.overrides,
            global_variables: &module.global_variables,
            func_ret_types: &func_ret_types,
            pure_const_helpers: &pure_helpers,
            func_has_barrier_or_uniform_op: &no_barriers,
            u32_ty: None,
            f32_ty: None,
        };
        let mut stats = IrOptStats::default();
        eliminate_common_subexpressions(&ctx, &mut module.entry_points[0].function, &mut stats);
        super::super::compact::compact_live_expressions_and_emits(
            &mut module.entry_points[0].function,
            &mut stats,
        );
        assert!(stats.cse_eliminated >= 2, "stats: {stats:?}");
        let wgsl = emit_validated_wgsl(&module);
        // 1 outer pg6_perm_b32 (p1 eliminated) + 2 sibling branch calls (NOT CSE'd across if/else) = 3 calls + 1 fn decl = 4 occurrences
        // (Naga's WGSL writer may suffix identifiers ending in digits, e.g. `pg6_perm_b32_`).
        assert_eq!(
            wgsl.matches("pg6_perm_b32").count(),
            4,
            "expected 1 decl + 1 outer + 2 sibling branch calls:\n{wgsl}"
        );
        // 1 pg6_pack_half_pair call (h1 eliminated) + 1 fn decl = 2 occurrences
        assert_eq!(
            wgsl.matches("pg6_pack_half_pair(").count(),
            2,
            "expected 1 decl + 1 call for pg6_pack_half_pair:\n{wgsl}"
        );
    }
}
