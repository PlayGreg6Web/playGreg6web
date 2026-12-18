
use naga::{
    BinaryOperator, Binding, BuiltIn, Expression, Function, FunctionArgument, FunctionResult,
    Handle, Literal, LocalVariable, MathFunction, Module, Range, ScalarKind, Span, Statement,
    SwizzleComponent, Type, TypeInner, UnaryOperator, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::Rdna2Instruction;
use crate::wave_emul::{
    WaveEmulMode, emit_subgroup_ballot, emit_subgroup_broadcast_first, emit_subgroup_shuffle,
    emit_subgroup_shuffle_xor,
};

use super::dpp::DPP_SRC0_SENTINEL;
use super::ir_state::{ConstExprType, IrEmitter};
use super::isa_helpers::{Shift64Kind, checked_vgpr_reg};
use super::sdwa::{SDWA_SRC0_SENTINEL, SDWA_SRC1_SENTINEL, SdwaOperand};
use super::types::is_safe_wgsl_f32_literal;

impl IrEmitter {
    // -- Expression & statement helpers --

    pub(super) fn raw_expr(&mut self, expr: Expression) -> Handle<Expression> {
        self.func.expressions.append(expr, Span::UNDEFINED)
    }

    pub(super) fn emit_expr_raw(&mut self, expr: Expression) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        self.func
            .body
            .push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    }

    #[inline]
    fn is_definitely_runtime_expr(&self, h: Handle<Expression>) -> bool {
        matches!(
            self.func.expressions[h],
            Expression::Load { .. }
                | Expression::FunctionArgument(_)
                | Expression::GlobalVariable(_)
                | Expression::LocalVariable(_)
                | Expression::CallResult(_)
                | Expression::ImageSample { .. }
                | Expression::ImageLoad { .. }
                | Expression::ImageQuery { .. }
                | Expression::ArrayLength(_)
                | Expression::AtomicResult { .. }
                | Expression::SubgroupBallotResult
                | Expression::SubgroupOperationResult { .. }
        )
    }

    pub(super) fn is_const_expr(&self, h: Handle<Expression>) -> bool {
        let mut budget = 64usize;
        self.is_const_expr_bounded(h, &mut budget)
    }

    fn is_const_expr_bounded(&self, h: Handle<Expression>, budget: &mut usize) -> bool {
        if *budget == 0 {
            // Deep pure-const DAG: conservatively treat as const so WGSL const-eval guards trigger
            // without exponential traversal.
            return true;
        }
        *budget -= 1;
        match self.func.expressions[h] {
            Expression::Literal(_) | Expression::Constant(_) | Expression::ZeroValue(_) => true,
            Expression::Unary { expr, .. } | Expression::As { expr, .. } => {
                self.is_const_expr_bounded(expr, budget)
            }
            Expression::Binary { left, right, .. } => {
                !self.is_definitely_runtime_expr(right)
                    && !self.is_definitely_runtime_expr(left)
                    && self.is_const_expr_bounded(left, budget)
                    && self.is_const_expr_bounded(right, budget)
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                !self.is_definitely_runtime_expr(condition)
                    && !self.is_definitely_runtime_expr(accept)
                    && !self.is_definitely_runtime_expr(reject)
                    && self.is_const_expr_bounded(condition, budget)
                    && self.is_const_expr_bounded(accept, budget)
                    && self.is_const_expr_bounded(reject, budget)
            }
            Expression::Splat { value, .. } => self.is_const_expr_bounded(value, budget),
            Expression::Swizzle { vector, .. } => self.is_const_expr_bounded(vector, budget),
            Expression::AccessIndex { base, .. } => self.is_const_expr_bounded(base, budget),
            Expression::Compose { ref components, .. } => {
                components.iter().all(|&c| self.is_const_expr_bounded(c, budget))
            }
            Expression::Math {
                arg,
                arg1,
                arg2,
                arg3,
                ..
            } => {
                !self.is_definitely_runtime_expr(arg)
                    && self.is_const_expr_bounded(arg, budget)
                    && arg1.is_none_or(|a| self.is_const_expr_bounded(a, budget))
                    && arg2.is_none_or(|a| self.is_const_expr_bounded(a, budget))
                    && arg3.is_none_or(|a| self.is_const_expr_bounded(a, budget))
            }
            _ => false,
        }
    }

    /// Fast O(1) check for the guaranteed scalar kind of `h` (works for both scalars and vectors
    /// since `Expression::As { convert: None }` preserves vector dimensionality).
    #[inline]
    fn expr_scalar_kind(&self, h: Handle<Expression>) -> Option<ScalarKind> {
        match self.func.expressions[h] {
            Expression::Literal(Literal::F32(_)) => Some(ScalarKind::Float),
            Expression::Literal(Literal::U32(_)) => Some(ScalarKind::Uint),
            Expression::Literal(Literal::I32(_)) => Some(ScalarKind::Sint),
            Expression::Literal(Literal::Bool(_)) => Some(ScalarKind::Bool),
            Expression::As { kind, .. } => Some(kind),
            Expression::ArrayLength(_) => Some(ScalarKind::Uint),
            Expression::ZeroValue(ty) => match self.module.types[ty].inner {
                TypeInner::Scalar(s) | TypeInner::Vector { scalar: s, .. } => Some(s.kind),
                _ => None,
            },
            Expression::Load { pointer } => {
                if let Expression::LocalVariable(lv) = self.func.expressions[pointer] {
                    match self.module.types[self.func.local_variables[lv].ty].inner {
                        TypeInner::Scalar(s) | TypeInner::Vector { scalar: s, .. } => Some(s.kind),
                        _ => None,
                    }
                } else {
                    None
                }
            }
            Expression::CallResult(f) => self.module.functions[f].result.as_ref().and_then(|r| {
                match self.module.types[r.ty].inner {
                    TypeInner::Scalar(s) | TypeInner::Vector { scalar: s, .. } => Some(s.kind),
                    _ => None,
                }
            }),
            Expression::Math { fun, .. } => match fun {
                MathFunction::Pack2x16float => Some(ScalarKind::Uint),
                MathFunction::Unpack2x16float | MathFunction::Unpack2x16snorm | MathFunction::Unpack2x16unorm | MathFunction::Dot => Some(ScalarKind::Float),
                _ => None,
            },
            _ => None,
        }
    }

    #[inline]
    fn expr_is_scalar_u32(&self, h: Handle<Expression>) -> bool {
        match self.func.expressions[h] {
            Expression::Literal(Literal::U32(_)) | Expression::ArrayLength(_) => true,
            Expression::ZeroValue(ty) => ty == self.types.u32_ty,
            Expression::Load { pointer } => {
                if let Expression::LocalVariable(lv) = self.func.expressions[pointer] {
                    self.func.local_variables[lv].ty == self.types.u32_ty
                } else {
                    false
                }
            }
            Expression::As {
                kind: ScalarKind::Uint,
                expr,
                ..
            } => !matches!(
                self.func.expressions[expr],
                Expression::Compose { .. } | Expression::Splat { .. } | Expression::Swizzle { .. }
            ),
            Expression::CallResult(f) => self.module.functions[f]
                .result
                .as_ref()
                .is_some_and(|r| r.ty == self.types.u32_ty),
            _ => false,
        }
    }

    pub(super) fn const_expr_type(&self, mut h: Handle<Expression>) -> Option<ConstExprType> {
        for _ in 0..64 {
            match self.func.expressions[h] {
                Expression::Literal(Literal::F32(_)) => return Some(ConstExprType::F32),
                Expression::Literal(Literal::U32(_)) => return Some(ConstExprType::U32),
                Expression::Literal(Literal::I32(_)) => return Some(ConstExprType::I32),
                Expression::As { kind, .. } => {
                    return match kind {
                        ScalarKind::Float => Some(ConstExprType::F32),
                        ScalarKind::Uint => Some(ConstExprType::U32),
                        ScalarKind::Sint => Some(ConstExprType::I32),
                        _ => None,
                    };
                }
                Expression::Compose { ty, .. } if ty == self.types.vec2_f32_ty => {
                    return Some(ConstExprType::Vec2F32);
                }
                Expression::Splat {
                    size: VectorSize::Bi,
                    value,
                } => {
                    return (self.const_expr_type(value) == Some(ConstExprType::F32))
                        .then_some(ConstExprType::Vec2F32);
                }
                Expression::Swizzle {
                    size: VectorSize::Bi,
                    vector,
                    ..
                } => {
                    return (self.const_expr_type(vector) == Some(ConstExprType::Vec2F32))
                        .then_some(ConstExprType::Vec2F32);
                }
                Expression::AccessIndex { base, .. } => {
                    return (self.const_expr_type(base) == Some(ConstExprType::Vec2F32))
                        .then_some(ConstExprType::F32);
                }
                Expression::Unary { expr, .. } => h = expr,
                Expression::Binary { op, left, .. } => match op {
                    BinaryOperator::Equal
                    | BinaryOperator::NotEqual
                    | BinaryOperator::Less
                    | BinaryOperator::LessEqual
                    | BinaryOperator::Greater
                    | BinaryOperator::GreaterEqual
                    | BinaryOperator::LogicalAnd
                    | BinaryOperator::LogicalOr => return None,
                    _ => h = left,
                },
                Expression::Select { accept, .. } => h = accept,
                Expression::Math { fun, arg, .. } => match fun {
                    MathFunction::Unpack2x16float | MathFunction::Unpack2x16snorm | MathFunction::Unpack2x16unorm => return Some(ConstExprType::Vec2F32),
                    MathFunction::Pack2x16float => return Some(ConstExprType::U32),
                    MathFunction::Dot => return Some(ConstExprType::F32),
                    _ => h = arg,
                },
                _ => return None,
            }
        }
        None
    }

    pub(super) fn call_helper_1(
        &mut self,
        func_handle: Handle<Function>,
        arg: Handle<Expression>,
    ) -> Handle<Expression> {
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(func_handle), Span::UNDEFINED);
        self.func.body.push(
            Statement::Call {
                function: func_handle,
                arguments: vec![arg],
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    pub(super) fn ensure_helper_u32_to_f32(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_u32_to_f32 {
            return h;
        }
        let mut f = Function {
            name: Some("pg6_u32_bits_to_float".to_string()),
            arguments: vec![FunctionArgument {
                name: Some("x".to_string()),
                ty: self.types.u32_ty,
                binding: None,
            }],
            result: Some(FunctionResult {
                ty: self.types.f32_ty,
                binding: None,
            }),
            ..Function::default()
        };
        let arg = f
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let cast = f.expressions.append(
            Expression::As {
                expr: arg,
                kind: ScalarKind::Float,
                convert: None,
            },
            Span::UNDEFINED,
        );
        f.body
            .push(Statement::Emit(Range::new_from_bounds(cast, cast)), Span::UNDEFINED);
        f.body
            .push(Statement::Return { value: Some(cast) }, Span::UNDEFINED);
        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_u32_to_f32 = Some(h);
        h
    }

    pub(super) fn call_pg6_u32_to_f32(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = self.ensure_helper_u32_to_f32();
        self.call_helper_1(f, arg)
    }

    pub(super) fn ensure_helper_unpack2x16float(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_unpack2x16float {
            return h;
        }
        let mut f = Function {
            name: Some("pg6_unpack_half_pair".to_string()),
            arguments: vec![FunctionArgument {
                name: Some("x".to_string()),
                ty: self.types.u32_ty,
                binding: None,
            }],
            result: Some(FunctionResult {
                ty: self.types.vec2_f32_ty,
                binding: None,
            }),
            ..Function::default()
        };
        let arg = f
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let unpacked = f.expressions.append(
            Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg,
                arg1: None,
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Emit(Range::new_from_bounds(unpacked, unpacked)),
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Return {
                value: Some(unpacked),
            },
            Span::UNDEFINED,
        );
        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_unpack2x16float = Some(h);
        h
    }

    pub(super) fn call_pg6_unpack2x16float(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = self.ensure_helper_unpack2x16float();
        self.call_helper_1(f, arg)
    }

    pub(super) fn ensure_helper_pack2x16float(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_pack2x16float {
            return h;
        }
        let mut f = Function {
            name: Some("pg6_pack_half_pair".to_string()),
            arguments: vec![FunctionArgument {
                name: Some("v".to_string()),
                ty: self.types.vec2_f32_ty,
                binding: None,
            }],
            result: Some(FunctionResult {
                ty: self.types.u32_ty,
                binding: None,
            }),
            ..Function::default()
        };
        let arg = f
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let packed = f.expressions.append(
            Expression::Math {
                fun: MathFunction::Pack2x16float,
                arg,
                arg1: None,
                arg2: None,
                arg3: None,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Emit(Range::new_from_bounds(packed, packed)),
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Return {
                value: Some(packed),
            },
            Span::UNDEFINED,
        );
        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_pack2x16float = Some(h);
        h
    }

    pub(super) fn call_pg6_pack2x16float(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = self.ensure_helper_pack2x16float();
        self.call_helper_1(f, arg)
    }

    /// Lazily emit a compact WGSL helper `fn pg6_byte_perm(s0: u32, s1: u32, s2: u32) -> u32`
    /// implementing GFX10.3 `v_perm_b32` with a 4-iteration loop instead of unrolling 101 Naga
    /// expressions at every call site.
    pub(super) fn ensure_helper_perm_b32(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_perm_b32 {
            return h;
        }
        let u32_ty = self.types.u32_ty;
        let mut f = Function {
            name: Some("pg6_byte_perm".to_string()),
            arguments: vec![
                FunctionArgument {
                    name: Some("s0".to_string()),
                    ty: u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("s1".to_string()),
                    ty: u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("s2".to_string()),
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
        let res_local = f.local_variables.append(
            LocalVariable {
                name: Some("res".to_string()),
                ty: u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        let k_local = f.local_variables.append(
            LocalVariable {
                name: Some("k".to_string()),
                ty: u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );

        let s0 = f
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        let s1 = f
            .expressions
            .append(Expression::FunctionArgument(1), Span::UNDEFINED);
        let s2 = f
            .expressions
            .append(Expression::FunctionArgument(2), Span::UNDEFINED);
        let res_ptr = f
            .expressions
            .append(Expression::LocalVariable(res_local), Span::UNDEFINED);
        let k_ptr = f
            .expressions
            .append(Expression::LocalVariable(k_local), Span::UNDEFINED);

        let lit_u32 = |f: &mut Function, v: u32| {
            f.expressions
                .append(Expression::Literal(Literal::U32(v)), Span::UNDEFINED)
        };
        let emit_in = |f: &mut Function, block: &mut naga::Block, expr: Expression| {
            let h = f.expressions.append(expr, Span::UNDEFINED);
            block.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
            h
        };

        let c0 = lit_u32(&mut f, 0);
        let c1 = lit_u32(&mut f, 1);
        let c2 = lit_u32(&mut f, 2);
        let c3 = lit_u32(&mut f, 3);
        let c4 = lit_u32(&mut f, 4);
        let c8 = lit_u32(&mut f, 8);
        let c12 = lit_u32(&mut f, 12);
        let c15 = lit_u32(&mut f, 15);
        let c31 = lit_u32(&mut f, 31);
        let mask_ff = lit_u32(&mut f, 0xFF);

        // res = 0u; k = 0u;
        f.body.push(
            Statement::Store {
                pointer: res_ptr,
                value: c0,
            },
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Store {
                pointer: k_ptr,
                value: c0,
            },
            Span::UNDEFINED,
        );

        let mut loop_body = naga::Block::new();
        let k_val = emit_in(&mut f, &mut loop_body, Expression::Load { pointer: k_ptr });
        let done = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                left: k_val,
                right: c4,
            },
        );
        let mut brk = naga::Block::new();
        brk.push(Statement::Break, Span::UNDEFINED);
        loop_body.push(
            Statement::If {
                condition: done,
                accept: brk,
                reject: naga::Block::new(),
            },
            Span::UNDEFINED,
        );

        let k_sh = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::Multiply,
                left: k_val,
                right: c8,
            },
        );
        let s2_sh = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: s2,
                right: k_sh,
            },
        );
        let sel = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: s2_sh,
                right: mask_ff,
            },
        );

        // 0..7: byte from s1 (0..3) or s0 (4..7)
        let bit2 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: sel,
                right: c4,
            },
        );
        let from_s0 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: bit2,
                right: c0,
            },
        );
        let src_word = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: from_s0,
                accept: s0,
                reject: s1,
            },
        );
        let lane = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: sel,
                right: c3,
            },
        );
        let lane_sh = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: lane,
                right: c3,
            },
        );
        let b_sh = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: src_word,
                right: lane_sh,
            },
        );
        let b_in = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: b_sh,
                right: mask_ff,
            },
        );

        // 8..11: sign extension of s1[15], s1[31], s0[15], s0[31]
        let sbit1 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: sel,
                right: c2,
            },
        );
        let sign_from_s0 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: sbit1,
                right: c0,
            },
        );
        let sign_word = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: sign_from_s0,
                accept: s0,
                reject: s1,
            },
        );
        let sbit0 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: sel,
                right: c1,
            },
        );
        let sign_hi = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: sbit0,
                right: c0,
            },
        );
        let sign_pos = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: sign_hi,
                accept: c31,
                reject: c15,
            },
        );
        let sign_sh = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::ShiftRight,
                left: sign_word,
                right: sign_pos,
            },
        );
        let sign_lsb = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::And,
                left: sign_sh,
                right: c1,
            },
        );
        let is_neg = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: sign_lsb,
                right: c0,
            },
        );
        let b_sign = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: is_neg,
                accept: mask_ff,
                reject: c0,
            },
        );

        // 12 -> 0x00, >=13 -> 0xFF
        let is_12 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::Equal,
                left: sel,
                right: c12,
            },
        );
        let b_const = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: is_12,
                accept: c0,
                reject: mask_ff,
            },
        );

        let lt8 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::Less,
                left: sel,
                right: c8,
            },
        );
        let lt12 = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::Less,
                left: sel,
                right: c12,
            },
        );
        let b_hi = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: lt12,
                accept: b_sign,
                reject: b_const,
            },
        );
        let byte_v = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Select {
                condition: lt8,
                accept: b_in,
                reject: b_hi,
            },
        );
        let placed = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::ShiftLeft,
                left: byte_v,
                right: k_sh,
            },
        );
        let cur_res = emit_in(&mut f, &mut loop_body, Expression::Load { pointer: res_ptr });
        let next_res = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::InclusiveOr,
                left: cur_res,
                right: placed,
            },
        );
        loop_body.push(
            Statement::Store {
                pointer: res_ptr,
                value: next_res,
            },
            Span::UNDEFINED,
        );
        let next_k = emit_in(
            &mut f,
            &mut loop_body,
            Expression::Binary {
                op: BinaryOperator::Add,
                left: k_val,
                right: c1,
            },
        );
        loop_body.push(
            Statement::Store {
                pointer: k_ptr,
                value: next_k,
            },
            Span::UNDEFINED,
        );

        f.body.push(
            Statement::Loop {
                body: loop_body,
                continuing: naga::Block::new(),
                break_if: None,
            },
            Span::UNDEFINED,
        );

        let final_res = f
            .expressions
            .append(Expression::Load { pointer: res_ptr }, Span::UNDEFINED);
        f.body.push(
            Statement::Emit(Range::new_from_bounds(final_res, final_res)),
            Span::UNDEFINED,
        );
        f.body.push(
            Statement::Return {
                value: Some(final_res),
            },
            Span::UNDEFINED,
        );

        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_perm_b32 = Some(h);
        h
    }

    pub(super) fn call_pg6_byte_perm(
        &mut self,
        s0: Handle<Expression>,
        s1: Handle<Expression>,
        s2: Handle<Expression>,
    ) -> Handle<Expression> {
        let f = self.ensure_helper_perm_b32();
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(f), Span::UNDEFINED);
        self.func.body.push(
            Statement::Call {
                function: f,
                arguments: vec![s0, s1, s2],
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    pub(super) fn ensure_identity_helper(
        module: &mut Module,
        slot: &mut Option<Handle<Function>>,
        name: &str,
        ty: Handle<Type>,
    ) -> Handle<Function> {
        if let Some(h) = *slot {
            return h;
        }
        let mut f = Function {
            name: Some(name.to_string()),
            arguments: vec![FunctionArgument {
                name: Some("x".to_string()),
                ty,
                binding: None,
            }],
            result: Some(FunctionResult { ty, binding: None }),
            ..Function::default()
        };
        let arg = f
            .expressions
            .append(Expression::FunctionArgument(0), Span::UNDEFINED);
        f.body
            .push(Statement::Return { value: Some(arg) }, Span::UNDEFINED);
        let h = module.functions.append(f, Span::UNDEFINED);
        *slot = Some(h);
        h
    }

    pub(super) fn call_pg6_rt_f32(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = Self::ensure_identity_helper(
            &mut self.module,
            &mut self.helper_rt_f32,
            "pg6_runtime_float",
            self.types.f32_ty,
        );
        self.call_helper_1(f, arg)
    }

    pub(super) fn call_pg6_rt_u32(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = Self::ensure_identity_helper(
            &mut self.module,
            &mut self.helper_rt_u32,
            "pg6_runtime_uint",
            self.types.u32_ty,
        );
        self.call_helper_1(f, arg)
    }

    pub(super) fn call_pg6_rt_i32(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = Self::ensure_identity_helper(
            &mut self.module,
            &mut self.helper_rt_i32,
            "pg6_runtime_sint",
            self.types.i32_ty,
        );
        self.call_helper_1(f, arg)
    }

    pub(super) fn call_pg6_rt_vec2_f32(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        let f = Self::ensure_identity_helper(
            &mut self.module,
            &mut self.helper_rt_vec2_f32,
            "pg6_runtime_vec2f",
            self.types.vec2_f32_ty,
        );
        self.call_helper_1(f, arg)
    }

    pub(super) fn wrap_const_runtime(&mut self, arg: Handle<Expression>) -> Handle<Expression> {
        match self.const_expr_type(arg) {
            Some(ConstExprType::F32) => self.call_pg6_rt_f32(arg),
            Some(ConstExprType::U32) => self.call_pg6_rt_u32(arg),
            Some(ConstExprType::I32) => self.call_pg6_rt_i32(arg),
            Some(ConstExprType::Vec2F32) => self.call_pg6_rt_vec2_f32(arg),
            None => arg,
        }
    }

    pub(super) fn emit_expr(&mut self, expr: Expression) -> Handle<Expression> {
        match expr {
            // Fold integer/boolean constant binary ops in Rust (wrapping semantics) so Tint
            // WGSL const-eval never rejects shift/add/sub/mul overflow on literal operands,
            // and guard non-finite float const-eval operations through runtime helpers.
            Expression::Binary { op, left, right } => {
                // Bit-exact same-operand idempotent integer/boolean ops.
                if left == right
                    && matches!(
                        op,
                        BinaryOperator::And
                            | BinaryOperator::InclusiveOr
                            | BinaryOperator::LogicalAnd
                            | BinaryOperator::LogicalOr
                    )
                {
                    return left;
                }
                match (&self.func.expressions[left], &self.func.expressions[right]) {
                    (
                        Expression::Literal(Literal::U32(a)),
                        Expression::Literal(Literal::U32(b)),
                    ) => {
                        let (a, b) = (*a, *b);
                        match op {
                            BinaryOperator::Add => return self.lit_u32(a.wrapping_add(b)),
                            BinaryOperator::Subtract => return self.lit_u32(a.wrapping_sub(b)),
                            BinaryOperator::Multiply => return self.lit_u32(a.wrapping_mul(b)),
                            BinaryOperator::Divide => {
                                return self.lit_u32(if b == 0 { 0 } else { a / b });
                            }
                            BinaryOperator::Modulo => {
                                return self.lit_u32(if b == 0 { 0 } else { a % b });
                            }
                            BinaryOperator::And => return self.lit_u32(a & b),
                            BinaryOperator::InclusiveOr => return self.lit_u32(a | b),
                            BinaryOperator::ExclusiveOr => return self.lit_u32(a ^ b),
                            BinaryOperator::ShiftLeft => {
                                return self.lit_u32(a.wrapping_shl(b & 31));
                            }
                            BinaryOperator::ShiftRight => {
                                return self.lit_u32(a.wrapping_shr(b & 31));
                            }
                            BinaryOperator::Equal => return self.lit_bool(a == b),
                            BinaryOperator::NotEqual => return self.lit_bool(a != b),
                            BinaryOperator::Less => return self.lit_bool(a < b),
                            BinaryOperator::LessEqual => return self.lit_bool(a <= b),
                            BinaryOperator::Greater => return self.lit_bool(a > b),
                            BinaryOperator::GreaterEqual => return self.lit_bool(a >= b),
                            _ => {}
                        }
                    }
                    (
                        Expression::Literal(Literal::I32(a)),
                        Expression::Literal(Literal::U32(b)),
                    ) => {
                        let (a, b) = (*a, *b);
                        match op {
                            BinaryOperator::ShiftLeft => {
                                return self.lit_i32(a.wrapping_shl(b & 31));
                            }
                            BinaryOperator::ShiftRight => {
                                return self.lit_i32(a.wrapping_shr(b & 31));
                            }
                            _ => {}
                        }
                    }
                    (
                        Expression::Literal(Literal::I32(a)),
                        Expression::Literal(Literal::I32(b)),
                    ) => {
                        let (a, b) = (*a, *b);
                        match op {
                            BinaryOperator::Add => return self.lit_i32(a.wrapping_add(b)),
                            BinaryOperator::Subtract => return self.lit_i32(a.wrapping_sub(b)),
                            BinaryOperator::Multiply => return self.lit_i32(a.wrapping_mul(b)),
                            BinaryOperator::Divide => {
                                return self.lit_i32(if b == 0 { 0 } else { a.wrapping_div(b) });
                            }
                            BinaryOperator::Modulo => {
                                return self.lit_i32(if b == 0 { 0 } else { a.wrapping_rem(b) });
                            }
                            BinaryOperator::And => return self.lit_i32(a & b),
                            BinaryOperator::InclusiveOr => return self.lit_i32(a | b),
                            BinaryOperator::ExclusiveOr => return self.lit_i32(a ^ b),
                            BinaryOperator::Equal => return self.lit_bool(a == b),
                            BinaryOperator::NotEqual => return self.lit_bool(a != b),
                            BinaryOperator::Less => return self.lit_bool(a < b),
                            BinaryOperator::LessEqual => return self.lit_bool(a <= b),
                            BinaryOperator::Greater => return self.lit_bool(a > b),
                            BinaryOperator::GreaterEqual => return self.lit_bool(a >= b),
                            _ => {}
                        }
                    }
                    (
                        Expression::Literal(Literal::Bool(a)),
                        Expression::Literal(Literal::Bool(b)),
                    ) => {
                        let (a, b) = (*a, *b);
                        match op {
                            BinaryOperator::LogicalAnd => return self.lit_bool(a && b),
                            BinaryOperator::LogicalOr => return self.lit_bool(a || b),
                            BinaryOperator::Equal => return self.lit_bool(a == b),
                            BinaryOperator::NotEqual => return self.lit_bool(a != b),
                            _ => {}
                        }
                    }
                    (
                        Expression::Literal(Literal::F32(a)),
                        Expression::Literal(Literal::F32(b)),
                    ) => {
                        let (a, b) = (*a, *b);
                        let unsafe_const = match op {
                            BinaryOperator::Add => !(a + b).is_finite(),
                            BinaryOperator::Subtract => !(a - b).is_finite(),
                            BinaryOperator::Multiply => !(a * b).is_finite(),
                            BinaryOperator::Divide => b == 0.0 || !(a / b).is_finite(),
                            BinaryOperator::Modulo => b == 0.0 || !(a % b).is_finite(),
                            _ => false,
                        };
                        if unsafe_const {
                            let rt_left = self.call_pg6_rt_f32(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                    // Single-literal bit-exact integer/bool algebraic identities (never floats).
                    (_, Expression::Literal(Literal::U32(b))) => {
                        let b = *b;
                        match op {
                            BinaryOperator::Add
                            | BinaryOperator::Subtract
                            | BinaryOperator::InclusiveOr
                            | BinaryOperator::ExclusiveOr
                                if b == 0 =>
                            {
                                return left;
                            }
                            BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight
                                if (b & 31) == 0 =>
                            {
                                return left;
                            }
                            BinaryOperator::Multiply | BinaryOperator::Divide if b == 1 => {
                                return left;
                            }
                            BinaryOperator::Multiply if b == 0 && self.expr_is_scalar_u32(left) => {
                                return right;
                            }
                            BinaryOperator::Modulo if b == 1 => {
                                return self.lit_u32(0);
                            }
                            BinaryOperator::Modulo if b > 1 && b.is_power_of_two() => {
                                let mask = self.lit_u32(b - 1);
                                return self.emit_expr(Expression::Binary {
                                    op: BinaryOperator::And,
                                    left,
                                    right: mask,
                                });
                            }
                            BinaryOperator::And if b == u32::MAX => return left,
                            BinaryOperator::And if b == 0 => return right,
                            BinaryOperator::And => {
                                // Collapse chained u32 masks `(y & m1) & m2 -> y & (m1 & m2)`.
                                if let Expression::Binary {
                                    op: BinaryOperator::And,
                                    left: inner_l,
                                    right: inner_r,
                                } = self.func.expressions[left]
                                {
                                    if let Expression::Literal(Literal::U32(m1)) =
                                        self.func.expressions[inner_r]
                                    {
                                        let combined = m1 & b;
                                        if combined == m1 {
                                            return left;
                                        }
                                        let m_lit = self.lit_u32(combined);
                                        return self.emit_expr(Expression::Binary {
                                            op: BinaryOperator::And,
                                            left: inner_l,
                                            right: m_lit,
                                        });
                                    }
                                    if let Expression::Literal(Literal::U32(m1)) =
                                        self.func.expressions[inner_l]
                                    {
                                        let combined = m1 & b;
                                        if combined == m1 {
                                            return left;
                                        }
                                        let m_lit = self.lit_u32(combined);
                                        return self.emit_expr(Expression::Binary {
                                            op: BinaryOperator::And,
                                            left: inner_r,
                                            right: m_lit,
                                        });
                                    }
                                }
                            }
                            BinaryOperator::InclusiveOr if b == u32::MAX => return right,
                            _ => {}
                        }
                        if matches!(
                            op,
                            BinaryOperator::Add
                                | BinaryOperator::Subtract
                                | BinaryOperator::Multiply
                                | BinaryOperator::Divide
                                | BinaryOperator::Modulo
                                | BinaryOperator::ShiftLeft
                                | BinaryOperator::ShiftRight
                        ) && !self.is_definitely_runtime_expr(left)
                            && self.is_const_expr(left)
                        {
                            let rt_left = self.wrap_const_runtime(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                    (Expression::Literal(Literal::U32(a)), _) => {
                        let a = *a;
                        match op {
                            BinaryOperator::Add
                            | BinaryOperator::InclusiveOr
                            | BinaryOperator::ExclusiveOr
                                if a == 0 =>
                            {
                                return right;
                            }
                            BinaryOperator::Multiply if a == 1 => return right,
                            BinaryOperator::Multiply
                                if a == 0 && self.expr_is_scalar_u32(right) =>
                            {
                                return left;
                            }
                            BinaryOperator::And if a == u32::MAX => return right,
                            BinaryOperator::And
                            | BinaryOperator::ShiftLeft
                            | BinaryOperator::ShiftRight
                                if a == 0 =>
                            {
                                return left;
                            }
                            BinaryOperator::InclusiveOr if a == u32::MAX => return left,
                            _ => {}
                        }
                        if matches!(
                            op,
                            BinaryOperator::Add
                                | BinaryOperator::Subtract
                                | BinaryOperator::Multiply
                                | BinaryOperator::Divide
                                | BinaryOperator::Modulo
                                | BinaryOperator::ShiftLeft
                                | BinaryOperator::ShiftRight
                        ) && !self.is_definitely_runtime_expr(right)
                            && self.is_const_expr(right)
                        {
                            let rt_left = self.wrap_const_runtime(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                    (_, Expression::Literal(Literal::I32(b))) => {
                        let b = *b;
                        match op {
                            BinaryOperator::Add
                            | BinaryOperator::Subtract
                            | BinaryOperator::InclusiveOr
                            | BinaryOperator::ExclusiveOr
                                if b == 0 =>
                            {
                                return left;
                            }
                            BinaryOperator::Multiply | BinaryOperator::Divide if b == 1 => {
                                return left;
                            }
                            BinaryOperator::And if b == -1 => return left,
                            BinaryOperator::And if b == 0 => return right,
                            BinaryOperator::InclusiveOr if b == -1 => return right,
                            _ => {}
                        }
                        if matches!(
                            op,
                            BinaryOperator::Add
                                | BinaryOperator::Subtract
                                | BinaryOperator::Multiply
                                | BinaryOperator::Divide
                                | BinaryOperator::Modulo
                                | BinaryOperator::ShiftLeft
                                | BinaryOperator::ShiftRight
                        ) && !self.is_definitely_runtime_expr(left)
                            && self.is_const_expr(left)
                        {
                            let rt_left = self.wrap_const_runtime(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                    (Expression::Literal(Literal::I32(a)), _) => {
                        let a = *a;
                        match op {
                            BinaryOperator::Add
                            | BinaryOperator::InclusiveOr
                            | BinaryOperator::ExclusiveOr
                                if a == 0 =>
                            {
                                return right;
                            }
                            BinaryOperator::Multiply if a == 1 => return right,
                            BinaryOperator::And if a == -1 => return right,
                            BinaryOperator::And
                            | BinaryOperator::ShiftLeft
                            | BinaryOperator::ShiftRight
                                if a == 0 =>
                            {
                                return left;
                            }
                            BinaryOperator::InclusiveOr if a == -1 => return left,
                            _ => {}
                        }
                        if matches!(
                            op,
                            BinaryOperator::Add
                                | BinaryOperator::Subtract
                                | BinaryOperator::Multiply
                                | BinaryOperator::Divide
                                | BinaryOperator::Modulo
                                | BinaryOperator::ShiftLeft
                                | BinaryOperator::ShiftRight
                        ) && !self.is_definitely_runtime_expr(right)
                            && self.is_const_expr(right)
                        {
                            let rt_left = self.wrap_const_runtime(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                    (_, Expression::Literal(Literal::Bool(b))) => {
                        let b = *b;
                        match op {
                            BinaryOperator::LogicalAnd => return if b { left } else { right },
                            BinaryOperator::LogicalOr => return if b { right } else { left },
                            BinaryOperator::Equal if b => return left,
                            BinaryOperator::NotEqual if !b => return left,
                            _ => {}
                        }
                    }
                    (Expression::Literal(Literal::Bool(a)), _) => {
                        let a = *a;
                        match op {
                            BinaryOperator::LogicalAnd => return if a { right } else { left },
                            BinaryOperator::LogicalOr => return if a { left } else { right },
                            BinaryOperator::Equal if a => return right,
                            BinaryOperator::NotEqual if !a => return right,
                            _ => {}
                        }
                    }
                    _ => {
                        if matches!(
                            op,
                            BinaryOperator::Add
                                | BinaryOperator::Subtract
                                | BinaryOperator::Multiply
                                | BinaryOperator::Divide
                                | BinaryOperator::Modulo
                                | BinaryOperator::ShiftLeft
                                | BinaryOperator::ShiftRight
                        ) && !self.is_definitely_runtime_expr(left)
                            && !self.is_definitely_runtime_expr(right)
                            && self.is_const_expr(left)
                            && self.is_const_expr(right)
                        {
                            let rt_left = self.wrap_const_runtime(left);
                            return self.emit_expr_raw(Expression::Binary {
                                op,
                                left: rt_left,
                                right,
                            });
                        }
                    }
                }
                self.emit_expr_raw(Expression::Binary { op, left, right })
            }
            Expression::Unary { op, expr: inner } => {
                match (op, &self.func.expressions[inner]) {
                    (UnaryOperator::BitwiseNot, Expression::Literal(Literal::U32(a))) => {
                        return self.lit_u32(!*a);
                    }
                    (UnaryOperator::BitwiseNot, Expression::Literal(Literal::I32(a))) => {
                        return self.lit_i32(!*a);
                    }
                    (
                        UnaryOperator::BitwiseNot,
                        Expression::Unary {
                            op: UnaryOperator::BitwiseNot,
                            expr: orig,
                        },
                    ) => {
                        return *orig;
                    }
                    (UnaryOperator::Negate, Expression::Literal(Literal::I32(a))) => {
                        return self.lit_i32((*a).wrapping_neg());
                    }
                    (UnaryOperator::LogicalNot, Expression::Literal(Literal::Bool(a))) => {
                        return self.lit_bool(!*a);
                    }
                    (
                        UnaryOperator::LogicalNot,
                        Expression::Unary {
                            op: UnaryOperator::LogicalNot,
                            expr: orig,
                        },
                    ) => {
                        return *orig;
                    }
                    _ => {}
                }
                self.emit_expr_raw(Expression::Unary { op, expr: inner })
            }
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if accept == reject {
                    return accept;
                }
                match self.func.expressions[condition] {
                    Expression::Literal(Literal::Bool(c)) => {
                        return if c { accept } else { reject };
                    }
                    Expression::Unary {
                        op: UnaryOperator::LogicalNot,
                        expr: inner_cond,
                    } => {
                        return self.emit_expr_raw(Expression::Select {
                            condition: inner_cond,
                            accept: reject,
                            reject: accept,
                        });
                    }
                    _ => {}
                }
                self.emit_expr_raw(Expression::Select {
                    condition,
                    accept,
                    reject,
                })
            }
            Expression::As {
                expr: mut inner,
                kind,
                convert,
            } => {
                match convert {
                    None => {
                        // Collapse chained bitcasts `bitcast<T>(bitcast<U>(x))` and identity
                        // bitcasts `bitcast<T>(x_of_T)` (100% bit-exact for all 32-bit patterns
                        // including NaN, -0.0, subnormals, and INT_MIN).
                        // Keep a single `bitcast<u32>(Load)` wrapper intact when reinterpreting as
                        // `i32` so post-lowering `local_forward` + exact round-trip cancellation
                        // can eliminate `bitcast<u32>(bitcast<f32>(u32_val))` on forwarded VGPRs.
                        while let Expression::As {
                            expr: orig,
                            kind: inner_kind,
                            convert: None,
                        } = self.func.expressions[inner]
                        {
                            if inner_kind == kind {
                                return inner;
                            }
                            if self.expr_scalar_kind(orig) == Some(kind) {
                                return orig;
                            }
                            if matches!(self.func.expressions[orig], Expression::Load { .. })
                                && inner_kind == ScalarKind::Uint
                                && kind == ScalarKind::Sint
                            {
                                break;
                            }
                            inner = orig;
                        }
                        if self.expr_scalar_kind(inner) == Some(kind) {
                            return inner;
                        }
                        match (&self.func.expressions[inner], kind) {
                            (Expression::Literal(Literal::U32(bits)), ScalarKind::Float) => {
                                let bits = *bits;
                                let f = f32::from_bits(bits);
                                if is_safe_wgsl_f32_literal(f) {
                                    return self.raw_expr(Expression::Literal(Literal::F32(f)));
                                }
                                return self.call_pg6_u32_to_f32(inner);
                            }
                            (Expression::Literal(Literal::I32(val)), ScalarKind::Float) => {
                                let bits = *val as u32;
                                let f = f32::from_bits(bits);
                                if is_safe_wgsl_f32_literal(f) {
                                    return self.raw_expr(Expression::Literal(Literal::F32(f)));
                                }
                                let u = self.lit_u32(bits);
                                return self.call_pg6_u32_to_f32(u);
                            }
                            (Expression::Literal(Literal::U32(val)), ScalarKind::Sint) => {
                                return self.lit_i32(*val as i32);
                            }
                            (Expression::Literal(Literal::I32(val)), ScalarKind::Uint) => {
                                return self.lit_u32(*val as u32);
                            }
                            (Expression::Literal(Literal::F32(f)), ScalarKind::Uint) => {
                                return self.lit_u32(f.to_bits());
                            }
                            (Expression::Literal(Literal::F32(f)), ScalarKind::Sint) => {
                                return self.lit_i32(f.to_bits() as i32);
                            }
                            _ if kind == ScalarKind::Float && self.is_const_expr(inner) => {
                                let u_arg =
                                    if self.const_expr_type(inner) == Some(ConstExprType::I32) {
                                        self.emit_expr_raw(Expression::As {
                                            expr: inner,
                                            kind: ScalarKind::Uint,
                                            convert: None,
                                        })
                                    } else {
                                        inner
                                    };
                                return self.call_pg6_u32_to_f32(u_arg);
                            }
                            _ => {}
                        }
                    }
                    Some(4) => match (&self.func.expressions[inner], kind) {
                        (Expression::Literal(Literal::F32(f)), ScalarKind::Uint)
                            if !(0.0..4_294_967_296.0).contains(f) =>
                        {
                            let rt = self.call_pg6_rt_f32(inner);
                            return self.emit_expr_raw(Expression::As {
                                expr: rt,
                                kind,
                                convert,
                            });
                        }
                        (Expression::Literal(Literal::F32(f)), ScalarKind::Sint)
                            if !(-2_147_483_648.0..2_147_483_648.0).contains(f) =>
                        {
                            let rt = self.call_pg6_rt_f32(inner);
                            return self.emit_expr_raw(Expression::As {
                                expr: rt,
                                kind,
                                convert,
                            });
                        }
                        _ if matches!(kind, ScalarKind::Uint | ScalarKind::Sint)
                            && self.is_const_expr(inner)
                            && self.const_expr_type(inner) == Some(ConstExprType::F32) =>
                        {
                            let rt = self.call_pg6_rt_f32(inner);
                            return self.emit_expr_raw(Expression::As {
                                expr: rt,
                                kind,
                                convert,
                            });
                        }
                        _ => {}
                    },
                    _ => {}
                }
                self.emit_expr_raw(Expression::As {
                    expr: inner,
                    kind,
                    convert,
                })
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                arg3,
            } => {
                match fun {
                    MathFunction::Unpack2x16float => {
                        if let Expression::Literal(Literal::U32(bits)) =
                            self.func.expressions[arg]
                        {
                            let lo_non_finite = (bits & 0x7C00) == 0x7C00;
                            let hi_non_finite = ((bits >> 16) & 0x7C00) == 0x7C00;
                            if lo_non_finite || hi_non_finite {
                                return self.call_pg6_unpack2x16float(arg);
                            }
                        } else if self.is_const_expr(arg) {
                            return self.call_pg6_unpack2x16float(arg);
                        }
                    }
                    MathFunction::Pack2x16float => {
                        if self.is_const_expr(arg) {
                            return self.call_pg6_pack2x16float(arg);
                        }
                    }
                    MathFunction::ReverseBits => {
                        if let Expression::Literal(Literal::U32(a)) = self.func.expressions[arg] {
                            return self.lit_u32(a.reverse_bits());
                        }
                    }
                    MathFunction::CountOneBits => {
                        if let Expression::Literal(Literal::U32(a)) = self.func.expressions[arg] {
                            return self.lit_u32(a.count_ones());
                        }
                    }
                    MathFunction::CountLeadingZeros => {
                        if let Expression::Literal(Literal::U32(a)) = self.func.expressions[arg] {
                            return self.lit_u32(a.leading_zeros());
                        }
                    }
                    MathFunction::CountTrailingZeros => {
                        if let Expression::Literal(Literal::U32(a)) = self.func.expressions[arg] {
                            return self.lit_u32(a.trailing_zeros());
                        }
                    }
                    MathFunction::Abs => {
                        if let Expression::Literal(Literal::I32(a)) = self.func.expressions[arg] {
                            return self.lit_i32(a.wrapping_abs());
                        }
                    }
                    MathFunction::Min | MathFunction::Max => {
                        if let Some(a1) = arg1 {
                            match (&self.func.expressions[arg], &self.func.expressions[a1]) {
                                (
                                    Expression::Literal(Literal::U32(a)),
                                    Expression::Literal(Literal::U32(b)),
                                ) => {
                                    let res = if fun == MathFunction::Min {
                                        (*a).min(*b)
                                    } else {
                                        (*a).max(*b)
                                    };
                                    return self.lit_u32(res);
                                }
                                (
                                    Expression::Literal(Literal::I32(a)),
                                    Expression::Literal(Literal::I32(b)),
                                ) => {
                                    let res = if fun == MathFunction::Min {
                                        (*a).min(*b)
                                    } else {
                                        (*a).max(*b)
                                    };
                                    return self.lit_i32(res);
                                }
                                _ => {}
                            }
                        }
                    }
                    MathFunction::Clamp => {
                        if let (Some(lo_h), Some(hi_h)) = (arg1, arg2) {
                            match (
                                &self.func.expressions[arg],
                                &self.func.expressions[lo_h],
                                &self.func.expressions[hi_h],
                            ) {
                                (
                                    Expression::Literal(Literal::U32(a)),
                                    Expression::Literal(Literal::U32(lo)),
                                    Expression::Literal(Literal::U32(hi)),
                                ) => {
                                    return self.lit_u32((*a).max(*lo).min(*hi));
                                }
                                (
                                    Expression::Literal(Literal::I32(a)),
                                    Expression::Literal(Literal::I32(lo)),
                                    Expression::Literal(Literal::I32(hi)),
                                ) => {
                                    return self.lit_i32((*a).max(*lo).min(*hi));
                                }
                                (
                                    _,
                                    Expression::Literal(Literal::F32(lo)),
                                    Expression::Literal(Literal::F32(hi)),
                                ) if *lo > *hi || !lo.is_finite() || !hi.is_finite() => {
                                    let rt_lo = self.call_pg6_rt_f32(lo_h);
                                    return self.emit_expr_raw(Expression::Math {
                                        fun,
                                        arg,
                                        arg1: Some(rt_lo),
                                        arg2,
                                        arg3,
                                    });
                                }
                                (
                                    _,
                                    Expression::Literal(Literal::U32(lo)),
                                    Expression::Literal(Literal::U32(hi)),
                                ) if *lo > *hi => {
                                    let rt_lo = self.call_pg6_rt_u32(lo_h);
                                    return self.emit_expr_raw(Expression::Math {
                                        fun,
                                        arg,
                                        arg1: Some(rt_lo),
                                        arg2,
                                        arg3,
                                    });
                                }
                                (
                                    _,
                                    Expression::Literal(Literal::I32(lo)),
                                    Expression::Literal(Literal::I32(hi)),
                                ) if *lo > *hi => {
                                    let rt_lo = self.call_pg6_rt_i32(lo_h);
                                    return self.emit_expr_raw(Expression::Math {
                                        fun,
                                        arg,
                                        arg1: Some(rt_lo),
                                        arg2,
                                        arg3,
                                    });
                                }
                                _ if self.is_const_expr(arg)
                                    && self.is_const_expr(lo_h)
                                    && self.is_const_expr(hi_h) =>
                                {
                                    let rt = self.wrap_const_runtime(arg);
                                    return self.emit_expr_raw(Expression::Math {
                                        fun,
                                        arg: rt,
                                        arg1,
                                        arg2,
                                        arg3,
                                    });
                                }
                                _ => {}
                            }
                        }
                    }
                    MathFunction::InverseSqrt | MathFunction::Log2 => {
                        let needs_rt = match self.func.expressions[arg] {
                            Expression::Literal(Literal::F32(x)) => x <= 0.0 || !x.is_finite(),
                            _ => self.is_const_expr(arg),
                        };
                        if needs_rt {
                            let rt = self.wrap_const_runtime(arg);
                            return self.emit_expr_raw(Expression::Math {
                                fun,
                                arg: rt,
                                arg1,
                                arg2,
                                arg3,
                            });
                        }
                    }
                    MathFunction::Sqrt => {
                        let needs_rt = match self.func.expressions[arg] {
                            Expression::Literal(Literal::F32(x)) => x < 0.0 || !x.is_finite(),
                            _ => self.is_const_expr(arg),
                        };
                        if needs_rt {
                            let rt = self.wrap_const_runtime(arg);
                            return self.emit_expr_raw(Expression::Math {
                                fun,
                                arg: rt,
                                arg1,
                                arg2,
                                arg3,
                            });
                        }
                    }
                    MathFunction::Exp2 => {
                        let needs_rt = match self.func.expressions[arg] {
                            Expression::Literal(Literal::F32(x)) => x >= 128.0 || !x.is_finite(),
                            _ => self.is_const_expr(arg),
                        };
                        if needs_rt {
                            let rt = self.wrap_const_runtime(arg);
                            return self.emit_expr_raw(Expression::Math {
                                fun,
                                arg: rt,
                                arg1,
                                arg2,
                                arg3,
                            });
                        }
                    }
                    MathFunction::Fma => {
                        if let (Some(a1), Some(a2)) = (arg1, arg2)
                            && self.is_const_expr(arg)
                            && self.is_const_expr(a1)
                            && self.is_const_expr(a2)
                        {
                            let needs_rt = match (
                                &self.func.expressions[arg],
                                &self.func.expressions[a1],
                                &self.func.expressions[a2],
                            ) {
                                (
                                    Expression::Literal(Literal::F32(a)),
                                    Expression::Literal(Literal::F32(b)),
                                    Expression::Literal(Literal::F32(c)),
                                ) => !a.mul_add(*b, *c).is_finite(),
                                _ => true,
                            };
                            if needs_rt {
                                let rt = self.wrap_const_runtime(arg);
                                return self.emit_expr_raw(Expression::Math {
                                    fun,
                                    arg: rt,
                                    arg1,
                                    arg2,
                                    arg3,
                                });
                            }
                        }
                    }
                    _ => {}
                }
                self.emit_expr_raw(Expression::Math {
                    fun,
                    arg,
                    arg1,
                    arg2,
                    arg3,
                })
            }
            other => self.emit_expr_raw(other),
        }
    }

    pub(super) fn lit_f32(&mut self, value: f32) -> Handle<Expression> {
        if is_safe_wgsl_f32_literal(value) {
            self.raw_expr(Expression::Literal(Literal::F32(value)))
        } else {
            let bits = self.lit_u32(value.to_bits());
            self.call_pg6_u32_to_f32(bits)
        }
    }

    pub(super) fn lit_f32_from_bits(&mut self, bits: u32) -> Handle<Expression> {
        let f = f32::from_bits(bits);
        if is_safe_wgsl_f32_literal(f) {
            self.raw_expr(Expression::Literal(Literal::F32(f)))
        } else {
            let u = self.lit_u32(bits);
            self.call_pg6_u32_to_f32(u)
        }
    }

    pub(super) fn lit_u32(&mut self, value: u32) -> Handle<Expression> {
        self.raw_expr(Expression::Literal(Literal::U32(value)))
    }

    pub(super) fn lit_i32(&mut self, value: i32) -> Handle<Expression> {
        self.raw_expr(Expression::Literal(Literal::I32(value)))
    }

    pub(super) fn lit_bool(&mut self, value: bool) -> Handle<Expression> {
        self.raw_expr(Expression::Literal(Literal::Bool(value)))
    }

    pub(super) fn bitcast_f32_to_u32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Uint,
            convert: None,
        })
    }

    pub(super) fn bitcast_f32_to_i32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Sint,
            convert: None,
        })
    }

    pub(super) fn bitcast_u32_to_f32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Float,
            convert: None,
        })
    }

    pub(super) fn bitcast_u32_to_i32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Sint,
            convert: None,
        })
    }

    pub(super) fn bitcast_i32_to_u32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Uint,
            convert: None,
        })
    }

    pub(super) fn bitcast_i32_to_f32(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::As {
            expr,
            kind: ScalarKind::Float,
            convert: None,
        })
    }

    pub(super) fn store_local(&mut self, local: Handle<LocalVariable>, value: Handle<Expression>) {
        self.note_local_store_for_exec(local, value);
        let ptr = self.raw_expr(Expression::LocalVariable(local));
        self.func
            .body
            .push(Statement::Store { pointer: ptr, value }, Span::UNDEFINED);
    }

    pub(super) fn load_local(&mut self, local: Handle<LocalVariable>) -> Handle<Expression> {
        let ptr = self.raw_expr(Expression::LocalVariable(local));
        self.emit_expr(Expression::Load { pointer: ptr })
    }

    pub(super) fn load_vgpr_f32(&mut self, reg: u8) -> Handle<Expression> {
        if let Some(&local) = self.vgpr_locals.get(&reg) {
            self.load_local(local)
        } else {
            self.lit_f32(0.0)
        }
    }

    fn store_vgpr_lane_slots_u32(&mut self, reg: u8, val_u32: Handle<Expression>) {
        let Some(slot_len) = self.vgpr_lane_slots.get(&reg).map(Vec::len) else {
            return;
        };
        if slot_len == 0 {
            return;
        }
        if slot_len <= 8 {
            let mut locals = [None; 8];
            for (dst, &(_, lv)) in locals.iter_mut().zip(self.vgpr_lane_slots[&reg].iter()) {
                *dst = Some(lv);
            }
            for slot_local in locals.into_iter().take(slot_len).flatten() {
                self.store_vgpr_local_predicated(slot_local, val_u32);
            }
        } else {
            for i in 0..slot_len {
                let slot_local = self.vgpr_lane_slots[&reg][i].1;
                self.store_vgpr_local_predicated(slot_local, val_u32);
            }
        }
    }

    pub(super) fn store_vgpr_f32(&mut self, reg: u8, val: Handle<Expression>) {
        if let Some(&local) = self.vgpr_locals.get(&reg) {
            self.store_vgpr_local_predicated(local, val);
        }
        if self.vgpr_lane_slots.get(&reg).is_some_and(|s| !s.is_empty()) {
            let u = self.bitcast_f32_to_u32(val);
            self.store_vgpr_lane_slots_u32(reg, u);
        }
    }

    pub(super) fn store_vgpr_u32(&mut self, reg: u8, val: Handle<Expression>) {
        if let Some(&local) = self.vgpr_locals.get(&reg) {
            let f = self.bitcast_u32_to_f32(val);
            self.store_vgpr_local_predicated(local, f);
        }
        self.store_vgpr_lane_slots_u32(reg, val);
    }

    pub(super) fn store_vgpr_i32(&mut self, reg: u8, val: Handle<Expression>) {
        if let Some(&local) = self.vgpr_locals.get(&reg) {
            let f = self.bitcast_i32_to_f32(val);
            self.store_vgpr_local_predicated(local, f);
        }
        if self.vgpr_lane_slots.get(&reg).is_some_and(|s| !s.is_empty()) {
            let u = self.bitcast_i32_to_u32(val);
            self.store_vgpr_lane_slots_u32(reg, u);
        }
    }

    /// Checked VGPR load at `base + offset`: returns `0.0` when `base + offset > 255`.
    pub(super) fn load_vgpr_offset_f32(&mut self, base: u8, offset: u8) -> Handle<Expression> {
        match checked_vgpr_reg(base, offset) {
            Some(reg) => self.load_vgpr_f32(reg),
            None => self.lit_f32(0.0),
        }
    }

    /// Checked VGPR bitcast-to-`u32` load at `base + offset`: returns `0u` when unmapped or `> 255`.
    pub(super) fn load_vgpr_offset_u32(&mut self, base: u8, offset: u8) -> Handle<Expression> {
        match checked_vgpr_reg(base, offset).and_then(|reg| self.vgpr_locals.get(&reg).copied()) {
            Some(local) => {
                let f = self.load_local(local);
                self.bitcast_f32_to_u32(f)
            }
            None => self.lit_u32(0),
        }
    }

    /// Checked VGPR bitcast-to-`i32` load at `base + offset`: returns `0i` when unmapped or `> 255`.
    pub(super) fn load_vgpr_offset_i32(&mut self, base: u8, offset: u8) -> Handle<Expression> {
        match checked_vgpr_reg(base, offset).and_then(|reg| self.vgpr_locals.get(&reg).copied()) {
            Some(local) => {
                let f = self.load_local(local);
                self.bitcast_f32_to_i32(f)
            }
            None => self.lit_i32(0),
        }
    }

    /// Checked VGPR f32 store at `base + offset`: no-op when `base + offset > 255`.
    pub(super) fn store_vgpr_offset_f32(&mut self, base: u8, offset: u8, val: Handle<Expression>) {
        if let Some(reg) = checked_vgpr_reg(base, offset) {
            self.store_vgpr_f32(reg, val);
        }
    }

    /// Checked VGPR u32 store at `base + offset`: no-op when `base + offset > 255`.
    pub(super) fn store_vgpr_offset_u32(&mut self, base: u8, offset: u8, val: Handle<Expression>) {
        if let Some(reg) = checked_vgpr_reg(base, offset) {
            self.store_vgpr_u32(reg, val);
        }
    }

    /// Checked VGPR i32 store at `base + offset`: no-op when `base + offset > 255`.
    pub(super) fn store_vgpr_offset_i32(&mut self, base: u8, offset: u8, val: Handle<Expression>) {
        if let Some(reg) = checked_vgpr_reg(base, offset) {
            self.store_vgpr_i32(reg, val);
        }
    }

    /// Pack an `f32` value into the low 16 bits (`[15:0]`) of `v[reg]` as IEEE-754 `f16`
    /// using core WGSL `pack2x16float`, preserving the upper 16 bits (`[31:16]`).
    pub(super) fn store_vgpr_f16_lo(&mut self, reg: u8, val_f32: Handle<Expression>) {
        let zero = self.lit_f32(0.0);
        let pair = self.emit_expr(Expression::Compose {
            ty: self.types.vec2_f32_ty,
            components: vec![val_f32, zero],
        });
        let packed = self.emit_expr(Expression::Math {
            fun: MathFunction::Pack2x16float,
            arg: pair,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let mask_lo = self.lit_u32(0x0000_FFFF);
        let new_lo = self.emit_expr(Expression::Binary {
            op: BinaryOperator::And,
            left: packed,
            right: mask_lo,
        });
        let old_f = self.load_vgpr_f32(reg);
        let old_u = self.bitcast_f32_to_u32(old_f);
        let mask_hi = self.lit_u32(0xFFFF_0000);
        let preserved_hi = self.emit_expr(Expression::Binary {
            op: BinaryOperator::And,
            left: old_u,
            right: mask_hi,
        });
        let combined = self.emit_expr(Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: preserved_hi,
            right: new_lo,
        });
        self.store_vgpr_u32(reg, combined);
    }

    /// Pack an `f32` value into the high 16 bits (`[31:16]`) of `v[reg]` as IEEE-754 `f16`
    /// using core WGSL `pack2x16float`, preserving the lower 16 bits (`[15:0]`).
    pub(super) fn store_vgpr_f16_hi(&mut self, reg: u8, val_f32: Handle<Expression>) {
        let zero = self.lit_f32(0.0);
        let pair = self.emit_expr(Expression::Compose {
            ty: self.types.vec2_f32_ty,
            components: vec![zero, val_f32],
        });
        let packed = self.emit_expr(Expression::Math {
            fun: MathFunction::Pack2x16float,
            arg: pair,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let mask_hi = self.lit_u32(0xFFFF_0000);
        let new_hi = self.emit_expr(Expression::Binary {
            op: BinaryOperator::And,
            left: packed,
            right: mask_hi,
        });
        let old_f = self.load_vgpr_f32(reg);
        let old_u = self.bitcast_f32_to_u32(old_f);
        let mask_lo = self.lit_u32(0x0000_FFFF);
        let preserved_lo = self.emit_expr(Expression::Binary {
            op: BinaryOperator::And,
            left: old_u,
            right: mask_lo,
        });
        let combined = self.emit_expr(Expression::Binary {
            op: BinaryOperator::InclusiveOr,
            left: preserved_lo,
            right: new_hi,
        });
        self.store_vgpr_u32(reg, combined);
    }

    pub(super) fn load_sgpr_u32(&mut self, reg: u8) -> Handle<Expression> {
        if let Some(&local) = self.sgpr_locals.get(&reg) {
            self.load_local(local)
        } else if reg == 106 {
            self.load_vcc_lo_u32()
        } else if reg == 107 {
            self.load_vcc_hi_u32()
        } else if reg == 124 {
            self.load_m0()
        } else if reg == 126 {
            if self.subgroups_active() && self.exec_local.is_some() {
                self.read_exec_pair().0
            } else {
                self.load_exec()
            }
        } else if reg == 127 && self.subgroups_active() && self.exec_local.is_some() {
            self.read_exec_pair().1
        } else {
            self.lit_u32(0)
        }
    }

    pub(super) fn store_sgpr_u32(&mut self, reg: u8, val: Handle<Expression>) {
        if reg <= 107 { self.tsharp_dims.wave_ballot_sgprs &= !(1u128 << reg); self.tsharp_dims.wave_lane_idx_sgprs &= !(1u128 << reg); }
        if !self.structured_cf && reg <= 107 {
            if matches!(self.func.expressions[val], Expression::Literal(Literal::U32(v)) if v != 1 || self.exec_local.is_none()) {
                self.sgpr_const_mask |= 1u128 << reg;
            } else {
                self.sgpr_const_mask &= !(1u128 << reg);
            }
        }
        if let Some(&local) = self.sgpr_locals.get(&reg) {
            self.store_local(local, val);
        } else if reg == 106 {
            self.store_vcc_lo_u32(val);
        } else if reg == 107 {
            self.store_vcc_hi_u32(val);
        } else if reg == 124 {
            self.store_m0(val);
        } else if reg == 126 {
            if self.subgroups_active() {
                self.store_exec_lo_u32(val);
            } else {
                // `exec_lo` destination: keep this lane's bit.
                self.store_exec_lane_bit(val);
            }
        } else if reg == 127 && self.subgroups_active() {
            self.store_exec_hi_u32(val);
        }
    }

    pub(super) fn load_m0(&mut self) -> Handle<Expression> {
        if let Some(local) = self.m0_local {
            self.load_local(local)
        } else {
            self.lit_u32(0)
        }
    }

    pub(super) fn store_m0(&mut self, val: Handle<Expression>) {
        if let Some(local) = self.m0_local {
            self.store_local(local, val);
        }
    }

    /// Load the single-lane `exec_mask` (`1u` when the model is inactive: all lanes on).
    pub(super) fn load_exec(&mut self) -> Handle<Expression> {
        if let Some(local) = self.exec_local {
            self.load_local(local)
        } else {
            self.lit_u32(1)
        }
    }

    /// `exec_mask = (val & 1u)` (no-op when the shader never needs `exec_mask`).
    pub(super) fn store_exec_lane_bit(&mut self, val: Handle<Expression>) {
        if let Some(local) = self.exec_local {
            let one = self.lit_u32(1);
            let bit = self.emit_bin(BinaryOperator::And, val, one);
            self.store_local(local, bit);
        }
    }

    /// Load this lane's boolean bit from `vcc` (`(vcc & 1u) != 0u` when `vcc` is backed by a
    /// full 32-bit `u32` local, or `vcc` directly in boolean subgroup-ballot mode).
    pub(super) fn load_vcc(&mut self) -> Handle<Expression> {
        let Some(local) = self.vcc_local else {
            return self.lit_bool(false);
        };
        if self.vcc_is_u32 {
            self.load_vcc_u32(local)
        } else {
            self.load_local(local)
        }
    }

    /// Load whether `vcc != 0` for `s_cbranch_vccz` / `s_cbranch_vccnz` and `src_vccz` (`251`).
    ///
    /// In Wave32 (or when `vcc_hi` is not part of a 64-bit `vcc`), this tests `vcc != 0u`,
    /// which agrees identically with `v_cmp_*` (`0u`/`1u`) and full 32-bit scalar writes to
    /// `vcc_lo`. In Wave64 with a scalar `vcc_hi_local`, it tests `(vcc | vcc_hi) != 0u`.
    pub(super) fn load_vcc_nonzero(&mut self) -> Handle<Expression> {
        if !self.vcc_is_u32 {
            if self.subgroups_active() {
                return self.load_vcc_nonzero_subgroups_bool();
            }
            return self.load_vcc();
        }
        let lo = if let Some(local) = self.vcc_local {
            self.load_local(local)
        } else {
            self.lit_u32(0)
        };
        let combined = if !self.is_wave32
            && let Some(hi_local) = self.vcc_hi_local
        {
            let hi = self.load_local(hi_local);
            self.emit_bin(BinaryOperator::InclusiveOr, lo, hi)
        } else {
            lo
        };
        let zero = self.lit_u32(0);
        self.emit_bin(BinaryOperator::NotEqual, combined, zero)
    }

    /// Store a per-lane boolean into `vcc` (`select(0u, 1u, val)` when `vcc` is `u32`, or
    /// `val` directly in boolean subgroup-ballot mode). In Wave64, also clears `vcc_hi_local`
    /// if allocated since a 64-bit `vcc` lane-mask write overwrites both halves.
    pub(super) fn store_vcc(&mut self, val: Handle<Expression>) {
        if !self.structured_cf {
            self.sgpr_const_mask &= !((1u128 << 106) | (1u128 << 107));
        }
        if self.vcc_is_u32 && self.try_store_wave_lds_ballot_sgpr(106, val) {
            return;
        }
        self.tsharp_dims.wave_ballot_sgprs &= !((1u128 << 106) | (1u128 << 107));
        if self.subgroups_active() && self.vcc_is_u32 {
            self.store_vcc_u32_subgroups(val);
            return;
        }
        if let Some(local) = self.vcc_local {
            if self.vcc_is_u32 {
                let u = match self.func.expressions[val] {
                    Expression::Literal(Literal::Bool(b)) => self.lit_u32(u32::from(b)),
                    _ => self.bool_to_u32(val),
                };
                self.store_local(local, u);
            } else {
                self.store_local(local, val);
            }
        }
        if !self.is_wave32
            && let Some(hi_local) = self.vcc_hi_local
        {
            let zero = self.lit_u32(0);
            self.store_local(hi_local, zero);
        }
    }

    /// Read `vcc_lo` (`106`) as a full 32-bit `u32` scalar (or `subgroupBallot(vcc).x` in
    /// boolean subgroup-ballot mode).
    pub(super) fn load_vcc_lo_u32(&mut self) -> Handle<Expression> {
        if self.vcc_is_u32 {
            if let Some(local) = self.vcc_local {
                self.load_local(local)
            } else {
                self.lit_u32(0)
            }
        } else {
            let cond = self.load_vcc();
            if self.subgroups_active() {
                let ballot = self.emit_wave_ballot(cond);
                self.emit_expr(Expression::AccessIndex {
                    base: ballot,
                    index: 0,
                })
            } else {
                self.bool_to_u32(cond)
            }
        }
    }

    /// Store a full 32-bit `u32` scalar value into `vcc_lo` (`106`).
    pub(super) fn store_vcc_lo_u32(&mut self, val: Handle<Expression>) {
        if self.vcc_is_u32 {
            if let Some(local) = self.vcc_local {
                self.store_local(local, val);
            }
        } else {
            self.store_vcc_half_non_u32(val, false);
        }
    }

    /// Read `vcc_hi` (`107`) as a full 32-bit `u32` scalar (or `subgroupBallot(vcc).y` in
    /// Wave64 boolean subgroup-ballot mode when `vcc_hi` is not allocated as a scalar SGPR).
    pub(super) fn load_vcc_hi_u32(&mut self) -> Handle<Expression> {
        if let Some(local) = self.vcc_hi_local {
            self.load_local(local)
        } else if self.subgroups_active() && !self.is_wave32 {
            let cond = self.load_vcc();
            let ballot = self.emit_wave_ballot(cond);
            self.emit_expr(Expression::AccessIndex {
                base: ballot,
                index: 1,
            })
        } else {
            self.lit_u32(0)
        }
    }

    /// Store a full 32-bit `u32` scalar value into `vcc_hi` (`107`).
    pub(super) fn store_vcc_hi_u32(&mut self, val: Handle<Expression>) {
        if let Some(local) = self.vcc_hi_local {
            self.store_local(local, val);
        } else if !self.vcc_is_u32 {
            self.store_vcc_half_non_u32(val, true);
        }
    }

    pub(super) fn load_scc(&mut self) -> Handle<Expression> {
        if let Some(local) = self.scc_local {
            self.load_local(local)
        } else {
            self.lit_bool(false)
        }
    }

    pub(super) fn store_scc(&mut self, val: Handle<Expression>) {
        if let Some(local) = self.scc_local {
            self.store_local(local, val);
        }
    }


    // -- Operand readers --

    pub(super) fn inline_float_value(src: u16) -> Option<f32> {
        match src {
            240 => Some(0.5),
            241 => Some(-0.5),
            242 => Some(1.0),
            243 => Some(-1.0),
            244 => Some(2.0),
            245 => Some(-2.0),
            246 => Some(4.0),
            247 => Some(-4.0),
            248 => Some(0.159_154_94),
            _ => None,
        }
    }

    /// Exact IEEE-754 binary16 bit pattern for GFX10.3 inline float constants (`240..=248`).
    pub(super) fn inline_f16_bits(src: u16) -> Option<u32> {
        match src {
            240 => Some(0x3800), // 0.5
            241 => Some(0xB800), // -0.5
            242 => Some(0x3C00), // 1.0
            243 => Some(0xBC00), // -1.0
            244 => Some(0x4000), // 2.0
            245 => Some(0xC000), // -2.0
            246 => Some(0x4400), // 4.0
            247 => Some(0xC400), // -4.0
            248 => Some(0x3118), // 1/(2*pi)
            _ => None,
        }
    }

    #[inline]
    fn resolve_sdwa_operand(&self, src: u16) -> Option<SdwaOperand> {
        match src {
            SDWA_SRC0_SENTINEL => self.active_sdwa_src0,
            SDWA_SRC1_SENTINEL => self.active_sdwa_src1,
            _ => None,
        }
    }

    pub(super) fn read_src_u32(&mut self, src: u16, literal: Option<u32>) -> Handle<Expression> {
        if src == DPP_SRC0_SENTINEL
            && let Some(val) = self.active_dpp_src0_u32
        {
            return val;
        }
        if let Some(op) = self.resolve_sdwa_operand(src) {
            let raw_u = self.read_src_u32(op.src, None);
            return self.emit_sdwa_extract_u32(raw_u, op.sel, op.sext);
        }
        match src {
            0..=105 => self.load_sgpr_u32(src as u8),
            106 => self.load_vcc_lo_u32(),
            107 => self.load_vcc_hi_u32(),
            124 => self.load_m0(),
            126 if self.exec_local.is_some() => self.read_exec_pair().0,
            127 if self.exec_local.is_some() => self.read_exec_pair().1,
            126 | 127 => self.lit_u32(0xFFFF_FFFF),
            128..=192 => self.lit_u32(u32::from(src - 128)),
            193..=208 => {
                let neg = -(i32::from(src) - 192);
                self.lit_u32(neg as u32)
            }
            240..=248 => {
                let f = Self::inline_float_value(src).unwrap_or(0.0);
                self.lit_u32(f.to_bits())
            }
            251 => {
                let cond = self.load_vcc_nonzero();
                let t = self.lit_u32(0);
                let f = self.lit_u32(1);
                self.emit_expr(Expression::Select {
                    condition: cond,
                    accept: t,
                    reject: f,
                })
            }
            253 => {
                let cond = self.load_scc();
                let t = self.lit_u32(1);
                let f = self.lit_u32(0);
                self.emit_expr(Expression::Select {
                    condition: cond,
                    accept: t,
                    reject: f,
                })
            }
            255 => self.lit_u32(literal.unwrap_or(0)),
            256..=511 => {
                let vf = self.load_vgpr_f32((src - 256) as u8);
                self.bitcast_f32_to_u32(vf)
            }
            _ => self.lit_u32(0),
        }
    }

    pub(super) fn read_src_i32(&mut self, src: u16, literal: Option<u32>) -> Handle<Expression> {
        match src {
            128..=192 => self.lit_i32(i32::from(src - 128)),
            193..=208 => self.lit_i32(-(i32::from(src) - 192)),
            255 => self.lit_i32(literal.unwrap_or(0) as i32),
            _ => {
                let u = self.read_src_u32(src, literal);
                self.bitcast_u32_to_i32(u)
            }
        }
    }

    pub(super) fn read_src_f32(
        &mut self,
        src: u16,
        literal: Option<u32>,
        abs_mod: bool,
        neg_mod: bool,
    ) -> Handle<Expression> {
        let mut val = if src == DPP_SRC0_SENTINEL
            && let Some(raw_u) = self.active_dpp_src0_u32
        {
            self.bitcast_u32_to_f32(raw_u)
        } else if let Some(op) = self.resolve_sdwa_operand(src) {
            if op.sel >= 6 {
                self.read_src_f32(op.src, None, false, false)
            } else {
                let raw_u = self.read_src_u32(op.src, None);
                let extracted = self.emit_sdwa_extract_u32(raw_u, op.sel, op.sext);
                self.bitcast_u32_to_f32(extracted)
            }
        } else {
            match src {
                0..=105 => {
                    let u = self.load_sgpr_u32(src as u8);
                    self.bitcast_u32_to_f32(u)
                }
                128 => self.lit_f32(0.0),
                129..=208 => {
                    let u = self.read_src_u32(src, literal);
                    self.bitcast_u32_to_f32(u)
                }
                240..=248 => self.lit_f32(Self::inline_float_value(src).unwrap_or(0.0)),
                255 => self.lit_f32_from_bits(literal.unwrap_or(0)),
                256..=511 => self.load_vgpr_f32((src - 256) as u8),
                _ => {
                    let u = self.read_src_u32(src, literal);
                    self.bitcast_u32_to_f32(u)
                }
            }
        };

        if abs_mod {
            val = self.emit_expr(Expression::Math {
                fun: MathFunction::Abs,
                arg: val,
                arg1: None,
                arg2: None,
                arg3: None,
            });
        }
        if neg_mod {
            val = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: val,
            });
        }
        val
    }

    /// Read an `f16` (low or high 16-bit lane via `unpack2x16float`) or `f32` operand as `f32`,
    /// applying optional `abs` and `neg` modifiers (used by `v_fma_mix*` and scalar `*_f16` ops).
    pub(super) fn read_src_mixed_f16_or_f32(
        &mut self,
        src: u16,
        literal: Option<u32>,
        is_f16: bool,
        hi_half: bool,
        abs_mod: bool,
        neg_mod: bool,
    ) -> Handle<Expression> {
        if is_f16 && let Some(op) = self.resolve_sdwa_operand(src) {
            match op.sel {
                4 | 6.. => {
                    return self.read_src_mixed_f16_or_f32(
                        op.src, None, true, hi_half, abs_mod, neg_mod,
                    );
                }
                5 => {
                    return self.read_src_mixed_f16_or_f32(
                        op.src, None, true, true, abs_mod, neg_mod,
                    );
                }
                _ => {}
            }
        }
        let mut val = if !is_f16 {
            self.read_src_f32(src, literal, false, false)
        } else {
            match src {
                128 => self.lit_f32(0.0),
                240..=248 => self.lit_f32(Self::inline_float_value(src).unwrap_or(0.0)),
                _ => {
                    let u = self.read_src_u32(src, literal);
                    let pair = self.emit_expr(Expression::Math {
                        fun: MathFunction::Unpack2x16float,
                        arg: u,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    self.emit_expr(Expression::AccessIndex {
                        base: pair,
                        index: if hi_half { 1 } else { 0 },
                    })
                }
            }
        };
        if abs_mod {
            val = self.emit_expr(Expression::Math {
                fun: MathFunction::Abs,
                arg: val,
                arg1: None,
                arg2: None,
                arg3: None,
            });
        }
        if neg_mod {
            val = self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: val,
            });
        }
        val
    }

    /// Unpack a 16-bit IEEE-754 `f16` literal stored in the low 16 bits of a 32-bit word into `f32`.
    pub(super) fn lit_f16_from_u32_lo(&mut self, bits: u32) -> Handle<Expression> {
        let h = bits & 0xFFFF;
        let exp = (h >> 10) & 0x1F;
        if exp < 31 {
            // Exact IEEE-754 binary16 -> binary32 conversion for all finite values (including
            // signed zero and subnormals, which are normal in binary32).
            let sign = (h & 0x8000) << 16;
            let mant = h & 0x03FF;
            let f32_bits = if exp == 0 {
                if mant == 0 {
                    sign
                } else {
                    let k = 31 - mant.leading_zeros();
                    let f_exp = (103 + k) << 23;
                    let f_mant = (mant << (23 - k)) & 0x007F_FFFF;
                    sign | f_exp | f_mant
                }
            } else {
                sign | ((exp + 112) << 23) | (mant << 13)
            };
            return self.lit_f32_from_bits(f32_bits);
        }
        let u = self.lit_u32(h);
        let pair = self.emit_expr(Expression::Math {
            fun: MathFunction::Unpack2x16float,
            arg: u,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        self.emit_expr(Expression::AccessIndex {
            base: pair,
            index: 0,
        })
    }

    /// Read a packed 2x16-bit `f16` VOP3P operand as `vec2<f32>` via core WGSL `unpack2x16float`
    /// (zero `enable f16;` required), applying exact GFX10.3 `op_sel`, `op_sel_hi`, `neg_lo`,
    /// and `neg_hi` modifiers.
    pub(super) fn read_src_pk_f16(
        &mut self,
        src: u16,
        literal: Option<u32>,
        op_sel_lo: bool,
        op_sel_hi: bool,
        neg_lo: bool,
        neg_hi: bool,
    ) -> Handle<Expression> {
        let raw = match src {
            128 => {
                let z = self.lit_f32(0.0);
                self.emit_expr(Expression::Splat {
                    size: VectorSize::Bi,
                    value: z,
                })
            }
            240..=248 => {
                // GFX10.3 inline float constants populate the low 16-bit f16 half (0.0 in hi).
                let lo = self.lit_f32(Self::inline_float_value(src).unwrap_or(0.0));
                let hi = self.lit_f32(0.0);
                self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![lo, hi],
                })
            }
            _ => {
                let u = self.read_src_u32(src, literal);
                self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: u,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                })
            }
        };

        let selected = match (op_sel_lo, op_sel_hi) {
            (false, true) => raw,
            (false, false) => self.emit_expr(Expression::Swizzle {
                size: VectorSize::Bi,
                vector: raw,
                pattern: [
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                ],
            }),
            (true, true) => self.emit_expr(Expression::Swizzle {
                size: VectorSize::Bi,
                vector: raw,
                pattern: [
                    SwizzleComponent::Y,
                    SwizzleComponent::Y,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                ],
            }),
            (true, false) => self.emit_expr(Expression::Swizzle {
                size: VectorSize::Bi,
                vector: raw,
                pattern: [
                    SwizzleComponent::Y,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                    SwizzleComponent::X,
                ],
            }),
        };

        match (neg_lo, neg_hi) {
            (false, false) => selected,
            (true, true) => self.emit_expr(Expression::Unary {
                op: UnaryOperator::Negate,
                expr: selected,
            }),
            (true, false) => {
                let x = self.emit_expr(Expression::AccessIndex {
                    base: selected,
                    index: 0,
                });
                let nx = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::Negate,
                    expr: x,
                });
                let y = self.emit_expr(Expression::AccessIndex {
                    base: selected,
                    index: 1,
                });
                self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![nx, y],
                })
            }
            (false, true) => {
                let x = self.emit_expr(Expression::AccessIndex {
                    base: selected,
                    index: 0,
                });
                let y = self.emit_expr(Expression::AccessIndex {
                    base: selected,
                    index: 1,
                });
                let ny = self.emit_expr(Expression::Unary {
                    op: UnaryOperator::Negate,
                    expr: y,
                });
                self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![x, ny],
                })
            }
        }
    }

    pub(super) fn update_scc_nonzero(&mut self, val_u32: Handle<Expression>) {
        if self.scc_local.is_some() {
            let zero = self.lit_u32(0);
            let nonzero = self.emit_expr(Expression::Binary {
                op: BinaryOperator::NotEqual,
                left: val_u32,
                right: zero,
            });
            self.store_scc(nonzero);
        }
    }

    pub(super) fn emit_bin(
        &mut self,
        op: BinaryOperator,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit_expr(Expression::Binary { op, left, right })
    }

    pub(super) fn emit_select(
        &mut self,
        condition: Handle<Expression>,
        accept: Handle<Expression>,
        reject: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emit_expr(Expression::Select {
            condition,
            accept,
            reject,
        })
    }

    pub(super) fn emit_bit_not(&mut self, expr: Handle<Expression>) -> Handle<Expression> {
        self.emit_expr(Expression::Unary {
            op: UnaryOperator::BitwiseNot,
            expr,
        })
    }

    /// Canonical lane-mask SGPR value for a per-lane boolean (`1u` / `0u`).
    pub(super) fn bool_to_u32(&mut self, cond: Handle<Expression>) -> Handle<Expression> {
        let t = self.lit_u32(1);
        let f = self.lit_u32(0);
        self.emit_select(cond, t, f)
    }

    /// Returns `true` when hardware WebGPU `subgroups` lowering is active for this shader stage.
    #[inline]
    pub(super) fn subgroups_active(&self) -> bool {
        self.wave_emul_mode == WaveEmulMode::Subgroups
            && matches!(self.stage, ShaderStage::Compute | ShaderStage::Fragment)
    }

    /// Lazily add `@builtin(subgroup_invocation_id) sg_lane: u32` to the entry point arguments
    /// and return its expression handle.
    pub(super) fn emit_subgroup_invocation_id(&mut self) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        let arg_idx = if let Some(idx) = self.subgroup_invocation_id_arg {
            idx
        } else {
            let idx = self.func.arguments.len() as u32;
            self.func.arguments.push(FunctionArgument {
                name: Some("sg_lane".to_string()),
                ty: self.types.u32_ty,
                binding: Some(Binding::BuiltIn(BuiltIn::SubgroupInvocationId)),
            });
            self.subgroup_invocation_id_arg = Some(idx);
            idx
        };
        self.raw_expr(Expression::FunctionArgument(arg_idx))
    }

    pub(super) fn emit_wave_broadcast_first(&mut self, value: Handle<Expression>) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        emit_subgroup_broadcast_first(&mut self.func, value, self.types.u32_ty)
    }

    pub(super) fn emit_wave_ballot(&mut self, predicate: Handle<Expression>) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        emit_subgroup_ballot(&mut self.func, Some(predicate))
    }

    pub(super) fn emit_wave_shuffle(
        &mut self,
        value: Handle<Expression>,
        lane: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        emit_subgroup_shuffle(&mut self.func, value, lane, self.types.u32_ty)
    }

    pub(super) fn emit_wave_shuffle_xor(
        &mut self,
        value: Handle<Expression>,
        mask: Handle<Expression>,
    ) -> Handle<Expression> {
        self.emitted_subgroup_ops = true;
        emit_subgroup_shuffle_xor(&mut self.func, value, mask, self.types.u32_ty)
    }

    /// Store a per-lane boolean into a 64-bit lane-mask destination (`vcc` or `s[n:n+1]`).
    ///
    /// In [`WaveEmulMode::WorkgroupLds`], one WGSL invocation models one wave lane so SGPR lane
    /// masks are canonically `(lo = lane bit, hi = 0)`. In [`WaveEmulMode::Subgroups`], SGPR
    /// destinations receive the hardware `subgroupBallot(cond)` `.xy` 64-bit lane mask directly.
    pub(super) fn store_lane_mask(&mut self, sdst: u8, cond: Handle<Expression>) {
        let cond = self.mask_cond_with_exec(cond);
        let sd7 = sdst & 0x7F;
        if sd7 == 106 {
            self.store_vcc(cond);
        } else if sd7 <= 105 || (sd7 == 107 && self.is_wave32) {
            if self.subgroups_active() {
                let ballot = self.emit_wave_ballot(cond);
                let lo = self.emit_expr(Expression::AccessIndex {
                    base: ballot,
                    index: 0,
                });
                self.store_sgpr_u32(sd7, lo);
                if sd7 <= 104 && !self.is_wave32 {
                    let hi = self.emit_expr(Expression::AccessIndex {
                        base: ballot,
                        index: 1,
                    });
                    self.store_sgpr_u32(sd7 + 1, hi);
                }
            } else if !self.try_store_wave_lds_ballot_sgpr(sd7, cond) {
                let mask_u = self.bool_to_u32(cond);
                self.store_sgpr_u32(sd7, mask_u);
                if sd7 <= 104 && !self.is_wave32 {
                    let zero = self.lit_u32(0);
                    self.store_sgpr_u32(sd7 + 1, zero);
                    if !self.structured_cf { self.sgpr_const_mask &= !(1u128 << (sd7 + 1)); }
                }
                if !self.structured_cf && sd7 <= 105 { self.sgpr_const_mask &= !(1u128 << sd7); }
            }
        }
    }

    /// Extract this compute lane's boolean bit from a compile-time scalar wave bitmask operand.
    pub(super) fn read_compute_wave_bitmask_bit(&mut self, ssrc: u8, literal: Option<u32>) -> Handle<Expression> {
        match ssrc {
            128 => self.lit_bool(false),
            193 => self.lit_bool(true),
            _ => {
                let (lo, hi) = if !self.is_wave32 { self.read_ssrc_pair(ssrc, literal) } else { (self.read_src_u32(u16::from(ssrc), literal), self.lit_u32(0)) };
                let bit = self.extract_compute_lane_bit_from_mask(lo, hi);
                let zero = self.lit_u32(0);
                self.emit_bin(BinaryOperator::NotEqual, bit, zero)
            }
        }
    }

    /// Slice a compile-time multi-lane wave bitmask `(lo, hi)` to this lane's `0u`/`1u` bit in
    /// non-subgroup Compute `WorkgroupLds` mode (returns `None` for single-lane `(0, 0)` / `(1, 0)`).
    pub(super) fn slice_const_wave_bitmask(&mut self, lo: Handle<Expression>, hi: Handle<Expression>) -> Option<Handle<Expression>> {
        if !self.wave_lane_exec_active() { return None; }
        let (&Expression::Literal(Literal::U32(lo_v)), &Expression::Literal(Literal::U32(hi_v))) =
            (&self.func.expressions[lo], &self.func.expressions[hi]) else { return None; };
        if lo_v <= 1 && hi_v == 0 { return None; }
        if lo_v == u32::MAX && (self.is_wave32 || hi_v == u32::MAX) { return Some(self.lit_u32(1)); }
        Some(self.extract_compute_lane_bit_from_mask(lo, hi))
    }

    /// Read this lane's bit of a 64-bit lane-mask source.
    pub(super) fn read_lane_mask_bit(&mut self, src: u16, literal: Option<u32>) -> Handle<Expression> {
        match src {
            106 => self.load_vcc(),
            126 if self.exec_local.is_none() => self.lit_bool(true),
            126 => {
                let e = self.load_exec();
                let zero = self.lit_u32(0);
                self.emit_bin(BinaryOperator::NotEqual, e, zero)
            }
            0..=105 | 107 if self.subgroups_active() && (src <= 105 || self.is_wave32) => {
                let lo = self.load_sgpr_u32(src as u8);
                let hi = if src <= 104 && !self.is_wave32 { self.load_sgpr_u32((src + 1) as u8) } else { self.lit_u32(0) };
                self.extract_lane_bit_from_mask(lo, hi)
            }
            128 if self.subgroups_active() => self.lit_bool(false),
            193 if self.subgroups_active() => self.lit_bool(true),
            129..=208 | 255 if self.subgroups_active() => {
                let (lo, hi) = if !self.is_wave32 { self.read_ssrc_pair(src as u8, literal) } else { (self.read_src_u32(src, literal), self.lit_u32(0)) };
                self.extract_lane_bit_from_mask(lo, hi)
            }
            0..=255 if self.is_wave_bitmask_ssrc(src as u8, !self.is_wave32) => {
                self.read_compute_wave_bitmask_bit(src as u8, literal)
            }
            _ => {
                let v = self.read_src_u32(src, literal);
                let zero = self.lit_u32(0);
                let bit = self.slice_const_wave_bitmask(v, zero).unwrap_or_else(|| {
                    let one = self.lit_u32(1);
                    self.emit_bin(BinaryOperator::And, v, one)
                });
                self.emit_bin(BinaryOperator::NotEqual, bit, zero)
            }
        }
    }

    /// Read a 64-bit scalar source operand as `(lo, hi)` u32 halves.
    ///
    /// SGPR pairs read both registers, `vcc` yields `(vcc_lo, vcc_hi)` (or `subgroupBallot(vcc).xy`
    /// under [`WaveEmulMode::Subgroups`] Wave64 ballot mode), `exec` is all ones, integer inline
    /// constants are sign-extended, float inline constants use their `f64` bit pattern, and 32-bit
    /// literals are zero-extended.
    pub(super) fn read_ssrc_pair(
        &mut self,
        src: u8,
        literal: Option<u32>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        match src {
            0..=104 => (self.load_sgpr_u32(src), self.load_sgpr_u32(src + 1)),
            105 => (self.load_sgpr_u32(105), self.lit_u32(0)),
            106 if !self.vcc_is_u32 && self.subgroups_active() => {
                let cond = self.load_vcc();
                let ballot = self.emit_wave_ballot(cond);
                let lo = self.emit_expr(Expression::AccessIndex {
                    base: ballot,
                    index: 0,
                });
                let hi = if self.vcc_hi_local.is_some() || self.is_wave32 {
                    self.load_vcc_hi_u32()
                } else {
                    self.emit_expr(Expression::AccessIndex {
                        base: ballot,
                        index: 1,
                    })
                };
                (lo, hi)
            }
            106 => (self.load_vcc_lo_u32(), self.load_vcc_hi_u32()),
            126 if self.exec_local.is_some() => self.read_exec_pair(),
            126 => (self.lit_u32(0xFFFF_FFFF), self.lit_u32(0xFFFF_FFFF)),
            128..=192 => (self.lit_u32(u32::from(src - 128)), self.lit_u32(0)),
            193..=208 => {
                let neg = -(i32::from(src) - 192);
                (self.lit_u32(neg as u32), self.lit_u32(0xFFFF_FFFF))
            }
            240..=248 => {
                let f = f64::from(Self::inline_float_value(u16::from(src)).unwrap_or(0.0));
                let bits = f.to_bits();
                (
                    self.lit_u32((bits & 0xFFFF_FFFF) as u32),
                    self.lit_u32((bits >> 32) as u32),
                )
            }
            255 => (self.lit_u32(literal.unwrap_or(0)), self.lit_u32(0)),
            _ => (self.read_src_u32(u16::from(src), literal), self.lit_u32(0)),
        }
    }

    /// Read a 64-bit vector-ALU source (`v[n:n+1]`, SGPR pair, or constant) as `(lo, hi)`.
    pub(super) fn read_vsrc_pair(
        &mut self,
        src: u16,
        literal: Option<u32>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        match src {
            0..=255 => self.read_ssrc_pair(src as u8, literal),
            256..=510 => {
                let lo = self.read_src_u32(src, None);
                let hi = self.read_src_u32(src + 1, None);
                (lo, hi)
            }
            _ => (self.read_src_u32(src, literal), self.lit_u32(0)),
        }
    }

    /// Store a 64-bit `(lo, hi)` scalar result into an SGPR pair destination.
    ///
    /// `vcc` receives this lane's bit (bit 0 of `lo`); `exec` / `null` are no-ops.
    pub(super) fn store_sdst_pair(&mut self, sdst: u8, lo: Handle<Expression>, hi: Handle<Expression>) {
        match sdst {
            0..=104 => {
                self.store_sgpr_u32(sdst, lo);
                self.store_sgpr_u32(sdst + 1, hi);
            }
            105 => self.store_sgpr_u32(105, lo),
            106 => {
                if let Some(bit) = self.slice_const_wave_bitmask(lo, hi) {
                    let zero = self.lit_u32(0);
                    let cond = self.emit_bin(BinaryOperator::NotEqual, bit, zero);
                    self.store_vcc(cond);
                } else {
                    self.store_vcc_from_mask(lo, hi);
                }
            }
            126 => {
                if let Some(bit) = self.slice_const_wave_bitmask(lo, hi) {
                    if let Some(local) = self.exec_local {
                        self.store_local(local, bit);
                    }
                } else {
                    self.store_exec_from_mask(lo, hi);
                }
            }
            _ => {}
        }
    }

    /// `scc = ((lo | hi) != 0u)` for 64-bit scalar results.
    pub(super) fn update_scc_nonzero_pair(&mut self, lo: Handle<Expression>, hi: Handle<Expression>) {
        if self.scc_local.is_some() {
            let any = self.emit_bin(BinaryOperator::InclusiveOr, lo, hi);
            self.update_scc_nonzero(any);
        }
    }

    /// Exact unsigned `32 x 32 -> hi32` multiply using only `u32` 16-bit half-word products.
    pub(super) fn emit_mul_hi_u32(
        &mut self,
        a: Handle<Expression>,
        b: Handle<Expression>,
    ) -> Handle<Expression> {
        match (&self.func.expressions[a], &self.func.expressions[b]) {
            (Expression::Literal(Literal::U32(av)), Expression::Literal(Literal::U32(bv))) => {
                return self.lit_u32(((u64::from(*av) * u64::from(*bv)) >> 32) as u32);
            }
            (Expression::Literal(Literal::U32(0 | 1)), _)
            | (_, Expression::Literal(Literal::U32(0 | 1))) => {
                return self.lit_u32(0);
            }
            _ => {}
        }
        let m16 = self.lit_u32(0xFFFF);
        let s16 = self.lit_u32(16);
        let a_lo = self.emit_bin(BinaryOperator::And, a, m16);
        let a_hi = self.emit_bin(BinaryOperator::ShiftRight, a, s16);
        let b_lo = self.emit_bin(BinaryOperator::And, b, m16);
        let b_hi = self.emit_bin(BinaryOperator::ShiftRight, b, s16);
        let ll = self.emit_bin(BinaryOperator::Multiply, a_lo, b_lo);
        let lh = self.emit_bin(BinaryOperator::Multiply, a_lo, b_hi);
        let hl = self.emit_bin(BinaryOperator::Multiply, a_hi, b_lo);
        let hh = self.emit_bin(BinaryOperator::Multiply, a_hi, b_hi);
        // mid = (ll >> 16) + lo16(lh) + lo16(hl)  (<= 3 * 0xFFFF, never overflows)
        let ll_hi = self.emit_bin(BinaryOperator::ShiftRight, ll, s16);
        let lh_lo = self.emit_bin(BinaryOperator::And, lh, m16);
        let hl_lo = self.emit_bin(BinaryOperator::And, hl, m16);
        let mid0 = self.emit_bin(BinaryOperator::Add, ll_hi, lh_lo);
        let mid = self.emit_bin(BinaryOperator::Add, mid0, hl_lo);
        // hi = hh + (lh >> 16) + (hl >> 16) + (mid >> 16)
        let lh_hi = self.emit_bin(BinaryOperator::ShiftRight, lh, s16);
        let hl_hi = self.emit_bin(BinaryOperator::ShiftRight, hl, s16);
        let mid_hi = self.emit_bin(BinaryOperator::ShiftRight, mid, s16);
        let r0 = self.emit_bin(BinaryOperator::Add, hh, lh_hi);
        let r1 = self.emit_bin(BinaryOperator::Add, r0, hl_hi);
        self.emit_bin(BinaryOperator::Add, r1, mid_hi)
    }

    /// Exact signed `32 x 32 -> hi32` multiply on `u32` bit patterns:
    /// `mulhi_s(a, b) = mulhi_u(a, b) - (a < 0 ? b : 0) - (b < 0 ? a : 0)` (mod 2^32).
    pub(super) fn emit_mul_hi_i32(
        &mut self,
        a: Handle<Expression>,
        b: Handle<Expression>,
    ) -> Handle<Expression> {
        match (&self.func.expressions[a], &self.func.expressions[b]) {
            (Expression::Literal(Literal::U32(av)), Expression::Literal(Literal::U32(bv))) => {
                let prod = i64::from(*av as i32) * i64::from(*bv as i32);
                return self.lit_u32((prod >> 32) as u32);
            }
            (Expression::Literal(Literal::U32(0)), _)
            | (_, Expression::Literal(Literal::U32(0))) => {
                return self.lit_u32(0);
            }
            _ => {}
        }
        let hu = self.emit_mul_hi_u32(a, b);
        let sign = self.lit_u32(0x8000_0000);
        let zero = self.lit_u32(0);
        let a_neg = self.emit_bin(BinaryOperator::GreaterEqual, a, sign);
        let b_neg = self.emit_bin(BinaryOperator::GreaterEqual, b, sign);
        let corr_a = self.emit_select(a_neg, b, zero);
        let corr_b = self.emit_select(b_neg, a, zero);
        let r0 = self.emit_bin(BinaryOperator::Subtract, hu, corr_a);
        self.emit_bin(BinaryOperator::Subtract, r0, corr_b)
    }

    /// 64-bit shift of a `(lo, hi)` u32 pair by `amount & 63`, using only masked (`< 32`)
    /// WGSL shift amounts and `select` for the `>= 32` half-swap.
    pub(super) fn emit_shift64(
        &mut self,
        kind: Shift64Kind,
        lo: Handle<Expression>,
        hi: Handle<Expression>,
        amount: Handle<Expression>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        // Fast path for compile-time constant shift amounts (very common for 64-bit VA/mask ops).
        if let Expression::Literal(Literal::U32(raw_amt)) = self.func.expressions[amount] {
            let amt = raw_amt & 63;
            if amt == 0 {
                return (lo, hi);
            }
            return match kind {
                Shift64Kind::Left => {
                    if amt == 32 {
                        (self.lit_u32(0), lo)
                    } else if amt < 32 {
                        let s = self.lit_u32(amt);
                        let inv = self.lit_u32(32 - amt);
                        let out_lo = self.emit_bin(BinaryOperator::ShiftLeft, lo, s);
                        let hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, hi, s);
                        let spill = self.emit_bin(BinaryOperator::ShiftRight, lo, inv);
                        let out_hi = self.emit_bin(BinaryOperator::InclusiveOr, hi_sh, spill);
                        (out_lo, out_hi)
                    } else {
                        let s = self.lit_u32(amt - 32);
                        let out_hi = self.emit_bin(BinaryOperator::ShiftLeft, lo, s);
                        (self.lit_u32(0), out_hi)
                    }
                }
                Shift64Kind::LogicalRight => {
                    if amt == 32 {
                        (hi, self.lit_u32(0))
                    } else if amt < 32 {
                        let s = self.lit_u32(amt);
                        let inv = self.lit_u32(32 - amt);
                        let lo_sh = self.emit_bin(BinaryOperator::ShiftRight, lo, s);
                        let spill = self.emit_bin(BinaryOperator::ShiftLeft, hi, inv);
                        let out_lo = self.emit_bin(BinaryOperator::InclusiveOr, lo_sh, spill);
                        let out_hi = self.emit_bin(BinaryOperator::ShiftRight, hi, s);
                        (out_lo, out_hi)
                    } else {
                        let s = self.lit_u32(amt - 32);
                        let out_lo = self.emit_bin(BinaryOperator::ShiftRight, hi, s);
                        (out_lo, self.lit_u32(0))
                    }
                }
                Shift64Kind::ArithmeticRight => {
                    let hi_i = self.bitcast_u32_to_i32(hi);
                    if amt == 32 {
                        let c31 = self.lit_u32(31);
                        let sign_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, c31);
                        let sign = self.bitcast_i32_to_u32(sign_i);
                        (hi, sign)
                    } else if amt < 32 {
                        let s = self.lit_u32(amt);
                        let inv = self.lit_u32(32 - amt);
                        let lo_sh = self.emit_bin(BinaryOperator::ShiftRight, lo, s);
                        let spill = self.emit_bin(BinaryOperator::ShiftLeft, hi, inv);
                        let out_lo = self.emit_bin(BinaryOperator::InclusiveOr, lo_sh, spill);
                        let hi_sar_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, s);
                        let out_hi = self.bitcast_i32_to_u32(hi_sar_i);
                        (out_lo, out_hi)
                    } else {
                        let s = self.lit_u32(amt - 32);
                        let lo_sar_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, s);
                        let out_lo = self.bitcast_i32_to_u32(lo_sar_i);
                        let c31 = self.lit_u32(31);
                        let sign_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, c31);
                        let sign = self.bitcast_i32_to_u32(sign_i);
                        (out_lo, sign)
                    }
                }
            };
        }
        let mask63 = self.lit_u32(63);
        let mask31 = self.lit_u32(31);
        let c32 = self.lit_u32(32);
        let zero = self.lit_u32(0);
        let amt = self.emit_bin(BinaryOperator::And, amount, mask63);
        let s5 = self.emit_bin(BinaryOperator::And, amount, mask31);
        let big = self.emit_bin(BinaryOperator::GreaterEqual, amt, c32);
        let s5_nonzero = self.emit_bin(BinaryOperator::NotEqual, s5, zero);
        let inv_raw = self.emit_bin(BinaryOperator::Subtract, c32, s5);
        let inv = self.emit_bin(BinaryOperator::And, inv_raw, mask31);
        let (lo_small, hi_small, lo_big, hi_big) = match kind {
            Shift64Kind::Left => {
                let lo_sh = self.emit_bin(BinaryOperator::ShiftLeft, lo, s5);
                let hi_sh = self.emit_bin(BinaryOperator::ShiftLeft, hi, s5);
                let spill_raw = self.emit_bin(BinaryOperator::ShiftRight, lo, inv);
                let spill = self.emit_select(s5_nonzero, spill_raw, zero);
                let hi_small = self.emit_bin(BinaryOperator::InclusiveOr, hi_sh, spill);
                (lo_sh, hi_small, zero, lo_sh)
            }
            Shift64Kind::LogicalRight | Shift64Kind::ArithmeticRight => {
                let lo_sh = self.emit_bin(BinaryOperator::ShiftRight, lo, s5);
                let spill_raw = self.emit_bin(BinaryOperator::ShiftLeft, hi, inv);
                let spill = self.emit_select(s5_nonzero, spill_raw, zero);
                let lo_small = self.emit_bin(BinaryOperator::InclusiveOr, lo_sh, spill);
                if kind == Shift64Kind::LogicalRight {
                    let hi_sh = self.emit_bin(BinaryOperator::ShiftRight, hi, s5);
                    (lo_small, hi_sh, hi_sh, zero)
                } else {
                    let hi_i = self.bitcast_u32_to_i32(hi);
                    let hi_sar_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, s5);
                    let hi_sar = self.bitcast_i32_to_u32(hi_sar_i);
                    let c31 = self.lit_u32(31);
                    let sign_i = self.emit_bin(BinaryOperator::ShiftRight, hi_i, c31);
                    let sign = self.bitcast_i32_to_u32(sign_i);
                    (lo_small, hi_sar, hi_sar, sign)
                }
            }
        };
        let out_lo = self.emit_select(big, lo_big, lo_small);
        let out_hi = self.emit_select(big, hi_big, hi_small);
        (out_lo, out_hi)
    }

    /// One 32-bit half of a SOP2 `*_b64` bitwise op (`and`/`or`/`xor`/`andn2`/`orn2`/`nand`/`nor`/`xnor`).
    pub(super) fn emit_sop2_bitwise_half(
        &mut self,
        op: u8,
        l: Handle<Expression>,
        r: Handle<Expression>,
    ) -> Handle<Expression> {
        let (bin, invert_rhs, invert_result) = match op {
            0x0E | 0x0F => (BinaryOperator::And, false, false),
            0x10 | 0x11 => (BinaryOperator::InclusiveOr, false, false),
            0x12 | 0x13 => (BinaryOperator::ExclusiveOr, false, false),
            0x14 | 0x15 => (BinaryOperator::And, true, false),
            0x16 | 0x17 => (BinaryOperator::InclusiveOr, true, false),
            0x18 | 0x19 => (BinaryOperator::And, false, true),
            0x1A | 0x1B => (BinaryOperator::InclusiveOr, false, true),
            _ => (BinaryOperator::ExclusiveOr, false, true),
        };
        let rhs = if invert_rhs { self.emit_bit_not(r) } else { r };
        let res = self.emit_bin(bin, l, rhs);
        if invert_result {
            self.emit_bit_not(res)
        } else {
            res
        }
    }

    /// IEEE-754 binary32 class test for `v_cmp_class_f32`: returns `true` when the class of
    /// `bits` has its bit set in `mask` (0 sNaN, 1 qNaN, 2 -Inf, 3 -Normal, 4 -Subnormal,
    /// 5 -0, 6 +0, 7 +Subnormal, 8 +Normal, 9 +Inf).
    pub(super) fn emit_f32_class_test(
        &mut self,
        bits: Handle<Expression>,
        mask: Handle<Expression>,
    ) -> Handle<Expression> {
        if let Expression::Literal(Literal::U32(m)) = self.func.expressions[mask] {
            let m10 = m & 0x3FF;
            if m10 == 0 {
                return self.lit_bool(false);
            }
            if let Expression::Literal(Literal::U32(b)) = self.func.expressions[bits] {
                if m10 == 0x3FF {
                    return self.lit_bool(true);
                }
                let exp = (b >> 23) & 0xFF;
                let mant = b & 0x007F_FFFF;
                let neg = (b >> 31) != 0;
                let idx = if exp == 0xFF {
                    if mant == 0 {
                        if neg { 2 } else { 9 }
                    } else if (b & 0x0040_0000) != 0 {
                        1
                    } else {
                        0
                    }
                } else if exp == 0 {
                    if mant == 0 {
                        if neg { 5 } else { 6 }
                    } else if neg {
                        4
                    } else {
                        7
                    }
                } else if neg {
                    3
                } else {
                    8
                };
                return self.lit_bool(((m10 >> idx) & 1) != 0);
            }
            // Fast 2-op bit-exact checks for the standard IEEE-754 class masks emitted by DXC/LLVM.
            match m10 {
                0x003 | 0x204 | 0x060 | 0x3FC => {
                    let abs_mask = self.lit_u32(0x7FFF_FFFF);
                    let abs_bits = self.emit_bin(BinaryOperator::And, bits, abs_mask);
                    return match m10 {
                        0x003 => {
                            let inf = self.lit_u32(0x7F80_0000);
                            self.emit_bin(BinaryOperator::Greater, abs_bits, inf)
                        }
                        0x204 => {
                            let inf = self.lit_u32(0x7F80_0000);
                            self.emit_bin(BinaryOperator::Equal, abs_bits, inf)
                        }
                        0x060 => {
                            let zero = self.lit_u32(0);
                            self.emit_bin(BinaryOperator::Equal, abs_bits, zero)
                        }
                        _ => {
                            let inf = self.lit_u32(0x7F80_0000);
                            self.emit_bin(BinaryOperator::LessEqual, abs_bits, inf)
                        }
                    };
                }
                0x207 | 0x1F8 => {
                    let exp_bits_mask = self.lit_u32(0x7F80_0000);
                    let exp_bits = self.emit_bin(BinaryOperator::And, bits, exp_bits_mask);
                    let op = if m10 == 0x207 {
                        BinaryOperator::Equal
                    } else {
                        BinaryOperator::NotEqual
                    };
                    return self.emit_bin(op, exp_bits, exp_bits_mask);
                }
                _ => {}
            }
        }
        let s23 = self.lit_u32(23);
        let s31 = self.lit_u32(31);
        let exp_mask = self.lit_u32(0xFF);
        let mant_mask = self.lit_u32(0x007F_FFFF);
        let quiet_bit = self.lit_u32(0x0040_0000);
        let zero = self.lit_u32(0);
        let one = self.lit_u32(1);
        let exp_sh = self.emit_bin(BinaryOperator::ShiftRight, bits, s23);
        let exp = self.emit_bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = self.emit_bin(BinaryOperator::And, bits, mant_mask);
        let sign = self.emit_bin(BinaryOperator::ShiftRight, bits, s31);
        let neg = self.emit_bin(BinaryOperator::NotEqual, sign, zero);
        let exp_max = self.emit_bin(BinaryOperator::Equal, exp, exp_mask);
        let exp_zero = self.emit_bin(BinaryOperator::Equal, exp, zero);
        let mant_zero = self.emit_bin(BinaryOperator::Equal, mant, zero);
        let quiet_raw = self.emit_bin(BinaryOperator::And, bits, quiet_bit);
        let quiet = self.emit_bin(BinaryOperator::NotEqual, quiet_raw, zero);

        let idx_ninf = self.lit_u32(2);
        let idx_nnorm = self.lit_u32(3);
        let idx_nsub = self.lit_u32(4);
        let idx_nzero = self.lit_u32(5);
        let idx_pzero = self.lit_u32(6);
        let idx_psub = self.lit_u32(7);
        let idx_pnorm = self.lit_u32(8);
        let idx_pinf = self.lit_u32(9);

        let nan_idx = self.emit_select(quiet, one, zero);
        let inf_idx = self.emit_select(neg, idx_ninf, idx_pinf);
        let zero_idx = self.emit_select(neg, idx_nzero, idx_pzero);
        let sub_idx = self.emit_select(neg, idx_nsub, idx_psub);
        let norm_idx = self.emit_select(neg, idx_nnorm, idx_pnorm);
        let special_idx = self.emit_select(mant_zero, inf_idx, nan_idx);
        let tiny_idx = self.emit_select(mant_zero, zero_idx, sub_idx);
        let finite_idx = self.emit_select(exp_zero, tiny_idx, norm_idx);
        let idx = self.emit_select(exp_max, special_idx, finite_idx);

        let shifted = self.emit_bin(BinaryOperator::ShiftRight, mask, idx);
        let bit = self.emit_bin(BinaryOperator::And, shifted, one);
        self.emit_bin(BinaryOperator::NotEqual, bit, zero)
    }

    /// IEEE-754 binary16 class test for `v_cmp_class_f16`: returns `true` when the class of
    /// `bits16` (low 16 bits) has its bit set in `mask` (0 sNaN, 1 qNaN, 2 -Inf, 3 -Normal,
    /// 4 -Subnormal, 5 -0, 6 +0, 7 +Subnormal, 8 +Normal, 9 +Inf).
    pub(super) fn emit_f16_class_test(
        &mut self,
        bits16: Handle<Expression>,
        mask: Handle<Expression>,
    ) -> Handle<Expression> {
        if let Expression::Literal(Literal::U32(m)) = self.func.expressions[mask] {
            let m10 = m & 0x3FF;
            if m10 == 0 {
                return self.lit_bool(false);
            }
            if let Expression::Literal(Literal::U32(b)) = self.func.expressions[bits16] {
                if m10 == 0x3FF {
                    return self.lit_bool(true);
                }
                let exp = (b >> 10) & 0x1F;
                let mant = b & 0x03FF;
                let neg = ((b >> 15) & 1) != 0;
                let idx = if exp == 0x1F {
                    if mant == 0 {
                        if neg { 2 } else { 9 }
                    } else if (b & 0x0200) != 0 {
                        1
                    } else {
                        0
                    }
                } else if exp == 0 {
                    if mant == 0 {
                        if neg { 5 } else { 6 }
                    } else if neg {
                        4
                    } else {
                        7
                    }
                } else if neg {
                    3
                } else {
                    8
                };
                return self.lit_bool(((m10 >> idx) & 1) != 0);
            }
            match m10 {
                0x003 | 0x204 | 0x060 | 0x3FC => {
                    let abs_mask = self.lit_u32(0x7FFF);
                    let abs_bits = self.emit_bin(BinaryOperator::And, bits16, abs_mask);
                    return match m10 {
                        0x003 => {
                            let inf = self.lit_u32(0x7C00);
                            self.emit_bin(BinaryOperator::Greater, abs_bits, inf)
                        }
                        0x204 => {
                            let inf = self.lit_u32(0x7C00);
                            self.emit_bin(BinaryOperator::Equal, abs_bits, inf)
                        }
                        0x060 => {
                            let zero = self.lit_u32(0);
                            self.emit_bin(BinaryOperator::Equal, abs_bits, zero)
                        }
                        _ => {
                            let inf = self.lit_u32(0x7C00);
                            self.emit_bin(BinaryOperator::LessEqual, abs_bits, inf)
                        }
                    };
                }
                0x207 | 0x1F8 => {
                    let exp_bits_mask = self.lit_u32(0x7C00);
                    let exp_bits = self.emit_bin(BinaryOperator::And, bits16, exp_bits_mask);
                    let op = if m10 == 0x207 {
                        BinaryOperator::Equal
                    } else {
                        BinaryOperator::NotEqual
                    };
                    return self.emit_bin(op, exp_bits, exp_bits_mask);
                }
                _ => {}
            }
        }
        let s10 = self.lit_u32(10);
        let s15 = self.lit_u32(15);
        let exp_mask = self.lit_u32(0x1F);
        let mant_mask = self.lit_u32(0x03FF);
        let quiet_bit = self.lit_u32(0x0200);
        let zero = self.lit_u32(0);
        let one = self.lit_u32(1);
        let exp_sh = self.emit_bin(BinaryOperator::ShiftRight, bits16, s10);
        let exp = self.emit_bin(BinaryOperator::And, exp_sh, exp_mask);
        let mant = self.emit_bin(BinaryOperator::And, bits16, mant_mask);
        let sign_sh = self.emit_bin(BinaryOperator::ShiftRight, bits16, s15);
        let sign = self.emit_bin(BinaryOperator::And, sign_sh, one);
        let neg = self.emit_bin(BinaryOperator::NotEqual, sign, zero);
        let exp_max = self.emit_bin(BinaryOperator::Equal, exp, exp_mask);
        let exp_zero = self.emit_bin(BinaryOperator::Equal, exp, zero);
        let mant_zero = self.emit_bin(BinaryOperator::Equal, mant, zero);
        let quiet_raw = self.emit_bin(BinaryOperator::And, bits16, quiet_bit);
        let quiet = self.emit_bin(BinaryOperator::NotEqual, quiet_raw, zero);

        let idx_ninf = self.lit_u32(2);
        let idx_nnorm = self.lit_u32(3);
        let idx_nsub = self.lit_u32(4);
        let idx_nzero = self.lit_u32(5);
        let idx_pzero = self.lit_u32(6);
        let idx_psub = self.lit_u32(7);
        let idx_pnorm = self.lit_u32(8);
        let idx_pinf = self.lit_u32(9);

        let nan_idx = self.emit_select(quiet, one, zero);
        let inf_idx = self.emit_select(neg, idx_ninf, idx_pinf);
        let zero_idx = self.emit_select(neg, idx_nzero, idx_pzero);
        let sub_idx = self.emit_select(neg, idx_nsub, idx_psub);
        let norm_idx = self.emit_select(neg, idx_nnorm, idx_pnorm);
        let special_idx = self.emit_select(mant_zero, inf_idx, nan_idx);
        let tiny_idx = self.emit_select(mant_zero, zero_idx, sub_idx);
        let finite_idx = self.emit_select(exp_zero, tiny_idx, norm_idx);
        let idx = self.emit_select(exp_max, special_idx, finite_idx);

        let shifted = self.emit_bin(BinaryOperator::ShiftRight, mask, idx);
        let bit = self.emit_bin(BinaryOperator::And, shifted, one);
        self.emit_bin(BinaryOperator::NotEqual, bit, zero)
    }

    pub(super) fn apply_float_out_mods(
        &mut self,
        mut val: Handle<Expression>,
        omod: u8,
        clamp: bool,
    ) -> Handle<Expression> {
        let scale = match omod {
            1 => Some(2.0f32),
            2 => Some(4.0f32),
            3 => Some(0.5f32),
            _ => None,
        };
        if let Some(s) = scale {
            let factor = self.lit_f32(s);
            val = self.emit_expr(Expression::Binary {
                op: BinaryOperator::Multiply,
                left: val,
                right: factor,
            });
        }
        if clamp {
            let lo = self.lit_f32(0.0);
            let hi = self.lit_f32(1.0);
            val = self.emit_expr(Expression::Math {
                fun: MathFunction::Clamp,
                arg: val,
                arg1: Some(lo),
                arg2: Some(hi),
                arg3: None,
            });
        }
        val
    }

    pub(super) fn record_unsupported(&mut self, inst: &Rdna2Instruction) {
        self.unsupported_op_count += 1;
        // Strictly sanitized: instruction offset, encoding family, and mnemonic only.
        let suffix = if inst.truncated { " (truncated)" } else { "" };
        self.unsupported_comments.push(format!(
            "// unsupported_op [0x{:04x}] {}: {}{}",
            inst.offset,
            inst.encoding.as_str(),
            inst.mnemonic,
            suffix
        ));
    }
}
