//! Naga IR expression type inference.

use naga::{
    AddressSpace, BinaryOperator, Expression, Function, Handle, ImageClass, Literal, MathFunction,
    RelationalFunction, Scalar, ScalarKind, StorageFormat, Type, TypeInner, VectorSize,
};

use super::ModuleContext;

#[inline]
fn storage_format_scalar(format: StorageFormat) -> Scalar {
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
        | StorageFormat::Rgb10a2Uint => Scalar::U32,
        StorageFormat::R8Sint
        | StorageFormat::R16Sint
        | StorageFormat::Rg8Sint
        | StorageFormat::R32Sint
        | StorageFormat::Rg16Sint
        | StorageFormat::Rgba8Sint
        | StorageFormat::Rg32Sint
        | StorageFormat::Rgba16Sint
        | StorageFormat::Rgba32Sint => Scalar::I32,
        StorageFormat::R64Uint => Scalar::U64,
        _ => Scalar::F32,
    }
}

#[inline]
fn literal_scalar(lit: Literal) -> Scalar {
    match lit {
        Literal::F64(_) => Scalar::F64,
        Literal::F32(_) => Scalar::F32,
        Literal::F16(_) => Scalar::F16,
        Literal::U32(_) => Scalar::U32,
        Literal::I32(_) => Scalar::I32,
        Literal::U16(_) => Scalar {
            kind: ScalarKind::Uint,
            width: 2,
        },
        Literal::I16(_) => Scalar {
            kind: ScalarKind::Sint,
            width: 2,
        },
        Literal::U64(_) => Scalar::U64,
        Literal::I64(_) => Scalar::I64,
        Literal::Bool(_) => Scalar::BOOL,
        Literal::AbstractInt(_) => Scalar::ABSTRACT_INT,
        Literal::AbstractFloat(_) => Scalar::ABSTRACT_FLOAT,
    }
}

#[inline]
fn image_class_result_shape(class: ImageClass) -> (Option<VectorSize>, Scalar) {
    match class {
        ImageClass::Sampled { kind, .. } => (Some(VectorSize::Quad), Scalar { kind, width: 4 }),
        ImageClass::Depth { .. } => (None, Scalar::F32),
        ImageClass::Storage { format, .. } => {
            (Some(VectorSize::Quad), storage_format_scalar(format))
        }
        ImageClass::External => (Some(VectorSize::Quad), Scalar::F32),
    }
}

#[inline]
fn type_inner_from_shape(vec_size: Option<VectorSize>, scalar: Scalar) -> TypeInner {
    match vec_size {
        Some(size) => TypeInner::Vector { size, scalar },
        None => TypeInner::Scalar(scalar),
    }
}

#[inline]
pub(super) fn scalar_of_type_inner(ty: &TypeInner) -> Option<Scalar> {
    match *ty {
        TypeInner::Scalar(s)
        | TypeInner::Vector { scalar: s, .. }
        | TypeInner::Matrix { scalar: s, .. } => Some(s),
        _ => None,
    }
}

/// Extract `(optional_vector_size, scalar)` for bitcast/conversion compatibility checks.
/// Returns `None` for non-scalar/non-vector types (matrices, structs, arrays, pointers).
#[inline]
pub(super) fn value_shape(ty: &TypeInner) -> Option<(Option<VectorSize>, Scalar)> {
    match *ty {
        TypeInner::Scalar(s) => Some((None, s)),
        TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
        _ => None,
    }
}

/// Compact, `Copy`, zero-allocation expression type summary.
///
/// Avoids cloning `TypeInner::Struct { members: Vec<StructMember>, .. }` (and every member's
/// `Option<String>` name) on hot passes like CSE that only need value shapes and pointer vs value
/// classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompactExprType {
    Value {
        vec_size: Option<VectorSize>,
        scalar: Scalar,
    },
    Matrix {
        columns: VectorSize,
        rows: VectorSize,
        scalar: Scalar,
    },
    TypeHandle(Handle<Type>),
    Pointer {
        base: Handle<Type>,
        space: AddressSpace,
    },
    ValuePointer {
        size: Option<VectorSize>,
        scalar: Scalar,
        space: AddressSpace,
    },
}

impl CompactExprType {
    #[inline]
    pub(super) const fn is_pointer(self) -> bool {
        matches!(self, Self::Pointer { .. } | Self::ValuePointer { .. })
    }

    #[inline]
    pub(super) const fn value_shape(self) -> Option<(Option<VectorSize>, Scalar)> {
        match self {
            Self::Value { vec_size, scalar } => Some((vec_size, scalar)),
            _ => None,
        }
    }

    #[inline]
    const fn scalar(self) -> Option<Scalar> {
        match self {
            Self::Value { scalar, .. } | Self::Matrix { scalar, .. } => Some(scalar),
            _ => None,
        }
    }
}

#[inline]
fn compact_from_type_handle(ctx: &ModuleContext<'_>, ty: Handle<Type>) -> CompactExprType {
    match ctx.types[ty].inner {
        TypeInner::Scalar(scalar) => CompactExprType::Value {
            vec_size: None,
            scalar,
        },
        TypeInner::Vector { size, scalar } => CompactExprType::Value {
            vec_size: Some(size),
            scalar,
        },
        TypeInner::Matrix {
            columns,
            rows,
            scalar,
        } => CompactExprType::Matrix {
            columns,
            rows,
            scalar,
        },
        TypeInner::Pointer { base, space } => CompactExprType::Pointer { base, space },
        TypeInner::ValuePointer {
            size,
            scalar,
            space,
        } => CompactExprType::ValuePointer {
            size,
            scalar,
            space,
        },
        _ => CompactExprType::TypeHandle(ty),
    }
}

pub(super) fn infer_single_expr_type(
    ctx: &ModuleContext<'_>,
    func: &Function,
    resolved: &[Option<TypeInner>],
    expr: &Expression,
) -> Option<TypeInner> {
    let get = |h: Handle<Expression>| resolved.get(h.index()).and_then(|t| t.as_ref());

    match expr {
        Expression::Literal(lit) => Some(TypeInner::Scalar(literal_scalar(*lit))),
        Expression::Constant(c) => Some(ctx.types[ctx.constants[*c].ty].inner.clone()),
        Expression::Override(o) => Some(ctx.types[ctx.overrides[*o].ty].inner.clone()),
        Expression::ZeroValue(ty) => Some(ctx.types[*ty].inner.clone()),
        Expression::Compose { ty, .. } => Some(ctx.types[*ty].inner.clone()),
        Expression::FunctionArgument(idx) => func
            .arguments
            .get(*idx as usize)
            .map(|a| ctx.types[a.ty].inner.clone()),
        Expression::GlobalVariable(g) => {
            let var = &ctx.global_variables[*g];
            match var.space {
                AddressSpace::Handle => Some(ctx.types[var.ty].inner.clone()),
                space => Some(TypeInner::Pointer {
                    base: var.ty,
                    space,
                }),
            }
        }
        Expression::LocalVariable(lv) => Some(TypeInner::Pointer {
            base: func.local_variables[*lv].ty,
            space: AddressSpace::Function,
        }),
        Expression::Load { pointer } => match get(*pointer)? {
            TypeInner::Pointer { base, .. } => Some(ctx.types[*base].inner.clone()),
            TypeInner::ValuePointer {
                size: Some(size),
                scalar,
                ..
            } => Some(TypeInner::Vector {
                size: *size,
                scalar: *scalar,
            }),
            TypeInner::ValuePointer {
                size: None, scalar, ..
            } => Some(TypeInner::Scalar(*scalar)),
            _ => None,
        },
        Expression::Access { base, .. } => infer_access_type(ctx, get(*base)?, None),
        Expression::AccessIndex { base, index } => {
            infer_access_type(ctx, get(*base)?, Some(*index))
        }
        Expression::Splat { size, value } => match get(*value)? {
            TypeInner::Scalar(scalar) => Some(TypeInner::Vector {
                size: *size,
                scalar: *scalar,
            }),
            _ => None,
        },
        Expression::Swizzle { size, vector, .. } => match get(*vector)? {
            TypeInner::Vector { scalar, .. } => Some(TypeInner::Vector {
                size: *size,
                scalar: *scalar,
            }),
            _ => None,
        },
        Expression::Unary { expr, .. } | Expression::Derivative { expr, .. } => get(*expr).cloned(),
        Expression::Binary { op, left, right } => {
            let lt = get(*left)?;
            let rt = get(*right)?;
            match op {
                BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual
                | BinaryOperator::LogicalAnd
                | BinaryOperator::LogicalOr => match lt {
                    TypeInner::Scalar(_) => Some(TypeInner::Scalar(Scalar::BOOL)),
                    TypeInner::Vector { size, .. } => Some(TypeInner::Vector {
                        size: *size,
                        scalar: Scalar::BOOL,
                    }),
                    _ => None,
                },
                BinaryOperator::Multiply => match (lt, rt) {
                    (
                        TypeInner::Matrix {
                            columns: _,
                            rows,
                            scalar,
                        },
                        TypeInner::Vector { .. },
                    ) => Some(TypeInner::Vector {
                        size: *rows,
                        scalar: *scalar,
                    }),
                    (
                        TypeInner::Vector { .. },
                        TypeInner::Matrix {
                            columns,
                            rows: _,
                            scalar,
                        },
                    ) => Some(TypeInner::Vector {
                        size: *columns,
                        scalar: *scalar,
                    }),
                    (
                        TypeInner::Matrix { rows, scalar, .. },
                        TypeInner::Matrix { columns, .. },
                    ) => Some(TypeInner::Matrix {
                        columns: *columns,
                        rows: *rows,
                        scalar: *scalar,
                    }),
                    (TypeInner::Scalar(_), TypeInner::Vector { .. })
                    | (TypeInner::Scalar(_), TypeInner::Matrix { .. }) => Some(rt.clone()),
                    _ => Some(lt.clone()),
                },
                _ => match (lt, rt) {
                    (TypeInner::Scalar(_), TypeInner::Vector { .. }) => Some(rt.clone()),
                    _ => Some(lt.clone()),
                },
            }
        }
        Expression::Select { accept, .. } => get(*accept).cloned(),
        Expression::Relational { fun, argument } => match fun {
            RelationalFunction::All | RelationalFunction::Any => {
                Some(TypeInner::Scalar(Scalar::BOOL))
            }
            RelationalFunction::IsNan | RelationalFunction::IsInf => match get(*argument)? {
                TypeInner::Scalar(_) => Some(TypeInner::Scalar(Scalar::BOOL)),
                TypeInner::Vector { size, .. } => Some(TypeInner::Vector {
                    size: *size,
                    scalar: Scalar::BOOL,
                }),
                _ => None,
            },
        },
        Expression::As {
            expr,
            kind,
            convert,
        } => match get(*expr)? {
            TypeInner::Scalar(s) => Some(TypeInner::Scalar(Scalar {
                kind: *kind,
                width: convert.unwrap_or(s.width),
            })),
            TypeInner::Vector { size, scalar } => Some(TypeInner::Vector {
                size: *size,
                scalar: Scalar {
                    kind: *kind,
                    width: convert.unwrap_or(scalar.width),
                },
            }),
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => Some(TypeInner::Matrix {
                columns: *columns,
                rows: *rows,
                scalar: Scalar {
                    kind: *kind,
                    width: convert.unwrap_or(scalar.width),
                },
            }),
            _ => None,
        },
        Expression::Math { fun, arg, .. } => match fun {
            MathFunction::Dot
            | MathFunction::Length
            | MathFunction::Distance
            | MathFunction::Determinant => Some(TypeInner::Scalar(scalar_of_type_inner(get(*arg)?)?)),
            MathFunction::Pack4x8snorm
            | MathFunction::Pack4x8unorm
            | MathFunction::Pack2x16snorm
            | MathFunction::Pack2x16unorm
            | MathFunction::Pack2x16float
            | MathFunction::Pack4xI8
            | MathFunction::Pack4xU8
            | MathFunction::Pack4xI8Clamp
            | MathFunction::Pack4xU8Clamp => Some(TypeInner::Scalar(Scalar::U32)),
            MathFunction::Unpack4x8snorm | MathFunction::Unpack4x8unorm => {
                Some(TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::F32,
                })
            }
            MathFunction::Unpack2x16snorm
            | MathFunction::Unpack2x16unorm
            | MathFunction::Unpack2x16float => Some(TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            }),
            MathFunction::Unpack4xI8 => Some(TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::I32,
            }),
            MathFunction::Unpack4xU8 => Some(TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            }),
            MathFunction::Modf
            | MathFunction::Frexp
            | MathFunction::Outer
            | MathFunction::Transpose
            | MathFunction::Dot4I8Packed
            | MathFunction::Dot4U8Packed => None,
            _ => get(*arg).cloned(),
        },
        Expression::ImageSample {
            image, depth_ref, ..
        } => {
            if depth_ref.is_some() {
                return Some(TypeInner::Scalar(Scalar::F32));
            }
            match get(*image)? {
                TypeInner::Image { class, .. } => {
                    let (vec_size, scalar) = image_class_result_shape(*class);
                    Some(type_inner_from_shape(vec_size, scalar))
                }
                _ => None,
            }
        }
        Expression::ImageLoad { image, .. } => match get(*image)? {
            TypeInner::Image { class, .. } => {
                let (vec_size, scalar) = image_class_result_shape(*class);
                Some(type_inner_from_shape(vec_size, scalar))
            }
            _ => None,
        },
        Expression::CallResult(callee) => ctx
            .func_ret_types
            .get(callee.index())
            .and_then(|opt| *opt)
            .map(|ty| ctx.types[ty].inner.clone()),
        Expression::AtomicResult { ty, .. }
        | Expression::WorkGroupUniformLoadResult { ty }
        | Expression::SubgroupOperationResult { ty } => Some(ctx.types[*ty].inner.clone()),
        Expression::SubgroupBallotResult => Some(TypeInner::Vector {
            size: VectorSize::Quad,
            scalar: Scalar::U32,
        }),
        Expression::ArrayLength(_) => Some(TypeInner::Scalar(Scalar::U32)),
        Expression::RayQueryProceedResult => Some(TypeInner::Scalar(Scalar::BOOL)),
        Expression::ImageQuery { .. }
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::CooperativeMultiplyAdd { .. } => None,
    }
}

fn infer_access_type(
    ctx: &ModuleContext<'_>,
    base_ty: &TypeInner,
    const_index: Option<u32>,
) -> Option<TypeInner> {
    match base_ty {
        TypeInner::Vector { scalar, .. } => Some(TypeInner::Scalar(*scalar)),
        TypeInner::Matrix { rows, scalar, .. } => Some(TypeInner::Vector {
            size: *rows,
            scalar: *scalar,
        }),
        TypeInner::Array { base, .. } => Some(ctx.types[*base].inner.clone()),
        TypeInner::Struct { members, .. } => {
            let idx = const_index? as usize;
            members.get(idx).map(|m| ctx.types[m.ty].inner.clone())
        }
        TypeInner::Pointer { base, space } => match &ctx.types[*base].inner {
            TypeInner::Vector { scalar, .. } => Some(TypeInner::ValuePointer {
                size: None,
                scalar: *scalar,
                space: *space,
            }),
            TypeInner::Matrix { rows, scalar, .. } => Some(TypeInner::ValuePointer {
                size: Some(*rows),
                scalar: *scalar,
                space: *space,
            }),
            TypeInner::Array { base: elem, .. } => Some(TypeInner::Pointer {
                base: *elem,
                space: *space,
            }),
            TypeInner::Struct { members, .. } => {
                let idx = const_index? as usize;
                members.get(idx).map(|m| TypeInner::Pointer {
                    base: m.ty,
                    space: *space,
                })
            }
            _ => None,
        },
        TypeInner::ValuePointer {
            size: Some(_),
            scalar,
            space,
        } => Some(TypeInner::ValuePointer {
            size: None,
            scalar: *scalar,
            space: *space,
        }),
        _ => None,
    }
}

/// Infer the [`TypeInner`] of every expression in `func` in ascending arena order.
pub(super) fn infer_all_expr_types(ctx: &ModuleContext<'_>, func: &Function) -> Vec<Option<TypeInner>> {
    let mut resolved: Vec<Option<TypeInner>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        resolved[h.index()] = infer_single_expr_type(ctx, func, &resolved, expr);
    }
    resolved
}

fn infer_compact_access_type(
    ctx: &ModuleContext<'_>,
    base_ty: CompactExprType,
    const_index: Option<u32>,
) -> Option<CompactExprType> {
    match base_ty {
        CompactExprType::Value {
            vec_size: Some(_),
            scalar,
        } => Some(CompactExprType::Value {
            vec_size: None,
            scalar,
        }),
        CompactExprType::Matrix { rows, scalar, .. } => Some(CompactExprType::Value {
            vec_size: Some(rows),
            scalar,
        }),
        CompactExprType::TypeHandle(ty) => match &ctx.types[ty].inner {
            TypeInner::Array { base, .. } => Some(compact_from_type_handle(ctx, *base)),
            TypeInner::Struct { members, .. } => {
                let idx = const_index? as usize;
                members
                    .get(idx)
                    .map(|m| compact_from_type_handle(ctx, m.ty))
            }
            _ => None,
        },
        CompactExprType::Pointer { base, space } => match &ctx.types[base].inner {
            TypeInner::Vector { scalar, .. } => Some(CompactExprType::ValuePointer {
                size: None,
                scalar: *scalar,
                space,
            }),
            TypeInner::Matrix { rows, scalar, .. } => Some(CompactExprType::ValuePointer {
                size: Some(*rows),
                scalar: *scalar,
                space,
            }),
            TypeInner::Array { base: elem, .. } => Some(CompactExprType::Pointer {
                base: *elem,
                space,
            }),
            TypeInner::Struct { members, .. } => {
                let idx = const_index? as usize;
                members.get(idx).map(|m| CompactExprType::Pointer {
                    base: m.ty,
                    space,
                })
            }
            _ => None,
        },
        CompactExprType::ValuePointer {
            size: Some(_),
            scalar,
            space,
        } => Some(CompactExprType::ValuePointer {
            size: None,
            scalar,
            space,
        }),
        _ => None,
    }
}

fn infer_single_compact_expr_type(
    ctx: &ModuleContext<'_>,
    func: &Function,
    resolved: &[Option<CompactExprType>],
    expr: &Expression,
) -> Option<CompactExprType> {
    let get = |h: Handle<Expression>| resolved.get(h.index()).copied().flatten();

    match expr {
        Expression::Literal(lit) => Some(CompactExprType::Value {
            vec_size: None,
            scalar: literal_scalar(*lit),
        }),
        Expression::Constant(c) => Some(compact_from_type_handle(ctx, ctx.constants[*c].ty)),
        Expression::Override(o) => Some(compact_from_type_handle(ctx, ctx.overrides[*o].ty)),
        Expression::ZeroValue(ty) | Expression::Compose { ty, .. } => {
            Some(compact_from_type_handle(ctx, *ty))
        }
        Expression::FunctionArgument(idx) => func
            .arguments
            .get(*idx as usize)
            .map(|a| compact_from_type_handle(ctx, a.ty)),
        Expression::GlobalVariable(g) => {
            let var = &ctx.global_variables[*g];
            match var.space {
                AddressSpace::Handle => Some(compact_from_type_handle(ctx, var.ty)),
                space => Some(CompactExprType::Pointer {
                    base: var.ty,
                    space,
                }),
            }
        }
        Expression::LocalVariable(lv) => Some(CompactExprType::Pointer {
            base: func.local_variables[*lv].ty,
            space: AddressSpace::Function,
        }),
        Expression::Load { pointer } => match get(*pointer)? {
            CompactExprType::Pointer { base, .. } => Some(compact_from_type_handle(ctx, base)),
            CompactExprType::ValuePointer { size, scalar, .. } => Some(CompactExprType::Value {
                vec_size: size,
                scalar,
            }),
            _ => None,
        },
        Expression::Access { base, .. } => infer_compact_access_type(ctx, get(*base)?, None),
        Expression::AccessIndex { base, index } => {
            infer_compact_access_type(ctx, get(*base)?, Some(*index))
        }
        Expression::Splat { size, value } => match get(*value)? {
            CompactExprType::Value {
                vec_size: None,
                scalar,
            } => Some(CompactExprType::Value {
                vec_size: Some(*size),
                scalar,
            }),
            _ => None,
        },
        Expression::Swizzle { size, vector, .. } => match get(*vector)? {
            CompactExprType::Value {
                vec_size: Some(_),
                scalar,
            } => Some(CompactExprType::Value {
                vec_size: Some(*size),
                scalar,
            }),
            _ => None,
        },
        Expression::Unary { expr, .. } | Expression::Derivative { expr, .. } => get(*expr),
        Expression::Binary { op, left, right } => {
            let lt = get(*left)?;
            let rt = get(*right)?;
            match op {
                BinaryOperator::Equal
                | BinaryOperator::NotEqual
                | BinaryOperator::Less
                | BinaryOperator::LessEqual
                | BinaryOperator::Greater
                | BinaryOperator::GreaterEqual
                | BinaryOperator::LogicalAnd
                | BinaryOperator::LogicalOr => match lt {
                    CompactExprType::Value { vec_size, .. } => Some(CompactExprType::Value {
                        vec_size,
                        scalar: Scalar::BOOL,
                    }),
                    _ => None,
                },
                BinaryOperator::Multiply => match (lt, rt) {
                    (
                        CompactExprType::Matrix { rows, scalar, .. },
                        CompactExprType::Value {
                            vec_size: Some(_), ..
                        },
                    ) => Some(CompactExprType::Value {
                        vec_size: Some(rows),
                        scalar,
                    }),
                    (
                        CompactExprType::Value {
                            vec_size: Some(_), ..
                        },
                        CompactExprType::Matrix {
                            columns, scalar, ..
                        },
                    ) => Some(CompactExprType::Value {
                        vec_size: Some(columns),
                        scalar,
                    }),
                    (
                        CompactExprType::Matrix { rows, scalar, .. },
                        CompactExprType::Matrix { columns, .. },
                    ) => Some(CompactExprType::Matrix {
                        columns,
                        rows,
                        scalar,
                    }),
                    (
                        CompactExprType::Value { vec_size: None, .. },
                        CompactExprType::Value {
                            vec_size: Some(_), ..
                        },
                    )
                    | (
                        CompactExprType::Value { vec_size: None, .. },
                        CompactExprType::Matrix { .. },
                    ) => Some(rt),
                    _ => Some(lt),
                },
                _ => match (lt, rt) {
                    (
                        CompactExprType::Value { vec_size: None, .. },
                        CompactExprType::Value {
                            vec_size: Some(_), ..
                        },
                    ) => Some(rt),
                    _ => Some(lt),
                },
            }
        }
        Expression::Select { accept, .. } => get(*accept),
        Expression::Relational { fun, argument } => match fun {
            RelationalFunction::All | RelationalFunction::Any => Some(CompactExprType::Value {
                vec_size: None,
                scalar: Scalar::BOOL,
            }),
            RelationalFunction::IsNan | RelationalFunction::IsInf => match get(*argument)? {
                CompactExprType::Value { vec_size, .. } => Some(CompactExprType::Value {
                    vec_size,
                    scalar: Scalar::BOOL,
                }),
                _ => None,
            },
        },
        Expression::As {
            expr,
            kind,
            convert,
        } => match get(*expr)? {
            CompactExprType::Value { vec_size, scalar } => Some(CompactExprType::Value {
                vec_size,
                scalar: Scalar {
                    kind: *kind,
                    width: convert.unwrap_or(scalar.width),
                },
            }),
            CompactExprType::Matrix {
                columns,
                rows,
                scalar,
            } => Some(CompactExprType::Matrix {
                columns,
                rows,
                scalar: Scalar {
                    kind: *kind,
                    width: convert.unwrap_or(scalar.width),
                },
            }),
            _ => None,
        },
        Expression::Math { fun, arg, .. } => match fun {
            MathFunction::Dot
            | MathFunction::Length
            | MathFunction::Distance
            | MathFunction::Determinant => Some(CompactExprType::Value {
                vec_size: None,
                scalar: get(*arg)?.scalar()?,
            }),
            MathFunction::Pack4x8snorm
            | MathFunction::Pack4x8unorm
            | MathFunction::Pack2x16snorm
            | MathFunction::Pack2x16unorm
            | MathFunction::Pack2x16float
            | MathFunction::Pack4xI8
            | MathFunction::Pack4xU8
            | MathFunction::Pack4xI8Clamp
            | MathFunction::Pack4xU8Clamp => Some(CompactExprType::Value {
                vec_size: None,
                scalar: Scalar::U32,
            }),
            MathFunction::Unpack4x8snorm | MathFunction::Unpack4x8unorm => {
                Some(CompactExprType::Value {
                    vec_size: Some(VectorSize::Quad),
                    scalar: Scalar::F32,
                })
            }
            MathFunction::Unpack2x16snorm
            | MathFunction::Unpack2x16unorm
            | MathFunction::Unpack2x16float => Some(CompactExprType::Value {
                vec_size: Some(VectorSize::Bi),
                scalar: Scalar::F32,
            }),
            MathFunction::Unpack4xI8 => Some(CompactExprType::Value {
                vec_size: Some(VectorSize::Quad),
                scalar: Scalar::I32,
            }),
            MathFunction::Unpack4xU8 => Some(CompactExprType::Value {
                vec_size: Some(VectorSize::Quad),
                scalar: Scalar::U32,
            }),
            MathFunction::Modf
            | MathFunction::Frexp
            | MathFunction::Outer
            | MathFunction::Transpose
            | MathFunction::Dot4I8Packed
            | MathFunction::Dot4U8Packed => None,
            _ => get(*arg),
        },
        Expression::ImageSample {
            image, depth_ref, ..
        } => {
            if depth_ref.is_some() {
                return Some(CompactExprType::Value {
                    vec_size: None,
                    scalar: Scalar::F32,
                });
            }
            match get(*image)? {
                CompactExprType::TypeHandle(ty) => match ctx.types[ty].inner {
                    TypeInner::Image { class, .. } => {
                        let (vec_size, scalar) = image_class_result_shape(class);
                        Some(CompactExprType::Value { vec_size, scalar })
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        Expression::ImageLoad { image, .. } => match get(*image)? {
            CompactExprType::TypeHandle(ty) => match ctx.types[ty].inner {
                TypeInner::Image { class, .. } => {
                    let (vec_size, scalar) = image_class_result_shape(class);
                    Some(CompactExprType::Value { vec_size, scalar })
                }
                _ => None,
            },
            _ => None,
        },
        Expression::CallResult(callee) => ctx
            .func_ret_types
            .get(callee.index())
            .and_then(|opt| *opt)
            .map(|ty| compact_from_type_handle(ctx, ty)),
        Expression::AtomicResult { ty, .. }
        | Expression::WorkGroupUniformLoadResult { ty }
        | Expression::SubgroupOperationResult { ty } => Some(compact_from_type_handle(ctx, *ty)),
        Expression::SubgroupBallotResult => Some(CompactExprType::Value {
            vec_size: Some(VectorSize::Quad),
            scalar: Scalar::U32,
        }),
        Expression::ArrayLength(_) => Some(CompactExprType::Value {
            vec_size: None,
            scalar: Scalar::U32,
        }),
        Expression::RayQueryProceedResult => Some(CompactExprType::Value {
            vec_size: None,
            scalar: Scalar::BOOL,
        }),
        Expression::ImageQuery { .. }
        | Expression::RayQueryGetIntersection { .. }
        | Expression::RayQueryVertexPositions { .. }
        | Expression::CooperativeLoad { .. }
        | Expression::CooperativeMultiplyAdd { .. } => None,
    }
}

/// Infer a compact, zero-allocation [`CompactExprType`] for every expression in `func`.
pub(super) fn infer_all_compact_expr_types(
    ctx: &ModuleContext<'_>,
    func: &Function,
) -> Vec<Option<CompactExprType>> {
    let mut resolved: Vec<Option<CompactExprType>> = vec![None; func.expressions.len()];
    for (h, expr) in func.expressions.iter() {
        resolved[h.index()] = infer_single_compact_expr_type(ctx, func, &resolved, expr);
    }
    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_type_inference_matches_full_type_inference_across_ir_forms() {
        let wgsl = r#"
struct Inner {
    vals: vec4<u32>,
    mat: mat4x4<f32>,
    flag: i32,
}

struct Params {
    items: array<Inner, 4>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> out_buf: array<vec4<f32>>;
@group(0) @binding(2) var tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

fn helper(x: vec4<f32>) -> vec4<f32> {
    return x * 2.0;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var local_item: Inner = params.items[gid.x & 3u];
    let lane = local_item.vals.y;
    let col = local_item.mat[1];
    let prod = local_item.mat * vec4<f32>(1.0, 2.0, 3.0, 4.0);
    let cmp = (lane == 7u);
    let bits = bitcast<f32>(lane);
    let d = dot(prod, col);
    let s = textureSampleLevel(tex, samp, vec2<f32>(0.5, 0.5), 0.0);
    let h = helper(select(prod, s, cmp) + vec4<f32>(bits + d));
    let n = arrayLength(&out_buf);
    out_buf[gid.x % n] = h;
}
"#;
        let module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
        let func_ret_types: Vec<Option<Handle<Type>>> = module
            .functions
            .iter()
            .map(|(_, f)| f.result.as_ref().map(|r| r.ty))
            .collect();
        let ctx = ModuleContext {
            types: &module.types,
            constants: &module.constants,
            overrides: &module.overrides,
            global_variables: &module.global_variables,
            func_ret_types: &func_ret_types,
        };

        for ep in &module.entry_points {
            let full = infer_all_expr_types(&ctx, &ep.function);
            let compact = infer_all_compact_expr_types(&ctx, &ep.function);
            assert_eq!(full.len(), compact.len());
            for (i, (f, c)) in full.iter().zip(compact.iter()).enumerate() {
                assert_eq!(
                    f.is_some(),
                    c.is_some(),
                    "presence mismatch at expr {i}: full={f:?}, compact={c:?}"
                );
                if let (Some(ft), Some(ct)) = (f, c) {
                    let full_is_ptr =
                        matches!(ft, TypeInner::Pointer { .. } | TypeInner::ValuePointer { .. });
                    assert_eq!(
                        full_is_ptr,
                        ct.is_pointer(),
                        "pointer mismatch at expr {i}: full={ft:?}, compact={ct:?}"
                    );
                    assert_eq!(
                        value_shape(ft),
                        ct.value_shape(),
                        "value_shape mismatch at expr {i}: full={ft:?}, compact={ct:?}"
                    );
                }
            }
        }
    }
}
