//! Naga IR expression type inference.

use naga::{
    AddressSpace, BinaryOperator, Expression, Function, Handle, ImageClass, Literal, MathFunction,
    RelationalFunction, Scalar, ScalarKind, StorageFormat, TypeInner, VectorSize,
};

use super::ModuleContext;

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
pub(super) fn value_shape(ty: &TypeInner) -> Option<(Option<VectorSize>, Scalar)> {
    match *ty {
        TypeInner::Scalar(s) => Some((None, s)),
        TypeInner::Vector { size, scalar } => Some((Some(size), scalar)),
        _ => None,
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
        Expression::Literal(lit) => Some(TypeInner::Scalar(match lit {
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
        })),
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
                TypeInner::Image { class, .. } => match *class {
                    ImageClass::Sampled { kind, .. } => Some(TypeInner::Vector {
                        size: VectorSize::Quad,
                        scalar: Scalar { kind, width: 4 },
                    }),
                    ImageClass::Depth { .. } => Some(TypeInner::Scalar(Scalar::F32)),
                    ImageClass::Storage { format, .. } => Some(TypeInner::Vector {
                        size: VectorSize::Quad,
                        scalar: storage_format_scalar(format),
                    }),
                    ImageClass::External => Some(TypeInner::Vector {
                        size: VectorSize::Quad,
                        scalar: Scalar::F32,
                    }),
                },
                _ => None,
            }
        }
        Expression::ImageLoad { image, .. } => match get(*image)? {
            TypeInner::Image { class, .. } => match *class {
                ImageClass::Sampled { kind, .. } => Some(TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar { kind, width: 4 },
                }),
                ImageClass::Depth { .. } => Some(TypeInner::Scalar(Scalar::F32)),
                ImageClass::Storage { format, .. } => Some(TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: storage_format_scalar(format),
                }),
                ImageClass::External => Some(TypeInner::Vector {
                    size: VectorSize::Quad,
                    scalar: Scalar::F32,
                }),
            },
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
