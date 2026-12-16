//! Compact Naga IR helper-function builders for standard WebGPU 1.0 Texture/Sampler Banks.
//!
//! Emits at most one WGSL helper per used `(bank_kind, op_signature)` and composes BOTH-banked
//! `(texture + sampler)` calls as an `O(K_t + K_s)` two-level switch.

use naga::{
    BinaryOperator, Block, DerivativeAxis, DerivativeControl, Expression, Function,
    FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageClass, ImageDimension,
    ImageQuery, Literal, MathFunction, Range, SampleLevel, Scalar, ScalarKind, Span, Statement,
    SwitchCase, SwitchValue, SwizzleComponent, Type, TypeInner, VectorSize,
};

use crate::reflect::TexBankKind;

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{ResourceKey, TexDim};
use super::tex_bank_heap::{BankOp, TexBankHelperKey, tex_dim_ord};

struct FnBuild {
    func: Function,
}

impl FnBuild {
    fn new(name: String, args: Vec<(&str, Handle<Type>)>, ret: Handle<Type>) -> Self {
        let func = Function {
            name: Some(name),
            arguments: args
                .into_iter()
                .map(|(n, ty)| FunctionArgument {
                    name: Some(n.to_string()),
                    ty,
                    binding: None,
                })
                .collect(),
            result: Some(FunctionResult {
                ty: ret,
                binding: None,
            }),
            ..Function::default()
        };
        Self { func }
    }

    #[inline]
    fn raw(&mut self, expr: Expression) -> Handle<Expression> {
        self.func.expressions.append(expr, Span::UNDEFINED)
    }

    #[inline]
    fn emit(&mut self, expr: Expression, block: &mut Block) -> Handle<Expression> {
        let h = self.func.expressions.append(expr, Span::UNDEFINED);
        block.push(Statement::Emit(Range::new_from_bounds(h, h)), Span::UNDEFINED);
        h
    }

    #[inline]
    fn call(
        &mut self,
        function: Handle<Function>,
        arguments: Vec<Handle<Expression>>,
        block: &mut Block,
    ) -> Handle<Expression> {
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(function), Span::UNDEFINED);
        block.push(
            Statement::Call {
                function,
                arguments,
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    /// Emit `if (slot >= arrayLength(&lut)) { return zero; } let bs = lut[slot];` and return `bs`.
    fn emit_lut_lookup(
        &mut self,
        slot_arg: Handle<Expression>,
        lut_global: Handle<GlobalVariable>,
        zero_ret: Handle<Expression>,
        block: &mut Block,
    ) -> Handle<Expression> {
        let lut_ptr = self.raw(Expression::GlobalVariable(lut_global));
        let lut_len = self.emit(Expression::ArrayLength(lut_ptr), block);
        let oob = self.emit(
            Expression::Binary {
                op: BinaryOperator::GreaterEqual,
                left: slot_arg,
                right: lut_len,
            },
            block,
        );
        let mut accept = Block::new();
        accept.push(Statement::Return { value: Some(zero_ret) }, Span::UNDEFINED);
        block.push(
            Statement::If {
                condition: oob,
                accept,
                reject: Block::new(),
            },
            Span::UNDEFINED,
        );
        let elem_ptr = self.emit(
            Expression::Access {
                base: lut_ptr,
                index: slot_arg,
            },
            block,
        );
        self.emit(Expression::Load { pointer: elem_ptr }, block)
    }
}

fn gather_swizzle_comp(idx: u8) -> SwizzleComponent {
    match idx & 3 {
        0 => SwizzleComponent::X,
        1 => SwizzleComponent::Y,
        2 => SwizzleComponent::Z,
        _ => SwizzleComponent::W,
    }
}

fn bank_op_tag(op: BankOp) -> &'static str {
    match op {
        BankOp::SampleLevel => "sl",
        BankOp::SampleGrad => "sg",
        BankOp::Gather(0) => "g0",
        BankOp::Gather(1) => "g1",
        BankOp::Gather(2) => "g2",
        BankOp::Gather(_) => "g3",
        BankOp::SampleCompareAuto => "sca",
        BankOp::SampleCompareLevel => "scl",
        BankOp::GatherCompare => "gc",
        BankOp::Load => "ld",
        BankOp::Dims => "dims",
    }
}

fn tex_dim_tag(dim: TexDim, is_depth: bool) -> &'static str {
    match (dim, is_depth) {
        (TexDim::D2, false) => "2d",
        (TexDim::D2, true) => "d2d",
        (TexDim::D2Array, false) => "2da",
        (TexDim::D2Array, true) => "d2da",
        (TexDim::D3, _) => "3d",
        (TexDim::Cube, false) => "c",
        (TexDim::Cube, true) => "dc",
        (TexDim::CubeArray, false) => "ca",
        (TexDim::CubeArray, true) => "dca",
    }
}

impl IrEmitter {
    pub(super) fn get_or_insert_vec2_u32_ty(&mut self) -> Handle<Type> {
        insert_type(
            &mut self.module,
            None,
            TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
        )
    }

    fn get_or_insert_vec4_u32_ty(&mut self) -> Handle<Type> {
        insert_type(
            &mut self.module,
            None,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        )
    }

    fn get_or_insert_sampler_ty(&mut self, comparison: bool) -> Handle<Type> {
        insert_type(&mut self.module, None, TypeInner::Sampler { comparison })
    }

    fn get_or_insert_tex_ty(&mut self, dim: TexDim, is_depth: bool) -> Handle<Type> {
        let (img_dim, arrayed) = match dim {
            TexDim::D2 => (ImageDimension::D2, false),
            TexDim::D2Array => (ImageDimension::D2, true),
            TexDim::D3 => (ImageDimension::D3, false),
            TexDim::Cube => (ImageDimension::Cube, false),
            TexDim::CubeArray => (ImageDimension::Cube, true),
        };
        let class = if is_depth {
            ImageClass::Depth { multi: false }
        } else {
            ImageClass::Sampled {
                kind: ScalarKind::Float,
                multi: false,
            }
        };
        insert_type(
            &mut self.module,
            None,
            TypeInner::Image {
                dim: img_dim,
                arrayed,
                class,
            },
        )
    }

    pub(super) fn call_tex_bank_helper(
        &mut self,
        function: Handle<Function>,
        arguments: Vec<Handle<Expression>>,
    ) -> Handle<Expression> {
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(function), Span::UNDEFINED);
        self.push_stmt(Statement::Call {
            function,
            arguments,
            result: Some(res),
        });
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_case_tex_op(
        fb: &mut FnBuild,
        image: Handle<Expression>,
        sampler: Option<Handle<Expression>>,
        op: BankOp,
        is_array: bool,
        coord_arg: Handle<Expression>,
        layer_arg: Option<Handle<Expression>>,
        extra0: Option<Handle<Expression>>,
        extra1: Option<Handle<Expression>>,
        vec4_u32_ty: Handle<Type>,
        body: &mut Block,
    ) -> Handle<Expression> {
        match op {
            BankOp::SampleLevel => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: None,
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Exact(extra0.unwrap()),
                    depth_ref: None,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::SampleGrad => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: None,
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Gradient {
                        x: extra0.unwrap(),
                        y: extra1.unwrap(),
                    },
                    depth_ref: None,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::Gather(comp) => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: Some(gather_swizzle_comp(comp)),
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Zero,
                    depth_ref: None,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::SampleCompareAuto => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: None,
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Auto,
                    depth_ref: extra0,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::SampleCompareLevel => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: None,
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Zero,
                    depth_ref: extra0,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::GatherCompare => fb.emit(
                Expression::ImageSample {
                    image,
                    sampler: sampler.unwrap(),
                    gather: Some(SwizzleComponent::X),
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    offset: None,
                    level: SampleLevel::Zero,
                    depth_ref: extra0,
                    clamp_to_edge: false,
                },
                body,
            ),
            BankOp::Load => fb.emit(
                Expression::ImageLoad {
                    image,
                    coordinate: coord_arg,
                    array_index: layer_arg,
                    sample: None,
                    level: extra0,
                },
                body,
            ),
            BankOp::Dims => {
                let levels = fb.emit(
                    Expression::ImageQuery {
                        image,
                        query: ImageQuery::NumLevels,
                    },
                    body,
                );
                let one = fb.raw(Expression::Literal(Literal::U32(1)));
                let max_l = fb.emit(
                    Expression::Math {
                        fun: MathFunction::Max,
                        arg: levels,
                        arg1: Some(one),
                        arg2: None,
                        arg3: None,
                    },
                    body,
                );
                let last_l = fb.emit(
                    Expression::Binary {
                        op: BinaryOperator::Subtract,
                        left: max_l,
                        right: one,
                    },
                    body,
                );
                let clamped_mip = fb.emit(
                    Expression::Math {
                        fun: MathFunction::Min,
                        arg: coord_arg,
                        arg1: Some(last_l),
                        arg2: None,
                        arg3: None,
                    },
                    body,
                );
                let sz = fb.emit(
                    Expression::ImageQuery {
                        image,
                        query: ImageQuery::Size {
                            level: Some(clamped_mip),
                        },
                    },
                    body,
                );
                let w = fb.emit(Expression::AccessIndex { base: sz, index: 0 }, body);
                let h = fb.emit(Expression::AccessIndex { base: sz, index: 1 }, body);
                let layers = if is_array {
                    fb.emit(
                        Expression::ImageQuery {
                            image,
                            query: ImageQuery::NumLayers,
                        },
                        body,
                    )
                } else {
                    one
                };
                fb.emit(
                    Expression::Compose {
                        ty: vec4_u32_ty,
                        components: vec![w, h, layers, levels],
                    },
                    body,
                )
            }
        }
    }

    pub(super) fn get_or_build_tex_only_helper(
        &mut self,
        bank: TexBankKind,
        op: BankOp,
    ) -> Option<Handle<Function>> {
        let key = TexBankHelperKey::TexOnly { bank, op };
        if let Some(&f) = self.tex_bank_heap.as_ref().and_then(|p| p.helpers.get(&key)) {
            return Some(f);
        }
        let (lut_global, slot_globals) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&bank)?;
            (set.lut_global, set.slot_globals.clone())
        };
        let is_array = matches!(bank, TexBankKind::Tex2dArray | TexBankKind::Depth2dArray);
        let is_depth = bank == TexBankKind::Depth2dArray;
        let (u32_ty, i32_ty, f32_ty) = (self.types.u32_ty, self.types.i32_ty, self.types.f32_ty);
        let (vec2_f32_ty, vec2_i32_ty, vec4_f32_ty) = (
            self.types.vec2_f32_ty,
            self.types.vec2_i32_ty,
            self.types.vec4_f32_ty,
        );
        let vec4_u32_ty = self.get_or_insert_vec4_u32_ty();
        let samp_ty = self.get_or_insert_sampler_ty(matches!(
            op,
            BankOp::SampleCompareAuto | BankOp::SampleCompareLevel | BankOp::GatherCompare
        ));

        let mut args: Vec<(&str, Handle<Type>)> = vec![("slot", u32_ty)];
        let has_samp = !matches!(op, BankOp::Load | BankOp::Dims);
        if has_samp {
            args.push(("samp", samp_ty));
        }
        let ret_ty = match op {
            BankOp::Dims => {
                args.push(("mip", u32_ty));
                vec4_u32_ty
            }
            BankOp::Load => {
                args.push(("xy", vec2_i32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("mip", i32_ty));
                if is_depth { f32_ty } else { vec4_f32_ty }
            }
            BankOp::SampleLevel => {
                args.push(("uv", vec2_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("lod", f32_ty));
                vec4_f32_ty
            }
            BankOp::SampleGrad => {
                args.push(("uv", vec2_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("ddx", vec2_f32_ty));
                args.push(("ddy", vec2_f32_ty));
                vec4_f32_ty
            }
            BankOp::Gather(_) => {
                args.push(("uv", vec2_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                vec4_f32_ty
            }
            BankOp::SampleCompareAuto | BankOp::SampleCompareLevel => {
                args.push(("uv", vec2_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("zref", f32_ty));
                f32_ty
            }
            BankOp::GatherCompare => {
                args.push(("uv", vec2_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("zref", f32_ty));
                vec4_f32_ty
            }
        };

        let tag = bank
            .slot_prefix()
            .trim_start_matches("pg6_tb_")
            .trim_end_matches('_');
        let mut fb = FnBuild::new(format!("pg6_tb_{tag}_{}", bank_op_tag(op)), args, ret_ty);
        let slot_arg = fb.raw(Expression::FunctionArgument(0));
        let mut idx = 1u32;
        let samp_arg = has_samp.then(|| {
            let a = fb.raw(Expression::FunctionArgument(idx));
            idx += 1;
            a
        });
        let coord_arg = fb.raw(Expression::FunctionArgument(idx));
        idx += 1;
        let layer_arg = (is_array && op != BankOp::Dims).then(|| {
            let a = fb.raw(Expression::FunctionArgument(idx));
            idx += 1;
            a
        });
        let extra0 = matches!(
            op,
            BankOp::SampleLevel
                | BankOp::SampleGrad
                | BankOp::SampleCompareAuto
                | BankOp::SampleCompareLevel
                | BankOp::GatherCompare
                | BankOp::Load
        )
        .then(|| {
            let a = fb.raw(Expression::FunctionArgument(idx));
            idx += 1;
            a
        });
        let extra1 = (op == BankOp::SampleGrad).then(|| fb.raw(Expression::FunctionArgument(idx)));

        let zero_ret = fb.raw(Expression::ZeroValue(ret_ty));
        let mut root = Block::new();
        let bs = fb.emit_lut_lookup(slot_arg, lut_global, zero_ret, &mut root);

        let mut cases = Vec::with_capacity(slot_globals.len() + 1);
        for (s, &g) in slot_globals.iter().enumerate() {
            let mut case_body = Block::new();
            let image = fb.raw(Expression::GlobalVariable(g));
            let val = Self::emit_case_tex_op(
                &mut fb,
                image,
                samp_arg,
                op,
                is_array,
                coord_arg,
                layer_arg,
                extra0,
                extra1,
                vec4_u32_ty,
                &mut case_body,
            );
            case_body.push(Statement::Return { value: Some(val) }, Span::UNDEFINED);
            cases.push(SwitchCase {
                value: SwitchValue::U32(s as u32),
                body: case_body,
                fall_through: false,
            });
        }
        let mut def_body = Block::new();
        def_body.push(Statement::Return { value: Some(zero_ret) }, Span::UNDEFINED);
        cases.push(SwitchCase {
            value: SwitchValue::Default,
            body: def_body,
            fall_through: false,
        });
        root.push(Statement::Switch { selector: bs, cases }, Span::UNDEFINED);
        fb.func.body = root;
        let f_handle = self.module.functions.append(fb.func, Span::UNDEFINED);
        if let Some(plan) = self.tex_bank_heap.as_mut() {
            plan.helpers.insert(key, f_handle);
        }
        Some(f_handle)
    }

    pub(super) fn get_or_build_samp_only_helper(
        &mut self,
        tex_dim: TexDim,
        tex_is_depth: bool,
        samp_bank: TexBankKind,
        op: BankOp,
    ) -> Option<Handle<Function>> {
        let key = TexBankHelperKey::SampOnly {
            tex_dim_ord: tex_dim_ord(tex_dim),
            tex_is_depth,
            samp_bank,
            op,
        };
        if let Some(&f) = self.tex_bank_heap.as_ref().and_then(|p| p.helpers.get(&key)) {
            return Some(f);
        }
        let (lut_global, slot_globals) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&samp_bank)?;
            (set.lut_global, set.slot_globals.clone())
        };
        let is_array = matches!(tex_dim, TexDim::D2Array | TexDim::CubeArray);
        let coord_ty = match tex_dim {
            TexDim::D2 | TexDim::D2Array => self.types.vec2_f32_ty,
            TexDim::D3 | TexDim::Cube | TexDim::CubeArray => self.types.vec3_f32_ty,
        };
        let tex_ty = self.get_or_insert_tex_ty(tex_dim, tex_is_depth);
        let (u32_ty, i32_ty, f32_ty, vec4_f32_ty) = (
            self.types.u32_ty,
            self.types.i32_ty,
            self.types.f32_ty,
            self.types.vec4_f32_ty,
        );
        let vec4_u32_ty = self.get_or_insert_vec4_u32_ty();

        let mut args: Vec<(&str, Handle<Type>)> =
            vec![("tex", tex_ty), ("sslot", u32_ty), ("uv", coord_ty)];
        if is_array {
            args.push(("layer", i32_ty));
        }
        let ret_ty = match op {
            BankOp::SampleLevel => {
                args.push(("lod", f32_ty));
                vec4_f32_ty
            }
            BankOp::SampleGrad => {
                args.push(("ddx", coord_ty));
                args.push(("ddy", coord_ty));
                vec4_f32_ty
            }
            BankOp::Gather(_) => vec4_f32_ty,
            BankOp::SampleCompareAuto | BankOp::SampleCompareLevel => {
                args.push(("zref", f32_ty));
                f32_ty
            }
            BankOp::GatherCompare => {
                args.push(("zref", f32_ty));
                vec4_f32_ty
            }
            BankOp::Load | BankOp::Dims => return None,
        };

        let s_tag = if samp_bank == TexBankKind::ComparisonSampler { "cs" } else { "s" };
        let name = format!("pg6_tb_{s_tag}_{}_{}", tex_dim_tag(tex_dim, tex_is_depth), bank_op_tag(op));
        let mut fb = FnBuild::new(name, args, ret_ty);
        let tex_arg = fb.raw(Expression::FunctionArgument(0));
        let slot_arg = fb.raw(Expression::FunctionArgument(1));
        let coord_arg = fb.raw(Expression::FunctionArgument(2));
        let mut idx = 3u32;
        let layer_arg = is_array.then(|| {
            let a = fb.raw(Expression::FunctionArgument(idx));
            idx += 1;
            a
        });
        let extra0 = matches!(
            op,
            BankOp::SampleLevel
                | BankOp::SampleGrad
                | BankOp::SampleCompareAuto
                | BankOp::SampleCompareLevel
                | BankOp::GatherCompare
        )
        .then(|| {
            let a = fb.raw(Expression::FunctionArgument(idx));
            idx += 1;
            a
        });
        let extra1 = (op == BankOp::SampleGrad).then(|| fb.raw(Expression::FunctionArgument(idx)));

        let zero_ret = fb.raw(Expression::ZeroValue(ret_ty));
        let mut root = Block::new();
        let ss = fb.emit_lut_lookup(slot_arg, lut_global, zero_ret, &mut root);

        let mut cases = Vec::with_capacity(slot_globals.len() + 1);
        for (s, &g) in slot_globals.iter().enumerate() {
            let mut case_body = Block::new();
            let sampler = fb.raw(Expression::GlobalVariable(g));
            let val = Self::emit_case_tex_op(
                &mut fb,
                tex_arg,
                Some(sampler),
                op,
                is_array,
                coord_arg,
                layer_arg,
                extra0,
                extra1,
                vec4_u32_ty,
                &mut case_body,
            );
            case_body.push(Statement::Return { value: Some(val) }, Span::UNDEFINED);
            cases.push(SwitchCase {
                value: SwitchValue::U32(s as u32),
                body: case_body,
                fall_through: false,
            });
        }
        let mut def_body = Block::new();
        def_body.push(Statement::Return { value: Some(zero_ret) }, Span::UNDEFINED);
        cases.push(SwitchCase {
            value: SwitchValue::Default,
            body: def_body,
            fall_through: false,
        });
        root.push(Statement::Switch { selector: ss, cases }, Span::UNDEFINED);
        fb.func.body = root;
        let f_handle = self.module.functions.append(fb.func, Span::UNDEFINED);
        if let Some(plan) = self.tex_bank_heap.as_mut() {
            plan.helpers.insert(key, f_handle);
        }
        Some(f_handle)
    }

    /// Build or fetch an `O(K_t + K_s)` BOTH-banked helper: outer `switch` over `0..K_s-1`
    /// samplers, calling the `TexOnly` helper (`0..K_t-1` textures).
    pub(super) fn get_or_build_both_helper(
        &mut self,
        tex_bank: TexBankKind,
        samp_bank: TexBankKind,
        op: BankOp,
    ) -> Option<Handle<Function>> {
        let key = TexBankHelperKey::Both {
            tex_bank,
            samp_bank,
            op,
        };
        if let Some(&f) = self.tex_bank_heap.as_ref().and_then(|p| p.helpers.get(&key)) {
            return Some(f);
        }
        let inner_fn = self.get_or_build_tex_only_helper(tex_bank, op)?;
        let (samp_lut, samp_slots) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&samp_bank)?;
            (set.lut_global, set.slot_globals.clone())
        };
        let is_array = matches!(tex_bank, TexBankKind::Tex2dArray | TexBankKind::Depth2dArray);
        let (u32_ty, i32_ty, f32_ty, vec2_f32_ty, vec4_f32_ty) = (
            self.types.u32_ty,
            self.types.i32_ty,
            self.types.f32_ty,
            self.types.vec2_f32_ty,
            self.types.vec4_f32_ty,
        );

        let mut args: Vec<(&str, Handle<Type>)> =
            vec![("tslot", u32_ty), ("sslot", u32_ty), ("uv", vec2_f32_ty)];
        if is_array {
            args.push(("layer", i32_ty));
        }
        let ret_ty = match op {
            BankOp::SampleLevel => {
                args.push(("lod", f32_ty));
                vec4_f32_ty
            }
            BankOp::SampleGrad => {
                args.push(("ddx", vec2_f32_ty));
                args.push(("ddy", vec2_f32_ty));
                vec4_f32_ty
            }
            BankOp::Gather(_) => vec4_f32_ty,
            BankOp::SampleCompareAuto | BankOp::SampleCompareLevel => {
                args.push(("zref", f32_ty));
                f32_ty
            }
            BankOp::GatherCompare => {
                args.push(("zref", f32_ty));
                vec4_f32_ty
            }
            BankOp::Load | BankOp::Dims => return None,
        };

        let s_tag = if samp_bank == TexBankKind::ComparisonSampler { "cs" } else { "s" };
        let t_tag = tex_bank
            .slot_prefix()
            .trim_start_matches("pg6_tb_")
            .trim_end_matches('_');
        let n_args = args.len() as u32;
        let mut fb = FnBuild::new(
            format!("pg6_tb_both_{t_tag}_{s_tag}_{}", bank_op_tag(op)),
            args,
            ret_ty,
        );
        let tslot_arg = fb.raw(Expression::FunctionArgument(0));
        let sslot_arg = fb.raw(Expression::FunctionArgument(1));
        let fwd_args: Vec<_> = (2..n_args)
            .map(|i| fb.raw(Expression::FunctionArgument(i)))
            .collect();

        let zero_ret = fb.raw(Expression::ZeroValue(ret_ty));
        let mut root = Block::new();
        let ss = fb.emit_lut_lookup(sslot_arg, samp_lut, zero_ret, &mut root);

        let mut cases = Vec::with_capacity(samp_slots.len() + 1);
        for (s, &sg) in samp_slots.iter().enumerate() {
            let mut case_body = Block::new();
            let samp_expr = fb.raw(Expression::GlobalVariable(sg));
            let mut call_args = Vec::with_capacity(2 + fwd_args.len());
            call_args.push(tslot_arg);
            call_args.push(samp_expr);
            call_args.extend_from_slice(&fwd_args);
            let val = fb.call(inner_fn, call_args, &mut case_body);
            case_body.push(Statement::Return { value: Some(val) }, Span::UNDEFINED);
            cases.push(SwitchCase {
                value: SwitchValue::U32(s as u32),
                body: case_body,
                fall_through: false,
            });
        }
        let mut def_body = Block::new();
        def_body.push(Statement::Return { value: Some(zero_ret) }, Span::UNDEFINED);
        cases.push(SwitchCase {
            value: SwitchValue::Default,
            body: def_body,
            fall_through: false,
        });
        root.push(Statement::Switch { selector: ss, cases }, Span::UNDEFINED);
        fb.func.body = root;
        let f_handle = self.module.functions.append(fb.func, Span::UNDEFINED);
        if let Some(plan) = self.tex_bank_heap.as_mut() {
            plan.helpers.insert(key, f_handle);
        }
        Some(f_handle)
    }

    /// Queries `(width, height, layers, num_levels)` for a banked texture (`tsharp_dims.rs` /
    /// `image_get_resinfo` / `_o` texel offsets).
    pub(super) fn emit_tex_bank_dims(
        &mut self,
        bank: TexBankKind,
        srsrc: u8,
        mip: Handle<Expression>,
    ) -> Option<Handle<Expression>> {
        let f = self.get_or_build_tex_only_helper(bank, BankOp::Dims)?;
        let slot = self.load_tsharp_slot(srsrc);
        Some(self.call_tex_bank_helper(f, vec![slot, mip]))
    }

    /// Interop hook for `cube_array_heap.rs`: samples a `texture_cube_array<f32>` through a banked
    /// `Sampler` when a shader combines `lane_indexed` cubemaps with `lane_indexed` samplers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_emit_cube_array_with_banked_sampler(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        skey: ResourceKey,
        ssamp: u8,
        dir: Handle<Expression>,
        layer: Handle<Expression>,
        level: SampleLevel,
    ) -> Option<Handle<Expression>> {
        let samp_bank = self
            .tex_bank_heap
            .as_ref()?
            .samp_key_banks
            .get(&skey)
            .and_then(|&(norm, _)| norm)?;
        let sslot = self.load_ssharp_slot(ssamp);
        let tex_expr = self.raw_expr(Expression::GlobalVariable(tex_global));
        let (op, extra) = match level {
            SampleLevel::Exact(lod) => (BankOp::SampleLevel, vec![lod]),
            SampleLevel::Gradient { x, y } => (BankOp::SampleGrad, vec![x, y]),
            SampleLevel::Bias(b) => {
                let ddx = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::X,
                    ctrl: DerivativeControl::None,
                    expr: dir,
                });
                let ddy = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::Y,
                    ctrl: DerivativeControl::None,
                    expr: dir,
                });
                let scale = self.emit_expr(Expression::Math {
                    fun: MathFunction::Exp2,
                    arg: b,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let sx = self.emit_bin(BinaryOperator::Multiply, ddx, scale);
                let sy = self.emit_bin(BinaryOperator::Multiply, ddy, scale);
                (BankOp::SampleGrad, vec![sx, sy])
            }
            SampleLevel::Auto => {
                let ddx = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::X,
                    ctrl: DerivativeControl::None,
                    expr: dir,
                });
                let ddy = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::Y,
                    ctrl: DerivativeControl::None,
                    expr: dir,
                });
                (BankOp::SampleGrad, vec![ddx, ddy])
            }
            SampleLevel::Zero => (BankOp::SampleLevel, vec![self.lit_f32(0.0)]),
        };
        let f = self.get_or_build_samp_only_helper(TexDim::CubeArray, false, samp_bank, op)?;
        let mut args = vec![tex_expr, sslot, dir, layer];
        args.extend(extra);
        Some(self.call_tex_bank_helper(f, args))
    }
}
