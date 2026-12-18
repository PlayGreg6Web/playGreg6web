//! Compact Naga IR helper-function builders for standard WebGPU 1.0 Texture/Sampler Banks.
//!
//! Emits at most one WGSL helper per used `(bank_kind, op_signature)` and composes BOTH-banked
//! `(texture + sampler)` calls as an `O(K_t + K_s)` two-level switch.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Block, DerivativeAxis, DerivativeControl, Expression,
    Function, FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageClass, ImageDimension,
    ImageQuery, Literal, MathFunction, MemoryDecorations, Range, ResourceBinding, SampleLevel,
    Scalar, ScalarKind, Span, Statement, StorageAccess, SwitchCase, SwitchValue, SwizzleComponent,
    Type, TypeInner, VectorSize,
};

use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::rdna2_cfg::ControlFlowGraph;
use crate::reflect::TexBankKind;

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{ProgramPlan, ResourceKey, StorageDispatch, TexDim, mimg_addr_layout};
use super::tex_bank_heap::{BankOp, TexBankHelperKey, tex_dim_ord};
use super::types::{WgslBindingInfo, WgslBindingSource};

/// Maximum uniform buffers allowed per shader stage (WebGPU / Dawn `maxUniformBuffersPerShaderStage = 12`).
pub(super) const MAX_STAGE_UNIFORM_BUFFERS: usize = 12;

/// Number of `vec4<u32>` entries in a UBO-backed texture bank LUT (`4096 * 16 = 65,536` bytes =
/// WebGPU `maxUniformBufferBindingSize`, covering `16,384` descriptor-heap slots).
pub(super) const UBO_LUT_TEX_VEC4S: u32 = 4096;

/// Number of `vec4<u32>` entries in a UBO-backed sampler bank LUT (`512 * 16 = 8,192` bytes,
/// covering `2,048` sampler-heap slots = runtime `kMaxScannedSamplerSlots`).
pub(super) const UBO_LUT_SAMP_VEC4S: u32 = 512;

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

    /// Emit bounds-checked LUT lookup into `bs`.
    /// - Storage LUT (`lut_ubo_elems == None`): `if (slot >= arrayLength(&lut)) { return zero; } let bs = lut[slot];`
    /// - Uniform LUT (`lut_ubo_elems == Some(n)`): `if (slot >= n) { return zero; } let bs = lut[slot >> 2u][slot & 3u];`
    fn emit_lut_lookup(
        &mut self,
        slot_arg: Handle<Expression>,
        lut_global: Handle<GlobalVariable>,
        lut_ubo_elems: Option<u32>,
        zero_ret: Handle<Expression>,
        block: &mut Block,
    ) -> Handle<Expression> {
        let lut_ptr = self.raw(Expression::GlobalVariable(lut_global));
        if let Some(n_elems) = lut_ubo_elems {
            let max_elems = self.raw(Expression::Literal(Literal::U32(n_elems)));
            let oob = self.emit(
                Expression::Binary {
                    op: BinaryOperator::GreaterEqual,
                    left: slot_arg,
                    right: max_elems,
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
            let two = self.raw(Expression::Literal(Literal::U32(2)));
            let three = self.raw(Expression::Literal(Literal::U32(3)));
            let vec_idx = self.emit(
                Expression::Binary {
                    op: BinaryOperator::ShiftRight,
                    left: slot_arg,
                    right: two,
                },
                block,
            );
            let comp_idx = self.emit(
                Expression::Binary {
                    op: BinaryOperator::And,
                    left: slot_arg,
                    right: three,
                },
                block,
            );
            let vec_ptr = self.emit(
                Expression::Access {
                    base: lut_ptr,
                    index: vec_idx,
                },
                block,
            );
            let vec_val = self.emit(Expression::Load { pointer: vec_ptr }, block);
            return self.emit(
                Expression::Access {
                    base: vec_val,
                    index: comp_idx,
                },
                block,
            );
        }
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
        let (lut_global, lut_ubo_elems, slot_globals) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&bank)?;
            (set.lut_global, set.lut_ubo_elems, set.slot_globals.clone())
        };
        let is_cube_arr = bank == TexBankKind::CubeArray;
        if is_cube_arr && op == BankOp::Load {
            return None;
        }
        let is_array = matches!(
            bank,
            TexBankKind::Tex2dArray | TexBankKind::Depth2dArray | TexBankKind::CubeArray
        );
        let is_depth = bank == TexBankKind::Depth2dArray;
        let (u32_ty, i32_ty, f32_ty) = (self.types.u32_ty, self.types.i32_ty, self.types.f32_ty);
        let coord_f32_ty = if is_cube_arr {
            self.types.vec3_f32_ty
        } else {
            self.types.vec2_f32_ty
        };
        let (vec2_i32_ty, vec4_f32_ty) = (self.types.vec2_i32_ty, self.types.vec4_f32_ty);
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
                args.push(("uv", coord_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("lod", f32_ty));
                vec4_f32_ty
            }
            BankOp::SampleGrad => {
                args.push(("uv", coord_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("ddx", coord_f32_ty));
                args.push(("ddy", coord_f32_ty));
                vec4_f32_ty
            }
            BankOp::Gather(_) => {
                args.push(("uv", coord_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                vec4_f32_ty
            }
            BankOp::SampleCompareAuto | BankOp::SampleCompareLevel => {
                args.push(("uv", coord_f32_ty));
                if is_array {
                    args.push(("layer", i32_ty));
                }
                args.push(("zref", f32_ty));
                f32_ty
            }
            BankOp::GatherCompare => {
                args.push(("uv", coord_f32_ty));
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
        let bs = fb.emit_lut_lookup(slot_arg, lut_global, lut_ubo_elems, zero_ret, &mut root);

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
        let (lut_global, lut_ubo_elems, slot_globals) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&samp_bank)?;
            (set.lut_global, set.lut_ubo_elems, set.slot_globals.clone())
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
        let ss = fb.emit_lut_lookup(slot_arg, lut_global, lut_ubo_elems, zero_ret, &mut root);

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
        let (samp_lut, samp_lut_ubo_elems, samp_slots) = {
            let set = self.tex_bank_heap.as_ref()?.banks.get(&samp_bank)?;
            (set.lut_global, set.lut_ubo_elems, set.slot_globals.clone())
        };
        let is_array = matches!(
            tex_bank,
            TexBankKind::Tex2dArray | TexBankKind::Depth2dArray | TexBankKind::CubeArray
        );
        let coord_f32_ty = if tex_bank == TexBankKind::CubeArray {
            self.types.vec3_f32_ty
        } else {
            self.types.vec2_f32_ty
        };
        let (u32_ty, i32_ty, f32_ty, vec4_f32_ty) = (
            self.types.u32_ty,
            self.types.i32_ty,
            self.types.f32_ty,
            self.types.vec4_f32_ty,
        );

        let mut args: Vec<(&str, Handle<Type>)> =
            vec![("tslot", u32_ty), ("sslot", u32_ty), ("uv", coord_f32_ty)];
        if is_array {
            args.push(("layer", i32_ty));
        }
        let ret_ty = match op {
            BankOp::SampleLevel => {
                args.push(("lod", f32_ty));
                vec4_f32_ty
            }
            BankOp::SampleGrad => {
                args.push(("ddx", coord_f32_ty));
                args.push(("ddy", coord_f32_ty));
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
        let ss = fb.emit_lut_lookup(sslot_arg, samp_lut, samp_lut_ubo_elems, zero_ret, &mut root);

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

/// Emits a TexBank LUT global variable and pushes its `WgslBindingInfo`.
/// - `use_ubo == false`: `var<storage, read> pg6_*_lut: array<u32>;` (`lut_ubo_elems = None`).
/// - `use_ubo == true`: `var<uniform> pg6_*_lut: array<vec4<u32>, N>;` (`lut_ubo_elems = Some(N * 4)`),
///   using a uniform buffer slot instead of a storage buffer slot (16-byte uniform stride compliant).
pub(super) fn emit_bank_lut_global(
    emitter: &mut IrEmitter,
    kind: TexBankKind,
    lut_binding: u32,
    use_ubo: bool,
) -> (Handle<GlobalVariable>, Option<u32>) {
    let lut_name = kind.lut_name();
    if use_ubo {
        let vec4_count = if kind.is_sampler() {
            UBO_LUT_SAMP_VEC4S
        } else {
            UBO_LUT_TEX_VEC4S
        };
        let vec4_u32_ty = emitter.get_or_insert_vec4_u32_ty();
        let ubo_arr_ty = insert_type(
            &mut emitter.module,
            None,
            TypeInner::Array {
                base: vec4_u32_ty,
                size: ArraySize::Constant(NonZeroU32::new(vec4_count).unwrap()),
                stride: 16,
            },
        );
        let lut_global = emitter.module.global_variables.append(
            GlobalVariable {
                name: Some(lut_name.to_string()),
                space: AddressSpace::Uniform,
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: lut_binding,
                }),
                ty: ubo_arr_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        emitter.emitted_bindings.push(WgslBindingInfo {
            group: 0,
            binding: lut_binding,
            kind: "uniform",
            name: lut_name.to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(vec4_count.saturating_mul(16)),
            highest_vec4_offset: Some(vec4_count.saturating_sub(1)),
            source: Some(WgslBindingSource::TexBankLut(kind)),
            unresolved_reason: None,
            sample_type: None,
        });
        (lut_global, Some(vec4_count.saturating_mul(4)))
    } else {
        let u32_arr_ty = insert_type(
            &mut emitter.module,
            None,
            TypeInner::Array {
                base: emitter.types.u32_ty,
                size: ArraySize::Dynamic,
                stride: 4,
            },
        );
        let lut_global = emitter.module.global_variables.append(
            GlobalVariable {
                name: Some(lut_name.to_string()),
                space: AddressSpace::Storage {
                    access: StorageAccess::LOAD,
                },
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: lut_binding,
                }),
                ty: u32_arr_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        emitter.emitted_bindings.push(WgslBindingInfo {
            group: 0,
            binding: lut_binding,
            kind: "read-only-storage",
            name: lut_name.to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(4),
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::TexBankLut(kind)),
            unresolved_reason: None,
            sample_type: None,
        });
        (lut_global, None)
    }
}

/// Computes available `(storage_luts, ubo_luts)` for TexBank LUT allocation.
/// When storage buffer slots are exhausted (`avail_storage == 0`, e.g. 16-SB deferred-lighting
/// giants), falls back cleanly to uniform buffer slots (`maxUniformBuffersPerShaderStage = 12`).
pub(super) fn compute_lut_budgets(
    emitted_bindings: &[WgslBindingInfo],
    max_stage_storage_buffers: usize,
) -> (usize, usize) {
    let existing_storage = emitted_bindings
        .iter()
        .filter(|b| matches!(b.kind, "storage" | "read-only-storage"))
        .count();
    let writable_storage = emitted_bindings
        .iter()
        .filter(|b| b.kind == "storage")
        .count();
    let existing_uniform = emitted_bindings
        .iter()
        .filter(|b| b.kind == "uniform")
        .count();
    let pinned_uniform = emitted_bindings
        .iter()
        .filter(|b| {
            b.kind == "uniform"
                && matches!(
                    b.source,
                    Some(
                        WgslBindingSource::RootConstants { .. }
                            | WgslBindingSource::SbufStrideTable
                            | WgslBindingSource::TexBankLut(_)
                    )
                )
        })
        .count();
    let avail_storage = max_stage_storage_buffers.saturating_sub(existing_storage);
    // When `writable_storage + 1 < 16`, post-opt `ro_pack` can pack excess `Rdna2Cbv` uniform
    // buffers into `pg6_ro_pack`, so only pinned uniforms permanently occupy the 12 UBO slots.
    // Otherwise (15-16 writable storage buffers leave no slot for `ro_pack`), only currently
    // free uniform slots are available.
    let avail_ubo = if writable_storage + 1 < max_stage_storage_buffers {
        MAX_STAGE_UNIFORM_BUFFERS.saturating_sub(pinned_uniform)
    } else {
        MAX_STAGE_UNIFORM_BUFFERS.saturating_sub(existing_uniform)
    };
    (avail_storage, avail_ubo)
}

/// Computes a per-instruction CFG reachability mask over `active`.
pub(super) fn compute_cfg_reachable(active: &[Rdna2Instruction]) -> Vec<bool> {
    let mut reachable = vec![false; active.len()];
    let cfg = ControlFlowGraph::from_instructions(active);
    let Some(entry) = cfg.entry() else {
        return reachable;
    };
    let mut visited = vec![false; cfg.blocks.len()];
    let mut stack = vec![entry];
    visited[entry] = true;
    while let Some(bid) = stack.pop() {
        let block = &cfg.blocks[bid];
        if block.synthetic_exit {
            continue;
        }
        for i in block.instr_range.clone() {
            if let Some(slot) = reachable.get_mut(i) {
                *slot = true;
            }
        }
        for succ in block.terminator.successors() {
            if let Some(v) = visited.get_mut(succ)
                && !*v
            {
                *v = true;
                stack.push(succ);
            }
        }
    }
    reachable
}

/// Live (CFG-reachable, non-noop) texture and sampler resource keys referenced by `active`.
pub(super) struct LiveTexSampSets {
    pub(super) tex: BTreeSet<ResourceKey>,
    pub(super) cmp_tex: BTreeSet<ResourceKey>,
    pub(super) samp: BTreeSet<ResourceKey>,
    pub(super) cmp_samp: BTreeSet<ResourceKey>,
}

fn push_dispatch_keys(disp: &StorageDispatch, out: &mut BTreeSet<ResourceKey>) {
    match disp {
        StorageDispatch::TwoWayChoice { keys, .. } => out.extend(keys.iter().copied()),
        StorageDispatch::BoundedIndexed { keys, .. } => out.extend(keys.iter().copied()),
    }
}

/// Collects CFG-reachable live sampled-texture and sampler keys, excluding dead/unreachable
/// `dead_tex_dims` and `dmask == 0` no-op MIMG sites.
pub(super) fn collect_live_tex_and_samp_sets(
    plan: &ProgramPlan,
    active: &[Rdna2Instruction],
    reachable: &[bool],
) -> LiveTexSampSets {
    let mut out = LiveTexSampSets {
        tex: BTreeSet::new(),
        cmp_tex: BTreeSet::new(),
        samp: BTreeSet::new(),
        cmp_samp: BTreeSet::new(),
    };
    for (idx, inst) in active.iter().enumerate() {
        if !reachable.get(idx).copied().unwrap_or(false) {
            continue;
        }
        let Rdna2Detail::Mimg {
            op,
            dmask,
            srsrc,
            ssamp,
            ..
        } = inst.detail
        else {
            continue;
        };
        if op == 0x0E {
            if (dmask & 0xF) == 0 {
                continue;
            }
            if let Some(d) = plan.inst_tex_dispatches.get(&idx) {
                push_dispatch_keys(d, &mut out.tex);
            } else {
                let k = plan
                    .inst_tex_keys
                    .get(&idx)
                    .copied()
                    .unwrap_or(ResourceKey::RawSlot(srsrc));
                out.tex.insert(k);
            }
            continue;
        }
        let Some(layout) = mimg_addr_layout(op) else {
            continue;
        };
        if layout.is_store || layout.is_atomic {
            continue;
        }
        if (dmask & 0xF) == 0 && !layout.is_gather4 && !layout.is_get_lod {
            continue;
        }
        let is_cmp = layout.compare_off.is_some();
        if let Some(d) = plan.inst_tex_dispatches.get(&idx) {
            push_dispatch_keys(d, &mut out.tex);
            if is_cmp {
                push_dispatch_keys(d, &mut out.cmp_tex);
            }
        } else {
            let k = plan
                .inst_tex_keys
                .get(&idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(srsrc));
            out.tex.insert(k);
            if is_cmp {
                out.cmp_tex.insert(k);
            }
        }
        if !layout.is_load {
            if let Some(d) = plan.inst_samp_dispatches.get(&idx) {
                push_dispatch_keys(d, &mut out.samp);
                if is_cmp {
                    push_dispatch_keys(d, &mut out.cmp_samp);
                }
            } else {
                let k = plan
                    .inst_samp_keys
                    .get(&idx)
                    .copied()
                    .unwrap_or(ResourceKey::RawSlot(ssamp));
                out.samp.insert(k);
                if is_cmp {
                    out.cmp_samp.insert(k);
                }
            }
        }
    }
    for (&smem_idx, defs) in &plan.tsharp_dims.defs {
        if !reachable.get(smem_idx).copied().unwrap_or(false) {
            continue;
        }
        for &(_, key, is_storage) in defs {
            if !is_storage {
                out.tex.insert(key);
            }
        }
    }
    out
}

/// Counts live (CFG-reachable, non-banked) sampled texture and sampler bindings so dead/unreferenced
/// static bindings are excluded before computing adaptive TexBank `K` headroom.
pub(super) fn count_live_non_banked_slots(
    plan: &ProgramPlan,
    live: &LiveTexSampSets,
    cand_tex: &BTreeMap<ResourceKey, (Option<TexBankKind>, Option<TexBankKind>)>,
    cand_samp: &BTreeMap<ResourceKey, (Option<TexBankKind>, Option<TexBankKind>)>,
) -> (usize, usize) {
    let mut live_tex_slots = 0usize;
    for &key in &plan.tex_slots {
        if cand_tex.contains_key(&key) || !live.tex.contains(&key) {
            continue;
        }
        live_tex_slots += 1;
        let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
        let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
        if !is_depth
            && plan.tex_compare_split.contains(&key)
            && raw_dim.supports_depth()
            && live.cmp_tex.contains(&key)
        {
            live_tex_slots += 1;
        }
    }
    let mut live_samp_slots = 0usize;
    for &key in &plan.samp_slots {
        if cand_samp.contains_key(&key) || !live.samp.contains(&key) {
            continue;
        }
        live_samp_slots += 1;
        let is_cmp = plan.samp_is_comparison.contains(&key);
        if !is_cmp && plan.samp_compare_split.contains(&key) && live.cmp_samp.contains(&key) {
            live_samp_slots += 1;
        }
    }
    (live_tex_slots, live_samp_slots)
}

/// Returns `true` when every CFG-reachable MIMG site using `key` loads its T# via a suppressed
/// `s_load_dwordx8` with a dynamic `soffset` (`<= 105` or `m0 == 124`), so GPU-side TexBank
/// `record_tex_bank_desc_fetch` captures its exact heap slot index.
pub(super) fn index_chain_uses_dynamic_soffset(
    plan: &ProgramPlan,
    active: &[Rdna2Instruction],
    reachable: &[bool],
    key: ResourceKey,
) -> bool {
    let mut branch_targets = vec![false; active.len()];
    for inst in active {
        if let Rdna2Detail::Sopp {
            branch_target: Some(t),
            ..
        } = inst.detail
            && let Ok(tu) = usize::try_from(t)
            && let Ok(ti) = active.binary_search_by_key(&tu, |ins| ins.offset)
        {
            branch_targets[ti] = true;
        }
    }
    let mut saw_mimg = false;
    let mut srsrcs = BTreeSet::new();
    for (idx, inst) in active.iter().enumerate() {
        if !reachable.get(idx).copied().unwrap_or(false) {
            continue;
        }
        if plan.inst_tex_keys.get(&idx) != Some(&key) {
            continue;
        }
        let Rdna2Detail::Mimg { srsrc, .. } = inst.detail else {
            continue;
        };
        saw_mimg = true;
        srsrcs.insert(srsrc);
        // Walk backwards within the same basic block (stopping at block-entry branch targets or
        // terminator branches) for the nearest defining `s_load_dwordx8`.
        let mut found_in_block = false;
        let mut p = idx;
        while p > 0 && !branch_targets[p] {
            p -= 1;
            match active[p].detail {
                Rdna2Detail::Sopp { op, .. }
                    if matches!(op, 0x01 | 0x02 | 0x04..=0x09 | 0x17..=0x1F) =>
                {
                    break;
                }
                Rdna2Detail::Smem {
                    op: 0x03,
                    sdata,
                    soffset,
                    ..
                } if sdata / 4 == srsrc => {
                    if !plan.vsharp_fetch_insts.contains(&p)
                        || !(soffset <= 105 || soffset == 124)
                    {
                        return false;
                    }
                    found_in_block = true;
                    break;
                }
                _ => {}
            }
        }
        if !found_in_block {
            let has_dyn = active.iter().enumerate().any(|(fi, finst)| {
                plan.vsharp_fetch_insts.contains(&fi)
                    && matches!(
                        finst.detail,
                        Rdna2Detail::Smem {
                            op: 0x03,
                            sdata,
                            soffset,
                            ..
                        } if sdata / 4 == srsrc && (soffset <= 105 || soffset == 124)
                    )
            });
            if !has_dyn {
                return false;
            }
        }
    }
    saw_mimg && !srsrcs.is_empty()
}

/// Returns `true` when `index_chain_json` references a CBV/buffer slot that this stage also writes
/// as a `writable` storage buffer (`GPU-written`, so CPU chain evaluation cannot read live data).
pub(super) fn index_chain_reads_writable_sbuf(plan: &ProgramPlan, json: &str) -> bool {
    for sb in &plan.storage_buf_slots {
        if !sb.writable {
            continue;
        }
        let needle = match sb.key {
            ResourceKey::Table {
                user_sgpr,
                table_byte_offset,
            } => format!(
                "{{\"user_sgpr\": {user_sgpr}, \"table_byte_offset\": {table_byte_offset}}}"
            ),
            ResourceKey::RootDescriptor { user_sgpr, .. } => {
                format!("{{\"user_sgpr\": {user_sgpr}, \"root_descriptor\": true}}")
            }
            _ => continue,
        };
        if json.contains(&needle) {
            return true;
        }
    }
    false
}

/// Classifies a `ResourceKey::IndexChain` texture key for GPU-side TexBank evaluation when:
/// 1. Its T# loads use a dynamic `soffset` (Form 1) and the bank stride is standard `(5, 32)`; AND
/// 2. Either the chain reads a GPU-written (writable) storage buffer (cannot be evaluated on CPU),
///    OR keeping `IndexChain` textures directly bound would exceed Dawn's 48 sampled-texture stage
///    budget after reserving slots for any active lane banks.
/// CPU-resolvable `IndexChain` textures that fit within the stage budget stay directly bound.
pub(super) fn classify_index_chain_tex_for_bank(
    plan: &ProgramPlan,
    active: &[Rdna2Instruction],
    reachable: &[bool],
    key: ResourceKey,
    lane_tex_kinds: &BTreeSet<TexBankKind>,
    total_ic_tex: usize,
    live_total_tex: usize,
) -> Option<(Option<TexBankKind>, Option<TexBankKind>)> {
    let ResourceKey::IndexChain(json) = key else {
        return None;
    };
    if plan.tex_int_types.contains_key(&key) {
        return None;
    }
    let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
    let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
    let has_cmp_split =
        !is_depth && plan.tex_compare_split.contains(&key) && raw_dim.supports_depth();
    let banks = match raw_dim {
        TexDim::D2 if !is_depth && !has_cmp_split => (Some(TexBankKind::Tex2d), None),
        TexDim::D2Array => {
            if is_depth {
                (
                    Some(TexBankKind::Depth2dArray),
                    Some(TexBankKind::Depth2dArray),
                )
            } else if has_cmp_split {
                (
                    Some(TexBankKind::Tex2dArray),
                    Some(TexBankKind::Depth2dArray),
                )
            } else {
                (Some(TexBankKind::Tex2dArray), None)
            }
        }
        TexDim::CubeArray if !is_depth && !has_cmp_split => (Some(TexBankKind::CubeArray), None),
        _ => return None,
    };
    let shares_lane_bank = banks.0.is_some_and(|k| lane_tex_kinds.contains(&k))
        || banks.1.is_some_and(|k| lane_tex_kinds.contains(&k));
    let cmp_split_extra = plan
        .tex_compare_split
        .iter()
        .filter(|k| {
            !plan.tex_is_depth.contains(*k)
                && !matches!(
                    k,
                    ResourceKey::LaneIndexedResourceHeap(_)
                        | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { .. }
                )
        })
        .count();
    let est_non_lane = live_total_tex
        .saturating_sub(lane_tex_kinds.len())
        .saturating_add(cmp_split_extra);
    let lane_bank_reserve = lane_tex_kinds.len().saturating_mul(4);
    let overflows_budget = est_non_lane.saturating_add(lane_bank_reserve) > 48
        && (shares_lane_bank || total_ic_tex >= 4);
    if !overflows_budget && !index_chain_reads_writable_sbuf(plan, json) {
        return None;
    }
    if !index_chain_uses_dynamic_soffset(plan, active, reachable, key) {
        return None;
    }
    Some(banks)
}
