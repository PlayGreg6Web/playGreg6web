
use naga::{
    BinaryOperator, Binding, BuiltIn, DerivativeAxis, DerivativeControl, Expression, Function,
    FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageQuery, Literal, MathFunction,
    SampleLevel, Scalar, ScalarKind, Span, Statement, StorageFormat, SwitchCase, SwitchValue,
    SwizzleComponent, Type, TypeInner, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2ExportTarget, mimg_addr_vgpr};

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{
    ResourceKey, StorageDispatch, TexDim, checked_sgpr_reg, checked_vgpr_reg,
    gather_component_from_dmask, mimg_addr_layout,
};
use super::srv_swizzle::{IntGatherSwizzle, swizzle_component_index};
use super::types::{MAX_INTER_STAGE_LOCATIONS, MeshOutputLayout, MrtOutputType};

impl IrEmitter {
    // -- VINTRP (Fragment attribute interpolation) --

    pub(super) fn translate_vintrp(&mut self, op: u8, vdst: u8, attr: u8, attrchan: u8) -> bool {
        if !matches!(op, 0..=2) || self.stage != ShaderStage::Fragment {
            return false;
        }
        let Some(arg_idx) = self.frag_in_arg else {
            return false;
        };
        let clamped_attr = attr % MAX_INTER_STAGE_LOCATIONS;
        let Some(&member_idx) = self.frag_attr_member_index.get(&clamped_attr) else {
            return false;
        };
        let frag_in = self.raw_expr(Expression::FunctionArgument(arg_idx));
        let attr_vec = self.emit_expr(Expression::AccessIndex {
            base: frag_in,
            index: member_idx,
        });
        let comp = self.emit_expr(Expression::AccessIndex {
            base: attr_vec,
            index: u32::from(attrchan & 0x3),
        });
        self.store_vgpr_f32(vdst, comp);
        true
    }

    // -- MIMG (2D / 2D-Array / Cube / Cube-Array / 3D sampling, gather4, load & store) --

    #[allow(clippy::too_many_arguments)]
    fn unpack_mimg_a16_int_coords(
        &mut self,
        dim: u8,
        uv_off: u8,
        has_lod: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
    ) -> (
        Handle<Expression>,
        Handle<Expression>,
        Option<Handle<Expression>>,
        Handle<Expression>,
    ) {
        let load_word_u32 = |emitter: &mut Self, delta: u8| -> Handle<Expression> {
            match uv_off
                .checked_add(delta)
                .and_then(|idx| mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx))
            {
                Some(reg) => {
                    let f = emitter.load_vgpr_f32(reg);
                    emitter.bitcast_f32_to_u32(f)
                }
                None => emitter.lit_u32(0),
            }
        };
        let unpack_lo = |emitter: &mut Self, word_u: Handle<Expression>| -> Handle<Expression> {
            let mask = emitter.lit_u32(0xFFFF);
            let lo = emitter.emit_bin(BinaryOperator::And, word_u, mask);
            emitter.emit_expr(Expression::As {
                expr: lo,
                kind: ScalarKind::Sint,
                convert: Some(4),
            })
        };
        let unpack_hi = |emitter: &mut Self, word_u: Handle<Expression>| -> Handle<Expression> {
            let sh16 = emitter.lit_u32(16);
            let shifted = emitter.emit_bin(BinaryOperator::ShiftRight, word_u, sh16);
            let mask = emitter.lit_u32(0xFFFF);
            let hi = emitter.emit_bin(BinaryOperator::And, shifted, mask);
            emitter.emit_expr(Expression::As {
                expr: hi,
                kind: ScalarKind::Sint,
                convert: Some(4),
            })
        };

        let addr0_u = load_word_u32(self, 0);
        match dim & 0x7 {
            0 => {
                // 1D: addr0.lo = x, addr0.hi = mip (when has_lod)
                let ix = unpack_lo(self, addr0_u);
                let iy = self.lit_i32(0);
                let level = if has_lod {
                    unpack_hi(self, addr0_u)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, None, level)
            }
            4 => {
                // 1DArray: addr0.lo = x, addr0.hi = layer, addr1.lo = mip (when has_lod)
                let ix = unpack_lo(self, addr0_u);
                let iy = self.lit_i32(0);
                let layer = unpack_hi(self, addr0_u);
                let level = if has_lod {
                    let addr1_u = load_word_u32(self, 1);
                    unpack_lo(self, addr1_u)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, Some(layer), level)
            }
            1 | 6 => {
                // 2D / 2DMsaa: addr0.lo = x, addr0.hi = y, addr1.lo = mip (when has_lod)
                let ix = unpack_lo(self, addr0_u);
                let iy = unpack_hi(self, addr0_u);
                let level = if has_lod {
                    let addr1_u = load_word_u32(self, 1);
                    unpack_lo(self, addr1_u)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, None, level)
            }
            _ => {
                // 3D / Cube / 2DArray / CubeArray: addr0 = (x, y), addr1.lo = z/layer, addr1.hi = mip
                let ix = unpack_lo(self, addr0_u);
                let iy = unpack_hi(self, addr0_u);
                let addr1_u = load_word_u32(self, 1);
                let iz_or_layer = unpack_lo(self, addr1_u);
                let level = if has_lod {
                    unpack_hi(self, addr1_u)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, Some(iz_or_layer), level)
            }
        }
    }

    pub(super) fn emit_math(
        &mut self,
        fun: MathFunction,
        arg: Handle<Expression>,
        arg1: Option<Handle<Expression>>,
        arg2: Option<Handle<Expression>>,
    ) -> Handle<Expression> {
        self.emit_expr(Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3: None,
        })
    }

    /// `floor(coord)` clamped to `[0, max_texel]` per component, as `vecN<i32>` texel coords.
    pub(super) fn clamp_texel_coord(
        &mut self,
        coord_f: Handle<Expression>,
        max_texel: Handle<Expression>,
        size: VectorSize,
    ) -> Handle<Expression> {
        let zero = self.lit_f32(0.0);
        let zero_vec = self.emit_expr(Expression::Splat { size, value: zero });
        let floored = self.emit_math(MathFunction::Floor, coord_f, None, None);
        let upper = self.emit_math(MathFunction::Min, floored, Some(max_texel), None);
        let clamped = self.emit_math(MathFunction::Max, upper, Some(zero_vec), None);
        self.emit_expr(Expression::As {
            expr: clamped,
            kind: ScalarKind::Sint,
            convert: Some(4),
        })
    }

    /// An explicit float LOD as the `i32` mip level it selects: `floor(lod + 0.5)` clamped to the
    /// view's `[0, textureNumLevels - 1]`.
    fn explicit_lod_level(&mut self, image: Handle<Expression>, lod: Handle<Expression>) -> Handle<Expression> {
        let num_levels = self.emit_expr(Expression::ImageQuery {
            image,
            query: ImageQuery::NumLevels,
        });
        let num_levels_f = self.emit_expr(Expression::As {
            expr: num_levels,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let one = self.lit_f32(1.0);
        let max_level = self.emit_bin(BinaryOperator::Subtract, num_levels_f, one);
        let half = self.lit_f32(0.5);
        let biased = self.emit_bin(BinaryOperator::Add, lod, half);
        let rounded = self.emit_math(MathFunction::Floor, biased, None, None);
        let upper = self.emit_math(MathFunction::Min, rounded, Some(max_level), None);
        let zero = self.lit_f32(0.0);
        let clamped = self.emit_math(MathFunction::Max, upper, Some(zero), None);
        self.emit_expr(Expression::As {
            expr: clamped,
            kind: ScalarKind::Sint,
            convert: Some(4),
        })
    }

    /// `image_gather4_l*` on a float 2D / 2D-array texture: WGSL `textureGather` has no level argument
    /// (it always reads the view's base mip), so the four texels the gather footprint covers at `level`
    /// are loaded instead (clamp-to-edge), channel `comp` of each, in `textureGather` tap order:
    /// (i0, j1), (i1, j1), (i1, j0), (i0, j0).
    pub(super) fn level_gather_2d(
        &mut self,
        image: Handle<Expression>,
        coord: Handle<Expression>,
        array_index: Option<Handle<Expression>>,
        level: Handle<Expression>,
        comp: SwizzleComponent,
    ) -> Handle<Expression> {
        let dims_u = self.emit_expr(Expression::ImageQuery {
            image,
            query: ImageQuery::Size { level: Some(level) },
        });
        let dims_f = self.emit_expr(Expression::As {
            expr: dims_u,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let one = self.lit_f32(1.0);
        let one_vec = self.emit_expr(Expression::Splat { size: VectorSize::Bi, value: one });
        let max_texel = self.emit_bin(BinaryOperator::Subtract, dims_f, one_vec);
        let scaled = self.emit_bin(BinaryOperator::Multiply, coord, dims_f);
        let half = self.lit_f32(0.5);
        let half_vec = self.emit_expr(Expression::Splat { size: VectorSize::Bi, value: half });
        let base = self.emit_bin(BinaryOperator::Subtract, scaled, half_vec);
        let base = self.emit_math(MathFunction::Floor, base, None, None);
        let ch_idx = swizzle_component_index(comp) as u32;
        let mut taps = Vec::with_capacity(4);
        for (dx, dy) in [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
            let (dx, dy) = (self.lit_f32(dx), self.lit_f32(dy));
            let off = self.emit_expr(Expression::Compose {
                ty: self.types.vec2_f32_ty,
                components: vec![dx, dy],
            });
            let tap = self.emit_bin(BinaryOperator::Add, base, off);
            let texel = self.clamp_texel_coord(tap, max_texel, VectorSize::Bi);
            let raw = self.emit_expr(Expression::ImageLoad {
                image,
                coordinate: texel,
                array_index,
                sample: None,
                level: Some(level),
            });
            taps.push(self.emit_expr(Expression::AccessIndex { base: raw, index: ch_idx }));
        }
        self.emit_expr(Expression::Compose {
            ty: self.types.vec4_f32_ty,
            components: taps,
        })
    }

    /// WGSL cannot sample a `texture_*<u32|i32>`, so an `image_sample*` / `image_gather4*` of a
    /// hinted integer SRV becomes the `textureLoad`(s) of the texel(s) point filtering hits,
    /// applying any SRV component swizzle in native `vec4<u32|i32>` BEFORE bitcasting to `vec4<f32>`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn int_tex_point_sample(
        &mut self,
        tex_global: Handle<GlobalVariable>,
        image: Handle<Expression>,
        tex_dim: TexDim,
        coord: Handle<Expression>,
        array_index: Option<Handle<Expression>>,
        explicit_lod: Option<Handle<Expression>>,
        gather: Option<SwizzleComponent>,
    ) -> Handle<Expression> {
        let scalar_kind = self.tex_sampled_scalar_kind(tex_global);
        let resolved_gather = match gather {
            Some(comp) => match self.resolve_int_gather_swizzle(tex_global, comp) {
                IntGatherSwizzle::ConstVec4F32(v) => return v,
                IntGatherSwizzle::Channel(mapped) => Some(mapped),
            },
            None => None,
        };
        let (size, vec_f_ty) = if tex_dim == TexDim::D3 {
            (VectorSize::Tri, self.types.vec3_f32_ty)
        } else {
            (VectorSize::Bi, self.types.vec2_f32_ty)
        };
        let level = match explicit_lod.filter(|_| resolved_gather.is_none()) {
            Some(lod) => self.explicit_lod_level(image, lod),
            None => self.lit_i32(0),
        };
        let array_index = array_index.map(|arr| {
            let layers = self.emit_expr(Expression::ImageQuery {
                image,
                query: ImageQuery::NumLayers,
            });
            let layers_i = self.emit_expr(Expression::As {
                expr: layers,
                kind: ScalarKind::Sint,
                convert: Some(4),
            });
            let one = self.lit_i32(1);
            let last = self.emit_bin(BinaryOperator::Subtract, layers_i, one);
            let upper = self.emit_math(MathFunction::Min, arr, Some(last), None);
            let zero = self.lit_i32(0);
            self.emit_math(MathFunction::Max, upper, Some(zero), None)
        });
        let dims_u = self.emit_expr(Expression::ImageQuery {
            image,
            query: ImageQuery::Size { level: Some(level) },
        });
        let dims_f = self.emit_expr(Expression::As {
            expr: dims_u,
            kind: ScalarKind::Float,
            convert: Some(4),
        });
        let one = self.lit_f32(1.0);
        let one_vec = self.emit_expr(Expression::Splat { size, value: one });
        let max_texel = self.emit_bin(BinaryOperator::Subtract, dims_f, one_vec);
        let scaled = self.emit_bin(BinaryOperator::Multiply, coord, dims_f);
        let vec4_int_ty = if scalar_kind == ScalarKind::Sint {
            self.types.vec4_i32_ty
        } else {
            self.types.vec4_u32_ty
        };
        let load_raw = |s: &mut Self, texel: Handle<Expression>| -> Handle<Expression> {
            s.emit_expr(Expression::ImageLoad {
                image,
                coordinate: texel,
                array_index,
                sample: None,
                level: Some(level),
            })
        };
        match resolved_gather {
            Some(comp) if tex_dim.supports_gather() => {
                // `textureGather` tap order: (i0, j1), (i1, j1), (i1, j0), (i0, j0).
                let half = self.lit_f32(0.5);
                let half_vec = self.emit_expr(Expression::Splat { size, value: half });
                let base = self.emit_bin(BinaryOperator::Subtract, scaled, half_vec);
                let base = self.emit_math(MathFunction::Floor, base, None, None);
                let ch_idx = swizzle_component_index(comp) as u32;
                let mut taps = Vec::with_capacity(4);
                for (dx, dy) in [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)] {
                    let (dx, dy) = (self.lit_f32(dx), self.lit_f32(dy));
                    let off = self.emit_expr(Expression::Compose {
                        ty: vec_f_ty,
                        components: vec![dx, dy],
                    });
                    let tap = self.emit_bin(BinaryOperator::Add, base, off);
                    let texel = self.clamp_texel_coord(tap, max_texel, size);
                    let raw = load_raw(self, texel);
                    taps.push(self.emit_expr(Expression::AccessIndex {
                        base: raw,
                        index: ch_idx,
                    }));
                }
                let gathered_int = self.emit_expr(Expression::Compose {
                    ty: vec4_int_ty,
                    components: taps,
                });
                self.emit_expr(Expression::As {
                    expr: gathered_int,
                    kind: ScalarKind::Float,
                    convert: None,
                })
            }
            Some(comp) => {
                let texel = self.clamp_texel_coord(scaled, max_texel, size);
                let raw = load_raw(self, texel);
                let ch = self.emit_expr(Expression::AccessIndex {
                    base: raw,
                    index: swizzle_component_index(comp) as u32,
                });
                let splat_int = self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: ch,
                });
                self.emit_expr(Expression::As {
                    expr: splat_int,
                    kind: ScalarKind::Float,
                    convert: None,
                })
            }
            None => {
                let texel = self.clamp_texel_coord(scaled, max_texel, size);
                let raw = load_raw(self, texel);
                self.finalize_int_tex_vec4(tex_global, raw, scalar_kind)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn unpack_mimg_int_coords(
        &mut self,
        dim: u8,
        uv_off: u8,
        has_lod: bool,
        a16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
    ) -> (
        Handle<Expression>,
        Handle<Expression>,
        Option<Handle<Expression>>,
        Handle<Expression>,
    ) {
        if a16 {
            return self.unpack_mimg_a16_int_coords(
                dim, uv_off, has_lod, nsize, vaddr, nsa_vaddrs,
            );
        }
        let load_i32 = |emitter: &mut Self, delta: u8| -> Handle<Expression> {
            match uv_off
                .checked_add(delta)
                .and_then(|idx| mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx))
            {
                Some(reg) => {
                    let f = emitter.load_vgpr_f32(reg);
                    emitter.bitcast_f32_to_i32(f)
                }
                None => emitter.lit_i32(0),
            }
        };
        let ix = load_i32(self, 0);
        match dim & 0x7 {
            0 => {
                // 1D: addr0 = x, addr1 = mip (when has_lod)
                let iy = self.lit_i32(0);
                let level = if has_lod {
                    load_i32(self, 1)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, None, level)
            }
            4 => {
                // 1DArray: addr0 = x, addr1 = layer, addr2 = mip (when has_lod)
                let iy = self.lit_i32(0);
                let layer = load_i32(self, 1);
                let level = if has_lod {
                    load_i32(self, 2)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, Some(layer), level)
            }
            1 | 6 => {
                // 2D / 2DMsaa: addr0 = x, addr1 = y, addr2 = mip (when has_lod)
                let iy = load_i32(self, 1);
                let level = if has_lod {
                    load_i32(self, 2)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, None, level)
            }
            _ => {
                // 3D / Cube / 2DArray / CubeArray: addr0 = x, addr1 = y, addr2 = z/layer, addr3 = mip
                let iy = load_i32(self, 1);
                let iz_or_layer = load_i32(self, 2);
                let level = if has_lod {
                    load_i32(self, 3)
                } else {
                    self.lit_i32(0)
                };
                (ix, iy, Some(iz_or_layer), level)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unpack_mimg_a16_float_coords(
        &mut self,
        dim: u8,
        uv_base: Option<u8>,
        has_lod: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
    ) -> (
        Handle<Expression>,
        Handle<Expression>,
        Option<Handle<Expression>>,
        Option<Handle<Expression>>,
    ) {
        let unpack_pair = |emitter: &mut Self, delta: u8| -> Handle<Expression> {
            match uv_base
                .and_then(|b| b.checked_add(delta))
                .and_then(|idx| mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx))
            {
                Some(reg) => {
                    let raw_f = emitter.load_vgpr_f32(reg);
                    let raw_u = emitter.bitcast_f32_to_u32(raw_f);
                    emitter.emit_expr(Expression::Math {
                        fun: MathFunction::Unpack2x16float,
                        arg: raw_u,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    })
                }
                None => {
                    let z = emitter.lit_f32(0.0);
                    emitter.emit_expr(Expression::Compose {
                        ty: emitter.types.vec2_f32_ty,
                        components: vec![z, z],
                    })
                }
            }
        };
        let p0 = unpack_pair(self, 0);
        let p0_lo = self.emit_expr(Expression::AccessIndex { base: p0, index: 0 });
        let p0_hi = self.emit_expr(Expression::AccessIndex { base: p0, index: 1 });
        match dim & 0x7 {
            0 => {
                // 1D: p0 = (u, lod?)
                let v = self.lit_f32(0.0);
                let lod = has_lod.then_some(p0_hi);
                (p0_lo, v, None, lod)
            }
            4 => {
                // 1DArray: p0 = (u, slice), p1.lo = lod (when has_lod)
                let v = self.lit_f32(0.0);
                let lod = if has_lod {
                    let p1 = unpack_pair(self, 1);
                    Some(self.emit_expr(Expression::AccessIndex { base: p1, index: 0 }))
                } else {
                    None
                };
                (p0_lo, v, Some(p0_hi), lod)
            }
            1 | 6 => {
                // 2D / 2DMsaa: p0 = (u, v), p1.lo = lod (when has_lod)
                let lod = if has_lod {
                    let p1 = unpack_pair(self, 1);
                    Some(self.emit_expr(Expression::AccessIndex { base: p1, index: 0 }))
                } else {
                    None
                };
                (p0_lo, p0_hi, None, lod)
            }
            _ => {
                // 3D / Cube / 2DArray / CubeArray: p0 = (u, v), p1 = (w/face/slice, lod?)
                let p1 = unpack_pair(self, 1);
                let w = self.emit_expr(Expression::AccessIndex { base: p1, index: 0 });
                let lod = if has_lod {
                    Some(self.emit_expr(Expression::AccessIndex { base: p1, index: 1 }))
                } else {
                    None
                };
                (p0_lo, p0_hi, Some(w), lod)
            }
        }
    }

    /// Decode AMD GFX10.3 `SQ_RSRC_IMG_CUBE` 3rd coordinate `w` into `(face_u, slice_i)`.
    ///
    /// On RDNA2 sampler MIMG ops, `v_cubeid_f32` produces `face` in `0..=5` (`+X, -X, +Y, -Y, +Z, -Z`),
    /// and `TextureCubeArray` packs `w = 8.0 * array_slice + face` (3-bit face `[2:0]`, slice `[31:3]`).
    /// Clamping `floor(w)` into `[0.0, 16777215.0]` before `u32` conversion guarantees safe WGSL
    /// const-eval and runtime behavior.
    fn emit_rdna2_cube_face_and_slice(
        &mut self,
        w: Handle<Expression>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let w_floor = self.emit_expr(Expression::Math {
            fun: MathFunction::Floor,
            arg: w,
            arg1: None,
            arg2: None,
            arg3: None,
        });
        let lo = self.lit_f32(0.0);
        let hi = self.lit_f32(16_777_215.0);
        let w_clamped = self.emit_expr(Expression::Math {
            fun: MathFunction::Clamp,
            arg: w_floor,
            arg1: Some(lo),
            arg2: Some(hi),
            arg3: None,
        });
        let w_u = self.emit_expr(Expression::As {
            expr: w_clamped,
            kind: ScalarKind::Uint,
            convert: Some(4),
        });
        let mask7 = self.lit_u32(7);
        let face_u = self.emit_bin(BinaryOperator::And, w_u, mask7);
        let sh3 = self.lit_u32(3);
        let slice_u = self.emit_bin(BinaryOperator::ShiftRight, w_u, sh3);
        let slice_i = self.emit_expr(Expression::As {
            expr: slice_u,
            kind: ScalarKind::Sint,
            convert: Some(4),
        });
        (face_u, slice_i)
    }

    fn reconstruct_rdna2_cube_dir(
        &mut self,
        u: Handle<Expression>,
        v: Handle<Expression>,
        face_u: Handle<Expression>,
    ) -> Handle<Expression> {
        let bias = self.lit_f32(1.5);
        let two = self.lit_f32(2.0);
        let u_centered = self.emit_bin(BinaryOperator::Subtract, u, bias);
        let v_centered = self.emit_bin(BinaryOperator::Subtract, v, bias);
        let s = self.emit_bin(BinaryOperator::Multiply, u_centered, two);
        let t = self.emit_bin(BinaryOperator::Multiply, v_centered, two);
        self.emit_rdna2_cube_face_vec(face_u, s, t, true)
    }

    fn reconstruct_rdna2_cube_grad(
        &mut self,
        face_u: Handle<Expression>,
        du: Handle<Expression>,
        dv: Handle<Expression>,
    ) -> Handle<Expression> {
        let two = self.lit_f32(2.0);
        let ds = self.emit_bin(BinaryOperator::Multiply, du, two);
        let dt = self.emit_bin(BinaryOperator::Multiply, dv, two);
        self.emit_rdna2_cube_face_vec(face_u, ds, dt, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn translate_image_get_resinfo(
        &mut self,
        inst_idx: usize,
        dmask: u8,
        dim: u8,
        a16: bool,
        d16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        #[derive(Clone, Copy)]
        enum ResinfoTarget {
            Sampled {
                global: Handle<GlobalVariable>,
                dim: TexDim,
            },
            Storage {
                global: Handle<GlobalVariable>,
                dim: TexDim,
            },
        }

        let target = if let Some(&key) = self.inst_tex_keys.get(&inst_idx)
            && let Some(&(global, td, _)) = self.tex_globals.get(&key)
        {
            Some(ResinfoTarget::Sampled { global, dim: td })
        } else if let Some(&key) = self.inst_storage_tex_keys.get(&inst_idx)
            && let Some(&(global, td, _)) = self.storage_tex_globals.get(&key)
        {
            Some(ResinfoTarget::Storage { global, dim: td })
        } else if let Some(&(global, td, _)) = self.tex_globals.get(&ResourceKey::RawSlot(srsrc)) {
            Some(ResinfoTarget::Sampled { global, dim: td })
        } else if let Some(&(global, td, _)) =
            self.storage_tex_globals.get(&ResourceKey::RawSlot(srsrc))
        {
            Some(ResinfoTarget::Storage { global, dim: td })
        } else {
            // Fallback when descriptor origin analysis did not attach `inst_tex_keys` for `0x0E`:
            // resolve uniquely if exactly one matching-dimension (or sole) texture exists.
            let want_sampled = TexDim::from_mimg_dim(dim);
            let want_storage = TexDim::from_storage_mimg_dim(dim);
            let mut matched: Option<ResinfoTarget> = None;
            let mut match_count = 0usize;
            for &(global, td, _) in self.tex_globals.values() {
                if td == want_sampled {
                    matched = Some(ResinfoTarget::Sampled { global, dim: td });
                    match_count += 1;
                }
            }
            for &(global, td, _) in self.storage_tex_globals.values() {
                if td == want_storage {
                    matched = Some(ResinfoTarget::Storage { global, dim: td });
                    match_count += 1;
                }
            }
            if match_count == 1 {
                matched
            } else if self.tex_globals.len() + self.storage_tex_globals.len() == 1 {
                if let Some(&(global, td, _)) = self.tex_globals.values().next() {
                    Some(ResinfoTarget::Sampled { global, dim: td })
                } else {
                    self.storage_tex_globals
                        .values()
                        .next()
                        .map(|&(global, td, _)| ResinfoTarget::Storage { global, dim: td })
                }
            } else {
                None
            }
        };

        let Some(target) = target else {
            return false;
        };
        let (tex_global, tex_dim, is_storage) = match target {
            ResinfoTarget::Sampled { global, dim } => (global, dim, false),
            ResinfoTarget::Storage { global, dim } => (global, dim, true),
        };

        let image = self.raw_expr(Expression::GlobalVariable(tex_global));
        let eff_mask = match dmask & 0xF {
            0 => 0xF,
            m => m,
        };
        let needs_size =
            (eff_mask & 0b0011) != 0 || ((eff_mask & 0b0100) != 0 && tex_dim == TexDim::D3);
        let dims = if needs_size {
            let level = if is_storage {
                None
            } else {
                let raw_lod = match mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, 0) {
                    Some(reg) => {
                        let f = self.load_vgpr_f32(reg);
                        let u = self.bitcast_f32_to_u32(f);
                        if a16 {
                            let mask16 = self.lit_u32(0xFFFF);
                            self.emit_bin(BinaryOperator::And, u, mask16)
                        } else {
                            u
                        }
                    }
                    None => self.lit_u32(0),
                };
                Some(raw_lod)
            };
            Some(self.emit_expr(Expression::ImageQuery {
                image,
                query: ImageQuery::Size { level },
            }))
        } else {
            None
        };

        let mut comp_vals: [Option<Handle<Expression>>; 4] = [None; 4];
        if (eff_mask & 0b0001) != 0 {
            let d = dims.expect("dims emitted for width");
            comp_vals[0] = Some(self.emit_expr(Expression::AccessIndex { base: d, index: 0 }));
        }
        if (eff_mask & 0b0010) != 0 {
            let d = dims.expect("dims emitted for height");
            comp_vals[1] = Some(self.emit_expr(Expression::AccessIndex { base: d, index: 1 }));
        }
        if (eff_mask & 0b0100) != 0 {
            let depth = match tex_dim {
                TexDim::D3 => {
                    let d = dims.expect("dims emitted for 3D depth");
                    self.emit_expr(Expression::AccessIndex { base: d, index: 2 })
                }
                TexDim::D2Array => self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::NumLayers,
                }),
                TexDim::CubeArray => {
                    let layers = self.emit_expr(Expression::ImageQuery {
                        image,
                        query: ImageQuery::NumLayers,
                    });
                    if is_storage {
                        // Storage cube-arrays are lowered as `texture_storage_2d_array` where
                        // `textureNumLayers` already reports total face layers.
                        layers
                    } else {
                        // AMD RDNA2 `image_get_resinfo` reports `6 * num_cubes` for cube arrays.
                        let six = self.lit_u32(6);
                        self.emit_bin(BinaryOperator::Multiply, layers, six)
                    }
                }
                TexDim::Cube => {
                    if is_storage {
                        self.emit_expr(Expression::ImageQuery {
                            image,
                            query: ImageQuery::NumLayers,
                        })
                    } else {
                        self.lit_u32(6)
                    }
                }
                TexDim::D2 => self.lit_u32(1),
            };
            comp_vals[2] = Some(depth);
        }
        if (eff_mask & 0b1000) != 0 {
            let levels = if is_storage {
                self.lit_u32(1)
            } else {
                self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::NumLevels,
                })
            };
            comp_vals[3] = Some(levels);
        }

        if d16 {
            let mut selected: [Option<Handle<Expression>>; 4] = [None; 4];
            let mut selected_len = 0usize;
            for val in comp_vals.into_iter().flatten() {
                selected[selected_len] = Some(val);
                selected_len += 1;
            }
            for (pair_idx, chunk) in selected[..selected_len].chunks(2).enumerate() {
                let dst_offset = pair_idx as u8;
                if checked_vgpr_reg(vdata, dst_offset).is_none() {
                    break;
                }
                let mask16 = self.lit_u32(0xFFFF);
                let lo_val = chunk[0].unwrap_or_else(|| self.lit_u32(0));
                let lo = self.emit_bin(BinaryOperator::And, lo_val, mask16);
                let packed = if let Some(Some(hi_val)) = chunk.get(1) {
                    let hi_masked = self.emit_bin(BinaryOperator::And, *hi_val, mask16);
                    let sh16 = self.lit_u32(16);
                    let hi_shifted = self.emit_bin(BinaryOperator::ShiftLeft, hi_masked, sh16);
                    self.emit_bin(BinaryOperator::InclusiveOr, lo, hi_shifted)
                } else {
                    lo
                };
                self.store_vgpr_offset_u32(vdata, dst_offset, packed);
            }
        } else {
            let mut dst_offset = 0u8;
            for val in comp_vals.into_iter().flatten() {
                if checked_vgpr_reg(vdata, dst_offset).is_some() {
                    self.store_vgpr_offset_u32(vdata, dst_offset, val);
                }
                dst_offset = dst_offset.saturating_add(1);
            }
        }
        true
    }

    /// Build a `vec4<T>` value for `Statement::ImageStore` matching `scalar_kind` (`Float` ->
    /// `vec4<f32>`, `Uint` -> `vec4<u32>`, `Sint` -> `vec4<i32>`). Integer formats bitcast raw
    /// VGPR `f32` bits (never numeric `u32(f)`/`i32(f)` conversion).
    fn build_storage_tex_store_value(
        &mut self,
        vdata: u8,
        eff_mask: u8,
        d16: bool,
        scalar_kind: ScalarKind,
    ) -> Handle<Expression> {
        let mut src_offset = 0u8;
        let mut comps = Vec::with_capacity(4);
        let mut cached_d16: Option<(u8, Handle<Expression>)> = None;
        for ch in 0..4u32 {
            let comp = if (eff_mask & (1 << ch)) != 0 {
                let off = src_offset;
                src_offset = src_offset.saturating_add(1);
                if d16 {
                    let (reg_off, lane) = (off / 2, u32::from(off % 2));
                    if checked_vgpr_reg(vdata, reg_off).is_none() {
                        match scalar_kind {
                            ScalarKind::Uint => self.lit_u32(0),
                            ScalarKind::Sint => self.lit_i32(0),
                            _ => self.lit_f32(0.0),
                        }
                    } else if scalar_kind == ScalarKind::Uint {
                        let raw_u = match cached_d16 {
                            Some((o, v)) if o == reg_off => v,
                            _ => {
                                let v = self.load_vgpr_offset_u32(vdata, reg_off);
                                cached_d16 = Some((reg_off, v));
                                v
                            }
                        };
                        if lane == 0 {
                            let mask = self.lit_u32(0xFFFF);
                            self.emit_bin(BinaryOperator::And, raw_u, mask)
                        } else {
                            let shift = self.lit_u32(16);
                            self.emit_bin(BinaryOperator::ShiftRight, raw_u, shift)
                        }
                    } else if scalar_kind == ScalarKind::Sint {
                        let raw_i = match cached_d16 {
                            Some((o, v)) if o == reg_off => v,
                            _ => {
                                let v = self.load_vgpr_offset_i32(vdata, reg_off);
                                cached_d16 = Some((reg_off, v));
                                v
                            }
                        };
                        let (off_e, cnt_e) = (self.lit_u32(lane * 16), self.lit_u32(16));
                        self.emit_expr(Expression::Math {
                            fun: MathFunction::ExtractBits,
                            arg: raw_i,
                            arg1: Some(off_e),
                            arg2: Some(cnt_e),
                            arg3: None,
                        })
                    } else {
                        let pair = match cached_d16 {
                            Some((o, v)) if o == reg_off => v,
                            _ => {
                                let raw_f = self.load_vgpr_offset_f32(vdata, reg_off);
                                let raw_u = self.bitcast_f32_to_u32(raw_f);
                                let v = self.emit_expr(Expression::Math {
                                    fun: MathFunction::Unpack2x16float,
                                    arg: raw_u,
                                    arg1: None,
                                    arg2: None,
                                    arg3: None,
                                });
                                cached_d16 = Some((reg_off, v));
                                v
                            }
                        };
                        self.emit_expr(Expression::AccessIndex { base: pair, index: lane })
                    }
                } else {
                    match scalar_kind {
                        ScalarKind::Uint => self.load_vgpr_offset_u32(vdata, off),
                        ScalarKind::Sint => self.load_vgpr_offset_i32(vdata, off),
                        _ => self.load_vgpr_offset_f32(vdata, off),
                    }
                }
            } else {
                match scalar_kind {
                    ScalarKind::Uint => self.lit_u32(0),
                    ScalarKind::Sint => self.lit_i32(0),
                    _ => self.lit_f32(if ch == 3 { 1.0 } else { 0.0 }),
                }
            };
            comps.push(comp);
        }
        let ty = match scalar_kind {
            ScalarKind::Uint => self.types.vec4_u32_ty,
            ScalarKind::Sint => self.types.vec4_i32_ty,
            _ => self.types.vec4_f32_ty,
        };
        self.emit_expr(Expression::Compose { ty, components: comps })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_mimg(
        &mut self,
        inst_idx: usize,
        op: u8,
        dmask: u8,
        dim: u8,
        a16: bool,
        d16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
        ssamp: u8,
    ) -> bool {
        if op == 0x0E {
            return self.try_translate_atomic_image_resinfo(inst_idx, dmask, vdata, srsrc)
                || self.translate_image_get_resinfo(inst_idx, dmask, dim, a16, d16, nsize, vaddr, nsa_vaddrs, vdata, srsrc);
        }
        let Some(layout) = mimg_addr_layout(op) else {
            return false;
        };
        if layout.is_get_lod {
            // WGSL has no textureQueryLod builtin; emit safe mip 0.0 fallback into dst VGPRs per dmask.
            let eff_mask = match dmask & 0xF {
                0 => 0xF,
                m => m,
            };
            let comp_cnt = eff_mask.count_ones();
            let reg_cnt = if d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
            if reg_cnt > 0 {
                let zero = self.lit_f32(0.0);
                for dst_offset in 0..reg_cnt {
                    if checked_vgpr_reg(vdata, dst_offset).is_some() {
                        self.store_vgpr_offset_f32(vdata, dst_offset, zero);
                    }
                }
            }
            return true;
        }
        let raw_dim = dim & 0x7;
        let eff_mask = match dmask & 0xF {
            0 => 0xF,
            m => m,
        };
        let load_addr_f32 = |emitter: &mut Self, base_off: u8, delta: u8| -> Handle<Expression> {
            match base_off
                .checked_add(delta)
                .and_then(|idx| mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx))
            {
                Some(reg) => emitter.load_vgpr_f32(reg),
                None => emitter.lit_f32(0.0),
            }
        };

        if layout.is_store {
            if self.stage == ShaderStage::Vertex { return false; }
            if self.try_translate_atomic_image_store(inst_idx, dim, layout.lod_off.is_some(), a16, nsize, vaddr, nsa_vaddrs, vdata, srsrc) { return true; }
            let first_key = match self.inst_storage_tex_dispatches.get(&inst_idx) {
                Some(StorageDispatch::TwoWayChoice { keys, .. }) => keys[0],
                Some(StorageDispatch::BoundedIndexed { keys, .. }) => keys
                    .iter()
                    .copied()
                    .find(|k| self.storage_tex_globals.contains_key(k))
                    .unwrap_or(ResourceKey::RawSlot(srsrc)),
                None => self
                    .inst_storage_tex_keys
                    .get(&inst_idx)
                    .copied()
                    .unwrap_or(ResourceKey::RawSlot(srsrc)),
            };
            let Some(&(uav_tex_global, tex_dim, tex_fmt)) = self.storage_tex_globals.get(&first_key)
            else {
                return false;
            };
            let (ix, iy, z_or_arr, _) = self.unpack_mimg_int_coords(
                dim,
                layout.uv_off,
                layout.lod_off.is_some(),
                a16,
                nsize,
                vaddr,
                nsa_vaddrs,
            );
            let mut cached_d2: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut cached_d2_arr: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut cached_d3: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut coords_for_dim =
                |emitter: &mut Self,
                 target_dim: TexDim|
                 -> (Handle<Expression>, Option<Handle<Expression>>) {
                    match target_dim {
                        TexDim::D3 => *cached_d3.get_or_insert_with(|| {
                            let iz = z_or_arr.unwrap_or_else(|| emitter.lit_i32(0));
                            (
                                emitter.emit_expr(Expression::Compose {
                                    ty: emitter.types.vec3_i32_ty,
                                    components: vec![ix, iy, iz],
                                }),
                                None,
                            )
                        }),
                        TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                            *cached_d2_arr.get_or_insert_with(|| {
                                let arr = z_or_arr.unwrap_or_else(|| emitter.lit_i32(0));
                                (
                                    emitter.emit_expr(Expression::Compose {
                                        ty: emitter.types.vec2_i32_ty,
                                        components: vec![ix, iy],
                                    }),
                                    Some(arr),
                                )
                            })
                        }
                        TexDim::D2 => *cached_d2.get_or_insert_with(|| {
                            (
                                emitter.emit_expr(Expression::Compose {
                                    ty: emitter.types.vec2_i32_ty,
                                    components: vec![ix, iy],
                                }),
                                None,
                            )
                        }),
                    }
                };
            let mut cached_val_f32: Option<Handle<Expression>> = None;
            let mut cached_val_u32: Option<Handle<Expression>> = None;
            let mut cached_val_i32: Option<Handle<Expression>> = None;
            let mut cached_val_rgb9e5: Option<Handle<Expression>> = None;
            let mut val_for_format =
                |emitter: &mut Self, target_fmt: StorageFormat| -> Handle<Expression> {
                    if target_fmt == StorageFormat::R32Uint && eff_mask == 0x7 {
                        return *cached_val_rgb9e5.get_or_insert_with(|| emitter.build_rgb9e5_store_value(vdata, d16));
                    }
                    match Scalar::from(target_fmt).kind {
                        ScalarKind::Uint => *cached_val_u32.get_or_insert_with(|| {
                            emitter.build_storage_tex_store_value(
                                vdata,
                                eff_mask,
                                d16,
                                ScalarKind::Uint,
                            )
                        }),
                        ScalarKind::Sint => *cached_val_i32.get_or_insert_with(|| {
                            emitter.build_storage_tex_store_value(
                                vdata,
                                eff_mask,
                                d16,
                                ScalarKind::Sint,
                            )
                        }),
                        _ => *cached_val_f32.get_or_insert_with(|| {
                            emitter.build_storage_tex_store_value(
                                vdata,
                                eff_mask,
                                d16,
                                ScalarKind::Float,
                            )
                        }),
                    }
                };
            let stex_two_way = match self.inst_storage_tex_dispatches.get(&inst_idx) {
                Some(&StorageDispatch::TwoWayChoice { choice_id, keys })
                    if self.choice_sel_locals.get(choice_id).is_some()
                        && self.storage_tex_globals.contains_key(&keys[0])
                        && self.storage_tex_globals.contains_key(&keys[1]) =>
                {
                    Some((choice_id, keys))
                }
                _ => None,
            };
            let stex_bounded = match self.inst_storage_tex_dispatches.get(&inst_idx) {
                Some(StorageDispatch::BoundedIndexed { choice_id, keys })
                    if self.choice_sel_locals.get(*choice_id).is_some() && !keys.is_empty() =>
                {
                    Some((*choice_id, keys.len()))
                }
                _ => None,
            };
            if let Some((choice_id, keys)) = stex_two_way {
                let sel_local = self.choice_sel_locals[choice_id];
                let sel = self.load_local(sel_local);
                let zero = self.lit_u32(0);
                let cond = self.emit_bin(BinaryOperator::Equal, sel, zero);
                let (g0, dim0, fmt0) = self.storage_tex_globals[&keys[0]];
                let (g1, dim1, fmt1) = self.storage_tex_globals[&keys[1]];
                let (coord0, arr0) = coords_for_dim(self, dim0);
                let (coord1, arr1) = coords_for_dim(self, dim1);
                let val0 = val_for_format(self, fmt0);
                let val1 = val_for_format(self, fmt1);
                let img0 = self.raw_expr(Expression::GlobalVariable(g0));
                let img1 = self.raw_expr(Expression::GlobalVariable(g1));
                let mut accept = naga::Block::new();
                accept.push(
                    Statement::ImageStore {
                        image: img0,
                        coordinate: coord0,
                        array_index: arr0,
                        value: val0,
                    },
                    Span::UNDEFINED,
                );
                let mut reject = naga::Block::new();
                reject.push(
                    Statement::ImageStore {
                        image: img1,
                        coordinate: coord1,
                        array_index: arr1,
                        value: val1,
                    },
                    Span::UNDEFINED,
                );
                self.func.body.push(
                    Statement::If {
                        condition: cond,
                        accept,
                        reject,
                    },
                    Span::UNDEFINED,
                );
            } else if let Some((choice_id, len)) = stex_bounded {
                let sel_local = self.choice_sel_locals[choice_id];
                let raw_sel = self.load_local(sel_local);
                let selector = if self.bounded_choice_shifted_by_2.contains(&choice_id) {
                    let two = self.lit_u32(2);
                    self.emit_bin(BinaryOperator::ShiftRight, raw_sel, two)
                } else {
                    raw_sel
                };
                let mut cases = Vec::with_capacity(len + 1);
                for k in 0..len {
                    let key = match &self.inst_storage_tex_dispatches[&inst_idx] {
                        StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                        _ => unreachable!(),
                    };
                    let mut case_body = naga::Block::new();
                    if let Some(&(g, arm_dim, arm_fmt)) = self.storage_tex_globals.get(&key) {
                        let (arm_coord, arm_arr) = coords_for_dim(self, arm_dim);
                        let arm_val = val_for_format(self, arm_fmt);
                        let img = self.raw_expr(Expression::GlobalVariable(g));
                        case_body.push(
                            Statement::ImageStore {
                                image: img,
                                coordinate: arm_coord,
                                array_index: arm_arr,
                                value: arm_val,
                            },
                            Span::UNDEFINED,
                        );
                    }
                    cases.push(SwitchCase {
                        value: SwitchValue::U32(k as u32),
                        body: case_body,
                        fall_through: false,
                    });
                }
                cases.push(SwitchCase {
                    value: SwitchValue::Default,
                    body: naga::Block::new(),
                    fall_through: false,
                });
                self.func.body.push(
                    Statement::Switch { selector, cases },
                    Span::UNDEFINED,
                );
            } else {
                let (coord, array_index) = coords_for_dim(self, tex_dim);
                let val = val_for_format(self, tex_fmt);
                let image = self.raw_expr(Expression::GlobalVariable(uav_tex_global));
                self.func.body.push(
                    Statement::ImageStore {
                        image,
                        coordinate: coord,
                        array_index,
                        value: val,
                    },
                    Span::UNDEFINED,
                );
            }
            return true;
        }

        if layout.is_load && self.try_translate_atomic_image_load(inst_idx, dmask, dim, layout.lod_off.is_some(), a16, nsize, vaddr, nsa_vaddrs, vdata, srsrc) { return true; }
        let two_way_ro_load = if layout.is_load {
            match self.inst_tex_dispatches.get(&inst_idx) {
                Some(&StorageDispatch::TwoWayChoice { choice_id, keys })
                    if self.choice_sel_locals.get(choice_id).is_some()
                        && self.tex_globals.contains_key(&keys[0])
                        && self.tex_globals.contains_key(&keys[1]) =>
                {
                    Some((choice_id, keys))
                }
                _ => None,
            }
        } else {
            None
        };
        let bounded_ro_load = if layout.is_load && two_way_ro_load.is_none() {
            match self.inst_tex_dispatches.get(&inst_idx) {
                Some(StorageDispatch::BoundedIndexed { choice_id, keys })
                    if self.choice_sel_locals.get(*choice_id).is_some()
                        && keys.iter().any(|k| self.tex_globals.contains_key(k)) =>
                {
                    Some((*choice_id, keys.len()))
                }
                _ => None,
            }
        } else {
            None
        };

        let sampled = if let Some((choice_id, keys)) = two_way_ro_load {
            let (ix, iy, z_or_arr, level_val) = self.unpack_mimg_int_coords(
                dim,
                layout.uv_off,
                layout.lod_off.is_some(),
                a16,
                nsize,
                vaddr,
                nsa_vaddrs,
            );
            let res_local = self.func.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("_c5tex_load_{}", self.cf_local_counter)),
                    ty: self.types.vec4_f32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            self.cf_local_counter += 1;
            let zero_f = self.lit_f32(0.0);
            let zero_vec4 = self.emit_expr(Expression::Compose {
                ty: self.types.vec4_f32_ty,
                components: vec![zero_f, zero_f, zero_f, zero_f],
            });
            self.store_local(res_local, zero_vec4);

            let sel_local = self.choice_sel_locals[choice_id];
            let sel = self.load_local(sel_local);
            let zero_u = self.lit_u32(0);
            let cond = self.emit_bin(BinaryOperator::Equal, sel, zero_u);
            let emit_load_arm = |emitter: &mut Self, arm_key: ResourceKey| -> naga::Block {
                let &(arm_global, arm_dim, arm_is_depth) = &emitter.tex_globals[&arm_key];
                emitter.lower_nested(|s| {
                    let (coord, array_index) = match arm_dim {
                        TexDim::D3 => {
                            let iz = z_or_arr.unwrap_or_else(|| s.lit_i32(0));
                            (
                                s.emit_expr(Expression::Compose {
                                    ty: s.types.vec3_i32_ty,
                                    components: vec![ix, iy, iz],
                                }),
                                None,
                            )
                        }
                        TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                            let arr = z_or_arr.unwrap_or_else(|| s.lit_i32(0));
                            (
                                s.emit_expr(Expression::Compose {
                                    ty: s.types.vec2_i32_ty,
                                    components: vec![ix, iy],
                                }),
                                Some(arr),
                            )
                        }
                        TexDim::D2 => (
                            s.emit_expr(Expression::Compose {
                                ty: s.types.vec2_i32_ty,
                                components: vec![ix, iy],
                            }),
                            None,
                        ),
                    };
                    let arm_img = s.raw_expr(Expression::GlobalVariable(arm_global));
                    let loaded = s.emit_expr(Expression::ImageLoad {
                        image: arm_img,
                        coordinate: coord,
                        array_index,
                        sample: None,
                        level: Some(level_val),
                    });
                    let loaded_vec4 = s.finalize_tex_load(arm_global, loaded, arm_is_depth);
                    s.store_local(res_local, loaded_vec4);
                })
            };
            let accept = emit_load_arm(self, keys[0]);
            let reject = emit_load_arm(self, keys[1]);
            self.push_stmt(Statement::If {
                condition: cond,
                accept,
                reject,
            });
            self.load_local(res_local)
        } else if let Some((choice_id, len)) = bounded_ro_load {
            let (ix, iy, z_or_arr, level_val) = self.unpack_mimg_int_coords(
                dim,
                layout.uv_off,
                layout.lod_off.is_some(),
                a16,
                nsize,
                vaddr,
                nsa_vaddrs,
            );
            let res_local = self.func.local_variables.append(
                naga::LocalVariable {
                    name: Some(format!("_btex_load_{}", self.cf_local_counter)),
                    ty: self.types.vec4_f32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            self.cf_local_counter += 1;
            let zero_f = self.lit_f32(0.0);
            let zero_vec4 = self.emit_expr(Expression::Compose {
                ty: self.types.vec4_f32_ty,
                components: vec![zero_f, zero_f, zero_f, zero_f],
            });
            self.store_local(res_local, zero_vec4);

            let sel_local = self.choice_sel_locals[choice_id];
            let raw_sel = self.load_local(sel_local);
            let selector = if self.bounded_choice_shifted_by_2.contains(&choice_id) {
                let two = self.lit_u32(2);
                self.emit_bin(BinaryOperator::ShiftRight, raw_sel, two)
            } else {
                raw_sel
            };

            let mut cases = Vec::with_capacity(len + 1);
            for k in 0..len {
                let arm_key = match &self.inst_tex_dispatches[&inst_idx] {
                    StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                    _ => unreachable!(),
                };
                let case_body = if let Some(&(arm_global, arm_dim, arm_is_depth)) =
                    self.tex_globals.get(&arm_key)
                {
                    self.lower_nested(|s| {
                        let (coord, array_index) = match arm_dim {
                            TexDim::D3 => {
                                let iz = z_or_arr.unwrap_or_else(|| s.lit_i32(0));
                                (
                                    s.emit_expr(Expression::Compose {
                                        ty: s.types.vec3_i32_ty,
                                        components: vec![ix, iy, iz],
                                    }),
                                    None,
                                )
                            }
                            TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                                let arr = z_or_arr.unwrap_or_else(|| s.lit_i32(0));
                                (
                                    s.emit_expr(Expression::Compose {
                                        ty: s.types.vec2_i32_ty,
                                        components: vec![ix, iy],
                                    }),
                                    Some(arr),
                                )
                            }
                            TexDim::D2 => (
                                s.emit_expr(Expression::Compose {
                                    ty: s.types.vec2_i32_ty,
                                    components: vec![ix, iy],
                                }),
                                None,
                            ),
                        };
                        let arm_img = s.raw_expr(Expression::GlobalVariable(arm_global));
                        let loaded = s.emit_expr(Expression::ImageLoad {
                            image: arm_img,
                            coordinate: coord,
                            array_index,
                            sample: None,
                            level: Some(level_val),
                        });
                        let loaded_vec4 = s.finalize_tex_load(arm_global, loaded, arm_is_depth);
                        s.store_local(res_local, loaded_vec4);
                    })
                } else {
                    naga::Block::new()
                };
                cases.push(SwitchCase {
                    value: SwitchValue::U32(k as u32),
                    body: case_body,
                    fall_through: false,
                });
            }
            cases.push(SwitchCase {
                value: SwitchValue::Default,
                body: naga::Block::new(),
                fall_through: false,
            });
            self.push_stmt(Statement::Switch { selector, cases });
            self.load_local(res_local)
        } else {
            let two_way_sample = if !layout.is_load {
                match self.inst_tex_dispatches.get(&inst_idx) {
                    Some(&StorageDispatch::TwoWayChoice { choice_id, keys })
                        if self.choice_sel_locals.get(choice_id).is_some()
                            && self.tex_globals.contains_key(&keys[0])
                            && self.tex_globals.contains_key(&keys[1]) =>
                    {
                        Some((choice_id, keys))
                    }
                    _ => None,
                }
            } else {
                None
            };
            let is_compare = layout.compare_off.is_some();
            let single_tex = if two_way_sample.is_none() {
                let key = self
                    .inst_tex_keys
                    .get(&inst_idx)
                    .copied()
                    .unwrap_or(ResourceKey::RawSlot(srsrc));
                let Some(entry) = self.resolve_sample_tex(key, !layout.is_load && is_compare) else {
                    return false;
                };
                Some(entry)
            } else {
                None
            };
            // On AMD GFX10.3 (RDNA2), `image_sample_d*`/`image_sample_cd*` gradient VGPR count depends
            // on the instruction's `dim`:
            //   - `1D` / `1DArray` (`dim: 0 | 4`): 2 gradient VGPRs (`du/dx, du/dy`) -> -2 vs 2D base
            //   - `2D` / `2DArray` / `Cube` / `CubeArray` (`dim: 1 | 3 | 5 | 6 | 7`): 4 gradient VGPRs
            //   - `3D` (`dim: 2`): 6 gradient VGPRs (`du/dx, dv/dx, dw/dx, du/dy, dv/dy, dw/dy`) -> +2
            let inst_has_1d_grad = matches!(raw_dim, 0 | 4);
            let inst_has_3d_grad = raw_dim == 2;

            if layout.is_load {
                let (tex_global, tex_dim, tex_is_depth) = single_tex.unwrap();
                let image = self.raw_expr(Expression::GlobalVariable(tex_global));
                // image_load / image_load_mip: coordinate is vec2<i32> (2D/2DArray) or
                // vec3<i32> (3D), array_index is Some(i32) iff D2Array, and level is Some(i32).
                let (ix, iy, z_or_arr, level_val) = self.unpack_mimg_int_coords(
                    dim,
                    layout.uv_off,
                    layout.lod_off.is_some(),
                    a16,
                    nsize,
                    vaddr,
                    nsa_vaddrs,
                );
                let (coord, array_index) = match tex_dim {
                    TexDim::D3 => {
                        let iz = z_or_arr.unwrap_or_else(|| self.lit_i32(0));
                        (
                            self.emit_expr(Expression::Compose {
                                ty: self.types.vec3_i32_ty,
                                components: vec![ix, iy, iz],
                            }),
                            None,
                        )
                    }
                    TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                        let arr = z_or_arr.unwrap_or_else(|| self.lit_i32(0));
                        (
                            self.emit_expr(Expression::Compose {
                                ty: self.types.vec2_i32_ty,
                                components: vec![ix, iy],
                            }),
                            Some(arr),
                        )
                    }
                    TexDim::D2 => (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_i32_ty,
                            components: vec![ix, iy],
                        }),
                        None,
                    ),
                };
                let loaded = self.emit_expr(Expression::ImageLoad {
                    image,
                    coordinate: coord,
                    array_index,
                    sample: None,
                    level: Some(level_val),
                });
                self.finalize_tex_load(tex_global, loaded, tex_is_depth)
            } else {
            // image_sample* / image_gather4* across 1D/1D-Array, 2D, 2D-Array, Cube, Cube-Array, and 3D
            let skey = self
                .inst_samp_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(ssamp));
            if !self.samp_globals.contains_key(&skey) {
                return false;
            }
            // Adjust `uv_base` for 3D (6 grad VGPRs, +2) and 1D/1DArray (2 grad VGPRs, -2) vs 2D (4).
            let uv_base = if layout.grad_off.is_some() {
                if inst_has_3d_grad {
                    layout.uv_off.checked_add(2)
                } else if inst_has_1d_grad {
                    layout.uv_off.checked_sub(2)
                } else {
                    Some(layout.uv_off)
                }
            } else {
                Some(layout.uv_off)
            };
            let (u, v, coord_w, explicit_lod) = if a16 {
                self.unpack_mimg_a16_float_coords(
                    dim,
                    uv_base,
                    layout.lod_off.is_some(),
                    nsize,
                    vaddr,
                    nsa_vaddrs,
                )
            } else {
                let load_uv = |emitter: &mut Self, delta: u8| -> Handle<Expression> {
                    match uv_base {
                        Some(base) => load_addr_f32(emitter, base, delta),
                        None => emitter.lit_f32(0.0),
                    }
                };
                let has_lod = layout.lod_off.is_some();
                match raw_dim {
                    0 => {
                        // 1D: (u [, lod])
                        let u = load_uv(self, 0);
                        let v = self.lit_f32(0.0);
                        let lod = has_lod.then(|| load_uv(self, 1));
                        (u, v, None, lod)
                    }
                    4 => {
                        // 1DArray: (u, slice [, lod])
                        let u = load_uv(self, 0);
                        let v = self.lit_f32(0.0);
                        let slice = load_uv(self, 1);
                        let lod = has_lod.then(|| load_uv(self, 2));
                        (u, v, Some(slice), lod)
                    }
                    1 | 6 => {
                        // 2D / 2DMsaa: (u, v [, lod])
                        let u = load_uv(self, 0);
                        let v = load_uv(self, 1);
                        let lod = has_lod.then(|| load_uv(self, 2));
                        (u, v, None, lod)
                    }
                    _ => {
                        // 3D / Cube / 2DArray / CubeArray: (u, v, w/face/slice [, lod])
                        let u = load_uv(self, 0);
                        let v = load_uv(self, 1);
                        let w = load_uv(self, 2);
                        let lod = has_lod.then(|| load_uv(self, 3));
                        (u, v, Some(w), lod)
                    }
                }
            };
            let emit_sample_for_tex =
                |emitter: &mut Self,
                 tex_global: Handle<GlobalVariable>,
                 tex_dim: TexDim,
                 tex_is_depth: bool,
                 precomputed_grad: Option<(Handle<Expression>, Handle<Expression>)>|
                 -> Handle<Expression> {
            let image = emitter.raw_expr(Expression::GlobalVariable(tex_global));
            let (samp_global, samp_is_cmp) = emitter
                .resolve_sample_sampler(skey, is_compare && tex_is_depth)
                .unwrap();
            let sampler = emitter.raw_expr(Expression::GlobalVariable(samp_global));
            let mut cube_face_u: Option<Handle<Expression>> = None;
            let (mut coord, array_index) = match tex_dim {
                TexDim::D3 => {
                    let w = coord_w.unwrap_or_else(|| emitter.lit_f32(0.0));
                    (
                        emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec3_f32_ty,
                            components: vec![u, v, w],
                        }),
                        None,
                    )
                }
                TexDim::Cube => {
                    let w = coord_w.unwrap_or_else(|| emitter.lit_f32(0.0));
                    let (face_u, _) = emitter.emit_rdna2_cube_face_and_slice(w);
                    cube_face_u = Some(face_u);
                    let dir = emitter.reconstruct_rdna2_cube_dir(u, v, face_u);
                    (dir, None)
                }
                TexDim::CubeArray => {
                    let w = coord_w.unwrap_or_else(|| emitter.lit_f32(0.0));
                    let (face_u, slice_i) = emitter.emit_rdna2_cube_face_and_slice(w);
                    cube_face_u = Some(face_u);
                    let dir = emitter.reconstruct_rdna2_cube_dir(u, v, face_u);
                    (dir, Some(slice_i))
                }
                TexDim::D2Array => {
                    // D3D12 / AMD RDNA2 rounds float Texture2DArray slice index via `floor(s + 0.5)`
                    // (not truncation toward zero) so interpolated cascade/slice coords like `0.9999`
                    // select slice `1`, clamped to `[0, 16777215]` for safe WGSL float-to-int conversion.
                    let arr = if let Some(s) = coord_w {
                        let half = emitter.lit_f32(0.5);
                        let s_biased = emitter.emit_bin(BinaryOperator::Add, s, half);
                        let s_floor = emitter.emit_expr(Expression::Math {
                            fun: MathFunction::Floor,
                            arg: s_biased,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        let lo = emitter.lit_f32(0.0);
                        let hi = emitter.lit_f32(16_777_215.0);
                        let s_clamped = emitter.emit_expr(Expression::Math {
                            fun: MathFunction::Clamp,
                            arg: s_floor,
                            arg1: Some(lo),
                            arg2: Some(hi),
                            arg3: None,
                        });
                        emitter.emit_expr(Expression::As {
                            expr: s_clamped,
                            kind: ScalarKind::Sint,
                            convert: Some(4),
                        })
                    } else {
                        emitter.lit_i32(0)
                    };
                    (
                        emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec2_f32_ty,
                            components: vec![u, v],
                        }),
                        Some(arr),
                    )
                }
                TexDim::D2 => (
                    emitter.emit_expr(Expression::Compose {
                        ty: emitter.types.vec2_f32_ty,
                        components: vec![u, v],
                    }),
                    None,
                ),
            };

            // Apply GFX10.3 packed 6-bit signed texel offsets (`_o` variants) via texel-space UV shift
            // (`coord + vecN<f32>(dx, dy[, dz]) / max(vecN<f32>(textureDimensions(tex)), 1.0)`),
            // which handles both constant and dynamic VGPR offsets cleanly under baseline WGSL.
            // `image_gather4_l*` on a float 2D / 2D-array texture reads the explicit level (level_gather_2d);
            // its texel offset is in texels of that level.
            let gather_level = match explicit_lod {
                Some(lod)
                    if layout.is_gather4
                        && layout.lod_off.is_some()
                        && !layout.is_zero_lod
                        && !tex_is_depth
                        && matches!(tex_dim, TexDim::D2 | TexDim::D2Array)
                        && !emitter.int_tex_globals.contains(&tex_global) =>
                {
                    Some(emitter.explicit_lod_level(image, lod))
                }
                _ => None,
            };
            if let Some(off_idx) = layout.offset_off
                && tex_dim.supports_texel_offset()
            {
                let raw_off_f = load_addr_f32(emitter, off_idx, 0);
                let raw_off_u = emitter.bitcast_f32_to_u32(raw_off_f);
                let sh26 = emitter.lit_u32(26);
                let sh18 = emitter.lit_u32(18);
                let dx_l = emitter.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh26);
                let dx_i = emitter.bitcast_u32_to_i32(dx_l);
                let dx_s = emitter.emit_bin(BinaryOperator::ShiftRight, dx_i, sh26);
                let dx_f = emitter.emit_expr(Expression::As {
                    expr: dx_s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let dy_l = emitter.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh18);
                let dy_i = emitter.bitcast_u32_to_i32(dy_l);
                let dy_s = emitter.emit_bin(BinaryOperator::ShiftRight, dy_i, sh26);
                let dy_f = emitter.emit_expr(Expression::As {
                    expr: dy_s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let dims_u = emitter.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::Size { level: gather_level },
                });
                let dims_f = emitter.emit_expr(Expression::As {
                    expr: dims_u,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let one = emitter.lit_f32(1.0);
                let (off_vec, one_vec) = if tex_dim == TexDim::D3 {
                    let sh10 = emitter.lit_u32(10);
                    let dz_l = emitter.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh10);
                    let dz_i = emitter.bitcast_u32_to_i32(dz_l);
                    let dz_s = emitter.emit_bin(BinaryOperator::ShiftRight, dz_i, sh26);
                    let dz_f = emitter.emit_expr(Expression::As {
                        expr: dz_s,
                        kind: ScalarKind::Float,
                        convert: Some(4),
                    });
                    (
                        emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec3_f32_ty,
                            components: vec![dx_f, dy_f, dz_f],
                        }),
                        emitter.emit_expr(Expression::Splat {
                            size: VectorSize::Tri,
                            value: one,
                        }),
                    )
                } else {
                    (
                        emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec2_f32_ty,
                            components: vec![dx_f, dy_f],
                        }),
                        emitter.emit_expr(Expression::Splat {
                            size: VectorSize::Bi,
                            value: one,
                        }),
                    )
                };
                let safe_dims = emitter.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: dims_f,
                    arg1: Some(one_vec),
                    arg2: None,
                    arg3: None,
                });
                let uv_delta = emitter.emit_bin(BinaryOperator::Divide, off_vec, safe_dims);
                coord = emitter.emit_bin(BinaryOperator::Add, coord, uv_delta);
            }

            if emitter.int_tex_globals.contains(&tex_global)
                && matches!(tex_dim, TexDim::D2 | TexDim::D2Array | TexDim::D3)
            {
                let lod = explicit_lod.filter(|_| layout.lod_off.is_some() && !layout.is_zero_lod);
                let gather = layout.is_gather4.then(|| gather_component_from_dmask(dmask));
                return emitter.int_tex_point_sample(
                    tex_global,
                    image,
                    tex_dim,
                    coord,
                    array_index,
                    lod,
                    gather,
                );
            }

            let allow_implicit_deriv =
                emitter.stage == ShaderStage::Fragment && !emitter.in_nonuniform_cf();
            let hw_depth_compare = layout.compare_off.is_some() && tex_is_depth && samp_is_cmp;

            if tex_is_depth
                && !hw_depth_compare
                && matches!(tex_dim, TexDim::D2 | TexDim::D2Array)
            {
                let lod = explicit_lod.filter(|_| layout.lod_off.is_some() && !layout.is_zero_lod);
                let gather = layout.is_gather4.then(|| gather_component_from_dmask(dmask));
                let cmp_z_ref = layout.compare_off.map(|off| load_addr_f32(emitter, off, 0));
                return emitter.depth_tex_load_sample(
                    tex_global,
                    image,
                    coord,
                    array_index,
                    lod,
                    gather,
                    cmp_z_ref,
                );
            }

            if layout.is_gather4 {
                let gather_comp = gather_component_from_dmask(dmask);
                if hw_depth_compare {
                    // Hardware depth comparison gather: `textureGatherCompare` -> vec4<f32> (never swizzled).
                    let z_ref = load_addr_f32(emitter, layout.compare_off.unwrap_or(0), 0);
                    emitter.emit_expr(Expression::ImageSample {
                        image,
                        sampler,
                        gather: Some(SwizzleComponent::X),
                        coordinate: coord,
                        array_index,
                        offset: None,
                        level: SampleLevel::Zero,
                        depth_ref: Some(z_ref),
                        clamp_to_edge: false,
                    })
                } else {
                    let cmp_z_ref = layout.compare_off.map(|off| load_addr_f32(emitter, off, 0));
                    if tex_dim.supports_gather() {
                        emitter.emit_swizzled_gather(
                            tex_global,
                            image,
                            sampler,
                            gather_comp,
                            coord,
                            array_index,
                            tex_is_depth,
                            cmp_z_ref,
                            gather_level,
                        )
                    } else {
                        emitter.emit_swizzled_gather_3d(
                            tex_global,
                            image,
                            sampler,
                            gather_comp,
                            coord,
                            cmp_z_ref,
                        )
                    }
                }
            } else if hw_depth_compare {
                // Hardware shadow PCF on `texture_depth_*` + `sampler_comparison`:
                // WGSL allows `textureSampleCompare` (`Auto`, fragment uniform CF) or
                // `textureSampleCompareLevel` (`Zero`, all stages & non-uniform CF; no arbitrary lod/grad/bias).
                let z_ref = load_addr_f32(emitter, layout.compare_off.unwrap_or(0), 0);
                let cmp_level = if layout.is_zero_lod
                    || layout.lod_off.is_some()
                    || layout.grad_off.is_some()
                    || !allow_implicit_deriv
                {
                    SampleLevel::Zero
                } else {
                    SampleLevel::Auto
                };
                let cmp_f = emitter.emit_expr(Expression::ImageSample {
                    image,
                    sampler,
                    gather: None,
                    coordinate: coord,
                    array_index,
                    offset: None,
                    level: cmp_level,
                    depth_ref: Some(z_ref),
                    clamp_to_edge: false,
                });
                emitter.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: cmp_f,
                })
            } else {
                // Regular sampled texture (`2d`, `2d_array`, `3d`, `cube`, `cube_array`):
                // WGSL only permits implicit-derivative `textureSample` / `textureSampleBias`
                // in Fragment shaders within uniform control flow; Vertex, Compute, and non-uniform
                // Fragment branches must use explicit `textureSampleLevel` or `textureSampleGrad`.
                let level = if layout.is_zero_lod {
                    SampleLevel::Exact(emitter.lit_f32(0.0))
                } else if layout.lod_off.is_some() {
                    let lod = explicit_lod.unwrap_or_else(|| emitter.lit_f32(0.0));
                    SampleLevel::Exact(lod)
                } else if let Some(grad_off) = layout.grad_off {
                    let dy_base = if inst_has_3d_grad {
                        3u8
                    } else if inst_has_1d_grad {
                        1u8
                    } else {
                        2u8
                    };
                    let load_dv = |em: &mut Self, off: u8| -> Handle<Expression> {
                        if inst_has_1d_grad {
                            em.lit_f32(0.0)
                        } else {
                            load_addr_f32(em, grad_off, off)
                        }
                    };
                    if matches!(tex_dim, TexDim::Cube | TexDim::CubeArray) {
                        let dudx = load_addr_f32(emitter, grad_off, 0);
                        let dvdx = load_dv(emitter, 1);
                        let dudy = load_addr_f32(emitter, grad_off, dy_base);
                        let dvdy = load_dv(emitter, dy_base.saturating_add(1));
                        let face_u = cube_face_u.unwrap_or_else(|| emitter.lit_u32(0));
                        let x = emitter.reconstruct_rdna2_cube_grad(face_u, dudx, dvdx);
                        let y = emitter.reconstruct_rdna2_cube_grad(face_u, dudy, dvdy);
                        SampleLevel::Gradient { x, y }
                    } else if tex_dim.has_3d_grad() {
                        let dudx = load_addr_f32(emitter, grad_off, 0);
                        let dvdx = load_dv(emitter, 1);
                        let dwdx = if inst_has_3d_grad {
                            load_addr_f32(emitter, grad_off, 2)
                        } else {
                            emitter.lit_f32(0.0)
                        };
                        let dudy = load_addr_f32(emitter, grad_off, dy_base);
                        let dvdy = load_dv(emitter, dy_base.saturating_add(1));
                        let dwdy = if inst_has_3d_grad {
                            load_addr_f32(emitter, grad_off, dy_base.saturating_add(2))
                        } else {
                            emitter.lit_f32(0.0)
                        };
                        let x = emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec3_f32_ty,
                            components: vec![dudx, dvdx, dwdx],
                        });
                        let y = emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec3_f32_ty,
                            components: vec![dudy, dvdy, dwdy],
                        });
                        SampleLevel::Gradient { x, y }
                    } else {
                        let dudx = load_addr_f32(emitter, grad_off, 0);
                        let dvdx = load_dv(emitter, 1);
                        let dudy = load_addr_f32(emitter, grad_off, dy_base);
                        let dvdy = load_dv(emitter, dy_base.saturating_add(1));
                        let x = emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec2_f32_ty,
                            components: vec![dudx, dvdx],
                        });
                        let y = emitter.emit_expr(Expression::Compose {
                            ty: emitter.types.vec2_f32_ty,
                            components: vec![dudy, dvdy],
                        });
                        SampleLevel::Gradient { x, y }
                    }
                } else if let Some((x, y)) = precomputed_grad {
                    SampleLevel::Gradient { x, y }
                } else if let Some(bias_off) = layout.bias_off {
                    if allow_implicit_deriv {
                        let raw_bias = load_addr_f32(emitter, bias_off, 0);
                        // WGSL requires `textureSampleBias` bias within [-16.0, 15.99].
                        let bias_lo = emitter.lit_f32(-16.0);
                        let bias_hi = emitter.lit_f32(15.99);
                        let clamped_bias = emitter.emit_expr(Expression::Math {
                            fun: MathFunction::Clamp,
                            arg: raw_bias,
                            arg1: Some(bias_lo),
                            arg2: Some(bias_hi),
                            arg3: None,
                        });
                        SampleLevel::Bias(clamped_bias)
                    } else {
                        SampleLevel::Exact(emitter.lit_f32(0.0))
                    }
                } else if allow_implicit_deriv {
                    SampleLevel::Auto
                } else {
                    SampleLevel::Exact(emitter.lit_f32(0.0))
                };

                let raw_sample = emitter.emit_expr(Expression::ImageSample {
                    image,
                    sampler,
                    gather: None,
                    coordinate: coord,
                    array_index,
                    offset: None,
                    level,
                    depth_ref: None,
                    clamp_to_edge: false,
                });

                if let Some(cmp_off) = layout.compare_off {
                    // Mixed-use texture/sampler fallback: compare z_ref <= tex.x, splatted to vec4<f32>.
                    let z_ref = load_addr_f32(emitter, cmp_off, 0);
                    let depth_val = if tex_is_depth {
                        raw_sample
                    } else {
                        let swizzled = emitter.finalize_tex_sample(tex_global, raw_sample, false);
                        emitter.emit_expr(Expression::AccessIndex {
                            base: swizzled,
                            index: 0,
                        })
                    };
                    let passed = emitter.emit_expr(Expression::Binary {
                        op: BinaryOperator::LessEqual,
                        left: z_ref,
                        right: depth_val,
                    });
                    let one = emitter.lit_f32(1.0);
                    let zero = emitter.lit_f32(0.0);
                    let cmp_f = emitter.emit_expr(Expression::Select {
                        condition: passed,
                        accept: one,
                        reject: zero,
                    });
                    emitter.emit_expr(Expression::Splat {
                        size: VectorSize::Quad,
                        value: cmp_f,
                    })
                } else {
                    emitter.finalize_tex_sample(tex_global, raw_sample, tex_is_depth)
                }
            }
            };

            if let Some((choice_id, keys)) = two_way_sample {
                let (g0, d0, is_depth0) = self.resolve_sample_tex(keys[0], is_compare).unwrap();
                let (g1, d1, is_depth1) = self.resolve_sample_tex(keys[1], is_compare).unwrap();
                // Preserve 100% lossless fragment implicit derivatives across the 2-way `if/else`
                // by computing `dpdx`/`dpdy` at uniform control flow before branching (`SampleLevel::Gradient`).
                let pre_grad = if self.stage == ShaderStage::Fragment
                    && !self.in_nonuniform_cf()
                    && !layout.is_gather4
                    && layout.compare_off.is_none()
                    && !layout.is_zero_lod
                    && layout.lod_off.is_none()
                    && layout.grad_off.is_none()
                    && layout.offset_off.is_none()
                    && d0 == d1
                    && !is_depth0
                    && !is_depth1
                {
                    let pre_coord = match d0 {
                        TexDim::D3 => {
                            let w = coord_w.unwrap_or_else(|| self.lit_f32(0.0));
                            self.emit_expr(Expression::Compose {
                                ty: self.types.vec3_f32_ty,
                                components: vec![u, v, w],
                            })
                        }
                        TexDim::Cube | TexDim::CubeArray => {
                            let w = coord_w.unwrap_or_else(|| self.lit_f32(0.0));
                            let (face_u, _) = self.emit_rdna2_cube_face_and_slice(w);
                            self.reconstruct_rdna2_cube_dir(u, v, face_u)
                        }
                        TexDim::D2 | TexDim::D2Array => self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![u, v],
                        }),
                    };
                    let mut ddx = self.emit_expr(Expression::Derivative {
                        axis: DerivativeAxis::X,
                        ctrl: DerivativeControl::None,
                        expr: pre_coord,
                    });
                    let mut ddy = self.emit_expr(Expression::Derivative {
                        axis: DerivativeAxis::Y,
                        ctrl: DerivativeControl::None,
                        expr: pre_coord,
                    });
                    if let Some(bias_off) = layout.bias_off {
                        let raw_bias = load_addr_f32(self, bias_off, 0);
                        let bias_lo = self.lit_f32(-16.0);
                        let bias_hi = self.lit_f32(15.99);
                        let clamped_bias = self.emit_expr(Expression::Math {
                            fun: MathFunction::Clamp,
                            arg: raw_bias,
                            arg1: Some(bias_lo),
                            arg2: Some(bias_hi),
                            arg3: None,
                        });
                        let scale = self.emit_expr(Expression::Math {
                            fun: MathFunction::Exp2,
                            arg: clamped_bias,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        let scale_vec = self.emit_expr(Expression::Splat {
                            size: if matches!(d0, TexDim::D3 | TexDim::Cube | TexDim::CubeArray) {
                                VectorSize::Tri
                            } else {
                                VectorSize::Bi
                            },
                            value: scale,
                        });
                        ddx = self.emit_bin(BinaryOperator::Multiply, ddx, scale_vec);
                        ddy = self.emit_bin(BinaryOperator::Multiply, ddy, scale_vec);
                    }
                    Some((ddx, ddy))
                } else {
                    None
                };
                let res_local = self.func.local_variables.append(
                    naga::LocalVariable {
                        name: Some(format!("_c5tex_samp_{}", self.cf_local_counter)),
                        ty: self.types.vec4_f32_ty,
                        init: None,
                    },
                    Span::UNDEFINED,
                );
                self.cf_local_counter += 1;
                let sel_local = self.choice_sel_locals[choice_id];
                let sel = self.load_local(sel_local);
                let zero_u = self.lit_u32(0);
                let cond = self.emit_bin(BinaryOperator::Equal, sel, zero_u);
                let prev_nonuniform_return = self.cf_nonuniform_return;
                self.cf_nonuniform_return = true;
                let accept = self.lower_nested(|s| {
                    let v0 = emit_sample_for_tex(s, g0, d0, is_depth0, pre_grad);
                    s.store_local(res_local, v0);
                });
                let reject = self.lower_nested(|s| {
                    let v1 = emit_sample_for_tex(s, g1, d1, is_depth1, pre_grad);
                    s.store_local(res_local, v1);
                });
                self.cf_nonuniform_return = prev_nonuniform_return;
                self.push_stmt(Statement::If {
                    condition: cond,
                    accept,
                    reject,
                });
                self.load_local(res_local)
            } else {
                let (tex_global, tex_dim, tex_is_depth) = single_tex.unwrap();
                emit_sample_for_tex(self, tex_global, tex_dim, tex_is_depth, None)
            }
            }
        };

        // For `image_gather4*`, `dmask` selects the gathered channel and hardware always writes all 4 taps.
        let out_mask = if layout.is_gather4 { 0xF } else { eff_mask };

        if d16 {
            // GFX10.3 packed 16-bit MIMG return: pack enabled output channels in LSB-to-MSB order
            // into consecutive 32-bit VGPRs (2 f16 channels per VGPR via WGSL `pack2x16float`).
            let mut selected_channels = [0u32; 4];
            let mut selected_len = 0usize;
            for ch in 0..4u32 {
                if (out_mask & (1 << ch)) != 0 {
                    selected_channels[selected_len] = ch;
                    selected_len += 1;
                }
            }
            for (pair_idx, chunk) in selected_channels[..selected_len].chunks(2).enumerate() {
                let dst_offset = pair_idx as u8;
                if checked_vgpr_reg(vdata, dst_offset).is_none() {
                    break;
                }
                let lo = self.emit_expr(Expression::AccessIndex {
                    base: sampled,
                    index: chunk[0],
                });
                let hi = if let Some(&hi_ch) = chunk.get(1) {
                    self.emit_expr(Expression::AccessIndex {
                        base: sampled,
                        index: hi_ch,
                    })
                } else {
                    self.lit_f32(0.0)
                };
                let pair = self.emit_expr(Expression::Compose {
                    ty: self.types.vec2_f32_ty,
                    components: vec![lo, hi],
                });
                let packed = self.emit_expr(Expression::Math {
                    fun: MathFunction::Pack2x16float,
                    arg: pair,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                self.store_vgpr_offset_u32(vdata, dst_offset, packed);
            }
        } else {
            let mut dst_offset = 0u8;
            for ch in 0..4u32 {
                if (out_mask & (1 << ch)) != 0 {
                    if checked_vgpr_reg(vdata, dst_offset).is_some() {
                        let comp = self.emit_expr(Expression::AccessIndex {
                            base: sampled,
                            index: ch,
                        });
                        self.store_vgpr_offset_f32(vdata, dst_offset, comp);
                    }
                    dst_offset = dst_offset.saturating_add(1);
                }
            }
        }
        true
    }


    // -- EXP (Vertex position/param & Pixel MRT/depth exports) --

    pub(super) fn build_export_components(
        &mut self,
        en: u8,
        compr: bool,
        vsrc: [u8; 4],
        default_w: f32,
    ) -> [Handle<Expression>; 4] {
        if compr {
            // GFX10.3 compressed EXP (`compr = 1`): `en[0]` enables both R and G packed as fp16x2
            // in `vsrc[0]`; `en[2]` enables both B and A packed as fp16x2 in `vsrc[1]`.
            // `en[1]` and `en[3]` are ignored by hardware (standard RGBA export uses `en = 0x5`).
            let (c0, c1) = if (en & 0b0001) != 0 {
                let vf = self.load_vgpr_f32(vsrc[0]);
                let vu = self.bitcast_f32_to_u32(vf);
                let lo_vec = self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: vu,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c0 = self.emit_expr(Expression::AccessIndex {
                    base: lo_vec,
                    index: 0,
                });
                let c1 = self.emit_expr(Expression::AccessIndex {
                    base: lo_vec,
                    index: 1,
                });
                (c0, c1)
            } else {
                let z = self.lit_f32(0.0);
                (z, z)
            };
            let (c2, c3) = if (en & 0b0100) != 0 {
                let vf = self.load_vgpr_f32(vsrc[1]);
                let vu = self.bitcast_f32_to_u32(vf);
                let hi_vec = self.emit_expr(Expression::Math {
                    fun: MathFunction::Unpack2x16float,
                    arg: vu,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let c2 = self.emit_expr(Expression::AccessIndex {
                    base: hi_vec,
                    index: 0,
                });
                let c3 = self.emit_expr(Expression::AccessIndex {
                    base: hi_vec,
                    index: 1,
                });
                (c2, c3)
            } else {
                (self.lit_f32(0.0), self.lit_f32(default_w))
            };
            [c0, c1, c2, c3]
        } else {
            let c0 = if (en & 1) != 0 {
                self.load_vgpr_f32(vsrc[0])
            } else {
                self.lit_f32(0.0)
            };
            let c1 = if (en & 2) != 0 {
                self.load_vgpr_f32(vsrc[1])
            } else {
                self.lit_f32(0.0)
            };
            let c2 = if (en & 4) != 0 {
                self.load_vgpr_f32(vsrc[2])
            } else {
                self.lit_f32(0.0)
            };
            let c3 = if (en & 8) != 0 {
                self.load_vgpr_f32(vsrc[3])
            } else {
                self.lit_f32(default_w)
            };
            [c0, c1, c2, c3]
        }
    }

    pub(super) fn build_export_vec4(
        &mut self,
        en: u8,
        compr: bool,
        vsrc: [u8; 4],
        default_w: f32,
    ) -> Handle<Expression> {
        let [c0, c1, c2, c3] = self.build_export_components(en, compr, vsrc, default_w);
        self.emit_expr(Expression::Compose {
            ty: self.types.vec4_f32_ty,
            components: vec![c0, c1, c2, c3],
        })
    }

    pub(super) fn build_export_vec4_typed(
        &mut self,
        en: u8,
        compr: bool,
        vsrc: [u8; 4],
        default_w: f32,
        out_ty: MrtOutputType,
    ) -> Handle<Expression> {
        match out_ty {
            MrtOutputType::Float => self.build_export_vec4(en, compr, vsrc, default_w),
            MrtOutputType::Uint => {
                if compr {
                    // GFX10.3 `SPI_SHADER_COL_FORMAT = UINT16_ABGR` compressed export:
                    // `en[0]` packs (R, G) as u16x2 in `vsrc[0]`; `en[2]` packs (B, A) as u16x2 in `vsrc[1]`.
                    let (c0, c1) = if (en & 0b0001) != 0 {
                        let vf = self.load_vgpr_f32(vsrc[0]);
                        let vu = self.bitcast_f32_to_u32(vf);
                        let mask16 = self.lit_u32(0xFFFF);
                        let sh16 = self.lit_u32(16);
                        let lo = self.emit_bin(BinaryOperator::And, vu, mask16);
                        let hi = self.emit_bin(BinaryOperator::ShiftRight, vu, sh16);
                        (lo, hi)
                    } else {
                        (self.lit_u32(0), self.lit_u32(0))
                    };
                    let (c2, c3) = if (en & 0b0100) != 0 {
                        let vf = self.load_vgpr_f32(vsrc[1]);
                        let vu = self.bitcast_f32_to_u32(vf);
                        let mask16 = self.lit_u32(0xFFFF);
                        let sh16 = self.lit_u32(16);
                        let lo = self.emit_bin(BinaryOperator::And, vu, mask16);
                        let hi = self.emit_bin(BinaryOperator::ShiftRight, vu, sh16);
                        (lo, hi)
                    } else {
                        (self.lit_u32(0), self.lit_u32(0))
                    };
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_u32_ty,
                        components: vec![c0, c1, c2, c3],
                    })
                } else {
                    let mut comps = Vec::with_capacity(4);
                    for (i, &src_reg) in vsrc.iter().enumerate() {
                        if (en & (1 << i)) != 0 {
                            let vf = self.load_vgpr_f32(src_reg);
                            comps.push(self.bitcast_f32_to_u32(vf));
                        } else {
                            comps.push(self.lit_u32(0));
                        }
                    }
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_u32_ty,
                        components: comps,
                    })
                }
            }
            MrtOutputType::Sint => {
                if compr {
                    // GFX10.3 `SPI_SHADER_COL_FORMAT = SINT16_ABGR` compressed export:
                    // `en[0]` packs signed (R, G) as i16x2 in `vsrc[0]`; `en[2]` packs (B, A) in `vsrc[1]`.
                    let sh16 = if (en & 0b0101) != 0 {
                        Some(self.lit_u32(16))
                    } else {
                        None
                    };
                    let (c0, c1) = if (en & 0b0001) != 0 {
                        let vf = self.load_vgpr_f32(vsrc[0]);
                        let vi = self.bitcast_f32_to_i32(vf);
                        let sh = sh16.unwrap();
                        let lo_shl = self.emit_bin(BinaryOperator::ShiftLeft, vi, sh);
                        let lo = self.emit_bin(BinaryOperator::ShiftRight, lo_shl, sh);
                        let hi = self.emit_bin(BinaryOperator::ShiftRight, vi, sh);
                        (lo, hi)
                    } else {
                        let z = self.lit_i32(0);
                        (z, z)
                    };
                    let (c2, c3) = if (en & 0b0100) != 0 {
                        let vf = self.load_vgpr_f32(vsrc[1]);
                        let vi = self.bitcast_f32_to_i32(vf);
                        let sh = sh16.unwrap();
                        let lo_shl = self.emit_bin(BinaryOperator::ShiftLeft, vi, sh);
                        let lo = self.emit_bin(BinaryOperator::ShiftRight, lo_shl, sh);
                        let hi = self.emit_bin(BinaryOperator::ShiftRight, vi, sh);
                        (lo, hi)
                    } else {
                        let z = self.lit_i32(0);
                        (z, z)
                    };
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_i32_ty,
                        components: vec![c0, c1, c2, c3],
                    })
                } else {
                    let mut comps = Vec::with_capacity(4);
                    for (i, &src_reg) in vsrc.iter().enumerate() {
                        if (en & (1 << i)) != 0 {
                            let vf = self.load_vgpr_f32(src_reg);
                            comps.push(self.bitcast_f32_to_i32(vf));
                        } else {
                            comps.push(self.lit_i32(0));
                        }
                    }
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_i32_ty,
                        components: comps,
                    })
                }
            }
        }
    }

    fn ensure_num_workgroups_arg(&mut self) -> Handle<Expression> {
        let arg_idx = if let Some(idx) = self
            .func
            .arguments
            .iter()
            .position(|a| a.binding == Some(Binding::BuiltIn(BuiltIn::NumWorkGroups)))
        {
            idx as u32
        } else {
            let vec3_u32_ty = insert_type(
                &mut self.module,
                None,
                TypeInner::Vector {
                    size: VectorSize::Tri,
                    scalar: Scalar::U32,
                },
            );
            let idx = self.func.arguments.len() as u32;
            self.func.arguments.push(FunctionArgument {
                name: Some("num_wg".to_string()),
                ty: vec3_u32_ty,
                binding: Some(Binding::BuiltIn(BuiltIn::NumWorkGroups)),
            });
            idx
        };
        self.raw_expr(Expression::FunctionArgument(arg_idx))
    }

    pub(super) fn emit_mesh_wg_linear(&mut self) -> Handle<Expression> {
        let wg_id = self.raw_expr(Expression::FunctionArgument(1));
        let num_wg = self.ensure_num_workgroups_arg();
        let group_x = self.emit_expr(Expression::AccessIndex {
            base: wg_id,
            index: 0,
        });
        let group_y = self.emit_expr(Expression::AccessIndex {
            base: wg_id,
            index: 1,
        });
        let group_z = self.emit_expr(Expression::AccessIndex {
            base: wg_id,
            index: 2,
        });
        let num_x = self.emit_expr(Expression::AccessIndex {
            base: num_wg,
            index: 0,
        });
        let num_y = self.emit_expr(Expression::AccessIndex {
            base: num_wg,
            index: 1,
        });
        // Linearize 3D DispatchMesh(gx, gy, gz) workgroup coordinates:
        //   wg_linear = wg_id.x + num_wg.x * (wg_id.y + num_wg.y * wg_id.z)
        //             = wg_id.x + wg_id.y * num_wg.x + wg_id.z * (num_wg.x * num_wg.y)
        // Matches `mesh_draw_vertex_wgsl` linear group index `g = vertex_index / (MAX_PRIMITIVES * 3u)`
        // and collapses to `wg_id.x` for 1D dispatches (`wg_id.y == 0 && wg_id.z == 0`).
        let z_times_ny = self.emit_bin(BinaryOperator::Multiply, num_y, group_z);
        let y_plus_zny = self.emit_bin(BinaryOperator::Add, group_y, z_times_ny);
        let yz_times_nx = self.emit_bin(BinaryOperator::Multiply, num_x, y_plus_zny);
        self.emit_bin(BinaryOperator::Add, group_x, yz_times_nx)
    }

    pub(super) fn mesh_record_base_and_ok(
        &mut self,
        layout: MeshOutputLayout,
        ms_global: Handle<GlobalVariable>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let wg_linear = self.emit_mesh_wg_linear();

        let record_words = self.lit_u32(layout.group_record_words());
        let rec = self.emit_bin(BinaryOperator::Multiply, wg_linear, record_words);
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(ms_global));
        let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
        // Overflow-safe bounds check (`wg_linear < buf_len / record_words`, equivalent to
        // `(wg_linear + 1) * record_words <= buf_len` without u32 multiply/add wraparound).
        let max_groups = self.emit_bin(BinaryOperator::Divide, buf_len, record_words);
        let rec_ok = self.emit_bin(BinaryOperator::Less, wg_linear, max_groups);
        (rec, rec_ok)
    }

    pub(super) fn emit_mesh_store_u32_ptr(
        &mut self,
        buf_ptr: Handle<Expression>,
        index: Handle<Expression>,
        value: Handle<Expression>,
    ) {
        let elem_ptr = self.emit_expr(Expression::Access {
            base: buf_ptr,
            index,
        });
        self.push_stmt(Statement::Store {
            pointer: elem_ptr,
            value,
        });
    }

    pub(super) fn emit_mesh_store_u32(
        &mut self,
        ms_global: Handle<GlobalVariable>,
        index: Handle<Expression>,
        value: Handle<Expression>,
    ) {
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(ms_global));
        self.emit_mesh_store_u32_ptr(buf_ptr, index, value);
    }

    pub(super) fn emit_mesh_prologue_init(
        &mut self,
        layout: MeshOutputLayout,
        ms_global: Handle<GlobalVariable>,
    ) {
        // Zero this group's 4-word header on lane 0 and every lane's primitive index triple
        // (`local_idx < max_primitives`) so early-exiting / culled meshlets never leave stale
        // counts or phantom triangles from a previous `DispatchMesh` in the shared `ms_out` buffer.
        let (rec, rec_ok) = self.mesh_record_base_and_ok(layout, ms_global);
        let local_idx = self.raw_expr(Expression::FunctionArgument(3));
        let zero = self.lit_u32(0);
        let is_lane0 = self.emit_bin(BinaryOperator::Equal, local_idx, zero);
        let hcond = self.emit_bin(BinaryOperator::LogicalAnd, is_lane0, rec_ok);
        let haccept = self.lower_nested(|s| {
            let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
            for word_off in 0..4u32 {
                let off = s.lit_u32(word_off);
                let idx = if word_off == 0 { rec } else { s.emit_bin(BinaryOperator::Add, rec, off) };
                let z = s.lit_u32(0);
                s.emit_mesh_store_u32_ptr(buf_ptr, idx, z);
            }
        });
        self.push_stmt(Statement::If { condition: hcond, accept: haccept, reject: naga::Block::new() });
        let max_prims = self.lit_u32(layout.max_primitives);
        let prim_ok = self.emit_bin(BinaryOperator::Less, local_idx, max_prims);
        let pcond = self.emit_bin(BinaryOperator::LogicalAnd, prim_ok, rec_ok);
        let paccept = self.lower_nested(|s| {
            let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
            let ibase = s.lit_u32(layout.index_base_words());
            let c3 = s.lit_u32(3);
            let poff = s.emit_bin(BinaryOperator::Multiply, local_idx, c3);
            let rec_i = s.emit_bin(BinaryOperator::Add, rec, ibase);
            let pbase = s.emit_bin(BinaryOperator::Add, rec_i, poff);
            for c in 0..3u32 {
                let dst = if c == 0 { pbase } else { let coff = s.lit_u32(c); s.emit_bin(BinaryOperator::Add, pbase, coff) };
                let z = s.lit_u32(0);
                s.emit_mesh_store_u32_ptr(buf_ptr, dst, z);
            }
        });
        self.push_stmt(Statement::If { condition: pcond, accept: paccept, reject: naga::Block::new() });
    }

    pub(super) fn mesh_lane_write_guard(
        &mut self,
        limit: u32,
        rec_ok: Handle<Expression>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let local_idx = self.raw_expr(Expression::FunctionArgument(3));
        let limit_lit = self.lit_u32(limit);
        let in_bounds = self.emit_bin(BinaryOperator::Less, local_idx, limit_lit);
        let mut guard = self.emit_bin(BinaryOperator::LogicalAnd, in_bounds, rec_ok);
        if self.exec_local.is_some() {
            let exec = self.load_exec();
            let zero = self.lit_u32(0);
            let active = self.emit_bin(BinaryOperator::NotEqual, exec, zero);
            guard = self.emit_bin(BinaryOperator::LogicalAnd, guard, active);
        }
        (local_idx, guard)
    }

    /// Emit `if (exec_mask == 0u) { discard; }` in fragment shaders that track `exec_mask`,
    /// marking subsequent control flow non-uniform per WGSL §16.4 so any later texture sample
    /// avoids implicit derivatives.
    pub(super) fn emit_fragment_exec_discard(&mut self) {
        if self.stage != ShaderStage::Fragment || self.exec_local.is_none() {
            return;
        }
        let exec = self.load_exec();
        let zero = self.lit_u32(0);
        let killed = self.emit_bin(BinaryOperator::Equal, exec, zero);
        let mut accept = naga::Block::new();
        accept.push(Statement::Kill, Span::UNDEFINED);
        self.push_stmt(Statement::If {
            condition: killed,
            accept,
            reject: naga::Block::new(),
        });
        self.cf_nonuniform_return = true;
    }

    pub(super) fn translate_exp(
        &mut self,
        target: Rdna2ExportTarget,
        en: u8,
        compr: bool,
        done: bool,
        vm: bool,
        vsrc: [u8; 4],
    ) -> bool {
        if let (Some(layout), Some(ms_global)) = (self.mesh_output, self.mesh_out_global) {
            return match target {
                Rdna2ExportTarget::Null | Rdna2ExportTarget::Pos(1..=4) => true,
                Rdna2ExportTarget::Pos(0) => {
                    let comps = self.build_export_components(en, compr, vsrc, 1.0);
                    let (rec, rec_ok) = self.mesh_record_base_and_ok(layout, ms_global);
                    let (vert_idx, cond) =
                        self.mesh_lane_write_guard(layout.max_vertices, rec_ok);
                    let accept = self.lower_nested(|s| {
                        let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
                        let c4 = s.lit_u32(4);
                        let vwords = s.lit_u32(layout.vertex_words);
                        let voff = s.emit_bin(BinaryOperator::Multiply, vert_idx, vwords);
                        let rec4 = s.emit_bin(BinaryOperator::Add, rec, c4);
                        let vbase = s.emit_bin(BinaryOperator::Add, rec4, voff);
                        for (c, comp) in comps.into_iter().enumerate() {
                            let bits = s.bitcast_f32_to_u32(comp);
                            let idx = if c == 0 {
                                vbase
                            } else {
                                let coff = s.lit_u32(c as u32);
                                s.emit_bin(BinaryOperator::Add, vbase, coff)
                            };
                            s.emit_mesh_store_u32_ptr(buf_ptr, idx, bits);
                        }
                    });
                    self.push_stmt(Statement::If {
                        condition: cond,
                        accept,
                        reject: naga::Block::new(),
                    });
                    true
                }
                Rdna2ExportTarget::Param(n) => {
                    let attr_idx = u32::from(n);
                    if attr_idx >= layout.attribute_count() {
                        return true;
                    }
                    let comps = self.build_export_components(en, compr, vsrc, 0.0);
                    let (rec, rec_ok) = self.mesh_record_base_and_ok(layout, ms_global);
                    let (vert_idx, cond) =
                        self.mesh_lane_write_guard(layout.max_vertices, rec_ok);
                    let total_attr_off = 8 + 4 * attr_idx;
                    let accept = self.lower_nested(|s| {
                        let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
                        let vwords = s.lit_u32(layout.vertex_words);
                        let voff = s.emit_bin(BinaryOperator::Multiply, vert_idx, vwords);
                        let rec_v = s.emit_bin(BinaryOperator::Add, rec, voff);
                        let aoff = s.lit_u32(total_attr_off);
                        let abase = s.emit_bin(BinaryOperator::Add, rec_v, aoff);
                        for (c, comp) in comps.into_iter().enumerate() {
                            let bits = s.bitcast_f32_to_u32(comp);
                            let idx = if c == 0 {
                                abase
                            } else {
                                let coff = s.lit_u32(c as u32);
                                s.emit_bin(BinaryOperator::Add, abase, coff)
                            };
                            s.emit_mesh_store_u32_ptr(buf_ptr, idx, bits);
                        }
                    });
                    self.push_stmt(Statement::If {
                        condition: cond,
                        accept,
                        reject: naga::Block::new(),
                    });
                    true
                }
                Rdna2ExportTarget::Prim => {
                    let prim_word = if (en & 1) != 0 {
                        let f = self.load_vgpr_f32(vsrc[0]);
                        self.bitcast_f32_to_u32(f)
                    } else {
                        self.lit_u32(0)
                    };
                    let (rec, rec_ok) = self.mesh_record_base_and_ok(layout, ms_global);
                    let prim_idx = self.raw_expr(Expression::FunctionArgument(3));
                    let limit_lit = self.lit_u32(layout.max_primitives);
                    let in_bounds = self.emit_bin(BinaryOperator::Less, prim_idx, limit_lit);
                    let cond = self.emit_bin(BinaryOperator::LogicalAnd, in_bounds, rec_ok);
                    let accept = self.lower_nested(|s| {
                        let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
                        let idx_base = s.lit_u32(layout.index_base_words());
                        let c3 = s.lit_u32(3);
                        let poff = s.emit_bin(BinaryOperator::Multiply, prim_idx, c3);
                        let base_plus = s.emit_bin(BinaryOperator::Add, rec, idx_base);
                        let pbase = s.emit_bin(BinaryOperator::Add, base_plus, poff);
                        // GFX10.3 `EXPORT_PRIM`: bits [8:0]/[18:10]/[28:20] = v0/v1/v2 (mask `0x1FF`
                        // strips edge flags), bit 31 = `null_prim`. Inactive lanes (`exec_mask == 0u`)
                        // or `null_prim` overwrite stale `ms_out` indices with degenerate `(0, 0, 0)`.
                        let null_bit = s.lit_u32(0x8000_0000);
                        let zero = s.lit_u32(0);
                        let null_masked = s.emit_bin(BinaryOperator::And, prim_word, null_bit);
                        let mut is_null_prim = s.emit_bin(BinaryOperator::NotEqual, null_masked, zero);
                        if s.exec_local.is_some() {
                            let exec = s.load_exec();
                            let inactive = s.emit_bin(BinaryOperator::Equal, exec, zero);
                            is_null_prim = s.emit_bin(BinaryOperator::LogicalOr, is_null_prim, inactive);
                        }
                        let mask9 = s.lit_u32(0x1FF);
                        let eff_mask = s.emit_select(is_null_prim, zero, mask9);
                        let sh10 = s.lit_u32(10);
                        let sh20 = s.lit_u32(20);
                        let i0 = s.emit_bin(BinaryOperator::And, prim_word, eff_mask);
                        let t1 = s.emit_bin(BinaryOperator::ShiftRight, prim_word, sh10);
                        let i1 = s.emit_bin(BinaryOperator::And, t1, eff_mask);
                        let t2 = s.emit_bin(BinaryOperator::ShiftRight, prim_word, sh20);
                        let i2 = s.emit_bin(BinaryOperator::And, t2, eff_mask);
                        for (c, idx_val) in [(0u32, i0), (1u32, i1), (2u32, i2)] {
                            let dst = if c == 0 {
                                pbase
                            } else {
                                let coff = s.lit_u32(c);
                                s.emit_bin(BinaryOperator::Add, pbase, coff)
                            };
                            s.emit_mesh_store_u32_ptr(buf_ptr, dst, idx_val);
                        }
                    });
                    self.push_stmt(Statement::If {
                        condition: cond,
                        accept,
                        reject: naga::Block::new(),
                    });
                    true
                }
                _ => false,
            };
        }
        match (self.stage, target) {
            (ShaderStage::Fragment, Rdna2ExportTarget::Null) => {
                if vm {
                    self.emit_fragment_exec_discard();
                    self.ps_pending_vm_discard = false;
                }
                true
            }
            (_, Rdna2ExportTarget::Null) => true,
            (ShaderStage::Vertex, Rdna2ExportTarget::Pos(0)) => {
                let Some(out_local) = self.vs_out_local else {
                    return false;
                };
                let val = self.build_export_vec4(en, compr, vsrc, 1.0);
                let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                let field_ptr = self.emit_expr(Expression::AccessIndex {
                    base: base_ptr,
                    index: 0,
                });
                self.func.body.push(
                    Statement::Store {
                        pointer: field_ptr,
                        value: val,
                    },
                    Span::UNDEFINED,
                );
                true
            }
            (ShaderStage::Vertex, Rdna2ExportTarget::Pos(1..=4)) => true,
            (ShaderStage::Vertex, Rdna2ExportTarget::Param(n)) => {
                let Some(out_local) = self.vs_out_local else {
                    return false;
                };
                let clamped = n % MAX_INTER_STAGE_LOCATIONS;
                let Some(&member_idx) = self.vs_param_member_index.get(&clamped) else {
                    return false;
                };
                let val = self.build_export_vec4(en, compr, vsrc, 0.0);
                let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                let field_ptr = self.emit_expr(Expression::AccessIndex {
                    base: base_ptr,
                    index: member_idx,
                });
                self.func.body.push(
                    Statement::Store {
                        pointer: field_ptr,
                        value: val,
                    },
                    Span::UNDEFINED,
                );
                if n == MAX_INTER_STAGE_LOCATIONS
                    && let Some(&exact_member) = self.vs_param_member_index.get(&n)
                {
                    let exact_ptr = self.emit_expr(Expression::AccessIndex {
                        base: base_ptr,
                        index: exact_member,
                    });
                    self.func.body.push(
                        Statement::Store {
                            pointer: exact_ptr,
                            value: val,
                        },
                        Span::UNDEFINED,
                    );
                }
                true
            }
            (ShaderStage::Fragment, Rdna2ExportTarget::Mrt(n)) => {
                let Some(out_local) = self.ps_out_local else {
                    return false;
                };
                let Some(&member_idx) = self.ps_mrt_member_index.get(&n) else {
                    return false;
                };
                let mrt_ty = self.ps_mrt_types.get(&n).copied().unwrap_or_default();
                let val = self.build_export_vec4_typed(en, compr, vsrc, 1.0, mrt_ty);
                let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                let field_ptr = self.emit_expr(Expression::AccessIndex {
                    base: base_ptr,
                    index: member_idx,
                });
                self.func.body.push(
                    Statement::Store {
                        pointer: field_ptr,
                        value: val,
                    },
                    Span::UNDEFINED,
                );
                if vm || (done && self.ps_pending_vm_discard) {
                    if done {
                        self.emit_fragment_exec_discard();
                        self.ps_pending_vm_discard = false;
                    } else {
                        self.ps_pending_vm_discard = true;
                    }
                }
                true
            }
            (ShaderStage::Fragment, Rdna2ExportTarget::MrtZ) => {
                self.emit_mrtz_export(en, compr, done, vm, vsrc)
            }
            _ => false,
        }
    }


    // -- Ray tracing BVH & FLAT/GLOBAL address-arena lowering (S65 / #1674) --

    pub(super) fn vec2_u32_ty(&mut self) -> Handle<Type> {
        insert_type(
            &mut self.module,
            None,
            TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::U32,
            },
        )
    }

    pub(super) fn vec4_u32_ty(&mut self) -> Handle<Type> {
        insert_type(
            &mut self.module,
            None,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        )
    }

    pub(super) fn ensure_pg6_load32_stub(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_pg6_load32 {
            return h;
        }
        let vec2_u32_ty = self.vec2_u32_ty();
        // Use a non-digit-ending name (`pg6_load32_stub`) so Naga's namer never appends a
        // disambiguating `_` suffix; `strip_rt_prelude_stubs` removes the stub definition and
        // rewrites calls to the runtime prelude's `pg6_load32(`.
        let mut f = Function {
            name: Some("pg6_load32_stub".to_string()),
            arguments: vec![FunctionArgument {
                name: Some("addr".to_string()),
                ty: vec2_u32_ty,
                binding: None,
            }],
            result: Some(FunctionResult {
                ty: self.types.u32_ty,
                binding: None,
            }),
            ..Function::default()
        };
        let zero = f
            .expressions
            .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
        f.body
            .push(Statement::Return { value: Some(zero) }, Span::UNDEFINED);
        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_pg6_load32 = Some(h);
        h
    }

    pub(super) fn call_pg6_load32(&mut self, addr: Handle<Expression>) -> Handle<Expression> {
        let f = self.ensure_pg6_load32_stub();
        self.call_helper_1(f, addr)
    }

    pub(super) fn ensure_pg6_bvh_intersect_stub(&mut self) -> Handle<Function> {
        if let Some(h) = self.helper_pg6_bvh_intersect {
            return h;
        }
        let vec4_u32_ty = self.vec4_u32_ty();
        let vec2_u32_ty = self.vec2_u32_ty();
        let mut f = Function {
            name: Some("pg6_bvh_intersect".to_string()),
            arguments: vec![
                FunctionArgument {
                    name: Some("desc".to_string()),
                    ty: vec4_u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("node".to_string()),
                    ty: vec2_u32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("extent".to_string()),
                    ty: self.types.f32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("origin".to_string()),
                    ty: self.types.vec3_f32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("dir".to_string()),
                    ty: self.types.vec3_f32_ty,
                    binding: None,
                },
                FunctionArgument {
                    name: Some("inv_dir".to_string()),
                    ty: self.types.vec3_f32_ty,
                    binding: None,
                },
            ],
            result: Some(FunctionResult {
                ty: vec4_u32_ty,
                binding: None,
            }),
            ..Function::default()
        };
        let zero = f
            .expressions
            .append(Expression::ZeroValue(vec4_u32_ty), Span::UNDEFINED);
        f.body
            .push(Statement::Return { value: Some(zero) }, Span::UNDEFINED);
        let h = self.module.functions.append(f, Span::UNDEFINED);
        self.helper_pg6_bvh_intersect = Some(h);
        h
    }

    pub(super) fn call_pg6_bvh_intersect(
        &mut self,
        desc: Handle<Expression>,
        node: Handle<Expression>,
        extent: Handle<Expression>,
        origin: Handle<Expression>,
        dir: Handle<Expression>,
        inv_dir: Handle<Expression>,
    ) -> Handle<Expression> {
        let f = self.ensure_pg6_bvh_intersect_stub();
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(f), Span::UNDEFINED);
        self.func.body.push(
            Statement::Call {
                function: f,
                arguments: vec![desc, node, extent, origin, dir, inv_dir],
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    pub(super) fn emit_add_u64(
        &mut self,
        a_lo: Handle<Expression>,
        a_hi: Handle<Expression>,
        b_lo: Handle<Expression>,
        b_hi: Handle<Expression>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let sum_lo = self.emit_bin(BinaryOperator::Add, a_lo, b_lo);
        let overflow = self.emit_bin(BinaryOperator::Less, sum_lo, a_lo);
        let one = self.lit_u32(1);
        let zero = self.lit_u32(0);
        let carry = self.emit_select(overflow, one, zero);
        let sum_hi_0 = self.emit_bin(BinaryOperator::Add, a_hi, b_hi);
        let sum_hi = self.emit_bin(BinaryOperator::Add, sum_hi_0, carry);
        (sum_lo, sum_hi)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_bvh_intersect(
        &mut self,
        op: u8,
        a16: bool,
        nsize: u8,
        vaddr: u8,
        nsa_vaddrs: &[u8; 12],
        vdata: u8,
        srsrc: u8,
    ) -> bool {
        if self.stage == ShaderStage::Vertex || self.mesh_output.is_some() {
            return false;
        }
        let is_64 = match op {
            0xE6 => false,
            0xE7 => true,
            _ => return false,
        };

        let load_addr_f32 = |this: &mut Self, idx: u8| -> Handle<Expression> {
            match mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx) {
                Some(reg) => this.load_vgpr_f32(reg),
                None => this.lit_f32(0.0),
            }
        };
        let load_addr_u32 = |this: &mut Self, idx: u8| -> Handle<Expression> {
            match mimg_addr_vgpr(vaddr, nsize, nsa_vaddrs, idx) {
                Some(reg) => {
                    let vf = this.load_vgpr_f32(reg);
                    this.bitcast_f32_to_u32(vf)
                }
                None => this.lit_u32(0),
            }
        };

        let srsrc_base = srsrc.saturating_mul(4);
        let d0 = match checked_sgpr_reg(srsrc_base, 0) {
            Some(r) => self.load_sgpr_u32(r),
            None => self.lit_u32(0),
        };
        let d1 = match checked_sgpr_reg(srsrc_base, 1) {
            Some(r) => self.load_sgpr_u32(r),
            None => self.lit_u32(0),
        };
        let d2 = match checked_sgpr_reg(srsrc_base, 2) {
            Some(r) => self.load_sgpr_u32(r),
            None => self.lit_u32(0),
        };
        let d3 = match checked_sgpr_reg(srsrc_base, 3) {
            Some(r) => self.load_sgpr_u32(r),
            None => self.lit_u32(0),
        };
        let vec4_u32_ty = self.vec4_u32_ty();
        let desc = self.emit_expr(Expression::Compose {
            ty: vec4_u32_ty,
            components: vec![d0, d1, d2, d3],
        });

        let node_lo = load_addr_u32(self, 0);
        let (node_hi, base_idx) = if is_64 {
            (load_addr_u32(self, 1), 2u8)
        } else {
            (self.lit_u32(0), 1u8)
        };
        let vec2_u32_ty = self.vec2_u32_ty();
        let node = self.emit_expr(Expression::Compose {
            ty: vec2_u32_ty,
            components: vec![node_lo, node_hi],
        });

        let extent = load_addr_f32(self, base_idx);
        let ox = load_addr_f32(self, base_idx + 1);
        let oy = load_addr_f32(self, base_idx + 2);
        let oz = load_addr_f32(self, base_idx + 3);
        let origin = self.emit_expr(Expression::Compose {
            ty: self.types.vec3_f32_ty,
            components: vec![ox, oy, oz],
        });

        let dir_base = base_idx + 4;
        let (dir, inv_dir) = if !a16 {
            let dx = load_addr_f32(self, dir_base);
            let dy = load_addr_f32(self, dir_base + 1);
            let dz = load_addr_f32(self, dir_base + 2);
            let ix = load_addr_f32(self, dir_base + 3);
            let iy = load_addr_f32(self, dir_base + 4);
            let iz = load_addr_f32(self, dir_base + 5);
            let dir = self.emit_expr(Expression::Compose {
                ty: self.types.vec3_f32_ty,
                components: vec![dx, dy, dz],
            });
            let inv_dir = self.emit_expr(Expression::Compose {
                ty: self.types.vec3_f32_ty,
                components: vec![ix, iy, iz],
            });
            (dir, inv_dir)
        } else {
            let u0 = load_addr_u32(self, dir_base);
            let u1 = load_addr_u32(self, dir_base + 1);
            let u2 = load_addr_u32(self, dir_base + 2);
            let p0 = self.emit_expr(Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg: u0,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let p1 = self.emit_expr(Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg: u1,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let p2 = self.emit_expr(Expression::Math {
                fun: MathFunction::Unpack2x16float,
                arg: u2,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let dx = self.emit_expr(Expression::AccessIndex { base: p0, index: 0 });
            let dy = self.emit_expr(Expression::AccessIndex { base: p0, index: 1 });
            let dz = self.emit_expr(Expression::AccessIndex { base: p1, index: 0 });
            let ix = self.emit_expr(Expression::AccessIndex { base: p1, index: 1 });
            let iy = self.emit_expr(Expression::AccessIndex { base: p2, index: 0 });
            let iz = self.emit_expr(Expression::AccessIndex { base: p2, index: 1 });
            let dir = self.emit_expr(Expression::Compose {
                ty: self.types.vec3_f32_ty,
                components: vec![dx, dy, dz],
            });
            let inv_dir = self.emit_expr(Expression::Compose {
                ty: self.types.vec3_f32_ty,
                components: vec![ix, iy, iz],
            });
            (dir, inv_dir)
        };

        let res = self.call_pg6_bvh_intersect(desc, node, extent, origin, dir, inv_dir);
        for c in 0..4u8 {
            let comp = self.emit_expr(Expression::AccessIndex {
                base: res,
                index: u32::from(c),
            });
            self.store_vgpr_offset_u32(vdata, c, comp);
        }
        true
    }
}

#[cfg(test)]
mod tests_cubemap_and_resinfo {
    use super::super::tests::{
        assert_naga_wgsl_valid, enc_exp, enc_mimg, enc_sopp, enc_vintrp, enc_vop1, enc_vop2,
        enc_vop3, words_to_bytes,
    };
    use super::super::types::{Rdna2StageOverride, Rdna2TranslateOptions};
    use super::super::wgsl_emit::translate_rdna2_to_wgsl;
    use crate::convert::ShaderStage;

    #[allow(clippy::too_many_arguments)]
    fn enc_mimg_flags(
        op: u8,
        dmask: u8,
        dim: u8,
        a16: bool,
        d16: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        ssamp: u8,
    ) -> [u32; 2] {
        let [w0, w1_base] = enc_mimg(op, dmask, dim, vaddr, vdata, srsrc, ssamp);
        let w1 = w1_base | (u32::from(a16) << 30) | (u32::from(d16) << 31);
        [w0, w1]
    }

    /// Reference model of `alu_vector.rs` `v_cube{id,sc,tc,ma}_f32` -> `rcp(|ma|)` -> `fma(..., 1.5)`.
    fn eval_rdna2_v_cube_forward(x: f32, y: f32, z: f32) -> (f32, f32, f32) {
        let ax = x.abs();
        let ay = y.abs();
        let az = z.abs();
        let z_major = az >= ax && az >= ay;
        let y_major = ay >= ax;
        let face_id = if z_major {
            if z < 0.0 { 5.0 } else { 4.0 }
        } else if y_major {
            if y < 0.0 { 3.0 } else { 2.0 }
        } else if x < 0.0 {
            1.0
        } else {
            0.0
        };
        let sc = if z_major {
            if z < 0.0 { -x } else { x }
        } else if y_major {
            x
        } else if x < 0.0 {
            z
        } else {
            -z
        };
        let tc = if z_major {
            -y
        } else if y_major {
            if y < 0.0 { -z } else { z }
        } else {
            -y
        };
        let ma = 2.0 * if z_major {
            z
        } else if y_major {
            y
        } else {
            x
        };
        let inv_ma = 1.0 / ma.abs();
        let u = sc * inv_ma + 1.5;
        let v = tc * inv_ma + 1.5;
        (u, v, face_id)
    }

    /// Reference model of `emit_rdna2_cube_face_and_slice` + `reconstruct_rdna2_cube_dir`.
    fn eval_reconstruct_cube_dir(u: f32, v: f32, w: f32) -> ([f32; 3], i32) {
        let w_u = w.floor().clamp(0.0, 16_777_215.0) as u32;
        let face = w_u & 7;
        let slice = (w_u >> 3) as i32;
        let s = (u - 1.5) * 2.0;
        let t = (v - 1.5) * 2.0;
        let dir = match face {
            0 => [1.0, -t, -s],
            1 => [-1.0, -t, s],
            2 => [s, 1.0, t],
            3 => [s, -1.0, -t],
            4 => [s, -t, 1.0],
            _ => [-s, -t, -1.0],
        };
        (dir, slice)
    }

    /// Reference model of `reconstruct_rdna2_cube_grad`.
    fn eval_reconstruct_cube_grad(face: u32, du: f32, dv: f32) -> [f32; 3] {
        let ds = du * 2.0;
        let dt = dv * 2.0;
        match face {
            0 => [0.0, -dt, -ds],
            1 => [0.0, -dt, ds],
            2 => [ds, 0.0, dt],
            3 => [ds, 0.0, -dt],
            4 => [ds, -dt, 0.0],
            _ => [-ds, -dt, 0.0],
        }
    }

    #[test]
    fn rdna2_cube_roundtrip_all_six_faces_exact_algebraic_inverse_and_shader_wgsl() {
        // Part 1: Mathematical round-trip & Jacobian finite-difference verification across all 6 faces
        let test_dirs: [(f32, f32, f32, u32); 6] = [
            (3.0, -0.75, 1.25, 0),  // +X
            (-4.0, 1.5, -0.5, 1),   // -X
            (0.6, 2.5, -1.1, 2),    // +Y
            (-0.8, -5.0, 2.2, 3),   // -Y
            (1.3, -0.4, 3.5, 4),    // +Z
            (-0.9, 1.7, -2.5, 5),   // -Z
        ];
        for (x, y, z, expected_face) in test_dirs {
            let (u, v, face_id) = eval_rdna2_v_cube_forward(x, y, z);
            assert_eq!(face_id as u32, expected_face);
            let major = x.abs().max(y.abs()).max(z.abs());
            let expected = [x / major, y / major, z / major];
            for slice in [0i32, 1, 3, 7] {
                let w = face_id + 8.0 * (slice as f32);
                let (got, got_slice) = eval_reconstruct_cube_dir(u, v, w);
                assert_eq!(got_slice, slice, "slice mismatch for face {expected_face}");
                for axis in 0..3 {
                    assert!(
                        (got[axis] - expected[axis]).abs() < 1e-6,
                        "face {expected_face} axis {axis}: got {} expected {}",
                        got[axis],
                        expected[axis]
                    );
                }
            }
            // Verify Jacobian against central finite differences of `eval_reconstruct_cube_dir`
            let eps = 1e-4f32;
            let (du_test, dv_test) = (0.125f32, -0.075f32);
            let (d_u_pos, _) = eval_reconstruct_cube_dir(u + eps, v, face_id);
            let (d_u_neg, _) = eval_reconstruct_cube_dir(u - eps, v, face_id);
            let (d_v_pos, _) = eval_reconstruct_cube_dir(u, v + eps, face_id);
            let (d_v_neg, _) = eval_reconstruct_cube_dir(u, v - eps, face_id);
            let grad = eval_reconstruct_cube_grad(expected_face, du_test, dv_test);
            for axis in 0..3 {
                let fd_u = (d_u_pos[axis] - d_u_neg[axis]) / (2.0 * eps);
                let fd_v = (d_v_pos[axis] - d_v_neg[axis]) / (2.0 * eps);
                let expected_grad = fd_u * du_test + fd_v * dv_test;
                assert!(
                    (grad[axis] - expected_grad).abs() < 1e-3,
                    "face {expected_face} grad axis {axis}: got {} expected {}",
                    grad[axis],
                    expected_grad
                );
            }
        }

        // Part 2: Full RDNA2 fragment shader round-trip:
        //   v_cube{id,sc,tc,ma}_f32 -> v_rcp_f32 |ma| -> v_fmaak_f32(..., 1.5) -> image_sample dim:3
        let mut words = Vec::new();
        // Interpolate 3D direction (x, y, z) into v2, v3, v4
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(1, 2, 0, 0, 1));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        words.push(enc_vintrp(1, 3, 0, 1, 1));
        words.push(enc_vintrp(0, 4, 0, 2, 0));
        words.push(enc_vintrp(1, 4, 0, 2, 1));
        // v_cubeid_f32 v7, v2, v3, v4
        words.extend_from_slice(&enc_vop3(0x144, 7, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
        // v_cubesc_f32 v5, v2, v3, v4
        words.extend_from_slice(&enc_vop3(0x145, 5, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
        // v_cubetc_f32 v6, v2, v3, v4
        words.extend_from_slice(&enc_vop3(0x146, 6, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
        // v_cubema_f32 v8, v2, v3, v4
        words.extend_from_slice(&enc_vop3(0x147, 8, 256 + 2, 256 + 3, 256 + 4, false, 0, 0, 0));
        // v_rcp_f32 v8, |v8| (VOP3 v_rcp_f32 = 0x1AA, abs0 = 0b001)
        words.extend_from_slice(&enc_vop3(0x1AA, 8, 256 + 8, 0, 0, false, 0, 0b001, 0));
        // v_fmaak_f32 v5, v5, v8, 1.5 (VOP2 op=0x2D + literal 0x3FC00000)
        words.push(enc_vop2(0x2D, 5, 256 + 5, 8));
        words.push(1.5f32.to_bits());
        // v_fmaak_f32 v6, v6, v8, 1.5
        words.push(enc_vop2(0x2D, 6, 256 + 6, 8));
        words.push(1.5f32.to_bits());
        // image_sample v[10:13], v[5:7], s[8:15], s[4:7] dmask:0xf dim:3 (Cube)
        words.extend_from_slice(&enc_mimg(0x20, 0xF, 3, 5, 10, 2, 1));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [10, 11, 12, 13]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("cubemap round-trip fragment shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Fragment);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_cube<f32>"),
            "expected texture_cube<f32>:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSample("),
            "expected uniform-CF textureSample:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("floor(") && out.wgsl.contains("& 7u"),
            "expected face_id decoding via floor + & 7u:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("- 1.5"),
            "expected (u - 1.5) * 2.0 unbiasing:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn rdna2_cube_array_extracts_slice_from_third_vgpr_w_and_keeps_lod_aligned() {
        // CubeArray (`dim:7`) with `image_sample_l` (0x24):
        //   v2 = u, v3 = v, v4 = w (face_id + 8.0 * slice), v5 = lod
        //   v6 is intentionally distinct and must NOT be read as a bogus 4th coord VGPR.
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        words.push(enc_vintrp(0, 4, 0, 2, 0));
        words.push(enc_vintrp(0, 5, 0, 3, 0));
        words.extend_from_slice(&enc_mimg(0x24, 0xF, 7, 2, 10, 2, 1));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [10, 11, 12, 13]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("CubeArray image_sample_l must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_cube_array<f32>"),
            "expected texture_cube_array<f32>:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains(">> 3u") && out.wgsl.contains("& 7u"),
            "expected slice extraction (>> 3u) and face extraction (& 7u) from w:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSampleLevel("),
            "expected textureSampleLevel:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("v_6_"),
            "CubeArray must not read a bogus 4th coordinate VGPR v6:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn rdna2_cube_image_sample_d_uses_four_face_grads_and_3d_still_uses_six() {
        // Cube `image_sample_d` (0x22, dim:3):
        //   v[2..5] = (dudx, dvdx, dudy, dvdy) [4 VGPRs]
        //   v[6..8] = (u, v, face_id)          [uv_base = 4, NOT 6!]
        // 3D `image_sample_d` (0x22, dim:2):
        //   v[10..15] = (dudx, dvdx, dwdx, dudy, dvdy, dwdy) [6 VGPRs]
        //   v[16..18] = (u, v, w)                            [uv_base = 6]
        let mut words = Vec::new();
        for (idx, reg) in (2u8..=8u8).enumerate() {
            words.push(enc_vintrp(0, reg, (idx / 4) as u8, (idx % 4) as u8, 0));
        }
        // Cube image_sample_d -> v[20..23]
        words.extend_from_slice(&enc_mimg(0x22, 0xF, 3, 2, 20, 2, 1));
        for (idx, reg) in (10u8..=18u8).enumerate() {
            words.push(enc_vintrp(0, reg, 2 + (idx / 4) as u8, (idx % 4) as u8, 0));
        }
        // 3D image_sample_d -> v[24..27]
        words.extend_from_slice(&enc_mimg(0x22, 0xF, 2, 10, 24, 4, 1));
        words.push(enc_vop2(0x03, 20, 256 + 20, 24));
        words.push(enc_vop2(0x03, 21, 256 + 21, 25));
        words.push(enc_vop2(0x03, 22, 256 + 22, 26));
        words.push(enc_vop2(0x03, 23, 256 + 23, 27));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [20, 21, 22, 23]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("Cube and 3D image_sample_d must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("texture_cube<f32>") && out.wgsl.contains("texture_3d<f32>"),
            "expected both texture_cube and texture_3d:\n{}",
            out.wgsl
        );
        assert_eq!(
            out.wgsl.matches("textureSampleGrad(").count(),
            2,
            "expected two textureSampleGrad calls:\n{}",
            out.wgsl
        );
        // Cube sample_d must NOT shift uv_base by +2 into v9 (v9 is unwritten)
        assert!(
            !out.wgsl.contains("v_9_"),
            "Cube image_sample_d must read coords from v[6..8], not shifted into v9:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mimg_a16_sample_and_gather4_unpack_f16x2_coords_across_dims() {
        // Exercises `a16 = true` on sample and gather4 ops:
        //   - image_sample (0x20) 2D (dim:1): v2 = f16x2(u, v)
        //   - image_sample_l (0x24) 2D (dim:1): v2 = f16x2(u, v), v3.lo = lod
        //   - image_sample_lz (0x27) Cube (dim:3): v2 = f16x2(u, v), v3.lo = face_id
        //   - image_gather4_lz (0x47) 2DArray (dim:5): v2 = f16x2(u, v), v3.lo = slice
        //   - image_sample_l (0x24) 3D (dim:2): v2 = f16x2(u, v), v3 = f16x2(w, lod)
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        words.extend_from_slice(&enc_mimg_flags(0x20, 0xF, 1, true, false, 2, 4, 2, 1));
        words.extend_from_slice(&enc_mimg_flags(0x24, 0xF, 1, true, false, 2, 8, 2, 1));
        words.extend_from_slice(&enc_mimg_flags(0x27, 0xF, 3, true, false, 2, 12, 4, 1));
        words.extend_from_slice(&enc_mimg_flags(0x47, 0x1, 5, true, false, 2, 16, 6, 1));
        words.extend_from_slice(&enc_mimg_flags(0x24, 0xF, 2, true, false, 2, 20, 8, 1));
        words.push(enc_vop2(0x03, 4, 256 + 4, 8));
        words.push(enc_vop2(0x03, 5, 256 + 5, 12));
        words.push(enc_vop2(0x03, 6, 256 + 6, 16));
        words.push(enc_vop2(0x03, 7, 256 + 7, 20));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("a16 sample and gather4 shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("unpack2x16float("),
            "expected unpack2x16float for a16 coords:\n{}",
            out.wgsl
        );
        assert!(out.wgsl.contains("textureSample("), "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("textureSampleLevel("),
            "WGSL:\n{}",
            out.wgsl
        );
        assert!(out.wgsl.contains("textureGather("), "WGSL:\n{}", out.wgsl);
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn gather4_l_reads_the_explicit_level_not_the_base_mip() {
        // WGSL `textureGather` has no level argument (always the base mip): an explicit-LOD gather
        // (HiZ occlusion tests) must load the 2x2 footprint at that level instead, and a `_o` texel
        // offset must be scaled by that level's size.
        //   - image_gather4_l (0x44) 2D: v2 = u, v3 = v, v4 = lod
        //   - image_gather4_l_o (0x54) 2D: v5 = offset, v6 = u, v7 = v, v8 = lod
        let mut words = Vec::new();
        words.push(enc_vintrp(0, 2, 0, 0, 0));
        words.push(enc_vintrp(0, 3, 0, 1, 0));
        words.push(enc_vintrp(0, 4, 0, 2, 0));
        words.push(enc_vop1(0x01, 5, 129)); // v_mov_b32 v5, 1 (dx = 1)
        words.push(enc_vop1(0x01, 6, 256 + 2));
        words.push(enc_vop1(0x01, 7, 256 + 3));
        words.push(enc_vop1(0x01, 8, 256 + 4));
        words.extend_from_slice(&enc_mimg(0x44, 0x1, 1, 2, 10, 2, 1));
        words.extend_from_slice(&enc_mimg(0x54, 0x1, 1, 5, 14, 2, 1));
        words.push(enc_vop2(0x03, 10, 256 + 10, 14));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [10, 11, 12, 13]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("explicit-LOD gather4 shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(!out.wgsl.contains("textureGather("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("textureNumLevels("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.matches("textureLoad(").count() >= 8, "WGSL:\n{}", out.wgsl);
        assert!(
            !out.wgsl.contains("textureDimensions(tex0_)"),
            "the _o offset must use the gather level's size:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn image_get_resinfo_lowers_2d_2darray_3d_cube_cubearray_and_storage_textures() {
        // Compute shader exercising `image_get_resinfo` (op = 0x0E) across:
        //   - srsrc=2: 2D sampled texture (dim:1), dmask:0xF
        //   - srsrc=4: 2DArray sampled texture (dim:5), dmask:0xF
        //   - srsrc=6: 3D sampled texture (dim:2), dmask:0xF
        //   - srsrc=8: Cube sampled texture (dim:3), dmask:0xF
        //   - srsrc=10: CubeArray sampled texture (dim:7), dmask:0xF
        //   - srsrc=12: 2D storage texture (dim:1, paired with image_store), dmask:0xF
        //   - srsrc=2: a16 + d16 packed resinfo, dmask:0x3
        let mut words = Vec::new();
        // v0 = mip level (0)
        words.push(enc_vop1(0x01, 0, 128));
        // Seed each texture binding with a paired MIMG op on the same srsrc slot
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 1, 0, 4, 2, 1)); // 2D sampled
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 5, 0, 5, 4, 1)); // 2DArray sampled
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 2, 0, 6, 6, 1)); // 3D sampled
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 3, 0, 7, 8, 1)); // Cube sampled
        words.extend_from_slice(&enc_mimg(0x27, 0x1, 7, 0, 8, 10, 1)); // CubeArray sampled
        // image_get_resinfo (0x0E) on each texture
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 1, 0, 12, 2, 0));
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 5, 0, 16, 4, 0));
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 2, 0, 20, 6, 0));
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 3, 0, 24, 8, 0));
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 7, 0, 28, 10, 0));
        words.extend_from_slice(&enc_mimg(0x0E, 0xF, 1, 0, 32, 12, 0));
        words.extend_from_slice(&enc_mimg_flags(0x0E, 0x3, 1, true, true, 0, 36, 2, 0));
        // Consume results so all queries stay live and feed image_store on srsrc=12
        for dst_src in [12u8, 15, 18, 19, 22, 26, 30, 31, 32, 35, 36] {
            words.push(enc_vop2(0x1C, 4, 256 + u16::from(dst_src), 4)); // v_or_b32 v4, v[dst_src], v4
        }
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 4, 12, 0)); // image_store 2D
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("image_get_resinfo compute shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("textureDimensions("),
            "expected textureDimensions:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureNumLayers("),
            "expected textureNumLayers:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureNumLevels("),
            "expected textureNumLevels:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn vertex_exp_pos1_to_pos4_accepted_without_unsupported_ops() {
        let mut words = Vec::new();
        words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
        words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
        // exp pos0 (target 12)
        words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1]));
        // exp pos1..pos4 (targets 13..=16)
        words.extend_from_slice(&enc_exp(13, 0xF, false, false, false, [1, 2, 2, 1]));
        words.extend_from_slice(&enc_exp(14, 0xF, false, false, false, [1, 2, 2, 1]));
        words.extend_from_slice(&enc_exp(15, 0xF, false, false, false, [1, 2, 2, 1]));
        words.extend_from_slice(&enc_exp(16, 0xF, false, false, false, [1, 2, 2, 1]));
        // exp param0 (target 32) done
        words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [1, 2, 0, 0]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Vertex,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("vertex shader with exp pos1..4 must translate");

        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Vertex);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.binding_summary.exports_position);
        assert!(
            out.wgsl.contains("@builtin(position)"),
            "pos0 must still emit @builtin(position):\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }
}

#[cfg(test)]
mod tests_mesh_export_and_mimg {
    use super::super::tests::{
        assert_naga_wgsl_valid, enc_exp, enc_mimg, enc_sop1, enc_sop2, enc_sopp, enc_vintrp,
        enc_vop1, enc_vop2, enc_vopc, words_to_bytes,
    };
    use super::super::types::{MeshOutputLayout, Rdna2StageOverride, Rdna2TranslateOptions};
    use super::super::wgsl_emit::translate_rdna2_to_wgsl;
    use crate::convert::ShaderStage;
    use crate::rdna2::{SENDMSG_ID_GS_ALLOC_REQ, SENDMSG_ID_GS_DONE};
    use crate::wave_emul::interp::{Memory, Val, run_compute};

    #[allow(clippy::too_many_arguments)]
    fn enc_mimg_flags(
        op: u8,
        dmask: u8,
        dim: u8,
        a16: bool,
        d16: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        ssamp: u8,
    ) -> [u32; 2] {
        let [w0, w1_base] = enc_mimg(op, dmask, dim, vaddr, vdata, srsrc, ssamp);
        let w1 = w1_base | (u32::from(a16) << 30) | (u32::from(d16) << 31);
        [w0, w1]
    }

    fn parse_and_validate_wgsl(wgsl: &str) -> naga::Module {
        assert_naga_wgsl_valid(wgsl);
        naga::front::wgsl::parse_str(wgsl).expect("WGSL must round-trip parse in Naga")
    }

    #[test]
    fn mesh_multidim_dispatch_linearizes_wg_id_and_guards_ms_out_bounds() {
        // Mesh shader (`workgroup_size = [1, 1, 1]`, 1 vertex, 1 primitive, `pos0` only):
        //   - `record_words = 4 + 1*4 + 1*3 = 11`, `index_base = 8`
        //   - Fits 5 full workgroup records inside the interpreter's `RUNTIME_ARRAY_LEN = 64`
        //     (`5 * 11 = 55 <= 64`, 9 trailing words `55..64`), allowing full execution verification
        //     of 2D (`[2, 2, 1]`), 3D (`[1, 2, 2]`, `[2, 1, 2]`), and overflow-bounded 3D (`[2, 2, 2]`)!
        let mut words = Vec::new();
        // s_mov_b32 m0, (1 << 12) | 1 (1 vertex, 1 primitive)
        words.push(enc_sop1(0x03, 124, 0xFF));
        words.push((1u32 << 12) | 1u32);
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));

        // Compute unique per-workgroup tag s10 = (s2 << 16) | (s1 << 8) | s0
        words.push(enc_sop2(0x1E, 10, 2, 128 + 16)); // s10 = s2 << 16
        words.push(enc_sop2(0x1E, 11, 1, 128 + 8)); // s11 = s1 << 8
        words.push(enc_sop2(0x10, 10, 10, 11)); // s10 |= s11
        words.push(enc_sop2(0x10, 10, 10, 0)); // s10 |= s0

        // Export pos0 = (wg_id.x, wg_id.y, wg_id.z, tag) and prim = (wg_id.x, wg_id.y, wg_id.z)
        words.push(enc_vop1(0x01, 1, 0)); // v1 = s0 (wg_id.x)
        words.push(enc_vop1(0x01, 2, 1)); // v2 = s1 (wg_id.y)
        words.push(enc_vop1(0x01, 3, 2)); // v3 = s2 (wg_id.z)
        words.push(enc_vop1(0x01, 4, 10)); // v4 = tag

        // Pack prim_word in s12 = (s2 << 20) | (s1 << 10) | s0 -> v9
        words.push(enc_sop2(0x1E, 12, 2, 128 + 20));
        words.push(enc_sop2(0x1E, 13, 1, 128 + 10));
        words.push(enc_sop2(0x10, 12, 12, 13));
        words.push(enc_sop2(0x10, 12, 12, 0));
        words.push(enc_vop1(0x01, 9, 12));

        words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 3, 4])); // pos0
        words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [9, 0, 0, 0])); // prim done
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Mesh,
                workgroup_size: [1, 1, 1],
                workgroup_id_sgpr_base: Some(0),
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("multi-dim mesh shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.stage, ShaderStage::Compute);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("@builtin(num_workgroups)"),
            "mesh output indexing must bind @builtin(num_workgroups):\n{}",
            out.wgsl
        );
        let layout = out.mesh_output.expect("mesh_output layout must be present");
        assert_eq!(
            layout,
            MeshOutputLayout {
                max_vertices: 1,
                max_primitives: 1,
                vertex_words: 4,
                root_len_phase: false,
            }
        );
        let record_words = layout.group_record_words() as usize;
        let index_base = layout.index_base_words() as usize;
        assert_eq!(record_words, 11);
        assert_eq!(index_base, 8);

        let module = parse_and_validate_wgsl(&out.wgsl);
        let ms_name = module
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                g.binding
                    .as_ref()
                    .is_some_and(|b| b.group == 3 && b.binding == 0)
                    .then(|| g.name.clone())
                    .flatten()
            })
            .expect("ms_out global at @group(3) @binding(0)");

        // 1) Execute across 2D [2, 2, 1], 3D [2, 1, 2], 3D [1, 2, 2], and overflow-bounded 3D [2, 2, 2]
        //    (where `RUNTIME_ARRAY_LEN = 64` fits `64 / 11 = 5` records: groups 0..5 write cleanly
        //    while groups 5..8 are skipped without touching trailing words 55..64!).
        let max_fit = crate::wave_emul::interp::RUNTIME_ARRAY_LEN / record_words;
        assert_eq!(max_fit, 5);
        for [gx_n, gy_n, gz_n] in [[2u32, 2, 1], [2, 1, 2], [1, 2, 2], [2, 2, 2]] {
            let mem = Memory::new(&module);
            mem.set(
                &module,
                &ms_name,
                Val::C(vec![
                    Val::U(0xCAFE_BABE);
                    crate::wave_emul::interp::RUNTIME_ARRAY_LEN
                ]),
            );
            run_compute(&module, &mem, "cs_main", [gx_n, gy_n, gz_n]);
            let buf = mem.get(&module, &ms_name);
            let words_out = buf.comps();

            let total_groups = (gx_n * gy_n * gz_n) as usize;
            let expected_written = total_groups.min(max_fit);
            for gz in 0..gz_n {
                for gy in 0..gy_n {
                    for gx in 0..gx_n {
                        let linear = (gx + gx_n * (gy + gy_n * gz)) as usize;
                        if linear >= expected_written {
                            continue;
                        }
                        let rec = linear * record_words;
                        assert_eq!(
                            words_out[rec].u(),
                            1,
                            "dispatch [{gx_n},{gy_n},{gz_n}] group ({gx},{gy},{gz}) vertex count"
                        );
                        assert_eq!(
                            words_out[rec + 1].u(),
                            1,
                            "dispatch [{gx_n},{gy_n},{gz_n}] group ({gx},{gy},{gz}) prim count"
                        );
                        assert_eq!(words_out[rec + 2].u(), 0);
                        assert_eq!(words_out[rec + 3].u(), 0);
                        let expected_tag = (gz << 16) | (gy << 8) | gx;
                        assert_eq!(words_out[rec + 4].u(), gx, "pos.x ({gx},{gy},{gz})");
                        assert_eq!(words_out[rec + 5].u(), gy, "pos.y ({gx},{gy},{gz})");
                        assert_eq!(words_out[rec + 6].u(), gz, "pos.z ({gx},{gy},{gz})");
                        assert_eq!(words_out[rec + 7].u(), expected_tag, "pos.w ({gx},{gy},{gz})");
                        assert_eq!(
                            [
                                words_out[rec + index_base].u(),
                                words_out[rec + index_base + 1].u(),
                                words_out[rec + index_base + 2].u(),
                            ],
                            [gx, gy, gz],
                            "prim indices ({gx},{gy},{gz})"
                        );
                    }
                }
            }
            for tail_idx in (expected_written * record_words)..crate::wave_emul::interp::RUNTIME_ARRAY_LEN {
                assert_eq!(
                    words_out[tail_idx].u(),
                    0xCAFE_BABE,
                    "dispatch [{gx_n},{gy_n},{gz_n}] must not touch out-of-bounds word {tail_idx}"
                );
            }
        }

        // 2) Also verify `exp param0` (`vertex_words = 8`, `record_words = 15`) across 2D `[2, 2, 1]`
        //    (`4 * 15 = 60 <= 64`) so all four workgroups write disjoint `pos0` + `param0` + `prim` records.
        let mut words_p = words.clone();
        // Insert `exp param0 [4, 1, 2, 3]` right before `exp prim` (which is 4 words before the end)
        let insert_at = words_p.len() - 4;
        let param_exp = enc_exp(32, 0xF, false, false, false, [4, 1, 2, 3]);
        words_p.splice(insert_at..insert_at, param_exp);

        let out_p = translate_rdna2_to_wgsl(
            &words_to_bytes(&words_p),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Mesh,
                workgroup_size: [1, 1, 1],
                workgroup_id_sgpr_base: Some(0),
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("multi-dim mesh shader with param0 must translate");
        assert!(out_p.naga_validated);
        assert_eq!(out_p.unsupported_op_count, 0, "WGSL:\n{}", out_p.wgsl);
        let layout_p = out_p.mesh_output.expect("mesh_output with param0");
        assert_eq!(layout_p.group_record_words(), 15);

        let mod_p = parse_and_validate_wgsl(&out_p.wgsl);
        let ms_p = mod_p
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                g.binding
                    .as_ref()
                    .is_some_and(|b| b.group == 3 && b.binding == 0)
                    .then(|| g.name.clone())
                    .flatten()
            })
            .expect("ms_out global");
        let mem_p = Memory::new(&mod_p);
        mem_p.set(
            &mod_p,
            &ms_p,
            Val::C(vec![Val::U(0xDEAD_BEEF); crate::wave_emul::interp::RUNTIME_ARRAY_LEN]),
        );
        run_compute(&mod_p, &mem_p, "cs_main", [2, 2, 1]);
        let buf_p = mem_p.get(&mod_p, &ms_p);
        let wp = buf_p.comps();
        for gy in 0..2u32 {
            for gx in 0..2u32 {
                let rec = ((gx + 2 * gy) * 15) as usize;
                let tag = (gy << 8) | gx;
                assert_eq!(wp[rec + 8].u(), tag, "param0.x mismatch ({gx},{gy})");
                assert_eq!(wp[rec + 9].u(), gx, "param0.y mismatch ({gx},{gy})");
                assert_eq!(wp[rec + 10].u(), gy, "param0.z mismatch ({gx},{gy})");
            }
        }
    }

    #[test]
    fn mesh_exp_prim_null_prim_bit_culls_to_degenerate_zero_triangle_and_overwrites_stale_ms_out() {
        // Mesh shader (`workgroup_size = [4, 1, 1]`, 4 vertices, 3 primitives):
        //   - Lane 0: valid prim `(0, 1, 2)` (bit 31 = 0)
        //   - Lane 1: culled prim `0x8000_0000 | (1 << 20) | (2 << 10) | 3` (`null_prim` bit 31 = 1!)
        //   - Lane 2: valid prim `(1, 2, 3)` (bit 31 = 0)
        // Pre-fill `ms_out` with stale `0xDEAD_BEEF` to verify culled prims overwrite stale indices
        // with degenerate `(0, 0, 0)` rather than leaving stale memory or emitting `(3, 2, 1)`.
        let mut words = Vec::new();
        words.push(enc_sop1(0x03, 124, 0xFF));
        words.push((3u32 << 12) | 4u32); // 4 vertices, 3 primitives
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_ALLOC_REQ)));

        // Export simple vertex positions
        words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
        words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
        words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1]));

        // Build dynamic prim_word in v8 based on v0 (`local_idx`):
        //   v8 = prim0 = (2 << 20) | (1 << 10) | 0
        //   if v0 == 1: v8 = 0x8000_0000 | (1 << 20) | (2 << 10) | 3  (null_prim!)
        //   if v0 == 2: v8 = (3 << 20) | (2 << 10) | 1
        words.push(enc_vop1(0x01, 8, 0xFF));
        words.push((2u32 << 20) | (1u32 << 10));
        words.push(enc_vop1(0x01, 9, 0xFF));
        words.push(0x8000_0000u32 | (1u32 << 20) | (2u32 << 10) | 3u32);
        words.push(enc_vopc(0xC2, 128 + 1, 0)); // vcc = (1 == v0)
        words.push(enc_vop2(0x01, 8, 256 + 8, 9)); // v8 = vcc ? v9 : v8
        words.push(enc_vop1(0x01, 10, 0xFF));
        words.push((3u32 << 20) | (2u32 << 10) | 1u32);
        words.push(enc_vopc(0xC2, 128 + 2, 0)); // vcc = (2 == v0)
        words.push(enc_vop2(0x01, 8, 256 + 8, 10)); // v8 = vcc ? v10 : v8

        words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // exp prim done
        words.push(enc_sopp(0x10, u16::from(SENDMSG_ID_GS_DONE)));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Mesh,
                workgroup_size: [4, 1, 1],
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("null_prim mesh shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("2147483648u") || out.wgsl.contains("0x80000000"),
            "exp prim must test GFX10.3 bit 31 null_prim flag:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("511u") || out.wgsl.contains("0x1ff"),
            "exp prim must retain 9-bit index mask (stripping edge-flag bits 9/19/29):\n{}",
            out.wgsl
        );

        let layout = out.mesh_output.expect("mesh_output layout");
        let record_words = layout.group_record_words() as usize;
        let index_base = layout.index_base_words() as usize;

        let module = parse_and_validate_wgsl(&out.wgsl);
        let ms_name = module
            .global_variables
            .iter()
            .find_map(|(_, g)| {
                g.binding
                    .as_ref()
                    .is_some_and(|b| b.group == 3 && b.binding == 0)
                    .then(|| g.name.clone())
                    .flatten()
            })
            .expect("ms_out global");

        let mem = Memory::new(&module);
        mem.set(&module, &ms_name, Val::C(vec![Val::U(0xDEAD_BEEF); record_words]));
        run_compute(&module, &mem, "cs_main", [1, 1, 1]);
        let buf = mem.get(&module, &ms_name);
        let words_out = buf.comps();

        assert_eq!(words_out[0].u(), 4);
        assert_eq!(words_out[1].u(), 3);
        // Prim 0: valid (0, 1, 2)
        assert_eq!(
            [
                words_out[index_base].u(),
                words_out[index_base + 1].u(),
                words_out[index_base + 2].u()
            ],
            [0, 1, 2]
        );
        // Prim 1: null_prim set -> must overwrite stale 0xDEAD_BEEF with degenerate (0, 0, 0)
        assert_eq!(
            [
                words_out[index_base + 3].u(),
                words_out[index_base + 4].u(),
                words_out[index_base + 5].u()
            ],
            [0, 0, 0],
            "null_prim must emit degenerate (0, 0, 0) triangle"
        );
        // Prim 2: valid (1, 2, 3)
        assert_eq!(
            [
                words_out[index_base + 6].u(),
                words_out[index_base + 7].u(),
                words_out[index_base + 8].u()
            ],
            [1, 2, 3]
        );
    }

    #[test]
    fn mimg_1d_and_1d_array_load_mip_store_sample_l_and_sample_d_use_exact_vgpr_offsets() {
        // Compute shader covering non-a16 1D (`dim:0`) and 1DArray (`dim:4`) MIMG VGPR layouts:
        //   - image_load (0x00, dim:0): v2 = x (must NOT read v3)
        //   - image_load_mip (0x01, dim:0): v4 = x, v5 = mip (must NOT read v6)
        //   - image_load_mip (0x01, dim:4): v8 = x, v9 = slice, v10 = mip
        //   - image_store (0x08, dim:0): v12 = x (must NOT read v13)
        //   - image_sample_l (0x24, dim:0): v16 = u, v17 = lod (must NOT read v18)
        //   - image_sample_d (0x22, dim:0): v20 = dudx, v21 = dudy, v22 = u (must NOT read v24)
        let mut words = Vec::new();
        // Seed only the genuinely used address VGPRs from v0 (local_id.x)
        for reg in [2u8, 4, 5, 8, 9, 10, 12, 16, 17, 20, 21, 22] {
            words.push(enc_vop2(0x25, reg, 128 + u16::from(reg), 0)); // v[reg] = reg + v0
        }
        // image_load 1D -> v30
        words.extend_from_slice(&enc_mimg(0x00, 0x1, 0, 2, 30, 2, 0));
        // image_load_mip 1D -> v31
        words.extend_from_slice(&enc_mimg(0x01, 0x1, 0, 4, 31, 2, 0));
        // image_load_mip 1DArray -> v32
        words.extend_from_slice(&enc_mimg(0x01, 0x1, 4, 8, 32, 4, 0));
        // image_sample_l 1D -> v33
        words.extend_from_slice(&enc_mimg(0x24, 0x1, 0, 16, 33, 6, 1));
        // image_sample_d 1D -> v34
        words.extend_from_slice(&enc_mimg(0x22, 0x1, 0, 20, 34, 6, 1));
        // Fold results into v30..v33 and write via image_store 1D
        words.push(enc_vop2(0x03, 30, 256 + 30, 31));
        words.push(enc_vop2(0x03, 31, 256 + 31, 32));
        words.push(enc_vop2(0x03, 32, 256 + 32, 33));
        words.push(enc_vop2(0x03, 33, 256 + 33, 34));
        words.extend_from_slice(&enc_mimg(0x08, 0xF, 0, 12, 30, 8, 0));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Compute,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("1D / 1DArray MIMG compute shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("textureLoad("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("textureSampleLevel("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("textureSampleGrad("), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("textureStore("), "WGSL:\n{}", out.wgsl);
        // None of the phantom 2D-shifted VGPRs (v3, v6, v13, v18, v24) may appear in the WGSL.
        for phantom in ["v_3_", "v_6_", "v_13_", "v_18_", "v_24_"] {
            assert!(
                !out.wgsl.contains(phantom),
                "1D MIMG must not read phantom 2D-shifted VGPR {phantom}:\n{}",
                out.wgsl
            );
        }
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn mimg_shadow_csm_2d_array_rounds_slice_and_get_lod_high_vdata_safe() {
        // Fragment shader exercising cascaded shadow map `Texture2DArray` (`dim:5`) shadow ops:
        //   - image_sample_c_lz (0x2F, dim:5): v[2]=z_ref, v[3]=u, v[4]=v, v[5]=cascade_slice
        //   - image_sample_c_o (0x38, dim:5): v[6]=offset, v[7]=z_ref, v[8]=u, v[9]=v, v[10]=slice
        //   - image_gather4_c_lz (0x4F, dim:5): v[2]=z_ref, v[3]=u, v[4]=v, v[5]=slice
        //   - image_gather4_c_lz_o (0x5F, dim:5): v[6]=offset, v[7]=z_ref, v[8]=u, v[9]=v, v[10]=slice
        // Plus `image_get_lod` (0x60) with dmask:0x0, d16:true, and high vdata=254 (no overflow wrap).
        let mut words = Vec::new();
        for (idx, reg) in (2u8..=10u8).enumerate() {
            words.push(enc_vintrp(0, reg, (idx / 4) as u8, (idx % 4) as u8, 0));
        }
        words.extend_from_slice(&enc_mimg(0x2F, 0x1, 5, 2, 20, 2, 1)); // image_sample_c_lz
        words.extend_from_slice(&enc_mimg(0x38, 0x1, 5, 6, 21, 2, 1)); // image_sample_c_o
        words.extend_from_slice(&enc_mimg(0x4F, 0x1, 5, 2, 24, 2, 1)); // image_gather4_c_lz
        words.extend_from_slice(&enc_mimg(0x5F, 0x1, 5, 6, 28, 2, 1)); // image_gather4_c_lz_o
        // image_get_lod (0x60) edge cases: dmask=0, d16=true, and high vdata=254
        words.extend_from_slice(&enc_mimg_flags(0x60, 0x0, 1, false, true, 3, 32, 2, 1));
        words.extend_from_slice(&enc_mimg(0x60, 0xF, 1, 3, 254, 2, 1));

        words.push(enc_vop2(0x03, 20, 256 + 20, 24));
        words.push(enc_vop2(0x03, 21, 256 + 21, 28));
        words.push(enc_vop2(0x03, 22, 256 + 25, 32));
        words.push(enc_vop2(0x03, 23, 256 + 29, 254));
        words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [20, 21, 22, 23]));
        words.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(
            &words_to_bytes(&words),
            &Rdna2TranslateOptions {
                stage: Rdna2StageOverride::Pixel,
                ..Rdna2TranslateOptions::default()
            },
        )
        .expect("CSM 2DArray shadow + image_get_lod fragment shader must translate");

        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("texture_depth_2d_array"), "WGSL:\n{}", out.wgsl);
        assert!(out.wgsl.contains("sampler_comparison"), "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("textureSampleCompareLevel("),
            "expected textureSampleCompareLevel:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("textureSampleCompare("),
            "expected textureSampleCompare:\n{}",
            out.wgsl
        );
        assert_eq!(
            out.wgsl.matches("textureGatherCompare(").count(),
            2,
            "expected two textureGatherCompare calls:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("floor(") && out.wgsl.contains("+ 0.5"),
            "expected D3D12/RDNA2 floor(slice + 0.5) rounding for Texture2DArray:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }
}
