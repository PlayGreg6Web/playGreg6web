
use naga::{
    BinaryOperator, Expression, Function, FunctionArgument, FunctionResult, GlobalVariable, Handle,
    ImageQuery, Literal, MathFunction, SampleLevel, Scalar, ScalarKind, Span, Statement,
    SwitchCase, SwitchValue, SwizzleComponent, Type, TypeInner, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2ExportTarget, mimg_addr_vgpr};

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{
    ResourceKey, StorageDispatch, TexDim, checked_sgpr_reg, checked_vgpr_reg,
    gather_component_from_dmask, mimg_addr_layout,
};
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
        let Some(layout) = mimg_addr_layout(op) else {
            return false;
        };
        if layout.is_get_lod {
            // WGSL has no textureQueryLod builtin; emit safe mip 0.0 fallback into dst VGPRs per dmask.
            let eff_mask = if dmask == 0 { 0xF } else { dmask };
            let comp_cnt = eff_mask.count_ones();
            let reg_cnt = if d16 { comp_cnt.div_ceil(2) } else { comp_cnt } as u8;
            if reg_cnt > 0 {
                let zero = self.lit_f32(0.0);
                for dst_offset in 0..reg_cnt {
                    self.store_vgpr_offset_f32(vdata, dst_offset, zero);
                }
            }
            return true;
        }
        let inst_dim = if layout.is_store || layout.is_load {
            TexDim::from_storage_mimg_dim(dim)
        } else {
            TexDim::from_mimg_dim(dim)
        };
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
            if self.stage == ShaderStage::Vertex {
                return false;
            }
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
            let Some(&(uav_tex_global, tex_dim)) = self.storage_tex_globals.get(&first_key) else {
                return false;
            };
            let (ix, iy, a16_z_or_arr) = if a16 {
                let (x, y, z, _) = self.unpack_mimg_a16_int_coords(
                    dim,
                    layout.uv_off,
                    layout.lod_off.is_some(),
                    nsize,
                    vaddr,
                    nsa_vaddrs,
                );
                (x, y, z)
            } else {
                let ux = load_addr_f32(self, layout.uv_off, 0);
                let uy = load_addr_f32(self, layout.uv_off, 1);
                (
                    self.bitcast_f32_to_i32(ux),
                    self.bitcast_f32_to_i32(uy),
                    None,
                )
            };
            let mut cached_d2: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut cached_d2_arr: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut cached_d3: Option<(Handle<Expression>, Option<Handle<Expression>>)> = None;
            let mut coords_for_dim =
                |emitter: &mut Self,
                 target_dim: TexDim|
                 -> (Handle<Expression>, Option<Handle<Expression>>) {
                    match target_dim {
                        TexDim::D3 => *cached_d3.get_or_insert_with(|| {
                            let iz = if let Some(z) = a16_z_or_arr {
                                z
                            } else if !a16 && inst_dim == TexDim::D3 {
                                let uz = load_addr_f32(emitter, layout.uv_off, 2);
                                emitter.bitcast_f32_to_i32(uz)
                            } else {
                                emitter.lit_i32(0)
                            };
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
                                let arr = if let Some(z) = a16_z_or_arr {
                                    z
                                } else if !a16 && inst_dim == TexDim::D2Array {
                                    let s = load_addr_f32(emitter, layout.uv_off, 2);
                                    emitter.bitcast_f32_to_i32(s)
                                } else {
                                    emitter.lit_i32(0)
                                };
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
            let (coord, array_index) = coords_for_dim(self, tex_dim);

            let mut src_offset = 0u8;
            let mut comps = Vec::with_capacity(4);
            let mut cached_d16_pair: Option<(u8, Handle<Expression>)> = None;
            for ch in 0..4u32 {
                if (eff_mask & (1 << ch)) != 0 {
                    if d16 {
                        let reg_off = src_offset / 2;
                        let lane = u32::from(src_offset % 2);
                        if checked_vgpr_reg(vdata, reg_off).is_some() {
                            let pair = match cached_d16_pair {
                                Some((cached_off, pair)) if cached_off == reg_off => pair,
                                _ => {
                                    let raw_f = self.load_vgpr_offset_f32(vdata, reg_off);
                                    let raw_u = self.bitcast_f32_to_u32(raw_f);
                                    let unpacked = self.emit_expr(Expression::Math {
                                        fun: MathFunction::Unpack2x16float,
                                        arg: raw_u,
                                        arg1: None,
                                        arg2: None,
                                        arg3: None,
                                    });
                                    cached_d16_pair = Some((reg_off, unpacked));
                                    unpacked
                                }
                            };
                            comps.push(self.emit_expr(Expression::AccessIndex {
                                base: pair,
                                index: lane,
                            }));
                        } else {
                            comps.push(self.lit_f32(0.0));
                        }
                    } else {
                        comps.push(self.load_vgpr_offset_f32(vdata, src_offset));
                    }
                    src_offset = src_offset.saturating_add(1);
                } else {
                    comps.push(self.lit_f32(if ch == 3 { 1.0 } else { 0.0 }));
                }
            }
            let val = self.emit_expr(Expression::Compose {
                ty: self.types.vec4_f32_ty,
                components: comps,
            });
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
                let (g0, dim0) = self.storage_tex_globals[&keys[0]];
                let (g1, dim1) = self.storage_tex_globals[&keys[1]];
                let (coord0, arr0) = coords_for_dim(self, dim0);
                let (coord1, arr1) = coords_for_dim(self, dim1);
                let img0 = self.raw_expr(Expression::GlobalVariable(g0));
                let img1 = self.raw_expr(Expression::GlobalVariable(g1));
                let mut accept = naga::Block::new();
                accept.push(
                    Statement::ImageStore {
                        image: img0,
                        coordinate: coord0,
                        array_index: arr0,
                        value: val,
                    },
                    Span::UNDEFINED,
                );
                let mut reject = naga::Block::new();
                reject.push(
                    Statement::ImageStore {
                        image: img1,
                        coordinate: coord1,
                        array_index: arr1,
                        value: val,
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
                let selector = self.load_local(sel_local);
                let mut cases = Vec::with_capacity(len + 1);
                for k in 0..len {
                    let key = match &self.inst_storage_tex_dispatches[&inst_idx] {
                        StorageDispatch::BoundedIndexed { keys, .. } => keys[k],
                        _ => unreachable!(),
                    };
                    let mut case_body = naga::Block::new();
                    if let Some(&(g, arm_dim)) = self.storage_tex_globals.get(&key) {
                        let (arm_coord, arm_arr) = coords_for_dim(self, arm_dim);
                        let img = self.raw_expr(Expression::GlobalVariable(g));
                        case_body.push(
                            Statement::ImageStore {
                                image: img,
                                coordinate: arm_coord,
                                array_index: arm_arr,
                                value: val,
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

        let key = self
            .inst_tex_keys
            .get(&inst_idx)
            .copied()
            .unwrap_or(ResourceKey::RawSlot(srsrc));
        let Some(&(tex_global, tex_dim, tex_is_depth)) = self.tex_globals.get(&key) else {
            return false;
        };
        let image = self.raw_expr(Expression::GlobalVariable(tex_global));
        let extra_grad_shift = if layout.grad_off.is_some() && inst_dim.has_3d_grad() {
            2u8
        } else {
            0u8
        };
        let lod_shift = extra_grad_shift.saturating_add(inst_dim.extra_coord_vgprs());

        let sampled = if layout.is_load {
            // image_load / image_load_mip: coordinate is vec2<i32> (2D/2DArray) or
            // vec3<i32> (3D), array_index is Some(i32) iff D2Array, and level is Some(i32).
            let (ix, iy, a16_z_or_arr, a16_level) = if a16 {
                let (x, y, z, lvl) = self.unpack_mimg_a16_int_coords(
                    dim,
                    layout.uv_off,
                    layout.lod_off.is_some(),
                    nsize,
                    vaddr,
                    nsa_vaddrs,
                );
                (x, y, z, Some(lvl))
            } else {
                let ux = load_addr_f32(self, layout.uv_off, 0);
                let uy = load_addr_f32(self, layout.uv_off, 1);
                (
                    self.bitcast_f32_to_i32(ux),
                    self.bitcast_f32_to_i32(uy),
                    None,
                    None,
                )
            };
            let (coord, array_index) = match tex_dim {
                TexDim::D3 => {
                    let iz = if let Some(z) = a16_z_or_arr {
                        z
                    } else if !a16 && inst_dim == TexDim::D3 {
                        let uz = load_addr_f32(self, layout.uv_off, 2);
                        self.bitcast_f32_to_i32(uz)
                    } else {
                        self.lit_i32(0)
                    };
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_i32_ty,
                            components: vec![ix, iy, iz],
                        }),
                        None,
                    )
                }
                TexDim::D2Array | TexDim::Cube | TexDim::CubeArray => {
                    let arr = if let Some(z) = a16_z_or_arr {
                        z
                    } else if !a16 && inst_dim == TexDim::D2Array {
                        let s = load_addr_f32(self, layout.uv_off, 2);
                        self.bitcast_f32_to_i32(s)
                    } else {
                        self.lit_i32(0)
                    };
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
            let level = if let Some(lvl) = a16_level {
                Some(lvl)
            } else if let Some(lod_off) = layout.lod_off {
                let ml = load_addr_f32(self, lod_off, lod_shift);
                Some(self.bitcast_f32_to_i32(ml))
            } else {
                Some(self.lit_i32(0))
            };
            let loaded = self.emit_expr(Expression::ImageLoad {
                image,
                coordinate: coord,
                array_index,
                sample: None,
                level,
            });
            if tex_is_depth {
                self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: loaded,
                })
            } else {
                loaded
            }
        } else {
            // image_sample* / image_gather4* across 2D, 2D-Array, Cube, Cube-Array, and 3D
            let skey = self
                .inst_samp_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(ssamp));
            let Some(&(samp_global, samp_is_cmp)) = self.samp_globals.get(&skey) else {
                return false;
            };
            let sampler = self.raw_expr(Expression::GlobalVariable(samp_global));
            // For 3D / Cube / CubeArray `image_sample_d*`, GFX10.3 packs 6 gradient VGPRs
            // (dudx,dvdx,dwdx,dudy,dvdy,dwdy) instead of 4 before coords, shifting `uv_off` by +2.
            let uv_base = layout.uv_off.checked_add(extra_grad_shift);
            let u = match uv_base {
                Some(base) => load_addr_f32(self, base, 0),
                None => self.lit_f32(0.0),
            };
            let v = match uv_base {
                Some(base) => load_addr_f32(self, base, 1),
                None => self.lit_f32(0.0),
            };
            let (mut coord, array_index) = match tex_dim {
                TexDim::D3 | TexDim::Cube => {
                    let w = if matches!(inst_dim, TexDim::D3 | TexDim::Cube | TexDim::CubeArray) {
                        match uv_base {
                            Some(base) => load_addr_f32(self, base, 2),
                            None => self.lit_f32(0.0),
                        }
                    } else {
                        self.lit_f32(0.0)
                    };
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_f32_ty,
                            components: vec![u, v, w],
                        }),
                        None,
                    )
                }
                TexDim::CubeArray => {
                    let w = if matches!(inst_dim, TexDim::D3 | TexDim::Cube | TexDim::CubeArray) {
                        match uv_base {
                            Some(base) => load_addr_f32(self, base, 2),
                            None => self.lit_f32(0.0),
                        }
                    } else {
                        self.lit_f32(0.0)
                    };
                    let arr = if inst_dim == TexDim::CubeArray {
                        let s = match uv_base {
                            Some(base) => load_addr_f32(self, base, 3),
                            None => self.lit_f32(0.0),
                        };
                        self.emit_expr(Expression::As {
                            expr: s,
                            kind: ScalarKind::Sint,
                            convert: Some(4),
                        })
                    } else {
                        self.lit_i32(0)
                    };
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_f32_ty,
                            components: vec![u, v, w],
                        }),
                        Some(arr),
                    )
                }
                TexDim::D2Array => {
                    let arr = if matches!(inst_dim, TexDim::D2Array | TexDim::D3 | TexDim::Cube) {
                        let s = match uv_base {
                            Some(base) => load_addr_f32(self, base, 2),
                            None => self.lit_f32(0.0),
                        };
                        self.emit_expr(Expression::As {
                            expr: s,
                            kind: ScalarKind::Sint,
                            convert: Some(4),
                        })
                    } else {
                        self.lit_i32(0)
                    };
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![u, v],
                        }),
                        Some(arr),
                    )
                }
                TexDim::D2 => (
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec2_f32_ty,
                        components: vec![u, v],
                    }),
                    None,
                ),
            };

            // Apply GFX10.3 packed 6-bit signed texel offsets (`_o` variants) via texel-space UV shift
            // (`coord + vecN<f32>(dx, dy[, dz]) / max(vecN<f32>(textureDimensions(tex)), 1.0)`),
            // which handles both constant and dynamic VGPR offsets cleanly under baseline WGSL.
            if let Some(off_idx) = layout.offset_off
                && tex_dim.supports_texel_offset()
            {
                let raw_off_f = load_addr_f32(self, off_idx, 0);
                let raw_off_u = self.bitcast_f32_to_u32(raw_off_f);
                let sh26 = self.lit_u32(26);
                let sh18 = self.lit_u32(18);
                let dx_l = self.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh26);
                let dx_i = self.bitcast_u32_to_i32(dx_l);
                let dx_s = self.emit_bin(BinaryOperator::ShiftRight, dx_i, sh26);
                let dx_f = self.emit_expr(Expression::As {
                    expr: dx_s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let dy_l = self.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh18);
                let dy_i = self.bitcast_u32_to_i32(dy_l);
                let dy_s = self.emit_bin(BinaryOperator::ShiftRight, dy_i, sh26);
                let dy_f = self.emit_expr(Expression::As {
                    expr: dy_s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let dims_u = self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::Size { level: None },
                });
                let dims_f = self.emit_expr(Expression::As {
                    expr: dims_u,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                });
                let one = self.lit_f32(1.0);
                let (off_vec, one_vec) = if tex_dim == TexDim::D3 {
                    let sh10 = self.lit_u32(10);
                    let dz_l = self.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, sh10);
                    let dz_i = self.bitcast_u32_to_i32(dz_l);
                    let dz_s = self.emit_bin(BinaryOperator::ShiftRight, dz_i, sh26);
                    let dz_f = self.emit_expr(Expression::As {
                        expr: dz_s,
                        kind: ScalarKind::Float,
                        convert: Some(4),
                    });
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_f32_ty,
                            components: vec![dx_f, dy_f, dz_f],
                        }),
                        self.emit_expr(Expression::Splat {
                            size: VectorSize::Tri,
                            value: one,
                        }),
                    )
                } else {
                    (
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![dx_f, dy_f],
                        }),
                        self.emit_expr(Expression::Splat {
                            size: VectorSize::Bi,
                            value: one,
                        }),
                    )
                };
                let safe_dims = self.emit_expr(Expression::Math {
                    fun: MathFunction::Max,
                    arg: dims_f,
                    arg1: Some(one_vec),
                    arg2: None,
                    arg3: None,
                });
                let uv_delta = self.emit_bin(BinaryOperator::Divide, off_vec, safe_dims);
                coord = self.emit_bin(BinaryOperator::Add, coord, uv_delta);
            }

            let allow_implicit_deriv = self.stage == ShaderStage::Fragment && !self.in_nonuniform_cf();
            let hw_depth_compare = layout.compare_off.is_some() && tex_is_depth && samp_is_cmp;

            if layout.is_gather4 {
                let gather_comp = gather_component_from_dmask(dmask);
                if hw_depth_compare {
                    // Hardware depth comparison gather: `textureGatherCompare` -> vec4<f32>.
                    let z_ref = load_addr_f32(self, layout.compare_off.unwrap_or(0), 0);
                    self.emit_expr(Expression::ImageSample {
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
                } else if tex_dim.supports_gather() {
                    // Regular `textureGather(component, tex, sampler, ...)` -> vec4<f32>.
                    let gathered = self.emit_expr(Expression::ImageSample {
                        image,
                        sampler,
                        gather: Some(gather_comp),
                        coordinate: coord,
                        array_index,
                        offset: None,
                        level: SampleLevel::Zero,
                        depth_ref: None,
                        clamp_to_edge: false,
                    });
                    if let Some(cmp_off) = layout.compare_off {
                        // Mixed-use texture/sampler fallback: compare all 4 gathered depth taps against z_ref.
                        let z_ref = load_addr_f32(self, cmp_off, 0);
                        let one = self.lit_f32(1.0);
                        let zero = self.lit_f32(0.0);
                        let mut cmp_comps = Vec::with_capacity(4);
                        for ch in 0..4u32 {
                            let tap = self.emit_expr(Expression::AccessIndex {
                                base: gathered,
                                index: ch,
                            });
                            let passed = self.emit_bin(BinaryOperator::LessEqual, z_ref, tap);
                            let res = self.emit_select(passed, one, zero);
                            cmp_comps.push(res);
                        }
                        self.emit_expr(Expression::Compose {
                            ty: self.types.vec4_f32_ty,
                            components: cmp_comps,
                        })
                    } else {
                        gathered
                    }
                } else {
                    // WGSL has no `textureGather` on `texture_3d`; fall back to `textureSampleLevel(..., 0.0)`
                    // and splat the selected component (or compare result) across 4 lanes.
                    let zero_lod = self.lit_f32(0.0);
                    let raw_sample = self.emit_expr(Expression::ImageSample {
                        image,
                        sampler,
                        gather: None,
                        coordinate: coord,
                        array_index: None,
                        offset: None,
                        level: SampleLevel::Exact(zero_lod),
                        depth_ref: None,
                        clamp_to_edge: false,
                    });
                    let ch_idx = match gather_comp {
                        SwizzleComponent::X => 0,
                        SwizzleComponent::Y => 1,
                        SwizzleComponent::Z => 2,
                        SwizzleComponent::W => 3,
                    };
                    let val = self.emit_expr(Expression::AccessIndex {
                        base: raw_sample,
                        index: ch_idx,
                    });
                    let lane_val = if let Some(cmp_off) = layout.compare_off {
                        let z_ref = load_addr_f32(self, cmp_off, 0);
                        let passed = self.emit_bin(BinaryOperator::LessEqual, z_ref, val);
                        let one = self.lit_f32(1.0);
                        let zero = self.lit_f32(0.0);
                        self.emit_select(passed, one, zero)
                    } else {
                        val
                    };
                    self.emit_expr(Expression::Splat {
                        size: VectorSize::Quad,
                        value: lane_val,
                    })
                }
            } else if hw_depth_compare {
                // Hardware shadow PCF on `texture_depth_*` + `sampler_comparison`:
                // WGSL allows `textureSampleCompare` (`Auto`, fragment uniform CF) or
                // `textureSampleCompareLevel` (`Zero`, all stages & non-uniform CF; no arbitrary lod/grad/bias).
                let z_ref = load_addr_f32(self, layout.compare_off.unwrap_or(0), 0);
                let cmp_level = if layout.is_zero_lod
                    || layout.lod_off.is_some()
                    || layout.grad_off.is_some()
                    || !allow_implicit_deriv
                {
                    SampleLevel::Zero
                } else {
                    SampleLevel::Auto
                };
                let cmp_f = self.emit_expr(Expression::ImageSample {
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
                self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: cmp_f,
                })
            } else {
                // Regular sampled texture (`2d`, `2d_array`, `3d`, `cube`, `cube_array`):
                // WGSL only permits implicit-derivative `textureSample` / `textureSampleBias`
                // in Fragment shaders within uniform control flow; Vertex, Compute, and non-uniform
                // Fragment branches must use explicit `textureSampleLevel` or `textureSampleGrad`.
                let level = if layout.is_zero_lod {
                    SampleLevel::Exact(self.lit_f32(0.0))
                } else if let Some(lod_off) = layout.lod_off {
                    let lod = load_addr_f32(self, lod_off, lod_shift);
                    SampleLevel::Exact(lod)
                } else if let Some(grad_off) = layout.grad_off {
                    let dy_base = if inst_dim.has_3d_grad() { 3u8 } else { 2u8 };
                    if tex_dim.has_3d_grad() {
                        let dudx = load_addr_f32(self, grad_off, 0);
                        let dvdx = load_addr_f32(self, grad_off, 1);
                        let dwdx = if inst_dim.has_3d_grad() {
                            load_addr_f32(self, grad_off, 2)
                        } else {
                            self.lit_f32(0.0)
                        };
                        let dudy = load_addr_f32(self, grad_off, dy_base);
                        let dvdy = load_addr_f32(self, grad_off, dy_base.saturating_add(1));
                        let dwdy = if inst_dim.has_3d_grad() {
                            load_addr_f32(self, grad_off, dy_base.saturating_add(2))
                        } else {
                            self.lit_f32(0.0)
                        };
                        let x = self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_f32_ty,
                            components: vec![dudx, dvdx, dwdx],
                        });
                        let y = self.emit_expr(Expression::Compose {
                            ty: self.types.vec3_f32_ty,
                            components: vec![dudy, dvdy, dwdy],
                        });
                        SampleLevel::Gradient { x, y }
                    } else {
                        let dudx = load_addr_f32(self, grad_off, 0);
                        let dvdx = load_addr_f32(self, grad_off, 1);
                        let dudy = load_addr_f32(self, grad_off, dy_base);
                        let dvdy = load_addr_f32(self, grad_off, dy_base.saturating_add(1));
                        let x = self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![dudx, dvdx],
                        });
                        let y = self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![dudy, dvdy],
                        });
                        SampleLevel::Gradient { x, y }
                    }
                } else if let Some(bias_off) = layout.bias_off {
                    if allow_implicit_deriv {
                        let raw_bias = load_addr_f32(self, bias_off, 0);
                        // WGSL requires `textureSampleBias` bias within [-16.0, 15.99].
                        let bias_lo = self.lit_f32(-16.0);
                        let bias_hi = self.lit_f32(15.99);
                        let clamped_bias = self.emit_expr(Expression::Math {
                            fun: MathFunction::Clamp,
                            arg: raw_bias,
                            arg1: Some(bias_lo),
                            arg2: Some(bias_hi),
                            arg3: None,
                        });
                        SampleLevel::Bias(clamped_bias)
                    } else {
                        SampleLevel::Exact(self.lit_f32(0.0))
                    }
                } else if allow_implicit_deriv {
                    SampleLevel::Auto
                } else {
                    SampleLevel::Exact(self.lit_f32(0.0))
                };

                let raw_sample = self.emit_expr(Expression::ImageSample {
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
                    let z_ref = load_addr_f32(self, cmp_off, 0);
                    let depth_val = self.emit_expr(Expression::AccessIndex {
                        base: raw_sample,
                        index: 0,
                    });
                    let passed = self.emit_expr(Expression::Binary {
                        op: BinaryOperator::LessEqual,
                        left: z_ref,
                        right: depth_val,
                    });
                    let one = self.lit_f32(1.0);
                    let zero = self.lit_f32(0.0);
                    let cmp_f = self.emit_expr(Expression::Select {
                        condition: passed,
                        accept: one,
                        reject: zero,
                    });
                    self.emit_expr(Expression::Splat {
                        size: VectorSize::Quad,
                        value: cmp_f,
                    })
                } else {
                    raw_sample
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

    pub(super) fn mesh_record_base_and_ok(
        &mut self,
        layout: MeshOutputLayout,
        ms_global: Handle<GlobalVariable>,
    ) -> (Handle<Expression>, Handle<Expression>) {
        let wg_id = self.raw_expr(Expression::FunctionArgument(1));
        let group_x = self.emit_expr(Expression::AccessIndex {
            base: wg_id,
            index: 0,
        });
        let record_words = self.lit_u32(layout.group_record_words());
        let rec = self.emit_bin(BinaryOperator::Multiply, group_x, record_words);
        let rec_end = self.emit_bin(BinaryOperator::Add, rec, record_words);
        let buf_ptr = self.raw_expr(Expression::GlobalVariable(ms_global));
        let buf_len = self.emit_expr(Expression::ArrayLength(buf_ptr));
        let rec_ok = self.emit_bin(BinaryOperator::LessEqual, rec_end, buf_len);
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
                    let attr_idx = u32::from(n % MAX_INTER_STAGE_LOCATIONS);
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
                    let (prim_idx, cond) =
                        self.mesh_lane_write_guard(layout.max_primitives, rec_ok);
                    let accept = self.lower_nested(|s| {
                        let buf_ptr = s.raw_expr(Expression::GlobalVariable(ms_global));
                        let idx_base = s.lit_u32(layout.index_base_words());
                        let c3 = s.lit_u32(3);
                        let poff = s.emit_bin(BinaryOperator::Multiply, prim_idx, c3);
                        let base_plus = s.emit_bin(BinaryOperator::Add, rec, idx_base);
                        let pbase = s.emit_bin(BinaryOperator::Add, base_plus, poff);
                        let mask10 = s.lit_u32(0x3FF);
                        let sh10 = s.lit_u32(10);
                        let sh20 = s.lit_u32(20);
                        let i0 = s.emit_bin(BinaryOperator::And, prim_word, mask10);
                        let t1 = s.emit_bin(BinaryOperator::ShiftRight, prim_word, sh10);
                        let i1 = s.emit_bin(BinaryOperator::And, t1, mask10);
                        let t2 = s.emit_bin(BinaryOperator::ShiftRight, prim_word, sh20);
                        let i2 = s.emit_bin(BinaryOperator::And, t2, mask10);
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
                let Some(out_local) = self.ps_out_local else {
                    return false;
                };
                let Some(member_idx) = self.ps_depth_member_index else {
                    return false;
                };
                let depth_val = if (en & 1) != 0 {
                    if compr {
                        let vf = self.load_vgpr_f32(vsrc[0]);
                        let vu = self.bitcast_f32_to_u32(vf);
                        let pair = self.emit_expr(Expression::Math {
                            fun: MathFunction::Unpack2x16float,
                            arg: vu,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        self.emit_expr(Expression::AccessIndex {
                            base: pair,
                            index: 0,
                        })
                    } else {
                        self.load_vgpr_f32(vsrc[0])
                    }
                } else {
                    self.lit_f32(0.0)
                };
                let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                let field_ptr = self.emit_expr(Expression::AccessIndex {
                    base: base_ptr,
                    index: member_idx,
                });
                self.func.body.push(
                    Statement::Store {
                        pointer: field_ptr,
                        value: depth_val,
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
