//! Runtime 2-arm / bounded sampler dispatch (`inst_samp_dispatches`) for RDNA2 `MIMG` sampling.
//!
//! Mirrors `inst_tex_dispatches` for sampler `S#` descriptors selected across CFG arms
//! (`TableDescChoice` with 16-byte sampler alignment, `CbvIndexedHeapDescChoice`, or
//! `BoundedCbvIndexedHeapDesc`), keeping fragment implicit derivatives lossless via uniform
//! pre-branch `dpdx`/`dpdy` (`SampleLevel::Gradient`) and respecting WebGPU's 16-sampler
//! per-stage binding ceiling.

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    BinaryOperator, DerivativeAxis, DerivativeControl, Expression, GlobalVariable, Handle,
    MathFunction, Span, Statement, SwitchCase, SwitchValue, VectorSize,
};

use crate::binding_pack::WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE;
use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::ir_state::IrEmitter;
use super::isa_helpers::{MimgAddrLayout, ResourceKey, StorageDispatch, TexDim, mimg_addr_layout};
use super::origin_analysis_cbv2::Cbv2Pool;
use super::origin_lattice::{AnalysisCollector, SgprOrigin};
use super::types::CbvIndexedHeapSource;
use super::unresolved_reason::{UnresolvedReason, join_unresolved_reason};

/// Try to lower a 2-arm sampler `SgprOrigin` (`TableDescChoice` with 16-byte sampler alignment,
/// `CbvIndexedHeapDescChoice`, or 2-element `BoundedCbvIndexedHeapDesc`) into
/// `col.out.inst_samp_dispatches`. Returns `true` when handled.
pub(super) fn try_record_samp_choice_dispatch(
    samp_origin: SgprOrigin,
    inst_idx: usize,
    is_get_lod: bool,
    cbv2_pool: &Cbv2Pool,
    col: &mut AnalysisCollector,
) -> bool {
    if is_get_lod {
        return false;
    }
    match samp_origin {
        SgprOrigin::TableDescChoice {
            user_sgpr,
            offsets,
            def_insts,
        } if offsets[0] % 16 == 0 && offsets[1] % 16 == 0 => {
            let choice_id = col.alloc_two_way_choice(user_sgpr, offsets, def_insts);
            let keys = [
                ResourceKey::Table {
                    user_sgpr,
                    table_byte_offset: offsets[0],
                },
                ResourceKey::Table {
                    user_sgpr,
                    table_byte_offset: offsets[1],
                },
            ];
            col.out
                .inst_samp_dispatches
                .insert(inst_idx, StorageDispatch::TwoWayChoice { choice_id, keys });
            true
        }
        SgprOrigin::CbvIndexedHeapDescChoice {
            def_inst_idx,
            select_inst_idx,
            id,
        } => {
            let Some(ch) = cbv2_pool.heap_choice(id) else {
                return false;
            };
            let choice_id = col.alloc_c5_choice(select_inst_idx, def_inst_idx);
            let keys = [
                ch.arms[0].to_resource_key(true),
                ch.arms[1].to_resource_key(true),
            ];
            col.out
                .inst_samp_dispatches
                .insert(inst_idx, StorageDispatch::TwoWayChoice { choice_id, keys });
            true
        }
        SgprOrigin::BoundedCbvIndexedHeapDesc {
            def_inst_idx,
            load_inst_idx,
            idx_sgpr,
            cbv,
            base_byte_offset,
            max_elems: 2,
            shift,
            idx_shifted_by_2,
        } if shift < 32 => {
            col.direct_descriptor_defs.insert(def_inst_idx);
            let stride = 1u32 << shift;
            let choice_id = col.alloc_bounded_choice(load_inst_idx, idx_sgpr, idx_shifted_by_2);
            let mk = |k: u32| {
                ResourceKey::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
                    cbv,
                    byte_offset: base_byte_offset.saturating_add(k * 4),
                    shift: u32::from(shift),
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride,
                    index_offset: None,
                })
            };
            col.out.inst_samp_dispatches.insert(
                inst_idx,
                StorageDispatch::TwoWayChoice {
                    choice_id,
                    keys: [mk(0), mk(1)],
                },
            );
            true
        }
        _ => false,
    }
}

/// Maximum non-inline sampler bindings allowed before declining to expand a brand-new
/// multi-arm sampler dispatch that would introduce additional sampler slots.
const MAX_STAGE_SAMPLERS: usize = WEBGPU_D3D12_MAX_SAMPLERS_PER_STAGE;

/// Filter `inst_samp_dispatches` so expanding a 2-arm sampler choice never pushes a stage's
/// non-inline sampler count from `<= 16` to `> 16`.
///
/// Dispatches whose arm keys are already bound elsewhere in the stage (zero net new samplers —
/// actually *saving* the unresolved `RawSlot` binding!) are always kept. Inline samplers are
/// excluded from the cap because `binding_pack::sampler` losslessly compacts over-limit inline
/// samplers downstream.
pub(super) fn filter_samp_dispatches_for_limit(
    active: &[Rdna2Instruction],
    reachable_inst: &[bool],
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_dispatches: &mut BTreeMap<usize, StorageDispatch>,
    inst_samp_unresolved_reasons: &mut BTreeMap<usize, UnresolvedReason>,
) {
    if inst_samp_dispatches.is_empty() {
        return;
    }
    let mut used_non_inline: BTreeSet<ResourceKey> = BTreeSet::new();
    let mut dispatched_reachable: Vec<(usize, u8)> = Vec::new();
    for (inst_idx, inst) in active.iter().enumerate() {
        if !reachable_inst.get(inst_idx).copied().unwrap_or(false) {
            continue;
        }
        let Rdna2Detail::Mimg { op, ssamp, .. } = &inst.detail else {
            continue;
        };
        let Some(layout) = mimg_addr_layout(*op) else {
            continue;
        };
        if layout.is_get_lod || layout.is_load || layout.is_store {
            continue;
        }
        if inst_samp_dispatches.contains_key(&inst_idx) {
            dispatched_reachable.push((inst_idx, *ssamp));
        } else {
            let skey = inst_samp_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(*ssamp));
            if !matches!(skey, ResourceKey::InlineSampler(_)) {
                used_non_inline.insert(skey);
            }
        }
    }

    for (inst_idx, _ssamp) in dispatched_reachable {
        let Some(disp) = inst_samp_dispatches.get(&inst_idx) else {
            continue;
        };
        let arm_keys: &[ResourceKey] = match disp {
            StorageDispatch::TwoWayChoice { keys, .. } => keys.as_slice(),
            StorageDispatch::BoundedIndexed { keys, .. } => keys.as_slice(),
        };
        let new_non_inline = arm_keys
            .iter()
            .filter(|k| !matches!(k, ResourceKey::InlineSampler(_)) && !used_non_inline.contains(k))
            .collect::<BTreeSet<_>>()
            .len();
        if new_non_inline == 0 || used_non_inline.len() + new_non_inline <= MAX_STAGE_SAMPLERS {
            for &k in arm_keys {
                if !matches!(k, ResourceKey::InlineSampler(_)) {
                    used_non_inline.insert(k);
                }
            }
        } else {
            inst_samp_dispatches.remove(&inst_idx);
            inst_samp_unresolved_reasons.insert(inst_idx, UnresolvedReason::CfgJoinConflict);
        }
    }
}

/// Record sampler usage for one `MIMG` sample/gather instruction in `plan.rs`, supporting both
/// `inst_samp_dispatches` (`TwoWayChoice`) and single `inst_samp_keys` / `RawSlot` fallback.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_mimg_sampler_usage(
    inst_idx: usize,
    ssamp: u8,
    is_reachable: bool,
    is_compare: bool,
    tex_keys: &[ResourceKey],
    inst_samp_keys: &BTreeMap<usize, ResourceKey>,
    inst_samp_dispatches: &BTreeMap<usize, StorageDispatch>,
    inst_samp_unresolved_reasons: &BTreeMap<usize, UnresolvedReason>,
    samp_rsrc_set: &mut BTreeSet<ResourceKey>,
    dead_samp_rsrc_set: &mut BTreeSet<ResourceKey>,
    samp_unresolved_reasons: &mut BTreeMap<ResourceKey, UnresolvedReason>,
    samp_has_compare: &mut BTreeSet<ResourceKey>,
    samp_has_non_compare: &mut BTreeSet<ResourceKey>,
    compare_tex_samp_pairs: &mut BTreeSet<(ResourceKey, ResourceKey)>,
) {
    if let Some(StorageDispatch::TwoWayChoice { keys: skeys, .. }) =
        inst_samp_dispatches.get(&inst_idx)
    {
        for &skey in skeys {
            if is_reachable {
                samp_rsrc_set.insert(skey);
                if is_compare {
                    samp_has_compare.insert(skey);
                    for &tk in tex_keys {
                        compare_tex_samp_pairs.insert((tk, skey));
                    }
                } else {
                    samp_has_non_compare.insert(skey);
                }
            } else {
                dead_samp_rsrc_set.insert(skey);
            }
        }
        return;
    }

    let skey = inst_samp_keys
        .get(&inst_idx)
        .copied()
        .unwrap_or(ResourceKey::RawSlot(ssamp));
    if is_reachable {
        samp_rsrc_set.insert(skey);
        if skey.to_source().is_none()
            && let Some(&reason) = inst_samp_unresolved_reasons.get(&inst_idx)
        {
            samp_unresolved_reasons
                .entry(skey)
                .and_modify(|cur| *cur = join_unresolved_reason(*cur, reason))
                .or_insert(reason);
        }
        if is_compare {
            samp_has_compare.insert(skey);
            for &tk in tex_keys {
                compare_tex_samp_pairs.insert((tk, skey));
            }
        } else {
            samp_has_non_compare.insert(skey);
        }
    } else {
        dead_samp_rsrc_set.insert(skey);
    }
}

/// Apply canonical `samp_remap` to `inst_samp_dispatches` and collapse any identical-arm
/// dispatches back into single `inst_samp_keys`.
pub(super) fn canonicalize_and_collapse_samp_dispatches(
    samp_remap: &BTreeMap<ResourceKey, ResourceKey>,
    inst_samp_dispatches: &mut BTreeMap<usize, StorageDispatch>,
    inst_samp_keys: &mut BTreeMap<usize, ResourceKey>,
) {
    if !samp_remap.is_empty() {
        let map_s = |k: ResourceKey| samp_remap.get(&k).copied().unwrap_or(k);
        for disp in inst_samp_dispatches.values_mut() {
            match disp {
                StorageDispatch::TwoWayChoice { keys, .. } => {
                    keys[0] = map_s(keys[0]);
                    keys[1] = map_s(keys[1]);
                }
                StorageDispatch::BoundedIndexed { keys, .. } => {
                    for k in keys.iter_mut() {
                        *k = map_s(*k);
                    }
                }
            }
        }
    }
    let mut collapsed = Vec::new();
    for (&inst_idx, disp) in inst_samp_dispatches.iter() {
        match disp {
            StorageDispatch::TwoWayChoice { keys, .. } if keys[0] == keys[1] => {
                collapsed.push((inst_idx, keys[0]));
            }
            StorageDispatch::BoundedIndexed { keys, .. } => {
                if let Some(&first) = keys.first()
                    && keys.iter().all(|&k| k == first)
                {
                    collapsed.push((inst_idx, first));
                }
            }
            _ => {}
        }
    }
    for (inst_idx, single_key) in collapsed {
        inst_samp_dispatches.remove(&inst_idx);
        inst_samp_keys.insert(inst_idx, single_key);
    }
}

impl IrEmitter {
    /// Precompute uniform fragment `dpdx`/`dpdy` gradients before branching on a 2-way
    /// texture or sampler choice so `textureSampleGrad` preserves exact mip/anisotropic
    /// filtering under WebGPU's uniform-control-flow rule.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn maybe_precompute_sample_grad<F>(
        &mut self,
        layout: &MimgAddrLayout,
        tex_dim: TexDim,
        tex_is_depth: bool,
        u: Handle<Expression>,
        v: Handle<Expression>,
        coord_w: Option<Handle<Expression>>,
        load_addr_f32: &F,
    ) -> Option<(Handle<Expression>, Handle<Expression>)>
    where
        F: Fn(&mut Self, u8, u8) -> Handle<Expression>,
    {
        if !(self.stage == ShaderStage::Fragment
            && !self.in_nonuniform_cf()
            && !layout.is_gather4
            && layout.compare_off.is_none()
            && !layout.is_zero_lod
            && layout.lod_off.is_none()
            && layout.grad_off.is_none()
            && layout.offset_off.is_none()
            && !tex_is_depth)
        {
            return None;
        }
        let pre_coord = match tex_dim {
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
                size: if matches!(tex_dim, TexDim::D3 | TexDim::Cube | TexDim::CubeArray) {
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
    }

    /// Emit a single, 2-way texture, bounded N-way texture, 2-way sampler, or combined
    /// texture+sampler `image_sample*`/`image_gather4*` dispatch.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_dispatched_image_sample<F, G>(
        &mut self,
        layout: &MimgAddrLayout,
        is_compare: bool,
        two_way_tex: Option<(usize, [ResourceKey; 2])>,
        bounded_tex: Option<(usize, &[ResourceKey])>,
        single_tex: Option<(Handle<GlobalVariable>, TexDim, bool)>,
        two_way_samp: Option<(usize, [ResourceKey; 2])>,
        single_samp: Option<ResourceKey>,
        u: Handle<Expression>,
        v: Handle<Expression>,
        coord_w: Option<Handle<Expression>>,
        load_addr_f32: &F,
        emit_sample: &G,
    ) -> Handle<Expression>
    where
        F: Fn(&mut Self, u8, u8) -> Handle<Expression>,
        G: Fn(
            &mut Self,
            Handle<GlobalVariable>,
            TexDim,
            bool,
            ResourceKey,
            Option<(Handle<Expression>, Handle<Expression>)>,
        ) -> Handle<Expression>,
    {
        if let Some((t_cid, t_keys)) = bounded_tex {
            let resolved: Vec<(Handle<GlobalVariable>, TexDim, bool)> = t_keys
                .iter()
                .map(|&k| self.resolve_sample_tex(k, is_compare).unwrap())
                .collect();
            let pre_grad = resolved
                .first()
                .filter(|&&(_, d0, is_depth0)| {
                    !is_depth0 && resolved.iter().all(|&(_, d, dep)| d == d0 && !dep)
                })
                .and_then(|&(_, d0, _)| {
                    self.maybe_precompute_sample_grad(
                        layout, d0, false, u, v, coord_w, load_addr_f32,
                    )
                });
            return match two_way_samp {
                None => {
                    let skey = single_samp.unwrap();
                    self.emit_bounded_vec4_switch("_bndtex_samp_", t_cid, resolved.len(), |s, k| {
                        let (g, d, is_depth) = resolved[k];
                        emit_sample(s, g, d, is_depth, skey, pre_grad)
                    })
                }
                Some((s_cid, s_keys)) => {
                    self.emit_bounded_vec4_switch("_bndtex_samp_", t_cid, resolved.len(), |s, k| {
                        let (g, d, is_depth) = resolved[k];
                        s.emit_two_way_vec4_branch(
                            "_c5samp_",
                            s_cid,
                            |s2| emit_sample(s2, g, d, is_depth, s_keys[0], pre_grad),
                            |s2| emit_sample(s2, g, d, is_depth, s_keys[1], pre_grad),
                        )
                    })
                }
            };
        }
        match (two_way_tex, two_way_samp) {
            (None, None) => {
                let (tex_global, tex_dim, tex_is_depth) = single_tex.unwrap();
                let skey = single_samp.unwrap();
                emit_sample(self, tex_global, tex_dim, tex_is_depth, skey, None)
            }
            (Some((t_cid, t_keys)), None) => {
                let (g0, d0, is_depth0) = self.resolve_sample_tex(t_keys[0], is_compare).unwrap();
                let (g1, d1, is_depth1) = self.resolve_sample_tex(t_keys[1], is_compare).unwrap();
                let skey = single_samp.unwrap();
                let pre_grad = if d0 == d1 && !is_depth0 && !is_depth1 {
                    self.maybe_precompute_sample_grad(
                        layout, d0, false, u, v, coord_w, load_addr_f32,
                    )
                } else {
                    None
                };
                self.emit_two_way_vec4_branch(
                    "_c5tex_samp_",
                    t_cid,
                    |s| emit_sample(s, g0, d0, is_depth0, skey, pre_grad),
                    |s| emit_sample(s, g1, d1, is_depth1, skey, pre_grad),
                )
            }
            (None, Some((s_cid, s_keys))) => {
                let (g, d, is_depth) = single_tex.unwrap();
                let pre_grad = self.maybe_precompute_sample_grad(
                    layout, d, is_depth, u, v, coord_w, load_addr_f32,
                );
                self.emit_two_way_vec4_branch(
                    "_c5samp_",
                    s_cid,
                    |s| emit_sample(s, g, d, is_depth, s_keys[0], pre_grad),
                    |s| emit_sample(s, g, d, is_depth, s_keys[1], pre_grad),
                )
            }
            (Some((t_cid, t_keys)), Some((s_cid, s_keys))) => {
                let (g0, d0, is_depth0) = self.resolve_sample_tex(t_keys[0], is_compare).unwrap();
                let (g1, d1, is_depth1) = self.resolve_sample_tex(t_keys[1], is_compare).unwrap();
                let pre_grad = if d0 == d1 && !is_depth0 && !is_depth1 {
                    self.maybe_precompute_sample_grad(
                        layout, d0, false, u, v, coord_w, load_addr_f32,
                    )
                } else {
                    None
                };
                if t_cid == s_cid {
                    self.emit_two_way_vec4_branch(
                        "_c5tex_samp_",
                        t_cid,
                        |s| emit_sample(s, g0, d0, is_depth0, s_keys[0], pre_grad),
                        |s| emit_sample(s, g1, d1, is_depth1, s_keys[1], pre_grad),
                    )
                } else {
                    self.emit_two_way_vec4_branch(
                        "_c5tex_samp_",
                        t_cid,
                        |s| {
                            s.emit_two_way_vec4_branch(
                                "_c5samp_",
                                s_cid,
                                |s2| emit_sample(s2, g0, d0, is_depth0, s_keys[0], pre_grad),
                                |s2| emit_sample(s2, g0, d0, is_depth0, s_keys[1], pre_grad),
                            )
                        },
                        |s| {
                            s.emit_two_way_vec4_branch(
                                "_c5samp_",
                                s_cid,
                                |s2| emit_sample(s2, g1, d1, is_depth1, s_keys[0], pre_grad),
                                |s2| emit_sample(s2, g1, d1, is_depth1, s_keys[1], pre_grad),
                            )
                        },
                    )
                }
            }
        }
    }

    fn emit_two_way_vec4_branch(
        &mut self,
        prefix: &str,
        choice_id: usize,
        arm0: impl FnOnce(&mut Self) -> Handle<Expression>,
        arm1: impl FnOnce(&mut Self) -> Handle<Expression>,
    ) -> Handle<Expression> {
        let res_local = self.func.local_variables.append(
            naga::LocalVariable {
                name: Some(format!("{prefix}{}", self.cf_local_counter)),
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
            let v0 = arm0(s);
            s.store_local(res_local, v0);
        });
        let reject = self.lower_nested(|s| {
            let v1 = arm1(s);
            s.store_local(res_local, v1);
        });
        self.cf_nonuniform_return = prev_nonuniform_return;
        self.push_stmt(Statement::If {
            condition: cond,
            accept,
            reject,
        });
        self.load_local(res_local)
    }

    fn emit_bounded_vec4_switch(
        &mut self,
        prefix: &str,
        choice_id: usize,
        arm_count: usize,
        mut emit_arm: impl FnMut(&mut Self, usize) -> Handle<Expression>,
    ) -> Handle<Expression> {
        let res_local = self.func.local_variables.append(
            naga::LocalVariable {
                name: Some(format!("{prefix}{}", self.cf_local_counter)),
                ty: self.types.vec4_f32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        self.cf_local_counter += 1;
        let zero_f = self.lit_f32(0.0);
        let zero_vec = self.emit_expr(Expression::Splat {
            size: VectorSize::Quad,
            value: zero_f,
        });
        self.store_local(res_local, zero_vec);
        let sel_local = self.choice_sel_locals[choice_id];
        let selector = self.load_local(sel_local);
        let prev_nonuniform_return = self.cf_nonuniform_return;
        self.cf_nonuniform_return = true;
        let mut cases = Vec::with_capacity(arm_count + 1);
        for k in 0..arm_count {
            let body = self.lower_nested(|s| {
                let v = emit_arm(s, k);
                s.store_local(res_local, v);
            });
            cases.push(SwitchCase {
                value: SwitchValue::U32(k as u32),
                body,
                fall_through: false,
            });
        }
        cases.push(SwitchCase {
            value: SwitchValue::Default,
            body: naga::Block::new(),
            fall_through: false,
        });
        self.cf_nonuniform_return = prev_nonuniform_return;
        self.push_stmt(Statement::Switch { selector, cases });
        self.load_local(res_local)
    }
}
