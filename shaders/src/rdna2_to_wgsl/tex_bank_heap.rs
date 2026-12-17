//! Standard WebGPU 1.0 lowering for non-cubemap `lane_indexed_resource_heap` and
//! `lane_indexed_sampler_heap` bindings via adaptive `K`-slot Texture/Sampler Banks + `u32` LUTs.
//!
//! Covers `"2d"`, `"2d-array"`, `"depth-2d-array"`, `"cube-array"`, `"sampler"`, and `"comparison-sampler"`:
//! - Declares one LUT (`var<storage, read> array<u32>`, or `var<uniform> array<vec4<u32>, N>` when
//!   storage-buffer slots are exhausted, `{"tex_bank_lut": "<kind>"}`) mapping dynamic descriptor-heap
//!   slot index -> bank slot `0..K-1` (or `0xFFFFFFFFu` unmapped).
//! - Declares `K` individual WebGPU 1.0 texture/sampler globals (`{"tex_bank_slot": {"kind", "slot"}}`)
//!   with adaptive `K` capped so total per-stage sampled textures `<= 128` and samplers `<= 16`.
//! - Captures the dynamic descriptor-heap slot index at suppressed `s_load_dwordx8` (T#) and
//!   `s_load_dwordx4` (S#) fetches into function-local `u32` variables.
//! - Delegates switch dispatch to compact module-level helper functions (`tex_bank_helpers.rs`).

use std::collections::{BTreeMap, BTreeSet};

use naga::{
    AddressSpace, BinaryOperator, DerivativeAxis, DerivativeControl, Expression, Function,
    GlobalVariable, Handle, ImageClass, ImageDimension, ImageQuery, LocalVariable, MathFunction,
    MemoryDecorations, ResourceBinding, ScalarKind, Span, TypeInner, VectorSize,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::reflect::TexBankKind;

use super::ir_state::{IrEmitter, insert_type};
use super::isa_helpers::{
    ProgramPlan, ResourceKey, StorageDispatch, TexDim, checked_vgpr_reg, mimg_addr_layout,
};
use super::origin_lattice::decode_inline_u32_src;
use super::tex_bank_helpers::{
    classify_index_chain_tex_for_bank, collect_live_tex_and_samp_sets, compute_cfg_reachable,
    compute_lut_budgets, count_live_non_banked_slots, emit_bank_lut_global,
};
use super::types::{WgslBindingInfo, WgslBindingSource};

/// Maximum sampled textures allowed per shader stage after bank expansion
/// (matches Dawn D3D12's `maxSampledTexturesPerShaderStage = 48` adapter limit).
const MAX_STAGE_SAMPLED_TEXTURES: usize = 48;

/// Maximum samplers allowed per shader stage after bank expansion (WebGPU / Dawn `maxSamplersPerShaderStage`).
const MAX_STAGE_SAMPLERS: usize = 16;

/// Maximum storage buffers allowed per shader stage (Dawn D3D12 `maxStorageBuffersPerShaderStage = 16`).
/// Each active bank adds one read-only storage LUT buffer.
const MAX_STAGE_STORAGE_BUFFERS: usize = 16;

/// Allocated bank LUT + `K` individual slot globals for one [`TexBankKind`].
#[derive(Debug, Clone)]
pub(super) struct BankSlotSet {
    pub(super) lut_global: Handle<GlobalVariable>,
    pub(super) lut_ubo_elems: Option<u32>,
    pub(super) slot_globals: Vec<Handle<GlobalVariable>>,
}

/// Operation lowered inside a compact WGSL bank-dispatch helper function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum BankOp {
    SampleLevel,
    SampleGrad,
    Gather(u8),
    SampleCompareAuto,
    SampleCompareLevel,
    GatherCompare,
    Load,
    Dims,
}

#[inline]
pub(super) const fn tex_dim_ord(dim: TexDim) -> u8 {
    match dim {
        TexDim::D2 => 0,
        TexDim::D2Array => 1,
        TexDim::D3 => 2,
        TexDim::Cube => 3,
        TexDim::CubeArray => 4,
    }
}

/// Deduplication key for lazily emitted WGSL bank-dispatch helper functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum TexBankHelperKey {
    TexOnly {
        bank: TexBankKind,
        op: BankOp,
    },
    SampOnly {
        tex_dim_ord: u8,
        tex_is_depth: bool,
        samp_bank: TexBankKind,
        op: BankOp,
    },
    Both {
        tex_bank: TexBankKind,
        samp_bank: TexBankKind,
        op: BankOp,
    },
}

/// Stage-level lowering state for standard WebGPU 1.0 Texture/Sampler Banks.
#[derive(Debug, Clone)]
pub(super) struct TexBankHeapPlan {
    pub(super) tex_key_banks: BTreeMap<ResourceKey, (Option<TexBankKind>, Option<TexBankKind>)>,
    pub(super) samp_key_banks: BTreeMap<ResourceKey, (Option<TexBankKind>, Option<TexBankKind>)>,
    pub(super) banks: BTreeMap<TexBankKind, BankSlotSet>,
    pub(super) tsharp_slot_locals: BTreeMap<u8, Handle<LocalVariable>>,
    pub(super) ssharp_slot_locals: BTreeMap<u8, Handle<LocalVariable>>,
    pub(super) tsharp_shift: u32,
    pub(super) tsharp_stride: u32,
    pub(super) ssharp_shift: u32,
    pub(super) ssharp_stride: u32,
    pub(super) helpers: BTreeMap<TexBankHelperKey, Handle<Function>>,
}

impl TexBankHeapPlan {
    #[inline]
    pub(super) fn primary_tex_bank(&self, key: ResourceKey) -> Option<TexBankKind> {
        self.tex_key_banks
            .get(&key)
            .and_then(|&(norm, cmp)| norm.or(cmp))
    }

    #[inline]
    pub(super) fn is_banked_sampler(&self, key: ResourceKey) -> bool {
        self.samp_key_banks.contains_key(&key)
    }
}

#[inline]
fn is_lane_indexed_tex_key(key: ResourceKey) -> bool {
    matches!(
        key,
        ResourceKey::LaneIndexedResourceHeap(_)
            | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { .. }
    )
}

#[inline]
fn is_lane_indexed_samp_key(key: ResourceKey) -> bool {
    matches!(
        key,
        ResourceKey::LaneIndexedSamplerHeap(_)
            | ResourceKey::LaneIndexedSamplerHeapWithCbvOffset { .. }
    )
}

#[inline]
fn tex_key_shift_stride(key: ResourceKey) -> (u32, u32) {
    match key {
        ResourceKey::LaneIndexedResourceHeap(h)
        | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { heap: h, .. } => {
            if h.shift == 0 && h.stride == 0 {
                (5, 32)
            } else {
                (u32::from(h.shift), h.stride)
            }
        }
        _ => (5, 32),
    }
}

#[inline]
fn samp_key_shift_stride(key: ResourceKey) -> (u32, u32) {
    match key {
        ResourceKey::LaneIndexedSamplerHeap(h)
        | ResourceKey::LaneIndexedSamplerHeapWithCbvOffset { heap: h, .. } => {
            if h.shift == 0 && h.stride == 0 {
                (4, 16)
            } else {
                (u32::from(h.shift), h.stride)
            }
        }
        _ => (4, 16),
    }
}

fn dispatch_contains_key(dispatches: &BTreeMap<usize, StorageDispatch>, key: ResourceKey) -> bool {
    dispatches.values().any(|d| match d {
        StorageDispatch::TwoWayChoice { keys, .. } => keys.contains(&key),
        StorageDispatch::BoundedIndexed { keys, .. } => keys.contains(&key),
    })
}

fn classify_tex_key(
    plan: &ProgramPlan,
    key: ResourceKey,
) -> Option<(Option<TexBankKind>, Option<TexBankKind>)> {
    if !is_lane_indexed_tex_key(key)
        || plan.tex_int_types.contains_key(&key)
        || dispatch_contains_key(&plan.inst_tex_dispatches, key)
    {
        return None;
    }
    let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
    let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
    let has_cmp_split =
        !is_depth && plan.tex_compare_split.contains(&key) && raw_dim.supports_depth();
    match raw_dim {
        TexDim::D2 if !is_depth && !has_cmp_split => Some((Some(TexBankKind::Tex2d), None)),
        TexDim::D2Array => {
            if is_depth {
                Some((
                    Some(TexBankKind::Depth2dArray),
                    Some(TexBankKind::Depth2dArray),
                ))
            } else if has_cmp_split {
                Some((
                    Some(TexBankKind::Tex2dArray),
                    Some(TexBankKind::Depth2dArray),
                ))
            } else {
                Some((Some(TexBankKind::Tex2dArray), None))
            }
        }
        TexDim::CubeArray if !is_depth && !has_cmp_split => {
            Some((Some(TexBankKind::CubeArray), None))
        }
        _ => None,
    }
}

fn classify_samp_key(
    plan: &ProgramPlan,
    key: ResourceKey,
) -> Option<(Option<TexBankKind>, Option<TexBankKind>)> {
    if !is_lane_indexed_samp_key(key) || dispatch_contains_key(&plan.inst_samp_dispatches, key) {
        return None;
    }
    let is_cmp = plan.samp_is_comparison.contains(&key);
    let has_cmp_split = !is_cmp && plan.samp_compare_split.contains(&key);
    if is_cmp {
        Some((
            Some(TexBankKind::ComparisonSampler),
            Some(TexBankKind::ComparisonSampler),
        ))
    } else if has_cmp_split {
        Some((
            Some(TexBankKind::Sampler),
            Some(TexBankKind::ComparisonSampler),
        ))
    } else {
        Some((Some(TexBankKind::Sampler), None))
    }
}

/// Ensures dynamic `soffset` SGPRs used by suppressed T# (`s_load_dwordx8`) and S#
/// (`s_load_dwordx4`) descriptor fetches have materialized SGPR locals before `IrEmitter::new`.
pub(super) fn reserve_sgprs(plan: &mut ProgramPlan, active: &[Rdna2Instruction]) {
    let has_lane_tex = plan
        .tex_slots
        .iter()
        .any(|&k| classify_tex_key(plan, k).is_some());
    let has_ic_tex = plan.tex_slots.iter().any(|&k| {
        matches!(k, ResourceKey::IndexChain(_)) && !dispatch_contains_key(&plan.inst_tex_dispatches, k)
    });
    let has_tex = has_lane_tex || has_ic_tex;
    let has_samp = plan
        .samp_slots
        .iter()
        .any(|&k| classify_samp_key(plan, k).is_some());
    if !has_tex && !has_samp {
        return;
    }
    for (idx, inst) in active.iter().enumerate() {
        if !plan.vsharp_fetch_insts.contains(&idx) {
            continue;
        }
        if let Rdna2Detail::Smem { op, soffset, .. } = inst.detail
            && ((has_tex && op == 0x03) || (has_samp && op == 0x02))
        {
            if soffset <= 105 {
                plan.sgprs.insert(soffset);
            } else if soffset == 124 {
                plan.needs_m0 = true;
            }
        }
    }
}

/// Choose adaptive bank sizes `K` for `requested` banks without exceeding `avail` total slots.
pub(super) fn allocate_adaptive_k(
    requested: &[TexBankKind],
    avail: usize,
) -> BTreeMap<TexBankKind, usize> {
    let mut out = BTreeMap::new();
    if requested.is_empty() || avail == 0 {
        return out;
    }
    let active: Vec<TexBankKind> = requested.iter().copied().take(avail).collect();
    let mut sizes: Vec<usize> = active
        .iter()
        .map(|k| k.default_k().min(k.max_k()).min(avail))
        .collect();
    let mut total: usize = sizes.iter().sum();
    while total > avail {
        let mut best_idx = None;
        let mut best_sz = 1usize;
        for (i, &sz) in sizes.iter().enumerate() {
            if sz > best_sz {
                best_sz = sz;
                best_idx = Some(i);
            }
        }
        let Some(idx) = best_idx else { break };
        sizes[idx] -= 1;
        total -= 1;
    }
    for (k, sz) in active.into_iter().zip(sizes) {
        if sz >= 1 {
            out.insert(k, sz);
        }
    }
    out
}

/// Initializes `emitter.tex_bank_heap` with LUT + adaptive `K`-slot bindings and per-T#/S# locals.
pub(super) fn init(emitter: &mut IrEmitter, plan: &ProgramPlan, active: &[Rdna2Instruction]) {
    let reachable = compute_cfg_reachable(active);
    let live = collect_live_tex_and_samp_sets(plan, active, &reachable);
    let mut cand_tex = BTreeMap::new();
    let mut req_tex_kinds = BTreeSet::new();
    let (mut tsharp_shift, mut tsharp_stride) = (5u32, 32u32);
    for &key in &plan.tex_slots {
        if !live.tex.contains(&key) {
            continue;
        }
        if let Some((norm, cmp)) = classify_tex_key(plan, key) {
            if cand_tex.is_empty() {
                (tsharp_shift, tsharp_stride) = tex_key_shift_stride(key);
            }
            req_tex_kinds.extend(norm.into_iter().chain(cmp));
            cand_tex.insert(key, (norm, cmp));
        }
    }
    // Route eligible `IndexChain` textures through GPU-side TexBank when the stage uses standard
    // 32-byte resource-heap T# addressing (`byte_off >> 5` or `byte_off / 32`).
    let std_tsharp_32 = (tsharp_shift == 5 && (tsharp_stride == 0 || tsharp_stride == 32))
        || (tsharp_shift == 0 && tsharp_stride == 32);
    if std_tsharp_32 {
        let lane_tex_kinds = req_tex_kinds.clone();
        let total_ic_tex = plan
            .tex_slots
            .iter()
            .filter(|&&k| live.tex.contains(&k) && matches!(k, ResourceKey::IndexChain(_)))
            .count();
        let live_total_tex = plan.tex_slots.iter().filter(|k| live.tex.contains(k)).count();
        for &key in &plan.tex_slots {
            if !live.tex.contains(&key)
                || cand_tex.contains_key(&key)
                || dispatch_contains_key(&plan.inst_tex_dispatches, key)
            {
                continue;
            }
            if let Some((norm, cmp)) = classify_index_chain_tex_for_bank(
                plan,
                active,
                &reachable,
                key,
                &lane_tex_kinds,
                total_ic_tex,
                live_total_tex,
            ) {
                req_tex_kinds.extend(norm.into_iter().chain(cmp));
                cand_tex.insert(key, (norm, cmp));
            }
        }
    }

    let mut cand_samp = BTreeMap::new();
    let mut req_samp_kinds = BTreeSet::new();
    let (mut ssharp_shift, mut ssharp_stride) = (4u32, 16u32);
    for &key in &plan.samp_slots {
        if !live.samp.contains(&key) {
            continue;
        }
        if let Some((norm, cmp)) = classify_samp_key(plan, key) {
            if cand_samp.is_empty() {
                (ssharp_shift, ssharp_stride) = samp_key_shift_stride(key);
            }
            req_samp_kinds.extend(norm.into_iter().chain(cmp));
            cand_samp.insert(key, (norm, cmp));
        }
    }
    if cand_tex.is_empty() && cand_samp.is_empty() {
        return;
    }

    let (existing_tex, existing_samp) =
        count_live_non_banked_slots(plan, &live, &cand_tex, &cand_samp);
    let (avail_storage_luts, avail_ubo_luts) =
        compute_lut_budgets(&emitter.emitted_bindings, MAX_STAGE_STORAGE_BUFFERS);
    let avail_luts = avail_storage_luts.saturating_add(avail_ubo_luts);
    if avail_luts == 0 {
        return;
    }

    let req_tex_vec: Vec<_> = req_tex_kinds.into_iter().take(avail_luts).collect();
    let giant_compute = emitter.stage == ShaderStage::Compute && active.len() >= 10_000;
    // Giant (>= 10k-op) compute shaders keep texture banks compact (K<=4) without co-banked samplers.
    let mut k_map = allocate_adaptive_k(
        &req_tex_vec,
        MAX_STAGE_SAMPLED_TEXTURES.saturating_sub(existing_tex),
    );
    if giant_compute {
        k_map.values_mut().for_each(|v| *v = (*v).min(4));
    }
    let rem_luts = avail_luts.saturating_sub(k_map.len());
    let req_samp_vec: Vec<_> = if (giant_compute && !req_tex_vec.is_empty()) || rem_luts == 0 {
        Vec::new()
    } else {
        req_samp_kinds.into_iter().take(rem_luts).collect()
    };
    k_map.extend(allocate_adaptive_k(
        &req_samp_vec,
        MAX_STAGE_SAMPLERS.saturating_sub(existing_samp),
    ));

    let tex_key_banks: BTreeMap<_, _> = cand_tex
        .into_iter()
        .filter(|(_, (n, c))| {
            n.is_none_or(|k| k_map.contains_key(&k)) && c.is_none_or(|k| k_map.contains_key(&k))
        })
        .collect();
    let samp_key_banks: BTreeMap<_, _> = cand_samp
        .into_iter()
        .filter(|(_, (n, c))| {
            n.is_none_or(|k| k_map.contains_key(&k)) && c.is_none_or(|k| k_map.contains_key(&k))
        })
        .collect();
    if tex_key_banks.is_empty() && samp_key_banks.is_empty() {
        return;
    }

    let mut used_g0: BTreeSet<u32> = emitter
        .emitted_bindings
        .iter()
        .filter(|b| b.group == 0)
        .map(|b| b.binding)
        .collect();
    let mut next_g0 = if emitter.stage == ShaderStage::Fragment { 128u32 } else { 0u32 };
    let mut alloc_g0 = || -> u32 {
        while used_g0.contains(&next_g0) {
            next_g0 = next_g0.saturating_add(1);
        }
        let b = next_g0;
        used_g0.insert(b);
        next_g0 = next_g0.saturating_add(1);
        b
    };

    let mut rem_storage_luts = avail_storage_luts;
    let mut banks = BTreeMap::new();
    for (&kind, &k_slots) in &k_map {
        let used = tex_key_banks
            .values()
            .chain(samp_key_banks.values())
            .any(|&(n, c)| n == Some(kind) || c == Some(kind));
        if !used {
            continue;
        }
        let lut_binding = alloc_g0();
        let use_ubo = if rem_storage_luts > 0 {
            rem_storage_luts -= 1;
            false
        } else {
            true
        };
        let (lut_global, lut_ubo_elems) = emit_bank_lut_global(emitter, kind, lut_binding, use_ubo);

        let sampled_f32 = ImageClass::Sampled { kind: ScalarKind::Float, multi: false };
        let (slot_ty_inner, wgsl_kind, view_dim, sample_ty) = match kind {
            TexBankKind::Tex2d => (
                TypeInner::Image { dim: ImageDimension::D2, arrayed: false, class: sampled_f32 },
                "texture_2d", Some("2d"), None,
            ),
            TexBankKind::Tex2dArray => (
                TypeInner::Image { dim: ImageDimension::D2, arrayed: true, class: sampled_f32 },
                "texture_2d_array", Some("2d-array"), None,
            ),
            TexBankKind::Depth2dArray => (
                TypeInner::Image { dim: ImageDimension::D2, arrayed: true, class: ImageClass::Depth { multi: false } },
                "texture_depth_2d_array", Some("2d-array"), Some("depth"),
            ),
            TexBankKind::CubeArray => (
                TypeInner::Image { dim: ImageDimension::Cube, arrayed: true, class: sampled_f32 },
                "texture_cube_array", Some("cube-array"), None,
            ),
            TexBankKind::Sampler => (TypeInner::Sampler { comparison: false }, "sampler", None, None),
            TexBankKind::ComparisonSampler => (TypeInner::Sampler { comparison: true }, "sampler_comparison", None, None),
        };
        let slot_ty = insert_type(&mut emitter.module, None, slot_ty_inner);

        let mut slot_globals = Vec::with_capacity(k_slots);
        let prefix = kind.slot_prefix();
        for s in 0..k_slots {
            let slot_binding = alloc_g0();
            let slot_name = format!("{prefix}{s}");
            let g = emitter.module.global_variables.append(
                GlobalVariable {
                    name: Some(slot_name.clone()),
                    space: AddressSpace::Handle,
                    binding: Some(ResourceBinding {
                        group: 0,
                        binding: slot_binding,
                    }),
                    ty: slot_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            emitter.emitted_bindings.push(WgslBindingInfo {
                group: 0,
                binding: slot_binding,
                kind: wgsl_kind,
                name: slot_name,
                view_dimension: view_dim,
                storage_format: None,
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::TexBankSlot {
                    kind,
                    slot: s as u32,
                }),
                unresolved_reason: None,
                sample_type: sample_ty,
            });
            slot_globals.push(g);
        }
        banks.insert(
            kind,
            BankSlotSet {
                lut_global,
                lut_ubo_elems,
                slot_globals,
            },
        );
    }

    let mut t_srsrcs = BTreeSet::new();
    let mut s_ssamps = BTreeSet::new();
    for (idx, inst) in active.iter().enumerate() {
        match inst.detail {
            Rdna2Detail::Smem { op: 0x03, sdata, .. }
                if !tex_key_banks.is_empty() && plan.vsharp_fetch_insts.contains(&idx) =>
            {
                t_srsrcs.insert(sdata / 4);
            }
            Rdna2Detail::Smem { op: 0x02, sdata, .. }
                if !samp_key_banks.is_empty() && plan.vsharp_fetch_insts.contains(&idx) =>
            {
                s_ssamps.insert(sdata / 4);
            }
            Rdna2Detail::Mimg { srsrc, ssamp, .. } => {
                if plan
                    .inst_tex_keys
                    .get(&idx)
                    .is_some_and(|k| tex_key_banks.contains_key(k))
                {
                    t_srsrcs.insert(srsrc);
                }
                if plan
                    .inst_samp_keys
                    .get(&idx)
                    .is_some_and(|k| samp_key_banks.contains_key(k))
                {
                    s_ssamps.insert(ssamp);
                }
            }
            _ => {}
        }
    }

    let invalid_slot = emitter.lit_u32(u32::MAX);
    let mut tsharp_slot_locals = BTreeMap::new();
    for srsrc in t_srsrcs {
        let local = emitter.func.local_variables.append(
            LocalVariable {
                name: Some(format!("pg6_tb_tslot_{srsrc}")),
                ty: emitter.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        emitter.store_local(local, invalid_slot);
        tsharp_slot_locals.insert(srsrc, local);
    }
    let mut ssharp_slot_locals = BTreeMap::new();
    for ssamp in s_ssamps {
        let local = emitter.func.local_variables.append(
            LocalVariable {
                name: Some(format!("pg6_tb_sslot_{ssamp}")),
                ty: emitter.types.u32_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        emitter.store_local(local, invalid_slot);
        ssharp_slot_locals.insert(ssamp, local);
    }

    emitter.tex_bank_heap = Some(TexBankHeapPlan {
        tex_key_banks,
        samp_key_banks,
        banks,
        tsharp_slot_locals,
        ssharp_slot_locals,
        tsharp_shift,
        tsharp_stride,
        ssharp_shift,
        ssharp_stride,
        helpers: BTreeMap::new(),
    });
}

impl IrEmitter {
    /// Captures the dynamic descriptor-heap slot index from suppressed `s_load_dwordx8` (T#)
    /// and `s_load_dwordx4` (S#) fetches into function-local `u32` slot variables.
    pub(super) fn record_tex_bank_desc_fetch(
        &mut self,
        inst_idx: usize,
        op: u8,
        sdata: u8,
        soffset: u8,
        byte_offset: i32,
    ) {
        if !matches!(op, 0x02 | 0x03) || !self.vsharp_fetch_insts.contains(&inst_idx) {
            return;
        }
        let Some((slot_local, shift, stride)) = self.tex_bank_heap.as_ref().and_then(|p| {
            if op == 0x03 {
                p.tsharp_slot_locals
                    .get(&(sdata / 4))
                    .copied()
                    .map(|l| (l, p.tsharp_shift, p.tsharp_stride))
            } else {
                p.ssharp_slot_locals
                    .get(&(sdata / 4))
                    .copied()
                    .map(|l| (l, p.ssharp_shift, p.ssharp_stride))
            }
        }) else {
            return;
        };

        let dyn_off = if soffset <= 105 {
            Some(self.load_sgpr_u32(soffset))
        } else if soffset == 124 {
            Some(self.load_m0())
        } else {
            None
        };
        let imm_u = byte_offset as u32;
        let byte_off_expr = match dyn_off {
            Some(base) if imm_u == 0 => base,
            Some(base) => {
                let imm = self.lit_u32(imm_u);
                self.emit_bin(BinaryOperator::Add, base, imm)
            }
            None => {
                let base_u = decode_inline_u32_src(u16::from(soffset), None).unwrap_or(0) as u32;
                self.lit_u32(base_u.wrapping_add(imm_u))
            }
        };
        let slot_expr = if stride != 0 && stride != (1u32.checked_shl(shift).unwrap_or(0)) {
            let div = self.lit_u32(stride);
            self.emit_bin(BinaryOperator::Divide, byte_off_expr, div)
        } else if shift > 0 && shift < 32 {
            let sh = self.lit_u32(shift);
            self.emit_bin(BinaryOperator::ShiftRight, byte_off_expr, sh)
        } else {
            byte_off_expr
        };
        self.store_local(slot_local, slot_expr);
    }

    pub(super) fn load_tsharp_slot(&mut self, srsrc: u8) -> Handle<Expression> {
        let local = self
            .tex_bank_heap
            .as_ref()
            .and_then(|p| p.tsharp_slot_locals.get(&srsrc).copied());
        match local {
            Some(l) => self.load_local(l),
            None => self.lit_u32(u32::MAX),
        }
    }

    pub(super) fn load_ssharp_slot(&mut self, ssamp: u8) -> Handle<Expression> {
        let local = self
            .tex_bank_heap
            .as_ref()
            .and_then(|p| p.ssharp_slot_locals.get(&ssamp).copied());
        match local {
            Some(l) => self.load_local(l),
            None => self.lit_u32(u32::MAX),
        }
    }

    /// Lowers MIMG instructions targeting a banked texture and/or banked sampler.
    /// Returns `None` for all non-banked MIMG ops so `translate_mimg` handles them untouched.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_translate_tex_bank_heap_mimg(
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
    ) -> Option<bool> {
        let plan = self.tex_bank_heap.as_ref()?;
        let tkey = self
            .inst_tex_keys
            .get(&inst_idx)
            .copied()
            .unwrap_or(ResourceKey::RawSlot(srsrc));
        let skey = self
            .inst_samp_keys
            .get(&inst_idx)
            .copied()
            .unwrap_or(ResourceKey::RawSlot(ssamp));
        let tex_banks = plan.tex_key_banks.get(&tkey).copied();
        let samp_banks = plan.samp_key_banks.get(&skey).copied();

        // Intercept `image_get_resinfo` (`op == 0x0E`) on banked textures (including when
        // origin analysis did not attach `inst_tex_keys` for `0x0E` and `srsrc` is tracked).
        if op == 0x0E {
            let bank = tex_banks.and_then(|(n, c)| n.or(c)).or_else(|| {
                if !plan.tsharp_slot_locals.contains_key(&srsrc) {
                    return None;
                }
                let want = TexDim::from_mimg_dim(dim);
                let mut matched = None;
                let mut count = 0usize;
                for &(n, c) in plan.tex_key_banks.values() {
                    if let Some(b) = n.or(c) {
                        let bdim = match b {
                            TexBankKind::Tex2d => TexDim::D2,
                            TexBankKind::CubeArray => TexDim::CubeArray,
                            _ => TexDim::D2Array,
                        };
                        if bdim == want {
                            matched = Some(b);
                            count += 1;
                        }
                    }
                }
                if count == 1 { matched } else { None }
            })?;
            let eff_mask = match dmask & 0xF {
                0 => return Some(true),
                m => m,
            };
            let mip_u = match checked_vgpr_reg(vaddr, 0) {
                Some(r) => self.load_vgpr_offset_u32(r, 0),
                None => self.lit_u32(0),
            };
            let dims = self.emit_tex_bank_dims(bank, srsrc, mip_u)?;
            let mut slot = 0u8;
            for ch in 0..4u32 {
                if (eff_mask & (1 << ch)) != 0 {
                    let comp = self.emit_expr(Expression::AccessIndex {
                        base: dims,
                        index: ch,
                    });
                    if let Some(dst_reg) = checked_vgpr_reg(vdata, slot) {
                        self.store_vgpr_u32(dst_reg, comp);
                    }
                    slot = slot.saturating_add(1);
                }
            }
            return Some(true);
        }

        let layout = mimg_addr_layout(op)?;
        if layout.is_store || layout.is_atomic || layout.is_get_lod {
            return None;
        }
        if tex_banks.is_none() && (layout.is_load || samp_banks.is_none()) {
            return None;
        }
        if self.inst_tex_dispatches.contains_key(&inst_idx)
            || (!layout.is_load && self.inst_samp_dispatches.contains_key(&inst_idx))
        {
            return None;
        }

        let eff_mask = match dmask & 0xF {
            0 if layout.is_gather4 => 0x1,
            0 => return Some(true),
            m => m,
        };
        let addr_vgpr = |slot_idx: u8| -> Option<u8> {
            let s = usize::from(slot_idx);
            if nsize > 0 && s > 0 && s <= usize::from(nsize) && s <= nsa_vaddrs.len() {
                Some(nsa_vaddrs[s - 1])
            } else {
                checked_vgpr_reg(vaddr, slot_idx)
            }
        };
        let load_addr_f32 = |emitter: &mut Self, base: u8, delta: u8| -> Handle<Expression> {
            match base.checked_add(delta).and_then(&addr_vgpr) {
                Some(r) => emitter.load_vgpr_f32(r),
                None => emitter.lit_f32(0.0),
            }
        };

        // Case A: `image_load` / `image_load_mip` on a banked texture.
        if layout.is_load {
            let bank = tex_banks?.0.or(tex_banks?.1)?;
            if bank == TexBankKind::CubeArray {
                return None;
            }
            let is_array = matches!(bank, TexBankKind::Tex2dArray | TexBankKind::Depth2dArray);
            let is_depth = bank == TexBankKind::Depth2dArray;
            let (ix, iy, z_or_arr, level_val) = self.unpack_mimg_int_coords(
                dim,
                layout.uv_off,
                layout.lod_off.is_some(),
                a16,
                nsize,
                vaddr,
                nsa_vaddrs,
            );
            let xy = self.emit_expr(Expression::Compose {
                ty: self.types.vec2_i32_ty,
                components: vec![ix, iy],
            });
            let slot = self.load_tsharp_slot(srsrc);
            let f = self.get_or_build_tex_only_helper(bank, BankOp::Load)?;
            let mut args = vec![slot, xy];
            if is_array {
                args.push(z_or_arr.unwrap_or_else(|| self.lit_i32(0)));
            }
            args.push(level_val);
            let loaded = self.call_tex_bank_helper(f, args);
            let mut res = if is_depth {
                self.emit_expr(Expression::Splat {
                    size: VectorSize::Quad,
                    value: loaded,
                })
            } else {
                loaded
            };
            if let Some(&(orig_g, _, _)) = self.tex_globals.get(&tkey)
                && let Some(&swiz) = self.tex_swizzles.get(&orig_g)
            {
                res = self.apply_vec4_swizzle(res, ScalarKind::Float, swiz);
            }
            self.write_mimg_vec4_output(res, eff_mask, d16, vdata);
            return Some(true);
        }

        // Case B: `image_sample*` / `image_gather4*`.
        let is_compare = layout.compare_off.is_some();
        let (tex_bank, normal_tex) = if let Some((norm_b, cmp_b)) = tex_banks {
            let chosen = if is_compare { cmp_b.or(norm_b)? } else { norm_b.or(cmp_b)? };
            (Some(chosen), None)
        } else {
            let entry = self.resolve_sample_tex(tkey, is_compare)?;
            if self.int_tex_globals.contains(&entry.0) {
                return None;
            }
            (None, Some(entry))
        };
        let tex_dim = match tex_bank {
            Some(TexBankKind::Tex2d) => TexDim::D2,
            Some(TexBankKind::Tex2dArray | TexBankKind::Depth2dArray) => TexDim::D2Array,
            Some(TexBankKind::CubeArray) => TexDim::CubeArray,
            None => normal_tex.unwrap().1,
            _ => return None,
        };
        let tex_is_depth = match tex_bank {
            Some(TexBankKind::Depth2dArray) => true,
            Some(_) => false,
            None => normal_tex.unwrap().2,
        };

        let want_cmp_samp = is_compare && tex_is_depth;
        let (samp_bank, normal_samp) = if let Some((norm_sb, cmp_sb)) = samp_banks {
            let chosen = if want_cmp_samp {
                cmp_sb.or(norm_sb)?
            } else {
                norm_sb.or(cmp_sb)?
            };
            (Some(chosen), None)
        } else {
            (None, Some(self.resolve_sample_sampler(skey, want_cmp_samp)?))
        };
        let samp_is_cmp = match samp_bank {
            Some(TexBankKind::ComparisonSampler) => true,
            Some(_) => false,
            None => normal_samp.unwrap().1,
        };
        let hw_depth_compare = is_compare && tex_is_depth && samp_is_cmp;
        if tex_bank.is_none() && tex_is_depth && !hw_depth_compare {
            return None;
        }

        // Unpack float coordinates `(u, v, coord_w, explicit_lod)`.
        let raw_dim = dim & 0x7;
        let inst_has_1d_grad = matches!(raw_dim, 0 | 4);
        let inst_has_3d_grad = raw_dim == 2;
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
            let load_uv = |em: &mut Self, delta: u8| match uv_base {
                Some(base) => load_addr_f32(em, base, delta),
                None => em.lit_f32(0.0),
            };
            let has_lod = layout.lod_off.is_some();
            match raw_dim {
                0 => (load_uv(self, 0), self.lit_f32(0.0), None, has_lod.then(|| load_uv(self, 1))),
                4 => (
                    load_uv(self, 0),
                    self.lit_f32(0.0),
                    Some(load_uv(self, 1)),
                    has_lod.then(|| load_uv(self, 2)),
                ),
                1 | 6 => (load_uv(self, 0), load_uv(self, 1), None, has_lod.then(|| load_uv(self, 2))),
                _ => (
                    load_uv(self, 0),
                    load_uv(self, 1),
                    Some(load_uv(self, 2)),
                    has_lod.then(|| load_uv(self, 3)),
                ),
            }
        };

        let mut cube_face_u = None;
        let (mut coord, array_index) = match tex_dim {
            TexDim::D3 => {
                let w = coord_w.unwrap_or_else(|| self.lit_f32(0.0));
                (
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec3_f32_ty,
                        components: vec![u, v, w],
                    }),
                    None,
                )
            }
            TexDim::Cube => {
                let w = coord_w.unwrap_or_else(|| self.lit_f32(0.0));
                let (face_u, _) = self.emit_rdna2_cube_face_and_slice(w);
                cube_face_u = Some(face_u);
                (self.reconstruct_rdna2_cube_dir(u, v, face_u), None)
            }
            TexDim::CubeArray => {
                let w = coord_w.unwrap_or_else(|| self.lit_f32(0.0));
                let (face_u, slice_i) = self.emit_rdna2_cube_face_and_slice(w);
                cube_face_u = Some(face_u);
                (self.reconstruct_rdna2_cube_dir(u, v, face_u), Some(slice_i))
            }
            TexDim::D2Array => {
                let arr = if let Some(s) = coord_w {
                    let half = self.lit_f32(0.5);
                    let sb = self.emit_bin(BinaryOperator::Add, s, half);
                    let sf = self.emit_expr(Expression::Math {
                        fun: MathFunction::Floor,
                        arg: sb,
                        arg1: None,
                        arg2: None,
                        arg3: None,
                    });
                    let lo = self.lit_f32(0.0);
                    let hi = self.lit_f32(16_777_215.0);
                    let sc = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: sf,
                        arg1: Some(lo),
                        arg2: Some(hi),
                        arg3: None,
                    });
                    self.emit_expr(Expression::As {
                        expr: sc,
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

        // Apply GFX10.3 packed 6-bit signed texel offsets (`_o` variants).
        if let Some(off_idx) = layout.offset_off
            && tex_dim.supports_texel_offset()
        {
            let raw_off_f = load_addr_f32(self, off_idx, 0);
            let raw_off_u = self.bitcast_f32_to_u32(raw_off_f);
            let sh26 = self.lit_u32(26);
            let sh18 = self.lit_u32(18);
            let decode_off = |em: &mut Self, shl: Handle<Expression>| {
                let l = em.emit_bin(BinaryOperator::ShiftLeft, raw_off_u, shl);
                let i = em.bitcast_u32_to_i32(l);
                let s = em.emit_bin(BinaryOperator::ShiftRight, i, sh26);
                em.emit_expr(Expression::As {
                    expr: s,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                })
            };
            let dx_f = decode_off(self, sh26);
            let dy_f = decode_off(self, sh18);
            let dims_f = if let Some(tb) = tex_bank {
                let zero_u = self.lit_u32(0);
                let dims4 = self.emit_tex_bank_dims(tb, srsrc, zero_u)?;
                let dw = self.emit_expr(Expression::AccessIndex { base: dims4, index: 0 });
                let dh = self.emit_expr(Expression::AccessIndex { base: dims4, index: 1 });
                let vec2_u32_ty = self.get_or_insert_vec2_u32_ty();
                let d2 = self.emit_expr(Expression::Compose {
                    ty: vec2_u32_ty,
                    components: vec![dw, dh],
                });
                self.emit_expr(Expression::As {
                    expr: d2,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                })
            } else {
                let image = self.raw_expr(Expression::GlobalVariable(normal_tex.unwrap().0));
                let du = self.emit_expr(Expression::ImageQuery {
                    image,
                    query: ImageQuery::Size { level: None },
                });
                self.emit_expr(Expression::As {
                    expr: du,
                    kind: ScalarKind::Float,
                    convert: Some(4),
                })
            };
            let one = self.lit_f32(1.0);
            let (off_vec, one_vec) = if tex_dim == TexDim::D3 {
                let sh10 = self.lit_u32(10);
                let dz_f = decode_off(self, sh10);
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

        // Non-compare ops on banked `Depth2dArray`: lower via `Dims` + `Load` (sampler-free).
        if tex_bank == Some(TexBankKind::Depth2dArray) && !hw_depth_compare {
            let mip_i = match explicit_lod {
                Some(lod) if layout.lod_off.is_some() && !layout.is_zero_lod => {
                    let lo = self.lit_f32(0.0);
                    let hi = self.lit_f32(16.0);
                    let cl = self.emit_expr(Expression::Math {
                        fun: MathFunction::Clamp,
                        arg: lod,
                        arg1: Some(lo),
                        arg2: Some(hi),
                        arg3: None,
                    });
                    self.emit_expr(Expression::As {
                        expr: cl,
                        kind: ScalarKind::Sint,
                        convert: Some(4),
                    })
                }
                _ => self.lit_i32(0),
            };
            let mip_u = self.emit_expr(Expression::As {
                expr: mip_i,
                kind: ScalarKind::Uint,
                convert: Some(4),
            });
            let dims4 = self.emit_tex_bank_dims(TexBankKind::Depth2dArray, srsrc, mip_u)?;
            let dw = self.emit_expr(Expression::AccessIndex { base: dims4, index: 0 });
            let dh = self.emit_expr(Expression::AccessIndex { base: dims4, index: 1 });
            let vec2_u32_ty = self.get_or_insert_vec2_u32_ty();
            let d2 = self.emit_expr(Expression::Compose {
                ty: vec2_u32_ty,
                components: vec![dw, dh],
            });
            let d2_f = self.emit_expr(Expression::As {
                expr: d2,
                kind: ScalarKind::Float,
                convert: Some(4),
            });
            let zero_f = self.lit_f32(0.0);
            let one_f = self.lit_f32(1.0);
            let z2 = self.emit_expr(Expression::Splat { size: VectorSize::Bi, value: zero_f });
            let o2 = self.emit_expr(Expression::Splat { size: VectorSize::Bi, value: one_f });
            let max_xy = self.emit_bin(BinaryOperator::Subtract, d2_f, o2);
            let safe_max = self.emit_expr(Expression::Math {
                fun: MathFunction::Max,
                arg: max_xy,
                arg1: Some(z2),
                arg2: None,
                arg3: None,
            });
            let scaled = self.emit_bin(BinaryOperator::Multiply, coord, d2_f);
            let floored = self.emit_expr(Expression::Math {
                fun: MathFunction::Floor,
                arg: scaled,
                arg1: None,
                arg2: None,
                arg3: None,
            });
            let clamped = self.emit_expr(Expression::Math {
                fun: MathFunction::Clamp,
                arg: floored,
                arg1: Some(z2),
                arg2: Some(safe_max),
                arg3: None,
            });
            let xy = self.emit_expr(Expression::As {
                expr: clamped,
                kind: ScalarKind::Sint,
                convert: Some(4),
            });
            let slot = self.load_tsharp_slot(srsrc);
            let layer = array_index.unwrap_or_else(|| self.lit_i32(0));
            let load_fn = self.get_or_build_tex_only_helper(TexBankKind::Depth2dArray, BankOp::Load)?;
            let depth_val = self.call_tex_bank_helper(load_fn, vec![slot, xy, layer, mip_i]);
            let val = if let Some(cmp_off) = layout.compare_off {
                let z_ref = load_addr_f32(self, cmp_off, 0);
                let passed = self.emit_bin(BinaryOperator::LessEqual, depth_val, z_ref);
                self.emit_select(passed, one_f, zero_f)
            } else {
                depth_val
            };
            let res = self.emit_expr(Expression::Splat {
                size: VectorSize::Quad,
                value: val,
            });
            self.write_mimg_vec4_output(res, if layout.is_gather4 { 0xF } else { eff_mask }, d16, vdata);
            return Some(true);
        }

        // Choose `(BankOp, extra_args)` using hardware `dpdx`/`dpdy` -> `SampleGrad` in Fragment.
        let allow_implicit_deriv = self.stage == ShaderStage::Fragment;
        let (bank_op, extra_args, returns_scalar_f32) = if layout.is_gather4 {
            if hw_depth_compare {
                (BankOp::GatherCompare, vec![load_addr_f32(self, layout.compare_off.unwrap_or(0), 0)], false)
            } else {
                if !tex_dim.supports_gather() {
                    return None;
                }
                (BankOp::Gather(gather_comp_index(dmask)), Vec::new(), false)
            }
        } else if hw_depth_compare {
            let z_ref = load_addr_f32(self, layout.compare_off.unwrap_or(0), 0);
            let cmp_op = if layout.is_zero_lod || layout.lod_off.is_some() || layout.grad_off.is_some() {
                BankOp::SampleCompareLevel
            } else if !allow_implicit_deriv {
                self.fallback_stats.sample_lod0_downgrades += 1;
                BankOp::SampleCompareLevel
            } else {
                BankOp::SampleCompareAuto
            };
            (cmp_op, vec![z_ref], true)
        } else if layout.is_zero_lod {
            (BankOp::SampleLevel, vec![self.lit_f32(0.0)], false)
        } else if layout.lod_off.is_some() {
            let lod = explicit_lod.unwrap_or_else(|| self.lit_f32(0.0));
            (BankOp::SampleLevel, vec![lod], false)
        } else if let Some(grad_off) = layout.grad_off {
            let dy_base = if inst_has_3d_grad { 3u8 } else if inst_has_1d_grad { 1u8 } else { 2u8 };
            let load_dv = |em: &mut Self, off: u8| {
                if inst_has_1d_grad { em.lit_f32(0.0) } else { load_addr_f32(em, grad_off, off) }
            };
            let (gx, gy) = if matches!(tex_dim, TexDim::Cube | TexDim::CubeArray) {
                let dudx = load_addr_f32(self, grad_off, 0);
                let dvdx = load_dv(self, 1);
                let dudy = load_addr_f32(self, grad_off, dy_base);
                let dvdy = load_dv(self, dy_base.saturating_add(1));
                let face_u = cube_face_u.unwrap_or_else(|| self.lit_u32(0));
                (
                    self.reconstruct_rdna2_cube_grad(face_u, dudx, dvdx),
                    self.reconstruct_rdna2_cube_grad(face_u, dudy, dvdy),
                )
            } else if tex_dim.has_3d_grad() {
                let dudx = load_addr_f32(self, grad_off, 0);
                let dvdx = load_dv(self, 1);
                let dwdx = if inst_has_3d_grad { load_addr_f32(self, grad_off, 2) } else { self.lit_f32(0.0) };
                let dudy = load_addr_f32(self, grad_off, dy_base);
                let dvdy = load_dv(self, dy_base.saturating_add(1));
                let dwdy = if inst_has_3d_grad { load_addr_f32(self, grad_off, 5) } else { self.lit_f32(0.0) };
                (
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec3_f32_ty,
                        components: vec![dudx, dvdx, dwdx],
                    }),
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec3_f32_ty,
                        components: vec![dudy, dvdy, dwdy],
                    }),
                )
            } else {
                let dudx = load_addr_f32(self, grad_off, 0);
                let dvdx = load_dv(self, 1);
                let dudy = load_addr_f32(self, grad_off, dy_base);
                let dvdy = load_dv(self, dy_base.saturating_add(1));
                (
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec2_f32_ty,
                        components: vec![dudx, dvdx],
                    }),
                    self.emit_expr(Expression::Compose {
                        ty: self.types.vec2_f32_ty,
                        components: vec![dudy, dvdy],
                    }),
                )
            };
            (BankOp::SampleGrad, vec![gx, gy], false)
        } else if let Some(bias_off) = layout.bias_off {
            if allow_implicit_deriv {
                let raw_bias = load_addr_f32(self, bias_off, 0);
                let lo_b = self.lit_f32(-16.0);
                let hi_b = self.lit_f32(15.99);
                let clamped_bias = self.emit_expr(Expression::Math {
                    fun: MathFunction::Clamp,
                    arg: raw_bias,
                    arg1: Some(lo_b),
                    arg2: Some(hi_b),
                    arg3: None,
                });
                let scale = self.emit_expr(Expression::Math {
                    fun: MathFunction::Exp2,
                    arg: clamped_bias,
                    arg1: None,
                    arg2: None,
                    arg3: None,
                });
                let ddx = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::X,
                    ctrl: DerivativeControl::None,
                    expr: coord,
                });
                let ddy = self.emit_expr(Expression::Derivative {
                    axis: DerivativeAxis::Y,
                    ctrl: DerivativeControl::None,
                    expr: coord,
                });
                (
                    BankOp::SampleGrad,
                    vec![
                        self.emit_bin(BinaryOperator::Multiply, ddx, scale),
                        self.emit_bin(BinaryOperator::Multiply, ddy, scale),
                    ],
                    false,
                )
            } else {
                self.fallback_stats.sample_lod0_downgrades += 1;
                (BankOp::SampleLevel, vec![self.lit_f32(0.0)], false)
            }
        } else if allow_implicit_deriv {
            let ddx = self.emit_expr(Expression::Derivative {
                axis: DerivativeAxis::X,
                ctrl: DerivativeControl::None,
                expr: coord,
            });
            let ddy = self.emit_expr(Expression::Derivative {
                axis: DerivativeAxis::Y,
                ctrl: DerivativeControl::None,
                expr: coord,
            });
            (BankOp::SampleGrad, vec![ddx, ddy], false)
        } else {
            self.fallback_stats.sample_lod0_downgrades += 1;
            (BankOp::SampleLevel, vec![self.lit_f32(0.0)], false)
        };

        let raw_result = match (tex_bank, samp_bank) {
            (Some(tb), Some(sb)) => {
                let tslot = self.load_tsharp_slot(srsrc);
                let sslot = self.load_ssharp_slot(ssamp);
                let f = self.get_or_build_both_helper(tb, sb, bank_op)?;
                let mut args = vec![tslot, sslot, coord];
                if let Some(arr) = array_index {
                    args.push(arr);
                }
                args.extend(extra_args);
                self.call_tex_bank_helper(f, args)
            }
            (Some(tb), None) => {
                let tslot = self.load_tsharp_slot(srsrc);
                let samp_expr = self.raw_expr(Expression::GlobalVariable(normal_samp.unwrap().0));
                let f = self.get_or_build_tex_only_helper(tb, bank_op)?;
                let mut args = vec![tslot, samp_expr, coord];
                if let Some(arr) = array_index {
                    args.push(arr);
                }
                args.extend(extra_args);
                self.call_tex_bank_helper(f, args)
            }
            (None, Some(sb)) => {
                let (tg, td, tid) = normal_tex.unwrap();
                let tex_expr = self.raw_expr(Expression::GlobalVariable(tg));
                let sslot = self.load_ssharp_slot(ssamp);
                let f = self.get_or_build_samp_only_helper(td, tid, sb, bank_op)?;
                let mut args = vec![tex_expr, sslot, coord];
                if let Some(arr) = array_index {
                    args.push(arr);
                }
                args.extend(extra_args);
                self.call_tex_bank_helper(f, args)
            }
            (None, None) => return None,
        };

        let mut sample = if returns_scalar_f32 {
            self.emit_expr(Expression::Splat {
                size: VectorSize::Quad,
                value: raw_result,
            })
        } else if is_compare && !hw_depth_compare {
            let z_ref = load_addr_f32(self, layout.compare_off.unwrap_or(0), 0);
            let one = self.lit_f32(1.0);
            let zero = self.lit_f32(0.0);
            if layout.is_gather4 {
                let z4 = self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: z_ref });
                let o4 = self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: one });
                let n4 = self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: zero });
                let passed = self.emit_bin(BinaryOperator::LessEqual, raw_result, z4);
                self.emit_select(passed, o4, n4)
            } else {
                let c0 = self.emit_expr(Expression::AccessIndex { base: raw_result, index: 0 });
                let passed = self.emit_bin(BinaryOperator::LessEqual, c0, z_ref);
                let cf = self.emit_select(passed, one, zero);
                self.emit_expr(Expression::Splat { size: VectorSize::Quad, value: cf })
            }
        } else {
            raw_result
        };

        if !hw_depth_compare
            && !layout.is_gather4
            && let Some(&(orig_g, _, _)) = self.tex_globals.get(&tkey)
            && let Some(&swiz) = self.tex_swizzles.get(&orig_g)
        {
            sample = self.apply_vec4_swizzle(sample, ScalarKind::Float, swiz);
        }

        self.write_mimg_vec4_output(sample, if layout.is_gather4 { 0xF } else { eff_mask }, d16, vdata);
        Some(true)
    }

    fn write_mimg_vec4_output(
        &mut self,
        sample: Handle<Expression>,
        out_mask: u8,
        d16: bool,
        vdata: u8,
    ) {
        let mut active_ch = Vec::with_capacity(4);
        for ch in 0..4u32 {
            if (out_mask & (1 << ch)) != 0 {
                active_ch.push(self.emit_expr(Expression::AccessIndex {
                    base: sample,
                    index: ch,
                }));
            }
        }
        if d16 {
            for (slot, pair) in active_ch.chunks(2).enumerate() {
                if let Some(dst_reg) = checked_vgpr_reg(vdata, slot as u8) {
                    let lo_f = pair[0];
                    if let Some(&hi_f) = pair.get(1) {
                        let v2 = self.emit_expr(Expression::Compose {
                            ty: self.types.vec2_f32_ty,
                            components: vec![lo_f, hi_f],
                        });
                        let packed = self.emit_expr(Expression::Math {
                            fun: MathFunction::Pack2x16float,
                            arg: v2,
                            arg1: None,
                            arg2: None,
                            arg3: None,
                        });
                        self.store_vgpr_u32(dst_reg, packed);
                    } else {
                        self.store_vgpr_f16_lo(dst_reg, lo_f);
                    }
                }
            }
        } else {
            for (slot, comp) in active_ch.into_iter().enumerate() {
                if let Some(dst_reg) = checked_vgpr_reg(vdata, slot as u8) {
                    self.store_vgpr_f32(dst_reg, comp);
                }
            }
        }
    }
}

#[inline]
fn gather_comp_index(dmask: u8) -> u8 {
    match dmask & 0xF {
        0x2 => 1,
        0x4 => 2,
        0x8 => 3,
        _ => 0,
    }
}
