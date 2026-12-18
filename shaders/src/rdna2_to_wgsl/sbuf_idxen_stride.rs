//! Per-`ResourceKey` structured-buffer stride inference and runtime `V#.STRIDE` table emission
//! for `idxen` MUBUF / MTBUF ops.
//!
//! On AMD RDNA2 (GFX10.3), `buffer_load_*` / `buffer_store_*` / `buffer_atomic_*` /
//! `tbuffer_*` with `idxen=1` computes:
//!   `byte_addr = vindex * V#.STRIDE + (offen ? voffset : 0) + soffset + inst_offset`.
//!
//! Static field-offset heuristics cannot always recover `V#.STRIDE` (for example, when a shader
//! only loads a single `offset:0` `dwordx3` out of a 48- or 64-byte struct, or reads 16-byte
//! padded `dwordx3` rows at `0/16/32` of a 48- or 64-byte transform matrix). This pass:
//! 1. Infers an improved static fallback stride per [`ResourceKey`] (`align_up(max_end, align)`
//!    with 16-byte alignment detection for gapped `dwordx3` rows).
//! 2. Allocates one compact `@group(0)` uniform buffer `pg6_sbuf_strides` (`WgslBindingSource::
//!    SbufStrideTable`) for every `idxen` storage buffer with a runtime-resolvable descriptor
//!    source, emitting `select(static_stride, rt_stride, rt_stride != 0u)` so the runtime supplies
//!    the exact hardware `V#.STRIDE` from the guest `V#` descriptor with seamless fallback when
//!    `rt_stride == 0u`.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Expression, GlobalVariable, Handle, MemoryDecorations,
    ResourceBinding, Span, StructMember, TypeInner,
};

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};
use crate::reflect::{
    SBUF_STRIDE_GLOBAL_NAME, SBUF_STRIDE_MAX_SLOTS, SbufStrideEntry, SbufStrideTarget,
    SidecarBindingSource, StageRoPack, StageSbufStrides,
};

use super::ir_state::{IrEmitter, align_up, insert_type};
use super::isa_helpers::{
    ProgramPlan, ResourceKey, StorageBufOpKind, StorageDispatch, mubuf_atomic_op, mubuf_storage_op,
    mtbuf_storage_op,
};
use super::mem_buffer_lds::MtbufLayout;
use super::types::{WgslBindingInfo, WgslBindingSource};

#[derive(Clone, Debug)]
struct IdxenStrideAcc {
    access_count: u32,
    max_end: u32,
    max_offset: u16,
    min_width: u32,
    max_width: u32,
    has_aligned_16: bool,
    has_aligned_8: bool,
    any_mtbuf: bool,
    accesses: Vec<(u16, u32)>,
}

impl IdxenStrideAcc {
    fn record(&mut self, offset: u16, width: u32, is_mtbuf: bool) {
        let end = u32::from(offset).saturating_add(width);
        self.access_count = self.access_count.saturating_add(1);
        self.max_end = self.max_end.max(end);
        self.max_offset = self.max_offset.max(offset);
        self.min_width = self.min_width.min(width);
        self.max_width = self.max_width.max(width);
        if width == 16 && (offset % 16) == 0 {
            self.has_aligned_16 = true;
        }
        if width == 8 && (offset % 8) == 0 {
            self.has_aligned_8 = true;
        }
        if is_mtbuf {
            self.any_mtbuf = true;
        }
        if self.accesses.len() < 32 {
            self.accesses.push((offset, width));
        }
    }

    fn new(offset: u16, width: u32, is_mtbuf: bool) -> Self {
        let mut acc = Self {
            access_count: 0,
            max_end: 0,
            max_offset: 0,
            min_width: u32::MAX,
            max_width: 0,
            has_aligned_16: false,
            has_aligned_8: false,
            any_mtbuf: false,
            accesses: Vec::new(),
        };
        acc.record(offset, width, is_mtbuf);
        acc
    }

    fn has_16b_gapped_dwordx3(&self) -> bool {
        // Detect 16-byte-aligned `dwordx3` rows (e.g. `float3` / `float3x4` rows at offsets
        // `0, 16, 32`) where a 4-byte padding gap precedes at least one non-zero 16B-aligned
        // `dwordx3` access (no access covers `[off - 4, off)`). Tightly packed `float3` structs
        // (`0, 12`) do not land on multiples of 16, and `float3@0, float@12, float3@16` has an
        // access covering `[12, 16)`.
        self.accesses.iter().any(|&(off, w)| {
            w == 12
                && off > 0
                && (off % 16) == 0
                && !self.accesses.iter().any(|&(o2, w2)| {
                    let s2 = u32::from(o2);
                    let e2 = s2.saturating_add(w2);
                    let gap_start = u32::from(off - 4);
                    s2 < u32::from(off) && e2 > gap_start
                })
        })
    }

    fn finalize(self) -> Option<u32> {
        // Only infer a common multi-field struct stride when at least one access uses a non-zero
        // field offset. When every `idxen` access has `offset == 0`, mixing a coalesced `dwordx4`
        // store at idx=0 on an `RWBuffer<uint>` (e.g. indirect-args clear shaders) with scalar
        // `dword` stores at idx=1..4 must keep each op's natural stride instead of promoting scalar
        // writes to stride 16 (which skips clearing `instanceCount` at dword 1 and triggers TDR).
        if self.max_offset == 0 {
            return None;
        }
        // Preserve single-op formatted MTBUF with sub-element static byte offset (e.g.
        // `tbuffer_load_format_xy format:24 idxen offset:2` reading at `idx * 4 + 2`).
        if self.access_count == 1
            && self.any_mtbuf
            && self.max_width > 0
            && (u32::from(self.max_offset) % self.max_width) != 0
        {
            return None;
        }
        let align = if self.has_aligned_16 || self.has_16b_gapped_dwordx3() {
            16
        } else if self.has_aligned_8 {
            8
        } else if self.max_width >= 4 {
            4
        } else if self.max_width == 2 {
            2
        } else {
            1
        };
        let stride = align_up(self.max_end, align);
        (stride > 0).then_some(stride)
    }
}

#[derive(Clone, Debug)]
struct PlannedStrideSlot {
    slot: u8,
    orig_binding: u32,
    orig_source: WgslBindingSource,
}

/// Per-stage static stride fallback + runtime `pg6_sbuf_strides` uniform table plan.
#[derive(Clone, Debug, Default)]
pub(super) struct SbufStridePlan {
    static_strides: BTreeMap<ResourceKey, u32>,
    slot_by_key: BTreeMap<ResourceKey, u8>,
    uniform_global: Option<Handle<GlobalVariable>>,
    table_binding: Option<u32>,
    planned_slots: Vec<PlannedStrideSlot>,
}

fn record_for_inst(
    acc_map: &mut BTreeMap<ResourceKey, IdxenStrideAcc>,
    plan: &ProgramPlan,
    inst_idx: usize,
    srsrc: u8,
    offset: u16,
    width: u32,
    is_mtbuf: bool,
) {
    let mut record_key = |key: ResourceKey| {
        acc_map
            .entry(key)
            .and_modify(|acc| acc.record(offset, width, is_mtbuf))
            .or_insert_with(|| IdxenStrideAcc::new(offset, width, is_mtbuf));
    };
    match plan.inst_storage_buf_dispatches.get(&inst_idx) {
        Some(StorageDispatch::TwoWayChoice { keys, .. }) => {
            for &k in keys {
                record_key(k);
            }
        }
        Some(StorageDispatch::BoundedIndexed { keys, .. }) => {
            for &k in keys {
                record_key(k);
            }
        }
        None => {
            let key = plan
                .inst_storage_buf_keys
                .get(&inst_idx)
                .copied()
                .unwrap_or(ResourceKey::RawSlot(srsrc));
            record_key(key);
        }
    }
}

/// Analyze all `idxen` storage-buffer accesses in `active`, compute static fallback strides,
/// and attach a `@group(0)` `pg6_sbuf_strides` uniform buffer for runtime-resolvable `idxen`
/// storage buffers so the runtime supplies exact hardware `V#.STRIDE`.
pub(super) fn init_sbuf_idxen_strides(
    emitter: &mut IrEmitter,
    plan: &ProgramPlan,
    active: &[Rdna2Instruction],
) {
    let mut acc_map: BTreeMap<ResourceKey, IdxenStrideAcc> = BTreeMap::new();
    for (inst_idx, inst) in active.iter().enumerate() {
        if plan.rodata_buf_loads.contains_key(&inst_idx) {
            continue;
        }
        match inst.detail {
            Rdna2Detail::Mubuf {
                op,
                offset,
                idxen: true,
                srsrc,
                ..
            } => {
                if plan.stage == ShaderStage::Vertex
                    && !plan.vertex_storage_buf_insts.contains(&inst_idx)
                {
                    continue;
                }
                let width = if let Some(&narrow_w) =
                    emitter.mubuf_format_analysis.narrow_insts.get(&inst_idx)
                {
                    u32::from(narrow_w) * 4
                } else if let Some(buf_op) = mubuf_storage_op(op) {
                    buf_op.elem_stride_bytes()
                } else if plan.stage != ShaderStage::Vertex
                    && (op == 0x35 || op == 0x37 || mubuf_atomic_op(op).is_some())
                {
                    4
                } else {
                    continue;
                };
                record_for_inst(&mut acc_map, plan, inst_idx, srsrc, offset, width, false);
            }
            Rdna2Detail::Mtbuf {
                op,
                format,
                offset,
                idxen: true,
                srsrc,
                ..
            } => {
                if plan.stage == ShaderStage::Vertex
                    && !plan.vertex_storage_buf_insts.contains(&inst_idx)
                {
                    continue;
                }
                let Some(buf_op) = mtbuf_storage_op(op) else {
                    continue;
                };
                let width = MtbufLayout::from_format(format)
                    .map(MtbufLayout::byte_width)
                    .unwrap_or_else(|| buf_op.elem_stride_bytes());
                record_for_inst(&mut acc_map, plan, inst_idx, srsrc, offset, width, true);
            }
            _ => {}
        }
    }

    let mut slot_by_key: BTreeMap<ResourceKey, u8> = BTreeMap::new();
    let mut slot_by_source: Vec<(WgslBindingSource, u8)> = Vec::new();
    let mut planned_slots: Vec<PlannedStrideSlot> = Vec::new();
    let mut static_strides: BTreeMap<ResourceKey, u32> = BTreeMap::new();

    for (key, acc) in acc_map {
        if let Some(stride) = acc.finalize() {
            static_strides.insert(key, stride);
        }
        let Some(src) = key.to_source() else {
            continue;
        };
        // RootDescriptor carries only a 64-bit GPU VA (no hardware V# descriptor), so it has no
        // runtime V#.STRIDE; leave it on the static fallback to avoid emitting an unused table.
        if matches!(src, WgslBindingSource::RootDescriptor { .. }) {
            continue;
        }
        let Some(&(buf_global, _, _)) = emitter.storage_buf_globals.get(&key) else {
            continue;
        };
        let Some(rb) = emitter.module.global_variables[buf_global].binding else {
            continue;
        };
        if rb.group != 0 {
            continue;
        }
        if let Some(&(_, existing_slot)) = slot_by_source.iter().find(|&&(s, _)| s == src) {
            slot_by_key.insert(key, existing_slot);
            continue;
        }
        if planned_slots.len() >= SBUF_STRIDE_MAX_SLOTS {
            continue;
        }
        let slot = planned_slots.len() as u8;
        slot_by_source.push((src, slot));
        slot_by_key.insert(key, slot);
        planned_slots.push(PlannedStrideSlot {
            slot,
            orig_binding: rb.binding,
            orig_source: src,
        });
    }

    let mut uniform_global = None;
    let mut table_binding = None;
    if !planned_slots.is_empty() {
        let used_g0: BTreeSet<u32> = emitter
            .emitted_bindings
            .iter()
            .filter(|b| b.group == 0)
            .map(|b| b.binding)
            .collect();
        let base_start = if plan.stage == ShaderStage::Fragment {
            128u32
        } else {
            0u32
        };
        let mut binding_num = base_start;
        while used_g0.contains(&binding_num) {
            binding_num = binding_num.saturating_add(1);
        }

        let vec4_count = (planned_slots.len() as u32).div_ceil(4).max(1);
        let byte_size = vec4_count.saturating_mul(16);
        let arr_ty = insert_type(
            &mut emitter.module,
            None,
            TypeInner::Array {
                base: emitter.types.vec4_u32_ty,
                size: ArraySize::Constant(
                    NonZeroU32::new(vec4_count).unwrap_or(NonZeroU32::MIN),
                ),
                stride: 16,
            },
        );
        let struct_ty = insert_type(
            &mut emitter.module,
            Some("Pg6SbufStrides".to_string()),
            TypeInner::Struct {
                members: vec![StructMember {
                    name: Some("data".to_string()),
                    ty: arr_ty,
                    binding: None,
                    offset: 0,
                }],
                span: byte_size,
            },
        );
        let ug = emitter.module.global_variables.append(
            GlobalVariable {
                name: Some(SBUF_STRIDE_GLOBAL_NAME.to_string()),
                space: AddressSpace::Uniform,
                binding: Some(ResourceBinding {
                    group: 0,
                    binding: binding_num,
                }),
                ty: struct_ty,
                init: None,
                memory_decorations: MemoryDecorations::empty(),
            },
            Span::UNDEFINED,
        );
        emitter.emitted_bindings.push(WgslBindingInfo {
            group: 0,
            binding: binding_num,
            kind: "uniform",
            name: SBUF_STRIDE_GLOBAL_NAME.to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(byte_size),
            highest_vec4_offset: Some(vec4_count.saturating_sub(1)),
            source: Some(WgslBindingSource::SbufStrideTable),
            unresolved_reason: None,
            sample_type: None,
        });
        uniform_global = Some(ug);
        table_binding = Some(binding_num);
    }

    emitter.sbuf_idxen_strides = SbufStridePlan {
        static_strides,
        slot_by_key,
        uniform_global,
        table_binding,
        planned_slots,
    };
}

/// Resolve the post-compaction [`StageSbufStrides`] sidecar descriptor after `ir_opt`,
/// `deduplicate_module_bindings`, and `binding_pack_ro_pack`.
pub(super) fn finalize_sbuf_strides(
    plan: &SbufStridePlan,
    bindings: &[WgslBindingInfo],
    ro_pack: Option<&StageRoPack>,
) -> Option<StageSbufStrides> {
    let table_binding = plan.table_binding?;
    if !bindings.iter().any(|b| {
        b.group == 0
            && b.binding == table_binding
            && b.source == Some(WgslBindingSource::SbufStrideTable)
    }) {
        return None;
    }
    let mut entries = Vec::with_capacity(plan.planned_slots.len());
    for ps in &plan.planned_slots {
        if bindings
            .iter()
            .any(|b| b.group == 0 && b.binding == ps.orig_binding)
        {
            entries.push(SbufStrideEntry {
                slot: ps.slot,
                target: SbufStrideTarget::Binding(ps.orig_binding),
            });
            continue;
        }
        if let Some(dup) = bindings
            .iter()
            .find(|b| b.group == 0 && b.source == Some(ps.orig_source))
        {
            entries.push(SbufStrideEntry {
                slot: ps.slot,
                target: SbufStrideTarget::Binding(dup.binding),
            });
            continue;
        }
        let sidecar_src = SidecarBindingSource::from(ps.orig_source);
        if let Some(rp) = ro_pack
            && let Some(re) = rp.entries.iter().find(|e| e.source == sidecar_src)
        {
            entries.push(SbufStrideEntry {
                slot: ps.slot,
                target: SbufStrideTarget::RoPackSlot(re.slot),
            });
        }
    }
    (!entries.is_empty()).then_some(StageSbufStrides {
        group: 0,
        binding: table_binding,
        entries,
    })
}

impl IrEmitter {
    fn emit_runtime_sbuf_stride(&mut self, key: ResourceKey, static_stride: u32) -> Option<Handle<Expression>> {
        let slot = *self.sbuf_idxen_strides.slot_by_key.get(&key)?;
        let ug = self.sbuf_idxen_strides.uniform_global?;
        let base_ptr = self.raw_expr(Expression::GlobalVariable(ug));
        let data_ptr = self.emit_expr(Expression::AccessIndex {
            base: base_ptr,
            index: 0,
        });
        let vec_ptr = self.emit_expr(Expression::AccessIndex {
            base: data_ptr,
            index: u32::from(slot >> 2),
        });
        let loaded = self.emit_expr(Expression::Load { pointer: vec_ptr });
        let rt = self.emit_expr(Expression::AccessIndex {
            base: loaded,
            index: u32::from(slot & 3),
        });
        let zero = self.lit_u32(0);
        let cond = self.emit_expr(Expression::Binary {
            op: BinaryOperator::NotEqual,
            left: rt,
            right: zero,
        });
        let fallback = self.lit_u32(static_stride);
        Some(self.emit_expr(Expression::Select {
            condition: cond,
            accept: rt,
            reject: fallback,
        }))
    }

    /// Resolve the `(static_stride, optional_runtime_stride_expr)` for a storage-buffer load/store.
    #[inline]
    pub(super) fn resolve_sbuf_idxen_stride_expr(
        &mut self,
        _inst_idx: usize,
        sbuf_key: Option<ResourceKey>,
        idxen: bool,
        mtbuf_layout: Option<MtbufLayout>,
        buf_op: StorageBufOpKind,
    ) -> (u32, Option<Handle<Expression>>) {
        let natural = mtbuf_layout
            .map(MtbufLayout::byte_width)
            .unwrap_or_else(|| buf_op.elem_stride_bytes());
        if idxen && let Some(key) = sbuf_key {
            let static_stride = self
                .sbuf_idxen_strides
                .static_strides
                .get(&key)
                .copied()
                .unwrap_or(natural);
            let dyn_expr = self.emit_runtime_sbuf_stride(key, static_stride);
            return (static_stride, dyn_expr);
        }
        (natural, None)
    }

    /// Resolve the `(static_stride, optional_runtime_stride_expr)` for a storage-buffer atomic op.
    #[inline]
    pub(super) fn resolve_sbuf_idxen_atomic_stride_expr(
        &mut self,
        key: ResourceKey,
        idxen: bool,
    ) -> (u32, Option<Handle<Expression>>) {
        if idxen {
            let static_stride = self
                .sbuf_idxen_strides
                .static_strides
                .get(&key)
                .copied()
                .unwrap_or(4);
            let dyn_expr = self.emit_runtime_sbuf_stride(key, static_stride);
            return (static_stride, dyn_expr);
        }
        (4, None)
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_naga_wgsl_valid, enc_sopp, words_to_bytes};
    use super::super::{
        Rdna2StageOverride, Rdna2TranslateOptions, WgslBindingSource, translate_rdna2_to_wgsl,
    };
    use crate::reflect::{
        SbufStrideEntry, SbufStrideTarget, SidecarBuildOptions, SidecarStageInput,
        StageReflectionSidecar,
    };

    fn enc_mubuf(
        op: u8,
        offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        vdata: u8,
        srsrc: u8,
        soffset: u8,
    ) -> [u32; 2] {
        let w0 = (0x38u32 << 26)
            | (u32::from(op) << 18)
            | (u32::from(idxen) << 13)
            | (u32::from(offen) << 12)
            | u32::from(offset & 0x0FFF);
        let w1 = (u32::from(soffset) << 24)
            | (u32::from(srsrc & 0x1F) << 16)
            | (u32::from(vdata) << 8)
            | u32::from(vaddr);
        [w0, w1]
    }

    fn enc_smem_load_x4(sdata: u8, sbase_pair: u8, offset: u32) -> [u32; 2] {
        // s_load_dwordx4 (SMEM op 0x02)
        let w0 = (0x3Du32 << 26)
            | (0x02u32 << 18)
            | (u32::from(sdata & 0x7F) << 6)
            | u32::from(sbase_pair & 0x3F);
        let w1 = (0x7Du32 << 25) | (offset & 0x001F_FFFF);
        [w0, w1]
    }

    fn enc_exp_pos0(v0: u8, v1: u8, v2: u8, v3: u8) -> [u32; 2] {
        // exp pos0 v0, v1, v2, v3 done
        let w0 = (0x3Eu32 << 26) | (1u32 << 11) | (12u32 << 4) | 0x0Fu32;
        let w1 = (u32::from(v3) << 24)
            | (u32::from(v2) << 16)
            | (u32::from(v1) << 8)
            | u32::from(v0);
        [w0, w1]
    }

    #[test]
    fn idxen_structured_buffer_64b_mixed_dwordx4_and_dword_uses_uniform_stride_64() {
        // Mirrors the foliage impostor VS structured buffer pattern:
        //   s_load_dwordx4 s[4:7], s[8:9], 0x60
        //   buffer_load_dwordx4 v[4:7],   v3, s[4:7], 0 idxen offset:0
        //   buffer_load_dwordx4 v[8:11],  v3, s[4:7], 0 idxen offset:16
        //   buffer_load_dwordx4 v[12:15], v3, s[4:7], 0 idxen offset:32
        //   buffer_load_dword   v16,      v3, s[4:7], 0 idxen offset:48
        //   buffer_load_dword   v17,      v3, s[4:7], 0 idxen offset:52
        //   buffer_load_dword   v18,      v3, s[4:7], 0 idxen offset:56
        //   exp pos0 v4, v8, v12, v16 done
        //   s_endpgm
        // All loads MUST share `select(64u, pg6_sbuf_strides..., ...)` with 64-byte fallback,
        // never mixing 16-byte and 4-byte strides.
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem_load_x4(4, 4, 0x60)); // s[4:7] <- s[8:9] + 0x60
        w.extend_from_slice(&enc_mubuf(0x0E, 0, false, true, 3, 4, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0E, 16, false, true, 3, 8, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0E, 32, false, true, 3, 12, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0C, 48, false, true, 3, 16, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0C, 52, false, true, 3, 17, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0C, 56, false, true, 3, 18, 1, 0x80));
        w.extend_from_slice(&enc_exp_pos0(4, 8, 12, 16));
        w.push(enc_sopp(0x01, 0));

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
            .expect("64B structured buffer VS must translate cleanly");
        assert!(out.naga_validated);
        assert_eq!(out.unsupported_op_count, 0, "WGSL:\n{}", out.wgsl);
        assert!(
            out.wgsl.contains("pg6_sbuf_strides") && out.wgsl.contains("64u"),
            "expected runtime pg6_sbuf_strides with 64u fallback in WGSL:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("<< 4u") && !out.wgsl.contains("* 16u"),
            "must NOT emit mismatched 16-byte stride for dwordx4:\n{}",
            out.wgsl
        );
        let ss = out
            .sbuf_strides
            .as_ref()
            .expect("table-sourced idxen sbuf must emit sbuf_strides sidecar");
        assert_eq!(ss.group, 0);
        assert_eq!(ss.entries.len(), 1);
        assert_eq!(ss.entries[0].slot, 0);
        assert!(out.bindings.iter().any(|b| {
            b.group == 0
                && b.binding == ss.binding
                && b.source == Some(WgslBindingSource::SbufStrideTable)
        }));
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn idxen_structured_buffer_dword_only_fields_infers_12b_stride() {
        // Three dword fields at offsets 0, 4, 8 -> 12-byte struct stride (`* 12u`).
        let mut w = Vec::new();
        w.extend_from_slice(&enc_mubuf(0x0C, 0, false, true, 0, 1, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0C, 4, false, true, 0, 2, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x0C, 8, false, true, 0, 3, 1, 0x80));
        w.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 3, 2, 0x80));
        w.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &Rdna2TranslateOptions::default())
            .expect("12B structured buffer CS must translate cleanly");
        assert!(out.naga_validated);
        assert!(
            out.wgsl.contains("* 12u"),
            "expected 12-byte struct stride (`* 12u`) in WGSL:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn idxen_structured_buffer_60b_unaligned_dwordx2_keeps_4b_align_stride_60() {
        // Mirrors mesh shader `s[8:11]`: dwordx3@0, dword@12, dword@24, dwordx2@28 (not 8B-aligned),
        // dword@56 -> max_end = 60, align = 4 -> stride = 60 (`* 60u`), NOT 64.
        let mut w = Vec::new();
        w.extend_from_slice(&enc_mubuf(0x0F, 0, false, true, 0, 1, 1, 0x80)); // dwordx3 @ 0
        w.extend_from_slice(&enc_mubuf(0x0D, 28, false, true, 0, 4, 1, 0x80)); // dwordx2 @ 28
        w.extend_from_slice(&enc_mubuf(0x0C, 56, false, true, 0, 6, 1, 0x80)); // dword @ 56
        w.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 0, 6, 2, 0x80));
        w.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &Rdna2TranslateOptions::default())
            .expect("60B structured buffer CS must translate cleanly");
        assert!(out.naga_validated);
        assert!(
            out.wgsl.contains("* 60u"),
            "expected 60-byte struct stride (`* 60u`) in WGSL:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn idxen_offset_zero_mixed_dwordx4_and_dword_preserves_scalar_stride() {
        // Mirrors indirect-args clear CS: buffer_store_dwordx4 @ idx=0 offset:0 followed by
        // buffer_store_dword @ idx=v1 offset:0 on the same RWBuffer<uint>. With max_offset == 0,
        // scalar writes MUST keep stride 4 (not be promoted to stride 16 `<< 4u`).
        let mut w = Vec::new();
        w.extend_from_slice(&enc_mubuf(0x1E, 0, false, true, 0, 4, 1, 0x80)); // store_dwordx4 idx=v0 off:0
        w.extend_from_slice(&enc_mubuf(0x1C, 0, false, true, 1, 2, 1, 0x80)); // store_dword   idx=v1 off:0
        w.push(enc_sopp(0x01, 0));

        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &Rdna2TranslateOptions::default())
            .expect("offset-0 mixed dwordx4+dword CS must translate cleanly");
        assert!(out.naga_validated);
        assert!(
            !out.wgsl.contains("<< 4u") || out.wgsl.contains("& 1073741823u"),
            "scalar store_dword at offset:0 must keep dword stride, got:\n{}",
            out.wgsl
        );
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn idxen_gapped_16b_dwordx3_rows_infer_48b_fallback_and_emit_runtime_stride_table() {
        // Mirrors 3x4 rotation/wind matrix rows loaded via `buffer_load_dwordx3 idxen` at
        // offsets 0, 16, 32 (4-byte padding gaps at 12, 28): static fallback must round up from
        // 44 to 48 (not 44!), AND `pg6_sbuf_strides` must allow runtime V#.STRIDE override (e.g. 64).
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem_load_x4(4, 4, 0x100)); // s[4:7] <- table @ 256
        w.extend_from_slice(&enc_mubuf(0x0F, 0, false, true, 3, 4, 1, 0x80)); // dwordx3 @ 0
        w.extend_from_slice(&enc_mubuf(0x0F, 16, false, true, 3, 8, 1, 0x80)); // dwordx3 @ 16
        w.extend_from_slice(&enc_mubuf(0x0F, 32, false, true, 3, 12, 1, 0x80)); // dwordx3 @ 32
        w.extend_from_slice(&enc_exp_pos0(4, 8, 12, 5));
        w.push(enc_sopp(0x01, 0));

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
            .expect("gapped dwordx3 VS must translate cleanly");
        assert!(out.naga_validated);
        assert!(
            out.wgsl.contains("48u") && !out.wgsl.contains("44u"),
            "expected 48u fallback (not 44u) in WGSL:\n{}",
            out.wgsl
        );
        assert!(
            out.wgsl.contains("pg6_sbuf_strides"),
            "expected pg6_sbuf_strides uniform table in WGSL:\n{}",
            out.wgsl
        );
        let ss = out.sbuf_strides.as_ref().expect("sbuf_strides metadata");
        assert_eq!(ss.entries.len(), 1);
        assert_naga_wgsl_valid(&out.wgsl);
    }

    #[test]
    fn idxen_single_offset_zero_table_sbuf_emits_runtime_stride_table_and_sidecar_roundtrips() {
        // Mirrors shaders reading ONLY `buffer_load_dwordx3 idxen offset:0` from a larger
        // StructuredBuffer: static fallback is 12u, while `pg6_sbuf_strides` supplies exact
        // runtime V#.STRIDE (e.g. 48 or 64) and round-trips cleanly through StageReflectionSidecar.
        let mut w = Vec::new();
        w.extend_from_slice(&enc_smem_load_x4(4, 4, 0x100)); // s[4:7] <- table @ 256
        w.extend_from_slice(&enc_mubuf(0x0F, 0, false, true, 3, 4, 1, 0x80)); // dwordx3 @ 0
        w.extend_from_slice(&enc_exp_pos0(4, 5, 6, 4));
        w.push(enc_sopp(0x01, 0));

        let opts = Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Vertex,
            ..Default::default()
        };
        let out = translate_rdna2_to_wgsl(&words_to_bytes(&w), &opts)
            .expect("single offset:0 idxen VS must translate cleanly");
        assert!(out.naga_validated);
        assert!(out.wgsl.contains("pg6_sbuf_strides"), "WGSL:\n{}", out.wgsl);
        let ss = out
            .sbuf_strides
            .as_ref()
            .expect("single offset:0 table sbuf must emit sbuf_strides");
        assert_eq!(ss.entries.len(), 1);
        let SbufStrideEntry {
            slot: 0,
            target: SbufStrideTarget::Binding(sbuf_binding),
        } = ss.entries[0]
        else {
            panic!("expected direct binding target, got {:?}", ss.entries[0]);
        };
        assert!(out.bindings.iter().any(|b| b.group == 0 && b.binding == sbuf_binding));

        let input = SidecarStageInput {
            hash: out.hash_fnv1a64,
            stage: out.stage,
            bindings: &out.bindings,
            vertex_inputs: &out.vertex_inputs,
            vertex_input_mode: &out.binding_summary.vertex_input_mode,
            vs_outputs: &out.vs_outputs,
            ps_inputs: &out.ps_inputs,
            mesh_output: out.mesh_output,
            rt_arena: out.rt_arena,
            rect_list_expanded: out.rect_list_expanded,
            ro_pack: out.ro_pack.as_ref(),
            st_spill: out.st_spill.as_ref(),
        };
        let mut sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
        sidecar.set_stage_sbuf_strides(out.hash_fnv1a64, out.sbuf_strides.clone());
        assert_eq!(sidecar.validate(), Vec::<String>::new());
        let json = sidecar.render_json();
        assert!(json.contains("\"sbuf_stride_table\": true"), "JSON:\n{json}");
        assert!(json.contains("\"sbuf_strides\""), "JSON:\n{json}");
        let reparsed = StageReflectionSidecar::parse_json(&json).expect("parse sidecar JSON");
        assert_eq!(reparsed.validate(), Vec::<String>::new());
        assert_eq!(
            reparsed.stages.get(&out.hash_fnv1a64).and_then(|s| s.sbuf_strides.as_ref()),
            Some(ss)
        );
    }
}
