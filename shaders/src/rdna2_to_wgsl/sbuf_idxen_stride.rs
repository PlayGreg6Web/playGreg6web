//! Per-`ResourceKey` structured-buffer stride inference for `idxen` MUBUF / MTBUF ops.
//!
//! On AMD RDNA2 (GFX10.3), `buffer_load_*` / `buffer_store_*` / `buffer_atomic_*` /
//! `tbuffer_*` with `idxen=1` computes:
//!   `byte_addr = vindex * V#.STRIDE + (offen ? voffset : 0) + soffset + inst_offset`.
//!
//! Because static WebGPU `var<storage> sbuf: array<u32>` bindings do not carry `V#.STRIDE` in
//! the buffer type, computing `elem_stride` per-instruction from `buf_op.elem_stride_bytes()`
//! (`4` for `dword`, `16` for `dwordx4`) corrupts every `idx >= 1` element of any
//! `StructuredBuffer<S>` with `sizeof(S) > elem_width` (for example, 64-byte per-instance
//! transform structs loaded via `buffer_load_dwordx4 offset:0/16/32` + `buffer_load_dword
//! offset:48/52/56`, which previously mixed `idx * 16` and `idx * 4` on the same buffer).
//!
//! This pass inspects all `idxen` storage-buffer accesses per [`ResourceKey`] and infers the
//! common struct stride `align_up(max(offset + access_bytes), pow2_align)` across every
//! `idxen` load, store, and atomic targeting that buffer, while preserving single-element
//! typed/formatted buffers (`offset == 0`, narrowed `mubuf_format_width`, and single-op
//! sub-element-offset `MTBUF` format reads).

use std::collections::BTreeMap;

use crate::convert::ShaderStage;
use crate::rdna2::{Rdna2Detail, Rdna2Instruction};

use super::ir_state::{IrEmitter, align_up};
use super::isa_helpers::{
    ProgramPlan, ResourceKey, StorageBufOpKind, StorageDispatch, mubuf_atomic_op, mubuf_storage_op,
    mtbuf_storage_op,
};
use super::mem_buffer_lds::MtbufLayout;

#[derive(Clone, Copy, Debug)]
struct IdxenStrideAcc {
    access_count: u32,
    max_end: u32,
    max_offset: u16,
    min_width: u32,
    max_width: u32,
    has_aligned_16: bool,
    has_aligned_8: bool,
    any_mtbuf: bool,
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
        };
        acc.record(offset, width, is_mtbuf);
        acc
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
        let align = if self.has_aligned_16 {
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

/// Analyze all `idxen` storage-buffer accesses in `active` and return the inferred struct
/// byte stride per [`ResourceKey`] for structured buffers with multiple fields or non-zero
/// field offsets.
pub(super) fn analyze_sbuf_idxen_strides(
    plan: &ProgramPlan,
    active: &[Rdna2Instruction],
    mubuf_format_narrow_insts: &BTreeMap<usize, u8>,
) -> BTreeMap<ResourceKey, u32> {
    let mut acc_map: BTreeMap<ResourceKey, IdxenStrideAcc> = BTreeMap::new();
    for (inst_idx, inst) in active.iter().enumerate() {
        if plan.rodata_buf_loads.contains_key(&inst_idx)
            || mubuf_format_narrow_insts.contains_key(&inst_idx)
        {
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
                let width = if let Some(buf_op) = mubuf_storage_op(op) {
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
    acc_map
        .into_iter()
        .filter_map(|(k, acc)| acc.finalize().map(|s| (k, s)))
        .collect()
}

impl IrEmitter {
    /// Resolve the `idxen` element byte stride for a storage-buffer load/store.
    #[inline]
    pub(super) fn resolve_sbuf_idxen_stride(
        &self,
        inst_idx: usize,
        sbuf_key: Option<ResourceKey>,
        idxen: bool,
        mtbuf_layout: Option<MtbufLayout>,
        buf_op: StorageBufOpKind,
    ) -> u32 {
        if idxen
            && !self.mubuf_format_narrow_insts.contains_key(&inst_idx)
            && let Some(key) = sbuf_key
            && let Some(&stride) = self.sbuf_idxen_strides.get(&key)
        {
            return stride;
        }
        mtbuf_layout
            .map(MtbufLayout::byte_width)
            .unwrap_or_else(|| buf_op.elem_stride_bytes())
    }

    /// Resolve the `idxen` element byte stride for a storage-buffer atomic op.
    #[inline]
    pub(super) fn resolve_sbuf_idxen_atomic_stride(&self, key: ResourceKey, idxen: bool) -> u32 {
        if idxen
            && let Some(&stride) = self.sbuf_idxen_strides.get(&key)
        {
            return stride;
        }
        4
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{assert_naga_wgsl_valid, enc_sopp, words_to_bytes};
    use super::super::{Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl};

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
        // All loads MUST share `idx * 64u` (`<< 6u`), never mixing `<< 4u` and `<< 2u`.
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
            out.wgsl.contains("<< 6u") || out.wgsl.contains("* 64u"),
            "expected 64-byte struct stride (`<< 6u` or `* 64u`) in WGSL:\n{}",
            out.wgsl
        );
        assert!(
            !out.wgsl.contains("<< 4u") && !out.wgsl.contains("* 16u"),
            "must NOT emit mismatched 16-byte stride for dwordx4:\n{}",
            out.wgsl
        );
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
}
