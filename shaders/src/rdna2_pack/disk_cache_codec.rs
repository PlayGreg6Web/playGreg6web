//! Compact binary encoding of one cached stage translation ([`TranslatedStageData`]) for the
//! per-shader disk cache (`disk_cache.rs`, ROADMAP B1).
//!
//! Structs are destructured without `..`, so adding a field to any cached type fails to compile
//! here until the codec carries it. Every value round-trips exactly (unit tests in
//! `disk_cache_tests.rs`); a decode that does not consume its input exactly is a cache miss.

use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

use crate::binding_pack::BindingPackStats;
use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, DynHeapBinding,
    LaneIndexedHeapSource, MeshOutputLayout, StageDynHeap, WgslBindingInfo, WgslBindingSource,
    WgslStageParamInfo, WgslVertexInputInfo,
};
use crate::reflect::{
    RoPackEntry, RtAddressSource, RtAddressSourceKind, SbufStrideEntry, SbufStrideTarget,
    SidecarBindingKind, SidecarBindingSource, StSpillEntry, StageRoPack, StageSbufStrides,
    StageStSpill, TexBankKind,
};

use super::batch::TranslatedStageData;

pub(super) struct Dec<'a> {
    buf: &'a [u8],
}

impl<'a> Dec<'a> {
    pub(super) fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.buf.len() < n {
            return None;
        }
        let (head, rest) = self.buf.split_at(n);
        self.buf = rest;
        Some(head)
    }
}

pub(super) trait Codec: Sized {
    fn enc(&self, out: &mut Vec<u8>);
    fn dec(d: &mut Dec<'_>) -> Option<Self>;
}

macro_rules! codec_int {
    ($($ty:ty),*) => {$(
        impl Codec for $ty {
            fn enc(&self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn dec(d: &mut Dec<'_>) -> Option<Self> {
                Some(<$ty>::from_le_bytes(d.take(size_of::<$ty>())?.try_into().ok()?))
            }
        }
    )*};
}
codec_int!(u8, u32, u64);

impl Codec for usize {
    fn enc(&self, out: &mut Vec<u8>) {
        (*self as u64).enc(out);
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        usize::try_from(u64::dec(d)?).ok()
    }
}

impl Codec for bool {
    fn enc(&self, out: &mut Vec<u8>) {
        out.push(u8::from(*self));
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        match u8::dec(d)? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

impl Codec for String {
    fn enc(&self, out: &mut Vec<u8>) {
        self.len().enc(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        let len = usize::dec(d)?;
        String::from_utf8(d.take(len)?.to_vec()).ok()
    }
}

/// `&'static str` reflection tags (`"uniform"`, `"2d"`, ...) come back interned: the vocabulary is a
/// few dozen fixed names, so each distinct one is leaked once per process.
impl Codec for &'static str {
    fn enc(&self, out: &mut Vec<u8>) {
        self.len().enc(out);
        out.extend_from_slice(self.as_bytes());
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        static INTERNED: OnceLock<Mutex<BTreeSet<&'static str>>> = OnceLock::new();
        let len = usize::dec(d)?;
        let s = std::str::from_utf8(d.take(len)?).ok()?;
        let mut set = INTERNED.get_or_init(Default::default).lock().ok()?;
        if let Some(&known) = set.get(s) {
            return Some(known);
        }
        let leaked: &'static str = Box::leak(s.to_owned().into_boxed_str());
        set.insert(leaked);
        Some(leaked)
    }
}

impl<T: Codec> Codec for Option<T> {
    fn enc(&self, out: &mut Vec<u8>) {
        match self {
            None => out.push(0),
            Some(v) => {
                out.push(1);
                v.enc(out);
            }
        }
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        match u8::dec(d)? {
            0 => Some(None),
            1 => Some(Some(T::dec(d)?)),
            _ => None,
        }
    }
}

impl<T: Codec> Codec for Vec<T> {
    fn enc(&self, out: &mut Vec<u8>) {
        self.len().enc(out);
        for v in self {
            v.enc(out);
        }
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        let len = usize::dec(d)?;
        // Every element takes at least one byte: a corrupt length cannot over-allocate.
        if len > d.buf.len() {
            return None;
        }
        (0..len).map(|_| T::dec(d)).collect()
    }
}

impl Codec for [u32; 4] {
    fn enc(&self, out: &mut Vec<u8>) {
        for v in self {
            v.enc(out);
        }
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        Some([u32::dec(d)?, u32::dec(d)?, u32::dec(d)?, u32::dec(d)?])
    }
}

macro_rules! codec_struct {
    ($ty:ty { $($field:ident),* $(,)? }) => {
        impl Codec for $ty {
            fn enc(&self, out: &mut Vec<u8>) {
                let Self { $($field),* } = self;
                $( $field.enc(out); )*
            }
            fn dec(d: &mut Dec<'_>) -> Option<Self> {
                Some(Self { $($field: Codec::dec(d)?),* })
            }
        }
    };
}

/// Fieldless enums as one tag byte, in declaration order.
macro_rules! codec_unit_enum {
    ($ty:ident { $($variant:ident = $tag:literal),* $(,)? }) => {
        impl Codec for $ty {
            fn enc(&self, out: &mut Vec<u8>) {
                out.push(match self { $($ty::$variant => $tag),* });
            }
            fn dec(d: &mut Dec<'_>) -> Option<Self> {
                match u8::dec(d)? { $($tag => Some($ty::$variant),)* _ => None }
            }
        }
    };
}

codec_unit_enum!(ShaderStage { Vertex = 1, Fragment = 2, Compute = 3 });
codec_unit_enum!(DynHeapBinding { Meta = 0, Arena = 1, Ctx = 2, Arena1 = 3, Arena2 = 4, Arena3 = 5 });
codec_unit_enum!(RtAddressSourceKind { RootParam = 0, RootConstants = 1, UserData = 2 });
codec_unit_enum!(SidecarBindingKind {
    Uniform = 0,
    Storage = 1,
    ReadOnlyStorage = 2,
    Texture = 3,
    StorageTexture = 4,
    Sampler = 5,
    ComparisonSampler = 6,
});

codec_struct!(TranslatedStageData {
    stage, wgsl, entry_point, naga_validated, translated_op_count, unsupported_op_count,
    vertex_input_mode, bindings, vertex_inputs, input_locations, active_input_locations,
    output_locations, vs_outputs, ps_inputs, mesh_output, rt_arena, address_sources, ro_pack,
    st_spill, sbuf_strides, dyn_heap, rt_prelude_version, bvh_ops, raw_address, atomic64, rect_list_expanded,
    binding_pack, barriers_split, barriers_dropped,
});
codec_struct!(WgslBindingInfo {
    group, binding, kind, name, view_dimension, storage_format, min_binding_size_bytes,
    highest_vec4_offset, source, unresolved_reason, sample_type,
});
codec_struct!(WgslVertexInputInfo {
    location, vb_slot, byte_offset, components, component_type, fetch_format, positional,
});
codec_struct!(WgslStageParamInfo { semantic_reg, location, mask });
codec_struct!(MeshOutputLayout { max_vertices, max_primitives, vertex_words, root_len_phase });
codec_struct!(RtAddressSource { kind, index, dword, extent, bvh_root });
codec_struct!(StageRoPack { group, binding, entries, direct });
codec_struct!(RoPackEntry { slot, kind, min_binding_size_bytes, source });
codec_struct!(StageStSpill { group, binding, entries });
codec_struct!(StSpillEntry { slot, view_dimension, storage_format, source });
codec_struct!(StageSbufStrides { group, binding, entries });
codec_struct!(SbufStrideEntry { slot, target });
impl Codec for SbufStrideTarget {
    fn enc(&self, out: &mut Vec<u8>) {
        match *self {
            Self::Binding(b) => { out.push(0); b.enc(out); }
            Self::RoPackSlot(r) => { out.push(1); r.enc(out); }
        }
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        match u8::dec(d)? {
            0 => Some(Self::Binding(u32::dec(d)?)),
            1 => Some(Self::RoPackSlot(u32::dec(d)?)),
            _ => None,
        }
    }
}
codec_struct!(StageDynHeap { bases, words, buffers });
codec_struct!(BindingPackStats {
    dead_bindings_pruned, duplicate_bindings_folded, cbv_merged_into_storage,
    uniform_promoted_to_storage,
});
codec_struct!(CbvRootIndexOffset { user_sgpr, stride });
codec_struct!(CbvDwordSource { cbv, byte_offset, bit_offset, mask, index_offset });
codec_struct!(CbvIndexedHeapSource {
    cbv, byte_offset, shift, bit_offset, mask, stride, index_offset,
});
codec_struct!(LaneIndexedHeapSource { max_count, shift, stride, window_base });

impl Codec for CbvRefSource {
    fn enc(&self, out: &mut Vec<u8>) {
        match *self {
            Self::RootDescriptor { user_sgpr } => {
                out.push(0);
                user_sgpr.enc(out);
            }
            Self::Table { user_sgpr, table_byte_offset } => {
                out.push(1);
                user_sgpr.enc(out);
                table_byte_offset.enc(out);
            }
            Self::RootConstants { user_sgpr } => {
                out.push(2);
                user_sgpr.enc(out);
            }
        }
    }
    fn dec(d: &mut Dec<'_>) -> Option<Self> {
        Some(match u8::dec(d)? {
            0 => Self::RootDescriptor { user_sgpr: u32::dec(d)? },
            1 => Self::Table { user_sgpr: u32::dec(d)?, table_byte_offset: u32::dec(d)? },
            2 => Self::RootConstants { user_sgpr: u32::dec(d)? },
            _ => return None,
        })
    }
}

/// `(base_user_sgpr, stride, index_user_sgpr, index_shift)` of the `SamplerHeap` / `ResourceHeap` variants.
type HeapFields = (u32, u32, u32, u32);

fn enc_heap(out: &mut Vec<u8>, (a, b, c, e): HeapFields) {
    for v in [a, b, c, e] {
        v.enc(out);
    }
}

fn dec_heap(d: &mut Dec<'_>) -> Option<HeapFields> {
    Some((u32::dec(d)?, u32::dec(d)?, u32::dec(d)?, u32::dec(d)?))
}

fn enc_with_cbv<H: Codec>(out: &mut Vec<u8>, heap: &H, off: &CbvDwordSource, stride: u32) {
    heap.enc(out);
    off.enc(out);
    stride.enc(out);
}

fn dec_with_cbv<H: Codec>(d: &mut Dec<'_>) -> Option<(H, CbvDwordSource, u32)> {
    Some((H::dec(d)?, CbvDwordSource::dec(d)?, u32::dec(d)?))
}

/// Tags shared by [`WgslBindingSource`] and [`SidecarBindingSource`] for their common variants.
macro_rules! codec_binding_source {
    ($ty:ident, $out:ident, $d:ident { $($own:tt)* } { $($own_dec:tt)* }) => {
        impl Codec for $ty {
            fn enc(&self, $out: &mut Vec<u8>) {
                match self {
                    Self::Table { user_sgpr, table_byte_offset } => {
                        $out.push(0);
                        user_sgpr.enc($out);
                        table_byte_offset.enc($out);
                    }
                    Self::RootConstants { user_sgpr } => {
                        $out.push(1);
                        user_sgpr.enc($out);
                    }
                    Self::RootDescriptor { user_sgpr, table_byte_offset } => {
                        $out.push(2);
                        user_sgpr.enc($out);
                        table_byte_offset.enc($out);
                    }
                    Self::StaticSampler { index } => {
                        $out.push(3);
                        index.enc($out);
                    }
                    Self::InlineSampler { sdwords } => {
                        $out.push(4);
                        sdwords.enc($out);
                    }
                    Self::SamplerHeap { base_user_sgpr, stride, index_user_sgpr, index_shift } => {
                        $out.push(5);
                        enc_heap($out, (*base_user_sgpr, *stride, *index_user_sgpr, *index_shift));
                    }
                    Self::ResourceHeap { base_user_sgpr, stride, index_user_sgpr, index_shift } => {
                        $out.push(6);
                        enc_heap($out, (*base_user_sgpr, *stride, *index_user_sgpr, *index_shift));
                    }
                    Self::CbvIndexedResourceHeap(h) => {
                        $out.push(7);
                        h.enc($out);
                    }
                    Self::CbvIndexedSamplerHeap(h) => {
                        $out.push(8);
                        h.enc($out);
                    }
                    Self::Cbv2IndexedResourceHeap { heap, cbv_index_offset, cbv_index_stride } => {
                        $out.push(9);
                        enc_with_cbv($out, heap, cbv_index_offset, *cbv_index_stride);
                    }
                    Self::Cbv2IndexedSamplerHeap { heap, cbv_index_offset, cbv_index_stride } => {
                        $out.push(10);
                        enc_with_cbv($out, heap, cbv_index_offset, *cbv_index_stride);
                    }
                    Self::LaneIndexedResourceHeap(h) => {
                        $out.push(11);
                        h.enc($out);
                    }
                    Self::LaneIndexedSamplerHeap(h) => {
                        $out.push(12);
                        h.enc($out);
                    }
                    Self::LaneIndexedResourceHeapWithCbvOffset { heap, cbv_index_offset, cbv_index_stride } => {
                        $out.push(13);
                        enc_with_cbv($out, heap, cbv_index_offset, *cbv_index_stride);
                    }
                    Self::LaneIndexedSamplerHeapWithCbvOffset { heap, cbv_index_offset, cbv_index_stride } => {
                        $out.push(14);
                        enc_with_cbv($out, heap, cbv_index_offset, *cbv_index_stride);
                    }
                    Self::RoPack => $out.push(15),
                    Self::StSpill => $out.push(16),
                    Self::CubeArrayLut => $out.push(19),
                    Self::SbufStrideTable => $out.push(22),
                    Self::TexBankLut(k) => { $out.push(20); $out.push(k.to_u8()); }
                    Self::TexBankSlot { kind, slot } => { $out.push(21); $out.push(kind.to_u8()); slot.enc($out); }
                    $($own)*
                }
            }
            fn dec($d: &mut Dec<'_>) -> Option<Self> {
                Some(match u8::dec($d)? {
                    0 => Self::Table { user_sgpr: u32::dec($d)?, table_byte_offset: u32::dec($d)? },
                    1 => Self::RootConstants { user_sgpr: u32::dec($d)? },
                    2 => Self::RootDescriptor {
                        user_sgpr: u32::dec($d)?,
                        table_byte_offset: Option::dec($d)?,
                    },
                    3 => Self::StaticSampler { index: u32::dec($d)? },
                    4 => Self::InlineSampler { sdwords: Codec::dec($d)? },
                    5 => {
                        let (base_user_sgpr, stride, index_user_sgpr, index_shift) = dec_heap($d)?;
                        Self::SamplerHeap { base_user_sgpr, stride, index_user_sgpr, index_shift }
                    }
                    6 => {
                        let (base_user_sgpr, stride, index_user_sgpr, index_shift) = dec_heap($d)?;
                        Self::ResourceHeap { base_user_sgpr, stride, index_user_sgpr, index_shift }
                    }
                    7 => Self::CbvIndexedResourceHeap(Codec::dec($d)?),
                    8 => Self::CbvIndexedSamplerHeap(Codec::dec($d)?),
                    9 => {
                        let (heap, cbv_index_offset, cbv_index_stride) = dec_with_cbv($d)?;
                        Self::Cbv2IndexedResourceHeap { heap, cbv_index_offset, cbv_index_stride }
                    }
                    10 => {
                        let (heap, cbv_index_offset, cbv_index_stride) = dec_with_cbv($d)?;
                        Self::Cbv2IndexedSamplerHeap { heap, cbv_index_offset, cbv_index_stride }
                    }
                    11 => Self::LaneIndexedResourceHeap(Codec::dec($d)?),
                    12 => Self::LaneIndexedSamplerHeap(Codec::dec($d)?),
                    13 => {
                        let (heap, cbv_index_offset, cbv_index_stride) = dec_with_cbv($d)?;
                        Self::LaneIndexedResourceHeapWithCbvOffset { heap, cbv_index_offset, cbv_index_stride }
                    }
                    14 => {
                        let (heap, cbv_index_offset, cbv_index_stride) = dec_with_cbv($d)?;
                        Self::LaneIndexedSamplerHeapWithCbvOffset { heap, cbv_index_offset, cbv_index_stride }
                    }
                    15 => Self::RoPack,
                    16 => Self::StSpill,
                    19 => Self::CubeArrayLut,
                    22 => Self::SbufStrideTable,
                    20 => Self::TexBankLut(TexBankKind::from_u8(u8::dec($d)?)?),
                    21 => Self::TexBankSlot { kind: TexBankKind::from_u8(u8::dec($d)?)?, slot: u32::dec($d)? },
                    $($own_dec)*
                    _ => return None,
                })
            }
        }
    };
}

codec_binding_source!(WgslBindingSource, out, d {
    Self::IndexChain(name) => {
        out.push(17);
        name.enc(out);
    }
    Self::DynHeap(b) => {
        out.push(18);
        b.enc(out);
    }
} {
    17 => Self::IndexChain(Codec::dec(d)?),
    18 => Self::DynHeap(Codec::dec(d)?),
});

codec_binding_source!(SidecarBindingSource, out, d {
    Self::RtArena => out.push(17),
    Self::Unresolved { reason } => {
        out.push(18);
        reason.enc(out);
    }
} {
    17 => Self::RtArena,
    18 => Self::Unresolved { reason: Option::dec(d)? },
});
