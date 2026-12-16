//! Lowers read-only buffer loads through a V# the origin analysis left `dynamic_offset_unbounded` to
//! the runtime's dynamic descriptor heap view (`runtime/gpu/dyn_heap_bridge.h`, #2419, ROADMAP N2/N4)
//! instead of a zero dummy binding: the GPU-driven cull stages pick their buffers per workgroup from
//! heap indices in buffer memory, which no per-draw index chain (`index_chain.rs`) can express.
//! Native packs only ([`Rdna2TranslateOptions::dyn_heap`], `pack-rdna2 --target native`); compute,
//! mesh-compute, and RT-arena compute stages (group 3 bindings 24..29 are disjoint from ms_out=0,
//! ro_pack=5, st_spill=6, and rt_arena=16..21).
//!
//! * `s_load_dword*` from a root-descriptor CBV whose user SGPR is also a descriptor heap / table
//!   base in the stage (today a 256-byte `root_descriptor` uniform clamped to 64 dwords) reads the
//!   heap words through `pg6_dyn_word(k, byte_offset)`; the loaded V# words stay run-time values.
//! * `s_buffer_load_dword*` and MUBUF `buffer_load_*` (dwords, bytes, shorts) through an unresolved
//!   `dynamic_offset_unbounded` V# resolve that V# (`pg6_dyn_resolve`) and read the arena
//!   (`pg6_dyn_load32`), with raw-buffer out-of-bounds-zero semantics.
//! * The unresolved bindings become unreferenced and are pruned; the stage gets the three group-3
//!   bindings and a stage-level `dyn_heap` block in its reflection.
//!
//! The emitter calls `pg6_dyn_*_stub` placeholder functions so the module validates in Naga; after
//! WGSL emission the stubs are stripped and the runtime prelude text ([`DYN_HEAP_PRELUDE_WGSL`], a
//! copy of `runtime/gpu/dyn_heap_arena.cpp` `kPreludeWgsl`) is inlined, so the loader prepends nothing.
//!
//! [`Rdna2TranslateOptions::dyn_heap`]: super::types::Rdna2TranslateOptions::dyn_heap

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use naga::{
    BinaryOperator, Expression, Function, FunctionArgument, FunctionResult, Handle, ScalarKind, Span,
    Statement,
};

use super::ir_state::IrEmitter;
use super::isa_helpers::{CbvKey, ProgramPlan, ResourceKey, StorageBufOpKind, checked_sgpr_reg};
use super::types::{WgslBindingInfo, WgslBindingSource};
use super::unresolved_reason::UnresolvedReason;
use crate::binding_pack::StageBindingLimits;

/// Copy of the runtime-owned prelude (`runtime/gpu/dyn_heap_arena.cpp` `kPreludeWgsl`, v1).
pub const DYN_HEAP_PRELUDE_WGSL: &str = r#"// playgta6 dynamic descriptor heap prelude v1 (docs/DYNAMIC_DESCRIPTOR_ABI.md)
struct Pg6DynCtx {
    base_byte: array<vec4<u32>, 2>,
}
@group(3) @binding(24) var<storage, read> pg6_dyn_meta: array<u32>;
@group(3) @binding(25) var<storage, read> pg6_dyn_arena: array<u32>;
@group(3) @binding(26) var<uniform> pg6_dyn_ctx: Pg6DynCtx;
@group(3) @binding(27) var<storage, read> pg6_dyn_arena1: array<u32>;
@group(3) @binding(28) var<storage, read> pg6_dyn_arena2: array<u32>;
@group(3) @binding(29) var<storage, read> pg6_dyn_arena3: array<u32>;

// Dword at byte_off past the table (or heap start) the stage's base `base_id` names; 0 outside the heap.
fn pg6_dyn_word(base_id: u32, byte_off: u32) -> u32 {
    let ok_b = base_id < 8u;
    let bi = min(base_id, 7u);
    let w = (pg6_dyn_ctx.base_byte[bi >> 2u][bi & 3u] + byte_off) >> 2u;
    let ok_w = ok_b && (w < pg6_dyn_meta[2u] * 8u);
    let mlen = max(arrayLength(&pg6_dyn_meta), 1u) - 1u;
    return select(0u, pg6_dyn_meta[min(pg6_dyn_meta[3u] + w, mlen)], ok_w);
}

fn pg6_dyn_vsharp_bytes(vs: vec4<u32>) -> u32 {
    let stride = (vs.y >> 16u) & 0x3fffu;
    // num_records * stride saturated to u32 without a division: `0xffffffffu / stride` made
    // NVIDIA's D3D12 compiler fail the cull pipelines with E_OUTOFMEMORY. stride < 2^14, so
    // neither partial product overflows.
    let structured = stride != 0u && ((vs.w >> 28u) & 3u) != 3u;
    let hi = (vs.z >> 16u) * stride;
    let lo = (vs.z & 0xffffu) * stride;
    let ovf = (hi >> 16u) != 0u || (hi << 16u) > 0xffffffffu - lo;
    let sbytes = select((hi << 16u) + lo, 0xffffffffu, ovf);
    return select(vs.z, sbytes, structured);
}

// (arena byte offset, valid bytes) of the buffer a V# names; (0, 0) when its base is not resident.
fn pg6_dyn_resolve(vs: vec4<u32>) -> vec2<u32> {
    let lo = vs.x;
    let hi = vs.y & 0xffffu;
    let rdw = pg6_dyn_meta[5u];
    var first = 0u;
    var count = pg6_dyn_meta[4u];
    let mlen = max(arrayLength(&pg6_dyn_meta), 1u) - 1u;
    loop {
        if (count == 0u) {
            break;
        }
        let step = count >> 1u;
        let i = first + step;
        let base_i = rdw + i * 4u;
        let rlo = pg6_dyn_meta[min(base_i, mlen)];
        let rhi = pg6_dyn_meta[min(base_i + 1u, mlen)];
        let le = rhi < hi || (rhi == hi && rlo <= lo);
        first = select(first, i + 1u, le);
        count = select(step, count - step - 1u, le);
    }
    let has_f = first != 0u;
    let r = rdw + select(0u, first - 1u, has_f) * 4u;
    let rlo = pg6_dyn_meta[min(r, mlen)];
    let rhi = pg6_dyn_meta[min(r + 1u, mlen)];
    let bytes = pg6_dyn_meta[min(r + 2u, mlen)];
    let aoff = pg6_dyn_meta[min(r + 3u, mlen)];
    let dlo = lo - rlo;
    let dhi = hi - rhi - select(0u, 1u, lo < rlo);
    let ok = has_f && dhi == 0u && dlo < bytes;
    return select(vec2<u32>(0u, 0u), vec2<u32>(aoff + dlo, min(bytes - dlo, pg6_dyn_vsharp_bytes(vs))), ok);
}

// Dword at byte_off of a resolved buffer; 0 out of bounds (raw-buffer OOB semantics).
// Bits 31:30 of r.x encode the 4 arenas (bit 31 = bit 0, bit 30 = bit 1); each arena is <= 512 MiB
// so offset addition never carries into bit 30.
fn pg6_dyn_load32(r: vec2<u32>, byte_off: u32) -> u32 {
    let arena_id = ((r.x >> 31u) & 1u) | ((r.x >> 29u) & 2u);
    let idx = ((r.x & 0x3fffffffu) + byte_off) >> 2u;
    let ok = r.y >= 4u && byte_off <= r.y - 4u;
    switch (arena_id) {
        case 0u: {
            let alen = arrayLength(&pg6_dyn_arena);
            return select(0u, pg6_dyn_arena[min(idx, max(alen, 1u) - 1u)], ok && idx < alen);
        }
        case 1u: {
            let alen1 = arrayLength(&pg6_dyn_arena1);
            return select(0u, pg6_dyn_arena1[min(idx, max(alen1, 1u) - 1u)], ok && idx < alen1);
        }
        case 2u: {
            let alen2 = arrayLength(&pg6_dyn_arena2);
            return select(0u, pg6_dyn_arena2[min(idx, max(alen2, 1u) - 1u)], ok && idx < alen2);
        }
        default: {
            let alen3 = arrayLength(&pg6_dyn_arena3);
            return select(0u, pg6_dyn_arena3[min(idx, max(alen3, 1u) - 1u)], ok && idx < alen3);
        }
    }
}
"#;

/// One of the six dynamic descriptor heap view bindings (`runtime/gpu/dyn_heap_arena.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DynHeapBinding {
    /// `@binding(24)` `pg6_dyn_meta`: header, heap words, VA ranges.
    Meta,
    /// `@binding(25)` `pg6_dyn_arena`: resident buffer resources (arena 0, <= 512 MiB).
    Arena,
    /// `@binding(26)` `pg6_dyn_ctx`: per-dispatch table base byte offsets.
    Ctx,
    /// `@binding(27)` `pg6_dyn_arena1`: overflow resident buffer resources (arena 1, <= 512 MiB).
    Arena1,
    /// `@binding(28)` `pg6_dyn_arena2`: overflow resident buffer resources (arena 2, <= 512 MiB).
    Arena2,
    /// `@binding(29)` `pg6_dyn_arena3`: overflow resident buffer resources (arena 3, <= 512 MiB).
    Arena3,
}

impl DynHeapBinding {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Meta => "meta",
            Self::Arena => "arena",
            Self::Ctx => "ctx",
            Self::Arena1 => "arena1",
            Self::Arena2 => "arena2",
            Self::Arena3 => "arena3",
        }
    }

    pub const fn binding(self) -> u32 {
        match self {
            Self::Meta => 24,
            Self::Arena => 25,
            Self::Ctx => 26,
            Self::Arena1 => 27,
            Self::Arena2 => 28,
            Self::Arena3 => 29,
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "meta" => Some(Self::Meta),
            "arena" => Some(Self::Arena),
            "ctx" => Some(Self::Ctx),
            "arena1" => Some(Self::Arena1),
            "arena2" => Some(Self::Arena2),
            "arena3" => Some(Self::Arena3),
            _ => None,
        }
    }
}

/// Version of the `dyn_heap` reflection block and prelude (`dyn_heap::kMetaVersion`).
pub const DYN_HEAP_VERSION: u32 = 1;
/// Most table bases one stage can name (`pg6_dyn_ctx.base_byte`, `dyn_heap::kMaxBases`).
const MAX_BASES: usize = 8;

const STUB_WORD: &str = "pg6_dyn_word_stub";
const STUB_RESOLVE: &str = "pg6_dyn_resolve_stub";
const STUB_LOAD32: &str = "pg6_dyn_load32_stub";

/// Stage-level `dyn_heap` reflection block (`runtime/gpu/stage_reflection.h` `has_dyn_heap`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StageDynHeap {
    /// `bases[k]`: user SGPR the stage's descriptor word loads for base `k` start from.
    pub bases: Vec<u32>,
    /// The stage reads raw descriptor words (`pg6_dyn_word`).
    pub words: bool,
    /// The stage reads buffers through `pg6_dyn_resolve`.
    pub buffers: bool,
}

impl StageDynHeap {
    pub fn write_json(&self, out: &mut String) {
        let _ = write!(out, "{{\"version\": {DYN_HEAP_VERSION}, \"bases\": [");
        for (i, sgpr) in self.bases.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{{\"user_sgpr\": {sgpr}}}");
        }
        let _ = write!(
            out,
            "], \"words\": {}, \"buffers\": {}}}",
            self.words, self.buffers
        );
    }
}

/// What the emitter redirects to the dynamic heap view in one stage.
#[derive(Debug, Clone, Default)]
pub(super) struct DynHeapPlan {
    /// Root-descriptor CBV keys over a heap / table base SGPR -> base index `k`.
    word_bases: BTreeMap<CbvKey, u32>,
    bases: Vec<u32>,
    /// `s_buffer_load` CBV keys through an unresolved `dynamic_offset_unbounded` V#.
    buf_cbv_keys: BTreeSet<CbvKey>,
    /// Read-only MUBUF storage keys through an unresolved `dynamic_offset_unbounded` V#.
    buf_storage_keys: BTreeSet<ResourceKey>,
    /// Base `k` of the stage's only resource heap: a descriptor fetch the analysis suppressed (its
    /// V# feeds descriptor uses only) at a run-time offset loads its words from it, so the V#
    /// registers hold the real words for the redirected buffer loads.
    fetch_base: Option<u32>,
    used_words: bool,
    used_buffers: bool,
    fn_word: Option<Handle<Function>>,
    fn_resolve: Option<Handle<Function>>,
    fn_load32: Option<Handle<Function>>,
}

fn descriptor_base_sgpr(key: ResourceKey) -> Option<u32> {
    match key {
        ResourceKey::Table { user_sgpr, .. } => Some(user_sgpr),
        ResourceKey::ResourceHeap { base_user_sgpr, .. }
        | ResourceKey::SamplerHeap { base_user_sgpr, .. } => Some(base_user_sgpr),
        _ => None,
    }
}

fn source_base_sgpr(source: &WgslBindingSource) -> Option<u32> {
    match *source {
        WgslBindingSource::Table { user_sgpr, .. } => Some(user_sgpr),
        WgslBindingSource::ResourceHeap { base_user_sgpr, .. }
        | WgslBindingSource::SamplerHeap { base_user_sgpr, .. } => Some(base_user_sgpr),
        _ => None,
    }
}

/// Picks the loads to redirect, or `None` when the stage has no read-only buffer access through a
/// `dynamic_offset_unbounded` or `lane_indexed_resource_heap` V# (nothing changes for it).
pub(super) fn plan_dyn_heap(plan: &ProgramPlan) -> Option<DynHeapPlan> {
    // The runtime joins a dyn_heap stage on compute, mesh-compute, and RT-arena compute pipelines
    // (`stage_reflection.cpp`, `state_bridge.cpp`, `state_bridge_mesh_indirect.cpp`). Group 3 slots
    // are disjoint: ms_out=0, ro_pack=5, st_spill=6, rt_arena=16..21, dyn_heap=24..29.
    if plan.stage != crate::convert::ShaderStage::Compute {
        return None;
    }
    let is_dyn = |r: Option<&UnresolvedReason>| r == Some(&UnresolvedReason::DynamicOffsetUnbounded);
    let is_lane_res_key = |k: &ResourceKey| {
        matches!(
            k,
            ResourceKey::LaneIndexedResourceHeap(_)
                | ResourceKey::LaneIndexedResourceHeapWithCbvOffset { .. }
        )
    };
    let is_lane_res_src = |s: Option<&WgslBindingSource>| {
        matches!(
            s,
            Some(
                WgslBindingSource::LaneIndexedResourceHeap(_)
                    | WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { .. }
            )
        )
    };
    let buf_storage_keys: BTreeSet<ResourceKey> = plan
        .storage_buf_slots
        .iter()
        .filter(|s| {
            !s.writable
                && ((s.key.to_source().is_none()
                    && is_dyn(plan.storage_buf_unresolved_reasons.get(&s.key)))
                    || is_lane_res_key(&s.key))
        })
        .map(|s| s.key)
        .collect();
    let buf_cbv_keys: BTreeSet<CbvKey> = plan
        .cbv_slots
        .iter()
        .filter(|s| {
            (!plan.cbv_sources.contains_key(&s.key)
                && is_dyn(plan.cbv_unresolved_reasons.get(&s.key)))
                || is_lane_res_src(plan.cbv_sources.get(&s.key))
        })
        .map(|s| s.key)
        .collect();
    if buf_storage_keys.is_empty() && buf_cbv_keys.is_empty() {
        return None;
    }

    // User SGPRs that hold a descriptor heap or table base somewhere in the stage: a root-descriptor
    // "CBV" over one of them reads descriptor words, not constants.
    let mut desc_bases: BTreeSet<u32> = plan
        .storage_buf_slots
        .iter()
        .filter_map(|s| descriptor_base_sgpr(s.key))
        .collect();
    desc_bases.extend(plan.cbv_sources.values().filter_map(source_base_sgpr));
    desc_bases.extend(plan.tex_unresolved_reasons.keys().copied().filter_map(descriptor_base_sgpr));
    desc_bases.extend(plan.samp_unresolved_reasons.keys().copied().filter_map(descriptor_base_sgpr));

    let mut word_bases = BTreeMap::new();
    let mut bases: Vec<u32> = Vec::new();
    let heap_bases: BTreeSet<u32> = plan
        .storage_buf_slots
        .iter()
        .map(|s| s.key)
        .chain(plan.tex_unresolved_reasons.keys().copied())
        .chain(plan.storage_buf_unresolved_reasons.keys().copied())
        .filter_map(|k| match k {
            ResourceKey::ResourceHeap { base_user_sgpr, .. } => Some(base_user_sgpr),
            _ => None,
        })
        .chain(plan.cbv_sources.values().filter_map(|s| match *s {
            WgslBindingSource::ResourceHeap { base_user_sgpr, .. } => Some(base_user_sgpr),
            _ => None,
        }))
        .collect();
    let has_lane_heap = buf_storage_keys.iter().any(is_lane_res_key)
        || buf_cbv_keys
            .iter()
            .any(|k| is_lane_res_src(plan.cbv_sources.get(k)));
    let fetch_base = if heap_bases.len() == 1 {
        bases.push(*heap_bases.first().unwrap_or(&0));
        Some(0u32)
    } else if heap_bases.is_empty() && has_lane_heap {
        // SM 6.6 implicit CBV/SRV/UAV ResourceDescriptorHeap starts at byte offset 0 in pg6_dyn_meta.
        bases.push(0u32);
        Some(0u32)
    } else {
        None
    };
    for (key, source) in &plan.cbv_sources {
        let WgslBindingSource::RootDescriptor {
            user_sgpr,
            table_byte_offset: None,
        } = *source
        else {
            continue;
        };
        if !desc_bases.contains(&user_sgpr) {
            continue;
        }
        let k = match bases.iter().position(|&s| s == user_sgpr) {
            Some(k) => k,
            None if bases.len() < MAX_BASES => {
                bases.push(user_sgpr);
                bases.len() - 1
            }
            None => continue,
        };
        word_bases.insert(*key, k as u32);
    }
    Some(DynHeapPlan {
        word_bases,
        bases,
        buf_cbv_keys,
        buf_storage_keys,
        fetch_base,
        ..DynHeapPlan::default()
    })
}

/// Gives every SGPR an SMEM load writes, and every V# quad a buffer access reads, a local: the
/// redirected loads read the V# words from registers the plan would otherwise leave out (the
/// descriptor registers of suppressed fetches).
pub(super) fn reserve_dyn_sgprs(plan: &mut ProgramPlan, active: &[crate::rdna2::Rdna2Instruction]) {
    use crate::rdna2::Rdna2Detail;
    let mut add = |first: u8, count: u8| {
        for k in 0..count {
            if let Some(r) = checked_sgpr_reg(first, k)
                && r <= 105
            {
                plan.sgprs.insert(r);
            }
        }
    };
    for inst in active {
        match inst.detail {
            Rdna2Detail::Smem { op, sdata, sbase, .. } => {
                if let Some(n) = super::isa_helpers::smem_load_dword_count(op) {
                    add(sdata, n);
                }
                if is_smem_buffer_load(op) {
                    add(sbase.saturating_mul(2), 4);
                }
            }
            Rdna2Detail::Mubuf { srsrc, .. } => add(srsrc.saturating_mul(4), 4),
            _ => {}
        }
    }
}

impl DynHeapPlan {
    /// The reflection block, `None` when no load was redirected.
    pub(super) fn stage_block(&self) -> Option<StageDynHeap> {
        (self.used_words || self.used_buffers).then(|| StageDynHeap {
            bases: if self.used_words { self.bases.clone() } else { Vec::new() },
            words: self.used_words,
            buffers: self.used_buffers,
        })
    }
}

/// The six runtime-provided bindings of a stage with a `dyn_heap` block.
pub(super) fn dyn_heap_bindings() -> Vec<WgslBindingInfo> {
    [
        (DynHeapBinding::Meta, "read-only-storage", "pg6_dyn_meta", None),
        (DynHeapBinding::Arena, "read-only-storage", "pg6_dyn_arena", None),
        (DynHeapBinding::Ctx, "uniform", "pg6_dyn_ctx", Some(32)),
        (DynHeapBinding::Arena1, "read-only-storage", "pg6_dyn_arena1", None),
        (DynHeapBinding::Arena2, "read-only-storage", "pg6_dyn_arena2", None),
        (DynHeapBinding::Arena3, "read-only-storage", "pg6_dyn_arena3", None),
    ]
    .into_iter()
    .map(|(part, kind, name, min_bytes)| WgslBindingInfo {
        group: 3,
        binding: part.binding(),
        kind,
        name: name.to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: min_bytes,
        highest_vec4_offset: min_bytes.map(|_| 1),
        source: Some(WgslBindingSource::DynHeap(part)),
        unresolved_reason: None,
        sample_type: None,
    })
    .collect()
}

/// Reserves `dyn_heap`'s 5 storage + 1 uniform slots before binding compaction so `ro_pack`,
/// `ro_pack.direct`, and UB promotion leave headroom for group 3 without overflowing or falling back.
pub(super) const fn compact_limits(limits: StageBindingLimits, active: bool) -> StageBindingLimits {
    if !active {
        return limits;
    }
    StageBindingLimits {
        max_storage_buffers: limits.max_storage_buffers.saturating_sub(5),
        max_uniform_buffers: limits.max_uniform_buffers.saturating_sub(1),
        ..limits
    }
}

/// `true` when the stage still fits `limits` once the six bindings (plus `ms_out` when mesh,
/// `rt_arena` when RT, and any `ro_pack.direct` alternates emitted outside `bindings`) are added.
pub(super) fn fits_limits(
    bindings: &[WgslBindingInfo],
    ro_pack_direct_count: usize,
    limits: StageBindingLimits,
    has_mesh_output: bool,
    has_rt_arena: bool,
) -> bool {
    let storage = bindings
        .iter()
        .filter(|b| b.kind.contains("storage") && !b.kind.contains("texture"))
        .count();
    let uniform = bindings.iter().filter(|b| b.kind == "uniform").count();
    let rt_storage = if has_rt_arena {
        crate::binding_pack::RT_ARENA_STORAGE_BUFFER_COUNT
    } else {
        0
    };
    storage + ro_pack_direct_count + 5 + usize::from(has_mesh_output) + rt_storage
        <= limits.max_storage_buffers
        && uniform < limits.max_uniform_buffers
}

/// Strips the `pg6_dyn_*_stub` definitions, points the calls at the prelude and inlines it.
pub(super) fn finish_dyn_heap_wgsl(wgsl_body: &str) -> String {
    let stripped = super::wgsl_emit::strip_stub_definitions(
        wgsl_body,
        &["fn pg6_dyn_word_stub(", "fn pg6_dyn_resolve_stub(", "fn pg6_dyn_load32_stub("],
    );
    let renamed = stripped
        .replace("pg6_dyn_word_stub(", "pg6_dyn_word(")
        .replace("pg6_dyn_resolve_stub(", "pg6_dyn_resolve(")
        .replace("pg6_dyn_load32_stub(", "pg6_dyn_load32(");
    let mut out = String::with_capacity(DYN_HEAP_PRELUDE_WGSL.len() + renamed.len() + 1);
    out.push_str(DYN_HEAP_PRELUDE_WGSL);
    out.push('\n');
    out.push_str(&renamed);
    out
}

/// SMEM `s_load_dword*` (base pointer loads).
const fn is_smem_pointer_load(op: u8) -> bool {
    op <= 0x04
}

/// SMEM `s_buffer_load_dword*` (V# loads).
const fn is_smem_buffer_load(op: u8) -> bool {
    matches!(op, 0x08..=0x0C)
}

impl IrEmitter {
    fn dyn_stub(&mut self, name: &'static str, args: &[(&str, Handle<naga::Type>)], ret: Handle<naga::Type>) -> Handle<Function> {
        let mut f = Function {
            name: Some(name.to_string()),
            arguments: args
                .iter()
                .map(|&(n, ty)| FunctionArgument {
                    name: Some(n.to_string()),
                    ty,
                    binding: None,
                })
                .collect(),
            result: Some(FunctionResult { ty: ret, binding: None }),
            ..Function::default()
        };
        let zero = f.expressions.append(Expression::ZeroValue(ret), Span::UNDEFINED);
        f.body.push(Statement::Return { value: Some(zero) }, Span::UNDEFINED);
        self.module.functions.append(f, Span::UNDEFINED)
    }

    fn dyn_call(&mut self, function: Handle<Function>, arguments: Vec<Handle<Expression>>) -> Handle<Expression> {
        let res = self
            .func
            .expressions
            .append(Expression::CallResult(function), Span::UNDEFINED);
        self.func.body.push(
            Statement::Call {
                function,
                arguments,
                result: Some(res),
            },
            Span::UNDEFINED,
        );
        res
    }

    fn dyn_word(&mut self, base: u32, byte_off: Handle<Expression>) -> Handle<Expression> {
        let u32_ty = self.types.u32_ty;
        let f = match self.dyn_heap.as_ref().and_then(|d| d.fn_word) {
            Some(f) => f,
            None => {
                let f = self.dyn_stub(STUB_WORD, &[("base_id", u32_ty), ("byte_off", u32_ty)], u32_ty);
                if let Some(d) = self.dyn_heap.as_mut() {
                    d.fn_word = Some(f);
                }
                f
            }
        };
        let base = self.lit_u32(base);
        self.dyn_call(f, vec![base, byte_off])
    }

    /// `(pg6_dyn_resolve(vs), vs)` for the V# in SGPRs `first..first + 4`.
    fn dyn_resolve_sgprs(&mut self, first: u8) -> (Handle<Expression>, Handle<Expression>) {
        let vec4_ty = self.vec4_u32_ty();
        let vec2_ty = self.vec2_u32_ty();
        let components = (0..4u8)
            .map(|k| match checked_sgpr_reg(first, k) {
                Some(r) => self.load_sgpr_u32(r),
                None => self.lit_u32(0),
            })
            .collect();
        let vs = self.emit_expr(Expression::Compose {
            ty: vec4_ty,
            components,
        });
        let f = match self.dyn_heap.as_ref().and_then(|d| d.fn_resolve) {
            Some(f) => f,
            None => {
                let f = self.dyn_stub(STUB_RESOLVE, &[("vs", vec4_ty)], vec2_ty);
                if let Some(d) = self.dyn_heap.as_mut() {
                    d.fn_resolve = Some(f);
                }
                f
            }
        };
        (self.dyn_call(f, vec![vs]), vs)
    }

    pub(super) fn dyn_load32(&mut self, resolved: Handle<Expression>, byte_off: Handle<Expression>) -> Handle<Expression> {
        let u32_ty = self.types.u32_ty;
        let vec2_ty = self.vec2_u32_ty();
        let f = match self.dyn_heap.as_ref().and_then(|d| d.fn_load32) {
            Some(f) => f,
            None => {
                let f = self.dyn_stub(STUB_LOAD32, &[("r", vec2_ty), ("byte_off", u32_ty)], u32_ty);
                if let Some(d) = self.dyn_heap.as_mut() {
                    d.fn_load32 = Some(f);
                }
                f
            }
        };
        self.dyn_call(f, vec![resolved, byte_off])
    }

    fn dyn_add_lit(&mut self, base: Handle<Expression>, add: u32) -> Handle<Expression> {
        if add == 0 {
            return base;
        }
        let lit = self.lit_u32(add);
        self.emit_bin(BinaryOperator::Add, base, lit)
    }

    /// SMEM byte offset `soffset + imm` (both optional), as `translate_smem` computes it.
    fn dyn_smem_byte_offset(&mut self, soffset: u8, byte_offset: i32) -> Handle<Expression> {
        let has_dynamic_offset = soffset <= 105 || soffset == 124;
        if has_dynamic_offset {
            let s_off = if soffset == 124 {
                self.load_m0()
            } else {
                self.load_sgpr_u32(soffset)
            };
            self.dyn_add_lit(s_off, byte_offset as u32)
        } else {
            self.lit_u32(byte_offset.max(0) as u32)
        }
    }

    /// A suppressed descriptor fetch (`s_load_dword*` at a run-time offset) still writes its words
    /// when the stage has a heap base for them (see `DynHeapPlan::fetch_base`).
    pub(super) fn translate_smem_dyn_fetch(&mut self, op: u8, sdata: u8, soffset: u8, byte_offset: i32) {
        let Some(base) = self.dyn_heap.as_ref().and_then(|d| d.fetch_base) else {
            return;
        };
        let Some(count) = super::isa_helpers::smem_load_dword_count(op) else {
            return;
        };
        if !is_smem_pointer_load(op) || !(soffset <= 105 || soffset == 124) {
            return;
        }
        let off = self.dyn_smem_byte_offset(soffset, byte_offset);
        for k in 0..count {
            let Some(dst) = checked_sgpr_reg(sdata, k) else {
                break;
            };
            let byte = self.dyn_add_lit(off, 4 * u32::from(k));
            let word = self.dyn_word(base, byte);
            self.store_sgpr_u32(dst, word);
        }
        if let Some(d) = self.dyn_heap.as_mut() {
            d.used_words = true;
        }
    }

    /// Redirects one SMEM load to the dynamic heap view; `false` leaves it to the normal path.
    pub(super) fn translate_smem_dyn(
        &mut self,
        op: u8,
        sdata: u8,
        sbase: u8,
        soffset: u8,
        byte_offset: i32,
        cbv_key: CbvKey,
        count: u8,
    ) -> bool {
        let Some(plan) = self.dyn_heap.as_ref() else {
            return false;
        };
        if is_smem_pointer_load(op)
            && let Some(&base) = plan.word_bases.get(&cbv_key)
        {
            let off = self.dyn_smem_byte_offset(soffset, byte_offset);
            for k in 0..count {
                let Some(dst) = checked_sgpr_reg(sdata, k) else {
                    break;
                };
                let byte = self.dyn_add_lit(off, 4 * u32::from(k));
                let word = self.dyn_word(base, byte);
                self.store_sgpr_u32(dst, word);
            }
            if let Some(d) = self.dyn_heap.as_mut() {
                d.used_words = true;
            }
            return true;
        }
        if is_smem_buffer_load(op) && plan.buf_cbv_keys.contains(&cbv_key) {
            // s_buffer_load ignores the low two offset bits.
            let raw = self.dyn_smem_byte_offset(soffset, byte_offset);
            let mask = self.lit_u32(!3u32);
            let off = self.emit_bin(BinaryOperator::And, raw, mask);
            let (resolved, _) = self.dyn_resolve_sgprs(sbase.saturating_mul(2));
            for k in 0..count {
                let Some(dst) = checked_sgpr_reg(sdata, k) else {
                    break;
                };
                let byte = self.dyn_add_lit(off, 4 * u32::from(k));
                let word = self.dyn_load32(resolved, byte);
                self.store_sgpr_u32(dst, word);
            }
            if let Some(d) = self.dyn_heap.as_mut() {
                d.used_buffers = true;
            }
            return true;
        }
        false
    }

    /// Resolves `(pg6_dyn_resolve(vs), eff_byte_addr)` for a read-only MUBUF/MTBUF load through a
    /// `dyn_heap`-redirected V#, marking `used_buffers = true`. Returns `None` if not redirected.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dyn_resolve_storage_buf_load(
        &mut self,
        inst_idx: usize,
        byte_offset: u16,
        offen: bool,
        idxen: bool,
        vaddr: u8,
        srsrc: u8,
        soffset: u8,
    ) -> Option<(Handle<Expression>, Handle<Expression>)> {
        let key = self.inst_storage_buf_keys.get(&inst_idx).copied().unwrap_or(ResourceKey::RawSlot(srsrc));
        if !self.dyn_heap.as_ref().is_some_and(|d| d.buf_storage_keys.contains(&key)) {
            return None;
        }
        let (resolved, vs) = self.dyn_resolve_sgprs(srsrc.saturating_mul(4));
        // The V# stride (word 1 bits 29:16), not the element size, scales the index.
        let stride = if idxen {
            let w1 = self.emit_expr(Expression::AccessIndex { base: vs, index: 1 });
            let sixteen = self.lit_u32(16);
            let shifted = self.emit_bin(BinaryOperator::ShiftRight, w1, sixteen);
            let mask = self.lit_u32(0x3FFF);
            Some(self.emit_bin(BinaryOperator::And, shifted, mask))
        } else {
            None
        };
        let mut addr: Option<Handle<Expression>> = None;
        if idxen {
            let idx = self.load_vgpr_offset_u32(vaddr, 0);
            addr = stride.map(|s| self.emit_bin(BinaryOperator::Multiply, idx, s));
        }
        if offen {
            let voff = self.load_vgpr_offset_u32(vaddr, u8::from(idxen));
            addr = Some(match addr {
                Some(a) => self.emit_bin(BinaryOperator::Add, a, voff),
                None => voff,
            });
        }
        let soff = if soffset <= 105 {
            Some(self.load_sgpr_u32(soffset))
        } else if soffset == 124 {
            Some(self.load_m0())
        } else if (129..=208).contains(&soffset) {
            Some(self.read_src_u32(u16::from(soffset), None))
        } else {
            None
        };
        if let Some(s) = soff {
            addr = Some(match addr {
                Some(a) => self.emit_bin(BinaryOperator::Add, a, s),
                None => s,
            });
        }
        let base = match addr {
            Some(a) => self.dyn_add_lit(a, u32::from(byte_offset)),
            None => self.lit_u32(u32::from(byte_offset)),
        };
        if let Some(d) = self.dyn_heap.as_mut() {
            d.used_buffers = true;
        }
        Some((resolved, base))
    }

    /// Redirects one MUBUF load through an unresolved V#; `false` leaves it to the normal path.
    /// `args`: the MUBUF's `(op, offset, offen, idxen, vaddr, vdata, srsrc, soffset)`.
    pub(super) fn translate_storage_buf_load_dyn(
        &mut self,
        inst_idx: usize,
        args: (StorageBufOpKind, u16, bool, bool, u8, u8, u8, u8),
    ) -> bool {
        let (buf_op, byte_offset, offen, idxen, vaddr, vdata, srsrc, soffset) = args;
        if buf_op.is_store() {
            return false;
        }
        let Some((resolved, base)) =
            self.dyn_resolve_storage_buf_load(inst_idx, byte_offset, offen, idxen, vaddr, srsrc, soffset)
        else {
            return false;
        };
        match buf_op {
            StorageBufOpKind::LoadDwords(n) => {
                for k in 0..n.min(4) {
                    let byte = self.dyn_add_lit(base, 4 * u32::from(k));
                    let word = self.dyn_load32(resolved, byte);
                    self.store_vgpr_offset_u32(vdata, k, word);
                }
            }
            StorageBufOpKind::LoadUbyte
            | StorageBufOpKind::LoadSbyte
            | StorageBufOpKind::LoadUshort
            | StorageBufOpKind::LoadSshort => {
                let (bits, signed) = match buf_op {
                    StorageBufOpKind::LoadUbyte => (8u32, false),
                    StorageBufOpKind::LoadSbyte => (8, true),
                    StorageBufOpKind::LoadUshort => (16, false),
                    _ => (16, true),
                };
                let mask = self.lit_u32(!3u32);
                let aligned = self.emit_bin(BinaryOperator::And, base, mask);
                let word = self.dyn_load32(resolved, aligned);
                let three = self.lit_u32(if bits == 8 { 3 } else { 2 });
                let low = self.emit_bin(BinaryOperator::And, base, three);
                let eight = self.lit_u32(8);
                let shift = self.emit_bin(BinaryOperator::Multiply, low, eight);
                // Move the field to the top, then shift it down (arithmetic for the signed loads).
                let top = self.lit_u32(32 - bits);
                let up_by = self.emit_bin(BinaryOperator::Subtract, top, shift);
                let up = self.emit_bin(BinaryOperator::ShiftLeft, word, up_by);
                let val = if signed {
                    let as_i = self.emit_expr(Expression::As {
                        expr: up,
                        kind: ScalarKind::Sint,
                        convert: None,
                    });
                    let down = self.lit_u32(32 - bits);
                    let shifted = self.emit_bin(BinaryOperator::ShiftRight, as_i, down);
                    self.emit_expr(Expression::As {
                        expr: shifted,
                        kind: ScalarKind::Uint,
                        convert: None,
                    })
                } else {
                    let down = self.lit_u32(32 - bits);
                    self.emit_bin(BinaryOperator::ShiftRight, up, down)
                };
                self.store_vgpr_offset_u32(vdata, 0, val);
            }
            StorageBufOpKind::StoreDwords(_) | StorageBufOpKind::StoreByte | StorageBufOpKind::StoreShort => return false,
        }
        if let Some(d) = self.dyn_heap.as_mut() {
            d.used_buffers = true;
        }
        true
    }
}
