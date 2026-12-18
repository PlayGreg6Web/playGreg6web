
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

use naga::{
    AddressSpace, ArraySize, BinaryOperator, Binding, BuiltIn, Expression, Function,
    FunctionArgument, FunctionResult, GlobalVariable, Handle, ImageClass, ImageDimension,
    Interpolation, LocalVariable, MathFunction, MemoryDecorations, Module, ResourceBinding,
    Sampling, Scalar, ScalarKind, Span, Statement, StorageAccess, StorageFormat, StructMember,
    Type, TypeInner, VectorSize,
};

use crate::binding_pack::{
    MESH_OUTPUT_STORAGE_BUFFER_COUNT, RT_ARENA_STORAGE_BUFFER_COUNT,
    WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE, WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE,
    canonicalize_binding_source, insert_known_table_sgpr,
};
use crate::convert::ShaderStage;
use crate::wave_emul::WaveEmulMode;

use super::frag_inputs::{FragInputPlan, FragInputSeedKind};
use super::isa_helpers::{
    CbvKey, CbvSlotPlan, ChoiceWrite, ProgramPlan, ResourceKey, StorageDispatch, SwappcFetchAttr,
    TexDim, VertexInputMode,
};
use super::sdwa::SdwaOperand;
use super::types::{
    FRAGMENT_EXTRA_BINDING_BASE, FRAGMENT_REFLECTED_BINDING_OFFSET,
    MAX_CBV_VEC4_COUNT, MESH_OUTPUT_GROUP, MeshOutputLayout, MrtOutputType, WgslBindingInfo,
    WgslBindingSource,
};
use super::wgsl_emit::validate_emitted_bindings;

// ---------------------------------------------------------------------------
// Naga IR builder
// ---------------------------------------------------------------------------

pub(super) struct CommonTypes {
    pub(super) f32_ty: Handle<Type>,
    pub(super) u32_ty: Handle<Type>,
    pub(super) i32_ty: Handle<Type>,
    pub(super) vec2_f32_ty: Handle<Type>,
    pub(super) vec2_i32_ty: Handle<Type>,
    pub(super) vec3_f32_ty: Handle<Type>,
    pub(super) vec3_i32_ty: Handle<Type>,
    pub(super) vec4_f32_ty: Handle<Type>,
    pub(super) vec4_u32_ty: Handle<Type>,
    pub(super) vec4_i32_ty: Handle<Type>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ConstExprType {
    F32,
    U32,
    I32,
    Vec2F32,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum CbvGlobalTarget {
    Uniform {
        global: Handle<GlobalVariable>,
        vec4_count: u32,
    },
    Storage {
        global: Handle<GlobalVariable>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LdsHazard {
    None,
    Write,
    Atomic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LdsAccessKind {
    Read,
    Write,
    Atomic,
}

impl LdsHazard {
    #[inline]
    pub(super) const fn conflicts_with(self, next: LdsAccessKind) -> bool {
        match (self, next) {
            (Self::None, _) => false,
            (Self::Write, LdsAccessKind::Read | LdsAccessKind::Atomic) => true,
            (Self::Atomic, LdsAccessKind::Read | LdsAccessKind::Write) => true,
            (Self::Write, LdsAccessKind::Write) | (Self::Atomic, LdsAccessKind::Atomic) => false,
        }
    }
}

pub(super) struct IrEmitter {
    pub(super) module: Module,
    pub(super) types: CommonTypes,
    pub(super) vsharp_fetch_insts: BTreeSet<usize>,
    pub(super) rodata_pool_globals: Vec<(Handle<GlobalVariable>, u32)>,
    pub(super) rodata_smem_const_loads: BTreeMap<usize, Vec<u32>>,
    pub(super) rodata_smem_pool_loads: BTreeMap<usize, usize>,
    pub(super) rodata_buf_loads: BTreeMap<usize, usize>,
    pub(super) indirect_smem_cbv_keys: BTreeMap<usize, CbvKey>,
    pub(super) inst_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_samp_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_buf_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_tex_keys: BTreeMap<usize, ResourceKey>,
    pub(super) inst_storage_buf_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_storage_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_tex_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) inst_samp_dispatches: BTreeMap<usize, StorageDispatch>,
    pub(super) bounded_choice_shifted_by_2: BTreeSet<usize>,
    pub(super) choice_def_writes: BTreeMap<usize, Vec<(usize, ChoiceWrite)>>,
    pub(super) choice_sel_locals: Vec<Handle<LocalVariable>>,
    pub(super) vertex_storage_buf_insts: BTreeSet<usize>,
    pub(super) vertex_fetch_vb_slots: BTreeMap<usize, u32>,
    pub(super) cb_globals: BTreeMap<CbvKey, CbvGlobalTarget>,
    /// Shared storage buffer target for dynamic-offset `s_buffer_load*` on a CBV (`#2350`).
    pub(super) cb_dynamic_storage_globals: BTreeMap<CbvKey, Handle<GlobalVariable>>,
    pub(super) tex_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim, bool)>,
    pub(super) tex_compare_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)>,
    /// `texture_*<u32|i32>` globals (`textureLoad` bitcast back to `vec4<f32>`).
    pub(super) int_tex_globals: BTreeSet<Handle<GlobalVariable>>,
    pub(super) tex_swizzles: BTreeMap<Handle<GlobalVariable>, super::srv_swizzle::SrvComponentMapping>,
    pub(super) samp_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, bool)>,
    pub(super) samp_compare_globals: BTreeMap<ResourceKey, Handle<GlobalVariable>>,
    pub(super) storage_buf_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, bool, bool)>,
    pub(super) storage_tex_globals:
        BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim, StorageFormat)>,
    pub(super) atomic_image_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)>,
    pub(super) lds_global: Option<Handle<GlobalVariable>>,
    pub(super) lds_dwords: u32,
    pub(super) wave_lds_global: Option<Handle<GlobalVariable>>,
    pub(super) wave_emul_mode: WaveEmulMode,
    pub(super) is_wave32: bool,
    pub(super) emitted_subgroup_ops: bool,
    pub(super) subgroup_invocation_id_arg: Option<u32>,
    pub(super) subgroup_size_arg: Option<u32>,
    pub(super) mesh_out_global: Option<Handle<GlobalVariable>>,
    pub(super) mesh_output: Option<MeshOutputLayout>,
    pub(super) emitted_bindings: Vec<WgslBindingInfo>,
    pub(super) atomic_only_slots: BTreeSet<(u32, u32)>,
    pub(super) bounded_only_stex_slots: BTreeSet<(u32, u32)>,
    pub(super) cbv_merged_into_storage: usize,
    pub(super) uniform_promoted_to_storage: usize,
    pub(super) stage: ShaderStage,
    pub(super) workgroup_size: [u32; 3],
    pub(super) compute_seed_wg_sgprs: Vec<(u8, u32)>,
    pub(super) compute_seed_tg_size_sgpr: Option<u8>,
    pub(super) tsharp_dims: super::tsharp_dims::TSharpDimsContext,
    /// Prologue SGPR seeds loaded from `RootConstants` uniform buffers:
    /// `(sgpr_reg, uniform_global, vec4_index, component_index)`.
    pub(super) scalar_root_const_seeds: Vec<(u8, Handle<GlobalVariable>, u32, u32)>,
    pub(super) func: Function,
    pub(super) helper_u32_to_f32: Option<Handle<Function>>,
    pub(super) helper_unpack2x16float: Option<Handle<Function>>,
    pub(super) helper_pack2x16float: Option<Handle<Function>>,
    pub(super) helper_perm_b32: Option<Handle<Function>>,
    pub(super) helper_rt_f32: Option<Handle<Function>>,
    pub(super) helper_rt_u32: Option<Handle<Function>>,
    pub(super) helper_rt_i32: Option<Handle<Function>>,
    pub(super) helper_rt_vec2_f32: Option<Handle<Function>>,
    pub(super) helper_pg6_load32: Option<Handle<Function>>,
    pub(super) helper_pg6_bvh_intersect: Option<Handle<Function>>,
    pub(super) dyn_heap: Option<super::dyn_heap::DynHeapPlan>, pub(super) cube_array_heap: Option<super::cube_array_heap::CubeArrayHeapPlan>, pub(super) tex_bank_heap: Option<super::tex_bank_heap::TexBankHeapPlan>,
    pub(super) mubuf_format_analysis: super::mubuf_format_width::MubufFormatAnalysis, pub(super) sbuf_idxen_strides: super::sbuf_idxen_stride::SbufStridePlan,
    pub(super) exp_compr_unpack_insts: BTreeMap<usize, super::exp_compr_format::ComprExportUnpack>,
    pub(super) vgpr_locals: BTreeMap<u8, Handle<LocalVariable>>,
    pub(super) sgpr_locals: BTreeMap<u8, Handle<LocalVariable>>,
    /// Dedicated per-`(vgpr, lane)` `u32` locals for lossless `v_writelane_b32`/`v_readlane_b32` SGPR spills.
    pub(super) lane_spill_locals: BTreeMap<(u8, u8), Handle<LocalVariable>>,
    /// Reverse index `vgpr -> [(lane, local)]` for syncing VALU overwrites & dynamic-lane reads.
    pub(super) vgpr_lane_slots: BTreeMap<u8, Vec<(u8, Handle<LocalVariable>)>>,
    pub(super) vcc_local: Option<Handle<LocalVariable>>,
    /// Dedicated `vcc_hi: u32` register (`107`) when read/written as a scalar SGPR outside
    /// Wave64 subgroup-ballot mode (e.g. Wave32 general-purpose SGPR allocation).
    pub(super) vcc_hi_local: Option<Handle<LocalVariable>>,
    /// `true` when `vcc_local` is typed as `u32` (full 32-bit `vcc_lo` register in non-subgroups
    /// mode or whenever `vcc_lo` receives 32-bit scalar writes), rather than `bool` (lazy
    /// subgroup-ballot predicate mode).
    pub(super) vcc_is_u32: bool,
    pub(super) scc_local: Option<Handle<LocalVariable>>,
    /// Single-lane `exec_mask: u32` (`1u` = this invocation's lane is active).
    pub(super) exec_local: Option<Handle<LocalVariable>>,
    /// Flow-sensitive proof that `exec_mask` is guaranteed `1u` at the current lowering point.
    /// Cleared whenever `exec_local` is written with a non-constant-1 value or at conservative
    /// merge/loop points so vector writes/stores predicate on `exec_mask != 0u`.
    pub(super) exec_known_one: bool,
    /// Bit `r` (`0..=105`) is `1` iff SGPR `s[r]` currently holds a pure compile-time scalar
    /// constant (e.g. a 64-bit wave lane bitmask like `s12=17, s13=17`), as opposed to a
    /// per-lane `0u/1u` mask saved from `exec` / `vcc` / `v_cmp_*`.
    pub(super) sgpr_const_mask: u128,
    /// Tracks un-barriered LDS writes/atomics in Compute shaders so Wave64 intra-wave LDS
    /// sharing emits a uniform `workgroupBarrier()` before subsequent reads/atomics on
    /// Warp32/SIMD32/SIMD16 GPUs.
    pub(super) lds_pending_hazard: LdsHazard,
    /// Scalar `m0: u32` register (`124`), used e.g. by `s_sendmsg(MSG_GS_ALLOC_REQ)`.
    pub(super) m0_local: Option<Handle<LocalVariable>>,
    /// `true` when the body is lowered through `rdna2_cfg` structured control flow.
    pub(super) structured_cf: bool,
    /// Nesting depth of structured `if` / `loop` / `switch` bodies currently being lowered.
    pub(super) cf_depth: usize,
    /// Set once a `return` was emitted inside nested control flow: everything after it at the
    /// top level is non-uniform for WGSL uniformity analysis.
    pub(super) cf_nonuniform_return: bool,
    /// Counter for unique structured-loop / dispatcher local names.
    pub(super) cf_local_counter: usize,
    /// `true` when a fragment shader executed an `EXP MRT*/MRTZ` with `vm = true` and `done = false`
    /// along the current control-flow path and still owes an `if (exec_mask == 0u) { discard; }`
    /// check before returning (or on a subsequent `done = true` export).
    pub(super) ps_pending_vm_discard: bool,
    pub(super) vs_out_local: Option<Handle<LocalVariable>>,
    pub(super) vs_param_member_index: BTreeMap<u8, u32>,
    pub(super) ps_out_local: Option<Handle<LocalVariable>>,
    pub(super) ps_mrt_member_index: BTreeMap<u8, u32>,
    pub(super) ps_mrt_types: BTreeMap<u8, MrtOutputType>,
    pub(super) ps_depth_member_index: Option<u32>,
    pub(super) ps_sample_mask_member_index: Option<u32>,
    pub(super) frag_in_arg: Option<u32>,
    pub(super) frag_pos_arg: Option<u32>,
    pub(super) frag_front_facing_arg: Option<u32>,
    pub(super) frag_sample_index_arg: Option<u32>,
    pub(super) frag_inputs: FragInputPlan,
    pub(super) frag_attr_member_index: BTreeMap<u8, u32>,
    pub(super) frag_f16_slot_map: BTreeMap<(u8, u8, bool), (u8, u8)>,
    pub(super) active_sdwa_src0: Option<SdwaOperand>,
    pub(super) active_sdwa_src1: Option<SdwaOperand>,
    pub(super) active_dpp_src0_u32: Option<Handle<Expression>>,
    pub(super) vs_in_arg: Option<u32>,
    pub(super) vs_instance_index_arg: Option<u32>,
    /// Map from `(vb_slot, vertex buffer byte offset)` -> `(VsIn member_index, attr_components, scalar_kind)`.
    pub(super) vs_attr_by_offset: BTreeMap<(u32, u16), (u32, u8, ScalarKind)>,
    /// Synthesized `(VsIn member_index, SwappcFetchAttr)` list loaded at `s_swappc_b64` in FSSM VS.
    pub(super) swappc_fetch_loads: Vec<(u32, SwappcFetchAttr)>,
    pub(super) has_buffer_fetch: bool,
    pub(super) legacy_uv_member_index: Option<u32>,
    pub(super) vertex_input_mode: VertexInputMode,
    pub(super) translated_op_count: usize,
    pub(super) unsupported_op_count: usize,
    pub(super) unsupported_comments: Vec<String>,
    /// Sanitized informational comments for ops translated as deliberate no-ops, plus fallback stats.
    pub(super) note_comments: Vec<String>, pub(super) fallback_stats: super::frag_quad_rgb9e5::TranslateFallbackStats,
}

pub(super) fn align_up(value: u32, align: u32) -> u32 {
    if align <= 1 {
        return value;
    }
    value.saturating_add(align - 1) & !(align - 1)
}

/// Baseline WebGPU `maxBindGroups` limit (`@group(0)` through `@group(3)`).
pub(super) const MAX_WEBGPU_BIND_GROUPS: u32 = 4;

/// Allocate a unique `@group(group) @binding(N)` slot starting from `preferred`, advancing
/// deterministically (with safe wrap-around) if `preferred` is already claimed so duplicate
/// bindings can never occur.
pub(super) fn alloc_group_binding(used: &mut BTreeSet<(u32, u32)>, group: u32, preferred: u32) -> u32 {
    debug_assert!(
        group < MAX_WEBGPU_BIND_GROUPS,
        "WebGPU bind group index {group} exceeds baseline limit {MAX_WEBGPU_BIND_GROUPS}"
    );
    let clamped_group = group.min(MAX_WEBGPU_BIND_GROUPS - 1);
    let mut candidate = preferred;
    while !used.insert((clamped_group, candidate)) {
        candidate = candidate.wrapping_add(1);
    }
    candidate
}

/// Allocate a unique `@group(0) @binding(N)` slot starting from `preferred`, advancing
/// deterministically if `preferred` is already claimed so duplicate bindings cannot occur.
pub(super) fn alloc_group0_binding(used: &mut BTreeSet<(u32, u32)>, preferred: u32) -> u32 {
    alloc_group_binding(used, 0, preferred)
}

pub(super) fn insert_type(module: &mut Module, name: Option<String>, inner: TypeInner) -> Handle<Type> {
    module
        .types
        .insert(Type { name, inner }, Span::UNDEFINED)
}

impl IrEmitter {
    pub(super) fn new(plan: &ProgramPlan) -> Self {
        let mut module = Module::default();
        let f32_ty = insert_type(&mut module, None, TypeInner::Scalar(Scalar::F32));
        let u32_ty = insert_type(&mut module, None, TypeInner::Scalar(Scalar::U32));
        let i32_ty = insert_type(&mut module, None, TypeInner::Scalar(Scalar::I32));
        let bool_ty = insert_type(&mut module, None, TypeInner::Scalar(Scalar::BOOL));
        let vec2_f32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::F32,
            },
        );
        let vec2_i32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Bi,
                scalar: Scalar::I32,
            },
        );
        let vec3_f32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::F32,
            },
        );
        let vec3_i32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::I32,
            },
        );
        let vec3_u32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Tri,
                scalar: Scalar::U32,
            },
        );
        let vec4_f32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::F32,
            },
        );
        let vec4_u32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::U32,
            },
        );
        let vec4_i32_ty = insert_type(
            &mut module,
            None,
            TypeInner::Vector {
                size: VectorSize::Quad,
                scalar: Scalar::I32,
            },
        );

        let types = CommonTypes {
            f32_ty,
            u32_ty,
            i32_ty,
            vec2_f32_ty,
            vec2_i32_ty,
            vec3_f32_ty,
            vec3_i32_ty,
            vec4_f32_ty,
            vec4_u32_ty,
            vec4_i32_ty,
        };

        // Uniform constant buffers:
        //   cb0 -> @group(0) @binding(0)
        //   tex0 -> @group(0) @binding(1)
        //   samp0 -> @group(0) @binding(2)
        //   Additional cb1../tex1../samp1.. -> @group(0) @binding(3+)
        let mut cb_globals: BTreeMap<CbvKey, CbvGlobalTarget> = BTreeMap::new();
        let mut cb_dynamic_storage_globals: BTreeMap<CbvKey, Handle<GlobalVariable>> =
            BTreeMap::new();
        let mut tex_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim, bool)> =
            BTreeMap::new();
        let mut tex_compare_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)> =
            BTreeMap::new();
        let mut int_tex_globals: BTreeSet<Handle<GlobalVariable>> = BTreeSet::new();
        let mut samp_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, bool)> =
            BTreeMap::new();
        let mut samp_compare_globals: BTreeMap<ResourceKey, Handle<GlobalVariable>> =
            BTreeMap::new();
        let mut storage_buf_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, bool, bool)> =
            BTreeMap::new();
        let mut storage_tex_globals: BTreeMap<
            ResourceKey,
            (Handle<GlobalVariable>, TexDim, StorageFormat),
        > = BTreeMap::new();
        let mut atomic_image_globals: BTreeMap<ResourceKey, (Handle<GlobalVariable>, TexDim)> =
            BTreeMap::new();
        let mut used_group0_bindings: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut emitted_bindings: Vec<WgslBindingInfo> = Vec::new();
        let mut atomic_only_slots: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut bounded_only_stex_slots: BTreeSet<(u32, u32)> = BTreeSet::new();
        let mut cbv_merged_into_storage: usize = 0;
        let mut uniform_promoted_to_storage: usize = 0;
        let mut u32_runtime_arr_ty_opt: Option<Handle<Type>> = None;
        let has_any_reflected_binding = !plan.scalar_root_const_blocks.is_empty()
            || plan
                .cbv_slots
                .iter()
                .any(|s| plan.cbv_sources.contains_key(&s.key))
            || plan.tex_slots.iter().any(|s| s.to_source().is_some())
            || plan.samp_slots.iter().any(|s| s.to_source().is_some())
            || plan
                .storage_buf_slots
                .iter()
                .any(|s| s.key.to_source().is_some())
            || plan
                .storage_tex_slots
                .iter()
                .any(|s| s.to_source().is_some());
        // Sidecar v3 eligibility (`reflect.rs:3920-3937`, `stage_reflection_sidecar.py:348-354`):
        // read-only bindings without a resolved source are emitted as `{"unresolved": true}`,
        // whereas any sourceless writable (`storage` read_write / `storage-texture`) binding
        // disqualifies the stage from the sidecar. Every v3-eligible fragment stage with at least
        // one reflected binding uses `FRAGMENT_REFLECTED_BINDING_OFFSET` (`64+`) so it never
        // collides with vertex `@group(0) @binding(0..63)` in `join_pipeline_layout`.
        let all_writable_bindings_reflected = plan
            .storage_buf_slots
            .iter()
            .filter(|s| s.writable && plan.stage != ShaderStage::Vertex)
            .all(|s| s.key.to_source().is_some())
            && (plan.stage == ShaderStage::Vertex
                || plan
                    .storage_tex_slots
                    .iter()
                    .all(|s| s.to_source().is_some()));
        let fragment_uses_reflected_offset = plan.stage == ShaderStage::Fragment
            && has_any_reflected_binding
            && all_writable_bindings_reflected;
        let binding_base: u32 = if fragment_uses_reflected_offset {
            FRAGMENT_REFLECTED_BINDING_OFFSET
        } else {
            0
        };
        let mut next_extra_binding: u32 =
            if plan.stage == ShaderStage::Fragment && !fragment_uses_reflected_offset {
                FRAGMENT_EXTRA_BINDING_BASE
            } else {
                3
            };

        // Cross-kind CBV <-> storage-buffer deduplication (#2110):
        // When a stage exceeds D3D12's 12-uniform-buffer-per-stage ceiling, first merge any
        // non-RootConstants CBV that shares the exact same canonical descriptor source as an
        // existing storage buffer directly into that storage buffer (zero extra storage buffer
        // slots consumed, keeping all under-limit stages' legacy cb+sbuf layout untouched).
        let mut known_table_sgprs: BTreeSet<u32> = BTreeSet::new();
        for &src in plan.cbv_sources.values() {
            insert_known_table_sgpr(src, &mut known_table_sgprs);
        }
        for key in plan
            .tex_slots
            .iter()
            .chain(plan.samp_slots.iter())
            .chain(plan.storage_buf_slots.iter().map(|s| &s.key))
            .chain(plan.storage_tex_slots.iter())
        {
            if let Some(src) = key.to_source() {
                insert_known_table_sgpr(src, &mut known_table_sgprs);
            }
        }
        let mut storage_key_by_canon_src: BTreeMap<WgslBindingSource, ResourceKey> =
            BTreeMap::new();
        for s in &plan.storage_buf_slots {
            if let Some(raw_src) = s.key.to_source() {
                let canon = canonicalize_binding_source(raw_src, &known_table_sgprs);
                storage_key_by_canon_src.entry(canon).or_insert(s.key);
            }
        }
        let mut cbv_merged_to_sbuf: Vec<(CbvKey, ResourceKey)> = Vec::new();
        let mut cbv_dynamic_to_sbuf: Vec<(CbvKey, ResourceKey)> = Vec::new();
        let mut cbv_dynamic_to_sbuf_keys: BTreeSet<CbvKey> = BTreeSet::new();
        let mut standalone_cbv_slots: Vec<&CbvSlotPlan> = Vec::with_capacity(plan.cbv_slots.len());
        let needs_uniform_reduction = plan.cbv_slots.len()
            + plan.scalar_root_const_blocks.len()
            > WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE;
        let raw_storage_slots: BTreeSet<u8> = plan
            .storage_buf_slots
            .iter()
            .filter_map(|s| match s.key {
                ResourceKey::RawSlot(slot) => Some(slot),
                _ => None,
            })
            .collect();
        for slot in &plan.cbv_slots {
            let matched_sbuf = if let Some(&raw_src) = plan.cbv_sources.get(&slot.key)
                && !matches!(raw_src, WgslBindingSource::RootConstants { .. })
            {
                let canon = canonicalize_binding_source(raw_src, &known_table_sgprs);
                storage_key_by_canon_src.get(&canon).copied()
            } else if slot.has_dynamic_offset
                && slot.has_buffer_load
                && !plan.cbv_sources.contains_key(&slot.key)
                && slot.key.user_sgpr.is_none()
                && slot.key.table_offset.is_none()
                && slot.key.dynamic_heap.is_none()
                && slot.key.cbv_indexed_heap.is_none()
                && slot.key.lane_indexed_heap.is_none()
                && slot.key.base_sbase.is_multiple_of(2)
                && raw_storage_slots.contains(&(slot.key.base_sbase / 2))
            {
                Some(ResourceKey::RawSlot(slot.key.base_sbase / 2))
            } else {
                None
            };
            if let Some(sbuf_key) = matched_sbuf {
                if needs_uniform_reduction
                    || (slot.has_dynamic_offset
                        && (!slot.has_static_offset
                            || (slot.has_buffer_load && plan.stage == ShaderStage::Compute)))
                {
                    cbv_merged_to_sbuf.push((slot.key, sbuf_key));
                    continue;
                }
                if slot.has_dynamic_offset {
                    cbv_dynamic_to_sbuf.push((slot.key, sbuf_key));
                    cbv_dynamic_to_sbuf_keys.insert(slot.key);
                }
            }
            standalone_cbv_slots.push(slot);
        }

        // Standalone dynamic-offset `s_buffer_load*` storage promotion (#663) + excess uniform
        // buffer spillover (#2110):
        //
        // 1. Any standalone non-RootConstants buffer V# read via `s_buffer_load*` with a dynamic
        //    SGPR `soffset` can index records far past the 256 B default uniform view (and may
        //    also be bound smaller than 256 B). Keeping it as a fixed 256 B `var<uniform>`
        //    clamps or wraps offsets at 64 dwords, corrupting loop-bound / record loads and
        //    causing compute GPU hangs. Promote reflected standalone dynamic `s_buffer_load*` CBVs
        //    (and any compute dynamic `s_buffer_load*` CBV) to runtime-sized `var<storage, read>:
        //    array<u32>` whenever storage-buffer headroom permits
        //    (`< WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE`), so `translate_smem` emits exact
        //    `arrayLength` bounds-checked loads returning `0u` OOB. Slots already routed to a
        //    shared storage buffer via `cbv_dynamic_to_sbuf` are skipped so we never emit a
        //    duplicate aliasing storage binding for the same descriptor.
        //    (`stage_reflection.cpp` and `web/workers/reflection_loader.js` accept CBV/SRV/UAV
        //    for `read-only-storage`, and all guest D3D12 buffers carry `GpuBufferUsage::Storage`.)
        //
        // 2. If remaining standalone uniforms still exceed D3D12's 12-uniform-buffer-per-stage
        //    hardware ceiling and storage-buffer headroom remains (< 16 including runtime-owned
        //    `rt_arena` and `ms_out`), promote highest-index remaining non-RootConstants CBVs to
        //    `var<storage, read>`.
        let mut promoted_cbv_keys: BTreeSet<CbvKey> = BTreeSet::new();
        let mut remaining_uniforms =
            standalone_cbv_slots.len() + plan.scalar_root_const_blocks.len();
        let mut effective_storage_buffers = plan.storage_buf_slots.len()
            + if plan.rt_arena {
                RT_ARENA_STORAGE_BUFFER_COUNT
            } else {
                0
            }
            + if plan.mesh_output.is_some() && plan.stage == ShaderStage::Compute {
                MESH_OUTPUT_STORAGE_BUFFER_COUNT
            } else {
                0
            };
        for pass in 0..2u8 {
            for slot in &standalone_cbv_slots {
                if effective_storage_buffers >= WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE {
                    break;
                }
                if !slot.has_dynamic_offset
                    || !slot.has_buffer_load
                    || cbv_dynamic_to_sbuf_keys.contains(&slot.key)
                    || promoted_cbv_keys.contains(&slot.key)
                {
                    continue;
                }
                let src = plan.cbv_sources.get(&slot.key).copied();
                if matches!(src, Some(WgslBindingSource::RootConstants { .. })) {
                    continue;
                }
                // Pass 0 prioritizes reflected descriptors across all stages; Pass 1 also covers
                // unreflected compute `s_buffer_load*` V# slots while preserving legacy raw-slot
                // graphics uniform-sizing behavior.
                let eligible = match pass {
                    0 => src.is_some(),
                    _ => src.is_none() && plan.stage == ShaderStage::Compute,
                };
                if !eligible {
                    continue;
                }
                if promoted_cbv_keys.insert(slot.key) {
                    remaining_uniforms -= 1;
                    effective_storage_buffers += 1;
                }
            }
        }
        if remaining_uniforms > WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE
            && effective_storage_buffers < WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE
        {
            for slot in standalone_cbv_slots.iter().rev() {
                if remaining_uniforms <= WEBGPU_D3D12_MAX_UNIFORM_BUFFERS_PER_STAGE
                    || effective_storage_buffers >= WEBGPU_D3D12_MAX_STORAGE_BUFFERS_PER_STAGE
                {
                    break;
                }
                if promoted_cbv_keys.contains(&slot.key)
                    || matches!(
                        plan.cbv_sources.get(&slot.key),
                        Some(WgslBindingSource::RootConstants { .. })
                    )
                {
                    continue;
                }
                promoted_cbv_keys.insert(slot.key);
                remaining_uniforms -= 1;
                effective_storage_buffers += 1;
            }
        }

        let mut cbv_struct_by_count: BTreeMap<u32, Handle<Type>> = BTreeMap::new();
        let mut uniform_idx = 0usize;
        if !standalone_cbv_slots.is_empty() {
            let mut promoted_idx = 0usize;
            for slot in &standalone_cbv_slots {
                if promoted_cbv_keys.contains(&slot.key) {
                    let arr_ty = *u32_runtime_arr_ty_opt.get_or_insert_with(|| {
                        insert_type(
                            &mut module,
                            None,
                            TypeInner::Array {
                                base: u32_ty,
                                size: ArraySize::Dynamic,
                                stride: 4,
                            },
                        )
                    });
                    let preferred_binding = binding_base.saturating_add(next_extra_binding);
                    next_extra_binding = next_extra_binding.saturating_add(1);
                    let binding_num =
                        alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
                    let name = format!("cb_buf{promoted_idx}");
                    promoted_idx += 1;
                    let g = module.global_variables.append(
                        GlobalVariable {
                            name: Some(name.clone()),
                            space: AddressSpace::Storage {
                                access: StorageAccess::LOAD,
                            },
                            binding: Some(ResourceBinding {
                                group: 0,
                                binding: binding_num,
                            }),
                            ty: arr_ty,
                            init: None,
                            memory_decorations: MemoryDecorations::empty(),
                        },
                        Span::UNDEFINED,
                    );
                    cb_globals.insert(slot.key, CbvGlobalTarget::Storage { global: g });
                    let source = plan.cbv_sources.get(&slot.key).copied();
                    emitted_bindings.push(WgslBindingInfo {
                        group: 0,
                        binding: binding_num,
                        kind: "read-only-storage",
                        name,
                        view_dimension: None,
                        storage_format: None,
                        min_binding_size_bytes: None,
                        highest_vec4_offset: None,
                        source,
                        unresolved_reason: if source.is_none() {
                            plan.cbv_unresolved_reasons
                                .get(&slot.key)
                                .map(|r| r.as_str())
                        } else {
                            None
                        },
                        sample_type: None,
                    });
                    uniform_promoted_to_storage += 1;
                    continue;
                }
                let count = slot.vec4_count.clamp(1, MAX_CBV_VEC4_COUNT);
                let byte_size = count
                    .checked_mul(16)
                    .unwrap_or(MAX_CBV_VEC4_COUNT * 16);
                let highest_vec4_offset = slot.highest_vec4_offset.min(count - 1);
                let this_uniform_idx = uniform_idx;
                uniform_idx += 1;
                let cbv_struct_ty = *cbv_struct_by_count.entry(count).or_insert_with(|| {
                    let arr_ty = insert_type(
                        &mut module,
                        None,
                        TypeInner::Array {
                            base: vec4_u32_ty,
                            size: ArraySize::Constant(
                                NonZeroU32::new(count).unwrap_or(NonZeroU32::MIN),
                            ),
                            stride: 16,
                        },
                    );
                    let struct_name = if this_uniform_idx == 0 {
                        "Rdna2Cbv".to_string()
                    } else {
                        format!("Rdna2Cbv{this_uniform_idx}")
                    };
                    insert_type(
                        &mut module,
                        Some(struct_name),
                        TypeInner::Struct {
                            members: vec![StructMember {
                                name: Some("data".to_string()),
                                ty: arr_ty,
                                binding: None,
                                offset: 0,
                            }],
                            span: byte_size,
                        },
                    )
                });
                let preferred_binding = binding_base.saturating_add(if this_uniform_idx == 0 {
                    0
                } else {
                    let b = next_extra_binding;
                    next_extra_binding = next_extra_binding.saturating_add(1);
                    b
                });
                let binding_num = alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
                let name = format!("cb{this_uniform_idx}");
                let g = module.global_variables.append(
                    GlobalVariable {
                        name: Some(name.clone()),
                        space: AddressSpace::Uniform,
                        binding: Some(ResourceBinding {
                            group: 0,
                            binding: binding_num,
                        }),
                        ty: cbv_struct_ty,
                        init: None,
                        memory_decorations: MemoryDecorations::empty(),
                    },
                    Span::UNDEFINED,
                );
                cb_globals.insert(
                    slot.key,
                    CbvGlobalTarget::Uniform {
                        global: g,
                        vec4_count: count,
                    },
                );
                let source = plan.cbv_sources.get(&slot.key).copied();
                emitted_bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: binding_num,
                    kind: "uniform",
                    name,
                    view_dimension: None,
                    storage_format: None,
                    min_binding_size_bytes: Some(byte_size),
                    highest_vec4_offset: Some(highest_vec4_offset),
                    source,
                    unresolved_reason: if source.is_none() {
                        plan.cbv_unresolved_reasons
                            .get(&slot.key)
                            .map(|r| r.as_str())
                    } else {
                        None
                    },
                    sample_type: None,
                });
            }
        }

        let mut scalar_root_const_seeds: Vec<(u8, Handle<GlobalVariable>, u32, u32)> = Vec::new();
        for (rc_idx, block) in plan.scalar_root_const_blocks.iter().enumerate() {
            let count = block.dword_count.div_ceil(4).clamp(1, MAX_CBV_VEC4_COUNT);
            let byte_size = count.checked_mul(16).unwrap_or(MAX_CBV_VEC4_COUNT * 16);
            let highest_vec4_offset = (block.dword_count.saturating_sub(1) / 4).min(count - 1);
            let this_uniform_idx = uniform_idx;
            uniform_idx += 1;
            let rc_struct_ty = *cbv_struct_by_count.entry(count).or_insert_with(|| {
                let arr_ty = insert_type(
                    &mut module,
                    None,
                    TypeInner::Array {
                        base: vec4_u32_ty,
                        size: ArraySize::Constant(
                            NonZeroU32::new(count).unwrap_or(NonZeroU32::MIN),
                        ),
                        stride: 16,
                    },
                );
                let struct_name = if this_uniform_idx == 0 {
                    "Rdna2Cbv".to_string()
                } else {
                    format!("Rdna2Cbv{this_uniform_idx}")
                };
                insert_type(
                    &mut module,
                    Some(struct_name),
                    TypeInner::Struct {
                        members: vec![StructMember {
                            name: Some("data".to_string()),
                            ty: arr_ty,
                            binding: None,
                            offset: 0,
                        }],
                        span: byte_size,
                    },
                )
            });
            let preferred_binding = binding_base.saturating_add(if this_uniform_idx == 0 {
                0
            } else {
                let b = next_extra_binding;
                next_extra_binding = next_extra_binding.saturating_add(1);
                b
            });
            let binding_num = alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
            let name = format!("rc{rc_idx}");
            let g = module.global_variables.append(
                GlobalVariable {
                    name: Some(name.clone()),
                    space: AddressSpace::Uniform,
                    binding: Some(ResourceBinding {
                        group: 0,
                        binding: binding_num,
                    }),
                    ty: rc_struct_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            emitted_bindings.push(WgslBindingInfo {
                group: 0,
                binding: binding_num,
                kind: "uniform",
                name,
                view_dimension: None,
                storage_format: None,
                min_binding_size_bytes: Some(byte_size),
                highest_vec4_offset: Some(highest_vec4_offset),
                source: Some(WgslBindingSource::RootConstants {
                    user_sgpr: u32::from(block.base_sgpr),
                }),
                unresolved_reason: None,
                sample_type: None,
            });
            for &(reg, dword_off) in &block.seeded_sgprs {
                scalar_root_const_seeds.push((reg, g, dword_off / 4, dword_off % 4));
            }
        }

        if !plan.tex_slots.is_empty() {
            let mut depth_types = super::shadow_split::DepthTypeCache::default();
            let mut samp_ty: Option<Handle<Type>> = None;
            for (idx, &key) in plan.tex_slots.iter().enumerate() {
                let raw_dim = plan.tex_dims.get(&key).copied().unwrap_or(TexDim::D2);
                let is_depth = plan.tex_is_depth.contains(&key) && raw_dim.supports_depth();
                let tex_dim = super::cube_array_heap::effective_tex_dim(key, raw_dim, is_depth, plan.tex_int_types.contains_key(&key));
                let tex_ty = if is_depth {
                    depth_types.depth_image_type(&mut module, tex_dim)
                } else {
                    let kind = match plan.tex_int_types.get(&key) {
                        Some(MrtOutputType::Uint) => ScalarKind::Uint,
                        Some(MrtOutputType::Sint) => ScalarKind::Sint,
                        _ => ScalarKind::Float,
                    };
                    let (dim, arrayed) = match tex_dim {
                        TexDim::D2 => (ImageDimension::D2, false),
                        TexDim::D2Array => (ImageDimension::D2, true),
                        TexDim::D3 => (ImageDimension::D3, false),
                        TexDim::Cube => (ImageDimension::Cube, false),
                        TexDim::CubeArray => (ImageDimension::Cube, true),
                    };
                    insert_type(
                        &mut module,
                        None,
                        TypeInner::Image {
                            dim,
                            arrayed,
                            class: ImageClass::Sampled { kind, multi: false },
                        },
                    )
                };
                let preferred_binding = binding_base.saturating_add(if idx == 0 {
                    1
                } else {
                    let b = next_extra_binding;
                    next_extra_binding = next_extra_binding.saturating_add(1);
                    b
                });
                let binding_num = alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
                let name = format!("tex{idx}");
                let g = module.global_variables.append(
                    GlobalVariable {
                        name: Some(name.clone()),
                        space: AddressSpace::Handle,
                        binding: Some(ResourceBinding {
                            group: 0,
                            binding: binding_num,
                        }),
                        ty: tex_ty,
                        init: None,
                        memory_decorations: MemoryDecorations::empty(),
                    },
                    Span::UNDEFINED,
                );
                tex_globals.insert(key, (g, tex_dim, is_depth));
                let int_sample_type = if is_depth {
                    None
                } else {
                    match plan.tex_int_types.get(&key) {
                        Some(MrtOutputType::Uint) => Some("uint"),
                        Some(MrtOutputType::Sint) => Some("sint"),
                        _ => None,
                    }
                };
                if int_sample_type.is_some() {
                    int_tex_globals.insert(g);
                }
                let sample_type = if is_depth {
                    Some("depth")
                } else {
                    int_sample_type
                };
                let source = key.to_source();
                emitted_bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: binding_num,
                    kind: tex_dim.wgsl_binding_kind(is_depth),
                    name,
                    view_dimension: Some(tex_dim.view_dimension_name()),
                    storage_format: None,
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source,
                    unresolved_reason: if source.is_none() {
                        plan.tex_unresolved_reasons.get(&key).map(|r| r.as_str())
                    } else {
                        None
                    },
                    sample_type,
                });
                if !is_depth && plan.tex_compare_split.contains(&key) && tex_dim.supports_depth() {
                    super::shadow_split::emit_split_shadow_tex_binding(
                        &mut module,
                        &mut depth_types,
                        &mut used_group0_bindings,
                        &mut emitted_bindings,
                        &mut tex_compare_globals,
                        &plan.tex_unresolved_reasons,
                        binding_base,
                        &mut next_extra_binding,
                        idx,
                        key,
                        tex_dim,
                    );
                }
            }
            for (idx, &key) in plan.samp_slots.iter().enumerate() {
                let is_cmp = plan.samp_is_comparison.contains(&key);
                let ty = if is_cmp {
                    depth_types.cmp_sampler_type(&mut module)
                } else {
                    *samp_ty.get_or_insert_with(|| {
                        insert_type(
                            &mut module,
                            None,
                            TypeInner::Sampler { comparison: false },
                        )
                    })
                };
                let preferred_binding = binding_base.saturating_add(if idx == 0 {
                    2
                } else {
                    let b = next_extra_binding;
                    next_extra_binding = next_extra_binding.saturating_add(1);
                    b
                });
                let binding_num = alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
                let name = format!("samp{idx}");
                let g = module.global_variables.append(
                    GlobalVariable {
                        name: Some(name.clone()),
                        space: AddressSpace::Handle,
                        binding: Some(ResourceBinding {
                            group: 0,
                            binding: binding_num,
                        }),
                        ty,
                        init: None,
                        memory_decorations: MemoryDecorations::empty(),
                    },
                    Span::UNDEFINED,
                );
                samp_globals.insert(key, (g, is_cmp));
                let source = key.to_source();
                emitted_bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: binding_num,
                    kind: if is_cmp {
                        "sampler_comparison"
                    } else {
                        "sampler"
                    },
                    name,
                    view_dimension: None,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source,
                    unresolved_reason: if source.is_none() {
                        plan.samp_unresolved_reasons.get(&key).map(|r| r.as_str())
                    } else {
                        None
                    },
                    sample_type: None,
                });
                if !is_cmp && plan.samp_compare_split.contains(&key) {
                    super::shadow_split::emit_split_shadow_samp_binding(
                        &mut module,
                        &mut depth_types,
                        &mut used_group0_bindings,
                        &mut emitted_bindings,
                        &mut samp_compare_globals,
                        &plan.samp_unresolved_reasons,
                        binding_base,
                        &mut next_extra_binding,
                        idx,
                        key,
                    );
                }
            }
        }

        if !plan.storage_buf_slots.is_empty() {
            let u32_runtime_arr_ty = *u32_runtime_arr_ty_opt.get_or_insert_with(|| {
                insert_type(
                    &mut module,
                    None,
                    TypeInner::Array {
                        base: u32_ty,
                        size: ArraySize::Dynamic,
                        stride: 4,
                    },
                )
            });
            let mut atomic_u32_runtime_arr_ty_opt: Option<Handle<Type>> = None;
            let mut srv_idx = 0u32;
            let mut uav_idx = 0u32;
            for slot in &plan.storage_buf_slots {
                // WebGPU forbids writable storage buffers (`var<storage, read_write>`) in vertex
                // shaders; clamp `writable` to `false` for `ShaderStage::Vertex`.
                let writable = slot.writable && plan.stage != ShaderStage::Vertex;
                let is_atomic = writable && plan.atomic_storage_buf_keys.contains(&slot.key);
                let arr_ty = if is_atomic {
                    *atomic_u32_runtime_arr_ty_opt.get_or_insert_with(|| {
                        let atomic_u32_ty =
                            insert_type(&mut module, None, TypeInner::Atomic(Scalar::U32));
                        insert_type(
                            &mut module,
                            None,
                            TypeInner::Array {
                                base: atomic_u32_ty,
                                size: ArraySize::Dynamic,
                                stride: 4,
                            },
                        )
                    })
                } else {
                    u32_runtime_arr_ty
                };
                let preferred_binding = binding_base.saturating_add(next_extra_binding);
                next_extra_binding = next_extra_binding.saturating_add(1);
                let binding_num = alloc_group0_binding(&mut used_group0_bindings, preferred_binding);
                let (name, access, kind) = if writable {
                    let n = format!("uav_buf{uav_idx}");
                    uav_idx += 1;
                    (
                        n,
                        StorageAccess::LOAD | StorageAccess::STORE,
                        "storage",
                    )
                } else {
                    let n = format!("sbuf{srv_idx}");
                    srv_idx += 1;
                    (n, StorageAccess::LOAD, "read-only-storage")
                };
                let g = module.global_variables.append(
                    GlobalVariable {
                        name: Some(name.clone()),
                        space: AddressSpace::Storage { access },
                        binding: Some(ResourceBinding {
                            group: 0,
                            binding: binding_num,
                        }),
                        ty: arr_ty,
                        init: None,
                        memory_decorations: MemoryDecorations::empty(),
                    },
                    Span::UNDEFINED,
                );
                storage_buf_globals.insert(slot.key, (g, writable, is_atomic));
                if plan.atomic_only_storage_keys.contains(&slot.key) {
                    atomic_only_slots.insert((0, binding_num));
                }
                let source = slot.key.to_source();
                emitted_bindings.push(WgslBindingInfo {
                    group: 0,
                    binding: binding_num,
                    kind,
                    name,
                    view_dimension: None,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    highest_vec4_offset: None,
                    source,
                    unresolved_reason: if source.is_none() {
                        plan.storage_buf_unresolved_reasons
                            .get(&slot.key)
                            .map(|r| r.as_str())
                    } else {
                        None
                    },
                    sample_type: None,
                });
            }
        }

        // Wire cross-kind CBVs that share the exact same canonical descriptor source as an
        // existing storage buffer directly to that storage buffer's `GlobalVariable`.
        for (cbv_key, sbuf_key) in cbv_merged_to_sbuf {
            if let Some(&(g, _, _)) = storage_buf_globals.get(&sbuf_key) {
                cb_globals.insert(cbv_key, CbvGlobalTarget::Storage { global: g });
                cbv_merged_into_storage += 1;
            }
        }
        for (cbv_key, sbuf_key) in cbv_dynamic_to_sbuf {
            if let Some(&(g, _, _)) = storage_buf_globals.get(&sbuf_key) {
                cb_dynamic_storage_globals.insert(cbv_key, g);
            }
        }

        // WebGPU forbids writable storage textures in vertex shaders.
        super::mimg_atomic::declare_storage_tex_globals(
            &mut module,
            plan,
            binding_base,
            &mut next_extra_binding,
            &mut used_group0_bindings,
            &mut storage_tex_globals,
            &mut atomic_image_globals,
            &mut bounded_only_stex_slots,
            &mut emitted_bindings,
        );

        let lds_is_atomic =
            plan.uses_lds && plan.uses_lds_atomics && plan.stage == ShaderStage::Compute;
        let lds_global = if plan.uses_lds && plan.stage == ShaderStage::Compute {
            let lds_elem_ty = if lds_is_atomic {
                insert_type(&mut module, None, TypeInner::Atomic(Scalar::U32))
            } else {
                u32_ty
            };
            let lds_arr_ty = insert_type(
                &mut module,
                None,
                TypeInner::Array {
                    base: lds_elem_ty,
                    size: ArraySize::Constant(
                        NonZeroU32::new(plan.lds_dwords).unwrap_or(NonZeroU32::MIN),
                    ),
                    stride: 4,
                },
            );
            Some(module.global_variables.append(
                GlobalVariable {
                    name: Some("lds".to_string()),
                    space: AddressSpace::WorkGroup,
                    binding: None,
                    ty: lds_arr_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let wave_lds_global = if plan.uses_wave_lds && plan.stage == ShaderStage::Compute {
            let wave_lds_dwords =
                super::lds_extended::compute_wave_lds_dwords(plan.workgroup_size);
            let wave_arr_ty = insert_type(
                &mut module,
                None,
                TypeInner::Array {
                    base: u32_ty,
                    size: ArraySize::Constant(
                        NonZeroU32::new(wave_lds_dwords).unwrap_or(NonZeroU32::MIN),
                    ),
                    stride: 4,
                },
            );
            Some(module.global_variables.append(
                GlobalVariable {
                    name: Some("pg6_wave_lds".to_string()),
                    space: AddressSpace::WorkGroup,
                    binding: None,
                    ty: wave_arr_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let mut rodata_pool_globals: Vec<(Handle<GlobalVariable>, u32)> =
            Vec::with_capacity(plan.rodata_pools.len());
        for (pool_id, pool) in plan.rodata_pools.iter().enumerate() {
            let word_count = (pool.dwords.len() as u32).max(1);
            let arr_ty = insert_type(
                &mut module,
                None,
                TypeInner::Array {
                    base: u32_ty,
                    size: ArraySize::Constant(
                        NonZeroU32::new(word_count).unwrap_or(NonZeroU32::MIN),
                    ),
                    stride: 4,
                },
            );
            let mut components = Vec::with_capacity(pool.dwords.len().max(1));
            for &word in &pool.dwords {
                let lit = module
                    .global_expressions
                    .append(Expression::Literal(naga::Literal::U32(word)), Span::UNDEFINED);
                components.push(lit);
            }
            if components.is_empty() {
                components.push(
                    module
                        .global_expressions
                        .append(Expression::Literal(naga::Literal::U32(0)), Span::UNDEFINED),
                );
            }
            let init_expr = module.global_expressions.append(
                Expression::Compose {
                    ty: arr_ty,
                    components,
                },
                Span::UNDEFINED,
            );
            let global = module.global_variables.append(
                GlobalVariable {
                    name: Some(format!("pg6_rodata_{pool_id}")),
                    space: AddressSpace::Private,
                    binding: None,
                    ty: arr_ty,
                    init: Some(init_expr),
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            );
            rodata_pool_globals.push((global, word_count));
        }

        // Runtime-owned mesh output buffer at `@group(3) @binding(0)` (`state_bridge.h`
        // `bridge::kMeshOutputGroup`). Intentionally NOT pushed into `emitted_bindings` because
        // `StateBridgeDevice::mesh_layout` appends group 3 itself and requires the stage's own
        // reflection bindings to occupy groups 0..2 only.
        let mesh_out_global = if plan.mesh_output.is_some() && plan.stage == ShaderStage::Compute {
            let mesh_binding = alloc_group_binding(&mut used_group0_bindings, MESH_OUTPUT_GROUP, 0);
            let ms_arr_ty = insert_type(
                &mut module,
                None,
                TypeInner::Array {
                    base: u32_ty,
                    size: ArraySize::Dynamic,
                    stride: 4,
                },
            );
            Some(module.global_variables.append(
                GlobalVariable {
                    name: Some("ms_out".to_string()),
                    space: AddressSpace::Storage {
                        access: StorageAccess::LOAD | StorageAccess::STORE,
                    },
                    binding: Some(ResourceBinding {
                        group: MESH_OUTPUT_GROUP,
                        binding: mesh_binding,
                    }),
                    ty: ms_arr_ty,
                    init: None,
                    memory_decorations: MemoryDecorations::empty(),
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        emitted_bindings.sort_by(|a, b| {
            (a.group, a.binding, a.kind, a.name.as_str()).cmp(&(
                b.group,
                b.binding,
                b.kind,
                b.name.as_str(),
            ))
        });
        debug_assert!(
            validate_emitted_bindings(&emitted_bindings, plan.stage).is_ok(),
            "emitted bindings violated WebGPU invariants: {:?}",
            validate_emitted_bindings(&emitted_bindings, plan.stage)
        );

        let mut func = Function {
            name: Some(plan.entry_point.clone()),
            ..Function::default()
        };

        let mut vs_in_arg = None;
        let mut vs_instance_index_arg = None;
        let mut vs_attr_by_offset: BTreeMap<(u32, u16), (u32, u8, ScalarKind)> = BTreeMap::new();
        let mut swappc_fetch_loads: Vec<(u32, SwappcFetchAttr)> = Vec::new();
        let mut legacy_uv_member_index: Option<u32> = None;
        let mut frag_in_arg = None;
        let mut frag_pos_arg = None;
        let mut frag_front_facing_arg = None;
        let mut frag_sample_index_arg = None;
        let mut frag_attr_member_index = BTreeMap::new();
        let mut vs_out_local = None;
        let mut vs_param_member_index = BTreeMap::new();
        let mut ps_out_local = None;
        let mut ps_mrt_member_index = BTreeMap::new();
        let mut ps_depth_member_index = None;
        let mut ps_sample_mask_member_index = None;

        // Stage inputs and outputs
        match plan.stage {
            ShaderStage::Vertex => {
                match plan.vertex_input_mode {
                    VertexInputMode::VertexIndex => {
                        func.arguments.push(FunctionArgument {
                            name: Some("vertex_index".to_string()),
                            ty: u32_ty,
                            binding: Some(Binding::BuiltIn(BuiltIn::VertexIndex)),
                        });
                        vs_in_arg = Some(0);
                    }
                    VertexInputMode::Attributes => {
                        let mut members = vec![StructMember {
                            name: Some("vertex_index".to_string()),
                            ty: u32_ty,
                            binding: Some(Binding::BuiltIn(BuiltIn::VertexIndex)),
                            offset: 0,
                        }];
                        let mut cur_offset = 4u32;
                        let mut max_align = 4u32;
                        let mut vec2_u32_ty: Option<Handle<Type>> = None;
                        let mut vec4_i32_ty: Option<Handle<Type>> = None;
                        for (attr_idx, attr) in plan.vertex_attrs.iter().enumerate() {
                            let scalar_kind = match attr.component_type {
                                "u32" => ScalarKind::Uint,
                                "i32" => ScalarKind::Sint,
                                _ => ScalarKind::Float,
                            };
                            let (ty, align, size) = match (scalar_kind, attr.components) {
                                (ScalarKind::Uint, 1) => (u32_ty, 4u32, 4u32),
                                (ScalarKind::Uint, 2) => (
                                    *vec2_u32_ty.get_or_insert_with(|| {
                                        insert_type(
                                            &mut module,
                                            None,
                                            TypeInner::Vector {
                                                size: VectorSize::Bi,
                                                scalar: Scalar::U32,
                                            },
                                        )
                                    }),
                                    8u32,
                                    8u32,
                                ),
                                (ScalarKind::Uint, 3) => (vec3_u32_ty, 16u32, 12u32),
                                (ScalarKind::Uint, _) => (vec4_u32_ty, 16u32, 16u32),
                                (ScalarKind::Sint, 1) => (i32_ty, 4u32, 4u32),
                                (ScalarKind::Sint, 2) => (vec2_i32_ty, 8u32, 8u32),
                                (ScalarKind::Sint, 3) => (vec3_i32_ty, 16u32, 12u32),
                                (ScalarKind::Sint, _) => (
                                    *vec4_i32_ty.get_or_insert_with(|| {
                                        insert_type(
                                            &mut module,
                                            None,
                                            TypeInner::Vector {
                                                size: VectorSize::Quad,
                                                scalar: Scalar::I32,
                                            },
                                        )
                                    }),
                                    16u32,
                                    16u32,
                                ),
                                (_, 1) => (f32_ty, 4u32, 4u32),
                                (_, 2) => (vec2_f32_ty, 8u32, 8u32),
                                (_, 3) => (vec3_f32_ty, 16u32, 12u32),
                                (_, _) => (vec4_f32_ty, 16u32, 16u32),
                            };
                            cur_offset = align_up(cur_offset, align);
                            max_align = max_align.max(align);
                            let member_idx = members.len() as u32;
                            if let Some(byte_off) = attr.byte_offset {
                                vs_attr_by_offset.insert(
                                    (attr.vb_slot, byte_off),
                                    (member_idx, attr.components, scalar_kind),
                                );
                            }
                            if let Some(&sw_attr) = plan
                                .swappc_fetch_attrs
                                .iter()
                                .find(|a| a.location == attr.location)
                            {
                                swappc_fetch_loads.push((member_idx, sw_attr));
                            }
                            if plan.legacy_uv_attr_index == Some(attr_idx) {
                                legacy_uv_member_index = Some(member_idx);
                            }
                            members.push(StructMember {
                                name: Some(attr.name.clone()),
                                ty,
                                binding: Some(Binding::Location {
                                    location: attr.location,
                                    interpolation: None,
                                    sampling: None,
                                    blend_src: None,
                                    per_primitive: false,
                                }),
                                offset: cur_offset,
                            });
                            cur_offset = cur_offset.saturating_add(size);
                        }
                        let span = align_up(cur_offset, max_align);
                        let vs_in_ty = insert_type(
                            &mut module,
                            Some("VsIn".to_string()),
                            TypeInner::Struct { members, span },
                        );
                        func.arguments.push(FunctionArgument {
                            name: Some("vs_in".to_string()),
                            ty: vs_in_ty,
                            binding: None,
                        });
                        vs_in_arg = Some(0);
                    }
                    VertexInputMode::None => {}
                }
                if plan.vs_uses_instance_index {
                    let arg_idx = func.arguments.len() as u32;
                    func.arguments.push(FunctionArgument {
                        name: Some("instance_index".to_string()),
                        ty: u32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::InstanceIndex)),
                    });
                    vs_instance_index_arg = Some(arg_idx);
                }

                let mut out_members = vec![StructMember {
                    name: Some("position".to_string()),
                    ty: vec4_f32_ty,
                    binding: Some(Binding::BuiltIn(BuiltIn::Position { invariant: false })),
                    offset: 0,
                }];
                let mut offset = 16u32;
                for &param_idx in &plan.vs_params {
                    let member_idx = out_members.len() as u32;
                    vs_param_member_index.insert(param_idx, member_idx);
                    out_members.push(StructMember {
                        name: Some(format!("param_{param_idx}")),
                        ty: vec4_f32_ty,
                        binding: Some(Binding::Location {
                            location: u32::from(param_idx),
                            interpolation: Some(Interpolation::Perspective),
                            sampling: Some(Sampling::Center),
                            blend_src: None,
                            per_primitive: false,
                        }),
                        offset,
                    });
                    offset += 16;
                }
                let vs_out_ty = insert_type(
                    &mut module,
                    Some("VsOut".to_string()),
                    TypeInner::Struct {
                        members: out_members,
                        span: offset,
                    },
                );
                func.result = Some(FunctionResult {
                    ty: vs_out_ty,
                    binding: None,
                });
                let out_local = func.local_variables.append(
                    LocalVariable {
                        name: Some("vs_out".to_string()),
                        ty: vs_out_ty,
                        init: None,
                    },
                    Span::UNDEFINED,
                );
                vs_out_local = Some(out_local);
            }
            ShaderStage::Fragment => {
                if !plan.frag_attrs.is_empty() {
                    let mut in_members = Vec::with_capacity(plan.frag_attrs.len());
                    let mut offset = 0u32;
                    for &attr in &plan.frag_attrs {
                        let member_idx = in_members.len() as u32;
                        frag_attr_member_index.insert(attr, member_idx);
                        let interp = plan
                            .frag_attr_interp
                            .get(&attr)
                            .copied()
                            .unwrap_or_default();
                        in_members.push(StructMember {
                            name: Some(format!("attr_{attr}")),
                            ty: vec4_f32_ty,
                            binding: Some(Binding::Location {
                                location: u32::from(attr),
                                interpolation: Some(interp.interpolation),
                                sampling: interp.sampling,
                                blend_src: None,
                                per_primitive: false,
                            }),
                            offset,
                        });
                        offset += 16;
                    }
                    let frag_in_ty = insert_type(
                        &mut module,
                        Some("FragIn".to_string()),
                        TypeInner::Struct {
                            members: in_members,
                            span: offset,
                        },
                    );
                    func.arguments.push(FunctionArgument {
                        name: Some("frag_in".to_string()),
                        ty: frag_in_ty,
                        binding: None,
                    });
                    frag_in_arg = Some(0);
                }
                if plan.frag_inputs.needs_position {
                    let arg_idx = func.arguments.len() as u32;
                    func.arguments.push(FunctionArgument {
                        name: Some("frag_pos".to_string()),
                        ty: vec4_f32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::Position { invariant: false })),
                    });
                    frag_pos_arg = Some(arg_idx);
                }
                if plan.frag_inputs.needs_front_facing {
                    let arg_idx = func.arguments.len() as u32;
                    func.arguments.push(FunctionArgument {
                        name: Some("frag_front_facing".to_string()),
                        ty: bool_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::FrontFacing)),
                    });
                    frag_front_facing_arg = Some(arg_idx);
                }
                if plan.frag_inputs.needs_sample_index {
                    let arg_idx = func.arguments.len() as u32;
                    func.arguments.push(FunctionArgument {
                        name: Some("frag_sample_index".to_string()),
                        ty: u32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::SampleIndex)),
                    });
                    frag_sample_index_arg = Some(arg_idx);
                }

                let mut out_members = Vec::new();
                let mut offset = 0u32;
                for &mrt in &plan.ps_mrts {
                    let member_idx = out_members.len() as u32;
                    ps_mrt_member_index.insert(mrt, member_idx);
                    let mrt_ty = match plan.ps_mrt_types.get(&mrt).copied().unwrap_or_default() {
                        MrtOutputType::Float => vec4_f32_ty,
                        MrtOutputType::Uint => vec4_u32_ty,
                        MrtOutputType::Sint => vec4_i32_ty,
                    };
                    out_members.push(StructMember {
                        name: Some(format!("mrt_{mrt}")),
                        ty: mrt_ty,
                        binding: Some(Binding::Location {
                            location: u32::from(mrt),
                            interpolation: None,
                            sampling: None,
                            blend_src: None,
                            per_primitive: false,
                        }),
                        offset,
                    });
                    offset += 16;
                }
                if plan.ps_exports_depth {
                    let member_idx = out_members.len() as u32;
                    ps_depth_member_index = Some(member_idx);
                    out_members.push(StructMember {
                        name: Some("frag_depth".to_string()),
                        ty: f32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::FragDepth)),
                        offset,
                    });
                    offset += 4;
                }
                if plan.ps_exports_sample_mask {
                    let member_idx = out_members.len() as u32;
                    ps_sample_mask_member_index = Some(member_idx);
                    out_members.push(StructMember {
                        name: Some("frag_sample_mask".to_string()),
                        ty: u32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::SampleMask)),
                        offset,
                    });
                    offset += 4;
                }
                let ps_out_span = align_up(offset, if plan.ps_mrts.is_empty() { 4 } else { 16 });
                let ps_out_ty = insert_type(
                    &mut module,
                    Some("PsOut".to_string()),
                    TypeInner::Struct {
                        members: out_members,
                        span: ps_out_span,
                    },
                );
                func.result = Some(FunctionResult {
                    ty: ps_out_ty,
                    binding: None,
                });
                let out_local = func.local_variables.append(
                    LocalVariable {
                        name: Some("ps_out".to_string()),
                        ty: ps_out_ty,
                        init: None,
                    },
                    Span::UNDEFINED,
                );
                ps_out_local = Some(out_local);
            }
            ShaderStage::Compute => {
                func.arguments.push(FunctionArgument {
                    name: Some("local_id".to_string()),
                    ty: vec3_u32_ty,
                    binding: Some(Binding::BuiltIn(BuiltIn::LocalInvocationId)),
                });
                func.arguments.push(FunctionArgument {
                    name: Some("wg_id".to_string()),
                    ty: vec3_u32_ty,
                    binding: Some(Binding::BuiltIn(BuiltIn::WorkGroupId)),
                });
                func.arguments.push(FunctionArgument {
                    name: Some("global_id".to_string()),
                    ty: vec3_u32_ty,
                    binding: Some(Binding::BuiltIn(BuiltIn::GlobalInvocationId)),
                });
                if plan.mesh_output.is_some() {
                    func.arguments.push(FunctionArgument {
                        name: Some("local_idx".to_string()),
                        ty: u32_ty,
                        binding: Some(Binding::BuiltIn(BuiltIn::LocalInvocationIndex)),
                    });
                }
            }
        }

        // Allocate VGPR locals (`var v_i: f32`) and SGPR locals (`var s_i: u32`).
        let mut vgpr_locals = BTreeMap::new();
        for &v in &plan.vgprs {
            let local = func.local_variables.append(
                LocalVariable {
                    name: Some(format!("v_{v}")),
                    ty: f32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            vgpr_locals.insert(v, local);
        }

        let mut sgpr_locals = BTreeMap::new();
        for &s in &plan.sgprs {
            let local = func.local_variables.append(
                LocalVariable {
                    name: Some(format!("s_{s}")),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            sgpr_locals.insert(s, local);
        }

        let mut lane_spill_locals = BTreeMap::new();
        let mut vgpr_lane_slots: BTreeMap<u8, Vec<(u8, Handle<LocalVariable>)>> = BTreeMap::new();
        for &(v, lane) in &plan.lane_spill_slots {
            let local = func.local_variables.append(
                LocalVariable {
                    name: Some(format!("lane_v{v}_{lane}")),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            lane_spill_locals.insert((v, lane), local);
            vgpr_lane_slots.entry(v).or_default().push((lane, local));
        }

        let subgroups_active = plan.wave_emul_mode == WaveEmulMode::Subgroups
            && matches!(plan.stage, ShaderStage::Compute | ShaderStage::Fragment);
        let vcc_is_u32 = !subgroups_active || plan.vcc_lo_scalar_written;

        let vcc_local = if plan.needs_vcc {
            Some(func.local_variables.append(
                LocalVariable {
                    name: Some("vcc".to_string()),
                    ty: if vcc_is_u32 { u32_ty } else { bool_ty },
                    init: None,
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let vcc_hi_local = if plan.needs_vcc_hi
            || (subgroups_active && vcc_is_u32 && !plan.is_wave32 && plan.needs_vcc)
        {
            Some(func.local_variables.append(
                LocalVariable {
                    name: Some("vcc_hi".to_string()),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let scc_local = if plan.needs_scc {
            Some(func.local_variables.append(
                LocalVariable {
                    name: Some("scc".to_string()),
                    ty: bool_ty,
                    init: None,
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let exec_local = if plan.needs_exec {
            Some(func.local_variables.append(
                LocalVariable {
                    name: Some("exec_mask".to_string()),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let m0_local = if plan.needs_m0 {
            Some(func.local_variables.append(
                LocalVariable {
                    name: Some("m0".to_string()),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            ))
        } else {
            None
        };

        let mut choice_sel_locals = Vec::with_capacity(plan.choice_count);
        for cid in 0..plan.choice_count {
            let local = func.local_variables.append(
                LocalVariable {
                    name: Some(format!("_pg6_desc_sel{cid}")),
                    ty: u32_ty,
                    init: None,
                },
                Span::UNDEFINED,
            );
            choice_sel_locals.push(local);
        }

        let mut emitter = Self {
            module,
            types,
            vsharp_fetch_insts: plan.vsharp_fetch_insts.clone(),
            rodata_pool_globals,
            rodata_smem_const_loads: plan.rodata_smem_const_loads.clone(),
            rodata_smem_pool_loads: plan.rodata_smem_pool_loads.clone(),
            rodata_buf_loads: plan.rodata_buf_loads.clone(),
            indirect_smem_cbv_keys: plan.indirect_smem_cbv_keys.clone(),
            inst_tex_keys: plan.inst_tex_keys.clone(),
            inst_samp_keys: plan.inst_samp_keys.clone(),
            inst_storage_buf_keys: plan.inst_storage_buf_keys.clone(),
            inst_storage_tex_keys: plan.inst_storage_tex_keys.clone(),
            inst_storage_buf_dispatches: plan.inst_storage_buf_dispatches.clone(),
            inst_storage_tex_dispatches: plan.inst_storage_tex_dispatches.clone(),
            inst_tex_dispatches: plan.inst_tex_dispatches.clone(),
            inst_samp_dispatches: plan.inst_samp_dispatches.clone(),
            bounded_choice_shifted_by_2: plan.bounded_choice_shifted_by_2.clone(),
            choice_def_writes: plan.choice_def_writes.clone(),
            choice_sel_locals,
            vertex_storage_buf_insts: plan.vertex_storage_buf_insts.clone(),
            vertex_fetch_vb_slots: plan.vertex_fetch_vb_slots.clone(),
            cb_globals,
            cb_dynamic_storage_globals,
            tex_swizzles: super::srv_swizzle::bind_tex_swizzles(&plan.tex_swizzles, &tex_globals),
            tex_globals,
            tex_compare_globals,
            int_tex_globals,
            samp_globals,
            samp_compare_globals,
            storage_buf_globals,
            storage_tex_globals,
            atomic_image_globals,
            lds_global,
            lds_dwords: plan.lds_dwords,
            wave_lds_global,
            wave_emul_mode: plan.wave_emul_mode,
            is_wave32: plan.is_wave32,
            emitted_subgroup_ops: false,
            subgroup_invocation_id_arg: None,
            subgroup_size_arg: None,
            mesh_out_global,
            mesh_output: plan.mesh_output,
            emitted_bindings,
            atomic_only_slots,
            bounded_only_stex_slots,
            cbv_merged_into_storage,
            uniform_promoted_to_storage,
            stage: plan.stage,
            workgroup_size: plan.workgroup_size,
            compute_seed_wg_sgprs: plan.compute_seed_wg_sgprs.clone(),
            compute_seed_tg_size_sgpr: plan.compute_seed_tg_size_sgpr,
            tsharp_dims: plan.tsharp_dims.clone(),
            scalar_root_const_seeds,
            func,
            helper_u32_to_f32: None,
            helper_unpack2x16float: None,
            helper_pack2x16float: None,
            helper_perm_b32: None,
            helper_rt_f32: None,
            helper_rt_u32: None,
            helper_rt_i32: None,
            helper_rt_vec2_f32: None,
            helper_pg6_load32: None,
            helper_pg6_bvh_intersect: None,
            dyn_heap: None, cube_array_heap: None, tex_bank_heap: None, mubuf_format_analysis: Default::default(), sbuf_idxen_strides: Default::default(), exp_compr_unpack_insts: BTreeMap::new(),
            vgpr_locals,
            sgpr_locals,
            lane_spill_locals,
            vgpr_lane_slots,
            vcc_local,
            vcc_hi_local,
            vcc_is_u32,
            scc_local,
            exec_local,
            exec_known_one: true,
            sgpr_const_mask: 0,
            lds_pending_hazard: LdsHazard::None,
            m0_local,
            structured_cf: false,
            cf_depth: 0,
            cf_nonuniform_return: false,
            cf_local_counter: 0,
            ps_pending_vm_discard: false,
            vs_out_local,
            vs_param_member_index,
            ps_out_local,
            ps_mrt_member_index,
            ps_mrt_types: plan.ps_mrt_types.clone(),
            ps_depth_member_index,
            ps_sample_mask_member_index,
            frag_in_arg,
            frag_pos_arg,
            frag_front_facing_arg,
            frag_sample_index_arg,
            frag_inputs: plan.frag_inputs.clone(),
            frag_attr_member_index,
            frag_f16_slot_map: plan.frag_f16_interp.slot_map.clone(),
            active_sdwa_src0: None,
            active_sdwa_src1: None,
            active_dpp_src0_u32: None,
            vs_in_arg,
            vs_instance_index_arg,
            vs_attr_by_offset,
            swappc_fetch_loads,
            has_buffer_fetch: plan.has_buffer_fetch,
            legacy_uv_member_index,
            vertex_input_mode: plan.vertex_input_mode,
            translated_op_count: 0,
            unsupported_op_count: 0,
            unsupported_comments: Vec::new(),
            note_comments: Vec::new(), fallback_stats: Default::default(),
        };

        emitter.emit_prologue();
        emitter
    }

    #[inline]
    pub(super) fn flatten_subgroup_workgroup(&self) -> bool {
        self.stage == ShaderStage::Compute
            && self.mesh_output.is_none()
            && self.subgroups_active()
            && (self.workgroup_size[1] > 1 || self.workgroup_size[2] > 1)
    }

    pub(super) fn emit_prologue(&mut self) {
        // Zero-initialize all declared VGPRs, SGPRs, VCC, SCC, and stage output structs.
        let vgpr_list: Vec<(u8, Handle<LocalVariable>)> =
            self.vgpr_locals.iter().map(|(&k, &v)| (k, v)).collect();
        for (_, local) in &vgpr_list {
            let z = self.lit_f32(0.0);
            self.store_local(*local, z);
        }
        let sgpr_list: Vec<(u8, Handle<LocalVariable>)> =
            self.sgpr_locals.iter().map(|(&k, &v)| (k, v)).collect();
        for (_, local) in &sgpr_list {
            let z = self.lit_u32(0);
            self.store_local(*local, z);
        }
        let lane_list: Vec<Handle<LocalVariable>> =
            self.lane_spill_locals.values().copied().collect();
        for local in lane_list {
            let z = self.lit_u32(0);
            self.store_local(local, z);
        }
        if let Some(vcc) = self.vcc_local {
            let init_val = if self.vcc_is_u32 {
                self.lit_u32(0)
            } else {
                self.lit_bool(false)
            };
            self.store_local(vcc, init_val);
        }
        if let Some(vcc_hi) = self.vcc_hi_local {
            let z = self.lit_u32(0);
            self.store_local(vcc_hi, z);
        }
        if let Some(scc) = self.scc_local {
            let f = self.lit_bool(false);
            self.store_local(scc, f);
        }
        if let Some(exec) = self.exec_local {
            // One WGSL invocation models one active wave lane.
            let one = self.lit_u32(1);
            self.store_local(exec, one);
        }
        if let Some(m0) = self.m0_local {
            let z = self.lit_u32(0);
            self.store_local(m0, z);
        }
        // Seed scalar-read console user-data SGPRs from their `RootConstants` uniform buffers.
        if !self.scalar_root_const_seeds.is_empty() {
            let seeds = self.scalar_root_const_seeds.clone();
            let mut cached_vec: Option<(Handle<GlobalVariable>, u32, Handle<Expression>)> = None;
            for (reg, global, vec_idx, comp_idx) in seeds {
                if !self.sgpr_locals.contains_key(&reg) {
                    continue;
                }
                let vec_val = match cached_vec {
                    Some((cg, cv, handle)) if cg == global && cv == vec_idx => handle,
                    _ => {
                        let base_ptr = self.raw_expr(Expression::GlobalVariable(global));
                        let data_ptr = self.emit_expr(Expression::AccessIndex {
                            base: base_ptr,
                            index: 0,
                        });
                        let vec_ptr = self.emit_expr(Expression::AccessIndex {
                            base: data_ptr,
                            index: vec_idx,
                        });
                        let loaded = self.emit_expr(Expression::Load { pointer: vec_ptr });
                        cached_vec = Some((global, vec_idx, loaded));
                        loaded
                    }
                };
                let comp = self.emit_expr(Expression::AccessIndex {
                    base: vec_val,
                    index: comp_idx,
                });
                self.store_sgpr_u32(reg, comp);
            }
        }

        // Stage-specific prologue bindings into VGPRs & default output struct values.
        match self.stage {
            ShaderStage::Vertex => {
                if let Some(out_local) = self.vs_out_local {
                    let out_ty = self.func.local_variables[out_local].ty;
                    let zero_struct = self.raw_expr(Expression::ZeroValue(out_ty));
                    self.store_local(out_local, zero_struct);
                    // Default position = vec4<f32>(0.0, 0.0, 0.0, 1.0)
                    let c0 = self.lit_f32(0.0);
                    let c1 = self.lit_f32(0.0);
                    let c2 = self.lit_f32(0.0);
                    let c3 = self.lit_f32(1.0);
                    let default_pos = self.emit_expr(Expression::Compose {
                        ty: self.types.vec4_f32_ty,
                        components: vec![c0, c1, c2, c3],
                    });
                    let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                    let pos_ptr = self.emit_expr(Expression::AccessIndex {
                        base: base_ptr,
                        index: 0,
                    });
                    self.func.body.push(
                        Statement::Store {
                            pointer: pos_ptr,
                            value: default_pos,
                        },
                        Span::UNDEFINED,
                    );
                }

                if let Some(arg_idx) = self.vs_in_arg {
                    match self.vertex_input_mode {
                        VertexInputMode::VertexIndex => {
                            let vi = self.raw_expr(Expression::FunctionArgument(arg_idx));
                            self.store_vgpr_u32(0, vi);
                        }
                        VertexInputMode::Attributes => {
                            let vs_in = self.raw_expr(Expression::FunctionArgument(arg_idx));
                            if self.has_buffer_fetch || !self.swappc_fetch_loads.is_empty() {
                                // Provide SV_VertexID in v0 prior to buffer/fetch-shader attribute loads.
                                if self.vgpr_locals.contains_key(&0) {
                                    let vi = self.emit_expr(Expression::AccessIndex {
                                        base: vs_in,
                                        index: 0,
                                    });
                                    self.store_vgpr_u32(0, vi);
                                }
                            } else {
                                // Legacy multi-VGPR attribute input without MUBUF/MTBUF fetches.
                                let pos = self.emit_expr(Expression::AccessIndex {
                                    base: vs_in,
                                    index: 1,
                                });
                                for c in 0..4u32 {
                                    let reg = c as u8;
                                    if self.vgpr_locals.contains_key(&reg) {
                                        let comp = self.emit_expr(Expression::AccessIndex {
                                            base: pos,
                                            index: c,
                                        });
                                        self.store_vgpr_f32(reg, comp);
                                    }
                                }
                            }
                            if let Some(uv_member_idx) = self.legacy_uv_member_index {
                                let uv = self.emit_expr(Expression::AccessIndex {
                                    base: vs_in,
                                    index: uv_member_idx,
                                });
                                for c in 0..2u32 {
                                    let reg = 4 + c as u8;
                                    if self.vgpr_locals.contains_key(&reg) {
                                        let comp = self.emit_expr(Expression::AccessIndex {
                                            base: uv,
                                            index: c,
                                        });
                                        self.store_vgpr_f32(reg, comp);
                                    }
                                }
                            }
                        }
                        VertexInputMode::None => {}
                    }
                }
                if let Some(inst_arg_idx) = self.vs_instance_index_arg
                    && self.vgpr_locals.contains_key(&3)
                {
                    let ii = self.raw_expr(Expression::FunctionArgument(inst_arg_idx));
                    self.store_vgpr_u32(3, ii);
                }
            }
            ShaderStage::Fragment => {
                if let Some(out_local) = self.ps_out_local {
                    let out_ty = self.func.local_variables[out_local].ty;
                    let zero_struct = self.raw_expr(Expression::ZeroValue(out_ty));
                    self.store_local(out_local, zero_struct);
                    if let Some(mask_idx) = self.ps_sample_mask_member_index {
                        let full_cov = self.lit_u32(u32::MAX);
                        let base_ptr = self.raw_expr(Expression::LocalVariable(out_local));
                        let mask_ptr = self.emit_expr(Expression::AccessIndex {
                            base: base_ptr,
                            index: mask_idx,
                        });
                        self.func.body.push(
                            Statement::Store {
                                pointer: mask_ptr,
                                value: full_cov,
                            },
                            Span::UNDEFINED,
                        );
                    }
                }
                if !self.frag_inputs.seeds.is_empty() {
                    let seeds = self.frag_inputs.seeds.clone();
                    for (reg_u32, kind) in seeds {
                        let Ok(reg) = u8::try_from(reg_u32) else {
                            continue;
                        };
                        if !self.vgpr_locals.contains_key(&reg) {
                            continue;
                        }
                        match kind {
                            FragInputSeedKind::PosX => {
                                if let Some(arg) = self.frag_pos_arg {
                                    let pos = self.raw_expr(Expression::FunctionArgument(arg));
                                    let x = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 0,
                                    });
                                    self.store_vgpr_f32(reg, x);
                                }
                            }
                            FragInputSeedKind::PosY => {
                                if let Some(arg) = self.frag_pos_arg {
                                    let pos = self.raw_expr(Expression::FunctionArgument(arg));
                                    let y = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 1,
                                    });
                                    self.store_vgpr_f32(reg, y);
                                }
                            }
                            FragInputSeedKind::PosZ => {
                                if let Some(arg) = self.frag_pos_arg {
                                    let pos = self.raw_expr(Expression::FunctionArgument(arg));
                                    let z = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 2,
                                    });
                                    self.store_vgpr_f32(reg, z);
                                }
                            }
                            FragInputSeedKind::PosW => {
                                // Xbox D3D12 POS_W_FLOAT is clip.w = 1.0 / @builtin(position).w.
                                if let Some(arg) = self.frag_pos_arg {
                                    let pos = self.raw_expr(Expression::FunctionArgument(arg));
                                    let inv_w = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 3,
                                    });
                                    let one = self.lit_f32(1.0);
                                    let clip_w = self.emit_bin(BinaryOperator::Divide, one, inv_w);
                                    self.store_vgpr_f32(reg, clip_w);
                                }
                            }
                            FragInputSeedKind::FrontFace => {
                                // Xbox GFX10.3 FRONT_FACE is f32 +1.0 (front) / -1.0 (back).
                                if let Some(arg) = self.frag_front_facing_arg {
                                    let ff = self.raw_expr(Expression::FunctionArgument(arg));
                                    let pos_one = self.lit_f32(1.0);
                                    let neg_one = self.lit_f32(-1.0);
                                    let val = self.emit_select(ff, pos_one, neg_one);
                                    self.store_vgpr_f32(reg, val);
                                }
                            }
                            FragInputSeedKind::Ancillary => {
                                if let Some(arg) = self.frag_sample_index_arg {
                                    let si = self.raw_expr(Expression::FunctionArgument(arg));
                                    let mask = self.lit_u32(0xF);
                                    let masked = self.emit_bin(BinaryOperator::And, si, mask);
                                    let sh8 = self.lit_u32(8);
                                    let shifted =
                                        self.emit_bin(BinaryOperator::ShiftLeft, masked, sh8);
                                    self.store_vgpr_u32(reg, shifted);
                                }
                            }
                            FragInputSeedKind::PosFixedPt => {
                                if let Some(arg) = self.frag_pos_arg {
                                    let pos = self.raw_expr(Expression::FunctionArgument(arg));
                                    let x = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 0,
                                    });
                                    let y = self.emit_expr(Expression::AccessIndex {
                                        base: pos,
                                        index: 1,
                                    });
                                    let zero = self.lit_f32(0.0);
                                    let max_x = self.emit_expr(Expression::Math {
                                        fun: MathFunction::Max,
                                        arg: x,
                                        arg1: Some(zero),
                                        arg2: None,
                                        arg3: None,
                                    });
                                    let max_y = self.emit_expr(Expression::Math {
                                        fun: MathFunction::Max,
                                        arg: y,
                                        arg1: Some(zero),
                                        arg2: None,
                                        arg3: None,
                                    });
                                    let ux = self.emit_expr(Expression::As {
                                        expr: max_x,
                                        kind: ScalarKind::Uint,
                                        convert: Some(4),
                                    });
                                    let uy = self.emit_expr(Expression::As {
                                        expr: max_y,
                                        kind: ScalarKind::Uint,
                                        convert: Some(4),
                                    });
                                    let mask16 = self.lit_u32(0xFFFF);
                                    let px = self.emit_bin(BinaryOperator::And, ux, mask16);
                                    let py = self.emit_bin(BinaryOperator::And, uy, mask16);
                                    let sh16 = self.lit_u32(16);
                                    let py_hi = self.emit_bin(BinaryOperator::ShiftLeft, py, sh16);
                                    let packed =
                                        self.emit_bin(BinaryOperator::InclusiveOr, px, py_hi);
                                    self.store_vgpr_u32(reg, packed);
                                }
                            }
                        }
                    }
                }
            }
            ShaderStage::Compute => {
                // Seed GFX10.3 compute/mesh thread ID VGPRs:
                //   mesh:    v0 = local_invocation_index, v1 = local_id.y, v2 = local_id.z
                //   compute: v0 = local_id.x, v1 = local_id.y, v2 = local_id.z
                // When Naga requires a 1D flattened `@workgroup_size(X*Y*Z, 1, 1)` for
                // `@builtin(subgroup_invocation_id)`, recover the exact native 2D/3D
                // `(x, y, z)` coordinates from row-major `local_id.x` (`#2419`).
                let local_id = self.raw_expr(Expression::FunctionArgument(0));
                if self.flatten_subgroup_workgroup() {
                    let [wx, wy, wz] = self.workgroup_size;
                    let wx = wx.max(1);
                    let wy = wy.max(1);
                    let wz = wz.max(1);
                    let flat = self.emit_expr(Expression::AccessIndex {
                        base: local_id,
                        index: 0,
                    });
                    let div_u32 = |s: &mut Self, val: Handle<Expression>, d: u32| -> Handle<Expression> {
                        if d <= 1 {
                            val
                        } else if d.is_power_of_two() {
                            let sh = s.lit_u32(d.trailing_zeros());
                            s.emit_bin(BinaryOperator::ShiftRight, val, sh)
                        } else {
                            let dl = s.lit_u32(d);
                            s.emit_bin(BinaryOperator::Divide, val, dl)
                        }
                    };
                    let rem_u32 = |s: &mut Self, val: Handle<Expression>, d: u32| -> Handle<Expression> {
                        if d <= 1 {
                            s.lit_u32(0)
                        } else if d.is_power_of_two() {
                            let mask = s.lit_u32(d - 1);
                            s.emit_bin(BinaryOperator::And, val, mask)
                        } else {
                            let dl = s.lit_u32(d);
                            s.emit_bin(BinaryOperator::Modulo, val, dl)
                        }
                    };
                    if self.vgpr_locals.contains_key(&0) {
                        let lx = if self.mesh_output.is_some() { flat } else { rem_u32(self, flat, wx) };
                        self.store_vgpr_u32(0, lx);
                    }
                    if self.vgpr_locals.contains_key(&1) {
                        let ly = if wy <= 1 {
                            self.lit_u32(0)
                        } else {
                            let q = div_u32(self, flat, wx);
                            if wz <= 1 { q } else { rem_u32(self, q, wy) }
                        };
                        self.store_vgpr_u32(1, ly);
                    }
                    if self.vgpr_locals.contains_key(&2) {
                        let lz = if wz <= 1 {
                            self.lit_u32(0)
                        } else {
                            div_u32(self, flat, wx.saturating_mul(wy))
                        };
                        self.store_vgpr_u32(2, lz);
                    }
                } else {
                    for c in 0..3u32 {
                        let reg = c as u8;
                        if self.vgpr_locals.contains_key(&reg) {
                            let comp = if c == 0 && self.mesh_output.is_some() {
                                self.raw_expr(Expression::FunctionArgument(3))
                            } else {
                                self.emit_expr(Expression::AccessIndex {
                                    base: local_id,
                                    index: c,
                                })
                            };
                            self.store_vgpr_u32(reg, comp);
                        }
                    }
                }
                // GFX10.3 NGG fast-launch Mesh shaders receive the linear workgroup ID packed in
                // `v5[31:7]` (`v5 = (wg_linear << 7) | (local_invocation_index & 0x7Fu)`): real
                // mesh shaders extract `SV_GroupID` via `v_lshrrev_b32 v5, 7, v5` (multi-wave
                // LDS broadcast) or `v_readfirstlane_b32 sN, v5; s_lshr_b32 sM, sN, 7`.
                if self.mesh_output.is_some() && self.vgpr_locals.contains_key(&5) {
                    let wg_linear = self.emit_mesh_wg_linear();
                    let sh7 = self.lit_u32(7);
                    let wg_hi = self.emit_bin(BinaryOperator::ShiftLeft, wg_linear, sh7);
                    let local_idx = self.raw_expr(Expression::FunctionArgument(3));
                    let mask7 = self.lit_u32(0x7F);
                    let lane_lo = self.emit_bin(BinaryOperator::And, local_idx, mask7);
                    let packed_v5 = self.emit_bin(BinaryOperator::InclusiveOr, wg_hi, lane_lo);
                    self.store_vgpr_u32(5, packed_v5);
                }
                // GFX10.3 NGG/Mesh `merged_wave_info` in `s3`: [27:24]=wave_id_in_tg, [31:28]=num_waves.
                if self.mesh_output.is_some() && self.sgpr_locals.contains_key(&3) {
                    let local_idx = self.raw_expr(Expression::FunctionArgument(3));
                    let wave_shift = if self.is_wave32 { 5u32 } else { 6u32 };
                    let wg_threads = self.workgroup_size[0]
                        .saturating_mul(self.workgroup_size[1])
                        .saturating_mul(self.workgroup_size[2])
                        .max(1);
                    let num_waves = wg_threads.div_ceil(1u32 << wave_shift);
                    let sh = self.lit_u32(wave_shift);
                    let wave_id = self.emit_bin(BinaryOperator::ShiftRight, local_idx, sh);
                    let mask4 = self.lit_u32(0xF);
                    let wave_id4 = self.emit_bin(BinaryOperator::And, wave_id, mask4);
                    let sh24 = self.lit_u32(24);
                    let wave_bits = self.emit_bin(BinaryOperator::ShiftLeft, wave_id4, sh24);
                    let num_bits = self.lit_u32((num_waves & 0xF) << 28);
                    let merged = self.emit_bin(BinaryOperator::InclusiveOr, wave_bits, num_bits);
                    self.store_sgpr_u32(3, merged);
                }
                // Seed compute/mesh workgroup ID SGPRs (`s0`/`s1`/`s2` or configured base) when not overwritten.
                if !self.compute_seed_wg_sgprs.is_empty() {
                    let wg_id = self.raw_expr(Expression::FunctionArgument(1));
                    let seed_list = self.compute_seed_wg_sgprs.clone();
                    for (reg, comp_idx) in seed_list {
                        if self.sgpr_locals.contains_key(&reg)
                            && !self.scalar_root_const_seeds.iter().any(|&(r, _, _, _)| r == reg)
                        {
                            let comp = self.emit_expr(Expression::AccessIndex {
                                base: wg_id,
                                index: comp_idx,
                            });
                            self.store_sgpr_u32(reg, comp);
                        }
                    }
                }
                // Hardware `TG_SIZE` (`TG_SIZE_EN`): [5:0]=waves, [11:6]=wave_id, [24:20]=wave_id, [31]=first_wave.
                if let Some(reg) = self.compute_seed_tg_size_sgpr
                    && self.sgpr_locals.contains_key(&reg)
                    && !self.scalar_root_const_seeds.iter().any(|&(r, _, _, _)| r == reg)
                {
                    let local_idx = self.emit_compute_local_index();
                    let wsh = if self.is_wave32 { 5u32 } else { 6u32 };
                    let nw = self.workgroup_size[0].saturating_mul(self.workgroup_size[1]).saturating_mul(self.workgroup_size[2]).max(1).div_ceil(1u32 << wsh) & 0x3F;
                    let (wsh_l, m6, s6, m5, s20, z, fb, nw_l) = (self.lit_u32(wsh), self.lit_u32(0x3F), self.lit_u32(6), self.lit_u32(0x1F), self.lit_u32(20), self.lit_u32(0), self.lit_u32(0x8000_0000), self.lit_u32(nw));
                    let wid = self.emit_bin(BinaryOperator::ShiftRight, local_idx, wsh_l);
                    let w6_lo = self.emit_bin(BinaryOperator::And, wid, m6);
                    let w6 = self.emit_bin(BinaryOperator::ShiftLeft, w6_lo, s6);
                    let w20_lo = self.emit_bin(BinaryOperator::And, wid, m5);
                    let w20 = self.emit_bin(BinaryOperator::ShiftLeft, w20_lo, s20);
                    let is_first = self.emit_bin(BinaryOperator::Equal, wid, z);
                    let first = self.emit_select(is_first, fb, z);
                    let p0 = self.emit_bin(BinaryOperator::InclusiveOr, nw_l, w6);
                    let p1 = self.emit_bin(BinaryOperator::InclusiveOr, p0, w20);
                    let packed = self.emit_bin(BinaryOperator::InclusiveOr, p1, first);
                    self.store_sgpr_u32(reg, packed);
                }
                if let (Some(layout), Some(ms_global)) = (self.mesh_output, self.mesh_out_global) {
                    self.emit_mesh_prologue_init(layout, ms_global);
                }
            }
        }
    }
}
