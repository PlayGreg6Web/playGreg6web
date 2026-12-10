//! Wave64 / subgroup emulation and mesh-compute WGSL lowering library (task S5).
//!
//! Xbox Series shaders are compiled with `--wave64-emulate` (HLSL wave intrinsics assume a fixed
//! 64-lane wave) and `--mesh-compute` (mesh/amplification shaders lowered to compute). After the
//! SPIR-V translation they show up as `OpGroupNonUniform*` instructions, the `SubgroupSize` /
//! `SubgroupLocalInvocationId` built-ins, 4 x `u32` ballot masks, and mesh/task execution models.
//! Baseline WebGPU has none of that: `subgroups` is an optional feature whose subgroup size is
//! not guaranteed (and usually below 64), WGSL has no 64-bit integers, and there are no mesh
//! stages. This module provides the lowering building blocks. It never produces a silently wrong
//! shader: every wave use is either lowered under a named [`WaveStrategy`] with its
//! [`LoweringCondition`] recorded in the report, or reported as a [`WaveBlocker`] (in which case
//! the module is left untouched).
//!
//! # Levels and why
//!
//! The work is split across the three representations the converter (`convert.rs`) has:
//!
//! 1. **SPIR-V words, before `naga` parses the module** (same place and style as S3's
//!    [`crate::compat::sanitize_spirv_words`]):
//!    - [`scan_wave_usage_spirv`] classifies every wave/subgroup and mesh/task construct per entry
//!      point (attributed through the `OpFunctionCall` graph). This level is the only one that
//!      sees instructions naga 30's SPIR-V front end rejects (`OpGroupNonUniformElect`,
//!      `...BallotBitCount`, `...AllEqual`, lane masks, mesh execution models, ...), so it is
//!      where the usage report is built.
//!    - [`canonicalize_wave_spirv`] rewrites the two common naga-unsupported intrinsics into exact
//!      equivalents naga can parse: `WaveIsFirstLane` (`Elect` -> `lane == BroadcastFirst(lane)`)
//!      and `WaveActiveCountBits` / `WavePrefixCountBits` (`BallotBitCount` -> `countOneBits` of
//!      the 4 mask words, masked with a lane mask built from `SubgroupLocalInvocationId` for the
//!      scans). Both rewrites are strategy-independent identities, so the strategy is chosen once,
//!      later, on the IR.
//! 2. **naga IR, after parsing** (same place as S4's `lower_module_for_webgpu`):
//!    [`lower_wave_ops`] rewrites `Statement::Subgroup*` and the subgroup built-in entry-point
//!    arguments. Each rewritten statement becomes a `Statement::Call` to a generated helper
//!    function whose `CallResult` takes over the original result handle, so no expression handle
//!    of the input module changes meaning. This level has types (from the validator's
//!    `ModuleInfo`), the call graph and structured control flow, which the soundness checks need,
//!    and its output goes through the converter's existing validator and WGSL writer unchanged.
//! 3. **WGSL source text** for standalone, injectable libraries: the `vec2<u32>` 64-bit mask
//!    helpers ([`u64_helpers_wgsl`]) and the mesh-compute output declarations / allocation /
//!    indirect-draw helpers ([`mesh_output_wgsl`]). They are prefixed (see [`unique_wgsl_prefix`])
//!    so they can be appended to a converted module without name collisions, and only the
//!    helpers actually requested are emitted.
//!
//! # Strategies and conditions
//!
//! [`LoweringCondition`] names *why* a lowering is correct:
//!
//! - `Exact`: identical to the Wave64 result for every input.
//! - `UniformOperand`: the operation is idempotent over identical lane values (`min`, `max`,
//!   `and`, `or`, `all`, `any`, every broadcast/shuffle/read-lane) and the operand was proven
//!   uniform by this module's conservative syntactic analysis (literals, constants, uniform
//!   buffers, read-only storage, `workgroup_id`/`num_workgroups`, and pure arithmetic over them),
//!   so the result is the operand itself. Valid under every strategy and every wave size.
//! - `WorkgroupUniformControlFlow`: workgroup-shared-memory emulation (see below) whose
//!   preconditions were proven structurally.
//! - `RuntimeSubgroupSize64`: native WGSL `subgroups`; exact only if the adapter reports
//!   `subgroupMinSize == subgroupMaxSize == 64`, otherwise the shader computes over the real,
//!   smaller subgroup (approximation; the runtime must check and fall back).
//! - `Wave1Model`: approximation that models every invocation as a wave of one lane. It is
//!   self-consistent (lane count 1, lane index 0, ballot = own bit 0, reductions = own value,
//!   exclusive scans = identity) and correct only for shaders that are correct for *any* wave
//!   size; it is used only when [`WaveLoweringOptions::allow_wave1_model`] is set.
//!
//! Per-intrinsic behaviour ("blocker" = reported, module left unchanged):
//!
//! | HLSL intrinsic | naga IR | `SingleLane` | `NativeSubgroups` | `WorkgroupEmulation` (compute only) |
//! | :--- | :--- | :--- | :--- | :--- |
//! | `WaveGetLaneCount` | `BuiltIn::SubgroupSize` | `1` (Wave1Model) | `subgroup_size` (RuntimeSubgroupSize64) | `64` (Exact, any stage) |
//! | `WaveGetLaneIndex` | `BuiltIn::SubgroupInvocationId` | `0` (Wave1Model) | native (RuntimeSubgroupSize64) | `local_invocation_index & 63` (Exact) |
//! | `WaveIsFirstLane` | canonicalized to lane index + `BroadcastFirst` | `true` (Wave1Model) | native | Exact under uniform CF |
//! | `WaveActiveAllTrue/AnyTrue/Min/Max/BitAnd/BitOr` | `SubgroupCollectiveOperation` | operand if uniform (UniformOperand), else operand (Wave1Model) | native | uniform operand: UniformOperand; else WorkgroupUniformControlFlow |
//! | `WaveActiveSum/Product/BitXor` | `SubgroupCollectiveOperation` | operand (Wave1Model only) | native | WorkgroupUniformControlFlow |
//! | `WavePrefixSum/Product` (exclusive scans) | `SubgroupCollectiveOperation` | identity element `0`/`1` (Wave1Model) | native | WorkgroupUniformControlFlow; scans other than add/mul (legal SPIR-V) are rejected by naga's validator: module-level blocker |
//! | `WaveActiveBallot` | `SubgroupBallot` | `vec4(u32(p), 0, 0, 0)` (Wave1Model) | native | WorkgroupUniformControlFlow |
//! | `WaveActiveCountBits`, `WavePrefixCountBits` | canonicalized to `countOneBits` (+ lane mask) | follows ballot/lane index | follows | follows |
//! | `WaveReadLaneFirst`, `WaveReadLaneAt`, shuffles | `SubgroupGather` | operand (UniformOperand or Wave1Model) | native | WorkgroupUniformControlFlow; out-of-range/inactive source lanes return the caller's own value (SPIR-V leaves them undefined) |
//! | `QuadReadAcross*`, `QuadReadLaneAt` | `SubgroupGather` (quad) | uniform operand only, else blocker (a 1-lane quad would silently zero screen-space differences) | fragment: Exact; compute: RuntimeSubgroupSize64; vertex: blocker | blocker (D3D compute quad layout is not tied to `local_invocation_index`) |
//! | `WaveActiveAllEqual`, `WaveMatch`, `WaveMultiPrefix*`, clustered/rotate/quad-vote, lane masks | rejected by naga 30's SPIR-V front end | blocker (reported by [`scan_wave_usage_spirv`]) | blocker | blocker |
//!
//! Quad *derivatives* (`ddx`/`ddy`) are not wave operations and are never touched.
//!
//! ## Workgroup emulation soundness
//!
//! A wave is mapped to 64 consecutive `local_invocation_index` values (wave `w` = invocations
//! `64w .. 64w+63`; the last wave of a workgroup whose size is not a multiple of 64 is partial,
//! exactly like hardware where those lanes do not exist). D3D does not specify how threads are
//! packed into waves, so any program correct under D3D semantics is correct under this mapping
//! provided every lane of each wave is *active* at the operation. The helpers exchange values
//! through a `var<workgroup>` scratch array between two `workgroupBarrier()`s, which is only
//! valid when **every invocation of the workgroup reaches the call the same number of times**.
//! naga 30's validator does not check barrier uniformity (it only checks derivatives), so this
//! module proves it itself, conservatively:
//!
//! - the op's statement is not inside any `loop`;
//! - every enclosing `if`/`switch` branches on a value proven uniform by the analysis above;
//! - no `return`/`discard`/`break`/`continue` in non-uniform control flow precedes it;
//! - every call site on every call path from the entry point satisfies the same rules;
//! - every entry point reaching it is a compute entry point with a fixed workgroup size.
//!
//! These rules are meant to be no more permissive than the WGSL uniformity analysis browsers run
//! (workgroup-memory loads, which naga treats as uniform but WGSL does not, are non-uniform here),
//! so the barriers should also pass Tint/Dawn; that has not been checked against a browser
//! compiler. The helper loops always run a constant 64 iterations (data-dependent work is
//! predicated), so the helpers themselves contain no non-uniform control flow before a
//! barrier. Floating-point reductions combine lanes in ascending lane order for every lane, so all
//! lanes of a wave see bit-identical results; the order may differ from AMD hardware, which D3D
//! leaves unspecified.
//!
//! # 64-bit masks
//!
//! WGSL has no `u64`; [`u64_helpers_wgsl`] emits `vec2<u32>` (`x` = low word, `y` = high word)
//! helpers for ballot/mask code: and/or/xor/not, shifts by any amount (`0`, `>= 32`, `>= 64`
//! yields zero), `countOneBits`, `firstTrailingBit`/`firstLeadingBit` (`0xffffffff` for zero, like
//! WGSL), equality, unsigned less-than, add with carry, the lane mask `(1 << n) - 1` (including
//! `n == 64`), and bit test.
//!
//! # Mesh-compute output
//!
//! A `--mesh-compute` mesh shader runs as one compute workgroup per meshlet. [`mesh_output_layout`]
//! and [`mesh_output_wgsl`] describe and declare its outputs from a [`MeshOutputSignature`]:
//!
//! - **vertices**: `array<Vertex>` storage buffer, meshlet `m` owns slots
//!   `m * max_vertices .. (m + 1) * max_vertices`; `Vertex` follows WGSL host-shareable layout
//!   rules (vec3 aligned to 16), which also satisfies `GPUVertexBufferLayout` rules, so the buffer
//!   can be bound as a vertex buffer ([`MeshStructLayout::vertex_formats`]) or pulled in a vertex
//!   shader;
//! - **indices**: `array<u32>` storage buffer holding *absolute* vertex slots, compacted across
//!   meshlets: `SetMeshOutputCounts` becomes an `atomicAdd` on the `indexCount` word of a
//!   `drawIndexedIndirect` argument buffer, so culled meshlets (count 0) cost nothing and the
//!   whole dispatch is drawn with one indexed indirect draw (`[indexCount, 1, 0, 0, 0]`, reset to
//!   [`DRAW_INDEXED_INDIRECT_RESET`] before the dispatch);
//! - **primitives** (optional): per-primitive attributes, indexed by the same compacted primitive
//!   index;
//! - `SV_CullPrimitive` on triangles is lowered to a degenerate triangle (all three indices equal),
//!   which the rasterizer discards;
//! - amplification (`DispatchMesh`) appends child mesh groups to a task queue whose count is
//!   clamped into a `dispatchWorkgroupsIndirect` argument buffer by a one-invocation finalize pass.
//!
//! ## Open questions (mesh)
//!
//! - Per-primitive attributes have no WebGPU vertex-input equivalent: consuming them needs the
//!   optional `primitive-index` feature or vertex unsharing; this module only lays them out.
//! - Atomic allocation does not preserve D3D's primitive order across meshlets; order-dependent
//!   blending would need a prefix-sum allocation pass.
//! - Culled lines/points have no degenerate-primitive equivalent that is guaranteed not to
//!   rasterize, so culling is only lowered for triangles.
//! - Task payloads: the queue records the parent task group per mesh group; how payload structs
//!   are stored and indexed is left to the converted shader.
//! - Amplification above 65535 mesh groups per frame is clamped (dropped), not split.
//!
//! # Converter integration (not wired yet)
//!
//! `bytes -> sanitize_spirv_bytes (S3) -> canonicalize_wave_spirv -> spv::parse ->
//! lower_module_for_webgpu (S4) -> lower_wave_ops -> audit -> WaveLoweringReport::validator ->
//! wgsl::write_string -> prepend WaveLoweringReport::wgsl_preamble`. Blockers convert into the
//! existing [`CompatAudit`] report via `to_compat_audit`.

mod barrier_uniformize;
pub(crate) use barrier_uniformize::{
    split_paired_branch_barriers, uniformize_and_split_barriers,
};
mod ir_analysis;
pub(crate) use ir_analysis::{barriers_are_workgroup_uniform, drop_unproven_barriers};
mod ir_helpers;
mod ir_materialize;
mod ir_plan;
mod mesh_compute;
mod spirv_canon;
mod spirv_scan;
mod types;
mod wgsl_helpers;

#[cfg(test)]
pub(crate) mod interp;
#[cfg(test)]
mod tests;

pub use self::ir_helpers::{
    emit_subgroup_ballot, emit_subgroup_broadcast_first, emit_subgroup_collective,
    emit_subgroup_shuffle, emit_subgroup_shuffle_xor,
};
pub use self::ir_materialize::lower_wave_ops;
pub use self::ir_plan::unique_wgsl_prefix;
pub use self::mesh_compute::{
    D3D_MAX_MESH_OUTPUT_PRIMITIVES, D3D_MAX_MESH_OUTPUT_VERTICES, D3D_MAX_MESH_THREADS,
    DISPATCH_INDIRECT_ARGS_BYTES, DRAW_INDEXED_INDEX_COUNT_OFFSET,
    DRAW_INDEXED_INDIRECT_ARGS_BYTES, DRAW_INDEXED_INDIRECT_RESET, DRAW_INDIRECT_ARGS_BYTES,
    MeshAttribute, MeshAttributeFormat, MeshBindings, MeshFieldLayout, MeshHelper,
    MeshLoweringError, MeshOutputLayout, MeshOutputSignature, MeshStructLayout, MeshTopology,
    mesh_dispatch_grid, mesh_output_layout, mesh_output_wgsl, mesh_output_wgsl_for_source,
    mesh_output_wgsl_selective,
};
pub use self::spirv_canon::{CanonicalizedWaveSpirv, canonicalize_wave_spirv};
pub use self::spirv_scan::{
    MeshUsage, WaveShaderStage, WaveUsageReport, WaveUse, scan_wave_usage_spirv,
};
pub use self::types::{
    DEFAULT_HELPER_PREFIX, LaneDependency, LoweredWaveOp, LoweringCondition, WAVE32_LANE_COUNT,
    WAVE64_LANE_COUNT, WEBGPU_MAX_COMPUTE_WORKGROUP_STORAGE_SIZE,
    WEBGPU_MAX_COMPUTE_WORKGROUPS_PER_DIMENSION, WGSL_SUBGROUPS_ENABLE, WaveBlocker, WaveEmulMode,
    WaveGroupOp, WaveIntrinsic, WaveLoweringOptions, WaveLoweringReport, WaveOp, WaveSize,
    WaveStrategy,
};
pub use self::wgsl_helpers::{
    RdnaBitmaskHelper, RdnaComputeWaveEmulConfig, RdnaComputeWaveHelper, RdnaWaveHelper, U64Helper,
    estimate_workgroup_shared_bytes, rdna_bitmask_helpers_wgsl, rdna_compute_wave_emul_wgsl,
    rdna_compute_wave_emul_wgsl_selective, rdna_gs_alloc_req_wgsl,
    rdna_native_subgroup_wave_wgsl, rdna_native_subgroup_wave_wgsl_selective, rdna_wave_emul_wgsl,
    rdna_wave_emul_wgsl_for_source, rdna_wave_emul_wgsl_selective, rdna_wave_helpers_wgsl,
    u64_helpers_wgsl,
};
