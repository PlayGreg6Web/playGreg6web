//! S86: Wave emulation, mesh-compute WGSL optimization, shared-memory/helper pruning,
//! bit-exactness, and streaming WGPK packing verification tests.

use naga::valid::{Capabilities, ShaderStages, SubgroupOperationSet, ValidationFlags, Validator};
use playgta6_shaders::convert::ShaderStage;
use playgta6_shaders::pack::{PackVersion, parse_pack_header, read_pack_toc};
use playgta6_shaders::rdna2_pack::{
    Rdna2BlobInput, Rdna2PackOptions, Rdna2StreamingOptions, pack_rdna2_blobs,
    pack_rdna2_blobs_streaming_to_file, parse_pipeline_dump_manifest,
};
use playgta6_shaders::rdna2_to_wgsl::Rdna2StageOverride;
use playgta6_shaders::wave_emul::{
    MeshAttribute, MeshAttributeFormat, MeshBindings, MeshHelper, MeshOutputSignature,
    MeshTopology, RdnaBitmaskHelper, RdnaComputeWaveEmulConfig, RdnaComputeWaveHelper,
    RdnaWaveHelper, U64Helper, WGSL_SUBGROUPS_ENABLE, WaveEmulMode, WaveLoweringOptions, WaveSize,
    WaveStrategy, estimate_workgroup_shared_bytes, lower_wave_ops, mesh_output_wgsl,
    mesh_output_wgsl_for_source, mesh_output_wgsl_selective, rdna_bitmask_helpers_wgsl,
    rdna_compute_wave_emul_wgsl, rdna_compute_wave_emul_wgsl_selective, rdna_gs_alloc_req_wgsl,
    rdna_native_subgroup_wave_wgsl_selective, rdna_wave_emul_wgsl_for_source,
    rdna_wave_emul_wgsl_selective, rdna_wave_helpers_wgsl, u64_helpers_wgsl,
};

fn validate_wgsl(source: &str, caps: Capabilities) -> naga::Module {
    // Naga 30's WGSL front end validates subgroup ops via Capabilities::SUBGROUP without needing
    // `enable subgroups;` parsed as a directive.
    let stripped = source.strip_prefix(WGSL_SUBGROUPS_ENABLE).unwrap_or(source);
    let module = naga::front::wgsl::parse_str(stripped)
        .unwrap_or_else(|err| panic!("WGSL parse failed:\n{}\n--- source ---\n{source}", err.emit_to_string(stripped)));
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    validator
        .validate(&module)
        .unwrap_or_else(|err| panic!("Naga validation failed: {err:?}\n--- source ---\n{source}"));
    module
}

fn emit_wgsl(module: &naga::Module, caps: Capabilities) -> String {
    let mut validator = Validator::new(ValidationFlags::all(), caps);
    if caps.contains(Capabilities::SUBGROUP) {
        validator
            .subgroup_stages(ShaderStages::COMPUTE | ShaderStages::FRAGMENT)
            .subgroup_operations(SubgroupOperationSet::all());
    }
    let info = validator.validate(module).expect("module must validate");
    naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
        .expect("WGSL emission must succeed")
}

// ---------------------------------------------------------------------------
// 1. Wave emulation selective helper & var<workgroup> shared-memory pruning
// ---------------------------------------------------------------------------

#[test]
fn wave_emul_selective_prunes_unused_helpers_and_workgroup_shared_memory() {
    let cfg_w64_256 = RdnaComputeWaveEmulConfig::new(WaveSize::Wave64, 256).with_prefix("w86_");
    let full_w64 = rdna_compute_wave_emul_wgsl(&cfg_w64_256);
    validate_wgsl(&full_w64, Capabilities::empty());
    let full_bytes = estimate_workgroup_shared_bytes(&cfg_w64_256, &RdnaComputeWaveHelper::ALL);
    // 256*4 (scratch) + 256*4 (dst_lane) + 4*4 (ballot_lo) + 4*4 (ballot_hi) = 2080 bytes
    assert_eq!(full_bytes, 2080);

    // Empty subset emits nothing and uses 0 shared memory.
    assert!(rdna_compute_wave_emul_wgsl_selective(&cfg_w64_256, &[]).is_empty());
    assert_eq!(estimate_workgroup_shared_bytes(&cfg_w64_256, &[]), 0);

    // Pure bitmask + mbcnt subset: ZERO var<workgroup>, ZERO workgroupBarrier().
    let pure_ops = [
        RdnaComputeWaveHelper::Bcnt1B64,
        RdnaComputeWaveHelper::Ff0B32,
        RdnaComputeWaveHelper::Ff1B32,
        RdnaComputeWaveHelper::MbcntLo,
        RdnaComputeWaveHelper::MbcntHi,
        RdnaComputeWaveHelper::MbcntU64,
    ];
    let pure_wgsl = rdna_compute_wave_emul_wgsl_selective(&cfg_w64_256, &pure_ops);
    assert_eq!(estimate_workgroup_shared_bytes(&cfg_w64_256, &pure_ops), 0);
    assert!(!pure_wgsl.contains("var<workgroup>"), "{pure_wgsl}");
    assert!(!pure_wgsl.contains("workgroupBarrier()"), "{pure_wgsl}");
    assert!(pure_wgsl.len() < full_w64.len() / 4);
    validate_wgsl(&pure_wgsl, Capabilities::empty());

    // WaveBallot32 only: ONLY wave_ballot_lo (16 bytes for 4 waves), no hi/scratch/dst_lane.
    let ballot32_wgsl = rdna_compute_wave_emul_wgsl_selective(
        &cfg_w64_256,
        &[RdnaComputeWaveHelper::WaveBallot32],
    );
    assert_eq!(
        estimate_workgroup_shared_bytes(&cfg_w64_256, &[RdnaComputeWaveHelper::WaveBallot32]),
        16
    );
    assert!(ballot32_wgsl.contains("w86_wave_ballot_lo"));
    assert!(!ballot32_wgsl.contains("w86_wave_ballot_hi"));
    assert!(!ballot32_wgsl.contains("w86_wave_scratch"));
    assert!(!ballot32_wgsl.contains("w86_wave_dst_lane"));
    assert!(!ballot32_wgsl.contains("fn w86_wave_ballot64("));
    validate_wgsl(&ballot32_wgsl, Capabilities::empty());

    // ReadFirstLane only: compact wave_bcast (16 bytes vs 2080 bytes = 99.2% reduction!).
    let rfl_wgsl = rdna_compute_wave_emul_wgsl_selective(
        &cfg_w64_256,
        &[RdnaComputeWaveHelper::ReadFirstLane],
    );
    assert_eq!(
        estimate_workgroup_shared_bytes(&cfg_w64_256, &[RdnaComputeWaveHelper::ReadFirstLane]),
        16
    );
    assert!(rfl_wgsl.contains("w86_wave_bcast: array<u32, 4>"));
    assert!(!rfl_wgsl.contains("w86_wave_scratch"));
    assert!(!rfl_wgsl.contains("w86_wave_dst_lane"));
    assert!(!rfl_wgsl.contains("w86_wave_ballot_lo"));
    validate_wgsl(&rfl_wgsl, Capabilities::empty());

    // ReadFirstLane + WaveReduceAdd: reuses wave_scratch (NO separate wave_bcast!), no dst_lane/ballot.
    let rfl_add = [
        RdnaComputeWaveHelper::ReadFirstLane,
        RdnaComputeWaveHelper::WaveReduceAdd,
    ];
    let rfl_add_wgsl = rdna_compute_wave_emul_wgsl_selective(&cfg_w64_256, &rfl_add);
    assert_eq!(estimate_workgroup_shared_bytes(&cfg_w64_256, &rfl_add), 1024);
    assert!(rfl_add_wgsl.contains("w86_wave_scratch"));
    assert!(!rfl_add_wgsl.contains("w86_wave_bcast"));
    assert!(!rfl_add_wgsl.contains("w86_wave_dst_lane"));
    assert!(!rfl_add_wgsl.contains("w86_wave_ballot_lo"));
    validate_wgsl(&rfl_add_wgsl, Capabilities::empty());

    // DsSwizzle pulls ReadLane + wave_scratch automatically, but NOT wave_dst_lane or ballot.
    let swz_wgsl =
        rdna_compute_wave_emul_wgsl_selective(&cfg_w64_256, &[RdnaComputeWaveHelper::DsSwizzle]);
    assert!(swz_wgsl.contains("fn w86_ds_swizzle_b32("));
    assert!(swz_wgsl.contains("fn w86_v_readlane_b32("));
    assert!(swz_wgsl.contains("w86_wave_scratch"));
    assert!(!swz_wgsl.contains("w86_wave_dst_lane"));
    assert!(!swz_wgsl.contains("w86_wave_ballot_lo"));
    validate_wgsl(&swz_wgsl, Capabilities::empty());

    // Wave32 mode NEVER emits wave_ballot_hi, even for ALL helpers or WaveBallot64.
    let cfg_w32_64 = RdnaComputeWaveEmulConfig::new(WaveSize::Wave32, 64).with_prefix("w32_");
    let full_w32 = rdna_compute_wave_emul_wgsl(&cfg_w32_64);
    assert!(!full_w32.contains("w32_wave_ballot_hi"), "{full_w32}");
    assert!(full_w32.contains("return vec2<u32>(w32_wave_ballot32(local_idx, predicate), 0u);"));
    validate_wgsl(&full_w32, Capabilities::empty());

    // Partial single wave (<= 32 threads in Wave64) also omits wave_ballot_hi!
    let cfg_w64_16 = RdnaComputeWaveEmulConfig::new(WaveSize::Wave64, 16).with_prefix("w16_");
    let b64_small = rdna_compute_wave_emul_wgsl_selective(
        &cfg_w64_16,
        &[RdnaComputeWaveHelper::WaveBallot64],
    );
    assert!(!b64_small.contains("w16_wave_ballot_hi"), "{b64_small}");
    assert_eq!(
        estimate_workgroup_shared_bytes(&cfg_w64_16, &[RdnaComputeWaveHelper::WaveBallot64]),
        4
    );
    validate_wgsl(&b64_small, Capabilities::empty());
}

#[test]
fn wave_emul_for_source_prunes_in_lds_and_subgroups_modes() {
    let cfg = RdnaComputeWaveEmulConfig::new(WaveSize::Wave64, 64).with_prefix("pg6w_");

    // 1. LDS kernel referencing only readfirstlane + ff1_b32
    let kernel = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
    let f = pg6w_v_readfirstlane_b32(li, li + 5u);
    out[li] = pg6w_s_ff1_i32_b32(f);
}
"#;
    let prelude = rdna_wave_emul_wgsl_for_source(WaveEmulMode::WorkgroupLds, &cfg, kernel);
    assert!(prelude.contains("fn pg6w_v_readfirstlane_b32("));
    assert!(prelude.contains("fn pg6w_s_ff1_i32_b32("));
    assert!(prelude.contains("pg6w_wave_bcast"));
    assert!(!prelude.contains("pg6w_wave_scratch"));
    assert!(!prelude.contains("pg6w_wave_dst_lane"));
    assert!(!prelude.contains("pg6w_wave_ballot_lo"));
    assert!(!prelude.contains("fn pg6w_ds_permute_b32("));
    let combined = format!("{prelude}\n{kernel}");
    validate_wgsl(&combined, Capabilities::empty());

    // 2. Subgroups mode with pure bitmask-only kernel omits `enable subgroups;` completely!
    let pure_kernel = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
    out[li] = pg6w_s_ff0_i32_b32(li) ^ pg6w_s_ff1_i32_b32(li);
}
"#;
    let sg_pure = rdna_wave_emul_wgsl_for_source(WaveEmulMode::Subgroups, &cfg, pure_kernel);
    assert!(!sg_pure.contains("enable subgroups;"), "{sg_pure}");
    assert!(sg_pure.contains("fn pg6w_s_ff0_i32_b32("));
    assert!(sg_pure.contains("fn pg6w_s_ff1_i32_b32("));
    assert!(!sg_pure.contains("fn pg6w_wave_reduce_add_u32("));
    validate_wgsl(&format!("{sg_pure}\n{pure_kernel}"), Capabilities::empty());

    // 3. Subgroups mode with a single reduction emits `enable subgroups;` + ONLY that helper.
    let sg_add_only = rdna_wave_emul_wgsl_selective(
        WaveEmulMode::Subgroups,
        &cfg,
        &[RdnaComputeWaveHelper::WaveReduceAdd],
    );
    assert!(sg_add_only.starts_with(WGSL_SUBGROUPS_ENABLE));
    assert!(sg_add_only.contains("fn pg6w_wave_reduce_add_u32("));
    assert!(!sg_add_only.contains("fn pg6w_wave_reduce_min_u32("));
    assert!(!sg_add_only.contains("var<workgroup>"));
    validate_wgsl(&sg_add_only, Capabilities::SUBGROUP);

    let sg_empty = rdna_native_subgroup_wave_wgsl_selective("pg6w_", &[]);
    assert!(sg_empty.is_empty());
}

// ---------------------------------------------------------------------------
// 2. Bit-manipulation tightness & Naga validation across compute + fragment
// ---------------------------------------------------------------------------

#[test]
fn bit_manipulation_helpers_are_tight_and_validate_baseline() {
    let bm = rdna_bitmask_helpers_wgsl("b_", &RdnaBitmaskHelper::ALL);
    // WGSL firstTrailingBit(0u) == 0xffffffffu directly -> no redundant select in Ff0B32 / Ff1B32.
    assert!(bm.contains("fn b_s_ff0_i32_b32(mask: u32) -> u32 {\n    return firstTrailingBit(~mask);\n}"));
    assert!(bm.contains("fn b_s_ff1_i32_b32(mask: u32) -> u32 {\n    return firstTrailingBit(mask);\n}"));
    validate_wgsl(&bm, Capabilities::empty());

    let u64_src = u64_helpers_wgsl("u_", &U64Helper::ALL);
    assert!(u64_src.contains("let lo_s = a.x << s;"));
    assert!(u64_src.contains("let hi_s = a.y >> s;"));
    validate_wgsl(&u64_src, Capabilities::empty());

    let rw = rdna_wave_helpers_wgsl("r_", &RdnaWaveHelper::ALL);
    assert!(rw.contains("predicate && (lane < 32u)"));
    assert!(rw.contains("predicate && (lane < 64u)"));
    validate_wgsl(&rw, Capabilities::empty());

    // Full-wave vs partial-wave specialization in compute emulation:
    let full64 = rdna_compute_wave_emul_wgsl(&RdnaComputeWaveEmulConfig::new(WaveSize::Wave64, 64));
    assert!(!full64.contains("safe_slot"), "full wave should skip redundant clamp:\n{full64}");
    assert!(full64.contains("let wave_end = base + 64u;"));
    assert!(full64.contains("var acc: u32 = pg6w_wave_scratch[base];"));
    validate_wgsl(&full64, Capabilities::empty());

    let partial50 =
        rdna_compute_wave_emul_wgsl(&RdnaComputeWaveEmulConfig::new(WaveSize::Wave64, 50));
    assert!(partial50.contains("safe_slot"), "partial wave must preserve bounds clamp:\n{partial50}");
    assert!(partial50.contains("let wave_end = min(base + 64u, 50u);"));
    validate_wgsl(&partial50, Capabilities::empty());
}

// ---------------------------------------------------------------------------
// 3. Naga IR wave lowering: unified bitcast scratch, compact BroadcastFirst,
//    constant workgroup folding, edge cases (NaN / -0.0 / INT_MIN / wg_size=1)
// ---------------------------------------------------------------------------

#[test]
fn ir_wave_emul_unifies_scratch_buckets_and_compacts_broadcast_first() {
    // 1. Multi-type wave shader (u32, i32, f32, bool, vec2<u32>, vec2<f32>, vec4<f32>, vec4<i32>)
    // shares 3 buckets (4 + 8 + 16 = 28 B/lane) instead of 7 separate arrays (60 B/lane).
    let multi_ty = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 512>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) li: u32) {
    let f = bitcast<f32>(select(0x80000000u, 0x7fc01234u, li == 3u)); // -0.0 and NaN payload
    let si = select(i32(li) - 32, -2147483648, li == 5u);             // INT_MIN
    let v2u = vec2<u32>(li, li ^ 0xffu);
    let v2f = vec2<f32>(f, f32(li));
    let v4f = vec4<f32>(f, -0.0, 1.0, f32(li));
    let v4i = vec4<i32>(si, -1, 0, i32(li));

    let o = li * 8u;
    out[o + 0u] = subgroupAdd(li);
    out[o + 1u] = bitcast<u32>(subgroupMin(si));
    out[o + 2u] = bitcast<u32>(subgroupBroadcastFirst(f));
    out[o + 3u] = select(0u, 1u, subgroupAll(li < 64u));
    out[o + 4u] = subgroupAdd(v2u).x ^ bitcast<u32>(subgroupAdd(v2f).x);
    out[o + 5u] = bitcast<u32>(subgroupBroadcast(v4f, 3u).x);
    out[o + 6u] = bitcast<u32>(subgroupShuffle(v4i, 5u).x);
    out[o + 7u] = subgroupBallot((li & 1u) == 0u).x;
}
"#;
    let mut module = validate_wgsl(multi_ty, Capabilities::SUBGROUP);
    let opts = WaveLoweringOptions::new(WaveStrategy::WorkgroupEmulation);
    let report = lower_wave_ops(&mut module, &opts);
    assert!(report.applied, "blockers: {:?}", report.blockers);
    assert!(!report.requires_subgroups_feature);
    assert_eq!(report.workgroup_scratch_bytes, 64 * (4 + 8 + 16));

    let wgsl = emit_wgsl(&module, Capabilities::empty());
    assert!(!wgsl.contains("subgroup"), "{wgsl}");
    assert!(!wgsl.contains("workgroup_invocations"), "single-EP should fold total:\n{wgsl}");
    assert!(wgsl.contains("bitcast<"), "unified scratch should use zero-cost bitcast:\n{wgsl}");
    validate_wgsl(&wgsl, Capabilities::empty());

    // 2. BroadcastFirst-only shader on 256 threads (Wave64 = 4 waves):
    // allocates ONLY 4 * 4 = 16 bytes of workgroup scratch (instead of 1024 bytes = 98.4% savings!).
    let bcast_only = r#"
@group(0) @binding(0) var<storage, read_write> out: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
    let val = select(-0.0, f32(li), li > 0u);
    out[li] = subgroupBroadcastFirst(val);
}
"#;
    let mut bcast_mod = validate_wgsl(bcast_only, Capabilities::SUBGROUP);
    let bcast_report = lower_wave_ops(&mut bcast_mod, &opts);
    assert!(bcast_report.applied, "blockers: {:?}", bcast_report.blockers);
    assert_eq!(bcast_report.workgroup_scratch_bytes, 16);
    let bcast_wgsl = emit_wgsl(&bcast_mod, Capabilities::empty());
    assert!(bcast_wgsl.contains("array<u32, 4>"), "{bcast_wgsl}");
    assert!(!bcast_wgsl.contains("workgroup_invocations"), "{bcast_wgsl}");
    validate_wgsl(&bcast_wgsl, Capabilities::empty());

    // 3. Workgroup size 1 with subgroupAdd: folds loop away cleanly.
    let wg1 = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 1>;
@compute @workgroup_size(1)
fn main(@builtin(local_invocation_index) li: u32) {
    out[0] = subgroupAdd(li + 42u);
}
"#;
    let mut wg1_mod = validate_wgsl(wg1, Capabilities::SUBGROUP);
    let wg1_report = lower_wave_ops(&mut wg1_mod, &opts);
    assert!(wg1_report.applied, "blockers: {:?}", wg1_report.blockers);
    let wg1_wgsl = emit_wgsl(&wg1_mod, Capabilities::empty());
    assert!(!wg1_wgsl.contains("loop {"), "wg_size=1 reduce should emit no loop:\n{wg1_wgsl}");
    validate_wgsl(&wg1_wgsl, Capabilities::empty());

    // 4. Multi-entry-point module with DIFFERENT workgroup sizes (64 and 50) keeps dynamic total.
    let multi_ep = r#"
@group(0) @binding(0) var<storage, read_write> out: array<u32, 64>;

fn shared_reduce(x: u32) -> u32 {
    return subgroupAdd(x) ^ subgroupBallot((x & 1u) == 0u).x;
}

@compute @workgroup_size(64)
fn ep_full(@builtin(local_invocation_index) li: u32) {
    out[li] = shared_reduce(li);
}

@compute @workgroup_size(50)
fn ep_partial(@builtin(local_invocation_index) li: u32) {
    out[li] = shared_reduce(li + 1u);
}
"#;
    let mut mep_mod = validate_wgsl(multi_ep, Capabilities::SUBGROUP);
    let mep_report = lower_wave_ops(&mut mep_mod, &opts);
    assert!(mep_report.applied, "blockers: {:?}", mep_report.blockers);
    let mep_wgsl = emit_wgsl(&mep_mod, Capabilities::empty());
    assert!(
        mep_wgsl.contains("workgroup_invocations"),
        "multi-EP with differing sizes must keep dynamic workgroup_invocations:\n{mep_wgsl}"
    );
    validate_wgsl(&mep_wgsl, Capabilities::empty());
}

// ---------------------------------------------------------------------------
// 4. Mesh-compute selective helper pruning, tight arithmetic, and edge-case guards
// ---------------------------------------------------------------------------

fn sample_mesh_sig(topology: MeshTopology, max_v: u32, max_p: u32, prim_attrs: bool) -> MeshOutputSignature {
    MeshOutputSignature {
        max_vertices: max_v,
        max_primitives: max_p,
        topology,
        vertex_attributes: vec![
            MeshAttribute::new("position", MeshAttributeFormat::Vec4F32),
            MeshAttribute::new("uv", MeshAttributeFormat::Vec2F32),
        ],
        primitive_attributes: if prim_attrs {
            vec![MeshAttribute::new("prim_id", MeshAttributeFormat::U32)]
        } else {
            Vec::new()
        },
        threads_per_meshlet: [32, 1, 1],
    }
}

#[test]
fn mesh_compute_selective_prunes_dead_helpers_bindings_and_workgroup_vars() {
    let sig = sample_mesh_sig(MeshTopology::Triangles, 64, 126, true);
    let bindings = MeshBindings {
        amplification: Some((4, 5)),
        ..MeshBindings::default()
    };
    let full = mesh_output_wgsl(&sig, &bindings, "m86_").expect("full mesh wgsl");
    validate_wgsl(&full, Capabilities::empty());

    // 1. Amplification-only pass: ONLY EmitMeshTasks -> ZERO Vertex/indices/draw_args/var<workgroup>.
    let amp_kernel = r#"
@compute @workgroup_size(32)
fn task_main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        _ = m86_emit_mesh_tasks(wg.x, 4u);
    }
}
"#;
    let amp_prelude =
        mesh_output_wgsl_for_source(&sig, &bindings, "m86_", amp_kernel).expect("amp prelude");
    assert!(amp_prelude.contains("fn m86_emit_mesh_tasks("));
    assert!(amp_prelude.contains("struct m86_MeshTaskQueue"));
    assert!(!amp_prelude.contains("var<workgroup>"), "{amp_prelude}");
    assert!(!amp_prelude.contains("struct m86_Vertex"), "{amp_prelude}");
    assert!(!amp_prelude.contains("m86_draw_args"), "{amp_prelude}");
    assert!(!amp_prelude.contains("fn m86_write_triangle("), "{amp_prelude}");
    assert!(!amp_prelude.contains("fn m86_sphere_in_frustum("), "{amp_prelude}");
    assert!(!amp_prelude.contains("fn m86_finalize_mesh_dispatch("), "{amp_prelude}");
    assert!(amp_prelude.len() < full.len() / 2);
    validate_wgsl(&format!("{amp_prelude}\n{amp_kernel}"), Capabilities::empty());

    // 2. Finalize-only pass: ONLY FinalizeMeshDispatch -> ZERO var<workgroup>, ZERO Vertex.
    let fin_wgsl = mesh_output_wgsl_selective(
        &sig,
        &bindings,
        "m86_",
        &[MeshHelper::FinalizeMeshDispatch],
    )
    .expect("finalize wgsl");
    assert!(fin_wgsl.contains("fn m86_finalize_mesh_dispatch("));
    assert!(fin_wgsl.contains("m86_mesh_dispatch"));
    assert!(fin_wgsl.contains("m86_mesh_tasks"));
    assert!(!fin_wgsl.contains("var<workgroup>"), "{fin_wgsl}");
    assert!(!fin_wgsl.contains("m86_vertices"), "{fin_wgsl}");
    validate_wgsl(&fin_wgsl, Capabilities::empty());

    // 3. Mesh-only kernel without frustum culling or per-primitive attributes:
    let mesh_kernel = r#"
@compute @workgroup_size(32)
fn mesh_main(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
) {
    let m = m86_meshlet_index(wg, nwg, 16u);
    if (m == 0xffffffffu) { return; }
    let prim_count = select(10u, 0u, (m & 1u) == 1u);
    let base = m86_allocate_primitives(li, prim_count);
    m86_write_vertex(m, li, m86_Vertex(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec2<f32>(0.0, 0.0)));
    m86_write_triangle(m, base, li, prim_count, vec3<u32>(0u, 1u, 2u), false);
}
"#;
    let mesh_prelude =
        mesh_output_wgsl_for_source(&sig, &bindings, "m86_", mesh_kernel).expect("mesh prelude");
    assert!(mesh_prelude.contains("fn m86_meshlet_index("));
    assert!(mesh_prelude.contains("fn m86_allocate_primitives("));
    assert!(mesh_prelude.contains("fn m86_write_vertex("));
    assert!(mesh_prelude.contains("fn m86_write_triangle("));
    assert!(!mesh_prelude.contains("fn m86_sphere_in_frustum("));
    assert!(!mesh_prelude.contains("fn m86_vertex_slot("));
    assert!(!mesh_prelude.contains("fn m86_write_primitive("));
    assert!(!mesh_prelude.contains("m86_mesh_tasks"));
    assert!(mesh_prelude.len() < full.len());
    validate_wgsl(&format!("{mesh_prelude}\n{mesh_kernel}"), Capabilities::empty());
}

#[test]
fn mesh_compute_topology_arithmetic_and_edge_case_guards_validate() {
    for (topology, max_v, max_p) in [
        (MeshTopology::Points, 1, 1),
        (MeshTopology::Lines, 64, 64),
        (MeshTopology::Triangles, 256, 256),
    ] {
        let sig = sample_mesh_sig(topology, max_v, max_p, true);
        let bindings = MeshBindings {
            amplification: Some((4, 5)),
            ..MeshBindings::default()
        };
        let wgsl = mesh_output_wgsl(&sig, &bindings, "t86_").expect("valid mesh");
        validate_wgsl(&wgsl, Capabilities::empty());

        // Zero-primitive atomicAdd short-circuit + overflow-safe write_vertex + saturated task guard
        assert!(wgsl.contains("if (count > 0u)"));
        assert!(wgsl.contains("local_vertex < v_len && meshlet <= (v_len - 1u - local_vertex) / t86_MAX_VERTICES"));
        assert!(wgsl.contains("if (clamped == 0u)"));
        assert!(wgsl.contains("if (current >= limit)"));

        match topology {
            MeshTopology::Points => {
                assert!(wgsl.contains("atomicAdd(&t86_draw_args.index_count, count);"));
            }
            MeshTopology::Lines => {
                assert!(wgsl.contains("atomicAdd(&t86_draw_args.index_count, count << 1u) >> 1u;"));
                assert!(wgsl.contains("let first = prim_idx << 1u;"));
                assert!(wgsl.contains("let vbase = meshlet * t86_MAX_VERTICES;"));
            }
            MeshTopology::Triangles => {
                // Hoists vbase once instead of 3 calls to vertex_slot.
                assert!(wgsl.contains("let vbase = meshlet * t86_MAX_VERTICES;"));
                assert!(!wgsl.contains("t86_vertex_slot(meshlet, local_indices.x)"));
            }
        }
    }

    // GS_ALLOC_REQ short-circuits zero-primitive atomicAdd and specializes ipp 1/2/3.
    for ipp in 1..=3u32 {
        let gs = rdna_gs_alloc_req_wgsl("gs86_", 0, 0, 64, 126, ipp);
        assert!(gs.contains("if (counts.y > 0u)"), "ipp={ipp}:\n{gs}");
        if ipp == 1 {
            assert!(gs.contains("atomicAdd(&gs86_gs_draw_args.index_count, counts.y);"));
        } else if ipp == 2 {
            assert!(gs.contains("atomicAdd(&gs86_gs_draw_args.index_count, counts.y << 1u) >> 1u;"));
        }
        validate_wgsl(&gs, Capabilities::empty());
    }
}

// ---------------------------------------------------------------------------
// 5. rdna2_pack streaming + batch throughput optimizations preserve exact WGPK ABI
// ---------------------------------------------------------------------------

fn make_minimal_cs_blob(imm: u32) -> Vec<u8> {
    // s_mov_b32 s0, imm (SOP1 0xbe8003ff + literal) ; s_endpgm (0xbf810000)
    let mut bytes = Vec::with_capacity(12);
    bytes.extend_from_slice(&0xbe80_03ffu32.to_le_bytes());
    bytes.extend_from_slice(&imm.to_le_bytes());
    bytes.extend_from_slice(&0xbf81_0000u32.to_le_bytes());
    bytes
}

#[test]
fn rdna2_pack_streaming_and_batch_are_byte_identical_across_versions_and_threads() {
    // 64 unique compute blobs + 16 duplicate blobs (exercising dedup, parallel worker pool,
    // reusable streaming copy_buf, sequential spill_pos seek-skip, and JSON summary rendering).
    let mut blobs = Vec::with_capacity(80);
    for i in 0..64u32 {
        let hash = 0x8600_0000_0000_0000u64 | u64::from(i);
        blobs.push(
            Rdna2BlobInput::new(format!("cs_{hash:016x}.rdna2"), make_minimal_cs_blob(i))
                .with_stage(Rdna2StageOverride::Compute)
                .with_hash(hash),
        );
    }
    for i in 0..16u32 {
        let hash = 0x8600_0000_0000_0000u64 | u64::from(i);
        blobs.push(
            Rdna2BlobInput::new(format!("dup_cs_{i:02}.rdna2"), make_minimal_cs_blob(i))
                .with_stage(Rdna2StageOverride::Compute)
                .with_hash(hash),
        );
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "playgta6_s86_pack_test_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp_dir);

    for version in [PackVersion::V1, PackVersion::V2] {
        let opts_1 = Rdna2PackOptions {
            pack_version: version,
            jobs: Some(1),
            ..Default::default()
        };
        let opts_4 = Rdna2PackOptions {
            pack_version: version,
            jobs: Some(4),
            ..Default::default()
        };
        let batch_1 = pack_rdna2_blobs(&blobs, &opts_1).expect("batch pack 1-thread");
        let batch_4 = pack_rdna2_blobs(&blobs, &opts_4).expect("batch pack 4-thread");
        assert_eq!(batch_1.pack_bytes, batch_4.pack_bytes);
        assert_eq!(batch_1.summary.to_json(), batch_4.summary.to_json());
        assert_eq!(batch_1.summary.translated_ok, 64);

        let out_path = tmp_dir.join(format!("out_{version:?}.wgsl.pack"));
        let stream_opts = Rdna2StreamingOptions {
            pack: opts_4,
            batch_size: 16,
            ..Default::default()
        };
        let streamed = pack_rdna2_blobs_streaming_to_file(&blobs, &out_path, &stream_opts)
            .expect("streaming pack");
        let streamed_bytes = std::fs::read(&out_path).expect("read streamed pack");
        assert_eq!(
            streamed_bytes, batch_1.pack_bytes,
            "streaming and in-memory batch WGPK {version:?} must be byte-for-byte identical"
        );
        assert_eq!(streamed.summary.to_json(), batch_1.summary.to_json());

        let (hdr_version, hdr_count, _hdr_flags) =
            parse_pack_header(&streamed_bytes).expect("valid WGPK header");
        let toc =
            read_pack_toc(&streamed_bytes, streamed_bytes.len() as u64).expect("valid WGPK TOC");
        let expected_ver = if version == PackVersion::V2 { 2 } else { 1 };
        assert_eq!(hdr_version, expected_ver);
        assert_eq!(hdr_count, 64);
        assert_eq!(toc.entries.len(), 64);

        let _ = std::fs::remove_file(&out_path);
    }
    let _ = std::fs::remove_dir(&tmp_dir);

    // Exercise fast-path & escaped-string path in zero-dep JSON manifest parser.
    let manifest_json = r#"{
        "schema": "playgta6-pipeline-dump",
        "schema_version": 1,
        "native_stages": [
            {
                "code_identity": "0x0123456789abcdef",
                "stage": "compute",
                "code_file": "shaders\/cs_01.bin",
                "code_bytes": 12
            }
        ]
    }"#;
    let parsed = parse_pipeline_dump_manifest(manifest_json).expect("manifest parses");
    assert_eq!(parsed.native_stages.len(), 1);
    assert_eq!(parsed.native_stages[0].stage, ShaderStage::Compute);
    assert_eq!(parsed.native_stages[0].code_file, "shaders/cs_01.bin");
}
