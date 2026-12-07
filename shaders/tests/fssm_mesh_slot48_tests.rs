//! Integration tests for Wave 7A-1 (R21 P0 #1 Part 1, Refs `#2419`):
//! Xbox Series `FSSM` slot `0x48` (Mesh Shader) parsing (`ms_num_threads`, `ms_max_vertices`,
//! `ms_max_primitives`, and `vs_outputs` when VS slot `0x28` is absent) plus `fssm_link`
//! depth-only mesh satisfaction and metadata merge behavior.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use playgta6_shaders::convert::{fnv1a_64, format_shader_hash};
use playgta6_shaders::rdna2_pack::{Rdna2PackOptions, pack_rdna2_manifest};
use playgta6_shaders::rdna2_to_wgsl::{
    FssmStageMetadata, MAX_MESH_PRIMITIVES, MAX_MESH_VERTICES, WgslStageParamInfo,
    mesh_compute_pack_key, parse_fssm_stage_metadata,
};

const FSSM_ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const FSSM_RECORD_BYTES: usize = 0x54;

fn wrap_fssm(pl: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + pl.len());
    out.extend_from_slice(b"FSSM");
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(pl);
    out
}

fn new_fssm_payload(len: usize) -> Vec<u8> {
    let mut pl = vec![0u8; len.max(0x68)];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x40, 0x48, 0x50, 0x58, 0x60] {
        pl[slot_off..slot_off + 8].copy_from_slice(&FSSM_ABSENT.to_le_bytes());
    }
    pl
}

/// Build a synthetic `FSSM` v0x101 blob with an MS record at slot `0x48` (and optional VS record
/// at slot `0x28`).
fn build_ms_fssm_blob(
    ms_outputs: &[(u8, u8, u8)], // (flag, semantic_reg, location)
    max_vertices: u16,
    max_primitives: u16,
    num_threads: u16,
    threads_hi16: u16,
    vs_outputs_override: Option<&[(u8, u8)]>,
) -> Vec<u8> {
    let mut pl = new_fssm_payload(0x900);
    let mut cursor = 0x80usize;

    if let Some(vs_outs) = vs_outputs_override {
        let vs_rec = cursor;
        pl[0x28..0x30].copy_from_slice(&(vs_rec as u64).to_le_bytes());
        let ext = vs_rec + FSSM_RECORD_BYTES;
        for (i, &(sem, loc)) in vs_outs.iter().enumerate() {
            let off = ext + 0xc8 + i * 6;
            pl[off..off + 6].copy_from_slice(&[6, sem, loc, 0, 0, 0]);
        }
        pl[ext + 0x188..ext + 0x18c].copy_from_slice(&(vs_outs.len() as u32).to_le_bytes());
        cursor = ext + 0x1a0;
    }

    let ms_rec = cursor;
    pl[0x48..0x50].copy_from_slice(&(ms_rec as u64).to_le_bytes());
    let ext = ms_rec + FSSM_RECORD_BYTES;
    for (i, &(flag, sem, loc)) in ms_outputs.iter().enumerate().take(32) {
        let off = ext + 0xc8 + i * 6;
        pl[off..off + 6].copy_from_slice(&[flag, sem, loc, 0, 0, 0]);
    }
    pl[ext + 0x188..ext + 0x18c].copy_from_slice(&(ms_outputs.len() as u32).to_le_bytes());

    let packed_448 = u32::from(max_vertices) | (u32::from(max_primitives) << 16);
    pl[ext + 0x448..ext + 0x44c].copy_from_slice(&packed_448.to_le_bytes());

    let packed_44c = u32::from(num_threads) | (u32::from(threads_hi16) << 16);
    pl[ext + 0x44c..ext + 0x450].copy_from_slice(&packed_44c.to_le_bytes());

    wrap_fssm(&pl)
}

fn make_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1011_1110_1u32 << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_exp(target: u8, en: u8, compr: bool, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

/// Minimal synthetic mesh shader emitting `pos0` and `prim` (plus optional `param<loc>`).
fn build_synthetic_mesh_shader(param_loc: Option<u8>) -> Vec<u8> {
    let mut words = Vec::new();
    // s_mov_b32 m0, s0 + s_sendmsg GS_ALLOC_REQ (id=9)
    words.push(enc_sop1(0x03, 124, 0));
    words.push(enc_sopp(0x10, 9));
    words.push(enc_vop1(0x01, 1, 242)); // v1 = 1.0
    words.push(enc_vop1(0x01, 2, 128)); // v2 = 0.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1])); // pos0
    if let Some(loc) = param_loc {
        words.extend_from_slice(&enc_exp(32 + loc, 0xF, false, false, false, [1, 2, 1, 2]));
    }
    words.push(enc_vop1(0x01, 8, 0xFF));
    words.push((2u32 << 20) | (1u32 << 10));
    words.extend_from_slice(&enc_exp(20, 0x1, false, true, false, [8, 0, 0, 0])); // prim
    words.push(enc_sopp(0x10, 3)); // GS_DONE
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn build_slot57_non_fssm_meta() -> Vec<u8> {
    let mut out = vec![0u8; 64];
    out[0..4].copy_from_slice(&2u32.to_le_bytes());
    out[4..8].copy_from_slice(&0x10u32.to_le_bytes());
    out
}

#[test]
fn parses_slot48_standard_mesh_counts_128_and_64_64_126() {
    // 128/128/128 with realistic upper 16-bit flags at ext+0x44c (must be masked by & 0xFFFF).
    let blob_128 = build_ms_fssm_blob(&[], 128, 128, 128, 529, None);
    let meta_128 = parse_fssm_stage_metadata(&blob_128).expect("slot 0x48 (128,128,128) parses");
    assert_eq!(meta_128.ms_max_vertices, Some(128));
    assert_eq!(meta_128.ms_max_primitives, Some(128));
    assert_eq!(meta_128.ms_num_threads, Some(128));
    assert!(meta_128.vs_outputs.is_empty());

    // (64, 64, 126) asymmetric counts: max_vertices=64, max_primitives=126, threads=64.
    let blob_64 = build_ms_fssm_blob(&[], 64, 126, 64, 0xABCD, None);
    let meta_64 = parse_fssm_stage_metadata(&blob_64).expect("slot 0x48 (64,64,126) parses");
    assert_eq!(meta_64.ms_max_vertices, Some(64));
    assert_eq!(meta_64.ms_max_primitives, Some(126));
    assert_eq!(meta_64.ms_num_threads, Some(64));
}

#[test]
fn slot48_clamps_values_above_256_and_ignores_zeros_independently() {
    // Values exceeding 256 clamp cleanly to MAX_MESH_VERTICES / MAX_MESH_PRIMITIVES (256).
    let blob_over = build_ms_fssm_blob(&[], 512, u16::MAX, 1024, 0xFFFF, None);
    let meta_over = parse_fssm_stage_metadata(&blob_over).expect("over-limit slot 0x48 parses");
    assert_eq!(meta_over.ms_max_vertices, Some(MAX_MESH_VERTICES));
    assert_eq!(meta_over.ms_max_primitives, Some(MAX_MESH_PRIMITIVES));
    assert_eq!(meta_over.ms_num_threads, Some(MAX_MESH_VERTICES));

    // Zero values yield None (even when ext+0x44c high 16 bits are non-zero).
    let blob_zero = build_ms_fssm_blob(&[], 0, 0, 0, 529, None);
    let meta_zero = parse_fssm_stage_metadata(&blob_zero).expect("zero slot 0x48 parses");
    assert_eq!(meta_zero.ms_max_vertices, None);
    assert_eq!(meta_zero.ms_max_primitives, None);
    assert_eq!(meta_zero.ms_num_threads, None);

    // Partial zeros in ext+0x448 keep the non-zero half intact.
    let blob_v_only = build_ms_fssm_blob(&[], 1, 0, 32, 0, None);
    let meta_v_only = parse_fssm_stage_metadata(&blob_v_only).expect("verts-only parses");
    assert_eq!(meta_v_only.ms_max_vertices, Some(1));
    assert_eq!(meta_v_only.ms_max_primitives, None);
    assert_eq!(meta_v_only.ms_num_threads, Some(32));

    let blob_p_only = build_ms_fssm_blob(&[], 0, 256, 0, 1, None);
    let meta_p_only = parse_fssm_stage_metadata(&blob_p_only).expect("prims-only parses");
    assert_eq!(meta_p_only.ms_max_vertices, None);
    assert_eq!(meta_p_only.ms_max_primitives, Some(256));
    assert_eq!(meta_p_only.ms_num_threads, None);
}

#[test]
fn slot48_extracts_vs_outputs_only_when_vs_slot28_is_absent() {
    // VS slot 0x28 absent -> slot 0x48 ext+0xc8/0x188 populates vs_outputs (skipping flag==0).
    let ms_outs = [(6, 0, 0), (0, 99, 14), (6, 3, 5), (6, 7, 11)];
    let blob_ms_only = build_ms_fssm_blob(&ms_outs, 128, 128, 128, 529, None);
    let meta_ms_only = parse_fssm_stage_metadata(&blob_ms_only).expect("MS-only FSSM parses");
    assert_eq!(
        meta_ms_only.vs_outputs,
        vec![
            WgslStageParamInfo { semantic_reg: 0, location: 0, mask: None },
            WgslStageParamInfo { semantic_reg: 3, location: 5, mask: None },
            WgslStageParamInfo { semantic_reg: 7, location: 11, mask: None },
        ]
    );
    assert_eq!(meta_ms_only.ms_num_threads, Some(128));
    assert_eq!(meta_ms_only.ms_max_vertices, Some(128));
    assert_eq!(meta_ms_only.ms_max_primitives, Some(128));

    // When VS slot 0x28 IS present, vs_outputs come from slot 0x28 (never overwritten/duplicated
    // by slot 0x48), while slot 0x48 still supplies ms_num_threads/ms_max_vertices/ms_max_primitives.
    let blob_both = build_ms_fssm_blob(&[(6, 9, 4)], 64, 126, 64, 0, Some(&[(2, 1)]));
    let meta_both = parse_fssm_stage_metadata(&blob_both).expect("VS+MS FSSM parses");
    assert_eq!(
        meta_both.vs_outputs,
        vec![WgslStageParamInfo { semantic_reg: 2, location: 1, mask: None }]
    );
    assert_eq!(meta_both.ms_max_vertices, Some(64));
    assert_eq!(meta_both.ms_max_primitives, Some(126));
    assert_eq!(meta_both.ms_num_threads, Some(64));
}

#[test]
fn slot48_handles_truncated_buffers_and_overflow_offsets_without_panicking() {
    let ms_rec = 0x80usize;
    let ext = ms_rec + FSSM_RECORD_BYTES;

    // 1. Out-of-range ms_rec offset: returns empty defaults cleanly.
    let mut pl_oob = new_fssm_payload(0x100);
    pl_oob[0x48..0x50].copy_from_slice(&(0x10_000u64).to_le_bytes());
    let meta_oob = parse_fssm_stage_metadata(&wrap_fssm(&pl_oob)).expect("OOB ms_rec must not fail");
    assert_eq!(meta_oob, FssmStageMetadata::default());

    // 2. Near-MAX u64 ms_rec offset (checked_add overflow guard): must not panic or abort.
    let mut pl_ovf = new_fssm_payload(0x100);
    pl_ovf[0x48..0x50].copy_from_slice(&(u64::MAX - 8).to_le_bytes());
    let meta_ovf = parse_fssm_stage_metadata(&wrap_fssm(&pl_ovf)).expect("overflow ms_rec safe");
    assert_eq!(meta_ovf, FssmStageMetadata::default());

    // 3. Truncated before ext+0x448 (ext+0x18c fits so vs_outputs still parse, MS counts None).
    let mut pl_no_counts = new_fssm_payload(ext + 0x190);
    pl_no_counts[0x48..0x50].copy_from_slice(&(ms_rec as u64).to_le_bytes());
    pl_no_counts[ext + 0xc8..ext + 0xce].copy_from_slice(&[6, 4, 2, 0, 0, 0]);
    pl_no_counts[ext + 0x188..ext + 0x18c].copy_from_slice(&1u32.to_le_bytes());
    let meta_no_counts =
        parse_fssm_stage_metadata(&wrap_fssm(&pl_no_counts)).expect("truncated before 0x448");
    assert_eq!(
        meta_no_counts.vs_outputs,
        vec![WgslStageParamInfo { semantic_reg: 4, location: 2, mask: None }]
    );
    assert_eq!(meta_no_counts.ms_max_vertices, None);
    assert_eq!(meta_no_counts.ms_max_primitives, None);
    assert_eq!(meta_no_counts.ms_num_threads, None);

    // 4. Truncated between ext+0x448 and ext+0x44c: vertices/primitives parse, num_threads None.
    let mut pl_no_threads = new_fssm_payload(ext + 0x44c);
    pl_no_threads[0x48..0x50].copy_from_slice(&(ms_rec as u64).to_le_bytes());
    let packed = 64u32 | (126u32 << 16);
    pl_no_threads[ext + 0x448..ext + 0x44c].copy_from_slice(&packed.to_le_bytes());
    let meta_no_threads =
        parse_fssm_stage_metadata(&wrap_fssm(&pl_no_threads)).expect("truncated before 0x44c");
    assert_eq!(meta_no_threads.ms_max_vertices, Some(64));
    assert_eq!(meta_no_threads.ms_max_primitives, Some(126));
    assert_eq!(meta_no_threads.ms_num_threads, None);

    // 5. Claimed out_cnt > 32 is capped at FSSM_MAX_TABLE_ENTRIES (32) and safe against truncation.
    let mut pl_huge_cnt = new_fssm_payload(ext + 0x450);
    pl_huge_cnt[0x48..0x50].copy_from_slice(&(ms_rec as u64).to_le_bytes());
    for i in 0..32usize {
        let off = ext + 0xc8 + i * 6;
        pl_huge_cnt[off..off + 6].copy_from_slice(&[6, i as u8, i as u8, 0, 0, 0]);
    }
    pl_huge_cnt[ext + 0x188..ext + 0x18c].copy_from_slice(&500u32.to_le_bytes());
    let meta_huge_cnt = parse_fssm_stage_metadata(&wrap_fssm(&pl_huge_cnt)).expect("capped out_cnt");
    assert_eq!(meta_huge_cnt.vs_outputs.len(), 32);
}

#[test]
fn manifest_depth_only_mesh_slot48_satisfies_stage_without_scanning_fallbacks() {
    let root = make_temp_dir("playgta6_slot48_depth_only_mesh");
    let native = root.join("native");
    fs::create_dir_all(&native).unwrap();

    let ms_bytes = build_synthetic_mesh_shader(None);
    let ms_hash = fnv1a_64(&ms_bytes);
    let ms_hex = format_shader_hash(ms_hash);

    fs::write(native.join("ms.bin"), &ms_bytes).unwrap();
    // Primary .meta: depth-only slot 0x48 (0 vs_outputs, ms_num_threads=128).
    fs::write(
        native.join("ms_primary.meta"),
        build_ms_fssm_blob(&[], 128, 128, 128, 529, None),
    )
    .unwrap();
    // Duplicate fallback .meta: carries distractor vs_outputs; must NOT be merged because the
    // primary depth-only MS .meta already satisfies `fssm_satisfies_stage` via `ms_num_threads`.
    fs::write(
        native.join("ms_fallback.meta"),
        build_ms_fssm_blob(&[(6, 7, 3)], 64, 64, 64, 0, None),
    )
    .unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{ms_hex}", "stage": "mesh", "code_file": "native/ms.bin", "metadata_file": "native/ms_primary.meta"}},
    {{"code_identity": "{ms_hex}", "stage": "mesh", "code_file": "native/ms.bin", "metadata_file": "native/ms_fallback.meta"}}
  ],
  "dxil": [],
  "pipelines": [],
  "compute_pipelines": []
}}"#
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    let pack_res = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("depth-only mesh manifest must pack cleanly");
    assert_eq!(pack_res.summary.translated_ok, 1);
    let ms_entry = pack_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == mesh_compute_pack_key(ms_hash))
        .expect("mesh pack entry");
    assert!(ms_entry.mesh_output.is_some());
    assert!(ms_entry.vs_outputs.is_empty());

    let _ = fs::remove_dir_all(&root);
}

fn build_synthetic_vs_exporting_param(param_loc: u8) -> Vec<u8> {
    let mut words = vec![
        enc_vop1(0x01, 1, 242), // v_mov_b32 v1, 1.0
        enc_vop1(0x01, 2, 128), // v_mov_b32 v2, 0.0
    ];
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1])); // pos0
    words.extend_from_slice(&enc_exp(32 + param_loc, 0xF, false, true, false, [1, 2, 1, 2]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

#[test]
fn manifest_duplicate_fallback_recovers_slot48_vs_outputs_when_slot28_absent() {
    let root = make_temp_dir("playgta6_slot48_fallback_merge");
    let native = root.join("native");
    fs::create_dir_all(&native).unwrap();

    // Vertex stage whose duplicate fallback .meta has only slot 0x48 (slot 0x28 absent):
    // exercises manifest -> fssm_link -> parse_fssm_stage_metadata(slot 0x48) -> summary.vs_outputs.
    let vs_bytes = build_synthetic_vs_exporting_param(2);
    let vs_hash = fnv1a_64(&vs_bytes);
    let vs_hex = format_shader_hash(vs_hash);

    // Also include a mesh stage recovering a slot 0x48 fallback .meta after a non-FSSM primary.
    let ms_bytes = build_synthetic_mesh_shader(Some(2));
    let ms_hash = fnv1a_64(&ms_bytes);
    let ms_hex = format_shader_hash(ms_hash);

    fs::write(native.join("vs.bin"), &vs_bytes).unwrap();
    fs::write(native.join("ms.bin"), &ms_bytes).unwrap();
    fs::write(native.join("slot57.meta"), build_slot57_non_fssm_meta()).unwrap();
    fs::write(
        native.join("slot48_fssm.meta"),
        build_ms_fssm_blob(&[(6, 4, 2)], 128, 128, 128, 529, None),
    )
    .unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_hex}", "stage": "vertex", "code_file": "native/vs.bin", "metadata_file": "native/slot57.meta"}},
    {{"code_identity": "{vs_hex}", "stage": "vertex", "code_file": "native/vs.bin", "metadata_file": "native/slot48_fssm.meta"}},
    {{"code_identity": "{ms_hex}", "stage": "mesh", "code_file": "native/ms.bin", "metadata_file": "native/slot57.meta"}},
    {{"code_identity": "{ms_hex}", "stage": "mesh", "code_file": "native/ms.bin", "metadata_file": "native/slot48_fssm.meta"}}
  ],
  "dxil": [],
  "pipelines": [],
  "compute_pipelines": []
}}"#
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    let pack_res = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("manifest with slot 0x48 fallback must pack cleanly");
    assert_eq!(pack_res.summary.translated_ok, 2);
    let vs_entry = pack_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_hash)
        .expect("vertex pack entry");
    assert_eq!(
        vs_entry.vs_outputs,
        vec![WgslStageParamInfo { semantic_reg: 4, location: 2, mask: None }]
    );
    let ms_entry = pack_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == mesh_compute_pack_key(ms_hash))
        .expect("mesh pack entry");
    assert!(ms_entry.mesh_output.is_some());

    let _ = fs::remove_dir_all(&root);
}
