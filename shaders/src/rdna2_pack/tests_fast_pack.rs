use std::collections::BTreeSet;
use std::fs;

use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::pack::read_pack;
use crate::rdna2_to_wgsl::Rdna2StageOverride;

use super::super::*;
use super::{
    assert_naga_wgsl_valid, build_fullscreen_triangle_vs_rdna2, build_minimal_compute_rdna2,
    build_textured_splash_ps_rdna2, enc_exp, enc_sopp, enc_vintrp, enc_vop1, make_temp_dir,
    words_to_bytes,
};

fn build_minimal_mesh_rdna2() -> Vec<u8> {
    // s_mov_b32 m0, (1 << 12) | 3 ; s_sendmsg MSG_GS_ALLOC_REQ ; exp pos0 ; exp prim ; s_endpgm
    words_to_bytes(&[
        (0b1011_1110_1u32 << 23) | (124u32 << 16) | (0x03u32 << 8) | 0xFFu32,
        (1u32 << 12) | 3u32,
        (0b1011_1111_1u32 << 23) | (0x10u32 << 16) | 9u32,
        (0b111110u32 << 26) | (12u32 << 4) | 0xFu32,
        0x0302_0100,
        (0b111110u32 << 26) | (1u32 << 11) | (20u32 << 4) | 0x1u32,
        0x0000_0004,
        (0b1011_1111_1u32 << 23) | (0x01u32 << 16),
    ])
}

/// Vertex shader that exports ONLY `pos0` (no `param0`), for testing inter-stage pair validation.
fn build_pos_only_vs_rdna2() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

/// Pixel shader that actively reads `attr0.x` (`param0`) and exports `mrt0`.
fn build_param0_reader_ps_rdna2() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 2, 2, 2]));
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

#[test]
fn only_hashes_filters_blobs_before_translation_and_is_deterministic_across_jobs() {
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("vs_0000000000009001.rdna2", vs_bytes),
        Rdna2BlobInput::new("ps_0000000000009002.rdna2", ps_bytes),
        Rdna2BlobInput::new("cs_0000000000009003.rdna2", cs_bytes),
        // Excluded truncated blob must be filtered out before translation so `failed == 0`.
        Rdna2BlobInput::new("bad_0000000000009004.rdna2", vec![0xDE, 0xAD]),
    ];

    let only: BTreeSet<u64> = [0x9001, 0x9003].into_iter().collect();
    let opts_j1 = Rdna2PackOptions {
        only_hashes: Some(only.clone()),
        jobs: Some(1),
        ..Rdna2PackOptions::default()
    };
    let opts_j4 = Rdna2PackOptions {
        jobs: Some(4),
        ..opts_j1.clone()
    };

    let res_j1 = pack_rdna2_blobs(&blobs, &opts_j1).expect("only_hashes jobs=1 should succeed");
    let res_j4 = pack_rdna2_blobs(&blobs, &opts_j4).expect("only_hashes jobs=4 should succeed");

    assert_eq!(res_j1.pack_bytes, res_j4.pack_bytes);
    assert_eq!(res_j1.summary.to_json(), res_j4.summary.to_json());
    assert_eq!(res_j1.summary.to_text(), res_j4.summary.to_text());
    assert_eq!(res_j1.summary, res_j4.summary);

    assert_eq!(res_j4.summary.total_blobs, 2);
    assert_eq!(res_j4.summary.translated_ok, 2);
    assert_eq!(res_j4.summary.failed, 0);
    assert_eq!(res_j4.summary.skipped_or_failed, 0);
    let hashes: Vec<u64> = res_j4.entries.iter().map(|e| e.hash).collect();
    assert_eq!(hashes, vec![0x9001, 0x9003]);
    for entry in &res_j4.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    // Empty allowlist must pack 0 entries cleanly (never fall back to packing everything).
    let res_empty = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            only_hashes: Some(BTreeSet::new()),
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("empty only_hashes should produce empty valid pack");
    assert_eq!(res_empty.summary.total_blobs, 0);
    assert_eq!(res_empty.summary.translated_ok, 0);
    assert!(res_empty.entries.is_empty());
    assert_eq!(read_pack(&res_empty.pack_bytes).unwrap().entries.len(), 0);
}

#[test]
fn only_hashes_matches_salted_and_unsalted_mesh_compute_keys() {
    let mesh_bytes = build_minimal_mesh_rdna2();
    let base_hash = 0x1234_5678_9abc_def0u64;
    let salted_hash = mesh_compute_pack_key(base_hash);
    let cs_bytes = build_minimal_compute_rdna2();

    let blobs = vec![
        Rdna2BlobInput::new("ms_123456789abcdef0.rdna2", mesh_bytes)
            .with_stage(Rdna2StageOverride::Mesh)
            .with_hash(base_hash),
        Rdna2BlobInput::new("cs_000000000000aaaa.rdna2", cs_bytes),
    ];

    // Requesting by unsalted code_identity matches the mesh shader.
    let res_unsalted = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            only_hashes: Some([base_hash].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("unsalted mesh hash should match");
    assert_eq!(res_unsalted.summary.translated_ok, 1);
    assert_eq!(res_unsalted.summary.mesh_compute_packed, 1);
    assert_eq!(res_unsalted.entries[0].hash, salted_hash);

    // Requesting by salted WGPK pack key ALSO matches the mesh shader.
    let res_salted = pack_rdna2_blobs(
        &blobs,
        &Rdna2PackOptions {
            only_hashes: Some([salted_hash].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("salted mesh hash should match");
    assert_eq!(res_salted.pack_bytes, res_unsalted.pack_bytes);
    assert_eq!(res_salted.summary.to_json(), res_unsalted.summary.to_json());
}

#[test]
fn only_hashes_manifest_keeps_paired_vs_ps_together_and_preserves_interstage_and_rect_list() {
    let root = make_temp_dir("playgta6_rdna2_fast_pack_manifest");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_good = build_fullscreen_triangle_vs_rdna2();
    let ps_good = build_textured_splash_ps_rdna2();
    let vs_bad = build_pos_only_vs_rdna2();
    let ps_bad = build_param0_reader_ps_rdna2();
    let cs_solo = build_minimal_compute_rdna2();
    let ms_solo = build_minimal_mesh_rdna2();

    let vs_good_h = fnv1a_64(&vs_good);
    let ps_good_h = fnv1a_64(&ps_good);
    let vs_bad_h = fnv1a_64(&vs_bad);
    let ps_bad_h = fnv1a_64(&ps_bad);
    let cs_solo_h = fnv1a_64(&cs_solo);
    let ms_solo_h = fnv1a_64(&ms_solo);
    let ms_salted_h = mesh_compute_pack_key(ms_solo_h);

    for (h, bytes) in [
        (vs_good_h, &vs_good),
        (ps_good_h, &ps_good),
        (vs_bad_h, &vs_bad),
        (ps_bad_h, &ps_bad),
        (cs_solo_h, &cs_solo),
        (ms_solo_h, &ms_solo),
    ] {
        fs::write(native_dir.join(format!("{}.bin", format_shader_hash(h))), bytes).unwrap();
    }

    let missing_id = "0xdeadbeef00009999";
    let manifest_path = root.join("manifest.json");
    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_g}", "stage": "vertex", "code_file": "native/{vs_g}.bin"}},
    {{"code_identity": "{ps_g}", "stage": "pixel", "code_file": "native/{ps_g}.bin"}},
    {{"code_identity": "{vs_b}", "stage": "vertex", "code_file": "native/{vs_b}.bin"}},
    {{"code_identity": "{ps_b}", "stage": "pixel", "code_file": "native/{ps_b}.bin"}},
    {{"code_identity": "{cs_s}", "stage": "compute", "code_file": "native/{cs_s}.bin"}},
    {{"code_identity": "{ms_s}", "stage": "mesh", "code_file": "native/{ms_s}.bin"}},
    {{"code_identity": "{missing_id}", "stage": "compute", "code_file": "native/{missing_id}.bin"}}
  ],
  "pipelines": [
    {{
      "vs": {{"native_code_identity": "{vs_g}"}},
      "ps": {{"native_code_identity": "{ps_g}"}},
      "rect_list": true
    }},
    {{
      "vs": {{"native_code_identity": "{vs_b}"}},
      "ps": {{"native_code_identity": "{ps_b}"}}
    }}
  ]
}}"#,
        vs_g = format_shader_hash(vs_good_h),
        ps_g = format_shader_hash(ps_good_h),
        vs_b = format_shader_hash(vs_bad_h),
        ps_b = format_shader_hash(ps_bad_h),
        cs_s = format_shader_hash(cs_solo_h),
        ms_s = format_shader_hash(ms_solo_h),
    );
    fs::write(&manifest_path, manifest_json).unwrap();

    // 1. Request ONLY `ps_good_h`: 1-hop pairing pulls in `vs_good_h`, skips the missing file
    //    and broken `(vs_bad, ps_bad)` pair completely, so strict mode (`best_effort: false`) passes!
    let opts_ps_j1 = Rdna2PackOptions {
        best_effort: false,
        only_hashes: Some([ps_good_h].into_iter().collect()),
        jobs: Some(1),
        ..Rdna2PackOptions::default()
    };
    let opts_ps_j4 = Rdna2PackOptions {
        jobs: Some(4),
        ..opts_ps_j1.clone()
    };
    let res_j1 = pack_rdna2_manifest(&manifest_path, &opts_ps_j1)
        .expect("strict delta pack for ps_good should succeed");
    let res_j4 = pack_rdna2_manifest(&manifest_path, &opts_ps_j4)
        .expect("strict delta pack jobs=4 should succeed");

    assert_eq!(res_j1.pack_bytes, res_j4.pack_bytes);
    assert_eq!(res_j1.summary.to_json(), res_j4.summary.to_json());
    assert_eq!(res_j1.summary.to_text(), res_j4.summary.to_text());

    let packed_hashes: BTreeSet<u64> = res_j4.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        packed_hashes,
        [vs_good_h, ps_good_h].into_iter().collect::<BTreeSet<_>>()
    );
    let vs_summary = res_j4
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_good_h)
        .expect("paired VS must be present in summary");
    assert!(
        vs_summary.rect_list_expanded,
        "rect_list_expanded must be preserved on filtered manifest stages"
    );
    let json = res_j4.summary.to_json();
    assert!(
        json.contains("\"rect_list_expanded\": true"),
        "summary JSON must preserve rect_list_expanded:\n{json}"
    );

    // 2. Request ONLY `vs_good_h`: 1-hop pairing pulls in `ps_good_h` identically!
    let res_vs = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            only_hashes: Some([vs_good_h].into_iter().collect()),
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("strict delta pack for vs_good should succeed");
    assert_eq!(res_vs.pack_bytes, res_j4.pack_bytes);
    assert_eq!(res_vs.summary.to_json(), res_j4.summary.to_json());

    // 3. Request ONLY `ps_bad_h` in strict mode: pulls in paired `vs_bad_h` and catches missing VS output!
    let err = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            only_hashes: Some([ps_bad_h].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect_err("strict delta pack for ps_bad must still validate paired vs_bad outputs");
    assert!(
        err.to_string().contains("no matching vertex output"),
        "unexpected error: {err}"
    );

    // 4. Request ONLY `cs_solo_h` + salted `ms_salted_h`: packs exactly those 2 compute stages.
    let res_cs_ms = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: false,
            only_hashes: Some([cs_solo_h, ms_salted_h].into_iter().collect()),
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("delta pack for compute + salted mesh should succeed");
    assert_eq!(res_cs_ms.summary.translated_ok, 2);
    assert_eq!(res_cs_ms.summary.compute_packed, 2);
    assert_eq!(res_cs_ms.summary.mesh_compute_packed, 1);
    let cs_ms_hashes: BTreeSet<u64> = res_cs_ms.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        cs_ms_hashes,
        [cs_solo_h, ms_salted_h].into_iter().collect::<BTreeSet<_>>()
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn combined_sources_skips_already_packed_manifest_hashes_and_honors_only_hashes() {
    let root = make_temp_dir("playgta6_rdna2_fast_pack_sources");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    // Bare shader without EXP/barrier: manifest declares Vertex, directory Auto infers Compute.
    let vs_bytes = words_to_bytes(&[enc_vop1(0x01, 0, 242), enc_sopp(0x01, 0)]);
    let vs_h = fnv1a_64(&vs_bytes);
    let cs_bytes = build_minimal_compute_rdna2();
    let cs_h = fnv1a_64(&cs_bytes);
    let loose_ps = build_textured_splash_ps_rdna2();
    let loose_ps_h = fnv1a_64(&loose_ps);

    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(vs_h))),
        &vs_bytes,
    )
    .unwrap();
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(cs_h))),
        &cs_bytes,
    )
    .unwrap();
    // Loose shader present in `root` directory, NOT listed in manifest.json
    fs::write(root.join("loose_ps.bin"), &loose_ps).unwrap();

    let manifest_path = root.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs}", "stage": "vertex", "code_file": "native/{vs}.bin"}},
    {{"code_identity": "{cs}", "stage": "compute", "code_file": "native/{cs}.bin"}}
  ]
}}"#,
            vs = format_shader_hash(vs_h),
            cs = format_shader_hash(cs_h),
        ),
    )
    .unwrap();

    // Full combined pack (exact build_shader_pack.ps1 pattern: input_dir == dump_dir + manifest).
    let full = pack_rdna2_sources(
        Some(&root),
        Some(&manifest_path),
        &Rdna2PackOptions {
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("full combined sources pack should succeed");
    assert_eq!(full.summary.translated_ok, 3);
    assert_eq!(full.summary.failed, 0);
    // The 2 manifest files also discovered in `root/native/` are skipped without re-translating.
    assert_eq!(full.summary.skipped_or_failed, 2);
    let vs_entry = full.entries.iter().find(|e| e.hash == vs_h).unwrap();
    assert_eq!(vs_entry.stage, ShaderStage::Vertex);

    // Filtered combined pack: select manifest `vs_h` + loose `loose_ps_h`, exclude `cs_h`.
    let filtered = pack_rdna2_sources(
        Some(&root),
        Some(&manifest_path),
        &Rdna2PackOptions {
            only_hashes: Some([vs_h, loose_ps_h].into_iter().collect()),
            jobs: Some(4),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("filtered combined sources pack should succeed");
    assert_eq!(filtered.summary.translated_ok, 2);
    assert_eq!(filtered.summary.failed, 0);
    let filtered_hashes: BTreeSet<u64> = filtered.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        filtered_hashes,
        [vs_h, loose_ps_h].into_iter().collect::<BTreeSet<_>>()
    );
    assert_eq!(
        filtered
            .entries
            .iter()
            .find(|e| e.hash == vs_h)
            .unwrap()
            .stage,
        ShaderStage::Vertex
    );

    let _ = fs::remove_dir_all(&root);
}
