use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use playgta6_shaders::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use playgta6_shaders::pack::read_pack;
use playgta6_shaders::rdna2_pack::{
    Rdna2PackOptions, Rdna2StreamingOptions, load_only_hashes_file, mesh_compute_pack_key,
    pack_rdna2_manifest, pack_rdna2_manifest_streaming_to_file, pack_rdna2_manifest_to_file,
    pack_rdna2_sources,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), seq));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn enc_sopp(op: u32, simm16: i16) -> u32 {
    (0b1011_1111_1u32 << 23) | ((op & 0x7F) << 16) | ((simm16 as u16) as u32)
}

fn enc_vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    (0b0111_111u32 << 25) | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF)
}

fn enc_exp(
    target: u32,
    en: u32,
    compr: bool,
    done: bool,
    vm: bool,
    vsrc: [u32; 4],
) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(compr) << 10)
        | ((target & 0x3F) << 4)
        | (en & 0xF);
    let w1 = (vsrc[0] & 0xFF)
        | ((vsrc[1] & 0xFF) << 8)
        | ((vsrc[2] & 0xFF) << 16)
        | ((vsrc[3] & 0xFF) << 24);
    [w0, w1]
}

fn build_fullscreen_vs_rdna2() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, true, false, [1, 1, 1, 1])); // exp pos0
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn build_ps_rdna2(inline_const: u32) -> Vec<u8> {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 2, inline_const)); // v_mov_b32 v2, const
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 2, 2, 2])); // exp mrt0
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn build_compute_rdna2(vdst: u32) -> Vec<u8> {
    words_to_bytes(&[
        enc_vop1(0x01, vdst, 242),
        enc_sopp(0x0A, 0), // s_barrier
        enc_sopp(0x01, 0), // s_endpgm
    ])
}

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

/// `FSSM` v0x101 blob with a compute record (`ext + 0x24` RSRC2, `ext + 0x28..` NUM_THREAD).
fn cs_fssm_blob(rsrc2: u32, num_threads: [u32; 3]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let mut pl = vec![0u8; 0x200];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48] {
        pl[slot_off..slot_off + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }
    pl[0x60..0x68].copy_from_slice(&0xb0u64.to_le_bytes());
    let ext = 0xb0 + 0x54;
    pl[ext + 0x24..ext + 0x28].copy_from_slice(&rsrc2.to_le_bytes());
    for (i, t) in num_threads.iter().enumerate() {
        pl[ext + 0x28 + 4 * i..ext + 0x2c + 4 * i].copy_from_slice(&t.to_le_bytes());
    }
    let mut out = b"FSSM".to_vec();
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(&pl);
    out
}

#[test]
fn only_hashes_dxil_identity_matches_graphics_mesh_as_and_compute_stages_with_native_identity_files()
{
    let root = make_temp_dir("pg6_only_hashes_dxil_manifest");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    // Distinct RDNA2 shaders for every stage.
    let vs_bytes = build_fullscreen_vs_rdna2();
    let ps_gfx_bytes = build_ps_rdna2(129); // integer 1 -> Uint MRT0
    let ms_bytes = build_minimal_mesh_rdna2();
    let as_bytes = build_compute_rdna2(1);
    let ps_mesh_bytes = build_ps_rdna2(242); // float 1.0
    let cs_bytes = build_compute_rdna2(3);
    let cs_embedded_bytes = build_compute_rdna2(4);

    let vs_code_id = fnv1a_64(&vs_bytes);
    let ps_gfx_code_id = fnv1a_64(&ps_gfx_bytes);
    let ms_code_id = fnv1a_64(&ms_bytes);
    let ms_salted_id = mesh_compute_pack_key(ms_code_id);
    let as_code_id = fnv1a_64(&as_bytes);
    let ps_mesh_code_id = fnv1a_64(&ps_mesh_bytes);
    let cs_code_id = fnv1a_64(&cs_bytes);
    let cs_embedded_code_id = fnv1a_64(&cs_embedded_bytes);

    // Distinct native_identity (code+meta identity) used as blob filename stem!
    let vs_native_id = 0xA100_0000_0000_0001u64;
    let ps_gfx_native_id = 0xA100_0000_0000_0002u64;
    let ms_native_id = 0xA100_0000_0000_0003u64;
    let as_native_id = 0xA100_0000_0000_0004u64;
    let ps_mesh_native_id = 0xA100_0000_0000_0005u64;
    let cs_native_id = 0xA100_0000_0000_0006u64;
    let cs_embedded_native_id = 0xA100_0000_0000_0007u64;

    // Distinct DXIL identities (as logged in boot.log `no shader module for DXIL identity 0x...`).
    let vs_dxil_id = 0xD100_0000_0000_0001u64;
    let ps_gfx_dxil_id = 0xD100_0000_0000_0002u64;
    let ms_dxil_id = 0xD100_0000_0000_0003u64;
    let as_dxil_id = 0xD100_0000_0000_0004u64;
    let ps_mesh_dxil_id = 0xD100_0000_0000_0005u64;
    let cs_dxil_id = 0xD100_0000_0000_0006u64;

    for (native_id, bytes) in [
        (vs_native_id, &vs_bytes),
        (ps_gfx_native_id, &ps_gfx_bytes),
        (ms_native_id, &ms_bytes),
        (as_native_id, &as_bytes),
        (ps_mesh_native_id, &ps_mesh_bytes),
        (cs_native_id, &cs_bytes),
        (cs_embedded_native_id, &cs_embedded_bytes),
    ] {
        fs::write(
            native_dir.join(format!("{}.bin", format_shader_hash(native_id))),
            bytes,
        )
        .unwrap();
    }
    // Give CS a minimal non-FSSM meta and its embedded twin an 8x8x1 FSSM compute record.
    fs::write(
        native_dir.join(format!("{}.meta", format_shader_hash(cs_native_id))),
        [3u8, 4, 0, 0, 4, 1, 0, 0],
    )
    .unwrap();
    fs::write(
        native_dir.join(format!(
            "{}.meta",
            format_shader_hash(cs_embedded_native_id)
        )),
        cs_fssm_blob(0x0988, [8, 8, 1]),
    )
    .unwrap();

    // Full manifest without missing file (baseline for comparing exact pack keys & WGSL).
    let manifest_full_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_c}", "identity": "{vs_n}", "stage": "vertex", "code_file": "native/{vs_n}.bin"}},
    {{"code_identity": "{psg_c}", "identity": "{psg_n}", "stage": "pixel", "code_file": "native/{psg_n}.bin"}},
    {{"code_identity": "{ms_c}", "identity": "{ms_n}", "stage": "mesh", "code_file": "native/{ms_n}.bin"}},
    {{"code_identity": "{as_c}", "identity": "{as_n}", "stage": "as", "code_file": "native/{as_n}.bin"}},
    {{"code_identity": "{psm_c}", "identity": "{psm_n}", "stage": "pixel", "code_file": "native/{psm_n}.bin"}},
    {{"code_identity": "{cs_c}", "identity": "{cs_n}", "stage": "compute", "code_file": "native/{cs_n}.bin", "metadata_file": "native/{cs_n}.meta"}},
    {{"code_identity": "{cse_c}", "identity": "{cse_n}", "stage": "compute", "code_file": "native/{cse_n}.bin", "metadata_file": "native/{cse_n}.meta"}}
  ],
  "pipelines": [
    {{
      "vs": {{"dxil_identity": "{vs_d}", "native_code_identity": "{vs_c}", "native_identity": "{vs_n}"}},
      "ps": {{"dxil_identity": "{psg_d}", "native_code_identity": "{psg_c}", "native_identity": "{psg_n}"}},
      "rtv_formats": [42],
      "rect_list": true
    }},
    {{
      "ms": {{"dxil_identity": "{ms_d}", "native_code_identity": "{ms_c}", "native_identity": "{ms_n}"}},
      "as": {{"dxil_identity": "{as_d}", "native_code_identity": "{as_c}", "native_identity": "{as_n}"}},
      "ps": {{"dxil_identity": "{psm_d}", "native_code_identity": "{psm_c}", "native_identity": "{psm_n}"}},
      "rtv_formats": [28]
    }}
  ],
  "compute_pipelines": [
    {{
      "cs": {{
        "dxil_identity": "{cs_d}",
        "native_code_identity": "{cs_c}",
        "native_identity": "{cs_n}",
        "embedded_code_identity": "{cse_c}"
      }}
    }}
  ]
}}"#,
        vs_c = format_shader_hash(vs_code_id),
        vs_n = format_shader_hash(vs_native_id),
        vs_d = format_shader_hash(vs_dxil_id),
        psg_c = format_shader_hash(ps_gfx_code_id),
        psg_n = format_shader_hash(ps_gfx_native_id),
        psg_d = format_shader_hash(ps_gfx_dxil_id),
        ms_c = format_shader_hash(ms_code_id),
        ms_n = format_shader_hash(ms_native_id),
        ms_d = format_shader_hash(ms_dxil_id),
        as_c = format_shader_hash(as_code_id),
        as_n = format_shader_hash(as_native_id),
        as_d = format_shader_hash(as_dxil_id),
        psm_c = format_shader_hash(ps_mesh_code_id),
        psm_n = format_shader_hash(ps_mesh_native_id),
        psm_d = format_shader_hash(ps_mesh_dxil_id),
        cs_c = format_shader_hash(cs_code_id),
        cs_n = format_shader_hash(cs_native_id),
        cs_d = format_shader_hash(cs_dxil_id),
        cse_c = format_shader_hash(cs_embedded_code_id),
        cse_n = format_shader_hash(cs_embedded_native_id),
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, &manifest_full_json).unwrap();

    // Baseline full pack (without --only-hashes-file).
    let full = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("full manifest pack should succeed");
    assert_eq!(full.summary.translated_ok, 7);

    // 1. Graphics pipeline: pass ONLY `vs_dxil_id` -> includes BOTH VS and paired PS with exact MRT + rect_list!
    let gfx_from_vs_dxil = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            only_hashes: Some([vs_dxil_id].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("vs dxil_identity should pack VS + paired PS");
    let gfx_hashes: BTreeSet<u64> = gfx_from_vs_dxil.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        gfx_hashes,
        [vs_code_id, ps_gfx_code_id]
            .into_iter()
            .collect::<BTreeSet<_>>()
    );
    for entry in &gfx_from_vs_dxil.entries {
        let full_entry = full.entries.iter().find(|e| e.hash == entry.hash).unwrap();
        assert_eq!(entry.stage, full_entry.stage);
        assert_eq!(
            entry.wgsl, full_entry.wgsl,
            "filtered WGSL must match full manifest pack"
        );
    }
    let ps_gfx_wgsl = &gfx_from_vs_dxil
        .entries
        .iter()
        .find(|e| e.hash == ps_gfx_code_id)
        .unwrap()
        .wgsl;
    assert!(
        ps_gfx_wgsl.contains("vec4<u32>"),
        "paired PS must preserve Uint MRT0 typing from rtv_formats=42:\n{ps_gfx_wgsl}"
    );
    assert!(
        gfx_from_vs_dxil
            .summary
            .entries
            .iter()
            .find(|e| e.hash_fnv1a64 == vs_code_id)
            .unwrap()
            .rect_list_expanded,
        "VS must preserve rect_list_expanded"
    );

    // 2. Graphics pipeline: pass ONLY `ps_gfx_dxil_id` -> produces IDENTICAL pack to `vs_dxil_id`!
    let gfx_from_ps_dxil = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            only_hashes: Some([ps_gfx_dxil_id].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("ps dxil_identity should pack paired VS + PS");
    assert_eq!(gfx_from_ps_dxil.pack_bytes, gfx_from_vs_dxil.pack_bytes);

    // 3. Mesh pipeline: pass ONLY `ms_dxil_id`, ONLY `ps_mesh_dxil_id`, ONLY `as_dxil_id`,
    //    OR salted `mesh_compute_pack_key(ms_dxil_id)` -> all pack {ms_salted, as, ps_mesh}!
    let expected_mesh_keys: BTreeSet<u64> = [ms_salted_id, as_code_id, ps_mesh_code_id]
        .into_iter()
        .collect();
    for query_hash in [
        ms_dxil_id,
        ps_mesh_dxil_id,
        as_dxil_id,
        mesh_compute_pack_key(ms_dxil_id),
        ms_native_id,
    ] {
        let res = pack_rdna2_manifest(
            &manifest_path,
            &Rdna2PackOptions {
                only_hashes: Some([query_hash].into_iter().collect()),
                jobs: Some(2),
                ..Rdna2PackOptions::default()
            },
        )
        .expect("mesh/as/ps query should succeed");
        let got_keys: BTreeSet<u64> = res.entries.iter().map(|e| e.hash).collect();
        assert_eq!(
            got_keys, expected_mesh_keys,
            "query {} should match full mesh pipeline stages",
            format_shader_hash(query_hash)
        );
        for entry in &res.entries {
            let full_entry = full.entries.iter().find(|e| e.hash == entry.hash).unwrap();
            assert_eq!(entry.stage, full_entry.stage);
            assert_eq!(entry.wgsl, full_entry.wgsl);
        }
    }

    // 4. Compute pipeline: pass ONLY `cs_dxil_id` (or `cs_native_id` or `cs_embedded_code_id`)
    //    -> packs CS + embedded twin and preserves @workgroup_size(8, 8, 1)!
    let expected_cs_keys: BTreeSet<u64> = [cs_code_id, cs_embedded_code_id].into_iter().collect();
    for query_hash in [cs_dxil_id, cs_native_id, cs_embedded_code_id] {
        let res = pack_rdna2_manifest(
            &manifest_path,
            &Rdna2PackOptions {
                only_hashes: Some([query_hash].into_iter().collect()),
                jobs: Some(2),
                ..Rdna2PackOptions::default()
            },
        )
        .expect("compute query should succeed");
        let got_keys: BTreeSet<u64> = res.entries.iter().map(|e| e.hash).collect();
        assert_eq!(
            got_keys, expected_cs_keys,
            "compute query {} should pack both native_code_identity and embedded_code_identity",
            format_shader_hash(query_hash)
        );
        let cs_entry = res.entries.iter().find(|e| e.hash == cs_code_id).unwrap();
        assert!(
            cs_entry.wgsl.contains("@workgroup_size(8, 8, 1)"),
            "CS must preserve embedded twin FSSM workgroup_size:\n{}",
            cs_entry.wgsl
        );
        let full_cs = full.entries.iter().find(|e| e.hash == cs_code_id).unwrap();
        assert_eq!(cs_entry.wgsl, full_cs.wgsl);
    }

    // 5. Combined DXIL allowlist loaded from file -> matches ALL 7 stages identically to full pack!
    let hashes_file = root.join("active-hashes.txt");
    fs::write(
        &hashes_file,
        format!(
            "# active DXIL identities from boot.log\n{}\n{}\n{}\n",
            format_shader_hash(vs_dxil_id),
            format_shader_hash(ms_dxil_id),
            format_shader_hash(cs_dxil_id),
        ),
    )
    .unwrap();
    let loaded_only = load_only_hashes_file(&hashes_file).expect("load_only_hashes_file");
    let opts_all = Rdna2PackOptions {
        only_hashes: Some(loaded_only),
        jobs: Some(2),
        ..Rdna2PackOptions::default()
    };

    let out_batch = root.join("batch.wgsl.pack");
    let batch_res = pack_rdna2_manifest_to_file(&manifest_path, &out_batch, &opts_all)
        .expect("batch manifest to file");
    assert_eq!(batch_res.pack_bytes, full.pack_bytes);

    let out_stream = root.join("stream.wgsl.pack");
    let stream_res = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_stream,
        &Rdna2StreamingOptions {
            pack: opts_all.clone(),
            ..Rdna2StreamingOptions::default()
        },
    )
    .expect("streaming manifest to file");
    assert_eq!(stream_res.summary.translated_ok, 7);
    assert_eq!(fs::read(&out_stream).unwrap(), full.pack_bytes);

    // 6. Combined sources (`input_dir` + `--manifest` + `--only-hashes-file`, matching build_shader_pack.ps1).
    let sources_res = pack_rdna2_sources(Some(&root), Some(&manifest_path), &opts_all)
        .expect("combined sources pack with DXIL only_hashes should succeed");
    assert_eq!(sources_res.pack_bytes, full.pack_bytes);
    assert_eq!(read_pack(&sources_res.pack_bytes).unwrap().entries.len(), 7);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn only_hashes_matches_native_identity_only_pipeline_refs_and_file_stem_hashes() {
    let root = make_temp_dir("pg6_only_hashes_native_id_only");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_bytes = build_fullscreen_vs_rdna2();
    let ps_bytes = build_ps_rdna2(242);
    let solo_cs_bytes = build_compute_rdna2(5);

    let vs_code_id = fnv1a_64(&vs_bytes);
    let ps_code_id = fnv1a_64(&ps_bytes);
    let solo_cs_code_id = fnv1a_64(&solo_cs_bytes);

    let vs_native_id = 0xB200_0000_0000_0001u64;
    let ps_native_id = 0xB200_0000_0000_0002u64;
    let solo_file_stem_id = 0xB200_0000_0000_0003u64;

    let vs_dxil_id = 0xE200_0000_0000_0001u64;
    let ps_dxil_id = 0xE200_0000_0000_0002u64;

    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(vs_native_id))),
        &vs_bytes,
    )
    .unwrap();
    fs::write(
        native_dir.join(format!("{}.bin", format_shader_hash(ps_native_id))),
        &ps_bytes,
    )
    .unwrap();
    fs::write(
        native_dir.join(format!("cs_{:016x}.bin", solo_file_stem_id)),
        &solo_cs_bytes,
    )
    .unwrap();

    // Pipeline entry supplies ONLY `dxil_identity` + `native_identity` (no `native_code_identity`),
    // while `solo_cs` is not in any pipeline and is requested by its filename-stem hash.
    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_c}", "identity": "{vs_n}", "stage": "vertex", "code_file": "native/{vs_n}.bin"}},
    {{"code_identity": "{ps_c}", "identity": "{ps_n}", "stage": "pixel", "code_file": "native/{ps_n}.bin"}},
    {{"code_identity": "{cs_c}", "stage": "compute", "code_file": "native/cs_{cs_stem:016x}.bin"}}
  ],
  "pipelines": [
    {{
      "vs": {{"dxil_identity": "{vs_d}", "native_identity": "{vs_n}"}},
      "ps": {{"dxil_identity": "{ps_d}", "native_identity": "{ps_n}"}},
      "rect_list": true
    }}
  ]
}}"#,
        vs_c = format_shader_hash(vs_code_id),
        vs_n = format_shader_hash(vs_native_id),
        vs_d = format_shader_hash(vs_dxil_id),
        ps_c = format_shader_hash(ps_code_id),
        ps_n = format_shader_hash(ps_native_id),
        ps_d = format_shader_hash(ps_dxil_id),
        cs_c = format_shader_hash(solo_cs_code_id),
        cs_stem = solo_file_stem_id,
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    // Request PS by `dxil_identity` + solo CS by filename-stem hash.
    let res = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            only_hashes: Some([ps_dxil_id, solo_file_stem_id].into_iter().collect()),
            jobs: Some(2),
            ..Rdna2PackOptions::default()
        },
    )
    .expect("native_identity-only pipeline ref and file-stem hash should match");
    let got_keys: BTreeSet<u64> = res.entries.iter().map(|e| e.hash).collect();
    assert_eq!(
        got_keys,
        [vs_code_id, ps_code_id, solo_cs_code_id]
            .into_iter()
            .collect::<BTreeSet<_>>()
    );
    assert_eq!(
        res.entries
            .iter()
            .find(|e| e.hash == solo_cs_code_id)
            .unwrap()
            .stage,
        ShaderStage::Compute
    );
    assert!(
        res.summary
            .entries
            .iter()
            .find(|e| e.hash_fnv1a64 == vs_code_id)
            .unwrap()
            .rect_list_expanded
    );

    let _ = fs::remove_dir_all(&root);
}
