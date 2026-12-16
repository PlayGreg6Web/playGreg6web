use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::pack::{PACK_MAGIC, PACK_VERSION, read_pack};
use crate::rdna2_to_wgsl::Rdna2StageOverride;

use super::*;

pub(super) fn make_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub(super) fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub(super) fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

pub(super) fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

pub(super) fn enc_vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (u32::from(op & 0x3F) << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(vsrc1) << 9)
        | u32::from(src0 & 0x1FF)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn enc_vop3(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    clamp: bool,
    omod: u8,
    abs: u8,
    neg: u8,
) -> [u32; 2] {
    let w0 = (0b110101u32 << 26)
        | (u32::from(op & 0x3FF) << 16)
        | (u32::from(clamp) << 15)
        | (u32::from(abs & 0x7) << 8)
        | u32::from(vdst);
    let w1 = (u32::from(neg & 0x7) << 29)
        | (u32::from(omod & 0x3) << 27)
        | (u32::from(src2 & 0x1FF) << 18)
        | (u32::from(src1 & 0x1FF) << 9)
        | u32::from(src0 & 0x1FF);
    [w0, w1]
}

pub(super) fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
}

pub(super) fn enc_exp(
    target: u8,
    en: u8,
    compr: bool,
    done: bool,
    vm: bool,
    vsrc: [u8; 4],
) -> [u32; 2] {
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

pub(super) fn enc_mimg(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(ssamp & 0x1F) << 21)
        | (u32::from(srsrc & 0x1F) << 16)
        | (u32::from(vdata) << 8)
        | u32::from(vaddr);
    [w0, w1]
}

pub(super) fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

/// Synthetic RDNA2 fullscreen-triangle vertex shader (`vertex_index` -> clip pos + UV).
pub(super) fn build_fullscreen_triangle_vs_rdna2() -> Vec<u8> {
    let mut words = vec![
        enc_vop2(0x18, 1, 128 + 1, 0), // v_lshlrev_b32 v1, 1, v0
        enc_vop2(0x19, 1, 128 + 2, 1), // v_and_b32 v1, 2, v1
        enc_vop2(0x19, 2, 128 + 2, 0), // v_and_b32 v2, 2, v0
        enc_vop1(0x06, 1, 256 + 1),    // v_cvt_f32_u32 v1, v1
        enc_vop1(0x06, 2, 256 + 2),    // v_cvt_f32_u32 v2, v2
    ];
    words.extend_from_slice(&enc_vop3(0x14B, 3, 256 + 1, 244, 243, false, 0, 0, 0));
    words.extend_from_slice(&enc_vop3(0x14B, 4, 256 + 2, 244, 242, false, 0, 0, 0b001));
    words.push(enc_vop1(0x01, 5, 128)); // v_mov_b32 v5, 0
    words.push(enc_vop1(0x01, 6, 242)); // v_mov_b32 v6, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [3, 4, 5, 6]));
    words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [1, 2, 0, 0]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

/// Synthetic RDNA2 textured splash pixel shader (`VINTRP` UV -> `image_sample` -> `exp mrt0`).
pub(super) fn build_textured_splash_ps_rdna2() -> Vec<u8> {
    let mut words = vec![
        enc_vintrp(0, 2, 0, 0, 0),
        enc_vintrp(1, 2, 0, 0, 1),
        enc_vintrp(0, 3, 0, 1, 0),
        enc_vintrp(1, 3, 0, 1, 1),
    ];
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 2, 1));
    words.push(enc_sopp(0x0C, 0x3F70)); // s_waitcnt vmcnt(0)
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

/// Synthetic RDNA2 compute shader (`s_barrier` + `s_endpgm`).
pub(super) fn build_minimal_compute_rdna2() -> Vec<u8> {
    words_to_bytes(&[
        enc_vop1(0x01, 1, 242), // v_mov_b32 v1, 1.0
        enc_sopp(0x0A, 0),      // s_barrier
        enc_sopp(0x01, 0),      // s_endpgm
    ])
}

pub(super) fn assert_naga_wgsl_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL parse failed:\n{}\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
    let mut validator = Validator::new(
        ValidationFlags::all(),
        Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    );
    validator.validate(&module).unwrap_or_else(|e| {
        panic!(
            "WGSL validation failed:\n{}\nWGSL:\n{wgsl}",
            e.emit_to_string(wgsl)
        )
    });
}

#[test]
fn filename_hint_parsing_covers_stage_hash_and_fallbacks() {
    assert_eq!(
        parse_filename_hint("vs_0123456789abcdef.rdna2"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Vertex,
            hash: Some(0x0123_4567_89ab_cdef),
        }
    );
    assert_eq!(
        parse_filename_hint("ps_FEDCBA9876543210.rdna2"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Pixel,
            hash: Some(0xfedc_ba98_7654_3210),
        }
    );
    assert_eq!(
        parse_filename_hint("cs_0000000000000042.shader"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Compute,
            hash: Some(0x42),
        }
    );
    assert_eq!(
        parse_filename_hint("0011223344556677.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Auto,
            hash: Some(0x0011_2233_4455_6677),
        }
    );
    assert_eq!(
        parse_filename_hint("vs_0x0011223344556677.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Vertex,
            hash: Some(0x0011_2233_4455_6677),
        }
    );
    assert_eq!(
        parse_filename_hint("aabbccddeeff0011_fs.rdna2"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Pixel,
            hash: Some(0xaabb_ccdd_eeff_0011),
        }
    );
    assert_eq!(
        parse_filename_hint("splash_vs.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Vertex,
            hash: None,
        }
    );
    assert_eq!(
        parse_filename_hint("arbitrary_shader.bin"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Auto,
            hash: None,
        }
    );
    assert_eq!(
        parse_filename_hint("dir/nested/vs_deadbeefcafebabe.rdna2"),
        Rdna2FilenameHint {
            stage: Rdna2StageOverride::Vertex,
            hash: Some(0xdead_beef_cafe_babe),
        }
    );
    assert_eq!(parse_filename_hint(".bin"), Rdna2FilenameHint::default());
    assert_eq!(parse_filename_hint(""), Rdna2FilenameHint::default());
}

#[test]
fn packs_synthetic_fullscreen_vs_and_textured_splash_ps_round_trip_wgpk() {
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();
    let cs_expected_hash = fnv1a_64(&cs_bytes);

    let blobs = vec![
        Rdna2BlobInput::new("ps_2000000000000002.rdna2", ps_bytes),
        Rdna2BlobInput::new("unlabeled_compute.bin", cs_bytes),
        Rdna2BlobInput::new("vs_1000000000000001.rdna2", vs_bytes),
    ];

    let result = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default())
        .expect("pack_rdna2_blobs should succeed");

    assert_eq!(result.summary.total_blobs, 3);
    assert_eq!(result.summary.translated_ok, 3);
    assert_eq!(result.summary.skipped_or_failed, 0);
    assert_eq!(result.summary.vertex_count, 1);
    assert_eq!(result.summary.pixel_count, 1);
    assert_eq!(result.summary.compute_count, 1);
    assert_eq!(result.summary.pack_bytes, result.pack_bytes.len());
    assert_eq!(&result.pack_bytes[0..4], &PACK_MAGIC);

    let decoded = read_pack(&result.pack_bytes).expect("WGPK round-trip read should succeed");
    assert_eq!(decoded.version, PACK_VERSION);
    assert_eq!(decoded.flags, 0);
    assert_eq!(decoded.entries.len(), 3);

    // Entries must be strictly sorted by ascending u64 hash.
    for pair in decoded.entries.windows(2) {
        assert!(
            pair[0].hash < pair[1].hash,
            "WGPK entries must be deterministically sorted by hash"
        );
    }

    let vs_entry = decoded
        .entries
        .iter()
        .find(|e| e.hash == 0x1000_0000_0000_0001)
        .expect("VS entry must exist");
    assert_eq!(vs_entry.stage, ShaderStage::Vertex);
    assert!(vs_entry.wgsl.contains("@vertex"));
    assert!(vs_entry.wgsl.contains("@builtin(vertex_index)"));
    assert!(vs_entry.wgsl.contains("@builtin(position)"));
    assert_naga_wgsl_valid(&vs_entry.wgsl);

    let ps_entry = decoded
        .entries
        .iter()
        .find(|e| e.hash == 0x2000_0000_0000_0002)
        .expect("PS entry must exist");
    assert_eq!(ps_entry.stage, ShaderStage::Fragment);
    assert!(ps_entry.wgsl.contains("@fragment"));
    assert!(ps_entry.wgsl.contains("fn fs_main("));
    assert!(ps_entry.wgsl.contains("texture_2d<f32>"));
    assert!(ps_entry.wgsl.contains("textureSample("));
    assert_naga_wgsl_valid(&ps_entry.wgsl);

    // Per-entry summary + explicit bindings in pack summary JSON.
    assert_eq!(result.summary.entries.len(), 3);
    let ps_summary = result
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == 0x2000_0000_0000_0002)
        .expect("PS summary must exist");
    assert_eq!(ps_summary.entry_point, "fs_main");
    assert_eq!(ps_summary.bindings.len(), 2);
    let summary_json = result.summary.to_json();
    assert!(
        summary_json.contains("\"entries\": ["),
        "JSON:\n{summary_json}"
    );
    assert!(
        summary_json.contains("\"entry_point\": \"fs_main\""),
        "JSON:\n{summary_json}"
    );
    assert!(
        summary_json.contains(
            "{\"group\": 0, \"binding\": 1, \"kind\": \"texture_2d\", \"name\": \"tex0\", \"view_dimension\": \"2d\", \"unresolved_reason\": \"unwritten_sgpr\"}"
        ),
        "JSON:\n{summary_json}"
    );
    assert!(
        summary_json.contains(
            "{\"group\": 0, \"binding\": 2, \"kind\": \"sampler\", \"name\": \"samp0\", \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{summary_json}"
    );

    let cs_entry = decoded
        .entries
        .iter()
        .find(|e| e.hash == cs_expected_hash)
        .expect("auto-hashed CS entry must exist");
    assert_eq!(cs_entry.stage, ShaderStage::Compute);
    assert!(cs_entry.wgsl.contains("@compute"));
    assert!(cs_entry.wgsl.contains("workgroupBarrier()"));
    assert_naga_wgsl_valid(&cs_entry.wgsl);
}

#[test]
fn pack_rdna2_blobs_skips_short_and_duplicate_hashes_deterministically() {
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();

    let blobs_a = vec![
        Rdna2BlobInput::new("empty.bin", vec![]),
        Rdna2BlobInput::new("too_short.rdna2", vec![0xAA, 0xBB, 0xCC]),
        Rdna2BlobInput::new("vs_00000000000000aa.rdna2", vs_bytes.clone()),
        Rdna2BlobInput::new("vs_dup_00000000000000aa.rdna2", vs_bytes.clone()),
        Rdna2BlobInput::new("ps_00000000000000bb.shader", ps_bytes.clone()),
    ];
    let mut blobs_b = blobs_a.clone();
    blobs_b.reverse();

    let res_a = pack_rdna2_blobs(&blobs_a, &Rdna2PackOptions::default()).unwrap();
    let res_b = pack_rdna2_blobs(&blobs_b, &Rdna2PackOptions::default()).unwrap();

    assert_eq!(res_a.pack_bytes, res_b.pack_bytes);
    assert_eq!(res_a.summary, res_b.summary);
    assert_eq!(res_a.summary.total_blobs, 5);
    assert_eq!(res_a.summary.translated_ok, 2);
    assert_eq!(res_a.summary.skipped_or_failed, 3);
    assert_eq!(res_a.summary.vertex_count, 1);
    assert_eq!(res_a.summary.pixel_count, 1);
    assert_eq!(res_a.summary.compute_count, 0);
}

#[test]
fn pack_rdna2_directory_walks_subdirs_ignores_non_matching_and_escaping_symlinks() {
    let root = make_temp_dir("playgta6_rdna2_pack_dir");
    let input_dir = root.join("shaders_in");
    let nested_dir = input_dir.join("splash");
    let outside_dir = root.join("outside");
    fs::create_dir_all(&nested_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();

    fs::write(nested_dir.join("vs_0000000000000001.rdna2"), &vs_bytes).unwrap();
    fs::write(nested_dir.join("ps_0000000000000002.shader"), &ps_bytes).unwrap();
    fs::write(input_dir.join("0000000000000003.bin"), &cs_bytes).unwrap();
    // Empty blob -> counted as skipped_or_failed.
    fs::write(input_dir.join("empty.bin"), b"").unwrap();
    // Non-matching extensions -> ignored completely.
    fs::write(input_dir.join("notes.txt"), b"ignore me").unwrap();
    fs::write(input_dir.join("already.wgsl"), b"// ignore").unwrap();

    // Outside file + symlink escaping input_dir (best-effort on Windows without symlink privileges).
    let outside_blob = outside_dir.join("vs_9999999999999999.rdna2");
    fs::write(&outside_blob, &vs_bytes).unwrap();
    let escape_link = input_dir.join("vs_9999999999999999.rdna2");
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(&outside_blob, &escape_link);
    }
    #[cfg(windows)]
    {
        let _ = std::os::windows::fs::symlink_file(&outside_blob, &escape_link);
    }

    let result = pack_rdna2_directory(&input_dir, &Rdna2PackOptions::default())
        .expect("pack_rdna2_directory should succeed");

    assert_eq!(result.summary.total_blobs, 4);
    assert_eq!(result.summary.translated_ok, 3);
    assert_eq!(result.summary.skipped_or_failed, 1);
    assert_eq!(result.summary.vertex_count, 1);
    assert_eq!(result.summary.pixel_count, 1);
    assert_eq!(result.summary.compute_count, 1);

    let decoded = read_pack(&result.pack_bytes).unwrap();
    assert_eq!(decoded.entries.len(), 3);
    assert_eq!(decoded.entries[0].hash, 1);
    assert_eq!(decoded.entries[0].stage, ShaderStage::Vertex);
    assert_eq!(decoded.entries[1].hash, 2);
    assert_eq!(decoded.entries[1].stage, ShaderStage::Fragment);
    assert_eq!(decoded.entries[2].hash, 3);
    assert_eq!(decoded.entries[2].stage, ShaderStage::Compute);
    // Escaping symlink hash 0x9999999999999999 must never be packed.
    assert!(
        decoded
            .entries
            .iter()
            .all(|e| e.hash != 0x9999_9999_9999_9999)
    );

    // Strictly sanitized JSON and text summaries: zero host paths, zero usernames.
    let json = result.summary.to_json();
    let text = result.summary.to_text();
    let root_str = root.to_string_lossy().replace('\\', "/");
    for rendered in [&json, &text] {
        assert!(rendered.contains("total_blobs"));
        assert!(rendered.contains("translated_ok"));
        assert!(rendered.contains("skipped_or_failed"));
        assert!(rendered.contains("vertex_count"));
        assert!(rendered.contains("pixel_count"));
        assert!(rendered.contains("compute_count"));
        assert!(rendered.contains("pack_bytes"));
        assert!(!rendered.contains(&root_str));
        assert!(!rendered.contains("shaders_in"));
        assert!(!rendered.contains("outside"));
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_directory_rejects_missing_or_file_input_without_leaking_host_path() {
    let root = make_temp_dir("playgta6_rdna2_pack_err");
    let missing = root.join("does_not_exist");
    let file = root.join("single.bin");
    fs::write(&file, build_minimal_compute_rdna2()).unwrap();

    let root_str = root.to_string_lossy().replace('\\', "/");

    let err_missing = pack_rdna2_directory(&missing, &Rdna2PackOptions::default())
        .unwrap_err()
        .to_string();
    assert!(!err_missing.contains(&root_str));

    let err_file = pack_rdna2_directory(&file, &Rdna2PackOptions::default())
        .unwrap_err()
        .to_string();
    assert!(!err_file.contains(&root_str));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_blobs_emits_tight_cbv_sizes_and_binding_metadata_in_json() {
    // 1) Small CBV shader reading cb[0..2] (offsets 0..44) -> 48 B (3 vec4s)
    let mut small_words = Vec::new();
    small_words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x00, false, false));
    small_words.extend_from_slice(&enc_smem(0x08, 8, 0, 0x7D, 0x2C, false, false));
    small_words.push(enc_vop1(0x01, 0, 4));
    small_words.push(enc_vop1(0x01, 1, 8));
    small_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    small_words.push(enc_sopp(0x01, 0));

    // 2) Large CBV shader reading cb[20] (offset 0x140) -> 336 B (21 vec4s)
    let mut large_words = Vec::new();
    large_words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x140, false, false));
    large_words.push(enc_vop1(0x01, 0, 4));
    large_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 0, 0, 0]));
    large_words.push(enc_sopp(0x01, 0));

    // 3) Multi-CBV shader: cb0 reading vec4 1 (32 B) and cb1 reading vec4 5 (96 B)
    let mut multi_words = Vec::new();
    multi_words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x10, false, false));
    multi_words.extend_from_slice(&enc_smem(0x0A, 8, 2, 0x7D, 0x50, false, false));
    multi_words.push(enc_vop1(0x01, 0, 4));
    multi_words.push(enc_vop1(0x01, 1, 8));
    multi_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    multi_words.push(enc_sopp(0x01, 0));

    let blobs = vec![
        Rdna2BlobInput::new("ps_0000000000000101.rdna2", words_to_bytes(&small_words)),
        Rdna2BlobInput::new("ps_0000000000000102.rdna2", words_to_bytes(&large_words)),
        Rdna2BlobInput::new("ps_0000000000000103.rdna2", words_to_bytes(&multi_words)),
    ];

    let result = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default())
        .expect("pack_rdna2_blobs should succeed");
    assert_eq!(result.summary.translated_ok, 3);

    let decoded = read_pack(&result.pack_bytes).expect("WGPK read should succeed");
    assert_eq!(decoded.entries.len(), 3);
    assert!(decoded.entries[0].wgsl.contains("array<vec4<u32>, 3>"));
    assert!(decoded.entries[1].wgsl.contains("array<vec4<u32>, 21>"));
    assert!(decoded.entries[2].wgsl.contains("array<vec4<u32>, 2>"));
    assert!(decoded.entries[2].wgsl.contains("array<vec4<u32>, 6>"));
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    // Verify per-entry binding metadata in summary structs and JSON.
    assert_eq!(
        result.summary.entries[0].bindings[0].min_binding_size_bytes,
        Some(48)
    );
    assert_eq!(
        result.summary.entries[0].bindings[0].highest_vec4_offset,
        Some(2)
    );
    assert_eq!(
        result.summary.entries[1].bindings[0].min_binding_size_bytes,
        Some(336)
    );
    assert_eq!(
        result.summary.entries[1].bindings[0].highest_vec4_offset,
        Some(20)
    );
    assert_eq!(result.summary.entries[2].bindings.len(), 2);
    assert_eq!(
        result.summary.entries[2].bindings[0].min_binding_size_bytes,
        Some(32)
    );
    assert_eq!(
        result.summary.entries[2].bindings[0].highest_vec4_offset,
        Some(1)
    );
    assert_eq!(
        result.summary.entries[2].bindings[1].min_binding_size_bytes,
        Some(96)
    );
    assert_eq!(
        result.summary.entries[2].bindings[1].highest_vec4_offset,
        Some(5)
    );

    let json = result.summary.to_json();
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 48, \"highest_vec4_offset\": 2, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 336, \"highest_vec4_offset\": 20, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 0, \"kind\": \"uniform\", \"name\": \"cb0\", \"min_binding_size_bytes\": 32, \"highest_vec4_offset\": 1, \"unresolved_reason\": \"system_or_unmapped_sgpr\"}"
        ),
        "JSON:\n{json}"
    );
    assert!(
        json.contains(
            "{\"group\": 0, \"binding\": 16, \"kind\": \"uniform\", \"name\": \"cb1\", \"min_binding_size_bytes\": 96, \"highest_vec4_offset\": 5, \"unresolved_reason\": \"descriptor_loaded_from_cbv_or_buffer\"}"
        ),
        "JSON:\n{json}"
    );
}

#[test]
fn pack_rdna2_blobs_packs_mixed_vs_fs_and_compute_storage_lds_shader_into_wgpk() {
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();

    // Full compute shader using storage buffer load/store, LDS + s_barrier, and image_store:
    let mut cs_words = Vec::new();
    cs_words.push(enc_vop2(0x18, 3, 128 + 2, 0)); // v_lshlrev_b32 v3, 2, v0
    // buffer_load_dword v4, v3, s[4:7], 0 offen (srsrc=1 -> read-only-storage)
    cs_words.extend_from_slice(&[
        (0b111000u32 << 26) | (0x0Cu32 << 18) | (1 << 12),
        (128u32 << 24) | (1u32 << 16) | (4u32 << 8) | 3,
    ]);
    // ds_write_b32 v0, v3, v4
    cs_words.extend_from_slice(&[(0b110110u32 << 26) | (0x0Du32 << 18), (4u32 << 8) | 3]);
    cs_words.push(enc_sopp(0x0A, 0)); // s_barrier
    // ds_read_b32 v5, v3, v0
    cs_words.extend_from_slice(&[(0b110110u32 << 26) | (0x36u32 << 18), (5u32 << 24) | 3]);
    // buffer_store_dword v5, v3, s[8:11], 0 offen (srsrc=2 -> storage)
    cs_words.extend_from_slice(&[
        (0b111000u32 << 26) | (0x1Cu32 << 18) | (1 << 12),
        (128u32 << 24) | (2u32 << 16) | (5u32 << 8) | 3,
    ]);
    // image_store v[5:8], v[0:1], s[12:19] dmask:0xf dim:1 (srsrc=3 -> storage-texture)
    cs_words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 5, 3, 0));
    cs_words.push(enc_sopp(0x01, 0)); // s_endpgm
    let cs_bytes = words_to_bytes(&cs_words);

    let blobs = vec![
        Rdna2BlobInput::new("vs_0000000000000301.rdna2", vs_bytes),
        Rdna2BlobInput::new("ps_0000000000000302.rdna2", ps_bytes),
        Rdna2BlobInput::new("cs_0000000000000303.rdna2", cs_bytes),
    ];

    let result = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default())
        .expect("mixed vs+fs+cs WGPK pack should succeed");
    assert_eq!(result.summary.total_blobs, 3);
    assert_eq!(result.summary.translated_ok, 3);
    assert_eq!(result.summary.skipped_or_failed, 0);
    assert_eq!(result.summary.vertex_count, 1);
    assert_eq!(result.summary.pixel_count, 1);
    assert_eq!(result.summary.compute_count, 1);

    let decoded = read_pack(&result.pack_bytes).expect("WGPK round-trip should succeed");
    assert_eq!(decoded.entries.len(), 3);
    assert_eq!(decoded.entries[0].stage, ShaderStage::Vertex);
    assert_eq!(decoded.entries[1].stage, ShaderStage::Fragment);
    assert_eq!(decoded.entries[2].stage, ShaderStage::Compute);
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    let cs_entry = &decoded.entries[2];
    assert!(cs_entry.wgsl.contains("fn cs_main("));
    assert!(
        cs_entry
            .wgsl
            .contains("var<workgroup> lds: array<u32, 4096>;")
    );
    assert!(cs_entry.wgsl.contains("workgroupBarrier();"));
    assert!(cs_entry.wgsl.contains("textureStore("));
    assert!(!cs_entry.wgsl.contains("enable f16"));

    let cs_summary = &result.summary.entries[2];
    assert_eq!(cs_summary.entry_point, "cs_main");
    assert_eq!(cs_summary.unsupported_op_count, 0);
    assert_eq!(cs_summary.bindings.len(), 3);
    assert_eq!(cs_summary.bindings[0].kind, "read-only-storage");
    assert_eq!(cs_summary.bindings[1].kind, "storage");
    assert_eq!(cs_summary.bindings[2].kind, "storage-texture");

    let json = result.summary.to_json();
    assert!(
        json.contains("\"kind\": \"read-only-storage\""),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"kind\": \"storage\""), "JSON:\n{json}");
    assert!(
        json.contains("\"kind\": \"storage-texture\""),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"vertex_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"fragment_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"compute_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"failed\": 0"), "JSON:\n{json}");
    assert!(json.contains("\"naga_validated\": true"), "JSON:\n{json}");
}

#[test]
fn parse_pipeline_dump_manifest_parses_stages_and_rejects_malformed_inputs() {
    let valid_json = r#"{
        "schema": "playgta6-pipeline-dump",
        "schema_version": 1,
        "native_stages": [
            {
                "code_identity": "0x0123456789abcdef",
                "identity": "0xfedcba9876543210",
                "stage": "vertex",
                "layout": "A",
                "code_bytes": 64,
                "metadata_bytes": 128,
                "code_file": "native/0x0123456789abcdef.bin",
                "metadata_file": "native/0x0123456789abcdef.meta"
            },
            {
                "code_identity": "0x1111222233334444",
                "stage": "pixel",
                "code_file": "native/0x1111222233334444.bin"
            },
            {
                "code_identity": "0x5555666677778888",
                "stage": "compute",
                "code_file": "native/0x5555666677778888.bin"
            }
        ],
        "dxil": [{"identity": "0x0000000000000001", "hash_digest": "", "kind": -1, "bytes": 0, "file": "dxil/0x0000000000000001.dxbc"}],
        "root_signatures": [],
        "pipelines": [{"index": 0, "vs": null, "ps": null, "depth_bias": -1, "slope": 1.25e-2, "rect_list": false}]
    }"#;

    let parsed =
        parse_pipeline_dump_manifest(valid_json).expect("valid manifest should parse cleanly");
    assert_eq!(parsed.schema, PIPELINE_DUMP_SCHEMA);
    assert_eq!(parsed.schema_version, 1);
    assert_eq!(parsed.native_stages.len(), 3);
    assert_eq!(parsed.native_stages[0].code_identity, 0x0123_4567_89ab_cdef);
    assert_eq!(
        parsed.native_stages[0].identity,
        Some(0xfedc_ba98_7654_3210)
    );
    assert_eq!(parsed.native_stages[0].stage, ShaderStage::Vertex);
    assert_eq!(
        parsed.native_stages[0].code_file,
        "native/0x0123456789abcdef.bin"
    );
    assert_eq!(parsed.native_stages[0].code_bytes, Some(64));
    assert_eq!(parsed.native_stages[1].stage, ShaderStage::Fragment);
    assert_eq!(parsed.native_stages[2].stage, ShaderStage::Compute);

    // Reject wrong schema, unsupported version, unknown stage, bad hex, path traversal, and invalid JSON.
    assert!(parse_pipeline_dump_manifest(r#"{"schema":"other","native_stages":[]}"#).is_err());
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","schema_version":2,"native_stages":[]}"#
        )
        .is_err()
    );
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","native_stages":[{"code_identity":"0x10","stage":"geometry","code_file":"native/a.bin"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","native_stages":[{"code_identity":"not_hex","stage":"vertex","code_file":"native/a.bin"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","native_stages":[{"code_identity":"0x10","stage":"vertex","code_file":"../secret.bin"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","native_stages":[{"code_identity":"0x10","stage":"vertex","code_file":"/etc/passwd"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_pipeline_dump_manifest(
            r#"{"schema":"playgta6-pipeline-dump","native_stages":[{"code_identity":"0x10","stage":"vertex","code_file":"C:\\Windows\\win.ini"}]}"#
        )
        .is_err()
    );
    assert!(parse_pipeline_dump_manifest("{truncated").is_err());
    // Deeply nested JSON must return a clean error rather than overflowing the stack.
    let deep = format!("{}{}", "[".repeat(128), "]".repeat(128));
    assert!(parse_pipeline_dump_manifest(&deep).is_err());

    // Stage aliases (`vs`, `ps`, `fs`, `cs`, `mesh`, `ms`, `mesh_shader`, `mesh-shader`,
    // `meshshader`) and `pipelines[].ms` / `pipelines[].mesh` must parse cleanly.
    let alias_json = r#"{
        "schema": "playgta6-pipeline-dump",
        "schema_version": 1,
        "native_stages": [
            {"code_identity": "0x1", "stage": "vs", "code_file": "native/1.bin"},
            {"code_identity": "0x2", "stage": "ps", "code_file": "native/2.bin"},
            {"code_identity": "0x3", "stage": "fs", "code_file": "native/3.bin"},
            {"code_identity": "0x4", "stage": "cs", "code_file": "native/4.bin"},
            {"code_identity": "0x5", "stage": "ms", "code_file": "native/5.bin"},
            {"code_identity": "0x6", "stage": "mesh_shader", "code_file": "native/6.bin"},
            {"code_identity": "0x7", "stage": "mesh-shader", "code_file": "native/7.bin"},
            {"code_identity": "0x8", "stage": "meshshader", "code_file": "native/8.bin"}
        ],
        "pipelines": [
            {"ms": {"native_code_identity": "0x5"}, "ps": {"native_code_identity": "0x2"}},
            {"mesh": {"native_code_identity": "0x6"}}
        ]
    }"#;
    let alias_parsed =
        parse_pipeline_dump_manifest(alias_json).expect("manifest aliases must parse");
    assert_eq!(alias_parsed.native_stages.len(), 8);
    assert_eq!(alias_parsed.native_stages[0].stage, ShaderStage::Vertex);
    assert!(!alias_parsed.native_stages[0].is_mesh);
    assert_eq!(alias_parsed.native_stages[1].stage, ShaderStage::Fragment);
    assert_eq!(alias_parsed.native_stages[2].stage, ShaderStage::Fragment);
    assert_eq!(alias_parsed.native_stages[3].stage, ShaderStage::Compute);
    assert!(!alias_parsed.native_stages[3].is_mesh);
    for idx in 4..8 {
        assert_eq!(alias_parsed.native_stages[idx].stage, ShaderStage::Compute);
        assert!(alias_parsed.native_stages[idx].is_mesh);
    }
    assert_eq!(alias_parsed.pipelines.len(), 2);
    assert_eq!(
        alias_parsed.pipelines[0]
            .ms
            .and_then(|s| s.native_code_identity),
        Some(0x5)
    );
    assert_eq!(
        alias_parsed.pipelines[1]
            .ms
            .and_then(|s| s.native_code_identity),
        Some(0x6)
    );
}

#[test]
fn pack_rdna2_manifest_packs_vs_ps_cs_verifies_fnv1a_deduplicates_and_passes_naga() {
    let root = make_temp_dir("playgta6_rdna2_pack_manifest");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    // 1) Synthetic VS (fullscreen triangle)
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let vs_hash = fnv1a_64(&vs_bytes);
    let vs_id = format_shader_hash(vs_hash);

    // 2) Synthetic PS reading cb0[0..2] (48 B tight CBV) + exp mrt0 -> exercises min_binding_size_bytes
    let mut ps_words = Vec::new();
    ps_words.extend_from_slice(&enc_smem(0x0A, 4, 0, 0x7D, 0x00, false, false));
    ps_words.extend_from_slice(&enc_smem(0x08, 8, 0, 0x7D, 0x2C, false, false));
    ps_words.push(enc_vop1(0x01, 0, 4));
    ps_words.push(enc_vop1(0x01, 1, 8));
    ps_words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [0, 1, 0, 1]));
    ps_words.push(enc_sopp(0x01, 0));
    let ps_bytes = words_to_bytes(&ps_words);
    let ps_hash = fnv1a_64(&ps_bytes);
    let ps_id = format_shader_hash(ps_hash);

    // 3) Synthetic Compute shader (s_barrier + s_endpgm)
    let cs_bytes = build_minimal_compute_rdna2();
    let cs_hash = fnv1a_64(&cs_bytes);
    let cs_id = format_shader_hash(cs_hash);

    // 4) Ambiguous bare shader (no EXP / no VINTRP / no s_barrier) declared explicitly as "vertex"
    //    in manifest.json -> proves explicit stage propagation with zero stage-inference errors!
    let bare_vs_bytes = words_to_bytes(&[
        enc_vop1(0x01, 0, 242), // v_mov_b32 v0, 1.0
        enc_sopp(0x01, 0),      // s_endpgm
    ]);
    let bare_vs_hash = fnv1a_64(&bare_vs_bytes);
    let bare_vs_id = format_shader_hash(bare_vs_hash);

    fs::write(native_dir.join(format!("{vs_id}.bin")), &vs_bytes).unwrap();
    fs::write(native_dir.join(format!("{ps_id}.bin")), &ps_bytes).unwrap();
    fs::write(native_dir.join(format!("{cs_id}.bin")), &cs_bytes).unwrap();
    fs::write(native_dir.join(format!("{bare_vs_id}.bin")), &bare_vs_bytes).unwrap();

    // Include a duplicate `code_identity` entry for `vs_id` (different `identity` & `.meta` file,
    // matching `PipelineDump::native_stage` when two metadata variants share one code blob).
    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{ps_id}", "identity": "0xaaaaaaaaaaaaaaaa", "stage": "pixel", "layout": "A", "code_bytes": {}, "metadata_bytes": 0, "code_file": "native/{ps_id}.bin", "metadata_file": "native/{ps_id}.meta"}},
    {{"code_identity": "{vs_id}", "identity": "0xbbbbbbbbbbbbbbbb", "stage": "vertex", "layout": "A", "code_bytes": {}, "metadata_bytes": 0, "code_file": "native/{vs_id}.bin", "metadata_file": "native/{vs_id}.meta"}},
    {{"code_identity": "{vs_id}", "identity": "0xcccccccccccccccc", "stage": "vertex", "layout": "B", "code_bytes": {}, "metadata_bytes": 0, "code_file": "native/{vs_id}.bin", "metadata_file": "native/{vs_id}-0xcccccccccccccccc.meta"}},
    {{"code_identity": "{cs_id}", "identity": "0xdddddddddddddddd", "stage": "compute", "layout": "A", "code_bytes": {}, "metadata_bytes": 0, "code_file": "native/{cs_id}.bin", "metadata_file": "native/{cs_id}.meta"}},
    {{"code_identity": "{bare_vs_id}", "identity": "0xeeeeeeeeeeeeeeee", "stage": "vertex", "layout": "A", "code_bytes": {}, "metadata_bytes": 0, "code_file": "native/{bare_vs_id}.bin", "metadata_file": "native/{bare_vs_id}.meta"}}
  ],
  "dxil": [],
  "root_signatures": [],
  "pipelines": []
}}"#,
        ps_bytes.len(),
        vs_bytes.len(),
        vs_bytes.len(),
        cs_bytes.len(),
        bare_vs_bytes.len()
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, &manifest_json).unwrap();

    let result = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("pack_rdna2_manifest should succeed");

    assert_eq!(result.summary.total_blobs, 4);
    assert_eq!(result.summary.translated_ok, 4);
    assert_eq!(result.summary.skipped_or_failed, 0);
    assert_eq!(result.summary.failed, 0);
    assert_eq!(result.summary.manifest_duplicates_skipped, 1);
    assert_eq!(result.summary.vertex_packed, 2);
    assert_eq!(result.summary.fragment_packed, 1);
    assert_eq!(result.summary.compute_packed, 1);
    assert_eq!(result.summary.vertex_count, 2);
    assert_eq!(result.summary.pixel_count, 1);
    assert_eq!(result.summary.compute_count, 1);
    assert!(result.summary.failures.is_empty());

    let decoded = read_pack(&result.pack_bytes).expect("WGPK pack must decode cleanly");
    assert_eq!(decoded.version, PACK_VERSION);
    assert_eq!(decoded.entries.len(), 4);
    for entry in &decoded.entries {
        assert_naga_wgsl_valid(&entry.wgsl);
    }

    let vs_packed = decoded.entries.iter().find(|e| e.hash == vs_hash).unwrap();
    assert_eq!(vs_packed.stage, ShaderStage::Vertex);
    assert!(vs_packed.wgsl.contains("fn vs_main("));

    let bare_vs_packed = decoded
        .entries
        .iter()
        .find(|e| e.hash == bare_vs_hash)
        .unwrap();
    assert_eq!(bare_vs_packed.stage, ShaderStage::Vertex);
    assert!(bare_vs_packed.wgsl.contains("fn vs_main("));

    let ps_packed = decoded.entries.iter().find(|e| e.hash == ps_hash).unwrap();
    assert_eq!(ps_packed.stage, ShaderStage::Fragment);
    assert!(ps_packed.wgsl.contains("fn fs_main("));

    let cs_packed = decoded.entries.iter().find(|e| e.hash == cs_hash).unwrap();
    assert_eq!(cs_packed.stage, ShaderStage::Compute);
    assert!(cs_packed.wgsl.contains("fn cs_main("));

    let json = result.summary.to_json();
    let root_str = root.to_string_lossy().replace('\\', "/");
    assert!(json.contains("\"vertex_packed\": 2"), "JSON:\n{json}");
    assert!(json.contains("\"fragment_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"compute_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"failed\": 0"), "JSON:\n{json}");
    assert!(
        json.contains("\"manifest_duplicates_skipped\": 1"),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"naga_validated\": true"), "JSON:\n{json}");
    assert!(
        json.contains("\"entry_point\": \"vs_main\""),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"entry_point\": \"fs_main\""),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"entry_point\": \"cs_main\""),
        "JSON:\n{json}"
    );
    assert!(
        json.contains("\"min_binding_size_bytes\": 48"),
        "JSON:\n{json}"
    );
    assert!(json.contains("\"failures\": []"), "JSON:\n{json}");
    assert!(!json.contains(&root_str), "JSON must not leak host path");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_manifest_strict_fails_on_bad_entries_and_best_effort_skips_cleanly() {
    let root = make_temp_dir("playgta6_rdna2_manifest_best_effort");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let vs_hash = fnv1a_64(&vs_bytes);
    let vs_id = format_shader_hash(vs_hash);
    fs::write(native_dir.join(format!("{vs_id}.bin")), &vs_bytes).unwrap();

    // Corrupt/tampered blob whose actual FNV-1a does NOT match declared code_identity.
    let bad_hash_id = "0xdeadbeef00000001";
    fs::write(
        native_dir.join(format!("{bad_hash_id}.bin")),
        build_minimal_compute_rdna2(),
    )
    .unwrap();

    // Truncated 2-byte blob whose FNV-1a matches its declared code_identity, but fails MIN_RDNA2_BLOB_BYTES.
    let short_bytes = [0x01u8, 0x02u8];
    let short_hash = fnv1a_64(&short_bytes);
    let short_id = format_shader_hash(short_hash);
    fs::write(native_dir.join(format!("{short_id}.bin")), short_bytes).unwrap();

    // Missing file entry.
    let missing_id = "0xdeadbeef00000002";

    // 1) Hash mismatch manifest -> strict returns HashMismatch, best-effort skips & reports.
    let mismatch_manifest = root.join("mismatch_manifest.json");
    fs::write(
        &mismatch_manifest,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_id}", "stage": "vertex", "code_file": "native/{vs_id}.bin"}},
    {{"code_identity": "{bad_hash_id}", "stage": "compute", "code_file": "native/{bad_hash_id}.bin"}}
  ]
}}"#
        ),
    )
    .unwrap();

    let strict_err = pack_rdna2_manifest(&mismatch_manifest, &Rdna2PackOptions::default())
        .expect_err("strict manifest mode must fail on FNV-1a hash mismatch");
    assert!(matches!(
        strict_err,
        Rdna2PackError::HashMismatch {
            expected: 0xdead_beef_0000_0001,
            stage: ShaderStage::Compute,
            ..
        }
    ));

    // 2) Mixed manifest with 1 good VS + 3 bad entries (hash mismatch, truncated, missing).
    let mixed_manifest = root.join("mixed_manifest.json");
    fs::write(
        &mixed_manifest,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_id}", "stage": "vertex", "code_file": "native/{vs_id}.bin"}},
    {{"code_identity": "{bad_hash_id}", "stage": "compute", "code_file": "native/{bad_hash_id}.bin"}},
    {{"code_identity": "{short_id}", "stage": "pixel", "code_file": "native/{short_id}.bin"}},
    {{"code_identity": "{missing_id}", "stage": "pixel", "code_file": "native/{missing_id}.bin"}}
  ]
}}"#
        ),
    )
    .unwrap();

    let best_effort_opts = Rdna2PackOptions {
        best_effort: true,
        ..Rdna2PackOptions::default()
    };
    let res = pack_rdna2_manifest(&mixed_manifest, &best_effort_opts)
        .expect("--best-effort manifest mode should pack valid shaders and skip bad ones");

    assert_eq!(res.summary.total_blobs, 4);
    assert_eq!(res.summary.translated_ok, 1);
    assert_eq!(res.summary.vertex_packed, 1);
    assert_eq!(res.summary.fragment_packed, 0);
    assert_eq!(res.summary.compute_packed, 0);
    assert_eq!(res.summary.failed, 3);
    assert_eq!(res.summary.skipped_or_failed, 3);
    assert_eq!(res.summary.failures.len(), 3);

    let decoded = read_pack(&res.pack_bytes).unwrap();
    assert_eq!(decoded.entries.len(), 1);
    assert_eq!(decoded.entries[0].hash, vs_hash);
    assert_naga_wgsl_valid(&decoded.entries[0].wgsl);

    let json = res.summary.to_json();
    let text = res.summary.to_text();
    let root_str = root.to_string_lossy().replace('\\', "/");
    assert!(json.contains("\"vertex_packed\": 1"), "JSON:\n{json}");
    assert!(json.contains("\"failed\": 3"), "JSON:\n{json}");
    assert!(json.contains("\"failures\": ["), "JSON:\n{json}");
    assert!(json.contains("FNV-1a 64 hash mismatch"), "JSON:\n{json}");
    assert!(!json.contains(&root_str), "JSON must never leak host path");
    assert!(!text.contains(&root_str), "text must never leak host path");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_rdna2_sources_combines_manifest_and_directory_with_manifest_precedence() {
    let root = make_temp_dir("playgta6_rdna2_sources_combined");
    let dump_dir = root.join("dump");
    let native_dir = dump_dir.join("native");
    let extra_dir = root.join("extra");
    fs::create_dir_all(&native_dir).unwrap();
    fs::create_dir_all(&extra_dir).unwrap();

    // Bare shader with no EXP/barrier: manifest explicitly labels it Vertex, while directory
    // scan without hints would infer Compute. Manifest MUST take precedence!
    let shared_bytes = words_to_bytes(&[enc_vop1(0x01, 0, 242), enc_sopp(0x01, 0)]);
    let shared_hash = fnv1a_64(&shared_bytes);
    let shared_id = format_shader_hash(shared_hash);
    fs::write(native_dir.join(format!("{shared_id}.bin")), &shared_bytes).unwrap();
    fs::write(extra_dir.join(format!("{shared_id}.bin")), &shared_bytes).unwrap();

    // Extra PS only in positional directory
    let ps_bytes = build_textured_splash_ps_rdna2();
    let ps_hash = fnv1a_64(&ps_bytes);
    fs::write(extra_dir.join("splash_ps.bin"), &ps_bytes).unwrap();

    let manifest_path = dump_dir.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{shared_id}", "stage": "vertex", "code_file": "native/{shared_id}.bin"}}
  ]
}}"#
        ),
    )
    .unwrap();

    let res = pack_rdna2_sources(
        Some(&extra_dir),
        Some(&manifest_path),
        &Rdna2PackOptions::default(),
    )
    .expect("combined manifest + directory pack should succeed");

    assert_eq!(res.summary.translated_ok, 2);
    assert_eq!(res.summary.vertex_packed, 1);
    assert_eq!(res.summary.fragment_packed, 1);
    assert_eq!(res.summary.compute_packed, 0);
    assert_eq!(res.summary.failed, 0);
    assert_eq!(res.summary.skipped_or_failed, 1); // duplicate hash from extra_dir skipped

    let decoded = read_pack(&res.pack_bytes).unwrap();
    let shared_entry = decoded
        .entries
        .iter()
        .find(|e| e.hash == shared_hash)
        .unwrap();
    assert_eq!(shared_entry.stage, ShaderStage::Vertex);
    assert!(shared_entry.wgsl.contains("fn vs_main("));
    let ps_entry = decoded.entries.iter().find(|e| e.hash == ps_hash).unwrap();
    assert_eq!(ps_entry.stage, ShaderStage::Fragment);
    assert!(ps_entry.wgsl.contains("fn fs_main("));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn pack_summary_json_emits_unresolved_reason_only_for_sourceless_bindings() {
    // Resolved CBV loaded from descriptor table in s8 (offset 0) + unresolved texture on unwritten s[16:23] + sampler on s[4:7].
    // s_load_dwordx4 s[12:15], s[8:9], 0x0   (sbase_pair = 4 -> s[8:9], op=0x02)
    // s_buffer_load_dwordx4 s[24:27], s[12:15], 0x0 (sbase_pair = 6 -> s[12:15], op=0x0A)
    // v_interp_p1_f32 v2, v0, attr0.x; v_interp_p2_f32 v2, v1, attr0.x
    // v_interp_p1_f32 v3, v0, attr0.y; v_interp_p2_f32 v3, v1, attr0.y
    // image_sample v[4:7], v[2:3], s[16:23], s[4:7] dmask:0xf dim:1 (srsrc=4, ssamp=1)
    // exp mrt0 v4, v5, v6, v7 done vm
    // s_endpgm
    let mut words = Vec::new();
    words.extend_from_slice(&enc_smem(0x02, 12, 4, 0x7D, 0x00, false, false));
    words.extend_from_slice(&enc_smem(0x0A, 24, 6, 0x7D, 0x00, false, false));
    words.push(enc_vintrp(0, 2, 0, 0, 0));
    words.push(enc_vintrp(1, 2, 0, 0, 1));
    words.push(enc_vintrp(0, 3, 0, 1, 0));
    words.push(enc_vintrp(1, 3, 0, 1, 1));
    words.extend_from_slice(&enc_mimg(0x20, 0xF, 1, 2, 4, 4, 1));
    words.push(enc_vop2(0x03, 4, 24, 4)); // v_add_f32 v4, s24, v4 so cb0 stays live
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [4, 5, 6, 7]));
    words.push(enc_sopp(0x01, 0));

    let blobs = vec![Rdna2BlobInput::new(
        "ps_0000000000000901.rdna2",
        words_to_bytes(&words),
    )];
    let result = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default())
        .expect("pack_rdna2_blobs should succeed");
    let entry = &result.summary.entries[0];
    let cb0 = entry
        .bindings
        .iter()
        .find(|b| b.kind == "uniform")
        .expect("resolved cb0 binding");
    assert!(cb0.source.is_some(), "cb0 should have resolved table source");
    assert!(cb0.unresolved_reason.is_none());

    let tex0 = entry
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("unresolved tex0 binding");
    assert!(tex0.source.is_none());
    assert_eq!(tex0.unresolved_reason, Some("unwritten_sgpr"));

    let json = result.summary.to_json();
    let parsed = json::JsonParser::new(&json)
        .parse_root()
        .expect("pack summary JSON must parse cleanly");
    let bindings = parsed
        .get("entries")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.first())
        .and_then(|e| e.get("bindings"))
        .and_then(|v| v.as_array())
        .expect("entries[0].bindings");

    let cb0_json = bindings
        .iter()
        .find(|b| b.get("kind").and_then(|v| v.as_str()) == Some("uniform"))
        .expect("cb0 JSON entry");
    assert!(cb0_json.get("source").is_some());
    assert!(
        cb0_json.get("unresolved_reason").is_none(),
        "resolved binding must omit unresolved_reason: {json}"
    );

    let tex0_json = bindings
        .iter()
        .find(|b| b.get("kind").and_then(|v| v.as_str()) == Some("texture_2d"))
        .expect("tex0 JSON entry");
    assert!(tex0_json.get("source").is_none());
    assert_eq!(
        tex0_json.get("unresolved_reason").and_then(|v| v.as_str()),
        Some("unwritten_sgpr")
    );
}

#[test]
fn pack_summary_json_emits_ro_pack_and_st_spill_and_round_trips_sidecar() {
    use crate::binding_pack::BindingPackStats;
    use crate::rdna2_to_wgsl::{
        WGPU_STORAGE_FORMAT_RGBA8_UNORM, WgslBindingInfo, WgslBindingSource,
    };
    use crate::reflect::{
        RO_PACK_BIND_GROUP, RO_PACK_BINDING, RoPackEntry, ST_SPILL_BIND_GROUP, ST_SPILL_BINDING,
        SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions, StSpillEntry,
        StageReflectionSidecar, StageRoPack, StageStSpill,
    };

    let ro_pack = StageRoPack {
        group: RO_PACK_BIND_GROUP,
        binding: RO_PACK_BINDING,
        direct: Vec::new(),
        entries: vec![
            RoPackEntry {
                slot: 0,
                kind: SidecarBindingKind::Uniform,
                min_binding_size_bytes: 64,
                source: SidecarBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                },
            },
            RoPackEntry {
                slot: 1,
                kind: SidecarBindingKind::ReadOnlyStorage,
                min_binding_size_bytes: 0,
                source: SidecarBindingSource::RootDescriptor {
                    user_sgpr: 6,
                    table_byte_offset: Some(32),
                },
            },
        ],
    };
    let st_spill = StageStSpill {
        group: ST_SPILL_BIND_GROUP,
        binding: ST_SPILL_BINDING,
        entries: vec![
            StSpillEntry {
                slot: 0,
                view_dimension: "2d",
                storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                source: Some(SidecarBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 256,
                }),
            },
            StSpillEntry {
                slot: 1,
                view_dimension: "3d",
                storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                source: Some(SidecarBindingSource::RootDescriptor {
                    user_sgpr: 8,
                    table_byte_offset: None,
                }),
            },
        ],
    };

    let summary = Rdna2PackSummary {
        pack_version: 1,
        total_blobs: 3,
        translated_ok: 3,
        vertex_count: 1,
        pixel_count: 1,
        compute_count: 1,
        vertex_packed: 1,
        fragment_packed: 1,
        compute_packed: 1,
        entries: vec![
            Rdna2PackEntrySummary {
                hash_fnv1a64: 0x1111_2222_3333_4444,
                stage: ShaderStage::Compute,
                entry_point: "cs_main".to_string(),
                naga_validated: true,
                translated_op_count: 12,
                unsupported_op_count: 0,
                wgsl_byte_len: 512,
                vertex_input_mode: "none".to_string(),
                bindings: vec![
                    WgslBindingInfo {
                        group: RO_PACK_BIND_GROUP,
                        binding: RO_PACK_BINDING,
                        kind: "read-only-storage",
                        name: "pg6_ro_pack".to_string(),
                        view_dimension: None,
                        storage_format: None,
                        min_binding_size_bytes: None,
                        highest_vec4_offset: None,
                        source: Some(WgslBindingSource::RoPack),
                        unresolved_reason: None,
                        sample_type: None,
                    },
                    WgslBindingInfo {
                        group: ST_SPILL_BIND_GROUP,
                        binding: ST_SPILL_BINDING,
                        kind: "storage",
                        name: "pg6_st_spill".to_string(),
                        view_dimension: None,
                        storage_format: None,
                        min_binding_size_bytes: None,
                        highest_vec4_offset: None,
                        source: Some(WgslBindingSource::StSpill),
                        unresolved_reason: None,
                        sample_type: None,
                    },
                ],
                vertex_inputs: Vec::new(),
                vs_outputs: Vec::new(),
                ps_inputs: Vec::new(),
                mesh_output: None,
                rt_arena: false,
                address_sources: Vec::new(),
                ro_pack: Some(ro_pack.clone()),
                st_spill: Some(st_spill.clone()),
                sbuf_strides: None,
            dyn_heap: None,
                rt_prelude_version: None,
                bvh_ops: 0,
                raw_address: false,
                atomic64: false,
                rect_list_expanded: false,
                binding_pack: BindingPackStats::default(),
                barriers_split: 0,
                barriers_dropped: 0,
            },
            Rdna2PackEntrySummary {
                hash_fnv1a64: 0x2222_3333_4444_5555,
                stage: ShaderStage::Vertex,
                entry_point: "vs_main".to_string(),
                naga_validated: true,
                translated_op_count: 4,
                unsupported_op_count: 0,
                wgsl_byte_len: 128,
                vertex_input_mode: "procedural".to_string(),
                bindings: Vec::new(),
                vertex_inputs: Vec::new(),
                vs_outputs: Vec::new(),
                ps_inputs: Vec::new(),
                mesh_output: None,
                rt_arena: false,
                address_sources: Vec::new(),
                ro_pack: None,
                st_spill: None,
                sbuf_strides: None,
            dyn_heap: None,
                rt_prelude_version: None,
                bvh_ops: 0,
                raw_address: false,
                atomic64: false,
                rect_list_expanded: true,
                binding_pack: BindingPackStats::default(),
                barriers_split: 0,
                barriers_dropped: 0,
            },
            Rdna2PackEntrySummary {
                hash_fnv1a64: 0x3333_4444_5555_6666,
                stage: ShaderStage::Fragment,
                entry_point: "fs_main".to_string(),
                naga_validated: true,
                translated_op_count: 3,
                unsupported_op_count: 0,
                wgsl_byte_len: 96,
                vertex_input_mode: "none".to_string(),
                bindings: Vec::new(),
                vertex_inputs: Vec::new(),
                vs_outputs: Vec::new(),
                ps_inputs: Vec::new(),
                mesh_output: None,
                rt_arena: false,
                address_sources: Vec::new(),
                ro_pack: Some(StageRoPack {
                    group: RO_PACK_BIND_GROUP,
                    binding: RO_PACK_BINDING,
                    direct: Vec::new(),
                    entries: Vec::new(),
                }),
                st_spill: Some(StageStSpill {
                    group: ST_SPILL_BIND_GROUP,
                    binding: ST_SPILL_BINDING,
                    entries: Vec::new(),
                }),
                sbuf_strides: None,
            dyn_heap: None,
                rt_prelude_version: None,
                bvh_ops: 0,
                raw_address: false,
                atomic64: false,
                rect_list_expanded: false,
                binding_pack: BindingPackStats::default(),
                barriers_split: 0,
                barriers_dropped: 0,
            },
        ],
        ..Rdna2PackSummary::default()
    };

    let pack_json = summary.to_json();
    let parsed_pack = json::JsonParser::new(&pack_json)
        .parse_root()
        .expect("pack summary JSON with ro_pack and st_spill must parse cleanly");
    let entries = parsed_pack
        .get("entries")
        .and_then(|v| v.as_array())
        .expect("entries array");
    assert_eq!(entries.len(), 3);

    // Entry 0: both ro_pack and st_spill emitted with exact fields.
    let e0 = &entries[0];
    let rp_json = e0.get("ro_pack").expect("entries[0].ro_pack must be emitted");
    assert_eq!(rp_json.get("group").and_then(|v| v.as_u64()), Some(3));
    assert_eq!(rp_json.get("binding").and_then(|v| v.as_u64()), Some(5));
    let rp_entries = rp_json
        .get("entries")
        .and_then(|v| v.as_array())
        .expect("ro_pack.entries");
    assert_eq!(rp_entries.len(), 2);
    assert_eq!(rp_entries[0].get("slot").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(
        rp_entries[0].get("kind").and_then(|v| v.as_str()),
        Some("uniform")
    );
    assert_eq!(
        rp_entries[0]
            .get("min_binding_size_bytes")
            .and_then(|v| v.as_u64()),
        Some(64)
    );
    let rp0_src = rp_entries[0].get("source").expect("ro_pack[0].source");
    assert_eq!(rp0_src.get("user_sgpr").and_then(|v| v.as_u64()), Some(4));
    assert_eq!(
        rp0_src.get("table_byte_offset").and_then(|v| v.as_u64()),
        Some(0)
    );
    assert_eq!(rp_entries[1].get("slot").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(
        rp_entries[1].get("kind").and_then(|v| v.as_str()),
        Some("read_only_storage")
    );
    assert_eq!(
        rp_entries[1]
            .get("min_binding_size_bytes")
            .and_then(|v| v.as_u64()),
        Some(0)
    );
    let rp1_src = rp_entries[1].get("source").expect("ro_pack[1].source");
    assert_eq!(rp1_src.get("user_sgpr").and_then(|v| v.as_u64()), Some(6));
    assert_eq!(
        rp1_src.get("root_descriptor"),
        Some(&json::JsonValue::Bool(true))
    );
    assert_eq!(
        rp1_src.get("table_byte_offset").and_then(|v| v.as_u64()),
        Some(32)
    );

    let sp_json = e0
        .get("st_spill")
        .expect("entries[0].st_spill must be emitted");
    assert_eq!(sp_json.get("group").and_then(|v| v.as_u64()), Some(3));
    assert_eq!(sp_json.get("binding").and_then(|v| v.as_u64()), Some(6));
    let sp_entries = sp_json
        .get("entries")
        .and_then(|v| v.as_array())
        .expect("st_spill.entries");
    assert_eq!(sp_entries.len(), 2);
    assert_eq!(sp_entries[0].get("slot").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(
        sp_entries[0]
            .get("view_dimension")
            .and_then(|v| v.as_str()),
        Some("2d")
    );
    assert_eq!(
        sp_entries[0]
            .get("storage_format")
            .and_then(|v| v.as_u64()),
        Some(u64::from(WGPU_STORAGE_FORMAT_RGBA8_UNORM))
    );
    let sp0_src = sp_entries[0].get("source").expect("st_spill[0].source");
    assert_eq!(sp0_src.get("user_sgpr").and_then(|v| v.as_u64()), Some(4));
    assert_eq!(
        sp0_src.get("table_byte_offset").and_then(|v| v.as_u64()),
        Some(256)
    );
    assert_eq!(sp_entries[1].get("slot").and_then(|v| v.as_u64()), Some(1));
    assert_eq!(
        sp_entries[1]
            .get("view_dimension")
            .and_then(|v| v.as_str()),
        Some("3d")
    );
    assert_eq!(
        sp_entries[1]
            .get("storage_format")
            .and_then(|v| v.as_u64()),
        Some(u64::from(WGPU_STORAGE_FORMAT_RGBA8_UNORM))
    );
    let sp1_src = sp_entries[1].get("source").expect("st_spill[1].source");
    assert_eq!(sp1_src.get("user_sgpr").and_then(|v| v.as_u64()), Some(8));
    assert_eq!(
        sp1_src.get("root_descriptor"),
        Some(&json::JsonValue::Bool(true))
    );

    // Entry 1: None ro_pack / st_spill must be omitted; rect_list_expanded must stay emitted.
    let e1 = &entries[1];
    assert!(e1.get("ro_pack").is_none(), "None ro_pack must be omitted");
    assert!(
        e1.get("st_spill").is_none(),
        "None st_spill must be omitted"
    );
    assert_eq!(
        e1.get("rect_list_expanded"),
        Some(&json::JsonValue::Bool(true))
    );

    // Entry 2: empty ro_pack / st_spill entries must be omitted.
    let e2 = &entries[2];
    assert!(
        e2.get("ro_pack").is_none(),
        "empty ro_pack must be omitted"
    );
    assert!(
        e2.get("st_spill").is_none(),
        "empty st_spill must be omitted"
    );

    // Exact JSON shape parity and round-trip compatibility with StageReflectionSidecar.
    let sidecar = summary.to_stage_reflection_sidecar(&SidecarBuildOptions::default());
    assert!(
        sidecar.validate().is_empty(),
        "sidecar validation errors: {:?}",
        sidecar.validate()
    );
    let sidecar_json = sidecar.render_json();
    let reparsed = StageReflectionSidecar::parse_json(&sidecar_json)
        .expect("sidecar JSON must round-trip cleanly");
    let cs_stage = &reparsed.stages[&0x1111_2222_3333_4444];
    assert_eq!(cs_stage.ro_pack.as_ref(), Some(&ro_pack));
    assert_eq!(cs_stage.st_spill.as_ref(), Some(&st_spill));
    assert!(reparsed.stages[&0x2222_3333_4444_5555].rect_list_expanded);
    assert!(reparsed.stages[&0x3333_4444_5555_6666].ro_pack.is_none());
    assert!(reparsed.stages[&0x3333_4444_5555_6666].st_spill.is_none());

    let parsed_sidecar = json::JsonParser::new(&sidecar_json)
        .parse_root()
        .expect("sidecar JSON must parse cleanly");
    let sidecar_cs = parsed_sidecar
        .get("stages")
        .and_then(|s| s.get("0x1111222233334444"))
        .expect("sidecar stage 0x1111222233334444");
    assert_eq!(
        e0.get("ro_pack"),
        sidecar_cs.get("ro_pack"),
        "pack.json ro_pack shape must match sidecar render_json() identically"
    );
    assert_eq!(
        e0.get("st_spill"),
        sidecar_cs.get("st_spill"),
        "pack.json st_spill shape must match sidecar render_json() identically"
    );
}

#[test]
fn pack_summary_json_emits_address_sources_and_round_trips_sidecar() {
    use crate::reflect::{
        RtAddressSource, RtAddressSourceKind, SidecarBuildOptions, StageReflectionSidecar,
    };

    let sources = vec![
        RtAddressSource {
            kind: RtAddressSourceKind::RootConstants,
            index: 2,
            dword: 4,
            extent: 65536,
            bvh_root: false,
        },
        RtAddressSource {
            kind: RtAddressSourceKind::UserData,
            index: 8,
            dword: 0,
            extent: 4096,
            bvh_root: true,
        },
    ];
    let summary = Rdna2PackSummary {
        entries: vec![Rdna2PackEntrySummary {
            hash_fnv1a64: 0xAAAA_BBBB_CCCC_DDDD,
            stage: ShaderStage::Compute,
            entry_point: "cs_main".into(),
            naga_validated: true,
            translated_op_count: 42,
            unsupported_op_count: 0,
            wgsl_byte_len: 512,
            bindings: Vec::new(),
            vertex_input_mode: "none".into(),
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            barriers_split: 0,
            barriers_dropped: 0,
            rt_arena: true,
            address_sources: sources.clone(),
            rt_prelude_version: Some(1),
            bvh_ops: 2,
            raw_address: true,
            atomic64: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None,
            sbuf_strides: None,
            dyn_heap: None,
            binding_pack: Default::default(),
        }],
        ..Rdna2PackSummary::default()
    };

    let json_text = summary.to_json();
    assert!(
        json_text.contains("\"address_sources\""),
        "pack summary JSON must emit address_sources:\n{json_text}"
    );
    let sidecar = summary.to_stage_reflection_sidecar(&SidecarBuildOptions::default());
    assert!(
        sidecar.validate().is_empty(),
        "sidecar validation errors: {:?}",
        sidecar.validate()
    );
    let reparsed = StageReflectionSidecar::parse_json(&sidecar.render_json())
        .expect("sidecar JSON must round-trip cleanly");
    let stage = reparsed
        .stages
        .get(&0xAAAA_BBBB_CCCC_DDDD)
        .expect("RT stage must exist in sidecar");
    assert!(stage.rt_arena);
    assert_eq!(
        reparsed.address_sources.get(&0xAAAA_BBBB_CCCC_DDDD),
        Some(&sources)
    );
}

#[path = "tests_budget.rs"]
mod budget;

#[path = "tests_parallel_priority.rs"]
mod parallel_priority;

#[path = "tests_fast_pack.rs"]
mod fast_pack;

#[path = "tests_hardening.rs"]
mod hardening;

#[path = "tests_compute_registers.rs"]
mod compute_registers;
