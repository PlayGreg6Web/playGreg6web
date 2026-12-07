//! S94 — Track S10 tests:
//! 1. Priority-contiguous WGPK v1/v2 payload layout (TOC strictly sorted by ascending 64-bit hash,
//!    priority-hash payloads packed contiguously starting right at `data_start` with 0 gap bytes,
//!    followed by non-priority payloads in ascending hash order).
//! 2. Empty `priority_hashes` stays bit-for-bit identical to canonical hash order.
//! 3. `StreamingWgpkWriter::write_entry_from_trusted_utf8_reader` + unordered payload mode +
//!    duplicate hash rejection on `finish()`.
//! 4. Persistent LPT streaming pack determinism across multi-chunk jobs and strict-mode abort
//!    ordering.
//! 5. `binding_pack_cbv_fold` hoisting `arrayLength(&sbuf)` and `max(len, 1u) - 1u` once per
//!    distinct target `sbuf` at function entry, passing full Naga validation and WGSL round-trip.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fmt::Write as _;
use std::fs;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::{StageBindingLimits, compact_module_bindings};
use playgta6_shaders::convert::{ShaderStage, fnv1a_64};
use playgta6_shaders::pack::{
    PACK_ENTRY_BYTES, PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PACK_VERSION_V1, PACK_VERSION_V2,
    PackError, PackVersion, read_pack, read_pack_canonical, read_pack_toc_canonical,
};
use playgta6_shaders::rdna2_pack::{
    AutoVersionPolicy, Rdna2BlobInput, Rdna2PackError, Rdna2PackOptions, Rdna2StreamingOptions,
    StreamingWgpkWriter, pack_rdna2_blobs, pack_rdna2_blobs_streaming_to_file,
    pack_rdna2_manifest_streaming_to_file, resolve_auto_pack_layout,
};
use playgta6_shaders::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = env::temp_dir().join(format!("{prefix}_{}_{nanos}_{seq}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_vop1(op: u8, vdst: u8, src0: u16) -> u32 {
    (0b011_1111_u32 << 25)
        | (u32::from(vdst) << 17)
        | (u32::from(op) << 9)
        | u32::from(src0 & 0x1FF)
}

fn enc_exp(target: u8, en: u8, done: bool, vm: bool, vsrc: [u8; 4]) -> [u32; 2] {
    let w0 = (0b111110u32 << 26)
        | (u32::from(vm) << 12)
        | (u32::from(done) << 11)
        | (u32::from(target & 0x3F) << 4)
        | u32::from(en & 0xF);
    let w1 = u32::from(vsrc[0])
        | (u32::from(vsrc[1]) << 8)
        | (u32::from(vsrc[2]) << 16)
        | (u32::from(vsrc[3]) << 24);
    [w0, w1]
}

fn build_vs_rdna2(extra_movs: usize) -> Vec<u8> {
    let mut words = Vec::with_capacity(extra_movs + 4);
    for i in 0..extra_movs {
        // v_mov_b32 v1, <inline int>
        words.push(enc_vop1(0x01, 1, 128 + ((i % 32) as u16)));
    }
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&enc_exp(12, 0xF, true, false, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn build_ps_rdna2(extra_movs: usize) -> Vec<u8> {
    let mut words = Vec::with_capacity(extra_movs + 4);
    for i in 0..extra_movs {
        words.push(enc_vop1(0x01, 1, 128 + ((i % 32) as u16)));
    }
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&enc_exp(0, 0xF, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn build_cs_rdna2(extra_movs: usize) -> Vec<u8> {
    let mut words = Vec::with_capacity(extra_movs + 3);
    for i in 0..extra_movs {
        words.push(enc_vop1(0x01, 1, 128 + ((i % 32) as u16)));
    }
    words.push(enc_vop1(0x01, 1, 242)); // v_mov_b32 v1, 1.0
    words.push(enc_sopp(0x0A, 0)); // s_barrier
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

fn assert_wgsl_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("WGSL parse failed: {e}\n{wgsl}"));
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("Naga validation failed: {e}\n{wgsl}"));
}

#[test]
fn s94_priority_contiguous_payload_layout_v1_and_v2() {
    let root = make_temp_dir("pg6_s94_priority_layout");
    let blobs = vec![
        Rdna2BlobInput::new("vs_0000000000001000.rdna2", build_vs_rdna2(0)),
        Rdna2BlobInput::new("ps_0000000000002000.rdna2", build_ps_rdna2(2)),
        Rdna2BlobInput::new("cs_0000000000003000.rdna2", build_cs_rdna2(4)),
        Rdna2BlobInput::new("vs_0000000000004000.rdna2", build_vs_rdna2(6)),
        Rdna2BlobInput::new("ps_0000000000005000.rdna2", build_ps_rdna2(8)),
        Rdna2BlobInput::new("cs_0000000000006000.rdna2", build_cs_rdna2(10)),
    ];

    // Out-of-hash-order priority list with a duplicate hash (0x2000) and a non-existent hash (0x9999).
    let priority = vec![0x5000, 0x2000, 0x6000, 0x2000, 0x9999];
    let expected_payload_order = [0x5000u64, 0x2000, 0x6000, 0x1000, 0x3000, 0x4000];
    let expected_toc_order = [0x1000u64, 0x2000, 0x3000, 0x4000, 0x5000, 0x6000];

    for (label, version, expected_ver, entry_bytes) in [
        ("v1", PackVersion::V1, PACK_VERSION_V1, PACK_ENTRY_BYTES),
        ("v2", PackVersion::V2, PACK_VERSION_V2, PACK_ENTRY_BYTES_V2),
    ] {
        let out_path = root.join(format!("prio_{label}.wgsl.pack"));
        let opts = Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                pack_version: version,
                priority_hashes: priority.clone(),
                jobs: Some(4),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 2,
        };
        let res = pack_rdna2_blobs_streaming_to_file(&blobs, &out_path, &opts)
            .expect("priority-contiguous streaming pack must succeed");
        assert_eq!(res.summary.pack_version, expected_ver);
        assert_eq!(res.summary.translated_ok, 6);
        assert_eq!(res.summary.priority_hashes_requested, 4);
        assert_eq!(res.summary.priority_hashes_packed, 3);

        // `summary.entries` and `toc_entries` remain strictly sorted by ascending 64-bit hash.
        let summary_hashes: Vec<u64> = res.summary.entries.iter().map(|e| e.hash_fnv1a64).collect();
        assert_eq!(summary_hashes, expected_toc_order);
        let toc_hashes: Vec<u64> = res.toc_entries.iter().map(|e| e.hash).collect();
        assert_eq!(toc_hashes, expected_toc_order);

        let raw = fs::read(&out_path).unwrap();
        assert_eq!(raw.len() as u64, res.pack_bytes_u64);

        // Both `read_pack` and `read_pack_canonical` (and `read_pack_toc_canonical`) succeed!
        let decoded = read_pack(&raw).expect("read_pack must accept priority-contiguous layout");
        let decoded_canon = read_pack_canonical(&raw)
            .expect("read_pack_canonical must accept priority-contiguous layout");
        assert_eq!(decoded, decoded_canon);
        let decoded_toc = read_pack_toc_canonical(&raw, raw.len() as u64)
            .expect("read_pack_toc_canonical must accept priority-contiguous layout");
        assert_eq!(decoded_toc.version, expected_ver);

        let decoded_hashes: Vec<u64> = decoded.entries.iter().map(|e| e.hash).collect();
        assert_eq!(decoded_hashes, expected_toc_order);

        let expected_data_start = (PACK_HEADER_BYTES + 6 * entry_bytes) as u64;
        assert_eq!(decoded_toc.data_start, expected_data_start);

        // Verify payload byte offsets sit contiguously right at `data_start` in exact
        // `priority_hashes` order with 0 gap bytes, followed by non-priority hashes in ascending order.
        let by_hash: BTreeMap<u64, (u64, u32)> = decoded
            .entries
            .iter()
            .map(|e| (e.hash, (e.offset, e.length)))
            .collect();
        let mut cursor = expected_data_start;
        for &hash in &expected_payload_order {
            let (offset, length) = by_hash[&hash];
            assert_eq!(
                offset, cursor,
                "{label}: hash {hash:#x} expected contiguous offset {cursor}, got {offset}"
            );
            assert!(length > 0);
            cursor += u64::from(length);
        }
        assert_eq!(
            cursor,
            raw.len() as u64,
            "{label}: payloads must pack with zero trailing/gap bytes"
        );

        for entry in &decoded.entries {
            assert_wgsl_valid(&entry.wgsl);
        }
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn s94_empty_priority_hashes_bit_identical_to_canonical_hash_order() {
    let root = make_temp_dir("pg6_s94_empty_priority");
    let blobs = vec![
        Rdna2BlobInput::new("cs_0000000000006000.rdna2", build_cs_rdna2(12)),
        Rdna2BlobInput::new("vs_0000000000001000.rdna2", build_vs_rdna2(0)),
        Rdna2BlobInput::new("ps_0000000000005000.rdna2", build_ps_rdna2(8)),
        Rdna2BlobInput::new("cs_0000000000003000.rdna2", build_cs_rdna2(4)),
        Rdna2BlobInput::new("vs_0000000000004000.rdna2", build_vs_rdna2(6)),
        Rdna2BlobInput::new("ps_0000000000002000.rdna2", build_ps_rdna2(2)),
    ];

    let in_mem = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default())
        .expect("canonical in-memory pack must succeed");

    let out_mt = root.join("stream_mt.wgsl.pack");
    let res_mt = pack_rdna2_blobs_streaming_to_file(
        &blobs,
        &out_mt,
        &Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                jobs: Some(4),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 2,
        },
    )
    .expect("multi-threaded streaming pack must succeed");

    let out_st = root.join("stream_st.wgsl.pack");
    let res_st = pack_rdna2_blobs_streaming_to_file(
        &blobs,
        &out_st,
        &Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                jobs: Some(1),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 1,
        },
    )
    .expect("single-threaded streaming pack must succeed");

    let bytes_mt = fs::read(&out_mt).unwrap();
    let bytes_st = fs::read(&out_st).unwrap();
    assert_eq!(bytes_mt, in_mem.pack_bytes);
    assert_eq!(bytes_st, in_mem.pack_bytes);
    assert_eq!(res_mt.summary, in_mem.summary);
    assert_eq!(res_st.summary, in_mem.summary);

    // Payload offsets strictly ascend with hash order when `priority_hashes` is empty.
    let decoded = read_pack_canonical(&bytes_mt).unwrap();
    let mut cursor = (PACK_HEADER_BYTES + blobs.len() * PACK_ENTRY_BYTES) as u64;
    for entry in &decoded.entries {
        assert_eq!(entry.offset, cursor);
        cursor += u64::from(entry.length);
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn s94_trusted_utf8_reader_and_unordered_streaming_writer_rejects_duplicates() {
    let p_a = b"@compute @workgroup_size(1) fn main() { /* A */ }";
    let p_b = b"@compute @workgroup_size(1) fn main() { /* BB */ }";
    let p_c = b"@compute @workgroup_size(1) fn main() { /* CCC */ }";
    let total_payload = (p_a.len() + p_b.len() + p_c.len()) as u64;

    let layout = resolve_auto_pack_layout(
        PackVersion::V2,
        3,
        total_payload,
        AutoVersionPolicy::default(),
    )
    .unwrap();

    // Stream payloads in out-of-hash order [0x30, 0x10, 0x20] via `write_entry_from_trusted_utf8_reader`.
    let mut sink = Cursor::new(Vec::new());
    let mut writer = StreamingWgpkWriter::begin_with_layout(&mut sink, 7, layout, 3)
        .unwrap()
        .with_unordered_payloads();
    writer
        .write_entry_from_trusted_utf8_reader(0x30, ShaderStage::Compute, p_c.len() as u32, &p_c[..])
        .unwrap();
    writer
        .write_entry_from_trusted_utf8_reader(0x10, ShaderStage::Vertex, p_a.len() as u32, &p_a[..])
        .unwrap();
    writer
        .write_entry_from_trusted_utf8_reader(
            0x20,
            ShaderStage::Fragment,
            p_b.len() as u32,
            &p_b[..],
        )
        .unwrap();
    let summary = writer.finish().unwrap();

    // Finalized TOC is strictly canonical [0x10, 0x20, 0x30] while payloads sit in [0x30, 0x10, 0x20] order.
    let hashes: Vec<u64> = summary.toc_entries.iter().map(|e| e.hash).collect();
    assert_eq!(hashes, vec![0x10, 0x20, 0x30]);

    let bytes = sink.into_inner();
    let decoded = read_pack_canonical(&bytes).expect("unordered-payload pack must decode canonically");
    assert_eq!(decoded.entries[0].hash, 0x10);
    assert_eq!(decoded.entries[0].offset, layout.data_start + p_c.len() as u64);
    assert_eq!(decoded.entries[0].wgsl.as_bytes(), p_a);
    assert_eq!(decoded.entries[1].hash, 0x20);
    assert_eq!(
        decoded.entries[1].offset,
        layout.data_start + (p_c.len() + p_a.len()) as u64
    );
    assert_eq!(decoded.entries[1].wgsl.as_bytes(), p_b);
    assert_eq!(decoded.entries[2].hash, 0x30);
    assert_eq!(decoded.entries[2].offset, layout.data_start);
    assert_eq!(decoded.entries[2].wgsl.as_bytes(), p_c);

    // Duplicate hashes in unordered payload mode MUST still be rejected in `finish()`.
    let dup_layout = resolve_auto_pack_layout(
        PackVersion::V2,
        3,
        (p_a.len() + p_b.len() + p_c.len()) as u64,
        AutoVersionPolicy::default(),
    )
    .unwrap();
    let mut dup_writer =
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, dup_layout, 3)
            .unwrap()
            .with_unordered_payloads();
    dup_writer
        .write_entry_from_trusted_utf8_reader(0x30, ShaderStage::Compute, p_c.len() as u32, &p_c[..])
        .unwrap();
    dup_writer
        .write_entry_from_trusted_utf8_reader(0x10, ShaderStage::Vertex, p_a.len() as u32, &p_a[..])
        .unwrap();
    dup_writer
        .write_entry_from_trusted_utf8_reader(0x30, ShaderStage::Compute, p_b.len() as u32, &p_b[..])
        .unwrap();
    assert!(matches!(
        dup_writer.finish(),
        Err(Rdna2PackError::Pack(PackError::DuplicateHash { hash: 0x30, .. }))
    ));
}

#[test]
fn s94_persistent_lpt_manifest_streaming_determinism_and_strict_abort() {
    let root = make_temp_dir("pg6_s94_lpt_manifest");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    // Varying sizes to trigger LPT reordering within chunks (small -> large -> medium -> huge).
    let stage_blobs = [
        ("s0.bin", "compute", build_cs_rdna2(0)),
        ("s1.bin", "compute", build_cs_rdna2(24)),
        ("s2.bin", "vertex", build_vs_rdna2(6)),
        ("s3.bin", "pixel", build_ps_rdna2(30)),
        ("s4.bin", "compute", build_cs_rdna2(2)),
        ("s5.bin", "vertex", build_vs_rdna2(18)),
    ];

    let mut stage_entries_json = Vec::new();
    let mut hashes = Vec::new();
    for (fname, stage_str, bytes) in &stage_blobs {
        let h = fnv1a_64(bytes);
        hashes.push(h);
        fs::write(native_dir.join(fname), bytes).unwrap();
        stage_entries_json.push(format!(
            r#"{{"code_identity":"0x{h:016x}","stage":"{stage_str}","code_file":"native/{fname}","code_bytes":{}}}"#,
            bytes.len()
        ));
    }

    let manifest_path = root.join("manifest.json");
    let manifest_json = format!(
        r#"{{"schema":"playgta6-pipeline-dump","schema_version":1,"native_stages":[{}]}}"#,
        stage_entries_json.join(",")
    );
    fs::write(&manifest_path, manifest_json).unwrap();

    // Priority list in reverse discovery order across multiple chunks (batch_size=3 -> 2 chunks).
    let priority = vec![hashes[5], hashes[1], hashes[3]];
    let out_mt = root.join("manifest_mt.wgsl.pack");
    let out_st = root.join("manifest_st.wgsl.pack");

    let mt = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_mt,
        &Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                priority_hashes: priority.clone(),
                jobs: Some(4),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 3,
        },
    )
    .expect("multi-threaded LPT manifest streaming pack must succeed");
    let st = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_st,
        &Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                priority_hashes: priority,
                jobs: Some(1),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 3,
        },
    )
    .expect("single-threaded manifest streaming pack must succeed");

    let bytes_mt = fs::read(&out_mt).unwrap();
    let bytes_st = fs::read(&out_st).unwrap();
    assert_eq!(bytes_mt, bytes_st, "LPT multi-threaded pack must be bit-identical to single-threaded");
    assert_eq!(mt.summary, st.summary);

    // Verify strict-mode abort determinism under LPT:
    // Stage 0 has small `code_bytes` (4) and fails with HashMismatch;
    // Stage 1 has larger `code_bytes` (4096) so LPT dispatches it FIRST and it fails with missing file.
    // Strict mode MUST still report Stage 0's error deterministically!
    let strict_manifest = root.join("strict_manifest.json");
    let expected_h0 = 0x0000_0000_0000_beef_u64;
    let strict_json = format!(
        r#"{{
          "schema": "playgta6-pipeline-dump",
          "schema_version": 1,
          "native_stages": [
            {{"code_identity":"0x{expected_h0:016x}","stage":"compute","code_file":"native/s0.bin","code_bytes":4}},
            {{"code_identity":"0x000000000000cafe","stage":"compute","code_file":"native/does_not_exist.bin","code_bytes":4096}}
          ]
        }}"#
    );
    fs::write(&strict_manifest, strict_json).unwrap();
    let err = pack_rdna2_manifest_streaming_to_file(
        &strict_manifest,
        &root.join("strict_out.wgsl.pack"),
        &Rdna2StreamingOptions {
            pack: Rdna2PackOptions {
                best_effort: false,
                jobs: Some(2),
                ..Rdna2PackOptions::default()
            },
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 4,
        },
    )
    .expect_err("strict manifest must fail deterministically");
    assert!(
        matches!(err, Rdna2PackError::HashMismatch { expected, .. } if expected == expected_h0),
        "expected canonical index-0 HashMismatch, got: {err:?}"
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn s94_cbv_fold_hoists_array_length_once_per_target_sbuf() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 8> }\n");
    let mut bindings = Vec::new();

    // 13 uniform buffers (1 over D3D12 max of 12) so `cb12` is folded into `sb0: array<u32>`.
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        let source = if i == 12 {
            WgslBindingSource::Table {
                user_sgpr: 2,
                table_byte_offset: 64,
            }
        } else {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(128),
            highest_vec4_offset: Some(7),
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }

    // Two `array<u32>` storage buffers (`sb0` and `sb1`), plus a read-only `Rdna2Cbv` storage
    // buffer (`cb_ro1`) that aliases `sb1` so we test hoisting across 2 distinct target `sbuf`s!
    let _ = writeln!(wgsl, "@group(0) @binding(20) var<storage, read> sb0: array<u32>;");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 20,
        kind: "read-only-storage",
        name: "sb0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 2,
            table_byte_offset: 64,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    let _ = writeln!(wgsl, "@group(0) @binding(21) var<storage, read_write> sb1: array<u32>;");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 21,
        kind: "storage",
        name: "sb1".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 2,
            table_byte_offset: 96,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    let _ = writeln!(wgsl, "@group(0) @binding(22) var<storage, read> cb_ro1: Rdna2Cbv;");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 22,
        kind: "read-only-storage",
        name: "cb_ro1".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 2,
            table_byte_offset: 96,
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    // Entry point performs 6 folded CBV loads into `sb0` (via `cb12`: const comp, dyn comp,
    // const vec4, dyn vec4, and conditional inside an `if`) plus 2 folded loads into `sb1` (via `cb_ro1`).
    wgsl.push_str(
        r#"
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var acc: u32 = sb0[0u];
    acc = acc + cb0.data[0u].x + cb1.data[0u].x + cb2.data[0u].x + cb3.data[0u].x;
    acc = acc + cb4.data[0u].x + cb5.data[0u].x + cb6.data[0u].x + cb7.data[0u].x;
    acc = acc + cb8.data[0u].x + cb9.data[0u].x + cb10.data[0u].x + cb11.data[0u].x;
    let dyn_v: u32 = gid.x & 3u;
    let dyn_c: u32 = gid.y & 3u;
    // 6 folded loads into `sb0` (via `cb12`):
    acc = acc + cb12.data[0u].x;
    acc = acc + cb12.data[1u].y;
    acc = acc + cb12.data[2u][dyn_c];
    let v_const: vec4<u32> = cb12.data[3u];
    acc = acc + v_const.x + v_const.y + v_const.z + v_const.w;
    let v_dyn: vec4<u32> = cb12.data[dyn_v];
    acc = acc + v_dyn.x + v_dyn.w;
    if (gid.x > 0u) {
        acc = acc + cb12.data[dyn_v][dyn_c];
    }
    // 2 folded loads into `sb1` (via `cb_ro1`):
    acc = acc + cb_ro1.data[0u].z;
    let v_ro: vec4<u32> = cb_ro1.data[1u];
    acc = acc + v_ro.x + v_ro.y;
    sb1[gid.x] = acc;
}
"#,
    );

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("initial WGSL must parse");
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert!(
        stats.cbv_merged_into_storage >= 1 && stats.duplicate_bindings_folded >= 1,
        "expected both cb12 (uniform) and cb_ro1 (storage) to fold into sb0/sb1, got {stats:?}"
    );

    // 1) Validate compacted Naga IR directly.
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .expect("compacted module with hoisted arrayLength must pass Naga validation");

    // 2) Verify IR contains ONLY 1 `Expression::ArrayLength` per distinct target `sbuf`!
    let ep_fn = &module.entry_points[0].function;
    let mut array_len_counts_by_name: BTreeMap<String, usize> = BTreeMap::new();
    for (_h, expr) in ep_fn.expressions.iter() {
        if let naga::Expression::ArrayLength(ptr) = *expr
            && let naga::Expression::GlobalVariable(gv) = ep_fn.expressions[ptr]
        {
            let name = module.global_variables[gv]
                .name
                .clone()
                .unwrap_or_else(|| format!("g{}", gv.index()));
            *array_len_counts_by_name.entry(name).or_default() += 1;
        }
    }
    assert_eq!(
        array_len_counts_by_name.get("sb0").copied(),
        Some(1),
        "6 folded CBV loads into sb0 must emit exactly 1 ArrayLength(&sb0), got {array_len_counts_by_name:?}"
    );
    assert_eq!(
        array_len_counts_by_name.get("sb1").copied(),
        Some(1),
        "2 folded CBV loads into sb1 must emit exactly 1 ArrayLength(&sb1), got {array_len_counts_by_name:?}"
    );

    // 3) Round-trip through WGSL writer -> WGSL parser -> Naga validator!
    let emitted_wgsl = naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("WGSL write_string must succeed");
    assert_wgsl_valid(&emitted_wgsl);

    assert_eq!(
        emitted_wgsl.matches("arrayLength(").count(),
        2,
        "emitted WGSL must contain exactly 2 hoisted arrayLength calls (1 for sb0, 1 for sb1):\n{emitted_wgsl}"
    );
    assert_eq!(
        emitted_wgsl
            .lines()
            .filter(|l| l.contains("arrayLength(") && l.contains("&sb0"))
            .count(),
        1,
        "emitted WGSL must contain arrayLength(&sb0) exactly once:\n{emitted_wgsl}"
    );
    assert_eq!(
        emitted_wgsl
            .lines()
            .filter(|l| l.contains("arrayLength(") && l.contains("&sb1"))
            .count(),
        1,
        "emitted WGSL must contain arrayLength(&sb1) exactly once:\n{emitted_wgsl}"
    );
    assert!(
        !emitted_wgsl.contains("cb12") && !emitted_wgsl.contains("cb_ro1"),
        "folded CBV globals must be pruned from emitted WGSL:\n{emitted_wgsl}"
    );
}
