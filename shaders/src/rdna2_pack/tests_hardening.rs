use std::collections::BTreeSet;
use std::fs;
use std::io::{self, Cursor, Seek, SeekFrom, Write};

use crate::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use crate::pack::{
    PACK_ENTRY_BYTES, PACK_ENTRY_BYTES_V2, PACK_HEADER_BYTES, PACK_VERSION_V1, PACK_VERSION_V2,
    PackError, PackVersion, ResolvedPackLayout, TocEntry, encode_pack_toc, plan_pack_entry_offsets,
    read_pack_canonical, read_pack_toc_canonical,
};
use crate::reflect::SidecarBuildOptions;

use super::super::wgpk_stream::STREAMING_COPY_BUF_BYTES;
use super::super::*;
use super::{
    assert_naga_wgsl_valid, build_fullscreen_triangle_vs_rdna2, build_minimal_compute_rdna2,
    build_textured_splash_ps_rdna2, enc_exp, enc_sopp, enc_vintrp, enc_vop1, make_temp_dir,
    words_to_bytes,
};

/// Vertex shader that exports ONLY `pos0` (no `param0`), for inter-stage pairing checks.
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

/// Pixel shader exporting constant `mrt0` (for testing `rtv_formats` Uint/Sint inference).
fn build_const_mrt0_ps_rdna2() -> Vec<u8> {
    let mut words = Vec::new();
    words.push(enc_vop1(0x01, 1, 128 + 1)); // v_mov_b32 v1, 1
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [1, 1, 1, 1]));
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

#[test]
fn wgpk_v2_layout_handles_2gib_3_17gib_4gib_and_overflow_bounds() {
    let two_gib: u64 = 2 * 1024 * 1024 * 1024;
    let three_point_17_gib: u64 = 3_403_761_582; // ~3.17 GiB real-world merged.wgsl.pack size
    let four_gib: u64 = 4 * 1024 * 1024 * 1024;

    // 2 GiB fits cleanly in WGPK v1 under default policy.
    let lay_2g = resolve_auto_pack_layout(
        PackVersion::Auto,
        10_000,
        two_gib,
        AutoVersionPolicy::default(),
    )
    .expect("2 GiB layout should resolve");
    assert_eq!(lay_2g.version, PACK_VERSION_V1);
    assert_eq!(lay_2g.entry_bytes, PACK_ENTRY_BYTES);
    assert_eq!(lay_2g.total_size, lay_2g.data_start + two_gib);

    // 3.17 GiB with explicit V2 uses 64-bit TOC offsets without any u32 truncation.
    let lay_317g_v2 = resolve_auto_pack_layout(
        PackVersion::V2,
        37_549,
        three_point_17_gib,
        AutoVersionPolicy::default(),
    )
    .expect("3.17 GiB V2 layout should resolve");
    assert_eq!(lay_317g_v2.version, PACK_VERSION_V2);
    assert_eq!(lay_317g_v2.entry_bytes, PACK_ENTRY_BYTES_V2);
    assert_eq!(
        lay_317g_v2.data_start,
        PACK_HEADER_BYTES as u64 + 37_549u64 * PACK_ENTRY_BYTES_V2 as u64
    );
    assert_eq!(
        lay_317g_v2.total_size,
        lay_317g_v2.data_start + three_point_17_gib
    );

    // Exactly u32::MAX stays v1; u32::MAX + 1 auto-upgrades to v2.
    let v1_data_start = PACK_HEADER_BYTES as u64 + 2 * PACK_ENTRY_BYTES as u64;
    let exact_v1_payload = u64::from(u32::MAX) - v1_data_start;
    let lay_exact_v1 = resolve_auto_pack_layout(
        PackVersion::Auto,
        2,
        exact_v1_payload,
        AutoVersionPolicy::default(),
    )
    .expect("exact u32::MAX should stay v1");
    assert_eq!(lay_exact_v1.version, PACK_VERSION_V1);
    assert_eq!(lay_exact_v1.total_size, u64::from(u32::MAX));

    let lay_over_v1 = resolve_auto_pack_layout(
        PackVersion::Auto,
        2,
        exact_v1_payload + 1,
        AutoVersionPolicy::default(),
    )
    .expect("u32::MAX + 1 should auto-upgrade to v2");
    assert_eq!(lay_over_v1.version, PACK_VERSION_V2);
    assert!(lay_over_v1.total_size > u64::from(u32::MAX));

    // Proactive safety margin upgrades packs within 64 MiB of 4 GiB to WGPK v2.
    let margin_policy =
        AutoVersionPolicy::with_safety_margin(DEFAULT_AUTO_V2_SAFETY_MARGIN_BYTES);
    let near_4g_payload = u64::from(u32::MAX) - DEFAULT_AUTO_V2_SAFETY_MARGIN_BYTES + 1;
    let lay_margin =
        resolve_auto_pack_layout(PackVersion::Auto, 4, near_4g_payload, margin_policy)
            .expect("safety margin layout should resolve");
    assert_eq!(lay_margin.version, PACK_VERSION_V2);

    // Forced V1 rejects > 4 GiB cleanly with Overflow.
    let err_v1 = resolve_auto_pack_layout(
        PackVersion::V1,
        4,
        four_gib,
        AutoVersionPolicy::default(),
    )
    .expect_err("forced V1 must reject >4 GiB");
    assert!(matches!(err_v1, PackError::Overflow(_)));

    // u64::MAX payload overflows cleanly in V2 without panicking or wrapping.
    let err_u64 = resolve_auto_pack_layout(
        PackVersion::V2,
        1,
        u64::MAX,
        AutoVersionPolicy::default(),
    )
    .expect_err("u64::MAX payload must fail with Overflow");
    assert!(matches!(err_u64, PackError::Overflow(_)));

    // Plan and round-trip a 5.17+ GiB multi-entry TOC including a >2 MiB compute entry past 4 GiB.
    let two_gib_u32: u32 = 2 * 1024 * 1024 * 1024;
    let over_two_mib_compute: u32 = 2 * 1024 * 1024 + 4096;
    let lengths = [two_gib_u32, 1_256_000_000u32, two_gib_u32, over_two_mib_compute];
    let (planned, ranges) =
        plan_pack_entry_offsets(&lengths, PackVersion::Auto).expect("5.17 GiB plan must succeed");
    assert_eq!(planned.version, PACK_VERSION_V2);
    assert!(ranges[2].0 < u64::from(u32::MAX));
    assert!(ranges[3].0 > u64::from(u32::MAX));
    assert_eq!(ranges[3].1, over_two_mib_compute);

    let toc_entries: Vec<TocEntry> = ranges
        .iter()
        .enumerate()
        .map(|(i, &(offset, length))| TocEntry {
            hash: 0x1000 + i as u64,
            stage: if i == 3 {
                ShaderStage::Compute
            } else {
                ShaderStage::Fragment
            },
            offset,
            length,
        })
        .collect();
    let encoded = encode_pack_toc(PACK_VERSION_V2, 0x42, &toc_entries).expect("encode 5+ GiB TOC");
    let decoded = read_pack_toc_canonical(&encoded, planned.total_size).expect("decode 5+ GiB TOC");
    assert_eq!(decoded.version, PACK_VERSION_V2);
    assert_eq!(decoded.flags, 0x42);
    assert_eq!(decoded.entries, toc_entries);
}

#[test]
fn streaming_wgpk_writer_handles_over_2mib_compute_and_multibyte_utf8_across_chunk_boundary() {
    // Build a > 2 MiB compute WGSL payload and a second payload with multi-byte UTF-8 straddling
    // the exact `STREAMING_COPY_BUF_BYTES` (256 KiB) chunk boundary.
    let mut big_compute = String::with_capacity(2 * 1024 * 1024 + 512);
    big_compute.push_str("@compute @workgroup_size(64, 1, 1) fn cs_main() {\n");
    let line = "  let x_pad: u32 = 0u;\n";
    while big_compute.len() < 2 * 1024 * 1024 + 128 {
        big_compute.push_str(line);
    }
    big_compute.push_str("}\n");
    assert!(big_compute.len() > 2 * 1024 * 1024);

    // Place a 4-byte UTF-8 sequence ("🦀" = F0 9F A6 80) starting 2 bytes before the 256 KiB boundary
    // so `write_entry_from_reader` splits it cleanly across two `read_exact` chunks.
    let mut boundary_wgsl = String::with_capacity(STREAMING_COPY_BUF_BYTES + 128);
    boundary_wgsl.push_str("// ");
    while boundary_wgsl.len() + 2 < STREAMING_COPY_BUF_BYTES {
        boundary_wgsl.push('a');
    }
    assert_eq!(boundary_wgsl.len(), STREAMING_COPY_BUF_BYTES - 2);
    boundary_wgsl.push('🦀');
    boundary_wgsl.push_str(" é Ω\n@compute @workgroup_size(1) fn cs_main() {}\n");

    let total_payload = big_compute.len() as u64 + boundary_wgsl.len() as u64;
    let layout = resolve_auto_pack_layout(
        PackVersion::V2,
        2,
        total_payload,
        AutoVersionPolicy::default(),
    )
    .expect("v2 layout for >2 MiB entries");

    let mut sink = Cursor::new(Vec::<u8>::new());
    let mut writer =
        StreamingWgpkWriter::begin_with_layout(&mut sink, 0x1337, layout, 2).unwrap();
    let t0 = writer
        .write_entry(0x0000_0000_0000_1001, ShaderStage::Compute, big_compute.as_bytes())
        .expect("write_entry >2 MiB compute WGSL");
    let t1 = writer
        .write_entry_from_reader(
            0x0000_0000_0000_2002,
            ShaderStage::Compute,
            boundary_wgsl.len() as u32,
            Cursor::new(boundary_wgsl.as_bytes()),
        )
        .expect("write_entry_from_reader across 256 KiB multi-byte UTF-8 boundary");
    let sum = writer.finish().expect("finish WGPK v2 stream");

    assert_eq!(sum.version, PACK_VERSION_V2);
    assert_eq!(sum.entry_count, 2);
    assert_eq!(sum.total_payload_bytes, total_payload);
    assert_eq!(sum.total_bytes, layout.total_size);
    assert_eq!(t0.length as usize, big_compute.len());
    assert_eq!(t1.offset, t0.offset + u64::from(t0.length));

    let decoded = read_pack_canonical(&sink.into_inner()).expect("canonical WGPK v2 decode");
    assert_eq!(decoded.version, PACK_VERSION_V2);
    assert_eq!(decoded.flags, 0x1337);
    assert_eq!(decoded.entries.len(), 2);
    assert_eq!(decoded.entries[0].wgsl, big_compute);
    assert_eq!(decoded.entries[1].wgsl, boundary_wgsl);
}

#[test]
fn streaming_wgpk_writer_rejects_malformed_layouts_bounds_utf8_and_order() {
    let valid_v2_layout = resolve_auto_pack_layout(
        PackVersion::V2,
        2,
        32,
        AutoVersionPolicy::default(),
    )
    .unwrap();

    // 1. Mismatched entry_bytes for v2.
    let bad_entry_bytes = ResolvedPackLayout {
        entry_bytes: PACK_ENTRY_BYTES,
        ..valid_v2_layout
    };
    assert!(matches!(
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, bad_entry_bytes, 2),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));

    // 2. Mismatched data_start.
    let bad_data_start = ResolvedPackLayout {
        data_start: valid_v2_layout.data_start + 4,
        ..valid_v2_layout
    };
    assert!(matches!(
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, bad_data_start, 2),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));

    // 3. total_size < data_start.
    let bad_total = ResolvedPackLayout {
        total_size: valid_v2_layout.data_start - 1,
        ..valid_v2_layout
    };
    assert!(matches!(
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, bad_total, 2),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));

    // 4. WGPK v1 total_size > u32::MAX.
    let bad_v1_total = ResolvedPackLayout {
        version: PACK_VERSION_V1,
        entry_bytes: PACK_ENTRY_BYTES,
        data_start: PACK_HEADER_BYTES as u64 + 2 * PACK_ENTRY_BYTES as u64,
        total_size: u64::from(u32::MAX) + 1,
    };
    assert!(matches!(
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, bad_v1_total, 2),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));

    // 5. Unsupported version.
    let bad_ver = ResolvedPackLayout {
        version: 99,
        ..valid_v2_layout
    };
    assert!(matches!(
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, bad_ver, 2),
        Err(Rdna2PackError::Pack(PackError::UnsupportedVersion(99)))
    ));

    // 6. Duplicate hash, out-of-order hash, invalid UTF-8, truncated reader, early finish, overfill.
    let mut w =
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, valid_v2_layout, 2)
            .unwrap();
    w.write_entry(0x20, ShaderStage::Compute, b"fn a() {}")
        .unwrap();
    assert!(matches!(
        w.write_entry(0x20, ShaderStage::Compute, b"fn b() {}"),
        Err(Rdna2PackError::Pack(PackError::DuplicateHash { .. }))
    ));
    assert!(matches!(
        w.write_entry(0x10, ShaderStage::Compute, b"fn b() {}"),
        Err(Rdna2PackError::Pack(PackError::NonCanonicalOrder { .. }))
    ));
    assert!(matches!(
        w.write_entry(0x30, ShaderStage::Compute, &[0xFF, 0xFE]),
        Err(Rdna2PackError::Pack(PackError::InvalidUtf8 { .. }))
    ));
    assert!(matches!(
        w.write_entry_from_reader(
            0x30,
            ShaderStage::Compute,
            2,
            Cursor::new(&[0xC3u8, 0x28u8][..]),
        ),
        Err(Rdna2PackError::Pack(PackError::InvalidUtf8 { .. }))
    ));
    // Truncated multi-byte UTF-8 sequence at EOF.
    assert!(matches!(
        w.write_entry_from_reader(
            0x30,
            ShaderStage::Compute,
            3,
            Cursor::new(&[b'a', 0xF0u8, 0x9Fu8][..]),
        ),
        Err(Rdna2PackError::Pack(PackError::InvalidUtf8 { .. }))
    ));
    // Reader shorter than declared length -> Io error.
    assert!(matches!(
        w.write_entry_from_reader(0x30, ShaderStage::Compute, 16, Cursor::new(b"short")),
        Err(Rdna2PackError::Io(_))
    ));
    // Early finish with only 1 of 2 entries written.
    let err_early = w.finish().expect_err("early finish must error");
    assert!(matches!(err_early, Rdna2PackError::Pack(PackError::Overflow(_))));

    // 7. Exceeding expected_entries.
    let one_entry_layout =
        resolve_auto_pack_layout(PackVersion::V2, 1, 8, AutoVersionPolicy::default()).unwrap();
    let mut w1 =
        StreamingWgpkWriter::begin_with_layout(Cursor::new(Vec::new()), 0, one_entry_layout, 1)
            .unwrap();
    w1.write_entry(1, ShaderStage::Vertex, b"fn v(){}").unwrap();
    assert!(matches!(
        w1.write_entry(2, ShaderStage::Vertex, b"fn v(){}"),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));
    assert!(matches!(
        w1.write_entry_from_reader(2, ShaderStage::Vertex, 4, Cursor::new(b"abcd")),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));

    // 8. WGPK v1 runtime overflow past u32::MAX caught during write_entry_from_reader.
    struct DiscardSeekSink {
        pos: u64,
        len: u64,
    }
    impl Write for DiscardSeekSink {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.pos += buf.len() as u64;
            self.len = self.len.max(self.pos);
            Ok(buf.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Seek for DiscardSeekSink {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            match pos {
                SeekFrom::Start(p) => self.pos = p,
                SeekFrom::End(d) => self.pos = (self.len as i64 + d) as u64,
                SeekFrom::Current(d) => self.pos = (self.pos as i64 + d) as u64,
            }
            Ok(self.pos)
        }
    }
    let v1_layout = resolve_auto_pack_layout(
        PackVersion::V1,
        2,
        16,
        AutoVersionPolicy::default(),
    )
    .unwrap();
    let mut w_v1 = StreamingWgpkWriter::begin_with_layout(
        DiscardSeekSink { pos: 0, len: 0 },
        0,
        v1_layout,
        2,
    )
    .unwrap();
    // Single entry requesting u32::MAX bytes would exceed u32::MAX once added to data_start.
    assert!(matches!(
        w_v1.write_entry_from_reader(1, ShaderStage::Compute, u32::MAX, io::empty()),
        Err(Rdna2PackError::Pack(PackError::Overflow(_)))
    ));
}

#[test]
fn streaming_and_batch_delta_pack_match_bit_for_bit_with_manifest_pairing_rtv_and_rect_list() {
    let root = make_temp_dir("playgta6_rdna2_streaming_delta_parity");
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_rect = build_fullscreen_triangle_vs_rdna2();
    let ps_uint = build_const_mrt0_ps_rdna2();
    let ps_splash = build_textured_splash_ps_rdna2();
    let vs_bad = build_pos_only_vs_rdna2();
    let ps_bad = build_param0_reader_ps_rdna2();
    let cs_solo = build_minimal_compute_rdna2();

    // Distinct VS bound in BOTH a rect_list:true AND rect_list:false pipeline.
    let vs_shared = {
        let mut words = vec![
            enc_vop1(0x01, 1, 242), // v1 = 1.0
            enc_vop1(0x01, 2, 128), // v2 = 0.0
        ];
        words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1]));
        words.extend_from_slice(&enc_exp(32, 0x3, false, true, false, [1, 2, 0, 0]));
        words.push(enc_sopp(0x01, 0));
        words_to_bytes(&words)
    };

    let vs_rect_h = fnv1a_64(&vs_rect);
    let ps_uint_h = fnv1a_64(&ps_uint);
    let vs_shared_h = fnv1a_64(&vs_shared);
    let ps_splash_h = fnv1a_64(&ps_splash);
    let vs_bad_h = fnv1a_64(&vs_bad);
    let ps_bad_h = fnv1a_64(&ps_bad);
    let cs_solo_h = fnv1a_64(&cs_solo);

    for (h, bytes) in [
        (vs_rect_h, &vs_rect),
        (ps_uint_h, &ps_uint),
        (vs_shared_h, &vs_shared),
        (ps_splash_h, &ps_splash),
        (vs_bad_h, &vs_bad),
        (ps_bad_h, &ps_bad),
        (cs_solo_h, &cs_solo),
    ] {
        fs::write(native_dir.join(format!("{}.bin", format_shader_hash(h))), bytes).unwrap();
    }

    // Excluded corrupt file (2 bytes) + missing manifest stage + loose hashless file.
    let excluded_bad_id = "0xdeadbeef00007777";
    fs::write(native_dir.join(format!("{excluded_bad_id}.bin")), [0xAAu8, 0xBBu8]).unwrap();
    let missing_id = "0xdeadbeef00008888";

    let loose_cs = {
        let words = vec![
            enc_vop1(0x01, 3, 242),
            enc_sopp(0x0A, 0),
            enc_sopp(0x01, 0),
        ];
        words_to_bytes(&words)
    };
    let loose_cs_h = fnv1a_64(&loose_cs);
    fs::write(root.join("loose_compute.bin"), &loose_cs).unwrap();

    let manifest_path = root.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_r}", "stage": "vertex", "code_file": "native/{vs_r}.bin"}},
    {{"code_identity": "{ps_u}", "stage": "pixel", "code_file": "native/{ps_u}.bin"}},
    {{"code_identity": "{vs_s}", "stage": "vertex", "code_file": "native/{vs_s}.bin"}},
    {{"code_identity": "{ps_s}", "stage": "pixel", "code_file": "native/{ps_s}.bin"}},
    {{"code_identity": "{vs_b}", "stage": "vertex", "code_file": "native/{vs_b}.bin"}},
    {{"code_identity": "{ps_b}", "stage": "pixel", "code_file": "native/{ps_b}.bin"}},
    {{"code_identity": "{cs_s}", "stage": "compute", "code_file": "native/{cs_s}.bin"}},
    {{"code_identity": "{excluded_bad_id}", "stage": "compute", "code_file": "native/{excluded_bad_id}.bin"}},
    {{"code_identity": "{missing_id}", "stage": "compute", "code_file": "native/{missing_id}.bin"}}
  ],
  "pipelines": [
    {{
      "vs": {{"native_code_identity": "{vs_r}"}},
      "ps": {{"native_code_identity": "{ps_u}"}},
      "rtv_formats": [42],
      "rect_list": true
    }},
    {{
      "vs": {{"native_code_identity": "{vs_s}"}},
      "ps": {{"native_code_identity": "{ps_s}"}},
      "rect_list": true
    }},
    {{
      "vs": {{"native_code_identity": "{vs_s}"}},
      "ps": {{"native_code_identity": "{ps_s}"}},
      "rect_list": false
    }},
    {{
      "vs": {{"native_code_identity": "{vs_b}"}},
      "ps": {{"native_code_identity": "{ps_b}"}}
    }}
  ]
}}"#,
            vs_r = format_shader_hash(vs_rect_h),
            ps_u = format_shader_hash(ps_uint_h),
            vs_s = format_shader_hash(vs_shared_h),
            ps_s = format_shader_hash(ps_splash_h),
            vs_b = format_shader_hash(vs_bad_h),
            ps_b = format_shader_hash(ps_bad_h),
            cs_s = format_shader_hash(cs_solo_h),
        ),
    )
    .unwrap();

    // Case 1: Request ONLY `ps_uint_h` + `loose_cs_h` in strict combined sources mode.
    // Must 1-hop pull `vs_rect_h`, preserve `rect_list_expanded`, infer `vec4<u32>` MRT0 from
    // `rtv_formats: [42]` (DXGI_FORMAT_R32_UINT), skip corrupt/missing stages, and match
    // streaming vs in-memory bit-for-bit across jobs=1/4 and batch_size=1.
    let opts_case1 = Rdna2PackOptions {
        best_effort: false,
        only_hashes: Some([ps_uint_h, loose_cs_h].into_iter().collect()),
        jobs: Some(4),
        ..Rdna2PackOptions::default()
    };
    let batch_c1 = pack_rdna2_sources(Some(&root), Some(&manifest_path), &opts_case1)
        .expect("batch delta sources pack should succeed");
    let stream_out_c1 = root.join("out_c1.wgsl.pack");
    let stream_c1 = pack_rdna2_sources_streaming_to_file(
        Some(&root),
        Some(&manifest_path),
        &stream_out_c1,
        &Rdna2StreamingOptions {
            pack: opts_case1.clone(),
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 1,
        },
    )
    .expect("streaming delta sources pack should succeed");

    let stream_bytes_c1 = fs::read(&stream_out_c1).unwrap();
    assert_eq!(batch_c1.pack_bytes, stream_bytes_c1);
    assert_eq!(batch_c1.summary, stream_c1.summary);
    assert_eq!(batch_c1.summary.to_json(), stream_c1.summary.to_json());
    assert_eq!(
        batch_c1
            .summary
            .to_stage_reflection_sidecar_json(&SidecarBuildOptions::default()),
        stream_c1
            .summary
            .to_stage_reflection_sidecar_json(&SidecarBuildOptions::default())
    );
    assert_eq!(batch_c1.summary.translated_ok, 3);
    assert_eq!(batch_c1.summary.failed, 0);

    let decoded_c1 = read_pack_canonical(&stream_bytes_c1).unwrap();
    let ps_entry = decoded_c1
        .entries
        .iter()
        .find(|e| e.hash == ps_uint_h)
        .expect("ps_uint must be packed");
    assert!(
        ps_entry.wgsl.contains("vec4<u32>"),
        "rtv_formats DXGI_FORMAT_R32_UINT must be preserved under --only-hashes-file:\n{}",
        ps_entry.wgsl
    );
    assert_naga_wgsl_valid(&ps_entry.wgsl);
    let vs_rect_sum = stream_c1
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_rect_h)
        .expect("paired vs_rect must be in summary");
    assert!(vs_rect_sum.rect_list_expanded);

    // Case 2: Request ONLY `ps_splash_h`: pulls `vs_shared_h`, which MUST NOT be marked
    // `rect_list_expanded` because another pipeline binds it with `rect_list: false`.
    let opts_case2 = Rdna2PackOptions {
        best_effort: false,
        only_hashes: Some([ps_splash_h].into_iter().collect()),
        jobs: Some(2),
        ..Rdna2PackOptions::default()
    };
    let batch_c2 = pack_rdna2_manifest(&manifest_path, &opts_case2).unwrap();
    let stream_out_c2 = root.join("out_c2.wgsl.pack");
    let stream_c2 = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &stream_out_c2,
        &Rdna2StreamingOptions {
            pack: opts_case2,
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 1,
        },
    )
    .unwrap();
    assert_eq!(batch_c2.pack_bytes, fs::read(&stream_out_c2).unwrap());
    assert_eq!(batch_c2.summary, stream_c2.summary);
    let vs_shared_sum = stream_c2
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_shared_h)
        .expect("paired vs_shared must be present");
    assert!(
        !vs_shared_sum.rect_list_expanded,
        "vs_shared bound in both rect_list=true and rect_list=false must NOT be rect_list_expanded"
    );

    // Case 3: Best-effort with BOTH a missing-file failure and a missing-VS-output failure:
    // streaming failure ordering and JSON must match batch bit-for-bit!
    let missing_u64 = u64::from_str_radix(&missing_id[2..], 16).unwrap();
    let opts_case3 = Rdna2PackOptions {
        best_effort: true,
        only_hashes: Some([ps_bad_h, missing_u64, cs_solo_h].into_iter().collect()),
        jobs: Some(4),
        ..Rdna2PackOptions::default()
    };
    let batch_c3 = pack_rdna2_manifest(&manifest_path, &opts_case3).unwrap();
    let stream_out_c3 = root.join("out_c3.wgsl.pack");
    let stream_c3 = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &stream_out_c3,
        &Rdna2StreamingOptions {
            pack: opts_case3,
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 1,
        },
    )
    .unwrap();
    assert_eq!(batch_c3.pack_bytes, fs::read(&stream_out_c3).unwrap());
    assert_eq!(batch_c3.summary, stream_c3.summary);
    assert_eq!(batch_c3.summary.to_json(), stream_c3.summary.to_json());
    assert_eq!(batch_c3.summary.failed, 2);
    assert_eq!(batch_c3.summary.translated_ok, 2); // ps_bad + cs_solo

    // Case 4: Empty allowlist yields valid 0-entry pack in both batch and streaming.
    let opts_empty = Rdna2PackOptions {
        only_hashes: Some(BTreeSet::new()),
        jobs: Some(2),
        ..Rdna2PackOptions::default()
    };
    let batch_empty = pack_rdna2_sources(Some(&root), Some(&manifest_path), &opts_empty).unwrap();
    let stream_out_empty = root.join("out_empty.wgsl.pack");
    let stream_empty = pack_rdna2_sources_streaming_to_file(
        Some(&root),
        Some(&manifest_path),
        &stream_out_empty,
        &Rdna2StreamingOptions {
            pack: opts_empty,
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 2,
        },
    )
    .unwrap();
    assert_eq!(batch_empty.pack_bytes, fs::read(&stream_out_empty).unwrap());
    assert_eq!(batch_empty.summary, stream_empty.summary);
    assert_eq!(stream_empty.summary.translated_ok, 0);
    assert_eq!(stream_empty.summary.total_blobs, 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn directory_only_hashes_early_skips_excluded_corrupt_files_and_matches_streaming() {
    let root = make_temp_dir("playgta6_rdna2_dir_early_skip");
    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let ps_bytes = build_textured_splash_ps_rdna2();
    let cs_bytes = build_minimal_compute_rdna2();

    fs::write(root.join("vs_000000000000a001.rdna2"), &vs_bytes).unwrap();
    fs::write(root.join("ps_000000000000a002.rdna2"), &ps_bytes).unwrap();
    // Excluded truncated file with hash hint: skipped BEFORE reading/translating.
    fs::write(root.join("cs_000000000000a003.rdna2"), [0xFFu8]).unwrap();
    // Excluded file with corrupt sibling .meta.
    fs::write(root.join("0x000000000000a004.bin"), [0x01u8, 0x02u8]).unwrap();
    fs::write(root.join("0x000000000000a004.meta"), b"NOT_FSSM_GARBAGE").unwrap();
    // Hashless file whose content hash is NOT in only_hashes.
    fs::write(root.join("unhashed_excluded.bin"), &cs_bytes).unwrap();

    let opts = Rdna2PackOptions {
        only_hashes: Some([0xa001u64].into_iter().collect()),
        jobs: Some(2),
        ..Rdna2PackOptions::default()
    };
    let batch = pack_rdna2_directory(&root, &opts).expect("batch directory delta pack");
    let out_path = root.join("dir_delta.wgsl.pack");
    let streamed = pack_rdna2_directory_streaming_to_file(
        &root,
        &out_path,
        &Rdna2StreamingOptions {
            pack: opts,
            auto_version_policy: AutoVersionPolicy::default(),
            batch_size: 1,
        },
    )
    .expect("streaming directory delta pack");

    assert_eq!(batch.pack_bytes, fs::read(&out_path).unwrap());
    assert_eq!(batch.summary, streamed.summary);
    assert_eq!(batch.summary.total_blobs, 1);
    assert_eq!(batch.summary.translated_ok, 1);
    assert_eq!(batch.summary.failed, 0);
    assert_eq!(batch.summary.skipped_or_failed, 0);
    assert_eq!(batch.entries[0].hash, 0xa001);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn streaming_aliased_blobs_and_auto_budget_match_batch_bit_for_bit() {
    let root = make_temp_dir("playgta6_rdna2_stream_alias_budget");
    let cs = build_minimal_compute_rdna2();
    let ps = build_textured_splash_ps_rdna2();
    let vs = build_fullscreen_triangle_vs_rdna2();

    // Two distinct hashes sharing identical bytecode in the same batch exercises `record_spilled_ref`
    // without cloning the WGSL payload String.
    let blobs = vec![
        Rdna2BlobInput::new("a_cs_000000000000b001.rdna2", cs.clone()),
        Rdna2BlobInput::new("b_cs_000000000000b002.rdna2", cs.clone()),
        Rdna2BlobInput::new("c_ps_000000000000b003.rdna2", ps),
        Rdna2BlobInput::new("d_vs_000000000000b004.rdna2", vs),
    ];

    let full = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).unwrap();
    let budget_two = PACK_HEADER_BYTES as u64
        + PACK_ENTRY_BYTES as u64
        + full.entries[0].wgsl.len() as u64
        + PACK_ENTRY_BYTES as u64
        + full.entries[1].wgsl.len() as u64;

    // Custom AutoVersionPolicy where all 4 candidates exceed `v1_limit`, while `max_pack_bytes`
    // fits within `v1_limit`: streaming must use v1 20-byte entry sizing just like batch.rs!
    let opts = Rdna2PackOptions {
        pack_version: PackVersion::Auto,
        max_pack_bytes: Some(budget_two),
        budget_order: BudgetOrder::HashOrder,
        jobs: Some(4),
        ..Rdna2PackOptions::default()
    };
    let batch = pack_rdna2_blobs(&blobs, &opts).unwrap();
    let out_path = root.join("alias_budget.wgsl.pack");
    let streamed = pack_rdna2_blobs_streaming_to_file(
        &blobs,
        &out_path,
        &Rdna2StreamingOptions {
            pack: opts,
            auto_version_policy: AutoVersionPolicy::with_threshold(budget_two),
            batch_size: 4,
        },
    )
    .unwrap();

    assert_eq!(batch.pack_bytes, fs::read(&out_path).unwrap());
    assert_eq!(batch.summary, streamed.summary);
    assert_eq!(streamed.summary.pack_version, PACK_VERSION_V1);
    assert_eq!(streamed.summary.translated_ok, 2);
    assert_eq!(streamed.summary.skipped_budget, 2);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn summary_write_json_to_file_matches_to_json_and_leaks_zero_host_paths() {
    let secret_marker = "playgta6_host_leak_sentinel_dir_9981";
    let root = make_temp_dir(secret_marker);
    let native_dir = root.join("native");
    fs::create_dir_all(&native_dir).unwrap();

    let vs_bytes = build_fullscreen_triangle_vs_rdna2();
    let vs_h = fnv1a_64(&vs_bytes);
    let vs_id = format_shader_hash(vs_h);
    fs::write(native_dir.join(format!("{vs_id}.bin")), &vs_bytes).unwrap();

    let missing_id = "0xdeadbeef00004321";
    let manifest_path = root.join("manifest.json");
    fs::write(
        &manifest_path,
        format!(
            r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_id}", "stage": "vertex", "code_file": "native/{vs_id}.bin"}},
    {{"code_identity": "{missing_id}", "stage": "compute", "code_file": "native/{missing_id}.bin"}}
  ],
  "pipelines": [
    {{"vs": {{"native_code_identity": "{vs_id}"}}, "rect_list": true}}
  ]
}}"#
        ),
    )
    .unwrap();

    let res = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: true,
            ..Rdna2PackOptions::default()
        },
    )
    .unwrap();

    let expected_json = res.summary.to_json();
    let expected_text = res.summary.to_text();

    let mut streamed_buf = Vec::new();
    res.summary
        .write_json_to(&mut streamed_buf)
        .expect("write_json_to must succeed");
    assert_eq!(
        String::from_utf8(streamed_buf).unwrap(),
        expected_json,
        "write_json_to must be byte-for-byte identical to to_json()"
    );

    let json_path = root.join("nested").join("summary.json");
    res.summary
        .write_json_to_file(&json_path)
        .expect("write_json_to_file must succeed");
    assert_eq!(fs::read_to_string(&json_path).unwrap(), expected_json);

    let sidecar_json = res
        .summary
        .to_stage_reflection_sidecar_json(&SidecarBuildOptions::default());

    for (label, text) in [
        ("to_json", expected_json.as_str()),
        ("to_text", expected_text.as_str()),
        ("sidecar", sidecar_json.as_str()),
    ] {
        assert!(
            !text.contains(secret_marker),
            "{label} leaked host directory marker:\n{text}"
        );
        assert!(
            !text.contains("C:\\") && !text.contains("C:/"),
            "{label} leaked Windows drive prefix:\n{text}"
        );
    }

    // Error messages on missing files/directories must also never leak host paths.
    let missing_hashes_path = root.join("nonexistent_only_hashes.txt");
    let err = load_only_hashes_file(&missing_hashes_path).expect_err("missing file must error");
    let err_str = err.to_string();
    assert!(!err_str.contains(secret_marker), "error leaked host path: {err_str}");
    assert!(
        !err_str.contains("C:\\") && !err_str.contains("C:/"),
        "error leaked drive prefix: {err_str}"
    );

    // Passing a directory to `load_only_hashes_file` must reject cleanly without leaking parent host paths.
    let dir_err = load_only_hashes_file(&native_dir).expect_err("directory must error");
    let dir_err_str = dir_err.to_string();
    assert!(
        !dir_err_str.contains(secret_marker),
        "directory error leaked parent host path: {dir_err_str}"
    );
    assert!(
        !dir_err_str.contains("C:\\") && !dir_err_str.contains("C:/"),
        "directory error leaked drive prefix: {dir_err_str}"
    );

    // Malformed manifest paths (traversal, drive prefix, UNC, NUL) must be rejected cleanly.
    for bad_path in [
        "../secret.bin",
        "native/../../secret.bin",
        "C:/Windows/win.ini",
        "\\\\server\\share\\shader.bin",
        "/etc/passwd",
        "",
    ] {
        let escaped = bad_path.replace('\\', "\\\\");
        let bad_manifest = format!(
            r#"{{"schema":"playgta6-pipeline-dump","schema_version":1,"native_stages":[{{"code_identity":"0x0000000000000001","stage":"compute","code_file":"{escaped}"}}]}}"#
        );
        assert!(
            matches!(
                parse_pipeline_dump_manifest(&bad_manifest),
                Err(Rdna2PackError::InvalidManifest(_))
            ),
            "malformed code_file '{bad_path}' must be rejected"
        );
    }

    let _ = fs::remove_dir_all(&root);
}
