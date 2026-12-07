//! Integration tests for Wave 5 / R15 FSSM interstage metadata recovery (`#2419`):
//! 1. Duplicate `native_stages[]` preferring `b"FSSM"` `.meta` over slot-57 non-FSSM `.meta`.
//! 2. Graphics twin-link (`native_code_identity != embedded_code_identity`) and synthetic
//!    `DXBC -> DXIL -> XDAT (0x0d) -> XBCH v3 -> zlib-compressed FSSM` fallback.
//! 3. Negative guard rejecting unmatched FSSM `semantic_reg` without raw-location aliasing.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use playgta6_shaders::convert::{ShaderStage, fnv1a_64, format_shader_hash};
use playgta6_shaders::pack::read_pack;
use playgta6_shaders::rdna2_pack::{
    Rdna2PackError, Rdna2PackOptions, Rdna2StreamingOptions, pack_rdna2_manifest,
    pack_rdna2_manifest_streaming_to_file,
};
use playgta6_shaders::rdna2_to_wgsl::WgslStageParamInfo;

fn make_temp_dir(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "{prefix}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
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

fn enc_vintrp(op: u8, vdst: u8, attr: u8, attrchan: u8, vsrc: u8) -> u32 {
    (0b110010u32 << 26)
        | (u32::from(vdst) << 18)
        | (u32::from(op & 0x3) << 16)
        | (u32::from(attr & 0x3F) << 10)
        | (u32::from(attrchan & 0x3) << 8)
        | u32::from(vsrc)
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

/// Synthetic VS exporting `pos0` + `param<param_loc>` (and optionally an extra `v_mov` to vary
/// bytecode hash for twin-stage tests).
fn build_vs_exporting_param(param_loc: u8, salt_reg: Option<u8>) -> Vec<u8> {
    let mut words = vec![
        enc_vop1(0x01, 1, 242), // v_mov_b32 v1, 1.0
        enc_vop1(0x01, 2, 128), // v_mov_b32 v2, 0
    ];
    if let Some(r) = salt_reg {
        words.push(enc_vop1(0x01, r, 243)); // v_mov_b32 v<r>, -1.0
    }
    words.extend_from_slice(&enc_exp(12, 0xF, false, false, false, [1, 2, 2, 1])); // pos0
    words.extend_from_slice(&enc_exp(
        32 + param_loc,
        0xF,
        false,
        true,
        false,
        [1, 2, 1, 2],
    ));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

/// Synthetic PS interpolating `attr<attr_loc>.xy` and exporting `mrt0`.
fn build_ps_reading_attr(attr_loc: u8, salt_reg: Option<u8>) -> Vec<u8> {
    let mut words = vec![
        enc_vintrp(0, 2, attr_loc, 0, 0),
        enc_vintrp(1, 2, attr_loc, 0, 1),
        enc_vintrp(0, 3, attr_loc, 1, 0),
        enc_vintrp(1, 3, attr_loc, 1, 1),
    ];
    if let Some(r) = salt_reg {
        words.push(enc_vop1(0x01, r, 242));
    }
    words.extend_from_slice(&enc_exp(0, 0xF, false, true, true, [2, 3, 2, 3]));
    words.push(enc_sopp(0x01, 0)); // s_endpgm
    words_to_bytes(&words)
}

/// Non-FSSM slot-57 `.meta` payload (`b"\x02\x00\x00\x00"` header, matching live game dumps).
fn build_slot57_non_fssm_meta(len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len.max(16)];
    out[0..4].copy_from_slice(&2u32.to_le_bytes());
    out[4..8].copy_from_slice(&0x10u32.to_le_bytes());
    out
}

/// Valid Xbox Series `FSSM` v0x101 blob with optional VS outputs `(semantic_reg, location)` and/or
/// PS inputs `(semantic_reg, mask, location)`.
fn build_fssm_blob(vs_outputs: &[(u8, u8)], ps_inputs: &[(u8, u8, u8)]) -> Vec<u8> {
    const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
    let mut pl = vec![0u8; 0x600];
    pl[0..8].copy_from_slice(&6u64.to_le_bytes());
    for slot_off in [0x08usize, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60] {
        pl[slot_off..slot_off + 8].copy_from_slice(&ABSENT.to_le_bytes());
    }

    if !vs_outputs.is_empty() {
        let vs_rec = 0x80usize;
        pl[0x28..0x30].copy_from_slice(&(vs_rec as u64).to_le_bytes());
        let ext = vs_rec + 0x54;
        for (i, &(sem, loc)) in vs_outputs.iter().enumerate() {
            let off = ext + 0xc8 + i * 6;
            pl[off..off + 6].copy_from_slice(&[6, sem, loc, 0x0F, 0, 0]);
        }
        pl[ext + 0x188..ext + 0x18c].copy_from_slice(&(vs_outputs.len() as u32).to_le_bytes());
    }

    if !ps_inputs.is_empty() {
        let ps_rec = 0x300usize;
        pl[0x30..0x38].copy_from_slice(&(ps_rec as u64).to_le_bytes());
        let ext = ps_rec + 0x54;
        for (i, &(sem, mask, attr)) in ps_inputs.iter().enumerate() {
            let off = ext + 0x24 + i * 8;
            pl[off..off + 8].copy_from_slice(&[6, sem, mask, attr, 0, 0, sem, 2]);
        }
        pl[ext + 0x124..ext + 0x128].copy_from_slice(&(ps_inputs.len() as u32).to_le_bytes());
    }

    let mut out = Vec::with_capacity(16 + pl.len());
    out.extend_from_slice(b"FSSM");
    out.extend_from_slice(&0x101u32.to_le_bytes());
    out.extend_from_slice(&(pl.len() as u64).to_le_bytes());
    out.extend_from_slice(&pl);
    out
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + u32::from(byte)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

/// Minimal RFC-1950 zlib stream wrapping `payload` using fixed-Huffman LZ77 run-length encoding
/// for repeated zero runs + literals (exercises non-stored DEFLATE decompression cleanly).
fn zlib_compress_fixed_huffman(payload: &[u8]) -> Vec<u8> {
    struct BitWriter {
        buf: Vec<u8>,
        cur: u8,
        bits: u8,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                buf: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }
        fn put_lsb(&mut self, mut val: u32, count: u8) {
            for _ in 0..count {
                self.cur |= ((val & 1) as u8) << self.bits;
                val >>= 1;
                self.bits += 1;
                if self.bits == 8 {
                    self.buf.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }
        fn put_msb(&mut self, val: u32, count: u8) {
            for i in (0..count).rev() {
                self.put_lsb((val >> i) & 1, 1);
            }
        }
        fn emit_fixed_sym(&mut self, sym: u16) {
            match sym {
                0..=143 => self.put_msb(0x30 + u32::from(sym), 8),
                144..=255 => self.put_msb(0x190 + u32::from(sym - 144), 9),
                256..=279 => self.put_msb(u32::from(sym - 256), 7),
                280..=287 => self.put_msb(0xC0 + u32::from(sym - 280), 8),
                _ => unreachable!(),
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.buf.push(self.cur);
            }
            self.buf
        }
    }

    let mut bw = BitWriter::new();
    bw.put_lsb(1, 1); // BFINAL = 1
    bw.put_lsb(1, 2); // BTYPE = 1 (fixed Huffman)

    let mut i = 0usize;
    while i < payload.len() {
        // Compress runs of >= 3 identical bytes using dist=1 LZ77 back-reference.
        if i > 0 {
            let prev = payload[i - 1];
            let mut run = 0usize;
            while i + run < payload.len() && payload[i + run] == prev && run < 10 {
                run += 1;
            }
            if run >= 3 {
                bw.emit_fixed_sym((257 + (run - 3)) as u16); // length 3..=10 (0 extra bits)
                bw.put_msb(0, 5); // distance code 0 -> dist = 1 (0 extra bits)
                i += run;
                continue;
            }
        }
        bw.emit_fixed_sym(u16::from(payload[i]));
        i += 1;
    }
    bw.emit_fixed_sym(256); // EOB

    let mut out = vec![0x78u8, 0x9cu8];
    out.extend_from_slice(&bw.finish());
    out.extend_from_slice(&adler32(payload).to_be_bytes());
    out
}

/// Build a synthetic DXBC container containing a `DXIL` chunk with `XDAT -> kind 0x0d -> XBCH v3`
/// wrapping a zlib-compressed `FSSM` payload (matching `xbox_embedded_native.cpp:178-254`).
fn build_dxbc_with_xdat_fssm(fssm_payload: &[u8]) -> Vec<u8> {
    let compressed = zlib_compress_fixed_huffman(fssm_payload);

    let mut xbch = Vec::with_capacity(0x18 + compressed.len());
    xbch.extend_from_slice(b"XBCH");
    xbch.extend_from_slice(&3u32.to_le_bytes()); // version 3
    xbch.extend_from_slice(&(compressed.len() as u64).to_le_bytes()); // packed
    xbch.extend_from_slice(&(fssm_payload.len() as u64).to_le_bytes()); // unpacked
    xbch.extend_from_slice(&compressed);

    // DXIL chunk payload: 24-byte DxilProgramHeader + XDAT header (12 bytes) + 2 entries (24 bytes)
    // (entry 0: distractor kind 0x01; entry 1: native kind 0x0d pointing to XBCH).
    let mut dxil = vec![0u8; 0x18];
    dxil.extend_from_slice(b"XDAT");
    dxil.extend_from_slice(&2u32.to_le_bytes()); // count = 2
    dxil.extend_from_slice(&0u32.to_le_bytes()); // reserved
    let xbch_off = (0x18 + 12 + 2 * 12) as u32;
    // Entry 0: distractor non-native kind
    dxil.extend_from_slice(&0x01u32.to_le_bytes());
    dxil.extend_from_slice(&0u32.to_le_bytes());
    dxil.extend_from_slice(&0u32.to_le_bytes());
    // Entry 1: kind 0x0d (native XBCH)
    dxil.extend_from_slice(&0x0du32.to_le_bytes());
    dxil.extend_from_slice(&xbch_off.to_le_bytes());
    dxil.extend_from_slice(&(xbch.len() as u32).to_le_bytes());
    dxil.extend_from_slice(&xbch);

    // DXBC container: 32-byte header + 1 chunk offset (4 bytes) + DXIL chunk header (8 bytes) + payload.
    let chunk_off = 36u32;
    let total_size = chunk_off + 8 + dxil.len() as u32;
    let mut dxbc = Vec::with_capacity(total_size as usize);
    dxbc.extend_from_slice(b"DXBC");
    dxbc.extend_from_slice(&[0u8; 16]); // digest
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // version
    dxbc.extend_from_slice(&total_size.to_le_bytes());
    dxbc.extend_from_slice(&1u32.to_le_bytes()); // part count
    dxbc.extend_from_slice(&chunk_off.to_le_bytes());
    dxbc.extend_from_slice(b"DXIL");
    dxbc.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    dxbc.extend_from_slice(&dxil);
    dxbc
}

#[test]
fn duplicate_native_stages_prefers_fssm_meta_over_slot57_non_fssm_in_batch_and_streaming() {
    let root = make_temp_dir("playgta6_fssm_dup_stages");
    let native = root.join("native");
    fs::create_dir_all(&native).unwrap();

    let vs_bytes = build_vs_exporting_param(5, None);
    let ps_bytes = build_ps_reading_attr(7, None);
    let vs_hash = fnv1a_64(&vs_bytes);
    let ps_hash = fnv1a_64(&ps_bytes);
    let vs_hex = format_shader_hash(vs_hash);
    let ps_hex = format_shader_hash(ps_hash);

    fs::write(native.join("vs.bin"), &vs_bytes).unwrap();
    fs::write(native.join("ps.bin"), &ps_bytes).unwrap();
    fs::write(native.join("vs_slot57.meta"), build_slot57_non_fssm_meta(784)).unwrap();
    fs::write(native.join("ps_slot57.meta"), build_slot57_non_fssm_meta(912)).unwrap();
    // FSSM maps semantic_reg=3: VS exports param5, PS reads attr7.
    fs::write(native.join("vs_fssm.meta"), build_fssm_blob(&[(3, 5)], &[])).unwrap();
    fs::write(
        native.join("ps_fssm.meta"),
        build_fssm_blob(&[], &[(3, 0x3, 7)]),
    )
    .unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_hex}", "stage": "vertex", "code_file": "native/vs.bin", "metadata_file": "native/vs_slot57.meta"}},
    {{"code_identity": "{ps_hex}", "stage": "pixel", "code_file": "native/ps.bin", "metadata_file": "native/ps_slot57.meta"}},
    {{"code_identity": "{vs_hex}", "stage": "vertex", "code_file": "native/vs.bin", "metadata_file": "native/vs_fssm.meta"}},
    {{"code_identity": "{ps_hex}", "stage": "pixel", "code_file": "native/ps.bin", "metadata_file": "native/ps_fssm.meta"}}
  ],
  "dxil": [],
  "pipelines": [
    {{"vs": {{"native_code_identity": "{vs_hex}"}}, "ps": {{"native_code_identity": "{ps_hex}"}}}}
  ],
  "compute_pipelines": []
}}"#
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    // Batch packer (strict mode)
    let batch_res = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("batch strict pack must succeed once FSSM metadata is recovered from duplicate entry");
    assert_eq!(batch_res.summary.manifest_duplicates_skipped, 2);
    assert_eq!(batch_res.summary.translated_ok, 2);

    let batch_vs_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_hash)
        .expect("VS entry summary");
    assert_eq!(
        batch_vs_sum.vs_outputs,
        vec![WgslStageParamInfo {
            semantic_reg: 3,
            location: 5,
            mask: None,
        }]
    );
    let batch_ps_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == ps_hash)
        .expect("PS entry summary");
    assert_eq!(
        batch_ps_sum.ps_inputs,
        vec![WgslStageParamInfo {
            semantic_reg: 3,
            location: 7,
            mask: Some(0x3),
        }]
    );

    let batch_vs_wgsl = &batch_res
        .entries
        .iter()
        .find(|e| e.hash == vs_hash)
        .expect("VS WGSL entry")
        .wgsl;
    assert!(
        batch_vs_wgsl.contains("@location(5)"),
        "VS should export real param5:\n{batch_vs_wgsl}"
    );
    assert!(
        !batch_vs_wgsl.contains("@location(7)"),
        "VS must NOT synthesize param7 when FSSM maps attr7 -> param5:\n{batch_vs_wgsl}"
    );

    // Streaming packer (strict mode)
    let out_pack = root.join("streaming.wgsl.pack");
    let stream_res = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_pack,
        &Rdna2StreamingOptions::default(),
    )
    .expect("streaming strict pack must succeed identically");
    assert_eq!(stream_res.summary.manifest_duplicates_skipped, 2);
    assert_eq!(stream_res.summary.translated_ok, 2);

    let stream_vs_sum = stream_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_hash)
        .expect("streaming VS entry summary");
    assert_eq!(stream_vs_sum.vs_outputs, batch_vs_sum.vs_outputs);
    let stream_ps_sum = stream_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == ps_hash)
        .expect("streaming PS entry summary");
    assert_eq!(stream_ps_sum.ps_inputs, batch_ps_sum.ps_inputs);

    let stream_bytes = fs::read(&out_pack).unwrap();
    assert_eq!(stream_bytes, batch_res.pack_bytes);
    let decoded = read_pack(&stream_bytes).expect("streaming pack decodes");
    let stream_vs_wgsl = &decoded
        .entries
        .iter()
        .find(|e| e.hash == vs_hash)
        .expect("streaming VS WGSL")
        .wgsl;
    assert!(!stream_vs_wgsl.contains("@location(7)"));

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn graphics_twin_link_and_dxbc_xdat_xbch_v3_fssm_fallback_recover_interstage_metadata() {
    let root = make_temp_dir("playgta6_fssm_twin_and_dxbc");
    let native = root.join("native");
    let dxil_dir = root.join("dxil");
    fs::create_dir_all(&native).unwrap();
    fs::create_dir_all(&dxil_dir).unwrap();

    // --- Part A: Graphics twin-link (native_code_identity != embedded_code_identity) ---
    let vs_twin_native = build_vs_exporting_param(5, None);
    let vs_twin_embedded = build_vs_exporting_param(5, Some(7));
    let ps_twin_native = build_ps_reading_attr(7, None);
    let ps_twin_embedded = build_ps_reading_attr(7, Some(7));

    let vs_tn_id = fnv1a_64(&vs_twin_native);
    let vs_te_id = fnv1a_64(&vs_twin_embedded);
    let ps_tn_id = fnv1a_64(&ps_twin_native);
    let ps_te_id = fnv1a_64(&ps_twin_embedded);

    // --- Part B: DXBC XDAT (0x0d) -> XBCH v3 -> zlib-compressed FSSM fallback ---
    let vs_dxbc_native = build_vs_exporting_param(5, Some(8));
    let ps_dxbc_native = build_ps_reading_attr(7, Some(8));
    let vs_dn_id = fnv1a_64(&vs_dxbc_native);
    let ps_dn_id = fnv1a_64(&ps_dxbc_native);

    fs::write(native.join("vs_tn.bin"), &vs_twin_native).unwrap();
    fs::write(native.join("vs_te.bin"), &vs_twin_embedded).unwrap();
    fs::write(native.join("ps_tn.bin"), &ps_twin_native).unwrap();
    fs::write(native.join("ps_te.bin"), &ps_twin_embedded).unwrap();
    fs::write(native.join("vs_dn.bin"), &vs_dxbc_native).unwrap();
    fs::write(native.join("ps_dn.bin"), &ps_dxbc_native).unwrap();

    // Slot-57 non-FSSM `.meta` on all native stages.
    for name in ["vs_tn.meta", "ps_tn.meta", "vs_dn.meta", "ps_dn.meta"] {
        fs::write(native.join(name), build_slot57_non_fssm_meta(800)).unwrap();
    }
    // Embedded twins carry FSSM `.meta` (semantic_reg=4: VS param5 <-> PS attr7).
    fs::write(native.join("vs_te.meta"), build_fssm_blob(&[(4, 5)], &[])).unwrap();
    fs::write(
        native.join("ps_te.meta"),
        build_fssm_blob(&[], &[(4, 0x3, 7)]),
    )
    .unwrap();

    // DXBC containers carry XDAT (0x0d) -> XBCH v3 -> zlib-compressed FSSM (semantic_reg=6: VS param5 <-> PS attr7).
    let vs_dxbc_bytes = build_dxbc_with_xdat_fssm(&build_fssm_blob(&[(6, 5)], &[]));
    let ps_dxbc_bytes = build_dxbc_with_xdat_fssm(&build_fssm_blob(&[], &[(6, 0x3, 7)]));
    fs::write(dxil_dir.join("vs_dx.dxbc"), &vs_dxbc_bytes).unwrap();
    fs::write(dxil_dir.join("ps_dx.dxbc"), &ps_dxbc_bytes).unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_tn}", "stage": "vertex", "code_file": "native/vs_tn.bin", "metadata_file": "native/vs_tn.meta"}},
    {{"code_identity": "{vs_te}", "stage": "vertex", "code_file": "native/vs_te.bin", "metadata_file": "native/vs_te.meta"}},
    {{"code_identity": "{ps_tn}", "stage": "pixel", "code_file": "native/ps_tn.bin", "metadata_file": "native/ps_tn.meta"}},
    {{"code_identity": "{ps_te}", "stage": "pixel", "code_file": "native/ps_te.bin", "metadata_file": "native/ps_te.meta"}},
    {{"code_identity": "{vs_dn}", "stage": "vertex", "code_file": "native/vs_dn.bin", "metadata_file": "native/vs_dn.meta"}},
    {{"code_identity": "{ps_dn}", "stage": "pixel", "code_file": "native/ps_dn.bin", "metadata_file": "native/ps_dn.meta"}}
  ],
  "dxil": [
    {{"identity": "0x000000000000d001", "file": "dxil/vs_dx.dxbc"}},
    {{"identity": "0x000000000000d002", "file": "dxil/ps_dx.dxbc"}}
  ],
  "pipelines": [
    {{
      "vs": {{"native_code_identity": "{vs_tn}", "embedded_code_identity": "{vs_te}"}},
      "ps": {{"native_code_identity": "{ps_tn}", "embedded_code_identity": "{ps_te}"}}
    }},
    {{
      "vs": {{"dxil_identity": "0x000000000000d001", "native_code_identity": "{vs_dn}"}},
      "ps": {{"dxil_identity": "0x000000000000d002", "native_code_identity": "{ps_dn}"}}
    }}
  ],
  "compute_pipelines": []
}}"#,
        vs_tn = format_shader_hash(vs_tn_id),
        vs_te = format_shader_hash(vs_te_id),
        ps_tn = format_shader_hash(ps_tn_id),
        ps_te = format_shader_hash(ps_te_id),
        vs_dn = format_shader_hash(vs_dn_id),
        ps_dn = format_shader_hash(ps_dn_id),
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, manifest_json).unwrap();

    let batch_res = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("both graphics twin-link and DXBC XDAT->XBCH FSSM fallback must succeed");

    // Verify twin-linked native VS & PS recovered semantic_reg=4.
    let vs_tn_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_tn_id)
        .expect("twin native VS");
    assert_eq!(
        vs_tn_sum.vs_outputs,
        vec![WgslStageParamInfo {
            semantic_reg: 4,
            location: 5,
            mask: None,
        }]
    );
    let ps_tn_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == ps_tn_id)
        .expect("twin native PS");
    assert_eq!(
        ps_tn_sum.ps_inputs,
        vec![WgslStageParamInfo {
            semantic_reg: 4,
            location: 7,
            mask: Some(0x3),
        }]
    );

    // Verify DXBC XDAT->XBCH fallback recovered semantic_reg=6.
    let vs_dn_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == vs_dn_id)
        .expect("DXBC fallback VS");
    assert_eq!(
        vs_dn_sum.vs_outputs,
        vec![WgslStageParamInfo {
            semantic_reg: 6,
            location: 5,
            mask: None,
        }]
    );
    let ps_dn_sum = batch_res
        .summary
        .entries
        .iter()
        .find(|e| e.hash_fnv1a64 == ps_dn_id)
        .expect("DXBC fallback PS");
    assert_eq!(
        ps_dn_sum.ps_inputs,
        vec![WgslStageParamInfo {
            semantic_reg: 6,
            location: 7,
            mask: Some(0x3),
        }]
    );

    for id in [vs_tn_id, vs_dn_id] {
        let wgsl = &batch_res
            .entries
            .iter()
            .find(|e| e.hash == id)
            .expect("VS entry")
            .wgsl;
        assert!(wgsl.contains("@location(5)"));
        assert!(!wgsl.contains("@location(7)"));
    }

    // Verify streaming packer matches bit-for-bit.
    let out_pack = root.join("streaming.wgsl.pack");
    let stream_res = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_pack,
        &Rdna2StreamingOptions::default(),
    )
    .expect("streaming pack succeeds for twin-link and DXBC fallback");
    assert_eq!(stream_res.summary.translated_ok, 6);
    assert_eq!(fs::read(&out_pack).unwrap(), batch_res.pack_bytes);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn unmatched_fssm_semantic_reg_is_rejected_without_raw_location_aliasing() {
    let root = make_temp_dir("playgta6_fssm_unmatched_semantic");
    let native = root.join("native");
    fs::create_dir_all(&native).unwrap();

    // VS exports param2 (semantic_reg=2); PS reads attr2 (semantic_reg=9, absent from VS FSSM!).
    let vs_bytes = build_vs_exporting_param(2, None);
    let ps_bytes = build_ps_reading_attr(2, None);
    let vs_hash = fnv1a_64(&vs_bytes);
    let ps_hash = fnv1a_64(&ps_bytes);
    let vs_hex = format_shader_hash(vs_hash);
    let ps_hex = format_shader_hash(ps_hash);

    fs::write(native.join("vs.bin"), &vs_bytes).unwrap();
    fs::write(native.join("ps.bin"), &ps_bytes).unwrap();
    fs::write(native.join("vs.meta"), build_fssm_blob(&[(2, 2)], &[])).unwrap();
    fs::write(native.join("ps.meta"), build_fssm_blob(&[], &[(9, 0x3, 2)])).unwrap();

    let manifest_json = format!(
        r#"{{
  "schema": "playgta6-pipeline-dump",
  "schema_version": 1,
  "native_stages": [
    {{"code_identity": "{vs_hex}", "stage": "vertex", "code_file": "native/vs.bin", "metadata_file": "native/vs.meta"}},
    {{"code_identity": "{ps_hex}", "stage": "pixel", "code_file": "native/ps.bin", "metadata_file": "native/ps.meta"}}
  ],
  "dxil": [],
  "pipelines": [
    {{"vs": {{"native_code_identity": "{vs_hex}"}}, "ps": {{"native_code_identity": "{ps_hex}"}}}}
  ],
  "compute_pipelines": []
}}"#
    );
    let manifest_path = root.join("manifest.json");
    fs::write(&manifest_path, &manifest_json).unwrap();

    // Strict batch pack MUST reject rather than aliasing raw ps_loc==2 onto unrelated VS semantic 2.
    let err = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect_err("strict batch pack must reject unmatched FSSM semantic_reg=9");
    match err {
        Rdna2PackError::ShaderFailed {
            code_identity,
            stage,
            reason,
        } => {
            assert_eq!(code_identity, Some(vs_hash));
            assert_eq!(stage, Some(ShaderStage::Vertex));
            assert!(
                reason.contains("missing locations {2}"),
                "unexpected failure reason: {reason}"
            );
        }
        other => panic!("expected ShaderFailed for unmatched FSSM semantic, got: {other:?}"),
    }

    // Strict streaming pack MUST also reject identically.
    let out_pack = root.join("streaming.wgsl.pack");
    let stream_err = pack_rdna2_manifest_streaming_to_file(
        &manifest_path,
        &out_pack,
        &Rdna2StreamingOptions::default(),
    )
    .expect_err("strict streaming pack must reject unmatched FSSM semantic_reg=9");
    assert!(matches!(stream_err, Rdna2PackError::ShaderFailed { .. }));

    // Best-effort mode records the VS as failed and still packs the PS cleanly.
    let best_effort = pack_rdna2_manifest(
        &manifest_path,
        &Rdna2PackOptions {
            best_effort: true,
            ..Default::default()
        },
    )
    .expect("best-effort pack records offending VS as failure");
    assert_eq!(best_effort.summary.failed, 1);
    assert_eq!(best_effort.summary.failures[0].code_identity, Some(vs_hash));

    // Contrast: when VS has NO FSSM table (empty vs_outputs), identity fallback at location 2 stays valid.
    fs::write(native.join("vs.meta"), build_slot57_non_fssm_meta(784)).unwrap();
    let fallback_ok = pack_rdna2_manifest(&manifest_path, &Rdna2PackOptions::default())
        .expect("when VS lacks FSSM params, identity fallback on location 2 must remain accepted");
    assert_eq!(fallback_ok.summary.translated_ok, 2);

    let _ = fs::remove_dir_all(&root);
}
