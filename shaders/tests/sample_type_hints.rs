use naga::StorageFormat;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::fnv1a_64;
use playgta6_shaders::rdna2_pack::{
    Rdna2BlobInput, Rdna2PackOptions, SampleTypeHints, StorageFormatHints, pack_rdna2_blobs,
    parse_sample_type_hints,
};
use playgta6_shaders::rdna2_to_wgsl::{
    MrtOutputType, Rdna2StageOverride, WGPU_STORAGE_FORMAT_RGBA8_UNORM, WgslBindingSource,
};

fn enc_sopp(op: u8, simm16: u16) -> u32 {
    (0b1_0111_1111_u32 << 23) | (u32::from(op & 0x7F) << 16) | u32::from(simm16)
}

fn enc_sop1(op: u8, sdst: u8, ssrc0: u8) -> u32 {
    (0b1_0111_1101_u32 << 23)
        | (u32::from(sdst) << 16)
        | (u32::from(op) << 8)
        | u32::from(ssrc0)
}

fn enc_sop2(op: u8, sdst: u8, ssrc0: u8, ssrc1: u8) -> u32 {
    (0b10u32 << 30)
        | (u32::from(op & 0x7F) << 23)
        | (u32::from(sdst & 0x7F) << 16)
        | (u32::from(ssrc1) << 8)
        | u32::from(ssrc0)
}

fn enc_smem(op: u8, sdata: u8, sbase_pair: u8, soffset: u8, offset: i32) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg(op: u8, dmask: u8, dim: u8, vaddr: u8, vdata: u8, srsrc: u8, ssamp: u8) -> [u32; 2] {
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

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn assert_wgsl_roundtrip_valid(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl).unwrap_or_else(|err| {
        panic!(
            "WGSL failed Naga parse:\n{}\n\nWGSL:\n{wgsl}",
            err.emit_to_string(wgsl)
        )
    });
    Validator::new(ValidationFlags::all(), Capabilities::SHADER_FLOAT16_IN_FLOAT32)
        .validate(&module)
        .unwrap_or_else(|err| {
            panic!(
                "WGSL failed Naga validation:\n{}\n\nWGSL:\n{wgsl}",
                err.emit_to_string(wgsl)
            )
        });
}

fn has_storage_tex_decl(wgsl: &str, dim_suffix: &str, fmt_name: &str) -> bool {
    wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name},write>"))
        || wgsl.contains(&format!("texture_storage_{dim_suffix}<{fmt_name}, write>"))
}

/// Build a compute shader whose SRV texture (`image_load` or `image_sample_lz`) and UAV storage
/// texture (`image_store`) BOTH resolve to `cbv_indexed_resource_heap`.
fn cbv_heap_srv_and_uav_program(sampled: bool) -> Vec<u8> {
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // Table s4
        enc_sop1(0x03, 21, 0x80),
        enc_sop1(0x03, 22, 6),    // ResourceHeap s6
        enc_sop1(0x03, 23, 0x80),
        enc_sop1(0x03, 24, 8),    // SamplerHeap s8
        enc_sop1(0x03, 25, 0x80),
    ];
    // CBV V# @ Table(s4, 0x00) -> s[32:35] (sbase pair 16)
    words.extend_from_slice(&enc_smem(0x02, 32, 10, 0x7D, 0x00));

    // CbvIndexedResourceHeap SRV texture (cbv[0] << 5) -> s[40:47] (srsrc=10)
    words.extend_from_slice(&enc_smem(0x08, 36, 16, 0x7D, 0x00));
    words.push(enc_sop2(0x1E, 36, 36, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 40, 11, 36, 0));

    // CbvIndexedResourceHeap UAV storage texture (cbv[8] << 5) -> s[56:63] (srsrc=14)
    words.extend_from_slice(&enc_smem(0x08, 38, 16, 0x7D, 0x08));
    words.push(enc_sop2(0x1E, 38, 38, 128 + 5));
    words.extend_from_slice(&enc_smem(0x03, 56, 11, 38, 0));

    if sampled {
        // CbvIndexedSamplerHeap sampler (cbv[4] << 4) -> s[48:51] (ssamp=12)
        words.extend_from_slice(&enc_smem(0x08, 37, 16, 0x7D, 0x04));
        words.push(enc_sop2(0x1E, 37, 37, 128 + 4));
        words.extend_from_slice(&enc_smem(0x02, 48, 12, 37, 0));
        words.extend_from_slice(&enc_mimg(0x27, 0xF, 1, 0, 8, 10, 12)); // image_sample_lz v[8:11]
    } else {
        words.extend_from_slice(&enc_mimg(0x00, 0xF, 1, 0, 8, 10, 0)); // image_load v[8:11]
    }
    words.extend_from_slice(&enc_mimg(0x08, 0xF, 1, 0, 8, 14, 0)); // image_store v[8:11]
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

#[test]
fn cbv_indexed_resource_heap_sample_type_and_storage_format_hints_combine_and_validate() {
    let bytes = cbv_heap_srv_and_uav_program(false);
    let hash = fnv1a_64(&bytes);

    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_load.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain cbv_indexed_resource_heap pack succeeds");
    assert_eq!(plain.entries.len(), 1);
    let srv = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("SRV texture_2d");
    let uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV storage-texture");
    assert!(
        matches!(srv.source, Some(WgslBindingSource::CbvIndexedResourceHeap(_))),
        "expected CbvIndexedResourceHeap SRV, got {:?}",
        srv.source
    );
    assert!(
        matches!(uav.source, Some(WgslBindingSource::CbvIndexedResourceHeap(_))),
        "expected CbvIndexedResourceHeap UAV, got {:?}",
        uav.source
    );
    assert!(srv.sample_type.is_none());
    assert_eq!(uav.storage_format, Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM));
    assert!(plain.entries[0].wgsl.contains("texture_2d<f32>"));

    // Combine BOTH sample-type hint (`uint`) on SRV and storage-format hint (`r32uint`) on UAV.
    let sample_json = format!(
        r#"{{"version": 1, "hints": [{{"hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "sample_type": "uint", "format": "r16uint"}}]}}"#,
        srv.group, srv.binding
    );
    let sample_type_hints = parse_sample_type_hints(&sample_json).expect("valid sample hints");
    let mut storage_format_hints = StorageFormatHints::default();
    storage_format_hints.insert(hash, uav.group, uav.binding, StorageFormat::R32Uint);

    let packed = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_load.rdna2", bytes)
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            sample_type_hints,
            storage_format_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted cbv_indexed_resource_heap pack succeeds");
    assert_eq!(packed.entries.len(), 1);
    let wgsl = &packed.entries[0].wgsl;
    assert_wgsl_roundtrip_valid(wgsl);
    assert!(wgsl.contains("texture_2d<u32>"), "WGSL:\n{wgsl}");
    assert!(!wgsl.contains("texture_2d<f32>"), "WGSL:\n{wgsl}");
    assert!(wgsl.contains("bitcast<vec4<f32>>"), "WGSL:\n{wgsl}");
    assert!(has_storage_tex_decl(wgsl, "2d", "r32uint"), "WGSL:\n{wgsl}");

    let packed_srv = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("packed SRV");
    let packed_uav = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("packed UAV");
    assert_eq!(packed_srv.sample_type, Some("uint"));
    assert_eq!(packed_uav.storage_format, Some(14));
}

#[test]
fn cbv_indexed_resource_heap_sampled_texture_hint_lowers_to_point_load_and_validates() {
    let bytes = cbv_heap_srv_and_uav_program(true);
    let hash = fnv1a_64(&bytes);

    let plain = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_sample.rdna2", bytes.clone())
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions::default(),
    )
    .expect("plain sampled cbv-heap pack succeeds");
    let srv = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("SRV texture_2d");
    assert!(matches!(
        srv.source,
        Some(WgslBindingSource::CbvIndexedResourceHeap(_))
    ));
    assert!(plain.entries[0].wgsl.contains("textureSampleLevel("));

    let mut sample_type_hints = SampleTypeHints::default();
    sample_type_hints.insert(hash, srv.group, srv.binding, MrtOutputType::Sint);

    let packed = pack_rdna2_blobs(
        &[Rdna2BlobInput::new("cs_cbv_heap_sample.rdna2", bytes)
            .with_stage(Rdna2StageOverride::Compute)],
        &Rdna2PackOptions {
            sample_type_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("hinted sampled cbv-heap pack succeeds");
    let wgsl = &packed.entries[0].wgsl;
    assert_wgsl_roundtrip_valid(wgsl);
    assert!(wgsl.contains("texture_2d<i32>"), "WGSL:\n{wgsl}");
    assert!(!wgsl.contains("textureSample"), "WGSL:\n{wgsl}");
    assert!(wgsl.contains("textureLoad("), "WGSL:\n{wgsl}");
    assert!(wgsl.contains("bitcast<vec4<f32>>"), "WGSL:\n{wgsl}");
    let packed_srv = packed.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("packed SRV");
    assert_eq!(packed_srv.sample_type, Some("sint"));
}
