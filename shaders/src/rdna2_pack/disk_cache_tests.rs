//! Per-shader disk cache (`disk_cache.rs`, ROADMAP B1): hit/miss, exact round-trip, and
//! invalidation on translator, option and hint changes.

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset, DynHeapBinding,
    LaneIndexedHeapSource, MrtOutputType, Rdna2StageOverride, Rdna2TranslateOptions,
    StageDynHeap, WgslBindingInfo, WgslBindingSource,
};
use crate::reflect::{
    RoPackEntry, SidecarBindingKind, SidecarBindingSource, StSpillEntry, StageRoPack,
    StageStSpill,
};

use super::disk_cache::{
    ShaderDiskCache, StageTranslation, decode_entry, encode_entry, translate_stage_cached,
};
use super::tests::{
    build_fullscreen_triangle_vs_rdna2, build_minimal_compute_rdna2,
    build_textured_splash_ps_rdna2, make_temp_dir,
};
use super::{Rdna2BlobInput, Rdna2PackOptions, pack_rdna2_blobs};

const FP_A: &str = "0123456789abcdef0123456789abcdef";
const FP_B: &str = "fedcba9876543210fedcba9876543210";

fn compute_opts() -> Rdna2TranslateOptions {
    Rdna2TranslateOptions { stage: Rdna2StageOverride::Compute, ..Default::default() }
}

fn validated(t: StageTranslation) -> Box<super::batch::TranslatedStageData> {
    match t {
        StageTranslation::Validated(d) => d,
        _ => panic!("expected a validated translation"),
    }
}

fn test_blobs() -> Vec<Rdna2BlobInput> {
    vec![
        Rdna2BlobInput::new("vs_0000000000009001.rdna2", build_fullscreen_triangle_vs_rdna2()),
        Rdna2BlobInput::new("ps_0000000000009002.rdna2", build_textured_splash_ps_rdna2()),
        Rdna2BlobInput::new("cs_0000000000009003.rdna2", build_minimal_compute_rdna2()),
    ]
}

#[test]
fn warm_pack_hits_every_stage_and_is_byte_identical_to_cold_and_uncached() {
    let root = make_temp_dir("pg6_shader_cache_pack");
    let blobs = test_blobs();
    let uncached = pack_rdna2_blobs(&blobs, &Rdna2PackOptions::default()).expect("uncached pack");

    let run = || {
        let cache = Arc::new(ShaderDiskCache::open_with_fingerprint(&root, FP_A).unwrap());
        let options = Rdna2PackOptions { shader_cache: Some(cache.clone()), ..Default::default() };
        let result = pack_rdna2_blobs(&blobs, &options).expect("cached pack");
        (result, cache.stats())
    };
    let (cold, cold_stats) = run();
    assert_eq!((cold_stats.hits, cold_stats.misses, cold_stats.writes), (0, 3, 3));
    let (warm, warm_stats) = run();
    assert_eq!((warm_stats.hits, warm_stats.misses, warm_stats.writes), (3, 0, 0));

    assert_eq!(cold.pack_bytes, uncached.pack_bytes);
    assert_eq!(warm.pack_bytes, cold.pack_bytes);
    assert_eq!(warm.summary, cold.summary);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn translator_change_misses_and_prunes_the_old_fingerprint() {
    let root = make_temp_dir("pg6_shader_cache_fp");
    let bytes = build_minimal_compute_rdna2();
    let opts = compute_opts();

    let a = ShaderDiskCache::open_with_fingerprint(&root, FP_A).unwrap();
    validated(translate_stage_cached(Some(&a), &bytes, &opts, None, None, None, None, false));
    assert_eq!(a.stats().writes, 1);
    assert!(root.join(FP_A).is_dir());

    let b = ShaderDiskCache::open_with_fingerprint(&root, FP_B).unwrap();
    assert!(!root.join(FP_A).exists(), "stale translator cache must be removed");
    assert_ne!(
        a.key(&bytes, &opts, None, None, None, false),
        b.key(&bytes, &opts, None, None, None, false)
    );
    validated(translate_stage_cached(Some(&b), &bytes, &opts, None, None, None, None, false));
    assert_eq!((b.stats().hits, b.stats().misses), (0, 1));
    validated(translate_stage_cached(Some(&b), &bytes, &opts, None, None, None, None, false));
    assert_eq!((b.stats().hits, b.stats().misses), (1, 1));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn hint_option_and_code_changes_change_the_key() {
    let root = make_temp_dir("pg6_shader_cache_key");
    let cache = ShaderDiskCache::open_with_fingerprint(&root, FP_A).unwrap();
    let bytes = build_minimal_compute_rdna2();
    let opts = compute_opts();
    let base = cache.key(&bytes, &opts, None, None, None, false);
    assert_eq!(base, cache.key(&bytes, &opts, None, None, None, false));
    assert_ne!(base, cache.key(&bytes, &opts, None, None, None, true));

    let uint: BTreeMap<(u32, u32), MrtOutputType> = [((0, 1), MrtOutputType::Uint)].into();
    let sint: BTreeMap<(u32, u32), MrtOutputType> = [((0, 1), MrtOutputType::Sint)].into();
    let k_uint = cache.key(&bytes, &opts, Some(&uint), None, None, false);
    let k_sint = cache.key(&bytes, &opts, Some(&sint), None, None, false);
    assert_ne!(base, k_uint);
    assert_ne!(k_uint, k_sint);
    assert_ne!(base, cache.key(&bytes, &opts, Some(&BTreeMap::new()), None, None, false));

    let native = Rdna2TranslateOptions { dyn_heap: true, ..compute_opts() };
    assert_ne!(base, cache.key(&bytes, &native, None, None, None, false));
    // ROADMAP S4: IR-opt bisect settings must not share cached outputs.
    let mut no_opt = compute_opts();
    no_opt.bisect.ir_opt.disable_all = true;
    let mut no_hoist = compute_opts();
    no_hoist.bisect.ir_opt.disabled_passes = ["ro_hoist".to_string()].into();
    let mut no_minify = compute_opts();
    no_minify.bisect.no_wgsl_minify = true;
    let keys = [&no_opt, &no_hoist, &no_minify].map(|o| cache.key(&bytes, o, None, None, None, false));
    assert!(keys.iter().all(|k| *k != base) && keys[0] != keys[1] && keys[1] != keys[2]);
    let mut other = bytes.clone();
    *other.last_mut().unwrap() ^= 1;
    assert_ne!(base, cache.key(&other, &opts, None, None, None, false));
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn corrupt_or_foreign_entries_are_misses_and_get_rewritten() {
    let root = make_temp_dir("pg6_shader_cache_corrupt");
    let cache = ShaderDiskCache::open_with_fingerprint(&root, FP_A).unwrap();
    let bytes = build_minimal_compute_rdna2();
    let opts = compute_opts();
    let fresh = validated(translate_stage_cached(Some(&cache), &bytes, &opts, None, None, None, None, false));
    let key = cache.key(&bytes, &opts, None, None, None, false);
    let name = format!("{key:032x}");
    let file = root.join(FP_A).join(&name[..2]).join(format!("{name}.bin"));
    let good = fs::read(&file).unwrap();

    assert!(decode_entry(&good, key).is_some());
    assert!(decode_entry(&good, key ^ 1).is_none(), "entry stored under another key");
    assert!(decode_entry(&good[..good.len() - 1], key).is_none(), "truncated");
    let mut flipped = good.clone();
    flipped[40] ^= 0x55;
    assert!(decode_entry(&flipped, key).is_none(), "checksum mismatch");

    fs::write(&file, &good[..good.len() / 2]).unwrap();
    let again = validated(translate_stage_cached(Some(&cache), &bytes, &opts, None, None, None, None, false));
    assert_eq!(format!("{again:?}"), format!("{fresh:?}"));
    assert_eq!(cache.stats().writes, 2);
    assert_eq!(fs::read(&file).unwrap(), good);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn every_reflection_field_round_trips_exactly() {
    let bytes = build_minimal_compute_rdna2();
    let mut data = validated(translate_stage_cached(None, &bytes, &compute_opts(), None, None, None, None, false));

    let cbv = CbvDwordSource {
        cbv: CbvRefSource::Table { user_sgpr: 2, table_byte_offset: 64 },
        byte_offset: 8,
        bit_offset: 4,
        mask: 0xff,
        index_offset: Some(CbvRootIndexOffset { user_sgpr: 3, stride: 4 }),
    };
    let heap = CbvIndexedHeapSource {
        cbv: CbvRefSource::RootConstants { user_sgpr: 1 },
        byte_offset: 4,
        shift: 2,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: None,
    };
    let lane = LaneIndexedHeapSource { max_count: 64, shift: 1, stride: 32, window_base: Some(cbv) };
    let wgsl_sources = [
        WgslBindingSource::Table { user_sgpr: 1, table_byte_offset: 32 },
        WgslBindingSource::RootConstants { user_sgpr: 4 },
        WgslBindingSource::RootDescriptor { user_sgpr: 5, table_byte_offset: Some(16) },
        WgslBindingSource::StaticSampler { index: 2 },
        WgslBindingSource::InlineSampler { sdwords: [1, 2, 3, 4] },
        WgslBindingSource::SamplerHeap { base_user_sgpr: 1, stride: 16, index_user_sgpr: 2, index_shift: 3 },
        WgslBindingSource::ResourceHeap { base_user_sgpr: 4, stride: 32, index_user_sgpr: 5, index_shift: 6 },
        WgslBindingSource::CbvIndexedResourceHeap(heap),
        WgslBindingSource::CbvIndexedSamplerHeap(heap),
        WgslBindingSource::Cbv2IndexedResourceHeap { heap, cbv_index_offset: cbv, cbv_index_stride: 4 },
        WgslBindingSource::Cbv2IndexedSamplerHeap { heap, cbv_index_offset: cbv, cbv_index_stride: 8 },
        WgslBindingSource::LaneIndexedResourceHeap(lane),
        WgslBindingSource::LaneIndexedSamplerHeap(lane),
        WgslBindingSource::LaneIndexedResourceHeapWithCbvOffset { heap: lane, cbv_index_offset: cbv, cbv_index_stride: 4 },
        WgslBindingSource::LaneIndexedSamplerHeapWithCbvOffset { heap: lane, cbv_index_offset: cbv, cbv_index_stride: 8 },
        WgslBindingSource::RoPack,
        WgslBindingSource::StSpill,
        WgslBindingSource::CubeArrayLut,
        WgslBindingSource::SbufStrideTable,
        WgslBindingSource::TexBankLut(crate::reflect::TexBankKind::Tex2d),
        WgslBindingSource::TexBankSlot { kind: crate::reflect::TexBankKind::Depth2dArray, slot: 7 },
        WgslBindingSource::IndexChain("chain_tag"),
        WgslBindingSource::DynHeap(DynHeapBinding::Arena),
    ];
    data.bindings = wgsl_sources
        .iter()
        .enumerate()
        .map(|(i, src)| WgslBindingInfo {
            group: 1,
            binding: i as u32,
            kind: "texture",
            name: format!("t{i}"),
            view_dimension: Some("2d-array"),
            storage_format: Some(22),
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: None,
            source: Some(*src),
            unresolved_reason: Some("dynamic_offset_unbounded"),
            sample_type: Some("uint"),
        })
        .collect();
    let mut sidecar_sources: Vec<SidecarBindingSource> =
        wgsl_sources.iter().map(|s| SidecarBindingSource::from(*s)).collect();
    sidecar_sources.push(SidecarBindingSource::RtArena);
    sidecar_sources.push(SidecarBindingSource::Unresolved { reason: Some("why".into()) });
    sidecar_sources.push(SidecarBindingSource::Unresolved { reason: None });
    data.ro_pack = Some(StageRoPack {
        group: 3,
        binding: 5,
        entries: sidecar_sources
            .iter()
            .enumerate()
            .map(|(i, s)| RoPackEntry {
                slot: i as u32,
                kind: SidecarBindingKind::ReadOnlyStorage,
                min_binding_size_bytes: 16,
                source: s.clone(),
            })
            .collect(),
        direct: vec![40, 41],
    });
    data.st_spill = Some(StageStSpill {
        group: 3,
        binding: 6,
        entries: vec![StSpillEntry {
            slot: 0,
            view_dimension: "3d",
            storage_format: 22,
            source: Some(SidecarBindingSource::RootConstants { user_sgpr: 7 }),
        }],
    });
    data.sbuf_strides = Some(crate::reflect::StageSbufStrides {
        group: 0,
        binding: 9,
        entries: vec![
            crate::reflect::SbufStrideEntry {
                slot: 0,
                target: crate::reflect::SbufStrideTarget::Binding(3),
            },
            crate::reflect::SbufStrideEntry {
                slot: 1,
                target: crate::reflect::SbufStrideTarget::RoPackSlot(2),
            },
        ],
    });
    data.dyn_heap = Some(StageDynHeap { bases: vec![2, 9], words: true, buffers: false });
    data.rt_prelude_version = Some(3);
    data.barriers_split = 5;

    let key = 0x1234_5678_9abc_def0_1122_3344_5566_7788_u128;
    let encoded = encode_entry(key, &StageTranslation::Validated(data.clone()));
    let back = validated(decode_entry(&encoded, key).expect("decodes"));
    assert_eq!(format!("{back:?}"), format!("{data:?}"));

    for other in [StageTranslation::NotValidated, StageTranslation::Error("boom".into())] {
        let enc = encode_entry(key, &other);
        match (decode_entry(&enc, key).expect("decodes"), other) {
            (StageTranslation::NotValidated, StageTranslation::NotValidated) => {}
            (StageTranslation::Error(a), StageTranslation::Error(b)) => assert_eq!(a, b),
            _ => panic!("outcome kind changed"),
        }
    }
}
