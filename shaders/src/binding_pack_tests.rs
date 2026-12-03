use std::collections::BTreeSet;
use std::fmt::Write as _;

use super::*;
use crate::rdna2_to_wgsl::{
    CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, LaneIndexedHeapSource,
    WGPU_STORAGE_FORMAT_RGBA8_UNORM, WgslBindingSource,
};
use naga::valid::{Capabilities, ValidationFlags, Validator};

fn validate_and_roundtrip(module: &Module) -> String {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL emit failed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("WGSL reparse failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
    let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
    rev.validate(&reparsed)
        .unwrap_or_else(|e| panic!("WGSL revalidate failed:\n{}\nWGSL:\n{wgsl}", e.emit_to_string(&wgsl)));
    wgsl
}

#[test]
fn canonicalizes_nested_cbv_ref_and_pow2_stride_aliases() {
    let h_shift_only = CbvIndexedHeapSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        },
        byte_offset: 16,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 0,
        index_offset: None,
    };
    let h_mul_pow2 = CbvIndexedHeapSource {
        cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
        byte_offset: 16,
        shift: 0,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: None,
    };
    let h_redundant_stride = CbvIndexedHeapSource {
        cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
        byte_offset: 16,
        shift: 5,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 32,
        index_offset: None,
    };
    let h_non_pow2 = CbvIndexedHeapSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        },
        byte_offset: 16,
        shift: 0,
        bit_offset: 0,
        mask: u32::MAX,
        stride: 24,
        index_offset: None,
    };

    // Nested `CbvRefSource::Table` must populate `known_table_sgprs` even without a top-level Table binding.
    let bindings = vec![WgslBindingInfo {
        group: 0,
        binding: 0,
        kind: "storage-texture",
        name: "uav_tex0".to_string(),
        view_dimension: Some("2d"),
        storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::CbvIndexedResourceHeap(h_shift_only)),
        unresolved_reason: None,
        sample_type: None,
    }];
    let known = collect_known_table_sgprs(&bindings);
    assert!(known.contains(&4));

    let c_shift = canonicalize_binding_source(
        WgslBindingSource::CbvIndexedResourceHeap(h_shift_only),
        &known,
    );
    let c_mul = canonicalize_binding_source(
        WgslBindingSource::CbvIndexedResourceHeap(h_mul_pow2),
        &known,
    );
    let c_red = canonicalize_binding_source(
        WgslBindingSource::CbvIndexedResourceHeap(h_redundant_stride),
        &known,
    );
    assert_eq!(c_shift, c_mul);
    assert_eq!(c_shift, c_red);

    // Non-power-of-two stride must stay intact.
    assert_eq!(
        canonicalize_binding_source(
            WgslBindingSource::CbvIndexedResourceHeap(h_non_pow2),
            &known
        ),
        WgslBindingSource::CbvIndexedResourceHeap(h_non_pow2)
    );

    // Lane-indexed heap window_base + power-of-two stride canonicalization.
    let l_a = LaneIndexedHeapSource {
        max_count: 16,
        shift: 5,
        stride: 0,
        window_base: Some(CbvDwordSource {
            cbv: CbvRefSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            },
            byte_offset: 8,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        }),
    };
    let l_b = LaneIndexedHeapSource {
        max_count: 16,
        shift: 0,
        stride: 32,
        window_base: Some(CbvDwordSource {
            cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
            byte_offset: 8,
            bit_offset: 0,
            mask: u32::MAX,
            index_offset: None,
        }),
    };
    assert_eq!(
        canonicalize_binding_source(WgslBindingSource::LaneIndexedResourceHeap(l_a), &known),
        canonicalize_binding_source(WgslBindingSource::LaneIndexedResourceHeap(l_b), &known)
    );
}

#[test]
fn deduplicates_readonly_and_readwrite_storage_aliases_freeing_headroom_for_uniform_spillover() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    // 13 live uniform buffers (1 over D3D12 limit of 12).
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // 16 live storage buffers where binding 20 (read) and binding 21 (read_write) share the
    // exact same canonical source (`RootDescriptor { 4, Some(0x400) }` vs `Table { 4, 0x400 }`).
    for i in 0..16u32 {
        let b = 20 + i;
        let is_rw = i >= 1;
        let access = if is_rw { "read_write" } else { "read" };
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;");
        let source = if i == 0 {
            WgslBindingSource::RootDescriptor {
                user_sgpr: 4,
                table_byte_offset: Some(0x400),
            }
        } else if i == 1 {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400,
            }
        } else {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400 + i * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: if is_rw { "storage" } else { "read-only-storage" },
            name: format!("sb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    for i in 0..16u32 {
        let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
    }
    wgsl.push_str("  sb1[0] = acc;\n}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert_eq!(stats.duplicate_bindings_folded, 1);
    assert_eq!(stats.uniform_promoted_to_storage, 1);
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    // The surviving folded binding at slot (0, 20) must have been upgraded to writable `"storage"`.
    let folded_sb = bindings
        .iter()
        .find(|b| b.group == 0 && b.binding == 20)
        .expect("folded primary storage buffer must survive");
    assert_eq!(folded_sb.kind, "storage");
    validate_and_roundtrip(&module);
}

#[test]
fn compact_prunes_unreferenced_atomic_placeholder_to_open_uniform_spillover_headroom() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    let mut preserve = BTreeSet::new();
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // 15 live storage buffers + 1 unreferenced atomic-only placeholder in `preserve` = 16.
    for i in 0..16u32 {
        let b = 20 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read_write> uav{i}: array<u32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("uav{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
        if i == 15 {
            preserve.insert((0, b));
        }
    }
    wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    for i in 0..15u32 {
        let _ = writeln!(wgsl, "  uav{i}[0] = acc;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats = compact_module_bindings(&mut module, &mut bindings, false, false, &preserve, limits);
    assert_eq!(stats.dead_bindings_pruned, 1);
    assert_eq!(stats.uniform_promoted_to_storage, 1);
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    validate_and_roundtrip(&module);
}

#[test]
fn deduplicates_storage_textures_with_pow2_stride_and_nested_table_aliases() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    // 9 storage textures where slots 7 and 8 alias slots 0 and 1 via stride=32 / RootDescriptor.
    for i in 0..9u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var uav_tex{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        let source = match i {
            0..=6 => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 0,
                },
                byte_offset: i * 4,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 0,
                index_offset: None,
            }),
            7 => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                byte_offset: 0,
                shift: 0,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            }),
            _ => WgslBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                byte_offset: 4,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 32,
                index_offset: None,
            }),
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "storage-texture",
            name: format!("uav_tex{i}"),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n");
    for i in 0..9u32 {
        let _ = writeln!(
            wgsl,
            "  textureStore(uav_tex{i}, vec2<i32>(0, 0), vec4<f32>(1.0));"
        );
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input WGSL");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );
    assert_eq!(stats.duplicate_bindings_folded, 2);
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 7);
    validate_and_roundtrip(&module);
}

#[test]
fn trim_speculative_bounded_storage_textures_caps_only_over_limit_switch_arms() {
    let build_case = |bounded_count: u32| -> (Module, Vec<WgslBindingInfo>, BTreeSet<(u32, u32)>) {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 1> }\n");
        let mut bindings = Vec::new();
        let mut bounded_slots = BTreeSet::new();
        wgsl.push_str("@group(0) @binding(0) var<uniform> cb0: Rdna2Cbv;\n");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(16),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
        // 2 direct storage textures at bindings 1 and 2.
        for d in 0..2u32 {
            let b = 1 + d;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var dir_tex{d}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: "storage-texture",
                name: format!("dir_tex{d}"),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: 32 + d * 32,
                }),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        // `bounded_count` speculative BoundedIndexed storage textures at bindings 10..
        for k in 0..bounded_count {
            let b = 10 + k;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var bnd_tex{k}: texture_storage_2d<rgba8unorm, write>;"
            );
            bounded_slots.insert((0, b));
            bindings.push(WgslBindingInfo {
                group: 0,
                binding: b,
                kind: "storage-texture",
                name: format!("bnd_tex{k}"),
                view_dimension: Some("2d"),
                storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
                min_binding_size_bytes: None,
                highest_vec4_offset: None,
                source: Some(WgslBindingSource::CbvIndexedResourceHeap(
                    CbvIndexedHeapSource {
                        cbv: CbvRefSource::Table {
                            user_sgpr: 4,
                            table_byte_offset: 0,
                        },
                        byte_offset: k * 4,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    },
                )),
                unresolved_reason: None,
                sample_type: None,
            });
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n\
             textureStore(dir_tex0, vec2<i32>(0, 0), vec4<f32>(1.0));\n\
             textureStore(dir_tex1, vec2<i32>(1, 0), vec4<f32>(1.0));\n\
             switch (cb0.data[0].x) {\n",
        );
        for k in 0..bounded_count {
            let _ = writeln!(
                wgsl,
                "  case {k}u: {{ textureStore(bnd_tex{k}, vec2<i32>(0, 0), vec4<f32>(1.0)); }}"
            );
        }
        wgsl.push_str("  default: {}\n }\n}\n");
        let module = naga::front::wgsl::parse_str(&wgsl).expect("parse switch WGSL");
        (module, bindings, bounded_slots)
    };

    let limits = StageBindingLimits::webgpu_d3d12();

    // Case A: 2 direct + 6 bounded = 8 (within limit) -> 0 trimmed!
    let (mut m_ok, mut b_ok, slots_ok) = build_case(6);
    let trimmed_ok =
        trim_speculative_bounded_storage_textures(&mut m_ok, &mut b_ok, &slots_ok, limits);
    assert_eq!(trimmed_ok, 0);
    assert_eq!(
        StageBindingCounts::from_wgsl_bindings(&b_ok, false, false).storage_textures,
        8
    );
    validate_and_roundtrip(&m_ok);

    // Case B: 2 direct + 8 bounded = 10 (over limit by 2) -> trims highest 2 bounded slots!
    let (mut m_over, mut b_over, slots_over) = build_case(8);
    let trimmed_over =
        trim_speculative_bounded_storage_textures(&mut m_over, &mut b_over, &slots_over, limits);
    assert_eq!(trimmed_over, 2);
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&b_over, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert!(b_over.iter().any(|b| b.name == "dir_tex0"));
    assert!(b_over.iter().any(|b| b.name == "dir_tex1"));
    assert!(b_over.iter().any(|b| b.name == "bnd_tex5"));
    assert!(!b_over.iter().any(|b| b.name == "bnd_tex6"));
    assert!(!b_over.iter().any(|b| b.name == "bnd_tex7"));
    validate_and_roundtrip(&m_over);
}

#[test]
fn deduplicates_unsorted_bindings_and_upgrades_uniform_struct_size_deterministically() {
    let wgsl = r#"
struct Rdna2CbvSmall { data: array<vec4<u32>, 2> }
struct Rdna2CbvLarge { data: array<vec4<u32>, 8> }
@group(0) @binding(1) var<uniform> cb_small: Rdna2CbvSmall;
@group(0) @binding(5) var<uniform> cb_large: Rdna2CbvLarge;
@group(0) @binding(9) var<storage, read_write> out_buf: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main() {
out_buf[0] = cb_small.data[1].x + cb_large.data[7].y;
}
"#;
    let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
    // Intentionally supply unsorted bindings + SGPR >= 64 overflow test.
    let mut bindings = vec![
        WgslBindingInfo {
            group: 0,
            binding: 9,
            kind: "storage",
            name: "out_buf".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 72,
                table_byte_offset: 64,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 5,
            kind: "uniform",
            name: "cb_large".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(128),
            highest_vec4_offset: Some(7),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 72,
                table_byte_offset: 0,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 1,
            kind: "uniform",
            name: "cb_small".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(1),
            source: Some(WgslBindingSource::RootDescriptor {
                user_sgpr: 72,
                table_byte_offset: None,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
    ];

    let folded = deduplicate_module_bindings(&mut module, &mut bindings);
    assert_eq!(folded, 1);
    assert_eq!(bindings.len(), 2);
    let survivor = bindings
        .iter()
        .find(|b| b.group == 0 && b.binding == 1)
        .expect("lowest-slot primary (0, 1) must survive");
    assert_eq!(survivor.min_binding_size_bytes, Some(128));
    assert_eq!(survivor.highest_vec4_offset, Some(7));
    // Validate + WGSL round-trip ensures `cb_small` was upgraded to `Rdna2CbvLarge` so index 7 is valid!
    validate_and_roundtrip(&module);
}

#[test]
fn compact_combines_dead_prune_preserved_prune_and_uniform_spillover_in_single_pass() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 2> }\n");
    let mut bindings = Vec::new();
    let mut preserve = BTreeSet::new();

    // 13 live uniforms + 1 dead uniform (binding 13) -> Step 2 prunes binding 13, leaving 13? Wait:
    // 13 live uniforms (0..13) + 1 dead uniform (13) = 14 declared; Step 2 prunes 13 -> 13 live (1 over limit).
    for i in 0..14u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // 15 live storage buffers (20..35) + 1 dead unpreserved (35) + 1 dead preserved (36).
    // Step 2 prunes 35; Step 3 sees 15 live + 1 preserved = 16 SB and 13 UB -> needs 1 SB headroom -> prunes 36!
    // Step 4 promotes cb12 to read-only-storage -> 12 UB, 16 SB!
    for i in 0..17u32 {
        let b = 20 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var<storage, read_write> sb{i}: array<u32>;"
        );
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("sb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
        if i == 16 {
            preserve.insert((0, b));
        }
    }
    wgsl.push_str(
        "fn helper() -> u32 { return sb14[0]; }\n\
         @compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = helper();\n",
    );
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    for i in 0..14u32 {
        let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats =
        compact_module_bindings(&mut module, &mut bindings, false, false, &preserve, limits);

    assert_eq!(stats.dead_bindings_pruned, 3); // cb13, sb15, preserved sb16
    assert_eq!(stats.uniform_promoted_to_storage, 1); // cb12
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    // sb14 is referenced ONLY via `helper()`, so it MUST survive!
    assert!(bindings.iter().any(|b| b.name == "sb14"));
    assert!(!bindings.iter().any(|b| b.name == "cb13"));
    assert!(!bindings.iter().any(|b| b.name == "sb15"));
    assert!(!bindings.iter().any(|b| b.name == "sb16"));
    validate_and_roundtrip(&module);
}

#[test]
fn canonicalizes_resource_sampler_heap_pow2_stride_shift_mask_and_nonzero_root_table() {
    // Non-zero v2 RootDescriptor.table_byte_offset proves `user_sgpr` is a table pointer.
    let bindings = vec![WgslBindingInfo {
        group: 0,
        binding: 0,
        kind: "uniform",
        name: "cb0".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: Some(16),
        highest_vec4_offset: Some(0),
        source: Some(WgslBindingSource::RootDescriptor {
            user_sgpr: 4,
            table_byte_offset: Some(32),
        }),
        unresolved_reason: None,
        sample_type: None,
    }];
    let known = collect_known_table_sgprs(&bindings);
    assert!(known.contains(&4));
    assert_eq!(
        canonicalize_binding_source(
            WgslBindingSource::RootDescriptor {
                user_sgpr: 4,
                table_byte_offset: None,
            },
            &known
        ),
        WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        }
    );

    // ResourceHeap / SamplerHeap power-of-two stride vs shift canonicalization.
    let rh_shift = WgslBindingSource::ResourceHeap {
        base_user_sgpr: 6,
        stride: 0,
        index_user_sgpr: 8,
        index_shift: 5,
    };
    let rh_mul = WgslBindingSource::ResourceHeap {
        base_user_sgpr: 6,
        stride: 32,
        index_user_sgpr: 8,
        index_shift: 0,
    };
    let rh_red = WgslBindingSource::ResourceHeap {
        base_user_sgpr: 6,
        stride: 32,
        index_user_sgpr: 8,
        index_shift: 5,
    };
    assert_eq!(
        canonicalize_binding_source(rh_shift, &known),
        canonicalize_binding_source(rh_mul, &known)
    );
    assert_eq!(
        canonicalize_binding_source(rh_shift, &known),
        canonicalize_binding_source(rh_red, &known)
    );

    let sh_shift = WgslBindingSource::SamplerHeap {
        base_user_sgpr: 7,
        stride: 0,
        index_user_sgpr: 9,
        index_shift: 4,
    };
    let sh_mul = WgslBindingSource::SamplerHeap {
        base_user_sgpr: 7,
        stride: 16,
        index_user_sgpr: 9,
        index_shift: 0,
    };
    assert_eq!(
        canonicalize_binding_source(sh_shift, &known),
        canonicalize_binding_source(sh_mul, &known)
    );

    // `s_lshr_b32(..., 16)` (mask=u32::MAX) vs `s_bfe_u32(..., 16, 16)` (mask=0xFFFF).
    let cbv_lshr = CbvIndexedHeapSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0,
        },
        byte_offset: 12,
        shift: 5,
        bit_offset: 16,
        mask: u32::MAX,
        stride: 0,
        index_offset: None,
    };
    let cbv_bfe = CbvIndexedHeapSource {
        mask: 0xFFFF,
        ..cbv_lshr
    };
    assert_eq!(
        canonicalize_binding_source(WgslBindingSource::CbvIndexedResourceHeap(cbv_lshr), &known),
        canonicalize_binding_source(WgslBindingSource::CbvIndexedResourceHeap(cbv_bfe), &known)
    );
}

#[test]
fn folds_uniform_and_storage_rdna2_cbv_into_existing_runtime_u32_storage_buffer() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    // 13 live uniform buffers (1 over D3D12 limit of 12).
    // `cb12` aliases `sb0` via ResourceHeap pow2 stride=32 vs shift=5!
    for i in 0..13u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        let source = if i == 12 {
            WgslBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 32,
                index_user_sgpr: 8,
                index_shift: 0,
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
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(3),
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    // 16 live `array<u32>` storage buffers (0 headroom!) + 1 `var<storage, read> Rdna2Cbv`
    // (`cb_ro`) aliasing `sb1` = 17 storage buffers total.
    for i in 0..16u32 {
        let b = 20 + i;
        let access = if i == 0 { "read" } else { "read_write" };
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, {access}> sb{i}: array<u32>;");
        let source = if i == 0 {
            WgslBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 0,
                index_user_sgpr: 8,
                index_shift: 5,
            }
        } else {
            WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x400 + i * 32,
            }
        };
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: if i == 0 { "read-only-storage" } else { "storage" },
            name: format!("sb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(source),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@group(0) @binding(40) var<storage, read> cb_ro: Rdna2Cbv;\n");
    bindings.push(WgslBindingInfo {
        group: 0,
        binding: 40,
        kind: "read-only-storage",
        name: "cb_ro".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 0x420, // exact same source as sb1!
        }),
        unresolved_reason: None,
        sample_type: None,
    });

    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         var acc: u32 = 0u;\n",
    );
    for i in 0..12u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    // Exercise BOTH static scalar/vec4 loads and dynamic-index loads on folded CBVs.
    wgsl.push_str("  let idx: u32 = gid.x & 3u;\n");
    wgsl.push_str("  let v12 = cb12.data[idx];\n");
    wgsl.push_str("  acc = acc + v12.x + v12.w + cb12.data[2].y;\n");
    wgsl.push_str("  let vro = cb_ro.data[1];\n");
    wgsl.push_str("  acc = acc + vro.z + cb_ro.data[idx].x;\n");
    for i in 0..16u32 {
        let _ = writeln!(wgsl, "  acc = acc + sb{i}[0];");
    }
    for i in 1..16u32 {
        let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert_eq!(stats.cbv_merged_into_storage, 1);
    assert_eq!(stats.duplicate_bindings_folded, 1);
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12);
    assert_eq!(audit.counts.storage_buffers, 16);
    assert!(!bindings.iter().any(|b| b.name == "cb12"));
    assert!(!bindings.iter().any(|b| b.name == "cb_ro"));
    let emitted = validate_and_roundtrip(&module);
    assert!(!emitted.contains("cb12"));
    assert!(!emitted.contains("cb_ro"));
    assert!(emitted.contains("arrayLength"));
}

#[test]
fn reverse_spills_fixed_size_readonly_storage_cbv_to_uniform_when_storage_over_limit() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    // 4 uniform buffers (8 slots of uniform headroom) + 16 runtime-sized storage buffers
    // + 2 fixed-size `var<storage, read> Rdna2Cbv` = 18 storage buffers (> 16).
    for i in 0..4u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "uniform",
            name: format!("cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(64),
            highest_vec4_offset: Some(0),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..16u32 {
        let b = 10 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read_write> sb{i}: array<u32>;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "storage",
            name: format!("sb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x200 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    for i in 0..2u32 {
        let b = 30 + i;
        let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> ro_cb{i}: Rdna2Cbv;");
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind: "read-only-storage",
            name: format!("ro_cb{i}"),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x500 + i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = 0u;\n");
    for i in 0..4u32 {
        let _ = writeln!(wgsl, "  acc = acc + cb{i}.data[0].x;");
    }
    wgsl.push_str("  acc = acc + ro_cb0.data[1].y + ro_cb1.data[3].w;\n");
    for i in 0..16u32 {
        let _ = writeln!(wgsl, "  sb{i}[0] = acc;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let _ = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass after reverse spillover: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 6);
    assert_eq!(audit.counts.storage_buffers, 16);
    for name in ["ro_cb0", "ro_cb1"] {
        let b = bindings.iter().find(|b| b.name == name).expect("demoted binding");
        assert_eq!(b.kind, "uniform");
        assert_eq!(b.min_binding_size_bytes, Some(64));
        assert_eq!(b.highest_vec4_offset, Some(3));
    }
    validate_and_roundtrip(&module);
}

#[test]
fn demotes_readonly_storage_textures_to_sampled_textures_when_over_limit() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    // 8 write-only storage textures + 2 read-only storage textures (`rgba8unorm`, `r32uint`)
    // = 10 storage textures (> 8 D3D12 limit), with 2 sampled textures (14 slots headroom).
    for i in 0..8u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: i,
            kind: "storage-texture",
            name: format!("uav{i}"),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@group(0) @binding(8) var ro_f: texture_storage_2d<rgba8unorm, read>;\n");
    wgsl.push_str("@group(0) @binding(9) var ro_u: texture_storage_2d<r32uint, read>;\n");
    wgsl.push_str("@group(0) @binding(10) var srv0: texture_2d<f32>;\n");
    wgsl.push_str("@group(0) @binding(11) var srv1: texture_2d<f32>;\n");
    for (b, name, kind, fmt) in [
        (8u32, "ro_f", "storage-texture", Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM)),
        (9u32, "ro_u", "storage-texture", Some(32u8)),
        (10u32, "srv0", "texture_2d", None),
        (11u32, "srv1", "texture_2d", None),
    ] {
        bindings.push(WgslBindingInfo {
            group: 0,
            binding: b,
            kind,
            name: name.to_string(),
            view_dimension: Some("2d"),
            storage_format: fmt,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: b * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
         let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
         let a = textureLoad(ro_f, p);\n\
         let b = textureLoad(ro_u, p);\n\
         let c = textureLoad(srv0, p, 0) + textureLoad(srv1, p, 0);\n\
         let out_c = a + c + vec4<f32>(f32(b.x), 0.0, 0.0, 1.0);\n",
    );
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(uav{i}, p, out_c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse input wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let _ = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must pass after read-only ST demotion: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.sampled_textures, 4);
    for name in ["ro_f", "ro_u"] {
        let b = bindings.iter().find(|b| b.name == name).expect("demoted texture");
        assert_eq!(b.kind, "texture_2d");
        assert_eq!(b.storage_format, None);
    }
    let emitted = validate_and_roundtrip(&module);
    assert!(emitted.contains("texture_2d<f32>"));
    assert!(emitted.contains("texture_2d<u32>"));
}

#[test]
fn preserves_incompatible_storage_image_access_during_dedup_and_dedups_general_uniforms() {
    let wgsl = r#"
struct CustomUniform {
scale: vec4<f32>,
bias: vec4<f32>,
}
@group(0) @binding(0) var<uniform> u_a: CustomUniform;
@group(0) @binding(1) var<uniform> u_b: CustomUniform;
@group(0) @binding(2) var img_ro: texture_storage_2d<rgba8unorm, read>;
@group(0) @binding(3) var img_wo: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(1, 1, 1)
fn main() {
let p = vec2<i32>(0, 0);
let c = textureLoad(img_ro, p) * u_a.scale + u_b.bias;
textureStore(img_wo, p, c);
}
"#;
    let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
    let mut bindings = vec![
        WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "u_a".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(1),
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 1,
            kind: "uniform",
            name: "u_b".to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(32),
            highest_vec4_offset: Some(1),
            source: Some(WgslBindingSource::RootDescriptor {
                user_sgpr: 4,
                table_byte_offset: None,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 2,
            kind: "storage-texture",
            name: "img_ro".to_string(),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 64,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 3,
            kind: "storage-texture",
            name: "img_wo".to_string(),
            view_dimension: Some("2d"),
            storage_format: Some(WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 64,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
    ];

    let folded = deduplicate_module_bindings(&mut module, &mut bindings);
    // Only `u_a` + `u_b` merge; `img_ro` (read) and `img_wo` (write) MUST stay distinct.
    assert_eq!(folded, 1);
    assert_eq!(bindings.len(), 3);
    assert!(bindings.iter().any(|b| b.name == "img_ro"));
    assert!(bindings.iter().any(|b| b.name == "img_wo"));
    validate_and_roundtrip(&module);
}
