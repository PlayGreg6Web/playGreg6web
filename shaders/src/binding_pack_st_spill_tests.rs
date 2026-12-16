use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::*;
use crate::binding_pack::{
    RT_ARENA_STORAGE_BUFFER_COUNT, StageBindingLimitAudit, compact_module_bindings_with_packs,
};
use crate::convert::ShaderStage;
use crate::ir_opt::validate_module_expression_scopes;
use crate::rdna2_to_wgsl::{
    CbvIndexedHeapSource, CbvRefSource, WGPU_STORAGE_FORMAT_RGBA8_UNORM, compact_wgsl_temp_names,
};
use crate::reflect::{
    RO_PACK_BIND_GROUP, RO_PACK_BINDING, SidecarBinding, SidecarBindingKind, SidecarBuildOptions,
    SidecarStageEntry, SidecarStageInput, StageReflectionSidecar,
};

fn validate_and_roundtrip(module: &Module) -> String {
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    let info = validator
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
    validate_module_expression_scopes(module)
        .unwrap_or_else(|e| panic!("expression scope validation failed: {e}"));
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::empty(),
    )
    .expect("naga WGSL emit failed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).unwrap_or_else(|e| {
        panic!(
            "WGSL reparse failed:\n{}\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    let mut rev = Validator::new(ValidationFlags::all(), Capabilities::empty());
    rev.validate(&reparsed).unwrap_or_else(|e| {
        panic!(
            "WGSL revalidate failed:\n{}\nWGSL:\n{wgsl}",
            e.emit_to_string(&wgsl)
        )
    });
    wgsl
}

fn make_st_binding(
    group: u32,
    binding: u32,
    name: String,
    dim: &'static str,
    storage_format: u8,
    source: Option<WgslBindingSource>,
) -> WgslBindingInfo {
    WgslBindingInfo {
        group,
        binding,
        kind: "storage-texture",
        name,
        view_dimension: Some(dim),
        storage_format: Some(storage_format),
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source,
        unresolved_reason: None,
        sample_type: None,
    }
}

fn make_cbv_binding(
    group: u32,
    binding: u32,
    name: String,
    vec4_count: u32,
    source: Option<WgslBindingSource>,
) -> WgslBindingInfo {
    WgslBindingInfo {
        group,
        binding,
        kind: "uniform",
        name,
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: Some(vec4_count * 16),
        highest_vec4_offset: Some(vec4_count.saturating_sub(1)),
        source,
        unresolved_reason: None,
        sample_type: None,
    }
}

fn make_sb_binding(
    group: u32,
    binding: u32,
    writable: bool,
    name: String,
    source: Option<WgslBindingSource>,
) -> WgslBindingInfo {
    WgslBindingInfo {
        group,
        binding,
        kind: if writable {
            "storage"
        } else {
            "read-only-storage"
        },
        name,
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source,
        unresolved_reason: None,
        sample_type: None,
    }
}

#[test]
fn spills_two_3d_uavs_and_keeps_all_8_2d_uavs_direct() {
    // Place the 2 3D UAVs at LOW bindings (0, 1) and the 8 2D UAVs at HIGHER bindings (2..9)
    // to prove 3D spill priority wins over binding index and keeps all 8 2D UAVs 100% direct.
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..2u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var uav3d_{i}: texture_storage_3d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("uav3d_{i}"),
            "3d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    for i in 0..8u32 {
        let b = 2 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var uav2d_{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            b,
            format!("uav2d_{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: b * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@compute @workgroup_size(8, 8, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
           let p3 = vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z));\n\
           let c = vec4<f32>(f32(gid.x), f32(gid.y), 0.5, 1.0);\n",
    );
    for i in 0..2u32 {
        let _ = writeln!(wgsl, "  textureStore(uav3d_{i}, p3, c);");
    }
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(uav2d_{i}, p2, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("st_spill must fire on 8x2D + 2x3D");
    assert_eq!((sp.group, sp.binding), (ST_SPILL_BIND_GROUP, ST_SPILL_BINDING));
    assert_eq!(sp.entries.len(), 2);
    for (idx, e) in sp.entries.iter().enumerate() {
        assert_eq!(e.slot, idx as u32);
        assert_eq!(e.view_dimension, "3d");
        assert_eq!(e.storage_format, WGPU_STORAGE_FORMAT_RGBA8_UNORM);
        assert_eq!(
            e.source,
            Some(SidecarBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: (idx as u32) * 32,
            })
        );
    }

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.storage_buffers, 1);
    assert_eq!(audit.counts.uniform_buffers, 0);
    // Every single 2D UAV remains direct.
    for i in 0..8u32 {
        assert!(
            bindings.iter().any(|b| b.name == format!("uav2d_{i}")),
            "uav2d_{i} must remain direct"
        );
    }
    assert!(bindings.iter().any(|b| {
        b.group == ST_SPILL_BIND_GROUP
            && b.binding == ST_SPILL_BINDING
            && b.kind == "storage"
            && b.source == Some(WgslBindingSource::StSpill)
    }));

    let emitted = validate_and_roundtrip(&module);
    assert!(
        emitted.contains("@group(3) @binding(6)")
            && emitted.contains("var<storage, read_write> pg6_st_spill: array<atomic<u32>>;"),
        "missing exact pg6_st_spill declaration in WGSL:\n{emitted}"
    );
    assert!(
        emitted.contains("fn pg6_st_spill_store_raw(slot: u32, x: u32, y: u32, z: u32, val: vec4<u32>)"),
        "missing exact helper signature in WGSL:\n{emitted}"
    );
    for needle in ["atomicLoad", "atomicStore", "atomicOr", ">> 5u", "& 31u", "1u <<", "* 8u", "* 4u"] {
        assert!(emitted.contains(needle), "missing `{needle}` in WGSL:\n{emitted}");
    }
}

#[test]
fn spills_10_3d_uavs_down_to_8_st_and_roundtrips() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..10u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var vol{i}: texture_storage_3d<rgba16float, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("vol{i}"),
            "3d",
            40, // Rgba16Float
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@compute @workgroup_size(4, 4, 4)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let p = vec3<u32>(gid.x, gid.y, gid.z);\n\
           let c = vec4<f32>(1.0, 2.0, 3.0, 4.0);\n",
    );
    for i in 0..10u32 {
        let _ = writeln!(wgsl, "  textureStore(vol{i}, p, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("st_spill must fire on 10x3D");
    assert_eq!(sp.entries.len(), 2);
    // Highest 2 slots (8 and 9) spilled, assigned contiguous slots 0 and 1 in ascending order.
    assert_eq!(sp.entries[0].slot, 0);
    assert_eq!(sp.entries[0].view_dimension, "3d");
    assert_eq!(sp.entries[0].storage_format, 40);
    assert_eq!(
        sp.entries[0].source,
        Some(SidecarBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 8 * 32,
        })
    );
    assert_eq!(sp.entries[1].slot, 1);
    assert_eq!(
        sp.entries[1].source,
        Some(SidecarBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 9 * 32,
        })
    );

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.storage_buffers, 1);
    assert_eq!(audit.counts.uniform_buffers, 0);
    validate_and_roundtrip(&module);
}

#[test]
fn spills_11_2d_uavs_with_12_ub_consuming_zero_extra_ub() {
    let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
    let mut bindings = Vec::new();
    for i in 0..12u32 {
        let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
        bindings.push(make_cbv_binding(
            0,
            i,
            format!("cb{i}"),
            4,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    for i in 0..11u32 {
        let b = 20 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            b,
            format!("uav{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 6,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@compute @workgroup_size(8, 8, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let p = vec2<i32>(i32(gid.x), i32(gid.y));\n\
           var acc: u32 = 0u;\n",
    );
    for i in 0..12u32 {
        let _ = writeln!(wgsl, "  acc = acc ^ cb{i}.data[0].x;");
    }
    wgsl.push_str("  let c = vec4<f32>(bitcast<f32>(acc), 0.0, 0.0, 1.0);\n");
    for i in 0..11u32 {
        let _ = writeln!(wgsl, "  textureStore(uav{i}, p, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("st_spill must spill 3 of 11 2D UAVs");
    assert_eq!(sp.entries.len(), 3);
    // Bindings 28, 29, 30 (uav8, uav9, uav10) spilled; uav0..7 remain direct.
    for (slot, orig_idx) in [8u32, 9, 10].into_iter().enumerate() {
        assert_eq!(sp.entries[slot].slot, slot as u32);
        assert_eq!(sp.entries[slot].view_dimension, "2d");
        assert_eq!(
            sp.entries[slot].source,
            Some(SidecarBindingSource::Table {
                user_sgpr: 6,
                table_byte_offset: orig_idx * 32,
            })
        );
    }

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
    assert_eq!(audit.counts.uniform_buffers, 12, "MUST consume +0 UB");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.storage_buffers, 1);
    validate_and_roundtrip(&module);
}

#[test]
fn handles_signed_coords_all_value_types_and_coexists_with_ro_pack_and_rt_arena() {
    let mut wgsl = String::from(
        "@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;\n\
         fn pg6_ro_pack_u32(slot: u32, word_idx: u32) -> u32 {\n\
           let base = pg6_ro_pack[slot * 2u];\n\
           let len = pg6_ro_pack[slot * 2u + 1u];\n\
           if (word_idx < len) { return pg6_ro_pack[base + word_idx]; }\n\
           return 0u;\n\
         }\n",
    );
    let mut bindings = vec![make_sb_binding(
        RO_PACK_BIND_GROUP,
        RO_PACK_BINDING,
        false,
        "pg6_ro_pack".to_string(),
        Some(WgslBindingSource::RoPack),
    )];

    // 8 direct 2D UAVs (bindings 0..7) + 3 spilled 3D UAVs with f32, i32, u32 formats (8, 9, 10).
    for i in 0..8u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var d2_{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("d2_{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@group(0) @binding(8) var spill_f32: texture_storage_3d<rgba32float, write>;\n\
         @group(0) @binding(9) var spill_i32: texture_storage_3d<rgba32sint, write>;\n\
         @group(0) @binding(10) var spill_u32: texture_storage_3d<rgba32uint, write>;\n",
    );
    bindings.push(make_st_binding(
        0,
        8,
        "spill_f32".to_string(),
        "3d",
        43, // Rgba32Float
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 8 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        9,
        "spill_i32".to_string(),
        "3d",
        42, // Rgba32Sint
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 9 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        10,
        "spill_u32".to_string(),
        "3d",
        41, // Rgba32Uint
        Some(WgslBindingSource::CbvIndexedResourceHeap(
            CbvIndexedHeapSource {
                cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                byte_offset: 16,
                shift: 5,
                bit_offset: 0,
                mask: u32::MAX,
                stride: 0,
                index_offset: None,
            },
        )),
    ));

    // User helper function calling `pg6_ro_pack_u32` AND writing to all 3 spilled UAVs
    // (exercising signed negative coords, NaN, -0.0, and INT_MIN bit-exact bitcasts).
    wgsl.push_str(
        "fn write_helper(gid: vec3<u32>) {\n\
           let w = pg6_ro_pack_u32(0u, 0u);\n\
           let neg_p3 = vec3<i32>(i32(gid.x) - 1, i32(gid.y), i32(gid.z));\n\
           let vf = vec4<f32>(bitcast<f32>(w), -0.0, bitcast<f32>(0x7fc00000u), 2.0);\n\
           let vi = vec4<i32>(bitcast<i32>(0x80000000u), -1i, 0i, 42i);\n\
           let vu = vec4<u32>(w, 1u, 2u, 3u);\n\
           textureStore(spill_f32, neg_p3, vf);\n\
           textureStore(spill_i32, neg_p3, vi);\n\
           textureStore(spill_u32, neg_p3, vu);\n\
         }\n\
         @compute @workgroup_size(4, 4, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
           let c = vec4<f32>(0.25, 0.5, 0.75, 1.0);\n",
    );
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(d2_{i}, p2, c);");
    }
    wgsl.push_str("  write_helper(gid);\n}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        true, // rt_arena = true (+6 SB)
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("st_spill must spill all 3 3D UAVs alongside ro_pack + rt_arena");
    assert_eq!(sp.entries.len(), 3);
    assert_eq!(sp.entries[0].storage_format, 43);
    assert_eq!(sp.entries[1].storage_format, 42);
    assert_eq!(sp.entries[2].storage_format, 41);

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, true, false, limits);
    assert!(audit.within_limits(), "stage must fit limits: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    // 6 rt_arena + 1 ro_pack + 1 st_spill = 8 SB
    assert_eq!(audit.counts.storage_buffers, RT_ARENA_STORAGE_BUFFER_COUNT + 2);

    let emitted = validate_and_roundtrip(&module);
    assert!(emitted.contains("pg6_ro_pack"), "WGSL:\n{emitted}");
    assert!(emitted.contains("pg6_st_spill"), "WGSL:\n{emitted}");
    assert!(emitted.contains("bitcast<vec4<u32>>"), "WGSL:\n{emitted}");
    // Ensure `pg6_st_spill_store_raw` was emitted before `write_helper`.
    let helper_pos = emitted
        .find("fn pg6_st_spill_store_raw")
        .expect("helper present");
    let caller_pos = emitted.find("fn write_helper").expect("caller present");
    assert!(helper_pos < caller_pos, "topological order violated");
}

#[test]
fn skips_read_write_loaded_queried_and_within_limit_stages() {
    // Case 1: Within limit (8 ST) -> untouched (`st_spill: None`).
    {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..8u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                i,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\nfn main() {\n\
               let p = vec2<i32>(0, 0);\n\
               let c = vec4<f32>(1.0);\n",
        );
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, p, c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            StageBindingLimits::webgpu_d3d12(),
        );
        assert!(ro_pack.is_none());
        assert!(st_spill.is_none(), "within-limit stage must not spill");
        assert_eq!(bindings.len(), 8);
        validate_and_roundtrip(&module);
    }

    // Case 2: 11 ST where `dim_q` (3D with `textureDimensions`) now spills cleanly, while
    // `rw_load` (`read_write` + `textureLoad`) and `arr_uav` (`texture_storage_2d_array`) remain
    // disqualified and stay direct!
    {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..8u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var wo{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                i,
                format!("wo{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@group(0) @binding(8) var dim_q: texture_storage_3d<rgba8unorm, write>;\n\
             @group(0) @binding(9) var rw_load: texture_storage_3d<r32uint, read_write>;\n\
             @group(0) @binding(10) var arr_uav: texture_storage_2d_array<rgba8unorm, write>;\n",
        );
        bindings.push(make_st_binding(
            0,
            8,
            "dim_q".to_string(),
            "3d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 8 * 32,
            }),
        ));
        bindings.push(make_st_binding(
            0,
            9,
            "rw_load".to_string(),
            "3d",
            14,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 9 * 32,
            }),
        ));
        bindings.push(make_st_binding(
            0,
            10,
            "arr_uav".to_string(),
            "2d-array",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 10 * 32,
            }),
        ));
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               let dims = textureDimensions(dim_q);\n\
               let prev = textureLoad(rw_load, vec3<i32>(0, 0, 0));\n\
               textureStore(rw_load, vec3<i32>(0, 0, 0), prev + vec4<u32>(1u));\n\
               let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
               let p3 = vec3<i32>(i32(dims.x), 0, 0);\n\
               let c = vec4<f32>(f32(prev.x), 0.0, 0.0, 1.0);\n\
               textureStore(dim_q, p3, c);\n\
               textureStore(arr_uav, p2, 0i, c);\n",
        );
        for i in 0..8u32 {
            let _ = writeln!(wgsl, "  textureStore(wo{i}, p2, c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let limits = StageBindingLimits::webgpu_d3d12();
        let (_stats, _ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );
        let sp = st_spill.expect("must spill dim_q + 2 eligible write-only 2D UAVs");
        assert_eq!(sp.entries.len(), 3);
        // `dim_q` (3D with textureDimensions) MUST spill alongside `wo6` and `wo7`;
        // `rw_load` (`textureLoad`) and `arr_uav` (`2d-array`) MUST remain direct.
        assert!(!bindings.iter().any(|b| b.name == "dim_q"));
        assert!(bindings.iter().any(|b| b.name == "rw_load"));
        assert!(bindings.iter().any(|b| b.name == "arr_uav"));
        assert!(!bindings.iter().any(|b| b.name == "wo6"));
        assert!(!bindings.iter().any(|b| b.name == "wo7"));
        assert_eq!(sp.entries[0].view_dimension, "2d");
        assert_eq!(sp.entries[1].view_dimension, "2d");
        assert_eq!(sp.entries[2].view_dimension, "3d");
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit: {audit:?}");
        let emitted = validate_and_roundtrip(&module);
        assert!(
            emitted.contains("fn pg6_st_spill_dims_3d(") && emitted.contains("-> vec3<u32>"),
            "missing 3D dims helper:\n{emitted}"
        );
    }

    // Case 3: No SB headroom (`SB == 16`, all writable) -> aborts cleanly without overflowing SB.
    {
        let mut wgsl = String::new();
        let mut bindings = Vec::new();
        for i in 0..16u32 {
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({i}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                i,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..9u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n");
        for i in 0..16u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = {i}u;");
        }
        for i in 0..9u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, vec2<i32>(0, 0), vec4<f32>(1.0));");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            StageBindingLimits::webgpu_d3d12(),
        );
        assert!(ro_pack.is_none());
        assert!(st_spill.is_none(), "must abort when SB == 16 has 0 free slots");
        let counts = StageBindingCounts::from_wgsl_bindings(&bindings, false, false);
        assert_eq!(counts.storage_buffers, 16);
        assert_eq!(counts.storage_textures, 9);
        validate_and_roundtrip(&module);
    }

    // Case 4: `Statement::ImageAtomic` disqualifies a storage texture from spilling.
    {
        let wgsl = "@group(0) @binding(0) var atom_img: texture_storage_2d<r32uint, read_write>;\n\
                    @compute @workgroup_size(1, 1, 1)\n\
                    fn main() {\n\
                      textureStore(atom_img, vec2<i32>(0, 0), vec4<u32>(1u));\n\
                    }\n";
        let mut module = naga::front::wgsl::parse_str(wgsl).expect("parse wgsl");
        let bindings = vec![make_st_binding(
            0,
            0,
            "atom_img".to_string(),
            "2d",
            14,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }),
        )];
        assert!(
            has_spillable_storage_texture(&module, &bindings),
            "before ImageAtomic swap, write-only-in-practice UAV is spillable"
        );
        // Replace `Statement::ImageStore` with `Statement::ImageAtomic` in Naga IR.
        let mut swapped = false;
        for stmt in module.entry_points[0].function.body.iter_mut() {
            if let Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } = *stmt
            {
                *stmt = Statement::ImageAtomic {
                    image,
                    coordinate,
                    array_index,
                    fun: AtomicFunction::Add,
                    value,
                };
                swapped = true;
            }
        }
        assert!(swapped);
        assert!(
            !has_spillable_storage_texture(&module, &bindings),
            "ImageAtomic use must disqualify storage texture from st_spill"
        );
    }
}

#[test]
fn sidecar_st_spill_json_roundtrip_and_validation() {
    let bindings = vec![
        make_st_binding(
            0,
            0,
            "uav0".to_string(),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }),
        ),
        WgslBindingInfo {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            kind: "storage",
            name: ST_SPILL_GLOBAL_NAME.to_string(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::StSpill),
            unresolved_reason: None,
            sample_type: None,
        },
    ];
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
                storage_format: 40,
                source: Some(SidecarBindingSource::RootDescriptor {
                    user_sgpr: 6,
                    table_byte_offset: Some(64),
                }),
            },
        ],
    };

    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0xDEAD_BEEF_CAFE_0001,
            stage: ShaderStage::Compute,
            bindings: &bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: Some(&st_spill),
        }],
        &SidecarBuildOptions::default(),
    );
    assert_eq!(sidecar.validate(), Vec::<String>::new());
    // `RootDescriptor { table_byte_offset: Some(64) }` inside `st_spill` bumps required version to v2.
    assert_eq!(sidecar.version, 2);

    let json = sidecar.render_json();
    assert!(json.contains("\"st_spill\": true"), "JSON:\n{json}");
    assert!(json.contains("\"st_spill\": {"), "JSON:\n{json}");
    assert!(json.contains("\"view_dimension\": \"2d\""), "JSON:\n{json}");
    assert!(json.contains("\"view_dimension\": \"3d\""), "JSON:\n{json}");
    assert!(json.contains("\"storage_format\": 22"), "JSON:\n{json}");
    assert!(json.contains("\"storage_format\": 40"), "JSON:\n{json}");

    let reparsed = StageReflectionSidecar::parse_json(&json).expect("parse sidecar JSON");
    assert_eq!(reparsed.validate(), Vec::<String>::new());
    assert_eq!(reparsed.stages, sidecar.stages);
    assert_eq!(reparsed.render_json(), json);

    // Verify `"source": null` round-trips cleanly through `render_json` <-> `parse_json` <-> `validate`.
    let mut null_src_sidecar = StageReflectionSidecar::default();
    null_src_sidecar.insert_stage(SidecarStageEntry {
        hash: 0x1111_2222_3333_4444,
        stage: ShaderStage::Compute,
        bindings: vec![SidecarBinding {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            kind: SidecarBindingKind::Storage,
            view_dimension: None,
            sample_type: None,
            multisampled: false,
            storage_format: None,
            min_binding_size_bytes: None,
            source: SidecarBindingSource::StSpill,
        }],
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_inputs: Vec::new(),
        mesh_output: None,
        rt_arena: false,
        rect_list_expanded: false,
        ro_pack: None,
        st_spill: Some(StageStSpill {
            group: ST_SPILL_BIND_GROUP,
            binding: ST_SPILL_BINDING,
            entries: vec![StSpillEntry {
                slot: 0,
                view_dimension: "2d",
                storage_format: WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                source: None,
            }],
        }),
        sbuf_strides: None,
    });
    assert_eq!(null_src_sidecar.validate(), Vec::<String>::new());
    let null_json = null_src_sidecar.render_json();
    assert!(null_json.contains("\"source\": null"), "JSON:\n{null_json}");
    let reparsed_null =
        StageReflectionSidecar::parse_json(&null_json).expect("parse null source st_spill");
    assert_eq!(reparsed_null.stages, null_src_sidecar.stages);
    assert_eq!(reparsed_null.validate(), Vec::<String>::new());

    // Verify `validate` catches mismatched kind/slot/entries.
    let mut bad = null_src_sidecar.clone();
    bad.stages
        .get_mut(&0x1111_2222_3333_4444)
        .unwrap()
        .bindings[0]
        .kind = SidecarBindingKind::ReadOnlyStorage;
    bad.stages
        .get_mut(&0x1111_2222_3333_4444)
        .unwrap()
        .st_spill
        .as_mut()
        .unwrap()
        .entries[0]
        .slot = 3;
    let errs = bad.validate();
    assert!(
        errs.iter().any(|e| e.contains("must have kind storage")),
        "errs: {errs:?}"
    );
    assert!(
        errs.iter().any(|e| e.contains("non-contiguous slot")),
        "errs: {errs:?}"
    );
}

#[test]
fn spills_2d_and_3d_texture_dimensions_and_validates() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..8u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("uav{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@group(0) @binding(8) var dim2d: texture_storage_2d<rgba8unorm, write>;\n\
         @group(0) @binding(9) var dim3d: texture_storage_3d<rgba8unorm, write>;\n\
         @compute @workgroup_size(4, 4, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let d2 = textureDimensions(dim2d);\n\
           let d3 = textureDimensions(dim3d);\n\
           let p2 = vec2<i32>(i32(gid.x % max(d2.x, 1u)), i32(gid.y % max(d2.y, 1u)));\n\
           let p3 = vec3<i32>(i32(gid.x % max(d3.x, 1u)), i32(gid.y % max(d3.y, 1u)), i32(gid.z % max(d3.z, 1u)));\n\
           let c = vec4<f32>(f32(d2.x), f32(d2.y), f32(d3.z), 1.0);\n\
           textureStore(dim2d, p2, c);\n\
           textureStore(dim3d, p3, c);\n",
    );
    bindings.push(make_st_binding(
        0,
        8,
        "dim2d".to_string(),
        "2d",
        WGPU_STORAGE_FORMAT_RGBA8_UNORM,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 8 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        9,
        "dim3d".to_string(),
        "3d",
        WGPU_STORAGE_FORMAT_RGBA8_UNORM,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 9 * 32,
        }),
    ));
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(uav{i}, p2, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("must spill dim2d (slot 0) and dim3d (slot 1)");
    assert_eq!(sp.entries.len(), 2);
    assert_eq!(sp.entries[0].slot, 0);
    assert_eq!(sp.entries[0].view_dimension, "2d");
    assert_eq!(sp.entries[1].slot, 1);
    assert_eq!(sp.entries[1].view_dimension, "3d");
    assert!(!bindings.iter().any(|b| b.name == "dim2d" || b.name == "dim3d"));

    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit: {audit:?}");
    let emitted = validate_and_roundtrip(&module);
    assert!(
        emitted.contains("fn pg6_st_spill_dims_2d(") && emitted.contains("-> vec2<u32>"),
        "missing 2D dims helper:\n{emitted}"
    );
    assert!(
        emitted.contains("fn pg6_st_spill_dims_3d(") && emitted.contains("-> vec3<u32>"),
        "missing 3D dims helper:\n{emitted}"
    );
    assert!(
        emitted.contains("pg6_st_spill_dims_2d(0u)") && emitted.contains("pg6_st_spill_dims_3d(1u)"),
        "missing dims helper calls:\n{emitted}"
    );
    assert!(!emitted.contains("textureDimensions("), "WGSL:\n{emitted}");
}

#[test]
fn spills_write_only_in_practice_read_write_uav_while_keeping_loaded_rw_uav_direct() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..8u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var wo{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("wo{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@group(0) @binding(8) var rw_write_only: texture_storage_3d<r32uint, read_write>;\n\
         @group(0) @binding(9) var rw_loaded: texture_storage_3d<r32uint, read_write>;\n\
         @compute @workgroup_size(1, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let d = textureDimensions(rw_write_only);\n\
           let prev = textureLoad(rw_loaded, vec3<i32>(0, 0, 0));\n\
           textureStore(rw_loaded, vec3<i32>(0, 0, 0), prev + vec4<u32>(d.x));\n\
           textureStore(rw_write_only, vec3<i32>(i32(gid.x), i32(gid.y), i32(gid.z)), prev);\n\
           let p2 = vec2<i32>(i32(gid.x), i32(gid.y));\n\
           let c = vec4<f32>(f32(prev.x), 0.0, 0.0, 1.0);\n",
    );
    bindings.push(make_st_binding(
        0,
        8,
        "rw_write_only".to_string(),
        "3d",
        14,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 8 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        9,
        "rw_loaded".to_string(),
        "3d",
        14,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 9 * 32,
        }),
    ));
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(wo{i}, p2, c);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    let sp = st_spill.expect("must spill rw_write_only + wo7");
    assert_eq!(sp.entries.len(), 2);
    assert!(!bindings.iter().any(|b| b.name == "rw_write_only"));
    assert!(bindings.iter().any(|b| b.name == "rw_loaded"));
    assert!(!bindings.iter().any(|b| b.name == "wo7"));
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.storage_buffers, 1);
    validate_and_roundtrip(&module);
}

#[test]
fn simultaneous_ro_pack_and_st_spill_reserves_sb_slot_without_starvation() {
    let limits = StageBindingLimits::webgpu_d3d12();

    // Case A: 14 UB + 15 SB (13 RW-SB + 2 RO-SB) + 10 ST -> lands cleanly within 12 UB / 16 SB / 8 ST.
    {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                4,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..13u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..2u32 {
            let b = 40 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;");
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..10u32 {
            let b = 50 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 7,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               var acc: u32 = 0u;\n",
        );
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  acc = acc ^ cb{i}.data[0].x;");
        }
        for i in 0..2u32 {
            let _ = writeln!(wgsl, "  acc = acc + ro{i}[gid.x];");
        }
        for i in 0..13u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc + {i}u;");
        }
        wgsl.push_str("  let c = vec4<f32>(f32(acc), 0.0, 0.0, 1.0);\n");
        for i in 0..10u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, vec2<i32>(0, 0), c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_some(), "ro_pack must fire on 14 UB + 15 SB + 10 ST");
        assert!(st_spill.is_some(), "st_spill must fire without SB starvation");
        assert_eq!(ro_pack.as_ref().unwrap().direct, vec![40]);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must fit limits: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 15);
        assert_eq!(StageBindingCounts::from_naga_module(&module).storage_buffers, 16);
        assert_eq!(audit.counts.storage_textures, 8);
        let emitted = validate_and_roundtrip(&module);
        assert!(emitted.contains("pg6_ro_pack") && emitted.contains("pg6_st_spill"));
    }

    // Case B: 12 UB + 16 SB (2 RO-SB + 14 RW-SB) + 10 ST -> ro_pack packs the 2 RO-SBs (16 -> 15 SB)
    // so st_spill can spill 2 STs (15 -> 16 SB, 10 -> 8 ST)!
    {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                4,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..14u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..2u32 {
            let b = 40 + i;
            let _ = writeln!(wgsl, "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;");
            bindings.push(make_sb_binding(
                0,
                b,
                false,
                format!("ro{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 6,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..10u32 {
            let b = 50 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 7,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str(
            "@compute @workgroup_size(1, 1, 1)\n\
             fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
               var acc: u32 = 0u;\n",
        );
        for i in 0..12u32 {
            let _ = writeln!(wgsl, "  acc = acc ^ cb{i}.data[0].x;");
        }
        for i in 0..2u32 {
            let _ = writeln!(wgsl, "  acc = acc + ro{i}[gid.x];");
        }
        for i in 0..14u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc + {i}u;");
        }
        wgsl.push_str("  let c = vec4<f32>(f32(acc), 0.0, 0.0, 1.0);\n");
        for i in 0..10u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, vec2<i32>(0, 0), c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        let rp = ro_pack.expect("ro_pack must pack the 2 RO-SBs to reserve 1 SB slot for st_spill");
        assert_eq!(rp.entries.len(), 2);
        let sp = st_spill.expect("st_spill must spill 2 excess STs using the reserved SB slot");
        assert_eq!(sp.entries.len(), 2);
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must fit limits: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        assert_eq!(audit.counts.storage_textures, 8);
        validate_and_roundtrip(&module);
    }

    // Case C: Step 6 reverse spillover reserves 1 SB slot when UB has headroom:
    // 11 UB + 16 SB (1 fixed RO-SB + 15 RW-SB) + 10 ST -> demotes fixed RO-SB to UB (12 UB, 15 SB),
    // leaving ro_pack unused and letting st_spill land at 12 UB / 16 SB / 8 ST.
    {
        let mut wgsl = String::from("struct Rdna2Cbv { data: array<vec4<u32>, 4> }\n");
        let mut bindings = Vec::new();
        for i in 0..11u32 {
            let _ = writeln!(wgsl, "@group(0) @binding({i}) var<uniform> cb{i}: Rdna2Cbv;");
            bindings.push(make_cbv_binding(
                0,
                i,
                format!("cb{i}"),
                4,
                Some(WgslBindingSource::Table {
                    user_sgpr: 4,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str("@group(0) @binding(19) var<storage, read> ro_cbv: Rdna2Cbv;\n");
        bindings.push(make_sb_binding(
            0,
            19,
            false,
            "ro_cbv".to_string(),
            Some(WgslBindingSource::Table {
                user_sgpr: 6,
                table_byte_offset: 0,
            }),
        ));
        for i in 0..15u32 {
            let b = 20 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;"
            );
            bindings.push(make_sb_binding(
                0,
                b,
                true,
                format!("rw{i}"),
                Some(WgslBindingSource::Table {
                    user_sgpr: 5,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        for i in 0..10u32 {
            let b = 50 + i;
            let _ = writeln!(
                wgsl,
                "@group(0) @binding({b}) var uav{i}: texture_storage_2d<rgba8unorm, write>;"
            );
            bindings.push(make_st_binding(
                0,
                b,
                format!("uav{i}"),
                "2d",
                WGPU_STORAGE_FORMAT_RGBA8_UNORM,
                Some(WgslBindingSource::Table {
                    user_sgpr: 7,
                    table_byte_offset: i * 32,
                }),
            ));
        }
        wgsl.push_str("@compute @workgroup_size(1, 1, 1)\nfn main() {\n  var acc: u32 = ro_cbv.data[0].x;\n");
        for i in 0..11u32 {
            let _ = writeln!(wgsl, "  acc = acc ^ cb{i}.data[0].x;");
        }
        for i in 0..15u32 {
            let _ = writeln!(wgsl, "  rw{i}[0] = acc + {i}u;");
        }
        wgsl.push_str("  let c = vec4<f32>(f32(acc), 0.0, 0.0, 1.0);\n");
        for i in 0..10u32 {
            let _ = writeln!(wgsl, "  textureStore(uav{i}, vec2<i32>(0, 0), c);");
        }
        wgsl.push_str("}\n");

        let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
        let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
            &mut module,
            &mut bindings,
            false,
            false,
            &BTreeSet::new(),
            limits,
        );

        assert!(ro_pack.is_none(), "Step 6 reverse spillover avoids needing ro_pack");
        assert!(st_spill.is_some(), "st_spill must fire after Step 6 frees 1 SB slot");
        let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
        assert!(audit.within_limits(), "audit must fit limits: {audit:?}");
        assert_eq!(audit.counts.uniform_buffers, 12);
        assert_eq!(audit.counts.storage_buffers, 16);
        assert_eq!(audit.counts.storage_textures, 8);
        validate_and_roundtrip(&module);
    }
}

#[test]
fn demotes_unwritten_rw_storage_buffers_to_readonly_and_packs_via_ro_pack() {
    // 15 truly written RW-SBs (incl. 1 atomicAdd buffer) + 2 unwritten `var<storage, read_write>`
    // buffers (one plain `array<u32>`, one `array<atomic<u32>>` read only via `atomicLoad`) = 17 SB.
    // Step 4a downgrades both unwritten buffers to `var<storage, read> array<u32>`, and Step 8
    // (`ro_pack`) packs both into 1 `pg6_ro_pack`, bringing SB 17 -> 16!
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..14u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read_write> rw{i}: array<u32>;"
        );
        bindings.push(make_sb_binding(
            0,
            i,
            true,
            format!("rw{i}"),
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@group(0) @binding(14) var<storage, read_write> rw_atom: array<atomic<u32>>;\n\
         @group(0) @binding(15) var<storage, read_write> unwritten_plain: array<u32>;\n\
         @group(0) @binding(16) var<storage, read_write> unwritten_atom: array<atomic<u32>>;\n",
    );
    bindings.push(make_sb_binding(
        0,
        14,
        true,
        "rw_atom".to_string(),
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 14 * 32,
        }),
    ));
    bindings.push(make_sb_binding(
        0,
        15,
        true,
        "unwritten_plain".to_string(),
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 15 * 32,
        }),
    ));
    bindings.push(make_sb_binding(
        0,
        16,
        true,
        "unwritten_atom".to_string(),
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 16 * 32,
        }),
    ));
    wgsl.push_str(
        "@compute @workgroup_size(1, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
           let a = unwritten_plain[gid.x];\n\
           let b = atomicLoad(&unwritten_atom[gid.x]);\n\
           let prev = atomicAdd(&rw_atom[0], a + b);\n",
    );
    for i in 0..14u32 {
        let _ = writeln!(wgsl, "  rw{i}[0] = prev + {i}u;");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(st_spill.is_none());
    let rp = ro_pack.expect("ro_pack must pack the 2 downgraded unwritten storage buffers");
    assert_eq!(rp.entries.len(), 2);
    assert!(
        bindings.iter().any(|b| b.name == "rw_atom" && b.kind == "storage"),
        "written atomic buffer must remain writable"
    );
    assert!(!bindings.iter().any(|b| b.name == "unwritten_plain" || b.name == "unwritten_atom"));
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit must fit limits: {audit:?}");
    assert_eq!(audit.counts.storage_buffers, 16);
    validate_and_roundtrip(&module);
}

#[test]
fn demote_readonly_storage_textures_sets_exact_sample_type() {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..8u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var w{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(make_st_binding(
            0,
            i,
            format!("w{i}"),
            "2d",
            WGPU_STORAGE_FORMAT_RGBA8_UNORM,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: i * 32,
            }),
        ));
    }
    wgsl.push_str(
        "@group(0) @binding(8) var ro_u32: texture_storage_2d<r32uint, read>;\n\
         @group(0) @binding(9) var ro_i32: texture_storage_2d<r32sint, read>;\n\
         @group(0) @binding(10) var ro_f32: texture_storage_2d<rgba32float, read>;\n\
         @group(0) @binding(11) var ro_unorm: texture_storage_2d<rgba8unorm, read>;\n\
         @compute @workgroup_size(1, 1, 1)\n\
         fn main() {\n\
           let p = vec2<i32>(0, 0);\n\
           let vu = textureLoad(ro_u32, p);\n\
           let vi = textureLoad(ro_i32, p);\n\
           let vf = textureLoad(ro_f32, p);\n\
           let vn = textureLoad(ro_unorm, p);\n\
           let acc = vec4<f32>(f32(vu.x), f32(vi.x), vf.x, vn.x);\n",
    );
    bindings.push(make_st_binding(
        0,
        8,
        "ro_u32".to_string(),
        "2d",
        14,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 8 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        9,
        "ro_i32".to_string(),
        "2d",
        15,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 9 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        10,
        "ro_f32".to_string(),
        "2d",
        43,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 10 * 32,
        }),
    ));
    bindings.push(make_st_binding(
        0,
        11,
        "ro_unorm".to_string(),
        "2d",
        WGPU_STORAGE_FORMAT_RGBA8_UNORM,
        Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: 11 * 32,
        }),
    ));
    for i in 0..8u32 {
        let _ = writeln!(wgsl, "  textureStore(w{i}, p, acc);");
    }
    wgsl.push_str("}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse wgsl");
    let limits = StageBindingLimits::webgpu_d3d12();
    let (_stats, ro_pack, st_spill) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        limits,
    );

    assert!(ro_pack.is_none());
    assert!(st_spill.is_none());
    let audit = StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits);
    assert!(audit.within_limits(), "audit: {audit:?}");
    assert_eq!(audit.counts.storage_textures, 8);
    assert_eq!(audit.counts.sampled_textures, 4);

    let find = |name: &str| {
        bindings
            .iter()
            .find(|b| b.name == name)
            .unwrap_or_else(|| panic!("missing demoted binding {name}"))
    };
    assert_eq!(find("ro_u32").kind, "texture_2d");
    assert_eq!(find("ro_u32").storage_format, None);
    assert_eq!(find("ro_u32").sample_type, Some("uint"));

    assert_eq!(find("ro_i32").kind, "texture_2d");
    assert_eq!(find("ro_i32").storage_format, None);
    assert_eq!(find("ro_i32").sample_type, Some("sint"));

    assert_eq!(find("ro_f32").kind, "texture_2d");
    assert_eq!(find("ro_f32").storage_format, None);
    assert_eq!(find("ro_f32").sample_type, Some("unfilterable-float"));

    assert_eq!(find("ro_unorm").kind, "texture_2d");
    assert_eq!(find("ro_unorm").storage_format, None);
    assert_eq!(find("ro_unorm").sample_type, None);

    validate_and_roundtrip(&module);
}

#[test]
fn wgsl_compact_shortens_hoisted_ro_pack_locals() {
    let input = "@group(3) @binding(5) var<storage, read> pg6_ro_pack: array<u32>;\n\
                 @group(0) @binding(0) var<storage, read_write> dst: array<u32>;\n\
                 @compute @workgroup_size(1, 1, 1)\n\
                 fn main() {\n\
                   let _pg6_ro_base_0: u32 = pg6_ro_pack[0u];\n\
                   let _pg6_ro_len_0: u32 = pg6_ro_pack[1u];\n\
                   var acc: u32 = 0u;\n\
                   if (0u < _pg6_ro_len_0) {\n\
                     acc = acc + pg6_ro_pack[_pg6_ro_base_0 + 0u];\n\
                   }\n\
                   if (1u < _pg6_ro_len_0) {\n\
                     acc = acc + pg6_ro_pack[_pg6_ro_base_0 + 1u];\n\
                   }\n\
                   dst[0] = acc;\n\
                 }\n";
    let compacted = compact_wgsl_temp_names(input);
    assert!(compacted.len() < input.len(), "compacted:\n{compacted}");
    assert!(
        !compacted.contains("_pg6_ro_base_0") && !compacted.contains("_pg6_ro_len_0"),
        "hoisted ro_pack locals must be shortened:\n{compacted}"
    );
    assert!(
        compacted.contains("pg6_ro_pack"),
        "module-scope global name must be preserved:\n{compacted}"
    );
    assert_eq!(
        compact_wgsl_temp_names(&compacted),
        compacted,
        "compaction must be idempotent"
    );
    let reparsed = naga::front::wgsl::parse_str(&compacted)
        .unwrap_or_else(|e| panic!("compacted WGSL parse failed:\n{}\n{compacted}", e.emit_to_string(&compacted)));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("compacted WGSL validate failed:\n{}", e.emit_to_string(&compacted)));
}
