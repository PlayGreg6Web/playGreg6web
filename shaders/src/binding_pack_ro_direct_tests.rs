use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::*;
use crate::binding_pack::{
    StageBindingLimitAudit, compact_module_bindings_with_packs,
    compact_module_bindings_with_ro_pack,
};
use crate::convert::ShaderStage;
use crate::rdna2_to_wgsl::WgslBindingSource;
use crate::reflect::{SidecarBuildOptions, SidecarStageInput, StageReflectionSidecar};

fn roundtrip(module: &Module) -> String {
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validate failed:\n{}", e.emit_to_string("")));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty())
            .expect("WGSL emit");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("reparse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("revalidate failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    wgsl
}

fn sb(binding: u32, writable: bool, name: String) -> WgslBindingInfo {
    WgslBindingInfo {
        group: 0,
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
        source: Some(WgslBindingSource::Table {
            user_sgpr: 4,
            table_byte_offset: binding * 32,
        }),
        unresolved_reason: None,
        sample_type: None,
    }
}

/// `rw` writable + `ro` read-only `array<u32>` storage buffers, each RO buffer read at a dynamic
/// index and through `arrayLength`, in a compute (or fragment) entry point.
fn shader(rw: u32, ro: u32, compute: bool) -> (Module, Vec<WgslBindingInfo>) {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..rw {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read_write> rw{i}: array<u32>;"
        );
        bindings.push(sb(i, true, format!("rw{i}")));
    }
    for i in 0..ro {
        let b = 32 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
        );
        bindings.push(sb(b, false, format!("ro{i}")));
    }
    if compute {
        wgsl.push_str("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  let i = gid.x;\n");
    } else {
        wgsl.push_str(
            "@fragment\nfn main(@builtin(position) p: vec4<f32>) {\n  let i = u32(p.x);\n",
        );
    }
    wgsl.push_str("  var acc: u32 = 0u;\n");
    for i in 0..ro {
        let _ = writeln!(wgsl, "  acc = acc + ro{i}[i] + arrayLength(&ro{i});");
    }
    for i in 0..rw {
        let _ = writeln!(wgsl, "  rw{i}[i] = acc;");
    }
    wgsl.push_str("}\n");
    (
        naga::front::wgsl::parse_str(&wgsl).expect("parse"),
        bindings,
    )
}

fn pack(module: &mut Module, bindings: &mut Vec<WgslBindingInfo>) -> Option<StageRoPack> {
    compact_module_bindings_with_ro_pack(
        module,
        bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    )
    .1
}

#[test]
fn alternate_count_is_free_slots_capped_by_packed_ro_slots_and_max() {
    assert_eq!(direct_alternate_count(0, 9), 0);
    assert_eq!(direct_alternate_count(3, 9), 3);
    assert_eq!(direct_alternate_count(9, 2), 2);
    assert_eq!(direct_alternate_count(20, 20), RO_PACK_MAX_DIRECT);
}

#[test]
fn compute_stage_gets_every_free_slot_as_an_alternate_and_stays_at_16_storage_buffers() {
    // 6 RW + 12 RO = 18 SB: all 12 RO are packed, 6 RW + pg6_ro_pack leave 9 alternates.
    let (mut module, mut bindings) = shader(6, 12, true);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert_eq!(rp.entries.len(), 12);
    assert_eq!(rp.direct, (40..49).collect::<Vec<u32>>());
    assert_eq!(
        StageBindingCounts::from_naga_module(&module).storage_buffers,
        16
    );
    let limits = StageBindingLimits::webgpu_d3d12();
    assert!(
        StageBindingLimitAudit::audit_wgsl_bindings(&bindings, false, false, limits)
            .within_limits()
    );

    let wgsl = roundtrip(&module);
    for j in 0..9 {
        assert!(
            wgsl.contains(&format!(
                "@group(3) @binding({}) var<storage> {RO_DIRECT_GLOBAL_PREFIX}{j}",
                40 + j
            )) || wgsl.contains(&format!("@group(3) @binding({})", 40 + j)),
            "{wgsl}"
        );
    }
    assert!(!wgsl.contains("@group(3) @binding(49)"), "{wgsl}");
    assert!(wgsl.contains("switch"), "{wgsl}");
    assert!(
        wgsl.contains("2147483647u"),
        "len must mask the direct flag:\n{wgsl}"
    );
    assert!(
        wgsl.contains("2147483648u"),
        "u32 must test the direct flag:\n{wgsl}"
    );
}

#[test]
fn caps_alternates_at_the_packed_read_only_storage_slots() {
    // 10 RW + 7 RO = 17 SB: 7 packed, 10 RW + pg6_ro_pack leave 5 free, so 5 alternates.
    let (mut module, mut bindings) = shader(10, 7, true);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert_eq!(rp.entries.len(), 7);
    assert_eq!(rp.direct, vec![40, 41, 42, 43, 44]);
    assert_eq!(
        StageBindingCounts::from_naga_module(&module).storage_buffers,
        16
    );
    roundtrip(&module);
}

#[test]
fn no_alternates_without_a_free_slot_or_outside_compute() {
    // 15 RW + 3 RO: 15 RW + pg6_ro_pack fill all 16 slots.
    let (mut module, mut bindings) = shader(15, 3, true);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert!(rp.direct.is_empty());
    let wgsl = roundtrip(&module);
    assert!(!wgsl.contains(RO_DIRECT_GLOBAL_PREFIX), "{wgsl}");
    assert!(
        !wgsl.contains("2147483648u"),
        "unchanged helper expected:\n{wgsl}"
    );

    // A fragment stage keeps the minimal selection and gets no alternates.
    let (mut module, mut bindings) = shader(4, 14, false);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert_eq!(rp.entries.len(), 3); // 18 SB + pg6_ro_pack - 16
    assert!(rp.direct.is_empty());
    assert!(!roundtrip(&module).contains(RO_DIRECT_GLOBAL_PREFIX));
}

#[test]
fn st_spill_takes_its_slot_before_the_alternates() {
    // 6 RW + 12 RO + 9 write-only storage textures (limit 8): st_spill needs one storage buffer.
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..6u32 {
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({i}) var<storage, read_write> rw{i}: array<u32>;"
        );
        bindings.push(sb(i, true, format!("rw{i}")));
    }
    for i in 0..12u32 {
        let b = 32 + i;
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({b}) var<storage, read> ro{i}: array<u32>;"
        );
        bindings.push(sb(b, false, format!("ro{i}")));
    }
    for i in 0..9u32 {
        let b = 64 + i;
        let _ = writeln!(
            wgsl,
            "@group(1) @binding({b}) var st{i}: texture_storage_2d<rgba8unorm, write>;"
        );
        bindings.push(WgslBindingInfo {
            group: 1,
            binding: b,
            kind: "storage-texture",
            name: format!("st{i}"),
            view_dimension: Some("2d"),
            storage_format: Some(crate::rdna2_to_wgsl::WGPU_STORAGE_FORMAT_RGBA8_UNORM),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 6,
                table_byte_offset: i * 32,
            }),
            unresolved_reason: None,
            sample_type: None,
        });
    }
    wgsl.push_str("@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n  var acc: u32 = 0u;\n");
    for i in 0..12u32 {
        let _ = writeln!(wgsl, "  acc = acc + ro{i}[gid.x];");
    }
    for i in 0..6u32 {
        let _ = writeln!(wgsl, "  rw{i}[gid.x] = acc;");
    }
    for i in 0..9u32 {
        let _ = writeln!(
            wgsl,
            "  textureStore(st{i}, vec2<i32>(gid.xy), vec4<f32>(f32(acc)));"
        );
    }
    wgsl.push_str("}\n");
    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse");
    let (_, rp, st) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    let rp = rp.expect("ro_pack fires");
    if st.is_some() {
        assert_eq!(
            rp.direct.len(),
            8,
            "6 RW + pg6_ro_pack + pg6_st_spill leave 8"
        );
    } else {
        assert_eq!(rp.direct.len(), 9);
    }
    assert_eq!(
        StageBindingCounts::from_naga_module(&module).storage_buffers,
        16
    );
    roundtrip(&module);
}

#[test]
fn sidecar_carries_direct_bindings_and_round_trips() {
    let (mut module, mut bindings) = shader(10, 7, true);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    let sidecar = StageReflectionSidecar::build(
        &[SidecarStageInput {
            hash: 0x1234,
            stage: ShaderStage::Compute,
            bindings: &bindings,
            vertex_inputs: &[],
            vertex_input_mode: "none",
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: Some(&rp),
            st_spill: None,
        }],
        &SidecarBuildOptions::default(),
    );
    assert!(sidecar.validate().is_empty(), "{:?}", sidecar.validate());
    let json = sidecar.render_json();
    assert!(json.contains("\"direct\": [40, 41, 42, 43, 44]"), "{json}");
    let parsed = StageReflectionSidecar::parse_json(&json).expect("parse back");
    assert_eq!(parsed.stages, sidecar.stages);
    assert_eq!(
        parsed.stages[&0x1234]
            .ro_pack
            .as_ref()
            .expect("ro_pack")
            .direct,
        rp.direct
    );

    // A gap or a binding outside 40.. is rejected.
    let bad = json.replace("[40, 41, 42, 43, 44]", "[40, 42]");
    assert!(
        !StageReflectionSidecar::parse_json(&bad)
            .expect("parses")
            .validate()
            .is_empty()
    );
}

#[test]
fn high_load_compute_keeps_hottest_ro_buffers_direct_and_caps_dynamic_switch_to_5() {
    // 20 read-only storage buffers + 2 RW storage buffers (total 22 > 16).
    // Give the first 10 RO buffers 10 loads each (100 loads > threshold 64) and the remaining 10
    // RO buffers 1 load each (10 loads). With 2 RW + 1 pg6_ro_pack + 5 dynamic alternates = 8,
    // exactly 8 hottest RO buffers stay statically direct and 12 colder buffers pack into
    // `pg6_ro_pack` with 5 dynamic alternates (`[40, 41, 42, 43, 44]`).
    let mut wgsl = String::new();
    let mut bindings = Vec::new();
    for i in 0..20u32 {
        wgsl.push_str(&format!(
            "@group(0) @binding({i}) var<storage, read> ro{i}: array<u32>;\n"
        ));
        bindings.push(sb(i, false, format!("ro{i}")));
    }
    for i in 0..2u32 {
        let b = 20 + i;
        wgsl.push_str(&format!(
            "@group(0) @binding({b}) var<storage, read_write> rw{i}: array<u32>;\n"
        ));
        bindings.push(sb(b, true, format!("rw{i}")));
    }
    wgsl.push_str("@compute @workgroup_size(1) fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n");
    wgsl.push_str("  var acc: u32 = 0u;\n");
    for i in 0..10u32 {
        for k in 0..10u32 {
            wgsl.push_str(&format!("  acc = acc + ro{i}[id.x + {k}u];\n"));
        }
    }
    for i in 10..20u32 {
        wgsl.push_str(&format!("  acc = acc + ro{i}[id.x];\n"));
    }
    wgsl.push_str("  rw0[0] = acc; rw1[0] = acc;\n}\n");

    let mut module = naga::front::wgsl::parse_str(&wgsl).expect("parse");
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert_eq!(rp.entries.len(), 12, "only the 12 colder RO buffers should pack");
    assert_eq!(
        rp.direct,
        vec![40, 41, 42, 43, 44],
        "dynamic switch capped to 5 alternates"
    );
    assert_eq!(
        StageBindingCounts::from_naga_module(&module).storage_buffers,
        16,
        "2 RW + 8 hot direct + 1 pg6_ro_pack + 5 dynamic alternates = 16"
    );
    // Verify at least 8 of the 10 hot buffers (bindings 0..10) stayed unpacked as direct bindings.
    let kept_hot = (0..10u32)
        .filter(|&i| bindings.iter().any(|b| b.group == 0 && b.binding == i))
        .count();
    assert_eq!(kept_hot, 8, "8 hottest RO buffers must stay direct");
    let out_wgsl = roundtrip(&module);
    assert!(out_wgsl.contains("pg6_ro_direct_4"));
    assert!(!out_wgsl.contains("pg6_ro_direct_5"));
}

#[test]
fn direct_header_uses_28bit_rel_offset_and_4bit_slot_shift() {
    assert_eq!(RO_DIRECT_SLOT_SHIFT, 28);
    assert_eq!(RO_DIRECT_REL_WORD_MASK, 0x0fff_ffff);
    // Verify every direct slot j in 0..RO_PACK_MAX_DIRECT round-trips cleanly with a 28-bit offset.
    for j in 0..RO_PACK_MAX_DIRECT {
        for rel in [0u32, 63, 45_613_056, RO_DIRECT_REL_WORD_MASK] {
            let hdr = (j << RO_DIRECT_SLOT_SHIFT) | rel;
            assert_eq!(hdr >> RO_DIRECT_SLOT_SHIFT, j);
            assert_eq!(hdr & RO_DIRECT_REL_WORD_MASK, rel);
        }
    }

    let (mut module, mut bindings) = shader(6, 12, true);
    let rp = pack(&mut module, &mut bindings).expect("ro_pack fires");
    assert!(!rp.direct.is_empty());
    let wgsl = roundtrip(&module);
    assert!(
        wgsl.contains("268435455u"),
        "pg6_ro_pack_u32 must mask 28-bit relative word offset (0x0fffffffu):\n{wgsl}"
    );
    assert!(
        wgsl.contains(">> 28u"),
        "pg6_ro_pack_u32 must extract 4-bit direct slot index via `>> 28u`:\n{wgsl}"
    );
    assert!(
        !wgsl.contains(">> 8u"),
        "old 8-bit direct slot shift must not remain:\n{wgsl}"
    );
}

#[test]
fn rt_arena_and_mesh_output_compute_stages_get_direct_alternates_within_limits() {
    // RT-arena (6 reserved storage slots) + 2 RW + 10 RO = 18 SB (> 16).
    // Packing all 10 RO leaves 6 (rt) + 2 (RW) + 1 (pg6_ro_pack) = 9 -> 7 free slots for direct alternates.
    let (mut module, mut bindings) = shader(2, 10, true);
    let (_, rp, _) = compact_module_bindings_with_packs(
        &mut module,
        &mut bindings,
        true,
        false,
        &std::collections::BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    let rp = rp.expect("ro_pack fires on RT-arena compute stage");
    assert!(!rp.direct.is_empty(), "RT-arena compute stage should receive direct alternates");
    assert!(
        StageBindingCounts::from_naga_module(&module).storage_buffers + 6 <= 16,
        "RT-arena + direct alternates must stay within 16 storage buffers"
    );
    roundtrip(&module);

    // Mesh-output (1 reserved storage slot) + 8 RW + 10 RO = 19 SB (> 16).
    let (mut mesh_mod, mut mesh_bindings) = shader(8, 10, true);
    let (_, mesh_rp, _) = compact_module_bindings_with_packs(
        &mut mesh_mod,
        &mut mesh_bindings,
        false,
        true,
        &std::collections::BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    let mesh_rp = mesh_rp.expect("ro_pack fires on mesh-output compute stage");
    assert!(!mesh_rp.direct.is_empty(), "mesh-output compute stage should receive direct alternates");
    assert!(
        StageBindingCounts::from_naga_module(&mesh_mod).storage_buffers + 1 <= 16,
        "mesh-output + direct alternates must stay within 16 storage buffers"
    );
    roundtrip(&mesh_mod);
}
