use naga::TypeInner;

use crate::convert::ShaderStage;

use super::pipeline::merge_layouts;
use super::tests::{
    COMPUTE_A, VERTEX_WGSL, buffer, find, parse_json, parse_wgsl, reflect_wgsl, tex, validate,
};
use super::types::MAX_REFLECTED_GROUPS;
use super::*;

// -- S51 determinism, classification & edge-case guards -------------------

#[test]
fn deterministic_binding_sort_order_and_canonical_serialization() {
    // Same resources declared in scrambled vs ascending order must yield identical
    // reflection bindings, layout hashes, and rendered manifest JSON.
    let scrambled_src = r#"
@group(2) @binding(3) var uav_tex: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(2) var cmp_smp: sampler_comparison;
@group(0) @binding(4) var<storage, read_write> uav_buf: array<u32>;
@group(0) @binding(1) var srv_tex: texture_2d<f32>;
@group(1) @binding(0) var lin_smp: sampler;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(0) var<uniform> cbv: vec4<f32>;
@group(0) @binding(2) var<storage, read> srv_buf: array<vec4<f32>>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
let s = textureSampleLevel(srv_tex, lin_smp, vec2<f32>(0.5), 0.0);
let d = textureSampleCompareLevel(depth_tex, cmp_smp, vec2<f32>(0.5), 0.5);
let v = cbv + srv_buf[gid.x] + s + vec4<f32>(d);
uav_buf[gid.x] = u32(v.x);
textureStore(uav_tex, vec2<i32>(gid.xy), v);
}
"#;
    let ordered_src = r#"
@group(0) @binding(0) var<uniform> cbv: vec4<f32>;
@group(0) @binding(1) var srv_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> srv_buf: array<vec4<f32>>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var<storage, read_write> uav_buf: array<u32>;
@group(1) @binding(0) var lin_smp: sampler;
@group(1) @binding(2) var cmp_smp: sampler_comparison;
@group(2) @binding(3) var uav_tex: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
let s = textureSampleLevel(srv_tex, lin_smp, vec2<f32>(0.5), 0.0);
let d = textureSampleCompareLevel(depth_tex, cmp_smp, vec2<f32>(0.5), 0.5);
let v = cbv + srv_buf[gid.x] + s + vec4<f32>(d);
uav_buf[gid.x] = u32(v.x);
textureStore(uav_tex, vec2<i32>(gid.xy), v);
}
"#;
    let ep_scrambled = reflect_wgsl(scrambled_src);
    let ep_ordered = reflect_wgsl(ordered_src);
    assert_eq!(ep_scrambled, ep_ordered);

    let slots: Vec<(u32, u32)> = ep_scrambled
        .bindings
        .iter()
        .map(|b| (b.group, b.binding))
        .collect();
    assert_eq!(
        slots,
        vec![(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 0), (1, 2), (2, 3)]
    );

    let conv = RegisterConvention::default();
    let json_a = build_layout_manifest(
        &[ShaderReflection {
            hash: 0xabcd,
            entry: ep_scrambled.clone(),
        }],
        &[vec![0xabcd]],
        &conv,
    )
    .unwrap()
    .render_json();
    let mut reversed_entry = ep_ordered.clone();
    reversed_entry.bindings.reverse();
    let json_b = build_layout_manifest(
        &[ShaderReflection {
            hash: 0xabcd,
            entry: reversed_entry,
        }],
        &[vec![0xabcd]],
        &conv,
    )
    .unwrap()
    .render_json();
    assert_eq!(json_a, json_b);

    // BindGroupLayoutDesc canonical_json and content_hash are invariant to entry order.
    let e0 = LayoutEntry {
        binding: 0,
        visibility: VISIBILITY_COMPUTE,
        layout: buffer(BufferBindingType::Uniform, 16),
    };
    let e1 = LayoutEntry {
        binding: 4,
        visibility: VISIBILITY_COMPUTE,
        layout: buffer(BufferBindingType::Storage, 4),
    };
    let bgl_sorted = BindGroupLayoutDesc {
        entries: vec![e0, e1],
    };
    let bgl_unsorted = BindGroupLayoutDesc {
        entries: vec![e1, e0],
    };
    assert_eq!(bgl_sorted.canonical_json(), bgl_unsorted.canonical_json());
    assert_eq!(bgl_sorted.content_hash(), bgl_unsorted.content_hash());

    // Cross-stage BindingConflict and check_pipeline_limits are stage-order invariant.
    let vs = reflect_wgsl(VERTEX_WGSL);
    let fs_conflict = reflect_wgsl(
        r#"
@group(0) @binding(0) var clash: texture_2d<f32>;
@fragment
fn fs_main() -> @location(8) vec4<f32> {
return textureLoad(clash, vec2<i32>(0), 0);
}
"#,
    );
    assert_eq!(
        merge_pipeline(&[&vs, &fs_conflict]),
        merge_pipeline(&[&fs_conflict, &vs]),
        "conflict first/second ordering must not depend on input slice order"
    );

    let mut vs_limit = reflect_wgsl(VERTEX_WGSL);
    vs_limit.vertex_inputs.push(ShaderIo {
        location: 16,
        wgsl_type: "vec4<f32>".to_string(),
        vertex_format: Some("float32x4"),
    });
    let empty_layout = PipelineLayoutDesc::default();
    assert_eq!(
        check_pipeline_limits(&empty_layout, &[&vs_limit, &fs_conflict]),
        check_pipeline_limits(&empty_layout, &[&fs_conflict, &vs_limit]),
        "limit violation ordering must not depend on stage slice order"
    );
}

#[test]
fn classifies_cbv_srv_uav_and_sampler_resources_with_register_shifts() {
    let src = r#"
@group(0) @binding(0) var<uniform> cbv0: vec4<f32>;
@group(0) @binding(100) var<storage, read> srv_buf0: array<u32>;
@group(0) @binding(101) var srv_tex_filt: texture_2d<f32>;
@group(0) @binding(102) var srv_tex_load: texture_2d<f32>;
@group(0) @binding(103) var srv_depth: texture_depth_2d;
@group(0) @binding(200) var<storage, read_write> uav_buf0: array<u32>;
@group(0) @binding(201) var uav_tex0: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(300) var smp_filt: sampler;
@group(0) @binding(301) var smp_cmp: sampler_comparison;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
let a = textureSample(srv_tex_filt, smp_filt, uv);
let b = textureLoad(srv_tex_load, vec2<i32>(0), 0);
let d = textureSampleCompare(srv_depth, smp_cmp, uv, 0.5);
uav_buf0[0] = srv_buf0[0];
textureStore(uav_tex0, vec2<i32>(0), a + b);
return cbv0 + a + b + vec4<f32>(d);
}
"#;
    let (module, info) = parse_wgsl(src);
    let convention = RegisterConvention {
        shift_b: 0,
        shift_t: 100,
        shift_u: 200,
        shift_s: 300,
    };
    let ep = reflect_entry_point(&module, &info, 0, None, &convention).unwrap();
    assert!(ep.layout_complete());

    let check = |binding: u32,
                 resource: ResourceKind,
                 class: RegisterClass,
                 index: u32,
                 layout: BindingLayout| {
        let b = find(&ep, 0, binding);
        assert_eq!(b.resource, resource, "binding {binding} resource");
        assert_eq!(
            b.register,
            Some(D3dRegister {
                class,
                index,
                space: 0
            }),
            "binding {binding} register"
        );
        assert_eq!(b.layout, Some(layout), "binding {binding} layout");
    };

    check(
        0,
        ResourceKind::Buffer,
        RegisterClass::B,
        0,
        buffer(BufferBindingType::Uniform, 16),
    );
    check(
        100,
        ResourceKind::Buffer,
        RegisterClass::T,
        0,
        buffer(BufferBindingType::ReadOnlyStorage, 4),
    );
    check(
        101,
        ResourceKind::Texture,
        RegisterClass::T,
        1,
        tex(TextureSampleType::Float, TextureViewDimension::D2),
    );
    check(
        102,
        ResourceKind::Texture,
        RegisterClass::T,
        2,
        tex(
            TextureSampleType::UnfilterableFloat,
            TextureViewDimension::D2,
        ),
    );
    check(
        103,
        ResourceKind::Texture,
        RegisterClass::T,
        3,
        tex(TextureSampleType::Depth, TextureViewDimension::D2),
    );
    check(
        200,
        ResourceKind::Buffer,
        RegisterClass::U,
        0,
        buffer(BufferBindingType::Storage, 4),
    );
    check(
        201,
        ResourceKind::StorageTexture,
        RegisterClass::U,
        1,
        BindingLayout::StorageTexture {
            access: StorageTextureAccess::WriteOnly,
            format: "rgba8unorm",
            view_dimension: TextureViewDimension::D2,
        },
    );
    check(
        300,
        ResourceKind::Sampler,
        RegisterClass::S,
        0,
        BindingLayout::Sampler {
            ty: SamplerBindingType::Filtering,
        },
    );
    check(
        301,
        ResourceKind::Sampler,
        RegisterClass::S,
        1,
        BindingLayout::Sampler {
            ty: SamplerBindingType::Comparison,
        },
    );
}

#[test]
fn guards_duplicate_group_binding_collisions_within_a_single_stage() {
    let src = r#"
@group(0) @binding(0) var<uniform> first_cb: vec4<f32>;
@group(0) @binding(1) var<uniform> second_cb: vec4<f32>;
@group(1) @binding(0) var<storage, read_write> out_buf: vec4<f32>;

@compute @workgroup_size(1)
fn cs_main() {
out_buf = first_cb + second_cb;
}
"#;
    let (mut module, info) = parse_wgsl(src);
    // Force a duplicate (group=0, binding=0) collision on two statically used globals.
    for (_, var) in module.global_variables.iter_mut() {
        if var.name.as_deref() == Some("second_cb") {
            var.binding = Some(naga::ResourceBinding {
                group: 0,
                binding: 0,
            });
        }
    }
    let err =
        reflect_entry_point(&module, &info, 0, None, &RegisterConvention::default())
            .unwrap_err();
    match err {
        ReflectError::BindingConflict {
            group,
            binding,
            first,
            second,
        } => {
            assert_eq!((group, binding), (0, 0));
            assert_eq!(first.name.as_deref(), Some("first_cb"));
            assert_eq!(second.name.as_deref(), Some("second_cb"));
        }
        other => panic!("expected intra-stage BindingConflict, got {other:?}"),
    }

    // Manually constructed EntryPointReflection with identical duplicate bindings must also
    // fail stage_layout and merge_pipeline instead of silently collapsing them.
    let dup_binding = |name: &str| ReflectedBinding {
        group: 1,
        binding: 2,
        name: Some(name.to_string()),
        resource: ResourceKind::Buffer,
        layout: Some(buffer(BufferBindingType::Uniform, 16)),
        binding_array: None,
        register: Some(D3dRegister {
            class: RegisterClass::B,
            index: 2,
            space: 1,
        }),
        spirv: Some(SpirvBinding { set: 1, binding: 2 }),
        root_constants: false,
    };
    let ep = EntryPointReflection {
        name: "cs_dup".to_string(),
        stage: ShaderStage::Compute,
        bindings: vec![dup_binding("b_second"), dup_binding("b_first")],
        vertex_inputs: vec![],
        fragment_outputs: vec![],
        workgroup_size: Some([1, 1, 1]),
        requires_lowering: vec![],
    };
    let err = stage_layout(&ep).unwrap_err();
    match err {
        ReflectError::BindingConflict {
            group,
            binding,
            first,
            second,
        } => {
            assert_eq!((group, binding), (1, 2));
            assert_eq!(first.name.as_deref(), Some("b_first"));
            assert_eq!(second.name.as_deref(), Some("b_second"));
        }
        other => panic!("expected stage_layout BindingConflict, got {other:?}"),
    }
    assert!(matches!(
        merge_pipeline(&[&ep]),
        Err(ReflectError::BindingConflict {
            group: 1,
            binding: 2,
            ..
        })
    ));
}

#[test]
fn guards_zero_size_buffer_bindings_without_panicking() {
    let src = r#"
struct NonEmpty { v: vec4<f32> }
@group(0) @binding(0) var<uniform> zero_cbv: NonEmpty;
@group(0) @binding(1) var<storage, read_write> zero_uav: NonEmpty;
@group(0) @binding(2) var<uniform> valid_cbv: vec4<f32>;

@compute @workgroup_size(1)
fn cs_main() {
zero_uav.v = zero_cbv.v + valid_cbv;
}
"#;
    let (mut module, info) = parse_wgsl(src);
    let empty_struct_ty = module.types.insert(
        naga::Type {
            name: Some("EmptyStruct".to_string()),
            inner: TypeInner::Struct {
                members: Vec::new(),
                span: 0,
            },
        },
        naga::Span::UNDEFINED,
    );
    for (_, var) in module.global_variables.iter_mut() {
        if matches!(var.name.as_deref(), Some("zero_cbv" | "zero_uav")) {
            var.ty = empty_struct_ty;
        }
    }

    let ep = reflect_entry_point(&module, &info, 0, None, &RegisterConvention::default())
        .expect("zero-size buffers must be guarded without panicking");
    assert!(!ep.layout_complete());
    assert_eq!(find(&ep, 0, 0).layout, None);
    assert_eq!(find(&ep, 0, 1).layout, None);
    assert_eq!(
        find(&ep, 0, 2).layout,
        Some(buffer(BufferBindingType::Uniform, 16))
    );
    assert_eq!(ep.requires_lowering.len(), 2);
    assert!(
        ep.requires_lowering.iter().all(|need| {
            need.kind == LoweringKind::UnsupportedResource
                && need.detail.contains("zero-size")
        }),
        "{:#?}",
        ep.requires_lowering
    );

    // Only the valid non-zero buffer enters the WebGPU bind group layout.
    let layout = stage_layout(&ep).unwrap();
    assert_eq!(layout.bind_group_layouts.len(), 1);
    assert_eq!(layout.bind_group_layouts[0].entries.len(), 1);
    assert_eq!(layout.bind_group_layouts[0].entries[0].binding, 2);

    // DXIL-style unknown-size (0) buffer layouts still merge and limit-check cleanly.
    let merged = merge_layouts(
        buffer(BufferBindingType::Uniform, 0),
        buffer(BufferBindingType::Uniform, 64),
    );
    assert_eq!(merged, Some(buffer(BufferBindingType::Uniform, 64)));
}

#[test]
fn guards_out_of_range_indices_and_empty_inputs_without_panicking() {
    // Empty Naga module: reflect_module returns empty vec, reflect_entry_point returns error.
    let empty_module = naga::Module::default();
    let empty_info = validate(&empty_module, "");
    assert_eq!(
        reflect_module(
            &empty_module,
            &empty_info,
            None,
            &RegisterConvention::default()
        ),
        Ok(Vec::new())
    );
    assert_eq!(
        reflect_entry_point(
            &empty_module,
            &empty_info,
            0,
            None,
            &RegisterConvention::default()
        ),
        Err(ReflectError::EntryPointIndexOutOfRange { index: 0, count: 0 })
    );

    // Single-entry module with out-of-range entry point index.
    let (mut module, info) = parse_wgsl(COMPUTE_A);
    assert_eq!(
        reflect_entry_point(&module, &info, 1, None, &RegisterConvention::default()),
        Err(ReflectError::EntryPointIndexOutOfRange { index: 1, count: 1 })
    );
    assert_eq!(
        reflect_entry_point(
            &module,
            &info,
            usize::MAX,
            None,
            &RegisterConvention::default()
        ),
        Err(ReflectError::EntryPointIndexOutOfRange {
            index: usize::MAX,
            count: 1
        })
    );

    // Out-of-range group index in reflect_entry_point and merge_stages.
    for (_, var) in module.global_variables.iter_mut() {
        var.binding = Some(naga::ResourceBinding {
            group: MAX_REFLECTED_GROUPS,
            binding: 0,
        });
    }
    assert_eq!(
        reflect_entry_point(&module, &info, 0, None, &RegisterConvention::default()),
        Err(ReflectError::GroupIndexTooLarge {
            group: MAX_REFLECTED_GROUPS,
            max: MAX_REFLECTED_GROUPS,
        })
    );

    let huge_group_ep = EntryPointReflection {
        name: "cs_oob".to_string(),
        stage: ShaderStage::Compute,
        bindings: vec![ReflectedBinding {
            group: u32::MAX,
            binding: u32::MAX,
            name: Some("oob".to_string()),
            resource: ResourceKind::Buffer,
            layout: None,
            binding_array: None,
            register: None,
            spirv: None,
            root_constants: false,
        }],
        vertex_inputs: vec![],
        fragment_outputs: vec![],
        workgroup_size: Some([1, 1, 1]),
        requires_lowering: vec![],
    };
    assert_eq!(
        stage_layout(&huge_group_ep),
        Err(ReflectError::GroupIndexTooLarge {
            group: u32::MAX,
            max: MAX_REFLECTED_GROUPS,
        })
    );

    // Extreme binding/location u32::MAX must not overflow u64 limit calculations.
    let extreme_vs = EntryPointReflection {
        name: "vs_max".to_string(),
        stage: ShaderStage::Vertex,
        bindings: vec![ReflectedBinding {
            group: 0,
            binding: u32::MAX,
            name: Some("far_cb".to_string()),
            resource: ResourceKind::Buffer,
            layout: Some(buffer(BufferBindingType::Uniform, 16)),
            binding_array: None,
            register: None,
            spirv: None,
            root_constants: false,
        }],
        vertex_inputs: vec![ShaderIo {
            location: u32::MAX,
            wgsl_type: "vec4<f32>".to_string(),
            vertex_format: Some("float32x4"),
        }],
        fragment_outputs: vec![],
        workgroup_size: None,
        requires_lowering: vec![],
    };
    let extreme_layout = stage_layout(&extreme_vs).unwrap();
    let violations = check_pipeline_limits(&extreme_layout, &[&extreme_vs]);
    assert!(
        violations
            .iter()
            .any(|v| v.limit == "maxBindingsPerBindGroup"
                && v.count == u64::from(u32::MAX) + 1)
    );
    assert!(
        violations
            .iter()
            .any(|v| v.limit == "maxVertexAttributes" && v.count == u64::from(u32::MAX) + 1)
    );

    // Empty manifest, empty pipeline list, and binding-free fullscreen vertex shader.
    let empty_manifest =
        build_layout_manifest(&[], &[], &RegisterConvention::default()).unwrap();
    let parsed = parse_json(&empty_manifest.render_json());
    assert_eq!(parsed.get("bind_group_layouts").unwrap().as_obj().unwrap().len(), 0);
    assert_eq!(parsed.get("pipeline_layouts").unwrap().as_obj().unwrap().len(), 0);
    assert_eq!(parsed.get("shaders").unwrap().as_obj().unwrap().len(), 0);
    assert_eq!(parsed.get("pipelines").unwrap().as_obj().unwrap().len(), 0);

    assert_eq!(parse_pipeline_list("").unwrap(), Vec::<Vec<u64>>::new());
    assert_eq!(
        parse_pipeline_list("  # comment only\n\n").unwrap(),
        Vec::<Vec<u64>>::new()
    );
    assert!(matches!(
        build_layout_manifest(&[], &[vec![]], &RegisterConvention::default()),
        Err(ReflectError::InvalidPipelineStages { stages }) if stages.is_empty()
    ));

    let fullscreen_vs = reflect_wgsl(
        r#"
@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
return vec4<f32>(f32(vid), 0.0, 0.0, 1.0);
}
"#,
    );
    assert!(fullscreen_vs.bindings.is_empty());
    assert!(fullscreen_vs.layout_complete());
    let fs_layout = stage_layout(&fullscreen_vs).unwrap();
    assert!(fs_layout.bind_group_layouts.is_empty());
    assert!(check_pipeline_limits(&fs_layout, &[&fullscreen_vs]).is_empty());
}
