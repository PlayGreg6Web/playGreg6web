use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::AddressSpace;
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};

use crate::convert::test_spirv::SpirvBuilder;
use crate::convert::{ConvertOptions, ShaderStage, fnv1a_64, format_shader_hash};
use crate::lower::lower_module_for_webgpu;

use super::*;

// -- fixtures -----------------------------------------------------------

pub(super) fn parse_wgsl(src: &str) -> (naga::Module, ModuleInfo) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|err| panic!("WGSL parse failed:\n{}", err.emit_to_string(src)));
    let info = validate(&module, src);
    (module, info)
}

pub(super) fn validate(module: &naga::Module, src: &str) -> ModuleInfo {
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .unwrap_or_else(|err| panic!("validation failed:\n{}", err.emit_to_string(src)))
}

pub(super) fn reflect_wgsl(src: &str) -> EntryPointReflection {
    let (module, info) = parse_wgsl(src);
    assert_eq!(
        module.entry_points.len(),
        1,
        "fixture must have one entry point"
    );
    reflect_entry_point(&module, &info, 0, None, &RegisterConvention::default())
        .expect("reflection should succeed")
}

pub(super) fn find(ep: &EntryPointReflection, group: u32, binding: u32) -> &ReflectedBinding {
    ep.bindings
        .iter()
        .find(|b| b.group == group && b.binding == binding)
        .unwrap_or_else(|| panic!("missing @group({group}) @binding({binding}) in {ep:#?}"))
}

pub(super) fn tex(sample_type: TextureSampleType, view_dimension: TextureViewDimension) -> BindingLayout {
    BindingLayout::Texture {
        sample_type,
        view_dimension,
        multisampled: false,
    }
}

pub(super) fn buffer(ty: BufferBindingType, min_binding_size: u64) -> BindingLayout {
    BindingLayout::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size,
    }
}

fn shader(hash: u64, src: &str) -> ShaderReflection {
    ShaderReflection {
        hash,
        entry: reflect_wgsl(src),
    }
}

const FRAGMENT_TEXTURES_WGSL: &str = r#"
@group(0) @binding(0) var s_lin: sampler;
@group(0) @binding(1) var s_cmp: sampler_comparison;
@group(0) @binding(2) var t1d: texture_1d<f32>;
@group(0) @binding(3) var t2d: texture_2d<f32>;
@group(0) @binding(4) var t2da: texture_2d_array<f32>;
@group(0) @binding(5) var tcube: texture_cube<f32>;
@group(0) @binding(6) var tcubea: texture_cube_array<f32>;
@group(0) @binding(7) var t3d: texture_3d<f32>;
@group(0) @binding(8) var tms: texture_multisampled_2d<f32>;
@group(0) @binding(9) var tdepth: texture_depth_2d;
@group(0) @binding(10) var tdepthcube: texture_depth_cube;
@group(0) @binding(11) var tdms: texture_depth_multisampled_2d;
@group(0) @binding(12) var ti: texture_2d<i32>;
@group(0) @binding(13) var tu: texture_2d<u32>;
@group(0) @binding(14) var tload: texture_2d<f32>;
@group(0) @binding(15) var unused_tex: texture_2d<f32>;
@group(1) @binding(0) var unused_sampler: sampler;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
var c = textureSample(t1d, s_lin, uv.x);
c += textureSample(t2d, s_lin, uv);
c += textureSample(t2da, s_lin, uv, 1);
c += textureSample(tcube, s_lin, vec3<f32>(uv, 1.0));
c += textureSample(tcubea, s_lin, vec3<f32>(uv, 1.0), 2);
c += textureSample(t3d, s_lin, vec3<f32>(uv, 0.5));
c += textureLoad(tms, vec2<i32>(0), 0);
let d = textureSampleCompare(tdepth, s_cmp, uv, 0.5)
    + textureSampleCompare(tdepthcube, s_cmp, vec3<f32>(uv, 1.0), 0.5)
    + textureLoad(tdms, vec2<i32>(0), 0);
let i = vec4<f32>(textureLoad(ti, vec2<i32>(0), 0));
let u = vec4<f32>(textureLoad(tu, vec2<i32>(0), 0));
c += textureLoad(tload, vec2<i32>(0), 0);
return c + i + u + vec4<f32>(d);
}
"#;

const COMPUTE_BUFFERS_WGSL: &str = r#"
struct Padded { a: f32, b: vec4<f32> }
struct Tail { header: vec3<f32>, count: u32, data: array<vec4<f32>> }
struct Unsized { values: array<u32> }

@group(0) @binding(0) var<uniform> padded: Padded;
@group(0) @binding(1) var<storage, read> tail: Tail;
@group(0) @binding(2) var<storage, read_write> out_buf: Unsized;
@group(0) @binding(3) var<uniform> scalar_u: vec3<f32>;
@group(1) @binding(0) var st_w: texture_storage_2d<rgba8unorm, write>;
@group(1) @binding(1) var st_r: texture_storage_2d_array<r32float, read>;
@group(1) @binding(2) var st_rw: texture_storage_3d<r32uint, read_write>;
@group(1) @binding(3) var st_1d: texture_storage_1d<rgba16float, write>;
@group(1) @binding(4) var st_bad_rw: texture_storage_2d<rgba8unorm, read_write>;
@group(1) @binding(5) var st_bad_fmt: texture_storage_2d<r8unorm, write>;
@group(2) @binding(0) var<storage, read_write> counter: atomic<u32>;
@group(2) @binding(1) var<storage, read> declared_only: Unsized;

@compute @workgroup_size(8, 4, 2)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
let v = padded.b + tail.data[id.x] + vec4<f32>(scalar_u, tail.header.x);
out_buf.values[id.x] = u32(v.x) + tail.count;
textureStore(st_w, vec2<i32>(id.xy), v);
let r = textureLoad(st_r, vec2<i32>(id.xy), 0);
let q = textureLoad(st_rw, vec3<i32>(id));
textureStore(st_rw, vec3<i32>(id), q);
textureStore(st_1d, i32(id.x), r);
textureStore(st_bad_rw, vec2<i32>(id.xy), textureLoad(st_bad_rw, vec2<i32>(id.xy)));
textureStore(st_bad_fmt, vec2<i32>(id.xy), v);
atomicAdd(&counter, 1u);
}
"#;

pub(super) const VERTEX_WGSL: &str = r#"
struct Camera { view_proj: mat4x4<f32> }
struct VsIn {
@location(0) pos: vec3<f32>,
@location(1) uv: vec2<f32>,
@location(3) bone: vec4<u32>,
@location(2) idx: i32,
}
struct VsOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(2) @binding(0) var<uniform> shared_small: vec4<f32>;

@vertex
fn vs_main(input: VsIn, @builtin(vertex_index) vi: u32) -> VsOut {
var out: VsOut;
let h = textureLoad(albedo, vec2<i32>(i32(vi), 0), 0).x;
out.pos = camera.view_proj * vec4<f32>(input.pos + vec3<f32>(h), 1.0)
    + shared_small + vec4<f32>(input.bone) + vec4<f32>(f32(input.idx));
out.uv = input.uv;
return out;
}
"#;

const FRAGMENT_WGSL: &str = r#"
struct Big { a: vec4<f32>, b: vec4<f32> }
struct FsOut { @location(0) color: vec4<f32>, @location(1) ids: vec2<u32> }

@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(2) @binding(0) var<uniform> shared_big: Big;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> FsOut {
var o: FsOut;
o.color = textureSample(albedo, samp, uv) + shared_big.a;
o.ids = vec2<u32>(1u, 2u);
return o;
}
"#;

// -- reflection -----------------------------------------------------------

#[test]
fn reflects_every_texture_and_sampler_kind_and_skips_unused_bindings() {
    use TextureSampleType as S;
    use TextureViewDimension as D;

    let ep = reflect_wgsl(FRAGMENT_TEXTURES_WGSL);
    assert_eq!(ep.stage, ShaderStage::Fragment);
    assert_eq!(ep.name, "fs_main");
    assert_eq!(
        ep.bindings.len(),
        15,
        "unused bindings must be skipped: {ep:#?}"
    );
    assert!(
        ep.bindings
            .iter()
            .all(|b| b.name.as_deref() != Some("unused_tex"))
    );
    assert!(ep.bindings.iter().all(|b| b.group == 0));

    let expect = [
        (
            0,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Filtering,
            },
        ),
        (
            1,
            BindingLayout::Sampler {
                ty: SamplerBindingType::Comparison,
            },
        ),
        (2, tex(S::Float, D::D1)),
        (3, tex(S::Float, D::D2)),
        (4, tex(S::Float, D::D2Array)),
        (5, tex(S::Float, D::Cube)),
        (6, tex(S::Float, D::CubeArray)),
        (7, tex(S::Float, D::D3)),
        (
            8,
            BindingLayout::Texture {
                sample_type: S::UnfilterableFloat,
                view_dimension: D::D2,
                multisampled: true,
            },
        ),
        (9, tex(S::Depth, D::D2)),
        (10, tex(S::Depth, D::Cube)),
        (
            11,
            BindingLayout::Texture {
                sample_type: S::Depth,
                view_dimension: D::D2,
                multisampled: true,
            },
        ),
        (12, tex(S::Sint, D::D2)),
        (13, tex(S::Uint, D::D2)),
        // f32 texture only read with textureLoad -> unfilterable-float (WebGPU auto-layout rule).
        (14, tex(S::UnfilterableFloat, D::D2)),
    ];
    for (binding, layout) in expect {
        let b = find(&ep, 0, binding);
        assert_eq!(b.layout, Some(layout), "binding {binding}");
    }

    assert_eq!(find(&ep, 0, 0).resource, ResourceKind::Sampler);
    assert_eq!(find(&ep, 0, 0).register.unwrap().class, RegisterClass::S);
    assert_eq!(find(&ep, 0, 3).resource, ResourceKind::Texture);
    assert_eq!(
        find(&ep, 0, 3).register,
        Some(D3dRegister {
            class: RegisterClass::T,
            index: 3,
            space: 0
        })
    );
    assert!(
        ep.requires_lowering.is_empty(),
        "{:?}",
        ep.requires_lowering
    );
    assert!(ep.layout_complete());
    assert_eq!(ep.workgroup_size, None);
    assert_eq!(
        ep.fragment_outputs,
        vec![ShaderIo {
            location: 0,
            wgsl_type: "vec4<f32>".to_string(),
            vertex_format: None,
        }]
    );
}

#[test]
fn reflects_buffers_min_binding_sizes_storage_textures_and_workgroup_size() {
    use BufferBindingType as B;
    use StorageTextureAccess as A;
    use TextureViewDimension as D;

    let ep = reflect_wgsl(COMPUTE_BUFFERS_WGSL);
    assert_eq!(ep.stage, ShaderStage::Compute);
    assert_eq!(ep.workgroup_size, Some([8, 4, 2]));
    assert!(
        ep.bindings
            .iter()
            .all(|b| b.name.as_deref() != Some("declared_only"))
    );

    // Struct padding: f32 at 0, vec4 at 16 -> 32 bytes.
    assert_eq!(find(&ep, 0, 0).layout, Some(buffer(B::Uniform, 32)));
    // Runtime-array tail: 16-byte fixed part + one 16-byte element.
    assert_eq!(find(&ep, 0, 1).layout, Some(buffer(B::ReadOnlyStorage, 32)));
    // Pure runtime array of u32: one element.
    assert_eq!(find(&ep, 0, 2).layout, Some(buffer(B::Storage, 4)));
    // Non-struct uniform: SizeOf(vec3<f32>) = 12.
    assert_eq!(find(&ep, 0, 3).layout, Some(buffer(B::Uniform, 12)));
    // Atomics require read_write storage.
    assert_eq!(find(&ep, 2, 0).layout, Some(buffer(B::Storage, 4)));

    let storage = |access, format, view_dimension| {
        Some(BindingLayout::StorageTexture {
            access,
            format,
            view_dimension,
        })
    };
    assert_eq!(
        find(&ep, 1, 0).layout,
        storage(A::WriteOnly, "rgba8unorm", D::D2)
    );
    assert_eq!(
        find(&ep, 1, 1).layout,
        storage(A::ReadOnly, "r32float", D::D2Array)
    );
    assert_eq!(
        find(&ep, 1, 2).layout,
        storage(A::ReadWrite, "r32uint", D::D3)
    );
    assert_eq!(
        find(&ep, 1, 3).layout,
        storage(A::WriteOnly, "rgba16float", D::D1)
    );
    assert_eq!(find(&ep, 1, 0).resource, ResourceKind::StorageTexture);

    // read-write rgba8unorm and r8unorm storage are outside WebGPU core.
    assert_eq!(find(&ep, 1, 4).layout, None);
    assert_eq!(find(&ep, 1, 5).layout, None);
    let formats: Vec<_> = ep
        .requires_lowering
        .iter()
        .filter(|need| need.kind == LoweringKind::StorageTextureFormat)
        .map(|need| (need.group, need.binding))
        .collect();
    assert_eq!(formats, vec![(Some(1), Some(4)), (Some(1), Some(5))]);
    assert!(!ep.layout_complete());

    // D3D register classes from resource kind: CBV b, SRV t, UAV u.
    let reg = |g, b| {
        find(&ep, g, b)
            .register
            .map(|r| (r.class, r.index, r.space))
    };
    assert_eq!(reg(0, 0), Some((RegisterClass::B, 0, 0)));
    assert_eq!(reg(0, 1), Some((RegisterClass::T, 1, 0)));
    assert_eq!(reg(0, 2), Some((RegisterClass::U, 2, 0)));
    assert_eq!(reg(1, 1), Some((RegisterClass::U, 1, 1)));
    assert_eq!(reg(2, 0), Some((RegisterClass::U, 0, 2)));
}

#[test]
fn binding_arrays_are_reported_as_requiring_lowering_not_emitted() {
    let ep = reflect_wgsl(
        r#"
enable wgpu_binding_array;
@group(0) @binding(0) var textures: binding_array<texture_2d<f32>, 4>;
@group(0) @binding(1) var unbounded: binding_array<texture_2d<f32>>;
@group(0) @binding(2) var plain: texture_2d<f32>;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
return textureLoad(textures[1], vec2<i32>(0), 0)
    + textureLoad(unbounded[2], vec2<i32>(0), 0)
    + textureLoad(plain, vec2<i32>(0), 0);
}
"#,
    );

    let fixed = find(&ep, 0, 0);
    assert_eq!(fixed.binding_array, Some(BindingArraySize::Fixed(4)));
    assert_eq!(fixed.layout, None);
    assert_eq!(fixed.resource, ResourceKind::Texture);
    let unbounded = find(&ep, 0, 1);
    assert_eq!(unbounded.binding_array, Some(BindingArraySize::Unbounded));
    assert_eq!(unbounded.layout, None);

    let kinds: Vec<_> = ep.requires_lowering.iter().map(|need| need.kind).collect();
    assert_eq!(
        kinds,
        vec![
            LoweringKind::BindingArray,
            LoweringKind::UnboundedBindingArray
        ]
    );
    assert!(!ep.layout_complete());

    // The layout only contains the plain texture; no invalid `count` entry is emitted.
    let layout = stage_layout(&ep).unwrap();
    assert_eq!(layout.bind_group_layouts.len(), 1);
    assert_eq!(layout.bind_group_layouts[0].entries.len(), 1);
    assert_eq!(layout.bind_group_layouts[0].entries[0].binding, 2);
}

#[test]
fn reflects_vertex_inputs_and_fragment_outputs() {
    let vs = reflect_wgsl(VERTEX_WGSL);
    let inputs: Vec<_> = vs
        .vertex_inputs
        .iter()
        .map(|io| (io.location, io.wgsl_type.as_str(), io.vertex_format))
        .collect();
    assert_eq!(
        inputs,
        vec![
            (0, "vec3<f32>", Some("float32x3")),
            (1, "vec2<f32>", Some("float32x2")),
            (2, "i32", Some("sint32")),
            (3, "vec4<u32>", Some("uint32x4")),
        ]
    );
    assert!(vs.fragment_outputs.is_empty());

    let fs = reflect_wgsl(FRAGMENT_WGSL);
    let outputs: Vec<_> = fs
        .fragment_outputs
        .iter()
        .map(|io| (io.location, io.wgsl_type.as_str()))
        .collect();
    assert_eq!(outputs, vec![(0, "vec4<f32>"), (1, "vec2<u32>")]);
    assert!(fs.vertex_inputs.is_empty());
}

#[test]
fn merges_vertex_and_fragment_with_visibility_union() {
    let vs = reflect_wgsl(VERTEX_WGSL);
    let fs = reflect_wgsl(FRAGMENT_WGSL);
    let layout = merge_pipeline(&[&fs, &vs]).expect("compatible stages merge");
    assert_eq!(
        layout,
        merge_pipeline(&[&vs, &fs]).unwrap(),
        "stage order is irrelevant"
    );

    assert_eq!(layout.bind_group_layouts.len(), 3);
    let g0 = &layout.bind_group_layouts[0].entries;
    assert_eq!(
        g0,
        &vec![
            LayoutEntry {
                binding: 0,
                visibility: VISIBILITY_VERTEX,
                layout: buffer(BufferBindingType::Uniform, 64),
            },
            LayoutEntry {
                binding: 1,
                visibility: VISIBILITY_VERTEX | VISIBILITY_FRAGMENT,
                // VS textureLoad (unfilterable-float) + FS textureSample (float) -> float.
                layout: tex(TextureSampleType::Float, TextureViewDimension::D2),
            },
            LayoutEntry {
                binding: 2,
                visibility: VISIBILITY_FRAGMENT,
                layout: BindingLayout::Sampler {
                    ty: SamplerBindingType::Filtering
                },
            },
        ]
    );
    // Unused group index 1 becomes an empty layout.
    assert!(layout.bind_group_layouts[1].entries.is_empty());
    // Same uniform seen as 16 bytes (VS) and 32 bytes (FS): minBindingSize takes the max.
    assert_eq!(
        layout.bind_group_layouts[2].entries,
        vec![LayoutEntry {
            binding: 0,
            visibility: VISIBILITY_VERTEX | VISIBILITY_FRAGMENT,
            layout: buffer(BufferBindingType::Uniform, 32),
        }]
    );
    assert!(check_pipeline_limits(&layout, &[&vs, &fs]).is_empty());
}

#[test]
fn detects_cross_stage_binding_conflicts_and_invalid_stage_sets() {
    let vs = reflect_wgsl(VERTEX_WGSL);
    let fs = reflect_wgsl(
        r#"
@group(0) @binding(0) var not_a_buffer: texture_2d<f32>;
@fragment
fn fs_conflict() -> @location(0) vec4<f32> {
return textureLoad(not_a_buffer, vec2<i32>(0), 0);
}
"#,
    );
    let err = merge_pipeline(&[&vs, &fs]).unwrap_err();
    match &err {
        ReflectError::BindingConflict {
            group,
            binding,
            first,
            second,
        } => {
            assert_eq!((*group, *binding), (0, 0));
            assert_eq!(first.stage, ShaderStage::Vertex);
            assert_eq!(first.name.as_deref(), Some("camera"));
            assert!(first.layout.starts_with("\"buffer\""));
            assert_eq!(second.stage, ShaderStage::Fragment);
            assert_eq!(second.entry_point, "fs_conflict");
            assert_eq!(second.name.as_deref(), Some("not_a_buffer"));
            assert!(second.layout.starts_with("\"texture\""));
        }
        other => panic!("expected BindingConflict, got {other:?}"),
    }
    let message = err.to_string();
    assert!(
        message.contains("camera") && message.contains("not_a_buffer"),
        "{message}"
    );

    let cs = reflect_wgsl(COMPUTE_BUFFERS_WGSL);
    for stages in [vec![&fs], vec![&vs, &vs], vec![&vs, &cs], vec![]] {
        assert!(matches!(
            merge_pipeline(&stages),
            Err(ReflectError::InvalidPipelineStages { .. })
        ));
    }
}

#[test]
fn reports_limit_overflows_with_counts() {
    let mut fs_src = String::new();
    let mut body = String::from("var c = vec4<f32>(0.0);\n");
    for i in 0..17 {
        let _ = writeln!(
            fs_src,
            "@group(0) @binding({}) var t{i}: texture_2d<f32>;",
            i * 2
        );
        let _ = writeln!(
            fs_src,
            "@group(0) @binding({}) var s{i}: sampler;",
            i * 2 + 1
        );
        let _ = writeln!(body, "c += textureSample(t{i}, s{i}, vec2<f32>(0.5));");
    }
    let _ = write!(
        fs_src,
        "@fragment fn fs_main() -> @location(8) vec4<f32> {{\n{body}return c;\n}}\n"
    );
    let fs = reflect_wgsl(&fs_src);
    let layout = stage_layout(&fs).unwrap();
    let violations = check_pipeline_limits(&layout, &[&fs]);
    let fragment = Some(ShaderStage::Fragment);
    assert_eq!(
        violations,
        vec![
            LimitViolation {
                limit: "maxSampledTexturesPerShaderStage",
                stage: fragment,
                count: 17,
                max: 16
            },
            LimitViolation {
                limit: "maxSamplersPerShaderStage",
                stage: fragment,
                count: 17,
                max: 16
            },
            LimitViolation {
                limit: "maxColorAttachments",
                stage: fragment,
                count: 9,
                max: 8
            },
        ]
    );

    let mut cs_src = String::from("struct Big { v: array<vec4<f32>, 4097> }\n");
    let mut body = String::from("var acc = 0u;\n");
    for i in 0..9 {
        let _ = writeln!(
            cs_src,
            "@group(0) @binding({i}) var<storage, read_write> sb{i}: array<u32>;"
        );
        let _ = writeln!(body, "sb{i}[0] = 1u;");
    }
    for i in 0..13 {
        let _ = writeln!(
            cs_src,
            "@group(1) @binding({i}) var<uniform> ub{i}: vec4<u32>;"
        );
        let _ = writeln!(body, "acc += ub{i}.x;");
    }
    for i in 0..5 {
        let _ = writeln!(
            cs_src,
            "@group(2) @binding({i}) var st{i}: texture_storage_2d<r32uint, write>;"
        );
        let _ = writeln!(body, "textureStore(st{i}, vec2<i32>(0), vec4<u32>(acc));");
    }
    cs_src.push_str("@group(4) @binding(1000) var<uniform> big: Big;\n");
    body.push_str("acc += u32(big.v[0].x);\n");
    let _ = write!(
        cs_src,
        "@compute @workgroup_size(1) fn cs_main() {{\n{body}}}\n"
    );
    let cs = reflect_wgsl(&cs_src);
    let layout = merge_pipeline(&[&cs]).unwrap();
    let compute = Some(ShaderStage::Compute);
    let found: Vec<(&str, Option<ShaderStage>, u64, u64)> =
        check_pipeline_limits(&layout, &[&cs])
            .iter()
            .map(|v| (v.limit, v.stage, v.count, v.max))
            .collect();
    assert_eq!(
        found,
        vec![
            ("maxBindGroups", None, 5, 4),
            ("maxBindingsPerBindGroup", None, 1001, 1000),
            ("maxUniformBufferBindingSize", None, 65_552, 65_536),
            ("maxStorageBuffersPerShaderStage", compute, 9, 8),
            ("maxUniformBuffersPerShaderStage", compute, 14, 12),
            ("maxStorageTexturesPerShaderStage", compute, 5, 4),
        ]
    );

    // Dynamic-offset limits apply to hand-built layouts (reflection never sets them).
    let dynamic = |ty, binding| LayoutEntry {
        binding,
        visibility: VISIBILITY_COMPUTE,
        layout: BindingLayout::Buffer {
            ty,
            has_dynamic_offset: true,
            min_binding_size: 16,
        },
    };
    let mut entries: Vec<LayoutEntry> = (0..9)
        .map(|b| dynamic(BufferBindingType::Uniform, b))
        .collect();
    entries.extend((9..14).map(|b| dynamic(BufferBindingType::ReadOnlyStorage, b)));
    let manual = PipelineLayoutDesc {
        bind_group_layouts: vec![BindGroupLayoutDesc { entries }],
    };
    let found: Vec<(&str, u64)> = check_pipeline_limits(&manual, &[])
        .iter()
        .filter(|v| v.limit.starts_with("maxDynamic"))
        .map(|v| (v.limit, v.count))
        .collect();
    assert_eq!(
        found,
        vec![
            ("maxDynamicUniformBuffersPerPipelineLayout", 9),
            ("maxDynamicStorageBuffersPerPipelineLayout", 5),
        ]
    );
}

#[test]
fn join_keys_follow_lowering_remaps_root_constants_and_register_shifts() {
    let src = r#"
struct Pc { tint: vec4<f32> }
@group(0) @binding(0) var<uniform> pc: Pc;
@group(5) @binding(3) var hi_tex: texture_2d<f32>;
@group(2) @binding(7) var smp: sampler;
@group(1) @binding(4) var<storage, read> srv_buf: array<u32>;

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
return textureSample(hi_tex, smp, uv) * pc.tint + vec4<f32>(f32(srv_buf[0]));
}
"#;
    let mut module = naga::front::wgsl::parse_str(src).unwrap();
    // Turn `pc` into a D3D root-constant block (push constants), as the SPIR-V front end does.
    let pc = module
        .global_variables
        .iter()
        .find(|(_, var)| var.name.as_deref() == Some("pc"))
        .map(|(handle, _)| handle)
        .unwrap();
    module.global_variables[pc].space = AddressSpace::Immediate;
    module.global_variables[pc].binding = None;

    // Without S4 lowering the remaining push-constant block is reported.
    let info = validate(&module, src);
    let unlowered =
        reflect_entry_point(&module, &info, 0, None, &RegisterConvention::default()).unwrap();
    let push: Vec<_> = unlowered
        .requires_lowering
        .iter()
        .filter(|need| need.kind == LoweringKind::PushConstants)
        .collect();
    assert_eq!(push.len(), 1);
    assert!(
        push[0].detail.contains("'pc' (16 bytes)"),
        "{}",
        push[0].detail
    );

    let report = lower_module_for_webgpu(&mut module);
    let info = validate(&module, src);
    let convention = RegisterConvention {
        shift_s: 7,
        shift_t: 10,
        ..RegisterConvention::default()
    };
    let ep = reflect_entry_point(&module, &info, 0, Some(&report), &convention).unwrap();
    assert!(
        ep.requires_lowering.is_empty(),
        "{:?}",
        ep.requires_lowering
    );

    // Root constants lowered by S4 into group 3: no register, no SPIR-V binding.
    let pc = find(&ep, 3, 0);
    assert!(pc.root_constants);
    assert_eq!((pc.register, pc.spirv), (None, None));
    assert_eq!(pc.layout, Some(buffer(BufferBindingType::Uniform, 16)));

    // group 5 remapped by S4 into group 0: join key keeps the original set/binding.
    let hi = find(&ep, 0, 0);
    assert_eq!(hi.name.as_deref(), Some("hi_tex"));
    assert_eq!(hi.spirv, Some(SpirvBinding { set: 5, binding: 3 }));
    // Binding 3 < t shift 10: not consistent with the convention -> no register.
    assert_eq!(hi.register, None);

    let smp = find(&ep, 2, 7);
    assert_eq!(
        smp.register,
        Some(D3dRegister {
            class: RegisterClass::S,
            index: 0,
            space: 2
        })
    );
    assert_eq!(smp.spirv, Some(SpirvBinding { set: 2, binding: 7 }));

    let ep = reflect_entry_point(
        &module,
        &info,
        0,
        Some(&report),
        &RegisterConvention::default(),
    )
    .unwrap();
    assert_eq!(
        find(&ep, 0, 0).register,
        Some(D3dRegister {
            class: RegisterClass::T,
            index: 3,
            space: 5
        })
    );
    assert_eq!(
        find(&ep, 1, 4).register,
        Some(D3dRegister {
            class: RegisterClass::T,
            index: 4,
            space: 1
        })
    );
}

/// Compute shader writing `buf.data[0] = 7u` through a `StorageBuffer` at set 1 / binding 2.
fn build_storage_buffer_compute_spv() -> Vec<u8> {
    let mut b = SpirvBuilder::new();
    let void_ty = b.id();
    let fn_ty = b.id();
    let u32_ty = b.id();
    let arr_ty = b.id();
    let struct_ty = b.id();
    let ptr_struct = b.id();
    let ptr_u32 = b.id();
    let buf = b.id();
    let c0 = b.id();
    let c7 = b.id();
    let main_fn = b.id();
    let label = b.id();
    let elem_ptr = b.id();

    b.inst(17, &[1]); // OpCapability Shader
    b.inst(14, &[0, 1]); // OpMemoryModel Logical GLSL450
    b.inst_with_string(15, &[5, main_fn], "main", &[]); // OpEntryPoint GLCompute
    b.inst(16, &[main_fn, 17, 8, 4, 1]); // OpExecutionMode LocalSize 8 4 1
    b.inst(71, &[arr_ty, 6, 4]); // OpDecorate ArrayStride 4
    b.inst(72, &[struct_ty, 0, 35, 0]); // OpMemberDecorate Offset 0
    b.inst(71, &[struct_ty, 2]); // OpDecorate Block
    b.inst(71, &[buf, 34, 1]); // OpDecorate DescriptorSet 1
    b.inst(71, &[buf, 33, 2]); // OpDecorate Binding 2
    b.inst(19, &[void_ty]); // OpTypeVoid
    b.inst(33, &[fn_ty, void_ty]); // OpTypeFunction
    b.inst(21, &[u32_ty, 32, 0]); // OpTypeInt 32 unsigned
    b.inst(29, &[arr_ty, u32_ty]); // OpTypeRuntimeArray
    b.inst(30, &[struct_ty, arr_ty]); // OpTypeStruct
    b.inst(32, &[ptr_struct, 12, struct_ty]); // OpTypePointer StorageBuffer
    b.inst(32, &[ptr_u32, 12, u32_ty]); // OpTypePointer StorageBuffer
    b.inst(59, &[ptr_struct, buf, 12]); // OpVariable StorageBuffer
    b.inst(43, &[u32_ty, c0, 0]); // OpConstant 0
    b.inst(43, &[u32_ty, c7, 7]); // OpConstant 7
    b.inst(54, &[void_ty, main_fn, 0, fn_ty]); // OpFunction
    b.inst(248, &[label]); // OpLabel
    b.inst(65, &[ptr_u32, elem_ptr, buf, c0, c0]); // OpAccessChain
    b.inst(62, &[elem_ptr, c7]); // OpStore
    b.inst(253, &[]); // OpReturn
    b.inst(56, &[]); // OpFunctionEnd
    b.finish_bytes()
}

#[test]
fn reflects_converted_spirv_with_dxc_register_convention() {
    let spv = build_storage_buffer_compute_spv();
    let shader = reflect_spirv_bytes(
        &spv,
        &ConvertOptions::default(),
        &RegisterConvention::default(),
    )
    .expect("synthetic SPIR-V should convert and reflect");
    assert_eq!(shader.hash, fnv1a_64(&spv));
    assert_eq!(shader.entry.name, "main");
    assert_eq!(shader.entry.workgroup_size, Some([8, 4, 1]));
    assert_eq!(shader.entry.bindings.len(), 1);
    let b = &shader.entry.bindings[0];
    assert_eq!((b.group, b.binding), (1, 2));
    assert_eq!(b.layout, Some(buffer(BufferBindingType::Storage, 4)));
    assert_eq!(b.spirv, Some(SpirvBinding { set: 1, binding: 2 }));
    assert_eq!(
        b.register,
        Some(D3dRegister {
            class: RegisterClass::U,
            index: 2,
            space: 1
        })
    );

    let err = reflect_spirv_bytes(
        b"nope",
        &ConvertOptions::default(),
        &RegisterConvention::default(),
    )
    .unwrap_err();
    assert!(matches!(err, ReflectError::Conversion(_)), "{err:?}");
}

// -- manifest -------------------------------------------------------------

pub(super) const COMPUTE_A: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { data[id.x] = 1u; }
"#;
const COMPUTE_B: &str = r#"
@group(0) @binding(0) var<storage, read_write> other_name: array<u32>;
@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) id: vec3<u32>) { other_name[id.x] = id.y; }
"#;

#[test]
fn layout_hashes_are_stable_and_identical_layouts_deduplicate() {
    let bgl = BindGroupLayoutDesc {
        entries: vec![LayoutEntry {
            binding: 0,
            visibility: VISIBILITY_COMPUTE,
            layout: buffer(BufferBindingType::Storage, 4),
        }],
    };
    let canonical = r#"[{"binding":0,"visibility":4,"buffer":{"type":"storage","hasDynamicOffset":false,"minBindingSize":4}}]"#;
    assert_eq!(bgl.canonical_json(), canonical);
    assert_eq!(
        bgl.content_hash(),
        fnv1a_64(format!("bgl:{canonical}").as_bytes())
    );
    // Pinned: changing the canonical form changes every cache id.
    assert_eq!(format_shader_hash(bgl.content_hash()), "0x472f25790659490f");
    assert_eq!(BindGroupLayoutDesc::default().canonical_json(), "[]");

    let a = shader(0xa, COMPUTE_A);
    let b = shader(0xb, COMPUTE_B);
    let manifest = build_layout_manifest(&[a, b], &[], &RegisterConvention::default()).unwrap();
    assert_eq!(
        manifest.bind_group_layouts.len(),
        1,
        "same layout, different shaders"
    );
    assert_eq!(manifest.pipeline_layouts.len(), 1);
    let ids: BTreeSet<u64> = manifest
        .shaders
        .values()
        .map(|r| r.pipeline_layout)
        .collect();
    assert_eq!(ids.len(), 1);
    assert_eq!(
        manifest.shaders[&0xa].bind_group_layouts,
        vec![bgl.content_hash()]
    );
    assert_eq!(
        manifest.shaders[&0xa].pipeline_layout,
        PipelineLayoutDesc {
            bind_group_layouts: vec![bgl]
        }
        .content_hash()
    );
}

fn manifest_inputs() -> (Vec<ShaderReflection>, Vec<Vec<u64>>) {
    let shaders = vec![
        shader(0x1111, FRAGMENT_TEXTURES_WGSL),
        shader(0x2222, COMPUTE_BUFFERS_WGSL),
        shader(0x3333, VERTEX_WGSL),
        shader(0x4444, FRAGMENT_WGSL),
        shader(0x5555, COMPUTE_A),
        shader(0x6666, COMPUTE_B),
    ];
    (
        shaders,
        vec![vec![0x4444, 0x3333], vec![0x3333], vec![0x5555]],
    )
}

#[test]
fn manifest_is_byte_identical_under_input_reordering() {
    let (shaders, pipelines) = manifest_inputs();
    let convention = RegisterConvention::default();
    let json = build_layout_manifest(&shaders, &pipelines, &convention)
        .unwrap()
        .render_json();

    let mut reversed = shaders.clone();
    reversed.reverse();
    reversed.push(reversed[0].clone()); // identical duplicate shader
    let mut pipelines_rev: Vec<Vec<u64>> = pipelines
        .iter()
        .rev()
        .map(|p| p.iter().rev().copied().collect())
        .collect();
    pipelines_rev.push(vec![0x3333, 0x4444]); // same pipeline listed in another order
    let json_rev = build_layout_manifest(&reversed, &pipelines_rev, &convention)
        .unwrap()
        .render_json();
    assert_eq!(json, json_rev);

    assert!(json.contains("\"0x0000000000003333+0x0000000000004444\""));
    assert!(json.starts_with("{\n  \"schema_version\": 1,\n"));

    let mut conflicting = shaders.clone();
    conflicting[1].hash = 0x1111;
    assert_eq!(
        build_layout_manifest(&conflicting, &[], &convention),
        Err(ReflectError::DuplicateShader(0x1111))
    );
    assert_eq!(
        build_layout_manifest(&shaders, &[vec![0xdead]], &convention),
        Err(ReflectError::UnknownShader(0xdead))
    );
}

#[test]
fn manifest_json_is_directly_usable_by_create_bind_group_layout() {
    let (shaders, pipelines) = manifest_inputs();
    let manifest =
        build_layout_manifest(&shaders, &pipelines, &RegisterConvention::default()).unwrap();
    let json = manifest.render_json();
    let root = parse_json(&json);

    assert_eq!(root.get("schema_version").and_then(Json::as_u64), Some(1));
    let bgls = root.get("bind_group_layouts").unwrap().as_obj().unwrap();
    assert_eq!(bgls.len(), manifest.bind_group_layouts.len());
    let mut entry_count = 0;
    for (id, bgl) in bgls {
        assert!(is_id(id), "{id}");
        let entries = bgl.get("entries").unwrap().as_arr().unwrap();
        let mut last_binding = None;
        for entry in entries {
            check_layout_entry(entry);
            let binding = entry.get("binding").and_then(Json::as_u64).unwrap();
            assert!(
                last_binding < Some(binding),
                "entries must be sorted and unique"
            );
            last_binding = Some(binding);
            entry_count += 1;
        }
    }
    assert!(
        entry_count >= 30,
        "fixtures cover many entries, got {entry_count}"
    );

    let pls = root.get("pipeline_layouts").unwrap().as_obj().unwrap();
    for (_, pl) in pls {
        for id in pl.get("bindGroupLayouts").unwrap().as_arr().unwrap() {
            assert!(bgls.iter().any(|(k, _)| k == id.as_str().unwrap()));
        }
    }

    let shaders_json = root.get("shaders").unwrap().as_obj().unwrap();
    assert_eq!(shaders_json.len(), 6);
    for (hash, record) in shaders_json {
        assert!(is_id(hash));
        let pl = record.get("pipeline_layout").unwrap().as_str().unwrap();
        assert!(pls.iter().any(|(k, _)| k == pl));
        let stage = record.get("stage").unwrap().as_str().unwrap();
        assert!(["vertex", "fragment", "compute"].contains(&stage));
        for b in record.get("bindings").unwrap().as_arr().unwrap() {
            let resource = b.get("resource").unwrap().as_str().unwrap();
            assert!(
                [
                    "buffer",
                    "sampler",
                    "texture",
                    "storageTexture",
                    "externalTexture",
                    "accelerationStructure"
                ]
                .contains(&resource)
            );
            if let Some(reg) = b.get("register").filter(|r| **r != Json::Null) {
                let class = reg.get("class").and_then(Json::as_str).unwrap();
                assert!(["b", "t", "u", "s"].contains(&class));
            }
        }
    }

    let pipeline = root
        .get("pipelines")
        .and_then(|p| p.get("0x0000000000003333+0x0000000000004444"))
        .unwrap();
    assert_eq!(
        pipeline
            .get("stages")
            .and_then(|s| s.get("fragment"))
            .and_then(Json::as_str),
        Some("0x0000000000004444")
    );
    assert_eq!(pipeline.get("layout_complete"), Some(&Json::Bool(true)));
}

fn is_id(s: &str) -> bool {
    s.len() == 18 && s.starts_with("0x") && s[2..].chars().all(|c| c.is_ascii_hexdigit())
}

/// Exactly one of the four `GPUBindGroupLayoutEntry` layout members, with legal WebGPU enums.
fn check_layout_entry(entry: &Json) {
    let keys: Vec<&str> = entry
        .as_obj()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_str())
        .collect();
    assert_eq!(keys.len(), 3, "{keys:?}");
    assert_eq!(&keys[..2], &["binding", "visibility"]);
    let visibility = entry.get("visibility").and_then(Json::as_u64).unwrap();
    assert!((1..=7).contains(&visibility));
    assert!(entry.get("binding").and_then(Json::as_u64).is_some());

    let members = ["buffer", "sampler", "texture", "storageTexture"];
    assert_eq!(members.iter().filter(|m| entry.get(m).is_some()).count(), 1);
    let one_of = |value: &Json, key: &str, allowed: &[&str]| {
        let s = value
            .get(key)
            .and_then(Json::as_str)
            .unwrap_or_else(|| panic!("missing {key}"));
        assert!(allowed.contains(&s), "illegal {key} '{s}'");
    };
    let is_bool = |value: &Json, key: &str| {
        assert!(matches!(value.get(key), Some(Json::Bool(_))), "{key}");
    };
    if let Some(buffer) = entry.get("buffer") {
        assert_eq!(buffer.as_obj().unwrap().len(), 3);
        one_of(buffer, "type", &["uniform", "storage", "read-only-storage"]);
        is_bool(buffer, "hasDynamicOffset");
        assert!(
            buffer
                .get("minBindingSize")
                .and_then(Json::as_u64)
                .is_some()
        );
    } else if let Some(sampler) = entry.get("sampler") {
        assert_eq!(sampler.as_obj().unwrap().len(), 1);
        one_of(
            sampler,
            "type",
            &["filtering", "non-filtering", "comparison"],
        );
    } else if let Some(texture) = entry.get("texture") {
        assert_eq!(texture.as_obj().unwrap().len(), 3);
        one_of(
            texture,
            "sampleType",
            &["float", "unfilterable-float", "depth", "sint", "uint"],
        );
        one_of(
            texture,
            "viewDimension",
            &["1d", "2d", "2d-array", "cube", "cube-array", "3d"],
        );
        is_bool(texture, "multisampled");
    } else if let Some(storage) = entry.get("storageTexture") {
        assert_eq!(storage.as_obj().unwrap().len(), 3);
        one_of(
            storage,
            "access",
            &["write-only", "read-only", "read-write"],
        );
        one_of(
            storage,
            "format",
            &[
                "rgba8unorm",
                "rgba8snorm",
                "rgba8uint",
                "rgba8sint",
                "rgba16uint",
                "rgba16sint",
                "rgba16float",
                "r32uint",
                "r32sint",
                "r32float",
                "rg32uint",
                "rg32sint",
                "rg32float",
                "rgba32uint",
                "rgba32sint",
                "rgba32float",
            ],
        );
        one_of(storage, "viewDimension", &["1d", "2d", "2d-array", "3d"]);
    }
}

#[test]
fn parses_pipeline_lists_and_register_shift_arguments() {
    let list = parse_pipeline_list(
        "# vs + fs\n0x00000000000000aa 0x00000000000000BB\n\n  cc  # compute\n",
    )
    .unwrap();
    assert_eq!(list, vec![vec![0xaa, 0xbb], vec![0xcc]]);
    assert!(parse_pipeline_list("0xzz").unwrap_err().contains("line 1"));
    assert!(parse_pipeline_list("0x11112222333344445").is_err());

    let mut convention = RegisterConvention::default();
    convention.set_shift_arg("t=1000").unwrap();
    convention.set_shift_arg("s=2000").unwrap();
    assert_eq!(convention.shift(RegisterClass::T), 1000);
    assert_eq!(convention.shift(RegisterClass::S), 2000);
    assert_eq!(convention.shift(RegisterClass::B), 0);
    assert!(convention.set_shift_arg("x=1").is_err());
    assert!(convention.set_shift_arg("t1").is_err());
    assert!(convention.set_shift_arg("t=-1").is_err());
    assert_eq!(
        convention.register_for(RegisterClass::T, 2, 1005),
        Some(D3dRegister {
            class: RegisterClass::T,
            index: 5,
            space: 2
        })
    );
    assert_eq!(convention.register_for(RegisterClass::T, 2, 5), None);
}

#[test]
fn sidecar_unresolved_reason_fallback_and_validation() {
    use crate::rdna2_to_wgsl::{WgslBindingInfo, WgslBindingSource};
    use crate::reflect::sidecar::{
        SidecarBinding, SidecarBindingKind, SidecarBindingSource, SidecarBuildOptions,
        SidecarStageEntry, SidecarStageInput, StageReflectionSidecar,
    };

    let bindings = [
        // 1) Valid per-binding diagnostic reason wins over options fallback.
        WgslBindingInfo {
            group: 0,
            binding: 0,
            kind: "uniform",
            name: "cb0".into(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(16),
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some("loaded_from_unknown_ptr"),
            sample_type: None,
        },
        // 2) Unsafe per-binding label (contains host path separator) falls back to safe options label.
        WgslBindingInfo {
            group: 0,
            binding: 1,
            kind: "read_only_storage",
            name: "srv0".into(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(4),
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some("C:/secret/path"),
            sample_type: None,
        },
        // 3) Missing per-binding label falls back to options label.
        WgslBindingInfo {
            group: 0,
            binding: 2,
            kind: "texture_2d",
            name: "tex0".into(),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: None,
            sample_type: None,
        },
        // 4) Resolved writable binding keeps stage eligible.
        WgslBindingInfo {
            group: 0,
            binding: 3,
            kind: "storage",
            name: "uav0".into(),
            view_dimension: None,
            storage_format: None,
            min_binding_size_bytes: Some(4),
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0x40,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
    ];

    let input = SidecarStageInput {
        hash: 0x1234_5678_9abc_def0,
        stage: ShaderStage::Compute,
        bindings: &bindings,
        vertex_inputs: &[],
        vertex_input_mode: "",
        vs_outputs: &[],
        ps_inputs: &[],
        mesh_output: None,
        rt_arena: false,
        rect_list_expanded: false,
        ro_pack: None,
        st_spill: None,
    };

    let opts = SidecarBuildOptions {
        unresolved_reason: Some("fallback_unresolved_reason".into()),
        ..SidecarBuildOptions::default()
    };
    let sidecar = StageReflectionSidecar::build(&[input], &opts);
    assert!(
        sidecar.validate().is_empty(),
        "sanitized sidecar must pass validation: {:?}",
        sidecar.validate()
    );
    let json = sidecar.render_json();
    let root = parse_json(&json);
    let stage_obj = root
        .get("stages")
        .and_then(|s| s.get("0x123456789abcdef0"))
        .expect("stage must exist in sidecar");
    let bs = stage_obj.get("bindings").unwrap().as_arr().unwrap();
    assert_eq!(
        bs[0].get("source").and_then(|s| s.get("unresolved")),
        Some(&Json::Str("loaded_from_unknown_ptr".into()))
    );
    assert_eq!(
        bs[1].get("source").and_then(|s| s.get("unresolved")),
        Some(&Json::Str("fallback_unresolved_reason".into())),
        "unsafe per-binding label must fall back to safe options label, never bare true"
    );
    assert_eq!(
        bs[2].get("source").and_then(|s| s.get("unresolved")),
        Some(&Json::Str("fallback_unresolved_reason".into()))
    );
    assert!(
        !json.contains("\"unresolved\": true"),
        "when a valid fallback reason is supplied, no bare `true` may be emitted:\n{json}"
    );
    assert!(
        !json.contains("C:/secret/path"),
        "unsafe host path must never leak into rendered JSON"
    );

    // Manually constructed SidecarBindingSource::Unresolved with an unsafe label must be rejected
    // by `validate()` without echoing the unsafe label.
    let mut bad_sidecar = StageReflectionSidecar::default();
    bad_sidecar.insert_stage(SidecarStageEntry {
        hash: 0xdead_beef,
        stage: ShaderStage::Compute,
        bindings: vec![SidecarBinding {
            group: 0,
            binding: 0,
            kind: SidecarBindingKind::Uniform,
            view_dimension: None,
            sample_type: None,
            multisampled: false,
            storage_format: None,
            min_binding_size_bytes: Some(16),
            source: SidecarBindingSource::Unresolved {
                reason: Some("C:/Users/leak/bad label".into()),
            },
        }],
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_inputs: Vec::new(),
        mesh_output: None,
        rt_arena: false,
        rect_list_expanded: false,
        ro_pack: None,
        st_spill: None, sbuf_strides: None,
    });
    let errs = bad_sidecar.validate();
    assert!(
        errs.iter()
            .any(|e| e.contains("invalid diagnostic label") && !e.contains("C:/Users/leak")),
        "validate() must reject unsafe unresolved label without leaking it: {errs:?}"
    );
}

#[test]
fn sidecar_all_binding_kinds_and_indexed_heap_sources_roundtrip_and_validate() {
    use crate::rdna2_to_wgsl::{
        CbvIndexedHeapSource, CbvRefSource, CbvDwordSource, LaneIndexedHeapSource,
        WgslBindingInfo, WgslBindingSource,
    };

    let mk_binding = |group: u32,
                      binding: u32,
                      kind: &'static str,
                      name: &str,
                      view_dimension: Option<&'static str>,
                      storage_format: Option<u8>,
                      min_binding_size_bytes: Option<u32>,
                      source: Option<WgslBindingSource>,
                      unresolved_reason: Option<&'static str>| WgslBindingInfo {
        group,
        binding,
        kind,
        name: name.to_string(),
        view_dimension,
        storage_format,
        min_binding_size_bytes,
        highest_vec4_offset: None,
        source,
        unresolved_reason,
        sample_type: None,
    };

    let bindings = vec![
        // Uniform (RootConstants)
        mk_binding(
            0,
            0,
            "uniform",
            "cb_root",
            None,
            None,
            Some(64),
            Some(WgslBindingSource::RootConstants { user_sgpr: 2 }),
            None,
        ),
        // Uniform (RootDescriptor v2 with 32B-aligned table_byte_offset)
        mk_binding(
            0,
            1,
            "uniform",
            "cb_rdesc",
            None,
            None,
            Some(128),
            Some(WgslBindingSource::RootDescriptor {
                user_sgpr: 4,
                table_byte_offset: Some(64),
            }),
            None,
        ),
        // Read-only storage (pre-scaled byte-offset ResourceHeap: shift=0, stride=1)
        mk_binding(
            0,
            2,
            "read-only-storage",
            "srv_prescaled_heap",
            None,
            None,
            None,
            Some(WgslBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 1,
                index_user_sgpr: 0,
                index_shift: 0,
            }),
            None,
        ),
        // Writable storage (CbvIndexedResourceHeap with explicit stride=32, shift=0, bit_offset, mask)
        mk_binding(
            0,
            3,
            "storage",
            "uav_cbv_explicit_stride",
            None,
            None,
            None,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 16,
                    shift: 0,
                    bit_offset: 8,
                    mask: 0xFFFF,
                    stride: 32,
                    index_offset: None,
                },
            )),
            None,
        ),
        // Sampled depth 2D array texture (CbvIndexedResourceHeap pre-scaled byte offset: shift=0, stride=0)
        mk_binding(
            0,
            4,
            "texture_depth_2d_array",
            "tex_depth_arr",
            Some("2d-array"),
            None,
            None,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 16, // 16B V# table offset must be accepted
                    },
                    byte_offset: 8,
                    shift: 0,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 0,
                    index_offset: None,
                },
            )),
            None,
        ),
        // Multisampled depth texture (Table)
        mk_binding(
            0,
            5,
            "texture_depth_multisampled_2d",
            "tex_ms_depth",
            Some("2d"),
            None,
            None,
            Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 32,
            }),
            None,
        ),
        // Multisampled color texture (LaneIndexedResourceHeap with window_base + shift=5)
        mk_binding(
            0,
            6,
            "texture_multisampled_2d",
            "tex_ms_lane",
            Some("2d"),
            None,
            None,
            Some(WgslBindingSource::LaneIndexedResourceHeap(
                LaneIndexedHeapSource {
                    max_count: 16,
                    shift: 5,
                    stride: 32,
                    window_base: Some(CbvDwordSource {
                        cbv: CbvRefSource::RootConstants { user_sgpr: 2 },
                        byte_offset: 4,
                        bit_offset: 0,
                        mask: 0xFF,
                        index_offset: None,
                    }),
                },
            )),
            None,
        ),
        // Storage texture UAV via WGSL alias `texture_storage_2d` (CbvIndexedResourceHeap shift=5)
        mk_binding(
            0,
            7,
            "texture_storage_2d",
            "uav_stex_2d",
            Some("2d"),
            Some(2), // DXGI_FORMAT_R32G32B32A32_FLOAT
            None,
            Some(WgslBindingSource::CbvIndexedResourceHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 24,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: None,
                },
            )),
            None,
        ),
        // Storage texture UAV via `storage_texture_3d` (ResourceHeap shifted)
        mk_binding(
            0,
            8,
            "storage_texture_3d",
            "uav_stex_3d",
            Some("3d"),
            Some(10), // DXGI_FORMAT_R16G16B16A16_FLOAT
            None,
            Some(WgslBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 32,
                index_user_sgpr: 1,
                index_shift: 5,
            }),
            None,
        ),
        // Sampler (pre-scaled LaneIndexedSamplerHeap shift=0, stride=0)
        mk_binding(
            0,
            9,
            "sampler",
            "samp_lane_prescaled",
            None,
            None,
            None,
            Some(WgslBindingSource::LaneIndexedSamplerHeap(
                LaneIndexedHeapSource {
                    max_count: 8,
                    shift: 0,
                    stride: 0,
                    window_base: None,
                },
            )),
            None,
        ),
        // Comparison sampler (InlineSampler)
        mk_binding(
            0,
            10,
            "comparison_sampler",
            "samp_cmp_inline",
            None,
            None,
            None,
            Some(WgslBindingSource::InlineSampler {
                sdwords: [0x1111_2222, 0x3333_4444, 0x5555_6666, 0x7777_8888],
            }),
            None,
        ),
        // Read-only depth cube array texture (unresolved with specific reason)
        mk_binding(
            0,
            11,
            "texture_depth_cube_array",
            "tex_unres",
            Some("cube-array"),
            None,
            None,
            None,
            Some("dynamic_offset_unbounded"),
        ),
        // Sampler (CbvIndexedSamplerHeap shift=4, stride=0 -> derives 16B)
        mk_binding(
            0,
            12,
            "sampler",
            "samp_cbv_heap",
            None,
            None,
            None,
            Some(WgslBindingSource::CbvIndexedSamplerHeap(
                CbvIndexedHeapSource {
                    cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                    byte_offset: 32,
                    shift: 4,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 0,
                    index_offset: None,
                },
            )),
            None,
        ),
        // Sampler (pre-scaled SamplerHeap stride=1, index_shift=0)
        mk_binding(
            0,
            13,
            "sampler",
            "samp_prescaled_heap",
            None,
            None,
            None,
            Some(WgslBindingSource::SamplerHeap {
                base_user_sgpr: 8,
                stride: 1,
                index_user_sgpr: 3,
                index_shift: 0,
            }),
            None,
        ),
    ];

    let input = SidecarStageInput {
        hash: 0xDEAD_BEEF_1122_3344,
        stage: ShaderStage::Compute,
        bindings: &bindings,
        vertex_input_mode: "none",
        vertex_inputs: &[],
        vs_outputs: &[],
        ps_inputs: &[],
        mesh_output: None,
        rt_arena: true,
        rect_list_expanded: false,
        ro_pack: None,
        st_spill: None,
    };

    let mut sidecar = StageReflectionSidecar::build(&[input], &SidecarBuildOptions::default());
    // Also attach a valid RT Arena binding at @group(3) @binding(16) and validate round-trip.
    sidecar
        .stages
        .get_mut(&0xDEAD_BEEF_1122_3344)
        .unwrap()
        .bindings
        .push(SidecarBinding {
            group: 3,
            binding: 16,
            kind: SidecarBindingKind::ReadOnlyStorage,
            view_dimension: None,
            sample_type: None,
            multisampled: false,
            storage_format: None,
            min_binding_size_bytes: None,
            source: SidecarBindingSource::RtArena,
        });
    assert_eq!(sidecar.version, STAGE_REFLECTION_VERSION_V3);
    assert_eq!(sidecar.census.emitted_stages, 1);
    assert_eq!(sidecar.census.skipped_stages, 0);
    assert_eq!(sidecar.census.unresolved_bindings, 1);
    assert!(
        sidecar.stride_violations.is_empty(),
        "valid pre-scaled + explicit-stride + shifted heap bindings must have 0 stride violations: {:?}",
        sidecar.stride_violations
    );
    assert!(
        sidecar.validate().is_empty(),
        "sidecar validate() must pass cleanly: {:?}",
        sidecar.validate()
    );

    let json_text = sidecar.render_json();
    let parsed = parse_json(&json_text);
    assert_eq!(parsed.get("version").and_then(Json::as_u64), Some(3));
    let stage = parsed
        .get("stages")
        .and_then(|s| s.get("0xdeadbeef11223344"))
        .expect("stage entry present");
    let json_bindings = stage
        .get("bindings")
        .and_then(Json::as_arr)
        .expect("bindings array");
    assert_eq!(json_bindings.len(), bindings.len() + 1);

    // Verify depth + multisampled fields and storage_texture kind serialization.
    let b4 = &json_bindings[4];
    assert_eq!(b4.get("kind").and_then(Json::as_str), Some("texture"));
    assert_eq!(b4.get("sample_type").and_then(Json::as_str), Some("depth"));
    let b5 = &json_bindings[5];
    assert_eq!(b5.get("sample_type").and_then(Json::as_str), Some("depth"));
    assert_eq!(b5.get("multisampled"), Some(&Json::Bool(true)));
    let b6 = &json_bindings[6];
    assert_eq!(b6.get("multisampled"), Some(&Json::Bool(true)));
    assert!(
        b6.get("source")
            .and_then(|s| s.get("lane_indexed_resource_heap"))
            .and_then(|h| h.get("window_base"))
            .is_some()
    );
    let b7 = &json_bindings[7];
    assert_eq!(
        b7.get("kind").and_then(Json::as_str),
        Some("storage_texture")
    );
    let b11 = &json_bindings[11];
    assert_eq!(
        b11.get("source")
            .and_then(|s| s.get("unresolved"))
            .and_then(Json::as_str),
        Some("dynamic_offset_unbounded")
    );
}

#[test]
fn sidecar_writable_without_source_skips_stage_and_validate_rejects_schema_violations() {
    use crate::rdna2_to_wgsl::{
        CbvIndexedHeapSource, CbvRefSource, CbvDwordSource, LaneIndexedHeapSource,
        WgslBindingInfo, WgslBindingSource,
    };

    // 1. Reproduces the issue #663 soundness contract (`0x894dbaa146228a97` UAV `b4` storage_texture
    //    with `source: None` / `dynamic_offset_unbounded`, plus writable `storage` buffer without
    //    source): `build()` must skip both stages and count `skipped_writable_without_source`
    //    regardless of `allow_unresolved_readonly`.
    let uav_stex_bindings = vec![
        WgslBindingInfo {
            group: 0,
            binding: 1,
            kind: "texture_2d",
            name: "t_in".to_string(),
            view_dimension: Some("2d"),
            storage_format: None,
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: Some(WgslBindingSource::Table {
                user_sgpr: 4,
                table_byte_offset: 0,
            }),
            unresolved_reason: None,
            sample_type: None,
        },
        WgslBindingInfo {
            group: 0,
            binding: 4,
            kind: "storage_texture_2d",
            name: "uav_b4".to_string(),
            view_dimension: Some("2d"),
            storage_format: Some(2),
            min_binding_size_bytes: None,
            highest_vec4_offset: None,
            source: None,
            unresolved_reason: Some("dynamic_offset_unbounded"),
            sample_type: None,
        },
    ];
    let uav_sbuf_bindings = vec![WgslBindingInfo {
        group: 0,
        binding: 6,
        kind: "storage",
        name: "uav_b6".to_string(),
        view_dimension: None,
        storage_format: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        source: None,
        unresolved_reason: Some("dynamic_offset_unbounded"),
        sample_type: None,
    }];
    let inputs = [
        SidecarStageInput {
            hash: 0x894d_baa1_4622_8a97,
            stage: ShaderStage::Compute,
            bindings: &uav_stex_bindings,
            vertex_input_mode: "none",
            vertex_inputs: &[],
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
        st_spill: None,
        },
        SidecarStageInput {
            hash: 0x1234_5678_9ABC_DEF0,
            stage: ShaderStage::Compute,
            bindings: &uav_sbuf_bindings,
            vertex_input_mode: "none",
            vertex_inputs: &[],
            vs_outputs: &[],
            ps_inputs: &[],
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
        st_spill: None,
        },
    ];
    for allow_ro in [true, false] {
        let sc = StageReflectionSidecar::build(
            &inputs,
            &SidecarBuildOptions {
                allow_unresolved_readonly: allow_ro,
                ..SidecarBuildOptions::default()
            },
        );
        assert_eq!(sc.census.emitted_stages, 0);
        assert_eq!(sc.census.skipped_stages, 2);
        assert_eq!(sc.census.skipped_compute_stages, 2);
        assert_eq!(sc.census.skipped_writable_without_source, 2);
    }

    // 2. Manual schema violations must all be caught by `StageReflectionSidecar::validate()`.
    let mk_stage = |bindings: Vec<SidecarBinding>| -> StageReflectionSidecar {
        let mut sc = StageReflectionSidecar::default();
        sc.insert_stage(SidecarStageEntry {
            hash: 0xABCD,
            stage: ShaderStage::Compute,
            bindings,
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
        st_spill: None, sbuf_strides: None,
        });
        sc
    };
    let mk_sb = |group: u32, binding: u32, kind: SidecarBindingKind, source: SidecarBindingSource| {
        SidecarBinding {
            group,
            binding,
            kind,
            view_dimension: None,
            sample_type: None,
            multisampled: false,
            storage_format: None,
            min_binding_size_bytes: None,
            source,
        }
    };

    // Writable storage_texture unresolved
    let errs = mk_stage(vec![mk_sb(
        0,
        4,
        SidecarBindingKind::StorageTexture,
        SidecarBindingSource::Unresolved {
            reason: Some("dynamic_offset_unbounded".to_string()),
        },
    )])
    .validate();
    assert!(
        errs.iter().any(|e| e.contains("writable binding")),
        "expected writable unresolved error: {errs:?}"
    );

    // Group >= 16 and invalid RtArena slot
    let errs = mk_stage(vec![
        mk_sb(
            16,
            0,
            SidecarBindingKind::Uniform,
            SidecarBindingSource::RootConstants { user_sgpr: 0 },
        ),
        mk_sb(
            0,
            16,
            SidecarBindingKind::ReadOnlyStorage,
            SidecarBindingSource::RtArena,
        ),
    ])
    .validate();
    assert!(errs.iter().any(|e| e.contains("exceeds max bind group")));
    assert!(errs.iter().any(|e| e.contains("rt_arena")));

    // Sampler source on non-sampler & resource heap on sampler
    let errs = mk_stage(vec![
        mk_sb(
            0,
            0,
            SidecarBindingKind::Texture,
            SidecarBindingSource::StaticSampler { index: 0 },
        ),
        mk_sb(
            0,
            1,
            SidecarBindingKind::Texture,
            SidecarBindingSource::SamplerHeap {
                base_user_sgpr: 6,
                stride: 16,
                index_user_sgpr: 0,
                index_shift: 4,
            },
        ),
        mk_sb(
            0,
            2,
            SidecarBindingKind::Sampler,
            SidecarBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 32,
                index_user_sgpr: 0,
                index_shift: 5,
            },
        ),
        mk_sb(
            0,
            3,
            SidecarBindingKind::ReadOnlyStorage,
            SidecarBindingSource::ResourceHeap {
                base_user_sgpr: 6,
                stride: 0,
                index_user_sgpr: 0,
                index_shift: 0,
            },
        ),
    ])
    .validate();
    assert!(errs.iter().any(|e| e.contains("sampler source on non-sampler")));
    assert!(errs.iter().any(|e| e.contains("sampler_heap on non-sampler")));
    assert!(errs.iter().any(|e| e.contains("resource_heap on sampler")));
    assert!(errs.iter().any(|e| e.contains("zero descriptor stride")));

    // Invalid CBV dword metadata, shift >= 32, and invalid window_base + pre-scaled max_count
    let errs = mk_stage(vec![
        mk_sb(
            0,
            0,
            SidecarBindingKind::Texture,
            SidecarBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                cbv: CbvRefSource::RootDescriptor { user_sgpr: 4 },
                byte_offset: 2,
                shift: 32,
                bit_offset: 32,
                mask: 0,
                stride: 32,
                index_offset: None,
            }),
        ),
        mk_sb(
            0,
            1,
            SidecarBindingKind::Texture,
            SidecarBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                max_count: 512,
                shift: 0,
                stride: 0,
                window_base: Some(CbvDwordSource {
                    cbv: CbvRefSource::RootConstants { user_sgpr: 2 },
                    byte_offset: 6,
                    bit_offset: 33,
                    mask: 0,
                    index_offset: None,
                }),
            }),
        ),
    ])
    .validate();
    assert!(errs.iter().any(|e| e.contains("byte_offset 2 is not 4-byte aligned")));
    assert!(errs.iter().any(|e| e.contains("shift 32 must be < 32")));
    assert!(errs.iter().any(|e| e.contains("bit_offset 32 must be < 32")));
    assert!(errs.iter().any(|e| e.contains("mask must be non-zero")));
    assert!(errs.iter().any(|e| e.contains("byte_offset 6 is not 4-byte aligned")));
    assert!(errs.iter().any(|e| e.contains("max_count 512")));
}

#[test]
fn sidecar_cbv_root_index_offset_serializes_and_validates() {
    use crate::rdna2_to_wgsl::{CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset};

    let make_sidecar = |stride: u32| -> StageReflectionSidecar {
        let mut sc = StageReflectionSidecar::default();
        sc.insert_stage(SidecarStageEntry {
            hash: 0x1234,
            stage: ShaderStage::Compute,
            bindings: vec![SidecarBinding {
                group: 0,
                binding: 0,
                kind: SidecarBindingKind::ReadOnlyStorage,
                view_dimension: None,
                sample_type: None,
                multisampled: false,
                storage_format: None,
                min_binding_size_bytes: None,
                source: SidecarBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                    cbv: CbvRefSource::Table {
                        user_sgpr: 4,
                        table_byte_offset: 672,
                    },
                    byte_offset: 48,
                    shift: 5,
                    bit_offset: 0,
                    mask: u32::MAX,
                    stride: 32,
                    index_offset: Some(CbvRootIndexOffset {
                        user_sgpr: 8,
                        stride,
                    }),
                }),
            }],
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
        st_spill: None, sbuf_strides: None,
        });
        sc
    };

    let valid = make_sidecar(336);
    assert!(
        valid.validate().is_empty(),
        "valid 336-byte index_offset must pass validation: {:?}",
        valid.validate()
    );
    let json = valid.render_json();
    let parsed = parse_json(&json);
    let idx_obj = parsed
        .get("stages")
        .and_then(|s| s.get("0x0000000000001234"))
        .and_then(|st| st.get("bindings"))
        .and_then(Json::as_arr)
        .and_then(|arr| arr.first())
        .and_then(|b| b.get("source"))
        .and_then(|src| src.get("cbv_indexed_resource_heap"))
        .and_then(|h| h.get("index_offset"))
        .expect("sidecar JSON must include index_offset");
    assert_eq!(idx_obj.get("user_sgpr").and_then(Json::as_u64), Some(8));
    assert_eq!(idx_obj.get("stride").and_then(Json::as_u64), Some(336));

    let bad_zero = make_sidecar(0).validate();
    assert!(bad_zero.iter().any(|e| e.contains("index_offset stride")));
    let bad_unaligned = make_sidecar(338).validate();
    assert!(bad_unaligned.iter().any(|e| e.contains("index_offset stride")));
}

#[test]
fn sidecar_cbv_root_index_offset_byte_stride_round_trips_and_validates() {
    use crate::rdna2_to_wgsl::{
        CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset,
        LaneIndexedHeapSource,
    };

    assert!(CbvRootIndexOffset::is_valid_stride(1));
    assert!(CbvRootIndexOffset::is_valid_stride(4));
    assert!(CbvRootIndexOffset::is_valid_stride(336));
    assert!(CbvRootIndexOffset::is_valid_stride(0xFFFF_FFFC));
    for bad in [0u32, 2, 3, 5, 6, 7, 9, 10, 338, u32::MAX] {
        assert!(
            !CbvRootIndexOffset::is_valid_stride(bad),
            "stride {bad} must be rejected"
        );
    }

    let make_stage = |stride: u32| -> StageReflectionSidecar {
        let mut sc = StageReflectionSidecar::default();
        sc.insert_stage(SidecarStageEntry {
            hash: 0x5678,
            stage: ShaderStage::Fragment,
            bindings: vec![
                SidecarBinding {
                    group: 0,
                    binding: 0,
                    kind: SidecarBindingKind::Texture,
                    view_dimension: Some("2d"),
                    sample_type: Some("float"),
                    multisampled: false,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    source: SidecarBindingSource::CbvIndexedResourceHeap(CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                        byte_offset: 16,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: Some(CbvRootIndexOffset {
                            user_sgpr: 12,
                            stride,
                        }),
                    }),
                },
                SidecarBinding {
                    group: 0,
                    binding: 1,
                    kind: SidecarBindingKind::Sampler,
                    view_dimension: None,
                    sample_type: None,
                    multisampled: false,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    source: SidecarBindingSource::CbvIndexedSamplerHeap(CbvIndexedHeapSource {
                        cbv: CbvRefSource::Table {
                            user_sgpr: 8,
                            table_byte_offset: 64,
                        },
                        byte_offset: 4,
                        shift: 4,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 16,
                        index_offset: Some(CbvRootIndexOffset {
                            user_sgpr: 13,
                            stride,
                        }),
                    }),
                },
                SidecarBinding {
                    group: 0,
                    binding: 2,
                    kind: SidecarBindingKind::Texture,
                    view_dimension: Some("2d"),
                    sample_type: Some("float"),
                    multisampled: false,
                    storage_format: None,
                    min_binding_size_bytes: None,
                    source: SidecarBindingSource::LaneIndexedResourceHeap(LaneIndexedHeapSource {
                        max_count: 8,
                        shift: 5,
                        stride: 32,
                        window_base: Some(CbvDwordSource {
                            cbv: CbvRefSource::RootDescriptor { user_sgpr: 8 },
                            byte_offset: 20,
                            bit_offset: 0,
                            mask: 0xFFFF,
                            index_offset: Some(CbvRootIndexOffset {
                                user_sgpr: 14,
                                stride,
                            }),
                        }),
                    }),
                },
            ],
            vertex_inputs: Vec::new(),
            vs_outputs: Vec::new(),
            ps_inputs: Vec::new(),
            mesh_output: None,
            rt_arena: false,
            rect_list_expanded: false,
            ro_pack: None,
            st_spill: None, sbuf_strides: None,
        });
        sc
    };

    // stride == 1 must pass validation, render JSON cleanly, and round-trip via parse_json.
    let byte_stride = make_stage(1);
    assert!(
        byte_stride.validate().is_empty(),
        "valid stride=1 index_offset must pass validation: {:?}",
        byte_stride.validate()
    );
    let json = byte_stride.render_json();
    let reparsed = StageReflectionSidecar::parse_json(&json)
        .expect("stride=1 sidecar JSON must round-trip via parse_json");
    assert!(
        reparsed.validate().is_empty(),
        "reparsed stride=1 sidecar must pass validation: {:?}",
        reparsed.validate()
    );
    assert_eq!(reparsed.render_json(), json);
    let stage = reparsed.stages.get(&0x5678).expect("stage 0x5678");
    match &stage.bindings[0].source {
        SidecarBindingSource::CbvIndexedResourceHeap(h) => {
            assert_eq!(
                h.index_offset,
                Some(CbvRootIndexOffset {
                    user_sgpr: 12,
                    stride: 1
                })
            );
        }
        other => panic!("expected CbvIndexedResourceHeap, got {other:?}"),
    }
    match &stage.bindings[1].source {
        SidecarBindingSource::CbvIndexedSamplerHeap(h) => {
            assert_eq!(
                h.index_offset,
                Some(CbvRootIndexOffset {
                    user_sgpr: 13,
                    stride: 1
                })
            );
        }
        other => panic!("expected CbvIndexedSamplerHeap, got {other:?}"),
    }
    match &stage.bindings[2].source {
        SidecarBindingSource::LaneIndexedResourceHeap(h) => {
            assert_eq!(
                h.window_base.and_then(|wb| wb.index_offset),
                Some(CbvRootIndexOffset {
                    user_sgpr: 14,
                    stride: 1
                })
            );
        }
        other => panic!("expected LaneIndexedResourceHeap, got {other:?}"),
    }

    // Invalid strides (0, 2, 3, 5, 6, 7) must all be rejected across all 3 bindings.
    for bad_stride in [0u32, 2, 3, 5, 6, 7] {
        let errs = make_stage(bad_stride).validate();
        assert_eq!(
            errs.len(),
            3,
            "stride={bad_stride} must fail validation on all 3 bindings: {errs:?}"
        );
        assert!(
            errs.iter().all(|e| e.contains("index_offset stride")),
            "unexpected error messages for stride={bad_stride}: {errs:?}"
        );
    }
}

#[test]
fn sidecar_cbv2_index_offset_round_trips_and_validates() {
    use crate::rdna2_to_wgsl::{
        CbvDwordSource, CbvIndexedHeapSource, CbvRefSource, CbvRootIndexOffset,
        LaneIndexedHeapSource,
    };

    // Helper predicate checks on CbvDwordSource::is_valid_cbv_index_offset.
    let valid_outer = CbvDwordSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 9,
            table_byte_offset: 96,
        },
        byte_offset: 120,
        bit_offset: 0,
        mask: u32::MAX,
        index_offset: Some(CbvRootIndexOffset {
            user_sgpr: 14,
            stride: 1,
        }),
    };
    assert!(valid_outer.is_valid_cbv_index_offset(304));
    assert!(valid_outer.is_valid_cbv_index_offset(1));
    assert!(!valid_outer.is_valid_cbv_index_offset(0));
    assert!(!valid_outer.is_valid_cbv_index_offset(2));
    assert!(!valid_outer.is_valid_cbv_index_offset(306));
    assert!(!CbvDwordSource {
        byte_offset: 122,
        ..valid_outer
    }
    .is_valid_cbv_index_offset(304));
    assert!(!CbvDwordSource {
        bit_offset: 32,
        ..valid_outer
    }
    .is_valid_cbv_index_offset(304));
    assert!(!CbvDwordSource {
        mask: 0,
        ..valid_outer
    }
    .is_valid_cbv_index_offset(304));
    assert!(!CbvDwordSource {
        cbv: CbvRefSource::Table {
            user_sgpr: 9,
            table_byte_offset: 16,
        },
        ..valid_outer
    }
    .is_valid_cbv_index_offset(304));

    // Full round-trip across cbv_indexed_resource_heap, cbv_indexed_sampler_heap,
    // lane_indexed_resource_heap.window_base, and lane_indexed_sampler_heap.window_base.
    let mut sc = StageReflectionSidecar::default();
    sc.insert_stage(SidecarStageEntry {
        hash: 0x2026_cb02,
        stage: ShaderStage::Fragment,
        bindings: vec![
            SidecarBinding {
                group: 0,
                binding: 0,
                kind: SidecarBindingKind::Texture,
                view_dimension: Some("2d"),
                sample_type: Some("float"),
                multisampled: false,
                storage_format: None,
                min_binding_size_bytes: None,
                source: SidecarBindingSource::Cbv2IndexedResourceHeap {
                    heap: CbvIndexedHeapSource {
                        cbv: CbvRefSource::Table {
                            user_sgpr: 9,
                            table_byte_offset: 0,
                        },
                        byte_offset: 304,
                        shift: 5,
                        bit_offset: 0,
                        mask: u32::MAX,
                        stride: 32,
                        index_offset: None,
                    },
                    cbv_index_offset: valid_outer,
                    cbv_index_stride: 304,
                },
            },
            SidecarBinding {
                group: 0,
                binding: 1,
                kind: SidecarBindingKind::Sampler,
                view_dimension: None,
                sample_type: None,
                multisampled: false,
                storage_format: None,
                min_binding_size_bytes: None,
                source: SidecarBindingSource::Cbv2IndexedSamplerHeap {
                    heap: CbvIndexedHeapSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 10 },
                        byte_offset: 16,
                        shift: 4,
                        bit_offset: 8,
                        mask: 0xFF,
                        stride: 16,
                        index_offset: None,
                    },
                    cbv_index_offset: CbvDwordSource {
                        cbv: CbvRefSource::RootConstants { user_sgpr: 12 },
                        byte_offset: 4,
                        bit_offset: 16,
                        mask: 0xFFFF,
                        index_offset: None,
                    },
                    cbv_index_stride: 1,
                },
            },
            SidecarBinding {
                group: 0,
                binding: 2,
                kind: SidecarBindingKind::Texture,
                view_dimension: Some("2d"),
                sample_type: Some("float"),
                multisampled: false,
                storage_format: None,
                min_binding_size_bytes: None,
                source: SidecarBindingSource::LaneIndexedResourceHeapWithCbvOffset {
                    heap: LaneIndexedHeapSource {
                        max_count: 8,
                        shift: 5,
                        stride: 32,
                        window_base: Some(CbvDwordSource {
                            cbv: CbvRefSource::Table {
                                user_sgpr: 9,
                                table_byte_offset: 32,
                            },
                            byte_offset: 64,
                            bit_offset: 0,
                            mask: 0xFFFF,
                            index_offset: None,
                        }),
                    },
                    cbv_index_offset: CbvDwordSource {
                        cbv: CbvRefSource::RootDescriptor { user_sgpr: 10 },
                        byte_offset: 8,
                        bit_offset: 0,
                        mask: u32::MAX,
                        index_offset: Some(CbvRootIndexOffset {
                            user_sgpr: 14,
                            stride: 24,
                        }),
                    },
                    cbv_index_stride: 16,
                },
            },
        ],
        vertex_inputs: Vec::new(),
        vs_outputs: Vec::new(),
        ps_inputs: Vec::new(),
        mesh_output: None,
        rt_arena: false,
        rect_list_expanded: false,
        ro_pack: None,
        st_spill: None, sbuf_strides: None,
    });
    assert!(
        sc.validate().is_empty(),
        "valid 2-level cbv_index_offset sidecar must pass validation: {:?}",
        sc.validate()
    );
    let json = sc.render_json();
    let reparsed = StageReflectionSidecar::parse_json(&json)
        .expect("2-level cbv_index_offset sidecar JSON must round-trip via parse_json");
    assert!(
        reparsed.validate().is_empty(),
        "reparsed sidecar must pass validation: {:?}",
        reparsed.validate()
    );
    assert_eq!(reparsed.render_json(), json);
    let st = reparsed.stages.get(&0x2026_cb02).expect("stage 0x2026cb02");
    assert_eq!(st.bindings, sc.stages[&0x2026_cb02].bindings);

    // Reject mutual exclusion (both index_offset and cbv_index_offset) at parse_json and validate().
    let both_json = r#"{
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000000001": {
          "stage": "fragment",
          "bindings": [{
            "group": 0, "binding": 0, "kind": "texture",
            "source": {
              "cbv_indexed_resource_heap": {
                "cbv": {"user_sgpr": 9, "table_byte_offset": 0},
                "byte_offset": 304, "shift": 5,
                "index_offset": {"user_sgpr": 14, "stride": 4},
                "cbv_index_offset": {
                  "cbv": {"user_sgpr": 9, "table_byte_offset": 96},
                  "byte_offset": 120, "stride": 304
                }
              }
            }
          }]
        }
      }
    }"#;
    let err_both = StageReflectionSidecar::parse_json(both_json).unwrap_err();
    assert!(
        err_both.contains("index_offset") && err_both.contains("cbv_index_offset"),
        "expected mutual exclusion error, got: {err_both}"
    );

    // Reject recursive nested cbv_index_offset (max depth 1).
    let nested_json = r#"{
      "schema": "playgta6-stage-reflection",
      "version": 3,
      "stages": {
        "0x0000000000000001": {
          "stage": "fragment",
          "bindings": [{
            "group": 0, "binding": 0, "kind": "texture",
            "source": {
              "cbv_indexed_resource_heap": {
                "cbv": {"user_sgpr": 9, "table_byte_offset": 0},
                "byte_offset": 304, "shift": 5,
                "cbv_index_offset": {
                  "cbv": {"user_sgpr": 9, "table_byte_offset": 96},
                  "byte_offset": 120, "stride": 304,
                  "cbv_index_offset": {
                    "cbv": {"user_sgpr": 9, "table_byte_offset": 128},
                    "byte_offset": 0, "stride": 4
                  }
                }
              }
            }
          }]
        }
      }
    }"#;
    let err_nested = StageReflectionSidecar::parse_json(nested_json).unwrap_err();
    assert!(
        err_nested.contains("nest"),
        "expected nested cbv_index_offset error, got: {err_nested}"
    );

    // Reject programmatic mutual exclusion and invalid outer strides/bounds via validate().
    let mut bad = sc.clone();
    if let SidecarBindingSource::Cbv2IndexedResourceHeap {
        heap,
        cbv_index_offset,
        cbv_index_stride,
    } = &mut bad.stages.get_mut(&0x2026_cb02).unwrap().bindings[0].source
    {
        heap.index_offset = Some(CbvRootIndexOffset {
            user_sgpr: 14,
            stride: 4,
        });
        cbv_index_offset.byte_offset = 122;
        cbv_index_offset.bit_offset = 32;
        cbv_index_offset.mask = 0;
        *cbv_index_stride = 3;
    }
    let errs = bad.validate();
    assert!(errs.iter().any(|e| e.contains("both index_offset and cbv_index_offset")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("cbv_index_offset") && e.contains("stride 3")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("byte_offset 122")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("bit_offset 32")), "{errs:?}");
    assert!(errs.iter().any(|e| e.contains("mask must be non-zero")), "{errs:?}");
}

// -- minimal JSON reader (the crate has no JSON dependency) -----------------

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub(super) fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub(super) fn as_obj(&self) -> Option<&Vec<(String, Json)>> {
        match self {
            Json::Obj(members) => Some(members),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&Vec<Json>> {
        match self {
            Json::Arr(items) => Some(items),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Num(n) if *n >= 0.0 && n.fract() == 0.0 => Some(*n as u64),
            _ => None,
        }
    }
}

pub(super) fn parse_json(text: &str) -> Json {
    let mut parser = JsonParser {
        bytes: text.as_bytes(),
        pos: 0,
    };
    let value = parser.value();
    parser.ws();
    assert_eq!(
        parser.pos,
        parser.bytes.len(),
        "trailing data after JSON value"
    );
    value
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl JsonParser<'_> {
    fn ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> u8 {
        self.ws();
        *self
            .bytes
            .get(self.pos)
            .unwrap_or_else(|| panic!("unexpected end of JSON"))
    }

    fn eat(&mut self, byte: u8) {
        assert_eq!(
            self.peek(),
            byte,
            "expected '{}' at byte {}",
            byte as char,
            self.pos
        );
        self.pos += 1;
    }

    fn value(&mut self) -> Json {
        match self.peek() {
            b'{' => {
                self.pos += 1;
                let mut members: Vec<(String, Json)> = Vec::new();
                if self.peek() == b'}' {
                    self.pos += 1;
                    return Json::Obj(members);
                }
                loop {
                    let key = self.string();
                    assert!(
                        members.iter().all(|(k, _)| *k != key),
                        "duplicate key {key}"
                    );
                    self.eat(b':');
                    let value = self.value();
                    members.push((key, value));
                    match self.peek() {
                        b',' => self.pos += 1,
                        b'}' => {
                            self.pos += 1;
                            return Json::Obj(members);
                        }
                        other => panic!("unexpected '{}' in object", other as char),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == b']' {
                    self.pos += 1;
                    return Json::Arr(items);
                }
                loop {
                    items.push(self.value());
                    match self.peek() {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            return Json::Arr(items);
                        }
                        other => panic!("unexpected '{}' in array", other as char),
                    }
                }
            }
            b'"' => Json::Str(self.string()),
            b't' => self.literal("true", Json::Bool(true)),
            b'f' => self.literal("false", Json::Bool(false)),
            b'n' => self.literal("null", Json::Null),
            _ => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && matches!(
                        self.bytes[self.pos],
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'
                    )
                {
                    self.pos += 1;
                }
                let text = std::str::from_utf8(&self.bytes[start..self.pos]).unwrap();
                Json::Num(
                    text.parse()
                        .unwrap_or_else(|_| panic!("bad number '{text}'")),
                )
            }
        }
    }

    fn literal(&mut self, word: &str, value: Json) -> Json {
        assert!(
            self.bytes[self.pos..].starts_with(word.as_bytes()),
            "expected {word}"
        );
        self.pos += word.len();
        value
    }

    fn string(&mut self) -> String {
        self.eat(b'"');
        let mut out = String::new();
        loop {
            let start = self.pos;
            let byte = self.bytes[self.pos];
            self.pos += 1;
            match byte {
                b'"' => return out,
                b'\\' => {
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .unwrap();
                            self.pos += 4;
                            let code = u32::from_str_radix(hex, 16).unwrap();
                            out.push(char::from_u32(code).unwrap());
                        }
                        other => panic!("bad escape '\\{}'", other as char),
                    }
                }
                _ => {
                    // Copy one full UTF-8 sequence.
                    while self.pos < self.bytes.len() && (self.bytes[self.pos] & 0xC0) == 0x80 {
                        self.pos += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.bytes[start..self.pos]).unwrap());
                }
            }
        }
    }
}
