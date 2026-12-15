//! Synthetic unit & Naga round-trip tests for over-limit lossless inline-sampler compaction
//! (`maxSamplersPerShaderStage = 16`, `binding_pack_sampler.rs`).

use std::collections::BTreeSet;

use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::binding_pack::{
    StageBindingCounts, StageBindingLimitAudit, StageBindingLimits, compact_module_bindings,
};
use playgta6_shaders::rdna2_to_wgsl::{
    LaneIndexedHeapSource, WgslBindingInfo, WgslBindingSource,
};

const BASELINE_CAPS: Capabilities =
    Capabilities::SHADER_FLOAT16_IN_FLOAT32.union(Capabilities::CUBE_ARRAY_TEXTURES);

/// Encode a standard GFX10 S# 4-dword sampler descriptor.
///
/// * `clamp`: SQ_TEX_CLAMP (`0`=WRAP, `1`=MIRROR, `2`=CLAMP_LAST_TEXEL, `6`=CLAMP_BORDER)
/// * `mag_min`: SQ_TEX_XY_FILTER (`0`=POINT, `1`=BILINEAR, `2`=ANISO_POINT, `3`=ANISO_BILINEAR)
/// * `mip`: SQ_TEX_MIP_FILTER (`0`=NONE, `1`=POINT, `2`=LINEAR)
/// * `max_lod_u4_8`: U4.8 max LOD (e.g. `3072` = 12.0, `0` = 0.0)
/// * `cmp_func`: `depth_compare_func` (`0..=7`)
fn make_sdwords(
    clamp: u32,
    mag_min: u32,
    mip: u32,
    max_lod_u4_8: u32,
    cmp_func: u32,
    disable_cube_wrap: bool,
) -> [u32; 4] {
    let w0 = (clamp & 7)
        | ((clamp & 7) << 3)
        | ((clamp & 7) << 6)
        | ((cmp_func & 7) << 12)
        | (u32::from(disable_cube_wrap) << 28);
    let w1 = (max_lod_u4_8 & 0xfff) << 12;
    let w2 = ((mag_min & 3) << 20) | ((mag_min & 3) << 22) | ((mip & 3) << 26);
    let w3 = 0u32;
    [w0, w1, w2, w3]
}

fn binding_info(
    binding: u32,
    name: impl Into<String>,
    kind: &'static str,
    source: Option<WgslBindingSource>,
) -> WgslBindingInfo {
    WgslBindingInfo {
        group: 0,
        binding,
        name: name.into(),
        kind,
        source,
        unresolved_reason: None,
        min_binding_size_bytes: None,
        highest_vec4_offset: None,
        sample_type: None,
        storage_format: None,
        view_dimension: None,
    }
}

fn validate_and_roundtrip(module: &naga::Module) -> String {
    let mut validator = Validator::new(ValidationFlags::all(), BASELINE_CAPS);
    let info = validator
        .validate(module)
        .expect("compacted Naga module must validate");
    let wgsl = naga::back::wgsl::write_string(
        module,
        &info,
        naga::back::wgsl::WriterFlags::EXPLICIT_TYPES,
    )
    .expect("WGSL emission must succeed");
    let reparsed = naga::front::wgsl::parse_str(&wgsl).expect("emitted WGSL must re-parse");
    let mut validator2 = Validator::new(ValidationFlags::all(), BASELINE_CAPS);
    validator2
        .validate(&reparsed)
        .expect("re-parsed WGSL must validate");
    wgsl
}

fn count_samplers(bindings: &[WgslBindingInfo]) -> usize {
    StageBindingCounts::from_wgsl_bindings(bindings, false, false).samplers
}

fn sampler_bindings(bindings: &[WgslBindingInfo]) -> Vec<(u32, Option<WgslBindingSource>)> {
    bindings
        .iter()
        .filter(|b| b.kind == "sampler" || b.kind == "sampler_comparison")
        .map(|b| (b.binding, b.source))
        .collect()
}

/// Build a synthetic compute shader with `n_table` distinct table samplers (`b10..`) plus the
/// supplied inline sampler specs (`(binding, is_comparison, sdwords, use_expr_template)`),
/// writing the summed samples into `@binding(0) var<storage, read_write> out: array<vec4<f32>>`.
fn build_sampler_module(
    n_table: u32,
    extra_decls: &str,
    inline_specs: &[(u32, bool, [u32; 4], &str)],
    include_heap_sampler: Option<u32>,
) -> (naga::Module, Vec<WgslBindingInfo>) {
    let mut wgsl = String::new();
    let mut bindings = Vec::new();

    wgsl.push_str("@group(0) @binding(0) var<storage, read_write> out_buf: array<vec4<f32>>;\n");
    bindings.push(binding_info(
        0,
        "out_buf",
        "storage",
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 0,
        }),
    ));
    wgsl.push_str("@group(0) @binding(1) var tex2d: texture_2d<f32>;\n");
    bindings.push(binding_info(
        1,
        "tex2d",
        "texture_2d",
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 32,
        }),
    ));
    wgsl.push_str("@group(0) @binding(2) var texcube: texture_cube<f32>;\n");
    bindings.push(binding_info(
        2,
        "texcube",
        "texture_cube",
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 64,
        }),
    ));
    wgsl.push_str("@group(0) @binding(3) var texcube_arr: texture_cube_array<f32>;\n");
    bindings.push(binding_info(
        3,
        "texcube_arr",
        "texture_cube_array",
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 96,
        }),
    ));
    wgsl.push_str("@group(0) @binding(4) var texdepth: texture_depth_2d;\n");
    bindings.push(binding_info(
        4,
        "texdepth",
        "texture_depth_2d",
        Some(WgslBindingSource::Table {
            user_sgpr: 8,
            table_byte_offset: 128,
        }),
    ));

    for i in 0..n_table {
        let b = 10 + i;
        wgsl.push_str(&format!("@group(0) @binding({b}) var tsamp{i}: sampler;\n"));
        bindings.push(binding_info(
            b,
            format!("tsamp{i}"),
            "sampler",
            Some(WgslBindingSource::Table {
                user_sgpr: 11,
                table_byte_offset: 1024 + i * 16,
            }),
        ));
    }

    for &(b, is_cmp, sdwords, _) in inline_specs {
        let ty = if is_cmp {
            "sampler_comparison"
        } else {
            "sampler"
        };
        let kind = if is_cmp {
            "sampler_comparison"
        } else {
            "sampler"
        };
        wgsl.push_str(&format!("@group(0) @binding({b}) var isamp{b}: {ty};\n"));
        bindings.push(binding_info(
            b,
            format!("isamp{b}"),
            kind,
            Some(WgslBindingSource::InlineSampler { sdwords }),
        ));
    }

    if let Some(hb) = include_heap_sampler {
        wgsl.push_str(&format!("@group(0) @binding({hb}) var hsamp: sampler;\n"));
        bindings.push(binding_info(
            hb,
            "hsamp",
            "sampler",
            Some(WgslBindingSource::LaneIndexedSamplerHeap(
                LaneIndexedHeapSource {
                    window_base: None,
                    shift: 4,
                    stride: 16,
                    max_count: 64,
                },
            )),
        ));
    }

    wgsl.push_str(extra_decls);
    wgsl.push_str("\n@compute @workgroup_size(1, 1, 1)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n");
    wgsl.push_str("  let uv = vec2<f32>(f32(gid.x) * 0.25, f32(gid.y) * 0.25);\n");
    wgsl.push_str("  let dir = vec3<f32>(uv.x, uv.y, 1.0);\n");
    wgsl.push_str("  let dyn_lod = f32(gid.z) * 0.5;\n");
    wgsl.push_str("  var acc = vec4<f32>(0.0);\n");
    for i in 0..n_table {
        wgsl.push_str(&format!(
            "  acc = acc + textureSampleLevel(tex2d, tsamp{i}, uv, 0.0);\n"
        ));
    }
    for &(b, _, _, expr_tmpl) in inline_specs {
        let expr = expr_tmpl.replace("{S}", &format!("isamp{b}"));
        wgsl.push_str(&format!("  acc = acc + {expr};\n"));
    }
    if include_heap_sampler.is_some() {
        wgsl.push_str("  acc = acc + textureSampleLevel(tex2d, hsamp, uv, 0.0);\n");
    }
    wgsl.push_str("  out_buf[gid.x] = acc;\n}\n");

    let module = naga::front::wgsl::parse_str(&wgsl).expect("synthetic WGSL must parse");
    (module, bindings)
}

#[test]
fn below_limit_inline_samplers_are_untouched() {
    let repeat_lin = make_sdwords(0, 1, 2, 3072, 0, false);
    let clamp_lin = make_sdwords(2, 1, 2, 3072, 0, false);
    let border_lin = make_sdwords(6, 1, 2, 3072, 0, false);

    // 13 table + 3 cube-only inline = 16 samplers (within limit -> untouched).
    let (mut module, mut bindings) = build_sampler_module(
        13,
        "",
        &[
            (50, false, repeat_lin, "textureSampleLevel(texcube, {S}, dir, dyn_lod)"),
            (51, false, clamp_lin, "textureSampleLevel(texcube, {S}, dir, dyn_lod)"),
            (52, false, border_lin, "textureSampleLevel(texcube, {S}, dir, 0.0)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 16);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&bindings), 16);
    validate_and_roundtrip(&module);
}

#[test]
fn tier1_exact_api_inline_samplers_fold_over_limit() {
    let base = make_sdwords(2, 1, 2, 3072, 0, false);
    // Differs only in non-comparison `depth_compare_func`, `perf_mip`, and `z_filter` bits.
    let hw_variant = [
        base[0] | (5 << 12),
        base[1] | (3 << 24),
        base[2] | (2 << 24),
        base[3],
    ];

    let (mut module, mut bindings) = build_sampler_module(
        15,
        "",
        &[
            (50, false, base, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
            (51, false, hw_variant, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 1);
    assert_eq!(count_samplers(&bindings), 16);
    assert!(
        StageBindingLimitAudit::audit_wgsl_bindings(
            &bindings,
            false,
            false,
            StageBindingLimits::webgpu_d3d12()
        )
        .within_limits()
    );
    let kept = sampler_bindings(&bindings);
    assert!(kept.iter().any(|&(b, _)| b == 50));
    assert!(!kept.iter().any(|&(b, _)| b == 51));
    validate_and_roundtrip(&module);
}

#[test]
fn tier2_cube_only_inline_samplers_fold_address_modes_17_to_15() {
    let point_wrap = make_sdwords(0, 0, 1, 3072, 0, false);
    let linear_wrap = make_sdwords(0, 1, 2, 3072, 0, false);
    let point_clamp = make_sdwords(2, 0, 1, 3072, 0, false);
    let linear_mippoint_clamp = make_sdwords(2, 1, 1, 3072, 0, false);
    let linear_clamp = make_sdwords(2, 1, 2, 3072, 0, false);
    let linear_border = make_sdwords(6, 1, 2, 3072, 0, false);
    let cmp_clamp = make_sdwords(2, 1, 2, 3072, 3, false);

    // Mirrors the exact 17-sampler layout: 9 table + 7 inline (3 cube-array linear) + 1 heap.
    let (mut module, mut bindings) = build_sampler_module(
        9,
        "",
        &[
            (67, false, point_wrap, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
            (
                68,
                false,
                linear_wrap,
                "textureSampleLevel(texcube_arr, {S}, dir, 0i, dyn_lod)",
            ),
            (69, false, point_clamp, "textureSampleLevel(tex2d, {S}, uv, 0.0)"),
            (
                70,
                false,
                linear_mippoint_clamp,
                "textureSampleLevel(tex2d, {S}, uv, 1.0)",
            ),
            (
                71,
                false,
                linear_clamp,
                "textureSampleLevel(texcube_arr, {S}, dir, 0i, dyn_lod)",
            ),
            (
                72,
                false,
                linear_border,
                "textureSampleLevel(texcube_arr, {S}, dir, 0i, 0.0)",
            ),
            (
                73,
                true,
                cmp_clamp,
                "vec4<f32>(textureSampleCompareLevel(texdepth, {S}, uv, 0.5))",
            ),
        ],
        Some(74),
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 2);
    assert_eq!(count_samplers(&bindings), 15);
    let kept = sampler_bindings(&bindings);
    // Exact ClampToEdge cube sampler (b71) survives; Repeat (b68) and Border (b72) redirect to it.
    assert!(kept.iter().any(|&(b, _)| b == 71));
    assert!(!kept.iter().any(|&(b, _)| b == 68));
    assert!(!kept.iter().any(|&(b, _)| b == 72));
    // All other inline samplers (point wrap, point clamp, mip-point clamp, comparison) and heap survive.
    for req in [67u32, 69, 70, 73, 74] {
        assert!(kept.iter().any(|&(b, _)| b == req), "missing b{req}");
    }
    let wgsl = validate_and_roundtrip(&module);
    assert!(!wgsl.contains("isamp68"));
    assert!(!wgsl.contains("isamp72"));
    assert!(wgsl.contains("isamp71"));
}

#[test]
fn tier2_cube_only_folds_into_non_cube_survivor_preserving_non_cube_address_mode() {
    let linear_wrap = make_sdwords(0, 1, 2, 3072, 0, false);
    let linear_clamp = make_sdwords(2, 1, 2, 3072, 0, false);

    // b50 (Repeat) samples a 2D texture -> MUST survive; b51 (Clamp) samples only cube -> redirects to b50.
    let (mut module, mut bindings) = build_sampler_module(
        15,
        "",
        &[
            (50, false, linear_wrap, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
            (51, false, linear_clamp, "textureSampleLevel(texcube, {S}, dir, dyn_lod)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 1);
    assert_eq!(count_samplers(&bindings), 16);
    let kept = sampler_bindings(&bindings);
    assert!(kept.iter().any(|&(b, _)| b == 50));
    assert!(!kept.iter().any(|&(b, _)| b == 51));
    validate_and_roundtrip(&module);
}

#[test]
fn tier2_does_not_fold_when_disable_cube_wrap_or_both_non_cube() {
    let wrap_no_cube = make_sdwords(0, 1, 2, 3072, 0, true);
    let clamp = make_sdwords(2, 1, 2, 3072, 0, false);

    let (mut m1, mut b1) = build_sampler_module(
        15,
        "",
        &[
            (50, false, wrap_no_cube, "textureSampleLevel(texcube, {S}, dir, dyn_lod)"),
            (51, false, clamp, "textureSampleLevel(texcube, {S}, dir, dyn_lod)"),
        ],
        None,
    );
    let s1 = compact_module_bindings(
        &mut m1,
        &mut b1,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(s1.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&b1), 17);

    let wrap = make_sdwords(0, 1, 2, 3072, 0, false);
    let (mut m2, mut b2) = build_sampler_module(
        15,
        "",
        &[
            (50, false, wrap, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
            (51, false, clamp, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    let s2 = compact_module_bindings(
        &mut m2,
        &mut b2,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(s2.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&b2), 17);
}

#[test]
fn tier3_integer_lod_mip_invariant_folds_over_limit() {
    let clamp_mip_point = make_sdwords(2, 1, 1, 3072, 0, false);
    let clamp_mip_linear = make_sdwords(2, 1, 2, 3072, 0, false);

    // b50 uses only exact integer LODs (0.0 and 1.0); b51 uses dynamic LOD.
    // Tier 3 folds b50 -> b51 so b51 keeps trilinear filtering for dynamic LODs.
    let (mut module, mut bindings) = build_sampler_module(
        15,
        "",
        &[
            (
                50,
                false,
                clamp_mip_point,
                "(textureSampleLevel(tex2d, {S}, uv, 0.0) + textureSampleLevel(tex2d, {S}, uv, 1.0))",
            ),
            (51, false, clamp_mip_linear, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 1);
    assert_eq!(count_samplers(&bindings), 16);
    let kept = sampler_bindings(&bindings);
    assert!(!kept.iter().any(|&(b, _)| b == 50));
    assert!(kept.iter().any(|&(b, _)| b == 51));
    validate_and_roundtrip(&module);
}

#[test]
fn tier3_rejects_fractional_lod_and_incompatible_lod_clamps() {
    let clamp_mip_point = make_sdwords(2, 1, 1, 3072, 0, false);
    let clamp_mip_linear = make_sdwords(2, 1, 2, 3072, 0, false);

    // Fractional constant LOD 0.5 depends on mipmapFilter -> MUST NOT fold.
    let (mut m1, mut b1) = build_sampler_module(
        15,
        "",
        &[
            (50, false, clamp_mip_point, "textureSampleLevel(tex2d, {S}, uv, 0.5)"),
            (51, false, clamp_mip_linear, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    let s1 = compact_module_bindings(
        &mut m1,
        &mut b1,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(s1.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&b1), 17);

    // mip_filter=NONE forces max_lod=0, so lod=1.0 clamps to 0.0 under b50 vs 1.0 under b51 -> MUST NOT fold.
    let clamp_mip_none = make_sdwords(2, 1, 0, 3072, 0, false);
    let (mut m2, mut b2) = build_sampler_module(
        15,
        "",
        &[
            (50, false, clamp_mip_none, "textureSampleLevel(tex2d, {S}, uv, 1.0)"),
            (51, false, clamp_mip_linear, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    let s2 = compact_module_bindings(
        &mut m2,
        &mut b2,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(s2.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&b2), 17);
}

#[test]
fn tier4_wgpu_border_folds_into_clamp_on_non_cube_when_still_over_limit() {
    let border_lin = make_sdwords(6, 1, 2, 3072, 0, false);
    let clamp_lin = make_sdwords(2, 1, 2, 3072, 0, false);

    // Both sample 2D with dynamic LOD -> Tiers 1..3 skip, Tier 4 folds BORDER (b50) into exact CLAMP (b51).
    let (mut module, mut bindings) = build_sampler_module(
        15,
        "",
        &[
            (50, false, border_lin, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
            (51, false, clamp_lin, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 1);
    assert_eq!(count_samplers(&bindings), 16);
    let kept = sampler_bindings(&bindings);
    assert!(!kept.iter().any(|&(b, _)| b == 50));
    assert!(kept.iter().any(|&(b, _)| b == 51));
    validate_and_roundtrip(&module);
}

#[test]
fn never_merges_comparison_with_non_comparison_or_distinct_compare_funcs() {
    let clamp_regular = make_sdwords(2, 1, 2, 3072, 3, false);
    let clamp_cmp_le = make_sdwords(2, 1, 2, 3072, 3, false);
    let clamp_cmp_lt = make_sdwords(2, 1, 2, 3072, 1, false);

    let (mut module, mut bindings) = build_sampler_module(
        14,
        "",
        &[
            (50, false, clamp_regular, "textureSampleLevel(texcube, {S}, dir, 0.0)"),
            (
                51,
                true,
                clamp_cmp_le,
                "vec4<f32>(textureSampleCompareLevel(texdepth, {S}, uv, 0.5))",
            ),
            (
                52,
                true,
                clamp_cmp_lt,
                "vec4<f32>(textureSampleCompareLevel(texdepth, {S}, uv, 0.5))",
            ),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&bindings), 17);
}

#[test]
fn sampler_passed_to_helper_function_is_conservatively_excluded_from_usage_tiers() {
    let wrap_lin = make_sdwords(0, 1, 2, 3072, 0, false);
    let clamp_lin = make_sdwords(2, 1, 2, 3072, 0, false);
    let helper = r#"
fn sample_helper(s: sampler, c: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(tex2d, s, c, 0.0);
}
"#;

    // b50 is passed to `sample_helper` (which samples 2D!) -> must NOT be classified as cube-only!
    let (mut module, mut bindings) = build_sampler_module(
        15,
        helper,
        &[
            (50, false, wrap_lin, "sample_helper({S}, uv)"),
            (51, false, clamp_lin, "textureSampleLevel(tex2d, {S}, uv, dyn_lod)"),
        ],
        None,
    );
    assert_eq!(count_samplers(&bindings), 17);

    let stats = compact_module_bindings(
        &mut module,
        &mut bindings,
        false,
        false,
        &BTreeSet::new(),
        StageBindingLimits::webgpu_d3d12(),
    );
    assert_eq!(stats.duplicate_bindings_folded, 0);
    assert_eq!(count_samplers(&bindings), 17);
}
