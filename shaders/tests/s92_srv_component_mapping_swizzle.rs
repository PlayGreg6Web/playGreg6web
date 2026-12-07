//! S92: Bit-exact D3D12 SRV `Shader4ComponentMapping` swizzle tests (`#2419`).

use std::collections::BTreeMap;
use std::path::PathBuf;

use naga::{
    Block, Expression, Function, Handle, Literal, MathFunction, Module, Scalar, Statement,
    StorageFormat, SwizzleComponent, TypeInner,
};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use playgta6_shaders::convert::fnv1a_64;
use playgta6_shaders::rdna2_pack::{
    Rdna2BlobInput, Rdna2PackOptions, SampleTypeHints, StorageFormatHints,
    load_swizzle_hints_file, pack_rdna2_blobs, parse_swizzle_hints_json,
};
use playgta6_shaders::rdna2_to_wgsl::{
    D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, MrtOutputType, Rdna2StageOverride,
    Rdna2TranslateOptions, SrvChannel, SrvComponentMapping, SrvSwizzleOverrides,
    translate_rdna2_to_wgsl,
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

fn enc_smem(
    op: u8,
    sdata: u8,
    sbase_pair: u8,
    soffset: u8,
    offset: i32,
    glc: bool,
    dlc: bool,
) -> [u32; 2] {
    let w0 = (0b111101u32 << 26)
        | (u32::from(op) << 18)
        | (u32::from(glc) << 16)
        | (u32::from(dlc) << 14)
        | (u32::from(sdata & 0x7F) << 6)
        | u32::from(sbase_pair & 0x3F);
    let w1 = (u32::from(soffset & 0x7F) << 25) | ((offset as u32) & 0x001F_FFFF);
    [w0, w1]
}

#[allow(clippy::too_many_arguments)]
fn enc_mimg_ex(
    op: u8,
    dmask: u8,
    dim: u8,
    vaddr: u8,
    vdata: u8,
    srsrc: u8,
    ssamp: u8,
    d16: bool,
) -> [u32; 2] {
    let w0 = (0b111100u32 << 26)
        | (u32::from(op & 0x7F) << 18)
        | (u32::from(dmask & 0xF) << 8)
        | (u32::from(dim & 0x7) << 3)
        | u32::from((op >> 7) & 0x1);
    let w1 = (u32::from(d16) << 31)
        | (u32::from(ssamp & 0x1F) << 21)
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

fn parse_and_validate_wgsl(wgsl: &str) -> Module {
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
    module
}

fn compute_opts_with_swizzle(sw: Option<SrvComponentMapping>) -> Rdna2TranslateOptions {
    let mut srv_swizzles = SrvSwizzleOverrides::default();
    if let Some(mapping) = sw {
        srv_swizzles.by_table.insert((4, 0x40), mapping);
    }
    Rdna2TranslateOptions {
        stage: Rdna2StageOverride::Compute,
        srv_swizzles,
        ..Rdna2TranslateOptions::default()
    }
}

/// Compute shader: load SRV T# at `(s4, 0x40)`, optional S# at `(s4, 0x80)`, UAV T# at `(s4, 0x00)`,
/// run `op` (`dmask`, `dim`, `d16`), and `image_store` `v[8:11]` (or `v8` when `store_dmask` is 1)
/// to UAV so all channels stay live.
fn srv_to_uav_program(
    op: u8,
    dmask: u8,
    dim: u8,
    with_sampler: bool,
    d16: bool,
    store_dmask: u8,
) -> Vec<u8> {
    let mut words = vec![
        enc_sop1(0x03, 20, 4),    // s20 = s4 (table ptr lo)
        enc_sop1(0x03, 21, 0x80), // s21 = 0
    ];
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T# -> s[40:47] (srsrc=10)
    if with_sampler {
        words.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 0x80, false, false)); // S# -> s[48:51] (ssamp=12)
    }
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T# -> s[32:39] (srsrc=8)
    let ssamp = if with_sampler { 12 } else { 0 };
    words.extend_from_slice(&enc_mimg_ex(op, dmask, dim, 0, 8, 10, ssamp, d16));
    words.extend_from_slice(&enc_mimg_ex(0x08, store_dmask, 1, 0, 8, 8, 0, false));
    words.push(enc_sopp(0x01, 0));
    words_to_bytes(&words)
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ChannelOrigin {
    TexChannel(u32),
    F32Lit(f32),
    U32Bits(u32),
    I32Bits(i32),
    Other,
}

fn collect_local_last_stores(
    func: &Function,
) -> (
    BTreeMap<Handle<naga::LocalVariable>, Handle<Expression>>,
    BTreeMap<Handle<Expression>, Handle<Expression>>,
) {
    fn walk(
        func: &Function,
        block: &Block,
        stores: &mut BTreeMap<Handle<naga::LocalVariable>, Handle<Expression>>,
        call_arg0: &mut BTreeMap<Handle<Expression>, Handle<Expression>>,
    ) {
        for stmt in block.iter() {
            match stmt {
                Statement::Store { pointer, value } => {
                    if let Expression::LocalVariable(lv) = func.expressions[*pointer] {
                        stores.insert(lv, *value);
                    }
                }
                Statement::Call { arguments, result: Some(res), .. } => {
                    if let Some(&arg0) = arguments.first() {
                        call_arg0.insert(*res, arg0);
                    }
                }
                Statement::Block(b) => walk(func, b, stores, call_arg0),
                Statement::If { accept, reject, .. } => {
                    walk(func, accept, stores, call_arg0);
                    walk(func, reject, stores, call_arg0);
                }
                Statement::Loop { body, continuing, .. } => {
                    walk(func, body, stores, call_arg0);
                    walk(func, continuing, stores, call_arg0);
                }
                Statement::Switch { cases, .. } => {
                    for c in cases {
                        walk(func, &c.body, stores, call_arg0);
                    }
                }
                _ => {}
            }
        }
    }
    let mut stores = BTreeMap::new();
    let mut call_arg0 = BTreeMap::new();
    walk(func, &func.body, &mut stores, &mut call_arg0);
    (stores, call_arg0)
}

fn find_first_image_store_value(block: &Block) -> Option<Handle<Expression>> {
    for stmt in block.iter() {
        match stmt {
            Statement::ImageStore { value, .. } => return Some(*value),
            Statement::Block(b) => {
                if let Some(v) = find_first_image_store_value(b) {
                    return Some(v);
                }
            }
            Statement::If { accept, reject, .. } => {
                if let Some(v) =
                    find_first_image_store_value(accept).or_else(|| find_first_image_store_value(reject))
                {
                    return Some(v);
                }
            }
            _ => {}
        }
    }
    None
}

fn swizzle_idx(c: SwizzleComponent) -> u32 {
    match c {
        SwizzleComponent::X => 0,
        SwizzleComponent::Y => 1,
        SwizzleComponent::Z => 2,
        SwizzleComponent::W => 3,
    }
}

fn zero_origin_for_type(module: &Module, ty: Handle<naga::Type>) -> ChannelOrigin {
    match module.types[ty].inner {
        TypeInner::Scalar(Scalar::F32) | TypeInner::Vector { scalar: Scalar::F32, .. } => {
            ChannelOrigin::F32Lit(0.0)
        }
        TypeInner::Scalar(Scalar::U32) | TypeInner::Vector { scalar: Scalar::U32, .. } => {
            ChannelOrigin::U32Bits(0)
        }
        TypeInner::Scalar(Scalar::I32) | TypeInner::Vector { scalar: Scalar::I32, .. } => {
            ChannelOrigin::I32Bits(0)
        }
        _ => ChannelOrigin::Other,
    }
}

fn trace_scalar_origin(
    module: &Module,
    func: &Function,
    stores: &BTreeMap<Handle<naga::LocalVariable>, Handle<Expression>>,
    call_arg0: &BTreeMap<Handle<Expression>, Handle<Expression>>,
    expr: Handle<Expression>,
    depth: u32,
) -> ChannelOrigin {
    if depth > 16 {
        return ChannelOrigin::Other;
    }
    match &func.expressions[expr] {
        Expression::Literal(Literal::F32(v)) => ChannelOrigin::F32Lit(*v),
        Expression::Literal(Literal::U32(v)) => ChannelOrigin::U32Bits(*v),
        Expression::Literal(Literal::I32(v)) => ChannelOrigin::I32Bits(*v),
        Expression::ZeroValue(ty) => zero_origin_for_type(module, *ty),
        Expression::CallResult(_) => call_arg0
            .get(&expr)
            .map(|&arg0| trace_scalar_origin(module, func, stores, call_arg0, arg0, depth + 1))
            .unwrap_or(ChannelOrigin::Other),
        Expression::Load { pointer } => {
            if let Expression::LocalVariable(lv) = func.expressions[*pointer]
                && let Some(&stored) = stores.get(&lv)
            {
                return trace_scalar_origin(module, func, stores, call_arg0, stored, depth + 1);
            }
            ChannelOrigin::Other
        }
        Expression::As { expr: inner, convert: None, .. } => {
            trace_scalar_origin(module, func, stores, call_arg0, *inner, depth + 1)
        }
        Expression::AccessIndex { base, index } => {
            trace_vec_component_origin(module, func, stores, call_arg0, *base, *index, depth + 1)
        }
        _ => ChannelOrigin::Other,
    }
}

fn trace_vec_component_origin(
    module: &Module,
    func: &Function,
    stores: &BTreeMap<Handle<naga::LocalVariable>, Handle<Expression>>,
    call_arg0: &BTreeMap<Handle<Expression>, Handle<Expression>>,
    vec_expr: Handle<Expression>,
    comp: u32,
    depth: u32,
) -> ChannelOrigin {
    if depth > 16 {
        return ChannelOrigin::Other;
    }
    match &func.expressions[vec_expr] {
        Expression::ImageSample { .. } | Expression::ImageLoad { .. } => {
            ChannelOrigin::TexChannel(comp)
        }
        Expression::ZeroValue(ty) => zero_origin_for_type(module, *ty),
        Expression::Compose { components, .. } => components
            .get(comp as usize)
            .map(|&c| trace_scalar_origin(module, func, stores, call_arg0, c, depth + 1))
            .unwrap_or(ChannelOrigin::Other),
        Expression::Splat { value, .. } => {
            trace_scalar_origin(module, func, stores, call_arg0, *value, depth + 1)
        }
        Expression::Swizzle { vector, pattern, .. } => {
            let mapped = swizzle_idx(pattern[comp as usize]);
            trace_vec_component_origin(module, func, stores, call_arg0, *vector, mapped, depth + 1)
        }
        Expression::As { expr: inner, convert: None, .. } => {
            trace_vec_component_origin(module, func, stores, call_arg0, *inner, comp, depth + 1)
        }
        Expression::Load { pointer } => {
            if let Expression::LocalVariable(lv) = func.expressions[*pointer]
                && let Some(&stored) = stores.get(&lv)
            {
                return trace_vec_component_origin(
                    module, func, stores, call_arg0, stored, comp, depth + 1,
                );
            }
            ChannelOrigin::Other
        }
        _ => ChannelOrigin::Other,
    }
}

fn stored_uav_channels(module: &Module) -> [ChannelOrigin; 4] {
    let func = &module.entry_points[0].function;
    let (stores, call_arg0) = collect_local_last_stores(func);
    let val = find_first_image_store_value(&func.body).expect("entry point must have ImageStore");
    [
        trace_vec_component_origin(module, func, &stores, &call_arg0, val, 0, 0),
        trace_vec_component_origin(module, func, &stores, &call_arg0, val, 1, 0),
        trace_vec_component_origin(module, func, &stores, &call_arg0, val, 2, 0),
        trace_vec_component_origin(module, func, &stores, &call_arg0, val, 3, 0),
    ]
}

// ---------------------------------------------------------------------------
// 1. Unit tests: D3D12 bitfield codec & JSON hint parsing
// ---------------------------------------------------------------------------

#[test]
fn d3d12_component_mapping_bitfield_codec_and_str_parser() {
    assert_eq!(D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, 0x1688);

    // 0x0000 normalizes to default RGBA (0x1688)
    let from_zero = SrvComponentMapping::from_d3d12_mapping(0x0000).expect("0x0000 valid");
    assert_eq!(from_zero, SrvComponentMapping::IDENTITY);
    assert!(from_zero.is_identity());
    assert_eq!(from_zero.to_d3d12_mapping(), 0x1688);
    assert_eq!(from_zero.canonical_str(), "rgba");

    let from_default = SrvComponentMapping::from_d3d12_mapping(0x1688).expect("0x1688 valid");
    assert_eq!(from_default, SrvComponentMapping::IDENTITY);
    assert!(from_default.is_identity());

    // BGRA = 0x160A
    let bgra = SrvComponentMapping::from_d3d12_mapping(0x160A).expect("BGRA valid");
    assert_eq!(
        bgra,
        SrvComponentMapping([SrvChannel::B, SrvChannel::G, SrvChannel::R, SrvChannel::A])
    );
    assert!(!bgra.is_identity());
    assert_eq!(bgra.to_d3d12_mapping(), 0x160A);
    assert_eq!(bgra.canonical_str(), "bgra");

    // XXX1 / RRR1 = 0x1A00
    let xxx1 = SrvComponentMapping::from_d3d12_mapping(0x1A00).expect("XXX1 valid");
    assert_eq!(
        xxx1,
        SrvComponentMapping([SrvChannel::R, SrvChannel::R, SrvChannel::R, SrvChannel::One])
    );
    assert_eq!(xxx1.to_d3d12_mapping(), 0x1A00);
    assert_eq!(xxx1.canonical_str(), "rrr1");

    // 000R = 0x1124
    let zzzr = SrvComponentMapping::from_d3d12_mapping(0x1124).expect("000R valid");
    assert_eq!(
        zzzr,
        SrvComponentMapping([
            SrvChannel::Zero,
            SrvChannel::Zero,
            SrvChannel::Zero,
            SrvChannel::R
        ])
    );
    assert_eq!(zzzr.to_d3d12_mapping(), 0x1124);
    assert_eq!(zzzr.canonical_str(), "000r");

    // Reject reserved channel codes 6 and 7 in every channel slot, plus high bits > bit 12.
    for slot in 0..4u32 {
        for bad in [6u32, 7u32] {
            let word = (0x1688 & !(0x7 << (slot * 3))) | (bad << (slot * 3));
            assert!(
                SrvComponentMapping::from_d3d12_mapping(word).is_none(),
                "channel code {bad} at slot {slot} (0x{word:x}) must be rejected"
            );
        }
    }
    assert!(SrvComponentMapping::from_d3d12_mapping(0x2000 | 0x1688).is_none());

    // String parser: 4-char RGBA/XYZW/01, hex, decimal
    assert_eq!(SrvComponentMapping::parse_swizzle_str("bgra"), Some(bgra));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("ZYXW"), Some(bgra));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("xxx1"), Some(xxx1));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("RRR1"), Some(xxx1));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("000r"), Some(zzzr));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("0x160a"), Some(bgra));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("0X1A00"), Some(xxx1));
    assert_eq!(SrvComponentMapping::parse_swizzle_str("5642"), Some(bgra));
    assert_eq!(
        SrvComponentMapping::parse_swizzle_str("0"),
        Some(SrvComponentMapping::IDENTITY)
    );
    assert_eq!(
        SrvComponentMapping::parse_swizzle_str("5768"),
        Some(SrvComponentMapping::IDENTITY)
    );
    assert_eq!(
        SrvComponentMapping::parse_swizzle_str("0000"),
        Some(SrvComponentMapping([SrvChannel::Zero; 4]))
    );
    assert_eq!(
        SrvComponentMapping::parse_swizzle_str("1111"),
        Some(SrvComponentMapping([SrvChannel::One; 4]))
    );
    assert!(SrvComponentMapping::parse_swizzle_str("rgb").is_none());
    assert!(SrvComponentMapping::parse_swizzle_str("rgbaa").is_none());
    assert!(SrvComponentMapping::parse_swizzle_str("0x1fff").is_none());
    assert!(SrvComponentMapping::parse_swizzle_str("bogus").is_none());
}

#[test]
fn swizzle_hints_json_parsing_and_file_loading() {
    let json = r#"{
        "version": 1,
        "hints": [
            {"hash": "0x0123456789abcdef", "stage": "fragment", "group": 0, "binding": 1, "swizzle": "bgra"},
            {"hash": "0123456789abcdef", "stage": "fragment", "group": 0, "binding": 2, "component_mapping": "0x1a00"},
            {"hash": "0x0123456789abcdef", "stage": "fragment", "group": 0, "binding": 3, "component_mapping": 4388},
            {"hash": "0x0123456789abcdef", "stage": "fragment", "group": 0, "binding": 1, "swizzle": "000r"},
            {"hash": "0x00000000000000aa", "stage": "compute", "group": 0, "binding": 0, "swizzle": "rgba"},
            {"hash": "0x00000000000000bb", "stage": "compute", "group": 0, "binding": 0, "component_mapping": "0x1688"},
            {"hash": "0x00000000000000cc", "stage": "compute", "group": 0, "binding": 0, "component_mapping": 0}
        ]
    }"#;
    let hints = parse_swizzle_hints_json(json).expect("valid swizzle hints JSON");
    assert_eq!(hints.len(), 1, "identity-only hashes must be skipped cleanly");
    let slots = hints.get(&0x0123_4567_89ab_cdef).expect("hinted hash");
    assert_eq!(slots.len(), 3);
    assert_eq!(
        slots.get(&(0, 1)),
        Some(&SrvComponentMapping::from_d3d12_mapping(0x160A).unwrap())
    ); // first hint wins
    assert_eq!(
        slots.get(&(0, 2)),
        Some(&SrvComponentMapping::from_d3d12_mapping(0x1A00).unwrap())
    );
    assert_eq!(
        slots.get(&(0, 3)),
        Some(&SrvComponentMapping::from_d3d12_mapping(0x1124).unwrap())
    ); // 4388 == 0x1124

    // Reject bad version / bad hash / bad swizzle / missing swizzle
    assert!(parse_swizzle_hints_json(r#"{"version": 2, "hints": []}"#).is_err());
    assert!(
        parse_swizzle_hints_json(
            r#"{"version": 1, "hints": [{"hash": "0x1234", "group": 0, "binding": 0, "swizzle": "bgra"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_swizzle_hints_json(
            r#"{"version": 1, "hints": [{"hash": "0x0123456789abcdef", "group": 0, "binding": 0, "component_mapping": "0x1fff"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_swizzle_hints_json(
            r#"{"version": 1, "hints": [{"hash": "0x0123456789abcdef", "group": 0, "binding": 0}]}"#
        )
        .is_err()
    );

    // File loader + sanitized missing-file error
    let tmp_dir = std::env::temp_dir().join(format!(
        "playgta6_s92_swizzle_hints_{}",
        std::process::id()
    ));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let file_path = tmp_dir.join("swizzle_hints.json");
    std::fs::write(&file_path, json).expect("write swizzle hints");
    let loaded = load_swizzle_hints_file(&file_path).expect("load swizzle hints");
    assert_eq!(loaded, hints);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let missing = PathBuf::from("nonexistent_s92_swizzle_dir/swizzle_hints.json");
    assert!(load_swizzle_hints_file(&missing).is_err());
}

// ---------------------------------------------------------------------------
// 2. image_sample_lz across 2d, 2d_array, 3d, cube with BGRA / XXX1 / 000R
// ---------------------------------------------------------------------------

#[test]
fn image_sample_lz_swizzles_bgra_xxx1_000r_across_all_dimensions() {
    let bgra = SrvComponentMapping::from_d3d12_mapping(0x160A).unwrap();
    let xxx1 = SrvComponentMapping::from_d3d12_mapping(0x1A00).unwrap();
    let zzzr = SrvComponentMapping::from_d3d12_mapping(0x1124).unwrap();

    for (dim_code, expected_tex_ty) in [
        (1u8, "texture_2d<f32>"),
        (5u8, "texture_2d_array<f32>"),
        (2u8, "texture_3d<f32>"),
        (3u8, "texture_cube<f32>"),
    ] {
        let bytes = srv_to_uav_program(0x27, 0xF, dim_code, true, false, 0xF);
        let plain =
            translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(None)).expect("plain");
        assert!(plain.naga_validated);
        assert!(plain.wgsl.contains(expected_tex_ty), "WGSL:\n{}", plain.wgsl);
        let plain_mod = parse_and_validate_wgsl(&plain.wgsl);
        assert_eq!(
            stored_uav_channels(&plain_mod),
            [
                ChannelOrigin::TexChannel(0),
                ChannelOrigin::TexChannel(1),
                ChannelOrigin::TexChannel(2),
                ChannelOrigin::TexChannel(3),
            ],
            "dim {dim_code} plain WGSL:\n{}",
            plain.wgsl
        );

        // Identity mapping produces identical WGSL to None
        let ident = translate_rdna2_to_wgsl(
            &bytes,
            &compute_opts_with_swizzle(Some(SrvComponentMapping::IDENTITY)),
        )
        .expect("identity");
        assert_eq!(ident.wgsl, plain.wgsl);

        // BGRA -> [2, 1, 0, 3]
        let out_bgra = translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(Some(bgra)))
            .expect("bgra");
        assert!(out_bgra.naga_validated);
        let mod_bgra = parse_and_validate_wgsl(&out_bgra.wgsl);
        assert_eq!(
            stored_uav_channels(&mod_bgra),
            [
                ChannelOrigin::TexChannel(2),
                ChannelOrigin::TexChannel(1),
                ChannelOrigin::TexChannel(0),
                ChannelOrigin::TexChannel(3),
            ],
            "dim {dim_code} BGRA WGSL:\n{}",
            out_bgra.wgsl
        );

        // XXX1 -> [0, 0, 0, 1.0]
        let out_xxx1 = translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(Some(xxx1)))
            .expect("xxx1");
        assert!(out_xxx1.naga_validated);
        let mod_xxx1 = parse_and_validate_wgsl(&out_xxx1.wgsl);
        assert_eq!(
            stored_uav_channels(&mod_xxx1),
            [
                ChannelOrigin::TexChannel(0),
                ChannelOrigin::TexChannel(0),
                ChannelOrigin::TexChannel(0),
                ChannelOrigin::F32Lit(1.0),
            ],
            "dim {dim_code} XXX1 WGSL:\n{}",
            out_xxx1.wgsl
        );

        // 000R -> [0.0, 0.0, 0.0, 0]
        let out_zzzr = translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(Some(zzzr)))
            .expect("000r");
        assert!(out_zzzr.naga_validated);
        let mod_zzzr = parse_and_validate_wgsl(&out_zzzr.wgsl);
        assert_eq!(
            stored_uav_channels(&mod_zzzr),
            [
                ChannelOrigin::F32Lit(0.0),
                ChannelOrigin::F32Lit(0.0),
                ChannelOrigin::F32Lit(0.0),
                ChannelOrigin::TexChannel(0),
            ],
            "dim {dim_code} 000R WGSL:\n{}",
            out_zzzr.wgsl
        );
    }
}

// ---------------------------------------------------------------------------
// 3. image_load on f32, u32, i32 (native integer swizzle before bitcast!)
// ---------------------------------------------------------------------------

#[test]
fn image_load_swizzles_f32_u32_and_i32_before_bitcast() {
    let bytes = srv_to_uav_program(0x00, 0xF, 1, false, false, 0xF);
    let bgra = SrvComponentMapping::from_d3d12_mapping(0x160A).unwrap();
    let xxx1 = SrvComponentMapping::from_d3d12_mapping(0x1A00).unwrap();

    // f32 load with BGRA & XXX1
    let f32_bgra =
        translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(Some(bgra))).expect("f32 bgra");
    assert!(f32_bgra.naga_validated);
    let f32_bgra_mod = parse_and_validate_wgsl(&f32_bgra.wgsl);
    assert_eq!(
        stored_uav_channels(&f32_bgra_mod),
        [
            ChannelOrigin::TexChannel(2),
            ChannelOrigin::TexChannel(1),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(3),
        ],
        "f32 BGRA WGSL:\n{}",
        f32_bgra.wgsl
    );

    // u32 load with XXX1 -> MUST use 1u BEFORE bitcast<vec4<f32>> (never float 1.0!)
    let mut u32_opts = compute_opts_with_swizzle(Some(xxx1));
    u32_opts
        .tex_component_types
        .insert((4, 0x40), MrtOutputType::Uint);
    u32_opts
        .storage_tex_formats
        .insert((4, 0x00), StorageFormat::Rgba32Uint);
    let u32_out = translate_rdna2_to_wgsl(&bytes, &u32_opts).expect("u32 xxx1");
    assert!(u32_out.naga_validated);
    let u32_mod = parse_and_validate_wgsl(&u32_out.wgsl);
    assert!(u32_out.wgsl.contains("texture_2d<u32>"), "WGSL:\n{}", u32_out.wgsl);
    assert!(u32_out.wgsl.contains("1u"), "must use integer 1u before bitcast:\n{}", u32_out.wgsl);
    assert_eq!(
        stored_uav_channels(&u32_mod),
        [
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::U32Bits(1),
        ],
        "u32 XXX1 WGSL:\n{}",
        u32_out.wgsl
    );

    // i32 load with XXX1 -> MUST use 1i BEFORE bitcast<vec4<f32>> (never float 1.0!)
    let mut i32_opts = compute_opts_with_swizzle(Some(xxx1));
    i32_opts
        .tex_component_types
        .insert((4, 0x40), MrtOutputType::Sint);
    i32_opts
        .storage_tex_formats
        .insert((4, 0x00), StorageFormat::Rgba32Sint);
    let i32_out = translate_rdna2_to_wgsl(&bytes, &i32_opts).expect("i32 xxx1");
    assert!(i32_out.naga_validated);
    let i32_mod = parse_and_validate_wgsl(&i32_out.wgsl);
    assert!(i32_out.wgsl.contains("texture_2d<i32>"), "WGSL:\n{}", i32_out.wgsl);
    assert!(i32_out.wgsl.contains("1i"), "must use integer 1i before bitcast:\n{}", i32_out.wgsl);
    assert_eq!(
        stored_uav_channels(&i32_mod),
        [
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::I32Bits(1),
        ],
        "i32 XXX1 WGSL:\n{}",
        i32_out.wgsl
    );
}

// ---------------------------------------------------------------------------
// 4. image_gather4_lz (float 2D, constant 0/1, integer gather4, 3D gather fallback)
// ---------------------------------------------------------------------------

#[test]
fn image_gather4_lz_remaps_component_handles_constants_integer_and_3d_fallback() {
    let bgra = SrvComponentMapping::from_d3d12_mapping(0x160A).unwrap();
    let xxx1 = SrvComponentMapping::from_d3d12_mapping(0x1A00).unwrap();
    let zzzr = SrvComponentMapping::from_d3d12_mapping(0x1124).unwrap();

    // 2D gather red (dmask=0x1) with BGRA -> gather component remapped 0 -> 2 (SwizzleComponent::Z)
    let g_red = srv_to_uav_program(0x47, 0x1, 1, true, false, 0xF);
    let out_bgra =
        translate_rdna2_to_wgsl(&g_red, &compute_opts_with_swizzle(Some(bgra))).expect("gather bgra");
    assert!(out_bgra.naga_validated);
    let mod_bgra = parse_and_validate_wgsl(&out_bgra.wgsl);
    let gather_comps: Vec<SwizzleComponent> = mod_bgra.entry_points[0]
        .function
        .expressions
        .iter()
        .filter_map(|(_, e)| match e {
            Expression::ImageSample { gather: Some(c), .. } => Some(*c),
            _ => None,
        })
        .collect();
    assert_eq!(gather_comps, vec![SwizzleComponent::Z], "WGSL:\n{}", out_bgra.wgsl);

    // 2D gather alpha (dmask=0x8) with XXX1 -> constant 1.0 (no textureGather!)
    let g_alpha = srv_to_uav_program(0x47, 0x8, 1, true, false, 0xF);
    let out_xxx1 = translate_rdna2_to_wgsl(&g_alpha, &compute_opts_with_swizzle(Some(xxx1)))
        .expect("gather xxx1");
    assert!(out_xxx1.naga_validated);
    let mod_xxx1 = parse_and_validate_wgsl(&out_xxx1.wgsl);
    assert!(!out_xxx1.wgsl.contains("textureGather"), "WGSL:\n{}", out_xxx1.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_xxx1),
        [ChannelOrigin::F32Lit(1.0); 4],
        "WGSL:\n{}",
        out_xxx1.wgsl
    );

    // 2D gather red (dmask=0x1) with 000R -> constant 0.0 (no textureGather!)
    let out_zzzr = translate_rdna2_to_wgsl(&g_red, &compute_opts_with_swizzle(Some(zzzr)))
        .expect("gather 000r");
    assert!(out_zzzr.naga_validated);
    let mod_zzzr = parse_and_validate_wgsl(&out_zzzr.wgsl);
    assert!(!out_zzzr.wgsl.contains("textureGather"), "WGSL:\n{}", out_zzzr.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_zzzr),
        [ChannelOrigin::F32Lit(0.0); 4],
        "WGSL:\n{}",
        out_zzzr.wgsl
    );

    // Integer gather4 (u32): BGRA gathers channel 2 across 4 loads; XXX1 on dmask=0x8 emits 1u bits (0 loads)
    let mut u32_bgra = compute_opts_with_swizzle(Some(bgra));
    u32_bgra.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
    u32_bgra.storage_tex_formats.insert((4, 0x00), StorageFormat::Rgba32Uint);
    let out_u32_bgra = translate_rdna2_to_wgsl(&g_red, &u32_bgra).expect("u32 gather bgra");
    assert!(out_u32_bgra.naga_validated);
    let _ = parse_and_validate_wgsl(&out_u32_bgra.wgsl);
    assert_eq!(out_u32_bgra.wgsl.matches("textureLoad(").count(), 4, "WGSL:\n{}", out_u32_bgra.wgsl);
    assert!(
        out_u32_bgra.wgsl.contains(".z"),
        "u32 gather BGRA must extract .z:\n{}",
        out_u32_bgra.wgsl
    );

    let mut u32_xxx1 = compute_opts_with_swizzle(Some(xxx1));
    u32_xxx1.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
    u32_xxx1.storage_tex_formats.insert((4, 0x00), StorageFormat::Rgba32Uint);
    let out_u32_xxx1 = translate_rdna2_to_wgsl(&g_alpha, &u32_xxx1).expect("u32 gather xxx1");
    assert!(out_u32_xxx1.naga_validated);
    let mod_u32_xxx1 = parse_and_validate_wgsl(&out_u32_xxx1.wgsl);
    assert_eq!(out_u32_xxx1.wgsl.matches("textureLoad(").count(), 0, "WGSL:\n{}", out_u32_xxx1.wgsl);
    assert!(out_u32_xxx1.wgsl.contains("1u"), "must emit 1u integer bits:\n{}", out_u32_xxx1.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_u32_xxx1),
        [ChannelOrigin::U32Bits(1); 4],
        "u32 gather XXX1 WGSL:\n{}",
        out_u32_xxx1.wgsl
    );

    // Pure-constant integer load swizzle ("0001") must also validate and emit exact 0 / 1u bits
    let load_bytes = srv_to_uav_program(0x00, 0xF, 1, false, false, 0xF);
    let mut u32_const = compute_opts_with_swizzle(SrvComponentMapping::parse_swizzle_str("0001"));
    u32_const.tex_component_types.insert((4, 0x40), MrtOutputType::Uint);
    u32_const.storage_tex_formats.insert((4, 0x00), StorageFormat::Rgba32Uint);
    let out_u32_const = translate_rdna2_to_wgsl(&load_bytes, &u32_const).expect("u32 load 0001");
    assert!(out_u32_const.naga_validated);
    let mod_u32_const = parse_and_validate_wgsl(&out_u32_const.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_u32_const),
        [
            ChannelOrigin::U32Bits(0),
            ChannelOrigin::U32Bits(0),
            ChannelOrigin::U32Bits(0),
            ChannelOrigin::U32Bits(1),
        ],
        "u32 load 0001 WGSL:\n{}",
        out_u32_const.wgsl
    );

    // 3D gather4 fallback (dim=2): BGRA extracts .z, XXX1 on dmask=0x8 emits const 1.0
    let g3d_red = srv_to_uav_program(0x47, 0x1, 2, true, false, 0xF);
    let out_3d_bgra = translate_rdna2_to_wgsl(&g3d_red, &compute_opts_with_swizzle(Some(bgra)))
        .expect("3d gather bgra");
    assert!(out_3d_bgra.naga_validated);
    let mod_3d_bgra = parse_and_validate_wgsl(&out_3d_bgra.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_3d_bgra),
        [ChannelOrigin::TexChannel(2); 4],
        "3D gather BGRA WGSL:\n{}",
        out_3d_bgra.wgsl
    );

    let g3d_alpha = srv_to_uav_program(0x47, 0x8, 2, true, false, 0xF);
    let out_3d_xxx1 = translate_rdna2_to_wgsl(&g3d_alpha, &compute_opts_with_swizzle(Some(xxx1)))
        .expect("3d gather xxx1");
    assert!(out_3d_xxx1.naga_validated);
    let mod_3d_xxx1 = parse_and_validate_wgsl(&out_3d_xxx1.wgsl);
    assert!(!out_3d_xxx1.wgsl.contains("textureSample"), "WGSL:\n{}", out_3d_xxx1.wgsl);
    assert_eq!(
        stored_uav_channels(&mod_3d_xxx1),
        [ChannelOrigin::F32Lit(1.0); 4],
        "3D gather XXX1 WGSL:\n{}",
        out_3d_xxx1.wgsl
    );
}

// ---------------------------------------------------------------------------
// 5. Hardware depth compare NOT swizzled + dual-use shadow load with XXX1
// ---------------------------------------------------------------------------

#[test]
fn hardware_depth_compare_never_swizzled_and_dual_use_load_honors_xxx1() {
    let zzzr = SrvComponentMapping::from_d3d12_mapping(0x1124).unwrap();
    let xxx1 = SrvComponentMapping::from_d3d12_mapping(0x1A00).unwrap();

    // Pure image_sample_c_lz (op=0x2F): hardware textureSampleCompareLevel must NOT be swizzled
    let samp_c = srv_to_uav_program(0x2F, 0xF, 1, true, false, 0xF);
    let plain_sc = translate_rdna2_to_wgsl(&samp_c, &compute_opts_with_swizzle(None)).unwrap();
    let swiz_sc = translate_rdna2_to_wgsl(&samp_c, &compute_opts_with_swizzle(Some(zzzr))).unwrap();
    assert!(swiz_sc.naga_validated);
    let _ = parse_and_validate_wgsl(&swiz_sc.wgsl);
    assert!(swiz_sc.wgsl.contains("textureSampleCompareLevel"), "WGSL:\n{}", swiz_sc.wgsl);
    assert_eq!(swiz_sc.wgsl, plain_sc.wgsl, "hardware depth sample_c must not be swizzled");

    // Pure image_gather4_c_lz (op=0x4F): hardware textureGatherCompare must NOT be swizzled
    let gath_c = srv_to_uav_program(0x4F, 0x1, 1, true, false, 0xF);
    let plain_gc = translate_rdna2_to_wgsl(&gath_c, &compute_opts_with_swizzle(None)).unwrap();
    let swiz_gc = translate_rdna2_to_wgsl(&gath_c, &compute_opts_with_swizzle(Some(zzzr))).unwrap();
    assert!(swiz_gc.naga_validated);
    let _ = parse_and_validate_wgsl(&swiz_gc.wgsl);
    assert!(swiz_gc.wgsl.contains("textureGatherCompare"), "WGSL:\n{}", swiz_gc.wgsl);
    assert_eq!(swiz_gc.wgsl, plain_gc.wgsl, "hardware depth gather4_c must not be swizzled");

    // Dual-use shadow texture: image_sample_c_lz + image_load on same SRV (4, 0x40), storing load result.
    let mut words = vec![enc_sop1(0x03, 20, 4), enc_sop1(0x03, 21, 0x80)];
    words.extend_from_slice(&enc_smem(0x03, 40, 10, 0x7D, 0x40, false, false)); // SRV T#
    words.extend_from_slice(&enc_smem(0x02, 48, 10, 0x7D, 0x80, false, false)); // S#
    words.extend_from_slice(&enc_smem(0x03, 32, 10, 0x7D, 0x00, false, false)); // UAV T#
    words.extend_from_slice(&enc_mimg_ex(0x2F, 0x1, 1, 0, 12, 10, 12, false)); // image_sample_c_lz -> v12
    words.extend_from_slice(&enc_mimg_ex(0x00, 0xF, 1, 0, 8, 10, 0, false)); // image_load -> v[8:11]
    words.extend_from_slice(&enc_mimg_ex(0x08, 0xF, 1, 0, 8, 8, 0, false)); // image_store v[8:11]
    words.push(enc_sopp(0x01, 0));
    let dual_bytes = words_to_bytes(&words);

    let dual_xxx1 = translate_rdna2_to_wgsl(&dual_bytes, &compute_opts_with_swizzle(Some(xxx1)))
        .expect("dual-use shadow load XXX1");
    assert!(dual_xxx1.naga_validated);
    let dual_mod = parse_and_validate_wgsl(&dual_xxx1.wgsl);
    assert!(dual_xxx1.wgsl.contains("textureSampleCompareLevel"), "WGSL:\n{}", dual_xxx1.wgsl);
    assert!(dual_xxx1.wgsl.contains("textureLoad("), "WGSL:\n{}", dual_xxx1.wgsl);
    assert_eq!(
        stored_uav_channels(&dual_mod),
        [
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::F32Lit(1.0),
        ],
        "dual-use load XXX1 WGSL:\n{}",
        dual_xxx1.wgsl
    );
}

// ---------------------------------------------------------------------------
// 6. d16 + partial dmask & 2-pass pack_rdna2_blobs with all 3 hint kinds
// ---------------------------------------------------------------------------

#[test]
fn d16_partial_dmask_swizzle_packs_remapped_channels() {
    let bgra = SrvComponentMapping::from_d3d12_mapping(0x160A).unwrap();
    // dmask = 0x5 (R + B), d16 = true -> packs (ch0, ch2) into v8 via pack2x16float
    let bytes = srv_to_uav_program(0x27, 0x5, 1, true, true, 0x1);
    let out = translate_rdna2_to_wgsl(&bytes, &compute_opts_with_swizzle(Some(bgra)))
        .expect("d16 partial dmask BGRA");
    assert!(out.naga_validated);
    let module = parse_and_validate_wgsl(&out.wgsl);
    assert!(out.wgsl.contains("pack2x16float("), "WGSL:\n{}", out.wgsl);

    let func = &module.entry_points[0].function;
    let (stores, call_arg0) = collect_local_last_stores(func);
    let pack_arg = func
        .expressions
        .iter()
        .find_map(|(_, e)| match e {
            Expression::Math { fun: MathFunction::Pack2x16float, arg, .. } => Some(*arg),
            _ => None,
        })
        .expect("must contain pack2x16float");
    // Under BGRA: ch0 = physical Z (2), ch2 = physical X (0)
    assert_eq!(
        trace_vec_component_origin(&module, func, &stores, &call_arg0, pack_arg, 0, 0),
        ChannelOrigin::TexChannel(2),
        "d16 BGRA lo channel must be physical B (2):\n{}",
        out.wgsl
    );
    assert_eq!(
        trace_vec_component_origin(&module, func, &stores, &call_arg0, pack_arg, 1, 0),
        ChannelOrigin::TexChannel(0),
        "d16 BGRA hi channel must be physical R (0):\n{}",
        out.wgsl
    );
}

#[test]
fn two_pass_pack_rdna2_blobs_combines_sample_storage_and_swizzle_hints() {
    let bytes = srv_to_uav_program(0x00, 0xF, 1, false, false, 0xF);
    let hash = fnv1a_64(&bytes);
    let blob = Rdna2BlobInput::new(format!("cs_{hash:016x}.rdna2"), bytes)
        .with_stage(Rdna2StageOverride::Compute);

    // Pass 1: discover (group, binding) of SRV and UAV.
    let plain = pack_rdna2_blobs(&[blob.clone()], &Rdna2PackOptions::default())
        .expect("pass 1 pack");
    let srv = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "texture_2d")
        .expect("SRV binding");
    let uav = plain.summary.entries[0]
        .bindings
        .iter()
        .find(|b| b.kind == "storage-texture")
        .expect("UAV binding");

    // Pass 2: combine ALL 3 hint kinds (sample_type + storage_format + swizzle).
    let mut sample_type_hints = SampleTypeHints::default();
    sample_type_hints.insert(hash, srv.group, srv.binding, MrtOutputType::Uint);

    let mut storage_format_hints = StorageFormatHints::default();
    storage_format_hints.insert(hash, uav.group, uav.binding, StorageFormat::Rgba32Uint);

    let swizzle_json = format!(
        r#"{{"version": 1, "hints": [{{"hash": "0x{hash:016x}", "stage": "compute", "group": {}, "binding": {}, "swizzle": "xxx1"}}]}}"#,
        srv.group, srv.binding
    );
    let swizzle_hints = parse_swizzle_hints_json(&swizzle_json).expect("valid swizzle hints");

    let packed = pack_rdna2_blobs(
        &[blob],
        &Rdna2PackOptions {
            sample_type_hints,
            storage_format_hints,
            swizzle_hints,
            ..Rdna2PackOptions::default()
        },
    )
    .expect("pass 2 combined hints pack");

    let wgsl = &packed.entries[0].wgsl;
    let module = parse_and_validate_wgsl(wgsl);
    assert!(wgsl.contains("texture_2d<u32>"), "WGSL:\n{wgsl}");
    assert!(
        wgsl.contains("texture_storage_2d<rgba32uint,write>")
            || wgsl.contains("texture_storage_2d<rgba32uint, write>"),
        "WGSL:\n{wgsl}"
    );
    assert!(wgsl.contains("1u"), "integer XXX1 swizzle must use 1u:\n{wgsl}");
    assert_eq!(
        stored_uav_channels(&module),
        [
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::TexChannel(0),
            ChannelOrigin::U32Bits(1),
        ],
        "combined 3-hint WGSL:\n{wgsl}"
    );
}
