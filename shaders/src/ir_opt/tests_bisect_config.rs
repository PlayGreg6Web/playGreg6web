//! Unit tests for #3378:
//! - `--no-ir-opt`, `--ir-opt-disable=<comma-list>`, and `--no-wgsl-minify` bisect configuration.
//! - `oneshot_loop_opt` refusing to treat `Statement::Kill` (`discard;`) as a loop exit.
//! - `ro_pack.direct` not clobbered by `binding_pack_ro_hoist` / `binding_pack_ro_opt`.
//! - Pre-validation WGSL minification and release-mode Naga WGSL round-trip validation.

use super::oneshot_loop_opt::is_one_shot_loop;
use super::{
    IrOptConfig, KNOWN_IR_OPT_PASSES, ShaderBisectOptions, optimize_module_with_config,
};
use crate::rdna2_to_wgsl::{Rdna2TranslateOptions, translate_rdna2_to_wgsl};
use naga::{Block, Span, Statement, SwitchCase, SwitchValue};

#[test]
fn parse_ir_opt_disable_list_validates_known_passes() {
    let parsed = IrOptConfig::parse_disable_list(" oneshot_loop , CSE, licm ")
        .expect("valid comma-separated passes must parse");
    assert!(parsed.contains("oneshot_loop"));
    assert!(parsed.contains("cse"));
    assert!(parsed.contains("licm"));
    assert_eq!(parsed.len(), 3);

    let cfg = IrOptConfig {
        disable_all: false,
        disabled_passes: parsed,
    };
    assert!(!cfg.is_enabled("oneshot_loop"));
    assert!(!cfg.is_enabled("cse"));
    assert!(cfg.is_enabled("dead_branch"));

    assert!(IrOptConfig::parse_disable_list("").is_err());
    assert!(IrOptConfig::parse_disable_list(" , ").is_err());
    let err = IrOptConfig::parse_disable_list("oneshot_loop,not_a_real_pass").unwrap_err();
    assert!(err.contains("not_a_real_pass"), "err={err}");
    assert!(KNOWN_IR_OPT_PASSES.contains(&"oneshot_loop"));
}

#[test]
fn ir_opt_disable_accepts_module_names_and_ro_pack_passes() {
    // ROADMAP S4 example: pass names as the source modules spell them.
    let parsed = IrOptConfig::parse_disable_list("oneshot_loop_opt,ro_hoist").unwrap();
    assert_eq!(parsed.into_iter().collect::<Vec<_>>(), ["oneshot_loop", "ro_hoist"]);
    let parsed =
        IrOptConfig::parse_disable_list("binding_pack_ro_opt,bounds_guard_opt,ro_opt").unwrap();
    assert_eq!(parsed.into_iter().collect::<Vec<_>>(), ["bounds_guard", "ro_opt"]);
    for name in KNOWN_IR_OPT_PASSES {
        assert_eq!(super::canonical_ir_opt_pass_name(name), Some(*name));
    }
    assert!(IrOptConfig::parse_disable_list("ro").is_err());
    assert!(IrOptConfig::parse_disable_list("binding_pack_opt").is_err());
}

#[test]
fn cli_bisect_flags_parse_all_forms() {
    let args: Vec<String> = [
        "--no-ir-opt",
        "--ir-opt-disable=cse,licm",
        "--ir-opt-disable",
        "oneshot_loop",
        "--no-wgsl-minify",
        "--other",
    ]
    .into_iter()
    .map(String::from)
    .collect();

    let mut bisect = ShaderBisectOptions::default();
    let mut unknown = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if !bisect.try_parse_cli_arg(&args, &mut i).unwrap() {
            unknown.push(args[i].clone());
        }
        i += 1;
    }
    assert!(bisect.ir_opt.disable_all);
    assert!(bisect.no_wgsl_minify);
    assert!(bisect.ir_opt.disabled_passes.contains("cse"));
    assert!(bisect.ir_opt.disabled_passes.contains("licm"));
    assert!(bisect.ir_opt.disabled_passes.contains("oneshot_loop"));
    assert_eq!(unknown, vec!["--other"]);

    let missing_val = vec!["--ir-opt-disable".to_string()];
    let mut idx = 0;
    assert!(ShaderBisectOptions::default().try_parse_cli_arg(&missing_val, &mut idx).is_err());
}

#[test]
fn oneshot_loop_does_not_treat_kill_discard_as_loop_exit() {
    // Direct `discard;` inside a loop body without `break`/`return`: helper lanes continue
    // executing to the back-edge, so this is NOT a one-shot loop (#3378).
    let mut body = Block::new();
    body.push(Statement::Kill, Span::UNDEFINED);
    assert!(!is_one_shot_loop(&body, &Block::new(), None));

    // Switch arm with `discard;` must also NOT count as exiting the enclosing loop.
    let mut exprs = naga::Arena::new();
    let selector = exprs.append(naga::Expression::Literal(naga::Literal::U32(0)), Span::UNDEFINED);
    let mut case_body = Block::new();
    case_body.push(Statement::Kill, Span::UNDEFINED);
    let mut sw_body = Block::new();
    sw_body.push(
        Statement::Switch {
            selector,
            cases: vec![SwitchCase {
                value: SwitchValue::Default,
                body: case_body,
                fall_through: false,
            }],
        },
        Span::UNDEFINED,
    );
    assert!(!is_one_shot_loop(&sw_body, &Block::new(), None));
}

#[test]
fn disable_all_and_selective_ir_opt_config_behave_as_requested() {
    let src = r#"
@fragment fn fs_main(@location(0) x: f32) -> @location(0) vec4<f32> {
    var acc: u32 = 1u + 2u;
    loop {
        if (x < 0.0) {
            discard;
        }
        acc = acc + 1u;
        break;
    }
    return vec4<f32>(f32(acc), 0.0, 0.0, 1.0);
}
"#;
    let mut m_off = naga::front::wgsl::parse_str(src).expect("parse wgsl");
    let stats_off = optimize_module_with_config(
        &mut m_off,
        &IrOptConfig {
            disable_all: true,
            disabled_passes: Default::default(),
        },
    );
    assert!(stats_off.is_zero(), "disable_all must skip IR opt passes");

    let mut m_no_oneshot = naga::front::wgsl::parse_str(src).expect("parse wgsl");
    let mut disabled = std::collections::BTreeSet::new();
    disabled.insert("oneshot_loop".to_string());
    disabled.insert("dead_branch".to_string());
    let _ = optimize_module_with_config(
        &mut m_no_oneshot,
        &IrOptConfig {
            disable_all: false,
            disabled_passes: disabled,
        },
    );
    let has_loop = m_no_oneshot.entry_points[0]
        .function
        .body
        .iter()
        .any(|s| matches!(s, Statement::Loop { .. }));
    assert!(has_loop, "disabling oneshot_loop+dead_branch must keep loop intact");
}

#[test]
fn no_wgsl_minify_and_no_ir_opt_roundtrip_validate() {
    // Minimal compute shader: s_endpgm
    let bytes: Vec<u8> = [0xBF81_0000u32]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();

    let mut opts_min = Rdna2TranslateOptions::default();
    opts_min.tint_robust_indexing = true;
    let out_min = translate_rdna2_to_wgsl(&bytes, &opts_min).expect("minified must validate");
    assert!(out_min.naga_validated);

    let mut opts_no_min = opts_min.clone();
    opts_no_min.bisect.no_wgsl_minify = true;
    opts_no_min.bisect.ir_opt.disable_all = true;
    let out_no_min =
        translate_rdna2_to_wgsl(&bytes, &opts_no_min).expect("unminified+no-ir-opt must validate");
    assert!(out_no_min.naga_validated);
    assert!(
        out_no_min.wgsl.len() >= out_min.wgsl.len(),
        "unminified WGSL should not be shorter than minified WGSL"
    );
}

#[test]
fn ro_hoist_skips_module_with_ro_pack_direct_bindings() {
    let wgsl = r#"
@group(3) @binding(29) var<storage, read> pg6_ro_pack: array<u32>;
@group(3) @binding(40) var<storage, read> pg6_ro_direct_0: array<u32>;
@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;

fn pg6_ro_pack_len(slot: u32) -> u32 {
    return pg6_ro_pack[slot * 2u + 1u] & 0x7fffffffu;
}

fn pg6_ro_pack_u32(slot: u32, idx: u32) -> u32 {
    let base = pg6_ro_pack[slot * 2u];
    let len_raw = pg6_ro_pack[slot * 2u + 1u];
    let len = len_raw & 0x7fffffffu;
    if (idx >= len) {
        return 0u;
    }
    if ((len_raw & 0x80000000u) != 0u) {
        return pg6_ro_direct_0[(base & 0xffu) + idx];
    }
    return pg6_ro_pack[base + idx];
}

@compute @workgroup_size(1, 1, 1)
fn main() {
    let a = pg6_ro_pack_u32(0u, 0u);
    let b = pg6_ro_pack_u32(0u, 0u);
    let n = pg6_ro_pack_len(0u);
    out_buf[0] = a + b + n;
}
"#;
    let mut module = naga::front::wgsl::parse_str(wgsl).expect("valid WGSL");
    let stats =
        crate::binding_pack_ro_hoist::hoist_ro_pack_directory_and_dedup_const_reads(&mut module);
    assert_eq!(
        stats,
        crate::binding_pack_ro_hoist::RoHoistStats::default(),
        "ro_hoist must be a complete no-op when pg6_ro_direct_* alternates are present"
    );
    assert!(
        module
            .functions
            .iter()
            .all(|(_, f)| f.name.as_deref() != Some(crate::binding_pack_ro_hoist::RO_PACK_FN_U32_PRE)),
        "pg6_ro_pack_u32_pre must not be synthesized for ro_pack.direct shaders"
    );
    assert!(
        module
            .functions
            .iter()
            .any(|(_, f)| f.name.as_deref() == Some("pg6_ro_pack_u32")),
        "original direct-aware pg6_ro_pack_u32 helper must remain intact"
    );
}
