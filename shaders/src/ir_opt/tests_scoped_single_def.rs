//! Tests for scoped single-def `var` -> `let` promotion (`scoped_single_def`, `#2419`).
//!
//! Each case parses synthetic WGSL, runs the pass on the entry point, checks which locals survive,
//! then validates lexical scopes, the full Naga validator, and a WGSL emit/re-parse round trip.

use naga::Module;
use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::scoped_single_def::promote_scoped_single_def_locals;
use super::validate_module_expression_scopes;

fn validate_and_emit(module: &Module) -> String {
    validate_module_expression_scopes(module).expect("lexical scope dominance must hold");
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}"));
    let wgsl =
        naga::back::wgsl::write_string(module, &info, WriterFlags::empty()).expect("WGSL emit");
    let reparsed = naga::front::wgsl::parse_str(&wgsl)
        .unwrap_or_else(|e| panic!("re-parse failed:\n{}\n{wgsl}", e.emit_to_string(&wgsl)));
    Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&reparsed)
        .unwrap_or_else(|e| panic!("re-validation failed: {e:?}\n{wgsl}"));
    wgsl
}

/// Runs the pass on the single entry point; returns (loads replaced, surviving local names, WGSL).
fn run(src: &str) -> (usize, Vec<String>, String) {
    let mut module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("parse failed:\n{}", e.emit_to_string(src)));
    validate_and_emit(&module);
    let promoted = promote_scoped_single_def_locals(&mut module.entry_points[0].function);
    let wgsl = validate_and_emit(&module);
    let names = module.entry_points[0]
        .function
        .local_variables
        .iter()
        .map(|(_, lv)| lv.name.clone().unwrap_or_default())
        .collect();
    (promoted, names, wgsl)
}

const HEADER: &str = "@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;\n\
    @compute @workgroup_size(1)\nfn main(@builtin(local_invocation_index) i: u32) {\n";

fn compute(body: &str) -> String {
    format!("{HEADER}{body}}}\n")
}

#[test]
fn store_in_branch_with_uses_later_in_that_branch_becomes_let() {
    // The zero init is dead, the value is read after an intervening write to the same buffer and
    // in a nested scope.
    let (promoted, locals, wgsl) = run(&compute(
        "    var x: u32 = 0u;
    if (i > 1u) {
        x = buf[i & 3u] * 3u;
        buf[i & 3u] = 7u;
        if (i > 2u) { buf[1] = x; }
        buf[2] = x + 1u;
    }
",
    ));
    assert_eq!(promoted, 2);
    assert!(locals.is_empty(), "{locals:?}");
    let expected = "    if (i > 1u) {
        let _e9 = buf[(i & 3u)];
        let _e11 = (_e9 * 3u);
        buf[(i & 3u)] = 7u;
        if (i > 2u) {
            buf[1] = _e11;
        }
        buf[2] = (_e11 + 1u);
        return;
    } else {
        return;
    }
}
";
    assert!(wgsl.ends_with(expected), "{wgsl}");
}

#[test]
fn use_after_the_branch_keeps_var() {
    let (promoted, locals, _) = run(&compute(
        "    var x: u32;
    if (i > 1u) { x = i * 3u; }
    buf[0] = x;
",
    ));
    assert_eq!((promoted, locals), (0, vec!["x".to_string()]));
}

#[test]
fn store_in_loop_with_use_after_the_loop_keeps_var() {
    let (promoted, locals, _) = run(&compute(
        "    var x: u32;
    loop {
        x = buf[1];
        if (x > i) { break; }
    }
    buf[0] = x;
",
    ));
    assert_eq!((promoted, locals), (0, vec!["x".to_string()]));
}

#[test]
fn use_in_loop_continuing_or_before_the_store_keeps_var() {
    // `continuing` is outside the body block; a load before the store reads the last iteration.
    for body in [
        "    var x: u32;
    loop {
        x = buf[1];
        if (i > 2u) { break; }
        continuing { buf[0] = x; break if x > i; }
    }
",
        "    var x: u32;
    loop {
        buf[0] = x;
        x = buf[1];
        if (x > i) { break; }
    }
",
    ] {
        let (promoted, locals, _) = run(&compute(body));
        assert_eq!((promoted, locals), (0, vec!["x".to_string()]), "{body}");
    }
}

#[test]
fn second_store_or_partial_store_keeps_var() {
    for body in [
        "    var x: u32 = 1u;
    if (i > 1u) { x = 2u; buf[0] = x; x = 3u; buf[1] = x; }
",
        "    var x: vec2<u32>;
    if (i > 1u) { x = vec2<u32>(i, i); x.y = 4u; buf[0] = x.x + x.y; }
",
    ] {
        let (promoted, locals, _) = run(&compute(body));
        assert_eq!((promoted, locals), (0, vec!["x".to_string()]), "{body}");
    }
}

#[test]
fn store_in_loop_body_used_later_in_the_same_iteration_becomes_let() {
    let (promoted, locals, wgsl) = run(&compute(
        "    var x: u32;
    var n: u32 = 0u;
    loop {
        if (n >= i) { break; }
        x = buf[n & 3u];
        loop {
            if (x > 4u) { break; }
            buf[0] = x;
            break;
        }
        continuing { n = n + 1u; }
    }
",
    ));
    assert_eq!(promoted, 2);
    assert_eq!(locals, vec!["n".to_string()]);
    assert!(!wgsl.contains("var x"), "{wgsl}");
}

#[test]
fn store_in_switch_case_does_not_reach_the_next_case() {
    let (promoted, locals, _) = run(&compute(
        "    var x: u32;
    switch i {
        case 0u: { x = 5u; buf[0] = x; }
        default: { buf[1] = x; }
    }
",
    ));
    assert_eq!((promoted, locals), (0, vec!["x".to_string()]));
}

#[test]
fn texture_sample_value_is_promoted_into_a_nested_scope() {
    let src = "@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
@fragment
fn main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    var c: vec4<f32>;
    var o: vec4<f32>;
    o = vec4<f32>(0.0);
    c = textureSample(t, s, uv);
    let cv = c;
    if (cv.x > 0.5) { o = c * 2.0; }
    return o + c;
}
";
    let (promoted, locals, wgsl) = run(src);
    assert_eq!(promoted, 3);
    assert_eq!(locals, vec!["o".to_string()]);
    assert!(
        wgsl.contains("let _e") && wgsl.contains("textureSample("),
        "{wgsl}"
    );
}

#[test]
fn nested_store_is_not_promoted_across_a_barrier_in_its_block() {
    let src = "var<workgroup> lds: array<u32, 64>;
@group(0) @binding(0) var<storage, read_write> buf: array<u32, 4>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) i: u32) {
    var x: u32;
    if (buf[0] != 0u) {
        x = buf[1] + i;
        lds[i & 63u] = x;
        workgroupBarrier();
        buf[2] = lds[(i + 1u) & 63u] + x;
    }
}
";
    let (promoted, locals, _) = run(src);
    assert_eq!((promoted, locals), (0, vec!["x".to_string()]));
}
