//! Tests for branch-assigned `var` -> `select` lifting (`branch_select`, `#2419`).
//!
//! Each case parses synthetic WGSL whose `If` arms also write a buffer (so the store-only /
//! tiny-arm if-conversions cannot take them), runs the full optimizer, checks whether `x`
//! survives as a `var`, then validates lexical scopes, the Naga validator and a WGSL round trip.

use naga::Module;
use naga::back::wgsl::WriterFlags;
use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::{optimize_module, validate_module_expression_scopes};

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

/// Optimizes the module; returns (surviving local names of the entry point, WGSL).
fn run(body: &str) -> (Vec<String>, String) {
    let src = format!(
        "@group(0) @binding(0) var<storage, read_write> buf: array<u32, 8>;\n\
         fn helper(v: u32) -> u32 {{ buf[7] = v; return v * 5u; }}\n\
         @compute @workgroup_size(1)\n\
         fn main(@builtin(local_invocation_index) i: u32) {{\n{body}}}\n"
    );
    let mut module = naga::front::wgsl::parse_str(&src)
        .unwrap_or_else(|e| panic!("parse failed:\n{}", e.emit_to_string(&src)));
    validate_and_emit(&module);
    optimize_module(&mut module);
    let wgsl = validate_and_emit(&module);
    let names = module.entry_points[0]
        .function
        .local_variables
        .iter()
        .map(|(_, lv)| lv.name.clone().unwrap_or_default())
        .collect();
    (names, wgsl)
}

fn has_x(locals: &[String]) -> bool {
    locals.iter().any(|n| n == "x")
}

#[test]
fn two_armed_precomputed_values_become_select_let() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0] * 3u;
    let b = buf[1] + i;
    if (i > 1u) {
        buf[2] = 5u;
        x = a;
    } else {
        buf[3] = 6u;
        x = b;
    }
    buf[4] = x;
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
    assert!(wgsl.contains("select("), "{wgsl}");
    assert!(
        wgsl.contains("buf[2] = 5u;") && wgsl.contains("buf[3] = 6u;"),
        "{wgsl}"
    );
}

#[test]
fn one_armed_with_earlier_store_becomes_select_let() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0] * 3u;
    x = buf[1];
    buf[5] = 1u;
    if (i > 1u) {
        buf[2] = 5u;
        x = a;
    }
    buf[4] = x;
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
    assert!(wgsl.contains("select("), "{wgsl}");
}

#[test]
fn one_armed_zero_init_outside_loop_becomes_select_let() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0] * 3u;
    if (i > 1u) {
        buf[2] = 5u;
        x = a;
    }
    buf[4] = x;
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn cheap_pure_value_computed_in_arm_is_reevaluated_before_the_if() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0];
    if (i > 1u) {
        buf[2] = 5u;
        x = (a * 3u) ^ i;
    } else {
        buf[3] = 6u;
        x = a + 7u;
    }
    buf[4] = x;
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn else_if_chain_collapses_into_nested_selects() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0];
    let b = buf[1];
    let d = buf[2];
    if (i > 4u) {
        buf[3] = 1u;
        x = a;
    } else if (i > 2u) {
        buf[4] = 2u;
        x = b;
    } else {
        buf[5] = 3u;
        x = d;
    }
    buf[6] = x;
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
    assert!(wgsl.matches("select(").count() >= 2, "{wgsl}");
}

#[test]
fn nested_if_inside_arm_lifts_the_inner_diamond_only() {
    // The outer arm reads `x`, so only the inner `If` is lifted; `x` still ends up a `let`
    // because its single store now precedes every load in the same block.
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0];
    let b = buf[1];
    if (i > 4u) {
        if (i > 6u) {
            buf[3] = 1u;
            x = a;
        } else {
            buf[4] = 2u;
            x = b;
        }
        buf[5] = x;
    }
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn var_read_inside_a_branch_is_not_lifted() {
    // `x` is first set from memory inside a branch (not liftable), so its value is unknown when
    // the second `If` reads it in an arm.
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0];
    let b = buf[1];
    if (i > 6u) {
        buf[6] = 1u;
        x = buf[7];
    }
    if (i > 1u) {
        buf[2] = x;
        x = a;
    } else {
        buf[3] = 6u;
        x = b;
    }
    buf[4] = x;
");
    assert!(has_x(&locals), "{locals:?}\n{wgsl}");
    assert!(!wgsl.contains("select("), "{wgsl}");
}

#[test]
fn store_behind_a_possible_break_is_not_lifted() {
    let (locals, wgsl) = run("    var x: u32;
    var j: u32 = 0u;
    loop {
        if (j >= i) { break; }
        if (buf[j & 7u] > 3u) {
            if (j > 5u) { break; }
            buf[1] = j;
            x = j * 3u;
        } else {
            buf[2] = j;
            x = 2u;
        }
        buf[3] = x;
        j += 1u;
    }
");
    assert!(has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn one_armed_loop_carried_value_is_not_lifted() {
    // No definition of `x` in the loop body before the `If`: the previous iteration's value
    // reaches it, so `x` must stay a `var`.
    let (locals, wgsl) = run("    var x: u32;
    var j: u32 = 0u;
    loop {
        if (j >= i) { break; }
        if (buf[j & 7u] > 3u) {
            buf[1] = j;
            x = j * 3u;
        }
        buf[3] = x;
        j += 1u;
    }
");
    assert!(has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn two_armed_diamond_in_loop_body_becomes_select_let() {
    let (locals, wgsl) = run("    var x: u32;
    var j: u32 = 0u;
    loop {
        if (j >= i) { break; }
        if (buf[j & 7u] > 3u) {
            buf[1] = j;
            x = j * 3u;
        } else {
            buf[2] = j;
            x = j + 1u;
        }
        buf[3] = x;
        j += 1u;
    }
");
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn value_loaded_from_memory_inside_the_arm_is_not_lifted() {
    let (locals, wgsl) = run("    var x: u32;
    if (i > 1u) {
        x = buf[0];
        buf[0] = 1u;
    } else {
        buf[1] = 2u;
        x = 2u;
    }
    buf[4] = x;
");
    assert!(has_x(&locals), "{locals:?}\n{wgsl}");
}

#[test]
fn sequential_ifs_chain_into_selects() {
    let (locals, wgsl) = run("    var x: u32;
    let a = buf[0];
    let b = buf[1];
    if (i > 1u) {
        buf[2] = 5u;
        x = a;
    } else {
        buf[3] = 6u;
        x = b;
    }
    if (i > 3u) {
        buf[5] = 1u;
        x = x + 1u;
    }
    buf[4] = x;
");
    // The diamond merges two stores into one; the one-armed self-update then has exactly one
    // earlier store in its block and is lifted as `select(x, x + 1u, c)`.
    assert!(!has_x(&locals), "{locals:?}\n{wgsl}");
    assert!(
        wgsl.contains("buf[4] = select(_e18, (_e18 + 1u), _e21);"),
        "{wgsl}"
    );
}

#[test]
fn call_result_inside_the_arm_is_not_lifted() {
    // The call's result comes from a statement in the arm, not from an `Emit`.
    let (locals, wgsl) = run("    var x: u32;
    if (i > 1u) {
        buf[2] = 5u;
        x = helper(i);
    } else {
        buf[3] = 6u;
        x = 2u;
    }
    buf[4] = x;
");
    assert!(has_x(&locals), "{locals:?}\n{wgsl}");
}
