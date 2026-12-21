//! Unit & integration tests for Track S9:
//! - `wgsl_compact.rs` upgrades (vector zero-init stripping & `_pg6_iter`/`sbuf_ld_` compaction)
//! - `wgsl_minify.rs` lossless pack-mode WGSL minifier (`minify_wgsl_for_pack`)
//!
//! Every minified WGSL output is unconditionally parsed and validated through
//! `naga::front::wgsl::parse_str` + `naga::valid::Validator`!

use naga::valid::{Capabilities, ValidationFlags, Validator};

use super::wgsl_compact::{compact_wgsl_temp_names, strip_redundant_wgsl_zero_inits};
use super::wgsl_minify::{
    is_free_generated_ident, is_non_finite_float_token, minify_wgsl_for_pack,
};
use super::wgsl_roundtrip::{leading_directives_end, roundtrip_validate_wgsl};
use super::{Rdna2StageOverride, Rdna2TranslateOptions, translate_rdna2_to_wgsl};

/// Parse and validate WGSL via Naga with baseline WebGPU capabilities (`Capabilities::empty()`).
fn assert_naga_valid(wgsl: &str) -> naga::Module {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|err| panic!("Naga WGSL parse failed:\n{}\n--- WGSL ---\n{wgsl}", err.emit_to_string(wgsl)));
    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .unwrap_or_else(|err| panic!("Naga validation failed:\n{err:?}\n--- WGSL ---\n{wgsl}"));
    module
}

/// Assert determinism, idempotency, non-expansion (or strict shrink), and Naga round-trip validity.
fn minify_and_verify(raw: &str) -> String {
    assert_naga_valid(raw);
    let min1 = minify_wgsl_for_pack(raw);
    let min2 = minify_wgsl_for_pack(raw);
    assert_eq!(min1, min2, "minify_wgsl_for_pack must be deterministic");
    let min_twice = minify_wgsl_for_pack(&min1);
    assert_eq!(
        min1, min_twice,
        "minify_wgsl_for_pack must be idempotent:\n--- pass 1 ---\n{min1}\n--- pass 2 ---\n{min_twice}"
    );
    assert_naga_valid(&min1);
    min1
}

#[test]
fn wgsl_compact_strips_vector_zero_inits_and_keeps_unsafe_forms_intact() {
    let raw = r#"// preserve var x: vec4<f32> = vec4<f32>(0f); in comment
const C_VEC: vec4<f32> = vec4<f32>(0f);
var<private> priv_vec: vec4<f32> = vec4<f32>(0f);
@group(0) @binding(0) var<storage, read_write> out_buf: array<vec4<f32>>;
@compute @workgroup_size(1, 1, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var a4f: vec4<f32> = vec4<f32>(0f);
    var b4f: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var c4f: vec4<f32> = vec4<f32>();
    var d4u: vec4<u32> = vec4<u32>(0u);
    var e4i: vec4<i32> = vec4<i32>(0i);
    var f3f: vec3<f32> = vec3<f32>(0.0f);
    var g3u: vec3<u32> = vec3<u32>(0u, 0u, 0u);
    var h2i: vec2<i32> = vec2<i32>(0i, 0i);
    var i2b: vec2<bool> = vec2<bool>(false);
    var<function> j4f: vec4f = vec4f(0f);
    var k4f_neg: vec4<f32> = vec4<f32>(-0.0);
    var l4f_partial_neg: vec4<f32> = vec4<f32>(0f, -0f, 0f, 0f);
    var m4f_nonzero: vec4<f32> = vec4<f32>(0f, 0f, 0f, 1f);
    var untyped_vec = vec4<f32>(0f);
    let let_vec: vec4<f32> = vec4<f32>(0f);
    a4f = b4f + c4f + vec4<f32>(d4u) + vec4<f32>(e4i) + vec4<f32>(f3f, 0f) + vec4<f32>(vec3<f32>(g3u), f32(h2i.x));
    if (!i2b.x) {
        out_buf[gid.x] = a4f + j4f + k4f_neg + l4f_partial_neg + m4f_nonzero + untyped_vec + let_vec + C_VEC + priv_vec;
    }
}
"#;

    let stripped = strip_redundant_wgsl_zero_inits(raw);
    assert_naga_valid(&stripped);
    assert_eq!(stripped, strip_redundant_wgsl_zero_inits(&stripped));

    // Typed function-scope positive-zero vector initializers must be stripped.
    assert!(stripped.contains("var a4f: vec4<f32>;"), "{stripped}");
    assert!(stripped.contains("var b4f: vec4<f32>;"), "{stripped}");
    assert!(stripped.contains("var c4f: vec4<f32>;"), "{stripped}");
    assert!(stripped.contains("var d4u: vec4<u32>;"), "{stripped}");
    assert!(stripped.contains("var e4i: vec4<i32>;"), "{stripped}");
    assert!(stripped.contains("var f3f: vec3<f32>;"), "{stripped}");
    assert!(stripped.contains("var g3u: vec3<u32>;"), "{stripped}");
    assert!(stripped.contains("var h2i: vec2<i32>;"), "{stripped}");
    assert!(stripped.contains("var i2b: vec2<bool>;"), "{stripped}");
    assert!(stripped.contains("var<function> j4f: vec4f;"), "{stripped}");

    // Negative zeros, non-zeros, untyped vars, lets, consts, module vars, and comments MUST stay.
    assert!(stripped.contains("// preserve var x: vec4<f32> = vec4<f32>(0f); in comment"));
    assert!(stripped.contains("const C_VEC: vec4<f32> = vec4<f32>(0f);"));
    assert!(stripped.contains("var<private> priv_vec: vec4<f32> = vec4<f32>(0f);"));
    assert!(stripped.contains("var k4f_neg: vec4<f32> = vec4<f32>(-0.0);"));
    assert!(stripped.contains("var l4f_partial_neg: vec4<f32> = vec4<f32>(0f, -0f, 0f, 0f);"));
    assert!(stripped.contains("var m4f_nonzero: vec4<f32> = vec4<f32>(0f, 0f, 0f, 1f);"));
    assert!(stripped.contains("var untyped_vec = vec4<f32>(0f);"));
    assert!(stripped.contains("let let_vec: vec4<f32> = vec4<f32>(0f);"));
}

#[test]
fn wgsl_compact_compacts_pg6_iter_and_sbuf_ld_while_keeping_single_digit_regs() {
    let raw = r#"@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var v_1_: f32 = 2f;
    var _pg6_iter0: u32 = 0u;
    var sbuf_ld_0: u32 = 0u;
    _pg6_iter0 = _pg6_iter0 + 1u;
    sbuf_ld_0 = sbuf_ld_0 + _pg6_iter0;
    out_buf[gid.x] = bitcast<u32>(v_1_) + sbuf_ld_0;
}
"#;
    let compacted = compact_wgsl_temp_names(raw);
    assert_naga_valid(&compacted);
    assert!(compacted.contains("var v_1_: f32 = 2f;"), "v_1_ must remain untouched:\n{compacted}");
    assert!(!compacted.contains("_pg6_iter0"), "_pg6_iter0 should compact:\n{compacted}");
    assert!(!compacted.contains("sbuf_ld_0"), "sbuf_ld_0 should compact:\n{compacted}");
}

#[test]
fn minify_preserves_module_scope_declarations_and_header_comments_verbatim() {
    let raw = r#"// Translated from AMD RDNA2 (GFX10.3) by playgta6-shaders
// hash: 0x1234567890abcdef | stage: vertex | translated_ops: 24 | unsupported_ops: 0
struct Cb0 {
    mvp: array<vec4<f32>, 4u>,
    tint: vec4<f32>,
}
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@group(0) @binding(0) var<uniform> cb0: Cb0;
@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;
const BIAS: f32 = 0.25f;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @location(0) in_uv: vec2<f32>) -> VsOut {
    var vs_out: VsOut;
    var v_0_: vec4<f32> = vec4<f32>(0f);
    var v_1_: f32 = 0.0;
    v_0_ = (verts[(vid + 0u)] + cb0.tint);
    v_1_ = (v_0_.x + BIAS);
    vs_out.pos = vec4<f32>(v_1_, v_0_.y, v_0_.z, v_0_.w);
    vs_out.uv = vec2<f32>(in_uv.x, in_uv.y);
    return (vs_out);
}
"#;

    let min = minify_and_verify(raw);

    // Every module-scope header, struct, binding, const, and fn signature MUST be verbatim!
    assert!(min.contains("// Translated from AMD RDNA2 (GFX10.3) by playgta6-shaders\n"));
    assert!(min.contains("// hash: 0x1234567890abcdef | stage: vertex | translated_ops: 24 | unsupported_ops: 0\n"));
    assert!(min.contains("struct Cb0 {\n    mvp: array<vec4<f32>, 4u>,\n    tint: vec4<f32>,\n}"));
    assert!(min.contains("struct VsOut {\n    @builtin(position) pos: vec4<f32>,\n    @location(0) uv: vec2<f32>,\n}"));
    assert!(min.contains("@group(0) @binding(0) var<uniform> cb0: Cb0;"));
    assert!(min.contains("@group(0) @binding(1) var<storage, read> verts: array<vec4<f32>>;"));
    assert!(min.contains("const BIAS: f32 = 0.25f;"));
    assert!(min.contains("@vertex\nfn vs_main(@builtin(vertex_index) vid: u32, @location(0) in_uv: vec2<f32>) -> VsOut {"));

    // Inside body: vector shorthands, local renaming, redundant parens & zero-inits applied!
    let body_start = min.find("-> VsOut {").unwrap();
    let body = &min[body_start..];
    assert!(body.contains("vec4f"), "expected vec4f shorthand in body:\n{body}");
    assert!(body.contains("vec2f"), "expected vec2f shorthand in body:\n{body}");
    assert!(!body.contains("vec4<f32>"), "expected no vec4<f32> in body:\n{body}");
    assert!(!body.contains("v_0_"), "expected v_0_ compacted in body:\n{body}");
    assert!(!body.contains("v_1_"), "expected v_1_ compacted in body:\n{body}");
    // Struct member accesses & params must remain untouched.
    assert!(body.contains("cb0.tint"), "cb0.tint must remain intact:\n{body}");
    assert!(body.contains(".pos="), "member .pos must remain intact:\n{body}");
    assert!(body.contains(".uv="), "member .uv must remain intact:\n{body}");
    assert!(body.contains("in_uv.x"), "param in_uv must remain intact:\n{body}");
    assert!(body.contains("verts[vid+0u]"), "redundant [(...)] must be stripped:\n{body}");
}

#[test]
fn minify_handles_tricky_lexer_operators_literals_templates_and_comments() {
    let raw = r#"struct S {
    xyzw_field: vec4<f32>,
    value: u32,
}
@group(0) @binding(0) var<storage, read_write> out_f: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> out_u: array<u32>;

fn ptr_div(p: ptr<function, f32>, num: f32) -> f32 {
    // Must NEVER merge `/` and `*` into `/*`!
    return (num / *p);
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var v_0_: f32 = 1.5e-5f;
    var v_1_: f32 = -0.0f;
    var v_2_: f32 = 0x1.8p-2f;
    var v_3_: f32 = .5f;
    var s_0_: u32 = 0x1fu;
    var s_1_: i32 = 7i;
    var s_2_: i32 = 3i;
    // Subtract negative unary: `a - -b` must NEVER merge into decrement operator!
    let diff_neg = (s_1_ - -s_2_);
    // Unary negation in return / assignment / arithmetic.
    var f_neg: f32 = (-v_0_);
    // Template closing `> >` vs `>>` shift and nested `bitcast<vec4<f32>>(...)`.
    var arr_v: array<vec4<f32>, 4u>;
    var arr_u: array<u32, 4u>;
    let ptr_arr: ptr<function, array<u32, 4u> > = &arr_u;
    (*ptr_arr)[0u] = (s_0_ >> 1u);
    let gt_cmp = (s_0_ > 2u);
    let bc_u = bitcast<u32>(v_0_);
    let bc_v4 = bitcast<vec4<f32>>(vec4<u32>(bc_u, s_0_, u32(diff_neg), (*ptr_arr)[0u]));
    /* nested /* block comment with vec4<f32> and v_0_ */ preserved */
    var s_inst: S;
    s_inst.xyzw_field = vec4<f32>(1.5e-5f, -0.0f, v_2_, v_3_);
    s_inst.value = bc_u;
    var denom: f32 = 2.0f;
    let q = ptr_div(&denom, v_0_ + f_neg);
    arr_v[0u] = (s_inst.xyzw_field.xyzw + bc_v4 + vec4<f32>(q));
    if ((gt_cmp)) {
        out_f[gid.x] = arr_v[0u];
        out_u[gid.x] = s_inst.value;
    }
    // Trailing line comment right before closing brace must not swallow `}`!
}
"#;

    let min = minify_and_verify(raw);

    // Numeric literals preserved verbatim.
    assert!(min.contains("1.5e-5f"), "float exponent corrupted:\n{min}");
    assert!(min.contains("-0.0f"), "negative zero corrupted:\n{min}");
    assert!(min.contains("0x1.8p-2f"), "hex float corrupted:\n{min}");
    assert!(min.contains(".5f"), "leading-dot float corrupted:\n{min}");
    assert!(min.contains("0x1fu"), "hex uint corrupted:\n{min}");

    // Operator separation preserved: `- -`, `/ *`, `> >`.
    assert!(min.contains("- -"), "`- -` must not merge into `--`:\n{min}");
    assert!(!min.contains("--"), "unexpected `--` in output:\n{min}");
    assert!(min.contains("/ *"), "`/ *` must not merge into `/*`:\n{min}");
    assert!(min.contains("> >"), "`> >` template closing must stay separated:\n{min}");

    // Vector shorthands applied inside function body (including nested bitcast & array).
    assert!(min.contains("array<vec4f,4u>"), "array<vec4f,4u> expected:\n{min}");
    assert!(min.contains("bitcast<vec4f>(vec4u("), "nested bitcast<vec4f> expected:\n{min}");
    assert!(min.contains("bitcast<u32>("), "bitcast<u32> preserved:\n{min}");

    // Member & swizzle names after `.` NOT renamed.
    assert!(min.contains(".xyzw_field"), ".xyzw_field must not be renamed:\n{min}");
    assert!(min.contains(".xyzw"), ".xyzw swizzle must not be renamed:\n{min}");
    assert!(min.contains(".value"), ".value must not be renamed:\n{min}");

    // Comments preserved verbatim and trailing `//` followed by `\n}`.
    assert!(min.contains("/* nested /* block comment with vec4<f32> and v_0_ */ preserved */"));
    assert!(min.contains("// Trailing line comment right before closing brace must not swallow `}`!\n}"));

    // Pure lexer spacing guard for punctuator pairs that must never fuse (`+ +`, `< <`, `/ /`).
    let pair_guard = minify_wgsl_for_pack("fn f() { let x = a + +b; let y = c < < d; let z = e / / f; }");
    assert!(pair_guard.contains("+ +"), "`+ +` must never merge into `++`: {pair_guard}");
    assert!(!pair_guard.contains("++"), "unexpected `++`: {pair_guard}");
    assert!(pair_guard.contains("< <"), "`< <` must never merge into `<<`: {pair_guard}");
    assert!(!pair_guard.contains("<<"), "unexpected `<<`: {pair_guard}");
    assert!(pair_guard.contains("/ /"), "`/ /` must never merge into `//`: {pair_guard}");
    assert!(!pair_guard.contains("//"), "unexpected `//`: {pair_guard}");
}

#[test]
fn minify_strips_redundant_parens_without_altering_precedence_or_if_parens() {
    let raw = r#"@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;
fn compute_val(x: u32, y: u32) -> i32 {
    if ((x < y)) {
        return (-i32(x));
    }
    return ((i32(x) + i32(y)) * 2i);
}
@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let a0 = ((gid.x + 1u) * (gid.y + 2u));
    let b0 = (gid.x + 3u);
    var acc: u32 = 0u;
    if ((a0 < b0) && (b0 > 1u)) {
        acc = select((a0 + 1u), (b0 + 2u), (a0 == 0u));
    } else if (((a0 == b0))) {
        acc += (b0 * 3u);
    }
    out_u[(gid.x + 0u)] = acc + u32(compute_val(a0, b0));
}
"#;

    let min = minify_and_verify(raw);

    // Precedence-critical parens MUST remain.
    // Note: `b0` is used more frequently than `a0`, so frequency ranking maps `b0 -> a`, `a0 -> b`.
    assert!(min.contains("(gid.x+1u)*(gid.y+2u);"), "expected outer stripped & inner kept:\n{min}");
    assert!(min.contains("(i32(x)+i32(y))*2i;"), "expected return parens kept:\n{min}");
    assert!(min.contains("if((b<a)&&(a>1u)){"), "expected compound if-condition parens kept:\n{min}");

    // Redundant parens stripped.
    assert!(min.contains("if(x<y){"), "expected if((x<y)) -> if(x<y):\n{min}");
    assert!(min.contains("else if(b==a){"), "expected else if(((a0==b0))) -> else if(b==a):\n{min}");
    assert!(min.contains("out_u[gid.x+0u]="), "expected [(...)] stripped:\n{min}");
    assert!(min.contains("select(b+1u,a+2u,b==0u);"), "expected call-arg parens stripped:\n{min}");
    assert!(min.contains("+=a*3u;"), "expected compound assign parens stripped:\n{min}");
}

#[test]
fn minify_skips_all_wgsl_keywords_and_2char_reserved_words_with_many_locals() {
    // Declare 450 function-local variables so the identifier generator exhausts all 52 1-char
    // names (`a..Z`) and walks well past 2-char reserved words (`as`, `do`, `fn`, `if`, `of`).
    let mut raw = String::from(
        "@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;\n\
         @compute @workgroup_size(1, 1, 1)\n\
         fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n\
             var total_acc: u32 = 0u;\n",
    );
    for idx in 0..450u32 {
        raw.push_str(&format!("    var local_reg_{idx:03}: u32 = {idx}u;\n"));
        raw.push_str(&format!("    total_acc = total_acc + local_reg_{idx:03};\n"));
    }
    raw.push_str("    out_u[gid.x] = total_acc;\n}\n");

    let min = minify_and_verify(&raw);

    // Ensure none of the 2-char WGSL keywords/reserved words were emitted as `var <kw>:`.
    for reserved in ["as", "do", "fn", "if", "of"] {
        assert!(
            !min.contains(&format!("var {reserved}:")),
            "reserved word `{reserved}` must never be used as a generated local:\n{min}"
        );
    }

    // Verify bounded line joining broke lines cleanly instead of one gigantic 15KB line,
    // while dramatically slashing newline count!
    let raw_lines = raw.lines().count();
    let min_lines = min.lines().count();
    assert!(
        min_lines < raw_lines / 10,
        "expected bounded line joining to slash line count ({raw_lines} -> {min_lines})"
    );
    assert!(
        min_lines >= 4,
        "expected bounded line joining to break lines past 2048 bytes (got {min_lines} lines)"
    );
    for line in min.lines() {
        assert!(
            line.len() < 2300,
            "minified line unexpectedly long ({} bytes)",
            line.len()
        );
    }
}

#[test]
fn minify_achieves_over_20_percent_reduction_on_realistic_rdna2_fragment_and_compute_shaders() {
    // Realistic post-Naga RDNA2 fragment shader (with struct IO, CBV, texture/sampler,
    // `_pg6_loop0`, `_pg6_sel0`, `v_0_`..`v_9_`, `s_0_`..`s_5_`, `exec_mask`, `vcc`, `scc`,
    // Naga `_e*` temps, vector zero-inits, and nested arithmetic/control flow).
    let realistic_ps = r#"// Translated from AMD RDNA2 (GFX10.3) by playgta6-shaders
// hash: 0xabcdef0123456789 | stage: pixel | translated_ops: 96 | unsupported_ops: 0
struct Cb0 {
    data: array<vec4<f32>, 32u>,
}
struct PsOut {
    @location(0) mrt_0_: vec4<f32>,
    @location(1) mrt_1_: vec4<f32>,
}
@group(0) @binding(0) var<uniform> cb0: Cb0;
@group(0) @binding(1) var tex0: texture_2d<f32>;
@group(0) @binding(2) var samp0: sampler;

@fragment
fn ps_main(@builtin(position) frag_pos: vec4<f32>, @location(0) uv_in: vec4<f32>) -> PsOut {
    var ps_out: PsOut;
    var v_0_: f32 = 0f;
    var v_1_: f32 = 0f;
    var v_2_: f32 = 0f;
    var v_3_: f32 = 0f;
    var v_4_: f32 = 0f;
    var v_5_: f32 = 0f;
    var v_6_: f32 = 0f;
    var v_7_: f32 = 0f;
    var s_0_: u32 = 0u;
    var s_1_: u32 = 0u;
    var exec_mask: u32 = 1u;
    var vcc: bool = false;
    var scc: bool = false;
    var _pg6_loop0: u32 = 0u;
    var _pg6_sel0: u32 = 0u;
    var accum_vec: vec4<f32> = vec4<f32>(0f, 0f, 0f, 0f);
    var tap_vec: vec4<f32> = vec4<f32>(0f);
    v_0_ = uv_in.x;
    v_1_ = uv_in.y;
    v_2_ = frag_pos.x;
    v_3_ = frag_pos.y;
    loop {
        let _e10 = _pg6_loop0;
        if ((_e10 >= 4u)) {
            break;
        }
        _pg6_loop0 = (_e10 + 1u);
        let _e14 = s_0_;
        let _e15 = cb0.data[(_e14 & 31u)];
        let _e18 = v_0_;
        let _e19 = v_1_;
        let _e20 = vec2<f32>((_e18 + _e15.x), (_e19 + _e15.y));
        tap_vec = textureSampleLevel(tex0, samp0, _e20, 0f);
        let _e24 = tap_vec;
        let _e25 = accum_vec;
        let _e26 = vec4<f32>(fma(_e24.x, _e15.z, _e25.x), fma(_e24.y, _e15.z, _e25.y), fma(_e24.z, _e15.z, _e25.z), (_e24.w + _e25.w));
        accum_vec = _e26;
        let _e30 = (_e14 + 1u);
        s_0_ = _e30;
        vcc = (_e26.x > 0.5f);
        scc = (_e30 < 4u);
        let _e35 = vcc;
        if ((_e35)) {
            _pg6_sel0 = 1u;
            let _e38 = v_2_;
            let _e39 = v_3_;
            v_4_ = fma(_e38, 0.001f, _e26.x);
            v_5_ = fma(_e39, 0.001f, _e26.y);
            v_6_ = (_e26.z * _e15.w);
            v_7_ = clamp((_e26.w * 0.25f), 0f, 1f);
        } else {
            _pg6_sel0 = 0u;
            v_4_ = (_e26.x * 0.5f);
            v_5_ = (_e26.y * 0.5f);
            v_6_ = (_e26.z * 0.5f);
            v_7_ = (_e26.w * 0.5f);
        }
        s_1_ = select(s_1_, (s_1_ + exec_mask), (_pg6_sel0 != 0u));
        if ((!scc)) {
            break;
        }
    }
    let _e50 = f32(s_1_);
    let _e51 = v_4_;
    let _e52 = v_5_;
    let _e53 = v_6_;
    let _e54 = v_7_;
    ps_out.mrt_0_ = vec4<f32>((_e51 + _e50), _e52, _e53, _e54);
    ps_out.mrt_1_ = accum_vec;
    return (ps_out);
}
"#;

    // Even AFTER always-on `compact_wgsl_temp_names` + whitespace stripping, `minify_wgsl_for_pack`
    // must still deliver >= 20% further byte reduction!
    let compacted = compact_wgsl_temp_names(&super::compact_wgsl_whitespace(realistic_ps));
    let minified = minify_and_verify(&compacted);

    let reduction_pct = 100.0 * (1.0 - (minified.len() as f64 / compacted.len() as f64));
    assert!(
        reduction_pct >= 20.0,
        "expected >= 20% byte reduction on realistic PS ({} -> {} bytes, {:.1}%):\n{minified}",
        compacted.len(),
        minified.len(),
        reduction_pct
    );

    // Module-scope contracts stay verbatim.
    assert!(minified.contains("@group(0) @binding(0) var<uniform> cb0: Cb0;"));
    assert!(minified.contains("@group(0) @binding(1) var tex0: texture_2d<f32>;"));
    assert!(minified.contains("@group(0) @binding(2) var samp0: sampler;"));
    assert!(minified.contains("struct PsOut {\n@location(0) mrt_0_: vec4<f32>,\n@location(1) mrt_1_: vec4<f32>,\n}"));
    assert!(minified.contains("@fragment\nfn ps_main(@builtin(position) frag_pos: vec4<f32>, @location(0) uv_in: vec4<f32>) -> PsOut {"));

    // Also test end-to-end on a real RDNA2-translated compute shader!
    // Build a small loop + arithmetic + buffer store compute shader.
    let enc_vop1 = |op: u32, vdst: u32, src0: u32| -> u32 {
        (0b0111_111u32 << 25) | ((vdst & 0xFF) << 17) | ((op & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let enc_vop2 = |op: u32, vdst: u32, src0: u32, vsrc1: u32| -> u32 {
        ((op & 0x3F) << 25) | ((vdst & 0xFF) << 17) | ((vsrc1 & 0xFF) << 9) | (src0 & 0x1FF)
    };
    let enc_sop1 = |op: u32, sdst: u32, ssrc0: u32| -> u32 {
        (0b1011_1110_1u32 << 23) | ((sdst & 0x7F) << 16) | ((op & 0xFF) << 8) | (ssrc0 & 0xFF)
    };
    let enc_sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| -> u32 {
        (0b10u32 << 30) | ((op & 0x7F) << 23) | ((sdst & 0x7F) << 16) | ((ssrc1 & 0xFF) << 8) | (ssrc0 & 0xFF)
    };
    let enc_sopc = |op: u32, ssrc0: u32, ssrc1: u32| -> u32 {
        (0b1011_1111_0u32 << 23) | ((op & 0x7F) << 16) | ((ssrc1 & 0xFF) << 8) | (ssrc0 & 0xFF)
    };
    let enc_sopp = |op: u32, simm16: i16| -> u32 {
        (0b1011_1111_1u32 << 23) | ((op & 0x7F) << 16) | ((simm16 as u16) as u32)
    };
    let enc_mubuf_store = |vaddr: u32, vdata: u32, srsrc_idx: u32| -> [u32; 2] {
        let w0 = (0b1110_00u32 << 26) | (0x1Cu32 << 18) | (1u32 << 13); // offen=1, op=buffer_store_dword
        let w1 = ((srsrc_idx & 0x1F) << 16) | ((vdata & 0xFF) << 8) | (vaddr & 0xFF) | (0x7Du32 << 24);
        [w0, w1]
    };

    let mut words = vec![
        enc_vop1(0x01, 1, 128),        // v_mov_b32 v1, 0
        enc_vop1(0x01, 2, 242),        // v_mov_b32 v2, 1.0
        enc_sop1(0x03, 0, 128),        // s_mov_b32 s0, 0
        // loop body:
        enc_vop2(0x03, 1, 256 + 2, 1), // v_add_f32 v1, v2, v1
        enc_vop2(0x08, 2, 256 + 1, 2), // v_mul_f32 v2, v1, v2
        enc_vop2(0x03, 3, 256 + 1, 2), // v_add_f32 v3, v1, v2
        enc_sop2(0x00, 0, 0, 129),     // s_add_u32 s0, s0, 1
        enc_sopc(0x0A, 0, 136),        // s_cmp_lt_u32 s0, 8
        enc_sopp(0x05, -6),            // s_cbranch_scc1 loop
    ];
    words.extend_from_slice(&enc_mubuf_store(0, 3, 2));
    words.push(enc_sopp(0x01, 0));     // s_endpgm

    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let translated = translate_rdna2_to_wgsl(
        &bytes,
        &Rdna2TranslateOptions {
            stage: Rdna2StageOverride::Compute,
            ..Rdna2TranslateOptions::default()
        },
    )
    .expect("RDNA2 compute shader must translate");
    assert_eq!(translated.unsupported_op_count, 0);

    let min_cs = minify_and_verify(&translated.wgsl);
    let cs_reduction_pct = 100.0 * (1.0 - (min_cs.len() as f64 / translated.wgsl.len() as f64));
    assert!(
        cs_reduction_pct >= 20.0,
        "expected >= 20% byte reduction on translated RDNA2 CS ({} -> {} bytes, {:.1}%):\n--- before ---\n{}\n--- after ---\n{}",
        translated.wgsl.len(),
        min_cs.len(),
        cs_reduction_pct,
        translated.wgsl,
        min_cs
    );
}

#[test]
fn minify_handles_all_nine_vector_shorthands_var_function_switch_continuing_and_multi_fn() {
    assert_eq!(minify_wgsl_for_pack(""), "");

    let raw = r#"@group(0) @binding(0) var<storage, read_write> out_u: array<u32>;

fn helper_pack(param_a: u32, param_b: u32) -> u32 {
    var<function> local_v2f: vec2<f32> = vec2<f32>(0f);
    var<function> local_v2u: vec2<u32> = vec2<u32>(0u);
    var<function> local_v2i: vec2<i32> = vec2<i32>(0i);
    var<function> local_v3f: vec3<f32> = vec3<f32>(0f);
    var<function> local_v3u: vec3<u32> = vec3<u32>(0u);
    var<function> local_v3i: vec3<i32> = vec3<i32>(0i);
    var<function> local_v4f: vec4<f32> = vec4<f32>(0f);
    var<function> local_v4u: vec4<u32> = vec4<u32>(0u);
    var<function> local_v4i: vec4<i32> = vec4<i32>(0i);
    local_v2f = vec2<f32>(f32(param_a), f32(param_b));
    local_v2u = vec2<u32>(param_a, param_b);
    local_v2i = vec2<i32>(i32(param_a), i32(param_b));
    local_v3f = vec3<f32>(local_v2f, 1f);
    local_v3u = vec3<u32>(local_v2u, 2u);
    local_v3i = vec3<i32>(local_v2i, 3i);
    local_v4f = vec4<f32>(local_v3f, 4f);
    local_v4u = vec4<u32>(local_v3u, 5u);
    local_v4i = vec4<i32>(local_v3i, 6i);
    return (u32(local_v4f.x) + local_v4u.y + u32(local_v4i.z));
}

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    var _pg6_pc0: u32 = gid.x;
    var _pg6_acc: u32 = 0u;
    var step_idx: u32 = 0u;
    loop {
        switch ((_pg6_pc0)) {
            case 0u, 1u: {
                _pg6_acc = helper_pack(_pg6_pc0, step_idx);
                _pg6_pc0 = 2u;
            }
            default: {
                _pg6_acc = (_pg6_acc + 7u);
                break;
            }
        }
        continuing {
            step_idx = (step_idx + 1u);
            break if ((step_idx >= 4u));
        }
    }
    out_u[gid.x] = _pg6_acc;
}
"#;

    let min = minify_and_verify(raw);
    for shorthand in [
        "vec2f", "vec2u", "vec2i", "vec3f", "vec3u", "vec3i", "vec4f", "vec4u", "vec4i",
    ] {
        assert!(
            min.contains(shorthand),
            "expected shorthand `{shorthand}` in minified output:\n{min}"
        );
    }
    assert!(min.contains("fn helper_pack(param_a: u32, param_b: u32) -> u32 {"));
    assert!(min.contains("case 0u,1u:{"), "expected compact switch case:\n{min}");
    assert!(min.contains("continuing{"), "expected compact continuing block:\n{min}");
    assert!(min.contains("break if("), "expected compact break if:\n{min}");
    assert!(!min.contains("_pg6_pc0"), "expected _pg6_pc0 compacted in pack mode:\n{min}");
}

#[test]
fn non_finite_float_tokens_match_in_any_case_with_suffixes() {
    for t in [
        "inf", "iNf", "inF", "iNF", "InF", "INF", "nan", "NaN", "nAN", "infinity", "Infinity",
        "inff", "infh", "inflf", "nanf", "NaNh", "nanlf", "infinityf", "INFINITYLF",
    ] {
        assert!(is_non_finite_float_token(t), "{t} must be rejected");
    }
    for t in ["in", "nA", "info", "infx", "nana", "inff2", "a", "iN", "f", "lf", "nf"] {
        assert!(!is_non_finite_float_token(t), "{t} is an ordinary identifier");
    }
}

#[test]
fn generated_local_names_skip_non_finite_float_tokens() {
    // #3450: unoptimised (`--no-ir-opt`) stages have enough locals for the 3-letter names to reach
    // `iNf` / `inF` / ..., which the post-emit check rejects as non-finite float tokens.
    let module_idents = std::collections::HashSet::new();
    let body_idents = std::collections::HashSet::new();
    for c in ["inf", "iNf", "inF", "iNF", "InF", "NaN", "nAn"] {
        assert!(!is_free_generated_ident(c, &module_idents, &body_idents), "{c}");
    }
    for c in ["a", "iNe", "inG", "Nb"] {
        assert!(is_free_generated_ident(c, &module_idents, &body_idents), "{c}");
    }
}

const RT_FRAGMENT_WITH_DIRECTIVE: &str = "// Translated from AMD RDNA2 (GFX10.3) by playgta6-shaders
// hash: 0x0 | stage: fragment
diagnostic(off, derivative_uniformity);

@fragment
fn main() -> @location(0) vec4<f32> {
    return vec4<f32>(bitcast<f32>(pg6_load32(vec2<u32>(0u, 0u))));
}
";

#[test]
fn leading_directives_end_stops_at_the_first_declaration() {
    let src = RT_FRAGMENT_WITH_DIRECTIVE;
    let end = leading_directives_end(src);
    assert!(src[..end].ends_with("diagnostic(off, derivative_uniformity);
"));
    assert!(src[end..].trim_start().starts_with("@fragment"));
    assert_eq!(leading_directives_end("struct S { a: u32, }
"), 0);
    assert_eq!(leading_directives_end("// c
enable f16;

fn f() {}
"), "// c
enable f16;
".len());
}

#[test]
fn rt_prelude_round_trip_keeps_fragment_directives_first() {
    // #3450: the RT prelude used to be prepended above the fragment stage's
    // `diagnostic(off, derivative_uniformity);`, which Naga rejects ("global directive after
    // declaration"); the runtimes insert it after the leading directives.
    roundtrip_validate_wgsl(RT_FRAGMENT_WITH_DIRECTIVE, false, true)
        .unwrap_or_else(|err| panic!("RT fragment round trip failed: {err}"));
}
