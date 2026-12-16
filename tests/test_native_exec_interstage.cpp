// Host unit tests for `gpu/native_exec/interstage_compat.h` and `ReflectionRegistry::interstage_stage_count()`
// (#2405). No WebGPU/Dawn dependency so this runs on every host build (Linux and Windows).
#include <cstdio>
#include <string>
#include <vector>

#include "gpu/native_exec/interstage_compat.h"
#include "gpu/native_exec/reflection_model.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_interstage.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu::native_exec::interstage;
using namespace playgta6::gpu::native_exec::reflect;

void test_matching_pair_is_noop() {
    const std::string vs = R"(
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2f,
};
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    var o: VsOut;
    o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return o;
}
)";
    const std::string fs = R"(
struct FsIn {
    @location(0) @interpolate(perspective, center) color: vec4f,
    @location(1) uv: vec2<f32>,
};
@fragment
fn fs_main(in: FsIn) -> @location(0) vec4<f32> {
    return in.color + vec4<f32>(in.uv, 0.0, 1.0);
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    CHECK(vs_io.valid && fs_io.valid);
    CHECK(vs_io.locations.size() == 2);
    CHECK(fs_io.locations.size() == 2);
    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(!an.needs_patch());
    CHECK(an.patch_signature.empty());
    CHECK(!patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an).has_value());
}

void test_mesh_draw_vs_missing_locations_in_place() {
    // Mirrors `bridge::mesh_draw_vertex_wgsl` (`vs.hash == 0` in #2405) with 0 attributes (vertex_words == 4)
    // paired with a fragment shader reading @location(0) and @location(1) including an integer flat input.
    const std::string vs = R"(struct VsOut {
    @builtin(position) position: vec4<f32>,
}
@group(3) @binding(0) var<storage, read> ms_out: array<u32>;
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    var o: VsOut;
    o.position = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return o;
}
)";
    const std::string fs = R"(
@fragment
fn fs_main(@location(0) uv: vec4<f32>, @location(1) @interpolate(flat) flags: vec2<u32>) -> @location(0) vec4<f32> {
    return uv + vec4<f32>(f32(flags.x), 0.0, 0.0, 1.0);
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    CHECK(vs_io.valid && vs_io.locations.empty());
    CHECK(fs_io.valid && fs_io.locations.size() == 2);

    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(an.needs_patch());
    CHECK(an.missing_locations.size() == 2);
    CHECK(an.interpolate_mismatches.empty());
    CHECK(an.type_mismatches.empty());
    CHECK(an.missing_locations[0].location == 0 && an.missing_locations[0].ps_type.canonical == "vec4<f32>");
    CHECK(an.missing_locations[1].location == 1 && an.missing_locations[1].ps_type.canonical == "vec2<u32>");
    CHECK(an.missing_locations[1].target_interp_attr == "@interpolate(flat)");

    const auto patched = patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an);
    CHECK(patched.has_value());
    // Strategy A: edits `struct VsOut` in place (no wrapper helper needed).
    CHECK(patched->find("_pg6_orig_") == std::string::npos);
    CHECK(patched->find("@location(0) _pg6_link_loc_0: vec4<f32>") != std::string::npos);
    CHECK(patched->find("@location(1) @interpolate(flat) _pg6_link_loc_1: vec2<u32>") != std::string::npos);

    // Fixed-point check: re-extracting patched VS must now satisfy PS with zero mismatches.
    const StageIoSummary patched_io = extract_stage_io_summary(*patched, true, "vs_main");
    CHECK(patched_io.valid && patched_io.locations.size() == 2);
    CHECK(!analyze_interstage_mismatch(patched_io, fs_io).needs_patch());
}

void test_in_place_struct_no_trailing_comma_and_interpolate_fix() {
    const std::string vs = R"(struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) a0: vec4<f32>,
    @location(1) a1: vec4<f32> // trailing comment, no comma
}
@vertex
fn vs_main() -> VsOut {
    var o: VsOut;
    return o;
}
)";
    const std::string fs = R"(
@fragment
fn fs_main(@location(0) a0: vec4<f32>,
           @location(1) @interpolate(linear, centroid) a1: vec4<f32>,
           @location(2) a2: f32) -> @location(0) vec4<f32> {
    return a0 + a1 + vec4<f32>(a2);
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(an.missing_locations.size() == 1 && an.missing_locations[0].location == 2);
    CHECK(an.interpolate_mismatches.size() == 2);
    CHECK(an.type_mismatches.empty());

    const auto patched = patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an);
    CHECK(patched.has_value());
    CHECK(patched->find("_pg6_orig_") == std::string::npos);
    CHECK(patched->find("@location(1) @interpolate(linear, centroid)") != std::string::npos);
    CHECK(patched->find("@location(2) _pg6_link_loc_2: f32") != std::string::npos);
    CHECK(patched->find("vec4<f32>, // trailing comment") != std::string::npos);

    const StageIoSummary patched_io = extract_stage_io_summary(*patched, true, "vs_main");
    CHECK(!analyze_interstage_mismatch(patched_io, fs_io).needs_patch());
}

void test_direct_position_return_uses_wrapper() {
    const std::string vs = R"(
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(i), 0.0, 0.0, 1.0);
}
)";
    const std::string fs = R"(
@fragment
fn fs_main(@location(0) uv: vec2<f32>, @location(1) @interpolate(flat) id: u32) -> @location(0) vec4<f32> {
    return vec4<f32>(uv, f32(id), 1.0);
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    CHECK(vs_io.valid && vs_io.locations.empty());
    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(an.missing_locations.size() == 2);

    const auto patched = patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an);
    CHECK(patched.has_value());
    CHECK(patched->find("fn _pg6_orig_vs_main(i: u32) -> vec4<f32>") != std::string::npos);
    CHECK(patched->find("struct _Pg6LinkVsOut") != std::string::npos);
    CHECK(patched->find("@builtin(position) position: vec4<f32>") != std::string::npos);
    CHECK(patched->find("@location(0) _pg6_link_loc_0: vec2<f32>") != std::string::npos);
    CHECK(patched->find("@location(1) @interpolate(flat) _pg6_link_loc_1: u32") != std::string::npos);

    const StageIoSummary patched_io = extract_stage_io_summary(*patched, true, "vs_main");
    CHECK(patched_io.valid && patched_io.locations.size() == 2);
    CHECK(!analyze_interstage_mismatch(patched_io, fs_io).needs_patch());
}

void test_positional_constructor_and_type_adapter_wrapper() {
    // Positional `VsOut(pos, a0)` AND type mismatch (vec4<f32> -> vec2<f32>, vec4<f32> -> vec4<u32>) + struct VsIn.
    const std::string vs = R"(
struct VsIn {
    @location(0) pos: vec2<f32>,
    @builtin(vertex_index) vid: u32,
};
struct VsOut {
    @invariant @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec4<f32>,
    @location(1) bits: vec4<f32>,
};
@vertex
fn vs_main(in: VsIn) -> VsOut {
    return VsOut(vec4<f32>(in.pos, 0.0, 1.0), vec4<f32>(0.25, 0.75, 0.0, 1.0), vec4<f32>(1.0));
}
)";
    const std::string fs = R"(
@fragment
fn fs_main(@location(0) uv: vec2<f32>,
           @location(1) @interpolate(flat) bits: vec4<u32>,
           @location(2) extra: vec4<f32>) -> @location(0) vec4<f32> {
    return vec4<f32>(uv, f32(bits.x), extra.w);
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(an.missing_locations.size() == 1 && an.missing_locations[0].location == 2);
    CHECK(an.type_mismatches.size() == 2);

    const auto patched = patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an);
    CHECK(patched.has_value());
    CHECK(patched->find("struct _Pg6LinkIn_VsIn") != std::string::npos);
    CHECK(patched->find("fn _pg6_orig_vs_main(in: _Pg6LinkIn_VsIn) -> VsOut") != std::string::npos);
    CHECK(patched->find("@invariant @builtin(position) pos: vec4<f32>") != std::string::npos);
    CHECK(patched->find("(_pg6_raw.uv).xy") != std::string::npos);
    CHECK(patched->find("bitcast<vec4<u32>>(_pg6_raw.bits)") != std::string::npos);
    CHECK(patched->find("@location(2) _pg6_link_loc_2: vec4<f32>") != std::string::npos);

    const StageIoSummary patched_io = extract_stage_io_summary(*patched, true, "vs_main");
    CHECK(patched_io.valid && patched_io.locations.size() == 3);
    CHECK(!analyze_interstage_mismatch(patched_io, fs_io).needs_patch());
}

void test_f16_interp_header_and_wrapper() {
    const std::string vs = R"(
struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) a0: vec4<f32>,
    @location(1) a1: vec4<u32>,
}
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var o: VsOut;
    o.position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    o.a0 = vec4<f32>(1.0, bitcast<f32>(pack2x16float(vec2<f32>(0.25, 0.75))), bitcast<f32>(pack2x16float(vec2<f32>(0.0, 0.5))), 1.0);
    o.a1 = vec4<u32>(pack2x16float(vec2<f32>(0.1, 0.9)), 0u, 0u, 0u);
    return o;
}
)";
    const std::string fs = R"(
// Translated from AMD RDNA2
// hash: 0x1234 | stage: fragment
// pg6_f16_interp: 0.y=0.y.lo,0.z=0.z.hi,2.x=0.y.hi,2.y=1.x.hi,2.z=5.w.lo
struct FragIn {
    @location(0) attr_0_: vec4<f32>,
    @location(2) attr_2_: vec4<f32>,
}
@fragment
fn fs_main(in: FragIn) -> @location(0) vec4<f32> {
    return in.attr_0_ + in.attr_2_;
}
)";
    const StageIoSummary vs_io = extract_stage_io_summary(vs, true, "vs_main");
    const StageIoSummary fs_io = extract_stage_io_summary(fs, false, "fs_main");
    CHECK(fs_io.valid && fs_io.f16_interp.size() == 5);
    CHECK(fs_io.f16_interp[0].dst_loc == 0 && fs_io.f16_interp[0].dst_ch == 1 && !fs_io.f16_interp[0].is_hi);
    CHECK(fs_io.f16_interp[1].dst_loc == 0 && fs_io.f16_interp[1].dst_ch == 2 && fs_io.f16_interp[1].is_hi);
    CHECK(fs_io.f16_interp[2].dst_loc == 2 && fs_io.f16_interp[2].dst_ch == 0 && fs_io.f16_interp[2].src_loc == 0 &&
          fs_io.f16_interp[2].src_ch == 1 && fs_io.f16_interp[2].is_hi);

    const InterstageAnalysis an = analyze_interstage_mismatch(vs_io, fs_io);
    CHECK(an.needs_patch() && an.has_f16_interp);
    CHECK(an.patch_signature.find("f16:0.y=0.y.lo,0.z=0.z.hi,2.x=0.y.hi,2.y=1.x.hi,2.z=5.w.lo") != std::string::npos);

    const auto patched = patch_vertex_wgsl_for_interstage(vs, "vs_main", fs_io, an);
    CHECK(patched.has_value());
    CHECK(patched->find("fn _pg6_orig_vs_main") != std::string::npos);
    CHECK(patched->find("_pg6_out.a0.y = unpack2x16float(bitcast<u32>(_pg6_raw.a0.y)).x;") != std::string::npos);
    CHECK(patched->find("_pg6_out.a0.z = unpack2x16float(bitcast<u32>(_pg6_raw.a0.z)).y;") != std::string::npos);
    CHECK(patched->find("_pg6_out._pg6_link_loc_2.x = unpack2x16float(bitcast<u32>(_pg6_raw.a0.y)).y;") !=
          std::string::npos);
    CHECK(patched->find("_pg6_out._pg6_link_loc_2.y = unpack2x16float(_pg6_raw.a1.x).y;") != std::string::npos);
    CHECK(patched->find("_pg6_out._pg6_link_loc_2.z = 0.0;") != std::string::npos);
}

void test_reflection_interstage_stage_count() {
    ReflectionRegistry reg;
    CHECK(reg.interstage_stage_count() == 0);
    const std::string doc =
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)"
        R"("0x1":{"stage":"vertex","bindings":[],"vs_outputs":[{"semantic_reg":1,"location":0}]},)"
        R"("0x2":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":1,"location":0,"mask":3}]},)"
        R"("0x3":{"stage":"compute","bindings":[]}}})";
    CHECK(reg.load(doc).empty());
    CHECK(reg.shader_count() == 3);
    CHECK(reg.interstage_stage_count() == 2);
}

}  // namespace

int main() {
    test_matching_pair_is_noop();
    test_mesh_draw_vs_missing_locations_in_place();
    test_in_place_struct_no_trailing_comma_and_interpolate_fix();
    test_direct_position_return_uses_wrapper();
    test_positional_constructor_and_type_adapter_wrapper();
    test_f16_interp_header_and_wrapper();
    test_reflection_interstage_stage_count();
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_exec_interstage: all checks passed\n");
    return 0;
}
