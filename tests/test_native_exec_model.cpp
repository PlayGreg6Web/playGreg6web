// Native executor stream model (gpu/native_exec/stream_model.h, replay_frames.h): packet walking,
// payload decoding and the replay frame split / digest, checked against the browser worker's rules.
// No GPU involved.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpu/cmd_encoder.h"
#include "gpu/rt_bvh.h"
#include "gpu/native_exec/binding_access_model.h"
#include "gpu/native_exec/blit_model.h"
#include "gpu/native_exec/clear_model.h"
#include "gpu/native_exec/dispatch_watch_model.h"
#include "gpu/native_exec/adapter_model.h"
#include "gpu/native_exec/alias_scratch_model.h"
#include "gpu/native_exec/binding_fit_model.h"
#include "gpu/native_exec/error_scope_model.h"
#include "gpu/native_exec/fragment_outputs_model.h"
#include "gpu/native_exec/gpu_stall_model.h"
#include "gpu/gpu_time.h"
#include "gpu/native_exec/inflight_model.h"
#include "gpu/native_exec/time_split_model.h"
#include "gpu/native_exec/layout_limit_model.h"
#include "gpu/native_exec/layout_model.h"
#include "gpu/native_exec/m1_model.h"
#include "gpu/native_exec/mesh_output_model.h"
#include "gpu/native_exec/memory_model.h"
#include "gpu/native_exec/pipe_budget_model.h"
#include "gpu/native_exec/pipeline_join_model.h"
#include "gpu/native_exec/pipeline_replay_model.h"
#include "gpu/native_exec/recovery_replay_model.h"
#include "gpu/native_exec/shader_text_model.h"
#include "gpu/native_exec/view_alias_model.h"
#include "gpu/native_exec/m2_model.h"
#include "gpu/native_exec/present_model.h"
#include "gpu/native_exec/reflection_model.h"
#include "gpu/native_exec/reorder_window_model.h"
#include "gpu/native_exec/replay_frames.h"
#include "gpu/native_exec/rt_prelude_model.h"
#include "gpu/native_exec/sample_type_hints_model.h"
#include "gpu/native_exec/pipeline_compile_policy.h"
#include "gpu/native_exec/shader_module_lru.h"
#include "gpu/native_exec/shader_workers.h"
#include "gpu/native_exec/show_target_model.h"
#include "gpu/native_exec/stream_model.h"
#include "gpu/native_exec/target_dump_model.h"
#include "gpu/native_exec/usage_scope_model.h"
#include "test_scratch.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_model.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::gpu::native_exec;

std::vector<Packet> walk_all(const uint8_t* data, size_t len, WalkResult* out = nullptr) {
    std::vector<Packet> v;
    WalkResult r = walk_packets(data, len, [&](const Packet& p) {
        v.push_back(p);
        return true;
    });
    if (out) *out = r;
    return v;
}

Packet single(const gpu::CommandEncoder& enc) {
    auto v = walk_all(enc.data(), enc.size());
    return v.empty() ? Packet{} : v[0];
}

void test_walk() {
    gpu::CommandEncoder enc;
    enc.begin_frame();
    enc.clear_color(0.25f, 0.5f, 0.75f, 1.0f);
    enc.present();
    WalkResult r;
    auto packets = walk_all(enc.data(), enc.size(), &r);
    CHECK(packets.size() == 3);
    CHECK(!r.truncated && r.bytes == enc.size());
    CHECK(packets[1].opcode == static_cast<uint16_t>(GpuOpcode::ClearColor) && packets[1].payload_bytes == 16);
    CHECK(packets[2].offset == 8 + 24);
    CHECK(complete_prefix(enc.data(), enc.size()) == enc.size());

    // A header whose payload runs past the end stops the walk (the worker's CommandStream error).
    std::vector<uint8_t> bytes(enc.data(), enc.data() + enc.size());
    const GpuPacketHeader bad{static_cast<uint16_t>(GpuOpcode::WriteBuffer), 0, 100};
    const size_t at = bytes.size();
    bytes.resize(at + 8 + 10);
    std::memcpy(bytes.data() + at, &bad, 8);
    packets = walk_all(bytes.data(), bytes.size(), &r);
    CHECK(packets.size() == 3);
    CHECK(r.truncated && r.truncated_opcode == 4 && r.truncated_need == 100 && r.truncated_remaining == 10);
    CHECK(complete_prefix(bytes.data(), bytes.size()) == at);
    // Fewer than 8 trailing bytes are ignored silently.
    bytes.resize(at + 5);
    walk_all(bytes.data(), bytes.size(), &r);
    CHECK(!r.truncated && r.packets == 3);

    // The visitor can stop the walk (device lost mid-batch).
    int seen = 0;
    r = walk_packets(enc.data(), enc.size(), [&](const Packet&) { return ++seen < 2; });
    CHECK(seen == 2 && r.stopped && r.packets == 2);
}

void test_clear_color() {
    gpu::CommandEncoder enc;
    enc.clear_color(1.0f, 0.1f, 0.0f, 0.5f);
    auto c = decode_clear_color(single(enc));
    CHECK(c.has_value());
    CHECK(c->r == 1.0 && c->g == static_cast<double>(0.1f) && c->b == 0.0 && c->a == 0.5);
    gpu::CommandEncoder shorter;
    const float three[3] = {1, 1, 1};
    shorter.emit_packet(GpuOpcode::ClearColor, three, sizeof three);
    CHECK(!decode_clear_color(single(shorter)).has_value());
    CHECK(kDefaultClearColor == (ClearValue{0.05, 0.07, 0.11, 1.0}));

    CHECK(sanitize_clear_component(std::numeric_limits<float>::quiet_NaN(), 1.0) == 1.0);
    CHECK(sanitize_clear_component(std::numeric_limits<float>::infinity(), 0.0) == 0.0);
    const double z = sanitize_clear_component(-0.0f, 0.0);
    CHECK(z == 0.0 && !std::signbit(z));
    CHECK(sanitize_clear_component(0.5f, 0.0) == 0.5);
}

GpuBeginRenderPassPayload empty_pass() {
    GpuBeginRenderPassPayload bp;
    std::memset(&bp, 0, sizeof bp);
    return bp;
}

void test_begin_render_pass() {
    GpuBeginRenderPassPayload bp = empty_pass();
    bp.color_count = 12;  // clamped to 8
    bp.color[0].texture_id = kGpuSwapchainTextureId;
    bp.color[0].load_op = static_cast<uint8_t>(GpuLoadOp::Clear);
    bp.color[0].store_op = static_cast<uint8_t>(GpuStoreOp::Discard);
    bp.color[0].clear_value[0] = std::numeric_limits<float>::quiet_NaN();
    bp.color[0].clear_value[1] = 0.25f;
    bp.color[0].clear_value[2] = -0.0f;
    bp.color[0].clear_value[3] = std::numeric_limits<float>::infinity();
    bp.color[1].texture_id = 9;
    bp.color[1].load_op = 0;   // undefined -> load
    bp.color[1].store_op = 7;  // unknown -> store
    bp.color[1].view.format = 27;
    gpu::CommandEncoder enc;
    enc.emit_packet(GpuOpcode::BeginRenderPass, &bp, sizeof bp);
    auto plan = decode_begin_render_pass(single(enc));
    CHECK(plan.has_value());
    CHECK(plan->color_count == 8);
    CHECK(plan->colors[0].load == LoadOp::Clear && plan->colors[0].store == StoreOp::Discard);
    CHECK(plan->colors[0].clear == (ClearValue{0.0, 0.25, 0.0, 1.0}));
    CHECK(plan->colors[1].texture_id == 9 && plan->colors[1].load == LoadOp::Load &&
          plan->colors[1].store == StoreOp::Store && plan->colors[1].view.format == 27);
    CHECK(plan->colors[2].texture_id == 0);
    CHECK(!plan->has_depth_stencil);

    gpu::CommandEncoder shorter;
    shorter.emit_packet(GpuOpcode::BeginRenderPass, &bp, 367);
    CHECK(!decode_begin_render_pass(single(shorter)).has_value());

    // Size sanitizer: the first sized color attachment is the reference.
    RenderPassPlan p;
    p.color_count = 3;
    p.colors[0].texture_id = 1;
    p.colors[1].texture_id = 2;
    p.colors[2].texture_id = 3;
    std::array<AttachmentSize, kGpuMaxColorAttachments> sizes{};
    sizes[0] = {};          // unknown: skipped
    sizes[1] = {64, 32};    // reference
    sizes[2] = {32, 32};    // dropped
    CHECK(drop_mismatched_colors(p, sizes, {}) == 0b100);
    sizes[2] = {64, 32};
    CHECK(drop_mismatched_colors(p, sizes, {}) == 0);
    // Null attachments are never the reference (nor dropped); the depth-stencil attachment does not
    // outrank a sized color attachment.
    sizes = {};
    sizes[0] = {16, 16};
    p.colors[0].texture_id = 0;
    p.has_depth_stencil = true;
    sizes[1] = {8, 8};
    sizes[2] = {4, 4};
    CHECK(drop_mismatched_colors(p, sizes, {4, 4}) == 0b100);
    CHECK(mip_size({64, 32}, 2) == (AttachmentSize{16, 8}));
    CHECK(mip_size({64, 32}, 6) == (AttachmentSize{1, 1}));
    CHECK(mip_size({64, 32}, 40) == (AttachmentSize{1, 1}));

    // A depth-stencil attachment of another size: the pass takes the depth size and the mismatched colors
    // render through proxies (instead of the sanitizer dropping the depth attachment).
    RenderPassPlan q;
    q.color_count = 2;
    q.colors[0].texture_id = 1;
    q.colors[1].texture_id = 2;
    q.has_depth_stencil = true;
    std::array<AttachmentSize, kGpuMaxColorAttachments> cs{};
    cs[0] = {1920, 1080};
    cs[1] = {1920, 1088};
    auto pp = plan_attachment_proxies(q, cs, {1920, 1088}, 0b11);
    CHECK(pp.has_value() && pp->proxied == 0b01 && pp->pass == (AttachmentSize{1920, 1088}));
    CHECK(pp->copy[0] == (AttachmentSize{1920, 1080}) && pp->area == (AttachmentSize{1920, 1080}));
    cs[0] = {3840, 2160};  // a color larger than the depth: the shared region is the depth's
    pp = plan_attachment_proxies(q, cs, {1920, 1088}, 0b11);
    CHECK(pp.has_value() && pp->copy[0] == (AttachmentSize{1920, 1088}) && pp->area == (AttachmentSize{1920, 1088}));
    CHECK(!plan_attachment_proxies(q, cs, {1920, 1088}, 0b10).has_value());  // slot 0 cannot be proxied
    cs[0] = {1920, 1088};
    CHECK(!plan_attachment_proxies(q, cs, {1920, 1088}, 0b11).has_value());  // sizes agree
    q.color_count = 1; cs[0] = {1920, 1080}; pp = plan_attachment_proxies(q, cs, {1280, 720}, 0b01, true);
    CHECK(pp.has_value() && pp->proxy_ds && pp->proxied == 0 && pp->pass == (AttachmentSize{1920, 1080}) && pp->area == (AttachmentSize{1920, 1080}));
    q.has_depth_stencil = false; cs[0] = {64, 64};
    CHECK(!plan_attachment_proxies(q, cs, {}, 0b11).has_value());  // no depth: the sanitizer decides
}

void test_write_buffer() {
    const uint8_t data[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<std::unique_ptr<gpu::CommandEncoder>> encs;  // the plans point into the encoders' bytes
    auto plan_for = [&](uint32_t offset, uint32_t len, uint64_t size) {
        gpu::CommandEncoder& enc = *encs.emplace_back(std::make_unique<gpu::CommandEncoder>());
        enc.write_buffer(5, offset, data, len);
        return plan_write_buffer(single(enc), size);
    };
    WriteBufferPlan p = plan_for(4, 5, 16);  // staged: padded to 8 bytes
    CHECK(p.path == WriteBufferPath::Padded && p.copy_size == 8 && p.data_len == 5 && p.id == 5);
    CHECK(p.data && p.data[0] == 1 && p.data[4] == 5);
    p = plan_for(8, 8, 16);
    CHECK(p.path == WriteBufferPath::Padded && p.copy_size == 8);
    p = plan_for(12, 5, 16);  // the padded copy would overflow: direct (WebGPU rejects the size)
    CHECK(p.path == WriteBufferPath::Direct);
    p = plan_for(2, 4, 16);  // unaligned offset: direct (WebGPU rejects the offset)
    CHECK(p.path == WriteBufferPath::Direct && p.dst_offset == 2);
    p = plan_for(0, 0, 16);
    CHECK(p.path == WriteBufferPath::Direct && p.data_len == 0);

    // data_len past the payload: the worker returns without writing.
    GpuWriteBufferPayload w{5, 0, 64, 0};
    gpu::CommandEncoder enc;
    enc.emit_packet(GpuOpcode::WriteBuffer, &w, sizeof w, data, sizeof data);
    CHECK(plan_write_buffer(single(enc), 1024).path == WriteBufferPath::Skip);
}

void test_split_frames() {
    gpu::CommandEncoder enc;
    enc.create_buffer(1, GpuBufferUsage::CopyDst, 64);
    enc.begin_frame();
    enc.present();
    const size_t frame0 = enc.size();
    // A thinned upload: data_len 0, reserved == 'thin'.
    GpuWriteBufferPayload thin{1, 0, 0, kThinMarker};
    enc.emit_packet(GpuOpcode::WriteBuffer, &thin, sizeof thin);
    enc.clear_color(1, 0, 0, 1);
    enc.present();
    enc.begin_frame();  // trailing packets: a final frame
    auto frames = split_replay_frames(enc.data(), enc.size());
    CHECK(frames.size() == 3);
    CHECK(frames[0].size() == frame0);
    CHECK(frames[1].size() == 24 + 8);  // the thin packet is gone
    CHECK(frames[2].size() == 8);
    WalkResult r;
    auto packets = walk_all(frames[1].data(), frames[1].size(), &r);
    CHECK(packets.size() == 2 && packets[0].opcode == static_cast<uint16_t>(GpuOpcode::ClearColor));
}

void test_digest() {
    // Reference value computed by tools/replay/replay.html's digest code on the same pixels.
    uint8_t px[3 * 2 * 4];
    for (size_t i = 0; i < sizeof px; ++i) px[i] = static_cast<uint8_t>((i * 37 + 11) & 255);
    CHECK(replay_digest(px, 3, 2) == "1876ef7b336afd4d");

    std::vector<uint8_t> img(8 * 8 * 4, 0);
    // Sampled pixels are (0,0), (4,0), (0,4), (4,4); alpha does not count.
    img[3] = 255;                       // (0,0): alpha only -> black
    img[(0 * 8 + 4) * 4 + 1] = 10;      // (4,0)
    img[(4 * 8 + 4) * 4 + 1] = 10;      // (4,4): same colour
    img[(1 * 8 + 1) * 4] = 99;          // not sampled
    const SampledStats s = replay_sampled_stats(img.data(), 8, 8);
    CHECK(s.total == 4 && s.non_black == 2 && s.distinct == 2);
}

}  // namespace

// ---- milestone 1 (m1_model.h) ----

void test_shader_payloads() {
    // parseHashOnlyShaderPayload
    CHECK(parse_hash_only_shader_payload("0x006d0f6d4b911457") == 0x006d0f6d4b911457ull);
    CHECK(parse_hash_only_shader_payload("hash:0xFF") == 0xffull);
    CHECK(parse_hash_only_shader_payload("WGPK : 12ab") == 0x12abull);
    CHECK(parse_hash_only_shader_payload("0123456789abcdef") == 0x0123456789abcdefull);
    CHECK(!parse_hash_only_shader_payload("0123456789abcde"));  // bare hex needs exactly 16 digits
    CHECK(!parse_hash_only_shader_payload("0x"));
    CHECK(!parse_hash_only_shader_payload("0x12345678901234567"));  // 17 digits
    CHECK(!parse_hash_only_shader_payload("@vertex fn vs_main() {}"));
    CHECK(!parse_hash_only_shader_payload(""));
    CHECK(trim_view("  \t x \n") == "x");

    // Entry points: comments are ignored by the declared-entry scan, not by the recorded one.
    const std::string code =
        "// @vertex fn commented() {}\n"
        "/* @vertex fn block() {} */\n"
        "@group(0) @binding(0) var<uniform> u: vec4f;\n"
        "@vertex\nfn vs_other(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return u; }\n"
        "@fragment @must_use fn fs_main() -> @location(0) vec4f { return u; }\n"
        "@vertex @invariant(x) fn vs_main() -> @builtin(position) vec4f { return u; }\n";
    const auto vs = find_wgsl_stage_entry_points(code, "vertex");
    CHECK(vs.size() == 2 && vs[0] == "vs_other" && vs[1] == "vs_main");
    CHECK((find_wgsl_stage_entry_points(code, "fragment") == std::vector<std::string>{"fs_main"}));
    CHECK(find_wgsl_stage_entry_points(code, "compute").empty());
    CHECK(extract_wgsl_entry_point(code, "vertex") == std::string("commented"));  // regex over raw text
    CHECK(extract_wgsl_entry_point("fn helper() {}\n@compute fn cs() {}", "") == std::string("helper"));
    CHECK(!extract_wgsl_entry_point("", "vertex"));
    // resolveShaderEntryPoint: the default name wins among several; else the explicit one when
    // declared; else the first declared.
    CHECK(resolve_shader_entry_point(code, std::string("vs_other"), "vertex") == "vs_other");
    CHECK(resolve_shader_entry_point(code, std::string("commented"), "vertex") == "vs_main");
    CHECK(resolve_shader_entry_point("@vertex fn only() {}", std::nullopt, "vertex") == "only");
    CHECK(resolve_shader_entry_point("", std::nullopt, "compute") == "cs_main");
    CHECK(resolve_shader_entry_point("", std::string("custom"), "fragment") == "custom");
    // All cached stage resolutions match the old individual path for alternate-stage reuse,
    // comments, absent stages and explicit names that do or do not exist in this module.
    for (const std::string& source : {code, std::string{}, std::string("@compute fn custom() {}"),
                                      std::string("/* @fragment fn ignored() {} */ @vertex fn v() {}")}) {
        for (const std::optional<std::string>& explicit_ep : {std::optional<std::string>{},
                                                               std::optional<std::string>{"vs_other"},
                                                               std::optional<std::string>{"bad-name"}}) {
            const auto all = resolve_all_shader_entry_points(source, explicit_ep);
            CHECK(all[0] == resolve_shader_entry_point(source, explicit_ep, "vertex"));
            CHECK(all[1] == resolve_shader_entry_point(source, explicit_ep, "fragment"));
            CHECK(all[2] == resolve_shader_entry_point(source, explicit_ep, "compute"));
        }
    }
    CHECK(wgsl_declares_group0("@group( 0 ) @binding(1) var s: sampler;"));
    CHECK(!wgsl_declares_group0("@group(1) @binding(0) var s: sampler;"));
    CHECK(strip_wgsl_comments("a /* b /* c */ d */ e // f\ng") == "a    e \ng");
}

void test_pack() {
    const std::string a = "@vertex fn vs_main() {}", b = "@fragment fn fs_main() {}";
    std::vector<uint8_t> pack = {'W', 'G', 'P', 'K', 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0};
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) pack.push_back(static_cast<uint8_t>(v >> (8 * i))); };
    auto u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) pack.push_back(static_cast<uint8_t>(v >> (8 * i))); };
    const uint32_t data_start = 16 + 2 * 20;
    u64(0x1111); pack.push_back(1); pack.insert(pack.end(), 3, 0); u32(data_start); u32(static_cast<uint32_t>(a.size()));
    u64(0x2222); pack.push_back(2); pack.insert(pack.end(), 3, 0); u32(data_start + static_cast<uint32_t>(a.size()));
    u32(static_cast<uint32_t>(b.size()));
    pack.insert(pack.end(), a.begin(), a.end());
    pack.insert(pack.end(), b.begin(), b.end());
    const std::string path_str = pg6_test::scratch_path("test_native_exec_model.wgsl.pack");
    const char* path = path_str.c_str();
    FILE* f = std::fopen(path, "wb");
    CHECK(f != nullptr);
    if (!f) return;
    std::fwrite(pack.data(), 1, pack.size(), f);
    std::fclose(f);
    {
        WgslPack p;
        std::string err;
        CHECK(p.load(path, &err));
        CHECK(p.size() == 2 && p.has(0x1111) && p.has(0x2222) && !p.has(0x3333));
        CHECK(p.get(0x2222) == b);
        CHECK(p.get(0x1111) == a);
        CHECK(!p.get(0x3333));
        WgslPack bad;
        CHECK(!bad.load("test_native_exec_model.does-not-exist", &err));
    }
    std::remove(path);

    // WGPK v2 (merged packs): 24-byte entries {hash, stage, pad, length u32, offset u64}; the live run
    // logged shader_pack_hits 0 because the executor's own loader accepted v1 only.
    std::vector<uint8_t> v2 = {'W', 'G', 'P', 'K', 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0};
    auto w32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) v2.push_back(static_cast<uint8_t>(v >> (8 * i))); };
    auto w64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) v2.push_back(static_cast<uint8_t>(v >> (8 * i))); };
    const uint64_t ds2 = 16 + 2 * 24;
    w64(0x1111); v2.push_back(1); v2.insert(v2.end(), 3, 0); w32(static_cast<uint32_t>(a.size())); w64(ds2);
    w64(0x2222); v2.push_back(2); v2.insert(v2.end(), 3, 0); w32(static_cast<uint32_t>(b.size())); w64(ds2 + a.size());
    v2.insert(v2.end(), a.begin(), a.end());
    v2.insert(v2.end(), b.begin(), b.end());
    const std::string path2_str = pg6_test::scratch_path("test_native_exec_model_v2.wgsl.pack");
    const char* path2 = path2_str.c_str();
    FILE* f2 = std::fopen(path2, "wb");
    CHECK(f2 != nullptr);
    if (!f2) return;
    std::fwrite(v2.data(), 1, v2.size(), f2);
    std::fclose(f2);
    {
        WgslPack p;
        std::string err;
        CHECK(p.load(path2, &err));
        CHECK(p.size() == 2 && p.has(0x1111) && p.has(0x2222));
        CHECK(p.get(0x2222) == b);
        CHECK(p.get(0x1111) == a);
    }
    std::remove(path2);

    // Both native pack loading formats reject all reserved bytes without exposing
    // earlier entries of the rejected file. A v3 artifact is never loaded here.
    const std::string invalid_path_str = pg6_test::scratch_path("test_native_exec_model_invalid.pack");
    const char* invalid_path = invalid_path_str.c_str();
    for (const auto& valid : {pack, v2}) {
        for (size_t reserved = 9; reserved < 12; ++reserved) {
            auto invalid = valid;
            // Corrupt the second entry to catch partial-index publication.
            const size_t entry_bytes = invalid[4] == 1 ? 20 : 24;
            invalid[16 + entry_bytes + reserved] = 1;
            FILE* out = std::fopen(invalid_path, "wb");
            CHECK(out != nullptr);
            if (!out) return;
            std::fwrite(invalid.data(), 1, invalid.size(), out);
            std::fclose(out);
            WgslPack rejected;
            std::string err;
            CHECK(!rejected.load(invalid_path, &err));
            CHECK(!rejected.loaded() && rejected.size() == 0);
        }
    }
    auto v3 = v2; v3[4] = 3;
    FILE* out = std::fopen(invalid_path, "wb");
    CHECK(out != nullptr);
    if (!out) return;
    std::fwrite(v3.data(), 1, v3.size(), out);
    std::fclose(out);
    WgslPack rejected;
    std::string err;
    CHECK(!rejected.load(invalid_path, &err));
    CHECK(!rejected.loaded() && rejected.size() == 0);
    std::remove(invalid_path);
}

void test_formats() {
    CHECK(std::string(format_info(22).name) == "rgba8unorm" && std::string(format_info(62).name) == "bc7-rgba-unorm");
    CHECK(std::string(format_info(63).name) == "bc7-rgba-unorm-srgb" && std::string(format_info(49).name) == "depth32float-stencil8");
    CHECK(format_info(62).compressed && format_info(62).block_w == 4 && format_info(62).bytes == 16);
    CHECK(format_info(50).bytes == 8 && format_info(43).bytes == 16 && format_info(1).bytes == 1);
    CHECK(!format_valid(0) && format_valid(63) && !format_valid(64));
    CHECK(format_is_bc(50) && format_is_bc(63) && !format_is_bc(49));
    CHECK(format_is_srgb(23) && format_is_srgb(63) && !format_is_srgb(22));
    CHECK(format_is_depth(46) && format_is_depth(49) && !format_is_depth(44) && format_is_depth_or_stencil(44));
    CHECK(format_is_float32(43) && !format_is_float32(40));
    CHECK(format_is_integer(25) && format_is_integer(30) && !format_is_integer(31) && !format_is_integer(22));
    CHECK(srgb_sibling(22) == 23 && srgb_sibling(23) == 22 && srgb_sibling(62) == 63 && srgb_sibling(40) == 0);
    CHECK(v1_format_code(5) == 62 && v1_format_code(3) == 46 && v1_format_code(99) == 22);
    // resolveCompatibleViewFormats
    bool added = false;
    auto v = resolve_compatible_view_formats(22, {}, &added);
    CHECK((v == std::vector<uint8_t>{23}) && added);
    v = resolve_compatible_view_formats(22, {22, 40, 23, 22}, &added);
    CHECK((v == std::vector<uint8_t>{22, 23}) && !added);
    CHECK(resolve_compatible_view_formats(40, {40, 22}).size() == 1);
    CHECK(resolve_compatible_view_formats(40, {}).empty());
    // Mips and samples
    CHECK(max_mip_levels(256, 64, 1, 1) == 9 && max_mip_levels(8, 8, 32, 2) == 6 && max_mip_levels(5, 5, 1, 0) == 1);
    CHECK(clamp_mip_levels(0, 16, 16, 1, 1) == 1 && clamp_mip_levels(99, 16, 16, 1, 1) == 5);
    CHECK(clamp_sample_count(4, 1, 1, 1) == 4 && clamp_sample_count(4, 2, 1, 1) == 1 && clamp_sample_count(4, 1, 2, 1) == 1);
    CHECK(mip_dimension(100, 0) == 100 && mip_dimension(100, 3) == 12 && mip_dimension(1, 5) == 1 && mip_dimension(8, 40) == 1);
}

void test_write_texture_plan() {
    TextureGeometry g;
    g.width = 64;
    g.height = 64;
    g.mips = 7;
    g.format = 22;  // rgba8unorm
    WriteTextureArgs a;
    a.width = 64; a.height = 64; a.data_len = 64 * 64 * 4;
    // No pitch sent: inferred from the data length, rows_per_image only for multi-slice uploads.
    WriteTexturePlan p = plan_write_texture(a, g);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.bytes_per_row == 256 && p.rows_per_image == 0);
    CHECK(p.width == 64 && p.height == 64 && p.depth == 1);
    // Explicit pitch and rows per image.
    a.bytes_per_row = 512; a.rows_per_image = 64; a.data_len = 512 * 64;
    p = plan_write_texture(a, g);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.bytes_per_row == 512 && p.rows_per_image == 64);
    // A region past the mip bounds is clamped (mip 1 is 32x32).
    a = WriteTextureArgs{};
    a.mip = 1; a.ox = 16; a.width = 64; a.height = 64; a.data_len = 64 * 64 * 4; a.bytes_per_row = 256;
    p = plan_write_texture(a, g);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.clamped && p.width == 16 && p.height == 32 && p.mip == 1);
    // Mip out of range / origin outside the mip / empty region.
    a.mip = 7;
    CHECK(plan_write_texture(a, g).status == WriteTexturePlan::Status::BadMip);
    a.mip = 1; a.ox = 40;
    CHECK(plan_write_texture(a, g).status == WriteTexturePlan::Status::Skip);
    a = WriteTextureArgs{};
    CHECK(plan_write_texture(a, g).status == WriteTexturePlan::Status::Skip);

    // BC7 4x4 tail mip of an 8x8 texture: the copy extent is one 4x4 block, 16 bytes per row.
    TextureGeometry bc;
    bc.width = 8; bc.height = 8; bc.mips = 4; bc.format = 62;
    a = WriteTextureArgs{};
    a.mip = 2; a.width = 2; a.height = 2; a.bytes_per_row = 16; a.rows_per_image = 2; a.data_len = 16;
    p = plan_write_texture(a, bc);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.width == 4 && p.height == 4 && p.bytes_per_row == 16);
    CHECK(p.rows_per_image == 1);  // one block row
    // Compressed, no pitch sent: derived from the data (2x2 blocks of 16 bytes = 32 bytes per row).
    a = WriteTextureArgs{};
    a.width = 8; a.height = 8; a.data_len = 64;
    p = plan_write_texture(a, bc);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.bytes_per_row == 32);
    // A compressed pitch below one row of blocks is an error.
    a.bytes_per_row = 16; a.data_len = 128;
    CHECK(plan_write_texture(a, bc).status == WriteTexturePlan::Status::BadRowBytes);
    // 1D (promoted) textures: height 0 means 1.
    TextureGeometry one;
    one.width = 256; one.height = 1; one.dimension = 1; one.requested_1d = true; one.format = 9;  // r16float
    a = WriteTextureArgs{};
    a.width = 256; a.height = 0; a.data_len = 512;
    p = plan_write_texture(a, one);
    CHECK(p.status == WriteTexturePlan::Status::Write && p.height == 1 && p.width == 256);
}

void test_clamps() {
    // clampViewportToTarget: inside, partly outside, depth range swap, no target.
    Viewport v{0, 0, 1280, 720, 0, 1};
    Viewport c = clamp_viewport_to_target(v, 1920, 1080);
    CHECK(c.x == 0 && c.width == 1280 && c.height == 720 && c.min_depth == 0 && c.max_depth == 1);
    v = Viewport{-10, 100, 4000, 4000, 0.9, 0.1};
    c = clamp_viewport_to_target(v, 1920, 1080);
    CHECK(c.x == 0 && c.y == 100 && c.width == 1920 && c.height == 980 && c.min_depth == 0.1 && c.max_depth == 0.9);
    v = Viewport{5, 5, std::nan(""), 10, 0, 1};
    c = clamp_viewport_to_target(v, 0, 0);
    CHECK(c.x == 5 && c.width == 0 && c.height == 10);
    // clampScissorToTarget
    Rect r = clamp_scissor_to_target(10, 10, 100, 100, 640, 480);
    CHECK(r.x == 10 && r.width == 100 && r.height == 100);
    r = clamp_scissor_to_target(600, 400, 100, 100, 640, 480);
    CHECK(r.x == 600 && r.width == 40 && r.y == 400 && r.height == 80);
    r = clamp_scissor_to_target(700, 10, 5, 5, 640, 480);
    CHECK(r.x == 640 && r.width == 0);
    r = clamp_scissor_to_target(1, 2, 3, 4, 0, 0);
    CHECK(r.x == 1 && r.width == 3 && r.height == 4);
}

// ---- milestone 2: read-backs and v1 pipeline rules (m2_model.h) ----

Packet readback_packet(std::vector<uint8_t>& storage, GpuOpcode op, const void* payload, uint32_t bytes) {
    gpu::CommandEncoder enc;
    enc.emit_packet(op, payload, bytes);
    storage.assign(enc.data(), enc.data() + enc.size());
    auto v = walk_all(storage.data(), storage.size());
    return v.empty() ? Packet{} : v[0];
}

void test_readback_decode() {
    GpuReadbackBufferPayload b{};
    b.seq = 7;
    b.buffer_id = 11;
    b.src_offset = 5;
    b.size = 6;
    b.dst_addr = 0x1000;
    b.done_addr = 0x2000;
    std::vector<uint8_t> st;
    Packet p = readback_packet(st, GpuOpcode::ReadbackBuffer, &b, sizeof b);
    auto r = decode_readback(p);
    CHECK(r && r->kind == ReadbackRequest::Kind::Buffer && r->seq == 7 && r->id == 11);
    CHECK(r && r->src_offset == 5 && r->size == 6 && r->dst_addr == 0x1000 && r->done_addr == 0x2000);

    GpuReadbackTexturePayload t{};
    t.seq = 8;
    t.texture_id = 12;
    t.mip_level = 1;
    t.origin_x = 2;
    t.origin_y = 3;
    t.origin_z = 4;
    t.width = 5;
    t.height = 6;
    t.depth_or_layers = 7;
    t.bytes_per_row = 8;
    t.rows_per_image = 9;
    t.dst_addr = 0x3000;
    t.done_addr = 0x4000;
    t.dst_size = 99;
    p = readback_packet(st, GpuOpcode::ReadbackTexture, &t, sizeof t);
    r = decode_readback(p);
    CHECK(r && r->kind == ReadbackRequest::Kind::Texture && r->id == 12 && r->mip_level == 1);
    CHECK(r && r->origin_x == 2 && r->origin_y == 3 && r->origin_z == 4 && r->width == 5 && r->height == 6);
    CHECK(r && r->depth_or_layers == 7 && r->bytes_per_row == 8 && r->rows_per_image == 9);
    CHECK(r && r->dst_addr == 0x3000 && r->done_addr == 0x4000 && r->size == 99);

    // Truncated payloads are the worker's validation error (nullopt).
    p = readback_packet(st, GpuOpcode::ReadbackBuffer, &b, sizeof b - 1);
    CHECK(!decode_readback(p));
    p = readback_packet(st, GpuOpcode::ReadbackTexture, &t, sizeof t - 1);
    CHECK(!decode_readback(p));
    p = readback_packet(st, GpuOpcode::Nop, &b, sizeof b);
    CHECK(!decode_readback(p));
}

void test_readback_layout() {
    // Buffer: the copy starts at the 4-aligned offset below src_offset and ends 4-aligned.
    ReadbackRequest b;
    b.kind = ReadbackRequest::Kind::Buffer;
    b.src_offset = 5;
    b.size = 6;
    ReadbackLayout l = readback_staging_layout(b);
    CHECK(l.valid && l.copy_offset == 4 && l.skip == 1 && l.staging_size == 8);
    b.src_offset = 8;
    b.size = 8;
    l = readback_staging_layout(b);
    CHECK(l.copy_offset == 8 && l.skip == 0 && l.staging_size == 8);
    b.size = 0;
    l = readback_staging_layout(b);
    CHECK(l.staging_size == 4);  // Math.max(4, ...)
    b.src_offset = uint64_t{1} << 60;
    CHECK(!readback_staging_layout(b).valid);

    // Texture: 2x2 rgba8 into a guest footprint of pitch 16 (24 bytes in all): rows of 8 bytes.
    ReadbackRequest t;
    t.kind = ReadbackRequest::Kind::Texture;
    t.width = 2;
    t.height = 2;
    t.depth_or_layers = 1;
    t.bytes_per_row = 16;
    t.rows_per_image = 2;
    t.size = 24;
    l = readback_staging_layout(t);
    CHECK(l.valid && l.rows == 2 && l.depth == 1 && l.row_bytes == 8);
    CHECK(l.staging_row == 256 && l.staging_rows_per_image == 2 && l.staging_size == 512);
    auto pieces = readback_pieces(t, l);
    CHECK(pieces.size() == 2);
    CHECK(pieces.size() == 2 && pieces[0].dst_offset == 0 && pieces[0].src_offset == 0 && pieces[0].length == 8);
    CHECK(pieces.size() == 2 && pieces[1].dst_offset == 16 && pieces[1].src_offset == 256 && pieces[1].length == 8);

    // A block-compressed region reads 4-row blocks: 8x8 bc7 = 2 block rows of 2 blocks (32 bytes).
    t.width = 8;
    t.height = 8;
    t.bytes_per_row = 32;
    t.rows_per_image = 2;
    t.size = 32 * 2;
    l = readback_staging_layout(t, readback_block_height(62, false));
    CHECK(l.rows == 2 && l.row_bytes == 32);
    CHECK(readback_block_height(62, false) == 4 && readback_block_height(62, true) == 1 && readback_block_height(22, false) == 1);
    // 3D: two slices, rows_per_image 3 (one more than the 2 rows read).
    t.width = 2;
    t.height = 2;
    t.depth_or_layers = 2;
    t.bytes_per_row = 16;
    t.rows_per_image = 3;
    t.size = (1 * 3 + 1) * 16 + 8;
    l = readback_staging_layout(t);
    CHECK(l.row_bytes == 8 && l.staging_size == 256 * 2 * 2);
    pieces = readback_pieces(t, l);
    CHECK(pieces.size() == 4 && pieces[2].dst_offset == 3 * 16 && pieces[2].src_offset == 2 * 256);
    // A footprint pitch smaller than the row, or a size that cuts the last row: nothing / what fits.
    t.bytes_per_row = 4;
    t.size = (1 * 3 + 1) * 4 + 8;
    l = readback_staging_layout(t);
    CHECK(readback_pieces(t, l).empty());  // row_bytes (8) > pitch
    t.bytes_per_row = 16;
    t.rows_per_image = 3;
    t.size = (1 * 3 + 1) * 16 + 4;  // the last row's 8 bytes do not fit: row_bytes = 4 < the copy
    l = readback_staging_layout(t);
    CHECK(l.row_bytes == 4);
}

void test_readback_deliver() {
    std::vector<uint8_t> mem(256, 0xEE);
    std::memset(mem.data(), 0, 8);  // two counters
    GuestMemory gm;
    gm.base = mem.data();
    gm.size = mem.size();

    ReadbackRequest b;
    b.kind = ReadbackRequest::Kind::Buffer;
    b.src_offset = 5;
    b.size = 6;
    b.dst_addr = 64;
    b.done_addr = 0;
    const ReadbackLayout l = readback_staging_layout(b);
    const uint8_t staged[8] = {10, 11, 12, 13, 14, 15, 16, 17};  // bytes [4, 12) of the buffer
    CHECK(deliver_readback(gm, b, l, staged, sizeof staged));
    const uint8_t want[6] = {11, 12, 13, 14, 15, 16};  // bytes [5, 11)
    CHECK(std::memcmp(mem.data() + 64, want, 6) == 0);
    CHECK(mem[63] == 0xEE && mem[70] == 0xEE);
    uint32_t counter;
    std::memcpy(&counter, mem.data(), 4);
    CHECK(counter == 1);

    // A failed copy (no mapped bytes) writes nothing and still advances the counter.
    CHECK(!deliver_readback(gm, b, l, nullptr, 0));
    std::memcpy(&counter, mem.data(), 4);
    CHECK(counter == 2);

    // A destination outside the memory: no data, counter advances. An unaligned or outside counter
    // does not move.
    ReadbackRequest far = b;
    far.dst_addr = 255;
    far.done_addr = 4;
    CHECK(!deliver_readback(gm, far, l, staged, sizeof staged));
    std::memcpy(&counter, mem.data() + 4, 4);
    CHECK(counter == 1);
    far.dst_addr = 64;
    far.done_addr = 6;
    CHECK(deliver_readback(gm, far, l, staged, sizeof staged));
    std::memcpy(&counter, mem.data() + 4, 4);
    CHECK(counter == 1);
    far.done_addr = 254;  // 4 bytes do not fit
    CHECK(deliver_readback(gm, far, l, staged, sizeof staged));
    far.dst_addr = ~uint64_t{0} - 2;  // address arithmetic must not wrap
    CHECK(!deliver_readback(gm, far, l, staged, sizeof staged));

    // Nothing attached: nothing at all happens (the worker's `!memory`).
    CHECK(!GuestMemory{}.attached());
    std::memcpy(&counter, mem.data(), 4);
    CHECK(!deliver_readback(GuestMemory{}, b, l, staged, sizeof staged));
    uint32_t after;
    std::memcpy(&after, mem.data(), 4);
    CHECK(after == counter);

    // Host-address mode: dst_addr / done_addr are absolute pointers (the native ReadbackGate's).
    std::vector<uint8_t> host(32, 0xEE);
    uint32_t done = 0;
    GuestMemory abs;
    abs.host_addresses = true;
    ReadbackRequest h = b;
    h.dst_addr = reinterpret_cast<uintptr_t>(host.data());
    h.done_addr = reinterpret_cast<uintptr_t>(&done);
    CHECK(abs.attached());
    CHECK(deliver_readback(abs, h, l, staged, sizeof staged));
    CHECK(std::memcmp(host.data(), want, 6) == 0 && host[6] == 0xEE && done == 1);

    // Texture rows are repacked into the guest pitch; a short mapped range copies what exists.
    ReadbackRequest t;
    t.kind = ReadbackRequest::Kind::Texture;
    t.width = 2;
    t.height = 2;
    t.depth_or_layers = 1;
    t.bytes_per_row = 16;
    t.rows_per_image = 2;
    t.size = 24;
    t.dst_addr = 128;
    t.done_addr = 8;
    std::memset(mem.data() + 8, 0, 4);
    const ReadbackLayout tl = readback_staging_layout(t);
    std::vector<uint8_t> tstage(tl.staging_size, 0);
    for (int i = 0; i < 8; ++i) tstage[i] = static_cast<uint8_t>(1 + i);
    for (int i = 0; i < 8; ++i) tstage[256 + i] = static_cast<uint8_t>(9 + i);
    CHECK(deliver_readback(gm, t, tl, tstage.data(), tstage.size()));
    for (int i = 0; i < 8; ++i) CHECK(mem[128 + i] == 1 + i && mem[144 + i] == 9 + i);
    CHECK(mem[136] == 0xEE && mem[143] == 0xEE);
    std::memcpy(&counter, mem.data() + 8, 4);
    CHECK(counter == 1);
}

void test_v1_vertex_layout() {
    CHECK(!plan_v1_vertex_layout(0).has_buffer);
    auto l = plan_v1_vertex_layout(4);
    CHECK(l.has_buffer && l.stride == 4 && l.components == 1);
    l = plan_v1_vertex_layout(8);
    CHECK(l.components == 2);
    l = plan_v1_vertex_layout(11);
    CHECK(l.components == 2);
    l = plan_v1_vertex_layout(12);
    CHECK(l.components == 3);
    l = plan_v1_vertex_layout(24);
    CHECK(l.stride == 24 && l.components == 3);
}

static void test_negotiated_limits() {
    const LimitSpec& tex = kOptionalLimitSpecs[0];  // maxSampledTexturesPerShaderStage: 16 / cap 256
    CHECK(!negotiated_limit(tex, 16));              // at the default: nothing requested
    CHECK(!negotiated_limit(tex, 8));
    CHECK(negotiated_limit(tex, 17) == 17u);
    CHECK(negotiated_limit(tex, 1000000) == 256u);  // capped
    const LimitSpec& buf = kOptionalLimitSpecs[6];  // maxBufferSize: 256 MiB / cap 1 GiB
    CHECK(!negotiated_limit(buf, 256ull << 20));
    CHECK(negotiated_limit(buf, 4ull << 30) == (1ull << 30));
    CHECK(negotiated_limit(buf, 512ull << 20) == (512ull << 20));
    CHECK(kOptionalLimitCount == 23);
    const LimitSpec& t2d = kOptionalLimitSpecs[10];  // maxTextureDimension2D: 8192 / cap 16384
    CHECK(std::string(t2d.name) == "maxTextureDimension2D");
    CHECK(!negotiated_limit(t2d, 8192));
    CHECK(negotiated_limit(t2d, 16384) == 16384u);
    CHECK(negotiated_limit(t2d, 32768) == 16384u);
    CHECK(std::string(kOptionalLimitSpecs[9].name) == "maxTextureDimension1D");
    CHECK(std::string(kOptionalLimitSpecs[11].name) == "maxTextureDimension3D");
    CHECK(negotiated_limit(kOptionalLimitSpecs[12], 2048) == 2048u);  // maxTextureArrayLayers

    // Per-pass limits: asked for only above the WebGPU default, at the adapter's value up to the cap.
    const auto find = [](const char* name) -> const LimitSpec* {
        for (const LimitSpec& s : kOptionalLimitSpecs)
            if (std::string(s.name) == name) return &s;
        return nullptr;
    };
    const LimitSpec* bytes = find("maxColorAttachmentBytesPerSample");
    CHECK(bytes != nullptr);
    CHECK(!negotiated_limit(*bytes, 32));            // an adapter at the default asks for nothing
    CHECK(negotiated_limit(*bytes, 64) == 64u);      // the D3D12 cap: 5 x RGBA16F = 40 B/sample fits
    CHECK(negotiated_limit(*bytes, 4096) == 128u);   // capped
    const LimitSpec* att = find("maxColorAttachments");
    CHECK(att != nullptr && !negotiated_limit(*att, 8) && negotiated_limit(*att, 10) == 10u);
    const LimitSpec* groups = find("maxBindGroups");
    CHECK(groups != nullptr && !negotiated_limit(*groups, 4) && negotiated_limit(*groups, 8) == 8u);
    const LimitSpec* inter = find("maxInterStageShaderVariables");
    CHECK(inter != nullptr && !negotiated_limit(*inter, 16) && negotiated_limit(*inter, 28) == 28u);
    CHECK(find("maxVertexBuffers") && find("maxVertexAttributes") && find("maxDynamicUniformBuffersPerPipelineLayout"));
    // Index order mirrors the supported[] / required_limits mapping in native_executor.cpp.
    CHECK(std::string(kOptionalLimitSpecs[13].name) == "maxColorAttachments");
    CHECK(std::string(kOptionalLimitSpecs[14].name) == "maxColorAttachmentBytesPerSample");
    CHECK(std::string(kOptionalLimitSpecs[22].name) == "maxComputeWorkgroupSizeY");
}


void test_layout_remap() {
    // parseWgslGroup0Bindings: comments stripped, both attribute orders, usage filter, kinds.
    const char* wgsl = R"(
// @group(0) @binding(9) var<uniform> commented: vec4<f32>;
@group(0) @binding(0) var<uniform> u: Params;
@binding(1) @group(0) var<storage, read> ro: array<f32>;
@group(0) @binding(2) var<storage, read_write> rw: array<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var cmp: sampler_comparison;
@group(0) @binding(5) var t2: texture_2d<f32>;
@group(0) @binding(6) var tu: texture_2d_array<u32>;
@group(0) @binding(7) var td: texture_depth_multisampled_2d;
@group(0) @binding(8) var st: texture_storage_3d<rgba16float, write>;
@group(0) @binding(10) var unused: texture_cube<f32>;
@group(1) @binding(0) var<uniform> other: Params;
@vertex fn vs_main() -> @builtin(position) vec4<f32> {
  let a = u.x + ro[0] + rw[0] + textureSample(t2, smp, vec2<f32>(0.0)).x;
  let b = textureLoad(tu, vec2<i32>(0), 0, 0).x; let c = textureLoad(td, vec2<i32>(0), 0);
  let d = textureSampleCompare(t2, cmp, vec2<f32>(0.0), 0.5); textureStore(st, vec3<i32>(0), vec4<f32>(0.0));
  return vec4<f32>(0.0);
})";
    const auto b = parse_wgsl_group0_bindings(wgsl);
    CHECK(b.size() == 9);
    if (b.size() == 9) {
        CHECK(b[0].binding == 0 && b[0].kind == WgslBindingKind::Uniform);
        CHECK(b[1].kind == WgslBindingKind::ReadOnlyStorage);
        CHECK(b[2].kind == WgslBindingKind::Storage);
        CHECK(b[3].kind == WgslBindingKind::Sampler && !b[3].comparison);
        CHECK(b[4].kind == WgslBindingKind::Sampler && b[4].comparison);
        CHECK(b[5].kind == WgslBindingKind::Texture && b[5].view_dim == 2 && b[5].sample_type == WgslSampleType::Float);
        CHECK(b[6].view_dim == 3 && b[6].sample_type == WgslSampleType::Uint);
        CHECK(b[7].sample_type == WgslSampleType::Depth && b[7].multisampled);
        CHECK(b[8].kind == WgslBindingKind::StorageTexture && b[8].view_dim == 6 && b[8].storage_format == "rgba16float");
    }
    // No function: every declaration counts (the worker's `hasFunction` false branch).
    CHECK(parse_wgsl_group0_bindings("@group(0) @binding(3) var<uniform> z: vec4<f32>;").size() == 1);
    CHECK(parse_wgsl_group0_bindings("@group(1) @binding(3) var<uniform> z: vec4<f32>;").empty());
    CHECK(parse_wgsl_group0_bindings("").empty());
    // A name used only as a member (`.u`) or inside another identifier is not a reference.
    CHECK(parse_wgsl_group0_bindings("@group(0) @binding(0) var<uniform> u: P;\nfn f() { let a = x.u + uu + u_; }").empty());

    // merge: vertex first, a fragment `storage` upgrades a vertex `read-only-storage`.
    std::vector<WgslBinding> vs(2), fs(2);
    vs[0].binding = 0; vs[0].kind = WgslBindingKind::ReadOnlyStorage;
    vs[1].binding = 2; vs[1].kind = WgslBindingKind::Uniform;
    fs[0].binding = 0; fs[0].kind = WgslBindingKind::Storage;
    fs[1].binding = 1; fs[1].kind = WgslBindingKind::Sampler;
    const auto m = merge_wgsl_group0_bindings(vs, fs);
    CHECK(m.size() == 3 && m[0].binding == 0 && m[0].kind == WgslBindingKind::Storage && m[1].binding == 1);

    // explicit layout compatibility
    std::vector<WgslBinding> need(2);
    need[0].binding = 0; need[0].kind = WgslBindingKind::ReadOnlyStorage;
    need[1].binding = 1; need[1].kind = WgslBindingKind::Sampler;
    std::vector<Group0LayoutEntry> have = {{0, 0, 1}, {1, 1, 0}};
    CHECK(!explicit_layout_compatible(&have, need));  // a read-write layout entry does not serve read-only (Dawn)
    have[0].subtype = 2;
    CHECK(explicit_layout_compatible(&have, need));
    have[0].subtype = 0;  // uniform
    CHECK(!explicit_layout_compatible(&have, need));
    CHECK(explicit_layout_compatible(nullptr, need));
    CHECK(explicit_layout_compatible(&have, {}));
    have = {{0, 0, 2}};
    CHECK(!explicit_layout_compatible(&have, need));  // binding 1 missing
    {
        // texture sample types: a depth shader binding on a float layout needs the remap path
        std::vector<WgslBinding> tex(1);
        tex[0].binding = 3; tex[0].kind = WgslBindingKind::Texture;
        std::vector<Group0LayoutEntry> tl = {{3, 2, 0}};
        tex[0].sample_type = WgslSampleType::Depth;
        CHECK(!explicit_layout_compatible(&tl, tex));
        tl[0].subtype = 2;
        CHECK(explicit_layout_compatible(&tl, tex));
        tex[0].sample_type = WgslSampleType::Float;  // float shader binding accepts a depth layout
        CHECK(explicit_layout_compatible(&tl, tex));
        tl[0].subtype = 4;
        CHECK(!explicit_layout_compatible(&tl, tex));
        tex[0].sample_type = WgslSampleType::Uint;
        CHECK(explicit_layout_compatible(&tl, tex));
        tl[0].subtype = 0;
        CHECK(!explicit_layout_compatible(&tl, tex));
    }
    {
        // storage texture formats: an explicit RGBA8Unorm layout must NOT serve an RGBA16Float shader
        std::vector<WgslBinding> st(1);
        st[0].binding = 9;
        st[0].kind = WgslBindingKind::StorageTexture;
        st[0].storage_format = "rgba16float";
        std::vector<Group0LayoutEntry> sl = {{9, 3, 0, /*storage_format=*/22}};  // Rgba8Unorm
        CHECK(!explicit_layout_compatible(&sl, st));
        sl[0].storage_format = 40;  // Rgba16Float
        CHECK(explicit_layout_compatible(&sl, st));
    }

    // texture sample types
    CHECK(texture_sample_type(22, true) == WgslSampleType::Float);
    CHECK(texture_sample_type(48, true) == WgslSampleType::Depth);
    CHECK(depth_sample_type_mismatch(0, 48) && depth_sample_type_mismatch(3, 48) && depth_sample_type_mismatch(4, 48));
    CHECK(!depth_sample_type_mismatch(1, 48) && !depth_sample_type_mismatch(2, 48));  // unfilterable-float / depth take it
    CHECK(depth_sample_type_mismatch(2, 22) && !depth_sample_type_mismatch(0, 22));
    // pick_depth_read(layout type, layout ms, format, aspect, samples, dim, float32_filterable)
    CHECK(pick_depth_read(0, false, 48, 0, 1, 1, true) == DepthRead::TwinF32);  // float entry, filterable r32float
    CHECK(pick_depth_read(0, false, 48, 0, 1, 1, false) == DepthRead::TwinF16);  // no float32-filterable: r16float
    CHECK(pick_depth_read(0, false, 48, 0, 4, 1, true) == DepthRead::TwinF32 && pick_depth_read(1, false, 48, 0, 4, 1, true) == DepthRead::TwinF32 &&
          pick_depth_read(2, false, 48, 0, 4, 1, true) == DepthRead::Dummy && pick_depth_read(4, false, 47, 2, 4, 1, true) == DepthRead::TwinStencilRG8);
    CHECK(pick_depth_read(0, true, 48, 0, 4, 1, true) == DepthRead::Direct);  // ms float entry is created unfilterable
    CHECK(pick_depth_read(1, true, 49, 1, 4, 1, false) == DepthRead::Direct &&
          pick_depth_read(2, false, 45, 0, 1, 1, false) == DepthRead::Direct);
    CHECK(pick_depth_read(4, false, 48, 0, 1, 1, true) == DepthRead::TwinU32);  // depth plane through uint: raw bits
    CHECK(pick_depth_read(3, false, 45, 1, 1, 1, true) == DepthRead::TwinS32);
    CHECK(pick_depth_read(3, true, 48, 0, 4, 1, true) == DepthRead::Dummy &&
          pick_depth_read(4, true, 48, 0, 4, 1, true) == DepthRead::Dummy);
    CHECK(pick_depth_read(4, false, 47, 2, 1, 1, true) == DepthRead::TwinStencilRG8);  // single-sample stencil: rg8uint twin
    CHECK(pick_depth_read(4, true, 49, 0, 4, 1, true) == DepthRead::StencilDirect);   // ms stencil: direct aspect view
    CHECK(pick_depth_read(4, false, 49, 1, 1, 1, true) == DepthRead::TwinU32);  // explicit depth aspect: depth bits
    CHECK(pick_depth_read(2, false, 47, 2, 1, 1, true) == DepthRead::Dummy &&
          pick_depth_read(0, false, 47, 2, 1, 1, true) == DepthRead::Dummy);
    CHECK(pick_depth_read(4, false, 48, 2, 1, 1, true) == DepthRead::Dummy);  // depth32float has no stencil plane
    CHECK(pick_depth_read(0, false, 22, 0, 1, 1, true) == DepthRead::Dummy &&
          pick_depth_read(0, false, 48, 0, 1, 2, true) == DepthRead::Dummy);
    // float_depth_twin_wanted: depth entry meets non-depth 2D texture (float/norm16/BC/int, single-sample or non-BC MSAA)
    CHECK(float_depth_twin_wanted(2, false, 16, 1, 1) && float_depth_twin_wanted(2, false, 9, 1, 1) &&
          float_depth_twin_wanted(2, false, 5, 1, 1) && float_depth_twin_wanted(2, false, 14, 1, 1) &&
          float_depth_twin_wanted(2, false, 50, 1, 1) && float_depth_twin_wanted(2, false, 16, 4, 1));
    CHECK(!float_depth_twin_wanted(0, false, 16, 1, 1) && !float_depth_twin_wanted(1, false, 16, 1, 1) &&
          !float_depth_twin_wanted(2, false, 48, 1, 1) && !float_depth_twin_wanted(2, false, 44, 1, 1) &&
          !float_depth_twin_wanted(2, true, 16, 4, 1) && !float_depth_twin_wanted(2, false, 50, 4, 1) &&
          !float_depth_twin_wanted(2, false, 16, 1, 2) && !float_depth_twin_wanted(2, false, 0, 1, 1));
    CHECK(std::string(float_depth_twin_wgsl()).find("@builtin(frag_depth) f32") != std::string::npos &&
          std::string(float_depth_twin_wgsl()).find("texture_2d<f32>") != std::string::npos);
    CHECK(depth_twin_wgsl(DepthRead::TwinU32, 48).find("bitcast<u32>(d)") != std::string::npos);
    CHECK(depth_twin_wgsl(DepthRead::TwinU32, 45).find("65535.0") != std::string::npos);
    CHECK(depth_twin_wgsl(DepthRead::TwinS32, 47).find("@location(0) i32") != std::string::npos &&
          depth_twin_wgsl(DepthRead::TwinS32, 47).find("bitcast<i32>(u32(round(d * 16777215.0)))") != std::string::npos);
    CHECK(depth_twin_wgsl(DepthRead::TwinStencilRG8, 47).find("@location(0) vec2<u32>") != std::string::npos &&
          depth_twin_wgsl(DepthRead::TwinStencilRG8, 47).find("vec2<u32>(s, s)") != std::string::npos);
    CHECK(texture_sample_type(25, true) == WgslSampleType::Uint);  // rgba8uint
    CHECK(texture_sample_type(26, true) == WgslSampleType::Sint);  // rgba8sint
    CHECK(texture_sample_type(44, true) == WgslSampleType::Uint);  // stencil8
    CHECK(texture_sample_type(43, true) == WgslSampleType::Float && texture_sample_type(43, false) == WgslSampleType::UnfilterableFloat);

    // picker: pass 0 prefers the exact kind, pass 1 relaxes buffers; dynamic offsets fold in.
    std::vector<RemapResource> av(4);
    av[0].binding = 5; av[0].kind = WgslBindingKind::Storage; av[0].buffer_usage = 0x80 | 0x40;
    av[0].buffer_total = 1024;
    av[1].binding = 6; av[1].kind = WgslBindingKind::Uniform; av[1].buffer_usage = 0x40;
    av[1].buffer_total = 1024; av[1].buffer_offset = 16; av[1].buffer_size = 512;
    av[1].has_dynamic_offset = true; av[1].dynamic_offset_index = 0;
    av[2].binding = 7; av[2].kind = WgslBindingKind::Texture; av[2].format = 22; av[2].view_dim = 2; av[2].multisampled = false;
    av[3].binding = 8; av[3].kind = WgslBindingKind::Sampler; av[3].comparison = false;
    std::vector<uint32_t> dyn = {256};
    RemapPicker pk(av, dyn, true);
    WgslBinding wu; wu.kind = WgslBindingKind::Uniform;
    PickResult r = pk.pick(wu);
    CHECK(r.kind == PickResult::Kind::Resource && r.index == 1 && r.folded && r.offset == 16 + 256 && r.size == 512);
    CHECK(!r.dyn_clamped);
    WgslBinding wr; wr.kind = WgslBindingKind::ReadOnlyStorage;
    r = pk.pick(wr);
    CHECK(r.kind == PickResult::Kind::Resource && r.index == 0 && !r.folded);  // storage serves read-only
    WgslBinding wt; wt.kind = WgslBindingKind::Texture; wt.sample_type = WgslSampleType::Depth;
    CHECK(pk.pick(wt).kind == PickResult::Kind::Dummy);  // a float texture does not serve a depth binding
    wt.sample_type = WgslSampleType::Float;
    CHECK(pk.pick(wt).index == 2);
    WgslBinding ws; ws.kind = WgslBindingKind::Sampler; ws.comparison = true;
    CHECK(pk.pick(ws).kind == PickResult::Kind::FallbackSampler);  // comparison mismatch: default sampler
    ws.comparison = false;
    CHECK(pk.pick(ws).index == 3);
    CHECK(pk.pick(wu).kind == PickResult::Kind::Dummy);  // all buffers used

    // dynamic offset clamping and out-of-bounds
    std::vector<RemapResource> one(1);
    one[0].binding = 0; one[0].kind = WgslBindingKind::Uniform; one[0].buffer_usage = 0x40;
    one[0].buffer_total = 300; one[0].buffer_size = 200;
    one[0].has_dynamic_offset = true;
    std::vector<uint32_t> d2 = {200};
    RemapPicker p2(one, d2, true);
    r = p2.pick(wu);
    CHECK(r.folded && r.dyn_clamped && r.offset == 200 && r.size == 100);
    std::vector<uint32_t> d3 = {300};
    RemapPicker p3(one, d3, true);
    r = p3.pick(wu);
    CHECK(r.kind == PickResult::Kind::Dummy && r.dyn_oob);

    // pick_binding: a buffer bound at the WGSL's number still needs the usage the binding reads it with
    std::vector<RemapResource> pb(1);
    pb[0].binding = 3; pb[0].kind = WgslBindingKind::Storage; pb[0].buffer_usage = 0x80 | 0x08;
    pb[0].buffer_total = 256;
    WgslBinding wb3; wb3.kind = WgslBindingKind::Uniform; wb3.binding = 3;
    RemapPicker pk3(pb, {}, true);
    CHECK(pk3.pick_binding(wb3).kind == PickResult::Kind::Dummy);  // storage-only buffer, uniform binding
    pb[0].buffer_usage = buffer_usage_with_uniform(0x80 | 0x08);
    RemapPicker pk4(pb, {}, true);
    CHECK(pk4.pick_binding(wb3).kind == PickResult::Kind::Resource);
    CHECK(buffer_usage_with_uniform(0x80 | 0x08) == (0x80 | 0x08 | 0x40));
    CHECK(buffer_usage_with_uniform(0x20) == 0x20);  // a vertex buffer stays as it is

    // synthesized layout entries for dummies
    WgslBinding sb; sb.kind = WgslBindingKind::StorageTexture; sb.storage_format = "r32float"; sb.view_dim = 2;
    const SynthLayoutEntry se = synth_layout_entry(sb);
    CHECK(se.kind == 3 && se.storage_format == format_code_by_name("r32float"));
    CHECK(synth_layout_entry(wu).min_binding_size == 4096);
}

void test_blit_model() {
    // Which stream formats need the blit (WgpuSwapchain isValidCanvasFormat).
    CHECK(is_canvas_format_code(22) && is_canvas_format_code(27) && is_canvas_format_code(40));
    CHECK(!is_blit_stream_format_code(22) && !is_blit_stream_format_code(27) && !is_blit_stream_format_code(40));
    CHECK(is_blit_stream_format_code(23) && is_blit_stream_format_code(28) && is_blit_stream_format_code(31) &&
          is_blit_stream_format_code(32) && is_blit_stream_format_code(36));
    CHECK(!is_blit_stream_format_code(0) && !is_blit_stream_format_code(44) && !is_blit_stream_format_code(45) &&
          !is_blit_stream_format_code(49) && !is_blit_stream_format_code(255));
    CHECK(!blit_needed(true, 64, 32, 64, 32));
    CHECK(blit_needed(false, 64, 32, 64, 32));
    CHECK(blit_needed(true, 64, 32, 128, 128));
    // --live-executor (headless): the offscreen canvas is the --window-size, the stream the same size, so a
    // canvas-format stream presents without a blit exactly like the window's fixed-size surface; a 1:1 aspect
    // canvas letterboxes the stream the way the window's client area does.
    CHECK(!blit_needed(true, 1280, 720, 1280, 720));
    CHECK(letterbox_rect(1280, 720, 1280, 720) == (PresentRect{0, 0, 1280, 720}));
    CHECK(letterbox_rect(1280, 720, 1920, 1080) == (PresentRect{0, 0, 1920, 1080}));

    // Letterbox: largest centred rectangle of the stream's aspect ratio.
    CHECK(letterbox_rect(64, 32, 64, 32) == (PresentRect{0, 0, 64, 32}));
    CHECK(letterbox_rect(64, 32, 128, 128) == (PresentRect{0, 32, 128, 64}));    // bars top and bottom
    CHECK(letterbox_rect(64, 32, 100, 20) == (PresentRect{30, 0, 40, 20}));      // limited by height
    CHECK(letterbox_rect(1920, 1080, 3840, 2160) == (PresentRect{0, 0, 3840, 2160}));
    CHECK(letterbox_rect(1920, 1080, 1280, 1024) == (PresentRect{0, 152, 1280, 720}));
    CHECK(letterbox_rect(1280, 720, 1000, 1000) == (PresentRect{0, 218, 1000, 563}));
    CHECK(letterbox_rect(16, 9, 1, 1).w == 1 && letterbox_rect(16, 9, 1, 1).h == 1);  // never an empty rect
    CHECK(letterbox_rect(0, 9, 100, 100) == PresentRect{});
    CHECK(letterbox_rect(16, 9, 0, 100) == PresentRect{});
    // Extreme aspect: the short side clamps to at least one pixel and stays inside the target.
    const PresentRect thin = letterbox_rect(10000, 1, 100, 100);
    CHECK(thin.w == 100 && thin.h == 1 && thin.y == 49);
    const PresentRect big = letterbox_rect(4000000000u, 3000000000u, 4000000000u - 1, 3000000000u);
    CHECK(big.w <= 4000000000u - 1 && big.h <= 3000000000u && big.w >= 1 && big.h >= 1);
    CHECK(std::string(kBlitWgsl).find("textureSample(blit_tex, blit_sampler, in.uv)") != std::string::npos);
}

void test_present_model() {
    PresentChoice c = PresentChoice::Fifo;
    CHECK(parse_present_choice("mailbox", &c) && c == PresentChoice::Mailbox);
    CHECK(parse_present_choice("auto", &c) && c == PresentChoice::Auto);
    CHECK(!parse_present_choice("vsync", &c));
    const uint8_t all = kModeFifo | kModeMailbox | kModeImmediate;
    CHECK(select_present_mode(PresentChoice::Auto, all).actual == PresentChoice::Mailbox);
    CHECK(select_present_mode(PresentChoice::Auto, kModeFifo | kModeImmediate).actual == PresentChoice::Immediate);
    CHECK(select_present_mode(PresentChoice::Auto, 0).actual == PresentChoice::Fifo);
    PresentSelection s = select_present_mode(PresentChoice::Immediate, all);
    CHECK(s.actual == PresentChoice::Immediate && !s.fell_back && s.note.empty());
    s = select_present_mode(PresentChoice::Mailbox, kModeFifo | kModeImmediate);
    CHECK(s.fell_back && s.actual == PresentChoice::Immediate && !s.note.empty());
    s = select_present_mode(PresentChoice::Immediate, kModeFifo);
    CHECK(s.fell_back && s.actual == PresentChoice::Fifo);
    s = select_present_mode(PresentChoice::Fifo, 0);
    CHECK(!s.fell_back && s.actual == PresentChoice::Fifo);
    // 100 fps = 10 ms interval.
    CHECK(frame_cap_wait_ns(0, 5, 6) == 0);
    CHECK(frame_cap_wait_ns(100, 0, 6) == 0);
    CHECK(frame_cap_wait_ns(100, 1000, 4000) == 10000000ull - 3000);
    CHECK(frame_cap_wait_ns(100, 1000, 20000000ull) == 0);
    CHECK(frame_cap_next_anchor(100, 1000, 10001000ull) == 10001000ull);        // on schedule
    CHECK(frame_cap_next_anchor(100, 1000, 100000000ull) == 100000000ull);      // very late: no burst
    CHECK(frame_cap_next_anchor(100, 1000, 15000000ull) == 10001000ull);        // slightly late: keep cadence
}

void test_show_target_model() {
    ShowTargetSpec s;
    std::string err;
    CHECK(parse_show_target("42", &s, &err) && s.kind == ShowTargetSpec::Kind::Tex && s.id == 42 && s.layer == -1 && s.mip == -1);
    CHECK(parse_show_target("tex:7@layer=2@mip=1", &s, &err) && s.id == 7 && s.layer == 2 && s.mip == 1);
    CHECK(parse_show_target("depth:9@range=0.25:0.75", &s, &err) && s.kind == ShowTargetSpec::Kind::Depth && s.lo == 0.25f && s.hi == 0.75f);
    CHECK(parse_show_target("pass:3", &s, &err) && s.kind == ShowTargetSpec::Kind::Pass && s.pass == 3);
    CHECK(parse_show_target("pass:0:depth", &s, &err) && s.kind == ShowTargetSpec::Kind::PassDepth && s.pass == 0);
    CHECK(parse_show_target("last", &s, &err) && s.kind == ShowTargetSpec::Kind::Last);
    CHECK(parse_show_target("cycle", &s, &err) && s.kind == ShowTargetSpec::Kind::Cycle);
    for (const char* bad : {"", "tex:", "0", "tex:0", "depth:x", "pass:", "pass:1:color", "pass:-1", "12@layer", "12@layer=-1",
                            "12@range=1:1", "12@range=1", "12@bogus=1", "foo", "99999999999", "12@mip=x"}) {
        err.clear();
        CHECK(!parse_show_target(bad, &s, &err));
        CHECK(!err.empty());
    }

    // Resolution against a frame: pass 0 colour 10 (mip 1 layer 2), pass 1 depth-only 11, pass 2 swapchain only,
    // pass 3 colour 12 + depth 11.
    std::vector<PassTarget> passes(4);
    passes[0] = {0, 10, 1, 2, 0, 0, 0};
    passes[1] = {1, 0, 0, 0, 11, 0, 0};
    passes[2] = {2, 0, 0, 0, 0, 0, 0};
    passes[3] = {3, 12, 0, 0, 11, 0, 0};
    auto res = [&](const char* sel) {
        ShowTargetSpec sp;
        std::string e;
        CHECK(parse_show_target(sel, &sp, &e));
        return resolve_show_target(sp, passes);
    };
    CHECK(res("pass:0").target && res("pass:0").target->id == 10 && res("pass:0").target->mip == 1 && res("pass:0").target->layer == 2);
    CHECK(res("pass:1").target && res("pass:1").target->id == 11 && res("pass:1").target->depth);
    CHECK(!res("pass:2").target && !res("pass:2").reason.empty());
    CHECK(!res("pass:3:depth").reason.empty() == false && res("pass:3:depth").target->depth);
    CHECK(!res("pass:2:depth").target);
    CHECK(!res("pass:9").target && res("pass:9").reason.find("4 passes") != std::string::npos);
    CHECK(res("last").target && res("last").target->id == 12 && !res("last").target->depth);
    CHECK(res("depth:5").target && res("depth:5").target->depth && res("5").target && !res("5").target->depth);
    CHECK(!res("cycle").target);
    CHECK(!resolve_show_target(ShowTargetSpec{ShowTargetSpec::Kind::Last}, {}).target);

    // Cycle list: distinct, sorted by id, colour before depth; next / previous walk it with an "off" stop.
    const auto c = show_target_candidates(passes);
    CHECK(c.size() == 3);
    CHECK(c.size() == 3 && c[0].id == 10 && c[1].id == 11 && c[1].depth && c[2].id == 12 && !c[2].depth);
    std::optional<TargetRef> cur;
    cur = show_target_cycle(c, cur, true);
    CHECK(cur && cur->id == 10);
    cur = show_target_cycle(c, cur, true);
    CHECK(cur && cur->id == 11 && cur->depth);
    cur = show_target_cycle(c, cur, true);
    CHECK(cur && cur->id == 12);
    cur = show_target_cycle(c, cur, true);
    CHECK(!cur);
    cur = show_target_cycle(c, cur, false);  // previous from off: the last one
    CHECK(cur && cur->id == 12);
    cur = show_target_cycle(c, cur, false);
    CHECK(cur && cur->id == 11);
    CHECK(!show_target_cycle(c, TargetRef{10, false, 0, 0}, false));  // before the first: off
    CHECK(show_target_cycle(c, TargetRef{500, false, 0, 0}, true) == std::nullopt);
    CHECK(show_target_cycle(c, TargetRef{11, false, 0, 0}, true)->id == 11);  // not in the list as colour: the next larger key
    CHECK(!show_target_cycle({}, std::nullopt, true));
    CHECK(show_target_step(0, 3) == 1 && show_target_step(2, 3) == 0 && show_target_step(0, 0) == 0);

    // What can be shown.
    ShowTexture t;
    t.format = 22;  // rgba8unorm
    t.usage = 0x14;
    CHECK(show_target_unsupported(t, false).empty());
    t.usage = 0x10;
    CHECK(show_target_unsupported(t, false).find("TextureBinding") != std::string::npos);
    t.usage = 0x14;
    t.format = 14;  // r32uint
    CHECK(show_target_unsupported(t, false).find("integer") != std::string::npos);
    t.format = 48;  // depth32float
    CHECK(show_target_unsupported(t, false).find("depth") != std::string::npos);
    CHECK(show_target_unsupported(t, true).empty());
    t.sample_count = 4;
    CHECK(show_target_unsupported(t, true).find("multisampled") != std::string::npos);
    t.sample_count = 1;
    t.format = 22;
    CHECK(show_target_unsupported(t, true) == "not a depth format");
    t.dimension = 2;
    CHECK(show_target_unsupported(t, false) == "3d texture");
    t.dimension = 1;
    t.sample_count = 4;
    CHECK(show_target_unsupported(t, false).empty());  // msaa colour is shown (sample 0)

    // Subresource: the selector wins over the attachment's own, both are clamped.
    t.sample_count = 1;
    t.layers = 4;
    t.mips = 3;
    ShowTargetSpec sp;
    sp.layer = -1;
    sp.mip = -1;
    TargetRef ref{1, false, 1, 2};
    ShowSubresource sub = show_target_subresource(sp, ref, t);
    CHECK(sub.mip == 1 && sub.layer == 2 && !sub.clamped);
    sp.layer = 3;
    sp.mip = 0;
    sub = show_target_subresource(sp, ref, t);
    CHECK(sub.mip == 0 && sub.layer == 3 && !sub.clamped);
    sp.layer = 9;
    sp.mip = 7;
    sub = show_target_subresource(sp, ref, t);
    CHECK(sub.mip == 2 && sub.layer == 3 && sub.clamped);
    CHECK(show_target_mip_extent(64, 0) == 64 && show_target_mip_extent(64, 2) == 16 && show_target_mip_extent(3, 5) == 1);

    // The display transform and the shader text.
    CHECK(show_target_map(0.5f, 0, 1) == 0.5f && show_target_map(2.0f, 0, 1) == 1.0f && show_target_map(-1.0f, 0, 1) == 0.0f);
    CHECK(show_target_map(0.5f, 0.5f, 1.5f) == 0.0f && show_target_map(0.5f, 0, 0.5f) == 1.0f);
    CHECK(show_target_wgsl(false).find("texture_2d<f32>") != std::string::npos);
    CHECK(show_target_wgsl(true).find("texture_multisampled_2d<f32>") != std::string::npos);

    // Title text.
    t.width = 1920;
    t.height = 1080;
    t.format = 48;
    sub = ShowSubresource{0, 1, false};
    sp = ShowTargetSpec{};
    const std::string label = show_target_label(TargetRef{7, true, 0, 0}, t, sub, sp);
    CHECK(label.find("tex 7 depth 1920x1080 depth32float") == 0);
    CHECK(label.find("mip 0/3 layer 1/4") != std::string::npos);
    CHECK(show_target_title("base", "") == "base");
    CHECK(show_target_title("base", label).find("base | SHOWING tex 7") == 0);
}

// Legacy fragment stages renumbered on request (gpu::pack_key_code(key, shift)).
void test_shifted_pack_shader() {
    using namespace playgta6::gpu::native_exec;
    const auto s = parse_shifted_pack_shader_payload("wgpk:0x00a5459e8d5891ed;group0_binding_shift=128");
    CHECK(s && s->hash == 0x00a5459e8d5891edull && s->group0_binding_shift == 128);
    CHECK(!parse_hash_only_shader_payload("wgpk:0x00a5459e8d5891ed;group0_binding_shift=128"));
    CHECK(!parse_shifted_pack_shader_payload("0x00a5459e8d5891ed"));
    CHECK(!parse_shifted_pack_shader_payload("wgpk:0x00a5459e8d5891ed;group0_binding_shift=0"));
    CHECK(!parse_shifted_pack_shader_payload("wgpk:0x00a5459e8d5891ed;group0_binding_shift=12x"));
    CHECK(!parse_shifted_pack_shader_payload("wgpk:0xzz;group0_binding_shift=128"));

    const std::string wgsl =
        "@group(0) @binding(0) var<uniform> cb0: CB;\n"
        "@group(0) @binding(1)\nvar tex1: texture_2d<f32>;\n"
        "@binding( 2 ) @group( 0 ) var samp2: sampler;\n"
        "@group(3) @binding(16) var<storage, read> rt: array<u32>;\n"
        "@group(1) @binding(0) var other: sampler;\n"
        "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n";
    const std::string out = shift_wgsl_group0_bindings(wgsl, 128);
    CHECK(out ==
          "@group(0) @binding(128) var<uniform> cb0: CB;\n"
          "@group(0) @binding(129)\nvar tex1: texture_2d<f32>;\n"
          "@binding( 130 ) @group( 0 ) var samp2: sampler;\n"
          "@group(3) @binding(16) var<storage, read> rt: array<u32>;\n"
          "@group(1) @binding(0) var other: sampler;\n"
          "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(0.0); }\n");
    const auto g0 = parse_wgsl_group0_bindings(out);
    CHECK(g0.size() == 0 || g0.front().binding >= 128);  // unreferenced bindings are not listed
    CHECK(shift_wgsl_group0_bindings("", 128).empty());
}

void test_remap_bindings_match() {
    using namespace playgta6::gpu::native_exec;
    WgslBinding a, b;
    a.binding = 3;
    b.binding = 1;
    CHECK(remap_bindings_match({3}, {a}));
    CHECK(remap_bindings_match({3, 1}, {a, b}));  // order-insensitive
    CHECK(!remap_bindings_match({3, 1}, {a}));     // layout has an entry the remap would not fill
    CHECK(!remap_bindings_match({3}, {a, b}));     // the WGSL binds one the layout lacks
    CHECK(!remap_bindings_match({}, {a}));
    CHECK(remap_bindings_match({}, {}));
}

void test_raise_remap_min_sizes() {
    using namespace playgta6::gpu::native_exec;
    WgslBinding cb, sb;
    cb.binding = 8;
    sb.binding = 50;
    sb.kind = WgslBindingKind::ReadOnlyStorage;
    // The reflection asks 80 bytes for the uniform; the title's entry the by-binding layout keeps asks 272.
    std::vector<uint64_t> mins = {80, 0};
    raise_remap_min_sizes({cb, sb}, {{8, 272}, {99, 4096}}, &mins);
    CHECK(mins.size() == 2 && mins[0] == 272 && mins[1] == 0);  // an entry the WGSL does not bind changes nothing
    raise_remap_min_sizes({cb, sb}, {{8, 16}}, &mins);
    CHECK(mins[0] == 272);  // never lowered
    std::vector<uint64_t> none;  // no reflection: the title's entries alone
    raise_remap_min_sizes({cb, sb}, {{50, 64}}, &none);
    CHECK(none.size() == 2 && none[0] == 0 && none[1] == 64);
}

// A layout:'auto' pipeline without a reflection record: Dawn derives minBindingSize from the WGSL block
// (WGSL host-shareable layout), so the remap needs the declared sizes. Synthetic shader text.
void test_wgsl_declared_min_sizes() {
    using namespace playgta6::gpu::native_exec;
    const char* src = R"(
struct Pair { a: vec4<f32>, b: vec2<f32>, }          // 16 + 8 -> align 16 -> 32
struct Mixed { x: f32, v: vec3<f32>, m: mat3x3<f32>, }  // 0, 16 (+12), 32 (+48) -> 80
struct Arr { head: u32, tail: array<vec4<f32>, 3>, }   // 0, 16 (+48) -> 64
struct Rt { n: u32, data: array<vec2<u32>>, }          // runtime array counts one element: 8 + 8 -> 16
struct Pad { @align(32) a: f32, @size(16) b: f32, }    // 0 (+4), 4 (+16) -> align 32 -> 32
struct Half { h: vec3<f16>, g: f16, }                  // 0 (+6), 6 (+2) -> align 8 -> 8
struct Gap { @size(24) a: vec3<f32>, b: f32, }          // 0 (+24), 24 (+4) -> align 16 -> 32
@group(0) @binding(13) var<uniform> cbv13: Pair;
@group(0) @binding(14) var<uniform> mixed: Mixed;
@group(0) @binding(15) var<uniform> arr: Arr;
@group(0) @binding(16) var<storage, read> rt: Rt;
@group(0) @binding(17) var<uniform> pad: Pad;
@group(0) @binding(18) var<uniform> half_: Half;
@group(0) @binding(19) var<uniform> gap: Gap;
@group(0) @binding(20) var<uniform> loose: array<vec4<f32>, 8u>;
@group(0) @binding(21) var<uniform> unknown: Missing;
@group(0) @binding(22) var<uniform> sized: array<vec4<f32>, kCount>;
@vertex fn vs() -> @builtin(position) vec4<f32> {
  let z = cbv13.a.x + mixed.x + arr.head + rt.n + pad.a + half_.g + gap.b + loose[0].x + unknown.q + sized[0].x;
  return vec4<f32>(z);
}
)";
    const auto b = parse_wgsl_group0_bindings(src);
    auto min_of = [&](uint32_t binding) -> int64_t {
        for (const WgslBinding& x : b)
            if (x.binding == binding) return static_cast<int64_t>(x.min_size);
        return -1;
    };
    CHECK(min_of(13) == 32);
    CHECK(min_of(14) == 80);
    CHECK(min_of(15) == 64);
    CHECK(min_of(16) == 16);
    CHECK(min_of(17) == 32);
    CHECK(min_of(18) == 8);
    CHECK(min_of(19) == 32);
    CHECK(min_of(20) == 128);
    CHECK(min_of(21) == 0);  // an undeclared type: unknown, not guessed
    CHECK(min_of(22) == 0);  // a named array length: unknown

    // Vertex and fragment both declare it: the larger block counts (what Dawn's auto layout takes).
    WgslBinding v, f;
    v.binding = f.binding = 13;
    v.min_size = 16;
    f.min_size = 32;
    CHECK(merge_wgsl_group0_bindings({v}, {f})[0].min_size == 32);
    CHECK(merge_wgsl_group0_bindings({f}, {v})[0].min_size == 32);

    // The remap's minimum per binding: raised for a uniform / read-only storage, never lowered, and not for
    // written storage (a padded copy of it would swallow the writes).
    WgslBinding rw = v;
    rw.binding = 50;
    rw.kind = WgslBindingKind::Storage;
    rw.min_size = 64;
    WgslBinding tex;
    tex.binding = 51;
    tex.kind = WgslBindingKind::Texture;
    std::vector<uint64_t> mins = {48, 0, 0};
    raise_remap_min_sizes_from_wgsl({f, rw, tex}, &mins);
    CHECK(mins.size() == 3 && mins[0] == 48 && mins[1] == 0 && mins[2] == 0);
    std::vector<uint64_t> none;
    raise_remap_min_sizes_from_wgsl({f, rw, tex}, &none);
    CHECK(none.size() == 3 && none[0] == 32);

    // Bound range 16 of a 4096-byte buffer at offset 0 (the title's CBV) against the declared 32: extended in place.
    const BufferBindingFit fit = fit_buffer_binding(false, 4096, 0, 16, min_of(13), 65536, true);
    CHECK(fit.ok && fit.extended && !fit.padded && fit.size == 32);
}

// Layout fitting: every @group of a WGSL is parsed (group 0 exactly as the remap parses it).
void test_wgsl_group_bindings() {
    using namespace playgta6::gpu::native_exec;
    const char* src = R"(
@group(0) @binding(0) var<uniform> cb0: vec4<u32>;
@group(0) @binding(9) var<storage> sbuf0: array<u32>;
@group(0) @binding(12) var<storage> unused: array<u32>;
@group(3) @binding(0) var<storage, read_write> ms_out: array<u32>;
@compute @workgroup_size(64) fn cs_main() { ms_out[0] = cb0.x + sbuf0[0]; }
)";
    const auto groups = parse_wgsl_group_bindings(src);
    CHECK(groups.size() == 4);  // trimmed after the last used group
    if (groups.size() == 4) {
        CHECK(groups[0] == parse_wgsl_group0_bindings(src));
        CHECK(groups[0].size() == 2);  // binding 12 is not referenced
        CHECK(groups[1].empty() && groups[2].empty());
        CHECK(groups[3].size() == 1 && groups[3][0].binding == 0 && groups[3][0].kind == WgslBindingKind::Storage);
    }
    CHECK(parse_wgsl_group_bindings("@compute @workgroup_size(1) fn main() {}").empty());
    // `var<storage>` is read-only in WGSL: a read-write layout entry does not serve it (Dawn rejects it).
    const auto ro = parse_wgsl_group0_bindings("@group(0) @binding(4) var<storage> s: array<u32>;\nfn f() { _ = s[0]; }");
    CHECK(ro.size() == 1 && ro[0].kind == WgslBindingKind::ReadOnlyStorage);
    const std::vector<Group0LayoutEntry> rw = {{4, 0, 1}}, rd = {{4, 0, 2}};
    CHECK(!explicit_layout_compatible(&rw, ro));
    CHECK(explicit_layout_compatible(&rd, ro));
    const auto g0 = parse_wgsl_group_bindings("@group(0) @binding(1) var t: texture_2d<f32>;\nfn f() { _ = t; }");
    CHECK(g0.size() == 1 && g0[0].size() == 1 && g0[0][0].kind == WgslBindingKind::Texture);
}

// Missing groups: the title's group serves the WGSL where it is compatible, a group the layout lacks
// (or binds differently) is built from the WGSL, a gap below it is padding.
void test_fit_missing_groups() {
    using namespace playgta6::gpu::native_exec;
    WgslBinding u;  // uniform at 0
    WgslBinding out;
    out.kind = WgslBindingKind::Storage;
    const std::vector<std::vector<WgslBinding>> cs = {{u}, {}, {}, {out}};
    const std::vector<FitStage> stages = {{kFitCompute, &cs}};
    std::vector<std::vector<FitBinding>> wg;
    for (size_t g = 0; g < cs.size(); ++g) wg.push_back(merge_fit_group(stages, g));
    CHECK(wg[3].size() == 1 && wg[3][0].visibility == kFitCompute);

    FitExplicitGroup g0;
    g0.entries = std::vector<Group0LayoutEntry>{{0, 0, 0}};
    auto src = fit_layout_groups({g0}, wg, false);
    CHECK(src.size() == 4);
    if (src.size() == 4) {
        CHECK(src[0] == FitSource::Explicit);
        CHECK(src[1] == FitSource::Empty && src[2] == FitSource::Empty);
        CHECK(src[3] == FitSource::Wgsl);
    }
    CHECK(layout_needs_fit(src, 1, false));

    // The title's layout has all four groups and its group 3 matches: nothing to fit.
    FitExplicitGroup empty;
    empty.entries = std::vector<Group0LayoutEntry>{};
    FitExplicitGroup g3;
    g3.entries = std::vector<Group0LayoutEntry>{{0, 0, 1}};
    src = fit_layout_groups({g0, empty, empty, g3}, wg, false);
    CHECK(!layout_needs_fit(src, 4, false));
    // Its group 3 binds a uniform where the WGSL writes storage: rebuilt from the WGSL.
    g3.entries = std::vector<Group0LayoutEntry>{{0, 0, 0}};
    src = fit_layout_groups({g0, empty, empty, g3}, wg, false);
    CHECK(src.size() == 4 && src[3] == FitSource::Wgsl);
    CHECK(layout_needs_fit(src, 4, false));
    // Group 0 the remap binds is always the WGSL's.
    src = fit_layout_groups({g0}, wg, true);
    CHECK(!src.empty() && src[0] == FitSource::Wgsl);
    // Only group 0 used and compatible: nothing to fit.
    const std::vector<std::vector<FitBinding>> only0 = {wg[0]};
    CHECK(!layout_needs_fit(fit_layout_groups({g0}, only0, false), 1, false));
}

// layout_limit_model.h: per-stage counts of a layout, and the deduplicated table of pipelines (by
// shader hash) that exceed a limit, sorted by excess, as the boot report prints it.
void test_layout_over_limit_table() {
    namespace ll = playgta6::gpu::native_exec::layout_limits;
    using playgta6::gpu::native_exec::LimitEntry;
    using playgta6::gpu::native_exec::StageLimits;
    StageLimits lim;
    lim.uniform_buffers = 12;
    lim.storage_buffers = 16;
    lim.sampled_textures = 48;
    lim.samplers = 16;
    lim.storage_textures = 8;
    constexpr uint32_t kV = 1, kF = 2, kC = 4;
    std::vector<LimitEntry> es;
    for (int i = 0; i < 18; ++i) es.push_back({kV | kF, 0, 0});  // 18 uniform buffers, vertex + fragment
    for (int i = 0; i < 17; ++i) es.push_back({kF, 0, uint8_t(i % 2 ? 1 : 2)});  // 17 storage (rw / read-only), fragment
    es.push_back({kC, 3, 0});  // a storage texture, compute
    es.push_back({kF, 2, 0});  // a sampled texture
    es.push_back({kF, 1, 0});  // a sampler
    ll::StageCounts c;
    for (const LimitEntry& e : es) c.add(e);
    auto at = [&](size_t stage, ll::Cls k) { return c.n[stage][static_cast<size_t>(k)]; };
    CHECK(at(0, ll::Cls::UniformBuffer) == 18 && at(1, ll::Cls::UniformBuffer) == 18 && at(2, ll::Cls::UniformBuffer) == 0);
    CHECK(at(1, ll::Cls::StorageBuffer) == 17 && at(0, ll::Cls::StorageBuffer) == 0);
    CHECK(at(2, ll::Cls::StorageTexture) == 1);
    CHECK(at(1, ll::Cls::SampledTexture) == 1 && at(1, ll::Cls::Sampler) == 1);
    CHECK(c.any_over(lim));
    CHECK(!ll::StageCounts{}.any_over(lim));
    CHECK(ll::limit_of(lim, ll::Cls::StorageTexture) == 8 && ll::limit_of(lim, ll::Cls::SampledTexture) == 48);

    using Src = ll::OverLimitRow::Source;
    ll::OverLimitTable t;
    const std::array<uint64_t, 2> pa{0xa1, 0xa2};
    // a compute-only stage mask ignores the vertex / fragment overflow
    CHECK(t.note(true, {0xc1, 0}, kC, c, lim, Src::Layout) == 0);
    CHECK(t.rows() == 0);
    // vertex: 18 uniform > 12; fragment: 18 uniform and 17 storage > 16
    CHECK(t.note(false, pa, kV | kF, c, lim, Src::Layout) == 3);
    CHECK(t.rows() == 3);
    // the same pipeline again dedupes into the same rows; a bigger need raises the row
    ll::StageCounts more = c;
    more.add({kV, 0, 0});
    CHECK(t.note(false, pa, kV | kF, more, lim, Src::Layout) == 3);
    CHECK(t.rows() == 3);
    // another source or another pipeline is a row of its own
    CHECK(t.note(false, pa, kV, c, lim, Src::Wgsl) == 1);
    CHECK(t.note(false, {0xb1, 0xb2}, kF, c, lim, Src::Layout) == 2);
    CHECK(t.rows() == 6);

    const auto rows = t.sorted();
    CHECK(rows.size() == 6);
    // largest excess first: the raised vertex uniform row (19 > 12)
    CHECK(rows[0].hashes[0] == 0xa1 && rows[0].stage == 0 && rows[0].cls == ll::Cls::UniformBuffer && rows[0].source == Src::Layout);
    CHECK(rows[0].needed == 19 && rows[0].limit == 12 && rows[0].over() == 7 && rows[0].pipelines == 2);
    for (size_t i = 1; i < rows.size(); ++i) CHECK(rows[i - 1].over() >= rows[i].over());
    CHECK(rows.back().over() == 1 && rows.back().cls == ll::Cls::StorageBuffer && rows.back().needed == 17);
    CHECK(rows.back().hashes[0] == 0xb1);  // equal excess and need: ordered by hash

    const std::string j = t.json();
    CHECK(j.find("{\"vs\": \"0x00000000000000a1\", \"fs\": \"0x00000000000000a2\", \"stage\": \"vertex\", \"type\": \"uniform_buffers\", "
                 "\"needed\": 19, \"limit\": 12, \"over\": 7, \"source\": \"layout\", \"pipelines\": 2}") == 1);
    CHECK(j.find("\"source\": \"wgsl\"") != std::string::npos);
    CHECK(j.front() == '[' && j.back() == ']');

    // a compute row names its cs only; a full table counts what it refuses
    StageLimits zero;
    zero.uniform_buffers = zero.storage_buffers = zero.sampled_textures = zero.samplers = zero.storage_textures = 0;
    ll::OverLimitTable one;
    one.note(true, {0xc1, 0}, kC, c, zero, Src::Layout);
    CHECK(one.json().find("\"cs\": \"0x00000000000000c1\"") != std::string::npos && one.json().find("\"fs\"") == std::string::npos);
    ll::OverLimitTable full;
    for (uint64_t h = 1; h <= ll::OverLimitTable::kMaxRows + 5; ++h) full.note(true, {h, 0}, kC, c, zero, Src::Layout);
    CHECK(full.rows() == ll::OverLimitTable::kMaxRows);
    CHECK(full.dropped() >= 5);
    CHECK(ll::OverLimitTable().json() == "[]");
}

// Per-stage limits: a root-signature layout visible to every stage counts its buffers in each stage;
// the WGSL-fitted group counts only what each stage binds.
void test_fit_stage_limits() {
    using namespace playgta6::gpu::native_exec;
    StageLimits lim;  // Dawn D3D12: 12 uniform, 16 storage buffers per stage
    lim.uniform_buffers = 12;
    lim.storage_buffers = 16;
    std::vector<LimitEntry> title;
    for (int i = 0; i < 15; ++i) title.push_back({kFitVertex | kFitFragment, 0, 0});
    CHECK(stage_limit_excess(title, lim) == "uniform buffers 15 > 12 (vertex)");
    std::vector<LimitEntry> storage;
    for (int i = 0; i < 22; ++i) storage.push_back({kFitCompute, 0, 2});  // read-only storage counts as storage
    CHECK(stage_limit_excess(storage, lim) == "storage buffers 22 > 16 (compute)");
    CHECK(stage_limit_excess({{kFitCompute, 3, 0}}, lim).empty());
    std::vector<LimitEntry> tex;
    for (int i = 0; i < 5; ++i) tex.push_back({kFitCompute, 3, 0});
    CHECK(stage_limit_excess(tex, lim) == "storage textures 5 > 4 (compute)");

    // Vertex binds 4 uniforms, fragment 6 (2 shared): fitted, the vertex stage counts 4, fragment 6.
    std::vector<WgslBinding> vs, fs;
    for (uint32_t b = 0; b < 4; ++b) { WgslBinding w; w.binding = b; vs.push_back(w); }
    for (uint32_t b = 2; b < 8; ++b) { WgslBinding w; w.binding = b; fs.push_back(w); }
    const std::vector<std::vector<WgslBinding>> vg = {vs}, fg = {fs};
    const auto merged = merge_fit_group({{kFitVertex, &vg}, {kFitFragment, &fg}}, 0);
    CHECK(merged.size() == 8);
    if (merged.size() == 8) {
        CHECK(merged[0].visibility == kFitVertex);
        CHECK(merged[2].visibility == (kFitVertex | kFitFragment));
        CHECK(merged[7].visibility == kFitFragment);
    }
    std::vector<LimitEntry> fitted;
    for (const FitBinding& f : merged) fitted.push_back(limit_entry_of(f));
    CHECK(stage_limit_excess(fitted, lim).empty());
    // Over the limits: a fit is needed even when every group is the title's.
    CHECK(layout_needs_fit({FitSource::Explicit}, 1, true));

    // A writable storage binding loses the vertex bit when the fragment stage binds it too.
    WgslBinding rw;
    rw.kind = WgslBindingKind::Storage;
    const std::vector<std::vector<WgslBinding>> rwg = {{rw}};
    const auto m2 = merge_fit_group({{kFitVertex, &rwg}, {kFitFragment, &rwg}}, 0);
    CHECK(m2.size() == 1 && m2[0].visibility == kFitFragment);
}

// A v2 remap layout built from the stages' reflection is checked against the per-stage limits before
// any bind group is created against its group 0 (a compute shader with 16 uniforms + 16 storage
// buffers in group 0 is over Dawn D3D12's 12 uniform buffers).
void test_reflected_remap_layout_limits() {
    using namespace playgta6::gpu::native_exec;
    using K = reflect::LayoutEntryDesc::Kind;
    StageLimits lim;
    lim.uniform_buffers = 12;
    lim.storage_buffers = 16;
    lim.storage_textures = 8;
    auto entry = [](uint32_t binding, K kind, uint8_t buffer_type = 0) {
        reflect::LayoutEntryDesc d;
        d.binding = binding;
        d.visibility = kFitCompute;
        d.kind = kind;
        d.buffer_type = buffer_type;
        return d;
    };
    std::vector<std::vector<reflect::LayoutEntryDesc>> groups(1);
    for (uint32_t b = 0; b < 16; ++b) groups[0].push_back(entry(b, K::Buffer, 0));
    for (uint32_t b = 62; b < 78; ++b) groups[0].push_back(entry(b, K::Buffer, 2));
    CHECK(reflected_limit_excess(groups, lim) == "uniform buffers 16 > 12 (compute)");
    groups[0].erase(groups[0].begin() + 12, groups[0].begin() + 16);  // 12 uniforms: at the limit
    CHECK(reflected_limit_excess(groups, lim).empty());
    // The counts span every group of the layout; read-only storage counts as storage.
    groups.push_back({entry(0, K::Buffer, 1)});
    CHECK(reflected_limit_excess(groups, lim) == "storage buffers 17 > 16 (compute)");
    groups.pop_back();
    // Kinds map like LayoutEntry: sampler 1, texture 2, storage texture 3 (subtype 0).
    const LimitEntry st = limit_entry_of(entry(1, K::StorageTexture));
    CHECK(st.kind == 3 && st.subtype == 0 && st.visibility == kFitCompute);
    CHECK(limit_entry_of(entry(1, K::Sampler)).kind == 1);
    CHECK(limit_entry_of(entry(1, K::Texture)).kind == 2);
    CHECK(limit_entry_of(entry(1, K::ExternalTexture)).kind == 2);
    for (uint32_t b = 100; b < 109; ++b) groups[0].push_back(entry(b, K::StorageTexture));
    CHECK(reflected_limit_excess(groups, lim) == "storage textures 9 > 8 (compute)");
}

void test_fit_failure_classes() {
    using namespace playgta6::gpu::native_exec;
    CHECK(classify_pipeline_failure("The entry-point uses bindings in group 3 but [PipelineLayout (unlabeled)] doesn't "
                                    "have a BindGroupLayout for this index.") == "missing_group");
    CHECK(classify_pipeline_failure("The number of storage textures (9) in the Compute stage exceeds the maximum "
                                    "per-stage limit (8).") == "stage_limit_storage_textures");
    CHECK(classify_pipeline_failure("The number of uniform buffers (15) in the Vertex stage exceeds the maximum "
                                    "per-stage limit (12).") == "stage_limit_uniform_buffers");
    CHECK(classify_pipeline_failure("[Invalid PipelineLayout (unlabeled)] is invalid due to a previous error.") ==
          "invalid_layout");
    CHECK(classify_pipeline_failure("The buffer type in the shader (BufferBindingType::ReadOnlyStorage) is not "
                                    "compatible with the type in the layout (BufferBindingType::Storage).") ==
          "binding_mismatch");
    CHECK(classify_pipeline_failure("something else") == "other");
    CHECK(classify_pipeline_failure("[Invalid ShaderModule (unlabeled)] is invalid due to a previous error.") ==
          "invalid_module");
    CHECK(classify_pipeline_failure("The shader's texture sample type (TextureSampleType::Depth) isn't compatible "
                                    "with the layout's texture sample type (TextureSampleType::Float).") ==
          "sample_type_mismatch");
    CHECK(classify_pipeline_failure("Color format (TextureFormat::RG32Uint) base type (Uint) doesn't match the "
                                    "fragment module output type (Float).") == "output_type_mismatch");
    CHECK(failure_sample("a \"b\"\n\\c", 240) == "a  b   c");
    CHECK(failure_sample("abcdef", 3) == "abc");
    {
        // The reflection sidecar's float default yields to the WGSL's depth / integer texture types.
        std::vector<WgslBinding> wb(4);
        wb[0].binding = 1, wb[0].kind = WgslBindingKind::Texture, wb[0].sample_type = WgslSampleType::Depth;
        wb[1].binding = 2, wb[1].kind = WgslBindingKind::Texture, wb[1].sample_type = WgslSampleType::Uint;
        wb[2].binding = 3, wb[2].kind = WgslBindingKind::Texture;  // f32: the reflection's own type stays
        wb[3].binding = 4, wb[3].kind = WgslBindingKind::Sampler;
        CHECK(wgsl_texture_sample_code(wb, 1, 0) == 2);
        CHECK(wgsl_texture_sample_code(wb, 2, 0) == 4);
        CHECK(wgsl_texture_sample_code(wb, 3, 1) == 1);
        CHECK(wgsl_texture_sample_code(wb, 4, 0) == 0);
        CHECK(wgsl_texture_sample_code(wb, 9, 0) == 0);
    }
    {
        std::map<std::string, uint64_t> g;
        std::map<std::string, std::string> samples;
        ++g[failure_group_key("other", 0xAB, 0xCD)];
        ++g[failure_group_key("other", 0xAB, 0xCD)];
        ++g[failure_group_key("missing_group", 0x1, 0x2)];
        ++g[failure_group_key("other", 0x5, 0x6)];
        samples[failure_group_key("other", 0xAB, 0xCD)] = "first";
        const auto top = top_failure_groups(g, 2, &samples);
        CHECK(top.size() == 2);
        CHECK(top[0].kind == "other" && top[0].vs == 0xABu && top[0].fs == 0xCDu && top[0].count == 2);
        CHECK(top[0].sample == "first");
        CHECK(top[1].count == 1 && top[1].sample.empty());
        // after a recovery a known group failing again is the replay's rebuild; a new group still counts
        CHECK(!replayed_pipeline_failure(g, failure_group_key("other", 0xAB, 0xCD), false));
        CHECK(replayed_pipeline_failure(g, failure_group_key("other", 0xAB, 0xCD), true));
        CHECK(!replayed_pipeline_failure(g, failure_group_key("other", 0xAB, 0xCE), true));
    }

    // Unused title groups become padding; used and WGSL-built ones stay.
    WgslBinding u;
    std::vector<FitSource> src = {FitSource::Wgsl, FitSource::Explicit, FitSource::Explicit, FitSource::Wgsl};
    const std::vector<std::vector<FitBinding>> wg = {{FitBinding{u, kFitCompute}}, {}, {FitBinding{u, kFitCompute}},
                                                     {FitBinding{u, kFitCompute}}};
    CHECK(replace_unused_groups(&src, wg) == 0x2);
    CHECK(src[1] == FitSource::Empty && src[2] == FitSource::Explicit && src[0] == FitSource::Wgsl);
}

// Device-loss recovery: the hot pipelines are all handed to Dawn before the first is waited for.
void test_recovery_hot_wait_parallel() {
    using namespace playgta6::gpu::native_exec;
    // A fake clock: every finish() that has to wait advances it by 10 ms (a compile Dawn had not started).
    uint64_t clock = 0;
    auto now = [&] { return clock; };
    std::vector<std::string> log;
    constexpr uint64_t kMs = 1000000ull;

    // 6 pipelines; 1 and 4 have a shader still on a worker (issue fails unless it may block).
    std::vector<bool> ready = {true, false, true, true, false, true};
    std::vector<bool> compiled(6, false);
    auto issue = [&](size_t i, uint64_t left) {
        if (!ready[i] && left == 0) return false;
        ready[i] = true;
        compiled[i] = true;
        log.push_back("i" + std::to_string(i));
        return true;
    };
    auto finish = [&](size_t i, uint64_t left) {
        log.push_back("f" + std::to_string(i));
        if (left < 10 * kMs) return false;
        clock += 10 * kMs;
        return static_cast<bool>(compiled[i]);
    };
    size_t unfinished = wait_hot_pipelines_parallel(6, 1000 * kMs, issue, finish, now);
    CHECK(unfinished == 0);
    // Ready ones first (sweep), then the ones that had to wait for their shader, then the waits in order.
    const std::vector<std::string> want = {"i0", "i2", "i3", "i5", "i1", "i4", "f0", "f1", "f2", "f3", "f4", "f5"};
    CHECK(log == want);

    // The budget runs out during the waits: the ones left count as unfinished (never waited for twice).
    clock = 0;
    log.clear();
    ready.assign(6, true);
    compiled.assign(6, false);
    unfinished = wait_hot_pipelines_parallel(6, 35 * kMs, issue, finish, now);
    CHECK(unfinished == 3);  // 10, 20, 30 ms spent; the 4th finish sees 5 ms left
    size_t issues_before_first_finish = 0;
    for (const auto& l : log) {
        if (l[0] == 'f') break;
        ++issues_before_first_finish;
    }
    CHECK(issues_before_first_finish == 6);

    // A pipeline that never became issuable (budget gone before its shader) counts, without a finish call.
    clock = 0;
    log.clear();
    ready.assign(6, true);
    ready[3] = false;
    auto never = [&](size_t i, uint64_t left) { return i == 3 ? false : issue(i, left); };
    unfinished = wait_hot_pipelines_parallel(6, 1000 * kMs, never, finish, now);
    CHECK(unfinished == 1);
    CHECK(std::count(log.begin(), log.end(), std::string("f3")) == 0);

    CHECK(wait_hot_pipelines_parallel(0, 10 * kMs, issue, finish, now) == 0);
}

// Device-loss recovery: the replay's phases, the pipelines queued by recent use, and the recompile account.
void test_recovery_replay_model() {
    using namespace playgta6::gpu::native_exec;
    auto op = [](GpuOpcode o) { return static_cast<uint16_t>(o); };
    // Everything a pipeline is built from replays before it; v1 bind groups follow the pipelines.
    CHECK(replay_phase(op(GpuOpcode::CreateBuffer)) == ReplayPhase::Resources);
    CHECK(replay_phase(op(GpuOpcode::CreateShaderModule)) == ReplayPhase::Resources);
    CHECK(replay_phase(op(GpuOpcode::CreateBindGroupLayout)) == ReplayPhase::Resources);
    CHECK(replay_phase(op(GpuOpcode::CreatePipelineLayout)) == ReplayPhase::Resources);
    CHECK(replay_phase(op(GpuOpcode::WriteTexture)) == ReplayPhase::Resources);
    CHECK(replay_phase(op(GpuOpcode::CreateRenderPipeline)) == ReplayPhase::Pipelines);
    CHECK(replay_phase(op(GpuOpcode::CreateComputePipeline)) == ReplayPhase::Pipelines);
    CHECK(replay_phase(op(GpuOpcode::CreateRenderPipeline2)) == ReplayPhase::Pipelines);
    CHECK(replay_phase(op(GpuOpcode::CreateComputePipeline2)) == ReplayPhase::Pipelines);
    CHECK(replay_phase(op(GpuOpcode::CreateBindGroup)) == ReplayPhase::BindGroups);
    CHECK(is_compute_pipeline_opcode(op(GpuOpcode::CreateComputePipeline2)));
    CHECK(is_compute_pipeline_opcode(op(GpuOpcode::CreateComputePipeline)));
    CHECK(!is_compute_pipeline_opcode(op(GpuOpcode::CreateRenderPipeline2)));

    // Tiers: use_last is the present index + 1 (0 = never used); hot is within hot_frames presents.
    const uint64_t now = 1000, hot = 120;
    CHECK(pipe_tier({0, 0}, now, hot) == PipeTier::Unused);
    CHECK(pipe_tier({1001, 5}, now, hot) == PipeTier::Hot);        // used by the last present
    CHECK(pipe_tier({1000 - 120 + 1, 1}, now, hot) == PipeTier::Hot);  // exactly hot_frames ago
    CHECK(pipe_tier({1000 - 121 + 1, 1}, now, hot) == PipeTier::Warm);
    CHECK(pipe_tier({1, 1}, now, hot) == PipeTier::Warm);          // used at present 0
    CHECK(pipe_tier({2000, 1}, now, hot) == PipeTier::Hot);        // never reads as the future

    // Journal order: ids 10..17. Use: 12 hot (older), 14 hot (newest), 15 hot (newest, fewer uses), 11 warm,
    // 16 warm (more recent), the rest never used. A compute pipeline shares id 10 with a render pipeline.
    std::vector<ReplayPipe> p = {
        {10, false, {0, 0}},     {11, false, {500, 9}},  {12, false, {950, 3}}, {13, false, {0, 0}},
        {14, false, {1001, 40}}, {15, false, {1001, 2}}, {16, false, {800, 1}}, {17, false, {0, 0}},
        {10, true, {1000, 7}},
    };
    PipeReplayPlan plan = plan_pipeline_replay(p, now, hot);
    CHECK(plan.order.size() == p.size());
    CHECK(plan.hot == 4 && plan.warm == 2 && plan.unused == 3);
    // 14 (newest, most used), 15 (newest), compute 10 (1000), 12 (950); warm: 16 (800), 11 (500); unused in journal order.
    const std::vector<size_t> want = {4, 5, 8, 2, 6, 1, 0, 3, 7};
    CHECK(plan.order == want);

    // A permutation: every index once.
    std::vector<size_t> sorted = plan.order;
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) CHECK(sorted[i] == i);

    // Nothing used (a loss before any draw): the journal order stays.
    std::vector<ReplayPipe> cold = {{3, false, {}}, {1, true, {}}, {2, false, {}}};
    plan = plan_pipeline_replay(cold, 0, hot);
    CHECK((plan.order == std::vector<size_t>{0, 1, 2}) && plan.unused == 3 && plan.hot == 0);
    CHECK(plan_pipeline_replay({}, now, hot).order.empty());

    // The same id created twice (one use record for both) keeps its journal order.
    std::vector<ReplayPipe> twice = {{7, false, {900, 1}}, {8, false, {990, 1}}, {7, false, {900, 1}}};
    plan = plan_pipeline_replay(twice, now, hot);
    CHECK((plan.order == std::vector<size_t>{1, 0, 2}));

    // Accounting: the replay's creations leave the title-made counters and land in the recompile account.
    RecoveryPipeAccount acct;
    PipeCounters before;
    before.render = 589;
    before.compute = 12;
    before.async = 1313;
    before.deferred = 4;
    before.auto_layout = 30;
    PipeCounters after = before;
    after.render += 589;  // the replay created every pipeline again
    after.compute += 12;
    after.async += 601;
    after.deferred += 4;
    after.deferred_built += 4;
    after.auto_layout += 30;
    after.auto_layout_remap += 2;
    const PipeCounters keep = acct.settle(before, after);
    CHECK(keep.render == 589 && keep.compute == 12 && keep.async == 1313 && keep.deferred == 4);
    CHECK(keep.auto_layout == 30 && keep.auto_layout_remap == 0 && keep.deferred_built == 0);
    CHECK(acct.recompiled.render == 589 && acct.recompiled.compute == 12 && acct.recompiled.async == 601);
    CHECK(acct.recompiled.deferred == 4 && acct.recompiled.deferred_built == 4);
    CHECK(acct.recompiled.auto_layout == 30 && acct.recompiled.auto_layout_remap == 2);
    // A second recovery adds to the account; a title-made creation in between does not.
    before = keep;
    before.render += 3;  // the title created three more
    after = before;
    after.render += 592;
    after.async += 200;
    acct.settle(before, after);
    CHECK(acct.recompiled.render == 589 + 592 && acct.recompiled.async == 801);
    // A counter that went down (a reset) never underflows.
    PipeCounters lower;
    CHECK(pipe_counters_delta(after, lower).render == 0);
}

void test_pipe_wait_budget() {
    using namespace playgta6::gpu::native_exec;
    uint64_t v = 7;
    CHECK(parse_pipe_wait_ms("500", &v) && v == 500ull * 1000000ull);
    CHECK(parse_pipe_wait_ms("0", &v) && v == 0);
    CHECK(parse_pipe_wait_ms("inf", &v) && v == kPipeWaitUnlimited);
    CHECK(parse_pipe_wait_ms("-1", &v) && v == kPipeWaitUnlimited);
    v = 7;
    CHECK(!parse_pipe_wait_ms("abc", &v) && v == 7);
    CHECK(!parse_pipe_wait_ms("-5", &v) && !parse_pipe_wait_ms("", &v) && !parse_pipe_wait_ms(nullptr, &v));

    CHECK(shader_text_droppable(0x1234, false));  // pack-backed: re-readable from the pack
    CHECK(!shader_text_droppable(0, false));      // inline WGSL: the only copy
    CHECK(!shader_text_droppable(0x1234, true));  // pack miss: the hash text is what compiled

    // Dawn's copy of a title module: each line's indentation goes, line breaks and in-line blanks stay.
    {
        const std::string src =
            "@group(0) @binding(0) var<uniform> u: vec4f;\n"
            "fn f(a: f32) -> f32 {\n"
            "    let b = a * 2.0;  // twice\n"
            "\t\t/* a block\n"
            "       comment */ return b;\n"
            "   \n"
            "}\r\n"
            "  @compute @workgroup_size(64) fn main() {}";
        const std::string out = strip_wgsl_indent(src);
        CHECK(out ==
              "@group(0) @binding(0) var<uniform> u: vec4f;\n"
              "fn f(a: f32) -> f32 {\n"
              "let b = a * 2.0;  // twice\n"
              "/* a block\n"
              "comment */ return b;\n"
              "\n"
              "}\r\n"
              "@compute @workgroup_size(64) fn main() {}");
        CHECK(std::count(out.begin(), out.end(), '\n') == std::count(src.begin(), src.end(), '\n'));
        CHECK(strip_wgsl_indent(out) == out);  // idempotent: replay and title texts meet in Dawn's cache
        CHECK(strip_wgsl_indent("").empty());
        // ensure_subgroup_uniformity_diagnostic: injects once right after `enable subgroups;`.
        const std::string plain = "@compute @workgroup_size(64) fn cs_main() {}";
        CHECK(ensure_subgroup_uniformity_diagnostic(plain) == plain);
        const std::string subg = "// hdr\nenable subgroups;\n@compute @workgroup_size(64) fn cs_main() {}";
        const std::string with_diag = ensure_subgroup_uniformity_diagnostic(subg);
        CHECK(with_diag ==
              "// hdr\nenable subgroups;\ndiagnostic(off, subgroup_uniformity);\n@compute @workgroup_size(64) fn cs_main() {}");
        CHECK(ensure_subgroup_uniformity_diagnostic(with_diag) == with_diag);  // idempotent
    }

    PipeWaitBudget b;  // defaults: 0.5 s per frame, 1 s fullscreen
    CHECK(b.allowance(false) == 500ull * 1000000ull);
    CHECK(b.allowance(true) == 1000ull * 1000000ull);
    b.charge(false, 200ull * 1000000ull);
    CHECK(b.allowance(false) == 300ull * 1000000ull);
    CHECK(b.allowance(true) == 1000ull * 1000000ull);  // separate pools
    b.charge(false, 400ull * 1000000ull);                // overspent: skip, never wrap
    CHECK(b.allowance(false) == 0);
    b.charge(true, 1000ull * 1000000ull);
    CHECK(b.allowance(true) == 0);
    b.begin_frame();  // a new frame refills both
    CHECK(b.allowance(false) == 500ull * 1000000ull && b.allowance(true) == 1000ull * 1000000ull);

    b.configure(0, kPipeWaitUnlimited);  // 0 = never wait, unlimited = the old behaviour
    CHECK(b.allowance(false) == 0);
    b.charge(true, 1ull << 40);
    CHECK(b.allowance(true) == kPipeWaitUnlimited);
}

void test_shader_workers() {
    CHECK(shader_worker_count(24, nullptr) == 2);  // a quarter, at most 2
    CHECK(shader_worker_count(8, "") == 2);
    CHECK(shader_worker_count(2, nullptr) == 1);  // at least one
    CHECK(shader_worker_count(24, "0") == 0);     // PG6_SHADER_WORKERS=0: off
    CHECK(shader_worker_count(24, "7") == 7);
    CHECK(shader_worker_count(24, "99") == 16);   // explicit override capped at 16
    CHECK(shader_worker_count(24, "x") == 2);     // not a number: the default

    ShaderWorkers w;
    CHECK(!w.running());
    w.start(2);
    CHECK(w.running() && w.size() == 2);
    std::atomic<bool> release{false};
    std::atomic<int> done{0};
    w.submit([&] {
        while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ++done;
    });
    w.submit([&] { ++done; });
    // A bounded wait for an unfinished job times out instead of blocking.
    CHECK(!w.wait([&] { return done.load() == 2; }, 20ull * 1000000ull));
    release = true;
    CHECK(w.wait([&] { return done.load() == 2; }, kPipeWaitUnlimited));
    CHECK(w.wait([&] { return w.completed() == 2; }, 1000ull * 1000000ull));
    CHECK(w.outstanding() == 0);
    // Recovery: jobs not started are dropped, a running one is waited for, the workers stay usable.
    std::atomic<int> started{0};
    release = false;
    for (int i = 0; i < 2; ++i)
        w.submit([&] {
            ++started;
            while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ++done;
        });
    while (started.load() < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    for (int i = 0; i < 3; ++i) w.submit([&] { ++done; });
    std::thread releaser([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        release = true;
    });
    const uint64_t dropped = w.cancel_pending();
    releaser.join();
    CHECK(dropped == 3);  // two workers ran the two blocking jobs; the three queued ones were dropped
    CHECK(done.load() == 4);
    CHECK(w.outstanding() == 0);
    w.submit([&] { ++done; });
    CHECK(w.wait([&] { return done.load() == 5; }, 1000ull * 1000000ull));
    w.stop();
    CHECK(!w.running());
}

void test_fragment_outputs() {
    CHECK(wgsl_fragment_output_mask("@fragment fn fs_main() -> @location(0) vec4f { return vec4f(); }", "fs_main") == 1u);
    CHECK(wgsl_fragment_output_mask("struct O { @location(0) a: vec4f, @location(2) b: vec4f }\n"
                                    "@fragment fn fs_main() -> O { var o: O; return o; }", "fs_main") == 5u);
    CHECK(wgsl_fragment_output_mask("@fragment fn fs_main() {}", "fs_main") == 0u);
    CHECK(!wgsl_fragment_output_mask("@fragment fn fs_main() -> Unknown { }", "fs_main").has_value());
    CHECK(wgsl_fragment_output_mask("@fragment fn a() -> @location(1) vec4f { return vec4f(); }\n"
                                    "@fragment fn b() -> @location(3) vec4f { return vec4f(); }", "b") == 8u);
}

void test_error_scope_model() {
    CHECK(std::string(error_scope_phase(static_cast<uint16_t>(GpuOpcode::CreateRenderPipeline2))) == "pipeline_create");
    CHECK(std::string(error_scope_phase(static_cast<uint16_t>(GpuOpcode::CreateBindGroup2))) == "bind_group_create");
    CHECK(std::string(error_scope_phase(static_cast<uint16_t>(GpuOpcode::Draw))) == "pass");
    CHECK(std::string(error_scope_phase(static_cast<uint16_t>(GpuOpcode::Present))) == "present_submit");
    CHECK(std::string(error_scope_phase(static_cast<uint16_t>(GpuOpcode::WriteBuffer))) == "other");
    // off until an unattributed device error arms it; armed for a window of presents after the latest one;
    // explicit stays on; auto disarms after the error budget
    CHECK(!error_scope_active(false, 0, 0, 0, 0));
    CHECK(!error_scope_active(false, 0, 0, 5, 0));
    CHECK(error_scope_active(false, 1, 10, 10, 0));
    CHECK(error_scope_active(false, 1, 10, 10 + kErrorScopeAutoPresents, 0));
    CHECK(!error_scope_active(false, 1, 10, 11 + kErrorScopeAutoPresents, 0));
    CHECK(!error_scope_active(false, 5, 10, 10, kErrorScopeAutoErrors));
    CHECK(error_scope_active(true, 0, 0, 1000, kErrorScopeAutoErrors + 10));
    // dedupe by (message, phase, context); bounded entries, counts by message
    ErrorScopeLog log;
    log.record("validation", "bad \"thing\"", "pipeline_create", "rp1(vs=a fs=b)", 3, 10, 24);
    log.record("validation", "bad \"thing\"", "pipeline_create", "rp1(vs=a fs=b)", 4, 11, 24);
    log.record("validation", "bad \"thing\"", "present_submit", "rp1(vs=a fs=b)", 4, 12, 7);
    CHECK(log.total() == 3);
    CHECK(log.entries().size() == 2);
    CHECK(log.entries()[0].count == 2 && log.entries()[0].present_index == 3);
    CHECK(log.by_message().at("bad \"thing\"") == 3);
    CHECK(log.json().find("\\\"thing\\\"") != std::string::npos);
    for (int i = 0; i < 200; ++i) log.record("validation", "m" + std::to_string(i), "pass", "", 0, i, 6);
    CHECK(log.entries().size() == kErrorScopeMaxEntries);
    CHECK(log.entries_dropped() > 0);
    CHECK(log.by_message().size() <= kErrorScopeMaxMessages);
    CHECK(log.total() == 203);
}

void test_view_alias_model() {
    // view dimension vs the entry's (6-layer 2d texture)
    EntryViewFit f = fit_view_to_entry(1, 6, 5, 0, 6, 2);  // cube-array view, 2d entry
    CHECK(f.fit == ViewFit::Coerced && f.dim == 2 && f.layer_count == 1 && f.base_layer == 0);
    f = fit_view_to_entry(1, 6, 4, 0, 6, 3);  // cube view, 2d-array entry
    CHECK(f.fit == ViewFit::Coerced && f.dim == 3 && f.layer_count == 6);
    f = fit_view_to_entry(1, 6, 3, 0, 0, 4);  // all-layers array view, cube entry
    CHECK(f.fit == ViewFit::Coerced && f.dim == 4 && f.layer_count == 6);
    f = fit_view_to_entry(1, 12, 3, 0, 0, 5);  // 12 layers -> cube-array of 12
    CHECK(f.fit == ViewFit::Coerced && f.dim == 5 && f.layer_count == 12);
    f = fit_view_to_entry(1, 8, 3, 0, 0, 5);  // 8 layers -> cube-array of 6
    CHECK(f.fit == ViewFit::Coerced && f.layer_count == 6);
    f = fit_view_to_entry(1, 2, 3, 0, 0, 4);  // cube entry, 2 layers: no
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(1, 6, 3, 2, 0, 4);  // 4 layers remain: no
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(1, 6, 0, 0, 0, 3);  // default view of a layered texture is 2d-array already
    CHECK(f.fit == ViewFit::Same);
    f = fit_view_to_entry(1, 1, 0, 0, 0, 2);  // default view of a single layer is 2d
    CHECK(f.fit == ViewFit::Same);
    f = fit_view_to_entry(1, 6, 0, 0, 0, 2);  // default 2d-array view, 2d entry: slice 0
    CHECK(f.fit == ViewFit::Coerced && f.dim == 2 && f.layer_count == 1);
    f = fit_view_to_entry(2, 1, 0, 0, 0, 2);  // default (3d) view of a volume, 2d entry: no 2d view of a 3d texture
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(2, 1, 6, 0, 0, 3);  // nor a 2d-array one
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(2, 1, 0, 0, 0, 6);  // a volume meeting a 3d entry is left as it is
    CHECK(f.fit == ViewFit::Same && f.dim == 0);
    f = fit_view_to_entry(1, 6, 5, 0, 6, 6);  // no 3d view of a 2d texture
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(0, 1, 0, 0, 0, 6);  // nor of a 1d one
    CHECK(f.fit == ViewFit::Unfixable);
    f = fit_view_to_entry(1, 6, 2, 0, 1, 5);  // 1-layer 2d view over 6-layer texture -> cube-array of 6
    CHECK(f.fit == ViewFit::Coerced && f.dim == 5 && f.layer_count == 6);
    CHECK(needs_cube_twin(1, 64, 64, 1, 1, 0, 4) && needs_cube_twin(1, 64, 64, 3, 1, 0, 4) && needs_cube_twin(1, 64, 64, 1, 1, 0, 5) &&
          needs_cube_twin(1, 64, 32, 6, 1, 0, 4) && needs_cube_twin(1, 64, 64, 6, 1, 2, 4) && !needs_cube_twin(1, 64, 64, 6, 1, 0, 4) &&
          !needs_cube_twin(2, 64, 64, 1, 1, 0, 4) && !needs_cube_twin(1, 64, 64, 1, 4, 0, 4) && !needs_cube_twin(1, 64, 64, 1, 1, 0, 2));
    f = fit_view_to_entry(0, 1, 0, 0, 0, 1);  // 1d entries are not constrained
    CHECK(f.fit == ViewFit::Same);

    // view range vs the texture's layers / mips
    ViewRangeFit r = fit_view_range(1, 1, 1, 3, 0, 1, 0, 4);  // 2d-array view of 4 layers over 1
    CHECK(r.fit == RangeFit::Clamped && r.layers_clamped && !r.mips_clamped && r.layer_count == 1);
    r = fit_view_range(1, 6, 1, 3, 0, 0, 2, 0);  // all remaining: untouched
    CHECK(r.fit == RangeFit::Same && r.base_layer == 2 && r.layer_count == 0);
    r = fit_view_range(1, 8, 1, 3, 0, 1, 2, 8);  // layers 2..9 over 8: 2..7
    CHECK(r.fit == RangeFit::Clamped && r.base_layer == 2 && r.layer_count == 6);
    r = fit_view_range(1, 1, 3, 2, 1, 5, 0, 1);  // mips 1..5 over 3: 1..2
    CHECK(r.fit == RangeFit::Clamped && r.mips_clamped && r.base_mip == 1 && r.mip_count == 2);
    r = fit_view_range(1, 4, 1, 3, 0, 1, 4, 1);  // starts past the last layer
    CHECK(r.fit == RangeFit::Unfixable && r.base_layer == 4 && r.layer_count == 1);
    r = fit_view_range(1, 1, 2, 2, 2, 1, 0, 1);  // starts past the last mip
    CHECK(r.fit == RangeFit::Unfixable);
    r = fit_view_range(1, 4, 1, 4, 0, 1, 0, 6);  // a cube over 4 layers
    CHECK(r.fit == RangeFit::Unfixable);
    r = fit_view_range(1, 14, 1, 5, 0, 1, 0, 18);  // cube-array of 3 cubes over 14 layers: 2 cubes
    CHECK(r.fit == RangeFit::Clamped && r.layer_count == 12);
    r = fit_view_range(2, 8, 1, 6, 0, 1, 0, 0);  // a 3d texture's depth is not layers: default view is fine
    CHECK(r.fit == RangeFit::Same);
    r = fit_view_range(2, 8, 1, 6, 0, 1, 0, 8);  // ... and a layer count over it is one layer
    CHECK(r.fit == RangeFit::Clamped && r.layer_count == 1);
    r = fit_view_range(1, 6, 4, 4, 0, 4, 0, 6);  // inside
    CHECK(r.fit == RangeFit::Same);

    // buffer aliasing
    auto bind = [](uint64_t buf, uint32_t g, uint32_t b, uint64_t off, uint64_t size, bool w) {
        AliasBinding a;
        a.buffer = buf;
        a.group = g;
        a.binding = b;
        a.offset = off;
        a.size = size;
        a.writable = w;
        return a;
    };
    AliasPlan p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(1, 0, 1, 0, 64, false)});
    CHECK(p.copy.size() == 1 && p.copy[0] == 1 && p.unfixable == 0);
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, false), bind(1, 1, 0, 32, 64, true)});  // across groups, order swapped
    CHECK(p.copy.size() == 1 && p.copy[0] == 0 && p.unfixable == 0);
    // Disjoint read-only + writable on the same buffer still violate WebGPU's whole-buffer usage scope:
    // the read-only side is copied (or the writer is twinned when much smaller).
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(1, 1, 0, 64, 64, false)});  // adjacent, no overlap
    CHECK(p.copy.size() == 1 && p.copy[0] == 1 && p.unfixable == 0);
    p = plan_alias_copies({bind(1, 0, 0, 0, 1 << 20, false), bind(1, 0, 1, 2 << 20, 32, true)});  // disjoint big reader, tiny writer
    CHECK(p.copy.empty() && p.twin.size() == 1 && p.twin[0] == 1);
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(2, 1, 0, 0, 64, false)});  // other buffer
    CHECK(p.copy.empty());
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, false), bind(1, 1, 0, 0, 64, false)});  // read-only twice is fine
    CHECK(p.copy.empty() && p.unfixable == 0);
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(1, 1, 0, 0, 64, true)});  // two writers: the later one twins
    CHECK(p.copy.empty() && p.twin.size() == 1 && p.twin[0] == 1 && p.unfixable == 0);
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(1, 0, 1, 64, 64, true), bind(1, 1, 0, 32, 64, true)});
    CHECK(p.twin.size() == 1 && p.twin[0] == 2);  // 0 and 1 are disjoint: both stay on the buffer
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(2, 0, 1, 0, 64, true)});  // other buffer
    CHECK(p.twin.empty());
    p = plan_alias_copies({bind(1, 0, 0, 0, 64, true), bind(1, 0, 1, 0, 16, false), bind(1, 1, 0, 8, 16, false)});
    CHECK(p.copy.size() == 2 && p.copy[0] == 1 && p.copy[1] == 2);

    p = plan_alias_copies({bind(1, 0, 0, 0, 1 << 20, false), bind(1, 0, 1, 512, 32, true)});  // big reader, tiny writer
    CHECK(p.copy.empty() && p.twin.size() == 1 && p.twin[0] == 1);
    p = plan_alias_copies({bind(1, 0, 0, 0, 1 << 20, false), bind(1, 0, 1, 0, 1 << 19, true)});  // comparable: copy the reader
    CHECK(p.copy.size() == 1 && p.twin.empty());

    // shared read-only copies: one copy per buffer range several read-only bindings fall into
    {
        const std::vector<AliasBinding> v = {bind(1, 0, 0, 0, 4096, true),    bind(1, 0, 1, 0, 4096, false),
                                             bind(1, 0, 2, 0, 4096, false),   bind(1, 1, 0, 256, 512, false),
                                             bind(1, 1, 1, 100, 64, false),   bind(1, 1, 2, 8192, 256, false),
                                             bind(2, 1, 3, 0, 4096, false),   bind(1, 1, 4, 4096, 256, false)};
        std::vector<SharedCopy> sc = plan_shared_copies(v, {1, 2, 3, 4, 5, 6, 7}, 256);
        CHECK(sc.size() == 4);
        // 1, 2 (identical), 3 (inside at 256) and 7 (touches the end at 4096) share [0, 4352)
        CHECK(sc[0].buffer == 1 && sc[0].offset == 0 && sc[0].size == 4352);
        CHECK((sc[0].members == std::vector<size_t>{1, 2, 3, 7}));
        CHECK((sc[0].at == std::vector<uint64_t>{0, 0, 256, 4096}));
        CHECK(sc[1].offset == 100 && sc[1].size == 64 && sc[1].members.size() == 1);  // 100 is not a 256 step: own copy
        CHECK(sc[2].offset == 8192 && sc[2].members.size() == 1);  // a gap: own copy, never a copy of the gap
        CHECK(sc[3].buffer == 2 && sc[3].members.size() == 1);     // other buffer
        // every member reads its own range from the copy, inside it
        for (const SharedCopy& s : sc)
            for (size_t m = 0; m < s.members.size(); ++m) {
                CHECK(s.offset + s.at[m] == v[s.members[m]].offset);
                CHECK(s.at[m] + v[s.members[m]].size <= s.size);
                CHECK(s.at[m] % 256 == 0);
            }
        sc = plan_shared_copies(v, {}, 256);
        CHECK(sc.empty());
        sc = plan_shared_copies(v, {4, 1}, 4);  // a smaller alignment: 100 is a 4-byte step inside [0, 4096)
        CHECK(sc.size() == 1 && sc[0].size == 4096 && (sc[0].members == std::vector<size_t>{1, 4}) && sc[0].at[1] == 100);
    }

    // texture aliasing
    auto tb = [](uint64_t tex, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers, bool w) {
        AliasTexBinding t;
        t.texture = tex;
        t.base_mip = mip;
        t.mip_count = mips;
        t.base_layer = layer;
        t.layer_count = layers;
        t.writable = w;
        return t;
    };
    TexAliasPlan tp = plan_texture_alias({tb(1, 0, 1, 0, 1, true), tb(1, 0, 1, 0, 1, false)});
    CHECK(tp.copy.size() == 1 && tp.copy[0] == 1 && tp.unfixable == 0);
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, false), tb(1, 0, 4, 0, 1, true)});  // writer's mips cover the reader's
    CHECK(tp.copy.size() == 1 && tp.copy[0] == 0);
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, true), tb(1, 1, 1, 0, 1, false)});  // other mip
    CHECK(tp.copy.empty() && tp.unfixable == 0);
    tp = plan_texture_alias({tb(1, 0, 1, 0, 2, true), tb(1, 0, 1, 2, 2, false)});  // other layers
    CHECK(tp.copy.empty());
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, true), tb(2, 0, 1, 0, 1, false)});  // other texture
    CHECK(tp.copy.empty());
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, false), tb(1, 0, 1, 0, 1, false)});  // two readers
    CHECK(tp.copy.empty() && tp.unfixable == 0);
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, true), tb(1, 0, 1, 0, 1, true)});  // two writers: second twinned
    CHECK(tp.copy.empty() && tp.twin.size() == 1 && tp.twin[0] == 1 && tp.unfixable == 0);
    AliasTexBinding nw = tb(1, 0, 1, 0, 1, true);
    nw.never_written = true;
    tp = plan_texture_alias({tb(1, 0, 1, 0, 1, true), nw});  // read-only storage texture -> cheap copy, no twin
    CHECK(tp.copy.size() == 1 && tp.copy[0] == 1 && tp.twin.empty() && tp.unfixable == 0);
}

void test_binding_fit() {
    // whole 128 KiB uniform buffer -> cut to 64 KiB; a 1 KiB range stays as is
    BufferBindingFit f = fit_buffer_binding(false, 131072, 0, 0, 0, 65536); CHECK(f.ok && f.size == 65536 && f.clamped);
    f = fit_buffer_binding(false, 131072, 256, 1024, 0, 65536); CHECK(f.ok && f.size == 1024 && !f.clamped);
    f = fit_buffer_binding(false, 4096, 3840, 1024, 0, 65536); CHECK(f.ok && f.size == 256 && !fit_buffer_binding(false, 4096, 4096, 0, 0, 65536).ok);
    f = fit_buffer_binding(true, 1030, 0, 0, 0, 1u << 27); CHECK(f.ok && f.size == 1028 && f.clamped && !fit_buffer_binding(true, 2, 0, 0, 0, 1u << 27).ok);
    f = fit_buffer_binding(false, 4096, 0, 64, 256, 65536); CHECK(f.ok && f.size == 256 && f.extended && !f.padded && !fit_buffer_binding(false, 128, 0, 0, 256, 65536).ok);
    // ... with allow_pad (the remap of a compacted stage's block): a zero-padded twin of min bytes holding
    // the rest of the buffer, the copy in whole words
    f = fit_buffer_binding(false, 128, 0, 0, 256, 65536, true);
    CHECK(f.ok && f.padded && f.size == 256 && f.data_size == 128);
    f = fit_buffer_binding(false, 4096, 3968, 64, 912, 65536, true);  // a 64-byte view near the end, a 912-byte block
    CHECK(f.ok && f.padded && f.size == 912 && f.data_size == 128);
    f = fit_buffer_binding(true, 1030, 1024, 0, 64, 1u << 27, true);  // storage: 6 bytes left -> 4 copied
    CHECK(f.ok && f.padded && f.size == 64 && f.data_size == 4);
    CHECK(!fit_buffer_binding(false, 4096, 4094, 0, 256, 65536, true).ok);  // nothing whole to copy
    CHECK(!fit_buffer_binding(false, 4096, 0, 0, 131072, 65536, true).ok);  // minimum over the device limit
    f = fit_buffer_binding(false, 4096, 0, 64, 256, 65536, true);  // room in the buffer: extended, no twin
    CHECK(f.ok && f.extended && !f.padded && f.size == 256);
    // explicit bind groups (CreateBindGroup2 / manifest layouts / v1 over a reflected group): a 16-byte
    // uniform view against a 48-byte minimum, near the end of the buffer and at it
    f = fit_buffer_binding(false, 4096, 4000, 16, 48, 65536, true);  // 96 bytes left: extended in place
    CHECK(f.ok && f.extended && !f.padded && f.size == 48);
    f = fit_buffer_binding(false, 4096, 4064, 16, 48, 65536, true);  // 32 bytes left: a 48-byte twin of 32 data bytes
    CHECK(f.ok && f.padded && f.size == 48 && f.data_size == 32);
    f = fit_buffer_binding(true, 4096, 4088, 8, 50, 1u << 27, true);  // storage: min rounded up to whole words
    CHECK(f.ok && f.padded && f.size == 52 && f.data_size == 8);
    // size unknown: unchanged
    f = fit_buffer_binding(false, 0, 0, 0, 0, 65536);
    CHECK(f.ok && f.size == 0);
    // integer formats vs sample types (0 float, 1 unfilterable, 2 depth, 3 sint, 4 uint)
    CHECK(integer_sample_type_mismatch(0, 14) && integer_sample_type_mismatch(1, 15) && !integer_sample_type_mismatch(4, 14));
    CHECK(integer_sample_type_mismatch(3, 14) && integer_sample_type_mismatch(4, 22) && !integer_sample_type_mismatch(0, 22) && !integer_sample_type_mismatch(1, 16));
    // unfilterable-float-only views on a float entry: norm16 always, float32 without float32-filterable
    CHECK(unfilterable_float_mismatch(0, format_code_by_name("rg16unorm"), true) && unfilterable_float_mismatch(0, format_code_by_name("r16snorm"), true));
    CHECK(unfilterable_float_mismatch(0, format_code_by_name("rgba16unorm"), false) && !unfilterable_float_mismatch(1, format_code_by_name("rg16unorm"), true));
    CHECK(!unfilterable_float_mismatch(0, 22, true) && !unfilterable_float_mismatch(0, format_code_by_name("depth16unorm"), true));
    CHECK(unfilterable_float_mismatch(0, 16, false) && !unfilterable_float_mismatch(0, 16, true));
    CHECK(norm16_components(format_code_by_name("r16snorm")) == 1 && norm16_components(format_code_by_name("rg16unorm")) == 2 &&
          norm16_components(format_code_by_name("rgba16unorm")) == 4 && norm16_components(22) == 0 && norm16_components(16) == 0);
    // bit-exact reinterpret twin target formats (8-bit/10a2 uint/sint->unorm/snorm, explicit SRV view_format, same-bpp uint/sint)
    CHECK(bitcast_twin_target_format(25, 0) == 22 && bitcast_twin_target_format(25, 1) == 22 && bitcast_twin_target_format(26, 0) == 24);
    CHECK(bitcast_twin_target_format(3, 0) == 1 && bitcast_twin_target_format(4, 0) == 2 && bitcast_twin_target_format(12, 0) == 10 &&
          bitcast_twin_target_format(13, 0) == 11 && bitcast_twin_target_format(30, 0) == 31);
    CHECK(bitcast_twin_target_format(14, 0) == 0 && bitcast_twin_target_format(14, 1) == 16 && bitcast_twin_target_format(14, 0, 14, true) == 16 && bitcast_twin_target_format(15, 0, 0, true) == 16 && bitcast_twin_target_format(7, 0) == 0);
    CHECK(bitcast_twin_target_format(14, 1, 16, false) == 16 && bitcast_twin_target_format(14, 0, 16, false) == 0 && bitcast_twin_target_format(14, 0, 16, true) == 16 && bitcast_twin_target_format(38, 0, 40, false) == 40 && bitcast_twin_target_format(33, 0, 33, true) == 35 && bitcast_twin_target_format(41, 1) == 43);
    CHECK(cross_type_view_needs_bitcast_twin(14, 16) && !cross_type_view_needs_bitcast_twin(14, 14) && !cross_type_view_needs_bitcast_twin(22, 23) && bitcast_twin_target_format(16, 4) == 14 && bitcast_twin_target_format(16, 3) == 15 && bitcast_twin_target_format(22, 4) == 14);
    CHECK(bitcast_twin_target_format(22, 3) == 15 && bitcast_twin_target_format(14, 3) == 15 && bitcast_twin_target_format(15, 4) == 14 && bitcast_twin_target_format(9, 4) == 7 && bitcast_twin_target_format(1, 4) == 3 && bitcast_twin_target_format(40, 4) == 33);
    CHECK(bitcast_twin_target_format(43, 4) == 41 && bitcast_twin_target_format(48, 4) == 0 && bitcast_twin_target_format(50, 4) == 0 && bitcast_twin_target_format(14, 2, 14, true) == 0 && bitcast_twin_target_format(33, 0, 33, false) == 0);
    CHECK(bitcast_twin_target_format(7, 1, 5, false, true) == 5 && bitcast_twin_target_format(7, 1, 5, false, false) == 0 && norm16_cross_type_target_format(7, 0, 5, true) == 5 && norm16_cross_type_target_format(7, 1, 5, false) == 5 && norm16_cross_type_target_format(7, 1, 5, true) == 0 && norm16_cross_type_target_format(39, 0, 37, true) == 37 && norm16_cross_type_target_format(7, 0, 0, true) == 0);
    CHECK(norm16_twin_format_code(5, true) == 16 && norm16_twin_format_code(5, false) == 9 && norm16_twin_format_code(17, true) == 35 && norm16_twin_format_code(37, false) == 40);
    CHECK(float_depth_twin_wgsl_for(14, 1).find("bitcast<f32>(v)") != std::string::npos && float_depth_twin_wgsl_for(49, 4).find("texture_depth_multisampled_2d") != std::string::npos && depth_twin_ms_wgsl(DepthRead::TwinStencilRG8, 49).find("texture_multisampled_2d<u32>") != std::string::npos);
    CHECK(norm16_convert_wgsl(7, 6, false).find("bitcast<vec4i>") != std::string::npos && stencil_convert_wgsl(20, false).find("vec2i(s, s)") != std::string::npos && cube_blit_wgsl(44, 10).find("vec4f(f, f, 0.0, 1.0)") != std::string::npos);
}

void test_device_error_kinds() {
    // numbers fold (decimal and 0x hex), newlines collapse; words with digits after a letter keep the letter
    CHECK(normalize_device_error("The number of storage buffers (26) in the Compute stage exceeds the maximum per-stage limit (16).\n"
                                 " - While validating binding counts\n") ==
          "The number of storage buffers (N) in the Compute stage exceeds the maximum per-stage limit (N). - While "
          "validating binding counts");
    CHECK(normalize_device_error("offset 0x1F0 texture_2d") == "offset N texture_Nd");
    DeviceErrorKinds k;
    k.record(31, "limit (13) exceeded");
    k.record(31, "limit (29) exceeded");
    k.record(7, "limit (29) exceeded");
    k.record(kDeviceErrorWorkerOpcode, "worker thing", 5);
    CHECK(k.total() == 8);
    CHECK(k.count(31, "limit (1) exceeded") == 2);
    CHECK(k.count(7, "limit (1) exceeded") == 1);
    const std::string j = k.json();
    CHECK(j.find("{\"count\": 5, \"opcode\": 65535, \"cascade\": false, \"text\": \"worker thing\"}") < j.find("\"opcode\": 31"));
    for (int i = 0; i < 100; ++i) k.record(9, "kind " + std::string(1, static_cast<char>('A' + i % 26)) + std::string(1, static_cast<char>('a' + i / 26)));
    CHECK(k.total() == 108);
    CHECK(j.size() < k.json().size());
    {
        DeviceErrorKinds c;
        c.record(1, "root failure", 2);
        c.record(1, "Entry point pg6_missing_entry doesn't exist", 3);
        c.record(2, "[Invalid CommandBuffer \"x\"] is invalid due to a previous error.");
        c.record(2, "[Invalid BindGroup] is invalid.");
        c.record(2, "[Invalid BindGroupLayout] is invalid.");
        c.record(2, "[Invalid PipelineLayout] is invalid.");
        CHECK(c.root_total() == 2 && c.cascade_total() == 7 && c.total() == 9);
        const std::string cj = c.json();
        CHECK(cj.find("\"cascade_total\": 7") != std::string::npos);
        CHECK(cj.find("\"cascade\": true, \"text\": \"Entry point pgN_missing_entry") != std::string::npos);
        CHECK(cj.find("\"cascade\": false, \"text\": \"root failure\"") != std::string::npos);
    }
    {
        // the recovery replay re-raising a known error: no new root error and no row of its own
        DeviceErrorKinds r;
        r.record(22, "storage buffers (17) over the limit (16)");
        r.record_replayed(3);
        CHECK(r.total() == 1 && r.root_total() == 1 && r.replayed_total() == 3);
        CHECK(r.count(22, "storage buffers (1) over the limit (1)") == 1);
        const std::string rj = r.json();
        CHECK(rj.find("\"replayed_total\": 3") != std::string::npos);
        CHECK(rj.find("\"count\": 3") == std::string::npos);
    }
    CHECK(k.json().find("\"other\": 0") == std::string::npos);  // past the row cap the rest is "other"
}

// Bytes the copies zero per (mip, slice, row) texel row: every pending texel exactly once.
uint64_t copied_bytes(const std::vector<ZeroCopy>& copies) {
    uint64_t n = 0;
    for (const ZeroCopy& c : copies) n += c.bytes;
    return n;
}

void test_adapter_model() {
    const AdapterIdentity gpu{"d3d12", 0x10de, 0x2783, false, "NVIDIA GeForce RTX 4070 SUPER"};
    const AdapterIdentity warp{"d3d12", 0x1414, 0x8c, true, "Microsoft Basic Render Driver"};
    CHECK(same_adapter(gpu, gpu));
    CHECK(!same_adapter(gpu, warp));  // the CPU adapter a new instance hands out while the GPU is not open
    AdapterIdentity other = gpu;
    other.description = "renamed";
    CHECK(same_adapter(gpu, other));  // the description is for the log only
    other.backend = "vulkan";
    CHECK(!same_adapter(gpu, other));
    CHECK(same_adapter(warp, warp));  // --adapter warp runs stay on WARP

    // #2707: the list a recovery's new instance offers. WARP only (the GPU's D3D12 device cannot be created
    // yet): nothing to take, the attempt fails and is retried; the log names what was offered.
    AdapterIdentity run = gpu;
    run.luid = 0x1000;
    CHECK(pick_recovery_adapter(run, {warp}) == -1);
    CHECK(pick_recovery_adapter(run, {}) == -1);
    CHECK(describe_offered_adapters({warp}) == "Microsoft Basic Render Driver (CPU)");
    CHECK(describe_offered_adapters({}) == "no adapter");
    // The GPU back, listed after WARP (the order of the list does not matter): it is taken, never WARP.
    AdapterIdentity back = gpu;
    back.luid = 0x1000;
    CHECK(pick_recovery_adapter(run, {warp, back}) == 1);
    CHECK(describe_offered_adapters({warp, back}) == "Microsoft Basic Render Driver (CPU) | NVIDIA GeForce RTX 4070 SUPER");
    // Another GPU (other device id / vendor) is not the run's.
    AdapterIdentity igpu{"d3d12", 0x8086, 0x9a49, false, "Intel(R) Iris(R) Xe Graphics", 0x2000};
    CHECK(pick_recovery_adapter(run, {igpu, warp}) == -1);
    CHECK(pick_recovery_adapter(run, {igpu, warp, back}) == 2);
    // Two identical GPUs: the run's LUID decides; without one (or when it changed) the first of them.
    AdapterIdentity twin = gpu;
    twin.luid = 0x3000;
    CHECK(pick_recovery_adapter(run, {twin, back}) == 1);
    CHECK(pick_recovery_adapter(gpu, {twin, back}) == 0);  // the run's LUID unknown
    run.luid = 0x4000;                                     // the LUID changed with the reset: still the same GPU
    CHECK(pick_recovery_adapter(run, {warp, twin, back}) == 1);
    // A WARP run stays on WARP and never picks a GPU.
    CHECK(pick_recovery_adapter(warp, {gpu, warp}) == 1);
    CHECK(pick_recovery_adapter(warp, {gpu}) == -1);

    // The retry schedule: first attempt at once, then 0.25 .. 6 s, within the title's 30 s watchdog.
    CHECK(recovery_backoff_ms(0) == 0 && recovery_backoff_ms(1) == 250 && recovery_backoff_ms(2) == 500);
    CHECK(recovery_backoff_ms(5) == 4000 && recovery_backoff_ms(6) == 6000 && recovery_backoff_ms(40) == 6000);
    uint32_t waiting = 0;
    for (int a = 0; a < kRecoveryAttempts; ++a) waiting += recovery_backoff_ms(a);
    CHECK(kRecoveryAttempts >= 7 && waiting == 13750 && waiting < 20000);
}
// The in-flight record of a device loss keeps the OLDEST incomplete submits: a hang is the oldest one, so a
// full record drops the newer submits (summarised) and completions prune the finished ones.
void test_inflight_record() {
    using namespace playgta6::gpu::native_exec;
    struct Sub {
        uint64_t seq = 0, frame = 0, draws = 0, dispatches = 0;
    };
    const auto sub = [](uint64_t seq) { return Sub{seq, 100 + seq, 2, 3}; };

    // More than 64 in flight, none finished: the oldest 64 stay, the 36 newer ones are summarised.
    InflightRecord<Sub> rec;
    for (uint64_t i = 0; i < 100; ++i) rec.track(sub(i));
    CHECK(rec.kept().size() == kInflightRecordCapacity);
    CHECK(rec.oldest() && rec.oldest()->seq == 0 && rec.kept().back().seq == 63);
    CHECK(rec.dropped_total() == 36);
    auto d = rec.dropped_summary();
    CHECK(d.count == 36 && d.first_seq == 64 && d.last_seq == 99 && d.first_frame == 164 && d.last_frame == 199);
    CHECK(d.draws == 72 && d.dispatches == 108);

    // Completions prune finished submits (and everything older); the dropped ones that finished leave the summary.
    rec.complete(9);
    CHECK(rec.kept().size() == 54 && rec.oldest()->seq == 10);
    CHECK(rec.dropped_summary().count == 36);
    rec.complete(69);
    CHECK(rec.kept().empty() && !rec.oldest());
    d = rec.dropped_summary();
    CHECK(d.count == 30 && d.first_seq == 70 && d.last_seq == 99);
    CHECK(!rec.empty());  // dropped work still in flight: the loss record is not empty
    rec.complete(99);
    CHECK(rec.empty() && rec.dropped_summary().count == 0);

    // Room freed by a completion is used again by the next submit; the incomplete older ones keep their place.
    InflightRecord<Sub> small(3);
    for (uint64_t i = 0; i < 5; ++i) small.track(sub(i));  // kept 0..2, dropped 3, 4
    small.complete(0);
    small.track(sub(5));  // kept 1, 2, 5
    CHECK(small.kept().size() == 3 && small.oldest()->seq == 1 && small.kept().back().seq == 5);
    small.complete(3);  // 1, 2 and the dropped 3 are done; 5 stays, the dropped 4 is still in flight
    CHECK(small.kept().size() == 1 && small.oldest()->seq == 5);
    d = small.dropped_summary();
    CHECK(d.count == 1 && d.first_seq == 4 && d.last_seq == 4);
    small.clear();
    CHECK(small.empty() && small.dropped_total() == 0);
}

// The in-flight record's compute shader list: inline WGSL modules (the runtime's helpers, no pack hash) are
// told apart by their text hash instead of lumped under "cs": 0; pack shaders print as before.
void test_inflight_sub_pipes() {
    using namespace playgta6::gpu::native_exec;
    SubPipeTally t;
    const SubPipeKey pack{0x71a0ed0b8583b7faull, 0}, clamp{0, 0x1111ull}, copy{0, 0x2222ull}, unknown{};
    t.note(pack, 3600, false);
    t.note(clamp, 1, false);
    t.note(clamp, 2, false);
    t.note(copy, 14400, false);
    t.note(unknown, 0, true);
    const std::string j = t.json();
    // Indirect first, then by dispatch count; equal counts by hash, then text hash.
    CHECK(j == "[{\"cs\": \"0x0000000000000000\", \"dispatches\": 1, \"indirect\": 1, \"direct_groups\": 0, \"max_groups\": 0}, "
               "{\"cs\": \"0x0000000000000000\", \"inline\": \"0x0000000000001111\", \"dispatches\": 2, \"indirect\": 0, \"direct_groups\": 3, \"max_groups\": 2}, "
               "{\"cs\": \"0x0000000000000000\", \"inline\": \"0x0000000000002222\", \"dispatches\": 1, \"indirect\": 0, \"direct_groups\": 14400, \"max_groups\": 14400}, "
               "{\"cs\": \"0x71a0ed0b8583b7fa\", \"dispatches\": 1, \"indirect\": 0, \"direct_groups\": 3600, \"max_groups\": 3600}]");
    t.clear();
    CHECK(t.json() == "[]");
    // Past kMaxListed shaders the rest is summarised.
    for (uint64_t i = 1; i <= SubPipeTally::kMaxListed + 2; ++i) t.note(SubPipeKey{i, 0}, 1, false);
    CHECK(t.json().find("{\"more\": 2, \"more_dispatches\": 2}]") != std::string::npos);
}

// Per-submit GPU-busy time: a submit queued behind a running one is charged only from the previous
// completion, so a long submit does not make the ones behind it look long too.
// --gpu-time-per-dispatch: when a pass is split, and that the pass-level timestamps then land on single shaders.
void test_time_split() {
    TimeSplitPass none;  // no open pass: the next op opens a fresh timed pass itself
    CHECK(!time_split_wanted(true, true, none, true, 0xa));
    TimeSplitPass fresh{true, true, 0xa, 0, false};  // compute pass of 0xa, no dispatch yet
    CHECK(!time_split_wanted(true, true, fresh, true, 0xa));
    CHECK(time_split_wanted(true, true, fresh, true, 0xb));  // a differently keyed first dispatch
    TimeSplitPass ran = fresh;
    ran.ops = 1;
    CHECK(time_split_wanted(true, true, ran, true, 0xa));  // compute: a pass per dispatch, same shader too
    CHECK(!time_split_wanted(false, true, ran, true, 0xb));  // off by default
    CHECK(!time_split_wanted(true, false, ran, true, 0xb));  // no free query: never split for nothing
    TimeSplitPass untimed = fresh;
    untimed.timed = false;  // resumed without timestamps
    CHECK(time_split_wanted(true, true, untimed, true, 0xa));
    // Render: a pass per run of draws of one pipeline.
    TimeSplitPass rp{true, true, 0xa, 5, false};
    CHECK(!time_split_wanted(true, true, rp, false, 0xa));
    CHECK(time_split_wanted(true, true, rp, false, 0xb));
    rp.discards = true;  // a discarded attachment would be reloaded as undefined: never split
    CHECK(!time_split_wanted(true, true, rp, false, 0xb));

    // Attribution: a frame of dispatches whose GPU time is known. Without the split one pass is keyed to its first
    // shader and carries all the time; with it each dispatch is a pass of its own and the 193 ms one is named.
    struct Op { uint64_t key; uint64_t ns; };
    const Op ops[] = {{0xa, 1000000}, {0xb, 193000000}, {0xa, 2000000}, {0xc, 500000}};
    for (const bool split : {false, true}) {
        playgta6::gpu::d3d12_guest::GpuTimeTable table;
        playgta6::gpu::d3d12_guest::GpuTimeRing ring(2, 16);
        const int slot = ring.begin_frame();
        std::vector<uint64_t> pass_ns;  // measured time of each pass, in begin order
        TimeSplitPass p;
        for (const Op& op : ops) {
            if (!p.open || time_split_wanted(split, ring.has_room(), p, true, op.key)) {
                uint32_t b = 0, e = 0;
                CHECK(ring.add_pass(p.open ? op.key : ops[0].key, playgta6::gpu::d3d12_guest::GpuPassKind::Compute, &b, &e));
                p = TimeSplitPass{true, true, p.open ? op.key : ops[0].key, 0, false};
                pass_ns.push_back(0);
            }
            pass_ns.back() += op.ns;
            ++p.ops;
        }
        CHECK(ring.end_frame(slot) == pass_ns.size());
        std::vector<uint64_t> ticks;
        uint64_t t = 100;
        for (uint64_t ns : pass_ns) {
            ticks.push_back(t);
            ticks.push_back(t + ns);
            t += ns + 10;
        }
        ring.complete(slot, ticks.data(), ticks.size(), 1.0, table);
        const auto by_max = table.top_by_max(4);
        if (!split) {
            CHECK(pass_ns.size() == 1);  // one pass, keyed to 0xa: 0xb's 193 ms is charged to it
            CHECK(by_max.size() == 1 && by_max[0].hash == 0xa && by_max[0].stats.max_ns == 196500000);
        } else {
            CHECK(pass_ns.size() == 4);
            CHECK(by_max.size() == 3 && by_max[0].hash == 0xb && by_max[0].stats.max_ns == 193000000);
            CHECK(by_max[1].hash == 0xa && by_max[1].stats.passes == 2 && by_max[1].stats.total_ns == 3000000);
            CHECK(by_max[1].stats.max_ns == 2000000 && by_max[2].hash == 0xc);
            CHECK(table.top(1)[0].hash == 0xb);
        }
    }
}

void test_submit_gpu_times() {
    using namespace playgta6::gpu::native_exec;
    constexpr uint64_t ms = 1000000ull;
    SubmitGpuTimes t;
    CHECK(t.note(0, 3 * ms) == 3 * ms);              // < 4 ms
    CHECK(t.note(1 * ms, 2203 * ms) == 2200 * ms);   // queued behind the first: busy from 3 ms, >= 2000 ms
    CHECK(t.note(10 * ms, 2263 * ms) == 60 * ms);    // submitted while the second ran
    CHECK(t.note(5000 * ms, 5000 * ms) == 0);        // idle GPU, done at once: < 1 ms
    CHECK(t.total() == 4 && t.max_ns() == 2200 * ms);
    CHECK(t.count(0) == 1 && t.count(1) == 1 && t.count(4) == 1 && t.count(SubmitGpuTimes::kBuckets - 1) == 1);
    CHECK(t.json() == "{\"submits\": 4, \"busy_ms\": 2263, \"max_ms\": 2200, \"buckets\": {\"<1ms\": 1, \"<4ms\": 1, "
                      "\"<16ms\": 0, \"<50ms\": 0, \"<100ms\": 1, \"<250ms\": 0, \"<500ms\": 0, \"<1000ms\": 0, "
                      "\"<2000ms\": 0, \">=2000ms\": 1}}");
    // A new device: completions restart from its own submits.
    t.reset_timeline();
    CHECK(t.note(100 * ms, 120 * ms) == 20 * ms);
    // Submits >= 1 s: the 2200 ms one only (999 ms and 1000 ms bracket the edge).
    CHECK(t.slow() == 1);
    t.note(10000 * ms, 10999 * ms);
    CHECK(t.slow() == 1);
    t.note(20000 * ms, 21000 * ms);
    CHECK(t.slow() == 2);
}

// The per-submit split triggers on synthetic estimates: 250 ms average budget, 1 s recent-worst-case budget.
void test_submit_split_trigger() {
    using namespace playgta6::gpu::native_exec;
    constexpr uint64_t ms = 1000000ull;
    auto trig = [&](uint64_t avg_est, uint64_t worst_est, uint64_t avg_budget = 250000000ull, uint64_t worst_budget = 1000000000ull) {
        return submit_split_trigger(avg_budget, avg_est, worst_budget, worst_est);
    };
    CHECK(trig(0, 0) == SubmitSplit::None);
    CHECK(trig(15 * ms, 999 * ms) == SubmitSplit::None);           // under both
    // The pack9 submit: ~15 ms by average but ~3.5 s by worst case -> only the worst-case trigger fires.
    CHECK(trig(15 * ms, 3500 * ms) == SubmitSplit::WorstCase);
    CHECK(trig(15 * ms, 1000 * ms) == SubmitSplit::WorstCase);     // at the threshold
    CHECK(trig(250 * ms, 300 * ms) == SubmitSplit::AvgBudget);     // the average budget as before
    CHECK(trig(300 * ms, 3500 * ms) == SubmitSplit::AvgBudget);    // both fire: the average one is reported
    // 0 turns a trigger off.
    CHECK(trig(15 * ms, 3500 * ms, 250 * ms, 0) == SubmitSplit::None);
    CHECK(trig(300 * ms, 3500 * ms, 0, 1000 * ms) == SubmitSplit::WorstCase);
    CHECK(trig(300 * ms, 3500 * ms, 0, 0) == SubmitSplit::None);

    // Walk a submit pass by pass: 1735 passes of a key averaging 8 us whose worst case is 2 ms: the average
    // never reaches 250 ms, the summed worst case splits every ~500 passes at the 1 s budget.
    uint64_t avg = 0, worst = 0, splits = 0, avg_splits = 0;
    for (int i = 0; i < 1735; ++i) {
        avg += 8000;
        worst += 2 * ms;
        const SubmitSplit s = trig(avg, worst);
        if (s != SubmitSplit::None) {
            ++(s == SubmitSplit::WorstCase ? splits : avg_splits);
            avg = worst = 0;  // a split resets the open submit's estimates
        }
    }
    CHECK(avg_splits == 0 && splits == 3);
}

// The count-based cut: a submit is cut at a pass boundary after N passes or N indirect dispatches, whatever the
// GPU-time estimates say.
void test_submit_count_cut() {
    using namespace playgta6::gpu::native_exec;
    constexpr uint64_t ms = 1000000ull;
    // Both budgets off or far away: only the counts decide.
    auto cnt = [&](uint64_t passes, uint64_t indirect, uint64_t max_passes = 512, uint64_t max_indirect = 256) {
        return submit_split_trigger(250 * ms, 15 * ms, 1000 * ms, 15 * ms, max_passes, passes, max_indirect, indirect);
    };
    CHECK(cnt(0, 0) == SubmitSplit::None);
    CHECK(cnt(511, 255) == SubmitSplit::None);
    CHECK(cnt(512, 0) == SubmitSplit::CountPasses);
    CHECK(cnt(0, 256) == SubmitSplit::CountIndirect);
    CHECK(cnt(512, 256) == SubmitSplit::CountPasses);          // both: the passes one is reported
    CHECK(cnt(100000, 100000, 0, 0) == SubmitSplit::None);     // 0 = off
    CHECK(cnt(100000, 3, 0, 256) == SubmitSplit::None);
    CHECK(cnt(3, 100000, 512, 0) == SubmitSplit::None);
    // A time budget that fires wins over the counts.
    CHECK(submit_split_trigger(250 * ms, 300 * ms, 0, 0, 512, 600, 0, 0) == SubmitSplit::AvgBudget);
    CHECK(submit_split_trigger(0, 0, 1000 * ms, 1500 * ms, 512, 600, 0, 0) == SubmitSplit::WorstCase);
    // Direct dispatches: a cut after max_dispatches of them; passes and indirect win when they fire too, 0 = off.
    auto dsp = [&](uint64_t dispatches, uint64_t max_dispatches) {
        return submit_split_trigger(250 * ms, 15 * ms, 1000 * ms, 15 * ms, 512, 0, 256, 0, max_dispatches, dispatches);
    };
    CHECK(dsp(127, 128) == SubmitSplit::None);
    CHECK(dsp(128, 128) == SubmitSplit::CountDispatches);
    CHECK(dsp(100000, 0) == SubmitSplit::None);
    CHECK(submit_split_trigger(250 * ms, 15 * ms, 1000 * ms, 15 * ms, 512, 600, 256, 0, 128, 500) == SubmitSplit::CountPasses);
    CHECK(submit_split_trigger(250 * ms, 15 * ms, 1000 * ms, 15 * ms, 512, 0, 256, 300, 128, 500) == SubmitSplit::CountIndirect);
    CHECK(submit_split_trigger(250 * ms, 300 * ms, 0, 0, 0, 0, 0, 0, 128, 500) == SubmitSplit::AvgBudget);
    // The old four-argument form is unchanged (the counts default to off).
    CHECK(submit_split_trigger(250 * ms, 15 * ms, 1000 * ms, 15 * ms) == SubmitSplit::None);

    // The lost pack9 submit: ~3,250 passes of one dispatch, estimated at 15 ms (4.6 us each): the budgets never
    // fire, the pass count cuts it into submits of at most 512 passes.
    uint64_t passes = 0, est = 0, submits = 0, max_passes_seen = 0;
    for (int i = 0; i < 3250; ++i) {
        ++passes;
        est += 4600;
        if (cnt(passes, 0) != SubmitSplit::None) {
            max_passes_seen = std::max(max_passes_seen, passes);
            ++submits;
            passes = est = 0;
        }
    }
    CHECK(submits == 6 && max_passes_seen == 512 && passes == 3250 - 6 * 512);
    // 270 indirect dispatches (the other pack9 pass) cut at 256.
    uint64_t indirect = 0, cuts = 0;
    for (int i = 0; i < 270; ++i) {
        ++indirect;
        if (cnt(1, indirect) == SubmitSplit::CountIndirect) {
            ++cuts;
            indirect = 0;
        }
    }
    CHECK(cuts == 1 && indirect == 14);
}

// BreadcrumbLog: per submit the passes in order with their dispatches, named by a loss record.
void test_breadcrumb_log() {
    using namespace playgta6::gpu::native_exec;
    BreadcrumbLog log;
    auto key = [](uint64_t h, uint64_t inl = 0) {
        SubPipeKey k;
        k.hash = h;
        k.inline_hash = inl;
        return k;
    };
    // Submit 5: a compute pass of 3 dispatches (one indirect), a render pass of 2 draws, a compute pass of an inline
    // helper, an empty compute pass.
    log.note_dispatch(key(0xaa), false);
    log.note_dispatch(key(0xbb), true);
    log.note_dispatch(key(0xaa), false);
    log.end_pass(true, 0xaa, 0);
    log.end_pass(false, 0xcc, 2);
    log.note_dispatch(key(0, 0x1234), false);
    log.end_pass(true, 0, 0);
    log.end_pass(true, 0xdd, 0);
    CHECK(log.open_passes() == 4);
    log.seal(5);
    CHECK(log.open_passes() == 0);
    const BreadcrumbSubmit* sub = log.find(5);
    CHECK(sub && sub->passes.size() == 4 && sub->dispatches.size() == 4);
    if (!sub) return;
    CHECK(sub->passes[0].dispatches == 3 && sub->passes[0].indirect == 1 && sub->passes[0].first_dispatch == 0);
    CHECK(sub->passes[1].dispatches == 0 && sub->passes[1].draws == 2 && !sub->passes[1].compute);
    CHECK(sub->passes[2].dispatches == 1 && sub->passes[2].first_dispatch == 3);
    CHECK(sub->passes[3].dispatches == 0 && sub->passes[3].first_dispatch == 4);

    const std::string j = BreadcrumbLog::json(*sub);
    CHECK(j.find("{\"seq\": 5, \"passes\": 4, \"pass_list\": [{\"index\": 0, \"kind\": \"compute\", \"key\": \"0x00000000000000aa\"") == 0);
    CHECK(j.find("\"dispatch_list\": [{\"cs\": \"0x00000000000000aa\"}, {\"cs\": \"0x00000000000000bb\", \"indirect\": true}, "
                 "{\"cs\": \"0x00000000000000aa\"}]") != std::string::npos);
    CHECK(j.find("{\"index\": 1, \"kind\": \"render\", \"key\": \"0x00000000000000cc\", \"dispatches\": 0, \"indirect\": 0, \"draws\": 2}") !=
          std::string::npos);
    CHECK(j.find("\"inline\": \"0x0000000000001234\"") != std::string::npos);  // the helper has no pack hash

    // Completions prune the log in order; only the first 8 passes of a submit are listed.
    for (int i = 0; i < 20; ++i) log.end_pass(true, 1, 0);
    log.seal(6);
    CHECK(log.submits().size() == 2);
    const std::string big = BreadcrumbLog::json(*log.find(6));
    CHECK(big.find("\"passes\": 20") != std::string::npos && big.find("{\"index\": 7,") != std::string::npos &&
          big.find("{\"index\": 8,") == std::string::npos);
    log.complete(5);
    CHECK(!log.find(5) && log.find(6) && log.submits().size() == 1);
    log.complete(6);
    CHECK(log.submits().empty());
    // More dispatches than the log keeps: the pass still counts them, the list is cut.
    for (size_t i = 0; i < BreadcrumbLog::kMaxDispatches + 5; ++i) log.note_dispatch(key(7), false);
    log.end_pass(true, 7, 0);
    log.seal(7);
    CHECK(log.find(7) && log.find(7)->truncated && log.find(7)->passes[0].dispatches == BreadcrumbLog::kMaxDispatches + 5);
    CHECK(BreadcrumbLog::json(*log.find(7)).find("\"dispatches_truncated\": true") != std::string::npos);
    log.clear();
    CHECK(log.submits().empty() && log.open_passes() == 0);
}

// compute_pass_max_dispatches: the pass ends before the dispatch that would exceed the limit; together with the
// submit budgets a pass of hundreds of dispatches is no longer one unsplittable submit.
void test_compute_pass_split() {
    using namespace playgta6::gpu::native_exec;
    CHECK(!compute_pass_split_wanted(0, 100000));  // 0 = off
    CHECK(!compute_pass_split_wanted(128, 0));
    CHECK(!compute_pass_split_wanted(128, 127));
    CHECK(compute_pass_split_wanted(128, 128));

    // The pack9 pass: 762 dispatches in one pass, ~3 ms each by the recent worst case. The budgets are checked at a
    // pass boundary (Encoder::cut), over the estimate of the passes encoded so far.
    constexpr uint64_t ms = 1000000ull;
    constexpr uint32_t kDispatches = 762;
    for (const uint32_t limit : {0u, 128u, 64u}) {
        uint32_t in_pass = 0, passes = 1, splits = 0, max_in_pass = 0, submits = 0;
        uint64_t worst = 0, max_submit_worst = 0;
        for (uint32_t d = 0; d < kDispatches; ++d) {
            if (compute_pass_split_wanted(limit, in_pass)) {
                ++splits;
                ++passes;
                max_in_pass = std::max(max_in_pass, in_pass);
                in_pass = 0;
                if (submit_split_trigger(250 * ms, 0, 1000 * ms, worst) != SubmitSplit::None) {
                    ++submits;
                    max_submit_worst = std::max(max_submit_worst, worst);
                    worst = 0;
                }
            }
            ++in_pass;
            worst += 3 * ms;
        }
        max_in_pass = std::max(max_in_pass, in_pass);
        max_submit_worst = std::max(max_submit_worst, worst);
        if (limit == 0) {  // one pass, one submit of ~2.3 s by the worst case: the TDR territory
            CHECK(passes == 1 && splits == 0 && submits == 0 && max_in_pass == kDispatches);
            CHECK(max_submit_worst == kDispatches * 3 * ms);
        } else {  // every pass holds at most `limit` dispatches and no submit runs more than a pass past the budget
            CHECK(max_in_pass == limit);
            CHECK(splits == (kDispatches - 1) / limit && passes == splits + 1);
            CHECK(submits >= 1);
            CHECK(max_submit_worst < 1000 * ms + limit * 3 * ms);
        }
    }
}

// A runtime helper's text in one line: declarations, the @compute line, the entry point and its first statement.
void test_inline_wgsl_signature() {
    using namespace playgta6::gpu::native_exec;
    const std::string copy =
        "@group(0) @binding(0) var src: texture_2d<f32>;\n"
        "@group(0) @binding(1) var dst: texture_storage_2d<rgba8unorm, write>;\n"
        "@compute @workgroup_size(8, 8, 1)\n"
        "fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "  if (any(id.xy >= textureDimensions(dst))) { return; }\n"
        "  textureStore(dst, id.xy, textureLoad(src, id.xy, 0));\n"
        "}\n";
    CHECK(inline_wgsl_signature(copy) ==
          "@group(0) @binding(0) var src: texture_2d<f32>; | @group(0) @binding(1) var dst: "
          "texture_storage_2d<rgba8unorm, write>; | @compute @workgroup_size(8, 8, 1) | fn cs_main(@builtin("
          "global_invocation_id) id: vec3<u32>) { | if (any(id.xy >= textureDimensions(dst))) { return; }");
    // The entry point on the @compute line; other functions are skipped.
    const std::string one = "const N: u32 = 4u;\nfn helper() -> u32 { return 1u; }\n"
                            "@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n"
                            "    let i = g.x;\n    x[i] = 0u;\n}\n";
    CHECK(inline_wgsl_signature(one) ==
          "const N: u32 = 4u; | @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) { | let i = g.x;");
    CHECK(inline_wgsl_signature(copy, 20).size() == 20);
    CHECK(inline_wgsl_signature("").empty());
}

void test_gpu_stall_watch() {
    constexpr uint64_t ms = 1000000ull;
    GpuStallWatch w(8000 * ms);
    CHECK(!w.sample(0, 0, 1 * ms));            // idle
    CHECK(!w.sample(3, 0, 10 * ms));           // work pending: the clock starts
    CHECK(!w.sample(3, 1, 5000 * ms));         // progress restarts it
    CHECK(!w.sample(3, 1, 12000 * ms));        // 7 s without progress: not yet
    CHECK(w.stalled_ns(12000 * ms) == 7000 * ms);
    CHECK(w.sample(3, 1, 13001 * ms));         // > 8 s: remove the device
    CHECK(!w.sample(3, 1, 20000 * ms));        // once per stall
    CHECK(!w.sample(3, UINT64_MAX, 20100 * ms));  // removed: the fence reports UINT64_MAX, idle again
    CHECK(w.stalled_ns(20100 * ms) == 0);
    CHECK(!w.sample(5, 3, 30000 * ms));        // a new stall needs its own 8 s
    CHECK(!w.sample(5, 3, 37000 * ms));
    CHECK(w.sample(5, 3, 38001 * ms));
    w.reset();
    CHECK(!w.sample(1, 0, 40000 * ms));
    GpuStallWatch off(0);
    CHECK(!off.sample(1, 0, 0));
    CHECK(!off.sample(1, 0, UINT64_MAX / 2));
    CHECK(gpu_stall_threshold_ns(nullptr) == kDefaultGpuStallNs);
    CHECK(gpu_stall_threshold_ns("0") == 0);
    CHECK(gpu_stall_threshold_ns("2500") == 2500 * ms);
    CHECK(gpu_stall_threshold_ns("x") == kDefaultGpuStallNs);
    CHECK(gpu_stall_threshold_ns("-1") == kDefaultGpuStallNs);
}
// A fence that never advances: submits are signaled, nothing completes (the GPU stall of #663).
struct NeverFence {
    uint64_t signaled = 0, completed = 0;
};

void test_gpu_stall_monitor_fake_fence() {
    constexpr uint64_t ms = 1000000ull;
    CHECK(kDefaultGpuStallNs == 10000 * ms);  // below the title's ~30 s main-loop watchdog
    // Stop: a fence that never advances fires exactly once, at the threshold, with the stop action.
    {
        GpuStallMonitor mon(10000 * ms, GpuStallAction::Stop);
        NeverFence f;
        f.signaled = 28;  // 28 submits in flight
        uint64_t fired_at = 0, fires = 0;
        for (uint64_t t = 1000; t <= 40000; t += 250) {
            const GpuStallMonitor::Step st = mon.step(f.signaled, f.completed, t * ms);
            if (st.fired) {
                ++fires;
                fired_at = t;
                CHECK(st.action == GpuStallAction::Stop);
                CHECK(st.stalled_ns >= 10000 * ms);
            }
        }
        CHECK(fires == 1);
        CHECK(fired_at >= 11000 && fired_at <= 11250);  // 10 s after the first sample with work pending
        CHECK(mon.events() == 1 && mon.stops() == 1 && mon.recoveries() == 0);
        CHECK(mon.max_stalled_ns() >= 38000 * ms);
    }
    // Recover: counted per stall; the device removal ends one (UINT64_MAX = idle), the next needs its own 10 s.
    {
        GpuStallMonitor mon(10000 * ms, GpuStallAction::Recover);
        NeverFence f;
        f.signaled = 5;
        uint64_t t = 1000;
        for (; t <= 12000; t += 250) mon.step(f.signaled, f.completed, t * ms);
        CHECK(mon.events() == 1 && mon.recoveries() == 1 && mon.stops() == 0);
        CHECK(!mon.step(f.signaled, UINT64_MAX, (t += 250) * ms).fired);  // removed: the fence reports "all done"
        mon.reset();                                                      // the recovery's new device and fence
        f = {3, 0};
        const uint64_t t0 = (t += 250);
        bool again = false;
        for (; t <= t0 + 9000; t += 250) again = again || mon.step(f.signaled, f.completed, t * ms).fired;
        CHECK(!again);  // 9 s into the second stall
        again = mon.step(f.signaled, f.completed, (t0 + 10250) * ms).fired;
        CHECK(again && mon.events() == 2 && mon.recoveries() == 2);
    }
    // Report: logged and counted, no stop and no recovery.
    {
        GpuStallMonitor mon(1000 * ms, GpuStallAction::Report);
        mon.step(2, 0, 100 * ms);
        const GpuStallMonitor::Step st = mon.step(2, 0, 1200 * ms);
        CHECK(st.fired && st.action == GpuStallAction::Report);
        CHECK(mon.events() == 1 && mon.stops() == 0 && mon.recoveries() == 0);
    }
    // A GPU that keeps progressing (even slowly), and one that is idle, never fires.
    {
        GpuStallMonitor mon(10000 * ms, GpuStallAction::Stop);
        bool fired = false;
        uint64_t completed = 0;
        for (uint64_t t = 1000; t <= 120000; t += 250) {
            if (t % 5000 == 0) ++completed;  // one submit every 5 s: slow, not stalled
            fired = fired || mon.step(completed + 4, completed, t * ms).fired;
        }
        CHECK(!fired);
        for (uint64_t t = 121000; t <= 200000; t += 250) fired = fired || mon.step(9, 9, t * ms).fired;  // idle
        CHECK(!fired && mon.events() == 0);
    }
    // 0 = off.
    {
        GpuStallMonitor mon(0, GpuStallAction::Stop);
        CHECK(!mon.step(5, 0, 1).fired && !mon.step(5, 0, UINT64_MAX / 2).fired);
    }
}

void test_gpu_stall_action_and_record() {
    CHECK(parse_gpu_stall_action("stop") == GpuStallAction::Stop);
    CHECK(parse_gpu_stall_action("recover") == GpuStallAction::Recover);
    CHECK(parse_gpu_stall_action("report") == GpuStallAction::Report);
    CHECK(parse_gpu_stall_action("") == GpuStallAction::Default);
    CHECK(parse_gpu_stall_action(nullptr) == GpuStallAction::Default);
    CHECK(parse_gpu_stall_action("nope") == GpuStallAction::Default);
    // The default is Stop; PG6_GPU_STALL_REMOVE=1 (the earlier opt-in) is Recover; an option wins over both.
    CHECK(resolve_gpu_stall_action(GpuStallAction::Default, nullptr) == GpuStallAction::Stop);
    CHECK(resolve_gpu_stall_action(GpuStallAction::Default, "0") == GpuStallAction::Stop);
    CHECK(resolve_gpu_stall_action(GpuStallAction::Default, "1") == GpuStallAction::Recover);
    CHECK(resolve_gpu_stall_action(GpuStallAction::Report, "1") == GpuStallAction::Report);
    CHECK(resolve_gpu_stall_action(GpuStallAction::Stop, "1") == GpuStallAction::Stop);
    CHECK(std::string(gpu_stall_action_name(GpuStallAction::Stop)) == "stop");

    const std::string oldest = "{\"seq\": 8970, \"oldest_incomplete\": true, \"frame\": 120, \"draws\": 0, \"dispatches\": 1, \"indirect\": 1}";
    const std::string guest = "{\"null_binds_total\": 12, \"handle_out_of_range_total\": 3}";
    const std::string rec = gpu_stall_record_json(GpuStallAction::Stop, 10250ull * 1000000ull, 10000ull * 1000000ull, 8970, 8998, 28, oldest, guest);
    CHECK(rec.find("\"kind\": \"gpu_stall\"") != std::string::npos);
    CHECK(rec.find("\"action\": \"stop\"") != std::string::npos);
    CHECK(rec.find("\"stalled_ms\": 10250") != std::string::npos);
    CHECK(rec.find("\"threshold_ms\": 10000") != std::string::npos);
    CHECK(rec.find("\"fence_completed\": 8970, \"fence_signaled\": 8998") != std::string::npos);
    CHECK(rec.find("\"inflight_submits\": 28") != std::string::npos);
    CHECK(rec.find("\"oldest_submit\": " + oldest) != std::string::npos);
    CHECK(rec.find("\"guest\": " + guest) != std::string::npos);
    const std::string bare = gpu_stall_record_json(GpuStallAction::Recover, 0, 0, 0, 0, 0, "", "");
    CHECK(bare.find("\"oldest_submit\": null, \"guest\": null}") != std::string::npos);
}
void test_dispatch_watch() {
    std::string rest, err;
    std::vector<uint64_t> hs;
    CHECK(take_dispatch_watch("0x1000-0x2000, cs:0x694fe11e60e62233,textures:64x64,cs:ab", &rest, &hs, &err));
    CHECK(rest == "0x1000-0x2000,textures:64x64");
    CHECK(hs.size() == 2 && hs[0] == 0x694fe11e60e62233ull && hs[1] == 0xab);
    hs.clear();
    CHECK(take_dispatch_watch("cs:0x1", &rest, &hs, &err) && rest.empty() && hs.size() == 1);
    CHECK(!take_dispatch_watch("cs:zz", &rest, &hs, &err) && !err.empty());
    CHECK(!take_dispatch_watch("cs:", &rest, &hs, &err));
    // A dynamic offset adds to the entry's offset; a static entry (or a missing rank) keeps it.
    const std::vector<uint32_t> dyn = {256, 512};
    CHECK(watch_bound_offset(64, -1, dyn) == 64);
    CHECK(watch_bound_offset(64, 1, dyn) == 576);
    CHECK(watch_bound_offset(64, 2, dyn) == 64);
    // Copies stay inside the buffer, 4-byte aligned, at most the cap.
    WatchCopy c;
    CHECK(watch_copy_range(1024, 256, 80, 4096, &c) && c.offset == 256 && c.size == 80);
    CHECK(watch_copy_range(1024, 1000, 80, 4096, &c) && c.offset == 1000 && c.size == 24);
    CHECK(watch_copy_range(1 << 20, 0, 1 << 20, 4096, &c) && c.size == 4096);
    CHECK(watch_copy_range(1024, 6, 10, 4096, &c) && c.offset == 4 && c.size == 12);
    CHECK(!watch_copy_range(1024, 1024, 16, 4096, &c));
    CHECK(!watch_copy_range(1024, 0, 0, 4096, &c));
    CHECK(!watch_copy_range(2, 0, 2, 4096, &c));
    const uint8_t words[12] = {4, 0, 0, 0, 1, 0, 0, 0, 0xff, 0xff, 0x3f, 0};
    CHECK(watch_words(words, 12, 8) == " w=4 1 3fffff");
    CHECK(watch_words(words, 12, 2) == " w=4 1 ...");
    CHECK(watch_fnv1a(words, 12) != watch_fnv1a(words, 8));
}
void test_clear_model() {
    // 8x8 rgba8 with 4 mips, nothing written: every texel of every mip, one copy per mip.
    ClearGeometry g;
    g.width = 8;
    g.height = 8;
    g.mips = 4;
    PendingClear pc;
    pc.reset(g);
    CHECK(pc.pending() && pc.pending_subresources() == 4);
    std::vector<ZeroCopy> copies;
    pc.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 4);
    CHECK(copied_bytes(copies) == (64 + 16 + 4 + 1) * 4);
    CHECK(pc.total_bytes() == (64 + 16 + 4 + 1) * 4);
    for (const ZeroCopy& c : copies) {
        CHECK(c.bytes_per_row == 256 && c.y == 0 && c.z == 0 && c.depth == 1);
        CHECK(c.width == (8u >> c.mip) && c.height == (8u >> c.mip) && c.rows_per_image == c.height);
    }

    // A full write of mip 0 and the first band of mip 1: mip 0 needs no copy, mip 1 only its last rows.
    CHECK(pc.note_write(0, 0, 0, 0, 8, 8, 1));
    CHECK(pc.note_write(1, 0, 0, 0, 4, 2, 1));
    CHECK(pc.note_write(1, 0, 2, 0, 4, 1, 1));  // the next band extends the covered rows
    copies.clear();
    pc.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 3);
    CHECK(copies[0].mip == 1 && copies[0].y == 3 && copies[0].height == 1);
    CHECK(copied_bytes(copies) == (4 + 4 + 1) * 4);
    // Inside the covered rows: fine. A partial-width write or one past the covered rows: needs the clear first.
    CHECK(pc.note_write(1, 1, 0, 0, 2, 2, 1));
    CHECK(!pc.note_write(1, 0, 3, 0, 2, 1, 1));
    CHECK(!pc.note_write(2, 0, 1, 0, 2, 1, 1));
    // Every texel written: nothing left to copy.
    PendingClear all;
    all.reset(g);
    for (uint32_t m = 0; m < 4; ++m) CHECK(all.note_write(m, 0, 0, 0, 8u >> m, 8u >> m, 1));
    CHECK(!all.pending());
    copies.clear();
    all.zero_copies(1u << 20, &copies);
    CHECK(copies.empty());

    // BC7 (4x4 blocks, 16 B) 10x6, 2 mips: physical extents 12x8 and 8x4 (block-rounded).
    ClearGeometry bc;
    bc.width = 10;
    bc.height = 6;
    bc.mips = 2;
    bc.block_w = 4;
    bc.block_h = 4;
    bc.block_bytes = 16;
    PendingClear pb;
    pb.reset(bc);
    copies.clear();
    pb.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 2);
    CHECK(copies[0].width == 12 && copies[0].height == 8 && copies[0].rows_per_image == 2);
    CHECK(copies[1].width == 8 && copies[1].height == 4 && copies[1].rows_per_image == 1);
    CHECK(copied_bytes(copies) == 3 * 2 * 16 + 2 * 1 * 16);
    CHECK(pb.note_write(0, 0, 0, 0, 12, 4, 1));  // one block row
    copies.clear();
    pb.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 2 && copies[0].y == 4 && copies[0].height == 4 && copies[0].rows_per_image == 1);

    // 2D array of 6 layers 16x16 rgba8: untouched layers share a copy; a written layer is skipped.
    ClearGeometry arr;
    arr.width = 16;
    arr.height = 16;
    arr.depth_or_layers = 6;
    PendingClear pa;
    pa.reset(arr);
    CHECK(pa.note_write(0, 0, 0, 2, 16, 16, 1));  // layer 2 written whole
    copies.clear();
    pa.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 2);
    CHECK(copies[0].z == 0 && copies[0].depth == 2 && copies[1].z == 3 && copies[1].depth == 3);
    CHECK(copied_bytes(copies) == 5ull * 16 * 16 * 4);
    // A small zero buffer splits the layers, then the rows: 16 rows of 256 B = 4 KiB per layer.
    copies.clear();
    pa.zero_copies(4096, &copies);
    CHECK(copies.size() == 5 && copied_bytes(copies) == 5ull * 16 * 16 * 4);
    copies.clear();
    pa.zero_copies(1024, &copies);  // 4 rows per copy
    CHECK(copies.size() == 20 && copied_bytes(copies) == 5ull * 16 * 16 * 4);
    for (const ZeroCopy& c : copies) CHECK(uint64_t{c.bytes_per_row} * c.rows_per_image * c.depth <= 1024);

    // 3D 8x8x8, 2 mips: slices are the unit; full-slice writes from the front shrink the copy.
    ClearGeometry vol;
    vol.width = 8;
    vol.height = 8;
    vol.depth_or_layers = 8;
    vol.mips = 2;
    vol.dimension = 2;
    PendingClear pv;
    pv.reset(vol);
    CHECK(pv.note_write(0, 0, 0, 0, 8, 8, 3));
    CHECK(!pv.note_write(0, 0, 0, 5, 8, 8, 1));  // a gap: clear first
    copies.clear();
    pv.zero_copies(1u << 20, &copies);
    CHECK(copies.size() == 2);
    CHECK(copies[0].mip == 0 && copies[0].z == 3 && copies[0].depth == 5);
    CHECK(copies[1].mip == 1 && copies[1].z == 0 && copies[1].depth == 4 && copies[1].width == 4);
    CHECK(copied_bytes(copies) == 5ull * 64 * 4 + 4ull * 16 * 4);
}

void test_usage_scope_model() {
    int buf_a = 0, buf_b = 0, tex = 0;
    auto buf = [](const void* r, UseKind k, uint64_t off, uint64_t size, int32_t dyn = -1) {
        ResUse u;
        u.res = r;
        u.kind = k;
        u.offset = off;
        u.size = size;
        u.dyn_index = dyn;
        return u;
    };
    auto img = [](const void* r, UseKind k, uint32_t mip, uint32_t mips, uint32_t layer = 0, uint32_t layers = 1) {
        ResUse u;
        u.res = r;
        u.texture = true;
        u.kind = k;
        u.mip_base = mip;
        u.mip_count = mips;
        u.layer_base = layer;
        u.layer_count = layers;
        return u;
    };
    // one group: uniform [0, 16) + storage [256, 272) of one buffer -> a snapshot, not volatile
    BgUses g0;
    g0.add(buf(&buf_a, UseKind::Uniform, 0, 16));
    g0.add(buf(&buf_a, UseKind::StorageWrite, 256, 16));
    CHECK(g0.any_writable);
    std::vector<BoundUses> bound{{0, &g0, nullptr}};
    UsageScope scope;
    BindPlan p = plan_binds(bound, scope, false);
    CHECK(p.split && !p.scope_conflict && p.snapshots.size() == 1);
    CHECK(p.snapshots[0].group == 0 && p.snapshots[0].use == 0 && !p.snapshots[0].volatile_);
    // a dynamic offset moves the uniform onto the written range: volatile
    BgUses g1;
    g1.add(buf(&buf_a, UseKind::StorageRead, 0, 16, 0));
    g1.add(buf(&buf_a, UseKind::StorageWrite, 256, 16));
    const std::vector<uint32_t> dyn{256};
    bound = {{0, &g1, &dyn}};
    p = plan_binds(bound, scope, false);
    CHECK(p.snapshots.size() == 1 && p.snapshots[0].volatile_);
    // ... unless the pipeline never writes through the writable binding: still a snapshot, not volatile
    g1.uses[1].never_written = true;
    p = plan_binds(bound, scope, false);
    CHECK(p.snapshots.size() == 1 && !p.snapshots[0].volatile_);
    g1.uses[1].never_written = false;
    // two writable uses (aliasing) and reads of another buffer are not usage conflicts
    BgUses g2;
    g2.add(buf(&buf_a, UseKind::StorageWrite, 0, 16));
    g2.add(buf(&buf_a, UseKind::StorageWrite, 0, 16));
    g2.add(buf(&buf_b, UseKind::Uniform, 0, 16));
    bound = {{0, &g2, nullptr}};
    CHECK(!plan_binds(bound, scope, true).split);
    // render: a write in one draw, a read of the same buffer in a later one -> scope split
    for (const ResUse& u : g2.uses) scope.add(u);
    BgUses g3;
    g3.add(buf(&buf_a, UseKind::Uniform, 512, 16));
    bound = {{1, &g3, nullptr}};
    p = plan_binds(bound, scope, true);
    CHECK(p.split && p.scope_conflict && p.snapshots.empty());
    CHECK(!plan_binds(bound, scope, false).split);  // compute: per-dispatch scopes
    BgUses g4;
    g4.add(buf(&buf_b, UseKind::Uniform, 0, 16));
    bound = {{1, &g4, nullptr}};
    CHECK(!plan_binds(bound, scope, true).split);
    // textures: sampled mips 0..3 against a storage write of mip 1 conflict; of mip 4 they do not
    BgUses t0;
    t0.add(img(&tex, UseKind::Sampled, 0, 4));
    t0.add(img(&tex, UseKind::StorageTexWrite, 1, 1));
    bound = {{0, &t0, nullptr}};
    UsageScope empty;
    p = plan_binds(bound, empty, false);
    CHECK(p.snapshots.size() == 1 && p.snapshots[0].use == 0 && p.snapshots[0].volatile_);
    BgUses t1;
    t1.add(img(&tex, UseKind::Sampled, 0, 4));
    t1.add(img(&tex, UseKind::StorageTexWrite, 4, 1));
    t1.add(img(&tex, UseKind::StorageTexWrite, 0, 4, 1, 1));  // another layer
    bound = {{0, &t1, nullptr}};
    CHECK(!plan_binds(bound, empty, false).split);
    // scope_violation: what is left after snapshots / copies
    bound = {{0, &g0, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::RwBuffer);  // disjoint ranges still conflict (whole buffer)
    std::vector<std::vector<uint8_t>> repl{{1, 0}};             // the uniform bound from a snapshot
    CHECK(scope_violation(bound, &repl) == ScopeViolation::None);
    bound = {{0, &g2, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::AliasBuffer);  // two writers of [0, 16)
    repl = {{0, 1, 0}};                                            // the second one on a scratch twin
    CHECK(scope_violation(bound, &repl) == ScopeViolation::None);
    BgUses g5;
    g5.add(buf(&buf_a, UseKind::StorageWrite, 0, 16));
    g5.add(buf(&buf_a, UseKind::StorageWrite, 16, 16));
    bound = {{0, &g5, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::None);  // disjoint writers
    bound = {{0, &t0, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::RwTexture);
    bound = {{0, &t1, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::None);  // other mips / layers
    BgUses t2;
    t2.add(img(&tex, UseKind::StorageTexWrite, 0, 1));
    t2.add(img(&tex, UseKind::StorageTexWrite, 0, 1));
    bound = {{0, &t2, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::AliasTexture);
    // reads only, across groups: none
    bound = {{0, &g3, nullptr}, {1, &g4, nullptr}};
    CHECK(scope_violation(bound) == ScopeViolation::None);
    // view ranges: WebGPU defaults
    ViewRange r = resolve_view_range(1, 5, 6, 4, 0, 0, 0, 0);  // cube of a 6-layer 2d texture
    CHECK(r.mip_count == 5 && r.layer_count == 6 && r.view_dim == 4);
    r = resolve_view_range(1, 5, 6, 0, 2, 0, 1, 0);  // undefined dim: 2d-array, layers 1..5
    CHECK(r.view_dim == 3 && r.mip_base == 2 && r.mip_count == 3 && r.layer_base == 1 && r.layer_count == 5);
    r = resolve_view_range(1, 1, 6, 2, 0, 0, 3, 0);  // a 2d view: one layer
    CHECK(r.layer_base == 3 && r.layer_count == 1);
    r = resolve_view_range(2, 3, 8, 0, 0, 0, 0, 0);  // 3d
    CHECK(r.view_dim == 6 && r.layer_count == 1 && r.mip_count == 3);
}

void test_binding_access_model() {
    using A = BindingAccess;
    // read_write bindings: written by assignment / compound / increment, by an atomic, through a pointer;
    // read-only when only loaded or measured; unreferenced when no function names them.
    const char* src = R"(
struct S { data: array<vec4<u32>, 4>, }
@group(0) @binding(0) var<uniform> cb0_: S;
@group(0) @binding(1) var<storage> sbuf0_: array<u32>;
@group(0) @binding(2) var<storage, read_write> w_assign: array<u32>;
@group(0) @binding(3) var<storage, read_write> r_only: array<u32>;
@binding(4) @group(0) var<storage, read_write> unused: array<u32>;
@group(1) @binding(0) var<storage, read_write> w_compound: array<u32>;
@group(1) @binding(1) var<storage, read_write> w_atomic: array<atomic<u32>>;
@group(1) @binding(2) var<storage, read_write> r_atomic_load: array<atomic<u32>>;
@group(1) @binding(3) var<storage, read_write> w_ptr: array<u32>;
@group(1) @binding(4) var<storage, read_write> w_inc: array<u32>;
@group(1) @binding(5) var<storage, read_write> w_member: S;
@group(1) @binding(6) var<storage, read_write> w_shift: array<u32>;
@group(1) @binding(7) var<storage, read_write> w_paren: array<u32>;
@group(2) @binding(0) var tex0_: texture_2d<f32>;
@group(2) @binding(1) var samp0_: sampler;
@group(2) @binding(2) var img: texture_storage_2d<rgba8unorm, write>;
fn helper(p: ptr<storage, array<u32>, read_write>) { (*p)[0] = 1u; }
@compute @workgroup_size(64, 1, 1)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    // unused[0] = 1u;  (a comment is not a reference)
    let n = arrayLength((&r_only));
    let a = r_only[min(id.x, n - 1u)] + sbuf0_[0] + cb0_.data[0].x;
    if (r_only[0] == 3u && r_only[1] <= 4u && r_only[2] != a) { w_assign[(id.x + 0u)] = a; }
    w_compound[id.x] += 2u;
    atomicAdd(&w_atomic[0], 1u);
    let l = atomicLoad((&r_atomic_load[id.x]));
    helper(&w_ptr);
    w_inc[0]++;
    w_member.data[1].y = l & r_only[3];
    w_shift[0] <<= 1u;
    (w_paren)[0] = 5u;
    textureStore(img, vec2<i32>(0, 0), textureSampleLevel(tex0_, samp0_, vec2<f32>(0.0), 0.0));
}
)";
    const ShaderBindingAccess acc = scan_binding_access(src);
    CHECK(acc.known);
    CHECK(acc.of(0, 0) == A::Read);
    CHECK(acc.of(0, 1) == A::Read);
    CHECK(acc.of(0, 2) == A::Written);
    CHECK(acc.of(0, 3) == A::Read);
    CHECK(acc.of(0, 4) == A::Unreferenced);
    CHECK(acc.of(0, 9) == A::Unreferenced);  // not declared at all
    CHECK(acc.of(1, 0) == A::Written);
    CHECK(acc.of(1, 1) == A::Written);
    CHECK(acc.of(1, 2) == A::Read);
    CHECK(acc.of(1, 3) == A::Written);
    CHECK(acc.of(1, 4) == A::Written);
    CHECK(acc.of(1, 5) == A::Written);
    CHECK(acc.of(1, 6) == A::Written);
    CHECK(acc.of(1, 7) == A::Written);
    CHECK(acc.of(2, 0) == A::Read);
    CHECK(acc.of(2, 1) == A::Read);
    CHECK(acc.of(2, 2) == A::Written);
    CHECK(acc.of(3, 0) == A::Unreferenced);
    // declared read_write but never written: r_only, unused, r_atomic_load
    CHECK(acc.writable_never_written() == 3);

    // Conservative: an @binding the scan cannot match, or no function bodies -> unknown (all written).
    const ShaderBindingAccess odd = scan_binding_access(
        "@group(0) @binding(0) @id(3) var<storage, read_write> b: array<u32>;\n"
        "@compute @workgroup_size(1) fn main() { }\n");
    CHECK(!odd.known && odd.of(0, 0) == A::Written && odd.of(0, 7) == A::Written);
    const ShaderBindingAccess nofn = scan_binding_access("@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n");
    CHECK(!nofn.known);
    CHECK(scan_binding_access("").of(0, 0) == A::Written);
    // a local shadowing a binding's name: its stores count as stores to the binding
    const ShaderBindingAccess shadow = scan_binding_access(
        "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n"
        "@compute @workgroup_size(1) fn main() { var b: u32; b = 1u; }\n");
    CHECK(shadow.known && shadow.of(0, 0) == A::Written);
    // a member named like a binding is not a reference to it
    const ShaderBindingAccess member = scan_binding_access(
        "struct T { b: u32, }\n"
        "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n"
        "@group(0) @binding(1) var<uniform> t: T;\n"
        "@compute @workgroup_size(1) fn main() { let x = t.b; }\n");
    CHECK(member.known && member.of(0, 0) == A::Unreferenced && member.of(0, 1) == A::Read);
    // a binary & / && before the name is a read
    const ShaderBindingAccess band = scan_binding_access(
        "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n"
        "@group(0) @binding(1) var<storage, read_write> o: array<u32>;\n"
        "@compute @workgroup_size(1) fn main() { let x = 3u & b[0]; let y = (x == 1u) && (b[1] == 2u); o[0] = x; }\n");
    CHECK(band.known && band.of(0, 0) == A::Read && band.of(0, 1) == A::Written);
    // storage textures: textureLoad/textureDimensions-only is Read, textureStore is Written
    const ShaderBindingAccess stex = scan_binding_access(
        "@group(0) @binding(0) var r_img: texture_storage_2d<r32uint, read_write>;\n"
        "@group(0) @binding(1) var w_img: texture_storage_2d<r32uint, read_write>;\n"
        "@compute @workgroup_size(1) fn main() {\n"
        "  let d = textureDimensions(r_img); let v = textureLoad(r_img, vec2<u32>(0u, d.x & 0u));\n"
        "  textureStore(w_img, vec2<u32>(0u, 0u), v);\n}\n");
    CHECK(stex.known && stex.of(0, 0) == A::Read && stex.of(0, 1) == A::Written);

    // A pipeline: the strongest access over its stages; an unknown stage makes it unknown.
    const ShaderBindingAccess vs = scan_binding_access(
        "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n"
        "@group(0) @binding(1) var<uniform> u: vec4<f32>;\n"
        "@vertex fn vs_main() -> @builtin(position) vec4<f32> { return u + vec4<f32>(f32(b[0])); }\n");
    const ShaderBindingAccess fs = scan_binding_access(
        "@group(0) @binding(0) var<storage, read_write> b: array<u32>;\n"
        "@group(0) @binding(2) var<storage, read_write> c: array<u32>;\n"
        "@fragment fn fs_main() -> @location(0) vec4<f32> { b[1] = 2u; return vec4<f32>(0.0); }\n");
    const ShaderBindingAccess pl = merge_binding_access(vs, &fs);
    CHECK(pl.known && pl.of(0, 0) == A::Written && pl.of(0, 1) == A::Read && pl.of(0, 2) == A::Unreferenced);
    CHECK(merge_binding_access(vs, nullptr).of(0, 0) == A::Read);
    CHECK(!merge_binding_access(vs, &odd).known);
}

// memory_model.h: texture sizes, the bounded timeline, and the purge of destroyed handles from the caches.
struct FakeHandle {
    const void* p = nullptr;
    const void* Get() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};
void test_memory_model() {
    // 256x256 rgba8, full mip chain: 4/3 of the top level (rounded down per mip, 1x1 at the end).
    CHECK(texture_storage_bytes(256, 256, 1, 1, 1, 32, false) == 262144);
    CHECK(texture_storage_bytes(256, 256, 1, 9, 1, 32, false) == 349524);
    CHECK(texture_storage_bytes(64, 64, 6, 1, 1, 32, false) == 6 * 64 * 64 * 4);  // array layers do not halve
    CHECK(texture_storage_bytes(64, 64, 8, 2, 1, 32, true) == 64 * 64 * 8 * 4 + 32 * 32 * 4 * 4);  // 3D depth halves
    CHECK(texture_storage_bytes(1920, 1080, 1, 1, 4, 32, false) == 1920ull * 1080 * 4 * 4);  // MSAA x4
    CHECK(texture_storage_bytes(4, 4, 1, 1, 1, 4, false) == 8);  // BC1: 8 bytes per 4x4 block
    CHECK(texture_storage_bytes(0, 0, 0, 0, 0, 32, false) == 0);

    // The largest buffers of a sample, biggest first; a buffer smaller than all of a full list is dropped.
    TopBuffers top{};
    note_top_buffer(top, 1, 0x80, 1000);
    note_top_buffer(top, 2, 0x08, 300);
    note_top_buffer(top, 3, 0x80, 5000);
    note_top_buffer(top, 4, 0x80, 0);  // empty: never listed
    CHECK(top[0].id == 3 && top[0].bytes == 5000 && top[1].id == 1 && top[2].id == 2 && top[3].bytes == 0);
    for (uint32_t i = 10; i < 20; ++i) note_top_buffer(top, i, 0, 100000 + i);
    CHECK(top[0].bytes == 100019 && top[5].bytes == 100014);
    note_top_buffer(top, 99, 0, 100013);  // below the sixth
    CHECK(top[5].id == 14 && top[5].bytes == 100014);

    // Dawn's memory dump: addresses and digits leave the name, so per-object scalars fold into one row.
    DawnDumpFold fold;
    fold.add("dawn/device_0x1f2e/buffer_0xabc", "size", "bytes", 100);
    fold.add("dawn/device_0x1f2e/buffer_0xdef", "size", "bytes", 50);
    fold.add("dawn/device_0x1f2e/texture_7", "size", "bytes", 400);
    fold.add("dawn/device_0x1f2e/buffer_0xabc", "object_count", "objects", 1);
    CHECK(fold.rows() == 3);
    const std::string fj = fold.json();
    CHECK(fj.find("{\"name\": \"dawn/device_/texture_|size|bytes\", \"value\": 400}, {\"name\": \"dawn/device_/buffer_|size|bytes\", \"value\": 150}") == 1);
    CHECK(fold.json(1).find("buffer_") == std::string::npos);  // the row limit keeps the biggest only
    CHECK(DawnDumpFold().json() == "[]");

    // Slack trim: needs enough allocated-but-unused heap, rate limited, one retry when Dawn has work left.
    constexpr uint64_t MiB = 1ull << 20;
    {
        // Default policy constants (Chrome 3.0 GiB VRAM parity).
        const SlackTrimPolicy def{};
        CHECK(def.min_slack == 256 * MiB && def.min_interval_ms == 5000 && def.retry_ms == 500);
        CHECK(def.pressure_allocated == 2048 * MiB && def.pressure_min_slack == 128 * MiB &&
              def.pressure_interval_ms == 1000);

        // Normal regime (allocated < 2 GiB): 256 MiB slack, 5 s cooldown, 500 ms retry.
        SlackTrimmer trim;
        CHECK(!trim.due(1000, 1500 * MiB, 1245 * MiB));           // 255 MiB slack: below 256 MiB
        CHECK(!trim.due(1000, 100 * MiB, 800 * MiB));             // used above allocated: no underflow
        CHECK(!trim.due(1000, 1500 * MiB, 1500 * MiB));           // zero slack
        CHECK(!trim.due(1000, 2048 * MiB - 1, 1848 * MiB - 1));   // 1 B below pressure threshold, 200 MiB slack
        CHECK(trim.due(1000, 1500 * MiB, 1244 * MiB));            // exact 256 MiB slack
        trim.note_run(1000, false);
        CHECK(!trim.due(5999, 1500 * MiB, 1000 * MiB));           // inside 5 s normal cooldown
        CHECK(trim.due(6000, 1500 * MiB, 1244 * MiB));            // 5 s elapsed
        CHECK(!trim.due(6000, 1500 * MiB, 1245 * MiB));           // 255 MiB slack still too small
        trim.note_run(6000, true);                                // Dawn still has objects to delete: retry after 500 ms
        CHECK(!trim.due(6499, 1500 * MiB, 1500 * MiB));
        CHECK(trim.due(6500, 1500 * MiB, 1500 * MiB));            // retry ignores slack threshold
        trim.note_run(6500, false);
        CHECK(trim.runs() == 3 && !trim.due(6501, 1500 * MiB, 1000 * MiB));

        // Pressure regime (allocated >= 2 GiB): 128 MiB slack, 1 s cooldown.
        SlackTrimmer ptrim;
        CHECK(!ptrim.due(1000, 2048 * MiB, 2048 * MiB));          // zero slack under pressure
        CHECK(!ptrim.due(1000, 2048 * MiB, 2500 * MiB));          // used > allocated under pressure: no underflow
        CHECK(!ptrim.due(1000, 2048 * MiB, 1921 * MiB));          // 127 MiB slack: below 128 MiB
        CHECK(ptrim.due(1000, 2048 * MiB, 1920 * MiB));           // exact 128 MiB slack at 2 GiB boundary
        CHECK(ptrim.due(1000, 3353 * MiB, 2629 * MiB));           // Iter 7: 724 MiB slack at 3.35 GiB
        ptrim.note_run(1000, false);
        CHECK(!ptrim.due(1999, 3353 * MiB, 2629 * MiB));          // inside 1 s pressure cooldown
        CHECK(ptrim.due(2000, 2048 * MiB, 1920 * MiB));           // 1 s elapsed under pressure
        CHECK(!ptrim.due(2000, 1500 * MiB, 1000 * MiB));          // below pressure still respects 5 s normal cooldown
        CHECK(ptrim.due(6000, 1500 * MiB, 1000 * MiB));
        ptrim.note_run(2000, true);                               // retry under pressure still uses 500 ms
        CHECK(!ptrim.due(2499, 3353 * MiB, 3353 * MiB));
        CHECK(ptrim.due(2500, 3353 * MiB, 3353 * MiB));

        // Pressure disabled (pressure_allocated == 0) preserves custom policy at high allocations.
        SlackTrimPolicy custom{};
        custom.min_slack = 512 * MiB;
        custom.min_interval_ms = 20000;
        custom.retry_ms = 2000;
        custom.pressure_allocated = 0;
        SlackTrimmer ctrim(custom);
        CHECK(!ctrim.due(1000, 8000 * MiB, 7600 * MiB));          // 400 MiB slack: too little
        CHECK(ctrim.due(1000, 8064 * MiB, 6477 * MiB));
        ctrim.note_run(1000, false);
        CHECK(!ctrim.due(20999, 8064 * MiB, 6477 * MiB) && ctrim.due(21000, 8064 * MiB, 6477 * MiB));

        // Pressure mode uses std::min so it never loosens tighter base thresholds.
        SlackTrimPolicy tight{};
        tight.min_slack = 64 * MiB;
        tight.min_interval_ms = 250;
        tight.pressure_allocated = 2048 * MiB;
        tight.pressure_min_slack = 128 * MiB;
        tight.pressure_interval_ms = 1000;
        SlackTrimmer ttrim(tight);
        CHECK(ttrim.due(1000, 2500 * MiB, 2436 * MiB));           // 64 MiB slack triggers (not loosened to 128 MiB)
        ttrim.note_run(1000, false);
        CHECK(!ttrim.due(1249, 2500 * MiB, 2436 * MiB) && ttrim.due(1250, 2500 * MiB, 2436 * MiB));

        // D3D12 ReduceMemoryUsageImpl() (Dawn patch 0004) always returns more=false and defers heap release
        // until the pending serial completes + DeviceTick() runs: drain under VRAM pressure when slack >= 32 MiB.
        const uint64_t min_slack = 32 * MiB;
        const uint64_t min_freed = 32 * MiB;
        // Live Iter 14 case: 342 MiB slack under VRAM pressure, more=false -> MUST drain!
        CHECK(should_drain_dawn_trim_queue(true, true, false, false, 342 * MiB, 342 * MiB, 0, min_slack, min_freed));
        // Below 32 MiB slack and not urgent and more=false -> no drain needed.
        CHECK(!should_drain_dawn_trim_queue(true, true, false, false, 16 * MiB, 16 * MiB, 0, min_slack, min_freed));
        // Not under VRAM pressure -> no pressure drain even with large slack.
        CHECK(!should_drain_dawn_trim_queue(true, false, false, false, 342 * MiB, 342 * MiB, 0, min_slack, min_freed));
        // No queue -> never drain.
        CHECK(!should_drain_dawn_trim_queue(false, true, true, true, 342 * MiB, 342 * MiB, 0, min_slack, min_freed));
        // Urgent eviction with small freed_pass1 drains even if slack has not yet shown up before retire.
        CHECK(should_drain_dawn_trim_queue(true, true, false, true, 0, 0, 0, min_slack, min_freed));
        CHECK(!should_drain_dawn_trim_queue(true, true, false, true, 0, 0, 64 * MiB, min_slack, min_freed));
        // Post-reduce second drain: runs when Step 1 retired new resources (leaving >= 32 MiB slack) or more=true,
        // and skips static fragmentation where Step 1 retired nothing.
        CHECK(should_drain_dawn_trim_post_reduce(false, true, 128 * MiB, min_slack));
        CHECK(!should_drain_dawn_trim_post_reduce(false, false, 128 * MiB, min_slack));
        CHECK(!should_drain_dawn_trim_post_reduce(false, true, 16 * MiB, min_slack));
        CHECK(should_drain_dawn_trim_post_reduce(true, false, 0, min_slack));

        // High-pressure Dawn slack trim (should_urgent_trim_dawn_slack, #2419, #663):
        // bypasses SlackTrimmer's 1 s / 5 s cooldown above 2,300 MiB with >= 96 MiB slack while
        // throttling to 150 ms so mid-frame streaming bursts cannot spin in a 1 ms tight loop.
        const HighPressureSlackPolicy hp{};
        CHECK(hp.min_allocated == 2300 * MiB && hp.min_slack == 96 * MiB && hp.min_interval_ms == 150);
        SlackTrimmer hptrim;
        CHECK(!hptrim.has_run() && hptrim.last_run_ms() == 0);
        // Below 2,300 MiB: normal cooldown is preserved (high-pressure bypass does not fire).
        CHECK(!should_urgent_trim_dawn_slack(1000, false, 0, 2300 * MiB - 1, 1800 * MiB));
        // Above 2,300 MiB with < 96 MiB slack or used >= allocated: does not fire (no underflow).
        CHECK(!should_urgent_trim_dawn_slack(1000, false, 0, 2300 * MiB, 2205 * MiB));
        CHECK(!should_urgent_trim_dawn_slack(1000, false, 0, 2300 * MiB, 2300 * MiB));
        CHECK(!should_urgent_trim_dawn_slack(1000, false, 0, 2300 * MiB, 2500 * MiB));
        // Exact 2,300 MiB + 96 MiB slack triggers immediately before any prior run.
        CHECK(should_urgent_trim_dawn_slack(1000, hptrim.has_run(), hptrim.last_run_ms(), 2300 * MiB, 2204 * MiB));
        // Iter 17a exact scenario: 3,125 MiB allocated vs 2,863 MiB used (262 MiB slack).
        // After a trim at t = 1000 ms, SlackTrimmer::due() is blocked until t = 2000 ms,
        // but high-pressure bypass fires promptly at t = 1150 ms while still blocking t = 1001..1149 ms.
        hptrim.note_run(1000, false);
        CHECK(hptrim.has_run() && hptrim.last_run_ms() == 1000);
        CHECK(!hptrim.due(1150, 3125 * MiB, 2863 * MiB));
        CHECK(!should_urgent_trim_dawn_slack(1001, hptrim.has_run(), hptrim.last_run_ms(), 3125 * MiB, 2863 * MiB));
        CHECK(!should_urgent_trim_dawn_slack(1149, hptrim.has_run(), hptrim.last_run_ms(), 3125 * MiB, 2863 * MiB));
        CHECK(should_urgent_trim_dawn_slack(1150, hptrim.has_run(), hptrim.last_run_ms(), 3125 * MiB, 2863 * MiB));
        // Non-monotonic timestamp (now_ms < last_run_ms) safely throttles instead of underflowing.
        CHECK(!should_urgent_trim_dawn_slack(999, hptrim.has_run(), hptrim.last_run_ms(), 3125 * MiB, 2863 * MiB));
        // Disabled policy (min_allocated == 0) never fires.
        HighPressureSlackPolicy hp_off{};
        hp_off.min_allocated = 0;
        CHECK(!should_urgent_trim_dawn_slack(5000, false, 0, 4096 * MiB, 2048 * MiB, hp_off));

        // Large mid-frame retired-cache purge (should_urgent_trim_after_retired_purge, #2419, #663):
        const RetiredTrimPolicy rp{};
        CHECK(rp.min_purged_bytes == 64 * MiB && rp.min_allocated == 1800 * MiB);
        CHECK(!should_urgent_trim_after_retired_purge(64 * MiB - 1, 2500 * MiB));
        CHECK(!should_urgent_trim_after_retired_purge(128 * MiB, 1800 * MiB - 1));
        CHECK(should_urgent_trim_after_retired_purge(64 * MiB, 1800 * MiB));
        CHECK(should_urgent_trim_after_retired_purge(830 * MiB, 3125 * MiB));
        const RetiredTrimPolicy custom_rp{32 * MiB, 1024 * MiB};
        CHECK(!should_urgent_trim_after_retired_purge(32 * MiB - 1, 1024 * MiB, custom_rp));
        CHECK(should_urgent_trim_after_retired_purge(32 * MiB, 1024 * MiB, custom_rp));
    }

    // Trim credit: D3D12 queues the pooled heaps and the allocator counter falls in a later tick (#2419), so a
    // read right after the trim sees nothing; a fall of allocated that also lowers the slack counts, in the window.
    {
        TrimCredit tc(3000);
        CHECK(!tc.open() && tc.freed_bytes() == 0);
        tc.on_sample(500, 100 * MiB, 50 * MiB);                    // no trim yet: ignored
        CHECK(tc.freed_bytes() == 0);
        tc.on_trim(1000, 2000 * MiB, 1000 * MiB, 2000 * MiB, 1000 * MiB);  // 0004: nothing dropped yet
        CHECK(tc.open() && tc.freed_bytes() == 0);
        tc.on_sample(1100, 2000 * MiB, 1000 * MiB);                // still pending
        tc.on_sample(1300, 1200 * MiB, 1000 * MiB);                // the pooled heaps leave: 800 MiB
        CHECK(tc.freed_bytes() == 800 * MiB);
        tc.on_sample(1500, 1100 * MiB, 900 * MiB);                 // a committed resource is destroyed: slack unchanged
        CHECK(tc.freed_bytes() == 800 * MiB);
        tc.on_sample(1600, 1100 * MiB, 1000 * MiB);                // a new resource fills slack, allocated unchanged
        CHECK(tc.freed_bytes() == 800 * MiB);
        tc.on_sample(1700, 1500 * MiB, 1000 * MiB);                // growth is not negative credit...
        tc.on_sample(1800, 1400 * MiB, 1000 * MiB);                // ...and falls count from the new level: 100 MiB
        CHECK(tc.freed_bytes() == 900 * MiB);
        tc.on_sample(4000, 1300 * MiB, 1000 * MiB);                // past the window (1000 + 3000): last credit, closes
        CHECK(tc.freed_bytes() == 1000 * MiB && !tc.open());
        tc.on_sample(4100, 100 * MiB, 0);                          // closed: ignored
        CHECK(tc.freed_bytes() == 1000 * MiB);
        tc.on_trim(5000, 1000 * MiB, 500 * MiB, 900 * MiB, 500 * MiB);  // a drop visible at once counts too
        CHECK(tc.freed_bytes() == 1100 * MiB && tc.open());
        tc.on_trim(5100, 500 * MiB, 400 * MiB, 600 * MiB, 400 * MiB);   // allocation grew across the call: no negative
        CHECK(tc.freed_bytes() == 1100 * MiB);
        // Immediate post-drain drop followed by a later sample at the same post-drain level must not double-count,
        // and a two-stage drain (retire -> release newly-pooled heaps) credits exactly the pooled-heap drop.
        TrimCredit tc2(3000);
        tc2.on_trim(1000, 3284 * MiB, 2942 * MiB, 2942 * MiB, 2942 * MiB);  // immediate drain freed 342 MiB
        CHECK(tc2.freed_bytes() == 342 * MiB);
        tc2.on_sample(1100, 2942 * MiB, 2942 * MiB);                        // same post-drain reading: 0 extra
        CHECK(tc2.freed_bytes() == 342 * MiB);
        // Two-stage: Step 1 retires 128 MiB of 3 MiB buffers into pools (alloc unchanged, used falls); Step 2+3 frees them.
        tc2.on_trim(2000, 2500 * MiB, 2480 * MiB, 2500 * MiB, 2352 * MiB);  // Step 1 retire: 0 freed yet
        CHECK(tc2.freed_bytes() == 342 * MiB);
        tc2.on_trim(2000, 2500 * MiB, 2352 * MiB, 2372 * MiB, 2352 * MiB);  // Step 2+3 release: +128 MiB
        CHECK(tc2.freed_bytes() == 470 * MiB);
        tc2.on_sample(2100, 2372 * MiB, 2352 * MiB);                        // no double-count on follow-up sample
        CHECK(tc2.freed_bytes() == 470 * MiB);
    }

    MemoryTimeline tl(8, 1000);
    CHECK(tl.due(0));
    for (uint64_t t = 0; t < 8; ++t) {
        MemorySample s;
        s.t_ms = t * 1000;
        s.gpu_local_usage = t == 3 ? 900 : t;
        if (tl.due(s.t_ms)) tl.push(s);
    }
    // the 8th sample filled it: every second one kept, the interval doubled
    CHECK(tl.samples().size() == 4);
    CHECK(tl.interval_ms() == 2000);
    CHECK(tl.samples()[0].t_ms == 0 && tl.samples()[1].t_ms == 2000 && tl.samples()[3].t_ms == 6000);
    CHECK(tl.peak().t_ms == 3000);  // the peak survives the thinning
    CHECK(!tl.due(8000) && tl.due(9000));
    MemorySample lost;
    lost.tag = "device_lost";
    lost.t_ms = 8500;
    tl.push(lost);
    CHECK(tl.tagged().size() == 1 && tl.samples().size() == 4);  // tagged samples are kept apart

    int a = 0, b = 0, c = 0;
    RetiredSet<FakeHandle> rs;
    CHECK(rs.empty() && rs.bytes() == 0);
    rs.add(FakeHandle{}, 16 * MiB);           // null ignored (size and bytes unchanged)
    CHECK(rs.empty() && rs.bytes() == 0);
    rs.add(FakeHandle{&a}, 12 * MiB);
    rs.add(FakeHandle{&a}, 99 * MiB);         // deduplicated: bytes not double-counted
    rs.add(FakeHandle{&b});                   // backward-compatible 1-arg add (0 bytes)
    CHECK(rs.size() == 2 && rs.bytes() == 12 * MiB && rs.contains(&a) && rs.contains(&b) && !rs.contains(nullptr));
    rs.add(FakeHandle{&c}, 20 * MiB);
    CHECK(rs.size() == 3 && rs.bytes() == 32 * MiB);
    rs.clear();
    CHECK(rs.empty() && rs.size() == 0 && rs.bytes() == 0);
    // Re-adding after clear tracks bytes fresh and purge_cache removes matching entries.
    rs.add(FakeHandle{&a}, 4 * MiB);
    CHECK(rs.size() == 1 && rs.bytes() == 4 * MiB && rs.contains(&a) && !rs.contains(&b));
    std::unordered_map<const void*, const void*> cache{{&a, &c}, {&b, &a}, {&c, &c}};  // view -> texture
    const size_t n = purge_cache(cache, [&](const auto& kv) { return rs.contains(kv.second) || rs.contains(kv.first); });
    CHECK(n == 2 && cache.size() == 1 && cache.count(&c) == 1);
    rs.clear();
    CHECK(rs.empty() && rs.bytes() == 0);

    // RetiredPurgePolicy / should_purge_retired: empty never purges, after_present always purges,
    // between-presents triggers at >= 32 objects or >= 32 MiB.
    CHECK(!should_purge_retired(0, 0, false));
    CHECK(!should_purge_retired(0, 0, true));
    CHECK(!should_purge_retired(0, 64 * MiB, false));
    CHECK(should_purge_retired(1, 0, true));
    CHECK(!should_purge_retired(1, 0, false));
    CHECK(!should_purge_retired(31, 32 * MiB - 1, false));
    CHECK(should_purge_retired(32, 0, false));
    CHECK(should_purge_retired(1, 32 * MiB, false));
    CHECK(should_purge_retired(1831, 614 * MiB, false));  // Iter 7 dead_textures_pinned burst
    const RetiredPurgePolicy custom_purge{4, 8 * MiB};
    CHECK(!should_purge_retired(3, 8 * MiB - 1, false, custom_purge));
    CHECK(should_purge_retired(4, 0, false, custom_purge));
    CHECK(should_purge_retired(1, 8 * MiB, false, custom_purge));
}

// --dump-targets-at: output size, half read-back, value stats, auto-scaled PNG pixels, names.
void test_target_dump_model() {
    DumpExtent d = target_dump_extent(1920, 1080, 640);
    CHECK(d.w == 640 && d.h == 360);
    d = target_dump_extent(100, 50, 640);
    CHECK(d.w == 100 && d.h == 50);
    d = target_dump_extent(4, 4096, 640);
    CHECK(d.w == 1 && d.h == 640);
    d = target_dump_extent(0, 0, 0);
    CHECK(d.w == 1 && d.h == 1);

    CHECK(dump_half_to_float(0x3C00) == 1.0f && dump_half_to_float(0xC000) == -2.0f && dump_half_to_float(0) == 0.0f);
    CHECK(std::isnan(dump_half_to_float(0x7E00)) && std::isinf(dump_half_to_float(0x7C00)));
    CHECK(std::fabs(dump_half_to_float(0x0001) - std::ldexp(1.0f, -24)) < 1e-12f);
    const uint16_t row[2][4] = {{0x3C00, 0x3800, 0, 0x3C00}, {0, 0, 0, 0}};  // (1, 0.5, 0, 1), (0, 0, 0, 0)
    std::vector<uint8_t> padded(256 + 16, 0);
    std::memcpy(padded.data(), row[0], 8);
    std::memcpy(padded.data() + 256, row[1], 8);
    std::vector<float> px = dump_rgba16f_to_float(padded.data(), 256, 1, 2);
    CHECK(px.size() == 8 && px[0] == 1.0f && px[1] == 0.5f && px[3] == 1.0f && px[4] == 0.0f);

    TargetDumpStats s = target_dump_stats(px.data(), 2);
    CHECK(!s.black() && !s.flat() && s.nonzero_rgb == 1 && s.max_rgb == 1.0f && s.mean[1] == 0.25);
    CHECK(target_dump_stats_text(s).find("ok nonzero 50.0%") == 0);
    const std::vector<float> zero(4 * 3, 0.0f);
    s = target_dump_stats(zero.data(), 3);
    CHECK(s.black() && s.flat() && target_dump_stats_text(s).find("BLACK") == 0);
    std::vector<uint8_t> rgb = target_dump_rgb8(zero.data(), 3, s.max_rgb);
    CHECK(rgb.size() == 9 && rgb[0] == 0 && rgb[8] == 0);
    // HDR / dim targets are scaled by their own max; NaN is counted, not averaged.
    const float hdr[8] = {8.0f, 2.0f, 0.0f, 1.0f, std::nanf(""), 0.0f, 0.0f, 1.0f};
    s = target_dump_stats(hdr, 2);
    CHECK(s.nan == 1 && s.max_rgb == 8.0f && s.mean[0] == 8.0);
    rgb = target_dump_rgb8(hdr, 2, s.max_rgb);
    CHECK(rgb[0] == 255 && rgb[1] == 64 && rgb[2] == 0 && rgb[3] == 0);
    const float dim[4] = {0.002f, 0.001f, 0.0f, 1.0f};
    s = target_dump_stats(dim, 1);
    rgb = target_dump_rgb8(dim, 1, s.max_rgb);
    CHECK(rgb[0] == 255 && rgb[1] >= 127 && rgb[1] <= 128);

    CHECK(target_dump_stem(7, 1234, "", 0) == "pass-007-tex-1234");
    CHECK(target_dump_stem(12, 5, "depth", 0) == "pass-012-tex-5-depth");
    CHECK(target_dump_stem(3, 9, "", 2) == "pass-003-tex-9-c2");
    CHECK(show_target_wgsl(false).find("u.mode.y == 1u") != std::string::npos);

    // Integer targets: raw rg32uint, rows padded; a cleared texel (0xffffffff) is the mode.
    uint8_t raw[2 * 16] = {};  // 2 rows of 2 texels, row pitch 16
    const uint32_t texels[4][2] = {{0xffffffffu, 0}, {7, 3}, {0xffffffffu, 0}, {0xffffffffu, 0}};
    for (int i = 0; i < 4; ++i) std::memcpy(raw + (i / 2) * 16 + (i % 2) * 8, texels[i], 8);
    UintDumpStats us = uint_dump_stats(raw, 16, 2, 2, 2, 4, false);
    CHECK(us.texels == 4 && us.nonzero == 4 && us.min[0] == 7 && us.max[0] == 0xffffffffll && us.max[1] == 3);
    CHECK(us.distinct0 == 2 && us.mode0 == 0xffffffffll && us.mode0_count == 3);
    CHECK(uint_dump_stats_text(us).find("not-mode 25.0%") != std::string::npos);
    const uint8_t sint8[2] = {0xff, 0x02};
    us = uint_dump_stats(sint8, 2, 2, 1, 1, 1, true);
    CHECK(us.min[0] == -1 && us.max[0] == 2);
    CHECK(uint_dump_stats(raw, 8, 2, 2, 2, 4, false).texels == 0);  // row pitch too small
    CHECK(uint_dump_stats_text(UintDumpStats{}) == "EMPTY");

    GpuRenderPipelineKey k{};
    k.depth_stencil.format = 40;
    k.depth_stencil.depth_compare = 5;
    k.depth_stencil.depth_write_enabled = 1;
    k.primitive.cull_mode = 2;
    k.multisample.count = 1;
    k.multisample.mask = 0xffffffffu;
    k.color_target_count = 1;
    k.color_targets[0].write_mask = 0xf;
    const float vp[6] = {0, 0, 1280, 720, 0, 1};
    const uint32_t sref = 3;
    std::string st = draw_state_text(k, 40, vp, &sref);
    CHECK(st.find("cmp greater write 1") != std::string::npos);
    CHECK(st.find("cull back front ccw") != std::string::npos);
    CHECK(st.find("vp 0,0 1280x720 depth 0..1 sref 3") != std::string::npos);
    CHECK(st.find("wmask 0xf") != std::string::npos);
    CHECK(draw_state_text(k, 0, nullptr, nullptr).find("ds none") != std::string::npos);
    // Wave 14: append_snprintf guards against UCRT size_t underflow when chained calls truncate.
    {
        char tiny[12] = {}, one[1] = {'x'};
        size_t pos = 0, p1 = 0;
        append_snprintf(tiny, pos, "hello %s", "world-overflow");
        CHECK(pos == 11 && tiny[11] == '\0' && std::string(tiny) == "hello world");
        append_snprintf(tiny, pos, " | more %u %d", 12345u, -999);
        append_snprintf(tiny, pos, " | tail");
        append_snprintf(one, p1, "abc");
        CHECK(pos == 11 && tiny[11] == '\0' && std::string(tiny) == "hello world" && p1 == 0 && one[0] == '\0');
        GpuRenderPipelineKey ek = k;
        ek.depth_stencil.depth_bias = std::numeric_limits<int32_t>::min();
        const float fmax = std::numeric_limits<float>::max(), fnan = std::numeric_limits<float>::quiet_NaN();
        std::memcpy(&ek.depth_stencil.depth_bias_slope_scale_bits, &fmax, 4);
        std::memcpy(&ek.depth_stencil.depth_bias_clamp_bits, &fnan, 4);
        const float evp[6] = {-fmax, fmax, fmax, -fmax, std::numeric_limits<float>::infinity(), fnan};
        const uint32_t esref = std::numeric_limits<uint32_t>::max();
        const std::string est = draw_state_text(ek, 255, evp, &esref);
        CHECK(!est.empty() && est.size() < 512 && est.find("sref 4294967295") != std::string::npos);
    }

    CHECK(probe_text(4, 0x5e, 0, 0).find("NO COVERAGE") != std::string::npos);
    CHECK(probe_text(4, 0x5e, 0, 10).find("NOTHING PASSED") != std::string::npos);
    CHECK(probe_text(4, 0x5e, 9, 10).find(": ok") != std::string::npos);

    bool all = false;
    std::vector<uint64_t> hashes;
    std::string err;
    CHECK(parse_dump_probe("all", &all, &hashes, &err) && all && hashes.empty());
    CHECK(parse_dump_probe("0x5ee5cc8022e7958a,0x1f", &all, &hashes, &err) && !all && hashes.size() == 2 &&
          hashes[0] == 0x5ee5cc8022e7958aull && hashes[1] == 0x1f);
    CHECK(!parse_dump_probe("0x5e,", &all, &hashes, &err) && !parse_dump_probe("zz", &all, &hashes, &err));
    CHECK(parse_dump_inputs("0xeaf8501eccc9ce3f", &hashes, &err) && hashes.size() == 1 && hashes[0] == 0xeaf8501eccc9ce3full);
    CHECK(!parse_dump_inputs("all", &hashes, &err) && !parse_dump_inputs("", &hashes, &err));
    CHECK(parse_dump_inputs("indirect", &hashes, &err) && hashes.size() == 1 && hashes[0] == kDumpInputsIndirect);
    CHECK(parse_dump_inputs("0x12,indirect", &hashes, &err) && hashes.size() == 2 && hashes[0] == 0x12 &&
          hashes[1] == kDumpInputsIndirect);
    CHECK(!parse_dump_inputs("indirect,all", &hashes, &err));
    const uint32_t args[5] = {36, 0, 6, static_cast<uint32_t>(-4), 2};
    CHECK(indirect_args_text(reinterpret_cast<const uint8_t*>(args), 20, true) ==
          "indexed count 36 instances 0 first 6 base_vertex -4 first_instance 2 EMPTY");
    CHECK(indirect_args_text(reinterpret_cast<const uint8_t*>(args), 16, false) == "count 36 instances 0 first 6 first_instance 4294967292 EMPTY");
    uint32_t kinds = 0;
    CHECK(parse_dump_kinds("depth", &kinds, &err) && kinds == kDumpDepth);
    CHECK(parse_dump_kinds("depth,run-end", &kinds, &err) && kinds == (kDumpDepth | kDumpRunEnd));
    CHECK(parse_dump_kinds("none", &kinds, &err) && kinds == 0);
    CHECK(parse_dump_kinds("all", &kinds, &err) && kinds == kDumpAll);
    CHECK(!parse_dump_kinds("depht", &kinds, &err) && !parse_dump_kinds("", &kinds, &err));

    // input_range_stats_text: a zero range, a range with an identity (affine) and a projection matrix, NaN / Inf.
    std::vector<uint8_t> zeros(64, 0);
    CHECK(input_range_stats_text(zeros.data(), zeros.size()).find("nonzero dwords 0/16") != std::string::npos);
    CHECK(input_range_stats_text(zeros.data(), zeros.size()).find("ALL ZERO") != std::string::npos);
    std::vector<float> f(4 + 16 + 16 + 2, 0.0f);
    f[0] = 7.0f;
    for (int i = 0; i < 4; ++i) f[4 + i * 5] = 1.0f;  // identity at +16
    f[20 + 0] = 1.2f;                                    // projection at +80: x/y scale, z row, w = -z
    f[20 + 5] = 2.1f;
    f[20 + 10] = 0.0f;
    f[20 + 11] = -1.0f;
    f[20 + 14] = 0.1f;
    f[36] = std::numeric_limits<float>::quiet_NaN();
    f[37] = std::numeric_limits<float>::infinity();
    std::vector<uint8_t> bytes(f.size() * 4);
    std::memcpy(bytes.data(), f.data(), bytes.size());
    const std::string st2 = input_range_stats_text(bytes.data(), bytes.size());
    CHECK(st2.find("nan 1 inf 1") != std::string::npos);
    CHECK(st2.find("mat4 at +16 affine, +80 proj") != std::string::npos);
    CHECK(st2.find("ALL ZERO") == std::string::npos);
    CHECK(st2.find("nonzero span +0..+152") != std::string::npos);
    std::vector<uint8_t> tail(4096, 0);
    tail[2049] = 1;
    CHECK(input_range_stats_text(tail.data(), tail.size()).find("nonzero dwords 1/1024") != std::string::npos);
    CHECK(input_range_stats_text(tail.data(), tail.size()).find("nonzero span +2048..+2052") != std::string::npos);
}

void test_rt_prelude_model() {
    const std::string_view prelude = playgta6::gpu::rt_bvh::prelude_wgsl();
    CHECK(!prelude.empty());
    CHECK(prelude.find("fn pg6_load32(") != std::string_view::npos);
    CHECK(prelude.find("fn pg6_bvh_intersect(") != std::string_view::npos);

    // Empty and BOM-only inputs never trigger injection.
    CHECK(!wgsl_needs_rt_bvh_prelude(""));
    CHECK(!wgsl_needs_rt_bvh_prelude("", true));
    CHECK(!wgsl_needs_rt_bvh_prelude("\xEF\xBB\xBF", true));

    // Non-RT shader: zero-copy fast path leaves `out` untouched.
    const std::string normal =
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n"
        "@compute @workgroup_size(64) fn cs_main() { out[0] = 42u; }\n";
    CHECK(!wgsl_needs_rt_bvh_prelude(normal));
    std::string out = "untouched";
    CHECK(!maybe_inject_rt_bvh_prelude(normal, prelude, false, &out));
    CHECK(out == "untouched");
    bool injected = true;
    CHECK(inject_rt_bvh_prelude_if_needed(normal, prelude, false, &injected) == normal);
    CHECK(!injected);

    // Unrelated identifiers sharing a substring or non-call references must not trigger injection.
    const std::string unrelated =
        "@compute @workgroup_size(1) fn cs_main() {\n"
        "  let a = pg6_load32_stub(vec2<u32>(0u));\n"
        "  let b = my_pg6_bvh_intersect();\n"
        "  let pg6_load32 = 1u;\n"
        "  let pg6_bvh_intersect = pg6_load32;\n"
        "}\n";
    CHECK(!wgsl_needs_rt_bvh_prelude(unrelated));

    // Comment-only mentions (line comments, block comments, nested WGSL block comments) must not trigger.
    const std::string comments_only =
        "// pg6_bvh_intersect(desc, node, extent, o, d, inv)\n"
        "/* pg6_load32(vec2<u32>(0u, 0u)) */\n"
        "/* outer /* pg6_bvh_intersect(a) */ pg6_bvh_trace_ray(r) */\n"
        "@compute @workgroup_size(1) fn cs_main() { let x = 1u; }\n";
    CHECK(!wgsl_needs_rt_bvh_prelude(comments_only));
    out = "untouched";
    CHECK(!maybe_inject_rt_bvh_prelude(comments_only, prelude, false, &out));
    CHECK(out == "untouched");

    // Live calls to pg6_bvh_intersect, pg6_load32, and pg6_bvh_trace_ray trigger injection.
    const std::string calls_intersect =
        "@group(0) @binding(0) var<storage, read_write> out: array<u32>;\n"
        "@compute @workgroup_size(1) fn cs_main() {\n"
        "  let h = pg6_bvh_intersect(vec4<u32>(0u), vec2<u32>(4u, 0u), 10.0, vec3<f32>(0.0), vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0));\n"
        "  out[0] = h.x;\n"
        "}\n";
    CHECK(wgsl_needs_rt_bvh_prelude(calls_intersect));
    CHECK(maybe_inject_rt_bvh_prelude(calls_intersect, prelude, false, &out));
    CHECK(out.find(prelude) == 0);
    CHECK(out.find(calls_intersect) != std::string::npos);

    // Group binding scan on the injected WGSL must see @group(3) @binding(16..21) for layout fitting.
    const auto groups = parse_wgsl_group_bindings(out);
    CHECK(groups.size() == 4);
    CHECK(groups[0].size() == 1 && groups[0][0].binding == 0);
    CHECK(groups[3].size() == 6);
    if (groups[3].size() == 6) {
        CHECK(groups[3][0].binding == 16 && groups[3][0].kind == WgslBindingKind::Storage);
        CHECK(groups[3][4].binding == 20 && groups[3][4].kind == WgslBindingKind::ReadOnlyStorage);
        CHECK(groups[3][5].binding == 21 && groups[3][5].kind == WgslBindingKind::Storage);
    }

    // Idempotence: a second pass over already-prepended WGSL returns false and leaves it unchanged.
    CHECK(!wgsl_needs_rt_bvh_prelude(out));
    CHECK(!wgsl_needs_rt_bvh_prelude(out, true));
    std::string out2 = "untouched";
    CHECK(!maybe_inject_rt_bvh_prelude(out, prelude, false, &out2));
    CHECK(out2 == "untouched");
    CHECK(!maybe_inject_rt_bvh_prelude(out, prelude, true, &out2));
    CHECK(out2 == "untouched");

    // Spaced/commented call syntax and pg6_bvh_trace_ray also trigger.
    const std::string calls_load_spaced =
        "@compute @workgroup_size(1) fn cs_main() { let w = pg6_load32 /*ok*/ (vec2<u32>(0u, 0u)); }\n";
    CHECK(wgsl_needs_rt_bvh_prelude(calls_load_spaced));
    // Alias-safe in-place injection when `wgsl` views `*out`.
    std::string inplace = calls_load_spaced;
    CHECK(maybe_inject_rt_bvh_prelude(inplace, prelude, false, &inplace));
    CHECK(inplace.find("fn pg6_load32(") != std::string::npos);
    CHECK(inplace.find(calls_load_spaced) != std::string::npos);
    CHECK(!maybe_inject_rt_bvh_prelude(inplace, prelude, false, &inplace));

    const std::string calls_trace =
        "@compute @workgroup_size(1) fn cs_main() { _ = pg6_bvh_trace_ray(vec3<f32>(0.0)); }\n";
    CHECK(wgsl_needs_rt_bvh_prelude(calls_trace));

    // Leading WGSL global directives (`enable`, `requires`, `diagnostic`) stay BEFORE the injected prelude.
    const std::string with_directives =
        "\xEF\xBB\xBF// Header comment\n"
        "/* outer /* nested */ comment */\n"
        "enable f16; // half precision\n"
        "enable subgroups;\n"
        "requires readonly_and_readwrite_storage_textures;\n"
        "diagnostic(off, derivative_uniformity);\n"
        "\n"
        "@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;\n"
        "@compute @workgroup_size(64) fn cs_main() { out_buf[0] = pg6_load32(vec2<u32>(0u, 0u)); }\n";
    std::string dir_out = inject_rt_bvh_prelude_if_needed(with_directives, prelude, false, &injected);
    CHECK(injected);
    CHECK(dir_out.find("\xEF\xBB\xBF") == std::string::npos);  // BOM stripped, never embedded mid-file
    const size_t p_f16 = dir_out.find("enable f16; // half precision\n");
    const size_t p_sub = dir_out.find("enable subgroups;");
    const size_t p_req = dir_out.find("requires readonly_and_readwrite_storage_textures;");
    const size_t p_diag = dir_out.find("diagnostic(off, derivative_uniformity);");
    const size_t p_prel = dir_out.find(prelude);
    const size_t p_decl = dir_out.find("@group(0) @binding(0) var<storage, read_write> out_buf");
    CHECK(p_f16 != std::string::npos && p_sub > p_f16 && p_req > p_sub && p_diag > p_req);
    CHECK(p_prel != std::string::npos && p_prel > p_diag);
    CHECK(p_decl != std::string::npos && p_decl > p_prel);
    CHECK(inject_rt_bvh_prelude_if_needed(dir_out, prelude, false, &injected) == dir_out && !injected);

    // Single-line directive followed immediately by a declaration splits cleanly.
    const std::string inline_dir =
        "enable subgroups; @compute @workgroup_size(1) fn cs_main() { _ = pg6_load32(vec2<u32>(0u)); }";
    CHECK(maybe_inject_rt_bvh_prelude(inline_dir, prelude, false, &out));
    CHECK(out.find("enable subgroups;\n") == 0);
    CHECK(out.find(prelude) > out.find("enable subgroups;"));

    // Commented directive and identifier starting with `enable` do not split the module.
    const std::string commented_dir =
        "// enable f16;\nconst enable_rt: u32 = 1u;\n@compute @workgroup_size(1) fn cs_main() { _ = pg6_load32(vec2<u32>(enable_rt, 0u)); }";
    CHECK(maybe_inject_rt_bvh_prelude(commented_dir, prelude, false, &out));
    CHECK(out.find(prelude) == 0);

    // Deduplicate `enable` and `diagnostic` directives if a custom prelude also carries them.
    const std::string custom_prelude =
        "enable subgroups, f16;\n"
        "diagnostic(off, derivative_uniformity);\n"
        "fn pg6_load32(addr: vec2<u32>) -> u32 { return 0u; }\n";
    const std::string wgsl_with_dup =
        "enable subgroups;\n"
        "diagnostic(off, derivative_uniformity);\n"
        "@compute @workgroup_size(1) fn cs_main() { _ = pg6_load32(vec2<u32>(0u)); }\n";
    CHECK(maybe_inject_rt_bvh_prelude(wgsl_with_dup, custom_prelude, false, &out));
    CHECK(out.find("enable subgroups;") != std::string::npos);
    CHECK(out.find("enable subgroups;", out.find("enable subgroups;") + 1) == std::string::npos);
    CHECK(out.find("enable f16;\n") != std::string::npos);
    const size_t d1 = out.find("diagnostic(off, derivative_uniformity);");
    CHECK(d1 != std::string::npos && out.find("diagnostic(off, derivative_uniformity);", d1 + 1) == std::string::npos);
    CHECK(out.find("fn pg6_load32(") > out.find("enable f16;"));

    // Already-defined helpers (even defined after the call or with comments between `fn` and name) never double-define.
    const std::string already_defined =
        "@compute @workgroup_size(1) fn cs_main() { _ = pg6_load32(vec2<u32>(0u)); }\n"
        "fn /*comment*/ pg6_load32(addr: vec2<u32>) -> u32 { return 0u; }\n";
    CHECK(!wgsl_needs_rt_bvh_prelude(already_defined));
    CHECK(!wgsl_needs_rt_bvh_prelude(already_defined, true));

    // `reflection_rt_arena = true` injects even without a helper call in the body (unless already defined).
    CHECK(wgsl_needs_rt_bvh_prelude(normal, true));
    CHECK(maybe_inject_rt_bvh_prelude(normal, prelude, true, &out));
    CHECK(out.find(prelude) == 0);
    CHECK(!wgsl_needs_rt_bvh_prelude(out, true));

    // Commented-out definition does not block `reflection_rt_arena = true`.
    const std::string commented_def =
        "// fn pg6_load32(addr: vec2<u32>) -> u32 { return 0u; }\n"
        "@compute @workgroup_size(1) fn cs_main() {}\n";
    CHECK(wgsl_needs_rt_bvh_prelude(commented_def, true));
}

void test_reorder_window_model() {
    int bufs[4], texs[2];
    auto buf = [&](int i, bool w, uint64_t lo = 0, uint64_t hi = UINT64_MAX) {
        RwAccess a;
        a.res = &bufs[i];
        a.write = w;
        a.lo = lo;
        a.hi = hi;
        return a;
    };
    auto att = [&](int i) {
        RwAccess a;
        a.res = &texs[i];
        a.texture = true;
        a.write = true;
        a.attachment = true;
        a.mip_count = a.layer_count = 1;
        return a;
    };
    auto sampled = [&](int i) {
        RwAccess a;
        a.res = &texs[i];
        a.texture = true;
        return a;
    };
    // R C R C R on one target, the dispatches write a buffer no draw touches: both render passes join the
    // first, both compute runs join into one: 5 passes -> 2, 4 switches -> 1.
    {
        ReorderWindow w(16);
        for (int i = 0; i < 3; ++i) {
            w.begin_render(7, i > 0, true, {att(0)});
            w.draw({buf(0, false)}, true);
            w.end_render();
            if (i < 2) w.dispatch({buf(1, true)}, true);
        }
        w.end_frame(1, 999);
        const ReorderStats& t = w.total();
        CHECK(t.render_units == 3 && t.compute_units == 2 && t.draws == 3 && t.dispatches == 2);
        CHECK(t.render_joined == 2 && t.render_joined_adjacent == 0 && t.compute_joined == 1);
        CHECK(t.passes_removed() == 3 && t.switches_before == 4 && t.switches_after == 1);
        CHECK(w.heavy().frames == 1 && w.heavy().passes_removed() == 3);
    }
    // The dispatch writes what the next pass reads: nothing moves (read-after-write).
    {
        ReorderWindow w(16);
        w.begin_render(7, false, true, {att(0)});
        w.draw({}, true);
        w.end_render();
        w.dispatch({buf(1, true)}, true);
        w.begin_render(7, true, true, {att(0)});
        w.draw({buf(1, false)}, true);
        w.end_render();
        w.end_frame();
        CHECK(w.total().passes_removed() == 0 && w.total().stop_dependency == 1 && w.total().switches_after == 2);
        CHECK(w.heavy().frames == 0);
    }
    // Disjoint byte ranges of one buffer are independent; overlapping ones are not.
    {
        ReorderWindow w(16);
        w.begin_render(7, false, true, {att(0)});
        w.draw({buf(2, false, 0, 256)}, true);
        w.end_render();
        w.dispatch({buf(2, true, 256, 512)}, true);
        w.begin_render(7, true, true, {att(0)});
        w.draw({buf(2, false, 512, 768)}, true);
        w.end_render();
        w.end_frame();
        CHECK(w.total().render_joined == 1);
        ReorderWindow v(16);
        v.begin_render(7, false, true, {att(0)});
        v.draw({}, true);
        v.end_render();
        v.dispatch({buf(2, true, 256, 512)}, true);
        v.begin_render(7, true, true, {att(0)});
        v.draw({buf(2, false, 500, 768)}, true);
        v.end_render();
        v.end_frame();
        CHECK(v.total().render_joined == 0 && v.total().stop_dependency == 1);
    }
    // The dispatch samples the previous pass's target (it must stay after it); the next pass can still not
    // move before the dispatch (it writes the texture the dispatch reads: write-after-read).
    {
        ReorderWindow w(16);
        w.begin_render(7, false, true, {att(0)});
        w.end_render();
        w.dispatch({sampled(0)}, true);
        w.begin_render(7, true, true, {att(0)});
        w.end_render();
        w.end_frame();
        CHECK(w.total().passes_removed() == 0 && w.total().stop_dependency == 2);
    }
    // A cleared target, another target, or a discarded store cannot join; an unknown unit neither moves
    // nor is passed; a barrier ends the segment.
    {
        ReorderWindow w(16);
        w.begin_render(7, false, true, {att(0)});
        w.end_render();
        w.dispatch({buf(1, true)}, true);
        w.begin_render(7, false, true, {att(0)});  // clears
        w.end_render();
        w.dispatch({buf(1, true)}, false);  // unknown
        w.begin_render(7, true, true, {att(0)});
        w.end_render();
        w.barrier();
        w.dispatch({buf(1, true)}, true);
        w.begin_render(7, true, true, {att(0)});
        w.end_render();
        w.end_frame();
        const ReorderStats& t = w.total();
        // The clearing pass stays (it writes the target the first pass wrote), the unknown run cannot pass it
        // and the third pass cannot pass the unknown run. After the barrier nothing joins across it.
        CHECK(t.compute_joined == 0 && t.render_joined == 0 && t.unknown_units == 1 && t.segments == 2);
        CHECK(t.stop_unknown == 2 && t.stop_dependency == 1);
        ReorderWindow d(16);
        d.begin_render(7, false, false, {att(0)});  // discarded
        d.end_render();
        d.begin_render(7, true, true, {att(0)});
        d.end_render();
        d.begin_render(8, true, true, {att(1)});
        d.end_render();
        d.end_frame();
        CHECK(d.total().render_joined == 0);
    }
    // A pass whose draws write a storage buffer that the earlier pass reads cannot share its usage scope.
    {
        ReorderWindow w(16);
        w.begin_render(7, false, true, {att(0)});
        w.draw({buf(3, false)}, true);
        w.end_render();
        w.begin_render(7, true, true, {att(0)});
        w.draw({buf(3, true, 0, 16)}, true);
        w.end_render();
        w.end_frame();
        CHECK(w.total().render_joined == 0);
    }
    // The window bounds the scan; the upper bound ignores dependencies.
    {
        auto run = [&](ReorderWindow& w) {
            w.begin_render(7, false, true, {att(0)});
            w.end_render();
            for (int i = 0; i < 4; ++i) {
                w.begin_render(8 + static_cast<uint64_t>(i), false, true, {att(1)});
                w.end_render();
            }
            w.dispatch({sampled(0)}, true);
            w.begin_render(7, true, true, {att(0)});
            w.end_render();
            w.end_frame();
        };
        ReorderWindow small(2), whole(0), ideal(0, true);
        run(small);
        run(whole);
        run(ideal);
        CHECK(small.total().render_joined == 0 && small.total().stop_window == 1);
        CHECK(whole.total().render_joined == 0 && whole.total().stop_window == 0);
        CHECK(ideal.total().render_joined == 1);
    }
    // A draw outside an explicit pass is pinned; pin() pins the open unit.
    {
        ReorderWindow w(16);
        w.draw({}, true);
        w.dispatch({buf(1, true)}, true);
        w.pin();
        w.begin_render(7, false, true, {att(0)});
        w.end_render();
        w.end_frame();
        CHECK(w.total().unknown_units == 2 && w.total().render_units == 2 && w.total().compute_units == 1);
    }
    // Tight ranges: the descriptor's bound range instead of "to the end of the buffer". A dispatch that writes
    // [0, 256) of a buffer and a later draw reading [512, 768) are independent only under the tight estimate.
    {
        auto run = [&](ReorderWindow& w) {
            auto ranged = [&](bool wr, uint64_t lo, uint64_t hi) {
                RwAccess a = buf(2, wr, lo, 4096);
                a.hi_tight = hi;
                return a;
            };
            w.begin_render(7, false, true, {att(0)});
            w.draw({}, true);
            w.end_render();
            w.dispatch({ranged(true, 0, 256)}, true);
            w.begin_render(7, true, true, {att(0)});
            w.draw({ranged(false, 512, 768)}, true);
            w.end_render();
            w.end_frame();
        };
        ReorderWindow whole(16), tight(16, false, true);
        run(whole);
        run(tight);
        CHECK(whole.total().render_joined == 0 && whole.total().stop_dependency == 1);
        CHECK(tight.total().render_joined == 1 && tight.total().stop_dependency == 0 && tight.tight_ranges());
    }
    // rw_refine: what the pipeline's shader does with a binding narrows the layout's declaration.
    {
        RwAccess w = buf(0, true), r = buf(0, false);
        CHECK(!rw_refine(w, BindingAccess::Unreferenced));
        RwAccess w2 = w;
        CHECK(rw_refine(w2, BindingAccess::Read) && !w2.write);
        RwAccess w3 = w;
        CHECK(rw_refine(w3, BindingAccess::Written) && w3.write);
        RwAccess r2 = r;
        CHECK(rw_refine(r2, BindingAccess::Written) && !r2.write);  // never widens a declared read
        // A dispatch that declares read_write but only reads no longer blocks the pass reading the same buffer.
        RwAccess narrowed_w = w;
        rw_refine(narrowed_w, BindingAccess::Read);
        ReorderWindow wr(16);
        wr.begin_render(7, false, true, {att(0)});
        wr.draw({}, true);
        wr.end_render();
        wr.dispatch({w}, true);
        wr.begin_render(7, true, true, {att(0)});
        wr.draw({buf(0, false)}, true);
        wr.end_render();
        wr.end_frame();
        CHECK(wr.total().render_joined == 0 && wr.total().stop_dependency == 1);
        ReorderWindow ro(16);
        ro.begin_render(7, false, true, {att(0)});
        ro.draw({}, true);
        ro.end_render();
        ro.dispatch({narrowed_w}, true);
        ro.begin_render(7, true, true, {att(0)});
        ro.draw({buf(0, false)}, true);
        ro.end_render();
        ro.end_frame();
        CHECK(ro.total().render_joined == 1 && ro.total().stop_dependency == 0);
    }
    // reorder_group_gap: the descriptor is the group's resource list. No Dawn object / no created-group record
    // is not a gap; an invalid group, a missing descriptor, or a traced-to-nothing view the descriptor does not
    // account for is.
    {
        using G = ReorderGroupGap;
        CHECK(reorder_group_gap(false, true, true, 0, false) == G::None);
        CHECK(reorder_group_gap(false, true, false, 0, false) == G::None);  // record purged / capped
        CHECK(reorder_group_gap(false, true, false, 3, false) == G::None);  // nothing to cross-check
        CHECK(reorder_group_gap(false, true, true, 2, true) == G::None);    // twins / stencil views account for them
        CHECK(reorder_group_gap(false, true, true, 2, false) == G::EntryViewUntraced);
        CHECK(reorder_group_gap(false, false, false, 0, false) == G::NoDescriptor);
        CHECK(reorder_group_gap(true, true, true, 0, true) == G::Invalid);
        CHECK(reorder_group_gap(true, false, false, 0, false) == G::Invalid);
    }
}

// Pipeline descriptor replay (pipeline_replay_model.h): a descriptor survives encode / decode bit for bit,
// the file rejects another version / pack / damage, and the recorder keeps first-use order, dedupes,
// carries unreached loaded records and counts hits.
ReplayPipeline replay_render_sample() {
    ReplayPipeline p;
    p.kind = kReplayRender;
    p.has_layout = 1;
    p.layout.immediate_size = 16;
    ReplayBglEntry e;
    e.binding = 3;
    e.visibility = 6;
    e.buffer_type = 2;
    e.buffer_dynamic = 1;
    e.buffer_min_size = 256;
    e.texture_view_dimension = 2;
    e.storage_format = 18;
    p.layout.groups.emplace_back(std::vector<ReplayBglEntry>{e, e});
    p.layout.groups.emplace_back();  // null slot
    p.layout.groups.emplace_back(std::vector<ReplayBglEntry>{});
    p.stage = {replay_pack_module_key(0x1234, 0), 0, "vs_main"};
    p.buffers.push_back({1, 32, {{0x1c, 0, 0}, {0x19, 12, 1}}});
    p.buffers.push_back({2, 0, {}});
    p.topology = 4;
    p.strip_index_format = 0;
    p.front_face = 1;
    p.cull_mode = 3;
    p.unclipped_depth = 1;
    p.has_depth_stencil = 1;
    p.depth_stencil.format = 0x2a;
    p.depth_stencil.depth_write = 1;
    p.depth_stencil.depth_compare = 4;
    p.depth_stencil.front = {8, 1, 2, 3};
    p.depth_stencil.back = {1, 4, 5, 6};
    p.depth_stencil.read_mask = 0xf0;
    p.depth_stencil.bias = -7;
    const float slope = -1.5f;
    std::memcpy(&p.depth_stencil.slope_bits, &slope, 4);
    p.sample_count = 4;
    p.sample_mask = 0x0f;
    p.alpha_to_coverage = 1;
    p.has_fragment = 1;
    p.fragment = {replay_text_module_key("@fragment fn f() {}"), 1, ""};
    ReplayTarget t;
    t.format = 0x17;
    t.write_mask = 0xf;
    t.has_blend = 1;
    t.color = {1, 4, 5};
    t.alpha = {2, 1, 0};
    p.targets = {t, ReplayTarget{}};
    return p;
}

// In-flight join of the title's pipeline creations with the replay's (pipeline_join_model.h).
void test_compile_cap_model() {
    constexpr uint64_t G = uint64_t{1} << 30;
    // The RAM policy: <= 16 GiB -> 4, <= 32 GiB -> 6, more -> the browser budget 8, unknown -> 4; never above the budget.
    CHECK(compile_cap_for_ram(8 * G) == 4);
    CHECK(compile_cap_for_ram(16 * G) == 4);
    CHECK(compile_cap_for_ram(16 * G + 1) == 6);
    CHECK(compile_cap_for_ram(32 * G) == 6);
    CHECK(compile_cap_for_ram(32 * G + 1) == kBrowserCompileBudget);
    CHECK(compile_cap_for_ram(64 * G) == 8);
    CHECK(compile_cap_for_ram(1024 * G) == kBrowserCompileBudget);
    CHECK(compile_cap_for_ram(0) == 4);

    // Flag > env > RAM; an env that does not parse is ignored; 0 = not bounded.
    CompileCap c = resolve_compile_cap(-1, nullptr, 16 * G);
    CHECK(c.cap == 4 && c.source == CompileCapSource::Ram);
    c = resolve_compile_cap(-1, "", 64 * G);
    CHECK(c.cap == 8 && c.source == CompileCapSource::Ram);
    c = resolve_compile_cap(-1, nullptr, 0);
    CHECK(c.cap == 4 && c.source == CompileCapSource::Unknown);
    c = resolve_compile_cap(-1, "6", 16 * G);
    CHECK(c.cap == 6 && c.source == CompileCapSource::Env);
    c = resolve_compile_cap(-1, "0", 16 * G);
    CHECK(c.cap == 0 && c.source == CompileCapSource::Env);
    c = resolve_compile_cap(-1, "many", 16 * G);
    CHECK(c.cap == 4 && c.source == CompileCapSource::Ram);
    c = resolve_compile_cap(-1, "-3", 16 * G);
    CHECK(c.cap == 4 && c.source == CompileCapSource::Ram);
    c = resolve_compile_cap(3, "6", 16 * G);
    CHECK(c.cap == 3 && c.source == CompileCapSource::Flag);
    c = resolve_compile_cap(0, "6", 16 * G);
    CHECK(c.cap == 0 && c.source == CompileCapSource::Flag);
    c = resolve_compile_cap(1000, nullptr, 16 * G);
    CHECK(c.cap == kCompileCapMax);
    CHECK(std::string(compile_cap_source_name(CompileCapSource::Ram)) == "ram");
    CHECK(std::string(compile_cap_source_name(CompileCapSource::Flag)) == "flag");
    // Giant (>= 512 KiB) DXC cap: reserve Dawn's 2nd worker thread while hot sub-giant pipelines wait,
    // and let both worker threads drain queued giant deferred-lighting shaders when idle (#3380).
    CHECK(effective_giant_compile_cap(/*has_hot_sub_giant=*/true) == kMaxGiantCompilesInflight);
    CHECK(effective_giant_compile_cap(/*has_hot_sub_giant=*/false) == kMaxGiantCompilesWhenIdle);
    CHECK(kMaxGiantCompilesWhenIdle == kMaxHugeCompilesInflight);
    CHECK(effective_giant_compile_cap_for_gate(/*has_hot_sub_giant=*/true, 6u) == 1u);
    CHECK(effective_giant_compile_cap_for_gate(/*has_hot_sub_giant=*/false, 2u) == 1u);
    CHECK(effective_giant_compile_cap_for_gate(/*has_hot_sub_giant=*/false, 4u) == 2u);
    CHECK(effective_giant_compile_cap_for_gate(/*has_hot_sub_giant=*/false, 6u) == 2u);
    CHECK(effective_giant_compile_cap_for_gate(/*has_hot_sub_giant=*/false, 8u) == 2u);
    CHECK(effective_huge_compile_cap_for_gate(/*want_hot=*/false, false, 8u) == 1u);
    CHECK(effective_huge_compile_cap_for_gate(/*want_hot=*/true, /*has_hot_small=*/true, 8u) == 1u);
    CHECK(effective_huge_compile_cap_for_gate(/*want_hot=*/true, /*has_hot_small=*/false, 6u) == 2u);
    // Async pipeline cap reserves shader-worker slots inside CompileGate so shader workers never stall.
    CHECK(effective_async_pipeline_cap(0u, 2u, true) == 0u);
    CHECK(effective_async_pipeline_cap(6u, 2u, true) == 4u);
    CHECK(effective_async_pipeline_cap(6u, 2u, false) == 2u);
    CHECK(effective_async_pipeline_cap(4u, 2u, true) == 2u);
    CHECK(effective_async_pipeline_cap(4u, 2u, false) == 2u);
    CHECK(effective_async_pipeline_cap(8u, 2u, true) == 4u);
    CHECK(effective_async_pipeline_cap(8u, 2u, false) == 2u);
    CHECK(effective_async_pipeline_cap(2u, 2u, true) == 1u);
    // 3-tier hot scheduling: <128 KiB shortest-first -> 128..512 KiB by hot_hits desc -> >=512 KiB by hot_hits desc.
    constexpr uint64_t kH = 128u * 1024u, kG = 512u * 1024u;
    CHECK(deferred_hot_precedes(35u * 1024u, 1u, 104u * 1024u, 900u, kH, kG));
    CHECK(deferred_hot_precedes(104u * 1024u, 1u, 154u * 1024u, 971u, kH, kG));
    CHECK(deferred_hot_precedes(154u * 1024u, 971u, 130u * 1024u, 1u, kH, kG));
    CHECK(deferred_hot_precedes(210u * 1024u, 1u, 557u * 1024u, 500u, kH, kG));
    CHECK(deferred_hot_precedes(557u * 1024u, 229u, 523u * 1024u, 152u, kH, kG));
    // Cold heavy (>=256 KiB) prewarm allowed only when zero hot pipelines wait; largest heavy first.
    constexpr uint64_t kC = 256u * 1024u;
    CHECK(cold_heavy_pipeline_allowed(false, false) && !cold_heavy_pipeline_allowed(true, false) && !cold_heavy_pipeline_allowed(false, true));
    CHECK(deferred_cold_precedes(790u * 1024u, 550u * 1024u, kC) && deferred_cold_precedes(300u * 1024u, 64u * 1024u, kC));
    CHECK(deferred_cold_precedes(32u * 1024u, 120u * 1024u, kC) && !deferred_cold_precedes(64u * 1024u, 300u * 1024u, kC));
    // Wave 12/13 decoupled fast-lane vs. cold-giant slots + hard guard limit (gate_cap + 2 = 8):
    // reserved fast-lane slots admit at gate=6..7, hard-block ALL launches at gate=8, and >=512 KiB giants stay <=1 & <4.
    CHECK(cold_giant_gate_ceiling(6u) == 4u && hard_compile_gate_limit(6u) == 8u && effective_fast_lane_cap_for_gate(6, 6u) == kFastLaneReservedSlots);
    CHECK(!compile_slots_busy_decoupled(16u * 1024u, true, false, 6, 6u, 0u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(320u * 1024u, true, true, 7, 6u, 1u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(16u * 1024u, true, false, 8, 6u, 0u, 1u, 4u, 4u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(!compile_slots_busy_decoupled(600u * 1024u, true, true, 1, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG));
    CHECK(compile_slots_busy_decoupled(600u * 1024u, true, false, 1, 6u, 0u, 1u, 4u, 1u, 1u, 2u, 1u, 2u, kH, kC, kG) && compile_slots_busy_decoupled(600u * 1024u, true, false, 4, 6u, 0u, 0u, 4u, 1u, 0u, 2u, 0u, 2u, kH, kC, kG));
    CHECK(!prewarm_has_compile_headroom_decoupled(4, 6u, 4, 16, 1u) && prewarm_has_compile_headroom_decoupled(5, 6u, 21, 16, 0u) && !prewarm_has_compile_headroom_decoupled(6, 6u, 6, 16, 0u));
    // Wave 14: loading drain cap, anti-starvation cold-heavy lane promotion, sort priority, capture budgets, replay gate.
    CHECK(effective_deferred_drain_pipe_cap(6u, 2u, false, false, false) == 5u &&
          effective_deferred_drain_pipe_cap(8u, 2u, false, false, false) == 7u &&
          effective_deferred_drain_pipe_cap(4u, 2u, false, false, false) == 3u);
    CHECK(effective_deferred_drain_pipe_cap(6u, 2u, false, false, true) == 2u &&
          effective_deferred_drain_pipe_cap(6u, 2u, false, true, true) == 3u &&
          effective_deferred_drain_pipe_cap(6u, 2u, true, false, false) == 4u);
    {
        std::vector<DeferredCand> hq = {
            {32u * 1024u, 1u, true, 10u, 0u, true, false, false},    // fast-lane mesh
            {600u * 1024u, 2u, false, 20u, 2u, false, false, false}, // heavy generic
            {600u * 1024u, 2u, false, 21u, 2u, false, true, false},  // heavy fullscreen lighting
            {600u * 1024u, 354u, true, 22u, 2u, false, false, false},// heavy hot GI compute
        };
        sort_deferred_candidates_v2(hq, /*want_hot=*/true, /*warm_cache=*/true, kH);
        CHECK(hq[0].id == 10u && hq[1].id == 22u && hq[2].id == 21u && hq[3].id == 20u);
        CHECK(pick_cold_heavy_lane_candidate(hq, true, 0u, 0, 6u, kC, kG) == 1u &&
              pick_cold_heavy_lane_candidate(hq, true, 1u, 0, 6u, kC, kG) == hq.size() &&
              pick_cold_heavy_lane_candidate(hq, true, 0u, 4, 6u, kC, kG) == hq.size() &&
              pick_deferred_drain_cold_heavy_candidate(hq, true, true, 0u, 0u, 2u, 0u, 2u, 4u, 1u, 5, 6u, kH, kC, kG) == 1u &&
              pick_deferred_drain_cold_heavy_candidate(hq, true, true, 0u, 1u, 2u, 0u, 2u, 4u, 1u, 5, 6u, kH, kC, kG) == hq.size());
        CHECK(effective_replay_worker_count(2u, 8u, 6u, 4000u, false) == 2u && effective_replay_worker_count(2u, 16u, 6u, 4000u, true) == 2u);
        std::vector<DeferredCand> cq = {{600u * 1024u, 0u, false, 30u, 0u, false, false, false},
                                        {600u * 1024u, 0u, false, 31u, 0u, false, true, false}};
        sort_deferred_candidates_v2(cq, /*want_hot=*/false, /*warm_cache=*/true, kH);
        CHECK(cq[0].id == 31u);
    }
    CHECK(kCaptureWarmFrameWaitMaxNs <= 6000ull * 1000000ull && kCaptureColdGiantFrameWaitMaxNs <= 2000ull * 1000000ull &&
          kCaptureColdGiantFrameWaitMaxNs == 2u * kCaptureColdGiantPipeWaitMaxNs);
    CHECK(replay_can_acquire_gate_slot(0, 6u, 0, false, 0u) && replay_can_acquire_gate_slot(4, 6u, 0, false, 0u) &&
          !replay_can_acquire_gate_slot(5, 6u, 1, false, 0u) && !replay_can_acquire_gate_slot(6, 6u, 0, false, 0u) &&
          replay_can_acquire_gate_slot(3, 6u, 0, true, 0u) && !replay_can_acquire_gate_slot(4, 6u, 0, true, 0u) &&
          !replay_can_acquire_gate_slot(0, 6u, 0, true, 1u));
    std::atomic<uint32_t> gslot{0u};
    CHECK(try_acquire_capped_slot(gslot, 1u) && !try_acquire_capped_slot(gslot, 1u) && gslot.load() == 1u);

    // Builder threads: clamped to the cap, untouched when not bounded.
    CHECK(clamp_to_compile_cap(6, 2) == 2);
    CHECK(clamp_to_compile_cap(12, kBrowserCompileBudget) == 8);
    CHECK(clamp_to_compile_cap(1, 4) == 1);
    CHECK(clamp_to_compile_cap(6, 0) == 6);
    CHECK(clamp_to_compile_cap(0, 2) == 0);

    // The gate: full at the cap, a forced compile goes past it, try_begin never does.
    CompileGate g;
    g.configure(2);
    CHECK(!g.full());
    CHECK(g.try_begin() && g.try_begin());
    CHECK(g.full() && !g.try_begin());
    g.begin();  // needed now: starts past the cap
    CHECK(g.inflight() == 3 && g.max_inflight() == 3);
    g.end();
    CHECK(g.full());  // 2 in flight
    CHECK(g.ended() == 1);
    g.end();
    CHECK(!g.full() && g.try_begin());
    CHECK(g.inflight() == 2 && g.max_inflight() == 3);
    g.end();
    g.end();
    CHECK(g.inflight() == 0 && g.ended() == 4);
    g.configure(0);  // not bounded
    for (int i = 0; i < 50; ++i) CHECK(g.try_begin());
    CHECK(!g.full() && g.max_inflight() == 50);

    // Racing builders never overshoot the cap.
    CompileGate rg;
    rg.configure(3);
    std::atomic<int> started{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&] {
            for (int i = 0; i < 200; ++i)
                if (rg.try_begin()) {
                    ++started;
                    std::this_thread::yield();
                    rg.end();
                }
        });
    for (std::thread& t : ts) t.join();
    CHECK(started.load() > 0 && rg.max_inflight() <= 3 && rg.inflight() == 0);
}

// The compile memory budget (#2708): Tint's peak per WGSL byte, the headroom rule, and the reservation.
void test_compile_budget_model() {
    constexpr uint64_t MiB = uint64_t{1} << 20, GiB = uint64_t{1} << 30;
    // Estimate: ~220 bytes of peak per WGSL byte (measured 205 +- 8; a 1.45 MB module peaked at 282 MB, a 5.4 MB one at 927 MB).
    CHECK(tint_peak_estimate(0) == 0);
    CHECK(tint_peak_estimate(1453187) == 1453187 * kTintPeakBytesPerWgslByte);
    CHECK(tint_peak_estimate(1453187) > 282 * MiB && tint_peak_estimate(1453187) < 400 * MiB);
    CHECK(tint_peak_estimate(5434473) > 927 * MiB);
    CHECK(tint_peak_estimate(~uint64_t{0}) == ~uint64_t{0});  // saturates

    // Headroom under the 12 GiB ceiling, within [512 MiB, 2 GiB].
    const CompileBudgetPolicy dyn;
    CHECK(compile_budget_bytes(dyn, 0) == kCompileBudgetMaxBytes);
    CHECK(compile_budget_bytes(dyn, 9 * GiB) == kCompileBudgetMaxBytes);    // 3 GiB left, capped at 2
    CHECK(compile_budget_bytes(dyn, 10 * GiB) == 2 * GiB);                  // exactly 2 GiB left
    CHECK(compile_budget_bytes(dyn, 10 * GiB + 512 * MiB) == 1536 * MiB);   // the report's 10.5 GiB leaves 1.5 GiB
    CHECK(compile_budget_bytes(dyn, 12 * GiB - 100 * MiB) == kCompileBudgetMinBytes);  // 100 MiB left: the floor
    CHECK(compile_budget_bytes(dyn, 12 * GiB) == kCompileBudgetMinBytes);
    CHECK(compile_budget_bytes(dyn, 46 * GiB) == kCompileBudgetMinBytes);   // gpusplit1 at the Tint abort: never below the floor
    CHECK(kCompileBudgetMaxBytes <= kBrowserPrivateBytes && kBrowserPrivateBytes == 12 * GiB);

    // PG6_COMPILE_BUDGET_MB: N MiB fixed, 0 = not bounded, anything else = the headroom rule.
    CompileBudgetPolicy p = resolve_compile_budget("1024");
    CHECK(p.fixed && p.fixed_bytes == GiB && compile_budget_bytes(p, 50 * GiB) == GiB);
    p = resolve_compile_budget("0");
    CHECK(p.fixed && p.fixed_bytes == kCompileBudgetUnbounded && compile_budget_bytes(p, 0) == kCompileBudgetUnbounded);
    CHECK(!resolve_compile_budget(nullptr).fixed && !resolve_compile_budget("").fixed);
    CHECK(!resolve_compile_budget("lots").fixed && !resolve_compile_budget("-5").fixed && !resolve_compile_budget("12x").fixed);
    CHECK(resolve_compile_budget("18446744073709551615").fixed_bytes == kCompileBudgetUnbounded);  // overflow = not bounded

    // Reservation: fits -> admitted; over budget -> refused; the first compile is always admitted, even above the budget.
    CompileBudget b;
    CHECK(b.try_reserve(300 * MiB, 1000 * MiB) && b.reserved() == 300 * MiB);
    CHECK(b.try_reserve(700 * MiB, 1000 * MiB) && b.reserved() == 1000 * MiB);  // exactly the budget fits
    CHECK(!b.try_reserve(1, 1000 * MiB) && b.reserved() == 1000 * MiB);
    b.release(700 * MiB);
    CHECK(!b.try_reserve(701 * MiB, 1000 * MiB));
    CHECK(b.try_reserve(700 * MiB, 1000 * MiB) && b.peak() == 1000 * MiB);
    b.release(1000 * MiB);
    CHECK(b.reserved() == 0);
    CHECK(b.try_reserve(5 * GiB, 1 * GiB) && b.reserved() == 5 * GiB && b.peak() == 5 * GiB);  // alone, above the budget
    CHECK(!b.try_reserve(1, 1 * GiB));                                                         // nothing joins it
    b.release(5 * GiB);
    // Unbounded (and a budget that shrank under what is reserved) never underflows.
    CHECK(b.try_reserve(GiB, kCompileBudgetUnbounded) && b.try_reserve(GiB, kCompileBudgetUnbounded) && b.reserved() == 2 * GiB);
    CHECK(!b.try_reserve(MiB, GiB));  // budget below the 2 GiB already reserved
    b.release(2 * GiB);
    // A forced compile (the executor thread's) starts regardless but holds budget against the workers.
    b.reserve_forced(900 * MiB);
    CHECK(!b.try_reserve(200 * MiB, 1000 * MiB) && b.try_reserve(100 * MiB, 1000 * MiB));
    b.release(1000 * MiB);
    CHECK(b.reserved() == 0);
    b.clear_peak();
    CHECK(b.peak() == 0);

    // A burst of eight 3.1 MB pack modules (1.45 MB handed to Dawn, ~320 MB each by the estimate) on a host at the report's
    // 10.5 GiB private: 1.5 GiB of budget holds five at once, not eight; at 46 GiB (the floor) one at a time.
    const uint64_t one = tint_peak_estimate(1453187);
    auto admitted = [&](uint64_t priv) {
        CompileBudget burst;
        const uint64_t budget = compile_budget_bytes(dyn, priv);
        int n = 0;
        for (int i = 0; i < 8; ++i)
            if (burst.try_reserve(one, budget)) ++n;
        return n;
    };
    CHECK(admitted(10 * GiB + 512 * MiB) == 5);
    CHECK(admitted(0) == 6);  // 2 GiB ceiling
    CHECK(admitted(46 * GiB) == 1);

    // Racing workers: the reserved total stays within the budget whenever more than one compile holds it.
    CompileBudget rb;
    constexpr uint64_t kRaceBudget = 1000 * MiB, kPiece = 300 * MiB;
    std::atomic<uint64_t> max_seen{0};
    std::atomic<int> got{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < 8; ++t)
        ts.emplace_back([&] {
            for (int i = 0; i < 300; ++i)
                if (rb.try_reserve(kPiece, kRaceBudget)) {
                    ++got;
                    uint64_t seen = rb.reserved(), m = max_seen.load();
                    while (seen > m && !max_seen.compare_exchange_weak(m, seen)) {
                    }
                    std::this_thread::yield();
                    rb.release(kPiece);
                }
        });
    for (std::thread& t : ts) t.join();
    CHECK(got.load() > 0 && max_seen.load() <= kRaceBudget && rb.peak() <= kRaceBudget && rb.reserved() == 0);
}

void test_pipeline_join_model() {
    using Payload = std::shared_ptr<int>;
    using Table = JoinTable<Payload>;
    auto ok_outcome = [](const Payload& p) {
        JoinOutcome<Payload> o;
        o.ok = true;
        o.value = p;
        return o;
    };

    // Replay first: the title joins the compile in flight and gets its pipeline; nothing is built twice.
    {
        std::weak_ptr<int> weak;
        {
            Table t;
            std::shared_ptr<Table::Ticket> a, b;
            CHECK(t.claim_replay("k") == Table::ReplayClaim::Build);
            CHECK(t.claim_title("k", &a) == Table::TitleClaim::Joined && a);
            CHECK(t.claim_title("k", &b) == Table::TitleClaim::Joined && b && a != b);  // every joiner has a ticket
            CHECK(t.joiners("k") == 2 && t.counts().inflight == 1 && t.counts().joined == 2);
            JoinOutcome<Payload> out;
            CHECK(!a->take(&out) && !a->done() && !a->wait(0));
            const Payload built = std::make_shared<int>(7);
            weak = built;
            t.finish("k", ok_outcome(built));
            CHECK(t.joiners("k") == 0 && t.counts().inflight == 0);
            CHECK(a->done() && a->wait(0) && a->take(&out) && out.ok && out.value && *out.value == 7);
            CHECK(b->take(&out) && out.ok && out.value.get() == built.get());  // the same pipeline for both
            out = JoinOutcome<Payload>();
            // The table keeps no payload once the tickets are drained.
            CHECK(weak.use_count() == 1);
            // A later title creation (the replay build is done): its own compile, Dawn's cache serves it.
            std::shared_ptr<Table::Ticket> c;
            CHECK(t.claim_title("k", &c) == Table::TitleClaim::Own && !c && t.counts().title_after_replay == 1);
            // And the replay never builds it twice.
            CHECK(t.claim_replay("k") == Table::ReplayClaim::Skip);
        }
        CHECK(weak.expired());
    }

    // Title first: the replay skips what the title asked for; the title's own compile is never joined.
    {
        Table t;
        std::shared_ptr<Table::Ticket> a, b;
        CHECK(t.claim_title("k", &a) == Table::TitleClaim::Own && !a);
        CHECK(t.claim_replay("k") == Table::ReplayClaim::Skip && t.counts().replay_skipped == 1);
        CHECK(t.claim_title("k", &b) == Table::TitleClaim::Own && !b);  // a second title creation compiles on its own
        CHECK(t.counts().inflight == 0 && t.counts().replay_claimed == 0 && t.counts().title_own == 2);
        t.finish("k", ok_outcome(std::make_shared<int>(1)));  // nothing in flight: ignored
        CHECK(t.counts().inflight == 0);
        // Distinct descriptors do not interact.
        CHECK(t.claim_replay("other") == Table::ReplayClaim::Build);
        CHECK(t.claim_replay("other") == Table::ReplayClaim::Skip);
    }

    // The replay compile fails: every joiner gets the failure text, the replay's own counts stay apart.
    {
        Table t;
        std::shared_ptr<Table::Ticket> a, b;
        CHECK(t.claim_replay("k") == Table::ReplayClaim::Build);
        CHECK(t.claim_title("k", &a) == Table::TitleClaim::Joined);
        CHECK(t.claim_title("k", &b) == Table::TitleClaim::Joined);
        JoinOutcome<Payload> failed;
        failed.message = "Error while parsing WGSL";
        t.finish("k", failed);
        JoinOutcome<Payload> out;
        CHECK(a->take(&out) && !out.ok && out.message == "Error while parsing WGSL" && !out.value);
        CHECK(b->take(&out) && !out.ok && out.message == failed.message);
        CHECK(t.counts().joined == 2 && t.counts().joined_failed == 2 && t.counts().inflight == 0);
        t.finish("k", ok_outcome(std::make_shared<int>(1)));  // finishing twice does not answer again
        JoinOutcome<Payload> again;
        CHECK(!a->take(&again) || !again.ok);
    }

    // Abandon: free when nobody joined (a later title creation owns it), refused once a title is waiting.
    {
        Table t;
        std::shared_ptr<Table::Ticket> a, b;
        CHECK(t.claim_replay("k") == Table::ReplayClaim::Build);
        CHECK(t.abandon("k") && t.counts().inflight == 0 && t.size() == 0);
        CHECK(t.claim_title("k", &a) == Table::TitleClaim::Own && !a);
        CHECK(t.abandon("k"));  // not a replay build: nothing to give up
        CHECK(t.claim_replay("j") == Table::ReplayClaim::Build);
        CHECK(t.claim_title("j", &b) == Table::TitleClaim::Joined);
        CHECK(!t.abandon("j") && t.counts().inflight == 1);  // the replay has to finish it
        t.finish("j", ok_outcome(std::make_shared<int>(3)));
        JoinOutcome<Payload> out;
        CHECK(b->take(&out) && out.ok && *out.value == 3);
    }

    // clear (device lost / teardown): every joined ticket fails, the table is empty, nothing is retained.
    {
        std::weak_ptr<int> weak;
        {
            Table t;
            std::shared_ptr<Table::Ticket> a, b;
            CHECK(t.claim_replay("k") == Table::ReplayClaim::Build);
            CHECK(t.claim_replay("m") == Table::ReplayClaim::Build);
            CHECK(t.claim_title("k", &a) == Table::TitleClaim::Joined);
            CHECK(t.claim_title("m", &b) == Table::TitleClaim::Joined);
            t.finish("m", ok_outcome(std::make_shared<int>(9)));
            t.clear("device lost");
            JoinOutcome<Payload> out;
            CHECK(a->take(&out) && !out.ok && out.message == "device lost");
            CHECK(b->take(&out) && out.ok && *out.value == 9);  // finished before the clear: its answer stands
            CHECK(t.size() == 0 && t.counts().inflight == 0 && t.counts().joined_failed == 1);
            weak = out.value;
            out = JoinOutcome<Payload>();
            CHECK(weak.expired());
            std::shared_ptr<Table::Ticket> c;
            CHECK(t.claim_title("k", &c) == Table::TitleClaim::Own);  // a fresh start
        }
    }

    // A waiter blocks until a builder on another thread finishes; a timeout leaves the ticket open.
    {
        Table t;
        std::shared_ptr<Table::Ticket> a;
        CHECK(t.claim_replay("k") == Table::ReplayClaim::Build);
        CHECK(t.claim_title("k", &a) == Table::TitleClaim::Joined);
        CHECK(!a->wait(2ull * 1000000ull));
        std::thread builder([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            t.finish("k", ok_outcome(std::make_shared<int>(5)));
        });
        CHECK(a->wait(UINT64_MAX));
        builder.join();
        JoinOutcome<Payload> out;
        CHECK(a->take(&out) && out.ok && *out.value == 5);
    }

    // Both orders at once from two threads: every key ends with exactly one compile, and every title that joined
    // gets the answer (no lost wakeup, no double build).
    {
        Table t;
        constexpr int kKeys = 400;
        std::atomic<int> built{0}, own{0}, joined{0}, skipped{0}, answered{0};
        std::vector<std::string> keys;
        for (int i = 0; i < kKeys; ++i) keys.push_back("key" + std::to_string(i));
        std::thread replay([&] {
            for (const std::string& k : keys) {
                if (t.claim_replay(k) != Table::ReplayClaim::Build) {
                    ++skipped;
                    continue;
                }
                ++built;
                std::this_thread::yield();
                t.finish(k, ok_outcome(std::make_shared<int>(1)));
            }
        });
        std::thread title([&] {
            std::vector<std::shared_ptr<Table::Ticket>> tickets;
            for (auto it = keys.rbegin(); it != keys.rend(); ++it) {  // the opposite order: they meet in the middle
                std::shared_ptr<Table::Ticket> ticket;
                if (t.claim_title(*it, &ticket) == Table::TitleClaim::Joined) {
                    ++joined;
                    tickets.push_back(ticket);
                } else {
                    ++own;
                }
            }
            for (auto& ticket : tickets) {
                JoinOutcome<Payload> out;
                if (ticket->wait(UINT64_MAX) && ticket->take(&out) && out.ok) ++answered;
            }
        });
        replay.join();
        title.join();
        CHECK(built + skipped == kKeys && built == t.counts().replay_claimed && skipped == t.counts().replay_skipped);
        CHECK(joined + own == kKeys && joined == answered && t.counts().inflight == 0);
        // A key the title claimed first was skipped by the replay, so nothing was compiled twice.
        CHECK(skipped <= own);
    }
}

void test_pipeline_replay_model() {
    const ReplayPipeline r = replay_render_sample();
    const std::vector<uint8_t> enc = encode_replay_pipeline(r);
    ReplayPipeline back;
    CHECK(decode_replay_pipeline(enc.data(), enc.size(), &back));
    CHECK(encode_replay_pipeline(back) == enc);
    CHECK(back.layout.groups.size() == 3 && !back.layout.groups[1] && back.layout.groups[2]->empty());
    CHECK(back.fragment.null_entry == 1 && back.stage.entry == "vs_main" && back.depth_stencil.bias == -7);
    CHECK(back.buffers[0].attrs[1].offset == 12 && back.targets[0].color.dst == 5);
    for (size_t cut = 0; cut < enc.size(); ++cut) CHECK(!decode_replay_pipeline(enc.data(), cut, &back));
    std::vector<uint8_t> extra = enc;
    extra.push_back(0);
    CHECK(!decode_replay_pipeline(extra.data(), extra.size(), &back));

    ReplayPipeline c;
    c.kind = kReplayCompute;
    c.stage = {replay_pack_module_key(0x99, 4), 0, "cs_main"};
    const std::vector<uint8_t> cenc = encode_replay_pipeline(c);
    CHECK(decode_replay_pipeline(cenc.data(), cenc.size(), &back) && back.kind == kReplayCompute && back.has_layout == 0);
    CHECK(encode_replay_pipeline(back) == cenc);
    CHECK(replay_pack_module_key(0x99, 4) != replay_pack_module_key(0x99, 0));

    ReplayModule mp;
    mp.key = r.stage.module;
    mp.kind = kReplayModulePack;
    mp.pack_hash = 0x1234;
    ReplayModule mt;
    mt.key = r.fragment.module;
    mt.kind = kReplayModuleText;
    mt.text = "@fragment fn f() {}";
    ReplayModule mc;
    mc.key = c.stage.module;
    mc.pack_hash = 0x99;
    mc.shift = 4;

    ReplayRecorder rec;
    CHECK(!rec.has_pack_module(0x1234));
    CHECK(rec.note(r, {mp, mt}));
    CHECK(!rec.note(r, {mp, mt}));  // the same descriptor again
    CHECK(rec.has_pack_module(0x1234) && !rec.has_pack_module(0x99));  // created pack stages only
    CHECK(rec.take_dirty() && !rec.take_dirty());
    const ReplayFile f = rec.snapshot(0xabc);
    CHECK(f.records.size() == 1 && f.modules.size() == 2);
    const std::vector<uint8_t> bytes = encode_replay_file(f);
    ReplayFile g;
    std::string err;
    CHECK(decode_replay_file(bytes.data(), bytes.size(), 0xabc, &g, &err));
    CHECK(g.records.size() == 1 && g.records[0] == enc && g.modules.size() == 2);
    CHECK(!decode_replay_file(bytes.data(), bytes.size(), 0xabd, &g, &err) && err.find("pack") != std::string::npos);
    std::vector<uint8_t> bad = bytes;
    bad[bad.size() / 2] ^= 1;
    CHECK(!decode_replay_file(bad.data(), bad.size(), 0xabc, &g, &err));
    bad = bytes;
    bad[8] = static_cast<uint8_t>(kReplayLayoutVersion + 1);  // layout version, checksum fixed up
    const uint64_t sum = replay_fnv1a64(bad.data(), bad.size() - 8);
    std::memcpy(bad.data() + bad.size() - 8, &sum, 8);
    CHECK(!decode_replay_file(bad.data(), bad.size(), 0xabc, &g, &err) && err.find("layout") != std::string::npos);
    CHECK(!decode_replay_file(bytes.data(), bytes.size() - 1, 0xabc, &g, &err));

    // Next run: the loaded file is replayed; the title reaches the compute pipeline first, then the render one.
    ReplayRecorder next;
    ReplayFile loaded;
    CHECK(decode_replay_file(bytes.data(), bytes.size(), 0xabc, &loaded, &err));
    next.load(std::move(loaded));
    CHECK(next.loaded_count() == 1);
    CHECK(next.has_pack_module(0x1234) && !next.has_pack_module(0x99));  // compiled by the run that wrote the file
    ReplayPipeline lp;
    std::vector<ReplayModule> lm;
    CHECK(next.loaded_record(0, &lp, &lm) && encode_replay_pipeline(lp) == enc && lm.size() == 2);
    CHECK(lm[0].kind == kReplayModulePack && lm[1].text == mt.text);
    next.mark_loaded(0, 2);
    CHECK(next.note(c, {mc}));
    CHECK(next.has_pack_module(0x99));
    CHECK(next.snapshot(0xabc).records.size() == 2);  // the unreached render record is kept, after this run's
    CHECK(next.snapshot(0xabc).records[0] == cenc);
    CHECK(next.note(r, {mp, mt}));
    const ReplayRecorder::Counts n = next.counts();
    CHECK(n.recorded == 2 && n.hits == 1 && n.ready_hits == 1);
    const ReplayFile s2 = next.snapshot(0xabc);
    CHECK(s2.records.size() == 2 && s2.records[0] == cenc && s2.records[1] == enc && s2.modules.size() == 3);

    // A record whose replay build failed is not carried on.
    ReplayRecorder third;
    third.load(next.snapshot(0xabc));
    third.mark_loaded(1, 3);
    CHECK(third.snapshot(0xabc).records.size() == 1);
}

void test_sample_type_hints() {
    using namespace playgta6::gpu::native_exec;
    SampleTypeHints h;
    CHECK(h.json() == "{\"version\": 1, \"hints\": []}\n");
    CHECK(h.note(0x0123456789abcdefull, 2, 0, 12, 33));   // rg32uint
    CHECK(!h.note(0x0123456789abcdefull, 2, 0, 12, 33));  // the same slot once
    CHECK(!h.note(0x0123456789abcdefull, 2, 0, 12, 34));  // ... whatever the view's format
    CHECK(h.note(0x0123456789abcdefull, 2, 1, 12, 15));   // another group: r32sint
    CHECK(!h.note(0x1234, 1, 0, 3, 22));                  // rgba8unorm: not an integer view
    CHECK(!h.note(0x1234, 1, 0, 3, 47));                  // depth
    CHECK(!h.note(0, 1, 0, 3, 14));                       // no hash (inline WGSL)
    CHECK(h.size() == 2);
    CHECK(h.list()[0].sample_type == WgslSampleType::Uint && h.list()[1].sample_type == WgslSampleType::Sint);
    const std::string j = h.json();
    CHECK(j.find("{\"hash\": \"0x0123456789abcdef\", \"stage\": \"compute\", \"group\": 0, \"binding\": 12, "
                 "\"sample_type\": \"uint\", \"format\": \"rg32uint\"}") != std::string::npos);
    CHECK(j.find("\"group\": 1, \"binding\": 12, \"sample_type\": \"sint\", \"format\": \"r32sint\"") != std::string::npos);
    for (uint32_t i = 0; i < SampleTypeHints::kMax; ++i) h.note(0x99, 0, 2, i, 14);
    CHECK(h.size() == SampleTypeHints::kMax);
    CHECK(!h.note(0x98, 0, 0, 0, 14));  // bounded
    h.clear();
    CHECK(h.size() == 0 && h.note(0x0123456789abcdefull, 2, 0, 12, 33));

    // An auto-layout group 0 remap: a float texture binding passes over the integer view (a dummy); the view
    // is its hint, taken once. With the binding declared integer the remap binds the view.
    std::vector<RemapResource> av(3);
    av[0].binding = 4; av[0].kind = WgslBindingKind::Texture; av[0].format = 22; av[0].view_dim = 2;  // rgba8unorm
    av[1].binding = 5; av[1].kind = WgslBindingKind::Texture; av[1].format = 33; av[1].view_dim = 2;  // rg32uint
    av[2].binding = 6; av[2].kind = WgslBindingKind::Texture; av[2].format = 15; av[2].view_dim = 3;  // r32sint array
    WgslBinding wf; wf.kind = WgslBindingKind::Texture; wf.binding = 1; wf.view_dim = 2;
    RemapPicker pk(av, {}, true);
    CHECK(pk.pick(wf).index == 0);
    CHECK(pk.pick(wf).kind == PickResult::Kind::Dummy);
    auto k = pk.pick_integer_texture(wf, false);
    CHECK(k && *k == 1);
    CHECK(!pk.pick_integer_texture(wf, false));  // taken; the sint view has another dimension
    wf.view_dim = 3;
    CHECK(pk.pick(wf).kind == PickResult::Kind::Dummy);
    k = pk.pick_integer_texture(wf, false);
    CHECK(k && *k == 2);
    WgslBinding wu = wf; wu.view_dim = 2; wu.sample_type = WgslSampleType::Uint;
    RemapPicker pk2(av, {}, true);
    CHECK(pk2.pick(wu).index == 1);
    CHECK(!pk2.pick_integer_texture(wu, false));  // an integer binding is no hint
    // by binding number: the integer view at the float binding's number is a dummy, not an invalid group
    WgslBinding wb = wf; wb.binding = 5; wb.view_dim = 2;
    RemapPicker pk3(av, {}, true);
    CHECK(pk3.pick_binding(wb).kind == PickResult::Kind::Dummy);
    k = pk3.pick_integer_texture(wb, true);
    CHECK(k && *k == 1);
    wb.sample_type = WgslSampleType::Uint;
    RemapPicker pk4(av, {}, true);
    CHECK(pk4.pick_binding(wb).index == 1);
    wb.binding = 4;
    CHECK(pk4.pick_binding(wb).kind == PickResult::Kind::Dummy);  // a float view at an integer binding
}

void test_shader_module_lru() {
    using namespace playgta6::gpu::native_exec;
    ShaderModuleLru lru;
    CHECK(lru.empty() && lru.size() == 0);
    CHECK(!lru.contains(10));
    CHECK(!lru.erase(10));

    // Basic insertion and LRU ordering: 1 (oldest), 2, 3, 4 (newest).
    lru.touch(1);
    lru.touch(2);
    lru.touch(3);
    lru.touch(4);
    CHECK(lru.size() == 4 && lru.contains(1) && lru.contains(4));

    // Touch promotion: 1 becomes MRU; order is now [1, 4, 3, 2] (2 is oldest).
    lru.touch(1);
    std::vector<uint32_t> evicted;
    size_t n = lru.evict_oldest(
        2, [](uint32_t) { return true; }, [&](uint32_t id) { evicted.push_back(id); });
    CHECK(n == 2);
    CHECK(evicted.size() == 2 && evicted[0] == 2 && evicted[1] == 3);
    CHECK(lru.size() == 2 && lru.contains(1) && lru.contains(4) && !lru.contains(2) && !lru.contains(3));

    // Pinned entries are skipped without stopping reclamation of older/next evictable entries.
    lru.touch(5);
    lru.touch(6);
    // Order (MRU -> LRU): [6, 5, 1, 4]. Pin 4 (oldest) and 5; evict down to 2 -> should evict 1 and 6.
    evicted.clear();
    n = lru.evict_oldest(
        2, [](uint32_t id) { return id != 4 && id != 5; }, [&](uint32_t id) {
            CHECK(!lru.contains(id));  // removed before callback
            evicted.push_back(id);
        });
    CHECK(n == 2);
    CHECK(evicted.size() == 2 && evicted[0] == 1 && evicted[1] == 6);
    CHECK(lru.size() == 2 && lru.contains(4) && lru.contains(5));

    // When all remaining entries are pinned, evict_oldest stops cleanly with 0 evictions.
    evicted.clear();
    n = lru.evict_oldest(
        0, [](uint32_t) { return false; }, [&](uint32_t id) { evicted.push_back(id); });
    CHECK(n == 0 && evicted.empty() && lru.size() == 2);

    // Erase and clear.
    CHECK(lru.erase(4) && !lru.contains(4) && lru.size() == 1);
    CHECK(!lru.erase(4));
    lru.clear();
    CHECK(lru.empty() && lru.size() == 0 && !lru.contains(5));
    CHECK(lru.total_weight() == 0);

    // Weights (the WGSL bytes of a live module): a byte budget evicts the oldest entries even below the count cap.
    lru.touch(1, 100);
    lru.touch(2, 300);
    lru.touch(3, 50);
    lru.touch(4, 200);  // order (MRU -> LRU): 4, 3, 2, 1
    CHECK(lru.total_weight() == 650);
    lru.touch(1);  // weight 0 keeps the recorded one; order: 1, 4, 3, 2
    CHECK(lru.total_weight() == 650);
    lru.touch(2, 400);  // a nonzero weight replaces it; order: 2, 1, 4, 3
    CHECK(lru.total_weight() == 750);
    evicted.clear();
    n = lru.evict_oldest(
        32, [](uint32_t id) { return id != 4; }, [&](uint32_t id) { evicted.push_back(id); }, 600);
    // 3 (oldest, 50) goes, 4 is pinned and skipped, 1 (100) goes: 750 -> 600.
    CHECK(n == 2 && evicted.size() == 2 && evicted[0] == 3 && evicted[1] == 1);
    CHECK(lru.total_weight() == 600 && lru.contains(2) && lru.contains(4));
    // The most recently used entry is never evicted by weight alone, even when it is over the budget by itself.
    lru.clear();
    lru.touch(7, 1000);
    CHECK(lru.evict_oldest(32, [](uint32_t) { return true; }, [](uint32_t) {}, 10) == 0 && lru.contains(7));
    lru.touch(8, 5);
    evicted.clear();
    n = lru.evict_oldest(32, [](uint32_t) { return true; }, [&](uint32_t id) { evicted.push_back(id); }, 10);
    CHECK(n == 1 && evicted[0] == 7 && lru.total_weight() == 5 && lru.size() == 1);
    CHECK(lru.erase(8) && lru.total_weight() == 0);
}

void test_alias_scratch_urgent_trim() {
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    struct MockBuf {
        uint64_t id = 0;
        uint64_t bytes = 0;
    };
    uint64_t next_id = 1;
    auto factory = [&](uint64_t bytes) { return MockBuf{next_id++, bytes}; };

    // 1. Policy selection thresholds (alias_scratch_effective_policy).
    {
        // Small pool over tiny soft budget without VRAM pressure keeps 2-frame protection.
        const AliasScratchPolicy p = alias_scratch_effective_policy(10240, 2048, 16, 256 * kMiB);
        CHECK(p.soft_budget_bytes == 2048);
        CHECK(p.idle_frames == 16);
        CHECK(p.pressure_min_idle_frames == kAliasScratchPressureMinIdleFrames);
    }
    {
        // Oversized burst (> max(soft_budget, 128 MiB)) switches to immediate post-submit eviction (0 frames).
        const AliasScratchPolicy p = alias_scratch_effective_policy(192 * kMiB, 64 * kMiB, 16, 0);
        CHECK(p.soft_budget_bytes == 64 * kMiB);
        CHECK(p.idle_frames == 16);
        CHECK(p.pressure_min_idle_frames == 0);
    }
    {
        // Respects a larger explicit soft budget (192 MiB <= max(256 MiB, 128 MiB)).
        const AliasScratchPolicy p = alias_scratch_effective_policy(192 * kMiB, 256 * kMiB, 1, 0);
        CHECK(p.idle_frames == kAliasScratchPressureMinIdleFrames);
        CHECK(p.pressure_min_idle_frames == kAliasScratchPressureMinIdleFrames);
    }
    {
        // Over soft budget under Dawn VRAM pressure (>= 1.8 GiB) also triggers immediate eviction.
        const AliasScratchPolicy p =
            alias_scratch_effective_policy(80 * kMiB, 64 * kMiB, 16, kAliasScratchVramPressureBytes);
        CHECK(p.pressure_min_idle_frames == 0);
    }

    // 2. AliasScratchPool::trim_idle with pressure_min_idle_frames == 0:
    //    evicts age == 0 non-borrowed entries largest-first on equal frame down to soft_budget_bytes,
    //    while strictly preserving actively borrowed buffers.
    AliasScratchPool<MockBuf> pool;
    pool.begin_dispatch();
    const MockBuf keep_borrowed = pool.acquire(16 * kMiB, 10, factory);  // 16 MiB
    const MockBuf keep_steady = pool.acquire(30 * kMiB, 10, factory);    // 32 MiB
    const MockBuf spike_a = pool.acquire(180 * kMiB, 10, factory);       // 192 MiB
    const MockBuf spike_b = pool.acquire(180 * kMiB, 10, factory);       // 192 MiB
    pool.end_dispatch();
    CHECK(keep_borrowed.bytes == 16 * kMiB && keep_steady.bytes == 32 * kMiB);
    CHECK(spike_a.bytes == 192 * kMiB && spike_b.bytes == 192 * kMiB);
    CHECK(pool.live_bytes() == 432 * kMiB);

    // Re-borrow the 16 MiB buffer on frame 10; all 4 entries have age == 0.
    pool.begin_dispatch();
    CHECK(pool.acquire(16 * kMiB, 10, factory).id == keep_borrowed.id);

    std::vector<MockBuf> evicted_list;
    const AliasScratchPolicy urgent{64 * kMiB, 16, /*pressure_min_idle_frames=*/0};
    const size_t evicted = pool.trim_idle(/*current_frame=*/10, urgent, [&](MockBuf& b) {
        evicted_list.push_back(b);
    });
    // Both 192 MiB spikes evicted immediately (largest first on frame 10 tie);
    // 16 MiB borrowed + 32 MiB steady = 48 MiB <= 64 MiB remain intact.
    CHECK(evicted == 2);
    CHECK(evicted_list.size() == 2);
    CHECK(evicted_list[0].bytes == 192 * kMiB);
    CHECK(evicted_list[1].bytes == 192 * kMiB);
    CHECK(pool.live_count() == 2);
    CHECK(pool.live_bytes() == 48 * kMiB);
    CHECK(pool.stats().evictions == 2);
    CHECK(pool.stats().evicted_bytes == 384 * kMiB);

    // Tightening soft budget to 0 MiB while 16 MiB is still borrowed evicts only the non-borrowed
    // 32 MiB buffer and preserves the borrowed 16 MiB buffer without looping.
    evicted_list.clear();
    const size_t evicted2 =
        pool.trim_idle(/*current_frame=*/10, AliasScratchPolicy{0, 16, 0}, [&](MockBuf& b) {
            evicted_list.push_back(b);
        });
    CHECK(evicted2 == 1);
    CHECK(evicted_list.size() == 1 && evicted_list[0].id == keep_steady.id);
    CHECK(pool.live_count() == 1);
    CHECK(pool.live_bytes() == 16 * kMiB);

    pool.end_dispatch();
    // Once unborrowed, soft_budget == 0 with pressure_min_idle_frames == 0 evicts it immediately.
    evicted_list.clear();
    const size_t evicted3 =
        pool.trim_idle(/*current_frame=*/10, AliasScratchPolicy{0, 16, 0}, [&](MockBuf& b) {
            evicted_list.push_back(b);
        });
    CHECK(evicted3 == 1);
    CHECK(evicted_list.size() == 1 && evicted_list[0].id == keep_borrowed.id);
    CHECK(pool.live_count() == 0 && pool.live_bytes() == 0);

    // 3. Mid-frame post-submit trim gate (should_trim_alias_scratch_midframe, #2419, #663):
    //    only triggers when live_bytes > soft_budget_bytes AND no dispatch holds active borrows,
    //    pending twin-writer merges, or pre-dispatch snapshots.
    CHECK(!should_trim_alias_scratch_midframe(0, 64 * kMiB, 0, 0, 0));
    CHECK(!should_trim_alias_scratch_midframe(64 * kMiB, 64 * kMiB, 0, 0, 0));
    CHECK(should_trim_alias_scratch_midframe(64 * kMiB + 1, 64 * kMiB, 0, 0, 0));
    CHECK(should_trim_alias_scratch_midframe(192 * kMiB, 64 * kMiB, 0, 0, 0));
    CHECK(!should_trim_alias_scratch_midframe(192 * kMiB, 64 * kMiB, 1, 0, 0));  // borrowed active
    CHECK(!should_trim_alias_scratch_midframe(192 * kMiB, 64 * kMiB, 0, 1, 0));  // pending merge
    CHECK(!should_trim_alias_scratch_midframe(192 * kMiB, 64 * kMiB, 0, 0, 1));  // pending snap

    // End-to-end mid-frame Iter 17a spike check: a 192 MiB scratch buffer allocated mid-frame
    // cannot be trimmed while borrowed, and is immediately evicted right after end_dispatch() +
    // mid-frame submit without waiting for Present (frame stays at 1815).
    pool.begin_dispatch();
    const MockBuf mid_spike = pool.acquire(182 * kMiB, 1815, factory);  // 192 MiB class
    CHECK(mid_spike.bytes == 192 * kMiB);
    CHECK(!should_trim_alias_scratch_midframe(pool.live_bytes(), 64 * kMiB, pool.borrowed_buckets(), 0, 0));
    pool.end_dispatch();
    CHECK(should_trim_alias_scratch_midframe(pool.live_bytes(), 64 * kMiB, pool.borrowed_buckets(), 0, 0));
    const AliasScratchPolicy mid_policy = alias_scratch_effective_policy(pool.live_bytes(), 64 * kMiB, 16, 0);
    CHECK(mid_policy.pressure_min_idle_frames == 0);
    evicted_list.clear();
    CHECK(pool.trim_idle(/*current_frame=*/1815, mid_policy, [&](MockBuf& b) { evicted_list.push_back(b); }) == 1);
    CHECK(evicted_list.size() == 1 && evicted_list[0].id == mid_spike.id);
    CHECK(pool.live_bytes() == 0);
}

// G66 mesh pipelines: a draw after a dropped mesh stage dispatch reads another pipeline's records.
void test_mesh_output_gate() {
    struct Entry {
        uint32_t binding = 0;
        uint8_t kind = 0, subtype = 0;
    };
    constexpr uint8_t kStorage = 1, kReadOnly = 2;
    const std::vector<std::vector<Entry>> mesh_stage = {{{0, 0, 0}}, {}, {}, {{0, 0, kStorage}, {24, 0, kReadOnly}}};
    const std::vector<std::vector<Entry>> mesh_draw = {{}, {}, {}, {{0, 0, kReadOnly}}};
    const std::vector<std::vector<Entry>> ro_pack_only = {{}, {}, {}, {{5, 0, kReadOnly}}};
    const std::vector<std::vector<Entry>> three_groups = {{{0, 0, kStorage}}, {}, {}};
    CHECK(binds_mesh_output(mesh_stage, kStorage) && !binds_mesh_output(mesh_stage, kReadOnly));
    CHECK(binds_mesh_output(mesh_draw, kReadOnly) && !binds_mesh_output(mesh_draw, kStorage));
    CHECK(!binds_mesh_output(ro_pack_only, kReadOnly) && !binds_mesh_output(three_groups, kStorage));
    const std::vector<std::vector<Entry>> texture_at_0 = {{}, {}, {}, {{0, 2, kReadOnly}}};
    CHECK(!binds_mesh_output(texture_at_0, kReadOnly));

    MeshOutputGate gate;
    CHECK(!gate.draw_blocked(true) && !gate.draw_blocked(false));
    gate.dispatch(true, false);  // the mesh stage's pipeline is still compiling: dropped
    CHECK(gate.draw_blocked(true) && !gate.draw_blocked(false));
    gate.dispatch(false, true);  // other compute work does not touch the mesh output
    CHECK(gate.draw_blocked(true));
    gate.dispatch(true, true);  // the next mesh dispatch ran: its draw reads its own records
    CHECK(!gate.draw_blocked(true));
    gate.dispatch(false, false);
    CHECK(!gate.draw_blocked(true));
}

// Standard WebGPU 1.0 IBL cubemap array LUT sidecar source (`"source": {"cube_array_lut": true}`, #3380/#3404).
void test_reflection_cube_array_lut_sidecar() {
    const std::string valid_doc = R"({
        "schema": "playgta6-stage-reflection",
        "version": 3,
        "stages": {
            "0x0032c153d66f94c2": {
                "stage": "fragment",
                "entry_point": "fs_main",
                "bindings": [
                    {
                        "group": 0,
                        "binding": 69,
                        "name": "tex_ibl_cubes",
                        "kind": "texture",
                        "view_dimension": "cube-array",
                        "sample_type": "float",
                        "source": {
                            "lane_indexed_resource_heap": { "max_count": 16, "shift": 0 }
                        }
                    },
                    {
                        "group": 0,
                        "binding": 70,
                        "name": "pg6_cube_lut",
                        "kind": "read_only_storage",
                        "min_binding_size_bytes": 4,
                        "source": { "cube_array_lut": true }
                    }
                ]
            }
        }
    })";
    reflect::ReflectionRegistry reg;
    const std::string err = reg.load(valid_doc);
    CHECK(err.empty());
    CHECK(reg.shader_count() == 1u);
    const reflect::StageRecord* rec = reg.lookup_hash(0x0032c153d66f94c2ull);
    CHECK(rec != nullptr && rec->layout_complete);
    if (rec && !rec->group_layouts.empty()) {
        bool found_lut = false;
        for (const auto& le : rec->group_layouts[0]) {
            if (le.binding == 70u) {
                found_lut = (le.kind == reflect::LayoutEntryDesc::Kind::Buffer &&
                             le.buffer_type == 2u &&  // read-only-storage
                             le.min_binding_size == 4u);
            }
        }
        CHECK(found_lut);
    }

    // Invalid variants must still be rejected cleanly.
    const auto expect_fail = [](const std::string& doc) {
        reflect::ReflectionRegistry r;
        CHECK(!r.load(doc).empty());
        CHECK(r.shader_count() == 0u);
    };
    expect_fail(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"read_only_storage","source":{"cube_array_lut":false}}]}}})");
    expect_fail(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"read_only_storage","source":{"cube_array_lut":true,"user_sgpr":0}}]}}})");
    expect_fail(R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":{"cube_array_lut":true}}]}}})");
}

int main() {
    test_memory_model(); test_mesh_output_gate(); test_present_model(); test_shader_payloads(); test_pack();
    test_formats(); test_write_texture_plan(); test_clamps(); test_walk(); test_clear_color();
    test_begin_render_pass(); test_write_buffer(); test_split_frames(); test_digest(); test_readback_decode();
    test_readback_layout(); test_readback_deliver(); test_v1_vertex_layout(); test_negotiated_limits(); test_layout_remap();
    test_blit_model(); test_show_target_model(); test_target_dump_model(); test_pipe_wait_budget(); test_recovery_replay_model();
    test_recovery_hot_wait_parallel(); test_shader_workers(); test_remap_bindings_match(); test_raise_remap_min_sizes(); test_wgsl_declared_min_sizes();
    test_shifted_pack_shader(); test_wgsl_group_bindings(); test_fit_missing_groups(); test_fit_stage_limits(); test_layout_over_limit_table();
    test_reflected_remap_layout_limits(); test_fit_failure_classes(); test_fragment_outputs(); test_error_scope_model(); test_device_error_kinds();
    test_binding_fit(); test_view_alias_model(); test_clear_model(); test_gpu_stall_watch(); test_gpu_stall_monitor_fake_fence();
    test_gpu_stall_action_and_record(); test_inflight_record(); test_inflight_sub_pipes(); test_submit_gpu_times(); test_submit_split_trigger();
    test_submit_count_cut(); test_breadcrumb_log(); test_compute_pass_split(); test_time_split(); test_inline_wgsl_signature();
    test_dispatch_watch(); test_adapter_model(); test_usage_scope_model(); test_binding_access_model(); test_rt_prelude_model();
    test_reorder_window_model(); test_pipeline_replay_model(); test_pipeline_join_model(); test_compile_cap_model(); test_reflection_cube_array_lut_sidecar();
    test_shader_module_lru(); test_sample_type_hints(); test_alias_scratch_urgent_trim(); test_compile_budget_model();
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_exec_model: ok\n");
    return 0;
}
