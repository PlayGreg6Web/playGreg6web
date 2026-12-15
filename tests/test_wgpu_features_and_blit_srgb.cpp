// Unit + optional Dawn GPU tests for Wave 6F-1 (Refs #2419):
// 1. Wasm default WebGPU feature mask (DepthClipControl, Float32Blendable, DualSourceBlending)
//    and PSO lowering parity with/without each feature.
// 2. Native Dawn blit_model sRGB/HDR encoding decisions, view-format siblings, and 2-slot cache.
// 3. Live Dawn GPU verification (when PLAYGTA6_NATIVE_EXECUTOR=1): optional feature gating,
//    dual-source blend factor downgrade on MRT, float32 blendability, and sRGB/HDR present blit
//    pixel readback without double-gamma crush.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/native_exec/blit_model.h"
#include "gpu/pso_cache.h"
#include "wasm_boot.h"

#ifdef PLAYGTA6_NATIVE_EXECUTOR
#include "gpu/cube_array_heap.h"
#include "gpu/native_exec/cube_array_pack.h"
#include "gpu/native_exec/native_executor.h"
#include "gpu/native_exec/native_executor_types.h"
#endif

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

namespace pso = playgta6::gpu::pso;
namespace ne = playgta6::gpu::native_exec;

void test_wasm_default_features_and_pso_lowering() {
    namespace F = pso::WgpuFeature;
    const uint32_t defaults = playgta6::boot::kDefaultWasmWgpuFeatures;

    // All 9 browser-negotiated WebGPU features must be enabled by default (R22 P0 #2).
    CHECK((defaults & F::TextureCompressionBc) != 0);
    CHECK((defaults & F::Depth32FloatStencil8) != 0);
    CHECK((defaults & F::Rg11b10UfloatRenderable) != 0);
    CHECK((defaults & F::TextureFormatsTier1) != 0);
    CHECK((defaults & F::Bgra8UnormStorage) != 0);
    CHECK((defaults & F::Float32Filterable) != 0);
    CHECK((defaults & F::DepthClipControl) != 0);
    CHECK((defaults & F::Float32Blendable) != 0);
    CHECK((defaults & F::DualSourceBlending) != 0);
    CHECK(defaults == F::All);

    playgta6::boot::WasmBootConfig cfg;
    CHECK(cfg.wgpu_features == defaults);

    // 1. DepthClipEnable = false -> unclipped_depth = 1 under defaults, stripped cleanly when absent.
    {
        pso::D3D12GraphicsPsoDesc desc{};
        desc.vs = 0x1111;
        desc.ps = 0x2222;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        desc.RasterizerState.DepthClipEnable = false;

        pso::PipelineKeyOptions with_defaults{};
        with_defaults.features = defaults;
        const auto res_on = pso::make_graphics_pipeline_key(desc, {}, with_defaults);
        CHECK(res_on.key.primitive.unclipped_depth == 1);
        CHECK((res_on.diagnostics & pso::PipelineDiag::DepthClipControlUnavailable) == 0);

        pso::PipelineKeyOptions without_dcc{};
        without_dcc.features = defaults & ~F::DepthClipControl;
        const auto res_off = pso::make_graphics_pipeline_key(desc, {}, without_dcc);
        CHECK(res_off.key.primitive.unclipped_depth == 0);
        CHECK((res_off.diagnostics & pso::PipelineDiag::DepthClipControlUnavailable) != 0);
    }

    // 2. Float32 blendability: R32_FLOAT / R32G32_FLOAT / R32G32B32A32_FLOAT blend under defaults,
    //    stripped cleanly when Float32Blendable is absent.
    {
        CHECK(pso::is_blendable(pso::WgpuTextureFormat::R32Float, defaults));
        CHECK(pso::is_blendable(pso::WgpuTextureFormat::Rg32Float, defaults));
        CHECK(pso::is_blendable(pso::WgpuTextureFormat::Rgba32Float, defaults));
        CHECK(!pso::is_blendable(pso::WgpuTextureFormat::R32Float, defaults & ~F::Float32Blendable));
        CHECK(!pso::is_blendable(pso::WgpuTextureFormat::Rg32Float, defaults & ~F::Float32Blendable));
        CHECK(!pso::is_blendable(pso::WgpuTextureFormat::Rgba32Float, defaults & ~F::Float32Blendable));

        pso::D3D12GraphicsPsoDesc desc{};
        desc.vs = 0x1112;
        desc.ps = 0x2223;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = pso::DxgiFormat::R32G32B32A32_FLOAT;
        desc.BlendState.RenderTarget[0].BlendEnable = true;
        desc.BlendState.RenderTarget[0].SrcBlend = pso::D3D12Blend::SrcAlpha;
        desc.BlendState.RenderTarget[0].DestBlend = pso::D3D12Blend::InvSrcAlpha;
        desc.BlendState.RenderTarget[0].BlendOp = pso::D3D12BlendOp::Add;

        pso::PipelineKeyOptions opts_on{};
        opts_on.features = defaults;
        const auto res_on = pso::make_graphics_pipeline_key(desc, {}, opts_on);
        CHECK(res_on.key.color_targets[0].blend_enabled == 1);

        pso::PipelineKeyOptions opts_off{};
        opts_off.features = defaults & ~F::Float32Blendable;
        const auto res_off = pso::make_graphics_pipeline_key(desc, {}, opts_off);
        CHECK(res_off.key.color_targets[0].blend_enabled == 0);
    }

    // 3. Dual-source blending: Src1/InvSrc1/Src1Alpha/InvSrc1Alpha preserved under defaults,
    //    downgraded to Src/OneMinusSrc/SrcAlpha/OneMinusSrcAlpha when DualSourceBlending is absent.
    {
        pso::D3D12GraphicsPsoDesc desc{};
        desc.vs = 0x1113;
        desc.ps = 0x2224;
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = pso::DxgiFormat::R8G8B8A8_UNORM;
        desc.BlendState.RenderTarget[0].BlendEnable = true;
        desc.BlendState.RenderTarget[0].SrcBlend = pso::D3D12Blend::Src1Color;
        desc.BlendState.RenderTarget[0].DestBlend = pso::D3D12Blend::InvSrc1Color;
        desc.BlendState.RenderTarget[0].SrcBlendAlpha = pso::D3D12Blend::Src1Alpha;
        desc.BlendState.RenderTarget[0].DestBlendAlpha = pso::D3D12Blend::InvSrc1Alpha;

        pso::PipelineKeyOptions opts_on{};
        opts_on.features = defaults;
        const auto res_on = pso::make_graphics_pipeline_key(desc, {}, opts_on);
        CHECK(res_on.key.color_targets[0].color.src_factor == pso::WgpuBlendFactor::Src1);
        CHECK(res_on.key.color_targets[0].color.dst_factor == pso::WgpuBlendFactor::OneMinusSrc1);
        CHECK(res_on.key.color_targets[0].alpha.src_factor == pso::WgpuBlendFactor::Src1Alpha);
        CHECK(res_on.key.color_targets[0].alpha.dst_factor == pso::WgpuBlendFactor::OneMinusSrc1Alpha);

        pso::PipelineKeyOptions opts_off{};
        opts_off.features = defaults & ~F::DualSourceBlending;
        const auto res_off = pso::make_graphics_pipeline_key(desc, {}, opts_off);
        CHECK(res_off.key.color_targets[0].color.src_factor == pso::WgpuBlendFactor::Src);
        CHECK(res_off.key.color_targets[0].color.dst_factor == pso::WgpuBlendFactor::OneMinusSrc);
        CHECK(res_off.key.color_targets[0].alpha.src_factor == pso::WgpuBlendFactor::SrcAlpha);
        CHECK(res_off.key.color_targets[0].alpha.dst_factor == pso::WgpuBlendFactor::OneMinusSrcAlpha);
    }
}

void test_blit_model_srgb_and_hdr_selection() {
    // Compatible view-format siblings for swapchain surface configuration.
    CHECK(ne::compatible_view_format_code(22) == 23);  // rgba8unorm -> rgba8unorm-srgb
    CHECK(ne::compatible_view_format_code(23) == 22);  // rgba8unorm-srgb -> rgba8unorm
    CHECK(ne::compatible_view_format_code(27) == 28);  // bgra8unorm -> bgra8unorm-srgb
    CHECK(ne::compatible_view_format_code(28) == 27);  // bgra8unorm-srgb -> bgra8unorm
    CHECK(ne::compatible_view_format_code(40) == 0);   // rgba16float has no sRGB sibling

    // sRGB intermediates -> non-sRGB SDR canvas must apply exact IEC 61966-2-1 sRGB encode once.
    for (uint8_t src : {uint8_t{23}, uint8_t{28}}) {
        for (uint8_t canvas : {uint8_t{22}, uint8_t{27}}) {
            CHECK(ne::should_apply_srgb_encode_on_blit(src, canvas, false));
            CHECK(ne::blit_shader_wgsl(src, canvas, false) == ne::kBlitSrgbEncodeWgsl);
            // Hardware -srgb target view encodes once in HW -> shader must stay passthrough.
            CHECK(!ne::should_apply_srgb_encode_on_blit(src, canvas, true));
            CHECK(ne::blit_shader_wgsl(src, canvas, true) == ne::kBlitWgsl);
            CHECK(ne::blit_target_view_format_code(src, canvas, true) == ne::compatible_view_format_code(canvas));
            CHECK(ne::blit_target_view_format_code(src, canvas, false) == canvas);
        }
    }

    // Linear HDR intermediates -> non-sRGB SDR canvas must apply sRGB encode once.
    for (uint8_t hdr : {uint8_t{9}, uint8_t{16}, uint8_t{21}, uint8_t{29}, uint8_t{31}, uint8_t{32},
                        uint8_t{35}, uint8_t{40}, uint8_t{43}}) {
        CHECK(ne::should_apply_srgb_encode_on_blit(hdr, 27, false));
        CHECK(ne::blit_shader_wgsl(hdr, 27, false) == ne::kBlitSrgbEncodeWgsl);
        CHECK(!ne::should_apply_srgb_encode_on_blit(hdr, 27, true));
        CHECK(ne::blit_shader_wgsl(hdr, 27, true) == ne::kBlitWgsl);
        // Linear HDR -> linear HDR canvas (rgba16float = 40): passthrough, never sRGB-encode.
        CHECK(!ne::should_apply_srgb_encode_on_blit(hdr, 40, false));
        CHECK(ne::blit_shader_wgsl(hdr, 40, false) == ne::kBlitWgsl);
    }

    // Pre-encoded SDR sources -> SDR canvas: raw passthrough (never double-encode).
    for (uint8_t sdr : {uint8_t{22}, uint8_t{27}}) {
        for (uint8_t canvas : {uint8_t{22}, uint8_t{27}}) {
            CHECK(!ne::should_apply_srgb_encode_on_blit(sdr, canvas, false));
            CHECK(ne::blit_shader_wgsl(sdr, canvas, false) == ne::kBlitWgsl);
            CHECK(ne::blit_target_view_format_code(sdr, canvas, true) == canvas);
        }
    }

    // Verify shader text invariants.
    const std::string srgb_wgsl(ne::kBlitSrgbEncodeWgsl);
    const std::string raw_wgsl(ne::kBlitWgsl);
    CHECK(srgb_wgsl.find("linear_to_srgb") != std::string::npos);
    CHECK(srgb_wgsl.find("12.92") != std::string::npos);
    CHECK(srgb_wgsl.find("1.055") != std::string::npos);
    CHECK(raw_wgsl.find("linear_to_srgb") == std::string::npos);
}

#ifdef PLAYGTA6_NATIVE_EXECUTOR
void test_native_exec_helpers() {
    // wgpu_format_code round-trips every color format 1..43.
    for (uint8_t code = 1; code <= 43; ++code) {
        const wgpu::TextureFormat fmt = ne::wgpu_format(code);
        CHECK(ne::wgpu_format_code(fmt) == code);
    }
    CHECK(ne::wgpu_format_code(wgpu::TextureFormat::Undefined) == 0);

    // sanitize_dual_source_blend_factor: preserves when allowed, downgrades when disallowed.
    using BF = wgpu::BlendFactor;
    CHECK(ne::sanitize_dual_source_blend_factor(BF::Src1, true) == BF::Src1);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::OneMinusSrc1, true) == BF::OneMinusSrc1);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::Src1Alpha, true) == BF::Src1Alpha);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::OneMinusSrc1Alpha, true) == BF::OneMinusSrc1Alpha);

    CHECK(ne::sanitize_dual_source_blend_factor(BF::Src1, false) == BF::Src);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::OneMinusSrc1, false) == BF::OneMinusSrc);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::Src1Alpha, false) == BF::SrcAlpha);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::OneMinusSrc1Alpha, false) == BF::OneMinusSrcAlpha);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::SrcAlpha, false) == BF::SrcAlpha);
    CHECK(ne::sanitize_dual_source_blend_factor(BF::One, false) == BF::One);

    // DeviceFeatures + blendable() gating for Float32Blendable.
    ne::DeviceFeatures df{};
    CHECK(!df.depth_clip_control && !df.float32_blendable && !df.dual_source_blending);
    CHECK(!ne::blendable(16, df));  // r32float
    CHECK(!ne::blendable(35, df));  // rg32float
    CHECK(!ne::blendable(43, df));  // rgba32float
    df.float32_blendable = true;
    CHECK(ne::blendable(16, df));
    CHECK(ne::blendable(35, df));
    CHECK(ne::blendable(43, df));

    // BlitPipelineCache slot mapping.
    CHECK(ne::BlitPipelineCache::slot_index(false) == 0u);
    CHECK(ne::BlitPipelineCache::slot_index(true) == 1u);
}

bool px_near(const ne::FrameImage& img, uint32_t x, uint32_t y, int b, int g, int r, int a, int tol) {
    if (img.pixels.size() < (size_t{y} * img.width + x + 1) * 4) return false;
    const uint8_t* p = &img.pixels[(size_t{y} * img.width + x) * 4];
    auto ok_ch = [&](int got, int want) { return got >= want - tol && got <= want + tol; };
    const bool ok = ok_ch(p[0], b) && ok_ch(p[1], g) && ok_ch(p[2], r) && ok_ch(p[3], a);
    if (!ok) {
        std::fprintf(stderr, "pixel (%u,%u) = %u,%u,%u,%u (bgra), want %d,%d,%d,%d (+/-%d)\n",
                     x, y, p[0], p[1], p[2], p[3], b, g, r, a, tol);
    }
    return ok;
}

uint32_t run_enc(ne::NativeExecutor& ex, const playgta6::gpu::CommandEncoder& enc) {
    return ex.execute(enc.data(), enc.size());
}

playgta6::GpuBeginRenderPassPayload make_swapchain_clear_pass(uint8_t view_format, float r, float g, float b, float a) {
    playgta6::GpuBeginRenderPassPayload bp{};
    bp.color_count = 1;
    bp.color[0].texture_id = playgta6::kGpuSwapchainTextureId;
    bp.color[0].view.format = view_format;
    bp.color[0].load_op = static_cast<uint8_t>(playgta6::GpuLoadOp::Clear);
    bp.color[0].store_op = static_cast<uint8_t>(playgta6::GpuStoreOp::Store);
    bp.color[0].clear_value[0] = r;
    bp.color[0].clear_value[1] = g;
    bp.color[0].clear_value[2] = b;
    bp.color[0].clear_value[3] = a;
    return bp;
}

void emit_shader(playgta6::gpu::CommandEncoder& enc, uint32_t id, uint32_t stage, const char* wgsl) {
    const size_t len = std::strlen(wgsl);
    std::vector<uint8_t> buf(sizeof(playgta6::GpuCreateShaderModulePayload) + len);
    playgta6::GpuCreateShaderModulePayload h{};
    h.id = id;
    h.stage = stage;
    h.code_len = static_cast<uint32_t>(len);
    std::memcpy(buf.data(), &h, sizeof h);
    std::memcpy(buf.data() + sizeof h, wgsl, len);
    enc.emit_packet(playgta6::GpuOpcode::CreateShaderModule, buf.data(), buf.size());
}

void test_native_dawn_gpu_features_and_srgb_blit() {
    ne::ExecutorOptions opts;
    opts.width = 64;
    opts.height = 32;
    opts.present_width = 128;
    opts.present_height = 128;
    opts.async_pipelines = false;
    opts.force_fallback_adapter = true;  // deterministic WARP adapter when available
    ne::NativeExecutor::CreateStatus status = ne::NativeExecutor::CreateStatus::Failed;
    std::string error;
    auto ex = ne::NativeExecutor::create(opts, &status, &error);
    if (!ex) {
        // Fall back to default adapter if WARP is unavailable on this host.
        opts.force_fallback_adapter = false;
        ex = ne::NativeExecutor::create(opts, &status, &error);
    }
    if (!ex) {
        std::fprintf(stderr, "SKIP live Dawn GPU tests: %s\n", error.c_str());
        return;
    }

    // --- Part A: sRGB & HDR present blit without double-gamma crush ---
    // 1. SDR passthrough (bgra8unorm -> bgra8unorm letterboxed): 0.5 stays byte ~128 (never double-encoded).
    {
        playgta6::gpu::CommandEncoder f;
        f.begin_frame();
        f.clear_color(0.5f, 0.5f, 0.5f, 1.0f);
        f.present();
        CHECK(run_enc(*ex, f) == 1);
        CHECK(ex->stats().blit_frames == 1);
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 64, 5, 0, 0, 0, 255, 0));
        CHECK(px_near(img, 64, 64, 128, 128, 128, 255, 2));
    }

    // 2. sRGB intermediate (bgra8unorm-srgb = 28 -> bgra8unorm = 27):
    //    Linear clear 0.5 -> sRGB(0.5) = 1.055 * 0.5^(1/2.4) - 0.055 = 0.735357 -> byte 188.
    {
        const auto bp = make_swapchain_clear_pass(28, 0.5f, 0.5f, 0.5f, 1.0f);
        playgta6::gpu::CommandEncoder g;
        g.begin_frame();
        g.emit_packet(playgta6::GpuOpcode::BeginRenderPass, &bp, sizeof bp);
        g.emit_packet(playgta6::GpuOpcode::EndRenderPass, nullptr, 0);
        g.present();
        CHECK(run_enc(*ex, g) == 1);
        CHECK(ex->stats().blit_frames == 2);
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 64, 5, 0, 0, 0, 255, 0));
        CHECK(px_near(img, 64, 64, 188, 188, 188, 255, 2));
    }

    // 3. Linear HDR intermediate (rgb10a2unorm = 31 -> bgra8unorm = 27):
    //    Linear clear 0.5 -> sRGB(0.5) = byte 188 (not crushed to 128).
    {
        const auto bp = make_swapchain_clear_pass(31, 0.5f, 0.5f, 0.5f, 1.0f);
        playgta6::gpu::CommandEncoder h;
        h.begin_frame();
        h.emit_packet(playgta6::GpuOpcode::BeginRenderPass, &bp, sizeof bp);
        h.emit_packet(playgta6::GpuOpcode::EndRenderPass, nullptr, 0);
        h.present();
        CHECK(run_enc(*ex, h) == 1);
        CHECK(ex->stats().blit_frames == 3);
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 64, 64, 188, 188, 188, 255, 2));
    }

    // 4. Switch back to SDR passthrough (bgra8unorm = 27) -> cached slot 0 returns ~128, no stale sRGB pipeline.
    {
        const auto bp = make_swapchain_clear_pass(27, 0.5f, 0.5f, 0.5f, 1.0f);
        playgta6::gpu::CommandEncoder k;
        k.begin_frame();
        k.emit_packet(playgta6::GpuOpcode::BeginRenderPass, &bp, sizeof bp);
        k.emit_packet(playgta6::GpuOpcode::EndRenderPass, nullptr, 0);
        k.present();
        CHECK(run_enc(*ex, k) == 1);
        CHECK(ex->stats().blit_frames == 4);
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 64, 64, 128, 128, 128, 255, 2));
    }

    // --- Part B: Native Dawn pipeline creation with DepthClipControl, Float32Blendable, and DualSource MRT downgrade ---
    const char* kVs = R"(
@vertex fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[vid], 0.5, 1.0);
}
)";
    const char* kFs1 = R"(
@fragment fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.25, 0.5, 0.75, 1.0);
}
)";
    const char* kFs2 = R"(
struct Out { @location(0) c0: vec4<f32>, @location(1) c1: vec4<f32>, };
@fragment fn fs_main() -> Out {
    return Out(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec4<f32>(0.0, 1.0, 0.0, 1.0));
}
)";
    playgta6::gpu::CommandEncoder pipes;
    emit_shader(pipes, 100, 0, kVs);
    emit_shader(pipes, 101, 1, kFs1);
    emit_shader(pipes, 102, 1, kFs2);

    // Pipeline 1: unclipped_depth = 1 (accepted with DepthClipControl, safely stripped if unavailable).
    {
        playgta6::GpuCreateRenderPipeline2Payload rp{};
        rp.id = 200;
        rp.vs_module_id = 100;
        rp.fs_module_id = 101;
        rp.key.color_target_count = 1;
        rp.key.color_targets[0].format = 22;  // rgba8unorm
        rp.key.color_targets[0].write_mask = 0x0f;
        rp.key.primitive.topology = 0;
        rp.key.primitive.unclipped_depth = 1;
        rp.key.multisample.count = 1;
        rp.key.multisample.mask = 0xffffffffu;
        pipes.emit_packet(playgta6::GpuOpcode::CreateRenderPipeline2, &rp, sizeof rp);
    }

    // Pipeline 2: rgba32float (43) with blend enabled (preserved when Float32Blendable, stripped cleanly if not).
    {
        playgta6::GpuCreateRenderPipeline2Payload rp{};
        rp.id = 201;
        rp.vs_module_id = 100;
        rp.fs_module_id = 101;
        rp.key.color_target_count = 1;
        rp.key.color_targets[0].format = 43;  // rgba32float
        rp.key.color_targets[0].write_mask = 0x0f;
        rp.key.color_targets[0].blend_enabled = 1;
        rp.key.color_targets[0].color = {0, 4, 5, 0};  // add, src-alpha, one-minus-src-alpha
        rp.key.color_targets[0].alpha = {0, 1, 0, 0};
        rp.key.primitive.topology = 0;
        rp.key.multisample.count = 1;
        rp.key.multisample.mask = 0xffffffffu;
        pipes.emit_packet(playgta6::GpuOpcode::CreateRenderPipeline2, &rp, sizeof rp);
    }

    // Pipeline 3: dual-source blend factors on 2 MRT color targets (target_count > 1):
    // must safely downgrade Src1/OneMinusSrc1/Src1Alpha/OneMinusSrc1Alpha so Dawn accepts the pipeline with 0 errors.
    {
        playgta6::GpuCreateRenderPipeline2Payload rp{};
        rp.id = 202;
        rp.vs_module_id = 100;
        rp.fs_module_id = 102;
        rp.key.color_target_count = 2;
        for (int i = 0; i < 2; ++i) {
            rp.key.color_targets[i].format = 22;  // rgba8unorm
            rp.key.color_targets[i].write_mask = 0x0f;
            rp.key.color_targets[i].blend_enabled = 1;
            rp.key.color_targets[i].color = {0, 13, 14, 0};  // Src1, OneMinusSrc1
            rp.key.color_targets[i].alpha = {0, 15, 16, 0};  // Src1Alpha, OneMinusSrc1Alpha
        }
        rp.key.primitive.topology = 0;
        rp.key.multisample.count = 1;
        rp.key.multisample.mask = 0xffffffffu;
        pipes.emit_packet(playgta6::GpuOpcode::CreateRenderPipeline2, &rp, sizeof rp);
    }

    run_enc(*ex, pipes);
    CHECK(ex->stats().render_pipelines == 3);
    CHECK(ex->stats().invalid_pipelines == 0);
    CHECK(ex->stats().device_errors == 0);
    CHECK(ex->stats().packet_errors == 0);
    CHECK(ex->stats().device_lost == 0);
}

void test_cube_array_pack_model_and_live_refresh_on_warp() {
    // 1. Pure model checks: exact-copy base_mip guard + unfilterable float + non-float rejection.
    CHECK(ne::cube_pack_can_exact_copy(true, wgpu::TextureFormat::RGBA16Float, 128, 128, 0, 128));
    CHECK(!ne::cube_pack_can_exact_copy(true, wgpu::TextureFormat::RGBA16Float, 128, 128, 1, 128));
    CHECK(!ne::cube_pack_can_exact_copy(false, wgpu::TextureFormat::RGBA16Float, 128, 128, 0, 128));
    CHECK(!ne::cube_pack_can_exact_copy(true, wgpu::TextureFormat::RG11B10Ufloat, 128, 128, 0, 128));
    CHECK(!ne::cube_pack_can_exact_copy(true, wgpu::TextureFormat::RGBA16Float, 64, 64, 0, 128));
    CHECK(ne::cube_pack_is_unfilterable_float(wgpu::TextureFormat::RGBA32Float));
    CHECK(ne::cube_pack_is_unfilterable_float(wgpu::TextureFormat::RG32Float));
    CHECK(ne::cube_pack_is_unfilterable_float(wgpu::TextureFormat::R32Float));
    CHECK(!ne::cube_pack_is_unfilterable_float(wgpu::TextureFormat::RGBA16Float));
    CHECK(ne::cube_pack_is_float_sampleable(wgpu::TextureFormat::RGBA16Float));
    CHECK(ne::cube_pack_is_float_sampleable(wgpu::TextureFormat::RGBA32Float));
    CHECK(!ne::cube_pack_is_float_sampleable(wgpu::TextureFormat::R32Uint));
    CHECK(!ne::cube_pack_is_float_sampleable(wgpu::TextureFormat::Depth32Float));

    // 2. End-to-end Dawn GPU test (WARP): render-target RGBA16Float cubemap + R32Uint RGB9E5 twin
    //    cubemap must both pack in encoder order AFTER render/upload writes and refresh in-place
    //    on Frame 2 WITHOUT recreating the bind group (#3380, #3404).
    namespace cah = playgta6::gpu::cube_array_heap;
    cah::CubeHeapRegistry::global().reset();

    ne::ExecutorOptions opts;
    opts.width = 64;
    opts.height = 64;
    opts.present_width = 64;
    opts.present_height = 64;
    opts.async_pipelines = false;
    opts.force_fallback_adapter = true;
    ne::NativeExecutor::CreateStatus status = ne::NativeExecutor::CreateStatus::Failed;
    std::string error;
    auto ex = ne::NativeExecutor::create(opts, &status, &error);
    if (!ex) {
        opts.force_fallback_adapter = false;
        ex = ne::NativeExecutor::create(opts, &status, &error);
    }
    if (!ex) {
        std::fprintf(stderr, "SKIP cube_array_pack live Dawn test: %s\n", error.c_str());
        return;
    }

    // Create two 16x16x6 cubemaps:
    //   tex 500: RGBA16Float (format 40), render-target + sampled + CopySrc
    //   tex 501: R32Uint     (format 14), CopyDst + sampled (viewed as R9G9B9E5_SHAREDEXP = DXGI 67)
    playgta6::gpu::CommandEncoder setup;
    {
        playgta6::GpuCreateTexture2Payload t0{};
        t0.id = 500;
        t0.width = 16;
        t0.height = 16;
        t0.depth_or_layers = 6;
        t0.mip_levels = 1;
        t0.sample_count = 1;
        t0.usage_flags = 0x01u | 0x02u | 0x04u | 0x10u;  // CopySrc | CopyDst | TextureBinding | RenderAttachment
        t0.dimension = 1;                                // 2D
        t0.format = 40;                                  // RGBA16Float
        setup.emit_packet(playgta6::GpuOpcode::CreateTexture2, &t0, sizeof t0);

        playgta6::GpuCreateTexture2Payload t1{};
        t1.id = 501;
        t1.width = 16;
        t1.height = 16;
        t1.depth_or_layers = 6;
        t1.mip_levels = 1;
        t1.sample_count = 1;
        t1.usage_flags = 0x02u | 0x04u;  // CopyDst | TextureBinding
        t1.dimension = 1;                // 2D
        t1.format = 14;                  // R32Uint
        setup.emit_packet(playgta6::GpuOpcode::CreateTexture2, &t1, sizeof t1);

        playgta6::GpuCreateSampler2Payload sm{};
        sm.id = 510;
        sm.mag_filter = 1;
        sm.min_filter = 1;
        sm.max_anisotropy = 1;
        sm.lod_max_clamp = 32.0f;
        setup.emit_packet(playgta6::GpuOpcode::CreateSampler2, &sm, sizeof sm);
    }

    // Publish both cubemaps into CubeHeapRegistry BEFORE they have any pixel data written.
    cah::CubeHeapRegistry::global().publish(1u, {
        cah::CubeHeapSlot{3u, 500u, 10u, 0u, 1u, 0u},
        cah::CubeHeapSlot{7u, 501u, cah::kDxgiFormatR9G9B9E5, 0u, 1u, 0u},
    });

    // BGL 600: binding 0 = texture_cube_array<f32> (tagged), binding 1 = pg6_cube_lut (tagged), binding 2 = sampler.
    {
        playgta6::GpuCreateBindGroupLayoutPayload h{};
        h.id = 600;
        h.entry_count = 3;
        playgta6::GpuBindGroupLayoutEntry e[3]{};
        e[0].binding = 0;
        e[0].visibility = 0x2u;  // Fragment
        e[0].type = 2;           // Texture
        e[0].binding_type = 0;   // Float
        e[0].view_dimension = 5; // CubeArray
        e[0].storage_format = cah::kCubeArrayHeapStorageFormatTag;
        e[1].binding = 1;
        e[1].visibility = 0x2u;  // Fragment
        e[1].type = 0;           // Buffer
        e[1].binding_type = 2;   // ReadOnlyStorage
        e[1].view_dimension = cah::kCubeArrayLutViewDimTag;
        e[2].binding = 2;
        e[2].visibility = 0x2u;  // Fragment
        e[2].type = 1;           // Sampler
        e[2].binding_type = 0;   // Filtering
        std::vector<uint8_t> pkt(sizeof h + sizeof e);
        std::memcpy(pkt.data(), &h, sizeof h);
        std::memcpy(pkt.data() + sizeof h, e, sizeof e);
        setup.emit_packet(playgta6::GpuOpcode::CreateBindGroupLayout, pkt.data(), pkt.size());

        playgta6::GpuCreatePipelineLayoutPayload plh{};
        plh.id = 601;
        plh.bind_group_layout_count = 1;
        uint32_t bgl_id = 600;
        std::vector<uint8_t> plp(sizeof plh + sizeof bgl_id);
        std::memcpy(plp.data(), &plh, sizeof plh);
        std::memcpy(plp.data() + sizeof plh, &bgl_id, sizeof bgl_id);
        setup.emit_packet(playgta6::GpuOpcode::CreatePipelineLayout, plp.data(), plp.size());

        // Create BindGroup 602 BEFORE rendering tex 500 or uploading tex 501.
        playgta6::GpuCreateBindGroup2Payload bgh{};
        bgh.id = 602;
        bgh.layout_id = 600;
        bgh.entry_count = 3;
        playgta6::GpuBindGroupEntry2 bge[3]{};
        bge[0].binding = 0;
        bge[0].resource_type = 1;
        bge[0].resource_id = 0;
        bge[1].binding = 1;
        bge[1].resource_type = 0;
        bge[1].resource_id = 0;
        bge[2].binding = 2;
        bge[2].resource_type = 2;
        bge[2].resource_id = 510;
        std::vector<uint8_t> bgp(sizeof bgh + sizeof bge);
        std::memcpy(bgp.data(), &bgh, sizeof bgh);
        std::memcpy(bgp.data() + sizeof bgh, bge, sizeof bge);
        setup.emit_packet(playgta6::GpuOpcode::CreateBindGroup2, bgp.data(), bgp.size());
    }

    // Fullscreen shader: left half (x < 32) samples slot 3 (tex 500); right half (x >= 32) samples slot 7 (tex 501).
    static constexpr const char* kVs = R"(
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
    return vec4<f32>(p[i], 0.0, 1.0);
}
)";
    static constexpr const char* kFs = R"(
@group(0) @binding(0) var cube_arr: texture_cube_array<f32>;
@group(0) @binding(1) var<storage, read> cube_lut: array<u32>;
@group(0) @binding(2) var cube_samp: sampler;
@fragment fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let slot = select(7u, 3u, pos.x < 32.0);
    let layer = cube_lut[slot];
    if (layer == 0xffffffffu) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let c = textureSampleLevel(cube_arr, cube_samp, vec3<f32>(1.0, 0.0, 0.0), layer, 0.0);
    return vec4<f32>(clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
)";
    emit_shader(setup, 610, 0, kVs);
    emit_shader(setup, 611, 1, kFs);
    {
        playgta6::GpuCreateRenderPipeline2Payload rp{};
        rp.id = 612;
        rp.pipeline_layout_id = 601;
        rp.vs_module_id = 610;
        rp.fs_module_id = 611;
        rp.key.color_target_count = 1;
        rp.key.color_targets[0].format = 27;  // bgra8unorm
        rp.key.color_targets[0].write_mask = 0x0f;
        rp.key.primitive.topology = 0;
        rp.key.multisample.count = 1;
        rp.key.multisample.mask = 0xffffffffu;
        setup.emit_packet(playgta6::GpuOpcode::CreateRenderPipeline2, &rp, sizeof rp);
    }
    run_enc(*ex, setup);

    auto encode_frame = [&](float c500_r, float c500_g, float c500_b, uint32_t rgb9e5_word) {
        playgta6::gpu::CommandEncoder f;
        f.begin_frame();
        // 1. Render-pass clear of tex 500 face 0 (+X).
        playgta6::GpuBeginRenderPassPayload cube_pass{};
        cube_pass.color_count = 1;
        cube_pass.color[0].texture_id = 500;
        cube_pass.color[0].view.format = 40;
        cube_pass.color[0].view.dimension = 2;  // 2D slice
        cube_pass.color[0].view.base_mip_level = 0;
        cube_pass.color[0].view.mip_level_count = 1;
        cube_pass.color[0].view.base_array_layer = 0;
        cube_pass.color[0].view.array_layer_count = 1;
        cube_pass.color[0].load_op = static_cast<uint8_t>(playgta6::GpuLoadOp::Clear);
        cube_pass.color[0].store_op = static_cast<uint8_t>(playgta6::GpuStoreOp::Store);
        cube_pass.color[0].clear_value[0] = c500_r;
        cube_pass.color[0].clear_value[1] = c500_g;
        cube_pass.color[0].clear_value[2] = c500_b;
        cube_pass.color[0].clear_value[3] = 1.0f;
        f.emit_packet(playgta6::GpuOpcode::BeginRenderPass, &cube_pass, sizeof cube_pass);
        f.emit_packet(playgta6::GpuOpcode::EndRenderPass, nullptr, 0);

        // 2. Upload packed R9G9B9E5_SHAREDEXP into tex 501 face 0 (+X).
        std::vector<uint32_t> face_words(16u * 16u, rgb9e5_word);
        f.write_texture(501, 0, 0, 0, 0, 16, 16, 1, 16u * 4u, 16u, face_words.data(),
                        static_cast<uint32_t>(face_words.size() * 4u));

        // 3. Draw fullscreen triangle onto swapchain using cached BindGroup 602.
        const auto bp = make_swapchain_clear_pass(27, 0.0f, 0.0f, 0.0f, 1.0f);
        f.emit_packet(playgta6::GpuOpcode::BeginRenderPass, &bp, sizeof bp);
        f.set_pipeline(612);
        playgta6::GpuSetBindGroup2Payload sbg{};
        sbg.group_index = 0;
        sbg.bind_group_id = 602;
        f.emit_packet(playgta6::GpuOpcode::SetBindGroup2, &sbg, sizeof sbg);
        f.draw(3, 1, 0, 0);
        f.emit_packet(playgta6::GpuOpcode::EndRenderPass, nullptr, 0);
        f.present();
        CHECK(run_enc(*ex, f) == 1);
    };

    // Frame 1: tex 500 = (0.25, 0.5, 1.0); tex 501 RGB9E5 exp=15 (scale 2^-9), mant=(256, 128, 64) -> (0.5, 0.25, 0.125).
    // px_near expects BGRA byte order (b, g, r, a).
    const uint32_t rgb9e5_f1 = (15u << 27) | (64u << 18) | (128u << 9) | 256u;
    encode_frame(0.25f, 0.5f, 1.0f, rgb9e5_f1);
    {
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 16, 32, 255, 128, 64, 255, 3));   // tex 500 rendered cubemap (RGB 64,128,255 -> BGRA 255,128,64)
        CHECK(px_near(img, 48, 32, 32, 64, 128, 255, 3));    // tex 501 unpacked RGB9E5 cubemap (RGB 128,64,32 -> BGRA 32,64,128)
    }

    // Frame 2: Re-render tex 500 to (1.0, 0.5, 0.125) & update tex 501 to (0.125, 0.75, 0.5)
    // WITHOUT recreating BindGroup 602 — verifies live in-place encoder-ordered refresh!
    const uint32_t rgb9e5_f2 = (15u << 27) | (256u << 18) | (384u << 9) | 64u;
    encode_frame(1.0f, 0.5f, 0.125f, rgb9e5_f2);
    {
        ne::FrameImage img;
        CHECK(ex->read_last_frame(&img, &error));
        CHECK(px_near(img, 16, 32, 32, 128, 255, 255, 3));   // tex 500 updated on Frame 2 (RGB 255,128,32 -> BGRA 32,128,255)
        CHECK(px_near(img, 48, 32, 128, 191, 32, 255, 3));   // tex 501 updated on Frame 2 (RGB 32,191,128 -> BGRA 128,191,32)
    }

    CHECK(ex->stats().device_errors == 0);
    CHECK(ex->stats().packet_errors == 0);
    CHECK(ex->stats().device_lost == 0);
    cah::CubeHeapRegistry::global().reset();
}
#endif

}  // namespace

int main() {
    test_wasm_default_features_and_pso_lowering();
    test_blit_model_srgb_and_hdr_selection();
#ifdef PLAYGTA6_NATIVE_EXECUTOR
    test_native_exec_helpers();
    test_native_dawn_gpu_features_and_srgb_blit();
    test_cube_array_pack_model_and_live_refresh_on_warp();
#endif
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
        return 1;
    }
    std::printf("PASS: test_wgpu_features_and_blit_srgb\n");
    return 0;
}
