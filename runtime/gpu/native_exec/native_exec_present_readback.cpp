// NativeExecutor::Impl translation unit: native_exec_present_readback.cpp
#include "gpu/native_exec/native_executor_encoder.h"

namespace playgta6::gpu::native_exec {

// Normal play presents straight to the swapchain (no extra full-frame copy). Only while the F3 overlay or the
// stop banner is active does the frame go through the intermediate texture, so the last frame survives the
// present and can be redrawn with the overlay / banner after the guest stopped (overlay_needs_intermediate).
bool NativeExecutor::Impl::blit_active() const {
    return stream_format != swap_format || stream_w != swap_width || stream_h != swap_height ||
           overlay_needs_intermediate(window != nullptr, overlay_on, !ov_banner.empty());
}

OverlayStatus NativeExecutor::Impl::overlay_status() {
    OverlayStatus s;
    const uint64_t now = now_ns();
    const size_t n = 30;
    s.frame_ms = ov_hist.avg_ms(n);
    const bool recent = ov_last_present_ns && now - ov_last_present_ns < 500000000ull && s.frame_ms > 0;
    s.fps = recent ? 1000.0 / s.frame_ms : 0.0;
    s.draws_per_frame = ov_hist.avg_draws(n);
    if (time_table && now - ov_gpu_sample_ns >= 250000000ull) {
        ov_gpu_sample_ns = now;
        uint64_t fr = 0, ns = 0;
        time_table->measured_totals(&fr, &ns);
        if (fr > ov_gpu_frames) ov_gpu_ms = static_cast<double>(ns - ov_gpu_total_ns) / static_cast<double>(fr - ov_gpu_frames) / 1e6;
        ov_gpu_frames = fr;
        ov_gpu_total_ns = ns;
    }
    s.gpu_ms = ov_gpu_ms;
    s.audio_underruns = ov_underruns;
    s.present_mode = present_mode_name;
    if (gpu::present_pacer().honor_interval()) s.present_mode += " HONOR";
    s.fault = ov_fault;
    s.banner = ov_banner;
    s.show_stats = overlay_on;
    return s;
}

// Draws the box on top of the canvas (load, alpha blend). Nothing here touches the guest's frame.
void NativeExecutor::Impl::encode_overlay(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view) {
    const OverlayBitmap bm = render_overlay(overlay_status(), ov_hist);
    if (!ov_tex || ov_tex_w != bm.w || ov_tex_h != bm.h) {
        wgpu::TextureDescriptor td{};
        td.label = {"playgta6-overlay", WGPU_STRLEN};
        td.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
        td.dimension = wgpu::TextureDimension::e2D;
        td.size = {bm.w, bm.h, 1};
        td.format = wgpu::TextureFormat::RGBA8Unorm;
        ov_tex = device.CreateTexture(&td);
        ov_view = ov_tex.CreateView();
        ov_tex_w = bm.w;
        ov_tex_h = bm.h;
        ov_bg = nullptr;
    }
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = ov_tex;
    wgpu::TexelCopyBufferLayout layout{};
    layout.bytesPerRow = bm.w * 4;
    layout.rowsPerImage = bm.h;
    const wgpu::Extent3D size{bm.w, bm.h, 1};
    queue.WriteTexture(&dst, bm.rgba.data(), bm.rgba.size(), &layout, &size);
    wgpu::ShaderModule& passthrough_mod = blit_cache.slot(false).module;
    if (!passthrough_mod) {
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {kBlitWgsl, WGPU_STRLEN};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        md.label = {"playgta6-swapchain-blit-wgsl", WGPU_STRLEN};
        passthrough_mod = device.CreateShaderModule(&md);
    }
    if (!ov_sampler) {
        wgpu::SamplerDescriptor sd{};
        sd.magFilter = wgpu::FilterMode::Nearest;
        sd.minFilter = wgpu::FilterMode::Nearest;
        ov_sampler = device.CreateSampler(&sd);
    }
    if (!ov_pipeline || ov_pipeline_format != swap_format) {
        wgpu::BlendState blend{};  // premultiplied source: One / OneMinusSrcAlpha
        blend.color = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha};
        blend.alpha = {wgpu::BlendOperation::Add, wgpu::BlendFactor::One, wgpu::BlendFactor::OneMinusSrcAlpha};
        wgpu::ColorTargetState ct{};
        ct.format = swap_format;
        ct.blend = &blend;
        wgpu::FragmentState fs{};
        fs.module = passthrough_mod;
        fs.entryPoint = {"fs_main", 7};
        fs.targetCount = 1;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor rd{};
        rd.label = {"playgta6-overlay-pipeline", WGPU_STRLEN};
        rd.vertex.module = passthrough_mod;
        rd.vertex.entryPoint = {"vs_main", 7};
        rd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rd.primitive.cullMode = wgpu::CullMode::None;
        rd.fragment = &fs;
        ov_pipeline = device.CreateRenderPipeline(&rd);
        ov_pipeline_format = swap_format;
        ov_bg = nullptr;
    }
    if (!ov_bg) {
        wgpu::BindGroupEntry e[2]{};
        e[0].binding = 0;
        e[0].textureView = ov_view;
        e[1].binding = 1;
        e[1].sampler = ov_sampler;
        wgpu::BindGroupDescriptor bd{};
        bd.label = {"playgta6-overlay-bg", WGPU_STRLEN};
        bd.layout = ov_pipeline.GetBindGroupLayout(0);
        bd.entryCount = 2;
        bd.entries = e;
        ov_bg = device.CreateBindGroup(&bd);
    }
    const uint32_t scale = overlay_scale(swap_height);
    const uint32_t vw = std::min(bm.w * scale, swap_width), vh = std::min(bm.h * scale, swap_height);
    if (!vw || !vh) return;
    wgpu::RenderPassColorAttachment a{};
    a.view = canvas_view;
    a.loadOp = wgpu::LoadOp::Load;
    a.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor rp{};
    rp.label = {"playgta6-overlay-pass", WGPU_STRLEN};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &a;
    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
    pass.SetViewport(0.0f, 0.0f, static_cast<float>(bm.w * scale), static_cast<float>(bm.h * scale), 0.0f, 1.0f);
    pass.SetScissorRect(0, 0, vw, vh);
    pass.SetPipeline(ov_pipeline);
    pass.SetBindGroup(0, ov_bg);
    pass.Draw(3);
    pass.End();
    ++stats.overlay_frames;
}

// poll(): with the guest not presenting (stopped on a fault, loading) the last frame is redrawn from the
// intermediate texture when the overlay was toggled, the fault text changed, or every 250 ms for a resize.
void NativeExecutor::Impl::overlay_idle_redraw() {
    if (!window || !surface || lost || fatal || show_spec || frame_target) return;
    // No frozen frame (the guest stopped after a direct present, banner switched on late): the banner is drawn
    // on a dark canvas instead.
    const bool frozen = have_last_frame && intermediate;
    if (!frozen && ov_banner.empty()) return;
    const uint64_t now = now_ns();
    const bool due = overlay_dirty || ((overlay_on || !ov_banner.empty()) && now - ov_last_present_ns > 250000000ull &&
                                       now - ov_redraw_ns > 250000000ull);
    if (!due) return;
    overlay_dirty = false;
    ov_redraw_ns = now;
    FrameTarget t;
    if (!acquire_canvas(&t)) return;
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    if (frozen) {
        encode_blit(enc, t.canvas_view);
    } else {
        wgpu::RenderPassColorAttachment a{};
        a.view = t.canvas_view;
        a.loadOp = wgpu::LoadOp::Clear;
        a.storeOp = wgpu::StoreOp::Store;
        a.clearValue = {0.04, 0.04, 0.05, 1.0};
        wgpu::RenderPassDescriptor rp{};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        enc.BeginRenderPass(&rp).End();
    }
    if (overlay_on || !ov_banner.empty()) encode_overlay(enc, t.canvas_view);
    wgpu::CommandBuffer cb = enc.Finish();
    queue.Submit(1, &cb);
    pending_queue_write_bytes = 0;
    surface.Present();
}

void NativeExecutor::Impl::ensure_intermediate() {
    if (intermediate && intermediate_format == stream_format && intermediate_w == stream_w &&
        intermediate_h == stream_h)
        return;
    if (intermediate) intermediate.Destroy();  // before the new allocation, like the worker (no VRAM leak)
    have_last_frame = false;
    blit_cache.invalidate_bind_groups();
    wgpu::TextureDescriptor td{};
    td.label = {"playgta6-swapchain-intermediate", WGPU_STRLEN};
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding |
               wgpu::TextureUsage::CopySrc | wgpu::TextureUsage::CopyDst;
    td.dimension = wgpu::TextureDimension::e2D;
    td.size = {stream_w, stream_h, 1};
    td.format = stream_format;
    intermediate = device.CreateTexture(&td);
    intermediate_view = intermediate.CreateView();
    intermediate_format = stream_format;
    intermediate_w = stream_w;
    intermediate_h = stream_h;
}

// WgpuSwapchain._ensureBlitPipeline / _ensureBlitBindGroup / blitToCanvasIfNeeded: a fullscreen
// triangle sampling the intermediate texture into the canvas, inside the letterbox viewport.
// Selects passthrough (kBlitWgsl) vs IEC 61966-2-1 linear -> sRGB encode (kBlitSrgbEncodeWgsl)
// via blit_model.h and caches pipelines in a bounded 2-slot table keyed on (target_format, apply_srgb).
void NativeExecutor::Impl::encode_blit(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view,
                                       bool target_view_is_srgb) {
    const wgpu::TextureFormat src_fmt =
        intermediate_format != wgpu::TextureFormat::Undefined ? intermediate_format : stream_format;
    const uint8_t stream_code = wgpu_format_code(src_fmt);
    const uint8_t swap_code = wgpu_format_code(swap_format);
    const bool apply_srgb = should_apply_srgb_encode_on_blit(stream_code, swap_code, target_view_is_srgb);
    const char* wgsl_code = blit_shader_wgsl(stream_code, swap_code, target_view_is_srgb);
    const uint8_t target_code = target_view_is_srgb ? compatible_view_format_code(swap_code) : 0;
    const wgpu::TextureFormat target_format = target_code != 0 ? wgpu_format(target_code) : swap_format;

    if (!blit_cache.sampler) {
        wgpu::SamplerDescriptor sd{};
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        blit_cache.sampler = device.CreateSampler(&sd);
    }
    BlitPipelineSlot& slot = blit_cache.slot(apply_srgb);
    if (!slot.module) {
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {wgsl_code, WGPU_STRLEN};
        wgpu::ShaderModuleDescriptor md{};
        md.nextInChain = &wgsl;
        md.label = {apply_srgb ? "playgta6-swapchain-blit-srgb-wgsl" : "playgta6-swapchain-blit-wgsl", WGPU_STRLEN};
        slot.module = device.CreateShaderModule(&md);
    }
    if (!slot.pipeline || slot.format != target_format) {
        wgpu::ColorTargetState ct{};
        ct.format = target_format;
        wgpu::FragmentState fs{};
        fs.module = slot.module;
        fs.entryPoint = {"fs_main", 7};
        fs.targetCount = 1;
        fs.targets = &ct;
        wgpu::RenderPipelineDescriptor rd{};
        rd.label = {apply_srgb ? "playgta6-swapchain-blit-srgb-pipeline" : "playgta6-swapchain-blit-pipeline",
                    WGPU_STRLEN};
        rd.vertex.module = slot.module;
        rd.vertex.entryPoint = {"vs_main", 7};
        rd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rd.primitive.cullMode = wgpu::CullMode::None;
        rd.fragment = &fs;
        slot.pipeline = device.CreateRenderPipeline(&rd);
        slot.format = target_format;
        slot.bind_group = nullptr;
    }
    if (!slot.bind_group) {
        wgpu::BindGroupEntry e[2]{};
        e[0].binding = 0;
        e[0].textureView = intermediate_view;
        e[1].binding = 1;
        e[1].sampler = blit_cache.sampler;
        wgpu::BindGroupDescriptor bd{};
        bd.label = {apply_srgb ? "playgta6-swapchain-blit-srgb-bg" : "playgta6-swapchain-blit-bg", WGPU_STRLEN};
        bd.layout = slot.pipeline.GetBindGroupLayout(0);
        bd.entryCount = 2;
        bd.entries = e;
        slot.bind_group = device.CreateBindGroup(&bd);
    }
    wgpu::RenderPassColorAttachment a{};
    a.view = canvas_view;
    a.loadOp = wgpu::LoadOp::Clear;
    a.storeOp = wgpu::StoreOp::Store;
    a.clearValue = {0, 0, 0, 1};
    wgpu::RenderPassDescriptor rp{};
    rp.label = {"playgta6-swapchain-blit-pass", WGPU_STRLEN};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &a;
    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
    // With a window the rect is the window's own (DPI-aware) present rect, headless the plain letterbox.
    const PresentRect r = window ? window->present_rect(stream_w, stream_h)
                                 : letterbox_rect(stream_w, stream_h, swap_width, swap_height);
    if (r.w && r.h) {
        pass.SetViewport(static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                         static_cast<float>(r.h), 0.0f, 1.0f);
        pass.SetPipeline(slot.pipeline);
        pass.SetBindGroup(0, slot.bind_group);
        pass.Draw(3);
    }
    pass.End();
    ++stats.blit_frames;
}

bool NativeExecutor::Impl::ensure_show_pipeline(bool ms) {
    if (show_pipe_format != swap_format) {
        show_pipe[0] = show_pipe[1] = nullptr;
        show_bgl[0] = show_bgl[1] = nullptr;
        show_pipe_format = swap_format;
    }
    if (show_pipe[ms]) return true;
    build_show_pipeline(ms, swap_format, &show_pipe[ms], &show_bgl[ms]);
    if (!show_ub) {
        wgpu::BufferDescriptor bd{};
        bd.size = 48;
        bd.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        show_ub = device.CreateBuffer(&bd);
    }
    return static_cast<bool>(show_pipe[ms]);
}

// The display pipeline (show_target_wgsl) for a colour target of format fmt.
void NativeExecutor::Impl::build_show_pipeline(bool ms, wgpu::TextureFormat fmt, wgpu::RenderPipeline* pipe, wgpu::BindGroupLayout* bgl,
                             bool volume) {
    const std::string code = show_target_wgsl(ms, volume);
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {code.data(), code.size()};
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    md.label = {"playgta6-show-target-wgsl", WGPU_STRLEN};
    wgpu::ShaderModule mod = device.CreateShaderModule(&md);
    wgpu::BindGroupLayoutEntry le[2]{};
    le[0].binding = 0;
    le[0].visibility = wgpu::ShaderStage::Fragment;
    le[0].texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
    le[0].texture.viewDimension = volume ? wgpu::TextureViewDimension::e3D : wgpu::TextureViewDimension::e2D;
    le[0].texture.multisampled = ms;
    le[1].binding = 1;
    le[1].visibility = wgpu::ShaderStage::Fragment;
    le[1].buffer.type = wgpu::BufferBindingType::Uniform;
    le[1].buffer.minBindingSize = 48;
    wgpu::BindGroupLayoutDescriptor bgd{};
    bgd.entryCount = 2;
    bgd.entries = le;
    *bgl = device.CreateBindGroupLayout(&bgd);
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = bgl;
    wgpu::ColorTargetState ct{};
    ct.format = fmt;
    wgpu::FragmentState fs{};
    fs.module = mod;
    fs.entryPoint = "fs";
    fs.targetCount = 1;
    fs.targets = &ct;
    wgpu::RenderPipelineDescriptor rd{};
    rd.label = {"playgta6-show-target-pipeline", WGPU_STRLEN};
    rd.layout = device.CreatePipelineLayout(&pld);
    rd.vertex.module = mod;
    rd.vertex.entryPoint = "vs";
    rd.fragment = &fs;
    *pipe = device.CreateRenderPipeline(&rd);
}

// The title bar: the host's title + what --show-target shows + the screenshot notice.
std::string NativeExecutor::Impl::window_title() const {
    std::string t = show_target_title(last_title.empty() ? options.title : last_title, show_label);
    return shot_title_until_ns ? t + " | screenshot saved" : t;
}

void NativeExecutor::Impl::set_show_label(const std::string& label) {
    if (label == show_label) return;
    show_label = label;
    if (window) window->set_title(window_title());
}

// True when the chosen target was drawn into the canvas.
bool NativeExecutor::Impl::encode_show_target(wgpu::CommandEncoder& enc, const wgpu::TextureView& canvas_view) {
    show_candidates = playgta6::gpu::native_exec::show_target_candidates(frame_passes);
    ShowTargetSpec spec = *show_spec;
    TargetResolution res;
    if (show_manual) {
        spec.layer = show_manual_layer;
        spec.mip = show_manual_mip;
        if (show_manual_target) res.target = show_manual_target;
        else res.reason = "off";
    } else {
        res = resolve_show_target(spec, frame_passes);
    }
    show_last.reset();
    if (!res.target) {
        const bool quiet = res.reason == "off" || spec.kind == ShowTargetSpec::Kind::Cycle;
        if (!quiet) ++stats.show_target_unavailable;
        set_show_label(quiet ? std::string() : "unavailable: " + res.reason);
        return false;
    }
    const TargetRef ref = *res.target;
    auto fail = [&](const std::string& why) {
        ++stats.show_target_unavailable;
        set_show_label("tex " + std::to_string(ref.id) + (ref.depth ? " depth" : "") + ": " + why);
        return false;
    };
    auto tit = textures.find(ref.id);
    if (tit == textures.end()) return fail("no such texture (not created or destroyed)");
    TextureEntry& t = tit->second;
    ShowTexture st;
    st.format = t.geom.format;
    st.dimension = t.geom.dimension;
    st.usage = t.usage;
    st.sample_count = t.sample_count;
    st.width = t.geom.width;
    st.height = t.geom.height;
    st.layers = t.geom.depth_or_layers;
    st.mips = t.geom.mips;
    if (t.bc3d_fallback) st.dimension = 2;
    const std::string why = show_target_unsupported(st, ref.depth);
    if (!why.empty()) return fail("cannot be shown: " + why);
    const ShowSubresource sub = show_target_subresource(spec, ref, st);
    wgpu::TextureViewDescriptor vd{};
    vd.dimension = wgpu::TextureViewDimension::e2D;
    vd.baseMipLevel = sub.mip;
    vd.mipLevelCount = 1;
    vd.baseArrayLayer = sub.layer;
    vd.arrayLayerCount = 1;
    wgpu::TextureView view;
    if (ref.depth) {
        if (!depth_twin(ref.id, t, DepthRead::TwinF32)) return fail("depth twin could not be created");
        refresh_depth_twins(enc);
        vd.format = wgpu::TextureFormat::R32Float;
        view = t.twins[static_cast<size_t>(DepthRead::TwinF32)].tex.CreateView(&vd);
    } else {
        view = t.texture.CreateView(&vd);
    }
    const bool ms = t.sample_count > 1 && !ref.depth;
    if (!view || !ensure_show_pipeline(ms)) return fail("display pipeline unavailable");
    const uint32_t mw = show_target_mip_extent(st.width, sub.mip), mh = show_target_mip_extent(st.height, sub.mip);
    const PresentRect r = window ? window->present_rect(mw, mh) : letterbox_rect(mw, mh, swap_width, swap_height);
    if (!r.w || !r.h) return false;  // minimized
    const float u[8] = {static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                        static_cast<float>(r.h), static_cast<float>(mw), static_cast<float>(mh), spec.lo, spec.hi};
    uint32_t ubits[12] = {};
    std::memcpy(ubits, u, sizeof u);
    ubits[8] = ref.depth ? 1u : 0u;
    queue.WriteBuffer(show_ub, 0, ubits, sizeof ubits);
    wgpu::BindGroupEntry be[2]{};
    be[0].binding = 0;
    be[0].textureView = view;
    be[1].binding = 1;
    be[1].buffer = show_ub;
    be[1].size = 48;
    wgpu::BindGroupDescriptor bd{};
    bd.layout = show_bgl[ms];
    bd.entryCount = 2;
    bd.entries = be;
    wgpu::BindGroup group = device.CreateBindGroup(&bd);
    wgpu::RenderPassColorAttachment a{};
    a.view = canvas_view;
    a.loadOp = wgpu::LoadOp::Clear;
    a.storeOp = wgpu::StoreOp::Store;
    a.clearValue = {0, 0, 0, 1};
    wgpu::RenderPassDescriptor rp{};
    rp.label = {"playgta6-show-target-pass", WGPU_STRLEN};
    rp.colorAttachmentCount = 1;
    rp.colorAttachments = &a;
    wgpu::RenderPassEncoder pass = enc.BeginRenderPass(&rp);
    pass.SetViewport(static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.w),
                     static_cast<float>(r.h), 0.0f, 1.0f);
    pass.SetPipeline(show_pipe[ms]);
    pass.SetBindGroup(0, group);
    pass.Draw(3);
    pass.End();
    ++stats.show_target_frames;
    TargetRef shown = ref;
    shown.mip = sub.mip;
    shown.layer = sub.layer;
    show_last = shown;
    show_last_tex = st;
    show_last_sub = sub;
    set_show_label(playgta6::gpu::native_exec::show_target_label(ref, st, sub, spec));
    return true;
}

// F7 / F8 / F9 / F10 (show_target_model.h kHotkey*): the first one takes over from the selector.
void NativeExecutor::Impl::show_hotkeys(uint32_t bits) {
    if (!show_spec || !bits) return;
    if (!show_manual) {
        show_manual = true;
        show_manual_target = show_last;
        show_manual_layer = show_manual_mip = -1;
    }
    if (bits & (kHotkeyPrev | kHotkeyNext)) {
        show_manual_target = show_target_cycle(show_candidates, show_manual_target, (bits & kHotkeyNext) != 0);
        show_manual_layer = show_manual_mip = -1;
    }
    if (show_last) {
        if (bits & kHotkeyMip) show_manual_mip = show_target_step(show_last_sub.mip, show_last_tex.mips);
        if (bits & kHotkeyLayer) show_manual_layer = show_target_step(show_last_sub.layer, show_last_tex.layers);
    }
}

bool NativeExecutor::Impl::acquire_target() {
    if (frame_target) return true;
    FrameTarget t;
    if (!acquire(&t)) return false;
    frame_target = std::move(t);
    return true;
}

bool NativeExecutor::Impl::acquire(FrameTarget* t) {
    if (!acquire_canvas(t)) return false;
    t->blit = blit_active();
    if (t->blit) {
        ensure_intermediate();
        t->texture = intermediate;
        t->view = intermediate_view;
    } else {
        t->view = t->canvas_view;
    }
    return true;
}

bool NativeExecutor::Impl::acquire_canvas(FrameTarget* t) {
    if (!surface) {
        t->texture = offscreen;
        t->canvas_texture = offscreen;
        t->canvas_view = offscreen.CreateView();
        return true;
    }
    uint32_t w = 0, h = 0;
    window->client_size(&w, &h);
    const SurfacePlan plan = surface_state.plan(w, h);
    if (plan == SurfacePlan::SkipMinimized) {
        ++stats.surface_minimized_skips;  // the frame is dropped; the surface keeps its configuration
        return false;
    }
    if (plan == SurfacePlan::Configure || !surface_configured) configure_surface(w, h);
    for (int attempt = 0; attempt < 2; ++attempt) {
        wgpu::SurfaceTexture st;
        surface.GetCurrentTexture(&st);
        AcquireStatus as = AcquireStatus::Error;
        switch (st.status) {
            case wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal: as = AcquireStatus::Optimal; break;
            case wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal: as = AcquireStatus::Suboptimal; break;
            case wgpu::SurfaceGetCurrentTextureStatus::Timeout: as = AcquireStatus::Timeout; break;
            case wgpu::SurfaceGetCurrentTextureStatus::Outdated: as = AcquireStatus::Outdated; break;
            case wgpu::SurfaceGetCurrentTextureStatus::Lost: as = AcquireStatus::Lost; break;
            case wgpu::SurfaceGetCurrentTextureStatus::Error: as = AcquireStatus::Error; break;
            default: as = AcquireStatus::Error; break;
        }
        switch (surface_state.on_acquire(as, attempt)) {
            case AcquireNext::Use:
                t->texture = st.texture;
                t->canvas_texture = st.texture;
                t->canvas_view = st.texture.CreateView();
                return true;
            case AcquireNext::Reconfigure:
                ++stats.surface_acquire_retries;
                window->client_size(&w, &h);  // the size may have changed since the plan
                if (w == 0 || h == 0) {
                    ++stats.surface_minimized_skips;
                    return false;
                }
                configure_surface(w, h);
                break;
            case AcquireNext::Drop:
            case AcquireNext::Fatal:
                return false;
        }
    }
    return false;
}

// A swapchain color attachment. A 'load' of the canvas before anything was drawn this frame
// reads transparent black (a fresh canvas texture), so it becomes a clear to 0 here.
wgpu::RenderPassColorAttachment NativeExecutor::Impl::swapchain_attachment(FrameTarget& t, LoadOp load, StoreOp store,
                                                         const ClearValue& clear) {
    wgpu::RenderPassColorAttachment a{};
    a.view = t.view;
    if (load == LoadOp::Clear) {
        a.loadOp = wgpu::LoadOp::Clear;
        a.clearValue = {clear.r, clear.g, clear.b, clear.a};
    } else if (!t.written) {
        a.loadOp = wgpu::LoadOp::Clear;
        a.clearValue = {0, 0, 0, 0};
    } else {
        a.loadOp = wgpu::LoadOp::Load;
    }
    a.storeOp = store == StoreOp::Discard ? wgpu::StoreOp::Discard : wgpu::StoreOp::Store;
    t.written = true;
    return a;
}

void NativeExecutor::Impl::record_readback_copy(wgpu::CommandEncoder& enc, const ReadbackRequest& req) {
    Impl_ReadbackEntry entry;
    entry.req = req;
    wgpu::BufferDescriptor sd{};
    sd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    if (req.kind == ReadbackRequest::Kind::Buffer) {
        auto it = buffers.find(req.id);
        ReadbackLayout l = readback_staging_layout(req);
        if (it != buffers.end() && l.valid) {
            const uint64_t src_size = it->second.size;
            if (l.copy_offset + l.staging_size > src_size)
                l.staging_size = (src_size > l.copy_offset ? src_size - l.copy_offset : 0) & ~uint64_t{3};
            if (l.staging_size > 0 && l.skip + req.size <= l.staging_size) {
                sd.size = l.staging_size;
                entry.staging = device.CreateBuffer(&sd);
                enc.CopyBufferToBuffer(it->second.buffer, l.copy_offset, entry.staging, 0, l.staging_size);
                entry.layout = l;
            }
        }
    } else {
        auto it = textures.find(req.id);
        if (it != textures.end()) {
            TextureEntry& t = it->second;
            const ReadbackLayout l = readback_staging_layout(req, readback_block_height(t.geom.format, false));
            if (l.valid && l.row_bytes > 0 && static_cast<uint64_t>(l.row_bytes) <= req.bytes_per_row &&
                l.staging_row <= 0xffffffffull) {
                sd.size = l.staging_size;
                entry.staging = device.CreateBuffer(&sd);
                wgpu::TexelCopyTextureInfo src{};
                src.texture = t.texture;
                src.mipLevel = req.mip_level;
                src.origin = {req.origin_x, req.origin_y, req.origin_z};
                wgpu::TexelCopyBufferInfo dst{};
                dst.buffer = entry.staging;
                dst.layout.bytesPerRow = static_cast<uint32_t>(l.staging_row);
                dst.layout.rowsPerImage = static_cast<uint32_t>(l.staging_rows_per_image);
                const wgpu::Extent3D extent{req.width, req.height, std::max<uint32_t>(1, req.depth_or_layers)};
                enc.CopyTextureToBuffer(&src, &dst, &extent);
                entry.layout = l;
            }
        }
    }
    recorded_readbacks.push_back(std::move(entry));
}

void NativeExecutor::Impl::finish_readback(const Impl_ReadbackEntry& e, const uint8_t* mapped, size_t len) {
    if (deliver_readback(guest_mem, e.req, e.layout, mapped, len)) {
        ++stats.readbacks_delivered;
        stats.readback_bytes += e.req.size;
    } else {
        ++stats.readbacks_failed;
    }
}

// After the submit: map every staging buffer, then deliver (or fail) each read-back.
void NativeExecutor::Impl::start_recorded_readbacks(bool submitted) {
    std::vector<Impl_ReadbackEntry> entries = std::move(recorded_readbacks);
    recorded_readbacks.clear();
    for (Impl_ReadbackEntry& e : entries) {
        if (!submitted || !e.staging) {
            finish_readback(e, nullptr, 0);
            if (e.staging) e.staging.Destroy();
            continue;
        }
        struct Pending {
            Impl* self;
            Impl_ReadbackEntry entry;
        };
        auto* pend = new Pending{this, std::move(e)};
        ++pending_maps;
        const uint64_t size = pend->entry.staging.GetSize();
        pend->entry.staging.MapAsync(
            wgpu::MapMode::Read, 0, static_cast<size_t>(size), wgpu::CallbackMode::AllowProcessEvents,
            [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
                Impl& s = *pd->self;
                wgpu::Buffer& staging = pd->entry.staging;
                if (st == wgpu::MapAsyncStatus::Success) {
                    const size_t n = static_cast<size_t>(staging.GetSize());
                    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, n));
                    s.finish_readback(pd->entry, mapped, mapped ? n : 0);
                    staging.Unmap();
                } else {
                    s.finish_readback(pd->entry, nullptr, 0);
                }
                staging.Destroy();
                --s.pending_maps;
                delete pd;
            },
            pend);
    }
}

// A frame that cannot be presented is dropped (the worker's `_resetFrameState`); its read-backs
// complete as failed so the producer's fence hold is released.
void NativeExecutor::Impl::fail_dropped_readbacks() {
    for (const PassCmd& c : pass_cmds) {
        if (const auto* rb = std::get_if<ReadbackCmd>(&c)) {
            Impl_ReadbackEntry e;
            e.req = rb->req;
            finish_readback(e, nullptr, 0);
        }
    }
}

// _flushReadbacksNow: submits everything recorded up to the last read-back (no present, no frame
// accounting) so the maps can start while the title waits on the fence that guards the read-back.
// The commands after it stay queued for the frame.
void NativeExecutor::Impl::flush_readbacks_now() {
    readback_flush_wanted = false;
    if (lost) return;
    size_t last = pass_cmds.size();
    for (size_t i = pass_cmds.size(); i-- > 0;) {
        if (std::get_if<ReadbackCmd>(&pass_cmds[i])) {
            last = i;
            break;
        }
    }
    if (last == pass_cmds.size()) return;
    const uint64_t ta = now_ns();
    if (!acquire_target()) {  // `_notePresentSubmitFailure`: the commands stay queued
        start_recorded_readbacks(false);
        return;
    }
    const uint64_t tb = now_ns();
    stats.ns_flush_acquire += tb - ta;
    std::vector<PassCmd>& head = flush_head;
    head.clear();
    if (last + 1 == pass_cmds.size()) {
        head.swap(pass_cmds);  // O(1): avoids AddRef/Release moves of every Dawn handle when readback is last
    } else {
        const auto split = pass_cmds.begin() + static_cast<std::ptrdiff_t>(last + 1);
        head.insert(head.end(), std::make_move_iterator(pass_cmds.begin()), std::make_move_iterator(split));
        pass_cmds.erase(pass_cmds.begin(), split);  // the tail stays queued, in place
    }
    Encoder e{*this, *frame_target, device.CreateCommandEncoder()};
    {
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::PendingClear);
        encode_pending_clears(e.enc);
    }
    e.render_pass_opened = true;  // readbackOnly: the canvas already holds this frame's work
    e.cmds = &head;
    for (size_t i = 0; i < head.size(); ++i) {
        e.idx = i;
        run_cmd(e, head[i]);
    }
    e.end_active();
    probe_resolve(e);
    occ_fold(e, true);
    timer_resolve(e);
    const uint64_t tc = now_ns();
    e.submit();
    probe_collect();
    inputs_collect();
    const uint64_t td = now_ns();
    timer_collect(e);
    start_recorded_readbacks(true);
    maybe_trim_alias_scratch_midframe();
    const uint64_t te = now_ns();
    stats.ns_flush_encode += tc - tb;
    stats.ns_flush_submit += td - tc;
    stats.ns_flush_collect += te - td;
    ++stats.early_readback_flushes;
    early_flushed = true;
    head.clear();
}

void NativeExecutor::Impl::present() {
    const uint64_t ta = now_ns();
    const bool recovery_drop = drop_next_present;  // the frame under construction when the device was lost
    drop_next_present = false;
    const bool have_target = !lost && !recovery_drop && acquire_target();
    stats.ns_present_acquire += now_ns() - ta;
    if (!have_target) {
        ++stats.present_failures;
        if (recovery_drop) ++stats.recovery_frames_dropped;
        fail_dropped_readbacks();
        reset_frame_state();
        purge_retired();
        frame_target.reset();
        early_flushed = false;
        return;
    }
    const uint64_t tp0 = now_ns();
    FrameTarget& target = *frame_target;
    Encoder e{*this, target, device.CreateCommandEncoder()};
    {
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::PendingClear);
        encode_pending_clears(e.enc);
    }
    e.render_pass_opened = early_flushed;  // `ps.renderPassOpened = readbackOnly || earlyFlushedThisFrame`
    e.cmds = &pass_cmds;
    for (size_t i = 0; i < pass_cmds.size(); ++i) {
        e.idx = i;
        run_cmd(e, pass_cmds[i]);
    }
    e.end_active();
    probe_resolve(e);
    occ_fold(e, true);
    if (!e.render_pass_opened) {
        // The v1 clearing swapchain pass (_ensurePresentRenderPass with renderPassOpened false).
        wgpu::RenderPassColorAttachment a = swapchain_attachment(target, LoadOp::Clear, StoreOp::Store, clear_color);
        wgpu::RenderPassDescriptor rp{};
        rp.colorAttachmentCount = 1;
        rp.colorAttachments = &a;
        wgpu::PassTimestampWrites tw{};
        if (timer_pass(e, d3d12_guest::GpuPassKind::Render, 0, &tw)) rp.timestampWrites = &tw;
        e.enc.BeginRenderPass(&rp).End();
    }
    wgpu::Buffer digest_buf;
    uint32_t digest_padded_row = 0, digest_w = 0, digest_h = 0;
    wgpu::TextureFormat digest_format = stream_format;
    if (!options.frame_digest_path.empty() && target.texture && format_bytes(digest_format) == 4) {
        digest_w = target.blit ? stream_w : swap_width;
        digest_h = target.blit ? stream_h : swap_height;
        digest_padded_row = (digest_w * 4 + 255u) & ~255u;
        wgpu::BufferDescriptor bd{};
        bd.size = uint64_t{digest_padded_row} * digest_h;
        bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
        digest_buf = device.CreateBuffer(&bd);
        wgpu::TexelCopyTextureInfo src{};
        src.texture = target.texture;
        wgpu::TexelCopyBufferInfo dst{};
        dst.buffer = digest_buf;
        dst.layout.bytesPerRow = digest_padded_row;
        dst.layout.rowsPerImage = digest_h;
        wgpu::Extent3D extent{digest_w, digest_h, 1};
        e.enc.CopyTextureToBuffer(&src, &dst, &extent);
    }
    const bool shown = show_spec.has_value() && encode_show_target(e.enc, target.canvas_view);
    if (target.blit && !shown) {
        HelperCopyScope timed(*this, e, d3d12_guest::GpuHelper::Present);
        encode_blit(e.enc, target.canvas_view);
    }
    // Direct present: the swapchain image is gone after Present, so keep a snapshot (about once a second, not
    // per frame) that the stop banner can be redrawn over if the guest stops (overlay_snapshot_due).
    bool snapped = false;
    if (!target.blit && surface && target.canvas_texture && overlay_snapshot_due(now_ns(), ov_snapshot_ns)) {
        ensure_intermediate();
        wgpu::TexelCopyTextureInfo cs{}, cd{};
        cs.texture = target.canvas_texture;
        cd.texture = intermediate;
        const wgpu::Extent3D ce{stream_w, stream_h, 1};
        e.enc.CopyTextureToTexture(&cs, &cd, &ce);
        ov_snapshot_ns = now_ns();
        snapped = true;
    }
    wgpu::Buffer probe_buf;
    uint32_t probe_row = 0, probe_w = 0, probe_h = 0;
    PresentRect probe_rect;
    if (probe_pending && surface && target.canvas_texture) {
        probe_pending = false;
        if (format_bytes(swap_format) == 4) {
            probe_w = swap_width;
            probe_h = swap_height;
            probe_row = (probe_w * 4 + 255u) & ~255u;
            probe_rect = target.blit ? window->present_rect(stream_w, stream_h)
                                     : PresentRect{0, 0, probe_w, probe_h};
            wgpu::BufferDescriptor bd{};
            bd.size = uint64_t{probe_row} * probe_h;
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            probe_buf = device.CreateBuffer(&bd);
            wgpu::TexelCopyTextureInfo src{};
            src.texture = target.canvas_texture;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = probe_buf;
            dst.layout.bytesPerRow = probe_row;
            dst.layout.rowsPerImage = probe_h;
            wgpu::Extent3D extent{probe_w, probe_h, 1};
            e.enc.CopyTextureToBuffer(&src, &dst, &extent);
        }
    }
    wgpu::Buffer shot_buf;
    uint32_t shot_row = 0, shot_w = 0, shot_h = 0;
    ShotFormat shot_fmt = ShotFormat::Unsupported;
    if (shot_wanted() && target.texture) {
        shot_fmt = shot_format_of(stream_format);
        shot_w = target.blit ? stream_w : swap_width;
        shot_h = target.blit ? stream_h : swap_height;
        if (shot_fmt == ShotFormat::Unsupported || shot_w == 0 || shot_h == 0) {
            ++shot_failed;
            std::fprintf(stderr, "[native_exec] screenshot: stream format not supported\n");
        } else {
            shot_row = (shot_w * static_cast<uint32_t>(shot_format_bytes(shot_fmt)) + 255u) & ~255u;
            wgpu::BufferDescriptor bd{};
            bd.size = uint64_t{shot_row} * shot_h;
            bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
            shot_buf = device.CreateBuffer(&bd);
            wgpu::TexelCopyTextureInfo src{};
            src.texture = target.texture;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = shot_buf;
            dst.layout.bytesPerRow = shot_row;
            dst.layout.rowsPerImage = shot_h;
            wgpu::Extent3D extent{shot_w, shot_h, 1};
            e.enc.CopyTextureToBuffer(&src, &dst, &extent);
        }
    }
    std::shared_ptr<DumpFrame> dump = dump_wanted_now() ? encode_target_dump(e.enc) : nullptr;
    if (overlay_on || !ov_banner.empty()) encode_overlay(e.enc, target.canvas_view);  // after every copy of the guest's frame
    timer_resolve(e);
    const uint64_t tp1 = now_ns();
    stats.ns_present_encode += tp1 - tp0;
    e.submit();
    trim_alias_scratch();
    probe_collect();
    inputs_collect();
    timer_collect(e);
    start_recorded_readbacks(true);
    if (shot_buf) shot_collect(shot_buf, shot_row, shot_w, shot_h, shot_fmt);
    if (dump) dump_collect(dump);
    if (digest_buf) write_frame_digest(digest_buf, digest_padded_row, digest_w, digest_h, digest_format);
    if (probe_buf) run_probe(probe_buf, probe_row, probe_w, probe_h, probe_rect, target.blit);
    const uint64_t frame_draws = stats.draws >= scene_frame_draws_start ? stats.draws - scene_frame_draws_start : 0;
    if (!scene_entered && frame_draws >= kSceneEntryDrawThreshold) scene_entered = true;
    if (scene_entered) ++scene_frames_seen;
    scene_frame_draws_start = stats.draws;
    ++frame_count;
    ++stats.frames_submitted;
    {
        const uint64_t pn = now_ns();
        if (ov_last_present_ns) ov_hist.push(static_cast<double>(pn - ov_last_present_ns) / 1e6, static_cast<uint32_t>(stats.draws - ov_last_draws));
        ov_last_present_ns = pn;
        ov_last_draws = stats.draws;
        if (target.blit || snapped) have_last_frame = true;
    }
    const uint64_t tp2 = now_ns();
    stats.ns_present_submit += tp2 - tp1;
    if (surface) surface.Present();
    if (debug_hang_frame && stats.frames_submitted == debug_hang_frame) debug_hang_gpu();
    if (options.window) apply_frame_cap();
    stats.ns_present_swap += now_ns() - tp2;
    frame_target.reset();
    early_flushed = false;
    reset_frame_state();
    enforce_bind_group_budget();
    evict_cold_shader_modules();
    purge_retired();
    maybe_trim_dawn_slack(false);
}

ShotFormat NativeExecutor::Impl::shot_format_of(wgpu::TextureFormat f) {
    switch (f) {
        case wgpu::TextureFormat::RGBA8Unorm:
        case wgpu::TextureFormat::RGBA8UnormSrgb: return ShotFormat::Rgba8;
        case wgpu::TextureFormat::BGRA8Unorm:
        case wgpu::TextureFormat::BGRA8UnormSrgb: return ShotFormat::Bgra8;
        case wgpu::TextureFormat::RGB10A2Unorm: return ShotFormat::Rgb10a2;
        case wgpu::TextureFormat::RGBA16Float: return ShotFormat::Rgba16Float;
        default: return ShotFormat::Unsupported;
    }
}

// True when the frame being presented (index frame_count) is to be captured: F12 pressed since the
// last present, or a --screenshot-at index. Consumes the request.
bool NativeExecutor::Impl::shot_wanted() {
    bool want = window && window->take_screenshot_request();
    while (shot_next < options.screenshot_at.size() && (options.screenshot_at[shot_next] & kSceneFrameBit) == 0 &&
           options.screenshot_at[shot_next] <= frame_count) {
        if (options.screenshot_at[shot_next] == frame_count) want = true;
        ++shot_next;
    }
    const uint64_t frame_draws = stats.draws >= scene_frame_draws_start ? stats.draws - scene_frame_draws_start : 0;
    if (scene_entered || frame_draws >= kSceneEntryDrawThreshold) {
        const uint64_t cur_scene_key = kSceneFrameBit | (scene_frames_seen + 1u);
        if (std::binary_search(options.screenshot_at.begin(), options.screenshot_at.end(), cur_scene_key)) {
            want = true;
        }
    }
    return want;
}

// After queue.Submit(): maps the buffer; ProcessEvents delivers it once the GPU is done.
void NativeExecutor::Impl::shot_collect(wgpu::Buffer buf, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt) {
    struct Pending {
        Impl* self;
        wgpu::Buffer buf;
        uint32_t row, w, h;
        ShotFormat fmt;
    };
    auto* pend = new Pending{this, buf, row, w, h, fmt};
    ++pending_maps;
    const size_t size = static_cast<size_t>(uint64_t{row} * h);
    buf.MapAsync(
        wgpu::MapMode::Read, 0, size, wgpu::CallbackMode::AllowProcessEvents,
        [](wgpu::MapAsyncStatus st, wgpu::StringView, Pending* pd) {
            Impl& s = *pd->self;
            if (st == wgpu::MapAsyncStatus::Success) {
                const size_t sz = static_cast<size_t>(uint64_t{pd->row} * pd->h);
                const auto* mapped = static_cast<const uint8_t*>(pd->buf.GetConstMappedRange(0, sz));
                std::vector<uint8_t> copy(mapped, mapped + sz);
                pd->buf.Unmap();
                s.shot_spawn(std::move(copy), pd->row, pd->w, pd->h, pd->fmt);
            } else {
                ++s.shot_failed;
                std::fprintf(stderr, "[native_exec] screenshot: read-back map failed\n");
            }
            --s.pending_maps;
            delete pd;
        },
        pend);
}

void NativeExecutor::Impl::shot_spawn(std::vector<uint8_t> data, uint32_t row, uint32_t w, uint32_t h, ShotFormat fmt) {
    const std::filesystem::path dir = shot_dir;
    const std::string stamp = screenshot_timestamp(std::chrono::system_clock::now());
    std::lock_guard<std::mutex> lock(shot_mu);
    shot_threads.emplace_back([this, dir, stamp, d = std::move(data), row, w, h, fmt]() {
        std::vector<uint8_t> rgb = shot_to_rgb8(d.data(), row, w, h, fmt);
        const std::vector<uint8_t> png = png_encode_rgb(rgb.data(), w, h);
        std::error_code ec;
        if (!dir.empty()) std::filesystem::create_directories(dir, ec);
        std::string path;
        bool ok = !png.empty() && !dir.empty();
        if (ok) {
            std::lock_guard<std::mutex> l(shot_mu);  // one writer at a time picks a free file name
            const std::filesystem::path p = screenshot_unique_path(dir, stamp);
            std::ofstream f(p, std::ios::binary);
            f.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
            f.flush();
            ok = static_cast<bool>(f);
            if (ok) {
                shot_last_path = p.string();
                path = shot_last_path;
            }
        }
        if (ok) {
            ++shot_saved;
            shot_done = true;
            std::fprintf(stderr, "[native_exec] screenshot saved: %s (%ux%u)\n", path.c_str(), w, h);
        } else {
            ++shot_failed;
            std::fprintf(stderr, "[native_exec] screenshot: could not write into '%s'\n", dir.string().c_str());
        }
    });
}

void NativeExecutor::Impl::shot_join() {
    std::vector<std::thread> t;
    {
        std::lock_guard<std::mutex> lock(shot_mu);
        t.swap(shot_threads);
    }
    for (auto& th : t) th.join();
}

// Pump thread: shows "saved" in the title for a moment after a screenshot, then restores it.
void NativeExecutor::Impl::shot_title_tick() {
    if (!window) return;
    if (shot_done.exchange(false)) {
        shot_title_until_ns = now_ns() + 2500000000ull;
        window->set_title(window_title());
    } else if (shot_title_until_ns && now_ns() >= shot_title_until_ns) {
        shot_title_until_ns = 0;
        window->set_title(window_title());
    }
}

// --window-script `probe`: the presented canvas (after the blit) is read back and the letterbox bars
// must be black with a lit picture inside the present rect.
void NativeExecutor::Impl::run_probe(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, const PresentRect& r, bool blitted) {
    std::string err;
    const uint64_t size = uint64_t{padded_row} * h;
    ++stats.probes;
    if (!map_read(buf, size, &err)) {
        ++stats.probes_failed;
        std::fprintf(stderr, "[native_exec] window probe: %s\n", err.c_str());
        return;
    }
    const auto* mapped = static_cast<const uint8_t*>(buf.GetConstMappedRange(0, static_cast<size_t>(size)));
    const LetterboxProbe p = probe_letterbox(mapped, padded_row, w, h, r);
    buf.Unmap();
    if (!p.ok()) ++stats.probes_failed;
    std::fprintf(stderr,
                 "[native_exec] window probe %s: canvas %ux%u stream %ux%u blit=%d rect %d,%d %ux%u bars %llu nonblack %llu "
                 "inner %llu nonblack %llu\n",
                 p.ok() ? (p.blank() ? "OK(blank picture)" : "OK") : "FAIL", w, h, stream_w, stream_h, blitted ? 1 : 0, r.x, r.y, r.w, r.h,
                 static_cast<unsigned long long>(p.bar_pixels), static_cast<unsigned long long>(p.bar_nonblack),
                 static_cast<unsigned long long>(p.inner_pixels), static_cast<unsigned long long>(p.inner_nonblack));
}

// Drives the --window-script from poll(): actions come due relative to the first presented frame.
void NativeExecutor::Impl::run_window_script() {
    if (script.finished() || !window) return;
    if (frame_count == 0) return;
    if (!script_start_ns) script_start_ns = now_ns();
    const uint64_t elapsed_ms = (now_ns() - script_start_ns) / 1000000;
    WindowAction a;
    while (script.pop_due(elapsed_ms, &a)) {
        if (a.kind == WindowActionKind::Probe) {
            probe_pending = true;
            continue;
        }
        const bool ok = window->apply_action(a);
        ++stats.window_actions;
        std::fprintf(stderr, "[native_exec] window script @%llu ms: action %d %ux%u -> %s\n",
                     static_cast<unsigned long long>(elapsed_ms), static_cast<int>(a.kind), a.w, a.h,
                     ok ? "ok" : "failed");
    }
}

// frame_digest_path: the replay digest of the frame just submitted (see ExecutorOptions).
void NativeExecutor::Impl::write_frame_digest(wgpu::Buffer& buf, uint32_t padded_row, uint32_t w, uint32_t h, wgpu::TextureFormat f) {
    std::string err;
    const uint64_t size = uint64_t{padded_row} * h;
    if (!map_read(buf, size, &err)) {
        std::fprintf(stderr, "[native_exec] frame %llu digest: %s\n", static_cast<unsigned long long>(frame_count),
                     err.c_str());
        return;
    }
    const auto* mapped = static_cast<const uint8_t*>(buf.GetConstMappedRange(0, static_cast<size_t>(size)));
    std::vector<uint8_t> px(size_t{w} * 4 * h);
    for (uint32_t y = 0; y < h; ++y) std::memcpy(px.data() + size_t{w} * 4 * y, mapped + size_t{padded_row} * y, size_t{w} * 4);
    buf.Unmap();
    if (!digest_out.is_open()) digest_out.open(options.frame_digest_path, std::ios::binary | std::ios::app);
    digest_out << "digest frame " << frame_count << ": " << replay_digest(px.data(), w, h) << " " << w << "x" << h
               << " " << format_name(f) << "\n";
    digest_out.flush();
}

bool NativeExecutor::Impl::map_read(wgpu::Buffer& staging, uint64_t size, std::string* error) {
    struct MapResult {
        bool ok = false;
        std::string message;
    } mr;
    instance.WaitAny(staging.MapAsync(
                         wgpu::MapMode::Read, 0, static_cast<size_t>(size), wgpu::CallbackMode::WaitAnyOnly,
                         [](wgpu::MapAsyncStatus s, wgpu::StringView msg, MapResult* out) {
                             out->ok = s == wgpu::MapAsyncStatus::Success;
                             if (!out->ok) out->message = to_string(msg);
                         },
                         &mr),
                     kWaitForever);
    if (!mr.ok && error) *error = "MapAsync failed: " + mr.message;
    return mr.ok;
}

bool NativeExecutor::read_last_frame(FrameImage* out, std::string* error) {
    Impl& s = *impl_;
    if (!s.offscreen) {
        if (error) *error = "read_last_frame: only the headless swapchain can be read back";
        return false;
    }
    const uint32_t bpp = format_bytes(s.swap_format);
    const uint32_t row = s.swap_width * bpp;
    const uint32_t padded_row = (row + 255u) & ~255u;
    const uint64_t size = uint64_t{padded_row} * s.swap_height;
    wgpu::BufferDescriptor bd{};
    bd.size = size;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            wgpu::TexelCopyTextureInfo src{};
            src.texture = s.offscreen;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = staging;
            dst.layout.bytesPerRow = padded_row;
            dst.layout.rowsPerImage = s.swap_height;
            wgpu::Extent3D extent{s.swap_width, s.swap_height, 1};
            enc.CopyTextureToBuffer(&src, &dst, &extent);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, size, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(size)));
    out->width = s.swap_width;
    out->height = s.swap_height;
    out->format = format_name(s.swap_format);
    out->bytes_per_pixel = bpp;
    out->pixels.resize(size_t{row} * s.swap_height);
    for (uint32_t y = 0; y < s.swap_height; ++y) {
        std::memcpy(out->pixels.data() + size_t{row} * y, mapped + size_t{padded_row} * y, row);
    }
    staging.Unmap();
    return true;
}

bool NativeExecutor::read_texture(uint32_t id, uint32_t mip, std::vector<uint8_t>* out, uint32_t* width,
                                  uint32_t* height, std::string* error) {
    Impl& s = *impl_;
    auto it = s.textures.find(id);
    if (it == s.textures.end()) {
        if (error) *error = "read_texture: unknown texture " + std::to_string(id);
        return false;
    }
    const TextureEntry& t = it->second;
    const FormatInfo& fi = format_info(t.geom.format);
    if (fi.compressed || t.geom.dimension == 2) {
        if (error) *error = "read_texture: uncompressed 2D textures only";
        return false;
    }
    const uint32_t w = mip_dimension(t.geom.width, mip), h = mip_dimension(t.geom.height, mip);
    const uint32_t row = w * fi.bytes, padded = (row + 255u) & ~255u;
    const uint64_t size = uint64_t{padded} * h;
    wgpu::BufferDescriptor bd{};
    bd.size = size;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            wgpu::TexelCopyTextureInfo src{};
            src.texture = t.texture;
            src.mipLevel = mip;
            wgpu::TexelCopyBufferInfo dst{};
            dst.buffer = staging;
            dst.layout.bytesPerRow = padded;
            dst.layout.rowsPerImage = h;
            wgpu::Extent3D extent{w, h, 1};
            enc.CopyTextureToBuffer(&src, &dst, &extent);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, size, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(size)));
    out->resize(size_t{row} * h);
    for (uint32_t y = 0; y < h; ++y) std::memcpy(out->data() + size_t{row} * y, mapped + size_t{padded} * y, row);
    staging.Unmap();
    if (width) *width = w;
    if (height) *height = h;
    return true;
}

bool NativeExecutor::read_buffer(uint32_t id, uint64_t offset, uint64_t size, std::vector<uint8_t>* out,
                                 std::string* error) {
    Impl& s = *impl_;
    auto it = s.buffers.find(id);
    if (it == s.buffers.end()) {
        if (error) *error = "read_buffer: unknown buffer " + std::to_string(id);
        return false;
    }
    const uint64_t copy = (size + 3) & ~uint64_t{3};
    wgpu::BufferDescriptor bd{};
    bd.size = copy;
    bd.usage = wgpu::BufferUsage::MapRead | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer staging = s.device.CreateBuffer(&bd);
    const bool ok = s.validated(
        [&] {
            wgpu::CommandEncoder enc = s.device.CreateCommandEncoder();
            enc.CopyBufferToBuffer(it->second.buffer, offset, staging, 0, copy);
            wgpu::CommandBuffer cb = enc.Finish();
            s.queue.Submit(1, &cb);
            s.pending_queue_write_bytes = 0;
        },
        error);
    if (!ok || !s.map_read(staging, copy, error)) return false;
    const auto* mapped = static_cast<const uint8_t*>(staging.GetConstMappedRange(0, static_cast<size_t>(copy)));
    out->assign(mapped, mapped + size);
    staging.Unmap();
    return true;
}

// spill_isolate (#3380): the dispatches of spill-heavy compute pipelines get compute passes and, with Submit,
// command lists of their own: the work before a run of them is ended and submitted (spill_isolate_before),
// and so is the run right after its last dispatch (spill_isolate_after).
void NativeExecutor::Impl::spill_isolate_split(Encoder& e) {
    e.splitting_compute = true;
    e.end_segment();
    e.splitting_compute = false;
    if (spill_isolate == SpillIsolate::Submit) e.submit_now();
    e.resume_compute(true, e.cpass_key);
    e.spill_fresh = true;
}

static bool spill_heavy_bound(const std::unordered_map<uint32_t, ComputePipelineEntry>& pipes,
                              const std::optional<uint32_t>& id) {
    if (!id) return false;
    auto it = pipes.find(*id);
    return it != pipes.end() && it->second.spill_heavy;
}

bool NativeExecutor::Impl::spill_next_heavy(const Encoder& e) const {
    if (!e.cmds) return false;
    std::optional<uint32_t> pipe = e.active_compute;
    const std::vector<PassCmd>& cmds = *e.cmds;
    const size_t end = std::min(cmds.size(), e.idx + 65);
    for (size_t i = e.idx + 1; i < end; ++i) {
        const PassCmd& c = cmds[i];
        if (const auto* sc = std::get_if<SetComputePipelineCmd>(&c)) pipe = sc->id;
        else if (std::holds_alternative<DispatchCmd>(c)) return spill_heavy_bound(compute_pipelines, pipe);
        else if (const auto* in = std::get_if<IndirectCmd>(&c))
            return in->kind == 2 && spill_heavy_bound(compute_pipelines, pipe);
        else if (!std::holds_alternative<SetBindGroup2Cmd>(c) && !std::holds_alternative<SetBindGroup1Cmd>(c))
            return false;
    }
    return false;
}

void NativeExecutor::Impl::spill_isolate_before(Encoder& e) {
    if (spill_isolate == SpillIsolate::Off || !e.cpass) return;
    const bool heavy = spill_heavy_bound(compute_pipelines, e.active_compute);
    if (heavy && !e.spill_fresh && !e.spill_heavy_run) spill_isolate_split(e);
    e.spill_fresh = e.spill_heavy_run = false;
}

void NativeExecutor::Impl::spill_isolate_after(Encoder& e) {
    if (spill_isolate == SpillIsolate::Off || !spill_heavy_bound(compute_pipelines, e.active_compute)) return;
    ++stats.spill_isolated_dispatches;
    if (e.cpass && spill_next_heavy(e)) {
        e.spill_heavy_run = true;
        return;
    }
    if (e.cpass) {
        bool next_compute = false;
        if (e.cmds && e.idx + 1 < e.cmds->size()) {
            const PassCmd& nx = (*e.cmds)[e.idx + 1];
            const auto* in = std::get_if<IndirectCmd>(&nx);
            next_compute = std::holds_alternative<SetComputePipelineCmd>(nx) ||
                           std::holds_alternative<DispatchCmd>(nx) || (in && in->kind == 2) ||
                           std::holds_alternative<SetBindGroup2Cmd>(nx) || std::holds_alternative<SetBindGroup1Cmd>(nx);
        }
        if (next_compute) {
            spill_isolate_split(e);
        } else {
            e.splitting_compute = true;
            e.end_segment();
            e.splitting_compute = false;
            if (spill_isolate == SpillIsolate::Submit) e.submit_now();
            e.keep_kind = 2;
        }
    } else if (spill_isolate == SpillIsolate::Submit && !e.rpass) {
        e.submit_now();
    }
}

void NativeExecutor::Impl::spill_isolate_choose(const AdapterIdentity& a) {
    spill_isolate = a.backend == "d3d12" && a.vendor_id == 0x10de ? SpillIsolate::Submit : SpillIsolate::Off;
    if (const char* v = std::getenv("PG6_SPILL_ISOLATE")) {
        const std::string s = v;
        spill_isolate =
            s == "pass" ? SpillIsolate::Pass : s == "0" || s == "off" ? SpillIsolate::Off : SpillIsolate::Submit;
    }
    if (const char* kb = std::getenv("PG6_SPILL_ISOLATE_KB"))
        spill_heavy_bytes = std::strtoull(kb, nullptr, 10) * 1024u;
    if (spill_isolate != SpillIsolate::Off)
        std::fprintf(stderr, "[native_exec] spill isolate: %s, compute shaders of >= %llu KiB\n",
                     spill_isolate == SpillIsolate::Submit ? "own submit" : "own pass",
                     static_cast<unsigned long long>(spill_heavy_bytes / 1024u));
}

}  // namespace playgta6::gpu::native_exec
