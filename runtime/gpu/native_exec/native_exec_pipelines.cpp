// NativeExecutor::Impl translation unit: native_exec_pipelines.cpp
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

bool prewarm_compile_headroom() noexcept {
    return prewarm_has_compile_headroom(g_gate.inflight(), g_gate.cap(),
                                        g_compile_pending.load(std::memory_order_relaxed));
}

namespace {
// Per-PendingPipe count of WaitAny timeouts in await_pipe() (executor-thread-only; bounded so
// multi-second cold DXC compiles never re-burn 150 ms every frame while still compiling).
std::unordered_map<const PendingPipe*, uint8_t> g_pipe_wait_timeouts;

struct HotDeferredCache {
    bool dirty = true;
    size_t render_count = 0;
    size_t compute_count = 0;
    bool has_hot_sub_giant = false;
    bool has_hot_small = false;
};
std::unordered_map<const NativeExecutor::Impl*, HotDeferredCache> g_hot_deferred_cache;
thread_local bool g_building_hot_deferred = false;

void note_hot_deferred_dirty(const NativeExecutor::Impl* impl) {
    if (g_hot_deferred_cache.size() >= 64) g_hot_deferred_cache.clear();
    g_hot_deferred_cache[impl].dirty = true;
}
}  // namespace

// Synthetic (`hash == 0`) helpers and small/hot shaders (`should_fast_sync_for_state`) compile
// synchronously whenever a huge (`>= 128 KiB`) DXC compile is occupying Dawn's 2-thread worker
// pool so they never stall behind 15-30 s giant compiles in Dawn's FIFO.
static bool should_fast_sync_pipeline(bool synthetic, uint64_t total_bytes, bool hot = false) {
    return should_fast_sync_for_state(synthetic, hot, total_bytes, kHugeShaderBytes,
                                      g_huge_compiles_inflight.load(std::memory_order_relaxed), g_gate.inflight(),
                                      g_gate.cap());
}

bool NativeExecutor::Impl::create_render_pipeline2(const Packet& p) {
    const auto h = read_payload<GpuCreateRenderPipeline2Payload>(p);
    const PlEntry* pl = nullptr;
    if (h.pipeline_layout_id != 0) {
        auto lit = pipeline_layouts.find(h.pipeline_layout_id);
        if (lit == pipeline_layouts.end()) return fail("unknown pipeline layout " + std::to_string(h.pipeline_layout_id));
        pl = &lit->second;
    }
    auto vit = shaders.find(h.vs_module_id);
    if (vit == shaders.end()) return fail("unknown vertex shader module " + std::to_string(h.vs_module_id));
    ShaderRef vs = vit->second, fs;
    if (h.fs_module_id != 0) {
        auto fit = shaders.find(h.fs_module_id);
        if (fit == shaders.end()) return fail("unknown fragment shader module " + std::to_string(h.fs_module_id));
        fs = fit->second;
    }
    deferred_render.erase(h.id);
    const bool vs_pending = use_shader_workers && vs && vs->pending;
    const bool fs_pending = use_shader_workers && fs && fs->pending;
    const bool vs_inflight = use_shader_workers && vs && vs->queued && !vs->ready.load(std::memory_order_acquire);
    const bool fs_inflight = use_shader_workers && fs && fs->queued && !fs->ready.load(std::memory_order_acquire);
    const bool backlog_full =
        (vs_pending || fs_pending) &&
        shader_jobs_inflight.load(std::memory_order_relaxed) >= kMaxShaderWorkerBacklog;
    const auto stage_bytes = [](const ShaderRef& s) -> uint64_t {
        if (!s) return 0;
        return s->worker_code_bytes ? s->worker_code_bytes : s->code.size();
    };
    const bool synthetic = vs && vs->hash == 0 && (!fs || fs->hash == 0);
    const uint64_t total_bytes = stage_bytes(vs) + stage_bytes(fs);
    const bool fast_sync =
        options.async_pipelines && !replaying && should_fast_sync_pipeline(synthetic, total_bytes);
    const bool huge_busy = options.async_pipelines && !replaying && (total_bytes >= kHugeShaderBytes) &&
                           (total_bytes >= kColdDeferHugeBytes ||
                            g_huge_compiles_inflight.load(std::memory_order_relaxed) >= 1u);
    const bool gated = !synthetic && !fast_sync && !vs_inflight && !fs_inflight && (compile_gated() || huge_busy);
    bool vs_away = vs_inflight;
    bool fs_away = fs_inflight;
    if (fast_sync) {
        if (vs_inflight) shader_here_now(vs);
        if (fs_inflight) shader_here_now(fs);
        vs_away = false;
        fs_away = false;
    } else if (!gated && !backlog_full) {
        vs_away = shader_on_worker(vs);
        fs_away = shader_on_worker(fs);
    } else {
        if (!vs_pending && !vs_inflight) shader_on_worker(vs);
        if (!fs_pending && !fs_inflight) shader_on_worker(fs);
    }
    if (!fast_sync && (vs_away || fs_away || gated || backlog_full)) {
        // Built once both shaders are ready and a compile slot is free (pump_deferred / a draw that needs it
        // within budget).
        RenderPipelineEntry e;
        e.pending = std::make_shared<PendingPipe>();
        e.deferred = true;
        e.deferred_id = h.id;
        e.fullscreen = std::min<uint32_t>(h.key.vertex_buffer_count, 8) == 0;
        e.vs_hash = vs->hash;
        e.fs_hash = fs ? fs->hash : 0;
        e.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
        e.auto_meta.gen = ++pipeline_gen_counter;
        e.perf_hash = fs && fs->hash ? fs->hash : vs->hash;
        e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs->hash);
        render_pipelines[h.id] = std::move(e);
        defer_pipeline(deferred_render, h.id, p, pl, std::move(vs), std::move(fs), gated);
        return true;
    }
    if (!build_render_pipeline2(h, pl, *vs, fs.get())) return false;
    keep_rebuild(h.id, h, pl, vs, fs);
    return true;
}

// True when a pipeline created now would start a compile past the gate or async-pipeline cap:
// it waits for a free slot instead (reserving headroom for shader-module workers so they never
// stall on compile_slot_timeouts, #3380).
bool NativeExecutor::Impl::compile_gated(bool want_hot) {
    if (!options.async_pipelines || replaying) return false;
    const uint32_t pipe_cap = effective_async_pipeline_cap(g_gate.cap(), active_shader_workers(), want_hot);
    if (!g_gate.full() && !(pipe_cap && async_pipes_inflight_count() >= pipe_cap)) return false;
    ++stats.compile_gated;
    return true;
}

void NativeExecutor::Impl::defer_pipeline(std::unordered_map<uint32_t, DeferredPipe>& m, uint32_t id, const Packet& p, const PlEntry* pl,
                        ShaderRef a, ShaderRef b, bool gated) {
    DeferredPipe d;
    d.opcode = p.opcode;
    d.payload.assign(p.payload, p.payload + p.payload_bytes);
    if (pl) d.layout = *pl;
    d.a = std::move(a);
    d.b = std::move(b);
    d.replay = replaying;
    d.gated = gated;
    if ((d.a && d.a->pending) || (d.b && d.b->pending)) deferred_has_pending_shaders = true;
    deferred_pump_dirty = true;
    note_hot_deferred_dirty(this);
    m[id] = std::move(d);
    ++stats.pipelines_deferred;
    stats.pipelines_deferred_max = std::max<uint64_t>(stats.pipelines_deferred_max, deferred_render.size() + deferred_compute.size());
}

// `ov` (variant build): the pass's attachment state overrides the key's target formats, depth format and
// sample count; the result goes to *out instead of the pipeline table.
bool NativeExecutor::Impl::build_render_pipeline2(const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderEntry& vs,
                                const ShaderEntry* fs, const PassFormats* ov, RenderPipelineEntry* out) {
    const GpuRenderPipelineKey& key = h.key;
    wgpu::PipelineLayout layout;
    bool auto_layout = pl == nullptr;
    bool group0_has_entries = false;
    const std::optional<std::vector<Group0LayoutEntry>>* group0_entries = nullptr;
    if (!auto_layout) {
        layout = pl->layout;
        group0_has_entries = pl->group0_has_entries;
        group0_entries = &pl->group0_entries;
    } else if (!ov) {
        ++stats.auto_layout_pipelines;
    }
    ensure_shader(vs);

    // decodeRenderPipelineKey + validateVertexBufferLayouts
    const uint32_t key_target_count = std::min<uint32_t>(key.color_target_count, 8);
    uint8_t tcode[kGpuMaxColorAttachments] = {};
    uint32_t target_count = key_target_count;
    for (uint32_t i = 0; i < key_target_count; ++i) tcode[i] = key.color_targets[i].format;
    if (ov) {
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
            if (ov->color_known >> i & 1u) tcode[i] = ov->color[i];
        for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
            if (tcode[i] != 0) target_count = std::max<uint32_t>(target_count, i + 1);
    }
    const uint32_t buffer_count = std::min<uint32_t>(key.vertex_buffer_count, 8);
    const uint32_t attr_count = std::min<uint32_t>(key.vertex_attribute_count, 16);
    std::vector<wgpu::VertexAttribute> attrs[8];
    bool used_location[16] = {};
    uint32_t attached = 0;
    for (uint32_t i = 0; i < attr_count; ++i) {
        const GpuVertexAttributeKey& a = key.vertex_attributes[i];
        if (a.buffer_index >= buffer_count) continue;
        if (key.vertex_buffers[a.buffer_index].step_mode == 0) continue;
        uint32_t bytes = 0;
        wgpu::VertexAttribute va{};
        va.format = wgpu_vertex_format(a.format, &bytes);
        if (!bytes) return fail("render pipeline vertex layout invalid: bad vertex format");
        if (a.shader_location >= 16) return fail("render pipeline vertex layout invalid: shaderLocation");
        if (used_location[a.shader_location])
            return fail("render pipeline vertex layout invalid: duplicate shaderLocation");
        used_location[a.shader_location] = true;
        const uint32_t stride = key.vertex_buffers[a.buffer_index].array_stride;
        if (stride > 0 && a.offset + bytes > stride)
            return fail("render pipeline vertex layout invalid: attribute exceeds arrayStride");
        va.offset = a.offset;
        va.shaderLocation = a.shader_location;
        attrs[a.buffer_index].push_back(va);
        ++attached;
    }
    std::vector<wgpu::VertexBufferLayout> vbs(buffer_count);
    for (uint32_t i = 0; i < buffer_count; ++i) {
        const GpuVertexBufferKey& b = key.vertex_buffers[i];
        if (b.step_mode == 0) continue;  // null slot
        if (b.step_mode > 2) return fail("render pipeline vertex layout invalid: stepMode");
        if (b.array_stride % 4 != 0) return fail("render pipeline vertex layout invalid: arrayStride");
        vbs[i].stepMode = b.step_mode == 1 ? wgpu::VertexStepMode::Vertex : wgpu::VertexStepMode::Instance;
        vbs[i].arrayStride = b.array_stride;
        vbs[i].attributeCount = attrs[i].size();
        vbs[i].attributes = attrs[i].data();
    }
    if (attached != attr_count) return fail("render pipeline vertex layout dropped attributes");

    std::vector<wgpu::ColorTargetState> targets(target_count);
    std::vector<wgpu::BlendState> blends(target_count);
    for (uint32_t i = 0; i < target_count; ++i) {
        const GpuColorTargetKey& t = key.color_targets[i];
        if (tcode[i] == 0) continue;  // null target
        if (!format_valid(tcode[i])) return fail("render pipeline target: invalid texture format");
        targets[i].format = wgpu_format(tcode[i]);
        targets[i].writeMask =
            static_cast<wgpu::ColorWriteMask>((i < key_target_count && t.format != 0 ? t.write_mask : 0x0f) & 0x0f);
    }

    wgpu::RenderPipelineDescriptor rd{};
    wgpu::FragmentState fragment{};
    ResolvedFragmentStage fs_resolved;
    if (fs) {
        ensure_shader(*fs);
        const bool fs_has_blend_src1 = fs->code.find("blend_src(1)") != std::string::npos;
        const bool allow_dual_source = features.dual_source_blending && target_count <= 1 && fs_has_blend_src1;
        for (uint32_t i = 0; i < target_count; ++i) {
            const GpuColorTargetKey& t = key.color_targets[i];
            if (tcode[i] == 0 || i >= key_target_count || t.format == 0 || !t.blend_enabled) continue;
            if (!blendable(tcode[i], features)) continue;  // sanitizeColorTargetBlendState strips the blend
            blends[i].color.operation = wgpu_blend_op(t.color.operation);
            blends[i].color.srcFactor =
                sanitize_dual_source_blend_factor(wgpu_blend_factor(t.color.src_factor), allow_dual_source);
            blends[i].color.dstFactor =
                sanitize_dual_source_blend_factor(wgpu_blend_dst_factor(t.color.dst_factor), allow_dual_source);
            blends[i].alpha.operation = wgpu_blend_op(t.alpha.operation);
            blends[i].alpha.srcFactor =
                sanitize_dual_source_blend_factor(wgpu_blend_factor(t.alpha.src_factor), allow_dual_source);
            blends[i].alpha.dstFactor =
                sanitize_dual_source_blend_factor(wgpu_blend_dst_factor(t.alpha.dst_factor), allow_dual_source);
            targets[i].blend = &blends[i];
        }
        const std::string& ep = entry_point_of(*fs, "fragment");
        uint32_t out_uint_mask = 0;
        uint32_t out_sint_mask = 0;
        for (uint32_t i = 0; i < target_count && i < 32; ++i) {
            if (tcode[i] == 0) continue;
            const WgslSampleType st = integer_sample_type_of(tcode[i]);
            if (st == WgslSampleType::Uint) out_uint_mask |= 1u << i;
            else if (st == WgslSampleType::Sint) out_sint_mask |= 1u << i;
        }
        fs_resolved = resolve_interstage_fragment_module(vs, *fs, ep, nullptr, nullptr, out_uint_mask, out_sint_mask);
        fragment.module = fs_resolved.mod;
        // A target the fragment stage never writes must have writeMask 0 (Dawn validation).
        if (const auto outs = fragment_outputs_of(*fs, ep)) {
            for (uint32_t i = 0; i < target_count && i < 32; ++i) {
                if (targets[i].format == wgpu::TextureFormat::Undefined || (*outs >> i & 1u)) continue;
                if (targets[i].writeMask != wgpu::ColorWriteMask::None) ++stats.write_masks_cleared;
                targets[i].writeMask = wgpu::ColorWriteMask::None;
            }
        }
        fragment.entryPoint = {ep.data(), ep.size()};
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();
        rd.fragment = &fragment;
        fragment_ep_storage = ep;
        fragment.entryPoint = {fragment_ep_storage.data(), fragment_ep_storage.size()};
    } else if (target_count > 0) {
        if (!empty_fragment) empty_fragment = make_module("@fragment fn fs_main() {}\n");
        for (uint32_t i = 0; i < target_count; ++i) targets[i].writeMask = wgpu::ColorWriteMask::None;
        fragment.module = empty_fragment;
        fragment_ep_storage = "fs_main";
        fragment.entryPoint = {fragment_ep_storage.data(), fragment_ep_storage.size()};
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();
        rd.fragment = &fragment;
    }

    wgpu::DepthStencilState ds{};
    const GpuDepthStencilKey& dk = key.depth_stencil;
    const uint8_t dcode = ov && ov->depth_known ? ov->depth : dk.format;
    if (dcode != 0 && format_valid(dcode)) {
        const bool has_depth = format_is_depth(dcode);
        ds.format = wgpu_format(dcode);
        ds.depthWriteEnabled = has_depth && dk.depth_write_enabled ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        auto face = [](const GpuStencilFaceKey& f) {
            wgpu::StencilFaceState s{};
            s.compare = f.compare != 0 && f.compare < 9 ? wgpu_compare(f.compare) : wgpu::CompareFunction::Always;
            s.failOp = wgpu_stencil_op(f.fail_op);
            s.depthFailOp = wgpu_stencil_op(f.depth_fail_op);
            s.passOp = wgpu_stencil_op(f.pass_op);
            return s;
        };
        ds.stencilFront = face(dk.stencil_front);
        ds.stencilBack = face(dk.stencil_back);
        ds.stencilReadMask = dk.stencil_read_mask;
        ds.stencilWriteMask = dk.stencil_write_mask;
        ds.depthBias = dk.depth_bias;
        float slope, clamp;
        std::memcpy(&slope, &dk.depth_bias_slope_scale_bits, 4);
        std::memcpy(&clamp, &dk.depth_bias_clamp_bits, 4);
        ds.depthBiasSlopeScale = std::isfinite(slope) ? slope : 0.f;
        ds.depthBiasClamp = std::isfinite(clamp) ? clamp : 0.f;
        const wgpu::CompareFunction cmp = wgpu_compare(dk.depth_compare);
        if (has_depth) ds.depthCompare = cmp != wgpu::CompareFunction::Undefined ? cmp : wgpu::CompareFunction::Always;
        else if (cmp == wgpu::CompareFunction::Always) ds.depthCompare = wgpu::CompareFunction::Always;
        rd.depthStencil = &ds;
    }

    const GpuPrimitiveKey& pk = key.primitive;
    rd.primitive.topology = wgpu_topology(pk.topology);
    rd.primitive.frontFace = pk.front_face == 1 ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
    rd.primitive.cullMode = pk.cull_mode == 1 ? wgpu::CullMode::Front : pk.cull_mode == 2 ? wgpu::CullMode::Back
                                                                                           : wgpu::CullMode::None;
    if (pk.strip_index_format != 0 && (pk.topology == 1 || pk.topology == 3))
        rd.primitive.stripIndexFormat = pk.strip_index_format == 1   ? wgpu::IndexFormat::Uint16
                                        : pk.strip_index_format == 2 ? wgpu::IndexFormat::Uint32
                                                                     : wgpu::IndexFormat::Undefined;
    // GPUPrimitiveState.unclippedDepth requires the optional depth-clip-control feature.
    if (pk.unclipped_depth && features.depth_clip_control) rd.primitive.unclippedDepth = true;
    rd.multisample.count = key.multisample.count ? key.multisample.count : 1;
    rd.multisample.mask = key.multisample.mask;
    rd.multisample.alphaToCoverageEnabled = key.multisample.alpha_to_coverage_enabled != 0;
    if (ov && ov->samples_known && ov->samples != rd.multisample.count) {
        rd.multisample.count = ov->samples;
        if (ov->samples == 1) rd.multisample.alphaToCoverageEnabled = false;
    }

    // An explicit layout that does not satisfy the statically referenced @group(0) bindings of the
    // WGSL becomes layout:'auto' with the worker's bind group remap (isExplicitLayoutCompatibleWithWgsl).
    AutoLayoutMeta auto_meta;
    if (!auto_layout && group0_entries) {
        std::vector<WgslBinding> wb =
            merge_wgsl_group0_bindings(group0_of(vs), fs ? group0_of(*fs) : std::vector<WgslBinding>{});
        if (!explicit_layout_compatible(group0_entries->has_value() ? &**group0_entries : nullptr, wb)) {
            auto_meta.remap = true;
            auto_meta.bindings = std::move(wb);
            ++stats.auto_layout_remap_pipelines;
        }
    }
    auto_meta.gen = ++pipeline_gen_counter;
    FitDummies fit;
    wgpu::PipelineLayout fitted_pl;
    note_layout_fit(false, vs, fs, pl,
                    {{kFitVertex, &groups_of(vs, !auto_layout)}, {kFitFragment, fs ? &groups_of(*fs, !auto_layout) : nullptr}});
    if (!auto_layout) {
        const std::vector<FitStage> st = {{kFitVertex, &groups_of(vs)}, {kFitFragment, fs ? &groups_of(*fs) : nullptr}};
        fitted_pl = fit_pipeline_layout(
            *pl, st, auto_meta, merge_wgsl_group0_bindings(group0_of(vs), fs ? group0_of(*fs) : std::vector<WgslBinding>{}),
            &fit);
    }
    wgpu::PipelineLayout reflected_pl;
    if (!fitted_pl && auto_meta.remap && reflection.shader_count() != 0) {
        std::vector<const reflect::StageRecord*> rf;
        if (const auto* r = resolve_shader_reflection(vs, "vertex")) rf.push_back(r);
        if (fs) if (const auto* r = resolve_shader_reflection(*fs, "fragment")) rf.push_back(r);
        reflected_pl = reflected_remap_layout(auto_meta, rf, fs ? 2 : 1);
    }
    if (auto_meta.remap && reflection.shader_count() != 0) {
        std::vector<const reflect::StageRecord*> rf;
        if (const auto* r = resolve_shader_reflection(vs, "vertex")) rf.push_back(r);
        if (fs) if (const auto* r = resolve_shader_reflection(*fs, "fragment")) rf.push_back(r);
        fill_remap_min_sizes(auto_meta, rf);
    }
    fill_by_binding_min_sizes(auto_meta);
    if (auto_meta.remap) raise_remap_min_sizes_from_wgsl(auto_meta.bindings, &auto_meta.min_sizes);
    rd.layout = fitted_pl ? fitted_pl : reflected_pl ? reflected_pl : auto_layout || auto_meta.remap ? nullptr : layout;
    // The title's own layout is invalid and nothing replaced it: the pipeline would be an error object.
    const bool layout_invalid = !fitted_pl && !reflected_pl && !auto_layout && !auto_meta.remap && pl->invalid;
    const std::string& vep = entry_point_of(vs, "vertex");
    wgpu::ShaderModule vs_mod =
        fs ? resolve_interstage_vertex_module(vs, vep, fs_resolved.effective_io()) : vs.module;
    rd.vertex.module = vs_mod;
    rd.vertex.entryPoint = {vep.data(), vep.size()};
    rd.vertex.bufferCount = vbs.size();
    rd.vertex.buffers = vbs.data();

    RenderPipelineEntry e;
    e.fullscreen = vbs.empty();
    e.vs_hash = vs.hash;
    e.fs_hash = fs ? fs->hash : 0;
    e.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
    e.vs_g0_shift = vs.group0_binding_shift;
    e.fs_g0_shift = fs ? fs->group0_binding_shift : 0;
    if (layout_invalid) {
        e.failed = true;  // never created; draws using it are skipped (pipeline_failed_skips)
        e.pipeline = error_render_placeholder();
        ++stats.invalid_pipelines;
    } else if (options.async_pipelines) {
        const uint64_t total_bytes = (vs.worker_code_bytes ? vs.worker_code_bytes : vs.code.size()) +
                                     (fs ? (fs->worker_code_bytes ? fs->worker_code_bytes : fs->code.size()) : 0u);
        const bool synthetic = vs.hash == 0 && (!fs || fs->hash == 0);
        const bool fast_sync =
            !replaying && should_fast_sync_pipeline(synthetic, total_bytes, /*hot=*/g_building_hot_deferred || ov != nullptr);
        create_render_async(rd, &e, total_bytes, fast_sync);
    } else if (!created_valid([&] {
                   SyncCompileScope compiling;
                   e.pipeline = device.CreateRenderPipeline(&rd);
               })) {
        e.failed = true;
        e.pipeline = error_render_placeholder();
        ++stats.invalid_pipelines;
    }
    bool expects = declares_group0_of(vs) || (fs && declares_group0_of(*fs));
    if (!expects && !auto_layout && group0_has_entries) expects = true;
    e.expects_group0 = expects;
    e.auto_meta = std::move(auto_meta);
    e.fit = std::move(fit);
    e.access = pipeline_access(vs, fs);
    e.perf_hash = fs && fs->hash ? fs->hash : vs.hash;
    e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs.hash);
    if (out) {
        *out = std::move(e);
        evict_cold_shader_modules();
        return true;
    }
    render_pipelines[h.id] = std::move(e);
    ++stats.render_pipelines;
    evict_cold_shader_modules();
    return true;
}

void NativeExecutor::Impl::keep_rebuild(uint32_t id, const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderRef& vs,
                      const ShaderRef& fs) {
    auto it = render_pipelines.find(id);
    if (it == render_pipelines.end()) return;
    auto rb = std::make_shared<PipelineRebuild>();
    rb->h = h;
    if (pl) rb->layout = *pl;
    rb->vs = vs;
    rb->fs = fs;
    it->second.rebuild = std::move(rb);
}

void NativeExecutor::Impl::create_render_async(const wgpu::RenderPipelineDescriptor& rd, RenderPipelineEntry* e,
                                               uint64_t total_bytes, bool fast_sync) {
    auto state = std::make_shared<PendingPipe>();
    std::shared_ptr<ReplayCapture> cap = replay_capture(&rd, nullptr);
    if (join_replay(cap, state)) {
        e->pending = std::move(state);
        ++stats.async_pipelines;
        return;
    }
    if (fast_sync) {
        if (!created_valid([&] {
                SyncCompileScope compiling;
                e->pipeline = device.CreateRenderPipeline(&rd);
            })) {
            e->failed = true;
            e->pipeline = error_render_placeholder();
            ++stats.invalid_pipelines;
        } else if (cap && replay_rec) {
            replay_commit(*replay_rec, *cap);
        }
        return;
    }
    g_compile_pending.fetch_add(1, std::memory_order_relaxed);
    g_gate.begin();
    auto pipes_inflight = async_pipes_counter();
    pipes_inflight->fetch_add(1u, std::memory_order_relaxed);
    const bool is_huge = total_bytes >= kHugeShaderBytes;
    const bool is_giant = total_bytes >= kGiantShaderBytes;
    const bool log_slow = is_huge && std::getenv("PG6_LOG_SLOW_COMPILES") != nullptr;
    const uint64_t t_start = log_slow ? now_ns() : 0u;
    const uint64_t sh_hash = e->fs_hash ? e->fs_hash : e->vs_hash;
    if (log_slow)
        std::fprintf(stderr, "[slow_compile] start render 0x%016llx (%llu KiB)\n", (unsigned long long)sh_hash,
                     (unsigned long long)(total_bytes / 1024u));
    if (is_huge) g_huge_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
    if (is_giant) g_giant_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
    e->future = device.CreateRenderPipelineAsync(
        &rd, wgpu::CallbackMode::AllowProcessEvents,
        [state, rec = replay_rec, cap, pipes_inflight, is_huge, is_giant, log_slow, t_start, sh_hash](
            wgpu::CreatePipelineAsyncStatus s, wgpu::RenderPipeline pl, wgpu::StringView msg) {
            g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
            pipes_inflight->fetch_sub(1u, std::memory_order_relaxed);
            if (is_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            if (is_huge) g_huge_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            g_gate.end();  // the compile's slot (ProcessEvents delivers this)
            if (log_slow)
                std::fprintf(stderr, "[slow_compile] done  render 0x%016llx in %.1f ms (status=%d)\n",
                             (unsigned long long)sh_hash, (now_ns() - t_start) / 1e6, (int)s);
            state->done = true;
            state->status = s;
            if (s == wgpu::CreatePipelineAsyncStatus::Success) state->render = std::move(pl);
            else state->message = to_string(msg);
            if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
        });
    e->pending = std::move(state);
    ++stats.async_pipelines;
}

void NativeExecutor::Impl::create_compute_async(const wgpu::ComputePipelineDescriptor& cd, ComputePipelineEntry* e,
                                                uint64_t total_bytes, bool fast_sync) {
    auto state = std::make_shared<PendingPipe>();
    std::shared_ptr<ReplayCapture> cap = replay_capture(nullptr, &cd);
    if (join_replay(cap, state)) {
        e->pending = std::move(state);
        ++stats.async_pipelines;
        return;
    }
    if (fast_sync) {
        if (!created_valid([&] {
                SyncCompileScope compiling;
                e->pipeline = device.CreateComputePipeline(&cd);
            })) {
            e->failed = true;
            e->pipeline = error_compute_placeholder();
            ++stats.invalid_pipelines;
        } else if (cap && replay_rec) {
            replay_commit(*replay_rec, *cap);
        }
        return;
    }
    g_compile_pending.fetch_add(1, std::memory_order_relaxed);
    g_gate.begin();
    auto pipes_inflight = async_pipes_counter();
    pipes_inflight->fetch_add(1u, std::memory_order_relaxed);
    const bool is_huge = total_bytes >= kHugeShaderBytes;
    const bool is_giant = total_bytes >= kGiantShaderBytes;
    const bool log_slow = is_huge && std::getenv("PG6_LOG_SLOW_COMPILES") != nullptr;
    const uint64_t t_start = log_slow ? now_ns() : 0u;
    const uint64_t sh_hash = e->vs_hash;
    if (log_slow)
        std::fprintf(stderr, "[slow_compile] start compute 0x%016llx (%llu KiB)\n", (unsigned long long)sh_hash,
                     (unsigned long long)(total_bytes / 1024u));
    if (is_huge) g_huge_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
    if (is_giant) g_giant_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
    e->future = device.CreateComputePipelineAsync(
        &cd, wgpu::CallbackMode::AllowProcessEvents,
        [state, rec = replay_rec, cap, pipes_inflight, is_huge, is_giant, log_slow, t_start, sh_hash](
            wgpu::CreatePipelineAsyncStatus s, wgpu::ComputePipeline pl, wgpu::StringView msg) {
            g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
            pipes_inflight->fetch_sub(1u, std::memory_order_relaxed);
            if (is_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            if (is_huge) g_huge_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            g_gate.end();  // the compile's slot (ProcessEvents delivers this)
            if (log_slow)
                std::fprintf(stderr, "[slow_compile] done  compute 0x%016llx in %.1f ms (status=%d)\n",
                             (unsigned long long)sh_hash, (now_ns() - t_start) / 1e6, (int)s);
            state->done = true;
            state->status = s;
            if (s == wgpu::CreatePipelineAsyncStatus::Success) state->compute = std::move(pl);
            else state->message = to_string(msg);
            if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
        });
    e->pending = std::move(state);
    ++stats.async_pipelines;
}

// Waits up to `timeout_ns` (kPipeWaitUnlimited = no limit) for the shaders of a deferred pipeline,
// then builds it (Create*PipelineAsync: the compile itself is then Dawn's). True once it is no
// longer deferred. `slot` is the map entry itself and is rewritten in place by the build.
bool NativeExecutor::Impl::settle(const AsyncSlot& slot, uint64_t timeout_ns) {
    if (!slot.deferred) return true;
    const bool compute = slot.deferred_compute;
    auto& m = compute ? deferred_compute : deferred_render;
    auto it = m.find(slot.deferred_id);
    if (it == m.end()) {  // cannot happen (erased together with the entry); never leave it hanging
        slot.deferred = false;
        slot.pending.reset();
        slot.failed = true;
        return true;
    }
    const ShaderRef a = it->second.a, b = it->second.b;
    if (use_shader_workers) {
        if (a && a->pending) shader_on_worker(a, /*priority=*/true);
        if (b && b->pending) shader_on_worker(b, /*priority=*/true);
    }
    auto ready = [&] { return shader_ready_for_deferred(a) && shader_ready_for_deferred(b); };
    if (!ready()) {
        if (timeout_ns == 0) return false;
        const uint64_t t0 = now_ns();
        ++stats.shader_async_waits;
        const bool ok = wait_shader_workers_pumping(ready, timeout_ns);
        stats.shader_async_wait_ns += now_ns() - t0;
        if (!ok) return false;
    }
    build_deferred(compute, slot.deferred_id, true);
    return true;
}

// Budgeted (the frame's pipeline wait budget, as for a still-compiling pipeline): false = the
// shaders are not ready in time; the caller drops the draw / dispatch and counts it.
bool NativeExecutor::Impl::settle_budgeted(const AsyncSlot& slot) {
    if (!slot.deferred) return true;
    const uint64_t allow = pipe_budget.allowance(slot.fullscreen);
    auto& dm = slot.deferred_compute ? deferred_compute : deferred_render;
    auto dit = dm.find(slot.deferred_id);
    const auto wgsl_bytes = [](const ShaderRef& s) -> uint64_t {
        if (!s) return 0;
        return s->worker_code_bytes ? s->worker_code_bytes : s->code.size();
    };
    const uint64_t total_bytes =
        dit != dm.end() ? (wgsl_bytes(dit->second.a) + wgsl_bytes(dit->second.b)) : 0u;
    const bool synthetic =
        dit != dm.end() && (!dit->second.a || dit->second.a->hash == 0) && (!dit->second.b || dit->second.b->hash == 0);
    const bool shaders_ready =
        dit != dm.end() && shader_ready_for_deferred(dit->second.a) && shader_ready_for_deferred(dit->second.b);
    const bool fast_hot_sync =
        dit != dm.end() &&
        (synthetic ||
         (shaders_ready &&
          (total_bytes <= kTinySyncShaderBytes || should_fast_sync_pipeline(false, total_bytes, /*hot=*/true))));
    // Always promote actively-requested deferred pipelines to `hot` before deciding whether to
    // defer or wait, so even if `settle()` times out on a shader worker, `pump_deferred` immediately
    // schedules this hot pipeline (never leaving a cold >=256 KiB shader stuck uncompiled, #3380).
    if (dit != dm.end()) {
        if (!dit->second.hot) {
            dit->second.hot = true;
            deferred_pump_dirty = true;
            note_hot_deferred_dirty(this);
        }
        ++dit->second.hot_hits;
        if ((dit->second.a && dit->second.a->pending) || (dit->second.b && dit->second.b->pending)) {
            deferred_has_pending_shaders = true;
        }
    }
    // Check ALL hot deferred pipelines (cached across repeated Set*Pipeline calls until deferred
    // membership or hot flags change, avoiding O(N) map scans on every pending dispatch).
    HotDeferredCache& hdc = g_hot_deferred_cache[this];
    if (hdc.dirty || hdc.render_count != deferred_render.size() || hdc.compute_count != deferred_compute.size()) {
        hdc.has_hot_sub_giant = false;
        hdc.has_hot_small = false;
        for (int pass = 0; pass < 2 && !(hdc.has_hot_sub_giant && hdc.has_hot_small); ++pass) {
            const auto& m = pass == 0 ? deferred_render : deferred_compute;
            for (const auto& [id, d] : m) {
                if (!d.hot) continue;
                const uint64_t b = wgsl_bytes(d.a) + wgsl_bytes(d.b);
                if (b < kGiantShaderBytes) hdc.has_hot_sub_giant = true;
                if (b < kHugeShaderBytes) hdc.has_hot_small = true;
                if (hdc.has_hot_sub_giant && hdc.has_hot_small) break;
            }
        }
        hdc.render_count = deferred_render.size();
        hdc.compute_count = deferred_compute.size();
        hdc.dirty = false;
    }
    const bool has_hot_sub_giant = hdc.has_hot_sub_giant;
    const bool has_hot_small = hdc.has_hot_small;
    const uint32_t gate_cap = g_gate.cap();
    const uint32_t hot_pipe_cap = effective_async_pipeline_cap(gate_cap, active_shader_workers(), /*want_hot=*/true);
    const uint32_t giant_cap = effective_giant_compile_cap_for_gate(has_hot_sub_giant, gate_cap);
    const uint32_t huge_cap = effective_huge_compile_cap_for_gate(/*want_hot=*/true, has_hot_small, gate_cap);
    const auto compile_slots_busy = [&](uint64_t bytes) -> bool {
        if (gate_cap && g_gate.full()) return true;
        if (hot_pipe_cap && async_pipes_inflight_count() >= hot_pipe_cap) return true;
        if (bytes >= kGiantShaderBytes &&
            g_giant_compiles_inflight.load(std::memory_order_relaxed) >= giant_cap) {
            return true;
        }
        if (bytes >= kHugeShaderBytes &&
            g_huge_compiles_inflight.load(std::memory_order_relaxed) >= huge_cap) {
            return true;
        }
        return false;
    };
    const bool bounded = !fast_hot_sync && allow != kPipeWaitUnlimited;
    if (bounded && compile_slots_busy(total_bytes)) {
        if (instance) {
            const uint64_t now = now_ns();
            if (now - gate_events_ns >= 2000000ull) {
                gate_events_ns = now;
                instance.ProcessEvents();
            }
        }
        if (compile_slots_busy(total_bytes)) {
            if (dit != dm.end() && use_shader_workers) {
                if (dit->second.a && dit->second.a->pending) shader_on_worker(dit->second.a, /*priority=*/true);
                if (dit->second.b && dit->second.b->pending) shader_on_worker(dit->second.b, /*priority=*/true);
            }
            return false;
        }
    }
    if (dit == dm.end()) return settle(slot, allow);
    const ShaderRef a = dit->second.a, b = dit->second.b;
    if (use_shader_workers) {
        if (a && a->pending) shader_on_worker(a, /*priority=*/true);
        if (b && b->pending) shader_on_worker(b, /*priority=*/true);
    }
    auto ready = [&] { return shader_ready_for_deferred(a) && shader_ready_for_deferred(b); };
    const uint64_t t0 = now_ns();
    if (!ready()) {
        if (allow == 0) return false;
        ++stats.shader_async_waits;
        const bool ok = wait_shader_workers_pumping(ready, allow);
        stats.shader_async_wait_ns += now_ns() - t0;
        if (!ok) {
            pipe_budget.charge(slot.fullscreen, now_ns() - t0);
            return false;
        }
        // Re-check compile slots after waiting for shaders: another event may have filled the gate
        // or giant/huge caps during the wait, and forcing past the cap spikes host RAM (#3380).
        if (bounded && compile_slots_busy(total_bytes)) {
            if (instance) instance.ProcessEvents();
            if (compile_slots_busy(total_bytes)) {
                pipe_budget.charge(slot.fullscreen, now_ns() - t0);
                return false;
            }
        }
    }
    build_deferred(slot.deferred_compute, slot.deferred_id, /*forced=*/!bounded);
    pipe_budget.charge(slot.fullscreen, now_ns() - t0);
    return true;
}

// Replays a deferred pipeline packet with its captured layout and shaders. A failure (the
// packet's own validation) leaves a failed entry: draws / dispatches with it are dropped and counted.
// `forced`: a draw / dispatch needs it now, so it starts past the compile cap.
void NativeExecutor::Impl::build_deferred(bool compute, uint32_t id, bool forced) {
    auto& m = compute ? deferred_compute : deferred_render;
    auto it = m.find(id);
    if (it == m.end()) return;
    DeferredPipe d = std::move(it->second);
    m.erase(it);
    note_hot_deferred_dirty(this);
    struct HotScope {
        bool prev;
        explicit HotScope(bool hot) : prev(g_building_hot_deferred) { g_building_hot_deferred = hot; }
        ~HotScope() { g_building_hot_deferred = prev; }
    } hot_scope{d.hot};
    if (forced && d.gated && g_gate.full()) ++stats.compile_gated_forced;
    // A recovery's pipeline built after its replay (its shader was on a worker): a recompile too.
    struct RecompileScope {
        Impl* self;
        bool on;
        PipeCounters before;
        ~RecompileScope() { if (on) self->settle_recompiles(before); }
    } recompile_scope{this, d.replay && !replaying, pipe_counters()};
    account_worker_shader(*d.a);
    if (d.b) account_worker_shader(*d.b);
    const PlEntry* pl = d.layout ? &*d.layout : nullptr;
    bool ok;
    if (compute) {
        GpuCreateComputePipeline2Payload h;
        std::memcpy(&h, d.payload.data(), std::min(sizeof h, d.payload.size()));
        ok = build_compute_pipeline2(h, pl, *d.a);
    } else {
        GpuCreateRenderPipeline2Payload h;
        std::memcpy(&h, d.payload.data(), std::min(sizeof h, d.payload.size()));
        ok = build_render_pipeline2(h, pl, *d.a, d.b.get());
        if (ok) keep_rebuild(id, h, pl, d.a, d.b);
    }
    ++stats.pipelines_deferred_built;
    if (ok) return;
    packet_error(d.opcode, pending_error("deferred pipeline build failed"));
    if (compute) {
        auto e = compute_pipelines.find(id);
        if (e == compute_pipelines.end()) return;
        e->second.deferred = false;
        e->second.pending.reset();
        e->second.failed = true;
        e->second.pipeline = make_error_compute_pipeline();
    } else {
        auto e = render_pipelines.find(id);
        if (e == render_pipelines.end()) return;
        e->second.deferred = false;
        e->second.pending.reset();
        e->second.failed = true;
        e->second.pipeline = make_error_render_pipeline();
    }
}

// Between packets: builds the deferred pipelines whose shaders finished while a compile slot is free
// (compile_cap_model.h), so Dawn starts compiling them ahead of first use. Cheap when no worker and no
// compile finished anything since the last call.
void NativeExecutor::Impl::pump_deferred() {
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecPipeline);
    drain_worker_errors();
    if (drain_completed_worker_shaders() > 0) evict_cold_shader_modules();
    if (deferred_render.empty() && deferred_compute.empty()) return;
    if (instance) {  // prompt delivery of finished async pipeline callbacks frees g_gate slots
        const uint64_t t = now_ns();
        if (t - gate_events_ns >= 2000000ull) {
            gate_events_ns = t;
            instance.ProcessEvents();
        }
    }
    const uint64_t done = shader_workers.completed();
    const uint64_t ended = g_gate.ended();
    if (!deferred_pump_dirty && done == deferred_seen_completed && ended == deferred_seen_ended) {
        return;
    }
    deferred_pump_dirty = false;
    deferred_seen_completed = done;
    deferred_seen_ended = ended;
    const auto deferred_bytes = [](const DeferredPipe& d) -> uint64_t {
        auto sz = [](const ShaderRef& s) -> uint64_t {
            if (!s) return 0;
            return s->worker_code_bytes ? s->worker_code_bytes : s->code.size();
        };
        return sz(d.a) + sz(d.b);
    };
    // Build hot (actively-drawn/dispatched) deferred pipelines first across BOTH render and compute
    // in 3 tiers (`deferred_hot_precedes`):
    //   Tier 0 (<128 KiB): shortest-job-first (fast shaders clear in ms),
    //   Tier 1 (128..512 KiB G-buffer/mesh): highest `hot_hits` first, then shortest,
    //   Tier 2 (>=512 KiB lighting/volumetrics): highest `hot_hits` first, then shortest.
    // Cold prewarm continues draining whenever zero hot <256 KiB pipelines are waiting and async
    // pipeline depth is under `cold_pipe_cap`; cold >=256 KiB prewarmed pipelines drain strictly
    // 1-at-a-time (largest first) when zero hot pipelines wait, so giant RT/lighting shaders
    // finish during loading without starving hot shaders or over-subscribing Dawn's 2-thread pool (#3380).
    struct DeferredCand {
        uint64_t bytes;
        uint32_t hot_hits;
        bool compute;
        uint32_t id;
    };
    std::vector<DeferredCand> cands;
    bool hot_fast_remaining = false;
    bool hot_heavy_remaining = false;
    const uint32_t gate_cap = g_gate.cap();
    const uint32_t workers = active_shader_workers();
    for (int prio = 0; prio < 2; ++prio) {
        const bool want_hot = (prio == 0);
        if (!want_hot && hot_fast_remaining) break;
        const uint32_t pipe_cap = effective_async_pipeline_cap(gate_cap, workers, want_hot);
        if (g_gate.full() || (pipe_cap && async_pipes_inflight_count() >= pipe_cap)) break;
        cands.clear();
        bool any_hot_sub_giant = false;
        bool any_hot_small = false;
        const bool allow_cold_heavy = cold_heavy_pipeline_allowed(hot_fast_remaining, hot_heavy_remaining);
        for (int kind = 0; kind < 2; ++kind) {
            const bool is_compute = (kind == 1);
            const auto& m = is_compute ? deferred_compute : deferred_render;
            for (const auto& [id, d] : m) {
                if (d.hot != want_hot) continue;
                const uint64_t bytes = deferred_bytes(d);
                if (want_hot) {
                    if (bytes < kGiantShaderBytes) any_hot_sub_giant = true;
                    if (bytes < kHugeShaderBytes) any_hot_small = true;
                }
                if (!shader_ready_for_deferred(d.a) || !shader_ready_for_deferred(d.b)) {
                    if (want_hot) {
                        if (bytes < kColdDeferHugeBytes) hot_fast_remaining = true;
                        else hot_heavy_remaining = true;
                    }
                    continue;
                }
                // Keep cold >=128 KiB off Dawn's huge/giant slots whenever hot heavy pipelines are
                // waiting; when idle (zero hot deferred pipelines), allow cold >=256 KiB strictly
                // 1-at-a-time via giant_cap=1 / huge_cap=1.
                if (!want_hot && !allow_cold_heavy && bytes >= kHugeShaderBytes) continue;
                cands.push_back({bytes, d.hot_hits, is_compute, id});
            }
        }
        std::sort(cands.begin(), cands.end(), [want_hot](const DeferredCand& a, const DeferredCand& b) {
            if (want_hot) {
                if (deferred_hot_precedes(a.bytes, a.hot_hits, b.bytes, b.hot_hits, kHugeShaderBytes, kGiantShaderBytes))
                    return true;
                if (deferred_hot_precedes(b.bytes, b.hot_hits, a.bytes, a.hot_hits, kHugeShaderBytes, kGiantShaderBytes))
                    return false;
            } else {
                if (deferred_cold_precedes(a.bytes, b.bytes, kColdDeferHugeBytes)) return true;
                if (deferred_cold_precedes(b.bytes, a.bytes, kColdDeferHugeBytes)) return false;
            }
            if (a.compute != b.compute) return a.compute < b.compute;
            return a.id < b.id;
        });
        const uint32_t giant_cap =
            want_hot ? effective_giant_compile_cap_for_gate(any_hot_sub_giant, gate_cap) : kMaxGiantCompilesInflight;
        const uint32_t huge_cap = effective_huge_compile_cap_for_gate(want_hot, any_hot_small, gate_cap);
        for (const auto& c : cands) {
            if (g_gate.full() || (pipe_cap && async_pipes_inflight_count() >= pipe_cap)) {
                if (want_hot) {
                    if (c.bytes < kColdDeferHugeBytes) hot_fast_remaining = true;
                    else hot_heavy_remaining = true;
                }
                break;  // the rest is retried when a compile ends
            }
            if (c.bytes >= kGiantShaderBytes &&
                g_giant_compiles_inflight.load(std::memory_order_relaxed) >= giant_cap) {
                if (want_hot) hot_heavy_remaining = true;
                continue;  // keep Dawn's 2nd worker thread open while hot sub-giant shaders wait
            }
            if (c.bytes >= kHugeShaderBytes &&
                g_huge_compiles_inflight.load(std::memory_order_relaxed) >= huge_cap) {
                if (want_hot) {
                    if (c.bytes < kColdDeferHugeBytes) hot_fast_remaining = true;
                    else hot_heavy_remaining = true;
                }
                continue;  // keep smaller <128 KiB pipelines flowing while huge slots are occupied
            }
            build_deferred(c.compute, c.id);
        }
        if (g_gate.full()) break;
    }
    kick_deferred_shaders();
    evict_cold_shader_modules();
}

// Waits for the entry's compile within the frame's wait budget (pipe_budget_model.h); true once it
// finished. A pipeline built ahead of use is already done and costs nothing here. False: still
// compiling past the budget, the caller skips the draw / dispatch (the compile keeps running).
bool NativeExecutor::Impl::await_pipe(const AsyncSlot& slot) {
    if (slot.deferred) {
        if (!settle_budgeted(slot)) return false;
        if (!slot.pending) return true;  // its build failed: resolve() hands out nothing
    }
    if (slot.pending->ready()) return true;
    const PendingPipe* pending_key = slot.pending.get();
    auto tit = g_pipe_wait_timeouts.find(pending_key);
    const uint32_t prior_timeouts = tit != g_pipe_wait_timeouts.end() ? tit->second : 0u;
    if (instance) {
        const uint64_t now = now_ns();
        if (prior_timeouts == 0u || now - gate_events_ns >= 1000000ull) {
            gate_events_ns = now;
            instance.ProcessEvents();
        }
    }
    if (slot.pending->ready()) return true;
    const uint64_t allow = pipe_budget.allowance(slot.fullscreen);
    if (allow == 0) return false;
    const bool others_waiting = !deferred_render.empty() || !deferred_compute.empty() ||
                                g_compile_pending.load(std::memory_order_relaxed) > 1u;
    const uint64_t wait_ns = effective_async_pipe_wait_ns(allow, slot.fullscreen, others_waiting, prior_timeouts);
    if (wait_ns == 0) return false;
    ++stats.async_pipeline_waits;
    const uint64_t t0 = now_ns();
    wait_slot(slot, wait_ns);
    if (!slot.pending->ready() && instance) instance.ProcessEvents();
    const uint64_t dt = now_ns() - t0;
    stats.async_pipeline_wait_ns += dt;
    pipe_budget.charge(slot.fullscreen, dt);
    if (slot.pending->ready()) {
        if (tit != g_pipe_wait_timeouts.end()) g_pipe_wait_timeouts.erase(tit);
        return true;
    }
    if (g_pipe_wait_timeouts.size() >= 4096) g_pipe_wait_timeouts.clear();
    uint8_t& count = g_pipe_wait_timeouts[pending_key];
    if (count < 255) ++count;
    return false;
}

// Blocks without a budget (bind group layout / remap paths that need the pipeline's layout now).
void NativeExecutor::Impl::await_pipe_forever(const AsyncSlot& slot) {
    if (slot.deferred) {
        settle(slot, kPipeWaitUnlimited);
        if (!slot.pending) return;
    }
    if (slot.pending->ready()) return;
    ++stats.async_pipeline_waits;
    const uint64_t t0 = now_ns();
    wait_slot(slot, kWaitForever);
    stats.async_pipeline_wait_ns += now_ns() - t0;
}

// Still compiling (no wait): the draw / dispatch using it is dropped.
bool NativeExecutor::Impl::pipe_still_pending(const AsyncSlot& slot) {
    if (!slot.pending) return false;
    if (slot.deferred) return true;  // not even created: only SetPipeline / a binding settles it (budgeted)
    if (slot.pending->ready()) return false;
    instance.ProcessEvents();
    return !slot.pending->ready();
}

// The quarantined hash among a render pipeline's stages (fragment first, as perf_hash), else 0.
uint64_t NativeExecutor::Impl::quarantined_stage(uint64_t fs_hash, uint64_t vs_hash) const {
    if (options.quarantine.empty()) return 0;
    if (options.quarantine.contains(fs_hash)) return fs_hash;
    if (options.quarantine.contains(vs_hash)) return vs_hash;
    return 0;
}

// A draw / dispatch skipped by the shader quarantine: counted per phase in the drop table, never silent.
void NativeExecutor::Impl::note_quarantined(uint64_t hash, bool dispatch) {
    ++stats.quarantine_skips;
    d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::Quarantined, dispatch);
}

uint64_t NativeExecutor::Impl::compute_hash_of(uint32_t id) const {
    auto it = compute_hash.find(id);
    return it != compute_hash.end() ? it->second : 0;
}

void NativeExecutor::Impl::note_pipeline_pending(uint64_t hash, bool dispatch) {
    ++stats.pipeline_pending_skips;
    pipeline_pending_table().record(hash, dispatch, stats.present_packets);
    d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::PipelinePending, dispatch);
}

// A draw / dispatch skipped because its async pipeline failed to compile: counted per hash, never submitted
// (an invalid pipeline in the pass would invalidate the whole command buffer).
void NativeExecutor::Impl::note_pipeline_failed(uint64_t hash, bool dispatch) {
    ++stats.pipeline_failed_skips;
    if (hash != 0 && std::find(stats.failed_pipeline_hashes.begin(), stats.failed_pipeline_hashes.end(), hash) ==
                         stats.failed_pipeline_hashes.end())
        stats.failed_pipeline_hashes.push_back(hash);
    d3d12_guest::drop_table().record(hash, d3d12_guest::DropTable::Reason::PipelineFailed, dispatch);
}

void NativeExecutor::Impl::pipe_failed(const PendingPipe& st, const char* what, const AsyncSlot& slot) {
    slot.failed = true;
    const std::string kind = classify_pipeline_failure(st.message);
    const std::string group = failure_group_key(kind, slot.vs_hash, slot.fs_hash);
    if (replayed_pipeline_failure(stats.async_failure_groups, group, replaying || stats.recoveries != 0)) {
        ++stats.recovery_replay_pipeline_failures;
        return;
    }
    ++stats.async_pipeline_failures;
    const std::string msg = std::string("async ") + what + " pipeline [vs=" + hash_hex(slot.vs_hash) +
                            " fs=" + hash_hex(slot.fs_hash) + "]: " + st.message;
    stats.last_device_error = msg;
    ++stats.async_failure_kinds[kind];
    if (++stats.async_failure_groups[group] == 1) stats.async_failure_samples[group] = failure_sample(st.message);
    if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(msg);
    if (stats.async_pipeline_failures <= 16) std::fprintf(stderr, "[native_exec] %s\n", msg.substr(0, 600).c_str());
}

// The stand-in handle of a failed pipeline (entry.failed is set, so no draw / dispatch ever uses it):
// one small VALID pipeline shared by all of them. An error object here (the old placeholder) cost a
// device error per failure and invalidated any command buffer a path forgot to guard. The
// descriptors carry a real module: Dawn dereferences a null module while validating
// (ObjectBase::GetDevice on null: a host access violation that killed live runs).
wgpu::RenderPipeline NativeExecutor::Impl::error_render_placeholder() {
    if (error_render_pipe) return error_render_pipe;
    if (!error_vertex_module)
        error_vertex_module = make_module(
            "@vertex fn vs_main() -> @builtin(position) vec4f { return vec4f(); }\n"
            "@fragment fn fs_main() -> @location(0) vec4f { return vec4f(); }\n");
    wgpu::ColorTargetState ct{};
    ct.format = wgpu::TextureFormat::RGBA8Unorm;
    ct.writeMask = wgpu::ColorWriteMask::None;
    wgpu::FragmentState fsd{};
    fsd.module = error_vertex_module;
    fsd.entryPoint = {"fs_main", WGPU_STRLEN};
    fsd.targetCount = 1;
    fsd.targets = &ct;
    wgpu::RenderPipelineDescriptor d{};
    d.vertex.module = error_vertex_module;
    d.vertex.entryPoint = {"vs_main", WGPU_STRLEN};
    d.fragment = &fsd;
    error_render_pipe = device.CreateRenderPipeline(&d);
    return error_render_pipe;
}

wgpu::RenderPipeline NativeExecutor::Impl::make_error_render_pipeline() { return error_render_placeholder(); }

wgpu::ComputePipeline NativeExecutor::Impl::error_compute_placeholder() {
    if (error_compute_pipe) return error_compute_pipe;
    if (!error_compute_module) error_compute_module = make_module("@compute @workgroup_size(1) fn cs_main() {}\n");
    wgpu::ComputePipelineDescriptor d{};
    d.compute.module = error_compute_module;
    d.compute.entryPoint = {"cs_main", WGPU_STRLEN};
    error_compute_pipe = device.CreateComputePipeline(&d);
    return error_compute_pipe;
}

wgpu::ComputePipeline NativeExecutor::Impl::make_error_compute_pipeline() { return error_compute_placeholder(); }

const wgpu::RenderPipeline& NativeExecutor::Impl::resolve(const RenderPipelineEntry& e) {
    if (e.pending) {
        g_pipe_wait_timeouts.erase(e.pending.get());
        await_pipe_forever(e);
        if (!e.pending) return e.pipeline;  // a deferred build that failed
        if (e.pending->render) {
            e.pipeline = e.pending->render;
        } else {
            pipe_failed(*e.pending, "render", e);
            // What sync creation yields for an invalid descriptor: an error pipeline (the draw
            // that uses it is then dropped by validation), not a null handle.
            e.pipeline = make_error_render_pipeline();
        }
        e.pending.reset();
    }
    return e.pipeline;
}

// Budgeted: null while the compile is still running past the frame's wait budget.
void NativeExecutor::Impl::note_pipe_use(const AsyncSlot& e) {
    e.use_last = stats.present_packets + 1;
    ++e.use_count;
}

const wgpu::RenderPipeline* NativeExecutor::Impl::resolve_budgeted(const RenderPipelineEntry& e) {
    note_pipe_use(e);
    if (e.pending && !await_pipe(e)) return nullptr;
    const wgpu::RenderPipeline& p = resolve(e);
    return e.failed ? nullptr : &p;  // a failed compile is never handed to an encoder
}

const wgpu::ComputePipeline* NativeExecutor::Impl::resolve_budgeted(const ComputePipelineEntry& e) {
    note_pipe_use(e);
    if (e.pending && !await_pipe(e)) return nullptr;
    const wgpu::ComputePipeline& p = resolve(e);
    return e.failed ? nullptr : &p;
}

const wgpu::ComputePipeline& NativeExecutor::Impl::resolve(const ComputePipelineEntry& e) {
    if (e.pending) {
        g_pipe_wait_timeouts.erase(e.pending.get());
        await_pipe_forever(e);
        if (!e.pending) return e.pipeline;
        if (e.pending->compute) {
            e.pipeline = e.pending->compute;
        } else {
            pipe_failed(*e.pending, "compute", e);
            e.pipeline = make_error_compute_pipeline();
        }
        e.pending.reset();
    }
    return e.pipeline;
}

bool NativeExecutor::Impl::create_compute_pipeline2(const Packet& p) {
    const auto h = read_payload<GpuCreateComputePipeline2Payload>(p);
    const PlEntry* pl = nullptr;
    if (h.pipeline_layout_id != 0) {
        auto lit = pipeline_layouts.find(h.pipeline_layout_id);
        if (lit == pipeline_layouts.end()) return fail("unknown pipeline layout " + std::to_string(h.pipeline_layout_id));
        pl = &lit->second;
    }
    auto cit = shaders.find(h.cs_module_id);
    if (cit == shaders.end()) return fail("unknown compute shader module " + std::to_string(h.cs_module_id));
    ShaderRef cs = cit->second;
    deferred_compute.erase(h.id);
    const bool cs_pending = use_shader_workers && cs && cs->pending;
    const bool cs_inflight = use_shader_workers && cs && cs->queued && !cs->ready.load(std::memory_order_acquire);
    const bool backlog_full =
        cs_pending && shader_jobs_inflight.load(std::memory_order_relaxed) >= kMaxShaderWorkerBacklog;
    const uint64_t cs_bytes = cs ? (cs->worker_code_bytes ? cs->worker_code_bytes : cs->code.size()) : 0u;
    const bool synthetic = cs && cs->hash == 0;
    const bool fast_sync =
        options.async_pipelines && !replaying && should_fast_sync_pipeline(synthetic, cs_bytes);
    const bool huge_busy = options.async_pipelines && !replaying && cs_bytes >= kHugeShaderBytes &&
                           (cs_bytes >= kColdDeferHugeBytes ||
                            g_huge_compiles_inflight.load(std::memory_order_relaxed) >= 1u);
    const bool gated = !synthetic && !fast_sync && !cs_inflight && (compile_gated() || huge_busy);
    bool cs_away = cs_inflight;
    if (fast_sync) {
        if (cs_inflight) shader_here_now(cs);
        cs_away = false;
    } else if (!gated && !backlog_full) {
        cs_away = shader_on_worker(cs);
    } else if (!cs_pending && !cs_inflight) {
        shader_on_worker(cs);
    }
    if (!fast_sync && (cs_away || gated || backlog_full)) {
        ComputePipelineEntry ce;
        ce.pending = std::make_shared<PendingPipe>();
        ce.deferred = true;
        ce.deferred_id = h.id;
        ce.deferred_compute = true;
        ce.vs_hash = cs->hash;
        ce.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::Storage));
        compute_pipelines[h.id] = std::move(ce);
        compute_meta.erase(h.id);  // known once built (the remap needs the WGSL's group 0 bindings)
        note_compute_hash(h.id, *cs);
        defer_pipeline(deferred_compute, h.id, p, pl, std::move(cs), nullptr, gated);
        return true;
    }
    return build_compute_pipeline2(h, pl, *cs);
}

bool NativeExecutor::Impl::build_compute_pipeline2(const GpuCreateComputePipeline2Payload& h, const PlEntry* pl, const ShaderEntry& cs) {
    wgpu::PipelineLayout layout;
    const bool auto_layout = pl == nullptr;
    const std::optional<std::vector<Group0LayoutEntry>>* group0_entries = nullptr;
    if (!auto_layout) {
        layout = pl->layout;
        group0_entries = &pl->group0_entries;
    } else {
        ++stats.auto_layout_pipelines;
    }
    ensure_shader(cs);
    const std::string& ep = entry_point_of(cs, "compute");
    AutoLayoutMeta auto_meta;
    if (!auto_layout && group0_entries) {
        std::vector<WgslBinding> wb = group0_of(cs);
        if (!explicit_layout_compatible(group0_entries->has_value() ? &**group0_entries : nullptr, wb)) {
            auto_meta.remap = true;
            auto_meta.bindings = std::move(wb);
            ++stats.auto_layout_remap_pipelines;
        }
    }
    auto_meta.gen = ++pipeline_gen_counter;
    wgpu::ComputePipelineDescriptor cd{};
    FitDummies fit;
    wgpu::PipelineLayout fitted_pl;
    note_layout_fit(true, cs, nullptr, pl, {{kFitCompute, &groups_of(cs, !auto_layout)}});
    if (!auto_layout) fitted_pl = fit_pipeline_layout(*pl, {{kFitCompute, &groups_of(cs)}}, auto_meta, group0_of(cs), &fit);
    wgpu::PipelineLayout reflected_pl;
    if (!fitted_pl && auto_meta.remap && reflection.shader_count() != 0) {
        std::vector<const reflect::StageRecord*> rf;
        if (const auto* r = resolve_shader_reflection(cs, "compute")) rf.push_back(r);
        reflected_pl = reflected_remap_layout(auto_meta, rf, 1);
    }
    if (auto_meta.remap && reflection.shader_count() != 0) {
        std::vector<const reflect::StageRecord*> rf;
        if (const auto* r = resolve_shader_reflection(cs, "compute")) rf.push_back(r);
        fill_remap_min_sizes(auto_meta, rf);
    }
    fill_by_binding_min_sizes(auto_meta);
    if (auto_meta.remap) raise_remap_min_sizes_from_wgsl(auto_meta.bindings, &auto_meta.min_sizes);
    cd.layout = fitted_pl ? fitted_pl : reflected_pl ? reflected_pl : auto_layout || auto_meta.remap ? nullptr : layout;
    const bool layout_invalid = !fitted_pl && !reflected_pl && !auto_layout && !auto_meta.remap && pl->invalid;
    cd.compute.module = cs.module;
    cd.compute.entryPoint = {ep.data(), ep.size()};
    ComputePipelineEntry ce;
    ce.vs_hash = cs.hash;  // the compute stage's hash (the failure summary groups by it)
    ce.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::Storage));
    ce.vs_g0_shift = cs.group0_binding_shift;
    if (!fitted_pl && !reflected_pl && !auto_layout && !auto_meta.remap && pl && !pl->bgls.empty()) {
        ce.expected_g0_bgl = pl->bgls[0];
    }
    ce.fit = std::move(fit);
    ce.access = pipeline_access(cs, nullptr);
    const uint64_t cs_bytes = cs.worker_code_bytes ? cs.worker_code_bytes : cs.code.size();
    ce.spill_heavy = spill_isolate != SpillIsolate::Off && cs.hash != 0 && cs_bytes >= spill_heavy_bytes;
    if (ce.spill_heavy) ++stats.spill_heavy_pipelines;
    if (layout_invalid) {
        ce.failed = true;  // never created; dispatches using it are skipped
        ce.pipeline = error_compute_placeholder();
        ++stats.invalid_pipelines;
    } else if (options.async_pipelines) {
        const bool fast_sync = !replaying && should_fast_sync_pipeline(cs.hash == 0, cs_bytes, /*hot=*/g_building_hot_deferred);
        create_compute_async(cd, &ce, cs_bytes, fast_sync);
    } else if (!created_valid([&] {
                   SyncCompileScope compiling;
                   ce.pipeline = device.CreateComputePipeline(&cd);
               })) {
        ce.failed = true;
        ce.pipeline = error_compute_placeholder();
        ++stats.invalid_pipelines;
    }
    compute_pipelines[h.id] = std::move(ce);
    compute_meta[h.id] = std::move(auto_meta);
    note_compute_hash(h.id, cs);
    ++stats.compute_pipelines;
    evict_cold_shader_modules();
    return true;
}

void NativeExecutor::Impl::create_render_pipeline1(const Packet& p) {
    const auto h = read_payload<GpuCreateRenderPipelinePayload>(p);
    auto vit = shaders.find(h.vs_shader_id);
    if (vit == shaders.end()) {
        ++stats.op_errors;  // unknown vertex shader module
        return;
    }
    const ShaderEntry& vs = *vit->second;
    shader_here_now(vit->second);
    ensure_shader(vs);
    const ShaderEntry* fs = nullptr;
    if (h.fs_shader_id != 0) {
        auto fit = shaders.find(h.fs_shader_id);
        if (fit == shaders.end()) {
            ++stats.op_errors;  // unknown fragment shader module
            return;
        }
        fs = fit->second.get();
        shader_here_now(fit->second);
        ensure_shader(*fs);
    }
    const reflect::StageRecord* vs_refl = resolve_shader_reflection(vs, "vertex");
    const reflect::StageRecord* fs_refl = fs ? resolve_shader_reflection(*fs, "fragment") : nullptr;
    std::vector<const reflect::StageRecord*> matched;
    if (vs_refl) matched.push_back(vs_refl);
    if (fs_refl) matched.push_back(fs_refl);
    ReflectedLayout reflected;
    bool layout_error = false;
    const bool has_reflected = build_reflected_layout(matched, &reflected, &layout_error);
    if (layout_error) return;  // the worker's exception: op error, no pipeline
    if (has_reflected) {
        ++stats.reflected_render_pipelines;
    } else {
        ++stats.reflection_unavailable;
    }

    const V1VertexLayout vl = plan_v1_vertex_layout(h.vertex_stride);
    wgpu::VertexAttribute attr{};
    attr.shaderLocation = 0;
    attr.offset = 0;
    attr.format = vl.components == 3   ? wgpu::VertexFormat::Float32x3
                  : vl.components == 2 ? wgpu::VertexFormat::Float32x2
                                       : wgpu::VertexFormat::Float32;
    wgpu::VertexBufferLayout vb{};
    vb.arrayStride = vl.stride;
    vb.stepMode = wgpu::VertexStepMode::Vertex;
    vb.attributeCount = 1;
    vb.attributes = &attr;
    bool has_buffer = vl.has_buffer;

    // buildVertexBufferLayouts(vsRefl, vertexStride): a rejected layout keeps the default.
    std::vector<wgpu::VertexAttribute> reflected_attrs;
    if (vs_refl && h.vertex_stride > 0 && !vs_refl->vertex_inputs.empty()) {
        std::vector<reflect::VertexBufferLayoutDesc> vbl;
        std::string verr;
        if (reflect::build_vertex_buffer_layouts(*vs_refl, h.vertex_stride, &vbl, &verr) && !vbl.empty()) {
            for (const auto& a : vbl[0].attributes) {
                uint32_t bytes = 0;
                wgpu::VertexAttribute va{};
                va.format = wgpu_vertex_format(a.format, &bytes);
                va.offset = a.offset;
                va.shaderLocation = a.location;
                reflected_attrs.push_back(va);
            }
            vb.arrayStride = vbl[0].array_stride;
            vb.attributeCount = reflected_attrs.size();
            vb.attributes = reflected_attrs.data();
            has_buffer = true;
            ++stats.reflected_vertex_layouts;
        } else {
            ++stats.reflection_vertex_fallbacks;
        }
    }
    const std::string vs_ep = vs_refl && !vs_refl->entry_point.empty() ? vs_refl->entry_point : "vs_main";
    const std::string fs_ep = fs_refl && !fs_refl->entry_point.empty() ? fs_refl->entry_point : "fs_main";

    wgpu::RenderPipelineDescriptor rd{};
    if (has_reflected) rd.layout = reflected.pipeline_layout;  // else nullptr: 'auto'
    wgpu::ColorTargetState target{};
    target.format = stream_format;  // _getRenderTargetFormat()
    wgpu::FragmentState fragment{};
    ResolvedFragmentStage fs_resolved;
    if (fs) {
        fs_resolved = resolve_interstage_fragment_module(vs, *fs, fs_ep, vs_refl, fs_refl);
        fragment.module = fs_resolved.mod;
        fragment.entryPoint = {fs_ep.data(), fs_ep.size()};
        fragment.targetCount = 1;
        fragment.targets = &target;
        rd.fragment = &fragment;
    }
    wgpu::ShaderModule vs_mod =
        fs ? resolve_interstage_vertex_module(vs, vs_ep, fs_resolved.effective_io()) : vs.module;
    rd.vertex.module = vs_mod;
    rd.vertex.entryPoint = {vs_ep.data(), vs_ep.size()};
    rd.vertex.bufferCount = has_buffer ? 1 : 0;
    rd.vertex.buffers = &vb;
    rd.primitive.topology = wgpu_topology(static_cast<uint8_t>(std::min<uint32_t>(h.topology, 255)));
    RenderPipelineEntry e;
    e.pipeline = device.CreateRenderPipeline(&rd);
    e.expects_group0 = declares_group0_of(vs) || (fs && declares_group0_of(*fs));
    e.auto_meta.gen = ++pipeline_gen_counter;
    e.perf_hash = fs && fs->hash ? fs->hash : vs.hash;
    e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs.hash);
    render_pipelines[h.id] = std::move(e);
    if (has_reflected) reflected_render[h.id] = std::move(reflected);
    else reflected_render.erase(h.id);
    ++stats.render_pipelines;
    ++stats.v1_render_pipelines;
}

void NativeExecutor::Impl::create_compute_pipeline1(const Packet& p) {
    const auto h = read_payload<GpuCreateComputePipelinePayload>(p);
    auto cit = shaders.find(h.cs_shader_id);
    if (cit == shaders.end()) return;  // `_buildComputePipelineDescriptorV1` returns null silently
    const ShaderEntry& cs = *cit->second;
    shader_here_now(cit->second);
    ensure_shader(cs);
    const reflect::StageRecord* cs_refl = resolve_shader_reflection(cs, "compute");
    ReflectedLayout reflected;
    bool layout_error = false;
    const bool has_reflected = cs_refl && build_reflected_layout({cs_refl}, &reflected, &layout_error);
    if (layout_error) return;
    if (has_reflected) {
        ++stats.reflected_compute_pipelines;
    } else {
        ++stats.reflection_unavailable;
    }
    const std::string cs_ep = cs_refl && !cs_refl->entry_point.empty() ? cs_refl->entry_point : "cs_main";
    wgpu::ComputePipelineDescriptor cd{};
    if (has_reflected) cd.layout = reflected.pipeline_layout;  // else nullptr: 'auto'
    cd.compute.module = cs.module;
    cd.compute.entryPoint = {cs_ep.data(), cs_ep.size()};
    compute_pipelines[h.id].pipeline = device.CreateComputePipeline(&cd);
    if (has_reflected) reflected_compute[h.id] = std::move(reflected);
    else reflected_compute.erase(h.id);
    compute_meta.erase(h.id);
    note_compute_hash(h.id, cs);
    ++stats.compute_pipelines;
    ++stats.v1_compute_pipelines;
}

// The attachment state of the pass about to be encoded (attachments dropped by the sanitizer are null).
PassFormats NativeExecutor::Impl::pass_formats_of(const BeginPassCmd& b, uint32_t dropped, bool ds_kept) {
    PassFormats f;
    f.known = true;
    f.samples_known = true;
    bool sampled = false;
    for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) {
        const bool present = i < b.color_count && b.colors[i].texture_id != 0 && !(dropped & (1u << i));
        if (present && b.colors[i].swapchain) continue;  // the swapchain format is not tracked here
        f.color_known |= 1u << i;
        if (!present) continue;
        f.color[i] = b.colors[i].fmt;
        if (!sampled) { f.samples = b.colors[i].samples; sampled = true; }
    }
    if (ds_kept) {
        f.depth = b.ds_fmt;
        if (!sampled) f.samples = b.ds_samples;
    }
    return f;
}

// True when a pipeline's attachment state differs from the pass's in a known slot.
bool NativeExecutor::Impl::attachment_state_differs(const GpuRenderPipelineKey& k, const PassFormats& pf) {
    const uint32_t n = std::min<uint32_t>(k.color_target_count, 8);
    for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i) {
        if (!(pf.color_known >> i & 1u)) continue;
        const uint8_t kf = i < n && format_valid(k.color_targets[i].format) ? k.color_targets[i].format : 0;
        if (kf != pf.color[i]) return true;
    }
    if (pf.depth_known) {
        const uint8_t kd = k.depth_stencil.format != 0 && format_valid(k.depth_stencil.format) ? k.depth_stencil.format : 0;
        if (kd != pf.depth) return true;
    }
    if (pf.samples_known && std::max<uint32_t>(k.multisample.count, 1) != pf.samples) return true;
    return false;
}

void NativeExecutor::Impl::note_variant_problem(const char* why, uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf) {
    if (stats.pipeline_variants_unsupported + stats.pipeline_variants_failed > 6) return;
    const GpuRenderPipelineKey& k = base.rebuild->h.key;
    std::string m = "[native_exec] pipeline " + std::to_string(id) + " cannot match its pass (" + why + "): pipeline targets";
    for (uint32_t i = 0; i < std::min<uint32_t>(k.color_target_count, 8); ++i) m += " " + std::to_string(k.color_targets[i].format);
    m += " depth " + std::to_string(k.depth_stencil.format) + " ms " + std::to_string(k.multisample.count) + "; pass";
    for (uint32_t i = 0; i < kGpuMaxColorAttachments; ++i)
        if (pf.color_known >> i & 1u) m += " " + std::to_string(pf.color[i]);
    m += " depth " + std::to_string(pf.depth) + " ms " + std::to_string(pf.samples);
    std::fprintf(stderr, "%s\n", m.c_str());
}

VariantPick NativeExecutor::Impl::pipeline_variant(uint32_t id, const RenderPipelineEntry& base, const PassFormats& pf) {
    if (!base.rebuild || base.deferred || base.failed || base.pending) return {};
    if (!attachment_state_differs(base.rebuild->h.key, pf)) return {};
    if (!base.rebuild->layout || base.auto_meta.remap) {
        note_variant_problem("auto layout", id, base, pf);
        ++stats.pipeline_variants_unsupported;
        return {nullptr, true};
    }
    const uint64_t key = pf.hash();
    auto it = base.variants.find(key);
    if (it != base.variants.end()) return {it->second.get(), false};
    auto v = std::make_shared<RenderPipelineEntry>();
    const PipelineRebuild& rb = *base.rebuild;
    if (!build_render_pipeline2(rb.h, &*rb.layout, *rb.vs, rb.fs.get(), &pf, v.get())) {
        note_variant_problem("build failed", id, base, pf);
        ++stats.pipeline_variants_unsupported;
        return {nullptr, true};
    }
    ++stats.pipeline_variants_created;
    return {base.variants.emplace(key, std::move(v)).first->second.get(), false};
}

}  // namespace playgta6::gpu::native_exec
