// NativeExecutor::Impl translation unit: native_exec_pipelines.cpp
#include "gpu/native_exec/native_executor_impl.h"
#include "gpu/native_exec/pipeline_compile_policy.h"
#include "gpu/pipeline_prewarm.h"

namespace playgta6::gpu::native_exec {

namespace {
std::atomic<uint32_t> g_active_cold_heavy{0};

bool is_hash_in_warm_list(uint64_t hash) noexcept {
    const PrewarmProvenance p = pipeline_prewarm().provenance_of(hash);
    return p == PrewarmProvenance::Prewarmed || p == PrewarmProvenance::TitleFirst ||
           p == PrewarmProvenance::QueuedUnbuilt || p == PrewarmProvenance::ModuleOnly;
}

// Executor-thread-only per-Impl starvation, deferred-summary, lane-counter, and warm-cache state (bounded).
struct ExecPipelinePolicyState {
    PipeStarvationTracker tracker;
    HotDeferredSummary hot_summary;
    BlobCacheWarmthCache warm_cache;
    PendingPipeMetaTable pending_meta;
    WarmProvenanceCache warm_provenance;
    ExecLaneCounters lanes;
    const NativeExecutor::Impl* owner = nullptr;
    uint64_t last_pump_present = UINT64_MAX;
    void ensure_lanes(const NativeExecutor::Impl& s) {
        if (lanes.ensure(s.device.Get(), s.stats.recoveries, &g_compile_pending)) {
            pending_meta.clear(); g_active_cold_heavy.store(0u, std::memory_order_relaxed);
        }
    }
};
std::unordered_map<const NativeExecutor::Impl*, ExecPipelinePolicyState> g_policy_states;
thread_local bool g_building_hot_deferred = false, g_in_pump_deferred = false, g_force_fast_sync = false;

ExecPipelinePolicyState& policy_state_for(const NativeExecutor::Impl* impl) {
    if (g_policy_states.size() >= 64 && g_policy_states.find(impl) == g_policy_states.end()) g_policy_states.clear();
    ExecPipelinePolicyState& ps = g_policy_states[impl];
    ps.owner = impl;
    return ps;
}
PipeStarvationTracker& starvation_tracker_for(const NativeExecutor::Impl* impl) { return policy_state_for(impl).tracker; }
void note_hot_deferred_dirty(const NativeExecutor::Impl* impl) { policy_state_for(impl).hot_summary.dirty = true; }

bool is_blob_cache_warm(const NativeExecutor::Impl* impl) {
    if (!impl || !impl->blob_cache_opened) return false;
    return policy_state_for(impl).warm_cache.check(NativeExecutor::Impl::now_ns(), [&] {
        const BlobCacheStats bs = impl->blob_cache.stats();
        return std::pair<uint64_t, uint64_t>{bs.hits, bs.misses};
    });
}
// A stage is verified warm once a pipeline built from it was created, in this run or in the run that wrote
// the loaded pipeline replay file: Dawn's blob cache then holds its compile. The warm list alone is no proof:
// it also lists pipelines the title asked for that never finished compiling (TitleFirst / QueuedUnbuilt), e.g.
// giants still deferred when that run ended, and trusting it let several such cold giants past the 1-slot
// cold-heavy lane at once on the next boot. Without a replay recorder (--pipeline-replay off) the warm list
// is the only evidence there is.
bool stages_verified_warm(ExecPipelinePolicyState& ps, uint64_t h0, uint64_t h1) {
    const ReplayRecorder* rec = ps.owner ? ps.owner->replay_rec.get() : nullptr;
    const auto compiled = [rec](uint64_t h) { return rec ? rec->has_pack_module(h) : is_hash_in_warm_list(h); };
    return ps.warm_provenance.check(h0, compiled) && ps.warm_provenance.check(h1, compiled);
}
uint64_t shader_wgsl_bytes(const ShaderRef& s) noexcept { return !s ? 0u : (s->worker_code_bytes ? s->worker_code_bytes : s->code.size()); }
bool capture_frame_now(const NativeExecutor::Impl& s) noexcept {
    return s.dump_wanted_now() || scheduled_capture_frame_active(s.options.screenshot_at, s.frame_count, s.scene_entered, s.scene_frames_seen, kSceneFrameBit);
}
void charge_fast_sync_dt(PipeStarvationTracker& tr, uint64_t present, uint64_t dt, uint64_t bytes, bool hot, bool capture) noexcept {
    tr.begin_frame(present);
    if (capture) tr.charge_capture_warm(dt);
    else if (hot) tr.charge_hot_fast_sync(dt);
    else tr.charge_cold_fast_sync(dt);
    if (bytes > kFastLanePrioritySmallBytes && dt >= kWarmFastSyncSlowMissNs) tr.note_slow_miss();
}

struct AsyncCompileToken {
    std::shared_ptr<std::atomic<uint32_t>> pipes_inflight, fast_lane_inflight, cold_heavy_inflight;
    std::shared_ptr<std::atomic<int64_t>> live_async;
    bool is_huge = false, is_giant = false, is_fast_lane = false, is_cold_heavy = false, log_slow = false;
    uint64_t t_start = 0, sh_hash = 0;
    const char* kind = "";
    static AsyncCompileToken begin(NativeExecutor::Impl& s, const void* state_key, uint64_t total_bytes, uint64_t h0, uint64_t h1, const char* k) {
        auto& ps = policy_state_for(&s);
        ps.ensure_lanes(s);
        const bool warm = is_blob_cache_warm(&s), vw = stages_verified_warm(ps, h0, h1);
        const bool ch = is_cold_heavy_pipeline(total_bytes, warm, vw, kColdDeferHugeBytes, kGiantShaderBytes);
        const bool fl = !ch && is_fast_lane_pipeline(total_bytes, warm, vw);
        ps.pending_meta.put(state_key, PendingPipeMeta{total_bytes, ch, fl, vw});
        if (ps.lanes.live_async) ps.lanes.live_async->fetch_add(1, std::memory_order_relaxed);
        g_compile_pending.fetch_add(1, std::memory_order_relaxed);
        g_gate.begin();
        auto pipes = s.async_pipes_counter();
        pipes->fetch_add(1u, std::memory_order_relaxed);
        const uint64_t hash = h1 ? h1 : h0;
        AsyncCompileToken tok{std::move(pipes), ps.lanes.fast_lane, ps.lanes.cold_heavy, ps.lanes.live_async,
                              total_bytes >= kHugeShaderBytes, total_bytes >= kGiantShaderBytes, fl, ch, false, 0u, hash, k};
        tok.log_slow = tok.is_huge && std::getenv("PG6_LOG_SLOW_COMPILES") != nullptr;
        if (tok.log_slow) {
            tok.t_start = NativeExecutor::Impl::now_ns();
            std::fprintf(stderr, "[slow_compile] start %s 0x%016llx (%llu KiB)\n", k, (unsigned long long)hash, (unsigned long long)(total_bytes / 1024u));
        }
        if (fl && tok.fast_lane_inflight) tok.fast_lane_inflight->fetch_add(1u, std::memory_order_relaxed);
        if (ch) {
            if (tok.cold_heavy_inflight) tok.cold_heavy_inflight->fetch_add(1u, std::memory_order_relaxed);
            g_active_cold_heavy.fetch_add(1u, std::memory_order_relaxed);
        }
        if (tok.is_huge) g_huge_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
        if (tok.is_giant) g_giant_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
        return tok;
    }
    void end(int status) const {
        release_device_async_pending(live_async, g_compile_pending);
        pipes_inflight->fetch_sub(1u, std::memory_order_relaxed);
        if (is_fast_lane && fast_lane_inflight) fast_lane_inflight->fetch_sub(1u, std::memory_order_relaxed);
        if (is_cold_heavy) {
            if (cold_heavy_inflight) cold_heavy_inflight->fetch_sub(1u, std::memory_order_relaxed);
            uint32_t cur = g_active_cold_heavy.load(std::memory_order_relaxed);
            while (cur > 0u && !g_active_cold_heavy.compare_exchange_weak(cur, cur - 1u, std::memory_order_relaxed)) {}
        }
        if (is_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
        if (is_huge) g_huge_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
        g_gate.end();
        if (log_slow)
            std::fprintf(stderr, "[slow_compile] done  %s 0x%016llx in %.1f ms (status=%d)\n", kind,
                         (unsigned long long)sh_hash, (NativeExecutor::Impl::now_ns() - t_start) / 1e6, status);
    }
};

bool wait_hard_slot(NativeExecutor::Impl& s, uint64_t max_ns) {
    return wait_for_hard_compile_slot(
        g_gate, max_ns, [&] { if (s.instance) { s.gate_events_ns = NativeExecutor::Impl::now_ns(); s.instance.ProcessEvents(); } },
        [&] { return s.lost || s.fatal || s.gpu_stall_stop.load(std::memory_order_relaxed); },
        [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }, [] { return NativeExecutor::Impl::now_ns(); });
}

bool slots_busy_for_exec(NativeExecutor::Impl& s, ExecPipelinePolicyState& ps, uint64_t bytes, bool warm_cache,
                         bool verified_warm, uint32_t pipe_cap, uint32_t giant_cap, uint32_t huge_cap) {
    ps.ensure_lanes(s);
    return compile_slots_busy_decoupled(
        bytes, warm_cache, verified_warm, g_gate.inflight(), g_gate.cap(), ps.lanes.fast_lane_count(),
        ps.lanes.cold_heavy_count(), pipe_cap, s.async_pipes_inflight_count(),
        g_giant_compiles_inflight.load(std::memory_order_relaxed), giant_cap,
        g_huge_compiles_inflight.load(std::memory_order_relaxed), huge_cap,
        kHugeShaderBytes, kColdDeferHugeBytes, kGiantShaderBytes);
}

bool arrival_compile_gated(NativeExecutor::Impl& s, ExecPipelinePolicyState& ps, bool synthetic, bool fast_sync,
                           bool any_inflight, uint64_t bytes, bool warm_cache, bool verified_warm) {
    if (fast_sync || any_inflight || !s.options.async_pipelines) return false;
    if (synthetic) {
        if (compile_gate_hard_allows_launch(g_gate.inflight(), g_gate.cap())) return false;
        ++s.stats.compile_gated;
        return true;
    }
    const uint32_t cap = effective_async_pipeline_cap_for_cache(g_gate.cap(), s.active_shader_workers(), false, warm_cache);
    const bool busy = slots_busy_for_exec(s, ps, bytes, warm_cache, verified_warm, cap, kMaxGiantCompilesInflight, 1u) ||
                      is_cold_heavy_pipeline(bytes, warm_cache, verified_warm, kColdDeferHugeBytes, kGiantShaderBytes);
    if (busy) ++s.stats.compile_gated;
    return busy;
}
}  // namespace

bool prewarm_compile_headroom() noexcept {
    return prewarm_has_compile_headroom_decoupled(
        g_gate.inflight(), g_gate.cap(), g_compile_pending.load(std::memory_order_relaxed),
        static_cast<int64_t>(NativeExecutor::Impl::kMaxShaderWorkerBacklog),
        g_active_cold_heavy.load(std::memory_order_relaxed));
}

static bool should_fast_sync_pipeline(const NativeExecutor::Impl& s, bool synthetic, uint64_t total_bytes,
                                      bool hot = false, bool verified_warm = false, bool shaders_ready = true,
                                      bool capture_frame = false) {
    auto& ps = policy_state_for(&s);
    ps.ensure_lanes(s);
    ps.tracker.begin_frame(s.stats.present_packets);
    return should_fast_sync_decoupled(
        s.options.async_pipelines, s.replaying, synthetic, hot, capture_frame, total_bytes, is_blob_cache_warm(&s),
        verified_warm, shaders_ready, ps.tracker.slow_miss_backoff(),
        g_huge_compiles_inflight.load(std::memory_order_relaxed), ps.lanes.cold_heavy_count(), g_gate.inflight(),
        g_gate.cap(), ps.tracker.cold_fast_sync_spent_ns(), ps.tracker.hot_fast_sync_spent_ns(),
        ps.tracker.capture_warm_spent_ns(), s.pipe_budget.spent(false), kHugeShaderBytes);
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
    const bool synthetic = vs && vs->hash == 0 && (!fs || fs->hash == 0);
    const uint64_t total_bytes = shader_wgsl_bytes(vs) + shader_wgsl_bytes(fs);
    auto& ps = policy_state_for(this);
    const bool warm_cache = is_blob_cache_warm(this), verified_warm = stages_verified_warm(ps, vs->hash, fs ? fs->hash : 0);
    const bool fast_sync = should_fast_sync_pipeline(*this, synthetic, total_bytes, false, verified_warm, !vs_pending && !fs_pending && !vs_inflight && !fs_inflight);
    const bool gated = arrival_compile_gated(*this, ps, synthetic, fast_sync, vs_inflight || fs_inflight, total_bytes, warm_cache, verified_warm);
    bool vs_away = vs_inflight, fs_away = fs_inflight;
    if (fast_sync) {
        if (vs_inflight) shader_here_now(vs);
        if (fs_inflight) shader_here_now(fs);
        vs_away = fs_away = false;
    } else if (!gated && !backlog_full) {
        vs_away = shader_on_worker(vs);
        fs_away = shader_on_worker(fs);
    } else {
        if (!vs_pending && !vs_inflight) shader_on_worker(vs);
        if (!fs_pending && !fs_inflight) shader_on_worker(fs);
    }
    if (!fast_sync && (vs_away || fs_away || gated || backlog_full)) {
        RenderPipelineEntry e;
        e.pending = std::make_shared<PendingPipe>(); e.deferred = true; e.deferred_id = h.id;
        e.fullscreen = std::min<uint32_t>(h.key.vertex_buffer_count, 8) == 0;
        e.vs_hash = vs->hash; e.fs_hash = fs ? fs->hash : 0;
        e.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::ReadOnlyStorage));
        e.auto_meta.gen = ++pipeline_gen_counter;
        e.perf_hash = fs && fs->hash ? fs->hash : vs->hash;
        e.quarantined_hash = quarantined_stage(fs ? fs->hash : 0, vs->hash);
        render_pipelines[h.id] = std::move(e);
        defer_pipeline(deferred_render, h.id, p, pl, std::move(vs), std::move(fs), gated);
        return true;
    }
    const uint64_t t_sync = fast_sync && !synthetic ? now_ns() : 0u;
    ScopedBoolFlag fss{g_force_fast_sync, fast_sync};
    if (!build_render_pipeline2(h, pl, *vs, fs.get())) return false;
    if (t_sync) charge_fast_sync_dt(ps.tracker, stats.present_packets, now_ns() - t_sync, total_bytes, false, false);
    keep_rebuild(h.id, h, pl, vs, fs);
    return true;
}

bool NativeExecutor::Impl::compile_gated(bool want_hot) {
    if (!options.async_pipelines) return false;
    const uint32_t pipe_cap = effective_async_pipeline_cap_for_cache(g_gate.cap(), active_shader_workers(), want_hot, is_blob_cache_warm(this));
    if (compile_gate_hard_allows_launch(g_gate.inflight(), g_gate.cap()) && !g_gate.full() && !(pipe_cap && async_pipes_inflight_count() >= pipe_cap))
        return false;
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
        const bool vw = stages_verified_warm(policy_state_for(this), vs.hash, fs ? fs->hash : 0);
        const bool fast_sync = g_force_fast_sync ||
                               should_fast_sync_pipeline(*this, vs.hash == 0 && (!fs || fs->hash == 0), total_bytes,
                                                         g_building_hot_deferred || ov != nullptr, vw, true, capture_frame_now(*this));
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

void NativeExecutor::Impl::keep_rebuild(uint32_t id, const GpuCreateRenderPipeline2Payload& h, const PlEntry* pl, const ShaderRef& vs, const ShaderRef& fs) {
    auto it = render_pipelines.find(id);
    if (it == render_pipelines.end()) return;
    auto rb = std::make_shared<PipelineRebuild>();
    rb->h = h; if (pl) rb->layout = *pl; rb->vs = vs; rb->fs = fs;
    it->second.rebuild = std::move(rb);
}

void NativeExecutor::Impl::create_render_async(const wgpu::RenderPipelineDescriptor& rd, RenderPipelineEntry* e, uint64_t total_bytes, bool fast_sync) {
    auto state = std::make_shared<PendingPipe>();
    std::shared_ptr<ReplayCapture> cap = replay_capture(&rd, nullptr);
    if (join_replay(cap, state)) { e->pending = std::move(state); ++stats.async_pipelines; return; }
    if (fast_sync) {
        const uint64_t t0 = now_ns();
        if (!created_valid([&] { SyncCompileScope compiling; e->pipeline = device.CreateRenderPipeline(&rd); })) {
            e->failed = true; e->pipeline = error_render_placeholder(); ++stats.invalid_pipelines;
        } else if (cap && replay_rec) replay_commit(*replay_rec, *cap);
        if (!is_blob_cache_warm(this)) pipe_budget.charge(false, now_ns() - t0);
        return;
    }
    wait_hard_slot(*this, kCaptureSlotWaitMaxNs);
    AsyncCompileToken tok = AsyncCompileToken::begin(*this, state.get(), total_bytes, e->vs_hash, e->fs_hash, "render");
    e->future = device.CreateRenderPipelineAsync(
        &rd, wgpu::CallbackMode::AllowProcessEvents,
        [state, rec = replay_rec, cap, tok = std::move(tok)](wgpu::CreatePipelineAsyncStatus s, wgpu::RenderPipeline pl, wgpu::StringView msg) {
            tok.end(static_cast<int>(s));
            state->done = true; state->status = s;
            if (s == wgpu::CreatePipelineAsyncStatus::Success) state->render = std::move(pl);
            else state->message = to_string(msg);
            if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
        });
    e->pending = std::move(state); ++stats.async_pipelines;
}

void NativeExecutor::Impl::create_compute_async(const wgpu::ComputePipelineDescriptor& cd, ComputePipelineEntry* e, uint64_t total_bytes, bool fast_sync) {
    auto state = std::make_shared<PendingPipe>();
    std::shared_ptr<ReplayCapture> cap = replay_capture(nullptr, &cd);
    if (join_replay(cap, state)) { e->pending = std::move(state); ++stats.async_pipelines; return; }
    if (fast_sync) {
        const uint64_t t0 = now_ns();
        if (!created_valid([&] { SyncCompileScope compiling; e->pipeline = device.CreateComputePipeline(&cd); })) {
            e->failed = true; e->pipeline = error_compute_placeholder(); ++stats.invalid_pipelines;
        } else if (cap && replay_rec) replay_commit(*replay_rec, *cap);
        if (!is_blob_cache_warm(this)) pipe_budget.charge(false, now_ns() - t0);
        return;
    }
    wait_hard_slot(*this, kCaptureSlotWaitMaxNs);
    AsyncCompileToken tok = AsyncCompileToken::begin(*this, state.get(), total_bytes, e->vs_hash, 0, "compute");
    e->future = device.CreateComputePipelineAsync(
        &cd, wgpu::CallbackMode::AllowProcessEvents,
        [state, rec = replay_rec, cap, tok = std::move(tok)](wgpu::CreatePipelineAsyncStatus s, wgpu::ComputePipeline pl, wgpu::StringView msg) {
            tok.end(static_cast<int>(s));
            state->done = true; state->status = s;
            if (s == wgpu::CreatePipelineAsyncStatus::Success) state->compute = std::move(pl);
            else state->message = to_string(msg);
            if (s == wgpu::CreatePipelineAsyncStatus::Success && cap) replay_commit(*rec, *cap);
        });
    e->pending = std::move(state); ++stats.async_pipelines;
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
    const uint64_t t_start = timeout_ns == kPipeWaitUnlimited ? 0u : now_ns();
    if (!ready()) {
        if (timeout_ns == 0) return false;
        const uint64_t t0 = now_ns();
        ++stats.shader_async_waits;
        const bool ok = wait_shader_workers_pumping(ready, timeout_ns);
        stats.shader_async_wait_ns += now_ns() - t0;
        if (!ok) return false;
    }
    const uint64_t rem = timeout_ns == kPipeWaitUnlimited ? kCaptureSlotWaitMaxNs : (now_ns() - t_start >= timeout_ns ? 0u : timeout_ns - (now_ns() - t_start));
    if (!wait_hard_slot(*this, rem) && timeout_ns != kPipeWaitUnlimited) return false;
    build_deferred(compute, slot.deferred_id, true);
    return true;
}

// Budgeted (the frame's pipeline wait budget, as for a still-compiling pipeline): false = the
// shaders are not ready in time; the caller drops the draw / dispatch and counts it.
bool NativeExecutor::Impl::settle_budgeted(const AsyncSlot& slot) {
    if (!slot.deferred) return true;
    auto& ps = policy_state_for(this);
    PipeStarvationTracker& tracker = ps.tracker;
    tracker.begin_frame(stats.present_packets);
    const bool priority_slot = slot.fullscreen || slot.mesh_output, dump_active = dump_wanted_now();
    const bool shot_active = scheduled_capture_frame_active(options.screenshot_at, frame_count, scene_entered, scene_frames_seen, kSceneFrameBit);
    const bool capture_frame = dump_active || shot_active;
    const uint64_t allow = pipe_budget.allowance(priority_slot), def_key = deferred_slot_track_key(slot.deferred_compute, slot.deferred_id);
    auto& dm = slot.deferred_compute ? deferred_compute : deferred_render;
    auto dit = dm.find(slot.deferred_id);
    const uint64_t total_bytes = dit != dm.end() ? (shader_wgsl_bytes(dit->second.a) + shader_wgsl_bytes(dit->second.b)) : 0u;
    const bool synthetic = dit != dm.end() && (!dit->second.a || dit->second.a->hash == 0) && (!dit->second.b || dit->second.b->hash == 0);
    const bool warm_cache = is_blob_cache_warm(this);
    const bool verified_warm = dit != dm.end() && stages_verified_warm(ps, dit->second.a ? dit->second.a->hash : 0, dit->second.b ? dit->second.b->hash : 0);
    const bool is_cold_giant = !synthetic && is_cold_heavy_pipeline(total_bytes, warm_cache, verified_warm, kColdDeferHugeBytes, kGiantShaderBytes);
    const bool shaders_ready = dit != dm.end() && shader_ready_for_deferred(dit->second.a) && shader_ready_for_deferred(dit->second.b);
    const PipeWaitDecision wd = decide_pipe_wait_classified(
        dump_active, shot_active, is_cold_giant, tracker.capture_budgets(), priority_slot, allow,
        pipe_budget.spent(priority_slot), true, 0u, tracker.skipped_frames(def_key), tracker.rescue_spent_ns());
    bool fast_hot_sync = dit != dm.end() && (synthetic || should_fast_sync_pipeline(*this, false, total_bytes, true, verified_warm, shaders_ready, capture_frame));
    if (dit != dm.end()) {
        if (!dit->second.hot) { dit->second.hot = true; deferred_pump_dirty = true; note_hot_deferred_dirty(this); }
        dit->second.hot_hits += 1u + tracker.skipped_frames(def_key);
        if ((dit->second.a && dit->second.a->pending) || (dit->second.b && dit->second.b->pending)) deferred_has_pending_shaders = true;
    }
    HotDeferredSummary& hdc = ps.hot_summary;
    refresh_hot_deferred_summary(hdc, deferred_render, deferred_compute, kHugeShaderBytes, kGiantShaderBytes, shader_wgsl_bytes);
    const uint32_t gate_cap = g_gate.cap();
    const uint32_t hot_pipe_cap = effective_async_pipeline_cap(gate_cap, active_shader_workers(), true);
    const uint32_t giant_cap = effective_hot_giant_cap_for_cache(hdc.has_hot_sub_giant, gate_cap, warm_cache);
    const uint32_t huge_cap = effective_hot_huge_cap_for_cache(hdc.has_hot_small, gate_cap, warm_cache);
    auto compile_slots_busy = [&](uint64_t b) { return slots_busy_for_exec(*this, ps, b, warm_cache, verified_warm, hot_pipe_cap, giant_cap, huge_cap); };
    auto fail_settle = [&]() -> bool {
        tracker.note_skip(def_key, stats.present_packets);
        tracker.note_settle_fail(def_key, stats.present_packets, g_gate.ended(), shader_workers.completed());
        return false;
    };
    auto pump_events_and_deferred = [&]() {
        if (instance) { gate_events_ns = now_ns(); instance.ProcessEvents(); }
        if (!g_in_pump_deferred && (g_gate.ended() != deferred_seen_ended || shader_workers.completed() != deferred_seen_completed)) pump_deferred();
    };
    auto stop_wait = [&]() { return lost || fatal || gpu_stall_stop.load(std::memory_order_relaxed); };
    auto kick_pair = [&](const ShaderRef& sa, const ShaderRef& sb) {
        bool k = false;
        if (use_shader_workers) {
            if (sa && sa->pending) k |= shader_on_worker(sa, true);
            if (sb && sb->pending) k |= shader_on_worker(sb, true);
        }
        return k;
    };
    const bool bounded = !fast_hot_sync && !wd.sync_required && allow != kPipeWaitUnlimited;
    const auto hard_blocked = [&] { return !fast_hot_sync && !compile_gate_hard_allows_launch(g_gate.inflight(), gate_cap); };
    const uint64_t slot_wait = wd.slot_wait_ns > 0u ? wd.slot_wait_ns : (wd.mode == PipeWaitMode::Normal ? wd.wait_ns : 0u);
    if ((bounded || slot_wait > 0u || hard_blocked()) && compile_slots_busy(total_bytes)) {
        if (slot_wait > 0u) {
            if (dit != dm.end()) kick_pair(dit->second.a, dit->second.b);
            const uint64_t waited = run_bounded_wait_slices(
                slot_wait, kSlotPollSliceMs * 1000000ull,
                [&] { return dm.find(slot.deferred_id) == dm.end() || !compile_slots_busy(total_bytes); }, stop_wait,
                [&](uint64_t) {
                    pump_events_and_deferred();
                    if (dm.find(slot.deferred_id) != dm.end() && compile_slots_busy(total_bytes))
                        std::this_thread::sleep_for(std::chrono::milliseconds(kSlotPollSliceMs));
                },
                [] { return now_ns(); });
            charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, waited);
            dit = dm.find(slot.deferred_id);
        } else if (instance && (hard_blocked() || now_ns() - gate_events_ns >= 2000000ull)) {
            pump_events_and_deferred();
            dit = dm.find(slot.deferred_id);
        }
        if (dit == dm.end()) { tracker.erase(def_key); return true; }
        if (compile_slots_busy(total_bytes) && (hard_blocked() || !capture_frame || is_cold_giant || !compile_gate_allows_launch(g_gate.inflight(), gate_cap) || stop_wait())) {
            if ((total_bytes < kGiantShaderBytes || can_prepare_hot_giant_shader(hdc.prepared_hot_giants, false)) &&
                kick_pair(dit->second.a, dit->second.b) && total_bytes >= kGiantShaderBytes) note_hot_deferred_dirty(this);
            return fail_settle();
        }
    }
    if (dit == dm.end()) return settle(slot, wd.sync_required ? wd.wait_ns : allow);
    const ShaderRef a = dit->second.a, b = dit->second.b;
    const uint64_t t0 = now_ns();
    if (fast_hot_sync && total_bytes < kFastLaneSmallBytes) {
        auto queued_done = [&] { return (!a || !a->queued || shader_ready(a)) && (!b || !b->queued || shader_ready(b)); };
        if (!queued_done()) {
            ++stats.shader_async_waits;
            const bool ok = wait_shader_workers_pumping(queued_done, capture_frame ? kCaptureWarmPipeWaitMaxNs : kWarmSmallShaderWaitNs);
            const uint64_t dt = now_ns() - t0;
            stats.shader_async_wait_ns += dt;
            if (!ok) { charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, false, dt); return fail_settle(); }
        }
        if (a && a->queued) account_worker_shader(*a);
        if (b && b->queued) account_worker_shader(*b);
    } else {
        kick_pair(a, b);
        auto ready = [&] { return shader_ready_for_deferred(a) && shader_ready_for_deferred(b); };
        const uint64_t shader_wait = wd.sync_required ? wd.wait_ns : (wd.mode != PipeWaitMode::Normal ? wd.wait_ns : allow);
        if (!ready()) {
            if (shader_wait == 0) return fail_settle();
            ++stats.shader_async_waits;
            const bool ok = wait_shader_workers_pumping(ready, shader_wait);
            const uint64_t dt = now_ns() - t0;
            stats.shader_async_wait_ns += dt;
            if (!ok) { charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, dt); return fail_settle(); }
            if (!fast_hot_sync) fast_hot_sync = should_fast_sync_pipeline(*this, false, total_bytes, true, verified_warm, true, capture_frame);
            const auto post_blocked = [&] {
                return !fast_hot_sync && (hard_blocked() || (bounded && compile_slots_busy(total_bytes)) || (is_cold_giant && !compile_gate_allows_launch(g_gate.inflight(), gate_cap)));
            };
            if (post_blocked()) {
                if (slot_wait > 0u) {
                    const uint64_t elapsed = now_ns() - t0;
                    if (elapsed < slot_wait) {
                        const uint64_t waited = run_bounded_wait_slices(
                            slot_wait - elapsed, kSlotPollSliceMs * 1000000ull,
                            [&] { return dm.find(slot.deferred_id) == dm.end() || !post_blocked(); }, stop_wait,
                            [&](uint64_t) {
                                pump_events_and_deferred();
                                if (dm.find(slot.deferred_id) != dm.end() && post_blocked())
                                    std::this_thread::sleep_for(std::chrono::milliseconds(kSlotPollSliceMs));
                            },
                            [] { return now_ns(); });
                        charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, waited);
                    }
                } else {
                    pump_events_and_deferred();
                }
                if (dm.find(slot.deferred_id) == dm.end()) { tracker.erase(def_key); return true; }
                if (post_blocked()) { charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, now_ns() - t0); return fail_settle(); }
            }
        }
    }
    if (hard_blocked()) return fail_settle();
    { ScopedBoolFlag fss{g_force_fast_sync, fast_hot_sync}; build_deferred(slot.deferred_compute, slot.deferred_id, wd.sync_required || !bounded); }
    tracker.erase(def_key);
    const uint64_t dt = now_ns() - t0;
    if (fast_hot_sync && !synthetic) charge_fast_sync_dt(tracker, stats.present_packets, dt, total_bytes, true, capture_frame);
    else charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, dt);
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
    ScopedBoolFlag hot_scope{g_building_hot_deferred, d.hot};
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
    auto mark_failed = [](auto& map, uint32_t pid, auto placeholder) {
        if (auto e = map.find(pid); e != map.end()) {
            e->second.deferred = false;
            e->second.pending.reset();
            e->second.failed = true;
            e->second.pipeline = placeholder;
        }
    };
    if (compute) mark_failed(compute_pipelines, id, make_error_compute_pipeline());
    else mark_failed(render_pipelines, id, make_error_render_pipeline());
}

// Between packets: builds the deferred pipelines whose shaders finished while a compile slot is free
// (compile_cap_model.h), so Dawn starts compiling them ahead of first use. Cheap when no worker and no
// compile finished anything since the last call.
void NativeExecutor::Impl::pump_deferred() {
    if (g_in_pump_deferred) return;
    ScopedBoolFlag pump_guard{g_in_pump_deferred, true};
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecPipeline);
    drain_worker_errors();
    if (drain_completed_worker_shaders() > 0) evict_cold_shader_modules();
    if (deferred_render.empty() && deferred_compute.empty()) return;
    if (instance) {  // prompt delivery of finished async pipeline callbacks frees g_gate slots
        const uint64_t t = now_ns();
        if (t - gate_events_ns >= 2000000ull) { gate_events_ns = t; instance.ProcessEvents(); }
    }
    auto& ps = policy_state_for(this);
    const uint64_t done = shader_workers.completed(), ended = g_gate.ended();
    const bool new_frame = ps.last_pump_present != stats.present_packets;
    if (!deferred_pump_dirty && !new_frame && done == deferred_seen_completed && ended == deferred_seen_ended) return;
    deferred_pump_dirty = false; deferred_seen_completed = done; deferred_seen_ended = ended;
    ps.last_pump_present = stats.present_packets;
    std::vector<DeferredCand> cands;
    bool hot_fast_remaining = false, hot_heavy_remaining = false;
    const uint32_t gate_cap = g_gate.cap(), workers = active_shader_workers();
    const bool warm_cache = is_blob_cache_warm(this), capture_now = capture_frame_now(*this);
    PipeStarvationTracker& tracker = ps.tracker;
    tracker.begin_frame(stats.present_packets);
    for (int prio = 0; prio < 2; ++prio) {
        const bool want_hot = (prio == 0);
        if (!want_hot && hot_fast_remaining) break;
        const uint32_t pipe_cap = effective_deferred_drain_pipe_cap(gate_cap, workers, want_hot, warm_cache, scene_entered);
        cands.clear();
        bool any_hot_sub_giant = false, any_hot_small = false;
        const bool allow_cold_heavy = cold_heavy_pipeline_allowed(hot_fast_remaining, hot_heavy_remaining);
        for (int kind = 0; kind < 2; ++kind) {
            const bool is_compute = (kind == 1);
            const auto& m = is_compute ? deferred_compute : deferred_render;
            for (const auto& [id, d] : m) {
                if (d.hot != want_hot) continue;
                const uint64_t bytes = shader_wgsl_bytes(d.a) + shader_wgsl_bytes(d.b);
                if (want_hot) { any_hot_sub_giant |= bytes < kGiantShaderBytes; any_hot_small |= bytes < kHugeShaderBytes; }
                if (!shader_ready_for_deferred(d.a) || !shader_ready_for_deferred(d.b)) {
                    if (want_hot) (bytes < kColdDeferHugeBytes ? hot_fast_remaining : hot_heavy_remaining) = true;
                    continue;
                }
                const bool verified_warm = stages_verified_warm(ps, d.a ? d.a->hash : 0, d.b ? d.b->hash : 0);
                if (!want_hot && !allow_cold_heavy && !is_fast_lane_pipeline(bytes, warm_cache, verified_warm)) continue;
                bool mesh_out = false, fullscr = false;
                if (is_compute) {
                    if (auto cit = compute_pipelines.find(id); cit != compute_pipelines.end()) mesh_out = cit->second.mesh_output;
                } else if (auto rit = render_pipelines.find(id); rit != render_pipelines.end()) {
                    mesh_out = rit->second.mesh_output; fullscr = rit->second.fullscreen;
                }
                const uint32_t skips = want_hot ? tracker.skipped_frames(deferred_slot_track_key(is_compute, id)) : 0u;
                cands.push_back({bytes, d.hot_hits, is_compute, id, skips, mesh_out, fullscr, verified_warm});
            }
        }
        sort_deferred_candidates_v2(cands, want_hot, warm_cache, kHugeShaderBytes);
        const uint32_t giant_cap = want_hot ? effective_hot_giant_cap_for_cache(any_hot_sub_giant, gate_cap, warm_cache)
                                            : effective_cold_giant_cap_for_cache(allow_cold_heavy, gate_cap, warm_cache);
        const uint32_t huge_cap = want_hot ? effective_hot_huge_cap_for_cache(any_hot_small, gate_cap, warm_cache)
                                           : effective_cold_huge_cap_for_cache(allow_cold_heavy, gate_cap, warm_cache);
        size_t ch_built = cands.size();
        if (want_hot || allow_cold_heavy) {
            ps.ensure_lanes(*this);
            const size_t ch_idx = pick_deferred_drain_cold_heavy_candidate(
                cands, want_hot, warm_cache, ps.lanes.cold_heavy_count(), g_giant_compiles_inflight.load(std::memory_order_relaxed),
                giant_cap, g_huge_compiles_inflight.load(std::memory_order_relaxed), huge_cap, pipe_cap, async_pipes_inflight_count(),
                g_gate.inflight(), gate_cap, kHugeShaderBytes, kColdDeferHugeBytes, kGiantShaderBytes);
            if (ch_idx < cands.size()) { build_deferred(cands[ch_idx].compute, cands[ch_idx].id); ch_built = ch_idx; }
        }
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (ci == ch_built) continue;
            const auto& c = cands[ci];
            const bool cap_fs = want_hot && capture_now;
            const bool can_fast_sync = should_fast_sync_pipeline(*this, false, c.bytes, want_hot, c.verified_warm, true, cap_fs);
            if (!can_fast_sync && slots_busy_for_exec(*this, ps, c.bytes, warm_cache, c.verified_warm, pipe_cap, giant_cap, huge_cap)) {
                if (want_hot) (c.bytes < kColdDeferHugeBytes ? hot_fast_remaining : hot_heavy_remaining) = true;
                continue;  // never let a blocked cold giant stop smaller/fast-lane candidates behind it
            }
            const uint64_t t_fs = can_fast_sync ? now_ns() : 0u;
            ScopedBoolFlag fss{g_force_fast_sync, can_fast_sync};
            build_deferred(c.compute, c.id);
            if (t_fs) charge_fast_sync_dt(tracker, stats.present_packets, now_ns() - t_fs, c.bytes, want_hot, cap_fs);
        }
    }
    kick_deferred_shaders();
    evict_cold_shader_modules();
}

// Waits for the entry's compile within the frame's wait budget (pipe_budget_model.h); true once it
// finished. A pipeline built ahead of use is already done and costs nothing here. False: still
// compiling past the budget, the caller skips the draw / dispatch (the compile keeps running).
bool NativeExecutor::Impl::await_pipe(const AsyncSlot& slot) {
    PipeStarvationTracker& tracker = starvation_tracker_for(this);
    tracker.begin_frame(stats.present_packets);
    if (instance && now_ns() - gate_events_ns >= 2000000ull) {
        gate_events_ns = now_ns(); instance.ProcessEvents();
        if (!g_in_pump_deferred && (g_gate.ended() != deferred_seen_ended || shader_workers.completed() != deferred_seen_completed)) pump_deferred();
    }
    if (slot.deferred) {
        const uint64_t dk = deferred_slot_track_key(slot.deferred_compute, slot.deferred_id);
        if (tracker.is_recent_settle_fail(dk, stats.present_packets, g_gate.ended(), shader_workers.completed())) {
            auto& dm = slot.deferred_compute ? deferred_compute : deferred_render;
            if (auto dit = dm.find(slot.deferred_id); dit != dm.end() && dit->second.hot_hits < UINT32_MAX) ++dit->second.hot_hits;
            return false;
        }
        if (!settle_budgeted(slot)) return false;
    }
    if (!slot.pending) return true;  // already built synchronously or failed: resolve() hands out nothing
    auto& ps = policy_state_for(this);
    const uint64_t pkey = pending_pipe_track_key(slot.pending.get());
    if (slot.pending->ready()) {
        tracker.erase(pkey);
        ps.pending_meta.erase(slot.pending.get());
        return true;
    }
    const PendingPipeMeta* pm = ps.pending_meta.find(slot.pending.get());
    const bool is_cold_giant = pm ? pm->cold_heavy : false;
    const uint32_t prior_timeouts = tracker.wait_timeouts(pkey);
    const bool dump_active = dump_wanted_now();
    const bool shot_active = scheduled_capture_frame_active(options.screenshot_at, frame_count, scene_entered,
                                                            scene_frames_seen, kSceneFrameBit);
    const bool priority_slot = slot.fullscreen || slot.mesh_output;
    const uint64_t allow = pipe_budget.allowance(priority_slot);
    const bool others_waiting = !deferred_render.empty() || !deferred_compute.empty() ||
                                g_compile_pending.load(std::memory_order_relaxed) > 1u;
    const PipeWaitDecision wd = decide_pipe_wait_classified(
        dump_active, shot_active, is_cold_giant, tracker.capture_budgets(), priority_slot, allow,
        pipe_budget.spent(priority_slot), others_waiting, prior_timeouts, tracker.skipped_frames(pkey),
        tracker.rescue_spent_ns());
    if (wd.wait_ns == 0) {
        tracker.note_skip(pkey, stats.present_packets);
        return false;
    }
    ++stats.async_pipeline_waits;
    uint64_t dt = 0;
    if (wd.mode == PipeWaitMode::Normal) {
        const uint64_t t0 = now_ns();
        wait_slot(slot, wd.wait_ns);
        if (!slot.pending->ready() && instance) instance.ProcessEvents();
        dt = now_ns() - t0;
    } else {
        dt = run_bounded_wait_slices(
            wd.wait_ns, kSyncPollSliceNs, [&] { return slot.pending->ready(); },
            [&] { return lost || fatal || gpu_stall_stop.load(std::memory_order_relaxed); },
            [&](uint64_t slice) {
                wait_slot(slot, slice);
                if (!slot.pending->ready() && instance) instance.ProcessEvents();
                if (!slot.pending->ready() && !g_in_pump_deferred &&
                    (g_gate.ended() != deferred_seen_ended || shader_workers.completed() != deferred_seen_completed))
                    pump_deferred();
            },
            [] { return now_ns(); });
    }
    stats.async_pipeline_wait_ns += dt;
    charge_wait_decision_classified(wd.mode, pipe_budget, tracker, priority_slot, is_cold_giant, dt);
    if (slot.pending->ready()) {
        tracker.erase(pkey);
        ps.pending_meta.erase(slot.pending.get());
        return true;
    }
    tracker.note_timeout(pkey);
    tracker.note_skip(pkey, stats.present_packets);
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
    if (dump_wanted_now() && dump_work.size() < 2000) { const uint32_t after = static_cast<uint32_t>(dump_passes.size()); const std::string t = pending_skip_work_text(hash, dispatch); if (!dump_work.empty() && dump_work.back().after == after && dump_work.back().text == t) ++dump_work.back().repeat; else dump_work.push_back(DumpWork{after, t, 1}); }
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
    ct.format = wgpu::TextureFormat::RGBA8Unorm; ct.writeMask = wgpu::ColorWriteMask::None;
    wgpu::FragmentState fsd{};
    fsd.module = error_vertex_module; fsd.entryPoint = {"fs_main", WGPU_STRLEN}; fsd.targetCount = 1; fsd.targets = &ct;
    wgpu::RenderPipelineDescriptor d{};
    d.vertex.module = error_vertex_module; d.vertex.entryPoint = {"vs_main", WGPU_STRLEN}; d.fragment = &fsd;
    error_render_pipe = device.CreateRenderPipeline(&d);
    return error_render_pipe;
}
wgpu::RenderPipeline NativeExecutor::Impl::make_error_render_pipeline() { return error_render_placeholder(); }

wgpu::ComputePipeline NativeExecutor::Impl::error_compute_placeholder() {
    if (error_compute_pipe) return error_compute_pipe;
    if (!error_compute_module) error_compute_module = make_module("@compute @workgroup_size(1) fn cs_main() {}\n");
    wgpu::ComputePipelineDescriptor d{};
    d.compute.module = error_compute_module; d.compute.entryPoint = {"cs_main", WGPU_STRLEN};
    error_compute_pipe = device.CreateComputePipeline(&d);
    return error_compute_pipe;
}
wgpu::ComputePipeline NativeExecutor::Impl::make_error_compute_pipeline() { return error_compute_placeholder(); }

const wgpu::RenderPipeline& NativeExecutor::Impl::resolve(const RenderPipelineEntry& e) {
    if (e.pending) {
        auto& ps = policy_state_for(this);
        ps.tracker.erase(pending_pipe_track_key(e.pending.get()));
        ps.pending_meta.erase(e.pending.get());
        await_pipe_forever(e);
        if (!e.pending) return e.pipeline;
        if (e.pending->render) e.pipeline = e.pending->render;
        else { pipe_failed(*e.pending, "render", e); e.pipeline = make_error_render_pipeline(); }
        e.pending.reset();
    }
    return e.pipeline;
}

void NativeExecutor::Impl::note_pipe_use(const AsyncSlot& e) { e.use_last = stats.present_packets + 1; ++e.use_count; }

const wgpu::RenderPipeline* NativeExecutor::Impl::resolve_budgeted(const RenderPipelineEntry& e) {
    note_pipe_use(e);
    if (e.pending && !await_pipe(e)) return nullptr;
    const wgpu::RenderPipeline& p = resolve(e);
    return e.failed ? nullptr : &p;
}

const wgpu::ComputePipeline* NativeExecutor::Impl::resolve_budgeted(const ComputePipelineEntry& e) {
    note_pipe_use(e);
    if (e.pending && !await_pipe(e)) return nullptr;
    const wgpu::ComputePipeline& p = resolve(e);
    return e.failed ? nullptr : &p;
}

const wgpu::ComputePipeline& NativeExecutor::Impl::resolve(const ComputePipelineEntry& e) {
    if (e.pending) {
        auto& ps = policy_state_for(this);
        ps.tracker.erase(pending_pipe_track_key(e.pending.get()));
        ps.pending_meta.erase(e.pending.get());
        await_pipe_forever(e);
        if (!e.pending) return e.pipeline;
        if (e.pending->compute) e.pipeline = e.pending->compute;
        else { pipe_failed(*e.pending, "compute", e); e.pipeline = make_error_compute_pipeline(); }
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
    auto& ps = policy_state_for(this);
    const bool warm_cache = is_blob_cache_warm(this), verified_warm = stages_verified_warm(ps, cs->hash, 0);
    const bool fast_sync = should_fast_sync_pipeline(*this, synthetic, cs_bytes, false, verified_warm, !cs_pending && !cs_inflight);
    const bool gated = arrival_compile_gated(*this, ps, synthetic, fast_sync, cs_inflight, cs_bytes, warm_cache, verified_warm);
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
        ce.pending = std::make_shared<PendingPipe>(); ce.deferred = true; ce.deferred_id = h.id; ce.deferred_compute = true;
        ce.vs_hash = cs->hash;
        ce.mesh_output = pl && binds_mesh_output(pl->entry_groups, static_cast<uint8_t>(GpuBufferBindingType::Storage));
        compute_pipelines[h.id] = std::move(ce);
        compute_meta.erase(h.id);
        note_compute_hash(h.id, *cs);
        defer_pipeline(deferred_compute, h.id, p, pl, std::move(cs), nullptr, gated);
        return true;
    }
    const uint64_t t_sync = fast_sync && !synthetic ? now_ns() : 0u;
    ScopedBoolFlag fss{g_force_fast_sync, fast_sync};
    const bool ok = build_compute_pipeline2(h, pl, *cs);
    if (t_sync) charge_fast_sync_dt(ps.tracker, stats.present_packets, now_ns() - t_sync, cs_bytes, false, false);
    return ok;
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
    std::string cs_label;
    if (cs.hash != 0) {
        cs_label = "cs:" + hash_hex(cs.hash) + ":" + std::to_string(cs.worker_code_bytes ? cs.worker_code_bytes : cs.code.size());
    } else {
        std::string head = cs.code.substr(0, std::min<size_t>(48, cs.code.size()));
        for (char& ch : head) {
            if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
        }
        cs_label = "cs:synth:" + std::to_string(cs.code.size()) + ":" + head;
    }
    cd.label = {cs_label.data(), cs_label.size()};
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
        const bool vw = stages_verified_warm(policy_state_for(this), cs.hash, 0);
        const bool fast_sync = g_force_fast_sync ||
                               should_fast_sync_pipeline(*this, cs.hash == 0, cs_bytes, g_building_hot_deferred, vw, true, capture_frame_now(*this));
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
