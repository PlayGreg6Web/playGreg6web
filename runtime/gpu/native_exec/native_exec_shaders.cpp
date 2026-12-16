// NativeExecutor::Impl translation unit: native_exec_shaders.cpp
#include "gpu/native_exec/native_executor_impl.h"
#include "gpu/native_exec/pipeline_compile_policy.h"

namespace playgta6::gpu::native_exec {

void NativeExecutor::Impl::note_compute_hash(uint32_t id, const ShaderEntry& cs) {
    compute_hash[id] = cs.hash;
    if (cs.hash) compute_inline_hash.erase(id);
    else compute_inline_hash[id] = cs.reflect_hash;
}

bool NativeExecutor::Impl::load_pack(const std::string& path, std::string* error) {
    auto p = std::make_unique<WgslPack>();
    if (!p->load(path, error)) return false;
    replay_end();  // the builders read the old pack
    pack = std::move(p);
    replay_begin();
    // The boot orchestrator's deriveReflectionSidecarUrl: `<pack>.reflect.json`, optional.
    std::error_code ec;
    const std::string sidecar = path + ".reflect.json";
    if (std::filesystem::is_regular_file(sidecar, ec)) {
        std::string rerr;
        if (!load_reflection_file(sidecar, &rerr)) note_reflection_load_error(sidecar, rerr);
    }
    // Optional compact FSSM inter-stage sidecar (`<pack>.interstage.json`, #2085 / #2242).
    ec.clear();
    const std::string interstage = path + ".interstage.json";
    if (std::filesystem::is_regular_file(interstage, ec)) {
        std::string ierr;
        if (!load_reflection_file(interstage, &ierr)) note_reflection_load_error(interstage, ierr);
    }
    return true;
}

// A rejected pack sidecar registers nothing, so every pipeline of the pack falls back to layout:'auto':
// keep the loader's message (the first one in stats_json, the latest in last_reflection_error) and log it.
void NativeExecutor::Impl::note_reflection_load_error(const std::string& path, const std::string& err) {
    const std::string text = path + ": " + err;
    stats.last_reflection_error = text;
    if (stats.reflection_load_error.empty()) stats.reflection_load_error = text;
    std::fprintf(stderr, "[native_exec] reflection sidecar rejected: %s\n", text.c_str());
}

bool NativeExecutor::Impl::load_reflection_text(const std::string& text, std::string* error) {
    const std::string err = reflection.load(text);
    stats.reflection_shaders = reflection.shader_count();
    stats.reflection_interstage_stages = reflection.interstage_stage_count();
    if (!err.empty()) {
        ++stats.reflection_load_errors;
        stats.last_reflection_error = err;
        if (error) *error = err;
        return false;
    }
    ++stats.reflection_documents;
    return true;
}

bool NativeExecutor::Impl::load_reflection_file(const std::string& path, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ++stats.reflection_load_errors;
        if (error) *error = "cannot open the reflection document";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return load_reflection_text(ss.str(), error);
}

// _resolveShaderReflection: the registry record of a shader by its hash, then by "<stage>:<entry>".
// (`registerShaderReflectionKey` has no native producer, so no explicit key.)
const reflect::StageRecord* NativeExecutor::Impl::resolve_shader_reflection(const ShaderEntry& e, const char* stage_name) {
    if (reflection.shader_count() == 0) return nullptr;
    if (const auto* r = reflection.lookup_hash(e.reflect_hash)) return r;
    if (e.explicit_ep && !e.explicit_ep->empty())
        if (const auto* r = reflection.lookup_name(std::string(stage_name) + ":" + *e.explicit_ep)) return r;
    return nullptr;
}

void NativeExecutor::Impl::create_shader_module(const Packet& p) {
    const auto h = read_payload<GpuCreateShaderModulePayload>(p);
    replay_forget_id(h.id);
    shader_module_lru.erase(h.id);
    if (uint64_t{16} + h.code_len > p.payload_bytes) {
        ++stats.op_errors;  // truncated payload
        return;
    }
    const std::string raw(reinterpret_cast<const char*>(p.payload) + 16, h.code_len);
    const std::string_view trimmed = trim_view(raw);
    std::string code = raw;
    uint64_t shader_hash = 0;
    const uint64_t text_hash = reflect::fnv1a64(raw);
    if (trimmed.empty()) {
        // The worker looks up a synthetic `empty:<stage>:<id>` hash, which no pack holds: the empty
        // text compiles as an (empty) module.
    } else if (auto hash = parse_hash_only_shader_payload(trimmed)) {
        shader_hash = *hash;
        if (pack && pack->has(*hash)) {
            ++stats.shader_pack_hits;
            auto e = std::make_shared<ShaderEntry>();
            e->id = h.id;
            e->stage = h.stage;
            e->hash = shader_hash;
            e->reflect_hash = shader_hash;
            e->worker_code_bytes = pack->entry_length(shader_hash);
            e->pending = true;
            shaders[h.id] = std::move(e);
            ++stats.shader_modules;
            return;
        } else {
            ++stats.shader_pack_misses;  // the hash text itself is compiled (and rejected)
        }
    } else if (auto shifted = parse_shifted_pack_shader_payload(trimmed)) {
        shader_hash = shifted->hash;
        if (pack && pack->has(shifted->hash)) {
            ++stats.shader_pack_hits;
            ++stats.shader_binding_shifted;
            auto e = std::make_shared<ShaderEntry>();
            e->id = h.id;
            e->stage = h.stage;
            e->hash = shader_hash;
            // Not the pack hash: a reflection document for the pack shader numbers its bindings as packed.
            e->reflect_hash = text_hash;
            e->group0_binding_shift = shifted->group0_binding_shift;
            e->worker_code_bytes = pack->entry_length(shader_hash);
            e->pending = true;
            shaders[h.id] = std::move(e);
            ++stats.shader_modules;
            return;
        }
        ++stats.shader_pack_misses;
    }
    const char* stage_name = h.stage == 0 ? "vertex" : h.stage == 1 ? "fragment" : h.stage == 2 ? "compute" : "";
    auto e = std::make_shared<ShaderEntry>();
    e->id = h.id;
    e->stage = h.stage;
    e->hash = shader_hash;
    e->reflect_hash = text_hash;
    if (h.stage == 2 && !shader_hash && !trimmed.empty() && inline_sigs.size() < kMaxInlineSigs)
        inline_sigs.try_emplace(text_hash, inline_wgsl_signature(raw));
    maybe_inject_rt_bvh_prelude(code, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &code);
    e->explicit_ep = extract_wgsl_entry_point(code, stage_name);
    e->module = make_module(code);
    e->code = std::move(code);
    shaders[h.id] = std::move(e);
    ++stats.shader_modules;
}

// The WGSL a title module is created from (shader_text_model.h, strip_wgsl_indent); PG6_WGSL_KEEP_INDENT=1
// hands Dawn the text unchanged (A/B).
std::string NativeExecutor::Impl::dawn_wgsl(std::string_view text) {
    static const bool keep = [] {
        const char* v = std::getenv("PG6_WGSL_KEEP_INDENT");
        return v != nullptr && *v != '\0' && *v != '0';
    }();
    const std::string normalized = keep ? std::string(text) : strip_wgsl_indent(text);
    return ensure_subgroup_uniformity_diagnostic(normalized);
}

// Shader worker job (any thread but the executor's): everything ensure_shader() and the pipeline
// builders would do with the WGSL text, so the executor only picks up the results. Touches only
// the entry (owned by the worker until `ready`), the pack (locked reads) and the device (thread-safe
// with ImplicitDeviceSynchronization).
// A pack shader's WGSL text (renumbered when the entry asks for it, with the RT BVH prelude
// prepended when required), nullopt when the pack has none.
std::optional<std::string> NativeExecutor::Impl::pack_text(const std::shared_ptr<WgslPack>& pk, const ShaderEntry& e) {
    std::optional<std::string> hit = pk ? pk->get(e.hash) : std::nullopt;
    if (hit && !hit->empty()) {
        if (e.group0_binding_shift != 0) {
            *hit = shift_wgsl_group0_bindings(*hit, e.group0_binding_shift);
        }
        maybe_inject_rt_bvh_prelude(*hit, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &*hit);
    }
    return hit;
}

void NativeExecutor::Impl::materialize_on_worker(const wgpu::Device& device, const std::shared_ptr<WgslPack>& pk, ShaderEntry& e) {
    shader_worker_tls() = true;
    std::optional<std::string> hit = pack_text(pk, e);
    if (hit && !hit->empty()) {
        e.code = std::move(*hit);
    } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
        e.code = buf;
        e.worker_miss = true;
    }
    const char* stage_name = stage_name_of(e.stage);
    e.explicit_ep = extract_wgsl_entry_point(e.code, stage_name);
    uint64_t t0 = now_ns();
    uint64_t c0 = os::this_thread_cpu_ns();
    {
        const std::string text = dawn_wgsl(e.code);  // Dawn's copy lives as long as the module
        // Tint's peak is ~200x the text (compile_cap_model.h): wait for room under the compile memory budget.
        const uint64_t reserve = tint_peak_estimate(text.size());
        if (!acquire_compile_budget(reserve)) {  // the executor is going away
            shader_worker_tls() = false;
            return;
        }
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = {text.data(), text.size()};
        wgpu::ShaderModuleDescriptor desc{};
        desc.nextInChain = &wgsl;
        // Excluded from the worker's own timing: waiting for budget is not compiling.
        t0 = now_ns();
        c0 = os::this_thread_cpu_ns();
        e.module = device.CreateShaderModule(&desc);
        g_budget.release(reserve);
    }
    const uint64_t t1 = now_ns();
    e.worker_ns = t1 - t0;
    const uint64_t c1 = os::this_thread_cpu_ns();
    e.worker_cpu_ns = c1 > c0 ? c1 - c0 : 0;
    e.worker_private_mb = host_private_mb();
    // Keep WGSL-derived entry points and fragment-output decisions tied to the source used
    // to create this module, even if its pack is later replaced or changed in place.
    static const bool keep_text = std::getenv("PG6_KEEP_WGSL") != nullptr;
    const bool drop_text = !keep_text && shader_text_droppable(e.hash, e.worker_miss);
    if (drop_text) {
        auto entries = resolve_all_shader_entry_points(e.code, e.explicit_ep);
        for (size_t i = 0; i < entries.size(); ++i) e.ep_cache[i] = std::move(entries[i]);
        e.worker_scans += 3;
    } else if (*stage_name) {
        e.ep_cache[stage_slot(stage_name)] = resolve_shader_entry_point(e.code, e.explicit_ep, stage_name);
        ++e.worker_scans;
    }
    e.group0_cache = parse_wgsl_group0_bindings(e.code);
    e.groups_cache = parse_wgsl_group_bindings(e.code);
    e.declares_group0_cache = wgsl_declares_group0(e.code);
    e.access_cache = std::make_shared<const ShaderBindingAccess>(scan_binding_access(e.code));
    e.worker_scans += 4;
    if (drop_text || e.stage == 1) {
        e.frag_mask_ep = e.ep_cache[1];
        // The outer optional records that a nullopt result was computed, too.
        e.frag_mask_cache.emplace(wgsl_fragment_output_mask(e.code, e.frag_mask_ep));
        ++e.worker_scans;
    }
    if (drop_text || e.stage == 0) {
        e.interstage_io_ep[0] = e.ep_cache[0];
        e.interstage_io_cache[0] = interstage::extract_stage_io_summary(e.code, true, e.interstage_io_ep[0]);
    }
    if (drop_text || e.stage == 1) {
        e.interstage_io_ep[1] = e.ep_cache[1];
        e.interstage_io_cache[1] = interstage::extract_stage_io_summary(e.code, false, e.interstage_io_ep[1]);
    }
    e.worker_scan_ns = now_ns() - t1;
    e.worker_code_bytes = e.code.size();
    if (drop_text) {
        std::string().swap(e.code);
        e.code_dropped = true;
    }
    shader_worker_tls() = false;
    e.ready.store(true, std::memory_order_release);
}

// Live mode: true while `e` is (or has just been handed over to be) materialized on a shader
// worker, i.e. a pipeline built from it has to wait. False: usable on this thread now (inline
// WGSL, already materialized, or no workers: ensure_shader() compiles it here as before).
bool NativeExecutor::Impl::shader_on_worker(const ShaderRef& e, bool priority) {
    if (!e || !use_shader_workers) return false;
    if (e->pending) {
        e->pending = false;
        e->queued = true;
        pending_worker_shaders.push_back(e);
        ++stats.shader_async_queued;
        g_compile_pending.fetch_add(1, std::memory_order_relaxed);
        shader_jobs_inflight.fetch_add(1, std::memory_order_relaxed);
        shader_workers.submit([dev = device, pk = pack, e, inflight = &shader_jobs_inflight] {
            struct InflightGuard {
                std::atomic<uint64_t>* inflight;
                ~InflightGuard() {
                    g_compile_pending.fetch_sub(1, std::memory_order_relaxed);
                    inflight->fetch_sub(1, std::memory_order_relaxed);
                }
            } guard{inflight};
            const uint64_t t0 = now_ns();
            while (!g_gate.try_begin()) {  // a compile slot (compile_cap_model.h)
                if (g_shader_jobs_stop.load(std::memory_order_relaxed)) {  // the executor is going away
                    return;
                }
                const uint64_t elapsed = now_ns() - t0;
                const int64_t cap = static_cast<int64_t>(g_gate.cap());
                const int64_t soft_burst_limit =
                    std::min<int64_t>(std::max<int64_t>(cap + 2, 4), static_cast<int64_t>(kBrowserCompileBudget));
                if (elapsed > kShaderSlotHardWaitNs ||
                    (elapsed > kShaderSlotWaitNs && g_gate.inflight() < soft_burst_limit)) {
                    g_gate.begin();
                    g_slot_timeouts.fetch_add(1, std::memory_order_relaxed);
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            materialize_on_worker(dev, pk, *e);
            g_gate.end();
            // Reclaim freed thread-local mimalloc commit (Tint AST / WGSL parse temporaries)
            // before the worker sleeps or takes the next shader.
            playgta6::os::host_alloc_collect(true);
        }, priority);
        return true;
    }
    if (!e->queued) return false;
    if (!e->ready.load(std::memory_order_acquire)) return true;
    account_worker_shader(*e);
    return false;
}

// v1 pipelines are created synchronously: a shader a v2 pipeline already handed to a worker is
// waited for (unbudgeted, like the sync compile it replaces).
void NativeExecutor::Impl::shader_here_now(const ShaderRef& e) {
    if (!e || !e->queued) return;
    if (!shader_ready(e)) {
        const uint64_t t0 = now_ns();
        ++stats.shader_async_waits;
        wait_shader_workers_pumping([&] { return shader_ready(e); }, kPipeWaitUnlimited);
        stats.shader_async_wait_ns += now_ns() - t0;
    }
    account_worker_shader(*e);
}

bool NativeExecutor::Impl::shader_ready(const ShaderRef& e) { return !e || !e->queued || e->ready.load(std::memory_order_acquire); }

void NativeExecutor::Impl::account_worker_shader(const ShaderEntry& e) {
    if (e.accounted || !e.queued) return;
    e.accounted = true;
    if (!e.worker_miss) replay_note_pack_module(e);
    note_shader_module_live(e);
    ++stats.shader_materialized;
    ++stats.shader_async;
    stats.shader_async_ns += e.worker_ns;
    if (e.worker_ns > stats.shader_async_max_ns) {
        stats.shader_async_max_ns = e.worker_ns;
        stats.shader_async_max_hash = e.hash;
        stats.shader_async_max_bytes = e.worker_code_bytes;
        stats.shader_async_max_cpu_ns = e.worker_cpu_ns;
    }
    if (e.worker_ns >= kSlowShaderLogNs) {
        ++stats.shader_async_slow;
        // Mostly off the CPU: the compile waited (disk, paging, a lock), it did not compute.
        if (e.worker_cpu_ns * 4 < e.worker_ns) ++stats.shader_async_slow_blocked;
    }
    stats.shader_async_private_mb_max = std::max(stats.shader_async_private_mb_max, e.worker_private_mb);
    stats.shader_scans += e.worker_scans;
    stats.shader_scan_ns += e.worker_scan_ns;
    if (e.worker_miss) ++stats.shader_pack_misses;
    if (e.worker_ns >= kSlowShaderLogNs && slow_shader_logs < 32) {
        ++slow_shader_logs;
        std::fprintf(stderr,
                     "[native_exec] shader worker: 0x%016llx, %llu WGSL bytes, module %llu ms (cpu %llu ms%s), host private %llu MB\n",
                     static_cast<unsigned long long>(e.hash), static_cast<unsigned long long>(e.worker_code_bytes),
                     static_cast<unsigned long long>(e.worker_ns / 1000000),
                     static_cast<unsigned long long>(e.worker_cpu_ns / 1000000),
                     e.worker_cpu_ns * 4 < e.worker_ns ? ", blocked: disk / paging / a lock, not compiling" : "",
                     static_cast<unsigned long long>(e.worker_private_mb));
    }
}

// Accounts any worker-materialized shaders that finished even if no pipeline polled them yet,
// enrolling them into shader_module_lru so cold modules are never leaked outside the LRU cap.
size_t NativeExecutor::Impl::drain_completed_worker_shaders() {
    if (pending_worker_shaders.empty()) return 0;
    size_t accounted_now = 0;
    for (size_t i = 0; i < pending_worker_shaders.size();) {
        const ShaderRef& e = pending_worker_shaders[i];
        if (!e || !e->queued || e->accounted) {
            if (i + 1 < pending_worker_shaders.size())
                pending_worker_shaders[i] = std::move(pending_worker_shaders.back());
            pending_worker_shaders.pop_back();
            continue;
        }
        if (!e->ready.load(std::memory_order_acquire)) {
            ++i;
            continue;
        }
        account_worker_shader(*e);
        ++accounted_now;
        if (i + 1 < pending_worker_shaders.size())
            pending_worker_shaders[i] = std::move(pending_worker_shaders.back());
        pending_worker_shaders.pop_back();
    }
    return accounted_now;
}

// Device errors raised on a worker thread (the uncaptured-error callback queued them).
void NativeExecutor::Impl::drain_worker_errors() {
    std::vector<std::string> errs;
    uint64_t count = 0;
    {
        std::lock_guard<std::mutex> lock(worker_error_mu);
        if (!worker_error_count) return;
        count = worker_error_count;
        worker_error_count = 0;
        errs.swap(worker_errors);
    }
    stats.device_errors += count;
    for (size_t i = 0; i < errs.size(); ++i)  // the queued messages; any past the cap count with the last one
        device_error_kinds.record(kDeviceErrorWorkerOpcode, errs[i], i + 1 == errs.size() ? count - (errs.size() - 1) : 1);
    for (std::string& m : errs) {
        if (worker_errors_logged++ < 8) std::fprintf(stderr, "[native_exec] shader worker error: %s\n", m.substr(0, 400).c_str());
        stats.last_device_error = m;
        if (stats.device_error_log.size() < 20) stats.device_error_log.push_back(m);
    }
}

bool NativeExecutor::Impl::is_evictable_pack_shader(const ShaderEntry& e) const {
    return e.module && e.hash != 0 && !e.worker_miss && e.code_dropped && pack && pack->has(e.hash) &&
           (!e.queued || e.ready.load(std::memory_order_acquire));
}

void NativeExecutor::Impl::note_shader_module_live(const ShaderEntry& e) {
    if (e.id == 0 || !is_evictable_pack_shader(e)) return;
    auto it = shaders.find(e.id);
    if (it == shaders.end() || it->second.get() != &e) return;
    shader_module_lru.touch(e.id, e.worker_code_bytes);
}

void NativeExecutor::Impl::evict_cold_shader_modules() {
    drain_completed_worker_shaders();
    if (shader_module_lru.size() <= kMaxLivePackShaderModules &&
        (shader_lru_max_wgsl_bytes == 0 || shader_module_lru.total_weight() <= shader_lru_max_wgsl_bytes))
        return;
    shader_lru_pinned_scratch.clear();
    for (const auto& [pid, d] : deferred_render) {
        if (d.a && d.a->id != 0) shader_lru_pinned_scratch.insert(d.a->id);
        if (d.b && d.b->id != 0) shader_lru_pinned_scratch.insert(d.b->id);
    }
    for (const auto& [pid, d] : deferred_compute) {
        if (d.a && d.a->id != 0) shader_lru_pinned_scratch.insert(d.a->id);
    }
    // Reserve unpinned working-set headroom above pinned deferred modules so pinned giant shaders
    // never force instant thrashing eviction of active/recently-used shared shaders.
    size_t pinned_live_count = 0;
    uint64_t pinned_live_bytes = 0;
    for (uint32_t pid : shader_lru_pinned_scratch) {
        if (!shader_module_lru.contains(pid)) continue;
        ++pinned_live_count;
        auto it = shaders.find(pid);
        if (it != shaders.end() && it->second) pinned_live_bytes += it->second->worker_code_bytes;
    }
    const ShaderLruEffectiveCap lru_cap = effective_shader_lru_cap(
        kMaxLivePackShaderModules, shader_lru_max_wgsl_bytes, pinned_live_count, pinned_live_bytes);
    if (shader_module_lru.size() <= lru_cap.max_live &&
        (lru_cap.max_wgsl_bytes == 0 || shader_module_lru.total_weight() <= lru_cap.max_wgsl_bytes))
        return;
    auto can_evict = [&](uint32_t id) -> bool {
        if (shader_lru_pinned_scratch.count(id) != 0) return false;
        auto it = shaders.find(id);
        if (it == shaders.end() || !it->second) return true;
        return is_evictable_pack_shader(*it->second);
    };
    auto on_evict = [&](uint32_t id) {
        auto it = shaders.find(id);
        if (it == shaders.end() || !it->second) return;
        ShaderEntry& e = *it->second;
        if (replay_recording && e.module) {
            const WGPUShaderModule mod = e.module.Get();
            std::lock_guard<std::mutex> lock(replay_reg_mu);
            if (auto rit = replay_modules.find(mod); rit != replay_modules.end()) {
                if (rit->second->kind == kReplayModuleText)
                    replay_text_bytes -= std::min(replay_text_bytes, rit->second->text.size());
                replay_modules.erase(rit);
            }
        }
        e.module = nullptr;
        shader_evicted_wgsl_since_collect += e.worker_code_bytes;
        e.pending = true;
        e.queued = false;
        e.accounted = false;
        e.worker_scans = 0;
        e.ready.store(false, std::memory_order_release);
        ++shader_modules_evicted_count;
        ++stats.shader_modules_evicted;
    };
    const size_t evicted =
        shader_module_lru.evict_oldest(lru_cap.max_live, can_evict, on_evict, lru_cap.max_wgsl_bytes);
    stats.shader_modules_live = shader_module_lru.size();
    stats.shader_live_wgsl_bytes = shader_module_lru.total_weight();
    if (evicted > 0) {
        shader_evictions_since_collect += evicted;
        // A few big modules free as much as many small ones: collect on their bytes too.
        if (shader_evictions_since_collect >= 4 || shader_evicted_wgsl_since_collect >= kShaderCollectWgslBytes) {
            shader_evictions_since_collect = 0;
            shader_evicted_wgsl_since_collect = 0;
            playgta6::os::host_alloc_collect(true);
        }
    }
}

bool NativeExecutor::Impl::shader_ready_for_deferred(const ShaderRef& e) const {
    if (!e) return true;
    if (e->pending) return !use_shader_workers;
    return !e->queued || e->ready.load(std::memory_order_acquire);
}

void NativeExecutor::Impl::kick_deferred_shaders() {
    if (!use_shader_workers || !deferred_has_pending_shaders) return;
    const auto deferred_bytes = [](const DeferredPipe& d) -> uint64_t {
        auto sz = [](const ShaderRef& s) -> uint64_t {
            if (!s) return 0;
            return s->worker_code_bytes ? s->worker_code_bytes : s->code.size();
        };
        return sz(d.a) + sz(d.b);
    };
    // Deduplicate ready shaders across deferred pipelines. Cold >=256 KiB pipelines prepare at
    // most `kMaxColdHeavyShadersPrepared` (1) shader module at a time when no hot pipelines wait,
    // bounding resident Tint AST RAM while draining giant prewarmed shaders during loading (#3380).
    shader_lru_pinned_scratch.clear();
    bool any_hot_unready = false;
    bool any_hot_deferred = false;
    uint32_t hot_giants_prepared = 0;
    uint32_t cold_heavy_prepared = 0;
    const uint32_t cold_heavy_prep_cap = effective_cold_heavy_prep_cap(g_gate.cap());
    struct KickCand {
        uint64_t bytes;
        uint32_t hot_hits;
        const DeferredPipe* d;
    };
    std::vector<KickCand> hot_cands;
    std::vector<KickCand> cold_small_cands;
    std::vector<KickCand> cold_heavy_cands;
    for (int pass = 0; pass < 2; ++pass) {
        const auto& m = pass == 0 ? deferred_render : deferred_compute;
        for (const auto& [id, d] : m) {
            const uint64_t bytes = deferred_bytes(d);
            const bool cold_heavy = !d.hot && bytes >= kColdDeferHugeBytes;
            auto count_ready = [&](const ShaderRef& s) {
                if (s && s->id != 0 && s->queued && s->ready.load(std::memory_order_acquire)) {
                    shader_lru_pinned_scratch.insert(s->id);
                }
            };
            if (!cold_heavy) {
                count_ready(d.a);
                count_ready(d.b);
            }
            const bool a_pend = d.a && d.a->pending;
            const bool b_pend = d.b && d.b->pending;
            if (d.hot) {
                any_hot_deferred = true;
                if (!shader_ready_for_deferred(d.a) || !shader_ready_for_deferred(d.b)) any_hot_unready = true;
                if (a_pend || b_pend) {
                    hot_cands.push_back({bytes, d.hot_hits, &d});
                } else if (bytes >= kGiantShaderBytes) {
                    ++hot_giants_prepared;
                }
            } else if (cold_heavy) {
                if (a_pend || b_pend) {
                    cold_heavy_cands.push_back({bytes, 0u, &d});
                } else {
                    ++cold_heavy_prepared;
                }
            } else if (a_pend || b_pend) {
                cold_small_cands.push_back({bytes, 0u, &d});
            }
        }
    }
    size_t budgeted =
        static_cast<size_t>(shader_jobs_inflight.load(std::memory_order_relaxed)) + shader_lru_pinned_scratch.size();
    bool any_pending_left = false;
    // Kick hot shaders in the exact 3-tier priority order of pump_deferred: <128 KiB shortest
    // first, 128..512 KiB G-buffer/mesh by hot_hits desc, >=512 KiB giants by hot_hits desc.
    std::sort(hot_cands.begin(), hot_cands.end(), [](const KickCand& x, const KickCand& y) {
        return deferred_hot_precedes(x.bytes, x.hot_hits, y.bytes, y.hot_hits, kHugeShaderBytes, kGiantShaderBytes);
    });
    for (const KickCand& c : hot_cands) {
        const DeferredPipe& d = *c.d;
        const bool a_pend = d.a && d.a->pending;
        const bool b_pend = d.b && d.b->pending;
        if (!a_pend && !b_pend) continue;
        if (c.bytes >= kGiantShaderBytes && !can_prepare_hot_giant_shader(hot_giants_prepared, false)) {
            any_pending_left = true;
            continue;
        }
        const bool half_kicked = (a_pend != b_pend) && d.a && d.b;
        const size_t inflight_now = static_cast<size_t>(shader_jobs_inflight.load(std::memory_order_relaxed));
        if (!half_kicked && inflight_now >= kMaxShaderWorkerBacklog) {
            any_pending_left = true;
            continue;
        }
        if (a_pend) {
            shader_on_worker(d.a, /*priority=*/true);
            ++budgeted;
        }
        if (b_pend) {
            shader_on_worker(d.b, /*priority=*/true);
            ++budgeted;
        }
        if (c.bytes >= kGiantShaderBytes) ++hot_giants_prepared;
    }
    // Kick cold prewarm shaders whenever no hot shaders still need shader_workers, capped to a
    // shallow `kMaxColdShaderWorkerBacklog` (4) so cold prewarm drains continuously during loading
    // while newly-hot shaders always preempt immediately (#3380).
    if (any_hot_unready) {
        if (!cold_small_cands.empty() || !cold_heavy_cands.empty()) any_pending_left = true;
        if (!any_pending_left) deferred_has_pending_shaders = false;
        return;
    }
    if (!cold_heavy_cands.empty()) {
        if (any_hot_deferred || cold_heavy_prepared >= cold_heavy_prep_cap) {
            any_pending_left = true;
        } else {
            std::sort(cold_heavy_cands.begin(), cold_heavy_cands.end(),
                      [](const KickCand& x, const KickCand& y) { return x.bytes > y.bytes; });
            for (const KickCand& c : cold_heavy_cands) {
                const DeferredPipe& d = *c.d;
                const bool a_pend = d.a && d.a->pending;
                const bool b_pend = d.b && d.b->pending;
                if (!a_pend && !b_pend) continue;
                const size_t inflight_now = static_cast<size_t>(shader_jobs_inflight.load(std::memory_order_relaxed));
                if (cold_heavy_prepared >= cold_heavy_prep_cap || inflight_now >= kMaxColdShaderWorkerBacklog) {
                    any_pending_left = true;
                    continue;
                }
                if (a_pend) {
                    shader_on_worker(d.a, /*priority=*/false);
                    ++budgeted;
                }
                if (b_pend) {
                    shader_on_worker(d.b, /*priority=*/false);
                    ++budgeted;
                }
                ++cold_heavy_prepared;
            }
        }
    }
    if (!cold_small_cands.empty()) {
        std::sort(cold_small_cands.begin(), cold_small_cands.end(),
                  [](const KickCand& x, const KickCand& y) { return x.bytes < y.bytes; });
        for (const KickCand& c : cold_small_cands) {
            const DeferredPipe& d = *c.d;
            const bool a_pend = d.a && d.a->pending;
            const bool b_pend = d.b && d.b->pending;
            if (!a_pend && !b_pend) continue;
            const bool half_kicked = (a_pend != b_pend) && d.a && d.b;
            const size_t inflight_now = static_cast<size_t>(shader_jobs_inflight.load(std::memory_order_relaxed));
            if (!half_kicked && (inflight_now >= kMaxColdShaderWorkerBacklog || budgeted >= kMaxShaderWorkerBacklog)) {
                any_pending_left = true;
                continue;
            }
            if (a_pend) {
                shader_on_worker(d.a, /*priority=*/false);
                ++budgeted;
            }
            if (b_pend) {
                shader_on_worker(d.b, /*priority=*/false);
                ++budgeted;
            }
        }
    }
    if (!any_pending_left) deferred_has_pending_shaders = false;
}

// Materializes a pack-backed shader (see ShaderEntry). An entry the pack cannot deliver any more
// falls back to the hash text, which compiles (and is rejected) like a pack miss.
void NativeExecutor::Impl::ensure_shader(const ShaderEntry& e) {
    if (e.queued) {
        if (!e.ready.load(std::memory_order_acquire)) {
            const uint64_t t0 = now_ns();
            ++stats.shader_async_waits;
            wait_shader_workers_pumping([&] { return e.ready.load(std::memory_order_acquire); }, kPipeWaitUnlimited);
            stats.shader_async_wait_ns += now_ns() - t0;
        }
        account_worker_shader(e);
    }
    if (!e.pending) {
        note_shader_module_live(e);
        return;
    }
    e.pending = false;
    const bool had_dropped_code = e.code_dropped;
    std::optional<std::string> hit = pack_text(pack, e);
    std::string tmp_code;
    if (hit && !hit->empty()) {
        if (had_dropped_code) tmp_code = std::move(*hit);
        else e.code = std::move(*hit);
    } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
        e.code = buf;
        e.code_dropped = false;
        e.worker_miss = true;
        ++stats.shader_pack_misses;
    }
    const std::string& src = (had_dropped_code && !e.worker_miss) ? tmp_code : e.code;
    const char* stage_name = e.stage == 0 ? "vertex" : e.stage == 1 ? "fragment" : e.stage == 2 ? "compute" : "";
    if (!had_dropped_code || !e.explicit_ep.has_value()) {
        e.explicit_ep = extract_wgsl_entry_point(src, stage_name);
    }
    const uint64_t t0 = now_ns();
    const bool pack_hit = src.rfind("hash:", 0) != 0;
    e.module = make_module(src, !pack_hit);  // WGSL parse + resolve in Dawn/tint, on this thread
    if (pack_hit) replay_note_pack_module(e);
    note_shader_module_live(e);
    const uint64_t dt = now_ns() - t0;
    ++stats.shader_materialized;
    stats.shader_materialize_ns += dt;
    if (dt > stats.shader_materialize_max_ns) {
        stats.shader_materialize_max_ns = dt;
        stats.shader_materialize_max_hash = e.hash;
        stats.shader_materialize_max_bytes = src.size();
    }
    char note[128];
    std::snprintf(note, sizeof note, "shader 0x%016llx, %zu WGSL bytes, module %llu ms, host private %llu MB",
                  static_cast<unsigned long long>(e.hash), src.size(),
                  static_cast<unsigned long long>(dt / 1000000),
                  static_cast<unsigned long long>(dt >= kSlowPacketNs ? host_private_mb() : 0));
    slow_note = note;
}

const std::string& NativeExecutor::Impl::code_of(const ShaderEntry& e) {
    if (!e.code_dropped) return e.code;
    std::optional<std::string> hit = pack_text(pack, e);
    if (hit && !hit->empty()) {
        code_scratch = std::move(*hit);
    } else {
        char buf[32];
        std::snprintf(buf, sizeof buf, "hash:%llx", static_cast<unsigned long long>(e.hash));
        code_scratch = buf;
    }
    ++stats.shader_code_rereads;
    return code_scratch;
}

const std::string& NativeExecutor::Impl::entry_point_of(const ShaderEntry& e, std::string_view stage) {
    std::string& c = e.ep_cache[stage_slot(stage)];
    if (c.empty()) {
        const uint64_t t0 = now_ns();
        c = resolve_shader_entry_point(code_of(e), e.explicit_ep, stage);
        note_scan(now_ns() - t0);
    }
    return c;
}

const std::vector<WgslBinding>& NativeExecutor::Impl::group0_of(const ShaderEntry& e) {
    if (!e.group0_cache) {
        const uint64_t t0 = now_ns();
        e.group0_cache = parse_wgsl_group0_bindings(code_of(e));
        note_scan(now_ns() - t0);
    }
    return *e.group0_cache;
}

// `counted` false: the layout-limit diagnosis (note_layout_fit) parses an auto-layout pipeline's WGSL,
// which nothing else needs there; the time is kept, the scan count (a measure of the pipeline path) is not.
const std::vector<std::vector<WgslBinding>>& NativeExecutor::Impl::groups_of(const ShaderEntry& e, bool counted) {
    if (!e.groups_cache) {
        const uint64_t t0 = now_ns();
        e.groups_cache = parse_wgsl_group_bindings(code_of(e));
        if (counted) note_scan(now_ns() - t0);
        else stats.shader_scan_ns += now_ns() - t0;
    }
    return *e.groups_cache;
}

const ShaderBindingAccess& NativeExecutor::Impl::access_of(const ShaderEntry& e) {
    if (!e.access_cache) {
        const uint64_t t0 = now_ns();
        e.access_cache = std::make_shared<const ShaderBindingAccess>(scan_binding_access(code_of(e)));
        note_scan(now_ns() - t0);
    }
    return *e.access_cache;
}

// The binding access of a pipeline's stages (accounted once per module in the stats).
std::shared_ptr<const ShaderBindingAccess> NativeExecutor::Impl::pipeline_access(const ShaderEntry& a, const ShaderEntry* b) {
    if (!binding_access_on) return nullptr;
    auto account = [&](const ShaderEntry& e) {
        const ShaderBindingAccess& acc = access_of(e);
        if (!e.access_accounted) {
            e.access_accounted = true;
            ++stats.shader_access_scans;
            if (!acc.known) ++stats.shader_access_unknown;
            stats.shader_rw_never_written += acc.writable_never_written();
        }
        return &acc;
    };
    const ShaderBindingAccess* x = account(a);
    if (!b) return a.access_cache;
    const ShaderBindingAccess* y = account(*b);
    return std::make_shared<const ShaderBindingAccess>(merge_binding_access(*x, y));
}

bool NativeExecutor::Impl::declares_group0_of(const ShaderEntry& e) {
    if (!e.declares_group0_cache) {
        const uint64_t t0 = now_ns();
        e.declares_group0_cache = wgsl_declares_group0(code_of(e));
        note_scan(now_ns() - t0);
    }
    return *e.declares_group0_cache;
}

std::optional<uint32_t> NativeExecutor::Impl::fragment_outputs_of(const ShaderEntry& e, const std::string& ep) {
    if (!e.frag_mask_cache || e.frag_mask_ep != ep) {
        const uint64_t t0 = now_ns();
        e.frag_mask_ep = ep;
        e.frag_mask_cache = wgsl_fragment_output_mask(code_of(e), ep);
        note_scan(now_ns() - t0);
    }
    return *e.frag_mask_cache;
}

void NativeExecutor::Impl::note_scan(uint64_t ns) {
    ++stats.shader_scans;
    stats.shader_scan_ns += ns;
}

// `replay_text`: the pipeline replay records the module by its text (false: the caller records it).
wgpu::ShaderModule NativeExecutor::Impl::make_module(const std::string& code, bool replay_text) {
    std::string patched;
    const std::string& src =
        maybe_inject_rt_bvh_prelude(code, playgta6::gpu::rt_bvh::prelude_wgsl(), false, &patched) ? patched : code;
    const std::string text = dawn_wgsl(src);
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {text.data(), text.size()};
    wgpu::ShaderModuleDescriptor desc{};
    desc.nextInChain = &wgsl;
    // This thread cannot wait (a draw needs the module), but its Tint run counts against the shader workers' budget.
    const uint64_t reserve = tint_peak_estimate(text.size());
    g_budget.reserve_forced(reserve);
    wgpu::ShaderModule m = device.CreateShaderModule(&desc);
    g_budget.release(reserve);
    if (replay_text && replay_recording) {
        ReplayModule rm;
        rm.kind = kReplayModuleText;
        rm.key = replay_text_module_key(text);
        rm.text = text;
        replay_note_module(m, std::move(rm));
    }
    return m;
}

const interstage::StageIoSummary& NativeExecutor::Impl::interstage_io_of(const ShaderEntry& e, bool is_vertex, const std::string& ep) {
    const size_t slot = is_vertex ? 0u : 1u;
    if (!e.interstage_io_cache[slot] || e.interstage_io_ep[slot] != ep) {
        e.interstage_io_ep[slot] = ep;
        e.interstage_io_cache[slot] = interstage::extract_stage_io_summary(code_of(e), is_vertex, ep);
    }
    return *e.interstage_io_cache[slot];
}

// Rewrites fragment input `@location(N)` attributes when VS `vs_outputs` and PS `ps_inputs`
// disagree on location numbering for matching `semantic_reg` (SPI_PS_INPUT_CNTL, #2085 / #2265),
// and adapts float fragment outputs (`vec4<f32>`) to integer outputs (`vec4<u32>`/`vec4<i32>`)
// via `bitcast` when paired with integer color targets (`out_uint_mask` / `out_sint_mask`).
// Caches compiled modules (and their post-remap IO summary) by `(fs_hash, binding_shift, entry_point, remaps, out_masks)`
// and falls back to `fs.module` cleanly on any rewrite/compile failure.
ResolvedFragmentStage NativeExecutor::Impl::resolve_interstage_fragment_module(const ShaderEntry& vs, const ShaderEntry& fs,
                                                             const std::string& fep,
                                                             const reflect::StageRecord* vs_refl,
                                                             const reflect::StageRecord* fs_refl,
                                                             uint32_t out_uint_mask,
                                                             uint32_t out_sint_mask) {
    ResolvedFragmentStage res;
    res.mod = fs.module;
    res.io_ptr = &interstage_io_of(fs, false, fep);

    std::vector<reflect::InterstageLocationRemap> remaps;
    if (reflection.shader_count() > 0) {
        if (!vs_refl) vs_refl = resolve_shader_reflection(vs, "vertex");
        if (!fs_refl) fs_refl = resolve_shader_reflection(fs, "fragment");
        if (!vs_refl && vs.hash != 0 && vs.hash != vs.reflect_hash) vs_refl = reflection.by_hash(vs.hash);
        if (!fs_refl && fs.hash != 0 && fs.hash != fs.reflect_hash) fs_refl = reflection.by_hash(fs.hash);
        if (vs_refl && fs_refl) remaps = reflect::compute_interstage_location_remaps(*vs_refl, *fs_refl);
    }

    const bool need_out_adapt = (out_uint_mask | out_sint_mask) != 0;
    if (remaps.empty() && !need_out_adapt) return res;

    const uint64_t key_hash = fs.reflect_hash ? fs.reflect_hash : (fs.hash ? fs.hash : std::hash<std::string>{}(fs.code));
    std::string cache_key = reflect::format_hash(key_hash);
    cache_key.push_back(':');
    cache_key += std::to_string(fs.group0_binding_shift);
    cache_key.push_back(':');
    cache_key += fep;
    cache_key.push_back('|');
    for (size_t i = 0; i < remaps.size(); ++i) {
        if (i > 0) cache_key.push_back(',');
        cache_key += std::to_string(remaps[i].ps_location);
        cache_key += "->";
        cache_key += std::to_string(remaps[i].vs_location);
    }
    if (need_out_adapt) {
        cache_key += "|out=";
        cache_key += std::to_string(out_uint_mask);
        cache_key.push_back(',');
        cache_key += std::to_string(out_sint_mask);
    }

    if (auto it = interstage_fs_cache.find(cache_key); it != interstage_fs_cache.end()) {
        ++stats.interstage_remap_cache_hits;
        res.mod = it->second.mod;
        res.remapped_io = it->second.io;
        return res;
    }

    std::string patched = code_of(fs);
    bool changed = false;
    if (!remaps.empty()) {
        if (const auto remapped_code = reflect::remap_wgsl_fragment_input_locations(patched, fep, remaps)) {
            patched = *remapped_code;
            changed = true;
        }
    }
    if (need_out_adapt) {
        if (const auto adapted_code = adapt_wgsl_fragment_output_types(patched, fep, out_uint_mask, out_sint_mask)) {
            patched = *adapted_code;
            changed = true;
        }
    }
    if (!changed) return res;

    wgpu::ShaderModule remapped;
    if (!created_valid([&] { remapped = make_module(patched); }) || !remapped) {
        return res;
    }
    interstage::StageIoSummary remapped_io = interstage::extract_stage_io_summary(patched, false, fep);
    if (!remaps.empty() && !remapped_io.f16_interp.empty()) {
        auto map_loc = [&](uint32_t loc) {
            for (const auto& rm : remaps)
                if (rm.ps_location == loc) return rm.vs_location;
            return loc;
        };
        for (auto& m : remapped_io.f16_interp) {
            m.dst_loc = map_loc(m.dst_loc);
            m.src_loc = map_loc(m.src_loc);
        }
        std::sort(remapped_io.f16_interp.begin(), remapped_io.f16_interp.end(),
                  [](const interstage::F16InterpMap& a, const interstage::F16InterpMap& b) {
                      return a.dst_loc != b.dst_loc ? a.dst_loc < b.dst_loc : a.dst_ch < b.dst_ch;
                  });
    }
    if (interstage_fs_cache.size() >= kMaxInterstageModuleCache) {
        interstage_fs_cache.clear();
    }
    interstage_fs_cache.emplace(std::move(cache_key), InterstageFsCacheEntry{remapped, remapped_io});
    ++stats.interstage_location_remaps;
    res.mod = std::move(remapped);
    res.remapped_io = std::move(remapped_io);
    return res;
}

// Ensures vertex outputs satisfy the paired fragment shader's `@location(N)` / `@interpolate` / type
// requirements (#2405), including inline `mesh_draw_vertex_wgsl` (`vs.hash == 0`) whose mesh output
// attribute count is smaller than the PS's declared inputs. Fast-paths in O(N + M) with zero pack
// re-reads when the pair already matches.
wgpu::ShaderModule NativeExecutor::Impl::resolve_interstage_vertex_module(const ShaderEntry& vs, const std::string& vep,
                                                        const interstage::StageIoSummary* ps_io) {
    if (!ps_io || !ps_io->valid || ps_io->locations.empty()) return vs.module;
    const interstage::StageIoSummary& vs_io = interstage_io_of(vs, true, vep);
    const interstage::InterstageAnalysis analysis = interstage::analyze_interstage_mismatch(vs_io, *ps_io);
    if (!analysis.needs_patch()) return vs.module;

    std::string inline_vs_code;
    uint64_t vs_key_hash = vs.reflect_hash;
    if (vs_key_hash == 0) {
        inline_vs_code = code_of(vs);
        uint64_t h = 0xcbf29ce484222325ull;
        for (unsigned char c : inline_vs_code) {
            h ^= c;
            h *= 0x100000001b3ull;
        }
        vs_key_hash = h ? h : 1ull;
    }
    std::string cache_key = reflect::format_hash(vs_key_hash);
    cache_key.push_back(':');
    cache_key += std::to_string(vs.group0_binding_shift);
    cache_key.push_back(':');
    cache_key += vep;
    cache_key.push_back('|');
    cache_key += analysis.patch_signature;

    if (auto it = interstage_vs_cache.find(cache_key); it != interstage_vs_cache.end()) {
        ++stats.interstage_vs_compat_cache_hits;
        return it->second;
    }

    const std::string vs_code = !inline_vs_code.empty() ? std::move(inline_vs_code) : code_of(vs);
    const std::optional<std::string> patched =
        interstage::patch_vertex_wgsl_for_interstage(vs_code, vep, *ps_io, analysis);
    if (!patched) return vs.module;

    wgpu::ShaderModule patched_mod;
    if (!created_valid([&] { patched_mod = make_module(*patched); }) || !patched_mod) {
        return vs.module;
    }
    if (interstage_vs_cache.size() >= kMaxInterstageModuleCache) {
        interstage_vs_cache.clear();
    }
    interstage_vs_cache.emplace(std::move(cache_key), patched_mod);
    ++stats.interstage_vs_compat_patches;
    stats.interstage_vs_missing_locations += analysis.missing_locations.size();
    stats.interstage_vs_interpolate_fixes += analysis.interpolate_mismatches.size();
    stats.interstage_vs_type_fixes += analysis.type_mismatches.size();
    return patched_mod;
}

}  // namespace playgta6::gpu::native_exec
