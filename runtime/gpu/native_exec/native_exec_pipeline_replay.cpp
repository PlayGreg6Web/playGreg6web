// NativeExecutor::Impl translation unit: native_exec_pipeline_replay.cpp
#include "gpu/native_exec/native_executor_impl.h"
#include "gpu/native_exec/pipeline_compile_policy.h"

#include <list>

namespace playgta6::gpu::native_exec {

namespace {
// Bound replay module & layout caches so background pipeline replay never pins thousands of
// Tint ASTs (2.67+ GiB) or retained pipelines (7+ GiB) in host RAM while prewarm/dyn_heap run.
// Retain up to 512 pipelines per kind with heavy-first protection so >= 128 KiB lighting/GI
// pipelines built first are never evicted by trailing small/UI pipelines before gameplay starts.
constexpr size_t kReplayModuleLruMaxCount = 32;
constexpr uint64_t kReplayModuleLruMaxWgslBytes = uint64_t{8} << 20;
constexpr uint64_t kReplayModuleLruMaxSingleBytes = uint64_t{2} << 20;
constexpr size_t kReplayLayoutCacheMaxCount = 256;
constexpr size_t kReplayRetainedPipeCap = 512;

struct ReplayScheduleState {
    ReplayPriorityQueues queues;
    std::atomic<size_t> giant_next{0};
    std::atomic<size_t> non_giant_next{0};
    std::atomic<size_t> ng_cooldown{0};
};

struct ReplayModuleLru {
    struct Entry {
        uint64_t key = 0;
        uint64_t wgsl_bytes = 0;
    };
    std::list<Entry> order;
    std::unordered_map<uint64_t, std::list<Entry>::iterator> pos;
    uint64_t total_wgsl_bytes = 0;
    size_t render_cursor = 0;
    size_t render_heavy_cursor = 0;
    size_t compute_cursor = 0;
    size_t compute_heavy_cursor = 0;
    std::vector<uint64_t> render_slot_bytes;
    std::vector<uint64_t> compute_slot_bytes;
    std::shared_ptr<ReplayScheduleState> schedule;

    void touch(uint64_t key) {
        auto it = pos.find(key);
        if (it == pos.end()) return;
        order.splice(order.end(), order, it->second);
    }

    void insert_and_trim(uint64_t key, uint64_t wgsl_bytes, std::unordered_map<uint64_t, wgpu::ShaderModule>& modules) {
        if (pos.find(key) != pos.end()) {
            touch(key);
            return;
        }
        order.push_back(Entry{key, wgsl_bytes});
        auto lit = std::prev(order.end());
        pos[key] = lit;
        total_wgsl_bytes += wgsl_bytes;
        while (!order.empty() &&
               (modules.size() > kReplayModuleLruMaxCount ||
                (total_wgsl_bytes > kReplayModuleLruMaxWgslBytes && modules.size() > 1))) {
            const Entry ev = order.front();
            order.pop_front();
            pos.erase(ev.key);
            total_wgsl_bytes -= std::min(total_wgsl_bytes, ev.wgsl_bytes);
            modules.erase(ev.key);
        }
    }
};

std::mutex g_replay_lru_mu;
std::unordered_map<const ReplayRun*, ReplayModuleLru> g_replay_lrus;

void replay_lru_erase_run(const ReplayRun* run) {
    if (!run) return;
    std::lock_guard<std::mutex> lock(g_replay_lru_mu);
    g_replay_lrus.erase(run);
}
}  // namespace

std::string NativeExecutor::Impl::replay_key(const ReplayPipeline& p) {
    const std::vector<uint8_t> enc = encode_replay_pipeline(p);
    return std::string(enc.begin(), enc.end());
}

// True: `state` waits on a replay compile of the title descriptor (its own creation is not made).
bool NativeExecutor::Impl::join_replay(const std::shared_ptr<ReplayCapture>& cap, const std::shared_ptr<PendingPipe>& pending) {
    PendingPipe& state = *pending;
    if (!cap || !replay_run || replay_run->active.load() == 0) return false;
    std::shared_ptr<PipeTicket> ticket;
    if (join_table.claim_title(replay_key(cap->first), &ticket) != JoinTable<JoinedPipe>::TitleClaim::Joined) return false;
    state.join = std::move(ticket);
    state.on_join_success = [rec = replay_rec, cap] { replay_commit(*rec, *cap); };
    joined_unsettled.push_back(pending);
    return true;
}

void NativeExecutor::Impl::settle_joined() {
    joined_unsettled.erase(std::remove_if(joined_unsettled.begin(), joined_unsettled.end(),
                                          [](const std::shared_ptr<PendingPipe>& p) { return p->ready(); }),
                           joined_unsettled.end());
}

void NativeExecutor::Impl::replay_note_module(const wgpu::ShaderModule& m, ReplayModule src) {
    if (!replay_recording || !m) return;
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
    std::lock_guard<std::mutex> lock(replay_reg_mu);
    if (src.kind == kReplayModuleText) {
        if (replay_text_bytes + src.text.size() > kReplayMaxTextBytes) {
            replay_modules.erase(m.Get());
            return;
        }
        replay_text_bytes += src.text.size();
    }
    replay_modules[m.Get()] = std::make_shared<const ReplayModule>(std::move(src));
}

// The registries are keyed by the raw handle: an entry must not outlive the object (a new object at the freed
// address would be described by the dead one's descriptor). The executor's ids drop theirs here when the title
// destroys or re-creates the id; a layout cached by content / manifest id lives (and stays registered) until the
// device resets. A lookup that finds nothing only makes a pipeline unrecordable, so over-erasing is safe.
void NativeExecutor::Impl::replay_forget_id(uint32_t id) {
    if (!replay_recording) return;
    WGPUShaderModule module = nullptr;
    WGPUBindGroupLayout bgl = nullptr;
    WGPUPipelineLayout pl = nullptr;
    if (auto it = shaders.find(id); it != shaders.end() && it->second && shader_ready(it->second)) module = it->second->module.Get();  // a worker still owns the module until ready
    if (auto it = bgls.find(id); it != bgls.end() && !it->second.cached) bgl = it->second.layout.Get();
    if (auto it = pipeline_layouts.find(id); it != pipeline_layouts.end()) pl = it->second.layout.Get();
    if (!module && !bgl && !pl) return;
    std::lock_guard<std::mutex> lock(replay_reg_mu);
    if (module) {
        if (auto it = replay_modules.find(module); it != replay_modules.end()) {
            if (it->second->kind == kReplayModuleText) replay_text_bytes -= std::min(replay_text_bytes, it->second->text.size());
            replay_modules.erase(it);
        }
    }
    if (bgl) replay_bgls.erase(bgl);
    if (pl) replay_pls.erase(pl);
}

void NativeExecutor::Impl::replay_clear_registries() {
    std::lock_guard<std::mutex> lock(replay_reg_mu);
    replay_modules.clear();
    replay_bgls.clear();
    replay_pls.clear();
    replay_text_bytes = 0;
}

void NativeExecutor::Impl::replay_note_pack_module(const ShaderEntry& e) {
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
    if (!replay_recording || !e.hash) return;
    ReplayModule rm;
    rm.kind = kReplayModulePack;
    rm.pack_hash = e.hash;
    rm.shift = e.group0_binding_shift;
    rm.key = replay_pack_module_key(e.hash, e.group0_binding_shift);
    replay_note_module(e.module, std::move(rm));
}

wgpu::BindGroupLayout NativeExecutor::Impl::make_bgl(const wgpu::BindGroupLayoutDescriptor& d) {
    wgpu::BindGroupLayout l = device.CreateBindGroupLayout(&d);
    if (replay_recording && l) {
        std::vector<ReplayBglEntry> entries;
        const bool ok = capture_bgl_entries(d, &entries);
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        if (ok) replay_bgls[l.Get()] = std::move(entries);
        else replay_bgls.erase(l.Get());
    }
    return l;
}

wgpu::PipelineLayout NativeExecutor::Impl::make_pl(const wgpu::PipelineLayoutDescriptor& d) {
    wgpu::PipelineLayout l = device.CreatePipelineLayout(&d);
    if (replay_recording && l) {
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        ReplayLayout rl;
        rl.immediate_size = d.immediateSize;
        bool ok = d.nextInChain == nullptr;
        for (size_t i = 0; ok && i < d.bindGroupLayoutCount; ++i) {
            const WGPUBindGroupLayout b = d.bindGroupLayouts[i].Get();
            if (!b) {
                rl.groups.emplace_back();
                continue;
            }
            auto it = replay_bgls.find(b);
            if (it == replay_bgls.end()) ok = false;
            else rl.groups.emplace_back(it->second);
        }
        if (ok) replay_pls[l.Get()] = std::move(rl);
        else replay_pls.erase(l.Get());
    }
    return l;
}

// The descriptor of a title pipeline being created (null: not recording, or not describable).
std::shared_ptr<ReplayCapture> NativeExecutor::Impl::replay_capture(const wgpu::RenderPipelineDescriptor* rd,
                                                  const wgpu::ComputePipelineDescriptor* cd) {
    if (!replay_recording) return nullptr;
    const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
    auto c = std::make_shared<ReplayCapture>();
    std::lock_guard<std::mutex> lock(replay_reg_mu);
    const ReplayModuleLookup modules = [&](WGPUShaderModule m, uint64_t* key) {
        auto it = replay_modules.find(m);
        if (it == replay_modules.end()) return false;
        *key = it->second->key;
        c->second.push_back(it->second);
        return true;
    };
    const ReplayLayoutLookup layouts = [&](WGPUPipelineLayout l, ReplayLayout* out) {
        auto it = replay_pls.find(l);
        if (it == replay_pls.end()) return false;
        *out = it->second;
        return true;
    };
    const bool ok = rd ? capture_render_pipeline(*rd, modules, layouts, &c->first)
                       : capture_compute_pipeline(*cd, modules, layouts, &c->first);
    if (!ok) {
        ++replay_unrecordable;
        return nullptr;
    }
    return c;
}

void NativeExecutor::Impl::replay_commit(ReplayRecorder& rec, const ReplayCapture& cap) {
    std::vector<ReplayModule> mods;
    mods.reserve(cap.second.size());
    for (const auto& m : cap.second) mods.push_back(*m);
    rec.note(cap.first, mods);
}

// After the pack is loaded: the file for this pack is read and its pipelines are rebuilt in the background.
void NativeExecutor::Impl::replay_begin() {
    replay_end();
    replay_recording = false;
    replay_clear_registries();
    if (!pack || options.pipeline_replay == "off" || !device) return;
    replay_pack_id = pack->identity();
    replay_path = options.pipeline_replay;
    if (replay_path.empty()) {
        if (options.blob_cache_root.empty()) return;
        char name[48];
        std::snprintf(name, sizeof name, "pipeline-replay-%016llx.pg6r", static_cast<unsigned long long>(replay_pack_id));
        replay_path = (std::filesystem::path(options.blob_cache_root) / BlobCache::sanitize(options.blob_cache_title) / name).string();
    }
    replay_rec = std::make_shared<ReplayRecorder>();
    replay_recording = !options.pipeline_replay_only;
    std::vector<uint8_t> bytes;
    ReplayFile file;
    std::string err;
    if (!read_replay_file(replay_path, &bytes)) {
        // Delta shader packs keep ~99% of shaders unchanged: reuse the newest compatible replay
        // file from the same title cache dir (filtered to hashes present in this pack), and save
        // to the new pack's exact path once recorded.
        const std::string fallback = options.pipeline_replay.empty() ? find_fallback_replay_file(replay_path) : std::string();
        if (!fallback.empty() && read_replay_file(fallback, &bytes) &&
            decode_replay_file(bytes.data(), bytes.size(), replay_pack_id, &file, &err, /*require_pack_match=*/false)) {
            const size_t kept = filter_replay_file_for_pack(&file, [&](uint64_t h) { return pack->has(h); });
            if (kept > 0) {
                replay_loaded = kept;
                replay_rec->load(std::move(file));
                replay_status = "loaded (fallback)";
            } else {
                replay_status = "no file yet";
            }
        } else {
            replay_status = "no file yet";
        }
    } else if (!decode_replay_file(bytes.data(), bytes.size(), replay_pack_id, &file, &err)) {
        replay_status = "ignored: " + err;  // replaced by this run's save
    } else {
        replay_loaded = file.records.size();
        replay_rec->load(std::move(file));
        replay_status = "loaded";
    }
    std::fprintf(stderr, "[native_exec] pipeline replay: %s (%llu pipelines), %s\n", replay_status.c_str(),
                 static_cast<unsigned long long>(replay_loaded), replay_path.c_str());
    if (replay_loaded == 0 || options.pipeline_replay_threads == 0) return;
    const uint32_t worker_count = effective_replay_worker_count(
        options.pipeline_replay_threads, std::thread::hardware_concurrency(), g_gate.cap(), replay_loaded,
        options.force_fallback_adapter);
    if (worker_count == 0) return;
    options.pipeline_replay_threads = worker_count;
    auto run = std::make_shared<ReplayRun>();
    run->start_ns = now_ns();
    run->pack = pack;
    {
        // Prioritize heavy 3D lighting/GI pipelines (>= 128 KiB, with >= 512 KiB giants on a
        // dedicated 1-at-a-time queue) ahead of small/early-menu pipelines without changing `.pg6r`.
        const size_t total = replay_rec->loaded_count();
        std::vector<ReplayScheduleEntry> entries;
        entries.reserve(total);
        std::vector<uint64_t> record_bytes(total, 0u);
        std::vector<uint8_t> record_is_compute(total, 0u);
        ReplayPipeline sp;
        std::vector<ReplayModule> smods;
        for (size_t i = 0; i < total; ++i) {
            uint64_t total_bytes = 0;
            bool is_compute = false;
            if (replay_rec->loaded_record(i, &sp, &smods)) {
                is_compute = sp.kind == kReplayCompute;
                for (const ReplayModule& m : smods) {
                    if (m.kind == kReplayModulePack && run->pack) total_bytes += run->pack->entry_length(m.pack_hash);
                    else total_bytes += m.text.size();
                }
            }
            record_bytes[i] = total_bytes;
            record_is_compute[i] = is_compute ? 1u : 0u;
            entries.push_back(ReplayScheduleEntry{i, total_bytes, is_compute});
        }
        auto sched = std::make_shared<ReplayScheduleState>();
        sched->queues = build_replay_priority_queues(entries, kHugeShaderBytes, kGiantShaderBytes,
                                                     kFastLanePrioritySmallBytes);
        sched->queues.non_giant_order = interleave_replay_lighting_compute(
            sched->queues.non_giant_order, record_bytes, record_is_compute, kHugeShaderBytes);
        std::lock_guard<std::mutex> llock(g_replay_lru_mu);
        g_replay_lrus[run.get()].schedule = std::move(sched);
    }
    replay_run = run;
    for (uint32_t i = 0; i < worker_count; ++i) {
        run->active.fetch_add(1);
        replay_workers.emplace_back([this, run] {
            os::name_this_thread(L"pg6-pipe-replay");
            replay_worker(*run);
            if (run->active.fetch_sub(1) == 1) {  // the last builder: the pipelines keep their modules alive
                std::lock_guard<std::mutex> lock(run->mu);
                run->modules.clear();
                run->layouts.clear();
                replay_lru_erase_run(run.get());
            }
        });
    }
}

void NativeExecutor::Impl::replay_worker(ReplayRun& run) {
    ReplayPipeline p;
    std::vector<ReplayModule> mods;
    const size_t total = replay_rec->loaded_count();
    std::shared_ptr<ReplayScheduleState> sched;
    {
        std::lock_guard<std::mutex> llock(g_replay_lru_mu);
        if (auto lit = g_replay_lrus.find(&run); lit != g_replay_lrus.end()) sched = lit->second.schedule;
    }
    while (!run.stop.load()) {
        size_t i = SIZE_MAX;
        bool acquired_gate = false;
        bool acquired_giant = false;
        if (sched) {
            const size_t g_total = sched->queues.giant_order.size();
            const size_t ng_total = sched->queues.non_giant_order.size();
            // After the early chronological prefix warms up, interleave 1 giant (>=512 KiB) per 8
            // real non-giants whenever no huge/giant compile is in flight and the gate has headroom,
            // so --pipeline-replay-threads 1 never starves either P2187/P2359 lighting shaders or giants.
            const size_t ng_pos = sched->non_giant_next.load(std::memory_order_relaxed);
            const size_t g_pos = sched->giant_next.load(std::memory_order_relaxed);
            if (replay_giant_turn_ready(ng_pos, ng_total, g_pos, g_total,
                                        sched->ng_cooldown.load(std::memory_order_relaxed),
                                        g_huge_compiles_inflight.load(std::memory_order_relaxed))) {
                const uint32_t cap = g_gate.cap();
                const int64_t pending = g_compile_pending.load(std::memory_order_relaxed);
                if (replay_can_acquire_gate_slot(g_gate.inflight(), cap, pending, /*is_giant=*/true,
                                                 g_giant_compiles_inflight.load(std::memory_order_relaxed)) &&
                    try_acquire_capped_slot(g_giant_compiles_inflight, kMaxGiantCompilesInflight)) {
                    if (g_gate.try_begin()) {
                        const size_t gi = sched->giant_next.fetch_add(1, std::memory_order_relaxed);
                        if (gi < g_total) {
                            i = sched->queues.giant_order[gi];
                            acquired_giant = true;
                            acquired_gate = true;
                            sched->ng_cooldown.store(kReplayNonGiantsPerGiant, std::memory_order_relaxed);
                        } else {
                            g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
                            g_gate.end();
                        }
                    } else {
                        g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
                    }
                }
            }
            if (i == SIZE_MAX) {
                const size_t ngi = sched->non_giant_next.fetch_add(1, std::memory_order_relaxed);
                if (ngi < ng_total) {
                    i = sched->queues.non_giant_order[ngi];
                } else {
                    const size_t gi = sched->giant_next.fetch_add(1, std::memory_order_relaxed);
                    if (gi < g_total) i = sched->queues.giant_order[gi];
                }
            }
        } else {
            const size_t idx = run.next.fetch_add(1);
            if (idx < total) i = idx;
        }
        if (i == SIZE_MAX) break;
        if (!replay_rec->loaded_record(i, &p, &mods)) {
            if (acquired_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            if (acquired_gate) g_gate.end();
            ++run.skipped;
            replay_rec->mark_loaded(i, 3);
            continue;
        }
        uint64_t total_bytes = 0;
        for (const ReplayModule& m : mods) {
            if (m.kind == kReplayModulePack && run.pack) total_bytes += run.pack->entry_length(m.pack_hash);
            else total_bytes += m.text.size();
        }
        const bool is_huge = total_bytes >= kHugeShaderBytes;
        const bool is_giant = acquired_giant || (total_bytes >= kGiantShaderBytes);
        replay_rec->mark_loaded(i, 1);
        while (!acquired_gate && !run.stop.load()) {
            // Respect the hard compile gate, reserve headroom for active title compiles, and
            // atomically serialize replay giants to 1 so two replay threads never occupy both Dawn
            // worker threads at once.
            const uint32_t cap = g_gate.cap();
            if (replay_can_acquire_gate_slot(g_gate.inflight(), cap, g_compile_pending.load(std::memory_order_relaxed),
                                             is_giant, g_giant_compiles_inflight.load(std::memory_order_relaxed))) {
                if (!is_giant || try_acquire_capped_slot(g_giant_compiles_inflight, kMaxGiantCompilesInflight)) {
                    acquired_giant = is_giant;
                    if (g_gate.try_begin()) {
                        acquired_gate = true;
                        break;
                    }
                    if (acquired_giant) {
                        g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
                        acquired_giant = false;
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!acquired_gate) break;
        if (run.stop.load()) {
            if (acquired_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
            g_gate.end();
            break;
        }
        if (is_huge) g_huge_compiles_inflight.fetch_add(1, std::memory_order_relaxed);
        const uint64_t t0 = now_ns();
        const int r = replay_build(run, p, mods);  // 1 built, 0 failed, 2 the title created it first, -1 stopped
        if (acquired_giant) g_giant_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
        if (is_huge) g_huge_compiles_inflight.fetch_sub(1, std::memory_order_relaxed);
        g_gate.end();
        if (r < 0) break;
        run.build_ns += now_ns() - t0;
        replay_rec->mark_loaded(i, r ? 2 : 3);
        if (r == 2) {  // the title own creation of it is the record; nothing was built here
            if (sched && acquired_giant) sched->ng_cooldown.store(0u, std::memory_order_relaxed);
            run.finished_ns = now_ns() - run.start_ns;
            continue;
        }
        if (sched && !is_giant) {
            size_t cd = sched->ng_cooldown.load(std::memory_order_relaxed);
            while (cd > 0u && !sched->ng_cooldown.compare_exchange_weak(cd, cd - 1u, std::memory_order_relaxed)) {}
        }
        ++(r ? run.built : run.failed);
        run.finished_ns = now_ns() - run.start_ns;
    }
}

wgpu::ShaderModule NativeExecutor::Impl::replay_module(ReplayRun& run, const ReplayModule& m) {
    {
        std::lock_guard<std::mutex> lock(run.mu);
        if (auto it = run.modules.find(m.key); it != run.modules.end()) {
            std::lock_guard<std::mutex> llock(g_replay_lru_mu);
            if (auto lit = g_replay_lrus.find(&run); lit != g_replay_lrus.end()) lit->second.touch(m.key);
            return it->second;
        }
    }
    std::string text;
    if (m.kind == kReplayModulePack) {
        ShaderEntry e;
        e.hash = m.pack_hash;
        e.group0_binding_shift = m.shift;
        std::optional<std::string> t = pack_text(run.pack, e);  // what ensure_shader / the shader workers compile
        if (!t || t->empty()) return nullptr;
        text = std::move(*t);
    } else {
        text = m.text;
    }
    text = dawn_wgsl(text);  // as the title's creations hand it to Dawn: the same module in Dawn's cache
    const uint64_t wgsl_bytes = text.size();
    const uint64_t reserve = tint_peak_estimate(wgsl_bytes);
    if (run.stop.load() || !acquire_compile_budget(reserve)) return nullptr;
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {text.data(), text.size()};
    wgpu::ShaderModuleDescriptor desc{};
    desc.nextInChain = &wgsl;
    wgpu::ShaderModule sm = device.CreateShaderModule(&desc);
    g_budget.release(reserve);
    if (!sm) return nullptr;
    // Giant shaders are returned directly to replay_build without pinning their Tint AST in run.modules.
    if (wgsl_bytes > kReplayModuleLruMaxSingleBytes) return sm;
    std::lock_guard<std::mutex> lock(run.mu);
    auto [it, inserted] = run.modules.try_emplace(m.key, sm);
    wgpu::ShaderModule out = it->second;
    std::lock_guard<std::mutex> llock(g_replay_lru_mu);
    ReplayModuleLru& lru = g_replay_lrus[&run];
    if (inserted) lru.insert_and_trim(m.key, wgsl_bytes, run.modules);
    else lru.touch(m.key);
    return out;
}

wgpu::PipelineLayout NativeExecutor::Impl::replay_layout(ReplayRun& run, const ReplayLayout& layout) {
    ReplayPipeline probe;  // the layout's encoding is its cache key
    probe.kind = kReplayCompute;
    probe.has_layout = 1;
    probe.layout = layout;
    const std::vector<uint8_t> enc = encode_replay_pipeline(probe);
    const uint64_t key = replay_fnv1a64(enc.data(), enc.size());
    {
        std::lock_guard<std::mutex> lock(run.mu);
        if (auto it = run.layouts.find(key); it != run.layouts.end()) return it->second;
    }
    std::vector<wgpu::BindGroupLayout> bgls(layout.groups.size());
    for (size_t g = 0; g < layout.groups.size(); ++g) {
        if (!layout.groups[g]) continue;
        const std::vector<wgpu::BindGroupLayoutEntry> entries = rebuild_bgl_entries(*layout.groups[g]);
        wgpu::BindGroupLayoutDescriptor d{};
        d.entryCount = entries.size();
        d.entries = entries.data();
        bgls[g] = device.CreateBindGroupLayout(&d);
    }
    wgpu::PipelineLayoutDescriptor pd{};
    pd.bindGroupLayoutCount = bgls.size();
    pd.bindGroupLayouts = bgls.data();
    pd.immediateSize = layout.immediate_size;
    wgpu::PipelineLayout pl = device.CreatePipelineLayout(&pd);
    std::lock_guard<std::mutex> lock(run.mu);
    if (run.layouts.size() >= kReplayLayoutCacheMaxCount && run.layouts.find(key) == run.layouts.end())
        run.layouts.clear();
    return run.layouts.try_emplace(key, pl).first->second;
}

// One recorded pipeline, created like the title would (async, so Dawn's worker threads compile it).
int NativeExecutor::Impl::replay_build(ReplayRun& run, const ReplayPipeline& p, const std::vector<ReplayModule>& mods) {
    // Claim in join_table BEFORE parsing Tint WGSL modules or creating layouts, so title_first
    // pipelines skip in microseconds instead of stalling 1-thread replay on wasted Tint parses.
    const std::string key = replay_key(p);
    if (join_table.claim_replay(key) != JoinTable<JoinedPipe>::ReplayClaim::Build) {
        ++run.skipped_title;  // the title asked for it first: it compiles it, nothing to replay
        return 2;
    }
    auto fail_claim = [&]() -> int {
        const int code = run.stop.load() ? -1 : 0;
        if (join_table.abandon(key)) return code;
        JoinOutcome<JoinedPipe> o;
        o.message = run.stop.load() ? "the pipeline replay stopped before the compile finished"
                                    : "the pipeline replay build failed";
        join_table.finish(key, o);
        return code;
    };
    std::unordered_map<uint64_t, wgpu::ShaderModule> local;
    for (const ReplayModule& m : mods) {
        wgpu::ShaderModule sm = replay_module(run, m);
        if (!sm) return fail_claim();
        local.emplace(m.key, std::move(sm));
    }
    wgpu::PipelineLayout layout;
    if (p.has_layout && !(layout = replay_layout(run, p.layout))) return fail_claim();
    ReplayDescriptor d;
    auto module_of = [&](uint64_t k) {
        auto it = local.find(k);
        return it == local.end() ? wgpu::ShaderModule() : it->second;
    };
    if (!d.build(p, module_of, layout)) return fail_claim();
    auto state = std::make_shared<PendingPipe>();
    wgpu::Future f;
    if (p.kind == kReplayCompute) {
        f = device.CreateComputePipelineAsync(
            &d.compute, wgpu::CallbackMode::WaitAnyOnly,
            [state](wgpu::CreatePipelineAsyncStatus s, wgpu::ComputePipeline pl, wgpu::StringView msg) {
                state->status = s;
                state->compute = std::move(pl);
                if (s != wgpu::CreatePipelineAsyncStatus::Success) state->message = to_string(msg);
                state->done = true;
            });
    } else {
        f = device.CreateRenderPipelineAsync(
            &d.render, wgpu::CallbackMode::WaitAnyOnly,
            [state](wgpu::CreatePipelineAsyncStatus s, wgpu::RenderPipeline pl, wgpu::StringView msg) {
                state->status = s;
                state->render = std::move(pl);
                if (s != wgpu::CreatePipelineAsyncStatus::Success) state->message = to_string(msg);
                state->done = true;
            });
    }
    // A stop abandons the compile unless a title joined it: that one is waited for (bounded: a lost device
    // may never complete it) and answered.
    uint32_t stopped_waits = 0;
    while (instance.WaitAny(f, 50ull * 1000000ull) != wgpu::WaitStatus::Success) {
        if (!run.stop.load()) continue;
        if (join_table.abandon(key)) return -1;
        if (++stopped_waits > 40) {
            JoinOutcome<JoinedPipe> o;
            o.message = "the pipeline replay stopped before the compile finished";
            join_table.finish(key, o);
            return -1;
        }
    }
    JoinOutcome<JoinedPipe> o;
    o.ok = state->status == wgpu::CreatePipelineAsyncStatus::Success && (state->render || state->compute);
    if (o.ok) {
        o.value.render = state->render;
        o.value.compute = state->compute;
    } else {
        o.message = state->message.empty() ? "the pipeline replay build failed" : state->message;
    }
    join_table.finish(key, o);
    if (!o.ok) return 0;
    uint64_t retained_bytes = 0;
    for (const ReplayModule& m : mods) {
        if (m.kind == kReplayModulePack && run.pack) retained_bytes += run.pack->entry_length(m.pack_hash);
        else retained_bytes += m.text.size();
    }
    std::lock_guard<std::mutex> lock(run.mu);
    std::lock_guard<std::mutex> llock(g_replay_lru_mu);
    ReplayModuleLru& lru = g_replay_lrus[&run];
    if (state->render) {
        const size_t slot = replay_retain_slot_select(lru.render_slot_bytes, lru.render_cursor,
                                                      lru.render_heavy_cursor, kReplayRetainedPipeCap,
                                                      retained_bytes, kHugeShaderBytes, kGiantShaderBytes);
        if (slot < run.render.size()) run.render[slot] = std::move(state->render);
        else if (slot == run.render.size()) run.render.push_back(std::move(state->render));
    }
    if (state->compute) {
        const size_t slot = replay_retain_slot_select(lru.compute_slot_bytes, lru.compute_cursor,
                                                      lru.compute_heavy_cursor, kReplayRetainedPipeCap,
                                                      retained_bytes, kHugeShaderBytes, kGiantShaderBytes);
        if (slot < run.compute.size()) run.compute[slot] = std::move(state->compute);
        else if (slot == run.compute.size()) run.compute.push_back(std::move(state->compute));
    }
    return 1;
}

void NativeExecutor::Impl::replay_wait() {
    for (std::thread& t : replay_workers)
        if (t.joinable()) t.join();
    replay_workers.clear();
}

void NativeExecutor::Impl::replay_save(bool background) {
    if (!replay_recording || !replay_rec || replay_path.empty() || !replay_rec->take_dirty()) return;
    if (replay_save_thread.joinable()) replay_save_thread.join();
    ++replay_saves;
    auto job = [rec = replay_rec, path = replay_path, id = replay_pack_id, background] {
        if (background) os::name_this_thread(L"pg6-native-replay-save");
        const playgta6::os::HostAllocTagScope alloc_tag(playgta6::os::HostAllocTag::ExecReplay);
        if (!write_replay_file(path, encode_replay_file(rec->snapshot(id))))
            std::fprintf(stderr, "[native_exec] pipeline replay: cannot write %s\n", path.c_str());
    };
    if (background) replay_save_thread = std::thread(job);
    else job();
}

// Every 60 s while recording (a run cut short by the harness still leaves its file).
void NativeExecutor::Impl::replay_maybe_save() {
    if (!replay_recording) return;
    const uint64_t t = now_ns();
    if (t - replay_last_save_ns < 60ull * 1000000000ull) return;
    replay_last_save_ns = t;
    replay_save(true);
}

void NativeExecutor::Impl::replay_end() {
    if (replay_run) replay_run->stop = true;
    replay_wait();
    if (replay_run) {
        std::lock_guard<std::mutex> lock(replay_run->mu);
        replay_run->modules.clear();
        replay_run->layouts.clear();
        replay_lru_erase_run(replay_run.get());
    }
    join_table.clear("the pipeline replay ended");
    if (replay_save_thread.joinable()) replay_save_thread.join();
    replay_save(false);
}

}  // namespace playgta6::gpu::native_exec
