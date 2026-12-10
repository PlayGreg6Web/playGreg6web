// NativeExecutor::Impl translation unit: native_exec_stall_inflight.cpp
#include "gpu/native_exec/native_executor_impl.h"

namespace playgta6::gpu::native_exec {

// After a device was made: its D3D12 objects and a new fence (D3D12 backend only); starts the watcher.
void NativeExecutor::Impl::stall_attach() {
#ifdef _WIN32
    if (const char* v = std::getenv("PG6_HANG_LOCATE"); v && *v && *v != '0' && !locate_on) {
        locate_on = true;
        std::fprintf(stderr, "[native_exec] hang locate: on (per-submit op log, printed at a GPU stall)\n");
    }
    if (!stall_configured) {
        gpu_stall_threshold = options.gpu_stall_ms >= 0 ? static_cast<uint64_t>(options.gpu_stall_ms) * 1000000ull
                                                        : gpu_stall_threshold_ns(std::getenv("PG6_GPU_STALL_MS"));
        gpu_stall_action = resolve_gpu_stall_action(options.gpu_stall_action, std::getenv("PG6_GPU_STALL_REMOVE"));
    }
    if (gpu_stall_threshold == 0 || !device || adapter.backend != "d3d12") return;
    Microsoft::WRL::ComPtr<ID3D12Device> d3d = dawn::native::d3d12::GetD3D12Device(device.Get());
    Microsoft::WRL::ComPtr<ID3D12CommandQueue> cq = dawn::native::d3d12::GetD3D12CommandQueue(device.Get());
    Microsoft::WRL::ComPtr<ID3D12Fence> fence;
    if (!d3d || !cq || FAILED(d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return;
    {
        std::lock_guard<std::mutex> lock(stall_mu);
        stall_device = std::move(d3d);
        stall_queue = std::move(cq);
        stall_fence = std::move(fence);
        stall_signaled = 0;
        if (locate_on) {
            std::lock_guard<std::mutex> l(locate_mu);
            locate_submits.clear();  // their fence values were the old fence's
        }
        if (!stall_configured) {
            stall_configured = true;
            stall_mon = GpuStallMonitor(gpu_stall_threshold, gpu_stall_action);
        }
        stall_mon.reset();
    }
    if (!stall_thread.joinable()) stall_thread = std::thread([this] { stall_loop(); });
    journal_host = true;
#endif
}

// Before the device goes (recovery release, teardown): the watcher lets go of its D3D12 objects.
void NativeExecutor::Impl::stall_detach() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(stall_mu);
    stall_fence.Reset();
    stall_queue.Reset();
    stall_device.Reset();
    stall_signaled = 0;
    stall_mon.reset();
#endif
}

void NativeExecutor::Impl::stall_shutdown() {
#ifdef _WIN32
    {
        std::lock_guard<std::mutex> lock(stall_mu);
        stall_stop = true;
    }
    stall_cv.notify_all();
    if (stall_thread.joinable()) stall_thread.join();
    journal_host = false;
    stall_detach();
#endif
}

// Wakes the watcher for queued journal work (journal_publish). The empty lock closes the gap between
// its predicate check and its wait, so the notify cannot be lost.
void NativeExecutor::Impl::stall_wake() {
#ifdef _WIN32
    { std::lock_guard<std::mutex> lock(stall_mu); }
    stall_cv.notify_one();
#endif
}

// On the executor thread, right after a tracked queue.Submit (Dawn has executed and signaled it).
void NativeExecutor::Impl::stall_signal() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(stall_mu);
    if (stall_queue && stall_fence) stall_queue->Signal(stall_fence.Get(), ++stall_signaled);
#endif
}

#ifdef _WIN32
void NativeExecutor::Impl::stall_loop() {
    playgta6::os::name_this_thread(L"pg6-gpu-stall");
    std::unique_lock<std::mutex> lock(stall_mu);
    uint64_t next_step = 0;
    // Hang locate: the fence is sampled every 10 ms; at the device's removal, how long it had not moved and
    // the ops of the first submit it had not passed.
    const ID3D12Fence* loc_fence = nullptr;
    uint64_t loc_completed = 0, loc_progress_ns = 0;
    bool loc_printed = false;
    while (!stall_stop) {
        // Also the off-thread journal's drain (journal_queue_model.h): this thread is idle otherwise.
        stall_cv.wait_for(lock, std::chrono::milliseconds(locate_on ? 10 : 250), [&] { return stall_stop || journal_q.ready(); });
        if (journal_q.ready()) {
            lock.unlock();  // stall_signal must not wait for the copies
            journal_drain();
            lock.lock();
        }
        if (stall_stop || !stall_fence) continue;
        const uint64_t now = now_ns();
        if (locate_on) {
            const uint64_t c = stall_fence->GetCompletedValue();
            if (loc_fence != stall_fence.Get()) {
                loc_fence = stall_fence.Get();
                loc_completed = 0, loc_progress_ns = now, loc_printed = false;
            }
            if (c == UINT64_MAX) {
                if (!loc_printed) {
                    loc_printed = true;
                    const uint64_t signaled = stall_signaled;
                    std::fprintf(stderr,
                                 "[native_exec] hang locate: device removed; the fence had not moved for %llu ms (at %llu, "
                                 "%llu signaled)\n",
                                 static_cast<unsigned long long>((now - loc_progress_ns) / 1000000ull),
                                 static_cast<unsigned long long>(loc_completed), static_cast<unsigned long long>(signaled));
                    lock.unlock();
                    locate_print(loc_completed);
                    lock.lock();
                }
            } else if (c != loc_completed || c >= stall_signaled) {
                loc_completed = c;
                loc_progress_ns = now;
            }
        }
        if (now < next_step) continue;  // journal wake-ups: the watch keeps its ~250 ms sample cadence
        next_step = now + 200ull * 1000000ull;
        const uint64_t completed = stall_fence->GetCompletedValue();
        const uint64_t signaled = stall_signaled;
        const GpuStallMonitor::Step st = stall_mon.step(signaled, completed, now);
        if (st.stalled_ns > gpu_stall_max_ns.load()) gpu_stall_max_ns.store(st.stalled_ns);
        if (!st.fired) continue;
        Microsoft::WRL::ComPtr<ID3D12Device5> d5;
        if (st.action != GpuStallAction::Report) stall_device.As(&d5);
        // Without stall_mu: the host's callback and the device removal must not hold back stall_signal.
        lock.unlock();
        stall_fire(st, completed, signaled, d5.Get());
        lock.lock();
    }
}
#endif

#ifdef _WIN32
void NativeExecutor::Impl::stall_fire(const GpuStallMonitor::Step& st, uint64_t completed, uint64_t signaled, ID3D12Device5* d5) {
    ++gpu_stall_events;
    const std::string record = stall_build_record(st.action, st.stalled_ns, completed, signaled);
    {
        std::lock_guard<std::mutex> lock(stall_record_mu);
        gpu_stall_last = record;
    }
    std::fprintf(stderr, "[native_exec] GPU stall: nothing completed for %llu ms (fence %llu of %llu): %s\n",
                 static_cast<unsigned long long>(st.stalled_ns / 1000000ull), static_cast<unsigned long long>(completed),
                 static_cast<unsigned long long>(signaled),
                 st.action == GpuStallAction::Stop      ? "stopping the run"
                 : st.action == GpuStallAction::Recover ? "removing the device so the recovery runs"
                                                        : "reported only");
    std::fprintf(stderr, "[native_exec] GPU stall record: %s\n", record.c_str());
    if (st.action == GpuStallAction::Stop) {
        ++gpu_stall_stops;
        gpu_stall_stop.store(true, std::memory_order_release);
        if (options.on_gpu_stall) options.on_gpu_stall(record);
    }
    if (!d5) return;
    ++gpu_stall_removals;
    d5->RemoveDevice();  // Dawn's waits return (a blocked CreateCommandEncoder / Submit)
}
#endif

// The stall record: the oldest unfinished submit (its pipelines included) from the in-flight record and
// the guest-side counters. Thread-safe against the executor thread's inflight updates.
std::string NativeExecutor::Impl::stall_build_record(GpuStallAction action, uint64_t stalled_ns, uint64_t completed, uint64_t signaled) {
    std::string oldest;
    uint64_t count = 0;
    {
        std::lock_guard<std::mutex> lock(inflight_mu);
        count = inflight.kept().size() + inflight.dropped_summary().count;
        if (const InflightSubmit* f = inflight.oldest()) oldest = submit_json(*f, now_ns(), true);
    }
    const std::string guest = options.gpu_stall_guest_context ? options.gpu_stall_guest_context() : std::string();
    return gpu_stall_record_json(action, stalled_ns, gpu_stall_threshold, completed, signaled, count, oldest, guest);
}

// The Stop stall ends the run like an unrecoverable loss: faulted(), poll() false, the fault record is the
// stall record. Always false.
bool NativeExecutor::Impl::fail_stall() {
    if (fatal) return false;
    fatal = true;
    lost = true;
    stats.faulted = true;
    {
        std::lock_guard<std::mutex> lock(stall_record_mu);
        stats.fault_record = gpu_stall_last.empty() ? std::string("{\"kind\": \"gpu_stall\"}") : gpu_stall_last;
    }
    return false;
}

// A dispatch that never ends: two nested loops bounded by 0xffffffff read from a storage buffer (so no
// compiler can drop or bound them), each invocation's result written out. Its own command buffer.
void NativeExecutor::Impl::debug_hang_gpu() {
    if (!device || lost) return;
    static const char* const kHangWgsl = R"(
@group(0) @binding(0) var<storage, read_write> b: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
var acc = g.x;
let n = b[0];
let m = b[1];
for (var i = 0u; i < n; i = i + 1u) {
    for (var j = 0u; j < m; j = j + 1u) {
        acc = acc * 1664525u + 1013904223u + j;
    }
    if (acc == 0x9e3779b9u) {
        b[2] = i;
    }
}
b[4u + (g.x & 1023u)] = acc;
}
)";
    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = {kHangWgsl, WGPU_STRLEN};
    wgpu::ShaderModuleDescriptor md{};
    md.nextInChain = &wgsl;
    md.label = {"playgta6-debug-hang", WGPU_STRLEN};
    wgpu::ComputePipelineDescriptor cd{};
    cd.compute.module = device.CreateShaderModule(&md);
    cd.compute.entryPoint = {"main", 4};
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&cd);
    wgpu::BufferDescriptor bd{};
    bd.size = 4096 + 16;
    bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
    wgpu::Buffer buf = device.CreateBuffer(&bd);
    const uint32_t bounds[2] = {0xffffffffu, 0xffffffffu};
    queue.WriteBuffer(buf, 0, bounds, sizeof bounds);
    wgpu::BindGroupEntry be{};
    be.binding = 0;
    be.buffer = buf;
    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = pipe.GetBindGroupLayout(0);
    bgd.entryCount = 1;
    bgd.entries = &be;
    wgpu::BindGroup bg = device.CreateBindGroup(&bgd);
    wgpu::CommandEncoder enc = device.CreateCommandEncoder();
    wgpu::ComputePassEncoder cp = enc.BeginComputePass();
    cp.SetPipeline(pipe);
    cp.SetBindGroup(0, bg);
    cp.DispatchWorkgroups(1024);
    cp.End();
    wgpu::CommandBuffer cb = enc.Finish();
    queue.Submit(1, &cb);
    pending_queue_write_bytes = 0;
    ++stats.debug_gpu_hangs;
    std::fprintf(stderr, "[native_exec] debug: submitted a GPU hang (frame %llu)\n",
                 static_cast<unsigned long long>(stats.frames_submitted));
}

// A pass is about to be encoded: its estimated GPU time (the measured average of its timing key) is added
// to the submit being built (submit_budget_ns, and the in-flight record of a lost device).
void NativeExecutor::Impl::note_pass_estimate(uint64_t hash, d3d12_guest::GpuPassKind kind) {
    ++sub_passes;
    if (!time_table) return;
    d3d12_guest::GpuTimeTable::Stats st;
    if (!time_table->lookup(hash, kind, &st)) return;
    const uint64_t avg = st.total_ns / st.passes;
    sub_est_ns += avg;
    sub_est_max_ns += st.max_ns;
    sub_est_worst_ns += std::max(avg, st.recent_max_ns);
    if (avg > sub_top_ns) {
        sub_top_ns = avg;
        sub_top_max_ns = st.max_ns;
        sub_top_hash = hash;
        sub_top_compute = kind == d3d12_guest::GpuPassKind::Compute;
    }
}

SubPipeKey NativeExecutor::Impl::sub_pipe_key(const std::optional<uint32_t>& active) const {
    SubPipeKey k;
    if (!active) return k;
    k.hash = compute_hash_of(*active);
    if (auto it = compute_inline_hash.find(*active); it != compute_inline_hash.end()) k.inline_hash = it->second;
    return k;
}

void NativeExecutor::Impl::note_sub_dispatch(const std::optional<uint32_t>& active, uint64_t groups, bool indirect) {
    const SubPipeKey k = sub_pipe_key(active);
    sub_pipes.note(k, groups, indirect);
    if (options.breadcrumbs) bc_log.note_dispatch(k, indirect);
}

// A pass of the open submit ended (before the encoder is cut): its table entry.
void NativeExecutor::Impl::breadcrumb_pass_end(bool compute, uint64_t key) {
    locate_note(LocateKind::PassEnd, 0, key, compute ? 1 : 0, 0, 0);
    if (!options.breadcrumbs) return;
    bc_log.end_pass(compute, key, static_cast<uint32_t>(std::min<uint64_t>(stats.draws - bc_draws0, 0xffffffffu)));
    bc_draws0 = stats.draws;
    ++stats.breadcrumb_passes;
}

void NativeExecutor::Impl::locate_note(LocateKind kind, uint32_t pipeline, uint64_t key, uint32_t a, uint32_t b, uint32_t c,
                                       uint64_t offset) {
    if (!locate_on) return;
    if (locate_open.ops.size() >= kLocateOps) {
        ++locate_open.dropped;
        return;
    }
    LocateOp op;
    op.kind = kind;
    op.pipeline = pipeline;
    op.key = key;
    op.a = a, op.b = b, op.c = c;
    op.offset = offset;
    locate_open.ops.push_back(op);
}

void NativeExecutor::Impl::locate_note_compute(LocateKind kind, const std::optional<uint32_t>& active, uint32_t a, uint32_t b,
                                               uint32_t c, uint64_t offset) {
    if (!locate_on) return;
    const SubPipeKey k = sub_pipe_key(active);
    locate_note(kind, active.value_or(0), k.hash ? k.hash : k.inline_hash, a, b, c, offset);
}

void NativeExecutor::Impl::locate_seal(uint64_t seq, uint64_t frame, uint64_t fence) {
    locate_open.seq = seq;
    locate_open.frame = frame;
    locate_open.fence = fence;
    locate_open.t_ns = now_ns();
    std::lock_guard<std::mutex> lock(locate_mu);
    if (locate_submits.size() >= kLocateSubmits) locate_submits.pop_front();
    locate_submits.push_back(std::move(locate_open));
    locate_open = LocateSubmit{};
}

// On the stall thread: the ops of the first submit the stall fence has not passed (it holds the op that does
// not end), then a one-line summary of the next few.
void NativeExecutor::Impl::locate_print(uint64_t completed) {
    static const char* const kNames[] = {"dispatch", "dispatch_indirect", "helper_dispatch", "draw",
                                         "draw_indexed", "draw_indirect", "draw_indexed_indirect", "pass_end"};
    std::lock_guard<std::mutex> lock(locate_mu);
    size_t at = 0;
    while (at < locate_submits.size() && locate_submits[at].fence <= completed) ++at;
    if (at == locate_submits.size()) {
        std::fprintf(stderr, "[native_exec] hang locate: no kept submit past fence %llu (%zu kept)\n",
                     static_cast<unsigned long long>(completed), locate_submits.size());
        return;
    }
    const uint64_t now = now_ns();
    for (size_t s = at; s < std::min(locate_submits.size(), at + 4); ++s) {
        const LocateSubmit& sub = locate_submits[s];
        std::map<std::string, uint32_t> kinds;
        for (const LocateOp& op : sub.ops) ++kinds[kNames[static_cast<int>(op.kind)]];
        std::string line;
        for (const auto& [k, v] : kinds) line += " " + k + "=" + std::to_string(v);
        std::fprintf(stderr, "[native_exec] hang locate: %s submit %llu fence %llu frame %llu age %llu ms, %zu ops%s%s\n",
                     s == at ? "STUCK" : "after", static_cast<unsigned long long>(sub.seq),
                     static_cast<unsigned long long>(sub.fence), static_cast<unsigned long long>(sub.frame),
                     static_cast<unsigned long long>((now - sub.t_ns) / 1000000ull), sub.ops.size(), line.c_str(),
                     sub.dropped ? (" (+" + std::to_string(sub.dropped) + " not kept)").c_str() : "");
        if (s != at) continue;
        for (size_t i = 0; i < sub.ops.size(); ++i) {
            if (sub.ops.size() > 96 && i == 48) {
                std::fprintf(stderr, "[native_exec] hang locate:   ... %zu ops ...\n", sub.ops.size() - 96);
                i = sub.ops.size() - 48;
            }
            const LocateOp& op = sub.ops[i];
            std::fprintf(stderr, "[native_exec] hang locate:   op %zu %s%s pipeline %u key %s args %u %u %u off %llu\n", i,
                         kNames[static_cast<int>(op.kind)], op.kind == LocateKind::PassEnd ? (op.a ? "(compute)" : "(render)") : "",
                         op.pipeline, inflight_hash_hex(op.key).c_str(), op.a, op.b, op.c,
                         static_cast<unsigned long long>(op.offset));
        }
    }
}

// At a loss: the oldest incomplete submits' pass tables (stats.device_lost_breadcrumb).
void NativeExecutor::Impl::breadcrumb_at_loss() {
    if (!options.breadcrumbs || bc_log.submits().empty()) return;
    std::string o = "{\"submits\": [";
    size_t n = 0;
    for (const BreadcrumbSubmit& sub : bc_log.submits()) {
        if (n >= 3) break;  // the oldest incomplete ones: a hang is almost always the first
        if (n++) o += ", ";
        o += BreadcrumbLog::json(sub);
    }
    o += "]}";
    stats.device_lost_breadcrumb = o;
    std::fprintf(stderr, "[native_exec] breadcrumbs at the loss: %s\n", o.c_str());
    bc_log.clear();
}

uint32_t NativeExecutor::Impl::clamp_draw_instances(uint32_t per_instance, uint32_t instances) {
    const uint64_t work = uint64_t{per_instance} * instances;
    sub_max_draw_work = std::max(sub_max_draw_work, work);
    if (work <= kMaxDrawWork) return instances;
    ++stats.draws_clamped;
    return static_cast<uint32_t>(std::max<uint64_t>(1, kMaxDrawWork / std::max<uint32_t>(per_instance, 1)));
}

void NativeExecutor::Impl::track_submit(size_t command_buffers) {
    InflightSubmit f;
    f.seq = submit_seq++;
    f.t_ns = now_ns();
    f.frame = stats.frames_submitted;
    f.command_buffers = command_buffers;
    f.draws = stats.draws - sub_draws0;
    f.dispatches = stats.dispatches - sub_dispatches0;
    f.snapshot_bytes = stats.usage_snapshot_bytes - sub_snap0;
    f.indirect = sub_indirect;
    f.max_draw_work = sub_max_draw_work;
    f.max_groups = sub_max_groups;
    f.max_groups_hash = sub_max_groups_key.hash;
    f.max_groups_inline = sub_max_groups_key.inline_hash;
    sub_max_groups_key = {};
    sub_draws0 = stats.draws;
    sub_dispatches0 = stats.dispatches;
    sub_snap0 = stats.usage_snapshot_bytes;
    f.passes = sub_passes;
    stats.submit_passes_max = std::max(stats.submit_passes_max, sub_passes);
    stats.submit_indirect_max = std::max(stats.submit_indirect_max, sub_indirect);
    stats.submit_dispatches_max = std::max(stats.submit_dispatches_max, sub_direct);
    if (options.breadcrumbs) bc_log.seal(f.seq);
    if (dred_on) dred_seal(f.seq, f.dispatches, f.draws);
    f.est_ns = sub_est_ns;
    f.est_max_ns = sub_est_max_ns;
    f.top_hash = sub_top_hash;
    f.top_ns = sub_top_ns;
    f.top_max_ns = sub_top_max_ns;
    f.top_compute = sub_top_compute;
    f.pipes = sub_pipes.json();
    f.inlines = sub_pipes.inline_hashes();
    sub_pipes.clear();
    stats.submit_est_max_ns = std::max(stats.submit_est_max_ns, sub_est_ns);
    stats.submit_est_worst_max_ns = std::max(stats.submit_est_worst_max_ns, sub_est_worst_ns);
    sub_est_worst_ns = 0;
    sub_indirect = sub_direct = sub_max_draw_work = sub_max_groups = 0;
    sub_passes = sub_est_ns = sub_est_max_ns = sub_top_hash = sub_top_ns = sub_top_max_ns = 0;
    sub_top_compute = false;
    {
        std::lock_guard<std::mutex> lock(inflight_mu);
        inflight.track(f);
    }
    ++stats.submits_tracked;
    stall_signal();
    if (locate_on) locate_seal(f.seq, f.frame, stall_signaled);
    struct Done {
        Impl* self;
        uint64_t epoch;
    };
    queue.OnSubmittedWorkDone(
        wgpu::CallbackMode::AllowProcessEvents,
        [](wgpu::QueueWorkDoneStatus st, wgpu::StringView, Done* d) {
            if (st == wgpu::QueueWorkDoneStatus::Success && d->epoch == d->self->submit_epoch) d->self->submit_done();
            delete d;
        },
        new Done{this, submit_epoch});
}

void NativeExecutor::Impl::submit_done() {
    // A lost device completes its pending work-done callbacks: those submits did not finish, they stay
    // in flight for note_lost_inflight (the loss record) and their age is not a GPU time.
    if (lost) return;
    const uint64_t seq = submits_done++;
    const uint64_t t = now_ns();
    std::lock_guard<std::mutex> lock(inflight_mu);
    if (const InflightSubmit* f = inflight.oldest(); f && f->seq == seq) {
        const uint64_t dt = t - f->t_ns;
        if (dt > stats.submit_gpu_max_ns) {
            stats.submit_gpu_max_ns = dt;
            stats.submit_gpu_max_frame = f->frame;
        }
        submit_gpu_times.note(f->t_ns, t);
    }
    inflight.complete(seq);
    bc_log.complete(seq);
}

// The submits the GPU had not finished (JSON, oldest first) into stats.device_lost_inflight; kept when
// nothing is in flight any more (a second call for the same loss). The first entry is the oldest
// incomplete submit ("oldest_incomplete": true), the one a DEVICE_HUNG most likely is; submits beyond the
// record's capacity were newer and are summarised by a trailing {"dropped_newer": ...} entry.
void NativeExecutor::Impl::note_lost_inflight() {
    breadcrumb_at_loss();
    std::lock_guard<std::mutex> lock(inflight_mu);
    if (inflight.empty()) return;
    const uint64_t t = now_ns();
    std::string o = "[";
    for (const InflightSubmit& f : inflight.kept()) {
        if (o.size() > 1) o += ", ";
        o += submit_json(f, t, &f == inflight.oldest());
    }
    if (const auto d = inflight.dropped_summary(); d.count) {
        if (o.size() > 1) o += ", ";
        o += "{\"dropped_newer\": " + std::to_string(d.count) + ", \"first_seq\": " + std::to_string(d.first_seq) +
             ", \"last_seq\": " + std::to_string(d.last_seq) + ", \"first_frame\": " + std::to_string(d.first_frame) +
             ", \"last_frame\": " + std::to_string(d.last_frame) + ", \"draws\": " + std::to_string(d.draws) +
             ", \"dispatches\": " + std::to_string(d.dispatches) + "}";
    }
    o += "]";
    stats.device_lost_inflight = o;
    // The runtime helpers (inline modules) the record names, so their text hashes can be read.
    std::set<uint64_t> named;
    for (const InflightSubmit& f : inflight.kept())
        for (uint64_t h : f.inlines)
            if (named.insert(h).second)
                if (auto it = inline_sigs.find(h); it != inline_sigs.end())
                    std::fprintf(stderr, "[native_exec] in-flight inline cs %s: %s\n", hash_hex(h).c_str(), it->second.c_str());
    inflight.clear();
}

}  // namespace playgta6::gpu::native_exec
