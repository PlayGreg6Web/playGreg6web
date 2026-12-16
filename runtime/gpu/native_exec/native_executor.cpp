// Dawn-backed native executor public facade (lifecycle, packet entry points, accessors).
// Internal NativeExecutor::Impl methods are split across native_exec_*.cpp translation units.
#include "gpu/native_exec/native_executor_impl.h"
#include "gpu/native_exec/alias_scratch_content_cache.h"

namespace playgta6::gpu::native_exec {

std::unique_ptr<NativeExecutor> NativeExecutor::create(const ExecutorOptions& options, CreateStatus* status,
                                                       std::string* error) {
    CreateStatus local_status;
    std::string local_error;
    if (!status) status = &local_status;
    if (!error) error = &local_error;
    auto impl = std::make_unique<Impl>();
    g_compile_pending.store(0, std::memory_order_relaxed);
    g_gate.clear();
    g_shader_jobs_stop.store(false, std::memory_order_relaxed);
    g_slot_timeouts.store(0, std::memory_order_relaxed);
    g_huge_compiles_inflight.store(0, std::memory_order_relaxed);
    g_giant_compiles_inflight.store(0, std::memory_order_relaxed);
    {
        // The compile memory budget: PG6_COMPILE_BUDGET_MB, else what is left under the browser's private-RAM ceiling.
        const CompileBudgetPolicy bp = resolve_compile_budget(std::getenv("PG6_COMPILE_BUDGET_MB"));
        g_budget_fixed_bytes.store(bp.fixed ? bp.fixed_bytes : 0, std::memory_order_relaxed);
        g_budget_min_bytes.store(~uint64_t{0}, std::memory_order_relaxed);
        g_budget_waits.store(0, std::memory_order_relaxed);
        g_budget_wait_ns.store(0, std::memory_order_relaxed);
        g_budget_timeouts.store(0, std::memory_order_relaxed);
        g_budget.clear_peak();
        impl->stats.compile_budget_source = bp.fixed ? "env" : "headroom";
    }
    impl->options = options;
    // PG6_FORCE_WARP=1: Dawn's software adapter even where the caller did not ask for it (GPU-less CI, a test run that must not
    // touch the real GPU).
    if (const char* w = std::getenv("PG6_FORCE_WARP"); w && w[0] == '1') impl->options.force_fallback_adapter = true;
    impl->journal_init_budget();
    {
        // Env overrides for diagnosis (PG6_PIPELINE_WAIT_MS / PG6_PIPELINE_WAIT_FULLSCREEN_MS: ms, "inf", "0").
        uint64_t fr = impl->options.pipeline_wait_frame_ns, fs = impl->options.pipeline_wait_fullscreen_ns;
        parse_pipe_wait_ms(std::getenv("PG6_PIPELINE_WAIT_MS"), &fr);
        parse_pipe_wait_ms(std::getenv("PG6_PIPELINE_WAIT_FULLSCREEN_MS"), &fs);
        impl->pipe_budget.configure(fr, fs);
    }
    {
        // The compile cap: --compile-concurrency / PG6_COMPILE_CONCURRENCY, else from the machine's RAM.
        const uint64_t ram = playgta6::os::total_physical_bytes();
        const CompileCap cc = resolve_compile_cap(options.compile_concurrency, std::getenv("PG6_COMPILE_CONCURRENCY"), ram);
        g_gate.configure(cc.cap);
        impl->stats.compile_cap = cc.cap;
        impl->stats.compile_cap_source = compile_cap_source_name(cc.source);
        impl->stats.compile_cap_ram_mb = ram >> 20;
        impl->stats.replay_threads_requested = options.pipeline_replay_threads;
        impl->options.pipeline_replay_threads = clamp_to_compile_cap(options.pipeline_replay_threads, cc.cap);
        std::fprintf(stderr, "[native_exec] compile cap: %s (%s, %llu MiB RAM), pipeline replay builders %u of %u\n",
                     cc.cap ? std::to_string(cc.cap).c_str() : "unbounded", compile_cap_source_name(cc.source),
                     static_cast<unsigned long long>(ram >> 20), impl->options.pipeline_replay_threads, options.pipeline_replay_threads);
    }
    impl->overlay_on = options.overlay;
    if (!impl->init(status, error)) return nullptr;
    std::unique_ptr<NativeExecutor> ex(new NativeExecutor(std::move(impl)));
    if (!options.show_target.empty() && !ex->set_show_target(options.show_target, error)) {
        *status = CreateStatus::Failed;
        return nullptr;
    }
    return ex;
}

namespace {
struct AtomicTimeSplit {
    std::atomic<uint64_t> encode_ns{0}, bind_groups_ns{0}, textures_ns{0}, events_ns{0};
};
AtomicTimeSplit g_time_split;
}  // namespace

ExecutorTimeSplit executor_time_split() {
    ExecutorTimeSplit t;
    t.encode_ns = g_time_split.encode_ns.load(std::memory_order_relaxed);
    t.bind_groups_ns = g_time_split.bind_groups_ns.load(std::memory_order_relaxed);
    t.textures_ns = g_time_split.textures_ns.load(std::memory_order_relaxed);
    t.events_ns = g_time_split.events_ns.load(std::memory_order_relaxed);
    return t;
}

NativeExecutor::NativeExecutor(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

NativeExecutor::~NativeExecutor() {
    if (impl_) impl_->shot_join();
    g_shader_jobs_stop.store(true, std::memory_order_relaxed);  // jobs waiting for a compile slot give up
    if (impl_) impl_->shader_workers.stop();  // before the device goes: a running compile finishes first
    if (impl_) impl_->replay_end();           // the replay builders too; then this run's descriptors are saved
    if (impl_) impl_->stall_shutdown();       // the watcher must not remove a device that is being torn down
    if (impl_ && impl_->device) {
        impl_->pass_cmds.clear();
        impl_->buffers.clear();
        impl_->textures.clear();
        impl_->buffer_ids.clear();
        impl_->texture_ids.clear();
        impl_->device.Destroy();
        // Maps that were still pending complete (as failures) now: their read-backs still advance
        // the producer's counter and their callback state is freed.
        for (int i = 0; i < 100 && impl_->pending_maps > 0; ++i) impl_->instance.ProcessEvents();
    }
    if (impl_) erase_alias_scratch_contents_for(impl_.get());
    if (impl_ && impl_->exiting) (void)impl_.release();  // freed by the process exit, not one object at a time
}

void NativeExecutor::skip_host_teardown() { impl_->exiting = true; }

bool NativeExecutor::load_wgsl_pack(const std::string& path, std::string* error) {
    std::string local;
    return impl_->load_pack(path, error ? error : &local);
}

void NativeExecutor::wait_pipeline_replay() { impl_->replay_wait(); }

bool NativeExecutor::load_reflection(const std::string& path, std::string* error) {
    std::string local;
    return impl_->load_reflection_file(path, error ? error : &local);
}

bool NativeExecutor::load_reflection_text(const std::string& json, std::string* error) {
    std::string local;
    return impl_->load_reflection_text(json, error ? error : &local);
}

uint32_t NativeExecutor::execute(const uint8_t* data, size_t len) {
    Impl& s = *impl_;
    ++s.stats.batches;
    if (s.lost && !s.ensure_device()) {
        ++s.stats.dropped_while_lost;
        return 0;
    }
    const uint64_t presents_before = s.stats.present_packets;
    constexpr auto kPresentOp = static_cast<size_t>(GpuOpcode::Present);
    constexpr auto kBindGroupOp = static_cast<size_t>(GpuOpcode::CreateBindGroup);
    constexpr auto kBindGroup2Op = static_cast<size_t>(GpuOpcode::CreateBindGroup2);
    constexpr auto kTextureOp = static_cast<size_t>(GpuOpcode::CreateTexture2);
    const uint64_t present_ns0 = s.stats.opcode_ns[kPresentOp];
    const uint64_t bind_ns0 = s.stats.opcode_ns[kBindGroupOp] + s.stats.opcode_ns[kBindGroup2Op];
    const uint64_t texture_ns0 = s.stats.opcode_ns[kTextureOp];
    const uint64_t t0 = Impl::now_ns();
    const WalkResult r = walk_packets(data, len, [&](const Packet& p) {
        if (!s.options.reorder_measure) return s.dispatch(p);
        s.reorder_sync();
        const bool ok = s.dispatch(p);
        s.reorder_feed();
        return ok;
    });
    s.journal_publish();
    s.stats.packets += r.packets;
    s.stats.bytes += r.bytes;
    if (r.truncated) ++s.stats.truncated_batches;
    if (s.lost) s.ensure_device();  // lost during this batch: rebuild before the read-back flush
    const uint64_t t1 = Impl::now_ns();
    if (s.readback_flush_wanted) s.flush_readbacks_now();  // at the end of every batch, like the worker
    const uint64_t t2 = Impl::now_ns();
    s.instance.ProcessEvents();
    if (s.lost) s.ensure_device();  // the loss callback arrives here
    if (s.drain_completed_worker_shaders() > 0) s.evict_cold_shader_modules();
    const bool had_present = s.stats.present_packets != presents_before;
    if (had_present) s.enforce_bind_group_budget();
    s.maybe_purge_retired(had_present);
    s.maybe_trim_dawn_slack(false);
    s.sample_memory();
    const uint64_t t3 = Impl::now_ns();
    s.stats.ns_execute += t1 - t0;
    s.stats.ns_flush_readbacks += t2 - t1;
    s.stats.ns_process_events += t3 - t2;
    g_time_split.encode_ns.fetch_add(t2 - t1 + (s.stats.opcode_ns[kPresentOp] - present_ns0), std::memory_order_relaxed);
    g_time_split.bind_groups_ns.fetch_add(
        s.stats.opcode_ns[kBindGroupOp] + s.stats.opcode_ns[kBindGroup2Op] - bind_ns0, std::memory_order_relaxed);
    g_time_split.textures_ns.fetch_add(s.stats.opcode_ns[kTextureOp] - texture_ns0, std::memory_order_relaxed);
    g_time_split.events_ns.fetch_add(t3 - t2, std::memory_order_relaxed);
    return static_cast<uint32_t>(s.stats.present_packets - presents_before);
}

uint32_t NativeExecutor::execute_retained(std::shared_ptr<const std::vector<uint8_t>> batch) {
    if (!batch) return 0;
    impl_->cur_batch = std::move(batch);
    const uint32_t presents = execute(impl_->cur_batch->data(), impl_->cur_batch->size());
    impl_->cur_batch.reset();
    return presents;
}

bool NativeExecutor::poll() {
    const uint64_t t0 = Impl::now_ns();
    impl_->instance.ProcessEvents();
    impl_->settle_joined();
    if (impl_->drain_completed_worker_shaders() > 0) impl_->evict_cold_shader_modules();
    if (!impl_->lost && !impl_->fatal) impl_->pump_deferred();
    if (impl_->gpu_stall_stop.load(std::memory_order_acquire)) impl_->fail_stall();  // the stall watch ended the run
    if (impl_->lost) impl_->ensure_device();  // a driver reset between batches: rebuild now, not at the next packet
    if (impl_->fatal) return false;           // not recoverable: end the run (fault record in stats_json)
    const bool open = impl_->window ? impl_->window->pump() : true;
    if (impl_->window && impl_->show_spec) impl_->show_hotkeys(impl_->window->take_hotkeys());
    impl_->run_window_script();
    if (impl_->window && impl_->window->take_overlay_toggle()) set_overlay(!impl_->overlay_on);
    impl_->overlay_idle_redraw();
    impl_->shot_title_tick();
    impl_->stats.ns_poll += Impl::now_ns() - t0;
    return open;
}

void NativeExecutor::set_overlay(bool on) {
    if (impl_->overlay_on == on) return;
    impl_->overlay_on = on;
    impl_->overlay_dirty = true;
}

bool NativeExecutor::overlay_enabled() const { return impl_->overlay_on; }

void NativeExecutor::set_overlay_extra(int64_t audio_underruns, const std::string& fault) {
    Impl& s = *impl_;
    s.ov_underruns = audio_underruns;
    if (fault != s.ov_fault) {
        s.ov_fault = fault;
        s.overlay_dirty = true;
    }
}

void NativeExecutor::set_overlay_banner(const std::string& text) {
    Impl& s = *impl_;
    if (text != s.ov_banner) {
        s.ov_banner = text;
        s.overlay_dirty = true;
    }
}

void NativeExecutor::set_window_title(const std::string& title) {
    impl_->last_title = title;
    if (impl_->window) impl_->window->set_title(impl_->window_title());
}

std::string NativeExecutor::last_screenshot_path() const {
    std::lock_guard<std::mutex> lock(impl_->shot_mu);
    return impl_->shot_last_path;
}

bool NativeExecutor::set_show_target(const std::string& selector, std::string* error) {
    Impl& s = *impl_;
    if (selector.empty()) {
        s.show_spec.reset();
        s.show_manual = false;
        s.set_show_label("");
        if (s.window) s.window->enable_hotkeys(false);
        return true;
    }
    ShowTargetSpec spec;
    if (!parse_show_target(selector, &spec, error)) return false;
    s.show_spec = spec;
    s.show_manual = false;
    s.show_manual_target.reset();
    s.show_manual_layer = s.show_manual_mip = -1;
    if (s.window) s.window->enable_hotkeys(true);
    return true;
}

void NativeExecutor::show_target_hotkeys(uint32_t bits) { impl_->show_hotkeys(bits); }

std::string NativeExecutor::shown_target_label() const { return impl_->show_label; }

std::vector<ShowTargetCandidate> NativeExecutor::shown_target_candidates() const {
    std::vector<ShowTargetCandidate> v;
    for (const TargetRef& t : impl_->show_candidates) v.push_back({t.id, t.depth});
    return v;
}

std::string NativeExecutor::present_mode_name() const { return impl_->present_mode_name; }

void NativeExecutor::debug_fail_device_creations(int count) { impl_->debug_failed_acquires = count; }

void NativeExecutor::debug_hang_gpu() { impl_->debug_hang_gpu(); }

std::string NativeExecutor::debug_describe_bind_group(uint32_t id) const { return impl_->describe_bind_group(id); }

void NativeExecutor::debug_force_device_lost(const std::string& message) {
    if (impl_->device) impl_->device.ForceLoss(wgpu::DeviceLostReason::Unknown, {message.data(), message.size()});
    impl_->instance.ProcessEvents();  // delivers the lost callback
}

bool NativeExecutor::faulted() const { return impl_->fatal; }
bool NativeExecutor::gpu_stall_stopped() const { return impl_->gpu_stall_stop.load(std::memory_order_acquire); }
std::string NativeExecutor::gpu_stall_record() const {
    std::lock_guard<std::mutex> lock(impl_->stall_record_mu);
    return impl_->gpu_stall_last;
}

bool NativeExecutor::window_focused() const { return impl_->window && impl_->window->focused(); }

void NativeExecutor::wait_idle() {
    Impl& s = *impl_;
    // A failed recovery leaves no device (release_device_objects): nothing is in flight to wait for, and
    // OnSubmittedWorkDone on the null queue was a host access violation that hid the gpu_device_lost record.
    if (s.queue)
        s.instance.WaitAny(s.queue.OnSubmittedWorkDone(wgpu::CallbackMode::WaitAnyOnly,
                                                       [](wgpu::QueueWorkDoneStatus, wgpu::StringView) {}),
                           kWaitForever);
    // Read-back and timer maps complete in ProcessEvents once the GPU is done.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (s.pending_maps > 0 && std::chrono::steady_clock::now() < deadline) {
        s.instance.ProcessEvents();
        if (s.pending_maps > 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    s.shot_join();  // screenshot files are on disk when this returns
    s.stats.screenshots_saved = s.shot_saved;
    s.stats.screenshots_failed = s.shot_failed;
    s.stats.targets_dumped = s.dump_saved;
    s.stats.targets_dump_failed = s.dump_failed;
}

void NativeExecutor::attach_guest_memory(const GuestMemory& memory) { impl_->guest_mem = memory; }

uint64_t NativeExecutor::frame_count() const { return impl_->frame_count; }

const ExecutorStats& NativeExecutor::stats() const {
    impl_->journal_stats_sync();
    impl_->snapshot_blob_stats();
    return impl_->stats;
}
const AdapterDescription& NativeExecutor::adapter() const { return impl_->adapter; }
std::string NativeExecutor::sample_type_hints_json() const { return impl_->sample_type_hints.json(); }

}  // namespace playgta6::gpu::native_exec
