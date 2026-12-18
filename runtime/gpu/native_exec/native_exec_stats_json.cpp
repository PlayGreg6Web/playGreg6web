// NativeExecutor::Impl translation unit: native_exec_stats_json.cpp
#include "gpu/native_exec/alias_scratch_content_cache.h"
#include "gpu/native_exec/native_executor_impl.h"
#include "gpu/native_exec/storage_tex_diag_model.h"

namespace playgta6::gpu::native_exec {

// One in-flight submit as JSON (the loss record's entry, the stall record's oldest_submit).
std::string NativeExecutor::Impl::submit_json(const InflightSubmit& f, uint64_t t, bool is_oldest) {
    return "{\"seq\": " + std::to_string(f.seq) + ", \"oldest_incomplete\": " +
           (is_oldest ? "true" : "false") + ", \"age_ms\": " + std::to_string((t - f.t_ns) / 1000000ull) + ", \"frame\": " + std::to_string(f.frame) +
           ", \"command_buffers\": " + std::to_string(f.command_buffers) + ", \"draws\": " + std::to_string(f.draws) +
           ", \"dispatches\": " + std::to_string(f.dispatches) + ", \"indirect\": " + std::to_string(f.indirect) +
           ", \"snapshot_bytes\": " + std::to_string(f.snapshot_bytes) +
           ", \"max_draw_work\": " + std::to_string(f.max_draw_work) +
           ", \"max_groups\": " + std::to_string(f.max_groups) + ", \"max_groups_pipeline\": \"" +
           hash_hex(f.max_groups_hash) + "\"" +
           (f.max_groups_inline ? ", \"max_groups_inline\": \"" + hash_hex(f.max_groups_inline) + "\"" : std::string()) +
           ", \"passes\": " + std::to_string(f.passes) +
           ", \"est_gpu_ms\": " + std::to_string(f.est_ns / 1000000ull) +
           ", \"est_gpu_max_ms\": " + std::to_string(f.est_max_ns / 1000000ull) + ", \"top_pass\": {\"hash\": \"" +
           hash_hex(f.top_hash) + "\", \"kind\": \"" + (f.top_compute ? "compute" : "render") +
           "\", \"avg_ms\": " + std::to_string(f.top_ns / 1000000ull) + ", \"max_ms\": " +
           std::to_string(f.top_max_ns / 1000000ull) + "}, \"compute_shaders\": " + f.pipes + "}";
}

void NativeExecutor::Impl::memory_sample_json(std::string& j, const MemorySample& s) {
    constexpr uint64_t MB = 1ull << 20;
    j += "{";
    if (*s.tag) j += std::string("\"tag\": \"") + s.tag + "\", ";
    auto f = [&](const char* k, uint64_t v, bool last = false) {
        j += "\"";
        j += k;
        j += "\": " + std::to_string(v) + (last ? "" : ", ");
    };
    f("t_ms", s.t_ms);
    f("presents", s.presents);
    f("gpu_local_mb", s.gpu_local_usage / MB);
    f("gpu_local_budget_mb", s.gpu_local_budget / MB);
    f("gpu_nonlocal_mb", s.gpu_nonlocal_usage / MB);
    f("gpu_nonlocal_budget_mb", s.gpu_nonlocal_budget / MB);
    f("private_mb", s.process_private / MB);
    f("working_set_mb", s.process_working_set / MB);
    f("system_commit_mb", s.system_commit / MB);
    f("system_commit_limit_mb", s.system_commit_limit / MB);
    f("buffers", s.buffers);
    f("buffer_mb", s.buffer_bytes / MB);
    f("textures", s.textures);
    f("texture_mb", s.texture_bytes / MB);
    f("texture_views", s.texture_views);
    f("twin_textures", s.twin_textures);
    f("twin_mb", s.twin_bytes / MB);
    f("alias_textures", s.alias_textures);
    f("alias_texture_mb", s.alias_texture_bytes / MB);
    f("alias_buffers", s.alias_buffers);
    f("alias_buffer_mb", s.alias_buffer_bytes / MB);
    f("snap_textures", s.snap_textures);
    f("snap_texture_mb", s.snap_texture_bytes / MB);
    f("snap_buffers", s.snap_buffers);
    f("snap_buffer_mb", s.snap_buffer_bytes / MB);
    f("dummy_objects", s.dummy_objects);
    f("bind_groups", s.bind_groups);
    f("bind_groups_evicted", s.bind_groups_evicted);
    f("bind_group_layouts", s.bind_group_layouts);
    f("pipeline_layouts", s.pipeline_layouts);
    f("render_pipelines", s.render_pipelines);
    f("compute_pipelines", s.compute_pipelines);
    f("shader_modules", s.shader_modules);
    f("samplers", s.samplers);
    f("query_sets", s.query_sets);
    f("bg_infos", s.bg_infos);
    f("bg_descs", s.bg_descs);
    f("view_meta", s.view_meta);
    f("remap_cache", s.remap_cache);
    f("dead_textures_pinned", s.dead_textures_pinned);
    f("dead_texture_mb_pinned", s.dead_texture_bytes_pinned / MB);
    f("retired_pending", s.retired_pending);
    f("journal_mb", s.journal_bytes / MB);
    f("pending_maps", s.pending_maps);
    f("dawn_est_total_mb", s.dawn_est_total / MB);
    f("dawn_est_buffers_mb", s.dawn_est_buffers / MB);
    f("dawn_est_textures_mb", s.dawn_est_textures / MB);
    f("dawn_est_depth_mb", s.dawn_est_depth / MB);
    f("dawn_est_msaa_mb", s.dawn_est_msaa / MB);
    f("dawn_alloc_used_mb", s.dawn_alloc_used / MB);
    f("dawn_alloc_allocated_mb", s.dawn_alloc_allocated / MB);
    f("dawn_alloc_lazy_used_mb", s.dawn_alloc_lazy_used / MB);
    f("dawn_alloc_lazy_allocated_mb", s.dawn_alloc_lazy_allocated / MB);
    j += "\"top_buffers\": [";
    for (size_t i = 0; i < kTopBuffers && s.top_buffers[i].bytes != 0; ++i) {
        j += (i ? ", " : "") + std::string("{\"id\": ") + std::to_string(s.top_buffers[i].id) + ", \"usage\": " +
             std::to_string(s.top_buffers[i].usage) + ", \"bytes\": " + std::to_string(s.top_buffers[i].bytes) + "}";
    }
    j += "], \"dawn_dump\": " + (s.dawn_dump.empty() ? std::string("null") : s.dawn_dump);
    j += "}";
}

std::string NativeExecutor::Impl::memory_timeline_json() const {
    std::string j = "{\"interval_ms\": " + std::to_string(mem_timeline.interval_ms()) + ", \"now\": ";
    memory_sample_json(j, memory_sample("now"));
    j += ", \"peak\": ";
    memory_sample_json(j, mem_timeline.peak());
    j += ", \"events\": [";
    for (size_t i = 0; i < mem_timeline.tagged().size(); ++i) {
        if (i) j += ", ";
        memory_sample_json(j, mem_timeline.tagged()[i]);
    }
    j += "], \"samples\": [";
    for (size_t i = 0; i < mem_timeline.samples().size(); ++i) {
        if (i) j += ", ";
        memory_sample_json(j, mem_timeline.samples()[i]);
    }
    j += "]}";
    return j;
}

std::string NativeExecutor::Impl::replay_json() const {
    const ReplayRecorder::Counts c = replay_rec ? replay_rec->counts() : ReplayRecorder::Counts{};
    auto esc = [](const std::string& in) {
        std::string o;
        for (char ch : in) {
            if (ch == '"' || ch == '\\') o += '\\';
            if (static_cast<unsigned char>(ch) >= 0x20) o += ch;
        }
        return o;
    };
    const ReplayRun* r = replay_run.get();
    const JoinCounts jc = join_table.counts();
    uint64_t reg_modules, reg_bgls, reg_pls;
    {
        std::lock_guard<std::mutex> lock(replay_reg_mu);
        reg_modules = replay_modules.size();
        reg_bgls = replay_bgls.size();
        reg_pls = replay_pls.size();
    }
    char buf[1152];
    std::snprintf(buf, sizeof buf,
                  "{\"status\": \"%s\", \"loaded\": %llu, \"built\": %llu, \"failed\": %llu, \"skipped\": %llu, "
                  "\"build_ms\": %llu, \"finished_ms\": %llu, \"threads\": %u, \"recorded\": %llu, \"hits\": %llu, "
                  "\"ready_hits\": %llu, \"unrecordable\": %llu, \"saves\": %llu, \"skipped_title\": %llu, \"joined\": %llu, "
                  "\"joined_failed\": %llu, \"title_after_replay\": %llu, \"title_own\": %llu, \"inflight\": %llu, "
                  "\"registry_modules\": %llu, \"registry_layouts\": %llu, \"registry_pipeline_layouts\": %llu, \"path\": \"",
                  esc(replay_status).c_str(), static_cast<unsigned long long>(replay_loaded),
                  static_cast<unsigned long long>(r ? r->built.load() : 0), static_cast<unsigned long long>(r ? r->failed.load() : 0),
                  static_cast<unsigned long long>(r ? r->skipped.load() : 0),
                  static_cast<unsigned long long>(r ? r->build_ns.load() / 1000000 : 0),
                  static_cast<unsigned long long>(r ? r->finished_ns.load() / 1000000 : 0), options.pipeline_replay_threads,
                  static_cast<unsigned long long>(c.recorded), static_cast<unsigned long long>(c.hits),
                  static_cast<unsigned long long>(c.ready_hits), static_cast<unsigned long long>(replay_unrecordable),
                  static_cast<unsigned long long>(replay_saves),
                  static_cast<unsigned long long>(r ? r->skipped_title.load() : 0), static_cast<unsigned long long>(jc.joined),
                  static_cast<unsigned long long>(jc.joined_failed), static_cast<unsigned long long>(jc.title_after_replay),
                  static_cast<unsigned long long>(jc.title_own), static_cast<unsigned long long>(jc.inflight),
                  static_cast<unsigned long long>(reg_modules), static_cast<unsigned long long>(reg_bgls),
                  static_cast<unsigned long long>(reg_pls));
    return std::string(buf) + esc(replay_path) + "\"}";
}

// The layouts with the most v2 bind groups (live + evicted), with the entry kinds of each (b buffer,
// s sampler, t texture, w storage texture): tells which stream path leaks groups.
std::string NativeExecutor::Impl::bind_groups_by_layout_json() const {
    std::unordered_map<uint32_t, std::pair<uint64_t, uint64_t>> by;  // layout -> live, evicted
    for (const auto& [id, tr] : bg_track) {
        auto& c = by[tr.layout];
        if (bg_evicted.count(id)) ++c.second;
        else ++c.first;
    }
    std::vector<std::pair<uint64_t, uint32_t>> order;
    for (const auto& [l, c] : by) order.push_back({c.first + c.second, l});
    std::sort(order.begin(), order.end(), std::greater<>());
    std::string j = "[";
    for (size_t i = 0; i < order.size() && i < 8; ++i) {
        const uint32_t l = order[i].second;
        std::string kinds;
        if (auto it = bgls.find(l); it != bgls.end())
            for (const LayoutEntry& e : it->second.entries) kinds += "bstw"[e.kind & 3];
        if (i) j += ", ";
        j += "{\"layout\": " + std::to_string(l) + ", \"live\": " + std::to_string(by[l].first) +
             ", \"evicted\": " + std::to_string(by[l].second) + ", \"entries\": \"" + kinds + "\"}";
    }
    return j + "]";
}

void NativeExecutor::Impl::snapshot_blob_stats() {
    stats.compile_inflight_max = static_cast<uint64_t>(g_gate.max_inflight());
    stats.compile_slot_timeouts = g_slot_timeouts.load(std::memory_order_relaxed);
    const uint64_t budget_min = g_budget_min_bytes.load(std::memory_order_relaxed);
    stats.compile_budget_min_mb = budget_min == ~uint64_t{0} ? 0 : budget_min >> 20;
    stats.compile_budget_peak_mb = g_budget.peak() >> 20;
    stats.compile_budget_waits = g_budget_waits.load(std::memory_order_relaxed);
    stats.compile_budget_wait_ns = g_budget_wait_ns.load(std::memory_order_relaxed);
    stats.compile_budget_timeouts = g_budget_timeouts.load(std::memory_order_relaxed);
    const AliasScratchStats& as = alias_scratch_pool.stats();
    stats.alias_scratch_live_count = as.live_count;
    stats.alias_scratch_live_bytes = as.live_bytes;
    stats.alias_scratch_peak_bytes = as.peak_bytes;
    stats.alias_scratch_hits = as.hits;
    stats.alias_scratch_upsized = as.upsized;
    stats.alias_scratch_misses = as.misses;
    stats.alias_scratch_evictions = as.evictions;
    stats.alias_scratch_evicted_bytes = as.evicted_bytes;
    const BlobCacheStats b = blob_cache.stats();
    stats.blob_cache_enabled = b.enabled;
    stats.blob_cache_dir = b.dir;
    stats.blob_hits = b.hits;
    stats.blob_misses = b.misses;
    stats.blob_stores = b.stores;
    stats.blob_bytes_loaded = b.bytes_loaded;
    stats.blob_bytes_stored = b.bytes_stored;
    stats.blob_evictions = b.evictions;
    stats.blob_corrupt = b.corrupt;
    stats.blob_entries = b.entries;
    stats.blob_total_bytes = b.total_bytes;
    stats.blob_max_bytes = b.max_bytes;
    stats.blob_io_max_ns = b.io_max_ns;
    stats.blob_io_slow = b.io_slow;
}

std::string NativeExecutor::stats_json() const {
    impl_->journal_stats_sync();
    impl_->snapshot_blob_stats();
    const ExecutorStats& st = impl_->stats;
    std::string j = "{";
    auto num = [&](const char* k, uint64_t v) {
        j += "\"";
        j += k;
        j += "\": " + std::to_string(v) + ", ";
    };
    num("batches", st.batches);
    num("packets", st.packets);
    num("bytes", st.bytes);
    num("present_packets", st.present_packets);
    num("frames_submitted", st.frames_submitted);
    num("present_failures", st.present_failures);
    num("truncated_batches", st.truncated_batches);
    num("op_errors", st.op_errors);
    num("device_errors", st.device_errors);
    num("device_lost", st.device_lost);
    num("dropped_while_lost", st.dropped_while_lost);
    num("device_lost_events", st.device_lost_events);
    num("recoveries", st.recoveries);
    num("recovery_failures", st.recovery_failures);
    num("recovery_ms", st.recovery_ns_total / 1000000ull);
    num("recovery_replayed_packets", st.recovery_replayed_packets);
    num("recovery_replay_errors", st.recovery_replay_errors);
    num("recovery_replay_device_errors", st.recovery_replay_device_errors);
    num("recovery_replay_pipeline_failures", st.recovery_replay_pipeline_failures);
    num("recovery_frames_dropped", st.recovery_frames_dropped);
    num("recovery_gpu_resources_reset", st.recovery_gpu_resources_reset);
    num("journal_bytes", st.journal_bytes);
    num("dawn_trims", st.dawn_trims);
    num("dawn_trim_freed_mb", st.dawn_trim_freed_mb);
    num("journal_overflows", st.journal_overflows);
    num("journal_create_bytes", st.journal_create_bytes);
    num("journal_budget", st.journal_budget);
    num("journal_evicted_resources", st.journal_evicted_resources);
    num("journal_evicted_bytes", st.journal_evicted_bytes);
    num("journal_offthread_batches", st.journal_offthread_batches);
    num("journal_offthread_ops", st.journal_offthread_ops);
    num("journal_offthread_drain_ns", st.journal_offthread_drain_ns);
    num("journal_offthread_fences", st.journal_offthread_fences);
    num("journal_offthread_fence_ns", st.journal_offthread_fence_ns);
    num("recovery_contents_lost", st.recovery_contents_lost);
    num("submits_tracked", st.submits_tracked);
    num("submit_gpu_max_ms", st.submit_gpu_max_ns / 1000000ull);
    num("submit_est_max_ms", st.submit_est_max_ns / 1000000ull);
    num("submit_budget_ms", impl_->options.submit_budget_ns / 1000000ull);
    num("submit_budget_splits", st.submit_budget_splits);
    num("submit_worst_budget_ms", impl_->options.submit_worst_budget_ns / 1000000ull);
    num("submit_worst_splits", st.submit_worst_splits);
    num("submit_max_passes", impl_->options.submit_max_passes);
    num("submit_max_indirect", impl_->options.submit_max_indirect);
    num("submit_max_dispatches", impl_->options.submit_max_dispatches);
    num("submit_count_splits_passes", st.submit_count_splits_passes);
    num("submit_count_splits_indirect", st.submit_count_splits_indirect);
    num("submit_count_splits_dispatches", st.submit_count_splits_dispatches);
    num("submit_passes_max", st.submit_passes_max);
    num("submit_indirect_max", st.submit_indirect_max);
    num("submit_dispatches_max", st.submit_dispatches_max);
    num("breadcrumbs", impl_->options.breadcrumbs ? 1 : 0);
    num("dawn_trim", impl_->options.dawn_trim ? 1 : 0);
    num("breadcrumb_passes", st.breadcrumb_passes);
    num("compute_pass_dispatch_limit", impl_->options.compute_pass_max_dispatches);
    num("compute_pass_splits", st.compute_pass_splits);
    num("compute_pass_split_submits", st.compute_pass_split_submits);
    num("spill_isolate", static_cast<uint64_t>(impl_->spill_isolate));
    num("spill_heavy_bytes", impl_->spill_heavy_bytes);
    num("spill_heavy_pipelines", st.spill_heavy_pipelines);
    num("spill_isolated_dispatches", st.spill_isolated_dispatches);
    num("compute_pass_max_dispatches", st.compute_pass_max_dispatches);
    num("submit_est_worst_max_ms", st.submit_est_worst_max_ns / 1000000ull);
    num("submits_over_1s", impl_->submit_gpu_times.slow());
    num("recovery_attempts", st.recovery_attempts);
    num("recovery_instance_resets", st.recovery_instance_resets);
    num("recovery_bind_groups_deferred", st.recovery_bind_groups_deferred);
    num("recovery_adapter_mismatches", st.recovery_adapter_mismatches);
    num("recovery_shader_jobs_dropped", st.recovery_shader_jobs_dropped);
    num("recovery_render_pipelines", st.recovery_render_pipelines);
    num("recovery_compute_pipelines", st.recovery_compute_pipelines);
    num("recovery_v1_pipelines", st.recovery_v1_pipelines);
    num("recovery_async_pipelines", st.recovery_async_pipelines);
    num("recovery_pipelines_deferred", st.recovery_pipelines_deferred);
    num("recovery_pipelines_hot", st.recovery_pipelines_hot);
    num("recovery_pipelines_warm", st.recovery_pipelines_warm);
    num("recovery_pipelines_unused", st.recovery_pipelines_unused);
    num("recovery_hot_wait_ms", st.recovery_hot_wait_ns / 1000000ull);
    num("recovery_hot_unfinished", st.recovery_hot_unfinished);
    num("recovery_blob_hits", st.recovery_blob_hits);
    num("recovery_blob_misses", st.recovery_blob_misses);
    num("debug_gpu_hangs", st.debug_gpu_hangs);
    num("gpu_stall_events", impl_->gpu_stall_events.load());
    num("gpu_stall_removals", impl_->gpu_stall_removals.load());
    num("gpu_stall_max_ms", impl_->gpu_stall_max_ns.load() / 1000000ull);
    num("gpu_stall_threshold_ms", impl_->gpu_stall_threshold / 1000000ull);
    num("gpu_stall_stops", impl_->gpu_stall_stops.load());
    j += std::string("\"gpu_stall_action\": \"") + gpu_stall_action_name(impl_->gpu_stall_action) + "\", ";
    if (const std::string last = gpu_stall_record(); !last.empty()) j += "\"gpu_stall_last\": " + last + ", ";
    if (!st.recovery_timeline.empty()) j += "\"recovery_timeline\": " + st.recovery_timeline + ", ";
    j += "\"recovery_journal\": {\"cap_mb\": " + std::to_string(st.journal_cap_bytes >> 20) + ", \"bytes\": " + std::to_string(st.journal_bytes) +
         ", \"bytes_peak\": " + std::to_string(st.journal_bytes_peak) + ", \"dropped_bytes\": " + std::to_string(st.journal_dropped_bytes) +
         ", \"evicted_resources\": " + std::to_string(st.journal_evicted_resources) + ", \"recoveries\": " + std::to_string(st.recoveries) +
         ", \"recoveries_with_cap\": " + std::to_string(st.recoveries_with_cap) + ", \"contents_lost\": " + std::to_string(st.recovery_contents_lost) + "}, ";
    num("submit_gpu_max_frame", st.submit_gpu_max_frame);
    j += "\"submit_gpu_hist\": " + impl_->submit_gpu_times.json() + ", ";
    num("draws_clamped", st.draws_clamped);
    num("textures_destroyed", st.textures_destroyed);
    num("buffers_destroyed", st.buffers_destroyed);
    num("bind_groups_destroyed", st.bind_groups_destroyed);
    num("cache_purges", st.cache_purges);
    num("cache_views_purged", st.cache_views_purged);
    num("cache_bg_infos_purged", st.cache_bg_infos_purged);
    num("bind_group_budget", impl_->bind_group_budget);
    num("bind_groups_evicted", st.bind_groups_evicted);
    num("bind_groups_recreated", st.bind_groups_recreated);
    num("bind_groups_recreate_failed", st.bind_groups_recreate_failed);
    num("bind_group_budget_passes", st.bind_group_budget_passes);
    num("bind_group_dawn_ns", st.bind_group_dawn_ns);
    j += "\"bind_groups_by_layout\": " + impl_->bind_groups_by_layout_json() + ", ";
    j += "\"memory_timeline\": " + impl_->memory_timeline_json() + ", ";
    if (!st.device_lost_reason.empty()) {
        j += "\"device_lost_reason\": \"" + Impl::json_escape(st.device_lost_reason) + "\", ";
        j += "\"device_removed_reason\": \"" + Impl::json_escape(st.device_removed_reason) + "\", ";
        j += "\"device_lost_message\": \"" + Impl::json_escape(st.device_lost_message) + "\", ";
        j += "\"device_lost_inflight\": " + (st.device_lost_inflight.empty() ? std::string("[]") : st.device_lost_inflight) + ", ";
        if (!st.device_lost_breadcrumb.empty()) j += "\"device_lost_breadcrumb\": " + st.device_lost_breadcrumb + ", ";
    }
    if (st.faulted) j += "\"fault_record\": " + st.fault_record + ", ";
    num("render_pass_missing_texture", st.render_pass_missing_texture);
    num("render_pass_dropped_colors", st.render_pass_dropped_colors);
    num("render_pass_proxied_colors", st.render_pass_proxied_colors);
    num("render_pass_proxy_textures", st.render_pass_proxy_textures);
    num("swapchain_format_unsupported", st.swapchain_format_unsupported);
    num("blit_frames", st.blit_frames);
    num("surface_configures", st.surface_configures);
    num("surface_minimized_skips", st.surface_minimized_skips);
    num("surface_acquire_retries", st.surface_acquire_retries);
    num("window_actions", st.window_actions);
    num("probes", st.probes);
    num("overlay_frames", st.overlay_frames);
    num("screenshots_saved", impl_->shot_saved);
    num("screenshots_failed", impl_->shot_failed);
    num("targets_dumped", impl_->dump_saved);
    num("targets_dump_failed", impl_->dump_failed);
    // --screenshot-at indices the run never reached (they are present indices, not milliseconds)
    num("screenshots_unreached", impl_->options.screenshot_at.size() - impl_->shot_next);
    num("probes_failed", st.probes_failed);
    num("packet_errors", st.packet_errors);
    num("shader_modules", st.shader_modules);
    num("shader_pack_hits", st.shader_pack_hits);
    num("shader_pack_misses", st.shader_pack_misses);
    num("shader_binding_shifted", st.shader_binding_shifted);
    num("shader_modules_evicted", st.shader_modules_evicted);
    num("shader_modules_live", st.shader_modules_live);
    num("shader_live_wgsl_bytes", st.shader_live_wgsl_bytes);
    num("shader_code_rereads", st.shader_code_rereads);
    num("shader_materialized", st.shader_materialized);
    num("shader_materialize_ms", st.shader_materialize_ns / 1000000ull);
    num("shader_materialize_max_ms", st.shader_materialize_max_ns / 1000000ull);
    {
        char h[24];
        std::snprintf(h, sizeof h, "0x%016llx", static_cast<unsigned long long>(st.shader_materialize_max_hash));
        j += std::string("\"shader_materialize_max_hash\": \"") + h + "\", ";
    }
    num("shader_materialize_max_bytes", st.shader_materialize_max_bytes);
    num("shader_scans", st.shader_scans);
    num("shader_scan_ms", st.shader_scan_ns / 1000000ull);
    num("shader_workers", st.shader_workers);
    num("shader_async_queued", st.shader_async_queued);
    num("shader_async", st.shader_async);
    num("shader_async_ms", st.shader_async_ns / 1000000ull);
    num("shader_async_max_ms", st.shader_async_max_ns / 1000000ull);
    {
        char h[24];
        std::snprintf(h, sizeof h, "0x%016llx", static_cast<unsigned long long>(st.shader_async_max_hash));
        j += std::string("\"shader_async_max_hash\": \"") + h + "\", ";
    }
    num("shader_async_max_bytes", st.shader_async_max_bytes);
    num("shader_async_private_mb_max", st.shader_async_private_mb_max);
    num("shader_async_max_cpu_ms", st.shader_async_max_cpu_ns / 1000000ull);
    num("shader_async_slow", st.shader_async_slow);
    num("shader_async_slow_blocked", st.shader_async_slow_blocked);
    num("shader_async_waits", st.shader_async_waits);
    num("shader_async_wait_ms", st.shader_async_wait_ns / 1000000ull);
    num("pipelines_deferred", st.pipelines_deferred);
    num("pipelines_deferred_built", st.pipelines_deferred_built);
    num("pipelines_deferred_max", st.pipelines_deferred_max);
    num("slow_packets", st.slow_packets);
    num("slow_packet_max_ms", st.slow_packet_max_ns / 1000000ull);
    num("textures_created", st.textures_created);
    num("texture_create_ns", st.texture_create.total_ns);
    num("texture_creates_slow", st.texture_create.slow);
    num("texture_create_slow_ns", st.texture_create.slow_ns);
    num("texture_uploads", st.texture_uploads);
    num("texture_upload_bytes", st.texture_upload_bytes);
    num("textures_cleared", st.textures_cleared);
    num("clear_copies", st.clear_copies);
    num("clear_bytes", st.clear_bytes);
    num("clear_flushes", st.clear_flushes);
    num("clears_covered", st.clears_covered);
    num("clears_missing", st.clears_missing);
    num("clears_skipped_clean", st.clears_skipped_clean);
    num("clear_bytes_skipped", st.clear_bytes_skipped);
    num("clear_dirty_write_count", st.clear_reason_count[0]);
    num("clear_dirty_write_bytes", st.clear_reason_bytes[0]);
    num("clear_dirty_copy_count", st.clear_reason_count[1]);
    num("clear_dirty_copy_bytes", st.clear_reason_bytes[1]);
    num("clear_gpu_writable_count", st.clear_reason_count[2]);
    num("clear_gpu_writable_bytes", st.clear_reason_bytes[2]);
    num("clear_size_lt64k", st.clear_size_count[0]);
    num("clear_size_lt1m", st.clear_size_count[1]);
    num("clear_size_lt4m", st.clear_size_count[2]);
    num("clear_size_lt16m", st.clear_size_count[3]);
    num("clear_size_ge16m", st.clear_size_count[4]);
    num("texture_copies", st.texture_copies);
    num("samplers_created", st.samplers_created);
    num("bind_group_layouts", st.bind_group_layouts);
    num("pipeline_layouts", st.pipeline_layouts);
    num("render_pipelines", st.render_pipelines);
    num("compute_pipelines", st.compute_pipelines);
    num("bind_groups", st.bind_groups);
    num("draws", st.draws);
    num("draws_skipped", st.draws_skipped);
    num("dispatches", st.dispatches);
    num("dispatches_skipped", st.dispatches_skipped);
    num("dispatches_clamped", st.dispatches_clamped);
    num("redundant_state_calls_skipped", st.redundant_state_calls_skipped);
    num("auto_layout_pipelines", st.auto_layout_pipelines);
    num("manifest_layouts_unavailable", st.manifest_layouts_unavailable);
    num("auto_layout_remap_pipelines", st.auto_layout_remap_pipelines);
    num("layout_over_limit_pipelines", st.layout_over_limit_pipelines);
    num("layout_over_limit_rows", impl_->layout_over_limit.rows());
    num("layout_over_limit_rows_dropped", impl_->layout_over_limit.dropped());
    num("remapped_bind_groups", st.remapped_bind_groups);
    num("remap_cache_hits", st.remap_cache_hits);
    num("remap_dynamic_offsets", st.remap_dynamic_offsets);
    num("remap_dynamic_clamps", st.remap_dynamic_clamps);
    num("remap_fallback_samplers", st.remap_fallback_samplers);
    num("remap_dummies", st.remap_dummies);
    num("readbacks_requested", st.readbacks_requested);
    num("readbacks_delivered", st.readbacks_delivered);
    num("readbacks_failed", st.readbacks_failed);
    num("readback_bytes", st.readback_bytes);
    num("early_readback_flushes", st.early_readback_flushes);
    num("command_buffers", st.command_buffers);
    num("usage_scope_splits", st.usage_scope_splits);
    num("usage_snapshot_splits", st.usage_snapshot_splits);
    num("usage_buffer_snapshots", st.usage_buffer_snapshots);
    num("usage_texture_snapshots", st.usage_texture_snapshots);
    num("usage_snapshot_bytes", st.usage_snapshot_bytes);
    num("usage_snapshot_skipped", st.usage_snapshot_skipped);
    num("usage_snapshots_off", st.usage_snapshots_off);
    num("usage_small_snapshots", st.usage_small_snapshots);
    num("usage_snapshot_over_cap", st.usage_snapshot_over_cap);
    num("usage_snapshot_over_budget", st.usage_snapshot_over_budget);
    num("skip_usage_rw_buffer", st.skip_usage_rw_buffer);
    num("skip_usage_rw_texture", st.skip_usage_rw_texture);
    num("skip_usage_alias_buffer", st.skip_usage_alias_buffer);
    num("skip_usage_alias_texture", st.skip_usage_alias_texture);
    num("usage_snapshot_reused", st.usage_snapshot_reused);
    num("usage_snapshots_to_writer_twin", st.usage_snapshots_to_writer_twin);
    num("usage_snapshot_bytes_saved", st.usage_snapshot_bytes_saved);
    num("usage_unref_dummies", st.usage_unref_dummies);
    num("usage_unref_groups", st.usage_unref_groups);
    num("usage_never_written_uses", st.usage_never_written_uses);
    num("usage_writes_not_noted", st.usage_writes_not_noted);
    num("shader_access_scans", st.shader_access_scans);
    num("shader_access_unknown", st.shader_access_unknown);
    num("shader_rw_never_written", st.shader_rw_never_written);
    num("usage_split_discards", st.usage_split_discards);
    num("v1_render_pipelines", st.v1_render_pipelines);
    num("v1_compute_pipelines", st.v1_compute_pipelines);
    num("v1_bind_groups", st.v1_bind_groups);
    num("reflection_unavailable", st.reflection_unavailable);
    num("reflection_documents", st.reflection_documents);
    num("reflection_load_errors", st.reflection_load_errors);
    if (!st.reflection_load_error.empty())
        j += "\"reflection_load_error\": \"" + Impl::json_escape(st.reflection_load_error) + "\", ";
    num("reflection_shaders", st.reflection_shaders);
    num("reflection_interstage_stages", st.reflection_interstage_stages);
    num("reflected_render_pipelines", st.reflected_render_pipelines);
    num("reflected_compute_pipelines", st.reflected_compute_pipelines);
    num("reflected_vertex_layouts", st.reflected_vertex_layouts);
    num("reflection_vertex_fallbacks", st.reflection_vertex_fallbacks);
    num("reflection_layout_errors", st.reflection_layout_errors);
    num("reflection_binding_conflicts", st.reflection_binding_conflicts);
    num("interstage_location_remaps", st.interstage_location_remaps);
    num("interstage_remap_cache_hits", st.interstage_remap_cache_hits);
    num("interstage_vs_compat_patches", st.interstage_vs_compat_patches);
    num("interstage_vs_missing_locations", st.interstage_vs_missing_locations);
    num("interstage_vs_interpolate_fixes", st.interstage_vs_interpolate_fixes);
    num("interstage_vs_type_fixes", st.interstage_vs_type_fixes);
    num("interstage_vs_compat_cache_hits", st.interstage_vs_compat_cache_hits);
    num("reflection_layout_unsupported", st.reflection_layout_unsupported);
    num("bind_group_depth_layout_dummies", st.bind_group_depth_layout_dummies);
    num("view_dim_coerced", st.view_dim_coerced);
    num("view_dim_unfixable", st.view_dim_unfixable);
    j += "\"view_dim_unfixable_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.view_dim_unfixable_kinds) {
            j += (first ? "\"" : ", \"") + k + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    num("view_dim_dummy_uses", st.view_dim_dummy_uses);
    j += "\"view_dim_dummy_pipelines\": [";
    {
        std::vector<std::pair<std::pair<uint64_t, uint64_t>, uint64_t>> top(st.view_dim_dummy_pipelines.begin(),
                                                                            st.view_dim_dummy_pipelines.end());
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (size_t i = 0; i < top.size(); ++i) {
            char b[128];
            std::snprintf(b, sizeof b, "%s{\"vs\": \"0x%016llx\", \"fs\": \"0x%016llx\", \"uses\": %llu}", i ? ", " : "",
                          static_cast<unsigned long long>(top[i].first.first),
                          static_cast<unsigned long long>(top[i].first.second), static_cast<unsigned long long>(top[i].second));
            j += b;
        }
    }
    j += "], ";
    num("view_layers_clamped", st.view_layers_clamped);
    num("view_mips_clamped", st.view_mips_clamped);
    num("view_range_unfixable", st.view_range_unfixable);
    num("storage_alias_copies", st.storage_alias_copies);
    num("query_sets_created", st.query_sets_created);
    num("query_begins", st.query_begins);
    num("query_ends", st.query_ends);
    num("query_occlusion_segments", st.query_occlusion_segments);
    num("query_timestamps", st.query_timestamps);
    num("query_timestamp_splits", st.query_timestamp_splits);
    num("query_resolves", st.query_resolves);
    num("query_results_written", st.query_results_written);
    num("query_unsupported", st.query_unsupported);
    num("query_pool_exhausted", st.query_pool_exhausted);
    num("storage_alias_dispatch_restarts", st.storage_alias_dispatch_restarts);
    num("storage_alias_unfixable", st.storage_alias_unfixable);
    num("storage_alias_unfixable_tex_writers", st.storage_alias_unfixable_tex_writers);
    num("storage_alias_unfixable_tex_ms", st.storage_alias_unfixable_tex_ms);
    num("storage_alias_unfixable_tex_depth", st.storage_alias_unfixable_tex_depth);
    num("storage_alias_unfixable_tex_bc", st.storage_alias_unfixable_tex_bc);
    num("storage_alias_unfixable_tex_view", st.storage_alias_unfixable_tex_view);
    num("storage_alias_unfixable_tex_copysrc", st.storage_alias_unfixable_tex_copysrc);
    num("storage_alias_unfixable_buf_range", st.storage_alias_unfixable_buf_range);
    num("storage_alias_twin_writers", st.storage_alias_twin_writers);
    num("storage_alias_copy_dispatches", st.storage_alias_copy_dispatches);
    num("storage_alias_copy_bytes", st.storage_alias_copy_bytes);
    num("storage_alias_shared", st.storage_alias_shared);
    num("storage_alias_shared_bytes", st.storage_alias_shared_bytes);
    num("storage_alias_shareable", st.storage_alias_shareable);
    num("storage_alias_shareable_bytes", st.storage_alias_shareable_bytes);
    num("storage_alias_repeat_prev", st.storage_alias_repeat_prev);
    num("storage_alias_repeat_prev_bytes", st.storage_alias_repeat_prev_bytes);
    num("storage_alias_cache_hits", st.storage_alias_cache_hits);
    num("storage_alias_cache_hit_bytes", st.storage_alias_cache_hit_bytes);
    num("storage_alias_cache_miss_cold", st.storage_alias_cache_miss_cold);
    num("storage_alias_cache_miss_write", st.storage_alias_cache_miss_write);
    num("storage_alias_cache_miss_overlap", st.storage_alias_cache_miss_overlap);
    num("storage_alias_cache_miss_untracked", st.storage_alias_cache_miss_untracked);
    j += "\"storage_alias_top\": " + alias_scratch_contents_for(impl_.get()).histogram().json(16) + ", ";
    j += "\"alias_spec_pipe\": " +
         alias_spec_pipe_cache_for<wgpu::ComputePipeline, wgpu::Buffer>(impl_.get()).json() + ", ";
    j += "\"storage_tex_dummies\": " + storage_tex_dummies_for(impl_.get()).json(16) + ", ";
    num("alias_scratch_live_count", st.alias_scratch_live_count);
    num("alias_scratch_live_mb", st.alias_scratch_live_bytes / (1ull << 20));
    num("alias_scratch_peak_mb", st.alias_scratch_peak_bytes / (1ull << 20));
    num("alias_scratch_hits", st.alias_scratch_hits);
    num("alias_scratch_upsized", st.alias_scratch_upsized);
    num("alias_scratch_misses", st.alias_scratch_misses);
    num("alias_scratch_evictions", st.alias_scratch_evictions);
    num("alias_scratch_evicted_mb", st.alias_scratch_evicted_bytes / (1ull << 20));
    num("storage_tex_alias_copies", st.storage_tex_alias_copies);
    num("storage_tex_alias_restarts", st.storage_tex_alias_restarts);
    num("bind_group_unfilterable_dummies", st.bind_group_unfilterable_dummies);
    num("bind_group_sample_type_dummies", st.bind_group_sample_type_dummies);
    num("sample_type_hints", st.sample_type_hints);
    num("buffer_bindings_clamped", st.buffer_bindings_clamped);
    num("buffer_bindings_dummied", st.buffer_bindings_dummied);
    num("remap_min_size_extended", st.remap_min_size_extended);
    num("remap_min_size_twins", st.remap_min_size_twins);
    num("explicit_min_size_extended", st.explicit_min_size_extended);
    num("explicit_min_size_twins", st.explicit_min_size_twins);
    num("explicit_min_size_dummies", st.explicit_min_size_dummies);
    num("v1_min_size_extended", st.v1_min_size_extended);
    num("v1_min_size_twins", st.v1_min_size_twins);
    num("v1_min_size_unfit", st.v1_min_size_unfit);
    num("remap_min_size_splits", st.remap_min_size_splits);
    num("remap_min_size_dummies", st.remap_min_size_dummies);
    num("depth_float_copies", st.depth_float_copies);
    num("depth_twin_refreshes_deferred", st.depth_twin_refreshes_deferred);
    num("norm16_twins_created", st.norm16_twins_created);
    num("norm16_twin_copies", st.norm16_twin_copies);
    num("norm16_twin_binds", st.norm16_twin_binds);
    num("float_depth_twins_created", st.float_depth_twins_created);
    num("float_depth_twin_copies", st.float_depth_twin_copies);
    num("float_depth_twin_binds", st.float_depth_twin_binds);
    num("rgb9e5_twins_created", st.rgb9e5_twins_created);
    num("rgb9e5_twin_copies", st.rgb9e5_twin_copies);
    num("rgb9e5_twin_binds", st.rgb9e5_twin_binds);
    num("bitcast_twins_created", st.bitcast_twins_created);
    num("bitcast_twin_copies", st.bitcast_twin_copies);
    num("bitcast_twin_binds", st.bitcast_twin_binds);
    num("unfilterable_dummy_not_norm16", st.unfilterable_dummy_not_norm16);
    num("unfilterable_dummy_view_format", st.unfilterable_dummy_view_format);
    num("unfilterable_dummy_no_twin", st.unfilterable_dummy_no_twin);
    num("depth_twins_created", st.depth_twins_created);
    num("depth_int_twins_created", st.depth_int_twins_created);
    num("depth_half_twins_created", st.depth_half_twins_created);
    num("pipeline_variants_created", st.pipeline_variants_created);
    num("pipeline_variants_unsupported", st.pipeline_variants_unsupported);
    num("pipeline_variants_failed", st.pipeline_variants_failed);
    num("depth_stencil_direct_binds", st.depth_stencil_direct_binds);
    num("show_target_frames", st.show_target_frames);
    num("show_target_unavailable", st.show_target_unavailable);
    num("manifest_layouts_resolved", st.manifest_layouts_resolved);
    num("v1_synth_samplers", st.v1_synth_samplers);
    num("timer_frames", st.timer_frames);
    num("timer_passes", st.timer_passes);
    num("timer_segments", st.timer_segments);
    num("timer_splits", st.timer_splits);
    num("timer_split_supported", st.timer_split_supported ? 1 : 0);
    num("timer_frames_skipped", st.timer_frames_skipped);
    num("timer_supported", st.timer_supported ? 1 : 0);
    num("limits_raised", st.limits_raised ? 1 : 0);
    num("async_pipelines", st.async_pipelines);
    num("async_pipeline_waits", st.async_pipeline_waits);
    num("compile_cap", st.compile_cap);
    j += "\"compile_cap_source\": \"" + st.compile_cap_source + "\", ";
    num("compile_cap_ram_mb", st.compile_cap_ram_mb);
    num("compile_gated", st.compile_gated);
    num("compile_gated_forced", st.compile_gated_forced);
    num("compile_in_flight_max", st.compile_inflight_max);
    num("compile_guard_limit", kBrowserCompileBudget);
    num("compile_slot_timeouts", st.compile_slot_timeouts);
    j += "\"compile_budget_source\": \"" + st.compile_budget_source + "\", ";
    num("compile_budget_min_mb", st.compile_budget_min_mb);
    num("compile_budget_peak_mb", st.compile_budget_peak_mb);
    num("compile_budget_waits", st.compile_budget_waits);
    num("compile_budget_wait_ms", st.compile_budget_wait_ns / 1000000);
    num("compile_budget_timeouts", st.compile_budget_timeouts);
    num("replay_threads_requested", st.replay_threads_requested);
    num("async_pipeline_wait_ns", st.async_pipeline_wait_ns);
    num("pipeline_pending_skips", st.pipeline_pending_skips);
    num("mesh_draws_stale_skips", st.mesh_draws_stale_skips);
    num("remap_reflected_layouts", st.remap_reflected_layouts);
    num("remap_layouts_over_limits", st.remap_layouts_over_limits);
    num("remap_over_limit_skips", st.remap_over_limit_skips);
    num("layout_fit_pipelines", st.layout_fit_pipelines);
    num("layout_fit_wgsl_groups", st.layout_fit_wgsl_groups);
    num("layout_fit_over_limits", st.layout_fit_over_limits);
    num("layout_fit_still_over", st.layout_fit_still_over);
    num("layout_fit_dummy_binds", st.layout_fit_dummy_binds);
    num("layout_fit_unused_groups", st.layout_fit_unused_groups);
    num("layout_fit_restores", st.layout_fit_restores);
    num("over_limit_bind_group_layouts", st.over_limit_bind_group_layouts);
    num("over_limit_binds_skipped", st.over_limit_binds_skipped);
    num("invalid_bind_group_layouts", st.invalid_bind_group_layouts);
    num("invalid_textures", st.invalid_textures);
    num("error_scope_packets", st.error_scope_packets);
    num("invalid_pipeline_layouts", st.invalid_pipeline_layouts);
    num("invalid_bind_groups", st.invalid_bind_groups);
    num("scope_pop_waits", st.scope_pop_waits);
    num("invalid_pipelines", st.invalid_pipelines);
    num("skip_invalid_bind_group", st.skip_invalid_bind_group);
    num("skip_invalid_bind_group_sets", st.skip_invalid_bind_group_sets);
    j += "\"packet_error_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.packet_error_kinds) {
            j += (first ? "\"" : ", \"") + ErrorScopeLog::json_escape(k) + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    j += "\"async_failure_kinds\": {";
    {
        bool first = true;
        for (const auto& [k, v] : st.async_failure_kinds) {
            j += (first ? "\"" : ", \"") + k + "\": " + std::to_string(v);
            first = false;
        }
    }
    j += "}, ";
    j += "\"async_failure_summary\": [";
    {
        bool first = true;
        for (const auto& g : top_failure_groups(st.async_failure_groups, 20, &st.async_failure_samples)) {
            char b[128];
            std::snprintf(b, sizeof b, "{\"vs\": \"0x%016llx\", \"fs\": \"0x%016llx\", \"count\": %llu, \"kind\": \"",
                          static_cast<unsigned long long>(g.vs), static_cast<unsigned long long>(g.fs),
                          static_cast<unsigned long long>(g.count));
            j += first ? "" : ", ";
            j += b;
            j += g.kind + "\", \"sample\": \"" + g.sample + "\"}";
            first = false;
        }
    }
    j += "], ";
    num("limit_uniform_buffers_per_stage", st.limit_uniform_buffers_per_stage);
    num("limit_storage_buffers_per_stage", st.limit_storage_buffers_per_stage);
    num("limit_sampled_textures_per_stage", st.limit_sampled_textures_per_stage);
    num("limit_samplers_per_stage", st.limit_samplers_per_stage);
    num("limit_storage_textures_per_stage", st.limit_storage_textures_per_stage);
    num("quarantine_skips", st.quarantine_skips);
    num("async_pipeline_failures", st.async_pipeline_failures);
    num("pipeline_failed_skips", st.pipeline_failed_skips);
    j += "\"failed_pipeline_hashes\": [";
    for (size_t i = 0; i < st.failed_pipeline_hashes.size(); ++i) {
        char hb[32];
        std::snprintf(hb, sizeof hb, "%s\"0x%016llx\"", i ? ", " : "",
                      static_cast<unsigned long long>(st.failed_pipeline_hashes[i]));
        j += hb;
    }
    j += "], ";
    num("write_masks_cleared", st.write_masks_cleared);
    num("unknown_opcodes", st.unknown_opcodes);
    auto table = [&](const char* k, const std::array<uint64_t, kOpcodeSlots>& t) {
        j += "\"";
        j += k;
        j += "\": {";
        bool first = true;
        for (size_t i = 0; i < t.size(); ++i) {
            if (!t[i]) continue;
            if (!first) j += ", ";
            first = false;
            j += "\"" + std::to_string(i) + "\": " + std::to_string(t[i]);
        }
        j += "}";
    };
    num("ns_execute", st.ns_execute);
    num("ns_process_events", st.ns_process_events);
    num("ns_flush_readbacks", st.ns_flush_readbacks);
    num("ns_poll", st.ns_poll);
    num("ns_present_acquire", st.ns_present_acquire);
    num("ns_present_encode", st.ns_present_encode);
    num("ns_present_submit", st.ns_present_submit);
    num("ns_present_swap", st.ns_present_swap);
    num("ns_flush_acquire", st.ns_flush_acquire);
    num("ns_flush_encode", st.ns_flush_encode);
    num("ns_flush_submit", st.ns_flush_submit);
    num("ns_flush_collect", st.ns_flush_collect);
    if (!impl_->reorder_models.empty()) {
        auto rs = [](const ReorderStats& r) {
            std::string o = "{";
            auto f = [&](const char* k, uint64_t v) { o += (o.size() > 1 ? ", \"" : "\"") + std::string(k) + "\": " + std::to_string(v); };
            f("frames", r.frames);
            f("segments", r.segments);
            f("draws", r.draws);
            f("dispatches", r.dispatches);
            f("render_units", r.render_units);
            f("compute_units", r.compute_units);
            f("render_joined", r.render_joined);
            f("render_joined_adjacent", r.render_joined_adjacent);
            f("compute_joined", r.compute_joined);
            f("passes_removed", r.passes_removed());
            f("unknown_units", r.unknown_units);
            f("stop_dependency", r.stop_dependency);
            f("stop_unknown", r.stop_unknown);
            f("stop_window", r.stop_window);
            f("stop_segment", r.stop_segment);
            f("switches_before", r.switches_before);
            f("switches_after", r.switches_after);
            return o + "}";
        };
        j += "\"reorder_window\": [";
        for (size_t i = 0; i < impl_->reorder_models.size(); ++i) {
            const ReorderWindow& m = impl_->reorder_models[i];
            j += (i ? ", " : "") + std::string("{\"window\": ") + std::to_string(m.window()) +
                 ", \"ignore_hazards\": " + (m.ignore_hazards() ? "1" : "0") +
                 ", \"tight_ranges\": " + (m.tight_ranges() ? "1" : "0") + ", \"total\": " + rs(m.total()) +
                 ", \"heavy\": " + rs(m.heavy()) + "}";
        }
        j += "], \"reorder_unknown\": {";
        for (size_t i = 0; i < kRuCount; ++i)
            j += (i ? ", \"" : "\"") + std::string(Impl::kReorderUnknownNames[i]) + "\": " +
                 std::to_string(impl_->reorder_unknown[i]);
        j += "}, \"reorder_resolved\": {";
        for (size_t i = 0; i < kRrCount; ++i)
            j += (i ? ", \"" : "\"") + std::string(Impl::kReorderResolvedNames[i]) + "\": " +
                 std::to_string(impl_->reorder_resolved[i]);
        j += "}, ";
    }
    j += "\"pass_cmd_ns\": {";
    for (size_t i = 0, n = 0; i < kPassCmdKinds; ++i) {
        if (!st.pass_cmd_count[i]) continue;
        j += (n++ ? ", \"" : "\"") + std::string(kPassCmdNames[i]) + "\": [" + std::to_string(st.pass_cmd_ns[i]) +
             ", " + std::to_string(st.pass_cmd_count[i]) + "]";
    }
    j += "}, ";
    j += "\"present_mode_requested\": \"" + std::string(present_choice_name(impl_->options.present_mode)) +
         "\", \"present_mode_actual\": \"" + impl_->present_mode_name + "\", ";
    num("max_fps", impl_->options.max_fps);
    table("opcode_ns", st.opcode_ns);
    j += ", ";
    table("handled", st.handled);
    j += ", ";
    table("unhandled", st.unhandled);
    j += ", ";
    table("packet_errors_by_opcode", st.packet_errors_by_opcode);
    {
        // Persistent Dawn blob cache (blob_cache.h): hits are shader / pipeline compiles a previous run
        // already paid for; misses were compiled now (and stored).
        std::string dir;
        for (char c : st.blob_cache_dir) {
            if (c == '"' || c == '\\') dir += '\\';
            dir += c;
        }
        j += ", \"blob_cache\": {\"enabled\": ";
        j += st.blob_cache_enabled ? "true" : "false";
        j += ", \"dir\": \"" + dir + "\"";
        auto bn = [&](const char* k, uint64_t v) { j += std::string(", \"") + k + "\": " + std::to_string(v); };
        bn("hits", st.blob_hits);
        bn("misses", st.blob_misses);
        bn("stores", st.blob_stores);
        bn("bytes_loaded", st.blob_bytes_loaded);
        bn("bytes_stored", st.blob_bytes_stored);
        bn("evictions", st.blob_evictions);
        bn("corrupt", st.blob_corrupt);
        bn("entries", st.blob_entries);
        bn("total_bytes", st.blob_total_bytes);
        bn("max_bytes", st.blob_max_bytes);
        bn("io_max_ms", st.blob_io_max_ns / 1000000ull);
        bn("io_slow", st.blob_io_slow);
        j += "}, ";
    }
    j += "\"pipeline_replay\": " + impl_->replay_json() + ", ";
    if (impl_->device_error_kinds.total() > 0) j += "\"device_error_kinds\": " + impl_->device_error_kinds.json() + ", ";
    if (impl_->options.gpu_error_scopes || impl_->error_scope_log.total() > 0) {
        j += "\"error_scopes\": " + impl_->error_scope_log.json() + ", ";
    }
    if (impl_->options.gpu_validation) {
        auto esc = [](const std::string& in) {
            std::string o;
            for (char c : in) {
                if (c == '"' || c == '\\') {
                    o += '\\';
                    o += c;
                } else if (static_cast<unsigned char>(c) >= 0x20) {
                    o += c;
                }
            }
            return o;
        };
        std::lock_guard<std::mutex> lock(impl_->validation_mutex);
        std::vector<const std::pair<const std::string, ValidationEntry>*> rows;
        for (const auto& kv : impl_->validation_errors) rows.push_back(&kv);
        std::sort(rows.begin(), rows.end(), [](auto* a, auto* b) { return a->second.count > b->second.count; });
        j += "\"validation\": {\"scoped_packets\": " + std::to_string(impl_->validation_scoped_packets) +
             ", \"total_errors\": " + std::to_string(impl_->validation_total) +
             ", \"unique_errors\": " + std::to_string(rows.size()) + ", \"errors\": [";
        for (size_t i = 0; i < rows.size() && i < 60; ++i) {
            const auto& e = rows[i]->second;
            if (i) j += ", ";
            j += "{\"count\": " + std::to_string(e.count) + ", \"kind\": \"" + e.kind + "\", \"first_packet\": " +
                 std::to_string(e.first_packet) + ", \"first_opcode\": " + std::to_string(e.first_opcode) + ", \"opcodes\": {";
            bool first = true;
            for (const auto& oc : e.by_opcode) {
                if (!first) j += ", ";
                first = false;
                j += "\"" + std::to_string(oc.first) + "\": " + std::to_string(oc.second);
            }
            j += "}, \"text\": \"" + esc(rows[i]->first) + "\"}";
        }
        j += "]}, ";
    }
    j += "\"layout_over_limit\": " + impl_->layout_over_limit.json() + ", ";
    j += "\"adapter\": {\"backend\": \"" + impl_->adapter.backend + "\"}";
    j += ", \"device_error_log\": [";
    for (size_t i = 0; i < st.device_error_log.size(); ++i) {
        if (i) j += ", ";
        j += "\"";
        for (char c : st.device_error_log[i]) {
            if (c == '"' || c == '\\') {
                j += '\\';
                j += c;
            } else if (static_cast<unsigned char>(c) >= 0x20) {
                j += c;
            }
        }
        j += "\"";
    }
    j += "]";
    j += "}";
    return j;
}

}  // namespace playgta6::gpu::native_exec
