#pragma once

// Native side of the pipeline prewarm (backlog 27): the warm list file and the background builder.
//
// The warm list lives outside git in a per-title cache directory beside the object / lift caches
// (%LOCALAPPDATA%/playgta6/pipeline-warm/<title>.pg6w; ~/.cache/playgta6/pipeline-warm elsewhere;
// `--pipeline-warm-list <path>` overrides, "off" disables). It holds shader pack keys only, never game bytes.
//
// Boot: prewarm_host_configure() loads the file into pipeline_prewarm() (a missing or corrupt file is
// ignored); prewarm_host_start() runs a background thread that builds the queued pipelines through the
// device's normal creation path before the title first uses them. prewarm_host_save() writes the
// pipelines the title created this run, in first-use order (boot end, relaunch, suspend).

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "gpu/pipeline_prewarm.h"

namespace playgta6::gpu {

// "<cache root>/playgta6/pipeline-warm/<title>.pg6w" ("" when no cache root can be found).
std::string default_warm_list_path(const std::string& title);

// Reads a whole file; false when it cannot be opened.
bool read_warm_list_file(const std::string& path, std::vector<uint8_t>* out);
// Writes through a temporary file and a rename, so a crash never leaves a torn list. Creates the
// directory. A list without entries (no pipelines observed) is not written, so a short run never
// erases a good list.
bool write_warm_list_file(const std::string& path, const std::vector<uint8_t>& bytes);

// Sets the path ("" or "off" = disabled) and loads the file into pipeline_prewarm(). Returns how many
// entries were queued; `message` says why nothing was (missing, corrupt, ...).
uint32_t prewarm_host_configure(const std::string& path, std::string* message);

enum class PrewarmBuild : uint8_t {
    Built,   // created ahead of the title
    Lost,    // the title created it first (or while it was being built): nothing to count
    Failed,  // could not be built
};

struct PrewarmBuilder {
    std::function<bool()> ready;                                             // the device exists
    std::function<bool(uint32_t kind, uint64_t key0, uint64_t key1)> build;  // same path as on-demand
    // Full pipelines (warm-list entries with a detail description): builds the host pipeline through the
    // same creation path and ids the title would use, once, under the same lock a concurrent title
    // request takes. Optional: without it, a detailed entry is built like a module-only one (build).
    std::function<PrewarmBuild(uint32_t task_id, uint32_t kind, uint64_t key0, uint64_t key1,
                               const std::vector<uint8_t>& detail)>
        build_pipeline;
    // Optional gate checked before each task: false = the GPU consumer is busy with the title's work, so
    // the builder waits (polling every 2 ms) instead of queueing a pipeline build in front of it. A build
    // is a packet the live executor compiles synchronously (up to seconds for a big compute program);
    // pushed while the title loads, 64 of them filled the live pump queue and the title's own submits
    // waited behind them for the whole load (the title's hang watchdog fired). Null = always build.
    std::function<bool()> may_build;
    // Optional, only read while may_build says busy: true = the compile capacity (shader workers, Dawn's
    // async pipeline compiles) is idle, so one build may still go ahead. Such builds are rate limited to one
    // per busy_interval_ms, so the pump's queue never fills with them (the load hang above). Null = a busy
    // pump always waits for idle.
    std::function<bool()> may_build_busy;
    uint32_t busy_interval_ms = 50;
};

// Busy-pump gate of the live executor (PrewarmBuilder::may_build_busy): a build may go ahead while fewer
// than `backlog_limit` compiles (shader-worker jobs plus Dawn async pipeline compiles, the title's and the
// prewarm's) are outstanding and at most kPrewarmBusyMaxQueuedBatches batches wait in the pump. A cold Dawn
// blob cache keeps some compile running all through the load, so "no compile outstanding" (backlog_limit 0,
// the old gate) let only ~200 of 5,801 entries through and the title reached 2,898 of them first; a
// bounded backlog keeps the compile threads fed without queueing a deep FIFO in front of the title's work.
inline constexpr uint64_t kPrewarmBusyMaxQueuedBatches = 2;
inline bool prewarm_busy_build_allowed(int64_t compile_pending, uint64_t queued_batches, uint32_t backlog_limit) {
    if (queued_batches > kPrewarmBusyMaxQueuedBatches) return false;
    if (backlog_limit == 0) return compile_pending <= 0;
    return compile_pending < static_cast<int64_t>(backlog_limit);
}
// Backlog limit: `env` (PG6_PREWARM_BACKLOG, 0 = only while no compile is outstanding) when it is a
// number, else half the hardware threads, clamped to [2, 16].
uint32_t prewarm_backlog_limit(unsigned hw_threads, const char* env);
// Rate limit of busy builds in ms: `env` (PG6_PREWARM_BUSY_MS) when it is a number, else `fallback`.
uint32_t prewarm_busy_interval_ms(const char* env, uint32_t fallback);

void prewarm_host_start(PrewarmBuilder builder);
void prewarm_host_wait();  // blocks until the queue is drained (then the thread has ended)
void prewarm_host_stop();  // asks the thread to end and joins it

// Saves this run's list to the configured path. No-op when not configured. True when a file was written.
bool prewarm_host_save();

// JSON object for the boot report (queued_total, prewarmed, hit_before_use, wasted, failed, ...,
// yield_ms: time the builder waited on PrewarmBuilder::may_build, busy_builds: builds let through
// while the pump was busy by PrewarmBuilder::may_build_busy).
std::string prewarm_host_report_json();
// The pipeline_pending skips per shader hash (first / last present) with how the warm list handled each
// hash (pipeline_pending_table.h), as a JSON object for the boot report.
std::string pipeline_pending_report_json();

}  // namespace playgta6::gpu
