#pragma once

// Loading-phase prewarm queue (backlog 27).
//
// The title creates thousands of pipelines while it loads; a big compute program can take a driver
// tens of seconds to build. This queue lets the host build shader modules / pipelines ahead of the
// title's first use, on a background path, in the order earlier runs first used them.
//
// Sources of work:
//   * a recorded "warm list" (pipelines the title created in earlier runs, in first-use order), stored
//     by the host outside git and handed in with load_warm_list();
//   * the shader pack index (entries whose stage keys the pack cannot resolve are dropped).
// The title's own creations are reported with note_title_pipeline(): that records first-use order for
// the next run's warm list and retires a queued entry the title reached first.
//
// The queue is bookkeeping only (no GPU packets). The host pulls tasks with take(), builds the
// shader modules / pipelines, and reports back with complete(). Thread-safe.
//
// Warm list format (little endian): header {char magic[4] "PG6W", u32 version, u32 count, u32 0}.
//   version 1 (module-only): count entries of 24 bytes {u8 kind (0 graphics, 1 compute), u8 reserved[7],
//     u64 key0, u64 key1}. Graphics: key0 = vertex pack key, key1 = fragment pack key (0 = none).
//     Compute: key0 = compute pack key, key1 = 0.
//   version 2 (full pipelines): count entries of {u8 kind, u8 reserved[3], u32 detail_len, u64 key0,
//     u64 key1} (24 bytes) followed by detail_len bytes. detail_len 0 = a module-only entry as in v1;
//     otherwise the detail is an opaque pipeline description (prewarm_pipeline_desc.h: pipeline state key,
//     bind-group / pipeline layout, ...) that the host replays to create the pipeline ahead of the title.
//   A list without any detail is written as version 1, so older builds keep reading it; version 1 lists
//   always load.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpu/shader_pack_index.h"

namespace playgta6::gpu {

inline constexpr uint32_t kPrewarmKindGraphics = 0;
inline constexpr uint32_t kPrewarmKindCompute = 1;
inline constexpr size_t kPrewarmListHeaderBytes = 16;
inline constexpr size_t kPrewarmListEntryBytes = 24;
inline constexpr uint32_t kPrewarmMaxEntries = 1u << 20;
inline constexpr size_t kNoKeyIdentities = 16;  // distinct no-key shader identities the report names
inline constexpr uint32_t kPrewarmMaxDetailBytes = 1u << 20;  // per entry
inline constexpr uint32_t kPrewarmListVersionModules = 1;
inline constexpr uint32_t kPrewarmListVersionPipelines = 2;
inline constexpr uint32_t kPrewarmDefaultMaxInFlight = 4;
// List entries after the one the title reached that move into the priority lane (pipeline_prewarm.cpp).
inline constexpr size_t kPrewarmLookahead = 48;

// A unit of work handed to the host. Plain data: it is copied across the wasm boundary (24 bytes).
struct PrewarmTask {
    uint32_t id = 0;    // pass back to complete()
    uint32_t kind = 0;  // kPrewarmKind*
    uint64_t key0 = 0;
    uint64_t key1 = 0;
};
static_assert(sizeof(PrewarmTask) == 24, "PrewarmTask is part of the host ABI");

struct PrewarmProgress {
    uint32_t total = 0;      // entries ever queued
    uint32_t queued = 0;     // waiting
    uint32_t in_flight = 0;  // taken by the host, not completed
    uint32_t done = 0;       // built ahead of the title
    uint32_t failed = 0;     // host reported failure
    uint32_t skipped = 0;    // the title created them first (or the pack cannot resolve them)
    uint32_t observed = 0;   // distinct pipelines the title created this run
    uint32_t reserved = 0;
    uint64_t longest_ns = 0;  // longest single build the host reported
    uint64_t total_ns = 0;    // summed build time
};
static_assert(sizeof(PrewarmProgress) == 48, "PrewarmProgress is part of the host ABI");

// Prewarm payoff counters (boot report): `prewarmed` built ahead of the title, `hit` of those the title
// then used (the pipeline was ready before first use), `wasted` built but never used (so far).
// The same counters for full pipelines (entries with a detail description) are kept apart.
struct PrewarmUse {
    uint32_t prewarmed = 0;
    uint32_t hit = 0;
    uint32_t wasted = 0;
    uint32_t pipelines_prewarmed = 0;
    uint32_t pipelines_hit = 0;
    uint32_t pipelines_wasted = 0;
};

// Why a host build of a warm-list pipeline failed (boot report pipeline_prewarm.failed_by_cause).
// Failures are rejects before anything is submitted: a WGSL compile or limit error surfaces later, in the
// title's async pipeline counters, not here.
enum class PrewarmFailCause : uint8_t {
    Desc,          // the stored description does not decode, or its keys / kind differ from the list entry
    LegacyLayout,  // layout recorded for the pre-renumbering fragment binding numbers (stale list vs runtime)
    Pack,          // the pack cannot resolve a stage key of the entry
    Module,        // the pack module of a stage could not be created
    Layout,        // the pipeline layout cannot be replayed (binding arrays unsupported, group 3 owned by the runtime)
    Create,        // the compute pipeline could not be acquired
    Count
};
const char* prewarm_fail_cause_name(PrewarmFailCause c) noexcept;

// Detailed diagnostics for prewarm queue efficiency and build latency distribution.
struct PrewarmDiagnostics {
    uint32_t races_lost = 0;           // complete_lost() calls (title beat in-flight prewarm)
    uint32_t layout_rebuilds = 0;      // built with another layout than the title's (warm list of another pack): built again
    uint32_t retired_queued = 0;       // queued entries retired because the title reached them first
    uint32_t pack_skipped = 0;         // warm-list entries skipped because the pack could not resolve them
    uint32_t priority_queued = 0;      // entries enqueued or promoted into the priority lane
    uint32_t unrecorded_no_key = 0;    // title pipelines left out of the warm list: a stage is not a pack module
    uint32_t unrecorded_layout = 0;    // ... : the layout cannot be replayed (runtime-owned group, missing join)
    uint32_t no_key_by_cause[3] = {};  // unrecorded_no_key by PrewarmNoKey: no module, mesh draw stage, other runtime stage
    uint32_t fail_by_cause[static_cast<size_t>(PrewarmFailCause::Count)] = {};  // failed builds by PrewarmFailCause
    uint32_t kept_unreached = 0;       // warm-list entries of earlier runs this run never reached, kept by save
    uint32_t builds_completed = 0;     // complete() calls (ok or failed)
    uint64_t avg_build_ns = 0;         // total_ns / builds_completed (0 when none)
    uint64_t longest_build_ns = 0;     // longest single build reported
    uint32_t latency_buckets[5] = {};  // <1ms, 1..10ms, 10..50ms, 50..200ms, >=200ms
};

using PrewarmDetail = std::shared_ptr<const std::vector<uint8_t>>;

// Why a title pipeline could not become a full warm-list entry (it stays module-only, or absent).
enum class PrewarmUnrecorded : uint8_t { NoPackKey, Layout };

// What the stage without a pack key is: no module at all, the vertex stage the runtime generates for an
// emulated mesh draw, or another module the runtime built from its own WGSL.
enum class PrewarmNoKey : uint8_t { NoModule, MeshDraw, Runtime };

// What the warm list / prewarm did for the pipelines of one shader (boot report, pipeline_pending table).
enum class PrewarmProvenance : uint8_t {
    Prewarmed,     // a full pipeline built ahead of the title (the pipeline was compiling before first use)
    TitleFirst,    // a full entry was in the list, the title created the pipeline before the prewarm got to it
    QueuedUnbuilt, // a full entry still waiting in the queue
    ModuleOnly,    // only the shader module is in the list: the pipeline itself compiles at first use
    LayoutNotReplayable,  // the title's pipeline layout could not be described, so no full entry exists
    Failed,        // the prewarm build failed
    RuntimeNew,    // not in the warm list, first created by the title this run
    Unknown,       // neither in the list nor created through the recorded paths
};
const char* prewarm_provenance_name(PrewarmProvenance p) noexcept;

class PipelinePrewarm {
public:
    // Pack used to drop entries it cannot resolve. May be null (then nothing is dropped).
    void set_pack_index(std::shared_ptr<const ShaderPackIndex> index);
    // Optional WGSL byte sizes per pack key. When set, load_warm_list() queues full pipelines
    // before module-only entries and puts heavy (>= 128 KiB) full pipelines first (largest first)
    // so slow RT/lighting compute shaders begin compiling immediately during loading.
    void set_pack_sizes(std::shared_ptr<const ShaderPackSizes> sizes);

    void set_max_in_flight(uint32_t n);

    // Parses a warm list and queues its entries in list order (= earlier first-use order). Entries
    // already queued, taken or observed are not queued again. False + message when malformed (the
    // queue is unchanged). `queued` receives how many were added.
    bool load_warm_list(const uint8_t* data, size_t size, std::string* error, uint32_t* queued = nullptr);

    // Serialises the pipelines the title created this run, in first-use order, followed by the entries
    // of the loaded list this run did not reach (a short or early-ending run must not shrink the list;
    // a module-only entry a full pipeline supersedes is dropped; failed builds are not kept).
    std::vector<uint8_t> save_warm_list() const;

    // The title created a pipeline. True when it is new this run. A queued entry for it is retired.
    bool note_title_pipeline(uint32_t kind, uint64_t key0, uint64_t key1);
    // The same for a full pipeline: `detail` is the opaque description the host needs to recreate it
    // (empty = treated as note_title_pipeline). Distinct pipelines of one shader pair (different state
    // keys) are distinct entries.
    bool note_title_pipeline_full(uint32_t kind, uint64_t key0, uint64_t key1, std::vector<uint8_t> detail);
    // The title used a pipeline the host built ahead (task id from take()): counts as a hit and enters
    // the observed list (for the next run) like a title creation.
    bool note_task_used(uint32_t task_id);
    // The title reached a pipeline the host built ahead with another layout than its own and creates it
    // again. When `task_id` is supplied, the superseded prewarm slot is retired so save_warm_list()
    // drops the stale layout instead of replaying it on future runs.
    void note_layout_rebuild(uint32_t task_id = 0);

    // The title created a pipeline that could not be recorded as a full entry (counted for the report).
    // `key0` / `key1`: the pack keys of its stages (0 = none); kept for the layout case, so the report can
    // name the shaders whose pipelines the list cannot rebuild.
    void note_unrecorded(PrewarmUnrecorded why, uint64_t key0 = 0, uint64_t key1 = 0);
    // A NoPackKey pipeline with the cause of its stage and the stage's shader identity (0 = none): counted like
    // note_unrecorded(NoPackKey), plus per cause, and the first distinct identities are kept for the report.
    void note_no_key(PrewarmNoKey cause, uint64_t identity);
    // The first distinct shader identities note_no_key saw (bounded).
    std::vector<uint64_t> no_key_identities() const;
    // How the pipelines using `shader_key` (either stage key of a list entry) were handled this run.
    PrewarmProvenance provenance_of(uint64_t shader_key) const;

    // Detail of a taken task (null for module-only entries or an unknown id).
    PrewarmDetail detail_of(uint32_t task_id) const;

    // Enqueues a pipeline in the high-priority lane (drained before the normal warm-list queue),
    // or promotes an already-queued entry into the priority lane. The queue also does this itself: when the
    // title reaches a list entry, the next kPrewarmLookahead entries of the list move into the lane.
    bool enqueue_priority(uint32_t kind, uint64_t key0, uint64_t key1, std::vector<uint8_t> detail = {});

    // Hands up to `max` tasks to the host in queue order, never exceeding the in-flight cap.
    size_t take(PrewarmTask* out, size_t max);
    // Live full-pipeline mode: hands out only reached full-pipeline entries (`id.k2 != 0 && reached`),
    // leaving unreached tail entries and module-only stubs untouched in State::Queued so save_warm_list()
    // preserves `kept_unreached` without burning compile slots on unreached/no-op entries.
    size_t take_full_reached(PrewarmTask* out, size_t max);
    // True when the loaded list contains at least one full-pipeline entry (`id.k2 != 0`).
    bool has_full_entries() const;

    // The host finished (or failed) a taken task. False for an unknown id.
    bool complete(uint32_t id, bool ok, uint64_t build_ns);
    // Why the build the host is about to report as failed failed (diagnostics only).
    void note_fail_cause(PrewarmFailCause cause);
    // The host found the title had already created the pipeline when it came to build it: nothing was
    // built, the entry counts as skipped.
    bool complete_lost(uint32_t id);

    PrewarmProgress progress() const;
    PrewarmUse use_stats() const;
    PrewarmDiagnostics diagnostics() const;

    void reset();

private:
    struct Identity {
        uint32_t kind;
        uint64_t k0;
        uint64_t k1;
        uint64_t k2;  // hash of the detail (0 = module-only)
        bool operator==(const Identity& o) const noexcept {
            return kind == o.kind && k0 == o.k0 && k1 == o.k1 && k2 == o.k2;
        }
    };
    struct IdentityHash {
        size_t operator()(const Identity& i) const noexcept {
            uint64_t h = i.k0 * 0x9E3779B97F4A7C15ull;
            h ^= (i.k1 + 0x7F4A7C15ull + (h << 6) + (h >> 2));
            h ^= (i.k2 + 0x7F4A7C15ull + (h << 6) + (h >> 2));
            return static_cast<size_t>(h ^ i.kind);
        }
    };
    enum class State : uint8_t { Queued, InFlight, Done, Used, Failed, Skipped };  // Used: Done, then the title used it
    struct Slot {
        Identity id;
        State state;
        PrewarmDetail detail;
        bool in_priority = false;
        bool reached = true;
    };

    bool resolvable(const Identity& i) const;
    // A slot of the loaded list this run did not reach: save_warm_list() keeps it.
    bool keep_unreached(const Slot& s) const;
    bool note_locked(const Identity& id, PrewarmDetail detail);
    // The title reached the list entry at slot `index`: the entries right after it move to the priority lane.
    void promote_ahead_locked(size_t index);
    void adjust_state_counters(const Slot& s, State state, int32_t delta) noexcept;
    void set_slot_state(Slot& s, State next) noexcept;

    mutable std::mutex mu_;
    std::shared_ptr<const ShaderPackIndex> pack_;
    std::shared_ptr<const ShaderPackSizes> pack_sizes_;
    std::vector<Slot> slots_;                                           // task id - 1 -> slot
    std::unordered_map<Identity, uint32_t, IdentityHash> by_identity_;  // -> task id
    std::deque<uint32_t> priority_queue_;                               // high-priority task ids, drained first
    std::deque<uint32_t> queue_;                                        // task ids, queue order
    std::unordered_set<uint64_t> layout_unreplayable_;                  // stage keys of pipelines with a layout the list cannot describe
    std::vector<Identity> observed_;                                    // title creations in first-use order
    std::vector<PrewarmDetail> observed_detail_;                        // parallel to observed_
    std::unordered_map<Identity, uint32_t, IdentityHash> observed_set_;
    uint32_t max_in_flight_ = kPrewarmDefaultMaxInFlight;
    uint32_t queued_count_ = 0;
    uint32_t in_flight_ = 0;
    uint32_t done_count_ = 0;
    uint32_t failed_count_ = 0;
    uint32_t skipped_count_ = 0;
    uint32_t mod_done_ = 0;
    uint32_t mod_used_ = 0;
    uint32_t full_done_ = 0;
    uint32_t full_used_ = 0;
    uint32_t races_lost_ = 0;
    uint32_t layout_rebuilds_ = 0;
    uint32_t retired_queued_ = 0;
    uint32_t pack_skipped_ = 0;
    uint32_t priority_queued_ = 0;
    uint32_t unrecorded_no_key_ = 0;
    uint32_t unrecorded_layout_ = 0;
    uint32_t no_key_by_cause_[3] = {};
    uint32_t fail_by_cause_[static_cast<size_t>(PrewarmFailCause::Count)] = {};
    std::vector<uint64_t> no_key_identities_;
    uint32_t builds_completed_ = 0;
    uint32_t latency_buckets_[5] = {};
    uint64_t longest_ns_ = 0;
    uint64_t total_ns_ = 0;
};

// Process-wide instance used by the boot layer and the title-side creation hooks.
PipelinePrewarm& pipeline_prewarm();

}  // namespace playgta6::gpu
