// Per shader-hash table of the draws / dispatches the D3D12 layer dropped, by reason, for the boot
// report (tools/program_census.py weights unrunnable programs with it). Bounded: the
// kMaxHashes heaviest hashes are tracked (space-saving, see BoundedHashCounts), evicted ones accumulate
// in one "other" bucket, so entries + other are everything recorded.
// Only the drop path touches it (one mutex + hash-map update), never a draw that was emitted.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpu/phase_hash_counts.h"

namespace playgta6::gpu::d3d12_guest {

class DropTable {
public:
    enum class Reason : uint8_t { NoModule, MeshRefused, Bridge, RectList, PipelinePending, Quarantined, PipelineFailed, IndirectSkipped, Count };
    static constexpr size_t kReasons = static_cast<size_t>(Reason::Count);
    static constexpr size_t kMaxHashes = BoundedHashCounts<kReasons>::kMaxHashes;

    using Counts = HashCounts<kReasons>;

    static const char* reason_name(Reason r) {
        switch (r) {
        case Reason::NoModule: return "no_shader_module";
        case Reason::MeshRefused: return "mesh_refused";
        case Reason::Bridge: return "dropped_by_bridge";
        case Reason::RectList: return "rect_list";
        case Reason::PipelinePending: return "pipeline_pending";
        case Reason::Quarantined: return "quarantined";
        case Reason::PipelineFailed: return "pipeline_failed";
        case Reason::IndirectSkipped: return "indirect_skipped";
        case Reason::Count: break;
        }
        return "?";
    }

    // Records `n` dropped draws (or dispatches) against one shader identity.
    void record(uint64_t hash, Reason reason, bool dispatch, uint64_t n = 1) {
        std::lock_guard<std::mutex> lock(mu_);
        map_.add(hash, static_cast<size_t>(reason), dispatch, n);
        phases_.add(current_gpu_phase(), hash, static_cast<size_t>(reason), dispatch, n);
    }

    void reset() {
        std::lock_guard<std::mutex> lock(mu_);
        map_.clear();
        phases_.clear();
    }

    size_t tracked() const {
        std::lock_guard<std::mutex> lock(mu_);
        return map_.tracked();
    }

    // {"0x<16 hex>": total, ...} (hashes only, the shape program_census --drop-counts reads), sorted
    // by total descending.
    std::string by_program_json() const;
    // {"tracked","max_hashes","evicted","other":{draws,dispatches,reasons},
    //  "entries":[{hash,draws,dispatches,reasons,undercount_max?}],
    //  "phases":[{name,tracked,draws,dispatches,other,entries(top 32)}]}
    std::string detail_json() const;

private:
    std::vector<std::pair<uint64_t, BoundedHashCounts<kReasons>::Entry>> sorted() const;
    mutable std::mutex mu_;
    BoundedHashCounts<kReasons> map_;
    PhaseHashMaps<kReasons> phases_;
};

DropTable& drop_table();

}  // namespace playgta6::gpu::d3d12_guest
