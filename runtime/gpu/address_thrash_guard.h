#pragma once

// Address-texture eviction thrash guard (#2419). An address texture (known only by a view at an
// address) that the LRU drops is torn down; the next view of the same key creates a new texture and
// uploads every level again. In the 3D scene most such keys came back within a few presents, so the
// eviction freed nothing for long and only re-sent the same texels (~85% of texture upload bytes).
//
// A key re-created within kThrashPresents of its eviction is marked hot; while hot (kHotPresents
// since the last such re-create) both address-texture eviction paths (the count ceiling and VRAM
// reclamation) pass over it. Cold keys are still evicted as before.
//
// Not thread-safe: used under the device's address_textures_mutex_.

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace playgta6::gpu {

class AddressThrashGuard {
public:
    static constexpr uint64_t kThrashPresents = 8;
    static constexpr uint64_t kHotPresents = 64;
    static constexpr size_t kMaxKeys = size_t{1} << 16;

    struct MissResult {
        bool recreate = false;  // the key had been evicted before
        uint64_t age = 0;       // presents since that eviction
    };

    void note_evicted(uint64_t key, uint64_t present);
    // A lookup that needs a new texture for `key`.
    MissResult on_miss(uint64_t key, uint64_t present);
    bool is_hot(uint64_t key, uint64_t present) const;
    size_t hot_count() const noexcept { return hot_.size(); }

private:
    std::unordered_map<uint64_t, uint64_t> evicted_;  // key -> present of its eviction
    std::unordered_map<uint64_t, uint64_t> hot_;      // key -> present of its last quick re-create
};

}  // namespace playgta6::gpu
