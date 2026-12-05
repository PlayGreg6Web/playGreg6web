#include "gpu/address_thrash_guard.h"

#include <iterator>

namespace playgta6::gpu {

void AddressThrashGuard::note_evicted(uint64_t key, uint64_t present) {
    if (evicted_.size() >= kMaxKeys && evicted_.find(key) == evicted_.end()) {
        evicted_.clear();
    }
    evicted_[key] = present;
}

AddressThrashGuard::MissResult AddressThrashGuard::on_miss(uint64_t key, uint64_t present) {
    MissResult r;
    const auto it = evicted_.find(key);
    if (it == evicted_.end()) {
        return r;
    }
    r.recreate = true;
    r.age = present >= it->second ? present - it->second : 0;
    evicted_.erase(it);
    if (r.age <= kThrashPresents) {
        if (hot_.size() >= kMaxKeys && hot_.find(key) == hot_.end()) {
            // Drop the keys whose hot window ended; everything if that frees nothing.
            for (auto h = hot_.begin(); h != hot_.end();) {
                h = present > h->second + kHotPresents ? hot_.erase(h) : std::next(h);
            }
            if (hot_.size() >= kMaxKeys) {
                hot_.clear();
            }
        }
        hot_[key] = present;
    }
    return r;
}

bool AddressThrashGuard::is_hot(uint64_t key, uint64_t present) const {
    const auto it = hot_.find(key);
    return it != hot_.end() && present <= it->second + kHotPresents;
}

}  // namespace playgta6::gpu
