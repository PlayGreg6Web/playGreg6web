#pragma once

// Exact O(1)-lookup reverse index mapping WebGPU bind-group id (`gpu_id`) -> BindGroupCache key
// hashes (#2419). Multiple cached descriptor keys can share one immutable `gpu_id` (via
// `share_bind_groups`), so each slot stores up to `kInlineCap` hashes inline and spills rare
// high-fanout ids to a side map. Keeps `BindGroupCache::evict_gpu_ids` O(k) in the number of
// candidate ids with zero full-table scans and zero per-slot heap allocations in the common case.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace playgta6::gpu::d3d12_state {

class BindGroupGpuIdIndex {
public:
    static constexpr uint8_t kInlineCap = 4;

    bool seeded() const noexcept { return seeded_; }
    void set_seeded(bool v) noexcept { seeded_ = v; }
    bool empty() const noexcept { return size_ == 0; }
    size_t size() const noexcept { return size_; }
    bool contains(uint32_t gpu_id) const noexcept { return find_slot(gpu_id) != nullptr; }

    void clear() noexcept {
        if (table_.size() > kMaxRetainedCapacity) {
            std::vector<Slot>().swap(table_);
        } else {
            for (Slot& s : table_) { s.state = kEmpty; s.small_count = 0; s.has_overflow = 0; }
        }
        if (!overflow_.empty()) overflow_.clear();
        size_ = 0;
        tombstones_ = 0;
    }

    void add(uint32_t gpu_id, uint64_t key_hash) {
        if (gpu_id == 0) return;
        if (table_.empty()) {
            rehash(kInitialCapacity);
        } else if ((size_ + tombstones_ + 1u) * 10u >= table_.size() * 7u) {
            size_t next_cap = (size_ * 2u >= table_.size()) ? (table_.size() * 2u) : table_.size();
            if (size_ * 2u < table_.size() && table_.size() >= 512u && size_ * 8u < table_.size()) {
                next_cap = std::max<size_t>(kInitialCapacity, std::bit_ceil(std::max<size_t>(size_ * 4u, kInitialCapacity)));
            }
            rehash(next_cap);
        }
        const size_t mask = table_.size() - 1u;
        size_t pos = static_cast<size_t>(hash_id(gpu_id)) & mask;
        size_t first_tomb = table_.size();
        for (;;) {
            Slot& s = table_[pos];
            if (s.state == kEmpty) {
                Slot& dst = (first_tomb < table_.size()) ? table_[first_tomb] : s;
                if (dst.state == kTombstone) --tombstones_;
                dst = Slot{gpu_id, kOccupied, 1, 0, 0, std::array<uint64_t, kInlineCap>{key_hash, 0, 0, 0}};
                ++size_;
                return;
            }
            if (s.state == kTombstone && first_tomb == table_.size()) {
                first_tomb = pos;
            } else if (s.state == kOccupied && s.gpu_id == gpu_id) {
                for (uint8_t i = 0; i < s.small_count; ++i) {
                    if (s.small[i] == key_hash) return;
                }
                if (s.small_count < kInlineCap) {
                    s.small[s.small_count++] = key_hash;
                    return;
                }
                std::vector<uint64_t>& ov = overflow_[gpu_id];
                if (std::find(ov.begin(), ov.end(), key_hash) == ov.end()) {
                    ov.push_back(key_hash);
                    s.has_overflow = 1;
                }
                return;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void remove(uint32_t gpu_id, uint64_t key_hash) noexcept {
        if (gpu_id == 0 || size_ == 0) return;
        Slot* s = find_slot(gpu_id);
        if (s == nullptr) return;
        bool removed = false;
        for (uint8_t i = 0; i < s->small_count; ++i) {
            if (s->small[i] == key_hash) {
                s->small[i] = s->small[--s->small_count];
                removed = true;
                break;
            }
        }
        if (s->has_overflow) {
            const auto oit = overflow_.find(gpu_id);
            if (oit == overflow_.end()) {
                s->has_overflow = 0;
            } else {
                std::vector<uint64_t>& ov = oit->second;
                if (!removed) {
                    for (size_t i = 0; i < ov.size(); ++i) {
                        if (ov[i] == key_hash) { ov[i] = ov.back(); ov.pop_back(); break; }
                    }
                }
                while (s->small_count < kInlineCap && !ov.empty()) {
                    s->small[s->small_count++] = ov.back(); ov.pop_back();
                }
                if (ov.empty()) { overflow_.erase(oit); s->has_overflow = 0; }
            }
        }
        if (s->small_count == 0 && !s->has_overflow) erase_slot(*s);
    }

    // If `gpu_id` is indexed and not skipped by `should_skip`, appends all associated key hashes
    // to `out`, removes `gpu_id` from the index, and returns true.
    bool take_if(uint32_t gpu_id, bool (*should_skip)(uint32_t, void*), void* skip_user,
                 std::vector<uint64_t>* out) {
        if (gpu_id == 0 || size_ == 0) return false;
        Slot* s = find_slot(gpu_id);
        if (s == nullptr || (should_skip != nullptr && should_skip(gpu_id, skip_user))) return false;
        if (out != nullptr) {
            for (uint8_t i = 0; i < s->small_count; ++i) out->push_back(s->small[i]);
        }
        if (s->has_overflow) {
            if (const auto oit = overflow_.find(gpu_id); oit != overflow_.end()) {
                if (out != nullptr) out->insert(out->end(), oit->second.begin(), oit->second.end());
                overflow_.erase(oit);
            }
            s->has_overflow = 0;
        }
        erase_slot(*s);
        return true;
    }

private:
    static constexpr uint8_t kEmpty = 0, kOccupied = 1, kTombstone = 2;
    static constexpr size_t kInitialCapacity = 64, kMaxRetainedCapacity = 256;

    struct Slot {
        uint32_t gpu_id = 0;
        uint8_t state = kEmpty, small_count = 0, has_overflow = 0, pad = 0;
        std::array<uint64_t, kInlineCap> small{};
    };

    static uint32_t hash_id(uint32_t x) noexcept {
        x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16;
        return x;
    }

    Slot* find_slot(uint32_t gpu_id) noexcept {
        if (table_.empty()) return nullptr;
        const size_t mask = table_.size() - 1u;
        size_t pos = static_cast<size_t>(hash_id(gpu_id)) & mask;
        for (size_t probe = 0; probe < table_.size(); ++probe) {
            Slot& s = table_[pos];
            if (s.state == kEmpty) return nullptr;
            if (s.state == kOccupied && s.gpu_id == gpu_id) return &s;
            pos = (pos + 1u) & mask;
        }
        return nullptr;
    }
    const Slot* find_slot(uint32_t gpu_id) const noexcept {
        return const_cast<BindGroupGpuIdIndex*>(this)->find_slot(gpu_id);
    }

    void erase_slot(Slot& s) noexcept {
        s.gpu_id = 0; s.state = kTombstone; s.small_count = 0; s.has_overflow = 0;
        --size_; ++tombstones_;
        if (size_ == 0) clear();
    }

    void rehash(size_t new_cap) {
        new_cap = std::bit_ceil(std::max<size_t>(new_cap, kInitialCapacity));
        std::vector<Slot> next(new_cap);
        const size_t mask = new_cap - 1u;
        for (const Slot& s : table_) {
            if (s.state != kOccupied) continue;
            size_t pos = static_cast<size_t>(hash_id(s.gpu_id)) & mask;
            while (next[pos].state == kOccupied) pos = (pos + 1u) & mask;
            next[pos] = s;
        }
        table_.swap(next);
        tombstones_ = 0;
    }

    std::vector<Slot> table_;
    std::unordered_map<uint32_t, std::vector<uint64_t>> overflow_;
    size_t size_ = 0, tombstones_ = 0;
    bool seeded_ = false;
};

}  // namespace playgta6::gpu::d3d12_state
