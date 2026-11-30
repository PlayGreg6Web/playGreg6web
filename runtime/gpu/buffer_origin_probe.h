#pragma once

// Temporary measurement (PR #2585 follow-up, PG6_BG_SHAPE_PROBE=1): where do the buffers a bind group binds come
// from? The guest side notes each buffer id it creates (kind, guest/fake GPU VA, size, the placed heap it is a
// slice of); the native executor's bind group shape probe looks the ids up. Same process under --live-executor.
// Nothing is recorded unless the probe is switched on.

#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace playgta6::gpu {

enum class BufOrigin : uint8_t {
    Untagged = 0,
    ResPlaced,         // committed-in-heap resource: a slice [heap_offset, +size) of a placed heap
    ResReserved,       // reserved (tiled) resource, fake GPU VA
    ResAtAddress,      // resource created at a caller address
    ResCommittedCpu,   // committed upload/readback-style resource: its own guest allocation
    ResCommittedGpu,   // committed default-heap resource: fake GPU VA
    RelocCbv,          // constant buffer relocation chunk (many relocated CBVs in one buffer)
    RelocStorage,      // storage / SRV relocation home (chunk or dedicated)
    IaReloc,           // vertex / index relocation
    Bridge,            // state bridge helper (ring, rt arena, mesh output, indirect ring)
    kCount
};

inline const char* buf_origin_name(BufOrigin k) {
    static const char* const n[] = {"untagged", "res_placed", "res_reserved", "res_at_address", "res_committed_cpu",
                                    "res_committed_gpu", "reloc_cbv", "reloc_storage", "ia_reloc", "bridge"};
    return static_cast<size_t>(k) < sizeof(n) / sizeof(n[0]) ? n[static_cast<size_t>(k)] : "?";
}

struct BufOriginRec {
    BufOrigin kind = BufOrigin::Untagged;
    uint64_t va = 0, size = 0;
    uint64_t heap_base = 0;    // placed: the heap's base
    uint64_t heap_offset = 0;  // placed: offset in the heap
};

class BufferOriginRegistry {
public:
    static bool enabled() {
        static const bool on = [] {
            const char* v = std::getenv("PG6_BG_SHAPE_PROBE");
            return v && *v && *v != '0';
        }();
        return on;
    }
    static void note(uint32_t id, const BufOriginRec& r) {
        if (!enabled()) return;
        BufferOriginRegistry& s = get();
        std::lock_guard lk(s.m_);
        s.recs_[id] = r;
        ++s.gen_;
    }
    static void note(uint32_t id, BufOrigin k, uint64_t va = 0, uint64_t size = 0) {
        BufOriginRec r;
        r.kind = k, r.va = va, r.size = size;
        note(id, r);
    }
    static void forget(uint32_t id) {
        if (!enabled()) return;
        BufferOriginRegistry& s = get();
        std::lock_guard lk(s.m_);
        if (s.recs_.erase(id)) ++s.gen_;
    }
    static bool lookup(uint32_t id, BufOriginRec& out) {
        BufferOriginRegistry& s = get();
        std::lock_guard lk(s.m_);
        auto it = s.recs_.find(id);
        if (it == s.recs_.end()) return false;
        out = it->second;
        return true;
    }
    // A snapshot of every record (frame boundaries: the region index is rebuilt from it).
    template <class F>
    static void for_each(F&& f) {
        BufferOriginRegistry& s = get();
        std::lock_guard lk(s.m_);
        for (const auto& kv : s.recs_) f(kv.first, kv.second);
    }
    static uint64_t generation() {
        BufferOriginRegistry& s = get();
        std::lock_guard lk(s.m_);
        return s.gen_;
    }

private:
    static BufferOriginRegistry& get() {
        static BufferOriginRegistry inst;
        return inst;
    }
    std::mutex m_;
    std::unordered_map<uint32_t, BufOriginRec> recs_;
    uint64_t gen_ = 0;
};

}  // namespace playgta6::gpu
