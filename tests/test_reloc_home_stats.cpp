// Storage relocation home cache counters and soft-bound overrides (#2419): miss reasons from
// synthetic access streams, the `[reloc_homes]` window line, and a Device stream whose working set
// thrashes under a low entry bound and stays resident under a raised one.

#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/reloc_eviction_policy.h"
#include "gpu/reloc_home_stats.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace rp = playgta6::gpu::reloc_policy;
namespace rs = playgta6::gpu::reloc_home_stats;
namespace gpu = playgta6::gpu;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
namespace gw = playgta6::os::guest_window;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

uint64_t miss(const rs::Totals& t, rs::Miss m) { return t.misses[static_cast<size_t>(m)]; }
uint64_t evict(const rs::Totals& t, rs::EvictReason e) { return t.evictions[static_cast<size_t>(e)]; }

void test_miss_reasons() {
    rs::Stats s;
    CHECK(s.note_miss(0x1000, 256, false, false, 256, 1, 256) == rs::Miss::Cold);
    CHECK(s.note_hit());
    CHECK(s.note_miss(0x1000, 512, false, true, 512, 2, 768) == rs::Miss::Resized);
    s.note_evict(0x1000, 256, false, rs::EvictReason::SoftEntry);
    CHECK(s.note_miss(0x1000, 256, false, false, 256, 2, 768) == rs::Miss::Evicted);
    // The filter entry is consumed: a second miss of the key without an eviction is cold.
    CHECK(s.note_miss(0x1000, 256, false, false, 256, 3, 1024) == rs::Miss::Cold);
    // Another key (dedicated flag differs) is not the evicted one.
    s.note_evict(0x2000, 4096, true, rs::EvictReason::ColdReclaim);
    CHECK(s.note_miss(0x2000, 4096, false, false, 4096, 4, 5120) == rs::Miss::Cold);
    CHECK(s.note_miss(0x2000, 4096, true, false, 4096, 5, 9216) == rs::Miss::Idle);
    s.note_dirty_upload(256);
    s.note_dirty_upload(512);
    const rs::Totals t = s.totals();
    CHECK(t.hits == 1);
    CHECK(miss(t, rs::Miss::Cold) == 3 && miss(t, rs::Miss::Resized) == 1);
    CHECK(miss(t, rs::Miss::Evicted) == 1 && miss(t, rs::Miss::Idle) == 1);
    CHECK(t.miss_total() == 6);
    CHECK(t.miss_upload_bytes == 256 + 512 + 256 + 256 + 4096 + 4096);
    CHECK(evict(t, rs::EvictReason::SoftEntry) == 1 && evict(t, rs::EvictReason::ColdReclaim) == 1);
    CHECK(t.dirty_uploads == 2 && t.dirty_upload_bytes == 768);
    CHECK(s.live_entries() == 5 && s.live_bytes() == 9216);
    s.reset();
    CHECK(s.totals().miss_total() == 0 && s.live_entries() == 0);
}

// A synthetic LRU stream: a cache of `cap` keys cycling `keys` ranges evicts and re-misses each
// range once the working set exceeds the cap; the filter attributes every re-miss to the eviction.
void test_capacity_stream() {
    rs::Stats s;
    constexpr uint64_t kKeys = 300;
    constexpr size_t kCap = 200;
    std::map<uint64_t, uint64_t> live;  // va -> last use
    uint64_t tick = 0;
    for (int pass = 0; pass < 4; ++pass) {
        for (uint64_t k = 0; k < kKeys; ++k) {
            const uint64_t va = 0x10000 + k * 0x1000;
            ++tick;
            if (auto it = live.find(va); it != live.end()) {
                it->second = tick;
                s.note_hit();
                continue;
            }
            if (live.size() >= kCap) {
                auto lru = live.begin();
                for (auto it = live.begin(); it != live.end(); ++it) {
                    if (it->second < lru->second) lru = it;
                }
                s.note_evict(lru->first, 4096, false, rs::EvictReason::SoftEntry);
                live.erase(lru);
            }
            live.emplace(va, tick);
            s.note_miss(va, 4096, false, false, 4096, live.size(), live.size() * 4096);
        }
    }
    const rs::Totals t = s.totals();
    CHECK(miss(t, rs::Miss::Cold) == kKeys);
    CHECK(t.hits == 0);  // a cyclic stream over an LRU smaller than it never hits
    CHECK(miss(t, rs::Miss::Evicted) == 3 * kKeys);
    CHECK(evict(t, rs::EvictReason::SoftEntry) == 4 * kKeys - kCap);
}

void test_window_line() {
    rs::Stats s;
    rs::WindowReporter w(10000);
    CHECK(w.on_present(10, 1000, s, 384ull << 20, 4096).empty());  // arms
    s.note_miss(0x1000, 4096, false, false, 1u << 20, 1, 4096);
    s.note_evict(0x1000, 4096, false, rs::EvictReason::Hard);
    s.note_miss(0x1000, 4096, false, false, 1u << 20, 1, 4096);
    s.note_hit();
    s.note_dirty_upload(1u << 20);
    CHECK(w.on_present(15, 5000, s, 384ull << 20, 4096).empty());  // window still open
    const std::string line = w.on_present(20, 11000, s, 384ull << 20, 4096);
    CHECK(line.rfind("[reloc_homes] presents 10-20 (10) 10.0s: hits 1, misses 2 (0/present)", 0) == 0);
    CHECK(line.find("miss uploads 2.0 MB (0.20 MB/present)") != std::string::npos);
    CHECK(line.find("dirty uploads 1 / 1.0 MB") != std::string::npos);
    CHECK(line.find("misses by reason: cold 1 resized 0 evicted 1 idle 0") != std::string::npos);
    CHECK(line.find("evictions: soft_entries 0 soft_bytes 0 hard 1 idle 0") != std::string::npos);
    CHECK(line.find("live 1 / 4096 homes, 0.0 / 384.0 MiB") != std::string::npos);
    // The next window reports deltas only.
    const std::string next = w.on_present(30, 21000, s, 384ull << 20, 4096);
    CHECK(next.find("hits 0, misses 0") != std::string::npos);
}

void test_policy_overrides() {
    CHECK(rp::soft_max_bytes() == rp::kSoftMaxBytes && rp::soft_max_entries() == rp::kSoftMaxEntries);
    rp::set_soft_max_bytes(uint64_t{768} << 20);
    rp::set_soft_max_entries(16384);
    CHECK(rp::soft_max_bytes() == uint64_t{768} << 20 && rp::soft_max_entries() == 16384);
    CHECK(!rp::over_soft_bound(8192, uint64_t{500} << 20, 4096));  // over the defaults, under the override
    CHECK(rp::over_soft_bound(16384, 0, 256));
    CHECK(rp::over_soft_bytes(uint64_t{768} << 20, 256));
    rp::set_soft_max_bytes(uint64_t{4} << 30);
    rp::set_soft_max_entries(1u << 20);
    CHECK(rp::soft_max_bytes() == rp::kSoftMaxBytesLimit && rp::soft_max_entries() == rp::kSoftMaxEntriesLimit);
    rp::set_soft_max_bytes(1);
    rp::set_soft_max_entries(1);
    CHECK(rp::soft_max_bytes() == uint64_t{1} << 20 && rp::soft_max_entries() == 64);
    rp::set_soft_max_bytes(0);
    rp::set_soft_max_entries(0);
    CHECK(rp::soft_max_bytes() == rp::kSoftMaxBytes && rp::soft_max_entries() == rp::kSoftMaxEntries);
}

// Device::relocate_storage_buffer under a synthetic frame stream: present p binds group p % 4 of
// 4 groups of 32 ranges, so every range is idle for 3 presents (the #663 reuse guard) between uses.
// Returns the totals of the stream run with soft entry bound `max_entries`.
rs::Totals run_device_stream(size_t max_entries) {
    rs::global().reset();
    rp::set_soft_max_entries(max_entries);
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    rs::Totals out;
    {
        dg::DeviceOptions opts;
        opts.sink = [](const uint8_t*, size_t) {};
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();
        constexpr size_t kGroups = 4, kPerGroup = 32;
        constexpr uint64_t kSlot = 4096;
        const uint64_t mem = com::guest_alloc(kGroups * kPerGroup * kSlot + 2 * kSlot);
        CHECK(mem != 0);
        std::vector<uint8_t> bytes(kSlot, 0x5Au);
        for (size_t i = 0; i < kGroups * kPerGroup; ++i) {
            bytes[0] = static_cast<uint8_t>(i);
            CHECK(com::write_guest(mem + i * kSlot, bytes.data(), kSlot));
        }
        for (size_t p = 0; p < 6 * kGroups; ++p) {
            const size_t g = p % kGroups;
            for (size_t i = 0; i < kPerGroup; ++i) {
                uint32_t id = 0;
                uint64_t off = 0;
                CHECK(dev->relocate_storage_buffer(mem + (g * kPerGroup + i) * kSlot, kSlot, &id, &off, false));
            }
            dev->submit(gpu::CommandEncoder{});
            dev->on_frame_presented();
        }
        // A range bound again with a larger size (same va) misses as resized.
        uint32_t id = 0;
        uint64_t off = 0;
        CHECK(dev->relocate_storage_buffer(mem, 2 * kSlot, &id, &off, false));
        out = rs::global().totals();

        // Content change of a live home: the flush re-uploads only the changed blocks in place.
        gpu::CommandEncoder enc;
        dev->begin_submission();
        dev->flush_cpu_buffers(enc);
        dev->end_submission();
        const rs::Totals before = rs::global().totals();
        const uint8_t poke = 0xC3;
        CHECK(com::write_guest(mem + kSlot + 1000, &poke, 1));
        gpu::CommandEncoder enc2;
        dev->begin_submission();
        dev->flush_cpu_buffers(enc2);
        dev->end_submission();
        const rs::Totals after = rs::global().totals();
        out.dirty_uploads = after.dirty_uploads - before.dirty_uploads;
        out.dirty_upload_bytes = after.dirty_upload_bytes - before.dirty_upload_bytes;
        CHECK(after.miss_total() == out.miss_total());  // a content change never re-creates a home
    }
    com::set_guest_memory(nullptr);
    rp::set_soft_max_entries(0);
    return out;
}

void test_device_stream() {
    constexpr uint64_t kRanges = 128;
    const rs::Totals low = run_device_stream(64);
    // The resized bind finds range 0's home evicted here, so it is cold too.
    CHECK(miss(low, rs::Miss::Cold) + miss(low, rs::Miss::Resized) == kRanges + 1);
    CHECK(miss(low, rs::Miss::Evicted) > 0);  // capacity misses: the working set exceeds the bound
    CHECK(evict(low, rs::EvictReason::SoftEntry) > 0);
    CHECK(low.dirty_uploads == 1);
    CHECK(low.dirty_upload_bytes > 0 && low.dirty_upload_bytes < 4096);  // changed blocks, not the home

    const rs::Totals high = run_device_stream(256);
    CHECK(miss(high, rs::Miss::Cold) == kRanges);
    CHECK(miss(high, rs::Miss::Evicted) == 0);  // raised bound: the same stream stays resident
    CHECK(high.hits == 5 * kRanges);
    CHECK(miss(high, rs::Miss::Resized) == 1);
    std::fprintf(stderr, "device stream: bound 64 -> %llu evicted misses, bound 256 -> %llu\n",
                 static_cast<unsigned long long>(miss(low, rs::Miss::Evicted)),
                 static_cast<unsigned long long>(miss(high, rs::Miss::Evicted)));
}

}  // namespace

int main() {
    test_miss_reasons();
    test_capacity_stream();
    test_window_line();
    test_policy_overrides();
    test_device_stream();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("reloc_home_stats: all tests passed\n");
    return 0;
}
