// Per-subsystem attribution of the mimalloc heap (os/host_alloc_tags.h): the tag scope, the byte-sampling
// tracker (estimates of the live bytes per tag, size classes and allocation sites), the report JSON. The
// tracker is driven with fake pointers; no allocator is involved.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "os/host_alloc_tags.h"

namespace {

int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

using namespace playgta6::os;

constexpr uint64_t KiB = 1ull << 10;
constexpr uint64_t MiB = 1ull << 20;

// Zeroed memory aligned to `align` (never freed: the tracker lives as long as the test).
void* test_alloc(size_t bytes, size_t align) {
    void* raw = std::calloc(bytes + align, 1);
    if (raw == nullptr) return nullptr;
    return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + align - 1) & ~(static_cast<uintptr_t>(align) - 1));
}

bool near(double got, double want, double tol) { return got >= want * (1.0 - tol) && got <= want * (1.0 + tol); }

void test_scope() {
    CHECK(t_host_alloc_tag == 0);
    {
        HostAllocTagScope a(HostAllocTag::ExecJournal);
        CHECK(t_host_alloc_tag == static_cast<uint8_t>(HostAllocTag::ExecJournal));
        {
            HostAllocTagScope b(HostAllocTag::Audio);
            CHECK(t_host_alloc_tag == static_cast<uint8_t>(HostAllocTag::Audio));
        }
        CHECK(t_host_alloc_tag == static_cast<uint8_t>(HostAllocTag::ExecJournal));
    }
    CHECK(t_host_alloc_tag == 0);
    CHECK(host_alloc_set_thread_tag(HostAllocTag::GuestShim) == HostAllocTag::Untagged);
    CHECK(host_alloc_set_thread_tag(HostAllocTag::Untagged) == HostAllocTag::GuestShim);
    CHECK(std::string(host_alloc_tag_name(static_cast<size_t>(HostAllocTag::DStorage))) == "dstorage");
    CHECK(std::string(host_alloc_tag_name(kHostAllocTagCount)) == "?");
}

void test_size_classes() {
    CHECK(host_alloc_size_class(1) == 0 && host_alloc_size_class(256) == 0);
    CHECK(host_alloc_size_class(257) == 1 && host_alloc_size_class(4 * KiB) == 1);
    CHECK(host_alloc_size_class(4 * KiB + 1) == 2 && host_alloc_size_class(64 * KiB) == 2);
    CHECK(host_alloc_size_class(64 * KiB + 1) == 3 && host_alloc_size_class(MiB) == 3);
    CHECK(host_alloc_size_class(MiB + 1) == 4);
}

// Big blocks are always recorded with their own size; a free takes them out again.
void test_record_and_free_exact() {
    HostAllocTracker t;
    CHECK(t.init(128 * KiB, 10, 16, &test_alloc));
    const uintptr_t frames_a[2] = {0x1000, 0x2000};
    const uintptr_t frames_b[2] = {0x3000, 0x4000};
    const uintptr_t p1 = 0x10000000, p2 = 0x20000000, p3 = 0x30000000;
    t.record(reinterpret_cast<void*>(p1), 8 * MiB, HostAllocTag::ExecShader, frames_a, 2);
    t.record(reinterpret_cast<void*>(p2), 4 * MiB, HostAllocTag::ExecShader, frames_a, 2);
    t.record(reinterpret_cast<void*>(p3), 2 * MiB, HostAllocTag::GuestShadow, frames_b, 2);
    const size_t shader = static_cast<size_t>(HostAllocTag::ExecShader), shadow = static_cast<size_t>(HostAllocTag::GuestShadow);
    CHECK(t.tag_totals(shader).live == static_cast<int64_t>(12 * MiB));
    CHECK(t.tag_totals(shadow).live == static_cast<int64_t>(2 * MiB));
    CHECK(t.tag_totals(shader).by_size[4] == 12 * MiB);
    CHECK(t.tag_totals(shader).samples == 2);
    CHECK(t.total_live() == 14 * MiB);
    CHECK(t.total_peak() == 14 * MiB);

    const std::vector<HostAllocSite> top = t.top_sites(8);
    CHECK(top.size() == 2);
    CHECK(top[0].live == static_cast<int64_t>(12 * MiB) && top[0].tag == shader && top[0].frames == 2 && top[0].addr[1] == 0x2000);
    CHECK(top[1].live == static_cast<int64_t>(2 * MiB) && top[1].tag == shadow);

    t.on_free(reinterpret_cast<void*>(p1));
    CHECK(t.tag_totals(shader).live == static_cast<int64_t>(4 * MiB));
    CHECK(t.tag_totals(shader).samples == 1);
    CHECK(t.total_live() == 6 * MiB);
    CHECK(t.total_peak() == 14 * MiB);              // the peak stays
    CHECK(t.tag_totals(shader).peak == 12 * MiB);
    t.on_free(reinterpret_cast<void*>(p1));         // a second free of the same address: nothing left
    t.on_free(reinterpret_cast<void*>(0x70000000)); // never recorded
    t.on_free(nullptr);
    CHECK(t.total_live() == 6 * MiB);
    t.on_free(reinterpret_cast<void*>(p2));
    t.on_free(reinterpret_cast<void*>(p3));
    CHECK(t.total_live() == 0 && t.tag_totals(shader).live == 0 && t.tag_totals(shadow).live == 0);
    CHECK(t.top_sites(8).empty());
}

// A small block stands for about `interval` bytes: s / (1 - e^(-s/interval)).
void test_weight_of_small_blocks() {
    HostAllocTracker t;
    CHECK(t.init(128 * KiB, 8, 14, &test_alloc));
    t.record(reinterpret_cast<void*>(0x1000), 64, HostAllocTag::Untagged, nullptr, 0);
    const double w = static_cast<double>(t.total_live());
    CHECK(near(w, 128.0 * 1024.0, 0.02));
    t.record(reinterpret_cast<void*>(0x2000), 128 * KiB, HostAllocTag::Untagged, nullptr, 0);
    // a block as big as the interval: s / (1 - 1/e) = 1.58 s
    CHECK(near(static_cast<double>(t.total_live()) - w, 128.0 * 1024.0 * 1.582, 0.02));
}

// The estimator: many small blocks and some big ones, tracked through the countdown like the allocator
// hooks do, and freed again.
void test_sampling_estimates() {
    HostAllocTracker t;
    CHECK(t.init(128 * KiB, 16, 20, &test_alloc));
    host_alloc_seed_thread(0x1234567);
    struct Block {
        uintptr_t p;
        uint64_t n;
    };
    std::vector<Block> live;
    uint64_t want_small = 0, want_big = 0;
    uintptr_t next = 0x100000;
    uint64_t rng = 99;
    auto rnd = [&] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    const uintptr_t site_small[1] = {0xAAA0}, site_big[1] = {0xBBB0};
    for (int i = 0; i < 400000; ++i) {  // ~100 MiB of 16 B .. 512 B blocks
        const uint64_t n = 16 + rnd() % 497;
        const uintptr_t p = next;
        next += (n + 15) & ~uint64_t{15};
        if (host_alloc_should_sample(n, t.interval())) t.record(reinterpret_cast<void*>(p), n, HostAllocTag::ExecDispatch, site_small, 1);
        live.push_back({p, n});
        want_small += n;
    }
    for (int i = 0; i < 300; ++i) {  // 300 blocks of 1 MiB
        const uintptr_t p = next;
        next += MiB;
        if (host_alloc_should_sample(MiB, t.interval())) t.record(reinterpret_cast<void*>(p), MiB, HostAllocTag::ExecPipeline, site_big, 1);
        live.push_back({p, MiB});
        want_big += MiB;
    }
    const HostAllocTagTotals small = t.tag_totals(static_cast<size_t>(HostAllocTag::ExecDispatch));
    const HostAllocTagTotals big = t.tag_totals(static_cast<size_t>(HostAllocTag::ExecPipeline));
    CHECK(near(static_cast<double>(small.live), static_cast<double>(want_small), 0.20));
    CHECK(near(static_cast<double>(big.live), static_cast<double>(want_big), 0.01));  // above the interval: (nearly) every one
    CHECK(small.by_size[0] + small.by_size[1] == static_cast<uint64_t>(small.live));  // 16..512 B: the two smallest classes
    CHECK(big.by_size[3] == static_cast<uint64_t>(big.live));
    CHECK(t.total_live() == static_cast<uint64_t>(small.live + big.live));
    CHECK(t.dropped() == 0);
    const std::vector<HostAllocSite> top = t.top_sites(2);
    CHECK(top.size() == 2 && top[0].addr[0] == 0xBBB0 && top[1].addr[0] == 0xAAA0);

    for (const Block& b : live) t.on_free(reinterpret_cast<void*>(b.p));
    CHECK(t.total_live() == 0);
    CHECK(t.tag_totals(static_cast<size_t>(HostAllocTag::ExecDispatch)).samples == 0);
    CHECK(t.total_peak() >= want_big);
}

// The sampling gap is `interval` bytes on average, whatever the block sizes.
void test_countdown_rate() {
    host_alloc_seed_thread(42);
    const uint64_t interval = 128 * KiB;
    uint64_t hits = 0;
    const uint64_t total = 1ull << 30;
    for (uint64_t done = 0; done < total; done += 64) hits += host_alloc_should_sample(64, interval) ? 1 : 0;
    CHECK(near(static_cast<double>(hits), static_cast<double>(total / interval), 0.15));
    host_alloc_seed_thread(43);
    hits = 0;
    for (uint64_t done = 0; done < total; done += 4 * MiB) hits += host_alloc_should_sample(4 * MiB, interval) ? 1 : 0;
    CHECK(hits == total / (4 * MiB));  // bigger than the interval: always
}

void test_full_bucket_drops() {
    HostAllocTracker t;
    CHECK(t.init(128 * KiB, 0, 6, &test_alloc));  // one bucket: 4 entries
    for (uintptr_t i = 1; i <= 6; ++i) t.record(reinterpret_cast<void*>(i * 0x10000), 2 * MiB, HostAllocTag::Audio, nullptr, 0);
    CHECK(t.recorded() == 4);
    CHECK(t.dropped() == 2 && t.dropped_bytes() == 4 * MiB);
    CHECK(t.total_live() == 8 * MiB);
    for (uintptr_t i = 1; i <= 6; ++i) t.on_free(reinterpret_cast<void*>(i * 0x10000));
    CHECK(t.total_live() == 0);
    t.record(reinterpret_cast<void*>(0x10000), 2 * MiB, HostAllocTag::Audio, nullptr, 0);  // the freed slot is reusable
    CHECK(t.total_live() == 2 * MiB);
}

void test_site_table_overflow() {
    HostAllocTracker t;
    CHECK(t.init(128 * KiB, 12, 16, &test_alloc));
    for (uintptr_t i = 0; i < HostAllocTracker::kSites + 50; ++i) {
        const uintptr_t f[1] = {0x400000 + i * 16};
        t.record(reinterpret_cast<void*>(0x1000000 + i * 0x10000), 2 * MiB, HostAllocTag::FileCache, f, 1);
    }
    CHECK(t.total_live() == (HostAllocTracker::kSites + 50) * 2 * MiB);  // every block is counted
    const std::vector<HostAllocSite> top = t.top_sites(HostAllocTracker::kSites + 100);
    int64_t sum = 0;
    for (const HostAllocSite& s : top) sum += s.live;
    CHECK(static_cast<uint64_t>(sum) == t.total_live());  // the ones past the table fell into the overflow site
    CHECK(top.size() == HostAllocTracker::kSites);
}

std::string describe_fake(uintptr_t a) { return "mod.exe+0x" + std::to_string(a); }

void test_json() {
    HostAllocTracker t;
    CHECK(t.init(64 * KiB, 10, 16, &test_alloc));
    const uintptr_t f[2] = {16, 32};
    t.record(reinterpret_cast<void*>(0x5000000), 3 * MiB, HostAllocTag::ExecJournal, f, 2);
    const std::string j = host_alloc_tags_json(t, 10 * MiB, &describe_fake);
    CHECK(j.front() == '{' && j.back() == '}');
    CHECK(j.find("\"sample_interval\": 65536") != std::string::npos);
    CHECK(j.find("\"live_total\": 3145728") != std::string::npos);
    CHECK(j.find("\"mimalloc_committed\": 10485760") != std::string::npos);
    CHECK(j.find("\"retained_estimate\": 7340032") != std::string::npos);
    CHECK(j.find("\"exec_journal\": {\"live\": 3145728, \"peak\": 3145728, \"samples\": 1") != std::string::npos);
    CHECK(j.find("\"gt1m\": 3145728") != std::string::npos);
    CHECK(j.find("\"untagged\": {\"live\": 0") != std::string::npos);
    CHECK(j.find("\"top_sites\": [{\"tag\": \"exec_journal\", \"live\": 3145728, \"frames\": [\"mod.exe+0x16\", \"mod.exe+0x32\"]}]") != std::string::npos);
    const std::string unknown = host_alloc_tags_json(t, 0, nullptr);
    CHECK(unknown.find("mimalloc_committed") == std::string::npos);
    CHECK(unknown.find("\"0x10\"") != std::string::npos);
    const std::string over = host_alloc_tags_json(t, MiB, nullptr);  // committed below the live estimate: no negative
    CHECK(over.find("\"retained_estimate\": 0") != std::string::npos);
}

}  // namespace

int main() {
    test_scope();
    test_size_classes();
    test_record_and_free_exact();
    test_weight_of_small_blocks();
    test_sampling_estimates();
    test_countdown_rate();
    test_full_bucket_drops();
    test_site_table_overflow();
    test_json();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("test_host_alloc_tags: ok");
    return 0;
}
