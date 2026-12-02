// Unit tests for the opt-in compute read-back scratch guard (runtime/gpu/readback_scratch_guard.h):
// canaries, poison + quarantine on release, out-of-order and write-after-free detection, reuse.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "gpu/readback_scratch_guard.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_readback_scratch_guard.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace rg = playgta6::gpu::readback_guard;

struct Harness {
    uint64_t now = 1000;
    std::vector<std::string> lines;
    std::atomic<uint32_t> done{0};
    rg::Guard guard;
    explicit Harness(uint32_t quarantine_ms = 100)
        : guard(make_options(quarantine_ms), [this] { return now; },
                [this](const std::string& l) { lines.push_back(l); }) {}
    static rg::Options make_options(uint32_t q) {
        rg::Options o;
        o.quarantine_ms = q;
        o.sweep_interval_ms = 1;
        o.summary_interval_ms = 0;
        return o;
    }
    std::shared_ptr<uint8_t> scratch(size_t bytes, uint32_t seq, uint64_t* gen) {
        auto p = guard.allocate(bytes, &done, gen);
        if (p) {
            std::memset(p.get(), 0xFF, bytes);  // compute_readback::fill_sentinel
            guard.set_seq(*gen, seq);
        }
        return p;
    }
    bool logged(const char* what) const {
        for (const std::string& l : lines) {
            if (l.find(what) != std::string::npos) return true;
        }
        return false;
    }
    void tick(uint64_t ms) {
        now += ms;
        guard.sweep(true);
    }
};

void test_disabled_allocates_nothing() {
    Harness h(0);
    uint64_t gen = 0;
    CHECK(!h.guard.enabled());
    CHECK(h.guard.allocate(64, &h.done, &gen) == nullptr);
    CHECK(gen == 0);
}

void test_in_order_round_trip_and_reuse() {
    Harness h;
    uint64_t gen = 0;
    auto p = h.scratch(256, 1, &gen);
    CHECK(p != nullptr && gen != 0);
    std::memset(p.get(), 0x11, 256);  // the consumer delivers, then counts
    h.done = 1;
    h.tick(10);
    h.guard.note_completed(gen);
    p.reset();
    rg::Stats s = h.guard.stats();
    CHECK(s.delivered_in_order == 1);
    CHECK(s.out_of_order == 0 && s.undelivered == 0 && s.write_after_free == 0 && s.canary_smashes == 0);
    CHECK(s.quarantined == 1 && s.live == 0);
    h.tick(200);  // past quarantine: verified clean, pooled
    CHECK(h.guard.stats().quarantined == 0);
    uint64_t gen2 = 0;
    auto q = h.scratch(256, 2, &gen2);
    CHECK(gen2 == gen + 1);
    CHECK(h.guard.stats().pool_reuses == 1);
    h.guard.note_completed(gen2);
    q.reset();
    CHECK(!h.logged("WRITE-AFTER-FREE"));
}

// The suspect of #2419: read-back 2 completes first and bumps the counter, the gate completes
// (and frees) read-back 1, then 1's copy lands in the freed scratch.
void test_out_of_order_then_write_after_free() {
    Harness h;
    uint64_t ga = 0;
    uint64_t gb = 0;
    auto a = h.scratch(512, 1, &ga);
    auto b = h.scratch(512, 2, &gb);
    std::memset(b.get(), 0x22, 512);  // 2's data lands while the counter is 0
    h.tick(10);
    h.tick(10);
    CHECK(h.guard.stats().out_of_order == 1);
    CHECK(h.logged("OUT-OF-ORDER #1 seq=2"));
    h.done = 1;  // counted for read-back 2, but the gate takes it as read-back 1
    h.guard.note_completed(ga);
    uint8_t* stale = a.get();
    a.reset();
    CHECK(h.guard.stats().undelivered == 1);
    CHECK(h.logged("UNDELIVERED #1 seq=1"));
    std::memset(stale, 0x33, 512);  // read-back 1's late copy (into quarantine, not the heap)
    h.tick(5);
    rg::Stats s = h.guard.stats();
    CHECK(s.write_after_free == 1);
    CHECK(h.logged("WRITE-AFTER-FREE #1 seq=1"));
    CHECK(h.logged("never delivered before release"));
    CHECK(h.logged("history"));
    h.done = 2;
    h.guard.note_completed(gb);
    b.reset();
    h.tick(500);
    CHECK(h.guard.stats().write_after_free == 1);  // reported once
    if (g_failures != 0) {
        for (const std::string& l : h.lines) std::fprintf(stderr, "  %s\n", l.c_str());
    }
}

void test_write_inside_payload_caught_at_expiry() {
    Harness h;
    uint64_t gen = 0;
    auto p = h.scratch(4096, 1, &gen);
    std::memset(p.get(), 0x44, 4096);
    h.done = 1;
    h.guard.note_completed(gen);
    uint8_t* stale = p.get();
    p.reset();
    stale[2000] = 0;  // misses the quick first/last-bytes check
    h.tick(10);
    CHECK(h.guard.stats().write_after_free == 0);
    h.tick(200);
    CHECK(h.guard.stats().write_after_free == 1);
    CHECK(h.logged("seen at expiry"));
    CHECK(h.logged("first at +2000"));
}

void test_canary_and_dropped() {
    Harness h;
    uint64_t gen = 0;
    auto p = h.scratch(100, 1, &gen);  // not a multiple of 4
    p.get()[100] = 0;                  // one byte past the payload
    p.reset();                         // released without its completion (gate eviction)
    rg::Stats s = h.guard.stats();
    CHECK(s.canary_smashes == 1);
    CHECK(s.dropped == 1);
    CHECK(h.logged("CANARY #1 seq=1"));
    CHECK(h.logged("back canary"));
    CHECK(h.logged("DROPPED #1 seq=1"));
}

void test_delivery_before_count_is_not_out_of_order() {
    Harness h;
    uint64_t gen = 0;
    auto p = h.scratch(64, 1, &gen);
    std::memset(p.get(), 0x55, 64);
    h.tick(1);   // one sweep falls between the write and the count
    h.done = 1;  // counted
    h.tick(20);
    CHECK(h.guard.stats().out_of_order == 0);
    h.guard.note_completed(gen);
    p.reset();
    CHECK(h.guard.stats().delivered_in_order == 1);
}

}  // namespace

int main() {
    test_disabled_allocates_nothing();
    test_in_order_round_trip_and_reuse();
    test_out_of_order_then_write_after_free();
    test_write_inside_payload_caught_at_expiry();
    test_canary_and_dropped();
    test_delivery_before_count_is_not_out_of_order();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_readback_scratch_guard: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_readback_scratch_guard: OK\n");
    return 0;
}
