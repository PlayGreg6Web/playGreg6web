// Host allocation sizes and re-materialization counters of the texture budget (gpu/texture_budget.h, #2419).

#include <cstdint>
#include <cstdio>

#include "gpu/texture_budget.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_texture_budget_alloc.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using playgta6::gpu::host_alloc_bytes;
using playgta6::gpu::kHostTextureAllocAlignment;
using playgta6::gpu::TextureBudget;
using playgta6::gpu::TextureBudgetStats;

constexpr uint64_t kKiB = 1024;
constexpr uint64_t kMiB = 1024 * kKiB;

void test_host_alloc_bytes() {
    static_assert(host_alloc_bytes(1) == 64 * kKiB);
    CHECK(kHostTextureAllocAlignment == 64 * kKiB);
    CHECK(host_alloc_bytes(0) == 0);
    CHECK(host_alloc_bytes(1) == 64 * kKiB);
    CHECK(host_alloc_bytes(64 * kKiB) == 64 * kKiB);
    CHECK(host_alloc_bytes(64 * kKiB + 1) == 128 * kKiB);
    // A 256x256 BC1 chain (43,688 bytes) commits a whole 64 KiB block.
    CHECK(host_alloc_bytes(43688) == 64 * kKiB);
    CHECK(host_alloc_bytes(4 * kMiB) == 4 * kMiB);
    CHECK(host_alloc_bytes(4 * kMiB + 4 * kKiB) == 4 * kMiB + 64 * kKiB);
    CHECK(host_alloc_bytes(UINT64_MAX) == UINT64_MAX);
    CHECK(host_alloc_bytes(UINT64_MAX - kHostTextureAllocAlignment) == UINT64_MAX - (kHostTextureAllocAlignment - 1u));
    // Rounding up to a multiple of 64 KiB never crosses a 64 KiB-multiple threshold (pool / evictable cutoffs).
    for (uint64_t b = 1; b < 256 * kKiB; b += 997) {
        CHECK((host_alloc_bytes(b) <= 64 * kKiB) == (b <= 64 * kKiB));
        CHECK(host_alloc_bytes(b) - b < kHostTextureAllocAlignment);
    }
}

// Evict-to-pending then set_texture_resident: one re-materialization with the texture's bytes.
void test_rematerialized_on_resident() {
    TextureBudget tb;
    tb.set_budget_bytes(64 * kMiB);
    tb.register_texture(7, 2 * kMiB, 1);
    tb.note_created(2 * kMiB);
    tb.set_texture_resident(7);  // already resident: nothing re-materialized
    CHECK(tb.stats().lru_rematerialized == 0);

    CHECK(tb.note_lru_evicted_to_pending(7));
    TextureBudgetStats s = tb.stats();
    CHECK(s.lru_evictions == 1);
    CHECK(s.lru_bytes_reclaimed == 2 * kMiB);
    CHECK(s.pending_bytes == 2 * kMiB);
    CHECK(s.lru_rematerialized == 0);

    tb.set_texture_resident(7);
    s = tb.stats();
    CHECK(s.lru_rematerialized == 1);
    CHECK(s.lru_rematerialized_bytes == 2 * kMiB);
    CHECK(s.pending_bytes == 0);

    tb.set_texture_resident(7);  // a second resident notice does not count twice
    CHECK(tb.stats().lru_rematerialized == 1);

    CHECK(tb.note_lru_evicted_to_pending(7));
    tb.set_texture_resident(7);
    s = tb.stats();
    CHECK(s.lru_evictions == 2);
    CHECK(s.lru_rematerialized == 2);
    CHECK(s.lru_rematerialized_bytes == 4 * kMiB);

    tb.reset();
    s = tb.stats();
    CHECK(s.lru_rematerialized == 0);
    CHECK(s.lru_rematerialized_bytes == 0);
}

// A texture created deferred (never on the host yet) is not a re-materialization when it lands.
void test_first_materialization_not_counted() {
    TextureBudget tb;
    tb.set_budget_bytes(64 * kMiB);
    tb.register_texture(9, kMiB, 1, false, true, /*resident=*/false);
    tb.note_created(kMiB);
    tb.set_texture_resident(9);
    CHECK(tb.stats().lru_rematerialized == 0);
}

// Re-registering an evicted texture as resident counts; re-registering it pending keeps the mark.
void test_rematerialized_on_reregister() {
    TextureBudget tb;
    tb.set_budget_bytes(64 * kMiB);
    tb.register_texture(3, kMiB, 1);
    tb.note_created(kMiB);
    CHECK(tb.note_lru_evicted_to_pending(3));
    tb.register_texture(3, kMiB, 2, false, true, /*resident=*/false);
    CHECK(tb.stats().lru_rematerialized == 0);
    tb.register_texture(3, 2 * kMiB, 3, false, true, /*resident=*/true);
    TextureBudgetStats s = tb.stats();
    CHECK(s.lru_rematerialized == 1);
    CHECK(s.lru_rematerialized_bytes == 2 * kMiB);

    // A recycled LRU node does not inherit the evicted mark.
    CHECK(tb.note_lru_evicted_to_pending(3));
    tb.unregister_texture(3);
    tb.register_texture(4, kMiB, 4, false, true, /*resident=*/false);
    tb.set_texture_resident(4);
    CHECK(tb.stats().lru_rematerialized == 1);
}

}  // namespace

int main() {
    test_host_alloc_bytes();
    test_rematerialized_on_resident();
    test_first_materialization_not_counted();
    test_rematerialized_on_reregister();
    if (g_failures == 0) {
        std::printf("test_texture_budget_alloc: all checks passed\n");
        return 0;
    }
    return 1;
}
