// Upload classification (#2419, gpu/upload_class_stats.h): texture pass reasons, size / age buckets,
// relocation-miss kinds through the evicted-key memo, and the per-window log line.
#include <cstdint>
#include <cstdio>
#include <string>

#include "gpu/address_thrash_guard.h"
#include "gpu/upload_class_stats.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6::gpu;
using upload_class::TexReason;

void test_buckets() {
    CHECK(upload_class::size_bucket(0) == 0);
    CHECK(upload_class::size_bucket((16u << 10) - 1) == 0);
    CHECK(upload_class::size_bucket(16u << 10) == 1);
    CHECK(upload_class::size_bucket(64u << 10) == 2);
    CHECK(upload_class::size_bucket(1u << 20) == 4);
    CHECK(upload_class::size_bucket(64u << 20) == 5);
    CHECK(upload_class::age_bucket(0) == 0);
    CHECK(upload_class::age_bucket(2) == 0);
    CHECK(upload_class::age_bucket(3) == 1);
    CHECK(upload_class::age_bucket(128) == 3);
    CHECK(upload_class::age_bucket(129) == 4);
}

void test_texture_reasons() {
    upload_class::reset_for_test();
    upload_class::note_texture(TexReason::Initial, 1000);
    upload_class::note_texture(TexReason::AfterEvict, 4000, /*same_content=*/true, /*age=*/5);
    upload_class::note_texture(TexReason::AfterEvict, 2000, /*same_content=*/false, /*age=*/500);
    upload_class::note_texture(TexReason::Changed, 3u << 20);
    const upload_class::Totals t = upload_class::snapshot();
    CHECK(t.tex_passes[static_cast<size_t>(TexReason::Initial)] == 1);
    CHECK(t.tex_bytes[static_cast<size_t>(TexReason::AfterEvict)] == 6000);
    CHECK(t.evict_same_bytes == 4000);
    CHECK(t.evict_age_passes[1] == 1 && t.evict_age_passes[4] == 1);
    CHECK(t.tex_size_passes[0] == 3 && t.tex_size_passes[4] == 1);
    CHECK(t.tex_size_bytes[4] == (3u << 20));
}

void test_relocation_memo() {
    upload_class::reset_for_test();
    upload_class::EvictedKeyMemo memo;
    memo.note_evicted(42, /*content_hash=*/0xabc, /*present=*/10);
    upload_class::EvictedKeyMemo::Entry e{};
    CHECK(!memo.take(7, &e));
    CHECK(memo.take(42, &e) && e.hash == 0xabc && e.present == 10);
    CHECK(!memo.take(42, &e));  // taken once
    upload_class::note_relocation_miss(256, false, false, 0);
    upload_class::note_relocation_miss(512, true, true, 3);
    const upload_class::Totals t = upload_class::snapshot();
    CHECK(t.reloc_new == 1 && t.reloc_new_bytes == 256);
    CHECK(t.reloc_evicted == 1 && t.reloc_evicted_bytes == 512 && t.reloc_same_bytes == 512);
    CHECK(t.reloc_age[1] == 1);
}

void test_window_line() {
    upload_class::reset_for_test();
    const upload_class::Totals before = upload_class::snapshot();
    CHECK(upload_class::window_line(before, before, 10).empty());
    upload_class::note_texture(TexReason::AfterEvict, 2'000'000, true, 1);
    const std::string line = upload_class::window_line(upload_class::snapshot(), before, 10);
    CHECK(line.rfind("[upload_class] presents=10 tex_mb_per_present=0.20", 0) == 0);
    CHECK(line.find("after_evict=1/2.0MB") != std::string::npos);
    CHECK(line.find("evict_same=2.0MB") != std::string::npos);
}

void test_address_thrash_guard() {
    AddressThrashGuard g;
    constexpr uint64_t kQuick = 1, kSlow = 2, kNever = 3;
    CHECK(!g.on_miss(kNever, 5).recreate);  // first create: not a re-create, not hot
    CHECK(!g.is_hot(kNever, 5));
    g.note_evicted(kQuick, 10);
    g.note_evicted(kSlow, 10);
    const AddressThrashGuard::MissResult quick = g.on_miss(kQuick, 10 + AddressThrashGuard::kThrashPresents);
    CHECK(quick.recreate && quick.age == AddressThrashGuard::kThrashPresents);
    const AddressThrashGuard::MissResult slow = g.on_miss(kSlow, 11 + AddressThrashGuard::kThrashPresents);
    CHECK(slow.recreate && slow.age == AddressThrashGuard::kThrashPresents + 1);
    const uint64_t hot_at = 10 + AddressThrashGuard::kThrashPresents;
    CHECK(g.is_hot(kQuick, hot_at));
    CHECK(g.is_hot(kQuick, hot_at + AddressThrashGuard::kHotPresents));
    CHECK(!g.is_hot(kQuick, hot_at + AddressThrashGuard::kHotPresents + 1));  // cools down: evictable again
    CHECK(!g.is_hot(kSlow, hot_at));
    CHECK(!g.on_miss(kQuick, hot_at + 1).recreate);  // the eviction was consumed by the first re-create
    CHECK(g.hot_count() == 1);
}

void test_address_counters_in_line() {
    upload_class::reset_for_test();
    const upload_class::Totals before = upload_class::snapshot();
    upload_class::note_address_evictions(true, 64);
    upload_class::note_address_evictions(false, 3);
    upload_class::note_address_kept(5);
    upload_class::note_address_recreate(1);
    upload_class::note_address_recreate(40);
    upload_class::note_texture(TexReason::Initial, 100);
    const std::string line = upload_class::window_line(upload_class::snapshot(), before, 1);
    CHECK(line.find(" addr_evict cap=64 vram=3 kept=5 recreate_age=1/0/0/1/0") != std::string::npos);
}

}  // namespace

int main() {
    test_buckets();
    test_texture_reasons();
    test_relocation_memo();
    test_window_line();
    test_address_thrash_guard();
    test_address_counters_in_line();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::puts("upload_class_stats tests passed");
    return 0;
}
