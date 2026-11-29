// JournalCopier / JournalBytes (gpu/native_exec/journal_copier.h): the device-loss journal's byte copies on a
// worker thread give the same bytes as inline copies (order, page growth, releases), and sync() makes them
// final so the batch the sources point into can go. No GPU, no Dawn.
#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <vector>

#include "gpu/native_exec/journal_copier.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_journal_copier.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu::native_exec;

constexpr size_t kPage = 64u << 10;

// The executor's page write (journal_record): grow the page to the write's end, zero the gap before it, copy.
void page_write(JournalBytes& pg, size_t at, const uint8_t* src, size_t n, JournalCopier& c) {
    if (pg.size() < at + n) {
        const size_t old = pg.size();
        pg.grow(at + n, kPage, c);
        if (at > old) c.zero(pg.data() + old, at - old);
    }
    c.copy(pg.data() + at, src, n);
}

// Random writes (growing pages, overwriting each other within a batch) and page drops, batch after batch,
// each batch's sources freed after its sync. Returns the final pages.
std::map<uint32_t, std::vector<uint8_t>> run(JournalCopier& c, uint32_t seed) {
    std::mt19937 rng(seed);
    std::map<uint32_t, JournalBytes> pages;
    for (int batch = 0; batch < 40; ++batch) {
        std::vector<std::vector<uint8_t>> sources;  // the batch: valid until the sync below
        for (int w = 0; w < 200; ++w) {
            const uint32_t pi = rng() % 8;
            if (rng() % 23 == 0) {  // the resource is destroyed / its content dropped
                if (auto it = pages.find(pi); it != pages.end()) {
                    it->second.release(c);
                    pages.erase(it);
                }
                continue;
            }
            const size_t at = rng() % kPage;
            const size_t n = 1 + rng() % std::min<size_t>(kPage - at, rng() % 2 ? 64 : 20000);
            sources.emplace_back(n);
            for (uint8_t& b : sources.back()) b = static_cast<uint8_t>(rng());
            page_write(pages[pi], at, sources.back().data(), n, c);
        }
        c.sync();
        for (auto& src : sources) std::fill(src.begin(), src.end(), uint8_t{0xEE});  // the batch is reused
    }
    std::map<uint32_t, std::vector<uint8_t>> out;
    for (auto& [pi, pg] : pages) out[pi].assign(pg.data(), pg.data() + pg.size());
    return out;
}

void test_threaded_matches_inline() {
    for (uint32_t seed : {1u, 2u, 3u}) {
        JournalCopier inline_copier(false);
        const auto want = run(inline_copier, seed);
        CHECK(inline_copier.offloaded_bytes() == 0);
        for (size_t threshold : {size_t{0}, JournalCopier::kDefaultInlineBytes, size_t{1} << 30}) {
            JournalCopier c(true, threshold);
            const auto got = run(c, seed);
            CHECK(got == want);
            CHECK(c.idle());
            if (threshold == 0) CHECK(c.offloaded_bytes() > 0);
        }
    }
}

// A later write to the same bytes wins, as inline; the gap before a write past the end reads zero.
void test_order_and_gap() {
    JournalCopier c(true, 0);  // everything through the worker
    std::vector<uint8_t> a(1000, 0xAA), b(500, 0xBB);
    JournalBytes pg;
    page_write(pg, 100, a.data(), a.size(), c);
    page_write(pg, 300, b.data(), b.size(), c);
    page_write(pg, 2000, b.data(), 10, c);  // grows past 1100: [1100, 2000) is zero
    c.sync();
    CHECK(pg.size() == 2010);
    CHECK(pg.data()[100] == 0xAA && pg.data()[299] == 0xAA && pg.data()[300] == 0xBB && pg.data()[799] == 0xBB);
    CHECK(pg.data()[800] == 0xAA && pg.data()[1099] == 0xAA);
    bool gap_zero = true;
    for (size_t i = 1100; i < 2000; ++i) gap_zero = gap_zero && pg.data()[i] == 0;
    CHECK(gap_zero);
    CHECK(pg.data()[2009] == 0xBB);
}

// sync() makes the copies final: the source can be overwritten right after.
void test_sync_releases_sources() {
    JournalCopier c(true, 0);
    std::vector<uint8_t> src(8u << 20, 0x5A);
    JournalBytes dst;
    dst.allocate(src.size());
    c.copy(dst.data(), src.data(), src.size());
    c.sync();
    std::fill(src.begin(), src.end(), uint8_t{0});
    bool same = true;
    for (size_t i = 0; i < dst.size(); i += 4096) same = same && dst.data()[i] == 0x5A;
    CHECK(same && c.idle() && c.sync_waits() <= 1);
}

// A block released while a copy into it is pending is freed after that copy, and a grown block's old
// bytes are copied before the old block goes; destruction drains the queue.
void test_release_after_pending_jobs() {
    std::vector<uint8_t> src(4u << 20, 0x11);
    JournalBytes kept;
    {
        JournalCopier c(true, 0);
        JournalBytes doomed;
        doomed.allocate(src.size());
        c.copy(doomed.data(), src.data(), src.size());
        doomed.release(c);  // queued behind the copy
        CHECK(doomed.data() == nullptr && doomed.size() == 0);
        page_write(kept, 0, src.data(), 1000, c);
        page_write(kept, 1000, src.data(), 60000, c);  // grows: the first 1000 bytes move to a new block by a job
        c.sync();
        CHECK(kept.size() == 61000 && kept.data()[0] == 0x11 && kept.data()[999] == 0x11 && kept.data()[60999] == 0x11);
        page_write(kept, 61000, src.data(), 4000, c);
    }  // the destructor finishes the last write before the thread ends
    CHECK(kept.size() == 65000 && kept.data()[64999] == 0x11);
}
}  // namespace

int main() {
    test_threaded_matches_inline();
    test_order_and_gap();
    test_sync_releases_sources();
    test_release_after_pending_jobs();
    if (g_failures) {
        std::fprintf(stderr, "test_journal_copier: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_journal_copier: ok\n");
    return 0;
}
