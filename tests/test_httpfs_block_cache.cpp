#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "os/httpfs_block_cache.h"
#include "os/httpfs_mailbox.h"
#include "os/io_timeline.h"
#include "os/win32_kernel.h"

namespace {

std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_httpfs_block_cache.cpp:%d]: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

uint8_t pattern_byte(uint32_t seed, uint64_t offset) {
    const uint64_t mixed = (static_cast<uint64_t>(seed) * 0x9E3779B97F4A7C15ull) ^
                           (offset * 0xBF58476D1CE4E5B9ull);
    return static_cast<uint8_t>((mixed >> 56) ^ (mixed & 0xFFu));
}

playgta6::os::HttpfsBlockCacheConfig make_enabled_config(
    size_t total_bytes = playgta6::os::kHttpfsBlockCacheDefaultTotalBytes,
    size_t block_bytes = playgta6::os::kHttpfsBlockCacheDefaultBlockBytes,
    size_t num_shards = playgta6::os::kHttpfsBlockCacheDefaultShards) {
    playgta6::os::HttpfsBlockCacheConfig cfg;
    cfg.enabled = true;
    cfg.total_bytes = total_bytes;
    cfg.block_bytes = block_bytes;
    cfg.num_shards = num_shards;
    return cfg;
}

// ---------------------------------------------------------------------------
// 1. Default geometry (32 MiB = 256 x 128 KiB across 16 shards) & exact LRU
// ---------------------------------------------------------------------------

void test_geometry_and_lru_eviction() {
    using namespace playgta6::os;

    // Default 32 MiB geometry.
    {
        HttpfsBlockCache cache(make_enabled_config());
        CHECK(cache.enabled());
        CHECK(cache.num_shards() == 16u);
        CHECK(cache.block_bytes() == 128u * 1024u);
        CHECK(cache.capacity_blocks() == 256u);
        CHECK(cache.capacity_bytes() == 32u * 1024u * 1024u);
        CHECK(cache.live_blocks() == 0u);
    }

    // Single-shard 4-block cache verifies exact LRU eviction and zero-alloc slot reuse.
    {
        constexpr size_t kBlock = 4096u;
        HttpfsBlockCache cache(make_enabled_config(4u * kBlock, kBlock, 1u));
        CHECK(cache.enabled());
        CHECK(cache.num_shards() == 1u);
        CHECK(cache.capacity_blocks() == 4u);

        cache.register_handle(1u, /*immutable=*/true);
        const HttpfsHandleReadContext ctx = cache.begin_read(1u, 0u, kBlock);
        CHECK(ctx.immutable);

        std::vector<uint8_t> blk(kBlock);
        auto fill_blk = [&](uint64_t b) {
            for (size_t i = 0; i < kBlock; ++i) {
                blk[i] = pattern_byte(1u, b * kBlock + i);
            }
            CHECK(cache.insert_block(1u, b, blk.data(), kBlock, false, ctx.generation));
        };

        fill_blk(0u);
        fill_blk(1u);
        fill_blk(2u);
        fill_blk(3u);
        CHECK(cache.live_blocks() == 4u);
        CHECK(cache.stats().evictions == 0u);

        // Touch block 0 so block 1 becomes the LRU victim.
        std::vector<uint8_t> out(kBlock, 0);
        size_t copied = 0;
        bool eof = false;
        CHECK(cache.lookup_copy(1u, 0u, 0u, out.data(), kBlock, &copied, &eof));
        CHECK(copied == kBlock && !eof);
        CHECK(out[0] == pattern_byte(1u, 0u) && out[kBlock - 1u] == pattern_byte(1u, kBlock - 1u));

        // Insert block 4 -> must evict block 1, keeping 0, 2, 3, 4.
        fill_blk(4u);
        CHECK(cache.live_blocks() == 4u);
        CHECK(cache.stats().evictions == 1u);
        CHECK(cache.contains(1u, 0u));
        CHECK(!cache.contains(1u, 1u));
        CHECK(cache.contains(1u, 2u));
        CHECK(cache.contains(1u, 3u));
        CHECK(cache.contains(1u, 4u));

        // Invalidating handle 1 drops all 4 blocks and increments invalidations counter.
        const size_t dropped = cache.invalidate_handle(1u);
        CHECK(dropped == 4u);
        CHECK(cache.live_blocks() == 0u);
        CHECK(cache.stats().invalidations == 4u);

        // Stale generation insert after invalidation is rejected cleanly (ABA safety).
        CHECK(!cache.insert_block(1u, 0u, blk.data(), kBlock, false, ctx.generation));
        CHECK(cache.live_blocks() == 0u);
    }

    // Tiny total_bytes clamps effective shards so memory budget is strictly respected.
    {
        HttpfsBlockCache cache(make_enabled_config(4u * 128u * 1024u, 128u * 1024u, 16u));
        CHECK(cache.enabled());
        CHECK(cache.capacity_blocks() == 4u);
        CHECK(cache.capacity_bytes() == 4u * 128u * 1024u);
        CHECK(cache.num_shards() == 4u);
    }
}

// ---------------------------------------------------------------------------
// 2. Single-block hits, 2-block spanning reads, bulk bypass & immutability
// ---------------------------------------------------------------------------

void test_client_fast_path_spanning_and_bypass() {
    using namespace playgta6::os;

    constexpr size_t kFileSize = 1024u * 1024u;  // 1 MiB
    std::atomic<int> backend_reads{0};
    std::vector<std::pair<uint64_t, size_t>> read_log;
    std::mutex log_mu;

    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 1024u * 1024u;
    backend.open = [](std::string_view rel) -> int32_t {
        if (rel == "game/archive.rpf") return 5;
        if (rel == "game/mutable_or_uncached.bin") return 6;
        return -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        backend_reads.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(log_mu);
            read_log.emplace_back(offset, len);
        }
        if (offset >= kFileSize) {
            return 0;
        }
        const size_t n = std::min<size_t>(len, kFileSize - static_cast<size_t>(offset));
        auto* out = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [](int32_t) { return true; };

    HttpfsMailboxClient client(std::move(backend));
    client.configure_block_cache(make_enabled_config(4u * 1024u * 1024u));  // 4 MiB = 32 x 128 KiB

    const int32_t h = client.open("game/archive.rpf");
    CHECK(h == 5);

    // 2a. 32 small 4 KiB reads inside block 0 -> 1 aligned 128 KiB backend fetch, 31 L0 hits!
    std::vector<uint8_t> buf(4096u, 0);
    for (uint32_t i = 0; i < 32u; ++i) {
        const uint64_t off = static_cast<uint64_t>(i) * 4096u;
        CHECK(client.read(h, off, buf.data(), buf.size()) == 4096);
        bool match = true;
        for (size_t k = 0; k < buf.size(); ++k) {
            if (buf[k] != pattern_byte(5u, off + k)) {
                match = false;
                break;
            }
        }
        CHECK(match);
    }
    CHECK(backend_reads.load() == 1);
    {
        const HttpfsBlockCacheStats st = client.block_cache_stats();
        CHECK(st.misses == 1u);
        CHECK(st.hits == 31u);
        CHECK(st.bytes_served_from_cache == 31u * 4096u);
        CHECK(st.bytes_fetched == 128u * 1024u);
    }

    // 2b. Unaligned spanning read across cold blocks 4 & 5 (512 KiB - 4 KiB .. +16 KiB):
    //     both cold -> fetched in ONE 256 KiB round-trip; second read hits with 0 backend calls!
    backend_reads.store(0);
    {
        std::lock_guard<std::mutex> lock(log_mu);
        read_log.clear();
    }
    const uint64_t span_off = 5u * 128u * 1024u - 4096u;  // crosses block 4 -> block 5
    std::vector<uint8_t> span_buf(16384u, 0);
    CHECK(client.read(h, span_off, span_buf.data(), span_buf.size()) == 16384);
    CHECK(backend_reads.load() == 1);
    {
        std::lock_guard<std::mutex> lock(log_mu);
        CHECK(read_log.size() == 1u);
        CHECK(read_log[0].first == 4u * 128u * 1024u);
        CHECK(read_log[0].second == 256u * 1024u);
    }
    for (size_t k = 0; k < span_buf.size(); ++k) {
        CHECK(span_buf[k] == pattern_byte(5u, span_off + k));
    }

    // Re-read the exact same spanning range -> 0 backend calls!
    std::fill(span_buf.begin(), span_buf.end(), 0u);
    CHECK(client.read(h, span_off, span_buf.data(), span_buf.size()) == 16384);
    CHECK(backend_reads.load() == 1);
    for (size_t k = 0; k < span_buf.size(); ++k) {
        CHECK(span_buf[k] == pattern_byte(5u, span_off + k));
    }

    // 2c. Bulk read spanning 3 blocks (384 KiB) bypasses L0 cache cleanly.
    backend_reads.store(0);
    std::vector<uint8_t> bulk(384u * 1024u, 0);
    CHECK(client.read(h, 0u, bulk.data(), bulk.size()) == static_cast<int64_t>(bulk.size()));
    CHECK(backend_reads.load() == 1);
    CHECK(bulk[0] == pattern_byte(5u, 0u));
    CHECK(bulk[bulk.size() - 1u] == pattern_byte(5u, bulk.size() - 1u));

    // 2d. Non-immutable handle never uses L0 cache.
    const int32_t h_mut = client.open("game/mutable_or_uncached.bin");
    CHECK(h_mut == 6);
    client.mark_handle_immutable(h_mut, /*immutable=*/false);
    backend_reads.store(0);
    CHECK(client.read(h_mut, 0u, buf.data(), buf.size()) == 4096);
    CHECK(client.read(h_mut, 0u, buf.data(), buf.size()) == 4096);
    CHECK(backend_reads.load() == 2);

    CHECK(client.close(h));
    CHECK(client.close(h_mut));
}

// ---------------------------------------------------------------------------
// 3. Short EOF blocks, known file_size clamping, strict mock fallback & errors
// ---------------------------------------------------------------------------

void test_eof_clamping_and_error_non_caching() {
    using namespace playgta6::os;

    // 3a. Odd-sized file (150 KiB = 128 KiB + 22 KiB): short EOF block cached cleanly.
    {
        constexpr size_t kOddSize = 150u * 1024u;
        std::atomic<int> reads{0};
        HttpfsDirectBackend backend;
        backend.concurrent = true;
        backend.open = [](std::string_view) { return 11; };
        backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            reads.fetch_add(1, std::memory_order_relaxed);
            if (offset >= kOddSize) {
                return 0;
            }
            const size_t n = std::min<size_t>(len, kOddSize - static_cast<size_t>(offset));
            auto* out = static_cast<uint8_t*>(dst);
            for (size_t i = 0; i < n; ++i) {
                out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
            }
            return static_cast<int64_t>(n);
        };
        backend.close = [](int32_t) { return true; };

        HttpfsMailboxClient client(std::move(backend));
        client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u));
        const int32_t h = client.open("odd.bin");
        CHECK(h == 11);

        // Read 64 KiB starting at 130 KiB -> returns 20 KiB (EOF at 150 KiB), caches tail block 1.
        std::vector<uint8_t> out(64u * 1024u, 0xEE);
        CHECK(client.read(h, 130u * 1024u, out.data(), out.size()) == static_cast<int64_t>(20u * 1024u));
        CHECK(reads.load() == 1);
        CHECK(out[0] == pattern_byte(11u, 130u * 1024u));
        CHECK(out[20u * 1024u - 1u] == pattern_byte(11u, kOddSize - 1u));

        // Second read at 140 KiB -> served from cache (10 KiB), 0 backend reads!
        CHECK(client.read(h, 140u * 1024u, out.data(), 32u * 1024u) == static_cast<int64_t>(10u * 1024u));
        CHECK(reads.load() == 1);
        CHECK(out[0] == pattern_byte(11u, 140u * 1024u));

        // Read at exact EOF (150 KiB) -> returns 0 from cache/known EOF with 0 backend reads!
        CHECK(client.read(h, kOddSize, out.data(), 4096u) == 0);
        CHECK(reads.load() == 1);
        CHECK(client.close(h));
    }

    // 3b. Strict responder rejecting reads beyond EOF (-1) + transient errors never cached.
    {
        constexpr size_t kSmallFile = 3000u;
        std::atomic<bool> inject_error{false};
        std::atomic<int> reads{0};
        HttpfsDirectBackend backend;
        backend.concurrent = true;
        backend.open = [](std::string_view) { return 12; };
        backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            reads.fetch_add(1, std::memory_order_relaxed);
            if (inject_error.load(std::memory_order_relaxed)) {
                return -5;
            }
            if (offset + len > kSmallFile) {
                return -1;  // Strict mock rejects over-EOF requests!
            }
            auto* out = static_cast<uint8_t*>(dst);
            for (size_t i = 0; i < len; ++i) {
                out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
            }
            return static_cast<int64_t>(len);
        };
        backend.close = [](int32_t) { return true; };

        HttpfsMailboxClient client(std::move(backend));
        HttpfsMailboxClient::RetryPolicy fast_retry;
        fast_retry.max_retries = 1;
        fast_retry.initial_backoff_ms = 0;
        fast_retry.sleep = [](uint32_t) {};
        client.set_retry_policy(fast_retry);
        client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u));

        const int32_t h = client.open("tiny.bin");
        CHECK(h == 12);

        // Without known file size, expanded 128 KiB fails (-1) and falls back cleanly to exact read.
        std::vector<uint8_t> buf(100u, 0);
        CHECK(client.read(h, 50u, buf.data(), buf.size()) == 100);
        CHECK(buf[0] == pattern_byte(12u, 50u));

        // With known file size, clamped 3000-byte fetch succeeds on first try and caches the block!
        client.set_handle_file_size(h, kSmallFile);
        reads.store(0);
        CHECK(client.read(h, 50u, buf.data(), buf.size()) == 100);
        CHECK(reads.load() == 1);
        CHECK(client.read(h, 200u, buf.data(), buf.size()) == 100);
        CHECK(reads.load() == 1);  // L0 cache hit!
        CHECK(buf[0] == pattern_byte(12u, 200u));

        // Transient error on a cold handle is NEVER cached.
        client.invalidate_cached_handle(h);
        client.mark_handle_immutable(h, true, kSmallFile);
        inject_error.store(true);
        std::vector<uint8_t> sentinel(64u, 0xCC);
        CHECK(client.read(h, 0u, sentinel.data(), sentinel.size()) == -5);
        CHECK(std::all_of(sentinel.begin(), sentinel.end(), [](uint8_t b) { return b == 0xCC; }));
        CHECK(client.block_cache()->live_blocks() == 0u);

        // Once error clears, subsequent read succeeds and populates cache cleanly.
        inject_error.store(false);
        CHECK(client.read(h, 0u, sentinel.data(), sentinel.size()) == 64);
        CHECK(sentinel[0] == pattern_byte(12u, 0u));
        CHECK(client.block_cache()->live_blocks() == 1u);
        CHECK(client.close(h));
    }
}

// ---------------------------------------------------------------------------
// 4. Handle close / numeric handle reuse invalidation (fast & overflow handles)
// ---------------------------------------------------------------------------

void test_handle_close_and_reuse_invalidation() {
    using namespace playgta6::os;

    for (const int32_t reused_id : {7, 1024}) {
        std::atomic<uint32_t> file_version{1};
        HttpfsDirectBackend backend;
        backend.concurrent = true;
        backend.open = [&](std::string_view rel) -> int32_t {
            file_version.store(rel == "file_a.bin" ? 1u : 2u, std::memory_order_release);
            return reused_id;
        };
        backend.read = [&](int32_t, uint64_t offset, void* dst, size_t len) -> int64_t {
            const uint32_t ver = file_version.load(std::memory_order_acquire);
            auto* out = static_cast<uint8_t*>(dst);
            for (size_t i = 0; i < len; ++i) {
                out[i] = pattern_byte(ver * 100u, offset + i);
            }
            return static_cast<int64_t>(len);
        };
        backend.close = [](int32_t) { return true; };

        HttpfsMailboxClient client(std::move(backend));
        client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u));

        const int32_t ha = client.open("file_a.bin");
        CHECK(ha == reused_id);
        std::vector<uint8_t> buf(4096u, 0);
        CHECK(client.read(ha, 0u, buf.data(), buf.size()) == 4096);
        CHECK(buf[0] == pattern_byte(100u, 0u));
        CHECK(client.block_cache()->live_blocks() == 1u);

        CHECK(client.close(ha));
        CHECK(client.block_cache()->live_blocks() == 0u);

        // Reopen with same numeric handle ID pointing to file_b -> MUST return file_b bytes!
        const int32_t hb = client.open("file_b.bin");
        CHECK(hb == reused_id);
        CHECK(client.read(hb, 0u, buf.data(), buf.size()) == 4096);
        CHECK(buf[0] == pattern_byte(200u, 0u));
        CHECK(client.close(hb));
    }
}

// ---------------------------------------------------------------------------
// 5. Win32 ReadFile sequential 256 KiB read-ahead + writable userdata bypass
// ---------------------------------------------------------------------------

void test_win32_sequential_readahead_and_userdata_isolation() {
    using namespace playgta6::os;
    using namespace playgta6::os::win32;

    constexpr size_t kFileSize = 1024u * 1024u;  // 1 MiB
    std::atomic<int> backend_reads{0};
    std::vector<size_t> fetch_sizes;
    std::mutex mu;

    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 1024u * 1024u;
    backend.open = [](std::string_view rel) -> int32_t {
        return rel == "data/stream_seq.rpf" ? 21 : -2;
    };
    backend.stat = [&](std::string_view rel) -> int64_t {
        return rel == "data/stream_seq.rpf" ? static_cast<int64_t>(kFileSize) : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        backend_reads.fetch_add(1, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mu);
            fetch_sizes.push_back(len);
        }
        if (offset >= kFileSize) {
            return 0;
        }
        const size_t n = std::min<size_t>(len, kFileSize - static_cast<size_t>(offset));
        auto* out = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [](int32_t) { return true; };

    HttpfsMailboxClient client(std::move(backend));
    set_httpfs_client(&client);
    client.configure_block_cache(make_enabled_config(4u * 1024u * 1024u));

    // 5a. 256 sequential 4 KiB ReadFile calls (1 MiB total) -> <= 6 backend round-trips!
    const Handle h = CreateFileW(u"G:\\data\\stream_seq.rpf", GENERIC_READ, FILE_SHARE_READ,
                                 nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(h != INVALID_HANDLE_VALUE);

    int64_t file_sz = 0;
    CHECK(GetFileSizeEx(h, &file_sz) && static_cast<size_t>(file_sz) == kFileSize);

    std::vector<uint8_t> chunk(4096u, 0);
    bool all_exact = true;
    for (size_t i = 0; i < kFileSize / chunk.size(); ++i) {
        uint32_t got = 0;
        if (!ReadFile(h, chunk.data(), static_cast<uint32_t>(chunk.size()), &got, nullptr) ||
            got != chunk.size()) {
            all_exact = false;
            break;
        }
        const uint64_t base = static_cast<uint64_t>(i) * chunk.size();
        for (size_t k = 0; k < chunk.size(); ++k) {
            if (chunk[k] != pattern_byte(21u, base + k)) {
                all_exact = false;
                break;
            }
        }
        if (!all_exact) {
            break;
        }
    }
    CHECK(all_exact);
    // 1 MiB = 128 KiB initial block + 256 KiB + 256 KiB + 256 KiB + 128 KiB tail = 5 round-trips
    // (instead of 256 individual 4 KiB round-trips: 98% round-trip elimination!).
    CHECK(backend_reads.load() == 5);
    const HttpfsBlockCacheStats st = client.block_cache_stats();
    CHECK(st.readahead_fetches >= 3u);
    CHECK(st.hits == 256u - 5u);
    CHECK(st.misses == 5u);
    CHECK(st.bytes_fetched == kFileSize);

    {
        std::lock_guard<std::mutex> lock(mu);
        const size_t count_256k = static_cast<size_t>(
            std::count(fetch_sizes.begin(), fetch_sizes.end(), 256u * 1024u));
        CHECK(count_256k == 3u);
    }

    CHECK(CloseHandle(h));
    CHECK(client.block_cache()->live_blocks() == 0u);

    // 5b. Writable userdata file NEVER touches the HTTPFS L0 block cache.
    const Handle ud = CreateFileW(u"C:\\USERDATA\\save_test.bin",
                                  GENERIC_READ | GENERIC_WRITE,
                                  FILE_SHARE_READ,
                                  nullptr,
                                  CREATE_ALWAYS,
                                  FILE_ATTRIBUTE_NORMAL);
    CHECK(ud != INVALID_HANDLE_VALUE);
    const char payload1[] = "VERSION_ONE_DATA";
    const char payload2[] = "VERSION_TWO_DATA";
    uint32_t written = 0;
    uint32_t got = 0;
    char readback[32]{};
    CHECK(WriteFile(ud, payload1, 16u, &written, nullptr) && written == 16u);
    CHECK(SetFilePointerEx(ud, 0, nullptr, FILE_BEGIN));
    CHECK(ReadFile(ud, readback, 16u, &got, nullptr) && got == 16u);
    CHECK(std::memcmp(readback, payload1, 16u) == 0);
    CHECK(SetFilePointerEx(ud, 0, nullptr, FILE_BEGIN));
    CHECK(WriteFile(ud, payload2, 16u, &written, nullptr) && written == 16u);
    CHECK(SetFilePointerEx(ud, 0, nullptr, FILE_BEGIN));
    CHECK(ReadFile(ud, readback, 16u, &got, nullptr) && got == 16u);
    CHECK(std::memcmp(readback, payload2, 16u) == 0);
    CHECK(CloseHandle(ud));

    set_httpfs_client(nullptr);
}

// ---------------------------------------------------------------------------
// 6. Multithreaded 16-shard stress test (concurrent readers + close/reopen)
// ---------------------------------------------------------------------------

void test_multithreaded_16shard_stress() {
    using namespace playgta6::os;

    constexpr size_t kFileSize = 1024u * 1024u;  // 1 MiB per handle
    constexpr int kHandles = 8;
    constexpr int kThreads = 8;

    std::atomic<uint64_t> backend_reads{0};
    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [](std::string_view rel) -> int32_t {
        if (rel.empty()) return -1;
        // Mix fast handles (<256) and overflow handles (>=256).
        const int idx = rel.back() - '0';
        return (idx < 4) ? (30 + idx) : (300 + idx);
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        backend_reads.fetch_add(1, std::memory_order_relaxed);
        if (offset >= kFileSize) {
            return 0;
        }
        const size_t n = std::min<size_t>(len, kFileSize - static_cast<size_t>(offset));
        auto* out = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < n; ++i) {
            out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [](int32_t) { return true; };

    HttpfsMailboxClient client(std::move(backend));
    // 2 MiB cache (16 shards x 1 block/shard) forces heavy concurrent eviction + hit contention.
    client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u, 128u * 1024u, 16u));

    std::vector<int32_t> handles(kHandles);
    for (int i = 0; i < kHandles; ++i) {
        handles[i] = client.open("stress/" + std::to_string(i));
        CHECK(handles[i] >= 0);
    }

    std::atomic<int> thread_errors{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            std::vector<uint8_t> buf(16384u);
            uint64_t rng = 0x123456789ABCDEF0ull ^ (static_cast<uint64_t>(t + 1) * 0x9E3779B97F4A7C15ull);
            for (int iter = 0; iter < 300; ++iter) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                const int32_t h = handles[static_cast<size_t>(rng % kHandles)];
                const size_t len = ((rng >> 8) & 1u) ? 4096u : 16384u;
                // Bias offsets toward hot working set + occasional spanning offsets.
                const uint64_t off = ((rng >> 12) % 32u) * 32768u + ((rng >> 20) % 2048u);
                const size_t clamped_len =
                    off >= kFileSize ? 0u : std::min<size_t>(len, kFileSize - static_cast<size_t>(off));
                const int64_t got = client.read(h, off, buf.data(), len);
                if (got != static_cast<int64_t>(clamped_len)) {
                    thread_errors.fetch_add(1, std::memory_order_relaxed);
                    return;
                }
                for (size_t k = 0; k < clamped_len; ++k) {
                    if (buf[k] != pattern_byte(static_cast<uint32_t>(h), off + k)) {
                        thread_errors.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    CHECK(thread_errors.load() == 0);
    const HttpfsBlockCacheStats st = client.block_cache_stats();
    CHECK(st.hits > 0u);
    CHECK(st.evictions > 0u);
    CHECK(client.block_cache()->live_blocks() <= client.block_cache()->capacity_blocks());

    for (int32_t h : handles) {
        CHECK(client.close(h));
    }
    CHECK(client.block_cache()->live_blocks() == 0u);
}

// ---------------------------------------------------------------------------
// 7. Telemetry Fix: io_timeline::FileReadScope around HttpfsMailboxClient::readv
// ---------------------------------------------------------------------------

void test_readv_io_timeline_telemetry() {
    using namespace playgta6::os;

    io_timeline::FileReadCounters& c = io_timeline::file_read_counters();

    bool fail_item1 = false;
    bool fail_whole_batch = false;
    std::atomic<int> batch_calls{0};

    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [](std::string_view rel) -> int32_t {
        return rel == "a.rpf" ? 41 : 42;
    };
    backend.read = [](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        auto* out = static_cast<uint8_t*>(dst);
        for (size_t i = 0; i < len; ++i) {
            out[i] = pattern_byte(static_cast<uint32_t>(handle), offset + i);
        }
        return static_cast<int64_t>(len);
    };
    backend.readv = [&](HttpfsReadvItem* items, size_t n) -> bool {
        batch_calls.fetch_add(1, std::memory_order_relaxed);
        if (fail_whole_batch) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            if (fail_item1 && i == 1u) {
                items[i].result = -5;
                continue;
            }
            auto* out = static_cast<uint8_t*>(items[i].dst);
            for (size_t k = 0; k < items[i].len; ++k) {
                out[k] = pattern_byte(static_cast<uint32_t>(items[i].handle), items[i].offset + k);
            }
            items[i].result = static_cast<int64_t>(items[i].len);
        }
        return true;
    };
    backend.close = [](int32_t) { return true; };

    HttpfsMailboxClient client(std::move(backend));
    std::vector<uint8_t> a(1000u), b(2000u), d(500u);

    // 7a. Full batch success tracks reads += 1, bytes += 3500, errors += 0, inflight_peak >= 1.
    {
        const uint64_t r0 = c.reads.load(), b0 = c.bytes.load(), e0 = c.errors.load();
        c.inflight_peak.store(0u);
        HttpfsReadvItem items[3] = {
            {41, 0, a.data(), a.size(), -1},
            {42, 16, b.data(), b.size(), -1},
            {41, 4096, d.data(), d.size(), -1},
        };
        client.readv(items, 3);
        CHECK(items[0].result == 1000 && items[1].result == 2000 && items[2].result == 500);
        CHECK(c.reads.load() == r0 + 1u);
        CHECK(c.bytes.load() == b0 + 3500u);
        CHECK(c.errors.load() == e0);
        CHECK(c.inflight_peak.load() >= 1u);
        CHECK(c.inflight.load() == 0u);
    }

    // 7b. Partial batch failure (item 1 falls back to read()): exact total bytes = 3500, zero double count.
    {
        fail_item1 = true;
        const uint64_t r0 = c.reads.load(), b0 = c.bytes.load(), e0 = c.errors.load();
        HttpfsReadvItem items[3] = {
            {41, 0, a.data(), a.size(), -1},
            {42, 16, b.data(), b.size(), -1},
            {41, 4096, d.data(), d.size(), -1},
        };
        client.readv(items, 3);
        CHECK(items[0].result == 1000 && items[1].result == 2000 && items[2].result == 500);
        CHECK(c.reads.load() == r0 + 2u);  // 1 batch + 1 fallback read()
        CHECK(c.bytes.load() == b0 + 3500u);
        CHECK(c.errors.load() == e0);
        fail_item1 = false;
    }

    // 7c. Whole batch failure records 1 batch error + 3 fallback reads with exact bytes = 3500.
    {
        fail_whole_batch = true;
        const uint64_t r0 = c.reads.load(), b0 = c.bytes.load(), e0 = c.errors.load();
        HttpfsReadvItem items[3] = {
            {41, 0, a.data(), a.size(), -1},
            {42, 16, b.data(), b.size(), -1},
            {41, 4096, d.data(), d.size(), -1},
        };
        client.readv(items, 3);
        CHECK(items[0].result == 1000 && items[1].result == 2000 && items[2].result == 500);
        CHECK(c.reads.load() == r0 + 4u);  // 1 failed batch + 3 fallback read()
        CHECK(c.bytes.load() == b0 + 3500u);
        CHECK(c.errors.load() == e0 + 1u);
        fail_whole_batch = false;
    }

    // 7d. Warm L0 block cache satisfies readv hits with 0 backend readv calls & exact io_timeline bytes!
    {
        client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u));
        const int32_t ha = client.open("a.rpf");
        const int32_t hb = client.open("b.rpf");
        CHECK(ha == 41 && hb == 42);
        // Warm block 0 of both handles via read().
        CHECK(client.read(ha, 0u, a.data(), a.size()) == 1000);
        CHECK(client.read(hb, 16u, b.data(), b.size()) == 2000);

        batch_calls.store(0);
        const uint64_t b0 = c.bytes.load();
        HttpfsReadvItem items[3] = {
            {ha, 0, a.data(), a.size(), -1},
            {hb, 16, b.data(), b.size(), -1},
            {ha, 4096, d.data(), d.size(), -1},
        };
        client.readv(items, 3);
        CHECK(batch_calls.load() == 0);  // All 3 served straight from L0 block cache!
        CHECK(items[0].result == 1000 && items[1].result == 2000 && items[2].result == 500);
        CHECK(c.bytes.load() == b0 + 3500u);
        CHECK(d[0] == pattern_byte(41u, 4096u));
        CHECK(client.close(ha) && client.close(hb));
    }
}

// ---------------------------------------------------------------------------
// 8. Mailbox-mode L0 block cache (HttpfsMailbox responder) & full clear()
// ---------------------------------------------------------------------------

void test_mailbox_mode_l0_cache_and_clear() {
    using namespace playgta6::os;

    auto mailbox = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*mailbox);
    constexpr size_t kSize = 512u * 1024u;
    std::atomic<int> mb_reads{0};

    HttpfsMailboxClient client(mailbox.get(), [&](HttpfsMailbox& mb) {
        const auto op = static_cast<HttpfsOp>(mb.op);
        if (op == HttpfsOp::Open) {
            HttpfsMailboxClient::complete_response(mb, 3);
        } else if (op == HttpfsOp::Read) {
            mb_reads.fetch_add(1, std::memory_order_relaxed);
            const size_t n = mb.offset >= kSize
                                 ? 0u
                                 : std::min<size_t>(static_cast<size_t>(mb.length),
                                                    kSize - static_cast<size_t>(mb.offset));
            for (size_t i = 0; i < n; ++i) {
                mb.payload[i] = pattern_byte(3u, mb.offset + i);
            }
            HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n));
        } else if (op == HttpfsOp::Close) {
            HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            HttpfsMailboxClient::complete_response(mb, -38, HttpfsStatus::Error);
        }
    });

    client.configure_block_cache(make_enabled_config(2u * 1024u * 1024u));
    const int32_t h = client.open("mailbox_cached.rpf");
    CHECK(h == 3);

    std::vector<uint8_t> buf(4096u, 0);
    for (uint32_t i = 0; i < 64u; ++i) {
        const uint64_t off = static_cast<uint64_t>(i) * 4096u;
        CHECK(client.read(h, off, buf.data(), buf.size()) == 4096);
        CHECK(buf[0] == pattern_byte(3u, off) && buf[4095] == pattern_byte(3u, off + 4095u));
    }
    // 64 sequential 4 KiB reads (256 KiB): 1 initial 128 KiB + 1 sequential 256 KiB read-ahead = 2 mailbox reads!
    CHECK(mb_reads.load() == 2);
    CHECK(client.block_cache()->live_blocks() >= 2u);

    // clear() drops all cached blocks cleanly; re-reading hits mailbox again.
    client.clear_block_cache();
    CHECK(client.block_cache()->live_blocks() == 0u);
    client.mark_handle_immutable(h, true, kSize);
    CHECK(client.read(h, 0u, buf.data(), buf.size()) == 4096);
    CHECK(mb_reads.load() == 3);
    CHECK(client.close(h));
}

}  // namespace

int main() {
    test_geometry_and_lru_eviction();
    test_client_fast_path_spanning_and_bypass();
    test_eof_clamping_and_error_non_caching();
    test_handle_close_and_reuse_invalidation();
    test_win32_sequential_readahead_and_userdata_isolation();
    test_multithreaded_16shard_stress();
    test_readv_io_timeline_telemetry();
    test_mailbox_mode_l0_cache_and_clear();

    const int failures = g_failures.load(std::memory_order_relaxed);
    if (failures != 0) {
        std::fprintf(stderr, "test_httpfs_block_cache failed with %d failure(s)\n", failures);
        return 1;
    }
    std::printf("All test_httpfs_block_cache tests passed.\n");
    return 0;
}
