#include "os/httpfs_mailbox.h"
#include "os/futex_wait.h"
#include "os/io_timeline.h"
#include "os/reader_epochs.h"
#include "os/vmem.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace playgta6::os {

namespace {

inline void httpfs_cpu_pause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
    __yield();
#else
    __asm__ __volatile__("yield");
#endif
#else
    // No-op on Wasm and other targets.
#endif
}

}  // namespace

static_assert(alignof(HttpfsMailbox) >= std::atomic_ref<int32_t>::required_alignment,
              "HttpfsMailbox alignment must satisfy atomic_ref<int32_t>");

struct HttpfsFairMutex::WaiterNode {
    uint64_t ticket = 0;
    std::condition_variable cv;
    bool woken = false;
    WaiterNode* prev = nullptr;
    WaiterNode* next = nullptr;
};

void HttpfsFairMutex::lock() {
    const uint64_t ticket = next_ticket_.fetch_add(1, std::memory_order_acquire);
    if (now_serving_.load(std::memory_order_acquire) == ticket) [[likely]] {
        return;
    }
    lock_slow(ticket);
}

void HttpfsFairMutex::unlock() {
    const uint64_t next = now_serving_.fetch_add(1, std::memory_order_release) + 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_acquire) == 0) [[likely]] {
        return;
    }
    unlock_slow(next);
}

void HttpfsFairMutex::lock_slow(uint64_t ticket) {
    for (uint32_t spin = 0; spin < 16; ++spin) {
        if (now_serving_.load(std::memory_order_acquire) == ticket) {
            return;
        }
        httpfs_cpu_pause();
    }

    WaiterNode node;
    node.ticket = ticket;
    std::unique_lock<std::mutex> lock(mutex_);
    waiters_.fetch_add(1, std::memory_order_seq_cst);
    if (now_serving_.load(std::memory_order_acquire) == ticket) {
        waiters_.fetch_sub(1, std::memory_order_release);
        return;
    }
    node.prev = tail_;
    node.next = nullptr;
    if (tail_ != nullptr) {
        tail_->next = &node;
    } else {
        head_ = &node;
    }
    tail_ = &node;
    reader_epochs::OfflineScope offline;
    node.cv.wait(lock, [&] { return node.woken; });
}

void HttpfsFairMutex::unlock_slow(uint64_t next_ticket) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (WaiterNode* cur = head_; cur != nullptr; cur = cur->next) {
        if (cur->ticket == next_ticket) {
            if (cur->prev != nullptr) {
                cur->prev->next = cur->next;
            } else {
                head_ = cur->next;
            }
            if (cur->next != nullptr) {
                cur->next->prev = cur->prev;
            } else {
                tail_ = cur->prev;
            }
            cur->prev = nullptr;
            cur->next = nullptr;
            waiters_.fetch_sub(1, std::memory_order_release);
            cur->woken = true;
            cur->cv.notify_one();
            return;
        }
    }
}

HttpfsMailboxClient::HttpfsMailboxClient(HttpfsMailbox* mailbox,
                                         ResponderCallback responder)
    : mailbox_(mailbox), responder_(std::move(responder)) {
    init_default_block_cache();
}

HttpfsMailboxClient::HttpfsMailboxClient(HttpfsDirectBackend backend)
    : direct_(std::move(backend)), direct_mode_(true) {
    init_default_block_cache();
}

void HttpfsMailboxClient::init_default_block_cache() {
    const HttpfsBlockCacheConfig cfg = resolve_httpfs_block_cache_config_from_env();
    if (cfg.enabled) {
        configure_block_cache(cfg);
    }
}

void HttpfsMailboxClient::configure_block_cache(HttpfsBlockCacheConfig config) {
    std::shared_ptr<HttpfsBlockCache> next;
    if (config.enabled) {
        auto candidate = std::make_shared<HttpfsBlockCache>(config);
        if (candidate->enabled()) {
            next = std::move(candidate);
        }
    }
    std::unique_lock<SrwLock> lock(cache_lock_);
    block_cache_ = std::move(next);
    has_block_cache_.store(block_cache_ != nullptr, std::memory_order_release);
}

std::shared_ptr<HttpfsBlockCache> HttpfsMailboxClient::acquire_block_cache() const noexcept {
    if (!has_block_cache_.load(std::memory_order_acquire)) {
        return nullptr;
    }
    std::shared_lock<SrwLock> lock(cache_lock_);
    return block_cache_;
}

HttpfsBlockCache* HttpfsMailboxClient::block_cache() const noexcept {
    if (!has_block_cache_.load(std::memory_order_acquire)) {
        return nullptr;
    }
    std::shared_lock<SrwLock> lock(cache_lock_);
    return block_cache_.get();
}

HttpfsBlockCacheStats HttpfsMailboxClient::block_cache_stats() const noexcept {
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        return cache->stats();
    }
    return HttpfsBlockCacheStats{};
}

void HttpfsMailboxClient::clear_block_cache(bool release_buffers) {
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        cache->clear(release_buffers);
    }
}

void HttpfsMailboxClient::invalidate_cached_handle(int32_t handle) {
    if (handle < 0) {
        return;
    }
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        (void)cache->invalidate_handle(static_cast<uint32_t>(handle));
    }
}

void HttpfsMailboxClient::mark_handle_immutable(int32_t handle,
                                                bool immutable,
                                                uint64_t known_size) {
    if (handle < 0) {
        return;
    }
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        cache->register_handle(static_cast<uint32_t>(handle), immutable, known_size);
    }
}

void HttpfsMailboxClient::set_handle_file_size(int32_t handle, uint64_t file_size) {
    if (handle < 0) {
        return;
    }
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        cache->set_handle_file_size(static_cast<uint32_t>(handle), file_size);
    }
}

void HttpfsMailboxClient::set_responder(ResponderCallback responder) {
    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    responder_ = std::move(responder);
}

void HttpfsMailboxClient::set_retry_policy(RetryPolicy policy) {
    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    retry_ = std::move(policy);
}

namespace {

size_t direct_chunk_capacity(const HttpfsDirectBackend& direct) {
    return direct.max_chunk_bytes > 0 ? direct.max_chunk_bytes : kHttpfsPayloadBytes;
}

}  // namespace

size_t HttpfsMailboxClient::effective_capacity_locked() const {
    if (direct_mode_) {
        return direct_chunk_capacity(direct_);
    }
    if (mailbox_ == nullptr) {
        return 0;
    }
    if (mailbox_->payload_capacity == 0) {
        return kHttpfsPayloadBytes;
    }
    return std::min<size_t>(mailbox_->payload_capacity, kHttpfsPayloadBytes);
}

size_t HttpfsMailboxClient::payload_capacity() const {
    if (direct_mode_) {
        return direct_chunk_capacity(direct_);
    }
    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    return effective_capacity_locked();
}

void HttpfsMailboxClient::init_mailbox(HttpfsMailbox& mailbox, uint32_t payload_capacity) {
    const uint32_t clamped = payload_capacity == 0
                                 ? static_cast<uint32_t>(kHttpfsPayloadBytes)
                                 : std::min<uint32_t>(
                                       payload_capacity,
                                       static_cast<uint32_t>(kHttpfsPayloadBytes));
    mailbox.op = static_cast<uint32_t>(HttpfsOp::None);
    mailbox.handle = -1;
    mailbox.payload_capacity = clamped;
    mailbox.offset = 0;
    mailbox.length = 0;
    mailbox.result = 0;
    std::atomic_ref<int32_t>(mailbox.status)
        .store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
}

bool HttpfsMailboxClient::wait_for_request(HttpfsMailbox& mailbox) {
    std::atomic_ref<int32_t> status_ref(mailbox.status);
    int32_t cur = status_ref.load(std::memory_order_acquire);
    {
        reader_epochs::OfflineScope offline;
        while (cur == static_cast<int32_t>(HttpfsStatus::Idle) ||
               cur == static_cast<int32_t>(HttpfsStatus::ResponseReady) ||
               cur == static_cast<int32_t>(HttpfsStatus::Error)) {
            futex_wait_value(mailbox.status, cur);
            cur = status_ref.load(std::memory_order_acquire);
        }
    }
    return cur == static_cast<int32_t>(HttpfsStatus::RequestReady);
}

void HttpfsMailboxClient::complete_response(HttpfsMailbox& mailbox,
                                            int64_t result,
                                            HttpfsStatus status) {
    mailbox.result = result;
    std::atomic_ref<int32_t> status_ref(mailbox.status);
    status_ref.store(static_cast<int32_t>(status), std::memory_order_release);
    futex_wake_one_value(mailbox.status);
}

void HttpfsMailboxClient::shutdown_waiter(HttpfsMailbox& mailbox) {
    std::atomic_ref<int32_t> status_ref(mailbox.status);
    status_ref.store(static_cast<int32_t>(HttpfsStatus::Shutdown), std::memory_order_release);
    futex_wake_all_value(mailbox.status);
}

HttpfsStatus HttpfsMailboxClient::execute_roundtrip_locked(int64_t& out_result) {
    std::atomic_ref<int32_t> status_ref(mailbox_->status);
    status_ref.store(static_cast<int32_t>(HttpfsStatus::RequestReady), std::memory_order_release);
    futex_wake_one_value(mailbox_->status);

    if (responder_) {
        {
            reader_epochs::OfflineScope offline;
            responder_(*mailbox_);
        }
        const int32_t after = status_ref.load(std::memory_order_acquire);
        if (after == static_cast<int32_t>(HttpfsStatus::RequestReady)) {
            // A synchronous responder ignored this opcode (e.g. legacy mock without HttpfsOp::Stat).
            out_result = -38;
            return HttpfsStatus::Error;
        }
        out_result = mailbox_->result;
        return static_cast<HttpfsStatus>(after);
    }

    int32_t cur = status_ref.load(std::memory_order_acquire);
    {
        reader_epochs::OfflineScope offline;
        while (cur == static_cast<int32_t>(HttpfsStatus::RequestReady)) {
            futex_wait_value(mailbox_->status, static_cast<int32_t>(HttpfsStatus::RequestReady));
            cur = status_ref.load(std::memory_order_acquire);
        }
    }

    out_result = mailbox_->result;
    return static_cast<HttpfsStatus>(cur);
}

int32_t HttpfsMailboxClient::open(std::string_view rel_path) {
    int32_t opened_handle = -1;
    if (direct_mode_) {
        if (rel_path.empty() || !direct_.open) {
            return -1;
        }
        if (direct_.concurrent) {
            reader_epochs::OfflineScope offline;
            opened_handle = direct_.open(rel_path);
        } else {
            std::lock_guard<HttpfsFairMutex> lock(mutex_);
            reader_epochs::OfflineScope offline;
            opened_handle = direct_.open(rel_path);
        }
    } else {
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
        if (mailbox_ == nullptr || rel_path.empty()) {
            return -1;
        }

        const size_t cap = effective_capacity_locked();
        if (rel_path.size() > cap) {
            return -1;
        }

        mailbox_->op = static_cast<uint32_t>(HttpfsOp::Open);
        mailbox_->handle = -1;
        mailbox_->offset = 0;
        mailbox_->length = static_cast<uint64_t>(rel_path.size());
        mailbox_->result = -1;
        std::memcpy(mailbox_->payload, rel_path.data(), rel_path.size());

        int64_t result = -1;
        const HttpfsStatus status = execute_roundtrip_locked(result);

        std::atomic_ref<int32_t> status_ref(mailbox_->status);
        if (status != HttpfsStatus::Shutdown) {
            status_ref.store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
            futex_wake_one_value(mailbox_->status);
        }

        if (status == HttpfsStatus::ResponseReady && result >= 0) {
            opened_handle = static_cast<int32_t>(result);
        }
    }

    if (opened_handle < 0) {
        return -1;
    }
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        cache->register_handle(static_cast<uint32_t>(opened_handle), /*immutable=*/true);
    }
    return opened_handle;
}

int64_t HttpfsMailboxClient::read_single_raw(int32_t handle,
                                             uint64_t offset,
                                             uint8_t* dst,
                                             size_t len,
                                             bool allow_retry) {
    size_t asked = 0;
    bool retryable = false;
    int64_t got_or_error = read_chunk(handle, offset, dst, len, &asked, &retryable);
    if (allow_retry && got_or_error < 0 && retryable) {
        RetryPolicy policy;
        {
            std::lock_guard<HttpfsFairMutex> lock(mutex_);
            policy = retry_;
        }
        uint32_t backoff = policy.initial_backoff_ms;
        for (uint32_t attempt = 0; attempt < policy.max_retries && got_or_error < 0 && retryable;
             ++attempt) {
            {
                reader_epochs::OfflineScope offline;
                if (policy.sleep) {
                    policy.sleep(backoff);
                } else if (backoff > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(backoff));
                }
            }
            backoff = std::min<uint32_t>(backoff * 2, 1000);
            retried_chunks_.fetch_add(1, std::memory_order_relaxed);
            retryable = false;
            got_or_error = read_chunk(handle, offset, dst, len, &asked, &retryable);
        }
    }
    return got_or_error;
}

int64_t HttpfsMailboxClient::read_uncached(int32_t handle,
                                           uint64_t offset,
                                           uint8_t* out,
                                           size_t len) {
    uint64_t cur_offset = offset;
    size_t remaining = len;
    int64_t total_read = 0;

    while (remaining > 0) {
        // The lock is taken per chunk (FIFO), so other threads' requests interleave with a bulk
        // read instead of waiting for all of it.
        size_t asked = 0;
        bool retryable = false;
        int64_t got_or_error = read_chunk(handle, cur_offset, out, remaining, &asked, &retryable);
        if (got_or_error < 0 && retryable) {
            RetryPolicy policy;
            {
                std::lock_guard<HttpfsFairMutex> lock(mutex_);
                policy = retry_;
            }
            uint32_t backoff = policy.initial_backoff_ms;
            for (uint32_t attempt = 0; attempt < policy.max_retries && got_or_error < 0 && retryable;
                 ++attempt) {
                // Backoff outside the lock so other threads' requests are not stalled by it.
                {
                    reader_epochs::OfflineScope offline;
                    if (policy.sleep) {
                        policy.sleep(backoff);
                    } else if (backoff > 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(backoff));
                    }
                }
                backoff = std::min<uint32_t>(backoff * 2, 1000);
                retried_chunks_.fetch_add(1, std::memory_order_relaxed);
                retryable = false;
                got_or_error = read_chunk(handle, cur_offset, out, remaining, &asked, &retryable);
            }
        }
        if (got_or_error < 0) {
            return got_or_error;  // surfaced to the title as a failed read, never zero-filled
        }
        const size_t got = static_cast<size_t>(got_or_error);

        out += got;
        cur_offset += got;
        remaining -= got;
        total_read += static_cast<int64_t>(got);

        if (got < asked) {
            // Reached EOF.
            break;
        }
    }

    return total_read;
}

int64_t HttpfsMailboxClient::read_via_block_cache(HttpfsBlockCache& cache,
                                                  int32_t handle,
                                                  uint64_t offset,
                                                  uint8_t* out,
                                                  size_t len,
                                                  bool* out_handled) {
    *out_handled = false;
    const size_t B = cache.block_bytes();
    if (len > std::numeric_limits<uint64_t>::max() - offset) {
        return 0;
    }
    const uint64_t b0 = offset / B;
    const uint64_t b1 = (offset + len - 1u) / B;
    if (b1 - b0 > 1u) {
        return 0;  // Spans > 2 blocks: bypass L0 cache to avoid polluting it with bulk streams.
    }
    const size_t cap = payload_capacity();
    if (cap < B) {
        return 0;  // Transport payload smaller than 1 cache block: bypass L0 cache.
    }

    const uint32_t uh = static_cast<uint32_t>(handle);
    const HttpfsHandleReadContext ctx = cache.begin_read(uh, offset, len);
    if (!ctx.immutable) {
        return 0;
    }
    if (ctx.known_size != kHttpfsUnknownFileSize && offset >= ctx.known_size) {
        cache.record_read_end(uh, offset, ctx.generation);
        *out_handled = true;
        return 0;
    }

    auto get_scratch = [B](size_t needed) -> uint8_t* {
        thread_local std::vector<uint8_t> tls_scratch;
        const size_t target = std::max(needed, B * 2u);
        if (tls_scratch.size() < target) {
            tls_scratch.resize(target);
        }
        return tls_scratch.data();
    };

    auto fetch_and_populate = [&](uint64_t start_block,
                                  size_t num_blocks,
                                  uint8_t* scratch,
                                  size_t* out_fetched,
                                  bool is_readahead) -> bool {
        const uint64_t fetch_off = start_block * B;
        size_t fetch_len = num_blocks * B;
        if (ctx.known_size != kHttpfsUnknownFileSize) {
            if (fetch_off >= ctx.known_size) {
                *out_fetched = 0u;
                return true;
            }
            fetch_len = static_cast<size_t>(
                std::min<uint64_t>(fetch_len, ctx.known_size - fetch_off));
        }
        const bool is_exact_caller = (fetch_off == offset && fetch_len == len);
        const int64_t got = read_single_raw(handle, fetch_off, scratch, fetch_len, is_exact_caller);
        if (got < 0) {
            return false;
        }
        const size_t fetched = static_cast<size_t>(got);
        cache.record_fetch(fetched, is_readahead);
        const bool short_eof = fetched < fetch_len;
        if (short_eof) {
            cache.record_eof_size(uh, fetch_off + fetched, ctx.generation);
        }

        const size_t n0 = std::min<size_t>(fetched, B);
        if (n0 > 0u) {
            const bool eof0 = (n0 < B) || (short_eof && fetched <= B) ||
                              (ctx.known_size != kHttpfsUnknownFileSize &&
                               fetch_off + n0 >= ctx.known_size);
            cache.insert_block(uh, start_block, scratch, n0, eof0, ctx.generation);
        }
        if (num_blocks == 2u && fetched > B) {
            const size_t n1 = fetched - B;
            const bool eof1 = (n1 < B) || short_eof ||
                              (ctx.known_size != kHttpfsUnknownFileSize &&
                               fetch_off + fetched >= ctx.known_size);
            cache.insert_block(uh, start_block + 1u, scratch + B, n1, eof1, ctx.generation);
        }
        *out_fetched = fetched;
        return true;
    };

    const size_t off0 = static_cast<size_t>(offset - b0 * B);

    // Case 1: Single-block read (b0 == b1).
    if (b0 == b1) {
        size_t copied = 0u;
        bool hit_eof = false;
        if (cache.lookup_copy(uh, b0, off0, out, len, &copied, &hit_eof)) {
            cache.record_read_end(uh, offset + copied, ctx.generation);
            *out_handled = true;
            return static_cast<int64_t>(copied);
        }

        bool do_readahead = ctx.sequential_readahead && cap >= 2u * B &&
                            !cache.contains(uh, b0 + 1u);
        if (do_readahead && ctx.known_size != kHttpfsUnknownFileSize &&
            (b0 + 1u) * B >= ctx.known_size) {
            do_readahead = false;
        }
        const size_t fetch_blocks = do_readahead ? 2u : 1u;
        uint8_t* scratch = get_scratch(fetch_blocks * B);
        size_t fetched = 0u;
        if (!fetch_and_populate(b0, fetch_blocks, scratch, &fetched, do_readahead)) {
            return 0;  // Fall back to exact uncached read (with full retry policy).
        }
        const size_t avail0 = std::min<size_t>(fetched, B);
        const size_t to_copy = off0 >= avail0 ? 0u : std::min<size_t>(len, avail0 - off0);
        if (to_copy > 0u) {
            std::memcpy(out, scratch + off0, to_copy);
        }
        cache.record_read_end(uh, offset + to_copy, ctx.generation);
        *out_handled = true;
        return static_cast<int64_t>(to_copy);
    }

    // Case 2: Two-block spanning read (b1 == b0 + 1).
    const size_t len0 = B - off0;
    const size_t len1 = len - len0;
    size_t got0 = 0u;
    bool eof0 = false;
    const bool hit0 = cache.lookup_copy(uh, b0, off0, out, len0, &got0, &eof0);

    if (hit0) {
        if (got0 < len0) {
            cache.record_read_end(uh, offset + got0, ctx.generation);
            *out_handled = true;
            return static_cast<int64_t>(got0);
        }
        size_t got1 = 0u;
        bool eof1 = false;
        if (cache.lookup_copy(uh, b1, 0u, out + len0, len1, &got1, &eof1)) {
            cache.record_read_end(uh, offset + len0 + got1, ctx.generation);
            *out_handled = true;
            return static_cast<int64_t>(len0 + got1);
        }

        bool do_readahead = ctx.sequential_readahead && cap >= 2u * B &&
                            !cache.contains(uh, b1 + 1u);
        if (do_readahead && ctx.known_size != kHttpfsUnknownFileSize &&
            (b1 + 1u) * B >= ctx.known_size) {
            do_readahead = false;
        }
        const size_t fetch_blocks = do_readahead ? 2u : 1u;
        uint8_t* scratch = get_scratch(fetch_blocks * B);
        size_t fetched1 = 0u;
        if (!fetch_and_populate(b1, fetch_blocks, scratch, &fetched1, do_readahead)) {
            const int64_t tail = read_uncached(handle, b1 * B, out + len0, len1);
            *out_handled = true;
            if (tail < 0) {
                return tail;
            }
            cache.record_read_end(uh, offset + len0 + static_cast<uint64_t>(tail), ctx.generation);
            return static_cast<int64_t>(len0) + tail;
        }
        const size_t to_copy1 = std::min<size_t>(len1, std::min<size_t>(fetched1, B));
        if (to_copy1 > 0u) {
            std::memcpy(out + len0, scratch, to_copy1);
        }
        cache.record_read_end(uh, offset + len0 + to_copy1, ctx.generation);
        *out_handled = true;
        return static_cast<int64_t>(len0 + to_copy1);
    }

    // b0 missed; check if b1 is already cached.
    size_t got1 = 0u;
    bool eof1 = false;
    const bool hit1 = cache.lookup_copy(uh, b1, 0u, out + len0, len1, &got1, &eof1);
    if (hit1) {
        uint8_t* scratch = get_scratch(B);
        size_t fetched0 = 0u;
        if (!fetch_and_populate(b0, 1u, scratch, &fetched0, /*is_readahead=*/false)) {
            return 0;  // Fall back cleanly to exact uncached read.
        }
        const size_t avail0 = std::min<size_t>(fetched0, B);
        const size_t to_copy0 = off0 >= avail0 ? 0u : std::min<size_t>(len0, avail0 - off0);
        if (to_copy0 > 0u) {
            std::memcpy(out, scratch + off0, to_copy0);
        }
        const size_t total = (to_copy0 < len0) ? to_copy0 : (len0 + got1);
        cache.record_read_end(uh, offset + total, ctx.generation);
        *out_handled = true;
        return static_cast<int64_t>(total);
    }

    // Both b0 and b1 missed: fetch both in one 256 KiB round-trip when transport allows it.
    if (cap >= 2u * B) {
        uint8_t* scratch = get_scratch(2u * B);
        size_t fetched = 0u;
        if (!fetch_and_populate(b0, 2u, scratch, &fetched, /*is_readahead=*/false)) {
            return 0;  // Fall back cleanly to exact uncached read.
        }
        const size_t to_copy = off0 >= fetched ? 0u : std::min<size_t>(len, fetched - off0);
        if (to_copy > 0u) {
            std::memcpy(out, scratch + off0, to_copy);
        }
        cache.record_read_end(uh, offset + to_copy, ctx.generation);
        *out_handled = true;
        return static_cast<int64_t>(to_copy);
    }

    // Transport capacity == B (< 2*B): fetch b0 then b1 separately.
    uint8_t* scratch = get_scratch(B);
    size_t fetched0 = 0u;
    if (!fetch_and_populate(b0, 1u, scratch, &fetched0, /*is_readahead=*/false)) {
        return 0;
    }
    const size_t avail0 = std::min<size_t>(fetched0, B);
    const size_t to_copy0 = off0 >= avail0 ? 0u : std::min<size_t>(len0, avail0 - off0);
    if (to_copy0 > 0u) {
        std::memcpy(out, scratch + off0, to_copy0);
    }
    if (to_copy0 < len0 || fetched0 < B) {
        cache.record_read_end(uh, offset + to_copy0, ctx.generation);
        *out_handled = true;
        return static_cast<int64_t>(to_copy0);
    }
    size_t fetched1 = 0u;
    if (!fetch_and_populate(b1, 1u, scratch, &fetched1, /*is_readahead=*/false)) {
        const int64_t tail = read_uncached(handle, b1 * B, out + len0, len1);
        *out_handled = true;
        if (tail < 0) {
            return tail;
        }
        cache.record_read_end(uh, offset + len0 + static_cast<uint64_t>(tail), ctx.generation);
        return static_cast<int64_t>(len0) + tail;
    }
    const size_t to_copy1 = std::min<size_t>(len1, std::min<size_t>(fetched1, B));
    if (to_copy1 > 0u) {
        std::memcpy(out + len0, scratch, to_copy1);
    }
    cache.record_read_end(uh, offset + len0 + to_copy1, ctx.generation);
    *out_handled = true;
    return static_cast<int64_t>(len0 + to_copy1);
}

bool HttpfsMailboxClient::try_read_cache_hit_only(HttpfsBlockCache& cache,
                                                  int32_t handle,
                                                  uint64_t offset,
                                                  uint8_t* out,
                                                  size_t len,
                                                  int64_t* out_got) {
    if (handle < 0 || out == nullptr || len == 0u) {
        return false;
    }
    const size_t B = cache.block_bytes();
    if (len > std::numeric_limits<uint64_t>::max() - offset) {
        return false;
    }
    const uint64_t b0 = offset / B;
    const uint64_t b1 = (offset + len - 1u) / B;
    if (b1 - b0 > 1u) {
        return false;
    }
    const uint32_t uh = static_cast<uint32_t>(handle);
    if (!cache.is_handle_immutable(uh)) {
        return false;
    }

    const size_t off0 = static_cast<size_t>(offset - b0 * B);
    if (b0 == b1) {
        size_t copied = 0u;
        bool eof = false;
        if (!cache.lookup_copy(uh, b0, off0, out, len, &copied, &eof, /*count_miss=*/false)) {
            return false;
        }
        *out_got = static_cast<int64_t>(copied);
        return true;
    }

    const size_t len0 = B - off0;
    const size_t len1 = len - len0;
    if (!cache.contains(uh, b0)) {
        return false;
    }
    size_t got0 = 0u;
    bool eof0 = false;
    if (!cache.lookup_copy(uh, b0, off0, out, len0, &got0, &eof0, /*count_miss=*/false)) {
        return false;
    }
    if (got0 < len0) {
        *out_got = static_cast<int64_t>(got0);
        return true;
    }
    size_t got1 = 0u;
    bool eof1 = false;
    if (!cache.lookup_copy(uh, b1, 0u, out + len0, len1, &got1, &eof1, /*count_miss=*/false)) {
        return false;
    }
    *out_got = static_cast<int64_t>(len0 + got1);
    return true;
}

int64_t HttpfsMailboxClient::read(int32_t handle, uint64_t offset, void* dst, size_t len) {
    if (handle < 0) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }
    if (dst == nullptr) {
        return -1;
    }

    // R40: the direct backend (and a host responder) may write `dst` from the kernel.
    const HostWriteScope host_write(dst, len);
    io_timeline::FileReadScope timeline_scope;  // the per-second boot-report timeline (os/io_timeline.h)
    uint8_t* out = static_cast<uint8_t*>(dst);

    if (auto cache = acquire_block_cache(); cache != nullptr) {
        bool handled = false;
        const int64_t cached_res =
            read_via_block_cache(*cache, handle, offset, out, len, &handled);
        if (handled) {
            timeline_scope.done(cached_res);
            return cached_res;
        }
    }

    const int64_t total_read = read_uncached(handle, offset, out, len);
    timeline_scope.done(total_read);
    return total_read;
}

void HttpfsMailboxClient::readv(HttpfsReadvItem* items, size_t n) {
    if (items == nullptr || n == 0u) {
        return;
    }
    n = std::min(n, kHttpfsMaxReadv);
    std::array<std::optional<HostWriteScope>, kHttpfsMaxReadv> scopes;
    std::array<bool, kHttpfsMaxReadv> cached_hit{};

    if (auto cache = acquire_block_cache(); cache != nullptr) {
        int64_t cached_bytes = 0;
        std::optional<io_timeline::FileReadScope> cached_scope;
        for (size_t i = 0; i < n; ++i) {
            if (items[i].handle >= 0 && items[i].dst != nullptr && items[i].len > 0u) {
                scopes[i].emplace(items[i].dst, items[i].len);
                int64_t got = -1;
                if (try_read_cache_hit_only(*cache, items[i].handle, items[i].offset,
                                            static_cast<uint8_t*>(items[i].dst), items[i].len,
                                            &got)) {
                    if (!cached_scope.has_value()) {
                        cached_scope.emplace();
                    }
                    items[i].result = got;
                    cached_hit[i] = true;
                    cached_bytes += got;
                }
            }
        }
        if (cached_scope.has_value()) {
            cached_scope->done(cached_bytes);
        }
    }

    size_t rem_indices[kHttpfsMaxReadv]{};
    size_t rem_count = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (!cached_hit[i]) {
            rem_indices[rem_count++] = i;
        }
    }

    bool batched = false;
    if (supports_readv() && rem_count >= 2u) {
        const size_t cap = direct_chunk_capacity(direct_);
        batched = true;
        for (size_t k = 0; k < rem_count; ++k) {
            const HttpfsReadvItem& it = items[rem_indices[k]];
            batched = batched && it.handle >= 0 && it.dst != nullptr && it.len > 0u &&
                      it.len <= cap;
        }
        if (batched) {
            HttpfsReadvItem batch[kHttpfsMaxReadv];
            for (size_t k = 0; k < rem_count; ++k) {
                const size_t idx = rem_indices[k];
                items[idx].result = -1;
                if (!scopes[idx].has_value()) {
                    scopes[idx].emplace(items[idx].dst, items[idx].len);  // R40, as in read()
                }
                batch[k] = items[idx];
            }
            io_timeline::FileReadScope timeline_scope;
            {
                reader_epochs::OfflineScope offline;
                batched = direct_.readv(batch, rem_count);
            }
            if (batched) {
                int64_t batch_bytes = 0;
                bool any_ok = false;
                for (size_t k = 0; k < rem_count; ++k) {
                    const size_t idx = rem_indices[k];
                    items[idx].result = batch[k].result;
                    if (batch[k].result >= 0) {
                        batch_bytes += batch[k].result;
                        any_ok = true;
                    }
                }
                timeline_scope.done(any_ok ? batch_bytes : -1);
            } else {
                timeline_scope.done(-1);
            }
        }
    }
    for (size_t k = 0; k < rem_count; ++k) {
        const size_t i = rem_indices[k];
        if (!batched || items[i].result < 0) {
            items[i].result = read(items[i].handle, items[i].offset, items[i].dst, items[i].len);
        }
    }
}

int64_t HttpfsMailboxClient::read_chunk(int32_t handle,
                                        uint64_t offset,
                                        uint8_t* dst,
                                        size_t remaining,
                                        size_t* asked,
                                        bool* retryable) {
    *retryable = false;
    if (direct_mode_) {
        const size_t cap = direct_chunk_capacity(direct_);
        const size_t chunk = std::min(remaining, cap);
        *asked = chunk;
        if (!direct_.read) {
            return -1;
        }
        int64_t n = 0;
        if (direct_.concurrent) {
            reader_epochs::OfflineScope offline;
            n = direct_.read(handle, offset, dst, chunk);
        } else {
            std::lock_guard<HttpfsFairMutex> lock(mutex_);
            reader_epochs::OfflineScope offline;
            n = direct_.read(handle, offset, dst, chunk);
        }
        if (n < 0) {
            *retryable = true;
            return n;
        }
        return static_cast<uint64_t>(n) > chunk ? -1 : n;
    }

    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    const size_t cap = effective_capacity_locked();
    if (cap == 0) {
        return -1;
    }
    const size_t chunk = std::min(remaining, cap);
    *asked = chunk;

    mailbox_->op = static_cast<uint32_t>(HttpfsOp::Read);
    mailbox_->handle = handle;
    mailbox_->offset = offset;
    mailbox_->length = static_cast<uint64_t>(chunk);
    mailbox_->result = -1;

    int64_t chunk_res = -1;
    const HttpfsStatus status = execute_roundtrip_locked(chunk_res);

    if (status != HttpfsStatus::ResponseReady || chunk_res < 0 ||
        static_cast<uint64_t>(chunk_res) > chunk) {
        std::atomic_ref<int32_t> status_ref(mailbox_->status);
        if (status != HttpfsStatus::Shutdown) {
            status_ref.store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
            futex_wake_one_value(mailbox_->status);
        }
        *retryable = status != HttpfsStatus::Shutdown && chunk_res < 0;
        return chunk_res < 0 ? chunk_res : -1;
    }

    const size_t got = static_cast<size_t>(chunk_res);
    if (got > 0) {
        std::memcpy(dst, mailbox_->payload, got);
    }

    std::atomic_ref<int32_t> status_ref(mailbox_->status);
    status_ref.store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
    futex_wake_one_value(mailbox_->status);
    return chunk_res;
}

bool HttpfsMailboxClient::close(int32_t handle) {
    if (handle < 0) {
        return false;
    }
    if (auto cache = acquire_block_cache(); cache != nullptr) {
        (void)cache->invalidate_handle(static_cast<uint32_t>(handle));
    }

    if (direct_mode_) {
        if (!direct_.close) {
            return false;
        }
        if (direct_.concurrent) {
            reader_epochs::OfflineScope offline;
            return direct_.close(handle);
        }
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
        reader_epochs::OfflineScope offline;
        return direct_.close(handle);
    }

    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    if (mailbox_ == nullptr) {
        return false;
    }

    mailbox_->op = static_cast<uint32_t>(HttpfsOp::Close);
    mailbox_->handle = handle;
    mailbox_->offset = 0;
    mailbox_->length = 0;
    mailbox_->result = -1;

    int64_t result = -1;
    const HttpfsStatus status = execute_roundtrip_locked(result);

    std::atomic_ref<int32_t> status_ref(mailbox_->status);
    if (status != HttpfsStatus::Shutdown) {
        status_ref.store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
        futex_wake_one_value(mailbox_->status);
    }

    return status == HttpfsStatus::ResponseReady && result >= 0;
}

int64_t HttpfsMailboxClient::stat(std::string_view rel_path) {
    if (direct_mode_) {
        if (rel_path.empty()) {
            return -22;
        }
        if (!direct_.stat) {
            return -38;
        }
        if (direct_.concurrent) {
            reader_epochs::OfflineScope offline;
            return direct_.stat(rel_path);
        }
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
        reader_epochs::OfflineScope offline;
        return direct_.stat(rel_path);
    }

    std::lock_guard<HttpfsFairMutex> lock(mutex_);
    if (mailbox_ == nullptr || rel_path.empty()) {
        return -22;
    }

    const size_t cap = effective_capacity_locked();
    if (rel_path.size() > cap) {
        return -22;
    }

    mailbox_->op = static_cast<uint32_t>(HttpfsOp::Stat);
    mailbox_->handle = -1;
    mailbox_->offset = 0;
    mailbox_->length = static_cast<uint64_t>(rel_path.size());
    mailbox_->result = -1;
    std::memcpy(mailbox_->payload, rel_path.data(), rel_path.size());

    int64_t result = -1;
    const HttpfsStatus status = execute_roundtrip_locked(result);

    std::atomic_ref<int32_t> status_ref(mailbox_->status);
    if (status != HttpfsStatus::Shutdown) {
        status_ref.store(static_cast<int32_t>(HttpfsStatus::Idle), std::memory_order_release);
        futex_wake_one_value(mailbox_->status);
    }

    if (status != HttpfsStatus::ResponseReady || result < 0) {
        return result < 0 ? result : -1;
    }
    return result;
}

}  // namespace playgta6::os
