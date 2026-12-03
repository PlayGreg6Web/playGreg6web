#include "os/httpfs_mailbox.h"
#include "os/futex_wait.h"
#include "os/io_timeline.h"
#include "os/vmem.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <optional>
#include <thread>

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
    : mailbox_(mailbox), responder_(std::move(responder)) {}

HttpfsMailboxClient::HttpfsMailboxClient(HttpfsDirectBackend backend)
    : direct_(std::move(backend)), direct_mode_(true) {}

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
    while (cur == static_cast<int32_t>(HttpfsStatus::Idle) ||
           cur == static_cast<int32_t>(HttpfsStatus::ResponseReady) ||
           cur == static_cast<int32_t>(HttpfsStatus::Error)) {
        futex_wait_value(mailbox.status, cur);
        cur = status_ref.load(std::memory_order_acquire);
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
        responder_(*mailbox_);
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
    while (cur == static_cast<int32_t>(HttpfsStatus::RequestReady)) {
        futex_wait_value(mailbox_->status, static_cast<int32_t>(HttpfsStatus::RequestReady));
        cur = status_ref.load(std::memory_order_acquire);
    }

    out_result = mailbox_->result;
    return static_cast<HttpfsStatus>(cur);
}

int32_t HttpfsMailboxClient::open(std::string_view rel_path) {
    if (direct_mode_) {
        if (rel_path.empty() || !direct_.open) {
            return -1;
        }
        if (direct_.concurrent) {
            const int32_t handle = direct_.open(rel_path);
            return handle < 0 ? -1 : handle;
        }
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
        const int32_t handle = direct_.open(rel_path);
        return handle < 0 ? -1 : handle;
    }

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

    if (status != HttpfsStatus::ResponseReady || result < 0) {
        return -1;
    }
    return static_cast<int32_t>(result);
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
                if (policy.sleep) {
                    policy.sleep(backoff);
                } else if (backoff > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(backoff));
                }
                backoff = std::min<uint32_t>(backoff * 2, 1000);
                retried_chunks_.fetch_add(1, std::memory_order_relaxed);
                retryable = false;
                got_or_error = read_chunk(handle, cur_offset, out, remaining, &asked, &retryable);
            }
        }
        if (got_or_error < 0) {
            timeline_scope.done(got_or_error);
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

    timeline_scope.done(total_read);
    return total_read;
}

void HttpfsMailboxClient::readv(HttpfsReadvItem* items, size_t n) {
    n = std::min(n, kHttpfsMaxReadv);
    std::array<std::optional<HostWriteScope>, kHttpfsMaxReadv> scopes;
    bool batched = false;
    if (supports_readv() && n >= 2) {
        const size_t cap = direct_chunk_capacity(direct_);
        batched = true;
        for (size_t i = 0; i < n; ++i) {
            batched = batched && items[i].handle >= 0 && items[i].dst != nullptr && items[i].len > 0 &&
                      items[i].len <= cap;
        }
        if (batched) {
            for (size_t i = 0; i < n; ++i) {
                items[i].result = -1;
                scopes[i].emplace(items[i].dst, items[i].len);  // R40, as in read()
            }
            batched = direct_.readv(items, n);
        }
    }
    for (size_t i = 0; i < n; ++i) {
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
            n = direct_.read(handle, offset, dst, chunk);
        } else {
            std::lock_guard<HttpfsFairMutex> lock(mutex_);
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

    if (direct_mode_) {
        if (!direct_.close) {
            return false;
        }
        if (direct_.concurrent) {
            return direct_.close(handle);
        }
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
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
            return direct_.stat(rel_path);
        }
        std::lock_guard<HttpfsFairMutex> lock(mutex_);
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
