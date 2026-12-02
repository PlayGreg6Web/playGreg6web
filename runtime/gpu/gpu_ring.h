#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
#include <emscripten/threading.h>
#endif

#include "abi/playgta6_abi.h"

namespace playgta6::gpu {

// Magic "GPUR" (0x47505552) matching web/workers/gpu_ring.js.
inline constexpr uint32_t kGpuRingMagic = 0x47505552u;
inline constexpr uint32_t kGpuRingVersion = 1u;
inline constexpr size_t kGpuRingHeaderBytes = 64u;
inline constexpr size_t kGpuRingDefaultBatchMaxPackets = 256u;

constexpr bool is_power_of_two(uint32_t value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

enum class RingWaitResult : uint8_t {
    Ok = 0,
    TimedOut = 1,
    Invalid = 2,
    TooLarge = 3,
};

namespace detail {

inline void gpu_ring_cpu_pause() noexcept {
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

inline bool is_header_aligned(const void* memory) noexcept {
    return (reinterpret_cast<uintptr_t>(memory) % alignof(uint32_t)) == 0u;
}

// Loads READ_POS before WRITE_POS (matching web/workers/gpu_ring.js) so concurrent SPSC progress
// or external observers never compute a wrapped ~4 GiB difference when the consumer advances
// between loads. Clamps corrupt/stale deltas to [0, capacity].
inline uint32_t clamp_available_bytes(uint32_t raw_avail, uint32_t capacity) noexcept {
    if (raw_avail <= capacity) {
        return raw_avail;
    }
    return raw_avail > 0x80000000u ? 0u : capacity;
}

}  // namespace detail

// Fixed 64-byte shared control header placed at byte offset 0 of a SharedArrayBuffer
// or shared linear memory region, immediately followed by `capacity_bytes` of ring data.
struct GpuRingHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t capacity_bytes;
    uint32_t reserved0;
    std::atomic<uint32_t> write_pos;
    std::atomic<uint32_t> read_pos;
    std::atomic<uint32_t> dropped_packets;
    std::atomic<uint32_t> notify_seq;
    uint32_t padding[8];
};

static_assert(sizeof(std::atomic<uint32_t>) == 4, "std::atomic<uint32_t> must be 4 bytes");
static_assert(sizeof(GpuRingHeader) == kGpuRingHeaderBytes, "GpuRingHeader layout must stay 64 bytes");
static_assert(offsetof(GpuRingHeader, magic) == 0, "GpuRingHeader::magic offset mismatch");
static_assert(offsetof(GpuRingHeader, version) == 4, "GpuRingHeader::version offset mismatch");
static_assert(offsetof(GpuRingHeader, capacity_bytes) == 8, "GpuRingHeader::capacity_bytes offset mismatch");
static_assert(offsetof(GpuRingHeader, reserved0) == 12, "GpuRingHeader::reserved0 offset mismatch");
static_assert(offsetof(GpuRingHeader, write_pos) == 16, "GpuRingHeader::write_pos offset mismatch");
static_assert(offsetof(GpuRingHeader, read_pos) == 20, "GpuRingHeader::read_pos offset mismatch");
static_assert(offsetof(GpuRingHeader, dropped_packets) == 24, "GpuRingHeader::dropped_packets offset mismatch");
static_assert(offsetof(GpuRingHeader, notify_seq) == 28, "GpuRingHeader::notify_seq offset mismatch");
static_assert(offsetof(GpuRingHeader, padding) == 32, "GpuRingHeader::padding offset mismatch");

inline size_t gpu_ring_total_bytes(uint32_t capacity_bytes) noexcept {
    return kGpuRingHeaderBytes + static_cast<size_t>(capacity_bytes);
}

inline bool validate_gpu_ring_header(const GpuRingHeader* header) noexcept {
    if (header == nullptr) {
        return false;
    }
    return header->magic == kGpuRingMagic &&
           header->version == kGpuRingVersion &&
           is_power_of_two(header->capacity_bytes);
}

inline bool init_gpu_ring_header(GpuRingHeader* header, uint32_t capacity_bytes) noexcept {
    if (header == nullptr || !is_power_of_two(capacity_bytes)) {
        return false;
    }
    std::memset(static_cast<void*>(header), 0, sizeof(GpuRingHeader));
    auto* initialized = new (header) GpuRingHeader();
    initialized->version = kGpuRingVersion;
    initialized->capacity_bytes = capacity_bytes;
    initialized->reserved0 = 0u;
    initialized->write_pos.store(0u, std::memory_order_relaxed);
    initialized->read_pos.store(0u, std::memory_order_relaxed);
    initialized->dropped_packets.store(0u, std::memory_order_relaxed);
    initialized->notify_seq.store(0u, std::memory_order_relaxed);
    for (uint32_t& pad : initialized->padding) {
        pad = 0u;
    }
    std::atomic_thread_fence(std::memory_order_release);
    initialized->magic = kGpuRingMagic;
    return true;
}

inline bool init_gpu_ring_memory(void* memory, size_t total_bytes) noexcept {
    if (memory == nullptr || !detail::is_header_aligned(memory) || total_bytes <= kGpuRingHeaderBytes) {
        return false;
    }
    const size_t data_bytes = total_bytes - kGpuRingHeaderBytes;
    if (data_bytes > 0x80000000u) {
        return false;
    }
    const auto capacity_bytes = static_cast<uint32_t>(data_bytes);
    if (!is_power_of_two(capacity_bytes)) {
        return false;
    }
    return init_gpu_ring_header(static_cast<GpuRingHeader*>(memory), capacity_bytes);
}

inline uint32_t snapshot_gpu_ring_available_bytes(const GpuRingHeader* header, uint32_t capacity) noexcept {
    if (header == nullptr || capacity == 0u) {
        return 0u;
    }
    uint32_t r = header->read_pos.load(std::memory_order_acquire);
    uint32_t w = header->write_pos.load(std::memory_order_acquire);
    uint32_t avail = static_cast<uint32_t>(w - r);
    if (avail > capacity) {
        for (int attempt = 0; attempt < 2 && avail > capacity; ++attempt) {
            r = header->read_pos.load(std::memory_order_acquire);
            w = header->write_pos.load(std::memory_order_acquire);
            avail = static_cast<uint32_t>(w - r);
        }
        avail = detail::clamp_available_bytes(avail, capacity);
    }
    return avail;
}

// Lock-free Single-Producer side of the SPSC GPU command ring buffer.
class GpuRingWriter {
public:
    class BatchScope {
    public:
        explicit BatchScope(GpuRingWriter& writer, bool notify_on_commit = true) noexcept
            : writer_(&writer), notify_on_commit_(notify_on_commit), active_(writer.begin_batch()) {}
        ~BatchScope() noexcept {
            if (active_) {
                (void)writer_->commit_batch(notify_on_commit_);
            }
        }
        BatchScope(const BatchScope&) = delete;
        BatchScope& operator=(const BatchScope&) = delete;

        bool active() const noexcept { return active_; }

        uint32_t commit(bool notify = true) noexcept {
            if (!active_) {
                return 0u;
            }
            active_ = false;
            return writer_->commit_batch(notify);
        }

        void abort() noexcept {
            if (!active_) {
                return;
            }
            active_ = false;
            writer_->abort_batch();
        }

    private:
        GpuRingWriter* writer_;
        bool notify_on_commit_;
        bool active_;
    };

    GpuRingWriter() = default;

    GpuRingWriter(GpuRingHeader* header, uint8_t* data) noexcept {
        if (validate_gpu_ring_header(header) && detail::is_header_aligned(header) && data != nullptr) {
            header_ = header;
            data_ = data;
            capacity_ = header->capacity_bytes;
            mask_ = capacity_ - 1u;
            expected_write_pos_ = header->write_pos.load(std::memory_order_relaxed);
            cached_read_pos_ = header->read_pos.load(std::memory_order_acquire);
        }
    }

    static GpuRingWriter init_in_place(void* memory, size_t total_bytes) noexcept {
        if (!init_gpu_ring_memory(memory, total_bytes)) {
            return {};
        }
        auto* base = static_cast<uint8_t*>(memory);
        return GpuRingWriter(
            reinterpret_cast<GpuRingHeader*>(base),
            base + kGpuRingHeaderBytes);
    }

    static GpuRingWriter attach(void* memory, size_t total_bytes) noexcept {
        if (memory == nullptr || !detail::is_header_aligned(memory) || total_bytes < kGpuRingHeaderBytes) {
            return {};
        }
        auto* base = static_cast<uint8_t*>(memory);
        auto* header = reinterpret_cast<GpuRingHeader*>(base);
        if (!validate_gpu_ring_header(header)) {
            return {};
        }
        if (total_bytes < gpu_ring_total_bytes(header->capacity_bytes)) {
            return {};
        }
        return GpuRingWriter(header, base + kGpuRingHeaderBytes);
    }

    bool valid() const noexcept { return header_ != nullptr && data_ != nullptr; }
    uint32_t capacity_bytes() const noexcept { return capacity_; }
    GpuRingHeader* header() const noexcept { return header_; }
    uint8_t* data() const noexcept { return data_; }
    bool in_batch() const noexcept { return in_batch_; }

    uint32_t batch_pending_bytes() const noexcept {
        return in_batch_ ? static_cast<uint32_t>(batch_write_pos_ - batch_base_write_pos_) : 0u;
    }

    uint64_t notify_count() const noexcept { return notify_count_; }
    uint64_t backpressure_waits() const noexcept { return backpressure_waits_; }
    uint64_t backpressure_timeouts() const noexcept { return backpressure_timeouts_; }

    uint32_t write_pos() const noexcept {
        return valid() ? header_->write_pos.load(std::memory_order_relaxed) : 0u;
    }

    uint32_t read_pos() const noexcept {
        return valid() ? header_->read_pos.load(std::memory_order_acquire) : 0u;
    }

    uint32_t available_bytes() const noexcept {
        if (!valid()) {
            return 0u;
        }
        return snapshot_gpu_ring_available_bytes(header_, capacity_);
    }

    uint32_t free_bytes() const noexcept {
        if (!valid()) {
            return 0u;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_acquire);
        const uint32_t w = in_batch_ ? batch_write_pos_ : header_->write_pos.load(std::memory_order_relaxed);
        const uint32_t used = detail::clamp_available_bytes(static_cast<uint32_t>(w - r), capacity_);
        return used >= capacity_ ? 0u : (capacity_ - used);
    }

    uint32_t dropped_packets() const noexcept {
        return valid() ? header_->dropped_packets.load(std::memory_order_relaxed) : 0u;
    }

    uint32_t notify_seq() const noexcept {
        return valid() ? header_->notify_seq.load(std::memory_order_relaxed) : 0u;
    }

    // Publishes a consumer wakeup notification on NOTIFY_SEQ (paired with notify=false writes
    // or coalesced batches). Matches web/workers/gpu_ring.js notifyConsumer().
    void notify_consumer() noexcept {
        if (!valid()) {
            return;
        }
        unnotified_writes_ = false;
        header_->notify_seq.fetch_add(1u, std::memory_order_release);
        header_->notify_seq.notify_one();
        ++notify_count_;
    }

    // Emits a single coalesced consumer notification if any notify=false writes or commits
    // are pending; no-op with zero syscalls otherwise.
    bool flush_notifications() noexcept {
        if (!valid() || !unnotified_writes_) {
            return false;
        }
        notify_consumer();
        return true;
    }

    // Begins a zero-alloc staging batch: subsequent writes copy directly into the ring without
    // per-packet atomic stores to write_pos or notify_seq until commit_batch().
    bool begin_batch() noexcept {
        if (!valid() || in_batch_) {
            return false;
        }
        const uint32_t w = header_->write_pos.load(std::memory_order_relaxed);
        if (w != expected_write_pos_) {
            cached_read_pos_ = header_->read_pos.load(std::memory_order_acquire);
            expected_write_pos_ = w;
        }
        batch_base_write_pos_ = w;
        batch_write_pos_ = w;
        in_batch_ = true;
        return true;
    }

    // Publishes all bytes staged since begin_batch() with a single release store to write_pos
    // and (when notify=true) a single coalesced NOTIFY_SEQ increment + atomic notify.
    uint32_t commit_batch(bool notify = true) noexcept {
        if (!valid() || !in_batch_) {
            return 0u;
        }
        const uint32_t committed = static_cast<uint32_t>(batch_write_pos_ - batch_base_write_pos_);
        in_batch_ = false;
        if (committed == 0u) {
            if (notify && unnotified_writes_) {
                notify_consumer();
            }
            return 0u;
        }
        expected_write_pos_ = batch_write_pos_;
        header_->write_pos.store(batch_write_pos_, std::memory_order_release);
        if (notify) {
            notify_consumer();
        } else {
            unnotified_writes_ = true;
        }
        return committed;
    }

    // Discards all bytes staged since begin_batch() without exposing them to the consumer.
    void abort_batch() noexcept {
        if (!in_batch_) {
            return;
        }
        in_batch_ = false;
        batch_write_pos_ = batch_base_write_pos_;
    }

    // Bounded backpressure wait until at least `required_bytes` are free in the ring.
    // Never deadlocks: wakes on consumer READ_POS updates, enforces `timeout`, and rejects
    // requests that exceed available capacity (including uncommitted batch bytes).
    RingWaitResult wait_for_space(size_t required_bytes, std::chrono::milliseconds timeout) noexcept {
        if (!valid()) {
            return RingWaitResult::Invalid;
        }
        if (required_bytes == 0u) {
            return RingWaitResult::Ok;
        }
        const uint32_t staged = batch_pending_bytes();
        if (required_bytes > capacity_ || required_bytes > static_cast<size_t>(capacity_ - staged)) {
            return RingWaitResult::TooLarge;
        }
        uint32_t w = 0u;
        if (reserve_space(required_bytes, &w)) {
            return RingWaitResult::Ok;
        }
        // Wake a potentially sleeping consumer before blocking on backpressure.
        if (unnotified_writes_) {
            notify_consumer();
        }
        ++backpressure_waits_;
        if (timeout.count() <= 0) {
            ++backpressure_timeouts_;
            return RingWaitResult::TimedOut;
        }

        const auto deadline = std::chrono::steady_clock::now() + timeout;
        uint32_t sleep_us = 100u;
        uint32_t yield_iters = 0u;
        for (;;) {
            for (int spin = 0; spin < 16; ++spin) {
                detail::gpu_ring_cpu_pause();
                if (reserve_space(required_bytes, &w)) {
                    return RingWaitResult::Ok;
                }
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                ++backpressure_timeouts_;
                return RingWaitResult::TimedOut;
            }
            const auto remaining_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
            if (remaining_ns <= 0) {
                ++backpressure_timeouts_;
                return RingWaitResult::TimedOut;
            }
#if defined(__EMSCRIPTEN__) && defined(__wasm_atomics__)
            if (!emscripten_is_main_browser_thread()) {
                const uint32_t observed_r = header_->read_pos.load(std::memory_order_acquire);
                cached_read_pos_ = observed_r;
                if (reserve_space(required_bytes, &w)) {
                    return RingWaitResult::Ok;
                }
                constexpr int64_t kMaxWaitSliceNs = 4'000'000LL;  // 4 ms bounded slice
                const int64_t slice_ns = remaining_ns < kMaxWaitSliceNs ? remaining_ns : kMaxWaitSliceNs;
                (void)__builtin_wasm_memory_atomic_wait32(
                    reinterpret_cast<int32_t*>(&header_->read_pos),
                    static_cast<int32_t>(observed_r),
                    slice_ns);
                if (reserve_space(required_bytes, &w)) {
                    return RingWaitResult::Ok;
                }
                continue;
            }
#endif
            if (yield_iters < 4u) {
                ++yield_iters;
                std::this_thread::yield();
            } else {
                const int64_t slice_us = std::min<int64_t>(
                    static_cast<int64_t>(sleep_us),
                    std::max<int64_t>(1, remaining_ns / 1000));
                std::this_thread::sleep_for(std::chrono::microseconds(slice_us));
                sleep_us = std::min<uint32_t>(sleep_us * 2u, 2000u);
            }
            if (reserve_space(required_bytes, &w)) {
                return RingWaitResult::Ok;
            }
        }
    }

    // All-or-nothing byte write. Returns false (and increments dropped_packets) without
    // modifying write_pos or ring data when there is insufficient free space.
    bool write_bytes(const void* src, size_t len, bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (len == 0u) {
            return true;
        }
        if (src == nullptr) {
            return false;
        }
        if (len > capacity_) {
            note_drop();
            return false;
        }

        uint32_t w = 0u;
        if (!reserve_space(len, &w)) {
            note_drop();
            return false;
        }

        copy_in(w, static_cast<const uint8_t*>(src), len);
        publish_write(static_cast<uint32_t>(w + static_cast<uint32_t>(len)), notify);
        return true;
    }

    bool write_bytes_wait(
        const void* src,
        size_t len,
        std::chrono::milliseconds timeout,
        bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (len == 0u) {
            return true;
        }
        if (src == nullptr) {
            return false;
        }
        if (wait_for_space(len, timeout) != RingWaitResult::Ok) {
            note_drop();
            return false;
        }
        return write_bytes(src, len, notify);
    }

    // Writes a framed GpuPacketHeader + payload atomically without splitting across full
    // backpressure or allocating temporary buffers.
    bool write_packet(
        GpuOpcode opcode,
        const void* payload,
        uint32_t payload_bytes,
        uint16_t flags = 0u,
        bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (payload_bytes > 0u && payload == nullptr) {
            return false;
        }
        const uint64_t total_len64 =
            static_cast<uint64_t>(sizeof(GpuPacketHeader)) + static_cast<uint64_t>(payload_bytes);
        if (total_len64 > capacity_) {
            note_drop();
            return false;
        }

        const auto total_len = static_cast<uint32_t>(total_len64);
        uint32_t w = 0u;
        if (!reserve_space(total_len, &w)) {
            note_drop();
            return false;
        }

        write_packet_at(w, opcode, payload, payload_bytes, flags);
        publish_write(static_cast<uint32_t>(w + total_len), notify);
        return true;
    }

    bool write_packet_wait(
        GpuOpcode opcode,
        const void* payload,
        uint32_t payload_bytes,
        std::chrono::milliseconds timeout,
        uint16_t flags = 0u,
        bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (payload_bytes > 0u && payload == nullptr) {
            return false;
        }
        const uint64_t total_len64 =
            static_cast<uint64_t>(sizeof(GpuPacketHeader)) + static_cast<uint64_t>(payload_bytes);
        if (total_len64 > capacity_) {
            note_drop();
            return false;
        }
        const auto total_len = static_cast<uint32_t>(total_len64);
        if (wait_for_space(total_len, timeout) != RingWaitResult::Ok) {
            note_drop();
            return false;
        }
        uint32_t w = 0u;
        if (!reserve_space(total_len, &w)) {
            note_drop();
            return false;
        }
        write_packet_at(w, opcode, payload, payload_bytes, flags);
        publish_write(static_cast<uint32_t>(w + total_len), notify);
        return true;
    }

    // Validates packet framing across `stream` and writes the whole stream atomically.
    bool write_packet_stream(const uint8_t* stream, size_t stream_bytes, bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (stream_bytes == 0u) {
            return true;
        }
        if (stream == nullptr || !validate_packet_stream(stream, stream_bytes)) {
            return false;
        }
        return write_bytes(stream, stream_bytes, notify);
    }

    bool write_packet_stream_wait(
        const uint8_t* stream,
        size_t stream_bytes,
        std::chrono::milliseconds timeout,
        bool notify = true) noexcept {
        if (!valid()) {
            return false;
        }
        if (stream_bytes == 0u) {
            return true;
        }
        if (stream == nullptr || !validate_packet_stream(stream, stream_bytes)) {
            return false;
        }
        return write_bytes_wait(stream, stream_bytes, timeout, notify);
    }

private:
    static bool validate_packet_stream(const uint8_t* stream, size_t stream_bytes) noexcept {
        size_t offset = 0u;
        while (offset < stream_bytes) {
            if (stream_bytes - offset < sizeof(GpuPacketHeader)) {
                return false;
            }
            GpuPacketHeader pkt_header{};
            std::memcpy(&pkt_header, stream + offset, sizeof(pkt_header));
            offset += sizeof(pkt_header);
            if (pkt_header.payload_bytes > stream_bytes - offset) {
                return false;
            }
            offset += pkt_header.payload_bytes;
        }
        return true;
    }

    void write_packet_at(
        uint32_t w,
        GpuOpcode opcode,
        const void* payload,
        uint32_t payload_bytes,
        uint16_t flags) noexcept {
        const GpuPacketHeader pkt_header{
            static_cast<uint16_t>(opcode),
            flags,
            payload_bytes,
        };
        const uint32_t total_len = static_cast<uint32_t>(sizeof(pkt_header)) + payload_bytes;
        const uint32_t offset = w & mask_;
        if (static_cast<size_t>(offset) + static_cast<size_t>(total_len) <= static_cast<size_t>(capacity_)) {
            std::memcpy(data_ + offset, &pkt_header, sizeof(pkt_header));
            if (payload_bytes > 0u) {
                std::memcpy(data_ + offset + sizeof(pkt_header), payload, payload_bytes);
            }
        } else {
            copy_in(w, reinterpret_cast<const uint8_t*>(&pkt_header), sizeof(pkt_header));
            if (payload_bytes > 0u) {
                copy_in(
                    static_cast<uint32_t>(w + static_cast<uint32_t>(sizeof(pkt_header))),
                    static_cast<const uint8_t*>(payload),
                    payload_bytes);
            }
        }
    }

    bool reserve_space(size_t len, uint32_t* out_w) noexcept {
        const uint32_t w = in_batch_
                               ? batch_write_pos_
                               : header_->write_pos.load(std::memory_order_relaxed);
        const bool external_change = !in_batch_ && (w != expected_write_pos_);
        uint32_t used = static_cast<uint32_t>(w - cached_read_pos_);
        if (external_change || used > capacity_ || len > static_cast<size_t>(capacity_ - used)) {
            cached_read_pos_ = header_->read_pos.load(std::memory_order_acquire);
            used = static_cast<uint32_t>(w - cached_read_pos_);
            if (used > capacity_ || len > static_cast<size_t>(capacity_ - used)) {
                return false;
            }
        }
        *out_w = w;
        return true;
    }

    void publish_write(uint32_t new_w, bool notify) noexcept {
        if (in_batch_) {
            batch_write_pos_ = new_w;
            return;
        }
        expected_write_pos_ = new_w;
        header_->write_pos.store(new_w, std::memory_order_release);
        if (notify) {
            notify_consumer();
        } else {
            unnotified_writes_ = true;
        }
    }

    void note_drop() noexcept {
        header_->dropped_packets.fetch_add(1u, std::memory_order_relaxed);
    }

    void copy_in(uint32_t pos, const uint8_t* src, size_t len) noexcept {
        if (len == 0u) {
            return;
        }
        const uint32_t offset = pos & mask_;
        const size_t tail = static_cast<size_t>(capacity_ - offset);
        if (len <= tail) {
            std::memcpy(data_ + offset, src, len);
        } else {
            std::memcpy(data_ + offset, src, tail);
            std::memcpy(data_, src + tail, len - tail);
        }
    }

    GpuRingHeader* header_ = nullptr;
    uint8_t* data_ = nullptr;
    uint32_t capacity_ = 0u;
    uint32_t mask_ = 0u;
    uint32_t expected_write_pos_ = 0u;
    uint32_t cached_read_pos_ = 0u;
    uint32_t batch_base_write_pos_ = 0u;
    uint32_t batch_write_pos_ = 0u;
    bool in_batch_ = false;
    bool unnotified_writes_ = false;
    uint64_t notify_count_ = 0u;
    uint64_t backpressure_waits_ = 0u;
    uint64_t backpressure_timeouts_ = 0u;
};

// Lock-free Single-Consumer side of the SPSC GPU command ring buffer.
class GpuRingReader {
public:
    GpuRingReader() = default;

    GpuRingReader(GpuRingHeader* header, const uint8_t* data) noexcept {
        if (validate_gpu_ring_header(header) && detail::is_header_aligned(header) && data != nullptr) {
            header_ = header;
            data_ = data;
            capacity_ = header->capacity_bytes;
            mask_ = capacity_ - 1u;
            expected_read_pos_ = header->read_pos.load(std::memory_order_relaxed);
            cached_write_pos_ = header->write_pos.load(std::memory_order_acquire);
        }
    }

    static GpuRingReader attach(void* memory, size_t total_bytes) noexcept {
        if (memory == nullptr || !detail::is_header_aligned(memory) || total_bytes < kGpuRingHeaderBytes) {
            return {};
        }
        auto* base = static_cast<uint8_t*>(memory);
        auto* header = reinterpret_cast<GpuRingHeader*>(base);
        if (!validate_gpu_ring_header(header)) {
            return {};
        }
        if (total_bytes < gpu_ring_total_bytes(header->capacity_bytes)) {
            return {};
        }
        return GpuRingReader(header, base + kGpuRingHeaderBytes);
    }

    bool valid() const noexcept { return header_ != nullptr && data_ != nullptr; }
    uint32_t capacity_bytes() const noexcept { return capacity_; }
    GpuRingHeader* header() const noexcept { return header_; }
    const uint8_t* data() const noexcept { return data_; }

    uint32_t write_pos() const noexcept {
        return valid() ? header_->write_pos.load(std::memory_order_acquire) : 0u;
    }

    uint32_t read_pos() const noexcept {
        return valid() ? header_->read_pos.load(std::memory_order_relaxed) : 0u;
    }

    uint32_t available_bytes() const noexcept {
        if (!valid()) {
            return 0u;
        }
        return snapshot_gpu_ring_available_bytes(header_, capacity_);
    }

    uint32_t free_bytes() const noexcept {
        if (!valid()) {
            return 0u;
        }
        const uint32_t used = available_bytes();
        return used >= capacity_ ? 0u : (capacity_ - used);
    }

    uint32_t dropped_packets() const noexcept {
        return valid() ? header_->dropped_packets.load(std::memory_order_relaxed) : 0u;
    }

    uint32_t notify_seq() const noexcept {
        return valid() ? header_->notify_seq.load(std::memory_order_acquire) : 0u;
    }

    size_t read_bytes(void* dst, size_t max_len) noexcept {
        if (!valid() || max_len == 0u || dst == nullptr) {
            return 0u;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        cached_write_pos_ = header_->write_pos.load(std::memory_order_acquire);
        const uint32_t avail = detail::clamp_available_bytes(
            static_cast<uint32_t>(cached_write_pos_ - r), capacity_);
        const size_t to_read = std::min<size_t>(avail, max_len);
        if (to_read == 0u) {
            return 0u;
        }
        copy_out(r, static_cast<uint8_t*>(dst), to_read);
        publish_read(static_cast<uint32_t>(r + static_cast<uint32_t>(to_read)));
        return to_read;
    }

    bool read_exact(void* dst, size_t len) noexcept {
        if (!valid()) {
            return false;
        }
        if (len == 0u) {
            return true;
        }
        if (dst == nullptr || len > capacity_) {
            return false;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        const uint32_t avail = ensure_available(r, static_cast<uint64_t>(len));
        if (len > avail) {
            return false;
        }
        copy_out(r, static_cast<uint8_t*>(dst), len);
        publish_read(static_cast<uint32_t>(r + static_cast<uint32_t>(len)));
        return true;
    }

    // Reads a single complete framed GpuPacketHeader + payload. Returns false without
    // advancing read_pos if a complete packet is not yet available.
    bool read_packet(GpuPacketHeader& out_header, std::vector<uint8_t>& out_payload) {
        if (!valid()) {
            return false;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        uint32_t avail = ensure_available(r, sizeof(GpuPacketHeader));
        if (avail < sizeof(GpuPacketHeader)) {
            return false;
        }

        const uint32_t offset = r & mask_;
        GpuPacketHeader pkt_header{};
        if (static_cast<size_t>(offset) + sizeof(pkt_header) <= static_cast<size_t>(capacity_)) {
            std::memcpy(&pkt_header, data_ + offset, sizeof(pkt_header));
        } else {
            copy_out(r, reinterpret_cast<uint8_t*>(&pkt_header), sizeof(pkt_header));
        }
        const uint64_t total_len64 =
            static_cast<uint64_t>(sizeof(GpuPacketHeader)) +
            static_cast<uint64_t>(pkt_header.payload_bytes);
        if (total_len64 > capacity_) {
            return false;
        }
        if (total_len64 > avail) {
            avail = ensure_available(r, total_len64);
            if (total_len64 > avail) {
                return false;
            }
        }

        out_header = pkt_header;
        out_payload.resize(pkt_header.payload_bytes);
        if (pkt_header.payload_bytes > 0u) {
            if (static_cast<size_t>(offset) + static_cast<size_t>(total_len64) <= static_cast<size_t>(capacity_)) {
                std::memcpy(out_payload.data(), data_ + offset + sizeof(pkt_header), pkt_header.payload_bytes);
            } else {
                copy_out(
                    static_cast<uint32_t>(r + static_cast<uint32_t>(sizeof(pkt_header))),
                    out_payload.data(),
                    pkt_header.payload_bytes);
            }
        }

        publish_read(static_cast<uint32_t>(r + static_cast<uint32_t>(total_len64)));
        return true;
    }

    // Zero-alloc batched packet drain: scans up to `max_packets` complete framed packets,
    // invoking `cb(const GpuPacketHeader& hdr, const uint8_t* payload, bool wrapped)` with a
    // direct pointer into the ring for non-wrapping packets (or a reusable scratch buffer when a
    // packet straddles the wrap boundary), then publishes READ_POS + wakes the producer ONCE.
    // Returning false from `cb` stops cleanly after committing the current packet.
    template <typename Callback>
    size_t drain_packets(Callback&& cb, size_t max_packets = kGpuRingDefaultBatchMaxPackets) {
        if (!valid() || max_packets == 0u) {
            return 0u;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        cached_write_pos_ = header_->write_pos.load(std::memory_order_acquire);
        const uint32_t avail = detail::clamp_available_bytes(
            static_cast<uint32_t>(cached_write_pos_ - r), capacity_);
        if (avail < sizeof(GpuPacketHeader)) {
            return 0u;
        }

        uint32_t cursor = 0u;
        size_t packets = 0u;
        struct CommitGuard {
            GpuRingReader* self;
            uint32_t base_r;
            uint32_t* consumed;
            ~CommitGuard() noexcept {
                if (*consumed > 0u) {
                    self->publish_read(static_cast<uint32_t>(base_r + *consumed));
                }
            }
        } commit_guard{this, r, &cursor};

        while (packets < max_packets) {
            const uint32_t remaining = avail - cursor;
            if (remaining < sizeof(GpuPacketHeader)) {
                break;
            }
            const uint32_t pkt_pos = static_cast<uint32_t>(r + cursor);
            const uint32_t pkt_offset = pkt_pos & mask_;
            GpuPacketHeader pkt_header{};
            if (static_cast<size_t>(pkt_offset) + sizeof(pkt_header) <= static_cast<size_t>(capacity_)) {
                std::memcpy(&pkt_header, data_ + pkt_offset, sizeof(pkt_header));
            } else {
                copy_out(pkt_pos, reinterpret_cast<uint8_t*>(&pkt_header), sizeof(pkt_header));
            }
            const uint64_t total_len64 =
                static_cast<uint64_t>(sizeof(GpuPacketHeader)) +
                static_cast<uint64_t>(pkt_header.payload_bytes);
            if (total_len64 > remaining || total_len64 > capacity_) {
                break;
            }

            const uint8_t* payload_ptr = nullptr;
            bool wrapped = false;
            if (pkt_header.payload_bytes > 0u) {
                if (static_cast<size_t>(pkt_offset) + static_cast<size_t>(total_len64) <=
                    static_cast<size_t>(capacity_)) {
                    payload_ptr = data_ + pkt_offset + sizeof(pkt_header);
                } else {
                    wrapped = true;
                    if (scratch_.size() < pkt_header.payload_bytes) {
                        scratch_.resize(pkt_header.payload_bytes);
                    }
                    copy_out(
                        static_cast<uint32_t>(pkt_pos + static_cast<uint32_t>(sizeof(pkt_header))),
                        scratch_.data(),
                        pkt_header.payload_bytes);
                    payload_ptr = scratch_.data();
                }
            } else if (static_cast<size_t>(pkt_offset) + sizeof(pkt_header) > static_cast<size_t>(capacity_)) {
                wrapped = true;
            }

            bool keep_going = true;
            if constexpr (std::is_convertible_v<decltype(cb(pkt_header, payload_ptr, wrapped)), bool>) {
                keep_going = static_cast<bool>(cb(pkt_header, payload_ptr, wrapped));
            } else {
                cb(pkt_header, payload_ptr, wrapped);
            }
            cursor += static_cast<uint32_t>(total_len64);
            ++packets;
            if (!keep_going) {
                break;
            }
        }

        return packets;
    }

    size_t drain_all(std::vector<uint8_t>& out) {
        if (!valid()) {
            return 0u;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        cached_write_pos_ = header_->write_pos.load(std::memory_order_acquire);
        const uint32_t avail = detail::clamp_available_bytes(
            static_cast<uint32_t>(cached_write_pos_ - r), capacity_);
        if (avail == 0u) {
            return 0u;
        }
        const size_t prev_size = out.size();
        out.resize(prev_size + avail);
        copy_out(r, out.data() + prev_size, avail);
        publish_read(static_cast<uint32_t>(r + avail));
        return avail;
    }

    // Invokes `cb(const uint8_t* ptr, size_t len)` with a single contiguous byte slice.
    // Zero-copy when the queued bytes do not wrap around; linearizes into an internal
    // scratch buffer on wrap-around so framed GpuPacketHeader packets are never split.
    template <typename Callback>
    size_t drain_to(Callback&& cb) {
        if (!valid()) {
            return 0u;
        }
        const uint32_t r = header_->read_pos.load(std::memory_order_relaxed);
        cached_write_pos_ = header_->write_pos.load(std::memory_order_acquire);
        const uint32_t avail = detail::clamp_available_bytes(
            static_cast<uint32_t>(cached_write_pos_ - r), capacity_);
        if (avail == 0u) {
            return 0u;
        }

        const uint32_t offset = r & mask_;
        if (static_cast<size_t>(offset) + static_cast<size_t>(avail) <= static_cast<size_t>(capacity_)) {
            cb(data_ + offset, avail);
        } else {
            if (scratch_.size() < avail) {
                scratch_.resize(avail);
            }
            copy_out(r, scratch_.data(), avail);
            cb(scratch_.data(), avail);
        }

        publish_read(static_cast<uint32_t>(r + avail));
        return avail;
    }

private:
    uint32_t ensure_available(uint32_t r, uint64_t min_needed) noexcept {
        uint32_t avail = static_cast<uint32_t>(cached_write_pos_ - r);
        if (r != expected_read_pos_ || avail > capacity_ || static_cast<uint64_t>(avail) < min_needed) {
            cached_write_pos_ = header_->write_pos.load(std::memory_order_acquire);
            avail = static_cast<uint32_t>(cached_write_pos_ - r);
        }
        return detail::clamp_available_bytes(avail, capacity_);
    }

    void publish_read(uint32_t new_r) noexcept {
        expected_read_pos_ = new_r;
        header_->read_pos.store(new_r, std::memory_order_release);
        header_->read_pos.notify_one();
    }

    void copy_out(uint32_t pos, uint8_t* dst, size_t len) const noexcept {
        if (len == 0u) {
            return;
        }
        const uint32_t offset = pos & mask_;
        const size_t tail = static_cast<size_t>(capacity_ - offset);
        if (len <= tail) {
            std::memcpy(dst, data_ + offset, len);
        } else {
            std::memcpy(dst, data_ + offset, tail);
            std::memcpy(dst + tail, data_, len - tail);
        }
    }

    GpuRingHeader* header_ = nullptr;
    const uint8_t* data_ = nullptr;
    uint32_t capacity_ = 0u;
    uint32_t mask_ = 0u;
    uint32_t expected_read_pos_ = 0u;
    uint32_t cached_write_pos_ = 0u;
    std::vector<uint8_t> scratch_;
};

}  // namespace playgta6::gpu
