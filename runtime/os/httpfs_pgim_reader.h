#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "os/image_loader.h"

namespace playgta6::os {

// Default upper bound on any single speculative pre-allocation in load_httpfs_file_bounded().
// Even when max_file_bytes == 0, corrupt/hostile size hints above this cap are never pre-allocated.
inline constexpr uint64_t kDefaultHttpfsMaxPreallocBytes = 512ULL * 1024 * 1024;

// Size hints above this threshold are verified with a 1-byte tail probe at (hint - 1) before
// pre-allocating so truncated or corrupt files never trigger a large up-front allocation.
inline constexpr uint64_t kDefaultHttpfsTailProbeThreshold = 1ULL * 1024 * 1024;

struct HttpfsReaderOps {
    std::function<int32_t(std::string_view rel_path)> open;
    std::function<int64_t(int32_t handle, uint64_t offset, void* dst, size_t len)> read;
    std::function<void(int32_t handle)> close;
    // Optional fast file-size query: returns >= 0 byte count, or < 0 if unavailable/missing.
    std::function<int64_t(std::string_view rel_path)> stat;
};

// Optional OOM-check hook used before growing buffers (default: non-throwing malloc/free probe,
// safe under -fno-exceptions). Tests can inject a deterministic ceiling without exhausting host RAM.
using HttpfsTryAllocFn = std::function<bool(size_t bytes)>;

struct HttpfsLoadOptions {
    size_t chunk_bytes = 65536;
    size_t max_file_bytes = 512 * 1024 * 1024;
    uint64_t max_prealloc_bytes = kDefaultHttpfsMaxPreallocBytes;
    uint64_t tail_probe_threshold_bytes = kDefaultHttpfsTailProbeThreshold;
    HttpfsTryAllocFn try_alloc_fn;
};

struct HttpfsLoadStats {
    size_t bytes_read = 0;
    size_t preallocated_bytes = 0;
    size_t vector_allocations = 0;
    size_t vector_reallocations = 0;
    size_t read_calls = 0;
    bool used_stat_hint = false;
    bool used_pgim_header_hint = false;
    bool tail_probe_verified = false;
    bool tail_probe_rejected = false;
    bool used_chunked_fallback = false;
};

// Inspects a PGIM v1 header prefix (at least 64 bytes) and extracts its declared 64-bit file_size
// when magic, version, header_bytes, section_entry_bytes, and page_size match PGIM v1.
bool parse_pgim_v1_file_size_hint(const uint8_t* data, size_t len, uint64_t& file_size_out) noexcept;

// Reads `rel_path` via HTTPFS into `out` without repeated vector reallocations when a safely
// bounded size hint is available (from `ops.stat` or a verified PGIM v1 header), and with
// -fno-exceptions-safe OOM checks on both the pre-allocated fast path and the chunked fallback.
// Always closes a successfully opened handle.
bool load_httpfs_file_bounded(const HttpfsReaderOps& ops,
                              const std::string& rel_path,
                              const HttpfsLoadOptions& options,
                              std::vector<uint8_t>& out,
                              std::string& error_out,
                              HttpfsLoadStats* stats_out = nullptr);

enum class PgimOpenStatus : uint32_t {
    Ok = 0,
    OpenFailed,
    ReadFailed,
    BadMagic,
    TooLarge,
    OutOfMemory,
};

// Direct-streaming os::pgim::ImageReader backed by an open HTTPFS handle.
// Streams PGIM payloads straight into VirtualMemoryArena via os::pgim::load_image() without
// assembling a full-image std::vector<uint8_t> on the Wasm64 heap, while caching the 64-byte
// PGIM header inline so repeated parse_layout() calls do not re-read offset 0.
//
// For corrupt/unverified containers when `ops.stat` is unavailable, falls back transparently to
// bounded OOM-safe buffering so error reporting matches the legacy memory-reader path.
class HttpfsPgimReader final : public pgim::ImageReader {
public:
    HttpfsPgimReader() = default;
    ~HttpfsPgimReader() override;

    HttpfsPgimReader(const HttpfsPgimReader&) = delete;
    HttpfsPgimReader& operator=(const HttpfsPgimReader&) = delete;

    // Opens `rel_path`, reads up to 64 header bytes, validates the "PGIM" magic, determines exact
    // container size without allocating an image-sized buffer, and enforces options.max_file_bytes.
    PgimOpenStatus open(const HttpfsReaderOps& ops,
                        const std::string& rel_path,
                        const HttpfsLoadOptions& options,
                        std::string& error_out);

    // Explicitly closes the underlying HTTPFS handle and releases any fallback buffer.
    // Idempotent; also invoked automatically by the destructor.
    void close() noexcept;

    uint64_t size() const override { return size_; }
    bool read(uint64_t offset, void* dst, size_t len) override;

    bool is_open() const noexcept { return handle_ >= 0; }
    bool is_streaming() const noexcept { return fallback_bytes_ == nullptr; }
    size_t buffered_bytes() const noexcept {
        return fallback_bytes_ != nullptr ? fallback_bytes_->size() : 0;
    }

private:
    HttpfsReaderOps ops_{};
    int32_t handle_ = -1;
    size_t chunk_bytes_ = 65536;
    uint64_t size_ = 0;
    std::array<uint8_t, pgim::kHeaderBytes> header_{};
    size_t header_bytes_ = 0;
    std::unique_ptr<std::vector<uint8_t>> fallback_bytes_;
};

}  // namespace playgta6::os
