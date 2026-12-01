#include "os/httpfs_pgim_reader.h"
#include "os/host_alloc_tags.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>

namespace playgta6::os {
namespace {

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_le64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

struct FreeDeleter {
    void operator()(uint8_t* p) const noexcept { std::free(p); }
};

using ScopedScratch = std::unique_ptr<uint8_t[], FreeDeleter>;

bool probe_alloc_nothrow(size_t bytes, const HttpfsTryAllocFn& try_alloc_fn) noexcept {
    if (bytes == 0) {
        return true;
    }
    if (try_alloc_fn) {
        return try_alloc_fn(bytes);
    }
    void* p = std::malloc(bytes);
    if (p == nullptr) {
        return false;
    }
    std::free(p);
    return true;
}

ScopedScratch alloc_scratch_nothrow(size_t bytes, const HttpfsTryAllocFn& try_alloc_fn) noexcept {
    if (bytes == 0) {
        return nullptr;
    }
    if (try_alloc_fn && !try_alloc_fn(bytes)) {
        return nullptr;
    }
    return ScopedScratch(static_cast<uint8_t*>(std::malloc(bytes)));
}

struct ScopedHttpfsHandle {
    const HttpfsReaderOps* ops = nullptr;
    int32_t handle = -1;

    ScopedHttpfsHandle(const HttpfsReaderOps& r_ops, int32_t fd) noexcept
        : ops(&r_ops), handle(fd) {}
    ScopedHttpfsHandle(const ScopedHttpfsHandle&) = delete;
    ScopedHttpfsHandle& operator=(const ScopedHttpfsHandle&) = delete;
    ~ScopedHttpfsHandle() { reset(); }

    void reset() noexcept {
        if (ops != nullptr && handle >= 0) {
            if (ops->close) {
                ops->close(handle);
            }
            handle = -1;
        }
    }

    int32_t release() noexcept {
        const int32_t fd = handle;
        handle = -1;
        return fd;
    }
};

uint64_t effective_prealloc_cap(const HttpfsLoadOptions& options) noexcept {
    uint64_t cap = options.max_prealloc_bytes;
    if (options.max_file_bytes != 0 && static_cast<uint64_t>(options.max_file_bytes) < cap) {
        cap = static_cast<uint64_t>(options.max_file_bytes);
    }
    const uint64_t max_size_t_half = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2);
    if (cap > max_size_t_half) {
        cap = max_size_t_half;
    }
    return cap;
}

bool try_reserve_for_load(std::vector<uint8_t>& out,
                          size_t target_cap,
                          const HttpfsTryAllocFn& try_alloc_fn,
                          bool& allocated_for_load,
                          HttpfsLoadStats& stats) {
    if (target_cap <= out.capacity()) {
        return true;
    }
    if (target_cap > out.max_size()) {
        return false;
    }
    // When `out` holds no elements yet, release any smaller leftover capacity before probing so
    // we do not require (old_cap + target_cap) concurrently.
    if (out.empty() && out.capacity() > 0) {
        std::vector<uint8_t>().swap(out);
    }
    // When `out` already contains data, std::vector::reserve() must keep both old and new buffers
    // live while copying. Verify the extra allocation fits without throwing/aborting.
    if (!probe_alloc_nothrow(target_cap, try_alloc_fn)) {
        return false;
    }
    out.reserve(target_cap);
    ++stats.vector_allocations;
    if (allocated_for_load) {
        ++stats.vector_reallocations;
    }
    allocated_for_load = true;
    return true;
}

bool append_checked(std::vector<uint8_t>& out,
                    const uint8_t* src,
                    size_t len,
                    size_t chunk_bytes,
                    size_t max_file_bytes,
                    const HttpfsTryAllocFn& try_alloc_fn,
                    bool& allocated_for_load,
                    HttpfsLoadStats& stats) {
    if (len == 0) {
        return true;
    }
    if (len > std::numeric_limits<size_t>::max() - out.size()) {
        return false;
    }
    const size_t needed = out.size() + len;
    if (needed > out.capacity()) {
        size_t next_cap = out.capacity() == 0 ? std::max(chunk_bytes, needed) : out.capacity();
        while (next_cap < needed) {
            if (next_cap > (std::numeric_limits<size_t>::max() / 2)) {
                next_cap = needed;
                break;
            }
            next_cap *= 2;
        }
        if (max_file_bytes != 0 && next_cap > max_file_bytes) {
            next_cap = max_file_bytes;
        }
        if (next_cap < needed) {
            next_cap = needed;
        }
        if (!try_reserve_for_load(out, next_cap, try_alloc_fn, allocated_for_load, stats)) {
            // Tight-memory fallback: try exact `needed` before reporting OOM.
            if (next_cap == needed ||
                !try_reserve_for_load(out, needed, try_alloc_fn, allocated_for_load, stats)) {
                return false;
            }
        }
    }
    out.insert(out.end(), src, src + static_cast<std::ptrdiff_t>(len));
    return true;
}

bool read_remaining_into_vector(const HttpfsReaderOps& ops,
                                int32_t handle,
                                const std::string& rel_path,
                                uint64_t start_offset,
                                const HttpfsLoadOptions& options,
                                std::vector<uint8_t>& out,
                                bool& allocated_for_load,
                                std::string& error_out,
                                HttpfsLoadStats& stats) {
    const size_t chunk = options.chunk_bytes == 0 ? 65536 : options.chunk_bytes;
    ScopedScratch scratch = alloc_scratch_nothrow(chunk, options.try_alloc_fn);
    if (!scratch) {
        out.clear();
        std::vector<uint8_t>().swap(out);
        error_out = "out of memory reading " + rel_path;
        return false;
    }

    uint64_t offset = start_offset;
    for (;;) {
        ++stats.read_calls;
        const int64_t n = ops.read(handle, offset, scratch.get(), chunk);
        if (n < 0) {
            error_out = "httpfs_read failed for " + rel_path;
            return false;
        }
        if (n == 0) {
            stats.bytes_read = out.size();
            return true;
        }
        const size_t got = static_cast<size_t>(n);
        if (got > chunk) {
            error_out = "httpfs_read returned more bytes than requested for " + rel_path;
            return false;
        }
        if (options.max_file_bytes != 0 && got > options.max_file_bytes - out.size()) {
            error_out = "file exceeds max_file_bytes: " + rel_path;
            return false;
        }
        if (!append_checked(out,
                            scratch.get(),
                            got,
                            chunk,
                            options.max_file_bytes,
                            options.try_alloc_fn,
                            allocated_for_load,
                            stats)) {
            out.clear();
            std::vector<uint8_t>().swap(out);
            error_out = "out of memory reading " + rel_path;
            return false;
        }
        offset += static_cast<uint64_t>(got);
        if (got < chunk) {
            stats.bytes_read = out.size();
            return true;
        }
    }
}

}  // namespace

bool parse_pgim_v1_file_size_hint(const uint8_t* data,
                                  size_t len,
                                  uint64_t& file_size_out) noexcept {
    file_size_out = 0;
    if (data == nullptr || len < pgim::kHeaderBytes) {
        return false;
    }
    if (std::memcmp(data, "PGIM", 4) != 0) {
        return false;
    }
    if (read_le32(data + 4) != pgim::kVersion) {
        return false;
    }
    if (read_le32(data + 8) != static_cast<uint32_t>(pgim::kHeaderBytes)) {
        return false;
    }
    if (read_le32(data + 12) != static_cast<uint32_t>(pgim::kSectionEntryBytes)) {
        return false;
    }
    if (read_le32(data + 20) != static_cast<uint32_t>(pgim::kPayloadAlignment)) {
        return false;
    }
    const uint64_t declared_size = read_le64(data + 56);
    if (declared_size < pgim::kHeaderBytes) {
        return false;
    }
    file_size_out = declared_size;
    return true;
}

bool load_httpfs_file_bounded(const HttpfsReaderOps& ops,
                              const std::string& rel_path,
                              const HttpfsLoadOptions& options,
                              std::vector<uint8_t>& out,
                              std::string& error_out,
                              HttpfsLoadStats* stats_out) {
    const HostAllocTagScope alloc_tag(HostAllocTag::FileCache);
    out.clear();
    error_out.clear();
    HttpfsLoadStats stats{};
    auto publish_stats = [&]() {
        if (stats_out != nullptr) {
            *stats_out = stats;
        }
    };

    if (!ops.open || !ops.read) {
        error_out = "httpfs_open failed for " + rel_path;
        publish_stats();
        return false;
    }

    const size_t chunk = options.chunk_bytes == 0 ? 65536 : options.chunk_bytes;
    const int32_t handle = ops.open(rel_path);
    if (handle < 0) {
        error_out = "httpfs_open failed for " + rel_path;
        publish_stats();
        return false;
    }
    ScopedHttpfsHandle closer(ops, handle);

    // Query stat after open succeeds (in browser io_worker.js this hits _activeWholeFiles or
    // entry.size synchronously with 0 network roundtrips). Negative results simply disable the hint.
    int64_t stat_size = -38;
    if (ops.stat) {
        stat_size = ops.stat(rel_path);
    }

    ScopedScratch scratch = alloc_scratch_nothrow(chunk, options.try_alloc_fn);
    if (!scratch) {
        error_out = "out of memory reading " + rel_path;
        publish_stats();
        return false;
    }

    // Read the first chunk before committing any large pre-allocation. Empty, erroring, and
    // single-chunk files resolve immediately without allocating a speculative large buffer.
    ++stats.read_calls;
    const int64_t first_n = ops.read(handle, 0, scratch.get(), chunk);
    if (first_n < 0) {
        error_out = "httpfs_read failed for " + rel_path;
        publish_stats();
        return false;
    }
    if (first_n == 0) {
        stats.bytes_read = 0;
        publish_stats();
        return true;
    }
    const size_t first_got = static_cast<size_t>(first_n);
    if (first_got > chunk) {
        error_out = "httpfs_read returned more bytes than requested for " + rel_path;
        publish_stats();
        return false;
    }
    if (options.max_file_bytes != 0 && first_got > options.max_file_bytes) {
        error_out = "file exceeds max_file_bytes: " + rel_path;
        publish_stats();
        return false;
    }

    bool allocated_for_load = false;
    if (first_got < chunk) {
        // Entire file fit in the first chunk -> exact single allocation.
        if (!try_reserve_for_load(out, first_got, options.try_alloc_fn, allocated_for_load, stats)) {
            error_out = "out of memory reading " + rel_path;
            publish_stats();
            return false;
        }
        stats.preallocated_bytes = first_got;
        out.insert(out.end(), scratch.get(), scratch.get() + static_cast<std::ptrdiff_t>(first_got));
        stats.bytes_read = out.size();
        publish_stats();
        return true;
    }

    // Multi-chunk file: compute a safely bounded size hint from stat or PGIM v1 header.
    const uint64_t prealloc_cap = effective_prealloc_cap(options);
    uint64_t candidate_hint = 0;
    bool hint_from_stat = false;
    bool hint_from_pgim_header = false;

    if (stat_size > 0) {
        const uint64_t u_stat = static_cast<uint64_t>(stat_size);
        if (u_stat >= first_got && u_stat <= prealloc_cap) {
            candidate_hint = u_stat;
            hint_from_stat = true;
        }
    }
    if (candidate_hint == 0) {
        uint64_t hdr_size = 0;
        if (parse_pgim_v1_file_size_hint(scratch.get(), first_got, hdr_size) &&
            hdr_size >= first_got && hdr_size <= prealloc_cap) {
            candidate_hint = hdr_size;
            hint_from_pgim_header = true;
        }
    }

    // Verify large or unverified header hints with a 1-byte tail probe so truncated/corrupt files
    // never pre-allocate hundreds of MiB.
    if (candidate_hint > first_got &&
        (hint_from_pgim_header || candidate_hint > options.tail_probe_threshold_bytes)) {
        uint8_t tail_byte = 0;
        ++stats.read_calls;
        const int64_t tail_n = ops.read(handle, candidate_hint - 1, &tail_byte, 1);
        if (tail_n == 1) {
            stats.tail_probe_verified = true;
        } else {
            stats.tail_probe_rejected = true;
            candidate_hint = 0;
            hint_from_stat = false;
            hint_from_pgim_header = false;
        }
    }

    if (candidate_hint >= first_got) {
        const size_t reserve_bytes = static_cast<size_t>(candidate_hint);
        if (try_reserve_for_load(out, reserve_bytes, options.try_alloc_fn, allocated_for_load, stats)) {
            stats.preallocated_bytes = reserve_bytes;
            stats.used_stat_hint = hint_from_stat;
            stats.used_pgim_header_hint = hint_from_pgim_header;
        } else {
            // OOM on speculative pre-allocation: fall back to OOM-checked chunked streaming so
            // smaller/truncated files can still succeed and real OOM fails cleanly without aborting.
            stats.used_chunked_fallback = true;
        }
    } else {
        stats.used_chunked_fallback = true;
    }

    if (!append_checked(out,
                        scratch.get(),
                        first_got,
                        chunk,
                        options.max_file_bytes,
                        options.try_alloc_fn,
                        allocated_for_load,
                        stats)) {
        out.clear();
        std::vector<uint8_t>().swap(out);
        error_out = "out of memory reading " + rel_path;
        publish_stats();
        return false;
    }

    uint64_t offset = static_cast<uint64_t>(first_got);
    for (;;) {
        ++stats.read_calls;
        const int64_t n = ops.read(handle, offset, scratch.get(), chunk);
        if (n < 0) {
            error_out = "httpfs_read failed for " + rel_path;
            publish_stats();
            return false;
        }
        if (n == 0) {
            stats.bytes_read = out.size();
            publish_stats();
            return true;
        }
        const size_t got = static_cast<size_t>(n);
        if (got > chunk) {
            error_out = "httpfs_read returned more bytes than requested for " + rel_path;
            publish_stats();
            return false;
        }
        if (options.max_file_bytes != 0 && got > options.max_file_bytes - out.size()) {
            error_out = "file exceeds max_file_bytes: " + rel_path;
            publish_stats();
            return false;
        }
        if (!append_checked(out,
                            scratch.get(),
                            got,
                            chunk,
                            options.max_file_bytes,
                            options.try_alloc_fn,
                            allocated_for_load,
                            stats)) {
            out.clear();
            std::vector<uint8_t>().swap(out);
            error_out = "out of memory reading " + rel_path;
            publish_stats();
            return false;
        }
        offset += static_cast<uint64_t>(got);
        if (got < chunk) {
            stats.bytes_read = out.size();
            publish_stats();
            return true;
        }
    }
}

HttpfsPgimReader::~HttpfsPgimReader() {
    close();
}

void HttpfsPgimReader::close() noexcept {
    if (handle_ >= 0 && ops_.close) {
        ops_.close(handle_);
    }
    handle_ = -1;
    fallback_bytes_.reset();
}

PgimOpenStatus HttpfsPgimReader::open(const HttpfsReaderOps& ops,
                                      const std::string& rel_path,
                                      const HttpfsLoadOptions& options,
                                      std::string& error_out) {
    close();
    error_out.clear();
    ops_ = ops;
    chunk_bytes_ = options.chunk_bytes == 0 ? 65536 : options.chunk_bytes;
    size_ = 0;
    header_bytes_ = 0;
    header_.fill(0);

    if (!ops.open || !ops.read) {
        error_out = "httpfs_open failed for " + rel_path;
        return PgimOpenStatus::OpenFailed;
    }

    const int32_t fd = ops.open(rel_path);
    if (fd < 0) {
        error_out = "httpfs_open failed for " + rel_path;
        return PgimOpenStatus::OpenFailed;
    }
    ScopedHttpfsHandle closer(ops, fd);

    // Read up to the 64-byte PGIM header (chunked if chunk_bytes_ < 64).
    bool hit_eof_in_header = false;
    while (header_bytes_ < pgim::kHeaderBytes) {
        const size_t want = std::min(chunk_bytes_, static_cast<size_t>(pgim::kHeaderBytes) - header_bytes_);
        const int64_t n = ops.read(fd, header_bytes_, header_.data() + header_bytes_, want);
        if (n < 0) {
            error_out = "httpfs_read failed for " + rel_path;
            return PgimOpenStatus::ReadFailed;
        }
        if (n == 0) {
            hit_eof_in_header = true;
            break;
        }
        const size_t got = static_cast<size_t>(n);
        if (got > want) {
            error_out = "httpfs_read returned more bytes than requested for " + rel_path;
            return PgimOpenStatus::ReadFailed;
        }
        header_bytes_ += got;
        if (got < want) {
            hit_eof_in_header = true;
            break;
        }
    }

    if (options.max_file_bytes != 0 && header_bytes_ > options.max_file_bytes) {
        error_out = "file exceeds max_file_bytes: " + rel_path;
        return PgimOpenStatus::TooLarge;
    }

    if (header_bytes_ < 4 || std::memcmp(header_.data(), "PGIM", 4) != 0) {
        error_out = "invalid PGIM magic for " + rel_path;
        return PgimOpenStatus::BadMagic;
    }

    // Short stub/corrupt file whose EOF already occurred inside the 64-byte header:
    // exact size is already known without any further reads or heap allocation.
    if (hit_eof_in_header) {
        size_ = header_bytes_;
        closer.reset();
        return PgimOpenStatus::Ok;
    }

    // 1. Try fast stat size (in browser io_worker.js this hits _activeWholeFiles synchronously).
    int64_t stat_sz = -38;
    if (ops.stat) {
        stat_sz = ops.stat(rel_path);
    }
    if (stat_sz >= 0) {
        const uint64_t u_stat = static_cast<uint64_t>(stat_sz);
        if (options.max_file_bytes != 0 && u_stat > options.max_file_bytes) {
            // Confirm whether the underlying file genuinely exceeds max_file_bytes before
            // rejecting, so a corrupt/lying stat value on a smaller file falls through safely.
            uint8_t probe_byte = 0;
            const int64_t probe_n = ops.read(fd, options.max_file_bytes, &probe_byte, 1);
            if (probe_n > 0) {
                error_out = "file exceeds max_file_bytes: " + rel_path;
                return PgimOpenStatus::TooLarge;
            }
            // Corrupt/stale oversized stat: ignore and continue to header/fallback probing.
        } else if (u_stat >= header_bytes_) {
            size_ = u_stat;
            handle_ = closer.release();
            return PgimOpenStatus::Ok;
        }
    }

    // 2. When stat is unavailable (e.g. legacy host or test without stat_fn), verify the declared
    //    PGIM v1 header file_size with two 1-byte boundary probes (0 bytes of image buffering).
    uint64_t hdr_file_size = 0;
    if (parse_pgim_v1_file_size_hint(header_.data(), header_bytes_, hdr_file_size) &&
        hdr_file_size <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        if (options.max_file_bytes != 0 && hdr_file_size > options.max_file_bytes) {
            uint8_t probe_byte = 0;
            const int64_t probe_n = ops.read(fd, options.max_file_bytes, &probe_byte, 1);
            if (probe_n > 0) {
                error_out = "file exceeds max_file_bytes: " + rel_path;
                return PgimOpenStatus::TooLarge;
            }
        } else {
            uint8_t last_byte = 0;
            uint8_t past_eof = 0;
            const int64_t last_n = ops.read(fd, hdr_file_size - 1, &last_byte, 1);
            const int64_t eof_n = (last_n == 1) ? ops.read(fd, hdr_file_size, &past_eof, 1) : -1;
            if (last_n == 1 && eof_n == 0) {
                size_ = hdr_file_size;
                handle_ = closer.release();
                return PgimOpenStatus::Ok;
            }
        }
    }

    // 3. Fallback for corrupt/truncated/non-v1 containers without stat: stream the remaining bytes
    //    through our OOM-safe bounded loader so parse_layout() sees the exact byte length and fails
    //    with the same diagnostic as MemoryImageReader, and close the HTTPFS handle immediately.
    std::unique_ptr<std::vector<uint8_t>> buf(new (std::nothrow) std::vector<uint8_t>());
    if (!buf) {
        error_out = "out of memory reading " + rel_path;
        return PgimOpenStatus::OutOfMemory;
    }
    HttpfsLoadStats fallback_stats{};
    bool allocated_for_load = false;
    if (!append_checked(*buf,
                        header_.data(),
                        header_bytes_,
                        chunk_bytes_,
                        options.max_file_bytes,
                        options.try_alloc_fn,
                        allocated_for_load,
                        fallback_stats)) {
        error_out = "out of memory reading " + rel_path;
        return PgimOpenStatus::OutOfMemory;
    }
    if (!read_remaining_into_vector(ops,
                                    fd,
                                    rel_path,
                                    header_bytes_,
                                    options,
                                    *buf,
                                    allocated_for_load,
                                    error_out,
                                    fallback_stats)) {
        if (error_out.find("max_file_bytes") != std::string::npos) {
            return PgimOpenStatus::TooLarge;
        }
        if (error_out.find("out of memory") != std::string::npos) {
            return PgimOpenStatus::OutOfMemory;
        }
        return PgimOpenStatus::ReadFailed;
    }

    size_ = buf->size();
    fallback_bytes_ = std::move(buf);
    closer.reset();
    return PgimOpenStatus::Ok;
}

bool HttpfsPgimReader::read(uint64_t offset, void* dst, size_t len) {
    if (offset > size_ || len > size_ - offset) {
        return false;
    }
    if (len == 0) {
        return true;
    }
    if (dst == nullptr) {
        return false;
    }

    auto* out = static_cast<uint8_t*>(dst);
    uint64_t cur = offset;
    size_t remaining = len;

    // Serve any overlap with the cached 64-byte header without hitting HTTPFS again.
    if (cur < header_bytes_) {
        const size_t avail = static_cast<size_t>(header_bytes_ - cur);
        const size_t take = std::min(avail, remaining);
        std::memcpy(out, header_.data() + static_cast<size_t>(cur), take);
        out += take;
        cur += take;
        remaining -= take;
    }
    if (remaining == 0) {
        return true;
    }

    if (fallback_bytes_ != nullptr) {
        if (cur > fallback_bytes_->size() ||
            remaining > fallback_bytes_->size() - static_cast<size_t>(cur)) {
            return false;
        }
        std::memcpy(out, fallback_bytes_->data() + static_cast<size_t>(cur), remaining);
        return true;
    }

    if (handle_ < 0 || !ops_.read) {
        return false;
    }

    while (remaining > 0) {
        const size_t step = std::min(chunk_bytes_, remaining);
        const int64_t n = ops_.read(handle_, cur, out, step);
        if (n <= 0 || static_cast<uint64_t>(n) > step) {
            return false;
        }
        const size_t got = static_cast<size_t>(n);
        out += got;
        cur += got;
        remaining -= got;
    }
    return true;
}

}  // namespace playgta6::os
