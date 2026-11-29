#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "os/httpfs_pgim_reader.h"
#include "os/image_loader.h"
#include "os/vmem.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_httpfs_pgim_reader.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using playgta6::os::HttpfsLoadOptions;
using playgta6::os::HttpfsLoadStats;
using playgta6::os::HttpfsPgimReader;
using playgta6::os::HttpfsReaderOps;
using playgta6::os::PgimOpenStatus;

struct MockFs {
    std::map<std::string, std::vector<uint8_t>> files;
    std::map<std::string, int64_t> stat_override;
    std::map<int32_t, std::string> handles;
    int32_t next_handle = 1;
    int opens = 0;
    int reads = 0;
    int closes = 0;
    int stats = 0;
    int header_offset0_reads = 0;
    bool enable_stat = true;
    int fail_read_on = -1;
    size_t max_bytes_per_read = 0;  // 0 = unlimited; >0 simulates partial chunk reads
    size_t truncate_after_bytes = SIZE_MAX;  // simulates mid-stream EOF truncation

    void put(const std::string& path, std::vector<uint8_t> bytes) {
        files[path] = std::move(bytes);
    }

    HttpfsReaderOps ops() {
        HttpfsReaderOps r;
        r.open = [this](std::string_view rel_path) -> int32_t {
            ++opens;
            const std::string key(rel_path);
            if (files.find(key) == files.end()) {
                return -2;
            }
            const int32_t fd = next_handle++;
            handles[fd] = key;
            return fd;
        };
        r.read = [this](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
            ++reads;
            if (offset == 0) {
                ++header_offset0_reads;
            }
            if (fail_read_on > 0 && reads == fail_read_on) {
                return -5;
            }
            auto it = handles.find(handle);
            if (it == handles.end()) {
                return -9;
            }
            const std::vector<uint8_t>& data = files[it->second];
            const size_t effective_size = std::min(data.size(), truncate_after_bytes);
            if (offset > effective_size) {
                return -9;
            }
            const size_t avail = effective_size - static_cast<size_t>(offset);
            size_t n = std::min(avail, len);
            if (max_bytes_per_read > 0 && n > max_bytes_per_read) {
                n = max_bytes_per_read;
            }
            if (n > 0 && dst != nullptr) {
                std::memcpy(dst, data.data() + static_cast<size_t>(offset), n);
            }
            return static_cast<int64_t>(n);
        };
        r.close = [this](int32_t handle) {
            ++closes;
            handles.erase(handle);
        };
        if (enable_stat) {
            r.stat = [this](std::string_view rel_path) -> int64_t {
                ++stats;
                const std::string key(rel_path);
                if (auto ov = stat_override.find(key); ov != stat_override.end()) {
                    return ov->second;
                }
                auto it = files.find(key);
                if (it == files.end()) {
                    return -2;
                }
                return static_cast<int64_t>(it->second.size());
            };
        } else {
            r.stat = [this](std::string_view) -> int64_t {
                ++stats;
                return -38;
            };
        }
        return r;
    }
};

void append_le(std::vector<uint8_t>& out, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

void write_le64(std::vector<uint8_t>& buf, size_t at, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
    }
}

std::vector<uint8_t> make_pattern_bytes(size_t len, uint8_t seed = 0x37) {
    std::vector<uint8_t> out(len);
    for (size_t i = 0; i < len; ++i) {
        out[i] = static_cast<uint8_t>((i * 131u + seed) & 0xFFu);
    }
    return out;
}

// Builds a valid multi-section PGIM v1 container with relocations, checksums, and configurable
// payload size so tests can exercise multi-MiB streaming and byte-for-byte parity.
std::vector<uint8_t> make_test_pgim(uint64_t preferred_base,
                                    size_t rdata_payload_bytes,
                                    bool include_relocs) {
    namespace pgim = playgta6::os::pgim;

    const uint32_t rdata_vsize = static_cast<uint32_t>(
        ((std::max<size_t>(rdata_payload_bytes, 0x1000) + 0xFFF) / 0x1000) * 0x1000);
    const uint32_t data_rva = 0x2000 + rdata_vsize;
    const uint32_t size_of_image = data_rva + 0x2000;

    std::vector<uint8_t> pe_hdr(0x1000, 0);
    pe_hdr[0] = 'M';
    pe_hdr[1] = 'Z';

    std::vector<uint8_t> text_bytes = make_pattern_bytes(0x1000, 0x11);
    std::vector<uint8_t> rdata_bytes = make_pattern_bytes(rdata_payload_bytes, 0x5A);
    std::vector<uint8_t> data_bytes = make_pattern_bytes(0x1000, 0x9C);
    if (include_relocs) {
        // Put known values at data_rva + 0x10 (DIR64) and data_rva + 0x20 (HIGHLOW).
        write_le64(data_bytes, 0x10, preferred_base + 0x1234);
        const uint32_t hl = static_cast<uint32_t>(preferred_base + 0x5678);
        std::memcpy(data_bytes.data() + 0x20, &hl, 4);
    }

    struct Sec {
        const char* name;
        uint32_t rva;
        uint32_t vsize;
        uint32_t prot;
        uint32_t flags;
        std::vector<uint8_t> payload;
    };
    std::vector<Sec> secs = {
        {"<headers>", 0, 0x1000, pgim::kProtRead, pgim::kSectionFlagHeaders, std::move(pe_hdr)},
        {".text", 0x1000, 0x1000, pgim::kProtRead | pgim::kProtExecute, 0, std::move(text_bytes)},
        {".rdata", 0x2000, rdata_vsize, pgim::kProtRead, 0, std::move(rdata_bytes)},
        {".data", data_rva, 0x2000, pgim::kProtRead | pgim::kProtWrite, 0, std::move(data_bytes)},
    };

    std::vector<uint32_t> dir64;
    std::vector<uint32_t> highlow;
    if (include_relocs) {
        dir64.push_back(data_rva + 0x10);
        highlow.push_back(data_rva + 0x20);
    }

    const uint64_t tables_end =
        pgim::kHeaderBytes + secs.size() * pgim::kSectionEntryBytes +
        (dir64.size() + highlow.size()) * 4;
    std::vector<uint64_t> offsets;
    uint64_t cursor = tables_end;
    for (const Sec& s : secs) {
        if (s.payload.empty()) {
            offsets.push_back(0);
            continue;
        }
        const uint64_t off = (cursor + 4095) / 4096 * 4096;
        offsets.push_back(off);
        cursor = off + s.payload.size();
    }

    std::vector<uint8_t> out = {'P', 'G', 'I', 'M'};
    append_le(out, pgim::kVersion, 4);
    append_le(out, pgim::kHeaderBytes, 4);
    append_le(out, pgim::kSectionEntryBytes, 4);
    append_le(out, pgim::kFlagHeadersMapped, 4);
    append_le(out, pgim::kPayloadAlignment, 4);
    append_le(out, preferred_base, 8);
    append_le(out, size_of_image, 4);
    append_le(out, 0x1000, 4);
    append_le(out, 0x1000, 4);  // entry_point_rva
    append_le(out, secs.size(), 4);
    append_le(out, dir64.size(), 4);
    append_le(out, highlow.size(), 4);
    append_le(out, cursor, 8);

    for (size_t i = 0; i < secs.size(); ++i) {
        std::string name = secs[i].name;
        name.resize(pgim::kSectionNameBytes, '\0');
        out.insert(out.end(), name.begin(), name.end());
        append_le(out, secs[i].rva, 4);
        append_le(out, secs[i].vsize, 4);
        append_le(out, secs[i].prot, 4);
        append_le(out, secs[i].flags, 4);
        append_le(out, offsets[i], 8);
        append_le(out, secs[i].payload.size(), 8);
        append_le(out, pgim::fnv1a_64(secs[i].payload.data(), secs[i].payload.size()), 8);
        append_le(out, 0, 4);
        append_le(out, 0, 4);
    }
    for (uint32_t rva : dir64) {
        append_le(out, rva, 4);
    }
    for (uint32_t rva : highlow) {
        append_le(out, rva, 4);
    }
    for (size_t i = 0; i < secs.size(); ++i) {
        if (!secs[i].payload.empty()) {
            out.resize(static_cast<size_t>(offsets[i]), 0);
            out.insert(out.end(), secs[i].payload.begin(), secs[i].payload.end());
        }
    }
    return out;
}

void test_exact_size_single_allocation_via_stat() {
    // 1. Sub-threshold multi-chunk file (256 KiB, 64 KiB chunks).
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(256 * 1024, 0x21);
        fs.put("boot/medium.bin", payload);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/medium.bin", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.used_stat_hint);
        CHECK(!stats.used_pgim_header_hint);
        CHECK(!stats.used_chunked_fallback);
        CHECK(stats.preallocated_bytes == payload.size());
        CHECK(stats.vector_allocations == 1);
        CHECK(stats.vector_reallocations == 0);
        CHECK(out.capacity() >= payload.size());
        CHECK(fs.handles.empty());
    }

    // 2. Large (> 1 MiB) file triggers tail probe verification and still allocates once with 0 reallocs.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(3 * 1024 * 1024 + 12345, 0x42);
        fs.put("boot/large.bin", payload);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/large.bin", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.used_stat_hint);
        CHECK(stats.tail_probe_verified);
        CHECK(!stats.tail_probe_rejected);
        CHECK(stats.preallocated_bytes == payload.size());
        CHECK(stats.vector_allocations == 1);
        CHECK(stats.vector_reallocations == 0);
        CHECK(fs.handles.empty());

        // Reusing `out` when it already has sufficient capacity performs 0 allocations.
        HttpfsLoadStats reuse_stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/large.bin", opts, out, err, &reuse_stats));
        CHECK(out == payload);
        CHECK(reuse_stats.vector_allocations == 0);
        CHECK(reuse_stats.vector_reallocations == 0);
    }

    // 3. Single-chunk file (< chunk_bytes): 1 read, 1 exact allocation, 0 reallocations.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(137, 0x77);
        fs.put("boot/small.json", payload);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/small.json", opts, out, err, &stats));
        CHECK(out == payload);
        CHECK(stats.read_calls == 1);
        CHECK(stats.vector_allocations == 1);
        CHECK(stats.vector_reallocations == 0);
        CHECK(stats.preallocated_bytes == payload.size());
        CHECK(fs.handles.empty());
    }
}

void test_exact_size_single_allocation_via_pgim_header_without_stat() {
    MockFs fs;
    fs.enable_stat = false;  // stat returns -38 (ENOSYS)
    const std::vector<uint8_t> pgim_bytes =
        make_test_pgim(0x1'4000'0000ULL, 2 * 1024 * 1024 + 4096, true);
    fs.put("boot/main/image/guest.pgim", pgim_bytes);

    HttpfsLoadOptions opts;
    opts.chunk_bytes = 65536;
    std::vector<uint8_t> out;
    std::string err;
    HttpfsLoadStats stats{};
    CHECK(playgta6::os::load_httpfs_file_bounded(
        fs.ops(), "boot/main/image/guest.pgim", opts, out, err, &stats));
    CHECK(err.empty());
    CHECK(out == pgim_bytes);
    CHECK(!stats.used_stat_hint);
    CHECK(stats.used_pgim_header_hint);
    CHECK(stats.tail_probe_verified);
    CHECK(!stats.used_chunked_fallback);
    CHECK(stats.preallocated_bytes == pgim_bytes.size());
    CHECK(stats.vector_allocations == 1);
    CHECK(stats.vector_reallocations == 0);
    CHECK(fs.handles.empty());
}

void test_unknown_and_zero_size_streaming_fallback() {
    // 1. Empty 0-byte file -> 0 allocations, empty output.
    {
        MockFs fs;
        fs.put("boot/empty.bin", {});
        HttpfsLoadOptions opts;
        opts.chunk_bytes = 4096;
        std::vector<uint8_t> out = {1, 2, 3};
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/empty.bin", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out.empty());
        CHECK(stats.bytes_read == 0);
        CHECK(stats.vector_allocations == 0);
        CHECK(stats.vector_reallocations == 0);
        CHECK(fs.handles.empty());
    }

    // 2. Non-PGIM file with stat unavailable -> falls back cleanly to chunked streaming.
    {
        MockFs fs;
        fs.enable_stat = false;
        const std::vector<uint8_t> payload = make_pattern_bytes(300 * 1024 + 19, 0x88);
        fs.put("boot/unknown.dat", payload);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/unknown.dat", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.used_chunked_fallback);
        CHECK(stats.preallocated_bytes == 0);
        CHECK(fs.handles.empty());
    }

    // 3. Stale stat == 0 on a non-empty file still streams the full payload.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(150 * 1024, 0x33);
        fs.put("boot/stale_zero.dat", payload);
        fs.stat_override["boot/stale_zero.dat"] = 0;

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/stale_zero.dat", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.used_chunked_fallback);
        CHECK(fs.handles.empty());
    }

    // 4. Underestimated stat hint pre-allocates the hint and continues streaming to true EOF.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(200 * 1024, 0x44);
        fs.put("boot/grew.dat", payload);
        fs.stat_override["boot/grew.dat"] = 65536;

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/grew.dat", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.used_stat_hint);
        CHECK(stats.preallocated_bytes == 65536);
        CHECK(stats.vector_reallocations >= 1);
        CHECK(fs.handles.empty());
    }
}

void test_truncated_eof_and_no_huge_prealloc() {
    // 1. Truncated PGIM whose header declares 128 MiB while only 128 KiB exist on wire.
    {
        MockFs fs;
        fs.enable_stat = false;
        std::vector<uint8_t> trunc_pgim = make_test_pgim(0x1'4000'0000ULL, 128 * 1024, false);
        write_le64(trunc_pgim, 56, 128ULL * 1024 * 1024);  // claim 128 MiB in header
        trunc_pgim.resize(128 * 1024);
        fs.put("boot/truncated.pgim", trunc_pgim);

        size_t max_alloc_requested = 0;
        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.try_alloc_fn = [&](size_t bytes) -> bool {
            if (bytes > max_alloc_requested) {
                max_alloc_requested = bytes;
            }
            return bytes <= 1024 * 1024;  // reject anything > 1 MiB
        };

        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/truncated.pgim", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == trunc_pgim);
        CHECK(stats.tail_probe_rejected);
        CHECK(stats.preallocated_bytes == 0);
        CHECK(stats.used_chunked_fallback);
        CHECK(max_alloc_requested <= 256 * 1024);  // NEVER tried to allocate 128 MiB!
        CHECK(fs.handles.empty());
    }

    // 2. Truncated stat claiming 64 MiB while only 96 KiB exist.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(96 * 1024, 0x99);
        fs.put("boot/trunc_stat.bin", payload);
        fs.stat_override["boot/trunc_stat.bin"] = 64LL * 1024 * 1024;

        size_t max_alloc_requested = 0;
        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.try_alloc_fn = [&](size_t bytes) -> bool {
            if (bytes > max_alloc_requested) {
                max_alloc_requested = bytes;
            }
            return bytes <= 1024 * 1024;
        };

        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/trunc_stat.bin", opts, out, err, &stats));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(stats.tail_probe_rejected);
        CHECK(stats.preallocated_bytes == 0);
        CHECK(max_alloc_requested <= 256 * 1024);
        CHECK(fs.handles.empty());
    }

    // 3. Mid-stream read error closes handle cleanly and reports error.
    {
        MockFs fs;
        fs.put("boot/fail_mid.bin", make_pattern_bytes(256 * 1024, 0x12));
        fs.fail_read_on = 3;

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        std::vector<uint8_t> out;
        std::string err;
        CHECK(!playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/fail_mid.bin", opts, out, err));
        CHECK(err.find("httpfs_read failed") != std::string::npos);
        CHECK(fs.opens == 1);
        CHECK(fs.closes == 1);
        CHECK(fs.handles.empty());
    }
}

void test_oversized_corrupt_size_and_oom_guards() {
    // 1. Corrupt stat returning INT64_MAX on a small file never attempts huge allocation.
    {
        MockFs fs;
        const std::vector<uint8_t> payload = make_pattern_bytes(130 * 1024, 0x51);
        fs.put("boot/corrupt_stat.bin", payload);
        fs.stat_override["boot/corrupt_stat.bin"] = std::numeric_limits<int64_t>::max();

        size_t max_alloc_requested = 0;
        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.max_file_bytes = 512 * 1024;
        opts.try_alloc_fn = [&](size_t bytes) -> bool {
            if (bytes > max_alloc_requested) {
                max_alloc_requested = bytes;
            }
            return true;
        };

        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/corrupt_stat.bin", opts, out, err, &stats));
        CHECK(out == payload);
        CHECK(stats.preallocated_bytes == 0);
        CHECK(stats.used_chunked_fallback);
        CHECK(max_alloc_requested <= opts.max_file_bytes);
        CHECK(fs.handles.empty());
    }

    // 2. Corrupt PGIM header claiming UINT64_MAX on a 128 KiB file never attempts huge allocation.
    {
        MockFs fs;
        fs.enable_stat = false;
        std::vector<uint8_t> corrupt = make_test_pgim(0x1'4000'0000ULL, 128 * 1024, false);
        write_le64(corrupt, 56, std::numeric_limits<uint64_t>::max());
        corrupt.resize(128 * 1024);
        fs.put("boot/corrupt_hdr.pgim", corrupt);

        size_t max_alloc_requested = 0;
        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.max_file_bytes = 512 * 1024;
        opts.try_alloc_fn = [&](size_t bytes) -> bool {
            if (bytes > max_alloc_requested) {
                max_alloc_requested = bytes;
            }
            return true;
        };

        std::vector<uint8_t> out;
        std::string err;
        HttpfsLoadStats stats{};
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/corrupt_hdr.pgim", opts, out, err, &stats));
        CHECK(out == corrupt);
        CHECK(stats.preallocated_bytes == 0);
        CHECK(stats.used_chunked_fallback);
        CHECK(max_alloc_requested <= opts.max_file_bytes);
        CHECK(fs.handles.empty());
    }

    // 3. Simulated OOM (under -fno-exceptions semantics) fails cleanly without throwing/aborting.
    {
        MockFs fs;
        fs.put("boot/too_big_for_ram.bin", make_pattern_bytes(2 * 1024 * 1024, 0x63));

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.try_alloc_fn = [](size_t bytes) -> bool { return bytes <= 512 * 1024; };

        std::vector<uint8_t> out;
        std::string err;
        CHECK(!playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/too_big_for_ram.bin", opts, out, err));
        CHECK(err.find("out of memory") != std::string::npos);
        CHECK(out.empty());
        CHECK(fs.handles.empty());
    }

    // 4. Tight-memory fallback: 2x doubling fails try_alloc_fn, exact `needed` succeeds.
    {
        MockFs fs;
        fs.enable_stat = false;
        const std::vector<uint8_t> payload = make_pattern_bytes(300 * 1024, 0x74);
        fs.put("boot/tight_ram.bin", payload);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        // Doubling 256 KiB -> 512 KiB is denied, but exact 300 KiB fits.
        opts.try_alloc_fn = [](size_t bytes) -> bool { return bytes <= 320 * 1024; };

        std::vector<uint8_t> out;
        std::string err;
        CHECK(playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/tight_ram.bin", opts, out, err));
        CHECK(err.empty());
        CHECK(out == payload);
        CHECK(fs.handles.empty());
    }

    // 5. Scratch buffer OOM fails cleanly and closes handle.
    {
        MockFs fs;
        fs.put("boot/scratch_oom.bin", make_pattern_bytes(1024, 0x11));

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.try_alloc_fn = [](size_t) -> bool { return false; };

        std::vector<uint8_t> out;
        std::string err;
        CHECK(!playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/scratch_oom.bin", opts, out, err));
        CHECK(err.find("out of memory") != std::string::npos);
        CHECK(fs.opens == 1);
        CHECK(fs.closes == 1);
        CHECK(fs.handles.empty());
    }

    // 6. Real file exceeding max_file_bytes is rejected cleanly.
    {
        MockFs fs;
        fs.put("boot/oversized.bin", make_pattern_bytes(256 * 1024, 0x22));

        HttpfsLoadOptions opts;
        opts.chunk_bytes = 65536;
        opts.max_file_bytes = 128 * 1024;

        std::vector<uint8_t> out;
        std::string err;
        CHECK(!playgta6::os::load_httpfs_file_bounded(
            fs.ops(), "boot/oversized.bin", opts, out, err));
        CHECK(err.find("max_file_bytes") != std::string::npos);
        CHECK(out.size() <= opts.max_file_bytes);
        CHECK(fs.handles.empty());
    }
}

void test_streaming_pgim_reader_byte_for_byte_parity() {
    namespace pgim = playgta6::os::pgim;

    constexpr uint64_t kPreferredBase = 0x1'4000'0000ULL;
    constexpr uint64_t kRebasedBase = 0x1'5000'0000ULL;
    const std::vector<uint8_t> pgim_bytes =
        make_test_pgim(kPreferredBase, 512 * 1024 + 333, /*include_relocs=*/true);

    // Reference load via MemoryImageReader (with rebasing to exercise relocations too).
    playgta6::os::VirtualMemoryArena ref_arena;
    pgim::LoadOptions load_opts;
    load_opts.requested_base = kRebasedBase;
    pgim::LoadedImage ref_loaded;
    const pgim::ImageError ref_err = pgim::load_image(pgim_bytes, ref_arena, load_opts, ref_loaded);
    CHECK(ref_err.ok());
    CHECK(ref_loaded.rebased);
    CHECK(ref_loaded.dir64_applied == 1);
    CHECK(ref_loaded.highlow_applied == 1);

    // Test streaming parity across 4 configurations:
    //   (stat on/off) x (64 KiB chunks / unaligned 777-byte chunks with partial reads).
    struct Case {
        bool enable_stat;
        size_t chunk_bytes;
        size_t max_bytes_per_read;
    };
    const Case cases[] = {
        {true, 65536, 0},
        {false, 65536, 0},
        {true, 777, 113},
        {false, 777, 113},
    };

    for (const Case& tc : cases) {
        MockFs fs;
        fs.enable_stat = tc.enable_stat;
        fs.max_bytes_per_read = tc.max_bytes_per_read;
        fs.put("boot/main/image/guest.pgim", pgim_bytes);

        HttpfsLoadOptions opts;
        opts.chunk_bytes = tc.chunk_bytes;

        HttpfsPgimReader reader;
        std::string err;
        const PgimOpenStatus st =
            reader.open(fs.ops(), "boot/main/image/guest.pgim", opts, err);
        CHECK(st == PgimOpenStatus::Ok);
        CHECK(err.empty());
        CHECK(reader.size() == pgim_bytes.size());
        CHECK(reader.is_streaming());
        CHECK(reader.buffered_bytes() == 0);
        CHECK(reader.is_open());

        const int offset0_reads_after_open = fs.header_offset0_reads;

        // Call parse_layout() twice (mirroring guest::run_boot + load_image) and verify the
        // inline 64-byte header cache prevents re-reading offset 0 from HTTPFS.
        pgim::ImageLayout layout;
        CHECK(pgim::parse_layout(reader, layout).ok());
        CHECK(fs.header_offset0_reads == offset0_reads_after_open);

        playgta6::os::VirtualMemoryArena stream_arena;
        pgim::LoadedImage stream_loaded;
        const pgim::ImageError stream_err =
            pgim::load_image(reader, stream_arena, load_opts, stream_loaded);
        CHECK(stream_err.ok());
        CHECK(fs.header_offset0_reads == offset0_reads_after_open);

        // Close explicitly (as after_load does) and verify idempotence.
        reader.close();
        CHECK(!reader.is_open());
        CHECK(fs.handles.empty());
        reader.close();
        CHECK(fs.closes == 1);

        // Exact metadata parity.
        CHECK(stream_loaded.base == ref_loaded.base);
        CHECK(stream_loaded.preferred_base == ref_loaded.preferred_base);
        CHECK(stream_loaded.size_of_image == ref_loaded.size_of_image);
        CHECK(stream_loaded.entry_point == ref_loaded.entry_point);
        CHECK(stream_loaded.rebased == ref_loaded.rebased);
        CHECK(stream_loaded.dir64_applied == ref_loaded.dir64_applied);
        CHECK(stream_loaded.highlow_applied == ref_loaded.highlow_applied);
        CHECK(stream_loaded.committed_bytes == ref_loaded.committed_bytes);
        CHECK(stream_loaded.sections.size() == ref_loaded.sections.size());

        // Exact byte-for-byte guest memory parity across every mapped section.
        for (size_t i = 0; i < ref_loaded.sections.size(); ++i) {
            const pgim::LoadedSection& rs = ref_loaded.sections[i];
            const pgim::LoadedSection& ss = stream_loaded.sections[i];
            CHECK(rs.name == ss.name);
            CHECK(rs.va == ss.va);
            CHECK(rs.virtual_size == ss.virtual_size);
            CHECK(rs.protection == ss.protection);

            std::vector<uint8_t> ref_mem(rs.virtual_size, 0);
            std::vector<uint8_t> stream_mem(ss.virtual_size, 0);
            CHECK(ref_arena.read(rs.va, ref_mem.data(), ref_mem.size()));
            CHECK(stream_arena.read(ss.va, stream_mem.data(), stream_mem.size()));
            CHECK(ref_mem == stream_mem);
        }
    }
}

void test_streaming_pgim_reader_edge_and_error_cases() {
    namespace pgim = playgta6::os::pgim;

    // 1. Bad magic fails immediately after reading header without buffering file.
    {
        MockFs fs;
        std::vector<uint8_t> junk = make_pattern_bytes(256 * 1024, 0x01);
        junk[0] = 'N';
        junk[1] = 'O';
        junk[2] = 'P';
        junk[3] = 'E';
        fs.put("boot/bad.pgim", junk);

        HttpfsPgimReader reader;
        std::string err;
        CHECK(reader.open(fs.ops(), "boot/bad.pgim", HttpfsLoadOptions{}, err) ==
              PgimOpenStatus::BadMagic);
        CHECK(err.find("invalid PGIM magic") != std::string::npos);
        CHECK(!reader.is_open());
        CHECK(fs.handles.empty());
        CHECK(fs.reads == 1);
    }

    // 2. Truncated stub (< 64 bytes with PGIM magic): succeeds open with exact stub length,
    //    closes handle immediately, and parse_layout() reports Truncated.
    {
        MockFs fs;
        fs.enable_stat = false;
        fs.put("boot/stub.pgim", {'P', 'G', 'I', 'M', 1, 2, 3, 4, 5, 6, 7, 8});

        HttpfsPgimReader reader;
        std::string err;
        CHECK(reader.open(fs.ops(), "boot/stub.pgim", HttpfsLoadOptions{}, err) ==
              PgimOpenStatus::Ok);
        CHECK(reader.size() == 12);
        CHECK(!reader.is_open());
        CHECK(fs.handles.empty());

        pgim::ImageLayout layout;
        const pgim::ImageError perr = pgim::parse_layout(reader, layout);
        CHECK(perr.code == pgim::ImageErrorCode::Truncated);
    }

    // 3. Lying oversized stat (> max_file_bytes) on a valid smaller PGIM still loads cleanly.
    {
        MockFs fs;
        const std::vector<uint8_t> pgim_bytes = make_test_pgim(0x1'4000'0000ULL, 16 * 1024, false);
        fs.put("boot/lying_stat.pgim", pgim_bytes);
        fs.stat_override["boot/lying_stat.pgim"] = std::numeric_limits<int64_t>::max();

        HttpfsLoadOptions opts;
        opts.max_file_bytes = 256 * 1024;
        HttpfsPgimReader reader;
        std::string err;
        CHECK(reader.open(fs.ops(), "boot/lying_stat.pgim", opts, err) == PgimOpenStatus::Ok);
        CHECK(reader.size() == pgim_bytes.size());
        CHECK(reader.is_streaming());
        CHECK(reader.buffered_bytes() == 0);
        reader.close();
        CHECK(fs.handles.empty());
    }

    // 4. Real oversized PGIM exceeding max_file_bytes is rejected with TooLarge and 0 buffering.
    {
        MockFs fs;
        const std::vector<uint8_t> pgim_bytes = make_test_pgim(0x1'4000'0000ULL, 256 * 1024, false);
        fs.put("boot/real_oversized.pgim", pgim_bytes);

        HttpfsLoadOptions opts;
        opts.max_file_bytes = 64 * 1024;
        HttpfsPgimReader reader;
        std::string err;
        CHECK(reader.open(fs.ops(), "boot/real_oversized.pgim", opts, err) ==
              PgimOpenStatus::TooLarge);
        CHECK(err.find("max_file_bytes") != std::string::npos);
        CHECK(!reader.is_open());
        CHECK(fs.handles.empty());
    }

    // 5. Mid-stream truncation during load_image() fails cleanly with ReadFailed and releases arena.
    {
        MockFs fs;
        const std::vector<uint8_t> pgim_bytes = make_test_pgim(0x1'4000'0000ULL, 128 * 1024, false);
        fs.put("boot/mid_trunc.pgim", pgim_bytes);
        fs.stat_override["boot/mid_trunc.pgim"] = static_cast<int64_t>(pgim_bytes.size());
        fs.truncate_after_bytes = 32 * 1024;  // header & tables exist, payload truncated mid-stream

        HttpfsPgimReader reader;
        std::string err;
        CHECK(reader.open(fs.ops(), "boot/mid_trunc.pgim", HttpfsLoadOptions{}, err) ==
              PgimOpenStatus::Ok);
        CHECK(reader.is_streaming());

        playgta6::os::VirtualMemoryArena arena;
        pgim::LoadedImage loaded;
        const pgim::ImageError lerr =
            pgim::load_image(reader, arena, pgim::LoadOptions{}, loaded);
        CHECK(lerr.code == pgim::ImageErrorCode::ReadFailed);
        CHECK(loaded.base == 0);
        reader.close();
        CHECK(fs.handles.empty());
    }
}

}  // namespace

int main() {
    test_exact_size_single_allocation_via_stat();
    test_exact_size_single_allocation_via_pgim_header_without_stat();
    test_unknown_and_zero_size_streaming_fallback();
    test_truncated_eof_and_no_huge_prealloc();
    test_oversized_corrupt_size_and_oom_guards();
    test_streaming_pgim_reader_byte_for_byte_parity();
    test_streaming_pgim_reader_edge_and_error_cases();

    if (g_failures != 0) {
        std::fprintf(stderr, "%d test(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test_httpfs_pgim_reader: ok\n");
    return 0;
}
