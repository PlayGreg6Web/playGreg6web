// Unit & integration tests for Wave 7K (#2419):
//  1. Effective storage relocation soft cap (4096 entries / 384 MiB soft byte cap) eliminates
//     3D working-set eviction thrash above legacy 512 entries while keeping VRAM bounded.
//  2. Single-pass WriteBuffer encoding decides fresh vs reused slots BEFORE encoding packets,
//     eliminating speculative fresh_writes encoding + discard and phantom ring_bytes double-counts.
//  3. Lossless SlotDirtyTracker & dedicated fresh-zero preference avoid full-buffer zero uploads
//     on reused slots without risking stale data under GPU UAV writes.

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_resources.h"
#include "gpu/reloc_eviction_policy.h"
#include "gpu/ring_byte_stats.h"
#include "gpu/texture_budget.h"
#include "gpu/upload_diff_helpers.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace rp = playgta6::gpu::reloc_policy;
namespace ud = playgta6::gpu::upload_diff;
namespace rb = playgta6::gpu::ring_bytes;
namespace gpu = playgta6::gpu;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
namespace gw = playgta6::os::guest_window;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                             \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_failures;                                                                       \
        }                                                                                       \
    } while (0)

struct DecodedWriteBuf {
    uint32_t id = 0;
    uint32_t offset = 0;
    std::vector<uint8_t> bytes;
};

struct StreamSummary {
    std::vector<DecodedWriteBuf> writes;
    std::vector<uint32_t> creates;
    std::vector<uint32_t> destroys;
    uint64_t total_write_bytes = 0;
};

StreamSummary parse_stream(const uint8_t* data, size_t size) {
    StreamSummary out{};
    size_t off = 0;
    while (off + sizeof(playgta6::GpuPacketHeader) <= size) {
        playgta6::GpuPacketHeader h{};
        std::memcpy(&h, data + off, sizeof(h));
        off += sizeof(h);
        if (off + h.payload_bytes > size) {
            break;
        }
        const auto op = static_cast<playgta6::GpuOpcode>(h.opcode);
        if (op == playgta6::GpuOpcode::WriteBuffer && h.payload_bytes >= sizeof(playgta6::GpuWriteBufferPayload)) {
            playgta6::GpuWriteBufferPayload w{};
            std::memcpy(&w, data + off, sizeof(w));
            DecodedWriteBuf rec{};
            rec.id = w.id;
            rec.offset = w.dst_offset;
            const uint8_t* payload = data + off + sizeof(w);
            rec.bytes.assign(payload, payload + w.data_len);
            out.total_write_bytes += w.data_len;
            out.writes.push_back(std::move(rec));
        } else if (op == playgta6::GpuOpcode::CreateBuffer &&
                   h.payload_bytes >= sizeof(playgta6::GpuCreateBufferPayload)) {
            playgta6::GpuCreateBufferPayload c{};
            std::memcpy(&c, data + off, sizeof(c));
            out.creates.push_back(c.id);
        } else if (op == playgta6::GpuOpcode::DestroyResource &&
                   h.payload_bytes >= sizeof(playgta6::GpuDestroyResourcePayload)) {
            playgta6::GpuDestroyResourcePayload d{};
            std::memcpy(&d, data + off, sizeof(d));
            out.destroys.push_back(d.id);
        }
        off += h.payload_bytes;
    }
    return out;
}

// ---------------------------------------------------------------------------------------------
// 1. Pure policy unit tests (bounds, span planning, dirty-prefix merging, SlotDirtyTracker)
// ---------------------------------------------------------------------------------------------
void test_policy_bounds_and_span_planning() {
    static_assert(rp::kSoftMaxEntries == 12288);
    static_assert(rp::kSoftMaxBytes == (uint64_t{512u} << 20));
    static_assert(rp::kDedicatedFreshZeroMinSavedBytes == (uint64_t{32u} << 10));

    // Entry & byte soft bounds.
    CHECK(!rp::over_soft_bound(512, uint64_t{16u} << 20, 4096));
    CHECK(!rp::over_soft_bound(rp::kSoftMaxEntries - 1u, rp::kSoftMaxBytes - 4096, 4096));
    CHECK(rp::over_soft_bound(rp::kSoftMaxEntries, 4096, 256));
    CHECK(rp::over_soft_bound(100, rp::kSoftMaxBytes, 256));
    CHECK(rp::over_soft_bytes(rp::kSoftMaxBytes - 1024, 2048));
    CHECK(!rp::over_soft_bytes(rp::kSoftMaxBytes - 2048, 2048));

    // Overflow-safe max_reuse_capacity.
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    CHECK(rp::max_reuse_capacity(4096) == 4096 + (uint64_t{64u} << 10));
    CHECK(rp::max_reuse_capacity(uint64_t{64u} << 10) == (uint64_t{128u} << 10));
    CHECK(rp::max_reuse_capacity(uint64_t{1u} << 20) == (uint64_t{2u} << 20));
    CHECK(rp::max_reuse_capacity(kMax) == kMax);
    CHECK(rp::max_reuse_capacity((kMax / 2u) + 1u) == kMax);

    // Dedicated fresh-zero preference (threshold = 32 KiB).
    constexpr uint64_t k16K = uint64_t{16u} << 10;
    constexpr uint64_t k64K = uint64_t{64u} << 10;
    constexpr uint64_t k512K = uint64_t{512u} << 10;
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/false, k512K, k512K, 0));
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, 0));
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, 4096));
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, k512K / 2));
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, 4096, k512K, 0));
    // Sparse 64 KiB (< 256 KiB, >= 32 KiB) prefers fresh zeroed buffer; 16 KiB (< 32 KiB) does not.
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k64K, k64K, 0));
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k64K, k64K, 4096));
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k16K, k16K, 0));

    // Fresh non-zero span planning & dirty-prefix merging.
    std::vector<uint8_t> buf(65536, 0);
    std::vector<ud::DirtySpan> fresh;
    CHECK(rp::plan_fresh_nonzero_spans(buf.data(), buf.size(), &fresh) == 0);
    CHECK(fresh.empty());

    // Write two distant non-zero dwords: at 1024 and at 32768.
    buf[1024] = 0xAA;
    buf[32768] = 0xBB;
    const uint64_t fresh_bytes = rp::plan_fresh_nonzero_spans(buf.data(), buf.size(), &fresh);
    CHECK(fresh_bytes == 8);
    CHECK(fresh.size() == 2);

    // prior_dirty_end == 0 -> identical to fresh_spans (8 bytes).
    std::vector<ud::DirtySpan> out;
    CHECK(rp::build_reloc_upload_spans(buf.size(), 0, fresh, &out) == 8);
    CHECK(out.size() == 2);

    // prior_dirty_end == 4096 -> covers [0, 4096) + sparse tail [32768, 32772) (skips ~61 KiB of zeros!).
    CHECK(rp::build_reloc_upload_spans(buf.size(), 4096, fresh, &out) == 4096 + 4);
    CHECK(out.size() == 2);
    CHECK(out[0].offset == 0 && out[0].length == 4096);
    CHECK(out[1].offset == 32768 && out[1].length == 4);

    // prior_dirty_end == 65536 -> full overwrite [0, 65536) in 1 span.
    CHECK(rp::build_reloc_upload_spans(buf.size(), 65536, fresh, &out) == 65536);
    CHECK(out.size() == 1 && out[0].offset == 0 && out[0].length == 65536);

    // SlotDirtyTracker: high-water monotonicity, clear_buffer, bounded cap, conservative fallback.
    rp::SlotDirtyTracker tracker(/*max_slots=*/4);
    const int dev_a = 1;
    const int dev_b = 2;
    CHECK(tracker.lookup_dirty_end(&dev_a, 10, 0, 8192) == 8192);  // unknown -> conservative fallback
    tracker.note_bound(&dev_a, 10, 0, 2048);
    CHECK(tracker.lookup_dirty_end(&dev_a, 10, 0, 8192) == 2048);
    tracker.note_bound(&dev_a, 10, 0, 1024);  // monotonic high-water
    CHECK(tracker.lookup_dirty_end(&dev_a, 10, 0, 8192) == 2048);
    tracker.note_bound(&dev_a, 10, 0, 4096);
    CHECK(tracker.lookup_dirty_end(&dev_a, 10, 0, 8192) == 4096);
    // Isolated across owners.
    CHECK(tracker.lookup_dirty_end(&dev_b, 10, 0, 8192) == 8192);
    tracker.clear_buffer(&dev_a, 10);
    CHECK(tracker.lookup_dirty_end(&dev_a, 10, 0, 8192) == 8192);
    // Bounded slot count.
    for (uint32_t b = 1; b <= 10; ++b) {
        tracker.note_bound(&dev_a, b, 0, 1024);
    }
    CHECK(tracker.tracked_slots() <= 4);
}

// ---------------------------------------------------------------------------------------------
// 2. 3D working set (> 512, <= 4096) does NOT thrash across presents
// ---------------------------------------------------------------------------------------------
void test_no_thrash_above_512_working_set() {
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        constexpr size_t kWaveA = 2048;  // 4x the old 512 soft cap
        constexpr size_t kWaveB = 1024;  // total 3072 <= 4096
        constexpr uint64_t kRangeSize = 256;
        const uint64_t mem = com::guest_alloc((kWaveA + kWaveB + 4) * kRangeSize);
        CHECK(mem != 0);
        std::vector<uint8_t> init((kWaveA + kWaveB) * kRangeSize);
        for (size_t i = 0; i < init.size(); ++i) {
            init[i] = static_cast<uint8_t>((i * 11u + 3u) & 0xffu);
        }
        CHECK(com::write_guest(mem, init.data(), init.size()));

        std::vector<std::pair<uint32_t, uint64_t>> homes_a(kWaveA);
        for (size_t i = 0; i < kWaveA; ++i) {
            CHECK(dev->relocate_storage_buffer(mem + i * kRangeSize, kRangeSize, &homes_a[i].first, &homes_a[i].second,
                                               false));
        }
        CHECK(dev->relocated_storage_count() == kWaveA);

        // Advance 4 presents (> kReuseAfterPresents = 3). With the old 512 cap every WaveB miss
        // evicted a WaveA home; with the 4096 cap ZERO WaveA homes are evicted.
        for (int p = 0; p < 4; ++p) {
            dev->on_frame_presented();
        }
        for (size_t i = 0; i < kWaveB; ++i) {
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(mem + (kWaveA + i) * kRangeSize, kRangeSize, &id, &off, false));
        }
        CHECK(dev->relocated_storage_count() == kWaveA + kWaveB);

        // Re-binding every WaveA range must hit 100% with 0 misses and 0 uploads!
        const uint64_t misses_before = dg::work_total(dg::Work::StorageRelocationMisses);
        const uint64_t uploads_before = dg::work_total(dg::Work::BufferUploads);
        for (size_t i = 0; i < kWaveA; ++i) {
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(mem + i * kRangeSize, kRangeSize, &id, &off, false));
            CHECK(id == homes_a[i].first && off == homes_a[i].second);
        }
        CHECK(dg::work_total(dg::Work::StorageRelocationMisses) == misses_before);
        CHECK(dg::work_total(dg::Work::BufferUploads) == uploads_before);

        com::guest_free(mem);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 3. Single-pass encoding: ZERO double-encode in ring_bytes + bit-exact reuse overwrite
// ---------------------------------------------------------------------------------------------
void test_single_pass_encode_and_no_ring_bytes_double_count() {
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // Fill kSoftMaxEntries (4096) shared 4 KiB entries at present 0 with non-zero bytes.
        constexpr size_t kSoft = rp::kSoftMaxEntries;
        constexpr uint64_t kSlotSize = 4096;
        const uint64_t mem = com::guest_alloc((kSoft + 4) * kSlotSize);
        CHECK(mem != 0);
        std::vector<uint8_t> non_zero(kSlotSize, 0x5Au);
        for (size_t i = 0; i < kSoft; ++i) {
            non_zero[0] = static_cast<uint8_t>(i & 0xffu);
            CHECK(com::write_guest(mem + i * kSlotSize, non_zero.data(), kSlotSize));
        }
        std::pair<uint32_t, uint64_t> first_home{};
        for (size_t i = 0; i < kSoft; ++i) {
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(mem + i * kSlotSize, kSlotSize, &id, &off, false));
            if (i == 0) {
                first_home = {id, off};
            }
        }
        dev->submit(gpu::CommandEncoder{});
        stream.clear();

        // Advance 3 presents so slot 0 settles.
        for (int p = 0; p < 3; ++p) {
            dev->on_frame_presented();
        }

        // Relocate a SPARSE 4 KiB range (only 1 non-zero dword at offset 64, rest zeros).
        // Previously, fresh_writes speculatively encoded 4 bytes (recording in ring_bytes!),
        // then discarded it and re-encoded all 4096 bytes in reused_writes (double-encoding!).
        std::vector<uint8_t> sparse(kSlotSize, 0u);
        sparse[64] = 0xDE;
        sparse[65] = 0xAD;
        sparse[66] = 0xBE;
        sparse[67] = 0xEF;
        const uint64_t sparse_va = mem + kSoft * kSlotSize;
        CHECK(com::write_guest(sparse_va, sparse.data(), kSlotSize));

        rb::reset_for_test();
        uint32_t reused_id = 0;
        uint64_t reused_off = 0;
        CHECK(dev->relocate_storage_buffer(sparse_va, kSlotSize, &reused_id, &reused_off, false));
        CHECK(reused_id == first_home.first && reused_off == first_home.second);
        dev->submit(gpu::CommandEncoder{});

        // Verify exact single-pass ring_bytes accounting AND 100% bit-exact zeroing of stale 0x5A bytes!
        const StreamSummary summary = parse_stream(stream.data(), stream.size());
        CHECK(summary.total_write_bytes == kSlotSize);
        CHECK(summary.writes.size() == 1);
        if (!summary.writes.empty()) {
            CHECK(summary.writes[0].id == reused_id && summary.writes[0].offset == reused_off);
            CHECK(summary.writes[0].bytes == sparse);
        }

        std::array<rb::SiteTotals, rb::kSiteSlots> sites{};
        const size_t n_sites = rb::snapshot_sites(sites);
        uint64_t rb_total_bytes = 0;
        size_t res_write_sites = 0;
        for (size_t i = 0; i < n_sites; ++i) {
            if (sites[i].opcode == static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)) {
                rb_total_bytes += sites[i].bytes;
                if (sites[i].file != nullptr &&
                    std::string(sites[i].file).find("d3d12_guest_resources.cpp") != std::string::npos) {
                    ++res_write_sites;
                }
            }
        }
        CHECK(res_write_sites == 1);
        CHECK(rb_total_bytes == summary.total_write_bytes);

        com::guest_free(mem);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 4. Dedicated reuse: all-zero / ultra-sparse prefers fresh zeroed buffer (0 / minimal bytes);
//    dense reuses the existing dedicated buffer; soft byte cap bounds settled VRAM
// ---------------------------------------------------------------------------------------------
void test_dedicated_fresh_zero_and_soft_byte_cap() {
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // Exceed kSoftMaxBytes (512 MiB) with settled dedicated 4 MiB buffers (129 * 4 MiB = 516 MiB).
        // Use a single 8 MiB guest backing buffer + distinct GPU aliases so we don't allocate 516 MiB of RAM!
        constexpr uint64_t k4M = uint64_t{4u} << 20;
        const uint64_t cpu_nonzero = com::guest_alloc(k4M);
        const uint64_t cpu_zero = com::guest_alloc(k4M);
        const uint64_t cpu_sparse = com::guest_alloc(k4M);
        CHECK(cpu_nonzero != 0 && cpu_zero != 0 && cpu_sparse != 0);

        std::vector<uint8_t> dense_data(k4M, 0x3Cu);
        CHECK(com::write_guest(cpu_nonzero, dense_data.data(), k4M));
        CHECK(com::write_guest(cpu_sparse + 4096, uint32_t{0x12345678u}));

        constexpr uint64_t kAliasBase = 0x500000000ull;
        constexpr size_t kSeedCount = static_cast<size_t>(rp::kSoftMaxBytes / k4M) + 1u;  // 516 MiB > 512 MiB soft cap
        uint32_t first_ded_id = 0;
        for (size_t i = 0; i < kSeedCount; ++i) {
            const uint64_t gva = kAliasBase + i * k4M;
            dev->register_gpu_alias(gva, cpu_nonzero, k4M);
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(gva, k4M, &id, &off, /*require_zero_offset=*/true));
            CHECK(off == 0);
            if (i == 0) {
                first_ded_id = id;
            }
        }
        dev->submit(gpu::CommandEncoder{});
        stream.clear();
        CHECK(dev->relocated_storage_bytes() == kSeedCount * k4M);

        // Advance 3 presents so all 97 dedicated 4 MiB buffers settle.
        for (int p = 0; p < 3; ++p) {
            dev->on_frame_presented();
        }

        // A. Relocate an ALL-ZERO 4 MiB dedicated range: must destroy dirty settled victim and
        //    allocate a fresh zero-initialized buffer -> 0 WriteBuffer bytes (saves 4 MiB)!
        const uint64_t gva_zero = kAliasBase + 200 * k4M;
        dev->register_gpu_alias(gva_zero, cpu_zero, k4M);
        rb::reset_for_test();
        uint32_t zero_id = 0;
        uint64_t zero_off = 0;
        CHECK(dev->relocate_storage_buffer(gva_zero, k4M, &zero_id, &zero_off, true));
        dev->submit(gpu::CommandEncoder{});
        {
            const StreamSummary s = parse_stream(stream.data(), stream.size());
            CHECK(zero_id != first_ded_id);
            CHECK(s.total_write_bytes == 0);
            CHECK(!s.destroys.empty());
            CHECK(!s.creates.empty());
            // Soft byte cap pulled settled bytes back <= kSoftMaxBytes!
            CHECK(dev->relocated_storage_bytes() <= rp::kSoftMaxBytes);
        }
        stream.clear();

        // B. Relocate a SPARSE 4 MiB dedicated range (only 4 non-zero bytes): fresh zeroed home
        //    uploads ONLY 4 bytes instead of 4 MiB!
        const uint64_t gva_sparse = kAliasBase + 201 * k4M;
        dev->register_gpu_alias(gva_sparse, cpu_sparse, k4M);
        // Push bytes back over kSoftMaxBytes first by adding one dense settled buffer?
        // Actually we can test directly when bytes == kSoftMaxBytes (96 * 4 MiB = 384 MiB; +4 MiB > 384 MiB!).
        uint32_t sparse_id = 0;
        uint64_t sparse_off = 0;
        CHECK(dev->relocate_storage_buffer(gva_sparse, k4M, &sparse_id, &sparse_off, true));
        dev->submit(gpu::CommandEncoder{});
        {
            const StreamSummary s = parse_stream(stream.data(), stream.size());
            CHECK(s.total_write_bytes == 4);
            CHECK(dev->relocated_storage_bytes() <= rp::kSoftMaxBytes);
        }
        stream.clear();

        // C. Relocate a DENSE 4 MiB dedicated range: reuses an existing settled dedicated buffer
        //    directly (0 CreateBuffer, 0 DestroyResource, single-pass 4 MiB WriteBuffer)!
        const uint64_t gva_dense = kAliasBase + 202 * k4M;
        dev->register_gpu_alias(gva_dense, cpu_nonzero, k4M);
        rb::reset_for_test();
        uint32_t dense_id = 0;
        uint64_t dense_off = 0;
        CHECK(dev->relocate_storage_buffer(gva_dense, k4M, &dense_id, &dense_off, true));
        dev->submit(gpu::CommandEncoder{});
        {
            const StreamSummary s = parse_stream(stream.data(), stream.size());
            CHECK(s.creates.empty());
            CHECK(s.destroys.empty());
            CHECK(s.total_write_bytes == k4M);
            CHECK(dev->relocated_storage_bytes() <= rp::kSoftMaxBytes);

            std::array<rb::SiteTotals, rb::kSiteSlots> sites{};
            const size_t n_sites = rb::snapshot_sites(sites);
            uint64_t rb_total_bytes = 0;
            for (size_t i = 0; i < n_sites; ++i) {
                if (sites[i].opcode == static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)) {
                    rb_total_bytes += sites[i].bytes;
                }
            }
            CHECK(rb_total_bytes == k4M);
        }

        com::guest_free(cpu_sparse);
        com::guest_free(cpu_zero);
        com::guest_free(cpu_nonzero);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 5. Wave 9F unit tests: RelocRecentlyEvictedRing, RelocPolicyStats, and covering lookup
// ---------------------------------------------------------------------------------------------
void test_evicted_ring_stats_and_covering_lookup() {
    // A. RelocRecentlyEvictedRing: empty, hit detection, wrap-around past 512, reset.
    rp::RelocRecentlyEvictedRing ring;
    CHECK(!ring.was_recently_evicted(0));
    CHECK(!ring.was_recently_evicted(0x1000));
    ring.note_evicted_va(0);  // ignored
    CHECK(!ring.was_recently_evicted(0));

    constexpr size_t kCap = rp::RelocRecentlyEvictedRing::kCapacity;
    static_assert(kCap == 512);
    for (size_t i = 1; i <= kCap; ++i) {
        ring.note_evicted_va(uint64_t{0x100000u} + i * 256u);
    }
    CHECK(ring.was_recently_evicted(uint64_t{0x100000u} + 256u));
    CHECK(ring.was_recently_evicted(uint64_t{0x100000u} + kCap * 256u));
    // Overwrite slot 0 with 513th entry -> first entry drops out, 2nd..513th remain.
    ring.note_evicted_va(uint64_t{0x100000u} + (kCap + 1u) * 256u);
    CHECK(!ring.was_recently_evicted(uint64_t{0x100000u} + 256u));
    CHECK(ring.was_recently_evicted(uint64_t{0x100000u} + 2u * 256u));
    CHECK(ring.was_recently_evicted(uint64_t{0x100000u} + (kCap + 1u) * 256u));
    ring.reset();
    CHECK(!ring.was_recently_evicted(uint64_t{0x100000u} + (kCap + 1u) * 256u));

    // B. RelocPolicyStats: verify every counter + snapshot + reset.
    rp::RelocPolicyStats stats;
    stats.note_eviction(0x4000, rp::EvictReason::SoftEntry);
    stats.note_eviction(0x5000, rp::EvictReason::SoftBytes);
    stats.note_eviction(0x6000, rp::EvictReason::Hard);
    CHECK(stats.was_recently_evicted(0x4000));
    CHECK(stats.was_recently_evicted(0x5000));
    CHECK(stats.was_recently_evicted(0x6000));

    stats.note_miss(0x4000, /*dedicated=*/true, /*from_unaligned_resource=*/true, /*fresh_nonzero=*/1024);
    stats.note_placement(/*reused=*/true, /*uploaded=*/4096);
    stats.note_miss(0x9000, /*dedicated=*/false, /*from_unaligned_resource=*/false, /*fresh_nonzero=*/256);
    stats.note_placement(/*reused=*/false, /*uploaded=*/256);

    const rp::RelocPolicyStatsSnapshot snap = stats.snapshot();
    CHECK(snap.misses_dedicated == 1);
    CHECK(snap.misses_shared == 1);
    CHECK(snap.misses_from_unaligned_resource == 1);
    CHECK(snap.reused_slots == 1);
    CHECK(snap.fresh_slots == 1);
    CHECK(snap.soft_entry_evicts == 1);
    CHECK(snap.soft_byte_evicts == 1);
    CHECK(snap.hard_evicts == 1);
    CHECK(snap.re_misses_recently_evicted == 1);
    CHECK(snap.uploaded_bytes == 4096 + 256);
    CHECK(snap.fresh_nonzero_bytes == 1024 + 256);

    stats.reset();
    const rp::RelocPolicyStatsSnapshot zero = stats.snapshot();
    CHECK(zero.misses_dedicated == 0 && zero.misses_shared == 0 && zero.misses_from_unaligned_resource == 0);
    CHECK(zero.reused_slots == 0 && zero.fresh_slots == 0);
    CHECK(zero.soft_entry_evicts == 0 && zero.soft_byte_evicts == 0 && zero.hard_evicts == 0);
    CHECK(zero.re_misses_recently_evicted == 0 && zero.uploaded_bytes == 0 && zero.fresh_nonzero_bytes == 0);
    CHECK(!stats.was_recently_evicted(0x4000));

    // C. upload_diff::find_covering_storage_home: zero-offset same-VA covering hit + back-scan > 32 (<= 128).
    struct MockKey {
        uint64_t va = 0;
        uint64_t size = 0;
        bool dedicated = false;
        bool operator<(const MockKey& o) const noexcept {
            if (va != o.va) return va < o.va;
            if (size != o.size) return size < o.size;
            return dedicated < o.dedicated;
        }
    };
    struct MockEntry {
        uint64_t va = 0;
        uint64_t size = 0;
        uint32_t buffer_id = 0;
        uint64_t offset = 0;
        uint32_t touches = 0;
    };
    std::map<MockKey, MockEntry> table;
    constexpr uint64_t kBaseVa = 0x2000000ull;
    // Place a 64 KiB covering home at kBaseVa with offset == 0.
    table.emplace(MockKey{kBaseVa, 65536, true}, MockEntry{kBaseVa, 65536, 77, 0, 0});
    // Also place a larger shared-chunk entry at kBaseVa with non-zero offset (must be skipped for zero-offset).
    table.emplace(MockKey{kBaseVa, 131072, false}, MockEntry{kBaseVa, 131072, 88, 4096, 0});

    uint32_t bid = 0;
    uint64_t boff = 12345;
    auto find_cov = [&](uint64_t va, uint64_t sz, bool req_zero) {
        return ud::find_covering_storage_home<decltype(table), MockKey>(
            table, va, sz, 256, uint64_t{16u} << 20, [](MockEntry& e) { ++e.touches; }, &bid, &boff, req_zero);
    };
    // require_zero_offset == true hits exact same-VA offset-0 covering home (entry.size >= size).
    CHECK(find_cov(kBaseVa, 4096, /*req_zero=*/true));
    CHECK(bid == 77 && boff == 0);
    CHECK(table.at(MockKey{kBaseVa, 65536, true}).touches == 1);

    // require_zero_offset == true rejects non-zero offset (entry.va < va) and undersized entry (entry.size < size).
    CHECK(!find_cov(kBaseVa + 256, 4096, /*req_zero=*/true));
    CHECK(!find_cov(kBaseVa, 65537, /*req_zero=*/true));

    // Back-scan > 32 (index 96 < 128): insert 96 unrelated entries between kBaseVa and kBaseVa + 32768.
    static_assert(ud::kCoveringStorageMaxBackScan == 128);
    for (uint64_t i = 1; i <= 96; ++i) {
        const uint64_t v = kBaseVa + i * 256u;
        table.emplace(MockKey{v, 64, false}, MockEntry{v, 64, static_cast<uint32_t>(1000 + i), 256, 0});
    }
    // Query at kBaseVa + 97 * 256 (covered by kBaseVa's 64 KiB home, 97 steps back!).
    const uint64_t deep_va = kBaseVa + 97u * 256u;
    CHECK(find_cov(deep_va, 1024, /*req_zero=*/false));
    CHECK(bid == 88 || bid == 77);
    CHECK(boff == (bid == 88 ? 4096 + 97u * 256u : 97u * 256u));
}

// ---------------------------------------------------------------------------------------------
// 6. End-to-end Wave 9F Device integration: zero-offset covering hit, no oversize slot steal,
//    < 256 KiB dedicated fresh-zero skip, and RelocPolicyStats attribution
// ---------------------------------------------------------------------------------------------
void test_wave9f_device_integration() {
    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // A. Zero-offset covering hit on same VA (larger dedicated home covers smaller require_zero_offset request).
        constexpr uint64_t k64K = uint64_t{64u} << 10;
        const uint64_t va_cov = com::guest_alloc(k64K);
        CHECK(va_cov != 0);
        CHECK(com::write_guest(va_cov + 16, uint32_t{0x11223344u}));
        uint32_t big_id = 0, small_id = 0;
        uint64_t big_off = 0, small_off = 999;
        CHECK(dev->relocate_storage_buffer(va_cov, k64K, &big_id, &big_off, /*require_zero_offset=*/true));
        CHECK(big_off == 0);
        dev->submit(gpu::CommandEncoder{});
        stream.clear();

        const rp::RelocPolicyStatsSnapshot s_before_cov = dev->reloc_policy_stats();
        CHECK(s_before_cov.misses_dedicated == 1);
        CHECK(s_before_cov.fresh_slots == 1);
        CHECK(s_before_cov.fresh_nonzero_bytes == 4);
        CHECK(s_before_cov.uploaded_bytes == 4);

        // Smaller require_zero_offset request at exact same VA hits the 64 KiB home with 0 uploads and 0 misses!
        CHECK(dev->relocate_storage_buffer(va_cov, 4096, &small_id, &small_off, /*require_zero_offset=*/true));
        CHECK(small_id == big_id && small_off == 0);
        dev->submit(gpu::CommandEncoder{});
        CHECK(parse_stream(stream.data(), stream.size()).total_write_bytes == 0);
        CHECK(dev->reloc_policy_stats().misses_dedicated == s_before_cov.misses_dedicated);

        // B. Unaligned-resource miss attribution via a registered buffer in StateBridge.
        const uint64_t res_va = com::guest_alloc(8192);
        CHECK(res_va != 0);
        CHECK(com::write_guest(res_va + 64, uint32_t{0xAABBCCDDu}));
        dev->state_bridge().register_buffer(990001u, res_va, 8192);
        uint32_t unaligned_id = 0;
        uint64_t unaligned_off = 0;
        CHECK(dev->relocate_storage_buffer(res_va + 64, 512, &unaligned_id, &unaligned_off, false));
        const rp::RelocPolicyStatsSnapshot s_unaligned = dev->reloc_policy_stats();
        CHECK(s_unaligned.misses_shared == 1);
        CHECK(s_unaligned.misses_from_unaligned_resource == 1);

        // C. Oversize slot-stealing prevention + soft_byte_evicts + re_misses_recently_evicted + 64 KiB fresh-zero.
        dev->reset_reloc_policy_stats();
        constexpr uint64_t k4M = uint64_t{4u} << 20;
        constexpr uint64_t k4K = uint64_t{4u} << 10;
        const uint64_t cpu_dense = com::guest_alloc(k4M);
        const uint64_t cpu_zero = com::guest_alloc(k64K);
        CHECK(cpu_dense != 0 && cpu_zero != 0);
        std::vector<uint8_t> dense(k4M, 0x77u);
        CHECK(com::write_guest(cpu_dense, dense.data(), k4M));

        constexpr uint64_t kAliasBase = 0x700000000ull;
        constexpr size_t kSeed = static_cast<size_t>(rp::kSoftMaxBytes / k4M);  // 128 * 4 MiB = 512 MiB
        // Place one settled 64 KiB dirty dedicated home at the front of the LRU, followed by 512 MiB
        // of 4 MiB dedicated homes so bytes > kSoftMaxBytes (512 MiB + 64 KiB).
        const uint64_t dirty64_va = kAliasBase + 301 * k4M;
        const uint64_t zero64_va = kAliasBase + 302 * k4M;
        dev->register_gpu_alias(dirty64_va, cpu_dense, k64K);
        dev->register_gpu_alias(zero64_va, cpu_zero, k64K);
        uint32_t dirty64_id = 0;
        uint64_t dirty64_off = 0;
        CHECK(dev->relocate_storage_buffer(dirty64_va, k64K, &dirty64_id, &dirty64_off, /*require_zero_offset=*/true));

        uint32_t first_4m_id = 0;
        for (size_t i = 0; i < kSeed; ++i) {
            const uint64_t gva = kAliasBase + i * k4M;
            dev->register_gpu_alias(gva, cpu_dense, k4M);
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(gva, k4M, &id, &off, /*require_zero_offset=*/true));
            if (i == 0) {
                first_4m_id = id;
            }
        }
        for (int p = 0; p < 3; ++p) {
            dev->on_frame_presented();
        }
        dev->submit(gpu::CommandEncoder{});
        stream.clear();

        // 1) 64 KiB all-zero dedicated miss finds the settled 64 KiB dirty home (`dirty64_id`),
        //    prefers a fresh zeroed buffer (32 KiB threshold < 64 KiB < old 256 KiB), destroys
        //    `dirty64_id`, and emits 0 WriteBuffer bytes!
        uint32_t z64_id = 0;
        uint64_t z64_off = 0;
        CHECK(dev->relocate_storage_buffer(zero64_va, k64K, &z64_id, &z64_off, /*require_zero_offset=*/true));
        dev->submit(gpu::CommandEncoder{});
        {
            const StreamSummary s = parse_stream(stream.data(), stream.size());
            CHECK(z64_id != dirty64_id);
            CHECK(s.total_write_bytes == 0);
            CHECK(!s.destroys.empty());
            CHECK(!s.creates.empty());
        }
        stream.clear();

        // Re-missing `dirty64_va` (just evicted) increments `re_misses_recently_evicted`.
        uint32_t remiss64_id = 0;
        uint64_t remiss64_off = 0;
        CHECK(dev->relocate_storage_buffer(dirty64_va, k64K, &remiss64_id, &remiss64_off, /*require_zero_offset=*/true));
        CHECK(dev->reloc_policy_stats().re_misses_recently_evicted >= 1);

        // 2) Now add one more 4 MiB settled home so bytes > kSoftMaxBytes again and the oldest
        //    settled dedicated slot is a 4 MiB buffer (`first_4m_id`). A 4 KiB dedicated miss must
        //    NOT steal a settled 4 MiB slot (4 MiB > max_reuse_capacity(4 KiB) = 68 KiB).
        const uint64_t pad_gva = kAliasBase + 305 * k4M;
        dev->register_gpu_alias(pad_gva, cpu_dense, k4M);
        uint32_t pad_id = 0;
        uint64_t pad_off = 0;
        CHECK(dev->relocate_storage_buffer(pad_gva, k4M, &pad_id, &pad_off, /*require_zero_offset=*/true));
        for (int p = 0; p < 3; ++p) {
            dev->on_frame_presented();
        }
        const uint64_t small_gva = kAliasBase + 300 * k4M;
        dev->register_gpu_alias(small_gva, cpu_zero, k4K);
        uint32_t small4k_id = 0;
        uint64_t small4k_off = 0;
        CHECK(dev->relocate_storage_buffer(small_gva, k4K, &small4k_id, &small4k_off, /*require_zero_offset=*/true));
        CHECK(small4k_id != first_4m_id);
        CHECK(dev->relocated_storage_bytes() <= rp::kSoftMaxBytes);
        const rp::RelocPolicyStatsSnapshot s_after_steal_guard = dev->reloc_policy_stats();
        CHECK(s_after_steal_guard.soft_byte_evicts >= 1);
        CHECK(s_after_steal_guard.fresh_slots >= 1);

        com::guest_free(cpu_zero);
        com::guest_free(cpu_dense);
        com::guest_free(res_va);
        com::guest_free(va_cov);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

// ---------------------------------------------------------------------------------------------
// 7. Wave 11 Track 4: prior-frame soft entry/byte cap enforcement (no 21k / 1.97 GiB overrun)
//    & 4-present cold dedicated home reclamation
// ---------------------------------------------------------------------------------------------
void test_wave11_prior_frame_soft_caps_and_cold_reclaim() {
    // Pure policy predicates.
    CHECK(!rp::can_evict_soft_home(/*present=*/5, /*last_used_present=*/5));
    CHECK(rp::can_evict_soft_home(/*present=*/5, /*last_used_present=*/4));
    CHECK(!rp::can_recycle_shared_slot(/*present=*/5, /*last_used_present=*/4, 3));
    CHECK(!rp::can_recycle_shared_slot(/*present=*/5, /*last_used_present=*/3, 3));
    CHECK(rp::can_recycle_shared_slot(/*present=*/5, /*last_used_present=*/2, 3));
    static_assert(dg::Device::kStorageColdIdlePresents == 2);
    static_assert(dg::Device::kRawRootWideBudgetBytes == (uint64_t{768u} << 20));
    static_assert(dg::Device::kStorageRelocationHardBytes == (uint64_t{1280u} << 20));

    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // Seed 256 tiny (256 B) shared entries at LRU front, then 130 x 4 MiB (520 MiB > 512 MiB)
        // non-wide dedicated buffers all at present 0. Advance only ONE present (unsettled < 3!).
        // A new 4 MiB dedicated miss MUST defer-destroy prior-frame dedicated homes to enforce the
        // 512 MiB non-wide soft byte cap instead of stalling behind tiny LRU-front shared entries!
        constexpr uint64_t k4M = uint64_t{4u} << 20;
        const uint64_t cpu_buf = com::guest_alloc(k4M);
        CHECK(cpu_buf != 0);
        std::vector<uint8_t> data(k4M, 0x22u);
        CHECK(com::write_guest(cpu_buf, data.data(), k4M));

        constexpr uint64_t kTinyAliasBase = 0x800000000ull;
        for (size_t i = 0; i < 256; ++i) {
            const uint64_t gva = kTinyAliasBase + i * 256u;
            dev->register_gpu_alias(gva, cpu_buf, 256u);
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(gva, 256u, &id, &off, /*require_zero_offset=*/false));
        }

        constexpr uint64_t kDedAliasBase = 0x900000000ull;
        constexpr size_t kDedSeed = static_cast<size_t>(rp::kSoftMaxBytes / k4M) + 2u;  // 392 MiB > 384 MiB soft, < 512 MiB hard
        for (size_t i = 0; i < kDedSeed; ++i) {
            const uint64_t gva = kDedAliasBase + i * k4M;
            dev->register_gpu_alias(gva, cpu_buf, k4M);
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(gva, k4M, &id, &off, /*require_zero_offset=*/true));
        }
        CHECK(dev->relocated_storage_bytes() > rp::kSoftMaxBytes);

        // Advance only 1 present (unsettled for in-place reuse, but safe for defer-destroy!).
        dev->on_frame_presented();
        const uint64_t next_gva = kDedAliasBase + 200 * k4M;
        dev->register_gpu_alias(next_gva, cpu_buf, k4M);
        uint32_t next_id = 0;
        uint64_t next_off = 0;
        CHECK(dev->relocate_storage_buffer(next_gva, k4M, &next_id, &next_off, /*require_zero_offset=*/true));
        CHECK(dev->relocated_storage_bytes() <= rp::kSoftMaxBytes);

        // Advance 4 more presents (>= kStorageColdIdlePresents == 4) and verify cold reclaim
        // sheds idle dedicated buffers down toward kStorageColdTargetBudgetBytes (96 MiB).
        for (int p = 0; p < 4; ++p) {
            dev->on_frame_presented();
        }
        gpu::CommandEncoder reclaim_enc;
        const size_t reclaimed1 = dev->reclaim_cold_storage_homes(dev->present_epoch(), reclaim_enc);
        CHECK(reclaimed1 > 0);
        const size_t reclaimed2 = dev->reclaim_cold_storage_homes(dev->present_epoch(), reclaim_enc);
        CHECK(reclaimed1 + reclaimed2 >= 64);
        CHECK(dev->relocated_storage_dedicated_bytes() <= dg::Device::kStorageColdSoftBudgetBytes);

        com::guest_free(cpu_buf);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

void test_wave15_wide_home_soft_cap_and_2present_cold_reclaim() {
    // Pure policy checks: 2-present idle threshold protects active/prev-frame wide homes while promptly reclaiming cold ones.
    static_assert(rp::kColdReclaimIdlePresents == 2);
    CHECK(!rp::can_evict_soft_wide_home(/*present=*/5, /*last_used_present=*/5));
    CHECK(!rp::can_evict_soft_wide_home(/*present=*/5, /*last_used_present=*/4));
    CHECK(rp::can_evict_soft_wide_home(/*present=*/5, /*last_used_present=*/3));
    CHECK(rp::can_evict_soft_wide_home(/*present=*/5, /*last_used_present=*/1));

    os::set_write_tracking(true);
    gw::reset_for_testing();
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    {
        std::vector<uint8_t> stream;
        dg::DeviceOptions opts;
        opts.sink = [&](const uint8_t* data, size_t n) { stream.insert(stream.end(), data, data + n); };
        auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), opts);
        dev->initialize_guest_payload();

        // Seed 40 x 4 MiB (160 MiB > kStorageColdSoftBudgetBytes = 128 MiB) dedicated homes at present 0.
        constexpr uint64_t k4M = uint64_t{4u} << 20;
        const uint64_t cpu_buf = com::guest_alloc(k4M);
        CHECK(cpu_buf != 0);
        std::vector<uint8_t> data(k4M, 0x33u);
        CHECK(com::write_guest(cpu_buf, data.data(), k4M));

        constexpr uint64_t kBase = 0xA00000000ull;
        for (size_t i = 0; i < 40; ++i) {
            const uint64_t gva = kBase + i * k4M;
            dev->register_gpu_alias(gva, cpu_buf, k4M);
            uint32_t id = 0;
            uint64_t off = 0;
            CHECK(dev->relocate_storage_buffer(gva, k4M, &id, &off, /*require_zero_offset=*/true));
        }
        CHECK(dev->relocated_storage_dedicated_bytes() == 40u * k4M);

        // Advance 1 present -> still protected (< 2 idle presents): 0 reclaimed.
        dev->on_frame_presented();
        gpu::CommandEncoder reclaim_enc;
        CHECK(dev->reclaim_cold_storage_homes(dev->present_epoch(), reclaim_enc) == 0u);

        // Advance 1 more present (total 2 idle presents == kColdReclaimIdlePresents) -> reclaimed down to <= 96 MiB!
        dev->on_frame_presented();
        const size_t reclaimed = dev->reclaim_cold_storage_homes(dev->present_epoch(), reclaim_enc);
        CHECK(reclaimed >= 16u);
        CHECK(dev->relocated_storage_dedicated_bytes() <= dg::Device::kStorageColdTargetBudgetBytes);

        // Wave 16: texture pool release wiring on guest texture teardown when gpu_texture_clear() is active.
        gpu::small_texture_pool().reset();
        gpu::large_texture_pool().reset();
        gpu::texture_budget().reset();
        gpu::set_gpu_texture_clear(true);
        {
            dg::GuestResourceDesc td{};
            td.Dimension = dg::ResourceDimension::Texture2D;
            td.Width = 64;
            td.Height = 64;
            td.DepthOrArraySize = 1;
            td.MipLevels = 1;
            td.Format = 28;  // DXGI_FORMAT_R8G8B8A8_UNORM (16 KiB <= 64 KiB -> small_texture_pool)
            td.SampleCount = 1;
            dg::Resource::Placement pl{};
            pl.heap.Type = dg::HeapType::Default;
            auto res = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), dev, td, std::move(pl), 0u);
            CHECK(res->initialize());
            gpu::CommandEncoder use_enc;
            use_enc.set_vertex_buffer(0, res->id());  // trigger deferred CreateTexture2 materialization
            dev->submit(use_enc);
            dev->present();
            res.reset();
            CHECK(gpu::small_texture_pool().stats().parked_total >= 1u);
            CHECK(gpu::small_texture_pool().stats().parked_count >= 1u);
            const uint32_t reused = dev->ensure_address_texture(
                dg::Device::kFakeGpuVaBase + 0xB0000000ull, 28u, 64u, 64u, 1u, 1u, 0u,
                playgta6::GpuTextureDimension::Dim2D, false, false);
            CHECK(reused != 0u);
            CHECK(gpu::small_texture_pool().stats().hits >= 1u);
        }
        gpu::set_gpu_texture_clear(false);
        gpu::small_texture_pool().reset();
        gpu::large_texture_pool().reset();
        gpu::texture_budget().reset();

        com::guest_free(cpu_buf);
    }
    com::reset_com_bridge();
    com::set_guest_memory(nullptr);
}

}  // namespace

int main() {
    test_policy_bounds_and_span_planning();
    test_no_thrash_above_512_working_set();
    test_single_pass_encode_and_no_ring_bytes_double_count();
    test_dedicated_fresh_zero_and_soft_byte_cap();
    test_evicted_ring_stats_and_covering_lookup();
    test_wave9f_device_integration();
    test_wave11_prior_frame_soft_caps_and_cold_reclaim();
    test_wave15_wide_home_soft_cap_and_2present_cold_reclaim();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_reloc_thrash_and_single_encode: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_reloc_thrash_and_single_encode: all tests passed\n");
    return 0;
}
