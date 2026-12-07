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
#include "gpu/upload_diff_helpers.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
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
    static_assert(rp::kSoftMaxEntries == 4096);
    static_assert(rp::kSoftMaxBytes >= (uint64_t{256u} << 20));
    static_assert(rp::kSoftMaxBytes <= (uint64_t{512u} << 20));

    // Entry & byte soft bounds.
    CHECK(!rp::over_soft_bound(512, uint64_t{16u} << 20, 4096));
    CHECK(!rp::over_soft_bound(4095, rp::kSoftMaxBytes - 4096, 4096));
    CHECK(rp::over_soft_bound(4096, 4096, 256));
    CHECK(rp::over_soft_bound(100, rp::kSoftMaxBytes, 256));
    CHECK(rp::over_soft_bytes(rp::kSoftMaxBytes - 1024, 2048));
    CHECK(!rp::over_soft_bytes(rp::kSoftMaxBytes - 2048, 2048));

    // Dedicated fresh-zero preference.
    constexpr uint64_t k512K = uint64_t{512u} << 10;
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/false, k512K, k512K, 0));
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, 0));
    CHECK(rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, 4096));
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, k512K, k512K, k512K / 2));
    CHECK(!rp::should_prefer_fresh_dedicated_home(/*dedicated=*/true, 4096, k512K, 0));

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

        // Exceed kSoftMaxBytes (384 MiB) with settled dedicated 4 MiB buffers (100 * 4 MiB = 400 MiB).
        // Use a single 8 MiB guest backing buffer + distinct GPU aliases so we don't allocate 400 MiB of RAM!
        constexpr uint64_t k4M = uint64_t{4u} << 20;
        const uint64_t cpu_nonzero = com::guest_alloc(k4M);
        const uint64_t cpu_zero = com::guest_alloc(k4M);
        const uint64_t cpu_sparse = com::guest_alloc(k4M);
        CHECK(cpu_nonzero != 0 && cpu_zero != 0 && cpu_sparse != 0);

        std::vector<uint8_t> dense_data(k4M, 0x3Cu);
        CHECK(com::write_guest(cpu_nonzero, dense_data.data(), k4M));
        CHECK(com::write_guest(cpu_sparse + 4096, uint32_t{0x12345678u}));

        constexpr uint64_t kAliasBase = 0x500000000ull;
        constexpr size_t kSeedCount = 97;  // 97 * 4 MiB = 388 MiB > 384 MiB soft byte cap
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

}  // namespace

int main() {
    test_policy_bounds_and_span_planning();
    test_no_thrash_above_512_working_set();
    test_single_pass_encode_and_no_ring_bytes_double_count();
    test_dedicated_fresh_zero_and_soft_byte_cap();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_reloc_thrash_and_single_encode: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_reloc_thrash_and_single_encode: all tests passed\n");
    return 0;
}
