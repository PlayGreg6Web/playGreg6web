// Device-loss re-upload (gpu/device_loss_reupload.h): after a device_generation bump the flush re-uploads
// every CPU-visible buffer the worker's replay returns zeroed (over 2 MiB), a byte budget per flush, and
// counts the large buffers without a CPU source. No GPU or game data.
#include "gpu/d3d12_guest_resources.h"
#include "gpu/device_generation.h"
#include "gpu/device_loss_reupload.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace gpu = playgta6::gpu;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
namespace gw = os::guest_window;
namespace dlr = playgta6::gpu::device_loss_reupload;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

// WriteBuffer bytes per buffer id in `e`.
std::map<uint32_t, uint64_t> uploads(const gpu::CommandEncoder& e) {
    std::map<uint32_t, uint64_t> out;
    size_t cursor = 0;
    while (cursor + sizeof(playgta6::GpuPacketHeader) <= e.size()) {
        playgta6::GpuPacketHeader h{};
        std::memcpy(&h, e.data() + cursor, sizeof(h));
        if (h.opcode == static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)) {
            playgta6::GpuWriteBufferPayload w{};
            std::memcpy(&w, e.data() + cursor + sizeof(h), sizeof(w));
            out[w.id] += w.data_len;
        }
        cursor += sizeof(h) + h.payload_bytes;
    }
    return out;
}

void test_queue_budget() {
    dlr::Queue q;
    for (uint64_t bytes : {uint64_t{3} << 20, uint64_t{3} << 20, uint64_t{1} << 20, uint64_t{8} << 20}) {
        q.push({dlr::Family::Buffer, bytes, 0, false, bytes});
    }
    std::vector<dlr::Item> batch;
    q.take(uint64_t{4} << 20, &batch);
    check(batch.size() == 1 && q.pending() == 3, "queue: 3 MiB + 3 MiB exceeds a 4 MiB budget");
    q.take(uint64_t{4} << 20, &batch);
    check(batch.size() == 2 && q.pending() == 1, "queue: 3 MiB + 1 MiB fit a 4 MiB budget");
    q.take(uint64_t{4} << 20, &batch);
    check(batch.size() == 1 && q.empty(), "queue: an item over the budget still goes alone");
    q.take(uint64_t{4} << 20, &batch);
    check(batch.empty(), "queue: empty after the last item");
    check(!dlr::lost_by_replay(dlr::kReplayRestoredMaxBytes) && dlr::lost_by_replay(dlr::kReplayRestoredMaxBytes + 1),
          "replay restores buffers up to 2 MiB");
}

void test_device_reupload() {
    gpu::device_generation::reset_for_tests();
    os::set_write_tracking(false);
    gw::reset_for_testing();
    gw::set_enabled(true);
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    constexpr uint64_t kMiB = uint64_t{1} << 20;
    constexpr uint64_t kMapped = 8 * kMiB;
    std::vector<uint8_t> storage(kMapped + gw::kSlotBytes, 0);
    auto* host = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(storage.data()) + gw::kSlotBytes - 1) &
                                            ~(gw::kSlotBytes - 1));
    const uint64_t base = gw::map_runtime_range(host, kMapped, false);
    check(base != 0, "map runtime range");
    for (uint64_t i = 0; i < kMapped / gw::kSlotBytes; ++i) {
        check(gw::map_slot(base + i * gw::kSlotBytes, host + i * gw::kSlotBytes), "map slot");
    }
    dg::DeviceOptions options;
    options.sink = [](const uint8_t*, size_t) {};
    auto dev = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), options);
    dev->initialize_guest_payload();
    auto make = [&](uint64_t bytes, uint64_t address) {
        dg::GuestResourceDesc d{};
        d.Dimension = 1;
        d.Width = bytes;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleCount = 1;
        d.Layout = 1;
        dg::Resource::Placement place{};
        place.address = address;
        place.heap.Type = dg::HeapType::Default;
        auto r = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource), dg::device_ref(dev.get()), d,
                                                  std::move(place), 0);
        check(r && r->initialize(), "buffer init");
        return r;
    };
    // Two large CPU-visible buffers, a small one (restored by the replay) and a large GPU-only one.
    auto a = make(3 * kMiB, base);
    auto b = make(3 * kMiB, base + 3 * kMiB);
    auto small = make(1 * kMiB, base + 6 * kMiB);
    auto gpu_only = make(4 * kMiB, 0);
    check(a->cpu_address() == base && gpu_only->cpu_address() == 0, "placement");
    // Non-zero bytes: one word per 4 KiB page.
    const auto fill = [&](uint64_t cpu, uint64_t bytes, uint32_t value) {
        for (uint64_t off = 0; off < bytes; off += 4096) {
            check(com::write_guest(cpu + off, value), "guest write");
        }
    };
    fill(base, 3 * kMiB, 0x11);
    fill(base + 3 * kMiB, 3 * kMiB, 0x22);
    fill(base + 6 * kMiB, 1 * kMiB, 0x33);
    const auto flush = [&] {
        gpu::CommandEncoder e;
        dev->begin_submission();
        dev->flush_cpu_buffers(e);
        dev->end_submission();
        return uploads(e);
    };
    constexpr uint64_t kWordsBytes = (3 * kMiB / 4096) * 4;
    auto first = flush();
    check(first[a->id()] == kWordsBytes && first[b->id()] == kWordsBytes, "initial upload of the written words");
    check(flush().empty(), "unchanged buffers are not uploaded again");
    check(dev->device_loss_reupload_stats().recoveries == 0, "no recovery yet");

    // Device recovery: both large buffers re-upload, one per flush under a 4 MiB budget; the small one does not.
    dev->set_device_loss_reupload_budget(4 * kMiB);
    check(gpu::device_generation::note(1), "generation bump");
    auto f1 = flush();
    check(f1[a->id()] == kWordsBytes && f1.count(b->id()) == 0 && f1.count(small->id()) == 0,
          "first flush after the bump re-uploads the first large buffer only");
    auto f2 = flush();
    check(f2[b->id()] == kWordsBytes && f2.count(a->id()) == 0 && f2.count(small->id()) == 0,
          "second flush re-uploads the second large buffer");
    check(flush().empty(), "nothing left after the queue drains");
    const auto stats = dev->device_loss_reupload_stats();
    check(stats.recoveries == 1 && stats.queued == 2 && stats.reset == 2 && stats.flushes_with_reset == 2,
          "stats: one recovery, two buffers queued and reset over two flushes");
    check(stats.gpu_only_lost == 1, "the large GPU-only buffer is counted");

    // A later write after the re-upload is still a normal diff (the shadow holds the bytes again).
    check(com::write_guest(base + 8, uint32_t{0x44}), "guest write");
    auto f3 = flush();
    check(f3[a->id()] == 4 && f3.size() == 1, "a later write uploads only its bytes");
    // No new generation: nothing queued again.
    check(flush().empty() && dev->device_loss_reupload_stats().recoveries == 1, "one reset per generation");
    // A fresh device constructed after an earlier recovery does not spuriously re-upload on its first flush.
    auto dev2 = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), options);
    dev2->initialize_guest_payload();
    {
        gpu::CommandEncoder e;
        dev2->begin_submission();
        dev2->flush_cpu_buffers(e);
        dev2->end_submission();
    }
    check(dev2->device_loss_reupload_stats().recoveries == 0,
          "new device sees current generation on construction (no spurious recovery)");
    gpu::device_generation::reset_for_tests();
}

}  // namespace

int main() {
    test_queue_budget();
    test_device_reupload();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("device_loss_reupload: all tests passed\n");
    return 0;
}
