// Wave 7H (#2419): Lock-free Device::stats() verification — ensures zero submit_mutex_
// contention or sleep_for(1ms) stalls while a submitter holds the submit lock, and verifies
// atomic counter accuracy across defer/materialize/cancel/batch-cancel/present transitions.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "gpu/cmd_encoder.h"
#include "gpu/d3d12_guest_objects.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_lockfree_device_stats.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace dg = playgta6::gpu::d3d12_guest;
using playgta6::gpu::CommandEncoder;

CommandEncoder make_create_buffer_packet(uint32_t id, uint64_t size = 256) {
    CommandEncoder enc;
    enc.create_buffer(id, playgta6::GpuBufferUsage::CopyDst | playgta6::GpuBufferUsage::Uniform, size);
    return enc;
}

void test_stats_lock_wait_is_zero() {
    static_assert(dg::Device::kStatsLockWait == std::chrono::milliseconds{0},
                  "Device::stats() must be lock-free with 0 ms lock wait");
    CHECK(dg::Device::kStatsLockWait == std::chrono::milliseconds{0});
}

void test_stats_lockfree_while_submit_blocked() {
    std::atomic<bool> block{false};
    std::atomic<bool> in_sink{false};

    dg::DeviceOptions options;
    options.defer_gpu_objects = true;
    options.sink = [&](const uint8_t*, size_t) {
        if (!block.load(std::memory_order_acquire)) {
            return;
        }
        in_sink.store(true, std::memory_order_release);
        while (block.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    };

    dg::Device dev(options);
    const uint32_t id1 = dev.allocate_id();
    const uint32_t id2 = dev.allocate_id();
    const uint32_t id3 = dev.allocate_id();
    dev.defer_create(id1, make_create_buffer_packet(id1));
    dev.defer_create(id2, make_create_buffer_packet(id2));
    dev.defer_create(id3, make_create_buffer_packet(id3));
    CHECK(dev.cancel_deferred_create(id1));

    const dg::DeviceStats idle = dev.stats();
    CHECK(!idle.submit_lock_busy);
    CHECK(idle.gpu_objects_pending == 2);
    CHECK(idle.gpu_objects_created_on_use == 0);
    CHECK(idle.gpu_objects_never_created == 1);

    block.store(true, std::memory_order_release);
    std::thread submitter([&] { (void)dev.present(); });
    for (int i = 0; i < 2000 && !in_sink.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(in_sink.load(std::memory_order_acquire));

    // Previously 50 calls while submit_mutex_ was held would stall 50 * 100 ms = 5,000 ms.
    // Lock-free atomic loads must finish in a tiny fraction of a millisecond and still report
    // exact gpu_objects_* counters alongside submit_lock_busy == true.
    constexpr int kPolls = 50;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kPolls; ++i) {
        const dg::DeviceStats busy = dev.stats();
        CHECK(busy.submit_lock_busy);
        CHECK(busy.gpu_objects_pending == 2);
        CHECK(busy.gpu_objects_created_on_use == 0);
        CHECK(busy.gpu_objects_never_created == 1);
    }
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    CHECK(elapsed < std::chrono::milliseconds(50));

    block.store(false, std::memory_order_release);
    submitter.join();

    const dg::DeviceStats after = dev.stats();
    CHECK(!after.submit_lock_busy);
    CHECK(after.presents == 1);
    CHECK(after.gpu_objects_pending == 2);
    CHECK(after.gpu_objects_created_on_use == 0);
    CHECK(after.gpu_objects_never_created == 1);
}

void test_deferred_counter_transitions() {
    dg::DeviceOptions options;
    options.defer_gpu_objects = true;
    options.sink = [](const uint8_t*, size_t) {};

    dg::Device dev(options);
    std::array<uint32_t, 5> ids{};
    for (uint32_t& id : ids) {
        id = dev.allocate_id();
        dev.defer_create(id, make_create_buffer_packet(id));
    }
    // Overwriting an existing deferred id must not inflate gpu_objects_pending.
    dev.defer_create(ids[0], make_create_buffer_packet(ids[0], 512));

    auto st = dev.stats();
    CHECK(st.gpu_objects_pending == 5);
    CHECK(st.gpu_objects_created_on_use == 0);
    CHECK(st.gpu_objects_never_created == 0);

    // Materialize ids[0] and ids[1] by referencing them in WriteBuffer packets.
    const uint32_t word = 0x12345678u;
    CommandEncoder use_enc;
    use_enc.write_buffer(ids[0], 0, &word, sizeof(word));
    use_enc.write_buffer(ids[1], 0, &word, sizeof(word));
    dev.submit(use_enc);

    st = dev.stats();
    CHECK(st.gpu_objects_pending == 3);
    CHECK(st.gpu_objects_created_on_use == 2);
    CHECK(st.gpu_objects_never_created == 0);

    // Drop ids[2] via DestroyResource in the command stream (never materialized).
    CommandEncoder destroy_enc;
    destroy_enc.destroy_resource(ids[2]);
    dev.submit(destroy_enc);

    st = dev.stats();
    CHECK(st.gpu_objects_pending == 2);
    CHECK(st.gpu_objects_created_on_use == 2);
    CHECK(st.gpu_objects_never_created == 1);

    // Batch-cancel remaining ids[3], ids[4] (plus already-materialized ids[0] as a no-op).
    const std::array<uint32_t, 3> batch_ids = {ids[0], ids[3], ids[4]};
    std::array<uint8_t, 3> cancelled{};
    dev.cancel_deferred_creates(batch_ids, cancelled.data());
    CHECK(cancelled[0] == 0);
    CHECK(cancelled[1] == 1);
    CHECK(cancelled[2] == 1);

    st = dev.stats();
    CHECK(st.gpu_objects_pending == 0);
    CHECK(st.gpu_objects_created_on_use == 2);
    CHECK(st.gpu_objects_never_created == 3);
}

void test_concurrent_polling_under_heavy_submits() {
    dg::DeviceOptions options;
    options.defer_gpu_objects = true;
    options.sink = [](const uint8_t*, size_t) {};

    dg::Device dev(options);
    std::atomic<bool> done{false};
    constexpr uint64_t kIters = 200;

    std::thread reader([&] {
        uint64_t prev_created = 0;
        uint64_t prev_never = 0;
        uint64_t prev_presents = 0;
        while (!done.load(std::memory_order_acquire)) {
            const dg::DeviceStats st = dev.stats();
            CHECK(st.gpu_objects_created_on_use >= prev_created);
            CHECK(st.gpu_objects_never_created >= prev_never);
            CHECK(st.presents >= prev_presents);
            prev_created = st.gpu_objects_created_on_use;
            prev_never = st.gpu_objects_never_created;
            prev_presents = st.presents;
        }
    });

    const uint32_t payload = 42u;
    for (uint64_t i = 0; i < kIters; ++i) {
        const uint32_t used_id = dev.allocate_id();
        const uint32_t unused_id = dev.allocate_id();
        dev.defer_create(used_id, make_create_buffer_packet(used_id));
        dev.defer_create(unused_id, make_create_buffer_packet(unused_id));

        CommandEncoder enc;
        enc.write_buffer(used_id, 0, &payload, sizeof(payload));
        dev.submit(enc);
        CHECK(dev.cancel_deferred_create(unused_id));
        (void)dev.present();
    }

    done.store(true, std::memory_order_release);
    reader.join();

    const dg::DeviceStats final_st = dev.stats();
    CHECK(!final_st.submit_lock_busy);
    CHECK(final_st.presents == kIters);
    CHECK(final_st.gpu_objects_pending == 0);
    CHECK(final_st.gpu_objects_created_on_use == kIters);
    CHECK(final_st.gpu_objects_never_created == kIters);
}

}  // namespace

int main() {
    test_stats_lock_wait_is_zero();
    test_stats_lockfree_while_submit_blocked();
    test_deferred_counter_transitions();
    test_concurrent_polling_under_heavy_submits();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_lockfree_device_stats: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_lockfree_device_stats: all checks passed\n");
    return 0;
}
