// Dawn D3D12 pooled resource heaps vs ReduceMemoryUsage (third_party/dawn/0004, #2419). Resources of up
// to 4 MiB live in 4 MiB buddy heaps; a heap whose last resource is freed goes into a pool and stays
// allocated. Stock Dawn empties the pools only when the device is destroyed, so the executor's slack trim
// (SlackTrimmer -> dawn::native::ReduceMemoryUsage) frees nothing. With patch 0004 (PG6_DAWN_PATCHED) it
// hands them back. Runs on WARP (exit 77 without a D3D12 adapter); synthetic, no game data.

#include <dawn/native/DawnNative.h>
#include <webgpu/webgpu_cpp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

constexpr uint64_t kWait = 10ull * 1000 * 1000 * 1000;
constexpr uint64_t kMiB = 1ull << 20;
int g_failures = 0;

#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_failures;                                                 \
        }                                                                 \
    } while (0)

}  // namespace

int main() {
    wgpu::InstanceFeatureName ifeats[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = ifeats;
    // WARP the way the executor's --adapter warp finds it: forceFallbackAdapter finds no D3D12 WARP, it is the
    // CPU adapter of a plain enumeration.
    dawn::native::Instance native_instance(&idesc);
    wgpu::Instance instance(native_instance.Get());
    wgpu::RequestAdapterOptions aopts{};
    aopts.backendType = wgpu::BackendType::D3D12;
    wgpu::Adapter adapter;
    for (dawn::native::Adapter& cand : native_instance.EnumerateAdapters(&aopts)) {
        wgpu::AdapterInfo ci;
        wgpu::Adapter(cand.Get()).GetInfo(&ci);
        if (ci.adapterType != wgpu::AdapterType::CPU) continue;
        wgpuAdapterAddRef(cand.Get());
        adapter = wgpu::Adapter::Acquire(cand.Get());
        break;
    }
    if (!adapter) {
        std::printf("test_dawn_pooled_heap_trim: SKIP (no D3D12 WARP adapter)\n");
        return 77;
    }
    wgpu::DeviceDescriptor ddesc{};
    wgpu::Device device;
    instance.WaitAny(adapter.RequestDevice(
                         &ddesc, wgpu::CallbackMode::WaitAnyOnly,
                         [](wgpu::RequestDeviceStatus s, wgpu::Device d, wgpu::StringView, wgpu::Device* out) {
                             if (s == wgpu::RequestDeviceStatus::Success) *out = std::move(d);
                         },
                         &device),
                     kWait);
    if (!device) {
        std::printf("test_dawn_pooled_heap_trim: SKIP (no device)\n");
        return 77;
    }
    wgpu::Queue queue = device.GetQueue();
    // Dawn frees memory (and its allocator counters drop) in device.Tick() once the serial pending at the free
    // completes, and Tick() does nothing when no submitted work is outstanding: submit real work, then tick
    // until it is done (no WaitAny first, it would mark the work complete before Tick sees it).
    wgpu::BufferDescriptor tick_desc{};
    tick_desc.size = 256;
    tick_desc.usage = wgpu::BufferUsage::CopyDst;
    const wgpu::Buffer tick_buf = device.CreateBuffer(&tick_desc);
    auto idle = [&] {
        for (int round = 0; round < 2; ++round) {  // the second round completes the serial of frees made in the first
            const uint32_t word = 0;
            queue.WriteBuffer(tick_buf, 0, &word, sizeof(word));
            queue.Submit(0, nullptr);
            for (int t = 0; t < 50; ++t) {
                device.Tick();
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    };
    auto allocated = [&] { return dawn::native::GetAllocatorMemoryInfo(device.Get()).totalAllocatedMemory; };

    idle();
    const uint64_t base = allocated();
    // 3 MiB buffers: each rounds up to a whole 4 MiB buddy heap of its own.
    constexpr int kCount = 32;
    std::vector<wgpu::Buffer> bufs;
    for (int i = 0; i < kCount; ++i) {
        wgpu::BufferDescriptor bd{};
        bd.size = 3 * kMiB;
        bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        bufs.push_back(device.CreateBuffer(&bd));
    }
    idle();
    const uint64_t live = allocated();
    CHECK(live >= base + kCount * 4 * kMiB);

    for (wgpu::Buffer& b : bufs) b.Destroy();
    bufs.clear();
    idle();
    const uint64_t pooled = allocated();  // the emptied heaps sit in the pools
    CHECK(pooled >= base + kCount * 4 * kMiB);

    dawn::native::ReduceMemoryUsage(device.Get());
    idle();
    const uint64_t trimmed = allocated();
    std::printf("allocated MiB: base %llu, live %llu, freed %llu, after ReduceMemoryUsage %llu\n",
                (unsigned long long)(base / kMiB), (unsigned long long)(live / kMiB), (unsigned long long)(pooled / kMiB),
                (unsigned long long)(trimmed / kMiB));
    const uint64_t freed = pooled > trimmed ? pooled - trimmed : 0;
#ifdef PG6_DAWN_PATCHED
    CHECK(freed >= (kCount - 1) * 4 * kMiB);  // 0004: the pooled heaps are handed back
#else
    CHECK(freed < kCount * 4 * kMiB / 2);  // stock Dawn keeps them; if this fails, upstream fixed it and 0004 can go
#endif

    // Verify the executor's zero-WriteBuffer drain sequence (native_executor.cpp trim_dawn_slack_values, #2419, #663):
    // ReduceMemoryUsage() returns false on D3D12, so submitting an empty batch and looping DeviceTick() until idle
    // (never WaitAny first) must both retire freshly-destroyed 3 MiB buffers into buddy pools and release those
    // pooled 4 MiB ID3D12Heaps after the second ReduceMemoryUsage() + Submit + DeviceTick().
    auto drain_submit_tick = [&] {
        queue.Submit(0, nullptr);
        const auto t0 = std::chrono::steady_clock::now();
        bool done = false;
        while (true) {
            if (!dawn::native::DeviceTick(device.Get())) {
                done = true;
                break;
            }
            const auto ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            if (ms >= 500) break;
            std::this_thread::yield();
        }
        instance.ProcessEvents();
        return done;
    };
    {
        std::vector<wgpu::Buffer> bufs2;
        for (int i = 0; i < kCount; ++i) {
            wgpu::BufferDescriptor bd{};
            bd.size = 3 * kMiB;
            bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
            bufs2.push_back(device.CreateBuffer(&bd));
        }
        for (wgpu::Buffer& b : bufs2) b.Destroy();
        bufs2.clear();

        // Step 1: retire freshly-destroyed buffers into the 4 MiB buddy heap pools.
        CHECK(drain_submit_tick());
        const uint64_t pooled2 = allocated();
        CHECK(pooled2 >= base + kCount * 4 * kMiB);

        // Step 2: ReduceMemoryUsage() returns false on D3D12; Step 3: Submit + DeviceTick() releases the heaps.
        const bool more = dawn::native::ReduceMemoryUsage(device.Get());
        CHECK(!more);
        CHECK(drain_submit_tick());
        const uint64_t trimmed2 = allocated();
        const uint64_t freed2 = pooled2 > trimmed2 ? pooled2 - trimmed2 : 0;
        std::printf("executor drain MiB: pooled %llu, after Reduce+Submit+DeviceTick %llu (freed %llu)\n",
                    (unsigned long long)(pooled2 / kMiB), (unsigned long long)(trimmed2 / kMiB),
                    (unsigned long long)(freed2 / kMiB));
#ifdef PG6_DAWN_PATCHED
        CHECK(freed2 >= (kCount - 1) * 4 * kMiB);
#else
        CHECK(freed2 < kCount * 4 * kMiB / 2);
#endif
    }

    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dawn_pooled_heap_trim: ok\n");
    return 0;
}
