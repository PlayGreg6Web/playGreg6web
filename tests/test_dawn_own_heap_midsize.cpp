// Dawn D3D12 mid-size resources in heaps of their own (third_party/dawn/0005, #2419). Resources of up to
// 4 MiB normally take a power-of-two block in a 4 MiB buddy heap: a 2.5 MiB buffer costs 4 MiB, and one live
// resource keeps its whole heap. With patch 0005 (PG6_DAWN_PATCHED) and PG6_DAWN_D3D12_OWN_HEAP_MIN_KIB set,
// sizes in [min, max) are committed at their exact size instead, and smaller ones stay sub-allocated. Runs on
// WARP (exit 77 without a D3D12 adapter); synthetic, no game data.

#include <dawn/native/DawnNative.h>
#include <webgpu/webgpu_cpp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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
    // Read by Dawn when the device is created: [1 MiB, 4 MiB) get their own heap.
    _putenv_s("PG6_DAWN_D3D12_OWN_HEAP_MIN_KIB", "1024");
    _putenv_s("PG6_DAWN_D3D12_OWN_HEAP_MAX_KIB", "4096");

    wgpu::InstanceFeatureName ifeats[] = {wgpu::InstanceFeatureName::TimedWaitAny};
    wgpu::InstanceDescriptor idesc{};
    idesc.requiredFeatureCount = 1;
    idesc.requiredFeatures = ifeats;
    // WARP the way the executor's --adapter warp finds it: the CPU adapter of a plain enumeration.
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
        std::printf("test_dawn_own_heap_midsize: SKIP (no D3D12 WARP adapter)\n");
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
        std::printf("test_dawn_own_heap_midsize: SKIP (no device)\n");
        return 77;
    }
    wgpu::Queue queue = device.GetQueue();
    // Dawn's allocator counters drop in device.Tick() once the serial pending at the free completes: submit real
    // work, then tick until it is done (same as test_dawn_pooled_heap_trim).
    wgpu::BufferDescriptor tick_desc{};
    tick_desc.size = 256;
    tick_desc.usage = wgpu::BufferUsage::CopyDst;
    const wgpu::Buffer tick_buf = device.CreateBuffer(&tick_desc);
    auto idle = [&] {
        for (int round = 0; round < 2; ++round) {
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
    auto make = [&](uint64_t size) {
        wgpu::BufferDescriptor bd{};
        bd.size = size;
        bd.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        return device.CreateBuffer(&bd);
    };

    idle();
    const uint64_t base = allocated();
    // 2.5 MiB buffers: a 4 MiB buddy block each without the patch, exactly 2.5 MiB with it.
    constexpr int kMid = 16;
    std::vector<wgpu::Buffer> mid;
    for (int i = 0; i < kMid; ++i) mid.push_back(make(5 * kMiB / 2));
    idle();
    const uint64_t with_mid = allocated();
    // 256 KiB buffers stay sub-allocated either way: 16 of them share one 4 MiB heap.
    constexpr int kSmall = 16;
    std::vector<wgpu::Buffer> small;
    for (int i = 0; i < kSmall; ++i) small.push_back(make(256 * 1024));
    idle();
    const uint64_t with_small = allocated();
    for (wgpu::Buffer& b : mid) b.Destroy();
    mid.clear();
    idle();
    const uint64_t mid_freed = allocated();

    std::printf("allocated MiB: base %.1f, +16x2.5 MiB %.1f, +16x256 KiB %.1f, mid-size freed %.1f\n",
                double(base) / kMiB, double(with_mid) / kMiB, double(with_small) / kMiB, double(mid_freed) / kMiB);
    const uint64_t mid_cost = with_mid - base;
    const uint64_t small_cost = with_small - with_mid;
    CHECK(small_cost <= 4 * kMiB);  // sub-allocated: at most one new 4 MiB heap
#ifdef PG6_DAWN_PATCHED
    CHECK(mid_cost >= kMid * 5 * kMiB / 2 && mid_cost < kMid * 3 * kMiB);  // exact size, not 4 MiB blocks
    CHECK(with_small - mid_freed >= kMid * 5 * kMiB / 2);                   // committed: freed without a trim
#else
    CHECK(mid_cost >= kMid * 4 * kMiB);  // stock Dawn: a 4 MiB block each
#endif
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dawn_own_heap_midsize: ok\n");
    return 0;
}
