#pragma once

// Executor-side GPU byte counters the boot report's budget time series reads from another thread
// (guest/budget_series.h). The native executor publishes them about once a second from its own
// thread; nothing here feeds back into any budget or eviction decision.

#include <atomic>
#include <cstdint>

namespace playgta6::gpu {

struct GpuHeapProbe {
    std::atomic<uint64_t> dawn_allocated{0};  // Dawn D3D12 allocator heaps held (GetAllocatorMemoryInfo)
    std::atomic<uint64_t> dawn_used{0};       // of which in use by live resources
    std::atomic<uint64_t> buffer_bytes{0};    // live executor buffers
};

inline GpuHeapProbe& gpu_heap_probe() {
    static GpuHeapProbe probe;
    return probe;
}

}  // namespace playgta6::gpu
