// Native executor: time spent creating GPU resources, and how much of it is in slow creates. Pure
// logic (unit tested in tests/test_profile_windows.cpp). A create at or above kSlowCreateNs (a new
// Dawn resource heap, a committed resource) stalls the pump; the total alone hides those.
#pragma once

#include <cstdint>

namespace playgta6::gpu::native_exec {

inline constexpr uint64_t kSlowCreateNs = 1'000'000;  // 1 ms

struct CreateTimeStats {
    uint64_t total_ns = 0;
    uint64_t slow = 0;
    uint64_t slow_ns = 0;

    void note(uint64_t ns) {
        total_ns += ns;
        if (ns >= kSlowCreateNs) {
            ++slow;
            slow_ns += ns;
        }
    }
};

}  // namespace playgta6::gpu::native_exec
