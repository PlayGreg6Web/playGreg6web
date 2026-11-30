#pragma once

// Lazy-commit aware helpers for XMem virtual allocations and physical-page transfers (#1077).
// Keeps untouched deferred-commit ranges from faulting into OS private memory during zero checks
// (physical-page unmap/eviction) and XMemTransferMemory copies while preserving exact byte
// semantics.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "os/vmem.h"

namespace playgta6::os::xmem_lazy {

// Returns true when [bytes, bytes + len) is all-zero. If every page in the range is currently in
// an unmaterialized lazy-commit range, returns true immediately with zero page faults and zero
// host commit.
inline bool is_all_zero_or_unmaterialized(const uint8_t* bytes, size_t len) {
    if (len == 0) {
        return true;
    }
    if (bytes == nullptr) {
        return false;
    }
    if (playgta6::os::is_host_range_unmaterialized(bytes, static_cast<uint64_t>(len))) {
        return true;
    }
    size_t i = 0;
    uint64_t acc = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        uint64_t w2 = 0;
        uint64_t w3 = 0;
        std::memcpy(&w0, bytes + i, 8);
        std::memcpy(&w1, bytes + i + 8, 8);
        std::memcpy(&w2, bytes + i + 16, 8);
        std::memcpy(&w3, bytes + i + 24, 8);
        acc |= w0 | w1 | w2 | w3;
        if (acc != 0) {
            return false;
        }
    }
    for (; i + 8 <= len; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bytes + i, 8);
        if (w != 0) {
            return false;
        }
    }
    for (; i < len; ++i) {
        if (bytes[i] != 0) {
            return false;
        }
    }
    return true;
}

// Memmove-equivalent transfer that avoids faulting untouched lazy-commit pages:
//   - unmaterialized zero src -> unmaterialized zero dst: no-op (0 faults, 0 OS commit);
//   - unmaterialized zero src -> mixed/materialized dst: zeroes only materialized segments of dst;
//   - materialized src -> unmaterialized dst (non-overlapping): batch-materializes dst before copy;
//   - all other / overlapping cases: std::memmove.
inline void transfer_lazy_aware(void* dst, const void* src, size_t size) {
    if (size == 0 || dst == src) {
        return;
    }
    const uintptr_t d = reinterpret_cast<uintptr_t>(dst);
    const uintptr_t s = reinterpret_cast<uintptr_t>(src);
    const bool non_overlapping = (d <= s) ? ((s - d) >= size) : ((d - s) >= size);
    if (non_overlapping) {
        const uint64_t len64 = static_cast<uint64_t>(size);
        if (playgta6::os::is_host_range_unmaterialized(src, len64)) {
            if (!playgta6::os::is_host_range_unmaterialized(dst, len64)) {
                playgta6::os::zero_host_range(dst, len64);
            }
            return;
        }
        if (playgta6::os::is_host_range_unmaterialized(dst, len64)) {
            playgta6::os::materialize_host_range(dst, len64);
            std::memcpy(dst, src, size);
            return;
        }
    }
    std::memmove(dst, src, size);
}

}  // namespace playgta6::os::xmem_lazy
