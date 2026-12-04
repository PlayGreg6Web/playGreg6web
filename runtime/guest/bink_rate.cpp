#include "guest/bink_rate.h"

#include <cstring>
#include <string>

#include "gpu/present_pacing.h"
#include "os/os_shim.h"
#include "os/win32_kernel.h"

namespace playgta6::guest {

void BinkRateLog::configure(uint64_t interval_ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    interval_ms_ = interval_ms;
    next_ms_.store(0, std::memory_order_relaxed);
    handles_ = {};
}

void BinkRateLog::hit(const ExportCounters& bink, size_t index, uint64_t rcx, const ExportReadFn& read,
                      uint64_t now_ms) {
    const std::string& name = bink.name(index);
    const bool takes_handle = name != "BinkOpenWithOptions" && name.rfind("BinkSet", 0) != 0 && rcx >= 0x10000;
    uint32_t fields[7] = {};
    const bool have = takes_handle && read(rcx, fields, sizeof(fields)) && fields[2] != 0 && fields[2] < 10000000u &&
                      fields[3] <= fields[2] + 1u;
    std::lock_guard<std::mutex> lock(mutex_);
    if (have) {
        Handle* slot = nullptr;
        for (auto& h : handles_) {
            if (h.va == rcx || (slot == nullptr && h.va == 0)) {
                slot = &h;
                if (h.va == rcx) {
                    break;
                }
            }
        }
        if (slot == nullptr) {
            slot = &handles_[0];
        }
        slot->va = rcx;
        std::memcpy(slot->fields, fields, sizeof(fields));
    }
    if (now_ms < next_ms_.load(std::memory_order_relaxed)) {
        return;
    }
    next_ms_.store(now_ms + interval_ms_, std::memory_order_relaxed);
    int64_t qpc = 0;
    (void)os::win32::QueryPerformanceCounter(&qpc);
    std::string line = "[bink-rate] t_ms=" + std::to_string(now_ms) +
                       " presents=" + std::to_string(gpu::present_pacer().stats().presents) +
                       " guest_ms=" + std::to_string(qpc / 1000000) +
                       " stall_ms=" + std::to_string(os::win32::TotalHostStallNs() / 1000000) +
                       " gpu_wait_ms=" + std::to_string(os::win32::TotalHostGpuWaitNs() / 1000000) + " calls:";
    for (size_t i = 0; i < bink.size(); ++i) {
        if (const uint64_t c = bink.calls(i); c != 0) {
            line += " " + bink.name(i) + "=" + std::to_string(c);
        }
    }
    for (size_t i = 0; i < handles_.size(); ++i) {
        const Handle& h = handles_[i];
        if (h.va != 0) {
            line += " h" + std::to_string(i) + "=" + std::to_string(h.fields[3]) + "/" + std::to_string(h.fields[2]) +
                    "@" + std::to_string(h.fields[5]) + ":" + std::to_string(h.fields[6]) + "," +
                    std::to_string(h.fields[0]) + "x" + std::to_string(h.fields[1]);
        }
    }
    os::log(line.c_str());
}

}  // namespace playgta6::guest
