#pragma once
// #2419 bink_rate_log_ms: `[bink-rate]` lines from the lifted Bink export calls. Remembers the frame
// fields of the handle passed in rcx and, at most once per interval, logs the cumulative export
// calls, presents and guest vs. wall clock, so a movie's progress (FrameNum of Frames) can be read
// against presents and time. Off (interval 0) it is never called.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

#include "guest/export_counters.h"

namespace playgta6::guest {

class BinkRateLog {
public:
    // Logs at most every `interval_ms` (0: off) and forgets the remembered handles.
    void configure(uint64_t interval_ms);
    bool active() const { return interval_ms_ != 0; }

    // A call to the Bink export `index` of `bink` with rcx = `rcx`; `read` reads guest memory and
    // `now_ms` is the boot's elapsed wall time.
    void hit(const ExportCounters& bink, size_t index, uint64_t rcx, const ExportReadFn& read, uint64_t now_ms);

private:
    struct Handle {
        uint64_t va = 0;
        uint32_t fields[7] = {};  // Width, Height, Frames, FrameNum, LastFrameNum, FrameRate, FrameRateDiv
    };

    uint64_t interval_ms_ = 0;
    std::atomic<uint64_t> next_ms_{0};
    std::mutex mutex_;
    std::array<Handle, 4> handles_{};
};

}  // namespace playgta6::guest
