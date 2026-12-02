#pragma once
// Watched-section tracker (#2419): a title's paired "open" / "close" guest functions (a hang
// watchdog's scope push / pop: the watchdog crashes the title once a scope stays open too long)
// are fed in from the lifter's `__playgta6_probe_hit` entry hook (both must be in the build's
// `--probe-functions` list). Per thread it keeps a LIFO stack of open sections with the caller
// (the return address at [rsp] on entry) and the open time, logs the first opens / closes, and
// reports the sections open at least `report_min_ms`. Configured with the boot options
// `section_open_va` / `section_close_va` / `section_report_ms`; off (one branch) when unset.

#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace playgta6::guest {

class SectionTracker {
public:
    struct Open {
        uint64_t caller = 0;
        uint64_t opened_ms = 0;
    };
    using Symbolize = std::function<std::string(uint64_t va)>;
    using LogLine = std::function<void(const std::string& line)>;

    // open_va / close_va 0: off. `log_limit` open/close lines are logged (via `log`), then only counted.
    void configure(uint64_t open_va, uint64_t close_va, uint64_t report_min_ms, uint32_t log_limit = 400);
    void clear();
    bool active() const { return open_va_ != 0 && close_va_ != 0; }
    bool watches(uint64_t va) const { return active() && (va == open_va_ || va == close_va_); }

    // An entry of `va` on guest thread `thread`; true when it was the open or close function.
    bool on_entry(uint64_t va, uint32_t thread, uint64_t caller, uint64_t now_ms, const Symbolize& symbolize,
                  const LogLine& log);

    // {"open_va", "close_va", "opens", "closes", "unmatched_closes", "open_now", "report_min_ms",
    //  "oldest_open_ms", "open": [{"thread", "caller", "caller_fn", "opened_ms", "open_ms", "depth"}]}
    // with every section open at least report_min_ms, oldest first ("" when off).
    std::string report_json(uint64_t now_ms, const Symbolize& symbolize) const;

private:
    uint64_t open_va_ = 0;
    uint64_t close_va_ = 0;
    uint64_t report_min_ms_ = 0;
    uint32_t log_limit_ = 0;
    mutable std::mutex mutex_;
    std::unordered_map<uint32_t, std::vector<Open>> stacks_;
    uint64_t opens_ = 0;
    uint64_t closes_ = 0;
    uint64_t unmatched_closes_ = 0;
    uint64_t logged_ = 0;
};

}  // namespace playgta6::guest
