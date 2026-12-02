#include "guest/section_tracker.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>

namespace playgta6::guest {

void SectionTracker::configure(uint64_t open_va, uint64_t close_va, uint64_t report_min_ms, uint32_t log_limit) {
    std::lock_guard<std::mutex> lock(mutex_);
    open_va_ = open_va;
    close_va_ = close_va;
    report_min_ms_ = report_min_ms;
    log_limit_ = log_limit;
    stacks_.clear();
    opens_ = closes_ = unmatched_closes_ = logged_ = 0;
}

void SectionTracker::clear() {
    configure(0, 0, 0, 0);
}

bool SectionTracker::on_entry(uint64_t va, uint32_t thread, uint64_t caller, uint64_t now_ms,
                              const Symbolize& symbolize, const LogLine& log) {
    if (!watches(va)) {
        return false;
    }
    const bool open = va == open_va_;
    uint64_t opened_ms = 0;
    size_t depth = 0;
    bool unmatched = false;
    bool log_it = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<Open>& stack = stacks_[thread];
        if (open) {
            stack.push_back(Open{caller, now_ms});
            ++opens_;
        } else if (stack.empty()) {
            unmatched = true;
            ++unmatched_closes_;
        } else {
            opened_ms = stack.back().opened_ms;
            stack.pop_back();
            ++closes_;
        }
        depth = stack.size();
        if (logged_ < log_limit_) {
            ++logged_;
            log_it = true;
        }
    }
    if (log_it && log) {
        char line[256];
        const std::string fn = symbolize ? symbolize(caller) : std::string();
        if (open) {
            std::snprintf(line, sizeof(line), "[section] t=%" PRIu64 " thread=%u open caller=0x%" PRIx64 " %s depth=%zu",
                          now_ms, thread, caller, fn.c_str(), depth);
        } else {
            std::snprintf(line, sizeof(line),
                          "[section] t=%" PRIu64 " thread=%u close caller=0x%" PRIx64 " %s depth=%zu %s%" PRIu64 "ms",
                          now_ms, thread, caller, fn.c_str(), depth, unmatched ? "unmatched " : "held=",
                          unmatched ? 0 : now_ms - std::min(now_ms, opened_ms));
        }
        log(line);
    }
    return true;
}

std::string SectionTracker::report_json(uint64_t now_ms, const Symbolize& symbolize) const {
    struct Row {
        uint32_t thread;
        size_t depth;
        Open open;
    };
    std::vector<Row> rows;
    uint64_t opens = 0, closes = 0, unmatched = 0, open_now = 0, oldest = 0;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!active()) {
            return "";
        }
        opens = opens_;
        closes = closes_;
        unmatched = unmatched_closes_;
        for (const auto& [thread, stack] : stacks_) {
            open_now += stack.size();
            for (size_t i = 0; i < stack.size(); ++i) {
                const uint64_t age = now_ms - std::min(now_ms, stack[i].opened_ms);
                oldest = std::max(oldest, age);
                if (age >= report_min_ms_) {
                    rows.push_back(Row{thread, i + 1, stack[i]});
                }
            }
        }
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
        return a.open.opened_ms != b.open.opened_ms ? a.open.opened_ms < b.open.opened_ms : a.thread < b.thread;
    });
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "{\"open_va\": \"0x%" PRIx64 "\", \"close_va\": \"0x%" PRIx64 "\", \"opens\": %" PRIu64
                  ", \"closes\": %" PRIu64 ", \"unmatched_closes\": %" PRIu64 ", \"open_now\": %" PRIu64
                  ", \"report_min_ms\": %" PRIu64 ", \"oldest_open_ms\": %" PRIu64 ", \"open\": [",
                  open_va_, close_va_, opens, closes, unmatched, open_now, report_min_ms_, oldest);
    std::string o = buf;
    for (size_t i = 0; i < rows.size() && i < 64; ++i) {
        const Row& r = rows[i];
        // Symbols are "sub_<hex>+0x<hex>" or "(no lifted function)": nothing to escape.
        const std::string fn = symbolize ? symbolize(r.open.caller) : std::string();
        std::snprintf(buf, sizeof(buf),
                      "%s{\"thread\": %u, \"caller\": \"0x%" PRIx64 "\", \"caller_fn\": \"%s\", \"opened_ms\": %" PRIu64
                      ", \"open_ms\": %" PRIu64 ", \"depth\": %zu}",
                      i == 0 ? "" : ", ", r.thread, r.open.caller, fn.c_str(), r.open.opened_ms,
                      now_ms - std::min(now_ms, r.open.opened_ms), r.depth);
        o += buf;
    }
    o += "]}";
    return o;
}

}  // namespace playgta6::guest
