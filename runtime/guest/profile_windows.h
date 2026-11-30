// Time-window split of the guest profiler's collapsed stacks (--profile-split-ms in boot_main).
// Pure logic, no host calls (unit tested in tests/test_profile_windows.cpp). N split points make
// N+1 half-open windows [start, s0), [s0, s1) ... [s(N-1), end); a sample taken exactly at a split
// point belongs to the window that starts there.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace playgta6::guest {

// At most this many split points, so at most kMaxProfileSplits + 1 files per run.
inline constexpr size_t kMaxProfileSplits = 64;

// "<ms>[,<ms>...]" -> sorted, unique split points. False on an empty or non-numeric item or more
// than kMaxProfileSplits points; `out` is untouched then.
inline bool parse_profile_splits(const std::string& list, std::vector<uint64_t>& out) {
    std::vector<uint64_t> splits;
    for (size_t at = 0; at <= list.size();) {
        const size_t comma = std::min(list.find(',', at), list.size());
        const std::string item = list.substr(at, comma - at);
        char* end = nullptr;
        const uint64_t ms = std::strtoull(item.c_str(), &end, 0);
        if (end == item.c_str() || *end != '\0') return false;
        splits.push_back(ms);
        at = comma + 1;
    }
    std::sort(splits.begin(), splits.end());
    splits.erase(std::unique(splits.begin(), splits.end()), splits.end());
    if (splits.size() > kMaxProfileSplits) return false;
    out = std::move(splits);
    return true;
}

// Window of a sample taken `run_ms` into the run.
inline size_t profile_window_index(const std::vector<uint64_t>& splits, uint64_t run_ms) {
    return static_cast<size_t>(std::upper_bound(splits.begin(), splits.end(), run_ms) - splits.begin());
}

// File name suffix of window `w`: "<from>-<to>ms" ("end" for the last window). Window 0 starts at
// the profiler's --profile-start-ms.
inline std::string profile_window_label(const std::vector<uint64_t>& splits, uint64_t start_ms, size_t w) {
    const uint64_t from = w == 0 ? start_ms : splits[w - 1];
    const std::string to = w < splits.size() ? std::to_string(splits[w]) : "end";
    return std::to_string(from) + "-" + to + "ms";
}

// Collapsed stacks per window, each bounded to `max_keys` distinct stacks (a stack already in the
// window keeps counting; a new one past the bound is dropped and counted).
class ProfileWindows {
public:
    void configure(size_t splits, size_t max_keys) {
        windows_.assign(splits == 0 ? 0 : splits + 1, {});
        max_keys_ = max_keys;
        dropped_ = 0;
    }
    size_t size() const { return windows_.size(); }
    uint64_t dropped() const { return dropped_; }
    const std::map<std::string, uint64_t>& window(size_t w) const { return windows_[w]; }

    void add(size_t w, const std::string& stack) {
        if (w >= windows_.size()) return;
        auto& m = windows_[w];
        auto it = m.find(stack);
        if (it != m.end()) {
            ++it->second;
        } else if (m.size() < max_keys_) {
            m.emplace(stack, 1);
        } else {
            ++dropped_;
        }
    }

    // flamegraph.pl input of window `w`.
    std::string text(size_t w) const {
        std::string out;
        for (const auto& [stack, n] : windows_[w]) out += stack + " " + std::to_string(n) + "\n";
        return out;
    }

private:
    std::vector<std::map<std::string, uint64_t>> windows_;
    size_t max_keys_ = 0;
    uint64_t dropped_ = 0;
};

}  // namespace playgta6::guest
