#pragma once
// Backlog A4: counts the title's file opens whose path names audio (the audio archives that hold
// the music metadata and streams), so the boot report separates "the archive never opened" from
// "it opened and the music controller still never started". Counts only; a path is never stored,
// only a short FNV-1a hash of the first few failed audio paths.
//
// The title probes for optional loose/changeset override files before it uses the packed archive, so a
// file-not-found open is an expected "probe miss", not a failure. Misses are counted apart from real
// failures (access denied, sharing violation, read or path-mapping errors) and only per path hash.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace playgta6::os::audio_files {

inline bool path_names_audio(std::string_view path) {
    // ASCII case-insensitive search for "audio".
    constexpr std::string_view kKey = "audio";
    if (path.size() < kKey.size()) return false;
    for (size_t i = 0; i + kKey.size() <= path.size(); ++i) {
        size_t k = 0;
        while (k < kKey.size()) {
            char c = path[i + k];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            if (c != kKey[k]) break;
            ++k;
        }
        if (k == kKey.size()) return true;
    }
    return false;
}

inline uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
    }
    return h;
}

enum class Outcome { Ok, NotFound, Failed };

struct Stats {
    static constexpr int kFailedHashes = 8;
    static constexpr size_t kNotFoundSlots = 64;
    std::atomic<uint64_t> opens_total{0};
    std::atomic<uint64_t> opens_not_found{0};
    std::atomic<uint64_t> opens_failed{0};
    std::atomic<uint64_t> audio_opens{0};
    std::atomic<uint64_t> audio_open_ok{0};
    std::atomic<uint64_t> audio_open_not_found{0};
    std::atomic<uint64_t> audio_open_failed{0};
    std::atomic<uint64_t> failed_hash[kFailedHashes]{};
    std::atomic<uint32_t> failed_hash_count{0};

    void record(std::string_view path, Outcome outcome) {
        opens_total.fetch_add(1, std::memory_order_relaxed);
        if (outcome == Outcome::NotFound) {
            opens_not_found.fetch_add(1, std::memory_order_relaxed);
            note_not_found(fnv1a(path));
        } else if (outcome == Outcome::Failed) {
            opens_failed.fetch_add(1, std::memory_order_relaxed);
        }
        if (!path_names_audio(path)) return;
        audio_opens.fetch_add(1, std::memory_order_relaxed);
        switch (outcome) {
            case Outcome::Ok:
                audio_open_ok.fetch_add(1, std::memory_order_relaxed);
                return;
            case Outcome::NotFound:
                audio_open_not_found.fetch_add(1, std::memory_order_relaxed);
                return;
            case Outcome::Failed:
                break;
        }
        audio_open_failed.fetch_add(1, std::memory_order_relaxed);
        const uint32_t slot = failed_hash_count.fetch_add(1, std::memory_order_relaxed);
        if (slot < kFailedHashes) failed_hash[slot].store(fnv1a(path), std::memory_order_relaxed);
    }

    void reset() {
        opens_total = 0;
        opens_not_found = 0;
        opens_failed = 0;
        audio_opens = 0;
        audio_open_ok = 0;
        audio_open_not_found = 0;
        audio_open_failed = 0;
        failed_hash_count = 0;
        for (auto& h : failed_hash) h = 0;
        std::lock_guard<std::mutex> lock(nf_mutex_);
        nf_.clear();
        nf_overflow_ = 0;
    }

    // Not-found probes recorded for one path hash (0 if never seen or the table overflowed).
    uint64_t not_found_count(uint64_t hash) const {
        std::lock_guard<std::mutex> lock(nf_mutex_);
        for (const auto& e : nf_) {
            if (e.hash == hash) return e.count;
        }
        return 0;
    }

    std::string to_json() const {
        std::string o = "{\"opens_total\": " + std::to_string(opens_total.load()) +
                        ", \"opens_not_found\": " + std::to_string(opens_not_found.load()) +
                        ", \"opens_failed\": " + std::to_string(opens_failed.load()) +
                        ", \"audio_opens\": " + std::to_string(audio_opens.load()) +
                        ", \"audio_open_ok\": " + std::to_string(audio_open_ok.load()) +
                        ", \"audio_open_not_found\": " + std::to_string(audio_open_not_found.load()) +
                        ", \"audio_open_failed\": " + std::to_string(audio_open_failed.load()) +
                        ", \"failed_path_hashes\": [";
        const uint32_t n = failed_hash_count.load();
        for (uint32_t i = 0; i < n && i < static_cast<uint32_t>(kFailedHashes); ++i) {
            char b[24];
            std::snprintf(b, sizeof b, "%016llx", static_cast<unsigned long long>(failed_hash[i].load()));
            o += (i == 0 ? "\"" : ", \"") + std::string(b) + "\"";
        }
        o += "], \"not_found_probes\": [";
        std::vector<NotFound> nf;
        uint64_t overflow = 0;
        {
            std::lock_guard<std::mutex> lock(nf_mutex_);
            nf = nf_;
            overflow = nf_overflow_;
        }
        std::stable_sort(nf.begin(), nf.end(), [](const NotFound& a, const NotFound& b) { return a.count > b.count; });
        for (size_t i = 0; i < nf.size(); ++i) {
            char b[64];
            std::snprintf(b, sizeof b, "{\"hash\": \"%016llx\", \"count\": %llu}",
                          static_cast<unsigned long long>(nf[i].hash), static_cast<unsigned long long>(nf[i].count));
            o += (i == 0 ? "" : ", ") + std::string(b);
        }
        return o + "], \"not_found_overflow\": " + std::to_string(overflow) + "}";
    }

private:
    struct NotFound {
        uint64_t hash;
        uint64_t count;
    };

    void note_not_found(uint64_t hash) {
        std::lock_guard<std::mutex> lock(nf_mutex_);
        for (auto& e : nf_) {
            if (e.hash == hash) {
                ++e.count;
                return;
            }
        }
        if (nf_.size() < kNotFoundSlots) {
            nf_.push_back({hash, 1});
        } else {
            ++nf_overflow_;
        }
    }

    mutable std::mutex nf_mutex_;
    std::vector<NotFound> nf_;
    uint64_t nf_overflow_ = 0;
};

inline Stats& stats() {
    static Stats s;
    return s;
}

}  // namespace playgta6::os::audio_files
