#pragma once

// In-flight join between the title's async pipeline creations and the pipeline descriptor replay
// (pipeline_replay_model.h). Dawn does not merge a second Create*PipelineAsync for a descriptor that is still
// compiling, so a replay that cannot get ahead of the title makes every pipeline compile twice. The table maps a
// descriptor (its encoded ReplayPipeline) to who compiles it:
//   - the replay claims a descriptor before it creates it; a descriptor the title already asked for is skipped;
//   - the title claims a descriptor before it creates it; one a replay build still compiles is joined: the title
//     waits on the replay's compile (its ticket) instead of starting a second one. The wait stays the title's own
//     (the per-frame pipeline wait budget, the pipeline_pending skips): only what it waits on changes.
// Only a replay build can be joined. The title's own compile completes in the executor thread (ProcessEvents), so
// nothing could wait for it from there.
//
// Pure (no Dawn): the payload is the pipeline handle. A finished outcome is shared with every joined ticket and
// dropped with the last of them; the table keeps no payload after finish().

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace playgta6::gpu::native_exec {

template <class Payload>
struct JoinOutcome {
    bool ok = false;
    std::string message;  // the failure text (ok = false)
    Payload value{};
};

// The title's side of a join: the executor thread polls or waits, a replay builder completes it once.
template <class Payload>
class JoinTicket {
public:
    // True once the build finished; `out` then holds the outcome (moved out: take it once).
    bool take(JoinOutcome<Payload>* out) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!done_) return false;
        *out = std::move(out_);
        return true;
    }
    bool done() const {
        std::lock_guard<std::mutex> lock(mu_);
        return done_;
    }
    // Waits up to `timeout_ns` (UINT64_MAX = no limit); true when the build finished.
    bool wait(uint64_t timeout_ns) {
        std::unique_lock<std::mutex> lock(mu_);
        if (timeout_ns == UINT64_MAX) {
            cv_.wait(lock, [&] { return done_; });
            return true;
        }
        return cv_.wait_for(lock, std::chrono::nanoseconds(timeout_ns), [&] { return done_; });
    }
    void complete(JoinOutcome<Payload> o) {
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (done_) return;
            out_ = std::move(o);
            done_ = true;
        }
        cv_.notify_all();
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool done_ = false;
    JoinOutcome<Payload> out_;
};

struct JoinCounts {
    uint64_t joined = 0;            // title creations attached to a replay compile
    uint64_t joined_failed = 0;     // ... of which the replay compile failed
    uint64_t replay_skipped = 0;    // replay builds skipped: the title had already asked for the descriptor
    uint64_t replay_claimed = 0;    // replay builds started
    uint64_t title_after_replay = 0;  // title creations whose replay build had already finished (Dawn's cache serves them)
    uint64_t title_own = 0;         // title creations nobody else compiled
    uint64_t inflight = 0;          // replay builds now compiling
};

template <class Payload>
class JoinTable {
public:
    using Ticket = JoinTicket<Payload>;
    enum class ReplayClaim { Build, Skip };
    enum class TitleClaim { Own, Joined };

    // The replay is about to create `key`. Skip: the title asked for it (or a replay build of it exists).
    ReplayClaim claim_replay(const std::string& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto [it, fresh] = entries_.try_emplace(key);
        if (!fresh) {
            ++c_.replay_skipped;
            return ReplayClaim::Skip;
        }
        it->second.state = State::ReplayBuilding;
        ++c_.replay_claimed;
        ++c_.inflight;
        return ReplayClaim::Build;
    }

    // The title is about to create `key`. Joined: `*ticket` is the replay compile to wait for. Own: the title
    // compiles it itself, and the replay skips it from now on.
    TitleClaim claim_title(const std::string& key, std::shared_ptr<Ticket>* ticket) {
        std::lock_guard<std::mutex> lock(mu_);
        auto [it, fresh] = entries_.try_emplace(key);
        Entry& e = it->second;
        if (fresh) {
            e.state = State::TitleOwned;
            ++c_.title_own;
            return TitleClaim::Own;
        }
        if (e.state == State::ReplayBuilding) {
            auto t = std::make_shared<Ticket>();
            e.joiners.push_back(t);
            *ticket = std::move(t);
            ++c_.joined;
            return TitleClaim::Joined;
        }
        if (e.state == State::ReplaySettled) ++c_.title_after_replay;
        else ++c_.title_own;
        return TitleClaim::Own;
    }

    // The replay build of `key` finished: every joined ticket gets the outcome. The entry stays (the title's
    // later creations of it compile on their own, served by Dawn's cache).
    void finish(const std::string& key, const JoinOutcome<Payload>& outcome) {
        std::vector<std::shared_ptr<Ticket>> joiners;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = entries_.find(key);
            if (it == entries_.end() || it->second.state != State::ReplayBuilding) return;
            joiners.swap(it->second.joiners);
            it->second.state = State::ReplaySettled;
            --c_.inflight;
            if (!outcome.ok) c_.joined_failed += joiners.size();
        }
        for (auto& t : joiners) t->complete(outcome);
    }

    // The replay cannot finish `key` (stopped, creation refused). True: nobody joined, the entry is gone and a
    // later title creation compiles on its own. False: the title joined meanwhile, so the build has to be
    // finished (or failed with finish()).
    bool abandon(const std::string& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = entries_.find(key);
        if (it == entries_.end() || it->second.state != State::ReplayBuilding) return true;
        if (!it->second.joiners.empty()) return false;
        entries_.erase(it);
        --c_.inflight;
        return true;
    }

    // Number of titles waiting on the replay build of `key`.
    size_t joiners(const std::string& key) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = entries_.find(key);
        return it == entries_.end() ? 0 : it->second.joiners.size();
    }

    // Every replay build still compiling fails its joiners (device lost, executor teardown); the table is empty.
    void clear(const std::string& reason) {
        std::vector<std::shared_ptr<Ticket>> joiners;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto& [key, e] : entries_) {
                if (e.state != State::ReplayBuilding) continue;
                c_.joined_failed += e.joiners.size();
                for (auto& t : e.joiners) joiners.push_back(std::move(t));
            }
            entries_.clear();
            c_.inflight = 0;
        }
        JoinOutcome<Payload> failed;
        failed.message = reason;
        for (auto& t : joiners) t->complete(failed);
    }

    JoinCounts counts() const {
        std::lock_guard<std::mutex> lock(mu_);
        return c_;
    }
    size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return entries_.size();
    }

private:
    enum class State : uint8_t { TitleOwned, ReplayBuilding, ReplaySettled };
    struct Entry {
        State state = State::TitleOwned;
        std::vector<std::shared_ptr<Ticket>> joiners;
    };
    mutable std::mutex mu_;
    std::unordered_map<std::string, Entry> entries_;
    JoinCounts c_;
};

}  // namespace playgta6::gpu::native_exec
