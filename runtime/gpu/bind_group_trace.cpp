#include "gpu/bind_group_trace.h"

#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>

#include "abi/playgta6_abi.h"

namespace playgta6::gpu::bind_group_trace {

namespace detail {
std::atomic<bool> g_enabled{false};
}

namespace {

constexpr size_t kMaxTrackedIds = size_t{1} << 18;
constexpr uint32_t kLogFirstHits = 16;

struct Retired {
    Reason reason = Reason::Other;
    bool emitted = false;      // its DestroyResource is written
    uint64_t execute_seq = 0;  // executes counted when the id was retired
};

struct State {
    std::mutex mutex;
    LogFn log;
    uint32_t summary_every = 0;
    uint32_t logged_hits = 0;
    std::unordered_map<uint32_t, Retired> retired;
    std::deque<uint32_t> retire_order;  // oldest first; may name ids already erased or re-retired
    Stats stats;
};

State& state() {
    static State s;
    return s;
}

thread_local Reason t_reason = Reason::Other;

uint32_t read_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

template <typename Fn>
void for_each_packet(std::span<const uint8_t> bytes, Fn&& fn) {
    size_t off = 0;
    while (off + sizeof(GpuPacketHeader) <= bytes.size()) {
        GpuPacketHeader h{};
        std::memcpy(&h, bytes.data() + off, sizeof(h));
        const size_t next = off + sizeof(GpuPacketHeader) + h.payload_bytes;
        if (next > bytes.size()) {
            return;
        }
        fn(static_cast<GpuOpcode>(h.opcode), bytes.data() + off + sizeof(GpuPacketHeader), h.payload_bytes);
        off = next;
    }
}

void append_reason_counts(std::string& out, const uint64_t (&counts)[static_cast<size_t>(Reason::Count)]) {
    out += '{';
    bool first = true;
    for (size_t i = 0; i < static_cast<size_t>(Reason::Count); ++i) {
        if (counts[i] == 0) {
            continue;
        }
        if (!first) {
            out += ',';
        }
        first = false;
        out += '"';
        out += reason_name(static_cast<Reason>(i));
        out += "\":";
        out += std::to_string(counts[i]);
    }
    out += '}';
}

std::string summary_json_locked(const State& s) {
    const Stats& st = s.stats;
    std::string out = "{\"retired\":" + std::to_string(st.retired) + ",\"executes\":" + std::to_string(st.executes) +
                      ",\"reexecutes\":" + std::to_string(st.reexecutes) +
                      ",\"sets_checked\":" + std::to_string(st.sets_checked) +
                      ",\"retired_sets\":" + std::to_string(st.retired_sets) +
                      ",\"retired_sets_reexec\":" + std::to_string(st.retired_sets_reexec) + ",\"by_reason\":";
    append_reason_counts(out, st.retired_sets_by_reason);
    out += ",\"reexec_by_reason\":";
    append_reason_counts(out, st.retired_sets_reexec_by_reason);
    out += ",\"emitted_sets\":" + std::to_string(st.emitted_sets) + ",\"emitted_by_reason\":";
    append_reason_counts(out, st.emitted_sets_by_reason);
    out += ",\"tracked_ids\":" + std::to_string(s.retired.size()) + '}';
    return out;
}

}  // namespace

const char* reason_name(Reason r) noexcept {
    switch (r) {
    case Reason::Other: return "other";
    case Reason::BudgetPass: return "budget_pass";
    case Reason::BudgetDrained: return "budget_drained";
    case Reason::EpochEvict: return "epoch_evict";
    case Reason::RefreshOwned: return "refresh_owned";
    case Reason::Present: return "present";
    case Reason::Invalidate: return "invalidate";
    case Reason::TextureReplaced: return "texture_replaced";
    case Reason::ListDestroyed: return "list_destroyed";
    case Reason::SharedDuplicate: return "shared_duplicate";
    case Reason::BindRebuild: return "bind_rebuild";
    case Reason::Count: break;
    }
    return "?";
}

void enable(LogFn log, uint32_t summary_every_executes) {
    State& s = state();
    std::lock_guard lock(s.mutex);
    s.log = std::move(log);
    s.summary_every = summary_every_executes;
    s.logged_hits = 0;
    s.retired.clear();
    s.retire_order.clear();
    s.stats = Stats{};
    detail::g_enabled.store(true, std::memory_order_relaxed);
}

void disable() {
    detail::g_enabled.store(false, std::memory_order_relaxed);
    State& s = state();
    std::lock_guard lock(s.mutex);
    s.log = nullptr;
    s.retired.clear();
    s.retire_order.clear();
    s.stats = Stats{};
}

ReasonScope::ReasonScope(Reason r) noexcept : prev_(t_reason), active_(enabled()) {
    if (active_) {
        t_reason = r;
    }
}

ReasonScope::~ReasonScope() {
    if (active_) {
        t_reason = prev_;
    }
}

void note_retire(uint32_t id) {
    if (!enabled() || id == 0) {
        return;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (!s.retired.try_emplace(id, Retired{t_reason, false, s.stats.executes}).second) {
        return;
    }
    ++s.stats.retired;
    s.retire_order.push_back(id);
    // Bounded: the oldest retirements go first (a set of one of those is no longer classified).
    while (s.retired.size() > kMaxTrackedIds || s.retire_order.size() > 2 * kMaxTrackedIds) {
        s.retired.erase(s.retire_order.front());
        s.retire_order.pop_front();
    }
}

void note_destroy_emitted(uint32_t id) {
    if (!enabled() || id == 0) {
        return;
    }
    State& s = state();
    std::lock_guard lock(s.mutex);
    if (const auto it = s.retired.find(id); it != s.retired.end()) {
        it->second.emitted = true;
    }
}

void check_execute(std::span<const uint8_t> prelude, std::span<const uint8_t> list, uint32_t executions) {
    if (!enabled()) {
        return;
    }
    State& s = state();
    std::string line;
    LogFn log;
    {
        std::lock_guard lock(s.mutex);
        Stats& st = s.stats;
        ++st.executes;
        const bool reexec = executions > 1;
        if (reexec) {
            ++st.reexecutes;
        }
        const auto created = [&](GpuOpcode op, const uint8_t* p, uint32_t len) {
            if (op == GpuOpcode::CreateBindGroup2 && len >= sizeof(GpuCreateBindGroup2Payload)) {
                s.retired.erase(read_u32(p + offsetof(GpuCreateBindGroup2Payload, id)));
            }
        };
        for_each_packet(prelude, created);
        for_each_packet(list, [&](GpuOpcode op, const uint8_t* p, uint32_t len) {
            if (op == GpuOpcode::CreateBindGroup2) {
                created(op, p, len);
                return;
            }
            if (op != GpuOpcode::SetBindGroup2 || len < sizeof(GpuSetBindGroup2Payload)) {
                return;
            }
            ++st.sets_checked;
            const uint32_t id = read_u32(p + offsetof(GpuSetBindGroup2Payload, bind_group_id));
            const auto it = s.retired.find(id);
            if (it == s.retired.end()) {
                return;
            }
            const size_t r = static_cast<size_t>(it->second.reason);
            ++st.retired_sets;
            ++st.retired_sets_by_reason[r];
            if (reexec) {
                ++st.retired_sets_reexec;
                ++st.retired_sets_reexec_by_reason[r];
            }
            if (it->second.emitted) {
                ++st.emitted_sets;
                ++st.emitted_sets_by_reason[r];
            }
            if (s.log && s.logged_hits < kLogFirstHits && it->second.emitted) {
                ++s.logged_hits;
                line += "[bg_trace_rt] {\"retired_set\":" + std::to_string(id) + ",\"reason\":\"" +
                        reason_name(it->second.reason) + "\",\"executions\":" + std::to_string(executions) +
                        ",\"executes_since_retire\":" + std::to_string(st.executes - it->second.execute_seq) +
                        "}\n";
            }
        });
        if (s.log && s.summary_every != 0 && st.executes % s.summary_every == 0) {
            line += "[bg_trace_rt] {\"summary\":" + summary_json_locked(s) + "}\n";
        }
        if (!line.empty()) {
            log = s.log;
        }
    }
    if (log) {
        if (line.back() == '\n') {
            line.pop_back();
        }
        log(line);
    }
}

Stats stats() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    Stats out = s.stats;
    out.tracked_ids = s.retired.size();
    return out;
}

std::string summary_json() {
    State& s = state();
    std::lock_guard lock(s.mutex);
    return summary_json_locked(s);
}

}  // namespace playgta6::gpu::bind_group_trace
