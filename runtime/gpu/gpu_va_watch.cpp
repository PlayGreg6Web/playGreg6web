#include "gpu/gpu_va_watch.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>

#include "os/os_shim.h"
#include "os/win32_sync.h"

namespace playgta6::gpu::va_watch {

namespace detail {
std::atomic<bool> g_active{false};
std::atomic<uint64_t> g_frame{0};
}  // namespace detail

namespace {

struct Range {
    uint64_t begin = 0;
    uint64_t end = 0;  // exclusive
    std::string label;
};

struct EventKey {
    std::string kind;
    uint64_t va = 0;
    std::string detail;
};

struct EventKeyView {
    std::string_view kind;
    uint64_t va = 0;
    std::string_view detail;
};

struct EventKeyLess {
    using is_transparent = void;

    template <typename A, typename B>
    bool operator()(const A& a, const B& b) const noexcept {
        if (a.va != b.va) {
            return a.va < b.va;
        }
        const std::string_view ak(a.kind);
        const std::string_view bk(b.kind);
        if (ak != bk) {
            return ak < bk;
        }
        return std::string_view(a.detail) < std::string_view(b.detail);
    }
};

struct HandleEntry {
    uint64_t va = 0;
    std::string label;
};

struct State {
    std::mutex mutex;
    std::vector<Range> ranges;
    std::vector<std::pair<uint32_t, uint32_t>> texture_sizes;
    std::vector<Event> event_list;
    std::map<EventKey, size_t, EventKeyLess> event_index;
    std::unordered_map<uint64_t, HandleEntry> handles;
};

State& state() {
    static State s;
    return s;
}

// Lock-free fast-reject mirrors maintained under State::mutex so watched-mode misses on
// unrelated GPU addresses or unwatched descriptor copies avoid taking the mutex.
std::atomic<bool> g_has_ranges{false};
std::atomic<bool> g_has_handles{false};
std::atomic<uint64_t> g_range_min{UINT64_MAX};
std::atomic<uint64_t> g_range_max{0};

void sync_range_bounds_locked(const State& s) {
    if (s.ranges.empty()) {
        g_has_ranges.store(false, std::memory_order_release);
        g_range_min.store(UINT64_MAX, std::memory_order_release);
        g_range_max.store(0, std::memory_order_release);
        return;
    }
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    for (const Range& r : s.ranges) {
        if (r.begin < lo) {
            lo = r.begin;
        }
        if (r.end > hi) {
            hi = r.end;
        }
    }
    g_range_min.store(lo, std::memory_order_release);
    g_range_max.store(hi, std::memory_order_release);
    g_has_ranges.store(true, std::memory_order_release);
}

inline uint64_t saturating_end(uint64_t va, uint64_t size) {
    const uint64_t span = size == 0 ? 1 : size;
    return span > UINT64_MAX - va ? UINT64_MAX : va + span;
}

// Zero-alloc decimal / lowercase-hex formatting helpers.
size_t format_u64(char* dst, uint64_t v) {
    char tmp[24];
    size_t n = 0;
    do {
        tmp[n++] = static_cast<char>('0' + (v % 10));
        v /= 10;
    } while (v != 0);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = tmp[n - 1 - i];
    }
    return n;
}

size_t format_hex(char* dst, uint64_t v) {
    static constexpr char kHex[] = "0123456789abcdef";
    dst[0] = '0';
    dst[1] = 'x';
    char tmp[16];
    size_t n = 0;
    do {
        tmp[n++] = kHex[v & 0xFu];
        v >>= 4;
    } while (v != 0);
    for (size_t i = 0; i < n; ++i) {
        dst[2 + i] = tmp[n - 1 - i];
    }
    return 2 + n;
}

inline void append_u64(std::string& out, uint64_t v) {
    char tmp[24];
    out.append(tmp, format_u64(tmp, v));
}

inline void append_hex(std::string& out, uint64_t v) {
    char tmp[20];
    out.append(tmp, format_hex(tmp, v));
}

inline size_t append_sv_buf(char* dst, std::string_view sv) {
    if (!sv.empty()) {
        std::memcpy(dst, sv.data(), sv.size());
    }
    return sv.size();
}

bool parse_u64(std::string_view s, uint64_t* out) {
    if (s.empty()) {
        return false;
    }
    int base = 10;
    if (s.size() > 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16;
        s.remove_prefix(2);
    }
    uint64_t v = 0;
    for (const char c : s) {
        uint64_t d;
        if (c >= '0' && c <= '9') {
            d = static_cast<uint64_t>(c - '0');
        } else if (base == 16 && c >= 'a' && c <= 'f') {
            d = static_cast<uint64_t>(c - 'a' + 10);
        } else if (base == 16 && c >= 'A' && c <= 'F') {
            d = static_cast<uint64_t>(c - 'A' + 10);
        } else {
            return false;
        }
        if (d >= static_cast<uint64_t>(base) || v > (UINT64_MAX - d) / static_cast<uint64_t>(base)) {
            return false;
        }
        v = v * static_cast<uint64_t>(base) + d;
    }
    *out = v;
    return true;
}

thread_local const char* t_work_call = nullptr;
thread_local uint64_t t_work_identity = 0;

// Logs and counts one event; caller holds the mutex.
void record_locked(State& s, const char* kind, uint64_t va, uint64_t size, std::string_view range,
                   std::string_view detail) {
    const std::string_view kind_sv(kind);
    const EventKeyView probe{kind_sv, va, detail};
    const auto it = s.event_index.find(probe);
    if (it != s.event_index.end()) {
        ++s.event_list[it->second].count;
        return;
    }
    Event e;
    e.kind.assign(kind_sv);
    e.va = va;
    e.size = size;
    e.range.assign(range);
    e.detail.assign(detail);
    e.first_frame = detail::g_frame.load(std::memory_order_relaxed);
    e.first_thread = os::win32::GetCurrentThreadId();
    e.count = 1;

    // Format log line into stack buffer when it fits (typical <= 256 bytes); fall back to string.
    const size_t need = 96 + kind_sv.size() + range.size() + detail.size();
    char stack_buf[512];
    if (need <= sizeof(stack_buf)) {
        size_t pos = 0;
        pos += append_sv_buf(stack_buf + pos, "gpu-va-watch: frame ");
        pos += format_u64(stack_buf + pos, e.first_frame);
        pos += append_sv_buf(stack_buf + pos, " thread ");
        pos += format_u64(stack_buf + pos, e.first_thread);
        stack_buf[pos++] = ' ';
        pos += append_sv_buf(stack_buf + pos, kind_sv);
        stack_buf[pos++] = ' ';
        pos += format_hex(stack_buf + pos, va);
        pos += append_sv_buf(stack_buf + pos, " +");
        pos += format_u64(stack_buf + pos, size);
        pos += append_sv_buf(stack_buf + pos, " [");
        pos += append_sv_buf(stack_buf + pos, range);
        pos += append_sv_buf(stack_buf + pos, "] ");
        pos += append_sv_buf(stack_buf + pos, detail);
        os::log(std::string_view(stack_buf, pos));
    } else {
        std::string line;
        line.reserve(need);
        line.append("gpu-va-watch: frame ");
        append_u64(line, e.first_frame);
        line.append(" thread ");
        append_u64(line, e.first_thread);
        line.push_back(' ');
        line.append(kind_sv);
        line.push_back(' ');
        append_hex(line, va);
        line.append(" +");
        append_u64(line, size);
        line.append(" [");
        line.append(range);
        line.append("] ");
        line.append(detail);
        os::log(line);
    }

    const size_t idx = s.event_list.size();
    EventKey key{e.kind, va, e.detail};
    s.event_list.push_back(std::move(e));
    s.event_index.emplace(std::move(key), idx);
}

}  // namespace

bool configure(std::string_view spec, std::string* error) {
    std::vector<Range> ranges;
    std::vector<std::pair<uint32_t, uint32_t>> sizes;
    size_t pos = 0;
    while (pos <= spec.size() && !spec.empty()) {
        const size_t comma = spec.find(',', pos);
        const std::string_view item =
            spec.substr(pos, comma == std::string_view::npos ? spec.size() - pos : comma - pos);
        pos = comma == std::string_view::npos ? spec.size() + 1 : comma + 1;
        if (item.empty()) {
            continue;
        }
        if (item.substr(0, 9) == "textures:") {
            std::string_view rest = item.substr(9);
            while (!rest.empty()) {
                const size_t slash = rest.find('/');
                const std::string_view wh = rest.substr(0, slash);
                rest = slash == std::string_view::npos ? std::string_view{} : rest.substr(slash + 1);
                const size_t x = wh.find('x');
                uint64_t w = 0, h = 0;
                if (x == std::string_view::npos || !parse_u64(wh.substr(0, x), &w) ||
                    !parse_u64(wh.substr(x + 1), &h) || w == 0 || h == 0 || w > 0xFFFFFFFFu ||
                    h > 0xFFFFFFFFu) {
                    if (error != nullptr) {
                        *error = "bad texture size '" + std::string(wh) + "' (expected WxH)";
                    }
                    return false;
                }
                sizes.emplace_back(static_cast<uint32_t>(w), static_cast<uint32_t>(h));
            }
            continue;
        }
        const size_t dash = item.find('-');
        const size_t plus = item.find('+');
        uint64_t a = 0, b = 0;
        if (dash != std::string_view::npos && parse_u64(item.substr(0, dash), &a) &&
            parse_u64(item.substr(dash + 1), &b) && b > a) {
            ranges.push_back({a, b, std::string(item)});
        } else if (plus != std::string_view::npos && parse_u64(item.substr(0, plus), &a) &&
                   parse_u64(item.substr(plus + 1), &b) && b != 0 && a + b > a) {
            ranges.push_back({a, a + b, std::string(item)});
        } else {
            if (error != nullptr) {
                *error = "bad range '" + std::string(item) +
                         "' (expected 0xSTART-0xEND, 0xSTART+SIZE or textures:WxH)";
            }
            return false;
        }
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    // Widen bounds before replacing ranges so concurrent touch() cannot miss new entries.
    if (!ranges.empty()) {
        g_range_min.store(0, std::memory_order_release);
        g_range_max.store(UINT64_MAX, std::memory_order_release);
        g_has_ranges.store(true, std::memory_order_release);
    }
    s.ranges = std::move(ranges);
    s.texture_sizes = std::move(sizes);
    sync_range_bounds_locked(s);
    detail::g_active.store(!s.ranges.empty() || !s.texture_sizes.empty(), std::memory_order_release);
    return true;
}

void reset() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.ranges.clear();
    s.texture_sizes.clear();
    s.event_list.clear();
    s.event_index.clear();
    s.handles.clear();
    g_has_handles.store(false, std::memory_order_release);
    sync_range_bounds_locked(s);
    detail::g_active.store(false, std::memory_order_release);
    detail::g_frame.store(0, std::memory_order_release);
}

void note_texture(uint64_t va, uint64_t size, uint32_t width, uint32_t height, uint32_t dxgi_format,
                  uint32_t resource_id) {
    if (!active() || va == 0) [[likely]] {
        return;
    }
    const uint64_t end = saturating_end(va, size);
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (const auto& [w, h] : s.texture_sizes) {
        if (w == width && h == height) {
            char label_buf[96];
            size_t lp = 0;
            lp += append_sv_buf(label_buf + lp, "texture ");
            lp += format_u64(label_buf + lp, width);
            label_buf[lp++] = 'x';
            lp += format_u64(label_buf + lp, height);
            lp += append_sv_buf(label_buf + lp, " id ");
            lp += format_u64(label_buf + lp, resource_id);

            char detail_buf[64];
            size_t dp = 0;
            dp += append_sv_buf(detail_buf + dp, "created, DXGI format ");
            dp += format_u64(detail_buf + dp, dxgi_format);

            const std::string_view label_sv(label_buf, lp);
            s.ranges.push_back({va, end, std::string(label_sv)});
            sync_range_bounds_locked(s);
            record_locked(s, "texture", va, size, label_sv, std::string_view(detail_buf, dp));
            return;
        }
    }
    for (const Range& r : s.ranges) {
        if (va < r.end && r.begin < end) {
            char detail_buf[128];
            size_t dp = 0;
            dp += append_sv_buf(detail_buf + dp, "created over the range, ");
            dp += format_u64(detail_buf + dp, width);
            detail_buf[dp++] = 'x';
            dp += format_u64(detail_buf + dp, height);
            dp += append_sv_buf(detail_buf + dp, " DXGI format ");
            dp += format_u64(detail_buf + dp, dxgi_format);
            dp += append_sv_buf(detail_buf + dp, " id ");
            dp += format_u64(detail_buf + dp, resource_id);
            record_locked(s, "texture", va, size, r.label, std::string_view(detail_buf, dp));
            return;
        }
    }
}

bool touch(const char* kind, uint64_t va, uint64_t size, std::string_view detail) {
    if (!active() || va == 0) [[likely]] {
        return false;
    }
    if (!g_has_ranges.load(std::memory_order_acquire)) {
        return false;
    }
    const uint64_t end = saturating_end(va, size);
    const uint64_t rmin = g_range_min.load(std::memory_order_acquire);
    const uint64_t rmax = g_range_max.load(std::memory_order_acquire);
    if (end <= rmin || va >= rmax) {
        return false;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (const Range& r : s.ranges) {
        if (va < r.end && r.begin < end) {
            if (t_work_call != nullptr) {
                const std::string_view call_sv(t_work_call);
                char hex_buf[20];
                const size_t hex_len = format_hex(hex_buf, t_work_identity);
                const size_t total = detail.size() + 2 + call_sv.size() + 10 + hex_len;
                char stack_detail[512];
                if (total <= sizeof(stack_detail)) {
                    size_t pos = 0;
                    pos += append_sv_buf(stack_detail + pos, detail);
                    pos += append_sv_buf(stack_detail + pos, ", ");
                    pos += append_sv_buf(stack_detail + pos, call_sv);
                    pos += append_sv_buf(stack_detail + pos, " pipeline ");
                    pos += append_sv_buf(stack_detail + pos, std::string_view(hex_buf, hex_len));
                    record_locked(s, kind, va, size, r.label, std::string_view(stack_detail, pos));
                } else {
                    std::string full;
                    full.reserve(total);
                    full.append(detail);
                    full.append(", ");
                    full.append(call_sv);
                    full.append(" pipeline ");
                    full.append(hex_buf, hex_len);
                    record_locked(s, kind, va, size, r.label, full);
                }
                return true;
            }
            record_locked(s, kind, va, size, r.label, detail);
            return true;
        }
    }
    return false;
}

ScopedWork::ScopedWork(const char* call, uint64_t identity)
    : prev_call_(t_work_call), prev_identity_(t_work_identity) {
    t_work_call = call;
    t_work_identity = identity;
}

ScopedWork::~ScopedWork() {
    t_work_call = prev_call_;
    t_work_identity = prev_identity_;
}

void watch_handle(uint64_t handle, uint64_t va) {
    if (!active() || handle == 0) [[likely]] {
        return;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    const std::string* matched_label = nullptr;
    for (const Range& r : s.ranges) {
        if (va >= r.begin && va < r.end) {
            matched_label = &r.label;
        }
    }
    s.handles[handle] = {va, matched_label != nullptr ? *matched_label : std::string{}};
    g_has_handles.store(true, std::memory_order_release);
}

void descriptor_copied(uint64_t src_handle, uint64_t dst_handle) {
    if (!active() || !g_has_handles.load(std::memory_order_acquire)) [[likely]] {
        return;
    }
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    const auto it = s.handles.find(src_handle);
    if (it == s.handles.end()) {
        if (s.handles.erase(dst_handle) != 0 && s.handles.empty()) {
            g_has_handles.store(false, std::memory_order_release);
        }
        return;
    }
    const uint64_t va = it->second.va;
    const std::string label = it->second.label;
    char detail_buf[64];
    size_t pos = 0;
    pos += append_sv_buf(detail_buf + pos, "handle ");
    pos += format_hex(detail_buf + pos, src_handle);
    pos += append_sv_buf(detail_buf + pos, " -> ");
    pos += format_hex(detail_buf + pos, dst_handle);
    record_locked(s, "descriptor copy", va, 0, label, std::string_view(detail_buf, pos));
    s.handles[dst_handle] = {va, label};
}

std::vector<Event> events() {
    State& s = state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.event_list;
}

std::string summary() {
    const std::vector<Event> ev = events();
    if (ev.empty()) {
        return "gpu-va-watch: nothing referenced the watched ranges\n";
    }
    std::string out;
    out.reserve(64 + ev.size() * 128);
    out.append("gpu-va-watch: ");
    append_u64(out, ev.size());
    out.append(" distinct reference(s)\n");
    for (const Event& e : ev) {
        out.append("  ");
        out.append(e.kind);
        out.push_back(' ');
        append_hex(out, e.va);
        out.append(" +");
        append_u64(out, e.size);
        out.append(" [");
        out.append(e.range);
        out.append("] ");
        out.append(e.detail);
        out.append(": ");
        append_u64(out, e.count);
        out.append("x, first frame ");
        append_u64(out, e.first_frame);
        out.append(" thread ");
        append_u64(out, e.first_thread);
        out.push_back('\n');
    }
    return out;
}

}  // namespace playgta6::gpu::va_watch
