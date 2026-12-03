#include "guest/guest_probe.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace playgta6::guest {

namespace {

constexpr uint64_t kMinValidVa = 0x10000;            // the null page and below are never guest memory
constexpr uint64_t kMaxValidVa = 0x00007fffffffffffull;  // canonical user half
constexpr uint64_t kPage = 4096;

bool parse_hex(std::string_view text, uint64_t* out) {
    if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X')) {
        text.remove_prefix(2);
    }
    if (text.empty() || text.size() > 16) {
        return false;
    }
    uint64_t v = 0;
    for (char c : text) {
        unsigned d = 0;
        if (c >= '0' && c <= '9') {
            d = static_cast<unsigned>(c - '0');
        } else if (c >= 'a' && c <= 'f') {
            d = static_cast<unsigned>(c - 'a' + 10);
        } else if (c >= 'A' && c <= 'F') {
            d = static_cast<unsigned>(c - 'A' + 10);
        } else {
            return false;
        }
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

bool parse_dec(std::string_view text, uint64_t* out) {
    if (text.empty() || text.size() > 18) {
        return false;
    }
    uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        v = v * 10 + static_cast<uint64_t>(c - '0');
    }
    *out = v;
    return true;
}

bool name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.' ||
           c == '-';
}

bool set_error(std::string* error, const std::string& msg) {
    if (error != nullptr) {
        *error = msg;
    }
    return false;
}

constexpr char kHexDigits[] = "0123456789abcdef";

void append_hex_u64_quoted(std::string& o, uint64_t v) {
    char tmp[22];
    char* p = tmp + sizeof(tmp);
    *--p = '"';
    if (v == 0) {
        *--p = '0';
    } else {
        while (v != 0) {
            *--p = kHexDigits[v & 0xFu];
            v >>= 4;
        }
    }
    *--p = 'x';
    *--p = '0';
    *--p = '"';
    o.append(p, static_cast<size_t>((tmp + sizeof(tmp)) - p));
}

void append_dec_u64(std::string& o, uint64_t v) {
    char tmp[24];
    char* p = tmp + sizeof(tmp);
    if (v == 0) {
        *--p = '0';
    } else {
        while (v != 0) {
            *--p = static_cast<char>('0' + (v % 10));
            v /= 10;
        }
    }
    o.append(p, static_cast<size_t>((tmp + sizeof(tmp)) - p));
}

void append_hex_bytes(std::string& o, const uint8_t* p, size_t n) {
    const size_t base = o.size();
    o.resize(base + n * 2);
    char* dst = o.data() + base;
    for (size_t i = 0; i < n; ++i) {
        dst[i * 2] = kHexDigits[p[i] >> 4];
        dst[i * 2 + 1] = kHexDigits[p[i] & 15];
    }
}

void format_probe_line_into(std::string& o, const ProbeSpec& spec, uint64_t addr, const ProbeHit& hit,
                            const ProbeReadFn& read) {
    o.clear();
    const size_t est = 256 + static_cast<size_t>(spec.args) * 24 + spec.mem.size() * 144;
    if (o.capacity() < est) {
        o.reserve(est);
    }
    char head[192];
    const int head_len =
        std::snprintf(head, sizeof(head), "{\"seq\":%" PRIu64 ",\"t_ms\":%" PRIu64 ",\"thread\":%u,\"src\":\"%s\",\"name\":\"",
                      hit.seq, hit.t_ms, hit.thread, hit.source);
    if (head_len > 0) {
        const size_t clamped = static_cast<size_t>(head_len) < sizeof(head) ? static_cast<size_t>(head_len) : sizeof(head) - 1;
        o.append(head, clamped);
    }
    if (spec.name.empty()) {
        o.append("probe", 5);
    } else {
        o.append(spec.name);
    }
    o.append("\",\"addr\":", 9);
    append_hex_u64_quoted(o, addr);

    const uint64_t rsp = hit.regs[4];
    uint64_t caller = 0;
    const SafeReadResult cr = safe_read(read, rsp, &caller, sizeof(caller));
    o.append(",\"caller\":", 10);
    if (cr.status == ReadStatus::Ok) {
        append_hex_u64_quoted(o, caller);
    } else {
        o.append("null", 4);
    }

    if (spec.args != 0) {
        o.append(",\"args\":[", 9);
        static constexpr uint32_t kArgRegs[4] = {1, 2, 8, 9};  // rcx rdx r8 r9
        for (uint32_t i = 0; i < spec.args; ++i) {
            if (i != 0) {
                o.push_back(',');
            }
            if (i < 4) {
                append_hex_u64_quoted(o, hit.regs[kArgRegs[i]]);
            } else {
                // Return address at [rsp], then 0x20 bytes of shadow space, then the fifth argument.
                uint64_t v = 0;
                const SafeReadResult ar = safe_read(read, rsp + 0x28 + 8ull * (i - 4), &v, sizeof(v));
                if (ar.status == ReadStatus::Ok) {
                    append_hex_u64_quoted(o, v);
                } else {
                    o.append("null", 4);
                }
            }
        }
        o.push_back(']');
    }
    if (spec.ret) {
        o.append(",\"ret\":\"pending\"", 16);
    }
    if (!spec.mem.empty()) {
        static constexpr const char* kRegNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                                      "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
        o.append(",\"mem\":[", 8);
        uint8_t buf[kProbeMaxMemLen];
        for (size_t k = 0; k < spec.mem.size(); ++k) {
            const ProbeMem& m = spec.mem[k];
            const uint64_t at = hit.regs[m.reg] + static_cast<uint64_t>(m.off);
            const SafeReadResult r = safe_read(read, at, buf, m.len);
            char item[160];
            const int item_len = std::snprintf(
                item, sizeof(item), "%s{\"reg\":\"%s\",\"off\":%" PRId64 ",\"addr\":\"0x%" PRIx64 "\",\"len\":%u,\"status\":\"%s\"",
                k == 0 ? "" : ",", kRegNames[m.reg], m.off, at, m.len, read_status_name(r.status));
            if (item_len > 0) {
                const size_t clamped =
                    static_cast<size_t>(item_len) < sizeof(item) ? static_cast<size_t>(item_len) : sizeof(item) - 1;
                o.append(item, clamped);
            }
            if (r.status == ReadStatus::Partial) {
                o.append(",\"ok_bytes\":", 12);
                append_dec_u64(o, static_cast<uint64_t>(r.bytes_ok));
            }
            if (r.bytes_ok != 0) {
                o.append(",\"hex\":\"", 8);
                append_hex_bytes(o, buf, r.bytes_ok);
                o.push_back('"');
            }
            o.push_back('}');
        }
        o.push_back(']');
    }
    o.push_back('}');
}

// Formats an exit line into a caller-supplied stack buffer with zero heap allocations.
// Returns the byte count written (excluding null terminator).
size_t format_probe_exit_into(char* buf, size_t cap, const ProbeSpec& spec, uint64_t addr, uint64_t seq, uint64_t t_ms,
                              uint32_t thread, uint64_t entry_seq, bool paired, uint64_t rax,
                              const uint64_t xmm0[2]) noexcept {
    const char* name = spec.name.empty() ? "probe" : spec.name.c_str();
    int n = 0;
    if (paired && entry_seq != 0) {
        n = std::snprintf(buf, cap,
                          "{\"seq\":%" PRIu64 ",\"t_ms\":%" PRIu64 ",\"thread\":%u,\"src\":\"exit\",\"name\":\"%s\","
                          "\"addr\":\"0x%" PRIx64 "\",\"entry_seq\":%" PRIu64 ",\"paired\":true,\"rax\":\"0x%" PRIx64
                          "\",\"xmm0\":[\"0x%" PRIx64 "\",\"0x%" PRIx64 "\"]}",
                          seq, t_ms, thread, name, addr, entry_seq, rax, xmm0[0], xmm0[1]);
    } else {
        n = std::snprintf(buf, cap,
                          "{\"seq\":%" PRIu64 ",\"t_ms\":%" PRIu64 ",\"thread\":%u,\"src\":\"exit\",\"name\":\"%s\","
                          "\"addr\":\"0x%" PRIx64 "\",\"entry_seq\":null,\"paired\":%s,\"rax\":\"0x%" PRIx64
                          "\",\"xmm0\":[\"0x%" PRIx64 "\",\"0x%" PRIx64 "\"]}",
                          seq, t_ms, thread, name, addr, paired ? "true" : "false", rax, xmm0[0], xmm0[1]);
    }
    if (n <= 0) {
        return 0;
    }
    const size_t u = static_cast<size_t>(n);
    return u < cap ? u : cap - 1;
}

}  // namespace

const char* read_status_name(ReadStatus s) {
    switch (s) {
        case ReadStatus::Ok: return "ok";
        case ReadStatus::Partial: return "partial";
        case ReadStatus::Unmapped: return "unmapped";
        case ReadStatus::NullPage: return "null_page";
        case ReadStatus::OutOfRange: return "out_of_range";
        case ReadStatus::Overflow: return "overflow";
    }
    return "unmapped";
}

SafeReadResult safe_read(const ProbeReadFn& read, uint64_t addr, void* dst, size_t len) {
    SafeReadResult r;
    if (len == 0) {
        r.status = ReadStatus::Ok;
        return r;
    }
    if (!read || dst == nullptr) {
        return r;
    }
    if (addr < kMinValidVa) {
        r.status = ReadStatus::NullPage;
        return r;
    }
    if (addr > kMaxValidVa) {
        r.status = ReadStatus::OutOfRange;
        return r;
    }
    if (len - 1 > kMaxValidVa - addr) {
        r.status = ReadStatus::Overflow;
        return r;
    }
    if (read(addr, dst, len)) {
        r.status = ReadStatus::Ok;
        r.bytes_ok = len;
        return r;
    }
    // Find the readable prefix, a page at a time (the first chunk ends at the page boundary).
    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < len) {
        const uint64_t at = addr + done;
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(len - done, kPage - (at % kPage)));
        if (!read(at, out + done, chunk)) {
            break;
        }
        done += chunk;
    }
    r.bytes_ok = done;
    r.status = done == len ? ReadStatus::Ok : done > 0 ? ReadStatus::Partial : ReadStatus::Unmapped;
    return r;
}

int probe_reg_index(std::string_view name) {
    static const char* const kNames[16] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                           "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    for (int i = 0; i < 16; ++i) {
        if (name == kNames[i]) {
            return i;
        }
    }
    return -1;
}

bool parse_probe_spec(std::string_view text, ProbeSpec* out, std::string* error) {
    ProbeSpec s;
    size_t pos = 0;
    bool first = true;
    bool named = false;
    while (pos <= text.size()) {
        size_t colon = text.find(':', pos);
        if (colon == std::string_view::npos) {
            colon = text.size();
        }
        const std::string_view f = text.substr(pos, colon - pos);
        pos = colon + 1;
        if (first) {
            first = false;
            const size_t plus = f.find('+');
            std::string_view addr = f;
            if (plus != std::string_view::npos && !(f.size() > 1 && f[0] == '0' && (f[1] == 'x' || f[1] == 'X'))) {
                const std::string_view mod = f.substr(0, plus);
                if (mod.empty() || !std::all_of(mod.begin(), mod.end(), name_char)) {
                    return set_error(error, "bad module name in address");
                }
                s.module = std::string(mod);
                addr = f.substr(plus + 1);
            }
            if (!parse_hex(addr, &s.addr) || s.addr == 0) {
                return set_error(error, "address must be a non-zero hex value");
            }
            continue;
        }
        if (f.empty()) {
            return set_error(error, "empty field");
        }
        if (f == "ret") {
            s.ret = true;
        } else if (f.rfind("args=", 0) == 0) {
            uint64_t n = 0;
            if (!parse_dec(f.substr(5), &n) || n > kProbeMaxArgs) {
                return set_error(error, "args=N needs N in 0..8");
            }
            s.args = static_cast<uint32_t>(n);
        } else if (f.rfind("max=", 0) == 0) {
            uint64_t n = 0;
            if (!parse_dec(f.substr(4), &n) || n == 0) {
                return set_error(error, "max=N needs a positive N");
            }
            s.max_lines = n;
        } else if (f.rfind("mem=", 0) == 0) {
            std::string_view m = f.substr(4);
            const size_t comma = m.find(',');
            if (comma == std::string_view::npos) {
                return set_error(error, "mem=REG+OFF,LEN needs a length");
            }
            std::string_view reg = m.substr(0, comma);
            uint64_t len = 0;
            if (!parse_dec(m.substr(comma + 1), &len) || len == 0 || len > kProbeMaxMemLen) {
                return set_error(error, "mem length must be 1..256");
            }
            ProbeMem pm;
            pm.len = static_cast<uint32_t>(len);
            const size_t sign = reg.find_first_of("+-");
            std::string_view regname = reg.substr(0, sign);
            if (sign != std::string_view::npos) {
                uint64_t off = 0;
                if (!parse_hex(reg.substr(sign + 1), &off) || off > 0x7fffffffull) {
                    return set_error(error, "mem offset must be hex up to 0x7fffffff");
                }
                pm.off = reg[sign] == '-' ? -static_cast<int64_t>(off) : static_cast<int64_t>(off);
            }
            const int idx = probe_reg_index(regname);
            if (idx < 0) {
                return set_error(error, "unknown register in mem=");
            }
            pm.reg = static_cast<uint32_t>(idx);
            if (s.mem.size() >= kProbeMaxMem) {
                return set_error(error, "at most 4 mem= reads per probe");
            }
            s.mem.push_back(pm);
        } else if (f.rfind("when=", 0) == 0) {
            std::string_view m = f.substr(5);
            const size_t comma = m.find(',');
            if (comma == std::string_view::npos) {
                return set_error(error, "when=REG+OFF,MIN needs a minimum");
            }
            const std::string_view min_sv = m.substr(comma + 1);
            char min_buf[64];
            if (min_sv.empty() || min_sv.size() >= sizeof(min_buf)) {
                return set_error(error, "when minimum must be a non-negative number");
            }
            std::memcpy(min_buf, min_sv.data(), min_sv.size());
            min_buf[min_sv.size()] = '\0';
            char* end = nullptr;
            const float min_abs = std::strtof(min_buf, &end);
            if (end != min_buf + min_sv.size() || !(min_abs >= 0.0f)) {
                return set_error(error, "when minimum must be a non-negative number");
            }
            std::string_view reg = m.substr(0, comma);
            ProbeWhen w;
            w.min_abs = min_abs;
            const size_t sign = reg.find_first_of("+-");
            if (sign != std::string_view::npos) {
                uint64_t off = 0;
                if (!parse_hex(reg.substr(sign + 1), &off) || off > 0x7fffffffull) {
                    return set_error(error, "when offset must be hex up to 0x7fffffff");
                }
                w.off = reg[sign] == '-' ? -static_cast<int64_t>(off) : static_cast<int64_t>(off);
            }
            const int idx = probe_reg_index(reg.substr(0, sign));
            if (idx < 0) {
                return set_error(error, "unknown register in when=");
            }
            w.reg = static_cast<uint32_t>(idx);
            if (s.when.size() >= kProbeMaxMem) {
                return set_error(error, "at most 4 when= conditions per probe");
            }
            s.when.push_back(w);
        } else if (f.rfind("ring=", 0) == 0) {
            const int idx = probe_reg_index(f.substr(5));
            if (idx < 0) {
                return set_error(error, "unknown register in ring=");
            }
            s.ring_reg = idx;
        } else if (f.rfind("caller=", 0) == 0) {
            uint64_t c = 0;
            if (!parse_hex(f.substr(7), &c) || c == 0) {
                return set_error(error, "caller=ADDR needs a non-zero hex address");
            }
            if (s.callers.size() >= kProbeMaxMem) {
                return set_error(error, "at most 4 caller= filters per probe");
            }
            s.callers.push_back(c);
        } else if (f.rfind("name=", 0) == 0 || (!named && std::all_of(f.begin(), f.end(), name_char))) {
            const std::string_view n = f.rfind("name=", 0) == 0 ? f.substr(5) : f;
            if (n.empty() || n.size() > 48 || !std::all_of(n.begin(), n.end(), name_char)) {
                return set_error(error, "bad probe name");
            }
            s.name = std::string(n);
            named = true;
        } else {
            return set_error(error, "unknown field '" + std::string(f) + "'");
        }
    }
    if (first || s.addr == 0) {
        return set_error(error, "missing address");
    }
    *out = std::move(s);
    return true;
}

bool probe_when_matches(const ProbeSpec& spec, const uint64_t regs[16], const ProbeReadFn& read) {
    if (spec.when.empty()) {
        return true;
    }
    for (const ProbeWhen& w : spec.when) {
        float v = 0.0f;
        if (safe_read(read, regs[w.reg] + static_cast<uint64_t>(w.off), &v, sizeof(v)).status != ReadStatus::Ok) {
            continue;
        }
        if (!std::isfinite(v) || std::fabs(v) >= w.min_abs) {
            return true;
        }
    }
    return false;
}

bool probe_caller_matches(const ProbeSpec& spec, const uint64_t regs[16], const ProbeReadFn& read) {
    if (spec.callers.empty()) {
        return true;
    }
    uint64_t ret = 0;
    if (safe_read(read, regs[4], &ret, sizeof(ret)).status != ReadStatus::Ok) {
        return false;
    }
    return std::find(spec.callers.begin(), spec.callers.end(), ret) != spec.callers.end();
}

std::string format_probe_line(const ProbeSpec& spec, uint64_t addr, const ProbeHit& hit, const ProbeReadFn& read) {
    std::string o;
    format_probe_line_into(o, spec, addr, hit, read);
    return o;
}

std::string format_probe_exit_line(const ProbeSpec& spec, uint64_t addr, uint64_t seq, uint64_t t_ms, uint32_t thread,
                                   uint64_t entry_seq, bool paired, uint64_t rax, const uint64_t xmm0[2]) {
    char buf[512];
    const size_t len = format_probe_exit_into(buf, sizeof(buf), spec, addr, seq, t_ms, thread, entry_seq, paired, rax, xmm0);
    return std::string(buf, len);
}

void ProbeSet::clear_locked() noexcept {
    // Publish inactive first so lock-free readers stop immediately.
    count_.store(0, std::memory_order_release);
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
    }
    file_failed_ = false;
    specs_.clear();
    addrs_.fill(0);
    min_ = 0;
    max_ = 0;
    lines_.store(0, std::memory_order_relaxed);
    seq_.store(0, std::memory_order_relaxed);
    out_path_.clear();
    line_sink_ = nullptr;
}

void ProbeSet::clear() {
    std::lock_guard<std::mutex> lock(file_mutex_);
    clear_locked();
}

void ProbeSet::configure(std::vector<ProbeSpec> specs, const std::string& out_path, uint64_t line_budget) {
    std::lock_guard<std::mutex> lock(file_mutex_);
    clear_locked();
    if (specs.size() > kMaxProbes) {
        specs.resize(kMaxProbes);
    }
    std::stable_sort(specs.begin(), specs.end(),
                     [](const ProbeSpec& a, const ProbeSpec& b) { return a.addr < b.addr; });
    specs_ = std::move(specs);
    const size_t n = specs_.size();
    budget_ = line_budget;
    out_path_ = out_path;
    if (n == 0) {
        return;
    }
    min_ = specs_.front().addr;
    max_ = specs_.back().addr;
    for (size_t i = 0; i < n; ++i) {
        addrs_[i] = specs_[i].addr;
        counters_[i].calls.store(0, std::memory_order_relaxed);
        counters_[i].entry_calls.store(0, std::memory_order_relaxed);
        counters_[i].logged.store(0, std::memory_order_relaxed);
        counters_[i].exit_calls.store(0, std::memory_order_relaxed);
        counters_[i].exit_unpaired.store(0, std::memory_order_relaxed);
    }
    if (!out_path_.empty()) {
        file_ = std::fopen(out_path_.c_str(), "wb");
        file_failed_ = file_ == nullptr;
    }
    // Publish count_ last with release ordering so concurrent find()/active() readers observe all state.
    count_.store(n, std::memory_order_release);
}

void ProbeSet::set_line_sink(std::function<void(std::string_view)> sink) {
    std::lock_guard<std::mutex> lock(file_mutex_);
    line_sink_ = std::move(sink);
}

long ProbeSet::find(uint64_t addr) const noexcept {
    const size_t n = count_.load(std::memory_order_acquire);
    if (n == 0 || addr < min_ || addr > max_) {
        return -1;
    }
    if (n <= 8) {
        for (size_t i = 0; i < n; ++i) {
            if (addrs_[i] >= addr) {
                return addrs_[i] == addr ? static_cast<long>(i) : -1;
            }
        }
        return -1;
    }
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (addrs_[mid] < addr) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo < n && addrs_[lo] == addr ? static_cast<long>(lo) : -1;
}

bool ProbeSet::count_hit(size_t i, bool entry) noexcept {
    const size_t count = count_.load(std::memory_order_acquire);
    if (i >= count) {
        return false;
    }
    const uint64_t n = counters_[i].calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (entry) {
        counters_[i].entry_calls.fetch_add(1, std::memory_order_relaxed);
    }
    if (n > specs_[i].max_lines) {
        return false;
    }
    // Avoid global cache-line RMW contention once the budget is already exhausted.
    if (lines_.load(std::memory_order_relaxed) >= budget_) {
        return false;
    }
    return lines_.fetch_add(1, std::memory_order_relaxed) < budget_;
}

uint64_t ProbeSet::log_hit(size_t i, ProbeHit hit, const ProbeReadFn& read) {
    const size_t count = count_.load(std::memory_order_acquire);
    if (i >= count) {
        return 0;
    }
    hit.seq = next_seq();
    // Bounded thread-local scratch buffer avoids per-hit heap allocations while staying thread-safe.
    thread_local std::string line;
    format_probe_line_into(line, specs_[i], addrs_[i], hit, read);
    line.push_back('\n');
    counters_[i].logged.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(file_mutex_);
        if (file_ != nullptr) {
            std::fwrite(line.data(), 1, line.size(), file_);
            std::fflush(file_);  // a fault right after must not lose the last hits
        }
        if (line_sink_) {
            line_sink_(std::string_view(line.data(), line.size() - 1));
        }
    }
    if (line.capacity() > 8192) {
        std::string().swap(line);
    }
    return hit.seq;
}

void ProbeSet::log_exit(size_t i, uint32_t thread, uint64_t t_ms, uint64_t entry_seq, bool paired, uint64_t rax,
                        const uint64_t xmm0[2]) noexcept {
    const size_t count = count_.load(std::memory_order_acquire);
    if (i >= count) {
        return;
    }
    counters_[i].exit_calls.fetch_add(1, std::memory_order_relaxed);
    if (paired) {
        lines_.fetch_add(1, std::memory_order_relaxed);  // bounded by the logged entries
    } else {
        const uint64_t n = counters_[i].exit_unpaired.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n > specs_[i].max_lines || lines_.load(std::memory_order_relaxed) >= budget_ ||
            lines_.fetch_add(1, std::memory_order_relaxed) >= budget_) {
            return;
        }
    }
    char buf[512];
    size_t len = format_probe_exit_into(buf, sizeof(buf) - 1, specs_[i], addrs_[i], next_seq(), t_ms, thread,
                                        entry_seq, paired, rax, xmm0);
    buf[len++] = '\n';
    std::lock_guard<std::mutex> lock(file_mutex_);
    if (file_ != nullptr) {
        std::fwrite(buf, 1, len, file_);
        std::fflush(file_);
    }
    if (line_sink_) {
        line_sink_(std::string_view(buf, len - 1));
    }
}

std::string ProbeSet::to_json() const {
    const size_t n = count_.load(std::memory_order_acquire);
    std::string o;
    o.reserve(128 + out_path_.size() + n * 240);
    o.append("{\"enabled\": ");
    o.append(n != 0 ? "true" : "false");
    o.append(", \"out\": \"");
    for (char c : out_path_) {
        if (c == '\\' || c == '"') {
            o.push_back('\\');
        }
        o.push_back(c == '\n' ? ' ' : c);
    }
    o.append("\", \"line_budget\": ");
    append_dec_u64(o, budget_);
    o.append(", \"lines\": ");
    append_dec_u64(o, std::min(lines_.load(std::memory_order_relaxed), budget_));
    o.append(", \"probes\": [");
    for (size_t i = 0; i < n; ++i) {
        const uint64_t c = calls(i);
        const uint64_t lg = logged(i);
        char buf[320];
        const int wrote = std::snprintf(
            buf, sizeof(buf),
            "%s{\"name\": \"%s\", \"addr\": \"0x%" PRIx64 "\", \"calls\": %" PRIu64 ", \"entry_calls\": %" PRIu64
            ", \"exit_calls\": %" PRIu64 ", \"exit_unpaired\": %" PRIu64 ", \"logged\": %" PRIu64
            ", \"rate_limited\": %" PRIu64 ", \"max_lines\": %" PRIu64 "}",
            i == 0 ? "" : ", ", specs_[i].name.empty() ? "probe" : specs_[i].name.c_str(), addrs_[i], c,
            entry_calls(i), exit_calls(i), exit_unpaired(i), lg, c > lg ? c - lg : 0, specs_[i].max_lines);
        if (wrote > 0) {
            const size_t clamped =
                static_cast<size_t>(wrote) < sizeof(buf) ? static_cast<size_t>(wrote) : sizeof(buf) - 1;
            o.append(buf, clamped);
        }
    }
    o.append("]}");
    return o;
}

}  // namespace playgta6::guest
