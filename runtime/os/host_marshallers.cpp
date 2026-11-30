#include "os/host_marshallers.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>

#include "guest/com_bridge.h"
#include "os/crt_format.h"
#include "os/os_shim.h"

namespace gcom = playgta6::guest::com;
namespace cf = playgta6::os::crt_format;

namespace {

using gcom::CallContext;

inline size_t append_octet(char* p, uint32_t v) {
    if (v >= 100u) {
        p[0] = static_cast<char>('0' + v / 100u);
        const uint32_t rem = v % 100u;
        p[1] = static_cast<char>('0' + rem / 10u);
        p[2] = static_cast<char>('0' + rem % 10u);
        return 3;
    }
    if (v >= 10u) {
        p[0] = static_cast<char>('0' + v / 10u);
        p[1] = static_cast<char>('0' + v % 10u);
        return 2;
    }
    p[0] = static_cast<char>('0' + v);
    return 1;
}

// Formats an IPv4 address in network byte order into `out` (with NUL terminator) and returns the
// total byte count written including the NUL terminator (8..16).
size_t format_ipv4(uint32_t s_addr, char out[16]) {
    size_t n = append_octet(out, s_addr & 0xFFu);
    out[n++] = '.';
    n += append_octet(out + n, (s_addr >> 8) & 0xFFu);
    out[n++] = '.';
    n += append_octet(out + n, (s_addr >> 16) & 0xFFu);
    out[n++] = '.';
    n += append_octet(out + n, (s_addr >> 24) & 0xFFu);
    out[n++] = '\0';
    return n;
}

// inet_ntoa: the shim's formatting is host-only (a host buffer), so format here into the calling
// thread's guest buffer. 16 bytes hold the longest "255.255.255.255" plus the terminator.
uint64_t inet_ntoa_impl(CallContext&, uint32_t s_addr) {
    thread_local uint64_t t_buffer = 0;
    char text[16];
    const size_t len = format_ipv4(s_addr, text);
    for (int attempt = 0; attempt < 2; ++attempt) {
        if (t_buffer == 0) {
            t_buffer = gcom::guest_alloc(sizeof(text));
            if (t_buffer == 0) {
                return 0;  // out of guest memory: NULL, like a failed call
            }
        }
        if (gcom::write_guest(t_buffer, text, len)) {
            return t_buffer;
        }
        t_buffer = 0;  // the guest memory behind the cached block is gone: allocate afresh
    }
    return 0;
}

// Reads a NUL-terminated narrow string from guest memory into a caller-provided stack buffer
// using zero-copy GuestRangeView + memchr (up to `max_len` bytes, without storing the NUL).
bool read_guest_cstr_into(uint64_t va, size_t max_len, char* out, size_t& out_len) {
    out_len = 0;
    if (va == 0) {
        return false;
    }
    while (out_len < max_len) {
        const uint64_t page_left = 0x1000u - (va & 0xFFFu);
        const size_t chunk = static_cast<size_t>(std::min<uint64_t>(page_left, max_len - out_len));
        const gcom::GuestRangeView view(va, chunk);
        if (view.data() == nullptr) {
            return false;
        }
        const void* const nul = std::memchr(view.data(), '\0', chunk);
        if (nul != nullptr) {
            const size_t n = static_cast<size_t>(static_cast<const uint8_t*>(nul) - view.data());
            if (n != 0) {
                std::memcpy(out + out_len, view.data(), n);
                out_len += n;
            }
            return true;
        }
        std::memcpy(out + out_len, view.data(), chunk);
        out_len += chunk;
        va += chunk;
    }
    return true;
}

// Variadic slot i of the call: r9, then the stack slots after the shadow space. Read with the
// checked accessor so a bad guest stack ends the formatting instead of faulting the guest.
class VarargSource final : public cf::ArgSource {
public:
    explicit VarargSource(const CallContext& ctx) : ctx_(ctx), strings_(0) {}

    bool next(uint64_t& slot) override {
        if (index_ >= kHcTraceMaxArgs) {
            return false;
        }
        const unsigned i = index_++;
        if (i == 0) {
            slot = ctx_.int_arg(3);
            return true;
        }
        const uint64_t va = ctx_.entry_rsp + playgta6::kGuestStackArgOffset + 8ull * i;
        return gcom::read_guest(va, &slot, sizeof(slot));
    }
    bool narrow(uint64_t address, size_t max, std::string& out) override {
        return strings_.narrow(address, max, out);
    }
    bool wide(uint64_t address, size_t max, std::u16string& out) override {
        return strings_.wide(address, max, out);
    }

private:
    const CallContext& ctx_;
    cf::GuestArgSource strings_;  // only for its string readers (the slots come from the call)
    unsigned index_ = 0;
};

constexpr std::string_view level_name(uint32_t level) {
    constexpr std::string_view kLevels[6] = {
        "Off", "Error", "Warning", "Important", "Information", "Verbose",
    };
    return level < 6u ? kLevels[level] : std::string_view("Level?");
}

// Printable ASCII only, so a hostile guest string cannot forge log lines or terminal escapes.
// Caller must provide at least `limit + 3` bytes at `dst`.
size_t append_sanitized(char* dst, std::string_view in, size_t limit) {
    const bool truncated = in.size() > limit;
    const size_t n = truncated ? limit : in.size();
    for (size_t i = 0; i < n; ++i) {
        const auto u = static_cast<unsigned char>(in[i]);
        dst[i] = (u >= 0x20u && u < 0x7Fu) ? in[i] : '?';
    }
    if (truncated) {
        std::memcpy(dst + n, "...", 3);
        return n + 3;
    }
    return n;
}

inline size_t append_sv(char* dst, std::string_view sv) {
    if (!sv.empty()) {
        std::memcpy(dst, sv.data(), sv.size());
    }
    return sv.size();
}

void hc_trace_impl(CallContext& ctx, uint64_t area, uint32_t level, uint64_t format) {
    constexpr size_t kMaxAreaLen = 64;
    constexpr size_t kMaxScratchCap = 4096;

    // HCTraceImplArea { const char* Name; HCTraceLevel Verbosity; }
    char area_raw[kMaxAreaLen];
    size_t area_len = 0;
    std::string_view area_sv = "?";
    uint64_t name_va = 0;
    if (area != 0 && gcom::read_guest(area, &name_va, sizeof(name_va)) && name_va != 0 &&
        read_guest_cstr_into(name_va, kMaxAreaLen, area_raw, area_len)) {
        area_sv = std::string_view(area_raw, area_len);
    }

    char raw_buf[kHcTraceMaxFormat];
    size_t raw_len = 0;
    std::string_view message_sv;
    std::string_view note_sv;

    // Reusable per-thread scratch only when format specifiers are present; bounded to avoid
    // retaining oversized buffers across calls.
    thread_local std::string t_formatted;
    bool used_scratch = false;

    if (format == 0 || !read_guest_cstr_into(format, kHcTraceMaxFormat, raw_buf, raw_len)) {
        message_sv = "<unreadable format>";
    } else if (std::memchr(raw_buf, '%', raw_len) == nullptr) {
        message_sv = std::string_view(raw_buf, raw_len);
    } else {
        const std::string_view raw_sv(raw_buf, raw_len);
        VarargSource args(ctx);
        const cf::Status status = cf::format_narrow(raw_sv, 0, args, t_formatted);
        used_scratch = true;
        if (status != cf::Status::Ok) {
            message_sv = raw_sv;
            note_sv = " (format error, arguments not applied)";
        } else {
            message_sv = t_formatted;
        }
    }

    // The trace line ends with a newline in libHttpClient's own formatting; drop it.
    while (!message_sv.empty() && (message_sv.back() == '\n' || message_sv.back() == '\r')) {
        message_sv.remove_suffix(1);
    }

    // Max possible line length:
    //   15 ("libHttpClient [") + 67 (area + "...") + 2 ("] ") + 11 (level) + 2 (": ") +
    //   (kHcTraceMaxMessage + 3) + 39 (note) = 1163 bytes <= 1280.
    constexpr size_t kLineBufSize = 15 + (kMaxAreaLen + 3) + 2 + 16 + 2 + (kHcTraceMaxMessage + 3) + 48;
    char line[kLineBufSize];
    size_t pos = 0;
    pos += append_sv(line + pos, "libHttpClient [");
    pos += append_sanitized(line + pos, area_sv, kMaxAreaLen);
    pos += append_sv(line + pos, "] ");
    pos += append_sv(line + pos, level_name(level));
    pos += append_sv(line + pos, ": ");
    pos += append_sanitized(line + pos, message_sv, kHcTraceMaxMessage);
    pos += append_sv(line + pos, note_sv);

    playgta6::os::log(std::string_view(line, pos));

    if (used_scratch && t_formatted.capacity() > kMaxScratchCap) {
        std::string().swap(t_formatted);
    }
}

}  // namespace

extern "C" {

void pg6_gthunk_inet_ntoa(void* state) {
    gcom::function_thunk<&inet_ntoa_impl>()(state);
}

void pg6_gthunk_hc_trace_impl_message(void* state) {
    gcom::function_thunk<&hc_trace_impl>()(state);
}

}  // extern "C"
