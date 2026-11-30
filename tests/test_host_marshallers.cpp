// Hand-written guest-state thunks (os/host_marshallers.h): inet_ntoa (WS2_32 ordinal 11) and
// HCTraceImplMessage, on guest memory, including malformed inputs.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "abi/playgta6_abi.h"
#include "guest/streaming_drain_probe.h"
#include "os/crt_guest.h"
#include "os/guest_heap.h"
#include "os/host_marshallers.h"
#include "os/os_shim.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_host_marshallers.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

namespace reg = playgta6::GuestReg;
using playgta6::GuestState;
using playgta6::os::GuestHeap;

std::mutex g_log_mutex;
std::vector<std::string> g_log;

void tap(std::string_view line) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log.emplace_back(line);
}

uint64_t put(GuestHeap& heap, const void* data, size_t size) {
    const uint64_t va = heap.alloc(size + 16);
    std::memcpy(heap.to_host(va), data, size);
    return va;
}

uint64_t put_str(GuestHeap& heap, const char* s) {
    return put(heap, s, std::strlen(s) + 1);
}

uint64_t inet_ntoa_call(GuestHeap& heap, uint64_t ecx_value) {
    GuestState state{};
    const uint64_t stack = heap.alloc(64);
    state.gpr[reg::Rcx] = ecx_value;
    state.gpr[reg::Rsp] = stack;
    pg6_gthunk_inet_ntoa(&state);
    CHECK(state.gpr[reg::Rsp] == stack + 8);
    return state.gpr[reg::Rax];
}

void test_inet_ntoa() {
    GuestHeap& heap = playgta6::os::default_guest_heap();
    // s_addr is in network order: the first octet is the low byte.
    uint64_t p = inet_ntoa_call(heap, 0x04030201u);
    CHECK(p != 0 && std::strcmp(reinterpret_cast<const char*>(heap.to_host(p)), "1.2.3.4") == 0);
    // The buffer is per-thread and reused: the second call overwrites the first result.
    const uint64_t q = inet_ntoa_call(heap, 0xFFFFFFFFu);
    CHECK(q == p);
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(q)), "255.255.255.255") == 0);
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(inet_ntoa_call(heap, 0))), "0.0.0.0") == 0);
    // Only ecx is the argument: garbage in the upper half of rcx is ignored.
    p = inet_ntoa_call(heap, 0xDEADBEEF0100007Full);
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(p)), "127.0.0.1") == 0);
    // Boundary digit widths: 1-digit (9), 2-digit (10, 99), 3-digit (100, 199, 200, 255).
    p = inet_ntoa_call(heap, 0xC8640A09u);  // 9.10.100.200
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(p)), "9.10.100.200") == 0);
    p = inet_ntoa_call(heap, 0xFFC76300u);  // 0.99.199.255
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(p)), "0.99.199.255") == 0);
    // Separate thread gets its own per-thread guest buffer.
    uint64_t other_ptr = 0;
    std::string other_text;
    std::thread worker([&]() {
        other_ptr = inet_ntoa_call(heap, 0x08080404u);
        if (other_ptr != 0) {
            other_text = reinterpret_cast<const char*>(heap.to_host(other_ptr));
        }
    });
    worker.join();
    CHECK(other_ptr != 0 && other_ptr != p && other_text == "4.4.8.8");
    CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(p)), "0.99.199.255") == 0);
}

// HCTraceImplMessage(area, level, format, ...) with variadic slots 0 = r9, then the stack.
struct TraceCall {
    uint64_t area;
    uint32_t level;
    uint64_t format;
    std::vector<uint64_t> varargs;
};

std::string trace(GuestHeap& heap, const TraceCall& c) {
    GuestState state{};
    const uint64_t stack = heap.alloc(512);
    state.gpr[reg::Rcx] = c.area;
    state.gpr[reg::Rdx] = c.level;
    state.gpr[reg::R8] = c.format;
    state.gpr[reg::R9] = c.varargs.empty() ? 0 : c.varargs[0];
    state.gpr[reg::Rsp] = stack;
    for (size_t i = 1; i < c.varargs.size(); ++i) {
        std::memcpy(heap.to_host(stack + playgta6::kGuestStackArgOffset + 8 * i), &c.varargs[i], 8);
    }
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        g_log.clear();
    }
    pg6_gthunk_hc_trace_impl_message(&state);
    CHECK(state.gpr[reg::Rsp] == stack + 8);
    std::lock_guard<std::mutex> lock(g_log_mutex);
    return g_log.size() == 1 ? g_log[0] : std::string("<log count ") + std::to_string(g_log.size()) + ">";
}

void test_trace() {
    GuestHeap& heap = playgta6::os::default_guest_heap();
    const uint64_t name = put_str(heap, "HTTPCLIENT");
    const uint64_t area = put(heap, &name, sizeof(name));  // HCTraceImplArea { Name, Verbosity }
    const uint64_t text = put_str(heap, "hello");

    CHECK(trace(heap, {area, 1, put_str(heap, "plain"), {}}) == "libHttpClient [HTTPCLIENT] Error: plain");
    // r9 and four stack slots: ints, a string, a double.
    const double d = 2.5;
    uint64_t dbits;
    std::memcpy(&dbits, &d, 8);
    CHECK(trace(heap, {area, 4, put_str(heap, "%d/%s/%x/%.1f/%u\n"), {7, text, 255, dbits, 9}}) ==
          "libHttpClient [HTTPCLIENT] Information: 7/hello/ff/2.5/9");
    CHECK(trace(heap, {area, 5, put_str(heap, "v"), {}}) == "libHttpClient [HTTPCLIENT] Verbose: v");
    CHECK(trace(heap, {area, 77, put_str(heap, "x"), {}}) == "libHttpClient [HTTPCLIENT] Level?: x");

    // Malformed inputs never fault and always log one line.
    CHECK(trace(heap, {0, 2, put_str(heap, "no area"), {}}) == "libHttpClient [?] Warning: no area");
    CHECK(trace(heap, {0x7777000000ull, 2, put_str(heap, "bad area"), {}}) ==
          "libHttpClient [?] Warning: bad area");
    CHECK(trace(heap, {area, 1, 0, {}}) == "libHttpClient [HTTPCLIENT] Error: <unreadable format>");
    CHECK(trace(heap, {area, 1, 0x7777000000ull, {}}) == "libHttpClient [HTTPCLIENT] Error: <unreadable format>");
    // %n and unknown conversions are invalid: the raw format is logged.
    CHECK(trace(heap, {area, 1, put_str(heap, "a%nb"), {text}}) ==
          "libHttpClient [HTTPCLIENT] Error: a%nb (format error, arguments not applied)");
    CHECK(trace(heap, {area, 1, put_str(heap, "100%"), {}}).find("format error") != std::string::npos);
    // A %s pointing at unmapped memory: the format cannot be applied, no fault.
    CHECK(trace(heap, {area, 1, put_str(heap, "%s"), {0x7777000000ull}}).find("format error") !=
          std::string::npos);
    // A null %s prints (null) as MSVC does.
    CHECK(trace(heap, {area, 1, put_str(heap, "%s"), {0}}) == "libHttpClient [HTTPCLIENT] Error: (null)");
    // More conversions than variadic slots: bounded, not an endless read.
    std::string many;
    for (uint32_t i = 0; i < kHcTraceMaxArgs + 8; ++i) {
        many += "%d ";
    }
    CHECK(trace(heap, {area, 1, put_str(heap, many.c_str()), {1, 2, 3}}).find("format error") !=
          std::string::npos);
    // Control characters are neutralised; long output is cut.
    CHECK(trace(heap, {area, 1, put_str(heap, "a\x1b[31mb\tc"), {}}) ==
          "libHttpClient [HTTPCLIENT] Error: a?[31mb?c");
    const std::string longtext(kHcTraceMaxFormat + 100, 'x');
    const std::string cut = trace(heap, {area, 1, put_str(heap, longtext.c_str()), {}});
    CHECK(cut.size() < kHcTraceMaxMessage + 64 && cut.find("...") != std::string::npos);

    // Exact kHcTraceMaxMessage boundary: no truncation at limit, truncated with "..." at limit + 1.
    const std::string exact_limit(kHcTraceMaxMessage, 'a');
    const std::string exact_out = trace(heap, {area, 0, put_str(heap, exact_limit.c_str()), {}});
    CHECK(exact_out == "libHttpClient [HTTPCLIENT] Off: " + exact_limit);
    const std::string over_limit(kHcTraceMaxMessage + 1, 'b');
    const std::string over_out = trace(heap, {area, 3, put_str(heap, over_limit.c_str()), {}});
    CHECK(over_out == "libHttpClient [HTTPCLIENT] Important: " + std::string(kHcTraceMaxMessage, 'b') + "...");

    // Plain format (no '%') with CRLF stripping and empty string.
    CHECK(trace(heap, {area, 1, put_str(heap, "plain\r\n\n"), {}}) ==
          "libHttpClient [HTTPCLIENT] Error: plain");
    CHECK(trace(heap, {area, 1, put_str(heap, ""), {}}) == "libHttpClient [HTTPCLIENT] Error: ");

    // Area name with control characters and exact 64-char name.
    const uint64_t ctrl_name = put_str(heap, "A\x01\t\x7f" "B");
    const uint64_t ctrl_area = put(heap, &ctrl_name, sizeof(ctrl_name));
    CHECK(trace(heap, {ctrl_area, 1, put_str(heap, "ok"), {}}) == "libHttpClient [A???B] Error: ok");

    // Oversized formatted result (> 4096 bytes) triggers bounded scratch shrink without corrupting subsequent calls.
    const std::string big_arg(5000, 'Z');
    const uint64_t big_va = put_str(heap, big_arg.c_str());
    const std::string big_out = trace(heap, {area, 4, put_str(heap, "%s"), {big_va}});
    CHECK(big_out == "libHttpClient [HTTPCLIENT] Information: " + std::string(kHcTraceMaxMessage, 'Z') + "...");
    CHECK(trace(heap, {area, 4, put_str(heap, "%d"), {42}}) == "libHttpClient [HTTPCLIENT] Information: 42");
}

void test_crt_guest_and_streaming_drain() {
    // crt_guest atomic handler thunks + concurrency parity.
    namespace cg = playgta6::os::crt_guest;
    GuestHeap& heap = playgta6::os::default_guest_heap();
    cg::reset_handlers();
    CHECK(cg::user_matherr_handler() == 0 && cg::invalid_parameter_handler() == 0 && cg::new_handler() == 0);

    auto invoke1 = [&](void (*thunk)(void*), uint64_t arg0) -> uint64_t {
        GuestState state{};
        const uint64_t stack = heap.alloc(64);
        state.gpr[reg::Rcx] = arg0;
        state.gpr[reg::Rsp] = stack;
        thunk(&state);
        CHECK(state.gpr[reg::Rsp] == stack + 8);
        return state.gpr[reg::Rax];
    };

    invoke1(&pg6_gthunk_setusermatherr, 0x140010000ull);
    CHECK(cg::user_matherr_handler() == 0x140010000ull);
    CHECK(invoke1(&pg6_gthunk_set_invalid_parameter_handler, 0x140020000ull) == 0);
    CHECK(invoke1(&pg6_gthunk_set_invalid_parameter_handler, 0x140030000ull) == 0x140020000ull);
    CHECK(cg::invalid_parameter_handler() == 0x140030000ull);
    // _callnewh fast path when no handler is installed returns 0.
    CHECK(invoke1(&pg6_gthunk_callnewh, 4096) == 0);
    CHECK(invoke1(&pg6_gthunk_set_new_handler, 0x140040000ull) == 0);
    CHECK(cg::new_handler() == 0x140040000ull);
    CHECK(invoke1(&pg6_gthunk_set_new_handler, 0) == 0x140040000ull);
    cg::reset_handlers();

    // streaming_drain_probe: direct lambda, DrainRead, empty DrainRead, wrap-safe thread_in_drain, exact JSON.
    namespace g = playgta6::guest;
    constexpr uint64_t kSingleton = 0x1000;
    constexpr uint64_t kOwner = 0x20000;
    std::vector<uint8_t> block(g::kDrainBlockBytes, 0);
    auto put64_at = [&](size_t off, uint64_t v) { std::memcpy(block.data() + off, &v, 8); };
    put64_at(g::kDrainEntriesOffset + 2 * g::kDrainEntryStride + 1 * g::kDrainCounterStride, 7);
    put64_at(g::kDrainEntriesOffset + 0x30 * g::kDrainEntryStride + 4 * g::kDrainCounterStride, 99);
    put64_at(g::kDrainAllOffset + 0 * g::kDrainCounterStride, 10);
    put64_at(g::kDrainAllOffset + 4 * g::kDrainCounterStride, 96);

    auto lambda_reader = [&](uint64_t va, void* dst, size_t len) -> bool {
        if (va == kSingleton && len == 8) {
            std::memcpy(dst, &kOwner, 8);
            return true;
        }
        if (va == kOwner + g::kDrainBlockOffset && len == block.size()) {
            std::memcpy(dst, block.data(), len);
            return true;
        }
        return false;
    };
    const g::StreamingDrainState st = g::read_streaming_drain(lambda_reader, kSingleton);
    CHECK(st.available && st.owner == kOwner && st.all_sum == 106);
    CHECK(st.pending.size() == 2 && st.pending[0].index == 2 && st.pending[0].counters[1] == 7 &&
          st.pending[1].index == 0x30 && st.pending[1].counters[4] == 99);
    const std::string json = g::streaming_drain_json(st, {11, 22});
    CHECK(json ==
          "{\"available\": true, \"owner\": \"0x20000\", \"all_sum\": 106, \"all\": [10, 0, 0, 0, 96], "
          "\"pending_categories\": [{\"index\": 2, \"counters\": [0, 7, 0, 0, 0]}, "
          "{\"index\": 48, \"counters\": [0, 0, 0, 0, 99]}], \"threads_in_drain\": [11, 22]}");

    // Empty DrainRead must not throw under -fno-exceptions.
    const g::DrainRead empty_fn;
    const g::StreamingDrainState empty_st = g::read_streaming_drain(empty_fn, kSingleton);
    CHECK(!empty_st.available && empty_st.owner == 0);
    CHECK(g::streaming_drain_json(empty_st, {}) ==
          "{\"available\": false, \"owner\": \"0x0\", \"threads_in_drain\": []}");

    // Wrap-safe thread_in_drain near UINT64_MAX.
    constexpr uint64_t kHighFn = UINT64_MAX - 0x20;
    CHECK(g::thread_in_drain(kHighFn + 0x10, {}, kHighFn));
    CHECK(!g::thread_in_drain(0x10, {0x20}, kHighFn));
}

}  // namespace

int main() {
    playgta6::os::set_log_tap(&tap);
    test_inet_ntoa();
    test_trace();
    test_crt_guest_and_streaming_drain();
    playgta6::os::set_log_tap(nullptr);
    if (g_failures != 0) {
        std::fprintf(stderr, "test_host_marshallers failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_host_marshallers_tests passed.\n");
    return 0;
}
