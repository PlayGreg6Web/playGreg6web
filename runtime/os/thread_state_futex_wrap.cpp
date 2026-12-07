// emscripten_futex_wait wrapper, linked into the browser runtime with -Wl,--wrap=emscripten_futex_wait
// (#2419): every blocking wait of the runtime (std::mutex, condition variables, proxied calls to the
// coordinator, the C++ guard) ends up here, so the thread state table (os/thread_state_table.h) shows
// which address each thread, the coordinator included, is blocked on, and the JS stack of a wait that
// lasted a whole slice.

#include <emscripten/emscripten.h>

#include <cerrno>
#include <cmath>
#include <cstdint>

#include "os/thread_state_table.h"

extern "C" int __real_emscripten_futex_wait(volatile void* addr, uint32_t val, double max_wait_ms);

// The calling thread's JS stack (wasm frames carry function names with --wasm-symbols builds), as
// ASCII into dst[0, cap).
EM_JS(void, pg6_thread_state_capture_stack, (char* dst, int cap), {
  var s = "";
  var limit = Error.stackTraceLimit;
  try {
    Error.stackTraceLimit = 64;
    s = String(new Error().stack || "");
  } catch (e) {
  }
  Error.stackTraceLimit = limit;
  var p = Number(dst);
  var n = Math.min(s.length, Number(cap) - 1);
  var u8 = new Uint8Array(wasmMemory.buffer);
  for (var i = 0; i < n; i++) {
    var c = s.charCodeAt(i);
    u8[p + i] = c < 128 ? c : 63;
  }
  u8[p + n] = 0;
});

extern "C" int __wrap_emscripten_futex_wait(volatile void* addr, uint32_t val, double max_wait_ms) {
    namespace ts = playgta6::os::thread_state;
    const auto key = reinterpret_cast<uintptr_t>(addr);
    const bool endless = std::isinf(max_wait_ms) || max_wait_ms < 0;
    ts::futex_begin(key, ts::futex_continues(key));
    const int ret = __real_emscripten_futex_wait(addr, val, endless ? ts::kFutexSliceMs : max_wait_ms);
    // An endless wait comes back after each slice as a spurious wakeup (every caller loops on the
    // value), so a thread stuck here records where it is once per wait.
    const bool sliced = endless && ret == -ETIMEDOUT;
    if (sliced) {
        ts::refresh_clock_ms();
        if (char* buf = ts::stack_buffer()) {
            pg6_thread_state_capture_stack(buf, static_cast<int>(ts::kStackBytes));
            ts::mark_stack_valid();
        }
    } else if (ret == -ETIMEDOUT && max_wait_ms >= ts::kClockRefreshTimeoutMs) {
        ts::refresh_clock_ms();
    }
    ts::futex_end(sliced);
    return sliced ? 0 : ret;
}
