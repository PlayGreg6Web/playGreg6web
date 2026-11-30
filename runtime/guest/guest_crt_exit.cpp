#include "guest/guest_crt_exit.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "guest/com_bridge.h"
#include "guest/guest_callbacks.h"
#include "guest/guest_rtl.h"
#include "os/os_shim.h"
#include "os/ucrt_bridge.h"

namespace playgta6::guest::crt_exit {

namespace com = playgta6::guest::com;

namespace {

constexpr uint64_t kInitialEntries = 32;
constexpr uint64_t kMaxGrowth = 512;
constexpr uint64_t kMaxEntries = uint64_t{1} << 24;
constexpr size_t kInlineBuffers = 16;
constexpr size_t kCopyChunkEntries = 256;

struct ExitState {
    std::recursive_mutex lock;  // UCRT's exit lock
    // Inline buffer tracking avoids per-node heap allocs for the common case (<= 16 tables).
    std::array<uint64_t, kInlineBuffers> inline_buffers{};
    size_t inline_buffer_count = 0;
    std::vector<uint64_t> overflow_buffers;
    uint64_t atexit_table = 0;
    uint64_t at_quick_exit_table = 0;
    std::atomic<uint64_t> tls_callback{0};
    std::atomic<bool> tls_callback_called{false};
};

ExitState& exit_state() {
    static ExitState instance;
    return instance;
}

bool read_table(uint64_t table_va, GuestOnexitTable& table) {
    if (table_va == 0 || !com::read_guest(table_va, table)) {
        com::detail::log_bad_pointer("_onexit_table_t", table_va);
        return false;
    }
    return true;
}

bool is_empty(const GuestOnexitTable& t) {
    return t.first == 0 || t.first == kTableSentinel;
}

// Caller holds the exit lock.
void track_buffer(ExitState& s, uint64_t buffer) {
    if (s.inline_buffer_count < kInlineBuffers) {
        s.inline_buffers[s.inline_buffer_count++] = buffer;
    } else {
        s.overflow_buffers.push_back(buffer);
    }
}

// Caller holds the exit lock.
void free_buffer(ExitState& s, uint64_t buffer) {
    if (buffer == 0) {
        return;
    }
    for (size_t i = 0; i < s.inline_buffer_count; ++i) {
        if (s.inline_buffers[i] == buffer) {
            s.inline_buffers[i] = s.inline_buffers[--s.inline_buffer_count];
            com::guest_free(buffer);
            return;
        }
    }
    for (size_t i = 0; i < s.overflow_buffers.size(); ++i) {
        if (s.overflow_buffers[i] == buffer) {
            s.overflow_buffers[i] = s.overflow_buffers.back();
            s.overflow_buffers.pop_back();
            com::guest_free(buffer);
            return;
        }
    }
}

// Caller holds the exit lock.
uint64_t process_table(ExitState& s, uint64_t ExitState::*member) {
    if (s.*member == 0) {
        s.*member = com::guest_alloc(sizeof(GuestOnexitTable));  // zero-filled: an empty table
        if (s.*member == 0) {
            com::detail::diagnostic("crt exit: out of guest memory for the process exit table");
        }
    }
    return s.*member;
}

// Caller holds the exit lock.
int32_t register_function_locked(ExitState& s, uint64_t table_va, uint64_t function) {
    GuestOnexitTable t{};
    if (!read_table(table_va, t)) {
        return -1;
    }
    if (function == 0) {
        return 0;
    }
    if (is_empty(t)) {
        t = GuestOnexitTable{0, 0, 0};
    }
    if (t.last < t.first || t.end < t.last || ((t.last - t.first) & 7u) != 0 || ((t.end - t.first) & 7u) != 0) {
        char msg[96];
        std::snprintf(msg, sizeof(msg), "crt exit: corrupt _onexit_table_t at 0x%016" PRIx64, table_va);
        com::detail::diagnostic(msg);
        return -1;
    }
    if (t.last == t.end) {
        const uint64_t count = (t.last - t.first) / 8;
        const uint64_t capacity = count == 0 ? kInitialEntries : count + std::min(count, kMaxGrowth);
        if (capacity > kMaxEntries) {
            return -1;
        }
        const uint64_t buffer = com::guest_alloc(capacity * 8);
        if (buffer == 0) {
            com::detail::diagnostic("crt exit: out of guest memory growing an onexit table");
            return -1;
        }
        if (count != 0) {
            uint64_t chunk[kCopyChunkEntries];
            uint64_t copied = 0;
            while (copied < count) {
                const uint64_t n = std::min<uint64_t>(count - copied, kCopyChunkEntries);
                const size_t bytes = static_cast<size_t>(n) * 8;
                if (!com::read_guest(t.first + copied * 8, chunk, bytes) ||
                    !com::write_guest(buffer + copied * 8, chunk, bytes)) {
                    com::guest_free(buffer);
                    com::detail::log_bad_pointer("onexit table entries", t.first);
                    return -1;
                }
                copied += n;
            }
        }
        free_buffer(s, t.first);
        track_buffer(s, buffer);
        t = GuestOnexitTable{buffer, buffer + count * 8, buffer + capacity * 8};
    }
    if (!com::write_guest(t.last, function)) {
        com::detail::log_bad_pointer("onexit table entry", t.last);
        return -1;
    }
    t.last += 8;
    return com::write_guest(table_va, t) ? 0 : -1;
}

}  // namespace

int32_t initialize_table(uint64_t table_va) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    GuestOnexitTable t{};
    if (!read_table(table_va, t)) {
        return -1;
    }
    if (t.first != t.end) {
        return 0;  // already initialized
    }
    const GuestOnexitTable empty{0, 0, 0};
    return com::write_guest(table_va, empty) ? 0 : -1;
}

int32_t register_function(uint64_t table_va, uint64_t function) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    return register_function_locked(s, table_va, function);
}

int32_t execute_table(GuestState& state, uint64_t table_va) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    GuestOnexitTable t{};
    if (!read_table(table_va, t)) {
        return -1;
    }
    if (is_empty(t)) {
        return 0;
    }
    if (t.last < t.first || ((t.last - t.first) & 7u) != 0) {
        char msg[96];
        std::snprintf(msg, sizeof(msg), "crt exit: corrupt _onexit_table_t at 0x%016" PRIx64, table_va);
        com::detail::diagnostic(msg);
        return -1;
    }
    uint64_t first = t.first;
    uint64_t saved_first = t.first;
    uint64_t saved_last = t.last;
    uint64_t p = t.last;
    while (p > first) {
        p -= 8;
        uint64_t function = 0;
        if (!com::read_guest(p, function)) {
            com::detail::log_bad_pointer("onexit table entry", p);
            break;
        }
        if (function == 0) {
            continue;
        }
        const uint64_t cleared = 0;
        com::write_guest(p, cleared);  // each entry runs at most once
        com::GuestFunction<void()>(function).call_top_level(state);
        if (state.unwind_pending != 0) {
            return 0;  // a context restore (longjmp) out of a handler: leave at once
        }
        GuestOnexitTable now{};
        if (!com::read_guest(table_va, now)) {
            break;
        }
        if (now.first != saved_first || now.last != saved_last) {
            // A handler registered more handlers (or executed the table itself): restart from
            // the new end; entries already run are cleared.
            saved_first = now.first;
            saved_last = now.last;
            if (is_empty(now) || now.last < now.first || ((now.last - now.first) & 7u) != 0) {
                break;
            }
            first = now.first;
            p = now.last;
        }
    }
    GuestOnexitTable now{};
    if (com::read_guest(table_va, now) && !is_empty(now)) {
        free_buffer(s, now.first);
    }
    const GuestOnexitTable empty{0, 0, 0};
    com::write_guest(table_va, empty);
    return 0;
}

uint64_t atexit_table() {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    return process_table(s, &ExitState::atexit_table);
}

uint64_t at_quick_exit_table() {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    return process_table(s, &ExitState::at_quick_exit_table);
}

void set_thread_local_exit_callback(uint64_t function) {
    uint64_t expected = 0;
    if (!exit_state().tls_callback.compare_exchange_strong(expected, function) && function != expected) {
        char msg[160];
        std::snprintf(msg, sizeof(msg),
                      "crt exit: second thread-local exit callback 0x%016" PRIx64
                      " ignored (already registered: 0x%016" PRIx64 ")",
                      function, expected);
        com::detail::diagnostic(msg);
    }
}

uint64_t thread_local_exit_callback() {
    return exit_state().tls_callback.load();
}

void run_exit_cleanup(GuestState& state, ExitMode mode) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    if (mode == ExitMode::Full) {
        const uint64_t callback = s.tls_callback.load();
        if (callback != 0 && !s.tls_callback_called.exchange(true)) {
            // Thread-local destructors of the exiting thread run before the atexit handlers.
            com::GuestFunction<void(uint64_t, uint32_t, uint64_t)>(callback).call_top_level(state, 0, kDllProcessDetach, 0);
            if (state.unwind_pending != 0) {
                return;
            }
        }
        if (s.atexit_table != 0) {
            execute_table(state, s.atexit_table);
        }
        if (state.unwind_pending == 0) {
            // FLS destructors of the exiting thread (the CRT's per-thread data lives there).
            rtl::run_fls_thread_exit(state);
        }
    } else if (mode == ExitMode::Quick) {
        if (s.at_quick_exit_table != 0) {
            execute_table(state, s.at_quick_exit_table);
        }
    }
}

void exit_process(GuestState& state, int32_t code, ExitMode mode) {
    run_exit_cleanup(state, mode);
    if (mode == ExitMode::Full) {
        pg6_crt_exit(code);
    } else {
        pg6_crt__exit(code);
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg),
                  "crt exit: guest exit(%" PRId32 ") was not stopped by an exit hook; ending the host process",
                  code);
    os::log(msg);
    std::_Exit(code);
}

void reset_crt_exit() {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    s.inline_buffer_count = 0;
    s.overflow_buffers.clear();
    s.atexit_table = 0;
    s.at_quick_exit_table = 0;
    s.tls_callback.store(0);
    s.tls_callback_called.store(false);
}

// ---------------------------------------------------------------------------
// Import thunk implementations (marshaled by com::function_thunk)
// ---------------------------------------------------------------------------

namespace {

using com::CallContext;

int32_t crt_atexit_impl(uint64_t function) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    const uint64_t table = process_table(s, &ExitState::atexit_table);
    return table != 0 ? register_function_locked(s, table, function) : -1;
}

int32_t crt_at_quick_exit_impl(uint64_t function) {
    ExitState& s = exit_state();
    std::lock_guard<std::recursive_mutex> lock(s.lock);
    const uint64_t table = process_table(s, &ExitState::at_quick_exit_table);
    return table != 0 ? register_function_locked(s, table, function) : -1;
}

int32_t register_onexit_function_impl(uint64_t table, uint64_t function) {
    return register_function(table, function);
}

int32_t initialize_onexit_table_impl(uint64_t table) {
    return initialize_table(table);
}

int32_t execute_onexit_table_impl(CallContext& ctx, uint64_t table) {
    return execute_table(ctx.state, table);
}

void register_thread_local_exe_atexit_callback_impl(uint64_t function) {
    set_thread_local_exit_callback(function);
}

void exit_impl(CallContext& ctx, int32_t code) {
    exit_process(ctx.state, code, ExitMode::Full);
}

void quick_exit_impl(CallContext& ctx, int32_t code) {
    exit_process(ctx.state, code, ExitMode::Quick);
}

void underscore_exit_impl(CallContext& ctx, int32_t code) {
    exit_process(ctx.state, code, ExitMode::None);
}

void cexit_impl(CallContext& ctx) {
    run_exit_cleanup(ctx.state, ExitMode::Full);
    pg6_crt_cexit();  // host-registered handlers too
}

void c_exit_impl() {}

}  // namespace

}  // namespace playgta6::guest::crt_exit

namespace ce = playgta6::guest::crt_exit;
namespace gcom = playgta6::guest::com;

extern "C" {

void pg6_gthunk_crt_atexit(void* state) {
    gcom::function_thunk<&ce::crt_atexit_impl>()(state);
}

void pg6_gthunk_crt_at_quick_exit(void* state) {
    gcom::function_thunk<&ce::crt_at_quick_exit_impl>()(state);
}

void pg6_gthunk_register_onexit_function(void* state) {
    gcom::function_thunk<&ce::register_onexit_function_impl>()(state);
}

void pg6_gthunk_initialize_onexit_table(void* state) {
    gcom::function_thunk<&ce::initialize_onexit_table_impl>()(state);
}

void pg6_gthunk_execute_onexit_table(void* state) {
    gcom::function_thunk<&ce::execute_onexit_table_impl>()(state);
}

void pg6_gthunk_register_thread_local_exe_atexit_callback(void* state) {
    gcom::function_thunk<&ce::register_thread_local_exe_atexit_callback_impl>()(state);
}

void pg6_gthunk_exit(void* state) {
    gcom::function_thunk<&ce::exit_impl>()(state);
}

void pg6_gthunk_quick_exit(void* state) {
    gcom::function_thunk<&ce::quick_exit_impl>()(state);
}

void pg6_gthunk__exit(void* state) {
    gcom::function_thunk<&ce::underscore_exit_impl>()(state);
}

void pg6_gthunk__cexit(void* state) {
    gcom::function_thunk<&ce::cexit_impl>()(state);
}

void pg6_gthunk__c_exit(void* state) {
    gcom::function_thunk<&ce::c_exit_impl>()(state);
}

}  // extern "C"
