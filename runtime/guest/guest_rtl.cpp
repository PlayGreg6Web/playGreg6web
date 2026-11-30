#include "guest/guest_rtl.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "guest/com_bridge.h"
#include "guest/guest_callbacks.h"
#include "guest/guest_exceptions.h"
#include "os/guest_window.h"
#include "os/win32_kernel.h"
#include "os/win32_rtl.h"
#include "os/win32_sync.h"

#if defined(__cpp_exceptions) || defined(_CPPUNWIND) || defined(__EXCEPTIONS)
#define PG6_RTL_TRY try
#define PG6_RTL_CATCH_ALL catch (...)
#else
#define PG6_RTL_TRY if (true)
#define PG6_RTL_CATCH_ALL else if (false)
#endif

namespace playgta6::guest::rtl {

namespace com = playgta6::guest::com;
namespace win32 = playgta6::os::win32;

namespace {

// ---------------------------------------------------------------------------
// FLS
// ---------------------------------------------------------------------------

bool fls_invoke(void* ctx, uint64_t callback, uint64_t value) {
    auto* state = static_cast<GuestState*>(ctx);
    com::GuestFunction<void(uint64_t)>(callback).call_top_level(*state, value);
    return !unwind_pending(*state);
}

// ---------------------------------------------------------------------------
// Thread pool
// ---------------------------------------------------------------------------

// Persistent record of one guest work object (its callback may run many times). It is deleted
// exactly once, by whichever of CloseThreadpoolWork and the last outstanding callback observes
// closed && pending == 0 on the single atomic `state` word (bit 63 = closed, bits 0..62 = pending).
constexpr uint64_t kWorkClosedBit = uint64_t{1} << 63;
constexpr uint64_t kWorkPendingMask = kWorkClosedBit - 1;

struct WorkRecord {
    uint64_t function = 0;
    uint64_t context = 0;
    std::atomic<uint64_t> state{0};
};

// WorkRecord objects allocated and not yet deleted (tests: a double delete drives it below zero).
std::atomic<int64_t> g_work_records{0};

// One-shot record of a TrySubmitThreadpoolCallback.
struct SimpleRecord {
    uint64_t function = 0;
    uint64_t context = 0;
};

constexpr size_t kSimplePoolCapacity = 64;

struct PoolRegistry {
    std::shared_mutex mutex;
    std::unordered_map<uint64_t, WorkRecord*> works;  // key: the PTP_WORK value handed to the guest
    std::atomic<uint64_t> simple_live{0};
    std::atomic<uint64_t> simple_pool_mask{0};
    SimpleRecord simple_pool[kSimplePoolCapacity]{};
};

PoolRegistry& pool() {
    static auto* instance = new PoolRegistry();
    return *instance;
}

void delete_work_record(WorkRecord* record) {
    delete record;
    g_work_records.fetch_sub(1, std::memory_order_relaxed);
}

// Lock-free pending decrement paired atomically with close_work_impl's fetch_or(kWorkClosedBit).
void release_work_pending(WorkRecord* record) {
    uint64_t cur = record->state.load(std::memory_order_acquire);
    for (;;) {
        const uint64_t pend = cur & kWorkPendingMask;
        if (pend == 0) {
            return;
        }
        const uint64_t next = (cur & kWorkClosedBit) | (pend - 1);
        if (record->state.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
            if (pend == 1 && (cur & kWorkClosedBit) != 0) {
                delete_work_record(record);
            }
            return;
        }
    }
}

SimpleRecord* alloc_simple_record(uint64_t callback, uint64_t context) {
    PoolRegistry& reg = pool();
    uint64_t mask = reg.simple_pool_mask.load(std::memory_order_relaxed);
    while (mask != ~uint64_t{0}) {
        const unsigned idx = static_cast<unsigned>(std::countr_one(mask));
        const uint64_t bit = uint64_t{1} << idx;
        if (reg.simple_pool_mask.compare_exchange_weak(mask, mask | bit, std::memory_order_acquire,
                                                       std::memory_order_relaxed)) {
            SimpleRecord* r = &reg.simple_pool[idx];
            r->function = callback;
            r->context = context;
            return r;
        }
    }
    return new SimpleRecord{callback, context};
}

void free_simple_record(SimpleRecord* record) {
    PoolRegistry& reg = pool();
    const uintptr_t addr = reinterpret_cast<uintptr_t>(record);
    const uintptr_t base = reinterpret_cast<uintptr_t>(&reg.simple_pool[0]);
    const uintptr_t end = reinterpret_cast<uintptr_t>(&reg.simple_pool[kSimplePoolCapacity]);
    if (addr >= base && addr < end) {
        const size_t idx = static_cast<size_t>(record - &reg.simple_pool[0]);
        reg.simple_pool_mask.fetch_and(~(uint64_t{1} << idx), std::memory_order_release);
        return;
    }
    delete record;
}

void work_entry(Pg6TpCallbackInstance* instance, void* context, Pg6TpWork* work) {
    auto* record = static_cast<WorkRecord*>(context);
    const uint64_t function = record->function;
    const uint64_t guest_context = record->context;
    PG6_RTL_TRY {
        GuestState& state = com::current_guest_state();
        com::GuestFunction<void(uint64_t, uint64_t, uint64_t)>(function).call_top_level(
            state, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(instance)), guest_context,
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(work)));
    }
    PG6_RTL_CATCH_ALL {
        // A fault inside a pool callback has been reported by the fault handler.
    }
    // Atomic state word resolves the O32 close-vs-last-callback race without taking pool().mutex.
    release_work_pending(record);
}

void simple_entry(Pg6TpCallbackInstance* instance, void* context) {
    auto* record = static_cast<SimpleRecord*>(context);
    const uint64_t function = record->function;
    const uint64_t guest_context = record->context;
    free_simple_record(record);
    pool().simple_live.fetch_sub(1, std::memory_order_relaxed);
    PG6_RTL_TRY {
        GuestState& state = com::current_guest_state();
        com::GuestFunction<void(uint64_t, uint64_t)>(function).call_top_level(
            state, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(instance)), guest_context);
    }
    PG6_RTL_CATCH_ALL {
    }
}

void report_unknown_work(uint64_t token, const char* api) {
    char text[128];
    std::snprintf(text, sizeof(text), "%s: unknown thread-pool work 0x%016" PRIx64, api, token);
    com::detail::diagnostic(text);
}

WorkRecord* find_work(uint64_t token, const char* api) {
    PoolRegistry& reg = pool();
    {
        std::shared_lock<std::shared_mutex> lock(reg.mutex);
        auto it = reg.works.find(token);
        if (it != reg.works.end()) {
            return it->second;
        }
    }
    report_unknown_work(token, api);
    return nullptr;
}

// ---------------------------------------------------------------------------
// Import thunk implementations
// ---------------------------------------------------------------------------

int32_t fls_free_impl(com::CallContext& ctx, uint32_t index) {
    return win32::FlsFree(index, &fls_invoke, &ctx.state) ? 1 : 0;
}

int32_t init_once_impl(com::CallContext& ctx,
                       uint64_t once_va,
                       uint64_t callback,
                       uint64_t parameter,
                       com::GuestPtr<uint64_t> context_out) {
    auto* once = static_cast<Pg6InitOnce*>(com::guest_to_host(once_va, sizeof(Pg6InitOnce)));
    if (once == nullptr || callback == 0) {
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    // Lock-free fast path for already-completed INIT_ONCE (avoids std::function + mark_written).
    if ((reinterpret_cast<uintptr_t>(once) & 7u) == 0) {
        const uint64_t state_word = std::atomic_ref<uint64_t>(once->ptr).load(std::memory_order_acquire);
        if ((state_word & 3u) == 2u) {
            if (!context_out.is_null() && !context_out.write(state_word & ~uint64_t{3})) {
                com::detail::log_bad_pointer("InitOnceExecuteOnce context", context_out.va());
            }
            return 1;
        }
    }
    GuestState& state = ctx.state;
    uint64_t result = 0;
    const bool ok = win32::InitOnceRun(
        once,
        [&](uint64_t* context) {
            const uint64_t slot = com::guest_alloc(sizeof(uint64_t));  // PVOID* Context, zeroed
            if (slot == 0) {
                win32::SetLastError(win32::ERROR_NOT_ENOUGH_MEMORY);
                return win32::InitOnceOutcome::Failed;
            }
            // Not a top-level call: an exception leaving the callback reaches the caller's frames.
            const int32_t r = com::GuestFunction<int32_t(uint64_t, uint64_t, uint64_t)>(callback).call(
                state, once_va, parameter, slot);
            uint64_t value = 0;
            const bool unwinding = unwind_pending(state);
            if (!unwinding) {
                com::read_guest(slot, value);
            }
            com::guest_free(slot);
            if (unwinding) {
                return win32::InitOnceOutcome::Abandoned;
            }
            *context = value;
            return r != 0 ? win32::InitOnceOutcome::Completed : win32::InitOnceOutcome::Failed;
        },
        &result);
    os::guest_window::mark_written(once_va, sizeof(Pg6InitOnce));  // O37: the state word changed
    if (unwind_pending(state)) {
        return 0;
    }
    if (ok && !context_out.is_null() && !context_out.write(result)) {
        com::detail::log_bad_pointer("InitOnceExecuteOnce context", context_out.va());
    }
    return ok ? 1 : 0;
}

uint16_t capture_back_trace_impl(com::CallContext& ctx,
                                 uint32_t frames_to_skip,
                                 uint32_t frames_to_capture,
                                 com::GuestPtr<uint64_t> back_trace,
                                 com::GuestPtr<uint32_t> back_trace_hash) {
    constexpr uint32_t kMaxFrames = 1024;
    constexpr uint32_t kInlineFrames = 128;
    if (!back_trace_hash.is_null()) {
        back_trace_hash.write(0);
    }
    if (frames_to_capture == 0) {
        return 0;
    }
    if (back_trace.is_null()) {
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    os::VirtualMemoryArena& arena = com::guest_memory();
    GuestContext rec{};
    if (!capture_caller_context(arena, ctx.state, rec)) {
        return 0;
    }
    const uint32_t cap = std::min(frames_to_capture, kMaxFrames);
    uint64_t stack_frames[kInlineFrames];
    std::vector<uint64_t> heap_frames;
    uint64_t* frames = stack_frames;
    if (cap > kInlineFrames) {
        heap_frames.resize(cap);
        frames = heap_frames.data();
    }
    uint32_t count = 0;
    uint32_t hash = 0;
    uint32_t skipped = 0;
    uint32_t steps = 0;
    while (steps++ < kMaxFrames && count < cap) {
        const uint64_t pc = rec.rip;
        if (pc == 0 || pc_to_image_base(pc) == 0) {
            break;  // not guest code: the boundary of the outermost guest call
        }
        if (skipped < frames_to_skip) {
            ++skipped;
        } else {
            frames[count++] = pc;
            hash += static_cast<uint32_t>(pc);
        }
        const uint64_t old_rsp = rec.gpr[GuestReg::Rsp];
        uint64_t image_base = 0;
        const uint64_t entry = lookup_function_entry(arena, pc, &image_base);
        if (entry == 0) {
            uint64_t return_address = 0;  // leaf function: the return address is at [rsp]
            if (!com::read_guest(old_rsp, return_address)) {
                break;
            }
            rec.rip = return_address;
            rec.gpr[GuestReg::Rsp] = old_rsp + 8;
        } else {
            uint64_t handler_data = 0;
            uint64_t frame = 0;
            bool ok = false;
            virtual_unwind(arena, 0, image_base, pc, entry, rec, &handler_data, &frame, nullptr, &ok);
            if (!ok) {
                break;
            }
        }
        if (rec.gpr[GuestReg::Rsp] <= old_rsp) {
            break;  // no progress: corrupt unwind data
        }
    }
    if (count != 0 &&
        !com::write_guest(back_trace.va(), frames, static_cast<size_t>(count) * sizeof(uint64_t))) {
        com::detail::log_bad_pointer("RtlCaptureStackBackTrace buffer", back_trace.va());
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    if (!back_trace_hash.is_null()) {
        back_trace_hash.write(hash);
    }
    return static_cast<uint16_t>(count);
}

uint64_t create_work_impl(uint64_t callback, uint64_t context, uint64_t callback_environ) {
    (void)callback_environ;
    if (callback == 0) {
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    auto* record = new WorkRecord();
    g_work_records.fetch_add(1, std::memory_order_relaxed);
    record->function = callback;
    record->context = context;
    Pg6TpWork* work = win32::CreateThreadpoolWork(&work_entry, record, nullptr);
    if (work == nullptr) {
        delete_work_record(record);
        return 0;
    }
    const uint64_t token = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(work));
    PoolRegistry& reg = pool();
    std::unique_lock<std::shared_mutex> lock(reg.mutex);
    reg.works[token] = record;
    return token;
}

void submit_work_impl(uint64_t token) {
    WorkRecord* record = nullptr;
    {
        PoolRegistry& reg = pool();
        std::shared_lock<std::shared_mutex> lock(reg.mutex);
        auto it = reg.works.find(token);
        if (it != reg.works.end()) {
            record = it->second;
            record->state.fetch_add(1, std::memory_order_acq_rel);
        }
    }
    if (record == nullptr) {
        report_unknown_work(token, "SubmitThreadpoolWork");
        return;
    }
    if (win32::SubmitThreadpoolWork(reinterpret_cast<Pg6TpWork*>(static_cast<uintptr_t>(token)))) {
        return;
    }
    // Never queued, so no callback will release the pending count taken above (O35).
    release_work_pending(record);
}

void wait_work_impl(uint64_t token, bool cancel_pending) {
    WorkRecord* record = find_work(token, "WaitForThreadpoolWorkCallbacks");
    if (record == nullptr) {
        return;
    }
    win32::WaitForThreadpoolWorkCallbacks(reinterpret_cast<Pg6TpWork*>(static_cast<uintptr_t>(token)),
                                          cancel_pending);
    if (cancel_pending) {
        // Everything is idle now: submissions cancelled before they ran never call work_entry.
        PoolRegistry& reg = pool();
        std::unique_lock<std::shared_mutex> lock(reg.mutex);
        if (auto it = reg.works.find(token); it != reg.works.end()) {
            it->second->state.fetch_and(kWorkClosedBit, std::memory_order_acq_rel);
        }
    }
}

void close_work_impl(uint64_t token) {
    PoolRegistry& reg = pool();
    WorkRecord* record = nullptr;
    bool destroy = false;
    {
        std::unique_lock<std::shared_mutex> lock(reg.mutex);
        auto it = reg.works.find(token);
        if (it != reg.works.end()) {
            record = it->second;
            reg.works.erase(it);
            const uint64_t prev = record->state.fetch_or(kWorkClosedBit, std::memory_order_acq_rel);
            destroy = (prev & kWorkPendingMask) == 0;  // otherwise the last outstanding callback deletes it
        }
    }
    if (record == nullptr) {
        report_unknown_work(token, "CloseThreadpoolWork");
        return;
    }
    win32::CloseThreadpoolWork(reinterpret_cast<Pg6TpWork*>(static_cast<uintptr_t>(token)));
    if (destroy) {
        delete_work_record(record);
    }
}

int32_t try_submit_callback_impl(uint64_t callback, uint64_t context, uint64_t callback_environ) {
    (void)callback_environ;
    if (callback == 0) {
        win32::SetLastError(win32::ERROR_INVALID_PARAMETER);
        return 0;
    }
    SimpleRecord* record = alloc_simple_record(callback, context);
    pool().simple_live.fetch_add(1, std::memory_order_relaxed);
    if (!win32::TrySubmitThreadpoolCallback(&simple_entry, record, nullptr)) {
        pool().simple_live.fetch_sub(1, std::memory_order_relaxed);
        free_simple_record(record);
        return 0;
    }
    return 1;
}

}  // namespace

void run_fls_thread_exit(GuestState& state) {
    PG6_RTL_TRY {
        win32::fls_run_thread_exit(&fls_invoke, &state);
    }
    PG6_RTL_CATCH_ALL {
        win32::fls_run_thread_exit(nullptr, nullptr);  // a fault ended the destructors: just release
    }
}

uint64_t live_pool_records() {
    PoolRegistry& reg = pool();
    std::shared_lock<std::shared_mutex> lock(reg.mutex);
    return reg.works.size() + reg.simple_live.load(std::memory_order_relaxed);
}

int64_t live_work_records() {
    return g_work_records.load(std::memory_order_relaxed);
}

void reset_rtl() {
    PoolRegistry& reg = pool();
    std::unique_lock<std::shared_mutex> lock(reg.mutex);
    for (auto& [token, record] : reg.works) {
        (void)token;
        delete_work_record(record);
    }
    reg.works.clear();
    reg.simple_live.store(0, std::memory_order_relaxed);
    reg.simple_pool_mask.store(0, std::memory_order_relaxed);
}

}  // namespace playgta6::guest::rtl

namespace rtl = playgta6::guest::rtl;
namespace gcom = playgta6::guest::com;

extern "C" {

void pg6_gthunk_fls_free(void* state) {
    gcom::function_thunk<&rtl::fls_free_impl>()(state);
}

void pg6_gthunk_init_once_execute_once(void* state) {
    gcom::function_thunk<&rtl::init_once_impl>()(state);
}

void pg6_gthunk_rtl_capture_stack_back_trace(void* state) {
    gcom::function_thunk<&rtl::capture_back_trace_impl>()(state);
}

void pg6_gthunk_create_threadpool_work(void* state) {
    gcom::function_thunk<&rtl::create_work_impl>()(state);
}

void pg6_gthunk_submit_threadpool_work(void* state) {
    gcom::function_thunk<&rtl::submit_work_impl>()(state);
}

void pg6_gthunk_wait_for_threadpool_work_callbacks(void* state) {
    gcom::function_thunk<&rtl::wait_work_impl>()(state);
}

void pg6_gthunk_close_threadpool_work(void* state) {
    gcom::function_thunk<&rtl::close_work_impl>()(state);
}

void pg6_gthunk_try_submit_threadpool_callback(void* state) {
    gcom::function_thunk<&rtl::try_submit_callback_impl>()(state);
}

}  // extern "C"
