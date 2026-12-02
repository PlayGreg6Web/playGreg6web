#pragma once

// Win32 synchronization & thread pool shims (task O6).
//
// Every waitable kernel object (events, semaphores, mutexes, threads) is a "dispatcher object"
// implemented here and stored in the single HANDLE table owned by os/win32_kernel.cpp, so
// CloseHandle / WaitForSingleObject / WaitForMultipleObjects work on any of them. Object state is guarded by one process-wide dispatcher lock, which makes
// WaitForMultipleObjects(bWaitAll = TRUE) acquire all objects atomically.
//
// Blocking: all waits block the calling pthread. The runtime is built with
// -sENVIRONMENT=worker, so guest code never runs on the browser main thread; these shims must
// not be called from the page's main thread. CreateThread and the thread pool consume
// Emscripten pthread workers, so the pool size (-sPTHREAD_POOL_SIZE) must cover the guest's
// threads plus thread_pool_max_threads() pool workers.
//
// Guest-layout structs: CONDITION_VARIABLE is pointer-sized in the guest. The shim never
// stores state inside it; waiters are parked in a process-wide table keyed by its address.

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "os/win32_kernel.h"

// CONDITION_VARIABLE (zero-initialized == CONDITION_VARIABLE_INIT). Must match guest storage.
struct Pg6ConditionVariable {
    uint64_t reserved = 0;
};
static_assert(sizeof(Pg6ConditionVariable) == 8, "CONDITION_VARIABLE is pointer-sized on x64");

// Opaque thread pool objects (PTP_WORK / PTP_CALLBACK_INSTANCE); allocated by the runtime.
struct Pg6TpWork;
struct Pg6TpCallbackInstance;

// LPTHREAD_START_ROUTINE: DWORD (*)(LPVOID).
using Pg6ThreadStartRoutine = uint32_t (*)(void* parameter);
// PTP_WORK_CALLBACK: VOID (*)(PTP_CALLBACK_INSTANCE, PVOID, PTP_WORK).
using Pg6TpWorkCallback = void (*)(Pg6TpCallbackInstance* instance, void* context, Pg6TpWork* work);
// PTP_SIMPLE_CALLBACK: VOID (*)(PTP_CALLBACK_INSTANCE, PVOID).
using Pg6TpSimpleCallback = void (*)(Pg6TpCallbackInstance* instance, void* context);

namespace playgta6::os::win32 {

using ConditionVariable = Pg6ConditionVariable;

// Wait results & limits.
inline constexpr uint32_t WAIT_ABANDONED_0 = 0x00000080u;
inline constexpr uint32_t MAXIMUM_WAIT_OBJECTS = 64u;

// Error codes specific to this module.
inline constexpr uint32_t ERROR_NOT_OWNER = 288u;
inline constexpr uint32_t ERROR_TOO_MANY_POSTS = 298u;
inline constexpr uint32_t ERROR_TIMEOUT = 1460u;

// Threads.
inline constexpr uint32_t CREATE_SUSPENDED = 0x00000004u;
inline constexpr uint32_t STILL_ACTIVE = 259u;
inline constexpr uint32_t RESUME_THREAD_FAILED = 0xFFFFFFFFu;
// GetCurrentThread() pseudo-handle ((HANDLE)-2); never stored in the handle table.
inline constexpr Handle kCurrentThreadPseudoHandle = ~uint64_t{1};

// PG6_EVENT_TRACE=1 (handles from PG6_EVENT_TRACE_HANDLES, default 0x15f): log SetEvent, ReleaseSemaphore,
// ResetEvent and satisfied waits on those handles to stderr with thread, guest caller and time.
// The boot installs `caller`, which returns the guest return address of the calling thread's
// latest import call (0 on host threads).
void set_event_trace_caller(uint64_t (*caller)());
bool event_trace_enabled(Handle handle);
// PG6_EVENT_TRACE is set: trace lines may ask the caller hook above for the latest dispatch.
bool event_trace_any();
// Extra trace line for a traced handle (e.g. a fence wait registered on it).
void event_trace_note(const char* op, Handle handle, const char* detail);
// #2419: a fence wait was registered on (armed) or fired/dropped from (disarmed) this event. While
// armed, a guest thread blocking on it counts as a host GPU wait for the guest clock
// (HostGpuWaitScope in win32_kernel.h).
void note_gpu_fence_event(Handle handle, bool armed);

// Blocked-wait diagnostics (#2419): the boot installs a guest symbolizer ("sub_X+0x..", "" when the
// address is not in lifted code) and its clock (boot ms), so blocked_waits_json / blocked_sync_json
// name each waiter's guest caller and when the wait started. Unset: callers stay hex, no start time.
void set_wait_diag_hooks(std::string (*symbolize)(uint64_t va), uint64_t (*now_ms)());
// Guest return address of the calling thread's latest import call (the event-trace caller hook), 0
// on host threads or without the hook.
uint64_t guest_wait_caller();
// Boot ms from the installed clock; ~0 without one.
uint64_t guest_wait_clock_ms();
// The installed symbolizer's text for `va`; "" for 0 or without one.
std::string guest_wait_symbol(uint64_t va);

// Threads parked in a WaitFor* call for at least `min_blocked_ms`, as a JSON array: per object its
// type and state (event signaled / semaphore count / mutex owner / thread exited), whether it is
// signaled for the waiter while the waiter is still parked (a lost wakeup in this runtime), the
// signals since the waiter parked, and the last signaler (thread, guest caller, how long ago); per
// waiter its guest caller (return address of the wait import, symbolized) and start (boot ms), per
// object its name when it has one.
std::string blocked_waits_json(uint32_t min_blocked_ms);

// PG6_WAIT_PROFILE=1: per guest call site of Sleep / WaitFor*, call count and time spent, how far
// Sleep overshot its request, and for waits that parked, the signal -> wake latency and the guest
// call site that signaled. Every PG6_WAIT_PROFILE_MS (default 10000) the window's top sites go
// to stderr as `[wait-profile]` lines and the counters reset. Read on the first wait; off, a wait
// pays one branch.
bool wait_profile_enabled();
// Records a guest Sleep(requested_ms) that started at `start` and has just returned.
void wait_profile_sleep(uint32_t requested_ms, std::chrono::steady_clock::time_point start);
// The `[wait-profile]` lines of the window since the last report (or the start); starts a new window.
std::string wait_profile_take_report();
// Records a guest SleepConditionVariable* that started at `start` and has just returned.
void wait_profile_condvar(bool timed_out, std::chrono::steady_clock::time_point start);
// Switches the profile on without PG6_WAIT_PROFILE and without the stderr reporter (the browser
// boot, #2419): windows of `interval_ms` (0: 1000) on the wait clock (set_wait_diag_hooks) close on
// the next recorded wait; the last 64 are kept with their 12 busiest sites by call count.
void wait_profile_keep_windows(uint32_t interval_ms);
// The kept windows as {"interval_ms":N,"windows":[{"from_ms","to_ms","sites","top":[{"kind",
// "site","signaler"?,"calls","timeouts","total_ms","requested_ms"?,"parked"?,"wake_avg_ms"?}]}]},
// sites symbolized; "" unless wait_profile_keep_windows ran.
std::string wait_profile_windows_json();

// SleepConditionVariableSRW flags.
inline constexpr uint32_t CONDITION_VARIABLE_LOCKMODE_SHARED = 0x1u;

// ---------------------------------------------------------------------------
// Runtime configuration (not Win32 APIs)
// ---------------------------------------------------------------------------

inline constexpr uint64_t kDefaultProcessAffinityMask = 0xFFFFull;  // 16 logical processors
inline constexpr uint32_t kDefaultThreadPoolThreads = 2;
inline constexpr uint32_t kMaxThreadPoolThreads = 64;

// Process affinity mask that SetThreadAffinityMask validates against (mask must be non-zero).
// Browsers cannot pin threads, so affinity masks are recorded but have no scheduling effect.
bool set_process_affinity_mask(uint64_t mask);
uint64_t get_process_affinity_mask();

// Bounded worker count for the Vista thread pool (1..kMaxThreadPoolThreads). Applies the next
// time the pool starts (lazily on first submission, or after shutdown_thread_pool()).
bool set_thread_pool_max_threads(uint32_t count);
uint32_t thread_pool_max_threads();

// Runs every callback already queued, then joins the pool workers. Later submissions start a
// fresh pool. Must not be called from a pool callback.
void shutdown_thread_pool();

// ---------------------------------------------------------------------------
// Semaphores & mutexes (dispatcher objects in the shared HANDLE table)
// ---------------------------------------------------------------------------

Handle CreateSemaphoreA(void* security_attributes,
                        int32_t initial_count,
                        int32_t maximum_count,
                        const char* name);
Handle CreateSemaphoreW(void* security_attributes,
                        int32_t initial_count,
                        int32_t maximum_count,
                        const char16_t* name);
bool ReleaseSemaphore(Handle semaphore, int32_t release_count, int32_t* previous_count);

Handle CreateMutexA(void* security_attributes, bool initial_owner, const char* name);
Handle CreateMutexW(void* security_attributes, bool initial_owner, const char16_t* name);
bool ReleaseMutex(Handle mutex);

// ---------------------------------------------------------------------------
// Waiting (WaitForSingleObject is declared in os/win32_kernel.h and implemented here)
// ---------------------------------------------------------------------------

// Alertable waits are accepted but APCs are not supported, so they never return
// WAIT_IO_COMPLETION.
uint32_t WaitForSingleObjectEx(Handle handle, uint32_t timeout_ms, bool alertable);
uint32_t WaitForMultipleObjects(uint32_t count,
                                const Handle* handles,
                                bool wait_all,
                                uint32_t timeout_ms);
uint32_t WaitForMultipleObjectsEx(uint32_t count,
                                  const Handle* handles,
                                  bool wait_all,
                                  uint32_t timeout_ms,
                                  bool alertable);

// ---------------------------------------------------------------------------
// Condition variables (SRW locks / critical sections from os/win32_kernel)
// ---------------------------------------------------------------------------

void InitializeConditionVariable(ConditionVariable* condition_variable);
// Returns false with ERROR_TIMEOUT when the timeout elapses; the lock is re-acquired either way.
bool SleepConditionVariableSRW(ConditionVariable* condition_variable,
                               SrwLock* srw_lock,
                               uint32_t timeout_ms,
                               uint32_t flags);
// The critical section must be entered exactly once by the caller.
bool SleepConditionVariableCS(ConditionVariable* condition_variable,
                              CriticalSection* critical_section,
                              uint32_t timeout_ms);
void WakeConditionVariable(ConditionVariable* condition_variable);
void WakeAllConditionVariable(ConditionVariable* condition_variable);

// ---------------------------------------------------------------------------
// Address-based waiting (WaitOnAddress / WakeByAddressSingle / WakeByAddressAll)
// ---------------------------------------------------------------------------

// Atomically compares `address_size` bytes (1, 2, 4, or 8) at `address` against `compare_address`
// and blocks until woken by WakeByAddress* (or `timeout_ms` elapses) while they remain equal.
// Returns true if the values differed or the waiter was woken; false with ERROR_TIMEOUT on timeout
// or ERROR_INVALID_PARAMETER on invalid arguments.
bool WaitOnAddress(volatile void* address,
                   void* compare_address,
                   size_t address_size,
                   uint32_t timeout_ms);
void WakeByAddressSingle(void* address);
void WakeByAddressAll(void* address);

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

// stack_size is ignored (pthread stacks are sized by the Emscripten build). The returned handle
// is signaled when the thread exits; mutexes it still owns become abandoned at that point.
Handle CreateThread(void* security_attributes,
                    uint64_t stack_size,
                    Pg6ThreadStartRoutine start_address,
                    void* parameter,
                    uint32_t creation_flags,
                    uint32_t* thread_id);
uint32_t ResumeThread(Handle thread);
bool GetExitCodeThread(Handle thread, uint32_t* exit_code);
Handle GetCurrentThread();
uint32_t GetCurrentThreadId();
Handle OpenThreadById(uint32_t thread_id);
uint64_t SetThreadAffinityMask(Handle thread, uint64_t affinity_mask);
bool GetThreadAffinityMask(Handle thread, uint64_t* out_mask);
// Live OS/pthread threads currently spawned via CreateThread (excluding CREATE_SUSPENDED
// threads that have never been resumed, and decremented before a thread handle signals exit).
uint32_t live_guest_thread_count();

// M:N park probe (#2419), measurement only: how many CreateThread threads are blocked right now in
// a wait an M:N scheduler could park without a host thread (WaitFor*, SleepConditionVariable*,
// WaitOnAddress, Sleep) whose timeout is INFINITE or at least `min_timeout_ms`. 0 (the default)
// turns it off; nothing is scheduled differently either way.
void set_park_probe_min_timeout_ms(uint32_t min_timeout_ms);
uint32_t park_probe_min_timeout_ms();
uint32_t parkable_guest_thread_count();
// CreateThread threads parked in a WaitFor* call for at least `min_blocked_ms` (any timeout).
uint32_t long_blocked_guest_thread_count(uint32_t min_blocked_ms);

// Counts the calling CreateThread thread in parkable_guest_thread_count() while it lives.
class ScopedParkableWait {
public:
    explicit ScopedParkableWait(uint32_t timeout_ms) noexcept;
    ~ScopedParkableWait();
    ScopedParkableWait(const ScopedParkableWait&) = delete;
    ScopedParkableWait& operator=(const ScopedParkableWait&) = delete;

private:
    bool counted_ = false;
};

// Thread inventory behind the boot report's `threads[]` (every thread that used the Win32 layer: CreateThread
// threads, the boot thread, host-created pool threads; exited ones stay). Wait kinds are static strings:
// "event" / "semaphore" / "mutex" / "thread" (first object of a WaitFor*), "cs", "srw_excl", "srw_shared",
// "cv_cs", "cv_srw", "init_once", "addr" (WaitOnAddress), "sleep", "pool_work".
struct ThreadInventoryEntry {
    uint32_t thread_id = 0;
    int64_t created_ns = 0;  // std::chrono::steady_clock epoch, like now_ns
    int64_t now_ns = 0;
    uint32_t creator_thread_id = 0;  // 0: not made by CreateThread
    uint64_t creator_caller = 0;     // guest return address of the CreateThread call (0: unknown)
    uint64_t entry = 0;              // guest start routine of CreateThread (0: unknown)
    uint64_t affinity_mask = 0;
    int32_t priority = 0;
    int32_t ideal_processor = -1;  // -1: never set
    bool exited = false;
    uint64_t cpu_ns = 0;  // 0 where the host has no per-thread counter
    uint64_t longest_wait_ns = 0;
    const char* longest_wait_kind = nullptr;
    const char* wait_kind = nullptr;  // what the thread is parked on now (null: not parked in a tracked wait)
    uint64_t wait_ns = 0;             // for how long
};
std::vector<ThreadInventoryEntry> thread_inventory();
// Guest layer: the start routine a CreateThread thread was given.
void set_thread_entry(uint32_t thread_id, uint64_t entry);
// SetThreadPriority / SetThreadIdealProcessorEx record into the inventory (affinity is read from the thread).
void note_thread_priority(Handle thread, int32_t priority);
void note_thread_ideal_processor(Handle thread, uint32_t processor);

// ---------------------------------------------------------------------------
// Vista thread pool (work objects + simple callbacks). Callback environments are accepted and
// ignored; all callbacks run on the single bounded process pool.
// ---------------------------------------------------------------------------

Pg6TpWork* CreateThreadpoolWork(Pg6TpWorkCallback callback, void* context, void* callback_environ);
// False when the work was not queued (null, closed, or the pool refused it): no callback will run.
bool SubmitThreadpoolWork(Pg6TpWork* work);
// Tests: the next `count` pool submissions (work and simple callbacks) fail as if the pool refused them.
void fail_next_thread_pool_submissions_for_testing(uint32_t count);
void WaitForThreadpoolWorkCallbacks(Pg6TpWork* work, bool cancel_pending_callbacks);
void CloseThreadpoolWork(Pg6TpWork* work);
bool TrySubmitThreadpoolCallback(Pg6TpSimpleCallback callback,
                                 void* context,
                                 void* callback_environ);

}  // namespace playgta6::os::win32

// ---------------------------------------------------------------------------
// Prefixed C-ABI entrypoints
// ---------------------------------------------------------------------------

extern "C" {

Pg6Handle pg6_win32_create_semaphore_a(void* security_attributes,
                                       int32_t initial_count,
                                       int32_t maximum_count,
                                       const char* name);
Pg6Handle pg6_win32_create_semaphore_w(void* security_attributes,
                                       int32_t initial_count,
                                       int32_t maximum_count,
                                       const char16_t* name);
int32_t pg6_win32_release_semaphore(Pg6Handle semaphore,
                                    int32_t release_count,
                                    int32_t* previous_count);

Pg6Handle pg6_win32_create_mutex_a(void* security_attributes,
                                   int32_t initial_owner,
                                   const char* name);
Pg6Handle pg6_win32_create_mutex_w(void* security_attributes,
                                   int32_t initial_owner,
                                   const char16_t* name);
int32_t pg6_win32_release_mutex(Pg6Handle mutex);

uint32_t pg6_win32_wait_for_single_object_ex(Pg6Handle handle,
                                             uint32_t timeout_ms,
                                             int32_t alertable);
uint32_t pg6_win32_wait_for_multiple_objects(uint32_t count,
                                             const Pg6Handle* handles,
                                             int32_t wait_all,
                                             uint32_t timeout_ms);
uint32_t pg6_win32_wait_for_multiple_objects_ex(uint32_t count,
                                                const Pg6Handle* handles,
                                                int32_t wait_all,
                                                uint32_t timeout_ms,
                                                int32_t alertable);

void pg6_win32_initialize_condition_variable(Pg6ConditionVariable* condition_variable);
int32_t pg6_win32_sleep_condition_variable_srw(Pg6ConditionVariable* condition_variable,
                                               Pg6SrwLock* srw_lock,
                                               uint32_t timeout_ms,
                                               uint32_t flags);
int32_t pg6_win32_sleep_condition_variable_cs(Pg6ConditionVariable* condition_variable,
                                              Pg6CriticalSection* critical_section,
                                              uint32_t timeout_ms);
void pg6_win32_wake_condition_variable(Pg6ConditionVariable* condition_variable);
void pg6_win32_wake_all_condition_variable(Pg6ConditionVariable* condition_variable);

Pg6Handle pg6_win32_create_thread(void* security_attributes,
                                  uint64_t stack_size,
                                  Pg6ThreadStartRoutine start_address,
                                  void* parameter,
                                  uint32_t creation_flags,
                                  uint32_t* thread_id);
uint32_t pg6_win32_resume_thread(Pg6Handle thread);
int32_t pg6_win32_get_exit_code_thread(Pg6Handle thread, uint32_t* exit_code);
Pg6Handle pg6_win32_get_current_thread(void);
uint32_t pg6_win32_get_current_thread_id(void);
uint64_t pg6_win32_set_thread_affinity_mask(Pg6Handle thread, uint64_t affinity_mask);

Pg6TpWork* pg6_win32_create_threadpool_work(Pg6TpWorkCallback callback,
                                            void* context,
                                            void* callback_environ);
void pg6_win32_submit_threadpool_work(Pg6TpWork* work);
void pg6_win32_wait_for_threadpool_work_callbacks(Pg6TpWork* work,
                                                  int32_t cancel_pending_callbacks);
void pg6_win32_close_threadpool_work(Pg6TpWork* work);
int32_t pg6_win32_try_submit_threadpool_callback(Pg6TpSimpleCallback callback,
                                                 void* context,
                                                 void* callback_environ);

}  // extern "C"
