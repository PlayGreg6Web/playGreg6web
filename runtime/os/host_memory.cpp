#include "os/host_memory.h"

#include <atomic>
#include <chrono>
#include <mutex>

#include "os/process_memory.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace playgta6::os {

namespace {

std::atomic<HostAllocStatsFn> g_alloc_stats{nullptr};
std::atomic<HostMemoryNamedFn> g_named{nullptr};
std::atomic<uint64_t> g_arena_lo{0}, g_arena_hi{0};
std::atomic<uint64_t> g_journal_bytes{0};

std::mutex g_mutex;  // the tracker and the compile footprint
std::mutex g_sample_mutex;  // one sample at a time (the mimalloc text buffer is shared)
std::atomic<bool> g_burst_open{false};  // g_compile.is_open(), readable without the lock
HostMemoryPeak g_peak;
CompileFootprint g_compile;

uint64_t now_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace

void set_host_alloc_stats_provider(HostAllocStatsFn fn) { g_alloc_stats.store(fn, std::memory_order_relaxed); }
void set_host_memory_named_provider(HostMemoryNamedFn fn) { g_named.store(fn, std::memory_order_relaxed); }
void host_memory_set_journal_bytes(uint64_t bytes) { g_journal_bytes.store(bytes, std::memory_order_relaxed); }
void set_host_memory_arena_range(uint64_t lo, uint64_t hi) {
    g_arena_lo.store(lo, std::memory_order_relaxed);
    g_arena_hi.store(hi, std::memory_order_relaxed);
}

bool thread_stack_summary(ThreadStackSummary* out) {
#if defined(_WIN64)
    using QueryThread = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    static const QueryThread query = reinterpret_cast<QueryThread>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread")));
    if (query == nullptr) return false;
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return false;
    // THREAD_BASIC_INFORMATION: ExitStatus, TebBaseAddress, ClientId, AffinityMask, Priority, BasePriority.
    struct ThreadBasic {
        LONG exit_status;
        PVOID teb;
        PVOID pid, tid;
        ULONG_PTR affinity;
        LONG priority, base_priority;
    };
    constexpr uintptr_t kStackBase = 0x08, kStackLimit = 0x10, kDeallocationStack = 0x1478;  // x64 TEB
    const DWORD pid = GetCurrentProcessId();
    ThreadStackSummary s;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid) continue;
        ++s.threads;
        const HANDLE th = OpenThread(THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
        if (th == nullptr) continue;
        ThreadBasic tbi{};
        uint64_t base = 0, limit = 0, dealloc = 0;
        SIZE_T got = 0;
        if (query(th, 0, &tbi, sizeof(tbi), nullptr) >= 0 && tbi.teb != nullptr) {
            const auto teb = reinterpret_cast<uintptr_t>(tbi.teb);
            const HANDLE self = GetCurrentProcess();
            if (ReadProcessMemory(self, reinterpret_cast<void*>(teb + kStackBase), &base, 8, &got) &&
                ReadProcessMemory(self, reinterpret_cast<void*>(teb + kStackLimit), &limit, 8, &got) &&
                ReadProcessMemory(self, reinterpret_cast<void*>(teb + kDeallocationStack), &dealloc, 8, &got) &&
                base > dealloc && base >= limit) {
                const uint64_t reserve = base - dealloc;
                uint64_t commit = base - limit + 4096;  // the guard page below the limit is committed too
                if (commit > reserve) commit = reserve;
                s.reserved += reserve;
                s.committed += commit;
                if (reserve > s.largest_reserved) s.largest_reserved = reserve;
            }
        }
        CloseHandle(th);
    }
    CloseHandle(snap);
    s.valid = true;
    *out = s;
    return true;
#else
    (void)out;
    return false;
#endif
}

HostMemorySample host_memory_sample(bool deep) {
    std::lock_guard<std::mutex> sample_lock(g_sample_mutex);
    HostMemorySample s;
    s.t_ms = now_ms();
    process_memory_bytes(&s.private_bytes, &s.working_set, &s.peak_private);
    const uint64_t lo = g_arena_lo.load(std::memory_order_relaxed), hi = g_arena_hi.load(std::memory_order_relaxed);
    if (hi > lo) {
        ProcessCommitMap m;
        if (process_commit_map(lo, hi, &m, deep)) {
            s.have_commit_map = true;
            s.arena_private = m.arena_private;
            s.arena_mapped = m.arena_mapped;
            s.other_private = m.other_private;
            s.other_mapped = m.other_mapped;
            s.image = m.image;
            s.other_private_resident = m.other_private_resident;
        }
    }
    if (const HostAllocStatsFn fn = g_alloc_stats.load(std::memory_order_relaxed)) fn(&s.mi, deep);
    thread_stack_summary(&s.stacks);
    GpuMemoryUsage g;
    if (gpu_memory_usage(&g)) {
        s.have_gpu = true;
        s.gpu_local_usage = g.local_usage;
        s.gpu_local_budget = g.local_budget;
        s.gpu_nonlocal_usage = g.nonlocal_usage;
        s.gpu_nonlocal_budget = g.nonlocal_budget;
    }
    s.journal_bytes = g_journal_bytes.load(std::memory_order_relaxed);
    if (const HostMemoryNamedFn fn = g_named.load(std::memory_order_relaxed)) {
        const HostMemoryNamed n = fn();
        s.shadow_resident = n.shadow_resident;
        s.shader_pack_index = n.shader_pack_index;
        s.stage_reflection = n.stage_reflection;
    }
    return s;
}

void host_memory_sample_periodic() {
    const HostMemorySample s = host_memory_sample(false);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_peak.note(s);
}

void host_memory_compile_observe(uint64_t active) {
    if (active == 0 && !g_burst_open.load(std::memory_order_relaxed)) return;
    uint64_t priv = 0, ws = 0;
    if (!process_memory_bytes(&priv, &ws, nullptr)) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_compile.observe(active, priv, now_ms());
    g_burst_open.store(g_compile.is_open(), std::memory_order_relaxed);
}

std::string host_memory_report_json_now() {
    const HostMemorySample end = host_memory_sample(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_peak.note(end);
    return host_memory_report_json(g_peak, end, g_compile);
}

}  // namespace playgta6::os
