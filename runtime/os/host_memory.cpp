#include "os/host_memory.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <string_view>

#include "os/process_memory.h"
#include "os/win32_sync.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace playgta6::os {

namespace {

std::atomic<HostAllocStatsFn> g_alloc_stats{nullptr};
std::atomic<HostAllocCollectFn> g_alloc_collect{nullptr};
std::atomic<HostAllocTagsFn> g_alloc_tags{nullptr};
std::atomic<HostMemoryNamedFn> g_named{nullptr};
std::atomic<HostMemoryExtraFn> g_extra{nullptr};
std::atomic<uint64_t> g_arena_lo{0}, g_arena_hi{0};
std::atomic<uint64_t> g_journal_bytes{0};
std::atomic<uint64_t> g_owner_bytes[static_cast<size_t>(HostOwner::kCount)] = {};

std::mutex g_mutex;  // the tracker and the compile footprint
std::mutex g_sample_mutex;  // one sample at a time (the mimalloc text buffer is shared)
std::atomic<bool> g_burst_open{false};  // g_compile.is_open(), readable without the lock
HostMemoryPeak g_peak;
CompileFootprint g_compile;
bool g_have_burst_collect = false;
uint64_t g_last_burst_collect_ms = 0;
bool g_burst_collect_in_flight = false;
bool g_have_periodic_collect = false;
uint64_t g_last_periodic_collect_ms = 0;
bool g_periodic_collect_in_flight = false;

uint64_t now_ms() {
    static const auto t0 = std::chrono::steady_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace

void set_host_alloc_stats_provider(HostAllocStatsFn fn) { g_alloc_stats.store(fn, std::memory_order_release); }
void set_host_alloc_collect_provider(HostAllocCollectFn fn) { g_alloc_collect.store(fn, std::memory_order_release); }
bool host_alloc_collect(bool force) {
    const HostAllocCollectFn fn = g_alloc_collect.load(std::memory_order_acquire);
    if (fn == nullptr) return false;
    fn(force);
    return true;
}
void set_host_alloc_tags_provider(HostAllocTagsFn fn) { g_alloc_tags.store(fn, std::memory_order_release); }
void set_host_memory_named_provider(HostMemoryNamedFn fn) { g_named.store(fn, std::memory_order_relaxed); }
void set_host_memory_extra_provider(HostMemoryExtraFn fn) { g_extra.store(fn, std::memory_order_relaxed); }
void host_memory_set_journal_bytes(uint64_t bytes) { g_journal_bytes.store(bytes, std::memory_order_relaxed); }
void host_memory_set_owner_bytes(HostOwner owner, uint64_t bytes) {
    g_owner_bytes[static_cast<size_t>(owner)].store(bytes, std::memory_order_relaxed);
}
void host_memory_add_owner_bytes(HostOwner owner, int64_t delta) {
    g_owner_bytes[static_cast<size_t>(owner)].fetch_add(static_cast<uint64_t>(delta), std::memory_order_relaxed);
}
void set_host_memory_arena_range(uint64_t lo, uint64_t hi) {
    g_arena_lo.store(lo, std::memory_order_relaxed);
    g_arena_hi.store(hi, std::memory_order_relaxed);
}

bool thread_stack_summary(ThreadStackSummary* out) {
#if defined(_WIN64)
    if (out == nullptr) return false;
    using QueryThread = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    static const QueryThread query = reinterpret_cast<QueryThread>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll"), "NtQueryInformationThread")));
    if (query == nullptr) return false;
    using GetThreadDescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const GetThreadDescFn get_thread_desc = reinterpret_cast<GetThreadDescFn>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32"), "GetThreadDescription")));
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
    constexpr ULONG kThreadQuerySetWin32StartAddress = 9;
    constexpr uint32_t kModuleTableCap = 32;
    const DWORD pid = GetCurrentProcessId();
    const HANDLE self = GetCurrentProcess();
    const HMODULE main_exe_mod = GetModuleHandleW(nullptr);
    ThreadStackSummary s;
    ThreadModuleCount modules[kModuleTableCap] = {};
    uint32_t module_count = 0;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid) continue;
        ++s.threads;
        HANDLE th = OpenThread(THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
        if (th == nullptr) {
            th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
        }
        if (th == nullptr) continue;
        ThreadBasic tbi{};
        uint64_t base = 0, limit = 0, dealloc = 0;
        SIZE_T got = 0;
        if (query(th, 0, &tbi, sizeof(tbi), nullptr) >= 0 && tbi.teb != nullptr) {
            const auto teb = reinterpret_cast<uintptr_t>(tbi.teb);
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
        char desc_buf[64] = {};
        if (get_thread_desc != nullptr) {
            PWSTR wdesc = nullptr;
            if (SUCCEEDED(get_thread_desc(th, &wdesc)) && wdesc != nullptr) {
                size_t di = 0;
                for (const wchar_t* p = wdesc; *p != L'\0' && di + 1 < sizeof(desc_buf); ++p) {
                    const unsigned int ch = static_cast<unsigned int>(*p);
                    desc_buf[di++] = (ch >= 0x20u && ch < 0x7Fu) ? static_cast<char>(ch) : '?';
                }
                desc_buf[di] = '\0';
                LocalFree(wdesc);
            }
        }
        PVOID start_addr = nullptr;
        HMODULE start_mod = nullptr;
        char mod_name[sizeof(ThreadModuleCount::name)] = {};
        if (query(th, kThreadQuerySetWin32StartAddress, &start_addr, sizeof(start_addr), nullptr) >= 0 &&
            start_addr != nullptr &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(start_addr), &start_mod) &&
            start_mod != nullptr) {
            wchar_t path_buf[512] = {};
            const DWORD path_len = GetModuleFileNameW(start_mod, path_buf, 511);
            if (path_len > 0) {
                path_buf[path_len < 512 ? path_len : 511] = L'\0';
                const wchar_t* base_name = path_buf;
                for (const wchar_t* p = path_buf; *p != L'\0'; ++p) {
                    if (*p == L'\\' || *p == L'/') base_name = p + 1;
                }
                size_t mi = 0;
                for (const wchar_t* p = base_name; *p != L'\0' && mi + 1 < sizeof(mod_name); ++p) {
                    const unsigned int ch = static_cast<unsigned int>(*p);
                    const char ascii = (ch >= 0x20u && ch < 0x7Fu) ? static_cast<char>(ch) : '?';
                    mod_name[mi++] = detail::ascii_tolower(ascii);
                }
                mod_name[mi] = '\0';
            }
            record_thread_module(modules, module_count, kModuleTableCap, mod_name);
            const bool is_exe_or_crt = (start_mod == main_exe_mod) ||
                                       is_crt_thread_trampoline_module(mod_name) ||
                                       is_pg6_thread_name(desc_buf);
            if (is_exe_or_crt) {
                ++s.exe_threads;
                if (is_native_only_thread_name(desc_buf)) {
                    ++s.native_only_threads;
                }
            } else {
                ++s.external_dll_threads;
            }
        } else if (is_pg6_thread_name(desc_buf)) {
            ++s.exe_threads;
            if (is_native_only_thread_name(desc_buf)) {
                ++s.native_only_threads;
            }
        }
        CloseHandle(th);
    }
    CloseHandle(snap);
    finalize_top_thread_modules(modules, module_count, s);
    const uint32_t spawned_guest = win32::live_guest_thread_count();
    const bool in_guest_boot =
        g_arena_hi.load(std::memory_order_relaxed) > g_arena_lo.load(std::memory_order_relaxed);
    s.guest_threads = (in_guest_boot ? 1u : 0u) + spawned_guest;
    s.wasm_equivalent_threads = compute_wasm_equivalent_threads(
        s.threads, s.exe_threads, s.native_only_threads, s.guest_threads);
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
    for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
        s.owners[i] = g_owner_bytes[i].load(std::memory_order_relaxed);
    }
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
    bool should_collect = false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_peak.note(s);
        if (!g_periodic_collect_in_flight &&
            g_alloc_collect.load(std::memory_order_acquire) != nullptr &&
            should_collect_on_periodic_pressure(s.private_bytes,
                                                s.t_ms,
                                                g_last_periodic_collect_ms,
                                                g_have_periodic_collect)) {
            g_periodic_collect_in_flight = true;
            should_collect = true;
        }
    }
    if (should_collect) {
        const bool ran = host_alloc_collect(true);
        const uint64_t done_ms = now_ms();
        std::lock_guard<std::mutex> lock(g_mutex);
        g_periodic_collect_in_flight = false;
        if (ran) {
            g_have_periodic_collect = true;
            g_last_periodic_collect_ms = done_ms;
        }
    }
}

void host_memory_compile_observe(uint64_t active) {
    if (active == 0 && !g_burst_open.load(std::memory_order_relaxed)) return;
    uint64_t priv = 0, ws = 0;
    const bool have_priv = process_memory_bytes(&priv, &ws, nullptr);
    bool should_collect = false;
    uint64_t closed_burst_id = 0;
    uint64_t pre_collect_priv = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        const uint64_t t_ms = now_ms();
        const uint64_t prev_bursts = g_compile.bursts();
        g_compile.observe(active, priv, t_ms);
        g_burst_open.store(g_compile.is_open(), std::memory_order_relaxed);
        if (g_compile.bursts() > prev_bursts &&
            !g_burst_collect_in_flight &&
            g_alloc_collect.load(std::memory_order_acquire) != nullptr &&
            should_collect_after_compile_burst(g_compile.last_burst_max_active(),
                                               g_compile.last_retained_delta(),
                                               t_ms,
                                               g_last_burst_collect_ms,
                                               g_have_burst_collect)) {
            g_burst_collect_in_flight = true;
            should_collect = true;
            closed_burst_id = g_compile.bursts();
            pre_collect_priv = priv;
        }
    }
    if (should_collect) {
        const bool ran = host_alloc_collect(true);
        uint64_t post_priv = 0, post_ws = 0;
        const bool have_post_priv = ran && have_priv && process_memory_bytes(&post_priv, &post_ws, nullptr);
        const uint64_t done_ms = now_ms();
        std::lock_guard<std::mutex> lock(g_mutex);
        g_burst_collect_in_flight = false;
        if (ran) {
            g_have_burst_collect = true;
            g_last_burst_collect_ms = done_ms;
            g_compile.note_collect(closed_burst_id, have_post_priv, pre_collect_priv, post_priv);
        }
    }
}

std::string host_memory_report_json_now() {
    const HostMemorySample end = host_memory_sample(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    g_peak.note(end);
    std::string json = host_memory_report_json(g_peak, end, g_compile);
    if (const HostAllocTagsFn fn = g_alloc_tags.load(std::memory_order_acquire)) {
        const std::string tags = fn(end.mi.valid ? end.mi.committed : 0);
        if (!tags.empty() && json.size() > 1 && json.back() == '}') {
            json.pop_back();
            json += ", \"mimalloc_tags\": " + tags + "}";
        }
    }
    if (const HostMemoryExtraFn fn = g_extra.load(std::memory_order_relaxed)) {
        const std::string extra = fn();
        if (!extra.empty() && json.size() > 1 && json.back() == '}') {
            json.pop_back();
            json += ", " + extra + "}";
        }
    }
    return json;
}

}  // namespace playgta6::os
