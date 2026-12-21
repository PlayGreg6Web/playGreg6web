#include "os/host_memory.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "os/process_memory.h"
#include "os/thread_name.h"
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
std::atomic<HostAllocPurgeFn> g_alloc_purge{nullptr};
std::atomic<HostMemoryNamedFn> g_named{nullptr};
std::atomic<HostMemoryExtraFn> g_extra{nullptr};
std::atomic<uint64_t> g_arena_lo{0}, g_arena_hi{0};
std::atomic<uint64_t> g_journal_bytes{0};
std::atomic<uint64_t> g_owner_bytes[static_cast<size_t>(HostOwner::kCount)] = {};
std::atomic<uint64_t> g_counters[static_cast<size_t>(HostCounter::kCount)] = {};

std::mutex g_mutex;  // the tracker and the compile footprint
std::mutex g_sample_mutex;  // one sample at a time (the mimalloc text buffer is shared)
// The latest non-deep sample: host_memory_sample_periodic (the executor's pump thread) reuses one younger than
// kPeriodicReuseMs instead of walking the address space again (the parity sampler takes one every second, and a walk of
// a ~20 GiB process takes hundreds of ms on the pump, or waits that long on g_sample_mutex).
constexpr uint64_t kPeriodicReuseMs = 2000;
std::mutex g_last_mutex;
HostMemorySample g_last_sample;
bool g_have_last_sample = false;
std::atomic<bool> g_burst_open{false};  // g_compile.is_open(), readable without the lock
HostMemoryPeak g_peak;
CompileFootprint g_compile;
bool g_have_burst_collect = false;
uint64_t g_last_burst_collect_ms = 0;
bool g_burst_collect_in_flight = false;
bool g_have_periodic_collect = false;
uint64_t g_last_periodic_collect_ms = 0;
bool g_periodic_collect_in_flight = false;

// The private-commit time series (#2419): one row per periodic sample, to read the memory outside mimalloc
// against the GPU memory and the shader / pipeline counts. Capped; the oldest rows are kept.
struct SeriesRow {
    uint64_t t_ms, priv, working_set, mimalloc, mimalloc_live, heaps, gpu_local, gpu_nonlocal;
    uint64_t span_committed[ProcessCommitMap::kSpanClasses];
    uint64_t counters[static_cast<size_t>(HostCounter::kCount)];
};
constexpr size_t kMaxSeriesRows = 1024;
std::vector<SeriesRow> g_series;
// Full samples (resident-page query: costs about a second at 17 GiB) when the private commit first crosses
// 6 / 9 / 12 / 15 / 18 GiB, so the classes of a run the live guard stops can be read. Opt in:
// PG6_HOST_MEMORY_DEEP=1 (the boot's default stays one deep sample at the end).
constexpr uint64_t kDeepThresholdsGiB[] = {6, 9, 12, 15, 18};
constexpr size_t kDeepThresholds = sizeof(kDeepThresholdsGiB) / sizeof(kDeepThresholdsGiB[0]);
size_t g_deep_next = 0;
std::vector<std::string> g_deep_json;
bool deep_sampling_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("PG6_HOST_MEMORY_DEEP");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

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
void set_host_alloc_purge_provider(HostAllocPurgeFn fn) { g_alloc_purge.store(fn, std::memory_order_release); }
void host_alloc_purge_enter() {
    if (const HostAllocPurgeFn fn = g_alloc_purge.load(std::memory_order_acquire)) fn(0);
}
void host_alloc_purge_leave() {
    if (const HostAllocPurgeFn fn = g_alloc_purge.load(std::memory_order_acquire)) fn(1);
}
void host_alloc_purge_reset() {
    if (const HostAllocPurgeFn fn = g_alloc_purge.load(std::memory_order_acquire)) fn(2);
}
void set_host_alloc_tags_provider(HostAllocTagsFn fn) { g_alloc_tags.store(fn, std::memory_order_release); }
void set_host_memory_named_provider(HostMemoryNamedFn fn) { g_named.store(fn, std::memory_order_relaxed); }
void set_host_memory_extra_provider(HostMemoryExtraFn fn) { g_extra.store(fn, std::memory_order_relaxed); }
void host_memory_set_counter(HostCounter counter, uint64_t value) {
    g_counters[static_cast<size_t>(counter)].store(value, std::memory_order_relaxed);
}
void host_memory_set_journal_bytes(uint64_t bytes) { g_journal_bytes.store(bytes, std::memory_order_relaxed); }
void host_memory_set_owner_bytes(HostOwner owner, uint64_t bytes) {
    const size_t idx = static_cast<size_t>(owner);
    if (idx < static_cast<size_t>(HostOwner::kCount)) {
        g_owner_bytes[idx].store(bytes, std::memory_order_relaxed);
    }
}
void host_memory_add_owner_bytes(HostOwner owner, int64_t delta) {
    const size_t idx = static_cast<size_t>(owner);
    if (idx < static_cast<size_t>(HostOwner::kCount)) {
        g_owner_bytes[idx].fetch_add(static_cast<uint64_t>(delta), std::memory_order_relaxed);
    }
}
uint64_t host_memory_owner_bytes(HostOwner owner) noexcept {
    const size_t idx = static_cast<size_t>(owner);
    if (idx >= static_cast<size_t>(HostOwner::kCount)) {
        return 0;
    }
    const uint64_t raw = g_owner_bytes[idx].load(std::memory_order_relaxed);
    return static_cast<int64_t>(raw) < 0 ? 0u : raw;
}
void host_memory_owner_snapshot(uint64_t out[static_cast<size_t>(HostOwner::kCount)]) noexcept {
    if (out == nullptr) {
        return;
    }
    for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
        const uint64_t raw = g_owner_bytes[i].load(std::memory_order_relaxed);
        out[i] = static_cast<int64_t>(raw) < 0 ? 0u : raw;
    }
}
std::string format_host_memory_nonzero_owners_json(
    const uint64_t owners[static_cast<size_t>(HostOwner::kCount)]) {
    std::string out = "{";
    if (owners != nullptr) {
        bool first = true;
        for (size_t i = 0; i < static_cast<size_t>(HostOwner::kCount); ++i) {
            const uint64_t val = static_cast<int64_t>(owners[i]) < 0 ? 0u : owners[i];
            if (val == 0) {
                continue;
            }
            if (!first) {
                out.push_back(',');
            }
            out.push_back('"');
            out.append(kHostOwnerNames[i]);
            out.append("\":");
            out.append(std::to_string(val));
            first = false;
        }
    }
    out.push_back('}');
    return out;
}
std::string host_memory_nonzero_owners_json() {
    uint64_t owners[static_cast<size_t>(HostOwner::kCount)] = {};
    host_memory_owner_snapshot(owners);
    return format_host_memory_nonzero_owners_json(owners);
}

HeapGrowthSampleDecision HeapGrowthThreadSampler::observe(uint64_t increment_bytes,
                                                          uint64_t threshold_bytes) noexcept {
    if (increment_bytes == 0) {
        return {};
    }
    if (threshold_bytes == 0 || increment_bytes >= threshold_bytes) {
        return HeapGrowthSampleDecision{true, increment_bytes, 1};
    }
    pending_bytes += increment_bytes;
    pending_calls += 1;
    if (pending_bytes >= threshold_bytes) {
        const HeapGrowthSampleDecision decision{true, pending_bytes, pending_calls};
        pending_bytes = 0;
        pending_calls = 0;
        return decision;
    }
    return {};
}

bool HeapGrowthAllocatorSkipSet::contains(uint32_t fn_id) const noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] == fn_id) {
            return true;
        }
    }
    return false;
}

bool HeapGrowthAllocatorSkipSet::add(uint32_t fn_id) noexcept {
    if (contains(fn_id) || count >= kMaxIds) {
        return false;
    }
    ids[count++] = fn_id;
    return true;
}

namespace {

std::string_view trim_ascii_ws(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::string_view extract_wasm_function_token(std::string_view text) noexcept {
    constexpr std::string_view kPrefix = "wasm-function[";
    const size_t pos = text.find(kPrefix);
    if (pos == std::string_view::npos) {
        return {};
    }
    size_t i = pos + kPrefix.size();
    const size_t digits_start = i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        ++i;
    }
    if (i == digits_start || i >= text.size() || text[i] != ']') {
        return {};
    }
    return text.substr(pos, i - pos + 1);
}

size_t parse_normalized_frames(std::string_view raw_stack, std::string_view* out, size_t max_out) noexcept {
    size_t count = 0;
    size_t pos = 0;
    while (pos < raw_stack.size() && count < max_out) {
        size_t eol = raw_stack.find('\n', pos);
        if (eol == std::string_view::npos) {
            eol = raw_stack.size();
        }
        const std::string_view name = normalize_heap_growth_frame_name(raw_stack.substr(pos, eol - pos));
        if (!name.empty()) {
            out[count++] = name;
        }
        pos = eol < raw_stack.size() ? eol + 1 : raw_stack.size();
    }
    return count;
}

}  // namespace

std::string_view normalize_heap_growth_frame_name(std::string_view raw_line) noexcept {
    std::string_view line = trim_ascii_ws(raw_line);
    if (line.empty()) {
        return {};
    }
    if (line == "Error" || (line.size() >= 6 && line.substr(0, 6) == "Error:")) {
        return {};
    }
    if (line.size() > 3 && line.substr(0, 3) == "at ") {
        line.remove_prefix(3);
        line = trim_ascii_ws(line);
        if (line.empty()) {
            return {};
        }
    }
    if (line.back() == ')') {
        int depth = 0;
        size_t open_pos = std::string_view::npos;
        for (size_t i = line.size(); i-- > 0;) {
            if (line[i] == ')') {
                ++depth;
            } else if (line[i] == '(') {
                --depth;
                if (depth == 0) {
                    open_pos = i;
                    break;
                }
            }
        }
        if (open_pos != std::string_view::npos && open_pos > 0 && line[open_pos - 1] == ' ') {
            const std::string_view before = trim_ascii_ws(line.substr(0, open_pos - 1));
            const std::string_view after = trim_ascii_ws(line.substr(open_pos + 1, line.size() - open_pos - 2));
            if (const std::string_view tok = extract_wasm_function_token(before); !tok.empty()) {
                return tok;
            }
            if (!before.empty() && before != "<anonymous>" && before != "anonymous") {
                return before;
            }
            if (const std::string_view tok = extract_wasm_function_token(after); !tok.empty()) {
                return tok;
            }
            return before;
        }
    }
    if (const std::string_view tok = extract_wasm_function_token(line); !tok.empty()) {
        return tok;
    }
    if (const size_t at_pos = line.find('@'); at_pos != std::string_view::npos && at_pos > 0) {
        const std::string_view func = trim_ascii_ws(line.substr(0, at_pos));
        if (const std::string_view tok = extract_wasm_function_token(func); !tok.empty()) {
            return tok;
        }
        return func;
    }
    return line;
}

bool parse_wasm_function_frame_id(std::string_view name, uint32_t* out_id) noexcept {
    constexpr std::string_view kPrefix = "wasm-function[";
    if (name.size() < kPrefix.size() + 2 || name.substr(0, kPrefix.size()) != kPrefix || name.back() != ']') {
        return false;
    }
    uint64_t value = 0;
    for (size_t i = kPrefix.size(); i + 1 < name.size(); ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') {
            return false;
        }
        value = value * 10u + static_cast<uint64_t>(c - '0');
        if (value > 0xFFFFFFFFull) {
            return false;
        }
    }
    if (out_id != nullptr) {
        *out_id = static_cast<uint32_t>(value);
    }
    return true;
}

bool is_heap_growth_allocator_frame(std::string_view name,
                                    const HeapGrowthAllocatorSkipSet* skip_set) noexcept {
    static constexpr std::string_view kSkip[] = {
        "sbrk", "callstack", "stackTrace", "jsStackTrace", "alloc", "memalign",
        "operator new", "operator_new", "_Znw", "_Zna", "Error", "__wrap", "growth"};
    for (const std::string_view skip : kSkip) {
        if (name.find(skip) != std::string_view::npos) {
            return true;
        }
    }
    if (skip_set != nullptr) {
        uint32_t fn_id = 0;
        if (parse_wasm_function_frame_id(name, &fn_id) && skip_set->contains(fn_id)) {
            return true;
        }
    }
    return false;
}

size_t record_allocator_skip_ids_from_pair(std::string_view stack_a,
                                           std::string_view stack_b,
                                           HeapGrowthAllocatorSkipSet* skip_set) noexcept {
    if (skip_set == nullptr) {
        return 0;
    }
    constexpr size_t kMaxCalFrames = 32;
    std::string_view frames_a[kMaxCalFrames];
    std::string_view frames_b[kMaxCalFrames];
    const size_t count_a = parse_normalized_frames(stack_a, frames_a, kMaxCalFrames);
    const size_t count_b = parse_normalized_frames(stack_b, frames_b, kMaxCalFrames);
    size_t lcp = 0;
    while (lcp < count_a && lcp < count_b && frames_a[lcp] == frames_b[lcp]) {
        ++lcp;
    }
    // Require a true divergence between the two distinct probe anchors so truncated/identical stacks
    // never poison the skip set with caller frames.
    if (lcp == 0 || lcp >= count_a || lcp >= count_b) {
        return 0;
    }
    size_t added = 0;
    for (size_t i = 0; i < lcp; ++i) {
        uint32_t fn_id = 0;
        if (parse_wasm_function_frame_id(frames_a[i], &fn_id) && skip_set->add(fn_id)) {
            ++added;
        }
    }
    return added;
}

HeapGrowthCallerKey extract_heap_growth_caller_key(std::string_view raw_stack,
                                                   const HeapGrowthAllocatorSkipSet* skip_set,
                                                   char* out,
                                                   size_t cap,
                                                   int key_frames,
                                                   int max_frames) noexcept {
    HeapGrowthCallerKey result;
    if (out == nullptr || cap == 0) {
        return result;
    }
    if (key_frames < 1) {
        key_frames = 1;
    }
    if (max_frames < key_frames) {
        max_frames = key_frames;
    }
    size_t used = 0;
    size_t key_len = 0;
    int kept = 0;
    int skipped = 0;
    size_t pos = 0;
    while (pos < raw_stack.size() && kept < max_frames) {
        size_t eol = raw_stack.find('\n', pos);
        if (eol == std::string_view::npos) {
            eol = raw_stack.size();
        }
        const std::string_view name = normalize_heap_growth_frame_name(raw_stack.substr(pos, eol - pos));
        pos = eol < raw_stack.size() ? eol + 1 : raw_stack.size();
        if (name.empty()) {
            continue;
        }
        if (kept == 0 && is_heap_growth_allocator_frame(name, skip_set)) {
            ++skipped;
            continue;
        }
        if (kept == key_frames) {
            key_len = used;
        }
        if (kept != 0 && used + 3 < cap) {
            std::memcpy(out + used, " < ", 3);
            used += 3;
        }
        for (size_t i = 0; i < name.size() && used + 1 < cap; ++i) {
            const char c = name[i];
            out[used++] = (c >= 0x20 && c < 0x7f && c != '"' && c != '\\') ? c : '?';
        }
        ++kept;
    }
    if (kept == 0 && skipped > 0) {
        static constexpr std::string_view kFallback = "(allocator)";
        const size_t n = std::min(kFallback.size(), cap - 1);
        std::memcpy(out, kFallback.data(), n);
        used = n;
    }
    out[used] = '\0';
    if (kept <= key_frames) {
        key_len = used;
    }
    uint64_t hash = 1469598103934665603ull;
    for (size_t i = 0; i < key_len; ++i) {
        hash = (hash ^ static_cast<uint8_t>(out[i])) * 1099511628211ull;
    }
    result.frames_len = used;
    result.key_len = key_len;
    result.hash = hash;
    result.kept_frames = kept;
    result.skipped_frames = skipped;
    return result;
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

std::string host_threads_json(uint64_t boot_elapsed_ms) {
#if defined(_WIN64)
    using QueryThread = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    using QuerySystem = LONG(NTAPI*)(ULONG, PVOID, ULONG, PULONG);
    const HMODULE ntdll = GetModuleHandleW(L"ntdll");
    const auto query = reinterpret_cast<QueryThread>(
        reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQueryInformationThread")));
    const auto query_system = reinterpret_cast<QuerySystem>(
        reinterpret_cast<void*>(GetProcAddress(ntdll, "NtQuerySystemInformation")));
    if (query == nullptr) return "[]";
    using GetThreadDescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const GetThreadDescFn get_thread_desc = reinterpret_cast<GetThreadDescFn>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32"), "GetThreadDescription")));

    // SYSTEM_THREAD_INFORMATION (x64, 80 bytes) of this process, keyed by thread id: scheduling state + wait reason.
    struct SysThread {
        LONGLONG kernel_time, user_time, create_time;
        ULONG wait_time, pad0;
        PVOID start_address;
        PVOID unique_process, unique_thread;
        LONG priority, base_priority;
        ULONG context_switches, thread_state, wait_reason, pad1;
    };
    static_assert(sizeof(SysThread) == 80, "SYSTEM_THREAD_INFORMATION on x64");
    constexpr size_t kProcessHeader = 0x100;  // SYSTEM_PROCESS_INFORMATION before Threads[]
    const DWORD pid = GetCurrentProcessId();
    std::unordered_map<DWORD, SysThread> system_threads;
    if (query_system != nullptr) {
        std::vector<uint8_t> buf(1u << 20);
        ULONG need = 0;
        LONG status = -1;
        for (int attempt = 0; attempt < 4; ++attempt) {
            status = query_system(5 /* SystemProcessInformation */, buf.data(), static_cast<ULONG>(buf.size()), &need);
            if (status >= 0 || need == 0) break;
            buf.resize(static_cast<size_t>(need) + (256u << 10));
        }
        if (status >= 0) {
            for (size_t off = 0; off + kProcessHeader <= buf.size();) {
                const uint8_t* proc = buf.data() + off;
                ULONG next = 0, count = 0;
                PVOID proc_pid = nullptr;
                std::memcpy(&next, proc, sizeof(next));
                std::memcpy(&count, proc + 4, sizeof(count));
                std::memcpy(&proc_pid, proc + 0x50, sizeof(proc_pid));
                if (reinterpret_cast<uintptr_t>(proc_pid) == pid &&
                    off + kProcessHeader + static_cast<size_t>(count) * sizeof(SysThread) <= buf.size()) {
                    for (ULONG i = 0; i < count; ++i) {
                        SysThread t{};
                        std::memcpy(&t, proc + kProcessHeader + i * sizeof(SysThread), sizeof(t));
                        system_threads[static_cast<DWORD>(reinterpret_cast<uintptr_t>(t.unique_thread))] = t;
                    }
                    break;
                }
                if (next == 0) break;
                off += next;
            }
        }
    }

    FILETIME now_ft{};
    GetSystemTimeAsFileTime(&now_ft);
    const uint64_t now_100ns = (static_cast<uint64_t>(now_ft.dwHighDateTime) << 32) | now_ft.dwLowDateTime;
    const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) return "[]";
    constexpr ULONG kThreadQuerySetWin32StartAddress = 9;
    constexpr size_t kMaxHostThreads = 256;
    struct ThreadBasic {  // THREAD_BASIC_INFORMATION
        LONG exit_status;
        PVOID teb;
        PVOID pid, tid;
        ULONG_PTR affinity;
        LONG priority, base_priority;
    };
    const auto ascii_name = [](const wchar_t* w, char* out, size_t cap) {
        size_t n = 0;
        for (const wchar_t* p = w; *p != L'\0' && n + 1 < cap; ++p) {
            const unsigned int ch = static_cast<unsigned int>(*p);
            out[n++] = (ch >= 0x20u && ch < 0x7Fu && ch != '"' && ch != '\\') ? static_cast<char>(ch) : '?';
        }
        out[n] = '\0';
    };
    std::string o = "[";
    size_t emitted = 0;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    for (BOOL ok = Thread32First(snap, &te); ok && emitted < kMaxHostThreads; ok = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID != pid) continue;
        HANDLE th = OpenThread(THREAD_QUERY_INFORMATION, FALSE, te.th32ThreadID);
        if (th == nullptr) th = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
        if (th == nullptr) continue;

        char name[64] = {};
        if (get_thread_desc != nullptr) {
            PWSTR wdesc = nullptr;
            if (SUCCEEDED(get_thread_desc(th, &wdesc)) && wdesc != nullptr) {
                ascii_name(wdesc, name, sizeof(name));
                LocalFree(wdesc);
            }
        }
        char module[64] = {};
        PVOID start_addr = nullptr;
        HMODULE start_mod = nullptr;
        if (query(th, kThreadQuerySetWin32StartAddress, &start_addr, sizeof(start_addr), nullptr) >= 0 &&
            start_addr != nullptr &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCWSTR>(start_addr), &start_mod) &&
            start_mod != nullptr) {
            wchar_t path[512] = {};
            const DWORD len = GetModuleFileNameW(start_mod, path, 511);
            const wchar_t* base_name = path;
            for (const wchar_t* p = path; p < path + len && *p != L'\0'; ++p) {
                if (*p == L'\\' || *p == L'/') base_name = p + 1;
            }
            ascii_name(base_name, module, sizeof(module));
        }
        ThreadBasic tbi{};
        const bool have_basic = query(th, 0, &tbi, sizeof(tbi), nullptr) >= 0;
        FILETIME created{}, exited{}, kernel{}, user{};
        double created_ms = 0.0;
        if (GetThreadTimes(th, &created, &exited, &kernel, &user)) {
            const uint64_t created_100ns = (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
            const double age_ms = now_100ns > created_100ns ? static_cast<double>(now_100ns - created_100ns) / 1e4 : 0.0;
            created_ms = static_cast<double>(boot_elapsed_ms) > age_ms ? static_cast<double>(boot_elapsed_ms) - age_ms : 0.0;
        }
        const double cpu_ms = static_cast<double>(thread_cpu_ns_from_probe(reinterpret_cast<uintptr_t>(th))) / 1e6;
        PROCESSOR_NUMBER ideal{};
        const bool have_ideal = GetThreadIdealProcessorEx(th, &ideal) != 0;

        const char* state = "unknown";
        const char* reason = nullptr;
        char reason_buf[16] = {};
        const auto sys = system_threads.find(te.th32ThreadID);
        if (sys != system_threads.end()) {
            switch (sys->second.thread_state) {
                case 2: case 3: state = "running"; break;
                case 1: case 7: state = "ready"; break;
                case 5: state = "waiting"; break;
                case 4: state = "terminated"; break;
                default: state = "other"; break;
            }
            if (sys->second.thread_state == 5) {
                switch (sys->second.wait_reason) {
                    case 4: case 11: reason = "sleep"; break;
                    case 6: case 13: reason = "object"; break;
                    case 15: reason = "queue"; break;
                    case 5: case 12: reason = "suspended"; break;
                    default:
                        std::snprintf(reason_buf, sizeof(reason_buf), "wait_%lu",
                                      static_cast<unsigned long>(sys->second.wait_reason));
                        reason = reason_buf;
                }
            }
        }
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "%s\n    {\"tid\": %lu, \"name\": \"%s\", \"module\": \"%s\", \"created_ms\": %.1f, "
                      "\"affinity\": \"0x%llx\", \"ideal_processor\": %s, \"priority\": %d, \"cpu_ms\": %.1f, "
                      "\"state\": \"%s\", \"wait_reason\": %s%s%s}",
                      emitted == 0 ? "" : ",", static_cast<unsigned long>(te.th32ThreadID), name, module, created_ms,
                      have_basic ? static_cast<unsigned long long>(tbi.affinity) : 0ull,
                      have_ideal ? std::to_string(static_cast<unsigned>(ideal.Number)).c_str() : "null",
                      GetThreadPriority(th), cpu_ms, state, reason != nullptr ? "\"" : "",
                      reason != nullptr ? reason : "null", reason != nullptr ? "\"" : "");
        o += buf;
        ++emitted;
        CloseHandle(th);
    }
    CloseHandle(snap);
    o += emitted == 0 ? "]" : "\n  ]";
    return o;
#else
    (void)boot_elapsed_ms;
    return "[]";
#endif
}

HostMemorySample host_memory_sample(bool deep) {
    std::lock_guard<std::mutex> sample_lock(g_sample_mutex);
    const auto cost_t0 = std::chrono::steady_clock::now();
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
            s.map = m;
        }
    }
    process_heaps(&s.heaps);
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
    for (size_t i = 0; i < static_cast<size_t>(HostCounter::kCount); ++i) {
        s.counters[i] = g_counters[i].load(std::memory_order_relaxed);
    }
    s.cost_us = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                          std::chrono::steady_clock::now() - cost_t0)
                                          .count());
    if (!deep) {
        std::lock_guard<std::mutex> lock(g_last_mutex);
        g_last_sample = s;
        g_have_last_sample = true;
    }
    return s;
}

void host_memory_sample_periodic() {
    HostMemorySample s;
    bool reused = false;
    {
        std::lock_guard<std::mutex> lock(g_last_mutex);
        if (g_have_last_sample && now_ms() - g_last_sample.t_ms < kPeriodicReuseMs) {
            s = g_last_sample;
            reused = true;
        }
    }
    if (!reused) s = host_memory_sample(false);
    bool should_collect = false;
    bool take_deep = false;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_peak.note(s);
        if (g_series.size() < kMaxSeriesRows) {
            SeriesRow row{};
            row.t_ms = s.t_ms;
            row.priv = s.private_bytes;
            row.working_set = s.working_set;
            row.mimalloc = s.mi.valid ? s.mi.committed : 0;
            row.mimalloc_live = s.mi.valid ? s.mi.live_estimate : 0;
            row.heaps = s.heaps.committed;
            row.gpu_local = s.gpu_local_usage;
            row.gpu_nonlocal = s.gpu_nonlocal_usage;
            for (int i = 0; i < ProcessCommitMap::kSpanClasses; ++i) {
                row.span_committed[i] = s.map.span_class[i].committed;
            }
            for (size_t i = 0; i < static_cast<size_t>(HostCounter::kCount); ++i) row.counters[i] = s.counters[i];
            g_series.push_back(row);
        }
        if (deep_sampling_enabled() && g_deep_next < kDeepThresholds &&
            s.private_bytes >= (kDeepThresholdsGiB[g_deep_next] << 30)) {
            while (g_deep_next < kDeepThresholds && s.private_bytes >= (kDeepThresholdsGiB[g_deep_next] << 30)) {
                ++g_deep_next;
            }
            take_deep = true;
        }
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
    if (take_deep) {
        const HostMemorySample deep = host_memory_sample(true);
        const std::string json = host_memory_sample_json(deep);
        std::lock_guard<std::mutex> lock(g_mutex);
        g_deep_json.push_back(json);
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
    if (json.size() > 1 && json.back() == '}' && !g_series.empty()) {
        std::string series =
            ", \"series\": {\"columns\": [\"t_ms\", \"private\", \"working_set\", \"mimalloc\", \"mimalloc_live\", \"heaps\", "
            "\"gpu_local\", \"gpu_nonlocal\"";
        for (int i = 0; i < ProcessCommitMap::kSpanClasses; ++i) {
            series += std::string(", \"span_") + span_class_name(i) + "\"";
        }
        for (size_t i = 0; i < static_cast<size_t>(HostCounter::kCount); ++i) {
            series += std::string(", \"") + kHostCounterNames[i] + "\"";
        }
        series += "], \"rows\": [";
        for (size_t r = 0; r < g_series.size(); ++r) {
            const SeriesRow& row = g_series[r];
            series += std::string(r ? ", [" : "[") + std::to_string(row.t_ms) + ", " + std::to_string(row.priv) + ", " +
                      std::to_string(row.working_set) + ", " + std::to_string(row.mimalloc) + ", " +
                      std::to_string(row.mimalloc_live) + ", " +
                      std::to_string(row.heaps) + ", " + std::to_string(row.gpu_local) + ", " +
                      std::to_string(row.gpu_nonlocal);
            for (int i = 0; i < ProcessCommitMap::kSpanClasses; ++i) {
                series += ", " + std::to_string(row.span_committed[i]);
            }
            for (size_t i = 0; i < static_cast<size_t>(HostCounter::kCount); ++i) {
                series += ", " + std::to_string(row.counters[i]);
            }
            series += "]";
        }
        series += "]}";
        if (!g_deep_json.empty()) {
            series += ", \"deep\": [";
            for (size_t i = 0; i < g_deep_json.size(); ++i) series += (i ? ", " : "") + g_deep_json[i];
            series += "]";
        }
        json.pop_back();
        json += series + "}";
    }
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
