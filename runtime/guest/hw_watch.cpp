#include "guest/hw_watch.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <thread>
#include <memory>
#include <unordered_map>
#include <unordered_set>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#endif

namespace playgta6::guest {

namespace {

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

}  // namespace

bool parse_hw_watch_spec(std::string_view text, HwWatchSpec* out, std::string* error) {
    auto fail = [error](const char* why) {
        if (error != nullptr) {
            *error = why;
        }
        return false;
    };
    HwWatchSpec s;
    const size_t eq = text.find('=');
    if (eq != std::string_view::npos) {
        s.name = std::string(text.substr(0, eq));
        if (s.name.empty()) {
            return fail("empty name");
        }
        text.remove_prefix(eq + 1);
    }
    const size_t colon = text.find(':');
    if (colon != std::string_view::npos) {
        const std::string_view len = text.substr(colon + 1);
        if (len == "1" || len == "2" || len == "4" || len == "8") {
            s.len = static_cast<uint8_t>(len[0] - '0');
        } else {
            return fail("length must be 1, 2, 4 or 8");
        }
        text = text.substr(0, colon);
    }
    while (!text.empty() || s.chain.empty()) {
        const size_t comma = text.find(',');
        uint64_t v = 0;
        if (!parse_hex(text.substr(0, comma), &v)) {
            return fail("bad hex address or offset");
        }
        s.chain.push_back(v);
        if (s.chain.size() > 8) {
            return fail("at most 8 chain entries");
        }
        if (comma == std::string_view::npos) {
            break;
        }
        text.remove_prefix(comma + 1);
        if (text.empty()) {
            return fail("trailing comma");
        }
    }
    if (s.chain.empty() || s.chain[0] == 0) {
        return fail("zero address");
    }
    *out = std::move(s);
    return true;
}

uint64_t resolve_hw_watch(const HwWatchSpec& spec, const std::function<bool(uint64_t, void*, size_t)>& read) {
    if (spec.chain.empty()) {
        return 0;
    }
    uint64_t a = spec.chain[0];
    for (size_t i = 1; i < spec.chain.size(); ++i) {
        uint64_t p = 0;
        if (!read(a, &p, sizeof(p)) || p == 0) {
            return 0;
        }
        a = p + spec.chain[i];
    }
    const uint64_t len = spec.len == 0 ? 1 : spec.len;
    return a & ~(len - 1);
}

uint64_t hw_watch_dr7(uint64_t dr7, unsigned slot, uint8_t len) {
    if (slot >= kHwWatchSlots) {
        return dr7;
    }
    // LEN encoding: 00 = 1, 01 = 2, 11 = 4, 10 = 8 bytes; RW 01 = data writes only.
    const uint64_t len_bits = len == 2 ? 1 : len == 4 ? 3 : len == 8 ? 2 : 0;
    const unsigned field = 16 + 4 * slot;
    dr7 &= ~(uint64_t{0xF} << field);
    dr7 |= (uint64_t{1} | (len_bits << 2)) << field;
    dr7 |= uint64_t{1} << (2 * slot);  // L<slot>
    return dr7;
}

#if defined(_WIN32)

namespace {

struct Hit {
    std::atomic<uint64_t> seq{0};  // ring index + 1 once filled
    uint64_t t_ns = 0;
    uint32_t tid = 0;
    uint32_t dr6 = 0;
    uint64_t rip = 0;
    uint64_t gen = 0;
    std::array<uint64_t, kHwWatchSlots> addr{};
    uint8_t bytes[16] = {};
};

constexpr size_t kRing = 1u << 16;
constexpr size_t kHelpers = 8;
constexpr unsigned kStartRetries = 40;  // scans (25 ms apart) a thread may stay unstarted before it is armed regardless

struct ArmJob;
struct Helper {
    std::thread thread;
    HANDLE wake = nullptr;  // auto-reset: a job was handed over (or the watch stops)
    std::atomic<ArmJob*> job{nullptr};
    std::atomic<bool> busy{false};
};

struct State {
    std::vector<HwWatchSpec> specs;
    std::function<bool(uint64_t, void*, size_t)> read;
    std::function<uint64_t()> elapsed_ms;
    FILE* out = nullptr;
    uint64_t budget = 0;
    uint64_t lines = 0;
    std::thread worker;
    std::atomic<bool> stop{false};
    // Published slot addresses (read by the trap handler) and their generation.
    std::array<std::atomic<uint64_t>, kHwWatchSlots> addr{};
    std::atomic<uint64_t> gen{0};
    std::atomic<uint64_t> head{0};
    std::atomic<uint64_t> tail{0};
    std::atomic<uint64_t> dropped{0};
    std::atomic<uint64_t> traps{0};
    Hit* ring = nullptr;
    PVOID handler = nullptr;
    // Thread id -> generation armed and the thread's creation time: a thread id is reused once its
    // thread exited, and the new thread must not inherit the old one's "armed".
    struct Armed {
        uint64_t gen = 0;
        uint64_t created = 0;
    };
    std::unordered_map<DWORD, Armed> armed;
    std::unordered_set<DWORD> own;              // the worker and the helpers (never armed)
    std::unordered_set<DWORD> failed;           // OpenThread / context calls failed (thread gone)
    std::unordered_map<DWORD, std::unique_ptr<ArmJob>> pending;  // jobs still in flight
    std::vector<std::unique_ptr<Helper>> helpers;
    std::atomic<bool> stop_helpers{false};
    uint32_t arm_wait_ms = 50;
    std::function<void(uint32_t)> before_suspend;
    std::function<void(uint32_t, const uint64_t*)> on_armed;
    uint64_t arms = 0;
    uint64_t no_helper = 0;
    uint64_t retries = 0;
    std::unordered_map<DWORD, unsigned> unstarted;  // thread id -> arm jobs that found it not started or not sticking
    std::map<uint64_t, std::pair<uint64_t, std::string>> modules;  // base -> (end, name)
};

std::atomic<State*> g_state{nullptr};

uint64_t steady_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

LONG CALLBACK trap_handler(PEXCEPTION_POINTERS ep) {
    State* s = g_state.load(std::memory_order_acquire);
    if (s == nullptr || ep->ExceptionRecord->ExceptionCode != EXCEPTION_SINGLE_STEP) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    CONTEXT* c = ep->ContextRecord;
    const uint32_t bits = static_cast<uint32_t>(c->Dr6 & 0xF);
    if (bits == 0) {
        return EXCEPTION_CONTINUE_SEARCH;  // a real single step (trap flag), not ours
    }
    c->Dr6 = 0;
    s->traps.fetch_add(1, std::memory_order_relaxed);
    const uint64_t idx = s->head.fetch_add(1, std::memory_order_relaxed);
    if (idx - s->tail.load(std::memory_order_relaxed) >= kRing - 1) {  // tail read racily: a full ring drops, never overwrites
        s->dropped.fetch_add(1, std::memory_order_relaxed);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    Hit& h = s->ring[idx % kRing];
    h.t_ns = steady_ns();
    h.tid = GetCurrentThreadId();
    h.dr6 = bits;
    h.rip = static_cast<uint64_t>(c->Rip);
    h.gen = s->gen.load(std::memory_order_acquire);
    unsigned first = 0;
    while (((bits >> first) & 1) == 0) {
        ++first;
    }
    // The addresses this thread is really armed with (the published ones may have moved on).
    h.addr = {c->Dr0, c->Dr1, c->Dr2, c->Dr3};
    // The slot was just written by this thread, so its 16-byte line is mapped.
    std::memcpy(h.bytes, reinterpret_cast<const void*>(h.addr[first] & ~uint64_t{15}), 16);
    h.seq.store(idx + 1, std::memory_order_release);
    return EXCEPTION_CONTINUE_EXECUTION;
}

void emit(State& s, const char* line) {
    if (s.out == nullptr || s.lines >= s.budget) {
        return;
    }
    ++s.lines;
    std::fputs(line, s.out);
    std::fputc('\n', s.out);
}

std::string module_of(State& s, uint64_t rip, uint64_t* off) {
    auto it = s.modules.upper_bound(rip);
    if (it != s.modules.begin()) {
        --it;
        if (rip < it->second.first) {
            *off = rip - it->first;
            return it->second.second;
        }
    }
    HMODULE m = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(rip), &m) &&
        m != nullptr) {
        char path[MAX_PATH] = {};
        GetModuleFileNameA(m, path, MAX_PATH);
        const char* base = std::strrchr(path, '\\');
        std::string name = base != nullptr ? base + 1 : path;
        const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(m);
        const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(reinterpret_cast<const uint8_t*>(m) + dos->e_lfanew);
        const uint64_t b = reinterpret_cast<uint64_t>(m);
        s.modules[b] = {b + nt->OptionalHeader.SizeOfImage, name};
        *off = rip - b;
        return name;
    }
    *off = rip;
    return "?";
}

void drain(State& s) {
    const uint64_t offset_ms = s.elapsed_ms ? s.elapsed_ms() : 0;
    const uint64_t now_ns = steady_ns();
    char line[512];
    const uint64_t lines_before = s.lines;
    uint64_t tail = s.tail.load(std::memory_order_relaxed);
    while (true) {
        Hit& h = s.ring[tail % kRing];
        if (h.seq.load(std::memory_order_acquire) != tail + 1) {
            if (tail >= s.head.load(std::memory_order_relaxed)) {
                break;
            }
            // A dropped index (ring was full when it was taken) leaves its slot unfilled.
            if (tail + kRing - 1 <= s.head.load(std::memory_order_relaxed)) {
                s.tail.store(++tail, std::memory_order_relaxed);
                continue;
            }
            break;  // still being written
        }
        const double t_ms = static_cast<double>(offset_ms) - static_cast<double>(now_ns - h.t_ns) / 1e6;
        uint64_t off = 0;
        const std::string mod = module_of(s, h.rip, &off);
        int n = std::snprintf(line, sizeof(line),
                              "{\"t_ms\":%.3f,\"src\":\"store\",\"tid\":%u,\"slots\":\"", t_ms, h.tid);
        for (unsigned i = 0; i < kHwWatchSlots; ++i) {
            if ((h.dr6 >> i) & 1) {
                n += std::snprintf(line + n, sizeof(line) - n, "%s%s", n > 0 && line[n - 1] != '"' ? "," : "",
                                   s.specs[i].name.c_str());
            }
        }
        unsigned first = 0;
        while (((h.dr6 >> first) & 1) == 0) {
            ++first;
        }
        n += std::snprintf(line + n, sizeof(line) - n,
                           "\",\"rip\":\"0x%" PRIx64 "\",\"mod\":\"%s\",\"off\":\"0x%" PRIx64 "\",\"gen\":%" PRIu64
                           ",\"addr\":\"0x%" PRIx64 "\",\"line16\":\"",
                           h.rip, mod.c_str(), off, h.gen, h.addr[first]);
        for (int i = 0; i < 16; ++i) {
            n += std::snprintf(line + n, sizeof(line) - n, "%02x", h.bytes[i]);
        }
        std::snprintf(line + n, sizeof(line) - n, "\"}");
        emit(s, line);
        h.seq.store(0, std::memory_order_relaxed);
        s.tail.store(++tail, std::memory_order_relaxed);
    }
    if (s.lines != lines_before) {
        std::fflush(s.out);  // a run that ends in a fault or watchdog still leaves its lines
    }
}

// Suspends `tid`, sets its DR0..DR3/DR7 and resumes it. Runs on one of the watch's helper threads:
// a target whose suspension does not complete (GetThreadContext waits for it, e.g. a thread inside a
// long kernel call) blocks only that helper, never the watch, and the target is resumed as soon as
// the suspension lands. The job stays pending until then and is not handed out again.
struct ArmJob {
    DWORD tid = 0;
    uint64_t gen = 0;
    std::array<uint64_t, kHwWatchSlots> addr{};
    uint64_t dr7 = 0;
    uint64_t created = 0;      // creation time of the thread the job reached (0 = unknown)
    bool slow = false;         // worker side: logged as arm_slow
    bool assume_started = false;  // the thread kept failing to start up: arm it anyway
    std::atomic<int> done{0};  // 1 = armed, 2 = failed, 3 = not armed, retry (the helper never touches the job afterwards)
};

// True when `c` holds every canonical slot address in its DR0..DR3 with the slot enabled in DR7. A
// slot parked on a garbage (non-canonical) pointer is not compared: the CPU sanitises such values.
bool debug_registers_hold(const CONTEXT& c, const std::array<uint64_t, kHwWatchSlots>& addr) {
    const uint64_t dr[kHwWatchSlots] = {c.Dr0, c.Dr1, c.Dr2, c.Dr3};
    for (unsigned i = 0; i < kHwWatchSlots; ++i) {
        const bool canonical = addr[i] >> 47 == 0 || addr[i] >> 47 == 0x1FFFF;
        if (addr[i] != 0 && canonical && (dr[i] != addr[i] || ((c.Dr7 >> (2 * i)) & 1) == 0)) {
            return false;
        }
    }
    return true;
}

uint64_t thread_creation_time(HANDLE t) {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetThreadTimes(t, &created, &exited, &kernel, &user)) {
        return 0;
    }
    return (static_cast<uint64_t>(created.dwHighDateTime) << 32) | created.dwLowDateTime;
}

uint64_t thread_creation_time(DWORD tid) {
    HANDLE t = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, tid);
    if (t == nullptr) {
        return 0;
    }
    const uint64_t created = thread_creation_time(t);
    CloseHandle(t);
    return created;
}

// What it takes to tell a thread that is still starting up from one that runs its start routine. A
// new thread first runs ntdll's loader start-up on the CONTEXT the kernel built for it and then
// applies that context (debug registers zero): registers set before that are lost, although a
// read-back before it looks right. A thread past it has the return address into RtlUserThreadStart,
// pushed by its call of BaseThreadInitThunk, near the top of its stack; one before it does not.
struct StartProbe {
    using QueryThread = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    QueryThread query = nullptr;
    uint64_t start = 0;  // RtlUserThreadStart
};

const StartProbe& start_probe() {
    static const StartProbe probe = [] {
        StartProbe p;
        if (HMODULE nt = GetModuleHandleW(L"ntdll.dll")) {
            p.query = reinterpret_cast<StartProbe::QueryThread>(
                reinterpret_cast<void*>(GetProcAddress(nt, "NtQueryInformationThread")));
            p.start = reinterpret_cast<uint64_t>(GetProcAddress(nt, "RtlUserThreadStart"));
        }
        return p;
    }();
    return probe;
}

// `t` is suspended. True when its start routine is running (or when that cannot be told).
bool thread_started(HANDLE t) {
    const StartProbe& probe = start_probe();
    if (probe.query == nullptr || probe.start == 0) {
        return true;
    }
    struct {  // THREAD_BASIC_INFORMATION
        LONG exit_status;
        void* teb;
        void* ids[2];
        uint64_t affinity;
        LONG priority, base_priority;
    } info{};
    uint64_t stack_base = 0;
    if (probe.query(t, 0, &info, sizeof(info), nullptr) < 0 || info.teb == nullptr ||
        !ReadProcessMemory(GetCurrentProcess(), static_cast<const uint8_t*>(info.teb) + sizeof(void*), &stack_base,
                           sizeof(stack_base), nullptr) ||
        stack_base < 0x1000) {
        return true;
    }
    // The kernel starts the thread at a random depth below the top of its stack (up to a few KB), so
    // scan the first pages; a page that is not committed yet ends the scan.
    for (int page = 1; page <= 4; ++page) {
        uint64_t words[512];
        if (!ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(stack_base - page * sizeof(words)),
                               words, sizeof(words), nullptr)) {
            break;
        }
        for (uint64_t v : words) {
            if (v > probe.start && v < probe.start + 0x100) {  // the return address, not the context's Rip (== start)
                return true;
            }
        }
    }
    return false;
}

// One suspension of `t`: sets the job's debug registers, reads them back and resumes. 1 = they hold
// the watch, 2 = the thread could not be suspended or read, 3 = not armed (the thread is still
// starting up, or they did not stick): the next scan tries again. Nothing between Suspend and Resume
// allocates or takes a lock the target may hold.
int arm_suspended(HANDLE t, const ArmJob& job) {
    int result = 2;
    if (SuspendThread(t) == static_cast<DWORD>(-1)) {
        return result;
    }
    alignas(16) CONTEXT c{};
    c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    if (GetThreadContext(t, &c)) {
        if (job.dr7 != 0 && !job.assume_started && !thread_started(t)) {
            result = 3;
        } else {
            c.Dr0 = job.addr[0];
            c.Dr1 = job.addr[1];
            c.Dr2 = job.addr[2];
            c.Dr3 = job.addr[3];
            c.Dr7 = job.dr7;
            if (SetThreadContext(t, &c) != 0) {
                c.ContextFlags = CONTEXT_DEBUG_REGISTERS;
                result = GetThreadContext(t, &c) != 0 && debug_registers_hold(c, job.addr) ? 1 : 3;
            }
        }
    }
    ResumeThread(t);
    return result;
}

void arm_one(State& s, ArmJob& job) {
    if (s.before_suspend) {
        s.before_suspend(job.tid);
    }
    start_probe();  // resolved before the target is suspended (the loader lock)
    HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION,
                         FALSE, job.tid);
    if (t == nullptr) {
        job.done.store(2, std::memory_order_release);
        return;
    }
    job.created = thread_creation_time(t);
    const int result = arm_suspended(t, job);
    CloseHandle(t);
    job.done.store(result, std::memory_order_release);
}

void helper_loop(State& s, Helper& h) {
    while (true) {
        WaitForSingleObject(h.wake, INFINITE);
        ArmJob* job = h.job.exchange(nullptr, std::memory_order_acq_rel);
        if (job != nullptr) {
            arm_one(s, *job);
            h.busy.store(false, std::memory_order_release);
        }
        if (s.stop_helpers.load(std::memory_order_acquire)) {
            return;
        }
    }
}

// Collects the pending jobs that landed (armed, or failed for a thread that is gone).
void reap(State& s) {
    char line[160];
    for (auto it = s.pending.begin(); it != s.pending.end();) {
        const int done = it->second->done.load(std::memory_order_acquire);
        if (done == 0) {
            ++it;
            continue;
        }
        if (done == 1) {
            s.armed[it->first] = {it->second->gen, it->second->created};
            s.unstarted.erase(it->first);
            ++s.arms;
        } else if (done == 3) {
            ++s.retries;  // not armed: the next scan hands it a new job
            ++s.unstarted[it->first];
        } else {
            s.failed.insert(it->first);
        }
        if (it->second->slow) {
            std::snprintf(line, sizeof(line), "{\"t_ms\":%" PRIu64 ",\"src\":\"arm_late\",\"tid\":%lu,\"ok\":%s}",
                          s.elapsed_ms ? s.elapsed_ms() : 0, static_cast<unsigned long>(it->first),
                          done == 1 ? "true" : "false");
            emit(s, line);
        }
        if (done == 1 && s.on_armed) {
            s.on_armed(static_cast<uint32_t>(it->first), it->second->addr.data());
        }
        it = s.pending.erase(it);
    }
}

Helper* idle_helper(State& s) {
    for (auto& h : s.helpers) {
        if (!h->busy.load(std::memory_order_acquire)) {
            return h.get();
        }
    }
    return nullptr;
}

// Arms every thread of the process (except the watch's own threads) not yet armed with `gen`. A
// thread whose job is still in flight is skipped until that job lands (and is re-armed then if the
// generation moved on). The worker waits `arm_wait_ms` per job, then logs it slow and moves on.
void arm_threads(State& s, uint64_t gen, bool force) {
    reap(s);
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snap == INVALID_HANDLE_VALUE) {
        return;
    }
    const DWORD pid = GetCurrentProcessId();
    std::array<uint64_t, kHwWatchSlots> addr{};
    uint64_t dr7 = 0;
    for (unsigned i = 0; i < kHwWatchSlots; ++i) {
        addr[i] = s.addr[i].load(std::memory_order_relaxed);
        if (i < s.specs.size() && addr[i] != 0) {
            dr7 = hw_watch_dr7(dr7, i, s.specs[i].len);
        }
    }
    std::vector<DWORD> tids;
    THREADENTRY32 te{};
    te.dwSize = sizeof(te);
    for (BOOL more = Thread32First(snap, &te); more; more = Thread32Next(snap, &te)) {
        if (te.th32OwnerProcessID == pid && s.own.count(te.th32ThreadID) == 0) {
            tids.push_back(te.th32ThreadID);
        }
    }
    CloseHandle(snap);
    // Forget threads that are gone, and thread ids a new thread took over.
    const std::unordered_set<DWORD> live(tids.begin(), tids.end());
    for (auto it = s.failed.begin(); it != s.failed.end();) {
        it = live.count(*it) != 0 ? std::next(it) : s.failed.erase(it);
    }
    for (auto it = s.unstarted.begin(); it != s.unstarted.end();) {
        it = live.count(it->first) != 0 ? std::next(it) : s.unstarted.erase(it);
    }
    for (auto it = s.armed.begin(); it != s.armed.end();) {
        bool keep = live.count(it->first) != 0;
        if (keep) {
            const uint64_t created = thread_creation_time(it->first);  // 0: exiting just now, keep until the next scan
            keep = created == 0 || created == it->second.created;
        }
        it = keep ? std::next(it) : s.armed.erase(it);
    }
    char line[160];
    for (DWORD tid : tids) {
        auto it = s.armed.find(tid);
        if (s.pending.count(tid) != 0 || s.failed.count(tid) != 0 ||
            (!force && it != s.armed.end() && it->second.gen == gen)) {
            continue;
        }
        Helper* h = idle_helper(s);
        const auto t0 = std::chrono::steady_clock::now();
        while (h == nullptr && std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(s.arm_wait_ms)) {
            std::this_thread::yield();
            reap(s);
            h = idle_helper(s);
        }
        if (h == nullptr) {
            ++s.no_helper;  // every helper waits on a slow target: the next round retries
            break;
        }
        auto job = std::make_unique<ArmJob>();
        job->tid = tid;
        job->gen = gen;
        job->addr = addr;
        job->dr7 = dr7;
        auto retry = s.unstarted.find(tid);
        job->assume_started = retry != s.unstarted.end() && retry->second >= kStartRetries;
        ArmJob* raw = job.get();
        s.pending.emplace(tid, std::move(job));
        h->busy.store(true, std::memory_order_release);
        h->job.store(raw, std::memory_order_release);
        SetEvent(h->wake);
        const auto t1 = std::chrono::steady_clock::now();
        while (raw->done.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() - t1 < std::chrono::milliseconds(s.arm_wait_ms)) {
            std::this_thread::yield();
        }
        if (raw->done.load(std::memory_order_acquire) == 0) {
            raw->slow = true;
            std::snprintf(line, sizeof(line), "{\"t_ms\":%" PRIu64 ",\"src\":\"arm_slow\",\"tid\":%lu}",
                          s.elapsed_ms ? s.elapsed_ms() : 0, static_cast<unsigned long>(tid));
            emit(s, line);
            continue;
        }
        reap(s);
    }
}

void worker(State& s) {
    s.own.insert(GetCurrentThreadId());  // before the first arm round (never suspend ourselves)
    auto last_scan = std::chrono::steady_clock::now() - std::chrono::seconds(1);
    uint64_t armed_gen = UINT64_MAX;
    auto last_beat = std::chrono::steady_clock::now();
    char line[512];
    while (!s.stop.load(std::memory_order_relaxed)) {
        bool moved = false;
        for (size_t i = 0; i < s.specs.size(); ++i) {
            const uint64_t a = resolve_hw_watch(s.specs[i], s.read);
            if (a != s.addr[i].load(std::memory_order_relaxed)) {
                s.addr[i].store(a, std::memory_order_relaxed);
                moved = true;
            }
        }
        if (moved) {
            const uint64_t g = s.gen.fetch_add(1, std::memory_order_acq_rel) + 1;
            int n = std::snprintf(line, sizeof(line), "{\"t_ms\":%" PRIu64 ",\"src\":\"arm\",\"gen\":%" PRIu64,
                                  s.elapsed_ms ? s.elapsed_ms() : 0, g);
            for (size_t i = 0; i < s.specs.size(); ++i) {
                n += std::snprintf(line + n, sizeof(line) - n, ",\"%s\":\"0x%" PRIx64 "\"", s.specs[i].name.c_str(),
                                   s.addr[i].load(std::memory_order_relaxed));
            }
            std::snprintf(line + n, sizeof(line) - n, "}");
            emit(s, line);
        }
        const uint64_t gen = s.gen.load(std::memory_order_acquire);
        const auto now = std::chrono::steady_clock::now();
        if (gen != armed_gen || now - last_scan > std::chrono::milliseconds(25)) {
            arm_threads(s, gen, false);
            armed_gen = gen;
            last_scan = now;
        }
        if (now - last_beat > std::chrono::seconds(10)) {
            last_beat = now;
            std::snprintf(line, sizeof(line),
                          "{\"t_ms\":%" PRIu64 ",\"src\":\"alive\",\"gen\":%" PRIu64 ",\"traps\":%" PRIu64
                          ",\"arms\":%" PRIu64 ",\"threads_armed\":%zu,\"pending\":%zu,\"no_helper\":%" PRIu64 "}",
                          s.elapsed_ms ? s.elapsed_ms() : 0, gen, s.traps.load(), s.arms, s.armed.size(),
                          s.pending.size(), s.no_helper);
            emit(s, line);
        }
        drain(s);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    for (size_t i = 0; i < kHwWatchSlots; ++i) {
        s.addr[i].store(0, std::memory_order_relaxed);
    }
    // Disarm: every thread gets a fresh job, including those armed late; give slow ones a moment.
    const uint64_t final_gen = s.gen.fetch_add(1) + 1;
    s.armed.clear();
    arm_threads(s, final_gen, true);
    for (int i = 0; i < 20 && !s.pending.empty(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        reap(s);
        arm_threads(s, final_gen, false);
    }
    s.stop_helpers.store(true, std::memory_order_release);
    for (auto& h : s.helpers) {
        SetEvent(h->wake);
        if (h->busy.load(std::memory_order_acquire)) {
            h->thread.detach();  // still waiting on a target; it resumes it and exits by itself
        } else {
            h->thread.join();
        }
    }
    drain(s);
    std::snprintf(line, sizeof(line),
                  "{\"src\":\"summary\",\"traps\":%" PRIu64 ",\"dropped\":%" PRIu64 ",\"lines\":%" PRIu64
                  ",\"threads_armed\":%zu,\"pending\":%zu,\"retries\":%" PRIu64 "}",
                  s.traps.load(), s.dropped.load(), s.lines, s.armed.size(), s.pending.size(), s.retries);
    ++s.budget;  // the summary always fits
    emit(s, line);
    std::fflush(s.out);
}

std::mutex g_mutex;

}  // namespace

bool start_hw_watch(std::vector<HwWatchSpec> specs,
                    const std::string& out_path,
                    std::function<bool(uint64_t, void*, size_t)> read,
                    std::function<uint64_t()> elapsed_ms,
                    uint64_t line_budget,
                    HwWatchTestHooks test_hooks) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (specs.empty() || g_state != nullptr) {
        return false;
    }
    if (specs.size() > kHwWatchSlots) {
        specs.resize(kHwWatchSlots);
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].name.empty()) {
            specs[i].name = "w" + std::to_string(i);
        }
    }
    auto* s = new State();
    s->specs = std::move(specs);
    s->read = std::move(read);
    s->elapsed_ms = std::move(elapsed_ms);
    s->budget = line_budget;
    s->out = std::fopen(out_path.c_str(), "wb");
    if (s->out == nullptr) {
        delete s;
        return false;
    }
    s->ring = new Hit[kRing];
    s->arm_wait_ms = test_hooks.arm_wait_ms != 0 ? test_hooks.arm_wait_ms : 50;
    s->before_suspend = std::move(test_hooks.before_suspend);
    s->on_armed = std::move(test_hooks.on_armed);
    for (size_t i = 0; i < kHelpers; ++i) {
        auto h = std::make_unique<Helper>();
        h->wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        Helper* raw = h.get();
        h->thread = std::thread([s, raw] { helper_loop(*s, *raw); });
        s->own.insert(GetThreadId(h->thread.native_handle()));
        s->helpers.push_back(std::move(h));
    }
    g_state = s;
    s->handler = AddVectoredExceptionHandler(1, &trap_handler);
    s->worker = std::thread([s] { worker(*s); });
    return true;
}

void stop_hw_watch() {
    std::lock_guard<std::mutex> lock(g_mutex);
    State* s = g_state;
    if (s == nullptr) {
        return;
    }
    s->stop.store(true);
    if (s->worker.joinable()) {
        s->worker.join();
    }
    std::fclose(s->out);
    s->out = nullptr;
    // Every thread is disarmed; the state is left allocated (a trap already in flight on another
    // thread may still use it) and a later start installs a fresh one.
    g_state = nullptr;
}

#else

bool start_hw_watch(std::vector<HwWatchSpec>, const std::string&, std::function<bool(uint64_t, void*, size_t)>,
                    std::function<uint64_t()>, uint64_t, HwWatchTestHooks) {
    return false;
}
void stop_hw_watch() {}

#endif

}  // namespace playgta6::guest
