#pragma once
// Windows host-fault / hang minidump writer.
//
// MiniDumpWriteDump runs in a helper process, never in the process being dumped. In-process it
// suspends every other thread and then allocates and walks the loader data itself; a thread
// suspended while it holds the process heap lock (any thread inside HeapAlloc, the audio device and
// WASAPI threads do that constantly) froze the whole process: the dump stayed empty and even the
// watchdog thread never ran again (#663: --audio-out boots that hung until the runner's timeout).
//
// The helper is the same executable started up front by init() with
// `--pg6-minidump-helper <mapping> <request> <done> <parent>` (inherited handles), so a fault only
// fills a shared request block, signals an event and waits (bounded): no heap, no loader lock, no
// thread creation in the faulting process. The helper also prints every thread's stack to the
// inherited stderr for hangs (dump_threads). Executables that use the writer call
// run_helper_if_requested() first thing in main().
//
// Flags are small: thread info + every thread's stack + module list, never indirectly referenced
// memory (the guest's huge reserved address space made the writer crash and produce empty dumps)
// and never full memory. Guest memory (stacks, heap objects near the registers) is added
// explicitly: set_memory_provider() fills a bounded range list into the request block (host
// addresses), and the helper hands the committed readable parts of it to MiniDumpWriteDump's
// MemoryCallback.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h.
#include <dbghelp.h>
#include <psapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "os/host_sleep.h"

namespace playgta6::guest::minidump {

// User stream carrying the guest fault_record JSON (UTF-8, no terminator). Read by
// tools/minidump_stack.py.
constexpr DWORD kFaultRecordStream = 0x50473601;
// Exception code of the synthetic exception stream written for guest faults.
constexpr DWORD kGuestFaultExceptionCode = 0xE0475046;

class Writer {
public:
    // Starts the helper process. Idempotent and thread-safe (-fno-exceptions safe); false when
    // unavailable (dumps are then skipped, never crash).
    static bool init() {
        State& s = state();
        int st = s.init_state.load(std::memory_order_acquire);
        if (st == kInitReady) return true;
        if (st == kInitFailed) return false;
        while (true) {
            int expected = kInitNone;
            if (s.init_state.compare_exchange_strong(expected, kInitStarting, std::memory_order_acq_rel,
                                                     std::memory_order_acquire)) {
                const bool ok = start_helper(s);
                if (!ok) {
                    cleanup_failed_start(s);
                }
                s.init_state.store(ok ? kInitReady : kInitFailed, std::memory_order_release);
                return ok;
            }
            if (expected == kInitReady) return true;
            if (expected == kInitFailed) return false;
            SwitchToThread();
        }
    }

    // Extra memory for the dump: called by the requesting thread (fault handler or watchdog; it must
    // not allocate or block) before each dump request. Fills up to `max` HOST address ranges (page
    // aligned) and returns the count. The helper keeps only the parts that are committed and
    // readable, so a provider may over-approximate. nullptr removes it.
    struct MemoryRange {
        uint64_t base;
        uint64_t size;
    };
    static constexpr size_t kMaxMemoryRanges = 1024;
    using MemoryProvider = size_t (*)(MemoryRange* out, size_t max);
    static void set_memory_provider(MemoryProvider provider) { state().provider.store(provider); }

    // Called from the faulting thread (handler context, or normal code with info == nullptr).
    // Blocks until the helper finished or timeout_ms elapsed. Returns true when a dump was
    // written. Never throws; one fault dump per process (dump_threads is separate).
    static bool dump(const char* path, EXCEPTION_POINTERS* info, DWORD timeout_ms = 20000,
                     const void* user = nullptr, size_t user_size = 0) {
        State& s = state();
        if (s.init_state.load(std::memory_order_acquire) != kInitReady || path == nullptr ||
            s.dumped.exchange(true, std::memory_order_acq_rel)) {
            return false;
        }
        return request(s, kDoDump, path, nullptr, info, user, user_size, timeout_ms);
    }

    // Guest fault: the calling (faulting) thread's host context captured with RtlCaptureContext
    // becomes a synthetic exception stream (code kGuestFaultExceptionCode), so the host stack,
    // including lifted sub_ frames, can be walked; `json` is stored as the fault_record user stream.
    static bool dump_guest_fault(const char* path, CONTEXT* ctx, const std::string& json, DWORD timeout_ms = 20000) {
        EXCEPTION_RECORD rec{};
        rec.ExceptionCode = kGuestFaultExceptionCode;
        rec.ExceptionAddress = reinterpret_cast<PVOID>(ctx->Rip);
        EXCEPTION_POINTERS ep{&rec, ctx};
        return dump(path, &ep, timeout_ms, json.data(), json.size());
    }

    // Hang diagnostics (watchdog, stuck report path): the helper prints every thread's stack
    // ("[hang-stack] ..." lines, module+offset, to the inherited stderr) and, when `path` is
    // given, writes a dump of all threads without an exception stream. Safe while other threads
    // hold any lock. Returns true when the helper finished in time (and the dump, if asked for,
    // is non-empty).
    static bool dump_threads(const char* path, const char* reason, DWORD timeout_ms = 20000) {
        State& s = state();
        if (s.init_state.load(std::memory_order_acquire) != kInitReady) return false;
        return request(s, kDoStacks | (path != nullptr ? kDoDump : 0u), path, reason, nullptr, nullptr, 0,
                       timeout_ms);
    }

    // Helper process entry: returns the helper's exit code when argv asks for the helper, -1
    // otherwise (the caller continues with its own main).
    static int run_helper_if_requested(int argc, char** argv) {
        if (argc < 6 || std::strcmp(argv[1], kHelperFlag) != 0) return -1;
        auto handle = [](const char* t) { return reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::strtoull(t, nullptr, 10))); };
        return helper_main(handle(argv[2]), handle(argv[3]), handle(argv[4]), handle(argv[5]));
    }

private:
    static constexpr const char* kHelperFlag = "--pg6-minidump-helper";
    static constexpr uint32_t kDoDump = 1, kDoStacks = 2;
    static constexpr int kInitNone = 0, kInitStarting = 1, kInitReady = 2, kInitFailed = 3;

    // Shared request block (file mapping). Written by the requester, read by the helper.
    struct Shared {
        uint32_t what;
        uint32_t fault_thread;
        uint64_t info;       // EXCEPTION_POINTERS* in the requester (0 = none)
        uint64_t user;       // user stream bytes in the requester
        uint64_t user_size;
        uint32_t ok;         // helper: 1 = done (dump non-empty when asked for)
        uint32_t range_count;  // entries of `ranges` in use
        MemoryRange ranges[kMaxMemoryRanges];  // extra memory of the requester (set_memory_provider)
        char reason[128];
        char path[MAX_PATH * 2];
    };

    struct State {
        std::atomic<int> init_state{kInitNone};
        std::atomic<bool> dumped{false};
        std::atomic<bool> busy{false};
        std::atomic<MemoryProvider> provider{nullptr};
        HANDLE mapping = nullptr, request = nullptr, done = nullptr, helper = nullptr;
        Shared* shared = nullptr;
    };
    static State& state() {
        static State s;
        return s;
    }

    static void cleanup_failed_start(State& s) noexcept {
        if (s.shared != nullptr) {
            UnmapViewOfFile(s.shared);
            s.shared = nullptr;
        }
        if (s.mapping != nullptr) {
            CloseHandle(s.mapping);
            s.mapping = nullptr;
        }
        if (s.request != nullptr) {
            CloseHandle(s.request);
            s.request = nullptr;
        }
        if (s.done != nullptr) {
            CloseHandle(s.done);
            s.done = nullptr;
        }
    }

    static void copy_text(char* dst, size_t cap, const char* src) noexcept {
        if (cap == 0) return;
        if (src == nullptr) {
            dst[0] = '\0';
            return;
        }
        const size_t n = strnlen(src, cap - 1);
        if (n != 0) std::memcpy(dst, src, n);
        dst[n] = '\0';
    }

    // No heap, no locks: fill the block, signal, wait.
    static bool request(State& s, uint32_t what, const char* path, const char* reason, EXCEPTION_POINTERS* info,
                        const void* user, size_t user_size, DWORD timeout_ms) {
        if (s.busy.exchange(true, std::memory_order_acq_rel)) return false;
        Shared& r = *s.shared;
        r.what = what;
        r.fault_thread = GetCurrentThreadId();
        r.info = reinterpret_cast<uint64_t>(info);
        r.user = reinterpret_cast<uint64_t>(user);
        r.user_size = user != nullptr ? user_size : 0;
        r.ok = 0;
        r.range_count = 0;
        if (MemoryProvider provider = s.provider.load(); provider != nullptr && (what & kDoDump) != 0) {
            const size_t n = provider(r.ranges, kMaxMemoryRanges);
            r.range_count = static_cast<uint32_t>(n < kMaxMemoryRanges ? n : kMaxMemoryRanges);
        }
        copy_text(r.reason, sizeof(r.reason), reason);
        copy_text(r.path, sizeof(r.path), path);
        ResetEvent(s.done);
        // The helper's MiniDumpWriteDump suspends every thread of this process; guest waits / sleeps that
        // span the freeze must not be counted as latency outliers (host_sleep frozen window).
        playgta6::os::host_sleep::frozen_window_begin();
        SetEvent(s.request);
        const bool finished = WaitForSingleObject(s.done, timeout_ms) == WAIT_OBJECT_0;
        playgta6::os::host_sleep::frozen_window_end();
        // A helper that did not finish still owns the block: leave busy set.
        if (!finished) return false;
        const bool ok = r.ok != 0;
        s.busy.store(false, std::memory_order_release);
        return ok;
    }

    static bool start_helper(State& s) {
        SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
        s.mapping = CreateFileMappingA(INVALID_HANDLE_VALUE, &sa, PAGE_READWRITE, 0, sizeof(Shared), nullptr);
        if (s.mapping == nullptr) return false;
        s.shared = static_cast<Shared*>(MapViewOfFile(s.mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shared)));
        s.request = CreateEventA(&sa, FALSE, FALSE, nullptr);
        s.done = CreateEventA(&sa, TRUE, FALSE, nullptr);
        HANDLE parent = nullptr;
        if (s.shared == nullptr || s.request == nullptr || s.done == nullptr ||
            !DuplicateHandle(GetCurrentProcess(), GetCurrentProcess(), GetCurrentProcess(), &parent,
                             PROCESS_QUERY_INFORMATION | PROCESS_VM_READ | PROCESS_DUP_HANDLE | SYNCHRONIZE, TRUE, 0))
            return false;
        wchar_t exe[MAX_PATH * 2];
        const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(MAX_PATH * 2));
        if (n == 0 || n >= MAX_PATH * 2) {
            CloseHandle(parent);
            return false;
        }
        wchar_t cmd[MAX_PATH * 2 + 160];
        _snwprintf_s(cmd, _TRUNCATE, L"\"%ls\" --pg6-minidump-helper %llu %llu %llu %llu", exe,
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(s.mapping)),
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(s.request)),
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(s.done)),
                     static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(parent)));
        // Inherit exactly the handles the helper needs (plus stderr for the stack lines), not
        // every inheritable handle of the harness.
        HANDLE err = GetStdHandle(STD_ERROR_HANDLE);
        HANDLE inherit[5] = {s.mapping, s.request, s.done, parent, nullptr};
        DWORD count = 4;
        HANDLE err_dup = nullptr;
        if (err != nullptr && err != INVALID_HANDLE_VALUE &&
            DuplicateHandle(GetCurrentProcess(), err, GetCurrentProcess(), &err_dup, 0, TRUE, DUPLICATE_SAME_ACCESS))
            inherit[count++] = err_dup;
        SIZE_T attr_size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
        alignas(void*) unsigned char attr_stack[128];
        std::vector<unsigned char> attr_heap;
        unsigned char* attr_mem = attr_stack;
        if (attr_size > sizeof(attr_stack)) {
            attr_heap.resize(attr_size);
            attr_mem = attr_heap.data();
        }
        auto* attrs = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_mem);
        const bool attr_init = attr_size != 0 && InitializeProcThreadAttributeList(attrs, 1, 0, &attr_size) != FALSE;
        bool ok = attr_init && UpdateProcThreadAttribute(attrs, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherit,
                                                         static_cast<SIZE_T>(count) * sizeof(HANDLE), nullptr, nullptr) != FALSE;
        STARTUPINFOEXW si{};
        si.StartupInfo.cb = sizeof(si);
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdError = err_dup;
        si.StartupInfo.hStdOutput = err_dup;
        si.lpAttributeList = attrs;
        PROCESS_INFORMATION pi{};
        if (ok)
            ok = CreateProcessW(nullptr, cmd, nullptr, nullptr, TRUE,
                                EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW, nullptr,
                                nullptr, &si.StartupInfo, &pi) != FALSE;
        if (attr_init) DeleteProcThreadAttributeList(attrs);
        CloseHandle(parent);
        if (err_dup != nullptr) CloseHandle(err_dup);
        if (!ok) return false;
        CloseHandle(pi.hThread);
        s.helper = pi.hProcess;
        return true;
    }

    // ---- helper process ----

    struct Module {
        uint64_t base, size;
        char name[64];
    };

    struct ModuleTable {
        std::vector<Module> mods;  // sorted by base ascending
        uint64_t min_base = UINT64_MAX;
        uint64_t max_end = 0;

        const Module* find(uint64_t a) const noexcept {
            if (mods.empty() || a < min_base || a >= max_end) return nullptr;
            auto it = std::upper_bound(mods.begin(), mods.end(), a,
                                       [](uint64_t addr, const Module& m) { return addr < m.base; });
            if (it == mods.begin()) return nullptr;
            --it;
            return (a - it->base) < it->size ? &(*it) : nullptr;
        }
    };

    static ModuleTable list_modules(HANDLE process) {
        ModuleTable table;
        HMODULE mods[1024];
        DWORD needed = 0;
        if (!K32EnumProcessModulesEx(process, mods, static_cast<DWORD>(sizeof(mods)), &needed, LIST_MODULES_ALL)) {
            return table;
        }
        const DWORD n = static_cast<DWORD>(std::min<size_t>(static_cast<size_t>(needed) / sizeof(HMODULE), 1024));
        table.mods.reserve(n);
        for (DWORD i = 0; i < n; ++i) {
            MODULEINFO mi{};
            Module m{};
            if (!K32GetModuleInformation(process, mods[i], &mi, static_cast<DWORD>(sizeof(mi)))) continue;
            m.base = reinterpret_cast<uint64_t>(mi.lpBaseOfDll);
            m.size = mi.SizeOfImage;
            if (!K32GetModuleBaseNameA(process, mods[i], m.name, static_cast<DWORD>(sizeof(m.name)))) {
                copy_text(m.name, sizeof(m.name), "?");
            }
            if (m.base < table.min_base) table.min_base = m.base;
            if (m.base + m.size > table.max_end) table.max_end = m.base + m.size;
            table.mods.push_back(m);
        }
        std::sort(table.mods.begin(), table.mods.end(),
                  [](const Module& a, const Module& b) { return a.base < b.base; });
        return table;
    }

    // One line per thread: name, rip and the first return-address-looking stack words as
    // module+offset (tools/minidump_stack.py --all-threads on the dump symbolizes the same).
    static void print_stacks(HANDLE process, DWORD pid, const char* reason, DWORD requester) {
        const ModuleTable mods = list_modules(process);
        using DescFn = HRESULT(WINAPI*)(HANDLE, PWSTR*);
        static const DescFn describe = [] {
            HMODULE k32 = GetModuleHandleA("kernel32.dll");
            return k32 != nullptr ? reinterpret_cast<DescFn>(reinterpret_cast<void*>(GetProcAddress(k32, "GetThreadDescription")))
                                  : nullptr;
        }();
        HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        std::vector<DWORD> tids;
        tids.reserve(64);
        if (snap != INVALID_HANDLE_VALUE) {
            THREADENTRY32 te{};
            te.dwSize = sizeof(te);
            for (BOOL more = Thread32First(snap, &te); more; more = Thread32Next(snap, &te))
                if (te.th32OwnerProcessID == pid) tids.push_back(te.th32ThreadID);
            CloseHandle(snap);
        }
        std::string out;
        out.reserve(8192);
        char buf[256];
        int n = std::snprintf(buf, sizeof(buf), "[hang-stack] %s: %zu thread(s) of pid %lu (requested by thread %lu)\n",
                              reason[0] != 0 ? reason : "thread stacks", tids.size(), pid, requester);
        if (n > 0) out.append(buf, static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf) - 1);
        std::vector<uint64_t> words(4096);
        for (DWORD tid : tids) {
            HANDLE t = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, FALSE, tid);
            if (t == nullptr) continue;
            char name[96] = "";
            PWSTR wname = nullptr;
            if (describe != nullptr && SUCCEEDED(describe(t, &wname)) && wname != nullptr) {
                WideCharToMultiByte(CP_UTF8, 0, wname, -1, name, static_cast<int>(sizeof(name)), nullptr, nullptr);
                LocalFree(wname);
            }
            const bool suspended = SuspendThread(t) != static_cast<DWORD>(-1);
            CONTEXT ctx{};
            ctx.ContextFlags = CONTEXT_CONTROL | CONTEXT_INTEGER;
            const bool have = suspended && GetThreadContext(t, &ctx);
            SIZE_T got = 0;
            if (have) ReadProcessMemory(process, reinterpret_cast<LPCVOID>(ctx.Rsp), words.data(), words.size() * 8, &got);
            if (have && got == 0) {
                // The stack end is closer than 32 KiB: read up to the page boundary chain.
                for (SIZE_T bytes = 16384; bytes >= 512 && got == 0; bytes /= 2)
                    ReadProcessMemory(process, reinterpret_cast<LPCVOID>(ctx.Rsp), words.data(), bytes, &got);
            }
            if (suspended) ResumeThread(t);
            CloseHandle(t);
            n = std::snprintf(buf, sizeof(buf), "[hang-stack] thread %lu", static_cast<unsigned long>(tid));
            if (n > 0) out.append(buf, static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf) - 1);
            if (name[0] != 0) {
                out.append(" \"", 2);
                out.append(name);
                out.push_back('"');
            }
            if (tid == requester) out.append(" (requester)");
            if (!have) {
                out.append(": no context");
            } else {
                const Module* m = mods.find(ctx.Rip);
                if (m != nullptr)
                    n = std::snprintf(buf, sizeof(buf), " rip %s+0x%llx:", m->name, static_cast<unsigned long long>(ctx.Rip - m->base));
                else
                    n = std::snprintf(buf, sizeof(buf), " rip 0x%llx:", static_cast<unsigned long long>(ctx.Rip));
                if (n > 0) out.append(buf, static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf) - 1);
                int shown = 0;
                const size_t word_count = got / 8;
                for (size_t i = 0; i < word_count && shown < 16; ++i) {
                    const uint64_t wval = words[i];
                    const Module* w = wval >= 0x10000 ? mods.find(wval) : nullptr;
                    if (w == nullptr) continue;
                    n = std::snprintf(buf, sizeof(buf), " %s+0x%llx", w->name, static_cast<unsigned long long>(wval - w->base));
                    if (n > 0) out.append(buf, static_cast<size_t>(n) < sizeof(buf) ? static_cast<size_t>(n) : sizeof(buf) - 1);
                    ++shown;
                }
            }
            out.push_back('\n');
            if (out.size() >= 8192) {
                std::fwrite(out.data(), 1, out.size(), stderr);
                out.clear();
            }
        }
        if (!out.empty()) {
            std::fwrite(out.data(), 1, out.size(), stderr);
        }
        std::fflush(stderr);
    }

    // The committed, readable parts of the requester's ranges (VirtualQueryEx: the dumped process
    // may be frozen or mid-fault, so nothing it owns is consulted), fed to the MemoryCallback.
    struct Pieces {
        std::vector<MemoryRange> list;
        size_t next = 0;
        uint64_t bytes = 0;
    };

    static void collect_pieces(HANDLE process, const Shared& r, Pieces& out) {
        for (uint32_t i = 0; i < r.range_count && i < kMaxMemoryRanges; ++i) {
            uint64_t base = r.ranges[i].base;
            const uint64_t end = base + r.ranges[i].size;
            while (base < end) {
                MEMORY_BASIC_INFORMATION mbi{};
                if (VirtualQueryEx(process, reinterpret_cast<LPCVOID>(static_cast<uintptr_t>(base)), &mbi, sizeof(mbi)) == 0) break;
                const uint64_t region_end = reinterpret_cast<uint64_t>(mbi.BaseAddress) + mbi.RegionSize;
                const bool readable = mbi.State == MEM_COMMIT && (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) == 0;
                if (readable) {
                    const uint64_t piece_end = region_end < end ? region_end : end;
                    out.list.push_back({base, piece_end - base});
                    out.bytes += piece_end - base;
                }
                if (region_end <= base) break;
                base = region_end;
            }
        }
    }

    static BOOL CALLBACK memory_callback(PVOID param, PMINIDUMP_CALLBACK_INPUT input, PMINIDUMP_CALLBACK_OUTPUT output) {
        auto* pieces = static_cast<Pieces*>(param);
        if (input->CallbackType != MemoryCallback) return TRUE;  // everything else: default behaviour
        if (pieces->next >= pieces->list.size()) return FALSE;  // no more regions
        const MemoryRange& piece = pieces->list[pieces->next++];
        output->MemoryBase = piece.base;
        output->MemorySize = static_cast<ULONG>(piece.size);
        return TRUE;
    }

    using WriteDumpFn = BOOL(WINAPI*)(HANDLE, DWORD, HANDLE, DWORD, void*, void*, void*);

    static WriteDumpFn resolve_write_dump() noexcept {
        static const WriteDumpFn fn = []() -> WriteDumpFn {
            HMODULE dbg = LoadLibraryA("dbghelp.dll");
            return dbg != nullptr ? reinterpret_cast<WriteDumpFn>(reinterpret_cast<void*>(GetProcAddress(dbg, "MiniDumpWriteDump")))
                                  : nullptr;
        }();
        return fn;
    }

    static bool write_dump(HANDLE process, DWORD pid, const Shared& r, std::vector<unsigned char>& user_buf) {
        const WriteDumpFn fn = resolve_write_dump();
        if (fn == nullptr || r.path[0] == '\0') return false;
        HANDLE file = CreateFileA(r.path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        // The real struct: MINIDUMP_EXCEPTION_INFORMATION is pack(4) on every arch, so a hand-rolled
        // 8-aligned copy shifts the pointer field and MiniDumpWriteDump fails with ERROR_NOACCESS.
        // ClientPointers: the EXCEPTION_POINTERS (and what they point to) live in the dumped process.
        MINIDUMP_EXCEPTION_INFORMATION ex{};
        ex.ThreadId = r.fault_thread;
        ex.ExceptionPointers = reinterpret_cast<PEXCEPTION_POINTERS>(r.info);
        ex.ClientPointers = TRUE;
        constexpr DWORD kWithThreadInfo = 0x00001000;
        constexpr DWORD kWithUnloadedModules = 0x00000020;
        MINIDUMP_USER_STREAM us{};
        MINIDUMP_USER_STREAM_INFORMATION usi{};
        if (r.user != 0 && r.user_size > 0 && r.user_size < (64u << 20)) {
            const size_t wanted = static_cast<size_t>(r.user_size);
            user_buf.resize(wanted);
            SIZE_T got = 0;
            if (ReadProcessMemory(process, reinterpret_cast<LPCVOID>(r.user), user_buf.data(), wanted, &got) &&
                got == wanted) {
                us.Type = kFaultRecordStream;
                us.BufferSize = static_cast<ULONG>(wanted);
                us.Buffer = user_buf.data();
                usi.UserStreamCount = 1;
                usi.UserStreamArray = &us;
            }
        }
        Pieces pieces;
        collect_pieces(process, r, pieces);
        MINIDUMP_CALLBACK_INFORMATION callback{};
        callback.CallbackRoutine = &memory_callback;
        callback.CallbackParam = &pieces;
        const bool ok = fn(process, pid, file, kWithThreadInfo | kWithUnloadedModules, r.info != 0 ? &ex : nullptr,
                           usi.UserStreamCount != 0 ? &usi : nullptr, pieces.list.empty() ? nullptr : &callback) != FALSE;
        if (!ok) std::fprintf(stderr, "[minidump] MiniDumpWriteDump failed: 0x%08lx\n", GetLastError());
        else if (!pieces.list.empty()) {
            std::fprintf(stderr, "[minidump] guest memory: %zu region(s), %llu KiB\n", pieces.list.size(),
                         static_cast<unsigned long long>(pieces.bytes >> 10));
        }
        LARGE_INTEGER size{};
        const bool nonempty = GetFileSizeEx(file, &size) && size.QuadPart > 0;
        CloseHandle(file);
        if (user_buf.capacity() > (1u << 20)) {
            std::vector<unsigned char>().swap(user_buf);
        } else {
            user_buf.clear();
        }
        return ok && nonempty;
    }

    static int helper_main(HANDLE mapping, HANDLE request, HANDLE done, HANDLE parent) {
        auto* r = static_cast<Shared*>(MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(Shared)));
        if (r == nullptr) return 2;
        // Warm dbghelp.dll before any fault arrives so dump latency stays minimal.
        (void)resolve_write_dump();
        const DWORD pid = GetProcessId(parent);
        HANDLE waits[2] = {parent, request};
        std::vector<unsigned char> user_buf;
        for (;;) {
            const DWORD w = WaitForMultipleObjects(2, waits, FALSE, INFINITE);
            if (w != WAIT_OBJECT_0 + 1) {
                UnmapViewOfFile(r);
                return 0;  // the parent exited (or the wait failed)
            }
            bool ok = true;
            if (r->what & kDoStacks) print_stacks(parent, pid, r->reason, r->fault_thread);
            if (r->what & kDoDump) ok = write_dump(parent, pid, *r, user_buf);
            r->ok = ok ? 1 : 0;
            SetEvent(done);
        }
    }
};

}  // namespace playgta6::guest::minidump
#endif
