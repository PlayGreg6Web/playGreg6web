// Windows only: a child process faults on a host null dereference; the dump writer (a helper
// process started up front) must produce a non-empty dump and tools/minidump_stack.py must print
// the fault. --locked: another thread holds the process heap lock during the dump (it must not
// freeze the process); --hang: the watchdog path prints every thread's stack and writes a dump
// without an exception stream. --region / --region-optout: a synthetic "guest stack" (committed
// pages followed by reserved ones) is registered through Writer::set_memory_provider; the dump must
// hold the committed bytes (read back with the minidump API) and none of the reserved tail, and
// nothing of it without the provider (--no-dump-guest-memory). The default mode also checks the
// guest memory planner of guest/minidump.h (stack part of each thread, register windows, caps).
#ifdef _WIN32
#include "guest/minidump.h"
#include "guest/minidump_writer.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using playgta6::guest::minidump::Writer;
namespace md = playgta6::guest::minidump;

static const char* g_dump_path = nullptr;
static int g_failures = 0;
#define CHECK(cond)                                                               \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                         \
        }                                                                         \
    } while (0)

static void test_planner() {
    constexpr uint64_t kBase = 0x100000000ull, kSize = 0x1000000000ull;  // arena space
    md::VaRange plan[64];
    md::GuestThreadRegs t{};
    t.stack_limit = 0x11e011000ull;
    t.stack_top = 0x11e111000ull;  // 1 MiB stack
    t.rsp = t.stack_top - 0x4000;
    md::GuestMemoryLimits limits;
    limits.register_windows = false;
    size_t n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    CHECK(n == 1 && plan[0].base == t.rsp && plan[0].size == 0x4000);

    t.rsp = t.stack_limit + 0x10;  // deep: the whole stack, clipped to its top
    n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    CHECK(n == 1 && plan[0].base == t.stack_limit && plan[0].base + plan[0].size == t.stack_top);

    t.rsp = t.stack_limit + 0x1000;
    limits.stack_cap = 0x2000;  // cap: the part nearest rsp
    n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    CHECK(n == 1 && plan[0].size == 0x2000 && plan[0].base == t.rsp);

    t.rsp = 0x10;  // rsp not on the stack (switched stack): the top page of the stack
    limits.stack_cap = 1ull << 20;
    n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    CHECK(n == 1 && plan[0].base + plan[0].size == t.stack_top);

    t.rsp = t.stack_top - 0x1000;  // register windows around heap pointers, merged when overlapping
    t.gpr[1] = 0x140000000ull;
    t.gpr[2] = 0x140008000ull;
    t.gpr[3] = 0x20;  // outside the arena space: ignored
    t.gpr[4] = ~0ull;
    limits = md::GuestMemoryLimits{};
    n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    CHECK(n == 2 && plan[0].base + plan[0].size == t.stack_top);
    CHECK(n == 2 && plan[1].base == 0x140000000ull - 0x10000 && plan[1].size == 0x20000 + 0x8000);

    limits.total_cap = 0x1000 + 0x2000;  // stacks first, windows get what is left
    n = md::plan_guest_memory(&t, 1, kBase, kSize, limits, plan, 64);
    uint64_t total = 0;
    for (size_t i = 0; i < n; ++i) total += plan[i].size;
    CHECK(total <= limits.total_cap && n >= 1 && plan[0].base + plan[0].size == t.stack_top);

    n = md::plan_guest_memory(&t, 1, kBase, kSize, md::GuestMemoryLimits{}, plan, 1);  // out full: the stack is kept
    CHECK(n == 1 && plan[0].base + plan[0].size == t.stack_top);
}

// Synthetic guest stack: committed pages followed by reserved ones. The parent reads its address
// from "<dump>.addr".
static constexpr size_t kCommitted = 1 << 20, kReserved = 2 << 20;
static uint8_t* g_region = nullptr;
static uint8_t pattern(size_t offset) { return static_cast<uint8_t>((offset * 31 + 7) >> 3); }

static size_t provide_region(Writer::MemoryRange* out, size_t max) {
    if (max < 1) return 0;
    out[0] = {reinterpret_cast<uint64_t>(g_region), kReserved};  // over-approximates: the tail is only reserved
    return 1;
}

static bool setup_region(const std::string& dump) {
    g_region = static_cast<uint8_t*>(VirtualAlloc(nullptr, kReserved, MEM_RESERVE, PAGE_NOACCESS));
    if (g_region == nullptr || VirtualAlloc(g_region, kCommitted, MEM_COMMIT, PAGE_READWRITE) == nullptr) return false;
    for (size_t i = 0; i < kCommitted; ++i) g_region[i] = pattern(i);
    std::ofstream(dump + ".addr") << reinterpret_cast<uint64_t>(g_region);
    return true;
}

struct MappedDump {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* base = nullptr;
    ~MappedDump() {
        if (base != nullptr) UnmapViewOfFile(base);
        if (map != nullptr) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    bool open(const std::string& path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        map = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map == nullptr) return false;
        base = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        return base != nullptr;
    }
};

// [region, region + len) as the dump's memory list holds it (MiniDumpReadDumpStream): 1 every page
// present with the right bytes, 0 no page present, -1 anything else.
static int region_in_dump(const MappedDump& dump, uint64_t region, size_t len) {
    using ReadFn = BOOL(WINAPI*)(PVOID, ULONG, PMINIDUMP_DIRECTORY*, PVOID*, ULONG*);
    HMODULE dbg = LoadLibraryA("dbghelp.dll");
    auto read = dbg != nullptr ? reinterpret_cast<ReadFn>(GetProcAddress(dbg, "MiniDumpReadDumpStream")) : nullptr;
    if (read == nullptr) return -1;
    PMINIDUMP_DIRECTORY dir = nullptr;
    PVOID stream = nullptr;
    ULONG stream_size = 0;
    if (!read(const_cast<uint8_t*>(dump.base), MemoryListStream, &dir, &stream, &stream_size)) return -1;
    const auto* list = static_cast<const MINIDUMP_MEMORY_LIST*>(stream);
    size_t present = 0;
    for (size_t off = 0; off < len; off += 4096) {
        const uint64_t va = region + off;
        for (ULONG i = 0; i < list->NumberOfMemoryRanges; ++i) {
            const MINIDUMP_MEMORY_DESCRIPTOR& d = list->MemoryRanges[i];
            if (va < d.StartOfMemoryRange || va + 4096 > d.StartOfMemoryRange + d.Memory.DataSize) continue;
            const uint8_t* bytes = dump.base + d.Memory.Rva + (va - d.StartOfMemoryRange);
            for (size_t k = 0; k < 4096; ++k) {
                if (bytes[k] != pattern(off + k)) return -1;
            }
            ++present;
            break;
        }
    }
    return present == len / 4096 ? 1 : present == 0 ? 0 : -1;
}

static LONG CALLBACK handler(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    Writer::dump(g_dump_path, info);
    TerminateProcess(GetCurrentProcess(), 77);
    return EXCEPTION_CONTINUE_SEARCH;
}

#pragma optimize("", off)
static void deliberate_null_deref(volatile int* p) { *p = 1; }
#pragma optimize("", on)

static const char kFaultJson[] = "{\"kind\": \"unknown_target\", \"thread\": 7, \"rip\": \"0x1400\", \"registers\": {\"rax\": \"0x1\"}, "
                                  "\"source\": {\"return_address\": \"0x2000\"}, \"recent_entries\": [{\"target\": \"0x3000\", \"name\": null, \"from\": \"0x2000\"}]}";

#pragma optimize("", off)
static void guest_fault_path(const char* path) {
    CONTEXT ctx;
    RtlCaptureContext(&ctx);
    Writer::dump_guest_fault(path, &ctx, kFaultJson);
}
#pragma optimize("", on)

// Holds the process heap lock (as any thread inside HeapAlloc does at an unlucky moment) until the
// dump is done. An in-process MiniDumpWriteDump suspends this thread with the lock held and then
// needs the heap itself: the whole process froze (empty dump, watchdog never ran, #663).
static volatile LONG g_dump_finished = 0;
static HANDLE g_locked = nullptr;
static DWORD WINAPI hold_heap_lock(void*) {
    HeapLock(GetProcessHeap());
    SetEvent(g_locked);
    while (g_dump_finished == 0) SwitchToThread();
    HeapUnlock(GetProcessHeap());
    return 0;
}

static LONG CALLBACK locked_handler(EXCEPTION_POINTERS* info) {
    if (info->ExceptionRecord->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) return EXCEPTION_CONTINUE_SEARCH;
    Writer::dump(g_dump_path, info);
    InterlockedExchange(&g_dump_finished, 1);
    TerminateProcess(GetCurrentProcess(), 77);
    return EXCEPTION_CONTINUE_SEARCH;
}

int main(int argc, char** argv) {
    if (const int helper = Writer::run_helper_if_requested(argc, argv); helper >= 0) return helper;
    if (argc >= 3 && std::strcmp(argv[1], "--child-locked") == 0) {
        g_dump_path = argv[2];
        if (!Writer::init()) return 3;
        g_locked = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        AddVectoredExceptionHandler(1, &locked_handler);
        HANDLE t = CreateThread(nullptr, 0, &hold_heap_lock, nullptr, 0, nullptr);
        if (t == nullptr || WaitForSingleObject(g_locked, 10000) != WAIT_OBJECT_0) return 5;
        deliberate_null_deref(nullptr);
        return 4;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--child-hang") == 0) {
        // Watchdog path: no exception, every thread's stack printed by the helper plus a dump.
        if (!Writer::init()) return 3;
        g_locked = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        HANDLE t = CreateThread(nullptr, 0, &hold_heap_lock, nullptr, 0, nullptr);
        if (t == nullptr || WaitForSingleObject(g_locked, 10000) != WAIT_OBJECT_0) return 5;
        const bool ok = Writer::dump_threads(argv[2], "test hang");
        InterlockedExchange(&g_dump_finished, 1);
        TerminateProcess(GetCurrentProcess(), ok ? 77 : 6);
        return 6;
    }
    if (argc >= 3 && (std::strcmp(argv[1], "--child-region") == 0 || std::strcmp(argv[1], "--child-region-optout") == 0)) {
        g_dump_path = argv[2];
        if (!Writer::init() || !setup_region(g_dump_path)) return 3;
        if (std::strcmp(argv[1], "--child-region") == 0) Writer::set_memory_provider(&provide_region);
        AddVectoredExceptionHandler(1, &handler);
        deliberate_null_deref(nullptr);
        return 4;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--child-guest") == 0) {
        // Exercise concurrent idempotent Writer::init() across threads before dumping.
        std::atomic<int> ok_count{0};
        std::vector<std::thread> init_threads;
        for (int i = 0; i < 4; ++i) {
            init_threads.emplace_back([&] {
                if (Writer::init()) ok_count.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& th : init_threads) th.join();
        if (ok_count.load() != 4) return 3;
        if (Writer::dump(nullptr, nullptr)) return 8;  // null path rejected cleanly
        guest_fault_path(argv[2]);
        if (Writer::dump(argv[2], nullptr)) return 9;  // second dump rejected cleanly
        return 77;
    }
    if (argc >= 3 && std::strcmp(argv[1], "--child") == 0) {
        g_dump_path = argv[2];
        if (!Writer::init()) return 3;
        AddVectoredExceptionHandler(1, &handler);
        deliberate_null_deref(nullptr);
        return 4;
    }
    char exe[MAX_PATH];
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    char tmp[MAX_PATH];
    GetTempPathA(MAX_PATH, tmp);
    const std::string dump = std::string(tmp) + "pg6_minidump_fault_test_" + std::to_string(GetCurrentProcessId()) + ".dmp";
    DeleteFileA(dump.c_str());
    const std::string mode = argc >= 2 ? argv[1] : "";
    const bool guest_mode = mode == "--guest";
    const bool locked_mode = mode == "--locked";
    const bool hang_mode = mode == "--hang";
    const bool region_mode = mode == "--region" || mode == "--region-optout";
    const char* child = guest_mode ? "--child-guest" : locked_mode ? "--child-locked" : hang_mode ? "--child-hang"
                        : mode == "--region" ? "--child-region" : mode == "--region-optout" ? "--child-region-optout" : "--child";
    if (mode.empty()) test_planner();
    std::string cmd = std::string("\"") + exe + "\" " + child + " \"" + dump + "\"";
    const std::string err_path = dump + ".stderr";
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE err = CreateFileA(err_path.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, CREATE_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = err;
    si.hStdError = err;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) return 1;
    CloseHandle(err);
    const bool exited = WaitForSingleObject(pi.hProcess, 60000) == WAIT_OBJECT_0;
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    if (!exited) TerminateProcess(pi.hProcess, 99);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    std::string child_err;
    {
        std::ifstream e(err_path, std::ios::binary);
        child_err.assign((std::istreambuf_iterator<char>(e)), std::istreambuf_iterator<char>());
    }
    if (!exited) {
        std::fprintf(stderr, "FAIL: child hung (the dump froze the process)\n%s\n", child_err.c_str());
        return 1;
    }
    if (hang_mode && (child_err.find("[hang-stack] test hang:") == std::string::npos ||
                      child_err.find("[hang-stack] thread ") == std::string::npos ||
                      child_err.find("test_minidump_fault.exe+0x") == std::string::npos)) {
        std::fprintf(stderr, "FAIL: no thread stacks printed:\n%s\n", child_err.c_str());
        return 1;
    }
    DeleteFileA(err_path.c_str());
    std::ifstream f(dump, std::ios::binary | std::ios::ate);
    const long long size = f ? static_cast<long long>(f.tellg()) : -1;
    char sig[4] = {};
    if (f && size >= 4) {
        f.seekg(0);
        f.read(sig, 4);
    }
    f.close();
    if (code != 77 || size <= 1024 || std::memcmp(sig, "MDMP", 4) != 0) {
        std::fprintf(stderr, "FAIL: child exit %lu, dump size %lld, sig %.4s\n", code, size, sig);
        return 1;
    }
    if (region_mode) {
        std::ifstream addr_file(dump + ".addr");
        uint64_t region = 0;
        addr_file >> region;
        CHECK(region != 0);
        MappedDump m;
        CHECK(m.open(dump));
        if (region != 0 && m.base != nullptr) {
            CHECK(region_in_dump(m, region, kCommitted) == (mode == "--region" ? 1 : 0));
            // The reserved tail is never in the dump, whatever the provider asked for.
            CHECK(region_in_dump(m, region + kCommitted, kReserved - kCommitted) == 0);
        }
        DeleteFileA((dump + ".addr").c_str());
    }
    const char* script = region_mode ? nullptr : std::getenv("PG6_MINIDUMP_STACK_PY");
    if (script != nullptr) {
        const std::string py = std::string("python -I \"") + script + "\" \"" + dump + "\"" + (hang_mode ? " --all-threads" : "") + " > \"" + dump + ".txt\"";
        if (std::system(py.c_str()) != 0) { std::fprintf(stderr, "FAIL: minidump_stack.py\n"); return 1; }
        std::ifstream t(dump + ".txt");
        std::string text((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
        const char* want = guest_mode ? "exception 0xe0475046" : hang_mode ? "thread " : "exception 0xc0000005";
        if (text.find(want) == std::string::npos || text.find("test_minidump_fault.exe+0x") == std::string::npos ||
            (guest_mode && (text.find("guest fault: kind=unknown_target") == std::string::npos ||
                            text.find("-> 0x3000") == std::string::npos))) {
            std::fprintf(stderr, "FAIL: stack output:\n%s\n", text.c_str());
            return 1;
        }
        DeleteFileA((dump + ".txt").c_str());
    }
    DeleteFileA(dump.c_str());
    if (g_failures != 0) return 1;
    std::puts("minidump fault test OK");
    return 0;
}
#else
int main() { return 0; }
#endif
