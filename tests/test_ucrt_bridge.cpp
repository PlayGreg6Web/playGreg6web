#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "os/guest_heap.h"
#include "os/guest_window.h"
#include "os/httpfs_mailbox.h"
#include "os/ucrt_bridge.h"
#include "os/ucrt_ext.h"
#include "os/vmem.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"

namespace {

bool default_guest_heap_owns_host(const void* host) {
    playgta6::os::GuestHeap& heap = playgta6::os::default_guest_heap();
    return heap.to_guest(host) != 0 && heap.arena().query(heap.to_guest(host)).state ==
                                           playgta6::os::MemState::Commit;
}

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_ucrt_bridge.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;

// Heap-allocated copy of an export name so GetProcAddress never mistakes a low
// static-data address on Wasm64 for an ordinal (MAKEINTRESOURCE).
struct HeapName {
    std::unique_ptr<char[]> chars;
    operator const char*() const { return chars.get(); }
};

HeapName heap_name(const char* literal) {
    const size_t len = std::strlen(literal) + 1;
    HeapName out{std::make_unique<char[]>(len)};
    std::memcpy(out.chars.get(), literal, len);
    return out;
}

int32_t call_vsprintf(uint64_t opts, char* buf, size_t cap, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vsprintf(opts, buf, cap, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vsprintf_s(uint64_t opts, char* buf, size_t cap, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vsprintf_s(opts, buf, cap, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vswprintf(uint64_t opts, uint16_t* buf, size_t cap, const uint16_t* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vswprintf(opts, buf, cap, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vsnwprintf_s(uint64_t opts,
                          uint16_t* buf,
                          size_t cap,
                          size_t max_count,
                          const uint16_t* fmt,
                          ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc =
        pg6_crt_stdio_common_vsnwprintf_s(opts, buf, cap, max_count, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vsscanf(const char* input, size_t len, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vsscanf(0, input, len, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vswscanf(const uint16_t* input, size_t len, const uint16_t* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vswscanf(0, input, len, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

int32_t call_vfprintf(FILE* stream, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const int32_t rc = pg6_crt_stdio_common_vfprintf(0, stream, fmt, nullptr, ap);
    va_end(ap);
    return rc;
}

std::vector<uint16_t> u16_lit(const char* ascii) {
    std::vector<uint16_t> v;
    while (*ascii != '\0') {
        v.push_back(static_cast<uint16_t>(static_cast<uint8_t>(*ascii++)));
    }
    v.push_back(0);
    return v;
}

// ---------------------------------------------------------------------------
// 1. Registration & Win32ModuleRegistry GetProcAddress verification (186 symbols / 12 DLLs)
// ---------------------------------------------------------------------------

void test_registration_and_lookup() {
    const uint32_t count1 = pg6_ucrt_register_all();
    CHECK(count1 == 186u);
    CHECK(pg6_ucrt_register_all() == 186u);  // idempotent

    size_t table_count = 0;
    const Pg6UcrtExport* table = pg6_ucrt_export_table(&table_count);
    CHECK(table != nullptr);
    CHECK(table_count == 186u);

    std::map<std::string, size_t> per_dll;
    std::set<std::string> seen;

    for (size_t i = 0; i < table_count; ++i) {
        const Pg6UcrtExport& e = table[i];
        CHECK(e.module != nullptr && e.name != nullptr && e.symbol != nullptr);
        CHECK(e.address != 0);
        CHECK(std::strncmp(e.symbol, "pg6_crt_", 8) == 0);
        CHECK(seen.insert(std::string(e.module) + "!" + e.name).second);
        ++per_dll[e.module];

        const Handle mod = GetModuleHandleA(e.module);
        CHECK(mod != kNullHandle);
        CHECK(GetProcAddress(mod, heap_name(e.name)) == e.address);
        CHECK(GetProcAddressByName(mod, e.name) == e.address);
        CHECK(resolve_import(e.module, e.name) == e.address);
    }

    CHECK(per_dll.size() == 12u);
    CHECK(per_dll["api-ms-win-crt-convert-l1-1-0.dll"] == 12u);
    CHECK(per_dll["api-ms-win-crt-filesystem-l1-1-0.dll"] == 4u);
    CHECK(per_dll["api-ms-win-crt-heap-l1-1-0.dll"] == 5u);
    CHECK(per_dll["api-ms-win-crt-locale-l1-1-0.dll"] == 2u);
    CHECK(per_dll["api-ms-win-crt-math-l1-1-0.dll"] == 41u);
    CHECK(per_dll["api-ms-win-crt-runtime-l1-1-0.dll"] == 25u);
    CHECK(per_dll["api-ms-win-crt-stdio-l1-1-0.dll"] == 29u);
    CHECK(per_dll["api-ms-win-crt-string-l1-1-0.dll"] == 31u);
    CHECK(per_dll["api-ms-win-crt-time-l1-1-0.dll"] == 9u);
    CHECK(per_dll["api-ms-win-crt-utility-l1-1-0.dll"] == 4u);
    CHECK(per_dll["VCRUNTIME140.dll"] == 23u);
    CHECK(per_dll["VCRUNTIME140_1.dll"] == 1u);

    // Fallback via ucrtbase.dll works as well.
    const Handle ucrt = GetModuleHandleA("ucrtbase.dll");
    CHECK(ucrt != kNullHandle);
    CHECK(GetProcAddress(ucrt, heap_name("malloc")) == proc_address(&pg6_crt_malloc));
    CHECK(GetProcAddress(ucrt, heap_name("_initterm")) == proc_address(&pg6_crt_initterm));
}

// ---------------------------------------------------------------------------
// 2. Runtime startup: _initterm, _initterm_e, onexit table, errno, exit hooks
// ---------------------------------------------------------------------------

std::vector<int> g_call_log;

void init_step_1() { g_call_log.push_back(1); }
void init_step_2() { g_call_log.push_back(2); }
int32_t init_e_ok() {
    g_call_log.push_back(10);
    return 0;
}
int32_t init_e_fail() {
    g_call_log.push_back(20);
    return 77;
}
int32_t init_e_unreached() {
    g_call_log.push_back(30);
    return 0;
}
int32_t onexit_a() {
    g_call_log.push_back(101);
    return 0;
}
int32_t onexit_b() {
    g_call_log.push_back(102);
    return 0;
}
void atexit_cb_1() { g_call_log.push_back(201); }
void atexit_cb_2() { g_call_log.push_back(202); }

int32_t g_hook_code = -1;
int32_t g_hook_kind = -1;
int32_t g_hook_hits = 0;

void test_exit_hook(int32_t code, int32_t kind) {
    g_hook_code = code;
    g_hook_kind = kind;
    ++g_hook_hits;
}

int32_t g_purecall_hits = 0;
void test_purecall_handler() { ++g_purecall_hits; }

void test_runtime_lifecycle() {
    pg6_crt_reset_runtime_state();
    g_call_log.clear();

    Pg6CrtPvfv init_list[] = {nullptr, &init_step_1, nullptr, &init_step_2};
    pg6_crt_initterm(init_list, init_list + 4);
    CHECK(g_call_log.size() == 2u && g_call_log[0] == 1 && g_call_log[1] == 2);

    g_call_log.clear();
    Pg6CrtPifv init_e_list[] = {&init_e_ok, nullptr, &init_e_fail, &init_e_unreached};
    CHECK(pg6_crt_initterm_e(init_e_list, init_e_list + 4) == 77);
    CHECK(g_call_log.size() == 2u && g_call_log[0] == 10 && g_call_log[1] == 20);

    // Onexit table initialization, registration (>32 growth test), LIFO execution.
    Pg6CrtOnexitTable tbl{};
    CHECK(pg6_crt_initialize_onexit_table(&tbl) == 0);
    CHECK(tbl.first != nullptr && tbl.last == tbl.first && tbl.end > tbl.first);
    CHECK(pg6_crt_register_onexit_function(&tbl, &onexit_a) == 0);
    CHECK(pg6_crt_register_onexit_function(&tbl, &onexit_b) == 0);
    // Grow beyond initial capacity of 32.
    for (int i = 0; i < 40; ++i) {
        CHECK(pg6_crt_register_onexit_function(&tbl, nullptr) == 0);
    }
    g_call_log.clear();
    CHECK(pg6_crt_execute_onexit_table(&tbl) == 0);
    CHECK(g_call_log.size() == 2u && g_call_log[0] == 102 && g_call_log[1] == 101);

    // errno helpers.
    CHECK(pg6_crt_set_errno(42) == 0);
    CHECK(*pg6_crt_errno() == 42);
    int32_t err_val = 0;
    CHECK(pg6_crt_get_errno(&err_val) == 0 && err_val == 42);
    CHECK(pg6_crt_get_errno(nullptr) == PG6_CRT_EINVAL);

    // argc/argv/command line.
    CHECK(*pg6_crt_p___argc() == 1);
    {
        // argv is an array of guest VAs in guest memory.
        playgta6::os::GuestHeap& heap = playgta6::os::default_guest_heap();
        char** argv_va = *pg6_crt_p___argv();
        CHECK(argv_va != nullptr);
        const auto* argv_host = reinterpret_cast<const uint64_t*>(
            heap.to_host(reinterpret_cast<uintptr_t>(argv_va)));
        CHECK(argv_host != nullptr && argv_host[0] != 0 && argv_host[1] == 0);
        CHECK(heap.owns(argv_host[0]));
        CHECK(std::strcmp(reinterpret_cast<const char*>(heap.to_host(argv_host[0])),
                          "game_scarlett_master.exe") == 0);
    }
    CHECK(pg6_crt_get_narrow_winmain_command_line() != nullptr);
    CHECK(default_guest_heap_owns_host(pg6_crt_get_narrow_winmain_command_line()));
    CHECK(pg6_crt_configure_narrow_argv(1) == 0);
    CHECK(pg6_crt_initialize_narrow_environment() == 0);

    // Safe non-crashing exit / abort / terminate / purecall hooks.
    g_hook_hits = 0;
    pg6_crt_set_exit_hook(&test_exit_hook);
    g_call_log.clear();
    CHECK(pg6_crt_crt_atexit(&atexit_cb_1) == 0);
    CHECK(pg6_crt_crt_atexit(&atexit_cb_2) == 0);
    pg6_crt_exit(5);
    CHECK(pg6_crt_get_last_exit_code() == 5);
    CHECK(g_hook_hits == 1 && g_hook_code == 5 && g_hook_kind == PG6_CRT_EXIT_NORMAL);
    CHECK(g_call_log.size() == 2u && g_call_log[0] == 202 && g_call_log[1] == 201);

    pg6_crt__exit(9);
    CHECK(g_hook_hits == 2 && g_hook_code == 9 && g_hook_kind == PG6_CRT_EXIT_QUICK);
    pg6_crt_abort();
    CHECK(g_hook_hits == 3 && g_hook_kind == PG6_CRT_EXIT_ABORT);
    pg6_crt_terminate();
    CHECK(g_hook_hits == 4 && g_hook_kind == PG6_CRT_EXIT_TERMINATE);
    pg6_crt_std_terminate();
    CHECK(g_hook_hits == 5 && g_hook_kind == PG6_CRT_EXIT_TERMINATE);
    pg6_crt_invalid_parameter_noinfo();
    CHECK(g_hook_hits == 6 && g_hook_kind == PG6_CRT_EXIT_INVALID_PARAM);

    g_purecall_hits = 0;
    CHECK(pg6_crt_set_purecall_handler(&test_purecall_handler) == nullptr);
    pg6_crt_purecall();
    CHECK(g_purecall_hits == 1);
    pg6_crt_reset_runtime_state();
}

// ---------------------------------------------------------------------------
// 3. Heap, Convert, Locale
// ---------------------------------------------------------------------------

void test_heap_convert_locale() {
    void* p = pg6_crt_malloc(64);
    CHECK(p != nullptr);
    CHECK(default_guest_heap_owns_host(p));  // the CRT heap lives in the guest address space
    pg6_crt_memset(p, 0x5A, 64);
    p = pg6_crt_realloc(p, 128);
    CHECK(p != nullptr);
    CHECK(static_cast<uint8_t*>(p)[0] == 0x5A && static_cast<uint8_t*>(p)[63] == 0x5A);
    pg6_crt_free(p);

    auto* z = static_cast<uint32_t*>(pg6_crt_calloc(16, sizeof(uint32_t)));
    CHECK(z != nullptr);
    for (int i = 0; i < 16; ++i) {
        CHECK(z[i] == 0u);
    }
    pg6_crt_free(z);

    CHECK(pg6_crt_set_new_mode(1) == 0);
    CHECK(pg6_crt_set_new_mode(0) == 1);

    // Convert.
    char buf[64];
    CHECK(std::strcmp(pg6_crt_itoa(-12345, buf, 10), "-12345") == 0);
    CHECK(std::strcmp(pg6_crt_itoa(255, buf, 16), "ff") == 0);
    CHECK(std::strcmp(pg6_crt_itoa(0, buf, 10), "0") == 0);
    CHECK(pg6_crt_atoi("  -42") == -42);
    CHECK(pg6_crt_atoll("9000000000000") == 9000000000000LL);
    CHECK(std::fabs(pg6_crt_atof("3.125") - 3.125) < 1e-12);

    char* end = nullptr;
    CHECK(pg6_crt_strtol("0x1A!", &end, 16) == 26 && end != nullptr && *end == '!');
    CHECK(pg6_crt_strtoul("4294967295", &end, 10) == 4294967295u);
    CHECK(pg6_crt_strtoll("-9223372036854775807", &end, 10) == -9223372036854775807LL);
    CHECK(pg6_crt_strtoull("18446744073709551615", &end, 10) == 18446744073709551615ULL);
    CHECK(pg6_crt_strtoi64("-10000000000", &end, 10) == -10000000000LL);
    CHECK(pg6_crt_strtoui64("10000000000", &end, 10) == 10000000000ULL);
    CHECK(std::fabs(pg6_crt_strtod("2.5e2", &end) - 250.0) < 1e-9);
    CHECK(std::fabs(pg6_crt_strtof("1.25f", &end) - 1.25f) < 1e-6f);

    // Locale.
    CHECK(pg6_crt_configthreadlocale(0) == 2);
    CHECK(pg6_crt_configthreadlocale(1) == 2);
    CHECK(pg6_crt_configthreadlocale(2) == 1);
    Pg6CrtLconv* lc = pg6_crt_localeconv();
    CHECK(lc != nullptr && lc->decimal_point != nullptr && lc->decimal_point[0] == '.');
}

// ---------------------------------------------------------------------------
// 4. Math (trig, exp/log/pow, _dtest, _fdtest, _fdsign)
// ---------------------------------------------------------------------------

void test_math() {
    CHECK(std::fabs(pg6_crt_sin(0.0)) < 1e-12);
    CHECK(std::fabs(pg6_crt_cos(0.0) - 1.0) < 1e-12);
    CHECK(std::fabs(pg6_crt_tan(0.0)) < 1e-12);
    CHECK(std::fabs(pg6_crt_pow(2.0, 10.0) - 1024.0) < 1e-9);
    CHECK(std::fabs(pg6_crt_powf(3.0f, 3.0f) - 27.0f) < 1e-5f);
    CHECK(std::fabs(pg6_crt_exp2(8.0) - 256.0) < 1e-9);
    CHECK(std::fabs(pg6_crt_log2(256.0) - 8.0) < 1e-9);
    CHECK(std::fabs(pg6_crt_cbrtf(27.0f) - 3.0f) < 1e-5f);
    CHECK(pg6_crt_ceilf(2.1f) == 3.0f);
    CHECK(pg6_crt_lroundf(2.6f) == 3);
    CHECK(std::fabs(pg6_crt_fmod(5.5, 2.0) - 1.5) < 1e-12);
    CHECK(std::fabs(pg6_crt_remainderf(5.5f, 2.0f) - (-0.5f)) < 1e-5f);

    double ipart = 0.0;
    CHECK(std::fabs(pg6_crt_modf(3.75, &ipart) - 0.75) < 1e-12 && ipart == 3.0);

    const double d_zero = 0.0;
    const double d_norm = 42.0;
    const double d_inf = std::numeric_limits<double>::infinity();
    const double d_nan = std::numeric_limits<double>::quiet_NaN();
    const double d_sub = std::numeric_limits<double>::denorm_min();
    CHECK(pg6_crt_dtest(&d_zero) == PG6_CRT_FP_ZERO);
    CHECK(pg6_crt_dtest(&d_norm) == PG6_CRT_FP_FINITE);
    CHECK(pg6_crt_dtest(&d_inf) == PG6_CRT_FP_INF);
    CHECK(pg6_crt_dtest(&d_nan) == PG6_CRT_FP_NAN);
    CHECK(pg6_crt_dtest(&d_sub) == PG6_CRT_FP_DENORM);

    const float f_neg_zero = -0.0f;
    const float f_pos = 1.0f;
    const float f_inf = -std::numeric_limits<float>::infinity();
    CHECK(pg6_crt_fdsign(f_neg_zero) != 0);
    CHECK(pg6_crt_fdsign(f_pos) == 0);
    CHECK(pg6_crt_fdtest(&f_inf) == PG6_CRT_FP_INF);
    CHECK(pg6_crt_nextafterf(1.0f, 2.0f) > 1.0f);
    CHECK(pg6_crt_nexttowardf(1.0f, 2.0) > 1.0f);
}

// ---------------------------------------------------------------------------
// 5. Strings (narrow, secure *_s, UTF-16 uint16_t*) & VCRUNTIME mem* ops
// ---------------------------------------------------------------------------

void test_strings_and_memory() {
    CHECK(pg6_crt_stricmp("ViceCity", "vicecity") == 0);
    CHECK(pg6_crt_strnicmp("ViceCity", "VICE_99", 4) == 0);
    CHECK(pg6_crt_stricmp("abc", "abd") < 0);

    char sbuf[16];
    CHECK(pg6_crt_strcpy_s(sbuf, sizeof(sbuf), "hello") == 0);
    CHECK(pg6_crt_strcat_s(sbuf, sizeof(sbuf), " world") == 0);
    CHECK(pg6_crt_strcmp(sbuf, "hello world") == 0);
    CHECK(pg6_crt_strcpy_s(sbuf, 4, "overflow") == PG6_CRT_ERANGE);
    CHECK(sbuf[0] == '\0');

    CHECK(pg6_crt_strncpy_s(sbuf, 5, "abcdefgh", PG6_CRT_TRUNCATE) == PG6_CRT_STRUNCATE);
    CHECK(pg6_crt_strcmp(sbuf, "abcd") == 0);

    char tok_buf[] = "a,b;c";
    char* ctx = nullptr;
    CHECK(pg6_crt_strcmp(pg6_crt_strtok_s(tok_buf, ",;", &ctx), "a") == 0);
    CHECK(pg6_crt_strcmp(pg6_crt_strtok_s(nullptr, ",;", &ctx), "b") == 0);
    CHECK(pg6_crt_strcmp(pg6_crt_strtok_s(nullptr, ",;", &ctx), "c") == 0);
    CHECK(pg6_crt_strtok_s(nullptr, ",;", &ctx) == nullptr);

    // UTF-16 wide strings.
    const auto w_hello = u16_lit("Hello");
    const auto w_HELLO = u16_lit("HELLO");
    const auto w_world = u16_lit(" World");
    CHECK(pg6_crt_wcslen(w_hello.data()) == 5u);
    CHECK(pg6_crt_wcscmp(w_hello.data(), w_hello.data()) == 0);
    CHECK(pg6_crt_wcscmp(w_hello.data(), w_HELLO.data()) > 0);
    CHECK(pg6_crt_wcsicoll(w_hello.data(), w_HELLO.data()) == 0);
    CHECK(pg6_crt_wcsnicmp(w_hello.data(), w_HELLO.data(), 5) == 0);

    uint16_t wdst[32] = {};
    pg6_crt_wcsncpy(wdst, w_hello.data(), 32);
    CHECK(pg6_crt_wcscat_s(wdst, 32, w_world.data()) == 0);
    CHECK(pg6_crt_wcslen(wdst) == 11u);
    uint16_t* last_l = pg6_crt_wcsrchr(wdst, static_cast<uint16_t>('l'));
    CHECK(last_l != nullptr && (last_l - wdst) == 9);

    // VCRUNTIME memory primitives (including overlapping memmove).
    uint8_t mem[16];
    for (uint8_t i = 0; i < 16; ++i) {
        mem[i] = i;
    }
    pg6_crt_memmove(mem + 4, mem, 8);
    CHECK(mem[4] == 0 && mem[11] == 7);
    uint8_t copy[8] = {};
    pg6_crt_memcpy(copy, mem + 4, 8);
    CHECK(pg6_crt_memcmp(copy, mem + 4, 8) == 0);
    CHECK(pg6_crt_memchr(copy, 5, 8) == copy + 5);
    CHECK(pg6_crt_strstr("playgta6web", "gta6") != nullptr);
    CHECK(*pg6_crt_strchr("playgta6web", '6') == '6');
    CHECK(*pg6_crt_strrchr("abca", 'a') == 'a');

    // VCRUNTIME C++ exception & type_info helpers.
    // `what` holds guest VAs (the struct lives in guest memory), so the source string is a guest
    // heap block and the copy is checked through the guest translation.
    playgta6::os::GuestHeap& gheap = playgta6::os::default_guest_heap();
    char* boom = playgta6::os::guest_crt::strdup("boom");
    CHECK(boom != nullptr);
    Pg6CrtStdExceptionData ex_src{
        reinterpret_cast<const char*>(static_cast<uintptr_t>(gheap.to_guest(boom))), 1};
    Pg6CrtStdExceptionData ex_dst{nullptr, 0};
    pg6_crt_std_exception_copy(&ex_src, &ex_dst);
    CHECK(ex_dst.do_free == 1 && ex_dst.what != nullptr && ex_dst.what != ex_src.what);
    CHECK(std::strcmp(reinterpret_cast<const char*>(
                          gheap.to_host(reinterpret_cast<uintptr_t>(ex_dst.what))),
                      "boom") == 0);
    pg6_crt_std_exception_destroy(&ex_dst);
    playgta6::os::guest_crt::free(boom);
    CHECK(ex_dst.what == nullptr && ex_dst.do_free == 0);

    struct FakeTypeInfo {
        const char* undec;
        char dec[16];
    };
    FakeTypeInfo ti_a{nullptr, ".?AVFoo@@"};
    FakeTypeInfo ti_b{nullptr, ".?AVFoo@@"};
    FakeTypeInfo ti_c{nullptr, ".?AVBar@@"};
    CHECK(pg6_crt_std_type_info_compare(reinterpret_cast<const Pg6CrtStdTypeInfoData*>(&ti_a),
                                        reinterpret_cast<const Pg6CrtStdTypeInfoData*>(&ti_b)) ==
          0);
    CHECK(pg6_crt_std_type_info_compare(reinterpret_cast<const Pg6CrtStdTypeInfoData*>(&ti_a),
                                        reinterpret_cast<const Pg6CrtStdTypeInfoData*>(&ti_c)) > 0);
}

// ---------------------------------------------------------------------------
// 6. Stdio formatting, scanning, and file I/O
// ---------------------------------------------------------------------------

void test_stdio() {
    CHECK(pg6_crt_acrt_iob_func(0) == stdin);
    CHECK(pg6_crt_acrt_iob_func(1) == stdout);
    CHECK(pg6_crt_acrt_iob_func(2) == stderr);
    CHECK(pg6_crt_acrt_iob_func(3) == nullptr);

    char out[64] = {};
    CHECK(call_vsprintf(0x2, out, sizeof(out), "val=%d hex=%x", 42, 0xAB) == 13);
    CHECK(std::strcmp(out, "val=42 hex=ab") == 0);
    CHECK(call_vsprintf_s(0, out, 4, "too long") == -1);
    CHECK(out[0] == '\0');

    int a = 0;
    int b = 0;
    CHECK(call_vsscanf("12 34", 5, "%d %d", &a, &b) == 2 && a == 12 && b == 34);

    // Wide printf / scanf via UTF-16.
    const auto wfmt = u16_lit("n=%d s=%s");
    const auto warg = u16_lit("GTA6");
    uint16_t wout[64] = {};
    const int32_t wn = call_vswprintf(0x2, wout, 64, wfmt.data(), 2026, warg.data());
    CHECK(wn == 13);
    CHECK(pg6_crt_wcscmp(wout, u16_lit("n=2026 s=GTA6").data()) == 0);

    uint16_t wtrunc[6] = {};
    CHECK(call_vsnwprintf_s(0, wtrunc, 6, PG6_CRT_TRUNCATE, wfmt.data(), 2026, warg.data()) == -1);
    CHECK(pg6_crt_wcscmp(wtrunc, u16_lit("n=202").data()) == 0);

    int wx = 0;
    int wy = 0;
    const auto win = u16_lit("77 88");
    const auto wsfmt = u16_lit("%d %d");
    CHECK(call_vswscanf(win.data(), 5, wsfmt.data(), &wx, &wy) == 2 && wx == 77 && wy == 88);

    // File round-trip with sandboxed fopen/_wfopen/_wstat64/_fseeki64/fgetpos/fsetpos/remove.
    clear_userdata_overlay();
    pg6_crt_reset_runtime_state();

    // Writing outside /userdata (e.g. relative at read-only game root) must be rejected.
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_fopen("pg6_ucrt_test_tmp.bin", "wb") == nullptr);
    CHECK(*pg6_crt_errno() == PG6_CRT_EACCES);

    const char* tmp_name = "/userdata/pg6_ucrt_test_tmp.bin";
    FILE* f = pg6_crt_fopen(tmp_name, "wb");
    CHECK(f != nullptr);
    if (f != nullptr) {
        pg6_crt_lock_file(f);
        const char payload[] = "PlayGTA6Web";
        CHECK(pg6_crt_fwrite(payload, 1, 11, f) == 11u);
        pg6_crt_unlock_file(f);
        CHECK(pg6_crt_fclose(f) == 0);
    }

    const auto wtmp = u16_lit(tmp_name);
    Pg6CrtStat64 st{};
    CHECK(pg6_crt_wstat64(wtmp.data(), &st) == 0);
    CHECK(st.st_size == 11);

    FILE* rf = pg6_crt_wfopen(wtmp.data(), u16_lit("rb").data());
    CHECK(rf != nullptr);
    if (rf != nullptr) {
        CHECK(pg6_crt_fseeki64(rf, 4, SEEK_SET) == 0);
        int64_t pos = 0;
        CHECK(pg6_crt_fgetpos(rf, &pos) == 0 && pos == 4);
        char part[5] = {};
        CHECK(pg6_crt_fread(part, 1, 4, rf) == 4u);
        CHECK(std::strcmp(part, "GTA6") == 0);
        CHECK(pg6_crt_fsetpos(rf, &pos) == 0);
        CHECK(pg6_crt_fgetc(rf) == 'G');
        CHECK(pg6_crt_ungetc('G', rf) == 'G');
        CHECK(pg6_crt_ftell(rf) == 4);
        CHECK(pg6_crt_fgetc(rf) == 'G');
        CHECK(pg6_crt_fclose(rf) == 0);
    }
    CHECK(pg6_crt_remove(tmp_name) == 0);
    CHECK(pg6_crt_wstat64(wtmp.data(), &st) == -1 && *pg6_crt_errno() == PG6_CRT_ENOENT);
}

void test_sandboxed_stdio_and_fs() {
    clear_userdata_overlay();
    pg6_crt_reset_runtime_state();

    // 1. Virtual CWD starts at G:\ and _wgetcwd(nullptr, 0) allocates from the guest heap.
    uint16_t* dyn_cwd = pg6_crt_wgetcwd(nullptr, 0);
    CHECK(dyn_cwd != nullptr);
    if (dyn_cwd != nullptr) {
        CHECK(default_guest_heap_owns_host(dyn_cwd));
        CHECK(pg6_crt_wcscmp(dyn_cwd, u16_lit("G:\\").data()) == 0);
        pg6_crt_free(dyn_cwd);
    }
    uint16_t tiny_buf[2] = {};
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wgetcwd(tiny_buf, 2) == nullptr && *pg6_crt_errno() == PG6_CRT_ERANGE);

    // 2. /userdata directory creation, _wchdir, relative _fsopen/_wfsopen, append, _wrename, _wremove, _wrmdir.
    CHECK(userdata_create_directory("/userdata/saves") == ERROR_SUCCESS);
    CHECK(pg6_crt_wchdir(u16_lit("G:\\userdata\\saves").data()) == 0);
    uint16_t cwd_buf[64] = {};
    CHECK(pg6_crt_wgetcwd(cwd_buf, 64) == cwd_buf);
    CHECK(pg6_crt_wcscmp(cwd_buf, u16_lit("G:\\userdata\\saves").data()) == 0);

    FILE* sf = pg6_crt_fsopen("slot0.txt", "wb", 0x40);
    CHECK(sf != nullptr);
    if (sf != nullptr) {
        CHECK(pg6_crt_fputs("Vice", sf) == 0);
        CHECK(pg6_crt_fputwc('!', sf) == '!');
        CHECK(pg6_crt_fflush(sf) == 0);
        CHECK(pg6_crt_fclose(sf) == 0);
    }
    CHECK(userdata_file_exists("/userdata/saves/slot0.txt"));

    // Exclusive create "wbx" fails with EEXIST on existing file.
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_fopen("slot0.txt", "wbx") == nullptr && *pg6_crt_errno() == PG6_CRT_EEXIST);

    // Append mode via _wfsopen.
    FILE* af = pg6_crt_wfsopen(u16_lit("slot0.txt").data(), u16_lit("a+b").data(), 0x40);
    CHECK(af != nullptr);
    if (af != nullptr) {
        CHECK(pg6_crt_fwrite("City", 1, 4, af) == 4u);
        pg6_crt_rewind(af);
        char text[16] = {};
        CHECK(pg6_crt_fread(text, 1, 9, af) == 9u);
        CHECK(std::strcmp(text, "Vice!City") == 0);
        CHECK(pg6_crt_fclose(af) == 0);
    }

    // _wrename within /userdata.
    CHECK(pg6_crt_wrename(u16_lit("slot0.txt").data(), u16_lit("slot1.txt").data()) == 0);
    CHECK(!userdata_file_exists("/userdata/saves/slot0.txt"));
    CHECK(userdata_file_exists("/userdata/saves/slot1.txt"));

    // Non-empty directory cannot be removed; after _wremove it can.
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wrmdir(u16_lit("/userdata/saves").data()) == -1);
    CHECK(*pg6_crt_errno() == PG6_CRT_ENOTEMPTY);

    CHECK(pg6_crt_wremove(u16_lit("slot1.txt").data()) == 0);
    CHECK(pg6_crt_wchdir(u16_lit("..").data()) == 0);
    CHECK(pg6_crt_wgetcwd(cwd_buf, 64) == cwd_buf);
    CHECK(pg6_crt_wcscmp(cwd_buf, u16_lit("G:\\userdata").data()) == 0);
    CHECK(pg6_crt_wrmdir(u16_lit("saves").data()) == 0);
    CHECK(pg6_crt_wchdir(u16_lit("G:\\").data()) == 0);

    // 3. Host filesystem escapes are rejected cleanly and never touch the host OS.
    const char* escape_paths[] = {
        "../../pg6_must_never_exist.bin",
        "/userdata/../../pg6_must_never_exist.bin",
        "G:\\userdata\\..\\..\\pg6_must_never_exist.bin",
        "\\\\server\\share\\file.bin",
        "\\\\?\\UNC\\server\\share\\file.bin",
        "C:\\pg6_must_never_exist.bin",
        "/etc/pg6_must_never_exist.bin",
    };
    for (const char* bad : escape_paths) {
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_fopen(bad, "wb") == nullptr);
        CHECK(*pg6_crt_errno() == PG6_CRT_EACCES);
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_remove(bad) == -1);
        CHECK(*pg6_crt_errno() == PG6_CRT_EACCES);
    }
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_fopen("C:\\Windows\\System32\\cmd.exe", "rb") == nullptr);
    CHECK(*pg6_crt_errno() == PG6_CRT_ENOENT);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wchdir(u16_lit("..").data()) == -1 && *pg6_crt_errno() == PG6_CRT_EACCES);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wchdir(u16_lit("C:\\Windows").data()) == -1 && *pg6_crt_errno() == PG6_CRT_ENOENT);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wrmdir(u16_lit("/userdata").data()) == -1 && *pg6_crt_errno() == PG6_CRT_EACCES);

    // Rename crossing out of /userdata into game root is rejected.
    FILE* tmpf = pg6_crt_fopen("/userdata/stay.bin", "wb");
    CHECK(tmpf != nullptr);
    if (tmpf != nullptr) {
        CHECK(pg6_crt_fclose(tmpf) == 0);
    }
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wrename(u16_lit("/userdata/stay.bin").data(),
                          u16_lit("G:\\escaped.bin").data()) == -1);
    CHECK(*pg6_crt_errno() == PG6_CRT_EACCES);
    CHECK(pg6_crt_remove("/userdata/stay.bin") == 0);

    // 4. Read-only game root via HttpfsMailboxClient: reads succeed, writes/deletes/renames fail.
    const std::string asset_data = "GTA6_GAME_ASSET_DATA";
    playgta6::os::HttpfsDirectBackend backend{};
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "common/data/config.txt" ? 1 : -1;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 1 || offset >= asset_data.size()) {
            return 0;
        }
        const size_t avail = std::min<size_t>(len, asset_data.size() - static_cast<size_t>(offset));
        std::memcpy(dst, asset_data.data() + offset, avail);
        return static_cast<int64_t>(avail);
    };
    backend.close = [](int32_t) -> bool { return true; };

    playgta6::os::HttpfsMailboxClient client(std::move(backend));
    set_httpfs_client(&client);

    Pg6CrtStat64 gst{};
    CHECK(pg6_crt_wstat64(u16_lit("G:\\common\\data\\config.txt").data(), &gst) == 0);
    CHECK(gst.st_size == static_cast<int64_t>(asset_data.size()));

    FILE* gf = pg6_crt_fopen("G:\\common\\data\\config.txt", "rb");
    CHECK(gf != nullptr);
    if (gf != nullptr) {
        char buf[32] = {};
        CHECK(pg6_crt_fread(buf, 1, asset_data.size(), gf) == asset_data.size());
        CHECK(std::strcmp(buf, asset_data.c_str()) == 0);
        // Writing to a read-only stream fails with EBADF.
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_fwrite("X", 1, 1, gf) == 0 && *pg6_crt_errno() == PG6_CRT_EBADF);
        CHECK(pg6_crt_fclose(gf) == 0);
    }

    // Write/update/remove/rename/rmdir on read-only game root are all rejected with EACCES.
    for (const char* wmode : {"wb", "r+b", "w+b", "ab", "a+b"}) {
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_fopen("G:\\common\\data\\config.txt", wmode) == nullptr);
        CHECK(*pg6_crt_errno() == PG6_CRT_EACCES);
    }
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_remove("G:\\common\\data\\config.txt") == -1 && *pg6_crt_errno() == PG6_CRT_EACCES);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wremove(u16_lit("G:\\common\\data\\config.txt").data()) == -1 &&
          *pg6_crt_errno() == PG6_CRT_EACCES);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wrename(u16_lit("G:\\common\\data\\config.txt").data(),
                          u16_lit("/userdata/stolen.txt").data()) == -1 &&
          *pg6_crt_errno() == PG6_CRT_EACCES);
    pg6_crt_set_errno(0);
    CHECK(pg6_crt_wrmdir(u16_lit("G:\\common\\data").data()) == -1 &&
          *pg6_crt_errno() == PG6_CRT_EACCES);

    set_httpfs_client(nullptr);
    clear_userdata_overlay();
    pg6_crt_reset_runtime_state();
}

// ---------------------------------------------------------------------------
// 7. Time (_time64, _gmtime64_s, _mkgmtime64, _difftime64, strftime) & Utility (qsort/bsearch)
// ---------------------------------------------------------------------------

int32_t cmp_i32(const void* a, const void* b) {
    const int32_t va = *static_cast<const int32_t*>(a);
    const int32_t vb = *static_cast<const int32_t*>(b);
    return (va > vb) - (va < vb);
}

void test_time_and_utility() {
    int64_t now_arg = 0;
    const int64_t now = pg6_crt_time64(&now_arg);
    CHECK(now > 1700000000LL && now == now_arg);
    CHECK(pg6_crt_difftime64(2000, 1500) == 500.0);

    Pg6CrtTimeb64 tb{};
    pg6_crt_ftime64(&tb);
    CHECK(tb.time >= now - 2 && tb.millitm < 1000u);

    // Known UTC timestamp: 2026-11-19 00:00:00 UTC -> 1795046400
    const int64_t ts = 1795046400LL;
    Pg6CrtTm utc{};
    CHECK(pg6_crt_gmtime64_s(&utc, &ts) == 0);
    CHECK(utc.tm_year == 126 && utc.tm_mon == 10 && utc.tm_mday == 19);
    CHECK(utc.tm_hour == 0 && utc.tm_min == 0 && utc.tm_sec == 0);
    CHECK(utc.tm_wday == 4);  // Thursday
    CHECK(pg6_crt_mkgmtime64(&utc) == ts);

    char tbuf[32] = {};
    CHECK(pg6_crt_strftime(tbuf, sizeof(tbuf), "%Y-%m-%d", &utc) == 10u);
    CHECK(std::strcmp(tbuf, "2026-11-19") == 0);

    // Localtime round-trip.
    Pg6CrtTm loc{};
    CHECK(pg6_crt_localtime64_s(&loc, &ts) == 0);

    // qsort & bsearch & deterministic srand/rand.
    int32_t arr[] = {42, -5, 17, 0, 99, 3};
    pg6_crt_qsort(arr, 6, sizeof(int32_t), &cmp_i32);
    CHECK(arr[0] == -5 && arr[1] == 0 && arr[2] == 3 && arr[3] == 17 && arr[4] == 42 &&
          arr[5] == 99);
    const int32_t key = 17;
    auto* found = static_cast<int32_t*>(pg6_crt_bsearch(&key, arr, 6, sizeof(int32_t), &cmp_i32));
    CHECK(found != nullptr && *found == 17);
    const int32_t missing = 18;
    CHECK(pg6_crt_bsearch(&missing, arr, 6, sizeof(int32_t), &cmp_i32) == nullptr);

    pg6_crt_srand(12345u);
    const int32_t r1 = pg6_crt_rand();
    const int32_t r2 = pg6_crt_rand();
    pg6_crt_srand(12345u);
    CHECK(pg6_crt_rand() == r1 && pg6_crt_rand() == r2);
    CHECK(r1 >= 0 && r1 <= 0x7FFF);
}

// ---------------------------------------------------------------------------
// 8. Browser Wasm64 guest_window ([16 GiB, 40 GiB)): strto* / wcstoul endptr & strtok*
// ---------------------------------------------------------------------------

void test_guest_window_strto_and_strtok() {
    namespace gw = playgta6::os::guest_window;
    using playgta6::os::PageProtect;
    using playgta6::os::kMemCommit;
    using playgta6::os::kMemReserve;

    constexpr uint64_t k64K = gw::kSlotBytes;
    constexpr uint64_t kWin = gw::kWindowBase;

    gw::reset_for_testing();
    gw::set_enabled(true);

    playgta6::os::VirtualMemoryArena& arena = *get_vmem_arena();
    const uint64_t backing_va =
        arena.virtual_alloc(0, 8 * k64K, kMemReserve | kMemCommit, PageProtect::ReadWrite);
    CHECK(backing_va != 0);
    uint8_t* backing_host = backing_va != 0 ? arena.translate(backing_va) : nullptr;
    CHECK(backing_host != nullptr);
    if (backing_host == nullptr) {
        gw::reset_for_testing();
        return;
    }
    auto page = [&](size_t idx) -> uint8_t* { return backing_host + idx * k64K; };

    // Slot 0 -> page 0, Slot 1 -> page 1 (contiguous with slot 0), Slot 2 -> page 5 (non-adjacent!).
    CHECK(gw::map_slot(kWin + 0 * k64K, page(0)));
    CHECK(gw::map_slot(kWin + 1 * k64K, page(1)));
    CHECK(gw::map_slot(kWin + 2 * k64K, page(5)));

    auto write_cstr = [&](uint64_t va, const char* s) -> const char* {
        CHECK(gw::copy_to_guest(va, s, std::strlen(s) + 1));
        return static_cast<const char*>(gw::translate(va));
    };
    auto ptr_va = [](const void* p) -> uint64_t {
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    };

    // 1. All 9 strto* / wcstoul shims store the exact canonical [16 GiB, 40 GiB) guest VA in *endptr.
    {
        const uint64_t va = kWin + 0x100;
        char* end = nullptr;

        const char* p = write_cstr(va, "2.5e2,tail");
        CHECK(std::fabs(pg6_crt_strtod(p, &end) - 250.0) < 1e-9);
        CHECK(ptr_va(end) == va + 5);
        CHECK(gw::in_window(ptr_va(end)));
        CHECK(std::fabs(pg6_crt_strtod(p, nullptr) - 250.0) < 1e-9);

        p = write_cstr(va, "1.25f");
        CHECK(std::fabs(pg6_crt_strtof(p, &end) - 1.25f) < 1e-6f);
        CHECK(ptr_va(end) == va + 4);
        CHECK(std::fabs(pg6_crt_strtof(p, nullptr) - 1.25f) < 1e-6f);

        p = write_cstr(va, "-1234xyz");
        CHECK(pg6_crt_strtol(p, &end, 10) == -1234);
        CHECK(ptr_va(end) == va + 5);
        CHECK(pg6_crt_strtol(p, nullptr, 10) == -1234);

        p = write_cstr(va, "-9223372036854775807!");
        CHECK(pg6_crt_strtoll(p, &end, 10) == -9223372036854775807LL);
        CHECK(ptr_va(end) == va + 20);
        CHECK(pg6_crt_strtoll(p, nullptr, 10) == -9223372036854775807LL);

        p = write_cstr(va, "0xDEADBEEF!");
        CHECK(pg6_crt_strtoul(p, &end, 16) == 0xDEADBEEFu);
        CHECK(ptr_va(end) == va + 10);
        CHECK(pg6_crt_strtoul(p, nullptr, 16) == 0xDEADBEEFu);

        p = write_cstr(va, "18446744073709551615!");
        CHECK(pg6_crt_strtoull(p, &end, 10) == 18446744073709551615ULL);
        CHECK(ptr_va(end) == va + 20);
        CHECK(pg6_crt_strtoull(p, nullptr, 10) == 18446744073709551615ULL);

        p = write_cstr(va, "-10000000000!");
        CHECK(pg6_crt_strtoi64(p, &end, 10) == -10000000000LL);
        CHECK(ptr_va(end) == va + 12);

        p = write_cstr(va, "10000000000!");
        CHECK(pg6_crt_strtoui64(p, &end, 10) == 10000000000ULL);
        CHECK(ptr_va(end) == va + 11);

        // Wide wcstoul (short stack path and >128-unit heap path).
        const uint64_t wva = kWin + 0x400;
        const auto wshort = u16_lit("4294967295!");
        CHECK(gw::copy_to_guest(wva, wshort.data(), wshort.size() * sizeof(uint16_t)));
        uint16_t* wend = nullptr;
        const auto* wp = static_cast<const uint16_t*>(gw::translate(wva));
        CHECK(pg6_crt_wcstoul(wp, &wend, 10) == 4294967295u);
        CHECK(ptr_va(wend) == wva + 10 * sizeof(uint16_t));
        CHECK(pg6_crt_wcstoul(wp, nullptr, 10) == 4294967295u);

        std::string long_ascii(140, ' ');
        long_ascii += "0x1234?";
        const auto wlong = u16_lit(long_ascii.c_str());
        CHECK(gw::copy_to_guest(wva, wlong.data(), wlong.size() * sizeof(uint16_t)));
        wend = nullptr;
        CHECK(pg6_crt_wcstoul(wp, &wend, 16) == 0x1234u);
        CHECK(ptr_va(wend) == wva + 146 * sizeof(uint16_t));

        // Edge cases: empty, non-numeric, bare '-', overflow / ERANGE, null input, slot-end NUL.
        p = write_cstr(va, "");
        CHECK(pg6_crt_strtoul(p, &end, 10) == 0u && ptr_va(end) == va);

        p = write_cstr(va, "abc");
        CHECK(pg6_crt_strtoul(p, &end, 10) == 0u && ptr_va(end) == va);
        CHECK(pg6_crt_strtol(p, &end, 10) == 0 && ptr_va(end) == va);
        CHECK(pg6_crt_strtod(p, &end) == 0.0 && ptr_va(end) == va);

        p = write_cstr(va, "  -abc");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(p, &end, 10) == 0u);
        CHECK(*pg6_crt_errno() == 0);
        CHECK(ptr_va(end) == va);

        p = write_cstr(va, "-");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(p, &end, 10) == 0u);
        CHECK(*pg6_crt_errno() == 0);
        CHECK(ptr_va(end) == va);

        p = write_cstr(va, "-1!");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(p, &end, 10) == UINT32_MAX);
        CHECK(*pg6_crt_errno() == 0);
        CHECK(ptr_va(end) == va + 2);

        p = write_cstr(va, "4294967296!");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(p, &end, 10) == UINT32_MAX);
        CHECK(*pg6_crt_errno() == PG6_CRT_ERANGE);
        CHECK(ptr_va(end) == va + 10);

        p = write_cstr(va, "-4294967296!");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(p, &end, 10) == UINT32_MAX);
        CHECK(*pg6_crt_errno() == PG6_CRT_ERANGE);
        CHECK(ptr_va(end) == va + 11);

        p = write_cstr(va, "4294967296!");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtol(p, &end, 10) == INT32_MAX);
        CHECK(*pg6_crt_errno() == PG6_CRT_ERANGE);
        CHECK(ptr_va(end) == va + 10);

        p = write_cstr(va, "-4294967296!");
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtol(p, &end, 10) == INT32_MIN);
        CHECK(*pg6_crt_errno() == PG6_CRT_ERANGE);
        CHECK(ptr_va(end) == va + 11);

        end = reinterpret_cast<char*>(static_cast<uintptr_t>(va));
        pg6_crt_set_errno(0);
        CHECK(pg6_crt_strtoul(nullptr, &end, 10) == 0u);
        CHECK(*pg6_crt_errno() == PG6_CRT_EINVAL && end == nullptr);

        // String whose NUL terminator sits at the final byte of slot 0 (offset 0xFFFF).
        const uint64_t tail_va = kWin + k64K - 3;
        p = write_cstr(tail_va, "42");
        CHECK(pg6_crt_strtoul(p, &end, 10) == 42u);
        CHECK(ptr_va(end) == kWin + k64K - 1);
    }

    // 2. Repeated guest loop parsing `while (p < buf_end) { v = strtoul(p, &end, 10); p = end; }`
    //    (the exact pattern that spun forever when *endptr received a < 16 GiB host pointer).
    {
        const char* list = "10 20 30 40 50";
        const uint64_t list_va = kWin + 0x800;
        const uint64_t list_end = list_va + std::strlen(list);
        CHECK(gw::copy_to_guest(list_va, list, std::strlen(list) + 1));

        uint64_t cur_va = list_va;
        uint32_t sum = 0;
        int iters = 0;
        while (cur_va < list_end && iters < 16) {
            char* end = nullptr;
            const auto* host_p = static_cast<const char*>(gw::translate(cur_va));
            sum += pg6_crt_strtoul(host_p, &end, 10);
            const uint64_t next_va = ptr_va(end);
            CHECK(next_va > cur_va && next_va <= list_end);
            cur_va = next_va;
            ++iters;
        }
        CHECK(iters == 5);
        CHECK(sum == 150u);
        CHECK(cur_va == list_end);
    }

    // 3. strtok_s across a non-contiguous 64 KiB guest_window slot boundary + slot relocation.
    {
        // Slot 1 -> page 1, Slot 2 -> page 5 (non-adjacent).
        // Place ",,ab,cdEF,gh;ij," at slot2_base - 6 so:
        //   slot 1 [0xFFFA..0xFFFF]: ",,ab,c"
        //   slot 2 [0x0000..0x000A]: "dEF,gh;ij,\0"
        // Token "cdEF" straddles the non-contiguous 64 KiB boundary!
        const char initial[] = ",,ab,cdEF,gh;ij,";
        const uint64_t start_va = kWin + 2 * k64K - 6;
        CHECK(gw::copy_to_guest(start_va, initial, sizeof(initial)));

        // Clear write marks on slots 1 and 2 so we verify copy_to_guest marks both when writing NUL.
        std::vector<uint64_t> cleared;
        CHECK(gw::take_written(kWin + 1 * k64K, 2 * k64K, &cleared));
        CHECK(!gw::write_marked(kWin + 1 * k64K));
        CHECK(!gw::write_marked(kWin + 2 * k64K));

        auto read_guest_cstr = [&](uint64_t va) -> std::string {
            std::string s;
            for (size_t i = 0; i < 64; ++i) {
                uint8_t b = 0;
                if (!gw::copy_from_guest(&b, va + i, 1) || b == 0) {
                    break;
                }
                s.push_back(static_cast<char>(b));
            }
            return s;
        };

        char* ctx = nullptr;
        char* tok1 = pg6_crt_strtok_s(static_cast<char*>(gw::translate(start_va)), ",;", &ctx);
        CHECK(tok1 != nullptr);
        CHECK(gw::guest_address(tok1) == start_va + 2);
        CHECK(ptr_va(ctx) == start_va + 5);
        CHECK(read_guest_cstr(gw::guest_address(tok1)) == "ab");
        CHECK(gw::write_marked(kWin + 1 * k64K));

        // Token 2 ("cdEF") crosses from slot 1 (page 1) into slot 2 (page 5).
        char* tok2 = pg6_crt_strtok_s(nullptr, ",;", &ctx);
        CHECK(tok2 != nullptr);
        CHECK(gw::guest_address(tok2) == start_va + 5);
        CHECK(ptr_va(ctx) == start_va + 10);
        CHECK(read_guest_cstr(gw::guest_address(tok2)) == "cdEF");
        CHECK(gw::write_marked(kWin + 2 * k64K));

        // Relocate slot 2 from page 5 to page 6 between strtok_s calls!
        std::memcpy(page(6), page(5), k64K);
        std::memset(page(5), 0xCC, k64K);
        CHECK(gw::map_slot(kWin + 2 * k64K, page(6)));

        char* tok3 = pg6_crt_strtok_s(nullptr, ",;", &ctx);
        CHECK(tok3 != nullptr);
        CHECK(gw::guest_address(tok3) == start_va + 10);
        CHECK(ptr_va(ctx) == start_va + 13);
        CHECK(read_guest_cstr(gw::guest_address(tok3)) == "gh");

        char* tok4 = pg6_crt_strtok_s(nullptr, ",;", &ctx);
        CHECK(tok4 != nullptr);
        CHECK(gw::guest_address(tok4) == start_va + 13);
        CHECK(ptr_va(ctx) == start_va + 16);
        CHECK(read_guest_cstr(gw::guest_address(tok4)) == "ij");

        // Trailing NUL reached -> returns nullptr and *context points at the NUL VA.
        CHECK(pg6_crt_strtok_s(nullptr, ",;", &ctx) == nullptr);
        CHECK(ptr_va(ctx) == start_va + 16);
        CHECK(pg6_crt_strtok_s(nullptr, ",;", &ctx) == nullptr);
        CHECK(ptr_va(ctx) == start_va + 16);
    }

    // 4. strtok (per-thread g_strtok_state) across the non-contiguous 64 KiB slot boundary + relocation.
    {
        CHECK(gw::map_slot(kWin + 2 * k64K, page(5)));
        const char initial[] = ";;x1/y234/z5";
        const uint64_t start_va = kWin + 2 * k64K - 7;
        // slot 1 [0xFFF9..0xFFFF]: ";;x1/y2"
        // slot 2 [0x0000..0x0005]: "34/z5\0"
        CHECK(gw::copy_to_guest(start_va, initial, sizeof(initial)));

        auto read_guest_cstr = [&](uint64_t va) -> std::string {
            std::string s;
            for (size_t i = 0; i < 64; ++i) {
                uint8_t b = 0;
                if (!gw::copy_from_guest(&b, va + i, 1) || b == 0) {
                    break;
                }
                s.push_back(static_cast<char>(b));
            }
            return s;
        };

        char* t1 = pg6_crt_strtok(static_cast<char*>(gw::translate(start_va)), ";/");
        CHECK(t1 != nullptr && gw::guest_address(t1) == start_va + 2);
        CHECK(read_guest_cstr(gw::guest_address(t1)) == "x1");

        char* t2 = pg6_crt_strtok(nullptr, ";/");
        CHECK(t2 != nullptr && gw::guest_address(t2) == start_va + 5);
        CHECK(read_guest_cstr(gw::guest_address(t2)) == "y234");

        // Relocate slot 2 before reading the final token via per-thread g_strtok_state.
        std::memcpy(page(7), page(5), k64K);
        std::memset(page(5), 0xDD, k64K);
        CHECK(gw::map_slot(kWin + 2 * k64K, page(7)));

        char* t3 = pg6_crt_strtok(nullptr, ";/");
        CHECK(t3 != nullptr && gw::guest_address(t3) == start_va + 10);
        CHECK(read_guest_cstr(gw::guest_address(t3)) == "z5");

        CHECK(pg6_crt_strtok(nullptr, ";/") == nullptr);
    }

    gw::reset_for_testing();
    arena.release(backing_va);
}

// ---------------------------------------------------------------------------
// 9. Buffered VirtualFile I/O, cached _wstat64, stack-buffered format/scan, and concurrency
// ---------------------------------------------------------------------------

void test_buffered_virtual_file_and_concurrency() {
    clear_userdata_overlay();
    pg6_crt_reset_runtime_state();

    // 1. 12,345-byte deterministic game asset via HttpfsMailbox (supports Stat + Open/Read/Close).
    constexpr size_t kAssetSize = 12345;
    std::vector<uint8_t> asset(kAssetSize);
    for (size_t i = 0; i < kAssetSize; ++i) {
        asset[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::atomic<int> stat_calls{0};
    std::atomic<int> open_calls{0};
    std::atomic<int> read_calls{0};
    auto mailbox = std::make_unique<playgta6::os::HttpfsMailbox>();
    playgta6::os::HttpfsMailboxClient::init_mailbox(*mailbox);
    playgta6::os::HttpfsMailboxClient client(mailbox.get(), [&](playgta6::os::HttpfsMailbox& mb) {
        if (mb.op == static_cast<uint32_t>(playgta6::os::HttpfsOp::Stat)) {
            const std::string p(reinterpret_cast<const char*>(mb.payload),
                                static_cast<size_t>(mb.length));
            stat_calls.fetch_add(1, std::memory_order_relaxed);
            if (p == "common/data/stream.bin") {
                playgta6::os::HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(kAssetSize));
            } else {
                playgta6::os::HttpfsMailboxClient::complete_response(mb, -2, playgta6::os::HttpfsStatus::Error);
            }
        } else if (mb.op == static_cast<uint32_t>(playgta6::os::HttpfsOp::Open)) {
            const std::string p(reinterpret_cast<const char*>(mb.payload),
                                static_cast<size_t>(mb.length));
            open_calls.fetch_add(1, std::memory_order_relaxed);
            if (p == "common/data/stream.bin") {
                playgta6::os::HttpfsMailboxClient::complete_response(mb, 11);
            } else {
                playgta6::os::HttpfsMailboxClient::complete_response(mb, -2, playgta6::os::HttpfsStatus::Error);
            }
        } else if (mb.op == static_cast<uint32_t>(playgta6::os::HttpfsOp::Read)) {
            read_calls.fetch_add(1, std::memory_order_relaxed);
            const size_t n = mb.offset >= kAssetSize
                                 ? 0
                                 : std::min<size_t>(static_cast<size_t>(mb.length),
                                                    kAssetSize - static_cast<size_t>(mb.offset));
            if (n > 0) {
                std::memcpy(mb.payload, asset.data() + mb.offset, n);
            }
            playgta6::os::HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n));
        } else if (mb.op == static_cast<uint32_t>(playgta6::os::HttpfsOp::Close)) {
            playgta6::os::HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            playgta6::os::HttpfsMailboxClient::complete_response(mb, -38, playgta6::os::HttpfsStatus::Error);
        }
    });
    set_httpfs_client(&client);

    // _wstat64 uses the shared 1-roundtrip cached probe_game_file: 10 calls -> 1 stat, 0 opens/reads.
    const auto wpath = u16_lit("G:\\common\\data\\stream.bin");
    for (int i = 0; i < 10; ++i) {
        Pg6CrtStat64 st{};
        CHECK(pg6_crt_wstat64(wpath.data(), &st) == 0);
        CHECK(st.st_size == static_cast<int64_t>(kAssetSize));
    }
    CHECK(stat_calls.load() == 1 && open_calls.load() == 0 && read_calls.load() == 0);

    // Byte-by-byte fgetc across 12,345 bytes must batch into ~4 buffered reads (not 12,345!).
    FILE* gf = pg6_crt_fopen("G:\\common\\data\\stream.bin", "rb");
    CHECK(gf != nullptr);
    if (gf != nullptr) {
        bool all_match = true;
        for (size_t i = 0; i < kAssetSize; ++i) {
            const int32_t ch = pg6_crt_fgetc(gf);
            if (ch != static_cast<int32_t>(asset[i])) {
                all_match = false;
                break;
            }
        }
        CHECK(all_match);
        CHECK(pg6_crt_fgetc(gf) == EOF);
        CHECK(read_calls.load() <= 5);

        // In-buffer SEEK_CUR backward and forward must not trigger extra backend reads.
        CHECK(pg6_crt_fseeki64(gf, 5000, SEEK_SET) == 0);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[5000]));
        const int reads_after_fill = read_calls.load();
        CHECK(pg6_crt_fseeki64(gf, 100, SEEK_CUR) == 0);
        CHECK(pg6_crt_ftell(gf) == 5101);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[5101]));
        CHECK(pg6_crt_fseeki64(gf, -52, SEEK_CUR) == 0);
        int64_t fpos = -1;
        CHECK(pg6_crt_fgetpos(gf, &fpos) == 0 && fpos == 5050);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[5050]));
        CHECK(pg6_crt_ungetc(static_cast<int32_t>(asset[5050]), gf) == static_cast<int32_t>(asset[5050]));
        CHECK(pg6_crt_ftell(gf) == 5050);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[5050]));
        CHECK(read_calls.load() == reads_after_fill);

        // Large fread spanning buffered tail + direct large read (>4 KiB) + exact verification.
        CHECK(pg6_crt_fseeki64(gf, 100, SEEK_SET) == 0);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[100]));
        std::vector<uint8_t> big(9000, 0);
        CHECK(pg6_crt_fread(big.data(), 1, big.size(), gf) == big.size());
        CHECK(std::memcmp(big.data(), asset.data() + 101, big.size()) == 0);
        CHECK(pg6_crt_ftell(gf) == 9101);

        // Stream buffer pointers stored directly on VirtualFile and cleaned up on fclose.
        char** base = nullptr;
        char** ptr = nullptr;
        int32_t* cnt = nullptr;
        CHECK(pg6_crt_get_stream_buffer_pointers(gf, &base, &ptr, &cnt) == 0 && base != nullptr);
        char** base2 = nullptr;
        CHECK(pg6_crt_get_stream_buffer_pointers(gf, &base2, nullptr, nullptr) == 0 && base2 == base);

        // _IONBF disables read buffering cleanly.
        CHECK(pg6_crt_setvbuf(gf, nullptr, _IONBF, 0) == 0);
        CHECK(pg6_crt_fseeki64(gf, 200, SEEK_SET) == 0);
        CHECK(pg6_crt_fgetc(gf) == static_cast<int32_t>(asset[200]));
        CHECK(pg6_crt_fclose(gf) == 0);
    }

    // 2. Read/write interleaving on /userdata ("r+b"): verifies vf_sync_read_buf_locked cursor accuracy.
    {
        FILE* wf = pg6_crt_fopen("/userdata/rw_buf.bin", "wb");
        CHECK(wf != nullptr);
        if (wf != nullptr) {
            std::string initial(6000, 'A');
            for (size_t i = 0; i < initial.size(); ++i) {
                initial[i] = static_cast<char>('A' + (i % 26));
            }
            CHECK(pg6_crt_fwrite(initial.data(), 1, initial.size(), wf) == initial.size());
            CHECK(pg6_crt_fclose(wf) == 0);
        }

        FILE* rw = pg6_crt_fopen("/userdata/rw_buf.bin", "r+b");
        CHECK(rw != nullptr);
        if (rw != nullptr) {
            // Prime the 4 KiB read buffer by reading 10 bytes.
            char head[10]{};
            CHECK(pg6_crt_fread(head, 1, 10, rw) == 10u);
            CHECK(std::memcmp(head, "ABCDEFGHIJ", 10) == 0);
            CHECK(pg6_crt_ftell(rw) == 10);
            // Flush/write right at logical offset 10 (buffered cursor was at 4096 underneath!).
            CHECK(pg6_crt_fflush(rw) == 0);
            CHECK(pg6_crt_fwrite("12345", 1, 5, rw) == 5u);
            CHECK(pg6_crt_ftell(rw) == 15);
            // Read again (re-fills buffer from 15), then fputc at 16 without explicit fflush.
            CHECK(pg6_crt_fgetc(rw) == 'P');
            CHECK(pg6_crt_fputc('!', rw) == '!');
            CHECK(pg6_crt_ftell(rw) == 17);
            // vfprintf short (<512 B) and long (>1024 B) into virtual file.
            CHECK(pg6_crt_fseeki64(rw, 0, SEEK_END) == 0);
            CHECK(call_vfprintf(rw, "short=%d", 42) == 8);
            const std::string long_arg(900, 'Z');
            CHECK(call_vfprintf(rw, "|%s", long_arg.c_str()) == 901);
            CHECK(pg6_crt_fclose(rw) == 0);
        }

        FILE* verify = pg6_crt_fopen("/userdata/rw_buf.bin", "rb");
        CHECK(verify != nullptr);
        if (verify != nullptr) {
            char probe[20]{};
            CHECK(pg6_crt_fread(probe, 1, 18, verify) == 18u);
            CHECK(std::memcmp(probe, "ABCDEFGHIJ12345P!R", 18) == 0);
            CHECK(pg6_crt_fseeki64(verify, 6000, SEEK_SET) == 0);
            std::string tail(909, '\0');
            CHECK(pg6_crt_fread(tail.data(), 1, tail.size(), verify) == tail.size());
            CHECK(tail.compare(0, 9, "short=42|") == 0);
            CHECK(tail.compare(9, 900, std::string(900, 'Z')) == 0);
            CHECK(pg6_crt_fclose(verify) == 0);
        }
        CHECK(pg6_crt_remove("/userdata/rw_buf.bin") == 0);
    }

    // 3. vsscanf (>512 B fallback) and vswprintf (format_utf16_va specifiers & bulk literals).
    {
        const std::string long_scan = std::string(600, ' ') + "12345 67890";
        int x = 0, y = 0;
        CHECK(call_vsscanf(long_scan.c_str(), long_scan.size(), "%d %d", &x, &y) == 2 &&
              x == 12345 && y == 67890);

        uint16_t wout[128]{};
        const auto wfmt = u16_lit("prefix:%*d|%.*s|%hs|%c|%04X:suffix");
        const auto warg = u16_lit("HELLO_WORLD");
        const int32_t wn = call_vswprintf(0x2, wout, 128, wfmt.data(), 5, 42, 5, warg.data(),
                                          "narrow", static_cast<int>('Q'), 0xABu);
        CHECK(wn > 0);
        CHECK(pg6_crt_wcscmp(wout, u16_lit("prefix:   42|HELLO|narrow|Q|00AB:suffix").data()) == 0);
    }

    // 4. Multi-threaded VirtualFileTable concurrent open/read/seek/stat/close stress.
    constexpr int kThreads = 8;
    constexpr int kIters = 40;
    std::atomic<int> errors{0};
    auto worker = [&](int tid) {
        const std::string ufile = "/userdata/mt_vf_" + std::to_string(tid) + ".bin";
        for (int iter = 0; iter < kIters; ++iter) {
            Pg6CrtStat64 st{};
            if (pg6_crt_wstat64(wpath.data(), &st) != 0 ||
                st.st_size != static_cast<int64_t>(kAssetSize)) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }
            FILE* f = pg6_crt_fopen("G:\\common\\data\\stream.bin", "rb");
            if (f == nullptr) {
                errors.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const int64_t off = static_cast<int64_t>((tid * 977 + iter * 131) % (kAssetSize - 64));
            if (pg6_crt_fseeki64(f, off, SEEK_SET) != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
            } else {
                uint8_t buf[64]{};
                if (pg6_crt_fread(buf, 1, sizeof(buf), f) != sizeof(buf) ||
                    std::memcmp(buf, asset.data() + off, sizeof(buf)) != 0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (pg6_crt_fclose(f) != 0) {
                errors.fetch_add(1, std::memory_order_relaxed);
            }

            // Per-thread write + buffered read on /userdata.
            FILE* uf = pg6_crt_fopen(ufile.c_str(), "wb");
            if (uf != nullptr) {
                const uint32_t v = static_cast<uint32_t>(tid * 1000 + iter);
                if (pg6_crt_fwrite(&v, sizeof(v), 1, uf) != 1 || pg6_crt_fclose(uf) != 0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
                FILE* rf = pg6_crt_fopen(ufile.c_str(), "rb");
                uint32_t got = 0;
                if (rf == nullptr || pg6_crt_fread(&got, sizeof(got), 1, rf) != 1 ||
                    got != v || pg6_crt_fclose(rf) != 0) {
                    errors.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        (void)pg6_crt_remove(ufile.c_str());
    };

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back(worker, t);
    }
    for (auto& th : threads) {
        th.join();
    }
    CHECK(errors.load() == 0);
    CHECK(stat_calls.load() == 1);  // All concurrent _wstat64 calls hit the shared cache!

    set_httpfs_client(nullptr);
    clear_userdata_overlay();
    pg6_crt_reset_runtime_state();
}

}  // namespace

int main() {
    test_registration_and_lookup();
    test_runtime_lifecycle();
    test_heap_convert_locale();
    test_math();
    test_strings_and_memory();
    test_stdio();
    test_sandboxed_stdio_and_fs();
    test_time_and_utility();
    test_guest_window_strto_and_strtok();
    test_buffered_virtual_file_and_concurrency();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_ucrt_bridge failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_ucrt_bridge_tests passed.\n");
    return 0;
}
