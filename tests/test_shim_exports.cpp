#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "os/shim_exports.h"
#include "os/ucrt_bridge.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/winsock_ordinals.h"
#include "os/xasync_provider.h"
#include "os/xbox_middleware.h"
#include "os/xbox_offline.h"
#include "os/xbox_scarlett_guest.h"
#include "os/xgameruntime.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_shim_exports.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;

Pg6ProcAddress by_name(Pg6Handle module, const char* name) {
    return pg6_loader_get_proc_address_by_name(module, name);
}

// Names winsock_ordinals.cpp registers under WS2_32.dll (23 ordinals + 2 names).
bool winsock_family_name(const char* name) {
    static const char* const kNames[] = {
        "accept", "bind", "closesocket", "connect", "getsockname", "getsockopt", "htons",
        "inet_addr", "inet_ntoa", "listen", "recv", "recvfrom", "select", "send", "sendto",
        "setsockopt", "shutdown", "socket", "gethostbyname", "gethostname", "WSAGetLastError",
        "WSAStartup", "__WSAFDIsSet", "getaddrinfo", "freeaddrinfo"};
    for (const char* n : kNames) {
        if (std::strcmp(n, name) == 0) {
            return true;
        }
    }
    return false;
}

void test_registration_idempotent() {
    const size_t first = pg6_loader_register_all_shim_exports();
    CHECK(first == 322);
    CHECK(register_all_shim_exports() == first);
    CHECK(pg6_loader_register_all_shim_exports() == first);

    size_t count = 0;
    const Pg6ShimExport* table = shim_export_table(&count);
    CHECK(table != nullptr);
    CHECK(count == first);
    CHECK(pg6_loader_shim_export_table(nullptr) == table);

    // Concurrent re-registration is a no-op as well.
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([first] { CHECK(register_all_shim_exports() == first); });
    }
    for (auto& t : threads) {
        t.join();
    }
}

void test_table_counts_and_lookup() {
    size_t count = 0;
    const Pg6ShimExport* table = shim_export_table(&count);

    std::map<std::string, size_t> per_module;
    std::set<std::string> seen;
    for (size_t i = 0; i < count; ++i) {
        const Pg6ShimExport& e = table[i];
        CHECK(e.module != nullptr && e.name != nullptr && e.symbol != nullptr);
        CHECK(e.address != 0);
        CHECK(std::strncmp(e.symbol, "pg6_", 4) == 0);
        CHECK(seen.insert(std::string(e.module) + "!" + e.name).second);  // no duplicate exports
        ++per_module[e.module];

        const Pg6Handle mod = pg6_loader_register_virtual_module(e.module, 1);
        CHECK(mod != 0);
        // The WS2_32 ordinal family (registered after this table) owns the names it exports.
        // So does a guest-callable thunk (xbox_scarlett_guest.cpp) registered for the same export.
        const bool winsock_override =
            std::strcmp(e.module, "WS2_32.dll") == 0 && winsock_family_name(e.name);
        const bool guest_override =
            std::strcmp(e.module, "combase.dll") == 0 && std::strcmp(e.name, "CoCreateInstance") == 0;
        const Pg6ProcAddress expected = winsock_override || guest_override ? by_name(mod, e.name) : e.address;
        CHECK(winsock_override || guest_override ? expected != e.address : true);
        CHECK(by_name(mod, e.name) == expected);
        CHECK(pg6_loader_resolve_import(e.module, e.name) == expected);
    }
    CHECK(per_module.size() == 10);
    CHECK(per_module["KERNEL32.dll"] == 183);
    CHECK(per_module["ADVAPI32.dll"] == 10);
    CHECK(per_module["WS2_32.dll"] == 24);
    CHECK(per_module["WINHTTP.dll"] == 15);
    CHECK(per_module["xgameruntime.dll"] == 48);
    CHECK(per_module["Microsoft.Xbox.Services.141.GDK.C.Thunks.dll"] == 21);
    CHECK(per_module["bcrypt.dll"] == 3);
    CHECK(per_module["USER32.dll"] == 7);
    CHECK(per_module["combase.dll"] == 8);
    CHECK(per_module["d3d12_xs.dll"] == 3);

    // The unversioned XSAPI alias exposes the same exports.
    const Pg6Handle versioned = pg6_win32_get_module_handle_a("Microsoft.Xbox.Services.141.GDK.C.Thunks.dll");
    const Pg6Handle alias = pg6_win32_get_module_handle_a("microsoft.xbox.services.gdk.c.thunks.dll");
    CHECK(versioned != 0 && alias != 0 && versioned != alias);
    CHECK(by_name(alias, "XblInitialize") != 0);
    CHECK(by_name(alias, "XblInitialize") == by_name(versioned, "XblInitialize"));
}

void test_module_lookup() {
    const Pg6Handle k32 = pg6_win32_get_module_handle_a("KERNEL32.dll");
    CHECK(k32 != 0);
    CHECK(pg6_win32_get_module_handle_a("kernel32") == k32);
    CHECK(pg6_win32_get_module_handle_a("Kernel32.DLL") == k32);
    CHECK(pg6_win32_load_library_a("kernel32") == k32);
    CHECK(pg6_win32_load_library_a("api-ms-win-core-synch-l1-2-0") == k32);
    CHECK(pg6_win32_load_library_a("API-MS-WIN-CORE-FILE-L1-1-0.DLL") == k32);

    const Pg6Handle adv = pg6_win32_get_module_handle_a("advapi32");
    CHECK(adv != 0 && adv != k32);
    CHECK(pg6_win32_load_library_a("api-ms-win-eventing-provider-l1-1-0.dll") == adv);

    const char* others[] = {"WS2_32", "ws2_32.dll", "winhttp", "WINHTTP.DLL", "xgameruntime",
                            "XGameRuntime.dll"};
    for (const char* name : others) {
        CHECK(pg6_win32_get_module_handle_a(name) != 0);
        CHECK(pg6_win32_load_library_a(name) != 0);
    }
    CHECK(pg6_win32_get_module_handle_a("ws2_32") != pg6_win32_get_module_handle_a("winhttp"));

    const char16_t wide[] = u"xgameruntime";
    CHECK(pg6_win32_get_module_handle_w(wide) == pg6_win32_get_module_handle_a("xgameruntime.dll"));
}

void test_samples_per_family() {
    struct Sample {
        const char* module;
        const char* name;
        Pg6ProcAddress expected;
    };
    const Sample samples[] = {
        {"kernel32", "VirtualAlloc", proc_address(&pg6_win32_virtual_alloc)},
        {"kernel32", "HeapReAlloc", proc_address(&pg6_win32_heap_realloc)},
        {"kernel32", "CreateFileW", proc_address(&pg6_win32_create_file_w)},
        {"kernel32", "InitializeSRWLock", proc_address(&pg6_win32_initialize_srw_lock)},
        {"api-ms-win-core-file-l1-1-0", "ReadFile", proc_address(&pg6_win32_read_file)},
        {"advapi32", "EventWrite", proc_address(&pg6_win32_event_write)},
        {"api-ms-win-eventing-provider-l1-1-0", "EventRegister",
         proc_address(&pg6_win32_event_register)},
        {"ws2_32", "WSAStartup", proc_address(&pg6_ws2_WSAStartup)},
        {"ws2_32", "getaddrinfo", proc_address(&pg6_ws2_getaddrinfo)},
        {"ws2_32", "WSACleanup", proc_address(&pg6_win32_wsa_cleanup)},
        {"ws2_32", "GetAddrInfoW", proc_address(&pg6_win32_get_addr_info_w)},
        {"winhttp", "WinHttpOpen", proc_address(&pg6_win32_winhttp_open)},
        {"winhttp", "WinHttpCrackUrl", proc_address(&pg6_win32_winhttp_crack_url)},
        {"api-ms-win-core-string-l1-1-0", "MultiByteToWideChar",
         proc_address(&pg6_win32_multi_byte_to_wide_char)},
        {"api-ms-win-core-file-l1-1-0", "FindFirstFileW", proc_address(&pg6_win32_find_first_file_w)},
        {"api-ms-win-core-com-l1-1-0", "CoCreateGuid", proc_address(&pg6_win32_co_create_guid)},
        {"ext-ms-win-rtcore-ntuser-message-l1-1-0", "TranslateMessage",
         proc_address(&pg6_win32_translate_message)},
        {"user32", "CreateWindowExA", proc_address(&pg6_win32_create_window_ex_a)},
        {"advapi32", "RegOpenKeyW", proc_address(&pg6_win32_reg_open_key_w)},
        {"bcrypt", "BCryptGenRandom", proc_address(&pg6_win32_bcrypt_gen_random)},
        {"xgameruntime", "XTaskQueueCreate", proc_address(&pg6_gdk_xtask_queue_create)},
        {"xgameruntime", "XAsyncBegin", proc_address(&pg6_gdk_xasync_begin)},
        {"xgameruntime", "XUserGetGamertag", proc_address(&pg6_gdk_xuser_get_gamertag)},
        {"xgameruntime", "XStoreQueryGameLicenseAsync",
         proc_address(&pg6_gdk_xstore_query_game_license_async)},
        {"xgameruntime", "XNetworkingGetConnectivityHint",
         proc_address(&pg6_gdk_xnetworking_get_connectivity_hint)},
        {"Microsoft.Xbox.Services.141.GDK.C.Thunks.dll", "XblContextCreateHandle",
         proc_address(&pg6_gdk_xbl_context_create_handle)},
    };
    for (const Sample& s : samples) {
        const Pg6Handle mod = pg6_win32_load_library_a(s.module);
        CHECK(mod != 0);
        CHECK(by_name(mod, s.name) == s.expected);
        CHECK(s.expected != 0);
    }

    // Exports are case-sensitive like on Windows.
    CHECK(by_name(pg6_win32_get_module_handle_a("ws2_32"), "WSASTARTUP") == 0);
}

void test_exports_are_callable() {
    const Pg6Handle k32 = pg6_win32_get_module_handle_a("kernel32.dll");

    using TickFn = uint64_t (*)();
    using SetErrFn = void (*)(uint32_t);
    using GetErrFn = uint32_t (*)();
    const auto tick = reinterpret_cast<TickFn>(static_cast<uintptr_t>(by_name(k32, "GetTickCount64")));
    const auto set_err = reinterpret_cast<SetErrFn>(static_cast<uintptr_t>(by_name(k32, "SetLastError")));
    const auto get_err = reinterpret_cast<GetErrFn>(static_cast<uintptr_t>(by_name(k32, "GetLastError")));
    CHECK(tick != nullptr && set_err != nullptr && get_err != nullptr);
    if (tick == nullptr || set_err == nullptr || get_err == nullptr) {
        return;
    }
    const uint64_t t0 = tick();
    const uint64_t t1 = tick();
    CHECK(t1 >= t0);
    set_err(1234);
    CHECK(get_err() == 1234);
    set_err(0);

    // A shim from another family: XGameRuntime initialization state.
    const Pg6Handle gr = pg6_win32_get_module_handle_a("xgameruntime");
    using InitFn = int32_t (*)();
    const auto is_init =
        reinterpret_cast<InitFn>(static_cast<uintptr_t>(by_name(gr, "XGameRuntimeIsInitialized")));
    CHECK(is_init != nullptr);
    if (is_init != nullptr) {
        CHECK(is_init() == pg6_gdk_xgame_runtime_is_initialized());
    }
}

// O17: the other shim families are registered by register_all_shim_exports(), in the import
// bridge's priority order, and a guest-callable pg6_gthunk_ registered for an export replaces the
// family's host shim for that export (the bridge binds the gthunk as well).
void test_families_and_guest_callable_precedence() {
    register_all_shim_exports();
    struct Sample {
        const char* module;
        const char* name;
        Pg6ProcAddress expected;
    };
    const Sample samples[] = {
        {"api-ms-win-crt-heap-l1-1-0.dll", "malloc", proc_address(&pg6_crt_malloc)},
        {"ucrtbase.dll", "strlen", proc_address(&pg6_crt_strlen)},
        {"VCRUNTIME140.dll", "memcpy", proc_address(&pg6_crt_memcpy)},
        {"api-ms-win-crt-runtime-l1-1-0.dll", "_exit", proc_address(&pg6_crt__exit)},
        {"api-ms-win-crt-runtime-l1-1-0.dll", "exit", proc_address(&pg6_crt_exit)},
        {"libHttpClient.GDK.dll", "HCInitialize", proc_address(&pg6_mw_hc_initialize)},
        {"XboxBvhBuilder.dll", "??1XboxBvhBuilder@@QEAA@XZ", proc_address(&pg6_mw_bvh_builder_dtor)},
        {"WS2_32.dll", "closesocket", proc_address(&pg6_ws2_closesocket)},
        {"WS2_32.dll", "WSASocketW", proc_address(&pg6_win32_wsa_socket_w)},
    };
    for (const Sample& s : samples) {
        CHECK(pg6_loader_resolve_import(s.module, s.name) == s.expected);
    }
    CHECK(pg6_loader_resolve_import_ordinal("WS2_32.dll", 3) == proc_address(&pg6_ws2_closesocket));
    CHECK(pg6_loader_resolve_import_ordinal("WS2_32.dll", 115) == proc_address(&pg6_ws2_WSAStartup));

    // Exports with both a family host shim (xbox_scarlett.cpp) and a guest-callable thunk
    // (xbox_scarlett_guest.cpp): the guest-callable registration wins, by name and by ordinal.
    using ThunkFn = void (*)(void*);
    const auto thunk = [](ThunkFn fn) {
        return static_cast<Pg6ProcAddress>(reinterpret_cast<uintptr_t>(fn));
    };
    const Sample guest_callable[] = {
        {"XCRDAPI.dll", "DStorageGetFactory", thunk(&pg6_gthunk_dstorage_get_factory)},
        {"GameInput.dll", "GameInputCreate", thunk(&pg6_gthunk_game_input_create)},
        {"xg_xs.dll", "XGCreateTextureComputer", thunk(&pg6_gthunk_xg_create_texture_computer)},
        {"xg_xs.dll", "XGSuggestSwizzleMode", thunk(&pg6_gthunk_xg_suggest_swizzle_mode)},
        {"combase.dll", "CoCreateInstance", thunk(&pg6_gthunk_co_create_instance)},
    };
    for (const Sample& s : guest_callable) {
        CHECK(pg6_loader_resolve_import(s.module, s.name) == s.expected);
    }
    CHECK(pg6_loader_resolve_import_ordinal("GameInput.dll", 1) ==
          thunk(&pg6_gthunk_game_input_create));
}

void test_unknown_names_fail() {
    const Pg6Handle k32 = pg6_win32_get_module_handle_a("kernel32");
    pg6_win32_set_last_error(0);
    CHECK(by_name(k32, "NoSuchExport") == 0);
    CHECK(pg6_win32_get_last_error() == ERROR_PROC_NOT_FOUND);

    // A kernel32 API must not leak into other modules.
    pg6_win32_set_last_error(0);
    CHECK(by_name(pg6_win32_get_module_handle_a("ws2_32"), "CreateFileW") == 0);
    CHECK(pg6_win32_get_last_error() == ERROR_PROC_NOT_FOUND);

    // Shim symbol spelling is not an export name.
    CHECK(by_name(k32, "pg6_win32_create_file_w") == 0);

    pg6_win32_set_last_error(0);
    CHECK(pg6_win32_get_module_handle_a("nosuchmodule.dll") == 0);
    CHECK(pg6_win32_get_last_error() == ERROR_MOD_NOT_FOUND);
}

void test_table_is_sorted_for_binary_search() {
    size_t count = 0;
    const Pg6ShimExport* table = shim_export_table(&count);
    CHECK(table != nullptr && count > 0);
    auto less = [](const Pg6ShimExport& a, const Pg6ShimExport& b) {
        const int mc = std::strcmp(a.module, b.module);
        return mc != 0 ? mc < 0 : std::strcmp(a.name, b.name) < 0;
    };
    for (size_t i = 1; i < count; ++i) {
        CHECK(less(table[i - 1], table[i]));
    }
    // Every single entry is findable in O(log N) via std::lower_bound with zero allocations.
    for (size_t i = 0; i < count; ++i) {
        const Pg6ShimExport key{table[i].module, table[i].name, nullptr, 0};
        const Pg6ShimExport* it = std::lower_bound(table, table + count, key, less);
        CHECK(it == table + i);
        CHECK(it->address == table[i].address);
    }
}

}  // namespace

int main() {
    test_registration_idempotent();
    test_table_counts_and_lookup();
    test_module_lookup();
    test_samples_per_family();
    test_exports_are_callable();
    test_families_and_guest_callable_precedence();
    test_unknown_names_fail();
    test_table_is_sorted_for_binary_search();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_shim_exports failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_shim_exports_tests passed.\n");
    return 0;
}
