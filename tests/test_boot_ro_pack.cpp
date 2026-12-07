// ro_pack boot options (#2419, guest/boot_ro_pack.h): the JSON keys `ro_pack_uncapped` and `ro_pack_reuse`
// (through the public apply_boot_options_json) and configure_ro_pack with its env overrides.
#include <cstdio>
#include <cstdlib>

#include "gpu/ro_pack_cap.h"
#include "gpu/ro_pack_reuse.h"
#include "guest/boot.h"
#include "guest/boot_ro_pack.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                          \
        }                                                                          \
    } while (0)

using namespace playgta6;

void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

void test_json() {
    guest::BootConfig cfg;
    CHECK(!cfg.ro_pack_uncapped);
    CHECK(cfg.ro_pack_reuse);
    CHECK(guest::apply_boot_options_json("{\"ro_pack_uncapped\": true, \"ro_pack_reuse\": false}", cfg));
    CHECK(cfg.ro_pack_uncapped);
    CHECK(!cfg.ro_pack_reuse);
    CHECK(guest::apply_boot_options_json("{\"ro_pack_uncapped\": false, \"ro_pack_reuse\": true}", cfg));
    CHECK(!cfg.ro_pack_uncapped);
    CHECK(cfg.ro_pack_reuse);
    // Absent or not a boolean: left alone.
    cfg.ro_pack_uncapped = true;
    cfg.ro_pack_reuse = false;
    CHECK(guest::apply_boot_options_json("{\"ro_pack_uncapped\": 1, \"ro_pack_reuse\": \"yes\"}", cfg));
    CHECK(cfg.ro_pack_uncapped);
    CHECK(!cfg.ro_pack_reuse);
    CHECK(guest::apply_boot_options_json("{}", cfg));
    CHECK(cfg.ro_pack_uncapped);
    CHECK(!cfg.ro_pack_reuse);
}

void test_configure() {
    set_env("PG6_RO_PACK_UNCAPPED", nullptr);
    set_env("PG6_RO_PACK_REUSE", nullptr);
    guest::BootConfig cfg;
    cfg.ro_pack_uncapped = true;
    cfg.ro_pack_reuse = false;
    guest::configure_ro_pack(cfg);
    CHECK(gpu::ro_pack::uncapped());
    CHECK(!gpu::ro_pack_reuse::enabled());
    // A set env variable wins over the option, either way.
    set_env("PG6_RO_PACK_UNCAPPED", "0");
    set_env("PG6_RO_PACK_REUSE", "1");
    guest::configure_ro_pack(cfg);
    CHECK(!gpu::ro_pack::uncapped());
    CHECK(gpu::ro_pack_reuse::enabled());
    set_env("PG6_RO_PACK_UNCAPPED", nullptr);
    set_env("PG6_RO_PACK_REUSE", nullptr);
}

}  // namespace

int main() {
    test_json();
    test_configure();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_boot_ro_pack: ok\n");
    return 0;
}
