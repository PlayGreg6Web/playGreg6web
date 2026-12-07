#include "guest/boot_ro_pack.h"

#include <cstdlib>

#include "gpu/ro_pack_cap.h"
#include "gpu/ro_pack_reuse.h"
#include "guest/boot.h"

namespace playgta6::guest {

namespace {

void apply_json_bool(std::string_view json, std::string_view key, JsonValueFn json_value, bool& out) {
    if (const std::string_view v = json_value(json, key); v == "true" || v == "false") {
        out = v == "true";
    }
}

bool env_or(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::strtoul(v, nullptr, 10) != 0 : fallback;
}

}  // namespace

void apply_ro_pack_boot_options(std::string_view json, BootConfig& config, JsonValueFn json_value) {
    apply_json_bool(json, "ro_pack_uncapped", json_value, config.ro_pack_uncapped);
    apply_json_bool(json, "ro_pack_reuse", json_value, config.ro_pack_reuse);
}

void configure_ro_pack(const BootConfig& config) {
    gpu::ro_pack::set_uncapped(env_or("PG6_RO_PACK_UNCAPPED", config.ro_pack_uncapped));
    gpu::ro_pack_reuse::set_enabled(env_or("PG6_RO_PACK_REUSE", config.ro_pack_reuse));
}

}  // namespace playgta6::guest
