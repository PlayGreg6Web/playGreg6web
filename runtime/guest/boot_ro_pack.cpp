#include "guest/boot_ro_pack.h"

#include <charconv>
#include <cstdint>
#include <cstdlib>

#include "gpu/reloc_eviction_policy.h"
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

void apply_json_uint32(std::string_view json, std::string_view key, JsonValueFn json_value, uint32_t& out) {
    const std::string_view v = json_value(json, key);
    uint32_t n = 0;
    const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
    if (!v.empty() && ec == std::errc{} && end == v.data() + v.size()) {
        out = n;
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
    apply_json_uint32(json, "ro_pack_reuse_mb", json_value, config.ro_pack_reuse_mb);
    apply_json_uint32(json, "storage_reloc_cap_mb", json_value, config.storage_reloc_cap_mb);
    apply_json_uint32(json, "storage_reloc_max_entries", json_value, config.storage_reloc_max_entries);
}

void configure_ro_pack(const BootConfig& config) {
    gpu::ro_pack::set_uncapped(env_or("PG6_RO_PACK_UNCAPPED", config.ro_pack_uncapped));
    gpu::ro_pack_reuse::set_enabled(env_or("PG6_RO_PACK_REUSE", config.ro_pack_reuse));
    const char* mb = std::getenv("PG6_RO_PACK_REUSE_MB");
    gpu::ro_pack_reuse::set_store_mb(mb != nullptr ? static_cast<uint32_t>(std::strtoul(mb, nullptr, 10))
                                                   : config.ro_pack_reuse_mb);
    const char* reloc_mb = std::getenv("PG6_STORAGE_RELOC_CAP_MB");  // the native harness reads no boot-options.json
    gpu::reloc_policy::set_soft_max_bytes(
        uint64_t{reloc_mb != nullptr ? static_cast<uint32_t>(std::strtoul(reloc_mb, nullptr, 10)) : config.storage_reloc_cap_mb} << 20);
    gpu::reloc_policy::set_soft_max_entries(config.storage_reloc_max_entries);
}

}  // namespace playgta6::guest
