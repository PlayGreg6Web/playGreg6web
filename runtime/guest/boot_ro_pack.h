#pragma once
// ro_pack boot options (#2419): `ro_pack_uncapped`, `ro_pack_reuse` and `ro_pack_reuse_mb` of the boot
// options JSON and their env overrides (PG6_RO_PACK_UNCAPPED, PG6_RO_PACK_REUSE, PG6_RO_PACK_REUSE_MB),
// and the storage relocation cache's soft bounds (`storage_reloc_cap_mb` or env PG6_STORAGE_RELOC_CAP_MB, `storage_reloc_max_entries`),
// kept out of boot.cpp.

#include <string_view>

namespace playgta6::guest {

struct BootConfig;

// Looks up `"key":` in a flat JSON object (the value text, empty if absent).
using JsonValueFn = std::string_view (*)(std::string_view json, std::string_view key);

// Reads the ro_pack options out of `json` into `config` (a key that is absent or has the wrong type is left alone).
void apply_ro_pack_boot_options(std::string_view json, BootConfig& config, JsonValueFn json_value);

// Applies `config`'s ro_pack options (and storage relocation bounds) to the gpu module; an env variable that is set overrides its option.
void configure_ro_pack(const BootConfig& config);

}  // namespace playgta6::guest
