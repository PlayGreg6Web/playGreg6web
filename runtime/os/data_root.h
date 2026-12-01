// PLAYGTA6_DATA_ROOT: one switch that relocates every per-user data folder (caches, saves, screenshots, keymap.ini, ...)
// under a single root, with the same subfolder names as <app data>/playgta6. Unset or empty: callers keep their own
// defaults. The tools read the same variable (tools/data_root.py); explicit per-location options (--save-dir,
// --dawn-cache, ...) still win over it. Header-only, standard library only.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <string>

namespace playgta6::os {

// The configured root, or "" when PLAYGTA6_DATA_ROOT is unset or blank.
inline std::string data_root_override() {
    const char* v = std::getenv("PLAYGTA6_DATA_ROOT");
    if (v == nullptr) return "";
    std::string s(v);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    return s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
}

// "<root>/<name>" when a data root is configured, else an empty path (the caller uses its own default).
inline std::filesystem::path data_root_subdir(const std::string& name) {
    const std::string root = data_root_override();
    if (root.empty()) return {};
    return std::filesystem::path(root) / name;
}

}  // namespace playgta6::os
