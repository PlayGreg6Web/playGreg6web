// PLAYGTA6_DATA_ROOT (os/data_root.h): with the variable set, every per-user default location lives under the
// root with its usual subfolder name; unset, the defaults are untouched. No GPU, no game files.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "gpu/native_exec/blob_cache.h"
#include "gpu/native_exec/screenshot_model.h"
#include "gpu/pipeline_prewarm_host.h"
#include "guest/keymap.h"
#include "os/data_root.h"
#include "os/xgamesave_local.h"

namespace fs = std::filesystem;

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_data_root.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void set_root(const std::string& v) {
#ifdef _WIN32
    _putenv_s("PLAYGTA6_DATA_ROOT", v.c_str());  // an empty value removes the variable
#else
    if (v.empty()) unsetenv("PLAYGTA6_DATA_ROOT"); else setenv("PLAYGTA6_DATA_ROOT", v.c_str(), 1);
#endif
}
}  // namespace

int main() {
    namespace os = playgta6::os;
    namespace ne = playgta6::gpu::native_exec;

    set_root("");
    const std::string default_saves = os::gdk::gamesave::default_save_dir();
    const std::string default_dawn = ne::BlobCache::default_root();
    const std::string default_warm = playgta6::gpu::default_warm_list_path("t");
    const fs::path default_shots = ne::default_screenshot_dir();
    CHECK(os::data_root_override().empty());
    CHECK(os::data_root_subdir("saves").empty());

    set_root("   ");
    CHECK(os::data_root_override().empty());
    CHECK(os::gdk::gamesave::default_save_dir() == default_saves);

    const fs::path root = fs::temp_directory_path() / "pg6-data-root-test";
    fs::remove_all(root);
    set_root("  " + root.string() + "  ");
    CHECK(os::data_root_override() == root.string());
    CHECK(os::data_root_subdir("objcache") == root / "objcache");
    CHECK(fs::path(os::gdk::gamesave::default_save_dir()) == root / "saves");
    CHECK(fs::path(ne::BlobCache::default_root()) == root / "dawn-cache");
    CHECK(ne::default_screenshot_dir() == root / "screenshots");
    CHECK(fs::path(playgta6::gpu::default_warm_list_path("my title")) == root / "pipeline-warm" / "my_title.pg6w");

    {  // keymap.ini is written (with the defaults) into the root on the first run
        playgta6::guest::keymap::Keymap km;
        std::vector<std::string> errors;
        std::string used;
        CHECK(playgta6::guest::keymap::load_keymap("", km, errors, used));
        CHECK(fs::path(used) == root / "keymap.ini");
        CHECK(fs::exists(root / "keymap.ini"));
    }

    set_root("");
    CHECK(os::gdk::gamesave::default_save_dir() == default_saves);
    CHECK(ne::BlobCache::default_root() == default_dawn);
    CHECK(playgta6::gpu::default_warm_list_path("t") == default_warm);
    CHECK(ne::default_screenshot_dir() == default_shots);
    fs::remove_all(root);

    if (g_failures) return 1;
    std::printf("test_data_root: ok\n");
    return 0;
}
