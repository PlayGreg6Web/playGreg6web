#include "guest/bink_skip.h"

#include <atomic>
#include <string>

#include "os/os_shim.h"
#include "os/win32_loader.h"
#include "os/xbox_middleware.h"

namespace playgta6::guest {

namespace {
std::atomic<bool> g_bink_skip{false};
}  // namespace

void set_bink_skip(bool skip) {
    g_bink_skip.store(skip, std::memory_order_relaxed);
    pg6_bink_set_skip(skip ? 1 : 0);
}

bool bink_module_left_out(std::string_view file_name) {
    return g_bink_skip.load(std::memory_order_relaxed) &&
           os::win32::canonical_module_name(file_name) == "bink2scarlett.dll";
}

bool drop_bink_module(BootConfig& config) {
    for (size_t i = 1; i < config.modules.size(); ++i) {
        if (os::win32::canonical_module_name(config.modules[i].name) == "bink2scarlett.dll") {
            const std::string line = "guest boot: bink_skip: " + config.modules[i].name +
                                     " left out, Bink imports use the shim and every movie ends at once";
            config.modules.erase(config.modules.begin() + static_cast<std::ptrdiff_t>(i));
            os::log(line);
            return true;
        }
    }
    return false;
}

}  // namespace playgta6::guest
