#include "guest/bink_skip.h"

#include <string>

#include "os/os_shim.h"
#include "os/win32_loader.h"

namespace playgta6::guest {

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
