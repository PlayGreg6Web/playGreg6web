#pragma once
// B4 bink_skip (boot option "bink_skip", `--bink-skip`): a dev boot that skips Bink2 decoding. The
// guest Bink2Scarlett.dll is left out of the boot, so the title's Bink imports bind to the
// no-decoder shim (os/xbox_middleware.h), which opens each in-memory movie from its header and
// ends it at once (pg6_bink_set_skip): the title sees every video finished.

#include "guest/boot.h"

namespace playgta6::guest {

// Removes a guest Bink2Scarlett.dll (one of modules[1..]) from `config`; true if one was removed.
bool drop_bink_module(BootConfig& config);

// The current boot's bink_skip (run_boot sets it; it also switches the shim, pg6_bink_set_skip).
void set_bink_skip(bool skip);
// True for Bink2Scarlett.dll while bink_skip is on: a program boot does not register that module
// (register_program_modules), because its image was never mapped.
bool bink_module_left_out(std::string_view file_name);

}  // namespace playgta6::guest
