#pragma once

namespace playgta6::os {

// Internal hook allowing mmdevice's real-time audio service thread (`pg6-mmdevice`) to drive
// AcpHal XMA voice decoding without spawning a separate `pg6-xma` worker thread (#2419, #663).
using AcpHalWakeFn = void (*)(void* user);

// Registers or unregisters an external pump driver (mmdevice's `Engine::run()`).
// While registered (non-null `wake_fn`), `acp_hal_guest` suppresses its standalone fallback
// `pg6-xma` thread (and joins any already-running fallback thread synchronously) and invokes
// `wake_fn(user)` whenever an XMA voice is enabled or its output read offset advances.
// Passing `wake_fn == nullptr` detaches the external driver (if XMA voices remain enabled and
// background pumping is allowed, the standalone fallback worker is started).
void acp_hal_set_external_pump_driver(AcpHalWakeFn wake_fn, void* user);

// Lock-free fast-path check: returns true if at least one XMA context is enabled and background
// pumping is allowed.
bool acp_hal_has_enabled_voices() noexcept;

// Runs one decode pass over all currently enabled XMA contexts (zero-alloc in steady state).
// Returns true if any XMA contexts remain enabled after the pass.
bool acp_hal_pump_once();

}  // namespace playgta6::os
