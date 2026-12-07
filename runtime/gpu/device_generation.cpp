#include "gpu/device_generation.h"

#include <atomic>
#include <mutex>
#include <vector>

#include "os/os_shim.h"

namespace playgta6::gpu::device_generation {

namespace {
std::atomic<uint32_t> g_current{0};
std::mutex g_listeners_mutex;
std::vector<Listener> g_listeners;
}  // namespace

void add_listener(Listener fn) {
    if (fn == nullptr) {
        return;
    }
    std::lock_guard lock(g_listeners_mutex);
    for (Listener l : g_listeners) {
        if (l == fn) {
            return;
        }
    }
    g_listeners.push_back(fn);
}

uint32_t current() noexcept { return g_current.load(std::memory_order_acquire); }

bool note(uint32_t raw) {
    uint32_t seen = g_current.load(std::memory_order_acquire);
    do {
        if (raw <= seen) {
            return false;
        }
    } while (!g_current.compare_exchange_weak(seen, raw, std::memory_order_acq_rel, std::memory_order_acquire));
    std::vector<Listener> listeners;
    {
        std::lock_guard lock(g_listeners_mutex);
        listeners = g_listeners;
    }
    for (Listener l : listeners) {
        l(raw);
    }
    return true;
}

bool poll() { return note(os::wgpu_device_generation()); }

void reset_for_tests() {
    g_current.store(0, std::memory_order_release);
    std::lock_guard lock(g_listeners_mutex);
    g_listeners.clear();
}

}  // namespace playgta6::gpu::device_generation
