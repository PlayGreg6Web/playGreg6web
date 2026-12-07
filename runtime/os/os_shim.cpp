#include "os/os_shim.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <shared_mutex>

#include "os/httpfs_mailbox.h"
#include "os/thread_state_table.h"
#include "os/threading.h"
#include "os/win32_kernel.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

extern "C" {
EM_IMPORT(host_log) void host_log(const char* ptr, size_t len);
EM_IMPORT(host_httpfs_open) int32_t host_httpfs_open(const char* ptr, size_t len);
EM_IMPORT(host_httpfs_read) int64_t host_httpfs_read(int32_t handle, uint64_t offset, void* dst, size_t len);
EM_IMPORT(host_httpfs_close) void host_httpfs_close(int32_t handle);
EM_IMPORT(host_httpfs_readv) int32_t host_httpfs_readv(void* items, size_t count);
EM_IMPORT(host_httpfs_stat) int64_t host_httpfs_stat(const char* ptr, size_t len);
EM_IMPORT(host_wgpu_submit) void host_wgpu_submit(const uint8_t* ptr, size_t len);
EM_IMPORT(host_wgpu_device_generation) uint32_t host_wgpu_device_generation();

EMSCRIPTEN_KEEPALIVE void playgta6_attach_httpfs_mailbox(playgta6::os::HttpfsMailbox* mailbox) {
    playgta6::os::httpfs_attach_mailbox(mailbox);
}
}
#else
#include <cstdio>
#endif

namespace playgta6::os {

namespace {

struct AttachedHttpfsState {
    SrwLock lock;
    std::atomic<bool> has_client{false};
    std::shared_ptr<HttpfsMailboxClient> owned_client;
    HttpfsMailboxClient* external_client = nullptr;
};

AttachedHttpfsState& httpfs_state() {
    static AttachedHttpfsState state;
    return state;
}

struct ActiveHttpfsLease {
    std::shared_ptr<HttpfsMailboxClient> owned;
    HttpfsMailboxClient* client = nullptr;
};

ActiveHttpfsLease acquire_httpfs_client() {
    auto& st = httpfs_state();
    if (!st.has_client.load(std::memory_order_acquire)) {
        return ActiveHttpfsLease{};
    }
    std::shared_lock<SrwLock> guard(st.lock);
    if (st.external_client != nullptr) {
        return ActiveHttpfsLease{nullptr, st.external_client};
    }
    if (st.owned_client != nullptr) {
        return ActiveHttpfsLease{st.owned_client, st.owned_client.get()};
    }
    return ActiveHttpfsLease{};
}

}  // namespace

namespace {
std::atomic<LogTap> g_log_tap{nullptr};
}  // namespace

void set_log_tap(LogTap tap) {
    g_log_tap.store(tap, std::memory_order_release);
}

void log(std::string_view message) {
    if (const LogTap tap = g_log_tap.load(std::memory_order_acquire)) {
        tap(message);
    }
#ifdef __EMSCRIPTEN__
    host_log(message.data(), message.size());
#else
    std::fwrite(message.data(), 1, message.size(), stderr);
    std::fputc('\n', stderr);
#endif
}

void httpfs_attach_mailbox(HttpfsMailbox* mailbox) {
    auto& st = httpfs_state();
    std::unique_lock<SrwLock> guard(st.lock);
    st.external_client = nullptr;
    if (mailbox != nullptr) {
        st.owned_client = std::make_shared<HttpfsMailboxClient>(mailbox);
    } else {
        st.owned_client.reset();
    }
    st.has_client.store(st.owned_client != nullptr, std::memory_order_release);
}

void httpfs_attach_client(HttpfsMailboxClient* client) {
    auto& st = httpfs_state();
    std::unique_lock<SrwLock> guard(st.lock);
    st.owned_client.reset();
    st.external_client = client;
    st.has_client.store(client != nullptr, std::memory_order_release);
}

bool httpfs_has_attached_mailbox() {
    return httpfs_state().has_client.load(std::memory_order_acquire);
}

int32_t httpfs_open(std::string_view rel_path) {
    if (auto lease = acquire_httpfs_client(); lease.client != nullptr) {
        return lease.client->open(rel_path);
    }
#ifdef __EMSCRIPTEN__
    return host_httpfs_open(rel_path.data(), rel_path.size());
#else
    (void)rel_path;
    return -1;
#endif
}

int64_t httpfs_read(int32_t handle, uint64_t offset, void* dst, size_t len) {
    const thread_state::Scope io_state(thread_state::State::HostIo, "read", offset);
    if (auto lease = acquire_httpfs_client(); lease.client != nullptr) {
        return lease.client->read(handle, offset, dst, len);
    }
#ifdef __EMSCRIPTEN__
    return host_httpfs_read(handle, offset, dst, len);
#else
    (void)handle;
    (void)offset;
    (void)dst;
    (void)len;
    return -1;
#endif
}

bool httpfs_readv(HttpfsReadvItem* items, size_t n) {
    if (n == 0 || n > kHttpfsMaxReadv) {
        return false;
    }
    const thread_state::Scope io_state(thread_state::State::HostIo, "readv", n);
    if (auto lease = acquire_httpfs_client(); lease.client != nullptr) {
        lease.client->readv(items, n);
        return true;
    }
#ifdef __EMSCRIPTEN__
    // Wire layout shared with the JS host_httpfs_readv: i32 handle, i32 pad, u64 offset, u64 dst,
    // u64 len, i64 result (40 bytes).
    struct Wire {
        int32_t handle;
        int32_t pad;
        uint64_t offset;
        uint64_t dst;
        uint64_t len;
        int64_t result;
    };
    static_assert(sizeof(Wire) == 40);
    Wire wire[kHttpfsMaxReadv];
    for (size_t i = 0; i < n; ++i) {
        wire[i] = Wire{items[i].handle, 0, items[i].offset, reinterpret_cast<uint64_t>(items[i].dst),
                       static_cast<uint64_t>(items[i].len), -1};
    }
    if (host_httpfs_readv(wire, n) != 0) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        items[i].result = wire[i].result;
    }
    return true;
#else
    return false;
#endif
}

void httpfs_close(int32_t handle) {
    if (auto lease = acquire_httpfs_client(); lease.client != nullptr) {
        (void)lease.client->close(handle);
        return;
    }
#ifdef __EMSCRIPTEN__
    host_httpfs_close(handle);
#else
    (void)handle;
#endif
}

int64_t httpfs_stat(std::string_view rel_path) {
    if (auto lease = acquire_httpfs_client(); lease.client != nullptr) {
        return lease.client->stat(rel_path);
    }
#ifdef __EMSCRIPTEN__
    return host_httpfs_stat(rel_path.data(), rel_path.size());
#else
    (void)rel_path;
    return -38;
#endif
}

namespace {
std::atomic<WgpuSubmitObserver> g_wgpu_observer{nullptr};
}  // namespace

void set_wgpu_submit_observer(WgpuSubmitObserver observer) {
    g_wgpu_observer.store(observer, std::memory_order_release);
}

void wgpu_submit(const uint8_t* data, size_t len) {
    if (WgpuSubmitObserver observer = g_wgpu_observer.load(std::memory_order_acquire)) {
        observer(data, len);
    }
#ifdef __EMSCRIPTEN__
    // Blocks on packet-ring backpressure while the GPU worker is behind (#2419): host time only.
    win32::HostGpuWaitScope gpu_wait;
    const thread_state::Scope ring_state(thread_state::State::GpuSubmit, "wgpu_submit", len);
    host_wgpu_submit(data, len);
#else
    (void)data;
    (void)len;
#endif
}

uint32_t wgpu_device_generation() {
#ifdef __EMSCRIPTEN__
    return host_wgpu_device_generation();  // optional import: the loader's fallback returns 0
#else
    return 0;
#endif
}

}  // namespace playgta6::os
