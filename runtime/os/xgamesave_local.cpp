#include "os/xgamesave_local.h"

#include "os/data_root.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <string_view>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace playgta6::os::gdk::gamesave {

namespace fs = std::filesystem;

namespace {

// Writer-fair RW lock: prevents Linux glibc pthread_rwlock_t (PTHREAD_RWLOCK_PREFER_READER_NP)
// writer starvation under continuous concurrent readers while staying -fno-exceptions safe.
class FairRwLock {
public:
    void lock_shared() {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return !writer_active_ && waiting_writers_ == 0; });
        ++active_readers_;
    }

    void unlock_shared() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (--active_readers_ == 0 && waiting_writers_ > 0) {
            cv_.notify_all();
        }
    }

    void lock() {
        std::unique_lock<std::mutex> lock(mutex_);
        ++waiting_writers_;
        cv_.wait(lock, [&] { return !writer_active_ && active_readers_ == 0; });
        --waiting_writers_;
        writer_active_ = true;
    }

    void unlock() {
        std::lock_guard<std::mutex> lock(mutex_);
        writer_active_ = false;
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t active_readers_ = 0;
    size_t waiting_writers_ = 0;
    bool writer_active_ = false;
};

FairRwLock g_mutex;  // shared for reads/enumerations, exclusive for mutations
std::string g_save_dir;  // "" = default_save_dir()
std::string g_legacy_root;  // set when the default root fell back to the legacy one (never with an explicit dir)
std::set<std::string> g_changed;  // paths changed since the host last took them (browser persistence)
std::atomic<uint64_t> g_dirty_generation{0};
std::atomic<uint64_t> g_temp_counter{0};
std::atomic<int> g_crash_point{0};

// Flushes a file's data to stable storage (best effort; false when it could not be opened).
bool sync_path(const fs::path& p, bool directory) {
#if defined(_WIN32)
    if (directory) {
        return true;  // NTFS journals renames; directories cannot be flushed through the Win32 file API
    }
    HANDLE h = CreateFileW(p.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const bool ok = FlushFileBuffers(h) != 0;
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(p.c_str(), directory ? (O_RDONLY | O_DIRECTORY) : O_RDONLY);
    if (fd < 0) {
        return false;
    }
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

void mark_changed(const fs::path& p) {
    g_changed.insert(p.generic_string());
    g_dirty_generation.fetch_add(1);
}

constexpr size_t kMaxEncodedChars = 240;  // keeps "c-"/"b-" + name inside a path component

bool plain_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
}

size_t encoded_length(std::string_view name) {
    size_t n = 0;
    for (unsigned char c : name) {
        if (plain_char(c)) {
            n += 1;
        } else if (c >= 'A' && c <= 'Z') {
            n += 2;
        } else {
            n += 3;
        }
    }
    return n;
}

// [a-z0-9_-] stay; an upper-case letter becomes '^' + lower-case; the rest %XX.
std::string encode(std::string_view name) {
    static constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(encoded_length(name));
    for (unsigned char c : name) {
        if (plain_char(c)) {
            out.push_back(static_cast<char>(c));
        } else if (c >= 'A' && c <= 'Z') {
            out.push_back('^');
            out.push_back(static_cast<char>(c - 'A' + 'a'));
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        }
    }
    return out;
}

bool decode(std::string_view text, std::string* out) {
    auto nib = [](char h) { return h >= '0' && h <= '9' ? h - '0' : h >= 'A' && h <= 'F' ? h - 'A' + 10 : -1; };
    if (out != nullptr) {
        out->clear();
        out->reserve(text.size());
    }
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '^' && i + 1 < text.size() && text[i + 1] >= 'a' && text[i + 1] <= 'z') {
            const char ch = static_cast<char>(text[++i] - 'a' + 'A');
            if (out != nullptr) {
                out->push_back(ch);
            }
        } else if (c == '%' && i + 2 < text.size()) {
            const int hi = nib(text[i + 1]);
            const int lo = nib(text[i + 2]);
            if (hi < 0 || lo < 0) {
                return false;
            }
            if (out != nullptr) {
                out->push_back(static_cast<char>(hi * 16 + lo));
            }
            i += 2;
        } else if (plain_char(static_cast<unsigned char>(c))) {
            if (out != nullptr) {
                out->push_back(c);
            }
        } else {
            return false;
        }
    }
    return true;
}

bool valid_name(std::string_view name, size_t max_chars) {
    if (name.empty() || name.size() > max_chars) {
        return false;
    }
    size_t enc_len = 0;
    for (unsigned char c : name) {
        if (c < 0x20 || c == 0x7f) {
            return false;
        }
        if (plain_char(c)) {
            enc_len += 1;
        } else if (c >= 'A' && c <= 'Z') {
            enc_len += 2;
        } else {
            enc_len += 3;
        }
        if (enc_len > kMaxEncodedChars) {
            return false;
        }
    }
    return true;
}

constexpr const char* kDisplayNameFile = ".display-name";

std::string read_display_name(const fs::path& container) {
    std::ifstream in(container / kDisplayNameFile, std::ios::binary);
    if (!in) {
        return {};
    }
    char buf[kMaxDisplayNameChars + 1];
    in.read(buf, static_cast<std::streamsize>(sizeof(buf)));
    const std::streamsize got = in.gcount();
    if (got <= 0 || static_cast<size_t>(got) > kMaxDisplayNameChars) {
        return {};
    }
    return std::string(buf, static_cast<size_t>(got));
}

fs::path container_path(const std::string& root, std::string_view name) {
    return fs::path(root) / ("c-" + encode(name));
}
fs::path blob_path(const fs::path& container, std::string_view name) {
    return container / ("b-" + encode(name));
}

// Fast stats scan of a container directory without constructing a std::map of decoded names.
void scan_container_stats(const fs::path& container, uint32_t* blob_count, uint64_t* total_size,
                          uint64_t* newest_ticks = nullptr) {
    uint32_t count = 0;
    uint64_t bytes = 0;
    std::chrono::system_clock::time_point now_sys{};
    fs::file_time_type now_file{};
    if (newest_ticks != nullptr) {
        now_sys = std::chrono::system_clock::now();
        now_file = fs::file_time_type::clock::now();
    }
    std::error_code ec;
    for (fs::directory_iterator it(container, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        if (file.size() < 2 || file[0] != 'b' || file[1] != '-' ||
            !decode(std::string_view(file).substr(2), nullptr) || !it->is_regular_file(ec)) {
            continue;
        }
        const uint64_t sz = static_cast<uint64_t>(it->file_size(ec));
        if (ec) {
            ec.clear();
            continue;
        }
        ++count;
        bytes += sz;
        if (newest_ticks != nullptr) {
            const auto ft = it->last_write_time(ec);
            if (!ec) {
                const auto sys =
                    now_sys + std::chrono::duration_cast<std::chrono::system_clock::duration>(ft - now_file);
                const auto secs = std::chrono::duration_cast<std::chrono::seconds>(sys.time_since_epoch()).count();
                const uint64_t ticks = secs > 0 ? (static_cast<uint64_t>(secs) + 11644473600ull) * 10000000ull : 0;
                *newest_ticks = std::max(*newest_ticks, ticks);
            } else {
                ec.clear();
            }
        }
    }
    if (blob_count != nullptr) {
        *blob_count = count;
    }
    if (total_size != nullptr) {
        *total_size = bytes;
    }
}

// Blob files of a container: name -> size. Temp files and foreign files are skipped.
std::map<std::string, uint64_t> list_blobs(const fs::path& container) {
    std::map<std::string, uint64_t> out;
    std::error_code ec;
    std::string name;
    for (fs::directory_iterator it(container, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        if (file.size() < 2 || file[0] != 'b' || file[1] != '-' ||
            !decode(std::string_view(file).substr(2), &name) || !it->is_regular_file(ec)) {
            continue;
        }
        const uint64_t sz = static_cast<uint64_t>(it->file_size(ec));
        if (ec) {
            ec.clear();
            continue;
        }
        out.emplace(name, sz);
    }
    return out;
}

uint64_t used_bytes(const std::string& root, std::string_view skip_container_dir = {}) {
    uint64_t total = 0;
    std::error_code ec;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        if (file.size() >= 2 && file[0] == 'c' && file[1] == '-' && file != skip_container_dir &&
            it->is_directory(ec)) {
            uint64_t c_bytes = 0;
            scan_container_stats(it->path(), nullptr, &c_bytes);
            total += c_bytes;
        }
    }
    return total;
}

void remove_stale_temps(const fs::path& container) {
    std::error_code ec;
    for (fs::directory_iterator it(container, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename().string().compare(0, 5, ".tmp-") == 0) {
            fs::remove(it->path(), ec);
        }
    }
}

// Finishes or rolls back a swap that a crash interrupted: ".old-<c-dir>-N" is the previous
// container (restored when the container is missing, removed when the new container is in place),
// ".new-<c-dir>-N" an unfinished copy. Also removes stale ".tmp-*" files inside containers.
void recover_swaps(const std::string& root) {
    std::error_code ec;
    std::vector<fs::path> olds;
    std::vector<fs::path> news;
    std::vector<fs::path> containers;
    for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        if (file.compare(0, 5, ".old-") == 0) {
            olds.push_back(it->path());
        } else if (file.compare(0, 5, ".new-") == 0) {
            news.push_back(it->path());
        } else if (file.compare(0, 2, "c-") == 0 && it->is_directory(ec)) {
            containers.push_back(it->path());
        }
    }
    bool root_changed = false;
    for (const fs::path& p : olds) {
        const std::string body = p.filename().string().substr(5);
        const size_t dash = body.rfind('-');
        if (dash == std::string::npos || dash == 0 || dash + 1 >= body.size()) {
            fs::remove_all(p, ec);
            continue;
        }
        const std::string target = body.substr(0, dash);
        const std::string suffix = body.substr(dash + 1);
        const bool numeric_suffix =
            std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return c >= '0' && c <= '9'; });
        if (target.compare(0, 2, "c-") != 0 || !numeric_suffix) {
            fs::remove_all(p, ec);
            continue;
        }
        const fs::path dest = fs::path(root) / target;
        if (fs::exists(dest, ec)) {
            fs::remove_all(p, ec);
        } else {
            fs::rename(p, dest, ec);
            if (!ec) {
                root_changed = true;
                containers.push_back(dest);
                mark_changed(dest);
            }
        }
    }
    for (const fs::path& p : news) {
        fs::remove_all(p, ec);
    }
    for (const fs::path& c : containers) {
        remove_stale_temps(c);
    }
    if (root_changed) {
        sync_path(fs::path(root), true);
    }
}

}  // namespace

void Store::set_test_crash_point(int point) {
    g_crash_point.store(point);
}

bool valid_container_name(const std::string& name) {
    return valid_name(name, kMaxContainerNameChars);
}

bool valid_blob_name(const std::string& name) {
    return valid_name(name, kMaxBlobNameChars);
}

void set_save_dir(const std::string& dir) {
    std::unique_lock<FairRwLock> lock(g_mutex);
    g_save_dir = dir;
    g_legacy_root.clear();
}

namespace {
std::string app_data_base() {
#if defined(__EMSCRIPTEN__)
    return "";
#elif defined(_WIN32)
    const char* v = std::getenv("LOCALAPPDATA");
    return v ? v : "";
#elif defined(__APPLE__)
    const char* v = std::getenv("HOME");
    return v ? std::string(v) + "/Library/Application Support" : "";
#else
    if (const char* v = std::getenv("XDG_DATA_HOME")) return v;
    if (const char* h = std::getenv("HOME")) return std::string(h) + "/.local/share";
    return "";
#endif
}

std::string root_under_base(const char* app) {
    const std::string base = app_data_base();
    return base.empty() ? "pg6-saves" : (fs::path(base) / app / "saves").string();
}
}  // namespace

std::string default_save_dir() {
    if (const auto rooted = playgta6::os::data_root_subdir("saves"); !rooted.empty()) return rooted.string();
    return root_under_base("playgta6");
}

std::string legacy_save_dir() { return root_under_base("playgta6web"); }

bool root_has_containers(const std::string& root, const std::string& configuration_id) {
    const std::string cfg = configuration_id.empty() ? "default" : encode(configuration_id);
    std::error_code ec;
    for (fs::directory_iterator it(fs::path(root) / cfg / "local", ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename().string().compare(0, 2, "c-") == 0 && it->is_directory(ec)) {
            return true;
        }
    }
    return false;
}

std::string resolve_save_root(const std::string& explicit_dir, const std::string& canonical,
                              const std::string& legacy, const std::string& configuration_id, bool* used_legacy) {
    if (used_legacy != nullptr) *used_legacy = false;
    if (!explicit_dir.empty()) return explicit_dir;
    if (canonical != legacy && !root_has_containers(canonical, configuration_id) &&
        root_has_containers(legacy, configuration_id)) {
        if (used_legacy != nullptr) *used_legacy = true;
        return legacy;
    }
    return canonical;
}

std::string save_dir() {
    std::shared_lock<FairRwLock> lock(g_mutex);
    if (!g_save_dir.empty()) return g_save_dir;
    return g_legacy_root.empty() ? default_save_dir() : g_legacy_root;
}

void flush_all() {
    std::unique_lock<FairRwLock> lock(g_mutex);
    const fs::path root = !g_save_dir.empty() ? fs::path(g_save_dir)
                          : !g_legacy_root.empty() ? fs::path(g_legacy_root) : fs::path(default_save_dir());
    std::error_code ec;
    for (fs::recursive_directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
        const bool dir = it->is_directory(ec);
        if (dir || it->is_regular_file(ec)) {
            sync_path(it->path(), dir);
        }
    }
}

bool storage_dirty() { return g_dirty_generation.load(std::memory_order_relaxed) != 0; }
uint64_t storage_generation() { return g_dirty_generation.load(std::memory_order_relaxed); }

std::vector<std::string> take_changed_paths() {
    std::unique_lock<FairRwLock> lock(g_mutex);
    std::vector<std::string> out(g_changed.begin(), g_changed.end());
    g_changed.clear();
    return out;
}

Store::Store(const std::string& root, uint64_t quota_bytes) : root_(root), quota_(quota_bytes) {
    std::error_code ec;
    fs::create_directories(root_, ec);
    std::unique_lock<FairRwLock> lock(g_mutex);
    recover_swaps(root_);
}

HResult Store::remaining_quota(int64_t* out) const {
    if (out == nullptr) {
        return E_INVALIDARG_HR;
    }
    std::shared_lock<FairRwLock> lock(g_mutex);
    const uint64_t used = used_bytes(root_);
    *out = used >= quota_ ? 0 : static_cast<int64_t>(quota_ - used);
    return S_OK_HR;
}

HResult Store::create_container(const std::string& name) {
    if (!valid_name(name, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    std::unique_lock<FairRwLock> lock(g_mutex);
    const fs::path path = container_path(root_, name);
    std::error_code ec;
    const bool created = fs::create_directories(path, ec);
    if (ec) {
        return E_FAIL_HR;
    }
    remove_stale_temps(path);
    if (created) {
        sync_path(fs::path(root_), true);
        mark_changed(path);
    }
    return S_OK_HR;
}

HResult Store::delete_container(const std::string& name) {
    if (!valid_name(name, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    std::unique_lock<FairRwLock> lock(g_mutex);
    const fs::path path = container_path(root_, name);
    std::error_code ec;
    if (!fs::is_directory(path, ec)) {
        return S_OK_HR;  // deleting a container that is not there succeeds
    }
    fs::remove_all(path, ec);
    if (!ec) {
        sync_path(fs::path(root_), true);
        mark_changed(path);
    }
    return ec ? E_FAIL_HR : S_OK_HR;
}

HResult Store::enumerate_containers(const std::string& prefix, std::vector<ContainerInfo>* out) const {
    if (out == nullptr) {
        return E_INVALIDARG_HR;
    }
    out->clear();
    std::shared_lock<FairRwLock> lock(g_mutex);
    std::error_code ec;
    for (fs::directory_iterator it(root_, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        ContainerInfo info;
        if (file.size() < 2 || file[0] != 'c' || file[1] != '-' ||
            !decode(std::string_view(file).substr(2), &info.name) || !it->is_directory(ec) ||
            info.name.compare(0, prefix.size(), prefix) != 0) {
            continue;
        }
        info.display_name = read_display_name(it->path());
        scan_container_stats(it->path(), &info.blob_count, &info.total_size, &info.last_modified);
        out->push_back(std::move(info));
    }
    std::sort(out->begin(), out->end(), [](const ContainerInfo& a, const ContainerInfo& b) { return a.name < b.name; });
    return S_OK_HR;
}

HResult Store::get_container_info(const std::string& name, ContainerInfo* out) const {
    if (out == nullptr) {
        return E_INVALIDARG_HR;
    }
    *out = ContainerInfo{};
    if (!valid_name(name, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    std::shared_lock<FairRwLock> lock(g_mutex);
    const fs::path path = container_path(root_, name);
    std::error_code ec;
    if (!fs::is_directory(path, ec)) {
        return E_GS_NO_SUCH_CONTAINER;
    }
    out->name = name;
    out->display_name = read_display_name(path);
    scan_container_stats(path, &out->blob_count, &out->total_size, &out->last_modified);
    return S_OK_HR;
}

HResult Store::enumerate_blobs(const std::string& container, std::vector<BlobInfo>* out) const {
    if (out == nullptr) {
        return E_INVALIDARG_HR;
    }
    out->clear();
    if (!valid_name(container, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    std::shared_lock<FairRwLock> lock(g_mutex);
    const fs::path path = container_path(root_, container);
    std::error_code ec;
    if (!fs::is_directory(path, ec)) {
        return E_GS_NO_SUCH_CONTAINER;
    }
    std::string name;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string file = it->path().filename().string();
        if (file.size() < 2 || file[0] != 'b' || file[1] != '-' ||
            !decode(std::string_view(file).substr(2), &name) || !it->is_regular_file(ec)) {
            continue;
        }
        const uint64_t sz = static_cast<uint64_t>(it->file_size(ec));
        if (ec) {
            ec.clear();
            continue;
        }
        out->push_back(BlobInfo{name, static_cast<uint32_t>(sz)});
    }
    std::sort(out->begin(), out->end(), [](const BlobInfo& a, const BlobInfo& b) { return a.name < b.name; });
    return S_OK_HR;
}

HResult Store::read_blob(const std::string& container, const std::string& blob, std::vector<uint8_t>* out) const {
    if (out == nullptr) {
        return E_INVALIDARG_HR;
    }
    out->clear();
    if (!valid_name(container, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    if (!valid_name(blob, kMaxBlobNameChars)) {
        return E_INVALIDARG_HR;
    }
    std::shared_lock<FairRwLock> lock(g_mutex);
    const fs::path dir = container_path(root_, container);
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return E_GS_NO_SUCH_CONTAINER;
    }
    std::ifstream in(blob_path(dir, blob), std::ios::binary | std::ios::ate);
    if (!in) {
        return E_GS_BLOB_NOT_FOUND;
    }
    const std::streampos end_pos = in.tellg();
    if (end_pos >= 0) {
        const size_t size = static_cast<size_t>(end_pos);
        in.seekg(0, std::ios::beg);
        if (size > 0) {
            out->resize(size);
            in.read(reinterpret_cast<char*>(out->data()), static_cast<std::streamsize>(size));
            const std::streamsize got = in.gcount();
            if (in.bad() || static_cast<size_t>(got) != size) {
                out->clear();
                return E_FAIL_HR;
            }
        }
        return S_OK_HR;
    }
    // Fallback when stream size is unavailable: chunked read.
    in.clear();
    in.seekg(0, std::ios::beg);
    char chunk[16384];
    while (in.read(chunk, sizeof(chunk)) || in.gcount() > 0) {
        const auto got = static_cast<size_t>(in.gcount());
        out->insert(out->end(), reinterpret_cast<const uint8_t*>(chunk),
                    reinterpret_cast<const uint8_t*>(chunk) + got);
    }
    if (in.bad()) {
        out->clear();
        return E_FAIL_HR;
    }
    return S_OK_HR;
}

HResult Store::submit_update(const std::string& container, const std::vector<BlobWrite>& writes,
                             const std::vector<std::string>& deletes) {
    return submit_update(container, writes, deletes, nullptr, false);
}

HResult Store::submit_update(const std::string& container, const std::vector<BlobWrite>& writes,
                             const std::vector<std::string>& deletes, const std::string* display_name,
                             bool create_if_missing) {
    if (!valid_name(container, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    if (display_name != nullptr && display_name->size() > kMaxDisplayNameChars) {
        return E_INVALIDARG_HR;
    }
    for (const BlobWrite& w : writes) {
        if (!valid_name(w.name, kMaxBlobNameChars)) {
            return E_INVALIDARG_HR;
        }
    }
    uint64_t update_bytes = 0;
    for (const BlobWrite& w : writes) {
        if (w.data.size() > kMaxBlobBytes || update_bytes > kMaxUpdateBytes - w.data.size()) {
            return E_GS_UPDATE_TOO_BIG;
        }
        update_bytes += w.data.size();
    }
    for (const std::string& d : deletes) {
        if (!valid_name(d, kMaxBlobNameChars)) {
            return E_INVALIDARG_HR;
        }
    }
    std::unique_lock<FairRwLock> lock(g_mutex);
    const std::string base = "c-" + encode(container);
    const fs::path root_path(root_);
    const fs::path dir = root_path / base;
    std::error_code ec;
    const bool existed = fs::is_directory(dir, ec);
    if (!existed && !create_if_missing) {
        return E_GS_NO_SUCH_CONTAINER;
    }
    if (!existed) {
        fs::create_directories(root_path, ec);
        if (ec) {
            return E_FAIL_HR;
        }
    }
    // Quota: bytes after the update (writes apply first, then deletes). Scan `dir` once and sum
    // all other containers separately to avoid scanning `dir` twice.
    std::map<std::string, uint64_t> sizes = existed ? list_blobs(dir) : std::map<std::string, uint64_t>{};
    uint64_t total = used_bytes(root_, existed ? std::string_view(base) : std::string_view{});
    for (const auto& entry : sizes) {
        total += entry.second;
    }
    auto drop = [&](const std::string& name) {
        auto it = sizes.find(name);
        if (it != sizes.end()) {
            total -= it->second;
            sizes.erase(it);
        }
    };
    for (const BlobWrite& w : writes) {
        drop(w.name);
        sizes[w.name] = w.data.size();
        total += w.data.size();
    }
    for (const std::string& d : deletes) {
        drop(d);
    }
    if (total > quota_) {
        return E_GS_QUOTA_EXCEEDED;
    }
    // Build the complete new container next to the old one: existing files are hard-linked (or
    // copied), written blobs are fresh files, deleted blobs are left out.
    const std::string tag = "-" + std::to_string(g_temp_counter.fetch_add(1, std::memory_order_relaxed));
    const fs::path fresh = root_path / (".new-" + base + tag);
    const fs::path aside = root_path / (".old-" + base + tag);
    auto fail = [&]() {
        fs::remove_all(fresh, ec);
        return E_FAIL_HR;
    };
    fs::remove_all(fresh, ec);
    if (!fs::create_directory(fresh, ec) || ec) {
        return fail();
    }
    const bool write_display = display_name != nullptr && !display_name->empty();
    std::vector<std::string> write_files;
    write_files.reserve(writes.size());
    std::vector<std::string> delete_files;
    delete_files.reserve(deletes.size());
    std::vector<std::string> replaced;
    replaced.reserve(writes.size() + deletes.size() + (write_display ? 1u : 0u));
    for (const BlobWrite& w : writes) {
        std::string fn = "b-" + encode(w.name);
        replaced.push_back(fn);
        write_files.push_back(std::move(fn));
    }
    for (const std::string& d : deletes) {
        std::string fn = "b-" + encode(d);
        replaced.push_back(fn);
        delete_files.push_back(std::move(fn));
    }
    if (write_display) {
        replaced.emplace_back(kDisplayNameFile);
    }
    std::sort(replaced.begin(), replaced.end());
    replaced.erase(std::unique(replaced.begin(), replaced.end()), replaced.end());

    if (existed) {
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const std::string file = it->path().filename().string();
            if (file.compare(0, 5, ".tmp-") == 0 ||
                std::binary_search(replaced.begin(), replaced.end(), file) ||
                !it->is_regular_file(ec)) {
                continue;
            }
            std::error_code link_ec;
            fs::create_hard_link(it->path(), fresh / file, link_ec);
            if (link_ec) {
                fs::copy_file(it->path(), fresh / file, fs::copy_options::overwrite_existing, ec);
                if (ec) {
                    return fail();
                }
            }
        }
    }
    for (size_t i = 0; i < writes.size(); ++i) {
        const BlobWrite& w = writes[i];
        const fs::path dst_file = fresh / write_files[i];
        bool ok = false;
        {
            std::ofstream out(dst_file, std::ios::binary | std::ios::trunc);
            if (out) {
                if (!w.data.empty()) {
                    out.write(reinterpret_cast<const char*>(w.data.data()),
                              static_cast<std::streamsize>(w.data.size()));
                }
                out.flush();
                ok = static_cast<bool>(out);
            }
        }
        ok = ok && sync_path(dst_file, false);
        if (!ok) {
            return fail();
        }
    }
    if (write_display) {
        bool ok = false;
        const fs::path dn = fresh / kDisplayNameFile;
        {
            std::ofstream out(dn, std::ios::binary | std::ios::trunc);
            if (out) {
                out.write(display_name->data(), static_cast<std::streamsize>(display_name->size()));
                out.flush();
                ok = static_cast<bool>(out);
            }
        }
        ok = ok && sync_path(dn, false);
        if (!ok) {
            return fail();
        }
    }
    // Writes apply first, then deletes (a delete of a written name wins).
    for (const std::string& df : delete_files) {
        fs::remove(fresh / df, ec);
    }
    if (g_crash_point.load() == 1) {
        return E_FAIL_HR;
    }
    // Commit: for an existing container, old aside -> new in -> old removed; for a brand-new
    // container, rename fresh directly into place so nothing half-created is ever visible.
    if (existed) {
        fs::rename(dir, aside, ec);
        if (ec) {
            return fail();
        }
        if (g_crash_point.load() == 2) {
            return E_FAIL_HR;
        }
        fs::rename(fresh, dir, ec);
        if (ec) {
            std::error_code undo;
            fs::rename(aside, dir, undo);
            return fail();
        }
        sync_path(dir, true);
        sync_path(root_path, true);
        if (g_crash_point.load() == 3) {
            return E_FAIL_HR;
        }
        fs::remove_all(aside, ec);
    } else {
        fs::rename(fresh, dir, ec);
        if (ec) {
            return fail();
        }
        sync_path(dir, true);
        sync_path(root_path, true);
    }
    mark_changed(dir);
    return S_OK_HR;
}

HResult Store::set_display_name(const std::string& container, const std::string& display_name) {
    if (!valid_name(container, kMaxContainerNameChars)) {
        return E_GS_INVALID_CONTAINER_NAME;
    }
    if (display_name.size() > kMaxDisplayNameChars) {
        return E_INVALIDARG_HR;
    }
    std::unique_lock<FairRwLock> lock(g_mutex);
    const fs::path dir = container_path(root_, container);
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return E_GS_NO_SUCH_CONTAINER;
    }
    if (read_display_name(dir) == display_name) {
        return S_OK_HR;
    }
    const fs::path temp = dir / (".tmp-" + std::to_string(g_temp_counter.fetch_add(1, std::memory_order_relaxed)));
    {
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        out.write(display_name.data(), static_cast<std::streamsize>(display_name.size()));
        out.flush();
        if (out) {
            out.close();
            sync_path(temp, false);
        }
        if (!out) {
            out.close();
            fs::remove(temp, ec);
            return E_FAIL_HR;
        }
    }
    fs::rename(temp, dir / kDisplayNameFile, ec);
    if (ec) {
        fs::remove(temp, ec);
        return E_FAIL_HR;
    }
    sync_path(dir / kDisplayNameFile, false);
    sync_path(dir, true);
    mark_changed(dir);
    return S_OK_HR;
}

Store open_store(const std::string& configuration_id) {
    std::string explicit_dir;
    {
        std::shared_lock<FairRwLock> lock(g_mutex);
        explicit_dir = g_save_dir;
    }
    const std::string canonical = default_save_dir();
    bool used_legacy = false;
    const std::string root =
        resolve_save_root(explicit_dir, canonical, legacy_save_dir(), configuration_id, &used_legacy);
    if (used_legacy) {
        std::unique_lock<FairRwLock> lock(g_mutex);
        if (g_legacy_root.empty()) {
            g_legacy_root = root;
            std::fprintf(stderr,
                         "[saves] no saves in %s, using the older save folder %s for this run; copy them over with: "
                         "python tools/saves.py migrate --from \"%s\" --to \"%s\"\n",
                         canonical.c_str(), root.c_str(), root.c_str(), canonical.c_str());
        }
    }
    const std::string cfg = configuration_id.empty() ? "default" : encode(configuration_id);
    return Store((fs::path(root) / cfg / "local").string());
}

}  // namespace playgta6::os::gdk::gamesave
