// Per-process scratch directory for tests that write files.
//
// Several agents / worktrees / CI shards run the same test binary on one machine at once. A fixed temp name
// ("pg6_shot_gpu_test") or a cwd-relative file ("test_native_executor_replay.pg6r") is then shared between the runs:
// one run's remove_all / remove deletes or rewrites what the other is reading. Every path from scratch_path() lives
// in a directory named after this process, which is removed again at exit.
#pragma once

#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace pg6_test {

inline const std::filesystem::path& scratch_dir() {
    // Leaked on purpose: the atexit cleanup below must still be able to read it after static destruction.
    static const std::filesystem::path* const dir = [] {
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        std::random_device rd;
        auto* p = new std::filesystem::path(std::filesystem::temp_directory_path() /
                                            ("pg6_test_" + std::to_string(pid) + "_" + std::to_string(rd())));
        std::error_code ec;
        std::filesystem::create_directories(*p, ec);
        std::atexit([] {
            std::error_code rm_ec;
            std::filesystem::remove_all(scratch_dir(), rm_ec);
        });
        return p;
    }();
    return *dir;
}

// `name` may carry sub-directories ("a/b.txt"); the parent directories are created.
inline std::string scratch_path(const std::string& name) {
    const std::filesystem::path p = scratch_dir() / name;
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    return p.string();
}

}  // namespace pg6_test
