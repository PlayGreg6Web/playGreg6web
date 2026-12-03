#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "os/guest_window.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/win32_sync.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_win32_compat.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::os::win32;

constexpr uint32_t kInvalidAttrs = 0xFFFFFFFFu;

bool write_file(const char16_t* path, const std::string& data) {
    const Handle h = CreateFileW(path, GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    uint32_t written = 0;
    const bool ok = WriteFile(h, data.data(), static_cast<uint32_t>(data.size()), &written) &&
                    written == data.size();
    CloseHandle(h);
    return ok;
}

std::u16string name_of(const Pg6Win32FindDataW& d) {
    return std::u16string(d.file_name);
}

std::vector<std::u16string> find_all(const char16_t* pattern, uint32_t* err = nullptr) {
    std::vector<std::u16string> names;
    Pg6Win32FindDataW d;
    const Handle h = pg6_win32_find_first_file_w(pattern, &d);
    if (h == INVALID_HANDLE_VALUE) {
        if (err != nullptr) {
            *err = GetLastError();
        }
        return names;
    }
    names.push_back(name_of(d));
    while (pg6_win32_find_next_file_w(h, &d)) {
        names.push_back(name_of(d));
    }
    if (err != nullptr) {
        *err = GetLastError();
    }
    CHECK(pg6_win32_find_close(h) == 1);
    return names;
}

// ---------------------------------------------------------------------------
// File system
// ---------------------------------------------------------------------------

void test_directories_and_attributes() {
    clear_userdata_overlay();
    // The root exists; missing things report the right error.
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata") == FILE_ATTRIBUTE_DIRECTORY);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\nope") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_get_file_attributes_w(nullptr) == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_get_file_attributes_w(u"") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_get_file_attributes_a("G:\\userdata\\nope") == kInvalidAttrs);
    CHECK(pg6_win32_get_file_attributes_a(nullptr) == kInvalidAttrs);

    // CreateDirectory: parent must exist, duplicates are ALREADY_EXISTS.
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a\\b", nullptr) == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a", nullptr) == 1);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a", nullptr) == 0);
    CHECK(GetLastError() == ERROR_ALREADY_EXISTS);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a\\b", nullptr) == 1);
    CHECK(pg6_win32_create_directory_w(nullptr, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_create_directory_w(u"G:\\gamedata\\x", nullptr) == 0);  // read-only data
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b") == FILE_ATTRIBUTE_DIRECTORY);
    CHECK(pg6_win32_get_file_attributes_w(u"g:/UserData/a/b/") == FILE_ATTRIBUTE_DIRECTORY);

    // A file created by CreateFileW/WriteFile is visible to the compat calls.
    CHECK(write_file(u"G:\\userdata\\a\\b\\save.bin", "hello world"));
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b\\save.bin") ==
          FILE_ATTRIBUTE_ARCHIVE);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a\\b\\save.bin", nullptr) == 0);
    CHECK(GetLastError() == ERROR_ALREADY_EXISTS);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\a\\b\\save.bin\\c", nullptr) == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);

    Pg6Win32FileAttributeData data;
    std::memset(static_cast<void*>(&data), 0xAB, sizeof(data));
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\userdata\\a\\b\\save.bin", 0, &data) == 1);
    CHECK(data.file_size_low == 11 && data.file_size_high == 0);
    CHECK(data.file_attributes == FILE_ATTRIBUTE_ARCHIVE);
    CHECK(file_time_ticks(data.last_write_time) > kFileTimeUnixEpochTicks);
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\userdata\\a\\none", 0, &data) == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(data.file_size_low == 0 && data.file_attributes == 0);  // zeroed on failure
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\userdata\\a", 1, &data) == 0);  // bad level
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\userdata\\a", 0, nullptr) == 0);

    // Attributes: read-only blocks deletion; NORMAL clears; directories keep DIRECTORY.
    CHECK(pg6_win32_set_file_attributes_w(u"G:\\userdata\\a\\b\\save.bin",
                                          FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_HIDDEN) == 1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b\\save.bin") ==
          (FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_HIDDEN));
    CHECK(pg6_win32_delete_file_w(u"G:\\userdata\\a\\b\\save.bin") == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_set_file_attributes_w(u"G:\\userdata\\a\\b\\save.bin", FILE_ATTRIBUTE_NORMAL) == 1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b\\save.bin") == FILE_ATTRIBUTE_NORMAL);
    CHECK(pg6_win32_set_file_attributes_w(u"G:\\userdata\\a\\b", FILE_ATTRIBUTE_HIDDEN) == 1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\a\\b") ==
          (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_HIDDEN));
    CHECK(pg6_win32_set_file_attributes_w(u"G:\\userdata\\zzz", FILE_ATTRIBUTE_HIDDEN) == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);

    // RemoveDirectory / DeleteFile error codes.
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata\\a\\b") == 0);
    CHECK(GetLastError() == ERROR_DIR_NOT_EMPTY);
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata\\a\\b\\save.bin") == 0);
    CHECK(GetLastError() == ERROR_DIRECTORY);
    CHECK(pg6_win32_delete_file_w(u"G:\\userdata\\a\\b") == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_delete_file_w(u"G:\\userdata\\a\\b\\save.bin") == 1);
    CHECK(pg6_win32_delete_file_w(u"G:\\userdata\\a\\b\\save.bin") == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_delete_file_w(u"G:\\userdata\\q\\save.bin") == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata\\a\\b") == 1);
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata\\a\\b") == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata") == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_remove_directory_w(u"G:\\userdata\\a") == 1);
    clear_userdata_overlay();
}

void test_find_files() {
    clear_userdata_overlay();
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\saves", nullptr) == 1);
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\saves\\sub", nullptr) == 1);
    CHECK(write_file(u"G:\\userdata\\saves\\Slot1.sav", "aaaa"));
    CHECK(write_file(u"G:\\userdata\\saves\\slot2.SAV", "bb"));
    CHECK(write_file(u"G:\\userdata\\saves\\notes.txt", ""));
    CHECK(write_file(u"G:\\userdata\\saves\\noext", "x"));

    uint32_t err = 0;
    auto all = find_all(u"G:\\userdata\\saves\\*", &err);
    CHECK(err == ERROR_NO_MORE_FILES);
    const std::vector<std::u16string> expect_all = {u".",       u"..",      u"Slot1.sav",
                                                    u"noext",   u"notes.txt", u"slot2.SAV",
                                                    u"sub"};
    CHECK(all == expect_all);

    // "*.*" matches names without an extension too; wildcards are case-insensitive.
    CHECK(find_all(u"G:\\userdata\\saves\\*.*").size() == expect_all.size());
    const std::vector<std::u16string> sav = {u"Slot1.sav", u"slot2.SAV"};
    CHECK(find_all(u"G:\\userdata\\saves\\*.sav") == sav);
    CHECK(find_all(u"G:\\userdata\\saves\\SLOT?.sav") == sav);
    CHECK(find_all(u"G:\\userdata\\saves\\slot1.*").size() == 1);
    CHECK(find_all(u"G:\\userdata\\saves\\n*").size() == 2);
    CHECK(find_all(u"G:\\userdata\\saves\\s?b").size() == 1);
    CHECK(find_all(u"G:\\userdata\\saves\\*zzz*", &err).empty());
    CHECK(err == ERROR_FILE_NOT_FOUND);
    CHECK(find_all(u"G:\\userdata\\missing\\*", &err).empty());
    CHECK(err == ERROR_PATH_NOT_FOUND);
    CHECK(find_all(u"G:\\gamedata\\*", &err).empty());  // the HTTPFS protocol cannot list
    CHECK(err == ERROR_PATH_NOT_FOUND);

    // The root has no "." / ".." entries.
    const auto root = find_all(u"G:\\userdata\\*");
    CHECK(root.size() == 1 && root[0] == u"saves");

    // Exact names: one entry, with size and attributes filled in.
    Pg6Win32FindDataW d;
    std::memset(static_cast<void*>(&d), 0xCD, sizeof(d));
    Handle h = pg6_win32_find_first_file_w(u"G:\\userdata\\saves\\Slot1.sav", &d);
    CHECK(h != INVALID_HANDLE_VALUE);
    CHECK(name_of(d) == u"Slot1.sav");
    CHECK(d.file_size_low == 4 && d.file_size_high == 0);
    CHECK(d.file_attributes == FILE_ATTRIBUTE_ARCHIVE);
    CHECK(d.alternate_file_name[0] == 0 && d.reserved0 == 0 && d.reserved1 == 0);
    CHECK(pg6_win32_find_next_file_w(h, &d) == 0);
    CHECK(GetLastError() == ERROR_NO_MORE_FILES);
    CHECK(pg6_win32_find_close(h) == 1);
    CHECK(pg6_win32_find_close(h) == 0);  // already closed
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(pg6_win32_find_next_file_w(h, &d) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    h = pg6_win32_find_first_file_w(u"G:\\userdata\\saves\\sub", &d);
    CHECK(h != INVALID_HANDLE_VALUE && d.file_attributes == FILE_ATTRIBUTE_DIRECTORY);
    pg6_win32_find_close(h);
    CHECK(pg6_win32_find_first_file_w(u"G:\\userdata\\saves\\nofile.txt", &d) ==
          INVALID_HANDLE_VALUE);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_find_first_file_w(u"G:\\userdata\\saves\\", &d) == INVALID_HANDLE_VALUE);
    CHECK(pg6_win32_find_first_file_w(nullptr, &d) == INVALID_HANDLE_VALUE);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_find_first_file_w(u"G:\\userdata\\*", nullptr) == INVALID_HANDLE_VALUE);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_find_close(0) == 0);
    CHECK(pg6_win32_find_close(INVALID_HANDLE_VALUE) == 0);

    // A very long name is truncated to MAX_PATH-1 characters, never overflowing.
    const std::string long_name(300, 'x');
    std::u16string long_path = u"G:\\userdata\\saves\\" + std::u16string(300, u'x');
    CHECK(write_file(long_path.c_str(), "1"));
    h = pg6_win32_find_first_file_w((u"G:\\userdata\\saves\\" + std::u16string(300, u'x')).c_str(), &d);
    CHECK(h != INVALID_HANDLE_VALUE && name_of(d).size() == 259);
    pg6_win32_find_close(h);
    clear_userdata_overlay();
}

void test_file_times_and_handles() {
    clear_userdata_overlay();
    CHECK(write_file(u"G:\\userdata\\t.bin", "0123456789"));
    const Handle h = CreateFileW(u"G:\\userdata\\t.bin", GENERIC_READ | GENERIC_WRITE, 0, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(h != INVALID_HANDLE_VALUE);

    Pg6FileTime c, a, w;
    CHECK(pg6_win32_get_file_time(h, &c, &a, &w) == 1);
    CHECK(file_time_ticks(c) != 0 && file_time_ticks(w) >= file_time_ticks(c));
    const Pg6FileTime fixed = file_time_from_ticks(kFileTimeUnixEpochTicks + 1000 * kFileTimeTicksPerSecond);
    CHECK(pg6_win32_set_file_time(h, nullptr, nullptr, &fixed) == 1);
    CHECK(pg6_win32_get_file_time(h, nullptr, nullptr, &w) == 1);
    CHECK(file_time_ticks(w) == file_time_ticks(fixed));
    // 0 means "no change".
    const Pg6FileTime zero{};
    CHECK(pg6_win32_set_file_time(h, &zero, &zero, &zero) == 1);
    CHECK(pg6_win32_get_file_time(h, nullptr, nullptr, &w) == 1);
    CHECK(file_time_ticks(w) == file_time_ticks(fixed));
    Pg6Win32FileAttributeData data;
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\userdata\\t.bin", 0, &data) == 1);
    CHECK(file_time_ticks(data.last_write_time) == file_time_ticks(fixed));
    // Writing updates the last-write time.
    uint32_t n = 0;
    CHECK(WriteFile(h, "z", 1, &n) && n == 1);
    CHECK(pg6_win32_get_file_time(h, nullptr, nullptr, &w) == 1);
    CHECK(file_time_ticks(w) > file_time_ticks(fixed));

    // FlushFileBuffers needs write access.
    CHECK(pg6_win32_flush_file_buffers(h) == 1);
    const Handle ro = CreateFileW(u"G:\\userdata\\t.bin", GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                                  FILE_ATTRIBUTE_NORMAL);
    CHECK(pg6_win32_flush_file_buffers(ro) == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_set_file_time(ro, nullptr, nullptr, &fixed) == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_set_end_of_file(ro) == 0);
    CloseHandle(ro);

    // SetEndOfFile truncates and zero-extends at the file pointer.
    int64_t pos = 0;
    CHECK(SetFilePointerEx(h, 4, &pos, FILE_BEGIN));
    CHECK(pg6_win32_set_end_of_file(h) == 1);
    int64_t size = 0;
    CHECK(GetFileSizeEx(h, &size) && size == 4);
    CHECK(SetFilePointerEx(h, 8, &pos, FILE_BEGIN));
    CHECK(pg6_win32_set_end_of_file(h) == 1);
    CHECK(GetFileSizeEx(h, &size) && size == 8);
    std::vector<uint8_t> bytes;
    CHECK(read_userdata_file("G:\\userdata\\t.bin", bytes));
    CHECK(bytes.size() == 8 && bytes[3] == '3' && bytes[4] == 0 && bytes[7] == 0);

    // Bad handles and null arguments.
    CHECK(pg6_win32_get_file_time(0x7777, &c, &a, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(file_time_ticks(c) == 0);  // out parameters are initialised on failure
    CHECK(pg6_win32_set_file_time(INVALID_HANDLE_VALUE, nullptr, nullptr, nullptr) == 0);
    CHECK(pg6_win32_flush_file_buffers(kNullHandle) == 0);
    CHECK(pg6_win32_set_end_of_file(0x7777) == 0);
    const Handle ev = CreateEventW(nullptr, true, false, nullptr);
    CHECK(pg6_win32_get_file_time(ev, &c, &a, &w) == 0);  // not a file handle
    CloseHandle(ev);
    CloseHandle(h);
    clear_userdata_overlay();
}

void test_move_and_disk_space() {
    clear_userdata_overlay();
    CHECK(pg6_win32_create_directory_w(u"G:\\userdata\\d", nullptr) == 1);
    CHECK(write_file(u"G:\\userdata\\d\\a.txt", "A"));
    CHECK(write_file(u"G:\\userdata\\b.txt", "B"));
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\d\\a.txt", u"G:\\userdata\\c.txt", 0) == 1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\d\\a.txt") == kInvalidAttrs);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\c.txt") != kInvalidAttrs);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\c.txt", u"G:\\userdata\\b.txt", 0) == 0);
    CHECK(GetLastError() == ERROR_ALREADY_EXISTS);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\c.txt", u"G:\\userdata\\b.txt",
                                   MOVEFILE_REPLACE_EXISTING) == 1);
    std::vector<uint8_t> bytes;
    CHECK(read_userdata_file("G:\\userdata\\b.txt", bytes) && bytes.size() == 1 && bytes[0] == 'A');
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\none", u"G:\\userdata\\x", 0) == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\b.txt", u"G:\\userdata\\no\\x", 0) == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\b.txt", u"G:\\gamedata\\x", 0) == 0);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\b.txt", nullptr, 0) == 0);
    CHECK(pg6_win32_move_file_ex_w(nullptr, u"G:\\userdata\\z", 0) == 0);
    // Directories move with their contents.
    CHECK(write_file(u"G:\\userdata\\d\\in.txt", "I"));
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\d", u"G:\\userdata\\e", 0) == 1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\e\\in.txt") != kInvalidAttrs);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\userdata\\d") == kInvalidAttrs);
    CHECK(pg6_win32_move_file_ex_w(u"G:\\userdata\\e", u"G:\\userdata\\e\\f", 0) == 0);

    uint64_t avail = 1, total = 1, free_bytes = 1;
    CHECK(pg6_win32_get_disk_free_space_ex_w(u"G:\\userdata", &avail, &total, &free_bytes) == 1);
    CHECK(total > 0 && avail > 0 && avail <= total && free_bytes == avail);
    CHECK(pg6_win32_get_disk_free_space_ex_w(nullptr, &avail, nullptr, nullptr) == 1);
    CHECK(pg6_win32_get_disk_free_space_ex_w(u"G:\\userdata\\missing", &avail, &total, &free_bytes) == 0);
    CHECK(GetLastError() == ERROR_PATH_NOT_FOUND);
    CHECK(avail == 0 && total == 0 && free_bytes == 0);
    clear_userdata_overlay();
}

// ---------------------------------------------------------------------------
// Time
// ---------------------------------------------------------------------------

void test_time() {
    // 2021-03-04 05:06:07.089 UTC.
    Pg6SystemTime st{2021, 3, 0, 4, 5, 6, 7, 89};
    Pg6FileTime ft;
    CHECK(pg6_win32_system_time_to_file_time(&st, &ft) == 1);
    const uint64_t unix_secs = 1614834367ull;
    CHECK(file_time_ticks(ft) ==
          kFileTimeUnixEpochTicks + unix_secs * kFileTimeTicksPerSecond + 89 * 10000ull);
    Pg6SystemTime back;
    CHECK(pg6_win32_file_time_to_system_time(&ft, &back) == 1);
    CHECK(back.year == 2021 && back.month == 3 && back.day == 4 && back.hour == 5 &&
          back.minute == 6 && back.second == 7 && back.milliseconds == 89);
    CHECK(back.day_of_week == 4);  // Thursday

    // Epoch and boundaries.
    Pg6SystemTime epoch{1601, 1, 0, 1, 0, 0, 0, 0};
    CHECK(pg6_win32_system_time_to_file_time(&epoch, &ft) == 1 && file_time_ticks(ft) == 0);
    CHECK(pg6_win32_file_time_to_system_time(&ft, &back) == 1 && back.year == 1601 &&
          back.day_of_week == 1);  // Monday
    Pg6SystemTime unix_epoch{1970, 1, 0, 1, 0, 0, 0, 0};
    CHECK(pg6_win32_system_time_to_file_time(&unix_epoch, &ft) == 1 &&
          file_time_ticks(ft) == kFileTimeUnixEpochTicks);
    Pg6SystemTime leap{2000, 2, 0, 29, 23, 59, 59, 999};
    CHECK(pg6_win32_system_time_to_file_time(&leap, &ft) == 1);
    CHECK(pg6_win32_file_time_to_system_time(&ft, &back) == 1 && back.month == 2 && back.day == 29);
    Pg6SystemTime bad = leap;
    bad.year = 1900;  // not a leap year
    CHECK(pg6_win32_system_time_to_file_time(&bad, &ft) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(file_time_ticks(ft) == 0);
    for (int field = 0; field < 6; ++field) {
        bad = leap;
        switch (field) {
            case 0: bad.month = 13; break;
            case 1: bad.day = 0; break;
            case 2: bad.hour = 24; break;
            case 3: bad.minute = 60; break;
            case 4: bad.second = 60; break;
            default: bad.milliseconds = 1000; break;
        }
        CHECK(pg6_win32_system_time_to_file_time(&bad, &ft) == 0);
    }
    bad = leap;
    bad.year = 1600;
    CHECK(pg6_win32_system_time_to_file_time(&bad, &ft) == 0);
    CHECK(pg6_win32_system_time_to_file_time(nullptr, &ft) == 0);
    CHECK(pg6_win32_system_time_to_file_time(&leap, nullptr) == 0);
    const Pg6FileTime huge = file_time_from_ticks(0x8000000000000000ULL);
    CHECK(pg6_win32_file_time_to_system_time(&huge, &back) == 0);
    CHECK(back.year == 0);
    CHECK(pg6_win32_file_time_to_system_time(nullptr, &back) == 0);

    // Local time is UTC.
    Pg6FileTime local;
    CHECK(pg6_win32_file_time_to_local_file_time(&ft, &local) == 1 &&
          file_time_ticks(local) == file_time_ticks(ft));
    Pg6FileTime utc;
    CHECK(pg6_win32_local_file_time_to_file_time(&local, &utc) == 1 &&
          file_time_ticks(utc) == file_time_ticks(ft));
    CHECK(pg6_win32_file_time_to_local_file_time(&huge, &local) == 0);
    CHECK(pg6_win32_file_time_to_local_file_time(nullptr, &local) == 0);
    CHECK(pg6_win32_file_time_to_local_file_time(&ft, nullptr) == 0);

    // Current time functions agree with each other and with GetSystemTimeAsFileTime.
    Pg6SystemTime now_sys, now_local;
    pg6_win32_get_system_time(&now_sys);
    pg6_win32_get_local_time(&now_local);
    CHECK(now_sys.year >= 2024 && now_sys.month >= 1 && now_sys.month <= 12);
    CHECK(now_local.year == now_sys.year);
    Pg6FileTime a, b;
    GetSystemTimeAsFileTime(&a);
    pg6_win32_get_system_time_precise_as_file_time(&b);
    CHECK(file_time_ticks(b) >= file_time_ticks(a));
    pg6_win32_get_system_time(nullptr);  // no crash

    Pg6TimeZoneInformation tz;
    std::memset(&tz, 0xFF, sizeof(tz));
    CHECK(pg6_win32_get_time_zone_information(&tz) == 0);  // TIME_ZONE_ID_UNKNOWN
    CHECK(tz.bias == 0 && tz.standard_bias == 0 && tz.daylight_bias == 0);
    CHECK(tz.standard_date.month == 0 && tz.daylight_date.month == 0);
    CHECK(tz.standard_name[0] == u'C');
    CHECK(pg6_win32_get_time_zone_information(nullptr) == 0xFFFFFFFFu);

    // Date / time formatting (en-US).
    char16_t out[80];
    Pg6SystemTime when{2021, 3, 0, 4, 15, 6, 7, 0};
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 1, &when, nullptr, out, 80, nullptr) == 9);
    CHECK(std::u16string(out) == u"3/4/2021");
    CHECK(pg6_win32_get_date_format_ex(nullptr, 2, &when, nullptr, out, 80, nullptr) > 0);
    CHECK(std::u16string(out) == u"Thursday, March 4, 2021");
    CHECK(pg6_win32_get_date_format_ex(u"", 0, &when, u"ddd dd-MMM-yy 'on' MMMM", out, 80, nullptr) > 0);
    CHECK(std::u16string(out) == u"Thu 04-Mar-21 on March");
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 0, &when, u"'it''s' d", out, 80, nullptr) > 0);
    CHECK(std::u16string(out) == u"it's 4");
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 1, &when, nullptr, nullptr, 0, nullptr) == 9);  // size query
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 1, &when, nullptr, out, 4, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 1, &when, u"d", out, 80, nullptr) == 0);  // flags+format
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(pg6_win32_get_date_format_ex(u"de-DE", 0, &when, nullptr, out, 80, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 0, &when, nullptr, nullptr, 5, nullptr) == 0);
    Pg6SystemTime bad_date = when;
    bad_date.month = 0;
    CHECK(pg6_win32_get_date_format_ex(u"en-US", 0, &bad_date, nullptr, out, 80, nullptr) == 0);

    CHECK(pg6_win32_get_time_format_ex(u"en-US", 0, &when, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"3:06:07 PM");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 2, &when, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"3:06 PM");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 1, &when, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"3 PM");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 8, &when, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"15:06:07");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 4, &when, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"3:06:07");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 0, &when, u"hh:mm:ss t", out, 80) > 0);
    CHECK(std::u16string(out) == u"03:06:07 P");
    Pg6SystemTime midnight{2021, 1, 0, 1, 0, 5, 0, 0};
    CHECK(pg6_win32_get_time_format_ex(nullptr, 0, &midnight, nullptr, out, 80) > 0);
    CHECK(std::u16string(out) == u"12:05:00 AM");
    CHECK(pg6_win32_get_time_format_ex(nullptr, 0x100, &when, nullptr, out, 80) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(pg6_win32_get_time_format_ex(nullptr, 0, nullptr, nullptr, out, 80) > 0);  // current time
    CHECK(pg6_win32_get_time_format_ex(nullptr, 0, &when, nullptr, out, 3) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
}

// ---------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------

int32_t mb2wc(uint32_t cp, uint32_t flags, const std::string& s, int32_t cb, std::u16string* out,
              int32_t cch = 256) {
    char16_t buf[256];
    std::memset(buf, 0x55, sizeof(buf));
    const int32_t n = pg6_win32_multi_byte_to_wide_char(cp, flags, s.c_str(), cb, cch == 0 ? nullptr : buf, cch);
    if (out != nullptr && n > 0 && cch != 0) {
        out->assign(buf, static_cast<size_t>(n));
    }
    return n;
}

int32_t wc2mb(uint32_t cp, uint32_t flags, const std::u16string& s, int32_t cch, std::string* out,
              int32_t cb = 256, const char* def = nullptr, int32_t* used = nullptr) {
    char buf[256];
    std::memset(buf, 0x55, sizeof(buf));
    const int32_t n = pg6_win32_wide_char_to_multi_byte(cp, flags, s.c_str(), cch, cb == 0 ? nullptr : buf,
                                                        cb, def, used);
    if (out != nullptr && n > 0 && cb != 0) {
        out->assign(buf, static_cast<size_t>(n));
    }
    return n;
}

void test_string_conversion() {
    std::u16string w;
    // Size query, NUL-terminated (-1) vs explicit length, CP_UTF8.
    CHECK(mb2wc(CP_UTF8, 0, "hello", -1, nullptr, 0) == 6);
    CHECK(mb2wc(CP_UTF8, 0, "hello", 5, nullptr, 0) == 5);
    CHECK(mb2wc(CP_UTF8, 0, "hello", -1, &w) == 6 && w.size() == 6 && w[5] == 0 && w.substr(0, 5) == u"hello");
    CHECK(mb2wc(CP_UTF8, 0, "hello", 5, &w) == 5 && w == u"hello");
    CHECK(mb2wc(CP_UTF8, 0, "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80", 15, &w) == 10);
    CHECK(w == u"h\u00E9llo \u20AC \xD83D\xDE00");
    // Exact fit and one too small.
    CHECK(mb2wc(CP_UTF8, 0, "abc", -1, &w, 4) == 4);
    CHECK(pg6_win32_multi_byte_to_wide_char(CP_UTF8, 0, "abc", -1, nullptr, 3) == 0);  // dst null, cch > 0
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(mb2wc(CP_UTF8, 0, "abc", -1, &w, 3) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
    // Invalid arguments.
    CHECK(pg6_win32_multi_byte_to_wide_char(CP_UTF8, 0, nullptr, -1, nullptr, 0) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(mb2wc(CP_UTF8, 0, "x", 0, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(mb2wc(CP_UTF8, 0, "x", -2, &w) == 0);
    CHECK(mb2wc(CP_UTF8, 0, "x", -1, &w, -1) == 0);
    CHECK(mb2wc(12345, 0, "x", -1, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(mb2wc(CP_OEMCP, 0, "x", -1, &w) == 0);
    // Flags.
    CHECK(mb2wc(CP_UTF8, MB_PRECOMPOSED, "x", -1, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, "ok", -1, &w) == 3);
    CHECK(mb2wc(CP_ACP, MB_PRECOMPOSED | MB_COMPOSITE, "x", -1, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(mb2wc(CP_ACP, 0x100, "x", -1, &w) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(mb2wc(CP_ACP, MB_PRECOMPOSED, "x", -1, &w) == 2);
    // Invalid UTF-8: replacement characters, or failure with MB_ERR_INVALID_CHARS.
    CHECK(mb2wc(CP_UTF8, 0, "a\x80z", 3, &w) == 3 && w == u"a\uFFFDz");
    CHECK(mb2wc(CP_UTF8, 0, "a\xC3", 2, &w) == 2 && w == u"a\uFFFD");       // truncated
    CHECK(mb2wc(CP_UTF8, 0, "\xC0\xAF", 2, &w) == 2 && w == u"\uFFFD\uFFFD");  // overlong
    CHECK(mb2wc(CP_UTF8, 0, "\xED\xA0\x80", 3, &w) == 3);                      // surrogate
    CHECK(w == u"\uFFFD\uFFFD\uFFFD");
    CHECK(mb2wc(CP_UTF8, 0, "\xF4\x90\x80\x80", 4, &w) == 4);                 // > U+10FFFF
    CHECK(mb2wc(CP_UTF8, 0, "\xE2\x82z", 3, &w) == 2 && w == u"\uFFFDz");     // maximal subpart
    CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, "a\x80z", 3, &w) == 0);
    CHECK(GetLastError() == ERROR_NO_UNICODE_TRANSLATION);
    CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, "\xFF", 1, &w) == 0);
    CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, "\xC3\xA9", 2, &w) == 1 && w == u"\u00E9");
    // CP_ACP is Windows-1252.
    CHECK(mb2wc(CP_ACP, 0, "\x80\xE9\x9F", 3, &w) == 3 && w == u"\u20AC\u00E9\u0178");
    CHECK(mb2wc(CP_LATIN1, 0, "\x80\xE9", 2, &w) == 2 && w == u"\u0080\u00E9");
    CHECK(mb2wc(CP_USASCII, 0, "a\xE9", 2, &w) == 2 && w == u"a\uFFFD");
    CHECK(mb2wc(CP_USASCII, MB_ERR_INVALID_CHARS, "a\xE9", 2, &w) == 0);
    // Embedded NULs are converted with an explicit length.
    CHECK(mb2wc(CP_UTF8, 0, std::string("a\0b", 3), 3, &w) == 3 && w[1] == 0);

    std::string s;
    // WideCharToMultiByte, CP_UTF8.
    CHECK(wc2mb(CP_UTF8, 0, u"h\u00E9llo \u20AC \xD83D\xDE00", -1, nullptr, 0) == 16);
    CHECK(wc2mb(CP_UTF8, 0, u"h\u00E9llo \u20AC \xD83D\xDE00", 10, &s) == 15);
    CHECK(s == "h\xC3\xA9llo \xE2\x82\xAC \xF0\x9F\x98\x80");
    CHECK(wc2mb(CP_UTF8, 0, u"abc", -1, &s, 4) == 4 && s.size() == 4 && s[3] == 0);
    CHECK(wc2mb(CP_UTF8, 0, u"abc", -1, &s, 3) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
    CHECK(wc2mb(CP_UTF8, 0, u"\u20AC", 1, &s, 2) == 0);  // 3 bytes need room for all of them
    CHECK(pg6_win32_wide_char_to_multi_byte(CP_UTF8, 0, nullptr, -1, nullptr, 0, nullptr, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(wc2mb(CP_UTF8, 0, u"x", 0, &s) == 0);
    CHECK(wc2mb(CP_UTF8, 0x1, u"x", -1, &s) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(wc2mb(CP_UTF8, 0, u"x", -1, &s, 256, "?") == 0);  // default char not allowed for UTF-8
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    // Lone surrogates.
    CHECK(wc2mb(CP_UTF8, 0, std::u16string(u"a\xD800z"), 3, &s) == 5);
    CHECK(s == "a\xEF\xBF\xBDz");
    CHECK(wc2mb(CP_UTF8, 0, std::u16string(u"\xDC00"), 1, &s) == 3);
    CHECK(wc2mb(CP_UTF8, WC_ERR_INVALID_CHARS, std::u16string(u"a\xD800z"), 3, &s) == 0);
    CHECK(GetLastError() == ERROR_NO_UNICODE_TRANSLATION);
    CHECK(wc2mb(CP_UTF8, WC_ERR_INVALID_CHARS, std::u16string(u"ab"), 2, &s) == 2);
    // Single-byte code pages and the default character.
    int32_t used = 7;
    CHECK(wc2mb(CP_ACP, 0, u"\u20AC\u00E9z", 3, &s, 256, nullptr, &used) == 3);
    CHECK(s == "\x80\xE9z" && used == 0);
    CHECK(wc2mb(CP_ACP, 0, u"a\u4E2Db", 3, &s, 256, nullptr, &used) == 3);
    CHECK(s == "a?b" && used == 1);
    CHECK(wc2mb(CP_ACP, 0, u"a\u4E2Db", 3, &s, 256, "#", &used) == 3 && s == "a#b" && used == 1);
    CHECK(wc2mb(CP_ACP, 0, std::u16string(u"a\xD83D\xDE00"), 3, &s, 256, nullptr, &used) == 2);
    CHECK(s == "a?");  // a surrogate pair is one unmappable character
    CHECK(wc2mb(CP_USASCII, 0, u"\u00E9", 1, &s) == 1 && s == "?");
    CHECK(wc2mb(CP_LATIN1, 0, u"\u00E9\u0100", 2, &s) == 2 && s == "\xE9?");
    CHECK(wc2mb(CP_ACP, WC_ERR_INVALID_CHARS, u"x", 1, &s) == 0);  // only valid for UTF-8
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(wc2mb(CP_ACP, WC_NO_BEST_FIT_CHARS, u"x", 1, &s) == 1);
    CHECK(wc2mb(77777, 0, u"x", 1, &s) == 0);
    // used_default is cleared on failure.
    used = 9;
    CHECK(wc2mb(CP_ACP, 0x1, u"x", 1, &s, 256, nullptr, &used) == 0 && used == 0);

    // Round trip of a long string.
    std::u16string big(5000, u'\u00E9');
    std::string utf8;
    const int32_t need = pg6_win32_wide_char_to_multi_byte(CP_UTF8, 0, big.c_str(), 5000, nullptr, 0, nullptr, nullptr);
    CHECK(need == 10000);
    utf8.resize(static_cast<size_t>(need));
    CHECK(pg6_win32_wide_char_to_multi_byte(CP_UTF8, 0, big.c_str(), 5000, utf8.data(), need, nullptr, nullptr) == need);
    std::u16string wide(5000, u'?');
    CHECK(pg6_win32_multi_byte_to_wide_char(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), need, wide.data(), 5000) == 5000);
    CHECK(wide == big);
}

void test_string_compare_and_locale() {
    CHECK(pg6_win32_lstrcmp_w(u"abc", u"abc") == 0);
    CHECK(pg6_win32_lstrcmp_w(u"abc", u"abd") < 0);
    CHECK(pg6_win32_lstrcmp_w(u"b", u"a") > 0);
    CHECK(pg6_win32_lstrcmp_w(u"a", u"B") < 0);  // linguistic: case-insensitive first
    CHECK(pg6_win32_lstrcmp_w(u"a", u"A") < 0);  // lowercase sorts before uppercase
    CHECK(pg6_win32_lstrcmp_w(u"ab", u"abc") < 0);
    CHECK(pg6_win32_lstrcmp_w(nullptr, u"a") < 0 && pg6_win32_lstrcmp_w(u"a", nullptr) > 0);
    CHECK(pg6_win32_lstrcmp_w(nullptr, nullptr) == 0);
    CHECK(pg6_win32_lstrcmpi_w(u"Hello", u"hELLO") == 0);
    CHECK(pg6_win32_lstrcmpi_w(u"\u00C9", u"\u00E9") == 0);
    CHECK(pg6_win32_lstrlen_w(u"four") == 4 && pg6_win32_lstrlen_w(nullptr) == 0);
    CHECK(pg6_win32_compare_string_w(0x409, 0, u"a", -1, u"b", -1) == CSTR_LESS_THAN);
    CHECK(pg6_win32_compare_string_w(0x409, 0, u"b", 1, u"a", 1) == CSTR_GREATER_THAN);
    CHECK(pg6_win32_compare_string_w(0x409, 0, u"abc", 2, u"abd", 2) == CSTR_EQUAL);
    CHECK(pg6_win32_compare_string_w(0x409, NORM_IGNORECASE, u"ABC", -1, u"abc", -1) == CSTR_EQUAL);
    CHECK(pg6_win32_compare_string_w(0x409, 0, u"ABC", -1, u"abc", -1) != CSTR_EQUAL);
    CHECK(pg6_win32_compare_string_w(0x409, 0, nullptr, -1, u"abc", -1) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_compare_string_w(0x409, 0x40000000u, u"a", -1, u"a", -1) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);
    CHECK(pg6_win32_compare_string_ordinal(u"a", -1, u"B", -1, 0) == CSTR_GREATER_THAN);  // 'a' > 'B'
    CHECK(pg6_win32_compare_string_ordinal(u"a", -1, u"B", -1, 1) == CSTR_LESS_THAN);
    CHECK(pg6_win32_compare_string_ordinal(u"abc", 3, u"abcd", 3, 0) == CSTR_EQUAL);
    CHECK(pg6_win32_compare_string_ordinal(nullptr, 0, u"a", 1, 0) == 0);

    char16_t buf[16];
    CHECK(pg6_win32_set_host_locale("en-US"));  // pin: the host environment must not leak in
    CHECK(pg6_win32_get_user_default_locale_name(buf, 16) == 6 && std::u16string(buf) == u"en-US");
    CHECK(pg6_win32_get_user_default_locale_name(buf, 5) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
    CHECK(pg6_win32_get_user_default_locale_name(nullptr, 5) == 0);
    CHECK(pg6_win32_get_user_default_geo_name(buf, 16) == 3 && std::u16string(buf) == u"US");
    CHECK(pg6_win32_get_user_default_geo_name(nullptr, 0) == 3);
    CHECK(pg6_win32_get_user_default_geo_name(buf, 2) == 0);
    // Host locale override: identity answers follow it, unknown names fall back to en-US.
    CHECK(pg6_win32_set_host_locale("de_DE.UTF-8"));
    CHECK(pg6_win32_get_user_default_locale_name(buf, 16) == 6 && std::u16string(buf) == u"de-DE");
    CHECK(pg6_win32_get_user_default_geo_name(buf, 16) == 3 && std::u16string(buf) == u"DE");
    CHECK(pg6_win32_locale_name_to_lcid(nullptr, 0) == 0x0407);
    CHECK(!pg6_win32_set_host_locale("xx-ZZ"));
    CHECK(pg6_win32_get_user_default_locale_name(buf, 16) == 6 && std::u16string(buf) == u"en-US");
    CHECK(pg6_win32_locale_name_to_lcid(nullptr, 0) == 0x0409);
    CHECK(pg6_win32_locale_name_to_lcid(u"en-US", 0) == 0x0409);
    CHECK(pg6_win32_locale_name_to_lcid(u"EN-gb", 0) == 0x0809);
    CHECK(pg6_win32_locale_name_to_lcid(nullptr, 0) == 0x0409);
    CHECK(pg6_win32_locale_name_to_lcid(u"", 0) == 0x007F);
    CHECK(pg6_win32_locale_name_to_lcid(u"en", 0) == 0);  // neutral needs the flag
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_locale_name_to_lcid(u"en", 0x08000000u) == 0x0009);
    CHECK(pg6_win32_locale_name_to_lcid(u"xx-YY", 0) == 0);
    CHECK(pg6_win32_locale_name_to_lcid(u"en-US", 1) == 0);
    CHECK(GetLastError() == ERROR_INVALID_FLAGS);

    // FormatMessageA.
    char msg[128];
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, 2,
                                     0, msg, sizeof(msg), nullptr) == 44);
    CHECK(std::string(msg) == "The system cannot find the file specified.\r\n");
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM | 0xFF, nullptr, 5, 0, msg, sizeof(msg),
                                     nullptr) == 17);
    CHECK(std::string(msg) == "Access is denied.");
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, 0x80070057u, 0, msg, sizeof(msg),
                                     nullptr) > 0);  // HRESULT_FROM_WIN32(87)
    CHECK(std::string(msg).rfind("The parameter is incorrect.", 0) == 0);
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, 999999, 0, msg, sizeof(msg), nullptr) == 0);
    CHECK(GetLastError() == ERROR_MR_MID_NOT_FOUND);
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, 2, 0, msg, 10, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, 2, 0, nullptr, 10, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_format_message_a(0, nullptr, 2, 0, msg, sizeof(msg), nullptr) == 0);
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_STRING | FORMAT_MESSAGE_IGNORE_INSERTS, "a %1 b%%%n",
                                     0, 0, msg, sizeof(msg), nullptr) == 9);
    CHECK(std::string(msg) == "a %1 b%\r\n");
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_STRING, "x%1y%2!d!z", 0, 0, msg, sizeof(msg),
                                     nullptr) == 3);
    CHECK(std::string(msg) == "xyz");
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_STRING, "end%0 ignored", 0, 0, msg, sizeof(msg),
                                     nullptr) == 3);
    // ALLOCATE_BUFFER: the block comes from the process heap; LocalFree releases it.
    uint64_t block = 0xFFFF;
    CHECK(pg6_win32_format_message_a(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_ALLOCATE_BUFFER |
                                         FORMAT_MESSAGE_IGNORE_INSERTS | 0xFF,
                                     nullptr, 5, 0, reinterpret_cast<char*>(&block), 0, nullptr) == 17);
    CHECK(block != 0 && block != 0xFFFF);
    char readback[32] = {};
    CHECK(get_vmem_arena()->read(block, readback, 18));
    CHECK(std::string(readback) == "Access is denied.");
    CHECK(HeapSize(GetProcessHeap(), 0, block) >= 18);
    CHECK(pg6_win32_local_free(block) == 0);
    CHECK(pg6_win32_local_free(block) == block);  // double free is rejected, handle returned
    CHECK(pg6_win32_local_free(0) == 0);
    CHECK(pg6_win32_local_free(0x1234) == 0x1234);
}

// ---------------------------------------------------------------------------
// Process / thread / system info
// ---------------------------------------------------------------------------

void test_process_and_threads() {
    CHECK(pg6_win32_get_current_process() == ~uint64_t{0});
    CHECK(pg6_win32_get_current_thread() == kCurrentThreadPseudoHandle);
    CHECK(pg6_win32_get_current_process_id() == kCurrentProcessId && kCurrentProcessId != 0);
    CHECK(pg6_win32_get_process_id(pg6_win32_get_current_process()) == kCurrentProcessId);
    CHECK(pg6_win32_get_process_id(0x1234) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);

    Pg6StartupInfoW si;
    std::memset(&si, 0xEE, sizeof(si));
    pg6_win32_get_startup_info_w(&si);
    CHECK(si.cb == 104 && si.flags == 0 && si.title == nullptr && si.std_input == 0);
    pg6_win32_get_startup_info_w(nullptr);

    // Priorities: current thread pseudo-handle, a real thread handle, invalid handles.
    CHECK(pg6_win32_get_thread_priority(kCurrentThreadPseudoHandle) == 0);
    CHECK(pg6_win32_set_thread_priority(kCurrentThreadPseudoHandle, 2) == 1);
    CHECK(pg6_win32_get_thread_priority(kCurrentThreadPseudoHandle) == 2);
    CHECK(pg6_win32_set_thread_priority(kCurrentThreadPseudoHandle, 0) == 1);
    CHECK(pg6_win32_set_thread_priority(kCurrentThreadPseudoHandle, 99) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_set_thread_priority(0x7777, 0) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(static_cast<uint32_t>(pg6_win32_get_thread_priority(0x7777)) == THREAD_PRIORITY_ERROR_RETURN);
    CHECK(pg6_win32_get_thread_priority(0) == static_cast<int32_t>(THREAD_PRIORITY_ERROR_RETURN));
    uint32_t tid = 0;
    // Thread start routines are host functions here; the thread only has to exist.
    const Handle th = CreateThread(nullptr, 0, [](void*) -> uint32_t { return 0; }, nullptr, CREATE_SUSPENDED, &tid);
    CHECK(th != kNullHandle);
    CHECK(pg6_win32_set_thread_priority(th, -2) == 1);
    CHECK(pg6_win32_get_thread_priority(th) == -2);
    CHECK(pg6_win32_suspend_thread(th) == 0xFFFFFFFFu);
    CHECK(GetLastError() == ERROR_NOT_SUPPORTED);
    CHECK(pg6_win32_suspend_thread(0x7777) == 0xFFFFFFFFu);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    Pg6SystemInfo proc_info{};
    pg6_win32_get_system_info(&proc_info);
    Pg6GroupAffinity ga;
    CHECK(pg6_win32_get_thread_group_affinity(th, &ga) == 1);
    CHECK(ga.group == 0 && ga.mask != 0 && (ga.mask & ~proc_info.active_processor_mask) == 0 &&
          ga.reserved[0] == 0);
    Pg6GroupAffinity want{1, 0, {0, 0, 0}};
    Pg6GroupAffinity prev;
    CHECK(pg6_win32_set_thread_group_affinity(th, &want, &prev) == 1);
    CHECK(prev.mask == ga.mask);
    want.group = 1;
    CHECK(pg6_win32_set_thread_group_affinity(th, &want, &prev) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    want.group = 0;
    want.mask = 0;
    CHECK(pg6_win32_set_thread_group_affinity(th, &want, nullptr) == 0);
    CHECK(pg6_win32_set_thread_group_affinity(th, nullptr, nullptr) == 0);
    CHECK(pg6_win32_get_thread_group_affinity(0x7777, &ga) == 0);
    CHECK(pg6_win32_get_thread_group_affinity(th, nullptr) == 0);
    // SetThreadIdealProcessorEx: a recorded hint; the previous value starts at processor 0.
    Pg6ProcessorNumber ideal{0, 1, 0};
    Pg6ProcessorNumber before{9, 9, 9};
    CHECK(pg6_win32_set_thread_ideal_processor_ex(th, &ideal, &before) == 1);
    CHECK(before.group == 0 && before.number == 0);
    ideal.number = 0;
    CHECK(pg6_win32_set_thread_ideal_processor_ex(th, &ideal, &before) == 1);
    CHECK(before.number == 1);
    ideal.group = 1;
    CHECK(pg6_win32_set_thread_ideal_processor_ex(th, &ideal, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    ideal = Pg6ProcessorNumber{0, 255, 0};
    CHECK(pg6_win32_set_thread_ideal_processor_ex(th, &ideal, nullptr) == 0);
    CHECK(pg6_win32_set_thread_ideal_processor_ex(th, nullptr, nullptr) == 0);
    CHECK(pg6_win32_set_thread_ideal_processor_ex(0x7777, &ideal, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(ResumeThread(th) != RESUME_THREAD_FAILED);
    CHECK(WaitForSingleObject(th, 5000) == WAIT_OBJECT_0);
    CloseHandle(th);

    CHECK(pg6_win32_open_thread(0x1FFFFF, 0, GetCurrentThreadId()) == kCurrentThreadPseudoHandle);
    CHECK(pg6_win32_open_thread(0x1FFFFF, 0, 0) == kNullHandle);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

    CHECK(pg6_win32_set_process_priority_boost(pg6_win32_get_current_process(), 1) == 1);
    CHECK(pg6_win32_set_process_priority_boost(0x1234, 1) == 0);

    // Stack limits: wide default, overridable per thread.
    uint64_t lo = 0, hi = 0;
    pg6_win32_get_current_thread_stack_limits(&lo, &hi);
    CHECK(lo != 0 && hi > lo);
    set_current_thread_stack_limits(0x100000, 0x200000);
    pg6_win32_get_current_thread_stack_limits(&lo, &hi);
    CHECK(lo == 0x100000 && hi == 0x200000);
    set_current_thread_stack_limits(0, 0);
    pg6_win32_get_current_thread_stack_limits(nullptr, nullptr);

    // Processor features (Zen 2 class CPU).
    CHECK(pg6_win32_is_processor_feature_present(10) == 1);  // SSE2
    CHECK(pg6_win32_is_processor_feature_present(23) == 1);  // fastfail
    CHECK(pg6_win32_is_processor_feature_present(40) == 1);  // AVX2
    CHECK(pg6_win32_is_processor_feature_present(41) == 0);  // AVX-512
    CHECK(pg6_win32_is_processor_feature_present(29) == 0);  // ARM
    CHECK(pg6_win32_is_processor_feature_present(9999) == 0);

    // TerminateProcess records the request and calls the installed handler.
    static uint32_t handler_code = 0;
    static int handler_calls = 0;
    reset_process_exit_state();
    CHECK(!process_exit_requested(nullptr));
    CHECK(pg6_win32_terminate_process(0x1234, 1) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(!process_exit_requested(nullptr));
    set_process_exit_handler([](uint32_t code, void*) { handler_code = code; ++handler_calls; }, nullptr);
    CHECK(pg6_win32_terminate_process(pg6_win32_get_current_process(), 42) == 1);
    uint32_t code = 0;
    CHECK(process_exit_requested(&code) && code == 42);
    CHECK(handler_calls == 1 && handler_code == 42);
    set_process_exit_handler(nullptr, nullptr);
    CHECK(pg6_win32_terminate_process(pg6_win32_get_current_process(), 7) == 1);
    CHECK(process_exit_requested(&code) && code == 7 && handler_calls == 1);
    reset_process_exit_state();

    // Command line.
    CHECK(std::string(pg6_win32_get_command_line_a()) == "game.exe");
    set_command_line("game.exe -windowed");
    const char* first = pg6_win32_get_command_line_a();
    CHECK(std::string(first) == "game.exe -windowed");
    set_command_line("other.exe");
    CHECK(std::string(pg6_win32_get_command_line_a()) == "other.exe");
    CHECK(std::string(first) == "game.exe -windowed");  // earlier pointers stay valid
    set_command_line("game.exe");
}

void test_sysinfo() {
    auto verify_topology_consistency = [](uint32_t expected_max) {
        Pg6SystemInfo info;
        std::memset(&info, 0xAA, sizeof(info));
        pg6_win32_get_system_info(&info);
        CHECK(info.processor_architecture == 9);
        CHECK(info.page_size == 4096 && info.allocation_granularity == 65536);
        CHECK(info.number_of_processors >= 1 && info.number_of_processors <= expected_max);
        CHECK(info.number_of_processors <= std::max(1u, std::thread::hardware_concurrency()));
        CHECK(info.active_processor_mask != 0);
        CHECK(info.active_processor_mask == ((uint64_t{1} << info.number_of_processors) - 1));
        int mask_bits = 0;
        for (uint64_t m = info.active_processor_mask; m != 0; m >>= 1) {
            mask_bits += static_cast<int>(m & 1u);
        }
        CHECK(mask_bits == static_cast<int>(info.number_of_processors));
        CHECK(info.minimum_application_address == 0x10000 &&
              info.maximum_application_address > info.minimum_application_address);
        CHECK(info.processor_type == 8664 && info.reserved == 0);
        Pg6SystemInfo native;
        pg6_win32_get_native_system_info(&native);
        CHECK(std::memcmp(&info, &native, sizeof(info)) == 0);

        uint32_t length = 0;
        CHECK(pg6_win32_get_logical_processor_information(nullptr, &length) == 0);
        CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER &&
              length >= 3 * sizeof(Pg6LogicalProcessorInformation));
        CHECK(length % sizeof(Pg6LogicalProcessorInformation) == 0);
        std::vector<Pg6LogicalProcessorInformation> entries(
            length / sizeof(Pg6LogicalProcessorInformation));
        uint32_t too_small = length - 1;
        CHECK(pg6_win32_get_logical_processor_information(entries.data(), &too_small) == 0 &&
              too_small == length);
        CHECK(pg6_win32_get_logical_processor_information(entries.data(), &length) == 1);
        uint64_t core_union = 0;
        uint64_t l3_union = 0;
        int numa = 0, packages = 0;
        for (const auto& e : entries) {
            if (e.relationship == 0) {
                CHECK(e.processor_mask != 0);
                CHECK((e.processor_mask & core_union) == 0);
                core_union |= e.processor_mask;
            } else if (e.relationship == 2 && (e.data[0] & 0xFFu) == 3u) {
                CHECK(e.processor_mask != 0);
                CHECK((e.processor_mask & l3_union) == 0);
                l3_union |= e.processor_mask;
            } else if (e.relationship == 1) {
                CHECK(e.processor_mask == info.active_processor_mask);
                ++numa;
            } else if (e.relationship == 3) {
                CHECK(e.processor_mask == info.active_processor_mask);
                ++packages;
            }
        }
        CHECK(core_union == info.active_processor_mask && l3_union == info.active_processor_mask &&
              numa == 1 && packages == 1);
        CHECK(pg6_win32_get_logical_processor_information(entries.data(), nullptr) == 0);

        Pg6GroupAffinity ga{};
        CHECK(pg6_win32_get_thread_group_affinity(kCurrentThreadPseudoHandle, &ga) == 1);
        CHECK(ga.group == 0 && ga.mask != 0 && (ga.mask & ~info.active_processor_mask) == 0);

        Pg6ProcessorNumber valid_ideal{0, static_cast<uint8_t>(info.number_of_processors - 1), 0};
        Pg6ProcessorNumber prev_ideal{};
        CHECK(pg6_win32_set_thread_ideal_processor_ex(kCurrentThreadPseudoHandle, &valid_ideal,
                                                      &prev_ideal) == 1);
        Pg6ProcessorNumber oob_ideal{0, static_cast<uint8_t>(info.number_of_processors), 0};
        CHECK(pg6_win32_set_thread_ideal_processor_ex(kCurrentThreadPseudoHandle, &oob_ideal,
                                                      nullptr) == 0);
        CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
        Pg6ProcessorNumber reset_ideal{0, 0, 0};
        CHECK(pg6_win32_set_thread_ideal_processor_ex(kCurrentThreadPseudoHandle, &reset_ideal,
                                                      nullptr) == 1);
        return info;
    };

    const Pg6SystemInfo info = verify_topology_consistency(8u);
    pg6_win32_get_system_info(nullptr);

    // Wide process affinity masks remain capped at 8 logical processors; narrower or shifted masks
    // keep GetSystemInfo, GetLogicalProcessorInformation, and group affinity self-consistent.
    const uint64_t saved_affinity = get_process_affinity_mask();
    CHECK(set_process_affinity_mask(0xFFFFFFFFull));
    const Pg6SystemInfo wide = verify_topology_consistency(8u);
    CHECK(wide.number_of_processors == info.number_of_processors);
    CHECK(set_process_affinity_mask(0xFF00ull));
    verify_topology_consistency(8u);
    CHECK(set_process_affinity_mask(0x1ull));
    const Pg6SystemInfo single = verify_topology_consistency(1u);
    CHECK(single.number_of_processors == 1 && single.active_processor_mask == 1);
    CHECK(set_process_affinity_mask(saved_affinity));

    Pg6MemoryStatusEx mem;
    std::memset(&mem, 0, sizeof(mem));
    mem.length = sizeof(mem);
    CHECK(pg6_win32_global_memory_status_ex(&mem) == 1);
    CHECK(mem.total_phys > 0 && mem.avail_phys <= mem.total_phys && mem.memory_load <= 100);
    CHECK(mem.total_virtual > mem.total_phys && mem.avail_virtual <= mem.total_virtual);
    set_total_physical_memory(1ull << 30);
    CHECK(pg6_win32_global_memory_status_ex(&mem) == 1 && mem.total_phys == (1ull << 30));
    set_total_physical_memory(12ull << 30);
    mem.length = 12;
    CHECK(pg6_win32_global_memory_status_ex(&mem) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_global_memory_status_ex(nullptr) == 0);
}

// ---------------------------------------------------------------------------
// Debug, errors, lifecycle, misc
// ---------------------------------------------------------------------------

void test_debug_and_lifecycle() {
    CHECK(pg6_win32_is_debugger_present() == 0);
    pg6_win32_output_debug_string_a("test message\r\n");
    pg6_win32_output_debug_string_a(nullptr);

    CHECK(pg6_win32_set_unhandled_exception_filter(0x1000) == 0);
    CHECK(get_unhandled_exception_filter() == 0x1000);
    CHECK(pg6_win32_set_unhandled_exception_filter(0x2000) == 0x1000);
    CHECK(pg6_win32_unhandled_exception_filter(nullptr) == 1);  // EXCEPTION_EXECUTE_HANDLER
    CHECK(pg6_win32_set_unhandled_exception_filter(0) == 0x2000);

    // App lifecycle registrations.
    const size_t base = app_notification_registration_count();
    uint64_t reg1 = 0, reg2 = 0;
    CHECK(pg6_win32_register_app_state_change_notification(0x1000, 5, &reg1) == ERROR_SUCCESS);
    CHECK(pg6_win32_register_app_constrained_change_notification(0x2000, 6, &reg2) == ERROR_SUCCESS);
    CHECK(reg1 != 0 && reg2 != 0 && reg1 != reg2);
    CHECK(app_notification_registration_count() == base + 2);
    CHECK(pg6_win32_register_app_state_change_notification(0, 0, &reg2) == ERROR_INVALID_PARAMETER && reg2 == 0);
    CHECK(pg6_win32_register_app_state_change_notification(0x1000, 0, nullptr) == ERROR_INVALID_PARAMETER);
    pg6_win32_unregister_app_state_change_notification(reg1);
    pg6_win32_unregister_app_state_change_notification(reg1);  // idempotent
    CHECK(app_notification_registration_count() == base + 1);
    pg6_win32_unregister_app_constrained_change_notification(0x1);
    CHECK(app_notification_registration_count() == base + 1);

    // PLM order: suspend runs constrained (TRUE) before app-state (quiesced TRUE); resume runs
    // app-state (FALSE) before constrained (FALSE). Unregister with the wrong kind is a no-op.
    {
        uint64_t s1 = 0, c1 = 0, s2 = 0;
        CHECK(pg6_win32_register_app_state_change_notification(0x5100, 11, &s1) == ERROR_SUCCESS);
        CHECK(pg6_win32_register_app_constrained_change_notification(0x5200, 12, &c1) == ERROR_SUCCESS);
        CHECK(pg6_win32_register_app_state_change_notification(0x5300, 13, &s2) == ERROR_SUCCESS);
        pg6_win32_unregister_app_constrained_change_notification(s1);  // wrong kind: kept
        CHECK(app_notification_registration_count(AppNotificationKind::State) >= 2);
        std::vector<AppNotification> calls;
        const auto record = [](const AppNotification& n, void* user) {
            if (n.routine >= 0x5100 && n.routine <= 0x5300) {
                static_cast<std::vector<AppNotification>*>(user)->push_back(n);
            }
        };
        dispatch_app_suspend(record, &calls);
        CHECK(calls.size() == 3);
        CHECK(calls[0].routine == 0x5200 && calls[0].kind == AppNotificationKind::Constrained && calls[0].flag == 1 &&
              calls[0].context == 12);
        CHECK(calls[1].routine == 0x5100 && calls[1].flag == 1 && calls[1].context == 11);
        CHECK(calls[2].routine == 0x5300 && calls[2].flag == 1);
        calls.clear();
        dispatch_app_resume(record, &calls);
        CHECK(calls.size() == 3);
        CHECK(calls[0].routine == 0x5100 && calls[0].kind == AppNotificationKind::State && calls[0].flag == 0);
        CHECK(calls[1].routine == 0x5300 && calls[1].flag == 0);
        CHECK(calls[2].routine == 0x5200 && calls[2].flag == 0);
        CHECK(dispatch_app_suspend(nullptr, nullptr) == 0);

        // XLaunchNewGame sequence: constrained routines, then app-state routines, then the grace wait.
        {
            struct Trace {
                std::vector<std::string> events;
            } trace;
            const auto note = [](const AppNotification& n, void* user) {
                if (n.routine >= 0x5100 && n.routine <= 0x5300) {
                    static_cast<Trace*>(user)->events.push_back(
                        (n.kind == AppNotificationKind::Constrained ? "constrained:" : "state:") +
                        std::to_string(n.routine) + ":" + std::to_string(n.flag));
                }
            };
            const auto grace = [](uint32_t ms, void* user) {
                static_cast<Trace*>(user)->events.push_back("grace:" + std::to_string(ms));
            };
            CHECK(run_relaunch_suspend_sequence(note, &trace, grace, &trace) >= 3);
            CHECK(trace.events.size() == 4);
            CHECK(trace.events[0] == "constrained:" + std::to_string(0x5200) + ":1");
            CHECK(trace.events[1] == "state:" + std::to_string(0x5100) + ":1");
            CHECK(trace.events[2] == "state:" + std::to_string(0x5300) + ":1");
            CHECK(trace.events[3] == "grace:1000");
            reset_relaunch_request();
            std::string args;
            CHECK(!relaunch_requested(&args));
            begin_guest_relaunch("-lang de");
            CHECK(relaunch_requested(&args) && args == "-lang de");
            reset_relaunch_request();
            CHECK(!relaunch_requested(nullptr));
        }
        pg6_win32_unregister_app_state_change_notification(s1);
        pg6_win32_unregister_app_state_change_notification(s2);
        pg6_win32_unregister_app_constrained_change_notification(c1);
        CHECK(app_notification_registration_count() == base + 1);
    }

    // WER, named pipes.
    CHECK(pg6_win32_wer_register_file(u"C:\\x.log", 2, 0) == 0);
    CHECK(pg6_win32_wer_register_file(nullptr, 2, 0) == E_INVALIDARG);
    CHECK(pg6_win32_wer_register_file(u"x", 0, 0) == E_INVALIDARG);
    CHECK(pg6_win32_wer_register_file(u"x", 2, 0x80) == E_INVALIDARG);
    CHECK(pg6_win32_set_named_pipe_handle_state(0x1234, nullptr, nullptr, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    CHECK(pg6_win32_wait_named_pipe_w(u"\\\\.\\pipe\\x", 10) == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_wait_named_pipe_w(nullptr, 10) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);

    // Misc synch / interlocked leftovers.
    Pg6CriticalSection cs;
    CHECK(pg6_win32_initialize_critical_section_and_spin_count(&cs, 4000) == 1);
    EnterCriticalSection(&cs);
    LeaveCriticalSection(&cs);
    DeleteCriticalSection(&cs);
    CHECK(pg6_win32_initialize_critical_section_and_spin_count(nullptr, 0) == 0);
    const Handle sem = pg6_win32_create_semaphore_ex_w(nullptr, 1, 2, nullptr, 0, 0x1F0003);
    CHECK(sem != kNullHandle && WaitForSingleObject(sem, 0) == WAIT_OBJECT_0);
    CloseHandle(sem);
    CHECK(pg6_win32_create_semaphore_ex_w(nullptr, 1, 2, nullptr, 1, 0) == kNullHandle);
    uint8_t slist[16];
    std::memset(slist, 0xFF, sizeof(slist));
    pg6_win32_initialize_s_list_head(slist);
    bool zero = true;
    for (uint8_t b : slist) {
        zero = zero && b == 0;
    }
    CHECK(zero);
    pg6_win32_initialize_s_list_head(nullptr);

    // Host time: the guest clock may legitimately lag it (stall compensation from other threads).
    const auto t0 = std::chrono::steady_clock::now();
    pg6_win32_sleep(20);
    CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::milliseconds(15));
    pg6_win32_sleep(0);

    // VirtualQueryEx routes to VirtualQuery for the current process only.
    const uint64_t va = VirtualAlloc(0, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    CHECK(va != 0);
    Pg6MemoryBasicInformation mbi;
    mbi = Pg6MemoryBasicInformation{};
    CHECK(pg6_win32_virtual_query_ex(pg6_win32_get_current_process(), va, &mbi, sizeof(mbi)) == sizeof(mbi));
    CHECK(mbi.state == MEM_COMMIT);
    CHECK(pg6_win32_virtual_query_ex(0x1234, va, &mbi, sizeof(mbi)) == 0);
    CHECK(GetLastError() == ERROR_INVALID_HANDLE);
    VirtualFree(va, 0, MEM_RELEASE);
}

// ---------------------------------------------------------------------------
// COM
// ---------------------------------------------------------------------------

void test_com() {
    CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_MULTITHREADED) == S_OK);
    CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_MULTITHREADED) == S_FALSE);
    CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_APARTMENTTHREADED) == RPC_E_CHANGED_MODE);
    CHECK(pg6_win32_co_initialize_ex(&g_failures, 0) == E_INVALIDARG);
    pg6_win32_co_uninitialize();
    pg6_win32_co_uninitialize();
    // Balanced: the apartment mode can change again.
    CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_APARTMENTTHREADED) == S_OK);
    pg6_win32_co_uninitialize();
    pg6_win32_co_uninitialize();  // extra call is harmless
    // Initialization is per thread.
    CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_MULTITHREADED) == S_OK);
    std::thread([] { CHECK(pg6_win32_co_initialize_ex(nullptr, COINIT_APARTMENTTHREADED) == S_OK); pg6_win32_co_uninitialize(); }).join();
    pg6_win32_co_uninitialize();

    Pg6Guid clsid{0x12345678, 0x9ABC, 0xDEF0, {1, 2, 3, 4, 5, 6, 7, 8}};
    void* obj = reinterpret_cast<void*>(0x1234);
    CHECK(pg6_win32_co_create_instance(&clsid, nullptr, 1, &clsid, &obj) == REGDB_E_CLASSNOTREG);
    CHECK(obj == nullptr);
    CHECK(pg6_win32_co_create_instance(&clsid, nullptr, 1, &clsid, nullptr) == E_POINTER);
    obj = reinterpret_cast<void*>(0x1234);
    CHECK(pg6_win32_co_create_instance(nullptr, nullptr, 1, &clsid, &obj) == E_INVALIDARG && obj == nullptr);

    char16_t text[64];
    CHECK(pg6_win32_string_from_guid2(&clsid, text, 64) == 39);
    CHECK(std::u16string(text) == u"{12345678-9ABC-DEF0-0102-030405060708}");
    CHECK(pg6_win32_string_from_guid2(&clsid, text, 38) == 0);
    CHECK(pg6_win32_string_from_guid2(&clsid, text, 39) == 39);
    CHECK(pg6_win32_string_from_guid2(nullptr, text, 64) == 0);
    CHECK(pg6_win32_string_from_guid2(&clsid, nullptr, 64) == 0);

    Pg6Guid a{}, b{};
    CHECK(pg6_win32_co_create_guid(&a) == S_OK && pg6_win32_co_create_guid(&b) == S_OK);
    CHECK(std::memcmp(&a, &b, sizeof(a)) != 0);
    CHECK((a.data3 >> 12) == 4 && (a.data4[0] & 0xC0) == 0x80);  // RFC 4122 version 4
    CHECK(pg6_win32_co_create_guid(nullptr) == E_INVALIDARG);

    // CoTaskMem* use the process heap; foreign pointers are ignored.
    const uint64_t mem = pg6_win32_co_task_mem_alloc(64);
    CHECK(mem != 0 && HeapSize(GetProcessHeap(), 0, mem) >= 64);
    pg6_win32_co_task_mem_free(mem);
    CHECK(HeapSize(GetProcessHeap(), 0, mem) == kHeapSizeError);
    pg6_win32_co_task_mem_free(mem);
    pg6_win32_co_task_mem_free(0);
    pg6_win32_co_task_mem_free(0x1234);
    CHECK(pg6_win32_co_task_mem_alloc(0) != 0);

    // PropVariantClear frees LPWSTR payloads and resets the variant.
    uint8_t pv[24];
    std::memset(pv, 0xCC, sizeof(pv));
    const uint64_t str = pg6_win32_co_task_mem_alloc(16);
    uint16_t vt = 31;
    std::memset(pv, 0, sizeof(pv));
    std::memcpy(pv, &vt, 2);
    std::memcpy(pv + 8, &str, 8);
    CHECK(pg6_win32_prop_variant_clear(pv) == S_OK);
    CHECK(HeapSize(GetProcessHeap(), 0, str) == kHeapSizeError);
    bool zero = true;
    for (uint8_t byte : pv) {
        zero = zero && byte == 0;
    }
    CHECK(zero);
    CHECK(pg6_win32_prop_variant_clear(nullptr) == E_INVALIDARG);
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

void test_registry() {
    registry_clear();
    Pg6Handle key = 0xDEAD;
    // Empty by default.
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"SOFTWARE\\Vendor", &key) == ERROR_FILE_NOT_FOUND);
    CHECK(key == 0);
    CHECK(pg6_win32_reg_open_key_w(HKEY_CURRENT_USER, u"Software", &key) == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_reg_open_key_w(0x123, u"x", &key) == ERROR_INVALID_HANDLE);
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"x", nullptr) == ERROR_INVALID_PARAMETER);
    // Opening a predefined key without a subkey succeeds and returns it.
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, nullptr, &key) == 0 && key == HKEY_LOCAL_MACHINE);
    CHECK(pg6_win32_reg_open_key_w(0x80000002u, u"", &key) == 0 && key == 0x80000002u);  // 32-bit form
    CHECK(pg6_win32_reg_close_key(key) == 0);  // closing a predefined key is a no-op
    uint32_t type = 99, size = 4;
    uint8_t data[8];
    CHECK(pg6_win32_reg_query_value_ex_w(HKEY_LOCAL_MACHINE, u"Value", nullptr, &type, data, &size) ==
          ERROR_FILE_NOT_FOUND);

    // A populated registry (set up by the runtime).
    const uint32_t dword = 0x11223344;
    registry_set_value("HKEY_LOCAL_MACHINE\\Software\\Vendor\\App", u"Version", REG_DWORD, &dword, 4);
    registry_set_value("hklm/software/vendor/app", u"Name", REG_SZ, u"Game", 10);
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"SOFTWARE\\VENDOR", &key) == 0);  // implicit parent
    CHECK(key != 0 && key != HKEY_LOCAL_MACHINE);
    Pg6Handle app = 0;
    CHECK(pg6_win32_reg_open_key_w(key, u"App", &app) == 0);
    CHECK(pg6_win32_reg_open_key_w(key, u"Missing", &app) == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"Software\\Vendor\\App", &app) == 0);
    CHECK(pg6_win32_reg_close_key(key) == 0);
    CHECK(pg6_win32_reg_close_key(key) == ERROR_INVALID_HANDLE);

    size = 4;
    type = 0;
    std::memset(data, 0, sizeof(data));
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"version", nullptr, &type, data, &size) == 0);  // case-insensitive
    CHECK(type == REG_DWORD && size == 4);
    uint32_t got = 0;
    std::memcpy(&got, data, 4);
    CHECK(got == dword);
    size = 2;  // too small
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Version", nullptr, &type, data, &size) == ERROR_MORE_DATA && size == 4);
    size = 0;
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Name", nullptr, &type, nullptr, &size) == 0);  // size query
    CHECK(size == 10 && type == REG_SZ);
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Name", nullptr, nullptr, nullptr, nullptr) == 0);
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Nope", nullptr, &type, data, &size) == ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Version", &size, &type, data, &size) == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_reg_query_value_ex_w(app, u"Version", nullptr, &type, data, nullptr) == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_reg_query_value_ex_w(0x999, u"Version", nullptr, &type, data, &size) == ERROR_INVALID_HANDLE);
    CHECK(pg6_win32_reg_query_value_ex_w(HKEY_LOCAL_MACHINE, u"Version", nullptr, &type, data, &size) ==
          ERROR_FILE_NOT_FOUND);
    CHECK(pg6_win32_reg_close_key(app) == 0);
    CHECK(pg6_win32_reg_close_key(0) == ERROR_INVALID_HANDLE);
    registry_clear();
    CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"Software\\Vendor\\App", &app) == ERROR_FILE_NOT_FOUND);
}

// ---------------------------------------------------------------------------
// bcrypt
// ---------------------------------------------------------------------------

void test_bcrypt() {
    Pg6Handle alg = 0xDEAD;
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&alg, u"RNG", nullptr, 0) == STATUS_SUCCESS);
    CHECK(alg != 0 && alg != 0xDEAD);
    Pg6Handle alg2 = 0;
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&alg2, u"rng", u"Microsoft Primitive Provider", 0) == STATUS_SUCCESS);
    CHECK(alg2 != alg);

    uint8_t a[64], b[64];
    std::memset(a, 0, sizeof(a));
    std::memset(b, 0, sizeof(b));
    CHECK(pg6_win32_bcrypt_gen_random(alg, a, sizeof(a), 0) == STATUS_SUCCESS);
    CHECK(pg6_win32_bcrypt_gen_random(alg, b, sizeof(b), 0) == STATUS_SUCCESS);
    CHECK(std::memcmp(a, b, sizeof(a)) != 0);
    int nonzero = 0;
    for (uint8_t v : a) {
        nonzero += v != 0;
    }
    CHECK(nonzero > 40);  // 64 random bytes: P(<=40 non-zero) is astronomically small
    // System-preferred RNG: NULL handle with the flag.
    CHECK(pg6_win32_bcrypt_gen_random(0, a, sizeof(a), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == STATUS_SUCCESS);
    CHECK(std::memcmp(a, b, sizeof(a)) != 0);
    // Odd sizes only touch the requested bytes.
    uint8_t guard[16];
    std::memset(guard, 0x7E, sizeof(guard));
    CHECK(pg6_win32_bcrypt_gen_random(alg, guard + 4, 5, 0) == STATUS_SUCCESS);
    CHECK(guard[3] == 0x7E && guard[9] == 0x7E);
    CHECK(pg6_win32_bcrypt_gen_random(alg, nullptr, 0, 0) == STATUS_SUCCESS);
    CHECK(pg6_win32_bcrypt_gen_random(alg, nullptr, 8, 0) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_gen_random(0, a, 8, 0) == STATUS_INVALID_HANDLE);
    CHECK(pg6_win32_bcrypt_gen_random(alg, a, 8, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_gen_random(alg, a, 8, 0x80) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_gen_random(0x5555, a, 8, 0) == STATUS_INVALID_HANDLE);
    // Large request.
    std::vector<uint8_t> big(1 << 16, 0);
    CHECK(pg6_win32_bcrypt_gen_random(alg, big.data(), static_cast<uint32_t>(big.size()), 0) == STATUS_SUCCESS);
    std::set<uint8_t> distinct(big.begin(), big.end());
    CHECK(distinct.size() > 200);

    // Open errors.
    Pg6Handle h = 7;
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, u"AES", nullptr, 0) == STATUS_NOT_SUPPORTED && h == 0);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, u"SHA256", nullptr, 0) == STATUS_NOT_SUPPORTED);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, u"NOPE", nullptr, 0) == STATUS_NOT_FOUND);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, u"RNG", u"Other Provider", 0) == STATUS_NOT_FOUND);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, nullptr, nullptr, 0) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(&h, u"RNG", nullptr, 8) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_open_algorithm_provider(nullptr, u"RNG", nullptr, 0) == STATUS_INVALID_PARAMETER);

    // Close.
    CHECK(pg6_win32_bcrypt_close_algorithm_provider(alg, 1) == STATUS_INVALID_PARAMETER);
    CHECK(pg6_win32_bcrypt_close_algorithm_provider(alg, 0) == STATUS_SUCCESS);
    CHECK(pg6_win32_bcrypt_close_algorithm_provider(alg, 0) == STATUS_INVALID_HANDLE);
    CHECK(pg6_win32_bcrypt_gen_random(alg, a, 8, 0) == STATUS_INVALID_HANDLE);
    CHECK(pg6_win32_bcrypt_gen_random(alg2, a, 8, 0) == STATUS_SUCCESS);
    CHECK(pg6_win32_bcrypt_close_algorithm_provider(alg2, 0) == STATUS_SUCCESS);
    CHECK(pg6_win32_bcrypt_close_algorithm_provider(0, 0) == STATUS_INVALID_HANDLE);

    // Concurrent generation.
    std::vector<std::thread> threads;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([] {
            uint8_t buf[32];
            for (int k = 0; k < 100; ++k) {
                CHECK(pg6_win32_bcrypt_gen_random(0, buf, sizeof(buf), BCRYPT_USE_SYSTEM_PREFERRED_RNG) == STATUS_SUCCESS);
            }
        });
    }
    for (auto& t : threads) {
        t.join();
    }
}

// ---------------------------------------------------------------------------
// Window fake
// ---------------------------------------------------------------------------

// Class names are MAKEINTATOM-style "name or atom" pointers: a value with HIWORD == 0 is an atom.
// Emscripten places string literals below 64 KiB on wasm64, so literals would be read as atoms;
// copy names onto the heap (guest pointers are never below 64 KiB either).
const char* class_name_ptr(const char* literal) {
    static std::deque<std::string> keep;
    keep.emplace_back(literal);
    return keep.back().c_str();
}

// The guest form of a host pointer, for fields of guest structures (class_name).
const char* guest_name(const char* literal) {
    return reinterpret_cast<const char*>(
        static_cast<uintptr_t>(playgta6::os::guest_window::guest_address(class_name_ptr(literal))));
}

void test_windows() {
    reset_window_state();
    Pg6WndClassExA wc{};
    wc.size = sizeof(wc);
    wc.window_proc = 0x140001000;
    wc.class_name = guest_name("TitleWindow");
    const uint16_t atom = pg6_win32_register_class_ex_a(&wc);
    CHECK(atom >= 0xC000);
    CHECK(pg6_win32_register_class_ex_a(&wc) == 0);
    CHECK(GetLastError() == ERROR_CLASS_ALREADY_EXISTS);
    wc.class_name = guest_name("TITLEWINDOW");  // class names are case-insensitive
    CHECK(pg6_win32_register_class_ex_a(&wc) == 0);
    wc.class_name = guest_name("Other");
    CHECK(pg6_win32_register_class_ex_a(&wc) == atom + 1);
    Pg6WndClassExA bad = wc;
    bad.size = 48;
    CHECK(pg6_win32_register_class_ex_a(&bad) == 0 && GetLastError() == ERROR_INVALID_PARAMETER);
    bad = wc;
    bad.class_name = nullptr;
    CHECK(pg6_win32_register_class_ex_a(&bad) == 0);
    bad = wc;
    bad.class_name = reinterpret_cast<const char*>(0x1234);  // an atom, not a name
    CHECK(pg6_win32_register_class_ex_a(&bad) == 0);
    bad = wc;
    bad.class_name = guest_name("NoProc");
    bad.window_proc = 0;
    CHECK(pg6_win32_register_class_ex_a(&bad) == 0);
    CHECK(pg6_win32_register_class_ex_a(nullptr) == 0);

    CHECK(window_count() == 0);
    CHECK(pg6_win32_create_window_ex_a(0, class_name_ptr("NoSuchClass"), "t", 0, 0, 0, 1, 1, 0, 0, 0, nullptr) == 0);
    CHECK(GetLastError() == ERROR_CANNOT_FIND_WND_CLASS);
    CHECK(pg6_win32_create_window_ex_a(0, nullptr, "t", 0, 0, 0, 1, 1, 0, 0, 0, nullptr) == 0);
    const Pg6Handle hwnd =
        pg6_win32_create_window_ex_a(0, class_name_ptr("titlewindow"), "Title", 0x10CF0000, 0, 0, 1920, 1080, 0, 0, 0x140000000, nullptr);
    CHECK(hwnd != 0 && window_count() == 1);
    const Pg6Handle by_atom = pg6_win32_create_window_ex_a(
        0, reinterpret_cast<const char*>(static_cast<uintptr_t>(atom)), nullptr, 0, 0, 0, 1, 1, hwnd, 0, 0, nullptr);
    CHECK(by_atom != 0 && by_atom != hwnd);
    CHECK(pg6_win32_create_window_ex_a(0, class_name_ptr("TitleWindow"), nullptr, 0, 0, 0, 1, 1, 0xBAD, 0, 0, nullptr) == 0);
    CHECK(GetLastError() == ERROR_INVALID_WINDOW_HANDLE);

    // DefWindowProc: 0, except WM_NCCREATE which must be TRUE for creation to proceed.
    CHECK(pg6_win32_def_window_proc_a(hwnd, 0x0010, 0, 0) == 0);
    CHECK(pg6_win32_def_window_proc_a(hwnd, 0x0081, 0, 0) == 1);

    // ShowWindow returns the previous visibility.
    CHECK(pg6_win32_show_window(hwnd, 5) == 0);
    CHECK(pg6_win32_show_window(hwnd, 5) == 1);
    CHECK(pg6_win32_show_window(hwnd, 0) == 1);
    CHECK(pg6_win32_show_window(hwnd, 0) == 0);
    CHECK(pg6_win32_show_window(0x9999, 5) == 0 && GetLastError() == ERROR_INVALID_WINDOW_HANDLE);

    // The queue is empty unless the runtime posts into it.
    Pg6Msg msg;
    std::memset(&msg, 0x11, sizeof(msg));
    CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, PM_REMOVE) == 0);
    CHECK(msg.message == 0x11111111u);  // untouched when nothing is available
    CHECK(pg6_win32_peek_message_a(nullptr, 0, 0, 0, PM_REMOVE) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(pg6_win32_peek_message_a(&msg, 0x9999, 0, 0, PM_REMOVE) == 0);
    CHECK(GetLastError() == ERROR_INVALID_WINDOW_HANDLE);

    CHECK(post_window_message(hwnd, 0x0100, 'A', 0x1E0001));
    CHECK(post_window_message(by_atom, 0x0200, 0, 5));
    CHECK(post_window_message(0, 0x0400, 1, 2));  // thread message
    CHECK(!post_window_message(0x9999, 0x0100, 0, 0));
    CHECK(queued_message_count() == 3);
    // PM_NOREMOVE peeks without consuming; filters select by window and range.
    CHECK(pg6_win32_peek_message_a(&msg, by_atom, 0, 0, 0) == 1 && msg.message == 0x0200 && msg.lparam == 5);
    CHECK(queued_message_count() == 3);
    CHECK(pg6_win32_peek_message_a(&msg, 0, 0x0150, 0x0300, PM_REMOVE) == 1 && msg.message == 0x0200);
    CHECK(queued_message_count() == 2);
    CHECK(pg6_win32_peek_message_a(&msg, ~uint64_t{0}, 0, 0, PM_REMOVE) == 1 && msg.hwnd == 0 && msg.message == 0x0400);
    CHECK(pg6_win32_peek_message_a(&msg, by_atom, 0, 0, PM_REMOVE) == 0);
    CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, PM_REMOVE) == 1);
    CHECK(msg.hwnd == hwnd && msg.message == 0x0100 && msg.wparam == 'A' && msg.lparam == 0x1E0001);
    CHECK(queued_message_count() == 0);

    // TranslateMessage generates no characters; DispatchMessage counts but cannot call the guest.
    CHECK(pg6_win32_translate_message(&msg) == 0);
    CHECK(pg6_win32_translate_message(nullptr) == 0 && GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(dispatched_message_count() == 0);
    CHECK(pg6_win32_dispatch_message_a(&msg) == 0);
    CHECK(dispatched_message_count() == 1);
    CHECK(pg6_win32_dispatch_message_a(nullptr) == 0);

    reset_window_state();
    CHECK(window_count() == 0 && queued_message_count() == 0);
    CHECK(pg6_win32_create_window_ex_a(0, class_name_ptr("TitleWindow"), nullptr, 0, 0, 0, 1, 1, 0, 0, 0, nullptr) == 0);
}

}  // namespace

// Game data on HTTPFS: attribute queries only open the file, and a file's size is probed once
// (the probe is ~2*log2(size) range reads) and reused by later handles to the same path.
void test_httpfs_size_cache() {
    using playgta6::os::HttpfsMailbox;
    using playgta6::os::HttpfsMailboxClient;
    using playgta6::os::HttpfsOp;
    using playgta6::os::HttpfsStatus;
    auto mailbox = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*mailbox);
    const uint64_t kSize = 123457;
    int opens = 0;
    int reads = 0;
    int slow_read_ms = 0;
    HttpfsMailboxClient client(mailbox.get(), [&](HttpfsMailbox& mb) {
        if (mb.op == static_cast<uint32_t>(HttpfsOp::Open)) {
            const std::string path(reinterpret_cast<const char*>(mb.payload),
                                   static_cast<size_t>(mb.length));
            ++opens;
            if (path.size() >= 7 && path.compare(path.size() - 7, 7, "big.rpf") == 0) {
                HttpfsMailboxClient::complete_response(mb, 3);
            } else {
                HttpfsMailboxClient::complete_response(mb, -2, HttpfsStatus::Error);
            }
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Read)) {
            ++reads;
            if (slow_read_ms != 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(slow_read_ms));
            }
            const uint64_t n = mb.offset >= kSize ? 0 : std::min<uint64_t>(mb.length, kSize - mb.offset);
            std::memset(mb.payload, 0x5A, static_cast<size_t>(n));
            HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n));
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Close)) {
            HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            HttpfsMailboxClient::complete_response(mb, -38, HttpfsStatus::Error);
        }
    });
    set_httpfs_client(&client);

    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\big.rpf") == FILE_ATTRIBUTE_READONLY);
    CHECK(opens == 1 && reads == 0);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\missing.rpf") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);

    const Handle a = CreateFileW(u"G:\\data\\big.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(a != INVALID_HANDLE_VALUE);
    int64_t size = 0;
    CHECK(GetFileSizeEx(a, &size) && static_cast<uint64_t>(size) == kSize);
    const int probe_reads = reads;
    CHECK(probe_reads > 2);
    CloseHandle(a);

    const Handle b = CreateFileW(u"G:\\data\\big.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(b != INVALID_HANDLE_VALUE);
    size = 0;
    CHECK(GetFileSizeEx(b, &size) && static_cast<uint64_t>(size) == kSize);
    CHECK(reads == probe_reads);  // served from the per-path cache
    CloseHandle(b);

    // A new client starts with an empty cache.
    set_httpfs_client(nullptr);
    set_httpfs_client(&client);
    const Handle c = CreateFileW(u"G:\\data\\big.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(GetFileSizeEx(c, &size) && static_cast<uint64_t>(size) == kSize);
    CHECK(reads == 2 * probe_reads);

    // A slow package read counts as a host stall (kept off the guest clocks); a fast one does not.
    ResetHostStallForTesting();
    uint8_t buf[16];
    uint32_t got = 0;
    CHECK(ReadFile(c, buf, sizeof(buf), &got, nullptr) && got == sizeof(buf));
    CHECK(TotalHostStallNs() == 0);
    slow_read_ms = 80;
    CHECK(ReadFile(c, buf, sizeof(buf), &got, nullptr) && got == sizeof(buf));
    CHECK(TotalHostStallNs() >= kHostStallThresholdNs);
    ResetHostStallForTesting();
    CloseHandle(c);
    set_httpfs_client(nullptr);
}

// Item 30: package archives are tens of GB. A synthetic sparse 80 GiB host file (content is a
// pure function of the offset, nothing stored) is read at offsets above 4/16/64 GiB through the
// kernel file API; transient host failures are retried by the host layer, a persistent failure
// is reported as an error and leaves the caller's buffer untouched (no zero-fill, no short read).
static uint8_t sparse_byte(uint64_t off) {
    return static_cast<uint8_t>((off * 0x9E3779B97F4A7C15ull) >> 56);
}

static void test_httpfs_sparse_64bit_and_retry() {
    using playgta6::os::HttpfsMailbox;
    using playgta6::os::HttpfsMailboxClient;
    using playgta6::os::HttpfsOp;
    using playgta6::os::HttpfsStatus;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kSize = 80 * kGiB;
    int fail_next_reads = 0;
    uint64_t max_chunk = 0;
    auto mailbox = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*mailbox);
    HttpfsMailboxClient client(mailbox.get(), [&](HttpfsMailbox& mb) {
        if (mb.op == static_cast<uint32_t>(HttpfsOp::Open)) {
            HttpfsMailboxClient::complete_response(mb, 7);
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Read)) {
            if (fail_next_reads > 0) {
                --fail_next_reads;
                HttpfsMailboxClient::complete_response(mb, -5, HttpfsStatus::Error);
                return;
            }
            max_chunk = std::max<uint64_t>(max_chunk, mb.length);
            const uint64_t n = mb.offset >= kSize ? 0 : std::min<uint64_t>(mb.length, kSize - mb.offset);
            for (uint64_t i = 0; i < n; ++i) {
                mb.payload[i] = sparse_byte(mb.offset + i);
            }
            HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n));
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Close)) {
            HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            HttpfsMailboxClient::complete_response(mb, -38, HttpfsStatus::Error);
        }
    });
    std::vector<uint32_t> sleeps;
    HttpfsMailboxClient::RetryPolicy policy;
    policy.sleep = [&](uint32_t ms) { sleeps.push_back(ms); };
    client.set_retry_policy(policy);
    set_httpfs_client(&client);

    const Handle h = CreateFileW(u"G:\\data\\levels.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(h != INVALID_HANDLE_VALUE);
    int64_t size = 0;
    CHECK(GetFileSizeEx(h, &size) && static_cast<uint64_t>(size) == kSize);

    const uint64_t offsets[] = {4 * kGiB - 8, 5 * kGiB + 3, 16 * kGiB + 1, 70 * kGiB + 12345};
    for (const uint64_t off : offsets) {
        int64_t pos = 0;
        CHECK(SetFilePointerEx(h, static_cast<int64_t>(off), &pos, 0) && static_cast<uint64_t>(pos) == off);
        uint8_t buf[32];
        uint32_t got = 0;
        CHECK(ReadFile(h, buf, sizeof(buf), &got, nullptr) && got == sizeof(buf));
        bool ok = true;
        for (uint32_t i = 0; i < got; ++i) {
            ok = ok && buf[i] == sparse_byte(off + i);
        }
        CHECK(ok);
    }
    CHECK(max_chunk <= playgta6::os::kHttpfsPayloadBytes);  // ranged reads, never a whole archive

    // One transient failure is retried by the host layer and invisible to the title.
    sleeps.clear();
    fail_next_reads = 1;
    {
        const uint64_t off = 70 * kGiB;
        uint8_t buf[16];
        uint32_t got = 0;
        CHECK(SetFilePointerEx(h, static_cast<int64_t>(off), nullptr, 0));
        CHECK(ReadFile(h, buf, sizeof(buf), &got, nullptr) && got == sizeof(buf));
        CHECK(buf[0] == sparse_byte(off));
        CHECK(sleeps.size() == 1 && sleeps[0] == 20);
        CHECK(client.retried_chunks() == 1);
    }

    // A persistent failure is bounded, backs off exponentially, and surfaces as a read error with
    // the buffer left as the caller had it.
    sleeps.clear();
    fail_next_reads = 1000;
    {
        uint8_t buf[16];
        std::memset(buf, 0xCC, sizeof(buf));
        uint32_t got = 99;
        CHECK(SetFilePointerEx(h, static_cast<int64_t>(5 * kGiB), nullptr, 0));
        CHECK(!ReadFile(h, buf, sizeof(buf), &got, nullptr));
        CHECK(GetLastError() == ERROR_READ_FAULT);
        CHECK(got == 0);
        CHECK(buf[0] == 0xCC && buf[15] == 0xCC);
        CHECK((sleeps == std::vector<uint32_t>{20, 40, 80}));
        CHECK(fail_next_reads == 1000 - 4);
    }
    // Reading at the very end is a clean EOF (0 bytes, success), not an error.
    fail_next_reads = 0;
    uint8_t eof_buf[4];
    uint32_t got = 7;
    CHECK(SetFilePointerEx(h, static_cast<int64_t>(kSize), nullptr, 0));
    CHECK(ReadFile(h, eof_buf, sizeof(eof_buf), &got, nullptr) && got == 0);
    CloseHandle(h);
    set_httpfs_client(nullptr);
}

static void test_stall_compensation() {
    using namespace playgta6::os::win32;
    ResetHostStallForTesting();
    int64_t a = 0;
    QueryPerformanceCounter(&a);
    ReportHostStall(kHostStallThresholdNs - 1);  // below threshold: ignored
    CHECK(TotalHostStallNs() == 0);
    ReportHostStall(5'000'000'000LL);  // 5 s host stall
    CHECK(TotalHostStallNs() == 5'000'000'000LL);
    int64_t b = 0;
    QueryPerformanceCounter(&b);
    CHECK(b >= a);                              // monotonic
    CHECK(b - a < 1'000'000'000LL);             // stall not visible to guest
    CHECK(GetTickCount64() < 1000u + static_cast<uint64_t>(b / 1'000'000LL));
    ResetHostStallForTesting();
    {
        HostStallScope fast;
    }
    CHECK(TotalHostStallNs() == 0);
    {
        HostStallScope slow;
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    CHECK(TotalHostStallNs() >= kHostStallThresholdNs);
    ResetHostStallForTesting();
}

// #2419: guest threads blocked on host GPU work freeze the guest clock while they wait.
static void test_gpu_wait_clock_freeze() {
    using namespace playgta6::os::win32;
    constexpr int64_t ms = 1'000'000LL;
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(100 * ms, 10'000 * ms);
    const auto at = [](int64_t raw_ms) { return GuestClockNsAtForTesting(raw_ms * 1'000'000LL) / 1'000'000LL; };
    CHECK(at(1000) == 1000);
    // One long wait: the first 100 ms count, then the clock holds still.
    const int64_t a = BeginHostGpuWaitAtForTesting(1000 * ms);
    CHECK(a >= 0);
    CHECK(at(1050) == 1050);
    CHECK(at(1100) == 1100);
    CHECK(at(5000) == 1100);
    // A second wait overlapping the first: the freeze continues until the last one ends.
    const int64_t b = BeginHostGpuWaitAtForTesting(2000 * ms);
    EndHostGpuWaitAtForTesting(a, 6000 * ms);
    CHECK(at(6000) == 1100);
    CHECK(at(7000) == 1100);
    EndHostGpuWaitAtForTesting(b, 8000 * ms);
    CHECK(at(8000) == 1100);
    CHECK(at(9000) == 2100);
    CHECK(TotalHostGpuWaitNs() == 6900 * ms);
    CHECK(ActiveHostGpuWaits() == 0);
    // A wait shorter than the threshold changes nothing.
    const int64_t c = BeginHostGpuWaitAtForTesting(10'000 * ms);
    EndHostGpuWaitAtForTesting(c, 10'050 * ms);
    CHECK(at(10'100) - at(9000) == 1100);
    // A wait that never ends: the clock runs again after max_freeze, continuously.
    const int64_t d = BeginHostGpuWaitAtForTesting(20'000 * ms);
    const int64_t held = at(20'100);
    CHECK(at(30'100) == held);
    CHECK(at(30'600) == held + 500);
    const int64_t before_end = at(40'000);
    EndHostGpuWaitAtForTesting(d, 40'000 * ms);
    CHECK(at(40'000) == before_end);
    CHECK(at(41'000) == before_end + 1000);
    // Off: waits are not tracked.
    SetHostGpuWaitCompensation(0, kHostGpuWaitMaxFreezeNs);
    CHECK(BeginHostGpuWaitAtForTesting(50'000 * ms) == -1);
    CHECK(ActiveHostGpuWaits() == 0);
    // Live waits on the real clock keep QueryPerformanceCounter monotonic.
    SetHostGpuWaitCompensation(kHostGpuWaitThresholdNs, kHostGpuWaitMaxFreezeNs);
    ResetHostStallForTesting();
    int64_t q0 = 0;
    QueryPerformanceCounter(&q0);
    {
        HostGpuWaitScope wait;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    int64_t q1 = 0;
    QueryPerformanceCounter(&q1);
    CHECK(q1 >= q0);
    ResetHostStallForTesting();
}

// #2419: a guest Sleep of >= kGuestTimeoutMinMs lasts its duration in guest time, so a clock hold
// pauses a Sleep(1000) watchdog tick instead of letting it count wall seconds.
static void test_guest_timeouts_in_guest_time() {
    using namespace playgta6::os::win32;
    constexpr int64_t ms = 1'000'000LL;
    // Pure rule: owed guest time, bounded by the extension cap past the host-time timeout.
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 1000 * ms, 1000 * ms, 180'000 * ms) == 0);
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 1200 * ms, 1000 * ms, 180'000 * ms) == 0);
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 100 * ms, 1000 * ms, 180'000 * ms) == 900 * ms);
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 100 * ms, 30'000 * ms, 180'000 * ms) == 900 * ms);
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 100 * ms, 180'800 * ms, 180'000 * ms) == 200 * ms);
    CHECK(GuestTimeoutRemainingNs(1000 * ms, 100 * ms, 181'000 * ms, 180'000 * ms) == 0);
    // Short and infinite timeouts are not tracked.
    CHECK(GuestTimeout(kGuestTimeoutMinMs - 1).remaining_ms() == 0);
    CHECK(GuestTimeout(0xFFFFFFFFu).remaining_ms() == 0);

    // Live: while a GPU wait holds the clock, a Sleep(100) does not finish (it finishes ~100 ms of
    // guest time after the hold ends); a 100 ms timed wait still times out in host time, so a thread
    // the held wait depends on keeps running.
    ResetHostStallForTesting();
    SetHostGpuWaitCompensation(1 * ms, kHostGpuWaitMaxFreezeNs);
    const Handle ev = CreateEventW(nullptr, true, false, nullptr);
    std::atomic<bool> slept{false};
    std::atomic<uint32_t> wait_result{0xDEADu};
    const int64_t hold = BeginHostGpuWait();
    CHECK(hold >= 0);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));  // past the threshold: clock held
    std::thread sleeper([&] {
        pg6_win32_sleep(100);
        slept.store(true);
    });
    std::thread waiter([&] { wait_result.store(pg6_win32_wait_for_single_object(ev, 100)); });
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    waiter.join();
    CHECK(!slept.load());
    CHECK(wait_result.load() == WAIT_TIMEOUT);
    const auto released = std::chrono::steady_clock::now();
    EndHostGpuWait(hold);
    sleeper.join();
    const auto after_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - released)
                              .count();
    CHECK(slept.load());
    CHECK(after_ms >= 80);
    CloseHandle(ev);
    // A short sleep is a poll: it runs in host time even while the clock is held.
    const int64_t hold2 = BeginHostGpuWait();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const auto t0 = std::chrono::steady_clock::now();
    pg6_win32_sleep(10);
    CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(300));
    EndHostGpuWait(hold2);
    SetHostGpuWaitCompensation(kHostGpuWaitThresholdNs, kHostGpuWaitMaxFreezeNs);
    ResetHostStallForTesting();
}

static void test_httpfs_stat_cache_and_invalidation() {
    using playgta6::os::HttpfsMailbox;
    using playgta6::os::HttpfsMailboxClient;
    using playgta6::os::HttpfsOp;
    using playgta6::os::HttpfsStatus;

    auto mailbox = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*mailbox);
    const uint64_t kSize = 40963;
    std::atomic<int> opens{0};
    std::atomic<int> reads{0};
    HttpfsMailboxClient client(mailbox.get(), [&](HttpfsMailbox& mb) {
        if (mb.op == static_cast<uint32_t>(HttpfsOp::Open)) {
            const std::string path(reinterpret_cast<const char*>(mb.payload),
                                   static_cast<size_t>(mb.length));
            opens.fetch_add(1, std::memory_order_relaxed);
            if (path == "data/cached.rpf") {
                HttpfsMailboxClient::complete_response(mb, 5);
            } else {
                HttpfsMailboxClient::complete_response(mb, -2, HttpfsStatus::Error);
            }
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Read)) {
            reads.fetch_add(1, std::memory_order_relaxed);
            const uint64_t n = mb.offset >= kSize ? 0 : std::min<uint64_t>(mb.length, kSize - mb.offset);
            std::memset(mb.payload, 0x33, static_cast<size_t>(n));
            HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(n));
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Close)) {
            HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            HttpfsMailboxClient::complete_response(mb, -38, HttpfsStatus::Error);
        }
    });

    const uint64_t gen0 = httpfs_client_generation();
    set_httpfs_client(&client);
    const uint64_t gen1 = httpfs_client_generation();
    CHECK(gen1 > gen0);

    // 1. Positive attribute query populates existence cache without probing size.
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\cached.rpf") == FILE_ATTRIBUTE_READONLY);
    CHECK(opens.load() == 1 && reads.load() == 0);
    // Repeated W and A attribute queries hit cache with 0 extra opens.
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\cached.rpf") == FILE_ATTRIBUTE_READONLY);
    CHECK(pg6_win32_get_file_attributes_a("G:/data/cached.rpf") == FILE_ATTRIBUTE_READONLY);
    CHECK(opens.load() == 1 && reads.load() == 0);

    // 2. Negative probe is cached: second missing query triggers 0 extra opens.
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\absent.rpf") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(opens.load() == 2);
    CHECK(pg6_win32_get_file_attributes_a("G:\\data\\absent.rpf") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    Pg6Win32FileAttributeData attr_data{};
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\data\\absent.rpf", 0, &attr_data) == 0);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    Pg6Win32FindDataW find_data{};
    CHECK(pg6_win32_find_first_file_w(u"G:\\data\\absent.rpf", &find_data) == INVALID_HANDLE_VALUE);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(opens.load() == 2 && reads.load() == 0);

    // 3. Size upgrade: GetFileAttributesExW on cached-without-size entry probes size once and upgrades.
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\data\\cached.rpf", 0, &attr_data) == 1);
    CHECK(attr_data.file_attributes == FILE_ATTRIBUTE_READONLY);
    CHECK(((static_cast<uint64_t>(attr_data.file_size_high) << 32) | attr_data.file_size_low) == kSize);
    CHECK(opens.load() == 3);
    const int reads_after_upgrade = reads.load();
    CHECK(reads_after_upgrade > 2);

    // Subsequent GetFileAttributesExW and FindFirstFileW hit the upgraded cache: 0 opens, 0 reads.
    std::memset(&attr_data, 0, sizeof(attr_data));
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\data\\cached.rpf", 0, &attr_data) == 1);
    CHECK(((static_cast<uint64_t>(attr_data.file_size_high) << 32) | attr_data.file_size_low) == kSize);
    const Handle fh = pg6_win32_find_first_file_w(u"G:\\data\\cached.rpf", &find_data);
    CHECK(fh != INVALID_HANDLE_VALUE);
    CHECK(((static_cast<uint64_t>(find_data.file_size_high) << 32) | find_data.file_size_low) == kSize);
    CHECK(pg6_win32_find_close(fh) == 1);
    CHECK(opens.load() == 3 && reads.load() == reads_after_upgrade);

    // 4. Re-installing the SAME client pointer still bumps generation and invalidates the cache.
    set_httpfs_client(&client);
    CHECK(httpfs_client_generation() > gen1);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\cached.rpf") == FILE_ATTRIBUTE_READONLY);
    CHECK(opens.load() == 4);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\absent.rpf") == kInvalidAttrs);
    CHECK(opens.load() == 5);

    // 5. Clearing the client bypasses cache (does not return stale positive hit).
    set_httpfs_client(nullptr);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\cached.rpf") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(opens.load() == 5);

    // 6. Fast 1-roundtrip HttpfsOp::Stat path resolves existence & exact size with 0 opens / 0 reads.
    std::atomic<int> stat_ops{0};
    std::atomic<int> stat_opens{0};
    std::atomic<int> stat_reads{0};
    constexpr uint64_t kFastSize = 5368709120ull;  // 5 GiB
    auto fast_mb = std::make_unique<HttpfsMailbox>();
    HttpfsMailboxClient::init_mailbox(*fast_mb);
    HttpfsMailboxClient fast_client(fast_mb.get(), [&](HttpfsMailbox& mb) {
        if (mb.op == static_cast<uint32_t>(HttpfsOp::Stat)) {
            const std::string path(reinterpret_cast<const char*>(mb.payload),
                                   static_cast<size_t>(mb.length));
            stat_ops.fetch_add(1, std::memory_order_relaxed);
            if (path == "data/fast.rpf") {
                HttpfsMailboxClient::complete_response(mb, static_cast<int64_t>(kFastSize));
            } else {
                HttpfsMailboxClient::complete_response(mb, -2, HttpfsStatus::Error);
            }
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Open)) {
            stat_opens.fetch_add(1, std::memory_order_relaxed);
            HttpfsMailboxClient::complete_response(mb, 9);
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Read)) {
            stat_reads.fetch_add(1, std::memory_order_relaxed);
            HttpfsMailboxClient::complete_response(mb, 0);
        } else if (mb.op == static_cast<uint32_t>(HttpfsOp::Close)) {
            HttpfsMailboxClient::complete_response(mb, 0);
        } else {
            HttpfsMailboxClient::complete_response(mb, -38, HttpfsStatus::Error);
        }
    });
    set_httpfs_client(&fast_client);
    std::memset(&attr_data, 0, sizeof(attr_data));
    CHECK(pg6_win32_get_file_attributes_ex_w(u"G:\\data\\fast.rpf", 0, &attr_data) == 1);
    CHECK(((static_cast<uint64_t>(attr_data.file_size_high) << 32) | attr_data.file_size_low) == kFastSize);
    CHECK(stat_ops.load() == 1 && stat_opens.load() == 0 && stat_reads.load() == 0);
    CHECK(pg6_win32_get_file_attributes_w(u"G:\\data\\nope.rpf") == kInvalidAttrs);
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);
    CHECK(stat_ops.load() == 2 && stat_opens.load() == 0 && stat_reads.load() == 0);
    const Handle fh_fast = CreateFileW(u"G:\\data\\fast.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(fh_fast != INVALID_HANDLE_VALUE);
    int64_t fast_sz = 0;
    CHECK(GetFileSizeEx(fh_fast, &fast_sz) && static_cast<uint64_t>(fast_sz) == kFastSize);
    CHECK(stat_opens.load() == 1 && stat_reads.load() == 0);
    CloseHandle(fh_fast);
    set_httpfs_client(nullptr);
}

static void test_concurrent_handles_and_spin_cs() {
    const KernelHandleCounts baseline = live_kernel_handles();

    Pg6CriticalSection cs{};
    InitializeCriticalSectionWithSpinCount(&cs, 0x01000200u);  // high bits + spin count 512 (clamped to 256)
    CHECK((cs.spin_count & 0xFFFFFFu) == 512u);

    constexpr int kThreads = 8;
    constexpr int kIters = 250;
    uint64_t shared_counter = 0;
    std::atomic<int> failures{0};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            std::vector<Handle> local;
            local.reserve(16);
            for (int i = 0; i < kIters; ++i) {
                const Handle ev = CreateEventW(nullptr, true, false, nullptr);
                if (ev == kNullHandle || ev == INVALID_HANDLE_VALUE) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (!SetEvent(ev) || WaitForSingleObject(ev, 0) != WAIT_OBJECT_0 || !ResetEvent(ev)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
                local.push_back(ev);
                if (local.size() >= 16) {
                    for (Handle h : local) {
                        if (!CloseHandle(h)) {
                            failures.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    local.clear();
                }

                // Contend on the critical section with spin count (including recursive entry).
                EnterCriticalSection(&cs);
                EnterCriticalSection(&cs);
                ++shared_counter;
                LeaveCriticalSection(&cs);
                LeaveCriticalSection(&cs);
            }
            for (Handle h : local) {
                if (!CloseHandle(h)) {
                    failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    DeleteCriticalSection(&cs);

    CHECK(failures.load() == 0);
    CHECK(shared_counter == static_cast<uint64_t>(kThreads) * kIters);
    const KernelHandleCounts after = live_kernel_handles();
    CHECK(after.dispatcher == baseline.dispatcher);
    CHECK(after.file == baseline.file);
    CHECK(after.opaque == baseline.opaque);
}

static void test_concurrent_overlapped_httpfs_reads_and_paths() {
    using playgta6::os::HttpfsDirectBackend;
    using playgta6::os::HttpfsMailboxClient;

    // 1. normalize_path deep (>16 segments) stack->heap fallback and dot/dotdot collapsing.
    {
        bool is_ud = true;
        const std::string deep = normalize_path(
            "\\\\?\\G:\\a\\b\\c\\d\\e\\f\\g\\h\\i\\j\\k\\l\\m\\n\\o\\p\\q\\..\\r\\.\\s.rpf",
            &is_ud);
        CHECK(!is_ud);
        CHECK(deep == "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/r/s.rpf");

        const std::string ud = normalize_path("C:\\USERDATA\\saves\\..\\slot0\\hdr.bin", &is_ud);
        CHECK(is_ud);
        CHECK(ud == "/userdata/slot0/hdr.bin");
    }

    // 2. remove_opaque_object atomically checks tag before erasing.
    {
        auto payload = std::make_shared<int>(42);
        const Handle h = insert_opaque_object(0x1111u, payload);
        CHECK(h != kNullHandle);
        CHECK(remove_opaque_object(h, 0x2222u) == nullptr);  // wrong tag leaves entry intact
        CHECK(lookup_opaque_object(h, 0x1111u) == payload);
        CHECK(remove_opaque_object(h, 0x1111u) == payload);  // matching tag removes entry
        CHECK(lookup_opaque_object(h, 0x1111u) == nullptr);
    }

    // 3. Concurrent OVERLAPPED ReadFile calls on the SAME HTTPFS file handle overlap in parallel.
    constexpr size_t kFileSize = 64 * 1024;
    std::vector<uint8_t> data(kFileSize);
    for (size_t i = 0; i < kFileSize; ++i) {
        data[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;

    HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 64 * 1024;
    backend.open = [&](std::string_view rel) -> int32_t {
        return rel == "data/shared_archive.rpf" ? 9 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 9) {
            return -1;
        }
        {
            std::unique_lock<std::mutex> lock(barrier_mu);
            ++in_flight;
            ++arrived;
            if (in_flight > max_in_flight) {
                max_in_flight = in_flight;
            }
            barrier_cv.notify_all();
            barrier_cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return arrived >= 2; });
        }
        const size_t n = offset >= data.size() ? 0 : std::min<size_t>(len, data.size() - offset);
        if (n > 0) {
            std::memcpy(dst, data.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 9; };

    HttpfsMailboxClient client(std::move(backend));
    set_httpfs_client(&client);

    const Handle h = CreateFileW(u"G:\\data\\shared_archive.rpf", GENERIC_READ, FILE_SHARE_READ, nullptr,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL);
    CHECK(h != INVALID_HANDLE_VALUE);

    constexpr int kThreads = 4;
    constexpr uint32_t kChunk = 4096;
    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            struct Overlapped {
                uint64_t internal = 0;
                uint64_t internal_high = 0;
                uint32_t offset = 0;
                uint32_t offset_high = 0;
                uint64_t event = 0;
            };
            const uint32_t off = static_cast<uint32_t>(t) * kChunk;
            const Handle ev = CreateEventW(nullptr, true, false, nullptr);
            Overlapped ov{};
            ov.offset = off;
            ov.event = ev;
            std::vector<uint8_t> out(kChunk, 0);
            uint32_t got = 0;
            if (!ReadFile(h, out.data(), kChunk, &got, &ov) || got != kChunk ||
                ov.internal_high != kChunk || WaitForSingleObject(ev, 0) != WAIT_OBJECT_0 ||
                std::memcmp(out.data(), data.data() + off, kChunk) != 0) {
                failures.fetch_add(1, std::memory_order_relaxed);
            }
            CloseHandle(ev);
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    CHECK(failures.load() == 0);
    CHECK(max_in_flight >= 2);

    // Cached GetFileSizeEx fast path works cleanly on the shared handle.
    int64_t sz = 0;
    CHECK(GetFileSizeEx(h, &sz) && sz == static_cast<int64_t>(kFileSize));
    int64_t sz2 = 0;
    CHECK(GetFileSizeEx(h, &sz2) && sz2 == static_cast<int64_t>(kFileSize));

    CHECK(CloseHandle(h));
    set_httpfs_client(nullptr);
}

static void test_virtual_flags_access_masks_and_overlapped_iocp_bit() {
    // 1. VirtualAlloc / VirtualProtect extended Windows flags.
    const uint64_t va = VirtualAlloc(0, 8192, MEM_COMMIT | MEM_RESERVE | MEM_TOP_DOWN,
                                     PAGE_READWRITE | PAGE_WRITECOMBINE);
    CHECK(va != 0);
    uint32_t old_prot = 0;
    CHECK(VirtualProtect(va, 4096, PAGE_READWRITE | PAGE_GUARD, &old_prot));
    CHECK(VirtualProtect(va, 4096, PAGE_WRITECOPY, &old_prot));
    CHECK(VirtualProtect(va, 4096, PAGE_EXECUTE_WRITECOPY, &old_prot));
    CHECK(VirtualAlloc(va, 4096, MEM_RESET, PAGE_READWRITE) == va);
    CHECK(VirtualAlloc(va, 4096, MEM_RESET_UNDO, PAGE_READWRITE) == va);
    CHECK(VirtualAlloc(va, 4096, MEM_RESET | MEM_COMMIT, PAGE_READWRITE) == 0);
    CHECK(GetLastError() == ERROR_INVALID_PARAMETER);
    CHECK(VirtualFree(va, 0, MEM_RELEASE));

    // 2. Specific file access masks (FILE_READ_DATA / FILE_WRITE_DATA / GENERIC_ALL).
    clear_userdata_overlay();
    CHECK(pg6_win32_create_directory_w(u"T:\\userdata\\mask_dir", nullptr) == 1);
    // Reject file creation colliding with an existing directory.
    CHECK(CreateFileW(u"T:\\userdata\\mask_dir", GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, 0, kNullHandle) ==
          INVALID_HANDLE_VALUE);
    CHECK(GetLastError() == ERROR_ACCESS_DENIED);

    const Handle fh = CreateFileW(u"T:\\userdata\\mask_dir\\file.bin",
                                  FILE_READ_DATA | FILE_WRITE_DATA, 0, nullptr, CREATE_ALWAYS,
                                  FILE_FLAG_OVERLAPPED, kNullHandle);
    CHECK(fh != INVALID_HANDLE_VALUE);
    const uint8_t payload[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    struct Overlapped {
        uint64_t internal = 0;
        uint64_t internal_high = 0;
        uint32_t offset = 0;
        uint32_t offset_high = 0;
        uint64_t event = 0;
    };
    const Handle ev = CreateEventW(nullptr, true, false, nullptr);
    CHECK(ev != kNullHandle && (ev & 1ULL) == 0);  // kernel handles are 4-byte aligned
    Overlapped ov{};
    ov.offset = 4;
    ov.event = ev | 1ULL;  // low-bit IOCP suppression flag must still signal `ev`
    uint32_t written = 0;
    CHECK(WriteFile(fh, payload, 8, &written, &ov) && written == 8);
    CHECK(WaitForSingleObject(ev, 0) == WAIT_OBJECT_0);
    // FILE_FLAG_OVERLAPPED must preserve the sequential file pointer (still 0).
    int64_t pos = -1;
    CHECK(SetFilePointerEx(fh, 0, &pos, FILE_CURRENT) && pos == 0);
    CHECK(pg6_win32_flush_file_buffers(fh) == 1);

    uint8_t read_back[8]{};
    uint32_t got = 0;
    ResetEvent(ev);
    ov.offset = 4;
    ov.event = ev | 1ULL;
    CHECK(ReadFile(fh, read_back, 8, &got, &ov) && got == 8);
    CHECK(WaitForSingleObject(ev, 0) == WAIT_OBJECT_0);
    CHECK(std::memcmp(read_back, payload, 8) == 0);

    // Deleting an open /userdata file must not be resurrected by WriteFile.
    CHECK(pg6_win32_delete_file_w(u"T:\\userdata\\mask_dir\\file.bin") == 1);
    CHECK(!WriteFile(fh, payload, 4, &written, nullptr));
    CHECK(GetLastError() == ERROR_FILE_NOT_FOUND);

    CHECK(CloseHandle(ev));
    CHECK(CloseHandle(fh));

    // 3. OpenThread + GetThreadGroupAffinity reflects per-thread affinity mask.
    const Handle gate = CreateEventW(nullptr, true, false, nullptr);
    uint32_t tid = 0;
    const Handle th = CreateThread(
        nullptr, 0,
        [](void* p) -> uint32_t {
            WaitForSingleObject(static_cast<Handle>(reinterpret_cast<uintptr_t>(p)), 5000);
            return 0;
        },
        reinterpret_cast<void*>(static_cast<uintptr_t>(gate)), 0, &tid);
    CHECK(th != kNullHandle && tid != 0);
    const Handle opened = pg6_win32_open_thread(0x1FFFFF, 0, tid);
    CHECK(opened != kNullHandle && opened != kCurrentThreadPseudoHandle);
    Pg6GroupAffinity want{};
    want.mask = 0x1ULL;
    Pg6GroupAffinity prev{};
    CHECK(pg6_win32_set_thread_group_affinity(opened, &want, &prev) == 1);
    Pg6GroupAffinity got_aff{};
    CHECK(pg6_win32_get_thread_group_affinity(opened, &got_aff) == 1);
    CHECK(got_aff.mask == 0x1ULL);
    CHECK(SetEvent(gate));
    CHECK(WaitForSingleObject(opened, 5000) == WAIT_OBJECT_0);
    CHECK(CloseHandle(opened));
    CHECK(CloseHandle(th));
    CHECK(CloseHandle(gate));
}

static void test_perf_hotpaths_and_concurrency() {
    // 1. SWAR 8-byte ASCII + non-ASCII boundary matrix for MultiByteToWideChar & WideCharToMultiByte.
    for (size_t len = 1; len <= 35; ++len) {
        std::string ascii(len, '\0');
        std::u16string expected_w(len, u'\0');
        for (size_t i = 0; i < len; ++i) {
            const char ch = static_cast<char>('A' + (i % 26));
            ascii[i] = ch;
            expected_w[i] = static_cast<char16_t>(static_cast<uint8_t>(ch));
        }

        // Exact size query & conversion (explicit length and NUL-terminated).
        CHECK(mb2wc(CP_UTF8, 0, ascii, static_cast<int32_t>(len), nullptr, 0) == static_cast<int32_t>(len));
        CHECK(mb2wc(CP_UTF8, 0, ascii, -1, nullptr, 0) == static_cast<int32_t>(len + 1));
        std::u16string got_w;
        CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, ascii, static_cast<int32_t>(len), &got_w,
                    static_cast<int32_t>(len)) == static_cast<int32_t>(len));
        CHECK(got_w == expected_w);
        // 1-short buffer fails with ERROR_INSUFFICIENT_BUFFER.
        if (len > 1) {
            CHECK(mb2wc(CP_UTF8, 0, ascii, static_cast<int32_t>(len), &got_w,
                        static_cast<int32_t>(len - 1)) == 0);
            CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
        }

        // WideCharToMultiByte ASCII fast path + 1-short buffer failure.
        std::string got_s;
        CHECK(wc2mb(CP_UTF8, 0, expected_w, static_cast<int32_t>(len), nullptr, 0) ==
              static_cast<int32_t>(len));
        CHECK(wc2mb(CP_UTF8, WC_ERR_INVALID_CHARS, expected_w, static_cast<int32_t>(len), &got_s,
                    static_cast<int32_t>(len)) == static_cast<int32_t>(len));
        CHECK(got_s == ascii);
        if (len > 1) {
            CHECK(wc2mb(CP_UTF8, 0, expected_w, static_cast<int32_t>(len), &got_s,
                        static_cast<int32_t>(len - 1)) == 0);
            CHECK(GetLastError() == ERROR_INSUFFICIENT_BUFFER);
        }

        // Inject a non-ASCII UTF-8 sequence at every byte offset across the SWAR chunk boundaries.
        for (size_t pos = 0; pos < len; pos += (len > 17 ? 5 : 1)) {
            std::string mixed = ascii.substr(0, pos) + "\xC3\xA9" + ascii.substr(pos);
            std::u16string exp = expected_w.substr(0, pos) + u"\u00E9" + expected_w.substr(pos);
            CHECK(mb2wc(CP_UTF8, MB_ERR_INVALID_CHARS, mixed, static_cast<int32_t>(mixed.size()),
                        &got_w) == static_cast<int32_t>(exp.size()));
            CHECK(got_w == exp);
            CHECK(wc2mb(CP_UTF8, WC_ERR_INVALID_CHARS, exp, static_cast<int32_t>(exp.size()),
                        &got_s) == static_cast<int32_t>(mixed.size()));
            CHECK(got_s == mixed);
        }
    }

    // Strict CP_USASCII: invalid byte must return ERROR_NO_UNICODE_TRANSLATION even if dst is short.
    {
        char16_t tiny[1]{};
        CHECK(pg6_win32_multi_byte_to_wide_char(CP_USASCII, MB_ERR_INVALID_CHARS, "ab\xE9", 3,
                                                tiny, 1) == 0);
        CHECK(GetLastError() == ERROR_NO_UNICODE_TRANSLATION);
    }

    // 2. Concurrent Registry AtomicRwLock readers + writer stress.
    {
        registry_clear();
        const uint32_t v0 = 0xCAFEBABEu;
        registry_set_value("HKLM\\Software\\PerfTest\\Sub", u"StaticVal", REG_DWORD, &v0, 4);
        Pg6Handle hkey = 0;
        CHECK(pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"SOFTWARE\\PERFTEST\\SUB", &hkey) == 0);

        std::atomic<bool> stop{false};
        std::atomic<int> errors{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 6; ++t) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_acquire)) {
                    uint32_t type = 0;
                    uint32_t got = 0;
                    uint32_t sz = sizeof(got);
                    const uint32_t rc = pg6_win32_reg_query_value_ex_w(
                        hkey, u"staticval", nullptr, &type, reinterpret_cast<uint8_t*>(&got), &sz);
                    if (rc != 0 || type != REG_DWORD || sz != 4 || got != v0) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    Pg6Handle tmp = 0;
                    if (pg6_win32_reg_open_key_w(HKEY_LOCAL_MACHINE, u"Software\\PerfTest\\Sub", &tmp) == 0) {
                        pg6_win32_reg_close_key(tmp);
                    } else {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (uint32_t i = 0; i < 60; ++i) {
            const std::u16string vname = u"Dyn" + std::u16string(1, static_cast<char16_t>(u'A' + (i % 26)));
            registry_set_value("HKLM\\Software\\PerfTest\\Sub", vname.c_str(), REG_DWORD, &i, 4);
        }
        stop.store(true, std::memory_order_release);
        for (auto& r : readers) {
            r.join();
        }
        CHECK(errors.load() == 0);
        CHECK(pg6_win32_reg_close_key(hkey) == 0);
        registry_clear();
    }

    // 3. Concurrent GameFileStatCache (AtomicRwLock) reader + invalidation stress.
    {
        using playgta6::os::HttpfsMailbox;
        using playgta6::os::HttpfsMailboxClient;
        using playgta6::os::HttpfsOp;
        using playgta6::os::HttpfsStatus;

        auto mb = std::make_unique<HttpfsMailbox>();
        HttpfsMailboxClient::init_mailbox(*mb);
        constexpr uint64_t kSz = 987654321ull;
        HttpfsMailboxClient client(mb.get(), [&](HttpfsMailbox& m) {
            if (m.op == static_cast<uint32_t>(HttpfsOp::Stat)) {
                const std::string p(reinterpret_cast<const char*>(m.payload),
                                    static_cast<size_t>(m.length));
                if (p == "data/concurrent.rpf") {
                    HttpfsMailboxClient::complete_response(m, static_cast<int64_t>(kSz));
                } else {
                    HttpfsMailboxClient::complete_response(m, -2, HttpfsStatus::Error);
                }
            } else {
                HttpfsMailboxClient::complete_response(m, -38, HttpfsStatus::Error);
            }
        });
        set_httpfs_client(&client);

        std::atomic<int> errors{0};
        std::vector<std::thread> readers;
        for (int t = 0; t < 6; ++t) {
            readers.emplace_back([&]() {
                for (int i = 0; i < 150; ++i) {
                    Pg6Win32FileAttributeData ad{};
                    if (pg6_win32_get_file_attributes_ex_w(u"G:\\data\\concurrent.rpf", 0, &ad) != 1 ||
                        ((static_cast<uint64_t>(ad.file_size_high) << 32) | ad.file_size_low) != kSz) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (pg6_win32_get_file_attributes_w(u"G:\\data\\nope_conc.rpf") != kInvalidAttrs) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& r : readers) {
            r.join();
        }
        CHECK(errors.load() == 0);
        set_httpfs_client(nullptr);
    }

    // 4. CoCreateInstance repeat dedupe (GuidKey) + PeekMessageA lock-free empty fast path.
    {
        Pg6Guid clsid{0xAABBCCDD, 0x1122, 0x3344, {9, 8, 7, 6, 5, 4, 3, 2}};
        std::atomic<int> errors{0};
        std::vector<std::thread> threads;
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < 50; ++i) {
                    void* out = reinterpret_cast<void*>(0x1);
                    if (pg6_win32_co_create_instance(&clsid, nullptr, 1, &clsid, &out) != REGDB_E_CLASSNOTREG ||
                        out != nullptr) {
                        errors.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        CHECK(errors.load() == 0);

        reset_window_state();
        Pg6Msg msg{};
        CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, PM_REMOVE) == 0);
        CHECK(post_window_message(0, 0x0401, 11, 22));
        CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, 0) == 1 && msg.message == 0x0401 && msg.wparam == 11);
        CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, PM_REMOVE) == 1 && msg.lparam == 22);
        CHECK(pg6_win32_peek_message_a(&msg, 0, 0, 0, PM_REMOVE) == 0);
        reset_window_state();
    }
}

int main() {
    test_stall_compensation();
    test_gpu_wait_clock_freeze();
    test_guest_timeouts_in_guest_time();
    test_httpfs_size_cache();
    test_httpfs_stat_cache_and_invalidation();
    test_concurrent_handles_and_spin_cs();
    test_concurrent_overlapped_httpfs_reads_and_paths();
    test_virtual_flags_access_masks_and_overlapped_iocp_bit();
    test_httpfs_sparse_64bit_and_retry();
    test_directories_and_attributes();
    test_find_files();
    test_file_times_and_handles();
    test_move_and_disk_space();
    test_time();
    test_string_conversion();
    test_string_compare_and_locale();
    test_process_and_threads();
    test_sysinfo();
    test_debug_and_lifecycle();
    test_com();
    test_registry();
    test_bcrypt();
    test_windows();
    test_perf_hotpaths_and_concurrency();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_win32_compat failed with %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("All playgta6_win32_compat_tests passed.\n");
    return 0;
}
