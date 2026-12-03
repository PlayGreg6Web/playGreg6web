// Host tests for the XCRDAPI.dll / GameInput.dll / xg_xs.dll guest interfaces (O23).
//
// Every interface call goes through a hand-written "lifted" caller (sub_vcall) that sets up the
// Win64 argument registers / stack slots and dispatches `call [rax + 8*slot]` through
// __playgta6_indirect_call, exactly like recompiled guest code. The zlib streams below were
// produced from the synthetic generators in this file (pattern_data / skewed_data).

#include <algorithm>
#include <cmath>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(PLAYGTA6_HAVE_OPUS)
#include <opus.h>
#endif

#include "abi/playgta6_abi.h"
#include "bcpack_synthetic.h"
#include "gpu/d3d12_guest_objects.h"
#include "gpu/gfx10_detile.h"
#include "guest/browser_parity_limit.h"
#include "guest/com_bridge.h"
#include "guest/guest_callbacks.h"
#include "guest/guest_runtime.h"
#include "os/audio_downmix.h"
#include "os/bcpack.h"
#include "os/httpfs_mailbox.h"
#include "os/guest_window.h"
#include "os/runtime_thread_counter.h"
#include "os/vmem.h"
#include "os/xapu_opus.h"
#include "os/win32_compat.h"
#include "os/win32_kernel.h"
#include "os/win32_loader.h"
#include "os/xbox_scarlett.h"
#include "os/xbox_scarlett_guest.h"

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_xbox_scarlett_guest.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6;
using namespace playgta6::guest;
namespace com = playgta6::guest::com;
namespace cbk = playgta6::guest::callbacks;
namespace ga = playgta6::os::scarlett::guest_api;
namespace win32 = playgta6::os::win32;
using com::Guid;
using com::HResult;
using playgta6::os::VirtualMemoryArena;

// ---------------------------------------------------------------------------
// Synthetic data and zlib vectors
// ---------------------------------------------------------------------------

std::vector<uint8_t> pattern_data(size_t n) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint8_t>('a' + ((i * 31 + (i >> 3)) % 23));
    }
    return out;
}

std::vector<uint8_t> skewed_data(size_t n) {
    std::vector<uint8_t> out(n);
    uint64_t x = 12345;
    for (size_t i = 0; i < n; ++i) {
        x = (x * 1103515245u + 12345u) & 0x7fffffffu;
        const uint8_t b = static_cast<uint8_t>((x >> 16) & 0xFF);
        out[i] = (x & 7) == 0 ? b : static_cast<uint8_t>(b & 0x0F);
    }
    return out;
}

// zlib level 6 (dynamic Huffman) of pattern_data(4096)
const uint8_t kZlibDynamic[] = {
    0x78, 0x9c, 0xed, 0xce, 0x41, 0x02, 0x80, 0x10, 0x00, 0x45, 0xc1, 0xb3, 0xa2, 0x54, 0x84, 0x10,
    0x5d, 0xbf, 0x45, 0xef, 0x00, 0x1d, 0xe0, 0x6f, 0x67, 0x35, 0xe6, 0xa8, 0x36, 0x34, 0x17, 0xef,
    0x35, 0x0d, 0x9f, 0xe7, 0x76, 0x99, 0x0f, 0x4e, 0x60, 0x07, 0x16, 0xe0, 0x01, 0x3a, 0x50, 0x80,
    0x08, 0x6c, 0x80, 0x03, 0x26, 0xd0, 0x80, 0x0c, 0x04, 0xc0, 0x03, 0x16, 0x18, 0x40, 0x05, 0x12,
    0x40, 0xb3, 0xd3, 0x2c, 0x46, 0x6f, 0xbd, 0xf5, 0xd6, 0x5b, 0x6f, 0xbd, 0xf5, 0xd6, 0x5b, 0x6f,
    0xbd, 0xf5, 0xd6, 0x5b, 0x6f, 0xbd, 0xf5, 0xfe, 0xfd, 0x7e, 0x01, 0xea, 0xb8, 0xc0, 0x3b,
};
// zlib with fixed Huffman codes (Z_FIXED) of pattern_data(4096)
const uint8_t kZlibFixed[] = {
    0x78, 0x01, 0x4b, 0xcc, 0x2c, 0x4c, 0xca, 0x2a, 0x4a, 0xce, 0x2e, 0x49, 0xcd, 0x2d, 0x4d, 0xcb,
    0x2b, 0x4b, 0x2f, 0x48, 0x84, 0x08, 0xe4, 0x40, 0x05, 0x32, 0xa0, 0x02, 0x29, 0x50, 0x81, 0x72,
    0xa8, 0x40, 0x31, 0x54, 0x20, 0x1f, 0x2a, 0x90, 0x0d, 0x15, 0x48, 0x87, 0x0a, 0x24, 0x43, 0x05,
    0xca, 0xa0, 0x02, 0x45, 0x50, 0x81, 0x3c, 0xa8, 0x40, 0x16, 0x54, 0x20, 0x0d, 0x2a, 0x90, 0x04,
    0x15, 0x28, 0x85, 0x0a, 0x14, 0x42, 0x05, 0x72, 0xa1, 0x02, 0x50, 0x67, 0x16, 0x43, 0x9d, 0x99,
    0x9f, 0x38, 0xea, 0xee, 0x51, 0x77, 0x8f, 0xba, 0x7b, 0xd4, 0xdd, 0xa3, 0xee, 0x1e, 0x75, 0xf7,
    0xa8, 0xbb, 0x47, 0xdd, 0x3d, 0xea, 0xee, 0x51, 0x77, 0x8f, 0xba, 0x7b, 0xd4, 0xdd, 0xa3, 0xee,
    0x1e, 0x75, 0xf7, 0xa8, 0xbb, 0x89, 0x76, 0x37, 0x00, 0xea, 0xb8, 0xc0, 0x3b,
};
// zlib level 0 (stored block) of pattern_data(300)
const uint8_t kZlibStored[] = {
    0x78, 0x01, 0x01, 0x2c, 0x01, 0xd3, 0xfe, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x72, 0x63, 0x6b, 0x74,
    0x65, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x67, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x72, 0x63, 0x6c,
    0x74, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x68, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x72, 0x64,
    0x6c, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x77, 0x68, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x73,
    0x64, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6f, 0x77, 0x68, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6b,
    0x73, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x67, 0x6f, 0x77, 0x68, 0x70, 0x61, 0x69, 0x71, 0x63,
    0x6b, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x76, 0x67, 0x6f, 0x77, 0x68, 0x70, 0x61, 0x69, 0x72,
    0x63, 0x6b, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6e, 0x76, 0x67, 0x6f, 0x77, 0x68, 0x70, 0x61, 0x6a,
    0x72, 0x63, 0x6b, 0x73, 0x64, 0x6c, 0x74, 0x66, 0x6e, 0x76, 0x67, 0x6f, 0x77, 0x68, 0x70, 0x62,
    0x6a, 0x72, 0x63, 0x6b, 0x73, 0x64, 0x6c, 0x75, 0x66, 0x6e, 0x76, 0x67, 0x6f, 0x77, 0x68, 0x71,
    0x62, 0x6a, 0x72, 0x63, 0x6b, 0x73, 0x64, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x67, 0x6f, 0x77, 0x69,
    0x71, 0x62, 0x6a, 0x72, 0x63, 0x6b, 0x73, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x67, 0x6f, 0x61,
    0x69, 0x71, 0x62, 0x6a, 0x72, 0x63, 0x6b, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x67, 0x70,
    0x61, 0x69, 0x71, 0x62, 0x6a, 0x72, 0x63, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x76, 0x68,
    0x70, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x72, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6e, 0x77,
    0x68, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6a, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x66, 0x6f,
    0x77, 0x68, 0x70, 0x61, 0x69, 0x71, 0x62, 0x6b, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x75, 0x67,
    0x6f, 0x77, 0x68, 0x70, 0x61, 0x69, 0x71, 0x63, 0x6b, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6d, 0x76,
    0x67, 0x6f, 0x77, 0x68, 0x70, 0x61, 0x69, 0x72, 0x63, 0x6b, 0x73, 0x64, 0x6c, 0x74, 0x65, 0x6e,
    0x76, 0x67, 0x6f, 0x4b, 0x9c, 0x7e, 0x71,
};
// raw DEFLATE (no zlib header) of pattern_data(4096)
const uint8_t kRawDeflate[] = {
    0xed, 0xce, 0x41, 0x02, 0x80, 0x10, 0x00, 0x45, 0xc1, 0xb3, 0xa2, 0x54, 0x84, 0x10, 0x5d, 0xbf,
    0x45, 0xef, 0x00, 0x1d, 0xe0, 0x6f, 0x67, 0x35, 0xe6, 0xa8, 0x36, 0x34, 0x17, 0xef, 0x35, 0x0d,
    0x9f, 0xe7, 0x76, 0x99, 0x0f, 0x4e, 0x60, 0x07, 0x16, 0xe0, 0x01, 0x3a, 0x50, 0x80, 0x08, 0x6c,
    0x80, 0x03, 0x26, 0xd0, 0x80, 0x0c, 0x04, 0xc0, 0x03, 0x16, 0x18, 0x40, 0x05, 0x12, 0x40, 0xb3,
    0xd3, 0x2c, 0x46, 0x6f, 0xbd, 0xf5, 0xd6, 0x5b, 0x6f, 0xbd, 0xf5, 0xd6, 0x5b, 0x6f, 0xbd, 0xf5,
    0xd6, 0x5b, 0x6f, 0xbd, 0xf5, 0xfe, 0xfd, 0x7e, 0x01,
};
// zlib level 9 of skewed_data(2000): a skewed byte distribution, so some codes exceed 9 bits
const uint8_t kZlibSkewed[] = {
    0x78, 0xda, 0x15, 0x95, 0x5b, 0xe8, 0xa0, 0x65, 0x11, 0xc6, 0x67, 0xde, 0xc3, 0xcc, 0x3b, 0xf3,
    0xce, 0x01, 0x93, 0x6a, 0x6f, 0x16, 0xda, 0xba, 0x5a, 0x92, 0x82, 0xa0, 0x0d, 0xea, 0x2e, 0xb7,
    0x88, 0x0e, 0xa0, 0x04, 0x51, 0x50, 0x18, 0x05, 0x95, 0x0b, 0x41, 0xdd, 0x08, 0x42, 0x68, 0xd6,
    0x45, 0xec, 0x1a, 0x14, 0x41, 0x05, 0x4a, 0xa1, 0xbb, 0x14, 0x2e, 0xb4, 0x99, 0x54, 0xae, 0x6c,
    0xa5, 0xe0, 0x66, 0x50, 0x5a, 0xa0, 0xb0, 0x1d, 0x24, 0xd7, 0xbd, 0xa8, 0x28, 0x24, 0xe9, 0xbc,
    0x9d, 0xc8, 0xe6, 0x7f, 0xf9, 0xc1, 0xf7, 0x7d, 0xef, 0x3b, 0xcf, 0xf3, 0x7b, 0x9e, 0xb1, 0x31,
    0x35, 0xfd, 0xb0, 0xea, 0xb4, 0x1d, 0x79, 0x2d, 0x88, 0x39, 0xa4, 0xdc, 0x0f, 0x3e, 0x6c, 0x78,
    0x7b, 0x25, 0xad, 0xae, 0x2d, 0xf3, 0x9b, 0xbc, 0x04, 0x43, 0xe0, 0xf1, 0x35, 0xa7, 0x89, 0xe0,
    0x0b, 0x44, 0x2d, 0xd2, 0xe4, 0xb5, 0xbe, 0xc7, 0x52, 0xb1, 0xe3, 0xbd, 0x05, 0x65, 0xd7, 0x8f,
    0xd6, 0x47, 0xf5, 0x5e, 0x5e, 0x21, 0x36, 0x1b, 0xdc, 0x8e, 0xb9, 0x81, 0xe8, 0x90, 0x7f, 0x10,
    0xec, 0x4e, 0xa3, 0xbd, 0x68, 0xfa, 0xee, 0x3c, 0xf5, 0x84, 0x2e, 0x8d, 0xfa, 0xf4, 0xcd, 0xd1,
    0xa3, 0xeb, 0x82, 0x67, 0xd6, 0x5e, 0xa9, 0xa3, 0x3d, 0x65, 0x8b, 0xb7, 0xb1, 0x7e, 0x67, 0xb5,
    0xb9, 0xb7, 0xc3, 0x27, 0x78, 0x51, 0x36, 0x5f, 0xd7, 0xa0, 0x44, 0x9f, 0xbb, 0x3d, 0xc6, 0xa1,
    0x38, 0x68, 0xfd, 0x42, 0x6c, 0xec, 0x90, 0xf9, 0xe7, 0x36, 0x70, 0xa8, 0xe9, 0xd9, 0x35, 0x26,
    0x7b, 0x5b, 0x2d, 0xe7, 0x36, 0x51, 0x7b, 0x6e, 0x46, 0x2e, 0x05, 0xfb, 0x3e, 0x05, 0x6f, 0xdd,
    0xfe, 0x30, 0xf7, 0xde, 0x2c, 0xf3, 0xb4, 0x71, 0x9f, 0x6d, 0x3b, 0x4f, 0xc8, 0x25, 0x9a, 0x57,
    0xf5, 0x60, 0x8a, 0xa1, 0x1f, 0x99, 0xd1, 0x7d, 0x99, 0xff, 0x80, 0xb7, 0xd4, 0xb5, 0xfb, 0xf1,
    0x54, 0x1b, 0x08, 0xf4, 0xd0, 0x32, 0x4c, 0x8c, 0xf5, 0xb0, 0x84, 0xc2, 0x06, 0x3d, 0x41, 0x42,
    0x90, 0x93, 0x2f, 0xd4, 0x9c, 0x7d, 0xcb, 0x7a, 0x29, 0x01, 0xed, 0x85, 0xf0, 0x2b, 0x97, 0xd6,
    0xf6, 0x88, 0x47, 0x9b, 0x62, 0x1b, 0x01, 0x9f, 0x1c, 0xac, 0x09, 0xe6, 0xaf, 0x8a, 0x36, 0x65,
    0xd1, 0x7a, 0x92, 0xa5, 0x1b, 0x46, 0x7f, 0xa6, 0x8d, 0xd6, 0x4a, 0x98, 0xfb, 0xeb, 0xff, 0x41,
    0x3d, 0xae, 0xa5, 0xcd, 0xc0, 0x63, 0x3f, 0x8c, 0x73, 0xd0, 0x5c, 0xf1, 0x14, 0x60, 0x63, 0xcc,
    0x7e, 0x53, 0xb9, 0xb2, 0x4a, 0xe3, 0x67, 0x57, 0xeb, 0x92, 0x2d, 0xcf, 0xe3, 0x0c, 0x4e, 0x91,
    0x0b, 0x7d, 0x95, 0xdc, 0xcb, 0xef, 0x73, 0x70, 0x5a, 0xbb, 0x9d, 0xd5, 0x44, 0x23, 0xb5, 0x4b,
    0x80, 0xbc, 0x58, 0xf6, 0xb9, 0x8e, 0xde, 0x7d, 0xda, 0xbd, 0x38, 0x0c, 0x86, 0xcd, 0x53, 0x53,
    0x15, 0x67, 0xdf, 0xaf, 0xa6, 0xba, 0xd8, 0x04, 0xbf, 0xc8, 0x65, 0xd7, 0x84, 0xf5, 0x41, 0x66,
    0x88, 0x06, 0xfd, 0x2e, 0xdc, 0x94, 0x83, 0xfa, 0xe5, 0x9d, 0xae, 0x48, 0x74, 0xad, 0x68, 0x23,
    0x01, 0x9d, 0xd2, 0xa1, 0x26, 0x98, 0x7f, 0xa2, 0x6d, 0x25, 0x90, 0xfd, 0x9b, 0x4b, 0xce, 0x3e,
    0xf2, 0x41, 0xd0, 0x06, 0xcd, 0xe5, 0xde, 0xc8, 0x31, 0x06, 0xf6, 0xaf, 0x1b, 0x0e, 0xe9, 0x04,
    0x77, 0x37, 0xef, 0xda, 0x31, 0x2f, 0xf6, 0x0d, 0x49, 0x19, 0xef, 0xf0, 0x3e, 0x9d, 0x63, 0x3c,
    0xb9, 0x27, 0x8f, 0x36, 0xc6, 0x2f, 0x47, 0x2c, 0x94, 0x91, 0xef, 0xdc, 0x6b, 0x5a, 0x24, 0x1c,
    0x49, 0x56, 0xf5, 0x84, 0xcf, 0xee, 0xb4, 0x12, 0xb6, 0xfd, 0xe4, 0xc0, 0x36, 0x5b, 0x74, 0x1b,
    0x92, 0x24, 0x8e, 0x75, 0xac, 0xf0, 0x6b, 0xae, 0xf0, 0xc7, 0xc1, 0x1b, 0xb8, 0xe3, 0x49, 0xf7,
    0x92, 0xb1, 0xd9, 0x7b, 0x77, 0x74, 0x10, 0xf2, 0xaf, 0x39, 0x36, 0x0f, 0xd9, 0x1e, 0x54, 0xbc,
    0x4d, 0xbd, 0x6e, 0x6c, 0x22, 0xb7, 0x22, 0x48, 0x36, 0xb9, 0xf3, 0xa7, 0x17, 0xcd, 0xa9, 0x5d,
    0x06, 0x34, 0x2d, 0x63, 0xc7, 0x13, 0xe8, 0xe6, 0xdb, 0xd6, 0xe7, 0x22, 0x8a, 0x74, 0xcc, 0xe7,
    0x6a, 0x2e, 0x60, 0x1c, 0x7f, 0x18, 0x53, 0xd2, 0xfa, 0xba, 0x23, 0x76, 0xef, 0x64, 0xf6, 0x62,
    0x9e, 0x07, 0x0a, 0xf9, 0x5f, 0x73, 0x65, 0xe9, 0x8d, 0x97, 0xa0, 0x0e, 0x6d, 0xe0, 0x1f, 0x40,
    0x47, 0x58, 0x1d, 0xcf, 0x11, 0xe9, 0x06, 0x5c, 0xdf, 0xae, 0xb9, 0x70, 0x4d, 0xbd, 0x12, 0x11,
    0x5d, 0x78, 0x9f, 0x2c, 0xb9, 0x83, 0xd5, 0x3e, 0x56, 0xf9, 0x59, 0x75, 0xe0, 0x9b, 0x5a, 0x1d,
    0xb6, 0x8d, 0x8e, 0x8c, 0x3e, 0x8c, 0xa3, 0x50, 0xce, 0xd5, 0x8d, 0xf9, 0x16, 0xe0, 0x72, 0x83,
    0xe6, 0x23, 0xa5, 0x5b, 0x03, 0x8a, 0x07, 0x2c, 0xbd, 0xf4, 0x9a, 0x9d, 0x1c, 0x38, 0x87, 0xfe,
    0xdc, 0xc9, 0x7a, 0x0c, 0x79, 0x3d, 0xa6, 0x32, 0x6c, 0xb9, 0xcf, 0x04, 0x0a, 0x1c, 0xf8, 0xcc,
    0x44, 0x18, 0x8b, 0xed, 0x6c, 0x82, 0x20, 0xa5, 0xfc, 0x54, 0xbc, 0x03, 0x0e, 0x38, 0xec, 0x42,
    0x58, 0x40, 0x7d, 0xab, 0x9e, 0x20, 0xeb, 0x52, 0x61, 0x73, 0x0a, 0xe4, 0x17, 0xf6, 0x90, 0x59,
    0x39, 0x3a, 0xca, 0x3c, 0x11, 0x97, 0x7e, 0x71, 0xf5, 0x5d, 0x38, 0x94, 0x09, 0xfd, 0xc0, 0xf9,
    0xfe, 0x55, 0xd4, 0x11, 0x12, 0xf0, 0x9b, 0xbe, 0x57, 0xc5, 0x5f, 0x6e, 0xf0, 0x3e, 0x98, 0x23,
    0x2e, 0xb6, 0xbd, 0xa2, 0xe3, 0xb6, 0xd2, 0xb1, 0xd5, 0x59, 0x1f, 0xe2, 0x98, 0x73, 0x0e, 0xb9,
    0xba, 0x98, 0xfb, 0xca, 0xb8, 0x91, 0xa3, 0x52, 0x8e, 0xed, 0x2f, 0x73, 0x91, 0xae, 0xe9, 0x3f,
    0x32, 0x1e, 0x5a, 0xd2, 0x9d, 0x6e, 0x2c, 0xe5, 0xf7, 0xfc, 0x71, 0x41, 0xe2, 0x4e, 0x71, 0xf3,
    0xc8, 0x88, 0x9a, 0xf3, 0xb0, 0x46, 0x40, 0xf9, 0x7e, 0xa2, 0xc2, 0x01, 0x36, 0xed, 0x38, 0xd6,
    0xd4, 0x43, 0xf8, 0xe4, 0xe4, 0x4d, 0x20, 0xeb, 0x53, 0x6b, 0x2b, 0x14, 0x27, 0x1f, 0x6e, 0x06,
    0x2d, 0x4c, 0x9f, 0xa6, 0xae, 0x83, 0x61, 0xde, 0x8c, 0xd4, 0x25, 0x56, 0x26, 0xd4, 0x78, 0xae,
    0xfa, 0x80, 0x14, 0xcd, 0x2c, 0x7c, 0x26, 0x73, 0x67, 0x4c, 0x7c, 0x39, 0x12, 0x66, 0x2a, 0x3e,
    0x2d, 0xd5, 0x23, 0x2d, 0xf4, 0xa6, 0xc4, 0x45, 0xc5, 0xfd, 0x83, 0xb3, 0x70, 0xaa, 0xfc, 0x3c,
    0xb1, 0x43, 0x9b, 0x30, 0xff, 0x67, 0xb3, 0x6f, 0x18, 0xfb, 0x94, 0xd1, 0x64, 0x15, 0xb8, 0x0e,
    0x46, 0x05, 0x9f, 0xdb, 0x6d, 0x95, 0xc9, 0x45, 0xbc, 0xee, 0x74, 0xaf, 0xe6, 0xea, 0xf4, 0x56,
    0xe6, 0xb6, 0x86, 0xd9, 0xe1, 0x15, 0x63, 0x68, 0xa7, 0x1b, 0xa1, 0x2e, 0x62, 0xdd, 0x4e, 0x0b,
    0x16, 0xd7, 0xbd, 0x9d, 0x57, 0x5f, 0x38, 0x89, 0xef, 0x99, 0x2d, 0x09, 0x7d, 0xbd, 0x6f, 0x73,
    0x55, 0x0d, 0xda, 0xbb, 0xa7, 0x51, 0x81, 0xcb, 0xbf, 0xdf, 0x11, 0xd2, 0x53, 0x7f, 0x96, 0x6b,
    0x65, 0xdf, 0x79, 0x01, 0xd3, 0xb1, 0xd0, 0x7d, 0x6c, 0x8f, 0x0a, 0x12, 0xc5, 0xdf, 0xc7, 0x70,
    0x61, 0xb0, 0x47, 0x42, 0x4a, 0x30, 0x1e, 0xb7, 0xeb, 0xf2, 0x2a, 0x8e, 0x00, 0xec, 0x65, 0xb7,
    0xe6, 0x3f, 0x77, 0xfd, 0x46, 0x80, 0x4e, 0xa9, 0x4d, 0x30, 0x89, 0x1f, 0x86, 0x08, 0x09, 0xe2,
    0x11, 0xc8, 0x22, 0x3f, 0x91, 0xc5, 0xca, 0x61, 0x8a, 0xb7, 0x6c, 0x51, 0x69, 0x4c, 0x67, 0x86,
    0x6a, 0xd5, 0x6e, 0xbc, 0x11, 0x9b, 0x52, 0xba, 0xbd, 0x81, 0x72, 0x17, 0x1e, 0x79, 0x8d, 0x2c,
    0x5b, 0x73, 0xf7, 0xd7, 0x50, 0x15, 0x50, 0xef, 0x79, 0xab, 0x0e, 0x44, 0x33, 0xf9, 0xc6, 0xae,
    0x8b, 0x76, 0xcd, 0xff, 0xee, 0x2a, 0x9a, 0xa2, 0xf1, 0xd4, 0xf6, 0x55, 0xcd, 0x67, 0xcf, 0x8e,
    0x5d, 0x59, 0x1f, 0xf9, 0xf1, 0x58, 0x36, 0x9d, 0xe8, 0x15, 0xbb, 0xdc, 0x73, 0xf4, 0x8b, 0x9a,
    0x25, 0x27, 0xda, 0x9d, 0x8c, 0x51, 0xa3, 0xd1, 0x99, 0x95, 0xb4, 0x5d, 0xfd, 0xee, 0x6c, 0x9b,
    0xfa, 0xd4, 0xbf, 0x39, 0x0a, 0xba, 0xf2, 0x97, 0x76, 0xf5, 0x70, 0x47, 0x7e, 0x0f, 0xb6, 0x2c,
    0x6a, 0xf6, 0xed, 0xa8, 0x07, 0x3f, 0xf2, 0x63, 0x5a, 0x7d, 0x9e, 0x4e, 0x87, 0x2a, 0x87, 0x55,
    0x44, 0x7a, 0xae, 0x5e, 0x8f, 0xa4, 0xf5, 0x5b, 0xb6, 0x9d, 0xbb, 0xf9, 0x3d, 0x9b, 0x76, 0x6b,
    0x03, 0x8e, 0x96, 0x07, 0xd5, 0xdb, 0xf4, 0x5d, 0xb0, 0x4a, 0x10, 0xf8, 0xef, 0x36, 0xd8, 0x2a,
    0x4f, 0xde, 0x5e, 0xe5, 0x06, 0x30, 0xe3, 0x8a, 0xcf, 0xda, 0x1a, 0xd0, 0x4f, 0xce, 0x51, 0x0e,
    0x43, 0xbb, 0xab, 0xe7, 0xa8, 0x45, 0x40, 0x37, 0x8c, 0x5d, 0xad, 0xa8, 0xfc, 0xae, 0x21, 0xa4,
    0xcc, 0x7a, 0x7d, 0xed, 0x93, 0xe9, 0x19, 0x87, 0x6a, 0x8b, 0xec, 0xd9, 0x4a, 0x3f, 0xca, 0xac,
    0xc5, 0x73, 0xa6, 0x4e, 0x6f, 0x1d, 0xda, 0xbf, 0xa8, 0xea, 0xae, 0x14, 0xbd, 0xb5, 0x69, 0x6d,
    0x1f, 0x1b, 0x8f, 0x1e, 0xb4, 0xe1, 0x08, 0xbb, 0xcc, 0xd3, 0xab, 0x23, 0xc6, 0x45, 0x18, 0x2d,
    0x9a, 0xd9, 0x25, 0xe1, 0x56, 0x18, 0xc0, 0xfb, 0x6b, 0xc9, 0xb8, 0x1a, 0xbf, 0x0c, 0x6d, 0xd4,
    0xca, 0xe3, 0xef, 0xd5, 0xf2, 0xc0, 0x26, 0x71, 0xfd, 0x8c, 0x2a, 0xf0, 0x25, 0xe7, 0xf7, 0xb2,
    0xc0, 0x88, 0x3b, 0x5c, 0x62, 0x16, 0x23, 0x57, 0x1b, 0xda, 0xcc, 0xb9, 0x7e, 0x1d, 0xb5, 0x88,
    0xba, 0xf2, 0x65, 0xe8, 0x05, 0xe0, 0x96, 0x43, 0x38, 0xdb, 0xa0, 0xc4, 0xcf, 0xeb, 0x41, 0x6f,
    0x0a, 0x3e, 0x64, 0x5b, 0x49, 0xa4, 0x3d, 0xbf, 0x72, 0x2a, 0xed, 0xfc, 0x1f, 0x93, 0x78, 0xad,
    0x88, 0xaf, 0xc0, 0x41, 0xbf, 0x1a, 0x3e, 0x5f, 0xe5, 0x6f, 0xea, 0xe3, 0x05, 0xed, 0xab, 0x4a,
    0x61, 0xbd, 0x6d, 0x1e, 0x8c, 0xe7, 0xed, 0x75, 0x5e, 0x78, 0x57, 0x71, 0x7d, 0x99, 0x51, 0x21,
    0xb3, 0x1d, 0x85, 0x0a, 0x49, 0x9b, 0xf6, 0x92, 0x61, 0x55, 0x2e, 0x31, 0x6e, 0x51, 0x9f, 0x09,
    0x21, 0x8f, 0x8f, 0xff, 0x03, 0x3c, 0xe1, 0xbb, 0xb3,
};
// zlib level 1 of pattern_data(65536): one 64 KiB page
const uint8_t kZlibPage64k[] = {
    0x78, 0x01, 0xed, 0xdd, 0x5b, 0x52, 0xc3, 0x40, 0x10, 0x43, 0xd1, 0xb5, 0x26, 0x40, 0x42, 0xc2,
    0xc3, 0x21, 0x2f, 0xb6, 0x8f, 0x65, 0xf5, 0x22, 0xf8, 0x38, 0xbf, 0x53, 0x54, 0xc5, 0x45, 0xd9,
    0xd3, 0xa3, 0x2b, 0x75, 0xcf, 0xee, 0xf4, 0xb3, 0x3f, 0x5f, 0x5f, 0x3e, 0xee, 0x6f, 0x5f, 0x8f,
    0xc3, 0xf7, 0xf3, 0x78, 0xd9, 0x75, 0xe1, 0x73, 0x16, 0xde, 0x67, 0xe1, 0x75, 0x16, 0x7e, 0x67,
    0xe1, 0x36, 0x0b, 0xcb, 0x2c, 0x7c, 0xcc, 0xc2, 0x71, 0x16, 0x5e, 0x66, 0xe1, 0x39, 0x0b, 0xeb,
    0x4f, 0x6c, 0x7f, 0xb1, 0xfe, 0xc4, 0xf6, 0x17, 0xf9, 0xcd, 0x2c, 0xe4, 0x37, 0xb3, 0xb0, 0x3d,
    0xc4, 0xba, 0xb0, 0x3d, 0xc4, 0xba, 0xd0, 0xa7, 0xba, 0xbd, 0xf6, 0xa9, 0x96, 0xdf, 0x79, 0xcc,
    0xdb, 0x3c, 0xe6, 0x32, 0x8f, 0xe9, 0xb9, 0xfd, 0xbf, 0xb7, 0x37, 0xc9, 0x7b, 0xd2, 0x0f, 0x75,
    0x3e, 0xc3, 0xc3, 0xbc, 0x16, 0x7b, 0xdf, 0x65, 0x37, 0x18, 0xfb, 0x49, 0x37, 0x74, 0xfb, 0xb7,
    0xba, 0xa3, 0xce, 0x9f, 0x7e, 0x9c, 0x4f, 0x7a, 0xf2, 0x72, 0xae, 0xea, 0xc1, 0x56, 0xbd, 0xec,
    0x81, 0xdc, 0xf9, 0xbb, 0xca, 0x82, 0xde, 0xa1, 0xd3, 0xe8, 0xe2, 0xaf, 0xc7, 0xc8, 0x77, 0xf5,
    0x72, 0x36, 0x46, 0xf5, 0x52, 0xbd, 0xcc, 0x59, 0x01, 0xaf, 0x2a, 0x89, 0xc3, 0x07, 0x71, 0xcd,
    0x10, 0x16, 0x3c, 0xb6, 0x27, 0x46, 0xf5, 0xb2, 0x64, 0x1f, 0x8f, 0xc5, 0x63, 0xf9, 0x3b, 0xfc,
    0x34, 0x9c, 0x0d, 0x67, 0x8b, 0x66, 0xe2, 0x4b, 0xf1, 0xb9, 0xa3, 0x99, 0xe4, 0x0a, 0x4a, 0x9a,
    0xe5, 0x21, 0x0a, 0x54, 0xe8, 0x06, 0xba, 0x21, 0x9a, 0x89, 0x3f, 0xcf, 0x9f, 0x4f, 0x36, 0x41,
    0x2e, 0x4c, 0x0e, 0x2f, 0xca, 0x99, 0x6e, 0xa0, 0x1b, 0xe8, 0x06, 0xf9, 0xd8, 0x89, 0x1f, 0xd3,
    0x0d, 0x03, 0x96, 0xe9, 0x06, 0xba, 0x21, 0x9a, 0x49, 0xae, 0x57, 0xae, 0x37, 0x9a, 0x49, 0x4e,
    0xa9, 0x1b, 0x23, 0xdd, 0x40, 0x37, 0xd0, 0x0d, 0xfa, 0xa5, 0xf4, 0x37, 0xe8, 0x6f, 0xd0, 0xdf,
    0x80, 0x9f, 0xc8, 0x9f, 0xc8, 0x9f, 0xc8, 0x9f, 0xc8, 0x9f, 0xe0, 0xc8, 0x38, 0x32, 0x8e, 0x8c,
    0x23, 0xe3, 0xc8, 0x4d, 0x60, 0xcd, 0xf8, 0x8d, 0x13, 0x8e, 0x8c, 0x23, 0xe3, 0xc8, 0xe6, 0xcd,
    0xe8, 0xdf, 0xd1, 0xbf, 0xa3, 0x7f, 0x87, 0x9f, 0x36, 0xed, 0xad, 0x72, 0x78, 0xe6, 0x9c, 0x6d,
    0x01, 0x65, 0x7e, 0x1a, 0x3f, 0x8d, 0x9f, 0xc6, 0x4f, 0xe3, 0xa7, 0xf1, 0xd3, 0xf8, 0x69, 0xfc,
    0x34, 0x7e, 0x1a, 0x3f, 0x8d, 0x9f, 0xc6, 0x4f, 0xe3, 0xa7, 0xf1, 0xd3, 0xf8, 0x69, 0xfc, 0x34,
    0x7e, 0x1a, 0x3f, 0x2d, 0x5e, 0x62, 0xf6, 0x82, 0x78, 0x89, 0xe6, 0xf2, 0xd7, 0x49, 0xd1, 0x97,
    0xa1, 0x2f, 0x43, 0x5f, 0xc6, 0xfd, 0xad, 0x6f, 0x81, 0x7e, 0x6e, 0xf7, 0xaa, 0x94, 0x20, 0xd2,
    0x0d, 0x74, 0x03, 0xdd, 0x40, 0x37, 0xd0, 0x0d, 0x74, 0x03, 0xdd, 0x60, 0x1e, 0x5e, 0xab, 0xa1,
    0x39, 0xda, 0xe6, 0xe1, 0x99, 0x87, 0x87, 0x9f, 0x3c, 0xdc, 0x57, 0x37, 0x81, 0x2b, 0x39, 0xbc,
    0x4e, 0x84, 0x34, 0xd7, 0xc2, 0x5c, 0x8b, 0x7c, 0x12, 0xf8, 0x09, 0x7e, 0x12, 0x76, 0x24, 0x7f,
    0x22, 0x7f, 0x22, 0x7f, 0x22, 0x7f, 0x82, 0x23, 0xe3, 0xc8, 0x38, 0x32, 0x8e, 0x8c, 0x23, 0xe3,
    0xc8, 0x38, 0x32, 0x8e, 0x8c, 0x23, 0x37, 0x81, 0x85, 0x23, 0xe3, 0xc8, 0x38, 0x32, 0x8e, 0xec,
    0x5e, 0x5a, 0xf7, 0xd2, 0x26, 0x89, 0x9a, 0xbd, 0x20, 0x0c, 0x5d, 0x0e, 0xaf, 0x01, 0x65, 0x1c,
    0x19, 0x47, 0xc6, 0x91, 0x0f, 0xdf, 0xfa, 0xb9, 0xbb, 0x31, 0xd2, 0x0d, 0x74, 0x43, 0x34, 0x93,
    0x79, 0x78, 0xfa, 0x77, 0x72, 0x62, 0xac, 0x7a, 0x34, 0x07, 0x4a, 0xfe, 0x44, 0xfe, 0x84, 0x6e,
    0x38, 0x2e, 0x7d, 0x0b, 0xe4, 0x4f, 0xe6, 0xda, 0x31, 0xf7, 0x31, 0xce, 0xc6, 0xd8, 0x53, 0x93,
    0x7e, 0x57, 0xf5, 0xb2, 0x84, 0x45, 0xbd, 0x54, 0x2f, 0xd5, 0x4b, 0xf5, 0x52, 0xdf, 0xbf, 0xbe,
    0x7f, 0x7d, 0xff, 0xfc, 0x06, 0xba, 0xa1, 0x9d, 0x1b, 0x74, 0x43, 0x1b, 0x7a, 0xe4, 0xd6, 0xe5,
    0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5,
    0xd6, 0xe5, 0xd6, 0xe5, 0xd6, 0xe5, 0x4f, 0xe4, 0x4f, 0xe4, 0x4f, 0xcc, 0x8f, 0x6d, 0x35, 0x94,
    0x3f, 0x91, 0x5b, 0x97, 0x5b, 0x97, 0x5b, 0x97, 0x2b, 0x90, 0x2b, 0x90, 0x2b, 0x48, 0xa6, 0xc2,
    0xbd, 0xb4, 0xfa, 0x77, 0xe2, 0x28, 0xf3, 0xd3, 0xf8, 0x69, 0xf1, 0x12, 0xe7, 0x9a, 0x09, 0x73,
    0xa0, 0x66, 0x63, 0xa4, 0x1b, 0xda, 0xb9, 0x41, 0x37, 0xd0, 0x0d, 0x74, 0x03, 0xdd, 0x40, 0x37,
    0xd0, 0x0d, 0x74, 0x83, 0xbe, 0xff, 0x56, 0x43, 0xba, 0x41, 0x1e, 0x59, 0x1e, 0x59, 0x1e, 0x59,
    0x1e, 0x19, 0x3f, 0xc1, 0x4f, 0xf0, 0x93, 0xf3, 0xb5, 0x6f, 0x81, 0xf9, 0x27, 0x73, 0xcd, 0xc4,
    0x5d, 0xfe, 0x44, 0xfe, 0x44, 0xfe, 0x44, 0xfe, 0x04, 0x47, 0xc6, 0x91, 0xc3, 0xd0, 0xb3, 0x17,
    0xe0, 0x27, 0xf8, 0x09, 0x7e, 0x52, 0x83, 0x0d, 0x3f, 0xc1, 0x4f, 0xf0, 0x13, 0xfc, 0x04, 0x3f,
    0xc1, 0x4f, 0xf0, 0x13, 0xfc, 0xa4, 0xd5, 0xf0, 0xb2, 0xc3, 0x4f, 0x3a, 0xd1, 0x40, 0x1f, 0xa3,
    0x3e, 0x46, 0x7d, 0x8c, 0xfa, 0x18, 0x71, 0x64, 0x1c, 0x19, 0x47, 0xc6, 0x91, 0x71, 0x64, 0x1c,
    0x19, 0x47, 0x76, 0x9f, 0x40, 0xab, 0xa1, 0x3c, 0xb2, 0x3c, 0xb2, 0x3c, 0x32, 0x3f, 0x8d, 0x9f,
    0xc6, 0x4f, 0xe3, 0xa7, 0xc5, 0x4b, 0xcc, 0x5e, 0x80, 0x23, 0xe3, 0xc8, 0x38, 0x72, 0x3b, 0x79,
    0xdd, 0xc7, 0xf8, 0x3f, 0xee, 0x63, 0xfc, 0x03, 0x31, 0xd9, 0x06, 0x45,
};

// ---------------------------------------------------------------------------
// Guest-convention caller
// ---------------------------------------------------------------------------

VirtualMemoryArena* g_arena = nullptr;

uint64_t load64(uint64_t va) {
    uint64_t value = 0;
    CHECK(g_arena->read(va, &value, sizeof(value)));
    return value;
}

uint32_t load32(uint64_t va) {
    uint32_t value = 0;
    CHECK(g_arena->read(va, &value, sizeof(value)));
    return value;
}

void store64(uint64_t va, uint64_t value) {
    CHECK(g_arena->write(va, &value, sizeof(value)));
}

uint64_t& gpr(GuestState* s, uint32_t reg) {
    return s->gpr[reg];
}

constexpr uint64_t kVCall = 0x140010000ULL;
constexpr uint64_t kGuestDeviceCallback = 0x140010100ULL;

struct Arg {
    uint64_t bits;
    bool is_float;
};

struct VCallSpec {
    uint64_t target = 0;  // 0: virtual call through [args[0]] + 8*slot
    uint32_t slot = 0;
    std::vector<Arg> args;
};

thread_local VCallSpec t_spec;

void sub_vcall(GuestState* s) {
    static constexpr uint32_t kRegs[4] = {GuestReg::Rcx, GuestReg::Rdx, GuestReg::R8, GuestReg::R9};
    const size_t n = t_spec.args.size();
    const size_t stack_n = n > 4 ? n - 4 : 0;
    const uint64_t frame = ((0x20 + 8 * stack_n + 15) & ~uint64_t{15}) + 8;
    gpr(s, GuestReg::Rsp) -= frame;
    const uint64_t rsp = gpr(s, GuestReg::Rsp);
    for (size_t i = 0; i < n; ++i) {
        const Arg& a = t_spec.args[i];
        if (i < 4) {
            if (a.is_float) {
                s->xmm[i][0] = a.bits;
            } else {
                gpr(s, kRegs[i]) = a.bits;
            }
        } else {
            store64(rsp + 0x20 + 8 * (i - 4), a.bits);
        }
    }
    uint64_t target = t_spec.target;
    if (target == 0) {
        target = load64(load64(gpr(s, GuestReg::Rcx)) + 8ull * t_spec.slot);
    }
    gpr(s, GuestReg::Rsp) -= 8;
    store64(gpr(s, GuestReg::Rsp), kVCall + 0x40);
    __playgta6_indirect_call(s, target);
    CHECK(gpr(s, GuestReg::Rsp) == rsp);
    gpr(s, GuestReg::Rsp) += frame + 8;
}

// GameInput device callback (token, context, device, timestamp, current, previous): records the
// arguments; the stack arguments are read from the caller's frame.
struct DeviceCallbackRecord {
    std::atomic<int> calls{0};
    uint64_t token = 0;
    uint64_t context = 0;
    uint64_t device = 0;
    uint64_t timestamp = 0;
    uint32_t current = 0;
    uint32_t previous = 0;
};
DeviceCallbackRecord g_device_cb;

void sub_guest_device_callback(GuestState* s) {
    const uint64_t rsp = gpr(s, GuestReg::Rsp);
    g_device_cb.token = gpr(s, GuestReg::Rcx);
    g_device_cb.context = gpr(s, GuestReg::Rdx);
    g_device_cb.device = gpr(s, GuestReg::R8);
    g_device_cb.timestamp = gpr(s, GuestReg::R9);
    g_device_cb.current = static_cast<uint32_t>(load64(rsp + kGuestStackArgOffset));
    g_device_cb.previous = static_cast<uint32_t>(load64(rsp + kGuestStackArgOffset + 8));
    g_device_cb.calls.fetch_add(1);
    gpr(s, GuestReg::Rsp) += 8;
}

const LiftedFunctionEntry kFunctions[] = {
    {kVCall, sub_vcall},
    {kGuestDeviceCallback, sub_guest_device_callback},
};

struct GuestFault {
    FaultInfo info;
};

void throwing_handler(const FaultInfo* info) {
    throw GuestFault{*info};
}

bool diag_contains(const char* needle) {
    for (const std::string& d : com::diagnostics()) {
        if (d.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

Arg I(uint64_t v) {
    return Arg{v, false};
}

Arg F(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return Arg{bits, true};
}

int32_t as_hr(uint64_t rax) {
    return static_cast<int32_t>(static_cast<uint32_t>(rax));
}

struct Fixture {
    VirtualMemoryArena arena;
    GuestThread thread{};

    Fixture() {
        reset_guest_runtime();
        com::reset_com_bridge();
        cbk::reset_callbacks();
        com::set_guest_memory(&arena);
        set_fault_handler(throwing_handler);
        g_arena = &arena;
        CHECK(register_lifted_functions(kFunctions));
        CHECK(create_guest_thread(arena, 512 * 1024, thread));
        os::scarlett::reset_dstorage_for_testing();
        ga::register_xbox_scarlett_guest_exports();
    }

    ~Fixture() {
        ga::reset_xbox_scarlett_guest();
        com::reset_com_bridge();
        cbk::reset_callbacks();
        destroy_guest_thread(arena, thread);
        com::set_guest_memory(nullptr);
        reset_guest_runtime();
        os::scarlett::reset_dstorage_for_testing();
        g_arena = nullptr;
    }

    GuestState& state() { return thread.state; }

    uint64_t vcall(uint64_t obj, uint32_t slot, std::initializer_list<Arg> args = {}) {
        return vcall_on(thread, obj, slot, args);
    }

    uint64_t vcall_on(GuestThread& t, uint64_t obj, uint32_t slot, std::initializer_list<Arg> args) {
        t_spec = VCallSpec{};
        t_spec.slot = slot;
        t_spec.args.push_back({obj, false});
        t_spec.args.insert(t_spec.args.end(), args.begin(), args.end());
        return call_guest(arena, t.state, kVCall);
    }

    uint64_t dcall(uint64_t target, std::initializer_list<Arg> args = {}) {
        t_spec = VCallSpec{};
        t_spec.target = target;
        t_spec.args.assign(args.begin(), args.end());
        return call_guest(arena, thread.state, kVCall);
    }

    uint64_t guid(const Guid& g) {
        const uint64_t va = com::guest_alloc(16);
        CHECK(com::write_guest(va, g));
        return va;
    }

    uint64_t wstr(const char16_t* s) {
        const size_t n = std::char_traits<char16_t>::length(s) + 1;
        const uint64_t va = com::guest_alloc(n * 2);
        CHECK(com::write_guest(va, s, n * 2));
        return va;
    }

    uint64_t cstr(const char* s) {
        const size_t n = std::strlen(s) + 1;
        const uint64_t va = com::guest_alloc(n);
        CHECK(com::write_guest(va, s, n));
        return va;
    }

    uint64_t out_slot() {
        const uint64_t va = com::guest_alloc(8);
        store64(va, 0xDEADBEEFDEADBEEFull);
        return va;
    }

    // Guest-callable address of an export registered by register_xbox_scarlett_guest_exports().
    uint64_t export_address(const char* module, const char* name) {
        const uint64_t proc = pg6_loader_resolve_import(module, name);
        CHECK(proc != 0);
        const uint64_t callable = guest_callable_for_proc(proc);
        CHECK(callable != 0);
        return callable;
    }

    uint64_t factory() {
        const uint64_t out = out_slot();
        const uint64_t get = export_address("XCRDAPI.dll", "DStorageGetFactory");
        CHECK(as_hr(dcall(get, {I(guid(ga::kIidDStorageFactory)), I(out)})) == 0);
        return load64(out);
    }

    uint64_t open_file(uint64_t factory, const char16_t* path, HResult* hr_out = nullptr) {
        const uint64_t out = out_slot();
        const HResult hr = as_hr(vcall(factory, 4, {I(wstr(path)), I(guid(ga::kIidDStorageFile)), I(out)}));
        if (hr_out != nullptr) {
            *hr_out = hr;
        }
        return load64(out);
    }

    uint64_t create_queue(uint64_t factory, uint16_t capacity, uint64_t source_type = 0, int8_t priority = 0) {
        ga::DStorageQueueDesc desc{};
        desc.source_type = source_type;
        desc.capacity = capacity;
        desc.priority = priority;
        desc.name = cstr("test queue");
        desc.device = 1;
        const uint64_t desc_va = com::guest_alloc(sizeof(desc));
        CHECK(com::write_guest(desc_va, desc));
        const uint64_t out = out_slot();
        CHECK(as_hr(vcall(factory, 10, {I(desc_va), I(guid(ga::kIidDStorageQueue)), I(out)})) == 0);
        return load64(out);
    }

    uint64_t create_status(uint64_t factory, uint32_t capacity) {
        const uint64_t out = out_slot();
        CHECK(as_hr(vcall(factory, 5, {I(capacity), I(cstr("status")), I(guid(ga::kIidDStorageStatusArray)), I(out)})) ==
              0);
        return load64(out);
    }

    // Copies `r` to guest memory and calls EnqueueRequest (slot 3).
    void enqueue(uint64_t queue, const ga::DStorageRequest& r) {
        const uint64_t va = com::guest_alloc(sizeof(r));
        CHECK(com::write_guest(va, r));
        vcall(queue, 3, {I(va)});
        com::guest_free(va);
    }

    bool wait_complete(uint64_t status, uint32_t index, int timeout_ms = 10000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (std::chrono::steady_clock::now() < deadline) {
            if ((vcall(status, 3, {I(index)}) & 0xFF) != 0) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }
};

ga::DStorageRequest file_request(uint64_t file, uint64_t offset, uint32_t size, uint64_t dest, uint32_t dest_size,
                                 uint64_t tag = 0) {
    ga::DStorageRequest r{};
    r.options = 0;
    r.destination = dest;
    r.destination_size = dest_size;
    r.source = file;
    r.source_offset = offset;
    r.source_size = size;
    r.cancellation_tag = tag;
    return r;
}

std::vector<uint8_t> guest_bytes(uint64_t va, size_t n) {
    std::vector<uint8_t> out(n);
    CHECK(com::read_guest(va, out.data(), n));
    return out;
}

// ---------------------------------------------------------------------------
// Inflate
// ---------------------------------------------------------------------------

template <size_t N>
bool inflates_to(const uint8_t (&stream)[N], const std::vector<uint8_t>& expected) {
    std::vector<uint8_t> out(expected.size() + 16);
    size_t n = 0;
    const ga::InflateStatus st = ga::inflate_stream(stream, N, out.data(), out.size(), &n);
    out.resize(n);
    return st == ga::InflateStatus::Ok && out == expected;
}

void test_inflate() {
    CHECK(inflates_to(kZlibDynamic, pattern_data(4096)));
    CHECK(inflates_to(kZlibFixed, pattern_data(4096)));
    CHECK(inflates_to(kZlibStored, pattern_data(300)));
    CHECK(inflates_to(kRawDeflate, pattern_data(4096)));
    CHECK(inflates_to(kZlibSkewed, skewed_data(2000)));
    CHECK(inflates_to(kZlibPage64k, pattern_data(65536)));

    std::vector<uint8_t> out(8192);
    size_t n = 0;
    // Corrupt Adler-32.
    std::vector<uint8_t> bad(std::begin(kZlibDynamic), std::end(kZlibDynamic));
    bad.back() ^= 0x01;
    CHECK(ga::inflate_stream(bad.data(), bad.size(), out.data(), out.size(), &n) == ga::InflateStatus::ChecksumMismatch);
    // Truncated stream.
    CHECK(ga::inflate_stream(kZlibDynamic, sizeof(kZlibDynamic) - 10, out.data(), out.size(), &n) ==
          ga::InflateStatus::Truncated);
    // Destination too small.
    CHECK(ga::inflate_stream(kZlibDynamic, sizeof(kZlibDynamic), out.data(), 4095, &n) ==
          ga::InflateStatus::OutputTooSmall);
    // Preset dictionary flag.
    const uint8_t dict[] = {0x78, 0xBB, 0, 0, 0, 0};
    CHECK(ga::inflate_stream(dict, sizeof(dict), out.data(), out.size(), &n) == ga::InflateStatus::BadHeader);
    // Reserved block type 3.
    const uint8_t reserved[] = {0x07, 0x00};
    CHECK(ga::inflate_stream(reserved, sizeof(reserved), out.data(), out.size(), &n) == ga::InflateStatus::BadData);
    // A back-reference before the start of the output.
    const uint8_t far_ref[] = {0x03, 0x02, 0x00};  // fixed block: length 3 distance 1 with no output yet
    CHECK(ga::inflate_stream(far_ref, sizeof(far_ref), out.data(), out.size(), &n) != ga::InflateStatus::Ok);
}

// ---------------------------------------------------------------------------
// DirectStorage
// ---------------------------------------------------------------------------

void test_factory_identity_and_stubs() {
    Fixture fx;
    const uint64_t get = fx.export_address("XCRDAPI.dll", "DStorageGetFactory");
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(get, {I(fx.guid(com::make_guid("00000000-1111-2222-3333-444444444444"))), I(out)})) ==
          com::E_NOINTERFACE_HR);
    CHECK(load64(out) == 0);
    CHECK(as_hr(fx.dcall(get, {I(fx.guid(ga::kIidDStorageFactory)), I(0)})) == com::E_POINTER_HR);

    const uint64_t f1 = fx.factory();
    const uint64_t f2 = fx.factory();
    CHECK(f1 != 0 && f1 == f2);  // one factory, a reference per call
    CHECK(fx.vcall(f1, 2) == 2);  // Release: 3 -> 2 (the module keeps one)
    CHECK(fx.vcall(f1, 2) == 1);

    // QueryInterface(IID_IUnknown) answers the identity.
    const uint64_t qi = fx.out_slot();
    CHECK(as_hr(fx.vcall(f1, 0, {I(fx.guid(com::IID_IUnknown_GUID)), I(qi)})) == 0);
    CHECK(load64(qi) == f1);
    fx.vcall(f1, 2);

    // Slot 3 is never called by the title: an unnamed stub that logs and traps.
    GuestFault fault{};
    bool faulted = false;
    try {
        fx.vcall(f1, 3, {I(1), I(2), I(3)});
    } catch (const GuestFault& f) {
        faulted = true;
        fault = f;
    }
    CHECK(faulted);
    CHECK(fault.info.kind == static_cast<uint32_t>(FaultKind::UnimplementedSlot));
    CHECK(fault.info.detail == 3);
    CHECK(diag_contains("XCRDAPI.IDStorageFactory {62959D11-D45F-4884-A0A3-F7862EA243AE} slot 3"));
}

void test_open_file_and_information() {
    Fixture fx;
    std::vector<uint8_t> data = pattern_data(70000);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\pg6\\stream.ttpf", data);
    const uint64_t factory = fx.factory();

    HResult hr = 0;
    CHECK(fx.open_file(factory, u"G:\\data\\pg6\\missing.ttpf", &hr) == 0);
    CHECK(hr == ga::kHrFileNotFound);
    // Wrong IID
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.vcall(factory, 4, {I(fx.wstr(u"G:\\data\\pg6\\stream.ttpf")), I(fx.guid(ga::kIidDStorageQueue)),
                                      I(out)})) == com::E_NOINTERFACE_HR);
    CHECK(load64(out) == 0);

    const uint64_t file = fx.open_file(factory, u"G:\\data\\pg6\\stream.ttpf", &hr);
    CHECK(hr == 0 && file != 0);
    const uint64_t info_va = com::guest_alloc(sizeof(ga::ByHandleFileInformation));
    CHECK(as_hr(fx.vcall(file, 4, {I(info_va)})) == 0);
    ga::ByHandleFileInformation info{};
    CHECK(com::read_guest(info_va, info));
    CHECK(info.file_size_high == 0 && info.file_size_low == 70000);
    CHECK(info.number_of_links == 1);
    fx.vcall(file, 3);  // Close
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
}

void test_requests_round_trip() {
    Fixture fx;
    const std::vector<uint8_t> data = pattern_data(300000);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\a.bin", data);
    const uint64_t factory = fx.factory();
    // SetStagingBufferSize (slot 8), as the title does right after creation.
    CHECK(as_hr(fx.vcall(factory, 8, {I(0x2000000)})) == 0);
    const uint64_t file = fx.open_file(factory, u"G:\\data\\a.bin");
    const uint64_t queue = fx.create_queue(factory, 127);
    const uint64_t status = fx.create_status(factory, 1);
    CHECK(file != 0 && queue != 0 && status != 0);
    CHECK((fx.vcall(status, 3, {I(0)}) & 0xFF) == 0);  // nothing enqueued yet: not complete
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == ga::kHrPending);

    // 40 requests: runs of adjacent 4 KiB pages (coalesced), a few scattered ones, mixed order.
    const uint64_t dest = com::guest_alloc(512 * 1024);
    struct Expect {
        uint64_t offset;
        uint32_t size;
        uint64_t dest;
    };
    std::vector<Expect> expect;
    for (int i = 0; i < 40; ++i) {
        const uint64_t offset = (i % 4 == 3) ? 200000 + 7 * i : static_cast<uint64_t>((39 - i) * 4096);
        const uint32_t size = (i % 4 == 3) ? 777 : 4096;
        const uint64_t d = dest + static_cast<uint64_t>(i) * 8192;
        expect.push_back({offset, size, d});
        fx.enqueue(queue, file_request(file, offset, size, d, 8192));
    }
    fx.vcall(queue, 4, {I(status), I(0)});  // EnqueueStatus
    CHECK((fx.vcall(status, 3, {I(0)}) & 0xFF) == 0);
    fx.vcall(queue, 6);  // Submit
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    for (const Expect& e : expect) {
        const std::vector<uint8_t> got = guest_bytes(e.dest, e.size);
        CHECK(std::memcmp(got.data(), data.data() + e.offset, e.size) == 0);
    }
    const ga::DStorageStats st = ga::dstorage_stats();
    CHECK(st.requests_completed == 40);
    CHECK(st.requests_failed == 0);
    CHECK(st.coalesced_requests >= 30);
    CHECK(st.file_reads < 20);
    CHECK(st.bytes_delivered == 30 * 4096 + 10 * 777);

    // Query (slot 11) after completion: the queue is empty.
    const uint64_t qinfo = com::guest_alloc(sizeof(ga::DStorageQueueInfo));
    fx.vcall(queue, 11, {I(qinfo)});
    ga::DStorageQueueInfo info{};
    CHECK(com::read_guest(qinfo, info));
    CHECK(info.desc.capacity == 127 && info.empty_slot_count == 127);

    // Second batch on the same status entry: the entry goes back to pending at EnqueueStatus.
    fx.enqueue(queue, file_request(file, 123, 1000, dest, 1000));
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(std::memcmp(guest_bytes(dest, 1000).data(), data.data() + 123, 1000) == 0);

    fx.vcall(queue, 8);  // Close, then the title's teardown releases the status array only
    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
}

void test_dstorage_option_parsing() {
    static_assert(ga::parse_dstorage_options(0x200001u).zlib);
    const ga::DStorageOptions z = ga::parse_dstorage_options(0x200001u);
    CHECK(z.zlib && z.physical_pages && z.bcpack_mode == 0 && !z.source_memory && z.unknown_bits == 0);
    const ga::DStorageOptions plain = ga::parse_dstorage_options(0);
    CHECK(!plain.compressed() && !plain.physical_pages && plain.unknown_bits == 0);
    for (uint64_t mode = 1; mode < 16; ++mode) {
        const ga::DStorageOptions b = ga::parse_dstorage_options(mode << 1);
        CHECK(b.bcpack_mode == mode && !b.zlib && b.compressed() && b.unknown_bits == 0);
    }
    const ga::DStorageOptions m = ga::parse_dstorage_options(ga::kDStorageOptionSourceMemory | 1);
    CHECK(m.source_memory && m.zlib && m.unknown_bits == 0);
    CHECK(ga::parse_dstorage_options(1ull << 5).unknown_bits == (1ull << 5));  // the old 0xFF mask hid these
    CHECK(ga::parse_dstorage_options(1ull << 9).unknown_bits == (1ull << 9));
}

void test_physical_page_scatter() {
    using namespace playgta6::os::scarlett;
    size_t count = 3;
    uint64_t pfn[3] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &count, pfn) == 1);
    std::vector<uint8_t> data(2 * 65536 + 100);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>(i * 7 + (i >> 16));
    }
    // Entries as physical addresses and as frame numbers, out of order.
    const std::vector<uint64_t> entries = {pfn[2] << 12, pfn[0], pfn[1] << 12};
    auto entry_at = [&](size_t i, uint64_t* e) {
        if (i >= entries.size()) {
            return false;
        }
        *e = entries[i];
        return true;
    };
    CHECK(xmem_write_physical_pages(entry_at, data.data(), data.size()));
    const uint64_t order[3] = {pfn[2], pfn[0], pfn[1]};
    for (size_t k = 0; k < 3; ++k) {
        auto* p = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &order[k]));
        CHECK(p != nullptr);
        const size_t n = std::min<size_t>(65536, data.size() - k * 65536);
        CHECK(std::memcmp(p, data.data() + k * 65536, n) == 0);
        if (n < 65536) {
            CHECK(p[n] == 0);  // the tail of the last page is untouched
        }
        CHECK(xmem_unmap_physical_pages(p));
    }
    // An unknown page or an unreadable array entry writes nothing.
    const std::vector<uint64_t> bogus = {pfn[0], 0xDEAD0000ull};
    auto bogus_at = [&](size_t i, uint64_t* e) {
        if (i >= bogus.size()) {
            return false;
        }
        *e = bogus[i];
        return true;
    };
    std::vector<uint8_t> ones(4 * 65536, 0xFF);
    CHECK(!xmem_write_physical_pages(bogus_at, ones.data(), 65536 + 1));
    CHECK(!xmem_write_physical_pages(entry_at, ones.data(), ones.size()));  // a 4th entry is missing
    auto* p0 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[0]));
    CHECK(p0 != nullptr && std::memcmp(p0, data.data() + 65536, 65536) == 0);
    CHECK(xmem_unmap_physical_pages(p0));

    // A start offset into the first page (small resources share a page): the bytes before it stay,
    // the first page takes only its remaining room and the rest spills into the next entry.
    std::vector<uint8_t> small(70000);
    for (size_t i = 0; i < small.size(); ++i) {
        small[i] = static_cast<uint8_t>(i * 13 + 5);
    }
    const std::vector<uint64_t> two = {pfn[1], pfn[2] << 12};
    auto two_at = [&](size_t i, uint64_t* e) {
        if (i >= two.size()) {
            return false;
        }
        *e = two[i];
        return true;
    };
    constexpr size_t kSkip = 0x3000;
    CHECK(xmem_write_physical_pages(two_at, small.data(), small.size(), kSkip));
    {
        auto* a = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[1]));
        std::vector<uint8_t> head(kSkip, 0);  // untouched: the last 100 bytes of `data`, then zeros
        std::copy(data.begin() + 2 * 65536, data.end(), head.begin());
        CHECK(a != nullptr && std::memcmp(a, head.data(), kSkip) == 0);
        CHECK(std::memcmp(a + kSkip, small.data(), 65536 - kSkip) == 0);
        CHECK(xmem_unmap_physical_pages(a));
        auto* b = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[2]));
        CHECK(b != nullptr && std::memcmp(b, small.data() + (65536 - kSkip), small.size() - (65536 - kSkip)) == 0);
        CHECK(xmem_unmap_physical_pages(b));
    }
    CHECK(!xmem_write_physical_pages(two_at, small.data(), 16, 65536));  // offset past the first page
    CHECK(pg6_xbox_XMemFreePhysicalPages(3, pfn) == 1);
}

// Requests start only at Submit (the title fills physical-page lists inside its own Submit), and
// a physical-page destination honours the start offset into its first page.
void test_requests_wait_for_submit() {
    Fixture fx;
    const std::vector<uint8_t> data = pattern_data(8192);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\late.bin", data);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\late.bin");
    const uint64_t queue = fx.create_queue(factory, 8);
    const uint64_t status = fx.create_status(factory, 1);

    size_t page_count = 1;
    uint64_t pfn[1] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &page_count, pfn) == 1);
    const uint64_t page_array = com::guest_alloc(8);
    const uint64_t zero = 0;
    CHECK(com::write_guest(page_array, &zero, 8));  // not filled in yet
    ga::DStorageRequest pp = file_request(file, 0, 1000, page_array, 1000);
    pp.options = ga::kDStorageOptionDestinationIsPhysicalPages;
    pp.destination_reserved = 0x2000;
    const uint64_t dest = com::guest_alloc(8 * 1000);
    std::vector<uint8_t> zeros(8 * 1000, 0);
    CHECK(com::write_guest(dest, zeros.data(), zeros.size()));

    const uint64_t submits_before = ga::dstorage_stats().submits;
    fx.enqueue(queue, pp);
    for (int i = 0; i < 6; ++i) {  // past half capacity: still nothing may start
        fx.enqueue(queue, file_request(file, 1000 + i * 1000, 1000, dest + i * 1000, 1000));
    }
    fx.vcall(queue, 4, {I(status), I(0)});  // the 8th entry fills the queue exactly
    CHECK(ga::dstorage_stats().submits == submits_before);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK(guest_bytes(dest, zeros.size()) == zeros);
    CHECK((fx.vcall(status, 3, {I(0)}) & 0xFF) == 0);

    const uint64_t entry = pfn[0] << 12;  // the title fills the page list just before Submit
    CHECK(com::write_guest(page_array, &entry, 8));
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(ga::dstorage_stats().submits == submits_before + 1);
    for (int i = 0; i < 6; ++i) {
        CHECK(std::memcmp(guest_bytes(dest + i * 1000, 1000).data(), data.data() + 1000 + i * 1000, 1000) == 0);
    }
    {
        auto* p = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[0]));
        CHECK(p != nullptr);
        CHECK(std::all_of(p, p + 0x2000, [](uint8_t b) { return b == 0; }));
        CHECK(std::memcmp(p + 0x2000, data.data(), 1000) == 0);
        CHECK(os::scarlett::xmem_unmap_physical_pages(p));
    }
    CHECK(pg6_xbox_XMemFreePhysicalPages(1, pfn) == 1);

    fx.vcall(queue, 8);
    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
}

void test_compressed_and_memory_sources() {
    Fixture fx;
    std::vector<uint8_t> blob(100, 0xEE);
    blob.insert(blob.end(), std::begin(kZlibPage64k), std::end(kZlibPage64k));
    os::scarlett::register_dstorage_virtual_file("G:\\data\\z.ttpf", blob);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\z.ttpf");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 4);
    const uint64_t dest = com::guest_alloc(65536);

    ga::DStorageRequest r = file_request(file, 100, sizeof(kZlibPage64k), dest, 65536);
    r.options = ga::kDStorageOptionZlib;  // bit 0: the title's hardware-decompressed format
    fx.enqueue(queue, r);
    fx.vcall(queue, 4, {I(status), I(1)});
    // Memory source (bit 22): copy 64 bytes of guest memory.
    const uint64_t src = com::guest_alloc(64);
    std::vector<uint8_t> mem(64);
    for (size_t i = 0; i < mem.size(); ++i) {
        mem[i] = static_cast<uint8_t>(i * 3);
    }
    CHECK(com::write_guest(src, mem.data(), mem.size()));
    const uint64_t dest2 = com::guest_alloc(64);
    ga::DStorageRequest m{};
    m.options = ga::kDStorageOptionSourceMemory;
    m.source = src;
    m.source_size = 64;
    m.destination = dest2;
    m.destination_size = 64;
    fx.enqueue(queue, m);
    // A truncated compressed stream fails with ERROR_INVALID_DATA.
    const uint64_t dest3 = com::guest_alloc(65536);
    ga::DStorageRequest bad = file_request(file, 100, sizeof(kZlibPage64k) - 20, dest3, 65536);
    bad.options = ga::kDStorageOptionZlib;
    fx.enqueue(queue, bad);
    fx.vcall(queue, 4, {I(status), I(2)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 1));
    CHECK(fx.wait_complete(status, 2));
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == 0);
    CHECK(as_hr(fx.vcall(status, 4, {I(2)})) == ga::kHrInvalidData);
    CHECK(guest_bytes(dest, 65536) == pattern_data(65536));
    CHECK(guest_bytes(dest2, 64) == mem);
    CHECK(ga::dstorage_stats().decompressed_requests == 1);

    // DestinationIsPhysicalPages (bit 21, the title's 0x200001): `destination` is a guest array of
    // physical page addresses; the inflated bytes go into those pages, not over the array.
    size_t page_count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &page_count, pfn) == 1);
    const uint64_t page_array = com::guest_alloc(16);
    const uint64_t entries[2] = {pfn[1] << 12, pfn[0] << 12};  // scattered: second page first
    CHECK(com::write_guest(page_array, entries, sizeof(entries)));
    ga::DStorageRequest pp = file_request(file, 100, sizeof(kZlibPage64k), page_array, 65536);
    pp.options = ga::kDStorageOptionZlib | ga::kDStorageOptionDestinationIsPhysicalPages;
    CHECK(pp.options == 0x200001u);
    const uint64_t pp_before = ga::dstorage_stats().physical_page_requests;
    fx.enqueue(queue, pp);
    fx.vcall(queue, 4, {I(status), I(3)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 3));
    CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == 0);
    CHECK(ga::dstorage_stats().physical_page_requests == pp_before + 1);
    std::vector<uint8_t> array_after(16);
    CHECK(com::read_guest(page_array, array_after.data(), 16));
    CHECK(std::memcmp(array_after.data(), entries, 16) == 0);  // the array is left alone
    {
        auto* p1 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[1]));
        CHECK(p1 != nullptr && std::vector<uint8_t>(p1, p1 + 65536) == pattern_data(65536));
        CHECK(os::scarlett::xmem_unmap_physical_pages(p1));
    }
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);

    // BCPack (bits 1-4) fails truthfully.
    ga::DStorageRequest bc = file_request(file, 100, 16, dest, 65536);
    bc.options = 3ull << 1;
    const uint64_t bc_before = ga::dstorage_stats().bcpack_requests;
    fx.enqueue(queue, bc);
    fx.vcall(queue, 4, {I(status), I(3)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 3));
    CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == com::E_NOTIMPL_HR);
    CHECK(ga::dstorage_stats().bcpack_requests == bc_before + 1);  // counted (the title fails them by the hundred)
    bc.options = (7ull << 1) | ga::kDStorageOptionDestinationIsPhysicalPages;  // the title's 0x20000e
    CHECK(bc.options == 0x20000eu);
    CHECK(ga::parse_dstorage_options(bc.options).bcpack_mode == 7);
    fx.enqueue(queue, bc);
    fx.vcall(queue, 4, {I(status), I(3)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 3));
    CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == com::E_NOTIMPL_HR);
    CHECK(ga::dstorage_stats().bcpack_requests == bc_before + 2);

    // Unsupported compression format and option bits.
    ga::DStorageRequest f2 = file_request(file, 100, 16, dest, 65536);
    f2.options = 2;
    fx.enqueue(queue, f2);
    fx.vcall(queue, 4, {I(status), I(3)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 3));
    CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == com::E_NOTIMPL_HR);
    ga::DStorageRequest gpu = file_request(file, 0, 16, dest, 65536);
    gpu.options = 1ull << 9;  // a destination-type bit the title never sets
    fx.enqueue(queue, gpu);
    fx.vcall(queue, 4, {I(status), I(3)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 3));
    CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == com::E_NOTIMPL_HR);
}

// BCPack (option bits 1-4) with SYNTHETIC tables (tests/bcpack_synthetic.h; the real format
// tables are user-supplied and never in the repository): without tables E_NOTIMPL, then unpacked
// into a buffer, into physical pages and after a zlib stage, and a truncated stream.
std::vector<uint8_t> zlib_stored(const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out = {0x78, 0x01};
    size_t at = 0;
    do {
        const size_t n = std::min<size_t>(65535, data.size() - at);
        const bool last = at + n == data.size();
        out.push_back(last ? 1 : 0);
        out.push_back(static_cast<uint8_t>(n));
        out.push_back(static_cast<uint8_t>(n >> 8));
        out.push_back(static_cast<uint8_t>(~n));
        out.push_back(static_cast<uint8_t>(~n >> 8));
        out.insert(out.end(), data.begin() + static_cast<std::ptrdiff_t>(at),
                   data.begin() + static_cast<std::ptrdiff_t>(at + n));
        at += n;
    } while (at < data.size());
    uint32_t a = 1;
    uint32_t b = 0;
    for (uint8_t v : data) {
        a = (a + v) % 65521;
        b = (b + a) % 65521;
    }
    const uint32_t adler = (b << 16) | a;
    for (int k = 3; k >= 0; --k) {
        out.push_back(static_cast<uint8_t>(adler >> (8 * k)));
    }
    return out;
}

void test_bcpack_requests() {
    namespace bp = playgta6::os::bcpack;
    namespace sy = bcpack_synthetic;
    bp::set_active_tables(nullptr);
    const std::shared_ptr<const bp::Tables> tables = sy::Builder::full().tables();
    CHECK(tables != nullptr);
    if (!tables) {
        return;
    }
    constexpr uint32_t kBlocks = 10000;  // 80000 bytes of BC4: more than one 64 KiB page
    std::vector<std::vector<uint8_t>> records;
    for (uint32_t i = 0; i < kBlocks; ++i) {
        std::vector<uint8_t> r(12, 0);
        r[1] = static_cast<uint8_t>(i % 3);  // none, the previous block, two back
        r[2] = static_cast<uint8_t>(i * 7);
        r[3] = static_cast<uint8_t>(i * 13 + 5);
        for (uint32_t k = 4; k < 12; ++k) {
            r[k] = static_cast<uint8_t>((i + k) % 64);
        }
        records.push_back(r);
    }
    const std::vector<uint8_t> packed = sy::stream(*tables, sy::default_layouts()[2], records);
    CHECK(!packed.empty());
    std::vector<uint8_t> want(kBlocks * 8);
    CHECK(bp::decode(*tables, 4, packed.data(), packed.size(), want.data(), want.size()) == bp::DecodeStatus::Ok);
    const std::vector<uint8_t> zpacked = zlib_stored(packed);
    std::vector<uint8_t> blob(100, 0xEE);
    blob.insert(blob.end(), packed.begin(), packed.end());
    Fixture fx;
    os::scarlett::register_dstorage_virtual_file("G:\\data\\bcpack.ttpf", blob);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\bcpack_z.ttpf", zpacked);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\bcpack.ttpf");
    const uint64_t zfile = fx.open_file(factory, u"G:\\data\\bcpack_z.ttpf");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 8);
    const uint64_t dest = com::guest_alloc(want.size());
    const uint32_t size = static_cast<uint32_t>(want.size());
    auto run = [&](const ga::DStorageRequest& req, uint32_t index) {
        fx.enqueue(queue, req);
        fx.vcall(queue, 4, {I(status), I(index)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, index));
        return as_hr(fx.vcall(status, 4, {I(index)}));
    };
    const uint64_t requests_before = ga::dstorage_stats().bcpack_requests;
    const uint64_t decoded_before = ga::dstorage_stats().bcpack_decoded;

    // No tables: fails truthfully and says how to supply them.
    ga::DStorageRequest r = file_request(file, 100, static_cast<uint32_t>(packed.size()), dest, size);
    r.options = 4ull << 1;
    CHECK(run(r, 0) == com::E_NOTIMPL_HR);
    CHECK(diag_contains("--bcpack-tables"));
    CHECK(ga::dstorage_stats().bcpack_decoded == decoded_before);

    bp::set_active_tables(tables);
    CHECK(run(r, 1) == 0);
    CHECK(guest_bytes(dest, want.size()) == want);
    CHECK(ga::dstorage_stats().bcpack_decoded == decoded_before + 1);

    // A format the tables (and this decoder) do not cover: still E_NOTIMPL.
    ga::DStorageRequest bc2 = r;
    bc2.options = 2ull << 1;
    CHECK(run(bc2, 2) == com::E_NOTIMPL_HR);

    // Physical-page destination (the title's 0x2000xx options).
    size_t page_count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &page_count, pfn) == 1);
    const uint64_t page_array = com::guest_alloc(16);
    const uint64_t entries[2] = {pfn[1] << 12, pfn[0] << 12};
    CHECK(com::write_guest(page_array, entries, sizeof(entries)));
    ga::DStorageRequest pp = file_request(file, 100, static_cast<uint32_t>(packed.size()), page_array, size);
    pp.options = (4ull << 1) | ga::kDStorageOptionDestinationIsPhysicalPages;
    CHECK(run(pp, 3) == 0);
    {
        auto* p1 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[1]));
        auto* p0 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[0]));
        CHECK(p1 != nullptr && p0 != nullptr);
        if (p1 != nullptr && p0 != nullptr) {
            CHECK(std::memcmp(p1, want.data(), 65536) == 0);
            CHECK(std::memcmp(p0, want.data() + 65536, want.size() - 65536) == 0);
            CHECK(os::scarlett::xmem_unmap_physical_pages(p1));
            CHECK(os::scarlett::xmem_unmap_physical_pages(p0));
        }
    }
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);

    // zlib, then BCPack: uncompressed_size is the intermediate (packed) size.
    const uint64_t dest2 = com::guest_alloc(want.size());
    ga::DStorageRequest z = file_request(zfile, 0, static_cast<uint32_t>(zpacked.size()), dest2, size);
    z.options = ga::kDStorageOptionZlib | (4ull << 1);
    z.uncompressed_size = static_cast<uint32_t>(packed.size());
    CHECK(run(z, 4) == 0);
    CHECK(guest_bytes(dest2, want.size()) == want);

    // A truncated stream fails with ERROR_INVALID_DATA.
    ga::DStorageRequest cut = r;
    cut.source_size = static_cast<uint32_t>(packed.size() / 2);
    CHECK(run(cut, 5) == ga::kHrInvalidData);
    CHECK(diag_contains("BCPack request (mode 4"));
    CHECK(ga::dstorage_stats().bcpack_requests == requests_before + 6);
    CHECK(ga::dstorage_stats().bcpack_decoded == decoded_before + 3);
    bp::set_active_tables(nullptr);
}

void test_errors_and_error_record() {
    Fixture fx;
    os::scarlett::register_dstorage_virtual_file("G:\\data\\small.bin", pattern_data(1000));
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\small.bin");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 3);
    const uint64_t dest = com::guest_alloc(4096);
    const uint64_t event = fx.vcall(queue, 9);  // GetErrorEvent
    CHECK(event != 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);  // not signaled yet

    // Batch 1: a good read, then a read past the end of the file.
    fx.enqueue(queue, file_request(file, 0, 100, dest, 100));
    fx.enqueue(queue, file_request(file, 900, 200, dest + 512, 200));
    fx.vcall(queue, 4, {I(status), I(0)});
    // Batch 2: only good reads; the failure of batch 1 must not leak into this status entry.
    fx.enqueue(queue, file_request(file, 10, 10, dest + 1024, 10));
    fx.vcall(queue, 4, {I(status), I(1)});
    // Batch 3: a destination that is too small, and a source that is not a file object.
    fx.enqueue(queue, file_request(file, 0, 100, dest, 50));
    fx.enqueue(queue, file_request(status, 0, 10, dest, 10));
    fx.vcall(queue, 4, {I(status), I(2)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 2));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == ga::kHrEof);
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == 0);
    CHECK(as_hr(fx.vcall(status, 4, {I(2)})) == com::E_INVALIDARG_HR);
    CHECK(std::memcmp(guest_bytes(dest + 1024, 10).data(), pattern_data(20).data() + 10, 10) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);  // WAIT_OBJECT_0

    const uint64_t rec_va = com::guest_alloc(sizeof(ga::DStorageErrorRecord));
    fx.vcall(queue, 10, {I(rec_va)});  // RetrieveErrorRecord
    ga::DStorageErrorRecord rec{};
    CHECK(com::read_guest(rec_va, rec));
    CHECK(rec.failure_count == 3);
    CHECK(rec.hresult == ga::kHrEof);
    CHECK(rec.command_type == ga::kDStorageCommandRequest);
    CHECK(rec.request.source_offset == 900 && rec.request.source_size == 200);
    CHECK(std::u16string(rec.filename) == u"G:\\data\\small.bin");
    // Retrieval clears the record and resets the event.
    fx.vcall(queue, 10, {I(rec_va)});
    CHECK(com::read_guest(rec_va, rec));
    CHECK(rec.failure_count == 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);
    CHECK(ga::dstorage_stats().requests_failed == 3);
}

void test_cancel_close_and_signal() {
    Fixture fx;
    const std::vector<uint8_t> data = pattern_data(8192);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\c.bin", data);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\c.bin");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 2);
    const uint64_t dest = com::guest_alloc(8192);
    std::vector<uint8_t> zeros(8192, 0);

    // Tags 0x10 and 0x11 are cancelled by (mask 0xF0, value 0x10); tag 0x20 is not.
    fx.enqueue(queue, file_request(file, 0, 1000, dest, 1000, 0x10));
    fx.enqueue(queue, file_request(file, 1000, 1000, dest + 1000, 1000, 0x11));
    fx.enqueue(queue, file_request(file, 2000, 1000, dest + 2000, 1000, 0x20));
    fx.vcall(queue, 7, {I(0xF0), I(0x10)});  // CancelRequestsWithTag
    const win32::Handle event = win32::CreateEventW(nullptr, true, false, nullptr);
    fx.vcall(queue, 5, {I(event), I(1)});  // EnqueueSignal with a Win32 event
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(win32::WaitForSingleObject(event, 5000) == 0);
    CHECK(guest_bytes(dest, 2000) == std::vector<uint8_t>(2000, 0));
    CHECK(std::memcmp(guest_bytes(dest + 2000, 1000).data(), data.data() + 2000, 1000) == 0);
    CHECK(ga::dstorage_stats().requests_cancelled == 2);
    win32::CloseHandle(event);

    // Close drops unsubmitted entries; their status entry completes with E_ABORT.
    fx.enqueue(queue, file_request(file, 0, 100, dest + 4000, 100));
    fx.vcall(queue, 4, {I(status), I(1)});
    fx.vcall(queue, 8);  // Close
    CHECK((fx.vcall(status, 3, {I(1)}) & 0xFF) != 0);
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == ga::kHrAbort);
    CHECK(guest_bytes(dest + 4000, 100) == std::vector<uint8_t>(100, 0));
    // Enqueues after Close are refused (status entries abort instead of hanging).
    fx.vcall(queue, 4, {I(status), I(1)});
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == ga::kHrAbort);
    CHECK(diag_contains("enqueue on a closed queue"));
}

void test_backpressure_and_leaks() {
    Fixture fx;
    const com::BridgeStats before = com::bridge_stats();
    const std::vector<uint8_t> data = pattern_data(1 << 20);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\big.bin", data);
    ga::set_dstorage_worker_threads(2);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\big.bin");
    const uint64_t queue = fx.create_queue(factory, 8);  // tiny queue: enqueues must block / auto-submit
    const uint64_t status = fx.create_status(factory, 1);
    const uint64_t dest = com::guest_alloc(1 << 20);
    for (int i = 0; i < 1000; ++i) {
        const uint64_t off = static_cast<uint64_t>((i * 7919) % 1000) * 1000;
        fx.enqueue(queue, file_request(file, off, 1000, dest + off, 1000));
    }
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(std::memcmp(guest_bytes(dest, 1000000).data(), data.data(), 1000000) == 0);
    const ga::DStorageStats st = ga::dstorage_stats();
    CHECK(st.requests_completed == 1000);
    CHECK(st.submits > 100);  // auto-submits when an enqueue finds the queue full

    // The final status can complete before the worker drops its queue reference.
    // Nothing is enqueued after that status, and the worker clears the batch's
    // file/status references before dropping the queue. Wait for the guest to
    // hold the sole queue reference while the scheduler is still running.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool queue_idle = false;
    do {
        fx.vcall(queue, 1);  // AddRef: keep the guest's reference throughout the probe.
        if (fx.vcall(queue, 2) == 1) {
            queue_idle = true;
            break;
        }
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < deadline);
    CHECK(queue_idle);

    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
    ga::reset_xbox_scarlett_guest();  // drops the module's factory reference
    const com::BridgeStats after = com::bridge_stats();
    CHECK(after.live_objects == before.live_objects);
    CHECK(ga::dstorage_stats().live_queues == 0);
}

// Several guest threads feeding several queues at once (run under TSan in CI-like Docker runs).
void test_concurrent_queues() {
    Fixture fx;
    const std::vector<uint8_t> data = pattern_data(1 << 18);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\mt.bin", data);
    ga::set_dstorage_worker_threads(3);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\mt.bin");
    constexpr int kThreads = 4;
    constexpr int kRequests = 300;
    uint64_t queues[kThreads];
    uint64_t statuses[kThreads];
    uint64_t dests[kThreads];
    for (int t = 0; t < kThreads; ++t) {
        queues[t] = fx.create_queue(factory, 32);
        statuses[t] = fx.create_status(factory, 1);
        dests[t] = com::guest_alloc(1 << 18);
    }
    std::vector<std::thread> threads;
    std::atomic<int> ok{0};
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            GuestThread gt{};
            if (!create_guest_thread(fx.arena, 256 * 1024, gt)) {
                return;
            }
            for (int i = 0; i < kRequests; ++i) {
                const uint64_t off = static_cast<uint64_t>((i * 37 + t * 11) % 256) * 1024;
                ga::DStorageRequest r = file_request(file, off, 1024, dests[t] + off, 1024);
                const uint64_t va = com::guest_alloc(sizeof(r));
                com::write_guest(va, r);
                fx.vcall_on(gt, queues[t], 3, {I(va)});
                com::guest_free(va);
            }
            fx.vcall_on(gt, queues[t], 4, {I(statuses[t]), I(0)});
            fx.vcall_on(gt, queues[t], 6, {});
            for (int spin = 0; spin < 20000; ++spin) {
                if ((fx.vcall_on(gt, statuses[t], 3, {I(0)}) & 0xFF) != 0) {
                    if (as_hr(fx.vcall_on(gt, statuses[t], 4, {I(0)})) == 0) {
                        ok.fetch_add(1);
                    }
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            destroy_guest_thread(fx.arena, gt);
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    CHECK(ok.load() == kThreads);
    for (int t = 0; t < kThreads; ++t) {
        for (int i = 0; i < kRequests; ++i) {
            const uint64_t off = static_cast<uint64_t>((i * 37 + t * 11) % 256) * 1024;
            CHECK(std::memcmp(guest_bytes(dests[t] + off, 1024).data(), data.data() + off, 1024) == 0);
        }
    }
    CHECK(ga::dstorage_stats().requests_completed == static_cast<uint64_t>(kThreads * kRequests));
}

// ---------------------------------------------------------------------------
// GameInput
// ---------------------------------------------------------------------------

struct InputFixture : Fixture {
    InputState shared{};

    InputFixture() { os::scarlett::set_game_input_state(&shared); }
    ~InputFixture() { os::scarlett::set_game_input_state(nullptr); }

    void set_input(uint32_t buttons, float lx = 0.0f, float ly = 0.0f, float lt = 0.0f) {
        InputState v{};
        v.buttons = buttons;
        v.left_stick_x = lx;
        v.left_stick_y = ly;
        v.left_trigger = lt;
        os::GameInputReader::write_monotonic(shared, v);
    }

    uint64_t game_input() {
        const uint64_t out = out_slot();
        CHECK(as_hr(dcall(export_address("GameInput.dll", "GameInputCreate"), {I(out)})) == 0);
        return load64(out);
    }

    uint64_t reading(uint64_t gi, uint32_t kind, uint64_t device = 0, HResult* hr_out = nullptr) {
        const uint64_t out = out_slot();
        const HResult hr = as_hr(vcall(gi, 4, {I(kind), I(device), I(out)}));
        if (hr_out != nullptr) {
            *hr_out = hr;
        }
        return load64(out);
    }

    uint64_t neighbour(uint64_t gi, uint32_t slot, uint64_t ref, uint32_t kind, HResult* hr_out) {
        const uint64_t out = out_slot();
        *hr_out = as_hr(vcall(gi, slot, {I(ref), I(kind), I(0), I(out)}));
        return load64(out);
    }

    ga::GameInputGamepadState gamepad(uint64_t r, bool* ok) {
        const uint64_t va = com::guest_alloc(sizeof(ga::GameInputGamepadState));
        *ok = (vcall(r, 22, {I(va)}) & 0xFF) != 0;
        ga::GameInputGamepadState s{};
        CHECK(com::read_guest(va, s));
        return s;
    }
};

void test_game_input_readings() {
    InputFixture fx;
    const uint64_t gi = fx.game_input();
    CHECK(gi != 0 && gi == fx.game_input());  // one IGameInput
    CHECK(fx.vcall(gi, 2) == 2);

    fx.set_input(os::input_button::kGamepadA | os::input_button::kRightBumper, 0.0f, 0.0f, 0.5f);
    HResult hr = 0;
    const uint64_t r1 = fx.reading(gi, ga::kGameInputKindGamepad, 0, &hr);
    CHECK(hr == 0 && r1 != 0);
    CHECK(static_cast<uint32_t>(fx.vcall(r1, 3)) == ga::kGameInputKindGamepad);  // GetInputKind
    CHECK(fx.vcall(r1, 5) != 0);                                                 // GetTimestamp
    bool ok = false;
    ga::GameInputGamepadState s = fx.gamepad(r1, &ok);
    CHECK(ok);
    CHECK(s.buttons == (0x4u | 0x800u));  // A | RightShoulder
    CHECK(s.left_trigger > 0.4f && s.left_trigger < 0.6f);
    CHECK(fx.vcall(r1, 14) == 0);  // a gamepad reading has no keys
    const uint64_t seq1 = fx.vcall(r1, 4, {I(ga::kGameInputKindGamepad)});

    // No new input: GetNextReading finds nothing; the current reading is the same snapshot.
    CHECK(fx.neighbour(gi, 5, r1, ga::kGameInputKindGamepad, &hr) == 0);
    CHECK(hr == ga::kGameInputReadingNotFound);
    const uint64_t same = fx.reading(gi, ga::kGameInputKindGamepad);
    CHECK(fx.vcall(same, 4, {I(0)}) == seq1);
    CHECK(fx.vcall(same, 2) == 0);

    // New input: next reading, then walking back with GetPreviousReading.
    fx.set_input(os::input_button::kGamepadB, 0.0f, 0.0f, 0.0f);
    const uint64_t r2 = fx.neighbour(gi, 5, r1, ga::kGameInputKindGamepad, &hr);
    CHECK(hr == 0 && r2 != 0);
    CHECK(fx.vcall(r2, 4, {I(0)}) > seq1);
    s = fx.gamepad(r2, &ok);
    CHECK(ok && s.buttons == 0x8u);
    const uint64_t back = fx.neighbour(gi, 6, r2, ga::kGameInputKindGamepad, &hr);
    CHECK(hr == 0 && fx.vcall(back, 4, {I(0)}) == seq1);
    CHECK(fx.neighbour(gi, 6, r1, ga::kGameInputKindGamepad, &hr) == 0);
    CHECK(hr == ga::kGameInputReadingNotFound);

    // Keyboard readings carry the SAB keys (W and Space).
    fx.set_input(os::input_button::kMoveForward | os::input_button::kJump);
    const uint64_t kb = fx.reading(gi, ga::kGameInputKindKeyboard, 0, &hr);
    CHECK(hr == 0);
    CHECK(fx.vcall(kb, 14) == 2);
    const uint64_t keys = com::guest_alloc(16 * sizeof(ga::GameInputKeyState));
    CHECK(fx.vcall(kb, 15, {I(16), I(keys)}) == 2);
    ga::GameInputKeyState k[2]{};
    CHECK(com::read_guest(keys, k, sizeof(k)));
    CHECK(k[0].scan_code == 0x11 && k[0].virtual_key == 0x57 && k[0].code_point == 'w');
    CHECK(k[1].scan_code == 0x39 && k[1].virtual_key == 0x20);
    CHECK(fx.vcall(kb, 15, {I(1), I(keys)}) == 1);
    fx.gamepad(kb, &ok);
    CHECK(!ok);  // not a gamepad reading
    // Mouse readings are not provided.
    CHECK(fx.reading(gi, ga::kGameInputKindMouse, 0, &hr) == 0);
    CHECK(hr == ga::kGameInputReadingNotFound);

    // GetDevice on a reading returns an AddRef'd device.
    const uint64_t dev_out = fx.out_slot();
    fx.vcall(r1, 6, {I(dev_out)});
    const uint64_t device = load64(dev_out);
    CHECK(device != 0);
    CHECK(static_cast<uint32_t>(fx.vcall(device, 4)) == (ga::kGameInputDeviceConnected | ga::kGameInputDeviceInputEnabled));
    CHECK(fx.vcall(device, 2) >= 1);

    // Every-frame pattern: GetCurrentReading + Release leaks nothing.
    for (uint64_t r : {r1, r2, back, kb}) {
        CHECK(fx.vcall(r, 2) == 0);
    }
    const uint64_t frame_out = fx.out_slot();
    const com::BridgeStats before = com::bridge_stats();
    for (int i = 0; i < 200; ++i) {
        fx.set_input(static_cast<uint32_t>(i & 1) * os::input_button::kGamepadX);
        CHECK(as_hr(fx.vcall(gi, 4, {I(ga::kGameInputKindGamepad), I(0), I(frame_out)})) == 0);
        CHECK(fx.vcall(load64(frame_out), 2) == 0);
    }
    const com::BridgeStats after = com::bridge_stats();
    CHECK(after.live_objects == before.live_objects);
    CHECK(after.guest_bytes_in_use == before.guest_bytes_in_use);

    // Unused slots are named logging stubs.
    bool faulted = false;
    try {
        fx.vcall(gi, 7, {I(0), I(0), I(0)});
    } catch (const GuestFault&) {
        faulted = true;
    }
    CHECK(faulted);
    CHECK(diag_contains("GameInput.IGameInput"));
    CHECK(diag_contains("(GetTemporalReading)"));
    bool reported = false;
    for (const com::StubHit& h : com::stub_hit_report()) {
        reported |= h.interface_name == "GameInput.IGameInput" && h.slot == 7 && h.hits == 1;
    }
    CHECK(reported);
}

// One stable pad (backlog 33): present from boot even with no host input attached, the same device
// and id for every registration, one callback per registration, neutral when nothing is pressed.
void test_game_input_stable_pad() {
    InputFixture fx;
    const uint64_t gi = fx.game_input();
    os::scarlett::set_game_input_state(nullptr);  // keyboard-only / no host pad: nothing attached

    HResult hr = 0;
    const uint64_t r = fx.reading(gi, ga::kGameInputKindGamepad, 0, &hr);
    CHECK(hr == 0 && r != 0);  // the pad exists without any host input
    bool ok = false;
    ga::GameInputGamepadState s = fx.gamepad(r, &ok);
    CHECK(ok && s.buttons == 0 && s.left_trigger == 0.0f && s.right_trigger == 0.0f);
    CHECK(s.left_thumbstick_x == 0.0f && s.left_thumbstick_y == 0.0f);
    CHECK(s.right_thumbstick_x == 0.0f && s.right_thumbstick_y == 0.0f);

    uint64_t first_pad = 0;
    ga::AppLocalDeviceId first_id{};
    for (int round = 0; round < 3; ++round) {
        g_device_cb.calls = 0;
        const uint64_t token_va = fx.out_slot();
        CHECK(as_hr(fx.vcall(gi, 9, {I(0), I(ga::kGameInputKindGamepad), I(1), I(2), I(0), I(kGuestDeviceCallback),
                                     I(token_va)})) == 0);
        CHECK(g_device_cb.calls.load() == 1);  // exactly one connected report, no repeats
        CHECK((g_device_cb.current & ga::kGameInputDeviceConnected) != 0);
        const uint64_t info = fx.vcall(g_device_cb.device, 3);
        ga::AppLocalDeviceId id{};
        CHECK(com::read_guest(info + ga::kDeviceInfoDeviceId, id));
        if (round == 0) {
            first_pad = g_device_cb.device;
            first_id = id;
        }
        CHECK(g_device_cb.device == first_pad);
        CHECK(std::memcmp(id.value, first_id.value, sizeof(id.value)) == 0);  // stable identity
        CHECK(static_cast<uint32_t>(fx.vcall(g_device_cb.device, 4)) ==
              (ga::kGameInputDeviceConnected | ga::kGameInputDeviceInputEnabled));
    }

    // Real input appears, then goes away: back to neutral, device unchanged.
    os::scarlett::set_game_input_state(&fx.shared);
    fx.set_input(os::input_button::kGamepadA);
    CHECK(fx.gamepad(fx.reading(gi, ga::kGameInputKindGamepad), &ok).buttons != 0);
    fx.set_input(0);
    s = fx.gamepad(fx.reading(gi, ga::kGameInputKindGamepad), &ok);
    CHECK(ok && s.buttons == 0 && s.left_thumbstick_x == 0.0f && s.left_trigger == 0.0f);
}

void test_game_input_devices() {
    InputFixture fx;
    const uint64_t gi = fx.game_input();
    g_device_cb.calls = 0;
    const uint64_t token_va = fx.out_slot();
    // The title's gamepad registration: no device, Gamepad kind, Connected filter, blocking.
    CHECK(as_hr(fx.vcall(gi, 9, {I(0), I(ga::kGameInputKindGamepad), I(1), I(2), I(0x1234), I(kGuestDeviceCallback),
                                 I(token_va)})) == 0);
    CHECK(g_device_cb.calls.load() == 1);
    CHECK(g_device_cb.context == 0x1234);
    CHECK(g_device_cb.token == load64(token_va) && g_device_cb.token != 0);
    CHECK((g_device_cb.current & ga::kGameInputDeviceConnected) != 0);
    CHECK(g_device_cb.previous == 0);
    const uint64_t pad = g_device_cb.device;
    CHECK(pad != 0);

    // GetDeviceInfo -> deviceId at +0x20 -> FindDeviceFromId finds the same device.
    const uint64_t info = fx.vcall(pad, 3);
    CHECK(info != 0);
    ga::AppLocalDeviceId id{};
    CHECK(com::read_guest(info + ga::kDeviceInfoDeviceId, id));
    uint32_t supported = 0;
    CHECK(com::read_guest(info + ga::kDeviceInfoSupportedInput, supported));
    CHECK(supported == ga::kGameInputKindGamepad);
    const uint64_t id_va = com::guest_alloc(sizeof(id));
    CHECK(com::write_guest(id_va, id));
    const uint64_t found = fx.out_slot();
    CHECK(as_hr(fx.vcall(gi, 16, {I(id_va), I(found)})) == 0);
    CHECK(load64(found) == pad);
    CHECK(fx.vcall(pad, 2) >= 1);  // FindDeviceFromId's reference
    id.value[0] ^= 0xFF;
    CHECK(com::write_guest(id_va, id));
    CHECK(as_hr(fx.vcall(gi, 16, {I(id_va), I(found)})) == ga::kGameInputDeviceNotFound);
    CHECK(load64(found) == 0);

    // Readings filtered by the device; a keyboard device does not give gamepad readings.
    HResult hr = 0;
    const uint64_t r = fx.reading(gi, ga::kGameInputKindGamepad, pad, &hr);
    CHECK(hr == 0 && r != 0);
    CHECK(fx.vcall(r, 2) == 0);

    // SetRumbleState (slot 10)
    const ga::GameInputRumbleParams rumble{0.25f, 0.5f, 0.0f, 1.0f};
    const uint64_t rumble_va = com::guest_alloc(sizeof(rumble));
    CHECK(com::write_guest(rumble_va, rumble));
    fx.vcall(pad, 10, {I(rumble_va)});
    const ga::GameInputRumbleParams got = ga::virtual_gamepad_rumble();
    CHECK(got.low_frequency == 0.25f && got.high_frequency == 0.5f && got.right_trigger == 1.0f);

    // The keyboard registration enumerates the keyboard device; NoEnumeration calls nothing.
    const uint64_t token2 = fx.out_slot();
    CHECK(as_hr(fx.vcall(gi, 9, {I(0), I(ga::kGameInputKindKeyboard), I(1), I(2), I(0), I(kGuestDeviceCallback),
                                 I(token2)})) == 0);
    CHECK(g_device_cb.calls.load() == 2);
    CHECK(g_device_cb.device != pad);
    const uint64_t keyboard = g_device_cb.device;
    CHECK(as_hr(fx.vcall(gi, 9, {I(0), I(ga::kGameInputKindGamepad), I(1), I(0), I(0), I(kGuestDeviceCallback),
                                 I(fx.out_slot())})) == 0);
    CHECK(g_device_cb.calls.load() == 2);
    HResult khr = 0;
    CHECK(fx.reading(gi, ga::kGameInputKindGamepad, keyboard, &khr) == 0);
    CHECK(khr == ga::kGameInputReadingNotFound);

    // UnregisterCallback (slot 13) -> bool
    CHECK((fx.vcall(gi, 13, {I(load64(token_va)), I(5000)}) & 0xFF) == 1);
    CHECK((fx.vcall(gi, 13, {I(load64(token_va)), I(5000)}) & 0xFF) == 0);
    CHECK((fx.vcall(gi, 13, {I(load64(token2)), I(~0ull)}) & 0xFF) == 1);

    // Releasing the guest's references (the module keeps one) destroys nothing yet; dropping the
    // module reference destroys IGameInput and both devices.
    CHECK(fx.vcall(gi, 2) == 1);
    const uint64_t live_before = com::bridge_stats().live_objects;
    ga::reset_xbox_scarlett_guest();
    CHECK(com::bridge_stats().live_objects == live_before - 3);
}

// ---------------------------------------------------------------------------
// xg_xs
// ---------------------------------------------------------------------------

uint64_t xg_desc(uint32_t dimension, uint64_t width, uint32_t height, uint16_t depth, uint16_t mips, uint32_t format) {
    ga::XgResourceDesc d{};
    d.dimension = dimension;
    d.width = width;
    d.height = height;
    d.depth_or_array_size = depth;
    d.mip_levels = mips;
    d.format = format;
    d.sample_count = 1;
    d.swizzle_mode = 0x100;
    const uint64_t va = com::guest_alloc(0x40);
    CHECK(com::write_guest(va, &d, ga::kXgResourceDescBytes));
    return va;
}

void test_xg() {
    Fixture fx;
    const uint64_t create = fx.export_address("xg_xs.dll", "XGCreateTextureComputer");
    const uint64_t suggest = fx.export_address("xg_xs.dll", "XGSuggestSwizzleMode");

    // XGSuggestSwizzleMode(desc, 0, &desc.mode)
    const uint64_t desc = xg_desc(3, 256, 256, 1, 0, 28);
    CHECK(as_hr(fx.dcall(suggest, {I(desc), I(0), I(desc + 0x2C)})) == 0);
    uint32_t mode = 0;
    CHECK(com::read_guest(desc + 0x2C, mode));
    {
        // GFX10 picks by shape, format, usage flags (desc +0x30: bit 0 RT, bit 1 DS, bit 2 UAV):
        // the same answer the shared gfx10 helper gives for the same description. A plain texture
        // is _S (a 256x256 RGBA8 chain fits 64 KiB blocks: 64KB_S), a render target _R, a depth
        // format _Z, 1D console linear.
        namespace gx = playgta6::gpu::gfx10;
        gx::SuggestSwizzleDesc sd;
        sd.dxgi_format = 28;
        sd.width = 256;
        sd.height = 256;
        CHECK(mode == gx::suggest_swizzle_mode(sd) && mode == 0x109);
        auto suggest_for = [&](uint32_t dim, uint32_t w, uint32_t h, uint16_t depth, uint16_t mips, uint32_t fmt,
                               uint32_t flags, uint32_t samples) {
            const uint64_t d = xg_desc(dim, w, h, depth, mips, fmt);
            CHECK(com::write_guest(d + 0x30, flags));
            CHECK(com::write_guest(d + 0x24, samples));
            CHECK(as_hr(fx.dcall(suggest, {I(d), I(0), I(d + 0x2C)})) == 0);
            uint32_t m = 0;
            CHECK(com::read_guest(d + 0x2C, m));
            return m;
        };
        CHECK(suggest_for(3, 256, 256, 1, 1, 28, 1, 1) == 0x10B);     // render target: 64KB_R
        CHECK(suggest_for(3, 1920, 1080, 1, 1, 118, 2, 1) == 0x108);  // D16_S8 depth: 64KB_Z
        CHECK(suggest_for(3, 16, 16, 1, 1, 28, 0, 1) == 0x101);       // tiny: 256B_S
        CHECK(suggest_for(2, 4096, 1, 1, 1, 28, 0, 1) == 0x100);      // 1D: console linear
        CHECK(suggest_for(4, 64, 64, 64, 1, 28, 0, 1) == 0x109);      // 3D: thick 64KB_S
        CHECK(suggest_for(3, 256, 256, 1, 1, 28, 1, 4) == 0x10B);     // MSAA colour: _R
    }
    // The descriptor the rest of the test uses keeps the default linear mode.
    const uint64_t desc_lin = desc;
    CHECK(com::write_guest(desc_lin + 0x2C, ga::kXgDefaultSwizzleMode));

    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(desc), I(out)})) == 0);
    const uint64_t comp = load64(out);
    CHECK(comp != 0);

    const uint64_t layout_va = com::guest_alloc(ga::kXgResourceLayoutSize);
    CHECK(as_hr(fx.vcall(comp, 2, {I(layout_va)})) == 0);
    const std::vector<uint8_t> layout = guest_bytes(layout_va, ga::kXgResourceLayoutSize);
    uint64_t total = 0;
    uint32_t mips = 0;
    std::memcpy(&total, layout.data(), 8);
    std::memcpy(&mips, layout.data() + 0x10, 4);
    CHECK(mips == 9);
    ga::XgMipLayout m0{};
    ga::XgMipLayout m1{};
    std::memcpy(&m0, layout.data() + ga::kXgLayoutPlaneOffset + ga::kXgPlaneMipOffset, sizeof(m0));
    std::memcpy(&m1, layout.data() + ga::kXgLayoutPlaneOffset + ga::kXgPlaneMipOffset + ga::kXgMipLayoutSize, sizeof(m1));
    // Linear (0x100): addrlib ADDR_SW_LINEAR, mips smallest-first with 256 B-aligned pitches, so
    // mip 0 sits after mips 8..1 (98,048 B) and mip 1 after mips 8..2 (32,512 B).
    CHECK(m0.pitch_bytes == 1024 && m0.size_bytes == 256u * 1024u && m0.slice_2d_size_bytes == 256u * 1024u);
    CHECK(m0.offset_bytes == 98048u && m0.width_elements == 256 && m0.height_elements == 256);
    CHECK(m1.pitch_bytes == 512 && m1.offset_bytes == 32512u);
    CHECK(total == 98048u + 256u * 1024u);

    // CopyIntoSubresource (slot 8) of mip 0 from a tightly packed source.
    std::vector<uint8_t> texels(256 * 256 * 4);
    for (size_t i = 0; i < texels.size(); ++i) {
        texels[i] = static_cast<uint8_t>(i * 13 + (i >> 10));
    }
    const uint64_t src = com::guest_alloc(texels.size());
    CHECK(com::write_guest(src, texels.data(), texels.size()));
    const uint64_t dst = com::guest_alloc(total);
    CHECK(as_hr(fx.vcall(comp, 8, {I(dst), I(0), I(0), I(src), I(1024), I(256 * 1024)})) == 0);
    CHECK(guest_bytes(dst + 98048u, texels.size()) == texels);
    CHECK(as_hr(fx.vcall(comp, 8, {I(0), I(0), I(0), I(src), I(1024), I(0)})) == com::E_POINTER_HR);

    // Slot 1 drops the computer (no IUnknown on this interface).
    CHECK(fx.vcall(comp, 0) == 2);
    CHECK(fx.vcall(comp, 1) == 1);
    CHECK(fx.vcall(comp, 1) == 0);

    // GetResourceTiling (slot 10) for a BC1 4096x4096 texture with a full mip chain.
    const uint64_t out2 = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(xg_desc(3, 4096, 4096, 1, 0, 71)), I(out2)})) == 0);
    const uint64_t bc = load64(out2);
    const uint64_t num_tiles = com::guest_alloc(4);
    const uint64_t packed = com::guest_alloc(12);
    const uint64_t shape = com::guest_alloc(12);
    const uint64_t count = com::guest_alloc(4);
    const uint64_t tilings = com::guest_alloc(16 * 12);
    uint32_t cap = 16;
    CHECK(com::write_guest(count, cap));
    fx.vcall(bc, 10, {I(num_tiles), I(packed), I(shape), I(count), I(0), I(tilings)});
    ga::XgTileShape ts{};
    ga::XgPackedMipInfo pm{};
    CHECK(com::read_guest(shape, ts));
    CHECK(com::read_guest(packed, pm));
    CHECK(ts.width_in_texels == 512 && ts.height_in_texels == 256 && ts.depth_in_texels == 1);
    CHECK(pm.num_standard_mips == 4 && pm.num_packed_mips == 9);
    CHECK(pm.num_tiles_for_packed_mips >= 1);
    uint32_t written = 0;
    CHECK(com::read_guest(count, written));
    CHECK(written == 13);
    ga::XgSubresourceTiling t0{};
    ga::XgSubresourceTiling t3{};
    ga::XgSubresourceTiling t4{};
    CHECK(com::read_guest(tilings, t0));
    CHECK(com::read_guest(tilings + 36, t3));
    CHECK(com::read_guest(tilings + 48, t4));
    CHECK(t0.width_in_tiles == 8 && t0.height_in_tiles == 16 && t0.start_tile_index_in_overall_resource == 0);
    CHECK(t3.width_in_tiles == 1 && t3.height_in_tiles == 2);
    CHECK(t4.start_tile_index_in_overall_resource == ga::kXgPackedTile);
    uint32_t tiles = 0;
    CHECK(com::read_guest(num_tiles, tiles));
    CHECK(tiles == 128 + 32 + 8 + 2 + pm.num_tiles_for_packed_mips);
    CHECK(pm.start_tile_index_in_overall_resource == 170);
    CHECK(fx.vcall(bc, 1) == 0);

    // GetResourceTiling for 64KB_D (0x10A): tiles in GFX10 memory order. A 512x512 BC7 array of
    // 32 with 10 mips: per slice the mip tail (mips 2..9) is tile 0, mip 1 tile 1 and mip 0
    // (2x2 tiles) starts at tile 2; 6 tiles per slice.
    {
        const uint64_t tdesc = xg_desc(3, 512, 512, 32, 10, 98);
        CHECK(com::write_guest(tdesc + 0x2C, uint32_t{0x10A}));
        const uint64_t tout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
        const uint64_t t64 = load64(tout);
        uint32_t tcap = 16;
        CHECK(com::write_guest(count, tcap));
        fx.vcall(t64, 10, {I(num_tiles), I(packed), I(shape), I(count), I(0), I(tilings)});
        ga::XgPackedMipInfo tp{};
        CHECK(com::read_guest(packed, tp));
        CHECK(tp.num_standard_mips == 2 && tp.num_packed_mips == 8);
        CHECK(tp.num_tiles_for_packed_mips == 1 && tp.start_tile_index_in_overall_resource == 0);
        uint32_t ttiles = 0;
        CHECK(com::read_guest(num_tiles, ttiles));
        CHECK(ttiles == 6u * 32u);
        ga::XgSubresourceTiling m0{};
        ga::XgSubresourceTiling m1{};
        ga::XgSubresourceTiling m2{};
        ga::XgSubresourceTiling s1m0{};
        CHECK(com::read_guest(tilings, m0));
        CHECK(com::read_guest(tilings + 12, m1));
        CHECK(com::read_guest(tilings + 24, m2));
        CHECK(m0.width_in_tiles == 2 && m0.height_in_tiles == 2 && m0.start_tile_index_in_overall_resource == 2);
        CHECK(m1.width_in_tiles == 1 && m1.height_in_tiles == 1 && m1.start_tile_index_in_overall_resource == 1);
        CHECK(m2.start_tile_index_in_overall_resource == ga::kXgPackedTile);
        // Subresource 10 = slice 1, mip 0: one slice (6 tiles) further.
        uint32_t one = 1;
        CHECK(com::write_guest(count, one));
        fx.vcall(t64, 10, {I(num_tiles), I(packed), I(shape), I(count), I(10), I(tilings)});
        CHECK(com::read_guest(tilings, s1m0));
        CHECK(s1m0.start_tile_index_in_overall_resource == 8);
        CHECK(fx.vcall(t64, 1) == 0);
    }

    // GetResourceTiling for a 2:1 64KB_D texture: the standard mips end where GFX10 starts the
    // mip tail, not at the D3D12 packed-mip threshold. 1024x512 BC7, 11 mips: mip 2 (64x32
    // blocks) is below the D3D12 tile shape (64x64 blocks) but does not fit the GFX10 tail (32x64
    // blocks), so it has a block of its own and the tail (mips 3..10) is one more block: the
    // title streams mip 2 and the tail as two 64 KiB reads.
    {
        namespace gx = playgta6::gpu::gfx10;
        const uint64_t tdesc = xg_desc(3, 1024, 512, 1, 11, 98);
        CHECK(com::write_guest(tdesc + 0x2C, uint32_t{0x10A}));
        const uint64_t tout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
        const uint64_t t64 = load64(tout);
        uint32_t tcap = 16;
        CHECK(com::write_guest(count, tcap));
        fx.vcall(t64, 10, {I(num_tiles), I(packed), I(shape), I(count), I(0), I(tilings)});
        const gx::TextureLayoutDesc chain{98u, 1024u, 512u, 1u, 11u, 0x10Au, 0u};
        CHECK(!gx::mip_placement(chain, 2).in_tail && gx::mip_placement(chain, 3).in_tail);
        ga::XgPackedMipInfo tp{};
        CHECK(com::read_guest(packed, tp));
        CHECK(tp.num_standard_mips == 3 && tp.num_packed_mips == 8);
        CHECK(tp.num_tiles_for_packed_mips == 1 && tp.start_tile_index_in_overall_resource == 0);
        uint32_t ttiles = 0;
        CHECK(com::read_guest(num_tiles, ttiles));
        CHECK(ttiles == 8u + 2u + 1u + 1u);
        CHECK(uint64_t{ttiles} * 65536u == gx::surface_bytes(chain));
        for (uint32_t mip = 0; mip < 3; ++mip) {
            ga::XgSubresourceTiling st{};
            CHECK(com::read_guest(tilings + 12ull * mip, st));
            CHECK(st.start_tile_index_in_overall_resource == gx::mip_placement(chain, mip).macro_block_offset / 65536u);
        }
        ga::XgSubresourceTiling m2{};
        ga::XgSubresourceTiling m3{};
        CHECK(com::read_guest(tilings + 24, m2));
        CHECK(com::read_guest(tilings + 36, m3));
        CHECK(m2.width_in_tiles == 1 && m2.height_in_tiles == 1);
        CHECK(m3.start_tile_index_in_overall_resource == ga::kXgPackedTile);
        CHECK(fx.vcall(t64, 1) == 0);
    }

    // GetResourceTiling for the 4 KiB and 256 B modes: D3D12 tiled resources always have 64 KiB
    // tiles and the title sizes and maps them so, so the answer is the standard 64 KiB shape and
    // the D3D12 packed-mip rule (a mip at least one tile in every dimension is standard, the rest
    // one packed tail), identical to what a 64 KiB mode gets for the same shape. Tall / narrow
    // textures must not report 4 KiB-block counts (7+ standard mips).
    {
        struct Case { uint32_t w, h, mips, fmt, mode; };
        uint32_t checked = 0;
        for (const uint32_t mode : {0x101u, 0x105u}) {
            for (const Case c : {Case{256, 256, 9, 28, mode}, Case{128, 8192, 14, 28, mode}, Case{64, 4096, 13, 28, mode},
                                 Case{4096, 128, 13, 28, mode}, Case{512, 8192, 14, 71, mode}, Case{1000, 600, 3, 61, mode},
                                 Case{16, 16, 5, 28, mode}, Case{2048, 2048, 12, 10, mode}}) {
                const uint64_t tdesc = xg_desc(3, c.w, c.h, 1, static_cast<uint16_t>(c.mips), c.fmt);
                CHECK(com::write_guest(tdesc + 0x2C, c.mode));
                const uint64_t tout = fx.out_slot();
                CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
                const uint64_t t4 = load64(tout);
                const uint64_t tl = com::guest_alloc(16 * 12);
                CHECK(com::write_guest(count, uint32_t{16}));
                fx.vcall(t4, 10, {I(num_tiles), I(packed), I(shape), I(count), I(0), I(tl)});
                ga::XgTileShape sh{};
                ga::XgPackedMipInfo tp{};
                uint32_t ttiles = 0, n = 0;
                CHECK(com::read_guest(shape, sh) && com::read_guest(packed, tp));
                CHECK(com::read_guest(num_tiles, ttiles) && com::read_guest(count, n));
                // Standard 64 KiB shape (BC1: 512x256 texels, RGBA8 128x128, R8 256x256, RGBA16F 128x64).
                const uint32_t bytes = c.fmt == 71 ? 8u : c.fmt == 61 ? 1u : c.fmt == 10 ? 8u : 4u;
                const uint32_t wantw = c.fmt == 71 ? 512u : bytes == 1 ? 256u : bytes == 8 ? 128u : 128u;
                const uint32_t wanth = c.fmt == 71 ? 256u : bytes == 1 ? 256u : bytes == 8 ? 64u : 128u;
                CHECK(sh.width_in_texels == wantw && sh.height_in_texels == wanth && sh.depth_in_texels == 1);
                CHECK(n == c.mips && tp.num_standard_mips + tp.num_packed_mips == c.mips);
                uint32_t expect_std = 0;
                while (expect_std < c.mips && (c.w >> expect_std) >= wantw && (c.h >> expect_std) >= wanth) ++expect_std;
                CHECK(tp.num_standard_mips == expect_std);
                // Tall / narrow textures: standard mips are bounded by the smaller dimension.
                CHECK(tp.num_standard_mips <= 6);
                // Tiles: standard mips back to back from tile 0, then the packed tail; total = sum.
                uint32_t next = 0;
                for (uint32_t m = 0; m < tp.num_standard_mips; ++m) {
                    ga::XgSubresourceTiling st{};
                    CHECK(com::read_guest(tl + 12ull * m, st));
                    CHECK(st.start_tile_index_in_overall_resource == next);
                    CHECK(st.width_in_tiles == (std::max(1u, c.w >> m) + wantw - 1) / wantw);
                    CHECK(st.height_in_tiles == (std::max(1u, c.h >> m) + wanth - 1) / wanth);
                    next += st.width_in_tiles * st.height_in_tiles;
                }
                if (tp.num_packed_mips != 0) {
                    CHECK(tp.num_tiles_for_packed_mips >= 1 && tp.start_tile_index_in_overall_resource == next);
                    next += tp.num_tiles_for_packed_mips;
                    ga::XgSubresourceTiling pk{};
                    CHECK(com::read_guest(tl + 12ull * tp.num_standard_mips, pk));
                    CHECK(pk.start_tile_index_in_overall_resource == ga::kXgPackedTile);
                }
                CHECK(ttiles == next);
                CHECK(fx.vcall(t4, 1) == 0);
                ++checked;
            }
        }
        CHECK(checked == 16u);
    }

    // GetTexelElementOffsetBytes (slot 6): the GFX10 address of an element (the detiler's), plus
    // the slice's chain; bit offset 0; invalid plane / mip / coordinate -> UINT64_MAX.
    {
        namespace gx = playgta6::gpu::gfx10;
        const uint64_t tdesc = xg_desc(3, 512, 512, 2, 10, 98);
        CHECK(com::write_guest(tdesc + 0x2C, uint32_t{0x10A}));
        const uint64_t tout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
        const uint64_t tc = load64(tout);
        const gx::TextureLayoutDesc chain{98u, 512u, 512u, 1u, 10u, 0x10Au, 0u};
        const uint64_t chain_bytes = gx::surface_bytes(chain);
        const uint64_t bit = com::guest_alloc(4);
        CHECK(com::write_guest(bit, uint32_t{0xFFFFFFFFu}));
        for (const uint32_t mip : {0u, 1u, 3u}) {
            const uint64_t got = fx.vcall(tc, 6, {I(0), I(mip), I(3), I(5), I(1), I(0), I(bit)});
            CHECK(got == chain_bytes + gx::surface_element_offset(chain, mip, 3u, 5u, 0u));
        }
        uint32_t bits = 1;
        CHECK(com::read_guest(bit, bits) && bits == 0u);
        CHECK(fx.vcall(tc, 6, {I(0), I(0), I(0), I(0), I(0), I(0), I(0)}) == gx::surface_element_offset(chain, 0u, 0u, 0u, 0u));
        CHECK(fx.vcall(tc, 6, {I(1), I(0), I(0), I(0), I(0), I(0), I(0)}) == UINT64_MAX);    // plane
        CHECK(fx.vcall(tc, 6, {I(0), I(10), I(0), I(0), I(0), I(0), I(0)}) == UINT64_MAX);   // mip
        CHECK(fx.vcall(tc, 6, {I(0), I(0), I(128), I(0), I(0), I(0), I(0)}) == UINT64_MAX);  // x (128 blocks)
        CHECK(fx.vcall(tc, 6, {I(0), I(0), I(0), I(0), I(2), I(0), I(0)}) == UINT64_MAX);    // slice
        CHECK(fx.vcall(tc, 1) == 0);
    }

    // Depth/stencil (D16_UNORM_S8 under 4KB_S, 1000x600, 3 mips): two tiled planes, depth (2 B) then
    // stencil (1 B), each a GFX10 surface of its own. The header reports 2 planes, the total is the
    // allocation size, plane 1 starts at plane 0 size, mip offsets are plane-relative, the
    // element offsets and CopyIntoSubresource address the right plane.
    {
        namespace gx = playgta6::gpu::gfx10;
        const uint64_t dd = xg_desc(3, 1000, 600, 1, 3, 118);
        CHECK(com::write_guest(dd + 0x2C, uint32_t{0x105}));
        const uint64_t dout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(dd), I(dout)})) == 0);
        const uint64_t dc = load64(dout);
        const uint64_t dl = com::guest_alloc(ga::kXgResourceLayoutSize);
        CHECK(as_hr(fx.vcall(dc, 2, {I(dl)})) == 0);
        const std::vector<uint8_t> lb = guest_bytes(dl, ga::kXgResourceLayoutSize);
        const gx::TextureLayoutDesc dp{56u, 1000u, 600u, 1u, 3u, 0x105u, 0u};
        const gx::TextureLayoutDesc st{62u, 1000u, 600u, 1u, 3u, 0x105u, 0u};
        const uint64_t depth_bytes = gx::surface_bytes(dp);
        const uint64_t stencil_bytes = gx::surface_bytes(st);
        CHECK(depth_bytes > 0 && stencil_bytes > 0);
        uint64_t total = 0;
        uint32_t planes = 0;
        std::memcpy(&total, lb.data(), 8);
        std::memcpy(&planes, lb.data() + 0x14, 4);
        CHECK(planes == 2 && total == depth_bytes + stencil_bytes);
        for (uint32_t p = 0; p < 2; ++p) {
            const uint8_t* ph = lb.data() + ga::kXgLayoutPlaneOffset + p * ga::kXgLayoutPlaneSize;
            uint32_t usage = 0, bpe = 0;
            uint64_t size = 0, offset = 0;
            std::memcpy(&usage, ph, 4);
            std::memcpy(&bpe, ph + 4, 4);
            std::memcpy(&size, ph + 8, 8);
            std::memcpy(&offset, ph + 0x10, 8);
            CHECK(usage == p + 1 && bpe == (p == 0 ? 2u : 1u));
            CHECK(size == (p == 0 ? depth_bytes : stencil_bytes) && offset == (p == 0 ? 0u : depth_bytes));
            const gx::MipPlacement mp = gx::mip_placement(p == 0 ? dp : st, 1);
            ga::XgMipLayout m1{};
            std::memcpy(&m1, ph + ga::kXgPlaneMipOffset + ga::kXgMipLayoutSize, sizeof(m1));
            CHECK(m1.offset_bytes == mp.offset_bytes && m1.pitch_bytes == mp.pitch_elements * bpe);
        }
        CHECK(fx.vcall(dc, 6, {I(0), I(0), I(5), I(7), I(0), I(0), I(0)}) == gx::surface_element_offset(dp, 0, 5, 7, 0));
        CHECK(fx.vcall(dc, 6, {I(1), I(0), I(5), I(7), I(0), I(0), I(0)}) ==
              depth_bytes + gx::surface_element_offset(st, 0, 5, 7, 0));
        CHECK(fx.vcall(dc, 6, {I(2), I(0), I(0), I(0), I(0), I(0), I(0)}) == UINT64_MAX);
        // CopyIntoSubresource plane 1, mip 0: tight 1000x600 stencil bytes land at the stencil
        // plane addresses.
        std::vector<uint8_t> src(1000u * 600u);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>(i * 7u + 3u);
        }
        const uint64_t sva = com::guest_alloc(src.size());
        CHECK(com::write_guest(sva, src.data(), src.size()));
        const uint64_t dva = com::guest_alloc(total + 0x1000);
        CHECK(as_hr(fx.vcall(dc, 8, {I(dva), I(1), I(0), I(sva), I(1000), I(1000u * 600u)})) == 0);
        const std::vector<uint8_t> img = guest_bytes(dva, total);
        const uint64_t at = depth_bytes + gx::surface_element_offset(st, 0, 5, 7, 0);
        CHECK(img[at] == src[7u * 1000u + 5u]);
        CHECK(fx.vcall(dc, 1) == 0);
    }

    // An unsupported dimension fails.
    CHECK(as_hr(fx.dcall(create, {I(xg_desc(7, 16, 16, 1, 1, 28)), I(fx.out_slot())})) == com::E_INVALIDARG_HR);

    // A tiled swizzle mode (+0x2C = 0x100 | n): GetResourceLayout reports the GFX10 surface and
    // CopyIntoSubresource writes the GFX10 layout that the runtime's detiler reads back, per mip
    // (mip 1 of a 9-mip 256x256 RGBA8 sits where the GFX10 chain puts it), per array slice, for a
    // thick 3D surface and for 64KB_D. An unverified mode (64KB_R_X) keeps the linear answer.
    // Linear 0x100 (#678): the same placement, and the D3D12 allocation size for the same
    // description equals the XG total (one rule for allocation, XG and the upload's de-tiler).
    namespace gfx10 = playgta6::gpu::gfx10;
    namespace dg = playgta6::gpu::d3d12_guest;
    struct TiledCase {
        uint32_t dim, w, h, d, mips, format, bpe, mip, slice, swizzle;
    };
    for (const TiledCase& c : {TiledCase{3, 256, 256, 1, 9, 28, 4, 1, 0, 0x105}, TiledCase{3, 64, 64, 1, 1, 28, 4, 0, 0, 0x105},
                               TiledCase{4, 16, 16, 16, 1, 10, 8, 0, 0, 0x105}, TiledCase{4, 32, 16, 8, 6, 28, 4, 2, 0, 0x105}, TiledCase{3, 256, 256, 3, 2, 61, 1, 1, 2, 0x10A},
                               TiledCase{3, 512, 256, 1, 3, 71, 8, 0, 0, 0x10A}, TiledCase{3, 128, 72, 1, 7, 41, 4, 3, 0, 0x100},
                               TiledCase{3, 128, 72, 1, 7, 41, 4, 0, 0, 0x100}, TiledCase{3, 20, 6, 3, 3, 28, 4, 1, 2, 0x100},
                               TiledCase{4, 32, 32, 36, 1, 42, 4, 0, 0, 0x100}, TiledCase{3, 100, 60, 1, 5, 71, 8, 2, 0, 0x100},
                               TiledCase{2, 4096, 1, 1, 3, 41, 4, 2, 0, 0x100}}) {
        const uint64_t tdesc = xg_desc(c.dim, c.w, c.h, c.d, c.mips, c.format);
        CHECK(com::write_guest(tdesc + 0x2C, c.swizzle));
        const uint64_t tout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
        const uint64_t tcomp = load64(tout);
        const gfx10::FormatGeometry fg = gfx10::format_geometry(c.format);
        const uint32_t mw = std::max(1u, c.w >> c.mip), mh = std::max(1u, c.h >> c.mip);
        const uint32_t md = c.dim == 4 ? std::max(1u, c.d >> c.mip) : 1u;
        const uint32_t row = (mw + fg.block_width - 1) / fg.block_width * c.bpe;
        const uint32_t rows = (mh + fg.block_height - 1) / fg.block_height;
        std::vector<uint8_t> lin(size_t{row} * rows * md);
        for (size_t i = 0; i < lin.size(); ++i) {
            lin[i] = static_cast<uint8_t>(i * 7 + (i >> 9));
        }
        const uint64_t tsrc = com::guest_alloc(lin.size());
        CHECK(com::write_guest(tsrc, lin.data(), lin.size()));
        const gfx10::TextureLayoutDesc gd{c.format, c.w, c.h, c.dim == 4 ? c.d : 1u, c.mips, c.swizzle, 0};
        const size_t chain = gfx10::surface_bytes(gd);
        const uint32_t slices = c.dim != 4 ? c.d : 1u;
        CHECK(chain != 0);
        dg::GuestResourceDesc rd{};
        rd.Dimension = c.dim;
        rd.Width = c.w;
        rd.Height = c.h;
        rd.DepthOrArraySize = static_cast<uint16_t>(c.d);
        rd.MipLevels = static_cast<uint16_t>(c.mips);
        rd.Format = c.format;
        rd.SampleCount = 1;
        rd.Layout = c.swizzle;
        CHECK(dg::resource_size_estimate(rd) == chain * slices);

        const uint64_t tlayout = com::guest_alloc(ga::kXgResourceLayoutSize);
        CHECK(as_hr(fx.vcall(tcomp, 2, {I(tlayout)})) == 0);
        const std::vector<uint8_t> lb = guest_bytes(tlayout, ga::kXgResourceLayoutSize);
        uint64_t ttotal = 0;
        std::memcpy(&ttotal, lb.data(), 8);
        CHECK(ttotal == chain * slices);
        ga::XgMipLayout tm{};
        std::memcpy(&tm, lb.data() + ga::kXgLayoutPlaneOffset + ga::kXgPlaneMipOffset + c.mip * ga::kXgMipLayoutSize,
                    sizeof(tm));
        const gfx10::MipPlacement mp = gfx10::mip_placement(gd, c.mip);
        CHECK(tm.pitch_bytes == mp.pitch_elements * c.bpe && tm.offset_bytes == mp.offset_bytes);
        CHECK(tm.size_bytes == mp.size_bytes * slices && tm.slice_2d_size_bytes == mp.slice_bytes);

        const uint64_t tdst = com::guest_alloc(chain * slices + 0x10000);
        const uint32_t sub = c.slice * c.mips + c.mip;
        CHECK(as_hr(fx.vcall(tcomp, 8, {I(tdst), I(0), I(sub), I(tsrc), I(row), I(row * rows)})) == 0);
        const std::vector<uint8_t> written = guest_bytes(tdst + c.slice * chain, chain);
        std::vector<uint8_t> back;
        CHECK(gfx10::detile_from_surface(gd, c.mip, written.data(), written.size(), back).ok);
        CHECK(back == lin);
        const uint64_t tight_back = com::guest_alloc(lin.size());
        CHECK(as_hr(fx.vcall(tcomp, 9, {I(tight_back), I(0), I(sub), I(0), I(tdst), I(row), I(row * rows)})) == 0);
        CHECK(guest_bytes(tight_back, lin.size()) == lin);
        // CopyFromSubresource (slot 9) reads the same subresource back into linear rows with a
        // padded pitch (CopyInto then CopyFrom is the identity); padding bytes stay untouched.
        {
            const uint32_t pitch = row + 48;
            const uint32_t slice_pitch = pitch * rows + 64;
            const size_t out_len = size_t{slice_pitch} * md;
            const uint64_t tout_lin = com::guest_alloc(out_len);
            CHECK(com::write_guest(tout_lin, std::vector<uint8_t>(out_len, 0xCD).data(), out_len));
            CHECK(as_hr(fx.vcall(tcomp, 9, {I(tout_lin), I(0), I(sub), I(0), I(tdst), I(pitch), I(slice_pitch)})) == 0);
            const std::vector<uint8_t> got = guest_bytes(tout_lin, out_len);
            bool same = true;
            for (uint32_t z = 0; z < md; ++z) {
                for (uint32_t y = 0; y < rows; ++y) {
                    const uint8_t* g = got.data() + size_t{z} * slice_pitch + size_t{y} * pitch;
                    same = same && std::memcmp(g, lin.data() + (size_t{z} * rows + y) * row, row) == 0 && g[row] == 0xCD;
                }
            }
            CHECK(same);
            CHECK(as_hr(fx.vcall(tcomp, 9, {I(tout_lin), I(0), I(sub), I(0), I(tdst), I(row - 1), I(slice_pitch)})) ==
                  com::E_INVALIDARG_HR);
            CHECK(as_hr(fx.vcall(tcomp, 9, {I(tout_lin), I(0), I(sub), I(1), I(tdst), I(pitch), I(slice_pitch)})) ==
                  com::E_INVALIDARG_HR);
            CHECK(as_hr(fx.vcall(tcomp, 9, {I(tout_lin), I(0), I(c.mips * slices), I(0), I(tdst), I(pitch),
                                             I(slice_pitch)})) == com::E_INVALIDARG_HR);
            CHECK(as_hr(fx.vcall(tcomp, 9, {I(0), I(0), I(sub), I(0), I(tdst), I(pitch), I(slice_pitch)})) ==
                  com::E_POINTER_HR);
        }
        CHECK(fx.vcall(tcomp, 1) == 0);
    }
    // Slot 9 on the depth/stencil planes: each plane reads back what slot 8 wrote to it.
    {
        const uint64_t dd = xg_desc(3, 200, 120, 1, 2, 118);
        CHECK(com::write_guest(dd + 0x2C, uint32_t{0x105}));
        const uint64_t dout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(dd), I(dout)})) == 0);
        const uint64_t dc = load64(dout);
        const uint64_t dva = com::guest_alloc(0x40000);
        for (uint32_t p = 0; p < 2; ++p) {
            const uint32_t bpe = p == 0 ? 2u : 1u;
            const uint32_t mw = p == 0 ? 100u : 200u;  // plane 0 mip 1, plane 1 mip 0
            const uint32_t mh = p == 0 ? 60u : 120u;
            const uint32_t sub = p == 0 ? 1u : 0u;
            std::vector<uint8_t> lin(size_t{mw} * mh * bpe);
            for (size_t i = 0; i < lin.size(); ++i) {
                lin[i] = static_cast<uint8_t>(i * 11u + p);
            }
            const uint64_t sva = com::guest_alloc(lin.size());
            CHECK(com::write_guest(sva, lin.data(), lin.size()));
            CHECK(as_hr(fx.vcall(dc, 8, {I(dva), I(p), I(sub), I(sva), I(mw * bpe), I(lin.size())})) == 0);
            const uint64_t back = com::guest_alloc(lin.size());
            CHECK(as_hr(fx.vcall(dc, 9, {I(back), I(p), I(sub), I(0), I(dva), I(mw * bpe), I(lin.size())})) == 0);
            CHECK(guest_bytes(back, lin.size()) == lin);
        }
        CHECK(fx.vcall(dc, 1) == 0);
    }
    {
        const uint64_t rdesc = xg_desc(3, 256, 256, 1, 1, 28);
        const uint32_t rx = 0x11B;
        CHECK(com::write_guest(rdesc + 0x2C, rx));
        const uint64_t rout = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(rdesc), I(rout)})) == 0);
        const uint64_t rcomp = load64(rout);
        const uint64_t rlayout = com::guest_alloc(ga::kXgResourceLayoutSize);
        CHECK(as_hr(fx.vcall(rcomp, 2, {I(rlayout)})) == 0);
        ga::XgMipLayout rm{};
        std::memcpy(&rm, guest_bytes(rlayout, ga::kXgResourceLayoutSize).data() + ga::kXgLayoutPlaneOffset +
                             ga::kXgPlaneMipOffset, sizeof(rm));
        CHECK(rm.pitch_bytes == 1024 && rm.size_bytes == 256u * 1024u);
        // The linear answer round-trips through slots 8 and 9 too (host computer's rows).
        std::vector<uint8_t> lin(256u * 256u * 4u);
        for (size_t i = 0; i < lin.size(); ++i) {
            lin[i] = static_cast<uint8_t>(i * 5u + (i >> 11));
        }
        const uint64_t rsrc = com::guest_alloc(lin.size());
        CHECK(com::write_guest(rsrc, lin.data(), lin.size()));
        const uint64_t rres = com::guest_alloc(rm.size_bytes + 0x1000);
        CHECK(as_hr(fx.vcall(rcomp, 8, {I(rres), I(0), I(0), I(rsrc), I(1024), I(lin.size())})) == 0);
        const uint64_t rback = com::guest_alloc(lin.size());
        CHECK(as_hr(fx.vcall(rcomp, 9, {I(rback), I(0), I(0), I(0), I(rres), I(1024), I(lin.size())})) == 0);
        CHECK(guest_bytes(rback, lin.size()) == lin);
        CHECK(fx.vcall(rcomp, 1) == 0);
    }
}

void test_xg_selected_mip_spans() {
    Fixture fx;
    namespace gx = playgta6::gpu::gfx10;
    const uint64_t create = fx.export_address("xg_xs.dll", "XGCreateTextureComputer");
    uint32_t small_non_tail = 0;
    bool window_tested = false;
    for (const uint32_t format : {28u, 61u, 10u, 71u, 98u}) {
        for (const uint32_t mode : {0x100u, 0x101u, 0x102u, 0x105u, 0x106u, 0x109u, 0x10Au}) {
            for (const uint32_t width : {512u, 1003u}) {
                const uint32_t height = width == 512 ? 256 : 603;
                const uint32_t mips = 10;
                const uint32_t slices = format == 28 && mode == 0x105 ? 3 : 1;
                const uint32_t slice = slices - 1;
                const gx::TextureLayoutDesc td{format, width, height, 1, mips, mode, 0};
                const size_t chain = gx::surface_bytes(td);
                CHECK(chain != 0);
                const auto bytes = pattern_data(chain * slices);
                const uint64_t src = fx.arena.virtual_alloc(0, bytes.size(), os::kMemReserve | os::kMemCommit,
                                                            os::PageProtect::ReadWrite);
                CHECK(src != 0 && com::write_guest(src, bytes.data(), bytes.size()));
                const uint64_t desc = xg_desc(3, width, height, slices, mips, format);
                CHECK(com::write_guest(desc + 0x2C, mode));
                const uint64_t out = fx.out_slot();
                CHECK(as_hr(fx.dcall(create, {I(desc), I(out)})) == 0);
                const uint64_t comp = load64(out);
                const auto geometry = gx::format_geometry(format);
                for (uint32_t mip = 0; mip < mips; ++mip) {
                    const auto placement = gx::mip_placement(td, mip);
                    std::vector<uint8_t> expected;
                    CHECK(gx::detile_from_surface(td, mip, bytes.data() + slice * chain, chain, expected).ok);
                    const uint32_t row = (std::max(1u, width >> mip) + geometry.block_width - 1) /
                                         geometry.block_width * geometry.bytes_per_block;
                    const uint32_t rows = (std::max(1u, height >> mip) + geometry.block_height - 1) /
                                          geometry.block_height;
                    const uint32_t pitch = row + 13;
                    std::vector<uint8_t> pitched(size_t{pitch} * rows + 17, 0xCD);
                    for (uint32_t y = 0; y < rows; ++y) {
                        std::memcpy(pitched.data() + size_t{y} * pitch, expected.data() + size_t{y} * row, row);
                    }
                    const uint64_t dst = com::guest_alloc(pitched.size());
                    CHECK(com::write_guest(dst, std::vector<uint8_t>(pitched.size(), 0xCD).data(), pitched.size()));
                    CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(slice * mips + mip), I(0), I(src), I(pitch),
                                                     I(pitched.size())})) == 0);
                    CHECK(guest_bytes(dst, pitched.size()) == pitched);
                    if (mip > 0 && !placement.in_tail && placement.size_bytes <= 256 * 1024 &&
                        placement.size_bytes <= chain / 16) {
                        ++small_non_tail;
                        // Independent address implementations: explicit original pitch, then a
                        // standalone non-tail detile, must equal the complete-chain oracle.
                        auto standalone = td;
                        standalone.width = std::max(1u, width >> mip);
                        standalone.height = std::max(1u, height >> mip);
                        standalone.mip_levels = 1;
                        standalone.pitch_bytes = placement.pitch_elements * geometry.bytes_per_block;
                        std::vector<uint8_t> direct;
                        CHECK(gx::detile_subresource(standalone, 0,
                                  bytes.data() + slice * chain + placement.macro_block_offset,
                                  placement.size_bytes, direct).ok);
                        CHECK(direct == expected);
                        if (format == 28 && mode == 0x105 && width == 1003) {
                            if (!window_tested) {
                                namespace gw = playgta6::os::guest_window;
                                const uint64_t slots = (chain + gw::kSlotBytes - 1) / gw::kSlotBytes;
                                const uint64_t window_pages = fx.arena.virtual_alloc(0, (slots + 1) * gw::kSlotBytes,
                                    os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
                                CHECK(window_pages != 0);
                                gw::reset_for_testing();
                                gw::set_enabled(true);
                                for (uint64_t i = 0; i < slots; ++i) {
                                    CHECK(gw::map_slot(gw::kWindowBase + i * gw::kSlotBytes,
                                        fx.arena.translate(window_pages + (i == 0 ? 0 : i + 1) * gw::kSlotBytes)));
                                }
                                CHECK(com::write_guest(gw::kWindowBase, bytes.data() + slice * chain, chain));
                                CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(mip), I(0), I(gw::kWindowBase),
                                                                 I(pitch), I(pitched.size())})) == 0);
                                CHECK(guest_bytes(dst, pitched.size()) == pitched);
                                CHECK(gw::unmap_slot(gw::kWindowBase + (slots - 1) * gw::kSlotBytes));
                                CHECK(com::write_guest(dst, std::vector<uint8_t>(pitched.size(), 0xCD).data(), pitched.size()));
                                CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(mip), I(0), I(gw::kWindowBase),
                                                                 I(pitch), I(pitched.size())})) == com::E_INVALIDARG_HR);
                                CHECK(guest_bytes(dst, pitched.size()) == std::vector<uint8_t>(pitched.size(), 0xCD));
                                gw::reset_for_testing();
                                CHECK(fx.arena.release(window_pages));
                                {
                                    os::VirtualMemoryArena::DiagnosticReads diagnostic;
                                    CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(slice * mips + mip), I(0), I(src),
                                                                     I(pitch), I(pitched.size())})) == 0);
                                }
                                CHECK(guest_bytes(dst, pitched.size()) == pitched);
                                CHECK(fx.arena.protect(src, bytes.size(), os::PageProtect::ReadOnly));
                                CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(slice * mips + mip), I(0), I(src),
                                                                 I(pitch), I(pitched.size())})) == 0);
                                CHECK(guest_bytes(dst, pitched.size()) == pitched);
                                CHECK(fx.arena.protect(src, bytes.size(), os::PageProtect::ReadWrite));
                                window_tested = true;
                            }
                            // Source/destination overlap: the selected span is fully snapshotted
                            // before any guest writes, even when the output overwrites the chain.
                            const uint64_t selected_src = src + slice * chain;
                            CHECK(as_hr(fx.vcall(comp, 9, {I(selected_src), I(0), I(slice * mips + mip), I(0), I(src),
                                                             I(row), I(expected.size())})) == 0);
                            CHECK(guest_bytes(selected_src, expected.size()) == expected);
                            CHECK(com::write_guest(src, bytes.data(), bytes.size()));
                            // An unreadable page outside the selected span still rejects the call,
                            // preserving the original full-chain access-validation contract.
                            if (placement.macro_block_offset >= 4096) {
                                CHECK(fx.arena.decommit(selected_src, 4096));
                                CHECK(com::write_guest(dst, std::vector<uint8_t>(pitched.size(), 0xCD).data(), pitched.size()));
                                CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(slice * mips + mip), I(0), I(src), I(pitch),
                                                                 I(pitched.size())})) == com::E_INVALIDARG_HR);
                                CHECK(guest_bytes(dst, pitched.size()) == std::vector<uint8_t>(pitched.size(), 0xCD));
                                CHECK(fx.arena.commit(selected_src, 4096));
                                CHECK(com::write_guest(selected_src, bytes.data() + slice * chain, 4096));
                            }
                        }
                    }
                    com::guest_free(dst);
                }
                CHECK(fx.vcall(comp, 1) == 0);
                CHECK(fx.arena.release(src));
            }
        }
    }
    CHECK(small_non_tail > 50 && window_tested);
}

void test_xg_mip_span_thresholds() {
    Fixture fx;
    namespace gx = playgta6::gpu::gfx10;
    const uint64_t create = fx.export_address("xg_xs.dll", "XGCreateTextureComputer");
    struct Case { uint32_t w, h, mips, mip; uint64_t span; bool cap_ok, ratio_ok; };
    for (const Case c : {Case{4096, 4096, 13, 4, 256 * 1024, true, true},
                         Case{4096, 4096, 13, 3, 1024 * 1024, false, true},
                         Case{80, 196, 4, 2, 8192, true, true},
                         Case{80, 192, 4, 2, 8192, true, false}}) {
        const gx::TextureLayoutDesc td{28, c.w, c.h, 1, c.mips, 0x105, 0};
        const size_t chain = gx::surface_bytes(td);
        const auto p = gx::mip_placement(td, c.mip);
        CHECK(p.ok && !p.in_tail && p.size_bytes == c.span);
        CHECK((p.size_bytes <= 256 * 1024) == c.cap_ok);
        CHECK((p.size_bytes <= chain / 16) == c.ratio_ok);
        if (c.w == 80 && c.h == 196) CHECK(p.size_bytes * 16 == chain);
        const auto bytes = pattern_data(chain);
        std::vector<uint8_t> expected;
        CHECK(gx::detile_from_surface(td, c.mip, bytes.data(), bytes.size(), expected).ok);
        const uint64_t src = com::guest_alloc(chain), dst = com::guest_alloc(expected.size());
        CHECK(com::write_guest(src, bytes.data(), bytes.size()));
        const uint64_t desc = xg_desc(3, c.w, c.h, 1, c.mips, 28);
        CHECK(com::write_guest(desc + 0x2C, uint32_t{0x105}));
        const uint64_t out = fx.out_slot();
        CHECK(as_hr(fx.dcall(create, {I(desc), I(out)})) == 0);
        const uint64_t comp = load64(out);
        CHECK(as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(c.mip), I(0), I(src), I((c.w >> c.mip) * 4), I(expected.size())})) == 0);
        CHECK(guest_bytes(dst, expected.size()) == expected);
        CHECK(fx.vcall(comp, 1) == 0);
        com::guest_free(src);
        com::guest_free(dst);
    }
}

// AcpHalCreate: a guest object without an IUnknown prefix. Connect (0), submit (2), disconnect
// (1), release (5); commands outside a connection fail; slots 3/4 trap.
void test_acp_hal() {
    Fixture fx;
    const uint64_t create = fx.export_address("AcpHal.dll", "AcpHalCreate");
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(out)})) == 0);
    const uint64_t hal = load64(out);
    CHECK(hal != 0 && ga::acp_hal_state(hal).valid && !ga::acp_hal_state(hal).connected);

    const uint64_t payload = com::guest_alloc(4);
    CHECK(com::write_guest(payload, uint32_t{0xC0}));
    CHECK(as_hr(fx.vcall(hal, 2, {I(2), I(0xF0F0F0F0u), I(0xFFFFFFFFu), I(payload), I(0)})) < 0);  // not connected
    CHECK(as_hr(fx.vcall(hal, 0, {I(0x1000), I(0x1000)})) == 0);
    CHECK(ga::acp_hal_state(hal).connected);
    CHECK(as_hr(fx.vcall(hal, 2, {I(2), I(0xF0F0F0F0u), I(0xFFFFFFFFu), I(payload), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(hal, 2, {I(5), I(0xF6F6F6F6u), I(0xFFFFFFFFu), I(payload), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(hal, 2, {I(5), I(0xF6F6F6F6u), I(0xFFFFFFFFu), I(payload), I(0)})) == 0);
    CHECK(ga::acp_hal_state(hal).commands_2 == 1 && ga::acp_hal_state(hal).commands_5 == 2);
    CHECK(as_hr(fx.vcall(hal, 0, {I(0), I(0x1000)})) == com::E_INVALIDARG_HR);

    bool faulted = false;
    try {
        fx.vcall(hal, 3);
    } catch (const GuestFault& f) {
        faulted = f.info.kind == static_cast<uint32_t>(FaultKind::UnimplementedSlot);
    }
    CHECK(faulted);

    CHECK(as_hr(fx.vcall(hal, 1)) == 0);
    CHECK(!ga::acp_hal_state(hal).connected);
    CHECK(fx.vcall(hal, 5) == 0);  // the last reference
    CHECK(!ga::acp_hal_state(hal).valid);
    CHECK(as_hr(fx.dcall(create, {I(0)})) == com::E_POINTER_HR);
}

// R40: the AcpHal XMA context commands against 40 kind-4 contexts: 5 / 7 enable / disable one,
// 6 / 8 enable / disable by bitmask, 18 advances the output read offset modulo the block count.
void test_acp_hal_xma_commands() {
    Fixture fx;
    ga::reset_xma_commands();
    ga::set_xma_worker_allowed_for_tests(false);
    // The contexts AcpHalAllocateShapeContexts would hand out (its own test is in
    // test_xbox_middleware), here in the fixture's guest memory.
    const uint64_t contexts = com::guest_alloc(40 * 64);
    CHECK(contexts != 0);
    ga::set_xma_contexts_for_tests(contexts, 40);

    const uint64_t create = fx.export_address("AcpHal.dll", "AcpHalCreate");
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(out)})) == 0);
    const uint64_t hal = load64(out);
    CHECK(as_hr(fx.vcall(hal, 0, {I(0x1000), I(0x1000)})) == 0);
    const uint64_t payload = com::guest_alloc(16);
    auto submit = [&](uint32_t command, uint32_t w0, uint32_t w1) {
        const uint32_t words[2] = {w0, w1};
        CHECK(com::write_guest(payload, words, sizeof(words)));
        CHECK(as_hr(fx.vcall(hal, 2, {I(command), I(0xF6F6F6F6u), I(0xFFFFFFFFu), I(payload), I(0)})) == 0);
    };

    submit(5, 3, 0);
    CHECK(ga::xma_context_enabled(3) && !ga::xma_context_enabled(4));
    submit(5, 40, 0);  // out of range
    CHECK(ga::xma_command_stats().rejected == 1);
    submit(6, 0x5u, 1u << 1);  // contexts 0, 2 and 33
    CHECK(ga::xma_context_enabled(0) && ga::xma_context_enabled(2) && ga::xma_context_enabled(33));
    CHECK(ga::xma_command_stats().enabled_now == 4);
    submit(7, 3, 0);
    submit(8, 0x1u, 0);
    CHECK(!ga::xma_context_enabled(3) && !ga::xma_context_enabled(0) && ga::xma_context_enabled(2));
    CHECK(ga::xma_command_stats().enabled_now == 2);

    // Context 2: an output ring of 4 blocks, read offset 3; taking 2 blocks wraps to 1.
    const uint32_t d0 = 4u << 22;
    const uint32_t d9 = 0xABCD0000u | 3u;
    CHECK(com::write_guest(contexts + 2 * 64, d0));
    CHECK(com::write_guest(contexts + 2 * 64 + 0x24, d9));
    submit(18, 2, 2);
    CHECK(load32(contexts + 2 * 64 + 0x24) == (0xABCD0000u | 1u));
    CHECK(ga::xma_command_stats().read_advances == 1);
    const ga::XmaCommandStats st = ga::xma_command_stats();
    CHECK(st.enables == 1 && st.disables == 1 && st.mask_enables == 1 && st.mask_disables == 1);

    CHECK(as_hr(fx.vcall(hal, 1)) == 0);
    CHECK(fx.vcall(hal, 5) == 0);
    ga::set_xma_contexts_for_tests(0, 0);
    ga::reset_xma_commands();
}

// R40: an enabled XMA context is decoded into its output ring (silence until a WMA Pro decoder
// exists): the write block moves, "writable" drops when the ring is full, and command 18 re-arms
// it. Input / output buffers sit in a fake APU address space.
void test_acp_hal_xma_decode_worker() {
    Fixture fx;
    ga::reset_xma_commands();
    ga::set_xma_worker_allowed_for_tests(false);
    const uint64_t contexts = com::guest_alloc(2 * 64);
    CHECK(contexts != 0);
    ga::set_xma_contexts_for_tests(contexts, 2);

    // One packet: two frames of 3000 bits at the start of the payload, then padding.
    std::vector<uint8_t> input(2048, 0xFF);
    const uint32_t header = (2u << 26) | (0u << 11);
    input[0] = static_cast<uint8_t>(header >> 24);
    input[1] = static_cast<uint8_t>(header >> 16);
    input[2] = static_cast<uint8_t>(header >> 8);
    input[3] = static_cast<uint8_t>(header);
    auto put_length = [&](uint32_t bit, uint32_t len) {
        for (uint32_t j = 0; j < 15; ++j) {
            const uint32_t a = bit + j;
            const uint8_t m = static_cast<uint8_t>(0x80u >> (a % 8));
            input[a / 8] = ((len >> (14 - j)) & 1u) != 0 ? (input[a / 8] | m) : (input[a / 8] & ~m);
        }
    };
    put_length(32, 3000);
    put_length(32 + 3000, 3000);
    std::vector<uint8_t> output(4 * 256, 0x77);
    ga::set_xma_apu_map_for_tests([&](uint32_t apu, size_t bytes) -> uint8_t* {
        if (apu >= 0x1000 && apu + bytes <= 0x1000 + input.size()) {
            return input.data() + (apu - 0x1000);
        }
        if (apu >= 0x9000 && apu + bytes <= 0x9000 + output.size()) {
            return output.data() + (apu - 0x9000);
        }
        return nullptr;
    });
    uint32_t words[16] = {};
    words[0] = 1u | (1u << 20) | (4u << 22);  // 1 packet, input 0 valid, ring of 4 blocks
    words[1] = (3u << 27) | (1u << 31);       // 48 kHz mono, output writable
    words[5] = 0x1000;
    words[7] = 0x9000;
    const uint64_t ctx = contexts + 64;
    CHECK(com::write_guest(ctx, words, sizeof(words)));

    const uint64_t create = fx.export_address("AcpHal.dll", "AcpHalCreate");
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(out)})) == 0);
    const uint64_t hal = load64(out);
    CHECK(as_hr(fx.vcall(hal, 0, {I(0x1000), I(0x1000)})) == 0);
    const uint64_t payload = com::guest_alloc(16);
    auto submit = [&](uint32_t command, uint32_t w0, uint32_t w1) {
        const uint32_t p[2] = {w0, w1};
        CHECK(com::write_guest(payload, p, sizeof(p)));
        CHECK(as_hr(fx.vcall(hal, 2, {I(command), I(0xF6F6F6F6u), I(0xFFFFFFFFu), I(payload), I(0)})) == 0);
    };
    submit(5, 1, 0);
    ga::pump_xma_for_tests();
    // A frame is 512 mono samples = 4 blocks: the ring is full, write block back at the read block.
    uint32_t d0 = load32(ctx), d1 = load32(ctx + 4);
    CHECK((d0 >> 27) == 0 && (d1 >> 31) == 0);
    CHECK(output[0] == 0 && output[4 * 256 - 1] == 0);
    CHECK(ga::xma_command_stats().blocks_written == 4 && ga::xma_command_stats().frames == 1);

    submit(18, 1, 3);  // the title took 3 blocks
    CHECK((load32(ctx + 4) >> 31) == 1 && (load32(ctx + 0x24) & 0x1F) == 3);
    ga::pump_xma_for_tests();
    CHECK((load32(ctx) >> 27) == 3);
    CHECK(ga::xma_command_stats().blocks_written == 7);
    submit(18, 1, 4);
    ga::pump_xma_for_tests();
    // Both frames written (8 blocks); input 0 used up, then the "input ran out" error.
    const ga::XmaCommandStats st = ga::xma_command_stats();
    CHECK(st.blocks_written == 8 && st.frames == 2 && st.input_exhausted == 1);
    d0 = load32(ctx);
    const uint32_t d2 = load32(ctx + 8);
    CHECK(((d0 >> 20) & 1u) == 0 && ((d2 >> 26) & 0x1Fu) == 4 && (d2 >> 31) == 1);

    submit(7, 1, 0);
    CHECK(as_hr(fx.vcall(hal, 1)) == 0);
    CHECK(fx.vcall(hal, 5) == 0);
    ga::set_xma_apu_map_for_tests(nullptr);
    ga::set_xma_contexts_for_tests(0, 0);
    ga::reset_xma_commands();
}

// ---------------------------------------------------------------------------
// MMDevice: the default audio render endpoint
// ---------------------------------------------------------------------------

constexpr Guid kClsidMMDeviceEnumerator = com::make_guid("bcde0395-e52f-467c-8e3d-c4579291692e");
constexpr Guid kIidMMDeviceEnumerator = com::make_guid("a95664d2-9614-4f35-a746-de8db63617e6");
constexpr Guid kIidAudioClient = com::make_guid("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2");
constexpr Guid kIidAudioRenderClient = com::make_guid("f294acfc-3146-4483-a7bf-addca7c260e2");
constexpr Guid kIidAudioClock = com::make_guid("cd63314f-3fba-4a1b-812c-ef96358728e7");
constexpr Guid kIidSpatialAudioClient = com::make_guid("bbf8e066-aaaa-49be-9a4d-fd2a858ea27f");
constexpr Guid kIidSpatialStream = com::make_guid("bab5f473-b423-477b-85f5-b5a332a04153");
constexpr Guid kPkeyFormFactor = com::make_guid("1da5d803-d492-4edd-8c23-e0c0ffee7f0e");
constexpr Guid kPkeyFriendlyName = com::make_guid("a45c254e-df1c-4efd-8020-67d146a850e0");

// The audio objects hand out CoTaskMem strings and formats from the win32 process heap, which
// binds to the arena active at its first use for the rest of the process: the audio cases share
// one fixture whose arena the process heap is pointed at. The 10 ms period clock runs by hand.
struct AudioFixture : Fixture {
    AudioFixture() {
        win32::set_vmem_arena(&arena);
        ga::audio_engine_manual_clock(true);
    }
    ~AudioFixture() {
        ga::reset_audio_endpoint();
        win32::set_vmem_arena(nullptr);
    }
    void next_case() {
        ga::reset_audio_endpoint();
        ga::audio_engine_manual_clock(true);
    }

    uint64_t enumerator() {
        const uint64_t create = export_address("combase.dll", "CoCreateInstance");
        const uint64_t out = out_slot();
        CHECK(as_hr(dcall(create, {I(guid(kClsidMMDeviceEnumerator)), I(0), I(0x17),
                                   I(guid(kIidMMDeviceEnumerator)), I(out)})) == 0);
        return load64(out);
    }
    uint64_t default_endpoint(uint64_t enumerator) {
        const uint64_t out = out_slot();
        CHECK(as_hr(vcall(enumerator, 4, {I(0), I(0), I(out)})) == 0);  // eRender, eConsole
        return load64(out);
    }
    uint64_t activate(uint64_t device, const Guid& iid) {
        const uint64_t out = out_slot();
        CHECK(as_hr(vcall(device, 3, {I(guid(iid)), I(1), I(0), I(out)})) == 0);
        return load64(out);
    }
    std::u16string wide(uint64_t va) {
        std::u16string s;
        for (char16_t c = 0; va != 0 && com::read_guest(va + 2 * s.size(), c) && c != 0;) {
            s.push_back(c);
        }
        return s;
    }
};

// CoCreateInstance(CLSID_MMDeviceEnumerator) -> one active render endpoint, reachable through the
// collection, the default endpoint and its id; its property store has the form factor and name.
void mmdevice_enumerator_and_endpoint(AudioFixture& fx) {
    const uint64_t create = fx.export_address("combase.dll", "CoCreateInstance");
    const uint64_t out = fx.out_slot();
    const Guid unknown = com::make_guid("01234567-89ab-cdef-0123-456789abcdef");
    CHECK(as_hr(fx.dcall(create, {I(fx.guid(unknown)), I(0), I(1), I(fx.guid(kIidMMDeviceEnumerator)), I(out)})) ==
          static_cast<HResult>(0x80040154u));  // REGDB_E_CLASSNOTREG
    CHECK(load64(out) == 0);

    const uint64_t en = fx.enumerator();
    CHECK(en != 0);
    CHECK(as_hr(fx.vcall(en, 6, {I(com::guest_alloc(8))})) == 0);  // RegisterEndpointNotificationCallback

    // EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE): one endpoint; eCapture: none.
    CHECK(as_hr(fx.vcall(en, 3, {I(0), I(1), I(out)})) == 0);
    const uint64_t coll = load64(out);
    const uint64_t count = com::guest_alloc(4);
    CHECK(as_hr(fx.vcall(coll, 3, {I(count)})) == 0 && load32(count) == 1);
    CHECK(as_hr(fx.vcall(coll, 4, {I(1), I(out)})) == com::E_INVALIDARG_HR && load64(out) == 0);
    CHECK(as_hr(fx.vcall(coll, 4, {I(0), I(out)})) == 0);
    const uint64_t item = load64(out);
    CHECK(item != 0);
    CHECK(as_hr(fx.vcall(en, 3, {I(1), I(1), I(out)})) == 0);
    const uint64_t capture = load64(out);
    CHECK(as_hr(fx.vcall(capture, 3, {I(count)})) == 0 && load32(count) == 0);
    CHECK(as_hr(fx.vcall(en, 4, {I(1), I(0), I(out)})) == static_cast<HResult>(0x80070490u));  // no capture

    const uint64_t dev = fx.default_endpoint(en);
    CHECK(as_hr(fx.vcall(dev, 6, {I(count)})) == 0 && load32(count) == 1);  // DEVICE_STATE_ACTIVE
    CHECK(as_hr(fx.vcall(dev, 5, {I(out)})) == 0);  // GetId
    const uint64_t id = load64(out);
    CHECK(!fx.wide(id).empty());
    CHECK(as_hr(fx.vcall(item, 5, {I(out)})) == 0 && fx.wide(load64(out)) == fx.wide(id));
    pg6_win32_co_task_mem_free(load64(out));
    CHECK(as_hr(fx.vcall(en, 5, {I(id), I(out)})) == 0 && load64(out) != 0);  // GetDevice(id)
    CHECK(as_hr(fx.vcall(en, 5, {I(fx.wstr(u"{nope}")), I(out)})) == static_cast<HResult>(0x80070490u));
    pg6_win32_co_task_mem_free(id);

    // OpenPropertyStore(STGM_READ): FormFactor = Speakers (VT_UI4), FriendlyName (VT_LPWSTR).
    CHECK(as_hr(fx.vcall(dev, 4, {I(0), I(out)})) == 0);
    const uint64_t store = load64(out);
    const uint64_t key = com::guest_alloc(20);
    const uint64_t pv = com::guest_alloc(24);
    CHECK(com::write_guest(key, kPkeyFormFactor) && com::write_guest(key + 16, uint32_t{0}));
    CHECK(as_hr(fx.vcall(store, 5, {I(key), I(pv)})) == 0);
    CHECK((load32(pv) & 0xFFFF) == 19 && load32(pv + 8) == 1);
    CHECK(com::write_guest(key, kPkeyFriendlyName) && com::write_guest(key + 16, uint32_t{14}));
    CHECK(as_hr(fx.vcall(store, 5, {I(key), I(pv)})) == 0);
    CHECK((load32(pv) & 0xFFFF) == 31 && !fx.wide(load64(pv + 8)).empty());
    CHECK(pg6_win32_prop_variant_clear(com::guest_to_host(pv, 24)) == 0);

    for (const uint64_t o : {store, dev, item, capture, coll}) {
        fx.vcall(o, 2);
    }
    CHECK(fx.vcall(en, 2) == 0);  // the last reference
}

// IAudioClient: the shared mix format, event-driven Initialize, Start without an event fails,
// render-client buffers fill the padding and each period drains 480 frames and sets the event.
void audio_client_render_cycle(AudioFixture& fx) {
    std::vector<uint32_t> sink_frames;
    ga::set_audio_render_sink(
        [](void* user, uint32_t type, const float*, uint32_t frames, uint32_t channels, uint32_t rate) {
            CHECK(type == 0 && channels == 2 && rate == 48000);
            static_cast<std::vector<uint32_t>*>(user)->push_back(frames);
        },
        &sink_frames);
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t client = fx.activate(dev, kIidAudioClient);
    const uint64_t out = fx.out_slot();
    const uint64_t u32 = com::guest_alloc(8);

    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == static_cast<HResult>(0x88890001u));  // not initialized
    CHECK(as_hr(fx.vcall(client, 8, {I(out)})) == 0);  // GetMixFormat
    const uint64_t fmt = load64(out);
    CHECK((load32(fmt) & 0xFFFF) == 0xFFFE && (load32(fmt) >> 16) == 2 && load32(fmt + 4) == 48000);
    CHECK(as_hr(fx.vcall(client, 7, {I(0), I(fmt), I(out)})) == 0 && load64(out) == 0);  // IsFormatSupported
    {   // a 5.1 channel mask on the stereo format is not the endpoint's layout: S_FALSE + stereo closest
        const uint64_t bad = com::guest_alloc(40);
        uint8_t raw[40];
        CHECK(com::read_guest(fmt, raw, sizeof(raw)));
        const uint32_t mask51 = 0x3F;
        std::memcpy(raw + 20, &mask51, 4);
        CHECK(com::write_guest(bad, raw, sizeof(raw)));
        CHECK(as_hr(fx.vcall(client, 7, {I(0), I(bad), I(out)})) == 1);
        const uint64_t closest = load64(out);
        CHECK(closest != 0 && load32(closest + 20) == 0x3);
        pg6_win32_co_task_mem_free(closest);
    }
    const uint64_t periods = com::guest_alloc(16);
    CHECK(as_hr(fx.vcall(client, 9, {I(periods), I(periods + 8)})) == 0 && load64(periods) == 100000);

    // Initialize(shared, EVENTCALLBACK, 0, 0, mix format, NULL)
    CHECK(as_hr(fx.vcall(client, 3, {I(0), I(0x00040000u), I(0), I(0), I(fmt), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(client, 3, {I(0), I(0x00040000u), I(0), I(0), I(fmt), I(0)})) ==
          static_cast<HResult>(0x88890002u));
    pg6_win32_co_task_mem_free(fmt);
    CHECK(as_hr(fx.vcall(client, 4, {I(u32)})) == 0);
    const uint32_t buffer_frames = load32(u32);
    CHECK(buffer_frames >= 480);
    CHECK(as_hr(fx.vcall(client, 10)) == static_cast<HResult>(0x88890014u));  // no event handle yet
    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    CHECK(as_hr(fx.vcall(client, 13, {I(event)})) == 0);

    CHECK(as_hr(fx.vcall(client, 14, {I(fx.guid(kIidAudioRenderClient)), I(out)})) == 0);
    const uint64_t render = load64(out);
    CHECK(as_hr(fx.vcall(client, 14, {I(fx.guid(kIidAudioClock)), I(out)})) == 0);
    const uint64_t clock = load64(out);

    // Pre-fill the whole buffer, then start: every period plays 480 frames and sets the event.
    CHECK(as_hr(fx.vcall(render, 3, {I(buffer_frames + 1), I(out)})) == static_cast<HResult>(0x88890006u));
    CHECK(as_hr(fx.vcall(render, 3, {I(buffer_frames), I(out)})) == 0 && load64(out) != 0);
    CHECK(as_hr(fx.vcall(render, 4, {I(buffer_frames), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == buffer_frames);
    CHECK(as_hr(fx.vcall(client, 10)) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);
    ga::audio_engine_tick();
    CHECK(win32::WaitForSingleObject(event, 0) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == buffer_frames - 480);
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == buffer_frames);
    const uint64_t pos = com::guest_alloc(16);
    CHECK(as_hr(fx.vcall(clock, 4, {I(pos), I(pos + 8)})) == 0 && load64(pos) == 480 * 8);

    // Stop freezes the clock; Reset needs a stopped stream and empties it.
    CHECK(as_hr(fx.vcall(client, 12)) == static_cast<HResult>(0x88890005u));
    CHECK(as_hr(fx.vcall(client, 11)) == 0);
    ga::audio_engine_tick();
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == buffer_frames);
    CHECK(as_hr(fx.vcall(client, 12)) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == 0);

    CHECK(sink_frames.size() == 2 && sink_frames[0] == buffer_frames && sink_frames[1] == 480);
    CHECK(ga::audio_endpoint_stats().render_frames == buffer_frames + 480);
    for (const uint64_t o : {clock, render, client, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

// ISpatialAudioClient in the executable's sequence: format enumerator -> supported format ->
// ActivateSpatialAudioStream(VT_BLOB params with an event) -> per period Begin, static objects'
// GetBuffer, End; the event is set each period once the stream runs.
void spatial_audio_stream_cycle(AudioFixture& fx) {
    uint32_t sink_calls = 0;
    ga::set_audio_render_sink(
        [](void* user, uint32_t type, const float* pcm, uint32_t frames, uint32_t channels, uint32_t) {
            CHECK(type == 0x2 && channels == 1 && frames == 480 && pcm[7] == 0.25f);
            ++*static_cast<uint32_t*>(user);
        },
        &sink_calls);
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t sac = fx.activate(dev, kIidSpatialAudioClient);
    const uint64_t out = fx.out_slot();
    const uint64_t u32 = com::guest_alloc(8);

    CHECK(as_hr(fx.vcall(sac, 4, {I(u32)})) == 0 && load32(u32) != 0);  // native static mask
    CHECK(as_hr(fx.vcall(sac, 6, {I(out)})) == 0);
    const uint64_t formats = load64(out);
    CHECK(as_hr(fx.vcall(formats, 3, {I(u32)})) == 0 && load32(u32) >= 1);
    CHECK(as_hr(fx.vcall(formats, 4, {I(0), I(out)})) == 0);
    const uint64_t fmt = load64(out);
    CHECK(as_hr(fx.vcall(sac, 8, {I(fmt)})) == 0);  // IsAudioObjectFormatSupported
    CHECK(as_hr(fx.vcall(sac, 7, {I(fmt), I(u32)})) == 0 && load32(u32) == 480);

    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    const uint64_t params = com::guest_alloc(0x28);
    CHECK(com::write_guest(params, fmt));
    CHECK(com::write_guest(params + 8, uint32_t{0x6}));  // FrontLeft | FrontRight
    CHECK(com::write_guest(params + 20, uint32_t{6}));   // category
    CHECK(com::write_guest(params + 24, uint64_t{event}));
    const uint64_t pv = com::guest_alloc(24);
    CHECK(com::write_guest(pv, uint16_t{65}) && com::write_guest(pv + 8, uint32_t{0x28}) &&
          com::write_guest(pv + 16, params));
    CHECK(as_hr(fx.vcall(sac, 10, {I(pv), I(fx.guid(kIidSpatialStream)), I(out)})) == 0);
    const uint64_t stream = load64(out);
    CHECK(stream != 0);

    CHECK(as_hr(fx.vcall(stream, 5)) == 0);  // Start
    ga::audio_engine_tick();
    CHECK(win32::WaitForSingleObject(event, 0) == 0);

    const uint64_t frames = com::guest_alloc(8);
    uint64_t object = 0;
    for (int pass = 0; pass < 2; ++pass) {
        CHECK(as_hr(fx.vcall(stream, 8, {I(frames), I(frames + 4)})) == 0);  // Begin
        CHECK(load32(frames) == 0 && load32(frames + 4) == 480);
        if (pass == 0) {
            CHECK(as_hr(fx.vcall(stream, 10, {I(0x8), I(out)})) == com::E_INVALIDARG_HR);  // not in the mask
            CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == 0);
            object = load64(out);
            CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == com::E_INVALIDARG_HR);  // already active
        }
        const uint64_t buf = com::guest_alloc(16);
        CHECK(as_hr(fx.vcall(object, 3, {I(buf), I(buf + 8)})) == 0);
        CHECK(load64(buf) != 0 && load32(buf + 8) == 480 * 4);
        CHECK(com::write_guest(load64(buf) + 7 * 4, 0.25f));
        CHECK(as_hr(fx.vcall(stream, 9)) == 0);  // End
        if (pass == 1) {
            fx.vcall(object, 2);
        }
    }
    CHECK(as_hr(fx.vcall(stream, 9)) == static_cast<HResult>(0x88890007u));  // End without Begin
    CHECK(sink_calls == 2 && ga::audio_endpoint_stats().spatial_passes == 2);

    CHECK(as_hr(fx.vcall(stream, 6)) == 0);  // Stop: no more events
    ga::audio_engine_tick();
    CHECK(win32::WaitForSingleObject(event, 0) != 0);
    for (const uint64_t o : {stream, formats, sac, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

// ISpatialAudioObject::SetVolume scales the object's samples (render sink and stereo downmix),
// rejects values outside [0, 1], and the statistics count the non-zero buffers the title wrote.
void spatial_audio_object_volume(AudioFixture& fx) {
    static float seen = -1.0f;
    ga::set_audio_render_sink(
        [](void*, uint32_t, const float* pcm, uint32_t, uint32_t, uint32_t) { seen = pcm[7]; }, nullptr);
    static float left = -1.0f;
    static float right = -1.0f;
    ga::set_audio_stereo_sink(
        [](void*, const float* stereo, uint32_t frames, uint32_t) {
            CHECK(frames == 480);
            left = stereo[2 * 7];
            right = stereo[2 * 7 + 1];
        },
        nullptr);
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t sac = fx.activate(dev, kIidSpatialAudioClient);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.vcall(sac, 6, {I(out)})) == 0);
    const uint64_t formats = load64(out);
    CHECK(as_hr(fx.vcall(formats, 4, {I(0), I(out)})) == 0);
    const uint64_t fmt = load64(out);

    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    const uint64_t params = com::guest_alloc(0x28);
    CHECK(com::write_guest(params, fmt) && com::write_guest(params + 8, uint32_t{0x6}) &&
          com::write_guest(params + 20, uint32_t{6}) && com::write_guest(params + 24, uint64_t{event}));
    const uint64_t pv = com::guest_alloc(24);
    CHECK(com::write_guest(pv, uint16_t{65}) && com::write_guest(pv + 8, uint32_t{0x28}) &&
          com::write_guest(pv + 16, params));
    CHECK(as_hr(fx.vcall(sac, 10, {I(pv), I(fx.guid(kIidSpatialStream)), I(out)})) == 0);
    const uint64_t stream = load64(out);
    CHECK(as_hr(fx.vcall(stream, 5)) == 0);  // Start

    const uint64_t frames = com::guest_alloc(8);
    const uint64_t buf = com::guest_alloc(16);
    uint64_t object = 0;
    // pass: volume set before End, sample written, expected output
    struct Pass {
        float volume;
        float sample;
        float expected;
    };
    const Pass passes[] = {{1.0f, 0.0f, 0.0f}, {0.5f, 0.25f, 0.125f}, {0.0f, 0.25f, 0.0f}};
    for (const Pass& p : passes) {
        CHECK(as_hr(fx.vcall(stream, 8, {I(frames), I(frames + 4)})) == 0);  // Begin
        if (object == 0) {
            CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == 0);  // FrontLeft
            object = load64(out);
        }
        CHECK(as_hr(fx.vcall(object, 3, {I(buf), I(buf + 8)})) == 0);
        std::vector<float> zeros(480, 0.0f);
        CHECK(com::write_guest(load64(buf), zeros.data(), zeros.size() * sizeof(float)));
        CHECK(com::write_guest(load64(buf) + 7 * 4, p.sample));
        CHECK(as_hr(fx.vcall(object, 8, {F(p.volume)})) == 0);  // SetVolume
        CHECK(as_hr(fx.vcall(stream, 9)) == 0);                // End
        CHECK(seen == p.expected);
        ga::audio_engine_tick();
        CHECK(left == p.expected && right == 0.0f);
    }
    CHECK(as_hr(fx.vcall(object, 8, {F(1.5f)})) == com::E_INVALIDARG_HR);
    CHECK(as_hr(fx.vcall(object, 8, {F(-0.1f)})) == com::E_INVALIDARG_HR);
    const ga::AudioEndpointStats st = ga::audio_endpoint_stats();
    CHECK(st.spatial_passes == 3 && st.spatial_object_buffers == 3 && st.spatial_nonzero_buffers == 1);

    ga::set_audio_stereo_sink(nullptr, nullptr);
    for (const uint64_t o : {object, stream, formats, sac, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

// Drift-compensated AudioPacer: zero cumulative drift across jittered wakeups, smooth multi-quantum
// catch-up within kAudioMaxCatchupPeriods, and strict long-stall clamping without bursts.
void audio_pacer_drift_and_stall_bounds() {
    ga::AudioPacer pacer{};
    CHECK(pacer.step(0) == 0);
    CHECK(pacer.initialized && pacer.next_deadline_us == ga::kAudioPeriodUs);

    // Early / spurious wakeups before deadline emit 0 and leave the deadline untouched.
    CHECK(pacer.step(4000) == 0);
    CHECK(pacer.step(ga::kAudioPeriodUs - 1) == 0);
    CHECK(pacer.next_deadline_us == ga::kAudioPeriodUs);

    // 1,000 jittered wakeups (+0 .. +4000 us late): exact 100 Hz rate with zero cumulative drift.
    for (int64_t i = 1; i <= 1000; ++i) {
        const int64_t jitter_us = (i * 1733) % 4000;
        const int64_t now_us = i * ga::kAudioPeriodUs + jitter_us;
        CHECK(pacer.step(now_us) == 1);
    }
    CHECK(pacer.periods_emitted == 1000);
    CHECK(pacer.catchup_bursts == 0 && pacer.stalls_clamped == 0);
    CHECK(pacer.next_deadline_us == 1001 * ga::kAudioPeriodUs);

    // Moderate Emscripten pthread scheduling jitter (35 ms late = 4 periods due <= max):
    // catches up all 4 periods while staying phase-locked to the exact 10 ms wall-clock grid.
    const int64_t late_now = 1001 * ga::kAudioPeriodUs + 35000;
    CHECK(pacer.step(late_now) == ga::kAudioMaxCatchupPeriods);
    CHECK(pacer.next_deadline_us == 1005 * ga::kAudioPeriodUs);
    CHECK(pacer.catchup_bursts == 1 && pacer.stalls_clamped == 0);

    // Long stall (500 ms late, e.g. shader compile or tab switch): strictly clamped to
    // kAudioMaxCatchupPeriods (4 quanta = 40 ms) instead of bursting 50 quanta, and resets
    // next_deadline_us to now + 10 ms so normal cadence resumes immediately.
    const int64_t stall_now = pacer.next_deadline_us + 500000;
    CHECK(pacer.step(stall_now) == ga::kAudioMaxCatchupPeriods);
    CHECK(pacer.stalls_clamped == 1);
    CHECK(pacer.next_deadline_us == stall_now + ga::kAudioPeriodUs);
    CHECK(pacer.step(stall_now + ga::kAudioPeriodUs) == 1);
    CHECK(pacer.next_deadline_us == stall_now + 2 * ga::kAudioPeriodUs);
}

// Spatial stream catch-up: multi-period engine bursts credit pending_passes so auto-reset events do
// not coalesce and drop periods, and flush_pending drains all staged passes cleanly into the ring.
void spatial_audio_catchup_and_flush_backlog(AudioFixture& fx) {
    namespace ad = playgta6::os::audio_downmix;
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t sac = fx.activate(dev, kIidSpatialAudioClient);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.vcall(sac, 6, {I(out)})) == 0);
    const uint64_t formats = load64(out);
    CHECK(as_hr(fx.vcall(formats, 4, {I(0), I(out)})) == 0);
    const uint64_t fmt = load64(out);

    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    const uint64_t params = com::guest_alloc(0x28);
    CHECK(com::write_guest(params, fmt) && com::write_guest(params + 8, uint32_t{0x6}) &&
          com::write_guest(params + 20, uint32_t{6}) && com::write_guest(params + 24, uint64_t{event}));
    const uint64_t pv = com::guest_alloc(24);
    CHECK(com::write_guest(pv, uint16_t{65}) && com::write_guest(pv + 8, uint32_t{0x28}) &&
          com::write_guest(pv + 16, params));
    CHECK(as_hr(fx.vcall(sac, 10, {I(pv), I(fx.guid(kIidSpatialStream)), I(out)})) == 0);
    const uint64_t stream = load64(out);
    CHECK(as_hr(fx.vcall(stream, 5)) == 0);  // Start

    const uint64_t frames = com::guest_alloc(8);
    const uint64_t buf = com::guest_alloc(16);
    uint64_t object = 0;

    // Simulate a 30 ms jitter catch-up burst (3 periods at once): the auto-reset event must
    // re-signal after passes 0 and 1 so the guest renders all 3 passes with zero lost periods.
    ga::audio_engine_tick_periods(3);
    for (int pass = 0; pass < 3; ++pass) {
        CHECK(win32::WaitForSingleObject(event, 0) == 0);
        CHECK(as_hr(fx.vcall(stream, 8, {I(frames), I(frames + 4)})) == 0);  // Begin
        if (object == 0) {
            CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == 0);  // FrontLeft
            object = load64(out);
        }
        CHECK(as_hr(fx.vcall(object, 3, {I(buf), I(buf + 8)})) == 0);
        std::vector<float> samples(480, 0.1f * static_cast<float>(pass + 1));
        CHECK(com::write_guest(load64(buf), samples.data(), samples.size() * sizeof(float)));
        CHECK(as_hr(fx.vcall(stream, 9)) == 0);  // End (re-signals event while credits remain)
    }
    // After consuming all 3 catch-up passes, the auto-reset event is no longer signaled.
    CHECK(win32::WaitForSingleObject(event, 0) != 0);
    CHECK(ad::staged_frames() == 3 * 480);

    // One engine tick drains all 3 staged catch-up periods into playgta6_audio_ring without
    // leaving frames permanently stranded in staging.
    ga::audio_engine_tick();
    CHECK(ad::staged_frames() == 0);
    CHECK(ad::ring_readable(ad::runtime_ring()) == 3 * 480 * 2);
    std::vector<float> pcm(3 * 480 * 2);
    CHECK(ad::ring_pop(ad::runtime_ring(), pcm.data(), pcm.size()) == pcm.size());
    CHECK(std::fabs(pcm[0] - 0.1f) < 1e-5f && pcm[1] == 0.0f);
    CHECK(std::fabs(pcm[480 * 2] - 0.2f) < 1e-5f && pcm[480 * 2 + 1] == 0.0f);
    CHECK(std::fabs(pcm[960 * 2] - 0.3f) < 1e-5f && pcm[960 * 2 + 1] == 0.0f);

    // Oversized tick_periods(10) clamps credits to kAudioMaxCatchupPeriods (4), and Stop clears
    // any remaining credits so EndUpdatingAudioObjects never re-signals after Stop.
    CHECK(win32::WaitForSingleObject(event, 0) == 0);  // clear the signal from the flush tick above
    ga::audio_engine_tick_periods(10);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);
    CHECK(as_hr(fx.vcall(stream, 8, {I(frames), I(frames + 4)})) == 0);
    CHECK(as_hr(fx.vcall(stream, 6)) == 0);  // Stop clears pending_passes
    CHECK(as_hr(fx.vcall(stream, 9)) == 0);  // End must not re-signal a stopped stream
    CHECK(win32::WaitForSingleObject(event, 0) != 0);

    for (const uint64_t o : {object, stream, formats, sac, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

// IAudioClient underrun recovery and silent buffer continuity: after a long stall moves the play
// cursor past written_, ReleaseBuffer snaps forward so padding recovers immediately, and
// AUDCLNT_BUFFERFLAGS_SILENT pushes zero frames to keep the 48 kHz PCM ring unbroken.
void audio_client_underrun_recovery_and_silent_release(AudioFixture& fx) {
    namespace ad = playgta6::os::audio_downmix;
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t client = fx.activate(dev, kIidAudioClient);
    const uint64_t out = fx.out_slot();
    const uint64_t u32 = com::guest_alloc(8);

    CHECK(as_hr(fx.vcall(client, 8, {I(out)})) == 0);  // GetMixFormat
    const uint64_t fmt = load64(out);
    CHECK(as_hr(fx.vcall(client, 3, {I(0), I(0), I(0), I(0), I(fmt), I(0)})) == 0);
    pg6_win32_co_task_mem_free(fmt);
    CHECK(as_hr(fx.vcall(client, 14, {I(fx.guid(kIidAudioRenderClient)), I(out)})) == 0);
    const uint64_t render = load64(out);

    // Pre-fill 480 frames and start.
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    std::vector<float> tone(480 * 2, 0.25f);
    CHECK(com::write_guest(load64(out), tone.data(), tone.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(client, 10)) == 0);  // Start

    // Advance 6 periods (2880 frames) without writing -> deep underrun (played >> written).
    ga::audio_engine_tick_periods(4);
    ga::audio_engine_tick_periods(2);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == 0);

    // Drain initial 480 frames from ring.
    std::vector<float> drain(480 * 2);
    CHECK(ad::ring_pop(ad::runtime_ring(), drain.data(), drain.size()) == drain.size());

    // Release 480 new frames: padding must immediately be 480 (not stuck at 0 behind played).
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    CHECK(com::write_guest(load64(out), tone.data(), tone.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0)})) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == 480);

    // Release 480 silent frames (AUDCLNT_BUFFERFLAGS_SILENT = 0x2): keeps continuous PCM in ring.
    const uint64_t nz_before = ga::audio_endpoint_stats().render_nonzero_frames;
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0x2)})) == 0);
    CHECK(ga::audio_endpoint_stats().render_silent_releases == 1);
    CHECK(ga::audio_endpoint_stats().render_nonzero_frames == nz_before);

    // One tick flushes both the 480 tone frames and the 480 silent frames smoothly.
    ga::audio_engine_tick();
    std::vector<float> both(960 * 2);
    CHECK(ad::ring_pop(ad::runtime_ring(), both.data(), both.size()) == both.size());
    CHECK(std::fabs(both[0] - 0.25f) < 1e-5f && std::fabs(both[959] - 0.25f) < 1e-5f);
    CHECK(both[960] == 0.0f && both[1919] == 0.0f);

    for (const uint64_t o : {render, client, dev}) {
        fx.vcall(o, 2);
    }
}

// Event-driven IAudioClient multi-period catch-up: when jitter causes 3 periods to tick at once,
// ReleaseBuffer(480) re-signals the auto-reset event while buffer room & catch-up credits remain,
// ReleaseBuffer(960) consumes 2 period credits without spurious re-signaling, full buffer suppresses
// re-signaling, and Stop clears remaining catch-up credits.
void audio_client_event_catchup_and_multi_period_release(AudioFixture& fx) {
    namespace ad = playgta6::os::audio_downmix;
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t client = fx.activate(dev, kIidAudioClient);
    const uint64_t out = fx.out_slot();
    const uint64_t u32 = com::guest_alloc(8);

    CHECK(as_hr(fx.vcall(client, 8, {I(out)})) == 0);  // GetMixFormat
    const uint64_t fmt = load64(out);
    // Initialize(shared, EVENTCALLBACK, 0, 0, mix format, NULL)
    CHECK(as_hr(fx.vcall(client, 3, {I(0), I(0x00040000u), I(0), I(0), I(fmt), I(0)})) == 0);
    pg6_win32_co_task_mem_free(fmt);
    CHECK(as_hr(fx.vcall(client, 4, {I(u32)})) == 0);
    const uint32_t buffer_frames = load32(u32);
    CHECK(buffer_frames == 960);

    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    CHECK(as_hr(fx.vcall(client, 13, {I(event)})) == 0);  // SetEventHandle
    CHECK(as_hr(fx.vcall(client, 14, {I(fx.guid(kIidAudioRenderClient)), I(out)})) == 0);
    const uint64_t render = load64(out);
    CHECK(as_hr(fx.vcall(client, 10)) == 0);  // Start

    // Simulate a 30 ms jitter burst (3 periods due at once).
    ga::audio_engine_tick_periods(3);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);

    // Pass 0 writes 480 frames (1 period): 2 catch-up credits remain and padding (480) < 960,
    // so ReleaseBuffer immediately re-signals the auto-reset event for the next catch-up pass.
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    std::vector<float> p0(480 * 2, 0.15f);
    CHECK(com::write_guest(load64(out), p0.data(), p0.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0)})) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);

    // Pass 1 writes 480 more frames: padding reaches buffer_frames (960), so even though 1 catch-up
    // credit remains, the full-buffer guard suppresses re-signaling until playout frees room.
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    std::vector<float> p1(480 * 2, 0.35f);
    CHECK(com::write_guest(load64(out), p1.data(), p1.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0)})) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);

    // One engine tick flushes both staged periods (960 frames) bit-exact into playgta6_audio_ring.
    ga::audio_engine_tick();
    CHECK(win32::WaitForSingleObject(event, 0) == 0);  // clear signal from flush tick
    std::vector<float> pcm(960 * 2);
    CHECK(ad::ring_pop(ad::runtime_ring(), pcm.data(), pcm.size()) == pcm.size());
    CHECK(std::fabs(pcm[0] - 0.15f) < 1e-5f && std::fabs(pcm[480 * 2 - 1] - 0.15f) < 1e-5f);
    CHECK(std::fabs(pcm[480 * 2] - 0.35f) < 1e-5f && std::fabs(pcm[960 * 2 - 1] - 0.35f) < 1e-5f);

    // Multi-period ReleaseBuffer(960): advance 2 periods so padding is 0 and 2 credits are pending,
    // then ReleaseBuffer(960) consumes both period credits cleanly without spurious re-signaling.
    ga::audio_engine_tick_periods(2);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);
    CHECK(as_hr(fx.vcall(client, 6, {I(u32)})) == 0 && load32(u32) == 0);
    CHECK(as_hr(fx.vcall(render, 3, {I(960), I(out)})) == 0);
    std::vector<float> p2(960 * 2, 0.5f);
    CHECK(com::write_guest(load64(out), p2.data(), p2.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(render, 4, {I(960), I(0)})) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);

    ga::audio_engine_tick();
    CHECK(win32::WaitForSingleObject(event, 0) == 0);
    CHECK(ad::ring_pop(ad::runtime_ring(), pcm.data(), pcm.size()) == pcm.size());
    CHECK(std::fabs(pcm[0] - 0.5f) < 1e-5f && std::fabs(pcm[960 * 2 - 1] - 0.5f) < 1e-5f);

    // Stop clears remaining credits so ReleaseBuffer on a stopped client never re-signals.
    ga::audio_engine_tick_periods(3);
    CHECK(win32::WaitForSingleObject(event, 0) == 0);
    CHECK(as_hr(fx.vcall(client, 11)) == 0);  // Stop
    CHECK(as_hr(fx.vcall(client, 12)) == 0);  // Reset
    CHECK(as_hr(fx.vcall(render, 3, {I(480), I(out)})) == 0);
    CHECK(as_hr(fx.vcall(render, 4, {I(480), I(0x2)})) == 0);
    CHECK(win32::WaitForSingleObject(event, 0) != 0);

    for (const uint64_t o : {render, client, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

void test_mmdevice() {
    audio_pacer_drift_and_stall_bounds();
    AudioFixture fx;
    mmdevice_enumerator_and_endpoint(fx);
    fx.next_case();
    audio_client_render_cycle(fx);
    fx.next_case();
    spatial_audio_stream_cycle(fx);
    fx.next_case();
    spatial_audio_object_volume(fx);
    fx.next_case();
    spatial_audio_catchup_and_flush_backlog(fx);
    fx.next_case();
    audio_client_underrun_recovery_and_silent_release(fx);
    fx.next_case();
    audio_client_event_catchup_and_multi_period_release(fx);
}

// chad.dll XDsp in the executable's call shapes: connect hands out an opaque handle, activation
// fails (no DSP) and clears both outputs, commands are accepted, disconnect forgets the handle.
void test_xdsp() {
    Fixture fx;
    const uint64_t connect = fx.export_address("chad.dll", "XDspConnectWithMaximumStreamLimit");
    const uint64_t activate = fx.export_address("chad.dll", "XDspActivate");
    const uint64_t deactivate = fx.export_address("chad.dll", "XDspDeactivate");
    const uint64_t disconnect = fx.export_address("chad.dll", "XDspDisconnect");
    const uint64_t submit = fx.export_address("chad.dll", "XDspSubmitCommand");
    const uint64_t memory = com::guest_alloc(0x1000);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(memory), I(0x1000), I(8), I(0x80), I(1), I(out)})) == 0);
    const uint64_t handle = load64(out);
    CHECK(handle != 0 && ga::xdsp_stats().connections == 1);
    CHECK(as_hr(fx.dcall(connect, {I(0), I(0x1000), I(8), I(0x80), I(1), I(out)})) == com::E_INVALIDARG_HR);
    CHECK(load64(out) == 0);

    const uint64_t out_a = fx.out_slot();
    const uint64_t out_b = fx.out_slot();
    CHECK(com::write_guest(out_a, uint64_t{0x77}) && com::write_guest(out_b, uint64_t{0x77}));
    const uint64_t params = com::guest_alloc(0x20);
    CHECK(as_hr(fx.dcall(activate, {I(handle), I(params), I(out_a), I(out_b)})) == com::E_NOTIMPL_HR);
    CHECK(load64(out_a) == 0 && load64(out_b) == 0);
    CHECK(as_hr(fx.dcall(activate, {I(0x1234), I(params), I(out_a), I(out_b)})) == com::E_INVALIDARG_HR);

    const uint64_t command = com::guest_alloc(0x40);
    CHECK(as_hr(fx.dcall(submit, {I(handle), I(command)})) == 0);
    CHECK(as_hr(fx.dcall(submit, {I(handle), I(0)})) == com::E_INVALIDARG_HR);
    CHECK(as_hr(fx.dcall(submit, {I(0x1234), I(command)})) == com::E_INVALIDARG_HR);
    CHECK(ga::xdsp_stats().commands == 1);

    CHECK(as_hr(fx.dcall(deactivate, {I(0)})) == 0);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
    CHECK(ga::xdsp_stats().connections == 0);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == com::E_INVALIDARG_HR);
}

// xapu.dll in the executable's call shapes: commands 1, 2 and 5 are acknowledged with a result
// {type, voice index} in order; other types get none; the count is returned directly.
void test_xapu() {
    Fixture fx;
    const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
    const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
    const uint64_t count = fx.export_address("xapu.dll", "XApuGetResultCount");
    const uint64_t dequeue = fx.export_address("xapu.dll", "XApuDequeueResult");
    const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");
    const uint64_t params = com::guest_alloc(0x18);
    const uint64_t p2 = com::guest_alloc(0x10);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(params), I(p2), I(out)})) == 0);
    const uint64_t handle = load64(out);
    CHECK(handle != 0);
    // The second argument receives the shared voice memory: 128 input slots of 0x280 bytes,
    // then 128 output slots of 0x1E00 bytes, zeroed.
    const uint64_t shared = load64(p2);
    CHECK(shared != 0);
    CHECK(load64(shared) == 0 && load64(shared + 0x14000 + 0x7F * 0x1E00 + 0x1DF8) == 0);
    CHECK(as_hr(fx.dcall(connect, {I(params), I(0), I(fx.out_slot())})) == com::E_INVALIDARG_HR);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 0);

    auto command = [&](uint32_t type, uint32_t voice) {
        const uint64_t c = com::guest_alloc(0x40);
        const uint32_t head[2] = {type, voice};
        CHECK(com::write_guest(c, head, sizeof(head)));
        CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);
    };
    command(5, 7);
    command(9, 3);  // unknown type: still acknowledged
    command(2, 7);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 3);
    const uint64_t result = com::guest_alloc(0x38);
    CHECK(com::write_guest(result + 0x30, uint64_t{~0ull}));
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
    CHECK(load32(result) == 5 && load32(result + 4) == 7 && load64(result + 0x30) == 0);
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
    CHECK(load32(result) == 9 && load32(result + 4) == 3);
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
    CHECK(load32(result) == 2 && load32(result + 4) == 7);
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) < 0);  // empty
    CHECK(ga::xapu_stats().commands == 3 && ga::xapu_stats().pending_results == 0);
    // Per-type census: the unknown type 9 is counted as unhandled and posts nothing.
    const ga::XApuStats census = ga::xapu_stats();
    CHECK(census.type5_commands == 1 && census.type2_commands == 1 && census.type1_commands == 0);
    CHECK(census.unhandled_commands == 1 && census.results_posted == 3 && census.type3_results == 0);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 0);
}

// Connect parameters {process, streams, commands per stream, memory bytes, frames, options} (os/xapu_connect.h): a result event in
// the second qword of the output struct (set for every result), the requested memory size, and
// queue-full past streams * commands outstanding results.
void test_xapu_connect_params() {
    Fixture fx;
    const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
    const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
    const uint64_t dequeue = fx.export_address("xapu.dll", "XApuDequeueResult");
    const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");
    const uint64_t params = com::guest_alloc(0x18);
    const uint32_t words[6] = {1, 1, 3, 0x400000, 0, 8};
    CHECK(com::write_guest(params, words, sizeof(words)));
    const uint64_t p2 = com::guest_alloc(0x10);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(params), I(p2), I(out)})) == 0);
    const uint64_t handle = load64(out);
    const uint64_t shared = load64(p2);
    const uint64_t event = load64(p2 + 8);
    CHECK(handle != 0 && shared != 0 && event != 0);
    // The requested 4 MiB is allocated and zeroed.
    CHECK(load64(shared + 0x400000 - 8) == 0);
    namespace w32 = playgta6::os::win32;
    CHECK(w32::WaitForSingleObject(static_cast<w32::Handle>(event), 0) != 0);  // not signalled yet
    const uint64_t c = com::guest_alloc(0x40);
    auto send = [&](uint32_t type, uint32_t voice) {
        const uint32_t head[2] = {type, voice};
        CHECK(com::write_guest(c, head, sizeof(head)));
        return as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)}));
    };
    CHECK(send(4, 1) == 0);  // reset-style type without a model: still a result and a wake-up
    CHECK(w32::WaitForSingleObject(static_cast<w32::Handle>(event), 0) == 0);
    CHECK(w32::WaitForSingleObject(static_cast<w32::Handle>(event), 0) != 0);  // auto-reset
    CHECK(send(1, 2) == 0 && send(5, 2) == 0);
    CHECK(send(2, 2) < 0);  // 3 outstanding: queue full
    const uint64_t result = com::guest_alloc(0x38);
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0 && load32(result) == 4);
    CHECK(send(2, 2) == 0);  // room again
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);

    // Zero parameters keep the fixed layout and no event.
    const uint64_t zero = com::guest_alloc(0x18);
    const uint64_t q2 = com::guest_alloc(0x10);
    CHECK(as_hr(fx.dcall(connect, {I(zero), I(q2), I(fx.out_slot())})) == 0);
    CHECK(load64(q2) != 0 && load64(q2 + 8) == 0);
}

// O36: a title that never dequeues cannot grow the result queue without limit.
void test_xapu_bounded_queue() {
    Fixture fx;
    const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
    const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
    const uint64_t count = fx.export_address("xapu.dll", "XApuGetResultCount");
    const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");
    const uint64_t params = com::guest_alloc(0x18);
    const uint64_t p2 = com::guest_alloc(0x10);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(params), I(p2), I(out)})) == 0);
    const uint64_t handle = load64(out);
    const uint64_t c = com::guest_alloc(0x40);
    for (uint32_t n = 0; n < 20000; ++n) {
        const uint32_t head[2] = {5, n & 0x7F};
        CHECK(com::write_guest(c, head, sizeof(head)));
        CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);
        CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) <= 4096);
    }
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 4096);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
}

bool xapu_opus_available() { return playgta6::os::xapu_opus::available(); }

// Synthetic Opus packets: `count` 20 ms frames of a 440 Hz sine at 48 kHz, encoded here (no game
// data). Without libopus the packets are placeholders (the model then writes silence).
std::vector<std::vector<uint8_t>> sine_opus_packets(int channels, int count) {
    std::vector<std::vector<uint8_t>> packets;
#if defined(PLAYGTA6_HAVE_OPUS)
    int error = 0;
    OpusEncoder* enc = opus_encoder_create(48000, channels, OPUS_APPLICATION_AUDIO, &error);
    CHECK(enc != nullptr && error == OPUS_OK);
    std::vector<float> pcm(960 * channels);
    for (int f = 0; f < count; ++f) {
        for (int i = 0; i < 960; ++i) {
            const float v = 0.5f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(f * 960 + i) / 48000.0f);
            for (int c = 0; c < channels; ++c) {
                pcm[i * channels + c] = v;
            }
        }
        std::vector<uint8_t> packet(0x280);
        const int n = opus_encode_float(enc, pcm.data(), 960, packet.data(), static_cast<opus_int32>(packet.size()));
        CHECK(n > 0);
        packet.resize(n > 0 ? n : 1);
        packets.push_back(std::move(packet));
    }
    opus_encoder_destroy(enc);
#else
    for (int f = 0; f < count; ++f) {
        packets.push_back({0xFC, 0xFF, 0xFE});
    }
#endif
    return packets;
}

// Command 3 in the title's layout (0x144F20AD0): an Opus packet in a voice's input slot decodes to
// float32 in its output slot, and the result {3, voice, ..., +0x34 bytes} is queued in order with
// the acknowledgements; +0x20 drops frames from the start; a bad packet posts 0 bytes.
void test_xapu_decode() {
    Fixture fx;
    const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
    const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
    const uint64_t count = fx.export_address("xapu.dll", "XApuGetResultCount");
    const uint64_t dequeue = fx.export_address("xapu.dll", "XApuDequeueResult");
    const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");
    const uint64_t params = com::guest_alloc(0x18);
    const uint64_t p2 = com::guest_alloc(0x10);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(params), I(p2), I(out)})) == 0);
    const uint64_t handle = load64(out);
    const uint64_t shared = load64(p2);
    const ga::XApuStats before = ga::xapu_stats();

    const uint64_t c = com::guest_alloc(0x40);
    const uint64_t result = com::guest_alloc(0x38);
    auto submit = [&](uint32_t type, uint32_t voice) {
        const uint32_t head[2] = {type, voice};
        CHECK(com::write_guest(c, head, sizeof(head)));
        CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);
    };
    // Mirrors 0x144F20AD0: packet copied into input slot `slot`, output in output slot `slot`.
    auto decode = [&](uint32_t voice, uint32_t slot, uint32_t channels, const std::vector<uint8_t>& packet,
                      uint32_t skip) {
        uint8_t cmd[0x40] = {};
        const uint32_t type = 3;
        const float rate = 48000.0f;
        const uint32_t frames = 0x3C0;
        const uint32_t bytes = static_cast<uint32_t>(packet.size());
        const uint64_t input = shared + uint64_t{slot} * 0x280;
        const uint32_t capacity = channels * 0xF00;
        const uint64_t output = shared + 0x14000 + uint64_t{slot} * 0x1E00;
        std::memcpy(cmd + 0x00, &type, 4);
        std::memcpy(cmd + 0x04, &voice, 4);
        std::memcpy(cmd + 0x1C, &rate, 4);
        std::memcpy(cmd + 0x20, &skip, 4);
        std::memcpy(cmd + 0x24, &frames, 4);
        std::memcpy(cmd + 0x28, &bytes, 4);
        std::memcpy(cmd + 0x2C, &input, 8);
        std::memcpy(cmd + 0x34, &capacity, 4);
        std::memcpy(cmd + 0x38, &output, 8);
        CHECK(packet.empty() || com::write_guest(input, packet.data(), packet.size()));
        CHECK(com::write_guest(c, cmd, sizeof(cmd)));
        CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);
    };
    auto next = [&](uint32_t type, uint32_t voice) -> uint32_t {
        CHECK(com::write_guest(result + 0x30, uint64_t{~0ull}));
        CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
        CHECK(load32(result) == type && load32(result + 4) == voice);
        return load32(result + 0x34);
    };
    auto peak = [&](uint32_t slot, uint32_t bytes) {
        std::vector<float> pcm(bytes / 4);
        CHECK(com::read_guest(shared + 0x14000 + uint64_t{slot} * 0x1E00, pcm.data(), bytes));
        float m = 0.0f;
        for (float v : pcm) {
            m = std::max(m, std::fabs(v));
        }
        return m;
    };

    // Mono voice 4 on slot 9: start, five packets (the second trimmed by 312 frames), free.
    const auto mono = sine_opus_packets(1, 5);
    submit(1, 4);
    for (size_t i = 0; i < mono.size(); ++i) {
        decode(4, 9, 1, mono[i], i == 1 ? 312 : 0);
    }
    submit(2, 4);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 7);
    CHECK(next(1, 4) == 0);
    CHECK(next(3, 4) == 960 * 4);
    CHECK(next(3, 4) == (960 - 312) * 4);
    CHECK(next(3, 4) == 960 * 4);
    CHECK(next(3, 4) == 960 * 4);
    CHECK(next(3, 4) == 960 * 4);
    CHECK(next(2, 4) == 0);
    // The last packet's output is in the slot: the sine once the encoder delay has passed.
    if (xapu_opus_available()) {
        const float m = peak(9, 960 * 4);
        CHECK(m > 0.2f && m < 1.0f);
    }

    // Stereo voice 6 on slot 0x7F: the output fills the whole 0x1E00-byte slot.
    const auto stereo = sine_opus_packets(2, 3);
    for (const auto& packet : stereo) {
        decode(6, 0x7F, 2, packet, 0);
    }
    for (size_t i = 0; i < stereo.size(); ++i) {
        CHECK(next(3, 6) == 0x1E00);
    }
    if (xapu_opus_available()) {
        CHECK(peak(0x7F, 0x1E00) > 0.2f);
    }

    // A packet that does not decode (and an empty one) still gets a result, with 0 bytes.
    if (xapu_opus_available()) {
        decode(5, 1, 1, {0xFF}, 0);  // code-3 TOC without a frame count byte
        CHECK(next(3, 5) == 0);
    }
    decode(5, 1, 1, {}, 0);
    CHECK(next(3, 5) == 0);

    const ga::XApuStats after = ga::xapu_stats();
    CHECK(after.decoded_packets - before.decoded_packets == mono.size() + stereo.size());
    CHECK(after.failed_packets - before.failed_packets == (xapu_opus_available() ? 2u : 1u));
    CHECK(after.decoded_bytes - before.decoded_bytes == (4 * 960 * 4 + (960 - 312) * 4) + 3 * 0x1E00);
    CHECK(after.pending_results == 0);
    // Every decode command posts exactly one type-3 result, decoded or not.
    CHECK(after.type3_results - before.type3_results == after.type3_commands - before.type3_commands);
    CHECK(after.type3_results - before.type3_results ==
          (after.decoded_packets - before.decoded_packets) + (after.failed_packets - before.failed_packets));
    CHECK(after.unhandled_commands == before.unhandled_commands);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
}

// Helper to emit a valid zlib stream using RFC 1951 fixed Huffman codes with explicit literals and
// LZ77 (length, distance) matches so we can deterministically exercise every match-copy path.
struct FixedDeflateBuilder {
    std::vector<uint8_t> bytes;
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    std::vector<uint8_t> expected;

    FixedDeflateBuilder() {
        bytes.push_back(0x78);
        bytes.push_back(0x01);
        put_bits(1, 1);  // BFINAL = 1
        put_bits(1, 2);  // BTYPE = 01 (fixed Huffman)
    }

    void put_bits(uint32_t v, int n) {
        bitbuf |= (v << bitcnt);
        bitcnt += n;
        while (bitcnt >= 8) {
            bytes.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf >>= 8;
            bitcnt -= 8;
        }
    }

    void put_code_msb(uint32_t code, int n) {
        uint32_t rev = 0;
        for (int i = 0; i < n; ++i) {
            rev = (rev << 1) | ((code >> i) & 1u);
        }
        put_bits(rev, n);
    }

    void emit_lit(uint8_t b) {
        if (b <= 143) {
            put_code_msb(0x30u + b, 8);
        } else {
            put_code_msb(0x190u + (b - 144u), 9);
        }
        expected.push_back(b);
    }

    void emit_match(size_t length, size_t distance) {
        static constexpr uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                                  31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static constexpr uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                                  2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        static constexpr uint16_t kDistBase[30] = {1,    2,    3,    4,    5,    7,    9,    13,   17,   25,
                                                   33,   49,   65,   97,   129,  193,  257,  385,  513,  769,
                                                   1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
        static constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                                   6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
        int lidx = 28;
        for (int i = 0; i < 28; ++i) {
            if (length < kLenBase[i + 1]) {
                lidx = i;
                break;
            }
        }
        const int sym = 257 + lidx;
        if (sym <= 279) {
            put_code_msb(static_cast<uint32_t>(sym - 256), 7);
        } else {
            put_code_msb(0xC0u + static_cast<uint32_t>(sym - 280), 8);
        }
        if (kLenExtra[lidx] != 0) {
            put_bits(static_cast<uint32_t>(length - kLenBase[lidx]), kLenExtra[lidx]);
        }
        int didx = 29;
        for (int i = 0; i < 29; ++i) {
            if (distance < kDistBase[i + 1]) {
                didx = i;
                break;
            }
        }
        put_code_msb(static_cast<uint32_t>(didx), 5);
        if (kDistExtra[didx] != 0) {
            put_bits(static_cast<uint32_t>(distance - kDistBase[didx]), kDistExtra[didx]);
        }
        for (size_t i = 0; i < length; ++i) {
            expected.push_back(expected[expected.size() - distance]);
        }
    }

    std::vector<uint8_t> finish() {
        put_code_msb(0, 7);  // end-of-block 256
        if (bitcnt > 0) {
            bytes.push_back(static_cast<uint8_t>(bitbuf & 0xFFu));
            bitbuf = 0;
            bitcnt = 0;
        }
        uint32_t a = 1;
        uint32_t b = 0;
        for (uint8_t v : expected) {
            a = (a + v) % 65521u;
            b = (b + a) % 65521u;
        }
        const uint32_t adler = (b << 16) | a;
        bytes.push_back(static_cast<uint8_t>((adler >> 24) & 0xFFu));
        bytes.push_back(static_cast<uint8_t>((adler >> 16) & 0xFFu));
        bytes.push_back(static_cast<uint8_t>((adler >> 8) & 0xFFu));
        bytes.push_back(static_cast<uint8_t>(adler & 0xFFu));
        return bytes;
    }
};

void test_inflate_lz77_fast_paths() {
    FixedDeflateBuilder b;

    // 1. distance == 1 RLE (memset fast path): short, medium, and max length (258).
    b.emit_lit(0xA5);
    b.emit_match(3, 1);
    b.emit_match(37, 1);
    b.emit_match(258, 1);

    // 2. 1 < distance < length overlapping repeats for distances 2, 3, 5, 7 with odd/even/max lengths.
    const size_t overlap_distances[] = {2, 3, 5, 7};
    const size_t overlap_lengths[] = {5, 7, 13, 64, 258};
    for (size_t d : overlap_distances) {
        for (size_t k = 0; k < d; ++k) {
            b.emit_lit(static_cast<uint8_t>(0x20 + d * 11 + k));
        }
        for (size_t len : overlap_lengths) {
            if (len > d) {
                b.emit_match(len, d);
            }
        }
    }

    // 3. distance >= length non-overlapping copies: distance == length and distance > length.
    for (uint8_t c = 0; c < 40; ++c) {
        b.emit_lit(static_cast<uint8_t>(0x80u + c));
    }
    b.emit_match(3, 3);      // exact distance == length (short)
    b.emit_match(19, 19);    // exact distance == length (odd)
    b.emit_match(40, 40);    // exact distance == length
    b.emit_match(17, 63);    // distance > length
    b.emit_match(258, 300);  // max length non-overlapping

    // 4. Extend past 2 * 5552 bytes (+ non-multiple of 16 tail) to stress multi-chunk 16x unrolled adler32.
    while (b.expected.size() < 12007) {
        b.emit_lit(static_cast<uint8_t>(b.expected.size() * 13 + 7));
        b.emit_match(197, 7);
        b.emit_match(258, 512);
    }
    b.emit_lit(0xFE);
    b.emit_lit(0x01);
    b.emit_lit(0x7F);

    const std::vector<uint8_t> zstream = b.finish();
    std::vector<uint8_t> out(b.expected.size() + 32, 0xCC);
    size_t produced = 0;
    const ga::InflateStatus st = ga::inflate_stream(zstream.data(), zstream.size(), out.data(), out.size(), &produced);
    CHECK(st == ga::InflateStatus::Ok);
    CHECK(produced == b.expected.size());
    out.resize(produced);
    CHECK(out == b.expected);

    // 5. Short streams with 1..15 byte payloads to exercise 56-bit refill, 32-bit fallback, and byte tail.
    for (size_t n = 1; n <= 15; ++n) {
        FixedDeflateBuilder sb;
        for (size_t i = 0; i < n; ++i) {
            sb.emit_lit(static_cast<uint8_t>(0x30u + i * 7u));
        }
        const std::vector<uint8_t> sz = sb.finish();
        std::vector<uint8_t> sout(n + 8, 0xAA);
        size_t sprod = 0;
        CHECK(ga::inflate_stream(sz.data(), sz.size(), sout.data(), sout.size(), &sprod) == ga::InflateStatus::Ok);
        CHECK(sprod == n);
        sout.resize(sprod);
        CHECK(sout == sb.expected);
    }
}

// O48: multiple DirectStorage worker threads reading from the SAME IDStorageFile backed by a
// concurrent HttpfsDirectBackend genuinely execute in parallel (shared_mutex in DStorageFileImpl),
// and worker staging/scratch buffers are safely reused across small, large, and oversized batches.
void test_dstorage_same_file_parallel_reads_and_buffer_reuse() {
    Fixture fx;
    constexpr size_t kFileBytes = 256 * 1024;
    const std::vector<uint8_t> file_data = pattern_data(kFileBytes);

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 64 * 1024;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/parallel_shared.rpf" ? 42 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 42) {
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
            // Hold briefly until at least 2 reads are simultaneously in flight on the same file.
            barrier_cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return arrived >= 2; });
        }
        const size_t n = offset >= file_data.size() ? 0 : std::min<size_t>(len, file_data.size() - offset);
        if (n > 0) {
            std::memcpy(dst, file_data.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 42; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    ga::set_dstorage_worker_threads(4);
    const uint64_t factory = fx.factory();
    const uint64_t shared_file = fx.open_file(factory, u"G:\\data\\parallel_shared.rpf");
    CHECK(shared_file != 0);

    constexpr int kQueues = 4;
    uint64_t queues[kQueues];
    uint64_t statuses[kQueues];
    uint64_t dests[kQueues];
    constexpr uint32_t kReadSize = 16384;
    for (int i = 0; i < kQueues; ++i) {
        queues[i] = fx.create_queue(factory, 16);
        statuses[i] = fx.create_status(factory, 2);
        dests[i] = com::guest_alloc(kReadSize);
        fx.enqueue(queues[i], file_request(shared_file, static_cast<uint64_t>(i) * kReadSize, kReadSize, dests[i], kReadSize));
        fx.vcall(queues[i], 4, {I(statuses[i]), I(0)});
    }
    // Submit all 4 queues targeting the SAME IDStorageFile back-to-back so workers overlap.
    for (int i = 0; i < kQueues; ++i) {
        fx.vcall(queues[i], 6);
    }
    for (int i = 0; i < kQueues; ++i) {
        CHECK(fx.wait_complete(statuses[i], 0));
        CHECK(as_hr(fx.vcall(statuses[i], 4, {I(0)})) == 0);
        const std::vector<uint8_t> got = guest_bytes(dests[i], kReadSize);
        CHECK(std::memcmp(got.data(), file_data.data() + static_cast<size_t>(i) * kReadSize, kReadSize) == 0);
    }
    CHECK(max_in_flight >= 2);

    // Multi-batch buffer reuse across large coalesced, small, and compressed batches on one queue.
    const uint64_t big_dest = com::guest_alloc(128 * 1024);
    for (int round = 0; round < 3; ++round) {
        // Large coalesced batch (two adjacent 32 KiB reads -> 64 KiB staging buffer)
        fx.enqueue(queues[0], file_request(shared_file, 0, 32768, big_dest, 32768));
        fx.enqueue(queues[0], file_request(shared_file, 32768, 32768, big_dest + 32768, 32768));
        fx.vcall(queues[0], 4, {I(statuses[0]), I(1)});
        fx.vcall(queues[0], 6);
        CHECK(fx.wait_complete(statuses[0], 1));
        CHECK(as_hr(fx.vcall(statuses[0], 4, {I(1)})) == 0);
        CHECK(std::memcmp(guest_bytes(big_dest, 65536).data(), file_data.data(), 65536) == 0);

        // Small memory-source zlib batch reusing the worker's staging + scratch buffers.
        const uint64_t zsrc = com::guest_alloc(sizeof(kZlibDynamic));
        CHECK(com::write_guest(zsrc, kZlibDynamic, sizeof(kZlibDynamic)));
        ga::DStorageRequest zr{};
        zr.options = ga::kDStorageOptionSourceMemory | ga::kDStorageOptionZlib;
        zr.source = zsrc;
        zr.source_size = sizeof(kZlibDynamic);
        zr.destination = big_dest;
        zr.destination_size = 4096;
        zr.uncompressed_size = 4096;
        fx.enqueue(queues[0], zr);
        fx.vcall(queues[0], 4, {I(statuses[0]), I(1)});
        fx.vcall(queues[0], 6);
        CHECK(fx.wait_complete(statuses[0], 1));
        CHECK(as_hr(fx.vcall(statuses[0], 4, {I(1)})) == 0);
        CHECK(guest_bytes(big_dest, 4096) == pattern_data(4096));
        com::guest_free(zsrc);
    }

    for (int i = 0; i < kQueues; ++i) {
        fx.vcall(queues[i], 8);
        fx.vcall(statuses[i], 2);
        fx.vcall(queues[i], 2);
    }
    fx.vcall(shared_file, 3);
    fx.vcall(shared_file, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
}

// Reusable InflateWorkspace: alternating zlib (dynamic/fixed/stored/skewed/64K), raw DEFLATE,
// and error streams on the same thread (and across concurrent threads) must never leak stale
// Huffman tables or overwrite bytes past `produced`.
void test_inflate_workspace_reuse_across_raw_zlib_and_errors() {
    const std::vector<uint8_t> want_4k = pattern_data(4096);
    const std::vector<uint8_t> want_300 = pattern_data(300);
    const std::vector<uint8_t> want_skew = skewed_data(2000);
    const std::vector<uint8_t> want_64k = pattern_data(65536);

    std::vector<uint8_t> bad_adler(std::begin(kZlibDynamic), std::end(kZlibDynamic));
    bad_adler.back() ^= 0x55u;
    const uint8_t bad_dict[] = {0x78, 0xBB, 0, 0, 0, 0};
    const uint8_t bad_block[] = {0x07, 0x00};

    auto run_sequence = [&](int rounds) -> bool {
        std::vector<uint8_t> out(65536 + 32);
        auto check_ok = [&](const uint8_t* src, size_t src_len, const std::vector<uint8_t>& want) -> bool {
            std::fill(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(want.size() + 32), uint8_t{0xA5});
            size_t produced = 0;
            const ga::InflateStatus st = ga::inflate_stream(src, src_len, out.data(), want.size() + 32, &produced);
            if (st != ga::InflateStatus::Ok || produced != want.size()) {
                return false;
            }
            if (std::memcmp(out.data(), want.data(), want.size()) != 0) {
                return false;
            }
            // Tail sentinel past `produced` must remain completely untouched.
            for (size_t i = want.size(); i < want.size() + 32; ++i) {
                if (out[i] != 0xA5u) {
                    return false;
                }
            }
            return true;
        };

        for (int r = 0; r < rounds; ++r) {
            size_t n = 0;
            if (!check_ok(kZlibDynamic, sizeof(kZlibDynamic), want_4k)) return false;
            if (!check_ok(kRawDeflate, sizeof(kRawDeflate), want_4k)) return false;
            if (ga::inflate_stream(bad_adler.data(), bad_adler.size(), out.data(), out.size(), &n) !=
                ga::InflateStatus::ChecksumMismatch) {
                return false;
            }
            if (!check_ok(kZlibSkewed, sizeof(kZlibSkewed), want_skew)) return false;
            if (ga::inflate_stream(kZlibDynamic, sizeof(kZlibDynamic) - 12, out.data(), out.size(), &n) !=
                ga::InflateStatus::Truncated) {
                return false;
            }
            if (!check_ok(kZlibStored, sizeof(kZlibStored), want_300)) return false;
            if (ga::inflate_stream(bad_block, sizeof(bad_block), out.data(), out.size(), &n) !=
                ga::InflateStatus::BadData) {
                return false;
            }
            if (!check_ok(kZlibPage64k, sizeof(kZlibPage64k), want_64k)) return false;
            if (!check_ok(kZlibFixed, sizeof(kZlibFixed), want_4k)) return false;
            if (ga::inflate_stream(bad_dict, sizeof(bad_dict), out.data(), out.size(), &n) !=
                ga::InflateStatus::BadHeader) {
                return false;
            }
            if (!check_ok(kRawDeflate, sizeof(kRawDeflate), want_4k)) return false;
            if (ga::inflate_stream(kZlibDynamic, sizeof(kZlibDynamic), out.data(), 4095, &n) !=
                ga::InflateStatus::OutputTooSmall) {
                return false;
            }
            if (!check_ok(kZlibDynamic, sizeof(kZlibDynamic), want_4k)) return false;
        }
        return true;
    };

    CHECK(run_sequence(16));

    constexpr int kThreads = 4;
    std::atomic<int> passed{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            if (run_sequence(12)) {
                passed.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (std::thread& th : threads) {
        th.join();
    }
    CHECK(passed.load() == kThreads);
}

// Parallel intra-batch execution on ONE DirectStorage queue:
// - Multiple non-adjacent spans from a single batch genuinely overlap in-flight reads (>= 3 lanes).
// - Coalesced multi-chunk compressed spans decompress in parallel from an immutable staging buffer.
// - Contiguous guest destinations, physical-page scatter (with non-zero first-page offset), and
//   multi-request memory-source zlib decompression all complete bit-exact BEFORE EnqueueSignal
//   and EnqueueStatus fire.
void test_dstorage_single_queue_parallel_batch_and_fence_order() {
    Fixture fx;
    const std::vector<uint8_t> want_4k = pattern_data(4096);
    const std::vector<uint8_t> want_skew = skewed_data(2000);
    const std::vector<uint8_t> want_64k = pattern_data(65536);

    // Build a synthetic archive with:
    // - 4 well-separated spans (> 64 KiB max_gap apart, 128 KiB stride) for Level-1 span parallelism
    // - 1 dense coalesced region of 16 adjacent compressed chunks (256-byte aligned) for Level-2
    //   parallel decompression inside a single coalesced read.
    constexpr uint64_t kSpanStride = 128 * 1024;
    constexpr uint64_t kCoalescedBase = 5 * kSpanStride;
    std::vector<uint8_t> archive(kCoalescedBase + 64 * 1024, 0xCC);

    // Span 0..3: kZlibPage64k, kRawDeflate, kZlibSkewed, uncompressed 8192 B
    std::memcpy(archive.data() + 0 * kSpanStride, kZlibPage64k, sizeof(kZlibPage64k));
    std::memcpy(archive.data() + 1 * kSpanStride, kRawDeflate, sizeof(kRawDeflate));
    std::memcpy(archive.data() + 2 * kSpanStride, kZlibSkewed, sizeof(kZlibSkewed));
    const std::vector<uint8_t> plain_8k = pattern_data(8192);
    std::memcpy(archive.data() + 3 * kSpanStride, plain_8k.data(), plain_8k.size());

    struct ChunkEntry {
        uint64_t offset;
        uint32_t src_size;
        uint32_t dst_size;
        const std::vector<uint8_t>* expected;
    };
    std::vector<ChunkEntry> coalesced_chunks;
    uint64_t cursor = kCoalescedBase;
    for (int i = 0; i < 16; ++i) {
        const uint8_t* bytes = nullptr;
        uint32_t sz = 0;
        uint32_t out_sz = 0;
        const std::vector<uint8_t>* exp = nullptr;
        if (i % 3 == 0) {
            bytes = kZlibDynamic;
            sz = static_cast<uint32_t>(sizeof(kZlibDynamic));
            out_sz = 4096;
            exp = &want_4k;
        } else if (i % 3 == 1) {
            bytes = kRawDeflate;
            sz = static_cast<uint32_t>(sizeof(kRawDeflate));
            out_sz = 4096;
            exp = &want_4k;
        } else {
            bytes = kZlibPage64k;
            sz = static_cast<uint32_t>(sizeof(kZlibPage64k));
            out_sz = 65536;
            exp = &want_64k;
        }
        std::memcpy(archive.data() + cursor, bytes, sz);
        coalesced_chunks.push_back({cursor, sz, out_sz, exp});
        cursor = (cursor + sz + 255u) & ~uint64_t{255};
    }

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 256 * 1024;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/single_queue_batch.ttpf" ? 77 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 77) {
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
            // Hold briefly so >= 3 concurrent span reads from this single queue overlap.
            barrier_cv.wait_for(lock, std::chrono::milliseconds(500), [&] { return arrived >= 3; });
        }
        const size_t n = offset >= archive.size() ? 0 : std::min<size_t>(len, archive.size() - offset);
        if (n > 0) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 77; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    ga::set_dstorage_worker_threads(4);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\single_queue_batch.ttpf");
    const uint64_t queue = fx.create_queue(factory, 128);
    const uint64_t status = fx.create_status(factory, 2);
    CHECK(file != 0 && queue != 0 && status != 0);

    // Destinations for the 4 separated spans (span 0 uses physical pages with a first-page offset).
    size_t pp_count = 2;
    uint64_t pfn[2] = {};
    CHECK(pg6_xbox_XMemAllocatePhysicalPages(0, &pp_count, pfn) == 1);
    const uint64_t pp_array = com::guest_alloc(16);
    const uint64_t pp_entries[2] = {pfn[1] << 12, pfn[0] << 12};
    CHECK(com::write_guest(pp_array, pp_entries, sizeof(pp_entries)));
    constexpr uint64_t kFirstPageSkip = 0x1000;

    const uint64_t dst_span1 = com::guest_alloc(4096);
    const uint64_t dst_span2 = com::guest_alloc(2000);
    const uint64_t dst_span3 = com::guest_alloc(8192);

    // Destinations for the 16 coalesced compressed chunks.
    std::vector<uint64_t> coalesced_dsts;
    for (const ChunkEntry& ce : coalesced_chunks) {
        coalesced_dsts.push_back(com::guest_alloc(ce.dst_size));
    }

    // 4 memory-source zlib requests in the same batch.
    const uint64_t mem_src = com::guest_alloc(sizeof(kZlibDynamic));
    CHECK(com::write_guest(mem_src, kZlibDynamic, sizeof(kZlibDynamic)));
    uint64_t mem_dsts[4] = {};
    for (int i = 0; i < 4; ++i) {
        mem_dsts[i] = com::guest_alloc(4096);
    }

    // Enqueue everything in ONE batch before a fence + status.
    {
        ga::DStorageRequest r = file_request(file, 0 * kSpanStride, sizeof(kZlibPage64k), pp_array, 65536);
        r.options = ga::kDStorageOptionZlib | ga::kDStorageOptionDestinationIsPhysicalPages;
        r.destination_reserved = kFirstPageSkip;
        fx.enqueue(queue, r);
    }
    {
        ga::DStorageRequest r = file_request(file, 1 * kSpanStride, sizeof(kRawDeflate), dst_span1, 4096);
        r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, r);
    }
    {
        ga::DStorageRequest r = file_request(file, 2 * kSpanStride, sizeof(kZlibSkewed), dst_span2, 2000);
        r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, r);
    }
    fx.enqueue(queue, file_request(file, 3 * kSpanStride, 8192, dst_span3, 8192));

    for (size_t i = 0; i < coalesced_chunks.size(); ++i) {
        ga::DStorageRequest r = file_request(file, coalesced_chunks[i].offset, coalesced_chunks[i].src_size,
                                             coalesced_dsts[i], coalesced_chunks[i].dst_size);
        r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, r);
    }
    for (int i = 0; i < 4; ++i) {
        ga::DStorageRequest mr{};
        mr.options = ga::kDStorageOptionSourceMemory | ga::kDStorageOptionZlib;
        mr.source = mem_src;
        mr.source_size = sizeof(kZlibDynamic);
        mr.destination = mem_dsts[i];
        mr.destination_size = 4096;
        mr.uncompressed_size = 4096;
        fx.enqueue(queue, mr);
    }

    // Verify inside the fence signal hook that EVERY destination is already populated BEFORE the
    // fence value advances and BEFORE the status entry completes.
    struct FenceVerifyCtx {
        uint64_t dst_span1 = 0;
        uint64_t dst_span2 = 0;
        uint64_t dst_span3 = 0;
        const std::vector<uint64_t>* coalesced_dsts = nullptr;
        const std::vector<ChunkEntry>* coalesced_chunks = nullptr;
        const uint64_t* mem_dsts = nullptr;
        const std::vector<uint8_t>* want_4k = nullptr;
        const std::vector<uint8_t>* want_skew = nullptr;
        const std::vector<uint8_t>* plain_8k = nullptr;
        std::atomic<bool> all_ready_at_fence{false};
        std::atomic<uint64_t> observed_value{0};
    };
    static FenceVerifyCtx* s_fctx = nullptr;
    FenceVerifyCtx fctx;
    fctx.dst_span1 = dst_span1;
    fctx.dst_span2 = dst_span2;
    fctx.dst_span3 = dst_span3;
    fctx.coalesced_dsts = &coalesced_dsts;
    fctx.coalesced_chunks = &coalesced_chunks;
    fctx.mem_dsts = mem_dsts;
    fctx.want_4k = &want_4k;
    fctx.want_skew = &want_skew;
    fctx.plain_8k = &plain_8k;
    s_fctx = &fctx;

    ga::set_dstorage_fence_signal_hook([](uint64_t fence_va, uint64_t value) -> bool {
        if (fence_va != 0xABCDEF0000ULL || s_fctx == nullptr) {
            return false;
        }
        bool ok = guest_bytes(s_fctx->dst_span1, 4096) == *s_fctx->want_4k &&
                  guest_bytes(s_fctx->dst_span2, 2000) == *s_fctx->want_skew &&
                  guest_bytes(s_fctx->dst_span3, 8192) == *s_fctx->plain_8k;
        for (size_t i = 0; ok && i < s_fctx->coalesced_dsts->size(); ++i) {
            const ChunkEntry& ce = (*s_fctx->coalesced_chunks)[i];
            ok = guest_bytes((*s_fctx->coalesced_dsts)[i], ce.dst_size) == *ce.expected;
        }
        for (int i = 0; ok && i < 4; ++i) {
            ok = guest_bytes(s_fctx->mem_dsts[i], 4096) == *s_fctx->want_4k;
        }
        s_fctx->all_ready_at_fence.store(ok, std::memory_order_release);
        s_fctx->observed_value.store(value, std::memory_order_release);
        return true;
    });

    const win32::Handle ev = win32::CreateEventW(nullptr, true, false, nullptr);
    fx.vcall(queue, 5, {I(0xABCDEF0000ULL), I(99)});  // EnqueueSignal (fence hook)
    fx.vcall(queue, 5, {I(ev), I(1)});                 // EnqueueSignal (Win32 event)
    fx.vcall(queue, 4, {I(status), I(0)});             // EnqueueStatus
    fx.vcall(queue, 6);                                // Submit

    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(win32::WaitForSingleObject(ev, 5000) == 0);
    CHECK(fctx.observed_value.load(std::memory_order_acquire) == 99u);
    CHECK(fctx.all_ready_at_fence.load(std::memory_order_acquire));
    CHECK(max_in_flight >= 3);  // single-queue batch genuinely ran >= 3 file reads concurrently!

    // Verify physical-page scatter with first-page offset.
    {
        auto* p1 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[1]));
        auto* p0 = static_cast<uint8_t*>(pg6_xbox_XMemMapPhysicalPages(nullptr, 1, &pfn[0]));
        CHECK(p1 != nullptr && p0 != nullptr);
        if (p1 != nullptr && p0 != nullptr) {
            CHECK(std::all_of(p1, p1 + kFirstPageSkip, [](uint8_t b) { return b == 0; }));
            CHECK(std::memcmp(p1 + kFirstPageSkip, want_64k.data(), 65536 - kFirstPageSkip) == 0);
            CHECK(std::memcmp(p0, want_64k.data() + (65536 - kFirstPageSkip), kFirstPageSkip) == 0);
            CHECK(os::scarlett::xmem_unmap_physical_pages(p1));
            CHECK(os::scarlett::xmem_unmap_physical_pages(p0));
        }
    }
    CHECK(pg6_xbox_XMemFreePhysicalPages(2, pfn) == 1);

    const ga::DStorageStats st = ga::dstorage_stats();
    CHECK(st.requests_completed == 24u);
    CHECK(st.requests_failed == 0u);
    CHECK(st.decompressed_requests == 23u);
    CHECK(st.coalesced_requests == 16u);
    CHECK(st.physical_page_requests == 1u);
    CHECK(st.file_reads == 5u);  // 4 separated spans + 1 coalesced 16-chunk span

    s_fctx = nullptr;
    ga::set_dstorage_fence_signal_hook(nullptr);
    win32::CloseHandle(ev);
    fx.vcall(queue, 8);
    fx.vcall(status, 2);
    fx.vcall(queue, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
}

// Parallel batch error propagation:
// - First failure in original enqueue order wins status HRESULT and DStorageErrorRecord even when
//   requests run in parallel out of order across 4 workers.
// - Corrupt zlib -> ERROR_INVALID_DATA, EOF -> ERROR_HANDLE_EOF, BCPack without tables -> E_NOTIMPL.
// - Subsequent good batches do not inherit stale errors, and parallel BCPack batches with tables
//   decode bit-exact.
void test_dstorage_parallel_batch_error_propagation_and_bcpack() {
    namespace bp = playgta6::os::bcpack;
    namespace sy = bcpack_synthetic;
    bp::set_active_tables(nullptr);

    Fixture fx;
    ga::set_dstorage_worker_threads(4);

    // File layout: 12 valid chunks (256-byte aligned) + 1 corrupt zlib chunk in the middle.
    std::vector<uint8_t> archive(16384, 0x00);
    std::vector<uint64_t> offsets(12);
    uint64_t pos = 0;
    for (int i = 0; i < 12; ++i) {
        offsets[static_cast<size_t>(i)] = pos;
        std::memcpy(archive.data() + pos, kZlibDynamic, sizeof(kZlibDynamic));
        if (i == 5) {
            // Corrupt Adler-32 of chunk 5 so it deterministically fails with ERROR_INVALID_DATA.
            archive[pos + sizeof(kZlibDynamic) - 1] ^= 0xFFu;
        }
        pos = (pos + sizeof(kZlibDynamic) + 255u) & ~uint64_t{255};
    }
    archive.resize(pos);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\err_parallel.ttpf", archive);

    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\err_parallel.ttpf");
    const uint64_t queue = fx.create_queue(factory, 128);
    const uint64_t status = fx.create_status(factory, 4);
    const std::vector<uint8_t> want_4k = pattern_data(4096);

    // Batch 1: valid chunks, corrupt zlib at index 5 (ERROR_INVALID_DATA), then EOF at index 9.
    std::vector<uint64_t> dsts(12);
    for (int i = 0; i < 12; ++i) {
        dsts[static_cast<size_t>(i)] = com::guest_alloc(4096);
        if (i == 9) {
            // Past EOF -> kHrEof (enqueued AFTER index 5, so index 5 must win first-error).
            fx.enqueue(queue, file_request(file, archive.size() + 64, 128, dsts[9], 4096));
        } else {
            ga::DStorageRequest r =
                file_request(file, offsets[static_cast<size_t>(i)], sizeof(kZlibDynamic), dsts[static_cast<size_t>(i)], 4096);
            r.options = ga::kDStorageOptionZlib;
            fx.enqueue(queue, r);
        }
    }
    fx.vcall(queue, 4, {I(status), I(0)});

    // Batch 2: valid chunk + BCPack without tables -> E_NOTIMPL.
    const uint64_t dst_b2_ok = com::guest_alloc(4096);
    const uint64_t dst_b2_bc = com::guest_alloc(4096);
    {
        ga::DStorageRequest ok_r = file_request(file, offsets[0], sizeof(kZlibDynamic), dst_b2_ok, 4096);
        ok_r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, ok_r);
        ga::DStorageRequest bc_r = file_request(file, offsets[1], 16, dst_b2_bc, 4096);
        bc_r.options = 4ull << 1;
        fx.enqueue(queue, bc_r);
    }
    fx.vcall(queue, 4, {I(status), I(1)});

    // Batch 3: 6 valid chunks -> S_OK (no error leaked from Batch 1/2).
    uint64_t dst_b3[6] = {};
    for (int i = 0; i < 6; ++i) {
        dst_b3[i] = com::guest_alloc(4096);
        ga::DStorageRequest r = file_request(file, offsets[static_cast<size_t>(i == 5 ? 0 : i)], sizeof(kZlibDynamic),
                                             dst_b3[i], 4096);
        r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, r);
    }
    fx.vcall(queue, 4, {I(status), I(2)});
    fx.vcall(queue, 6);

    CHECK(fx.wait_complete(status, 2));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == ga::kHrInvalidData);
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == com::E_NOTIMPL_HR);
    CHECK(as_hr(fx.vcall(status, 4, {I(2)})) == 0);

    // Every non-failing chunk across all 3 batches must have delivered exact output.
    for (int i = 0; i < 12; ++i) {
        if (i == 5 || i == 9) continue;
        CHECK(guest_bytes(dsts[static_cast<size_t>(i)], 4096) == want_4k);
    }
    CHECK(guest_bytes(dst_b2_ok, 4096) == want_4k);
    for (int i = 0; i < 6; ++i) {
        CHECK(guest_bytes(dst_b3[i], 4096) == want_4k);
    }

    // RetrieveErrorRecord must attribute first failure to enqueue index 5 (offset offsets[5]).
    const uint64_t rec_va = com::guest_alloc(sizeof(ga::DStorageErrorRecord));
    fx.vcall(queue, 10, {I(rec_va)});
    ga::DStorageErrorRecord rec{};
    CHECK(com::read_guest(rec_va, rec));
    CHECK(rec.failure_count == 3u);
    CHECK(rec.hresult == ga::kHrInvalidData);
    CHECK(rec.request.source_offset == offsets[5]);

    // Batch 4: parallel BCPack + zlib-then-BCPack with synthetic tables active across 4 workers.
    const std::shared_ptr<const bp::Tables> tables = sy::Builder::full().tables();
    CHECK(tables != nullptr);
    if (tables) {
        constexpr uint32_t kBlocks = 512;
        std::vector<std::vector<uint8_t>> records;
        for (uint32_t i = 0; i < kBlocks; ++i) {
            std::vector<uint8_t> r(12, 0);
            r[1] = static_cast<uint8_t>(i % 3);
            r[2] = static_cast<uint8_t>(i * 9 + 1);
            r[3] = static_cast<uint8_t>(i * 17 + 3);
            for (uint32_t k = 4; k < 12; ++k) {
                r[k] = static_cast<uint8_t>((i + k * 3) % 64);
            }
            records.push_back(r);
        }
        const std::vector<uint8_t> packed = sy::stream(*tables, sy::default_layouts()[2], records);
        std::vector<uint8_t> want_bc(kBlocks * 8);
        CHECK(bp::decode(*tables, 4, packed.data(), packed.size(), want_bc.data(), want_bc.size()) ==
              bp::DecodeStatus::Ok);
        const std::vector<uint8_t> zpacked = zlib_stored(packed);
        std::vector<uint8_t> bc_blob = packed;
        const uint64_t z_off = (bc_blob.size() + 255u) & ~uint64_t{255};
        bc_blob.resize(z_off + zpacked.size(), 0);
        std::memcpy(bc_blob.data() + z_off, zpacked.data(), zpacked.size());
        os::scarlett::register_dstorage_virtual_file("G:\\data\\bc_par.ttpf", bc_blob);

        bp::set_active_tables(tables);
        const uint64_t bc_file = fx.open_file(factory, u"G:\\data\\bc_par.ttpf");
        const uint64_t decoded_before = ga::dstorage_stats().bcpack_decoded;
        uint64_t bc_dsts[8] = {};
        for (int i = 0; i < 8; ++i) {
            bc_dsts[i] = com::guest_alloc(want_bc.size());
            if ((i & 1) == 0) {
                ga::DStorageRequest r = file_request(bc_file, 0, static_cast<uint32_t>(packed.size()), bc_dsts[i],
                                                     static_cast<uint32_t>(want_bc.size()));
                r.options = 4ull << 1;
                fx.enqueue(queue, r);
            } else {
                ga::DStorageRequest r = file_request(bc_file, z_off, static_cast<uint32_t>(zpacked.size()), bc_dsts[i],
                                                     static_cast<uint32_t>(want_bc.size()));
                r.options = ga::kDStorageOptionZlib | (4ull << 1);
                r.uncompressed_size = static_cast<uint32_t>(packed.size());
                fx.enqueue(queue, r);
            }
        }
        fx.vcall(queue, 4, {I(status), I(3)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 3));
        CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == 0);
        for (int i = 0; i < 8; ++i) {
            CHECK(guest_bytes(bc_dsts[i], want_bc.size()) == want_bc);
        }
        CHECK(ga::dstorage_stats().bcpack_decoded == decoded_before + 8u);
        fx.vcall(bc_file, 3);
        fx.vcall(bc_file, 2);
        bp::set_active_tables(nullptr);
    }

    fx.vcall(queue, 8);
    fx.vcall(status, 2);
    fx.vcall(queue, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
}

// Clean shutdown, zero COM leaks, and idle scratch-buffer release under concurrency (6 workers).
void test_dstorage_parallel_shutdown_and_idle_trim_under_concurrency() {
    Fixture fx;
    const com::BridgeStats before = com::bridge_stats();
    const std::vector<uint8_t> want_4k = pattern_data(4096);

    // 32 compressed chunks back to back.
    std::vector<uint8_t> archive;
    std::vector<uint64_t> offsets;
    for (int i = 0; i < 32; ++i) {
        const uint64_t off = (archive.size() + 255u) & ~uint64_t{255};
        archive.resize(off + sizeof(kZlibDynamic), 0);
        std::memcpy(archive.data() + off, kZlibDynamic, sizeof(kZlibDynamic));
        offsets.push_back(off);
    }
    os::scarlett::register_dstorage_virtual_file("G:\\data\\stress_pool.ttpf", archive);

    for (int cycle = 0; cycle < 3; ++cycle) {
        ga::set_dstorage_worker_threads(6);
        const uint64_t factory = fx.factory();
        const uint64_t file = fx.open_file(factory, u"G:\\data\\stress_pool.ttpf");
        constexpr int kQueues = 3;
        uint64_t queues[kQueues];
        uint64_t statuses[kQueues];
        uint64_t dests[kQueues];
        for (int q = 0; q < kQueues; ++q) {
            queues[q] = fx.create_queue(factory, 128);
            statuses[q] = fx.create_status(factory, 2);
            dests[q] = com::guest_alloc(32 * 4096);
        }

        // Concurrent guest submitters feeding all 3 queues simultaneously.
        std::vector<std::thread> submitters;
        std::atomic<int> completed_queues{0};
        for (int q = 0; q < kQueues; ++q) {
            submitters.emplace_back([&, q] {
                GuestThread gt{};
                if (!create_guest_thread(fx.arena, 256 * 1024, gt)) {
                    return;
                }
                for (int i = 0; i < 32; ++i) {
                    ga::DStorageRequest r = file_request(file, offsets[static_cast<size_t>(i)], sizeof(kZlibDynamic),
                                                         dests[q] + static_cast<uint64_t>(i) * 4096, 4096);
                    r.options = ga::kDStorageOptionZlib;
                    const uint64_t va = com::guest_alloc(sizeof(r));
                    com::write_guest(va, r);
                    fx.vcall_on(gt, queues[q], 3, {I(va)});
                    com::guest_free(va);
                }
                fx.vcall_on(gt, queues[q], 4, {I(statuses[q]), I(0)});
                fx.vcall_on(gt, queues[q], 6, {});
                for (int spin = 0; spin < 20000; ++spin) {
                    if ((fx.vcall_on(gt, statuses[q], 3, {I(0)}) & 0xFF) != 0) {
                        if (as_hr(fx.vcall_on(gt, statuses[q], 4, {I(0)})) == 0) {
                            completed_queues.fetch_add(1, std::memory_order_relaxed);
                        }
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                destroy_guest_thread(fx.arena, gt);
            });
        }
        for (std::thread& th : submitters) {
            th.join();
        }
        CHECK(completed_queues.load() == kQueues);
        for (int q = 0; q < kQueues; ++q) {
            for (int i = 0; i < 32; ++i) {
                CHECK(guest_bytes(dests[q] + static_cast<uint64_t>(i) * 4096, 4096) == want_4k);
            }
        }

        // On cycle 0, sleep past the 250 ms idle-trim window so workers release all retained
        // scratch buffers (#1077), then run one more batch to verify clean buffer re-allocation.
        if (cycle == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(320));
            CHECK(ga::dstorage_debug_state().find("worker idle") != std::string::npos);
            ga::DStorageRequest r = file_request(file, offsets[0], sizeof(kZlibDynamic), dests[0], 4096);
            r.options = ga::kDStorageOptionZlib;
            fx.enqueue(queues[0], r);
            fx.vcall(queues[0], 4, {I(statuses[0]), I(1)});
            fx.vcall(queues[0], 6);
            CHECK(fx.wait_complete(statuses[0], 1));
            CHECK(as_hr(fx.vcall(statuses[0], 4, {I(1)})) == 0);
            CHECK(guest_bytes(dests[0], 4096) == want_4k);
        }

        // Close queues, release COM objects, and shut down the worker pool cleanly.
        for (int q = 0; q < kQueues; ++q) {
            fx.vcall(queues[q], 8);
            CHECK(fx.vcall(statuses[q], 2) == 0);
            CHECK(fx.vcall(queues[q], 2) == 0);
            com::guest_free(dests[q]);
        }
        CHECK(fx.vcall(file, 2) == 0);
        CHECK(fx.vcall(factory, 2) == 1);
        ga::reset_xbox_scarlett_guest();
        CHECK(ga::dstorage_stats().live_queues == 0u);
        CHECK(ga::dstorage_debug_state().find("worker idle") != std::string::npos);
    }

    const com::BridgeStats after = com::bridge_stats();
    CHECK(after.live_objects == before.live_objects);
}

// Explicit worker_threads == 1 inline path: multi-span + coalesced zlib + memory-source requests
// execute cleanly on a single worker thread without deadlocks or data corruption.
void test_dstorage_single_worker_mode_compatibility() {
    Fixture fx;
    ga::set_dstorage_worker_threads(1);
    const std::vector<uint8_t> want_4k = pattern_data(4096);
    std::vector<uint8_t> archive(256 * 1024, 0);
    std::memcpy(archive.data(), kZlibDynamic, sizeof(kZlibDynamic));
    std::memcpy(archive.data() + 256, kRawDeflate, sizeof(kRawDeflate));
    std::memcpy(archive.data() + 128 * 1024, kZlibFixed, sizeof(kZlibFixed));
    os::scarlett::register_dstorage_virtual_file("G:\\data\\single_w.ttpf", archive);

    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\single_w.ttpf");
    const uint64_t queue = fx.create_queue(factory, 32);
    const uint64_t status = fx.create_status(factory, 1);
    const uint64_t d0 = com::guest_alloc(4096);
    const uint64_t d1 = com::guest_alloc(4096);
    const uint64_t d2 = com::guest_alloc(4096);
    const uint64_t d3 = com::guest_alloc(4096);
    const uint64_t msrc = com::guest_alloc(sizeof(kZlibDynamic));
    CHECK(com::write_guest(msrc, kZlibDynamic, sizeof(kZlibDynamic)));

    ga::DStorageRequest r0 = file_request(file, 0, sizeof(kZlibDynamic), d0, 4096);
    r0.options = ga::kDStorageOptionZlib;
    ga::DStorageRequest r1 = file_request(file, 256, sizeof(kRawDeflate), d1, 4096);
    r1.options = ga::kDStorageOptionZlib;
    ga::DStorageRequest r2 = file_request(file, 128 * 1024, sizeof(kZlibFixed), d2, 4096);
    r2.options = ga::kDStorageOptionZlib;
    ga::DStorageRequest r3{};
    r3.options = ga::kDStorageOptionSourceMemory | ga::kDStorageOptionZlib;
    r3.source = msrc;
    r3.source_size = sizeof(kZlibDynamic);
    r3.destination = d3;
    r3.destination_size = 4096;
    r3.uncompressed_size = 4096;

    fx.enqueue(queue, r0);
    fx.enqueue(queue, r1);
    fx.enqueue(queue, r2);
    fx.enqueue(queue, r3);
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(guest_bytes(d0, 4096) == want_4k);
    CHECK(guest_bytes(d1, 4096) == want_4k);
    CHECK(guest_bytes(d2, 4096) == want_4k);
    CHECK(guest_bytes(d3, 4096) == want_4k);

    fx.vcall(queue, 8);
    fx.vcall(status, 2);
    fx.vcall(queue, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
}

// Lazy DirectStorage worker growth + stoppable GameInput press sampler lifecycle:
// - Configuring 6 workers spawns 0 threads before first Submit and only 1 worker for a lone
//   single-request batch; multi-chunk parallel batches lazily grow workers up to the cap;
//   reset joins workers back to 0.
// - set_game_input_press_sampler(true/false) starts and joins cleanly across repeated cycles.
void test_dstorage_lazy_worker_growth_and_sampler_lifecycle() {
    Fixture fx;
    ga::reset_xbox_scarlett_guest();
    CHECK(ga::dstorage_active_worker_count() == 0u);

    const std::vector<uint8_t> want_4k = pattern_data(4096);
    std::vector<uint8_t> archive;
    std::vector<uint64_t> offsets;
    for (int i = 0; i < 16; ++i) {
        const uint64_t off = (archive.size() + 255u) & ~uint64_t{255};
        archive.resize(off + sizeof(kZlibDynamic), 0);
        std::memcpy(archive.data() + off, kZlibDynamic, sizeof(kZlibDynamic));
        offsets.push_back(off);
    }
    os::scarlett::register_dstorage_virtual_file("G:\\data\\lazy_grow.ttpf", archive);

    ga::set_dstorage_worker_threads(6);
    CHECK(ga::dstorage_active_worker_count() == 0u);

    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\lazy_grow.ttpf");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 2);
    const uint64_t dst_single = com::guest_alloc(4096);

    // Lone 1-request batch: only 1 worker thread should spawn (not all 6 eagerly).
    {
        ga::DStorageRequest r = file_request(file, offsets[0], sizeof(kZlibDynamic), dst_single, 4096);
        r.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, r);
        fx.vcall(queue, 4, {I(status), I(0)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 0));
        CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
        CHECK(guest_bytes(dst_single, 4096) == want_4k);
        CHECK(ga::dstorage_active_worker_count() == 1u);
    }

    // Multi-chunk parallel batch: lazily grows workers up to 6 and decodes bit-exact.
    const uint64_t dst_multi = com::guest_alloc(16 * 4096);
    {
        for (int i = 0; i < 16; ++i) {
            ga::DStorageRequest r = file_request(file, offsets[static_cast<size_t>(i)], sizeof(kZlibDynamic),
                                                 dst_multi + static_cast<uint64_t>(i) * 4096, 4096);
            r.options = ga::kDStorageOptionZlib;
            fx.enqueue(queue, r);
        }
        fx.vcall(queue, 4, {I(status), I(1)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 1));
        CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == 0);
        for (int i = 0; i < 16; ++i) {
            CHECK(guest_bytes(dst_multi + static_cast<uint64_t>(i) * 4096, 4096) == want_4k);
        }
        const uint32_t workers = ga::dstorage_active_worker_count();
        CHECK(workers >= 2u && workers <= 6u);
    }

    fx.vcall(queue, 8);
    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
    com::guest_free(dst_single);
    com::guest_free(dst_multi);
    ga::reset_xbox_scarlett_guest();
    CHECK(ga::dstorage_active_worker_count() == 0u);

    // GameInput press sampler cleanly starts and stops across repeated toggles without leaking threads.
    for (int cycle = 0; cycle < 3; ++cycle) {
        os::scarlett::set_game_input_press_sampler(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(8));
        os::scarlett::set_game_input_press_sampler(false);
    }
}

}  // namespace

// dstorage_debug_state(): an enqueued status that was not submitted shows as pending in its queue
// and its array; once submitted and run, neither is listed.
void test_dstorage_debug_state() {
    Fixture fx;
    const std::vector<uint8_t> data = pattern_data(4096);
    os::scarlett::register_dstorage_virtual_file("G:\\data\\debug.bin", data);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\debug.bin");
    const uint64_t queue = fx.create_queue(factory, 8);
    const uint64_t status = fx.create_status(factory, 4);
    const uint64_t dest = com::guest_alloc(4096);
    fx.enqueue(queue, file_request(file, 0, 4096, dest, 4096));
    fx.vcall(queue, 4, {I(status), I(2)});  // EnqueueStatus, no Submit yet
    std::string st = ga::dstorage_debug_state();
    CHECK(st.find("pending 2 submitted 0") != std::string::npos);
    CHECK(st.find("1 pending, oldest index 2") != std::string::npos);
    fx.vcall(queue, 6);  // Submit
    CHECK(fx.wait_complete(status, 2));
    for (int i = 0; i < 200 && ga::dstorage_debug_state().find("worker idle") == std::string::npos; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    st = ga::dstorage_debug_state();
    CHECK(st.find("worker idle") != std::string::npos);
    CHECK(st.find("status array") == std::string::npos);
    CHECK(st.find("queue ") == std::string::npos);
    fx.vcall(queue, 8);
    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(file, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
}

// Orch-24: DStorageQueue::EnqueueSignal forwards non-event fence targets to the registered hook.
void test_dstorage_fence_signal_hook() {
    Fixture fx;
    static std::atomic<uint64_t> s_fence{0};
    static std::atomic<uint64_t> s_value{0};
    static std::atomic<int> s_calls{0};
    s_fence.store(0);
    s_value.store(0);
    s_calls.store(0);
    ga::set_dstorage_fence_signal_hook([](uint64_t fence, uint64_t value) -> bool {
        s_fence.store(fence, std::memory_order_release);
        s_value.store(value, std::memory_order_release);
        s_calls.fetch_add(1, std::memory_order_acq_rel);
        return true;
    });

    const uint64_t factory = fx.factory();
    const uint64_t queue = fx.create_queue(factory, 8);
    const uint64_t status = fx.create_status(factory, 4);
    const uint64_t fake_fence = 0x1234567800ULL;
    const uint64_t want_value = 42ULL;
    fx.vcall(queue, 5, {I(fake_fence), I(want_value)});  // EnqueueSignal
    fx.vcall(queue, 4, {I(status), I(0)});               // EnqueueStatus
    fx.vcall(queue, 6);                                  // Submit
    CHECK(fx.wait_complete(status, 0));
    CHECK(s_calls.load(std::memory_order_acquire) == 1);
    CHECK(s_fence.load(std::memory_order_acquire) == fake_fence);
    CHECK(s_value.load(std::memory_order_acquire) == want_value);

    ga::set_dstorage_fence_signal_hook(nullptr);
    fx.vcall(queue, 8);
    CHECK(fx.vcall(status, 2) == 0);
    CHECK(fx.vcall(queue, 2) == 0);
    CHECK(fx.vcall(factory, 2) == 1);
}

// Orch-24: IGameInputDevice slots 5-8 (battery & FFB) and IGameInput slots 10-11 (guide/keyboard callbacks).
void test_game_input_battery_ffb_and_callbacks() {
    InputFixture fx;
    const uint64_t gi = fx.game_input();
    HResult hr = 0;
    const uint64_t r = fx.reading(gi, ga::kGameInputKindGamepad, 0, &hr);
    CHECK(hr == 0 && r != 0);
    const uint64_t dev_out = fx.out_slot();
    fx.vcall(r, 6, {I(dev_out)});
    const uint64_t pad = load64(dev_out);
    CHECK(pad != 0);

    // Slot 5: GetBatteryState writes wired battery defaults (remaining/full=1.0, status=NotPresent=0).
    const uint64_t bat_va = com::guest_alloc(20);
    std::vector<uint8_t> sentinel(20, 0xCC);
    CHECK(com::write_guest(bat_va, sentinel.data(), sentinel.size()));
    fx.vcall(pad, 5, {I(bat_va)});
    struct BatteryState {
        float charge_rate;
        float max_charge_rate;
        float remaining_capacity;
        float full_charge_capacity;
        uint32_t status;
    } bat{};
    CHECK(com::read_guest(bat_va, bat));
    CHECK(bat.remaining_capacity == 1.0f && bat.full_charge_capacity == 1.0f && bat.status == 0u);

    // Slot 6: CreateForceFeedbackEffect clears out pointer and returns E_NOTIMPL.
    const uint64_t ffb_out = fx.out_slot();
    CHECK(com::write_guest(ffb_out, uint64_t{0xDEADBEEFULL}));
    CHECK(as_hr(fx.vcall(pad, 6, {I(0), I(0), I(ffb_out)})) == com::E_NOTIMPL_HR);
    CHECK(load64(ffb_out) == 0);

    // Slot 7 & 8: IsForceFeedbackMotorPoweredOn -> false; SetForceFeedbackMotorGain -> safe no-op.
    CHECK((fx.vcall(pad, 7, {I(0)}) & 0xFFu) == 0u);
    fx.vcall(pad, 8, {I(0), F(0.5f)});

    // IGameInput slots 10 & 11: RegisterGuideButtonCallback / RegisterKeyboardLayoutCallback.
    const uint64_t tok1 = fx.out_slot();
    const uint64_t tok2 = fx.out_slot();
    CHECK(as_hr(fx.vcall(gi, 10, {I(0), I(0), I(kGuestDeviceCallback), I(tok1)})) == 0);
    CHECK(as_hr(fx.vcall(gi, 11, {I(0), I(0), I(kGuestDeviceCallback), I(tok2)})) == 0);
    CHECK(load64(tok1) != 0 && load64(tok2) != 0 && load64(tok1) != load64(tok2));
    CHECK(as_hr(fx.vcall(gi, 10, {I(0), I(0), I(0), I(tok1)})) == com::E_INVALIDARG_HR);
    CHECK((fx.vcall(gi, 13, {I(load64(tok1)), I(0)}) & 0xFFu) == 1u);
    fx.vcall(gi, 12, {I(load64(tok2))});
    CHECK((fx.vcall(gi, 13, {I(load64(tok2)), I(0)}) & 0xFFu) == 0u);

    CHECK(fx.vcall(pad, 2) >= 1);
    CHECK(fx.vcall(r, 2) == 0);
}

// Orch-24: XApu 10 ms (480-frame) stereo decode, command-5 reset, and dequeue invalid-output preservation.
void test_xapu_10ms_command5_and_dequeue_error() {
    Fixture fx;
    const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
    const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
    const uint64_t count = fx.export_address("xapu.dll", "XApuGetResultCount");
    const uint64_t dequeue = fx.export_address("xapu.dll", "XApuDequeueResult");
    const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");
    const uint64_t params = com::guest_alloc(0x18);
    const uint64_t p2 = com::guest_alloc(0x10);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(connect, {I(params), I(p2), I(out)})) == 0);
    const uint64_t handle = load64(out);
    const uint64_t shared = load64(p2);

    // Encode a 10 ms (480-frame) stereo Opus packet when libopus is present.
    std::vector<uint8_t> pkt10 = {0xFC, 0xFF, 0xFE};
#if defined(PLAYGTA6_HAVE_OPUS)
    {
        int err = 0;
        OpusEncoder* enc = opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &err);
        CHECK(enc != nullptr && err == OPUS_OK);
        std::vector<float> pcm(480 * 2, 0.25f);
        pkt10.assign(0x280, 0);
        const int n = opus_encode_float(enc, pcm.data(), 480, pkt10.data(), static_cast<opus_int32>(pkt10.size()));
        CHECK(n > 0);
        pkt10.resize(n > 0 ? n : 1);
        opus_encoder_destroy(enc);
    }
#endif

    const uint64_t c = com::guest_alloc(0x40);
    const uint64_t input = shared + 0x280;
    const uint64_t output = shared + 0x14000 + 0x1E00;
    CHECK(com::write_guest(input, pkt10.data(), pkt10.size()));
    uint8_t cmd[0x40] = {};
    const uint32_t type = 3;
    const uint32_t voice = 11;
    const float rate = 48000.0f;
    const uint32_t skip = 0;
    const uint32_t frames = 480;
    const uint32_t bytes = static_cast<uint32_t>(pkt10.size());
    const uint32_t capacity = 2 * 480 * sizeof(float);  // 2 channels * 480 frames = 3840 bytes
    std::memcpy(cmd + 0x00, &type, 4);
    std::memcpy(cmd + 0x04, &voice, 4);
    std::memcpy(cmd + 0x1C, &rate, 4);
    std::memcpy(cmd + 0x20, &skip, 4);
    std::memcpy(cmd + 0x24, &frames, 4);
    std::memcpy(cmd + 0x28, &bytes, 4);
    std::memcpy(cmd + 0x2C, &input, 8);
    std::memcpy(cmd + 0x34, &capacity, 4);
    std::memcpy(cmd + 0x38, &output, 8);
    CHECK(com::write_guest(c, cmd, sizeof(cmd)));
    CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);

    // Command 5 resets the voice decoder state cleanly and posts a result.
    const uint32_t reset_head[2] = {5, voice};
    CHECK(com::write_guest(c, reset_head, sizeof(reset_head)));
    CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(c), I(0)})) == 0);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 2);

    // Invalid destination VA must return E_POINTER without popping the queued result.
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(0x10)})) == com::E_POINTER_HR);
    CHECK(static_cast<uint32_t>(fx.dcall(count, {I(handle), I(0)})) == 2);

    const uint64_t result = com::guest_alloc(0x38);
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
    CHECK(load32(result) == 3 && load32(result + 4) == voice);
    if (xapu_opus_available()) {
        CHECK(load32(result + 0x34) == capacity);
    }
    CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(result)})) == 0);
    CHECK(load32(result) == 5 && load32(result + 4) == voice);
    CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
}

// Orch-24: SpatialAudio SetEndOfStream(frameCount) mixes partial tail zero-padded to 480 frames,
// SpatialStreamObj::Reset enforces stopped state and clears objects, and min==0 dynamic objects succeed.
void test_mmdevice_end_of_stream_and_reset() {
    namespace ad = playgta6::os::audio_downmix;
    AudioFixture fx;
    const uint64_t dev = fx.default_endpoint(fx.enumerator());
    const uint64_t sac = fx.activate(dev, kIidSpatialAudioClient);
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.vcall(sac, 6, {I(out)})) == 0);  // GetSupportedAudioObjectFormatEnumerator
    const uint64_t formats = load64(out);
    CHECK(as_hr(fx.vcall(formats, 4, {I(0), I(out)})) == 0);
    const uint64_t fmt = load64(out);

    const win32::Handle event = win32::CreateEventW(nullptr, false, false, nullptr);
    const uint64_t params = com::guest_alloc(0x28);
    // static mask FrontLeft (0x2), minDynamic=0, maxDynamic=8 (optional dynamic objects allowed)
    CHECK(com::write_guest(params, fmt) && com::write_guest(params + 8, uint32_t{0x2}) &&
          com::write_guest(params + 12, uint32_t{0}) && com::write_guest(params + 16, uint32_t{8}) &&
          com::write_guest(params + 20, uint32_t{6}) && com::write_guest(params + 24, uint64_t{event}));
    const uint64_t pv = com::guest_alloc(24);
    CHECK(com::write_guest(pv, uint16_t{65}) && com::write_guest(pv + 8, uint32_t{0x28}) &&
          com::write_guest(pv + 16, params));
    CHECK(as_hr(fx.vcall(sac, 10, {I(pv), I(fx.guid(kIidSpatialStream)), I(out)})) == 0);
    const uint64_t stream = load64(out);
    CHECK(as_hr(fx.vcall(stream, 5)) == 0);  // Start

    // Reset while started must fail (AUDCLNT_E_NOT_STOPPED).
    CHECK(as_hr(fx.vcall(stream, 7)) < 0);

    const uint64_t frames = com::guest_alloc(8);
    const uint64_t buf = com::guest_alloc(16);
    CHECK(as_hr(fx.vcall(stream, 8, {I(frames), I(frames + 4)})) == 0);  // Begin
    CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == 0);           // Activate FrontLeft
    const uint64_t obj = load64(out);
    CHECK(as_hr(fx.vcall(obj, 3, {I(buf), I(buf + 8)})) == 0);           // GetBuffer
    std::vector<float> samples(480, 0.5f);
    CHECK(com::write_guest(load64(buf), samples.data(), samples.size() * sizeof(float)));
    CHECK(as_hr(fx.vcall(obj, 4, {I(100)})) == 0);  // SetEndOfStream(100)
    const uint64_t active_va = com::guest_alloc(4);
    CHECK(as_hr(fx.vcall(obj, 5, {I(active_va)})) == 0 && load32(active_va) == 1u);  // active until End
    CHECK(as_hr(fx.vcall(stream, 9)) == 0);  // EndUpdatingAudioObjects mixes 100 frames + 380 zeros
    CHECK(as_hr(fx.vcall(obj, 5, {I(active_va)})) == 0 && load32(active_va) == 0u);  // now inactive

    ga::audio_engine_tick();
    std::vector<float> pcm(480 * 2);
    CHECK(ad::ring_pop(ad::runtime_ring(), pcm.data(), pcm.size()) == pcm.size());
    CHECK(std::fabs(pcm[0] - 0.5f) < 1e-5f && std::fabs(pcm[99 * 2] - 0.5f) < 1e-5f);
    CHECK(pcm[100 * 2] == 0.0f && pcm[479 * 2] == 0.0f);

    // Stop then Reset succeeds and clears active objects so FrontLeft can be re-activated.
    CHECK(as_hr(fx.vcall(stream, 6)) == 0);  // Stop
    CHECK(as_hr(fx.vcall(stream, 7)) == 0);  // Reset
    CHECK(as_hr(fx.vcall(stream, 10, {I(0x2), I(out)})) == 0);
    const uint64_t obj2 = load64(out);
    CHECK(obj2 != 0 && obj2 != obj);

    for (const uint64_t o : {obj2, obj, stream, formats, sac, dev}) {
        fx.vcall(o, 2);
    }
    win32::CloseHandle(event);
}

// Synthetic public COM slot 9 benchmark. Setup, oracle and full output checks are not timed.
int benchmark_texture_mip(int argc, char** argv) {
    if (argc != 11) {
        std::fprintf(stderr, "usage: --benchmark-texture-mip width height format layout mips mip padding iterations translated\n");
        return 2;
    }
    const auto number = [&](int i) { return static_cast<uint32_t>(std::strtoul(argv[i], nullptr, 0)); };
    const uint32_t width = number(2), height = number(3), format = number(4), layout = number(5);
    const uint32_t mips = number(6), mip = number(7), padding = number(8), iterations = number(9), translated = number(10);
    if (!width || !height || width > 4096 || height > 4096 || !mips || mips > 13 || mip >= mips || padding > 256 ||
        !iterations || iterations > 1000 || translated > 1 || (format != 28 && format != 71)) return 2;
    Fixture fx;
    namespace gx = playgta6::gpu::gfx10;
    namespace gw = playgta6::os::guest_window;
    const gx::TextureLayoutDesc td{format, width, height, 1, mips, layout, 0};
    const size_t chain = gx::surface_bytes(td);
    if (!chain) return 2;
    const auto bytes = pattern_data(chain);
    const auto fg = gx::format_geometry(format);
    const uint32_t row = (std::max(1u, width >> mip) + fg.block_width - 1) / fg.block_width * fg.bytes_per_block;
    const uint32_t rows = (std::max(1u, height >> mip) + fg.block_height - 1) / fg.block_height;
    const uint32_t pitch = row + padding;
    const size_t out_bytes = size_t{pitch} * rows + 17;
    std::vector<uint8_t> tight;
    CHECK(gx::detile_from_surface(td, mip, bytes.data(), bytes.size(), tight).ok);
    std::vector<uint8_t> expected(out_bytes, 0xCD);
    for (uint32_t y = 0; y < rows; ++y) std::memcpy(expected.data() + size_t{y} * pitch, tight.data() + size_t{y} * row, row);
    const uint64_t create = fx.export_address("xg_xs.dll", "XGCreateTextureComputer");
    const uint64_t desc = xg_desc(3, width, height, 1, mips, format);
    CHECK(com::write_guest(desc + 0x2C, layout));
    const uint64_t out = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(desc), I(out)})) == 0);
    const uint64_t comp = load64(out);
    uint64_t src = com::guest_alloc(chain);
    if (translated) {
        const uint64_t slots = (chain + gw::kSlotBytes - 1) / gw::kSlotBytes;
        const uint64_t pages = fx.arena.virtual_alloc(0, (slots + 1) * gw::kSlotBytes,
            os::kMemReserve | os::kMemCommit, os::PageProtect::ReadWrite);
        CHECK(pages != 0);
        gw::reset_for_testing();
        gw::set_enabled(true);
        for (uint64_t i = 0; i < slots; ++i) CHECK(gw::map_slot(gw::kWindowBase + i * gw::kSlotBytes,
            fx.arena.translate(pages + (i == 0 ? 0 : i + 1) * gw::kSlotBytes)));
        src = gw::kWindowBase;
    }
    CHECK(com::write_guest(src, bytes.data(), bytes.size()));
    const uint64_t dst = com::guest_alloc(out_bytes);
    CHECK(com::write_guest(dst, std::vector<uint8_t>(out_bytes, 0xCD).data(), out_bytes));
    const auto run = [&]() { return as_hr(fx.vcall(comp, 9, {I(dst), I(0), I(mip), I(0), I(src), I(pitch), I(out_bytes)})); };
    CHECK(run() == 0);
    const auto cpu_start = std::clock();
    const auto wall_start = std::chrono::steady_clock::now();
    bool calls_ok = true;
    for (uint32_t i = 0; i < iterations; ++i) calls_ok = run() == 0 && calls_ok;
    const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_start).count();
    const double cpu_ms = 1000.0 * (std::clock() - cpu_start) / CLOCKS_PER_SEC;
    const auto actual = guest_bytes(dst, out_bytes);
    CHECK(calls_ok && actual == expected);
    uint64_t hash = 0xcbf29ce484222325ull;
    for (uint8_t byte : actual) hash = (hash ^ byte) * 0x100000001b3ull;
    const auto placement = gx::mip_placement(td, mip);
    gw::reset_for_testing();
    CHECK(fx.vcall(comp, 1) == 0);
    std::printf("{\"width\":%u,\"height\":%u,\"format\":%u,\"mips\":%u,\"mip\":%u,\"translated\":%s,"
                "\"chain_bytes\":%zu,\"mip_span_bytes\":%llu,\"in_tail\":%s,\"output_bytes\":%zu,\"iterations\":%u,"
                "\"wall_ms\":%.6f,\"cpu_ms\":%.6f,\"output_hash\":\"%016llx\",\"correct\":%s}\n",
                width, height, format, mips, mip, translated ? "true" : "false", chain,
                static_cast<unsigned long long>(placement.size_bytes), placement.in_tail ? "true" : "false",
                out_bytes, iterations, wall_ms, cpu_ms, static_cast<unsigned long long>(hash), g_failures == 0 ? "true" : "false");
    return g_failures == 0 ? 0 : 1;
}

void test_game_input_hotpath_and_xg_fastpaths() {
    InputFixture fx;
    const uint64_t gi = fx.game_input();

    // 1. Stick sanitization fast paths: inside unit disk preserved (direction + deadzone-remapped magnitude),
    //    diagonal clamped to unit circle, NaN / Inf sanitized to 0.0f.
    fx.set_input(os::input_button::kGamepadA, 0.3f, -0.4f, 0.25f);
    bool ok = false;
    const uint64_t r_inside = fx.reading(gi, ga::kGameInputKindGamepad);
    ga::GameInputGamepadState s = fx.gamepad(r_inside, &ok);
    CHECK(ok);
    const float inside_len = std::hypot(s.left_thumbstick_x, s.left_thumbstick_y);
    CHECK(inside_len > 0.4f && inside_len <= 0.51f);
    CHECK(s.left_thumbstick_x > 0.0f && s.left_thumbstick_y < 0.0f);
    CHECK(std::fabs(s.left_thumbstick_x / (-s.left_thumbstick_y) - 0.75f) < 1e-4f);
    const uint64_t seq_inside = fx.vcall(r_inside, 4, {I(ga::kGameInputKindGamepad)});
    CHECK(fx.vcall(r_inside, 2) == 0);

    // Unchanged frame polling fast path: repeated GetCurrentReading returns the same sequence
    // with zero live-object or guest-heap growth (reusing a single output slot).
    const uint64_t frame_out = fx.out_slot();
    const com::BridgeStats stats_before = com::bridge_stats();
    for (int i = 0; i < 64; ++i) {
        CHECK(as_hr(fx.vcall(gi, 4, {I(ga::kGameInputKindGamepad), I(0), I(frame_out)})) == 0);
        const uint64_t r_same = load64(frame_out);
        CHECK(fx.vcall(r_same, 4, {I(ga::kGameInputKindGamepad)}) == seq_inside);
        CHECK(fx.vcall(r_same, 2) == 0);
    }
    const com::BridgeStats stats_after = com::bridge_stats();
    CHECK(stats_after.live_objects == stats_before.live_objects);
    CHECK(stats_after.guest_bytes_in_use == stats_before.guest_bytes_in_use);

    // Outside unit disk (1.0, 1.0) -> normalized to (~0.7071, ~0.7071).
    fx.set_input(0, 1.0f, 1.0f, 0.0f);
    const uint64_t r_diag = fx.reading(gi, ga::kGameInputKindGamepad);
    s = fx.gamepad(r_diag, &ok);
    CHECK(ok);
    const float diag_len = std::hypot(s.left_thumbstick_x, s.left_thumbstick_y);
    CHECK(std::fabs(diag_len - 1.0f) < 1e-4f);
    CHECK(std::fabs(s.left_thumbstick_x - s.left_thumbstick_y) < 1e-5f);
    CHECK(fx.vcall(r_diag, 2) == 0);

    // Non-finite stick components sanitized to 0.0f.
    fx.set_input(0, std::nanf(""), HUGE_VALF, 0.0f);
    const uint64_t r_nan = fx.reading(gi, ga::kGameInputKindGamepad);
    s = fx.gamepad(r_nan, &ok);
    CHECK(ok);
    CHECK(s.left_thumbstick_x == 0.0f && s.left_thumbstick_y == 0.0f);
    CHECK(fx.vcall(r_nan, 2) == 0);

    // 2. Lock-free GetCurrentTimestamp() monotonicity under rapid polling.
    uint64_t prev_ts = fx.vcall(gi, 3);
    for (int i = 0; i < 200; ++i) {
        const uint64_t ts = fx.vcall(gi, 3);
        CHECK(ts >= prev_ts);
        prev_ts = ts;
    }

    // 3. Lock-free seqlock RumbleStore: concurrent reader observes consistent motor quadruples.
    const uint64_t r_dev = fx.reading(gi, ga::kGameInputKindGamepad);
    const uint64_t dev_out = fx.out_slot();
    fx.vcall(r_dev, 6, {I(dev_out)});
    const uint64_t pad = load64(dev_out);
    CHECK(pad != 0);
    CHECK(fx.vcall(r_dev, 2) == 0);

    const uint64_t rumble_va = com::guest_alloc(sizeof(ga::GameInputRumbleParams));
    std::atomic<bool> stop{false};
    std::atomic<int> torn_reads{0};
    std::thread reader([&] {
        while (!stop.load(std::memory_order_acquire)) {
            const ga::GameInputRumbleParams p = ga::virtual_gamepad_rumble();
            if (p.low_frequency != p.high_frequency || p.low_frequency != p.left_trigger ||
                p.low_frequency != p.right_trigger) {
                torn_reads.fetch_add(1, std::memory_order_relaxed);
            }
            const os::RumbleTelemetry t = os::game_input_rumble_telemetry();
            if (t.last_low_frequency != t.last_high_frequency ||
                t.last_low_frequency != t.last_left_trigger ||
                t.last_low_frequency != t.last_right_trigger) {
                torn_reads.fetch_add(1, std::memory_order_relaxed);
            }
        }
    });
    for (int i = 0; i < 400; ++i) {
        const float v = static_cast<float>(i % 101) / 100.0f;
        const ga::GameInputRumbleParams rp{v, v, v, v};
        CHECK(com::write_guest(rumble_va, rp));
        fx.vcall(pad, 10, {I(rumble_va)});
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    CHECK(torn_reads.load() == 0);
    CHECK(os::game_input_rumble_telemetry().set_calls >= 400u);
    CHECK(fx.vcall(pad, 2) >= 1);

    // 4. XgComputer tight-packed & strided copy round-trip + large batched GetResourceTiling (>64 subresources).
    const uint64_t create = fx.export_address("xg_xs.dll", "XGCreateTextureComputer");
    const uint64_t tdesc = xg_desc(3, 256, 256, 16, 9, 98);  // 16 slices * 9 mips = 144 subresources (>64 batch)
    CHECK(com::write_guest(tdesc + 0x2C, uint32_t{0x10A}));
    const uint64_t tout = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(tdesc), I(tout)})) == 0);
    const uint64_t comp = load64(tout);
    const uint64_t num_tiles = com::guest_alloc(4);
    const uint64_t packed = com::guest_alloc(sizeof(ga::XgPackedMipInfo));
    const uint64_t shape = com::guest_alloc(sizeof(ga::XgTileShape));
    const uint64_t count = com::guest_alloc(4);
    const uint64_t tilings = com::guest_alloc(144 * sizeof(ga::XgSubresourceTiling));
    uint32_t cap = 144;
    CHECK(com::write_guest(count, cap));
    fx.vcall(comp, 10, {I(num_tiles), I(packed), I(shape), I(count), I(0), I(tilings)});
    uint32_t written = 0;
    CHECK(com::read_guest(count, written));
    CHECK(written == 144u);
    ga::XgSubresourceTiling first_s{};
    ga::XgSubresourceTiling last_s{};
    CHECK(com::read_guest(tilings, first_s));
    CHECK(com::read_guest(tilings + 143ull * sizeof(ga::XgSubresourceTiling), last_s));
    CHECK(first_s.width_in_tiles >= 1);
    CHECK(last_s.start_tile_index_in_overall_resource == ga::kXgPackedTile);
    CHECK(fx.vcall(comp, 1) == 0);

    // Tight-packed (pitch == row_bytes) and strided (pitch > row_bytes) copy_into_tiled / copy_from_tiled.
    const uint64_t rdesc = xg_desc(3, 64, 64, 1, 1, 28);  // RGBA8 64x64
    CHECK(com::write_guest(rdesc + 0x2C, uint32_t{0x10A}));
    const uint64_t rout = fx.out_slot();
    CHECK(as_hr(fx.dcall(create, {I(rdesc), I(rout)})) == 0);
    const uint64_t rcomp = load64(rout);
    const uint64_t layout_va = com::guest_alloc(ga::kXgResourceLayoutSize);
    CHECK(as_hr(fx.vcall(rcomp, 2, {I(layout_va)})) == 0);
    uint64_t surface_size = 0;
    CHECK(com::read_guest(layout_va, surface_size));
    CHECK(surface_size > 0);
    const uint64_t tiled_va = com::guest_alloc(surface_size);
    const uint32_t row_bytes = 64u * 4u;
    const auto linear_src = pattern_data(size_t{row_bytes} * 64u);
    const uint64_t tight_src_va = com::guest_alloc(linear_src.size());
    const uint64_t tight_dst_va = com::guest_alloc(linear_src.size());
    CHECK(com::write_guest(tight_src_va, linear_src.data(), linear_src.size()));
    CHECK(as_hr(fx.vcall(rcomp, 8, {I(tiled_va), I(0), I(0), I(tight_src_va), I(row_bytes),
                                    I(linear_src.size())})) == 0);
    CHECK(as_hr(fx.vcall(rcomp, 9, {I(tight_dst_va), I(0), I(0), I(0), I(tiled_va), I(row_bytes),
                                    I(linear_src.size())})) == 0);
    CHECK(guest_bytes(tight_dst_va, linear_src.size()) == linear_src);

    // Strided path (pitch = row_bytes + 64).
    const uint32_t strided_pitch = row_bytes + 64u;
    std::vector<uint8_t> strided_src(size_t{strided_pitch} * 64u, 0xA5);
    for (uint32_t y = 0; y < 64u; ++y) {
        std::memcpy(strided_src.data() + size_t{y} * strided_pitch,
                    linear_src.data() + size_t{y} * row_bytes, row_bytes);
    }
    const uint64_t strided_src_va = com::guest_alloc(strided_src.size());
    const uint64_t strided_dst_va = com::guest_alloc(strided_src.size());
    CHECK(com::write_guest(strided_src_va, strided_src.data(), strided_src.size()));
    CHECK(com::write_guest(strided_dst_va, std::vector<uint8_t>(strided_src.size(), 0x5A).data(),
                           strided_src.size()));
    CHECK(as_hr(fx.vcall(rcomp, 8, {I(tiled_va), I(0), I(0), I(strided_src_va), I(strided_pitch),
                                    I(strided_src.size())})) == 0);
    CHECK(as_hr(fx.vcall(rcomp, 9, {I(strided_dst_va), I(0), I(0), I(0), I(tiled_va), I(strided_pitch),
                                    I(strided_src.size())})) == 0);
    const auto strided_out = guest_bytes(strided_dst_va, strided_src.size());
    for (uint32_t y = 0; y < 64u; ++y) {
        CHECK(std::memcmp(strided_out.data() + size_t{y} * strided_pitch,
                          linear_src.data() + size_t{y} * row_bytes, row_bytes) == 0);
    }
    CHECK(fx.vcall(rcomp, 1) == 0);
}

void test_media_hotpaths_steady_state_and_concurrency() {
    // 1. DirectStorage guest queue: CircularRing wrap-around, UninitByteBuffer reuse across
    //    varying sizes, disjoint zero-copy source_memory fast path AND overlapping fallback!
    {
        Fixture fx;
        const std::vector<uint8_t> raw = pattern_data(128u * 1024u);
        const std::vector<uint8_t> zraw = zlib_stored(raw);
        os::scarlett::register_dstorage_virtual_file("G:\\media\\stream.bin", raw);
        os::scarlett::register_dstorage_virtual_file("G:\\media\\stream.zbin", zraw);

        const uint64_t factory = fx.factory();
        const uint64_t f_raw = fx.open_file(factory, u"G:\\media\\stream.bin");
        const uint64_t f_z = fx.open_file(factory, u"G:\\media\\stream.zbin");
        const uint64_t queue = fx.create_queue(factory, 16);  // small ring so 120 batches wrap repeatedly
        const uint64_t status = fx.create_status(factory, 4);
        const uint64_t dst = com::guest_alloc(128u * 1024u);
        const uint64_t src_mem = com::guest_alloc(16384u);
        const std::vector<uint8_t> mem_plain = pattern_data(4096u);
        const std::vector<uint8_t> mem_zlib = zlib_stored(mem_plain);
        CHECK(com::write_guest(src_mem, mem_plain.data(), mem_plain.size()));
        CHECK(com::write_guest(src_mem + 8192u, mem_zlib.data(), mem_zlib.size()));

        // Varying sizes + coalesced reads + zlib reads exercising UninitByteBuffer reuse (no stale bytes).
        const uint32_t sizes[] = {512u, 65536u, 2048u, 32768u, 1024u};
        for (uint32_t iter = 0; iter < 80u; ++iter) {
            const uint32_t sz = sizes[iter % 5u];
            const uint32_t off = (iter * 1021u) % (static_cast<uint32_t>(raw.size()) - sz);
            const uint32_t slot = iter & 3u;
            fx.enqueue(queue, file_request(f_raw, off, sz, dst, sz));
            fx.vcall(queue, 4, {I(status), I(slot)});
            fx.vcall(queue, 6);
            CHECK(fx.wait_complete(status, slot));
            CHECK(as_hr(fx.vcall(status, 4, {I(slot)})) == 0);
            const std::vector<uint8_t> got = guest_bytes(dst, sz);
            CHECK(std::memcmp(got.data(), raw.data() + off, sz) == 0);
        }

        // Compressed file read into dst after smaller reads.
        ga::DStorageRequest zr = file_request(f_z, 0, static_cast<uint32_t>(zraw.size()), dst,
                                              static_cast<uint32_t>(raw.size()));
        zr.options = ga::kDStorageOptionZlib;
        fx.enqueue(queue, zr);
        fx.vcall(queue, 4, {I(status), I(0)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 0));
        CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
        CHECK(guest_bytes(dst, raw.size()) == raw);

        // Disjoint source_memory uncompressed + zlib fast paths (zero staging copy).
        ga::DStorageRequest mr{};
        mr.options = ga::kDStorageOptionSourceMemory;
        mr.source = src_mem;
        mr.source_size = static_cast<uint32_t>(mem_plain.size());
        mr.destination = dst;
        mr.destination_size = static_cast<uint32_t>(mem_plain.size());
        fx.enqueue(queue, mr);
        fx.vcall(queue, 4, {I(status), I(1)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 1));
        CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == 0);
        CHECK(guest_bytes(dst, mem_plain.size()) == mem_plain);

        ga::DStorageRequest mzr{};
        mzr.options = ga::kDStorageOptionSourceMemory | ga::kDStorageOptionZlib;
        mzr.source = src_mem + 8192u;
        mzr.source_size = static_cast<uint32_t>(mem_zlib.size());
        mzr.destination = dst + 16384u;
        mzr.destination_size = static_cast<uint32_t>(mem_plain.size());
        fx.enqueue(queue, mzr);
        fx.vcall(queue, 4, {I(status), I(2)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 2));
        CHECK(as_hr(fx.vcall(status, 4, {I(2)})) == 0);
        CHECK(guest_bytes(dst + 16384u, mem_plain.size()) == mem_plain);

        // Overlapping source_memory range (dst overlaps src+512) MUST fall back to staging cleanly!
        const uint64_t overlap_buf = com::guest_alloc(8192u);
        CHECK(com::write_guest(overlap_buf, mem_plain.data(), mem_plain.size()));
        ga::DStorageRequest ov{};
        ov.options = ga::kDStorageOptionSourceMemory;
        ov.source = overlap_buf;
        ov.source_size = static_cast<uint32_t>(mem_plain.size());
        ov.destination = overlap_buf + 512u;
        ov.destination_size = static_cast<uint32_t>(mem_plain.size());
        fx.enqueue(queue, ov);
        fx.vcall(queue, 4, {I(status), I(3)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 3));
        CHECK(as_hr(fx.vcall(status, 4, {I(3)})) == 0);
        CHECK(guest_bytes(overlap_buf + 512u, mem_plain.size()) == mem_plain);

        fx.vcall(queue, 8);  // Close cleanly
    }

    // 2. XApu per-connection ring wrap-around + fast_voices (0..127) + overflow voice (>127) + clean disconnect.
    {
        Fixture fx;
        const uint64_t connect = fx.export_address("xapu.dll", "XApuConnect");
        const uint64_t enqueue = fx.export_address("xapu.dll", "XApuEnqueueCommand");
        const uint64_t get_count = fx.export_address("xapu.dll", "XApuGetResultCount");
        const uint64_t dequeue = fx.export_address("xapu.dll", "XApuDequeueResult");
        const uint64_t disconnect = fx.export_address("xapu.dll", "XApuDisconnect");

        const uint64_t params = com::guest_alloc(64);
        const uint64_t shared = com::guest_alloc(16);
        const uint64_t out = fx.out_slot();
        CHECK(as_hr(fx.dcall(connect, {I(params), I(shared), I(out)})) == 0);
        const uint64_t handle = load64(out);
        CHECK(handle != 0);

        const uint64_t cmd_va = com::guest_alloc(64);
        const uint64_t res_va = com::guest_alloc(64);
        // Enqueue 120 commands across voices 0..15 and overflow voice 135 while draining in batches
        // to force XApuResultRing growth and wrap-around.
        for (uint32_t iter = 0; iter < 120u; ++iter) {
            const uint32_t voice = (iter % 10u == 0u) ? 135u : (iter & 15u);
            const uint32_t head[2] = {(iter & 1u) ? 2u : 1u, voice};
            CHECK(com::write_guest(cmd_va, head, sizeof(head)));
            CHECK(as_hr(fx.dcall(enqueue, {I(handle), I(cmd_va), I(0)})) == 0);
            if (iter >= 20u) {
                const uint32_t exp_iter = iter - 20u;
                const uint32_t exp_voice = (exp_iter % 10u == 0u) ? 135u : (exp_iter & 15u);
                const uint32_t exp_type = (exp_iter & 1u) ? 2u : 1u;
                CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(res_va)})) == 0);
                uint32_t got[2] = {};
                CHECK(com::read_guest(res_va, got, sizeof(got)));
                CHECK(got[0] == exp_type && got[1] == exp_voice);
            }
        }
        CHECK(fx.dcall(get_count, {I(handle), I(0)}) == 20u);
        for (uint32_t i = 0; i < 20u; ++i) {
            CHECK(as_hr(fx.dcall(dequeue, {I(handle), I(res_va)})) == 0);
        }
        CHECK(fx.dcall(get_count, {I(handle), I(0)}) == 0u);
        CHECK(as_hr(fx.dcall(disconnect, {I(handle)})) == 0);
    }

    // 3. MMDevice spatial audio steady-state 48 kHz stereo PCM parity + lock-free ReadGuard/Reset.
    {
        AudioFixture fx;
        playgta6::os::audio_downmix::reset();
        const uint64_t dev = fx.default_endpoint(fx.enumerator());
        const uint64_t spatial_client = fx.activate(dev, kIidSpatialAudioClient);
        CHECK(spatial_client != 0);

        const uint64_t fmt_out = fx.out_slot();
        CHECK(as_hr(fx.vcall(spatial_client, 6, {I(fmt_out)})) == 0);
        const uint64_t formats = load64(fmt_out);
        CHECK(as_hr(fx.vcall(formats, 4, {I(0), I(fmt_out)})) == 0);
        const uint64_t fmt_va = load64(fmt_out);

        const win32::Handle ev = win32::CreateEventW(nullptr, false, false, nullptr);
        const uint64_t act_va = com::guest_alloc(0x28);
        CHECK(com::write_guest(act_va, fmt_va) && com::write_guest(act_va + 8, uint32_t{0x6u /* FL | FR */}) &&
              com::write_guest(act_va + 20, uint32_t{6}) && com::write_guest(act_va + 24, uint64_t{ev}));
        const uint64_t pv_va = com::guest_alloc(24);
        CHECK(com::write_guest(pv_va, uint16_t{65}) && com::write_guest(pv_va + 8, uint32_t{0x28}) &&
              com::write_guest(pv_va + 16, act_va));
        const uint64_t stream_out = fx.out_slot();
        CHECK(as_hr(fx.vcall(spatial_client, 10, {I(pv_va), I(fx.guid(kIidSpatialStream)), I(stream_out)})) == 0);
        const uint64_t stream = load64(stream_out);
        CHECK(stream != 0);
        CHECK(as_hr(fx.vcall(stream, 5)) == 0);  // Start

        const uint64_t fl_out = fx.out_slot();
        const uint64_t fr_out = fx.out_slot();
        CHECK(as_hr(fx.vcall(stream, 10, {I(0x2u /* FrontLeft */), I(fl_out)})) == 0);
        CHECK(as_hr(fx.vcall(stream, 10, {I(0x4u /* FrontRight */), I(fr_out)})) == 0);
        const uint64_t fl = load64(fl_out);
        const uint64_t fr = load64(fr_out);
        CHECK(fl != 0 && fr != 0);

        const uint64_t dyn_va = com::guest_alloc(4);
        const uint64_t frames_va = com::guest_alloc(4);
        const uint64_t buf_out = fx.out_slot();
        const uint64_t len_va = com::guest_alloc(4);
        std::vector<float> fl_pcm(480u);
        std::vector<float> fr_pcm(480u);
        std::vector<float> popped(480u * 2u);
        auto& ring = playgta6::os::audio_downmix::runtime_ring();

        for (uint32_t pass = 0; pass < 12u; ++pass) {
            CHECK(as_hr(fx.vcall(stream, 8, {I(dyn_va), I(frames_va)})) == 0);  // BeginUpdatingAudioObjects
            CHECK(load32(frames_va) == 480u);
            for (uint32_t i = 0; i < 480u; ++i) {
                fl_pcm[i] = static_cast<float>((pass + 1u) * 0.02f);
                fr_pcm[i] = -static_cast<float>((pass + 1u) * 0.015f);
            }
            CHECK(as_hr(fx.vcall(fl, 3, {I(buf_out), I(len_va)})) == 0);
            CHECK(com::write_guest(load64(buf_out), fl_pcm.data(), fl_pcm.size() * sizeof(float)));
            CHECK(as_hr(fx.vcall(fr, 3, {I(buf_out), I(len_va)})) == 0);
            CHECK(com::write_guest(load64(buf_out), fr_pcm.data(), fr_pcm.size() * sizeof(float)));
            CHECK(as_hr(fx.vcall(stream, 9)) == 0);  // EndUpdatingAudioObjects
            ga::audio_engine_tick();
            CHECK(playgta6::os::audio_downmix::ring_pop(ring, popped.data(), popped.size()) == popped.size());
            bool match = true;
            for (uint32_t i = 0; i < 480u; ++i) {
                if (popped[2 * i] != fl_pcm[i] || popped[2 * i + 1] != fr_pcm[i]) {
                    match = false;
                    break;
                }
            }
            CHECK(match);
        }

        // Stop + Reset (detaches objects and frees buffers cleanly).
        CHECK(as_hr(fx.vcall(stream, 6)) == 0);
        CHECK(as_hr(fx.vcall(stream, 7)) == 0);
        // Detached object's GetBuffer must fail with AUDCLNT_E_OUT_OF_ORDER without touching stream.
        CHECK(as_hr(fx.vcall(fl, 3, {I(buf_out), I(len_va)})) == static_cast<ga::HResult>(0x88890007u));
        win32::CloseHandle(ev);
    }
}

// Large single span & lone large request parallel sub-range reads (#2419, #663):
// - A single coalesced 2 MiB span (8 x 256 KiB adjacent requests) fans out into parallel 256 KiB
//   sub-range reads across >= 3 concurrent HTTPFS lanes and delivers bit-exact output.
// - A single lone 1 MiB plain request also fans out across >= 3 concurrent lanes.
// - A coalesced >= 512 KiB span whose trailing request runs past EOF falls back to per-request
//   attribution, delivering earlier valid requests bit-exact and reporting ERROR_HANDLE_EOF.
void test_dstorage_large_single_span_parallel_subrange_reads() {
    Fixture fx;
    constexpr size_t kFileBytes = 2u * 1024u * 1024u;  // 2 MiB
    const std::vector<uint8_t> archive = pattern_data(kFileBytes);

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;
    int barrier_target = 3;

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 256u * 1024u;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/large_span.ttpf" ? 88 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 88) {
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
            if (barrier_target > 1) {
                barrier_cv.wait_for(lock, std::chrono::milliseconds(500),
                                    [&] { return arrived >= barrier_target; });
            }
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 88; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    ga::set_dstorage_worker_threads(4);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\large_span.ttpf");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 4);
    CHECK(file != 0 && queue != 0 && status != 0);

    // 1. Single coalesced 2 MiB span (8 adjacent 256 KiB requests -> spans.size() == 1).
    const uint64_t coalesced_dst = com::guest_alloc(kFileBytes);
    for (size_t i = 0; i < 8u; ++i) {
        const uint64_t off = i * 256ull * 1024ull;
        fx.enqueue(queue, file_request(file, off, 256u * 1024u, coalesced_dst + off, 256u * 1024u));
    }
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(max_in_flight >= 3);
    CHECK(guest_bytes(coalesced_dst, kFileBytes) == archive);

    // 2. Single lone 1 MiB plain request (spans.size() == 1, span_count == 1).
    {
        std::lock_guard<std::mutex> lock(barrier_mu);
        in_flight = 0;
        max_in_flight = 0;
        arrived = 0;
        barrier_target = 3;
    }
    constexpr size_t kLoneBytes = 1024u * 1024u;
    const uint64_t lone_dst = com::guest_alloc(kLoneBytes);
    fx.enqueue(queue, file_request(file, 512ull * 1024ull, kLoneBytes, lone_dst, kLoneBytes));
    fx.vcall(queue, 4, {I(status), I(1)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 1));
    CHECK(as_hr(fx.vcall(status, 4, {I(1)})) == 0);
    CHECK(max_in_flight >= 3);
    const std::vector<uint8_t> lone_got = guest_bytes(lone_dst, kLoneBytes);
    CHECK(std::memcmp(lone_got.data(), archive.data() + 512u * 1024u, kLoneBytes) == 0);

    // 3. Coalesced large span with trailing EOF request attributes error per request cleanly.
    {
        std::lock_guard<std::mutex> lock(barrier_mu);
        barrier_target = 1;
    }
    const uint64_t eof_dst0 = com::guest_alloc(512u * 1024u);
    const uint64_t eof_dst1 = com::guest_alloc(512u * 1024u);
    fx.enqueue(queue, file_request(file, kFileBytes - 512ull * 1024ull, 512u * 1024u, eof_dst0, 512u * 1024u));
    fx.enqueue(queue, file_request(file, kFileBytes - 256ull * 1024ull, 512u * 1024u, eof_dst1, 512u * 1024u));
    fx.vcall(queue, 4, {I(status), I(2)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 2));
    CHECK(as_hr(fx.vcall(status, 4, {I(2)})) == ga::kHrEof);
    const std::vector<uint8_t> valid_tail = guest_bytes(eof_dst0, 512u * 1024u);
    CHECK(std::memcmp(valid_tail.data(), archive.data() + kFileBytes - 512u * 1024u, 512u * 1024u) == 0);

    com::guest_free(coalesced_dst);
    com::guest_free(lone_dst);
    com::guest_free(eof_dst0);
    com::guest_free(eof_dst1);
    fx.vcall(queue, 8);
    fx.vcall(status, 2);
    fx.vcall(queue, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
}

// Bounded batch slicing + priority/fence scheduling prevents head-of-line status starvation (#2419):
// - A giant 160-request low-priority bulk batch slices at kMaxBatchRequests so a smaller
//   higher-priority/status-bearing queue completes WHILE the bulk queue is still mid-flight.
// - First-error propagation across sliced batches preserves exact original enqueue order.
void test_dstorage_bounded_slicing_and_no_status_starvation() {
    Fixture fx;
    constexpr size_t kReqSize = 4096u;
    constexpr size_t kBulkReqs = 160u;
    // Place each bulk request > 64 KiB apart? No, keep stride = 4096 so slices exercise coalescing too,
    // and add a tiny per-read delay so the 160-request bulk queue stays in flight across slices.
    std::vector<uint8_t> archive(kBulkReqs * kReqSize);
    for (size_t i = 0; i < archive.size(); ++i) {
        archive[i] = static_cast<uint8_t>((i * 31u + 7u) & 0xFFu);
    }

    std::atomic<int> bulk_reads_started{0};
    std::atomic<bool> fast_done_while_bulk_running{false};
    std::atomic<bool> bulk_finished{false};

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 256u * 1024u;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        if (rel_path == "data/bulk_slice.ttpf") return 91;
        if (rel_path == "data/fast_slice.ttpf") return 92;
        return -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle == 91) {
            bulk_reads_started.fetch_add(1, std::memory_order_acq_rel);
            std::this_thread::sleep_for(std::chrono::milliseconds(12));
        } else if (handle != 92) {
            return -1;
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 91 || handle == 92; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    // 1 worker guarantees deterministic interleaving strictly via bounded batch slicing + priority!
    ga::set_dstorage_worker_threads(1);
    ga::set_dstorage_batch_limits(16u, 8ull * 1024ull * 1024ull);

    const uint64_t factory = fx.factory();
    const uint64_t bulk_file = fx.open_file(factory, u"G:\\data\\bulk_slice.ttpf");
    const uint64_t fast_file = fx.open_file(factory, u"G:\\data\\fast_slice.ttpf");
    const uint64_t bulk_q = fx.create_queue(factory, 256, 0, /*priority=*/0);
    const uint64_t fast_q = fx.create_queue(factory, 32, 0, /*priority=*/1);
    const uint64_t bulk_status = fx.create_status(factory, 2);
    const uint64_t fast_status = fx.create_status(factory, 2);
    const uint64_t bulk_dst = com::guest_alloc(kBulkReqs * kReqSize);
    const uint64_t fast_dst = com::guest_alloc(4u * kReqSize);

    // Enqueue 160 requests into bulk_q (with deliberate EOF error at index 5 in slice 1 and another
    // EOF at index 100 in slice 7 to verify cross-slice first-error retention!).
    for (size_t i = 0; i < kBulkReqs; ++i) {
        if (i == 5u || i == 100u) {
            fx.enqueue(bulk_q,
                       file_request(bulk_file, archive.size() + 64u + i, kReqSize, bulk_dst + i * kReqSize, kReqSize));
        } else {
            fx.enqueue(bulk_q, file_request(bulk_file, i * kReqSize, kReqSize, bulk_dst + i * kReqSize, kReqSize));
        }
    }
    fx.vcall(bulk_q, 4, {I(bulk_status), I(0)});
    fx.vcall(bulk_q, 6);  // Submit bulk_q first

    // Wait for slice 1 of bulk_q to begin executing on the single worker.
    for (int spin = 0; spin < 500 && bulk_reads_started.load(std::memory_order_acquire) == 0; ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    CHECK(bulk_reads_started.load(std::memory_order_acquire) > 0);
    CHECK((fx.vcall(bulk_status, 3, {I(0)}) & 0xFFu) == 0u);  // bulk still running

    // Now submit fast_q (4 requests + Status, higher priority). Because bulk_q yields between
    // 16-request slices, fast_q MUST finish BEFORE bulk_q finishes!
    for (size_t i = 0; i < 4u; ++i) {
        fx.enqueue(fast_q, file_request(fast_file, i * kReqSize, kReqSize, fast_dst + i * kReqSize, kReqSize));
    }
    fx.vcall(fast_q, 4, {I(fast_status), I(0)});
    fx.vcall(fast_q, 6);

    CHECK(fx.wait_complete(fast_status, 0));
    CHECK(as_hr(fx.vcall(fast_status, 4, {I(0)})) == 0);
    fast_done_while_bulk_running.store((fx.vcall(bulk_status, 3, {I(0)}) & 0xFFu) == 0u, std::memory_order_release);
    CHECK(fast_done_while_bulk_running.load(std::memory_order_acquire));
    CHECK(std::memcmp(guest_bytes(fast_dst, 4u * kReqSize).data(), archive.data(), 4u * kReqSize) == 0);

    // Wait for bulk_q to complete all 10 slices and verify first-error attribution across slices.
    CHECK(fx.wait_complete(bulk_status, 0));
    bulk_finished.store(true, std::memory_order_release);
    CHECK(as_hr(fx.vcall(bulk_status, 4, {I(0)})) == ga::kHrEof);

    const uint64_t rec_va = com::guest_alloc(sizeof(ga::DStorageErrorRecord));
    fx.vcall(bulk_q, 10, {I(rec_va)});
    ga::DStorageErrorRecord rec{};
    CHECK(com::read_guest(rec_va, rec));
    CHECK(rec.failure_count == 2u);
    CHECK(rec.hresult == ga::kHrEof);
    CHECK(rec.request.source_offset == archive.size() + 64u + 5u);  // index 5 won over index 100

    for (size_t i = 0; i < kBulkReqs; ++i) {
        if (i == 5u || i == 100u) continue;
        const std::vector<uint8_t> got = guest_bytes(bulk_dst + i * kReqSize, kReqSize);
        CHECK(std::memcmp(got.data(), archive.data() + i * kReqSize, kReqSize) == 0);
    }

    com::guest_free(rec_va);
    com::guest_free(bulk_dst);
    com::guest_free(fast_dst);
    fx.vcall(bulk_q, 8);
    fx.vcall(fast_q, 8);
    fx.vcall(bulk_status, 2);
    fx.vcall(fast_status, 2);
    fx.vcall(bulk_q, 2);
    fx.vcall(fast_q, 2);
    fx.vcall(bulk_file, 3);
    fx.vcall(bulk_file, 2);
    fx.vcall(fast_file, 3);
    fx.vcall(fast_file, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
}

// Budget-gated burst worker scaling & 250 ms fast idle-retirement (#2419, #663):
// - With base worker_threads == 2 and burst (4, ceiling=6), a 4-span batch bursts to 4 concurrent
//   HTTPFS lanes, then fast-retires excess burst workers back to <= 2 within ~250 ms.
// - When other runtime threads already occupy the ceiling, burst spawning backs off cleanly.
// - Single-worker mode (worker_threads == 1) never bursts.
void test_dstorage_burst_workers_budget_and_fast_retire() {
    Fixture fx;
    constexpr uint64_t kStride = 128ull * 1024ull;
    const std::vector<uint8_t> archive = pattern_data(5u * kStride);

    std::mutex barrier_mu;
    std::condition_variable barrier_cv;
    int in_flight = 0;
    int max_in_flight = 0;
    int arrived = 0;
    int target_overlap = 4;

    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.max_chunk_bytes = 256u * 1024u;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/burst_lanes.ttpf" ? 95 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 95) return -1;
        {
            std::unique_lock<std::mutex> lock(barrier_mu);
            ++in_flight;
            ++arrived;
            if (in_flight > max_in_flight) {
                max_in_flight = in_flight;
            }
            barrier_cv.notify_all();
            if (target_overlap > 1) {
                barrier_cv.wait_for(lock, std::chrono::milliseconds(500),
                                    [&] { return arrived >= target_overlap; });
            }
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            --in_flight;
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 95; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    // Base 2 workers, burst up to 4 when runtime thread count < 6 (exact Wasm64 policy).
    ga::set_dstorage_worker_threads(2);
    ga::set_dstorage_burst_worker_threads(4, /*runtime_thread_ceiling=*/6);

    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\burst_lanes.ttpf");
    const uint64_t queue = fx.create_queue(factory, 64);
    const uint64_t status = fx.create_status(factory, 4);
    uint64_t dsts[4] = {};
    for (int i = 0; i < 4; ++i) {
        dsts[i] = com::guest_alloc(4096u);
    }

    // Part A: 4 separated spans burst from 2 -> 4 active workers & 4 concurrent HTTPFS lanes.
    for (int i = 0; i < 4; ++i) {
        fx.enqueue(queue, file_request(file, static_cast<uint64_t>(i) * kStride, 4096u, dsts[i], 4096u));
    }
    fx.vcall(queue, 4, {I(status), I(0)});
    fx.vcall(queue, 6);
    CHECK(fx.wait_complete(status, 0));
    CHECK(as_hr(fx.vcall(status, 4, {I(0)})) == 0);
    CHECK(max_in_flight == 4);
    CHECK(ga::dstorage_active_worker_count() == 4u);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::memcmp(guest_bytes(dsts[i], 4096u).data(),
                          archive.data() + static_cast<size_t>(i) * kStride, 4096u) == 0);
    }

    // Part B: Excess burst workers fast-retire back to <= 2 within ~250 ms (base timeout is 2000 ms).
    bool retired_to_base = false;
    for (int i = 0; i < 120; ++i) {
        if (ga::dstorage_active_worker_count() <= 2u) {
            retired_to_base = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(retired_to_base);

    // Part C: When other runtime threads already saturate the ceiling (4 guards + 2 base == 6),
    // burst scaling must NOT spawn beyond base (stays <= 2 workers).
    {
        os::ScopedRuntimeWasmThread g0, g1, g2, g3;
        {
            std::lock_guard<std::mutex> lock(barrier_mu);
            in_flight = 0;
            max_in_flight = 0;
            arrived = 0;
            target_overlap = 2;
        }
        for (int i = 0; i < 4; ++i) {
            fx.enqueue(queue, file_request(file, static_cast<uint64_t>(i) * kStride, 4096u, dsts[i], 4096u));
        }
        fx.vcall(queue, 4, {I(status), I(1)});
        fx.vcall(queue, 6);
        CHECK(fx.wait_complete(status, 1));
        CHECK(ga::dstorage_active_worker_count() <= 2u);
        CHECK(max_in_flight <= 2);
    }

    // Part D: Explicit single-worker mode never bursts even with burst cap configured.
    fx.vcall(queue, 8);
    fx.vcall(status, 2);
    fx.vcall(queue, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
    for (int i = 0; i < 4; ++i) {
        com::guest_free(dsts[i]);
    }
    ga::reset_xbox_scarlett_guest();
    CHECK(ga::dstorage_active_worker_count() == 0u);

    ga::set_dstorage_worker_threads(1);
    ga::set_dstorage_burst_worker_threads(4, 6);
    const uint64_t f2 = fx.factory();
    const uint64_t file2 = fx.open_file(f2, u"G:\\data\\burst_lanes.ttpf");
    const uint64_t q2 = fx.create_queue(f2, 32);
    const uint64_t st2 = fx.create_status(f2, 2);
    const uint64_t d2 = com::guest_alloc(4096u);
    {
        std::lock_guard<std::mutex> lock(barrier_mu);
        in_flight = 0;
        max_in_flight = 0;
        arrived = 0;
        target_overlap = 1;
    }
    for (int i = 0; i < 4; ++i) {
        fx.enqueue(q2, file_request(file2, static_cast<uint64_t>(i) * kStride, 4096u, d2, 4096u));
    }
    fx.vcall(q2, 4, {I(st2), I(0)});
    fx.vcall(q2, 6);
    CHECK(fx.wait_complete(st2, 0));
    CHECK(ga::dstorage_active_worker_count() == 1u);
    CHECK(max_in_flight == 1);

    com::guest_free(d2);
    fx.vcall(q2, 8);
    fx.vcall(st2, 2);
    fx.vcall(q2, 2);
    fx.vcall(file2, 3);
    fx.vcall(file2, 2);
    fx.vcall(f2, 2);
    win32::set_httpfs_client(nullptr);
}

// Per-batch active timing accuracy in dstorage_debug_state() (#2419, #663):
// - Staggered overlapping batches across 2 queues do NOT accumulate `worker busy` across earlier
//   completed batches.
// - A genuinely stalled single batch still accurately reports its full busy duration.
void test_dstorage_overlapping_batches_busy_time_accuracy() {
    Fixture fx;
    const std::vector<uint8_t> archive = pattern_data(16384u);

    std::atomic<int> read_delay_ms{45};
    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/busy_timing.ttpf" ? 98 : -2;
    };
    backend.read = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 98) return -1;
        const int ms = read_delay_ms.load(std::memory_order_relaxed);
        if (ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(ms));
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        if (n > 0u) {
            std::memcpy(dst, archive.data() + offset, n);
        }
        return static_cast<int64_t>(n);
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 98; };

    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    ga::set_dstorage_worker_threads(2);
    const uint64_t factory = fx.factory();
    const uint64_t file = fx.open_file(factory, u"G:\\data\\busy_timing.ttpf");
    const uint64_t q0 = fx.create_queue(factory, 32);
    const uint64_t q1 = fx.create_queue(factory, 32);
    const uint64_t st0 = fx.create_status(factory, 8);
    const uint64_t st1 = fx.create_status(factory, 8);
    const uint64_t d0 = com::guest_alloc(4096u);
    const uint64_t d1 = com::guest_alloc(4096u);

    // Run 6 overlapping ~45 ms batches across q0/q1 (staggered by ~20 ms -> ~250 ms continuous
    // activity). Sample busy time during the last batch: it must reflect only the active batch
    // (< 180 ms), NOT the cumulative ~250 ms since batch 0 started!
    uint64_t max_sampled_busy = 0;
    for (uint32_t round = 0; round < 6u; ++round) {
        const uint64_t q = (round & 1u) == 0u ? q0 : q1;
        const uint64_t st = (round & 1u) == 0u ? st0 : st1;
        const uint64_t d = (round & 1u) == 0u ? d0 : d1;
        const uint32_t idx = round / 2u;
        fx.enqueue(q, file_request(file, 0, 4096u, d, 4096u));
        fx.vcall(q, 4, {I(st), I(idx)});
        fx.vcall(q, 6);
        std::this_thread::sleep_for(std::chrono::milliseconds(22));
        if (round >= 4u) {
            const uint64_t busy = guest::parse_dstorage_busy_ms(ga::dstorage_debug_state());
            if (busy > max_sampled_busy) {
                max_sampled_busy = busy;
            }
        }
    }
    CHECK(fx.wait_complete(st0, 2));
    CHECK(fx.wait_complete(st1, 2));
    // Cumulative wall time was >= 180 ms, while individual batches were ~45 ms.
    CHECK(max_sampled_busy < 170u);

    // Wait until workers report idle, then verify a single 140 ms batch reports busy >= 70 ms.
    for (int i = 0; i < 100 && ga::dstorage_debug_state().find("worker idle") == std::string::npos; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(ga::dstorage_debug_state().find("worker idle") != std::string::npos);

    read_delay_ms.store(140, std::memory_order_relaxed);
    fx.enqueue(q0, file_request(file, 0, 4096u, d0, 4096u));
    fx.vcall(q0, 4, {I(st0), I(3)});
    fx.vcall(q0, 6);
    std::this_thread::sleep_for(std::chrono::milliseconds(90));
    const uint64_t stalled_busy = guest::parse_dstorage_busy_ms(ga::dstorage_debug_state());
    CHECK(stalled_busy >= 60u);
    CHECK(fx.wait_complete(st0, 3));

    com::guest_free(d0);
    com::guest_free(d1);
    fx.vcall(q0, 8);
    fx.vcall(q1, 8);
    fx.vcall(st0, 2);
    fx.vcall(st1, 2);
    fx.vcall(q0, 2);
    fx.vcall(q1, 2);
    fx.vcall(file, 3);
    fx.vcall(file, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
}

// #2419: a batched read (dstorage_file_read_batch) writes where the window showed its destination
// when the worker looked it up. If the slot moves before the read lands (an O29 run relocation
// copies the page to a new frame and re-points the slot; the worker used to look the destination up
// before pinning it), the bytes land in the old frame: the request must still complete with its
// bytes where the title reads them, not report success over stale memory.
void test_dstorage_batched_read_into_moved_window_slot() {
    namespace gw = playgta6::os::guest_window;
    Fixture fx;
    const std::vector<uint8_t> archive = pattern_data(8192u);
    constexpr uint32_t kReq = 4096u;
    const uint64_t pages = fx.arena.virtual_alloc(0, 3 * gw::kSlotBytes, os::kMemReserve | os::kMemCommit,
                                                  os::PageProtect::ReadWrite);
    CHECK(pages != 0);
    auto* const frame0 = static_cast<uint8_t*>(fx.arena.translate(pages));
    auto* const frame1 = static_cast<uint8_t*>(fx.arena.translate(pages + gw::kSlotBytes));
    auto* const moved0 = static_cast<uint8_t*>(fx.arena.translate(pages + 2 * gw::kSlotBytes));
    const uint64_t w0 = gw::kWindowBase;
    const uint64_t w1 = gw::kWindowBase + gw::kSlotBytes;

    std::atomic<int> readv_calls{0};
    os::HttpfsDirectBackend backend;
    backend.concurrent = true;
    backend.open = [&](std::string_view rel_path) -> int32_t {
        return rel_path == "data/moved_a.ttpf" ? 71 : rel_path == "data/moved_b.ttpf" ? 72 : -2;
    };
    auto read_one = [&](int32_t handle, uint64_t offset, void* dst, size_t len) -> int64_t {
        if (handle != 71 && handle != 72) {
            return -1;
        }
        const size_t n = offset >= archive.size() ? 0u : std::min<size_t>(len, archive.size() - offset);
        std::memcpy(dst, archive.data() + offset, n);
        return static_cast<int64_t>(n);
    };
    backend.read = read_one;
    backend.readv = [&](os::HttpfsReadvItem* items, size_t n) -> bool {
        if (readv_calls.fetch_add(1) == 0) {
            // w0 moves to a new frame after the worker's lookup, before the read lands.
            std::memcpy(moved0, frame0, gw::kSlotBytes);
            CHECK(gw::map_slot(w0, moved0));
        }
        for (size_t i = 0; i < n; ++i) {
            items[i].result = read_one(items[i].handle, items[i].offset, items[i].dst, items[i].len);
        }
        return true;
    };
    backend.close = [&](int32_t handle) -> bool { return handle == 71 || handle == 72; };
    os::HttpfsMailboxClient client(std::move(backend));
    win32::set_httpfs_client(&client);

    // One worker and two spans (two files): the worker reads both spans in one batch.
    ga::set_dstorage_worker_threads(1);
    ga::set_dstorage_read_batch_depth(2);
    const uint64_t factory = fx.factory();
    const uint64_t fa = fx.open_file(factory, u"G:\\data\\moved_a.ttpf");
    const uint64_t fb = fx.open_file(factory, u"G:\\data\\moved_b.ttpf");
    CHECK(fa != 0 && fb != 0);
    const uint64_t q = fx.create_queue(factory, 32);
    const uint64_t st = fx.create_status(factory, 2);
    gw::reset_for_testing();
    gw::set_enabled(true);
    CHECK(gw::map_slot(w0, frame0));
    CHECK(gw::map_slot(w1, frame1));
    fx.enqueue(q, file_request(fa, 0, kReq, w0 + 256, kReq));
    fx.enqueue(q, file_request(fb, kReq, kReq, w1 + 512, kReq));
    fx.vcall(q, 4, {I(st), I(0)});
    fx.vcall(q, 6);
    CHECK(fx.wait_complete(st, 0));
    CHECK(as_hr(fx.vcall(st, 4, {I(0)})) == 0);
    CHECK(readv_calls.load() == 1);
    CHECK(gw::slot_host(w0) == moved0);
    // Both destinations show the file bytes through the window (w0 through its new frame).
    CHECK(guest_bytes(w0 + 256, kReq) == std::vector<uint8_t>(archive.begin(), archive.begin() + kReq));
    CHECK(guest_bytes(w1 + 512, kReq) == std::vector<uint8_t>(archive.begin() + kReq, archive.begin() + 2 * kReq));

    ga::set_dstorage_read_batch_depth(1);
    fx.vcall(q, 8);
    fx.vcall(st, 2);
    fx.vcall(q, 2);
    fx.vcall(fa, 3);
    fx.vcall(fa, 2);
    fx.vcall(fb, 3);
    fx.vcall(fb, 2);
    fx.vcall(factory, 2);
    win32::set_httpfs_client(nullptr);
    gw::reset_for_testing();
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--benchmark-texture-mip") return benchmark_texture_mip(argc, argv);

    test_inflate();
    test_inflate_lz77_fast_paths();
    test_inflate_workspace_reuse_across_raw_zlib_and_errors();
    test_factory_identity_and_stubs();
    test_open_file_and_information();
    test_requests_round_trip();
    test_dstorage_option_parsing();
    test_physical_page_scatter();
    test_requests_wait_for_submit();
    test_dstorage_debug_state();
    test_dstorage_fence_signal_hook();
    test_compressed_and_memory_sources();
    test_bcpack_requests();
    test_errors_and_error_record();
    test_cancel_close_and_signal();
    test_backpressure_and_leaks();
    test_concurrent_queues();
    test_dstorage_same_file_parallel_reads_and_buffer_reuse();
    test_dstorage_single_queue_parallel_batch_and_fence_order();
    test_dstorage_parallel_batch_error_propagation_and_bcpack();
    test_dstorage_parallel_shutdown_and_idle_trim_under_concurrency();
    test_dstorage_single_worker_mode_compatibility();
    test_dstorage_lazy_worker_growth_and_sampler_lifecycle();
    test_dstorage_large_single_span_parallel_subrange_reads();
    test_dstorage_bounded_slicing_and_no_status_starvation();
    test_dstorage_burst_workers_budget_and_fast_retire();
    test_dstorage_overlapping_batches_busy_time_accuracy();
    test_dstorage_batched_read_into_moved_window_slot();
    test_game_input_readings();
    test_game_input_devices();
    test_game_input_stable_pad();
    test_game_input_battery_ffb_and_callbacks();
    test_game_input_hotpath_and_xg_fastpaths();
    test_xg();
    test_xg_selected_mip_spans();
    test_xg_mip_span_thresholds();
    test_acp_hal();
    test_acp_hal_xma_commands();
    test_acp_hal_xma_decode_worker();
    test_xdsp();
    test_xapu();
    test_xapu_connect_params();
    test_xapu_bounded_queue();
    test_xapu_decode();
    test_xapu_10ms_command5_and_dequeue_error();
    test_mmdevice();
    test_mmdevice_end_of_stream_and_reset();
    test_media_hotpaths_steady_state_and_concurrency();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_xbox_scarlett_guest: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xbox_scarlett_guest: all tests passed\n");
    return 0;
}
