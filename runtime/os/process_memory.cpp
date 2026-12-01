#include "os/process_memory.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <psapi.h>
#endif

namespace playgta6::os {

bool process_memory_bytes(uint64_t* private_bytes, uint64_t* working_set_bytes, uint64_t* peak_private_bytes) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc), sizeof(pmc))) {
        return false;
    }
    if (private_bytes != nullptr) {
        *private_bytes = pmc.PrivateUsage;
    }
    if (working_set_bytes != nullptr) {
        *working_set_bytes = pmc.WorkingSetSize;
    }
    if (peak_private_bytes != nullptr) {
        *peak_private_bytes = pmc.PeakPagefileUsage;
    }
    return true;
#else
    (void)private_bytes;
    (void)working_set_bytes;
    (void)peak_private_bytes;
    return false;
#endif
}

uint64_t available_physical_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
#else
    return 0;
#endif
}

uint64_t total_physical_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? ms.ullTotalPhys : 0;
#else
    return 0;
#endif
}

uint64_t dedicated_video_memory_bytes() {
#ifdef _WIN32
    // Loaded at run time: no link dependency on dxgi.lib.
    HMODULE dxgi = LoadLibraryW(L"dxgi");  // the loader appends .dll
    if (dxgi == nullptr) return 0;
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
    uint64_t best = 0;
    IDXGIFactory1* factory = nullptr;
    if (create != nullptr && SUCCEEDED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) {
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                best = std::max<uint64_t>(best, d.DedicatedVideoMemory);
            }
            adapter->Release();
        }
        factory->Release();
    }
    FreeLibrary(dxgi);
    return best;
#else
    return 0;
#endif
}

#ifdef _WIN32
namespace {
// The IDXGIAdapter3 of the hardware adapter with the most dedicated memory (the one the executor's Dawn
// device runs on), found once. Never released: it lives for the process.
IDXGIAdapter3* video_memory_adapter() {
    static IDXGIAdapter3* cached = [] {
        IDXGIAdapter3* best3 = nullptr;
        HMODULE dxgi = LoadLibraryW(L"dxgi");  // kept loaded: the adapter lives in it
        if (dxgi == nullptr) return best3;
        using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
        auto create = reinterpret_cast<CreateFactory>(reinterpret_cast<void*>(GetProcAddress(dxgi, "CreateDXGIFactory1")));
        IDXGIFactory1* factory = nullptr;
        if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return best3;
        uint64_t best = 0;
        IDXGIAdapter1* adapter = nullptr;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(adapter->GetDesc1(&d)) && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                (best3 == nullptr || d.DedicatedVideoMemory > best) &&
                SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3)))) {
                if (best3 != nullptr) best3->Release();
                best3 = a3;
                best = d.DedicatedVideoMemory;
            }
            adapter->Release();
        }
        factory->Release();
        return best3;
    }();
    return cached;
}
}  // namespace
#endif

bool gpu_memory_usage(GpuMemoryUsage* out) {
#ifdef _WIN32
    if (out == nullptr) return false;
    IDXGIAdapter3* a = video_memory_adapter();
    if (a == nullptr) return false;
    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
    if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local))) return false;
    if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal))) nonlocal = {};
    out->local_usage = local.CurrentUsage;
    out->local_budget = local.Budget;
    out->nonlocal_usage = nonlocal.CurrentUsage;
    out->nonlocal_budget = nonlocal.Budget;
    return true;
#else
    (void)out;
    return false;
#endif
}

bool system_commit_bytes(uint64_t* commit_total, uint64_t* commit_limit) {
#ifdef _WIN32
    PERFORMANCE_INFORMATION pi{};
    pi.cb = sizeof(pi);
    if (!GetPerformanceInfo(&pi, sizeof(pi))) return false;
    if (commit_total != nullptr) {
        *commit_total = uint64_t{pi.CommitTotal} * pi.PageSize;
    }
    if (commit_limit != nullptr) {
        *commit_limit = uint64_t{pi.CommitLimit} * pi.PageSize;
    }
    return true;
#else
    (void)commit_total;
    (void)commit_limit;
    return false;
#endif
}

#ifdef _WIN32
namespace {
// Pages of [base, base + size) in the working set.
uint64_t resident_bytes(uint64_t base, uint64_t size) {
    constexpr size_t kBatch = 1u << 16;
    static thread_local std::vector<PSAPI_WORKING_SET_EX_INFORMATION> info(kBatch);
    uint64_t pages = 0;
    for (uint64_t off = 0; off < size; off += uint64_t{kBatch} * 4096) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(kBatch, (size - off + 4095) / 4096));
        for (size_t i = 0; i < n; ++i) {
            info[i].VirtualAddress = reinterpret_cast<void*>(static_cast<uintptr_t>(base + off + i * 4096));
        }
        if (!QueryWorkingSetEx(GetCurrentProcess(), info.data(), static_cast<DWORD>(n * sizeof(info[0])))) {
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            pages += info[i].VirtualAttributes.Valid ? 1 : 0;
        }
    }
    return pages * 4096;
}
}  // namespace
#endif

bool process_commit_map(uint64_t arena_lo, uint64_t arena_hi, ProcessCommitMap* out, bool with_resident) {
#ifdef _WIN32
    if (out == nullptr) return false;
    // Per AllocationBase outside the arena: the reservation (all regions), what is committed, what is resident.
    struct Alloc {
        uint64_t span = 0, committed = 0, resident = 0;
    };
    std::unordered_map<uint64_t, Alloc> by_base;
    struct Mapped {
        uint64_t bytes = 0, views = 0;
    };
    std::unordered_map<std::string, Mapped> mapped_by_name;
    const HANDLE self = GetCurrentProcess();
    uint8_t* p = nullptr;
    MEMORY_BASIC_INFORMATION mbi;
    while (VirtualQuery(p, &mbi, sizeof(mbi)) == sizeof(mbi)) {
        const uint64_t b = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
        const uint64_t n = mbi.RegionSize;
        const bool in_arena = b >= arena_lo && b < arena_hi;
        if (mbi.State == MEM_RESERVE && mbi.Type == MEM_PRIVATE && !in_arena) {
            by_base[reinterpret_cast<uintptr_t>(mbi.AllocationBase)].span += n;
        }
        if (mbi.State == MEM_COMMIT) {
            if (mbi.Type == MEM_IMAGE) {
                out->image += n;
            } else if (mbi.Type == MEM_MAPPED) {
                (in_arena ? out->arena_mapped : out->other_mapped) += n;
                if (!in_arena) {
                    wchar_t wname[MAX_PATH] = {};
                    std::string name;
                    const DWORD got = GetMappedFileNameW(self, mbi.BaseAddress, wname, MAX_PATH);
                    if (got > 0) {
                        size_t from = 0;
                        for (size_t i = 0; i < got; ++i) {
                            if (wname[i] == L'\\' || wname[i] == L'/') from = i + 1;
                        }
                        for (size_t i = from; i < got && name.size() < 47; ++i) {
                            const unsigned c = static_cast<unsigned>(wname[i]);
                            name += (c >= 0x20 && c < 0x7f && c != '"' && c != '\\') ? static_cast<char>(c) : '?';
                        }
                    }
                    Mapped& m = mapped_by_name[name];
                    m.bytes += n;
                    ++m.views;
                }
            } else if (in_arena) {
                out->arena_private += n;
                if (with_resident) out->arena_private_resident += resident_bytes(b, n);
            } else {
                out->other_private += n;
                Alloc& a = by_base[reinterpret_cast<uintptr_t>(mbi.AllocationBase)];
                a.span += n;
                a.committed += n;
                if (with_resident) {
                    const uint64_t r = resident_bytes(b, n);
                    out->other_private_resident += r;
                    a.resident += r;
                }
            }
        }
        const uint64_t next = b + n;
        if (next <= b) {
            break;
        }
        p = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(next));
    }
    {
        std::unordered_map<uint64_t, uint64_t> by_size;
        for (const auto& kv : by_base) {
            if (kv.second.committed >= (uint64_t{4} << 20)) {
                ++by_size[kv.second.committed];
            }
            if (kv.second.committed != 0) {
                ProcessCommitMap::SpanClass& c = out->span_class[span_class_index(kv.second.span)];
                ++c.allocs;
                c.committed += kv.second.committed;
                c.resident += kv.second.resident;
            }
        }
        std::vector<std::pair<uint64_t, uint64_t>> sv(by_size.begin(), by_size.end());
        std::sort(sv.begin(), sv.end(), [](const auto& a, const auto& c) {
            return a.first * a.second > c.first * c.second;
        });
        for (int i = 0; i < ProcessCommitMap::kSizes && i < static_cast<int>(sv.size()); ++i) {
            out->size_bytes[i] = sv[static_cast<size_t>(i)].first;
            out->size_count[i] = sv[static_cast<size_t>(i)].second;
        }
    }
    std::vector<std::pair<uint64_t, Alloc>> v;
    v.reserve(by_base.size());
    for (const auto& kv : by_base) {
        if (kv.second.committed != 0) v.emplace_back(kv.first, kv.second);
    }
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& c) { return a.second.committed > c.second.committed; });
    for (int i = 0; i < ProcessCommitMap::kTop && i < static_cast<int>(v.size()); ++i) {
        out->top_base[i] = v[static_cast<size_t>(i)].first;
        out->top_bytes[i] = v[static_cast<size_t>(i)].second.committed;
        out->top_span[i] = v[static_cast<size_t>(i)].second.span;
        out->top_resident[i] = v[static_cast<size_t>(i)].second.resident;
    }
    {
        std::vector<std::pair<std::string, Mapped>> mv(mapped_by_name.begin(), mapped_by_name.end());
        std::sort(mv.begin(), mv.end(), [](const auto& a, const auto& c) { return a.second.bytes > c.second.bytes; });
        out->mapped_files = mv.size();
        for (int i = 0; i < ProcessCommitMap::kMapped && i < static_cast<int>(mv.size()); ++i) {
            std::snprintf(out->mapped_name[i], sizeof(out->mapped_name[i]), "%s", mv[static_cast<size_t>(i)].first.c_str());
            out->mapped_bytes[i] = mv[static_cast<size_t>(i)].second.bytes;
            out->mapped_views[i] = mv[static_cast<size_t>(i)].second.views;
        }
    }
    return true;
#else
    (void)arena_lo;
    (void)arena_hi;
    (void)out;
    (void)with_resident;
    return false;
#endif
}

bool process_heaps(ProcessHeaps* out) {
#ifdef _WIN32
    if (out == nullptr) return false;
    HANDLE heaps[512];
    const DWORD n = GetProcessHeaps(512, heaps);
    if (n == 0) return false;
    const DWORD count = n < 512 ? n : 512;
    for (DWORD i = 0; i < count; ++i) {
        HEAP_SUMMARY hs{};
        hs.cb = sizeof(hs);
        if (!HeapSummary(heaps[i], 0, &hs)) continue;
        ++out->count;
        out->committed += hs.cbCommitted;
        out->allocated += hs.cbAllocated;
        // Insert into the top list by committed bytes.
        for (int k = 0; k < ProcessHeaps::kTop; ++k) {
            if (hs.cbCommitted > out->top_committed[k]) {
                for (int m = ProcessHeaps::kTop - 1; m > k; --m) {
                    out->top_committed[m] = out->top_committed[m - 1];
                    out->top_allocated[m] = out->top_allocated[m - 1];
                    out->top_handle[m] = out->top_handle[m - 1];
                }
                out->top_committed[k] = hs.cbCommitted;
                out->top_allocated[k] = hs.cbAllocated;
                out->top_handle[k] = reinterpret_cast<uintptr_t>(heaps[i]);
                break;
            }
        }
    }
    return true;
#else
    (void)out;
    return false;
#endif
}

}  // namespace playgta6::os
