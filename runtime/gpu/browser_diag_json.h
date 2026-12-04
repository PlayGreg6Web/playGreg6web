#pragma once

// Native-grade GPU diagnostics JSON exporter for Browser Wasm64 parity (#2419, #663).
//
// Serializes the GPU diagnostics sections that Native `boot-report.json` (`runtime/guest/boot.cpp`,
// `runtime/guest/boot_main.cpp`) exposes — matching their exact JSON keys and schemas — so browser
// harnesses (`tools/run_browser_boot.py`, `digest.txt`, `tools/boot_summary.py`,
// `tools/program_census.py`) can consume the same structure:
//   - "texture_budget": PR #2767 LRU residency breakdown + cap / bind-group slot telemetry
//   - "binding_fallbacks": total + bounded top entries + phases + PR #2754 unresolved_reasons
//   - "gpu_drop_table": bounded top skipped shader hashes / reasons + phases
//   - "bridge_stats": ro_pack / st_spill pool telemetry + rect_list_expanded counters
//   - "indirect_skips": ExecuteIndirect skips by reason with first samples (#2419)
//
// Pure-input overloads accept explicit snapshot structs so unit tests can exercise every field,
// escaping rule, bounding cap, and edge case deterministically without a live D3D12 device.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/binding_fallbacks.h"
#include "gpu/descriptor_heap.h"
#include "gpu/drop_table.h"
#include "gpu/ro_pack_bridge.h"
#include "gpu/st_spill_bridge.h"
#include "gpu/texture_budget.h"

namespace playgta6::gpu {

// Default per-table entry cap for browser polling snapshots (matches PhaseHashMaps::kTopPerPhase).
// Passing 0 disables truncation and emits every tracked entry (up to kMaxHashes = 512).
inline constexpr size_t kDefaultBrowserDiagMaxTableEntries = 32;

struct ReasonCount {
    std::string reason;
    uint64_t count = 0;
};

struct ShaderTableEntry {
    uint64_t hash = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t undercount_max = 0;
    std::vector<ReasonCount> reasons;
};

struct ShaderTableOther {
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    std::vector<ReasonCount> reasons;
};

struct ShaderTablePhase {
    std::string name;
    uint64_t tracked = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t evicted = 0;
    uint64_t other_draws = 0;
    uint64_t other_dispatches = 0;
    std::vector<ShaderTableEntry> entries;
};

struct BindingFallbacksSnapshot {
    uint64_t total = 0;
    uint64_t tracked = 0;
    uint64_t max_hashes = d3d12_guest::BindingFallbackTable::kMaxHashes;
    uint64_t evicted = 0;
    ShaderTableOther other{};
    std::vector<ShaderTableEntry> entries;
    std::vector<ShaderTablePhase> phases;
    d3d12_guest::BindingFallbackTable::UnresolvedReasonCounts unresolved_reasons{};
    // Optional non-canonical custom reason tags (sanitized and JSON-escaped on output).
    std::vector<ReasonCount> extra_unresolved_reasons;
};

struct GpuDropTableSnapshot {
    uint64_t tracked = 0;
    uint64_t max_hashes = d3d12_guest::DropTable::kMaxHashes;
    uint64_t evicted = 0;
    ShaderTableOther other{};
    std::vector<ShaderTableEntry> entries;
    std::vector<ShaderTablePhase> phases;
};

struct RectListBridgeStats {
    uint64_t pipeline_states = 0;
    uint64_t draws_expanded = 0;
    uint64_t draws_skipped = 0;
    uint64_t draws_dropped = 0;
};

struct BrowserBridgeDiagSnapshot {
    bool device_active = false;
    ro_pack::PoolStats ro_pack{};
    st_spill::PoolStats st_spill{};
    RectListBridgeStats rect_list_expanded{};
};

struct BrowserGpuDiagSnapshot {
    TextureBudgetStats texture_budget{};
    d3d12_state::DescriptorLiveCounts descriptor_counts{};
    BindingFallbacksSnapshot binding_fallbacks{};
    GpuDropTableSnapshot gpu_drop_table{};
    BrowserBridgeDiagSnapshot bridge_stats{};
    // IndirectSkipTable::json() (gpu/indirect_skip_table.h), emitted as "indirect_skips" when set.
    std::string indirect_skips_json;
    // storage_format_hints_json() (gpu/storage_texture_census.h), emitted when non-empty.
    std::string storage_format_hints_json;
    // dyn_heap::report_json() (gpu/dyn_heap_bridge.h), emitted as "dyn_heap" when the view is on.
    std::string dyn_heap_json;
    // ring_oversize::json() (gpu/ring_oversize.h), emitted as "ring_oversize" when set (#2419).
    std::string ring_oversize_json;
};

// Captures a bounded snapshot from an explicit BindingFallbackTable / DropTable instance.
BindingFallbacksSnapshot capture_binding_fallbacks_snapshot(
    const d3d12_guest::BindingFallbackTable& table,
    size_t max_entries = kDefaultBrowserDiagMaxTableEntries);

GpuDropTableSnapshot capture_gpu_drop_table_snapshot(
    const d3d12_guest::DropTable& table,
    size_t max_entries = kDefaultBrowserDiagMaxTableEntries);

// Captures the live process-wide GPU diagnostics snapshot (texture_budget, descriptor_live_counts,
// binding_fallback_table, drop_table, and current_device ro_pack/st_spill/rect_list_expanded stats).
BrowserGpuDiagSnapshot capture_browser_gpu_diagnostics_snapshot(
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

// Pure-input JSON formatters (no global state reads).
// `append_browser_gpu_diagnostics_json` appends the comma-separated object fields (without outer
// `{}`): `"texture_budget":{...},"binding_fallbacks":{...},"gpu_drop_table":{...},"bridge_stats":{...}`.
void append_browser_gpu_diagnostics_json(
    std::string& out,
    const BrowserGpuDiagSnapshot& snapshot,
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

std::string format_browser_gpu_diagnostics_fields(
    const BrowserGpuDiagSnapshot& snapshot,
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

std::string browser_gpu_diagnostics_json(
    const BrowserGpuDiagSnapshot& snapshot,
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

// Live-process JSON formatters (convenience wrappers over capture_browser_gpu_diagnostics_snapshot).
void append_browser_gpu_diagnostics_json(
    std::string& out,
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

std::string format_browser_gpu_diagnostics_fields(
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

std::string browser_gpu_diagnostics_json(
    size_t max_table_entries = kDefaultBrowserDiagMaxTableEntries);

}  // namespace playgta6::gpu
