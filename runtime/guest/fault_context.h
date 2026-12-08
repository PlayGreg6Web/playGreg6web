// Per-thread fault context (#2419): what a guest thread was doing just before it faulted, kept where it
// survives the thread.
//
// Two consumers:
//  * In-process faults (an indirect call to an unknown target, a guest trap, an unimplemented COM slot,
//    ...): guest/boot.cpp captures thread_context_json() on the faulting thread and puts it in the
//    report's `fault` block, its fault_record and the `[fault-record]` line.
//  * A wasm trap (e.g. "memory access out of bounds") kills the thread without running any runtime
//    code. The table below is a fixed block in shared linear memory, so the coordinator can still read
//    it after the trap (web/telemetry/fault_context_table.js) and log it as a `[fault-record]`.
//
// Only names, addresses and counts are recorded: no guest memory contents.
//
// Layout (little-endian, offsets in bytes; read by web/telemetry/fault_context_table.js). The table's
// address is published at offset 80 of the thread state table header (os/thread_state_table.h), and
// slot i belongs to the thread holding thread state slot i (valid while both slots carry the same tid).
//   header (128): u32 magic 'PG6F', u32 version, u32 slot_count, u32 slot_bytes, u32 host_ring,
//     u32 d3d12_ring, u32 dispatch_record_bytes, u32 0, u64 arena_base @32, u64 arena_end @40,
//     u64 phantom_base @48, u64 phantom_limit @56, u64 synthetic_base @64, u64 synthetic_limit @72,
//     u64 fake_gpu_va_base @80, u64 window_base @88, u64 window_limit @96.
//   slot (kSlotBytes) at 128 + i * kSlotBytes: u32 tid (thread state tid when bound), u32 guest_tid,
//     u32 dispatch_ring_len, u32 0, u64 dispatch_ring (address of the thread's dispatch ring: records
//     of {u64 target, u64 return_address, u64 rcx, u64 rdx}), u64 dispatch_count (address of its u64
//     count; entry k lives at k % len), u64 host_calls @32, u64 d3d12_calls @40, u64 stack_limit @48,
//     u64 stack_top @56, then host[kHostRing] and d3d12[kD3d12Ring] call records {u64 target,
//     u64 name (address of a NUL-terminated name, 0: unnamed)} (entry k at k % ring).

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace playgta6::os {
class VirtualMemoryArena;
}

namespace playgta6::guest::fault_context {

inline constexpr uint32_t kMagic = 0x46364750u;  // 'PG6F'
inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kSlotCount = 192;  // = os::thread_state::kSlotCount
inline constexpr uint32_t kHeaderBytes = 128;
inline constexpr uint32_t kHostRing = 32;
inline constexpr uint32_t kD3d12Ring = 16;
inline constexpr uint32_t kSlotHeadBytes = 64;
inline constexpr uint32_t kSlotBytes = kSlotHeadBytes + (kHostRing + kD3d12Ring) * 16;
inline constexpr uint32_t kDispatchRecordBytes = 32;
inline constexpr uint64_t kNullPageLimit = 0x10000;

// Binds the calling thread's slot: its dispatch ring (records of kDispatchRecordBytes, owned by the
// caller for the thread's life), the ring's count and the active guest thread (on every switch).
void register_thread(const void* dispatch_ring, uint32_t ring_len, const uint64_t* dispatch_count,
                     uint32_t guest_tid, uint64_t stack_limit, uint64_t stack_top) noexcept;
// One dispatch to a host callable or an import thunk (name: a stable NUL-terminated string, or null).
// D3D12 calls (ID3D12* methods, D3D12* exports) also go to the thread's D3D12 ring.
void note_host_call(uint64_t target, const char* name) noexcept;
bool is_d3d12_name(const char* name) noexcept;

// Range class of a guest address: null_page, host_thunk, fake_gpu_va, gpu_mirror (GPU window or
// phantom GPU space), cpu_window, translated_window, guest_stack, guest_heap (committed arena pages),
// reserved_uncommitted, unmapped. `arena` may be null (then arena addresses are "guest_arena").
const char* address_class(uint64_t va, const os::VirtualMemoryArena* arena, uint64_t stack_limit = 0,
                          uint64_t stack_top = 0);

// {"thread_name", "address_class", "recent_host_calls": [names, oldest first], "recent_d3d12_calls"}
// for the calling thread; `va` is the faulting address. Up to `max_calls` names per list.
std::string thread_context_json(uint64_t va, const os::VirtualMemoryArena* arena, size_t max_calls = 16);

// The table (kHeaderBytes + kSlotCount * kSlotBytes bytes); also publishes it in the thread state header.
const uint8_t* table() noexcept;
size_t table_bytes() noexcept;
void reset_for_testing() noexcept;

}  // namespace playgta6::guest::fault_context
