// Draw-uniform descriptor index chains (docs/DYNAMIC_DESCRIPTOR_ABI.md section 6, #2419): the runtime
// half of the texture / sampler side of the dynamic descriptor ABI.
//
// Most `dynamic_offset_unbounded` textures and samplers are loaded from the resource (sampler) heap at
// an SGPR offset the CPU can compute before the draw: a root constant, a dword of a constant buffer
// read at a root-constant offset, a dword of a second constant buffer indexed by the first, shifted
// and masked. RDNA2 keeps every T#/S# in SGPRs, so the offset is at least wave-uniform; when it only
// depends on root arguments and CPU-written constant buffers it is uniform over the whole draw.
//
// The translator emits that SGPR offset as a small postfix program over u32 values (SALU wrap-around
// semantics). Per draw the runtime evaluates it against the current root arguments, turns the heap
// byte offset into a heap slot, checks the slot holds a view the binding can use and binds that
// view at the binding's fixed slot. Anything it cannot evaluate falls back to today's dummy, counted
// by reason.
//
// Pure bookkeeping (no WebGPU): program validation, evaluation, heap slot -> view, the per-draw
// resolver and its bind-group key. The bridge uses evaluate() through gpu/dyn_index_join.h (behind the
// default-off `dynamic_descriptors` switch); nothing resolves until the translator emits `index_chain`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "gpu/descriptor_heap.h"

namespace playgta6::gpu::dyn_index {

using d3d12_state::DescriptorHeap;
using d3d12_state::SamplerDescriptor;
using d3d12_state::ViewDescriptor;

// Postfix ops. Binary ops pop b, then a, and push `a op b`; shift amounts use b & 31 (s_lshl_b32).
//   Const k   push k
//   Sgpr s    push user SGPR s (the bridge joins it to a root-constant dword)
//   Cbv r     pop a byte offset, push the dword of CBV ref r at (offset & ~3) (SMEM ignores bits 1:0)
//   Bfe       s_bfe_u32: b = offset (bits 4:0) | width << 16 (bits 22:16)
enum class Op : uint8_t { Const, Sgpr, Cbv, Add, Sub, Mul, Shl, Shr, Ashr, And, Or, Xor, Min, Max, Bfe, Count };
const char* op_name(Op op);
bool parse_op(std::string_view name, Op* out);

struct Insn {
    Op op = Op::Const;
    uint32_t arg = 0;  // Const: value, Sgpr: user SGPR, Cbv: CBV ref index
};

constexpr uint32_t kMaxInsns = 48;
constexpr uint32_t kMaxStack = 8;
constexpr uint32_t kMaxCbvReads = 8;
constexpr uint32_t kMaxCbvRefs = 4;

// One chain. Its result is the heap byte offset the stage's s_load reads the descriptor from (the
// SMEM soffset plus the instruction's immediate offset).
struct Program {
    std::vector<Insn> insns;
    uint32_t cbv_refs = 0;  // CBV refs the Cbv ops index; the bridge joins each to a root CBV / table / constants
};

enum class ProgramError : uint8_t {
    None,
    Empty,
    TooLong,
    BadOp,
    StackUnderflow,
    StackOverflow,
    NotSingleResult,
    BadCbvRef,
    TooManyCbvReads,
};
const char* program_error_name(ProgramError e);
ProgramError validate(const Program& p);

enum class Read : uint8_t { Ok, Unavailable, GpuWritten };

// The values a chain reads, under the current root arguments of the draw.
class Inputs {
public:
    virtual ~Inputs() = default;
    virtual Read sgpr(uint32_t user_sgpr, uint32_t* value) const = 0;
    // GpuWritten: the buffer was written on the GPU earlier in the frame, so the CPU copy is stale.
    virtual Read cbv_dword(uint32_t cbv_ref, uint64_t byte_offset, uint32_t* value) const = 0;
};

enum class Fallback : uint8_t {
    None,
    Disabled,
    NoProgram,
    BadProgram,
    SgprUnavailable,
    CbvUnavailable,
    GpuWritten,
    NoHeap,
    Misaligned,
    OutOfRange,
    EmptySlot,
    WrongKind,
    DimensionMismatch,
    Count,
};
const char* fallback_name(Fallback f);

// Runs a program that passed validate(). None on success.
Fallback evaluate(const Program& p, const Inputs& in, uint32_t* heap_byte_offset);

// Reflection `view_dimension` of the binding the chain feeds.
enum class ViewDim : uint8_t { D2, D2Array, Cube, CubeArray, D3 };
bool parse_view_dim(std::string_view s, ViewDim* out);
// Whether a WebGPU view of that dimension can be made from an SRV of D3D12 `view_dimension`.
bool view_compatible(ViewDim want, uint32_t view_dimension, uint32_t array_size);

struct Slot {
    uint32_t index = 0;
    uint64_t generation = 0;  // heap slot generation, for bind-group reuse
    ViewDescriptor view{};
    SamplerDescriptor sampler{};
};
// Heap byte offset -> slot holding an SRV texture view usable as `dim`.
Fallback resolve_texture(const DescriptorHeap& heap, uint64_t heap_byte_offset, ViewDim dim, Slot* out);
// Heap byte offset -> slot holding a sampler.
Fallback resolve_sampler(const DescriptorHeap& heap, uint64_t heap_byte_offset, Slot* out);

struct Binding {
    uint32_t binding = 0;
    bool sampler = false;
    ViewDim dim = ViewDim::D2;
    Program program;  // empty: no chain reflected
};

struct Choice {
    uint32_t binding = 0;
    Fallback fallback = Fallback::None;  // None: bind `slot`; else bind the dummy
    Slot slot{};
};

struct Stats {
    uint64_t draws = 0;
    uint64_t resolved = 0;
    uint64_t fallback[static_cast<size_t>(Fallback::Count)] = {};
};

struct Options {
    bool enabled = false;
};

class DrawResolver {
public:
    explicit DrawResolver(Options options = {});

    // One Choice per binding, same order. Returns the bind-group key over (binding, slot,
    // slot generation) of the resolved bindings and the fallbacks: equal keys can reuse a bind group.
    uint64_t resolve(const std::vector<Binding>& bindings, const Inputs& in, const DescriptorHeap* resource_heap,
                     const DescriptorHeap* sampler_heap, std::vector<Choice>* out);

    const Options& options() const { return options_; }
    const Stats& stats() const { return stats_; }

private:
    Options options_{};
    Stats stats_{};
};

}  // namespace playgta6::gpu::dyn_index
