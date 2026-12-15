// Per-draw resolution of reflected descriptor index chains (docs/DYNAMIC_DESCRIPTOR_ABI.md section 6.3,
// steps T2/T3, #2419): the glue between the chain evaluator (gpu/dyn_index_chain.h), the stage
// reflection and the bind-group compiler (gpu/descriptor_heap.h).
//
// - Reflection: a texture / sampler binding whose source is `{"index_chain": {...}}` parses as an
//   unresolved `dynamic_offset_unbounded` binding that carries a chain id (parse_reflected_chain,
//   intern_reflected_chain). Without the switch it binds the dummy exactly as before.
// - Join (switch on): the chain's user SGPRs become root-constant dwords and its CBV refs root
//   parameters (join_chain); the binding joins as a heap-indexed descriptor whose heap byte offset
//   is the chain's result (ShaderBinding::index_chain).
// - Draw: the bind-group compiler evaluates the joined chain under the draw's root arguments
//   (heap_byte_offset) and binds the heap slot it names. The slot key already covers the offset, so a
//   new offset makes a new bind group. Outcomes are counted per frame and in total (report_json).
//
// Enabled by default independently of `dyn_heap` (CPU-evaluated index chains; PG6_DYN_INDEX_CHAIN=0 disables).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/dyn_index_chain.h"

namespace playgta6::gpu::dyn_index {

using d3d12_state::HeapIndexSource;

void configure(const Options& options);
bool enabled();

// A CBV ref as reflected: the CBV_REF shapes `cbv_indexed_*` uses.
enum class CbvShape : uint8_t { RootDescriptor = 0, Table = 1, RootConstants = 2 };
struct ReflectedCbvRef {
    CbvShape shape = CbvShape::RootDescriptor;
    uint32_t user_sgpr = 0;
    uint32_t table_byte_offset = 0;
    bool table_offset_given = false;
};

// One `index_chain` source. Sgpr ops carry the user SGPR.
struct ReflectedChain {
    Program program;
    bool sampler_heap = false;
    std::vector<ReflectedCbvRef> cbvs;
};

// Parses the JSON value of an `index_chain` source member. The program must pass validate().
bool parse_reflected_chain(std::string_view json, ReflectedChain* out, std::string* err);

// Joined chain. Sgpr ops carry an index into `sgprs`.
struct SgprRef {
    uint32_t parameter = d3d12_state::kNoIndex;
    uint32_t dword = 0;
};
struct CbvRef {
    HeapIndexSource source = HeapIndexSource::CbRootDescriptor;
    uint32_t parameter = d3d12_state::kNoIndex;  // kNoIndex + CbTable: the SM 6.6 implicit resource heap
    uint32_t table_slot = 0;                     // CbTable
    uint32_t byte_base = 0;                      // CbRootConstants: byte of the SGPR inside the parameter
};
struct JoinedChain {
    Program program;
    bool sampler_heap = false;
    std::vector<SgprRef> sgprs;
    std::vector<CbvRef> cbvs;
};

using SgprJoin = std::function<bool(uint32_t user_sgpr, SgprRef* out, std::string* why)>;
using CbvJoin = std::function<bool(const ReflectedCbvRef& ref, CbvRef* out, std::string* why)>;
bool join_chain(const ReflectedChain& chain, const SgprJoin& sgpr, const CbvJoin& cbv, JoinedChain* out,
                std::string* why);

// Bounded interning pools (65,536 entries each, lock-free reads). Ids are 1-based; 0 = none (or the
// pool is full: the binding keeps the dummy).
uint32_t intern_reflected_chain(const ReflectedChain& chain);
const ReflectedChain* reflected_chain(uint32_t id);
uint32_t intern_joined_chain(const JoinedChain& chain);
const JoinedChain* joined_chain(uint32_t id);

// The bind-time reads of a joined chain (the bridge implements them over the root arguments).
class ChainReads {
public:
    virtual ~ChainReads() = default;
    virtual bool root_constant(uint32_t parameter, uint32_t dword, uint32_t* value) const = 0;
    virtual bool cbv_dword(const CbvRef& cbv, uint64_t byte_offset, uint32_t* value) const = 0;
};

// The heap byte offset `chain` selects. None on success, else SgprUnavailable / CbvUnavailable.
Fallback heap_byte_offset(const JoinedChain& chain, const ChainReads& reads, uint32_t* byte_offset);

// Counters. note_draw: one chain binding resolved for a draw (Fallback::None = bound the slot);
// note_join: a chain binding at the layout join. note_frame rolls the frame counters.
void note_draw(Fallback outcome);
void note_join(bool ok);
void note_frame();

struct Counters {
    uint64_t joined = 0;       // bindings joined with a chain
    uint64_t join_failed = 0;  // chain bindings left as the dummy at the join
    uint64_t resolved = 0;
    uint64_t unresolved = 0;   // sum of the fallbacks
    uint64_t fallback[static_cast<size_t>(Fallback::Count)] = {};
    uint64_t frames = 0;
    uint64_t last_frame_resolved = 0;
    uint64_t last_frame_unresolved = 0;
    uint64_t max_frame_resolved = 0;
};
Counters counters();
void reset_counters();
// {"enabled", "joined", "join_failed", "resolved", "unresolved", "fallback": {...}, "frames",
//  "last_frame": {"resolved", "unresolved"}, "max_frame_resolved"}
std::string report_json();

}  // namespace playgta6::gpu::dyn_index
