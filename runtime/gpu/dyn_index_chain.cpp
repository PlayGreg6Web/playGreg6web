#include "gpu/dyn_index_chain.h"

namespace playgta6::gpu::dyn_index {

namespace ViewDimension = d3d12_state::ViewDimension;
using d3d12_state::DescriptorKind;

namespace {

constexpr const char* kOpNames[] = {"const", "sgpr", "cbv", "add", "sub", "mul", "shl", "shr",
                                    "ashr",  "and",  "or",  "xor", "min", "max", "bfe"};
static_assert(sizeof(kOpNames) / sizeof(kOpNames[0]) == static_cast<size_t>(Op::Count));

bool is_binary(Op op) { return op >= Op::Add && op < Op::Count; }

uint32_t apply(Op op, uint32_t a, uint32_t b) {
    switch (op) {
    case Op::Add:
        return a + b;
    case Op::Sub:
        return a - b;
    case Op::Mul:
        return a * b;
    case Op::Shl:
        return a << (b & 31u);
    case Op::Shr:
        return a >> (b & 31u);
    case Op::Ashr:
        return static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31u));
    case Op::And:
        return a & b;
    case Op::Or:
        return a | b;
    case Op::Xor:
        return a ^ b;
    case Op::Min:
        return a < b ? a : b;
    case Op::Max:
        return a > b ? a : b;
    case Op::Bfe: {
        const uint32_t offset = b & 31u;
        const uint32_t width = (b >> 16) & 0x7fu;
        const uint32_t v = a >> offset;
        return width >= 32u ? v : v & ((1u << width) - 1u);
    }
    default:
        return 0;
    }
}

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

bool slot_index(const DescriptorHeap& heap, uint64_t byte_offset, uint32_t* index, Fallback* f) {
    const uint32_t inc = heap.increment();
    if (inc == 0 || byte_offset % inc != 0) {
        *f = Fallback::Misaligned;
        return false;
    }
    const uint64_t idx = byte_offset / inc;
    if (idx >= heap.capacity()) {
        *f = Fallback::OutOfRange;
        return false;
    }
    *index = static_cast<uint32_t>(idx);
    return true;
}

}  // namespace

const char* op_name(Op op) {
    return op < Op::Count ? kOpNames[static_cast<size_t>(op)] : "?";
}

bool parse_op(std::string_view name, Op* out) {
    for (size_t i = 0; i < static_cast<size_t>(Op::Count); ++i) {
        if (name == kOpNames[i]) {
            *out = static_cast<Op>(i);
            return true;
        }
    }
    return false;
}

const char* program_error_name(ProgramError e) {
    switch (e) {
    case ProgramError::None:
        return "none";
    case ProgramError::Empty:
        return "empty";
    case ProgramError::TooLong:
        return "too_long";
    case ProgramError::BadOp:
        return "bad_op";
    case ProgramError::StackUnderflow:
        return "stack_underflow";
    case ProgramError::StackOverflow:
        return "stack_overflow";
    case ProgramError::NotSingleResult:
        return "not_single_result";
    case ProgramError::BadCbvRef:
        return "bad_cbv_ref";
    case ProgramError::TooManyCbvReads:
        return "too_many_cbv_reads";
    }
    return "?";
}

ProgramError validate(const Program& p) {
    if (p.insns.empty()) {
        return ProgramError::Empty;
    }
    if (p.insns.size() > kMaxInsns) {
        return ProgramError::TooLong;
    }
    if (p.cbv_refs > kMaxCbvRefs) {
        return ProgramError::BadCbvRef;
    }
    uint32_t depth = 0, cbv_reads = 0;
    for (const Insn& i : p.insns) {
        if (i.op == Op::Const || i.op == Op::Sgpr) {
            if (++depth > kMaxStack) {
                return ProgramError::StackOverflow;
            }
        } else if (i.op == Op::Cbv) {
            if (depth < 1) {
                return ProgramError::StackUnderflow;
            }
            if (i.arg >= p.cbv_refs) {
                return ProgramError::BadCbvRef;
            }
            if (++cbv_reads > kMaxCbvReads) {
                return ProgramError::TooManyCbvReads;
            }
        } else if (is_binary(i.op)) {
            if (depth < 2) {
                return ProgramError::StackUnderflow;
            }
            --depth;
        } else {
            return ProgramError::BadOp;
        }
    }
    return depth == 1 ? ProgramError::None : ProgramError::NotSingleResult;
}

const char* fallback_name(Fallback f) {
    switch (f) {
    case Fallback::None:
        return "none";
    case Fallback::Disabled:
        return "disabled";
    case Fallback::NoProgram:
        return "no_program";
    case Fallback::BadProgram:
        return "bad_program";
    case Fallback::SgprUnavailable:
        return "sgpr_unavailable";
    case Fallback::CbvUnavailable:
        return "cbv_unavailable";
    case Fallback::GpuWritten:
        return "gpu_written";
    case Fallback::NoHeap:
        return "no_heap";
    case Fallback::Misaligned:
        return "misaligned";
    case Fallback::OutOfRange:
        return "out_of_range";
    case Fallback::EmptySlot:
        return "empty_slot";
    case Fallback::WrongKind:
        return "wrong_kind";
    case Fallback::DimensionMismatch:
        return "dimension_mismatch";
    case Fallback::Count:
        break;
    }
    return "?";
}

Fallback evaluate(const Program& p, const Inputs& in, uint32_t* heap_byte_offset) {
    uint32_t stack[kMaxStack];
    uint32_t depth = 0;
    for (const Insn& i : p.insns) {
        switch (i.op) {
        case Op::Const:
            stack[depth++] = i.arg;
            break;
        case Op::Sgpr: {
            uint32_t v = 0;
            if (in.sgpr(i.arg, &v) != Read::Ok) {
                return Fallback::SgprUnavailable;
            }
            stack[depth++] = v;
            break;
        }
        case Op::Cbv: {
            uint32_t v = 0;
            const Read r = in.cbv_dword(i.arg, stack[depth - 1] & ~3u, &v);
            if (r != Read::Ok) {
                return r == Read::GpuWritten ? Fallback::GpuWritten : Fallback::CbvUnavailable;
            }
            stack[depth - 1] = v;
            break;
        }
        default: {
            const uint32_t b = stack[--depth];
            stack[depth - 1] = apply(i.op, stack[depth - 1], b);
            break;
        }
        }
    }
    *heap_byte_offset = stack[0];
    return Fallback::None;
}

bool parse_view_dim(std::string_view s, ViewDim* out) {
    if (s == "2d") {
        *out = ViewDim::D2;
    } else if (s == "2d-array") {
        *out = ViewDim::D2Array;
    } else if (s == "cube") {
        *out = ViewDim::Cube;
    } else if (s == "cube-array") {
        *out = ViewDim::CubeArray;
    } else if (s == "3d") {
        *out = ViewDim::D3;
    } else {
        return false;
    }
    return true;
}

bool view_compatible(ViewDim want, uint32_t view_dimension, uint32_t array_size) {
    switch (want) {
    case ViewDim::D2:
        return view_dimension == ViewDimension::Texture2D ||
               (view_dimension == ViewDimension::Texture2DArray && array_size == 1);
    case ViewDim::D2Array:
        // A 2D texture views as a one-layer array; a cube as its six layers.
        return view_dimension == ViewDimension::Texture2DArray || view_dimension == ViewDimension::Texture2D ||
               view_dimension == ViewDimension::TextureCube || view_dimension == ViewDimension::TextureCubeArray;
    case ViewDim::Cube:
        return view_dimension == ViewDimension::TextureCube ||
               (view_dimension == ViewDimension::Texture2DArray && array_size == 6);
    case ViewDim::CubeArray:
        return view_dimension == ViewDimension::TextureCubeArray;
    case ViewDim::D3:
        return view_dimension == ViewDimension::Texture3D;
    }
    return false;
}

Fallback resolve_texture(const DescriptorHeap& heap, uint64_t heap_byte_offset, ViewDim dim, Slot* out) {
    Fallback f = Fallback::None;
    uint32_t index = 0;
    if (!slot_index(heap, heap_byte_offset, &index, &f)) {
        return f;
    }
    const ViewDescriptor* v = heap.view(index);
    if (v == nullptr) {
        return Fallback::WrongKind;  // a sampler heap
    }
    if (v->kind == DescriptorKind::Empty || v->resource_id == 0) {
        return Fallback::EmptySlot;
    }
    if (v->kind != DescriptorKind::Srv || v->dimension == ViewDimension::Buffer) {
        return Fallback::WrongKind;
    }
    if (!view_compatible(dim, v->dimension, v->array_size)) {
        return Fallback::DimensionMismatch;
    }
    out->index = index;
    out->generation = heap.slot_generation(index);
    out->view = *v;
    return Fallback::None;
}

Fallback resolve_sampler(const DescriptorHeap& heap, uint64_t heap_byte_offset, Slot* out) {
    Fallback f = Fallback::None;
    uint32_t index = 0;
    if (!slot_index(heap, heap_byte_offset, &index, &f)) {
        return f;
    }
    const SamplerDescriptor* s = heap.sampler(index);
    if (s == nullptr) {
        return Fallback::WrongKind;  // a view heap
    }
    if (s->kind != DescriptorKind::Sampler) {
        return Fallback::EmptySlot;
    }
    out->index = index;
    out->generation = heap.slot_generation(index);
    out->sampler = *s;
    return Fallback::None;
}

DrawResolver::DrawResolver(Options options) : options_(options) {}

uint64_t DrawResolver::resolve(const std::vector<Binding>& bindings, const Inputs& in,
                               const DescriptorHeap* resource_heap, const DescriptorHeap* sampler_heap,
                               std::vector<Choice>* out) {
    out->assign(bindings.size(), Choice{});
    ++stats_.draws;
    uint64_t key = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < bindings.size(); ++i) {
        const Binding& b = bindings[i];
        Choice& c = (*out)[i];
        c.binding = b.binding;
        if (!options_.enabled) {
            c.fallback = Fallback::Disabled;
        } else if (b.program.insns.empty()) {
            c.fallback = Fallback::NoProgram;
        } else if (validate(b.program) != ProgramError::None) {
            c.fallback = Fallback::BadProgram;
        } else {
            uint32_t offset = 0;
            c.fallback = evaluate(b.program, in, &offset);
            if (c.fallback == Fallback::None) {
                const DescriptorHeap* heap = b.sampler ? sampler_heap : resource_heap;
                if (heap == nullptr) {
                    c.fallback = Fallback::NoHeap;
                } else {
                    c.fallback = b.sampler ? resolve_sampler(*heap, offset, &c.slot)
                                           : resolve_texture(*heap, offset, b.dim, &c.slot);
                }
            }
        }
        if (c.fallback == Fallback::None) {
            ++stats_.resolved;
            key = mix(key, (uint64_t{b.binding} << 32) | c.slot.index);
            key = mix(key, c.slot.generation);
        } else {
            ++stats_.fallback[static_cast<size_t>(c.fallback)];
            key = mix(key, (uint64_t{b.binding} << 32) | 0xffffffffull);
        }
    }
    return key;
}

}  // namespace playgta6::gpu::dyn_index
