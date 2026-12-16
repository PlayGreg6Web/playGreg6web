// Unit tests for draw-uniform descriptor index chains (gpu/dyn_index_chain.h, docs/DYNAMIC_DESCRIPTOR_ABI.md
// section 6): program validation, SALU-exact evaluation over synthetic root constants and CBVs, heap
// slot -> texture view / sampler checks, and the per-draw resolver with its bind-group key.
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

#include "gpu/descriptor_heap.h"
#include "gpu/dyn_index_chain.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_dyn_index_chain.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)
using namespace playgta6::gpu::dyn_index;
namespace d3d = playgta6::gpu::d3d12_state;

// Root SGPRs and CBVs (dword arrays) of one synthetic draw.
struct FakeInputs : Inputs {
    std::map<uint32_t, uint32_t> sgprs;
    std::vector<std::vector<uint32_t>> cbvs;
    std::vector<bool> gpu_written;
    mutable uint32_t cbv_reads = 0;
    Read sgpr(uint32_t s, uint32_t* v) const override {
        auto it = sgprs.find(s);
        if (it == sgprs.end()) {
            return Read::Unavailable;
        }
        *v = it->second;
        return Read::Ok;
    }
    Read cbv_dword(uint32_t r, uint64_t off, uint32_t* v) const override {
        ++cbv_reads;
        if (r >= cbvs.size() || off % 4 != 0 || off / 4 >= cbvs[r].size()) {
            return Read::Unavailable;
        }
        if (r < gpu_written.size() && gpu_written[r]) {
            return Read::GpuWritten;
        }
        *v = cbvs[r][off / 4];
        return Read::Ok;
    }
};

Insn K(uint32_t v) { return {Op::Const, v}; }
Insn S(uint32_t s) { return {Op::Sgpr, s}; }
Insn C(uint32_t r) { return {Op::Cbv, r}; }
Insn O(Op op) { return {op, 0}; }

// The dominant pack shape: heap[CBV[sgpr + k] << 5] (`s_add_i32`, `s_buffer_load_dword`, `s_lshl_b32`).
Program dominant(uint32_t sgpr, uint32_t k) {
    return Program{{S(sgpr), K(k), O(Op::Add), C(0), K(5), O(Op::Shl)}, 1};
}

void test_validate() {
    CHECK(validate(dominant(7, 16)) == ProgramError::None);
    CHECK(validate(Program{}) == ProgramError::Empty);
    CHECK(validate(Program{{K(1), O(Op::Add)}, 0}) == ProgramError::StackUnderflow);
    CHECK(validate(Program{{C(0)}, 1}) == ProgramError::StackUnderflow);
    CHECK(validate(Program{{K(1), K(2)}, 0}) == ProgramError::NotSingleResult);
    CHECK(validate(Program{{K(1), C(1)}, 1}) == ProgramError::BadCbvRef);
    CHECK(validate(Program{{K(1)}, kMaxCbvRefs + 1}) == ProgramError::BadCbvRef);
    CHECK(validate(Program{{K(1), {Op::Count, 0}}, 0}) == ProgramError::BadOp);
    Program deep;
    for (uint32_t i = 0; i <= kMaxStack; ++i) {
        deep.insns.push_back(K(i));
    }
    CHECK(validate(deep) == ProgramError::StackOverflow);
    Program reads{{K(0)}, 1};
    for (uint32_t i = 0; i <= kMaxCbvReads; ++i) {
        reads.insns.push_back(C(0));
    }
    CHECK(validate(reads) == ProgramError::TooManyCbvReads);
    Program long_prog{{K(0)}, 0};
    for (uint32_t i = 0; i < kMaxInsns; ++i) {
        long_prog.insns.push_back(K(1));
        long_prog.insns.push_back(O(Op::Add));
    }
    CHECK(validate(long_prog) == ProgramError::TooLong);

    Op op{};
    CHECK(parse_op("shl", &op) && op == Op::Shl);
    CHECK(parse_op("cbv", &op) && op == Op::Cbv);
    CHECK(!parse_op("lshl", &op));
    CHECK(std::string_view(op_name(Op::Bfe)) == "bfe");
}

void test_evaluate() {
    FakeInputs in;
    in.sgprs[7] = 0x40;  // material record byte offset
    in.cbvs.push_back(std::vector<uint32_t>(64, 0));
    in.cbvs[0][(0x40 + 16) / 4] = 123;  // heap index
    uint32_t off = 0;
    CHECK(evaluate(dominant(7, 16), in, &off) == Fallback::None && off == 123u * 32u);

    // SMEM ignores the low two offset bits.
    in.sgprs[7] = 0x43;
    CHECK(evaluate(dominant(7, 16), in, &off) == Fallback::None && off == 123u * 32u);

    // Two levels: heap[CBV1[(CBV0[sgpr] & 0xff) << 4] << 5].
    in.sgprs[3] = 8;
    in.cbvs[0][2] = 0xAB05;
    in.cbvs.push_back(std::vector<uint32_t>(32, 0));
    in.cbvs[1][(5 << 4) / 4] = 9;
    const Program two{{S(3), C(0), K(0xff), O(Op::And), K(4), O(Op::Shl), C(1), K(5), O(Op::Shl)}, 2};
    CHECK(validate(two) == ProgramError::None);
    CHECK(evaluate(two, in, &off) == Fallback::None && off == 9u * 32u);

    // 5-CBV and 8-CBV chains (kMaxCbvRefs = 8; e.g. layered PBR material chains).
    FakeInputs deep_in;
    for (uint32_t r = 0; r < kMaxCbvRefs; ++r) {
        deep_in.cbvs.push_back({(r + 1u) * 4u, 77u + r});
    }
    Program five{{K(0), C(0), K(4), O(Op::Sub), C(1), K(8), O(Op::Sub), C(2), K(12), O(Op::Sub),
                  C(3), K(16), O(Op::Sub), C(4), K(5), O(Op::Shl)},
                 5};
    CHECK(validate(five) == ProgramError::None);
    CHECK(evaluate(five, deep_in, &off) == Fallback::None && off == (5u * 4u) << 5);
    Program eight{{K(0), C(0), K(0), O(Op::And), C(1), K(0), O(Op::And), C(2), K(0), O(Op::And),
                   C(3), K(0), O(Op::And), C(4), K(0), O(Op::And), C(5), K(0), O(Op::And),
                   C(6), K(0), O(Op::And), C(7), K(5), O(Op::Shl)},
                  kMaxCbvRefs};
    CHECK(validate(eight) == ProgramError::None);
    CHECK(evaluate(eight, deep_in, &off) == Fallback::None && off == (kMaxCbvRefs * 4u) << 5);

    // SALU semantics: wrap-around, shift amount & 31, bfe, ashr, unsigned min/max.
    CHECK(evaluate(Program{{K(0xffffffffu), K(2), O(Op::Add)}, 0}, in, &off) == Fallback::None && off == 1);
    CHECK(evaluate(Program{{K(1), K(33), O(Op::Shl)}, 0}, in, &off) == Fallback::None && off == 2);
    CHECK(evaluate(Program{{K(0x12345678), K(8 | (12u << 16)), O(Op::Bfe)}, 0}, in, &off) == Fallback::None &&
          off == 0x456);
    CHECK(evaluate(Program{{K(0x12345678), K(4 | (32u << 16)), O(Op::Bfe)}, 0}, in, &off) == Fallback::None &&
          off == 0x01234567);
    CHECK(evaluate(Program{{K(0x12345678), K(4), O(Op::Bfe)}, 0}, in, &off) == Fallback::None && off == 0);
    CHECK(evaluate(Program{{K(0x80000000u), K(4), O(Op::Ashr)}, 0}, in, &off) == Fallback::None &&
          off == 0xf8000000u);
    CHECK(evaluate(Program{{K(3), K(0xfffffffeu), O(Op::Min)}, 0}, in, &off) == Fallback::None && off == 3);
    CHECK(evaluate(Program{{K(6), K(7), O(Op::Mul), K(2), O(Op::Sub), K(1), O(Op::Xor)}, 0}, in, &off) ==
              Fallback::None &&
          off == 41);

    // Refusals.
    CHECK(evaluate(dominant(9, 0), in, &off) == Fallback::SgprUnavailable);
    in.sgprs[7] = 0x1000;  // past the CBV
    CHECK(evaluate(dominant(7, 16), in, &off) == Fallback::CbvUnavailable);
    in.sgprs[7] = 0x40;
    in.gpu_written = {true};
    CHECK(evaluate(dominant(7, 16), in, &off) == Fallback::GpuWritten);
}

d3d::ViewDescriptor srv(uint32_t resource, uint32_t dim, uint32_t array_size = 1) {
    d3d::ViewDescriptor v{};
    v.kind = d3d::DescriptorKind::Srv;
    v.resource_id = resource;
    v.dimension = static_cast<uint8_t>(dim);
    v.array_size = array_size;
    return v;
}

d3d::DescriptorHeap* make_heap(d3d::DescriptorHeapRegistry& reg, d3d::DescriptorHeapType type, uint32_t n) {
    d3d::DescriptorHeapDesc desc;
    desc.type = type;
    desc.num_descriptors = n;
    desc.flags = d3d::DescriptorHeapFlags::ShaderVisible;
    d3d::DescriptorHeap* heap = nullptr;
    CHECK(reg.create_heap(desc, &heap) == d3d::Status::Ok && heap != nullptr);
    return heap;
}

void test_resolve_slots() {
    namespace VD = d3d::ViewDimension;
    CHECK(view_compatible(ViewDim::D2, VD::Texture2D, 1));
    CHECK(view_compatible(ViewDim::D2, VD::Texture2DArray, 1));
    CHECK(!view_compatible(ViewDim::D2, VD::Texture2DArray, 4));
    CHECK(view_compatible(ViewDim::D2Array, VD::Texture2D, 1));
    CHECK(view_compatible(ViewDim::D2Array, VD::TextureCube, 6));
    CHECK(view_compatible(ViewDim::Cube, VD::Texture2DArray, 6));
    CHECK(!view_compatible(ViewDim::Cube, VD::Texture2D, 1));
    CHECK(!view_compatible(ViewDim::D3, VD::Texture2D, 1));
    ViewDim vd{};
    CHECK(parse_view_dim("2d-array", &vd) && vd == ViewDim::D2Array);
    CHECK(parse_view_dim("cube", &vd) && vd == ViewDim::Cube);
    CHECK(!parse_view_dim("1d", &vd));

    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* views = make_heap(reg, d3d::DescriptorHeapType::CbvSrvUav, 8);
    d3d::DescriptorHeap* samplers = make_heap(reg, d3d::DescriptorHeapType::Sampler, 4);
    views->write_view(3, srv(30, VD::Texture2D));
    views->write_view(4, srv(40, VD::Texture2DArray, 4));
    views->write_view(5, srv(50, VD::TextureCube, 6));
    views->write_view(6, srv(60, VD::Buffer));
    d3d::ViewDescriptor cbv{};
    cbv.kind = d3d::DescriptorKind::Cbv;
    cbv.resource_id = 70;
    views->write_view(7, cbv);
    d3d::SamplerDescriptor s{};
    s.kind = d3d::DescriptorKind::Sampler;
    s.desc.max_anisotropy = 8;
    samplers->write_sampler(2, s);

    Slot slot;
    CHECK(resolve_texture(*views, 3 * 32, ViewDim::D2, &slot) == Fallback::None && slot.index == 3 &&
          slot.view.resource_id == 30 && slot.generation != 0);
    CHECK(resolve_texture(*views, 4 * 32, ViewDim::D2Array, &slot) == Fallback::None && slot.view.resource_id == 40);
    CHECK(resolve_texture(*views, 4 * 32, ViewDim::D2, &slot) == Fallback::DimensionMismatch);
    CHECK(resolve_texture(*views, 5 * 32, ViewDim::Cube, &slot) == Fallback::None);
    CHECK(resolve_texture(*views, 6 * 32, ViewDim::D2, &slot) == Fallback::WrongKind);
    CHECK(resolve_texture(*views, 7 * 32, ViewDim::D2, &slot) == Fallback::WrongKind);
    CHECK(resolve_texture(*views, 2 * 32, ViewDim::D2, &slot) == Fallback::EmptySlot);
    CHECK(resolve_texture(*views, 3 * 32 + 16, ViewDim::D2, &slot) == Fallback::Misaligned);
    CHECK(resolve_texture(*views, 8 * 32, ViewDim::D2, &slot) == Fallback::OutOfRange);
    CHECK(resolve_texture(*samplers, 2 * 16, ViewDim::D2, &slot) == Fallback::WrongKind);
    CHECK(resolve_sampler(*samplers, 2 * 16, &slot) == Fallback::None && slot.index == 2 &&
          slot.sampler.desc.max_anisotropy == 8);
    CHECK(resolve_sampler(*samplers, 1 * 16, &slot) == Fallback::EmptySlot);
    CHECK(resolve_sampler(*samplers, 2 * 16 + 8, &slot) == Fallback::Misaligned);
    CHECK(resolve_sampler(*views, 3 * 32, &slot) == Fallback::WrongKind);
    reg.destroy_heap(views);
    reg.destroy_heap(samplers);
}

void test_draw_resolver() {
    namespace VD = d3d::ViewDimension;
    d3d::DescriptorHeapRegistry reg;
    d3d::DescriptorHeap* views = make_heap(reg, d3d::DescriptorHeapType::CbvSrvUav, 16);
    d3d::DescriptorHeap* samplers = make_heap(reg, d3d::DescriptorHeapType::Sampler, 4);
    views->write_view(10, srv(100, VD::Texture2D));
    views->write_view(11, srv(110, VD::Texture2D));
    d3d::SamplerDescriptor s{};
    s.kind = d3d::DescriptorKind::Sampler;
    samplers->write_sampler(1, s);

    FakeInputs in;
    in.sgprs[7] = 0;
    in.cbvs.push_back({10, 11, 1, 99});  // two texture indices, a sampler index, an index past the heap
    std::vector<Binding> bindings(5);
    bindings[0].binding = 2;
    bindings[0].program = Program{{S(7), K(0), O(Op::Add), C(0), K(5), O(Op::Shl)}, 1};
    bindings[1].binding = 3;
    bindings[1].program = Program{{S(7), K(4), O(Op::Add), C(0), K(5), O(Op::Shl)}, 1};
    bindings[2].binding = 4;
    bindings[2].sampler = true;
    bindings[2].program = Program{{K(8), C(0), K(4), O(Op::Shl)}, 1};
    bindings[3].binding = 5;  // no chain reflected
    bindings[4].binding = 6;
    bindings[4].program = Program{{K(12), C(0), K(5), O(Op::Shl)}, 1};

    std::vector<Choice> out;
    DrawResolver off;
    CHECK(!off.options().enabled);  // default off
    off.resolve(bindings, in, views, samplers, &out);
    CHECK(out.size() == 5 && off.stats().resolved == 0 &&
          off.stats().fallback[static_cast<size_t>(Fallback::Disabled)] == 5);

    DrawResolver r(Options{true});
    const uint64_t k1 = r.resolve(bindings, in, views, samplers, &out);
    CHECK(out[0].binding == 2 && out[0].fallback == Fallback::None && out[0].slot.view.resource_id == 100);
    CHECK(out[1].fallback == Fallback::None && out[1].slot.view.resource_id == 110);
    CHECK(out[2].fallback == Fallback::None && out[2].slot.index == 1);
    CHECK(out[3].fallback == Fallback::NoProgram);
    CHECK(out[4].fallback == Fallback::OutOfRange);
    CHECK(r.stats().draws == 1 && r.stats().resolved == 3);

    // Same inputs, same key; another root constant or a rewritten slot changes it.
    CHECK(r.resolve(bindings, in, views, samplers, &out) == k1);
    in.sgprs[7] = 4;  // binding 2 now reads index 11, binding 3 reads 1 (empty slot)
    const uint64_t k2 = r.resolve(bindings, in, views, samplers, &out);
    CHECK(k2 != k1 && out[0].slot.view.resource_id == 110 && out[1].fallback == Fallback::EmptySlot);
    in.sgprs[7] = 0;
    views->write_view(10, srv(101, VD::Texture2D));
    CHECK(r.resolve(bindings, in, views, samplers, &out) != k1 && out[0].slot.view.resource_id == 101);
    CHECK(r.resolve(bindings, in, nullptr, samplers, &out) != k1 && out[0].fallback == Fallback::NoHeap &&
          out[2].fallback == Fallback::None);
    CHECK(r.stats().draws == 5);
    CHECK(std::string_view(fallback_name(Fallback::GpuWritten)) == "gpu_written");
    reg.destroy_heap(views);
    reg.destroy_heap(samplers);
}

}  // namespace

int main() {
    test_validate();
    test_evaluate();
    test_resolve_slots();
    test_draw_resolver();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_dyn_index_chain: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_dyn_index_chain: all passed\n");
    return 0;
}
