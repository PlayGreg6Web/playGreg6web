// Native executor reflection loader (gpu/native_exec/reflection_model.h), checked against the rules of
// web/workers/reflection_loader.js: the `playgta6-stage-reflection` sidecar (v1..v3), the S6
// layout-manifest.json, the registry lookups, the merged bind group layout descriptors and the
// reflected vertex buffer layout. No GPU involved.
#include <atomic>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "gpu/native_exec/m1_model.h"
#include "gpu/native_exec/reflection_model.h"
#include "test_scratch.h"

namespace {
int g_failures = 0;
void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [test_native_exec_reflection.cpp:%d]: %s\n", line, expr);
        ++g_failures;
    }
}
#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

using namespace playgta6::gpu::native_exec;
using namespace playgta6::gpu::native_exec::reflect;
using K = LayoutEntryDesc::Kind;

std::string sidecar(int version, const std::string& stages) {
    return std::string(R"({"schema":"playgta6-stage-reflection","version":)") + std::to_string(version) + R"(,"stages":{)" + stages + "}}";
}

const char* kVs = R"("0x00000000000000a1":{"stage":"vertex","entry_point":"vtx",
  "vertex_inputs":[
    {"location":2,"vb_slot":0,"byte_offset":8,"components":4,"component_type":"f32","fetch_format":"unorm8x4"},
    {"location":0,"vb_slot":0,"byte_offset":0,"components":2,"component_type":"f32","fetch_format":"float32x2"}],
  "bindings":[
    {"group":1,"binding":0,"kind":"uniform","min_binding_size_bytes":16,"source":{"user_sgpr":8,"table_byte_offset":0}},
    {"group":1,"binding":3,"kind":"texture","view_dimension":"2d","sample_type":"unfilterable_float","source":{"user_sgpr":8,"table_byte_offset":32}},
    {"group":1,"binding":4,"kind":"sampler","source":{"static_sampler":0}}]})";
const char* kFs = R"("0xA2":{"stage":"pixel",
  "bindings":[
    {"group":1,"binding":1,"kind":"uniform","source":{"user_sgpr":9,"root_constants":true}},
    {"group":1,"binding":3,"kind":"texture","view_dimension":"2d","sample_type":"float","source":{"user_sgpr":8,"table_byte_offset":32}},
    {"group":1,"binding":4,"kind":"sampler","source":{"static_sampler":0}}]})";

void test_json() {
    Json j;
    parse_json(R"({"a":[1,2.5,-3e2,true,false,null,"x\u00e9\n"],"b":{"c":"d"},"a":7,"9":1,"1":2,"z":0})", &j);
    CHECK(j.is_obj());
    // a duplicate key keeps its first position and takes the last value; array-index keys come first.
    CHECK(j.o.size() == 5);
    CHECK(j.o[0].first == "1" && j.o[1].first == "9" && j.o[2].first == "a" && j.o[3].first == "b" && j.o[4].first == "z");
    CHECK(j.get("a")->is_num() && j.get("a")->n == 7);
    CHECK(j.get("missing") == nullptr);
    Json k;
    parse_json(R"(["x\u00e9\ud83d\ude00", -3e2, 2.5e-1])", &k);
    CHECK(k.a[0].s == "x\xc3\xa9\xf0\x9f\x98\x80" && k.a[1].n == -300 && k.a[2].n == 0.25);
    const char* bad[] = {"", "{", "[1,]", "{\"a\":1,}", "01", "1.", "\"a", "tru", "{\"a\" 1}", "[1] x", "'a'", "{\"a\":\"\\x\"}", "-"};
    for (const char* b : bad) {
        Json x;
        bool threw = false;
        try {
            parse_json(b, &x);
        } catch (const ReflectError&) {
            threw = true;
        }
        CHECK(threw);
    }
}

void test_sidecar_stage_records() {
    ReflectionRegistry reg;
    CHECK(reg.shader_count() == 0);
    const std::string err = reg.load(sidecar(3, std::string(kVs) + "," + kFs));
    CHECK(err.empty());
    CHECK(reg.shader_count() == 2);
    const StageRecord* vs = reg.by_hash(0xa1);
    const StageRecord* fs = reg.by_hash(0xa2);
    CHECK(vs && fs);
    CHECK(vs->stage == "vertex" && vs->entry_point == "vtx" && vs->visibility == kVisVertex);
    CHECK(fs->stage == "fragment" && fs->entry_point == "fs_main" && fs->visibility == kVisFragment);  // "pixel" + default entry
    CHECK(vs->hash_hex == "0x00000000000000a1");
    // vertex inputs sorted by location; the format is the fetch format
    CHECK(vs->vertex_inputs.size() == 2 && vs->vertex_inputs[0].location == 0 && vs->vertex_inputs[1].location == 2);
    CHECK(vs->vertex_inputs[0].format == "float32x2" && vs->vertex_inputs[1].format == "unorm8x4");
    // group layouts: group 0 empty, group 1 sorted by binding, visibility of the stage
    CHECK(vs->group_layouts.size() == 2 && vs->group_layouts[0].empty() && vs->group_layouts[1].size() == 3);
    const auto& g1 = vs->group_layouts[1];
    CHECK(g1[0].binding == 0 && g1[0].kind == K::Buffer && g1[0].buffer_type == 0 && g1[0].min_binding_size == 16);
    CHECK(g1[1].binding == 3 && g1[1].kind == K::Texture && g1[1].sample_type == 1 && g1[1].view_dim == 2);  // unfilterable-float
    CHECK(g1[2].binding == 4 && g1[2].kind == K::Sampler && g1[2].sampler_type == 0 && g1[2].visibility == kVisVertex);
    // lookups: by hash only (sidecar stages are not indexed by entry point)
    CHECK(reg.lookup_hash(0xa1) == vs && reg.lookup_hash(0x77) == nullptr);
    CHECK(reg.lookup_name("vertex:vtx") == nullptr);
    CHECK(reg.stats().lookup_hits == 1 && reg.stats().lookup_misses == 2);
}

void test_sidecar_validation() {
    auto rejects = [](int version, const std::string& stages) {
        ReflectionRegistry r;
        const bool bad = !r.load(sidecar(version, stages)).empty();
        return bad && r.shader_count() == 0;
    };
    auto accepts = [](int version, const std::string& stages) {
        ReflectionRegistry r;
        return r.load(sidecar(version, stages)).empty() && r.shader_count() == 1;
    };
    auto stage = [](const std::string& body) { return R"("0x1":{"stage":"compute",)" + body + "}"; };
    auto bnd = [](const std::string& b) { return R"("bindings":[)" + b + "]"; };
    const std::string storage = R"({"group":0,"binding":0,"kind":"storage","source":)";

    CHECK(accepts(3, stage(bnd(storage + R"({"user_sgpr":4,"table_byte_offset":0}})"))));
    // version window and schema
    ReflectionRegistry r0;
    CHECK(!r0.load(R"({"schema":"other","version":1,"stages":{}})").empty());
    CHECK(!r0.load(R"({"schema":"playgta6-stage-reflection","version":0,"stages":{}})").empty());
    CHECK(!r0.load(R"({"schema":"playgta6-stage-reflection","version":4,"stages":{}})").empty());
    CHECK(!r0.load(R"({"schema":"playgta6-stage-reflection","version":1.5,"stages":{}})").empty());
    CHECK(!r0.load(R"({"schema":"playgta6-stage-reflection","version":1})").empty());  // stages missing
    CHECK(r0.load(R"({"schema":"playgta6-stage-reflection","version":1,"stages":{}})").empty() && r0.shader_count() == 0);
    // bad hash / stage / duplicates
    CHECK(rejects(1, R"("0xzz":{"stage":"compute","bindings":[]})"));
    CHECK(rejects(1, R"("0x1":{"stage":"geometry","bindings":[]})"));
    CHECK(rejects(1, R"("0x1":{"stage":"compute","bindings":[]},"0x0000000000000001":{"stage":"compute","bindings":[]})"));
    CHECK(rejects(1, R"("0x1":{"stage":"compute"})"));  // bindings missing
    CHECK(rejects(1, R"("0x1":5)"));
    CHECK(rejects(1, R"("0x11111111111111111":{"stage":"compute","bindings":[]})"));  // 17 digits
    // duplicate slot, unknown kind, missing source, bad group
    CHECK(rejects(1, stage(bnd(storage + R"({"static_sampler":0}},)" + storage + R"({"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"image","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler"})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":-1,"binding":0,"kind":"sampler","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0.5,"kind":"sampler","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":64,"binding":0,"kind":"sampler","source":{"static_sampler":0}})"))));  // group limit
    CHECK(accepts(1, stage(bnd(R"({"group":63,"binding":0,"kind":"sampler","source":{"static_sampler":0}})"))));
    // unresolved sources: version >= 3 only, never for a writable kind
    const std::string unresolved = R"({"group":0,"binding":0,"kind":"texture","source":{"unresolved":"bindless"}})";
    CHECK(accepts(3, stage(bnd(unresolved))));
    CHECK(rejects(2, stage(bnd(unresolved))));
    CHECK(rejects(3, stage(bnd(storage + R"({"unresolved":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"storage_texture","storage_format":"rgba8unorm","source":{"unresolved":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"unresolved":false}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"unresolved":"x","user_sgpr":1}})"))));
    // root_descriptor over a table: the offset is read from version 2 on (and then validated)
    const std::string rd = R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"root_descriptor":true,"table_byte_offset":)";
    CHECK(accepts(1, stage(bnd(rd + R"(-4}})"))));
    CHECK(accepts(2, stage(bnd(rd + R"(64}})"))));
    CHECK(rejects(2, stage(bnd(rd + R"(-4}})"))));
    // user_sgpr sources must pick exactly one mode
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"root_constants":true,"root_descriptor":true}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"uniform","source":{"table_byte_offset":8}})"))));
    // heap / inline sampler / CBV-indexed / lane-indexed sources
    CHECK(accepts(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"sampler_heap":{"base_user_sgpr":8,"stride":16,"index":{"user_sgpr":9,"shift":4}}}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"sampler_heap":{"base_user_sgpr":8,"stride":0,"index":{"user_sgpr":9,"shift":4}}}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"sampler_heap":{"base_user_sgpr":8,"stride":16,"index":{"user_sgpr":9,"shift":32}}}})"))));
    CHECK(accepts(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"resource_heap":true}})"))));
    CHECK(accepts(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"inline_sampler":{"sdwords":[1,2,3,4294967295]}}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"inline_sampler":{"sdwords":[1,2,3]}}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"sampler","source":{"inline_sampler":{"sdwords":[1,2,3,4294967296]}}})"))));
    const std::string cbv = R"({"cbv":{"user_sgpr":9,"root_descriptor":true},"byte_offset":8,"shift":5,"bit_offset":2,"mask":65535,"stride":32})";
    CHECK(accepts(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":)" + cbv + "}}"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"root_descriptor":true},"byte_offset":6,"shift":5}}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9},"byte_offset":4,"shift":5}}})"))));
    CHECK(accepts(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"lane_indexed_resource_heap":{"max_count":16,"shift":5,"window_base":)" + cbv + "}}}")))) ;
    CHECK(rejects(3, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","source":{"lane_indexed_resource_heap":{"max_count":257,"shift":5}}})"))));
    // RT arena: runtime-owned (group 3, binding 16..21), left out of the layout
    const std::string arena = R"({"group":3,"binding":17,"kind":"storage","source":{"rt_arena":true}})";
    CHECK(accepts(3, stage(bnd(arena))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":22,"kind":"storage","source":{"rt_arena":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":2,"binding":17,"kind":"storage","source":{"rt_arena":true}})"))));
    CHECK(rejects(3, stage(R"("rt_arena":"yes","bindings":[])")));
    CHECK(accepts(3, stage(R"("rt_arena":true,"bindings":[])")));
    {
        ReflectionRegistry r;
        CHECK(r.load(sidecar(3, stage(bnd(arena + "," + storage + R"({"user_sgpr":4,"table_byte_offset":0}})")))).empty());
        const StageRecord* s = r.by_hash(1);
        CHECK(s && s->group_layouts.size() == 1 && s->group_layouts[0].size() == 1);  // the arena binding is not in the layout
    }
    // ro_pack (group 3 binding 5, read_only_storage) / st_spill (group 3 binding 6, storage): runtime-owned buffers
    // that stay in the layout. One such binding used to reject the whole merged-pack sidecar.
    const std::string ro_pack = R"({"group":3,"binding":5,"kind":"read_only_storage","source":{"ro_pack":true}})";
    const std::string st_spill = R"({"group":3,"binding":6,"kind":"storage","source":{"st_spill":true}})";
    CHECK(accepts(3, stage(R"("ro_pack":{"group":3,"binding":5,"entries":[]},)" + bnd(ro_pack + "," + st_spill))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":4,"kind":"read_only_storage","source":{"ro_pack":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":5,"kind":"storage","source":{"ro_pack":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":5,"kind":"read_only_storage","source":{"ro_pack":false}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":5,"kind":"read_only_storage","source":{"ro_pack":true,"user_sgpr":1}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":6,"kind":"read_only_storage","source":{"st_spill":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":2,"binding":6,"kind":"storage","source":{"st_spill":true}})"))));
    CHECK(rejects(3, stage(bnd(R"({"group":3,"binding":6,"kind":"storage","source":{"st_spill":true,"ro_pack":true}})"))));
    {
        ReflectionRegistry r;
        CHECK(r.load(sidecar(3, stage(bnd(ro_pack + "," + st_spill)))).empty());
        const StageRecord* s = r.by_hash(1);
        CHECK(s && s->layout_complete && s->group_layouts.size() == 4 && s->group_layouts[3].size() == 2);
        CHECK(s && s->group_layouts[3][0].binding == 5 && s->group_layouts[3][0].buffer_type == 2);
        CHECK(s && s->group_layouts[3][1].binding == 6 && s->group_layouts[3][1].buffer_type == 1);
    }
    // texture details
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","view_dimension":"cube-sphere","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","sample_type":"half","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"texture","multisampled":true,"view_dimension":"2d-array","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"storage_texture","view_dimension":"cube","source":{"static_sampler":0}})"))));
    CHECK(rejects(1, stage(bnd(R"({"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":-1,"source":{"static_sampler":0}})"))));
    // mesh_output
    CHECK(accepts(3, stage(R"("mesh_output":{"max_vertices":64,"max_primitives":126,"vertex_words":20},"bindings":[])")));
    CHECK(rejects(3, stage(R"("mesh_output":{"max_vertices":64,"max_primitives":126,"vertex_words":18},"bindings":[])")));
    CHECK(rejects(3, stage(R"("mesh_output":{"max_vertices":0,"max_primitives":1,"vertex_words":4},"bindings":[])")));
    // vertex inputs
    CHECK(rejects(1, stage(R"("vertex_inputs":[{"location":-1}],"bindings":[])")));
    CHECK(rejects(1, stage(R"("vertex_inputs":{},"bindings":[])")));
    CHECK(rejects(1, stage(R"("vertex_input_mode":"","bindings":[])")));
    CHECK(accepts(1, stage(R"("vertex_input_mode":"attributes","bindings":[])")));
    // a failed document registers nothing, an earlier one stays
    ReflectionRegistry keep;
    CHECK(keep.load(sidecar(1, stage(bnd(storage + R"({"static_sampler":0}})")))).empty());
    CHECK(!keep.load(sidecar(1, R"("0x2":{"stage":"compute","bindings":[]},"0x3":{"stage":"nope","bindings":[]})")).empty());
    CHECK(keep.shader_count() == 1 && keep.by_hash(1) && !keep.by_hash(2));
    CHECK(keep.stats().load_errors == 1);
}

void test_sidecar_kind_aliases_and_storage_formats() {
    ReflectionRegistry r;
    const std::string stg = R"("0x5":{"stage":"fragment","bindings":[
      {"group":0,"binding":0,"kind":"READ-ONLY-STORAGE","source":{"static_sampler":0}},
      {"group":0,"binding":1,"kind":"texture_2d","source":{"static_sampler":0}},
      {"group":0,"binding":2,"kind":"comparison-sampler","source":{"static_sampler":0}},
      {"group":0,"binding":3,"kind":"storage_texture","storage_format":"rgba16float","view_dimension":"2D_ARRAY","source":{"static_sampler":0}},
      {"group":0,"binding":4,"kind":"storage_texture","storage_format":7,"source":{"static_sampler":0}},
      {"group":0,"binding":5,"kind":"storage_texture","source":{"static_sampler":0}}]})";
    CHECK(r.load(sidecar(1, stg)).empty());
    const StageRecord* s = r.by_hash(5);
    CHECK(s);
    // a storage texture without a string format yields no layout entry (layout_complete = false)
    CHECK(!s->layout_complete && s->group_layouts.size() == 1 && s->group_layouts[0].size() == 4);
    const auto& g = s->group_layouts[0];
    CHECK(g[0].kind == K::Buffer && g[0].buffer_type == 2);
    CHECK(g[1].kind == K::Texture && g[1].view_dim == 2 && g[1].sample_type == 0);
    CHECK(g[2].kind == K::Sampler && g[2].sampler_type == 2);
    CHECK(g[3].kind == K::StorageTexture && g[3].binding == 3 && g[3].storage_format == "rgba16float" && g[3].view_dim == 3 && g[3].access == 0);
}

void test_layout_merge() {
    ReflectionRegistry reg;
    CHECK(reg.load(sidecar(3, std::string(kVs) + "," + kFs)).empty());
    const StageRecord* vs = reg.by_hash(0xa1);
    const StageRecord* fs = reg.by_hash(0xa2);
    LayoutBuildResult r = build_bind_group_layout_descriptors({vs, fs});
    CHECK(r.ok && r.groups.size() == 2 && r.groups[0].empty());
    const auto& g1 = r.groups[1];
    CHECK(g1.size() == 4);
    CHECK(g1[0].binding == 0 && g1[0].visibility == kVisVertex);
    CHECK(g1[1].binding == 1 && g1[1].visibility == kVisFragment && g1[1].min_binding_size == 0);
    // the texture both stages use: float wins over unfilterable-float, visibilities are OR-ed
    CHECK(g1[2].binding == 3 && g1[2].sample_type == 0 && g1[2].visibility == (kVisVertex | kVisFragment));
    CHECK(g1[3].binding == 4 && g1[3].kind == K::Sampler && g1[3].visibility == (kVisVertex | kVisFragment));
    // order of the stages does not change the result
    LayoutBuildResult r2 = build_bind_group_layout_descriptors({fs, vs});
    CHECK(r2.ok && r2.groups[1].size() == 4 && r2.groups[1][2].sample_type == 0);
    // nothing reflected -> no groups (but a valid, empty layout)
    ReflectionRegistry empty;
    CHECK(empty.load(sidecar(1, R"("0x9":{"stage":"compute","bindings":[]})")).empty());
    LayoutBuildResult e = build_bind_group_layout_descriptors({empty.by_hash(9)});
    CHECK(e.ok && e.groups.empty());

    // conflicts: a different buffer type / sampler type / view dimension / kind
    auto conflict = [](const std::string& a, const std::string& b) {
        ReflectionRegistry g;
        const std::string doc = sidecar(1, R"("0x1":{"stage":"vertex","bindings":[)" + a + R"(]},"0x2":{"stage":"fragment","bindings":[)" + b + "]}");
        if (!g.load(doc).empty()) return false;
        LayoutBuildResult x = build_bind_group_layout_descriptors({g.by_hash(1), g.by_hash(2)});
        return !x.ok && x.conflict;
    };
    const std::string src = R"("source":{"static_sampler":0}})";
    CHECK(conflict(R"({"group":0,"binding":0,"kind":"uniform",)" + src, R"({"group":0,"binding":0,"kind":"storage",)" + src));
    CHECK(conflict(R"({"group":0,"binding":0,"kind":"sampler",)" + src, R"({"group":0,"binding":0,"kind":"comparison_sampler",)" + src));
    CHECK(conflict(R"({"group":0,"binding":0,"kind":"texture","view_dimension":"2d",)" + src, R"({"group":0,"binding":0,"kind":"texture","view_dimension":"3d",)" + src));
    CHECK(conflict(R"({"group":0,"binding":0,"kind":"texture","sample_type":"depth",)" + src, R"({"group":0,"binding":0,"kind":"texture","sample_type":"float",)" + src));
    CHECK(conflict(R"({"group":0,"binding":0,"kind":"uniform",)" + src, R"({"group":0,"binding":0,"kind":"sampler",)" + src));
    // buffers merge to the larger min binding size
    {
        ReflectionRegistry g;
        CHECK(g.load(sidecar(1, R"("0x1":{"stage":"vertex","bindings":[{"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":16,)" + src +
                                    R"(]},"0x2":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":64,)" + src + "]}")).empty());
        LayoutBuildResult x = build_bind_group_layout_descriptors({g.by_hash(1), g.by_hash(2)});
        CHECK(x.ok && x.groups[0][0].min_binding_size == 64);
    }
    // WebGPU's baseline: bind group index 4 is rejected (only with entries in it)
    ReflectionRegistry hi;
    CHECK(hi.load(sidecar(1, R"("0x1":{"stage":"compute","bindings":[{"group":4,"binding":0,"kind":"sampler",)" + src + "]}")).empty());
    LayoutBuildResult h = build_bind_group_layout_descriptors({hi.by_hash(1)});
    CHECK(!h.ok && !h.conflict);
}

void test_vertex_layout() {
    ReflectionRegistry reg;
    CHECK(reg.load(sidecar(3, std::string(kVs) + "," + kFs)).empty());
    const StageRecord* vs = reg.by_hash(0xa1);
    std::vector<VertexBufferLayoutDesc> vb;
    std::string err;
    CHECK(build_vertex_buffer_layouts(*vs, 12, &vb, &err));
    CHECK(vb.size() == 1 && vb[0].array_stride == 12 && vb[0].attributes.size() == 2);
    CHECK(vb[0].attributes[0].location == 0 && vb[0].attributes[0].offset == 0 && vb[0].attributes[0].format == 29);  // float32x2
    CHECK(vb[0].attributes[1].location == 2 && vb[0].attributes[1].offset == 8 && vb[0].attributes[1].format == 9);   // unorm8x4
    // a larger stride is taken as is; a stride below the attribute extent is rejected
    CHECK(build_vertex_buffer_layouts(*vs, 32, &vb, &err) && vb[0].array_stride == 32);
    CHECK(!build_vertex_buffer_layouts(*vs, 8, &vb, &err) && !err.empty());
    // no vertex inputs: nothing to build
    CHECK(build_vertex_buffer_layouts(*reg.by_hash(0xa2), 12, &vb, &err) && vb.empty());
    // inputs without a format cannot be laid out
    ReflectionRegistry nf;
    CHECK(nf.load(sidecar(1, R"("0x1":{"stage":"vertex","vertex_inputs":[{"location":0}],"bindings":[]})")).empty());
    CHECK(!build_vertex_buffer_layouts(*nf.by_hash(1), 16, &vb, &err));
    ReflectionRegistry bf;
    CHECK(bf.load(sidecar(1, R"("0x1":{"stage":"vertex","vertex_inputs":[{"location":0,"fetch_format":"float32x9"}],"bindings":[]})")).empty());
    CHECK(!build_vertex_buffer_layouts(*bf.by_hash(1), 16, &vb, &err));
    // `format` wins over `fetch_format`; duplicate locations are rejected
    ReflectionRegistry fm;
    CHECK(fm.load(sidecar(1, R"("0x1":{"stage":"vertex","vertex_inputs":[{"location":1,"format":"uint32","fetch_format":"float32x4"},{"location":1,"format":"uint32"}],"bindings":[]})")).empty());
    CHECK(fm.by_hash(1)->vertex_inputs[0].format == "uint32");
    CHECK(!build_vertex_buffer_layouts(*fm.by_hash(1), 16, &vb, &err));
    // running offsets follow location order across mixed sizes
    ReflectionRegistry mx;
    CHECK(mx.load(sidecar(1, R"("0x1":{"stage":"vertex","vertex_inputs":[
        {"location":3,"fetch_format":"float32x3"},{"location":1,"fetch_format":"uint16x2"},{"location":2,"fetch_format":"float16x4"}],"bindings":[]})")).empty());
    CHECK(build_vertex_buffer_layouts(*mx.by_hash(1), 24, &vb, &err));
    CHECK(vb[0].attributes.size() == 3 && vb[0].attributes[0].location == 1 && vb[0].attributes[0].offset == 0 &&
          vb[0].attributes[1].location == 2 && vb[0].attributes[1].offset == 4 && vb[0].attributes[2].location == 3 && vb[0].attributes[2].offset == 12);
}

const char* kManifest = R"({
  "schema_version": 1,
  "register_convention": {"source": "dxc-spirv", "shifts": {"b": 0, "t": 0}},
  "bind_group_layouts": {
    "0x00000000000000aa": {"entries": [
      {"binding": 1, "visibility": 4, "buffer": {"type": "storage", "hasDynamicOffset": true, "minBindingSize": 16}},
      {"binding": 0, "visibility": 5, "texture": {"sampleType": "depth", "viewDimension": "cube"}}]},
    "0x00000000000000ab": {"entries": []}
  },
  "pipeline_layouts": {"0x00000000000000bb": {"bindGroupLayouts": ["0xaa", "0xab"]}},
  "shaders": {
    "0x00000000000000c1": {"stage": "vertex", "entry_point": "vs_main", "name": "fade",
      "pipeline_layout": "0xbb", "bind_group_layouts": ["0xaa", "0xab"],
      "vertex_inputs": [{"location": 1, "type": "vec2<f32>", "format": "float32x2"}, {"location": 0, "type": "vec4<f32>", "format": "float32x4"}],
      "bindings": [{"group": 0, "binding": 1, "resource": "buffer", "source": {"user_sgpr": 8, "table_byte_offset": 0}}]},
    "0x00000000000000c2": {"stage": "fragment", "entry_point": "fs_main", "bind_group_layouts": ["0xaa"],
      "fragment_outputs": [{"location": 0, "type": "vec4<f32>"}],
      "requires_lowering": [{"kind": "x", "group": null, "binding": null, "detail": "d"}],
      "limit_violations": [{"limit": "maxSamplers", "stage": "fragment", "count": 17, "max": 16}]},
    "0x00000000000000c3": {"stage": "compute", "entry_point": "cs_main", "workgroup_size": [8, 8, 1], "layout_complete": false}
  },
  "pipelines": {"x": {"stages": {"vertex": "0xc1", "fragment": "0xc2"}, "pipeline_layout": "0xbb", "bind_group_layouts": ["0xaa"]}}
})";

void test_manifest() {
    ReflectionRegistry reg;
    CHECK(reg.load(kManifest).empty());
    CHECK(reg.shader_count() == 3 && reg.bind_group_layout_count() == 2 && reg.pipeline_layout_count() == 1);
    const StageRecord* vs = reg.by_hash(0xc1);
    CHECK(vs && vs->entry_point == "vs_main" && vs->name == "fade" && vs->from_sidecar == false);
    // manifest shaders are indexed by entry point, "<stage>:<entry>" and name
    CHECK(reg.lookup_name("vertex:vs_main") == vs);
    CHECK(reg.lookup_name("fade") == vs);
    CHECK(reg.lookup_name("vs_main") == vs);
    CHECK(reg.lookup_name("fragment:fs_main") == reg.by_hash(0xc2));
    CHECK(reg.lookup_name("compute:cs_main") == reg.by_hash(0xc3));
    CHECK(reg.lookup_name("vertex:nope") == nullptr);
    CHECK(vs->vertex_inputs.size() == 2 && vs->vertex_inputs[0].location == 0 && vs->vertex_inputs[0].format == "float32x4");
    CHECK(!reg.by_hash(0xc3)->layout_complete);
    // layouts: entries sorted by binding, visibility kept, per group in the order the shader lists them
    CHECK(vs->group_layouts.size() == 2 && vs->group_layouts[0].size() == 2 && vs->group_layouts[1].empty());
    const auto& g0 = vs->group_layouts[0];
    CHECK(g0[0].binding == 0 && g0[0].kind == K::Texture && g0[0].sample_type == 2 && g0[0].view_dim == 4 && g0[0].visibility == 5);
    CHECK(g0[1].binding == 1 && g0[1].kind == K::Buffer && g0[1].buffer_type == 1 && g0[1].has_dynamic_offset && g0[1].min_binding_size == 16);
    // the layout tables for ManifestReference layouts
    const auto* t = reg.manifest_bind_group_layout(0xaa);
    CHECK(t && t->size() == 2 && (*t)[0].binding == 0);
    CHECK(reg.manifest_bind_group_layout(0xab) && reg.manifest_bind_group_layout(0xab)->empty());
    CHECK(reg.manifest_bind_group_layout(0xac) == nullptr);
    const auto* pl = reg.manifest_pipeline_layout(0xbb);
    CHECK(pl && pl->size() == 2 && (*pl)[0] == "0x00000000000000aa" && (*pl)[1] == "0x00000000000000ab");
    CHECK(reg.manifest_pipeline_layout(0xaa) == nullptr);
    // vs + fs merge (visibility 1|2 on the shared buffer would conflict: the fragment one is a texture-free group)
    LayoutBuildResult m = build_bind_group_layout_descriptors({vs, reg.by_hash(0xc2)});
    CHECK(m.ok && m.groups.size() == 1 && m.groups[0].size() == 2);
    // the sidecar a later document brings replaces nothing of the manifest's other shaders
    CHECK(reg.load(sidecar(1, R"("0xc1":{"stage":"vertex","entry_point":"alt","bindings":[]})")).empty());
    CHECK(reg.shader_count() == 3 && reg.by_hash(0xc1)->entry_point == "alt" && reg.by_hash(0xc1)->from_sidecar);
    CHECK(reg.lookup_name("vertex:vs_main") != nullptr);  // the old name index is not purged (as in the loader)
    CHECK(reg.stats().manifests_loaded == 2 && reg.stats().sidecars_loaded == 1);
}

void test_manifest_validation() {
    auto rejects = [](const std::string& doc) {
        ReflectionRegistry r;
        return !r.load(doc).empty() && r.shader_count() == 0 && r.bind_group_layout_count() == 0;
    };
    CHECK(rejects("[]"));
    CHECK(rejects(R"({"shaders":{}})"));                       // schema_version missing
    CHECK(rejects(R"({"schema_version":2,"shaders":{}})"));
    CHECK(rejects(R"({"schema_version":1})"));                  // shaders missing
    CHECK(rejects(R"({"schema_version":1,"shaders":[]})"));
    ReflectionRegistry ok;
    CHECK(ok.load(R"({"schema_version":1,"shaders":{}})").empty());
    const std::string bgl = R"("bind_group_layouts":{"0xaa":{"entries":[)";
    auto doc = [&](const std::string& entries, const std::string& rest = "") {
        return R"({"schema_version":1,)" + bgl + entries + R"(]}},)" + rest + R"("shaders":{}})";
    };
    CHECK(!rejects(doc(R"({"binding":0,"visibility":1,"buffer":{}})")));  // accepted: type defaults to uniform
    CHECK(rejects(doc(R"({"binding":0,"visibility":1})")));                       // no resource member
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"buffer":{},"sampler":{}})")));  // two members
    CHECK(rejects(doc(R"({"binding":0,"visibility":8,"buffer":{}})")));          // visibility outside 1..7
    CHECK(rejects(doc(R"({"binding":0,"visibility":0,"buffer":{}})")));
    CHECK(rejects(doc(R"({"binding":0,"buffer":{}})")));                         // visibility required without a fallback
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"buffer":{"type":"weird"}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"buffer":{"hasDynamicOffset":1}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"buffer":{"minBindingSize":-4}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"texture":{"multisampled":true,"viewDimension":"3d"}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"storageTexture":{"format":""}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"storageTexture":{"format":"r32float","viewDimension":"cube"}})")));
    CHECK(rejects(doc(R"({"binding":0,"visibility":1,"sampler":{}},{"binding":0,"visibility":1,"sampler":{}})")));  // duplicate binding
    CHECK(!rejects(doc(R"({"binding":0,"visibility":2,"externalTexture":{}})")));
    CHECK(!rejects(doc(R"({"binding":0,"visibility":2,"storage_texture":{"format":"r32float","view_dimension":"3d","access":"read-write"}})")));
    // references must resolve
    CHECK(rejects(doc("", R"("pipeline_layouts":{"0xbb":{"bindGroupLayouts":["0xcc"]}},)")));
    CHECK(rejects(doc("", R"("pipeline_layouts":{"0xbb":{"bindGroupLayouts":["0xaa"]},"0x00000000000000BB":{"bindGroupLayouts":[]}},)")));
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"vertex","entry_point":"v","bind_group_layouts":["0x5"]}}})"));
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"vertex","entry_point":""}}})"));
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"pixel","entry_point":"v"}}})"));  // "pixel" is sidecar-only
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"compute","entry_point":"c","workgroup_size":[1,0,1]}}})"));
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"compute","entry_point":"c","bindings":[{"group":0,"binding":0,"resource":"foo"}]}}})"));
    CHECK(rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"compute","entry_point":"c","pipeline_layout":"0x9"}},"pipeline_layouts":{}})"));
    CHECK(!rejects(R"({"schema_version":1,"shaders":{"0x1":{"stage":"compute","entry_point":"c","pipeline_layout":"0x9"}}})"));  // no table: not checked
    CHECK(rejects(R"({"schema_version":1,"shaders":{},"pipelines":{"p":{"stages":{"vertex":"0x1"}}}})"));  // unknown shader
    // more than 64 bind group layouts in a shader is over the reflection limit
    std::string many = R"({"schema_version":1,"bind_group_layouts":{"0xaa":{"entries":[]}},"shaders":{"0x1":{"stage":"compute","entry_point":"c","bind_group_layouts":[)";
    for (int i = 0; i < 65; ++i) many += std::string(i ? "," : "") + "\"0xaa\"";
    many += "]}}}";
    CHECK(rejects(many));
    // layouts beyond group 3 are fine while they hold no entries
    ReflectionRegistry six;
    CHECK(six.load(R"({"schema_version":1,"bind_group_layouts":{"0xaa":{"entries":[{"binding":0,"visibility":4,"sampler":{}}]},"0xab":{"entries":[]}},
        "shaders":{"0x1":{"stage":"compute","entry_point":"c","bind_group_layouts":["0xaa","0xab","0xab","0xab","0xab","0xab"]}}})").empty());
    LayoutBuildResult r = build_bind_group_layout_descriptors({six.by_hash(1)});
    CHECK(r.ok && r.groups.size() == 1);
    ReflectionRegistry seven;
    CHECK(seven.load(R"({"schema_version":1,"bind_group_layouts":{"0xaa":{"entries":[{"binding":0,"visibility":4,"sampler":{}}]},"0xab":{"entries":[]}},
        "shaders":{"0x1":{"stage":"compute","entry_point":"c","bind_group_layouts":["0xab","0xab","0xab","0xab","0xaa"]}}})").empty());
    CHECK(!build_bind_group_layout_descriptors({seven.by_hash(1)}).ok);
}

// WGPK v2 pack (24-byte entries, 64-bit offsets) next to its sidecar: the entry table resolves the
// shader text and the sidecar record is keyed by the same hash.
void write_pack(const std::string& path, uint32_t version, const std::vector<std::pair<uint64_t, std::string>>& shaders) {
    const size_t entry_bytes = version == 2 ? 24 : 20;
    std::vector<uint8_t> out(16 + shaders.size() * entry_bytes, 0);
    std::memcpy(out.data(), "WGPK", 4);
    const uint32_t count = static_cast<uint32_t>(shaders.size());
    std::memcpy(out.data() + 4, &version, 4);
    std::memcpy(out.data() + 8, &count, 4);
    uint64_t offset = out.size();
    std::vector<uint8_t> blob;
    for (size_t i = 0; i < shaders.size(); ++i) {
        uint8_t* e = out.data() + 16 + i * entry_bytes;
        const uint64_t hash = shaders[i].first;
        const uint32_t length = static_cast<uint32_t>(shaders[i].second.size());
        std::memcpy(e, &hash, 8);
        e[8] = 2;  // fragment
        if (version == 2) {
            std::memcpy(e + 12, &length, 4);
            std::memcpy(e + 16, &offset, 8);
        } else {
            const uint32_t o32 = static_cast<uint32_t>(offset);
            std::memcpy(e + 12, &o32, 4);
            std::memcpy(e + 16, &length, 4);
        }
        blob.insert(blob.end(), shaders[i].second.begin(), shaders[i].second.end());
        offset += length;
    }
    out.insert(out.end(), blob.begin(), blob.end());
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f) {
        std::fwrite(out.data(), 1, out.size(), f);
        std::fclose(f);
    }
}

void test_pack_and_sidecar_hashes() {
    for (uint32_t version : {1u, 2u}) {
        const std::string path = pg6_test::scratch_path("test_native_exec_reflection_v" + std::to_string(version) + ".wgsl.pack");
        const uint64_t hash = 0x1122334455667788ull;
        const std::string wgsl = "@fragment fn frag_entry() -> @location(0) vec4f { return vec4f(1.0); }";
        write_pack(path, version, {{hash, wgsl}});
        {
            WgslPack pack;
            std::string err;
            CHECK(pack.load(path, &err));
            CHECK(pack.has(hash) && pack.get(hash) && *pack.get(hash) == wgsl);
        }  // closed before the file is removed

        // the sidecar sits at `<pack>.reflect.json` and is keyed by the pack hash (any hex spelling)
        ReflectionRegistry reg;
        CHECK(reg.load(sidecar(3, R"("0X1122334455667788":{"stage":"fragment","entry_point":"frag_entry","bindings":[]})")).empty());
        const StageRecord* s = reg.lookup_hash(hash);
        CHECK(s && s->entry_point == "frag_entry" && s->hash_hex == format_hash(hash));
        // the worker keys inline shaders by the FNV-1a 64 of their text
        CHECK(fnv1a64("") == 0xcbf29ce484222325ull);
        CHECK(fnv1a64("a") == 0xaf63dc4c8601ec8cull);
        std::remove(path.c_str());
    }
    CHECK(format_hash(0xabc) == "0x0000000000000abc");
    CHECK(parse_hash_string(" 0xABC ") && *parse_hash_string(" 0xABC ") == 0xabc);
    CHECK(!parse_hash_string("") && !parse_hash_string("0x") && !parse_hash_string("12345678901234567") && !parse_hash_string("0xg"));
}

void test_interstage_parsing_and_merge() {
    // 1. Parse vs_outputs / ps_inputs directly from a full .reflect.json sidecar.
    {
        ReflectionRegistry reg;
        const std::string doc = sidecar(
            3,
            R"("0x5fe7a88d9cb680b3":{"stage":"vertex","entry_point":"vs_main","bindings":[)"
            R"({"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":16,"source":{"user_sgpr":8,"table_byte_offset":0}}],)"
            R"("vertex_inputs":[{"location":0,"vb_slot":0,"byte_offset":0,"components":4,"component_type":"f32","fetch_format":"float32x4"}],)"
            R"("vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":2,"location":1}]},)"
            R"("0x56214b8d3b10a108":{"stage":"fragment","entry_point":"fs_main","bindings":[)"
            R"({"group":0,"binding":0,"kind":"texture","view_dimension":"2d","sample_type":"float","source":{"user_sgpr":8,"table_byte_offset":0}}],)"
            R"("ps_inputs":[{"semantic_reg":1,"location":0,"mask":0},{"semantic_reg":2,"location":0,"mask":3}]})");
        CHECK(reg.load(doc).empty());
        const StageRecord* vs = reg.by_hash(0x5fe7a88d9cb680b3ull);
        const StageRecord* ps = reg.by_hash(0x56214b8d3b10a108ull);
        CHECK(vs && ps);
        CHECK(vs->vs_outputs.size() == 2);
        CHECK(vs->vs_outputs[0].semantic_reg == 1 && vs->vs_outputs[0].location == 0);
        CHECK(vs->vs_outputs[1].semantic_reg == 2 && vs->vs_outputs[1].location == 1);
        CHECK(ps->ps_inputs.size() == 2);
        CHECK(ps->ps_inputs[0].semantic_reg == 1 && ps->ps_inputs[0].location == 0 && ps->ps_inputs[0].has_mask && ps->ps_inputs[0].mask == 0);
        CHECK(ps->ps_inputs[1].semantic_reg == 2 && ps->ps_inputs[1].location == 0 && ps->ps_inputs[1].has_mask && ps->ps_inputs[1].mask == 3);
    }

    // 2. Merge compact .interstage.json onto existing reflected shaders without losing bindings/vertex_inputs,
    //    AND insert brand-new interstage-only hashes cleanly.
    {
        ReflectionRegistry reg;
        CHECK(reg.load(sidecar(3, std::string(kVs) + "," + kFs)).empty());
        const std::string interstage = sidecar(
            3,
            R"("0xa1":{"stage":"vertex","bindings":[],"vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":2,"location":1}]},)"
            R"("0xa2":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":2,"location":0,"mask":3}]},)"
            R"("0xbeef":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":5,"location":2}]})");
        CHECK(reg.load(interstage).empty());
        CHECK(reg.shader_count() == 3);
        const StageRecord* vs = reg.by_hash(0xa1);
        const StageRecord* ps = reg.by_hash(0xa2);
        const StageRecord* fresh = reg.by_hash(0xbeef);
        CHECK(vs && ps && fresh);
        // Existing bindings, entry_point and vertex_inputs stay intact!
        CHECK(vs->entry_point == "vtx" && vs->vertex_inputs.size() == 2 && vs->group_layouts.size() == 2 && vs->group_layouts[1].size() == 3);
        CHECK(ps->group_layouts.size() == 2 && ps->group_layouts[1].size() == 3);
        // Merged vs_outputs / ps_inputs are attached!
        CHECK(vs->vs_outputs.size() == 2 && vs->vs_outputs[1].semantic_reg == 2 && vs->vs_outputs[1].location == 1);
        CHECK(ps->ps_inputs.size() == 1 && ps->ps_inputs[0].semantic_reg == 2 && ps->ps_inputs[0].location == 0);
        // Absent hash was inserted with ps_inputs (and optional mask omitted -> has_mask == false).
        CHECK(fresh->ps_inputs.size() == 1 && fresh->ps_inputs[0].semantic_reg == 5 && fresh->ps_inputs[0].location == 2 && !fresh->ps_inputs[0].has_mask);
    }

    // 3. Reverse load order (.interstage.json first, then .reflect.json without vs_outputs/ps_inputs):
    //    interstage metadata is preserved on the full record.
    {
        ReflectionRegistry reg;
        const std::string interstage = sidecar(
            3,
            R"("0xa1":{"stage":"vertex","bindings":[],"vs_outputs":[{"semantic_reg":2,"location":1}]})");
        CHECK(reg.load(interstage).empty());
        CHECK(reg.load(sidecar(3, std::string(kVs))).empty());
        const StageRecord* vs = reg.by_hash(0xa1);
        CHECK(vs && vs->entry_point == "vtx" && vs->vertex_inputs.size() == 2 && vs->vs_outputs.size() == 1);
        CHECK(vs->vs_outputs[0].semantic_reg == 2 && vs->vs_outputs[0].location == 1);
    }

    // 4. Validation rejects invalid vs_outputs / ps_inputs.
    auto rejects = [](const std::string& stages) {
        ReflectionRegistry r;
        return !r.load(sidecar(3, stages)).empty() && r.shader_count() == 0;
    };
    CHECK(rejects(R"("0x1":{"stage":"fragment","bindings":[],"vs_outputs":[{"semantic_reg":1,"location":0}]})"));
    CHECK(rejects(R"("0x1":{"stage":"vertex","bindings":[],"ps_inputs":[{"semantic_reg":1,"location":0}]})"));
    CHECK(rejects(R"("0x1":{"stage":"compute","bindings":[],"vs_outputs":[{"semantic_reg":1,"location":0}]})"));
    CHECK(rejects(R"("0x1":{"stage":"vertex","bindings":[],"vs_outputs":[{"semantic_reg":256,"location":0}]})"));
    CHECK(rejects(R"("0x1":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":1,"location":0,"mask":16}]})"));
    CHECK(rejects(R"("0x1":{"stage":"fragment","bindings":[],"ps_inputs":{}})"));
}

void test_compute_interstage_location_remaps() {
    // Exact Brightness Calibration PIPE 55065 case:
    // VS: COLOR0 reg 1 @ loc 0, TEXCOORD0 reg 2 @ loc 1
    // PS: unused COLOR0 reg 1 @ loc 0 (mask=0), active TEXCOORD0 reg 2 @ loc 0 (mask=3)
    {
        StageRecord vs, ps;
        vs.vs_outputs = {{1, 0}, {2, 1}};
        ps.ps_inputs = {{1, 0, 0, true}, {2, 0, 3, true}};
        const auto remaps = compute_interstage_location_remaps(vs, ps);
        CHECK(remaps.size() == 1);
        CHECK(remaps[0].ps_location == 0 && remaps[0].vs_location == 1 && remaps[0].semantic_reg == 2);
    }

    // Simultaneous swap 0 <-> 1, sorted ascending by ps_location.
    {
        StageRecord vs, ps;
        vs.vs_outputs = {{1, 1}, {2, 0}};
        ps.ps_inputs = {{2, 1, 15, true}, {1, 0, 15, true}};
        const auto remaps = compute_interstage_location_remaps(vs, ps);
        CHECK(remaps.size() == 2);
        CHECK(remaps[0].ps_location == 0 && remaps[0].vs_location == 1 && remaps[0].semantic_reg == 1);
        CHECK(remaps[1].ps_location == 1 && remaps[1].vs_location == 0 && remaps[1].semantic_reg == 2);
    }

    // Identity mappings, missing semantic_reg, and mask==0 unused inputs are skipped.
    {
        StageRecord vs, ps;
        vs.vs_outputs = {{1, 0}, {2, 1}, {3, 2}};
        ps.ps_inputs = {
            {1, 0, 15, true},   // identity 0->0
            {99, 1, 15, true},  // missing semantic_reg
            {3, 0, 0, true},    // unused mask=0
        };
        const auto remaps = compute_interstage_location_remaps(vs, ps);
        CHECK(remaps.empty());
    }
}

void test_remap_wgsl_fragment_input_locations() {
    // 1. Direct parameter input @location(0) -> @location(1) while return -> @location(0) stays untouched.
    {
        const std::string wgsl =
            "@fragment\n"
            "fn fs_main(@location(0) uv: vec4<f32>) -> @location(0) vec4<f32> {\n"
            "  return uv;\n"
            "}\n";
        const auto patched = remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{0, 1, 2}});
        CHECK(patched.has_value());
        CHECK(patched->find("fn fs_main(@location(1) uv: vec4<f32>)") != std::string::npos);
        CHECK(patched->find("-> @location(0) vec4<f32>") != std::string::npos);
    }

    // 2. Struct input `struct FsIn` remapped while return struct `struct FsOut` stays untouched.
    {
        const std::string wgsl =
            "struct FsIn {\n"
            "  @builtin(position) pos: vec4<f32>,\n"
            "  @location(0) uv: vec4<f32>,\n"
            "};\n"
            "struct FsOut {\n"
            "  @location(0) color: vec4<f32>,\n"
            "};\n"
            "@fragment fn fs_main(in: FsIn) -> FsOut {\n"
            "  var o: FsOut;\n"
            "  o.color = in.uv;\n"
            "  return o;\n"
            "}\n";
        const auto patched = remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{0, 1, 2}});
        CHECK(patched.has_value());
        const size_t in_pos = patched->find("struct FsIn");
        const size_t out_pos = patched->find("struct FsOut");
        CHECK(in_pos != std::string::npos && out_pos != std::string::npos);
        const std::string in_part = patched->substr(in_pos, out_pos - in_pos);
        const std::string out_part = patched->substr(out_pos);
        CHECK(in_part.find("@location(1) uv: vec4<f32>") != std::string::npos);
        CHECK(out_part.find("@location(0) color: vec4<f32>") != std::string::npos);
    }

    // 3. Simultaneous swap 0 <-> 1 (with @interpolate preserved) never collides.
    {
        const std::string wgsl =
            "@fragment fn fs_main(@location(0) a: vec4<f32>, @interpolate(flat) @location(1u) b: vec4<u32>) -> @location(0) vec4<f32> {\n"
            "  return a;\n"
            "}\n";
        const auto patched = remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{0, 1, 1}, {1, 0, 2}});
        CHECK(patched.has_value());
        CHECK(patched->find("@location(1) a: vec4<f32>, @interpolate(flat) @location(0) b: vec4<u32>") != std::string::npos);
        CHECK(patched->find("-> @location(0) vec4<f32>") != std::string::npos);
    }

    // 4. Line comments and nested block comments containing @location(0) are ignored and preserved verbatim.
    {
        const std::string wgsl =
            "// @fragment fn fs_main(@location(0) fake: vec4<f32>) -> @location(0) vec4<f32> {}\n"
            "/* outer /* @location(0) nested */ @location(0) */\n"
            "@fragment\n"
            "fn fs_main(/* @location(0) ignored */ @location(0) uv: vec4<f32>) -> @location(0) vec4<f32> {\n"
            "  return uv;\n"
            "}\n";
        const auto patched = remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{0, 1, 2}});
        CHECK(patched.has_value());
        CHECK(patched->find("// @fragment fn fs_main(@location(0) fake: vec4<f32>)") != std::string::npos);
        CHECK(patched->find("/* outer /* @location(0) nested */ @location(0) */") != std::string::npos);
        CHECK(patched->find("/* @location(0) ignored */ @location(1) uv: vec4<f32>") != std::string::npos);
        CHECK(patched->find("-> @location(0) vec4<f32>") != std::string::npos);
    }

    // 5. No-op cases return nullopt.
    {
        const std::string wgsl = "@fragment fn fs_main(@location(0) uv: vec4<f32>) -> @location(0) vec4<f32> { return uv; }\n";
        CHECK(!remap_wgsl_fragment_input_locations(wgsl, "fs_main", {}).has_value());
        CHECK(!remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{0, 0, 1}}).has_value());
        CHECK(!remap_wgsl_fragment_input_locations(wgsl, "fs_main", {{3, 4, 1}}).has_value());
        CHECK(!remap_wgsl_fragment_input_locations(wgsl, "other_ep", {{0, 1, 2}}).has_value());
    }
}

void test_cbv_index_offset_validation() {
    auto make_cbv_source = [](const char* heap_key, const std::string& extra) {
        return std::string(R"({")") + heap_key +
               R"(":{"cbv":{"user_sgpr":9,"root_descriptor":true},"byte_offset":8,"shift":5)" + extra + "}}";
    };
    auto make_lane_source = [](const char* heap_key, const std::string& extra) {
        return std::string(R"({")") + heap_key +
               R"(":{"max_count":16,"shift":5,"window_base":{"cbv":{"user_sgpr":9,"root_descriptor":true},"byte_offset":8)" +
               extra + "}}}";
    };
    auto make_stage_doc = [](const char* kind, const std::string& src_json) {
        return sidecar(3, std::string(R"("0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":")") +
                              kind + R"(","source":)" + src_json + "}]}");
    };
    auto accepts_source = [&](const char* kind, const std::string& src_json) {
        ReflectionRegistry r;
        if (!r.load(make_stage_doc(kind, src_json)).empty() || r.shader_count() != 1) return false;
        Json j;
        parse_json(src_json, &j);
        try {
            (void)parse_binding_source(j, "src", 3, kind);
        } catch (const ReflectError&) {
            return false;
        }
        return true;
    };
    auto rejects_source = [&](const char* kind, const std::string& src_json, const std::string& expected_path) {
        ReflectionRegistry r;
        const std::string err = r.load(make_stage_doc(kind, src_json));
        if (err.empty() || r.shader_count() != 0) return false;
        if (err.find(expected_path) == std::string::npos) return false;
        Json j;
        parse_json(src_json, &j);
        try {
            (void)parse_binding_source(j, "src", 3, kind);
            return false;
        } catch (const ReflectError& e) {
            return std::string(e.what()).find("src." + expected_path + ":") != std::string::npos;
        }
    };

    // Valid: index_offset with stride=1 (byte-offset masked down to dword), stride=4, stride=336,
    // max u32 values, null, and omitted across all 4 heap kinds.
    const std::string valid_extras[] = {
        "",
        R"(,"index_offset":null)",
        R"(,"index_offset":{"user_sgpr":10,"stride":1})",
        R"(,"index_offset":{"user_sgpr":10,"stride":336})",
        R"(,"index_offset":{"user_sgpr":0,"stride":4})",
        R"(,"index_offset":{"user_sgpr":4294967295,"stride":4294967292})",
    };
    for (const std::string& extra : valid_extras) {
        CHECK(accepts_source("texture", make_cbv_source("cbv_indexed_resource_heap", extra)));
        CHECK(accepts_source("sampler", make_cbv_source("cbv_indexed_sampler_heap", extra)));
        CHECK(accepts_source("texture", make_lane_source("lane_indexed_resource_heap", extra)));
        CHECK(accepts_source("sampler", make_lane_source("lane_indexed_sampler_heap", extra)));
    }

    // Invalid: non-object index_offset.
    const char* bad_io_values[] = {"true", "false", "42", R"("bad")", "[]"};
    for (const char* v : bad_io_values) {
        const std::string extra = std::string(R"(,"index_offset":)") + v;
        CHECK(rejects_source("texture", make_cbv_source("cbv_indexed_resource_heap", extra),
                             "cbv_indexed_resource_heap.index_offset"));
        CHECK(rejects_source("sampler", make_cbv_source("cbv_indexed_sampler_heap", extra),
                             "cbv_indexed_sampler_heap.index_offset"));
        CHECK(rejects_source("texture", make_lane_source("lane_indexed_resource_heap", extra),
                             "lane_indexed_resource_heap.window_base.index_offset"));
        CHECK(rejects_source("sampler", make_lane_source("lane_indexed_sampler_heap", extra),
                             "lane_indexed_sampler_heap.window_base.index_offset"));
    }

    // Invalid: missing, negative, float, out-of-range, or non-numeric user_sgpr.
    const char* bad_user_sgpr_objs[] = {
        R"({"stride":336})",
        R"({"user_sgpr":-1,"stride":336})",
        R"({"user_sgpr":1.5,"stride":336})",
        R"({"user_sgpr":4294967296,"stride":336})",
        R"({"user_sgpr":"10","stride":336})",
        R"({"user_sgpr":null,"stride":336})",
        R"({"user_sgpr":true,"stride":336})",
    };
    for (const char* obj : bad_user_sgpr_objs) {
        const std::string extra = std::string(R"(,"index_offset":)") + obj;
        CHECK(rejects_source("texture", make_cbv_source("cbv_indexed_resource_heap", extra),
                             "cbv_indexed_resource_heap.index_offset.user_sgpr"));
        CHECK(rejects_source("sampler", make_cbv_source("cbv_indexed_sampler_heap", extra),
                             "cbv_indexed_sampler_heap.index_offset.user_sgpr"));
        CHECK(rejects_source("texture", make_lane_source("lane_indexed_resource_heap", extra),
                             "lane_indexed_resource_heap.window_base.index_offset.user_sgpr"));
        CHECK(rejects_source("sampler", make_lane_source("lane_indexed_sampler_heap", extra),
                             "lane_indexed_sampler_heap.window_base.index_offset.user_sgpr"));
    }

    // Invalid: missing, zero, non-1 unaligned, negative, float, out-of-range, or non-numeric stride.
    const char* bad_stride_objs[] = {
        R"({"user_sgpr":10})",
        R"({"user_sgpr":10,"stride":0})",
        R"({"user_sgpr":10,"stride":2})",
        R"({"user_sgpr":10,"stride":3})",
        R"({"user_sgpr":10,"stride":5})",
        R"({"user_sgpr":10,"stride":6})",
        R"({"user_sgpr":10,"stride":7})",
        R"({"user_sgpr":10,"stride":338})",
        R"({"user_sgpr":10,"stride":-4})",
        R"({"user_sgpr":10,"stride":4.5})",
        R"({"user_sgpr":10,"stride":4294967296})",
        R"({"user_sgpr":10,"stride":"336"})",
        R"({"user_sgpr":10,"stride":null})",
        R"({"user_sgpr":10,"stride":true})",
    };
    for (const char* obj : bad_stride_objs) {
        const std::string extra = std::string(R"(,"index_offset":)") + obj;
        CHECK(rejects_source("texture", make_cbv_source("cbv_indexed_resource_heap", extra),
                             "cbv_indexed_resource_heap.index_offset.stride"));
        CHECK(rejects_source("sampler", make_cbv_source("cbv_indexed_sampler_heap", extra),
                             "cbv_indexed_sampler_heap.index_offset.stride"));
        CHECK(rejects_source("texture", make_lane_source("lane_indexed_resource_heap", extra),
                             "lane_indexed_resource_heap.window_base.index_offset.stride"));
        CHECK(rejects_source("sampler", make_lane_source("lane_indexed_sampler_heap", extra),
                             "lane_indexed_sampler_heap.window_base.index_offset.stride"));
    }
}

bool layout_entry_equal(const LayoutEntryDesc& a, const LayoutEntryDesc& b) {
    return a.binding == b.binding && a.visibility == b.visibility && a.kind == b.kind &&
           a.buffer_type == b.buffer_type && a.has_dynamic_offset == b.has_dynamic_offset &&
           a.min_binding_size == b.min_binding_size && a.sampler_type == b.sampler_type &&
           a.sample_type == b.sample_type && a.view_dim == b.view_dim &&
           a.multisampled == b.multisampled && a.access == b.access &&
           a.storage_format == b.storage_format;
}

bool stage_record_equal(const StageRecord& a, const StageRecord& b) {
    if (a.hash != b.hash || a.hash_hex != b.hash_hex || a.stage != b.stage || a.visibility != b.visibility ||
        a.entry_point != b.entry_point || a.name != b.name || a.layout_complete != b.layout_complete ||
        a.has_explicit_entry_point != b.has_explicit_entry_point || a.from_sidecar != b.from_sidecar) {
        return false;
    }
    if (a.group_layouts.size() != b.group_layouts.size()) return false;
    for (size_t g = 0; g < a.group_layouts.size(); ++g) {
        if (a.group_layouts[g].size() != b.group_layouts[g].size()) return false;
        for (size_t i = 0; i < a.group_layouts[g].size(); ++i) {
            if (!layout_entry_equal(a.group_layouts[g][i], b.group_layouts[g][i])) return false;
        }
    }
    if (a.vertex_inputs.size() != b.vertex_inputs.size()) return false;
    for (size_t i = 0; i < a.vertex_inputs.size(); ++i) {
        if (a.vertex_inputs[i].location != b.vertex_inputs[i].location ||
            a.vertex_inputs[i].format != b.vertex_inputs[i].format) {
            return false;
        }
    }
    if (a.vs_outputs.size() != b.vs_outputs.size()) return false;
    for (size_t i = 0; i < a.vs_outputs.size(); ++i) {
        if (a.vs_outputs[i].semantic_reg != b.vs_outputs[i].semantic_reg ||
            a.vs_outputs[i].location != b.vs_outputs[i].location) {
            return false;
        }
    }
    if (a.ps_inputs.size() != b.ps_inputs.size()) return false;
    for (size_t i = 0; i < a.ps_inputs.size(); ++i) {
        if (a.ps_inputs[i].semantic_reg != b.ps_inputs[i].semantic_reg ||
            a.ps_inputs[i].location != b.ps_inputs[i].location ||
            a.ps_inputs[i].mask != b.ps_inputs[i].mask ||
            a.ps_inputs[i].has_mask != b.ps_inputs[i].has_mask) {
            return false;
        }
    }
    return true;
}

void test_streaming_sidecar_parser() {
    // Rich multi-stage v3 sidecar exercising index_offset, vertex_inputs, vs_outputs, ps_inputs,
    // unresolved, rt_arena, mesh_output, storage_texture (both string & integer format), and names.
    const std::string stages_body =
        R"("0x0000000000001001":{)"
        R"("stage":"vertex","entry_point":"vs_world","name":"world_vs","rt_arena":true,)"
        R"("mesh_output":{"max_vertices":64,"max_primitives":126,"vertex_words":12},)"
        R"("vertex_input_mode":"attributes",)"
        R"("vertex_inputs":[)"
        R"({"location":3,"vb_slot":1,"byte_offset":16,"components":4,"component_type":"f32","fetch_format":"float32x4"},)"
        R"({"location":0,"vb_slot":0,"byte_offset":0,"components":2,"component_type":"f32","format":"float32x2","fetch_format":"unorm8x4"}],)"
        R"("vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":4,"location":2}],)"
        R"("bindings":[)"
        R"({"group":0,"binding":2,"kind":"texture","view_dimension":"2d_array","sample_type":"unfilterable_float",)"
        R"("source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":8,"root_descriptor":true},"byte_offset":16,"shift":5,"index_offset":{"user_sgpr":10,"stride":336}}}},)"
        R"({"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":256,"source":{"user_sgpr":6,"root_descriptor":true,"table_byte_offset":32}},)"
        R"({"group":2,"binding":1,"kind":"sampler","source":{"inline_sampler":{"sdwords":[10,20,30,40]}}}]})"
        ","
        R"("0x1002":{)"
        R"("stage":"pixel","name":"world_ps",)"
        R"("ps_inputs":[{"semantic_reg":1,"location":0,"mask":15},{"semantic_reg":4,"location":1}],)"
        R"("bindings":[)"
        R"({"group":0,"binding":0,"kind":"texture","view_dimension":"2d","sample_type":"float","source":{"unresolved":"bindless_tex"}},)"
        R"({"group":0,"binding":1,"kind":"sampler","source":{"lane_indexed_sampler_heap":{"max_count":8,"shift":4,"window_base":{"cbv":{"user_sgpr":9,"table_byte_offset":64},"byte_offset":4,"index_offset":{"user_sgpr":11,"stride":16}}}}},)"
        R"({"group":1,"binding":0,"kind":"storage_texture","storage_format":"rgba16float","view_dimension":"2d","source":{"user_sgpr":8,"table_byte_offset":0}},)"
        R"({"group":1,"binding":1,"kind":"storage_texture","storage_format":7,"source":{"user_sgpr":8,"table_byte_offset":32}}]})"
        ","
        R"("0x0000000000001003":{)"
        R"("stage":"compute","entry_point":"cs_cull",)"
        R"("bindings":[)"
        R"({"group":3,"binding":18,"kind":"storage","source":{"rt_arena":true}},)"
        R"({"group":0,"binding":0,"kind":"read-only-storage","min_binding_size_bytes":64,"source":{"resource_heap":true,"user_sgpr":4}},)"
        R"({"group":0,"binding":1,"kind":"sampler","source":{"sampler_heap":{"base_user_sgpr":8,"stride":16,"index":{"user_sgpr":9,"shift":4}}}}]})";

    // 1. Streaming path (`ReflectionRegistry::load`) matches DOM (`parse_stage_reflection_sidecar`)
    //    field-for-field across all key-order variations and extra top-level metadata.
    const std::string doc_variants[] = {
        // Standard order: schema, version, stages
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)" + stages_body + "}}",
        // version before schema before stages
        R"({"version":3,"schema":"playgta6-stage-reflection","stages":{)" + stages_body + "}}",
        // stages BEFORE version and schema
        R"({"stages":{)" + stages_body + R"(},"version":3,"schema":"playgta6-stage-reflection"})",
        // stages between schema and version
        R"({"schema":"playgta6-stage-reflection","stages":{)" + stages_body + R"(},"version":3})",
        // Extra metadata keys (arrays, nested objects, numbers, escapes) and trailing whitespace
        R"(  {"generator":{"tool":"test","counts":[1,2,3],"flag":true,"note":"a\nb"},"version":3,"stages":{)" +
            stages_body + R"(},"schema":"playgta6-stage-reflection","extra":null}  )" "\r\n\t ",
    };

    for (const std::string& doc : doc_variants) {
        Json dom_root;
        parse_json(doc, &dom_root);
        const auto dom_stages = parse_stage_reflection_sidecar(dom_root);
        CHECK(dom_stages.size() == 3);

        ReflectionRegistry reg;
        CHECK(reg.load(doc).empty());
        CHECK(reg.shader_count() == dom_stages.size());
        CHECK(reg.stats().manifests_loaded == 1 && reg.stats().sidecars_loaded == 1 && reg.stats().load_errors == 0);
        for (const auto& expected : dom_stages) {
            const StageRecord* actual = reg.by_hash(expected->hash);
            CHECK(actual != nullptr);
            if (actual) {
                CHECK(stage_record_equal(*actual, *expected));
            }
        }
        CHECK(reg.by_name("world_vs") == reg.by_hash(0x1001));
        CHECK(reg.by_name("world_ps") == reg.by_hash(0x1002));
        CHECK(reg.by_hash(0x1002) && !reg.by_hash(0x1002)->layout_complete);
    }

    // 2. Trailing garbage is rejected in both standard and stages-first key orders.
    {
        const std::string base_std =
            R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[]}}})";
        const std::string base_rev =
            R"({"stages":{"0x1":{"stage":"compute","bindings":[]}},"version":3,"schema":"playgta6-stage-reflection"})";
        for (const std::string& bad_doc : {base_std + " x", base_std + " 123", base_std + ",", base_rev + " trailing"}) {
            ReflectionRegistry r;
            CHECK(!r.load(bad_doc).empty());
            CHECK(r.shader_count() == 0);
            CHECK(r.stats().load_errors == 1 && r.stats().sidecars_loaded == 0);
        }
    }

    // 3. Duplicate top-level keys follow JSON.parse (last value wins) identically to DOM.
    {
        // Duplicate `version` after `stages` downgrades v3 -> v2, which must reject `unresolved`.
        const std::string downgrade_doc =
            R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[)"
            R"({"group":0,"binding":0,"kind":"texture","source":{"unresolved":"bindless"}}]}},"version":2})";
        ReflectionRegistry r;
        CHECK(!r.load(downgrade_doc).empty());
        CHECK(r.shader_count() == 0);

        // Duplicate `schema` after `stages` changes schema away from sidecar -> rejected.
        const std::string bad_schema_doc =
            R"({"schema":"playgta6-stage-reflection","version":3,"stages":{"0x1":{"stage":"compute","bindings":[]}},"schema":"other"})";
        ReflectionRegistry r2;
        CHECK(!r2.load(bad_schema_doc).empty());
        CHECK(r2.shader_count() == 0);

        // Duplicate `stages` replaces the earlier `stages` object (even if earlier had a bad stage).
        const std::string dup_stages_doc =
            R"({"schema":"playgta6-stage-reflection","version":3,)"
            R"("stages":{"0x1":{"stage":"invalid","bindings":[]}},)"
            R"("stages":{"0x2":{"stage":"compute","bindings":[]}}})";
        ReflectionRegistry r3;
        CHECK(r3.load(dup_stages_doc).empty());
        CHECK(r3.shader_count() == 1 && !r3.by_hash(0x1) && r3.by_hash(0x2));

        // Exact duplicate key inside `stages`: last value wins (matches DOM JSON.parse).
        const std::string dup_exact_stage =
            R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)"
            R"("0x1":{"stage":"vertex","entry_point":"first","bindings":[]},)"
            R"("0x1":{"stage":"fragment","entry_point":"second","bindings":[]}}})";
        Json dom_root;
        parse_json(dup_exact_stage, &dom_root);
        const auto dom_stages = parse_stage_reflection_sidecar(dom_root);
        ReflectionRegistry r4;
        CHECK(r4.load(dup_exact_stage).empty());
        CHECK(r4.shader_count() == 1 && dom_stages.size() == 1);
        CHECK(r4.by_hash(0x1) && stage_record_equal(*r4.by_hash(0x1), *dom_stages[0]));

        // Non-object `stages` rejected regardless of key order.
        ReflectionRegistry r5;
        CHECK(!r5.load(R"({"schema":"playgta6-stage-reflection","version":3,"stages":[]})").empty());
        CHECK(!r5.load(R"({"stages":[],"version":3,"schema":"playgta6-stage-reflection"})").empty());
        CHECK(r5.shader_count() == 0);
    }

    // 4. Atomic rollback on error: stage 0 valid, stage 1 invalid -> registers 0 stages.
    {
        const std::string valid_stage0 =
            R"("0xaaa1":{"stage":"vertex","entry_point":"vs_ok","name":"ok_vs","bindings":[)"
            R"({"group":0,"binding":0,"kind":"uniform","source":{"user_sgpr":8,"table_byte_offset":0}}]})";
        const std::string bad_stage1_cases[] = {
            // Invalid stage name
            R"("0xaaa2":{"stage":"hull","bindings":[]})",
            // Invalid index_offset stride (unaligned)
            R"("0xaaa2":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":"texture","source":)"
            R"({"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":9,"root_descriptor":true},"byte_offset":8,"shift":5,"index_offset":{"user_sgpr":10,"stride":6}}}}]})",
            // Duplicate hash with different spelling
            R"("0x000000000000AAA1":{"stage":"vertex","bindings":[]})",
            // Malformed JSON inside stage 1
            R"("0xaaa2":{"stage":"compute","bindings":[)",
        };
        for (const std::string& bad_stage1 : bad_stage1_cases) {
            const std::string doc_std = sidecar(3, valid_stage0 + "," + bad_stage1);
            const std::string doc_rev =
                R"({"stages":{)" + valid_stage0 + "," + bad_stage1 + R"(},"version":3,"schema":"playgta6-stage-reflection"})";
            for (const std::string& doc : {doc_std, doc_rev}) {
                ReflectionRegistry fresh;
                CHECK(!fresh.load(doc).empty());
                CHECK(fresh.shader_count() == 0);
                CHECK(fresh.by_hash(0xaaa1) == nullptr);
                CHECK(fresh.by_name("ok_vs") == nullptr);
                CHECK(fresh.stats().load_errors == 1 && fresh.stats().sidecars_loaded == 0);

                // Pre-populated registry retains prior entries and adds nothing from the failed load.
                ReflectionRegistry existing;
                CHECK(existing.load(sidecar(3, R"("0x9999":{"stage":"compute","bindings":[]})")).empty());
                CHECK(!existing.load(doc).empty());
                CHECK(existing.shader_count() == 1);
                CHECK(existing.by_hash(0x9999) != nullptr && existing.by_hash(0xaaa1) == nullptr);
                CHECK(existing.stats().sidecars_loaded == 1 && existing.stats().load_errors == 1);
            }
        }
    }

    // 5. Layout manifest (`schema_version: 1`) routes through `parse_reflection_manifest` unchanged,
    //    even when `schema_version` appears after `shaders` or alongside `schema: playgta6-stage-reflection`.
    {
        ReflectionRegistry r1;
        CHECK(r1.load(kManifest).empty());
        CHECK(r1.shader_count() == 3 && r1.bind_group_layout_count() == 2 && r1.pipeline_layout_count() == 1);
        CHECK(r1.stats().manifests_loaded == 1 && r1.stats().sidecars_loaded == 0);

        const std::string late_sv_manifest =
            R"({"schema":"playgta6-stage-reflection","version":3,)"
            R"("stages":{"0x1":{"stage":"bad_ignored_because_manifest","bindings":[]}},)"
            R"("shaders":{"0x42":{"stage":"compute","entry_point":"cs_m"}},)"
            R"("schema_version":1})";
        ReflectionRegistry r2;
        CHECK(r2.load(late_sv_manifest).empty());
        CHECK(r2.shader_count() == 1 && r2.by_hash(0x42) != nullptr && !r2.by_hash(0x42)->from_sidecar);
        CHECK(r2.stats().manifests_loaded == 1 && r2.stats().sidecars_loaded == 0);
    }
}

bool write_text_file(const std::string& path, const std::string& content) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = content.empty() ? 0 : std::fwrite(content.data(), 1, content.size(), f);
    std::fclose(f);
    return n == content.size();
}

void test_compact_layout_entry_and_storage_format() {
    static_assert(sizeof(LayoutEntryDesc) == 24, "LayoutEntryDesc must stay 24 bytes");

    LayoutEntryDesc e;
    CHECK(e.storage_format.empty());
    CHECK(e.storage_format == "");
    CHECK(e.storage_format.size() == 0);
    CHECK(std::strcmp(e.storage_format.c_str(), "") == 0);

    // Built-in WebGPU format interning and `const std::string&` implicit conversion (as used by
    // `native_executor.cpp`'s `format_code_by_name(le.storage_format)`).
    e.storage_format = "rgba16float";
    CHECK(!e.storage_format.empty());
    CHECK(e.storage_format == "rgba16float");
    CHECK(std::string("rgba16float") == e.storage_format);
    CHECK(e.storage_format == std::string_view("rgba16float"));
    CHECK(e.storage_format != "rgba8unorm");
    auto accept_const_string_ref = [](const std::string& s) { return s == "rgba16float"; };
    CHECK(accept_const_string_ref(e.storage_format));

    // Custom / non-builtin format name interning (preserves exact spelling).
    LayoutEntryDesc c1, c2;
    c1.storage_format = "rgba16float_custom_test_format_long";
    c2.storage_format = std::string("rgba16float_custom_test_format_long");
    CHECK(c1.storage_format == c2.storage_format);
    CHECK(c1.storage_format == "rgba16float_custom_test_format_long");
    CHECK(c1.storage_format != e.storage_format);

    // In-memory `load(...)` stores sidecar stages in the compact flat arena without eagerly
    // materializing `StageRecord`s until queried.
    ReflectionRegistry reg;
    CHECK(reg.load(sidecar(3, std::string(kVs) + "," + kFs)).empty());
    CHECK(reg.shader_count() == 2);
    CHECK(reg.compact_stage_count() == 2);
    CHECK(reg.materialized_stage_count() == 0);

    const StageRecord* vs1 = reg.by_hash(0xa1);
    CHECK(vs1 != nullptr);
    CHECK(reg.materialized_stage_count() == 1);
    const StageRecord* vs2 = reg.by_hash(0xa1);
    CHECK(vs2 == vs1);  // pointer stability across repeated lookups
    CHECK(reg.by_hash(0xa2) != nullptr);
    CHECK(reg.materialized_stage_count() == 2);
}

void test_lazy_file_sidecar_indexing() {
    const std::string stages_body =
        R"("0x0000000000001001":{)"
        R"("stage":"vertex","entry_point":"vs_world","name":"world_vs","rt_arena":true,)"
        R"("mesh_output":{"max_vertices":64,"max_primitives":126,"vertex_words":12},)"
        R"("vertex_input_mode":"attributes",)"
        R"("vertex_inputs":[)"
        R"({"location":3,"vb_slot":1,"byte_offset":16,"components":4,"component_type":"f32","fetch_format":"float32x4"},)"
        R"({"location":0,"vb_slot":0,"byte_offset":0,"components":2,"component_type":"f32","format":"float32x2","fetch_format":"unorm8x4"}],)"
        R"("vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":4,"location":2}],)"
        R"("bindings":[)"
        R"({"group":0,"binding":2,"kind":"texture","view_dimension":"2d_array","sample_type":"unfilterable_float",)"
        R"("source":{"cbv_indexed_resource_heap":{"cbv":{"user_sgpr":8,"root_descriptor":true},"byte_offset":16,"shift":5,"index_offset":{"user_sgpr":10,"stride":336}}}},)"
        R"({"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":256,"source":{"user_sgpr":6,"root_descriptor":true,"table_byte_offset":32}},)"
        R"({"group":2,"binding":1,"kind":"sampler","source":{"inline_sampler":{"sdwords":[10,20,30,40]}}}]})"
        ","
        R"("0x1002":{)"
        R"("stage":"pixel","name":"world_ps",)"
        R"("ps_inputs":[{"semantic_reg":1,"location":0,"mask":15},{"semantic_reg":4,"location":1}],)"
        R"("bindings":[)"
        R"({"group":0,"binding":0,"kind":"texture","view_dimension":"2d","sample_type":"float","source":{"unresolved":"bindless_tex"}},)"
        R"({"group":1,"binding":0,"kind":"storage_texture","storage_format":"rgba16float","view_dimension":"2d","source":{"user_sgpr":8,"table_byte_offset":0}},)"
        R"({"group":1,"binding":1,"kind":"storage_texture","storage_format":7,"source":{"user_sgpr":8,"table_byte_offset":32}}]})"
        ","
        R"("0x0000000000001003":{)"
        R"("stage":"compute","entry_point":"cs_cull",)"
        R"("bindings":[)"
        R"({"group":3,"binding":18,"kind":"storage","source":{"rt_arena":true}},)"
        R"({"group":0,"binding":0,"kind":"read-only-storage","min_binding_size_bytes":64,"source":{"resource_heap":true,"user_sgpr":4}}]})";

    // 1. Lazy indexing matches eager `load(doc)` byte-for-byte across key-order variants,
    //    without eagerly materializing StageRecords.
    const std::string doc_variants[] = {
        R"({"schema":"playgta6-stage-reflection","version":3,"stages":{)" + stages_body + "}}",
        R"({"stages":{)" + stages_body + R"(},"version":3,"schema":"playgta6-stage-reflection"})",
    };
    for (size_t vi = 0; vi < 2; ++vi) {
        const std::string path = pg6_test::scratch_path("test_lazy_sidecar_v" + std::to_string(vi) + ".reflect.json");
        CHECK(write_text_file(path, doc_variants[vi]));
        {
            ReflectionRegistry eager;
            CHECK(eager.load(doc_variants[vi]).empty());

            ReflectionRegistry lazy;
            CHECK(lazy.load_file(path).empty());
            CHECK(lazy.shader_count() == 3);
            CHECK(lazy.lazy_file_stage_count() == 3);
            CHECK(lazy.materialized_stage_count() == 0);
            CHECK(lazy.interstage_stage_count() == 2);
            CHECK(lazy.stats().manifests_loaded == 1 && lazy.stats().sidecars_loaded == 1 && lazy.stats().load_errors == 0);

            // First lookup materializes only that stage and caches it with pointer stability.
            const StageRecord* p1 = lazy.lookup_hash(0x1001);
            CHECK(p1 != nullptr);
            CHECK(lazy.materialized_stage_count() == 1);
            CHECK(lazy.by_hash(0x1001) == p1);
            CHECK(lazy.by_name("world_vs") == p1);
            CHECK(stage_record_equal(*p1, *eager.by_hash(0x1001)));

            // Query remaining stages and confirm exact field-for-field match with eager `load`.
            for (uint64_t h : {uint64_t{0x1002}, uint64_t{0x1003}}) {
                const StageRecord* lr = lazy.lookup_hash(h);
                const StageRecord* er = eager.by_hash(h);
                CHECK(lr != nullptr && er != nullptr);
                if (lr && er) CHECK(stage_record_equal(*lr, *er));
            }
            CHECK(lazy.materialized_stage_count() == 3);
            CHECK(lazy.lookup_hash(0xdeadbeef) == nullptr);
            CHECK(lazy.stats().lookup_hits == 3 && lazy.stats().lookup_misses == 1);
        }
        std::remove(path.c_str());
    }

    // 2. Last-file-wins overwrite semantics (including invalidating previously cached StageRecords,
    //    preserving interstage IO on same-stage overwrite, and clearing it on stage-kind change).
    {
        const std::string p1 = pg6_test::scratch_path("test_lazy_overwrite_1.reflect.json");
        const std::string p2 = pg6_test::scratch_path("test_lazy_overwrite_2.reflect.json");
        const std::string p3 = pg6_test::scratch_path("test_lazy_overwrite_3.reflect.json");
        const std::string doc1 = sidecar(
            3,
            R"("0x2001":{"stage":"vertex","entry_point":"vs_old","vs_outputs":[{"semantic_reg":2,"location":1}],)"
            R"("bindings":[{"group":0,"binding":0,"kind":"uniform","min_binding_size_bytes":16,"source":{"user_sgpr":8,"table_byte_offset":0}}]},)"
            R"("0x2002":{"stage":"compute","entry_point":"cs_keep","bindings":[]})");
        const std::string doc2 = sidecar(
            3,
            R"("0x2001":{"stage":"vertex","entry_point":"vs_new",)"
            R"("bindings":[{"group":0,"binding":1,"kind":"storage","min_binding_size_bytes":64,"source":{"user_sgpr":8,"table_byte_offset":0}}]},)"
            R"("0x2003":{"stage":"fragment","entry_point":"fs_added","bindings":[]})");
        const std::string doc3 = sidecar(
            3,
            R"("0x2001":{"stage":"compute","entry_point":"cs_override","bindings":[]})");
        CHECK(write_text_file(p1, doc1));
        CHECK(write_text_file(p2, doc2));
        CHECK(write_text_file(p3, doc3));
        {
            ReflectionRegistry reg;
            CHECK(reg.load_file(p1).empty());
            CHECK(reg.shader_count() == 2 && reg.interstage_stage_count() == 1);
            const StageRecord* old_r = reg.by_hash(0x2001);
            CHECK(old_r && old_r->entry_point == "vs_old" && old_r->vs_outputs.size() == 1);
            CHECK(reg.materialized_stage_count() == 1);

            // File 2 overwrites 0x2001 (same stage: vertex) and adds 0x2003 without materializing it.
            CHECK(reg.load_file(p2).empty());
            CHECK(reg.shader_count() == 3 && reg.interstage_stage_count() == 1);
            CHECK(reg.materialized_stage_count() == 0);  // 0x2001 cache invalidated!
            const StageRecord* new_r = reg.by_hash(0x2001);
            CHECK(new_r && new_r->entry_point == "vs_new");
            CHECK(new_r->group_layouts.size() == 1 && new_r->group_layouts[0].size() == 1 &&
                  new_r->group_layouts[0][0].binding == 1 && new_r->group_layouts[0][0].min_binding_size == 64);
            // Preserves vs_outputs from file 1 on same-stage overwrite!
            CHECK(new_r->vs_outputs.size() == 1 && new_r->vs_outputs[0].semantic_reg == 2 && new_r->vs_outputs[0].location == 1);
            CHECK(reg.by_hash(0x2002) && reg.by_hash(0x2002)->entry_point == "cs_keep");
            CHECK(reg.by_hash(0x2003) && reg.by_hash(0x2003)->entry_point == "fs_added");

            // File 3 overwrites 0x2001 with a different stage ("compute"): clears vs_outputs.
            CHECK(reg.load_file(p3).empty());
            CHECK(reg.shader_count() == 3 && reg.interstage_stage_count() == 0);
            const StageRecord* cs_r = reg.by_hash(0x2001);
            CHECK(cs_r && cs_r->stage == "compute" && cs_r->entry_point == "cs_override" && cs_r->vs_outputs.empty());
            CHECK(reg.stats().sidecars_loaded == 3 && reg.stats().manifests_loaded == 3);
        }
        std::remove(p1.c_str());
        std::remove(p2.c_str());
        std::remove(p3.c_str());
    }

    // 3. Interstage sidecar merge via `load_file` in both orders (reflect -> interstage AND interstage -> reflect).
    {
        const std::string p_refl = pg6_test::scratch_path("test_lazy_merge.reflect.json");
        const std::string p_inter = pg6_test::scratch_path("test_lazy_merge.interstage.json");
        const std::string refl_doc = sidecar(3, std::string(kVs) + "," + kFs);
        const std::string inter_doc = sidecar(
            3,
            R"("0xa1":{"stage":"vertex","bindings":[],"vs_outputs":[{"semantic_reg":1,"location":0},{"semantic_reg":2,"location":1}]},)"
            R"("0xa2":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":2,"location":0,"mask":3}]},)"
            R"("0xbeef":{"stage":"fragment","bindings":[],"ps_inputs":[{"semantic_reg":5,"location":2}]})");
        CHECK(write_text_file(p_refl, refl_doc));
        CHECK(write_text_file(p_inter, inter_doc));
        {
            ReflectionRegistry eager;
            CHECK(eager.load(refl_doc).empty());
            CHECK(eager.load(inter_doc).empty());

            // Forward order: .reflect.json then .interstage.json
            ReflectionRegistry fwd;
            CHECK(fwd.load_file(p_refl).empty());
            CHECK(fwd.load_file(p_inter).empty());
            CHECK(fwd.shader_count() == 3 && fwd.interstage_stage_count() == 3);
            CHECK(fwd.materialized_stage_count() == 0);
            for (uint64_t h : {uint64_t{0xa1}, uint64_t{0xa2}, uint64_t{0xbeef}}) {
                CHECK(fwd.by_hash(h) && eager.by_hash(h) && stage_record_equal(*fwd.by_hash(h), *eager.by_hash(h)));
            }

            // Reverse order: .interstage.json then .reflect.json
            ReflectionRegistry rev;
            CHECK(rev.load_file(p_inter).empty());
            CHECK(rev.load_file(p_refl).empty());
            CHECK(rev.shader_count() == 3 && rev.interstage_stage_count() == 3);
            CHECK(rev.materialized_stage_count() == 0);
            for (uint64_t h : {uint64_t{0xa1}, uint64_t{0xa2}, uint64_t{0xbeef}}) {
                CHECK(rev.by_hash(h) && eager.by_hash(h) && stage_record_equal(*rev.by_hash(h), *eager.by_hash(h)));
            }
        }
        std::remove(p_refl.c_str());
        std::remove(p_inter.c_str());
    }

    // 4. Layout manifest fallback and error / atomic rollback handling in `load_file`.
    {
        const std::string p_man = pg6_test::scratch_path("test_lazy_manifest.json");
        const std::string p_bad = pg6_test::scratch_path("test_lazy_bad.reflect.json");
        CHECK(write_text_file(p_man, kManifest));
        CHECK(write_text_file(p_bad, sidecar(3, R"("0x1":{"stage":"compute","bindings":[]},"0x0000000000000001":{"stage":"compute","bindings":[]})")));
        {
            ReflectionRegistry reg;
            CHECK(!reg.load_file(pg6_test::scratch_path("nonexistent_reflection_file_12345.json")).empty());
            CHECK(reg.stats().load_errors == 1 && reg.shader_count() == 0);

            CHECK(reg.load_file(p_man).empty());
            CHECK(reg.shader_count() == 3 && reg.bind_group_layout_count() == 2 && reg.pipeline_layout_count() == 1);
            CHECK(reg.stats().manifests_loaded == 1 && reg.stats().sidecars_loaded == 0);
            CHECK(reg.by_name("vertex:vs_main") == reg.by_hash(0xc1));

            // Failed sidecar load preserves prior manifest records atomically.
            CHECK(!reg.load_file(p_bad).empty());
            CHECK(reg.shader_count() == 3 && reg.by_hash(0x1) == nullptr);
            CHECK(reg.stats().load_errors == 2);
        }
        std::remove(p_man.c_str());
        std::remove(p_bad.c_str());
    }

    // 5. Multi-chunk sidecar (> 128 KiB, spanning multiple 64 KiB scanner buffers):
    //    600 stages indexed lazily, only 20 queried -> only 20 materialized, byte-for-byte match with eager.
    {
        std::string stages;
        stages.reserve(200000);
        constexpr uint64_t kCount = 600;
        for (uint64_t i = 0; i < kCount; ++i) {
            if (i) stages += ",";
            const uint64_t h = 0x100000ull + i;
            const char* stg = (i % 3 == 0) ? "vertex" : (i % 3 == 1) ? "fragment" : "compute";
            stages += "\"" + format_hash(h) + "\":{\"stage\":\"" + stg + "\",\"bindings\":["
                      "{\"group\":0,\"binding\":0,\"kind\":\"uniform\",\"min_binding_size_bytes\":" +
                      std::to_string(64 + (i % 16) * 16) +
                      ",\"source\":{\"user_sgpr\":8,\"table_byte_offset\":0}},"
                      "{\"group\":0,\"binding\":1,\"kind\":\"texture\",\"view_dimension\":\"2d\",\"sample_type\":\"float\","
                      "\"source\":{\"user_sgpr\":8,\"table_byte_offset\":32}},"
                      "{\"group\":1,\"binding\":0,\"kind\":\"storage_texture\",\"storage_format\":\"rgba16float\",\"view_dimension\":\"2d\","
                      "\"source\":{\"user_sgpr\":9,\"table_byte_offset\":0}}]}";
        }
        const std::string doc = sidecar(3, stages);
        CHECK(doc.size() > 131072);  // spans multiple 64 KiB scanner chunks
        const std::string path = pg6_test::scratch_path("test_lazy_multichunk.reflect.json");
        CHECK(write_text_file(path, doc));
        {
            ReflectionRegistry eager;
            CHECK(eager.load(doc).empty());
            ReflectionRegistry lazy;
            CHECK(lazy.load_file(path).empty());
            CHECK(lazy.shader_count() == kCount);
            CHECK(lazy.lazy_file_stage_count() == kCount);
            CHECK(lazy.materialized_stage_count() == 0);

            for (uint64_t i = 0; i < kCount; i += 30) {
                const uint64_t h = 0x100000ull + i;
                const StageRecord* lr = lazy.by_hash(h);
                const StageRecord* er = eager.by_hash(h);
                CHECK(lr != nullptr && er != nullptr);
                if (lr && er) CHECK(stage_record_equal(*lr, *er));
            }
            CHECK(lazy.materialized_stage_count() == 20);
        }
        std::remove(path.c_str());
    }
}

void test_cbv2_index_offset_validation() {
    auto make_cbv_source = [](const char* heap_key, const std::string& extra) {
        return std::string(R"({")") + heap_key +
               R"(":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":304,"shift":5,"stride":32)" + extra +
               "}}";
    };
    auto make_lane_source = [](const char* heap_key, const std::string& extra) {
        return std::string(R"({")") + heap_key +
               R"(":{"max_count":8,"shift":5,"window_base":{"cbv":{"user_sgpr":9,"table_byte_offset":0},"byte_offset":64)" +
               extra + "}}}";
    };
    auto make_stage_doc = [](const char* kind, const std::string& src_json) {
        return sidecar(3, std::string(R"("0x1":{"stage":"fragment","bindings":[{"group":0,"binding":0,"kind":")") +
                              kind + R"(","source":)" + src_json + "}]}");
    };
    auto accepts = [&](const char* kind, const std::string& src_json) {
        ReflectionRegistry r;
        if (!r.load(make_stage_doc(kind, src_json)).empty() || r.shader_count() != 1) return false;
        Json j;
        parse_json(src_json, &j);
        try {
            (void)parse_binding_source(j, "src", 3, kind);
        } catch (const ReflectError&) {
            return false;
        }
        return true;
    };
    auto rejects = [&](const char* kind, const std::string& src_json, const std::string& expected_substr) {
        ReflectionRegistry r;
        const std::string err = r.load(make_stage_doc(kind, src_json));
        if (err.empty() || r.shader_count() != 0) return false;
        if (err.find(expected_substr) == std::string::npos) return false;
        Json j;
        parse_json(src_json, &j);
        try {
            (void)parse_binding_source(j, "src", 3, kind);
            return false;
        } catch (const ReflectError& e) {
            return std::string(e.what()).find(expected_substr) != std::string::npos;
        }
    };

    const std::string valid_extras[] = {
        R"(,"cbv_index_offset":null)",
        R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"bit_offset":0,"mask":4294967295,"stride":304,"index_offset":{"user_sgpr":14,"stride":1}})",
        R"(,"cbv_index_offset":{"cbv":{"user_sgpr":10,"root_descriptor":true},"byte_offset":0,"stride":1})",
        R"(,"cbv_index_offset":{"cbv":{"user_sgpr":12,"root_constants":true},"byte_offset":4,"bit_offset":8,"mask":255,"stride":24})",
    };
    for (const std::string& extra : valid_extras) {
        CHECK(accepts("texture", make_cbv_source("cbv_indexed_resource_heap", extra)));
        CHECK(accepts("sampler", make_cbv_source("cbv_indexed_sampler_heap", extra)));
        CHECK(accepts("texture", make_lane_source("lane_indexed_resource_heap", extra)));
        CHECK(accepts("sampler", make_lane_source("lane_indexed_sampler_heap", extra)));
    }

    // Mutual exclusion between index_offset and cbv_index_offset.
    const std::string both =
        R"(,"index_offset":{"user_sgpr":14,"stride":4},"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":304})";
    CHECK(rejects("texture", make_cbv_source("cbv_indexed_resource_heap", both), "mutually exclusive"));
    CHECK(rejects("texture", make_lane_source("lane_indexed_resource_heap", both), "mutually exclusive"));

    // Strictly max depth 1: reject nested cbv_index_offset.
    const std::string nested =
        R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":304,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":128},"byte_offset":0,"stride":4}})";
    CHECK(rejects("texture", make_cbv_source("cbv_indexed_resource_heap", nested), "cannot be nested"));
    CHECK(rejects("sampler", make_lane_source("lane_indexed_sampler_heap", nested), "cannot be nested"));

    // Invalid outer strides, byte_offset, bit_offset, mask, and outer index_offset.
    const std::pair<const char*, const char*> bad_cases[] = {
        {R"(,"cbv_index_offset":42)", "cbv_index_offset must be an object"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":0})", "cbv_index_offset.stride"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":2})", "cbv_index_offset.stride"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":306})", "cbv_index_offset.stride"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":122,"stride":304})", "byte_offset"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"bit_offset":32,"stride":304})", "bit_offset"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"mask":0,"stride":304})", "mask"},
        {R"(,"cbv_index_offset":{"cbv":{"user_sgpr":9,"table_byte_offset":96},"byte_offset":120,"stride":304,"index_offset":{"user_sgpr":14,"stride":3}})", "index_offset.stride"},
    };
    for (const auto& [extra, expect] : bad_cases) {
        CHECK(rejects("texture", make_cbv_source("cbv_indexed_resource_heap", extra), expect));
        CHECK(rejects("texture", make_lane_source("lane_indexed_resource_heap", extra), expect));
    }
}

void test_concurrent_lazy_lookups() {
    constexpr uint64_t kCount = 200;
    std::string stages;
    stages.reserve(80000);
    for (uint64_t i = 0; i < kCount; ++i) {
        if (i) stages += ",";
        const uint64_t h = 0x500000ull + i;
        stages += "\"" + format_hash(h) + "\":{\"stage\":\"compute\",\"entry_point\":\"cs_" + std::to_string(i) +
                  "\",\"bindings\":[{\"group\":0,\"binding\":0,\"kind\":\"uniform\",\"min_binding_size_bytes\":" +
                  std::to_string(16 * (i + 1)) + ",\"source\":{\"user_sgpr\":8,\"table_byte_offset\":0}}]}";
    }
    const std::string doc = sidecar(3, stages);
    const std::string path = pg6_test::scratch_path("test_lazy_concurrent.reflect.json");
    CHECK(write_text_file(path, doc));
    {
        ReflectionRegistry lazy;
        CHECK(lazy.load_file(path).empty());
        CHECK(lazy.materialized_stage_count() == 0);

        ReflectionRegistry compact;
        CHECK(compact.load(doc).empty());
        CHECK(compact.materialized_stage_count() == 0);

        constexpr int kThreads = 8;
        std::vector<std::vector<const StageRecord*>> lazy_ptrs(kThreads, std::vector<const StageRecord*>(kCount, nullptr));
        std::vector<std::vector<const StageRecord*>> compact_ptrs(kThreads, std::vector<const StageRecord*>(kCount, nullptr));
        std::atomic<int> bad_fields{0};

        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t]() {
                for (uint64_t step = 0; step < kCount; ++step) {
                    const uint64_t i = (step * 17 + static_cast<uint64_t>(t) * 13) % kCount;
                    const uint64_t h = 0x500000ull + i;
                    const StageRecord* lr = lazy.lookup_hash(h);
                    const StageRecord* cr = compact.lookup_hash(h);
                    lazy_ptrs[t][i] = lr;
                    compact_ptrs[t][i] = cr;
                    if (!lr || !cr || !stage_record_equal(*lr, *cr) ||
                        lr->group_layouts.size() != 1 || lr->group_layouts[0].size() != 1 ||
                        lr->group_layouts[0][0].min_binding_size != 16 * (i + 1)) {
                        bad_fields.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                if (lazy.lookup_hash(0x99999999ull) != nullptr) bad_fields.fetch_add(1, std::memory_order_relaxed);
                if (compact.lookup_hash(0x99999999ull) != nullptr) bad_fields.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& th : threads) th.join();

        CHECK(bad_fields.load() == 0);
        CHECK(lazy.materialized_stage_count() == kCount);
        CHECK(compact.materialized_stage_count() == kCount);
        CHECK(lazy.stats().lookup_hits == kThreads * kCount);
        CHECK(lazy.stats().lookup_misses == kThreads);
        CHECK(compact.stats().lookup_hits == kThreads * kCount);
        CHECK(compact.stats().lookup_misses == kThreads);
        // Every thread observed the exact same pointer for each hash (pointer stability).
        for (uint64_t i = 0; i < kCount; ++i) {
            for (int t = 1; t < kThreads; ++t) {
                CHECK(lazy_ptrs[t][i] == lazy_ptrs[0][i]);
                CHECK(compact_ptrs[t][i] == compact_ptrs[0][i]);
            }
        }
    }
    std::remove(path.c_str());
}

// An index_chain source (#2419): unresolved for the executor (the bridge evaluates the chain), texture / sampler only.
void test_index_chain_source() {
    const std::string chain =
        R"({"index_chain":{"version":1,"heap":"resource","cbvs":[{"user_sgpr":8,"table_byte_offset":64}],"ops":[["const",16],["cbv",0],["const",5],"shl"]}})";
    for (const char* kind : {"texture", "sampler"}) {
        ReflectionRegistry r;
        CHECK(r.load(sidecar(3, std::string(R"("0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":")") +
                                    kind + R"(","source":)" + chain + "}]}")).empty());
        CHECK(r.shader_count() == 1);
    }
    for (const auto& [version, kind] : {std::pair<int, const char*>{2, "texture"}, {3, "storage"}}) {
        ReflectionRegistry r;
        CHECK(!r.load(sidecar(version, std::string(R"("0x1":{"stage":"compute","bindings":[{"group":0,"binding":0,"kind":")") +
                                           kind + R"(","source":)" + chain + "}]}")).empty());
    }
}

// The dyn_heap view bindings (#2419): runtime-owned group 3 buffers 24 (meta), 25 (arena), 26 (ctx).
void test_dyn_heap_source() {
    const auto stage = [](const std::string& bindings) {
        return sidecar(3, R"("0x1":{"stage":"compute","dyn_heap":{"version":1,"bases":[{"user_sgpr":7}],"words":true,"buffers":true},"bindings":[)" +
                              bindings + "]}");
    };
    const auto b = [](int binding, const char* kind, const char* part) {
        return std::string(R"({"group":3,"binding":)") + std::to_string(binding) + R"(,"kind":")" + kind +
               R"(","source":{"dyn_heap":")" + part + R"("}})";
    };
    {
        ReflectionRegistry r;
        CHECK(r.load(stage(b(24, "read_only_storage", "meta") + "," + b(25, "read_only_storage", "arena") + "," +
                           b(26, "uniform", "ctx")))
                  .empty());
        CHECK(r.shader_count() == 1);
    }
    for (const std::string& bad : {b(25, "read_only_storage", "meta"), b(26, "read_only_storage", "ctx"),
                                   b(24, "read_only_storage", "heap")}) {
        ReflectionRegistry r;
        CHECK(!r.load(stage(bad)).empty());
    }
}

}  // namespace

int main() {
    test_json();
    test_sidecar_stage_records();
    test_sidecar_validation();
    test_sidecar_kind_aliases_and_storage_formats();
    test_layout_merge();
    test_vertex_layout();
    test_manifest();
    test_manifest_validation();
    test_pack_and_sidecar_hashes();
    test_interstage_parsing_and_merge();
    test_compute_interstage_location_remaps();
    test_remap_wgsl_fragment_input_locations();
    test_cbv_index_offset_validation();
    test_cbv2_index_offset_validation();
    test_streaming_sidecar_parser();
    test_compact_layout_entry_and_storage_format();
    test_lazy_file_sidecar_indexing();
    test_concurrent_lazy_lookups();
    test_index_chain_source();
    test_dyn_heap_source();
    if (g_failures) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_native_exec_reflection: ok\n");
    return 0;
}
