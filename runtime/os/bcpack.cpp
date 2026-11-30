#include "os/bcpack.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace playgta6::os::bcpack {

namespace {

constexpr uint32_t kModels = 128;
constexpr uint32_t kMaxBuckets = 9;      // a model of group g uses g + 2 buckets
constexpr uint32_t kHistoryBlocks = 256;  // back references reach this many blocks
static_assert((kHistoryBlocks & (kHistoryBlocks - 1)) == 0, "kHistoryBlocks must be power of two");
constexpr uint32_t kDictionaryEntries = 255;
constexpr uint32_t kRansFloor = 1u << 24;  // a lane decodes above this state, reads below it
constexpr uint32_t kRoundBytes = 8;        // input bytes per schedule round, all lanes together
constexpr uint32_t kMaxLanes = 16;
constexpr uint32_t kBc7ControlWords = 512;
constexpr uint32_t kFormats = 8;  // indexed by BC number
constexpr size_t kChunkBlocks = 128;  // streaming chunk size (<= 4 KiB records on stack)

// Symbols per block record, by BC number (the decoder below reads exactly these positions).
constexpr size_t record_symbols(uint32_t bc) {
    switch (bc) {
        case 1:
        case 4:
            return 12;
        case 3:
        case 5:
            return 24;
        case 6:
        case 7:
            return 32;
        default:
            return 0;
    }
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

struct Model {
    uint32_t first1 = 0;                   // first[1] == freq[0]; symbol 0 owns slots [1, first1)
    uint32_t freq0_eff = 0;                // freq[0] - 1 (effective symbol-0 frequency)
    uint32_t used = 0;                     // buckets in use
    uint32_t freq[kMaxBuckets] = {};       // per-symbol frequency of each bucket
    uint32_t first[kMaxBuckets + 1] = {};  // first slot of each bucket; first[used] = 65536
    uint64_t recip[kMaxBuckets] = {};      // ceil(2^32 / freq[b]) for exact multiply-shift div
    uint8_t bucket_hi[256] = {};           // upper-bound bucket index for (slot >> 8)
};

struct Bc7ControlInfo {
    uint16_t control = 0;
    uint16_t anchor_mask = 0;
    uint8_t mode = 0;
    uint8_t rotation = 0;
    uint8_t index_select = 0;
    uint8_t subsets = 0;
    uint8_t partition = 0;
    uint8_t columns = 0;
    uint8_t prec[4] = {};
    uint8_t order[4] = {};
    uint8_t index_bits[2] = {};
    bool pbits = false;
    bool valid = false;
};

struct LaneLayout {
    bool present = false;
    uint8_t lanes = 0;
    uint8_t per_block = 0;  // symbols each lane contributes per block (1 or 2)
    uint8_t width[kMaxLanes] = {};
};

// Endpoints and indices of BC1, BC3, BC4 and BC5 as small unsigned values.
struct PlainBlock {
    uint8_t ep[8] = {};
    uint8_t ix[32] = {};
};

// One BC6H block as the decoder keeps it: the mode, the four endpoints (R G B each, left-aligned to
// 16 bits with the top bit flipped) and the 16 signed indices.
struct Bc6Block {
    uint8_t mode = 0;
    uint16_t ep[4][3] = {};
    int16_t ix[16] = {};
};

struct Bc7Block {
    uint16_t control = 0;
    uint16_t rows[3][8] = {};  // per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned to 16 bits
    uint8_t index_bits[2] = {};
    int16_t index[2][16] = {};
};

}  // namespace

struct Tables {
    Model models[kModels];
    LaneLayout layouts[kFormats];
    bool has_ranks = false;
    uint8_t rank_bc1[256] = {};
    uint8_t rank_bc3_alpha[64] = {};
    uint8_t rank_bc3_color[256] = {};
    uint8_t rank_bc4[64] = {};
    uint8_t rank_bc5[64] = {};
    bool has_bc7_control = false;
    Bc7ControlInfo bc7_info[kBc7ControlWords] = {};
    std::vector<PlainBlock> plain_dictionary[kFormats];
    std::vector<Bc7Block> bc7_dictionary;
    std::vector<Bc6Block> bc6_dictionary;
};

namespace {

class ByteCursor {
public:
    ByteCursor(const uint8_t* p, size_t n) : p_(p), end_(p + n) {}
    uint8_t u8() { return p_ < end_ ? *p_++ : 0; }
    uint16_t u16() {
        const uint16_t lo = u8();
        return static_cast<uint16_t>(lo | (u8() << 8));
    }
    uint32_t u32() {
        const uint32_t lo = u16();
        return lo | (static_cast<uint32_t>(u16()) << 16);
    }

private:
    const uint8_t* p_;
    const uint8_t* end_;
};

constexpr char kMagic[8] = {'P', 'G', '6', 'B', 'C', 'P', 'A', 'K'};
constexpr uint32_t kFileVersion = 1;
constexpr uint32_t kSectionVersion = 1;

struct Section {
    const uint8_t* data = nullptr;
    uint32_t size = 0;
    bool found = false;
};

// Endpoint and index element counts of a plain format's dictionary entry.
struct PlainShape {
    uint32_t endpoints;
    uint32_t indices;
};
constexpr PlainShape plain_shape(uint32_t bc) {
    switch (bc) {
        case 1:
            return {6, 16};
        case 3:
            return {8, 32};
        case 4:
            return {2, 16};
        case 5:
            return {4, 32};
        default:
            return {0, 0};
    }
}
constexpr size_t kBc7EntryBytes = 2 + 3 * 8 * 2 + 2 + 2 * 16 * 2;
constexpr size_t kBc6EntryBytes = 1 + 12 * 2 + 1 + 16 * 2;

bool parse_models(const Section& s, Tables* t, std::string* error) {
    if (s.size != kModels * kMaxBuckets * 2) {
        *error = "MODL section must hold 128 x 9 u16 frequencies (" + std::to_string(kModels * kMaxBuckets * 2) +
                 " bytes), not " + std::to_string(s.size);
        return false;
    }
    ByteCursor in(s.data, s.size);
    for (uint32_t m = 0; m < kModels; ++m) {
        Model& model = t->models[m];
        model.used = m / 16 + 2;
        uint32_t slot = 0;
        for (uint32_t b = 0; b < kMaxBuckets; ++b) {
            model.freq[b] = in.u16();
        }
        for (uint32_t b = 0; b < model.used; ++b) {
            if (model.freq[b] == 0) {
                *error = "MODL: model " + std::to_string(m) + " has an empty bucket " + std::to_string(b);
                return false;
            }
            model.first[b] = slot;
            // Bucket 0 holds symbol 0; bucket b > 0 holds the 2^(b-1) symbols [2^(b-1), 2^b).
            slot += model.freq[b] << (b == 0 ? 0 : b - 1);
        }
        if (slot != 65536) {
            *error = "MODL: model " + std::to_string(m) + " covers " + std::to_string(slot) +
                     " slots instead of 65536";
            return false;
        }
        for (uint32_t b = model.used; b <= kMaxBuckets; ++b) {
            model.first[b] = 65536;
        }
        model.first1 = model.first[1];
        model.freq0_eff = model.freq[0] - 1u;
        // Precompute exact multiply-shift reciprocals for into / freq[b] (0 <= into <= 65535, 1 <= freq <= 65535)
        // and top-byte bucket upper bounds for O(1) bucket search start.
        for (uint32_t b = 0; b < model.used; ++b) {
            model.recip[b] = ((uint64_t{1} << 32) + model.freq[b] - 1u) / model.freq[b];
        }
        for (uint32_t hi = 0; hi < 256; ++hi) {
            const uint32_t max_slot = (hi << 8) | 0xFFu;
            uint32_t b = model.used - 1;
            while (model.first[b] > max_slot) {
                --b;
            }
            model.bucket_hi[hi] = static_cast<uint8_t>(b);
        }
    }
    return true;
}

bool parse_layouts(const Section& s, Tables* t, std::string* error) {
    ByteCursor in(s.data, s.size);
    const uint32_t count = s.size >= 4 ? in.u32() : 0;
    if (s.size < 4 || s.size != 4 + 20ull * count) {
        *error = "LANE section must be a u32 count and count x 20-byte entries";
        return false;
    }
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t bc = in.u8();
        LaneLayout layout;
        layout.lanes = in.u8();
        layout.per_block = in.u8();
        in.u8();  // reserved
        for (uint8_t& w : layout.width) {
            w = in.u8();
        }
        const std::string which = "LANE entry " + std::to_string(k) + " (BC" + std::to_string(bc) + ")";
        if (record_symbols(bc) == 0) {
            continue;  // a format this decoder does not handle (e.g. BC2): ignored
        }
        if (layout.lanes == 0 || layout.lanes > kMaxLanes || (layout.per_block != 1 && layout.per_block != 2) ||
            static_cast<size_t>(layout.lanes) * layout.per_block != record_symbols(bc)) {
            *error = which + ": " + std::to_string(layout.lanes) + " lanes x " + std::to_string(layout.per_block) +
                     " symbols do not make the " + std::to_string(record_symbols(bc)) + "-symbol record";
            return false;
        }
        for (uint32_t j = 0; j < layout.lanes; ++j) {
            // The header's top two bits lower the width by up to 3; the group must stay within 0..7.
            if (layout.width[j] < 3 || layout.width[j] > 7) {
                *error = which + ": lane " + std::to_string(j) + " width " + std::to_string(layout.width[j]) +
                         " is outside 3..7";
                return false;
            }
        }
        layout.present = true;
        t->layouts[bc] = layout;
    }
    return true;
}

bool parse_ranks(const Section& s, Tables* t, std::string* error) {
    constexpr size_t kSize = 256 + 64 + 256 + 64 + 64;
    if (s.size != kSize) {
        *error = "RANK section must be " + std::to_string(kSize) + " bytes";
        return false;
    }
    const uint8_t* p = s.data;
    for (auto [dst, n] : {std::pair<uint8_t*, size_t>{t->rank_bc1, 256}, {t->rank_bc3_alpha, 64},
                          {t->rank_bc3_color, 256}, {t->rank_bc4, 64}, {t->rank_bc5, 64}}) {
        std::memcpy(dst, p, n);
        p += n;
    }
    t->has_ranks = true;
    return true;
}

// BC7 (public format): endpoint bits of R, G, B, A per mode, without p-bits.
constexpr uint8_t kBc7EndpointBits[8][4] = {{4, 4, 4, 0}, {6, 6, 6, 0}, {5, 5, 5, 0}, {7, 7, 7, 0},
                                            {5, 5, 5, 6}, {7, 7, 7, 8}, {7, 7, 7, 7}, {5, 5, 5, 5}};
// Index bits of the primary and secondary index sets per mode.
constexpr uint8_t kBc7IndexBits[8][2] = {{3, 0}, {3, 0}, {2, 0}, {2, 0}, {3, 2}, {2, 2}, {4, 0}, {2, 0}};
constexpr uint8_t kBc7Subsets[8] = {3, 2, 3, 2, 1, 1, 1, 2};
constexpr uint8_t kBc7PartitionBits[8] = {4, 6, 6, 6, 0, 0, 0, 6};

// BC7 anchor ("fix-up") pixels of the second subset (two-subset partitions) and of the second and
// third subsets (three-subset partitions), from the public BC7 specification. Values as published
// in Microsoft's DirectXTex (BC6HBC7.cpp, g_aFixUp; Copyright (c) Microsoft Corporation, MIT
// License).
constexpr uint8_t kBc7Anchor2[64] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
                                     15, 2,  8,  2,  2,  8,  8,  15, 2,  8,  2,  2,  8,  8,  2,  2,
                                     15, 15, 6,  8,  2,  8,  15, 15, 2,  8,  2,  2,  2,  15, 15, 6,
                                     6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2,  15};
constexpr uint8_t kBc7Anchor3[64][2] = {
    {3, 15},  {3, 8},   {15, 8},  {15, 3}, {8, 15},  {3, 15},  {15, 3},  {15, 8},  {8, 15},  {8, 15},  {6, 15},
    {6, 15},  {6, 15},  {5, 15},  {3, 15}, {3, 8},   {3, 15},  {3, 8},   {8, 15},  {15, 3},  {3, 15},  {3, 8},
    {6, 15},  {10, 8},  {5, 3},   {8, 15}, {8, 6},   {6, 10},  {8, 15},  {5, 15},  {15, 10}, {15, 8},  {8, 15},
    {15, 3},  {3, 15},  {5, 10},  {6, 10}, {10, 8},  {8, 9},   {15, 10}, {15, 6},  {3, 15},  {15, 8},  {5, 15},
    {15, 3},  {15, 6},  {15, 6},  {15, 8}, {3, 15},  {15, 3},  {5, 15},  {5, 15},  {5, 15},  {8, 15},  {5, 15},
    {10, 15}, {5, 15},  {10, 15}, {8, 15}, {13, 15}, {15, 3},  {12, 15}, {3, 15},  {3, 8}};

inline constexpr bool bc7_has_pbits(uint32_t mode) {
    return mode == 0 || mode == 1 || mode == 3 || mode == 6 || mode == 7;
}

// The BC7 control word (from the BC7C table): bits 0-2 mode, 3-4 rotation, 5 index selection,
// 6-7 subset count, 8-13 partition.
struct Bc7Control {
    uint32_t mode, rotation, index_select, subsets, partition;
};
inline constexpr Bc7Control bc7_control(uint16_t c) {
    return {c & 7u, (c >> 3) & 3u, (c >> 5) & 1u, (c >> 6) & 3u, (c >> 8) & 63u};
}
inline constexpr bool bc7_control_is_valid(uint16_t control) {
    if (control == 0) {
        return false;
    }
    const Bc7Control c = bc7_control(control);
    if (c.subsets != kBc7Subsets[c.mode]) {
        return false;
    }
    if (c.rotation != 0 && c.mode != 4 && c.mode != 5) {
        return false;
    }
    if (c.index_select != 0 && c.mode != 4) {
        return false;
    }
    if (c.partition >= (1u << kBc7PartitionBits[c.mode])) {
        return false;
    }
    return true;
}

bool parse_bc7_control(const Section& s, Tables* t, std::string* error) {
    if (s.size != kBc7ControlWords * 2) {
        *error = "BC7C section must be 512 u16 control words";
        return false;
    }
    ByteCursor in(s.data, s.size);
    for (uint32_t k = 0; k < kBc7ControlWords; ++k) {
        const uint16_t raw = in.u16();
        Bc7ControlInfo info{};
        info.control = raw;
        info.valid = bc7_control_is_valid(raw);
        if (info.valid) {
            const Bc7Control c = bc7_control(raw);
            info.mode = static_cast<uint8_t>(c.mode);
            info.rotation = static_cast<uint8_t>(c.rotation);
            info.index_select = static_cast<uint8_t>(c.index_select);
            info.subsets = static_cast<uint8_t>(c.subsets);
            info.partition = static_cast<uint8_t>(c.partition);
            info.pbits = bc7_has_pbits(c.mode);
            for (uint32_t ch = 0; ch < 4; ++ch) {
                info.prec[ch] = kBc7EndpointBits[c.mode][ch];
                info.order[ch] = static_cast<uint8_t>(ch);
            }
            if (c.rotation != 0) {
                std::swap(info.prec[3], info.prec[c.rotation - 1]);
                std::swap(info.order[3], info.order[c.rotation - 1]);
            } else if (info.pbits) {
                info.prec[0] = static_cast<uint8_t>(info.prec[0] + 1);
            }
            info.columns = info.prec[3] > 0 ? 8 : 6;
            info.index_bits[0] = kBc7IndexBits[c.mode][0];
            info.index_bits[1] = kBc7IndexBits[c.mode][1];
            uint16_t mask = 1u;  // pixel 0 is always subset 0's anchor
            if (c.subsets == 2) {
                mask = static_cast<uint16_t>(mask | (1u << kBc7Anchor2[c.partition]));
            } else if (c.subsets == 3) {
                mask = static_cast<uint16_t>(mask | (1u << kBc7Anchor3[c.partition][0]) |
                                             (1u << kBc7Anchor3[c.partition][1]));
            }
            info.anchor_mask = mask;
        }
        t->bc7_info[k] = info;
    }
    t->has_bc7_control = true;
    return true;
}

bool parse_plain_dictionary(uint32_t bc, const Section& s, Tables* t, std::string* error) {
    const PlainShape shape = plain_shape(bc);
    const size_t entry = shape.endpoints + shape.indices;
    if (s.size != kDictionaryEntries * entry) {
        *error = "DIC" + std::to_string(bc) + " section must be 255 x " + std::to_string(entry) + " bytes";
        return false;
    }
    std::vector<PlainBlock>& dict = t->plain_dictionary[bc];
    dict.resize(kDictionaryEntries);
    const uint8_t* p = s.data;
    for (PlainBlock& b : dict) {
        std::memcpy(b.ep, p, shape.endpoints);
        std::memcpy(b.ix, p + shape.endpoints, shape.indices);
        p += entry;
    }
    return true;
}

bool parse_bc7_dictionary(const Section& s, Tables* t, std::string* error) {
    if (s.size != kDictionaryEntries * kBc7EntryBytes) {
        *error = "DIC7 section must be 255 x " + std::to_string(kBc7EntryBytes) + " bytes";
        return false;
    }
    ByteCursor in(s.data, s.size);
    t->bc7_dictionary.resize(kDictionaryEntries);
    for (Bc7Block& b : t->bc7_dictionary) {
        b.control = in.u16();
        for (auto& row : b.rows) {
            for (uint16_t& v : row) {
                v = in.u16();
            }
        }
        b.index_bits[0] = in.u8();
        b.index_bits[1] = in.u8();
        for (auto& set : b.index) {
            for (int16_t& v : set) {
                v = static_cast<int16_t>(in.u16());
            }
        }
    }
    return true;
}

bool parse_bc6_dictionary(const Section& s, Tables* t, std::string* error) {
    if (s.size != kDictionaryEntries * kBc6EntryBytes) {
        *error = "DIC6 section must be 255 x " + std::to_string(kBc6EntryBytes) + " bytes";
        return false;
    }
    ByteCursor in(s.data, s.size);
    t->bc6_dictionary.resize(kDictionaryEntries);
    uint32_t k = 0;
    for (Bc6Block& b : t->bc6_dictionary) {
        in.u8();  // the endpoint half's mode byte plays no part in decoding
        for (auto& e : b.ep) {
            for (uint16_t& v : e) {
                v = in.u16();
            }
        }
        b.mode = in.u8();
        for (int16_t& v : b.ix) {
            v = static_cast<int16_t>(in.u16());
        }
        if (b.mode > 14) {
            *error = "DIC6 entry " + std::to_string(k) + " names BC6H mode " + std::to_string(b.mode);
            return false;
        }
        ++k;
    }
    return true;
}

}  // namespace

std::shared_ptr<const Tables> parse_tables(const uint8_t* data, size_t size, std::string* error) {
    std::string scratch;
    std::string& why = error != nullptr ? *error : scratch;
    if (data == nullptr || size < 16 || std::memcmp(data, kMagic, sizeof(kMagic)) != 0) {
        why = "not a BCPack table file (magic \"PG6BCPAK\" missing)";
        return nullptr;
    }
    ByteCursor head(data + 8, 8);
    const uint32_t version = head.u32();
    const uint32_t count = head.u32();
    if (version != kFileVersion) {
        why = "table file version " + std::to_string(version) + " is not supported (expected 1)";
        return nullptr;
    }
    if (count > 4096 || 16 + 16ull * count > size) {
        why = "section directory runs past the end of the file";
        return nullptr;
    }
    struct Known {
        const char* tag;
        Section section;
    };
    std::array<Known, 10> known = {{{"MODL", {}},
                                   {"LANE", {}},
                                   {"RANK", {}},
                                   {"BC7C", {}},
                                   {"DIC1", {}},
                                   {"DIC3", {}},
                                   {"DIC4", {}},
                                   {"DIC5", {}},
                                   {"DIC6", {}},
                                   {"DIC7", {}}}};
    ByteCursor dir(data + 16, 16 * static_cast<size_t>(count));
    for (uint32_t k = 0; k < count; ++k) {
        char tag[4];
        for (char& c : tag) {
            c = static_cast<char>(dir.u8());
        }
        const uint32_t section_version = dir.u32();
        const uint32_t offset = dir.u32();
        const uint32_t length = dir.u32();
        for (Known& entry : known) {
            if (std::memcmp(entry.tag, tag, 4) != 0) {
                continue;
            }
            const std::string name(tag, 4);
            if (entry.section.found) {
                why = "section " + name + " appears twice";
                return nullptr;
            }
            if (section_version != kSectionVersion) {
                why = "section " + name + " version " + std::to_string(section_version) +
                      " is not supported (expected 1)";
                return nullptr;
            }
            if (static_cast<uint64_t>(offset) + length > size) {
                why = "section " + name + " runs past the end of the file";
                return nullptr;
            }
            entry.section = {data + offset, length, true};
        }
    }
    auto t = std::make_shared<Tables>();
    auto section = [&](const char* tag) -> const Section& {
        for (const Known& entry : known) {
            if (std::memcmp(entry.tag, tag, 4) == 0) {
                return entry.section;
            }
        }
        return known[0].section;  // unreachable: every caller names a known tag
    };
    if (!section("MODL").found || !section("LANE").found) {
        why = "the MODL and LANE sections are required";
        return nullptr;
    }
    if (!parse_models(section("MODL"), t.get(), &why) || !parse_layouts(section("LANE"), t.get(), &why)) {
        return nullptr;
    }
    if (section("RANK").found && !parse_ranks(section("RANK"), t.get(), &why)) {
        return nullptr;
    }
    if (section("BC7C").found && !parse_bc7_control(section("BC7C"), t.get(), &why)) {
        return nullptr;
    }
    for (uint32_t bc : {1u, 3u, 4u, 5u}) {
        const char tag[5] = {'D', 'I', 'C', static_cast<char>('0' + bc), 0};
        if (section(tag).found && !parse_plain_dictionary(bc, section(tag), t.get(), &why)) {
            return nullptr;
        }
    }
    if (section("DIC6").found && !parse_bc6_dictionary(section("DIC6"), t.get(), &why)) {
        return nullptr;
    }
    if (section("DIC7").found && !parse_bc7_dictionary(section("DIC7"), t.get(), &why)) {
        return nullptr;
    }
    return t;
}

bool supports(const Tables& t, uint32_t bc) {
    if (bc >= kFormats || record_symbols(bc) == 0 || !t.layouts[bc].present) {
        return false;
    }
    if (bc == 7) {
        return t.has_bc7_control && !t.bc7_dictionary.empty();
    }
    if (bc == 6) {
        return !t.bc6_dictionary.empty();
    }
    return t.has_ranks && !t.plain_dictionary[bc].empty();
}

std::string supported_formats(const Tables& t) {
    std::string out;
    for (uint32_t bc = 1; bc < kFormats; ++bc) {
        if (supports(t, bc)) {
            out += out.empty() ? "" : ", ";
            out += bc == 6 ? std::string("BC6H") : "BC" + std::to_string(bc);
        }
    }
    return out;
}

std::string tables_status_line(const Tables* t, const std::string& source) {
    if (t == nullptr) {
        return "BCPack tables: none loaded, BCPack texture requests fail E_NOTIMPL (pass --bcpack-tables <file> or "
               "set PLAYGTA6_BCPACK_TABLES; see docs/BCPACK.md)";
    }
    const std::string formats = supported_formats(*t);
    return "BCPack tables: loaded" + (source.empty() ? std::string() : " from " + source) + " (formats: " +
           (formats.empty() ? std::string("none; the file lacks the RANK/DICn/BC7C sections a format needs")
                            : formats) +
           ")";
}

size_t block_bytes(uint32_t bc) {
    switch (bc) {
        case 1:
        case 4:
            return 8;
        case 3:
        case 5:
        case 6:
        case 7:
            return 16;
        default:
            return 0;
    }
}

const char* decode_status_name(DecodeStatus status) {
    switch (status) {
        case DecodeStatus::Ok:
            return "ok";
        case DecodeStatus::Unsupported:
            return "unsupported format";
        case DecodeStatus::BadSize:
            return "destination is not a whole number of blocks";
        case DecodeStatus::Truncated:
            return "stream ends early or is corrupt";
        case DecodeStatus::Corrupt:
            return "corrupt block record";
    }
    return "?";
}

// ---------------------------------------------------------------------------
// Lanes
// ---------------------------------------------------------------------------

namespace {

struct Lane {
    enum Phase : uint8_t { kHeader, kLengthLow, kLengthHigh, kPayload };
    Phase phase = kHeader;
    uint8_t width = 0;
    bool long_length = false;
    bool clear_state_at_end = false;
    bool wants_byte = true;
    bool has_input = false;
    uint8_t input = 0;
    bool has_symbol = false;
    uint8_t symbol = 0;
    bool blocked = false;
    uint32_t state = 0;
    uint32_t bytes_left = 0;
    const Model* model_ptr = nullptr;
};

// One rANS decode step on `x` (> 2^24) with `model`: the symbol and the next state.
// Returns false on a corrupt state (slot == 0).
inline bool rans_decode(const Model& model, uint32_t x, uint8_t* symbol_out, uint32_t* next) {
    const uint32_t slot = x & 0xFFFFu;
    if (slot == 0) [[unlikely]] {
        return false;
    }
    if (slot < model.first1) {
        // Symbol 0 owns slots 1 .. freq[0] - 1; slot >= 1 && slot < first1 guarantees freq0_eff >= 1.
        *next = (x >> 16) * model.freq0_eff + (slot - 1u);
        *symbol_out = 0;
        return true;
    }
    uint32_t b = model.bucket_hi[slot >> 8];
    while (model.first[b] > slot) {
        --b;
    }
    const uint32_t into = slot - model.first[b];
    const uint32_t q = static_cast<uint32_t>((static_cast<uint64_t>(into) * model.recip[b]) >> 32);
    const uint32_t freq = model.freq[b];
    *next = (x >> 16) * freq + (into - q * freq);
    *symbol_out = static_cast<uint8_t>((1u << (b - 1)) + q);
    return true;
}

// Advances a lane by one step: consumes its input byte as fragment header or length, or, in the
// payload, reads at most one byte into the state and decodes at most one symbol.
// Returns false if a corrupt rANS state (slot == 0) is encountered.
inline bool step(Lane& lane, const Tables& t) {
    if (lane.phase == Lane::kPayload) [[likely]] {
        uint32_t x = lane.state;
        if (x < kRansFloor && lane.has_input) {
            lane.has_input = false;
            --lane.bytes_left;
            x = (x << 8) | lane.input;
        }
        lane.wants_byte = (lane.bytes_left != 0) && !lane.has_input;
        if (x > kRansFloor) [[likely]] {
            if (!rans_decode(*lane.model_ptr, x, &lane.symbol, &lane.state)) [[unlikely]] {
                return false;
            }
            lane.has_symbol = true;
            return true;
        }
        if (lane.bytes_left != 0) {
            lane.state = x;  // exactly 2^24 stalls the lane; only a lane done with its symbols sits there
            return true;
        }
        // End of the fragment. The state carried on is the one from before this step's read.
        lane.phase = Lane::kHeader;
        lane.wants_byte = !lane.has_input;
        if (lane.clear_state_at_end) {
            lane.state = 0;
        }
        return true;
    }
    if (!lane.has_input) {
        return true;
    }
    const uint8_t b = lane.input;
    lane.has_input = false;
    lane.wants_byte = true;
    if (lane.phase == Lane::kHeader) {
        // Bits 0-3: model within the group; 4: clear the state at the end; 5: two length bytes;
        // 6-7: how far the group sits below the lane's width.
        const uint32_t model_idx = (static_cast<uint32_t>(lane.width) - (b >> 6)) * 16u + (b & 0x0Fu);
        lane.model_ptr = &t.models[model_idx];
        lane.clear_state_at_end = (b & 0x10) != 0;
        lane.long_length = (b & 0x20) != 0;
        lane.bytes_left = 0;
        lane.phase = Lane::kLengthLow;
    } else if (lane.phase == Lane::kLengthLow && !lane.long_length) {
        lane.bytes_left = b + 1u;
        lane.phase = Lane::kPayload;
    } else if (lane.phase == Lane::kLengthLow) {
        lane.bytes_left = b;
        lane.phase = Lane::kLengthHigh;
    } else {
        lane.bytes_left = ((static_cast<uint32_t>(b) << 8) | lane.bytes_left) + 257u;
        lane.phase = Lane::kPayload;
    }
    return true;
}

struct CursorFetch {
    const uint8_t* p;
    const uint8_t* end;
    bool operator()(size_t, uint8_t* byte) {
        if (p == end) {
            return false;
        }
        *byte = *p++;
        return true;
    }
};

// Stateful, resumable lane schedule driver. Decodes arbitrary chunk sizes into a caller-supplied
// buffer while preserving exact per-lane rANS states across chunk boundaries.
class LaneRunner {
public:
    explicit LaneRunner(const LaneLayout& layout)
        : n_(layout.lanes),
          per_(layout.per_block),
          record_size_(static_cast<size_t>(layout.lanes) * layout.per_block),
          everyone_((1u << layout.lanes) - 1u) {
        for (uint32_t j = 0; j < n_; ++j) {
            lanes_[j].width = layout.width[j];
        }
    }

    bool decode_chunk_cursor(const Tables& t, size_t blocks, CursorFetch& fetch, uint8_t* records) {
        if (per_ == 1) {
            return decode_chunk_cursor_impl<1>(t, blocks, fetch, records);
        }
        return decode_chunk_cursor_impl<2>(t, blocks, fetch, records);
    }

    template <typename Fetch>
    bool decode_chunk(const Tables& t, size_t blocks, Fetch& fetch, uint8_t* records) {
        if (per_ == 1) {
            return decode_chunk_generic<1>(t, blocks, fetch, records);
        }
        return decode_chunk_generic<2>(t, blocks, fetch, records);
    }

private:
    template <uint32_t PerBlock>
    bool decode_chunk_cursor_impl(const Tables& t, size_t blocks, CursorFetch& fetch, uint8_t* records) {
        const uint32_t n = n_;
        const uint32_t everyone = everyone_;
        const size_t record_size = record_size_;
        uint32_t delivered = delivered_;
        uint32_t quiet_rounds = quiet_rounds_;
        const uint8_t* p = fetch.p;
        const uint8_t* const end = fetch.end;
        size_t block_idx = 0;
        [[maybe_unused]] uint32_t sym_in_block = 0;
        uint8_t* out = records;
        Lane* const lanes = lanes_.data();

        while (block_idx < blocks) {
            uint32_t budget_used = 0;
            bool delivered_any = false;
            for (uint32_t j = 0; j < n; ++j) {
                Lane& lane = lanes[j];
                const uint32_t used_before = budget_used;
                if (!lane.blocked) {
                    if (!step(lane, t)) [[unlikely]] {
                        fetch.p = p;
                        delivered_ = delivered;
                        quiet_rounds_ = quiet_rounds;
                        return false;
                    }
                }
                const uint32_t bit = 1u << j;
                const bool holding = lane.has_symbol && (delivered & bit) != 0;
                if (lane.wants_byte && !holding && budget_used < kRoundBytes) {
                    if (p < end) [[likely]] {
                        lane.input = *p++;
                        lane.has_input = true;
                        ++budget_used;
                    }
                }
                lane.blocked = holding || (lane.wants_byte && used_before >= kRoundBytes);
                if (!lane.blocked && lane.has_symbol) {
                    out[j * PerBlock] = lane.symbol;
                    lane.has_symbol = false;
                    delivered |= bit;
                    delivered_any = true;
                }
            }
            if (delivered == everyone) {
                delivered = 0;
                delivered_any = true;
                if constexpr (PerBlock == 1) {
                    ++block_idx;
                    out = records + block_idx * record_size;
                } else {
                    if (++sym_in_block == PerBlock) {
                        sym_in_block = 0;
                        ++block_idx;
                        out = records + block_idx * record_size;
                    } else {
                        ++out;
                    }
                }
            }
            quiet_rounds = (budget_used != 0 || delivered_any) ? 0 : quiet_rounds + 1;
            if (quiet_rounds > 4) [[unlikely]] {
                fetch.p = p;
                delivered_ = delivered;
                quiet_rounds_ = quiet_rounds;
                return false;
            }
        }
        fetch.p = p;
        delivered_ = delivered;
        quiet_rounds_ = quiet_rounds;
        return true;
    }

    template <uint32_t PerBlock, typename Fetch>
    bool decode_chunk_generic(const Tables& t, size_t blocks, Fetch& fetch, uint8_t* records) {
        const uint32_t n = n_;
        const uint32_t everyone = everyone_;
        const size_t record_size = record_size_;
        uint32_t delivered = delivered_;
        uint32_t quiet_rounds = quiet_rounds_;
        size_t block_idx = 0;
        [[maybe_unused]] uint32_t sym_in_block = 0;
        uint8_t* out = records;
        Lane* const lanes = lanes_.data();

        while (block_idx < blocks) {
            uint32_t budget_used = 0;
            bool delivered_any = false;
            for (uint32_t j = 0; j < n; ++j) {
                Lane& lane = lanes[j];
                const uint32_t used_before = budget_used;
                if (!lane.blocked) {
                    if (!step(lane, t)) [[unlikely]] {
                        delivered_ = delivered;
                        quiet_rounds_ = quiet_rounds;
                        return false;
                    }
                }
                const uint32_t bit = 1u << j;
                const bool holding = lane.has_symbol && (delivered & bit) != 0;
                if (lane.wants_byte && !holding && budget_used < kRoundBytes) {
                    uint8_t byte = 0;
                    if (fetch(j, &byte)) {
                        lane.input = byte;
                        lane.has_input = true;
                        ++budget_used;
                    }
                }
                lane.blocked = holding || (lane.wants_byte && used_before >= kRoundBytes);
                if (!lane.blocked && lane.has_symbol) {
                    out[j * PerBlock] = lane.symbol;
                    lane.has_symbol = false;
                    delivered |= bit;
                    delivered_any = true;
                }
            }
            if (delivered == everyone) {
                delivered = 0;
                delivered_any = true;
                if constexpr (PerBlock == 1) {
                    ++block_idx;
                    out = records + block_idx * record_size;
                } else {
                    if (++sym_in_block == PerBlock) {
                        sym_in_block = 0;
                        ++block_idx;
                        out = records + block_idx * record_size;
                    } else {
                        ++out;
                    }
                }
            }
            // A valid stream never goes several rounds without reading or delivering anything.
            quiet_rounds = (budget_used != 0 || delivered_any) ? 0 : quiet_rounds + 1;
            if (quiet_rounds > 4) [[unlikely]] {
                delivered_ = delivered;
                quiet_rounds_ = quiet_rounds;
                return false;
            }
        }
        delivered_ = delivered;
        quiet_rounds_ = quiet_rounds;
        return true;
    }

    std::array<Lane, kMaxLanes> lanes_{};
    uint32_t n_ = 0;
    uint32_t per_ = 0;
    size_t record_size_ = 0;
    uint32_t everyone_ = 0;
    uint32_t delivered_ = 0;
    uint32_t quiet_rounds_ = 0;
};

// ---------------------------------------------------------------------------
// Block records
// ---------------------------------------------------------------------------

// Zigzag (0, -1, 1, -2, ...) back to a value modulo 2^bits.
inline uint8_t unzigzag_mod(uint8_t v, uint32_t bits) {
    const uint32_t mask = (1u << bits) - 1u;
    const uint32_t magnitude = v >> 1;
    return static_cast<uint8_t>(((v & 1) ? ~magnitude : magnitude) & mask);
}

// Two 4-bit symbols merged bitwise: `even` on bits 0, 2, 4, 6 and `odd` on bits 1, 3, 5, 7.
inline constexpr uint32_t spread_bits4(uint32_t v) {
    v &= 0x0Fu;
    v = (v | (v << 2)) & 0x33u;
    v = (v | (v << 1)) & 0x55u;
    return v;
}
inline constexpr uint8_t merge_nibbles(uint8_t even, uint8_t odd) {
    return static_cast<uint8_t>(spread_bits4(even) | (spread_bits4(odd) << 1));
}

// The record's (endpoint, index) references. The endpoint reference is coded as a zigzag delta
// from the index reference.
struct References {
    uint32_t endpoints;
    uint32_t indices;
};
inline References references(const uint8_t* s, bool four_symbols) {
    const uint8_t delta = four_symbols ? merge_nibbles(s[0], s[1]) : s[0];
    const uint8_t index_ref = four_symbols ? merge_nibbles(s[2], s[3]) : s[1];
    const uint8_t signed_delta = static_cast<uint8_t>((delta >> 1) ^ (0u - (delta & 1u)));
    return {static_cast<uint8_t>(index_ref + signed_delta), index_ref};
}

// Reference `r` of block `i`: 0 is the all-zero block, 1..i earlier blocks, beyond that the
// dictionary (r = i + 1 is entry 0). Guards against out-of-bounds dictionary access.
template <typename T>
const T& referenced(size_t i, uint32_t r, const std::array<T, kHistoryBlocks>& history,
                    const std::vector<T>& dictionary, const T& zero) {
    if (r == 0) {
        return zero;
    }
    if (r <= i) {
        return history[(i - r) & (kHistoryBlocks - 1)];
    }
    const size_t dict_idx = static_cast<size_t>(r) - i - 1;
    if (dict_idx >= dictionary.size()) {
        return zero;
    }
    return dictionary[dict_idx];
}

// 2-bit index residuals: one symbol per 2x2 quad (quads in raster order), ranked.
inline void quad_indices(const uint8_t* rank, const uint8_t* symbols, uint8_t* ix) {
    for (uint32_t q = 0; q < 4; ++q) {
        const uint8_t v = rank[symbols[q]];
        const uint32_t corner = (q >> 1) * 8u + (q & 1u) * 2u;
        ix[corner] = v & 3u;
        ix[corner + 1] = (v >> 2) & 3u;
        ix[corner + 4] = (v >> 4) & 3u;
        ix[corner + 5] = (v >> 6) & 3u;
    }
}

// 3-bit index residuals: one symbol per two neighbouring pixels in raster order, ranked.
inline void pair_indices(const uint8_t* rank, const uint8_t* symbols, size_t count, uint8_t* ix) {
    for (size_t k = 0; k < count; ++k) {
        const uint8_t v = rank[symbols[k] & 63u];
        ix[2 * k] = v & 7u;
        ix[2 * k + 1] = (v >> 4) & 7u;
    }
}

// Position along the endpoint line (0 = first endpoint, top = second) -> BC1/BC4 index code. The
// codes name the endpoints 0 and 1 and the interpolated values 2.. in order from the first.
constexpr uint8_t kBc1LineCode[4] = {0, 2, 3, 1};
constexpr uint8_t kBc4LineCode[8] = {0, 2, 3, 4, 5, 6, 7, 1};

inline void write_le(uint8_t* out, uint64_t v, size_t bytes) {
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(out, &v, bytes);
    } else {
        for (size_t k = 0; k < bytes; ++k) {
            out[k] = static_cast<uint8_t>(v >> (8 * k));
        }
    }
}

// BC1 colour half: RGB565 endpoints (5, 6, 5 bit fields) and 2-bit indices.
inline void pack_color(const uint8_t* ep, const uint8_t* ix, uint8_t* out) {
    const uint64_t c0 = (uint64_t{ep[0]} << 11) | (uint64_t{ep[1]} << 5) | ep[2];
    const uint64_t c1 = (uint64_t{ep[3]} << 11) | (uint64_t{ep[4]} << 5) | ep[5];
    uint64_t bits = 0;
    for (uint32_t p = 0; p < 16; ++p) {
        bits |= static_cast<uint64_t>(kBc1LineCode[ix[p] & 3u]) << (2 * p);
    }
    write_le(out, c0 | (c1 << 16) | (bits << 32), 8);
}

// BC4 half: 8-bit endpoints (kept with the top bit flipped) and 3-bit indices.
inline void pack_alpha(uint8_t e0, uint8_t e1, const uint8_t* ix, uint8_t* out) {
    uint64_t v = static_cast<uint64_t>(e0 ^ 0x80u) | (static_cast<uint64_t>(e1 ^ 0x80u) << 8);
    for (uint32_t p = 0; p < 16; ++p) {
        v |= static_cast<uint64_t>(kBc4LineCode[ix[p] & 7u]) << (16 + 3 * p);
    }
    write_le(out, v, 8);
}

struct PlainFormat {
    uint8_t endpoint_bits[8];
    uint8_t index_bits[32];
    uint8_t endpoint_count;
    uint8_t index_count;
    bool four_reference_symbols;
};

PlainFormat plain_format(uint32_t bc) {
    PlainFormat f{};
    auto indices = [&f](uint32_t three_bit, uint32_t two_bit) {
        f.index_count = static_cast<uint8_t>(three_bit + two_bit);
        for (uint32_t k = 0; k < three_bit + two_bit; ++k) {
            f.index_bits[k] = k < three_bit ? 3 : 2;
        }
    };
    const uint8_t rgb565x2[6] = {5, 6, 5, 5, 6, 5};
    switch (bc) {
        case 1:
            std::memcpy(f.endpoint_bits, rgb565x2, 6);
            f.endpoint_count = 6;
            indices(0, 16);
            break;
        case 3:
            std::memcpy(f.endpoint_bits, rgb565x2, 6);
            f.endpoint_bits[6] = f.endpoint_bits[7] = 8;
            f.endpoint_count = 8;
            indices(16, 16);
            f.four_reference_symbols = true;
            break;
        case 4:
            f.endpoint_bits[0] = f.endpoint_bits[1] = 8;
            f.endpoint_count = 2;
            indices(16, 0);
            break;
        default:  // 5
            std::fill(f.endpoint_bits, f.endpoint_bits + 4, uint8_t{8});
            f.endpoint_count = 4;
            indices(32, 0);
            f.four_reference_symbols = true;
            break;
    }
    return f;
}

// The record's residuals (before the references are added), written directly into `r`.
inline void plain_residual(const Tables& t, uint32_t bc, const uint8_t* s, PlainBlock& r) {
    switch (bc) {
        case 1:
            for (uint32_t k = 0; k < 6; ++k) {
                r.ep[k] = unzigzag_mod(s[2 + k], k % 3 == 1 ? 6 : 5);
            }
            quad_indices(t.rank_bc1, s + 8, r.ix);
            break;
        case 3:
            // Colour symbols come per channel (both endpoints together), alpha first.
            for (uint32_t c = 0; c < 3; ++c) {
                const uint32_t bits = c == 1 ? 6 : 5;
                r.ep[c] = unzigzag_mod(s[14 + 2 * c], bits);
                r.ep[3 + c] = unzigzag_mod(s[15 + 2 * c], bits);
            }
            r.ep[6] = unzigzag_mod(s[4], 8);
            r.ep[7] = unzigzag_mod(s[5], 8);
            pair_indices(t.rank_bc3_alpha, s + 6, 8, r.ix);
            quad_indices(t.rank_bc3_color, s + 20, r.ix + 16);
            break;
        case 4:
            r.ep[0] = unzigzag_mod(s[2], 8);
            r.ep[1] = unzigzag_mod(s[3], 8);
            pair_indices(t.rank_bc4, s + 4, 8, r.ix);
            break;
        default:  // 5
            for (uint32_t k = 0; k < 4; ++k) {
                r.ep[k] = unzigzag_mod(s[4 + k], 8);
            }
            pair_indices(t.rank_bc5, s + 8, 16, r.ix);
            break;
    }
}

void pack_plain(uint32_t bc, const PlainBlock& v, uint8_t* out) {
    switch (bc) {
        case 1:
            pack_color(v.ep, v.ix, out);
            break;
        case 3:
            pack_alpha(v.ep[6], v.ep[7], v.ix, out);
            pack_color(v.ep, v.ix + 16, out + 8);
            break;
        case 4:
            pack_alpha(v.ep[0], v.ep[1], v.ix, out);
            break;
        default:  // 5
            pack_alpha(v.ep[0], v.ep[1], v.ix, out);
            pack_alpha(v.ep[2], v.ep[3], v.ix + 16, out + 8);
            break;
    }
}

DecodeStatus decode_plain_stream(const Tables& t, uint32_t bc, size_t blocks, CursorFetch& fetch, uint8_t* dst) {
    const PlainFormat f = plain_format(bc);
    uint8_t ep_mask[8] = {};
    for (uint32_t e = 0; e < f.endpoint_count; ++e) {
        ep_mask[e] = static_cast<uint8_t>((1u << f.endpoint_bits[e]) - 1u);
    }
    uint8_t ix_mask[32] = {};
    for (uint32_t p = 0; p < f.index_count; ++p) {
        ix_mask[p] = static_cast<uint8_t>((1u << f.index_bits[p]) - 1u);
    }
    const std::vector<PlainBlock>& dictionary = t.plain_dictionary[bc];
    const size_t out_bytes = block_bytes(bc);
    const size_t record_size = record_symbols(bc);
    LaneRunner runner(t.layouts[bc]);
    std::array<PlainBlock, kHistoryBlocks> history{};
    const PlainBlock zero{};
    uint8_t chunk[kChunkBlocks * 32];
    size_t block_base = 0;
    while (block_base < blocks) {
        const size_t count = std::min(blocks - block_base, kChunkBlocks);
        if (!runner.decode_chunk_cursor(t, count, fetch, chunk)) {
            return DecodeStatus::Truncated;
        }
        for (size_t k = 0; k < count; ++k) {
            const size_t i = block_base + k;
            const uint8_t* s = chunk + k * record_size;
            const References refs = references(s, f.four_reference_symbols);
            const PlainBlock& ep_ref = referenced(i, refs.endpoints, history, dictionary, zero);
            const PlainBlock& ix_ref = referenced(i, refs.indices, history, dictionary, zero);
            // Reference distance is 1..255, so history[i & 255] never aliases ep_ref or ix_ref.
            PlainBlock& v = history[i & (kHistoryBlocks - 1)];
            plain_residual(t, bc, s, v);
            for (uint32_t e = 0; e < f.endpoint_count; ++e) {
                v.ep[e] = static_cast<uint8_t>((v.ep[e] + ep_ref.ep[e]) & ep_mask[e]);
            }
            for (uint32_t p = 0; p < f.index_count; ++p) {
                v.ix[p] = static_cast<uint8_t>((v.ix[p] + ix_ref.ix[p]) & ix_mask[p]);
            }
            pack_plain(bc, v, dst + i * out_bytes);
        }
        block_base += count;
    }
    return DecodeStatus::Ok;
}

// ---------------------------------------------------------------------------
// BC7
// ---------------------------------------------------------------------------

// A 4-bit symbol from alternate bits of `b` (starting at bit `first`), zigzag-decoded to signed.
inline constexpr int16_t alternate_bits_signed(uint8_t b, uint32_t first) {
    uint32_t v = (static_cast<uint32_t>(b) >> first) & 0x55u;
    v = (v | (v >> 1)) & 0x33u;
    v = (v | (v >> 2)) & 0x0Fu;
    return static_cast<int16_t>(static_cast<int32_t>(v >> 1) ^ -static_cast<int32_t>(v & 1u));
}

// Residual plus reference, each left-aligned to 16 bits at its own precision, back to `bits`
// bits (signed), with shifts precomputed outside the pixel loop.
inline int16_t add_index_precomputed(int16_t residual, uint32_t shift, int16_t ref, uint32_t ref_shift,
                                     uint16_t ref_mask) {
    const uint16_t aligned_res = static_cast<uint16_t>(static_cast<uint16_t>(residual) << shift);
    const uint16_t aligned_ref = static_cast<uint16_t>((static_cast<uint16_t>(ref) << ref_shift) & ref_mask);
    const auto sum = static_cast<int16_t>(static_cast<uint16_t>(aligned_res + aligned_ref));
    return static_cast<int16_t>(sum >> shift);
}

// Little-endian bit writer for one 128-bit block.
class BlockBits {
public:
    // Fast path for verified 1..16-bit fields within a 128-bit block.
    inline void put_small(uint64_t value, uint32_t n) {
        const uint64_t masked = value & ((uint64_t{1} << n) - 1u);
        const uint32_t idx = at_ >> 6;
        const uint32_t bit_off = at_ & 63u;
        word_[idx] |= masked << bit_off;
        if (bit_off + n > 64 && idx == 0) {
            word_[1] |= masked >> (64 - bit_off);
        }
        at_ += n;
    }
    void store(uint8_t* out) const {
        write_le(out, word_[0], 8);
        write_le(out + 8, word_[1], 8);
    }

private:
    uint64_t word_[2] = {};
    uint32_t at_ = 0;
};

void pack_bc7(const Bc7Block& b, const Bc7ControlInfo& info, uint8_t* out) {
    BlockBits w;
    w.put_small(uint64_t{1} << info.mode, static_cast<uint32_t>(info.mode) + 1u);
    const uint32_t part_bits = kBc7PartitionBits[info.mode];
    if (part_bits != 0) {
        w.put_small(info.partition, part_bits);
    }
    if (info.mode == 4 || info.mode == 5) {
        w.put_small(info.rotation, 2);
    }
    if (info.mode == 4) {
        w.put_small(info.index_select, 1);
    }
    const uint32_t endpoints = 2u * info.subsets;
    auto field = [&b](uint32_t row, uint32_t column, uint32_t bits) -> uint64_t {
        return b.rows[row][column] >> (16u - bits);
    };
    const bool pbits = info.pbits;
    for (uint32_t ch : info.order) {
        const uint32_t bits = info.prec[ch];
        if (bits == 0) {
            continue;
        }
        const uint32_t drop = (ch == 0 && pbits) ? 1u : 0u;
        const uint32_t write_bits = bits - drop;
        const uint32_t shift = 16u - bits + drop;
        for (uint32_t e = 0; e < endpoints; ++e) {
            w.put_small(b.rows[e >> 1][2u * ch + (e & 1u)] >> shift, write_bits);
        }
    }
    if (info.mode == 1) {  // one shared p-bit per subset
        const uint32_t p0 = info.prec[0];
        for (uint32_t row = 0; row < info.subsets; ++row) {
            w.put_small(field(row, 0, p0) & 1u, 1);
        }
    } else if (pbits) {
        const uint32_t p0 = info.prec[0];
        for (uint32_t e = 0; e < endpoints; ++e) {
            w.put_small(field(e >> 1, e & 1u, p0) & 1u, 1);
        }
    }
    const uint32_t anchor_mask = info.anchor_mask;
    auto put_indices = [&](uint32_t set) {
        const uint32_t bits = b.index_bits[set];
        const int16_t* const ix = b.index[set];
        for (uint32_t p = 0; p < 16; ++p) {
            w.put_small(static_cast<uint16_t>(ix[p]), bits - ((anchor_mask >> p) & 1u));
        }
    };
    if (info.mode == 4) {  // the 2-bit set comes first
        put_indices(1);
        put_indices(0);
    } else {
        put_indices(0);
        if (info.mode == 5) {
            put_indices(1);
        }
    }
    w.store(out);
}

DecodeStatus decode_bc7_stream(const Tables& t, size_t blocks, CursorFetch& fetch, uint8_t* dst) {
    LaneRunner runner(t.layouts[7]);
    std::array<Bc7Block, kHistoryBlocks> history{};
    const Bc7Block zero{};
    uint8_t chunk[kChunkBlocks * 32];
    size_t block_base = 0;
    while (block_base < blocks) {
        const size_t count = std::min(blocks - block_base, kChunkBlocks);
        if (!runner.decode_chunk_cursor(t, count, fetch, chunk)) {
            return DecodeStatus::Truncated;
        }
        for (size_t idx = 0; idx < count; ++idx) {
            const size_t i = block_base + idx;
            const uint8_t* s = chunk + idx * 32;
            const References refs = references(s, true);
            const uint32_t code = ((s[31] & 15u) << 5) | (s[30] & 31u);
            const Bc7ControlInfo& info = t.bc7_info[code];
            if (!info.valid) [[unlikely]] {
                return DecodeStatus::Corrupt;
            }
            const uint32_t subsets = info.subsets;
            const bool three = (subsets == 3);
            // Endpoint residual symbols per subset row (R0 R1 G0 G1 B0 B1 A0 A1). Three-subset blocks
            // have no alpha and use the alpha symbols for the third subset's green and blue.
            uint8_t stored[3][8];
            std::memcpy(stored[0], s + 4, 6);
            stored[0][6] = three ? uint8_t{0} : s[10];
            stored[0][7] = three ? uint8_t{0} : s[11];
            if (subsets >= 2) {
                std::memcpy(stored[1], s + 12, 6);
                stored[1][6] = three ? uint8_t{0} : s[18];
                stored[1][7] = three ? uint8_t{0} : s[19];
            }
            if (three) {
                stored[2][0] = s[20];
                stored[2][1] = s[21];
                stored[2][2] = s[10];
                stored[2][3] = s[11];
                stored[2][4] = s[18];
                stored[2][5] = s[19];
            }

            const Bc7Block& er = referenced(i, refs.endpoints, history, t.bc7_dictionary, zero);
            // Reference distance is 1..255, so history[i & 255] never aliases er or ir.
            Bc7Block& v = history[i & (kHistoryBlocks - 1)];
            v.control = info.control;
            // Subsets the reference lacks predict from its first subset.
            const uint32_t er_subsets = (er.control >> 6) & 3u;
            const uint32_t shared_rows = std::min(subsets, er_subsets);
            const uint32_t columns = info.columns;
            for (uint32_t col = 0; col < columns; ++col) {
                const uint32_t bits = info.prec[col >> 1];
                if (bits == 0) {
                    continue;
                }
                const uint32_t sh = 16u - bits;
                const auto mask = static_cast<uint16_t>(0xFFFFu << sh);
                for (uint32_t row = 0; row < subsets; ++row) {
                    const uint8_t z = stored[row][col];
                    const auto residual =
                        static_cast<uint16_t>(static_cast<uint32_t>(static_cast<uint16_t>((z >> 1) ^ (0u - (z & 1u))))
                                              << sh);
                    const uint16_t base = er.rows[row < shared_rows ? row : 0][col] & mask;
                    v.rows[row][col] = static_cast<uint16_t>(base + residual);
                }
            }
            if (columns == 6) {
                for (uint32_t row = 0; row < subsets; ++row) {
                    v.rows[row][6] = 0;
                    v.rows[row][7] = 0;
                }
            }
            const Bc7Block& ir = referenced(i, refs.indices, history, t.bc7_dictionary, zero);
            v.index_bits[0] = info.index_bits[0];
            v.index_bits[1] = info.index_bits[1];
            // Index residuals: four symbol pairs per set, each byte two signed 4-bit values on
            // alternate bits; the first three pairs give the odd bits first.
            constexpr uint32_t kSetSymbols[2][4] = {{22, 24, 26, 28}, {12, 14, 16, 20}};
            for (uint32_t set = 0; set < 2; ++set) {
                const uint32_t bits = v.index_bits[set];
                if (bits == 0) {
                    continue;
                }
                const uint32_t shift = 16u - bits;
                const uint32_t ref_bits = ir.index_bits[set];
                const bool ref_valid = (ref_bits != 0 && ref_bits <= 16u);
                const uint32_t ref_shift = ref_valid ? (16u - ref_bits) : 0u;
                const uint16_t ref_mask = ref_valid ? uint16_t{0xFFFFu} : uint16_t{0u};
                const int16_t* const ir_ix = ir.index[set];
                int16_t* const v_ix = v.index[set];
                for (uint32_t k = 0; k < 4; ++k) {
                    const uint32_t sym_base = kSetSymbols[set][k];
                    for (uint32_t half = 0; half < 2; ++half) {
                        const uint8_t byte = s[sym_base + half];
                        const int16_t even = alternate_bits_signed(byte, 0);
                        const int16_t odd = alternate_bits_signed(byte, 1);
                        const int16_t first = k < 3 ? odd : even;
                        const int16_t second = k < 3 ? even : odd;
                        const uint32_t p = 4u * k + 2u * half;
                        v_ix[p] = add_index_precomputed(first, shift, ir_ix[p], ref_shift, ref_mask);
                        v_ix[p + 1] = add_index_precomputed(second, shift, ir_ix[p + 1], ref_shift, ref_mask);
                    }
                }
            }
            pack_bc7(v, info, dst + i * 16);
        }
        block_base += count;
    }
    return DecodeStatus::Ok;
}

// ---------------------------------------------------------------------------
// BC6H
// ---------------------------------------------------------------------------

// Endpoint bits (public BC6H format) per mode 1-14: endpoint 0, then R, G, B of the others.
constexpr uint8_t kBc6Bits[15][4] = {{0, 0, 0, 0},   {10, 5, 5, 5},  {7, 6, 6, 6},    {11, 5, 4, 4},
                                     {11, 4, 5, 4},  {11, 4, 4, 5},  {9, 5, 5, 5},    {8, 6, 5, 5},
                                     {8, 5, 6, 5},   {8, 5, 5, 6},   {6, 6, 6, 6},    {10, 10, 10, 10},
                                     {11, 9, 9, 9},  {12, 8, 8, 8},  {16, 4, 4, 4}};
// The mode bits written at the start of the block: value and width, per mode 1-14.
constexpr uint8_t kBc6ModeCode[15][2] = {{0, 0},  {0, 2},  {1, 2},  {2, 5},  {6, 5},  {10, 5}, {14, 5}, {18, 5},
                                         {22, 5}, {26, 5}, {30, 5}, {3, 5},  {7, 5},  {11, 5}, {15, 5}};

// The header fields after the mode bits, in stream order (public BC6H layout), as text: a channel
// letter (r g b), an endpoint letter (w x y z), the field's bits as "hi:lo" or one bit, and "d"
// for the 5-bit partition. Modes 13 and 14 write the high base bits lowest first, as the console's
// packer does.
constexpr const char* kBc6Layout[15] = {
    "",
    "gy4 by4 bz4 rw9:0 gw9:0 bw9:0 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d",
    "gy5 gz4 gz5 rw6:0 bz0 bz1 by4 gw6:0 by5 bz2 gy4 bw6:0 bz3 bz5 bz4 rx5:0 gy3:0 gx5:0 gz3:0 bx5:0 by3:0 ry5:0 "
    "rz5:0 d",
    "rw9:0 gw9:0 bw9:0 rx4:0 rw10 gy3:0 gx3:0 gw10 bz0 gz3:0 bx3:0 bw10 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d",
    "rw9:0 gw9:0 bw9:0 rx3:0 rw10 gz4 gy3:0 gx4:0 gw10 gz3:0 bx3:0 bw10 bz1 by3:0 ry3:0 bz0 bz2 rz3:0 gy4 bz3 d",
    "rw9:0 gw9:0 bw9:0 rx3:0 rw10 by4 gy3:0 gx3:0 gw10 bz0 gz3:0 bx4:0 bw10 by3:0 ry3:0 bz1 bz2 rz3:0 bz4 bz3 d",
    "rw8:0 by4 gw8:0 gy4 bw8:0 bz4 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d",
    "rw7:0 gz4 by4 gw7:0 bz2 gy4 bw7:0 bz3 bz4 rx5:0 gy3:0 gx4:0 bz0 gz3:0 bx4:0 bz1 by3:0 ry5:0 rz5:0 d",
    "rw7:0 bz0 by4 gw7:0 gy5 gy4 bw7:0 gz5 bz4 rx4:0 gz4 gy3:0 gx5:0 gz3:0 bx4:0 bz1 by3:0 ry4:0 bz2 rz4:0 bz3 d",
    "rw7:0 bz1 by4 gw7:0 by5 gy4 bw7:0 bz5 bz4 rx4:0 gz4 gy3:0 gx4:0 bz0 gz3:0 bx5:0 by3:0 ry4:0 bz2 rz4:0 bz3 d",
    "rw5:0 gz4 bz0 bz1 by4 gw5:0 gy5 by5 bz2 gy4 bw5:0 gz5 bz3 bz5 bz4 rx5:0 gy3:0 gx5:0 gz3:0 bx5:0 by3:0 ry5:0 "
    "rz5:0 d",
    "rw9:0 gw9:0 bw9:0 rx9:0 gx9:0 bx9:0",
    "rw9:0 gw9:0 bw9:0 rx8:0 rw10 gx8:0 gw10 bx8:0 bw10",
    "rw9:0 gw9:0 bw9:0 rx7:0 rw11:10 gx7:0 gw11:10 bx7:0 bw11:10",
    "rw9:0 gw9:0 bw9:0 rx3:0 rw15:10 gx3:0 gw15:10 bx3:0 bw15:10"};

struct Bc6Run {
    uint8_t channel;  // 0 R, 1 G, 2 B, 3 partition
    uint8_t endpoint;
    uint8_t first;
    uint8_t length;
    uint8_t shift_idx;
};

constexpr size_t kMaxBc6Runs = 24;

struct Bc6RunTable {
    uint8_t count = 0;
    Bc6Run runs[kMaxBc6Runs] = {};
};

constexpr std::array<std::array<uint8_t, 4>, 15> build_bc6_shifts() {
    std::array<std::array<uint8_t, 4>, 15> out{};
    for (uint32_t m = 1; m < 15; ++m) {
        for (uint32_t k = 0; k < 4; ++k) {
            out[m][k] = static_cast<uint8_t>(16u - kBc6Bits[m][k]);
        }
    }
    return out;
}

constexpr std::array<std::array<uint8_t, 4>, 15> kBc6Shift = build_bc6_shifts();

constexpr std::array<Bc6RunTable, 15> build_bc6_runs() {
    std::array<Bc6RunTable, 15> out{};
    for (uint32_t m = 1; m < 15; ++m) {
        const char* p = kBc6Layout[m];
        Bc6RunTable& table = out[m];
        while (*p != 0) {
            if (*p == ' ') {
                ++p;
                continue;
            }
            Bc6Run run{3, 0, 0, 5, 0};
            if (*p == 'd') {
                ++p;
            } else {
                run.channel = static_cast<uint8_t>(*p == 'r' ? 0 : *p == 'g' ? 1 : 2);
                run.endpoint = static_cast<uint8_t>(p[1] == 'w' ? 0 : p[1] == 'x' ? 1 : p[1] == 'y' ? 2 : 3);
                run.shift_idx = static_cast<uint8_t>(run.endpoint == 0 ? 0 : (1 + run.channel));
                p += 2;
                uint32_t hi = 0;
                while (*p >= '0' && *p <= '9') {
                    hi = hi * 10 + static_cast<uint32_t>(*p++ - '0');
                }
                uint32_t lo = hi;
                if (*p == ':') {
                    ++p;
                    lo = 0;
                    while (*p >= '0' && *p <= '9') {
                        lo = lo * 10 + static_cast<uint32_t>(*p++ - '0');
                    }
                }
                run.first = static_cast<uint8_t>(lo);
                run.length = static_cast<uint8_t>(hi - lo + 1);
            }
            table.runs[table.count++] = run;
        }
    }
    return out;
}

constexpr std::array<Bc6RunTable, 15> kBc6Runs = build_bc6_runs();

constexpr bool verify_bc6_runs() {
    for (uint32_t m = 1; m < 15; ++m) {
        if (kBc6Runs[m].count == 0 || kBc6Runs[m].count > kMaxBc6Runs) {
            return false;
        }
        uint32_t bits = kBc6ModeCode[m][1];
        for (uint8_t k = 0; k < kBc6Runs[m].count; ++k) {
            bits += kBc6Runs[m].runs[k].length;
        }
        const uint32_t ib = m < 11 ? 3u : 4u;
        const uint32_t anchors = m < 11 ? 2u : 1u;
        bits += 16u * ib - anchors;
        if (bits != 128u) {
            return false;
        }
    }
    return true;
}
static_assert(verify_bc6_runs(), "all BC6H mode layouts must total exactly 128 bits");

inline uint32_t bc6_index_bits(uint32_t mode) {
    return mode >= 1 && mode <= 10 ? 3 : mode >= 11 && mode <= 14 ? 4 : 0;
}

// 16-bit zigzag (0, -1, 1, -2, ...) as a modular value.
inline uint16_t unzigzag16(uint16_t v) { return static_cast<uint16_t>((v >> 1) ^ (0u - (v & 1u))); }

// Two bytes' bits interleaved: `a` on the even bits of the result, `b` on the odd bits.
inline constexpr uint32_t spread_bits8(uint32_t v) {
    v &= 0xFFu;
    v = (v | (v << 4)) & 0x0F0Fu;
    v = (v | (v << 2)) & 0x3333u;
    v = (v | (v << 1)) & 0x5555u;
    return v;
}
inline constexpr uint16_t merge_bytes(uint8_t a, uint8_t b) {
    return static_cast<uint16_t>(spread_bits8(a) | (spread_bits8(b) << 1));
}

void pack_bc6(const Bc6Block& b, const uint8_t shift[4], uint8_t partition, uint8_t* out) {
    BlockBits w;
    w.put_small(kBc6ModeCode[b.mode][0], kBc6ModeCode[b.mode][1]);
    const bool two = b.mode < 11;
    const Bc6RunTable& table = kBc6Runs[b.mode];
    for (uint8_t r = 0; r < table.count; ++r) {
        const Bc6Run& run = table.runs[r];
        if (run.channel == 3) {
            w.put_small(partition, 5);
            continue;
        }
        const uint32_t sh = shift[run.shift_idx];
        const uint64_t field = static_cast<uint16_t>(b.ep[run.endpoint][run.channel] ^ 0x8000u) >> sh;
        w.put_small(field >> run.first, run.length);
    }
    const uint32_t bits = two ? 3u : 4u;
    const uint32_t anchor_mask = two ? (1u | (1u << kBc7Anchor2[partition])) : 1u;
    const int32_t bias = 1 << (bits - 1u);
    for (uint32_t p = 0; p < 16; ++p) {
        w.put_small(static_cast<uint16_t>(b.ix[p] + bias), bits - ((anchor_mask >> p) & 1u));
    }
    w.store(out);
}

DecodeStatus decode_bc6_stream(const Tables& t, size_t blocks, CursorFetch& fetch, uint8_t* dst) {
    LaneRunner runner(t.layouts[6]);
    std::array<Bc6Block, kHistoryBlocks> history{};
    Bc6Block zero;
    zero.mode = 11;
    uint8_t chunk[kChunkBlocks * 32];
    size_t block_base = 0;
    while (block_base < blocks) {
        const size_t count = std::min(blocks - block_base, kChunkBlocks);
        if (!runner.decode_chunk_cursor(t, count, fetch, chunk)) {
            return DecodeStatus::Truncated;
        }
        for (size_t idx = 0; idx < count; ++idx) {
            const size_t i = block_base + idx;
            const uint8_t* s = chunk + idx * 32;
            const References refs = references(s, true);
            const uint32_t mode = static_cast<uint8_t>(s[30] + 1u);
            if (mode < 1 || mode > 14) [[unlikely]] {
                return DecodeStatus::Corrupt;
            }
            const bool two = mode < 11;
            const uint8_t* const shift = kBc6Shift[mode].data();
            // Residuals of endpoints 0 and 1 (all modes), 2 and 3 (two-subset modes), per channel.
            uint16_t res[4][3];
            for (uint32_t c = 0; c < 3; ++c) {
                res[0][c] = unzigzag16(merge_bytes(s[4 + 2 * c], s[5 + 2 * c]));
                res[1][c] = unzigzag16(merge_bytes(s[10 + 2 * c], s[11 + 2 * c]));
                if (two) {
                    res[2][c] = unzigzag16(s[16 + 2 * c]);
                    res[3][c] = unzigzag16(s[17 + 2 * c]);
                }
            }
            const Bc6Block& er = referenced(i, refs.endpoints, history, t.bc6_dictionary, zero);
            // Reference distance is 1..255, so history[i & 255] never aliases er or ir.
            Bc6Block& v = history[i & (kHistoryBlocks - 1)];
            v.mode = static_cast<uint8_t>(mode);
            // Reference plus residual at the channel's precision (the reference is cut after the sum).
            const uint32_t ep_count = two ? 4u : 2u;
            for (uint32_t k = 0; k < ep_count; ++k) {
                for (uint32_t c = 0; c < 3; ++c) {
                    const uint32_t sh = k == 0 ? shift[0] : shift[1 + c];
                    const auto mask = static_cast<uint16_t>(0xFFFFu << sh);
                    const auto delta = static_cast<uint16_t>(static_cast<uint32_t>(res[k][c]) << sh);
                    v.ep[k][c] = static_cast<uint16_t>(er.ep[k][c] + delta) & mask;
                }
            }
            if (!two) {
                // A one-subset block leaves endpoints 2 and 3 as endpoint 0 re-expressed at the delta
                // precision and endpoint 1 again, for later blocks to predict from.
                for (uint32_t c = 0; c < 3; ++c) {
                    v.ep[2][c] = static_cast<uint16_t>((v.ep[0][c] >> shift[0]) << shift[1]);
                    v.ep[3][c] = v.ep[1][c];
                }
            }
            const Bc6Block& ir = referenced(i, refs.indices, history, t.bc6_dictionary, zero);
            const uint32_t bits = two ? 3u : 4u;
            const uint32_t shift_ix = 16u - bits;
            const uint32_t ref_bits = bc6_index_bits(ir.mode);
            const bool ref_valid = (ref_bits != 0 && ref_bits <= 16u);
            const uint32_t ref_shift = ref_valid ? (16u - ref_bits) : 0u;
            const uint16_t ref_mask = ref_valid ? uint16_t{0xFFFFu} : uint16_t{0u};
            for (uint32_t k = 0; k < 8; ++k) {
                const uint8_t byte = s[22 + k];
                const int16_t even = alternate_bits_signed(byte, 0);
                const int16_t odd = alternate_bits_signed(byte, 1);
                const int16_t first = k < 6 ? odd : even;
                const int16_t second = k < 6 ? even : odd;
                v.ix[2 * k] = add_index_precomputed(first, shift_ix, ir.ix[2 * k], ref_shift, ref_mask);
                v.ix[2 * k + 1] = add_index_precomputed(second, shift_ix, ir.ix[2 * k + 1], ref_shift, ref_mask);
            }
            pack_bc6(v, shift, s[31] & 31u, dst + i * 16);
        }
        block_base += count;
    }
    return DecodeStatus::Ok;
}

std::shared_mutex g_tables_mutex;
std::shared_ptr<const Tables> g_tables;

}  // namespace

DecodeStatus decode(const Tables& t, uint32_t bc, const uint8_t* src, size_t src_size, uint8_t* dst,
                    size_t dst_size) {
    if (!supports(t, bc)) {
        return DecodeStatus::Unsupported;
    }
    const size_t bytes = block_bytes(bc);
    if (dst == nullptr || dst_size == 0 || dst_size % bytes != 0) {
        return DecodeStatus::BadSize;
    }
    if (src == nullptr && src_size > 0) {
        return DecodeStatus::Truncated;
    }
    const size_t blocks = dst_size / bytes;
    const LaneLayout& layout = t.layouts[bc];
    if (blocks == 0 || blocks > std::numeric_limits<size_t>::max() / layout.per_block) {
        return DecodeStatus::BadSize;
    }
    CursorFetch fetch{src, src != nullptr ? src + src_size : nullptr};
    if (bc == 7) {
        return decode_bc7_stream(t, blocks, fetch, dst);
    }
    if (bc == 6) {
        return decode_bc6_stream(t, blocks, fetch, dst);
    }
    return decode_plain_stream(t, bc, blocks, fetch, dst);
}

bool decode_lanes(const Tables& t, uint32_t bc, size_t blocks, FetchByte fetch, void* context, uint8_t* records) {
    if (bc >= kFormats || !t.layouts[bc].present || fetch == nullptr || blocks == 0 || records == nullptr) {
        return false;
    }
    const LaneLayout& layout = t.layouts[bc];
    const size_t record_size = static_cast<size_t>(layout.lanes) * layout.per_block;
    if (layout.per_block == 0 || record_size == 0 || blocks > std::numeric_limits<size_t>::max() / layout.per_block ||
        blocks > std::numeric_limits<size_t>::max() / record_size) {
        return false;
    }
    auto adapter = [fetch, context](size_t lane, uint8_t* byte) { return fetch(context, lane, byte); };
    LaneRunner runner(layout);
    return runner.decode_chunk(t, blocks, adapter, records);
}

bool load_tables_file(const std::string& path, std::string* error) {
    std::string scratch;
    std::string& why = error != nullptr ? *error : scratch;
#ifdef _MSC_VER
    std::FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "rb") != 0) {
        f = nullptr;
    }
#else
    std::FILE* f = std::fopen(path.c_str(), "rb");
#endif
    if (f == nullptr) {
        why = "cannot open " + path;
        return false;
    }
    constexpr size_t kMaxTableFileBytes = 64u << 20;
    std::vector<uint8_t> bytes;
    if (std::fseek(f, 0, SEEK_END) == 0) {
        const long sz = std::ftell(f);
        if (sz > 0) {
            const size_t usize = static_cast<size_t>(sz);
            if (usize > kMaxTableFileBytes) {
                std::fclose(f);
                why = path + ": table file exceeds maximum size of 64 MiB";
                return false;
            }
            bytes.reserve(usize);
        }
        std::fseek(f, 0, SEEK_SET);
    }
    uint8_t chunk[65536];
    size_t n = 0;
    while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) {
        if (n > kMaxTableFileBytes - bytes.size()) {
            std::fclose(f);
            why = path + ": table file exceeds maximum size of 64 MiB";
            return false;
        }
        bytes.insert(bytes.end(), chunk, chunk + n);
    }
    if (std::ferror(f) != 0) {
        std::fclose(f);
        why = path + ": read error";
        return false;
    }
    std::fclose(f);
    std::shared_ptr<const Tables> tables = parse_tables(bytes.data(), bytes.size(), &why);
    if (!tables) {
        why = path + ": " + why;
        return false;
    }
    set_active_tables(std::move(tables));
    return true;
}

bool load_tables_from_memory(const uint8_t* data, size_t size, std::string* error) {
    std::string scratch;
    std::string& why = error != nullptr ? *error : scratch;
    std::shared_ptr<const Tables> tables = parse_tables(data, size, &why);
    if (!tables) {
        return false;
    }
    set_active_tables(std::move(tables));
    return true;
}

void set_active_tables(std::shared_ptr<const Tables> tables) {
    std::unique_lock<std::shared_mutex> lock(g_tables_mutex);
    g_tables = std::move(tables);
}

std::shared_ptr<const Tables> active_tables() {
    std::shared_lock<std::shared_mutex> lock(g_tables_mutex);
    return g_tables;
}

}  // namespace playgta6::os::bcpack
