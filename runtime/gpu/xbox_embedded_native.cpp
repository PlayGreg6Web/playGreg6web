#include "gpu/xbox_embedded_native.h"

#include <bit>
#include <cstring>

#include "os/xbox_scarlett_guest.h"

namespace playgta6::gpu::d3d12_guest::xbox {

namespace {

constexpr uint32_t kDxbcMagic = 0x43425844u;  // "DXBC"
constexpr uint32_t kDxilPart = 0x4C495844u;   // "DXIL"
constexpr uint32_t kXdatMagic = 0x54414458u;  // "XDAT"
constexpr uint32_t kXbchMagic = 0x48434258u;  // "XBCH"
constexpr uint32_t kFssmMagic = 0x4D535346u;  // "FSSM"
constexpr size_t kXdatOffset = 0x18;
constexpr uint32_t kMaxXdatEntries = 64;
constexpr uint32_t kKindNative = 0x0d;
constexpr uint32_t kXbchVersion = 3;
constexpr size_t kXbchHeader = 0x18;
constexpr uint32_t kFssmVersion = 0x101;
constexpr size_t kFssmHeader = 0x10;
constexpr uint64_t kGraphicsSlots = 6;
constexpr uint64_t kAbsent = 0xDEADBEEFDEADBEEFull;
constexpr uint64_t kRecordBytes = 0x54;
constexpr uint64_t kMaxUnpacked = 16u << 20;
constexpr size_t kPsPatchSize = 0x148;
constexpr size_t kPsPatches = 0x14c;
constexpr size_t kPatchVariantDwords = 10;
constexpr size_t kPatchFull = 9;
constexpr size_t kPatchBytes = 4 + 10 * kPatchVariantDwords * 4;
constexpr size_t kMrts = 8;

struct Slot {
    EmbeddedStage stage;
    size_t at;
};
constexpr Slot kSlots[] = {{EmbeddedStage::Ls, 0x08}, {EmbeddedStage::Hs, 0x10}, {EmbeddedStage::Es, 0x18},
                           {EmbeddedStage::Gs, 0x20}, {EmbeddedStage::Vs, 0x28}, {EmbeddedStage::Ps, 0x30},
                           {EmbeddedStage::Ms, 0x48}, {EmbeddedStage::Cs, 0x60}};
// Unmapped FSSM header slots checked non-destructively for embedded amplification (AS) programs;
// on RDNA2 an AS container may also store its compute-hardware program in the CS slot (0x60).
constexpr size_t kAsCandidateSlots[] = {0x50, 0x40, 0x58, 0x38};

inline bool in(size_t len, uint64_t at, uint64_t n) {
    return at <= len && n <= len - at;
}

inline uint32_t u32(const uint8_t* p, size_t at) {
    if constexpr (std::endian::native == std::endian::little) {
        uint32_t v;
        std::memcpy(&v, p + at, 4);
        return v;
    } else {
        const uint8_t* q = p + at;
        return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) |
               (static_cast<uint32_t>(q[2]) << 16) | (static_cast<uint32_t>(q[3]) << 24);
    }
}

inline uint64_t u64(const uint8_t* p, size_t at) {
    if constexpr (std::endian::native == std::endian::little) {
        uint64_t v;
        std::memcpy(&v, p + at, 8);
        return v;
    } else {
        return static_cast<uint64_t>(u32(p, at)) | (static_cast<uint64_t>(u32(p, at + 4)) << 32);
    }
}

bool programs_of(const std::vector<uint8_t>& fssm, std::vector<EmbeddedProgram>* out, std::string* error) {
    auto fail = [&](const char* m) {
        if (error != nullptr) {
            *error = m;
        }
        return false;
    };
    if (fssm.size() < kFssmHeader + 0x68 || u32(fssm.data(), 0) != kFssmMagic) {
        return fail("native blob lacks FSSM magic");
    }
    if (u32(fssm.data(), 4) != kFssmVersion) {
        return fail("unknown FSSM version");
    }
    const uint8_t* pl = fssm.data() + kFssmHeader;
    const size_t len = fssm.size() - kFssmHeader;
    if (u64(fssm.data(), 8) != len) {
        return fail("FSSM payload size disagrees");
    }
    if (u64(pl, 0) != kGraphicsSlots) {
        return fail("unexpected FSSM slot count");
    }
    size_t present = 0;
    for (const Slot& s : kSlots) {
        if (u64(pl, s.at) != kAbsent) {
            ++present;
        }
    }
    for (size_t at : kAsCandidateSlots) {
        if (u64(pl, at) != kAbsent) {
            ++present;
        }
    }
    if (present == 0) {
        return true;
    }
    out->reserve(out->size() + present);
    for (const Slot& s : kSlots) {
        const uint64_t start = u64(pl, s.at);
        if (start == kAbsent) {
            continue;
        }
        if (!in(len, start, kRecordBytes)) {
            return fail("FSSM record out of bounds");
        }
        const size_t start_off = static_cast<size_t>(start);
        const uint64_t code_at = u64(pl, start_off);
        const uint64_t code_size = u64(pl, start_off + 8);
        if (code_size == 0 || (code_size & 3u) != 0 || !in(len, code_at, code_size)) {
            return fail("native code out of bounds");
        }
        const size_t code_off = static_cast<size_t>(code_at);
        const size_t code_bytes = static_cast<size_t>(code_size);
        EmbeddedProgram p;
        p.stage = s.stage;
        p.code.assign(pl + code_off, pl + code_off + code_bytes);
        if (s.stage == EmbeddedStage::Ps) {
            const uint64_t e = start + kRecordBytes;
            if (!in(len, e, kPsPatches + kMrts * kPatchBytes)) {
                return fail("pixel stage data out of bounds");
            }
            const size_t e_off = static_cast<size_t>(e);
            const uint32_t dwords = u32(pl, e_off + kPsPatchSize);
            if (dwords > kPatchVariantDwords) {
                return fail("implausible export patch size");
            }
            const size_t patch_bytes = size_t{dwords} * 4;
            for (size_t mrt = 0; mrt < kMrts; ++mrt) {
                const size_t at = e_off + kPsPatches + mrt * kPatchBytes;
                const uint32_t offset = u32(pl, at);
                if (offset == 0xFFFFFFFFu) {
                    continue;
                }
                if ((uint64_t{offset} + dwords) * 4 > code_size) {
                    return fail("export patch outside the code");
                }
                if (patch_bytes != 0) {
                    std::memcpy(p.code.data() + size_t{offset} * 4,
                                pl + at + 4 + kPatchFull * kPatchVariantDwords * 4, patch_bytes);
                }
            }
        }
        out->push_back(std::move(p));
    }
    for (size_t at : kAsCandidateSlots) {
        const uint64_t start = u64(pl, at);
        if (start == kAbsent || start < 0x68 || !in(len, start, kRecordBytes)) {
            continue;
        }
        const size_t start_off = static_cast<size_t>(start);
        const uint64_t code_at = u64(pl, start_off);
        const uint64_t code_size = u64(pl, start_off + 8);
        if (code_size == 0 || (code_size & 3u) != 0 || code_at < 0x68 || !in(len, code_at, code_size)) {
            continue;
        }
        EmbeddedProgram p;
        p.stage = EmbeddedStage::As;
        p.code.assign(pl + static_cast<size_t>(code_at),
                      pl + static_cast<size_t>(code_at) + static_cast<size_t>(code_size));
        out->push_back(std::move(p));
        break;
    }
    return true;
}

}  // namespace

bool extract_embedded_native(const uint8_t* c, size_t n, EmbeddedNative* out, std::string* error) {
    auto fail = [&](const char* m) {
        if (error != nullptr) {
            *error = m;
        }
        return false;
    };
    if (out == nullptr) {
        return fail("null output");
    }
    *out = EmbeddedNative{};
    if (c == nullptr || n < 32 || u32(c, 0) != kDxbcMagic) {
        return true;
    }
    const uint32_t parts = u32(c, 28);
    if (parts > 64 || !in(n, 32, uint64_t{parts} * 4)) {
        return true;
    }
    const uint8_t* d = nullptr;
    size_t dn = 0;
    for (uint32_t i = 0; i < parts; ++i) {
        const uint32_t off = u32(c, 32 + size_t{i} * 4);
        if (!in(n, off, 8)) {
            return true;
        }
        const uint32_t size = u32(c, size_t{off} + 4);
        if (u32(c, off) == kDxilPart && in(n, uint64_t{off} + 8, size)) {
            d = c + off + 8;
            dn = size;
            break;
        }
    }
    if (d == nullptr || dn < kXdatOffset + 12 || u32(d, kXdatOffset) != kXdatMagic) {
        return true;
    }
    const uint32_t count = u32(d, kXdatOffset + 4);
    if (count > kMaxXdatEntries || !in(dn, kXdatOffset + 12, uint64_t{count} * 12)) {
        return fail("implausible XDAT entry count");
    }
    std::vector<uint8_t> scratch;
    for (uint32_t i = 0; i < count; ++i) {
        const size_t at = kXdatOffset + 12 + 12 * size_t{i};
        if (u32(d, at) != kKindNative) {
            continue;
        }
        const uint32_t off = u32(d, at + 4);
        const uint32_t size = u32(d, at + 8);
        if (!in(dn, off, size) || size < kXbchHeader || u32(d, off) != kXbchMagic) {
            return fail("native XDAT entry lacks XBCH");
        }
        const uint8_t* blob = d + off;
        if (u32(blob, 4) != kXbchVersion) {
            return fail("unknown XBCH version");
        }
        const uint64_t packed = u64(blob, 8);
        const uint64_t unpacked = u64(blob, 16);
        if (unpacked > kMaxUnpacked || !in(size, kXbchHeader, packed)) {
            return fail("implausible XBCH sizes");
        }
        scratch.resize(static_cast<size_t>(unpacked));
        size_t produced = 0;
        namespace g = playgta6::os::scarlett::guest_api;
        if (g::inflate_stream(blob + kXbchHeader, static_cast<size_t>(packed), scratch.data(), scratch.size(),
                              &produced) != g::InflateStatus::Ok ||
            produced != scratch.size()) {
            return fail("XBCH stream does not inflate to its stated size");
        }
        if (!programs_of(scratch, &out->programs, error)) {
            return false;
        }
        if (out->fssm.empty()) {
            out->fssm = std::move(scratch);
            scratch.clear();
        }
    }
    return true;
}

const EmbeddedProgram* find_embedded(const EmbeddedNative& native, EmbeddedStage stage) {
    for (const EmbeddedProgram& p : native.programs) {
        if (p.stage == stage) {
            return &p;
        }
    }
    // Amplification shaders run on the RDNA2 compute stage; when a standalone AS container carries
    // its native program in the CS slot (0x60), expose it under EmbeddedStage::As.
    if (stage == EmbeddedStage::As && native.programs.size() == 1 &&
        native.programs[0].stage == EmbeddedStage::Cs) {
        return &native.programs[0];
    }
    return nullptr;
}

bool parse_fssm_stage_params(const uint8_t* fssm, size_t size, EmbeddedStage stage, FssmStageParam* out,
                             uint32_t max_out, uint32_t* out_count) noexcept {
    if (out_count != nullptr) {
        *out_count = 0;
    }
    if (fssm == nullptr || out == nullptr || max_out == 0 || size < kFssmHeader + 0x68 ||
        u32(fssm, 0) != kFssmMagic || u32(fssm, 4) != kFssmVersion) {
        return false;
    }
    const uint8_t* pl = fssm + kFssmHeader;
    const size_t len = size - kFssmHeader;
    if (u64(fssm, 8) != len || u64(pl, 0) != kGraphicsSlots) {
        return false;
    }
    size_t slot_off = 0;
    bool is_ps = false;
    if (stage == EmbeddedStage::Vs) {
        slot_off = 0x28;
    } else if (stage == EmbeddedStage::Ms) {
        slot_off = 0x48;
    } else if (stage == EmbeddedStage::Ps) {
        slot_off = 0x30;
        is_ps = true;
    } else {
        return false;
    }
    const uint64_t rec = u64(pl, slot_off);
    if (rec == kAbsent || !in(len, rec, kRecordBytes)) {
        return false;
    }
    const uint64_t ext = rec + kRecordBytes;
    uint32_t written = 0;
    if (!is_ps) {
        if (!in(len, ext, 0x18cu)) {
            return false;
        }
        const uint32_t cnt = std::min<uint32_t>(u32(pl, static_cast<size_t>(ext) + 0x188u), 32u);
        if (!in(len, ext + 0xc8u, uint64_t{cnt} * 6u)) {
            return false;
        }
        const uint8_t* tbl = pl + static_cast<size_t>(ext) + 0xc8u;
        for (uint32_t i = 0; i < cnt && written < max_out; ++i) {
            const uint8_t* e = tbl + size_t{i} * 6u;
            if (e[0] == 0) {
                continue;
            }
            out[written++] = FssmStageParam{e[1], e[2]};
        }
    } else {
        if (!in(len, ext, 0x128u)) {
            return false;
        }
        const uint32_t cnt = std::min<uint32_t>(u32(pl, static_cast<size_t>(ext) + 0x124u), 32u);
        if (!in(len, ext + 0x24u, uint64_t{cnt} * 8u)) {
            return false;
        }
        const uint8_t* tbl = pl + static_cast<size_t>(ext) + 0x24u;
        for (uint32_t i = 0; i < cnt && written < max_out; ++i) {
            const uint8_t* e = tbl + size_t{i} * 8u;
            if (e[0] == 0 || (e[2] & 0x0Fu) == 0) {
                continue;
            }
            out[written++] = FssmStageParam{e[1], e[3]};
        }
    }
    if (out_count != nullptr) {
        *out_count = written;
    }
    return written > 0;
}

}  // namespace playgta6::gpu::d3d12_guest::xbox
