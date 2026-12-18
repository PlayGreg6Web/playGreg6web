#include "gpu/cube_array_heap.h"
#include "gpu/tex_bank_heap.h"
#include "gpu/descriptor_heap.h"
#include "gpu/buffer_view_format.h"
#include "gpu/cbv_slot_read.h"
#include "gpu/dyn_index_join.h"

#include <algorithm>
#include <bit>
#include <iterator>
#include <cstring>
#include <atomic>
#include <limits>
#include <new>

#include "os/host_memory.h"

namespace playgta6::gpu::d3d12_state {

namespace {

constexpr uint32_t kCpuTag = 0x40000000u;
constexpr uint32_t kGpuTag = 0x80000000u;
constexpr uint32_t kTagMask = 0xc0000000u;
constexpr uint32_t kSlotMask = 0xffffu;
constexpr uint32_t kSlotGenerationMask = 0x3fffu;

struct Fnv64 {
    uint64_t h = 0xcbf29ce484222325ull;
    void byte(uint8_t b) noexcept {
        h ^= b;
        h *= 0x100000001b3ull;
    }
    void u32(uint32_t v) noexcept {
        for (int i = 0; i < 4; ++i) {
            byte(static_cast<uint8_t>(v >> (8 * i)));
        }
    }
    void u64(uint64_t v) noexcept {
        u32(static_cast<uint32_t>(v));
        u32(static_cast<uint32_t>(v >> 32));
    }
    void f32(float v) noexcept { u32(std::bit_cast<uint32_t>(v)); }
};

bool is_sampler_heap(DescriptorHeapType type) noexcept {
    return type == DescriptorHeapType::Sampler;
}

bool valid_heap_type(DescriptorHeapType type) noexcept {
    return static_cast<uint32_t>(type) < kDescriptorHeapTypeCount;
}

uint32_t increment_shift(uint32_t inc) noexcept {
    return inc == 16u ? 4u : 5u;
}

uint16_t clamp_u16(uint32_t v) noexcept {
    return static_cast<uint16_t>(std::min<uint32_t>(v, 0xffffu));
}

std::atomic<uint64_t> g_handle_out_of_range{0};

Status note_out_of_range() noexcept {
    g_handle_out_of_range.fetch_add(1, std::memory_order_relaxed);
    return Status::HandleOutOfRange;
}

}  // namespace

uint64_t handle_out_of_range_count() noexcept { return g_handle_out_of_range.load(std::memory_order_relaxed); }

const char* status_name(Status status) noexcept {
    switch (status) {
    case Status::Ok: return "Ok";
    case Status::InvalidArgument: return "InvalidArgument";
    case Status::InvalidHandle: return "InvalidHandle";
    case Status::StaleHandle: return "StaleHandle";
    case Status::HandleOutOfRange: return "HandleOutOfRange";
    case Status::MisalignedHandle: return "MisalignedHandle";
    case Status::WrongHeapType: return "WrongHeapType";
    case Status::HeapNotShaderVisible: return "HeapNotShaderVisible";
    case Status::HeapNotBound: return "HeapNotBound";
    case Status::TooManyHeaps: return "TooManyHeaps";
    case Status::CountMismatch: return "CountMismatch";
    case Status::InvalidRootParameterIndex: return "InvalidRootParameterIndex";
    case Status::RootParameterTypeMismatch: return "RootParameterTypeMismatch";
    case Status::RootSignatureNotSet: return "RootSignatureNotSet";
    case Status::RootArgumentNotSet: return "RootArgumentNotSet";
    case Status::ConstantsOutOfRange: return "ConstantsOutOfRange";
    case Status::UnsupportedVersion: return "UnsupportedVersion";
    case Status::InvalidParameterType: return "InvalidParameterType";
    case Status::InvalidShaderVisibility: return "InvalidShaderVisibility";
    case Status::InvalidRangeType: return "InvalidRangeType";
    case Status::EmptyDescriptorTable: return "EmptyDescriptorTable";
    case Status::ZeroDescriptorRange: return "ZeroDescriptorRange";
    case Status::MixedSamplerTable: return "MixedSamplerTable";
    case Status::AppendAfterUnboundedRange: return "AppendAfterUnboundedRange";
    case Status::DescriptorOffsetOverflow: return "DescriptorOffsetOverflow";
    case Status::RegisterOverlap: return "RegisterOverlap";
    case Status::RootSignatureTooLarge: return "RootSignatureTooLarge";
    case Status::TooManyStaticSamplers: return "TooManyStaticSamplers";
    case Status::BlobTruncated: return "BlobTruncated";
    case Status::BlobBadMagic: return "BlobBadMagic";
    case Status::BlobMissingRootSignaturePart: return "BlobMissingRootSignaturePart";
    case Status::BlobOffsetOutOfBounds: return "BlobOffsetOutOfBounds";
    case Status::UnknownResource: return "UnknownResource";
    case Status::ResourceAlreadyRegistered: return "ResourceAlreadyRegistered";
    }
    return "Unknown";
}

// ===========================================================================
// DescriptorHeap
// ===========================================================================

namespace {

const ViewDescriptor kEmptyView{};
const SamplerDescriptor kEmptySampler{};

void stamp_block_atomic(std::atomic<uint64_t>& block, uint64_t gen) noexcept {
    uint64_t current = block.load(std::memory_order_relaxed);
    while (current < gen &&
           !block.compare_exchange_weak(current, gen, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

template <typename PageT>
PageT* ensure_page(std::atomic<PageT*>& slot, std::atomic<uint32_t>& allocated_pages) noexcept {
    PageT* page = slot.load(std::memory_order_acquire);
    if (page != nullptr) {
        return page;
    }
    std::unique_ptr<PageT> candidate(new (std::nothrow) PageT());
    if (!candidate) {
        return nullptr;
    }
    PageT* expected = nullptr;
    if (slot.compare_exchange_strong(
            expected, candidate.get(), std::memory_order_acq_rel, std::memory_order_acquire)) {
        PageT* published = candidate.release();
        allocated_pages.fetch_add(1, std::memory_order_relaxed);
        os::host_memory_add_owner_bytes(os::HostOwner::kDescriptorMirrors, static_cast<int64_t>(sizeof(PageT)));
        return published;
    }
    return expected;
}

template <typename Descriptor, typename PageT>
void read_batch_pages(
    const std::atomic<PageT*>* src_pages,
    uint32_t src_index,
    Descriptor* out,
    uint32_t count,
    const Descriptor& empty_record) noexcept {
    uint32_t offset = 0;
    while (offset < count) {
        const uint32_t si = src_index + offset;
        const uint32_t sp = si >> kDescriptorPageShift;
        const uint32_t soff = si & kDescriptorPageMask;
        const uint32_t chunk = std::min(count - offset, kDescriptorPageSize - soff);
        const PageT* spage = src_pages[sp].load(std::memory_order_acquire);
        if (spage == nullptr) {
            std::fill_n(out + offset, chunk, empty_record);
        } else {
            std::memcpy(out + offset, &spage->slots[soff], static_cast<size_t>(chunk) * sizeof(Descriptor));
        }
        offset += chunk;
    }
}

template <typename Descriptor, typename PageT>
bool copy_range_pages(
    std::atomic<PageT*>* dst_pages,
    const std::atomic<PageT*>* src_pages,
    uint32_t dst_index,
    uint32_t src_index,
    uint32_t count,
    bool backward,
    const Descriptor& empty_record,
    std::atomic<uint32_t>& dst_allocated_pages,
    std::atomic<uint64_t>& dst_generation) noexcept {
    uint64_t gen = 0;
    PageT* last_page = nullptr;
    uint32_t last_block_in_page = 0xffffffffu;
    auto flush_block = [&]() noexcept {
        if (last_page != nullptr) {
            stamp_block_atomic(last_page->block_generations[last_block_in_page], gen);
            last_page = nullptr;
            last_block_in_page = 0xffffffffu;
        }
    };
    auto mark_changed = [&](PageT* page, uint32_t slot_in_page) noexcept {
        if (gen == 0) {
            gen = dst_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        page->slot_generations[slot_in_page].store(gen, std::memory_order_release);
        const uint32_t b = slot_in_page / kGenerationBlockSize;
        if (page != last_page || b != last_block_in_page) {
            flush_block();
            last_page = page;
            last_block_in_page = b;
        }
    };

    if (backward) {
        uint32_t remaining = count;
        while (remaining > 0) {
            const uint32_t di_last = dst_index + remaining - 1u;
            const uint32_t si_last = src_index + remaining - 1u;
            const uint32_t dp = di_last >> kDescriptorPageShift;
            const uint32_t doff_last = di_last & kDescriptorPageMask;
            const uint32_t sp = si_last >> kDescriptorPageShift;
            const uint32_t soff_last = si_last & kDescriptorPageMask;
            const uint32_t chunk = std::min({remaining, doff_last + 1u, soff_last + 1u});
            const PageT* spage = src_pages[sp].load(std::memory_order_acquire);
            PageT* dpage = dst_pages[dp].load(std::memory_order_acquire);
            if (spage == nullptr && dpage == nullptr) {
                remaining -= chunk;
                continue;
            }
            if (spage == nullptr) {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t dslot = doff_last - k;
                    if (std::memcmp(&dpage->slots[dslot], &empty_record, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = empty_record;
                        mark_changed(dpage, dslot);
                    }
                }
            } else if (dpage == nullptr) {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const Descriptor& srec = spage->slots[soff_last - k];
                    if (dpage == nullptr) {
                        if (std::memcmp(&srec, &empty_record, sizeof(Descriptor)) == 0) {
                            continue;
                        }
                        dpage = ensure_page(dst_pages[dp], dst_allocated_pages);
                        if (dpage == nullptr) {
                            flush_block();
                            return gen != 0;
                        }
                    }
                    const uint32_t dslot = doff_last - k;
                    if (std::memcmp(&dpage->slots[dslot], &srec, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = srec;
                        mark_changed(dpage, dslot);
                    }
                }
            } else {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t dslot = doff_last - k;
                    const Descriptor& srec = spage->slots[soff_last - k];
                    if (std::memcmp(&dpage->slots[dslot], &srec, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = srec;
                        mark_changed(dpage, dslot);
                    }
                }
            }
            remaining -= chunk;
        }
    } else {
        uint32_t offset = 0;
        while (offset < count) {
            const uint32_t di = dst_index + offset;
            const uint32_t si = src_index + offset;
            const uint32_t dp = di >> kDescriptorPageShift;
            const uint32_t doff = di & kDescriptorPageMask;
            const uint32_t sp = si >> kDescriptorPageShift;
            const uint32_t soff = si & kDescriptorPageMask;
            const uint32_t chunk = std::min({count - offset, kDescriptorPageSize - doff, kDescriptorPageSize - soff});
            const PageT* spage = src_pages[sp].load(std::memory_order_acquire);
            PageT* dpage = dst_pages[dp].load(std::memory_order_acquire);
            if (spage == nullptr && dpage == nullptr) {
                offset += chunk;
                continue;
            }
            if (spage == nullptr) {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t dslot = doff + k;
                    if (std::memcmp(&dpage->slots[dslot], &empty_record, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = empty_record;
                        mark_changed(dpage, dslot);
                    }
                }
            } else if (dpage == nullptr) {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const Descriptor& srec = spage->slots[soff + k];
                    if (dpage == nullptr) {
                        if (std::memcmp(&srec, &empty_record, sizeof(Descriptor)) == 0) {
                            continue;
                        }
                        dpage = ensure_page(dst_pages[dp], dst_allocated_pages);
                        if (dpage == nullptr) {
                            flush_block();
                            return gen != 0;
                        }
                    }
                    const uint32_t dslot = doff + k;
                    if (std::memcmp(&dpage->slots[dslot], &srec, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = srec;
                        mark_changed(dpage, dslot);
                    }
                }
            } else {
                for (uint32_t k = 0; k < chunk; ++k) {
                    const uint32_t dslot = doff + k;
                    const Descriptor& srec = spage->slots[soff + k];
                    if (std::memcmp(&dpage->slots[dslot], &srec, sizeof(Descriptor)) != 0) {
                        dpage->slots[dslot] = srec;
                        mark_changed(dpage, dslot);
                    }
                }
            }
            offset += chunk;
        }
    }

    if (last_page != nullptr) {
        flush_block();
        return true;
    }
    return false;
}

template <typename Descriptor, typename PageT>
bool write_batch_pages(
    std::atomic<PageT*>* dst_pages,
    uint32_t dst_index,
    const Descriptor* records,
    uint32_t count,
    const Descriptor& empty_record,
    std::atomic<uint32_t>& dst_allocated_pages,
    std::atomic<uint64_t>& dst_generation) noexcept {
    if (count == 0 || records == nullptr) {
        return false;
    }
    uint64_t gen = 0;
    PageT* last_page = nullptr;
    uint32_t last_block_in_page = 0xffffffffu;
    auto flush_block = [&]() noexcept {
        if (last_page != nullptr) {
            stamp_block_atomic(last_page->block_generations[last_block_in_page], gen);
            last_page = nullptr;
            last_block_in_page = 0xffffffffu;
        }
    };
    auto mark_changed = [&](PageT* page, uint32_t slot_in_page) noexcept {
        if (gen == 0) {
            gen = dst_generation.fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        page->slot_generations[slot_in_page].store(gen, std::memory_order_release);
        const uint32_t b = slot_in_page / kGenerationBlockSize;
        if (page != last_page || b != last_block_in_page) {
            flush_block();
            last_page = page;
            last_block_in_page = b;
        }
    };

    uint32_t offset = 0;
    while (offset < count) {
        const uint32_t di = dst_index + offset;
        const uint32_t dp = di >> kDescriptorPageShift;
        const uint32_t doff = di & kDescriptorPageMask;
        const uint32_t chunk = std::min(count - offset, kDescriptorPageSize - doff);
        PageT* dpage = dst_pages[dp].load(std::memory_order_acquire);
        for (uint32_t k = 0; k < chunk; ++k) {
            const Descriptor& rec = records[offset + k];
            const uint32_t dslot = doff + k;
            if (dpage == nullptr) {
                if (std::memcmp(&rec, &empty_record, sizeof(Descriptor)) == 0) {
                    continue;
                }
                dpage = ensure_page(dst_pages[dp], dst_allocated_pages);
                if (dpage == nullptr) {
                    flush_block();
                    return gen != 0;
                }
            }
            if (std::memcmp(&dpage->slots[dslot], &rec, sizeof(Descriptor)) != 0) {
                dpage->slots[dslot] = rec;
                mark_changed(dpage, dslot);
            }
        }
        offset += chunk;
    }
    if (last_page != nullptr) {
        flush_block();
        return true;
    }
    return false;
}

}  // namespace

DescriptorHeap::DescriptorHeap(const DescriptorHeapDesc& desc, uint32_t serial)
    : desc_(desc),
      serial_(serial),
      page_count_((desc.num_descriptors + kDescriptorPageSize - 1u) >> kDescriptorPageShift) {
    if (is_sampler_heap(desc.type)) {
        sampler_pages_ = std::make_unique<std::atomic<SamplerPage*>[]>(page_count_);
        for (uint32_t p = 0; p < page_count_; ++p) {
            sampler_pages_[p].store(nullptr, std::memory_order_relaxed);
        }
    } else {
        view_pages_ = std::make_unique<std::atomic<ViewPage*>[]>(page_count_);
        for (uint32_t p = 0; p < page_count_; ++p) {
            view_pages_[p].store(nullptr, std::memory_order_relaxed);
        }
    }
    os::host_memory_add_owner_bytes(os::HostOwner::kDescriptorMirrors, static_cast<int64_t>(mirror_bytes()));
}

DescriptorHeap::~DescriptorHeap() {
    const uint64_t total_bytes = mirror_bytes();
    if (sampler_pages_) {
        for (uint32_t p = 0; p < page_count_; ++p) {
            delete sampler_pages_[p].load(std::memory_order_relaxed);
        }
    }
    if (view_pages_) {
        for (uint32_t p = 0; p < page_count_; ++p) {
            delete view_pages_[p].load(std::memory_order_relaxed);
        }
    }
    os::host_memory_add_owner_bytes(os::HostOwner::kDescriptorMirrors, -static_cast<int64_t>(total_bytes));
}

uint64_t DescriptorHeap::mirror_bytes() const noexcept {
    const bool samplers = is_sampler_heap(desc_.type);
    const uint64_t table_entry_bytes =
        samplers ? sizeof(std::atomic<SamplerPage*>) : sizeof(std::atomic<ViewPage*>);
    const uint64_t page_bytes = samplers ? sizeof(SamplerPage) : sizeof(ViewPage);
    return static_cast<uint64_t>(page_count_) * table_entry_bytes +
           static_cast<uint64_t>(allocated_pages_.load(std::memory_order_relaxed)) * page_bytes;
}

CpuDescriptorHandle DescriptorHeap::cpu_start() const noexcept {
    return cpu_handle(0);
}

GpuDescriptorHandle DescriptorHeap::gpu_start() const noexcept {
    return gpu_handle(0);
}

CpuDescriptorHandle DescriptorHeap::cpu_handle(uint32_t index) const noexcept {
    const uint64_t byte_offset = static_cast<uint64_t>(index) * increment();
    if (desc_.cpu_address != 0) {
        if (byte_offset > UINT64_MAX - desc_.cpu_address) {
            return CpuDescriptorHandle{0};
        }
        return CpuDescriptorHandle{desc_.cpu_address + byte_offset};
    }
    if (byte_offset > 0xffffffffull) {
        return CpuDescriptorHandle{0};
    }
    return CpuDescriptorHandle{
        (static_cast<uint64_t>(kCpuTag | serial_) << 32) | byte_offset};
}

GpuDescriptorHandle DescriptorHeap::gpu_handle(uint32_t index) const noexcept {
    if (!shader_visible()) {
        return GpuDescriptorHandle{0};
    }
    const uint64_t byte_offset = static_cast<uint64_t>(index) * increment();
    if (byte_offset > 0xffffffffull) {
        return GpuDescriptorHandle{0};
    }
    return GpuDescriptorHandle{
        (static_cast<uint64_t>(kGpuTag | serial_) << 32) | byte_offset};
}

const ViewDescriptor* DescriptorHeap::view(uint32_t index) const noexcept {
    if (is_sampler_heap(desc_.type) || index >= desc_.num_descriptors) {
        return nullptr;
    }
    const ViewPage* page = view_pages_[index >> kDescriptorPageShift].load(std::memory_order_acquire);
    return page != nullptr ? &page->slots[index & kDescriptorPageMask] : &kEmptyView;
}

const SamplerDescriptor* DescriptorHeap::sampler(uint32_t index) const noexcept {
    if (!is_sampler_heap(desc_.type) || index >= desc_.num_descriptors) {
        return nullptr;
    }
    const SamplerPage* page = sampler_pages_[index >> kDescriptorPageShift].load(std::memory_order_acquire);
    return page != nullptr ? &page->slots[index & kDescriptorPageMask] : &kEmptySampler;
}

uint64_t DescriptorHeap::slot_generation(uint32_t index) const noexcept {
    if (index >= capacity()) {
        return 0;
    }
    const uint32_t page_index = index >> kDescriptorPageShift;
    const uint32_t slot_in_page = index & kDescriptorPageMask;
    if (is_sampler_heap(desc_.type)) {
        const SamplerPage* page = sampler_pages_[page_index].load(std::memory_order_acquire);
        return page != nullptr ? page->slot_generations[slot_in_page].load(std::memory_order_acquire) : 0;
    }
    const ViewPage* page = view_pages_[page_index].load(std::memory_order_acquire);
    return page != nullptr ? page->slot_generations[slot_in_page].load(std::memory_order_acquire) : 0;
}

bool DescriptorHeap::write_view(uint32_t index, const ViewDescriptor& record) noexcept {
    if (is_sampler_heap(desc_.type) || index >= desc_.num_descriptors) {
        return false;
    }
    const uint32_t page_index = index >> kDescriptorPageShift;
    const uint32_t slot_in_page = index & kDescriptorPageMask;
    ViewPage* page = view_pages_[page_index].load(std::memory_order_acquire);
    if (page == nullptr) {
        if (std::memcmp(&kEmptyView, &record, sizeof(ViewDescriptor)) == 0) {
            return false;
        }
        page = ensure_page(view_pages_[page_index], allocated_pages_);
        if (page == nullptr) {
            return false;
        }
    } else if (std::memcmp(&page->slots[slot_in_page], &record, sizeof(ViewDescriptor)) == 0) {
        return false;
    }
    page->slots[slot_in_page] = record;
    const uint64_t gen = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
    page->slot_generations[slot_in_page].store(gen, std::memory_order_release);
    stamp_block_atomic(page->block_generations[slot_in_page / kGenerationBlockSize], gen);
    return true;
}

bool DescriptorHeap::write_sampler(uint32_t index, const SamplerDescriptor& record) noexcept {
    if (!is_sampler_heap(desc_.type) || index >= desc_.num_descriptors) {
        return false;
    }
    const uint32_t page_index = index >> kDescriptorPageShift;
    const uint32_t slot_in_page = index & kDescriptorPageMask;
    SamplerPage* page = sampler_pages_[page_index].load(std::memory_order_acquire);
    if (page == nullptr) {
        if (std::memcmp(&kEmptySampler, &record, sizeof(SamplerDescriptor)) == 0) {
            return false;
        }
        page = ensure_page(sampler_pages_[page_index], allocated_pages_);
        if (page == nullptr) {
            return false;
        }
    } else if (std::memcmp(&page->slots[slot_in_page], &record, sizeof(SamplerDescriptor)) == 0) {
        return false;
    }
    page->slots[slot_in_page] = record;
    const uint64_t gen = generation_.fetch_add(1, std::memory_order_acq_rel) + 1;
    page->slot_generations[slot_in_page].store(gen, std::memory_order_release);
    stamp_block_atomic(page->block_generations[slot_in_page / kGenerationBlockSize], gen);
    return true;
}

bool DescriptorHeap::copy_range_from(
    uint32_t dst_index,
    const DescriptorHeap& src,
    uint32_t src_index,
    uint32_t count) noexcept {
    if (count == 0) {
        return false;
    }
    const bool backward = (this == &src && dst_index > src_index);
    if (is_sampler_heap(desc_.type)) {
        return copy_range_pages(
            sampler_pages_.get(),
            src.sampler_pages_.get(),
            dst_index,
            src_index,
            count,
            backward,
            kEmptySampler,
            allocated_pages_,
            generation_);
    }
    return copy_range_pages(
        view_pages_.get(),
        src.view_pages_.get(),
        dst_index,
        src_index,
        count,
        backward,
        kEmptyView,
        allocated_pages_,
        generation_);
}

void DescriptorHeap::read_views_batch(uint32_t src_index, ViewDescriptor* out, uint32_t count) const noexcept {
    if (count == 0 || out == nullptr) {
        return;
    }
    read_batch_pages(view_pages_.get(), src_index, out, count, kEmptyView);
}

void DescriptorHeap::read_samplers_batch(uint32_t src_index, SamplerDescriptor* out, uint32_t count) const noexcept {
    if (count == 0 || out == nullptr) {
        return;
    }
    read_batch_pages(sampler_pages_.get(), src_index, out, count, kEmptySampler);
}

bool DescriptorHeap::write_views_batch(uint32_t dst_index, const ViewDescriptor* records, uint32_t count) noexcept {
    return write_batch_pages(
        view_pages_.get(), dst_index, records, count, kEmptyView, allocated_pages_, generation_);
}

bool DescriptorHeap::write_samplers_batch(
    uint32_t dst_index,
    const SamplerDescriptor* records,
    uint32_t count) noexcept {
    return write_batch_pages(
        sampler_pages_.get(), dst_index, records, count, kEmptySampler, allocated_pages_, generation_);
}

bool DescriptorHeap::range_changed_since(uint32_t first, uint32_t count, uint64_t since) const noexcept {
    const uint32_t cap = capacity();
    if (count == 0 || first >= cap) {
        return false;
    }
    if (generation() <= since) {
        return false;
    }
    const uint32_t last = first + std::min(count, cap - first);  // exclusive
    const uint32_t p0 = first >> kDescriptorPageShift;
    const uint32_t p1 = (last - 1u) >> kDescriptorPageShift;
    const bool samplers = is_sampler_heap(desc_.type);
    for (uint32_t p = p0; p <= p1; ++p) {
        const std::atomic<uint64_t>* block_gens = nullptr;
        const std::atomic<uint64_t>* slot_gens = nullptr;
        if (samplers) {
            const SamplerPage* page = sampler_pages_[p].load(std::memory_order_acquire);
            if (page == nullptr) {
                continue;
            }
            block_gens = page->block_generations;
            slot_gens = page->slot_generations;
        } else {
            const ViewPage* page = view_pages_[p].load(std::memory_order_acquire);
            if (page == nullptr) {
                continue;
            }
            block_gens = page->block_generations;
            slot_gens = page->slot_generations;
        }
        const uint32_t page_base = p << kDescriptorPageShift;
        const uint32_t page_lo = std::max(first, page_base) - page_base;
        const uint32_t page_hi = std::min(last, page_base + kDescriptorPageSize) - page_base;
        const uint32_t b0 = page_lo / kGenerationBlockSize;
        const uint32_t b1 = (page_hi - 1u) / kGenerationBlockSize;
        for (uint32_t b = b0; b <= b1; ++b) {
            if (block_gens[b].load(std::memory_order_acquire) <= since) {
                continue;
            }
            const uint32_t block_lo = b * kGenerationBlockSize;
            const uint32_t block_hi = block_lo + kGenerationBlockSize;
            const uint32_t lo = std::max(page_lo, block_lo);
            const uint32_t hi = std::min(page_hi, block_hi);
            if (lo == block_lo && hi == block_hi) {
                return true;
            }
            for (uint32_t i = lo; i < hi; ++i) {
                if (slot_gens[i].load(std::memory_order_acquire) > since) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool DescriptorHeap::slot_changed_since(uint32_t index, uint64_t since) const noexcept {
    if (index >= capacity() || generation() <= since) {
        return false;
    }
    const uint32_t p = index >> kDescriptorPageShift;
    const uint32_t off = index & kDescriptorPageMask;
    const uint32_t b = off / kGenerationBlockSize;
    if (is_sampler_heap(desc_.type)) {
        const SamplerPage* page = sampler_pages_[p].load(std::memory_order_acquire);
        if (page == nullptr || page->block_generations[b].load(std::memory_order_acquire) <= since) {
            return false;
        }
        return page->slot_generations[off].load(std::memory_order_acquire) > since;
    }
    const ViewPage* page = view_pages_[p].load(std::memory_order_acquire);
    if (page == nullptr || page->block_generations[b].load(std::memory_order_acquire) <= since) {
        return false;
    }
    return page->slot_generations[off].load(std::memory_order_acquire) > since;
}

// ===========================================================================
// DescriptorHeapRegistry
// ===========================================================================

namespace {
std::atomic<uint64_t> g_live_heaps{0};
std::atomic<uint64_t> g_live_heap_slots{0};
std::atomic<uint64_t> g_live_cached_bind_groups{0};
std::atomic<uint64_t> g_peak_bind_groups_epoch{0};
std::atomic<uint64_t> g_bind_group_slot_budget{0};
std::atomic<uint64_t> g_bind_group_budget_overflows{0};

void raise_peak(uint64_t value) noexcept {
    uint64_t cur = g_peak_bind_groups_epoch.load(std::memory_order_relaxed);
    while (value > cur && !g_peak_bind_groups_epoch.compare_exchange_weak(cur, value, std::memory_order_relaxed)) {
    }
}
}  // namespace

void set_bind_group_slot_budget(uint64_t slots) noexcept {
    g_bind_group_slot_budget.store(slots, std::memory_order_relaxed);
}

void reset_bind_group_slot_counters() noexcept {
    g_peak_bind_groups_epoch.store(0, std::memory_order_relaxed);
    g_bind_group_budget_overflows.store(0, std::memory_order_relaxed);
}

DescriptorLiveCounts descriptor_live_counts() noexcept {
    DescriptorLiveCounts c;
    c.heaps = g_live_heaps.load(std::memory_order_relaxed);
    c.heap_slots = g_live_heap_slots.load(std::memory_order_relaxed);
    c.cached_bind_groups = g_live_cached_bind_groups.load(std::memory_order_relaxed);
    c.peak_bind_groups_per_epoch = g_peak_bind_groups_epoch.load(std::memory_order_relaxed);
    c.bind_group_slot_budget = g_bind_group_slot_budget.load(std::memory_order_relaxed);
    c.bind_group_budget_overflows = g_bind_group_budget_overflows.load(std::memory_order_relaxed);
    return c;
}

DescriptorHeapRegistry::DescriptorHeapRegistry()
    : slots_(std::make_unique<std::atomic<DescriptorHeap*>[]>(kMaxDescriptorHeaps)),
      slot_generation_(kMaxDescriptorHeaps, 0) {
    for (uint32_t i = 0; i < kMaxDescriptorHeaps; ++i) {
        slots_[i].store(nullptr, std::memory_order_relaxed);
    }
}

DescriptorHeapRegistry::~DescriptorHeapRegistry() {
    for (uint32_t i = 0; i < next_unused_slot_; ++i) {
        DescriptorHeap* heap = slots_[i].exchange(nullptr, std::memory_order_acq_rel);
        if (heap != nullptr) {
            g_live_heaps.fetch_sub(1, std::memory_order_relaxed);
            g_live_heap_slots.fetch_sub(heap->capacity(), std::memory_order_relaxed);
        }
        delete heap;
    }
}

Status DescriptorHeapRegistry::create_heap(const DescriptorHeapDesc& desc, DescriptorHeap** out_heap) {
    if (out_heap == nullptr) {
        return Status::InvalidArgument;
    }
    *out_heap = nullptr;
    if (!valid_heap_type(desc.type) || desc.num_descriptors == 0 ||
        desc.num_descriptors > kMaxDescriptorsPerHeap ||
        (desc.flags & ~DescriptorHeapFlags::ShaderVisible) != 0) {
        return Status::InvalidArgument;
    }
    const bool shader_visible = (desc.flags & DescriptorHeapFlags::ShaderVisible) != 0;
    if (shader_visible && (desc.type == DescriptorHeapType::Rtv || desc.type == DescriptorHeapType::Dsv)) {
        return Status::InvalidArgument;
    }
    if (shader_visible && desc.type == DescriptorHeapType::Sampler &&
        desc.num_descriptors > kMaxShaderVisibleSamplers) {
        return Status::InvalidArgument;
    }

    const uint32_t inc = descriptor_handle_increment_size(desc.type);
    const uint64_t placed_bytes = static_cast<uint64_t>(desc.num_descriptors) * inc;
    if (desc.cpu_address != 0) {
        // CPU handles are plain addresses: below the tag bits, aligned, not overlapping another
        // placed heap.
        if ((desc.cpu_address >> 62) != 0 || desc.cpu_address > UINT64_MAX - placed_bytes ||
            ((desc.cpu_address + placed_bytes) >> 62) != 0 || (desc.cpu_address & 7u) != 0) {
            return Status::InvalidArgument;
        }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (desc.cpu_address != 0) {
        const uint64_t end = desc.cpu_address + placed_bytes;
        std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
        auto next = std::lower_bound(
            placed_.begin(), placed_.end(), desc.cpu_address,
            [](const PlacedHeapRange& r, uint64_t addr) { return r.start < addr; });
        if (next != placed_.end() && next->start < end) {
            return Status::InvalidArgument;
        }
        if (next != placed_.begin() && std::prev(next)->end > desc.cpu_address) {
            return Status::InvalidArgument;
        }
    }
    uint32_t slot = 0;
    if (!free_slots_.empty()) {
        slot = free_slots_.back();
        free_slots_.pop_back();
    } else if (next_unused_slot_ < kMaxDescriptorHeaps) {
        slot = next_unused_slot_++;
    } else {
        return Status::TooManyHeaps;
    }
    const uint32_t serial = (static_cast<uint32_t>(slot_generation_[slot]) << 16) | slot;
    auto* heap = new DescriptorHeap(desc, serial);
    owned_.emplace(heap, slot);
    slots_[slot].store(heap, std::memory_order_release);
    if (desc.cpu_address != 0) {
        const uint64_t end = desc.cpu_address + placed_bytes;
        const uint32_t shift = increment_shift(inc);
        std::unique_lock<std::shared_mutex> placed_lock(placed_mutex_);
        auto pos = std::lower_bound(
            placed_.begin(), placed_.end(), desc.cpu_address,
            [](const PlacedHeapRange& r, uint64_t addr) { return r.start < addr; });
        placed_.insert(pos, PlacedHeapRange{desc.cpu_address, end, heap, inc - 1u, shift});
    }
    live_heaps_.fetch_add(1, std::memory_order_relaxed);
    g_live_heaps.fetch_add(1, std::memory_order_relaxed);
    g_live_heap_slots.fetch_add(desc.num_descriptors, std::memory_order_relaxed);
    *out_heap = heap;
    return Status::Ok;
}

void DescriptorHeapRegistry::destroy_heap(DescriptorHeap* heap) {
    if (heap == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = owned_.find(heap);
    if (it == owned_.end()) {
        return;  // not ours / already destroyed (never dereferenced)
    }
    const uint32_t slot = it->second;
    owned_.erase(it);
    {
        // Hold exclusive lookup lock while clearing the slot and placed entry so concurrent
        // resolve() callers cannot dereference `heap` after deletion.
        std::unique_lock<std::shared_mutex> placed_lock(placed_mutex_);
        if (heap->desc().cpu_address != 0) {
            const uint64_t addr = heap->desc().cpu_address;
            auto pit = std::lower_bound(
                placed_.begin(), placed_.end(), addr,
                [](const PlacedHeapRange& r, uint64_t a) { return r.start < a; });
            if (pit != placed_.end() && pit->start == addr) {
                placed_.erase(pit);
            }
        }
        slots_[slot].store(nullptr, std::memory_order_release);
    }
    slot_generation_[slot] = static_cast<uint16_t>((slot_generation_[slot] + 1) & kSlotGenerationMask);
    free_slots_.push_back(slot);
    live_heaps_.fetch_sub(1, std::memory_order_relaxed);
    g_live_heaps.fetch_sub(1, std::memory_order_relaxed);
    g_live_heap_slots.fetch_sub(heap->capacity(), std::memory_order_relaxed);
    delete heap;
}

uint32_t DescriptorHeapRegistry::heap_count() const noexcept {
    return live_heaps_.load(std::memory_order_relaxed);
}

Status DescriptorHeapRegistry::resolve_locked(uint64_t ptr, uint32_t tag, ResolvedDescriptor* out) const noexcept {
    const uint32_t hi = static_cast<uint32_t>(ptr >> 32);
    if (tag == kCpuTag && (hi & kTagMask) == 0 && ptr != 0) {
        // A CPU handle of a heap placed at an address.
        const size_t n = placed_.size();
        const PlacedHeapRange* found = nullptr;
        if (n <= 8) {
            for (size_t i = 0; i < n; ++i) {
                if (ptr < placed_[i].start) {
                    break;
                }
                if (ptr < placed_[i].end) {
                    found = &placed_[i];
                    break;
                }
            }
        } else {
            auto it = std::upper_bound(
                placed_.begin(), placed_.end(), ptr,
                [](uint64_t addr, const PlacedHeapRange& r) { return addr < r.start; });
            if (it != placed_.begin()) {
                const PlacedHeapRange& cand = *std::prev(it);
                if (ptr < cand.end) {
                    found = &cand;
                }
            }
        }
        if (found == nullptr) {
            return Status::InvalidHandle;
        }
        const uint64_t offset = ptr - found->start;
        if ((offset & found->inc_mask) != 0) {
            return Status::MisalignedHandle;
        }
        if (out != nullptr) {
            out->heap = found->heap;
            out->index = static_cast<uint32_t>(offset >> found->inc_shift);
        }
        return Status::Ok;
    }
    if ((hi & kTagMask) != tag) {
        return Status::InvalidHandle;
    }
    const uint32_t serial = hi & ~kTagMask;
    const DescriptorHeap* heap = slots_[serial & kSlotMask].load(std::memory_order_acquire);
    if (heap == nullptr || heap->serial() != serial) {
        return Status::StaleHandle;
    }
    if (tag == kGpuTag && !heap->shader_visible()) {
        return Status::InvalidHandle;
    }
    const uint32_t offset = static_cast<uint32_t>(ptr);
    const uint32_t inc = heap->increment();
    if ((offset & (inc - 1u)) != 0) {
        return Status::MisalignedHandle;
    }
    const uint32_t index = offset >> increment_shift(inc);
    if (index >= heap->capacity()) {
        return note_out_of_range();
    }
    if (out != nullptr) {
        out->heap = const_cast<DescriptorHeap*>(heap);
        out->index = index;
    }
    return Status::Ok;
}

Status DescriptorHeapRegistry::resolve(uint64_t ptr, uint32_t tag, ResolvedDescriptor* out) const noexcept {
    if (ptr == 0) {
        return Status::InvalidHandle;
    }
    if (tag == kGpuTag && (static_cast<uint32_t>(ptr >> 32) & kTagMask) != kGpuTag) {
        return Status::InvalidHandle;
    }
    std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
    return resolve_locked(ptr, tag, out);
}

void DescriptorHeapRegistry::resolve_gpu_batch(
    std::span<const uint64_t> handle_ptrs,
    ResolvedDescriptor* out,
    uint8_t* ok_out) const noexcept {
    if (handle_ptrs.empty()) {
        return;
    }
    std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
    for (size_t i = 0; i < handle_ptrs.size(); ++i) {
        const uint64_t ptr = handle_ptrs[i];
        ResolvedDescriptor r{};
        const bool ok = ptr != 0 && resolve_locked(ptr, kGpuTag, &r) == Status::Ok;
        if (out != nullptr) {
            out[i] = r;
        }
        if (ok_out != nullptr) {
            ok_out[i] = ok ? 1u : 0u;
        }
    }
}

Status DescriptorHeapRegistry::resolve_cpu(CpuDescriptorHandle handle, ResolvedDescriptor* out) const noexcept {
    return resolve(handle.ptr, kCpuTag, out);
}

Status DescriptorHeapRegistry::resolve_gpu(GpuDescriptorHandle handle, ResolvedDescriptor* out) const noexcept {
    return resolve(handle.ptr, kGpuTag, out);
}

Status DescriptorHeapRegistry::resolve_range_locked(
    CpuDescriptorHandle start,
    uint32_t count,
    DescriptorHeapType type,
    ResolvedDescriptor* out) const noexcept {
    ResolvedDescriptor r;
    const Status s = resolve_locked(start.ptr, kCpuTag, &r);
    if (s != Status::Ok) {
        return s;
    }
    if (r.heap->type() != type) {
        return Status::WrongHeapType;
    }
    if (static_cast<uint64_t>(r.index) + count > r.heap->capacity()) {
        return note_out_of_range();
    }
    *out = r;
    return Status::Ok;
}

Status DescriptorHeapRegistry::resolve_range(
    CpuDescriptorHandle start,
    uint32_t count,
    DescriptorHeapType type,
    ResolvedDescriptor* out) const noexcept {
    std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
    return resolve_range_locked(start, count, type, out);
}

Status DescriptorHeapRegistry::write_view_at(CpuDescriptorHandle dst, const ViewDescriptor& record) noexcept {
    DescriptorHeapType type = DescriptorHeapType::CbvSrvUav;
    if (record.kind == DescriptorKind::Rtv) {
        type = DescriptorHeapType::Rtv;
    } else if (record.kind == DescriptorKind::Dsv) {
        type = DescriptorHeapType::Dsv;
    }
    ResolvedDescriptor r;
    const Status s = resolve_range(dst, 1, type, &r);
    if (s != Status::Ok) {
        return s;
    }
    r.heap->write_view(r.index, record);
    return Status::Ok;
}

namespace {

ViewDescriptor make_view_record(DescriptorKind kind, uint32_t resource_id, uint32_t counter_id, const ViewDesc* desc) {
    ViewDescriptor r{};
    r.kind = kind;
    r.resource_id = resource_id;
    r.counter_resource_id = counter_id;
    if (desc == nullptr) {
        r.dimension = static_cast<uint8_t>(ViewDimension::Unknown);
        r.component_mapping = kind == DescriptorKind::Srv ? kDefaultShader4ComponentMapping : 0;
        r.mip_levels = kind == DescriptorKind::Srv ? 0xffffu : 1u;
        r.array_size = 0xffffffffu;
        return r;
    }
    r.format = desc->format;
    r.dimension = static_cast<uint8_t>(desc->dimension);
    r.flags = static_cast<uint16_t>(desc->flags);
    r.first_element_or_address = desc->first_element;
    r.num_elements_or_size = desc->num_elements;
    r.structure_byte_stride = desc->structure_byte_stride;
    r.counter_offset_in_bytes = kind == DescriptorKind::Uav ? desc->counter_offset_in_bytes : 0;
    r.component_mapping = kind == DescriptorKind::Srv ? desc->component_mapping : 0;
    r.first_mip = clamp_u16(desc->first_mip);
    r.mip_levels = kind == DescriptorKind::Srv ? clamp_u16(desc->mip_levels) : 1u;
    r.first_array_slice = desc->first_array_slice;
    r.array_size = desc->array_size;
    r.plane_slice = desc->plane_slice;
    r.min_lod_clamp = kind == DescriptorKind::Srv ? desc->min_lod_clamp : 0.0f;
    return r;
}

bool valid_view_desc(DescriptorKind kind, const ViewDesc* desc, uint32_t resource_id) noexcept {
    if (desc == nullptr) {
        return resource_id != 0;  // null descriptors need a desc to know their dimension
    }
    if (desc->flags > 0xffffu) {
        return false;
    }
    switch (kind) {
    case DescriptorKind::Srv:
        return desc->dimension <= ViewDimension::TextureCubeArray + 1;  // +1: RT acceleration structure
    case DescriptorKind::Uav:
    case DescriptorKind::Rtv:
        return desc->dimension <= ViewDimension::Texture3D;
    case DescriptorKind::Dsv:
        return desc->dimension <= DsvDimension::Texture2DMsArray;
    default:
        return false;
    }
}

}  // namespace

Status DescriptorHeapRegistry::create_constant_buffer_view(
    const ConstantBufferViewDesc* desc,
    CpuDescriptorHandle dst) noexcept {
    ViewDescriptor r{};
    r.kind = DescriptorKind::Cbv;
    if (desc != nullptr) {
        const uint64_t align_mask = static_cast<uint64_t>(cbv_alignment_) - 1u;
        if ((desc->size_in_bytes & align_mask) != 0 || (desc->buffer_location & align_mask) != 0) {
            return Status::InvalidArgument;
        }
        r.first_element_or_address = desc->buffer_location;
        r.num_elements_or_size = desc->size_in_bytes;
    }
    return write_view_at(dst, r);
}

Status DescriptorHeapRegistry::create_shader_resource_view(
    uint32_t resource_id,
    const ViewDesc* desc,
    CpuDescriptorHandle dst) noexcept {
    if (!valid_view_desc(DescriptorKind::Srv, desc, resource_id)) {
        return Status::InvalidArgument;
    }
    return write_view_at(dst, make_view_record(DescriptorKind::Srv, resource_id, 0, desc));
}

Status DescriptorHeapRegistry::create_unordered_access_view(
    uint32_t resource_id,
    uint32_t counter_resource_id,
    const ViewDesc* desc,
    CpuDescriptorHandle dst) noexcept {
    if (!valid_view_desc(DescriptorKind::Uav, desc, resource_id)) {
        return Status::InvalidArgument;
    }
    return write_view_at(dst, make_view_record(DescriptorKind::Uav, resource_id, counter_resource_id, desc));
}

Status DescriptorHeapRegistry::create_render_target_view(
    uint32_t resource_id,
    const ViewDesc* desc,
    CpuDescriptorHandle dst) noexcept {
    if (!valid_view_desc(DescriptorKind::Rtv, desc, resource_id)) {
        return Status::InvalidArgument;
    }
    return write_view_at(dst, make_view_record(DescriptorKind::Rtv, resource_id, 0, desc));
}

Status DescriptorHeapRegistry::create_depth_stencil_view(
    uint32_t resource_id,
    const ViewDesc* desc,
    CpuDescriptorHandle dst) noexcept {
    if (!valid_view_desc(DescriptorKind::Dsv, desc, resource_id)) {
        return Status::InvalidArgument;
    }
    return write_view_at(dst, make_view_record(DescriptorKind::Dsv, resource_id, 0, desc));
}

Status DescriptorHeapRegistry::create_sampler(const SamplerDesc& desc, CpuDescriptorHandle dst) noexcept {
    ResolvedDescriptor r;
    const Status s = resolve_range(dst, 1, DescriptorHeapType::Sampler, &r);
    if (s != Status::Ok) {
        return s;
    }
    SamplerDescriptor record{};
    record.kind = DescriptorKind::Sampler;
    record.desc = desc;
    r.heap->write_sampler(r.index, record);
    return Status::Ok;
}

namespace {

struct CopyScratch {
    std::vector<ResolvedDescriptor> dst;
    std::vector<ResolvedDescriptor> src;
    std::vector<ViewDescriptor> views;
    std::vector<SamplerDescriptor> samplers;
};

CopyScratch& copy_scratch() {
    thread_local CopyScratch scratch;
    return scratch;
}

}  // namespace

Status DescriptorHeapRegistry::copy_descriptors_simple(
    uint32_t num_descriptors,
    CpuDescriptorHandle dst_start,
    CpuDescriptorHandle src_start,
    DescriptorHeapType type) noexcept {
    if (!valid_heap_type(type)) {
        return Status::InvalidArgument;
    }
    if (num_descriptors == 0) {
        return Status::Ok;
    }
    ResolvedDescriptor dst;
    ResolvedDescriptor src;
    {
        std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
        Status s = resolve_range_locked(dst_start, num_descriptors, type, &dst);
        if (s != Status::Ok) {
            return s;
        }
        s = resolve_range_locked(src_start, num_descriptors, type, &src);
        if (s != Status::Ok) {
            return s;
        }
        if (dst.heap == src.heap && dst.index == src.index) {
            return Status::Ok;
        }
        dst.heap->copy_range_from(dst.index, *src.heap, src.index, num_descriptors);
    }
    return Status::Ok;
}

Status DescriptorHeapRegistry::copy_descriptors(
    uint32_t num_dst_ranges,
    const CpuDescriptorHandle* dst_range_starts,
    const uint32_t* dst_range_sizes,
    uint32_t num_src_ranges,
    const CpuDescriptorHandle* src_range_starts,
    const uint32_t* src_range_sizes,
    DescriptorHeapType type) {
    if (!valid_heap_type(type) || (num_dst_ranges > 0 && dst_range_starts == nullptr) ||
        (num_src_ranges > 0 && src_range_starts == nullptr)) {
        return Status::InvalidArgument;
    }
    auto size_of = [](const uint32_t* sizes, uint32_t i) { return sizes == nullptr ? 1u : sizes[i]; };

    uint64_t dst_total = 0;
    uint64_t src_total = 0;
    for (uint32_t i = 0; i < num_dst_ranges; ++i) {
        dst_total += size_of(dst_range_sizes, i);
    }
    for (uint32_t i = 0; i < num_src_ranges; ++i) {
        src_total += size_of(src_range_sizes, i);
    }
    if (dst_total != src_total) {
        return Status::CountMismatch;
    }
    if (dst_total == 0) {
        return Status::Ok;
    }

    CopyScratch& scratch = copy_scratch();
    scratch.dst.resize(num_dst_ranges);
    scratch.src.resize(num_src_ranges);

    std::shared_lock<std::shared_mutex> placed_lock(placed_mutex_);
    DescriptorHeap* single_dst_heap = nullptr;
    bool multi_dst_heap = false;
    uint64_t dst_min = UINT64_MAX;
    uint64_t dst_max_end = 0;
    for (uint32_t i = 0; i < num_dst_ranges; ++i) {
        const uint32_t n = size_of(dst_range_sizes, i);
        if (n == 0) {
            continue;
        }
        const Status s = resolve_range_locked(dst_range_starts[i], n, type, &scratch.dst[i]);
        if (s != Status::Ok) {
            return s;
        }
        if (single_dst_heap == nullptr) {
            single_dst_heap = scratch.dst[i].heap;
        } else if (single_dst_heap != scratch.dst[i].heap) {
            multi_dst_heap = true;
        }
        const uint64_t lo = scratch.dst[i].index;
        const uint64_t hi = lo + n;
        if (lo < dst_min) dst_min = lo;
        if (hi > dst_max_end) dst_max_end = hi;
    }
    DescriptorHeap* single_src_heap = nullptr;
    bool multi_src_heap = false;
    bool source_in_destination_heap = false;
    uint64_t src_min = UINT64_MAX;
    uint64_t src_max_end = 0;
    for (uint32_t i = 0; i < num_src_ranges; ++i) {
        const uint32_t n = size_of(src_range_sizes, i);
        if (n == 0) {
            continue;
        }
        const Status s = resolve_range_locked(src_range_starts[i], n, type, &scratch.src[i]);
        if (s != Status::Ok) {
            return s;
        }
        source_in_destination_heap |= scratch.src[i].heap == single_dst_heap;
        if (single_src_heap == nullptr) {
            single_src_heap = scratch.src[i].heap;
        } else if (single_src_heap != scratch.src[i].heap) {
            multi_src_heap = true;
        }
        const uint64_t lo = scratch.src[i].index;
        const uint64_t hi = lo + n;
        if (lo < src_min) src_min = lo;
        if (hi > src_max_end) src_max_end = hi;
    }

    // O(1) fast-path: disjoint heaps or disjoint bounding boxes cannot overlap.
    bool may_overlap = true;
    if (!multi_dst_heap && !multi_src_heap) {
        if (single_dst_heap != single_src_heap) {
            may_overlap = false;
        } else if (dst_max_end <= src_min || src_max_end <= dst_min) {
            may_overlap = false;
        }
    }

    // Multiple source heaps can also be disjoint from the sole destination.
    if (!multi_dst_heap && !source_in_destination_heap) may_overlap = false;

    bool overlap = false;
    if (may_overlap) {
        for (uint32_t d = 0; d < num_dst_ranges && !overlap; ++d) {
            const uint32_t dn = size_of(dst_range_sizes, d);
            if (dn == 0) {
                continue;
            }
            for (uint32_t s = 0; s < num_src_ranges; ++s) {
                const uint32_t sn = size_of(src_range_sizes, s);
                if (sn == 0 || scratch.src[s].heap != scratch.dst[d].heap) {
                    continue;
                }
                const uint64_t d0 = scratch.dst[d].index;
                const uint64_t s0 = scratch.src[s].index;
                if (d0 < s0 + sn && s0 < d0 + dn) {
                    overlap = true;
                    break;
                }
            }
        }
    }

    const bool samplers = is_sampler_heap(type);
    if (overlap) {
        // Stage every source descriptor, then scatter in batched range writes.
        if (samplers) {
            scratch.samplers.resize(static_cast<size_t>(dst_total));
            size_t cursor = 0;
            for (uint32_t s = 0; s < num_src_ranges; ++s) {
                const uint32_t sn = size_of(src_range_sizes, s);
                if (sn == 0) {
                    continue;
                }
                scratch.src[s].heap->read_samplers_batch(scratch.src[s].index, scratch.samplers.data() + cursor, sn);
                cursor += sn;
            }
            cursor = 0;
            for (uint32_t d = 0; d < num_dst_ranges; ++d) {
                const uint32_t dn = size_of(dst_range_sizes, d);
                if (dn == 0) {
                    continue;
                }
                scratch.dst[d].heap->write_samplers_batch(
                    scratch.dst[d].index, scratch.samplers.data() + cursor, dn);
                cursor += dn;
            }
        } else {
            scratch.views.resize(static_cast<size_t>(dst_total));
            size_t cursor = 0;
            for (uint32_t s = 0; s < num_src_ranges; ++s) {
                const uint32_t sn = size_of(src_range_sizes, s);
                if (sn == 0) {
                    continue;
                }
                scratch.src[s].heap->read_views_batch(scratch.src[s].index, scratch.views.data() + cursor, sn);
                cursor += sn;
            }
            cursor = 0;
            for (uint32_t d = 0; d < num_dst_ranges; ++d) {
                const uint32_t dn = size_of(dst_range_sizes, d);
                if (dn == 0) {
                    continue;
                }
                scratch.dst[d].heap->write_views_batch(
                    scratch.dst[d].index, scratch.views.data() + cursor, dn);
                cursor += dn;
            }
        }
        return Status::Ok;
    }

    // Non-overlapping path: copy maximal contiguous runs with batched generation stamping.
    uint32_t s = 0;
    uint32_t s_off = 0;
    for (uint32_t d = 0; d < num_dst_ranges; ++d) {
        const uint32_t dn = size_of(dst_range_sizes, d);
        uint32_t d_off = 0;
        while (d_off < dn) {
            while (s_off >= size_of(src_range_sizes, s)) {
                ++s;
                s_off = 0;
            }
            const uint32_t s_rem = size_of(src_range_sizes, s) - s_off;
            const uint32_t chunk = std::min(dn - d_off, s_rem);
            scratch.dst[d].heap->copy_range_from(
                scratch.dst[d].index + d_off, *scratch.src[s].heap, scratch.src[s].index + s_off, chunk);
            d_off += chunk;
            s_off += chunk;
        }
    }
    return Status::Ok;
}

// ===========================================================================
// Root signatures
// ===========================================================================

uint32_t webgpu_stage_mask(ShaderVisibility visibility) noexcept {
    switch (visibility) {
    case ShaderVisibility::All:
        return WebGpuStage::Vertex | WebGpuStage::Fragment | WebGpuStage::Compute;
    case ShaderVisibility::Vertex:
        return WebGpuStage::Vertex;
    case ShaderVisibility::Pixel:
        return WebGpuStage::Fragment;
    case ShaderVisibility::Amplification:
    case ShaderVisibility::Mesh:
        return WebGpuStage::Compute;
    case ShaderVisibility::Hull:
    case ShaderVisibility::Domain:
    case ShaderVisibility::Geometry:
        return 0;
    }
    return 0;
}

const BindingSlot* BindingLayout::find(
    DescriptorRangeType register_class,
    uint32_t register_space,
    uint32_t shader_register,
    uint32_t stage_mask,
    uint32_t* out_table_offset) const noexcept {
    const bool compute = (stage_mask & WebGpuStage::Compute) != 0;
    for (const BindingSlot& slot : slots) {
        if (slot.kind != register_class || slot.register_space != register_space ||
            shader_register < slot.base_register) {
            continue;
        }
        const uint32_t rel = shader_register - slot.base_register;
        if (!slot.unbounded && rel >= slot.descriptor_count) {
            continue;
        }
        if (!compute && (webgpu_stage_mask(slot.visibility) & stage_mask) == 0) {
            continue;
        }
        if (out_table_offset != nullptr) {
            *out_table_offset = slot.source == SlotSource::DescriptorTable
                                    ? static_cast<uint32_t>(std::min<uint64_t>(
                                          static_cast<uint64_t>(slot.table_offset) + rel, 0xffffffffull))
                                    : 0;
        }
        return &slot;
    }
    return nullptr;
}

namespace {

bool visibilities_overlap(ShaderVisibility a, ShaderVisibility b) noexcept {
    return a == ShaderVisibility::All || b == ShaderVisibility::All || a == b;
}

struct RegisterInterval {
    uint32_t cls;
    uint32_t space;
    uint64_t lo;
    uint64_t hi;  // inclusive
    ShaderVisibility visibility;
    uint32_t order;
    uint32_t parameter_index;
    uint32_t range_index;
};

uint32_t range_class(DescriptorRangeType type) noexcept {
    return static_cast<uint32_t>(type);
}

uint32_t root_view_class(RootParameterType type) noexcept {
    switch (type) {
    case RootParameterType::Srv:
        return range_class(DescriptorRangeType::Srv);
    case RootParameterType::Uav:
        return range_class(DescriptorRangeType::Uav);
    default:
        return range_class(DescriptorRangeType::Cbv);
    }
}

}  // namespace

RootSignatureError RootSignature::build(const RootSignatureDesc& input, RootSignature* out) {
    RootSignatureError err;
    if (out == nullptr) {
        err.status = Status::InvalidArgument;
        return err;
    }
    RootSignature rs;
    rs.desc_ = input;
    RootSignatureDesc& desc = rs.desc_;

    const uint32_t version = static_cast<uint32_t>(desc.version);
    if (version < 1 || version > 3) {
        err.status = Status::UnsupportedVersion;
        return err;
    }
    if (desc.parameters.size() > kMaxRootParameters) {
        err.status = Status::RootSignatureTooLarge;
        return err;
    }
    if (desc.static_samplers.size() > kMaxStaticSamplers) {
        err.status = Status::TooManyStaticSamplers;
        return err;
    }
    if (desc.version == RootSignatureVersion::V1_0) {
        // 1.0 semantics expressed in 1.1 flags: everything volatile.
        for (RootParameterDesc& p : desc.parameters) {
            for (DescriptorRangeDesc& r : p.ranges) {
                r.flags = r.range_type == DescriptorRangeType::Sampler
                              ? DescriptorRangeFlags::DescriptorsVolatile
                              : DescriptorRangeFlags::DescriptorsVolatile | DescriptorRangeFlags::DataVolatile;
            }
            if (p.parameter_type != RootParameterType::DescriptorTable &&
                p.parameter_type != RootParameterType::Constants32Bit) {
                p.flags = RootDescriptorFlags::DataVolatile;
            }
        }
    }
    if (desc.version != RootSignatureVersion::V1_2) {
        for (StaticSamplerDesc& s : desc.static_samplers) {
            s.flags = 0;
        }
    }

    const uint32_t param_count = static_cast<uint32_t>(desc.parameters.size());
    rs.params_.resize(param_count);
    std::vector<std::vector<uint32_t>> resolved_offsets(param_count);
    std::vector<RegisterInterval> intervals;
    uint32_t cost = 0;
    uint32_t constants = 0;
    uint32_t order = 0;

    for (uint32_t i = 0; i < param_count; ++i) {
        const RootParameterDesc& p = desc.parameters[i];
        ParameterInfo& info = rs.params_[i];
        info.type = p.parameter_type;
        if (static_cast<uint32_t>(p.shader_visibility) > static_cast<uint32_t>(ShaderVisibility::Mesh)) {
            err.status = Status::InvalidShaderVisibility;
            err.parameter_index = i;
            return err;
        }
        switch (p.parameter_type) {
        case RootParameterType::DescriptorTable: {
            if (p.ranges.empty()) {
                err.status = Status::EmptyDescriptorTable;
                err.parameter_index = i;
                return err;
            }
            const bool sampler_table = p.ranges[0].range_type == DescriptorRangeType::Sampler;
            info.table_heap_type = sampler_table ? DescriptorHeapType::Sampler : DescriptorHeapType::CbvSrvUav;
            uint64_t cursor = 0;
            uint64_t extent = 0;
            bool unbounded_seen = false;
            resolved_offsets[i].resize(p.ranges.size());
            for (uint32_t j = 0; j < p.ranges.size(); ++j) {
                const DescriptorRangeDesc& r = p.ranges[j];
                if (static_cast<uint32_t>(r.range_type) > static_cast<uint32_t>(DescriptorRangeType::Sampler)) {
                    err.status = Status::InvalidRangeType;
                } else if ((r.range_type == DescriptorRangeType::Sampler) != sampler_table) {
                    err.status = Status::MixedSamplerTable;
                } else if (r.num_descriptors == 0) {
                    err.status = Status::ZeroDescriptorRange;
                } else if (r.offset_in_descriptors_from_table_start == kDescriptorRangeOffsetAppend && unbounded_seen) {
                    err.status = Status::AppendAfterUnboundedRange;
                }
                if (err.status != Status::Ok) {
                    err.parameter_index = i;
                    err.range_index = j;
                    return err;
                }
                const uint64_t offset = r.offset_in_descriptors_from_table_start == kDescriptorRangeOffsetAppend
                                            ? cursor
                                            : r.offset_in_descriptors_from_table_start;
                const bool unbounded = r.num_descriptors == kUnboundedDescriptorCount;
                const uint64_t end = offset + (unbounded ? 0 : r.num_descriptors);
                const uint64_t reg_hi = unbounded ? 0xffffffffull
                                                  : static_cast<uint64_t>(r.base_shader_register) + r.num_descriptors - 1;
                if (end >= 0xffffffffull || reg_hi > 0xffffffffull) {
                    err.status = Status::DescriptorOffsetOverflow;
                    err.parameter_index = i;
                    err.range_index = j;
                    return err;
                }
                resolved_offsets[i][j] = static_cast<uint32_t>(offset);
                if (unbounded) {
                    unbounded_seen = true;
                    info.table_unbounded = true;
                }
                cursor = end;
                extent = std::max(extent, end);
                intervals.push_back(RegisterInterval{
                    range_class(r.range_type), r.register_space, r.base_shader_register, reg_hi,
                    p.shader_visibility, order++, i, j});
            }
            info.table_extent = static_cast<uint32_t>(extent);
            cost += 1;
            break;
        }
        case RootParameterType::Constants32Bit:
            if (p.num_32bit_values == 0) {
                err.status = Status::InvalidArgument;
                err.parameter_index = i;
                return err;
            }
            info.constants_offset = constants;
            info.num_32bit_values = p.num_32bit_values;
            constants += std::min<uint32_t>(p.num_32bit_values, kMaxRootSignatureDwords + 1);
            cost += std::min<uint32_t>(p.num_32bit_values, kMaxRootSignatureDwords + 1);
            intervals.push_back(RegisterInterval{
                range_class(DescriptorRangeType::Cbv), p.register_space, p.shader_register, p.shader_register,
                p.shader_visibility, order++, i, kNoIndex});
            break;
        case RootParameterType::Cbv:
        case RootParameterType::Srv:
        case RootParameterType::Uav:
            cost += 2;
            intervals.push_back(RegisterInterval{
                root_view_class(p.parameter_type), p.register_space, p.shader_register, p.shader_register,
                p.shader_visibility, order++, i, kNoIndex});
            break;
        default:
            err.status = Status::InvalidParameterType;
            err.parameter_index = i;
            return err;
        }
        if (cost > kMaxRootSignatureDwords) {
            err.status = Status::RootSignatureTooLarge;
            err.parameter_index = i;
            return err;
        }
    }

    for (uint32_t k = 0; k < desc.static_samplers.size(); ++k) {
        const StaticSamplerDesc& s = desc.static_samplers[k];
        if (static_cast<uint32_t>(s.shader_visibility) > static_cast<uint32_t>(ShaderVisibility::Mesh)) {
            err.status = Status::InvalidShaderVisibility;
            err.parameter_index = k;
            return err;
        }
        intervals.push_back(RegisterInterval{
            range_class(DescriptorRangeType::Sampler), s.register_space, s.shader_register, s.shader_register,
            s.shader_visibility, order++, kNoIndex, k});
    }

    // Register overlap check: sort by (class, space, lo) and sweep.
    std::sort(intervals.begin(), intervals.end(), [](const RegisterInterval& a, const RegisterInterval& b) {
        if (a.cls != b.cls) return a.cls < b.cls;
        if (a.space != b.space) return a.space < b.space;
        if (a.lo != b.lo) return a.lo < b.lo;
        return a.order < b.order;
    });
    for (size_t a = 0; a < intervals.size(); ++a) {
        for (size_t b = a + 1; b < intervals.size(); ++b) {
            const RegisterInterval& x = intervals[a];
            const RegisterInterval& y = intervals[b];
            if (y.cls != x.cls || y.space != x.space || y.lo > x.hi) {
                break;
            }
            if (visibilities_overlap(x.visibility, y.visibility)) {
                const RegisterInterval& later = x.order > y.order ? x : y;
                err.status = Status::RegisterOverlap;
                err.parameter_index = later.parameter_index;
                err.range_index = later.range_index;
                return err;
            }
        }
    }

    // Flatten into binding slots.
    BindingLayout& layout = rs.layout_;
    auto add_slot = [&](const BindingSlot& slot) { layout.slots.push_back(slot); };
    for (uint32_t i = 0; i < param_count; ++i) {
        const RootParameterDesc& p = desc.parameters[i];
        ParameterInfo& info = rs.params_[i];
        info.first_slot = static_cast<uint32_t>(layout.slots.size());
        if (p.parameter_type == RootParameterType::DescriptorTable) {
            for (uint32_t j = 0; j < p.ranges.size(); ++j) {
                const DescriptorRangeDesc& r = p.ranges[j];
                BindingSlot slot;
                slot.kind = r.range_type;
                slot.source = SlotSource::DescriptorTable;
                slot.root_parameter_index = i;
                slot.range_index = j;
                slot.register_space = r.register_space;
                slot.base_register = r.base_shader_register;
                slot.descriptor_count = r.num_descriptors;
                slot.table_offset = resolved_offsets[i][j];
                slot.visibility = p.shader_visibility;
                slot.unbounded = r.num_descriptors == kUnboundedDescriptorCount;
                layout.has_unbounded_ranges = layout.has_unbounded_ranges || slot.unbounded;
                add_slot(slot);
            }
        } else {
            BindingSlot slot;
            slot.kind = p.parameter_type == RootParameterType::Srv   ? DescriptorRangeType::Srv
                        : p.parameter_type == RootParameterType::Uav ? DescriptorRangeType::Uav
                                                                     : DescriptorRangeType::Cbv;
            slot.source = p.parameter_type == RootParameterType::Constants32Bit ? SlotSource::RootConstants
                                                                                 : SlotSource::RootDescriptor;
            slot.root_parameter_index = i;
            slot.register_space = p.register_space;
            slot.base_register = p.shader_register;
            slot.descriptor_count = 1;
            slot.visibility = p.shader_visibility;
            slot.num_32bit_values = p.parameter_type == RootParameterType::Constants32Bit ? p.num_32bit_values : 0;
            add_slot(slot);
        }
        info.slot_count = static_cast<uint32_t>(layout.slots.size()) - info.first_slot;
    }
    for (uint32_t k = 0; k < desc.static_samplers.size(); ++k) {
        const StaticSamplerDesc& s = desc.static_samplers[k];
        BindingSlot slot;
        slot.kind = DescriptorRangeType::Sampler;
        slot.source = SlotSource::StaticSampler;
        slot.root_parameter_index = k;
        slot.register_space = s.register_space;
        slot.base_register = s.shader_register;
        slot.descriptor_count = 1;
        slot.visibility = s.shader_visibility;
        add_slot(slot);
    }

    // Stable content hash over the normalized description.
    Fnv64 h;
    h.u32(0x30535452u);  // "RTS0"
    h.u32(desc.flags);
    h.u32(param_count);
    for (uint32_t i = 0; i < param_count; ++i) {
        const RootParameterDesc& p = desc.parameters[i];
        h.u32(static_cast<uint32_t>(p.parameter_type));
        h.u32(static_cast<uint32_t>(p.shader_visibility));
        if (p.parameter_type == RootParameterType::DescriptorTable) {
            h.u32(static_cast<uint32_t>(p.ranges.size()));
            for (uint32_t j = 0; j < p.ranges.size(); ++j) {
                const DescriptorRangeDesc& r = p.ranges[j];
                h.u32(static_cast<uint32_t>(r.range_type));
                h.u32(r.num_descriptors);
                h.u32(r.base_shader_register);
                h.u32(r.register_space);
                h.u32(r.flags);
                h.u32(resolved_offsets[i][j]);
            }
        } else {
            h.u32(p.shader_register);
            h.u32(p.register_space);
            h.u32(p.parameter_type == RootParameterType::Constants32Bit ? p.num_32bit_values : p.flags);
        }
    }
    h.u32(static_cast<uint32_t>(desc.static_samplers.size()));
    for (const StaticSamplerDesc& s : desc.static_samplers) {
        h.u32(s.filter);
        h.u32(s.address_u);
        h.u32(s.address_v);
        h.u32(s.address_w);
        h.f32(s.mip_lod_bias);
        h.u32(s.max_anisotropy);
        h.u32(s.comparison_func);
        h.u32(s.border_color);
        h.f32(s.min_lod);
        h.f32(s.max_lod);
        h.u32(s.shader_register);
        h.u32(s.register_space);
        h.u32(static_cast<uint32_t>(s.shader_visibility));
        h.u32(s.flags);
    }
    rs.hash_ = h.h;
    rs.cost_dwords_ = cost;
    rs.total_constant_dwords_ = constants;
    *out = std::move(rs);
    return err;
}

// ---------------------------------------------------------------------------
// RTS0 blob parsing / serialization
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kFourccDxbc = 0x43425844u;  // "DXBC"
constexpr uint32_t kFourccRts0 = 0x30535452u;  // "RTS0"
constexpr uint32_t kRts0HeaderBytes = 24;
constexpr uint32_t kRootParameterBytes = 12;
constexpr uint32_t kStaticSamplerBytes = 52;
constexpr uint32_t kStaticSamplerBytesV12 = 56;

class BlobReader {
public:
    BlobReader(const uint8_t* data, size_t size, uint64_t base) : data_(data), size_(size), base_(base) {}

    bool u32(uint64_t offset, uint32_t* out) const noexcept {
        if (offset > size_ || size_ - offset < 4) {
            return false;
        }
        const uint8_t* p = data_ + offset;
        *out = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        return true;
    }
    bool f32(uint64_t offset, float* out) const noexcept {
        uint32_t bits = 0;
        if (!u32(offset, &bits)) {
            return false;
        }
        *out = std::bit_cast<float>(bits);
        return true;
    }
    bool span_ok(uint64_t offset, uint64_t count, uint64_t stride) const noexcept {
        if (offset > size_) {
            return false;
        }
        if (stride != 0 && count > (size_ - offset) / stride) {
            return false;
        }
        return true;
    }
    uint64_t absolute(uint64_t offset) const noexcept { return base_ + offset; }

private:
    const uint8_t* data_;
    size_t size_;
    uint64_t base_;
};

RootSignatureError blob_error(Status status, uint64_t offset, uint32_t param = kNoIndex, uint32_t range = kNoIndex) {
    RootSignatureError e;
    e.status = status;
    e.byte_offset = offset;
    e.parameter_index = param;
    e.range_index = range;
    return e;
}

RootSignatureError parse_rts0(const BlobReader& in, RootSignatureDesc* out) {
    uint32_t header[6] = {};
    for (uint32_t i = 0; i < 6; ++i) {
        if (!in.u32(i * 4ull, &header[i])) {
            return blob_error(Status::BlobTruncated, in.absolute(i * 4ull));
        }
    }
    const uint32_t version = header[0];
    if (version < 1 || version > 3) {
        return blob_error(Status::UnsupportedVersion, in.absolute(0));
    }
    const uint32_t num_params = header[1];
    const uint32_t params_offset = header[2];
    const uint32_t num_samplers = header[3];
    const uint32_t samplers_offset = header[4];
    const bool v10 = version == 1;
    const bool v12 = version == 3;

    RootSignatureDesc desc;
    desc.version = static_cast<RootSignatureVersion>(version);
    desc.flags = header[5];
    if (!in.span_ok(params_offset, num_params, kRootParameterBytes)) {
        return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(8));
    }
    desc.parameters.resize(num_params);
    for (uint32_t i = 0; i < num_params; ++i) {
        const uint64_t at = static_cast<uint64_t>(params_offset) + static_cast<uint64_t>(i) * kRootParameterBytes;
        uint32_t type = 0;
        uint32_t visibility = 0;
        uint32_t payload = 0;
        in.u32(at, &type);
        in.u32(at + 4, &visibility);
        in.u32(at + 8, &payload);
        RootParameterDesc& p = desc.parameters[i];
        p.parameter_type = static_cast<RootParameterType>(type);
        p.shader_visibility = static_cast<ShaderVisibility>(visibility);
        switch (p.parameter_type) {
        case RootParameterType::DescriptorTable: {
            uint32_t num_ranges = 0;
            uint32_t ranges_offset = 0;
            if (!in.u32(payload, &num_ranges) || !in.u32(payload + 4ull, &ranges_offset)) {
                return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(at + 8), i);
            }
            const uint32_t stride = v10 ? 20u : 24u;
            if (!in.span_ok(ranges_offset, num_ranges, stride)) {
                return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(payload + 4ull), i);
            }
            p.ranges.resize(num_ranges);
            for (uint32_t j = 0; j < num_ranges; ++j) {
                const uint64_t r = static_cast<uint64_t>(ranges_offset) + static_cast<uint64_t>(j) * stride;
                DescriptorRangeDesc& range = p.ranges[j];
                uint32_t range_type = 0;
                in.u32(r, &range_type);
                range.range_type = static_cast<DescriptorRangeType>(range_type);
                in.u32(r + 4, &range.num_descriptors);
                in.u32(r + 8, &range.base_shader_register);
                in.u32(r + 12, &range.register_space);
                if (v10) {
                    range.flags = 0;
                    in.u32(r + 16, &range.offset_in_descriptors_from_table_start);
                } else {
                    in.u32(r + 16, &range.flags);
                    in.u32(r + 20, &range.offset_in_descriptors_from_table_start);
                }
            }
            break;
        }
        case RootParameterType::Constants32Bit:
            if (!in.span_ok(payload, 1, 12)) {
                return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(at + 8), i);
            }
            in.u32(payload, &p.shader_register);
            in.u32(payload + 4ull, &p.register_space);
            in.u32(payload + 8ull, &p.num_32bit_values);
            break;
        case RootParameterType::Cbv:
        case RootParameterType::Srv:
        case RootParameterType::Uav: {
            const uint32_t bytes = v10 ? 8u : 12u;
            if (!in.span_ok(payload, 1, bytes)) {
                return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(at + 8), i);
            }
            in.u32(payload, &p.shader_register);
            in.u32(payload + 4ull, &p.register_space);
            if (!v10) {
                in.u32(payload + 8ull, &p.flags);
            }
            break;
        }
        default:
            return blob_error(Status::InvalidParameterType, in.absolute(at), i);
        }
    }

    const uint32_t sampler_stride = v12 ? kStaticSamplerBytesV12 : kStaticSamplerBytes;
    if (!in.span_ok(samplers_offset, num_samplers, sampler_stride)) {
        return blob_error(Status::BlobOffsetOutOfBounds, in.absolute(16));
    }
    desc.static_samplers.resize(num_samplers);
    for (uint32_t k = 0; k < num_samplers; ++k) {
        const uint64_t s = static_cast<uint64_t>(samplers_offset) + static_cast<uint64_t>(k) * sampler_stride;
        StaticSamplerDesc& d = desc.static_samplers[k];
        uint32_t visibility = 0;
        in.u32(s + 0, &d.filter);
        in.u32(s + 4, &d.address_u);
        in.u32(s + 8, &d.address_v);
        in.u32(s + 12, &d.address_w);
        in.f32(s + 16, &d.mip_lod_bias);
        in.u32(s + 20, &d.max_anisotropy);
        in.u32(s + 24, &d.comparison_func);
        in.u32(s + 28, &d.border_color);
        in.f32(s + 32, &d.min_lod);
        in.f32(s + 36, &d.max_lod);
        in.u32(s + 40, &d.shader_register);
        in.u32(s + 44, &d.register_space);
        in.u32(s + 48, &visibility);
        d.shader_visibility = static_cast<ShaderVisibility>(visibility);
        d.flags = 0;
        if (v12) {
            in.u32(s + 52, &d.flags);
        }
    }
    *out = std::move(desc);
    return RootSignatureError{};
}

class BlobWriter {
public:
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            bytes.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
    }
    void f32(float v) { u32(std::bit_cast<uint32_t>(v)); }
    void patch(size_t offset, uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            bytes[offset + i] = static_cast<uint8_t>(v >> (8 * i));
        }
    }
    uint32_t pos() const { return static_cast<uint32_t>(bytes.size()); }
    std::vector<uint8_t> bytes;
};

}  // namespace

RootSignatureError parse_root_signature_blob(const void* data, size_t size, RootSignatureDesc* out) {
    if (out == nullptr || (data == nullptr && size != 0)) {
        return blob_error(Status::InvalidArgument, 0);
    }
    const auto* bytes = static_cast<const uint8_t*>(data);
    const BlobReader whole(bytes, size, 0);
    uint32_t magic = 0;
    if (!whole.u32(0, &magic)) {
        return blob_error(Status::BlobTruncated, 0);
    }
    if (magic != kFourccDxbc) {
        if (magic < 1 || magic > 3) {
            return blob_error(Status::BlobBadMagic, 0);
        }
        return parse_rts0(whole, out);
    }
    // DXBC container: magic, 16-byte digest, u16 major, u16 minor, u32 total size,
    // u32 part count, u32 part offsets[part count]; each part = fourcc, size, data.
    uint32_t part_count = 0;
    if (!whole.u32(28, &part_count)) {
        return blob_error(Status::BlobTruncated, 28);
    }
    if (!whole.span_ok(32, part_count, 4)) {
        return blob_error(Status::BlobOffsetOutOfBounds, 28);
    }
    for (uint32_t i = 0; i < part_count; ++i) {
        uint32_t part_offset = 0;
        whole.u32(32ull + 4ull * i, &part_offset);
        uint32_t fourcc = 0;
        uint32_t part_size = 0;
        if (!whole.u32(part_offset, &fourcc) || !whole.u32(part_offset + 4ull, &part_size)) {
            return blob_error(Status::BlobOffsetOutOfBounds, 32ull + 4ull * i);
        }
        if (fourcc != kFourccRts0) {
            continue;
        }
        const uint64_t data_offset = part_offset + 8ull;
        if (!whole.span_ok(data_offset, part_size, 1)) {
            return blob_error(Status::BlobOffsetOutOfBounds, part_offset + 4ull);
        }
        const BlobReader part(bytes + data_offset, part_size, data_offset);
        return parse_rts0(part, out);
    }
    return blob_error(Status::BlobMissingRootSignaturePart, 0);
}

std::vector<uint8_t> serialize_root_signature(const RootSignatureDesc& desc) {
    const uint32_t version = static_cast<uint32_t>(desc.version);
    const bool v10 = version == 1;
    const bool v12 = version == 3;
    BlobWriter w;
    const uint32_t num_params = static_cast<uint32_t>(desc.parameters.size());
    const uint32_t num_samplers = static_cast<uint32_t>(desc.static_samplers.size());
    w.u32(version);
    w.u32(num_params);
    w.u32(kRts0HeaderBytes);
    w.u32(num_samplers);
    const size_t samplers_offset_at = w.pos();
    w.u32(0);
    w.u32(desc.flags);
    const uint32_t params_at = w.pos();
    for (uint32_t i = 0; i < num_params; ++i) {
        w.u32(static_cast<uint32_t>(desc.parameters[i].parameter_type));
        w.u32(static_cast<uint32_t>(desc.parameters[i].shader_visibility));
        w.u32(0);  // payload offset, patched below
    }
    for (uint32_t i = 0; i < num_params; ++i) {
        const RootParameterDesc& p = desc.parameters[i];
        w.patch(params_at + i * kRootParameterBytes + 8, w.pos());
        switch (p.parameter_type) {
        case RootParameterType::DescriptorTable:
            w.u32(static_cast<uint32_t>(p.ranges.size()));
            w.u32(w.pos() + 4);
            for (const DescriptorRangeDesc& r : p.ranges) {
                w.u32(static_cast<uint32_t>(r.range_type));
                w.u32(r.num_descriptors);
                w.u32(r.base_shader_register);
                w.u32(r.register_space);
                if (!v10) {
                    w.u32(r.flags);
                }
                w.u32(r.offset_in_descriptors_from_table_start);
            }
            break;
        case RootParameterType::Constants32Bit:
            w.u32(p.shader_register);
            w.u32(p.register_space);
            w.u32(p.num_32bit_values);
            break;
        default:
            w.u32(p.shader_register);
            w.u32(p.register_space);
            if (!v10) {
                w.u32(p.flags);
            }
            break;
        }
    }
    w.patch(samplers_offset_at, w.pos());
    for (const StaticSamplerDesc& s : desc.static_samplers) {
        w.u32(s.filter);
        w.u32(s.address_u);
        w.u32(s.address_v);
        w.u32(s.address_w);
        w.f32(s.mip_lod_bias);
        w.u32(s.max_anisotropy);
        w.u32(s.comparison_func);
        w.u32(s.border_color);
        w.f32(s.min_lod);
        w.f32(s.max_lod);
        w.u32(s.shader_register);
        w.u32(s.register_space);
        w.u32(static_cast<uint32_t>(s.shader_visibility));
        if (v12) {
            w.u32(s.flags);
        }
    }
    return std::move(w.bytes);
}

// ===========================================================================
// RootArgumentState
// ===========================================================================

namespace {

const RootArgument kEmptyArgument{};

uint32_t heap_slot(DescriptorHeapType type) noexcept {
    return type == DescriptorHeapType::Sampler ? 1u : 0u;
}

}  // namespace

void RootArgumentState::reset() noexcept {
    for (PointState& p : points_) {
        p = PointState{};
    }
    heaps_ = {};
}

Status RootArgumentState::set_descriptor_heaps(uint32_t count, DescriptorHeap* const* heaps) noexcept {
    if (count > 2 || (count > 0 && heaps == nullptr)) {
        return Status::InvalidArgument;
    }
    std::array<DescriptorHeap*, 2> next{};
    for (uint32_t i = 0; i < count; ++i) {
        DescriptorHeap* heap = heaps[i];
        if (heap == nullptr) {
            return Status::InvalidArgument;
        }
        if (heap->type() != DescriptorHeapType::CbvSrvUav && heap->type() != DescriptorHeapType::Sampler) {
            return Status::WrongHeapType;
        }
        if (!heap->shader_visible()) {
            return Status::HeapNotShaderVisible;
        }
        const uint32_t slot = heap_slot(heap->type());
        if (next[slot] != nullptr) {
            return Status::InvalidArgument;
        }
        next[slot] = heap;
    }
    for (uint32_t slot = 0; slot < 2; ++slot) {
        if (next[slot] == heaps_[slot] || heaps_[slot] == nullptr) {
            continue;
        }
        for (PointState& p : points_) {
            if (p.signature == nullptr) {
                continue;
            }
            for (uint32_t i = 0; i < p.signature->parameter_count(); ++i) {
                RootArgument& arg = p.args[i];
                if (arg.is_set && arg.heap == heaps_[slot]) {
                    arg = RootArgument{};
                    p.dirty |= 1ull << i;
                }
            }
        }
    }
    heaps_ = next;
    return Status::Ok;
}

DescriptorHeap* RootArgumentState::bound_heap(DescriptorHeapType type) const noexcept {
    if (type != DescriptorHeapType::CbvSrvUav && type != DescriptorHeapType::Sampler) {
        return nullptr;
    }
    return heaps_[heap_slot(type)];
}

Status RootArgumentState::set_root_signature(BindPoint bind_point, const RootSignature* signature) noexcept {
    if (signature == nullptr) {
        return Status::InvalidArgument;
    }
    PointState& p = point(bind_point);
    if (p.signature == signature) {
        return Status::Ok;
    }
    p = PointState{};
    p.signature = signature;
    const uint32_t n = signature->parameter_count();
    p.dirty = n >= 64 ? ~0ull : ((1ull << n) - 1);
    return Status::Ok;
}

const RootSignature* RootArgumentState::root_signature(BindPoint bind_point) const noexcept {
    return point(bind_point).signature;
}

Status RootArgumentState::set_descriptor_table(
    BindPoint bind_point,
    uint32_t parameter_index,
    GpuDescriptorHandle base) noexcept {
    PointState& p = point(bind_point);
    if (p.signature == nullptr) {
        return Status::RootSignatureNotSet;
    }
    if (parameter_index >= p.signature->parameter_count()) {
        return Status::InvalidRootParameterIndex;
    }
    const RootSignature::ParameterInfo& info = p.signature->parameter(parameter_index);
    if (info.type != RootParameterType::DescriptorTable) {
        return Status::RootParameterTypeMismatch;
    }
    const uint32_t hi = static_cast<uint32_t>(base.ptr >> 32);
    if ((hi & kTagMask) != kGpuTag) {
        return Status::InvalidHandle;
    }
    const uint32_t serial = hi & ~kTagMask;
    DescriptorHeap* heap = heaps_[heap_slot(info.table_heap_type)];
    if (heap == nullptr || heap->serial() != serial) {
        DescriptorHeap* other = heaps_[heap_slot(info.table_heap_type) ^ 1u];
        if (other != nullptr && other->serial() == serial) {
            return Status::WrongHeapType;
        }
        return Status::HeapNotBound;
    }
    const uint32_t offset = static_cast<uint32_t>(base.ptr);
    const uint32_t inc = heap->increment();
    if ((offset & (inc - 1u)) != 0) {
        return Status::MisalignedHandle;
    }
    const uint32_t index = offset >> increment_shift(inc);
    // Only the base must lie in the heap: D3D12 does not validate a table's declared extent when it
    // is set (titles place large bindless ranges near the heap end and touch only the slots inside
    // it). Slots past the end resolve as null descriptors when the bind group is built.
    if (index >= heap->capacity()) {
        return note_out_of_range();
    }
    RootArgument& arg = p.args[parameter_index];
    if (!(arg.is_set && arg.heap == heap && arg.base_index == index)) {
        arg = RootArgument{heap, index, 0, true};
        p.dirty |= 1ull << parameter_index;
    }
    return Status::Ok;
}

Status RootArgumentState::set_root_view(
    BindPoint bind_point,
    uint32_t parameter_index,
    RootParameterType view_type,
    uint64_t gpu_address) noexcept {
    if (view_type != RootParameterType::Cbv && view_type != RootParameterType::Srv &&
        view_type != RootParameterType::Uav) {
        return Status::InvalidArgument;
    }
    PointState& p = point(bind_point);
    if (p.signature == nullptr) {
        return Status::RootSignatureNotSet;
    }
    if (parameter_index >= p.signature->parameter_count()) {
        return Status::InvalidRootParameterIndex;
    }
    if (p.signature->parameter(parameter_index).type != view_type) {
        return Status::RootParameterTypeMismatch;
    }
    RootArgument& arg = p.args[parameter_index];
    if (!(arg.is_set && arg.gpu_address == gpu_address)) {
        arg = RootArgument{nullptr, 0, gpu_address, true};
        p.dirty |= 1ull << parameter_index;
    }
    return Status::Ok;
}

Status RootArgumentState::set_root_constants(
    BindPoint bind_point,
    uint32_t parameter_index,
    uint32_t num_values,
    const uint32_t* values,
    uint32_t dest_offset) noexcept {
    PointState& p = point(bind_point);
    if (p.signature == nullptr) {
        return Status::RootSignatureNotSet;
    }
    if (parameter_index >= p.signature->parameter_count()) {
        return Status::InvalidRootParameterIndex;
    }
    const RootSignature::ParameterInfo& info = p.signature->parameter(parameter_index);
    if (info.type != RootParameterType::Constants32Bit) {
        return Status::RootParameterTypeMismatch;
    }
    if (num_values > 0 && values == nullptr) {
        return Status::InvalidArgument;
    }
    if (static_cast<uint64_t>(dest_offset) + num_values > info.num_32bit_values) {
        return Status::ConstantsOutOfRange;
    }
    uint32_t* dst = p.constants.data() + info.constants_offset + dest_offset;
    RootArgument& arg = p.args[parameter_index];
    const bool changed = num_values > 0 && std::memcmp(dst, values, static_cast<size_t>(num_values) * 4u) != 0;
    if (changed) {
        std::memcpy(dst, values, static_cast<size_t>(num_values) * 4u);
    }
    if (changed || !arg.is_set) {
        arg.is_set = true;
        p.dirty |= 1ull << parameter_index;
    }
    return Status::Ok;
}

const RootArgument& RootArgumentState::argument(BindPoint bind_point, uint32_t parameter_index) const noexcept {
    const PointState& p = point(bind_point);
    if (p.signature == nullptr || parameter_index >= p.signature->parameter_count()) {
        return kEmptyArgument;
    }
    return p.args[parameter_index];
}

std::span<const uint32_t> RootArgumentState::root_constants(
    BindPoint bind_point,
    uint32_t parameter_index) const noexcept {
    const PointState& p = point(bind_point);
    if (p.signature == nullptr || parameter_index >= p.signature->parameter_count()) {
        return {};
    }
    const RootSignature::ParameterInfo& info = p.signature->parameter(parameter_index);
    if (info.type != RootParameterType::Constants32Bit) {
        return {};
    }
    return std::span<const uint32_t>(p.constants.data() + info.constants_offset, info.num_32bit_values);
}

uint64_t RootArgumentState::dirty_parameters(BindPoint bind_point) const noexcept {
    return point(bind_point).dirty;
}

void RootArgumentState::clear_dirty(BindPoint bind_point) noexcept {
    point(bind_point).dirty = 0;
}

uint64_t RootArgumentState::unset_parameters(BindPoint bind_point) const noexcept {
    const PointState& p = point(bind_point);
    if (p.signature == nullptr) {
        return 0;
    }
    uint64_t mask = 0;
    for (uint32_t i = 0; i < p.signature->parameter_count(); ++i) {
        if (!p.args[i].is_set) {
            mask |= 1ull << i;
        }
    }
    return mask;
}

// ===========================================================================
// BindGroupCache
// ===========================================================================

namespace {

SamplerDesc static_sampler_to_desc(const StaticSamplerDesc& s) noexcept {
    SamplerDesc d;
    d.filter = s.filter;
    d.address_u = s.address_u;
    d.address_v = s.address_v;
    d.address_w = s.address_w;
    d.mip_lod_bias = s.mip_lod_bias;
    d.max_anisotropy = s.max_anisotropy;
    d.comparison_func = s.comparison_func;
    const bool white = s.border_color == 2 || s.border_color == 4;
    const bool opaque = s.border_color != 0;
    const float rgb = white ? 1.0f : 0.0f;
    d.border_color[0] = rgb;
    d.border_color[1] = rgb;
    d.border_color[2] = rgb;
    d.border_color[3] = opaque ? 1.0f : 0.0f;
    d.min_lod = s.min_lod;
    d.max_lod = s.max_lod;
    d.flags = s.flags;
    return d;
}

DescriptorKind expected_descriptor_kind(DescriptorRangeType type) noexcept {
    switch (type) {
    case DescriptorRangeType::Srv: return DescriptorKind::Srv;
    case DescriptorRangeType::Uav: return DescriptorKind::Uav;
    case DescriptorRangeType::Cbv: return DescriptorKind::Cbv;
    case DescriptorRangeType::Sampler: return DescriptorKind::Sampler;
    }
    return DescriptorKind::Empty;
}

void translate_view(
    const ViewDescriptor& v,
    DescriptorRangeType range_type,
    GpuVaResolver resolver,
    void* user,
    BindGroupEntry* e,
    bool allow_any_readonly_buffer = false) noexcept {
    e->view = v;
    e->kind = BindResourceKind::Null;
    const bool kind_ok =
        v.kind == expected_descriptor_kind(range_type) ||
        (allow_any_readonly_buffer &&
         (v.kind == DescriptorKind::Srv || v.kind == DescriptorKind::Cbv ||
          (v.kind == DescriptorKind::Uav && v.dimension == ViewDimension::Buffer)));
    if (!kind_ok) {
        return;
    }
    if (v.kind == DescriptorKind::Cbv) {
        GpuVaResolution res;
        if (v.first_element_or_address != 0 && resolver != nullptr &&
            resolver(user, v.first_element_or_address, &res)) {
            e->kind = BindResourceKind::Buffer;
            e->resource_id = res.resource_id;
            e->offset = res.offset;
            e->size = v.num_elements_or_size;
        } else if (v.resource_id != 0) {
            // A CBV at an address in no buffer, relocated by the slot source: its home.
            e->kind = BindResourceKind::Buffer;
            e->resource_id = v.resource_id;
            e->offset = v.counter_offset_in_bytes;
            e->size = v.num_elements_or_size;
        }
        return;
    }
    if (v.resource_id == 0) {
        return;
    }
    e->resource_id = v.resource_id;
    if (v.dimension == ViewDimension::Buffer) {
        e->kind = BindResourceKind::Buffer;
        uint64_t element_size = 0;
        if (v.structure_byte_stride != 0) {
            element_size = v.structure_byte_stride;
        } else if ((v.flags & BufferViewFlags::Raw) != 0) {
            element_size = 4;
        } else if (v.format != 0) {
            element_size = dxgi_typed_buffer_element_bytes(v.format);
        }
        e->offset = v.first_element_or_address * element_size;
        e->size = static_cast<uint64_t>(v.num_elements_or_size) * element_size;
        return;
    }
    e->kind = BindResourceKind::TextureView;
}

// One descriptor-table entry of a bind group: slot `index` of `heap`, from the registry record or
// (when `source` reads the heap) from descriptor memory.
void table_entry(const DescriptorSlotSource* source,
                 const DescriptorHeap& heap,
                 uint32_t index,
                 DescriptorRangeType register_class,
                 GpuVaResolver resolver,
                 void* user,
                 BindGroupEntry* e,
                 bool allow_any_readonly_buffer = false) {
    e->kind = BindResourceKind::Null;
    if (index >= heap.capacity()) {
        return;
    }
    if (source != nullptr && source->reads(heap)) {
        if (register_class == DescriptorRangeType::Sampler) {
            SamplerDesc s;
            if (source->sampler(heap, index, &s)) {
                e->kind = BindResourceKind::Sampler;
                e->sampler = s;
            }
        } else {
            translate_view(source->view(heap, index, register_class), register_class, resolver, user, e,
                           allow_any_readonly_buffer);
        }
        return;
    }
    if (register_class == DescriptorRangeType::Sampler) {
        const SamplerDescriptor* s = heap.sampler(index);
        if (s != nullptr && s->kind == DescriptorKind::Sampler) {
            e->kind = BindResourceKind::Sampler;
            e->sampler = s->desc;
        }
    } else if (const ViewDescriptor* v = heap.view(index)) {
        translate_view(*v, register_class, resolver, user, e, allow_any_readonly_buffer);
    }
}

uint64_t hash_key(const std::vector<uint64_t>& key) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(key.size()) * 0xbf58476d1ce4e5b9ull);
    for (uint64_t v : key) {
        v += 0x9e3779b97f4a7c15ull;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
        v ^= v >> 31;
        h ^= v;
        h = std::rotl(h, 27) * 5u + 0x52dce729u;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    return h;
}

bool bind_group_entry_equal(const BindGroupEntry& a, const BindGroupEntry& b) noexcept {
    return a.binding == b.binding && a.kind == b.kind && a.resource_id == b.resource_id &&
           a.root_parameter_index == b.root_parameter_index &&
           a.root_constants_dword_offset == b.root_constants_dword_offset && a.offset == b.offset &&
           a.size == b.size && std::memcmp(&a.view, &b.view, sizeof(ViewDescriptor)) == 0 &&
           std::memcmp(&a.sampler, &b.sampler, sizeof(SamplerDesc)) == 0;
}

bool bind_group_entries_equal(const std::vector<BindGroupEntry>& a, const std::vector<BindGroupEntry>& b) noexcept {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (!bind_group_entry_equal(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

BindGroupPlan BindGroupPlan::build(
    const RootSignature& signature,
    std::span<const ShaderBinding> bindings,
    uint32_t stage_mask) {
    BindGroupPlan plan;
    plan.signature_hash_ = signature.hash();
    plan.entries_.reserve(bindings.size());
    const bool compute = (stage_mask & WebGpuStage::Compute) != 0;
    const auto note_unresolved = [&plan](const ShaderBinding& b, const char* why) {
        static constexpr const char* kClass[4] = {"SRV", "UAV", "CBV", "sampler"};
        ++plan.unresolved_;
        const uint32_t reason_bit = b.unresolved_reason < 32u ? static_cast<uint32_t>(b.unresolved_reason) : 0u;
        plan.unresolved_reason_mask_ |= (1u << reason_bit);
        plan.unresolved_detail_ += "b" + std::to_string(b.binding) + " " + kClass[static_cast<uint32_t>(b.register_class) & 3u] +
                                   " space " + std::to_string(b.register_space) + " reg " +
                                   std::to_string(b.shader_register) + " (" + why + "); ";
    };
    for (const ShaderBinding& b : bindings) {
        PlanEntry e;
        e.binding = b.binding;
        e.register_class = b.root_constants ? DescriptorRangeType::Cbv : b.register_class;
        if (b.inline_sampler) {
            e.source = PlanSource::InlineSampler;
            e.register_class = DescriptorRangeType::Sampler;
            e.sampler = b.sampler;
            plan.entries_.push_back(e);
            continue;
        }
        if (b.cube_array_lut) { e.source = PlanSource::CubeArrayLut; plan.has_heap_indexed_ = true; plan.entries_.push_back(e); continue; }
        if (b.sbuf_stride_table) { e.source = PlanSource::SbufStrideTable; plan.entries_.push_back(e); continue; }
        if (b.heap != HeapAccess::None && b.index_chain != 0) {
            // Index chain (#2419): joined against this root signature already. Its reads degrade to a
            // counted miss (null entry), so none of its parameters joins parameter_mask_.
            e.source = PlanSource::HeapIndexed;
            e.index_chain = b.index_chain;
            plan.has_heap_indexed_ = true;
            plan.entries_.push_back(e);
            continue;
        }
        if (b.heap != HeapAccess::None) {
            // Heap-indexed: the index is a root constant or a constant-buffer dword; the descriptor
            // comes from the bound heap.
            bool index_ok = b.heap_index_source == HeapIndexSource::Constant;
            if (!index_ok && b.heap_index_source == HeapIndexSource::CbTable &&
                b.heap_index_parameter == kNoIndex &&
                (signature.desc().flags & RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed) != 0) {
                // SM 6.6 CBV stored directly inside the bound CBV/SRV/UAV descriptor heap
                // (slot b.cb_table_slot of ResourceDescriptorHeap, no root-table parameter).
                index_ok = b.cb_byte_offset % 4 == 0 && b.cb_bit_offset < 32 && b.cb_mask != 0;
            } else if (!index_ok && b.heap_index_parameter < signature.parameter_count()) {
                const auto& ip = signature.parameter(b.heap_index_parameter);
                switch (b.heap_index_source) {
                case HeapIndexSource::RootConstantIndex:
                    index_ok = ip.type == RootParameterType::Constants32Bit && b.heap_index_dword < ip.num_32bit_values;
                    break;
                case HeapIndexSource::CbRootConstants:
                    index_ok = ip.type == RootParameterType::Constants32Bit && b.cb_byte_offset % 4 == 0 &&
                               b.cb_byte_offset / 4 < ip.num_32bit_values;
                    break;
                case HeapIndexSource::CbRootDescriptor:
                    index_ok = (ip.type == RootParameterType::Cbv || ip.type == RootParameterType::Srv ||
                                ip.type == RootParameterType::Uav) && b.cb_byte_offset % 4 == 0;
                    break;
                case HeapIndexSource::CbTable:
                    index_ok = ip.type == RootParameterType::DescriptorTable &&
                               ip.table_heap_type == DescriptorHeapType::CbvSrvUav && b.cb_byte_offset % 4 == 0;
                    break;
                case HeapIndexSource::Constant:
                    break;
                }
                index_ok = index_ok && (b.heap_index_source == HeapIndexSource::RootConstantIndex ||
                                        (b.cb_bit_offset < 32 && b.cb_mask != 0));
            }
            if (index_ok && b.cb_index_stride != 0 && b.cb_outer_stride != 0) {
                index_ok = false;  // index_offset and cbv_index_offset are mutually exclusive
            }
            if (index_ok && b.cb_index_stride != 0) {
                index_ok = b.heap_index_source != HeapIndexSource::RootConstantIndex &&
                           b.heap_index_source != HeapIndexSource::Constant &&
                           is_valid_cb_index_stride(b.cb_index_stride) &&
                           b.cb_index_parameter < signature.parameter_count() &&
                           signature.parameter(b.cb_index_parameter).type == RootParameterType::Constants32Bit &&
                           b.cb_index_dword < signature.parameter(b.cb_index_parameter).num_32bit_values;
            }
            if (index_ok && b.cb_outer_stride != 0) {
                bool outer_ok = b.heap_index_source != HeapIndexSource::RootConstantIndex &&
                                b.heap_index_source != HeapIndexSource::Constant &&
                                is_valid_cb_index_stride(b.cb_outer_stride) &&
                                b.cb_outer_byte_offset % 4 == 0 && b.cb_outer_bit_offset < 32 &&
                                b.cb_outer_mask != 0;
                if (outer_ok) {
                    if (b.cb_outer_source == HeapIndexSource::CbTable && b.cb_outer_parameter == kNoIndex &&
                        (signature.desc().flags & RootSignatureFlags::CbvSrvUavHeapDirectlyIndexed) != 0) {
                        // SM 6.6 outer CBV stored directly inside the bound CBV/SRV/UAV descriptor heap.
                    } else if (b.cb_outer_parameter < signature.parameter_count()) {
                        const auto& op = signature.parameter(b.cb_outer_parameter);
                        switch (b.cb_outer_source) {
                        case HeapIndexSource::CbRootConstants:
                            outer_ok = op.type == RootParameterType::Constants32Bit &&
                                       b.cb_outer_byte_offset / 4 < op.num_32bit_values;
                            break;
                        case HeapIndexSource::CbRootDescriptor:
                            outer_ok = op.type == RootParameterType::Cbv || op.type == RootParameterType::Srv ||
                                       op.type == RootParameterType::Uav;
                            break;
                        case HeapIndexSource::CbTable:
                            outer_ok = op.type == RootParameterType::DescriptorTable &&
                                       op.table_heap_type == DescriptorHeapType::CbvSrvUav;
                            break;
                        case HeapIndexSource::RootConstantIndex:
                        case HeapIndexSource::Constant:
                            outer_ok = false;
                            break;
                        }
                    } else {
                        outer_ok = false;
                    }
                }
                if (outer_ok && b.cb_outer_index_stride != 0) {
                    outer_ok = is_valid_cb_index_stride(b.cb_outer_index_stride) &&
                               b.cb_outer_index_parameter < signature.parameter_count() &&
                               signature.parameter(b.cb_outer_index_parameter).type == RootParameterType::Constants32Bit &&
                               b.cb_outer_index_dword < signature.parameter(b.cb_outer_index_parameter).num_32bit_values;
                }
                index_ok = outer_ok;
            }
            if (index_ok && b.heap_shift < 32 &&
                (b.heap == HeapAccess::Sampler) == (b.register_class == DescriptorRangeType::Sampler)) {
                e.source = PlanSource::HeapIndexed; e.allow_any_readonly_buffer = b.allow_any_readonly_buffer;
                plan.has_heap_indexed_ = true;
                e.root_parameter_index = b.heap_index_source == HeapIndexSource::Constant ? kNoIndex
                                                                                           : b.heap_index_parameter;
                e.heap_dword = (b.heap_index_source == HeapIndexSource::RootConstantIndex ||
                                b.heap_index_source == HeapIndexSource::Constant)
                                   ? b.heap_index_dword
                                   : 0;
                e.heap_shift = b.heap_shift;
                e.heap_stride = b.heap_stride;
                e.heap_index_source = b.heap_index_source;
                e.heap_index_bias = b.array_index;
                if (b.heap_index_source != HeapIndexSource::RootConstantIndex &&
                    b.heap_index_source != HeapIndexSource::Constant) {
                    e.table_offset = b.heap_index_source == HeapIndexSource::CbTable ? b.cb_table_slot : 0;
                    e.cb_byte_offset = b.cb_byte_offset;
                    e.cb_bit_offset = b.cb_bit_offset;
                    e.cb_mask = b.cb_mask;
                    if (b.cb_index_stride != 0) {
                        e.cb_index_parameter = b.cb_index_parameter;
                        e.cb_index_dword = b.cb_index_dword;
                        e.cb_index_stride = b.cb_index_stride;
                    } else if (b.cb_outer_stride != 0) {
                        e.cb_outer_source = b.cb_outer_source;
                        e.cb_outer_parameter = b.cb_outer_parameter;
                        e.cb_outer_table_slot =
                            b.cb_outer_source == HeapIndexSource::CbTable ? b.cb_outer_table_slot : 0;
                        e.cb_outer_byte_offset = b.cb_outer_byte_offset;
                        e.cb_outer_bit_offset = b.cb_outer_bit_offset;
                        e.cb_outer_mask = b.cb_outer_mask;
                        e.cb_outer_stride = b.cb_outer_stride;
                        if (b.cb_outer_index_stride != 0) {
                            e.cb_outer_index_parameter = b.cb_outer_index_parameter;
                            e.cb_outer_index_dword = b.cb_outer_index_dword;
                            e.cb_outer_index_stride = b.cb_outer_index_stride;
                        }
                    }
                }
                if (e.root_parameter_index != kNoIndex) {
                    plan.parameter_mask_ |= 1ull << e.root_parameter_index;
                }
                // Note: cb_index_parameter, cb_outer_parameter, and cb_outer_index_parameter are
                // intentionally omitted from parameter_mask_ so an unset offset parameter degrades
                // gracefully to a counted CB miss (Status::Ok + Null entry) rather than failing
                // the draw with RootArgumentNotSet.
            } else {
                note_unresolved(b, "heap index source not in the root signature");
            }
            plan.entries_.push_back(e);
            continue;
        }
        if (b.table_parameter != kNoIndex) {
            // Direct table slot: the descriptor at that offset from the table's base, whatever
            // ranges the root signature declares (the heap type must match the class).
            const bool sampler = b.register_class == DescriptorRangeType::Sampler;
            if (b.table_parameter < signature.parameter_count() &&
                signature.parameter(b.table_parameter).type == RootParameterType::DescriptorTable &&
                (signature.parameter(b.table_parameter).table_heap_type == DescriptorHeapType::Sampler) == sampler) {
                e.source = PlanSource::DescriptorTable;
                e.root_parameter_index = b.table_parameter;
                e.table_offset = b.table_slot;
                e.allow_any_readonly_buffer = b.allow_any_readonly_buffer;
                plan.parameter_mask_ |= 1ull << e.root_parameter_index;
                plan.bound_parameter_mask_ |= 1ull << e.root_parameter_index;
            } else {
                note_unresolved(b, "table parameter is not a matching descriptor table");
            }
            plan.entries_.push_back(e);
            continue;
        }
        const BindingSlot* slot = nullptr;
        uint32_t table_offset = 0;
        if (b.root_constants) {
            const BindingSlot* fallback_slot = nullptr;
            for (const BindingSlot& s : signature.layout().slots) {
                if (s.source != SlotSource::RootConstants ||
                    (!compute && (webgpu_stage_mask(s.visibility) & stage_mask) == 0)) {
                    continue;
                }
                if (fallback_slot == nullptr) {
                    fallback_slot = &s;
                }
                if (b.shader_register != kNoIndex && s.base_register == b.shader_register &&
                    s.register_space == b.register_space) {
                    slot = &s;
                    break;
                }
            }
            if (slot == nullptr) {
                slot = fallback_slot;
            }
        } else {
            slot = signature.layout().find(b.register_class, b.register_space, b.shader_register, stage_mask,
                                           &table_offset);
        }
        if (slot == nullptr) {
            note_unresolved(b, b.root_constants ? "no root constants" : "no root slot");
        } else {
            e.root_parameter_index = slot->root_parameter_index;
            switch (slot->source) {
            case SlotSource::DescriptorTable:
                e.source = PlanSource::DescriptorTable;
                e.table_offset = table_offset;
                break;
            case SlotSource::RootDescriptor:
                e.source = PlanSource::RootDescriptor; e.allow_any_readonly_buffer = b.allow_any_readonly_buffer;
                break;
            case SlotSource::RootConstants:
                e.source = PlanSource::RootConstants;
                e.root_constants_dword_offset = b.root_constants_dword_offset;
                break;
            case SlotSource::StaticSampler:
                e.source = PlanSource::StaticSampler;
                break;
            }
            if (e.source != PlanSource::StaticSampler) {
                plan.parameter_mask_ |= 1ull << e.root_parameter_index;
                plan.bound_parameter_mask_ |= 1ull << e.root_parameter_index;
            }
        }
        plan.entries_.push_back(e);
    }
    std::stable_sort(plan.entries_.begin(), plan.entries_.end(),
                     [](const PlanEntry& a, const PlanEntry& b) { return a.binding < b.binding; });

    // One window per table parameter covering every offset the plan reads, plus minimal contiguous
    // slot runs (table_runs_) so sparse table bindings never check or snapshot unused gap slots.
    std::vector<uint32_t> table_offsets;
    for (uint32_t i = 0; i < signature.parameter_count(); ++i) {
        if ((plan.parameter_mask_ & (1ull << i)) == 0 ||
            signature.parameter(i).type != RootParameterType::DescriptorTable) {
            continue;
        }
        table_offsets.clear();
        for (const PlanEntry& e : plan.entries_) {
            if (e.source == PlanSource::DescriptorTable && e.root_parameter_index == i) {
                table_offsets.push_back(e.table_offset);
            }
        }
        if (!table_offsets.empty()) {  // a table only a CB-indexed entry reads its index through binds no slot
            std::sort(table_offsets.begin(), table_offsets.end());
            table_offsets.erase(std::unique(table_offsets.begin(), table_offsets.end()), table_offsets.end());
            const uint32_t lo = table_offsets.front();
            const uint32_t hi = table_offsets.back();
            const uint32_t span = hi - lo;
            const uint32_t count = span == 0xffffffffu ? 0xffffffffu : span + 1u;
            plan.windows_.push_back(TableWindow{i, lo, count});
            uint32_t run_lo = table_offsets[0];
            uint32_t run_hi = table_offsets[0];
            for (size_t k = 1; k < table_offsets.size(); ++k) {
                if (static_cast<uint64_t>(table_offsets[k]) == static_cast<uint64_t>(run_hi) + 1ull) {
                    run_hi = table_offsets[k];
                } else {
                    const uint32_t rspan = run_hi - run_lo;
                    plan.table_runs_.push_back(TableWindow{i, run_lo, rspan == 0xffffffffu ? 0xffffffffu : rspan + 1u});
                    run_lo = run_hi = table_offsets[k];
                }
            }
            const uint32_t rspan = run_hi - run_lo;
            plan.table_runs_.push_back(TableWindow{i, run_lo, rspan == 0xffffffffu ? 0xffffffffu : rspan + 1u});
        }
    }

    Fnv64 h;
    h.u64(plan.signature_hash_);
    h.u32(static_cast<uint32_t>(plan.entries_.size()));
    for (const PlanEntry& e : plan.entries_) {
        h.u32(e.binding);
        h.u32(static_cast<uint32_t>(e.source));
        h.u32(static_cast<uint32_t>(e.register_class));
        h.u32(e.root_parameter_index);
        h.u32(e.root_constants_dword_offset);
        h.u32(e.table_offset);
        h.byte(e.allow_any_readonly_buffer ? 1u : 0u);
        h.u32(e.heap_dword);
        h.u32(e.heap_shift);
        h.u32(static_cast<uint32_t>(e.heap_index_source));
        h.u32(e.cb_byte_offset);
        h.u32(e.cb_bit_offset);
        h.u32(e.cb_mask);
        h.u32(e.cb_index_parameter);
        h.u32(e.cb_index_dword);
        h.u32(e.cb_index_stride);
        h.u32(e.heap_index_bias);
        h.u32(e.heap_stride);
        h.u32(e.index_chain);
        if (e.cb_outer_stride != 0) {
            h.u32(static_cast<uint32_t>(e.cb_outer_source));
            h.u32(e.cb_outer_parameter);
            h.u32(e.cb_outer_table_slot);
            h.u32(e.cb_outer_byte_offset);
            h.u32(e.cb_outer_bit_offset);
            h.u32(e.cb_outer_mask);
            h.u32(e.cb_outer_stride);
            h.u32(e.cb_outer_index_parameter);
            h.u32(e.cb_outer_index_dword);
            h.u32(e.cb_outer_index_stride);
        }
        if (e.source == PlanSource::InlineSampler) {
            uint32_t words[sizeof(SamplerDesc) / 4] = {};
            std::memcpy(words, &e.sampler, sizeof(words));
            for (uint32_t w : words) {
                h.u32(w);
            }
        }
    }
    plan.hash_ = h.h;
    return plan;
}

namespace {

// Stack-allocated memoization across entries of a single BindGroupCache::get_or_build call:
// eliminates redundant CbTable buffer descriptor decodes (`source->buffer_va_and_size`) and guest
// dword reads (`source->read_gpu_memory`) across LaneIndexed windows, up to 8-CBV index chains,
// and bounded lane_indexed expansions (16 tables / 32 dwords) sharing base CBV/material tables.
struct CbvReadMemo {
    struct TableEntry {
        bool valid = false;
        bool ok = false;
        uint32_t param = kNoIndex;
        uint32_t table_offset = 0;
        uint64_t gpu_va = 0;
        uint64_t byte_size = 0;
    };
    struct DwordEntry {
        bool valid = false;
        HeapIndexSource source = HeapIndexSource::RootConstantIndex;
        uint32_t param = kNoIndex;
        uint32_t table_offset = 0;
        uint64_t eff_offset = 0;
        bool ok = false;
        uint32_t val = 0;
    };
    TableEntry tables[16]{};
    uint8_t next_table = 0;
    DwordEntry dwords[32]{};
    uint8_t next_dword = 0;
};

bool add_rc_index_offset(const RootArgumentState& state, BindPoint bind_point, uint32_t rc_param, uint32_t rc_dword,
                         uint32_t rc_stride, uint64_t* eff_byte_offset) noexcept {
    if (rc_stride == 0) {
        return true;
    }
    const RootArgument& idx_arg = state.argument(bind_point, rc_param);
    if (!idx_arg.is_set) {
        return false;
    }
    const std::span<const uint32_t> idx_values = state.root_constants(bind_point, rc_param);
    if (rc_dword >= idx_values.size()) {
        return false;
    }
    const uint32_t rc_val = idx_values[rc_dword];
    const uint64_t scaled = (rc_stride == 1u)
                                ? uint64_t{rc_val & ~3u}
                                : uint64_t{rc_val} * uint64_t{rc_stride};
    if (scaled > UINT64_MAX - *eff_byte_offset) {
        return false;
    }
    *eff_byte_offset += scaled;
    return *eff_byte_offset <= UINT64_MAX - 4u;
}

bool read_cbv_dword_at(const RootArgumentState& state, BindPoint bind_point, HeapIndexSource cbv_source,
                       uint32_t param, uint32_t table_offset, uint64_t eff_byte_offset,
                       const DescriptorSlotSource* source, uint32_t* dword, CbvReadMemo* memo,
                       bool note_fail = false) {
    using cbv_slot_read::CbvFailReason;
    auto fail = [&](CbvFailReason r) { if (note_fail) cbv_slot_read::note_cbv_unavailable_reason(r); return false; };
    switch (cbv_source) {
    case HeapIndexSource::RootConstantIndex:
    case HeapIndexSource::Constant:
        return false;
    case HeapIndexSource::CbRootConstants: {
        if (param == kNoIndex) return fail(CbvFailReason::ConstUnset);
        const RootArgument& arg = state.argument(bind_point, param);
        if (!arg.is_set) return fail(CbvFailReason::ConstUnset);
        const std::span<const uint32_t> values = state.root_constants(bind_point, param);
        const uint64_t dword_idx = eff_byte_offset / 4u;
        if (dword_idx >= values.size()) return fail(CbvFailReason::ConstOob);
        *dword = values[static_cast<size_t>(dword_idx)];
        return true;
    }
    case HeapIndexSource::CbRootDescriptor: {
        if (memo != nullptr) {
            for (const auto& d : memo->dwords) {
                if (d.valid && d.source == HeapIndexSource::CbRootDescriptor && d.param == param &&
                    d.eff_offset == eff_byte_offset) {
                    *dword = d.val;
                    if (!d.ok && note_fail) {
                        const bool set = param != kNoIndex && state.argument(bind_point, param).is_set &&
                                         state.argument(bind_point, param).gpu_address != 0;
                        cbv_slot_read::note_cbv_unavailable_reason(set ? CbvFailReason::RootUnreadable : CbvFailReason::RootUnset);
                    }
                    return d.ok;
                }
            }
        }
        if (param == kNoIndex) return fail(CbvFailReason::RootUnset);
        const RootArgument& arg = state.argument(bind_point, param);
        const bool has_va = arg.is_set && arg.gpu_address != 0;
        uint32_t val = 0;
        const bool ok = has_va && source != nullptr && eff_byte_offset <= UINT64_MAX - arg.gpu_address &&
                        source->read_gpu_memory(arg.gpu_address + eff_byte_offset, &val, 4);
        if (memo != nullptr) {
            auto& slot = memo->dwords[memo->next_dword & 31u];
            memo->next_dword = static_cast<uint8_t>((memo->next_dword + 1u) & 31u);
            slot = {true, HeapIndexSource::CbRootDescriptor, param, 0u, eff_byte_offset, ok, val};
        }
        if (ok) { *dword = val; return true; }
        return fail(has_va ? CbvFailReason::RootUnreadable : CbvFailReason::RootUnset);
    }
    case HeapIndexSource::CbTable: {
        if (memo != nullptr) {
            for (const auto& d : memo->dwords) {
                if (d.valid && d.source == HeapIndexSource::CbTable && d.param == param &&
                    d.table_offset == table_offset && d.eff_offset == eff_byte_offset) {
                    *dword = d.val;
                    if (!d.ok && note_fail) {
                        CbvFailReason r = CbvFailReason::TableUnreadable;
                        for (const auto& t : memo->tables) {
                            if (t.valid && t.param == param && t.table_offset == table_offset) {
                                if (!t.ok) r = t.gpu_va == 1u ? CbvFailReason::TableUnset : CbvFailReason::TableBadDesc;
                                else if (t.byte_size != 0 && (eff_byte_offset > UINT64_MAX - 4u || eff_byte_offset + 4u > t.byte_size)) r = CbvFailReason::TableOob;
                                break;
                            }
                        }
                        cbv_slot_read::note_cbv_unavailable_reason(r);
                    }
                    return d.ok;
                }
            }
        }
        bool table_ok = false, found_table = false, table_unset = false;
        uint64_t gpu_va = 0, byte_size = 0;
        if (memo != nullptr) {
            for (const auto& t : memo->tables) {
                if (t.valid && t.param == param && t.table_offset == table_offset) {
                    table_ok = t.ok; gpu_va = t.gpu_va; byte_size = t.byte_size;
                    table_unset = !t.ok && t.gpu_va == 1u;
                    found_table = true;
                    break;
                }
            }
        }
        if (!found_table) {
            const DescriptorHeap* heap = nullptr;
            uint64_t slot = table_offset;
            bool slot_valid = true;
            if (param == kNoIndex) {
                heap = state.bound_heap(DescriptorHeapType::CbvSrvUav);
                slot_valid = heap != nullptr;
            } else {
                const RootArgument& arg = state.argument(bind_point, param);
                if (!arg.is_set || arg.heap == nullptr) { slot_valid = false; }
                else { heap = arg.heap; slot += static_cast<uint64_t>(arg.base_index); }
            }
            table_unset = !slot_valid || slot >= heap->capacity();
            if (!table_unset) {
                if (source != nullptr && source->reads(*heap)) {
                    table_ok = source->buffer_va_and_size(*heap, static_cast<uint32_t>(slot), &gpu_va, &byte_size);
                } else if (const ViewDescriptor* r = heap->view(static_cast<uint32_t>(slot));
                           r != nullptr && r->kind == DescriptorKind::Cbv && r->first_element_or_address != 0) {
                    table_ok = true; gpu_va = r->first_element_or_address; byte_size = r->num_elements_or_size;
                }
            }
            if (memo != nullptr) {
                auto& tslot = memo->tables[memo->next_table & 15u];
                memo->next_table = static_cast<uint8_t>((memo->next_table + 1u) & 15u);
                tslot = {true, table_ok, param, table_offset, table_ok ? gpu_va : (table_unset ? 1ull : 0ull), byte_size};
            }
        }
        const bool in_bounds = eff_byte_offset <= UINT64_MAX - 4u && (byte_size == 0 || eff_byte_offset + 4u <= byte_size);
        uint32_t val = 0;
        const bool ok = table_ok && gpu_va != 0 && in_bounds && eff_byte_offset <= UINT64_MAX - gpu_va &&
                        source != nullptr && source->read_gpu_memory(gpu_va + eff_byte_offset, &val, 4);
        if (memo != nullptr) {
            auto& dslot = memo->dwords[memo->next_dword & 31u];
            memo->next_dword = static_cast<uint8_t>((memo->next_dword + 1u) & 31u);
            dslot = {true, HeapIndexSource::CbTable, param, table_offset, eff_byte_offset, ok, val};
        }
        if (ok) { *dword = val; return true; }
        return fail(!table_ok ? (table_unset ? CbvFailReason::TableUnset : CbvFailReason::TableBadDesc)
                              : (!in_bounds ? CbvFailReason::TableOob : CbvFailReason::TableUnreadable));
    }
    }
    return false;
}

// The 32-bit index dword of a CB-indexed plan entry (HeapIndexSource) under the current arguments:
// read from the root constants, or from guest memory at the root CBV / the table slot's CBV address
// through `source`. False when there is no such dword (no CBV, unreadable, offset outside the CBV).
bool cb_index_dword(const RootArgumentState& state, BindPoint bind_point, const PlanEntry& p,
                    const DescriptorSlotSource* source, uint32_t* dword, CbvReadMemo* memo = nullptr) {
    if (p.heap_index_source == HeapIndexSource::RootConstantIndex) {
        return false;
    }
    if (p.heap_index_source == HeapIndexSource::Constant) {
        *dword = p.heap_dword;
        return true;
    }
    uint64_t eff_byte_offset = p.cb_byte_offset;
    if (p.cb_outer_stride != 0) {
        if (p.cb_index_stride != 0) {
            return false;  // mutually exclusive
        }
        uint64_t outer_eff_offset = p.cb_outer_byte_offset;
        if (!add_rc_index_offset(state, bind_point, p.cb_outer_index_parameter, p.cb_outer_index_dword,
                                 p.cb_outer_index_stride, &outer_eff_offset)) {
            return false;
        }
        uint32_t outer_dword = 0;
        if (!read_cbv_dword_at(state, bind_point, p.cb_outer_source, p.cb_outer_parameter, p.cb_outer_table_slot,
                               outer_eff_offset, source, &outer_dword, memo)) {
            return false;
        }
        const uint32_t outer_val = (outer_dword >> p.cb_outer_bit_offset) & p.cb_outer_mask;
        const uint64_t scaled = (p.cb_outer_stride == 1u)
                                    ? uint64_t{outer_val & ~3u}
                                    : uint64_t{outer_val} * uint64_t{p.cb_outer_stride};
        if (scaled > UINT64_MAX - eff_byte_offset) {
            return false;
        }
        eff_byte_offset += scaled;
        if (eff_byte_offset > UINT64_MAX - 4u) {
            return false;
        }
    } else if (!add_rc_index_offset(state, bind_point, p.cb_index_parameter, p.cb_index_dword, p.cb_index_stride,
                                    &eff_byte_offset)) {
        return false;
    }
    return read_cbv_dword_at(state, bind_point, p.heap_index_source, p.root_parameter_index, p.table_offset,
                             eff_byte_offset, source, dword, memo);
}

// The heap byte offset a heap-indexed plan entry selects under the current arguments: false when
// the index is not available (*cb_miss set when it is a CB index that could not be read).
// RDNA2 scalar-load soffset is 32-bit: the scaled index wraps in hardware.
uint32_t scaled_heap_index(const PlanEntry& p, uint32_t index) {
    return p.heap_stride != 0 ? index * p.heap_stride : index << p.heap_shift;
}

// The reads of an index chain (gpu/dyn_index_join.h) under the current root arguments.
class RootChainReads final : public dyn_index::ChainReads {
public:
    RootChainReads(const RootArgumentState& state, BindPoint bind_point, const DescriptorSlotSource* source,
                   CbvReadMemo* memo)
        : state_(state), bind_point_(bind_point), source_(source), memo_(memo) {}
    bool root_constant(uint32_t parameter, uint32_t dword, uint32_t* value) const override {
        const std::span<const uint32_t> values = state_.root_constants(bind_point_, parameter);
        if (dword >= values.size()) {
            return false;
        }
        *value = values[dword];
        return true;
    }
    bool cbv_dword(const dyn_index::CbvRef& c, uint64_t byte_offset, uint32_t* value) const override {
        return read_cbv_dword_at(state_, bind_point_, c.source, c.parameter, c.table_slot, byte_offset, source_, value,
                                 memo_, /*note_fail=*/true);
    }

private:
    const RootArgumentState& state_;
    BindPoint bind_point_;
    const DescriptorSlotSource* source_;
    CbvReadMemo* memo_;
};

bool heap_byte_offset(const RootArgumentState& state, BindPoint bind_point, const PlanEntry& p,
                      const DescriptorSlotSource* source, uint64_t* byte_offset, bool* cb_miss = nullptr,
                      CbvReadMemo* memo = nullptr) {
    if (p.index_chain != 0) {
        const dyn_index::JoinedChain* chain = dyn_index::joined_chain(p.index_chain);
        uint32_t offset = 0;
        const dyn_index::Fallback f =
            chain == nullptr ? dyn_index::Fallback::NoProgram
                             : dyn_index::heap_byte_offset(*chain, RootChainReads(state, bind_point, source, memo),
                                                           &offset);
        if (cb_miss != nullptr) {
            *cb_miss = f == dyn_index::Fallback::CbvUnavailable;
        }
        *byte_offset = offset;
        return f == dyn_index::Fallback::None;
    }
    if (p.heap_index_source == HeapIndexSource::RootConstantIndex) {
        const std::span<const uint32_t> values = state.root_constants(bind_point, p.root_parameter_index);
        if (p.heap_dword >= values.size()) {
            return false;
        }
        *byte_offset = scaled_heap_index(p, values[p.heap_dword] + p.heap_index_bias);
        return true;
    }
    uint32_t dword = 0;
    if (!cb_index_dword(state, bind_point, p, source, &dword, memo)) {
        if (cb_miss != nullptr) {
            *cb_miss = true;
        }
        return false;
    }
    // 32-bit, as above; a binding array element adds its index to the window base.
    *byte_offset = scaled_heap_index(p, ((dword >> p.cb_bit_offset) & p.cb_mask) + p.heap_index_bias);
    return true;
}

// The heap slot a heap-indexed plan entry reads under the current root arguments: false (and
// nothing set) when no heap of that type is bound, the index is not available, or the byte offset
// is not a whole descriptor inside the heap.
bool heap_slot(const RootArgumentState& state, BindPoint bind_point, const PlanEntry& p,
               const DescriptorSlotSource* source, DescriptorHeap** heap, uint32_t* index, bool* cb_miss = nullptr) {
    const DescriptorHeap* h = state.bound_heap(p.register_class == DescriptorRangeType::Sampler
                                                   ? DescriptorHeapType::Sampler
                                                   : DescriptorHeapType::CbvSrvUav);
    uint64_t byte_offset = 0;
    if (!heap_byte_offset(state, bind_point, p, source, &byte_offset, cb_miss) || h == nullptr) {
        return false;
    }
    const uint32_t inc = h->increment();
    if (inc == 0 || (byte_offset & (inc - 1u)) != 0) {
        return false;
    }
    const uint64_t idx = byte_offset >> increment_shift(inc);
    if (idx >= h->capacity()) {
        return false;
    }
    *heap = const_cast<DescriptorHeap*>(h);
    *index = static_cast<uint32_t>(idx);
    return true;
}

}  // namespace

std::unique_ptr<CachedBindGroup> BindGroupCache::acquire_entry() {
    if (!free_entries_.empty()) {
        std::unique_ptr<CachedBindGroup> entry = std::move(free_entries_.back());
        free_entries_.pop_back();
        return entry;
    }
    return std::make_unique<CachedBindGroup>();
}

void BindGroupCache::recycle_entry(std::unique_ptr<CachedBindGroup> entry) {
    if (entry == nullptr) {
        return;
    }
    if (entry->gpu_id != 0) {
        gpu_id_index_.remove(entry->gpu_id, entry->key_hash);
    }
    if (free_entries_.size() < kMaxRecycledBindGroups) {
        if (entry->entries.capacity() > kMaxRecycledEntryCapacity) std::vector<BindGroupEntry>().swap(entry->entries);
        if (entry->built_words.capacity() > kMaxRecycledWordBytes) std::vector<uint8_t>().swap(entry->built_words);
        if (entry->key.capacity() > kMaxRecycledEntryCapacity * 2) std::vector<uint64_t>().swap(entry->key);
        if (entry->built_generation.capacity() > kMaxRecycledEntryCapacity) std::vector<uint64_t>().swap(entry->built_generation);
        if (entry->table_bases.capacity() > kMaxRecycledEntryCapacity) std::vector<std::pair<uint32_t, uint64_t>>().swap(entry->table_bases);
        if (entry->dynamic_offsets.capacity() > kMaxRecycledEntryCapacity) std::vector<uint32_t>().swap(entry->dynamic_offsets);
        if (entry->heap_slots.capacity() > kMaxRecycledEntryCapacity) std::vector<CachedBindGroup::HeapSlot>().swap(entry->heap_slots);
        if (entry->relocations.capacity() > kMaxRecycledEntryCapacity) std::vector<CachedBindGroup::Relocation>().swap(entry->relocations);
        if (entry->view_ids.capacity() > kMaxRecycledEntryCapacity) std::vector<uint32_t>().swap(entry->view_ids);
        if (entry->cbv_heap_refresh.args.capacity() > kMaxRecycledEntryCapacity) std::vector<CachedBindGroup::CbvRefreshArg>().swap(entry->cbv_heap_refresh.args);
        if (entry->cbv_heap_refresh.consts.capacity() > kMaxRecycledEntryCapacity) std::vector<uint32_t>().swap(entry->cbv_heap_refresh.consts);
        entry->layout_key = 0; entry->gpu_id = 0; entry->null_entries = 0; entry->null_write_entries = 0;
        entry->last_used_epoch = 0; entry->last_used_seq = 0; entry->relocation_epoch = 0; entry->retire_epoch = 0;
        entry->had_unknown_texture = false; entry->residency_epoch = 0; entry->residency_key = 0; entry->key_hash = 0;
        entry->from_memory = false; entry->built_source = nullptr;
        entry->entries.clear(); entry->relocations.clear(); entry->view_ids.clear(); entry->dynamic_offsets.clear();
        entry->key.clear(); entry->built_generation.clear(); entry->built_words.clear();
        entry->table_bases.clear(); entry->heap_slots.clear(); entry->cbv_heap_refresh.clear();
        free_entries_.push_back(std::move(entry));
    }
}

void BindGroupCache::resolve_entries(
    const RootArgumentState& state,
    BindPoint bind_point,
    const RootSignature& signature,
    const BindGroupPlan& plan,
    GpuVaResolver resolver,
    void* resolver_user,
    const std::vector<uint8_t>* precomputed_words,
    bool precomputed_from_memory,
    ResolvedBuild* out) const {
    out->entries.clear();
    out->built_generation.clear();
    out->built_words.clear();
    out->table_bases.clear();
    out->heap_slots.clear();
    out->cbv_heap_refresh.clear();
    out->null_entries = 0;
    out->heap_index_misses = 0;
    out->cb_index_misses = 0;
    for (const BindGroupPlan::TableWindow& r : plan.table_runs()) {
        out->built_generation.push_back(state.argument(bind_point, r.parameter_index).heap->generation());
    }
    if (precomputed_words != nullptr) {
        out->from_memory = precomputed_from_memory;
        out->built_words.assign(precomputed_words->begin(), precomputed_words->end());
    } else {
        out->from_memory = memory_words(state, bind_point, plan, &out->built_words);
    }
    if (slot_source_ != nullptr && plan.has_heap_indexed()) {
        cbv_slot_read::capture_cbv_heap_refresh(state, bind_point, plan, &out->cbv_heap_refresh);
        if (out->cbv_heap_refresh.active) {
            out->from_memory = true;
        }
    }
    if (out->from_memory) {
        for (const BindGroupPlan::TableWindow& w : plan.table_windows()) {
            const RootArgument& arg = state.argument(bind_point, w.parameter_index);
            out->table_bases.emplace_back(w.parameter_index, arg.heap->gpu_handle(arg.base_index).ptr);
        }
    }
    out->entries.reserve(plan.entries().size());
    const RootSignatureDesc& desc = signature.desc();
    size_t heap_slot_cursor = 0;
    for (const PlanEntry& p : plan.entries()) {
        BindGroupEntry e;
        e.binding = p.binding;
        e.root_parameter_index = p.root_parameter_index;
        switch (p.source) {
        case PlanSource::Unresolved: case PlanSource::CubeArrayLut: case PlanSource::SbufStrideTable: break;
        case PlanSource::DescriptorTable: {
            const RootArgument& arg = state.argument(bind_point, p.root_parameter_index);
            const uint64_t index = static_cast<uint64_t>(arg.base_index) + p.table_offset;
            if (index < arg.heap->capacity()) {
                table_entry(slot_source_, *arg.heap, static_cast<uint32_t>(index), p.register_class, resolver,
                            resolver_user, &e, p.allow_any_readonly_buffer);
            }
            break;
        }
        case PlanSource::RootDescriptor: {
            const RootArgument& arg = state.argument(bind_point, p.root_parameter_index);
            GpuVaResolution res;
            if (arg.gpu_address != 0) {
                if (resolver != nullptr && resolver(resolver_user, arg.gpu_address, &res)) {
                    e.kind = BindResourceKind::Buffer;
                    e.resource_id = res.resource_id;
                    e.offset = res.offset;
                    if (p.register_class == DescriptorRangeType::Cbv && !p.allow_any_readonly_buffer) {
                        const uint64_t remaining = res.resource_size > res.offset ? res.resource_size - res.offset : 0;
                        e.size = std::min(remaining, kMaxUniformBindingSize);
                    }
                } else {
                    e.offset = arg.gpu_address;  // unresolved raw VA for bridge relocation fallback
                }
            }
            break;
        }
        case PlanSource::RootConstants: {
            e.kind = BindResourceKind::RootConstants;
            e.root_constants_dword_offset = p.root_constants_dword_offset;
            const uint32_t total = signature.parameter(p.root_parameter_index).num_32bit_values;
            const uint32_t rem = p.root_constants_dword_offset < total ? total - p.root_constants_dword_offset : 0u;
            e.size = static_cast<uint64_t>(rem) * 4u;
            break;
        }
        case PlanSource::StaticSampler:
            e.kind = BindResourceKind::Sampler;
            e.root_parameter_index = kNoIndex;
            e.sampler = static_sampler_to_desc(desc.static_samplers[p.root_parameter_index]);
            break;
        case PlanSource::InlineSampler:
            e.kind = BindResourceKind::Sampler;
            e.root_parameter_index = kNoIndex;
            e.sampler = p.sampler;
            break;
        case PlanSource::HeapIndexed: {
            CachedBindGroup::HeapSlot slot;
            slot.entry = static_cast<uint32_t>(out->entries.size());
            if (heap_slot_cursor < scratch_heap_slots_.size()) {
                const ResolvedHeapSlot& rs = scratch_heap_slots_[heap_slot_cursor++];
                if (rs.valid) {
                    slot.gpu_handle = rs.heap->gpu_handle(rs.index).ptr;
                    slot.generation = rs.heap->generation();
                    table_entry(slot_source_, *rs.heap, rs.index, p.register_class, resolver, resolver_user, &e, p.allow_any_readonly_buffer);
                } else {
                    ++out->heap_index_misses;  // index outside the bound heap: bound as null, counted
                    out->cb_index_misses += rs.cb_miss ? 1u : 0u;
                }
            } else {
                DescriptorHeap* heap = nullptr;
                uint32_t index = 0;
                bool cb_miss = false;
                if (heap_slot(state, bind_point, p, slot_source_, &heap, &index, &cb_miss)) {
                    slot.gpu_handle = heap->gpu_handle(index).ptr;
                    slot.generation = heap->generation();
                    table_entry(slot_source_, *heap, index, p.register_class, resolver, resolver_user, &e, p.allow_any_readonly_buffer);
                } else {
                    ++out->heap_index_misses;
                    out->cb_index_misses += cb_miss ? 1u : 0u;
                }
            }
            out->heap_slots.push_back(slot);
            break;
        }
        }
        out->null_entries += (e.kind == BindResourceKind::Null && p.source != PlanSource::CubeArrayLut && p.source != PlanSource::SbufStrideTable) ? 1u : 0u;
        out->entries.push_back(e);
    }
}

void BindGroupCache::build_entries(
    const RootArgumentState& state,
    BindPoint bind_point,
    const RootSignature& signature,
    const BindGroupPlan& plan,
    GpuVaResolver resolver,
    void* resolver_user,
    CachedBindGroup* out) {
    resolve_entries(state, bind_point, signature, plan, resolver, resolver_user, nullptr, false, &scratch_build_);
    out->key = scratch_key_;
    out->entries.swap(scratch_build_.entries);
    out->null_entries = scratch_build_.null_entries;
    out->null_write_entries = 0;
    out->relocations.clear();
    out->relocation_epoch = 0;
    out->retire_epoch = 0;
    out->had_unknown_texture = false;
    out->residency_epoch = 0;
    out->residency_key = 0;
    out->view_ids.clear();
    out->dynamic_offsets.clear();
    out->built_generation.swap(scratch_build_.built_generation);
    out->built_words.swap(scratch_build_.built_words);
    out->table_bases.swap(scratch_build_.table_bases);
    out->heap_slots.swap(scratch_build_.heap_slots);
    out->cbv_heap_refresh = std::move(scratch_build_.cbv_heap_refresh);
    out->built_source = slot_source_;
    out->from_memory = scratch_build_.from_memory;
    heap_index_misses_ += scratch_build_.heap_index_misses;
    cb_index_misses_ += scratch_build_.cb_index_misses;
}

namespace {

constexpr uint8_t kBindSlotEmpty = 0;
constexpr uint8_t kBindSlotOccupied = 1;
constexpr uint8_t kBindSlotTombstone = 2;
constexpr size_t kBindGroupInitialCapacity = 32;
constexpr size_t kLayoutHashInitialCapacity = 32;

inline size_t hash_layout_key(uint64_t k) noexcept {
    k *= 0x9e3779b97f4a7c15ull;
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    return static_cast<size_t>(k ^ (k >> 33));
}

}  // namespace

bool BindGroupCache::update_last_hash_for_layout(uint64_t layout_key, uint64_t new_hash, uint64_t* prev_hash) {
    if (last_hash_table_.empty()) {
        last_hash_table_.resize(kLayoutHashInitialCapacity);
    } else if ((last_hash_size_ + 1) * 10 >= last_hash_table_.size() * 7) {
        std::vector<LayoutHashSlot> next(last_hash_table_.size() * 2);
        const size_t nmask = next.size() - 1;
        for (const LayoutHashSlot& s : last_hash_table_) {
            if (!s.occupied) {
                continue;
            }
            size_t idx = hash_layout_key(s.layout_key) & nmask;
            while (next[idx].occupied) {
                idx = (idx + 1) & nmask;
            }
            next[idx] = s;
        }
        last_hash_table_ = std::move(next);
    }
    const size_t mask = last_hash_table_.size() - 1;
    size_t idx = hash_layout_key(layout_key) & mask;
    for (;;) {
        LayoutHashSlot& s = last_hash_table_[idx];
        if (!s.occupied) {
            s.layout_key = layout_key;
            s.last_hash = new_hash;
            s.occupied = true;
            ++last_hash_size_;
            return false;
        }
        if (s.layout_key == layout_key) {
            if (prev_hash != nullptr) {
                *prev_hash = s.last_hash;
            }
            s.last_hash = new_hash;
            return true;
        }
        idx = (idx + 1) & mask;
    }
}

BindGroupCache::Slot* BindGroupCache::find_slot(uint64_t hash) noexcept {
    if (table_.empty()) {
        return nullptr;
    }
    const size_t cap = table_.size();
    const size_t mask = cap - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    for (size_t probed = 0; probed < cap; ++probed) {
        Slot& s = table_[idx];
        if (s.state == kBindSlotEmpty) {
            return nullptr;
        }
        if (s.state == kBindSlotOccupied && s.entry != nullptr && s.hash == hash) {
            return &s;
        }
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

void BindGroupCache::rehash(size_t new_cap) {
    if (new_cap < kBindGroupInitialCapacity) {
        new_cap = kBindGroupInitialCapacity;
    }
    std::vector<Slot> next(new_cap);
    const size_t mask = new_cap - 1;
    size_t live = 0;
    for (Slot& s : table_) {
        if (s.state != kBindSlotOccupied || s.entry == nullptr) {
            continue;
        }
        size_t idx = static_cast<size_t>(s.hash) & mask;
        while (next[idx].state == kBindSlotOccupied) {
            idx = (idx + 1) & mask;
        }
        next[idx].hash = s.hash;
        next[idx].entry = std::move(s.entry);
        next[idx].state = kBindSlotOccupied;
        ++live;
    }
    table_ = std::move(next);
    size_ = live;
    tombstones_ = 0;
}

void BindGroupCache::insert_entry(uint64_t hash, std::unique_ptr<CachedBindGroup> entry) {
    if (table_.empty()) {
        table_.resize(kBindGroupInitialCapacity);
    } else if ((size_ + tombstones_ + 1) * 10 >= table_.size() * 7) {
        const size_t new_cap = tombstones_ > size_ ? table_.size() : table_.size() * 2;
        rehash(new_cap);
    }
    const size_t mask = table_.size() - 1;
    size_t idx = static_cast<size_t>(hash) & mask;
    for (;;) {
        Slot& s = table_[idx];
        if (s.state != kBindSlotOccupied) {
            if (s.state == kBindSlotTombstone) {
                --tombstones_;
            }
            s.hash = hash;
            s.entry = std::move(entry);
            s.state = kBindSlotOccupied;
            ++size_;
            return;
        }
        idx = (idx + 1) & mask;
    }
}

BindGroupLookup BindGroupCache::get_or_build(
    const RootArgumentState& state,
    BindPoint bind_point,
    const BindGroupPlan& plan,
    uint64_t layout_key,
    GpuVaResolver resolver,
    void* resolver_user) {
    BindGroupLookup result;
    const RootSignature* signature = state.root_signature(bind_point);
    if (signature == nullptr) {
        result.status = Status::RootSignatureNotSet;
        return result;
    }
    if (plan.signature_hash() != signature->hash()) {
        result.status = Status::InvalidArgument;  // plan was built for another root signature
        return result;
    }
    if (plan.entries().empty()) {
        return result;
    }
    scratch_key_.clear();
    scratch_key_.push_back(layout_key);
    scratch_key_.push_back(plan.hash());
    uint64_t rem = plan.parameter_mask();
    const uint64_t bound_mask = plan.bound_parameter_mask();
    const uint32_t param_count = signature->parameter_count();
    while (rem != 0) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(rem));
        rem &= rem - 1;
        if (i >= param_count) {
            break;
        }
        const RootArgument& arg = state.argument(bind_point, i);
        if (!arg.is_set) {
            result.status = Status::RootArgumentNotSet;
            return result;
        }
        if ((bound_mask & (1ull << i)) == 0) {
            continue;  // CB-indirection-only parameter for HeapIndexed: resolved slot is keyed below
        }
        switch (signature->parameter(i).type) {
        case RootParameterType::DescriptorTable:
            scratch_key_.push_back((static_cast<uint64_t>(arg.heap->serial()) << 32) | arg.base_index);
            break;
        case RootParameterType::Constants32Bit:
            scratch_key_.push_back(i);
            break;
        default:
            scratch_key_.push_back(arg.gpu_address);
            break;
        }
    }
    // Heap-indexed entries: the bound heap (with presence bit so serial 0 never collides with
    // nullptr) and the byte offset the root constant (or constant-buffer dword, read once here)
    // selects. Resolved slots are stashed in scratch_heap_slots_ to avoid redundant CB memory reads.
    scratch_heap_slots_.clear();
    if (plan.has_heap_indexed()) {
        bool scanned_tex_banks = false;
        CbvReadMemo cb_memo{};
        for (const PlanEntry& p : plan.entries()) {
            if (p.source == PlanSource::CubeArrayLut) { if (!scanned_tex_banks) { scanned_tex_banks = true; tex_bank_heap::scan_bound_heaps_impl<RootArgumentState, DescriptorSlotSource, DescriptorHeapType, DescriptorRangeType, DescriptorKind, SamplerDesc>(state, slot_source_, DescriptorHeapType::CbvSrvUav, DescriptorHeapType::Sampler, DescriptorRangeType::Srv, DescriptorKind::Srv, DescriptorKind::Sampler, ViewDimension::Texture2D, ViewDimension::Texture2DArray, &scratch_key_); } continue; }
            if (p.source != PlanSource::HeapIndexed) continue;
            DescriptorHeap* heap = state.bound_heap(
                p.register_class == DescriptorRangeType::Sampler ? DescriptorHeapType::Sampler : DescriptorHeapType::CbvSrvUav);
            uint64_t byte_offset = 0;
            bool cb_miss = false;
            const bool has_offset =
                heap_byte_offset(state, bind_point, p, slot_source_, &byte_offset, &cb_miss, &cb_memo);
            scratch_key_.push_back(heap != nullptr ? (uint64_t{1} << 32) | heap->serial() : 0ull);
            scratch_key_.push_back(has_offset ? byte_offset : ~0ull);
            ResolvedHeapSlot rs{};
            rs.cb_miss = cb_miss;
            using dyn_index::Fallback;
            Fallback chain_outcome = !has_offset ? (cb_miss ? Fallback::CbvUnavailable : Fallback::SgprUnavailable)
                                     : heap == nullptr ? Fallback::NoHeap
                                                       : Fallback::Misaligned;
            if (has_offset && heap != nullptr) {
                const uint32_t inc = heap->increment();
                if (inc != 0 && (byte_offset & (inc - 1u)) == 0) {
                    const uint64_t idx = byte_offset >> increment_shift(inc);
                    chain_outcome = Fallback::OutOfRange;
                    if (idx < heap->capacity()) {
                        rs.heap = heap;
                        rs.index = static_cast<uint32_t>(idx);
                        rs.valid = true;
                        chain_outcome = Fallback::None;
                    }
                }
            }
            if (p.index_chain != 0) {
                dyn_index::note_draw(chain_outcome);  // once per bind-group lookup (per draw)
            }
            if (cbv_slot_read::is_cbv_driven_heap_entry(p) && (cb_miss || !rs.valid || rs.index == 0u)) {
                scratch_key_.push_back(cbv_slot_read::hash_cbv_entry_inputs(state, bind_point, p));
            }
            if (p.heap_index_source == HeapIndexSource::Constant &&
                p.register_class == DescriptorRangeType::Srv && heap != nullptr) {
                // Publish resident cubemap SRVs so NativeExecutor packs `texture_cube_array` + LUT.
                auto& reg = cube_array_heap::CubeHeapRegistry::global();
                const uint32_t cap = std::min<uint32_t>(heap->capacity(), cube_array_heap::kMaxScannedHeapSlots);
                if (slot_source_ != nullptr && slot_source_->reads(*heap)) {
                    thread_local std::vector<uint8_t> raw_snap;
                    thread_local std::vector<uint32_t> cand;
                    if (slot_source_->snapshot(*heap, 0u, cap, &raw_snap) && heap->increment() >= 32u) {
                        const uint64_t ch = cube_array_heap::hash_cube_tsharp_words(
                            raw_snap.data(), cap, heap->increment(), &cand);
                        if (!reg.placed_hash_matches(heap->serial(), ch)) {
                            std::vector<cube_array_heap::CubeHeapSlot> slots;
                            slots.reserve(cand.size());
                            for (uint32_t idx : cand) {
                                const ViewDescriptor v = slot_source_->view(*heap, idx, DescriptorRangeType::Srv);
                                if (v.kind == DescriptorKind::Srv && v.resource_id != 0 &&
                                    (v.dimension == ViewDimension::TextureCube || v.dimension == ViewDimension::TextureCubeArray)) {
                                    slots.push_back({idx, v.resource_id, v.format, v.first_mip, v.mip_levels, v.first_array_slice});
                                }
                            }
                            reg.publish(heap->serial(), std::move(slots));
                            reg.mark_placed_scanned(heap->serial(), ch);
                        }
                    }
                } else if (!reg.non_placed_up_to_date(heap->serial(), heap->generation())) {
                    std::vector<cube_array_heap::CubeHeapSlot> slots;
                    for (uint32_t idx = 0; idx < cap; ++idx) {
                        const ViewDescriptor* v = heap->view(idx);
                        if (v != nullptr && v->kind == DescriptorKind::Srv && v->resource_id != 0 &&
                            (v->dimension == ViewDimension::TextureCube || v->dimension == ViewDimension::TextureCubeArray)) {
                            slots.push_back({idx, v->resource_id, v->format, v->first_mip, v->mip_levels, v->first_array_slice});
                        }
                    }
                    reg.publish(heap->serial(), std::move(slots));
                    reg.mark_non_placed_scanned(heap->serial(), heap->generation());
                }
                scratch_key_.push_back(reg.current_generation());
            }
            scratch_heap_slots_.push_back(rs);
        }
    }
    const uint64_t h = hash_key(scratch_key_);
    bool has_prev = false;
    uint64_t prev_hash = 0;
    CachedBindGroup* hit_entry = nullptr;
    Slot* existing_slot = nullptr;
    if (last_entry_ != nullptr && last_hash_ == h && last_entry_->key == scratch_key_) {
        hit_entry = last_entry_;
        if (last_layout_key_ != layout_key) {
            update_last_hash_for_layout(layout_key, h, nullptr);
            last_layout_key_ = layout_key;
        }
    } else {
        has_prev = update_last_hash_for_layout(layout_key, h, &prev_hash);
        last_layout_key_ = layout_key;
        existing_slot = find_slot(h);
        if (existing_slot != nullptr && existing_slot->entry->key == scratch_key_) {
            hit_entry = existing_slot->entry.get();
            last_hash_ = h;
            last_entry_ = hit_entry;
        }
    }
    if (hit_entry != nullptr) {
        CachedBindGroup& cached = *hit_entry;
        cached.last_used_epoch = epoch_;
        cached.last_used_seq = ++lookup_seq_;
        const std::vector<BindGroupPlan::TableWindow>& runs = plan.table_runs();
        bool source_changed = false;
        if (cached.built_source != slot_source_) {
            if (plan.has_heap_indexed() || cached.from_memory) {
                source_changed = true;
            } else if (slot_source_ != nullptr) {
                for (const BindGroupPlan::TableWindow& r : runs) {
                    const RootArgument& arg = state.argument(bind_point, r.parameter_index);
                    if (arg.heap != nullptr && slot_source_->reads(*arg.heap)) {
                        source_changed = true;
                        break;
                    }
                }
            }
            if (!source_changed) {
                cached.built_source = slot_source_;
            }
        }
        bool changed = source_changed;
        const DescriptorHeap* last_reads_heap = nullptr;
        bool last_reads_val = false;
        auto source_reads_heap = [&](const DescriptorHeap& h) noexcept -> bool {
            if (slot_source_ == nullptr) {
                return false;
            }
            if (&h != last_reads_heap) {
                last_reads_heap = &h;
                last_reads_val = slot_source_->reads(h);
            }
            return last_reads_val;
        };
        for (size_t t = 0; t < runs.size() && !changed; ++t) {
            const RootArgument& arg = state.argument(bind_point, runs[t].parameter_index);
            if (cached.from_memory && source_reads_heap(*arg.heap)) {
                continue;  // memory-backed heap: verified by memory_words() below
            }
            const uint64_t first = static_cast<uint64_t>(arg.base_index) + runs[t].first_offset;
            if (t >= cached.built_generation.size()) {
                changed = true;
            } else if (first < arg.heap->capacity()) {
                changed = arg.heap->range_changed_since(
                    static_cast<uint32_t>(first), runs[t].count, cached.built_generation[t]);
            }
        }
        for (size_t hi = 0; hi < cached.heap_slots.size() && !changed; ++hi) {
            const CachedBindGroup::HeapSlot& s = cached.heap_slots[hi];
            if (s.gpu_handle != 0 && hi < scratch_heap_slots_.size() && scratch_heap_slots_[hi].valid) {
                DescriptorHeap* hh = scratch_heap_slots_[hi].heap;
                if (cached.from_memory && source_reads_heap(*hh)) {
                    continue;  // memory-backed heap: verified by memory_words() below
                }
                changed = hh->slot_changed_since(scratch_heap_slots_[hi].index, s.generation);
            }
        }
        bool have_words = false;
        bool words_from_memory = false;
        if (!changed && cached.from_memory) {
            // Slots the title writes itself have no generation: compare the words.
            words_from_memory = memory_words(state, bind_point, plan, &scratch_words_);
            have_words = true;
            changed = !(words_from_memory || cached.cbv_heap_refresh.active) || scratch_words_ != cached.built_words;
        }
        result.bind_group = &cached;
        if (!changed) {
            ++hits_;
            return result;
        }
        if (!source_changed) {
            // Re-resolve into scratch and compare resolved BindGroupEntry contents: if a slot was
            // rewritten A -> B -> A or an unused descriptor-memory bit changed, refresh generations
            // and words in place and return a HIT without rebuilding the GPU bind group.
            resolve_entries(state, bind_point, *signature, plan, resolver, resolver_user,
                            have_words ? &scratch_words_ : nullptr, words_from_memory, &scratch_build_);
            if (scratch_build_.from_memory == cached.from_memory &&
                bind_group_entries_equal(cached.entries, scratch_build_.entries)) {
                cached.built_generation.swap(scratch_build_.built_generation);
                cached.built_words.swap(scratch_build_.built_words);
                cached.table_bases.swap(scratch_build_.table_bases);
                cached.heap_slots.swap(scratch_build_.heap_slots);
                cached.cbv_heap_refresh = std::move(scratch_build_.cbv_heap_refresh);
                cached.built_source = slot_source_;
                ++hits_;
                return result;
            }
            ++misses_;
            ++miss_reasons_.content;
            heap_index_misses_ += scratch_build_.heap_index_misses;
            cb_index_misses_ += scratch_build_.cb_index_misses;
            result.rebuilt = true;
            result.retired_gpu_id = cached.gpu_id;
            set_gpu_id(cached, 0);
            cached.key = scratch_key_;
            cached.entries.swap(scratch_build_.entries);
            cached.null_entries = scratch_build_.null_entries;
            cached.null_write_entries = 0;
            cached.relocations.clear();
            cached.relocation_epoch = 0;
            cached.retire_epoch = 0;
            cached.had_unknown_texture = false;
            cached.residency_epoch = 0;
            cached.residency_key = 0;
            cached.view_ids.clear();
            cached.dynamic_offsets.clear();
            cached.built_generation.swap(scratch_build_.built_generation);
            cached.built_words.swap(scratch_build_.built_words);
            cached.table_bases.swap(scratch_build_.table_bases);
            cached.heap_slots.swap(scratch_build_.heap_slots);
            cached.cbv_heap_refresh = std::move(scratch_build_.cbv_heap_refresh);
            cached.built_source = slot_source_;
            cached.from_memory = scratch_build_.from_memory;
            note_group_ids(cached);
            return result;
        }
        ++misses_;
        ++miss_reasons_.content;
        result.rebuilt = true;
        result.retired_gpu_id = cached.gpu_id;
        set_gpu_id(cached, 0);
        build_entries(state, bind_point, *signature, plan, resolver, resolver_user, &cached);
        note_group_ids(cached);
        return result;
    }
    ++misses_;
    classify_new_key_miss(*signature, plan, has_prev, prev_hash);
    if (existing_slot != nullptr) {
        // Hash collision with a different key: replace in-place.
        result.retired_gpu_id = existing_slot->entry->gpu_id;
        if (last_entry_ == existing_slot->entry.get()) {
            last_entry_ = nullptr;
            last_hash_ = 0;
            last_layout_key_ = 0;
        }
        std::unique_ptr<CachedBindGroup> entry = acquire_entry();
        entry->layout_key = layout_key;
        entry->key_hash = h;
        entry->last_used_epoch = epoch_;
        entry->last_used_seq = ++lookup_seq_;
        build_entries(state, bind_point, *signature, plan, resolver, resolver_user, entry.get());
        note_group_ids(*entry);
        CachedBindGroup* ptr = entry.get();
        result.bind_group = ptr;
        result.rebuilt = true;
        const uint64_t budget = g_bind_group_slot_budget.load(std::memory_order_relaxed);
        if (budget != 0 && (size_ - 1) >= budget) {
            g_bind_group_budget_overflows.fetch_add(1, std::memory_order_relaxed);  // grows, never drops the draw
        }
        recycle_entry(std::move(existing_slot->entry));
        existing_slot->entry = std::move(entry);
        last_hash_ = h;
        last_layout_key_ = layout_key;
        last_entry_ = ptr;
        return result;
    }
    std::unique_ptr<CachedBindGroup> entry = acquire_entry();
    entry->layout_key = layout_key;
    entry->key_hash = h;
    entry->last_used_epoch = epoch_;
    entry->last_used_seq = ++lookup_seq_;
    build_entries(state, bind_point, *signature, plan, resolver, resolver_user, entry.get());
    note_group_ids(*entry);
    CachedBindGroup* ptr = entry.get();
    result.bind_group = ptr;
    result.rebuilt = true;
    const uint64_t budget = g_bind_group_slot_budget.load(std::memory_order_relaxed);
    if (budget != 0 && size_ >= budget) {
        g_bind_group_budget_overflows.fetch_add(1, std::memory_order_relaxed);  // grows, never drops the draw
    }
    insert_entry(h, std::move(entry));
    last_hash_ = h;
    last_layout_key_ = layout_key;
    last_entry_ = ptr;
    peak_epoch_entries_ = std::max(peak_epoch_entries_, size_);
    raise_peak(peak_epoch_entries_);
    track_size();
    return result;
}

void BindGroupCache::classify_new_key_miss(const RootSignature& signature, const BindGroupPlan& plan, bool has_prev,
                                           uint64_t prev_hash) {
    const Slot* prev = has_prev ? find_slot(prev_hash) : nullptr;
    if (prev == nullptr) {
        ++miss_reasons_.first;
        return;
    }
    const std::vector<uint64_t>& a = prev->entry->key;
    const std::vector<uint64_t>& b = scratch_key_;
    if (a.size() != b.size() || a.size() < 2 || a[1] != b[1]) {
        ++miss_reasons_.plan;
        return;
    }
    // Same plan: the same bound parameters in the same order (see get_or_build), then the heap-indexed pairs.
    bool table = false, root_view = false, heap = false;
    size_t k = 2;
    uint64_t rem = plan.bound_parameter_mask();
    const uint32_t param_count = signature.parameter_count();
    while (rem != 0 && k < b.size()) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(rem));
        rem &= rem - 1;
        if (i >= param_count) {
            break;
        }
        if (a[k] != b[k]) {
            const RootParameterType t = signature.parameter(i).type;
            if (t == RootParameterType::DescriptorTable) {
                table = true;
            } else if (t != RootParameterType::Constants32Bit) {
                root_view = true;
            }
        }
        ++k;
    }
    for (; k < b.size(); ++k) {
        heap |= a[k] != b[k];
    }
    miss_reasons_.table += table ? 1u : 0u;
    miss_reasons_.root_view += root_view ? 1u : 0u;
    miss_reasons_.heap_index += heap ? 1u : 0u;
    miss_reasons_.only_table += table && !root_view && !heap ? 1u : 0u;
    miss_reasons_.only_root_view += root_view && !table && !heap ? 1u : 0u;
}

bool BindGroupCache::memory_words(const RootArgumentState& state, BindPoint bind_point, const BindGroupPlan& plan,
                                  std::vector<uint8_t>* out) const {
    out->clear();
    if (slot_source_ == nullptr) {
        return false;
    }
    scratch_batch_.clear();
    size_t total_bytes = 0;
    const DescriptorHeap* last_reads_heap = nullptr;
    bool last_reads_val = false;
    auto source_reads_heap = [&](const DescriptorHeap& h) noexcept -> bool {
        if (&h != last_reads_heap) {
            last_reads_heap = &h;
            last_reads_val = slot_source_->reads(h);
        }
        return last_reads_val;
    };
    for (const BindGroupPlan::TableWindow& w : plan.table_runs()) {
        const RootArgument& arg = state.argument(bind_point, w.parameter_index);
        if (arg.heap == nullptr || !source_reads_heap(*arg.heap)) {
            continue;
        }
        const uint64_t first = static_cast<uint64_t>(arg.base_index) + w.first_offset;
        if (first >= arg.heap->capacity()) {
            continue;
        }
        const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(w.count, arg.heap->capacity() - first));
        SlotWindowBatch::Read r;
        r.heap = arg.heap;
        r.first = static_cast<uint32_t>(first);
        r.count = count;
        r.offset = total_bytes;
        r.size = size_t{count} * arg.heap->increment();
        total_bytes += r.size;
        scratch_batch_.reads.push_back(r);
    }
    // Heap-indexed slots the title writes itself, after the table runs.
    if (plan.has_heap_indexed()) {
        for (const ResolvedHeapSlot& rs : scratch_heap_slots_) {
            if (!rs.valid || !source_reads_heap(*rs.heap)) {
                continue;
            }
            SlotWindowBatch::Read r;
            r.heap = rs.heap;
            r.first = rs.index;
            r.count = 1u;
            r.offset = total_bytes;
            r.size = size_t{1u} * rs.heap->increment();
            total_bytes += r.size;
            scratch_batch_.reads.push_back(r);
        }
    }
    if (scratch_batch_.reads.empty()) {
        return false;
    }
    if (scratch_batch_.reads.size() == 1) {
        const SlotWindowBatch::Read& r = scratch_batch_.reads[0];
        slot_source_->snapshot(*r.heap, r.first, r.count, out);
        return true;
    }
    scratch_batch_.bytes.resize(total_bytes);
    slot_source_->snapshot_batch(&scratch_batch_);
    bool all_ok = true;
    for (const SlotWindowBatch::Read& r : scratch_batch_.reads) {
        if (!r.ok) {
            all_ok = false;
            break;
        }
    }
    if (all_ok) {
        if (out == &scratch_words_) {
            out->swap(scratch_batch_.bytes);
        } else {
            out->assign(scratch_batch_.bytes.begin(), scratch_batch_.bytes.end());
        }
        return true;
    }
    out->reserve(total_bytes);
    for (const SlotWindowBatch::Read& r : scratch_batch_.reads) {
        if (r.ok) {
            const auto at = scratch_batch_.bytes.begin() + static_cast<std::ptrdiff_t>(r.offset);
            out->insert(out->end(), at, at + static_cast<std::ptrdiff_t>(r.size));
        } else {
            slot_source_->snapshot(*r.heap, r.first, r.count, &scratch_window_);
            out->insert(out->end(), scratch_window_.begin(), scratch_window_.end());
        }
    }
    return true;
}

void DescriptorSlotSource::snapshot_batch(SlotWindowBatch* batch) const {
    thread_local std::vector<uint8_t> window;
    window.clear();
    for (SlotWindowBatch::Read& r : batch->reads) {
        r.ok = snapshot(*r.heap, r.first, r.count, &window) && window.size() == r.size;
        if (r.ok && r.size != 0) {
            std::memcpy(batch->bytes.data() + r.offset, window.data(), r.size);
        }
    }
    constexpr size_t kMaxScratchWindowBytes = 64u * 1024u;
    if (window.capacity() > kMaxScratchWindowBytes) {
        std::vector<uint8_t>().swap(window);
    }
}

namespace {

// The runs refresh_table_entries reads for `group`, in its order: fn(heap, first, count) per
// contiguous table run (by its re-resolved base), then the heap-indexed slots. Also fills the
// resolved bases (once per unique parameter) / heap slots when asked. Resolves all table-base and
// heap-indexed GPU handles under a single DescriptorHeapRegistry shared_lock before invoking `fn`.
template <typename Fn>
void for_each_table_read(const DescriptorHeapRegistry& heaps,
                         const DescriptorSlotSource& source,
                         const BindGroupPlan& plan,
                         const CachedBindGroup& group,
                         std::vector<std::pair<uint32_t, ResolvedDescriptor>>* bases,
                         std::vector<std::pair<uint32_t, ResolvedDescriptor>>* heap_slots,
                         Fn&& fn) {
    thread_local std::vector<uint64_t> batch_handles;
    thread_local std::vector<ResolvedDescriptor> batch_resolved;
    thread_local std::vector<uint8_t> batch_ok;
    batch_handles.clear();

    const size_t n_table = group.table_bases.size();
    const size_t n_heap = group.heap_slots.size();
    const size_t total = n_table + n_heap;
    if (total != 0u) {
        batch_handles.reserve(total);
        for (const auto& b : group.table_bases) {
            batch_handles.push_back(b.second);
        }
        for (const CachedBindGroup::HeapSlot& s : group.heap_slots) {
            batch_handles.push_back(s.gpu_handle);
        }
        batch_resolved.resize(total);
        batch_ok.resize(total);
        heaps.resolve_gpu_batch(batch_handles, batch_resolved.data(), batch_ok.data());
    }

    const DescriptorHeap* last_reads_heap = nullptr;
    bool last_reads_val = false;
    auto source_reads_heap = [&](const DescriptorHeap& h) noexcept -> bool {
        if (&h != last_reads_heap) {
            last_reads_heap = &h;
            last_reads_val = source.reads(h);
        }
        return last_reads_val;
    };

    uint32_t last_param = kNoIndex;
    bool last_ok = false;
    ResolvedDescriptor last_resolved{};
    for (const BindGroupPlan::TableWindow& w : plan.table_runs()) {
        if (w.parameter_index != last_param) {
            last_param = w.parameter_index;
            last_ok = false;
            for (size_t bi = 0; bi < n_table; ++bi) {
                if (group.table_bases[bi].first == w.parameter_index) {
                    if (batch_ok[bi] != 0u) {
                        last_ok = true;
                        last_resolved = batch_resolved[bi];
                        if (bases != nullptr) {
                            bases->emplace_back(w.parameter_index, last_resolved);
                        }
                    }
                    break;
                }
            }
        }
        if (!last_ok || !source_reads_heap(*last_resolved.heap)) {
            continue;
        }
        const uint64_t first = static_cast<uint64_t>(last_resolved.index) + w.first_offset;
        if (first >= last_resolved.heap->capacity()) {
            continue;
        }
        const uint32_t count =
            static_cast<uint32_t>(std::min<uint64_t>(w.count, last_resolved.heap->capacity() - first));
        fn(*last_resolved.heap, static_cast<uint32_t>(first), count);
    }
    // Heap-indexed slots, by the handle read at the build (the root constants are part of the key).
    for (size_t hi = 0; hi < n_heap; ++hi) {
        if (batch_ok[n_table + hi] == 0u) {
            continue;
        }
        const ResolvedDescriptor& r = batch_resolved[n_table + hi];
        if (heap_slots != nullptr) {
            heap_slots->emplace_back(group.heap_slots[hi].entry, r);
        }
        if (source_reads_heap(*r.heap)) {
            fn(*r.heap, r.index, 1u);
        }
    }
}

}  // namespace

size_t list_table_reads(const DescriptorHeapRegistry& heaps,
                        const DescriptorSlotSource& source,
                        const BindGroupPlan& plan,
                        const CachedBindGroup& group,
                        SlotWindowBatch* batch) {
    if (!group.from_memory) {
        return 0;
    }
    size_t n = 0;
    for_each_table_read(heaps, source, plan, group, nullptr, nullptr,
                        [&](const DescriptorHeap& heap, uint32_t first, uint32_t count) {
                            SlotWindowBatch::Read r;
                            r.heap = &heap;
                            r.first = first;
                            r.count = count;
                            r.offset = batch->bytes.size();
                            r.size = size_t{count} * heap.increment();
                            batch->bytes.resize(r.offset + r.size);
                            batch->reads.push_back(r);
                            ++n;
                        });
    return n;
}

bool refresh_table_entries(const DescriptorHeapRegistry& heaps,
                           const DescriptorSlotSource& source,
                           const BindGroupPlan& plan,
                           GpuVaResolver resolver,
                           void* resolver_user,
                           CachedBindGroup* group,
                           bool force_rebuild,
                           const SlotWindowBatch* batch,
                           size_t batch_begin,
                           size_t batch_end) {
    if (!group->from_memory) {
        return false;
    }
    if (group->cbv_heap_refresh.active && cbv_slot_read::reevaluate_cbv_heap_slots(heaps, source, plan, group)) {
        force_rebuild = true;
    }
    // Resolve every table base again (the heap may be gone) and read the runs. Per-thread scratch:
    // this runs for every memory bind group of every executed list (#663).
    thread_local std::vector<std::pair<uint32_t, ResolvedDescriptor>> bases;
    thread_local std::vector<uint8_t> words;
    thread_local std::vector<uint8_t> window;
    thread_local std::vector<std::pair<uint32_t, ResolvedDescriptor>> heap_slots;
    thread_local std::vector<BindGroupEntry> prev_entries;
    bases.clear();
    words.clear();
    heap_slots.clear();
    // Runs read ahead (list_table_reads) are taken in order; any other is read now.
    // Stream-compare directly against group->built_words when !force_rebuild so unchanged
    // bind groups avoid copying any descriptor bytes into `words`.
    size_t next = batch_begin;
    if (batch != nullptr) {
        batch_end = std::min(batch_end, batch->reads.size());
    }
    bool words_match = !force_rebuild;
    size_t cmp_offset = 0;
    const uint8_t* const built_data = group->built_words.data();
    const size_t built_size = group->built_words.size();
    auto consume_chunk = [&](const uint8_t* ptr, size_t len) {
        if (words_match) {
            if (len <= built_size - cmp_offset &&
                (len == 0u || std::memcmp(built_data + cmp_offset, ptr, len) == 0)) {
                cmp_offset += len;
                return;
            }
            words_match = false;
            words.assign(built_data, built_data + cmp_offset);
        }
        if (len != 0u) {
            words.insert(words.end(), ptr, ptr + len);
        }
    };
    for_each_table_read(heaps, source, plan, *group, &bases, &heap_slots,
                        [&](const DescriptorHeap& heap, uint32_t first, uint32_t count) {
                            if (batch != nullptr && next < batch_end && batch->reads[next].heap == &heap &&
                                batch->reads[next].first == first && batch->reads[next].count == count) {
                                const SlotWindowBatch::Read& r = batch->reads[next++];
                                if (r.ok && r.size != 0u) {
                                    consume_chunk(batch->bytes.data() + r.offset, r.size);
                                }
                                return;
                            }
                            source.snapshot(heap, first, count, &window);
                            if (!window.empty()) {
                                consume_chunk(window.data(), window.size());
                            }
                        });
    if (words_match) {
        if (cmp_offset == built_size) {
            return false;
        }
        words.assign(built_data, built_data + cmp_offset);
    }
    if (!force_rebuild) {
        prev_entries.assign(group->entries.begin(), group->entries.end());
    }
    group->built_words.swap(words);  // (the old words are dropped at the next call)
    group->null_entries = 0;
    uint32_t cached_base_param = kNoIndex;
    const ResolvedDescriptor* cached_base_desc = nullptr;
    size_t heap_slot_cursor = 0;
    for (size_t i = 0; i < group->entries.size() && i < plan.entries().size(); ++i) {
        const PlanEntry& p = plan.entries()[i];
        BindGroupEntry& e = group->entries[i];
        if (p.source == PlanSource::DescriptorTable) {
            if (p.root_parameter_index != cached_base_param) {
                cached_base_param = p.root_parameter_index;
                cached_base_desc = nullptr;
                for (const auto& b : bases) {
                    if (b.first == p.root_parameter_index) {
                        cached_base_desc = &b.second;
                        break;
                    }
                }
            }
            e = BindGroupEntry{};
            e.binding = p.binding;
            e.root_parameter_index = p.root_parameter_index;
            if (cached_base_desc != nullptr) {
                table_entry(&source, *cached_base_desc->heap,
                            static_cast<uint32_t>(std::min<uint64_t>(
                                uint64_t{cached_base_desc->index} + p.table_offset, 0xffffffffu)),
                            p.register_class, resolver, resolver_user, &e, p.allow_any_readonly_buffer);
            }
        } else if (p.source == PlanSource::HeapIndexed) {
            const ResolvedDescriptor* slot_desc = nullptr;
            while (heap_slot_cursor < heap_slots.size() && heap_slots[heap_slot_cursor].first < i) {
                ++heap_slot_cursor;
            }
            if (heap_slot_cursor < heap_slots.size() && heap_slots[heap_slot_cursor].first == i) {
                slot_desc = &heap_slots[heap_slot_cursor].second;
                ++heap_slot_cursor;
            } else {
                for (const auto& s : heap_slots) {
                    if (s.first == i) {
                        slot_desc = &s.second;
                        break;
                    }
                }
            }
            e = BindGroupEntry{};
            e.binding = p.binding;
            e.root_parameter_index = p.root_parameter_index;
            if (slot_desc != nullptr) {
                table_entry(&source, *slot_desc->heap, slot_desc->index, p.register_class, resolver, resolver_user, &e, p.allow_any_readonly_buffer);
            }
        }
        group->null_entries += e.kind == BindResourceKind::Null ? 1u : 0u;
    }
    if (!force_rebuild && bind_group_entries_equal(prev_entries, group->entries)) {
        return false;
    }
    return true;
}

void BindGroupCache::clear(std::vector<uint32_t>* retired) {
    gpu_id_index_.clear();
    for (Slot& s : table_) {
        std::unique_ptr<CachedBindGroup> evicted;
        if (s.state == kBindSlotOccupied && s.entry != nullptr) {
            if (retired != nullptr && s.entry->gpu_id != 0) retired->push_back(s.entry->gpu_id);
            evicted = std::move(s.entry);
        }
        s.state = kBindSlotEmpty;
        s.hash = 0;
        if (evicted != nullptr) recycle_entry(std::move(evicted));
    }
    size_ = 0;
    tombstones_ = 0;
    last_hash_ = 0;
    last_layout_key_ = 0;
    last_entry_ = nullptr;
    if (last_hash_size_ != 0) {
        if (last_hash_table_.size() > 1024u) {
            std::vector<LayoutHashSlot>().swap(last_hash_table_);
        } else {
            for (LayoutHashSlot& s : last_hash_table_) {
                s.occupied = false;
            }
        }
        last_hash_size_ = 0;
    }
    reset_id_tracking();
    track_size();
}

BindGroupCache::~BindGroupCache() {
    table_.clear();
    free_entries_.clear();
    size_ = 0;
    tombstones_ = 0;
    last_hash_ = 0;
    last_layout_key_ = 0;
    last_entry_ = nullptr;
    track_size();
}

void BindGroupCache::track_size() noexcept {
    const size_t now = size_;
    if (now >= tracked_size_) {
        g_live_cached_bind_groups.fetch_add(now - tracked_size_, std::memory_order_relaxed);
    } else {
        g_live_cached_bind_groups.fetch_sub(tracked_size_ - now, std::memory_order_relaxed);
    }
    tracked_size_ = now;
}

uint32_t BindGroupCache::erase(const CachedBindGroup* group) {
    if (group == nullptr || table_.empty()) {
        return 0;
    }
    Slot* s = find_slot(group->key_hash);
    if (s != nullptr && s->entry.get() == group) {
        const uint32_t id = s->entry->gpu_id;
        if (last_entry_ == group) { last_entry_ = nullptr; last_hash_ = 0; last_layout_key_ = 0; }
        std::unique_ptr<CachedBindGroup> evicted = std::move(s->entry);
        s->state = kBindSlotTombstone;
        --size_;
        ++tombstones_;
        recycle_entry(std::move(evicted));
        if (size_ == 0) {
            reset_id_tracking();
        }
        track_size();
        return id;
    }
    return 0;
}

size_t BindGroupCache::evict_resource(uint32_t resource_id, std::vector<uint32_t>* retired) {
    if (resource_id == 0) {
        return 0;
    }
    return evict_resources_and_views(std::span<const uint32_t>(&resource_id, 1), {}, retired);
}

void BindGroupCache::reset_id_tracking() noexcept {
    if (!id_filter_.empty()) {
        std::fill(id_filter_.begin(), id_filter_.end(), uint64_t{0});
    }
    id_index_.clear();
    filter_notes_ = 0;
    gpu_id_index_.clear();
}

void BindGroupCache::set_gpu_id(CachedBindGroup& group, uint32_t gpu_id) {
    const uint32_t prev = group.gpu_id;
    if (prev != 0 && prev != gpu_id) {
        gpu_id_index_.remove(prev, group.key_hash);
    }
    group.gpu_id = gpu_id;
    if (gpu_id != 0 && gpu_id_index_.seeded()) {
        gpu_id_index_.add(gpu_id, group.key_hash);
    }
}

void BindGroupCache::note_group_ids(const CachedBindGroup& g) {
    auto set = [this, &g](uint32_t id, bool view) {
        if (id != 0) {
            if (id_filter_.empty()) {
                id_filter_.assign(kIdFilterBits / 64, 0);
            }
            const size_t b = id_filter_bit(id, view);
            id_filter_[b >> 6] |= uint64_t{1} << (b & 63);
            id_index_[id_index_key(id, view)].add(g.key_hash);
        }
    };
    for (const BindGroupEntry& e : g.entries) {
        set(e.resource_id, false);
        if (e.view.resource_id != e.resource_id) {
            set(e.view.resource_id, false);
        }
        set(e.view.counter_resource_id, false);
    }
    for (const CachedBindGroup::Relocation& r : g.relocations) {
        set(r.buffer_id, false);
    }
    for (const uint32_t vid : g.view_ids) {
        set(vid, true);
    }
    ++filter_notes_;
}

void BindGroupCache::note_group_bridge_ids(const CachedBindGroup& g) {
    if (g.relocations.empty() && g.view_ids.empty()) {
        return;
    }
    auto set = [this, &g](uint32_t id, bool view) {
        if (id != 0) {
            if (id_filter_.empty()) {
                id_filter_.assign(kIdFilterBits / 64, 0);
            }
            const size_t b = id_filter_bit(id, view);
            id_filter_[b >> 6] |= uint64_t{1} << (b & 63);
            id_index_[id_index_key(id, view)].add(g.key_hash);
        }
    };
    for (const CachedBindGroup::Relocation& r : g.relocations) {
        set(r.buffer_id, false);
    }
    for (const uint32_t vid : g.view_ids) {
        set(vid, true);
    }
    ++filter_notes_;
}

void BindGroupCache::rebuild_id_filter() {
    reset_id_tracking();
    if (size_ == 0) {
        return;
    }
    for (const Slot& s : table_) {
        if (s.state == kBindSlotOccupied && s.entry != nullptr) {
            note_group_ids(*s.entry);
        }
    }
    filter_notes_ = 0;
}

size_t BindGroupCache::evict_resources_and_views(std::span<const uint32_t> resource_ids,
                                                 std::span<const uint32_t> view_ids,
                                                 std::vector<uint32_t>* retired,
                                                 std::vector<uint64_t>* evicted_key_hashes) {
    if (size_ == 0 || (resource_ids.empty() && view_ids.empty())) {
        return 0;
    }
    {
        bool maybe = false;
        for (const uint32_t id : resource_ids) {
            if (id != 0 && filter_may_hold(id, false)) {
                maybe = true;
                break;
            }
        }
        for (size_t i = 0; !maybe && i < view_ids.size(); ++i) {
            maybe = view_ids[i] != 0 && filter_may_hold(view_ids[i], true);
        }
        if (!maybe) {
            return 0;  // no cached group references any of the ids
        }
    }
    const bool sort_res = resource_ids.size() > 8;
    if (sort_res) {
        scratch_evict_res_.assign(resource_ids.begin(), resource_ids.end());
        std::sort(scratch_evict_res_.begin(), scratch_evict_res_.end());
    }
    const bool sort_views = view_ids.size() > 8;
    if (sort_views) {
        scratch_evict_views_.assign(view_ids.begin(), view_ids.end());
        std::sort(scratch_evict_views_.begin(), scratch_evict_views_.end());
    }
    auto contains_res = [&](uint32_t id) noexcept -> bool {
        if (id == 0) {
            return false;
        }
        if (sort_res) {
            return std::binary_search(scratch_evict_res_.begin(), scratch_evict_res_.end(), id);
        }
        for (const uint32_t candidate : resource_ids) {
            if (candidate == id) {
                return true;
            }
        }
        return false;
    };
    auto contains_view = [&](uint32_t id) noexcept -> bool {
        if (id == 0) {
            return false;
        }
        if (sort_views) {
            return std::binary_search(scratch_evict_views_.begin(), scratch_evict_views_.end(), id);
        }
        for (const uint32_t candidate : view_ids) {
            if (candidate == id) {
                return true;
            }
        }
        return false;
    };
    auto references_any = [&](const CachedBindGroup& g) noexcept -> bool {
        if (!resource_ids.empty()) {
            for (const BindGroupEntry& e : g.entries) {
                if (contains_res(e.resource_id) ||
                    contains_res(e.view.resource_id) ||
                    contains_res(e.view.counter_resource_id)) {
                    return true;
                }
            }
            for (const CachedBindGroup::Relocation& r : g.relocations) {
                if (contains_res(r.buffer_id)) {
                    return true;
                }
            }
        }
        if (!view_ids.empty()) {
            for (const uint32_t vid : g.view_ids) {
                if (contains_view(vid)) {
                    return true;
                }
            }
        }
        return false;
    };
    // Candidates from the exact index instead of a table scan: every group referencing one of the
    // ids was noted with it. Visited in table order (slot address), as the scan did.
    std::vector<Slot*>& candidates = scratch_evict_slots_;
    candidates.clear();
    auto gather = [&](uint32_t id, bool view) {
        if (id == 0 || !filter_may_hold(id, view)) {
            return;
        }
        const auto it = id_index_.find(id_index_key(id, view));
        if (it == id_index_.end()) {
            return;
        }
        const IdHashList& list = it->second;
        for (uint32_t i = 0; i < list.small_count; ++i) {
            if (Slot* s = find_slot(list.small[i])) {
                candidates.push_back(s);
            }
        }
        for (const uint64_t h : list.overflow) {
            if (Slot* s = find_slot(h)) {
                candidates.push_back(s);
            }
        }
        id_index_.erase(it);  // every group referencing the id is evicted below
    };
    for (const uint32_t id : resource_ids) {
        gather(id, false);
    }
    for (const uint32_t id : view_ids) {
        gather(id, true);
    }
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    size_t dropped = 0;
    for (Slot* sp : candidates) {
        Slot& s = *sp;
        if (s.state == kBindSlotOccupied && s.entry != nullptr && references_any(*s.entry)) {
            if (retired != nullptr && s.entry->gpu_id != 0) retired->push_back(s.entry->gpu_id);
            if (evicted_key_hashes != nullptr) evicted_key_hashes->push_back(s.hash);
            if (last_entry_ == s.entry.get()) { last_entry_ = nullptr; last_hash_ = 0; last_layout_key_ = 0; }
            std::unique_ptr<CachedBindGroup> evicted = std::move(s.entry);
            s.state = kBindSlotTombstone; --size_; ++tombstones_; ++dropped;
            recycle_entry(std::move(evicted));
        }
    }
    if (size_ == 0) {
        if (tombstones_ > 0) {
            for (Slot& s : table_) {
                s.state = kBindSlotEmpty;
                s.hash = 0;
            }
            tombstones_ = 0;
        }
        reset_id_tracking();
    } else if (tombstones_ > size_ && !table_.empty() && (size_ + tombstones_) * 10 >= table_.size() * 7) {
        rehash(table_.size());
    }
    if (size_ != 0 && dropped != 0 && filter_notes_ > 2 * size_ + 256) {
        rebuild_id_filter();  // the dropped groups' bits are stale
    }
    track_size();
    return dropped;
}

size_t BindGroupCache::evict_gpu_ids(std::span<const uint32_t> gpu_ids,
                                     std::vector<uint32_t>* retired,
                                     std::vector<uint64_t>* evicted_key_hashes,
                                     bool (*should_skip)(uint32_t, void*),
                                     void* skip_user) {
    if (size_ == 0 || gpu_ids.empty()) {
        return 0;
    }
    bool seeded_now = false;
    if (!gpu_id_index_.seeded()) {
        gpu_id_index_.clear();
        for (const Slot& s : table_) {
            if (s.state == kBindSlotOccupied && s.entry != nullptr && s.entry->gpu_id != 0) {
                gpu_id_index_.add(s.entry->gpu_id, s.hash);
            }
        }
        gpu_id_index_.set_seeded(true);
        seeded_now = true;
    }
    if (gpu_id_index_.empty()) {
        ++(seeded_now ? gpu_id_walks_ : gpu_id_walks_skipped_);
        return 0;
    }
    size_t dropped = 0;
    for (const uint32_t id : gpu_ids) {
        if (id == 0) {
            continue;
        }
        scratch_key_.clear();
        if (!gpu_id_index_.take_if(id, should_skip, skip_user, &scratch_key_)) {
            continue;
        }
        for (const uint64_t h : scratch_key_) {
            Slot* sp = find_slot(h);
            if (sp == nullptr || sp->state != kBindSlotOccupied || sp->entry == nullptr || sp->entry->gpu_id != id) {
                continue;
            }
            if (retired != nullptr) retired->push_back(id);
            if (evicted_key_hashes != nullptr) evicted_key_hashes->push_back(sp->hash);
            if (last_entry_ == sp->entry.get()) { last_entry_ = nullptr; last_hash_ = 0; last_layout_key_ = 0; }
            sp->entry->gpu_id = 0;  // already removed from gpu_id_index_
            std::unique_ptr<CachedBindGroup> evicted = std::move(sp->entry);
            sp->state = kBindSlotTombstone; --size_; ++tombstones_; ++dropped;
            recycle_entry(std::move(evicted));
        }
    }
    if (seeded_now || dropped != 0) {
        ++gpu_id_walks_;
    } else {
        ++gpu_id_walks_skipped_;
        return 0;
    }
    if (size_ == 0) {
        if (tombstones_ > 0) {
            for (Slot& s : table_) {
                s.state = kBindSlotEmpty;
                s.hash = 0;
            }
            tombstones_ = 0;
        }
        reset_id_tracking();
    } else if (tombstones_ > size_ && !table_.empty() && (size_ + tombstones_) * 10 >= table_.size() * 7) {
        rehash(table_.size());
    }
    if (size_ != 0 && dropped != 0 && filter_notes_ > 2 * size_ + 256) {
        rebuild_id_filter();
    }
    track_size();
    return dropped;
}

size_t BindGroupCache::end_epoch(size_t max_entries, std::vector<uint32_t>* retired, size_t trim_over) {
    size_t dropped = 0;
    if (trim_over > max_entries) {
        trim_over = max_entries;
    }
    auto evict_slot = [&](Slot& s) {
        if (s.state != kBindSlotOccupied || s.entry == nullptr) return;
        if (retired != nullptr && s.entry->gpu_id != 0) retired->push_back(s.entry->gpu_id);
        if (last_entry_ == s.entry.get()) { last_entry_ = nullptr; last_hash_ = 0; last_layout_key_ = 0; }
        std::unique_ptr<CachedBindGroup> evicted = std::move(s.entry);
        s.state = kBindSlotTombstone; --size_; ++tombstones_; ++dropped;
        recycle_entry(std::move(evicted));
    };
    if (size_ > trim_over) {
        for (Slot& s : table_) {
            if (s.state == kBindSlotOccupied && s.entry != nullptr && s.entry->last_used_epoch < epoch_) {
                evict_slot(s);
            }
        }
        if (size_ > max_entries) {
            if (max_entries == 0) {
                dropped += size_;
                clear(retired);
            } else {
                std::vector<Slot*>& occupied = scratch_evict_slots_;
                occupied.clear();
                occupied.reserve(size_);
                for (Slot& s : table_) {
                    if (s.state == kBindSlotOccupied && s.entry != nullptr) occupied.push_back(&s);
                }
                const size_t to_drop = size_ - max_entries;
                if (to_drop < occupied.size()) {
                    std::nth_element(occupied.begin(), occupied.begin() + static_cast<std::ptrdiff_t>(to_drop),
                                     occupied.end(), [](const Slot* a, const Slot* b) noexcept {
                                         return a->entry->last_used_seq < b->entry->last_used_seq;
                                     });
                }
                const size_t limit = std::min(to_drop, occupied.size());
                for (size_t i = 0; i < limit; ++i) {
                    evict_slot(*occupied[i]);
                }
            }
        }
        if (size_ == 0 && tombstones_ > 0) {
            for (Slot& s : table_) {
                s.state = kBindSlotEmpty;
                s.hash = 0;
            }
            tombstones_ = 0;
        } else if (tombstones_ > size_ && !table_.empty()) {
            rehash(table_.size());
        }
    }
    if (size_ == 0) {
        reset_id_tracking();
    } else if (filter_notes_ > 2 * size_ + 256) {
        rebuild_id_filter();
    }
    const size_t max_last_hashes =
        max_entries >= (SIZE_MAX / 2u) ? SIZE_MAX : std::max<size_t>(max_entries * 2u, 256u);
    if (last_hash_size_ != 0 && (size_ == 0 || last_hash_size_ > max_last_hashes)) {
        if (size_ == 0 && last_hash_table_.size() > 1024u) {
            std::vector<LayoutHashSlot>().swap(last_hash_table_);
        } else {
            for (LayoutHashSlot& s : last_hash_table_) {
                s.occupied = false;
            }
        }
        last_hash_size_ = 0;
    }
    track_size();
    peak_epoch_entries_ = size_;  // the next epoch's peak starts from what survived
    ++epoch_;
    return dropped;
}

// ===========================================================================
// Resource state tracking
// ===========================================================================

namespace {

bool valid_state_combination(uint32_t state) noexcept {
    const uint32_t writes = state & ResourceStates::WriteMask;
    if (writes == 0) {
        return true;
    }
    // A write state must stand alone (single bit, nothing else).
    return state == writes && std::has_single_bit(writes);
}

constexpr uint32_t kTexturePromotableStates = ResourceStates::NonPixelShaderResource |
                                               ResourceStates::PixelShaderResource |
                                               ResourceStates::CopyDest | ResourceStates::CopySource;

bool access_satisfied(uint32_t state, uint32_t required) noexcept {
    if (required == ResourceStates::Common) {
        return state == ResourceStates::Common;
    }
    return (state & required) == required;
}

}  // namespace

const char* state_diagnostic_name(StateDiagnosticCode code) noexcept {
    switch (code) {
    case StateDiagnosticCode::BeforeStateMismatch: return "BeforeStateMismatch";
    case StateDiagnosticCode::UnknownResource: return "UnknownResource";
    case StateDiagnosticCode::SubresourceOutOfRange: return "SubresourceOutOfRange";
    case StateDiagnosticCode::InvalidStateCombination: return "InvalidStateCombination";
    case StateDiagnosticCode::RedundantTransition: return "RedundantTransition";
    case StateDiagnosticCode::InvalidBarrierFlags: return "InvalidBarrierFlags";
    case StateDiagnosticCode::SplitBarrierAlreadyBegun: return "SplitBarrierAlreadyBegun";
    case StateDiagnosticCode::SplitBarrierWithoutBegin: return "SplitBarrierWithoutBegin";
    case StateDiagnosticCode::SplitBarrierMismatch: return "SplitBarrierMismatch";
    case StateDiagnosticCode::UseDuringSplitBarrier: return "UseDuringSplitBarrier";
    case StateDiagnosticCode::AccessStateMismatch: return "AccessStateMismatch";
    case StateDiagnosticCode::ExecuteStateMismatch: return "ExecuteStateMismatch";
    case StateDiagnosticCode::InvalidBarrierType: return "InvalidBarrierType";
    }
    return "Unknown";
}

// --- ResourceStateRegistry -------------------------------------------------

Status ResourceStateRegistry::register_resource(uint32_t resource_id, const ResourceStateDesc& desc) {
    if (resource_id == 0 || desc.subresource_count == 0) {
        return Status::InvalidArgument;
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    GlobalResource r;
    r.subresource_count = desc.subresource_count;
    r.implicit_promotion = desc.implicit_promotion;
    r.uniform_state = desc.initial_state;
    if (!resources_.emplace(resource_id, std::move(r)).second) {
        return Status::ResourceAlreadyRegistered;
    }
    return Status::Ok;
}

void ResourceStateRegistry::unregister_resource(uint32_t resource_id) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    resources_.erase(resource_id);
}

bool ResourceStateRegistry::contains(uint32_t resource_id) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return resources_.count(resource_id) != 0;
}

uint32_t ResourceStateRegistry::state(uint32_t resource_id, uint32_t subresource) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = resources_.find(resource_id);
    if (it == resources_.end()) {
        return kStateUnknown;
    }
    const GlobalResource& r = it->second;
    if (subresource == kAllSubresources) {
        if (r.states.empty()) {
            return r.uniform_state;
        }
        for (uint32_t s : r.states) {
            if (s != r.states[0]) {
                return kStateUnknown;
            }
        }
        return r.states[0];
    }
    if (subresource >= r.subresource_count) {
        return kStateUnknown;
    }
    return r.states.empty() ? r.uniform_state : r.states[subresource];
}

bool ResourceStateRegistry::describe(uint32_t resource_id, uint32_t* subresource_count, bool* implicit_promotion) const {
    std::shared_lock<std::shared_mutex> lock(mutex_);
    auto it = resources_.find(resource_id);
    if (it == resources_.end()) {
        return false;
    }
    if (subresource_count != nullptr) {
        *subresource_count = it->second.subresource_count;
    }
    if (implicit_promotion != nullptr) {
        *implicit_promotion = it->second.implicit_promotion;
    }
    return true;
}

void ResourceStateRegistry::execute(const CommandListStateTracker& list, std::vector<StateDiagnostic>* diagnostics) {
    std::unique_lock<std::shared_mutex> lock(mutex_);
    auto report = [&](StateDiagnosticCode code, uint32_t id, uint32_t sub, uint32_t expected, uint32_t actual) {
        if (diagnostics != nullptr) {
            diagnostics->push_back(StateDiagnostic{code, id, sub, expected, actual, kNoIndex});
        }
    };
    for (const CommandListStateTracker::LocalResource& local : list.resources_) {
        auto it = resources_.find(local.id);
        if (it == resources_.end()) {
            report(StateDiagnosticCode::UnknownResource, local.id, kAllSubresources, 0, 0);
            continue;
        }
        GlobalResource& g = it->second;
        const uint32_t count = std::min(local.subresource_count, g.subresource_count);
        const bool local_uniform = local.uniform;
        if (local_uniform && g.states.empty()) {
            // Fast path: both uniform.
            const CommandListStateTracker::SubState& s = local.all;
            uint32_t final_state = g.uniform_state;
            bool promoted = false;
            if (s.expected != kStateUnknown) {
                const uint32_t gs = g.uniform_state;
                bool ok = s.expected_is_access ? access_satisfied(gs, s.expected) : gs == s.expected;
                if (!ok && gs == ResourceStates::Common &&
                    (g.implicit_promotion || (s.expected_is_access && (s.expected & ~kTexturePromotableStates) == 0))) {
                    ok = true;
                    promoted = true;
                }
                if (!ok) {
                    report(StateDiagnosticCode::ExecuteStateMismatch, local.id, kAllSubresources, s.expected, gs);
                }
            }
            if (s.state != kStateUnknown) {
                final_state = s.split_after != kStateUnknown ? s.split_after : s.state;
                if (g.implicit_promotion || (promoted && s.state == s.expected)) {
                    final_state = ResourceStates::Common;
                }
            }
            g.uniform_state = final_state;
            continue;
        }
        if (g.states.empty()) {
            g.states.assign(g.subresource_count, g.uniform_state);
        }
        for (uint32_t sub = 0; sub < count; ++sub) {
            const CommandListStateTracker::SubState& s = local_uniform ? local.all : local.subs[sub];
            uint32_t& gs = g.states[sub];
            bool promoted = false;
            if (s.expected != kStateUnknown) {
                bool ok = s.expected_is_access ? access_satisfied(gs, s.expected) : gs == s.expected;
                if (!ok && gs == ResourceStates::Common &&
                    (g.implicit_promotion || (s.expected_is_access && (s.expected & ~kTexturePromotableStates) == 0))) {
                    ok = true;
                    promoted = true;
                }
                if (!ok) {
                    report(StateDiagnosticCode::ExecuteStateMismatch, local.id, sub, s.expected, gs);
                }
            }
            if (s.state != kStateUnknown) {
                gs = s.split_after != kStateUnknown ? s.split_after : s.state;
                if (g.implicit_promotion || (promoted && s.state == s.expected)) {
                    gs = ResourceStates::Common;
                }
            }
        }
        bool all_equal = true;
        for (uint32_t v : g.states) {
            all_equal = all_equal && v == g.states[0];
        }
        if (all_equal) {
            g.uniform_state = g.states[0];
            g.states.clear();
        }
    }
}

// --- CommandListStateTracker -----------------------------------------------

namespace {

constexpr size_t kTrackerIndexInitialCapacity = 64;

inline uint32_t hash_resource_id(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

}  // namespace

uint32_t CommandListStateTracker::index_find(uint32_t key) const noexcept {
    if (index_table_.empty()) {
        return kNoIndex;
    }
    const size_t mask = index_table_.size() - 1;
    size_t idx = hash_resource_id(key) & mask;
    for (;;) {
        const IndexSlot& s = index_table_[idx];
        if (s.value == kNoIndex) {
            return kNoIndex;
        }
        if (s.key == key) {
            return s.value;
        }
        idx = (idx + 1) & mask;
    }
}

void CommandListStateTracker::index_insert(uint32_t key, uint32_t value) {
    if (index_table_.empty()) {
        index_table_.resize(kTrackerIndexInitialCapacity);
    } else if ((index_size_ + 1) * 10 >= index_table_.size() * 7) {
        const size_t new_cap = index_table_.size() * 2;
        std::vector<IndexSlot> next(new_cap);
        const size_t mask = new_cap - 1;
        for (const IndexSlot& s : index_table_) {
            if (s.value == kNoIndex) {
                continue;
            }
            size_t idx = hash_resource_id(s.key) & mask;
            while (next[idx].value != kNoIndex) {
                idx = (idx + 1) & mask;
            }
            next[idx] = s;
        }
        index_table_ = std::move(next);
    }
    const size_t mask = index_table_.size() - 1;
    size_t idx = hash_resource_id(key) & mask;
    while (index_table_[idx].value != kNoIndex) {
        idx = (idx + 1) & mask;
    }
    index_table_[idx] = IndexSlot{key, value};
    ++index_size_;
}

void CommandListStateTracker::reset() {
    resources_.clear();
    if (index_size_ != 0) {
        for (IndexSlot& s : index_table_) {
            s.value = kNoIndex;
        }
        index_size_ = 0;
    }
    diagnostics_.clear();
    dropped_diagnostics_ = 0;
    uav_barriers_ = 0;
    aliasing_barriers_ = 0;
}

void CommandListStateTracker::diag(
    StateDiagnosticCode code,
    uint32_t id,
    uint32_t sub,
    uint32_t expected,
    uint32_t actual,
    uint32_t index) {
    if (diagnostics_.size() >= kMaxDiagnostics) {
        ++dropped_diagnostics_;
        return;
    }
    diagnostics_.push_back(StateDiagnostic{code, id, sub, expected, actual, index});
}

CommandListStateTracker::LocalResource* CommandListStateTracker::touch(uint32_t resource_id, uint32_t barrier_index) {
    const uint32_t existing = index_find(resource_id);
    if (existing != kNoIndex) {
        return &resources_[existing];
    }
    uint32_t count = 0;
    bool promotion = false;
    if (registry_ == nullptr || !registry_->describe(resource_id, &count, &promotion)) {
        diag(StateDiagnosticCode::UnknownResource, resource_id, kAllSubresources, 0, 0, barrier_index);
        return nullptr;
    }
    LocalResource r;
    r.id = resource_id;
    r.subresource_count = count;
    r.implicit_promotion = promotion;
    index_insert(resource_id, static_cast<uint32_t>(resources_.size()));
    resources_.push_back(std::move(r));
    return &resources_.back();
}

const CommandListStateTracker::LocalResource* CommandListStateTracker::find(uint32_t resource_id) const {
    const uint32_t existing = index_find(resource_id);
    return existing == kNoIndex ? nullptr : &resources_[existing];
}

const CommandListStateTracker::SubState* CommandListStateTracker::sub_state(
    uint32_t resource_id,
    uint32_t subresource) const {
    const LocalResource* r = find(resource_id);
    if (r == nullptr) {
        return nullptr;
    }
    if (r->uniform) {
        return (subresource == kAllSubresources || subresource < r->subresource_count) ? &r->all : nullptr;
    }
    if (subresource == kAllSubresources || subresource >= r->subresource_count) {
        return nullptr;
    }
    return &r->subs[subresource];
}

uint32_t CommandListStateTracker::state(uint32_t resource_id, uint32_t subresource) const {
    const SubState* s = sub_state(resource_id, subresource);
    return s == nullptr ? kStateUnknown : s->state;
}

uint32_t CommandListStateTracker::expected_initial_state(uint32_t resource_id, uint32_t subresource) const {
    const SubState* s = sub_state(resource_id, subresource);
    return s == nullptr ? kStateUnknown : s->expected;
}

bool CommandListStateTracker::in_split_barrier(uint32_t resource_id, uint32_t subresource) const {
    const SubState* s = sub_state(resource_id, subresource);
    return s != nullptr && s->split_after != kStateUnknown;
}

bool CommandListStateTracker::is_uniform(uint32_t resource_id) const {
    const LocalResource* r = find(resource_id);
    return r == nullptr || r->uniform;
}

void CommandListStateTracker::maybe_collapse(LocalResource& r) {
    if (r.uniform) {
        return;
    }
    for (const SubState& s : r.subs) {
        if (!(s == r.subs[0])) {
            return;
        }
    }
    r.all = r.subs[0];
    r.subs.clear();
    r.uniform = true;
}

void CommandListStateTracker::transition_sub(
    LocalResource& r,
    SubState& s,
    uint32_t sub,
    const ResourceBarrier& b,
    uint32_t index) {
    const uint32_t before = b.state_before;
    const uint32_t after = b.state_after;
    if ((b.flags & ResourceBarrierFlags::EndOnly) != 0) {
        if (s.split_after == kStateUnknown) {
            if (s.state == kStateUnknown) {
                // Split begun in an earlier command list: the queue state is `after` by now.
                s.expected = after;
                s.expected_is_access = 0;
            } else {
                diag(StateDiagnosticCode::SplitBarrierWithoutBegin, r.id, sub, s.state, before, index);
            }
        } else if (s.split_after != after) {
            diag(StateDiagnosticCode::SplitBarrierMismatch, r.id, sub, s.split_after, after, index);
        }
        s.state = after;
        s.split_after = kStateUnknown;
        return;
    }
    const bool begin = (b.flags & ResourceBarrierFlags::BeginOnly) != 0;
    if (s.split_after != kStateUnknown) {
        diag(begin ? StateDiagnosticCode::SplitBarrierAlreadyBegun : StateDiagnosticCode::UseDuringSplitBarrier,
             r.id, sub, s.split_after, before, index);
        s.state = s.split_after;
        s.split_after = kStateUnknown;
    }
    if (s.state == kStateUnknown) {
        s.expected = before;
        s.expected_is_access = 0;
        s.state = before;
    } else if (s.state != before && !(r.implicit_promotion && s.state == ResourceStates::Common)) {
        diag(StateDiagnosticCode::BeforeStateMismatch, r.id, sub, s.state, before, index);
    }
    if (before == after) {
        diag(StateDiagnosticCode::RedundantTransition, r.id, sub, before, after, index);
    }
    if (begin) {
        s.state = before;
        s.split_after = after;
    } else {
        s.state = after;
    }
}

void CommandListStateTracker::resource_barrier(uint32_t count, const ResourceBarrier* barriers) {
    if (barriers == nullptr) {
        return;
    }
    for (uint32_t k = 0; k < count; ++k) {
        const ResourceBarrier& b = barriers[k];
        switch (b.type) {
        case ResourceBarrierType::Transition: {
            if (b.flags > (ResourceBarrierFlags::BeginOnly | ResourceBarrierFlags::EndOnly) ||
                b.flags == (ResourceBarrierFlags::BeginOnly | ResourceBarrierFlags::EndOnly)) {
                diag(StateDiagnosticCode::InvalidBarrierFlags, b.resource_id, b.subresource, 0, b.flags, k);
                break;
            }
            if (!valid_state_combination(b.state_before) || !valid_state_combination(b.state_after)) {
                diag(StateDiagnosticCode::InvalidStateCombination, b.resource_id, b.subresource, b.state_before,
                     b.state_after, k);
            }
            LocalResource* r = touch(b.resource_id, k);
            if (r == nullptr) {
                break;
            }
            if (b.subresource == kAllSubresources) {
                if (r->uniform) {
                    transition_sub(*r, r->all, kAllSubresources, b, k);
                } else {
                    for (uint32_t sub = 0; sub < r->subresource_count; ++sub) {
                        transition_sub(*r, r->subs[sub], sub, b, k);
                    }
                    maybe_collapse(*r);
                }
                break;
            }
            if (b.subresource >= r->subresource_count) {
                diag(StateDiagnosticCode::SubresourceOutOfRange, b.resource_id, b.subresource, r->subresource_count,
                     b.subresource, k);
                break;
            }
            if (r->subresource_count == 1) {
                transition_sub(*r, r->all, 0, b, k);
                break;
            }
            if (r->uniform) {
                r->subs.assign(r->subresource_count, r->all);
                r->uniform = false;
            }
            transition_sub(*r, r->subs[b.subresource], b.subresource, b, k);
            maybe_collapse(*r);
            break;
        }
        case ResourceBarrierType::Uav:
            ++uav_barriers_;
            if (b.flags != ResourceBarrierFlags::None) {
                diag(StateDiagnosticCode::InvalidBarrierFlags, b.resource_id, kAllSubresources, 0, b.flags, k);
            }
            if (b.resource_id != 0) {
                touch(b.resource_id, k);
            }
            break;
        case ResourceBarrierType::Aliasing:
            ++aliasing_barriers_;
            if (b.flags != ResourceBarrierFlags::None) {
                diag(StateDiagnosticCode::InvalidBarrierFlags, b.resource_after, kAllSubresources, 0, b.flags, k);
            }
            if (b.resource_before != 0) {
                touch(b.resource_before, k);
            }
            if (b.resource_after != 0) {
                touch(b.resource_after, k);
            }
            break;
        default:
            diag(StateDiagnosticCode::InvalidBarrierType, b.resource_id, b.subresource, 0,
                 static_cast<uint32_t>(b.type), k);
            break;
        }
    }
}

void CommandListStateTracker::access_sub(LocalResource& r, SubState& s, uint32_t sub, uint32_t required) {
    if (s.split_after != kStateUnknown) {
        diag(StateDiagnosticCode::UseDuringSplitBarrier, r.id, sub, s.split_after, required, kNoIndex);
        return;
    }
    if (s.state == kStateUnknown) {
        s.expected = required;
        s.expected_is_access = 1;
        s.state = required;
        return;
    }
    if (access_satisfied(s.state, required)) {
        return;
    }
    if (s.state == ResourceStates::Common &&
        (r.implicit_promotion || (required & ~kTexturePromotableStates) == 0)) {
        s.state = required;  // implicit promotion
        return;
    }
    diag(StateDiagnosticCode::AccessStateMismatch, r.id, sub, s.state, required, kNoIndex);
}

void CommandListStateTracker::note_access(uint32_t resource_id, uint32_t subresource, uint32_t required_states) {
    LocalResource* r = touch(resource_id, kNoIndex);
    if (r == nullptr) {
        return;
    }
    if (subresource == kAllSubresources) {
        if (r->uniform) {
            access_sub(*r, r->all, kAllSubresources, required_states);
        } else {
            for (uint32_t sub = 0; sub < r->subresource_count; ++sub) {
                access_sub(*r, r->subs[sub], sub, required_states);
            }
            maybe_collapse(*r);
        }
        return;
    }
    if (subresource >= r->subresource_count) {
        diag(StateDiagnosticCode::SubresourceOutOfRange, resource_id, subresource, r->subresource_count, subresource,
             kNoIndex);
        return;
    }
    if (r->subresource_count == 1) {
        access_sub(*r, r->all, 0, required_states);
        return;
    }
    if (r->uniform) {
        r->subs.assign(r->subresource_count, r->all);
        r->uniform = false;
    }
    access_sub(*r, r->subs[subresource], subresource, required_states);
    maybe_collapse(*r);
}

// ===========================================================================
// UsageScope
// ===========================================================================

namespace {

bool read_only(ResourceUsage u) noexcept {
    return u == ResourceUsage::Sampled || u == ResourceUsage::StorageRead || u == ResourceUsage::DepthStencilRead;
}

bool spans_overlap(uint32_t a_first, uint32_t a_count, uint32_t b_first, uint32_t b_count) noexcept {
    const uint64_t a_end = a_count == kAllMips ? std::numeric_limits<uint64_t>::max()
                                               : static_cast<uint64_t>(a_first) + a_count;
    const uint64_t b_end = b_count == kAllMips ? std::numeric_limits<uint64_t>::max()
                                               : static_cast<uint64_t>(b_first) + b_count;
    return a_first < b_end && b_first < a_end;
}

bool ranges_overlap(const SubresourceRange& a, const SubresourceRange& b) noexcept {
    return spans_overlap(a.first_mip, a.mip_count, b.first_mip, b.mip_count) &&
           spans_overlap(a.first_slice, a.slice_count, b.first_slice, b.slice_count) &&
           spans_overlap(a.first_plane, a.plane_count, b.first_plane, b.plane_count);
}

}  // namespace

SubresourceRange view_subresource_range(const ViewDescriptor& view) noexcept {
    SubresourceRange r;  // default: everything
    const uint32_t dim = view.dimension;
    auto mips = [&](uint32_t first, uint32_t count) {
        r.first_mip = first;
        r.mip_count = count;
    };
    auto slices = [&](uint32_t first, uint32_t count) {
        r.first_slice = first;
        r.slice_count = count;
    };
    const auto array_slices = [](uint32_t array_size) noexcept -> uint32_t {
        return (array_size == 0u || array_size == 0xffffffffu) ? kAllMips : array_size;
    };
    const auto cube_array_slices = [](uint32_t num_cubes) noexcept -> uint32_t {
        return (num_cubes == 0u || num_cubes > kAllMips / 6u) ? kAllMips : num_cubes * 6u;
    };
    switch (view.kind) {
    case DescriptorKind::Srv: {
        const uint32_t mip_count = (view.mip_levels == 0u || view.mip_levels == 0xffffu) ? kAllMips : view.mip_levels;
        switch (dim) {
        case ViewDimension::Texture1D:
        case ViewDimension::Texture2D:
            mips(view.first_mip, mip_count);
            slices(0, 1);
            r.first_plane = view.plane_slice;
            r.plane_count = 1;
            break;
        case ViewDimension::Texture1DArray:
        case ViewDimension::Texture2DArray:
            mips(view.first_mip, mip_count);
            slices(view.first_array_slice, array_slices(view.array_size));
            r.first_plane = view.plane_slice;
            r.plane_count = 1;
            break;
        case ViewDimension::Texture2DMs:
            mips(0, 1);
            slices(0, 1);
            break;
        case ViewDimension::Texture2DMsArray:
            mips(0, 1);
            slices(view.first_array_slice, array_slices(view.array_size));
            break;
        case ViewDimension::Texture3D:
            mips(view.first_mip, mip_count);
            break;
        case ViewDimension::TextureCube:
            mips(view.first_mip, mip_count);
            slices(0, 6);
            break;
        case ViewDimension::TextureCubeArray:
            mips(view.first_mip, mip_count);
            slices(view.first_array_slice, cube_array_slices(view.array_size));
            break;
        default:
            break;
        }
        break;
    }
    case DescriptorKind::Uav:
    case DescriptorKind::Rtv:
        switch (dim) {
        case ViewDimension::Texture1D:
        case ViewDimension::Texture2D:
            mips(view.first_mip, 1);
            slices(0, 1);
            r.first_plane = view.plane_slice;
            r.plane_count = 1;
            break;
        case ViewDimension::Texture1DArray:
        case ViewDimension::Texture2DArray:
            mips(view.first_mip, 1);
            slices(view.first_array_slice, array_slices(view.array_size));
            r.first_plane = view.plane_slice;
            r.plane_count = 1;
            break;
        case ViewDimension::Texture2DMs:
            mips(0, 1);
            slices(0, 1);
            break;
        case ViewDimension::Texture2DMsArray:
            mips(0, 1);
            slices(view.first_array_slice, array_slices(view.array_size));
            break;
        case ViewDimension::Texture3D:
            mips(view.first_mip, 1);
            break;
        case ViewDimension::TextureCube:
            // GFX10 T# descriptors decoded as cubemap UAVs (descriptor_words.cpp) target one mip
            // across all 6 faces; keep first_mip exact for UsageScope and mip-write tracking.
            mips(view.first_mip, 1);
            slices(0, 6);
            break;
        case ViewDimension::TextureCubeArray:
            mips(view.first_mip, 1);
            slices(view.first_array_slice, cube_array_slices(view.array_size));
            break;
        default:
            break;
        }
        break;
    case DescriptorKind::Dsv:
        switch (dim) {
        case DsvDimension::Texture1D:
        case DsvDimension::Texture2D:
            mips(view.first_mip, 1);
            slices(0, 1);
            break;
        case DsvDimension::Texture1DArray:
        case DsvDimension::Texture2DArray:
            mips(view.first_mip, 1);
            slices(view.first_array_slice, array_slices(view.array_size));
            break;
        case DsvDimension::Texture2DMs:
            mips(0, 1);
            slices(0, 1);
            break;
        case DsvDimension::Texture2DMsArray:
            mips(0, 1);
            slices(view.first_array_slice, array_slices(view.array_size));
            break;
        default:
            break;
        }
        break;
    default:
        break;
    }
    return r;
}

ResourceUsage view_usage(const ViewDescriptor& view) noexcept {
    switch (view.kind) {
    case DescriptorKind::Uav:
        return ResourceUsage::StorageWrite;
    case DescriptorKind::Rtv:
        return ResourceUsage::RenderTarget;
    case DescriptorKind::Dsv:
        return (view.flags & DsvFlags::ReadOnlyDepth) != 0 ? ResourceUsage::DepthStencilRead
                                                           : ResourceUsage::DepthStencilWrite;
    default:
        return ResourceUsage::Sampled;
    }
}

void UsageScope::add(uint32_t resource_id, const SubresourceRange& range, ResourceUsage usage) {
    usages_.push_back(Usage{resource_id, static_cast<uint32_t>(usages_.size()), range, usage});
}

size_t UsageScope::find_conflicts(std::vector<UsageConflict>* out) {
    if (usages_.size() <= 1u) {
        return 0;
    }
    sorted_ = usages_;
    std::sort(sorted_.begin(), sorted_.end(), [](const Usage& a, const Usage& b) {
        return a.resource_id != b.resource_id ? a.resource_id < b.resource_id : a.index < b.index;
    });
    size_t found = 0;
    for (size_t i = 0; i < sorted_.size(); ++i) {
        for (size_t j = i + 1; j < sorted_.size() && sorted_[j].resource_id == sorted_[i].resource_id; ++j) {
            const Usage& a = sorted_[i];
            const Usage& b = sorted_[j];
            const bool compatible = (read_only(a.usage) && read_only(b.usage)) ||
                                    (a.usage == ResourceUsage::StorageWrite && b.usage == ResourceUsage::StorageWrite);
            if (compatible || !ranges_overlap(a.range, b.range)) {
                continue;
            }
            ++found;
            if (out != nullptr) {
                out->push_back(UsageConflict{a.resource_id, a.usage, b.usage, a.index, b.index});
            }
        }
    }
    return found;
}

}  // namespace playgta6::gpu::d3d12_state
