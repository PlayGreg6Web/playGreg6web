#pragma once

// Byte size per element for standard DXGI typed buffer SRV/UAV formats (`Buffer<T>` / `RWBuffer<T>`).
// Used by descriptor view translation when `structure_byte_stride == 0` and `(flags & Raw) == 0`.

#include <cstdint>

namespace playgta6::gpu::d3d12_state {

constexpr uint32_t dxgi_typed_buffer_element_bytes(uint32_t dxgi_format) noexcept {
    switch (dxgi_format) {
    // 16 bytes (128-bit): R32G32B32A32_{TYPELESS,FLOAT,UINT,SINT}
    case 1:
    case 2:
    case 3:
    case 4:
        return 16u;

    // 12 bytes (96-bit): R32G32B32_{TYPELESS,FLOAT,UINT,SINT}
    case 5:
    case 6:
    case 7:
    case 8:
        return 12u;

    // 8 bytes (64-bit): R16G16B16A16_*, R32G32_*
    case 9:
    case 10:
    case 11:
    case 12:
    case 13:
    case 14:
    case 15:
    case 16:
    case 17:
    case 18:
        return 8u;

    // 4 bytes (32-bit): R10G10B10A2_*, R11G11B10_FLOAT, R8G8B8A8_*, R16G16_*, R32_*,
    // R9G9B9E5_SHAREDEXP, B8G8R8{A,X}8_*, R10G10B10_XR_BIAS_A2_UNORM, Xbox R10G10B10_{7E3,6E4}_A2_FLOAT
    case 23:
    case 24:
    case 25:
    case 26:
    case 27:
    case 28:
    case 29:
    case 30:
    case 31:
    case 32:
    case 33:
    case 34:
    case 35:
    case 36:
    case 37:
    case 38:
    case 39:
    case 40:
    case 41:
    case 42:
    case 43:
    case 67:
    case 87:
    case 88:
    case 89:
    case 90:
    case 91:
    case 92:
    case 93:
    case 116:
    case 117:
        return 4u;

    // 2 bytes (16-bit): R8G8_*, R16_*, B5G6R5_UNORM, B5G5R5A1_UNORM, B4G4R4A4_UNORM
    case 48:
    case 49:
    case 50:
    case 51:
    case 52:
    case 53:
    case 54:
    case 55:
    case 56:
    case 57:
    case 58:
    case 59:
    case 85:
    case 86:
    case 115:
        return 2u;

    // 1 byte (8-bit): R8_*, A8_UNORM
    case 60:
    case 61:
    case 62:
    case 63:
    case 64:
    case 65:
        return 1u;

    default:
        return 0u;
    }
}

}  // namespace playgta6::gpu::d3d12_state
