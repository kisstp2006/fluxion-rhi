/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What each format is made of, and the sizes that follow from it. */
#include "fluxion_rhi_internal.h"

#define PLAIN(bytes, channels) {bytes, 1, 1, channels, false, false, false, false}
#define FLOAT(bytes, channels) {bytes, 1, 1, channels, true, false, false, false}
#define SRGB(bytes, channels) {bytes, 1, 1, channels, false, true, false, false}
#define BLOCK(bytes, size, channels, is_float, srgb) {bytes, size, size, channels, is_float, srgb, false, false}

static const fx_rhi_format_info formats[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_FORMAT_NONE] = {0, 1, 1, 0, false, false, false, false},
    [FX_RHI_R8_UNORM] = PLAIN(1, 1),
    [FX_RHI_RG8_UNORM] = PLAIN(2, 2),
    [FX_RHI_RGBA8_UNORM] = PLAIN(4, 4),
    [FX_RHI_RGBA8_UNORM_SRGB] = SRGB(4, 4),
    [FX_RHI_BGRA8_UNORM] = PLAIN(4, 4),
    [FX_RHI_BGRA8_UNORM_SRGB] = SRGB(4, 4),
    [FX_RHI_R16_FLOAT] = FLOAT(2, 1),
    [FX_RHI_RG16_FLOAT] = FLOAT(4, 2),
    [FX_RHI_RGBA16_FLOAT] = FLOAT(8, 4),
    [FX_RHI_R32_FLOAT] = FLOAT(4, 1),
    [FX_RHI_RG32_FLOAT] = FLOAT(8, 2),
    [FX_RHI_RGBA32_FLOAT] = FLOAT(16, 4),
    [FX_RHI_RGB10A2_UNORM] = PLAIN(4, 4),
    [FX_RHI_RG11B10_FLOAT] = FLOAT(4, 3),
    [FX_RHI_DEPTH16_UNORM] = {2, 1, 1, 1, false, false, true, false},
    [FX_RHI_DEPTH24_STENCIL8] = {4, 1, 1, 2, false, false, true, true},
    [FX_RHI_DEPTH32_FLOAT] = {4, 1, 1, 1, true, false, true, false},
    [FX_RHI_DEPTH32_FLOAT_STENCIL8] = {8, 1, 1, 2, true, false, true, true},
    [FX_RHI_BC1_RGBA_UNORM] = BLOCK(8, 4, 4, false, false),
    [FX_RHI_BC1_RGBA_UNORM_SRGB] = BLOCK(8, 4, 4, false, true),
    [FX_RHI_BC3_RGBA_UNORM] = BLOCK(16, 4, 4, false, false),
    [FX_RHI_BC3_RGBA_UNORM_SRGB] = BLOCK(16, 4, 4, false, true),
    [FX_RHI_BC4_R_UNORM] = BLOCK(8, 4, 1, false, false),
    [FX_RHI_BC5_RG_UNORM] = BLOCK(16, 4, 2, false, false),
    [FX_RHI_BC6H_RGB_UFLOAT] = BLOCK(16, 4, 3, true, false),
    [FX_RHI_BC7_RGBA_UNORM] = BLOCK(16, 4, 4, false, false),
    [FX_RHI_BC7_RGBA_UNORM_SRGB] = BLOCK(16, 4, 4, false, true),
    [FX_RHI_ETC2_RGB8_UNORM] = BLOCK(8, 4, 3, false, false),
    [FX_RHI_ETC2_RGB8_UNORM_SRGB] = BLOCK(8, 4, 3, false, true),
    [FX_RHI_ETC2_RGBA8_UNORM] = BLOCK(16, 4, 4, false, false),
    [FX_RHI_ETC2_RGBA8_UNORM_SRGB] = BLOCK(16, 4, 4, false, true),
    [FX_RHI_ASTC_4X4_UNORM] = BLOCK(16, 4, 4, false, false),
    [FX_RHI_ASTC_4X4_UNORM_SRGB] = BLOCK(16, 4, 4, false, true),
    [FX_RHI_ASTC_6X6_UNORM] = BLOCK(16, 6, 4, false, false),
    [FX_RHI_ASTC_6X6_UNORM_SRGB] = BLOCK(16, 6, 4, false, true),
    [FX_RHI_ASTC_8X8_UNORM] = BLOCK(16, 8, 4, false, false),
    [FX_RHI_ASTC_8X8_UNORM_SRGB] = BLOCK(16, 8, 4, false, true),
    [FX_RHI_R8_UINT] = PLAIN(1, 1),
};

const fx_rhi_format_info *fx_rhi_format_describe(fx_rhi_format format) {
    return &formats[(unsigned)format < FX_RHI_FORMAT_COUNT ? format : FX_RHI_FORMAT_NONE];
}

bool fx_rhi_format_is_compressed(fx_rhi_format format) { return fx_rhi_format_describe(format)->block_width > 1; }

size_t fx_rhi_format_row_bytes(fx_rhi_format format, uint32_t width) {
    const fx_rhi_format_info *f = fx_rhi_format_describe(format);
    return (size_t)((width + f->block_width - 1) / f->block_width) * f->block_bytes;
}

uint32_t fx_rhi_format_row_count(fx_rhi_format format, uint32_t height) {
    const fx_rhi_format_info *f = fx_rhi_format_describe(format);
    return (height + f->block_height - 1) / f->block_height;
}

size_t fx_rhi_format_image_bytes(fx_rhi_format format, uint32_t width, uint32_t height) {
    return fx_rhi_format_row_bytes(format, width) * fx_rhi_format_row_count(format, height);
}

uint32_t fx_rhi_mip_extent(uint32_t size, uint32_t level) {
    uint32_t s = size >> (level < 31 ? level : 31);
    return s ? s : 1;
}

uint32_t fx_rhi_full_mip_count(uint32_t width, uint32_t height, uint32_t depth) {
    uint32_t largest = width > height ? width : height, levels = 1;
    if (depth > largest) largest = depth;
    while (largest >>= 1) levels++;
    return levels;
}

uint32_t fx_rhi_vertex_format_size(fx_rhi_vertex_format format) {
    switch (format) {
    case FX_RHI_FLOAT2: return 8;
    case FX_RHI_FLOAT3: return 12;
    case FX_RHI_FLOAT4: return 16;
    default: return 4;
    }
}
