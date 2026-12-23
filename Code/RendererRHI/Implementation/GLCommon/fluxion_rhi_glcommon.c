/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include "fluxion_rhi_glcommon.h"

/* The tokens, by their Khronos names. */
enum {
    UNSIGNED_BYTE = 0x1401, UNSIGNED_SHORT = 0x1403, UNSIGNED_INT = 0x1405, FLOAT = 0x1406, HALF_FLOAT = 0x140B,
    RED = 0x1903, RG = 0x8227, RGB = 0x1907, RGBA = 0x1908, DEPTH_COMPONENT = 0x1902, DEPTH_STENCIL = 0x84F9,
    R8 = 0x8229, RG8 = 0x822B, RGBA8 = 0x8058, SRGB8_ALPHA8 = 0x8C43, R16F = 0x822D, RG16F = 0x822F, RGBA16F = 0x881A,
    R32F = 0x822E, RG32F = 0x8230, RGBA32F = 0x8814, RGB10_A2 = 0x8059, R11F_G11F_B10F = 0x8C3A,
    UNSIGNED_INT_2_10_10_10_REV = 0x8368, UNSIGNED_INT_10F_11F_11F_REV = 0x8C3B, UNSIGNED_INT_24_8 = 0x84FA,
    FLOAT_32_UNSIGNED_INT_24_8_REV = 0x8DAD,
    DEPTH_COMPONENT16 = 0x81A5, DEPTH24_STENCIL8 = 0x88F0, DEPTH_COMPONENT32F = 0x8CAC, DEPTH32F_STENCIL8 = 0x8CAD,
    RGBA_S3TC_DXT1 = 0x83F1, RGBA_S3TC_DXT5 = 0x83F3, SRGB_ALPHA_S3TC_DXT1 = 0x8C4D, SRGB_ALPHA_S3TC_DXT5 = 0x8C4F,
    RED_RGTC1 = 0x8DBB, RG_RGTC2 = 0x8DBD, RGB_BPTC_UNSIGNED_FLOAT = 0x8E8F, RGBA_BPTC_UNORM = 0x8E8C, SRGB_ALPHA_BPTC_UNORM = 0x8E8D,
    RGB8_ETC2 = 0x9274, SRGB8_ETC2 = 0x9275, RGBA8_ETC2_EAC = 0x9278, SRGB8_ALPHA8_ETC2_EAC = 0x9279,
    RGBA_ASTC_4X4 = 0x93B0, RGBA_ASTC_6X6 = 0x93B4, RGBA_ASTC_8X8 = 0x93B7,
    SRGB8_ALPHA8_ASTC_4X4 = 0x93D0, SRGB8_ALPHA8_ASTC_6X6 = 0x93D4, SRGB8_ALPHA8_ASTC_8X8 = 0x93D7,
    TEXTURE_2D = 0x0DE1, TEXTURE_3D = 0x806F, TEXTURE_2D_ARRAY = 0x8C1A, TEXTURE_CUBE_MAP = 0x8513, TEXTURE_CUBE_MAP_POSITIVE_X = 0x8515,
    COLOR_ATTACHMENT0 = 0x8CE0, DEPTH_ATTACHMENT = 0x8D00, DEPTH_STENCIL_ATTACHMENT = 0x821A,
    POINTS = 0, LINES = 1, LINE_STRIP = 3, TRIANGLES = 4, TRIANGLE_STRIP = 5,
    ZERO = 0, ONE = 1, SRC_COLOR = 0x0300, ONE_MINUS_SRC_COLOR = 0x0301, SRC_ALPHA = 0x0302, ONE_MINUS_SRC_ALPHA = 0x0303,
    DST_ALPHA = 0x0304, ONE_MINUS_DST_ALPHA = 0x0305, DST_COLOR = 0x0306, ONE_MINUS_DST_COLOR = 0x0307,
    FUNC_ADD = 0x8006, MIN = 0x8007, MAX = 0x8008, FUNC_SUBTRACT = 0x800A, FUNC_REVERSE_SUBTRACT = 0x800B,
    NEVER = 0x0200, LESS = 0x0201, EQUAL = 0x0202, LEQUAL = 0x0203, GREATER = 0x0204, NOTEQUAL = 0x0205, GEQUAL = 0x0206, ALWAYS = 0x0207,
    NEAREST = 0x2600, LINEAR = 0x2601, NEAREST_MIPMAP_NEAREST = 0x2700, LINEAR_MIPMAP_NEAREST = 0x2701,
    NEAREST_MIPMAP_LINEAR = 0x2702, LINEAR_MIPMAP_LINEAR = 0x2703,
    REPEAT = 0x2901, CLAMP_TO_EDGE = 0x812F, MIRRORED_REPEAT = 0x8370, CLAMP_TO_BORDER = 0x812D,
};

#define PLAIN(i, f, k) {i, f, k, false}
#define BLOCKS(i) {i, 0, 0, false}

/* FX_RHI_R8_UINT has no row: its one use here would be a shading rate
 * picture, which neither API reads. */
static const fx_rhi_gl_format formats[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_R8_UNORM] = PLAIN(R8, RED, UNSIGNED_BYTE),
    [FX_RHI_RG8_UNORM] = PLAIN(RG8, RG, UNSIGNED_BYTE),
    [FX_RHI_RGBA8_UNORM] = PLAIN(RGBA8, RGBA, UNSIGNED_BYTE),
    [FX_RHI_RGBA8_UNORM_SRGB] = PLAIN(SRGB8_ALPHA8, RGBA, UNSIGNED_BYTE),
    [FX_RHI_BGRA8_UNORM] = {RGBA8, RGBA, UNSIGNED_BYTE, true},
    [FX_RHI_BGRA8_UNORM_SRGB] = {SRGB8_ALPHA8, RGBA, UNSIGNED_BYTE, true},
    [FX_RHI_R16_FLOAT] = PLAIN(R16F, RED, HALF_FLOAT),
    [FX_RHI_RG16_FLOAT] = PLAIN(RG16F, RG, HALF_FLOAT),
    [FX_RHI_RGBA16_FLOAT] = PLAIN(RGBA16F, RGBA, HALF_FLOAT),
    [FX_RHI_R32_FLOAT] = PLAIN(R32F, RED, FLOAT),
    [FX_RHI_RG32_FLOAT] = PLAIN(RG32F, RG, FLOAT),
    [FX_RHI_RGBA32_FLOAT] = PLAIN(RGBA32F, RGBA, FLOAT),
    [FX_RHI_RGB10A2_UNORM] = PLAIN(RGB10_A2, RGBA, UNSIGNED_INT_2_10_10_10_REV),
    [FX_RHI_RG11B10_FLOAT] = PLAIN(R11F_G11F_B10F, RGB, UNSIGNED_INT_10F_11F_11F_REV),
    [FX_RHI_DEPTH16_UNORM] = PLAIN(DEPTH_COMPONENT16, DEPTH_COMPONENT, UNSIGNED_SHORT),
    [FX_RHI_DEPTH24_STENCIL8] = PLAIN(DEPTH24_STENCIL8, DEPTH_STENCIL, UNSIGNED_INT_24_8),
    [FX_RHI_DEPTH32_FLOAT] = PLAIN(DEPTH_COMPONENT32F, DEPTH_COMPONENT, FLOAT),
    [FX_RHI_DEPTH32_FLOAT_STENCIL8] = PLAIN(DEPTH32F_STENCIL8, DEPTH_STENCIL, FLOAT_32_UNSIGNED_INT_24_8_REV),
    [FX_RHI_BC1_RGBA_UNORM] = BLOCKS(RGBA_S3TC_DXT1),
    [FX_RHI_BC1_RGBA_UNORM_SRGB] = BLOCKS(SRGB_ALPHA_S3TC_DXT1),
    [FX_RHI_BC3_RGBA_UNORM] = BLOCKS(RGBA_S3TC_DXT5),
    [FX_RHI_BC3_RGBA_UNORM_SRGB] = BLOCKS(SRGB_ALPHA_S3TC_DXT5),
    [FX_RHI_BC4_R_UNORM] = BLOCKS(RED_RGTC1),
    [FX_RHI_BC5_RG_UNORM] = BLOCKS(RG_RGTC2),
    [FX_RHI_BC6H_RGB_UFLOAT] = BLOCKS(RGB_BPTC_UNSIGNED_FLOAT),
    [FX_RHI_BC7_RGBA_UNORM] = BLOCKS(RGBA_BPTC_UNORM),
    [FX_RHI_BC7_RGBA_UNORM_SRGB] = BLOCKS(SRGB_ALPHA_BPTC_UNORM),
    [FX_RHI_ETC2_RGB8_UNORM] = BLOCKS(RGB8_ETC2),
    [FX_RHI_ETC2_RGB8_UNORM_SRGB] = BLOCKS(SRGB8_ETC2),
    [FX_RHI_ETC2_RGBA8_UNORM] = BLOCKS(RGBA8_ETC2_EAC),
    [FX_RHI_ETC2_RGBA8_UNORM_SRGB] = BLOCKS(SRGB8_ALPHA8_ETC2_EAC),
    [FX_RHI_ASTC_4X4_UNORM] = BLOCKS(RGBA_ASTC_4X4),
    [FX_RHI_ASTC_4X4_UNORM_SRGB] = BLOCKS(SRGB8_ALPHA8_ASTC_4X4),
    [FX_RHI_ASTC_6X6_UNORM] = BLOCKS(RGBA_ASTC_6X6),
    [FX_RHI_ASTC_6X6_UNORM_SRGB] = BLOCKS(SRGB8_ALPHA8_ASTC_6X6),
    [FX_RHI_ASTC_8X8_UNORM] = BLOCKS(RGBA_ASTC_8X8),
    [FX_RHI_ASTC_8X8_UNORM_SRGB] = BLOCKS(SRGB8_ALPHA8_ASTC_8X8),
};

const fx_rhi_gl_format *fx_rhi_gl_format_of(fx_rhi_format format) {
    return (unsigned)format < FX_RHI_FORMAT_COUNT && formats[format].internal ? &formats[format] : NULL;
}

uint32_t fx_rhi_gl_texture_target(fx_rhi_dimension dimension) {
    static const uint32_t targets[] = {TEXTURE_2D, TEXTURE_CUBE_MAP, TEXTURE_3D, TEXTURE_2D_ARRAY};
    return targets[dimension];
}

uint32_t fx_rhi_gl_cube_face(uint32_t face) { return TEXTURE_CUBE_MAP_POSITIVE_X + face; }

uint32_t fx_rhi_gl_attachment_point(fx_rhi_format format) {
    const fx_rhi_format_info *f = fx_rhi_format_describe(format);
    return !f->depth ? COLOR_ATTACHMENT0 : f->stencil ? DEPTH_STENCIL_ATTACHMENT : DEPTH_ATTACHMENT;
}

uint32_t fx_rhi_gl_topology(fx_rhi_topology topology) {
    static const uint32_t modes[] = {TRIANGLES, TRIANGLE_STRIP, LINES, LINE_STRIP, POINTS};
    return modes[topology];
}

uint32_t fx_rhi_gl_blend_factor(fx_rhi_blend_factor factor) {
    static const uint32_t factors[] = {ZERO, ONE, SRC_COLOR, ONE_MINUS_SRC_COLOR, SRC_ALPHA, ONE_MINUS_SRC_ALPHA,
                                       DST_COLOR, ONE_MINUS_DST_COLOR, DST_ALPHA, ONE_MINUS_DST_ALPHA};
    return factors[factor];
}

uint32_t fx_rhi_gl_blend_op(fx_rhi_blend_op op) {
    static const uint32_t ops[] = {FUNC_ADD, FUNC_SUBTRACT, FUNC_REVERSE_SUBTRACT, MIN, MAX};
    return ops[op];
}

uint32_t fx_rhi_gl_compare(fx_rhi_compare compare) {
    static const uint32_t funcs[] = {LESS, NEVER, LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL, ALWAYS};
    return funcs[compare];
}

uint32_t fx_rhi_gl_wrap(fx_rhi_wrap wrap) {
    static const uint32_t wraps[] = {CLAMP_TO_EDGE, REPEAT, MIRRORED_REPEAT, CLAMP_TO_BORDER};
    return wraps[wrap];
}

uint32_t fx_rhi_gl_mag_filter(fx_rhi_filter filter) { return filter == FX_RHI_NEAREST ? NEAREST : LINEAR; }

uint32_t fx_rhi_gl_min_filter(fx_rhi_filter filter, fx_rhi_mip_filter mip) {
    static const uint32_t filters[2][3] = {
        {LINEAR, LINEAR_MIPMAP_NEAREST, LINEAR_MIPMAP_LINEAR},
        {NEAREST, NEAREST_MIPMAP_NEAREST, NEAREST_MIPMAP_LINEAR},
    };
    return filters[filter][mip];
}

const float *fx_rhi_gl_border_color(fx_rhi_border_color color) {
    static const float colors[3][4] = {{0, 0, 0, 0}, {0, 0, 0, 1}, {1, 1, 1, 1}};
    return colors[color];
}

void fx_rhi_gl_gather(uint8_t *out, const uint8_t *bytes, size_t row_bytes, size_t rows, size_t images, size_t row_pitch,
                      size_t image_pitch, bool swap_rb) {
    for (size_t image = 0; image < images; image++) {
        for (size_t row = 0; row < rows; row++) {
            uint8_t *to = out + (image * rows + row) * row_bytes;
            memcpy(to, bytes + image * image_pitch + row * row_pitch, row_bytes);
            if (!swap_rb) continue;
            for (size_t texel = 0; texel + 4 <= row_bytes; texel += 4) {
                uint8_t red = to[texel];
                to[texel] = to[texel + 2];
                to[texel + 2] = red;
            }
        }
    }
}

void fx_rhi_gl_flip_rows(uint8_t *pixels, size_t height, size_t row) {
    for (size_t top = 0, bottom = height ? height - 1 : 0; top < bottom; top++, bottom--) {
        uint8_t *a = pixels + top * row, *b = pixels + bottom * row;
        for (size_t i = 0; i < row; i++) {
            uint8_t t = a[i];
            a[i] = b[i];
            b[i] = t;
        }
    }
}

uint8_t fx_rhi_gl_unorm(float value) {
    if (!(value > 0)) return 0;
    if (value >= 1) return 255;
    return (uint8_t)(value * 255 + 0.5f);
}

void fx_rhi_gl_grey_from_red(uint8_t *pixels, size_t texels) {
    for (size_t i = 0; i < texels; i++) pixels[i * 4 + 1] = pixels[i * 4 + 2] = pixels[i * 4];
}

/* ---- Which images were drawn -------------------------------------------- */

static uint32_t slices_at(const fx_rhi_gl_images *images, uint32_t mip) {
    return images->dimension == FX_RHI_D3 ? fx_rhi_mip_extent(images->depth_or_layers, mip) : images->depth_or_layers;
}

bool fx_rhi_gl_images_init(fx_rhi_gl_images *images, fx_rhi_dimension dimension, uint32_t depth_or_layers, uint32_t mip_levels) {
    images->dimension = dimension;
    images->depth_or_layers = depth_or_layers;
    images->mip_levels = mip_levels;
    images->count = 0;
    for (uint32_t mip = 0; mip < mip_levels; mip++) images->count += slices_at(images, mip);
    images->drawn = calloc((images->count + 7) / 8, 1);
    return images->drawn != NULL;
}

void fx_rhi_gl_images_free(fx_rhi_gl_images *images) {
    free(images->drawn);
    images->drawn = NULL;
}

/* Where an image's bit is, or UINT32_MAX for what is not an image of it. */
static uint32_t image_index(const fx_rhi_gl_images *images, uint32_t mip, uint32_t layer) {
    if (mip >= images->mip_levels || layer >= slices_at(images, mip)) return UINT32_MAX;
    uint32_t at = layer;
    for (uint32_t below = 0; below < mip; below++) at += slices_at(images, below);
    return at < images->count ? at : UINT32_MAX;
}

static void set_bit(fx_rhi_gl_images *images, uint32_t at, bool value) {
    if (at == UINT32_MAX) return;
    if (value) images->drawn[at / 8] |= (uint8_t)(1u << at % 8);
    else images->drawn[at / 8] &= (uint8_t)~(1u << at % 8);
}

void fx_rhi_gl_mark_drawn(fx_rhi_gl_images *images, uint32_t mip, uint32_t layer) { set_bit(images, image_index(images, mip, layer), true); }

bool fx_rhi_gl_is_drawn(const fx_rhi_gl_images *images, uint32_t mip, uint32_t layer) {
    uint32_t at = image_index(images, mip, layer);
    return at == UINT32_MAX || images->drawn[at / 8] >> at % 8 & 1;
}

void fx_rhi_gl_mark_written(fx_rhi_gl_images *images, const fx_rhi_texture_region *region) {
    for (uint32_t i = 0; i < region->depth; i++) set_bit(images, image_index(images, region->mip, region->z + i), false);
}

void fx_rhi_gl_inherit_drawn(fx_rhi_gl_images *images) {
    for (uint32_t mip = 1; mip < images->mip_levels; mip++) {
        for (uint32_t layer = 0; layer < slices_at(images, mip); layer++) {
            uint32_t source = layer;
            if (images->dimension == FX_RHI_D3) {
                source = mip < 32 ? layer << mip : UINT32_MAX;
                if (source > slices_at(images, 0) - 1) source = slices_at(images, 0) - 1;
            }
            set_bit(images, image_index(images, mip, layer), fx_rhi_gl_is_drawn(images, 0, source));
        }
    }
}
