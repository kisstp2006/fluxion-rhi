/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include "fluxion_rhi_readback.h"

#include <string.h>

fx_rhi_decode fx_rhi_decode_of(fx_rhi_format format) {
    switch (format) {
    case FX_RHI_R8_UNORM: case FX_RHI_RG8_UNORM: case FX_RHI_RGBA8_UNORM: case FX_RHI_RGBA8_UNORM_SRGB:
    case FX_RHI_R8_UINT: return FX_RHI_DECODE_UNORM8; /* the byte as it is */
    case FX_RHI_BGRA8_UNORM: case FX_RHI_BGRA8_UNORM_SRGB: return FX_RHI_DECODE_BGRA8;
    case FX_RHI_R16_FLOAT: case FX_RHI_RG16_FLOAT: case FX_RHI_RGBA16_FLOAT: return FX_RHI_DECODE_FLOAT16;
    case FX_RHI_R32_FLOAT: case FX_RHI_RG32_FLOAT: case FX_RHI_RGBA32_FLOAT: return FX_RHI_DECODE_FLOAT32;
    case FX_RHI_RGB10A2_UNORM: return FX_RHI_DECODE_RGB10A2;
    case FX_RHI_RG11B10_FLOAT: return FX_RHI_DECODE_RG11B10;
    default: return FX_RHI_DECODE_NONE;
    }
}

/* NaN fails both tests and is zero. */
static uint8_t unorm_of(float v) { return v > 0 ? (v < 1 ? (uint8_t)(v * 255 + 0.5f) : 255) : 0; }

/* An unsigned float of five exponent bits (bias 15) and mantissa_bits: half's
 * magnitude, and R11G11B10's channels. */
static float small_float(uint32_t bits, uint32_t mantissa_bits) {
    uint32_t exponent = bits >> mantissa_bits, mantissa = bits & ((1u << mantissa_bits) - 1);
    if (exponent == 0) return (float)mantissa / (float)(1u << mantissa_bits) / 16384.0f;
    uint32_t f = exponent == 31 ? (0xFFu << 23) | (mantissa ? 1u << 22 : 0) : (exponent + 112) << 23 | mantissa << (23 - mantissa_bits);
    float out;
    memcpy(&out, &f, 4);
    return out;
}

static uint8_t unorm_of_half(uint16_t h) { return h & 0x8000 ? 0 : unorm_of(small_float(h, 10)); }

static uint32_t load32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

/* The stored values of one texel, in order, as eight bits each. */
static void decode(fx_rhi_decode kind, const uint8_t *t, uint32_t channels, uint8_t v[4]) {
    switch (kind) {
    case FX_RHI_DECODE_UNORM8: for (uint32_t c = 0; c < channels; c++) v[c] = t[c]; break;
    case FX_RHI_DECODE_BGRA8: v[0] = t[2], v[1] = t[1], v[2] = t[0], v[3] = t[3]; break;
    case FX_RHI_DECODE_FLOAT16:
        for (uint32_t c = 0; c < channels; c++) {
            uint16_t h;
            memcpy(&h, t + c * 2, 2);
            v[c] = unorm_of_half(h);
        }
        break;
    case FX_RHI_DECODE_FLOAT32:
        for (uint32_t c = 0; c < channels; c++) {
            float f;
            memcpy(&f, t + c * 4, 4);
            v[c] = unorm_of(f);
        }
        break;
    case FX_RHI_DECODE_RGB10A2: {
        uint32_t p = load32(t);
        for (uint32_t c = 0; c < 3; c++) v[c] = (uint8_t)((((p >> (c * 10)) & 1023) * 255 + 511) / 1023);
        v[3] = (uint8_t)(((p >> 30) * 255 + 1) / 3);
        break;
    }
    case FX_RHI_DECODE_RG11B10: {
        uint32_t p = load32(t);
        v[0] = unorm_of(small_float(p & 2047, 6));
        v[1] = unorm_of(small_float((p >> 11) & 2047, 6));
        v[2] = unorm_of(small_float(p >> 22, 5));
        break;
    }
    case FX_RHI_DECODE_NONE: break;
    }
}

void fx_rhi_readback_convert(fx_rhi_format format, const void *data, size_t row_pitch, uint32_t width, uint32_t height, uint8_t *out) {
    const fx_rhi_format_info *info = fx_rhi_format_describe(format);
    fx_rhi_decode kind = fx_rhi_decode_of(format);
    uint32_t texel = info->block_bytes, channels = info->channels;
    size_t out_row = (size_t)width * 4;
    for (uint32_t y = 0; y < height; y++) {
        const uint8_t *src = (const uint8_t *)data + y * row_pitch;
        uint8_t *dst = out + y * out_row;
        /* RGBA8 as it is: a row is a copy. */
        if (kind == FX_RHI_DECODE_UNORM8 && channels == 4) {
            memcpy(dst, src, out_row);
            continue;
        }
        for (uint32_t x = 0; x < width; x++, src += texel, dst += 4) {
            uint8_t v[4] = {0, 0, 0, 255};
            decode(kind, src, channels, v);
            switch (channels) {
            case 1: dst[0] = dst[1] = dst[2] = v[0], dst[3] = 255; break;
            case 2: dst[0] = v[0], dst[1] = v[1], dst[2] = 0, dst[3] = 255; break;
            case 3: dst[0] = v[0], dst[1] = v[1], dst[2] = v[2], dst[3] = 255; break;
            default: memcpy(dst, v, 4); break;
            }
        }
    }
}
