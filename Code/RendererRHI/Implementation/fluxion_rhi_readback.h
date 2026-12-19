/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A texture's texels as RGBA8, top row first: what read_texture hands back on
 * every backend that reads a texture through a copy (Direct3D 11 and 12,
 * Vulkan). One kernel per way a texel is packed; how many channels a format
 * has is fx_rhi_format_describe's to say. One channel is grey, two are red
 * and green, and a format without alpha is opaque. */
#ifndef FLUXION_RHI_READBACK_H
#define FLUXION_RHI_READBACK_H

#include "fluxion_rhi_backend.h"

typedef enum fx_rhi_decode {
    FX_RHI_DECODE_NONE = 0, /* depth and compressed: never read as colour */
    FX_RHI_DECODE_UNORM8,
    FX_RHI_DECODE_BGRA8,
    FX_RHI_DECODE_FLOAT16,
    FX_RHI_DECODE_FLOAT32,
    FX_RHI_DECODE_RGB10A2,
    FX_RHI_DECODE_RG11B10,
} fx_rhi_decode;

fx_rhi_decode fx_rhi_decode_of(fx_rhi_format format);

/* height rows of width texels, row_pitch bytes apart from data, into out as
 * width * 4 bytes a row. Floats are clamped to zero and one. */
void fx_rhi_readback_convert(fx_rhi_format format, const void *data, size_t row_pitch, uint32_t width, uint32_t height, uint8_t *out);

#endif
