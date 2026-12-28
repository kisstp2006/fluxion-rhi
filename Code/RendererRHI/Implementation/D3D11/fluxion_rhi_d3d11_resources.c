/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers, textures (their views, uploads and readback) and samplers. */
#include "fluxion_rhi_d3d11.h"

#include <stdio.h>

/* ---- Buffers ------------------------------------------------------------ */

static const UINT bind_of_kind[] = {D3D11_BIND_VERTEX_BUFFER, D3D11_BIND_INDEX_BUFFER, D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_UNORDERED_ACCESS};

/* A raw view counts in words: part of a buffer from offset, size bytes. */
static HRESULT make_raw_view(d3d11_device *d, ID3D11Buffer *buffer, uint32_t offset, uint32_t size, ID3D11UnorderedAccessView **out) {
    D3D11_UNORDERED_ACCESS_VIEW_DESC v = {
        .Format = DXGI_FORMAT_R32_TYPELESS,
        .ViewDimension = D3D11_UAV_DIMENSION_BUFFER,
        .Buffer = {offset / 4, size / 4, D3D11_BUFFER_UAV_FLAG_RAW},
    };
    return ID3D11Device_CreateUnorderedAccessView(d->device, (ID3D11Resource *)buffer, &v, out);
}

static void destroy_buffer(d3d11_buffer *b) {
    for (uint32_t i = 0; i < b->range_count; i++) D3D11_RELEASE(b->ranges[i].view);
    free(b->ranges);
    D3D11_RELEASE(b->uav);
    D3D11_RELEASE(b->buffer);
    free(b->shadow);
    free(b);
}

fx_rhi_result fx_rhi__d3d11_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    d3d11_device *d = impl;
    d3d11_buffer *b = calloc(1, sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    bool dynamic = desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER;
    bool storage = desc->kind == FX_RHI_STORAGE_BUFFER || (desc->usage & FX_RHI_BUFFER_STORAGE);
    /* Whole 256-byte blocks: a part bound from an offset counts its registers
     * in sixteens, and the last one needs room to be counted. A raw view is
     * whole words; the runtime takes no indirect buffer shorter than a draw's
     * arguments, though a count is one word. */
    enum { SHORTEST_INDIRECT = 16 };
    size_t size = desc->kind == FX_RHI_UNIFORM_BUFFER ? (desc->size + 255) & ~(size_t)255 : storage ? (desc->size + 3) & ~(size_t)3 : desc->size;
    if ((desc->usage & FX_RHI_BUFFER_INDIRECT) && size < SHORTEST_INDIRECT) size = SHORTEST_INDIRECT;
    const void *initial = desc->data && desc->data_size ? desc->data : NULL;
    uint8_t *padded = NULL;
    /* The shadow is all of a dynamic buffer, so its first upload is whole; a
     * short first copy of any other is padded to the size. */
    if (dynamic || (initial && desc->data_size < size)) {
        uint8_t *copy = calloc(1, size);
        if (!copy) return free(b), FX_RHI_OUT_OF_MEMORY;
        if (initial) memcpy(copy, initial, desc->data_size);
        if (dynamic) b->shadow = copy;
        else padded = copy;
        initial = copy;
    }
    /* DEFAULT and not IMMUTABLE for data given at the start: such a buffer
     * may still be updated. */
    D3D11_BUFFER_DESC bd = {
        .ByteWidth = (UINT)size,
        .Usage = dynamic ? D3D11_USAGE_DYNAMIC : D3D11_USAGE_DEFAULT,
        .BindFlags = bind_of_kind[desc->kind] | (storage ? D3D11_BIND_UNORDERED_ACCESS : 0),
        .CPUAccessFlags = dynamic ? D3D11_CPU_ACCESS_WRITE : 0,
        .MiscFlags = (storage ? D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS : 0) |
                     (desc->usage & FX_RHI_BUFFER_INDIRECT ? D3D11_RESOURCE_MISC_DRAWINDIRECT_ARGS : 0),
    };
    D3D11_SUBRESOURCE_DATA data = {initial, 0, 0};
    HRESULT hr = ID3D11Device_CreateBuffer(d->device, &bd, initial ? &data : NULL, &b->buffer);
    free(padded);
    b->size = size;
    if (SUCCEEDED(hr) && storage) hr = make_raw_view(d, b->buffer, 0, (uint32_t)size, &b->uav);
    if (FAILED(hr)) {
        destroy_buffer(b);
        return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    }
    *native = b;
    return FX_RHI_OK;
}

void fx_rhi__d3d11_destroy_buffer(void *impl, void *native) {
    (void)impl;
    destroy_buffer(native);
}

/* Part of a storage buffer, its view made the first time and kept; size zero
 * is the rest of it. */
fx_rhi_result fx_rhi__d3d11_range_view(d3d11_device *d, d3d11_buffer *b, uint32_t offset, uint32_t size, ID3D11UnorderedAccessView **out) {
    if (!size) size = (uint32_t)b->size - offset;
    if (!offset && size == b->size) return *out = b->uav, FX_RHI_OK;
    for (uint32_t i = 0; i < b->range_count; i++)
        if (b->ranges[i].offset == offset && b->ranges[i].size == size) return *out = b->ranges[i].view, FX_RHI_OK;
    if (b->range_count == b->range_capacity) {
        uint32_t capacity = b->range_capacity ? b->range_capacity * 2 : 2;
        d3d11_range *grown = realloc(b->ranges, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        b->ranges = grown, b->range_capacity = capacity;
    }
    ID3D11UnorderedAccessView *view;
    if (FAILED(make_raw_view(d, b->buffer, offset, size, &view))) return FX_RHI_FAILED;
    b->ranges[b->range_count++] = (d3d11_range){offset, size, view};
    *out = view;
    return FX_RHI_OK;
}

/* A staging copy mapped where the card makes it within SOON_US, awake: a
 * small one is made sooner than a thread that slept is awake again. */
static bool map_soon(d3d11_device *d, ID3D11Resource *staging, D3D11_MAPPED_SUBRESOURCE *mapped) {
    enum { SOON_US = 300, US_A_SECOND = 1000000 };
    LARGE_INTEGER a_second, start, now;
    QueryPerformanceFrequency(&a_second), QueryPerformanceCounter(&start);
    ID3D11DeviceContext_Flush(d->context);
    do {
        HRESULT hr = ID3D11DeviceContext_Map(d->context, staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, mapped);
        if (hr != DXGI_ERROR_WAS_STILL_DRAWING) return SUCCEEDED(hr);
        QueryPerformanceCounter(&now);
    } while ((now.QuadPart - start.QuadPart) * US_A_SECOND < a_second.QuadPart * SOON_US);
    return false;
}

/* And however long it takes. Asleep, but looking up now and then: Map waits
 * inside the driver, where nobody is told anything. A card that does not
 * answer is told of and waited for all the same: Direct3D 11 does not say how
 * far it is, so a slow one looks alike. */
static fx_rhi_result map_made(d3d11_device *d, ID3D11Resource *staging, D3D11_MAPPED_SUBRESOURCE *mapped) {
    if (map_soon(d, staging, mapped)) return FX_RHI_OK;
    fx_rhi__stall stall = {0};
    if (d->dxgi_device && SUCCEEDED(IDXGIDevice2_EnqueueSetEvent(d->dxgi_device, d->waiting)))
        while (WaitForSingleObject(d->waiting, d->patience.step_ms) == WAIT_TIMEOUT && SUCCEEDED(ID3D11Device_GetDeviceRemovedReason(d->device)))
            if (fx_rhi__stalled(&d->patience, &stall, 0) == FX_RHI__TELL) {
                char still[sizeof d->fault];
                snprintf(still, sizeof still, FX_RHI__STILL, stall.still_ms / 1000);
                fx_rhi__tell(&d->teller, still);
            }
    if (SUCCEEDED(ID3D11DeviceContext_Map(d->context, staging, 0, D3D11_MAP_READ, 0, mapped))) return FX_RHI_OK;
    return FAILED(ID3D11Device_GetDeviceRemovedReason(d->device)) ? FX_RHI_DEVICE_LOST : FX_RHI_FAILED;
}

/* A dynamic buffer's own copy is what it holds; any other is copied into one
 * the CPU can map, which waits for the GPU to be done with it. */
fx_rhi_result fx_rhi__d3d11_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size) {
    d3d11_device *d = impl;
    d3d11_buffer *b = native;
    if (b->shadow) {
        memcpy(out, b->shadow + offset, size);
        return FX_RHI_OK;
    }
    D3D11_BUFFER_DESC bd = {.ByteWidth = (UINT)size, .Usage = D3D11_USAGE_STAGING, .CPUAccessFlags = D3D11_CPU_ACCESS_READ};
    ID3D11Buffer *staging;
    if (FAILED(ID3D11Device_CreateBuffer(d->device, &bd, NULL, &staging))) return FX_RHI_OUT_OF_MEMORY;
    ID3D11DeviceContext *ctx = d->context;
    D3D11_BOX box = {(UINT)offset, 0, 0, (UINT)(offset + size), 1, 1};
    ID3D11DeviceContext_CopySubresourceRegion(ctx, (ID3D11Resource *)staging, 0, 0, 0, 0, (ID3D11Resource *)b->buffer, 0, &box);
    D3D11_MAPPED_SUBRESOURCE mapped;
    fx_rhi_result result = map_made(d, (ID3D11Resource *)staging, &mapped);
    if (!result) {
        memcpy(out, mapped.pData, size);
        ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)staging, 0);
    }
    D3D11_RELEASE(staging);
    return result;
}

/* A readback's staging buffer, and the event that says its copy is made. */
typedef struct d3d11_later {
    ID3D11Buffer *staging;
    ID3D11Query *done;
} d3d11_later;

static void forget_later(d3d11_later *later) {
    D3D11_RELEASE(later->staging);
    D3D11_RELEASE(later->done);
    free(later);
}

/* A buffer shaders write copied into a staging buffer of its own, an event behind the copy: mapped only once the event
 * is reached, so nothing waits. */
fx_rhi_result fx_rhi__d3d11_read_later(void *impl, void *native, size_t offset, size_t size, void **out) {
    d3d11_device *d = impl;
    d3d11_buffer *b = native;
    d3d11_later *later = calloc(1, sizeof *later);
    if (!later) return FX_RHI_OUT_OF_MEMORY;
    D3D11_BUFFER_DESC bd = {.ByteWidth = (UINT)size, .Usage = D3D11_USAGE_STAGING, .CPUAccessFlags = D3D11_CPU_ACCESS_READ};
    D3D11_QUERY_DESC event = {D3D11_QUERY_EVENT, 0};
    if (FAILED(ID3D11Device_CreateBuffer(d->device, &bd, NULL, &later->staging)) || FAILED(ID3D11Device_CreateQuery(d->device, &event, &later->done))) {
        forget_later(later);
        return FX_RHI_OUT_OF_MEMORY;
    }
    D3D11_BOX box = {(UINT)offset, 0, 0, (UINT)(offset + size), 1, 1};
    ID3D11DeviceContext_CopySubresourceRegion(d->context, (ID3D11Resource *)later->staging, 0, 0, 0, 0, (ID3D11Resource *)b->buffer, 0, &box);
    ID3D11DeviceContext_End(d->context, (ID3D11Asynchronous *)later->done);
    *out = later;
    return FX_RHI_OK;
}

bool fx_rhi__d3d11_take_later(void *impl, void *pending, void *out, size_t size) {
    d3d11_device *d = impl;
    d3d11_later *later = pending;
    if (ID3D11DeviceContext_GetData(d->context, (ID3D11Asynchronous *)later->done, NULL, 0, 0) != S_OK) return false;
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (FAILED(ID3D11DeviceContext_Map(d->context, (ID3D11Resource *)later->staging, 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped))) return false;
    memcpy(out, mapped.pData, size);
    ID3D11DeviceContext_Unmap(d->context, (ID3D11Resource *)later->staging, 0);
    forget_later(later);
    return true;
}

void fx_rhi__d3d11_drop_later(void *impl, void *pending) {
    (void)impl;
    forget_later(pending);
}

fx_rhi_result fx_rhi__d3d11_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    d3d11_device *d = impl;
    d3d11_buffer *b = native;
    ID3D11Resource *resource = (ID3D11Resource *)b->buffer;
    if (!b->shadow) {
        D3D11_BOX box = {(UINT)offset, 0, 0, (UINT)(offset + size), 1, 1};
        ID3D11DeviceContext_UpdateSubresource(d->context, resource, 0, &box, bytes, 0, 0);
        return FX_RHI_OK;
    }
    memcpy(b->shadow + offset, bytes, size);
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (FAILED(ID3D11DeviceContext_Map(d->context, resource, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return FX_RHI_FAILED;
    memcpy(mapped.pData, b->shadow, b->size);
    ID3D11DeviceContext_Unmap(d->context, resource, 0);
    return FX_RHI_OK;
}

/* ---- Textures ----------------------------------------------------------- */

/* D3D11CalcSubresource: a volume is one array element whatever its depth. */
static UINT subresource(const d3d11_texture *t, uint32_t mip, uint32_t layer) {
    return mip + (t->dimension == FX_RHI_D3 ? 0 : layer * t->mip_levels);
}

/* A box is in texels, a compressed one in whole blocks: the end is rounded up,
 * because the last block of a level that is not a multiple of one hangs over
 * its edge and is written whole. A whole subresource is a NULL box. */
static void write_region(d3d11_device *d, d3d11_texture *t, const fx_rhi_texture_region *r, const void *bytes, size_t row_pitch, size_t slice_pitch) {
    const fx_rhi_format_info *info = fx_rhi_format_describe(t->format);
    uint32_t level_w = fx_rhi_mip_extent(t->width, r->mip), level_h = fx_rhi_mip_extent(t->height, r->mip);
    uint32_t right = fx_rhi_d3d_round_up(r->x + r->width, info->block_width);
    uint32_t bottom = fx_rhi_d3d_round_up(r->y + r->height, info->block_height);
    bool whole_level = r->x == 0 && r->y == 0 && right >= level_w && bottom >= level_h;
    ID3D11DeviceContext *ctx = d->context;
    if (t->dimension == FX_RHI_D3) {
        D3D11_BOX box = {r->x, r->y, r->z, right, bottom, r->z + r->depth};
        bool whole = whole_level && r->z == 0 && r->depth == fx_rhi_mip_extent(t->depth_or_layers, r->mip);
        ID3D11DeviceContext_UpdateSubresource(ctx, t->resource, subresource(t, r->mip, 0), whole ? NULL : &box, bytes, (UINT)row_pitch, (UINT)slice_pitch);
        return;
    }
    /* Layers and faces are subresources of their own, one call each. */
    D3D11_BOX box = {r->x, r->y, 0, right, bottom, 1};
    for (uint32_t i = 0; i < r->depth; i++)
        ID3D11DeviceContext_UpdateSubresource(ctx, t->resource, subresource(t, r->mip, r->z + i), whole_level ? NULL : &box,
                                              (const uint8_t *)bytes + i * slice_pitch, (UINT)row_pitch, 0);
}

fx_rhi_result fx_rhi__d3d11_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch) {
    (void)entry;
    write_region(impl, native, region, bytes, row_pitch, slice_pitch);
    return FX_RHI_OK;
}

static void destroy(d3d11_texture *t) {
    D3D11_RELEASE(t->srv);
    for (uint32_t i = 0; i < t->target_count; i++) D3D11_RELEASE(t->targets[i].view);
    free(t->targets);
    for (uint32_t i = 0; i < t->storage_count; i++) D3D11_RELEASE(t->storage[i].view);
    free(t->storage);
    D3D11_RELEASE(t->resource);
    free(t);
}

void fx_rhi__d3d11_destroy_texture(void *impl, void *native) {
    (void)impl;
    destroy(native);
}

/* The whole texture as a shader sees it, in the shape its dimension is. */
static HRESULT make_srv(d3d11_device *d, d3d11_texture *t) {
    D3D11_SHADER_RESOURCE_VIEW_DESC v = {.Format = t->native->srv};
    switch (t->dimension) {
    case FX_RHI_D2: v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2D, v.Texture2D.MipLevels = t->mip_levels; break;
    case FX_RHI_CUBE: v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURECUBE, v.TextureCube.MipLevels = t->mip_levels; break;
    case FX_RHI_D3: v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE3D, v.Texture3D.MipLevels = t->mip_levels; break;
    case FX_RHI_D2_ARRAY:
        v.ViewDimension = D3D11_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipLevels = t->mip_levels, v.Texture2DArray.ArraySize = t->depth_or_layers;
        break;
    }
    return ID3D11Device_CreateShaderResourceView(d->device, t->resource, &v, &t->srv);
}

fx_rhi_result fx_rhi__d3d11_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    d3d11_device *d = impl;
    /* The core asked the caps of the format; the shape is said here. Level
     * zero of a compressed texture is whole blocks on Direct3D 11. */
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(desc->format);
    if (!n || !fx_rhi__d3d11_dimension_ok(&d->probes[desc->format], desc->dimension)) return FX_RHI_UNSUPPORTED;
    const fx_rhi_format_info *info = fx_rhi_format_describe(desc->format);
    if (desc->width % info->block_width || desc->height % info->block_height) return FX_RHI_UNSUPPORTED;

    bool depth = info->depth, multisampled = desc->samples > 1;
    /* Levels the hardware can fill are made so it can, whatever the texture
     * is for: generate_mips is a command, and this is what it needs. */
    bool autogen = desc->mip_levels > 1 && (d->caps.formats[desc->format].flags & FX_RHI_FORMAT_GENERATE_MIPS);
    UINT bind = (!multisampled && ((desc->usage & FX_RHI_USAGE_SAMPLED) || autogen) ? D3D11_BIND_SHADER_RESOURCE : 0) |
                (!depth && ((desc->usage & FX_RHI_USAGE_RENDER_TARGET) || autogen) ? D3D11_BIND_RENDER_TARGET : 0) |
                (depth && (desc->usage & FX_RHI_USAGE_RENDER_TARGET) ? D3D11_BIND_DEPTH_STENCIL : 0) |
                (desc->usage & FX_RHI_USAGE_STORAGE ? D3D11_BIND_UNORDERED_ACCESS : 0);
    UINT misc = (autogen ? D3D11_RESOURCE_MISC_GENERATE_MIPS : 0) | (desc->dimension == FX_RHI_CUBE ? D3D11_RESOURCE_MISC_TEXTURECUBE : 0);

    d3d11_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (d3d11_texture){
        .dimension = desc->dimension, .width = desc->width, .height = desc->height, .depth_or_layers = desc->depth_or_layers,
        .mip_levels = desc->mip_levels, .samples = desc->samples, .format = desc->format, .native = n,
    };
    HRESULT hr;
    if (desc->dimension == FX_RHI_D3) {
        D3D11_TEXTURE3D_DESC td = {desc->width, desc->height, desc->depth_or_layers, desc->mip_levels, n->resource, D3D11_USAGE_DEFAULT, bind, 0, misc};
        hr = ID3D11Device_CreateTexture3D(d->device, &td, NULL, (ID3D11Texture3D **)&t->resource);
    } else {
        D3D11_TEXTURE2D_DESC td = {desc->width, desc->height, desc->mip_levels, desc->depth_or_layers, n->resource, {desc->samples, 0},
                                   D3D11_USAGE_DEFAULT, bind, 0, misc};
        hr = ID3D11Device_CreateTexture2D(d->device, &td, NULL, (ID3D11Texture2D **)&t->resource);
    }
    if (SUCCEEDED(hr) && (bind & D3D11_BIND_SHADER_RESOURCE)) hr = make_srv(d, t);
    if (FAILED(hr)) {
        destroy(t);
        return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    }
    /* Level zero of everything, layer after layer: made empty and filled, the
     * one path for all, which a texture that will have a chain made wants. */
    if (desc->data) {
        fx_rhi_texture_region whole = {0, 0, 0, 0, desc->width, desc->height, desc->depth_or_layers};
        write_region(d, t, &whole, desc->data, desc->row_pitch, desc->row_pitch * fx_rhi_format_row_count(desc->format, desc->height));
    }
    *native = t;
    return FX_RHI_OK;
}

/* An image made outside the device, once it is found the shape described:
 * the texture takes a reference of its own, which destroying it drops, and
 * makes its views as a texture of its own would. */
fx_rhi_result fx_rhi__d3d11_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native) {
    d3d11_device *d = impl;
    const fx_rhi_texture_desc *shape = &desc->texture;
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(shape->format);
    if (!n) return FX_RHI_UNSUPPORTED;
    ID3D11Resource *resource = (ID3D11Resource *)desc->image;
    D3D11_RESOURCE_DIMENSION kind;
    ID3D11Resource_GetType(resource, &kind);
    if (kind != D3D11_RESOURCE_DIMENSION_TEXTURE2D) return FX_RHI_INVALID_ARGUMENT;
    D3D11_TEXTURE2D_DESC td;
    ID3D11Texture2D_GetDesc((ID3D11Texture2D *)resource, &td);
    if (td.Width != shape->width || td.Height != shape->height || td.ArraySize != shape->depth_or_layers || td.SampleDesc.Count != shape->samples ||
        td.MipLevels != 1)
        return FX_RHI_INVALID_ARGUMENT;

    d3d11_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (d3d11_texture){
        .resource = resource, .dimension = shape->dimension, .width = shape->width, .height = shape->height,
        .depth_or_layers = shape->depth_or_layers, .mip_levels = 1, .samples = shape->samples, .format = shape->format, .native = n,
    };
    ID3D11Resource_AddRef(resource);
    HRESULT hr = (shape->usage & FX_RHI_USAGE_SAMPLED) && shape->samples == 1 ? make_srv(d, t) : S_OK;
    if (FAILED(hr)) {
        destroy(t);
        return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    }
    *native = t;
    return FX_RHI_OK;
}

/* A view of one level of one layer, face or slice for a pass to draw into,
 * made the first time a pass names it and kept. */
fx_rhi_result fx_rhi__d3d11_target_view(d3d11_device *d, d3d11_texture *t, uint32_t mip, uint32_t layer, ID3D11View **out) {
    for (uint32_t i = 0; i < t->target_count; i++)
        if (t->targets[i].mip == mip && t->targets[i].layer == layer) return *out = t->targets[i].view, FX_RHI_OK;
    if (t->target_count == t->target_capacity) {
        uint32_t capacity = t->target_capacity ? t->target_capacity * 2 : 2;
        d3d11_target *grown = realloc(t->targets, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        t->targets = grown, t->target_capacity = capacity;
    }
    HRESULT hr;
    ID3D11View *view = NULL;
    bool ms = t->samples > 1;
    if (fx_rhi_format_describe(t->format)->depth) {
        D3D11_DEPTH_STENCIL_VIEW_DESC v = {.Format = t->native->target};
        if (ms) v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DMS;
        else if (t->dimension == FX_RHI_D2) v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2D, v.Texture2D.MipSlice = mip;
        else v.ViewDimension = D3D11_DSV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D11_TEX2D_ARRAY_DSV){mip, layer, 1};
        hr = ID3D11Device_CreateDepthStencilView(d->device, t->resource, &v, (ID3D11DepthStencilView **)&view);
    } else {
        D3D11_RENDER_TARGET_VIEW_DESC v = {.Format = t->native->target};
        if (ms) v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DMS;
        else if (t->dimension == FX_RHI_D2) v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2D, v.Texture2D.MipSlice = mip;
        else if (t->dimension == FX_RHI_D3) v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE3D, v.Texture3D = (D3D11_TEX3D_RTV){mip, layer, 1};
        else v.ViewDimension = D3D11_RTV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D11_TEX2D_ARRAY_RTV){mip, layer, 1};
        hr = ID3D11Device_CreateRenderTargetView(d->device, t->resource, &v, (ID3D11RenderTargetView **)&view);
    }
    if (FAILED(hr)) return FX_RHI_FAILED;
    t->targets[t->target_count++] = (d3d11_target){mip, layer, view};
    *out = view;
    return FX_RHI_OK;
}

/* A level for a dispatch to write, all its layers, faces or slices, made the
 * first time it is bound and kept. */
fx_rhi_result fx_rhi__d3d11_storage_view(d3d11_device *d, d3d11_texture *t, uint32_t mip, ID3D11UnorderedAccessView **out) {
    for (uint32_t i = 0; i < t->storage_count; i++)
        if (t->storage[i].mip == mip) return *out = (ID3D11UnorderedAccessView *)t->storage[i].view, FX_RHI_OK;
    if (t->storage_count == t->storage_capacity) {
        uint32_t capacity = t->storage_capacity ? t->storage_capacity * 2 : 2;
        d3d11_target *grown = realloc(t->storage, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        t->storage = grown, t->storage_capacity = capacity;
    }
    D3D11_UNORDERED_ACCESS_VIEW_DESC v = {.Format = t->native->srv};
    if (t->dimension == FX_RHI_D2) v.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2D, v.Texture2D.MipSlice = mip;
    else if (t->dimension == FX_RHI_D3) v.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE3D, v.Texture3D = (D3D11_TEX3D_UAV){mip, 0, fx_rhi_mip_extent(t->depth_or_layers, mip)};
    else v.ViewDimension = D3D11_UAV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D11_TEX2D_ARRAY_UAV){mip, 0, t->depth_or_layers};
    ID3D11UnorderedAccessView *view;
    if (FAILED(ID3D11Device_CreateUnorderedAccessView(d->device, t->resource, &v, &view))) return FX_RHI_FAILED;
    t->storage[t->storage_count++] = (d3d11_target){mip, 0, (ID3D11View *)view};
    *out = view;
    return FX_RHI_OK;
}

/* The pipeline cannot read a staging resource and the CPU cannot read any
 * other: a copy of the one image into one the size of it (a volume one slice
 * deep, as a copy cannot change what kind a resource is), mapped. */
fx_rhi_result fx_rhi__d3d11_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)entry;
    d3d11_device *d = impl;
    d3d11_texture *t = native;
    if (fx_rhi_decode_of(t->format) == FX_RHI_DECODE_NONE) return FX_RHI_UNSUPPORTED;
    uint32_t w = fx_rhi_mip_extent(t->width, sub.mip), h = fx_rhi_mip_extent(t->height, sub.mip);
    ID3D11Resource *staging = NULL;
    HRESULT hr;
    if (t->dimension == FX_RHI_D3) {
        D3D11_TEXTURE3D_DESC td = {w, h, 1, 1, t->native->resource, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
        hr = ID3D11Device_CreateTexture3D(d->device, &td, NULL, (ID3D11Texture3D **)&staging);
    } else {
        D3D11_TEXTURE2D_DESC td = {w, h, 1, 1, t->native->resource, {1, 0}, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ, 0};
        hr = ID3D11Device_CreateTexture2D(d->device, &td, NULL, (ID3D11Texture2D **)&staging);
    }
    if (FAILED(hr)) return FX_RHI_FAILED;
    ID3D11DeviceContext *ctx = d->context;
    if (t->dimension == FX_RHI_D3) {
        D3D11_BOX slice = {0, 0, sub.layer, w, h, sub.layer + 1};
        ID3D11DeviceContext_CopySubresourceRegion(ctx, staging, 0, 0, 0, 0, t->resource, subresource(t, sub.mip, 0), &slice);
    } else {
        ID3D11DeviceContext_CopySubresourceRegion(ctx, staging, 0, 0, 0, 0, t->resource, subresource(t, sub.mip, sub.layer), NULL);
    }
    D3D11_MAPPED_SUBRESOURCE mapped;
    fx_rhi_result result = map_made(d, staging, &mapped);
    if (!result) {
        fx_rhi_readback_convert(t->format, mapped.pData, mapped.RowPitch, w, h, out);
        ID3D11DeviceContext_Unmap(ctx, staging, 0);
    }
    D3D11_RELEASE(staging);
    return result;
}

/* ---- Samplers ----------------------------------------------------------- */

fx_rhi_result fx_rhi__d3d11_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    d3d11_device *d = impl;
    d3d11_sampler *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    /* No mip filter that is off: level zero alone is a range of one level. */
    bool top_only = desc->mip_filter == FX_RHI_MIP_NONE;
    D3D11_SAMPLER_DESC sd = {
        .Filter = (D3D11_FILTER)fx_rhi_d3d_filter(desc),
        .AddressU = (D3D11_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_u),
        .AddressV = (D3D11_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_v),
        .AddressW = (D3D11_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_w),
        .MipLODBias = desc->lod_bias,
        .MaxAnisotropy = desc->max_anisotropy,
        .ComparisonFunc = desc->compare ? (D3D11_COMPARISON_FUNC)fx_rhi_d3d_compare(desc->compare) : D3D11_COMPARISON_NEVER,
        .MinLOD = top_only ? 0 : desc->lod_min,
        .MaxLOD = top_only ? 0 : desc->lod_max,
    };
    fx_rhi_d3d_border(desc->border, sd.BorderColor);
    if (FAILED(ID3D11Device_CreateSamplerState(d->device, &sd, &s->state))) return free(s), FX_RHI_FAILED;
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d11_destroy_sampler(void *impl, void *native) {
    (void)impl;
    d3d11_sampler *s = native;
    D3D11_RELEASE(s->state);
    free(s);
}
