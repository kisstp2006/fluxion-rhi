/* SPDX-License-Identifier: BSL-1.0 */
/* Buffers (on the card or renamed in upload heap), textures (their views,
 * uploads and readback) and samplers. */
#include "fluxion_rhi_d3d12.h"

/* ---- Buffers ------------------------------------------------------------ */

static const D3D12_RESOURCE_STATES reading_of_kind[] = {
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER};

/* Bound by the list being recorded: busy until its execute is done. */
void fx_rhi__d3d12_use(d3d12_device *d, d3d12_buffer *b) {
    if (b->current.busy == d->fence_value + 1) return;
    b->current.busy = d->fence_value + 1;
    if (d->used_count == d->used_capacity) {
        uint32_t capacity = d->used_capacity ? d->used_capacity * 2 : 64;
        d3d12_buffer **grown = realloc(d->used, capacity * sizeof *grown);
        if (!grown) return; /* only a restart reads the list, and it marks what it rebinds */
        d->used = grown, d->used_capacity = capacity;
    }
    d->used[d->used_count++] = b;
}

static fx_rhi_result new_version(d3d12_device *d, uint32_t size, d3d12_version *out) {
    ID3D12Resource *resource;
    uint8_t *mapped;
    fx_rhi_result r = fx_rhi__d3d12_mapped_upload(d, size, &resource, &mapped);
    if (r) return r;
    *out = (d3d12_version){resource, mapped, ID3D12Resource_GetGPUVirtualAddress(resource), 0};
    return FX_RHI_OK;
}

/* Through the open list: a buffer a draw in it reads was promoted to what
 * the draw reads it as, one it does not has decayed to COMMON. */
static fx_rhi_result copy_local(d3d12_device *d, d3d12_buffer *b, size_t offset, size_t size) {
    fx_rhi_result r = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    d3d12_staging s;
    if (!r) r = fx_rhi__d3d12_staging(d, size, 4, &s);
    if (r) return r;
    memcpy(s.mapped, b->shadow + offset, size);
    D3D12_RESOURCE_STATES from = b->current.busy == d->fence_value + 1 ? b->reading : D3D12_RESOURCE_STATE_COMMON;
    fx_rhi__d3d12_barrier(d, b->local, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, D3D12_RESOURCE_STATE_COPY_DEST);
    ID3D12GraphicsCommandList_CopyBufferRegion(d->list, b->local, offset, s.resource, s.offset, size);
    fx_rhi__d3d12_barrier(d, b->local, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, b->reading);
    b->current.busy = d->fence_value + 1;
    return FX_RHI_OK;
}

/* Written too often to stay on the card: into upload heap for good. */
static fx_rhi_result unsettle(d3d12_device *d, d3d12_buffer *b) {
    d3d12_version v;
    fx_rhi_result r = new_version(d, b->size, &v);
    if (r) return r;
    memcpy(v.mapped, b->shadow, b->written);
    fx_rhi__d3d12_bury(d, b->local);
    b->local = NULL;
    b->current = v;
    return FX_RHI_OK;
}

/* In place where the GPU is done with it; else into a version it is done
 * with, or a new one, which starts as the CPU copy. */
static fx_rhi_result write_version(d3d12_device *d, d3d12_buffer *b, size_t offset, size_t size) {
    if (b->current.busy > d->completed) {
        uint64_t now = ID3D12Fence_GetCompletedValue(d->fence);
        if (now > d->completed) d->completed = now;
    }
    if (b->current.busy <= d->completed) {
        memcpy(b->current.mapped + offset, b->shadow + offset, size);
        return FX_RHI_OK;
    }
    uint32_t i = 0;
    while (i < b->spare_count && b->spare[i].busy > d->completed) i++;
    d3d12_version next;
    if (i < b->spare_count) {
        next = b->spare[i];
        b->spare[i] = b->current;
    } else {
        if (b->spare_count == b->spare_capacity) {
            uint32_t capacity = b->spare_capacity ? b->spare_capacity * 2 : 2;
            d3d12_version *grown = realloc(b->spare, capacity * sizeof *grown);
            if (!grown) return FX_RHI_OUT_OF_MEMORY;
            b->spare = grown, b->spare_capacity = capacity;
        }
        fx_rhi_result r = new_version(d, b->size, &next);
        if (r) return r;
        b->spare[b->spare_count++] = b->current;
    }
    memcpy(next.mapped, b->shadow, b->written);
    b->current = next;
    return FX_RHI_OK;
}

static void release_buffer(d3d12_device *d, d3d12_buffer *b) {
    fx_rhi__d3d12_bury(d, b->current.resource);
    for (uint32_t i = 0; i < b->spare_count; i++) fx_rhi__d3d12_bury(d, b->spare[i].resource);
    free(b->spare);
    free(b->shadow);
    free(b);
}

fx_rhi_result fx_rhi__d3d12_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    d3d12_device *d = impl;
    bool upload = desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER;
    /* Whole 256-byte blocks: what a root CBV's address is aligned to. */
    size_t size = desc->kind == FX_RHI_UNIFORM_BUFFER ? (desc->size + 255) & ~(size_t)255 : desc->size;
    d3d12_buffer *b = calloc(1, sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    if (!(b->shadow = calloc(1, size ? size : 1))) return free(b), FX_RHI_OUT_OF_MEMORY;
    b->size = (uint32_t)size, b->reading = reading_of_kind[desc->kind];
    size_t initial = desc->data ? (desc->data_size < size ? desc->data_size : size) : 0;
    if (initial) memcpy(b->shadow, desc->data, initial);
    b->written = initial;
    fx_rhi_result r;
    if (upload) {
        r = new_version(d, b->size, &b->current);
        if (!r) memcpy(b->current.mapped, b->shadow, initial);
    } else {
        r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_STATE_COMMON, &b->local);
        if (!r) {
            b->current = (d3d12_version){b->local, NULL, ID3D12Resource_GetGPUVirtualAddress(b->local), 0};
            if (initial) r = copy_local(d, b, 0, initial);
        }
    }
    if (r) {
        release_buffer(d, b);
        return r;
    }
    *native = b;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_buffer(void *impl, void *native) { release_buffer(impl, native); }

fx_rhi_result fx_rhi__d3d12_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    d3d12_device *d = impl;
    d3d12_buffer *b = native;
    memcpy(b->shadow + offset, bytes, size);
    if (offset + size > b->written) b->written = offset + size;
    if (!b->local) return write_version(d, b, offset, size);
    return ++b->rewrites < D3D12_RESTLESS ? copy_local(d, b, offset, size) : unsettle(d, b);
}

/* ---- Textures ----------------------------------------------------------- */

void fx_rhi__d3d12_write_rtv(d3d12_device *d, const d3d12_texture *t, uint32_t mip, uint32_t layer, D3D12_CPU_DESCRIPTOR_HANDLE at) {
    D3D12_RENDER_TARGET_VIEW_DESC v = {.Format = t->view};
    if (t->samples > 1) v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMS;
    else if (t->volume) v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D, v.Texture3D = (D3D12_TEX3D_RTV){mip, layer, 1};
    else if (t->arrayed) v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D12_TEX2D_ARRAY_RTV){mip, layer, 1, 0};
    else v.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D, v.Texture2D = (D3D12_TEX2D_RTV){mip, 0};
    ID3D12Device_CreateRenderTargetView(d->device, t->resource, &v, at);
}

void fx_rhi__d3d12_write_dsv(d3d12_device *d, const d3d12_texture *t, uint32_t mip, uint32_t layer, D3D12_CPU_DESCRIPTOR_HANDLE at) {
    D3D12_DEPTH_STENCIL_VIEW_DESC v = {.Format = fx_rhi_d3d_format_of(t->format)->target};
    if (t->samples > 1) v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
    else if (t->arrayed) v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D12_TEX2D_ARRAY_DSV){mip, layer, 1};
    else v.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D, v.Texture2D = (D3D12_TEX2D_DSV){mip};
    ID3D12Device_CreateDepthStencilView(d->device, t->resource, &v, at);
}

/* The whole texture as a shader sees it, in the shape its dimension is. */
static void write_srv(d3d12_device *d, const d3d12_texture *t, DXGI_FORMAT format) {
    D3D12_SHADER_RESOURCE_VIEW_DESC v = {.Format = format, .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
    switch (t->dimension) {
    case FX_RHI_D2: v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D, v.Texture2D.MipLevels = t->mip_levels; break;
    case FX_RHI_CUBE: v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE, v.TextureCube.MipLevels = t->mip_levels; break;
    case FX_RHI_D3: v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D, v.Texture3D.MipLevels = t->mip_levels; break;
    case FX_RHI_D2_ARRAY:
        v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        v.Texture2DArray.MipLevels = t->mip_levels, v.Texture2DArray.ArraySize = t->layers;
        break;
    }
    ID3D12Device_CreateShaderResourceView(d->device, t->resource, &v, t->srv);
}

/* Rows into staging at the pitch a copy wants (256-byte aligned), a footprint
 * whole blocks wide and high, one copy a layer or one for a volume's slices. */
static fx_rhi_result write_region(d3d12_device *d, d3d12_texture *t, const fx_rhi_texture_region *r, const uint8_t *bytes, size_t row_pitch,
                                  size_t slice_pitch) {
    const fx_rhi_format_info *info = fx_rhi_format_describe(t->format);
    uint32_t w = fx_rhi_d3d_round_up(r->width, info->block_width), h = fx_rhi_d3d_round_up(r->height, info->block_height);
    uint32_t rows = h / info->block_height, depth = t->volume ? r->depth : 1, copies = t->volume ? 1 : r->depth;
    size_t row_bytes = fx_rhi_format_row_bytes(t->format, w);
    UINT pitch = fx_rhi_d3d_round_up((uint32_t)row_bytes, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    fx_rhi_result result = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    if (result) return result;
    fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_COPY_DEST);
    for (uint32_t i = 0; i < copies && !result; i++) {
        d3d12_staging s;
        if ((result = fx_rhi__d3d12_staging(d, (uint64_t)pitch * rows * depth, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, &s))) break;
        const uint8_t *from = bytes + i * slice_pitch;
        for (uint32_t z = 0; z < depth; z++) {
            uint8_t *to = s.mapped + (size_t)z * rows * pitch;
            const uint8_t *slice = from + z * slice_pitch;
            if (row_pitch == pitch) {
                memcpy(to, slice, (size_t)rows * pitch);
                continue;
            }
            for (uint32_t y = 0; y < rows; y++) memcpy(to + (size_t)y * pitch, slice + y * row_pitch, row_bytes);
        }
        D3D12_TEXTURE_COPY_LOCATION dst = {t->resource, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, .SubresourceIndex = d3d12_subresource(t, r->mip, r->z + i)};
        D3D12_TEXTURE_COPY_LOCATION src = {s.resource, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, .PlacedFootprint = {s.offset, {t->view, w, h, depth, pitch}}};
        ID3D12GraphicsCommandList_CopyTextureRegion(d->list, &dst, r->x, r->y, t->volume ? r->z : 0, &src, NULL);
    }
    fx_rhi__d3d12_transition(d, t, t->rest);
    return result;
}

fx_rhi_result fx_rhi__d3d12_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch) {
    (void)entry;
    d3d12_texture *t = native;
    if (fx_rhi_format_describe(t->format)->depth || t->samples > 1) return FX_RHI_UNSUPPORTED;
    return write_region(impl, t, region, bytes, row_pitch, slice_pitch);
}

static void release_texture(d3d12_device *d, d3d12_texture *t) {
    if (t->srv_index >= D3D12_FIRST_SRV) fx_rhi__d3d12_give(&d->srv_slots, t->srv_index);
    if (t->rtv_index >= 0) fx_rhi__d3d12_give(&d->rtv_slots, (uint32_t)t->rtv_index);
    if (t->dsv_index >= 0) fx_rhi__d3d12_give(&d->dsv_slots, (uint32_t)t->dsv_index);
    fx_rhi__d3d12_bury(d, t->resource);
    free(t);
}

void fx_rhi__d3d12_destroy_texture(void *impl, void *native) { release_texture(impl, native); }

static fx_rhi_result make_views(d3d12_device *d, d3d12_texture *t, const fx_rhi_d3d_format *n, uint32_t usage, bool depth) {
    /* A multisampled texture is resolved, not sampled; an unread depth one
     * reads as nothing. */
    t->srv = d->srv_start;
    if (t->samples == 1 && (!depth || t->readable)) {
        if (!fx_rhi__d3d12_take(&d->srv_slots, &t->srv_index)) return FX_RHI_OUT_OF_MEMORY;
        t->srv = d3d12_at(d->srv_start, t->srv_index, d->srv_step);
        write_srv(d, t, n->srv);
    }
    if (!(usage & FX_RHI_USAGE_RENDER_TARGET)) return FX_RHI_OK;
    uint32_t index;
    if (!fx_rhi__d3d12_take(depth ? &d->dsv_slots : &d->rtv_slots, &index)) return FX_RHI_OUT_OF_MEMORY;
    if (depth) {
        t->dsv_index = (int32_t)index, t->dsv = d3d12_at(d->dsv_start, index, d->dsv_step);
        fx_rhi__d3d12_write_dsv(d, t, 0, 0, t->dsv);
    } else {
        t->rtv_index = (int32_t)index, t->rtv = d3d12_at(d->rtv_start, index, d->rtv_step);
        fx_rhi__d3d12_write_rtv(d, t, 0, 0, t->rtv);
    }
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    d3d12_device *d = impl;
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(desc->format);
    const fx_rhi_format_support *support = &d->caps.formats[desc->format];
    if (!n || !(support->dimensions >> desc->dimension & 1)) return FX_RHI_UNSUPPORTED;
    const fx_rhi_format_info *info = fx_rhi_format_describe(desc->format);
    if (desc->width % info->block_width || desc->height % info->block_height) return FX_RHI_UNSUPPORTED;

    bool depth = info->depth, multisampled = desc->samples > 1;
    /* Drawn into by passes, or level by level when its chain is made. */
    bool drawn = (desc->usage & FX_RHI_USAGE_RENDER_TARGET) || (desc->mip_levels > 1 && (support->flags & FX_RHI_FORMAT_GENERATE_MIPS));
    d3d12_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (d3d12_texture){
        .dimension = desc->dimension, .width = desc->width, .height = desc->height, .layers = desc->depth_or_layers,
        .mip_levels = desc->mip_levels, .samples = desc->samples, .format = desc->format, .view = depth ? n->srv : n->target,
        .volume = desc->dimension == FX_RHI_D3, .arrayed = desc->dimension == FX_RHI_CUBE || desc->dimension == FX_RHI_D2_ARRAY,
        .readable = depth && (desc->usage & FX_RHI_USAGE_SAMPLED), .rtv_index = -1, .dsv_index = -1,
    };
    D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE;
    D3D12_CLEAR_VALUE clear = {.Format = n->target};
    DXGI_FORMAT format = n->resource;
    if (depth) {
        flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | (t->readable ? 0 : D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
        clear.DepthStencil.Depth = 1;
        if (!t->readable) format = n->target;
        t->rest = t->readable ? D3D12_SAMPLED : D3D12_RESOURCE_STATE_DEPTH_WRITE;
    } else {
        if (drawn) flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        memcpy(clear.Color, desc->clear_color, sizeof clear.Color);
        t->rest = multisampled ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_SAMPLED;
    }
    t->state = t->rest;
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {t->volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, desc->width, desc->height,
                              (UINT16)desc->depth_or_layers, (UINT16)desc->mip_levels, format, {desc->samples, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, flags};
    HRESULT hr = ID3D12Device_CreateCommittedResource(d->device, &hp, D3D12_HEAP_FLAG_NONE, &rd, t->state, flags ? &clear : NULL,
                                                      &fx_rhi_iid_d3d12_resource, (void **)&t->resource);
    if (FAILED(hr)) {
        free(t);
        return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    }
    fx_rhi_result r = make_views(d, t, n, desc->usage, depth);
    /* Level zero of everything, layer after layer. */
    if (!r && desc->data) {
        fx_rhi_texture_region whole = {0, 0, 0, 0, desc->width, desc->height, desc->depth_or_layers};
        r = depth || multisampled ? FX_RHI_UNSUPPORTED
                                  : write_region(d, t, &whole, desc->data, desc->row_pitch, desc->row_pitch * fx_rhi_format_row_count(desc->format, desc->height));
    }
    if (r) {
        release_texture(d, t);
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

/* Copied into the kept landing buffer by the open list, executed and waited
 * for (a readback waits by what it is), mapped and turned into RGBA8. */
fx_rhi_result fx_rhi__d3d12_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)entry;
    d3d12_device *d = impl;
    d3d12_texture *t = native;
    if (fx_rhi_decode_of(t->format) == FX_RHI_DECODE_NONE || t->samples > 1) return FX_RHI_UNSUPPORTED;
    uint32_t w = fx_rhi_mip_extent(t->width, sub.mip), h = fx_rhi_mip_extent(t->height, sub.mip);
    UINT pitch = fx_rhi_d3d_round_up((uint32_t)fx_rhi_format_row_bytes(t->format, w), D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
    uint64_t size = (uint64_t)pitch * h;
    fx_rhi_result r;
    if (size > d->landing_size) {
        ID3D12Resource *landing;
        if ((r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_STATE_COPY_DEST, &landing))) return r;
        fx_rhi__d3d12_bury(d, d->landing);
        d->landing = landing, d->landing_size = size;
    }
    if (!d->recording && (r = fx_rhi__d3d12_begin_recording(d))) return r;
    fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_COPY_SOURCE);
    D3D12_TEXTURE_COPY_LOCATION dst = {d->landing, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, .PlacedFootprint = {0, {t->view, w, h, 1, pitch}}};
    D3D12_TEXTURE_COPY_LOCATION src = {t->resource, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, .SubresourceIndex = d3d12_subresource(t, sub.mip, sub.layer)};
    D3D12_BOX slice = {0, 0, sub.layer, w, h, sub.layer + 1};
    ID3D12GraphicsCommandList_CopyTextureRegion(d->list, &dst, 0, 0, 0, &src, t->volume ? &slice : NULL);
    fx_rhi__d3d12_transition(d, t, t->rest);
    if ((r = fx_rhi__d3d12_execute(d)) || (r = fx_rhi__d3d12_wait_for(d, d->fence_value))) return r;
    D3D12_RANGE range = {0, (SIZE_T)size}, none = {0, 0};
    uint8_t *mapped;
    if (FAILED(ID3D12Resource_Map(d->landing, 0, &range, (void **)&mapped))) return FX_RHI_FAILED;
    fx_rhi_readback_convert(t->format, mapped, pitch, w, h, out);
    ID3D12Resource_Unmap(d->landing, 0, &none);
    return FX_RHI_OK;
}

/* ---- Samplers ----------------------------------------------------------- */

/* Written once into the heap shaders do not see; a draw copies it out. */
fx_rhi_result fx_rhi__d3d12_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    d3d12_device *d = impl;
    d3d12_sampler *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    if (!fx_rhi__d3d12_take(&d->sampler_slots, &s->index)) return free(s), FX_RHI_OUT_OF_MEMORY;
    s->cpu = d3d12_at(d->sampler_start, s->index, d->sampler_step);
    bool top_only = desc->mip_filter == FX_RHI_MIP_NONE;
    D3D12_SAMPLER_DESC sd = {
        .Filter = (D3D12_FILTER)fx_rhi_d3d_filter(desc),
        .AddressU = (D3D12_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_u),
        .AddressV = (D3D12_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_v),
        .AddressW = (D3D12_TEXTURE_ADDRESS_MODE)fx_rhi_d3d_address(desc->wrap_w),
        .MipLODBias = desc->lod_bias,
        .MaxAnisotropy = desc->max_anisotropy,
        .ComparisonFunc = desc->compare ? (D3D12_COMPARISON_FUNC)fx_rhi_d3d_compare(desc->compare) : D3D12_COMPARISON_FUNC_NEVER,
        .MinLOD = top_only ? 0 : desc->lod_min,
        .MaxLOD = top_only ? 0 : desc->lod_max,
    };
    fx_rhi_d3d_border(desc->border, sd.BorderColor);
    ID3D12Device_CreateSampler(d->device, &sd, s->cpu);
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_sampler(void *impl, void *native) {
    d3d12_device *d = impl;
    d3d12_sampler *s = native;
    fx_rhi__d3d12_give(&d->sampler_slots, s->index);
    free(s);
}
