/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers (on the card or renamed in upload heap; storage ones read back),
 * textures (their views, uploads and readback), samplers and bindless
 * tables. */
#include "fluxion_rhi_d3d12.h"

/* ---- Buffers ------------------------------------------------------------ */

static const D3D12_RESOURCE_STATES reading_of_kind[] = {
    D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, D3D12_RESOURCE_STATE_INDEX_BUFFER, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER};

/* What a tracked buffer is in for its access, on the queue being recorded. */
D3D12_RESOURCE_STATES fx_rhi__d3d12_wanted(const d3d12_device *d, const d3d12_buffer *b) {
    if (b->access == FX_RHI_ACCESS_STORAGE) return D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    return d->list_queue == D3D12_COMPUTE ? D3D12_READS_COMPUTE : D3D12_READS_GRAPHICS;
}

/* From the state the list being recorded left a tracked buffer in, or COMMON
 * where it has not touched it yet: what it decayed to when its last list
 * ended. */
void fx_rhi__d3d12_move_buffer(d3d12_device *d, d3d12_buffer *b, D3D12_RESOURCE_STATES to) {
    d3d12_held *held = &b->held[d->list_queue];
    uint64_t list = d3d12_next(d, d->list_queue);
    D3D12_RESOURCE_STATES from = held->list == list ? held->state : D3D12_RESOURCE_STATE_COMMON;
    if (from != to) fx_rhi__d3d12_barrier(d, b->local, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, to);
    *held = (d3d12_held){list, to};
}

/* Bound by the submit being recorded: busy until its list's execute is done, a
 * tracked buffer in the state its access wants, and entered among what the
 * submit uses, whether or not a submit before it in the list used it too. */
void fx_rhi__d3d12_use(d3d12_device *d, d3d12_buffer *b) {
    if (b->tracked) fx_rhi__d3d12_move_buffer(d, b, fx_rhi__d3d12_wanted(d, b));
    b->current.busy[d->list_queue] = d3d12_next(d, d->list_queue);
    if (b->entered == d->submit) return;
    b->entered = d->submit;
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
    *out = (d3d12_version){resource, mapped, ID3D12Resource_GetGPUVirtualAddress(resource), {0, 0}};
    return FX_RHI_OK;
}

/* Bytes copied in through the open list: a buffer a draw in it reads was
 * promoted to what the draw reads it as, one it does not has decayed to
 * COMMON; a tracked one is where its state says. */
static fx_rhi_result copy_local(d3d12_device *d, d3d12_buffer *b, size_t offset, const void *bytes, size_t size) {
    fx_rhi_result r = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    d3d12_staging s;
    if (!r) r = fx_rhi__d3d12_staging(d, size, 4, &s);
    if (r) return r;
    memcpy(s.mapped, bytes, size);
    uint64_t next = d3d12_next(d, D3D12_GRAPHICS);
    if (b->tracked) {
        fx_rhi__d3d12_move_buffer(d, b, D3D12_RESOURCE_STATE_COPY_DEST);
        ID3D12GraphicsCommandList_CopyBufferRegion(d->list, b->local, offset, s.resource, s.offset, size);
        fx_rhi__d3d12_move_buffer(d, b, fx_rhi__d3d12_wanted(d, b));
    } else {
        D3D12_RESOURCE_STATES from = b->current.busy[D3D12_GRAPHICS] == next ? b->reading : D3D12_RESOURCE_STATE_COMMON;
        fx_rhi__d3d12_barrier(d, b->local, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, D3D12_RESOURCE_STATE_COPY_DEST);
        ID3D12GraphicsCommandList_CopyBufferRegion(d->list, b->local, offset, s.resource, s.offset, size);
        fx_rhi__d3d12_barrier(d, b->local, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, b->reading);
    }
    b->current.busy[D3D12_GRAPHICS] = next;
    d->uploaded = next;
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

/* Whether both queues are done with a version, by what was last asked. */
static bool idle(d3d12_device *d, const d3d12_version *v) {
    return v->busy[D3D12_GRAPHICS] <= d->completed && fx_rhi__d3d12_done(d, D3D12_COMPUTE, v->busy[D3D12_COMPUTE]);
}

/* In place where the GPU is done with it; else into a version it is done
 * with, or a new one, which starts as the CPU copy. */
static fx_rhi_result write_version(d3d12_device *d, d3d12_buffer *b, size_t offset, size_t size) {
    fx_rhi__d3d12_done(d, D3D12_GRAPHICS, b->current.busy[D3D12_GRAPHICS]);
    if (idle(d, &b->current)) {
        memcpy(b->current.mapped + offset, b->shadow + offset, size);
        return FX_RHI_OK;
    }
    uint32_t i = 0;
    while (i < b->spare_count && !idle(d, &b->spare[i])) i++;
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
    for (uint32_t i = 0; i < b->view_count; i++) fx_rhi__d3d12_bury_view(d, b->views[i].index);
    free(b->views);
    fx_rhi__d3d12_bury(d, b->current.resource);
    for (uint32_t i = 0; i < b->spare_count; i++) fx_rhi__d3d12_bury(d, b->spare[i].resource);
    free(b->spare);
    free(b->shadow);
    free(b);
}

fx_rhi_result fx_rhi__d3d12_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    enum { CBV_BLOCK = 256, WORD = 4 };
    d3d12_device *d = impl;
    /* Shaders write only the card's memory. */
    bool storage = desc->usage & FX_RHI_BUFFER_STORAGE;
    bool upload = (desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER) && !storage;
    /* Whole 256-byte blocks: what a root CBV's address is aligned to; whole
     * words: what a raw view reads. */
    size_t block = desc->kind == FX_RHI_UNIFORM_BUFFER ? CBV_BLOCK : storage ? WORD : 1;
    size_t size = (desc->size + block - 1) / block * block;
    d3d12_buffer *b = calloc(1, sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    /* A storage buffer's bytes are the GPU's, read back from it, and it is
     * never renamed: it keeps no copy. */
    if (!storage && !(b->shadow = calloc(1, size ? size : 1))) return free(b), FX_RHI_OUT_OF_MEMORY;
    b->size = (uint32_t)size, b->reading = reading_of_kind[desc->kind];
    b->storage = storage, b->tracked = !upload && (desc->usage & (FX_RHI_BUFFER_STORAGE | FX_RHI_BUFFER_INDIRECT | FX_RHI_BUFFER_RAYS));
    size_t initial = desc->data ? (desc->data_size < size ? desc->data_size : size) : 0;
    if (initial && b->shadow) memcpy(b->shadow, desc->data, initial);
    b->written = initial;
    fx_rhi_result r;
    if (upload) {
        r = new_version(d, b->size, &b->current);
        if (!r) memcpy(b->current.mapped, b->shadow, initial);
    } else {
        D3D12_RESOURCE_FLAGS flags = storage ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
        r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, size, flags, D3D12_RESOURCE_STATE_COMMON, &b->local);
        if (!r) {
            fx_rhi__d3d12_name(d, b->local, desc->label);
            b->current = (d3d12_version){b->local, NULL, ID3D12Resource_GetGPUVirtualAddress(b->local), {0, 0}};
            if (initial) r = copy_local(d, b, 0, desc->data, initial);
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

/* The raw view a shader writes a storage buffer's part through - its words
 * from offset, size bytes (0: to the end) - in the visible heap, where a
 * table of one finds it and a shader asks it its length; made the first
 * time the part is bound, kept until the buffer goes. */
fx_rhi_result fx_rhi__d3d12_storage_view(d3d12_device *d, d3d12_buffer *b, uint32_t offset, uint32_t size, D3D12_GPU_DESCRIPTOR_HANDLE *out) {
    enum { WORD = 4 };
    if (!size) size = b->size - offset;
    uint32_t index = UINT32_MAX;
    for (uint32_t i = 0; i < b->view_count && index == UINT32_MAX; i++)
        if (b->views[i].offset == offset && b->views[i].size == size) index = b->views[i].index;
    if (index == UINT32_MAX) {
        d3d12_view *grown = realloc(b->views, (b->view_count + 1) * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        b->views = grown;
        if (!fx_rhi__take(&d->storage_views, &index)) return FX_RHI_OUT_OF_MEMORY;
        D3D12_UNORDERED_ACCESS_VIEW_DESC view = {DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER,
                                                 .Buffer = {offset / WORD, size / WORD, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW}};
        ID3D12Device_CreateUnorderedAccessView(d->device, b->local, NULL, &view, d3d12_at(d->ring_srv_cpu, D3D12_VISIBLE_STORAGE + index, d->srv_step));
        b->views[b->view_count++] = (d3d12_view){offset, size, index};
    }
    *out = d3d12_gpu_at(d->ring_srv_gpu, D3D12_VISIBLE_STORAGE + index, d->srv_step);
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    d3d12_device *d = impl;
    d3d12_buffer *b = native;
    if (b->shadow) memcpy(b->shadow + offset, bytes, size);
    if (offset + size > b->written) b->written = offset + size;
    if (!b->local) return write_version(d, b, offset, size);
    /* A tracked buffer stays on the card: its states are said there. */
    return ++b->rewrites < D3D12_RESTLESS || b->tracked ? copy_local(d, b, offset, bytes, size) : unsettle(d, b);
}

/* Only shaders write a storage buffer: any other is as the CPU wrote it. One
 * is copied into the kept landing buffer by the open list, executed and
 * waited for. */
fx_rhi_result fx_rhi__d3d12_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size) {
    d3d12_device *d = impl;
    d3d12_buffer *b = native;
    if (!b->storage) return memcpy(out, b->shadow + offset, size), FX_RHI_OK;
    fx_rhi_result r = fx_rhi__d3d12_land(d, size);
    if (!r && !d->recording) r = fx_rhi__d3d12_begin_recording(d);
    if (r) return r;
    D3D12_RESOURCE_STATES rest = fx_rhi__d3d12_wanted(d, b);
    fx_rhi__d3d12_move_buffer(d, b, rest & D3D12_RESOURCE_STATE_COPY_SOURCE ? rest : D3D12_RESOURCE_STATE_COPY_SOURCE);
    ID3D12GraphicsCommandList_CopyBufferRegion(d->list, d->landing, 0, b->local, offset, size);
    fx_rhi__d3d12_move_buffer(d, b, rest);
    if ((r = fx_rhi__d3d12_execute(d)) || (r = fx_rhi__d3d12_wait_for(d, d->fence_value))) return r;
    D3D12_RANGE range = {0, size}, none = {0, 0};
    uint8_t *mapped;
    if (FAILED(ID3D12Resource_Map(d->landing, 0, &range, (void **)&mapped))) return FX_RHI_FAILED;
    memcpy(out, mapped, size);
    ID3D12Resource_Unmap(d->landing, 0, &none);
    return FX_RHI_OK;
}

/* A landing buffer for a readback: one let go of that is large enough and no
 * longer copied into, or a new one. */
static fx_rhi_result take_landing(d3d12_device *d, uint64_t size, d3d12_landing *out) {
    for (uint32_t i = 0; i < d->kept_landings; i++) {
        d3d12_landing kept = d->landings[i];
        if (kept.size < size || kept.done > d->completed) continue;
        d->landings[i] = d->landings[--d->kept_landings];
        *out = kept;
        return FX_RHI_OK;
    }
    /* A buffer fills whole pages of memory anyway. */
    out->size = (size + D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT - 1) / D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT * D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    return fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, out->size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, &out->buffer);
}

static void let_landing_go(d3d12_device *d, const d3d12_landing *landing) {
    if (d->kept_landings < D3D12_KEPT_LANDINGS) d->landings[d->kept_landings++] = *landing;
    else fx_rhi__d3d12_bury(d, landing->buffer);
}

/* Copied as read_buffer copies, into a landing buffer of its own, by the open list, which goes with the frame. */
fx_rhi_result fx_rhi__d3d12_read_later(void *impl, void *native, size_t offset, size_t size, void **out) {
    d3d12_device *d = impl;
    d3d12_buffer *b = native;
    d3d12_landing *later = calloc(1, sizeof *later);
    if (!later) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    if (!r) r = take_landing(d, size, later);
    if (r) {
        free(later);
        return r;
    }
    D3D12_RESOURCE_STATES rest = fx_rhi__d3d12_wanted(d, b);
    fx_rhi__d3d12_move_buffer(d, b, rest & D3D12_RESOURCE_STATE_COPY_SOURCE ? rest : D3D12_RESOURCE_STATE_COPY_SOURCE);
    ID3D12GraphicsCommandList_CopyBufferRegion(d->list, later->buffer, 0, b->local, offset, size);
    fx_rhi__d3d12_move_buffer(d, b, rest);
    later->done = d3d12_next(d, D3D12_GRAPHICS);
    *out = later;
    return FX_RHI_OK;
}

bool fx_rhi__d3d12_take_later(void *impl, void *pending, void *out, size_t size) {
    d3d12_device *d = impl;
    d3d12_landing *later = pending;
    if (later->done > d->completed) {
        /* Asked for before the frame went out: the list goes now, so that whoever asks again and again gets it. */
        if (later->done > d->fence_value && fx_rhi__d3d12_flush(d)) return false;
        if (!fx_rhi__d3d12_done(d, D3D12_GRAPHICS, later->done)) return false;
    }
    if (d->lost) return false; /* passed, but not made */
    D3D12_RANGE range = {0, size}, none = {0, 0};
    uint8_t *mapped;
    if (FAILED(ID3D12Resource_Map(later->buffer, 0, &range, (void **)&mapped))) return false;
    memcpy(out, mapped, size);
    ID3D12Resource_Unmap(later->buffer, 0, &none);
    let_landing_go(d, later);
    free(later);
    return true;
}

void fx_rhi__d3d12_drop_later(void *impl, void *pending) {
    let_landing_go(impl, pending);
    free(pending);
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
    /* The upscaler's frames before are its own resources, let go at once: the GPU is made to finish with them first. */
    if (t->history) {
        fx_rhi__d3d12_wait_idle(d);
        fx_rhi__ffx_forget(d->upscaler, t->history);
    }
    if (t->srv_index >= D3D12_FIRST_SRV) fx_rhi__give(&d->srv_slots, t->srv_index);
    if (t->rtv_index >= 0) fx_rhi__give(&d->rtv_slots, (uint32_t)t->rtv_index);
    if (t->dsv_index >= 0) fx_rhi__give(&d->dsv_slots, (uint32_t)t->dsv_index);
    for (uint32_t i = 0; t->outside && i < d->outside_count; i++)
        if (d->outside[i] == t) {
            d->outside[i] = d->outside[--d->outside_count];
            break;
        }
    fx_rhi__d3d12_bury(d, t->resource);
    free(t);
}

void fx_rhi__d3d12_destroy_texture(void *impl, void *native) { release_texture(impl, native); }

static fx_rhi_result make_views(d3d12_device *d, d3d12_texture *t, const fx_rhi_d3d_format *n, uint32_t usage, bool depth) {
    /* A multisampled texture is resolved, not sampled; an unread depth one,
     * and an outside one not made for sampling, read as nothing. */
    t->srv = d->srv_start;
    if (t->samples == 1 && (!depth || t->readable) && (!t->outside || (usage & FX_RHI_USAGE_SAMPLED))) {
        if (!fx_rhi__take(&d->srv_slots, &t->srv_index)) return FX_RHI_OUT_OF_MEMORY;
        t->srv = d3d12_at(d->srv_start, t->srv_index, d->srv_step);
        write_srv(d, t, n->srv);
    }
    if (!(usage & FX_RHI_USAGE_RENDER_TARGET)) return FX_RHI_OK;
    uint32_t index;
    if (!fx_rhi__take(depth ? &d->dsv_slots : &d->rtv_slots, &index)) return FX_RHI_OUT_OF_MEMORY;
    if (depth) {
        t->dsv_index = (int32_t)index, t->dsv = d3d12_at(d->dsv_start, index, d->dsv_step);
        fx_rhi__d3d12_write_dsv(d, t, 0, 0, t->dsv);
    } else {
        t->rtv_index = (int32_t)index, t->rtv = d3d12_at(d->rtv_start, index, d->rtv_step);
        fx_rhi__d3d12_write_rtv(d, t, 0, 0, t->rtv);
    }
    return FX_RHI_OK;
}

/* The texture's memory, which takes the driver long: on any thread, as nothing of the device's own is written. */
fx_rhi_result fx_rhi__d3d12_allocate_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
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
        if (desc->usage & FX_RHI_USAGE_STORAGE) flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        memcpy(clear.Color, desc->clear_color, sizeof clear.Color);
        t->rest = multisampled ? D3D12_RESOURCE_STATE_RENDER_TARGET : D3D12_SAMPLED;
    }
    t->state = t->rest;
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {t->volume ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, desc->width, desc->height,
                              (UINT16)desc->depth_or_layers, (UINT16)desc->mip_levels, format, {desc->samples, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, flags};
    bool cleared = flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
    HRESULT hr = ID3D12Device_CreateCommittedResource(d->device, &hp, D3D12_HEAP_FLAG_NONE, &rd, t->state, cleared ? &clear : NULL,
                                                      &fx_rhi_iid_d3d12_resource, (void **)&t->resource);
    if (FAILED(hr)) {
        free(t);
        return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    }
    fx_rhi__d3d12_name(d, t->resource, desc->label);
    *native = t;
    return FX_RHI_OK;
}

/* Its views, whose places the device hands out on its own thread. */
fx_rhi_result fx_rhi__d3d12_settle_texture(void *impl, void *native, const fx_rhi_texture_desc *desc) {
    return make_views(impl, native, fx_rhi_d3d_format_of(desc->format), desc->usage, fx_rhi_format_describe(desc->format)->depth);
}

fx_rhi_result fx_rhi__d3d12_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    d3d12_device *d = impl;
    d3d12_texture *t = NULL;
    fx_rhi_result r = fx_rhi__d3d12_allocate_texture(impl, desc, (void **)&t);
    if (r) return r;
    r = fx_rhi__d3d12_settle_texture(impl, t, desc);
    /* Level zero of everything, layer after layer. */
    if (!r && desc->data) {
        fx_rhi_texture_region whole = {0, 0, 0, 0, desc->width, desc->height, desc->depth_or_layers};
        r = fx_rhi_format_describe(desc->format)->depth || desc->samples > 1
                ? FX_RHI_UNSUPPORTED
                : write_region(d, t, &whole, desc->data, desc->row_pitch, desc->row_pitch * fx_rhi_format_row_count(desc->format, desc->height));
    }
    if (r) {
        release_texture(d, t);
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

/* An image made outside the device, once it is found the shape described:
 * the texture takes a reference of its own, which burying it drops, rests in
 * the state the description says, and is listed for the hand-back each
 * submit ends with; the list grows here, never in a submit. */
fx_rhi_result fx_rhi__d3d12_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native) {
    static const D3D12_RESOURCE_STATES rests[] = {D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_SAMPLED};
    return fx_rhi__d3d12_adopt(impl, (ID3D12Resource *)desc->image, &desc->texture, rests[desc->state], native);
}

fx_rhi_result fx_rhi__d3d12_adopt(d3d12_device *d, ID3D12Resource *resource, const fx_rhi_texture_desc *shape, D3D12_RESOURCE_STATES rest, void **native) {
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(shape->format);
    if (!n) return FX_RHI_UNSUPPORTED;
    D3D12_RESOURCE_DESC rd = ID3D12Resource_GetDesc(resource);
    if (rd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || rd.Width != shape->width || rd.Height != shape->height ||
        rd.DepthOrArraySize != shape->depth_or_layers || rd.SampleDesc.Count != shape->samples || rd.MipLevels != 1)
        return FX_RHI_INVALID_ARGUMENT;
    if (d->outside_count == d->outside_capacity) {
        uint32_t capacity = d->outside_capacity ? d->outside_capacity * 2 : 4;
        d3d12_texture **grown = realloc(d->outside, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        d->outside = grown, d->outside_capacity = capacity;
    }

    bool depth = fx_rhi_format_describe(shape->format)->depth;
    d3d12_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (d3d12_texture){
        .resource = resource, .dimension = shape->dimension, .width = shape->width, .height = shape->height, .layers = shape->depth_or_layers,
        .mip_levels = 1, .samples = shape->samples, .format = shape->format, .view = depth ? n->srv : n->target,
        .arrayed = shape->dimension == FX_RHI_D2_ARRAY, .readable = depth && (shape->usage & FX_RHI_USAGE_SAMPLED), .outside = true,
        .rtv_index = -1, .dsv_index = -1, .state = rest, .rest = rest,
    };
    ID3D12Resource_AddRef(resource);
    fx_rhi_result r = make_views(d, t, n, shape->usage, depth);
    if (r) {
        release_texture(d, t);
        return r;
    }
    d->outside[d->outside_count++] = t;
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
    fx_rhi_result r = fx_rhi__d3d12_land(d, size);
    if (r || (!d->recording && (r = fx_rhi__d3d12_begin_recording(d)))) return r;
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
    if (!fx_rhi__take(&d->sampler_slots, &s->index)) return free(s), FX_RHI_OUT_OF_MEMORY;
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
    fx_rhi__give(&d->sampler_slots, s->index);
    free(s);
}

/* ---- Bindless tables ---------------------------------------------------- */

/* The first run of count free in a region, its tables kept in order. */
static bool take_span(d3d12_spans *spans, uint32_t count, uint32_t *first) {
    if (spans->count == D3D12_TABLES) return false;
    uint32_t at = 0, i = 0;
    for (; i < spans->count && spans->used[i].first - at < count; i++) at = spans->used[i].first + spans->used[i].count;
    if (at + count > spans->limit) return false;
    memmove(&spans->used[i + 1], &spans->used[i], (spans->count - i) * sizeof spans->used[0]);
    spans->used[i] = (d3d12_span){at, count};
    spans->count++;
    return *first = at, true;
}

/* And with none, those of tables gone are waited for. */
static bool take_free_span(d3d12_device *d, d3d12_spans *spans, uint32_t count, uint32_t *first) {
    if (!count || take_span(spans, count, first)) return true;
    fx_rhi__d3d12_wait_idle(d);
    return take_span(spans, count, first);
}

/* Where a table's index is in the visible heaps, past the rings. */
static D3D12_CPU_DESCRIPTOR_HANDLE bindless_texture_at(d3d12_device *d, uint32_t index) {
    return d3d12_at(d->ring_srv_cpu, D3D12_VISIBLE_BINDLESS + index, d->srv_step);
}
static D3D12_CPU_DESCRIPTOR_HANDLE bindless_sampler_at(d3d12_device *d, uint32_t index) {
    return d3d12_at(d->ring_sampler_cpu, D3D12_RING_SAMPLERS * D3D12_SLOTS + index, d->sampler_step);
}

/* Every index reads nothing, with a plain sampler, until it is written. */
fx_rhi_result fx_rhi__d3d12_create_bindless(void *impl, const fx_rhi_bindless_desc *desc, void **native) {
    d3d12_device *d = impl;
    d3d12_bindless *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    if (take_free_span(d, &d->bindless_textures, desc->textures, &t->texture_first)) t->textures = desc->textures;
    if (take_free_span(d, &d->bindless_samplers, desc->samplers, &t->sampler_first)) t->samplers = desc->samplers;
    if (t->textures != desc->textures || t->samplers != desc->samplers) {
        fx_rhi__d3d12_destroy_bindless(d, t);
        return FX_RHI_OUT_OF_MEMORY;
    }
    D3D12_CPU_DESCRIPTOR_HANDLE plain = d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step);
    for (uint32_t i = 0; i < t->textures; i++)
        ID3D12Device_CopyDescriptorsSimple(d->device, 1, bindless_texture_at(d, t->texture_first + i), d->srv_start, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    for (uint32_t i = 0; i < t->samplers; i++)
        ID3D12Device_CopyDescriptorsSimple(d->device, 1, bindless_sampler_at(d, t->sampler_first + i), plain, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    *native = t;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_bindless(void *impl, void *native) {
    d3d12_device *d = impl;
    d3d12_bindless *t = native;
    if (t->textures) fx_rhi__d3d12_bury_span(d, &d->bindless_textures, t->texture_first);
    if (t->samplers) fx_rhi__d3d12_bury_span(d, &d->bindless_samplers, t->sampler_first);
    free(t);
}

fx_rhi_result fx_rhi__d3d12_bindless_texture(void *impl, void *table, uint32_t index, void *texture) {
    d3d12_device *d = impl;
    const d3d12_bindless *t = table;
    D3D12_CPU_DESCRIPTOR_HANDLE view = texture ? ((d3d12_texture *)texture)->srv : d->srv_start;
    ID3D12Device_CopyDescriptorsSimple(d->device, 1, bindless_texture_at(d, t->texture_first + index), view, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_bindless_sampler(void *impl, void *table, uint32_t index, void *sampler) {
    d3d12_device *d = impl;
    const d3d12_bindless *t = table;
    ID3D12Device_CopyDescriptorsSimple(d->device, 1, bindless_sampler_at(d, t->sampler_first + index), ((d3d12_sampler *)sampler)->cpu,
                                       D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    return FX_RHI_OK;
}
