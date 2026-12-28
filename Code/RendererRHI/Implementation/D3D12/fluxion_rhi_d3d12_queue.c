/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Recording and waiting, what every submit, upload and readback is built
 * from; what is released once the GPU is done with it; the fixed heaps'
 * free lists; staging memory. */
#include "fluxion_rhi_d3d12.h"

enum { ARENA_MOST = 16 << 20 }; /* larger uploads have a staging buffer of their own */

/* The root signature on each side a list has, the visible heaps, and the
 * null storage buffers and textures: a table never set is no promise of
 * nothing on any binding tier, and below 3 has to be set whether a shader
 * reads it or not. */
void fx_rhi__d3d12_open_list(d3d12_device *d, ID3D12GraphicsCommandList *list, bool graphics) {
    ID3D12DescriptorHeap *heaps[2] = {d->ring_srv_heap, d->ring_sampler_heap};
    ID3D12GraphicsCommandList_SetDescriptorHeaps(list, 2, heaps);
    D3D12_GPU_DESCRIPTOR_HANDLE nulls = d3d12_gpu_at(d->ring_srv_gpu, D3D12_NULL_IMAGES, d->srv_step);
    D3D12_GPU_DESCRIPTOR_HANDLE no_storage = d3d12_gpu_at(d->ring_srv_gpu, D3D12_NULL_STORAGE, d->srv_step);
    bool images = d->tier >= D3D12_RESOURCE_BINDING_TIER_2;
    ID3D12GraphicsCommandList_SetComputeRootSignature(list, d->root);
    for (UINT i = 0; i < D3D12_STORAGE_BUFFERS; i++)
        ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(list, D3D12_ROOT_STORAGE + i, no_storage);
    for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++) ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(list, i, d->no_uniforms);
    if (images) ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(list, D3D12_ROOT_IMAGES, nulls);
    if (!graphics) return;
    memset(d->said_storage, 0, sizeof d->said_storage);
    memset(d->said_uniforms, 0, sizeof d->said_uniforms);
    ID3D12GraphicsCommandList_SetGraphicsRootSignature(list, d->root);
    for (UINT i = 0; i < D3D12_STORAGE_BUFFERS; i++)
        ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(list, D3D12_ROOT_STORAGE + i, no_storage);
    for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++) ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(list, i, d->no_uniforms);
    if (images) ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(list, D3D12_ROOT_IMAGES, nulls);
}

/* The next slot, once the GPU is done with what was recorded there last. */
fx_rhi_result fx_rhi__d3d12_begin_recording(d3d12_device *d) {
    if (d->lost) return FX_RHI_DEVICE_LOST;
    d->at = (d->at + 1) % D3D12_SLOTS;
    d3d12_slot *slot = &d->slots[d->at];
    fx_rhi_result r = fx_rhi__d3d12_wait_for(d, slot->value);
    if (r) return r;
    fx_rhi__d3d12_collect(d);
    if (d->lost) return FX_RHI_DEVICE_LOST;
    if (FAILED(ID3D12CommandAllocator_Reset(slot->allocator)) || FAILED(ID3D12GraphicsCommandList_Reset(d->graphics_list, slot->allocator, NULL)))
        return FX_RHI_FAILED;
    d->recording = true;
    d->ring_srv_used = d->ring_sampler_used = 0;
    d->lists = 0;
    d->said_pso = NULL;
    /* An arena grown for a load is let go once so much is not needed for a while. */
    slot->arena_quiet = slot->arena_size > D3D12_ARENA && slot->arena_used <= D3D12_ARENA && !slot->own ? slot->arena_quiet + 1 : 0;
    if (slot->arena_quiet == D3D12_QUIET_RECORDINGS) {
        D3D12_RELEASE(slot->arena); /* the GPU is done with it */
        slot->arena = NULL, slot->arena_mapped = NULL, slot->arena_size = 0, slot->arena_quiet = 0;
    }
    slot->arena_used = 0, slot->own = false;
    fx_rhi__d3d12_open_list(d, d->graphics_list, true);
    return FX_RHI_OK;
}

/* Close, execute and signal the next value, without waiting for it. A device
 * that is gone takes both without a word, but its fence is past every value:
 * so each list handed over asks, once, whether there is a card still. */
fx_rhi_result fx_rhi__d3d12_execute(d3d12_device *d) {
    d->recording = false;
    if (d->lost) return FX_RHI_DEVICE_LOST;
    fx_rhi__d3d12_mark_end(d);
    HRESULT hr = ID3D12GraphicsCommandList_Close(d->graphics_list);
    if (FAILED(hr)) return fx_rhi__d3d12_refused(d, hr, false);
    ID3D12CommandList *lists[1] = {(ID3D12CommandList *)d->graphics_list};
    ID3D12CommandQueue_ExecuteCommandLists(d->queue, 1, lists);
    if (FAILED(hr = ID3D12CommandQueue_Signal(d->queue, d->fence, ++d->fence_value))) return fx_rhi__d3d12_refused(d, hr, true);
    d->slots[d->at].value = d->fence_value;
    fx_rhi__d3d12_done(d, D3D12_GRAPHICS, d->fence_value);
    return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_flush(d3d12_device *d) { return d->recording ? fx_rhi__d3d12_execute(d) : d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK; }

/* How far a queue is, asked of its fence. The fence of a device that is
 * gone says its highest value: past everything, though none of it was done. */
static void look(d3d12_device *d, uint32_t queue) {
    ID3D12Fence *fence = queue == D3D12_COMPUTE ? d->compute.fence : d->fence;
    uint64_t *completed = queue == D3D12_COMPUTE ? &d->compute.completed : &d->completed;
    uint64_t now = fence ? ID3D12Fence_GetCompletedValue(fence) : 0;
    if (now > *completed) *completed = now;
    if (now == UINT64_MAX) d->lost = d->gone = true;
}

/* Whether a queue is past value, without waiting. */
bool fx_rhi__d3d12_done(d3d12_device *d, uint32_t queue, uint64_t value) {
    const uint64_t *completed = queue == D3D12_COMPUTE ? &d->compute.completed : &d->completed;
    if (value > *completed) look(d, queue);
    return value <= *completed;
}

/* Whether the device is lost, also where nothing was handed over since that would say so. */
bool fx_rhi__d3d12_lost(void *impl) {
    d3d12_device *d = impl;
    if (FAILED(ID3D12Device_GetDeviceRemovedReason(d->device))) d->lost = d->gone = true;
    return d->lost;
}

/* Every wait for the card there is: until a queue reaches value, asleep, but
 * looking up now and then, so that a card that stopped or does not answer
 * holds nobody for ever. OK only where the work is done. */
fx_rhi_result fx_rhi__d3d12_wait(d3d12_device *d, uint32_t queue, uint64_t value) {
    if (fx_rhi__d3d12_done(d, queue, value) || d->gone) return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
    ID3D12Fence_SetEventOnCompletion(queue == D3D12_COMPUTE ? d->compute.fence : d->fence, value, d->waiting);
    for (fx_rhi__stall stall = {.done = fx_rhi__d3d12_progress(d)}; !d->gone;) {
        WaitForSingleObject(d->waiting, d->patience.step_ms); /* or an earlier wait's value, reached late: it is looked at */
        look(d, D3D12_GRAPHICS), look(d, D3D12_COMPUTE);
        if (fx_rhi__d3d12_done(d, queue, value)) break;
        if (fx_rhi__d3d12_lost(d) && d->gone) break;
        switch (fx_rhi__stalled(&d->patience, &stall, fx_rhi__d3d12_progress(d))) {
        case FX_RHI__WAIT_ON: break;
        case FX_RHI__TELL: fx_rhi__d3d12_tell_still(d, stall.still_ms); break;
        case FX_RHI__GIVE_UP: fx_rhi__d3d12_give_up(d, stall.still_ms); break;
        }
    }
    return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
}

/* Everything so far done on both queues, a present's own work too: what a
 * swap chain's buffers need before they are let go. */
void fx_rhi__d3d12_wait_idle(d3d12_device *d) {
    fx_rhi__d3d12_flush(d);
    HRESULT hr = d->gone ? S_OK : ID3D12CommandQueue_Signal(d->queue, d->fence, ++d->fence_value);
    if (FAILED(hr)) fx_rhi__d3d12_refused(d, hr, true);
    fx_rhi__d3d12_wait(d, D3D12_GRAPHICS, d->fence_value);
    fx_rhi__d3d12_wait(d, D3D12_COMPUTE, d->compute.fence_value);
    fx_rhi__d3d12_collect(d);
}

static void give_span(d3d12_spans *spans, uint32_t first) {
    for (uint32_t i = 0; i < spans->count; i++) {
        if (spans->used[i].first != first) continue;
        memmove(&spans->used[i], &spans->used[i + 1], (spans->count - i - 1) * sizeof spans->used[0]);
        spans->count--;
        return;
    }
}

static void lay_to_rest(d3d12_device *d, const d3d12_grave *grave) {
    if (grave->what) IUnknown_Release(grave->what);
    else if (grave->spans) give_span(grave->spans, grave->place);
    else fx_rhi__give(&d->storage_views, grave->place);
}

void fx_rhi__d3d12_collect(d3d12_device *d) {
    look(d, D3D12_GRAPHICS), look(d, D3D12_COMPUTE);
    for (uint32_t i = 0; i < d->grave_count;) {
        const uint64_t *until = d->graves[i].until.values;
        if (until[D3D12_GRAPHICS] > d->completed || until[D3D12_COMPUTE] > d->compute.completed) {
            i++;
            continue;
        }
        lay_to_rest(d, &d->graves[i]);
        d->graves[i] = d->graves[--d->grave_count];
    }
}

/* Everything executed so far, and the open list. */
fx_rhi_point fx_rhi__d3d12_point_now(void *impl) {
    const d3d12_device *d = impl;
    return (fx_rhi_point){{[D3D12_GRAPHICS] = d->recording ? d->fence_value + 1 : d->fence_value, [D3D12_COMPUTE] = d->compute.fence_value}};
}

bool fx_rhi__d3d12_point_passed(void *impl, fx_rhi_point point) {
    return fx_rhi__d3d12_done(impl, D3D12_GRAPHICS, point.values[D3D12_GRAPHICS]) && fx_rhi__d3d12_done(impl, D3D12_COMPUTE, point.values[D3D12_COMPUTE]);
}

/* Let go once both queues are past everything there is now, which may use
 * it too; at once where they already are. */
static void bury(d3d12_device *d, d3d12_grave grave) {
    grave.until = fx_rhi__d3d12_point_now(d);
    if (!d->recording && d->completed >= d->fence_value && fx_rhi__d3d12_done(d, D3D12_COMPUTE, d->compute.fence_value)) {
        lay_to_rest(d, &grave);
        return;
    }
    if (d->grave_count == d->grave_capacity) {
        uint32_t capacity = d->grave_capacity ? d->grave_capacity * 2 : 32;
        d3d12_grave *grown = realloc(d->graves, capacity * sizeof *grown);
        if (!grown) {
            /* No room to wait: wait now instead. */
            fx_rhi__d3d12_wait_idle(d);
            lay_to_rest(d, &grave);
            return;
        }
        d->graves = grown, d->grave_capacity = capacity;
    }
    d->graves[d->grave_count++] = grave;
}

void fx_rhi__d3d12_bury(d3d12_device *d, void *what) {
    if (what) bury(d, (d3d12_grave){.what = what});
}

/* A storage view is read by the lists that bound it: given back after them.
 * So is a table's part of the visible heaps. */
void fx_rhi__d3d12_bury_view(d3d12_device *d, uint32_t view) { bury(d, (d3d12_grave){.place = view}); }
void fx_rhi__d3d12_bury_span(d3d12_device *d, d3d12_spans *spans, uint32_t first) { bury(d, (d3d12_grave){.spans = spans, .place = first}); }

void fx_rhi__d3d12_barrier(d3d12_device *d, ID3D12Resource *resource, UINT subresource, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {resource, subresource, from, to}};
    ID3D12GraphicsCommandList_ResourceBarrier(d->list, 1, &b);
}

/* What shaders and builds wrote so far seen by what comes after: in one
 * resource, or (NULL) in all of them. */
void fx_rhi__d3d12_uav_barrier(d3d12_device *d, ID3D12Resource *resource) {
    D3D12_RESOURCE_BARRIER b = {.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV, .UAV = {resource}};
    ID3D12GraphicsCommandList_ResourceBarrier(d->list, 1, &b);
}

/* The state kept here is the one the GPU will find: lists run in order. */
void fx_rhi__d3d12_transition(d3d12_device *d, d3d12_texture *t, D3D12_RESOURCE_STATES to) {
    if (t->state == to) return;
    fx_rhi__d3d12_barrier(d, t->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, t->state, to);
    t->state = to;
}

/* A submit that failed part-way: its pass ended, its outside textures handed
 * back, what was recorded executed, so the states kept here stay true and the
 * list is closed for its Reset. */
void fx_rhi__d3d12_abandon(d3d12_device *d) {
    if (!d->recording) return;
    fx_rhi__d3d12_end_target(d);
    fx_rhi__d3d12_hand_back(d);
    fx_rhi__d3d12_execute(d);
}

fx_rhi_result fx_rhi__d3d12_committed_buffer(d3d12_device *d, D3D12_HEAP_TYPE heap, uint64_t size, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                             ID3D12Resource **out) {
    D3D12_HEAP_PROPERTIES hp = {heap, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, size ? size : 1, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags};
    HRESULT hr = ID3D12Device_CreateCommittedResource(d->device, &hp, D3D12_HEAP_FLAG_NONE, &rd, state, NULL, &fx_rhi_iid_d3d12_resource, (void **)out);
    return SUCCEEDED(hr) ? FX_RHI_OK : hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
}

fx_rhi_result fx_rhi__d3d12_mapped_upload(d3d12_device *d, uint64_t size, ID3D12Resource **out, uint8_t **mapped) {
    fx_rhi_result r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, out);
    if (r) return r;
    D3D12_RANGE none = {0, 0};
    if (FAILED(ID3D12Resource_Map(*out, 0, &none, (void **)mapped))) {
        D3D12_RELEASE(*out);
        return FX_RHI_FAILED;
    }
    return FX_RHI_OK;
}

/* Memory a copy in the open list reads: the slot's arena, which starts over
 * when the slot records again (the GPU is done with it by then), grown when
 * it is short; past ARENA_MOST, a buffer of its own released once read. One
 * at its most and full, or a buffer of its own staged already, hands the list
 * over and goes on in the next slot's, which waits for the GPU: so however
 * much is uploaded between two submits, no more than the slots' arenas and an
 * upload each are staged at once. Never in a pass: uploads are recorded
 * between submits. */
fx_rhi_result fx_rhi__d3d12_staging(d3d12_device *d, uint64_t size, uint64_t alignment, d3d12_staging *out) {
    d3d12_slot *slot = &d->slots[d->at];
    uint64_t offset = (slot->arena_used + alignment - 1) / alignment * alignment;
    if (slot->own || (offset + size > slot->arena_size && slot->arena_size == ARENA_MOST && slot->arena_used)) {
        fx_rhi_result r = fx_rhi__d3d12_execute(d);
        if (!r) r = fx_rhi__d3d12_begin_recording(d);
        if (r) return r;
        slot = &d->slots[d->at];
        offset = 0;
    }
    if (offset + size > slot->arena_size) {
        if (size > ARENA_MOST) {
            ID3D12Resource *own;
            uint8_t *mapped;
            fx_rhi_result r = fx_rhi__d3d12_mapped_upload(d, size, &own, &mapped);
            if (r) return r;
            fx_rhi__d3d12_bury(d, own);
            slot->own = true;
            *out = (d3d12_staging){own, 0, mapped};
            return FX_RHI_OK;
        }
        uint64_t grown = slot->arena_size ? slot->arena_size : D3D12_ARENA;
        while (grown < size) grown *= 2;
        if (slot->arena_size && grown == slot->arena_size) grown *= 2;
        if (grown > ARENA_MOST) grown = ARENA_MOST;
        ID3D12Resource *arena;
        uint8_t *mapped;
        fx_rhi_result r = fx_rhi__d3d12_mapped_upload(d, grown, &arena, &mapped);
        if (r) return r;
        /* The open list may read the old one still. */
        fx_rhi__d3d12_bury(d, slot->arena);
        slot->arena = arena, slot->arena_mapped = mapped, slot->arena_size = grown, slot->arena_used = 0;
        offset = 0;
    }
    slot->arena_used = offset + size;
    *out = (d3d12_staging){slot->arena, offset, slot->arena_mapped + offset};
    return FX_RHI_OK;
}

/* The kept buffer a readback lands in, grown to size. */
fx_rhi_result fx_rhi__d3d12_land(d3d12_device *d, uint64_t size) {
    if (size <= d->landing_size) return FX_RHI_OK;
    ID3D12Resource *landing;
    fx_rhi_result r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, size, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, &landing);
    if (r) return r;
    fx_rhi__d3d12_bury(d, d->landing);
    d->landing = landing, d->landing_size = size;
    return FX_RHI_OK;
}
