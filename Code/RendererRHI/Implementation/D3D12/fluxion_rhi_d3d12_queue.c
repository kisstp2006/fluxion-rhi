/* SPDX-License-Identifier: BSL-1.0 */
/* Recording and waiting, what every submit, upload and readback is built
 * from; what is released once the GPU is done with it; the fixed heaps'
 * free lists; staging memory. */
#include "fluxion_rhi_d3d12.h"

enum { ARENA_MOST = 16 << 20 }; /* larger uploads have a staging buffer of their own */

/* The next slot, once the GPU is done with what was recorded there last. */
fx_rhi_result fx_rhi__d3d12_begin_recording(d3d12_device *d) {
    d->at = (d->at + 1) % D3D12_SLOTS;
    d3d12_slot *slot = &d->slots[d->at];
    fx_rhi_result r = fx_rhi__d3d12_wait_for(d, slot->value);
    if (r) return r;
    fx_rhi__d3d12_collect(d);
    if (FAILED(ID3D12CommandAllocator_Reset(slot->allocator)) || FAILED(ID3D12GraphicsCommandList_Reset(d->list, slot->allocator, NULL)))
        return FX_RHI_FAILED;
    d->recording = true;
    d->ring_srv_used = d->ring_sampler_used = 0;
    d->lists = 0;
    slot->arena_used = 0;
    ID3D12GraphicsCommandList_SetGraphicsRootSignature(d->list, d->root);
    ID3D12DescriptorHeap *heaps[2] = {d->ring_srv_heap, d->ring_sampler_heap};
    ID3D12GraphicsCommandList_SetDescriptorHeaps(d->list, 2, heaps);
    return FX_RHI_OK;
}

/* Close, execute and signal the next value, without waiting for it. */
fx_rhi_result fx_rhi__d3d12_execute(d3d12_device *d) {
    d->recording = false;
    if (FAILED(ID3D12GraphicsCommandList_Close(d->list))) return FX_RHI_FAILED;
    ID3D12CommandList *lists[1] = {(ID3D12CommandList *)d->list};
    ID3D12CommandQueue_ExecuteCommandLists(d->queue, 1, lists);
    if (FAILED(ID3D12CommandQueue_Signal(d->queue, d->fence, ++d->fence_value))) return FX_RHI_FAILED;
    d->slots[d->at].value = d->fence_value;
    if (d->debug && FAILED(ID3D12Device_GetDeviceRemovedReason(d->device))) return FX_RHI_DEVICE_LOST;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_flush(d3d12_device *d) { return d->recording ? fx_rhi__d3d12_execute(d) : FX_RHI_OK; }

/* Until the GPU reaches value, sleeping rather than spinning. */
fx_rhi_result fx_rhi__d3d12_wait_for(d3d12_device *d, uint64_t value) {
    if (value <= d->completed) return FX_RHI_OK;
    d->completed = ID3D12Fence_GetCompletedValue(d->fence);
    if (value <= d->completed) return FX_RHI_OK;
    if (FAILED(ID3D12Fence_SetEventOnCompletion(d->fence, value, NULL))) return FX_RHI_DEVICE_LOST;
    if (value > d->completed) d->completed = value;
    return FX_RHI_OK;
}

/* Everything so far done, a present's own work too: what a swap chain's
 * buffers need before they are let go. */
void fx_rhi__d3d12_wait_idle(d3d12_device *d) {
    fx_rhi__d3d12_flush(d);
    if (FAILED(ID3D12CommandQueue_Signal(d->queue, d->fence, ++d->fence_value))) return;
    fx_rhi__d3d12_wait_for(d, d->fence_value);
    fx_rhi__d3d12_collect(d);
}

void fx_rhi__d3d12_collect(d3d12_device *d) {
    uint64_t now = ID3D12Fence_GetCompletedValue(d->fence);
    if (now > d->completed) d->completed = now;
    for (uint32_t i = 0; i < d->grave_count;) {
        if (d->graves[i].value > d->completed) {
            i++;
            continue;
        }
        IUnknown_Release(d->graves[i].what);
        d->graves[i] = d->graves[--d->grave_count];
    }
}

/* Released once the GPU is past everything executed so far and the open
 * list, which may use it too; at once where it already is. */
void fx_rhi__d3d12_bury(d3d12_device *d, void *what) {
    if (!what) return;
    if (!d->recording && d->completed >= d->fence_value) {
        IUnknown_Release((IUnknown *)what);
        return;
    }
    if (d->grave_count == d->grave_capacity) {
        uint32_t capacity = d->grave_capacity ? d->grave_capacity * 2 : 32;
        d3d12_grave *grown = realloc(d->graves, capacity * sizeof *grown);
        if (!grown) {
            /* No room to wait: wait now instead. */
            fx_rhi__d3d12_wait_idle(d);
            IUnknown_Release((IUnknown *)what);
            return;
        }
        d->graves = grown, d->grave_capacity = capacity;
    }
    d->graves[d->grave_count++] = (d3d12_grave){d->recording ? d->fence_value + 1 : d->fence_value, what};
}

void fx_rhi__d3d12_barrier(d3d12_device *d, ID3D12Resource *resource, UINT subresource, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, .Transition = {resource, subresource, from, to}};
    ID3D12GraphicsCommandList_ResourceBarrier(d->list, 1, &b);
}

/* The state kept here is the one the GPU will find: lists run in order. */
void fx_rhi__d3d12_transition(d3d12_device *d, d3d12_texture *t, D3D12_RESOURCE_STATES to) {
    if (t->state == to) return;
    fx_rhi__d3d12_barrier(d, t->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, t->state, to);
    t->state = to;
}

/* A submit that failed part-way: its pass ended, what was recorded executed,
 * so the states kept here stay true and the list is closed for its Reset. */
void fx_rhi__d3d12_abandon(d3d12_device *d) {
    if (!d->recording) return;
    fx_rhi__d3d12_end_target(d);
    fx_rhi__d3d12_execute(d);
}

fx_rhi_result fx_rhi__d3d12_committed_buffer(d3d12_device *d, D3D12_HEAP_TYPE heap, uint64_t size, D3D12_RESOURCE_STATES state, ID3D12Resource **out) {
    D3D12_HEAP_PROPERTIES hp = {heap, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    D3D12_RESOURCE_DESC rd = {D3D12_RESOURCE_DIMENSION_BUFFER, 0, size ? size : 1, 1, 1, 1, DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE};
    HRESULT hr = ID3D12Device_CreateCommittedResource(d->device, &hp, D3D12_HEAP_FLAG_NONE, &rd, state, NULL, &fx_rhi_iid_d3d12_resource, (void **)out);
    return SUCCEEDED(hr) ? FX_RHI_OK : hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
}

fx_rhi_result fx_rhi__d3d12_mapped_upload(d3d12_device *d, uint64_t size, ID3D12Resource **out, uint8_t **mapped) {
    fx_rhi_result r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_UPLOAD, size, D3D12_RESOURCE_STATE_GENERIC_READ, out);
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
 * it is short; past ARENA_MOST, a buffer of its own released once read. */
fx_rhi_result fx_rhi__d3d12_staging(d3d12_device *d, uint64_t size, uint64_t alignment, d3d12_staging *out) {
    d3d12_slot *slot = &d->slots[d->at];
    uint64_t offset = (slot->arena_used + alignment - 1) / alignment * alignment;
    if (offset + size > slot->arena_size) {
        if (size > ARENA_MOST) {
            ID3D12Resource *own;
            uint8_t *mapped;
            fx_rhi_result r = fx_rhi__d3d12_mapped_upload(d, size, &own, &mapped);
            if (r) return r;
            fx_rhi__d3d12_bury(d, own);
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

bool fx_rhi__d3d12_take(d3d12_slots *slots, uint32_t *index) {
    if (slots->free_count) return *index = slots->free[--slots->free_count], true;
    if (slots->next >= slots->limit) return false;
    *index = slots->next++;
    return true;
}

void fx_rhi__d3d12_give(d3d12_slots *slots, uint32_t index) { slots->free[slots->free_count++] = index; }
