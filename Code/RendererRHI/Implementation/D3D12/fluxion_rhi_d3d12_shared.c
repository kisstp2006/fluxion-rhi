/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Pictures and fences shared with another program.
 *
 * A shared picture may be used by both programs' queues at once, so it is made
 * for simultaneous access: it waits in the common state, every use promotes
 * or moves it from there, and its pixels are never compressed in a way that
 * only one of the devices would know. */
#include "fluxion_rhi_d3d12.h"

/* A handle without a name to something of this device, or none where none is asked for. */
static bool share(d3d12_device *d, void *what, uintptr_t *handle) {
    HANDLE made = NULL;
    if (!handle) return true;
    if (FAILED(ID3D12Device_CreateSharedHandle(d->device, (ID3D12DeviceChild *)what, NULL, GENERIC_ALL, NULL, &made))) return false;
    *handle = (uintptr_t)made;
    return true;
}

fx_rhi_result fx_rhi__d3d12_create_shared_texture(void *impl, const fx_rhi_texture_desc *desc, void **native, uintptr_t *handle) {
    d3d12_device *d = impl;
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(desc->format);
    if (!n) return FX_RHI_UNSUPPORTED;
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT, D3D12_CPU_PAGE_PROPERTY_UNKNOWN, D3D12_MEMORY_POOL_UNKNOWN, 1, 1};
    /* Open to being drawn into whatever this device does with it: Direct3D 11 opens no other. */
    D3D12_RESOURCE_DESC rd = {D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, desc->width, desc->height, 1, 1, n->target, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                              D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS};
    D3D12_CLEAR_VALUE clear = {.Format = n->target};
    memcpy(clear.Color, desc->clear_color, sizeof clear.Color);
    ID3D12Resource *resource = NULL;
    HRESULT hr = ID3D12Device_CreateCommittedResource(d->device, &hp, D3D12_HEAP_FLAG_SHARED, &rd, D3D12_RESOURCE_STATE_COMMON, &clear,
                                                      &fx_rhi_iid_d3d12_resource, (void **)&resource);
    if (FAILED(hr)) return hr == E_OUTOFMEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED;
    fx_rhi__d3d12_name(d, resource, desc->label);
    fx_rhi_result r = fx_rhi__d3d12_adopt(d, resource, desc, D3D12_RESOURCE_STATE_COMMON, native);
    if (!r && !share(d, resource, handle)) {
        fx_rhi__d3d12_destroy_texture(d, *native);
        *native = NULL, r = FX_RHI_FAILED;
    }
    ID3D12Resource_Release(resource); /* the texture has a reference of its own */
    return r;
}

fx_rhi_result fx_rhi__d3d12_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native) {
    d3d12_device *d = impl;
    ID3D12Resource *resource = NULL;
    if (FAILED(ID3D12Device_OpenSharedHandle(d->device, (HANDLE)handle, &fx_rhi_iid_d3d12_resource, (void **)&resource))) return FX_RHI_FAILED;
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(desc->format);
    D3D12_RESOURCE_DESC rd = ID3D12Resource_GetDesc(resource);
    bool fits = (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS) && (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) && n && rd.Format == n->target;
    fx_rhi_result r = fits ? fx_rhi__d3d12_adopt(d, resource, desc, D3D12_RESOURCE_STATE_COMMON, native) : FX_RHI_INVALID_ARGUMENT;
    ID3D12Resource_Release(resource);
    return r;
}

/* ---- Fences ------------------------------------------------------------- */

typedef struct d3d12_shared_fence {
    ID3D12Fence *fence;
    uint64_t signalled; /* the last value this device's queue was told to signal */
} d3d12_shared_fence;

static fx_rhi_result keep_fence(ID3D12Fence *fence, void **native) {
    d3d12_shared_fence *kept = calloc(1, sizeof *kept);
    if (!kept) {
        ID3D12Fence_Release(fence);
        return FX_RHI_OUT_OF_MEMORY;
    }
    kept->fence = fence;
    *native = kept;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_create_shared_fence(void *impl, void **native, uintptr_t *handle) {
    d3d12_device *d = impl;
    ID3D12Fence *fence = NULL;
    if (FAILED(ID3D12Device_CreateFence(d->device, 0, D3D12_FENCE_FLAG_SHARED, &fx_rhi_iid_d3d12_fence, (void **)&fence))) return FX_RHI_FAILED;
    if (!share(d, fence, handle)) {
        ID3D12Fence_Release(fence);
        return FX_RHI_FAILED;
    }
    return keep_fence(fence, native);
}

fx_rhi_result fx_rhi__d3d12_open_shared_fence(void *impl, uintptr_t handle, void **native) {
    d3d12_device *d = impl;
    ID3D12Fence *fence = NULL;
    if (FAILED(ID3D12Device_OpenSharedHandle(d->device, (HANDLE)handle, &fx_rhi_iid_d3d12_fence, (void **)&fence))) return FX_RHI_FAILED;
    return keep_fence(fence, native);
}

/* The queue holds no reference to a fence it has yet to signal. */
void fx_rhi__d3d12_destroy_shared_fence(void *impl, void *native) {
    d3d12_shared_fence *kept = native;
    if (ID3D12Fence_GetCompletedValue(kept->fence) < kept->signalled) fx_rhi__d3d12_wait_idle(impl);
    ID3D12Fence_Release(kept->fence);
    free(kept);
}

/* A device that has stopped takes the signal without a word, and whoever
 * shows its pictures presents nothing that would say so: it is asked. */
fx_rhi_result fx_rhi__d3d12_signal_shared_fence(void *impl, void *native, uint64_t value) {
    d3d12_device *d = impl;
    d3d12_shared_fence *kept = native;
    fx_rhi_result r = fx_rhi__d3d12_flush(d);
    if (r) return r;
    if (FAILED(ID3D12CommandQueue_Signal(d->queue, kept->fence, value)) || FAILED(ID3D12Device_GetDeviceRemovedReason(d->device))) return FX_RHI_DEVICE_LOST;
    kept->signalled = value;
    return FX_RHI_OK;
}

uint64_t fx_rhi__d3d12_shared_fence_value(void *impl, void *native) {
    (void)impl;
    return ID3D12Fence_GetCompletedValue(((d3d12_shared_fence *)native)->fence);
}
