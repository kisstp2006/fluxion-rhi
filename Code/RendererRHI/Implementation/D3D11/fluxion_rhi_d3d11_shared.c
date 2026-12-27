/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Pictures and fences another program shares, opened: Direct3D 11.4, which
 * Windows has had since 2017. They are made on Direct3D 12. */
#include "fluxion_rhi_d3d11.h"
#include <d3d11_4.h>

static const GUID iid_device1 = {0xa04bfb29, 0x08ef, 0x43d6, {0xa4, 0x9c, 0xa9, 0xbd, 0xbd, 0xcb, 0xe6, 0x86}};
static const GUID iid_device5 = {0x8ffde202, 0xa0e7, 0x45df, {0x9e, 0x01, 0xe8, 0x37, 0x80, 0x1b, 0x5e, 0xa0}};
static const GUID iid_context4 = {0x917600da, 0xf58c, 0x4c33, {0x98, 0xd8, 0x3e, 0x15, 0xb3, 0x90, 0xfa, 0x24}};
static const GUID iid_fence = {0xaffde9d1, 0x1df7, 0x4bb7, {0x8a, 0x34, 0x0f, 0x46, 0x25, 0x1d, 0xab, 0x80}};

bool fx_rhi__d3d11_opens_shared(const d3d11_device *d) {
    ID3D11Device5 *device = NULL;
    ID3D11DeviceContext4 *context = NULL;
    bool opens = SUCCEEDED(ID3D11Device_QueryInterface(d->device, &iid_device5, (void **)&device)) &&
                 SUCCEEDED(ID3D11DeviceContext_QueryInterface(d->context, &iid_context4, (void **)&context));
    D3D11_RELEASE(context);
    D3D11_RELEASE(device);
    return opens;
}

fx_rhi_result fx_rhi__d3d11_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native) {
    d3d11_device *d = impl;
    ID3D11Device1 *device = NULL;
    ID3D11Texture2D *image = NULL;
    if (FAILED(ID3D11Device_QueryInterface(d->device, &iid_device1, (void **)&device))) return FX_RHI_UNSUPPORTED;
    HRESULT hr = ID3D11Device1_OpenSharedResource1(device, (HANDLE)handle, &fx_rhi_iid_texture2d, (void **)&image);
    D3D11_RELEASE(device);
    if (FAILED(hr)) return FX_RHI_FAILED;
    D3D11_TEXTURE2D_DESC td;
    ID3D11Texture2D_GetDesc(image, &td);
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(desc->format);
    fx_rhi_outside_texture_desc outside = {.image = (uintptr_t)image, .texture = *desc};
    fx_rhi_result r = n && td.Format == n->target ? fx_rhi__d3d11_wrap_texture(d, &outside, native) : FX_RHI_INVALID_ARGUMENT;
    D3D11_RELEASE(image); /* the texture has a reference of its own */
    return r;
}

/* ---- Fences ------------------------------------------------------------- */

typedef struct d3d11_shared_fence {
    ID3D11Fence *fence;
    ID3D11DeviceContext4 *context; /* what signals it */
} d3d11_shared_fence;

fx_rhi_result fx_rhi__d3d11_open_shared_fence(void *impl, uintptr_t handle, void **native) {
    d3d11_device *d = impl;
    d3d11_shared_fence *kept = calloc(1, sizeof *kept);
    if (!kept) return FX_RHI_OUT_OF_MEMORY;
    ID3D11Device5 *device = NULL;
    bool opened = SUCCEEDED(ID3D11Device_QueryInterface(d->device, &iid_device5, (void **)&device)) &&
                  SUCCEEDED(ID3D11Device5_OpenSharedFence(device, (HANDLE)handle, &iid_fence, (void **)&kept->fence)) &&
                  SUCCEEDED(ID3D11DeviceContext_QueryInterface(d->context, &iid_context4, (void **)&kept->context));
    D3D11_RELEASE(device);
    if (!opened) {
        fx_rhi__d3d11_destroy_shared_fence(d, kept);
        return FX_RHI_FAILED;
    }
    *native = kept;
    return FX_RHI_OK;
}

/* The runtime keeps what the context has yet to signal. */
void fx_rhi__d3d11_destroy_shared_fence(void *impl, void *native) {
    (void)impl;
    d3d11_shared_fence *kept = native;
    D3D11_RELEASE(kept->context);
    D3D11_RELEASE(kept->fence);
    free(kept);
}

/* Flushed, or the driver keeps the signal back until it has more to do. */
fx_rhi_result fx_rhi__d3d11_signal_shared_fence(void *impl, void *native, uint64_t value) {
    d3d11_device *d = impl;
    d3d11_shared_fence *kept = native;
    HRESULT hr = ID3D11DeviceContext4_Signal(kept->context, kept->fence, value);
    ID3D11DeviceContext_Flush((ID3D11DeviceContext *)kept->context);
    return FAILED(hr) || FAILED(ID3D11Device_GetDeviceRemovedReason(d->device)) ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
}

uint64_t fx_rhi__d3d11_shared_fence_value(void *impl, void *native) {
    (void)impl;
    return ID3D11Fence_GetCompletedValue(((d3d11_shared_fence *)native)->fence);
}
