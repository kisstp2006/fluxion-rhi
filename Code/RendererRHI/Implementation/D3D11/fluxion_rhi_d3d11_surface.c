/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A window's swap chain and its back buffer. */
#include "fluxion_rhi_d3d11.h"

static fx_rhi_result attach_back_buffer(d3d11_device *d, d3d11_surface *s) {
    if (FAILED(IDXGISwapChain1_GetBuffer(s->chain, 0, &fx_rhi_iid_texture2d, (void **)&s->back_buffer))) return FX_RHI_FAILED;
    if (FAILED(ID3D11Device_CreateRenderTargetView(d->device, (ID3D11Resource *)s->back_buffer, NULL, &s->rtv))) {
        D3D11_RELEASE(s->back_buffer);
        s->back_buffer = NULL;
        return FX_RHI_FAILED;
    }
    D3D11_TEXTURE2D_DESC td;
    ID3D11Texture2D_GetDesc(s->back_buffer, &td);
    s->width = td.Width, s->height = td.Height;
    return FX_RHI_OK;
}

/* A back buffer still bound to the output stays alive however often its view
 * is released, and a flip chain then waits at exit for buffers the compositor
 * cannot have back: the context lets go first. */
static void let_go(d3d11_device *d, d3d11_surface *s) {
    ID3D11DeviceContext_ClearState(d->context);
    ID3D11DeviceContext_Flush(d->context);
    D3D11_RELEASE(s->rtv);
    D3D11_RELEASE(s->back_buffer);
    s->rtv = NULL, s->back_buffer = NULL;
}

fx_rhi_result fx_rhi__d3d11_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    d3d11_device *d = impl;
    d3d11_surface *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = fx_rhi_dxgi_swap_chain(&d->dxgi, (IUnknown *)d->device, desc->native_window, desc->width, desc->height, &s->chain, &s->flags);
    if (!r) r = attach_back_buffer(d, s);
    if (r) {
        D3D11_RELEASE(s->chain);
        free(s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d11_destroy_surface(void *impl, void *native) {
    d3d11_surface *s = native;
    let_go(impl, s);
    D3D11_RELEASE(s->chain);
    free(s);
}

fx_rhi_result fx_rhi__d3d11_resize_surface(void *impl, void *native, uint32_t width, uint32_t height) {
    d3d11_surface *s = native;
    let_go(impl, s);
    fx_rhi_result r = fx_rhi_dxgi_result(IDXGISwapChain1_ResizeBuffers(s->chain, 0, width, height, DXGI_FORMAT_UNKNOWN, s->flags));
    return r ? r : attach_back_buffer(impl, s);
}

void fx_rhi__d3d11_surface_size(void *impl, void *native, uint32_t size[2]) {
    (void)impl;
    const d3d11_surface *s = native;
    size[0] = s->width, size[1] = s->height;
}

fx_rhi_result fx_rhi__d3d11_present(void *impl, void *native, fx_rhi_present_mode mode) {
    (void)impl;
    const d3d11_surface *s = native;
    return fx_rhi_dxgi_present(s->chain, s->flags, mode);
}

uint32_t fx_rhi__d3d11_color_spaces(void *impl, void *native) {
    (void)impl;
    return fx_rhi_dxgi_color_spaces(((d3d11_surface *)native)->chain);
}

fx_rhi_result fx_rhi__d3d11_set_color_space(void *impl, void *native, fx_rhi_color_space space) {
    d3d11_surface *s = native;
    let_go(impl, s);
    fx_rhi_result r = fx_rhi_dxgi_set_color_space(s->chain, s->flags, space);
    if (r != FX_RHI_FAILED) s->space = r ? FX_RHI_COLOR_SPACE_SRGB : space;
    fx_rhi_result attached = attach_back_buffer(impl, s);
    return r ? r : attached;
}

fx_rhi_format fx_rhi__d3d11_surface_format(void *impl, void *native) {
    (void)impl;
    return fx_rhi_dxgi_surface_format(((d3d11_surface *)native)->space);
}
