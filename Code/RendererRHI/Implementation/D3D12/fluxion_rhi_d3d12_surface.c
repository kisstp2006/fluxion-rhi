/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A window's swap chain on the queue, its back buffers and their views,
 * which live in the device's RTV heap. */
#include "fluxion_rhi_d3d12.h"

/* DXGI's own word that the device is lost, kept. That nothing is left to wait
 * for it does not say: a wait sees that for itself. */
static fx_rhi_result heard(d3d12_device *d, fx_rhi_result r) {
    if (r == FX_RHI_DEVICE_LOST) d->lost = true;
    return r;
}

static fx_rhi_result attach_back_buffers(d3d12_device *d, d3d12_surface *s) {
    for (UINT i = 0; i < FX_RHI_BACK_BUFFERS; i++) {
        if (FAILED(IDXGISwapChain3_GetBuffer(s->chain, i, &fx_rhi_iid_d3d12_resource, (void **)&s->back_buffers[i]))) return FX_RHI_FAILED;
        ID3D12Device_CreateRenderTargetView(d->device, s->back_buffers[i], NULL, s->rtvs[i]);
    }
    DXGI_SWAP_CHAIN_DESC1 sd;
    if (FAILED(IDXGISwapChain3_GetDesc1(s->chain, &sd))) return FX_RHI_FAILED;
    s->width = sd.Width, s->height = sd.Height;
    return FX_RHI_OK;
}

/* A swap chain's buffers go only once nothing, a present's own work too,
 * uses them. */
static void let_go(d3d12_device *d, d3d12_surface *s) {
    fx_rhi__d3d12_wait_idle(d);
    for (uint32_t i = 0; i < FX_RHI_BACK_BUFFERS; i++) D3D12_RELEASE(s->back_buffers[i]), s->back_buffers[i] = NULL;
}

static void release_surface(d3d12_device *d, d3d12_surface *s) {
    let_go(d, s);
    for (uint32_t i = 0; i < FX_RHI_BACK_BUFFERS; i++)
        if (s->rtv_index[i] >= 0) fx_rhi__give(&d->rtv_slots, (uint32_t)s->rtv_index[i]);
    D3D12_RELEASE(s->chain);
    free(s);
}

fx_rhi_result fx_rhi__d3d12_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    d3d12_device *d = impl;
    d3d12_surface *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    for (uint32_t i = 0; i < FX_RHI_BACK_BUFFERS; i++) s->rtv_index[i] = -1;
    IDXGISwapChain1 *chain = NULL;
    fx_rhi_result r = fx_rhi_dxgi_swap_chain(&d->dxgi, (IUnknown *)d->queue, desc->native_window, desc->width, desc->height, &chain, &s->flags);
    if (!r && FAILED(IDXGISwapChain1_QueryInterface(chain, &fx_rhi_iid_swap_chain3, (void **)&s->chain))) r = FX_RHI_FAILED;
    D3D12_RELEASE(chain);
    for (uint32_t i = 0; i < FX_RHI_BACK_BUFFERS && !r; i++) {
        uint32_t index;
        if (!fx_rhi__take(&d->rtv_slots, &index)) r = FX_RHI_OUT_OF_MEMORY;
        else s->rtv_index[i] = (int32_t)index, s->rtvs[i] = d3d12_at(d->rtv_start, index, d->rtv_step);
    }
    if (!r) r = attach_back_buffers(d, s);
    if (r) {
        release_surface(d, s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_surface(void *impl, void *native) { release_surface(impl, native); }

fx_rhi_result fx_rhi__d3d12_resize_surface(void *impl, void *native, uint32_t width, uint32_t height) {
    d3d12_surface *s = native;
    let_go(impl, s);
    fx_rhi_result r = heard(impl, fx_rhi_dxgi_result(IDXGISwapChain3_ResizeBuffers(s->chain, 0, width, height, DXGI_FORMAT_UNKNOWN, s->flags)));
    return r ? r : attach_back_buffers(impl, s);
}

void fx_rhi__d3d12_surface_size(void *impl, void *native, uint32_t size[2]) {
    (void)impl;
    const d3d12_surface *s = native;
    size[0] = s->width, size[1] = s->height;
}

/* The pipeline library is kept once enough frames go by with no new
 * pipeline: a program is often stopped without being closed. */
void fx_rhi__d3d12_frame_shown(d3d12_device *d) {
    if (!d->pipelines_unsaved || ++d->quiet_frames < D3D12_QUIET_FRAMES) return;
    d->quiet_frames = 0;
    fx_rhi__d3d12_save_library(d);
}

/* What was recorded for the frame goes first: a present is queued behind it. */
fx_rhi_result fx_rhi__d3d12_present(void *impl, void *native, fx_rhi_present_mode mode) {
    d3d12_device *d = impl;
    d3d12_surface *s = native;
    fx_rhi__d3d12_frame_shown(d);
    fx_rhi_result r = fx_rhi__d3d12_flush(d);
    return r ? r : heard(d, fx_rhi_dxgi_present((IDXGISwapChain1 *)s->chain, s->flags, mode));
}

uint32_t fx_rhi__d3d12_color_spaces(void *impl, void *native) {
    (void)impl;
    return fx_rhi_dxgi_color_spaces((IDXGISwapChain1 *)((d3d12_surface *)native)->chain);
}

/* The buffers let go, remade in the space's format, and their views again;
 * back in sRGB where the display turns the space down after all. */
fx_rhi_result fx_rhi__d3d12_set_color_space(void *impl, void *native, fx_rhi_color_space space) {
    d3d12_surface *s = native;
    let_go(impl, s);
    fx_rhi_result r = heard(impl, fx_rhi_dxgi_set_color_space((IDXGISwapChain1 *)s->chain, s->flags, space));
    if (r != FX_RHI_FAILED) s->space = r ? FX_RHI_COLOR_SPACE_SRGB : space;
    fx_rhi_result attached = attach_back_buffers(impl, s);
    return r ? r : attached;
}

fx_rhi_format fx_rhi__d3d12_surface_format(void *impl, void *native) {
    (void)impl;
    return fx_rhi_dxgi_surface_format(((d3d12_surface *)native)->space);
}
