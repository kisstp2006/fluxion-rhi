/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening a device, what it can do, and its clock. */
#include "fluxion_rhi_d3d11.h"

/* What a format must do for a texture of each shape to be made in it: what
 * keeps a volume of depth out, as the depth-stencil format has no TEXTURE3D. */
static const UINT dimension_needs[] = {
    [FX_RHI_D2] = D3D11_FORMAT_SUPPORT_TEXTURE2D,
    [FX_RHI_CUBE] = D3D11_FORMAT_SUPPORT_TEXTURE2D | D3D11_FORMAT_SUPPORT_TEXTURECUBE,
    [FX_RHI_D3] = D3D11_FORMAT_SUPPORT_TEXTURE3D,
    [FX_RHI_D2_ARRAY] = D3D11_FORMAT_SUPPORT_TEXTURE2D,
};

bool fx_rhi__d3d11_dimension_ok(const d3d11_probe *probe, fx_rhi_dimension dimension) {
    UINT need = dimension_needs[dimension];
    return (probe->srv & need) == need && (probe->target & need) == need;
}

/* A claim is only made from a bit the runtime set. A format that can only be
 * Loaded, not Sampled, is not offered; a multisampled colour target only
 * where it can be resolved; GenerateMips where the texture can be both a
 * shader resource and a render target; storage where a typed view of it can
 * be written. */
fx_rhi_format_support fx_rhi__d3d11_support(fx_rhi_format format, const d3d11_probe *probe) {
    fx_rhi_format_support s = {0};
    if (!fx_rhi_d3d_format_of(format)) return s;
    const fx_rhi_format_info *info = fx_rhi_format_describe(format);
    UINT srv = probe->srv, target = probe->target;
    bool sampled = (srv & D3D11_FORMAT_SUPPORT_TEXTURE2D) && (srv & D3D11_FORMAT_SUPPORT_SHADER_SAMPLE);
    bool renders = (target & D3D11_FORMAT_SUPPORT_TEXTURE2D) &&
                   (target & (info->depth ? D3D11_FORMAT_SUPPORT_DEPTH_STENCIL : D3D11_FORMAT_SUPPORT_RENDER_TARGET));
    if (sampled) s.flags |= FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE;
    if (renders) s.flags |= FX_RHI_FORMAT_RENDER_TARGET;
    if (renders && !info->depth && (target & D3D11_FORMAT_SUPPORT_BLENDABLE)) s.flags |= FX_RHI_FORMAT_BLENDABLE;
    if (sampled && renders && !info->depth && !fx_rhi_format_is_compressed(format) && (target & D3D11_FORMAT_SUPPORT_MIP_AUTOGEN))
        s.flags |= FX_RHI_FORMAT_GENERATE_MIPS;
    if (!info->depth && !fx_rhi_format_is_compressed(format) && (srv & D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW)) s.flags |= FX_RHI_FORMAT_STORAGE;
    if (!sampled && !renders) return s;
    s.sample_counts = 1;
    UINT resolvable = D3D11_FORMAT_SUPPORT_MULTISAMPLE_RENDERTARGET | D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE;
    if (renders && (info->depth || (target & resolvable) == resolvable)) s.sample_counts |= probe->multisample;
    for (uint32_t d = 0; d < 4; d++) {
        UINT need = dimension_needs[d];
        if ((srv & need) == need && (!renders || (target & need) == need)) s.dimensions |= (uint8_t)(1u << d);
    }
    return s;
}

static d3d11_probe probe_format(ID3D11Device *device, fx_rhi_format format) {
    d3d11_probe p = {0};
    const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of(format);
    if (!n) return p;
    if (FAILED(ID3D11Device_CheckFormatSupport(device, n->srv, &p.srv))) p.srv = 0;
    /* A plain format is asked once: its views are the same format. */
    if (n->target == n->srv) p.target = p.srv;
    else if (FAILED(ID3D11Device_CheckFormatSupport(device, n->target, &p.target))) p.target = 0;
    for (uint32_t log2 = 1; log2 <= 5; log2++) {
        UINT levels = 0;
        if (SUCCEEDED(ID3D11Device_CheckMultisampleQualityLevels(device, n->target, 1u << log2, &levels)) && levels) p.multisample |= (uint8_t)(1u << log2);
    }
    return p;
}

/* Feature level 11.0's promises, and 11.1's room for more unordered access
 * views: storage textures sit after the storage buffers, at u8 on. Compute
 * shaders, indirect draws and dispatches are 11.0's; a draw count, mesh
 * shaders, bindless tables and a second queue are not 11's at all. */
static void compute_caps(d3d11_device *d) {
    fx_rhi_caps *c = &d->caps;
    bool wide = d->level >= D3D_FEATURE_LEVEL_11_1;
    d->uav_slots = wide ? D3D11_STORAGE_SLOTS : FX_RHI_MAX_STORAGE_BUFFERS;
    c->limits = (fx_rhi_limits){
        .max_texture_2d = D3D11_REQ_TEXTURE2D_U_OR_V_DIMENSION,
        .max_texture_3d = D3D11_REQ_TEXTURE3D_U_V_OR_W_DIMENSION,
        .max_texture_cube = D3D11_REQ_TEXTURECUBE_DIMENSION,
        .max_texture_layers = D3D11_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION,
        .max_anisotropy = D3D11_MAX_MAXANISOTROPY,
        .max_color_attachments = D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT,
        .uniform_offset_alignment = FX_RHI_D3D_UNIFORM_ALIGNMENT,
        .storage_offset_alignment = FX_RHI_D3D_STORAGE_ALIGNMENT,
        .max_storage_buffers = FX_RHI_MAX_STORAGE_BUFFERS,
        .max_storage_textures = wide ? FX_RHI_MAX_STORAGE_TEXTURES : 0,
        .max_dispatch = D3D11_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION,
    };
    c->features = FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | (d->timed ? FX_RHI_FEATURE_TIMESTAMPS : 0) |
                  FX_RHI_FEATURE_COMPUTE | FX_RHI_FEATURE_INDIRECT | FX_RHI_FEATURE_HDR |
                  (fx_rhi__d3d11_opens_shared(d) ? FX_RHI_FEATURE_OPENS_SHARED : 0);
    for (uint32_t f = 0; f < FX_RHI_FORMAT_COUNT; f++) {
        d->probes[f] = probe_format(d->device, (fx_rhi_format)f);
        c->formats[f] = fx_rhi__d3d11_support((fx_rhi_format)f, &d->probes[f]);
    }
}

/* The debug layer is an optional Windows feature: asked for and missing, the
 * device comes without it. */
static bool device_on(d3d11_device *d, IDXGIAdapter1 *adapter, uint32_t driver, bool debug) {
    static const uint32_t levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    uint32_t flags = FX_D3D11_CREATE_BGRA_SUPPORT, level;
    void *device, *context;
    if (debug && FX_D3D_SUCCEEDED(fx_d3d_d3d11_create_device(&d->lib, adapter, driver, flags | FX_D3D11_CREATE_DEBUG, levels, 2, &device, &context, &level)))
        return d->device = device, d->context = context, d->level = level, true;
    if (FX_D3D_FAILED(fx_d3d_d3d11_create_device(&d->lib, adapter, driver, flags, levels, 2, &device, &context, &level))) return false;
    d->device = device, d->context = context, d->level = level;
    return true;
}

/* All the queries a frame's timings take, or none. */
static void make_stamps(d3d11_device *d) {
    D3D11_QUERY_DESC stamp = {D3D11_QUERY_TIMESTAMP, 0}, disjoint = {D3D11_QUERY_TIMESTAMP_DISJOINT, 0};
    bool ok = true;
    for (uint32_t i = 0; ok && i < FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS; i++) ok = SUCCEEDED(ID3D11Device_CreateQuery(d->device, &stamp, &d->stamps[i]));
    for (uint32_t i = 0; ok && i < FX_RHI_TIMING_SETS; i++) ok = SUCCEEDED(ID3D11Device_CreateQuery(d->device, &disjoint, &d->disjoint[i]));
    d->timed = ok;
}

static void release_stamps(d3d11_device *d) {
    for (uint32_t i = 0; i < FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS; i++) D3D11_RELEASE(d->stamps[i]);
    for (uint32_t i = 0; i < FX_RHI_TIMING_SETS; i++) D3D11_RELEASE(d->disjoint[i]);
}

static void close_device(void *impl) {
    d3d11_device *d = impl;
    if (d->context) {
        ID3D11DeviceContext_ClearState(d->context);
        ID3D11DeviceContext_Flush(d->context);
    }
    release_stamps(d);
    for (uint32_t stage = 0; stage < 2; stage++)
        for (uint32_t i = 0; i < D3D11_UNIFORM_SLOTS; i++) D3D11_RELEASE(d->range_buffers[stage][i]);
    D3D11_RELEASE(d->dxgi_device);
    if (d->waiting) CloseHandle(d->waiting);
    D3D11_RELEASE(d->context1);
    D3D11_RELEASE(d->context);
    /* An outside image's owner may outlive this device and then keeps Direct3D's
     * alive: its library stays loaded for the owner's last release. */
    bool gone = !d->device || !ID3D11Device_Release(d->device);
    fx_rhi_hlsl_close(&d->hlsl);
    if (gone) fx_d3d_d3d11_unload(&d->lib);
    fx_rhi_dxgi_close(&d->dxgi);
    free(d);
}

static const GUID iid_dxgi_device = {0x54ec77fa, 0x1377, 0x44e6, {0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c}};
static const GUID iid_dxgi_device2 = {0x05008617, 0xfbfd, 0x4051, {0xa7, 0x90, 0x14, 0x48, 0x84, 0xb4, 0xf6, 0xa9}};

/* The LUID of the card the device runs on, asked of its DXGI device; 0 if it says none. */
static uint64_t adapter_luid(ID3D11Device *device) {
    IDXGIDevice *dxgi_device = NULL;
    IDXGIAdapter *adapter = NULL;
    uint64_t luid = 0;
    DXGI_ADAPTER_DESC desc;
    if (SUCCEEDED(ID3D11Device_QueryInterface(device, &iid_dxgi_device, (void **)&dxgi_device)) && SUCCEEDED(IDXGIDevice_GetAdapter(dxgi_device, &adapter)) &&
        SUCCEEDED(IDXGIAdapter_GetDesc(adapter, &desc)))
        luid = (uint64_t)(uint32_t)desc.AdapterLuid.HighPart << 32 | desc.AdapterLuid.LowPart;
    D3D11_RELEASE(adapter);
    D3D11_RELEASE(dxgi_device);
    return luid;
}

static bool native(void *impl, fx_rhi_native_device *out) {
    d3d11_device *d = impl;
    *out = (fx_rhi_native_device){.device = (uintptr_t)d->device, .adapter_luid = adapter_luid(d->device)};
    return true;
}

static bool memory_of(void *impl, fx_rhi_memory *out) {
    d3d11_device *d = impl;
    return fx_rhi_dxgi_memory(&d->dxgi, adapter_luid(d->device), out);
}

static bool lost(void *impl) { return FAILED(ID3D11Device_GetDeviceRemovedReason(((d3d11_device *)impl)->device)); }

static const char *fault(void *impl) {
    d3d11_device *d = impl;
    HRESULT reason = ID3D11Device_GetDeviceRemovedReason(d->device);
    fx_rhi_memory left;
    if (!d->fault[0] && FAILED(reason)) fx_rhi_d3d_tell_stopped(reason, memory_of(d, &left) ? &left : NULL, d->fault, sizeof d->fault);
    return d->fault;
}

static int64_t native_format(void *impl, fx_rhi_format format) {
    (void)impl;
    const fx_rhi_d3d_format *named = fx_rhi_d3d_format_of(format);
    return named ? named->target : 0;
}

static uintptr_t texture_native(void *impl, void *texture) {
    (void)impl;
    return (uintptr_t)((d3d11_texture *)texture)->resource;
}

static const char *renderer(void *impl) { return ((d3d11_device *)impl)->renderer; }
static void caps(void *impl, fx_rhi_caps *out) { *out = ((d3d11_device *)impl)->caps; }

/* The set being recorded closed, and the newest the GPU has answered for
 * read without waiting. A clock that changed speed on the way says nothing. */
static bool timings(void *impl, fx_rhi_timings *out) {
    d3d11_device *d = impl;
    ID3D11DeviceContext *ctx = d->context;
    uint32_t closed = fx_rhi_timing_close(&d->timing);
    if (closed != FX_RHI_TIMING_NONE) ID3D11DeviceContext_End(ctx, (ID3D11Asynchronous *)d->disjoint[closed]);
    uint32_t order[FX_RHI_TIMING_SETS], n = fx_rhi_timing_oldest_first(&d->timing, order);
    bool found = false;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t set = order[i], kept = d->timing.kept[set];
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock;
        if (ID3D11DeviceContext_GetData(ctx, (ID3D11Asynchronous *)d->disjoint[set], &clock, sizeof clock, D3D11_ASYNC_GETDATA_DONOTFLUSH) != S_OK) break;
        uint64_t ticks[FX_RHI_MAX_TIMESTAMPS] = {0};
        bool done = true;
        for (uint32_t m = 0; done && m < FX_RHI_MAX_TIMESTAMPS; m++) {
            if (!(kept >> m & 1)) continue;
            ID3D11Asynchronous *q = (ID3D11Asynchronous *)d->stamps[fx_rhi_timing_base(set) + m];
            done = ID3D11DeviceContext_GetData(ctx, q, &ticks[m], sizeof ticks[m], D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK;
        }
        if (!done) break;
        uint32_t since = fx_rhi_timing_read(&d->timing, set);
        if (clock.Disjoint || !clock.Frequency) continue;
        fx_rhi_timings_of_ticks(out, ticks, kept, 1e9 / (double)clock.Frequency, since);
        found = true;
    }
    return found;
}

/* The context's commands go to the GPU now: the driver keeps them otherwise
 * until something waits on them or it has enough. */
static fx_rhi_result flush(void *impl) {
    ID3D11DeviceContext_Flush(((d3d11_device *)impl)->context);
    return FX_RHI_OK;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps,
    .create_buffer = fx_rhi__d3d11_create_buffer,
    .destroy_buffer = fx_rhi__d3d11_destroy_buffer,
    .update_buffer = fx_rhi__d3d11_update_buffer,
    .create_texture = fx_rhi__d3d11_create_texture,
    /* The device is free threaded; only the context, which data goes through, is one thread's. */
    .allocate_texture = fx_rhi__d3d11_create_texture,
    .buffers_on_any_thread = true,
    .destroy_texture = fx_rhi__d3d11_destroy_texture,
    .write_texture = fx_rhi__d3d11_write_texture,
    .read_texture = fx_rhi__d3d11_read_texture,
    .create_sampler = fx_rhi__d3d11_create_sampler,
    .destroy_sampler = fx_rhi__d3d11_destroy_sampler,
    .create_shader = fx_rhi__d3d11_create_shader,
    .destroy_shader = fx_rhi__d3d11_destroy_shader,
    .create_pipeline = fx_rhi__d3d11_create_pipeline,
    .destroy_pipeline = fx_rhi__d3d11_destroy_pipeline,
    .create_surface = fx_rhi__d3d11_create_surface,
    .destroy_surface = fx_rhi__d3d11_destroy_surface,
    .resize_surface = fx_rhi__d3d11_resize_surface,
    .surface_size = fx_rhi__d3d11_surface_size,
    .present = fx_rhi__d3d11_present,
    .submit = fx_rhi__d3d11_submit,
    .memory = memory_of,
    .fault = fault,
    .lost = lost,
    .timings = timings,
    .read_buffer = fx_rhi__d3d11_read_buffer,
    .read_later = fx_rhi__d3d11_read_later,
    .take_later = fx_rhi__d3d11_take_later,
    .drop_later = fx_rhi__d3d11_drop_later,
    .create_compute_pipeline = fx_rhi__d3d11_create_compute_pipeline,
    .color_spaces = fx_rhi__d3d11_color_spaces,
    .set_color_space = fx_rhi__d3d11_set_color_space,
    .surface_format = fx_rhi__d3d11_surface_format,
    .native = native,
    .native_format = native_format,
    .texture_native = texture_native,
    .wrap_texture = fx_rhi__d3d11_wrap_texture,
    .open_shared_texture = fx_rhi__d3d11_open_shared_texture,
    .open_shared_fence = fx_rhi__d3d11_open_shared_fence,
    .destroy_shared_fence = fx_rhi__d3d11_destroy_shared_fence,
    .signal_shared_fence = fx_rhi__d3d11_signal_shared_fence,
    .shared_fence_value = fx_rhi__d3d11_shared_fence_value,
    .flush = flush,
};

fx_rhi_result fx_rhi__d3d11_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **out) {
    d3d11_device *d = calloc(1, sizeof *d);
    if (!d) return FX_RHI_OUT_OF_MEMORY;
    if (fx_rhi_dxgi_open(&d->dxgi, desc->debug)) {
        free(d);
        return FX_RHI_NO_DEVICE;
    }
    if (FX_D3D_FAILED(fx_d3d_d3d11_load(&d->lib))) {
        fx_rhi_dxgi_close(&d->dxgi);
        free(d);
        return FX_RHI_NO_DEVICE;
    }
    IDXGIAdapter1 *preferred = desc->software ? NULL : desc->adapter_luid ? fx_rhi_dxgi_by_luid(&d->dxgi, desc->adapter_luid) : fx_rhi_dxgi_preferred(&d->dxgi, desc->adapter);
    if (desc->adapter_luid && !preferred) {
        close_device(d);
        return FX_RHI_NO_DEVICE;
    }
    uint32_t driver = desc->software ? FX_D3D_DRIVER_WARP : preferred ? FX_D3D_DRIVER_UNKNOWN : FX_D3D_DRIVER_HARDWARE;
    bool made = device_on(d, preferred, driver, desc->debug) || (preferred && !desc->adapter_luid && device_on(d, NULL, FX_D3D_DRIVER_HARDWARE, desc->debug));
    if (made) fx_rhi_dxgi_name(&d->dxgi, preferred, desc->software, d->renderer);
    D3D11_RELEASE(preferred);
    if (!made) {
        close_device(d);
        return FX_RHI_NO_DEVICE;
    }
    d->debug = desc->debug;
    d->patience = fx_rhi__patience_of(desc->software);
    if (desc->teller) d->teller = *desc->teller;
    d->waiting = CreateEventA(NULL, FALSE, FALSE, NULL);
    if (!d->waiting || FAILED(ID3D11Device_QueryInterface(d->device, &iid_dxgi_device2, (void **)&d->dxgi_device))) d->dxgi_device = NULL;
    if (FAILED(ID3D11DeviceContext_QueryInterface(d->context, &fx_rhi_iid_context1, (void **)&d->context1))) d->context1 = NULL;
    fx_rhi_hlsl_init(&d->hlsl, desc);
    make_stamps(d);
    compute_caps(d);
    *impl = d;
    *out = &vtable;
    return FX_RHI_OK;
}
