/* SPDX-License-Identifier: BSL-1.0 */
/* Opening a device: the queue, the slots, the one root signature, the
 * heaps; what it can do; its clock. */
#include "fluxion_rhi_d3d12.h"

#include <float.h>

UINT fx_rhi__d3d12_format_bits(ID3D12Device *device, DXGI_FORMAT format) {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT q = {format, 0, 0};
    return SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_FORMAT_SUPPORT, &q, sizeof q)) ? (UINT)q.Support1 : 0;
}

static bool takes_samples(ID3D12Device *device, DXGI_FORMAT format, UINT count) {
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q = {format, count, D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE, 0};
    return SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof q)) && q.NumQualityLevels;
}

/* What the driver says of each format, asked once. A depth format is read
 * through a view of another, and asked about as that. Several samples only
 * where they can be drawn into, and a colour one resolved. */
static void compute_caps(d3d12_device *d) {
    fx_rhi_caps *c = &d->caps;
    c->limits = (fx_rhi_limits){16384, 2048, 16384, 2048, 16, FX_RHI_MAX_COLOR_ATTACHMENTS, FX_RHI_D3D_UNIFORM_ALIGNMENT};
    c->features = FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | (d->query_heap ? FX_RHI_FEATURE_TIMESTAMPS : 0);
    for (uint32_t f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of((fx_rhi_format)f);
        if (!n) continue;
        const fx_rhi_format_info *info = fx_rhi_format_describe((fx_rhi_format)f);
        UINT bits = fx_rhi__d3d12_format_bits(d->device, n->target);
        if (!(bits & D3D12_FORMAT_SUPPORT1_TEXTURE2D)) continue;
        fx_rhi_format_support *s = &c->formats[f];
        uint8_t cube = bits & D3D12_FORMAT_SUPPORT1_TEXTURECUBE ? 1 << FX_RHI_CUBE : 0;
        if (fx_rhi_format_is_compressed((fx_rhi_format)f)) {
            if (!(bits & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE)) continue;
            *s = (fx_rhi_format_support){FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE, 1, 1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | cube, 0};
            continue;
        }
        bool depth = info->depth;
        bool drawn = bits & (depth ? D3D12_FORMAT_SUPPORT1_DEPTH_STENCIL : D3D12_FORMAT_SUPPORT1_RENDER_TARGET);
        bool resolvable = depth || (bits & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RESOLVE);
        s->sample_counts = 1;
        if (drawn && (bits & D3D12_FORMAT_SUPPORT1_MULTISAMPLE_RENDERTARGET) && resolvable)
            for (UINT count = 2; count <= 8; count *= 2)
                if (takes_samples(d->device, n->target, count)) s->sample_counts |= (uint8_t)count;
        UINT read = depth ? fx_rhi__d3d12_format_bits(d->device, n->srv) : bits;
        if (read & (D3D12_FORMAT_SUPPORT1_SHADER_LOAD | D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE)) s->flags |= FX_RHI_FORMAT_SAMPLED;
        if (read & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE) s->flags |= FX_RHI_FORMAT_FILTERABLE;
        if (drawn) s->flags |= FX_RHI_FORMAT_RENDER_TARGET;
        if (!depth && (bits & D3D12_FORMAT_SUPPORT1_BLENDABLE)) s->flags |= FX_RHI_FORMAT_BLENDABLE;
        /* Each level drawn from the one above, filtered. */
        if (!depth && drawn && (bits & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE)) s->flags |= FX_RHI_FORMAT_GENERATE_MIPS;
        s->dimensions = depth ? 1 << FX_RHI_D2
                              : (uint8_t)(1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | cube | (bits & D3D12_FORMAT_SUPPORT1_TEXTURE3D ? 1 << FX_RHI_D3 : 0));
    }
}

static ID3D12DescriptorHeap *make_heap(d3d12_device *d, D3D12_DESCRIPTOR_HEAP_TYPE type, UINT count, bool visible) {
    D3D12_DESCRIPTOR_HEAP_DESC desc = {type, count, visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ID3D12DescriptorHeap *heap = NULL;
    return SUCCEEDED(ID3D12Device_CreateDescriptorHeap(d->device, &desc, &fx_rhi_iid_d3d12_heap, (void **)&heap)) ? heap : NULL;
}

static bool make_slots(d3d12_slots *s, uint32_t first, uint32_t limit) {
    s->next = first, s->limit = limit;
    return (s->free = malloc(limit * sizeof *s->free)) != NULL;
}

/* A root CBV a uniform slot, one table of textures, one of samplers, every
 * stage seeing all of them. */
static bool make_root(d3d12_device *d) {
    D3D12_DESCRIPTOR_RANGE textures = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_TEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE samplers = {D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_TEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_ROOT_PARAMETER params[D3D12_UNIFORM_SLOTS + 2];
    for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++)
        params[i] = (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV, .Descriptor = {i, 0}, .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL};
    params[D3D12_ROOT_TEXTURES] = (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, .DescriptorTable = {1, &textures}};
    params[D3D12_ROOT_SAMPLERS] = (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, .DescriptorTable = {1, &samplers}};
    D3D12_ROOT_SIGNATURE_DESC desc = {D3D12_UNIFORM_SLOTS + 2, params, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    PFN_D3D12_SERIALIZE_ROOT_SIGNATURE serialize = (PFN_D3D12_SERIALIZE_ROOT_SIGNATURE)(void *)d->lib.D3D12SerializeRootSignature;
    ID3DBlob *blob = NULL, *errors = NULL;
    if (!serialize || FAILED(serialize(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors))) {
        D3D12_RELEASE(errors);
        return false;
    }
    D3D12_RELEASE(errors);
    HRESULT hr = ID3D12Device_CreateRootSignature(d->device, 0, fx_d3d_blob_data(blob), fx_d3d_blob_size(blob), &fx_rhi_iid_d3d12_root_signature, (void **)&d->root);
    D3D12_RELEASE(blob);
    return SUCCEEDED(hr);
}

static bool make_heaps(d3d12_device *d) {
    if (!(d->srv_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_SRV_DESCRIPTORS, false)) ||
        !(d->sampler_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_SAMPLER_DESCRIPTORS, false)) ||
        !(d->rtv_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_RTV_DESCRIPTORS, false)) ||
        !(d->dsv_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DSV_DESCRIPTORS, false)) ||
        !(d->ring_srv_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_RING_SRVS * D3D12_SLOTS, true)) ||
        !(d->ring_sampler_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_RING_SAMPLERS * D3D12_SLOTS, true)))
        return false;
    d->srv_step = ID3D12Device_GetDescriptorHandleIncrementSize(d->device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    d->sampler_step = ID3D12Device_GetDescriptorHandleIncrementSize(d->device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    d->rtv_step = ID3D12Device_GetDescriptorHandleIncrementSize(d->device, D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    d->dsv_step = ID3D12Device_GetDescriptorHandleIncrementSize(d->device, D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    /* Asked once: a call each time a handle is wanted otherwise. */
    d->srv_start = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->srv_heap);
    d->sampler_start = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->sampler_heap);
    d->rtv_start = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->rtv_heap);
    d->dsv_start = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->dsv_heap);
    d->ring_srv_cpu = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->ring_srv_heap);
    d->ring_sampler_cpu = ID3D12DescriptorHeap_GetCPUDescriptorHandleForHeapStart(d->ring_sampler_heap);
    d->ring_srv_gpu = ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(d->ring_srv_heap);
    d->ring_sampler_gpu = ID3D12DescriptorHeap_GetGPUDescriptorHandleForHeapStart(d->ring_sampler_heap);

    /* What an empty slot reads: a null view samples as zero, as an unbound
     * one does on Direct3D 11; a plain sampler is always a valid one. */
    D3D12_SHADER_RESOURCE_VIEW_DESC null_view = {DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, .Texture2D = {0, 1, 0, 0}};
    ID3D12Device_CreateShaderResourceView(d->device, NULL, &null_view, d->srv_start);
    D3D12_SAMPLER_DESC plain = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, {0, 0, 0, 0}, 0, 0};
    ID3D12Device_CreateSampler(d->device, &plain, d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step));
    plain.MaxLOD = FLT_MAX;
    ID3D12Device_CreateSampler(d->device, &plain, d3d12_at(d->sampler_start, D3D12_MIP_SAMPLER, d->sampler_step));
    return make_slots(&d->srv_slots, D3D12_FIRST_SRV, D3D12_SRV_DESCRIPTORS) && make_slots(&d->sampler_slots, D3D12_FIRST_SAMPLER, D3D12_SAMPLER_DESCRIPTORS) &&
           make_slots(&d->rtv_slots, D3D12_FIRST_RTV, D3D12_RTV_DESCRIPTORS) && make_slots(&d->dsv_slots, D3D12_FIRST_DSV, D3D12_DSV_DESCRIPTORS);
}

/* Best-effort: a queue that keeps no time is timed by nothing. */
static void make_clock(d3d12_device *d) {
    UINT64 frequency = 0;
    if (FAILED(ID3D12CommandQueue_GetTimestampFrequency(d->queue, &frequency)) || !frequency) return;
    UINT count = FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS;
    D3D12_QUERY_HEAP_DESC desc = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, count, 0};
    if (FAILED(ID3D12Device_CreateQueryHeap(d->device, &desc, &fx_rhi_iid_d3d12_query_heap, (void **)&d->query_heap))) return;
    if (fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, count * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST, &d->query_landing)) {
        D3D12_RELEASE(d->query_heap);
        d->query_heap = NULL;
        return;
    }
    d->ns_per_tick = 1e9 / (double)frequency;
}

static void close_device(void *impl) {
    d3d12_device *d = impl;
    if (d->queue && d->fence) fx_rhi__d3d12_wait_idle(d);
    for (uint32_t i = 0; i < d->grave_count; i++) IUnknown_Release(d->graves[i].what);
    free(d->graves);
    free(d->used);
    for (uint32_t i = 0; i < D3D12_SLOTS; i++) {
        D3D12_RELEASE(d->slots[i].allocator);
        D3D12_RELEASE(d->slots[i].arena);
    }
    for (uint32_t f = 0; f < FX_RHI_FORMAT_COUNT; f++) D3D12_RELEASE(d->mip_pipelines[f][0]), D3D12_RELEASE(d->mip_pipelines[f][1]);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_vertex);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_pixel);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_layered);
    D3D12_RELEASE(d->landing);
    D3D12_RELEASE(d->query_heap);
    D3D12_RELEASE(d->query_landing);
    D3D12_RELEASE(d->ring_sampler_heap);
    D3D12_RELEASE(d->ring_srv_heap);
    D3D12_RELEASE(d->dsv_heap);
    D3D12_RELEASE(d->rtv_heap);
    D3D12_RELEASE(d->sampler_heap);
    D3D12_RELEASE(d->srv_heap);
    D3D12_RELEASE(d->root);
    D3D12_RELEASE(d->fence);
    D3D12_RELEASE(d->list);
    D3D12_RELEASE(d->queue);
    D3D12_RELEASE(d->device);
    free(d->srv_slots.free);
    free(d->sampler_slots.free);
    free(d->rtv_slots.free);
    free(d->dsv_slots.free);
    fx_rhi_hlsl_close(&d->hlsl);
    fx_d3d_d3d12_unload(&d->lib);
    fx_rhi_dxgi_close(&d->dxgi);
    free(d);
}

static const char *renderer(void *impl) { return ((d3d12_device *)impl)->renderer; }
static void caps(void *impl, fx_rhi_caps *out) { *out = ((d3d12_device *)impl)->caps; }

/* The set being recorded closed, its marks copied where the CPU reads them
 * by a list executed now, and the newest copy that is done read without
 * waiting. Runs of marks are copied in one call each. */
static bool timings(void *impl, fx_rhi_timings *out) {
    d3d12_device *d = impl;
    uint32_t closed = fx_rhi_timing_close(&d->timing);
    if (closed != FX_RHI_TIMING_NONE) {
        if (!d->recording && fx_rhi__d3d12_begin_recording(d)) return false;
        uint32_t kept = d->timing.kept[closed], base = fx_rhi_timing_base(closed);
        for (uint32_t m = 0; m < FX_RHI_MAX_TIMESTAMPS;) {
            if (!(kept >> m & 1)) {
                m++;
                continue;
            }
            uint32_t run = m;
            while (run < FX_RHI_MAX_TIMESTAMPS && (kept >> run & 1)) run++;
            ID3D12GraphicsCommandList_ResolveQueryData(d->list, d->query_heap, D3D12_QUERY_TYPE_TIMESTAMP, base + m, run - m, d->query_landing,
                                                       (uint64_t)(base + m) * sizeof(uint64_t));
            m = run;
        }
        if (fx_rhi__d3d12_execute(d)) return false;
        d->timing_done[closed] = d->fence_value;
    }
    uint64_t now = ID3D12Fence_GetCompletedValue(d->fence);
    if (now > d->completed) d->completed = now;
    uint32_t order[FX_RHI_TIMING_SETS], n = fx_rhi_timing_oldest_first(&d->timing, order);
    bool found = false;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t set = order[i];
        if (d->timing_done[set] > d->completed) break;
        SIZE_T from = (SIZE_T)fx_rhi_timing_base(set) * sizeof(uint64_t);
        D3D12_RANGE range = {from, from + FX_RHI_MAX_TIMESTAMPS * sizeof(uint64_t)}, none = {0, 0};
        uint8_t *mapped;
        if (FAILED(ID3D12Resource_Map(d->query_landing, 0, &range, (void **)&mapped))) break;
        uint64_t ticks[FX_RHI_MAX_TIMESTAMPS];
        memcpy(ticks, mapped + from, sizeof ticks);
        ID3D12Resource_Unmap(d->query_landing, 0, &none);
        fx_rhi_timing_read(&d->timing, set);
        fx_rhi_timings_of_ticks(out, ticks, d->timing.kept[set], d->ns_per_tick);
        found = true;
    }
    return found;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps,
    .create_buffer = fx_rhi__d3d12_create_buffer,
    .destroy_buffer = fx_rhi__d3d12_destroy_buffer,
    .update_buffer = fx_rhi__d3d12_update_buffer,
    .create_texture = fx_rhi__d3d12_create_texture,
    .destroy_texture = fx_rhi__d3d12_destroy_texture,
    .write_texture = fx_rhi__d3d12_write_texture,
    .read_texture = fx_rhi__d3d12_read_texture,
    .create_sampler = fx_rhi__d3d12_create_sampler,
    .destroy_sampler = fx_rhi__d3d12_destroy_sampler,
    .create_shader = fx_rhi__d3d12_create_shader,
    .destroy_shader = fx_rhi__d3d12_destroy_shader,
    .create_pipeline = fx_rhi__d3d12_create_pipeline,
    .destroy_pipeline = fx_rhi__d3d12_destroy_pipeline,
    .create_surface = fx_rhi__d3d12_create_surface,
    .destroy_surface = fx_rhi__d3d12_destroy_surface,
    .resize_surface = fx_rhi__d3d12_resize_surface,
    .surface_size = fx_rhi__d3d12_surface_size,
    .present = fx_rhi__d3d12_present,
    .submit = fx_rhi__d3d12_submit,
    .timings = timings,
};

/* The fastest card where a machine has two, or WARP; the default where the
 * chosen one makes no device. */
static bool make_device(d3d12_device *d, bool software) {
    void *adapter = NULL;
    if (software) {
        if (FX_D3D_FAILED(fx_d3d_dxgi_warp_adapter(d->dxgi.factory, &adapter))) return false;
    } else {
        adapter = fx_rhi_dxgi_preferred(&d->dxgi);
    }
    void *device = NULL;
    fx_d3d_hresult hr = fx_d3d_d3d12_create_device(&d->lib, adapter, D3D_FEATURE_LEVEL_11_0, &device);
    if (FX_D3D_FAILED(hr) && !software && adapter) {
        fx_d3d_release(adapter);
        adapter = NULL;
        hr = fx_d3d_d3d12_create_device(&d->lib, NULL, D3D_FEATURE_LEVEL_11_0, &device);
    }
    if (FX_D3D_SUCCEEDED(hr)) fx_rhi_dxgi_name(&d->dxgi, adapter, software, d->renderer);
    fx_d3d_release(adapter);
    d->device = device;
    return FX_D3D_SUCCEEDED(hr);
}

static bool make_queue(d3d12_device *d) {
    void *queue;
    if (FX_D3D_FAILED(fx_d3d_d3d12_create_queue(d->device, FX_D3D12_QUEUE_DIRECT, 0, 0, &queue))) return false;
    d->queue = queue;
    for (uint32_t i = 0; i < D3D12_SLOTS; i++)
        if (FAILED(ID3D12Device_CreateCommandAllocator(d->device, D3D12_COMMAND_LIST_TYPE_DIRECT, &fx_rhi_iid_d3d12_allocator, (void **)&d->slots[i].allocator)))
            return false;
    /* A list is made recording, and closed before its first execute. */
    if (FAILED(ID3D12Device_CreateCommandList(d->device, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, d->slots[0].allocator, NULL, &fx_rhi_iid_d3d12_list, (void **)&d->list)) ||
        FAILED(ID3D12GraphicsCommandList_Close(d->list)))
        return false;
    return SUCCEEDED(ID3D12Device_CreateFence(d->device, 0, D3D12_FENCE_FLAG_NONE, &fx_rhi_iid_d3d12_fence, (void **)&d->fence));
}

fx_rhi_result fx_rhi__d3d12_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **out) {
    d3d12_device *d = calloc(1, sizeof *d);
    if (!d) return FX_RHI_OUT_OF_MEMORY;
    if (fx_rhi_dxgi_open(&d->dxgi, desc->debug)) return free(d), FX_RHI_NO_DEVICE;
    if (FX_D3D_FAILED(fx_d3d_d3d12_load(&d->lib))) {
        fx_rhi_dxgi_close(&d->dxgi);
        return free(d), FX_RHI_NO_DEVICE;
    }
    /* Before any device, or it is not given it. Graphics Tools is a
     * developer's machine's, not every machine's. */
    if (desc->debug) fx_d3d_d3d12_enable_debug_layer(&d->lib);
    fx_rhi_hlsl_init(&d->hlsl, desc);
    d->debug = desc->debug;
    if (!make_device(d, desc->software) || !make_queue(d) || !make_root(d) || !make_heaps(d)) {
        close_device(d);
        return FX_RHI_NO_DEVICE;
    }
    make_clock(d);
    compute_caps(d);
    *impl = d;
    *out = &vtable;
    return FX_RHI_OK;
}
