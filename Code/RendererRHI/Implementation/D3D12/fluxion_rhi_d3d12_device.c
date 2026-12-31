/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening a device: the queues, the slots, the one root signature, the
 * heaps, the pipeline library; what it can do; its clock. */
#include "fluxion_rhi_d3d12.h"

#include <float.h>
#include <limits.h>

UINT fx_rhi__d3d12_format_bits(ID3D12Device *device, DXGI_FORMAT format) {
    D3D12_FEATURE_DATA_FORMAT_SUPPORT q = {format, 0, 0};
    return SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_FORMAT_SUPPORT, &q, sizeof q)) ? (UINT)q.Support1 : 0;
}

static bool takes_samples(ID3D12Device *device, DXGI_FORMAT format, UINT count) {
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q = {format, count, D3D12_MULTISAMPLE_QUALITY_LEVELS_FLAG_NONE, 0};
    return SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof q)) && q.NumQualityLevels;
}

/* A device that only compiles has no list to draw them with. */
static bool takes_mesh_shaders(const d3d12_device *d) { return d->device2 && (d->list6 || !d->graphics_list); }

/* What the driver says of each format, asked once. A depth format is read
 * through a view of another, and asked about as that. Several samples only
 * where they can be drawn into, and a colour one resolved. */
static void compute_caps(d3d12_device *d) {
    fx_rhi_caps *c = &d->caps;
    bool tiered = d->tier >= D3D12_RESOURCE_BINDING_TIER_2;
    c->limits = (fx_rhi_limits){
        .max_texture_2d = 16384,
        .max_texture_3d = 2048,
        .max_texture_cube = 16384,
        .max_texture_layers = 2048,
        .max_anisotropy = 16,
        .max_color_attachments = FX_RHI_MAX_COLOR_ATTACHMENTS,
        .uniform_offset_alignment = FX_RHI_D3D_UNIFORM_ALIGNMENT,
        .storage_offset_alignment = FX_RHI_D3D_STORAGE_ALIGNMENT,
        .max_storage_buffers = D3D12_STORAGE_BUFFERS,
        .max_storage_textures = tiered ? D3D12_STORAGE_TEXTURES : 0,
        .max_dispatch = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION,
        .max_bindless_textures = tiered ? D3D12_BINDLESS_TEXTURES : 0,
        .max_bindless_samplers = tiered ? D3D12_BINDLESS_SAMPLERS : 0,
        .shading_rate_tile = d->rate_tile,
        .shading_rates = d->rates,
    };
    c->features = FX_RHI_FEATURE_OPENS_SHARED | FX_RHI_FEATURE_MAKES_SHARED |
                  FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | (d->query_heap ? FX_RHI_FEATURE_TIMESTAMPS : 0) |
                  FX_RHI_FEATURE_COMPUTE | FX_RHI_FEATURE_GRAPHICS_STORAGE | FX_RHI_FEATURE_INDIRECT | FX_RHI_FEATURE_INDIRECT_COUNT |
                  FX_RHI_FEATURE_HDR | (tiered ? FX_RHI_FEATURE_BINDLESS : 0) | (takes_mesh_shaders(d) ? FX_RHI_FEATURE_MESH_SHADERS : 0) |
                  (d->compute.queue ? FX_RHI_FEATURE_ASYNC_COMPUTE : 0) | (d->keeps_pipelines ? FX_RHI_FEATURE_PIPELINE_CACHE : 0) |
                  (d->upscaler ? FX_RHI_FEATURE_UPSCALE : 0) | (d->rays.device ? FX_RHI_FEATURE_RAY_STRUCTURES : 0) |
                  (d->rays.queries ? FX_RHI_FEATURE_RAY_QUERIES : 0) | (d->list5 ? FX_RHI_FEATURE_SHADING_RATE : 0);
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
        if (!depth && (bits & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW)) s->flags |= FX_RHI_FORMAT_STORAGE;
        s->dimensions = depth ? 1 << FX_RHI_D2
                              : (uint8_t)(1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | cube | (bits & D3D12_FORMAT_SUPPORT1_TEXTURE3D ? 1 << FX_RHI_D3 : 0));
    }
}

static ID3D12DescriptorHeap *make_heap(d3d12_device *d, D3D12_DESCRIPTOR_HEAP_TYPE type, UINT count, bool visible) {
    D3D12_DESCRIPTOR_HEAP_DESC desc = {type, count, visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0};
    ID3D12DescriptorHeap *heap = NULL;
    return SUCCEEDED(ID3D12Device_CreateDescriptorHeap(d->device, &desc, &fx_rhi_iid_d3d12_heap, (void **)&heap)) ? heap : NULL;
}

static D3D12_ROOT_PARAMETER table_of(const D3D12_DESCRIPTOR_RANGE *range) {
    return (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, .DescriptorTable = {1, range}};
}

/* A root CBV a uniform slot, a table of textures, one of samplers, a table
 * of one raw view a storage buffer (a root UAV has no size for a shader to
 * ask); with a binding tier of 2, a table of storage textures and the
 * bindless tables, unbounded, in space 1; where shaders trace rays, a root
 * SRV of the scene they trace, in a space of its own. Every stage sees all
 * of them. */
static bool make_root(d3d12_device *d) {
    D3D12_DESCRIPTOR_RANGE textures = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_TEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE samplers = {D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, D3D12_TEXTURE_SLOTS, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE images = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, D3D12_STORAGE_TEXTURES, D3D12_STORAGE_BUFFERS, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE bindless_textures = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT_MAX, 0, 1, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE bindless_samplers = {D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, UINT_MAX, 0, 1, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND};
    D3D12_DESCRIPTOR_RANGE storage[D3D12_STORAGE_BUFFERS];
    D3D12_ROOT_PARAMETER params[D3D12_ROOT_WITH_RAYS];
    for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++)
        params[i] = (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV, .Descriptor = {i, 0}, .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL};
    for (UINT i = 0; i < D3D12_STORAGE_BUFFERS; i++) {
        storage[i] = (D3D12_DESCRIPTOR_RANGE){D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, i, 0, 0};
        params[D3D12_ROOT_STORAGE + i] = table_of(&storage[i]);
    }
    params[D3D12_ROOT_TEXTURES] = table_of(&textures);
    params[D3D12_ROOT_SAMPLERS] = table_of(&samplers);
    params[D3D12_ROOT_IMAGES] = table_of(&images);
    params[D3D12_ROOT_BINDLESS_TEXTURES] = table_of(&bindless_textures);
    params[D3D12_ROOT_BINDLESS_SAMPLERS] = table_of(&bindless_samplers);
    params[D3D12_ROOT_RAY_SCENE] = (D3D12_ROOT_PARAMETER){.ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV, .Descriptor = {0, D3D12_RAY_SPACE},
                                                          .ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL};
    UINT count = d->rays.queries ? D3D12_ROOT_WITH_RAYS : d->tier >= D3D12_RESOURCE_BINDING_TIER_2 ? D3D12_ROOT_PARAMETERS : D3D12_ROOT_TIER1;
    D3D12_ROOT_SIGNATURE_DESC desc = {count, params, 0, NULL, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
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
        !(d->ring_srv_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_VISIBLE_SRVS, true)) ||
        !(d->ring_sampler_heap = make_heap(d, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_VISIBLE_SAMPLERS, true)))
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
    /* And an empty storage texture slot, in the table every list sets where
     * nothing is bound. */
    D3D12_UNORDERED_ACCESS_VIEW_DESC null_image = {DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_UAV_DIMENSION_TEXTURE2D, .Texture2D = {0, 0}};
    D3D12_CPU_DESCRIPTOR_HANDLE null_uav = d3d12_at(d->srv_start, D3D12_NULL_UAV, d->srv_step);
    ID3D12Device_CreateUnorderedAccessView(d->device, NULL, NULL, &null_image, null_uav);
    for (uint32_t i = 0; i < D3D12_STORAGE_TEXTURES; i++)
        ID3D12Device_CopyDescriptorsSimple(d->device, 1, d3d12_at(d->ring_srv_cpu, D3D12_NULL_IMAGES + i, d->srv_step), null_uav,
                                           D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    /* And an empty storage buffer slot: a raw view of nothing, its length 0. */
    D3D12_UNORDERED_ACCESS_VIEW_DESC null_storage = {DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER, .Buffer = {.Flags = D3D12_BUFFER_UAV_FLAG_RAW}};
    ID3D12Device_CreateUnorderedAccessView(d->device, NULL, NULL, &null_storage, d3d12_at(d->ring_srv_cpu, D3D12_NULL_STORAGE, d->srv_step));
    d->bindless_textures.limit = D3D12_BINDLESS_TEXTURES, d->bindless_samplers.limit = D3D12_BINDLESS_SAMPLERS;
    D3D12_SAMPLER_DESC plain = {D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                D3D12_TEXTURE_ADDRESS_MODE_CLAMP, 0, 1, D3D12_COMPARISON_FUNC_NEVER, {0, 0, 0, 0}, 0, 0};
    ID3D12Device_CreateSampler(d->device, &plain, d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step));
    plain.MaxLOD = FLT_MAX;
    ID3D12Device_CreateSampler(d->device, &plain, d3d12_at(d->sampler_start, D3D12_MIP_SAMPLER, d->sampler_step));
    return fx_rhi__make_slots(&d->srv_slots, D3D12_FIRST_SRV, D3D12_SRV_DESCRIPTORS) &&
           fx_rhi__make_slots(&d->sampler_slots, D3D12_FIRST_SAMPLER, D3D12_SAMPLER_DESCRIPTORS) &&
           fx_rhi__make_slots(&d->rtv_slots, D3D12_FIRST_RTV, D3D12_RTV_DESCRIPTORS) &&
           fx_rhi__make_slots(&d->dsv_slots, D3D12_FIRST_DSV, D3D12_DSV_DESCRIPTORS) &&
           fx_rhi__make_slots(&d->storage_views, 0, D3D12_STORAGE_VIEWS);
}

/* What a uniform slot nothing was bound to reads. The root signature holds
 * its address, and Direct3D has no address for none: a shader that reads one
 * never said goes wherever the card finds, and a card may stop at it. A heap
 * of its own starts as zeros. */
static bool make_zeros(d3d12_device *d) {
    if (fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, FX_RHI_MAX_UNIFORM_RANGE, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON, &d->zeros)) return false;
    d->no_uniforms = ID3D12Resource_GetGPUVirtualAddress(d->zeros);
    return true;
}

/* Best-effort: a queue that keeps no time is timed by nothing. */
static void make_clock(d3d12_device *d) {
    UINT64 frequency = 0;
    if (FAILED(ID3D12CommandQueue_GetTimestampFrequency(d->queue, &frequency)) || !frequency) return;
    UINT count = FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS;
    D3D12_QUERY_HEAP_DESC desc = {D3D12_QUERY_HEAP_TYPE_TIMESTAMP, count, 0};
    if (FAILED(ID3D12Device_CreateQueryHeap(d->device, &desc, &fx_rhi_iid_d3d12_query_heap, (void **)&d->query_heap))) return;
    if (fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, count * sizeof(uint64_t), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST,
                                       &d->query_landing)) {
        D3D12_RELEASE(d->query_heap);
        d->query_heap = NULL;
        return;
    }
    d->ns_per_tick = 1e9 / (double)frequency;
}

static void close_device(void *impl) {
    d3d12_device *d = impl;
    if (d->queue && d->fence) fx_rhi__d3d12_wait_idle(d);
    fx_rhi__d3d12_save_library(d);
    fx_rhi__ffx_close(d->upscaler);
    fx_rhi__d3d12_close_rays(d);
    D3D12_RELEASE(d->library1);
    D3D12_RELEASE(d->library);
    if (d->library_kept && d->cache.release) d->cache.release(d->cache.context, d->library_kept); /* the library read it for its life */
    for (uint32_t i = 0; i < d->signature_count; i++) D3D12_RELEASE(d->signatures[i].signature);
    free(d->signatures);
    d3d12_compute *c = &d->compute;
    for (uint32_t i = 0; i < D3D12_SLOTS; i++) D3D12_RELEASE(c->allocators[i]);
    D3D12_RELEASE(c->list);
    D3D12_RELEASE(c->fence);
    D3D12_RELEASE(c->queue);
    for (uint32_t i = 0; i < d->grave_count; i++)
        if (d->graves[i].what) IUnknown_Release(d->graves[i].what);
    free(d->graves);
    free(d->used);
    free(d->outside);
    for (uint32_t i = 0; i < D3D12_SLOTS; i++) {
        D3D12_RELEASE(d->slots[i].allocator);
        D3D12_RELEASE(d->slots[i].arena);
    }
    for (uint32_t f = 0; f < FX_RHI_FORMAT_COUNT; f++) D3D12_RELEASE(d->mip_pipelines[f][0]), D3D12_RELEASE(d->mip_pipelines[f][1]);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_vertex);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_pixel);
    fx_rhi_hlsl_release(&d->hlsl, &d->mip_layered);
    D3D12_RELEASE(d->landing);
    for (uint32_t i = 0; i < d->kept_landings; i++) D3D12_RELEASE(d->landings[i].buffer);
    D3D12_RELEASE(d->query_heap);
    D3D12_RELEASE(d->query_landing);
    D3D12_RELEASE(d->zeros);
    D3D12_RELEASE(d->ring_sampler_heap);
    D3D12_RELEASE(d->ring_srv_heap);
    D3D12_RELEASE(d->dsv_heap);
    D3D12_RELEASE(d->rtv_heap);
    D3D12_RELEASE(d->sampler_heap);
    D3D12_RELEASE(d->srv_heap);
    D3D12_RELEASE(d->root);
    D3D12_RELEASE(d->fence);
    fx_rhi__d3d12_close_marks(d);
    if (d->waiting) CloseHandle(d->waiting);
    D3D12_RELEASE(d->list6);
    D3D12_RELEASE(d->list5);
    D3D12_RELEASE(d->graphics_list);
    D3D12_RELEASE(d->queue);
    D3D12_RELEASE(d->device2);
    /* An outside image's owner may outlive this device and then keeps Direct3D's
     * alive: its library stays loaded for the owner's last release. */
    bool gone = !d->device || !ID3D12Device_Release(d->device);
    free(d->srv_slots.free);
    free(d->sampler_slots.free);
    free(d->rtv_slots.free);
    free(d->dsv_slots.free);
    free(d->storage_views.free);
    fx_rhi_hlsl_close(&d->hlsl);
    if (gone) fx_d3d_d3d12_unload(&d->lib);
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
    uint32_t order[FX_RHI_TIMING_SETS], n = fx_rhi_timing_oldest_first(&d->timing, order);
    bool found = false;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t set = order[i];
        if (!fx_rhi__d3d12_done(d, D3D12_GRAPHICS, d->timing_done[set]) || d->lost) break;
        SIZE_T from = (SIZE_T)fx_rhi_timing_base(set) * sizeof(uint64_t);
        D3D12_RANGE range = {from, from + FX_RHI_MAX_TIMESTAMPS * sizeof(uint64_t)}, none = {0, 0};
        uint8_t *mapped;
        if (FAILED(ID3D12Resource_Map(d->query_landing, 0, &range, (void **)&mapped))) break;
        uint64_t ticks[FX_RHI_MAX_TIMESTAMPS];
        memcpy(ticks, mapped + from, sizeof ticks);
        ID3D12Resource_Unmap(d->query_landing, 0, &none);
        fx_rhi_timings_of_ticks(out, ticks, d->timing.kept[set], d->ns_per_tick, fx_rhi_timing_read(&d->timing, set));
        found = true;
    }
    return found;
}

static uint64_t adapter_luid(d3d12_device *d) {
    LUID luid;
    d->device->lpVtbl->GetAdapterLuid(d->device, &luid);
    return (uint64_t)(uint32_t)luid.HighPart << 32 | luid.LowPart;
}

static bool native(void *impl, fx_rhi_native_device *out) {
    d3d12_device *d = impl;
    *out = (fx_rhi_native_device){.device = (uintptr_t)d->device, .queue = (uintptr_t)d->queue, .adapter_luid = adapter_luid(d)};
    return true;
}

/* Whether it draws in software, which a program that names a LUID, or has no
 * other card, may not know. */
static bool in_software(d3d12_device *d) {
    void *adapter = fx_rhi_dxgi_by_luid(&d->dxgi, adapter_luid(d));
    fx_d3d_adapter_info info;
    bool software = adapter && FX_D3D_SUCCEEDED(fx_d3d_dxgi_describe(adapter, &info)) && info.software;
    fx_d3d_release(adapter);
    return software;
}

bool fx_rhi__d3d12_memory(void *impl, fx_rhi_memory *out) {
    d3d12_device *d = impl;
    return fx_rhi_dxgi_memory(&d->dxgi, adapter_luid(d), out);
}

static int64_t native_format(void *impl, fx_rhi_format format) {
    (void)impl;
    const fx_rhi_d3d_format *named = fx_rhi_d3d_format_of(format);
    return named ? named->target : 0;
}

static uintptr_t texture_native(void *impl, void *texture) {
    (void)impl;
    return (uintptr_t)((d3d12_texture *)texture)->resource;
}

/* The open list executed, as a present does first, and the next submit
 * records into the next slot. Every submit ended by handing its outside
 * textures back, so the list leaves them as they came. */
static fx_rhi_result flush(void *impl) {
    fx_rhi__d3d12_frame_shown(impl);
    return fx_rhi__d3d12_flush(impl);
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .fault = fx_rhi__d3d12_fault,
    .lost = fx_rhi__d3d12_lost,
    .point_now = fx_rhi__d3d12_point_now,
    .point_passed = fx_rhi__d3d12_point_passed,
    .caps = caps,
    .create_buffer = fx_rhi__d3d12_create_buffer,
    .destroy_buffer = fx_rhi__d3d12_destroy_buffer,
    .update_buffer = fx_rhi__d3d12_update_buffer,
    .create_texture = fx_rhi__d3d12_create_texture,
    .allocate_texture = fx_rhi__d3d12_allocate_texture,
    .settle_texture = fx_rhi__d3d12_settle_texture,
    .buffers_on_any_thread = true,
    .destroy_texture = fx_rhi__d3d12_destroy_texture,
    .write_texture = fx_rhi__d3d12_write_texture,
    .read_texture = fx_rhi__d3d12_read_texture,
    .create_sampler = fx_rhi__d3d12_create_sampler,
    .destroy_sampler = fx_rhi__d3d12_destroy_sampler,
    .create_shader = fx_rhi__d3d12_create_shader,
    .destroy_shader = fx_rhi__d3d12_destroy_shader,
    .create_pipeline = fx_rhi__d3d12_create_pipeline,
    .pipelines_on_any_thread = true,
    .destroy_pipeline = fx_rhi__d3d12_destroy_pipeline,
    .create_surface = fx_rhi__d3d12_create_surface,
    .destroy_surface = fx_rhi__d3d12_destroy_surface,
    .resize_surface = fx_rhi__d3d12_resize_surface,
    .surface_size = fx_rhi__d3d12_surface_size,
    .present = fx_rhi__d3d12_present,
    .submit = fx_rhi__d3d12_submit,
    .memory = fx_rhi__d3d12_memory,
    .timings = timings,
    .read_buffer = fx_rhi__d3d12_read_buffer,
    .create_compute_pipeline = fx_rhi__d3d12_create_compute_pipeline,
    .create_bindless = fx_rhi__d3d12_create_bindless,
    .destroy_bindless = fx_rhi__d3d12_destroy_bindless,
    .bindless_texture = fx_rhi__d3d12_bindless_texture,
    .bindless_sampler = fx_rhi__d3d12_bindless_sampler,
    .submit_to = fx_rhi__d3d12_submit_to,
    .fence_reached = fx_rhi__d3d12_fence_reached,
    .wait_fence = fx_rhi__d3d12_wait_fence,
    .color_spaces = fx_rhi__d3d12_color_spaces,
    .set_color_space = fx_rhi__d3d12_set_color_space,
    .surface_format = fx_rhi__d3d12_surface_format,
    .read_later = fx_rhi__d3d12_read_later,
    .take_later = fx_rhi__d3d12_take_later,
    .drop_later = fx_rhi__d3d12_drop_later,
    .native = native,
    .native_format = native_format,
    .texture_native = texture_native,
    .wrap_texture = fx_rhi__d3d12_wrap_texture,
    .create_shared_texture = fx_rhi__d3d12_create_shared_texture,
    .open_shared_texture = fx_rhi__d3d12_open_shared_texture,
    .create_shared_fence = fx_rhi__d3d12_create_shared_fence,
    .open_shared_fence = fx_rhi__d3d12_open_shared_fence,
    .destroy_shared_fence = fx_rhi__d3d12_destroy_shared_fence,
    .signal_shared_fence = fx_rhi__d3d12_signal_shared_fence,
    .shared_fence_value = fx_rhi__d3d12_shared_fence_value,
    .flush = flush,
    .create_ray_mesh = fx_rhi__d3d12_create_ray_mesh,
    .destroy_ray_mesh = fx_rhi__d3d12_destroy_ray_mesh,
    .ray_mesh_info = fx_rhi__d3d12_ray_mesh_info,
    .create_ray_scene = fx_rhi__d3d12_create_ray_scene,
    .destroy_ray_scene = fx_rhi__d3d12_destroy_ray_scene,
    .ray_scene_info = fx_rhi__d3d12_ray_scene_info,
};

/* The card its LUID names, else the fastest where a machine has two, or WARP;
 * the default where the chosen one makes no device (not for a LUID). The process
 * has one device of a card, and whoever opens the card gets that one: where it is
 * gone that is DEVICE_LOST, and nothing is made on it, for a driver may fall over
 * at that. */
static fx_rhi_result make_device(d3d12_device *d, const fx_rhi_device_desc *desc) {
    bool software = desc->software;
    void *adapter = NULL;
    if (software) {
        if (FX_D3D_FAILED(fx_d3d_dxgi_warp_adapter(d->dxgi.factory, &adapter))) return FX_RHI_NO_DEVICE;
    } else if (desc->adapter_luid) {
        if (!(adapter = fx_rhi_dxgi_by_luid(&d->dxgi, desc->adapter_luid))) return FX_RHI_NO_DEVICE;
    } else {
        adapter = fx_rhi_dxgi_preferred(&d->dxgi, desc->adapter);
    }
    void *device = NULL;
    fx_d3d_hresult hr = fx_d3d_d3d12_create_device(&d->lib, adapter, D3D_FEATURE_LEVEL_11_0, &device);
    if (FX_D3D_FAILED(hr) && fx_rhi_dxgi_result(hr) != FX_RHI_DEVICE_LOST && !software && !desc->adapter_luid && adapter) {
        fx_d3d_release(adapter);
        adapter = NULL;
        hr = fx_d3d_d3d12_create_device(&d->lib, NULL, D3D_FEATURE_LEVEL_11_0, &device);
    }
    if (FX_D3D_SUCCEEDED(hr)) fx_rhi_dxgi_name(&d->dxgi, adapter, software, d->renderer);
    fx_d3d_release(adapter);
    d->device = device;
    if (device) hr = ID3D12Device_GetDeviceRemovedReason(d->device);
    if (SUCCEEDED(hr)) return FX_RHI_OK;
    return device || fx_rhi_dxgi_result(hr) == FX_RHI_DEVICE_LOST ? FX_RHI_DEVICE_LOST : FX_RHI_NO_DEVICE;
}

/* A list is made recording, and closed before its first execute. */
static bool make_list(d3d12_device *d, D3D12_COMMAND_LIST_TYPE type, ID3D12CommandAllocator *allocator, ID3D12GraphicsCommandList **out) {
    return SUCCEEDED(ID3D12Device_CreateCommandList(d->device, 0, type, allocator, NULL, &fx_rhi_iid_d3d12_list, (void **)out)) &&
           SUCCEEDED(ID3D12GraphicsCommandList_Close(*out));
}

static bool make_queue(d3d12_device *d) {
    void *queue;
    if (FX_D3D_FAILED(fx_d3d_d3d12_create_queue(d->device, FX_D3D12_QUEUE_DIRECT, 0, 0, &queue))) return false;
    d->queue = queue;
    for (uint32_t i = 0; i < D3D12_SLOTS; i++)
        if (FAILED(ID3D12Device_CreateCommandAllocator(d->device, D3D12_COMMAND_LIST_TYPE_DIRECT, &fx_rhi_iid_d3d12_allocator, (void **)&d->slots[i].allocator)))
            return false;
    if (!make_list(d, D3D12_COMMAND_LIST_TYPE_DIRECT, d->slots[0].allocator, &d->graphics_list)) return false;
    d->list = d->graphics_list;
    d->waiting = CreateEventA(NULL, FALSE, FALSE, NULL);
    return d->waiting && SUCCEEDED(ID3D12Device_CreateFence(d->device, 0, D3D12_FENCE_FLAG_NONE, &fx_rhi_iid_d3d12_fence, (void **)&d->fence));
}

/* Best-effort: a device whose compute queue cannot be made has one queue. A
 * driver takes long for each queue, so it is made beside the others. */
static DWORD WINAPI make_compute_queue(void *of) {
    d3d12_device *d = of;
    d3d12_compute *c = &d->compute;
    void *queue;
    if (FX_D3D_FAILED(fx_d3d_d3d12_create_queue(d->device, FX_D3D12_QUEUE_COMPUTE, 0, 0, &queue))) return 0;
    c->queue = queue;
    bool made = true;
    for (uint32_t i = 0; i < D3D12_SLOTS && made; i++)
        made = SUCCEEDED(ID3D12Device_CreateCommandAllocator(d->device, D3D12_COMMAND_LIST_TYPE_COMPUTE, &fx_rhi_iid_d3d12_allocator, (void **)&c->allocators[i]));
    made = made && make_list(d, D3D12_COMMAND_LIST_TYPE_COMPUTE, c->allocators[0], &c->list) &&
           SUCCEEDED(ID3D12Device_CreateFence(d->device, 0, D3D12_FENCE_FLAG_NONE, &fx_rhi_iid_d3d12_fence, (void **)&c->fence));
    if (made) return 0;
    for (uint32_t i = 0; i < D3D12_SLOTS; i++) D3D12_RELEASE(c->allocators[i]);
    D3D12_RELEASE(c->list);
    D3D12_RELEASE(c->fence);
    D3D12_RELEASE(c->queue);
    memset(c, 0, sizeof *c);
    return 0;
}

/* The highest DXIL shader model the device takes, asked from the highest
 * known down: a runtime that does not know one turns the question down. */
static D3D_SHADER_MODEL highest_shader_model(ID3D12Device *device) {
    static const D3D_SHADER_MODEL asked[] = {D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_4, D3D_SHADER_MODEL_6_3,
                                             D3D_SHADER_MODEL_6_2, D3D_SHADER_MODEL_6_1, D3D_SHADER_MODEL_6_0};
    for (size_t i = 0; i < sizeof asked / sizeof asked[0]; i++) {
        D3D12_FEATURE_DATA_SHADER_MODEL q = {asked[i]};
        if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(device, D3D12_FEATURE_SHADER_MODEL, &q, sizeof q))) return q.HighestShaderModel;
    }
    return D3D_SHADER_MODEL_5_1;
}

/* Tier 2 of variable shading rates takes them from a picture. The rates of
 * four pixels a side are the ones a device may lack. */
static void ask_shading_rates(d3d12_device *d) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS6 options = {0};
    if (!d->graphics_list || FAILED(ID3D12Device_CheckFeatureSupport(d->device, D3D12_FEATURE_D3D12_OPTIONS6, &options, sizeof options)) ||
        options.VariableShadingRateTier < D3D12_VARIABLE_SHADING_RATE_TIER_2 ||
        FAILED(ID3D12GraphicsCommandList_QueryInterface(d->graphics_list, &fx_rhi_iid_d3d12_list5, (void **)&d->list5))) {
        d->list5 = NULL;
        return;
    }
    d->rate_tile = options.ShadingRateImageTileSize;
    d->rates = 1u << FX_RHI_SHADE_1X1 | 1u << FX_RHI_SHADE_1X2 | 1u << FX_RHI_SHADE_2X1 | 1u << FX_RHI_SHADE_2X2;
    if (options.AdditionalShadingRatesSupported) d->rates |= 1u << FX_RHI_SHADE_2X4 | 1u << FX_RHI_SHADE_4X2 | 1u << FX_RHI_SHADE_4X4;
}

/* The binding tier and the shader model; meshlets where the device has them
 * (shader model 6.5, a mesh tier) and the newer interfaces they are made and
 * drawn with. */
static void ask_features(d3d12_device *d) {
    D3D12_FEATURE_DATA_D3D12_OPTIONS options = {0};
    if (SUCCEEDED(ID3D12Device_CheckFeatureSupport(d->device, D3D12_FEATURE_D3D12_OPTIONS, &options, sizeof options))) d->tier = options.ResourceBindingTier;
    d->shader_model = highest_shader_model(d->device);
    ask_shading_rates(d);
    D3D12_FEATURE_DATA_D3D12_OPTIONS7 options7 = {0};
    if (d->shader_model < D3D_SHADER_MODEL_6_5 ||
        FAILED(ID3D12Device_CheckFeatureSupport(d->device, D3D12_FEATURE_D3D12_OPTIONS7, &options7, sizeof options7)) ||
        options7.MeshShaderTier < D3D12_MESH_SHADER_TIER_1)
        return;
    if (FAILED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device2, (void **)&d->device2))) d->device2 = NULL;
    if (d->device2 && d->graphics_list && FAILED(ID3D12GraphicsCommandList_QueryInterface(d->graphics_list, &fx_rhi_iid_d3d12_list6, (void **)&d->list6))) d->list6 = NULL;
}

/* What draws, moves and times, past the queue: all that a device which only
 * compiles is without. */
static bool make_rest(d3d12_device *d) {
    if (!make_heaps(d) || !make_zeros(d)) return false;
    make_clock(d);
    d->upscaler = fx_rhi__ffx_open(FX_RHI__FFX_D3D12);
    return true;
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
    if (desc->debug) fx_d3d_d3d12_enable_debug_layer(&d->lib), fx_rhi__d3d12_watch(d);
    fx_rhi_hlsl_init(&d->hlsl, desc);
    d->debug = desc->debug;
    if (desc->teller) d->teller = *desc->teller;
    fx_rhi_result made = make_device(d, desc);
    HANDLE beside = made == FX_RHI_OK && !desc->compiles_only ? CreateThread(NULL, 0, make_compute_queue, d, 0, NULL) : NULL;
    if (made == FX_RHI_OK && !desc->compiles_only && !make_queue(d)) made = FX_RHI_NO_DEVICE;
    if (made == FX_RHI_OK) {
        ask_features(d);
        fx_rhi__d3d12_open_rays(d);
        if (!make_root(d) || (!desc->compiles_only && !make_rest(d))) made = FX_RHI_NO_DEVICE;
    }
    if (beside) WaitForSingleObject(beside, INFINITE), CloseHandle(beside);
    else if (made == FX_RHI_OK && !desc->compiles_only) make_compute_queue(d);
    if (made != FX_RHI_OK) {
        close_device(d);
        return made;
    }
    if (!desc->compiles_only) fx_rhi__d3d12_open_marks(d, true);
    d->patience = fx_rhi__patience_of(desc->software || in_software(d));
    fx_rhi__d3d12_open_library(d, desc->shader_cache);
    compute_caps(d);
    *impl = d;
    *out = &vtable;
    return FX_RHI_OK;
}
