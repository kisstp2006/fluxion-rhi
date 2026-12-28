/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A frame's commands, recorded into the open list or a compute queue's
 * list: passes and their targets' states, barriers, bindings said only when
 * they change (a draw's to the graphics root arguments, a dispatch's to the
 * compute ones), tables copied into the ring at the draw or dispatch that
 * needs them, indirect commands, chains of levels drawn; the queues' fences. */
#include "fluxion_rhi_d3d12.h"

#include <limits.h>

static void *texture_native(fx_rhi_device *device, fx_rhi_texture t) { return fx_rhi_texture_of(device, t.bits)->native; }
static void *surface_native(fx_rhi_device *device, fx_rhi_surface s) { return fx_rhi_surface_of(device, s.bits)->native; }
static d3d12_buffer *buffer_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_buffer_of(device, handle)->native; }

/* Which side a binding is: inside a pass a draw's, outside a dispatch's. */
static uint32_t side_now(const d3d12_device *d) { return d->in_pass ? D3D12_DRAWING : D3D12_DISPATCHING; }

static void root_uniform(d3d12_device *d, uint32_t side, UINT index, D3D12_GPU_VIRTUAL_ADDRESS address) {
    if (side == D3D12_DRAWING) ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(d->list, index, address);
    else ID3D12GraphicsCommandList_SetComputeRootConstantBufferView(d->list, index, address);
}

/* A uniform buffer's address: the open list keeps it past the submit, so it
 * is remembered to be taken out, as a storage buffer's table is. */
static void uniform_slot(d3d12_device *d, uint32_t side, UINT index, D3D12_GPU_VIRTUAL_ADDRESS address) {
    root_uniform(d, side, index, address);
    if (d->list_queue == D3D12_GRAPHICS) d->said_uniforms[side] |= 1u << index;
}

static void take_out_uniforms(d3d12_device *d, uint32_t side) {
    if (d->list_queue != D3D12_GRAPHICS) return; /* a compute list is of one submit */
    for (uint32_t bits = d->said_uniforms[side]; bits; bits &= bits - 1) root_uniform(d, side, (UINT)__builtin_ctz(bits), d->no_uniforms);
    d->said_uniforms[side] = 0;
}

static void root_table(d3d12_device *d, uint32_t side, UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) {
    if (side == D3D12_DRAWING) ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(d->list, index, table);
    else ID3D12GraphicsCommandList_SetComputeRootDescriptorTable(d->list, index, table);
}

/* A storage buffer's table or the storage textures': the open list keeps it
 * past the pass and the submit, so it is remembered to be taken out. */
static void storage_table(d3d12_device *d, uint32_t side, UINT index, D3D12_GPU_DESCRIPTOR_HANDLE table) {
    root_table(d, side, index, table);
    if (d->list_queue == D3D12_GRAPHICS) d->said_storage[side] |= 1u << (index - D3D12_ROOT_STORAGE);
}

static void null_table(d3d12_device *d, uint32_t side, UINT index) {
    root_table(d, side, index, d3d12_gpu_at(d->ring_srv_gpu, index == D3D12_ROOT_IMAGES ? D3D12_NULL_IMAGES : D3D12_NULL_STORAGE, d->srv_step));
}

static void take_out_storage(d3d12_device *d, uint32_t side) {
    if (d->list_queue != D3D12_GRAPHICS) return; /* a compute list is of one submit */
    for (uint32_t bits = d->said_storage[side]; bits; bits &= bits - 1) null_table(d, side, D3D12_ROOT_STORAGE + (UINT)__builtin_ctz(bits));
    d->said_storage[side] = 0;
}

static void root_scene(d3d12_device *d, uint32_t side, D3D12_GPU_VIRTUAL_ADDRESS address) {
    if (side == D3D12_DRAWING) ID3D12GraphicsCommandList_SetGraphicsRootShaderResourceView(d->list, D3D12_ROOT_RAY_SCENE, address);
    else ID3D12GraphicsCommandList_SetComputeRootShaderResourceView(d->list, D3D12_ROOT_RAY_SCENE, address);
}

static void set_rect(d3d12_device *d, LONG left, LONG top, LONG right, LONG bottom) {
    d->scissor = (D3D12_RECT){left, top, right, bottom};
    ID3D12GraphicsCommandList_RSSetScissorRects(d->list, 1, &d->scissor);
}

/* A pass's rates from its picture alone, whatever a vertex or mesh stage
 * says, and with none every pixel again. The combiners are said each time,
 * as a list given none keeps those it has. A picture's texel is what Direct3D
 * reads, so nothing is converted. */
static void set_shading_rate(d3d12_device *d, d3d12_texture *picture) {
    D3D12_SHADING_RATE_COMBINER combiners[D3D12_RS_SET_SHADING_RATE_COMBINER_COUNT] = {
        D3D12_SHADING_RATE_COMBINER_PASSTHROUGH, picture ? D3D12_SHADING_RATE_COMBINER_OVERRIDE : D3D12_SHADING_RATE_COMBINER_PASSTHROUGH};
    ID3D12GraphicsCommandList5_RSSetShadingRate(d->list5, D3D12_SHADING_RATE_1X1, combiners);
    ID3D12GraphicsCommandList5_RSSetShadingRateImage(d->list5, picture ? picture->resource : NULL);
}

static void bind_target(d3d12_device *d) {
    const d3d12_target *tg = &d->target;
    ID3D12GraphicsCommandList_OMSetRenderTargets(d->list, tg->count, tg->count ? tg->rtvs : NULL, FALSE, tg->has_dsv ? &tg->dsv : NULL);
    ID3D12GraphicsCommandList_RSSetViewports(d->list, 1, &d->viewport);
    ID3D12GraphicsCommandList_RSSetScissorRects(d->list, 1, &d->scissor);
    if (tg->rate) set_shading_rate(d, tg->rate);
}

static void bindless_tables(d3d12_device *d, uint32_t side, const d3d12_bindless *t) {
    root_table(d, side, D3D12_ROOT_BINDLESS_TEXTURES, d3d12_gpu_at(d->ring_srv_gpu, D3D12_VISIBLE_BINDLESS + t->texture_first, d->srv_step));
    root_table(d, side, D3D12_ROOT_BINDLESS_SAMPLERS, d3d12_gpu_at(d->ring_sampler_gpu, D3D12_RING_SAMPLERS * D3D12_SLOTS + t->sampler_first, d->sampler_step));
}

/* What every slot says at the start of a submit: nothing bound, which reads
 * as zero and writes nowhere, and a plain sampler; the pipeline state and
 * topology to be said again. But a ray scene is an address in the root
 * signature, which Direct3D does not take as 0: there a list keeps the last
 * one, and a shader that reads one binds it. */
static void reset_bindings(d3d12_device *d) {
    d->submit++, d->used_count = 0;
    take_out_storage(d, D3D12_DRAWING), take_out_storage(d, D3D12_DISPATCHING);
    take_out_uniforms(d, D3D12_DRAWING), take_out_uniforms(d, D3D12_DISPATCHING);
    d->said_pso = NULL;
    d->said_topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    memset(d->vertex_views, 0, sizeof d->vertex_views);
    memset(d->said_views, 0xFF, sizeof d->said_views);
    d->bindings_dirty = true;
    memset(&d->index_view, 0, sizeof d->index_view);
    D3D12_CPU_DESCRIPTOR_HANDLE plain = d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step);
    for (uint32_t which = 0; which < 2; which++) {
        d3d12_side *side = &d->sides[which];
        memset(side, 0, sizeof *side);
        for (uint32_t i = 0; i < D3D12_TEXTURE_SLOTS; i++) side->textures[i] = d->srv_start, side->samplers[i] = plain;
        side->textures_dirty = side->samplers_dirty = true;
    }
}

/* The draws' textures and storage end with their pass: the next one begins
 * with none. A uniform buffer stays to the end of the submit, and a ray
 * scene, as in reset_bindings. */
static void empty_draws(d3d12_device *d) {
    d3d12_side *side = &d->sides[D3D12_DRAWING];
    take_out_storage(d, D3D12_DRAWING);
    memset(side->storage, 0, sizeof side->storage);
    memset(side->storage_of, 0, sizeof side->storage_of);
    memset(side->images, 0, sizeof side->images);
    side->images_dirty = false;
    for (uint32_t i = 0; i < D3D12_TEXTURE_SLOTS; i++)
        if (side->textures[i].ptr != d->srv_start.ptr) side->textures[i] = d->srv_start, side->textures_dirty = true;
}

/* Everything bound so far said again, to a list that has not been told it or
 * has had its root signatures, tables or pipeline state changed under it. */
static void say_again(d3d12_device *d) {
    if (d->in_pass) bind_target(d);
    d->said_pso = NULL;
    d->said_topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    memset(d->said_views, 0xFF, sizeof d->said_views);
    d->bindings_dirty = true;
    if (d->index_view.BufferLocation) ID3D12GraphicsCommandList_IASetIndexBuffer(d->list, &d->index_view);
    for (uint32_t which = 0; which < 2; which++) {
        d3d12_side *side = &d->sides[which];
        for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++)
            if (side->uniforms[i]) uniform_slot(d, which, i, side->uniforms[i]);
        for (UINT i = 0; i < D3D12_STORAGE_BUFFERS; i++)
            if (side->storage[i].ptr) storage_table(d, which, D3D12_ROOT_STORAGE + i, side->storage[i]);
        if (side->bindless) bindless_tables(d, which, side->bindless);
        if (side->scene) root_scene(d, which, side->scene);
        side->textures_dirty = side->samplers_dirty = true;
        side->images_dirty = d->tier >= D3D12_RESOURCE_BINDING_TIER_2; /* below, the root signature has no storage textures */
    }
}

/* The ring ran out mid-submit, or what is recorded must be done before going
 * on (idle): what is recorded executed, a new recording told everything bound
 * so far again. Only the open list has a ring. */
static fx_rhi_result restart_after(d3d12_device *d, bool idle) {
    fx_rhi_result r = fx_rhi__d3d12_execute(d);
    if (!r && idle) r = fx_rhi__d3d12_wait_for(d, d->fence_value);
    if (!r) r = fx_rhi__d3d12_begin_recording(d);
    if (r) return r;
    fx_rhi__d3d12_mark_again(d);
    for (uint32_t i = 0; i < d->used_count; i++) {
        d3d12_buffer *b = d->used[i];
        b->current.busy[D3D12_GRAPHICS] = d3d12_next(d, D3D12_GRAPHICS);
        if (b->tracked) fx_rhi__d3d12_move_buffer(d, b, fx_rhi__d3d12_wanted(d, b));
    }
    say_again(d);
    return FX_RHI_OK;
}

static fx_rhi_result restart(d3d12_device *d) { return restart_after(d, false); }

/* A table of handles into the next part of its ring, in one call. */
static void copy_table(d3d12_device *d, uint32_t side, bool samplers, const D3D12_CPU_DESCRIPTOR_HANDLE *from) {
    uint32_t *used = samplers ? &d->ring_sampler_used : &d->ring_srv_used;
    uint32_t base = d->at * (samplers ? D3D12_RING_SAMPLERS : D3D12_RING_SRVS) + *used;
    UINT step = samplers ? d->sampler_step : d->srv_step, count = D3D12_TEXTURE_SLOTS;
    D3D12_CPU_DESCRIPTOR_HANDLE to = d3d12_at(samplers ? d->ring_sampler_cpu : d->ring_srv_cpu, base, step);
    ID3D12Device_CopyDescriptors(d->device, 1, &to, &count, count, from, NULL,
                                 samplers ? D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER : D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    root_table(d, side, samplers ? D3D12_ROOT_SAMPLERS : D3D12_ROOT_TEXTURES, d3d12_gpu_at(samplers ? d->ring_sampler_gpu : d->ring_srv_gpu, base, step));
    *used += D3D12_TEXTURE_SLOTS;
}

/* A storage texture's level as a shader writes it. */
static void write_uav(d3d12_device *d, const d3d12_texture *t, uint32_t mip, D3D12_CPU_DESCRIPTOR_HANDLE at) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC v = {.Format = t->view};
    if (t->volume) v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D, v.Texture3D = (D3D12_TEX3D_UAV){mip, 0, UINT_MAX};
    else if (t->arrayed) v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D12_TEX2D_ARRAY_UAV){mip, 0, t->layers, 0};
    else v.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D, v.Texture2D = (D3D12_TEX2D_UAV){mip, 0};
    ID3D12Device_CreateUnorderedAccessView(d->device, t->resource, NULL, &v, at);
}

/* The storage textures' views written straight into the ring; with none
 * bound, the table of nulls every list starts with. */
static void write_images(d3d12_device *d, uint32_t which) {
    const d3d12_side *side = &d->sides[which];
    bool any = false;
    for (uint32_t i = 0; i < D3D12_STORAGE_TEXTURES; i++) any |= side->images[i] != NULL;
    if (!any) {
        root_table(d, which, D3D12_ROOT_IMAGES, d3d12_gpu_at(d->ring_srv_gpu, D3D12_NULL_IMAGES, d->srv_step));
        return;
    }
    uint32_t base = d->at * D3D12_RING_SRVS + d->ring_srv_used;
    D3D12_CPU_DESCRIPTOR_HANDLE null_uav = d3d12_at(d->srv_start, D3D12_NULL_UAV, d->srv_step);
    for (uint32_t i = 0; i < D3D12_STORAGE_TEXTURES; i++) {
        D3D12_CPU_DESCRIPTOR_HANDLE at = d3d12_at(d->ring_srv_cpu, base + i, d->srv_step);
        if (side->images[i]) write_uav(d, side->images[i], side->image_mips[i], at);
        else ID3D12Device_CopyDescriptorsSimple(d->device, 1, at, null_uav, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }
    storage_table(d, which, D3D12_ROOT_IMAGES, d3d12_gpu_at(d->ring_srv_gpu, base, d->srv_step));
    d->ring_srv_used += D3D12_STORAGE_TEXTURES;
}

/* Room in both rings for a side's tables, restarting where there is none. */
static fx_rhi_result ring_room(d3d12_device *d, bool *restarted) {
    *restarted = d->ring_srv_used + D3D12_TEXTURE_SLOTS + D3D12_STORAGE_TEXTURES > D3D12_RING_SRVS ||
                 d->ring_sampler_used + D3D12_TEXTURE_SLOTS > D3D12_RING_SAMPLERS;
    return *restarted ? restart(d) : FX_RHI_OK;
}

/* The bound vertex buffers with the pipeline's strides, the run of slots
 * from the first that changed to the last, in one call. */
static void flush_bindings(d3d12_device *d, const d3d12_pipeline *p) {
    if (!d->bindings_dirty) return;
    d->bindings_dirty = false;
    uint32_t low = D3D12_VERTEX_SLOTS, high = 0;
    for (uint32_t i = 0; i < p->buffer_count; i++) {
        d->vertex_views[i].StrideInBytes = p->strides[i];
        if (!memcmp(&d->vertex_views[i], &d->said_views[i], sizeof d->said_views[i])) continue;
        d->said_views[i] = d->vertex_views[i];
        if (i < low) low = i;
        high = i + 1;
    }
    if (low < high) ID3D12GraphicsCommandList_IASetVertexBuffers(d->list, low, high - low, d->vertex_views + low);
}

/* A side's changed tables into the ring (the compute queue's lists have no
 * ring, and bind no textures), its pipeline state, and a draw's topology
 * and vertex buffers. */
static FX_NOINLINE fx_rhi_result prepare_changed(d3d12_device *d, uint32_t which) {
    d3d12_side *side = &d->sides[which];
    if (d->list_queue == D3D12_GRAPHICS && (side->textures_dirty || side->samplers_dirty || side->images_dirty)) {
        bool restarted;
        fx_rhi_result r = ring_room(d, &restarted);
        if (r) return r;
        if (side->textures_dirty) copy_table(d, which, false, side->textures);
        if (side->samplers_dirty) copy_table(d, which, true, side->samplers);
        if (side->images_dirty) write_images(d, which);
        side->textures_dirty = side->samplers_dirty = side->images_dirty = false;
    }
    const d3d12_pipeline *p = side->pipeline;
    if (d->said_pso != p->pso) ID3D12GraphicsCommandList_SetPipelineState(d->list, p->pso), d->said_pso = p->pso;
    if (which == D3D12_DISPATCHING || p->mesh) return FX_RHI_OK;
    if (d->said_topology != p->topology) ID3D12GraphicsCommandList_IASetPrimitiveTopology(d->list, p->topology), d->said_topology = p->topology;
    flush_bindings(d, p);
    return FX_RHI_OK;
}

/* What a draw or dispatch sets before it, looked at in line: for most, what
 * was said before is still true. */
static FX_ALWAYS_INLINE fx_rhi_result prepare(d3d12_device *d, uint32_t which) {
    const d3d12_side *side = &d->sides[which];
    const d3d12_pipeline *p = side->pipeline;
    bool unchanged = !(side->textures_dirty | side->samplers_dirty | side->images_dirty | d->bindings_dirty) && d->said_pso == p->pso &&
                     (which == D3D12_DISPATCHING || p->mesh || d->said_topology == p->topology);
    return FX_LIKELY(unchanged) ? FX_RHI_OK : prepare_changed(d, which);
}

/* ---- Passes ------------------------------------------------------------- */

static fx_rhi_result add_resolve(d3d12_device *d, fx_rhi_device *device, const fx_rhi_color_attachment *a, d3d12_texture *source, d3d12_resolve *out) {
    if (!source) return FX_RHI_INVALID_ARGUMENT; /* only a multisampled texture resolves */
    if (a->resolve_texture.bits) {
        d3d12_texture *t = texture_native(device, a->resolve_texture);
        *out = (d3d12_resolve){t, t->resource, source->view};
        return FX_RHI_OK;
    }
    /* A swap chain has one format and one size, and a resolve converts neither. */
    d3d12_surface *s = surface_native(device, a->resolve_surface);
    if (source->format != fx_rhi_dxgi_surface_format(s->space) || s->width != source->width || s->height != source->height) return FX_RHI_INVALID_ARGUMENT;
    *out = (d3d12_resolve){NULL, s->back_buffers[IDXGISwapChain3_GetCurrentBackBufferIndex(s->chain)], source->view};
    (void)d;
    return FX_RHI_OK;
}

/* Each attachment moved to what it is drawn as and counted as it is, so a
 * pass that fails part-way ends with what it moved moved back. */
static fx_rhi_result begin_pass(d3d12_device *d, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    d3d12_target *tg = &d->target;
    memset(tg, 0, sizeof *tg);
    empty_draws(d);
    if (d->sides[D3D12_DRAWING].scene) fx_rhi__d3d12_before_tracing(d); /* set in a pass before, and maybe built since */
    d->in_pass = true;
    for (uint32_t i = 0; i < pass->color_count; i++) {
        const fx_rhi_color_attachment *a = &pass->colors[i];
        d3d12_texture *t = NULL;
        uint32_t w, h;
        if (a->surface.bits) {
            d3d12_surface *s = surface_native(device, a->surface);
            UINT at = IDXGISwapChain3_GetCurrentBackBufferIndex(s->chain);
            tg->resources[i] = s->back_buffers[at], tg->rtvs[i] = s->rtvs[at];
            fx_rhi__d3d12_barrier(d, tg->resources[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET);
            w = s->width, h = s->height;
        } else {
            t = texture_native(device, a->texture);
            tg->states[i] = t->state;
            fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_RENDER_TARGET);
            tg->resources[i] = t->resource, tg->textures[i] = t;
            if (!a->mip_level && !a->layer && t->rtv_index >= 0) {
                tg->rtvs[i] = t->rtv;
            } else {
                tg->rtvs[i] = d3d12_at(d->rtv_start, i, d->rtv_step);
                fx_rhi__d3d12_write_rtv(d, t, a->mip_level, a->layer, tg->rtvs[i]);
            }
            w = fx_rhi_mip_extent(t->width, a->mip_level), h = fx_rhi_mip_extent(t->height, a->mip_level);
        }
        tg->count = i + 1;
        if (!tg->width) tg->width = w, tg->height = h;
        if (a->resolve_texture.bits || a->resolve_surface.bits) {
            fx_rhi_result r = add_resolve(d, device, a, t, &tg->resolves[i]);
            if (r) return r;
        }
    }
    const fx_rhi_depth_attachment *depth = &pass->depth;
    if (depth->texture.bits) {
        d3d12_texture *t = texture_native(device, depth->texture);
        tg->depth_state = t->state;
        fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        tg->depth = t, tg->has_dsv = true;
        if (!depth->mip_level && !depth->layer && t->dsv_index >= 0) {
            tg->dsv = t->dsv;
        } else {
            tg->dsv = d3d12_at(d->dsv_start, D3D12_PASS_DSV, d->dsv_step);
            fx_rhi__d3d12_write_dsv(d, t, depth->mip_level, depth->layer, tg->dsv);
        }
        if (!tg->width) tg->width = fx_rhi_mip_extent(t->width, depth->mip_level), tg->height = fx_rhi_mip_extent(t->height, depth->mip_level);
    }
    if (!tg->width) return FX_RHI_INVALID_ARGUMENT;
    if (pass->shading_rate.bits) {
        tg->rate = texture_native(device, pass->shading_rate);
        tg->rate_state = tg->rate->state;
        /* The pass's draws may sample it too. */
        fx_rhi__d3d12_transition(d, tg->rate, D3D12_SAMPLED | D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE);
    }
    d->viewport = (D3D12_VIEWPORT){0, 0, (float)tg->width, (float)tg->height, 0, 1};
    d->scissor = (D3D12_RECT){0, 0, (LONG)tg->width, (LONG)tg->height};
    bind_target(d);
    for (uint32_t i = 0; i < tg->count; i++)
        if (pass->colors[i].load == FX_RHI_LOAD_CLEAR) ID3D12GraphicsCommandList_ClearRenderTargetView(d->list, tg->rtvs[i], pass->colors[i].clear_color, 0, NULL);
    if (tg->has_dsv && depth->load == FX_RHI_LOAD_CLEAR) {
        D3D12_CLEAR_FLAGS flags = D3D12_CLEAR_FLAG_DEPTH | (fx_rhi_format_describe(tg->depth->format)->stencil ? D3D12_CLEAR_FLAG_STENCIL : 0);
        ID3D12GraphicsCommandList_ClearDepthStencilView(d->list, tg->dsv, flags, depth->clear_depth, depth->clear_stencil, 0, NULL);
    }
    return FX_RHI_OK;
}

/* Resolves done, then every attachment back where it waits: a texture where
 * it was before the pass (its rest, or where a barrier of this submit put an
 * outside one), a back buffer ready to present. The last attachment goes
 * first, so a texture attached twice ends where the pass found it. */
void fx_rhi__d3d12_end_target(d3d12_device *d) {
    d3d12_target *tg = &d->target;
    if (!d->in_pass) return;
    for (uint32_t i = tg->count; i-- > 0;) {
        d3d12_texture *t = tg->textures[i];
        const d3d12_resolve *v = &tg->resolves[i];
        if (v->resource) {
            D3D12_RESOURCE_STATES was = v->texture ? v->texture->state : D3D12_RESOURCE_STATE_PRESENT;
            fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
            if (v->texture) fx_rhi__d3d12_transition(d, v->texture, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            else fx_rhi__d3d12_barrier(d, v->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            ID3D12GraphicsCommandList_ResolveSubresource(d->list, v->resource, 0, t->resource, 0, v->format);
            if (v->texture) fx_rhi__d3d12_transition(d, v->texture, was);
            else fx_rhi__d3d12_barrier(d, v->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_PRESENT);
        }
        if (t) fx_rhi__d3d12_transition(d, t, tg->states[i]);
        else fx_rhi__d3d12_barrier(d, tg->resources[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
    }
    if (tg->depth) fx_rhi__d3d12_transition(d, tg->depth, tg->depth_state);
    if (tg->rate) {
        set_shading_rate(d, NULL);
        fx_rhi__d3d12_transition(d, tg->rate, tg->rate_state);
    }
    memset(tg, 0, sizeof *tg);
    d->in_pass = false;
}

/* Every outside texture back in the state it came in, wherever a barrier or
 * a pass of this submit left it: the end of every submit on the direct
 * queue, and of one given up. */
void fx_rhi__d3d12_hand_back(d3d12_device *d) {
    for (uint32_t i = 0; i < d->outside_count; i++) fx_rhi__d3d12_transition(d, d->outside[i], d->outside[i]->rest);
}

/* ---- Bindings ----------------------------------------------------------- */

/* Said to the list at the draw or dispatch: the two sides share its one
 * pipeline state. */
static void set_pipeline(d3d12_device *d, d3d12_pipeline *p) {
    d3d12_side *side = &d->sides[side_now(d)];
    if (side->pipeline == p) return;
    side->pipeline = p;
    if (p->label) fx_rhi__d3d12_say(d, p->label);
    if (d->in_pass) d->bindings_dirty = true;
}

/* The whole buffer: an index buffer is bound from its start. */
static void set_index_buffer(d3d12_device *d, d3d12_buffer *b, const fx_rhi_command *c) {
    fx_rhi__d3d12_use(d, b);
    D3D12_INDEX_BUFFER_VIEW view = {b->current.address, b->size, c->slot == FX_RHI_INDEX_U16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
    if (!memcmp(&view, &d->index_view, sizeof view)) return;
    d->index_view = view;
    ID3D12GraphicsCommandList_IASetIndexBuffer(d->list, &view);
}

/* A root CBV is an address: a part of a buffer is its offset. */
static fx_rhi_result set_uniform_buffer(d3d12_device *d, d3d12_buffer *b, const fx_rhi_command *c) {
    if (c->slot >= D3D12_UNIFORM_SLOTS) return FX_RHI_UNSUPPORTED;
    fx_rhi__d3d12_use(d, b);
    uint32_t which = side_now(d);
    D3D12_GPU_VIRTUAL_ADDRESS address = b->current.address + c->u.range.offset;
    D3D12_GPU_VIRTUAL_ADDRESS *said = &d->sides[which].uniforms[c->slot];
    if (*said == address) return FX_RHI_OK;
    *said = address;
    uniform_slot(d, which, c->slot, address);
    return FX_RHI_OK;
}

/* A storage buffer is the table of its part's raw view; a function of its
 * own, out of the way of a draw's. */
static FX_NOINLINE fx_rhi_result set_storage_buffer(d3d12_device *d, d3d12_buffer *b, const fx_rhi_command *c) {
    if (c->slot >= D3D12_STORAGE_BUFFERS) return FX_RHI_UNSUPPORTED;
    fx_rhi__d3d12_use(d, b);
    uint32_t which = side_now(d);
    D3D12_GPU_DESCRIPTOR_HANDLE view;
    fx_rhi_result r = fx_rhi__d3d12_storage_view(d, b, c->u.range.offset, c->u.range.size, &view);
    if (r) return r;
    d->sides[which].storage_of[c->slot] = b;
    D3D12_GPU_DESCRIPTOR_HANDLE *said = &d->sides[which].storage[c->slot];
    if (said->ptr == view.ptr) return FX_RHI_OK;
    *said = view;
    storage_table(d, which, D3D12_ROOT_STORAGE + c->slot, view);
    return FX_RHI_OK;
}

static void set_texture(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    d3d12_side *side = &d->sides[side_now(d)];
    D3D12_CPU_DESCRIPTOR_HANDLE srv = ((d3d12_texture *)fx_rhi_texture_of(device, c->handle)->native)->srv;
    D3D12_CPU_DESCRIPTOR_HANDLE sampler = ((d3d12_sampler *)fx_rhi_sampler_of(device, c->sampler))->cpu;
    if (side->textures[c->slot].ptr != srv.ptr) side->textures[c->slot] = srv, side->textures_dirty = true;
    if (side->samplers[c->slot].ptr != sampler.ptr) side->samplers[c->slot] = sampler, side->samplers_dirty = true;
}

static void set_storage_texture(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    d3d12_side *side = &d->sides[side_now(d)];
    d3d12_texture *t = fx_rhi_texture_of(device, c->handle)->native;
    if (side->images[c->slot] == t && side->image_mips[c->slot] == c->u.level.mip) return;
    side->images[c->slot] = t, side->image_mips[c->slot] = c->u.level.mip, side->images_dirty = true;
}

static void set_bindless(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    uint32_t which = side_now(d);
    const d3d12_bindless *t = fx_rhi_bindless_of(device, c->handle)->native;
    if (d->sides[which].bindless == t) return;
    d->sides[which].bindless = t;
    bindless_tables(d, which, t);
}

/* No build goes in a pass: what its draws trace is ready from here on. A
 * dispatch looks for itself, as a build may come between. */
static void set_ray_scene(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    uint32_t which = side_now(d);
    const d3d12_ray_scene *s = fx_rhi_ray_scene_of(device, c->handle)->native;
    if (d->in_pass) fx_rhi__d3d12_before_tracing(d);
    if (d->sides[which].scene == s->structure.address) return;
    d->sides[which].scene = s->structure.address;
    root_scene(d, which, s->structure.address);
}

/* ---- Barriers ----------------------------------------------------------- */

/* The dispatches' slots that hold a barrier's resource for what it is no
 * longer open to, let go of as the core did. */
static void let_go(d3d12_device *d, const void *native, bool texture, uint32_t after) {
    d3d12_side *side = &d->sides[D3D12_DISPATCHING];
    if (after == FX_RHI_ACCESS_READ && !texture) {
        for (UINT i = 0; i < D3D12_STORAGE_BUFFERS; i++)
            if (side->storage_of[i] == native) side->storage_of[i] = NULL, side->storage[i].ptr = 0, null_table(d, D3D12_DISPATCHING, D3D12_ROOT_STORAGE + i);
    } else if (after == FX_RHI_ACCESS_READ) {
        for (uint32_t i = 0; i < D3D12_STORAGE_TEXTURES; i++)
            if (side->images[i] == native) side->images[i] = NULL, side->images_dirty = true;
    } else if (texture) {
        for (uint32_t i = 0; i < D3D12_TEXTURE_SLOTS; i++)
            if (side->textures[i].ptr == ((const d3d12_texture *)native)->srv.ptr) side->textures[i] = d->srv_start, side->textures_dirty = true;
    }
}

/* A storage resource moved between read and storage access; from storage to
 * storage, its writes seen by what comes after. A texture waits where its
 * access leaves it: an outside one until its submit ends, its rest kept. */
static void barrier(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    uint32_t before = c->u.barrier.before, after = c->u.barrier.after;
    if (c->slot == FX_RHI_BARRIER_ALL) {
        fx_rhi__d3d12_uav_barrier(d, NULL);
        return;
    }
    if (c->slot == FX_RHI_BARRIER_BUFFER) {
        d3d12_buffer *b = buffer_native(device, c->handle);
        b->access = (fx_rhi_access)after;
        let_go(d, b, false, after);
        fx_rhi__d3d12_move_buffer(d, b, fx_rhi__d3d12_wanted(d, b));
        if (before == FX_RHI_ACCESS_STORAGE && after == FX_RHI_ACCESS_STORAGE) fx_rhi__d3d12_uav_barrier(d, b->local);
        return;
    }
    d3d12_texture *t = texture_native(device, (fx_rhi_texture){c->handle});
    let_go(d, t, true, after);
    if (before == FX_RHI_ACCESS_STORAGE && after == FX_RHI_ACCESS_STORAGE) {
        fx_rhi__d3d12_uav_barrier(d, t->resource);
        return;
    }
    D3D12_RESOURCE_STATES to = after == FX_RHI_ACCESS_STORAGE ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_SAMPLED;
    if (!t->outside) t->rest = to;
    fx_rhi__d3d12_transition(d, t, to);
}

/* ---- Chains of levels --------------------------------------------------- */

/* Each level of each layer drawn from the one above through the scratch
 * view and the mip RTV, the two levels' states moved alone. A draw's
 * pipeline state, topology and tables are said again afterwards. */
static fx_rhi_result generate_mips(d3d12_device *d, d3d12_texture *t) {
    if (t->volume || !(d->caps.formats[t->format].flags & FX_RHI_FORMAT_GENERATE_MIPS)) return FX_RHI_UNSUPPORTED;
    if (t->mip_levels < 2) return FX_RHI_OK;
    ID3D12PipelineState *pso;
    fx_rhi_result r = fx_rhi__d3d12_mip_pipeline(d, t->format, t->arrayed, &pso);
    if (r) return r;
    fx_rhi__d3d12_transition(d, t, D3D12_SAMPLED);
    D3D12_CPU_DESCRIPTOR_HANDLE scratch = d3d12_at(d->srv_start, D3D12_SCRATCH_SRV, d->srv_step);
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = d3d12_at(d->rtv_start, D3D12_MIP_RTV, d->rtv_step);
    D3D12_CPU_DESCRIPTOR_HANDLE textures[D3D12_TEXTURE_SLOTS], samplers[D3D12_TEXTURE_SLOTS];
    D3D12_CPU_DESCRIPTOR_HANDLE plain = d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step);
    for (uint32_t i = 0; i < D3D12_TEXTURE_SLOTS; i++) textures[i] = d->srv_start, samplers[i] = plain;
    textures[0] = scratch, samplers[0] = d3d12_at(d->sampler_start, D3D12_MIP_SAMPLER, d->sampler_step);
    for (uint32_t layer = 0; layer < t->layers; layer++) {
        for (uint32_t level = 1; level < t->mip_levels; level++) {
            bool restarted;
            if ((r = ring_room(d, &restarted))) return r;
            if (d->said_pso != pso) ID3D12GraphicsCommandList_SetPipelineState(d->list, pso), d->said_pso = pso;
            if (d->said_topology != D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST)
                ID3D12GraphicsCommandList_IASetPrimitiveTopology(d->list, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST), d->said_topology = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
            D3D12_SHADER_RESOURCE_VIEW_DESC v = {.Format = fx_rhi_d3d_format_of(t->format)->srv, .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            if (t->arrayed) v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D12_TEX2D_ARRAY_SRV){level - 1, 1, layer, 1, 0, 0};
            else v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D, v.Texture2D = (D3D12_TEX2D_SRV){level - 1, 1, 0, 0};
            ID3D12Device_CreateShaderResourceView(d->device, t->resource, &v, scratch);
            copy_table(d, D3D12_DRAWING, false, textures);
            copy_table(d, D3D12_DRAWING, true, samplers);
            fx_rhi__d3d12_write_rtv(d, t, level, layer, rtv);
            UINT sub = d3d12_subresource(t, level, layer);
            fx_rhi__d3d12_barrier(d, t->resource, sub, D3D12_SAMPLED, D3D12_RESOURCE_STATE_RENDER_TARGET);
            ID3D12GraphicsCommandList_OMSetRenderTargets(d->list, 1, &rtv, FALSE, NULL);
            uint32_t w = fx_rhi_mip_extent(t->width, level), h = fx_rhi_mip_extent(t->height, level);
            D3D12_VIEWPORT viewport = {0, 0, (float)w, (float)h, 0, 1};
            D3D12_RECT rect = {0, 0, (LONG)w, (LONG)h};
            ID3D12GraphicsCommandList_RSSetViewports(d->list, 1, &viewport);
            ID3D12GraphicsCommandList_RSSetScissorRects(d->list, 1, &rect);
            ID3D12GraphicsCommandList_DrawInstanced(d->list, 3, 1, 0, 0);
            fx_rhi__d3d12_barrier(d, t->resource, sub, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_SAMPLED);
        }
    }
    fx_rhi__d3d12_transition(d, t, t->rest);
    if (d->in_pass) bind_target(d);
    d->sides[D3D12_DRAWING].textures_dirty = d->sides[D3D12_DRAWING].samplers_dirty = true;
    return FX_RHI_OK;
}

/* ---- Upscaling ---------------------------------------------------------- */

/* AMD's library records into the open list with heaps, root signatures and
 * pipelines of its own: told colour, depth and motion are where shaders read
 * them and the output where they write it, it leaves them there again. The
 * list is then told this device's heaps and root signatures, and everything
 * bound, again. A history made for other sizes or flags goes once the GPU is
 * done with what is recorded. */
static fx_rhi_result upscale(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    const fx_rhi_upscale_desc *u = fx_rhi_upscale_of(device, c->slot);
    if (!u || !d->upscaler || d->list_queue != D3D12_GRAPHICS) return FX_RHI_UNSUPPORTED;
    d3d12_texture *textures[FX_RHI__FFX_IMAGES] = {texture_native(device, u->color), texture_native(device, u->depth), texture_native(device, u->motion),
                                                   texture_native(device, u->output)};
    fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES];
    for (uint32_t i = 0; i < FX_RHI__FFX_IMAGES; i++) images[i] = (fx_rhi__ffx_image){textures[i]->resource, textures[i]->format, textures[i]->width, textures[i]->height};
    d3d12_texture *output = textures[FX_RHI__FFX_OUTPUT];
    fx_rhi_result r;
    if (!fx_rhi__ffx_fits(output->history, u, images)) {
        if ((r = restart_after(d, true))) return r;
        fx_rhi__ffx_forget(d->upscaler, output->history);
        output->history = NULL;
    }
    /* Each back where it was: its rest, or where a barrier of this submit put an outside one. */
    D3D12_RESOURCE_STATES was[FX_RHI__FFX_IMAGES];
    for (uint32_t i = 0; i < FX_RHI__FFX_IMAGES; i++) was[i] = textures[i]->state;
    for (uint32_t i = 0; i < FX_RHI__FFX_IMAGES; i++)
        fx_rhi__d3d12_transition(d, textures[i], i == FX_RHI__FFX_OUTPUT ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_SAMPLED);
    fx_rhi__ffx_device told = {d->device, NULL, NULL};
    r = fx_rhi__ffx_upscale(d->upscaler, &told, &output->history, d->list, u, images);
    fx_rhi__d3d12_open_list(d, d->list, true);
    say_again(d);
    for (uint32_t i = 0; i < FX_RHI__FFX_IMAGES; i++) fx_rhi__d3d12_transition(d, textures[i], was[i]);
    return r;
}

/* ---- Indirect ----------------------------------------------------------- */

/* The signature of a kind of command at a stride, made the first time. */
static fx_rhi_result signature_of(d3d12_device *d, D3D12_INDIRECT_ARGUMENT_TYPE kind, uint32_t stride, ID3D12CommandSignature **out) {
    for (uint32_t i = 0; i < d->signature_count; i++)
        if (d->signatures[i].kind == kind && d->signatures[i].stride == stride) return *out = d->signatures[i].signature, FX_RHI_OK;
    d3d12_signature *grown = realloc(d->signatures, (d->signature_count + 1) * sizeof *grown);
    if (!grown) return FX_RHI_OUT_OF_MEMORY;
    d->signatures = grown;
    D3D12_INDIRECT_ARGUMENT_DESC argument = {.Type = kind};
    D3D12_COMMAND_SIGNATURE_DESC desc = {stride, 1, &argument, 0};
    if (FAILED(ID3D12Device_CreateCommandSignature(d->device, &desc, NULL, &fx_rhi_iid_d3d12_signature, (void **)out))) return FX_RHI_FAILED;
    d->signatures[d->signature_count++] = (d3d12_signature){kind, stride, *out};
    return FX_RHI_OK;
}

/* As many commands as draw_count, or as the count buffer says up to it. */
static fx_rhi_result run_indirect(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c, D3D12_INDIRECT_ARGUMENT_TYPE kind, uint32_t size) {
    d3d12_buffer *arguments = buffer_native(device, c->handle);
    d3d12_buffer *count = c->u.indirect.count_buffer ? buffer_native(device, c->u.indirect.count_buffer) : NULL;
    fx_rhi__d3d12_use(d, arguments);
    if (count) fx_rhi__d3d12_use(d, count);
    ID3D12CommandSignature *signature;
    uint32_t stride = c->u.indirect.stride > size ? c->u.indirect.stride : size;
    fx_rhi_result r = signature_of(d, kind, stride, &signature);
    bool dispatch = kind == D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
    if (!r) r = prepare(d, dispatch ? D3D12_DISPATCHING : D3D12_DRAWING);
    if (r) return r;
    if (dispatch && d->sides[D3D12_DISPATCHING].scene) fx_rhi__d3d12_before_tracing(d);
    ID3D12GraphicsCommandList_ExecuteIndirect(d->list, signature, c->u.indirect.draw_count, arguments->current.resource, c->u.indirect.offset,
                                              count ? count->current.resource : NULL, c->u.indirect.count_offset);
    return FX_RHI_OK;
}

/* ---- Submit ------------------------------------------------------------- */

static fx_rhi_result draw(d3d12_device *d, const fx_rhi_command *c, bool indexed) {
    fx_rhi_result r = prepare(d, D3D12_DRAWING);
    if (r) return r;
    if (indexed) ID3D12GraphicsCommandList_DrawIndexedInstanced(d->list, c->u.draw.count, c->u.draw.instances, c->u.draw.first, c->u.draw.base_vertex, 0);
    else ID3D12GraphicsCommandList_DrawInstanced(d->list, c->u.draw.count, c->u.draw.instances, c->u.draw.first, 0);
    return FX_RHI_OK;
}

static fx_rhi_result run(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    fx_rhi_result r;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: fx_rhi__d3d12_mark_pass(d); return begin_pass(d, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: fx_rhi__d3d12_end_target(d); return FX_RHI_OK;
    case FX_RHI_CMD_SET_PIPELINE: set_pipeline(d, fx_rhi_pipeline_of(device, c->handle)->native); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VIEWPORT: {
        const fx_rhi_viewport *v = &c->u.viewport;
        d->viewport = (D3D12_VIEWPORT){v->x, v->y, v->width, v->height, v->min_depth, v->max_depth};
        ID3D12GraphicsCommandList_RSSetViewports(d->list, 1, &d->viewport);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_SCISSOR: {
        const fx_rhi_rect *rect = &c->u.scissor;
        if (c->slot) set_rect(d, rect->x, rect->y, rect->x + (LONG)rect->width, rect->y + (LONG)rect->height);
        else set_rect(d, 0, 0, (LONG)d->target.width, (LONG)d->target.height);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_VERTEX_BUFFER: {
        if (c->slot >= D3D12_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        d3d12_buffer *b = buffer_native(device, c->handle);
        fx_rhi__d3d12_use(d, b);
        d->vertex_views[c->slot] = (D3D12_VERTEX_BUFFER_VIEW){b->current.address + c->u.range.offset, b->size - c->u.range.offset, 0};
        d->bindings_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_INDEX_BUFFER: set_index_buffer(d, buffer_native(device, c->handle), c); return FX_RHI_OK;
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: return set_uniform_buffer(d, buffer_native(device, c->handle), c);
    case FX_RHI_CMD_SET_STORAGE_BUFFER: return set_storage_buffer(d, buffer_native(device, c->handle), c);
    case FX_RHI_CMD_SET_TEXTURE: set_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_SET_STORAGE_TEXTURE: set_storage_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_SET_BINDLESS: set_bindless(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_DRAW: return draw(d, c, false);
    case FX_RHI_CMD_DRAW_INDEXED: return draw(d, c, true);
    case FX_RHI_CMD_DRAW_INDIRECT: return run_indirect(d, device, c, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW, sizeof(fx_rhi_draw_arguments));
    case FX_RHI_CMD_DRAW_INDEXED_INDIRECT:
        return run_indirect(d, device, c, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED, sizeof(fx_rhi_draw_indexed_arguments));
    case FX_RHI_CMD_DRAW_MESH:
        if ((r = prepare(d, D3D12_DRAWING))) return r;
        ID3D12GraphicsCommandList6_DispatchMesh(d->list6, c->u.groups.x, c->u.groups.y, c->u.groups.z);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_MESH_INDIRECT:
        return run_indirect(d, device, c, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH, sizeof(fx_rhi_dispatch_arguments));
    case FX_RHI_CMD_DISPATCH:
        if ((r = prepare(d, D3D12_DISPATCHING))) return r;
        if (d->sides[D3D12_DISPATCHING].scene) fx_rhi__d3d12_before_tracing(d);
        ID3D12GraphicsCommandList_Dispatch(d->list, c->u.groups.x, c->u.groups.y, c->u.groups.z);
        return FX_RHI_OK;
    case FX_RHI_CMD_DISPATCH_INDIRECT: return run_indirect(d, device, c, D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, sizeof(fx_rhi_dispatch_arguments));
    case FX_RHI_CMD_BARRIER: barrier(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_GENERATE_MIPS: return generate_mips(d, texture_native(device, (fx_rhi_texture){c->handle}));
    case FX_RHI_CMD_UPSCALE: return upscale(d, device, c);
    case FX_RHI_CMD_BUILD_RAY_MESH:
        return fx_rhi__d3d12_build_ray_mesh(d, fx_rhi_ray_mesh_of(device, c->handle)->native, buffer_native(device, c->sampler),
                                            buffer_native(device, c->u.ray_mesh.index_buffer), c);
    case FX_RHI_CMD_COMPACT_RAY_MESH: return fx_rhi__d3d12_compact_ray_mesh(d, fx_rhi_ray_mesh_of(device, c->handle)->native);
    case FX_RHI_CMD_BUILD_RAY_SCENE:
        return fx_rhi__d3d12_build_ray_scene(d, fx_rhi_ray_scene_of(device, c->handle)->native,
                                             c->u.ray_instances.count ? buffer_native(device, c->sampler) : NULL, c);
    case FX_RHI_CMD_SET_RAY_SCENE: set_ray_scene(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_NAME: fx_rhi__d3d12_mark_name(d, fx_rhi_name_of(c), c->slot); return FX_RHI_OK;
    case FX_RHI_CMD_TIMESTAMP: {
        /* The marks are the direct queue's: its clock is the one they read. */
        if (!d->query_heap || d->list_queue != D3D12_GRAPHICS) return FX_RHI_OK;
        bool first;
        uint32_t query = fx_rhi_timing_write(&d->timing, c->slot, &first);
        ID3D12GraphicsCommandList_EndQuery(d->list, d->query_heap, D3D12_QUERY_TYPE_TIMESTAMP, query);
        return FX_RHI_OK;
    }
    }
    return FX_RHI_INVALID_ARGUMENT;
}

static fx_rhi_result record(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    reset_bindings(d);
    d->rays.built_count = 0;
    if (count) fx_rhi__d3d12_mark_submit(d, commands[0].kind);
    fx_rhi_result r = FX_RHI_OK;
    for (size_t i = 0; i < count && !r; i++)
        if ((r = run(d, device, &commands[i], passes))) fx_rhi_stopped_at(device, i);
    return r;
}

/* Into the open list, the outside textures handed back after it; executed
 * every D3D12_MAX_LISTS submits so a program that never presents or reads
 * back still gets its work done. */
fx_rhi_result fx_rhi__d3d12_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    d3d12_device *d = impl;
    if (d->lost) return FX_RHI_DEVICE_LOST;
    fx_rhi_result r = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    if (r) return r;
    if (!(r = record(d, device, commands, count, passes)) && (r = fx_rhi__d3d12_ask_sizes(d))) fx_rhi_stopped_at(device, count);
    if (r) {
        fx_rhi__d3d12_abandon(d);
        return r;
    }
    fx_rhi__d3d12_hand_back(d);
    return ++d->lists >= D3D12_MAX_LISTS ? fx_rhi__d3d12_execute(d) : FX_RHI_OK;
}

/* Recorded into the compute queue's next list and executed whatever
 * happened, so the states kept for its list stay true; behind the direct
 * queue's value where there is one (it went out with a fence: it was
 * executed), and behind the bytes copied up to buffers so far, the open
 * list executed first where they are in it. */
static fx_rhi_result submit_compute(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, uint64_t wait_value,
                                    uint64_t *done) {
    d3d12_compute *c = &d->compute;
    if (d->lost) return FX_RHI_DEVICE_LOST;
    fx_rhi_result r = d->recording && d->uploaded > d->fence_value ? fx_rhi__d3d12_execute(d) : FX_RHI_OK;
    if (r) return r;
    if (d->uploaded > wait_value && !fx_rhi__d3d12_done(d, D3D12_GRAPHICS, d->uploaded)) wait_value = d->uploaded;
    c->at = (c->at + 1) % D3D12_SLOTS;
    if ((r = fx_rhi__d3d12_wait(d, D3D12_COMPUTE, c->values[c->at]))) return r;
    ID3D12CommandAllocator *allocator = c->allocators[c->at];
    if (FAILED(ID3D12CommandAllocator_Reset(allocator)) || FAILED(ID3D12GraphicsCommandList_Reset(c->list, allocator, NULL))) return FX_RHI_FAILED;
    fx_rhi__d3d12_open_list(d, c->list, false);
    d->list = c->list, d->list_queue = D3D12_COMPUTE;
    r = record(d, device, commands, count, NULL);
    fx_rhi__d3d12_mark_end(d);
    d->list = d->graphics_list, d->list_queue = D3D12_GRAPHICS;
    HRESULT hr = ID3D12GraphicsCommandList_Close(c->list);
    if (SUCCEEDED(hr) && wait_value) hr = ID3D12CommandQueue_Wait(c->queue, d->fence, wait_value);
    if (FAILED(hr)) return fx_rhi__d3d12_refused(d, hr, false);
    ID3D12CommandList *lists[1] = {(ID3D12CommandList *)c->list};
    ID3D12CommandQueue_ExecuteCommandLists(c->queue, 1, lists);
    if (FAILED(hr = ID3D12CommandQueue_Signal(c->queue, c->fence, ++c->fence_value))) return fx_rhi__d3d12_refused(d, hr, true);
    c->values[c->at] = *done = c->fence_value;
    fx_rhi__d3d12_done(d, D3D12_COMPUTE, c->fence_value); /* asks, as execute does, whether there is a card still */
    return d->lost ? FX_RHI_DEVICE_LOST : r;
}

/* On the direct queue: what is recorded so far goes ahead of a wait for the
 * compute queue, this list behind it; executed, so its fence is signalled. */
fx_rhi_result fx_rhi__d3d12_submit_to(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                                      fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done) {
    d3d12_device *d = impl;
    if (queue == FX_RHI_QUEUE_COMPUTE) return submit_compute(d, device, commands, count, wait_queue == FX_RHI_QUEUE_GRAPHICS ? wait_value : 0, done);
    fx_rhi_result r;
    if (wait_value && wait_queue == FX_RHI_QUEUE_COMPUTE) {
        if ((r = fx_rhi__d3d12_flush(d))) return r;
        HRESULT hr = ID3D12CommandQueue_Wait(d->queue, d->compute.fence, wait_value);
        if (FAILED(hr)) return fx_rhi__d3d12_refused(d, hr, false);
    }
    if ((r = fx_rhi__d3d12_submit(d, device, commands, count, passes)) || (r = fx_rhi__d3d12_flush(d))) return r;
    *done = d->fence_value;
    return FX_RHI_OK;
}

bool fx_rhi__d3d12_fence_reached(void *impl, fx_rhi_queue queue, uint64_t value) { return fx_rhi__d3d12_done(impl, queue, value); }

/* A value no list signals is never reached: refused rather than waited for. */
fx_rhi_result fx_rhi__d3d12_wait_fence(void *impl, fx_rhi_queue queue, uint64_t value) {
    d3d12_device *d = impl;
    return value >= d3d12_next(d, queue) ? FX_RHI_INVALID_ARGUMENT : fx_rhi__d3d12_wait(d, queue, value);
}
