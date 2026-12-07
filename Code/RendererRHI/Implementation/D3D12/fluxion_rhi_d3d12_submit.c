/* SPDX-License-Identifier: BSL-1.0 */
/* A frame's commands, recorded into the open list: passes and their
 * targets' states, bindings said only when they change, tables copied into
 * the ring at the draw that needs them, chains of levels drawn. */
#include "fluxion_rhi_d3d12.h"

static void *texture_native(fx_rhi_device *device, fx_rhi_texture t) { return fx_rhi_texture_of(device, t.bits)->native; }
static void *surface_native(fx_rhi_device *device, fx_rhi_surface s) { return fx_rhi_surface_of(device, s.bits)->native; }
static d3d12_buffer *buffer_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_buffer_of(device, handle)->native; }

static void set_rect(d3d12_device *d, LONG left, LONG top, LONG right, LONG bottom) {
    d->scissor = (D3D12_RECT){left, top, right, bottom};
    ID3D12GraphicsCommandList_RSSetScissorRects(d->list, 1, &d->scissor);
}

static void bind_target(d3d12_device *d) {
    const d3d12_target *tg = &d->target;
    ID3D12GraphicsCommandList_OMSetRenderTargets(d->list, tg->count, tg->count ? tg->rtvs : NULL, FALSE, tg->has_dsv ? &tg->dsv : NULL);
    ID3D12GraphicsCommandList_RSSetViewports(d->list, 1, &d->viewport);
    ID3D12GraphicsCommandList_RSSetScissorRects(d->list, 1, &d->scissor);
}

static void set_pipeline_state(d3d12_device *d, ID3D12PipelineState *pso, D3D_PRIMITIVE_TOPOLOGY topology) {
    ID3D12GraphicsCommandList_SetPipelineState(d->list, pso);
    ID3D12GraphicsCommandList_IASetPrimitiveTopology(d->list, topology);
}

/* What every slot says at the start of a submit: nothing bound, which reads
 * as zero, and a plain sampler. */
static void reset_bindings(d3d12_device *d) {
    d->pipeline = NULL;
    d->used_count = 0;
    memset(d->vertex_views, 0, sizeof d->vertex_views);
    memset(d->said_views, 0xFF, sizeof d->said_views);
    d->bindings_dirty = true;
    memset(&d->index_view, 0, sizeof d->index_view);
    memset(d->uniforms, 0, sizeof d->uniforms);
    D3D12_CPU_DESCRIPTOR_HANDLE plain = d3d12_at(d->sampler_start, D3D12_PLAIN_SAMPLER, d->sampler_step);
    for (uint32_t i = 0; i < D3D12_TEXTURE_SLOTS; i++) d->textures[i] = d->srv_start, d->samplers[i] = plain;
    d->textures_dirty = d->samplers_dirty = true;
}

/* The ring ran out mid-submit: what is recorded executed, a new recording
 * told everything bound so far again. */
static fx_rhi_result restart(d3d12_device *d) {
    fx_rhi_result r = fx_rhi__d3d12_execute(d);
    if (!r) r = fx_rhi__d3d12_begin_recording(d);
    if (r) return r;
    for (uint32_t i = 0; i < d->used_count; i++) d->used[i]->current.busy = d->fence_value + 1;
    if (d->in_pass) bind_target(d);
    if (d->pipeline) set_pipeline_state(d, d->pipeline->pso, d->pipeline->topology);
    memset(d->said_views, 0xFF, sizeof d->said_views);
    d->bindings_dirty = true;
    if (d->index_view.BufferLocation) ID3D12GraphicsCommandList_IASetIndexBuffer(d->list, &d->index_view);
    for (UINT i = 0; i < D3D12_UNIFORM_SLOTS; i++)
        if (d->uniforms[i]) ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(d->list, i, d->uniforms[i]);
    d->textures_dirty = d->samplers_dirty = true;
    return FX_RHI_OK;
}

/* A table of handles into the next part of its ring, in one call. */
static void copy_table(d3d12_device *d, bool samplers, const D3D12_CPU_DESCRIPTOR_HANDLE *from) {
    uint32_t *used = samplers ? &d->ring_sampler_used : &d->ring_srv_used;
    uint32_t base = d->at * (samplers ? D3D12_RING_SAMPLERS : D3D12_RING_SRVS) + *used;
    UINT step = samplers ? d->sampler_step : d->srv_step, count = D3D12_TEXTURE_SLOTS;
    D3D12_CPU_DESCRIPTOR_HANDLE to = d3d12_at(samplers ? d->ring_sampler_cpu : d->ring_srv_cpu, base, step);
    ID3D12Device_CopyDescriptors(d->device, 1, &to, &count, count, from, NULL,
                                 samplers ? D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER : D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = samplers ? d->ring_sampler_gpu : d->ring_srv_gpu;
    gpu.ptr += (UINT64)base * step;
    ID3D12GraphicsCommandList_SetGraphicsRootDescriptorTable(d->list, samplers ? D3D12_ROOT_SAMPLERS : D3D12_ROOT_TEXTURES, gpu);
    *used += D3D12_TEXTURE_SLOTS;
}

/* Room in both rings for a table each, restarting where there is none. */
static fx_rhi_result ring_room(d3d12_device *d, bool *restarted) {
    *restarted = d->ring_srv_used + D3D12_TEXTURE_SLOTS > D3D12_RING_SRVS || d->ring_sampler_used + D3D12_TEXTURE_SLOTS > D3D12_RING_SAMPLERS;
    return *restarted ? restart(d) : FX_RHI_OK;
}

/* The bound vertex buffers with the pipeline's strides, the run of slots
 * from the first that changed to the last, in one call. */
static void flush_bindings(d3d12_device *d) {
    if (!d->bindings_dirty || !d->pipeline) return;
    d->bindings_dirty = false;
    uint32_t low = D3D12_VERTEX_SLOTS, high = 0;
    for (uint32_t i = 0; i < d->pipeline->buffer_count; i++) {
        d->vertex_views[i].StrideInBytes = d->pipeline->strides[i];
        if (!memcmp(&d->vertex_views[i], &d->said_views[i], sizeof d->said_views[i])) continue;
        d->said_views[i] = d->vertex_views[i];
        if (i < low) low = i;
        high = i + 1;
    }
    if (low < high) ID3D12GraphicsCommandList_IASetVertexBuffers(d->list, low, high - low, d->vertex_views + low);
}

static fx_rhi_result prepare_draw(d3d12_device *d) {
    if (d->textures_dirty || d->samplers_dirty) {
        bool restarted;
        fx_rhi_result r = ring_room(d, &restarted);
        if (r) return r;
        if (d->textures_dirty) copy_table(d, false, d->textures);
        if (d->samplers_dirty) copy_table(d, true, d->samplers);
        d->textures_dirty = d->samplers_dirty = false;
    }
    flush_bindings(d);
    return FX_RHI_OK;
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
    if (source->format != FX_RHI_RGBA8_UNORM || s->width != source->width || s->height != source->height) return FX_RHI_INVALID_ARGUMENT;
    *out = (d3d12_resolve){NULL, s->back_buffers[IDXGISwapChain3_GetCurrentBackBufferIndex(s->chain)], source->view};
    (void)d;
    return FX_RHI_OK;
}

/* Each attachment moved to what it is drawn as and counted as it is, so a
 * pass that fails part-way ends with what it moved moved back. */
static fx_rhi_result begin_pass(d3d12_device *d, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    d3d12_target *tg = &d->target;
    memset(tg, 0, sizeof *tg);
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

/* Resolves done, then every attachment back where it waits: a texture at
 * rest, a back buffer ready to present. */
void fx_rhi__d3d12_end_target(d3d12_device *d) {
    d3d12_target *tg = &d->target;
    if (!d->in_pass) return;
    for (uint32_t i = 0; i < tg->count; i++) {
        d3d12_texture *t = tg->textures[i];
        const d3d12_resolve *v = &tg->resolves[i];
        if (v->resource) {
            fx_rhi__d3d12_transition(d, t, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
            if (v->texture) fx_rhi__d3d12_transition(d, v->texture, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            else fx_rhi__d3d12_barrier(d, v->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RESOLVE_DEST);
            ID3D12GraphicsCommandList_ResolveSubresource(d->list, v->resource, 0, t->resource, 0, v->format);
            if (v->texture) fx_rhi__d3d12_transition(d, v->texture, v->texture->rest);
            else fx_rhi__d3d12_barrier(d, v->resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_PRESENT);
        }
        if (t) fx_rhi__d3d12_transition(d, t, t->rest);
        else fx_rhi__d3d12_barrier(d, tg->resources[i], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT);
    }
    if (tg->depth) fx_rhi__d3d12_transition(d, tg->depth, tg->depth->rest);
    memset(tg, 0, sizeof *tg);
    d->in_pass = false;
}

/* ---- Bindings ----------------------------------------------------------- */

static void set_pipeline(d3d12_device *d, d3d12_pipeline *p) {
    if (d->pipeline == p) return;
    if (!d->pipeline || d->pipeline->topology != p->topology) ID3D12GraphicsCommandList_IASetPrimitiveTopology(d->list, p->topology);
    ID3D12GraphicsCommandList_SetPipelineState(d->list, p->pso);
    d->pipeline = p;
    d->bindings_dirty = true;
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
    D3D12_GPU_VIRTUAL_ADDRESS address = b->current.address + c->u.range.offset;
    if (d->uniforms[c->slot] == address) return FX_RHI_OK;
    d->uniforms[c->slot] = address;
    ID3D12GraphicsCommandList_SetGraphicsRootConstantBufferView(d->list, c->slot, address);
    return FX_RHI_OK;
}

static void set_texture(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    D3D12_CPU_DESCRIPTOR_HANDLE srv = ((d3d12_texture *)fx_rhi_texture_of(device, c->handle)->native)->srv;
    D3D12_CPU_DESCRIPTOR_HANDLE sampler = ((d3d12_sampler *)fx_rhi_sampler_of(device, c->sampler))->cpu;
    if (d->textures[c->slot].ptr != srv.ptr) d->textures[c->slot] = srv, d->textures_dirty = true;
    if (d->samplers[c->slot].ptr != sampler.ptr) d->samplers[c->slot] = sampler, d->samplers_dirty = true;
}

/* ---- Chains of levels --------------------------------------------------- */

/* Each level of each layer drawn from the one above through the scratch
 * view and the mip RTV, the two levels' states moved alone. The bindings
 * are said again afterwards. */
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
    bool said = false;
    for (uint32_t layer = 0; layer < t->layers; layer++) {
        for (uint32_t level = 1; level < t->mip_levels; level++) {
            bool restarted;
            if ((r = ring_room(d, &restarted))) return r;
            if (!said || restarted) set_pipeline_state(d, pso, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST), said = true;
            D3D12_SHADER_RESOURCE_VIEW_DESC v = {.Format = fx_rhi_d3d_format_of(t->format)->srv, .Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
            if (t->arrayed) v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY, v.Texture2DArray = (D3D12_TEX2D_ARRAY_SRV){level - 1, 1, layer, 1, 0, 0};
            else v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D, v.Texture2D = (D3D12_TEX2D_SRV){level - 1, 1, 0, 0};
            ID3D12Device_CreateShaderResourceView(d->device, t->resource, &v, scratch);
            copy_table(d, false, textures);
            copy_table(d, true, samplers);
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
    if (d->pipeline) set_pipeline_state(d, d->pipeline->pso, d->pipeline->topology);
    d->textures_dirty = d->samplers_dirty = true;
    return FX_RHI_OK;
}

/* ---- Submit ------------------------------------------------------------- */

static fx_rhi_result draw(d3d12_device *d, const fx_rhi_command *c, bool indexed) {
    fx_rhi_result r = prepare_draw(d);
    if (r) return r;
    if (indexed) ID3D12GraphicsCommandList_DrawIndexedInstanced(d->list, c->u.draw.count, c->u.draw.instances, c->u.draw.first, c->u.draw.base_vertex, 0);
    else ID3D12GraphicsCommandList_DrawInstanced(d->list, c->u.draw.count, c->u.draw.instances, c->u.draw.first, 0);
    return FX_RHI_OK;
}

static fx_rhi_result run(d3d12_device *d, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(d, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: fx_rhi__d3d12_end_target(d); return FX_RHI_OK;
    case FX_RHI_CMD_SET_PIPELINE: set_pipeline(d, fx_rhi_pipeline_of(device, c->handle)->native); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VIEWPORT: {
        const fx_rhi_viewport *v = &c->u.viewport;
        d->viewport = (D3D12_VIEWPORT){v->x, v->y, v->width, v->height, v->min_depth, v->max_depth};
        ID3D12GraphicsCommandList_RSSetViewports(d->list, 1, &d->viewport);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_SCISSOR: {
        const fx_rhi_rect *r = &c->u.scissor;
        if (c->slot) set_rect(d, r->x, r->y, r->x + (LONG)r->width, r->y + (LONG)r->height);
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
    case FX_RHI_CMD_SET_TEXTURE: set_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_DRAW: return draw(d, c, false);
    case FX_RHI_CMD_DRAW_INDEXED: return draw(d, c, true);
    case FX_RHI_CMD_GENERATE_MIPS: return generate_mips(d, texture_native(device, (fx_rhi_texture){c->handle}));
    case FX_RHI_CMD_TIMESTAMP: {
        if (!d->query_heap) return FX_RHI_OK;
        bool first;
        uint32_t query = fx_rhi_timing_write(&d->timing, c->slot, &first);
        ID3D12GraphicsCommandList_EndQuery(d->list, d->query_heap, D3D12_QUERY_TYPE_TIMESTAMP, query);
        return FX_RHI_OK;
    }
    }
    return FX_RHI_INVALID_ARGUMENT;
}

/* Into the open list; executed every D3D12_MAX_LISTS submits so a program
 * that never presents or reads back still gets its work done. */
fx_rhi_result fx_rhi__d3d12_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    d3d12_device *d = impl;
    fx_rhi_result r = d->recording ? FX_RHI_OK : fx_rhi__d3d12_begin_recording(d);
    if (r) return r;
    reset_bindings(d);
    for (size_t i = 0; i < count && !r; i++) r = run(d, device, &commands[i], passes);
    if (r) {
        fx_rhi__d3d12_abandon(d);
        return r;
    }
    return ++d->lists >= D3D12_MAX_LISTS ? fx_rhi__d3d12_execute(d) : FX_RHI_OK;
}
