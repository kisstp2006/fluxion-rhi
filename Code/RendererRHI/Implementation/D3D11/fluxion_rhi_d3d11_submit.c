/* SPDX-License-Identifier: BSL-1.0 */
/* A frame's commands, said to the immediate context. Each call goes through
 * the runtime, which checks it before the driver sees it, so what the context
 * already has is not said again; what is remembered is forgotten at every
 * submit, as the device's copies and readbacks between go through it too. */
#include "fluxion_rhi_d3d11.h"

/* Nothing sampled stays bound into the next pass, whose target it may be:
 * only the slots bound since the last time, on both stages. */
static void unbind_views(d3d11_device *d) {
    uint32_t n = d->views_bound;
    if (!n) return;
    static ID3D11ShaderResourceView *const none[FX_RHI_MAX_TEXTURE_SLOTS];
    ID3D11DeviceContext_PSSetShaderResources(d->context, 0, n, (ID3D11ShaderResourceView **)none);
    ID3D11DeviceContext_VSSetShaderResources(d->context, 0, n, (ID3D11ShaderResourceView **)none);
    memset(d->said.views, 0, sizeof d->said.views);
    d->views_bound = 0;
}

static void set_rect(d3d11_device *d, LONG left, LONG top, LONG right, LONG bottom) {
    D3D11_RECT r = {left, top, right, bottom};
    ID3D11DeviceContext_RSSetScissorRects(d->context, 1, &r);
}

static void *native_of_texture(fx_rhi_device *device, fx_rhi_texture t) { return fx_rhi_texture_of(device, t.bits)->native; }
static void *native_of_surface(fx_rhi_device *device, fx_rhi_surface s) { return fx_rhi_surface_of(device, s.bits)->native; }

static fx_rhi_result begin_pass(d3d11_device *d, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    ID3D11DeviceContext *ctx = d->context;
    unbind_views(d);
    ID3D11RenderTargetView *views[FX_RHI_MAX_COLOR_ATTACHMENTS] = {0};
    uint32_t count = pass->color_count, extent[2] = {0, 0};
    d->resolve_count = 0;
    for (uint32_t i = 0; i < count; i++) {
        const fx_rhi_color_attachment *a = &pass->colors[i];
        d3d11_texture *source = NULL;
        uint32_t size[2];
        if (a->surface.bits) {
            d3d11_surface *s = native_of_surface(device, a->surface);
            views[i] = s->rtv;
            size[0] = s->width, size[1] = s->height;
        } else {
            source = native_of_texture(device, a->texture);
            fx_rhi_result r = fx_rhi__d3d11_target_view(d, source, a->mip_level, a->layer, (ID3D11View **)&views[i]);
            if (r) return r;
            size[0] = fx_rhi_mip_extent(source->width, a->mip_level), size[1] = fx_rhi_mip_extent(source->height, a->mip_level);
        }
        if (!extent[0]) extent[0] = size[0], extent[1] = size[1];
        if (!a->resolve_texture.bits && !a->resolve_surface.bits) continue;
        /* Only a multisampled texture resolves, its first subresource all of it. */
        if (!source) return FX_RHI_INVALID_ARGUMENT;
        ID3D11Resource *destination;
        if (a->resolve_texture.bits) {
            destination = ((d3d11_texture *)native_of_texture(device, a->resolve_texture))->resource;
        } else {
            /* A swap chain has one format and one size, and a resolve converts neither. */
            d3d11_surface *s = native_of_surface(device, a->resolve_surface);
            if (source->format != FX_RHI_RGBA8_UNORM || s->width != size[0] || s->height != size[1]) return FX_RHI_INVALID_ARGUMENT;
            destination = (ID3D11Resource *)s->back_buffer;
        }
        d->resolves[d->resolve_count++] = (d3d11_resolve){source->resource, destination, source->native->target};
    }

    ID3D11DepthStencilView *dsv = NULL;
    const fx_rhi_depth_attachment *depth = &pass->depth;
    d3d11_texture *depth_texture = NULL;
    if (depth->texture.bits) {
        depth_texture = native_of_texture(device, depth->texture);
        fx_rhi_result r = fx_rhi__d3d11_target_view(d, depth_texture, depth->mip_level, depth->layer, (ID3D11View **)&dsv);
        if (r) return r;
        if (!extent[0]) extent[0] = fx_rhi_mip_extent(depth_texture->width, depth->mip_level), extent[1] = fx_rhi_mip_extent(depth_texture->height, depth->mip_level);
    }
    if (!extent[0]) return FX_RHI_INVALID_ARGUMENT;

    ID3D11DeviceContext_OMSetRenderTargets(ctx, count, count ? views : NULL, dsv);
    for (uint32_t i = 0; i < count; i++)
        if (pass->colors[i].load == FX_RHI_LOAD_CLEAR) ID3D11DeviceContext_ClearRenderTargetView(ctx, views[i], pass->colors[i].clear_color);
    if (dsv && depth->load == FX_RHI_LOAD_CLEAR) {
        UINT flags = D3D11_CLEAR_DEPTH | (fx_rhi_format_describe(depth_texture->format)->stencil ? D3D11_CLEAR_STENCIL : 0);
        ID3D11DeviceContext_ClearDepthStencilView(ctx, dsv, flags, depth->clear_depth, depth->clear_stencil);
    }
    d->target_width = extent[0], d->target_height = extent[1];
    D3D11_VIEWPORT viewport = {0, 0, (float)extent[0], (float)extent[1], 0, 1};
    ID3D11DeviceContext_RSSetViewports(ctx, 1, &viewport);
    set_rect(d, 0, 0, (LONG)extent[0], (LONG)extent[1]);
    d->pipeline = NULL;
    memset(d->vertex_bindings, 0, sizeof d->vertex_bindings);
    d->bindings_dirty = true;
    return FX_RHI_OK;
}

/* Unbound what the pass drew into and read from, so the next can sample this
 * one's target, and what is resolved is not still a target. */
static void end_pass(d3d11_device *d) {
    ID3D11DeviceContext *ctx = d->context;
    ID3D11DeviceContext_OMSetRenderTargets(ctx, 0, NULL, NULL);
    unbind_views(d);
    for (uint32_t i = 0; i < d->resolve_count; i++)
        ID3D11DeviceContext_ResolveSubresource(ctx, d->resolves[i].destination, 0, d->resolves[i].source, 0, d->resolves[i].format);
    d->resolve_count = 0;
    d->pipeline = NULL;
}

static void bind_pipeline(d3d11_device *d, d3d11_pipeline *p) {
    /* The same one again: all it says is said. */
    if (d->pipeline == p) return;
    d->pipeline = p;
    d->bindings_dirty = true;
    ID3D11DeviceContext *ctx = d->context;
    d3d11_said *said = &d->said;
    if (!(said->known & SAID_LAYOUT) || said->layout != p->layout) {
        said->known |= SAID_LAYOUT, said->layout = p->layout;
        ID3D11DeviceContext_IASetInputLayout(ctx, p->layout);
    }
    if (said->vertex != p->vertex) ID3D11DeviceContext_VSSetShader(ctx, said->vertex = p->vertex, NULL, 0);
    if (said->pixel != p->pixel) ID3D11DeviceContext_PSSetShader(ctx, said->pixel = p->pixel, NULL, 0);
    if (said->blend != p->blend) ID3D11DeviceContext_OMSetBlendState(ctx, said->blend = p->blend, NULL, 0xFFFFFFFF);
    if (said->rasterizer != p->rasterizer) ID3D11DeviceContext_RSSetState(ctx, said->rasterizer = p->rasterizer);
    if (said->depth != p->depth) ID3D11DeviceContext_OMSetDepthStencilState(ctx, said->depth = p->depth, 0);
    if (!(said->known & SAID_TOPOLOGY) || said->topology != p->topology) {
        said->known |= SAID_TOPOLOGY;
        ID3D11DeviceContext_IASetPrimitiveTopology(ctx, said->topology = p->topology);
    }
}

/* The bound vertex buffers with the pipeline's strides, which is why this
 * waits for the draw: a buffer may be bound before its pipeline is set. The
 * run of slots from the first that changed to the last, in one call. */
static void flush_bindings(d3d11_device *d) {
    if (!d->bindings_dirty || !d->pipeline) return;
    d->bindings_dirty = false;
    const UINT *strides = d->pipeline->strides;
    ID3D11Buffer *buffers[D3D11_VERTEX_SLOTS];
    UINT offsets[D3D11_VERTEX_SLOTS];
    uint32_t low = D3D11_VERTEX_SLOTS, high = 0;
    for (uint32_t i = 0; i < D3D11_VERTEX_SLOTS; i++) {
        buffers[i] = d->vertex_bindings[i].buffer, offsets[i] = d->vertex_bindings[i].offset;
        d3d11_vertex_said now = {buffers[i], strides[i], offsets[i]}, *was = &d->said.vertex_slots[i];
        if ((d->said.vertex_known >> i & 1) && !memcmp(was, &now, sizeof now)) continue;
        *was = now;
        d->said.vertex_known |= 1u << i;
        if (i < low) low = i;
        high = i + 1;
    }
    if (low < high) ID3D11DeviceContext_IASetVertexBuffers(d->context, low, high - low, buffers + low, strides + low, offsets + low);
}

static void set_uniform(d3d11_device *d, uint32_t slot, ID3D11Buffer *buffer) {
    ID3D11DeviceContext_VSSetConstantBuffers(d->context, slot, 1, &buffer);
    ID3D11DeviceContext_PSSetConstantBuffers(d->context, slot, 1, &buffer);
}

/* A part of a uniform buffer as the block at a slot: from its offset on 11.1,
 * copied into the slot's own buffer before it. */
static fx_rhi_result bind_range(d3d11_device *d, uint32_t slot, d3d11_buffer *b, uint32_t offset, uint32_t size) {
    ID3D11DeviceContext *ctx = d->context;
    d3d11_uniform_said *said = &d->said.uniforms[slot];
    if (!size) size = (uint32_t)(b->size - offset);
    if (d->context1) {
        UINT first = offset / 16, count = ((size + 255) & ~255u) / 16;
        if (said->buffer == b->buffer && said->first == first && said->count == count) return FX_RHI_OK;
        /* The same buffer at another offset some runtimes take for the
         * binding it has: the slot is emptied first. */
        if (!said->buffer || said->buffer == b->buffer) set_uniform(d, slot, NULL);
        *said = (d3d11_uniform_said){b->buffer, first, count};
        ID3D11DeviceContext1_VSSetConstantBuffers1(d->context1, slot, 1, &b->buffer, &first, &count);
        ID3D11DeviceContext1_PSSetConstantBuffers1(d->context1, slot, 1, &b->buffer, &first, &count);
        return FX_RHI_OK;
    }
    if (!b->shadow) return FX_RHI_UNSUPPORTED;
    ID3D11Buffer **scratch = &d->range_buffers[slot];
    if (!*scratch) {
        D3D11_BUFFER_DESC bd = {FX_RHI_MAX_UNIFORM_RANGE, D3D11_USAGE_DYNAMIC, D3D11_BIND_CONSTANT_BUFFER, D3D11_CPU_ACCESS_WRITE, 0, 0};
        if (FAILED(ID3D11Device_CreateBuffer(d->device, &bd, NULL, scratch))) return FX_RHI_FAILED;
    }
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (FAILED(ID3D11DeviceContext_Map(ctx, (ID3D11Resource *)*scratch, 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) return FX_RHI_FAILED;
    memcpy(mapped.pData, b->shadow + offset, size);
    ID3D11DeviceContext_Unmap(ctx, (ID3D11Resource *)*scratch, 0);
    /* The slot's own buffer, bound once and then only written. */
    if (said->buffer != *scratch || said->count) {
        *said = (d3d11_uniform_said){*scratch, 0, 0};
        set_uniform(d, slot, *scratch);
    }
    return FX_RHI_OK;
}

static fx_rhi_result set_uniform_buffer(d3d11_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    if (c->slot >= D3D11_UNIFORM_SLOTS) return FX_RHI_UNSUPPORTED;
    d3d11_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
    if (c->u.range.offset || c->u.range.size) return bind_range(d, c->slot, b, c->u.range.offset, c->u.range.size);
    d3d11_uniform_said *said = &d->said.uniforms[c->slot];
    if (said->buffer == b->buffer && !said->first && !said->count) return FX_RHI_OK;
    *said = (d3d11_uniform_said){b->buffer, 0, 0};
    set_uniform(d, c->slot, b->buffer);
    return FX_RHI_OK;
}

static void set_texture(d3d11_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    ID3D11DeviceContext *ctx = d->context;
    uint32_t slot = c->slot;
    ID3D11ShaderResourceView *srv = ((d3d11_texture *)fx_rhi_texture_of(device, c->handle)->native)->srv;
    ID3D11SamplerState *state = ((d3d11_sampler *)fx_rhi_sampler_of(device, c->sampler))->state;
    if (!srv || d->said.views[slot] != srv) {
        ID3D11DeviceContext_PSSetShaderResources(ctx, slot, 1, &srv);
        ID3D11DeviceContext_VSSetShaderResources(ctx, slot, 1, &srv);
        d->said.views[slot] = srv;
        if (slot >= d->views_bound) d->views_bound = slot + 1;
    }
    if (d->said.samplers[slot] != state) {
        ID3D11DeviceContext_PSSetSamplers(ctx, slot, 1, &state);
        ID3D11DeviceContext_VSSetSamplers(ctx, slot, 1, &state);
        d->said.samplers[slot] = state;
    }
}

static fx_rhi_result run(d3d11_device *d, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    ID3D11DeviceContext *ctx = d->context;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(d, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: end_pass(d); return FX_RHI_OK;
    case FX_RHI_CMD_SET_PIPELINE: bind_pipeline(d, fx_rhi_pipeline_of(device, c->handle)->native); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VIEWPORT: {
        const fx_rhi_viewport *v = &c->u.viewport;
        D3D11_VIEWPORT viewport = {v->x, v->y, v->width, v->height, v->min_depth, v->max_depth};
        ID3D11DeviceContext_RSSetViewports(ctx, 1, &viewport);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_SCISSOR: {
        const fx_rhi_rect *r = &c->u.scissor;
        if (c->slot) set_rect(d, r->x, r->y, r->x + (LONG)r->width, r->y + (LONG)r->height);
        else set_rect(d, 0, 0, (LONG)d->target_width, (LONG)d->target_height);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_VERTEX_BUFFER:
        if (c->slot >= D3D11_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        d->vertex_bindings[c->slot] = (d3d11_binding){((d3d11_buffer *)fx_rhi_buffer_of(device, c->handle)->native)->buffer, c->u.range.offset};
        d->bindings_dirty = true;
        return FX_RHI_OK;
    case FX_RHI_CMD_SET_INDEX_BUFFER: {
        ID3D11Buffer *buffer = ((d3d11_buffer *)fx_rhi_buffer_of(device, c->handle)->native)->buffer;
        DXGI_FORMAT format = c->slot == FX_RHI_INDEX_U16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
        d3d11_said *said = &d->said;
        if ((said->known & SAID_INDEX) && said->index == buffer && said->index_format == format) return FX_RHI_OK;
        said->known |= SAID_INDEX, said->index = buffer, said->index_format = format;
        ID3D11DeviceContext_IASetIndexBuffer(ctx, buffer, format, 0);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: return set_uniform_buffer(d, device, c);
    case FX_RHI_CMD_SET_TEXTURE: set_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_DRAW:
        flush_bindings(d);
        ID3D11DeviceContext_DrawInstanced(ctx, c->u.draw.count, c->u.draw.instances, c->u.draw.first, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_INDEXED:
        flush_bindings(d);
        ID3D11DeviceContext_DrawIndexedInstanced(ctx, c->u.draw.count, c->u.draw.instances, c->u.draw.first, c->u.draw.base_vertex, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_GENERATE_MIPS: {
        /* Only asked of a texture create_texture made fillable. */
        ID3D11ShaderResourceView *srv = ((d3d11_texture *)fx_rhi_texture_of(device, c->handle)->native)->srv;
        if (!srv) return FX_RHI_INVALID_ARGUMENT;
        ID3D11DeviceContext_GenerateMips(ctx, srv);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_TIMESTAMP: {
        if (!d->timed) return FX_RHI_OK;
        bool first;
        uint32_t query = fx_rhi_timing_write(&d->timing, c->slot, &first);
        /* A set's clock is read only where it held steady from its first mark to its close. */
        if (first) ID3D11DeviceContext_Begin(ctx, (ID3D11Asynchronous *)d->disjoint[d->timing.at]);
        ID3D11DeviceContext_End(ctx, (ID3D11Asynchronous *)d->stamps[query]);
        return FX_RHI_OK;
    }
    }
    return FX_RHI_INVALID_ARGUMENT;
}

fx_rhi_result fx_rhi__d3d11_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    d3d11_device *d = impl;
    memset(&d->said, 0, sizeof d->said);
    d->views_bound = FX_RHI_MAX_TEXTURE_SLOTS; /* not known: all of them */
    d->pipeline = NULL;
    fx_rhi_result result = FX_RHI_OK;
    for (size_t i = 0; i < count && result == FX_RHI_OK; i++) result = run(d, device, &commands[i], passes);
    if (result == FX_RHI_OK && d->debug && FX_D3D_FAILED(fx_d3d_d3d11_removed_reason(d->device))) result = FX_RHI_DEVICE_LOST;
    return result;
}
