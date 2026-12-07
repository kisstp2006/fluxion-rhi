/* SPDX-License-Identifier: BSL-1.0 */
/* Everything about a list that is wrong on every backend, found before any
 * backend sees it. */
#include "fluxion_rhi_internal.h"

#define REFUSE_AT(message) return fx_rhi__refuse(device, FX_RHI_INVALID_ARGUMENT, at, message)

/* What the attachments of one pass have in common, gathered as they are
 * looked at. Zero is "not known yet", and stays that for a surface, whose
 * size the platform owns and may have changed a moment ago. */
typedef struct shape { uint32_t width, height, samples; } shape;

static fx_rhi_result join(fx_rhi_device *device, size_t at, shape *s, uint32_t width, uint32_t height, uint32_t samples) {
    if (s->samples && s->samples != samples) REFUSE_AT("begin_pass: attachments with different sample counts");
    s->samples = samples;
    if (!width || !height) return FX_RHI_OK;
    if (s->width && (s->width != width || s->height != height)) REFUSE_AT("begin_pass: attachments of different sizes");
    s->width = width;
    s->height = height;
    return FX_RHI_OK;
}

/* A texture attachment's level and layer are inside it, and its size and
 * sample count are the rest of the pass's. */
static fx_rhi_result subresource(fx_rhi_device *device, size_t at, const fx_rhi_texture_entry *t, uint32_t mip, uint32_t layer, shape *s) {
    if (mip >= t->mip_levels) REFUSE_AT("begin_pass: an attachment names a mip level the texture does not have");
    if (layer >= fx_rhi_texture_slices(t, mip)) REFUSE_AT("begin_pass: an attachment names a layer, face or slice the texture does not have");
    return join(device, at, s, fx_rhi_mip_extent(t->width, mip), fx_rhi_mip_extent(t->height, mip), t->samples);
}

static fx_rhi_result color_attachment(fx_rhi_device *device, size_t at, const fx_rhi_color_attachment *c, bool only, shape *s) {
    fx_rhi_result r;
    if (!c->texture.bits == !c->surface.bits) REFUSE_AT("begin_pass: a colour attachment names a texture or a surface, and one of them");
    if (c->surface.bits) {
        if (!only) REFUSE_AT("begin_pass: a multi-attachment pass cannot target the surface");
        if (!fx_rhi__pool_get(&device->surfaces, c->surface.bits)) REFUSE_AT("begin_pass: the surface is not alive");
        if (c->mip_level || c->layer) REFUSE_AT("begin_pass: a surface has one level and one layer");
        if ((r = join(device, at, s, 0, 0, 1))) return r;
        if (c->resolve_texture.bits || c->resolve_surface.bits) REFUSE_AT("begin_pass: a surface is not multisampled, so there is nothing to resolve");
        return FX_RHI_OK;
    }
    const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->texture.bits);
    if (!t) REFUSE_AT("begin_pass: the colour texture is not alive");
    if (!(t->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the colour texture was not made with FX_RHI_USAGE_RENDER_TARGET");
    if (fx_rhi_format_describe(t->format)->depth) REFUSE_AT("begin_pass: a depth texture as a colour attachment");
    if ((r = subresource(device, at, t, c->mip_level, c->layer, s))) return r;

    if (!c->resolve_texture.bits && !c->resolve_surface.bits) return FX_RHI_OK;
    if (c->resolve_texture.bits && c->resolve_surface.bits) REFUSE_AT("begin_pass: resolve into a texture or a surface, not both");
    if (t->samples == 1) REFUSE_AT("begin_pass: resolve on an attachment that is not multisampled");
    if (c->resolve_surface.bits) {
        const fx_rhi_surface_entry *into = fx_rhi__pool_get(&device->surfaces, c->resolve_surface.bits);
        if (!into) REFUSE_AT("begin_pass: the surface to resolve into is not alive");
        uint32_t size[2];
        device->vt->surface_size(device->impl, into->native, size);
        if (size[0] != t->width || size[1] != t->height) REFUSE_AT("begin_pass: the surface to resolve into has another size");
        return FX_RHI_OK;
    }
    const fx_rhi_texture_entry *into = fx_rhi__pool_get(&device->textures, c->resolve_texture.bits);
    if (!into) REFUSE_AT("begin_pass: the texture to resolve into is not alive");
    if (into->samples != 1) REFUSE_AT("begin_pass: the texture to resolve into is itself multisampled");
    if (!(into->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the texture to resolve into was not made with FX_RHI_USAGE_RENDER_TARGET");
    if (into->format != t->format) REFUSE_AT("begin_pass: the texture to resolve into has another format");
    if (into->width != t->width || into->height != t->height) REFUSE_AT("begin_pass: the texture to resolve into has another size");
    return FX_RHI_OK;
}

static fx_rhi_result begin_pass(fx_rhi_device *device, size_t at, const fx_rhi_pass_desc *pass, uint32_t *samples) {
    fx_rhi_result r;
    if (!pass->color_count && !pass->depth.texture.bits) REFUSE_AT("begin_pass: a pass with nothing to draw into");
    if (pass->color_count > FX_RHI_MAX_COLOR_ATTACHMENTS || pass->color_count > device->caps.limits.max_color_attachments)
        REFUSE_AT("begin_pass: more colour attachments than the device's max_color_attachments");
    shape s = {0, 0, 0};
    for (uint32_t i = 0; i < pass->color_count; i++)
        if ((r = color_attachment(device, at, &pass->colors[i], pass->color_count == 1, &s))) return r;
    if (pass->depth.texture.bits) {
        const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, pass->depth.texture.bits);
        if (!t) REFUSE_AT("begin_pass: the depth texture is not alive");
        if (!(t->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the depth texture was not made with FX_RHI_USAGE_RENDER_TARGET");
        if (!fx_rhi_format_describe(t->format)->depth) REFUSE_AT("begin_pass: the depth attachment is not a depth format");
        if ((r = subresource(device, at, t, pass->depth.mip_level, pass->depth.layer, &s))) return r;
    }
    *samples = s.samples;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__validate(fx_rhi_device *device) {
    bool in_pass = false, index_bound = false;
    uint32_t pass_samples = 1, bound_slots = 0; /* a bit per vertex buffer slot */
    const fx_rhi_pipeline_entry *pipeline = NULL;
    const uint32_t alignment = device->caps.limits.uniform_offset_alignment ? device->caps.limits.uniform_offset_alignment : 1;
    fx_rhi_result r;

    for (size_t at = 0; at < device->list.count; at++) {
        const fx_rhi_command *c = &device->list.commands[at];
        switch ((fx_rhi_command_kind)c->kind) {
        case FX_RHI_CMD_BEGIN_PASS:
            if (in_pass) REFUSE_AT("begin_pass inside a pass");
            if ((r = begin_pass(device, at, &device->passes[c->slot], &pass_samples))) return r;
            in_pass = true;
            pipeline = NULL;
            bound_slots = 0;
            index_bound = false;
            break;
        case FX_RHI_CMD_END_PASS:
            if (!in_pass) REFUSE_AT("end_pass outside a pass");
            in_pass = false;
            break;
        case FX_RHI_CMD_SET_PIPELINE:
            if (!in_pass) REFUSE_AT("set_pipeline outside a pass");
            if (!(pipeline = fx_rhi__pool_get(&device->pipelines, c->handle))) REFUSE_AT("set_pipeline: the pipeline is not alive");
            break;
        case FX_RHI_CMD_SET_VIEWPORT:
        case FX_RHI_CMD_SET_SCISSOR:
            if (!in_pass) REFUSE_AT("viewport or scissor outside a pass");
            break;
        case FX_RHI_CMD_SET_VERTEX_BUFFER: {
            if (!in_pass) REFUSE_AT("set_vertex_buffer outside a pass");
            if (c->slot >= FX_RHI_MAX_VERTEX_BUFFERS) REFUSE_AT("set_vertex_buffer: slot too high");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_vertex_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_VERTEX_BUFFER) REFUSE_AT("set_vertex_buffer: not a vertex buffer");
            if (c->u.range.offset >= b->size) REFUSE_AT("set_vertex_buffer: offset past the end");
            bound_slots |= 1u << c->slot;
            break;
        }
        case FX_RHI_CMD_SET_INDEX_BUFFER: {
            if (!in_pass) REFUSE_AT("set_index_buffer outside a pass");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_index_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_INDEX_BUFFER) REFUSE_AT("set_index_buffer: not an index buffer");
            if (c->slot > FX_RHI_INDEX_U32) REFUSE_AT("set_index_buffer: no such index format");
            index_bound = true;
            break;
        }
        case FX_RHI_CMD_SET_UNIFORM_BUFFER: {
            if (!in_pass) REFUSE_AT("set_uniform_buffer outside a pass");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_uniform_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_UNIFORM_BUFFER) REFUSE_AT("set_uniform_buffer: not a uniform buffer");
            uint32_t offset = c->u.range.offset, size = c->u.range.size;
            if (offset || size) {
                if (offset % alignment) REFUSE_AT("set_uniform_buffer: the offset is not a multiple of uniform_offset_alignment");
                if (offset >= b->size) REFUSE_AT("set_uniform_buffer: the offset is past the end of the buffer");
                if (size > b->size - offset) REFUSE_AT("set_uniform_buffer: past the end of the buffer");
                if ((size ? size : b->size - offset) > FX_RHI_MAX_UNIFORM_RANGE) REFUSE_AT("set_uniform_buffer: more than 65536 bytes");
            }
            break;
        }
        case FX_RHI_CMD_SET_TEXTURE: {
            if (!in_pass) REFUSE_AT("set_texture outside a pass");
            if (c->slot >= FX_RHI_MAX_TEXTURE_SLOTS) REFUSE_AT("set_texture: past the last slot, 15");
            const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
            if (!t) REFUSE_AT("set_texture: the texture is not alive");
            if (!(t->usage & FX_RHI_USAGE_SAMPLED)) REFUSE_AT("set_texture: the texture was not made with FX_RHI_USAGE_SAMPLED");
            if (!fx_rhi__pool_get(&device->samplers, c->sampler)) REFUSE_AT("set_texture: the sampler is not alive");
            break;
        }
        case FX_RHI_CMD_DRAW:
        case FX_RHI_CMD_DRAW_INDEXED: {
            if (!in_pass) REFUSE_AT("draw outside a pass");
            if (!pipeline) REFUSE_AT("draw with no pipeline set in this pass");
            uint32_t needed = pipeline->buffer_slots >= 32 ? ~0u : (1u << pipeline->buffer_slots) - 1;
            if ((bound_slots & needed) != needed) REFUSE_AT("draw: the pipeline reads a vertex buffer slot nothing is bound to");
            if (pipeline->samples != pass_samples) REFUSE_AT("draw: the pipeline's samples are not the pass's");
            if (c->kind == FX_RHI_CMD_DRAW_INDEXED && !index_bound) REFUSE_AT("draw_indexed: no index buffer bound in this pass");
            if (!c->u.draw.count || !c->u.draw.instances) REFUSE_AT("draw: nothing to draw");
            break;
        }
        case FX_RHI_CMD_TIMESTAMP:
            if (in_pass) REFUSE_AT("timestamp inside a pass");
            if (c->slot >= FX_RHI_MAX_TIMESTAMPS) REFUSE_AT("timestamp: past the last mark, 31");
            break;
        case FX_RHI_CMD_GENERATE_MIPS: {
            if (in_pass) REFUSE_AT("generate_mips inside a pass");
            const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
            if (!t) REFUSE_AT("generate_mips: the texture is not alive");
            if (t->mip_levels < 2) REFUSE_AT("generate_mips: the texture has one mip level, so there is nothing below it to fill");
            if (t->samples != 1) REFUSE_AT("generate_mips: a multisampled texture has no levels");
            const fx_rhi_format_info *f = fx_rhi_format_describe(t->format);
            if (f->depth || f->block_width > 1) REFUSE_AT("generate_mips: not for a depth or a compressed format");
            if (!(device->caps.formats[t->format].flags & FX_RHI_FORMAT_GENERATE_MIPS))
                return fx_rhi__refuse(device, FX_RHI_UNSUPPORTED, at, "generate_mips: this device cannot generate levels of that format");
            break;
        }
        default: REFUSE_AT("no such command");
        }
    }
    if (in_pass) return FX_RHI_REFUSE(device, "submit: a pass was begun and never ended");
    return FX_RHI_OK;
}
