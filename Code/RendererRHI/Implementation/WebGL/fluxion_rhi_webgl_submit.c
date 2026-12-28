/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A frame's commands, said to the page: every call is one out of the module
 * and checked by the browser before the driver sees it, so state is said only
 * where it changed and attribute pointers only where a binding moved. */
#include "fluxion_rhi_webgl.h"

static webgl_texture *texture_at(fx_rhi_device *device, uint64_t handle) { return fx_rhi_texture_of(device, handle)->native; }

static void switch_on(uint32_t cap, bool on) {
    if (on) fx_webgl_enable(cap);
    else fx_webgl_disable(cap);
}

static void bind_pipeline(webgl_device *wgl, webgl_pipeline *p) {
    /* The same pipeline again: all it says is said, and its pointers are known. */
    if (wgl->pipeline == p) return;
    fx_rhi_gl_said *said = &wgl->said;
    wgl->pipeline = p;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_PROGRAM, program, p->program)) fx_webgl_use_program(p->program);
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_VAO, vao, p->vao)) {
        fx_rhi__webgl_forget_pointers(wgl);
        fx_webgl_bind_vertex_array(p->vao);
    }
    /* Which attributes are on and how each steps, the vertex array keeps: said once. */
    if (!p->vao_ready) {
        p->vao_ready = true;
        for (uint32_t i = 0; i < p->attribute_count; i++) {
            const fx_rhi_vertex_attribute *a = &p->attributes[i];
            fx_webgl_enable_vertex_attrib_array(a->location);
            fx_webgl_vertex_attrib_divisor(a->location, p->buffers[a->buffer].step == FX_RHI_PER_INSTANCE);
        }
    }
    /* Each switch said when it changes, and what it switches on only while on. */
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_BLEND_ON, blend_on, p->blend.enabled)) switch_on(FX_WEBGL_BLEND, p->blend.enabled);
    if (p->blend.enabled) {
        uint32_t func[4] = {fx_rhi_gl_blend_factor(p->blend.src_rgb), fx_rhi_gl_blend_factor(p->blend.dst_rgb),
                            fx_rhi_gl_blend_factor(p->blend.src_alpha), fx_rhi_gl_blend_factor(p->blend.dst_alpha)};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_BLEND_FUNC, said->blend_func, func, sizeof func))
            fx_webgl_blend_func_separate(func[0], func[1], func[2], func[3]);
        uint32_t eq[2] = {fx_rhi_gl_blend_op(p->blend.op_rgb), fx_rhi_gl_blend_op(p->blend.op_alpha)};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_BLEND_EQUATION, said->blend_equation, eq, sizeof eq)) fx_webgl_blend_equation_separate(eq[0], eq[1]);
    }
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_ON, depth_on, p->depth.test)) switch_on(FX_WEBGL_DEPTH_TEST, p->depth.test);
    if (p->depth.test) {
        uint32_t func = fx_rhi_gl_compare(p->depth.compare);
        if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_FUNC, depth_func, func)) fx_webgl_depth_func(func);
    }
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_WRITE, depth_write, p->depth.write)) fx_webgl_depth_mask(p->depth.write);
    bool biased = p->depth.bias != 0 || p->depth.slope_bias != 0;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_OFFSET_ON, offset_on, biased)) switch_on(FX_WEBGL_POLYGON_OFFSET_FILL, biased);
    if (biased) {
        float offset[2] = {p->depth.slope_bias, (float)p->depth.bias};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_OFFSET, said->offset, offset, sizeof offset)) fx_webgl_polygon_offset(offset[0], offset[1]);
    }
    /* A pipeline with no colour format: nothing it draws reaches a colour that is there. */
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_COLOR_WRITE, color_write, p->writes_color))
        fx_webgl_color_mask(p->writes_color, p->writes_color, p->writes_color, p->writes_color);
    bool culls = p->cull != FX_RHI_CULL_NONE;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_CULL_ON, cull_on, culls)) switch_on(FX_WEBGL_CULL_FACE, culls);
    if (culls) {
        uint32_t face = p->cull == FX_RHI_CULL_BACK ? FX_WEBGL_BACK : FX_WEBGL_FRONT;
        if (FX_RHI_DIFFERS(said, FX_RHI_SAID_CULL_FACE, cull_face, face)) fx_webgl_cull_face(face);
    }
    uint32_t front = p->front_face == FX_RHI_CCW ? FX_WEBGL_CCW : FX_WEBGL_CW;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_FRONT_FACE, front_face, front)) fx_webgl_front_face(front);
}

/* The pipeline's attributes pointed at the buffers bound now - and, for the
 * slots that step per vertex, base_vertex vertices further on, which is the
 * base vertex WebGL has not got. Only slots whose buffer or place moved since
 * the last draw, each buffer bound once for all its attributes. */
static fx_rhi_result flush_bindings(webgl_device *wgl, const webgl_pipeline *p, int32_t base_vertex) {
    if (!wgl->bindings_dirty && base_vertex == wgl->flushed_base_vertex) return FX_RHI_OK;
    webgl_pointed wanted[WEBGL_MAX_VERTEX_SLOTS];
    bool changed[WEBGL_MAX_VERTEX_SLOTS];
    for (uint32_t slot = 0; slot < p->buffer_count; slot++) {
        webgl_binding b = wgl->vertex_bindings[slot];
        int64_t moved = p->buffers[slot].step == FX_RHI_PER_VERTEX ? (int64_t)base_vertex * p->buffers[slot].stride : 0;
        wanted[slot] = (webgl_pointed){b.buffer, (int64_t)b.offset + moved, true};
        const webgl_pointed *held = &wgl->pointed[slot];
        changed[slot] = !held->known || held->buffer != b.buffer || held->at != wanted[slot].at;
    }
    uint32_t bound = UINT32_MAX;
    for (uint32_t i = 0; i < p->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &p->attributes[i];
        if (!changed[a->buffer]) continue;
        int64_t at = wanted[a->buffer].at + a->offset;
        /* A base vertex reaching back before the buffer has no pointer to become. */
        if (at < 0 || at > INT32_MAX) return FX_RHI_UNSUPPORTED;
        if (bound != a->buffer) fx_webgl_bind_buffer(FX_WEBGL_ARRAY_BUFFER, wanted[a->buffer].buffer), bound = a->buffer;
        int32_t stride = (int32_t)p->buffers[a->buffer].stride, offset = (int32_t)at;
        switch (a->format) {
        case FX_RHI_UBYTE4_NORM: fx_webgl_vertex_attrib_pointer(a->location, 4, FX_WEBGL_UNSIGNED_BYTE, true, stride, offset); break;
        case FX_RHI_UBYTE4: fx_webgl_vertex_attrib_ipointer(a->location, 4, FX_WEBGL_UNSIGNED_BYTE, stride, offset); break;
        case FX_RHI_UINT: fx_webgl_vertex_attrib_ipointer(a->location, 1, FX_WEBGL_UNSIGNED_INT, stride, offset); break;
        case FX_RHI_INT: fx_webgl_vertex_attrib_ipointer(a->location, 1, FX_WEBGL_INT, stride, offset); break;
        default: fx_webgl_vertex_attrib_pointer(a->location, (int32_t)(a->format - FX_RHI_FLOAT + 1), FX_WEBGL_FLOAT, false, stride, offset); break;
        }
    }
    memcpy(wgl->pointed, wanted, p->buffer_count * sizeof *wanted);
    if (wgl->has_index && wgl->index_buffer != wgl->pointed_index) {
        fx_webgl_bind_buffer(FX_WEBGL_ELEMENT_ARRAY_BUFFER, wgl->index_buffer);
        wgl->pointed_index = wgl->index_buffer;
    }
    wgl->bindings_dirty = false;
    wgl->flushed_base_vertex = base_vertex;
    return FX_RHI_OK;
}

static fx_rhi_result begin_pass(webgl_device *wgl, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    /* What the caps left out, for a caller that did not ask: one colour. */
    if (pass->color_count > 1) return FX_RHI_UNSUPPORTED;
    const fx_rhi_color_attachment *color = pass->color_count ? &pass->colors[0] : NULL;
    const fx_rhi_depth_attachment *depth = pass->depth.texture.bits ? &pass->depth : NULL;
    uint32_t size[2];
    wgl->resolving = false;
    if (color && color->surface.bits) {
        /* The canvas has a depth buffer of its own, and a depth texture beside
         * it is for its clear values alone: a texture cannot join the canvas. */
        fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, 0);
        int32_t w = fx_webgl_canvas_width(), h = fx_webgl_canvas_height();
        size[0] = w > 0 ? (uint32_t)w : 0, size[1] = h > 0 ? (uint32_t)h : 0;
    } else {
        webgl_texture *c = color ? texture_at(device, color->texture.bits) : NULL, *d = depth ? texture_at(device, depth->texture.bits) : NULL;
        if (!fx_rhi__webgl_attach(wgl, c, c ? color->mip_level : 0, c ? color->layer : 0, d, d ? depth->mip_level : 0, d ? depth->layer : 0))
            return FX_RHI_FAILED;
        /* Stored the way a pass leaves it from here on, drawn into or only cleared. */
        if (c) fx_rhi_gl_mark_drawn(&c->images, color->mip_level, color->layer);
        const webgl_texture *first = c ? c : d;
        uint32_t mip = c ? color->mip_level : depth->mip_level;
        size[0] = fx_rhi_mip_extent(first->width, mip), size[1] = fx_rhi_mip_extent(first->height, mip);
        if (c && (color->resolve_texture.bits || color->resolve_surface.bits)) {
            wgl->resolving = true;
            wgl->resolve_to = color->resolve_texture.bits ? texture_at(device, color->resolve_texture.bits) : NULL;
        }
    }
    wgl->pass_size[0] = size[0], wgl->pass_size[1] = size[1];
    wgl->pipeline = NULL;
    wgl->bindings_dirty = true;

    /* The whole attachment and depth range: an earlier pass's are not this one's. */
    fx_webgl_viewport(0, 0, (int32_t)size[0], (int32_t)size[1]);
    fx_webgl_depth_range(0, 1);
    fx_webgl_scissor(0, 0, (int32_t)size[0], (int32_t)size[1]);

    /* A clear goes through the write masks: opened, and kept as said for the pipeline to set back. */
    uint32_t mask = 0;
    if (color && color->load == FX_RHI_LOAD_CLEAR) {
        if (FX_RHI_DIFFERS(&wgl->said, FX_RHI_SAID_COLOR_WRITE, color_write, true)) fx_webgl_color_mask(true, true, true, true);
        fx_webgl_clear_color(color->clear_color[0], color->clear_color[1], color->clear_color[2], color->clear_color[3]);
        mask |= FX_WEBGL_COLOR_BUFFER_BIT;
    }
    if (depth && depth->load == FX_RHI_LOAD_CLEAR) {
        if (FX_RHI_DIFFERS(&wgl->said, FX_RHI_SAID_DEPTH_WRITE, depth_write, true)) fx_webgl_depth_mask(true);
        fx_webgl_clear_depth(depth->clear_depth);
        fx_webgl_clear_stencil(depth->clear_stencil);
        mask |= FX_WEBGL_DEPTH_BUFFER_BIT | FX_WEBGL_STENCIL_BUFFER_BIT;
    }
    if (mask) fx_webgl_clear(mask);
    return FX_RHI_OK;
}

/* A multisampled colour that asked to is resolved by a blit, which obeys the
 * scissor test, switched off for it. */
static fx_rhi_result end_pass(webgl_device *wgl) {
    wgl->pipeline = NULL;
    if (!wgl->resolving) return FX_RHI_OK;
    wgl->resolving = false;
    fx_webgl_bind_framebuffer(FX_WEBGL_READ_FRAMEBUFFER, wgl->fbo);
    webgl_texture *t = wgl->resolve_to;
    if (t) {
        if (!wgl->resolve_fbo && !(wgl->resolve_fbo = fx_webgl_create_framebuffer())) return FX_RHI_OUT_OF_MEMORY;
        fx_webgl_bind_framebuffer(FX_WEBGL_DRAW_FRAMEBUFFER, wgl->resolve_fbo);
        if (wgl->resolve.texture != t) {
            fx_rhi__webgl_attach_to(FX_WEBGL_DRAW_FRAMEBUFFER, FX_WEBGL_COLOR_ATTACHMENT0, t, 0, 0);
            wgl->resolve = (webgl_attached){t, 0, 0, FX_WEBGL_COLOR_ATTACHMENT0};
            if (fx_webgl_check_framebuffer_status(FX_WEBGL_DRAW_FRAMEBUFFER) != FX_WEBGL_FRAMEBUFFER_COMPLETE) return FX_RHI_FAILED;
        }
        /* The samples were drawn bottom row first, and so is what they resolve to. */
        fx_rhi_gl_mark_drawn(&t->images, 0, 0);
    } else {
        fx_webgl_bind_framebuffer(FX_WEBGL_DRAW_FRAMEBUFFER, 0);
    }
    int32_t w = (int32_t)wgl->pass_size[0], h = (int32_t)wgl->pass_size[1];
    fx_webgl_disable(FX_WEBGL_SCISSOR_TEST);
    fx_webgl_blit_framebuffer(0, 0, w, h, 0, 0, w, h, FX_WEBGL_COLOR_BUFFER_BIT, FX_WEBGL_NEAREST);
    fx_webgl_enable(FX_WEBGL_SCISSOR_TEST);
    return FX_RHI_OK;
}

static fx_rhi_result run(webgl_device *wgl, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(wgl, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: return end_pass(wgl);
    case FX_RHI_CMD_SET_PIPELINE: bind_pipeline(wgl, fx_rhi_pipeline_of(device, c->handle)->native); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VIEWPORT: {
        /* Flipped: the top-left rectangle, measured from the bottom. */
        const fx_rhi_viewport *v = &c->u.viewport;
        float y = (float)wgl->pass_size[1] - v->y - v->height;
        fx_webgl_viewport((int32_t)v->x, (int32_t)y, (int32_t)v->width, (int32_t)v->height);
        fx_webgl_depth_range(v->min_depth, v->max_depth);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_SCISSOR:
        if (c->slot) {
            const fx_rhi_rect *r = &c->u.scissor;
            fx_webgl_scissor(r->x, (int32_t)wgl->pass_size[1] - r->y - (int32_t)r->height, (int32_t)r->width, (int32_t)r->height);
        } else {
            fx_webgl_scissor(0, 0, (int32_t)wgl->pass_size[0], (int32_t)wgl->pass_size[1]);
        }
        return FX_RHI_OK;
    case FX_RHI_CMD_SET_VERTEX_BUFFER: {
        if (c->slot >= WEBGL_MAX_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        const webgl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        wgl->vertex_bindings[c->slot] = (webgl_binding){b->name, c->u.range.offset};
        wgl->bindings_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_INDEX_BUFFER: {
        const webgl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        wgl->has_index = true;
        wgl->index_buffer = b->name;
        wgl->index_kind = c->slot == FX_RHI_INDEX_U16 ? FX_WEBGL_UNSIGNED_SHORT : FX_WEBGL_UNSIGNED_INT;
        wgl->index_size = c->slot == FX_RHI_INDEX_U16 ? 2 : 4;
        wgl->bindings_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: {
        const webgl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        uint32_t offset = c->u.range.offset, size = c->u.range.size;
        if (!offset && !size) fx_webgl_bind_buffer_base(FX_WEBGL_UNIFORM_BUFFER, c->slot, b->name);
        else fx_webgl_bind_buffer_range(FX_WEBGL_UNIFORM_BUFFER, c->slot, b->name, offset, size ? size : (uint32_t)(b->size - offset));
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_TEXTURE: {
        const webgl_texture *t = texture_at(device, c->handle);
        uint32_t sampler = fx_rhi__webgl_sampler_for(fx_rhi_sampler_of(device, c->sampler), t, wgl->caps.limits.max_anisotropy);
        if (!sampler) return FX_RHI_OUT_OF_MEMORY;
        uint32_t wants = fx_rhi_gl_unit_wants(&wgl->said, c->slot, t->target, t->name, sampler);
        if (wants & FX_RHI_UNIT_ACTIVE) fx_webgl_active_texture(fx_webgl_texture_unit(c->slot));
        if (wants & FX_RHI_UNIT_TEXTURE) fx_webgl_bind_texture(t->target, t->name);
        if (wants & FX_RHI_UNIT_SAMPLER) fx_webgl_bind_sampler(c->slot, sampler);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_DRAW: {
        webgl_pipeline *p = wgl->pipeline;
        if (!p) return FX_RHI_INVALID_ARGUMENT;
        fx_rhi_result result = flush_bindings(wgl, p, 0);
        if (result == FX_RHI_OK) fx_webgl_draw_arrays_instanced(p->topology, (int32_t)c->u.draw.first, (int32_t)c->u.draw.count, (int32_t)c->u.draw.instances);
        return result;
    }
    case FX_RHI_CMD_DRAW_INDEXED: {
        webgl_pipeline *p = wgl->pipeline;
        if (!p || !wgl->has_index) return FX_RHI_INVALID_ARGUMENT;
        fx_rhi_result result = flush_bindings(wgl, p, c->u.draw.base_vertex);
        /* In bytes, as WebGL counts into an element buffer. */
        int32_t offset = (int32_t)((size_t)c->u.draw.first * wgl->index_size);
        if (result == FX_RHI_OK)
            fx_webgl_draw_elements_instanced(p->topology, (int32_t)c->u.draw.count, wgl->index_kind, offset, (int32_t)c->u.draw.instances);
        return result;
    }
    case FX_RHI_CMD_GENERATE_MIPS: {
        /* Every face at once, for a cube: they are one texture. */
        webgl_texture *t = texture_at(device, c->handle);
        fx_webgl_bind_texture(t->target, t->name);
        fx_rhi_gl_forget_active_unit(&wgl->said);
        fx_webgl_generate_mipmap(t->target);
        fx_rhi_gl_inherit_drawn(&t->images);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_TIMESTAMP: /* no clock: the caps say so */
    case FX_RHI_CMD_NAME: return FX_RHI_OK;
    default: break; /* compute, storage, indirect: the caps say none, so the core refused them */
    }
    return FX_RHI_INVALID_ARGUMENT;
}

fx_rhi_result fx_rhi__webgl_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    webgl_device *wgl = impl;
    /* What happened between submits - the page's own drawing, too - moved what was said. */
    memset(&wgl->said, 0, sizeof wgl->said);
    fx_rhi__webgl_forget_pointers(wgl);
    wgl->pipeline = NULL;
    fx_rhi_result result = FX_RHI_OK;
    for (size_t i = 0; i < count && result == FX_RHI_OK; i++)
        if ((result = run(wgl, device, &commands[i], passes))) fx_rhi_stopped_at(device, i);
    /* The page's own drawing, after, goes to the canvas. */
    fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, 0);
    if (result == FX_RHI_OK && wgl->debug && fx_webgl_check_error()) fx_rhi_stopped_at(device, count), result = FX_RHI_FAILED;
    return result;
}
