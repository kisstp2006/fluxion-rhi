/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A frame's commands, said to the context: passes, pipeline state said only
 * where it changed, vertex arrays pointed only where a binding moved. */
#include "fluxion_rhi_gl.h"

enum { TOKEN_TIMESTAMP = 0x8E28 };

static void forget_said(gl_device *gl) { memset(&gl->said, 0, sizeof gl->said); }

void GLFN(forget_pointers)(gl_device *gl) {
    memset(gl->pointed_known, 0, sizeof gl->pointed_known);
    gl->pointed_index = 0;
    gl->bindings_dirty = true;
}

#if !FX_RHI_GL_ES
/* Said once, as the vertex array is first bound: what each attribute reads
 * of its slot and how each slot steps. */
static void describe_by_slot(gl_device *gl, const gl_pipeline *p) {
    for (uint32_t i = 0; i < p->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &p->attributes[i];
        gl->api.enableVertexAttribArray(a->location);
        switch (a->format) {
        case FX_RHI_UBYTE4_NORM: gl->api.vertexAttribFormat(a->location, 4, FX_GL_UNSIGNED_BYTE, 1, a->offset); break;
        case FX_RHI_UBYTE4: gl->api.vertexAttribIFormat(a->location, 4, FX_GL_UNSIGNED_BYTE, a->offset); break;
        case FX_RHI_UINT: gl->api.vertexAttribIFormat(a->location, 1, FX_GL_UNSIGNED_INT, a->offset); break;
        case FX_RHI_INT: gl->api.vertexAttribIFormat(a->location, 1, FX_GL_INT, a->offset); break;
        default: gl->api.vertexAttribFormat(a->location, (GLint)(a->format - FX_RHI_FLOAT + 1), FX_GL_FLOAT, 0, a->offset); break;
        }
        gl->api.vertexAttribBinding(a->location, a->buffer);
    }
    for (uint32_t slot = 0; slot < p->buffer_count; slot++)
        gl->api.vertexBindingDivisor(slot, p->buffers[slot].step == FX_RHI_PER_INSTANCE);
}
#endif

/* The pipeline's vertex array in the context current: its own in the
 * device's, one made the first time in another window's. One bound for the
 * first time has its attributes turned on and their steps said, which it
 * keeps. */
fx_rhi_result GLFN(bind_vertex_array)(gl_device *gl, gl_pipeline *p) {
    bool fresh;
    GLuint vao;
    gl_surface *s = gl->current;
    if (s) {
        uint32_t i = 0;
        while (i < s->vao_count && s->vaos[i].pipeline != p) i++;
        fresh = i == s->vao_count;
        if (fresh) {
            if (s->vao_count == s->vao_capacity) {
                uint32_t capacity = s->vao_capacity ? s->vao_capacity * 2 : 8;
                gl_vao *grown = realloc(s->vaos, capacity * sizeof *grown);
                if (!grown) return FX_RHI_OUT_OF_MEMORY;
                s->vaos = grown, s->vao_capacity = capacity;
            }
            s->vaos[i].pipeline = p;
            gl->api.genVertexArrays(1, &s->vaos[i].name);
            s->vao_count++;
        }
        vao = s->vaos[i].name;
    } else {
        fresh = !p->vao_ready;
        p->vao_ready = true;
        vao = p->vao;
    }
    gl->api.bindVertexArray(vao);
    if (!fresh) return FX_RHI_OK;
#if !FX_RHI_GL_ES
    if (p->by_slot) {
        describe_by_slot(gl, p);
        return FX_RHI_OK;
    }
#endif
    for (uint32_t i = 0; i < p->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &p->attributes[i];
        gl->api.enableVertexAttribArray(a->location);
        gl->api.vertexAttribDivisor(a->location, p->buffers[a->buffer].step == FX_RHI_PER_INSTANCE);
    }
    return FX_RHI_OK;
}

/* Two pipelines that read their vertices alike, so one's vertex array serves the other. */
static bool same_layout(const gl_pipeline *a, const gl_pipeline *b) {
    return a->by_slot == b->by_slot && a->attribute_count == b->attribute_count && a->buffer_count == b->buffer_count &&
           !memcmp(a->attributes, b->attributes, a->attribute_count * sizeof *a->attributes) &&
           !memcmp(a->buffers, b->buffers, a->buffer_count * sizeof *a->buffers);
}

static fx_rhi_result bind_pipeline(gl_device *gl, gl_pipeline *p) {
    /* The same pipeline again in the pass: all it says is said already. */
    if (gl->pipeline == p) return FX_RHI_OK;
    fx_rhi_gl_said *said = &gl->said;
    gl->pipeline = p;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_PROGRAM, program, p->program)) gl->api.useProgram(p->program);
    /* A vertex array bound and pointed already, if one of the same layout is. */
    if (gl->current || !gl->vao_of || !same_layout(gl->vao_of, p)) {
        GLFN(forget_pointers)(gl);
        fx_rhi_result result = GLFN(bind_vertex_array)(gl, p);
        if (result != FX_RHI_OK) return result;
        gl->vao_of = gl->current ? NULL : p;
    }

    /* A depth-only pipeline writes no colour, and the clear's open mask is undone. */
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_COLOR_WRITE, color_write, p->color_write))
        gl->api.colorMask(p->color_write, p->color_write, p->color_write, p->color_write);

    /* Each switch said when it changes, and what it switches on only while on. */
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_BLEND_ON, blend_on, p->blend.enabled)) {
        if (p->blend.enabled) gl->api.enable(FX_GL_BLEND);
        else gl->api.disable(FX_GL_BLEND);
    }
    if (p->blend.enabled) {
        GLenum func[4] = {fx_rhi_gl_blend_factor(p->blend.src_rgb), fx_rhi_gl_blend_factor(p->blend.dst_rgb),
                          fx_rhi_gl_blend_factor(p->blend.src_alpha), fx_rhi_gl_blend_factor(p->blend.dst_alpha)};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_BLEND_FUNC, said->blend_func, func, sizeof func))
            gl->api.blendFuncSeparate(func[0], func[1], func[2], func[3]);
        GLenum eq[2] = {fx_rhi_gl_blend_op(p->blend.op_rgb), fx_rhi_gl_blend_op(p->blend.op_alpha)};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_BLEND_EQUATION, said->blend_equation, eq, sizeof eq)) gl->api.blendEquationSeparate(eq[0], eq[1]);
    }
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_ON, depth_on, p->depth.test)) {
        if (p->depth.test) gl->api.enable(FX_GL_DEPTH_TEST);
        else gl->api.disable(FX_GL_DEPTH_TEST);
    }
    if (p->depth.test) {
        GLenum func = fx_rhi_gl_compare(p->depth.compare);
        if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_FUNC, depth_func, func)) gl->api.depthFunc(func);
    }
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_DEPTH_WRITE, depth_write, p->depth.write)) gl->api.depthMask(p->depth.write);
    bool biased = p->depth.bias != 0 || p->depth.slope_bias != 0;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_OFFSET_ON, offset_on, biased)) {
        if (biased) gl->api.enable(FX_GL_POLYGON_OFFSET_FILL);
        else gl->api.disable(FX_GL_POLYGON_OFFSET_FILL);
    }
    if (biased) {
        float offset[2] = {p->depth.slope_bias, (float)p->depth.bias};
        if (fx_rhi_gl_differs_bytes(said, FX_RHI_SAID_OFFSET, said->offset, offset, sizeof offset)) gl->api.polygonOffset(offset[0], offset[1]);
    }
    bool culls = p->cull != FX_RHI_CULL_NONE;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_CULL_ON, cull_on, culls)) {
        if (culls) gl->api.enable(FX_GL_CULL_FACE);
        else gl->api.disable(FX_GL_CULL_FACE);
    }
    if (culls) {
        GLenum face = p->cull == FX_RHI_CULL_BACK ? FX_GL_BACK : FX_GL_FRONT;
        if (FX_RHI_DIFFERS(said, FX_RHI_SAID_CULL_FACE, cull_face, face)) gl->api.cullFace(face);
    }
    GLenum front = p->front_face == FX_RHI_CCW ? FX_GL_CCW : FX_GL_CW;
    if (FX_RHI_DIFFERS(said, FX_RHI_SAID_FRONT_FACE, front_face, front)) gl->api.frontFace(front);
    return FX_RHI_OK;
}

/* A texture and a sampler on a unit, saying only what the unit has not got. */
static void bind_texture(gl_device *gl, uint32_t slot, GLenum target, GLuint texture, GLuint sampler) {
    uint32_t wants = fx_rhi_gl_unit_wants(&gl->said, slot, target, texture, sampler);
    if (wants & FX_RHI_UNIT_ACTIVE) gl->api.activeTexture(FX_GL_TEXTURE0 + slot);
    if (wants & FX_RHI_UNIT_TEXTURE) gl->api.bindTexture(target, texture);
    if (wants & FX_RHI_UNIT_SAMPLER) gl->api.bindSampler(slot, sampler);
}

/* The pipeline's attributes pointed at the buffers bound now, at the draw (a
 * vertex array keeps pointers, not slots) and, for the slots that step per
 * vertex, base_vertex vertices further on, which is the base vertex that
 * OpenGL ES and an instanced draw have not got. Only slots whose buffer or
 * place moved since, each buffer bound once for all its attributes. */
static fx_rhi_result flush_bindings(gl_device *gl, const gl_pipeline *p, int32_t base_vertex) {
    if (!gl->bindings_dirty && base_vertex == gl->pointed_base_vertex) return FX_RHI_OK;
    gl_binding wanted[GL_MAX_VERTEX_SLOTS];
    for (uint32_t slot = 0; slot < p->buffer_count; slot++) {
        wanted[slot] = gl->vertex_bindings[slot];
        if (!base_vertex || p->buffers[slot].step != FX_RHI_PER_VERTEX) continue;
        /* A base vertex reaching back before the buffer has no pointer to become. */
        int64_t moved = (int64_t)wanted[slot].offset + (int64_t)base_vertex * p->buffers[slot].stride;
        if (moved < 0 || moved > INT32_MAX) return FX_RHI_UNSUPPORTED;
        wanted[slot].offset = (uint32_t)moved;
    }
    gl->bindings_dirty = false;
    gl->pointed_base_vertex = base_vertex;
#if !FX_RHI_GL_ES
    if (p->by_slot) {
        for (uint32_t slot = 0; slot < p->buffer_count; slot++) {
            gl_binding b = wanted[slot];
            if (gl->pointed_known[slot] && gl->pointed[slot].name == b.name && gl->pointed[slot].offset == b.offset) continue;
            gl->api.bindVertexBuffer(slot, b.name, (GLintptr)b.offset, (GLsizei)p->buffers[slot].stride);
            gl->pointed[slot] = b;
            gl->pointed_known[slot] = true;
        }
        goto index;
    }
#endif
    uint32_t bound = UINT32_MAX;
    for (uint32_t i = 0; i < p->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &p->attributes[i];
        gl_binding b = wanted[a->buffer];
        if (gl->pointed_known[a->buffer] && gl->pointed[a->buffer].name == b.name && gl->pointed[a->buffer].offset == b.offset) continue;
        if (bound != a->buffer) gl->api.bindBuffer(FX_GL_ARRAY_BUFFER, b.name), bound = a->buffer;
        const void *at = (const void *)(uintptr_t)(b.offset + a->offset);
        GLsizei stride = (GLsizei)p->buffers[a->buffer].stride;
        switch (a->format) {
        case FX_RHI_UBYTE4_NORM: gl->api.vertexAttribPointer(a->location, 4, FX_GL_UNSIGNED_BYTE, 1, stride, at); break;
        case FX_RHI_UBYTE4: gl->api.vertexAttribIPointer(a->location, 4, FX_GL_UNSIGNED_BYTE, stride, at); break;
        case FX_RHI_UINT: gl->api.vertexAttribIPointer(a->location, 1, FX_GL_UNSIGNED_INT, stride, at); break;
        case FX_RHI_INT: gl->api.vertexAttribIPointer(a->location, 1, FX_GL_INT, stride, at); break;
        default: gl->api.vertexAttribPointer(a->location, (GLint)(a->format - FX_RHI_FLOAT + 1), FX_GL_FLOAT, 0, stride, at); break;
        }
    }
    for (uint32_t slot = 0; slot < p->buffer_count; slot++) gl->pointed[slot] = wanted[slot], gl->pointed_known[slot] = true;
#if !FX_RHI_GL_ES
index:
#endif
    if (gl->has_index && gl->index_name != gl->pointed_index) {
        gl->api.bindBuffer(FX_GL_ELEMENT_ARRAY_BUFFER, gl->index_name);
        gl->pointed_index = gl->index_name;
    }
    return FX_RHI_OK;
}

static gl_texture *texture_at(fx_rhi_device *device, uint64_t handle) { return fx_rhi_texture_of(device, handle)->native; }

static fx_rhi_result begin_pass(gl_device *gl, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    uint32_t count = pass->color_count;
    const fx_rhi_color_attachment *specs = pass->colors;
    memset(gl->resolving, 0, sizeof gl->resolving);
    /* Only a pass with nothing but the surface for a colour draws into the
     * default framebuffer, whose own depth buffer serves: a depth beside it
     * is for the clear alone. */
    bool to_surface = count == 1 && specs[0].surface.bits;
    gl_surface *surface = to_surface ? fx_rhi_surface_of(device, specs[0].surface.bits)->native : NULL;
    /* A multisampled image drawn in the device's context cannot resolve into another window's. */
    for (uint32_t i = 0; i < count; i++) {
        if (!specs[i].resolve_surface.bits) continue;
        gl_surface *r = fx_rhi_surface_of(device, specs[i].resolve_surface.bits)->native;
        if (r->other) return FX_RHI_UNSUPPORTED;
    }
    GLFN(use_context)(gl, surface && surface->other ? surface : NULL);

    uint32_t size[2];
    if (to_surface) {
        gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, 0);
        gl->pass_framebuffer = 0;
        GLFN(surface_size)(gl, surface, size);
    } else {
        gl_attachment colors[FX_RHI_MAX_COLOR_ATTACHMENTS], depth;
        for (uint32_t i = 0; i < count; i++) colors[i] = (gl_attachment){texture_at(device, specs[i].texture.bits), specs[i].mip_level, specs[i].layer};
        bool has_depth = pass->depth.texture.bits != 0;
        if (has_depth) depth = (gl_attachment){texture_at(device, pass->depth.texture.bits), pass->depth.mip_level, pass->depth.layer};
        GLuint framebuffer;
        fx_rhi_result result = GLFN(framebuffer_for)(gl, colors, count, has_depth ? &depth : NULL, &framebuffer);
        if (result != FX_RHI_OK) return result;
        /* Stored the way a pass leaves it from here on, drawn into or only cleared. */
        for (uint32_t i = 0; i < count; i++) fx_rhi_gl_mark_drawn(&colors[i].texture->images, colors[i].mip, colors[i].layer);
        gl->pass_framebuffer = framebuffer;
        const gl_attachment *first = count ? &colors[0] : &depth;
        size[0] = fx_rhi_mip_extent(first->texture->width, first->mip);
        size[1] = fx_rhi_mip_extent(first->texture->height, first->mip);
    }
#if !FX_RHI_GL_ES
    /* sRGB is encoded into a texture, as on Direct3D; the window is written as
     * given. ES converts every sRGB attachment and has no switch. */
    if (to_surface) gl->api.disable(FX_GL_FRAMEBUFFER_SRGB);
    else gl->api.enable(FX_GL_FRAMEBUFFER_SRGB);
#endif
    for (uint32_t i = 0; i < count; i++) {
        if (specs[i].resolve_texture.bits) gl->resolving[i] = true, gl->resolves[i] = texture_at(device, specs[i].resolve_texture.bits);
        else if (specs[i].resolve_surface.bits) gl->resolving[i] = true, gl->resolves[i] = NULL;
    }
    gl->pass_size[0] = size[0], gl->pass_size[1] = size[1];
    gl->target_height = size[1];
    gl->pipeline = NULL;
    gl->bindings_dirty = true;
    forget_said(gl);

    /* The whole attachment and depth range: an earlier pass's viewport is not this one's. */
    gl->api.viewport(0, 0, (GLsizei)size[0], (GLsizei)size[1]);
    gl->api.scissor(0, 0, (GLsizei)size[0], (GLsizei)size[1]);
    GL_DEPTH_RANGE(gl, 0, 1);

    /* A clear goes through the write masks, opened first for the pipeline to
     * set back. One colour is glClear; several want a value each. */
    GLbitfield mask = 0;
    gl->api.colorMask(1, 1, 1, 1);
    if (count == 1 && specs[0].load == FX_RHI_LOAD_CLEAR) {
        const float *c = specs[0].clear_color;
        gl->api.clearColor(c[0], c[1], c[2], c[3]);
        mask |= FX_GL_COLOR_BUFFER_BIT;
    } else if (count > 1) {
        for (uint32_t i = 0; i < count; i++)
            if (specs[i].load == FX_RHI_LOAD_CLEAR) gl->api.clearBufferfv(FX_GL_COLOR, (GLint)i, specs[i].clear_color);
    }
    if (pass->depth.texture.bits && pass->depth.load == FX_RHI_LOAD_CLEAR) {
        gl->api.depthMask(1);
        GL_CLEAR_DEPTH(gl, pass->depth.clear_depth);
        gl->api.clearStencil(pass->depth.clear_stencil);
        mask |= FX_GL_DEPTH_BUFFER_BIT | FX_GL_STENCIL_BUFFER_BIT;
    }
    if (mask) gl->api.clear(mask);
    return FX_RHI_OK;
}

/* Each multisampled colour that asked to is resolved by a blit, which obeys
 * the scissor test, switched off for it; the sizes the core made equal. */
static fx_rhi_result end_pass(gl_device *gl) {
    for (uint32_t i = 0; i < FX_RHI_MAX_COLOR_ATTACHMENTS; i++) {
        if (!gl->resolving[i]) continue;
        GLuint destination = 0;
        gl_texture *t = gl->resolves[i];
        if (t) {
            /* The samples were drawn bottom row first, and so is what they resolve to. */
            fx_rhi_gl_mark_drawn(&t->images, 0, 0);
            gl_attachment whole = {t, 0, 0};
            fx_rhi_result result = GLFN(framebuffer_for)(gl, &whole, 1, NULL, &destination);
            if (result != FX_RHI_OK) return result;
        }
        gl->api.bindFramebuffer(FX_GL_READ_FRAMEBUFFER, gl->pass_framebuffer);
        gl->api.readBuffer(FX_GL_COLOR_ATTACHMENT0 + i);
        gl->api.bindFramebuffer(FX_GL_DRAW_FRAMEBUFFER, destination);
        gl->api.disable(FX_GL_SCISSOR_TEST);
        GLint w = (GLint)gl->pass_size[0], h = (GLint)gl->pass_size[1];
        gl->api.blitFramebuffer(0, 0, w, h, 0, 0, w, h, FX_GL_COLOR_BUFFER_BIT, FX_GL_NEAREST);
        gl->api.enable(FX_GL_SCISSOR_TEST);
        /* Kept for the next pass into the same images, reading its first colour. */
        gl->api.bindFramebuffer(FX_GL_READ_FRAMEBUFFER, gl->pass_framebuffer);
        gl->api.readBuffer(FX_GL_COLOR_ATTACHMENT0);
    }
    memset(gl->resolving, 0, sizeof gl->resolving);
    gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, 0);
    gl->pipeline = NULL;
    /* Back to the device's context, where what is made between passes is. */
    GLFN(use_context)(gl, NULL);
    return FX_RHI_OK;
}

static fx_rhi_result draw_indexed(gl_device *gl, const fx_rhi_command *c) {
    gl_pipeline *p = gl->pipeline;
    if (!p || !gl->has_index) return FX_RHI_INVALID_ARGUMENT;
    const void *offset = (const void *)(uintptr_t)((size_t)c->u.draw.first * gl->index_size);
    int32_t base_vertex = c->u.draw.base_vertex;
#if !FX_RHI_GL_ES
    /* One instance has the API's own base vertex; the rest point the vertices further on. */
    if (c->u.draw.instances == 1) {
        fx_rhi_result flushed = flush_bindings(gl, p, 0);
        if (flushed != FX_RHI_OK) return flushed;
        if (base_vertex == 0) gl->api.drawElementsInstanced(p->topology, (GLsizei)c->u.draw.count, gl->index_kind, offset, 1);
        else gl->api.drawElementsBaseVertex(p->topology, (GLsizei)c->u.draw.count, gl->index_kind, offset, base_vertex);
        return FX_RHI_OK;
    }
#endif
    fx_rhi_result flushed = flush_bindings(gl, p, base_vertex);
    if (flushed != FX_RHI_OK) return flushed;
    gl->api.drawElementsInstanced(p->topology, (GLsizei)c->u.draw.count, gl->index_kind, offset, (GLsizei)c->u.draw.instances);
    return FX_RHI_OK;
}

static fx_rhi_result run(gl_device *gl, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(gl, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: return end_pass(gl);
    case FX_RHI_CMD_SET_PIPELINE: return bind_pipeline(gl, fx_rhi_pipeline_of(device, c->handle)->native);
    case FX_RHI_CMD_SET_VIEWPORT: {
        /* Flipped: the top-left rectangle, measured from the bottom. */
        const fx_rhi_viewport *v = &c->u.viewport;
        float y = (float)gl->target_height - v->y - v->height;
        gl->api.viewport((GLint)v->x, (GLint)y, (GLsizei)v->width, (GLsizei)v->height);
        GL_DEPTH_RANGE(gl, v->min_depth, v->max_depth);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_SCISSOR:
        if (c->slot) {
            const fx_rhi_rect *r = &c->u.scissor;
            gl->api.scissor(r->x, (GLint)gl->target_height - r->y - (GLint)r->height, (GLsizei)r->width, (GLsizei)r->height);
        } else {
            gl->api.scissor(0, 0, 0x7FFFFFFF, 0x7FFFFFFF);
        }
        return FX_RHI_OK;
    case FX_RHI_CMD_SET_VERTEX_BUFFER: {
        if (c->slot >= GL_MAX_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        const gl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        gl->vertex_bindings[c->slot] = (gl_binding){b->name, c->u.range.offset};
        gl->bindings_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_INDEX_BUFFER: {
        const gl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        gl->has_index = true;
        gl->index_name = b->name;
        gl->index_kind = c->slot == FX_RHI_INDEX_U16 ? FX_GL_UNSIGNED_SHORT : FX_GL_UNSIGNED_INT;
        gl->index_size = c->slot == FX_RHI_INDEX_U16 ? 2 : 4;
        gl->bindings_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: {
        const gl_buffer *b = fx_rhi_buffer_of(device, c->handle)->native;
        uint32_t offset = c->u.range.offset, size = c->u.range.size;
        if (!offset && !size) gl->api.bindBufferBase(FX_GL_UNIFORM_BUFFER, c->slot, b->name);
        else gl->api.bindBufferRange(FX_GL_UNIFORM_BUFFER, c->slot, b->name, offset, size ? size : (GLsizeiptr)(b->size - offset));
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_TEXTURE: {
        /* A texture goes where its shape says: samplerCube reads the cube binding. */
        const gl_texture *t = texture_at(device, c->handle);
        const gl_sampler *s = fx_rhi_sampler_of(device, c->sampler);
        bind_texture(gl, c->slot, t->target, t->name, s->name);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_DRAW:
        if (!gl->pipeline) return FX_RHI_INVALID_ARGUMENT;
        if (flush_bindings(gl, gl->pipeline, 0) != FX_RHI_OK) return FX_RHI_UNSUPPORTED;
        gl->api.drawArraysInstanced(gl->pipeline->topology, (GLint)c->u.draw.first, (GLsizei)c->u.draw.count, (GLsizei)c->u.draw.instances);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_INDEXED: return draw_indexed(gl, c);
    case FX_RHI_CMD_GENERATE_MIPS: {
        gl_texture *t = texture_at(device, c->handle);
        gl->api.bindTexture(t->target, t->name);
        fx_rhi_gl_forget_active_unit(&gl->said);
        gl->api.generateMipmap(t->target);
        fx_rhi_gl_inherit_drawn(&t->images);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_NAME: return FX_RHI_OK;
    case FX_RHI_CMD_TIMESTAMP:
        /* The queries are the device's own context's: another window's marks nothing. */
        if (gl->timed && !gl->current) {
            bool first;
            gl->extra.queryCounter(gl->stamps[fx_rhi_timing_write(&gl->timing, c->slot, &first)], TOKEN_TIMESTAMP);
        }
        return FX_RHI_OK;
    default: break; /* compute, storage, indirect: the caps say none, so the core refused them */
    }
    return FX_RHI_INVALID_ARGUMENT;
}

fx_rhi_result GLFN(submit)(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    gl_device *gl = impl;
    forget_said(gl);
    gl->pipeline = NULL;
    gl->vao_of = NULL; /* the program may have bound its own between frames */
    for (size_t i = 0; i < count; i++) {
        fx_rhi_result result = run(gl, device, &commands[i], passes);
        if (result != FX_RHI_OK) return fx_rhi_stopped_at(device, i), result;
    }
    if (gl->debug) {
        bool had = gl->had_error;
        gl->had_error = false;
        if (had || gl_check(gl)) return fx_rhi_stopped_at(device, count), FX_RHI_FAILED;
    }
    return FX_RHI_OK;
}
