/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening the device, its contexts, what it says of itself, and surfaces. */
#include "fluxion_rhi_gl.h"

enum {
    TOKEN_TIMESTAMP = 0x8E28,
    TOKEN_QUERY_RESULT = 0x8866,
    TOKEN_QUERY_RESULT_AVAILABLE = 0x8867,
    TOKEN_GPU_DISJOINT = 0x8FBB, /* ES: the clock changed speed since last asked */
    /* GL_NVX_gpu_memory_info and GL_ATI_meminfo, in no core header. */
    TOKEN_DEDICATED_VIDMEM_NVX = 0x9047,
    TOKEN_CURRENT_AVAILABLE_VIDMEM_NVX = 0x9049,
    TOKEN_EVICTION_COUNT_NVX = 0x904A,
    TOKEN_EVICTED_MEMORY_NVX = 0x904B,
    TOKEN_TEXTURE_FREE_MEMORY_ATI = 0x87FC,
};

static fx_dyn_proc resolve(void *context, const char *name) {
    const fx_rhi_gl_hooks *hooks = context;
    return (fx_dyn_proc)hooks->get_proc_address(hooks->context, name);
}

void GLFN(prepare)(gl_device *gl) {
    gl->api.pixelStorei(FX_GL_PACK_ALIGNMENT, 1);
    gl->api.pixelStorei(FX_GL_UNPACK_ALIGNMENT, 1);
    gl->api.enable(FX_GL_SCISSOR_TEST);
#if !FX_RHI_GL_ES
    /* Direct3D samples a cube across its edges and rasterises a multisampled
     * target at its rate; OpenGL asks to be told. On ES both just are. */
    gl->api.enable(FX_GL_TEXTURE_CUBE_MAP_SEAMLESS);
    gl->api.enable(FX_GL_MULTISAMPLE);
#endif
}

/* What one context did to shared objects is seen by another once flushed; a
 * mistake made in another window's context, which has no debug callback, is
 * kept for the submit to say. */
void GLFN(use_context)(gl_device *gl, gl_surface *to) {
    if (gl->current == to) return;
    gl->api.flush();
    if (gl->debug && gl->current && gl_check(gl)) gl->had_error = true;
    if (to) {
        to->hooks.make_current(to->context);
        if (!to->prepared) {
            GLFN(prepare)(gl);
            to->prepared = true;
        }
    } else {
        gl->hooks.make_current(gl->hooks.context);
    }
    gl->current = to;
}

#if !FX_RHI_GL_ES
/* Only errors: the rest is the driver narrating buffer placement. */
static void FX_GL_APIENTRY debug_message(GLenum source, GLenum kind, GLuint id, GLenum severity, GLsizei length, const GLchar *message,
                                         const void *user) {
    (void)source, (void)id, (void)severity;
    if (kind != FX_GL_DEBUG_TYPE_ERROR || !user) return;
    gl_device *gl = (gl_device *)user;
    size_t n = length < 0 ? strlen(message) : (size_t)length;
    if (n >= sizeof gl->last_error) n = sizeof gl->last_error - 1;
    memcpy(gl->last_error, message, n);
    gl->last_error[n] = 0;
    gl->had_error = true;
}
#endif

#if FX_RHI_GL_ES
/* The ES 3.0 commands the ES table has as optional, an ES 2.0 driver lacking them. */
static bool has_es3(const gl_api *a) {
    const void *const needed[] = {
        a->genVertexArrays, a->deleteVertexArrays, a->bindVertexArray, a->drawArraysInstanced, a->drawElementsInstanced,
        a->vertexAttribDivisor, a->vertexAttribIPointer, a->bindBufferBase, a->bindBufferRange, a->getUniformBlockIndex,
        a->uniformBlockBinding, a->genSamplers, a->deleteSamplers, a->bindSampler, a->samplerParameteri, a->samplerParameterf,
        a->texImage3D, a->texSubImage3D, a->framebufferTextureLayer, a->renderbufferStorageMultisample, a->blitFramebuffer,
        a->drawBuffers, a->readBuffer, a->clearBufferfv, a->getStringi,
    };
    for (size_t i = 0; i < sizeof needed / sizeof needed[0]; i++)
        if (!needed[i]) return false;
    return true;
}
#endif

static void load_extra(gl_device *gl, const fx_dyn_resolver *resolver, const fx_rhi_gl_context *ctx) {
    static const fx_dyn_field extra[] = {
        {"compressedTexImage3D", NULL, 0, 1, 0},
        {"compressedTexSubImage3D", NULL, 0, 1, 0},
        {"samplerParameterfv", NULL, 0, 1, 0},
        {"programParameteri", NULL, 0, 1, 0},
    };
    static const fx_dyn_field timers[] = {{"queryCounter", NULL, 0, 1, 0}, {"getQueryObjectui64v", NULL, 0, 1, 0}};
    static const char *const ext[] = {"EXT"};
    const fx_dyn_naming plain = {"gl", NULL, 0, 0, 0}, suffixed = {"gl", ext, 1, 0, 0};
    fx_dyn_load_fields(resolver, extra, 4, &plain, (fx_dyn_proc *)&gl->extra, NULL);
    fx_dyn_load_fields(resolver, timers, 2, &suffixed, (fx_dyn_proc *)&gl->extra.queryCounter, NULL);
    gl->timed = gl->extra.queryCounter && gl->extra.getQueryObjectui64v && gl->api.genQueries && gl->api.getQueryObjectuiv &&
                (!FX_RHI_GL_ES || fx_rhi_gl_has_extension(ctx, "GL_EXT_disjoint_timer_query"));
}

static void close_device(void *impl);
static const fx_rhi_backend_vtable vtable;

fx_rhi_result GLFN(open)(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vt) {
    if (!desc || !desc->gl || !desc->gl->get_proc_address) return FX_RHI_NO_DEVICE;
    gl_device *gl = calloc(1, sizeof *gl);
    if (!gl) return FX_RHI_OUT_OF_MEMORY;
    gl->hooks = *desc->gl;
    gl->debug = desc->debug;
    if (desc->shader_cache) gl->shader_cache = *desc->shader_cache, gl->has_cache = true;

    fx_dyn_resolver resolver = {resolve, &gl->hooks, NULL, NULL};
#if FX_RHI_GL_ES
    bool loaded = fx_gles_load(&gl->api, &resolver, NULL) == FX_DYN_OK && has_es3(&gl->api);
#else
    bool loaded = fx_gl_load(&gl->api, &resolver, NULL) == FX_DYN_OK;
#endif
    fx_rhi_gl_context ctx;
    if (!loaded || !fx_rhi_gl_context_of(&ctx, gl->api.getString(FX_GL_VERSION), NULL, 0) ||
        ctx.kind != (FX_RHI_GL_ES ? FX_GL_ES : FX_GL_DESKTOP) || ctx.major * 10 + ctx.minor < (FX_RHI_GL_ES ? 30 : 33)) {
        free(gl);
        return FX_RHI_NO_DEVICE;
    }
    const char *renderer = gl->api.getString(FX_GL_RENDERER);
    if (renderer) {
        size_t n = strlen(renderer);
        if (n >= sizeof gl->renderer) n = sizeof gl->renderer - 1;
        memcpy(gl->renderer, renderer, n);
    }
    GLFN(prepare)(gl);

    /* The names point into the driver's strings, good as long as the context. */
    uint32_t total = gl_positive(gl, FX_GL_NUM_EXTENSIONS);
    const char **names = calloc(total ? total : 1, sizeof *names);
    if (!names) {
        free(gl);
        return FX_RHI_OUT_OF_MEMORY;
    }
    for (uint32_t i = 0; i < total; i++) {
        const char *name = gl->api.getStringi(FX_GL_EXTENSIONS, i);
        if (name) names[ctx.extension_count++] = name;
    }
    ctx.extensions = names;
    load_extra(gl, &resolver, &ctx);

    /* Before the debug callback: what the driver says of formats it turns
     * down is an answer, not a mistake. */
    GLFN(build_caps)(gl, &ctx);
    gl_check(gl);
    gl->memory_info = fx_rhi_gl_has_extension(&ctx, "GL_NVX_gpu_memory_info") ? GL_MEMORY_NVX
                      : fx_rhi_gl_has_extension(&ctx, "GL_ATI_meminfo")       ? GL_MEMORY_ATI
                                                                               : GL_MEMORY_NONE;
    if (gl->timed) {
        gl->api.genQueries(FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS, gl->stamps);
        gl->caps.features |= FX_RHI_FEATURE_TIMESTAMPS;
    }
#if !FX_RHI_GL_ES
    /* Buffers bound by slot: 4.3's, or the extension it came from. */
    bool said = ctx.major * 10 + ctx.minor >= 43 || fx_rhi_gl_has_extension(&ctx, "GL_ARB_vertex_attrib_binding");
    gl->slot_bindings = said && gl->api.bindVertexBuffer && gl->api.vertexAttribFormat && gl->api.vertexAttribIFormat &&
                        gl->api.vertexAttribBinding && gl->api.vertexBindingDivisor;
    if (desc->debug && gl->api.debugMessageCallback) {
        gl->api.enable(FX_GL_DEBUG_OUTPUT);
        gl->api.enable(FX_GL_DEBUG_OUTPUT_SYNCHRONOUS);
        gl->api.debugMessageCallback(debug_message, gl);
    }
#endif
    free(names);
    *impl = gl;
    *vt = &vtable;
    return FX_RHI_OK;
}

static void close_device(void *impl) {
    gl_device *gl = impl;
    if (gl->timed) gl->api.deleteQueries(FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS, gl->stamps);
    for (int i = 0; i < GL_FRAMEBUFFER_CACHE; i++) GLFN(forget_framebuffer)(gl, &gl->framebuffers[i]);
    free(gl->others); /* the core has destroyed every surface */
    free(gl);
}

static const char *renderer_of(void *impl) { return ((gl_device *)impl)->renderer; }
static void caps_of(void *impl, fx_rhi_caps *out) { *out = ((gl_device *)impl)->caps; }

static bool memory_of(void *impl, fx_rhi_memory *out) {
    gl_device *gl = impl;
    memset(out, 0, sizeof *out);
    if (gl->memory_info == GL_MEMORY_NVX) {
        GLint total = gl_integer(gl, TOKEN_DEDICATED_VIDMEM_NVX);
        if (total <= 0) return false;
        out->total_kib = (uint64_t)total;
        out->available_kib = gl_positive(gl, TOKEN_CURRENT_AVAILABLE_VIDMEM_NVX);
        out->evictions = gl_positive(gl, TOKEN_EVICTION_COUNT_NVX);
        out->evicted_kib = gl_positive(gl, TOKEN_EVICTED_MEMORY_NVX);
        return true;
    }
    if (gl->memory_info == GL_MEMORY_ATI) {
        GLint free_kib[4] = {0};
        gl->api.getIntegerv(TOKEN_TEXTURE_FREE_MEMORY_ATI, free_kib);
        out->available_kib = free_kib[0] > 0 ? (uint64_t)free_kib[0] : 0;
        return true;
    }
    return false;
}

/* The frame being recorded closed, and the newest the driver has answered
 * for read without waiting, in the device's own context, whose the queries are. */
static bool timings_of(void *impl, fx_rhi_timings *out) {
    gl_device *gl = impl;
    GLFN(use_context)(gl, NULL);
    fx_rhi_timing_close(&gl->timing);
    uint32_t order[FX_RHI_TIMING_SETS], n = fx_rhi_timing_oldest_first(&gl->timing, order);
    bool got = false;
    for (uint32_t k = 0; k < n; k++) {
        uint32_t set = order[k], kept = gl->timing.kept[set];
        const GLuint *stamps = gl->stamps + fx_rhi_timing_base(set);
        for (uint32_t i = 0; i < FX_RHI_MAX_TIMESTAMPS; i++) {
            if (!(kept >> i & 1)) continue;
            GLuint available = 0;
            gl->api.getQueryObjectuiv(stamps[i], TOKEN_QUERY_RESULT_AVAILABLE, &available);
            if (!available) return got;
        }
        uint32_t since = fx_rhi_timing_read(&gl->timing, set);
        /* A clock that changed speed says nothing true about the frames on the way. */
        if (FX_RHI_GL_ES && gl_integer(gl, TOKEN_GPU_DISJOINT)) continue;
        uint64_t ticks[FX_RHI_MAX_TIMESTAMPS] = {0};
        for (uint32_t i = 0; i < FX_RHI_MAX_TIMESTAMPS; i++)
            if (kept >> i & 1) gl->extra.getQueryObjectui64v(stamps[i], TOKEN_QUERY_RESULT, &ticks[i]);
        fx_rhi_timings_of_ticks(out, ticks, kept, 1, since);
        got = true;
    }
    return got;
}

/* ---- Surfaces ------------------------------------------------------------ */

void GLFN(surface_size)(void *impl, void *native, uint32_t size[2]) {
    gl_device *gl = impl;
    gl_surface *s = native;
    size[0] = size[1] = 0;
    if (s->other) s->hooks.framebuffer_size(s->context, size);
    else gl->hooks.framebuffer_size(gl->hooks.context, size);
}

fx_rhi_result GLFN(create_surface)(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    gl_device *gl = impl;
    const fx_rhi_gl_window *window = desc->window ? desc->window->gl : NULL;
    if (!window) {
        /* The device's own context's default framebuffer, of which there is one. */
        if (gl->surface.claimed) return FX_RHI_UNSUPPORTED;
        gl->surface.claimed = true;
        *native = &gl->surface;
        return FX_RHI_OK;
    }
    /* Another window's context: the device has to be able to come back to its own. */
    if (!gl->hooks.make_current) return FX_RHI_UNSUPPORTED;
    if (gl->other_count == gl->other_capacity) {
        uint32_t capacity = gl->other_capacity ? gl->other_capacity * 2 : 4;
        gl_surface **grown = realloc(gl->others, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        gl->others = grown, gl->other_capacity = capacity;
    }
    gl_surface *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    s->other = true;
    s->context = desc->window->context;
    s->hooks = *window;
    gl->others[gl->other_count++] = s;
    GLFN(use_context)(gl, s);
    if (window->set_swap_interval) window->set_swap_interval(s->context, desc->present_mode);
    s->present_mode = desc->present_mode;
    GLFN(use_context)(gl, NULL);
    *native = s;
    return FX_RHI_OK;
}

void GLFN(destroy_surface)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_surface *s = native;
    if (s == &gl->surface) {
        gl->surface.claimed = false;
        return;
    }
    if (s->vao_count) {
        GLFN(use_context)(gl, s);
        for (uint32_t i = 0; i < s->vao_count; i++) gl->api.deleteVertexArrays(1, &s->vaos[i].name);
    }
    GLFN(use_context)(gl, NULL);
    free(s->vaos);
    for (uint32_t i = 0; i < gl->other_count; i++) {
        if (gl->others[i] != s) continue;
        gl->others[i] = gl->others[--gl->other_count];
        break;
    }
    free(s);
}

/* The window system resized the default framebuffer already; the hooks say the size. */
fx_rhi_result GLFN(resize_surface)(void *impl, void *native, uint32_t width, uint32_t height) {
    (void)impl, (void)native, (void)width, (void)height;
    return FX_RHI_OK;
}

fx_rhi_result GLFN(present)(void *impl, void *native, fx_rhi_present_mode mode) {
    gl_device *gl = impl;
    gl_surface *s = native;
    /* The device's own swap interval is its context's, set by the window. */
    if (!s->other) {
        gl->hooks.swap_buffers(gl->hooks.context);
        return FX_RHI_OK;
    }
    GLFN(use_context)(gl, s);
    if (s->present_mode != mode && s->hooks.set_swap_interval) {
        s->hooks.set_swap_interval(s->context, mode);
        s->present_mode = mode;
    }
    s->hooks.swap_buffers(s->context);
    GLFN(use_context)(gl, NULL);
    return FX_RHI_OK;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer_of,
    .caps = caps_of,
    .create_buffer = GLFN(create_buffer),
    .destroy_buffer = GLFN(destroy_buffer),
    .update_buffer = GLFN(update_buffer),
    .create_texture = GLFN(create_texture),
    .destroy_texture = GLFN(destroy_texture),
    .write_texture = GLFN(write_texture),
    .read_texture = GLFN(read_texture),
    .create_sampler = GLFN(create_sampler),
    .destroy_sampler = GLFN(destroy_sampler),
    .create_shader = GLFN(create_shader),
    .destroy_shader = GLFN(destroy_shader),
    .create_pipeline = GLFN(create_pipeline),
    .destroy_pipeline = GLFN(destroy_pipeline),
    .create_surface = GLFN(create_surface),
    .destroy_surface = GLFN(destroy_surface),
    .resize_surface = GLFN(resize_surface),
    .surface_size = GLFN(surface_size),
    .present = GLFN(present),
    .submit = GLFN(submit),
    .memory = memory_of,
    .timings = timings_of,
};
