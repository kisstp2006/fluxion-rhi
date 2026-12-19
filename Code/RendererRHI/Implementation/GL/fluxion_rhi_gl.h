/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The OpenGL 3.3 core and OpenGL ES 3.0 backend, inside: one source, built
 * once for each API (FX_RHI_GL_ES 0 or 1), its shared names prefixed by
 * FX_RHI_GL_PREFIX (fx_rhi__gl_ or fx_rhi__gles_).
 *
 * The context is not made here: it comes through fx_rhi_gl_hooks from
 * whoever opened the window, and this starts where get_proc_address does,
 * with a Fluxion GL table filled from it.
 *
 * Three things OpenGL does differently, absorbed here. The origin is the
 * bottom left, so viewports and scissors are flipped against the height of
 * what is drawn into, and what a pass drew is read back with its rows
 * reversed. A vertex array captures buffer bindings, so there is one per
 * pipeline, pointed again at a draw only where a binding changed. And 3.3
 * cannot instance and offset by a base vertex in one draw, nor ES 3.0 offset
 * at all: that is UNSUPPORTED.
 *
 * Uniform blocks and samplers are bound by name once, when the pipeline is
 * made (GLSL 330 has no layout(binding)). A multisampled texture is a
 * renderbuffer. BGRA is RGBA with red and blue swapped on the way in. sRGB
 * is encoded when drawn into a texture (GL_FRAMEBUFFER_SRGB) and not into
 * the window. An image a pass drew is stored bottom row first and one
 * written from memory as given, so each image of a texture has a bit saying
 * which, and a readback turns over exactly the drawn ones. */
#ifndef FLUXION_RHI_GL_H
#define FLUXION_RHI_GL_H

#include "../fluxion_rhi_internal.h"
#include "../fluxion_rhi_timing.h"
#include "../GLCommon/fluxion_rhi_glcommon.h"
#include "fluxion_rhi_gl_rules.h"

#if FX_RHI_GL_ES
typedef fx_gles_api gl_api;
#else
typedef fx_gl_api gl_api;
#endif

/* The few commands the two tables spell differently. */
#if FX_RHI_GL_ES
# define GL_CLEAR_DEPTH(gl, d) (gl)->api.clearDepthf(d)
# define GL_DEPTH_RANGE(gl, n, f) (gl)->api.depthRangef(n, f)
#else
# define GL_CLEAR_DEPTH(gl, d) (gl)->api.clearDepth(d)
# define GL_DEPTH_RANGE(gl, n, f) (gl)->api.depthRange(n, f)
#endif

#define GL_CAT_(a, b) a##b
#define GL_CAT(a, b) GL_CAT_(a, b)
#define GLFN(name) GL_CAT(FX_RHI_GL_PREFIX, name)

enum {
    GL_MAX_VERTEX_SLOTS = 8,
    GL_FRAMEBUFFER_CACHE = 16, /* by what is attached; the oldest goes */
    GL_PROBE_SIZE = 8,         /* every compressed block divides it whole */
    GL_PROBE_BYTES = 64,       /* a compressed GL_PROBE_SIZE square, the largest block */
};

/* The commands Fluxion GL's tables do not carry, all optional. */
typedef struct gl_extra {
    void(FX_GL_APIENTRY *compressedTexImage3D)(GLenum, GLint, GLenum, GLsizei, GLsizei, GLsizei, GLint, GLsizei, const void *);
    void(FX_GL_APIENTRY *compressedTexSubImage3D)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLenum, GLsizei, const void *);
    void(FX_GL_APIENTRY *samplerParameterfv)(GLuint, GLenum, const GLfloat *);
    void(FX_GL_APIENTRY *programParameteri)(GLuint, GLenum, GLint);
    /* The GPU's clock; on ES GL_EXT_disjoint_timer_query's. */
    void(FX_GL_APIENTRY *queryCounter)(GLuint, GLenum);
    void(FX_GL_APIENTRY *getQueryObjectui64v)(GLuint, GLenum, GLuint64 *);
} gl_extra;

typedef struct gl_texture {
    GLuint name;    /* a renderbuffer when multisampled */
    uint64_t serial; /* names it in a framebuffer's key, unlike its address */
    GLenum target;  /* GL_RENDERBUFFER for a renderbuffer */
    fx_rhi_dimension dimension;
    uint32_t width, height, depth_or_layers, mip_levels, samples;
    fx_rhi_format format;
    const fx_rhi_gl_format *native;
    fx_rhi_gl_images images; /* drawn by a pass since written */
} gl_texture;

typedef struct gl_buffer { GLuint name; GLenum target; size_t size; } gl_buffer;
typedef struct gl_sampler { GLuint name; } gl_sampler;
typedef struct gl_shader { GLuint program; } gl_shader;

typedef struct gl_pipeline {
    GLuint program, vao;
    bool vao_ready, by_slot, color_write;
    uint32_t attribute_count, buffer_count;
    fx_rhi_vertex_attribute *attributes;
    fx_rhi_vertex_buffer_layout buffers[GL_MAX_VERTEX_SLOTS];
    GLenum topology;
    fx_rhi_blend_state blend;
    fx_rhi_depth_state depth;
    fx_rhi_cull cull;
    fx_rhi_front_face front_face;
} gl_pipeline;

/* A vertex array of a pipeline made in another window's context. */
typedef struct gl_vao { gl_pipeline *pipeline; GLuint name; } gl_vao;

typedef struct gl_surface {
    bool claimed;   /* the device's own: its context's default framebuffer */
    bool other;     /* another window's, with a context of its own */
    void *context;
    fx_rhi_gl_window hooks;
    gl_vao *vaos;   /* vertex arrays are a context's own */
    uint32_t vao_count, vao_capacity;
    bool prepared;
    fx_rhi_present_mode present_mode;
} gl_surface;

typedef struct gl_attach_id { uint64_t serial; uint32_t mip, layer; } gl_attach_id;
typedef struct gl_framebuffer {
    gl_attach_id colors[FX_RHI_MAX_COLOR_ATTACHMENTS], depth;
    GLuint name;
    uint64_t used;
} gl_framebuffer;

typedef struct gl_attachment { gl_texture *texture; uint32_t mip, layer; } gl_attachment;

typedef struct gl_binding { GLuint name; uint32_t offset; } gl_binding;

typedef enum gl_memory_info { GL_MEMORY_NONE, GL_MEMORY_NVX, GL_MEMORY_ATI } gl_memory_info;

typedef struct gl_device {
    fx_rhi_gl_hooks hooks;
    gl_api api;
    gl_extra extra;
    bool debug, timed, slot_bindings, had_error;
    fx_rhi_shader_cache shader_cache;
    bool has_cache;
    gl_memory_info memory_info;
    char renderer[128];
    char last_error[256];

    GLuint stamps[FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS];
    fx_rhi_timing_ring timing;

    gl_surface surface;
    gl_surface **others;
    uint32_t other_count, other_capacity;
    gl_surface *current; /* NULL: the device's own context */

    fx_rhi_caps caps;
    uint32_t max_renderbuffer;
    GLint max_samples;
    float max_lod_bias, max_anisotropy;

    uint64_t next_serial, clock;
    gl_framebuffer framebuffers[GL_FRAMEBUFFER_CACHE];

    /* Per submit, reset at every pass. */
    gl_pipeline *pipeline;
    /* Whose vertex array is bound in the device's context, and pointed as
     * pointed[] says: a pipeline of the same vertex layout keeps it. */
    gl_pipeline *vao_of;
    uint32_t target_height;
    gl_binding vertex_bindings[GL_MAX_VERTEX_SLOTS];
    bool bindings_dirty, has_index;
    GLuint index_name;
    GLenum index_kind;
    uint32_t index_size;
    /* Where the bound vertex array points, slot by slot; name 0 is not known. */
    gl_binding pointed[GL_MAX_VERTEX_SLOTS];
    bool pointed_known[GL_MAX_VERTEX_SLOTS];
    /* The base vertex the per-vertex slots of pointed[] are moved by: the base
     * vertex a draw has where the API has none (OpenGL ES, or an instanced draw). */
    int32_t pointed_base_vertex;
    GLuint pointed_index;
    GLuint pass_framebuffer;
    uint32_t pass_size[2];
    /* What each colour resolves into at the end of the pass. */
    bool resolving[FX_RHI_MAX_COLOR_ATTACHMENTS];
    gl_texture *resolves[FX_RHI_MAX_COLOR_ATTACHMENTS]; /* NULL: the surface */
    fx_rhi_gl_said said;
} gl_device;

/* GL errors: the queue emptied, its first, 0 for none. */
static inline GLenum gl_check(gl_device *gl) {
    GLenum first = 0, e;
    for (int i = 0; i < 16 && (e = gl->api.getError()) != FX_GL_NO_ERROR; i++)
        if (!first) first = e;
    return first;
}
/* The driver refused something: the queue emptied and the callback's note cleared. */
static inline GLenum gl_refused(gl_device *gl) {
    GLenum code = gl_check(gl);
    if (code) gl->had_error = false;
    return code;
}
static inline fx_rhi_result gl_failure(GLenum code) { return code == FX_GL_OUT_OF_MEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_FAILED; }
static inline GLint gl_integer(gl_device *gl, GLenum pname) {
    GLint v[4] = {0};
    gl->api.getIntegerv(pname, v);
    return v[0];
}
static inline uint32_t gl_positive(gl_device *gl, GLenum pname) {
    GLint v = gl_integer(gl, pname);
    return v > 0 ? (uint32_t)v : 0;
}

/* Across the backend's files. */
void GLFN(prepare)(gl_device *gl);
void GLFN(use_context)(gl_device *gl, gl_surface *to);
void GLFN(forget_pointers)(gl_device *gl);
void GLFN(set_draw_buffers)(gl_device *gl, uint32_t count);
void GLFN(forget_framebuffer)(gl_device *gl, gl_framebuffer *entry);
fx_rhi_result GLFN(framebuffer_for)(gl_device *gl, const gl_attachment *colors, uint32_t count, const gl_attachment *depth, GLuint *out);
void GLFN(build_caps)(gl_device *gl, const fx_rhi_gl_context *ctx);
fx_rhi_result GLFN(bind_vertex_array)(gl_device *gl, gl_pipeline *pipeline);
bool GLFN(by_slot)(const gl_device *gl, const fx_rhi_vertex_attribute *attributes, uint32_t attribute_count,
                   const fx_rhi_vertex_buffer_layout *buffers, uint32_t buffer_count);
void GLFN(surface_size)(void *impl, void *native, uint32_t size[2]);

/* The vtable's entries, by file. */
fx_rhi_result GLFN(create_buffer)(void *impl, const fx_rhi_buffer_desc *desc, void **native);
void GLFN(destroy_buffer)(void *impl, void *native);
fx_rhi_result GLFN(update_buffer)(void *impl, void *native, size_t offset, const void *bytes, size_t size);
fx_rhi_result GLFN(create_texture)(void *impl, const fx_rhi_texture_desc *desc, void **native);
void GLFN(destroy_texture)(void *impl, void *native);
fx_rhi_result GLFN(write_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                  const void *bytes, size_t row_pitch, size_t slice_pitch);
fx_rhi_result GLFN(read_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);
fx_rhi_result GLFN(create_sampler)(void *impl, const fx_rhi_sampler_desc *desc, void **native);
void GLFN(destroy_sampler)(void *impl, void *native);
fx_rhi_result GLFN(create_shader)(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
void GLFN(destroy_shader)(void *impl, void *native);
fx_rhi_result GLFN(create_pipeline)(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
void GLFN(destroy_pipeline)(void *impl, void *native);
fx_rhi_result GLFN(create_surface)(void *impl, const fx_rhi_surface_desc *desc, void **native);
void GLFN(destroy_surface)(void *impl, void *native);
fx_rhi_result GLFN(resize_surface)(void *impl, void *native, uint32_t width, uint32_t height);
fx_rhi_result GLFN(present)(void *impl, void *native, fx_rhi_present_mode mode);
fx_rhi_result GLFN(submit)(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);

#endif
