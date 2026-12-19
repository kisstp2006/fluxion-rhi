/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The WebGL 2 backend, inside: OpenGL ES 3.0 in a browser through Fluxion
 * WebGL, whose calls are the page's WebAssembly imports (and a recording
 * stub off a browser, which the tests run against).
 *
 * The model is the OpenGL backend's - a vertex array per pipeline, blocks and
 * samplers bound by name when the pipeline is made, rectangles flipped to the
 * top left, drawn images read back turned over - and the GL tokens, format
 * table and byte shuffling are GLCommon's. What is here is what WebGL does
 * otherwise:
 *
 * There is no context to make: the page made the canvas and its context, and
 * the one surface is the canvas, sized and shown by the page.
 *
 * The caps are asked of the context: a framebuffer is built around a texel of
 * each format and asked whether it is complete, and a compressed format is
 * there once the page switched its extension on.
 *
 * There is no drawBuffers (one colour attachment), no samplerParameterf (a
 * level range is whole levels), no compressedTexImage3D (compressed textures
 * are flat or cubes) and no base vertex: an indexed draw with one moves the
 * per-vertex attribute pointers instead, which also works with instancing.
 *
 * A depth texture, and a 32-bit float one, is incomplete to WebGL if a
 * linear filter reads it, so a sampler that asks for one is given a nearest
 * twin for those textures - unless it compares, which is a shadow map.
 *
 * Passes into textures share one framebuffer, whose attachments change only
 * where the next pass's differ, and come off it when a texture is destroyed. */
#ifndef FLUXION_RHI_WEBGL_H
#define FLUXION_RHI_WEBGL_H

#include "../fluxion_rhi_internal.h"
#include "../GLCommon/fluxion_rhi_glcommon.h"
#include "fluxion_webgl.h"

enum {
    WEBGL_MAX_VERTEX_SLOTS = 8,
    WEBGL_SAMPLER_PARAMS = 10, /* two filters, three wraps, two levels, a comparison's two, anisotropy */
    WEBGL_LOD_LIMIT = 1000,    /* ES 3.0's initial level range is minus and plus this */
};

/* Tokens Fluxion WebGL does not name, as the ES 3.0 and extension registries print them. */
enum {
    WEBGL_TEXTURE_MIN_LOD = 0x813A, WEBGL_TEXTURE_MAX_LOD = 0x813B,
    WEBGL_TEXTURE_COMPARE_MODE = 0x884C, WEBGL_TEXTURE_COMPARE_FUNC = 0x884D, WEBGL_COMPARE_REF_TO_TEXTURE = 0x884E,
    WEBGL_TEXTURE_MAX_ANISOTROPY = 0x84FE, WEBGL_MAX_TEXTURE_MAX_ANISOTROPY = 0x84FF,
};

typedef struct webgl_buffer { uint32_t name, target; size_t size; } webgl_buffer;

typedef struct webgl_texture {
    uint32_t name;   /* a renderbuffer when multisampled */
    uint32_t target; /* FX_WEBGL_RENDERBUFFER for a renderbuffer */
    fx_rhi_dimension dimension;
    uint32_t width, height, depth_or_layers, mip_levels, samples;
    fx_rhi_format format;
    const fx_rhi_gl_format *native;
    bool filterable;         /* read linearly as it is; else a sampler's nearest twin reads it */
    fx_rhi_gl_images images; /* drawn by a pass since written */
} webgl_texture;

typedef struct webgl_sampler {
    uint32_t name, unfiltered; /* the nearest twin, made when first wanted */
    fx_rhi_sampler_desc desc;
} webgl_sampler;

/* The page forgets a program the moment it is deleted, so one goes when the
 * caller has destroyed it and the last pipeline made from it is gone. */
typedef struct webgl_shader { uint32_t program, pipelines; bool destroyed; } webgl_shader;

typedef struct webgl_pipeline {
    webgl_shader *shader;
    uint32_t program, vao;
    bool vao_ready, writes_color;
    uint32_t attribute_count, buffer_count;
    fx_rhi_vertex_attribute *attributes;
    fx_rhi_vertex_buffer_layout buffers[WEBGL_MAX_VERTEX_SLOTS];
    uint32_t topology;
    fx_rhi_blend_state blend;
    fx_rhi_depth_state depth;
    fx_rhi_cull cull;
    fx_rhi_front_face front_face;
} webgl_pipeline;

/* An image on the shared framebuffer, at the point its format goes to. */
typedef struct webgl_attached { const webgl_texture *texture; uint32_t mip, layer, point; } webgl_attached;

typedef struct webgl_binding { uint32_t buffer, offset; } webgl_binding;
/* Where a slot's attributes point: its buffer, and how far in - the base
 * vertex's vertices further for a slot that steps per vertex. */
typedef struct webgl_pointed { uint32_t buffer; int64_t at; bool known; } webgl_pointed;

typedef struct webgl_device {
    bool debug, surface_claimed;
    char renderer[128];
    fx_rhi_caps caps;

    /* What every pass into a texture and every readback draws through, made
     * when first wanted; complete says it was checked as it stands. */
    uint32_t fbo, resolve_fbo;
    webgl_attached color, depth, resolve;
    bool complete;

    /* Per submit. */
    webgl_pipeline *pipeline;
    uint32_t pass_size[2];
    bool resolving;
    webgl_texture *resolve_to; /* NULL: the canvas */
    webgl_binding vertex_bindings[WEBGL_MAX_VERTEX_SLOTS];
    bool bindings_dirty, has_index;
    int32_t flushed_base_vertex;
    uint32_t index_buffer, index_kind, index_size;
    webgl_pointed pointed[WEBGL_MAX_VERTEX_SLOTS];
    uint32_t pointed_index;
    fx_rhi_gl_said said;
} webgl_device;

/* The rules, apart from the asking so tests can give the answers. */
/* What a format can do, given whether its extension is on (compressed),
 * whether a framebuffer around it was complete, and its sample counts. */
fx_rhi_format_support fx_rhi__webgl_support_for(fx_rhi_format format, bool extension_on, bool renders, uint8_t samples);
/* The extension a compressed format is in, NULL for the rest. */
const char *fx_rhi__webgl_extension_of(fx_rhi_format format);
/* Filtered linearly and blended with nothing switched on: not depth, not 32-bit float. */
bool fx_rhi__webgl_plain_filter(fx_rhi_format format);
/* A sampler's parameters in the order they are set, as pname, value pairs: how many. */
uint32_t fx_rhi__webgl_sampler_params(const fx_rhi_sampler_desc *desc, uint32_t max_anisotropy, int32_t out[WEBGL_SAMPLER_PARAMS][2]);
/* A level bound as a whole level: the lower rounded down, the upper up. */
int32_t fx_rhi__webgl_lod_param(float value, bool upper);
/* Whether a sampler asks of a texture a filter that would leave it black. */
bool fx_rhi__webgl_needs_unfiltered(const fx_rhi_sampler_desc *desc, bool filterable);

/* Across the backend's files. */
void fx_rhi__webgl_forget_pointers(webgl_device *wgl);
/* The shared framebuffer bound with these on it (NULL: nothing there), and whether it is complete. */
bool fx_rhi__webgl_attach(webgl_device *wgl, const webgl_texture *color, uint32_t color_mip, uint32_t color_layer,
                          const webgl_texture *depth, uint32_t depth_mip, uint32_t depth_layer);
/* A texture taken off every framebuffer it is on, before it goes. */
void fx_rhi__webgl_detach_texture(webgl_device *wgl, const webgl_texture *texture);
void fx_rhi__webgl_attach_to(uint32_t target, uint32_t point, const webgl_texture *t, uint32_t mip, uint32_t layer);
uint32_t fx_rhi__webgl_sampler_for(webgl_sampler *sampler, const webgl_texture *texture, uint32_t max_anisotropy);

/* The vtable's entries, by file. */
fx_rhi_result fx_rhi__webgl_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native);
void fx_rhi__webgl_destroy_buffer(void *impl, void *native);
fx_rhi_result fx_rhi__webgl_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size);
fx_rhi_result fx_rhi__webgl_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
void fx_rhi__webgl_destroy_texture(void *impl, void *native);
fx_rhi_result fx_rhi__webgl_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch);
fx_rhi_result fx_rhi__webgl_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);
fx_rhi_result fx_rhi__webgl_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native);
void fx_rhi__webgl_destroy_sampler(void *impl, void *native);
fx_rhi_result fx_rhi__webgl_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
void fx_rhi__webgl_destroy_shader(void *impl, void *native);
fx_rhi_result fx_rhi__webgl_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
void fx_rhi__webgl_destroy_pipeline(void *impl, void *native);
fx_rhi_result fx_rhi__webgl_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);

#endif
