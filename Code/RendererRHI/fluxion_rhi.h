/* SPDX-License-Identifier: BSL-1.0 */
/* Fluxion RHI: one way to draw over OpenGL, OpenGL ES, WebGL, Direct3D 11 and
 * 12 and Vulkan.
 *
 *     fx_rhi_device_desc desc = {0};
 *     desc.gl = &hooks;                      // or a backend by name
 *     fx_rhi_device *device;
 *     if (fx_rhi_device_open(&desc, &device)) return;
 *
 *     fx_rhi_surface_desc surface_desc = {0};
 *     fx_rhi_surface surface;
 *     fx_rhi_create_surface(device, &surface_desc, &surface);
 *
 *     for (;;) {
 *         fx_rhi_pass_desc pass = {0};
 *         pass.color_count = 1;
 *         pass.colors[0] = fx_rhi_color_to_surface(surface);
 *         fx_rhi_begin(device);
 *         fx_rhi_cmd_begin_pass(device, &pass);
 *         fx_rhi_cmd_set_pipeline(device, pipeline);
 *         fx_rhi_cmd_set_vertex_buffer(device, 0, quad, 0);
 *         fx_rhi_cmd_draw(device, 4, 1, 0);
 *         fx_rhi_cmd_end_pass(device);
 *         if (fx_rhi_submit(device)) puts(fx_rhi_device_diagnostics(device));
 *         fx_rhi_present(device, surface);
 *     }
 *
 * Handles, not pointers: everything a create gives back is eight bytes with a
 * generation in them, and zero is none. A destroyed handle is
 * FX_RHI_INVALID_HANDLE, found before the backend is asked.
 *
 * Validation is here, once. A draw outside a pass, a vertex buffer where an
 * index buffer was wanted, a texture that cannot be drawn into: the call or
 * the submit refuses it with FX_RHI_INVALID_ARGUMENT and
 * fx_rhi_device_diagnostics says why (and which command), so every backend
 * gives the same answer and can take a list that makes sense for granted.
 *
 * Recording never fails as a call: a list that ran out of memory says so when
 * it is submitted. fx_rhi_record takes many commands at once, which is how a
 * program in another language records a frame in one call.
 *
 * A zeroed description is a sensible one wherever zero can mean the usual
 * thing; where it cannot (a clear colour's alpha, a depth clear of one, a
 * viewport's far depth) the fx_rhi_color_to_*, fx_rhi_depth_to and
 * fx_rhi_viewport_of helpers fill it in.
 *
 * One thread: a device is used from the thread that opened it. */
#ifndef FLUXION_RHI_H
#define FLUXION_RHI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "fluxion_basics.h"

#if !defined(FX_RHI_SHARED)
# define FX_RHI_API
#elif defined(FX_RHI_BUILD)
# define FX_RHI_API FX_EXPORT
#else
# define FX_RHI_API FX_IMPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define FX_RHI_ABI_VERSION 1
#define FX_RHI_MAX_COLOR_ATTACHMENTS 8
#define FX_RHI_MAX_VERTEX_BUFFERS 32
#define FX_RHI_MAX_TEXTURE_SLOTS 16
#define FX_RHI_MAX_TIMESTAMPS 32
/* The most of a uniform buffer one binding covers. */
#define FX_RHI_MAX_UNIFORM_RANGE 65536
/* mip_levels: every level down to one texel. */
#define FX_RHI_FULL_MIPS 0xFFFFFFFFu

typedef enum fx_rhi_result {
    FX_RHI_OK = 0,
    FX_RHI_UNSUPPORTED,      /* fine, and this device cannot: another might */
    FX_RHI_NO_DEVICE,
    FX_RHI_DEVICE_LOST,
    FX_RHI_SHADER_FAILED,
    FX_RHI_PIPELINE_FAILED,
    FX_RHI_INVALID_HANDLE,
    FX_RHI_INVALID_ARGUMENT, /* wrong on every device */
    FX_RHI_FAILED,
    FX_RHI_OUT_OF_MEMORY,
} fx_rhi_result;

/* Which backend: AUTO only in a fx_rhi_device_desc, where it picks Direct3D
 * 11 on Windows, OpenGL where hooks are given and WebGL in a browser. */
typedef enum fx_rhi_backend {
    FX_RHI_AUTO = 0,
    FX_RHI_NONE,
    FX_RHI_GL,
    FX_RHI_GLES,
    FX_RHI_D3D11,
    FX_RHI_D3D12,
    FX_RHI_WEBGL,
    FX_RHI_VULKAN,
    FX_RHI_OTHER,
} fx_rhi_backend;

/* Which clip space a projection for the device is built for: OpenGL's (depth
 * -1..1) or Direct3D's (0..1, Vulkan's too). */
typedef enum fx_rhi_clip { FX_RHI_CLIP_GL = 0, FX_RHI_CLIP_D3D } fx_rhi_clip;

#define FX_RHI_HANDLE(name) typedef struct fx_rhi_##name { uint64_t bits; } fx_rhi_##name
FX_RHI_HANDLE(buffer);
FX_RHI_HANDLE(texture);
FX_RHI_HANDLE(sampler);
FX_RHI_HANDLE(shader);
FX_RHI_HANDLE(pipeline);
FX_RHI_HANDLE(surface);
#undef FX_RHI_HANDLE

typedef struct fx_rhi_device fx_rhi_device;

/* ---- Formats ------------------------------------------------------------ */

typedef enum fx_rhi_format {
    FX_RHI_FORMAT_NONE = 0,
    FX_RHI_R8_UNORM,
    FX_RHI_RG8_UNORM,
    FX_RHI_RGBA8_UNORM,
    FX_RHI_RGBA8_UNORM_SRGB,
    FX_RHI_BGRA8_UNORM,
    FX_RHI_BGRA8_UNORM_SRGB,
    FX_RHI_R16_FLOAT,
    FX_RHI_RG16_FLOAT,
    FX_RHI_RGBA16_FLOAT,
    FX_RHI_R32_FLOAT,
    FX_RHI_RG32_FLOAT,
    FX_RHI_RGBA32_FLOAT,
    FX_RHI_RGB10A2_UNORM,
    FX_RHI_RG11B10_FLOAT,
    FX_RHI_DEPTH16_UNORM,
    FX_RHI_DEPTH24_STENCIL8,
    FX_RHI_DEPTH32_FLOAT,
    FX_RHI_DEPTH32_FLOAT_STENCIL8,
    FX_RHI_BC1_RGBA_UNORM,
    FX_RHI_BC1_RGBA_UNORM_SRGB,
    FX_RHI_BC3_RGBA_UNORM,
    FX_RHI_BC3_RGBA_UNORM_SRGB,
    FX_RHI_BC4_R_UNORM,
    FX_RHI_BC5_RG_UNORM,
    FX_RHI_BC6H_RGB_UFLOAT,
    FX_RHI_BC7_RGBA_UNORM,
    FX_RHI_BC7_RGBA_UNORM_SRGB,
    FX_RHI_ETC2_RGB8_UNORM,
    FX_RHI_ETC2_RGB8_UNORM_SRGB,
    FX_RHI_ETC2_RGBA8_UNORM,
    FX_RHI_ETC2_RGBA8_UNORM_SRGB,
    FX_RHI_ASTC_4X4_UNORM,
    FX_RHI_ASTC_4X4_UNORM_SRGB,
    FX_RHI_ASTC_6X6_UNORM,
    FX_RHI_ASTC_6X6_UNORM_SRGB,
    FX_RHI_ASTC_8X8_UNORM,
    FX_RHI_ASTC_8X8_UNORM_SRGB,
    FX_RHI_FORMAT_COUNT,
} fx_rhi_format;

/* A format's block: one texel for a plain format, 4x4 (6x6, 8x8) for a
 * compressed one. */
typedef struct fx_rhi_format_info {
    uint8_t block_bytes, block_width, block_height, channels;
    bool is_float, srgb, depth, stencil;
} fx_rhi_format_info;

FX_RHI_API const fx_rhi_format_info *fx_rhi_format_describe(fx_rhi_format format);
FX_RHI_API bool fx_rhi_format_is_compressed(fx_rhi_format format);
/* Bytes in one row (of blocks) width texels wide, rows (of blocks) in height. */
FX_RHI_API size_t fx_rhi_format_row_bytes(fx_rhi_format format, uint32_t width);
FX_RHI_API uint32_t fx_rhi_format_row_count(fx_rhi_format format, uint32_t height);
FX_RHI_API size_t fx_rhi_format_image_bytes(fx_rhi_format format, uint32_t width, uint32_t height);
/* A level's size: max(1, size >> level). The levels a size has, to 1x1x1. */
FX_RHI_API uint32_t fx_rhi_mip_extent(uint32_t size, uint32_t level);
FX_RHI_API uint32_t fx_rhi_full_mip_count(uint32_t width, uint32_t height, uint32_t depth);

/* ---- Buffers ------------------------------------------------------------ */

typedef enum fx_rhi_buffer_kind { FX_RHI_VERTEX_BUFFER = 0, FX_RHI_INDEX_BUFFER, FX_RHI_UNIFORM_BUFFER } fx_rhi_buffer_kind;

typedef struct fx_rhi_buffer_desc {
    fx_rhi_buffer_kind kind;
    bool dynamic;          /* rewritten often; a uniform buffer always is */
    size_t size;
    const void *data;      /* the first data_size bytes, or NULL */
    size_t data_size;
    const char *label;
} fx_rhi_buffer_desc;

/* ---- Textures ----------------------------------------------------------- */

typedef enum fx_rhi_dimension { FX_RHI_D2 = 0, FX_RHI_CUBE, FX_RHI_D3, FX_RHI_D2_ARRAY } fx_rhi_dimension;

/* usage zero is FX_RHI_USAGE_SAMPLED. */
enum { FX_RHI_USAGE_SAMPLED = 1, FX_RHI_USAGE_RENDER_TARGET = 2 };

typedef struct fx_rhi_texture_desc {
    fx_rhi_dimension dimension;
    uint32_t width, height;
    uint32_t depth_or_layers; /* a volume's depth, an array's layers; zero is one */
    uint32_t mip_levels;      /* zero is one; FX_RHI_FULL_MIPS is the whole chain */
    uint32_t samples;         /* zero is one */
    fx_rhi_format format;
    uint32_t usage;
    /* Level zero of every layer, face or slice, top row first, or NULL. */
    const void *data;
    size_t data_size;
    size_t row_pitch;         /* zero is tightly packed */
    float clear_color[4];     /* what Direct3D 12 clears fastest to */
    const char *label;
} fx_rhi_texture_desc;

typedef struct fx_rhi_texture_info {
    fx_rhi_dimension dimension;
    uint32_t width, height, depth_or_layers, mip_levels, samples;
    fx_rhi_format format;
    uint32_t usage;
} fx_rhi_texture_info;

typedef struct fx_rhi_subresource { uint32_t mip, layer; } fx_rhi_subresource;

/* A box in one level; a zero size runs to the level's edge. */
typedef struct fx_rhi_texture_region { uint32_t mip, x, y, z, width, height, depth; } fx_rhi_texture_region;

/* ---- Samplers ----------------------------------------------------------- */

typedef enum fx_rhi_filter { FX_RHI_LINEAR = 0, FX_RHI_NEAREST } fx_rhi_filter;
typedef enum fx_rhi_mip_filter { FX_RHI_MIP_NONE = 0, FX_RHI_MIP_NEAREST, FX_RHI_MIP_LINEAR } fx_rhi_mip_filter;
typedef enum fx_rhi_wrap { FX_RHI_CLAMP = 0, FX_RHI_REPEAT, FX_RHI_MIRROR, FX_RHI_BORDER } fx_rhi_wrap;
typedef enum fx_rhi_border_color { FX_RHI_TRANSPARENT_BLACK = 0, FX_RHI_OPAQUE_BLACK, FX_RHI_OPAQUE_WHITE } fx_rhi_border_color;
/* DEFAULT: a sampler that does not compare, a depth test of LESS. */
typedef enum fx_rhi_compare {
    FX_RHI_COMPARE_DEFAULT = 0,
    FX_RHI_NEVER,
    FX_RHI_LESS,
    FX_RHI_EQUAL,
    FX_RHI_LESS_EQUAL,
    FX_RHI_GREATER,
    FX_RHI_NOT_EQUAL,
    FX_RHI_GREATER_EQUAL,
    FX_RHI_ALWAYS,
} fx_rhi_compare;

typedef struct fx_rhi_sampler_desc {
    fx_rhi_filter min_filter, mag_filter;
    fx_rhi_mip_filter mip_filter;
    fx_rhi_wrap wrap_u, wrap_v, wrap_w;
    uint32_t max_anisotropy;  /* zero and one are off; above the device's is its most */
    fx_rhi_compare compare;
    fx_rhi_border_color border;
    /* lod_min = lod_max = 0 is no clamp (the top level alone is MIP_NONE). */
    float lod_min, lod_max, lod_bias;
} fx_rhi_sampler_desc;

/* ---- Shaders and pipelines ---------------------------------------------- */

typedef struct fx_rhi_shader_source { const char *vertex, *fragment; } fx_rhi_shader_source;
typedef struct fx_rhi_shader_words {
    const uint32_t *vertex;
    size_t vertex_count;
    const uint32_t *fragment;
    size_t fragment_count;
} fx_rhi_shader_words;

/* The stages in every language a program has them in; each backend takes the
 * one it speaks (GLSL, GLSL ES, HLSL, SPIR-V) and says so if it is missing. */
typedef struct fx_rhi_shader_desc {
    fx_rhi_shader_source glsl, glsl_es, hlsl;
    fx_rhi_shader_words spirv;
    const char *label;
} fx_rhi_shader_desc;

typedef enum fx_rhi_vertex_format {
    FX_RHI_FLOAT = 0,
    FX_RHI_FLOAT2,
    FX_RHI_FLOAT3,
    FX_RHI_FLOAT4,
    FX_RHI_UBYTE4_NORM,
    FX_RHI_UBYTE4,
    FX_RHI_UINT,
    FX_RHI_INT,
} fx_rhi_vertex_format;
FX_RHI_API uint32_t fx_rhi_vertex_format_size(fx_rhi_vertex_format format);

typedef enum fx_rhi_index_format { FX_RHI_INDEX_U16 = 0, FX_RHI_INDEX_U32 } fx_rhi_index_format;
typedef enum fx_rhi_topology { FX_RHI_TRIANGLES = 0, FX_RHI_TRIANGLE_STRIP, FX_RHI_LINES, FX_RHI_LINE_STRIP, FX_RHI_POINTS } fx_rhi_topology;
typedef enum fx_rhi_vertex_step { FX_RHI_PER_VERTEX = 0, FX_RHI_PER_INSTANCE } fx_rhi_vertex_step;

typedef struct fx_rhi_vertex_buffer_layout { uint32_t stride; fx_rhi_vertex_step step; } fx_rhi_vertex_buffer_layout;
typedef struct fx_rhi_vertex_attribute { uint32_t location; fx_rhi_vertex_format format; uint32_t offset, buffer; } fx_rhi_vertex_attribute;

typedef enum fx_rhi_blend_factor {
    FX_RHI_ZERO = 0,
    FX_RHI_ONE,
    FX_RHI_SRC_COLOR,
    FX_RHI_ONE_MINUS_SRC_COLOR,
    FX_RHI_SRC_ALPHA,
    FX_RHI_ONE_MINUS_SRC_ALPHA,
    FX_RHI_DST_COLOR,
    FX_RHI_ONE_MINUS_DST_COLOR,
    FX_RHI_DST_ALPHA,
    FX_RHI_ONE_MINUS_DST_ALPHA,
} fx_rhi_blend_factor;
typedef enum fx_rhi_blend_op { FX_RHI_ADD = 0, FX_RHI_SUBTRACT, FX_RHI_REVERSE_SUBTRACT, FX_RHI_MIN, FX_RHI_MAX } fx_rhi_blend_op;

typedef struct fx_rhi_blend_state {
    bool enabled;
    fx_rhi_blend_factor src_rgb, dst_rgb;
    fx_rhi_blend_op op_rgb;
    fx_rhi_blend_factor src_alpha, dst_alpha;
    fx_rhi_blend_op op_alpha;
} fx_rhi_blend_state;

static const fx_rhi_blend_state FX_RHI_BLEND_ALPHA = {true, FX_RHI_SRC_ALPHA, FX_RHI_ONE_MINUS_SRC_ALPHA, FX_RHI_ADD, FX_RHI_ONE, FX_RHI_ONE_MINUS_SRC_ALPHA, FX_RHI_ADD};
static const fx_rhi_blend_state FX_RHI_BLEND_PREMULTIPLIED = {true, FX_RHI_ONE, FX_RHI_ONE_MINUS_SRC_ALPHA, FX_RHI_ADD, FX_RHI_ONE, FX_RHI_ONE_MINUS_SRC_ALPHA, FX_RHI_ADD};
static const fx_rhi_blend_state FX_RHI_BLEND_ADDITIVE = {true, FX_RHI_SRC_ALPHA, FX_RHI_ONE, FX_RHI_ADD, FX_RHI_ONE, FX_RHI_ONE, FX_RHI_ADD};

typedef struct fx_rhi_depth_state {
    bool test, write;
    fx_rhi_compare compare;
    int32_t bias;
    float slope_bias;
} fx_rhi_depth_state;

typedef enum fx_rhi_cull { FX_RHI_CULL_NONE = 0, FX_RHI_CULL_BACK, FX_RHI_CULL_FRONT } fx_rhi_cull;
typedef enum fx_rhi_front_face { FX_RHI_CCW = 0, FX_RHI_CW } fx_rhi_front_face;

typedef struct fx_rhi_pipeline_desc {
    fx_rhi_shader shader;
    const fx_rhi_vertex_attribute *attributes;
    uint32_t attribute_count;
    const fx_rhi_vertex_buffer_layout *buffers;
    uint32_t buffer_count;
    fx_rhi_topology topology;
    fx_rhi_blend_state blend;
    fx_rhi_depth_state depth;
    fx_rhi_cull cull;
    fx_rhi_front_face front_face;
    /* The names a shader's uniform blocks and textures have, in slot order,
     * for the backends that bind by name (OpenGL, WebGL). */
    const char *const *uniform_blocks;
    uint32_t uniform_block_count;
    const char *const *textures;
    uint32_t texture_count;
    /* The pass's colour formats in order, up to the first NONE. */
    fx_rhi_format color_formats[FX_RHI_MAX_COLOR_ATTACHMENTS];
    fx_rhi_format depth_format;
    uint32_t samples; /* zero is one */
    const char *label;
} fx_rhi_pipeline_desc;

/* ---- Passes ------------------------------------------------------------- */

typedef struct fx_rhi_viewport { float x, y, width, height, min_depth, max_depth; } fx_rhi_viewport;
typedef struct fx_rhi_rect { int32_t x, y; uint32_t width, height; } fx_rhi_rect;

typedef enum fx_rhi_load_op { FX_RHI_LOAD_CLEAR = 0, FX_RHI_LOAD_KEEP, FX_RHI_LOAD_DONT_CARE } fx_rhi_load_op;

/* Draws into a texture or a surface (one of the two), and resolves into one
 * of the two if multisampled. */
typedef struct fx_rhi_color_attachment {
    fx_rhi_texture texture;
    fx_rhi_surface surface;
    uint32_t mip_level, layer;
    fx_rhi_load_op load;
    float clear_color[4];
    fx_rhi_texture resolve_texture;
    fx_rhi_surface resolve_surface;
} fx_rhi_color_attachment;

typedef struct fx_rhi_depth_attachment {
    fx_rhi_texture texture; /* none: no depth */
    uint32_t mip_level, layer;
    fx_rhi_load_op load;
    float clear_depth;
    uint8_t clear_stencil;
} fx_rhi_depth_attachment;

typedef struct fx_rhi_pass_desc {
    uint32_t color_count;
    fx_rhi_color_attachment colors[FX_RHI_MAX_COLOR_ATTACHMENTS];
    fx_rhi_depth_attachment depth;
} fx_rhi_pass_desc;

static inline fx_rhi_color_attachment fx_rhi_color_to_texture(fx_rhi_texture texture) {
    fx_rhi_color_attachment a = {0};
    a.texture = texture;
    a.clear_color[3] = 1;
    return a;
}
static inline fx_rhi_color_attachment fx_rhi_color_to_surface(fx_rhi_surface surface) {
    fx_rhi_color_attachment a = {0};
    a.surface = surface;
    a.clear_color[3] = 1;
    return a;
}
static inline fx_rhi_depth_attachment fx_rhi_depth_to(fx_rhi_texture texture) {
    fx_rhi_depth_attachment a = {0};
    a.texture = texture;
    a.clear_depth = 1;
    return a;
}
static inline fx_rhi_viewport fx_rhi_viewport_of(float width, float height) {
    fx_rhi_viewport v = {0, 0, width, height, 0, 1};
    return v;
}

/* ---- Surfaces ----------------------------------------------------------- */

/* How frames meet the display: ENABLED waits for it (vsync), DISABLED never
 * does, ADAPTIVE waits unless late, MAILBOX replaces a frame not yet shown. */
typedef enum fx_rhi_present_mode { FX_RHI_PRESENT_ENABLED = 0, FX_RHI_PRESENT_DISABLED, FX_RHI_PRESENT_ADAPTIVE, FX_RHI_PRESENT_MAILBOX } fx_rhi_present_mode;

/* An OpenGL context made elsewhere (the platform, GLFW, SDL). */
typedef struct fx_rhi_gl_hooks {
    void *context;
    void *(*get_proc_address)(void *context, const char *name);
    void (*swap_buffers)(void *context);
    void (*framebuffer_size)(void *context, uint32_t size[2]);
    void (*make_current)(void *context); /* may be NULL */
} fx_rhi_gl_hooks;

/* A window's OpenGL side, for a surface on a second window. */
typedef struct fx_rhi_gl_window {
    void (*make_current)(void *context);
    void (*swap_buffers)(void *context);
    void (*framebuffer_size)(void *context, uint32_t size[2]);
    void (*set_swap_interval)(void *context, fx_rhi_present_mode mode);
} fx_rhi_gl_window;

typedef struct fx_rhi_window_hooks {
    void *context;
    /* A VkSurfaceKHR of the window from this instance, or 0. */
    uint64_t (*make_vulkan_surface)(void *context, uintptr_t instance, const void *get_instance_proc_addr);
    const fx_rhi_gl_window *gl; /* may be NULL */
} fx_rhi_window_hooks;

typedef struct fx_rhi_surface_desc {
    uintptr_t native_window;   /* HWND, ANativeWindow*, X11 Window... */
    uintptr_t native_instance; /* HINSTANCE, Display*... */
    uint64_t vulkan_surface;   /* made already, from fx_rhi_vulkan_instance's instance */
    const fx_rhi_window_hooks *window;
    uint32_t width, height;
    fx_rhi_present_mode present_mode;
} fx_rhi_surface_desc;

/* ---- Opening a device --------------------------------------------------- */

typedef enum fx_rhi_hlsl_optimization { FX_RHI_HLSL_FULL = 0, FX_RHI_HLSL_FAST_COMPILE } fx_rhi_hlsl_optimization;

/* Where compiled shaders are kept between runs, keyed by a hash of the source
 * and the compiler's options. */
typedef struct fx_rhi_shader_cache {
    void *context;
    /* The bytes under key, which stay the cache's until release; false: none. */
    bool (*load)(void *context, const uint8_t key[32], const void **bytes, size_t *size);
    void (*release)(void *context, const void *bytes); /* may be NULL */
    void (*store)(void *context, const uint8_t key[32], const void *bytes, size_t size);
    /* The source a key was compiled from, for a tool that rebuilds the cache. May be NULL. */
    void (*keep_source)(void *context, const uint8_t key[32], const char *target, const char *source, size_t size);
} fx_rhi_shader_cache;

typedef struct fx_rhi_device_desc {
    fx_rhi_backend backend;
    const fx_rhi_gl_hooks *gl;
    bool debug;    /* the API's validation layer, where there is one */
    bool software; /* WARP on Direct3D */
    const fx_rhi_shader_cache *shader_cache;
    fx_rhi_hlsl_optimization hlsl_optimization;
} fx_rhi_device_desc;

/* ---- What a device can do ----------------------------------------------- */

enum {
    FX_RHI_FORMAT_SAMPLED = 1,
    FX_RHI_FORMAT_FILTERABLE = 2,
    FX_RHI_FORMAT_RENDER_TARGET = 4,
    FX_RHI_FORMAT_BLENDABLE = 8,
    FX_RHI_FORMAT_GENERATE_MIPS = 16,
};

typedef struct fx_rhi_format_support {
    uint8_t flags;
    uint8_t sample_counts; /* bit n: 1 << n samples */
    uint8_t dimensions;    /* bit per fx_rhi_dimension */
    uint8_t reserved;
} fx_rhi_format_support;

typedef struct fx_rhi_limits {
    uint32_t max_texture_2d, max_texture_3d, max_texture_cube, max_texture_layers;
    uint32_t max_anisotropy, max_color_attachments, uniform_offset_alignment;
} fx_rhi_limits;

enum {
    FX_RHI_FEATURE_SAMPLER_BORDER = 1,
    FX_RHI_FEATURE_SAMPLER_LOD_BIAS = 2,
    FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS = 4,
    FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT = 8,
    FX_RHI_FEATURE_TIMESTAMPS = 16,
};

typedef struct fx_rhi_caps {
    fx_rhi_limits limits;
    uint32_t features;
    fx_rhi_format_support formats[FX_RHI_FORMAT_COUNT];
} fx_rhi_caps;

typedef struct fx_rhi_memory { uint64_t total_kib, available_kib, evictions, evicted_kib; } fx_rhi_memory;

/* When the GPU reached each mark of a finished frame, in nanoseconds from the
 * first; bit n of kept says mark n was reached. */
typedef struct fx_rhi_timings {
    uint64_t marks[FX_RHI_MAX_TIMESTAMPS];
    uint32_t kept;
} fx_rhi_timings;

typedef struct fx_rhi_info {
    fx_rhi_backend backend;
    const char *renderer; /* the GPU and driver, as the API says them */
    const char *name;     /* the backend's */
} fx_rhi_info;

/* ---- The device --------------------------------------------------------- */

typedef struct fx_rhi_opener fx_rhi_opener; /* fluxion_rhi_backend.h */

FX_RHI_API uint32_t fx_rhi_abi_version(void);
/* The backends this build can open, NONE among them. */
FX_RHI_API const fx_rhi_backend *fx_rhi_available(size_t *count);
FX_RHI_API bool fx_rhi_vulkan_loader_available(void);

FX_RHI_API fx_rhi_result fx_rhi_device_open(const fx_rhi_device_desc *desc, fx_rhi_device **out);
/* On a backend the caller brings; desc->backend is not looked at. */
FX_RHI_API fx_rhi_result fx_rhi_device_open_with(const fx_rhi_device_desc *desc, const fx_rhi_opener *opener, fx_rhi_device **out);
/* Destroys everything still alive on it, then the device. */
FX_RHI_API void fx_rhi_device_close(fx_rhi_device *device);

FX_RHI_API fx_rhi_backend fx_rhi_device_backend(const fx_rhi_device *device);
FX_RHI_API fx_rhi_info fx_rhi_device_info(const fx_rhi_device *device);
FX_RHI_API fx_rhi_clip fx_rhi_device_clip(const fx_rhi_device *device);
FX_RHI_API const fx_rhi_caps *fx_rhi_device_caps(const fx_rhi_device *device);
/* How full the card is, where the driver says; false where it does not. */
FX_RHI_API bool fx_rhi_device_memory(fx_rhi_device *device, fx_rhi_memory *out);
/* The marks of the newest finished frame, never waiting; false if none. */
FX_RHI_API bool fx_rhi_device_timings(fx_rhi_device *device, fx_rhi_timings *out);
/* The last shader log or refusal, "" when nothing went wrong. */
FX_RHI_API const char *fx_rhi_device_diagnostics(const fx_rhi_device *device);
/* A Vulkan device's VkInstance and vkGetInstanceProcAddr, for making a
 * VkSurfaceKHR from them; false on every other backend. */
FX_RHI_API bool fx_rhi_vulkan_instance(fx_rhi_device *device, uintptr_t *instance, const void **get_instance_proc_addr);

/* ---- Resources ---------------------------------------------------------- */

FX_RHI_API fx_rhi_result fx_rhi_create_buffer(fx_rhi_device *device, const fx_rhi_buffer_desc *desc, fx_rhi_buffer *out);
FX_RHI_API void fx_rhi_destroy_buffer(fx_rhi_device *device, fx_rhi_buffer buffer);
FX_RHI_API fx_rhi_result fx_rhi_update_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, const void *bytes, size_t size);

FX_RHI_API fx_rhi_result fx_rhi_create_texture(fx_rhi_device *device, const fx_rhi_texture_desc *desc, fx_rhi_texture *out);
FX_RHI_API void fx_rhi_destroy_texture(fx_rhi_device *device, fx_rhi_texture texture);
/* Replace a box of one level (region NULL: all of level zero, every layer).
 * Rows top first; a zero pitch is tightly packed. */
FX_RHI_API fx_rhi_result fx_rhi_write_texture(fx_rhi_device *device, fx_rhi_texture texture, const fx_rhi_texture_region *region,
                                              const void *bytes, size_t size, size_t row_pitch, size_t slice_pitch);
/* One image (sub NULL: level zero, layer zero) as RGBA8, top row first,
 * tightly packed into out: width * height * 4 bytes of that level. */
FX_RHI_API fx_rhi_result fx_rhi_read_texture(fx_rhi_device *device, fx_rhi_texture texture, const fx_rhi_subresource *sub, void *out, size_t capacity);
FX_RHI_API fx_rhi_result fx_rhi_texture_info_of(fx_rhi_device *device, fx_rhi_texture texture, fx_rhi_texture_info *out);

FX_RHI_API fx_rhi_result fx_rhi_create_sampler(fx_rhi_device *device, const fx_rhi_sampler_desc *desc, fx_rhi_sampler *out);
FX_RHI_API void fx_rhi_destroy_sampler(fx_rhi_device *device, fx_rhi_sampler sampler);
/* Compiles and links; on failure the driver's log is the diagnostics. */
FX_RHI_API fx_rhi_result fx_rhi_create_shader(fx_rhi_device *device, const fx_rhi_shader_desc *desc, fx_rhi_shader *out);
FX_RHI_API void fx_rhi_destroy_shader(fx_rhi_device *device, fx_rhi_shader shader);
FX_RHI_API fx_rhi_result fx_rhi_create_pipeline(fx_rhi_device *device, const fx_rhi_pipeline_desc *desc, fx_rhi_pipeline *out);
FX_RHI_API void fx_rhi_destroy_pipeline(fx_rhi_device *device, fx_rhi_pipeline pipeline);

FX_RHI_API fx_rhi_result fx_rhi_create_surface(fx_rhi_device *device, const fx_rhi_surface_desc *desc, fx_rhi_surface *out);
FX_RHI_API void fx_rhi_destroy_surface(fx_rhi_device *device, fx_rhi_surface surface);
/* The window changed size; nothing may be drawing. Zero (minimised) is ignored. */
FX_RHI_API fx_rhi_result fx_rhi_resize_surface(fx_rhi_device *device, fx_rhi_surface surface, uint32_t width, uint32_t height);
FX_RHI_API fx_rhi_result fx_rhi_surface_size(fx_rhi_device *device, fx_rhi_surface surface, uint32_t *width, uint32_t *height);
FX_RHI_API fx_rhi_result fx_rhi_set_present_mode(fx_rhi_device *device, fx_rhi_surface surface, fx_rhi_present_mode mode);
FX_RHI_API fx_rhi_result fx_rhi_present(fx_rhi_device *device, fx_rhi_surface surface);

/* ---- Recording ---------------------------------------------------------- */

typedef enum fx_rhi_command_kind {
    FX_RHI_CMD_BEGIN_PASS = 0,
    FX_RHI_CMD_END_PASS,
    FX_RHI_CMD_SET_PIPELINE,
    FX_RHI_CMD_SET_VIEWPORT,
    FX_RHI_CMD_SET_SCISSOR,
    FX_RHI_CMD_SET_VERTEX_BUFFER,
    FX_RHI_CMD_SET_INDEX_BUFFER,
    FX_RHI_CMD_SET_UNIFORM_BUFFER,
    FX_RHI_CMD_SET_TEXTURE,
    FX_RHI_CMD_DRAW,
    FX_RHI_CMD_DRAW_INDEXED,
    FX_RHI_CMD_GENERATE_MIPS,
    FX_RHI_CMD_TIMESTAMP,
} fx_rhi_command_kind;

/* One command, 48 bytes, for fx_rhi_record.
 *   slot     the vertex, uniform or texture slot; an index buffer's format;
 *            a timestamp's mark; a scissor's 1 (rect) or 0 (none)
 *   handle   the pipeline, buffer or texture
 *   sampler  set_texture's sampler
 * A recorded begin_pass keeps a copy of *pass. */
typedef struct fx_rhi_command {
    uint32_t kind;
    uint32_t slot;
    uint64_t handle;
    uint64_t sampler;
    union {
        struct { uint32_t offset, size; } range; /* vertex: offset; uniform: offset, size (0, 0 is all) */
        struct { uint32_t count, instances, first; int32_t base_vertex; } draw;
        fx_rhi_viewport viewport;
        fx_rhi_rect scissor;
        const fx_rhi_pass_desc *pass;
        uint64_t reserved[3];
    } u;
} fx_rhi_command;

/* Start a frame's list (emptying the last); submit checks it, hands it to the
 * backend and empties it, refused or not. */
FX_RHI_API void fx_rhi_begin(fx_rhi_device *device);
FX_RHI_API void fx_rhi_record(fx_rhi_device *device, const fx_rhi_command *commands, size_t count);
FX_RHI_API fx_rhi_result fx_rhi_submit(fx_rhi_device *device);

FX_RHI_API void fx_rhi_cmd_begin_pass(fx_rhi_device *device, const fx_rhi_pass_desc *pass);
FX_RHI_API void fx_rhi_cmd_end_pass(fx_rhi_device *device);
FX_RHI_API void fx_rhi_cmd_set_pipeline(fx_rhi_device *device, fx_rhi_pipeline pipeline);
FX_RHI_API void fx_rhi_cmd_set_viewport(fx_rhi_device *device, fx_rhi_viewport viewport);
/* NULL: no scissor. */
FX_RHI_API void fx_rhi_cmd_set_scissor(fx_rhi_device *device, const fx_rhi_rect *rect);
FX_RHI_API void fx_rhi_cmd_set_vertex_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset);
FX_RHI_API void fx_rhi_cmd_set_index_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_index_format format);
/* offset = size = 0: the whole buffer. */
FX_RHI_API void fx_rhi_cmd_set_uniform_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size);
FX_RHI_API void fx_rhi_cmd_set_texture(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, fx_rhi_sampler sampler);
FX_RHI_API void fx_rhi_cmd_draw(fx_rhi_device *device, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex);
FX_RHI_API void fx_rhi_cmd_draw_indexed(fx_rhi_device *device, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t base_vertex);
FX_RHI_API void fx_rhi_cmd_generate_mips(fx_rhi_device *device, fx_rhi_texture texture);
FX_RHI_API void fx_rhi_cmd_timestamp(fx_rhi_device *device, uint32_t mark);

/* ---- Recording in place ------------------------------------------------- */

/* The list a device is recording, first in every device: the fx_rhi_cmd_*
 * calls below (all but begin_pass) write it in place and call the core only
 * to grow it. A program touches it through those calls alone. The exported
 * functions stay, for other languages and for (fx_rhi_cmd_draw)(...). */
typedef struct fx_rhi_list { fx_rhi_command *commands; size_t count, capacity; } fx_rhi_list;

/* Room for one more command: the next one after growing, or a scratch one
 * (and the submit says the list ran out of memory). */
FX_RHI_API fx_rhi_command *fx_rhi_grow_list(fx_rhi_device *device);

static FX_ALWAYS_INLINE fx_rhi_command *fx_rhi__push(fx_rhi_device *device, uint32_t kind, uint32_t slot) {
    fx_rhi_list *list = (fx_rhi_list *)(void *)device;
    fx_rhi_command *c = FX_LIKELY(list->count < list->capacity) ? &list->commands[list->count++] : fx_rhi_grow_list(device);
    c->kind = kind;
    c->slot = slot;
    return c;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_end_pass(fx_rhi_device *device) { fx_rhi__push(device, FX_RHI_CMD_END_PASS, 0); }
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_pipeline(fx_rhi_device *device, fx_rhi_pipeline pipeline) {
    fx_rhi__push(device, FX_RHI_CMD_SET_PIPELINE, 0)->handle = pipeline.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_viewport(fx_rhi_device *device, fx_rhi_viewport viewport) {
    fx_rhi__push(device, FX_RHI_CMD_SET_VIEWPORT, 0)->u.viewport = viewport;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_scissor(fx_rhi_device *device, const fx_rhi_rect *rect) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_SCISSOR, rect != NULL);
    if (rect) c->u.scissor = *rect;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_vertex_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_VERTEX_BUFFER, slot);
    c->handle = buffer.bits, c->u.range.offset = offset, c->u.range.size = 0;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_index_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_index_format format) {
    fx_rhi__push(device, FX_RHI_CMD_SET_INDEX_BUFFER, (uint32_t)format)->handle = buffer.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_uniform_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_UNIFORM_BUFFER, slot);
    c->handle = buffer.bits, c->u.range.offset = offset, c->u.range.size = size;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_texture(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, fx_rhi_sampler sampler) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_TEXTURE, slot);
    c->handle = texture.bits, c->sampler = sampler.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw(fx_rhi_device *device, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_DRAW, 0);
    c->u.draw.count = vertex_count, c->u.draw.instances = instance_count, c->u.draw.first = first_vertex, c->u.draw.base_vertex = 0;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw_indexed(fx_rhi_device *device, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t base_vertex) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_DRAW_INDEXED, 0);
    c->u.draw.count = index_count, c->u.draw.instances = instance_count, c->u.draw.first = first_index, c->u.draw.base_vertex = base_vertex;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_generate_mips(fx_rhi_device *device, fx_rhi_texture texture) {
    fx_rhi__push(device, FX_RHI_CMD_GENERATE_MIPS, 0)->handle = texture.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_timestamp(fx_rhi_device *device, uint32_t mark) { fx_rhi__push(device, FX_RHI_CMD_TIMESTAMP, mark); }

/* Variadic, so a compound literal's commas stay one argument. */
#define fx_rhi_cmd_end_pass(...) fx_rhi__cmd_end_pass(__VA_ARGS__)
#define fx_rhi_cmd_set_pipeline(...) fx_rhi__cmd_set_pipeline(__VA_ARGS__)
#define fx_rhi_cmd_set_viewport(...) fx_rhi__cmd_set_viewport(__VA_ARGS__)
#define fx_rhi_cmd_set_scissor(...) fx_rhi__cmd_set_scissor(__VA_ARGS__)
#define fx_rhi_cmd_set_vertex_buffer(...) fx_rhi__cmd_set_vertex_buffer(__VA_ARGS__)
#define fx_rhi_cmd_set_index_buffer(...) fx_rhi__cmd_set_index_buffer(__VA_ARGS__)
#define fx_rhi_cmd_set_uniform_buffer(...) fx_rhi__cmd_set_uniform_buffer(__VA_ARGS__)
#define fx_rhi_cmd_set_texture(...) fx_rhi__cmd_set_texture(__VA_ARGS__)
#define fx_rhi_cmd_draw(...) fx_rhi__cmd_draw(__VA_ARGS__)
#define fx_rhi_cmd_draw_indexed(...) fx_rhi__cmd_draw_indexed(__VA_ARGS__)
#define fx_rhi_cmd_generate_mips(...) fx_rhi__cmd_generate_mips(__VA_ARGS__)
#define fx_rhi_cmd_timestamp(...) fx_rhi__cmd_timestamp(__VA_ARGS__)

#ifdef __cplusplus
}
#endif

#endif
