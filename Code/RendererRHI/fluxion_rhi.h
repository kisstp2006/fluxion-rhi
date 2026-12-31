/* SPDX-License-Identifier: MIT OR Apache-2.0 */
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
 * Beyond drawing, where caps.features says a device has them: compute
 * pipelines and dispatches, storage buffers and textures, indirect and
 * multi-draw indirect draws, task and mesh pipelines, bindless tables, a
 * second queue for compute with fences, pipelines kept between runs, HDR
 * surfaces, a picture that sets a pass's shading rate, and ray meshes and
 * scenes for shaders to trace rays through. A resource a shader writes is in
 * STORAGE or READ, as the barriers recorded say; the core checks every use
 * against that, and the backends make the barriers.
 *
 * One thread: a device is used from the thread that opened it, but for the
 * making of pipelines, buffers and textures begun on it. */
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

#define FX_RHI_ABI_VERSION 10
#define FX_RHI_MAX_COLOR_ATTACHMENTS 8
#define FX_RHI_MAX_VERTEX_BUFFERS 32
#define FX_RHI_MAX_TEXTURE_SLOTS 16
#define FX_RHI_MAX_STORAGE_BUFFERS 8
#define FX_RHI_MAX_STORAGE_TEXTURES 4
#define FX_RHI_MAX_TIMESTAMPS 32
/* The bytes of a name in a list. */
#define FX_RHI_MAX_NAME 40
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
FX_RHI_HANDLE(bindless);
FX_RHI_HANDLE(ray_mesh);
FX_RHI_HANDLE(ray_scene);
#undef FX_RHI_HANDLE

/* A point on a queue's timeline: a submit's end. Zero is none. */
typedef struct fx_rhi_fence { uint64_t bits; } fx_rhi_fence;
/* A buffer's bytes on their way back to the CPU. */
typedef struct fx_rhi_readback { uint64_t bits; } fx_rhi_readback;
typedef struct fx_rhi_shared_fence { uint64_t bits; } fx_rhi_shared_fence;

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
    FX_RHI_R8_UINT, /* read with Load or written by shaders; never filtered, blended or drawn into */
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

/* What a buffer is bound as. A storage buffer is one shaders read and
 * write; it is never dynamic. */
typedef enum fx_rhi_buffer_kind { FX_RHI_VERTEX_BUFFER = 0, FX_RHI_INDEX_BUFFER, FX_RHI_UNIFORM_BUFFER, FX_RHI_STORAGE_BUFFER } fx_rhi_buffer_kind;

/* What else a buffer is used as: STORAGE lets a vertex or index buffer be
 * written by shaders too, INDIRECT holds the arguments (and counts) of
 * indirect draws and dispatches, RAYS holds what ray meshes and scenes are
 * built from: vertices, indices and instance records. */
enum { FX_RHI_BUFFER_STORAGE = 1, FX_RHI_BUFFER_INDIRECT = 2, FX_RHI_BUFFER_RAYS = 4 };

typedef struct fx_rhi_buffer_desc {
    fx_rhi_buffer_kind kind;
    uint32_t usage;        /* FX_RHI_BUFFER_* besides the kind */
    bool dynamic;          /* rewritten often; a uniform buffer always is */
    size_t size;
    const void *data;      /* the first data_size bytes, or NULL */
    size_t data_size;
    const char *label;
} fx_rhi_buffer_desc;

/* ---- Textures ----------------------------------------------------------- */

typedef enum fx_rhi_dimension { FX_RHI_D2 = 0, FX_RHI_CUBE, FX_RHI_D3, FX_RHI_D2_ARRAY } fx_rhi_dimension;

/* usage zero is FX_RHI_USAGE_SAMPLED. STORAGE: shaders write it, a level at a
 * time, where the format's support has FX_RHI_FORMAT_STORAGE. SHADING_RATE:
 * a pass's fx_rhi_pass_desc.shading_rate, where the device has
 * FX_RHI_FEATURE_SHADING_RATE; FX_RHI_R8_UINT, D2, one level, one sample. */
enum { FX_RHI_USAGE_SAMPLED = 1, FX_RHI_USAGE_RENDER_TARGET = 2, FX_RHI_USAGE_STORAGE = 4, FX_RHI_USAGE_SHADING_RATE = 8 };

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

/* A program's stages: vertex and fragment to draw, task (may be NULL) and
 * mesh and fragment to draw meshlets, compute alone to dispatch. */
typedef struct fx_rhi_shader_source { const char *vertex, *fragment, *compute, *task, *mesh; } fx_rhi_shader_source;
typedef struct fx_rhi_shader_words {
    const uint32_t *vertex;
    size_t vertex_count;
    const uint32_t *fragment;
    size_t fragment_count;
    const uint32_t *compute;
    size_t compute_count;
    const uint32_t *task;
    size_t task_count;
    const uint32_t *mesh;
    size_t mesh_count;
} fx_rhi_shader_words;
typedef struct fx_rhi_shader_bytes {
    const void *vertex;
    size_t vertex_size;
    const void *fragment;
    size_t fragment_size;
    const void *compute;
    size_t compute_size;
    const void *task;
    size_t task_size;
    const void *mesh;
    size_t mesh_size;
} fx_rhi_shader_bytes;

/* How Direct3D's HLSL compiler makes a stage: optimised, or as quickly as it
 * can, which takes a fraction of the time over a large one and draws the same,
 * slower. */
typedef enum fx_rhi_hlsl_optimization { FX_RHI_HLSL_FULL = 0, FX_RHI_HLSL_FAST_COMPILE } fx_rhi_hlsl_optimization;

/* The stages in every language a program has them in; each backend takes the
 * one it speaks (GLSL, GLSL ES, HLSL, SPIR-V) and says so if it is missing.
 * Direct3D 12 takes DXIL (shader model 6) before HLSL, and needs it for task
 * and mesh stages; a program's stages are all DXIL or all HLSL.
 * hlsl_optimization is this shader's own: a quick one may draw until the
 * optimised one is compiled beside it (fx_rhi_hlsl_precompile). A device opened
 * for quick compiles makes them all so. */
typedef struct fx_rhi_shader_desc {
    fx_rhi_shader_source glsl, glsl_es, hlsl;
    fx_rhi_shader_words spirv;
    fx_rhi_shader_bytes dxil;
    const char *label;
    fx_rhi_hlsl_optimization hlsl_optimization;
} fx_rhi_shader_desc;

/* The stages a shader has, in any of its languages. */
enum { FX_RHI_STAGE_VERTEX = 1, FX_RHI_STAGE_FRAGMENT = 2, FX_RHI_STAGE_COMPUTE = 4, FX_RHI_STAGE_TASK = 8, FX_RHI_STAGE_MESH = 16 };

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

/* A pipeline that draws with a shader's task and mesh stages has no vertex
 * attributes or buffers; one of compute is made from this. */
typedef struct fx_rhi_compute_pipeline_desc {
    fx_rhi_shader shader;
    const char *label;
} fx_rhi_compute_pipeline_desc;

/* ---- Bindless tables ---------------------------------------------------- */

/* Textures and samplers a shader picks by index (space 1 in HLSL: t0 and s0
 * on, set 3 bindings 1 and 0 in SPIR-V). An index is written outside any
 * frame in flight that reads it: a table is not versioned
 * (fx_rhi_point_passed says when it is). A table may be destroyed at once:
 * what was submitted reads it still. */
typedef struct fx_rhi_bindless_desc {
    uint32_t textures, samplers;
    const char *label;
} fx_rhi_bindless_desc;

/* ---- Rays --------------------------------------------------------------- */

/* Triangles a shader traces rays through, by the card's own hardware. A ray
 * mesh is built on the GPU from a vertex and an index buffer; a ray scene is
 * built from records, an instance each, of where a ray mesh stands. Both are
 * made and built where caps.features has FX_RHI_FEATURE_RAY_STRUCTURES, and
 * traced from compute and fragment shaders where it has
 * FX_RHI_FEATURE_RAY_QUERIES: a card may do the first and not the second,
 * which none does on Vulkan.
 *
 *     fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, 0, indices, 0, FX_RHI_RAY_BUILD);
 *     fx_rhi_cmd_build_ray_scene(device, scene, instances, 0, instance_count);
 *     fx_rhi_cmd_set_pipeline(device, traces);
 *     fx_rhi_cmd_set_ray_scene(device, scene);
 *     fx_rhi_cmd_dispatch(device, x, y, 1);
 *
 * A shader reads the scene set as t0 of space 2, HLSL's
 * RaytracingAccelerationStructure of shader model 6.5, through RayQuery:
 *
 *     RaytracingAccelerationStructure scene : register(t0, space2);
 *
 * The barriers between builds, and between a build and the tracing after it,
 * are the backend's own, and so is the memory a build works in. */

/* A run of a mesh's indices, three a triangle: what a hit names as its
 * geometry index, with the triangle's number in the run. first_vertex is
 * added to every index. A solid run stops a ray; one cut out (leaves, a
 * fence) asks the shader about each triangle met, which decides. */
typedef struct fx_rhi_ray_range {
    uint32_t first_index, index_count, first_vertex;
    bool cut_out;
} fx_rhi_ray_range;

/* REFITTABLE: it can be refitted when its vertices moved. FAST_BUILD: built
 * faster and traced slower than without. COMPACTABLE: once the GPU has said
 * how little memory it needs, it can be moved into that much. A scene's
 * flags are FAST_BUILD or none. */
enum { FX_RHI_RAY_REFITTABLE = 1, FX_RHI_RAY_FAST_BUILD = 2, FX_RHI_RAY_COMPACTABLE = 4 };

/* A mesh's shape, which every build of it has; its buffers are the build's. */
typedef struct fx_rhi_ray_mesh_desc {
    const fx_rhi_ray_range *ranges;
    uint32_t range_count;
    uint32_t vertex_stride; /* bytes from one position, three floats, to the next; zero is 12 */
    uint32_t vertex_count;  /* no index, its range's first_vertex added, reaches past it */
    fx_rhi_index_format index_format;
    uint32_t flags;         /* FX_RHI_RAY_* */
    const char *label;
} fx_rhi_ray_mesh_desc;     /* 40 bytes */

typedef struct fx_rhi_ray_scene_desc {
    uint32_t capacity;      /* the most instances a build puts in it */
    uint32_t flags;
    const char *label;
} fx_rhi_ray_scene_desc;    /* 16 bytes */

enum {
    FX_RHI_MAX_RAY_INSTANCES = 1 << 24, /* in a scene */
    FX_RHI_MAX_RAY_TRIANGLES = 1 << 29, /* in a mesh */
};

/* What an instance changes of its mesh: BOTH_SIDES shows a ray that culls a
 * side both, FRONT_CCW makes the counter-clockwise side the front, SOLID and
 * CUT_OUT make every range so. */
enum { FX_RHI_RAY_BOTH_SIDES = 1, FX_RHI_RAY_FRONT_CCW = 2, FX_RHI_RAY_SOLID = 4, FX_RHI_RAY_CUT_OUT = 8 };

/* One instance in the buffer a scene is built from, 64 bytes, as Direct3D 12
 * and Vulkan both have it, so a shader may write it. A ray meets the front
 * of a triangle a, b, c when cross(b - a, c - a) points against it, in the
 * mesh's own space: a transform that mirrors does not turn it over. */
typedef struct fx_rhi_ray_instance {
    float transform[3][4];      /* mesh to scene: three rows, a row's last its place */
    uint32_t number : 24;       /* the caller's own, read at a hit (InstanceID) */
    uint32_t mask : 8;          /* met by a ray whose mask shares a bit; zero is never met */
    uint32_t table_offset : 24; /* for shader tables, which nothing here has: zero */
    uint32_t flags : 8;         /* FX_RHI_RAY_BOTH_SIDES and the three after it */
    uint64_t mesh;              /* fx_rhi_ray_info's address; zero is no mesh, never met */
} fx_rhi_ray_instance;

/* A ray mesh or scene as it is now. */
typedef struct fx_rhi_ray_info {
    uint64_t address;         /* on the GPU: what an instance's mesh is */
    uint64_t bytes;           /* of the card's memory */
    uint64_t compacted_bytes; /* what a compactable mesh would take: zero until the GPU has said, bytes once compacted */
} fx_rhi_ray_info;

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

/* How many pixels, width by height, one run of the fragment shader colours:
 * a texel of a shading rate picture, for the tile of limits.shading_rate_tile
 * pixels a side it lies over. Two bits of the height's power of two, then two
 * of the width's, which is what the APIs read too, so nothing is converted
 * and a shader may write it. limits.shading_rates has the rates there are; a
 * texel of any other value shades as the driver likes. */
typedef enum fx_rhi_shading_rate {
    FX_RHI_SHADE_1X1 = 0,
    FX_RHI_SHADE_1X2 = 1,
    FX_RHI_SHADE_2X1 = 4,
    FX_RHI_SHADE_2X2 = 5,
    FX_RHI_SHADE_2X4 = 6,
    FX_RHI_SHADE_4X2 = 9,
    FX_RHI_SHADE_4X4 = 10,
} fx_rhi_shading_rate;

typedef struct fx_rhi_pass_desc {
    uint32_t color_count;
    fx_rhi_color_attachment colors[FX_RHI_MAX_COLOR_ATTACHMENTS];
    fx_rhi_depth_attachment depth;
    /* None: every pixel is shaded. Otherwise an FX_RHI_USAGE_SHADING_RATE
     * texture, in READ, with a texel for every tile of the target; it alone
     * sets the rate of the pass's draws, and only of this pass's. Depth and
     * coverage stay a pixel's (a sample's) own; a multisampled target may be
     * shaded finer than the picture says, and its depth differ in the last
     * bits from that of a pass with none. A discard throws away all the pixels
     * its run of the shader colours, and a depth the shader writes is either
     * all of theirs or turns the coarse rates off, as the card has it. */
    fx_rhi_texture shading_rate;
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

/* What a surface's colours mean: SRGB is the usual 8 bits a channel; SCRGB
 * linear half floats, 1 at 80 nits; HDR10 Rec. 2020 with the PQ curve in 10
 * bits. fx_rhi_surface_format says the format a pipeline draws into it with. */
typedef enum fx_rhi_color_space { FX_RHI_COLOR_SPACE_SRGB = 0, FX_RHI_COLOR_SPACE_SCRGB, FX_RHI_COLOR_SPACE_HDR10 } fx_rhi_color_space;

typedef struct fx_rhi_surface_desc {
    uintptr_t native_window;   /* HWND, ANativeWindow*, X11 Window... */
    uintptr_t native_instance; /* HINSTANCE, Display*... */
    uint64_t vulkan_surface;   /* made already, from fx_rhi_vulkan_instance's instance */
    const fx_rhi_window_hooks *window;
    uint32_t width, height;
    fx_rhi_present_mode present_mode;
    fx_rhi_color_space color_space;
} fx_rhi_surface_desc;

/* ---- Opening a device --------------------------------------------------- */

/* Which GPU, where there are two: the faster one, or the one that saves power. */
typedef enum fx_rhi_adapter { FX_RHI_ADAPTER_HIGH_PERFORMANCE = 0, FX_RHI_ADAPTER_LOW_POWER } fx_rhi_adapter;

/* Where compiled shaders are kept between runs, keyed by a hash of the source
 * and the compiler's options; and, where FX_RHI_FEATURE_PIPELINE_CACHE says
 * so, the driver's compiled pipelines, under a key of the GPU and driver. */
typedef struct fx_rhi_shader_cache {
    void *context;
    /* The bytes under key, which stay as they are until release, whatever is
     * stored under the key meanwhile: a device may read them all its life.
     * false: none. */
    bool (*load)(void *context, const uint8_t key[32], const void **bytes, size_t *size);
    void (*release)(void *context, const void *bytes); /* may be NULL */
    void (*store)(void *context, const uint8_t key[32], const void *bytes, size_t size);
    /* The source a key was compiled from, for a tool that rebuilds the cache. May be NULL. */
    void (*keep_source)(void *context, const uint8_t key[32], const char *target, const char *source, size_t size);
} fx_rhi_shader_cache;

/* How an XR runtime makes a Vulkan device (XR_KHR_vulkan_enable2): the instance
 * and the device come from the hooks, given the create infos the device would
 * have used itself, and the physical device is the one the hooks name. Each
 * returns a VkResult; anything but VK_SUCCESS fails the open with NO_DEVICE,
 * and so does VK_SUCCESS with the instance or the device left 0 (a physical
 * device the device cannot draw on does too, and the instance the hook made is
 * destroyed). get_instance_proc_addr is the device's own
 * vkGetInstanceProcAddr. A NULL hook is the device's own doing. Called only
 * while the device opens; looked at by Vulkan alone. */
typedef struct fx_rhi_vulkan_hooks {
    void *context;
    int32_t (*create_instance)(void *context, const void *get_instance_proc_addr, const void *instance_create_info, uintptr_t *instance);
    int32_t (*physical_device)(void *context, uintptr_t instance, uintptr_t *physical_device);
    int32_t (*create_device)(void *context, const void *get_instance_proc_addr, uintptr_t physical_device, const void *device_create_info,
                             uintptr_t *device);
} fx_rhi_vulkan_hooks;

/* Told what a program cannot see while a call of the device's does not come
 * back, in a sentence for its log: that the card has got nothing done for ten
 * seconds, with what it was at where that is known, and after a minute that
 * the device was given up, from when on it is lost: submits, presents,
 * flushes and waits say DEVICE_LOST, and so does whatever else fails on it.
 * Something done is a named part, a pass or a submit begun or ended on
 * Direct3D 12, and all that was handed over at once on Vulkan: work that takes
 * the card longer than that minute is split. Called on the thread that
 * waits, from inside the call: the device is not to be used from there. The
 * sentence is the program's until it returns. Direct3D 12 and Vulkan; of a
 * read back on Direct3D 11 the first alone, as it does not say how far the
 * card is. */
typedef struct fx_rhi_teller {
    void *context;
    void (*tell)(void *context, const char *sentence);
} fx_rhi_teller;

typedef struct fx_rhi_device_desc {
    fx_rhi_backend backend;
    const fx_rhi_gl_hooks *gl;
    bool debug;    /* the API's validation layer, where there is one */
    bool software; /* WARP on Direct3D */
    const fx_rhi_shader_cache *shader_cache;
    fx_rhi_hlsl_optimization hlsl_optimization;
    fx_rhi_adapter adapter;
    /* The card by its LUID (LowPart in the low 32 bits), as an XR runtime names
     * it; it wins over adapter. Zero: by adapter. Refused with software
     * (INVALID_ARGUMENT); UNSUPPORTED on a backend with no cards; NO_DEVICE
     * where no card has it. */
    uint64_t adapter_luid;
    /* Vulkan's instance and device made by the caller, on the card it names; with
     * it, the device picks no card itself, so adapter and adapter_luid choose
     * nothing and software means nothing, though adapter_luid with software is
     * still refused as above. May be NULL. */
    const fx_rhi_vulkan_hooks *vulkan;
    const fx_rhi_teller *teller; /* copied; may be NULL */
    /* Only shaders and pipelines are made on it, as to have the driver compile
     * them beside the device that draws, and nothing else is asked of it. On
     * Direct3D 12 it opens in a moment, without queues and memory; elsewhere
     * it is a device like any other. */
    bool compiles_only;
} fx_rhi_device_desc;

/* ---- What a device can do ----------------------------------------------- */

enum {
    FX_RHI_FORMAT_SAMPLED = 1,
    FX_RHI_FORMAT_FILTERABLE = 2,
    FX_RHI_FORMAT_RENDER_TARGET = 4,
    FX_RHI_FORMAT_BLENDABLE = 8,
    FX_RHI_FORMAT_GENERATE_MIPS = 16,
    FX_RHI_FORMAT_STORAGE = 32,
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
    uint32_t storage_offset_alignment;
    uint32_t max_storage_buffers, max_storage_textures; /* slots, in compute and, with GRAPHICS_STORAGE, drawing */
    uint32_t max_dispatch;                              /* workgroups along each axis of a dispatch or mesh draw */
    uint32_t max_bindless_textures, max_bindless_samplers;
    uint32_t shading_rate_tile; /* the side, in pixels, of what one texel of a shading rate picture covers; 0 without SHADING_RATE */
    uint32_t shading_rates;     /* bit 1 << fx_rhi_shading_rate for each rate the device has */
} fx_rhi_limits;

enum {
    FX_RHI_FEATURE_SAMPLER_BORDER = 1,
    FX_RHI_FEATURE_SAMPLER_LOD_BIAS = 2,
    FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS = 4,
    FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT = 8,
    FX_RHI_FEATURE_TIMESTAMPS = 16,
    /* Compute pipelines, dispatches (indirect too), barriers, storage buffers
     * with 32-bit atomics and storage textures in compute shaders. */
    FX_RHI_FEATURE_COMPUTE = 32,
    /* Storage buffers and textures in vertex, fragment, task and mesh shaders. */
    FX_RHI_FEATURE_GRAPHICS_STORAGE = 64,
    /* Draws whose arguments are in a buffer, many in one command. */
    FX_RHI_FEATURE_INDIRECT = 128,
    /* ...and how many of them, in a buffer too. */
    FX_RHI_FEATURE_INDIRECT_COUNT = 256,
    FX_RHI_FEATURE_MESH_SHADERS = 512,
    FX_RHI_FEATURE_BINDLESS = 1024,
    /* FX_RHI_QUEUE_COMPUTE, which dispatches beside drawing, and fences. */
    FX_RHI_FEATURE_ASYNC_COMPUTE = 2048,
    /* Compiled pipelines kept in the device's shader cache between runs. */
    FX_RHI_FEATURE_PIPELINE_CACHE = 4096,
    /* Surfaces in SCRGB or HDR10, where the display takes them. */
    FX_RHI_FEATURE_HDR = 8192,
    /* fx_rhi_cmd_upscale: Direct3D 12 and Vulkan on Windows, with AMD's
     * library beside this one. */
    FX_RHI_FEATURE_UPSCALE = 16384,
    /* Ray meshes and scenes built, refitted and compacted, on Direct3D 12
     * and Vulkan... */
    FX_RHI_FEATURE_RAY_STRUCTURES = 32768,
    /* ...and traced from compute and fragment shaders, on Direct3D 12. */
    FX_RHI_FEATURE_RAY_QUERIES = 65536,
    /* fx_rhi_pass_desc.shading_rate: Direct3D 12 with variable shading rate
     * tier 2. */
    FX_RHI_FEATURE_SHADING_RATE = 131072,
    /* Pictures and fences another program shares are opened
     * (fx_rhi_open_shared_texture, fx_rhi_open_shared_fence), and made
     * (fx_rhi_create_shared_texture, fx_rhi_create_shared_fence). */
    FX_RHI_FEATURE_OPENS_SHARED = 262144,
    FX_RHI_FEATURE_MAKES_SHARED = 524288,
};

typedef struct fx_rhi_caps {
    fx_rhi_limits limits;
    uint32_t features;
    fx_rhi_format_support formats[FX_RHI_FORMAT_COUNT];
} fx_rhi_caps;

typedef struct fx_rhi_memory { uint64_t total_kib, available_kib, evictions, evicted_kib; } fx_rhi_memory;

/* When the GPU reached each mark of a finished frame, in nanoseconds from the
 * first; bit n of kept says mark n was reached. The card answers a few frames
 * late: frames_since is how many with marks came after this one until it was
 * asked for, which says whose marks they are. */
typedef struct fx_rhi_timings {
    uint64_t marks[FX_RHI_MAX_TIMESTAMPS];
    uint32_t kept;
    uint32_t frames_since;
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
/* An HLSL stage compiled into cache ahead of the device that makes it: as
 * Direct3D 11 and 12 compile source for target ("vs_5_0", "ps_5_0", "cs_5_0",
 * as keep_source names it) with optimization, and kept under the key they
 * look it up by, so the device finds it there; one there already is left. It
 * needs no device and may be called from several threads at once, which
 * d3dcompiler serves in parallel, so a start with no cache compiles what it
 * will draw on every core rather than a stage at a time on the device's
 * thread; the cache's hooks are then called from those threads too.
 * UNSUPPORTED where there is no HLSL compiler (off Windows, or without
 * d3dcompiler_47); SHADER_FAILED for a stage that does not compile, which the
 * device says again, with the compiler's words, when it makes the shader. */
FX_RHI_API fx_rhi_result fx_rhi_hlsl_precompile(const fx_rhi_shader_cache *cache, fx_rhi_hlsl_optimization optimization, const char *target,
                                                const char *source);

FX_RHI_API fx_rhi_result fx_rhi_device_open(const fx_rhi_device_desc *desc, fx_rhi_device **out);
/* On a backend the caller brings; desc->backend is not looked at. */
FX_RHI_API fx_rhi_result fx_rhi_device_open_with(const fx_rhi_device_desc *desc, const fx_rhi_opener *opener, fx_rhi_device **out);
/* Destroys everything still alive on it, then the device. */
FX_RHI_API void fx_rhi_device_close(fx_rhi_device *device);

FX_RHI_API fx_rhi_backend fx_rhi_device_backend(const fx_rhi_device *device);
FX_RHI_API fx_rhi_info fx_rhi_device_info(const fx_rhi_device *device);
FX_RHI_API fx_rhi_clip fx_rhi_device_clip(const fx_rhi_device *device);
FX_RHI_API const fx_rhi_caps *fx_rhi_device_caps(const fx_rhi_device *device);
/* How full the card is, where the driver says; false where it does not. What is available is
 * what this program may still take: Direct3D and Vulkan leave the other programs theirs. */
FX_RHI_API bool fx_rhi_device_memory(fx_rhi_device *device, fx_rhi_memory *out);
/* The marks of the newest finished frame, never waiting; false if none. */
FX_RHI_API bool fx_rhi_device_timings(fx_rhi_device *device, fx_rhi_timings *out);
/* Why the card stopped, once it has, where the backend can tell; else the last
 * shader log or refusal, "" when nothing went wrong. */
FX_RHI_API const char *fx_rhi_device_diagnostics(const fx_rhi_device *device);
/* Every stage a shader has, in any of its languages (FX_RHI_STAGE_*). */
FX_RHI_API uint32_t fx_rhi_shader_stages(const fx_rhi_shader_desc *desc);
/* A Vulkan device's VkInstance and vkGetInstanceProcAddr, for making a
 * VkSurfaceKHR from them; false on every other backend. */
FX_RHI_API bool fx_rhi_vulkan_instance(fx_rhi_device *device, uintptr_t *instance, const void **get_instance_proc_addr);

/* What a device is made of, for a library that shares it (an XR runtime):
 * borrowed, never released by the caller, and good until the device closes. */
typedef struct fx_rhi_native_device {
    uintptr_t device;          /* ID3D11Device*, ID3D12Device*, VkDevice */
    uintptr_t queue;           /* ID3D12CommandQueue*, VkQueue: the one the device draws on; 0 on D3D11 */
    uintptr_t instance;        /* VkInstance; 0 on Direct3D */
    uintptr_t physical_device; /* VkPhysicalDevice; 0 on Direct3D */
    uint32_t queue_family, queue_index; /* Vulkan's drawing queue */
    uint64_t adapter_luid;     /* zero where the API has none (a Vulkan device without a valid deviceLUID) */
} fx_rhi_native_device;        /* 48 bytes */

/* The device's own handles; false on NONE, GL, GLES and WebGL, which have none. */
FX_RHI_API bool fx_rhi_device_native(fx_rhi_device *device, fx_rhi_native_device *out);
/* What the API calls a format: a DXGI_FORMAT (the typed one, never TYPELESS) or
 * a VkFormat; 0 where the backend has no names, or none for this format. */
FX_RHI_API int64_t fx_rhi_native_format(const fx_rhi_device *device, fx_rhi_format format);

/* ---- Resources ---------------------------------------------------------- */

FX_RHI_API fx_rhi_result fx_rhi_create_buffer(fx_rhi_device *device, const fx_rhi_buffer_desc *desc, fx_rhi_buffer *out);
FX_RHI_API void fx_rhi_destroy_buffer(fx_rhi_device *device, fx_rhi_buffer buffer);
FX_RHI_API fx_rhi_result fx_rhi_update_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, const void *bytes, size_t size);
/* What the GPU left in a buffer, once everything submitted is done. */
FX_RHI_API fx_rhi_result fx_rhi_read_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, void *out, size_t size);
/* The same bytes without waiting for them: copied behind everything
 * submitted so far, to take once the GPU is past it. Taking never waits:
 * false until the copy is made, then true with the bytes in out (size of
 * them) and the readback gone; on a lost device it stays false. One not
 * wanted any more is dropped. A device that cannot copy behind its work reads
 * them at once, as read_buffer does. */
FX_RHI_API fx_rhi_result fx_rhi_read_buffer_later(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, size_t size, fx_rhi_readback *out);
FX_RHI_API bool fx_rhi_take_readback(fx_rhi_device *device, fx_rhi_readback readback, void *out);
FX_RHI_API void fx_rhi_drop_readback(fx_rhi_device *device, fx_rhi_readback readback);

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
/* The texture's own image: an ID3D11Texture2D* or ID3D11Texture3D*, an ID3D12Resource*, or a VkImage,
 * borrowed and good until the texture is destroyed; 0 for a handle that is not alive, and on every other backend. */
FX_RHI_API uintptr_t fx_rhi_texture_native(fx_rhi_device *device, fx_rhi_texture texture);

/* What an image made outside the device is in between the device's submits:
 * the state it arrives in, and the state every submit that touched it leaves
 * it in, whatever barriers moved it to on the way. One handed back as
 * RENDER_TARGET or DEPTH_WRITE is drawn into, copied into and copied from,
 * never sampled; one handed back SAMPLED is sampled as the device's own. A
 * texture the device made rests in one of them too, so its image can be
 * wrapped as well: SAMPLED with FX_RHI_USAGE_SAMPLED, RENDER_TARGET when
 * multisampled, and DEPTH_WRITE a depth texture without
 * FX_RHI_USAGE_SAMPLED. */
typedef enum fx_rhi_outside_state {
    FX_RHI_OUTSIDE_RENDER_TARGET = 0, /* D3D12 RENDER_TARGET; Vulkan COLOR_ATTACHMENT_OPTIMAL */
    FX_RHI_OUTSIDE_DEPTH_WRITE,       /* D3D12 DEPTH_WRITE; Vulkan DEPTH_STENCIL_ATTACHMENT_OPTIMAL */
    FX_RHI_OUTSIDE_SAMPLED,           /* D3D12 PIXEL|NON_PIXEL_SHADER_RESOURCE; Vulkan SHADER_READ_ONLY_OPTIMAL */
} fx_rhi_outside_state;

typedef struct fx_rhi_outside_texture_desc {
    uintptr_t image;             /* ID3D11Texture2D*, ID3D12Resource*, VkImage, made on this device */
    fx_rhi_texture_desc texture; /* D2 or D2_ARRAY, one level, no data; usage no more than the image was made with, 0 for the state's */
    fx_rhi_outside_state state;
} fx_rhi_outside_texture_desc;   /* 96 bytes */

/* A texture over an image made outside the device, such as an XR runtime's
 * swapchain image: drawn into, copied and written as the device's own, with
 * views for the description's format and usage, and sampled only when it is
 * handed back SAMPLED: fx_rhi_cmd_set_texture (refusing its list) and
 * fx_rhi_bindless_texture refuse one handed back as RENDER_TARGET or
 * DEPTH_WRITE with INVALID_ARGUMENT. A usage of zero is the one its state
 * implies: FX_RHI_USAGE_SAMPLED for SAMPLED, FX_RHI_USAGE_RENDER_TARGET for
 * RENDER_TARGET and DEPTH_WRITE. Shader views are made only for a usage with
 * FX_RHI_USAGE_SAMPLED, so an image made without shader access is wrapped
 * without it. The image is never the texture's: destroying the texture, or
 * closing the device, leaves it, and on Direct3D drops only the reference the
 * texture took. Destroying the texture waits for the GPU where the backend
 * needs it to, after handing the queue what is recorded, so the image's owner
 * may destroy it as soon as fx_rhi_destroy_texture returns. It is in the state
 * the description says between submits: a barrier moves it for the rest of
 * its submit, and every submit ends by handing it back. Since every submit
 * hands it back, each list finds it in FX_RHI_ACCESS_READ. Refused with
 * INVALID_ARGUMENT for no image, no such state, data, more than one level, a
 * dimension other than D2 and D2_ARRAY, DEPTH_WRITE for a colour format or
 * RENDER_TARGET for a depth one, and on Direct3D an image whose width, height,
 * layers or samples are not the description's or that has more than one
 * level; as fx_rhi_create_texture refuses the description, under
 * wrap_texture's name; UNSUPPORTED on NONE, GL, GLES and WebGL, which have no
 * images. */
FX_RHI_API fx_rhi_result fx_rhi_wrap_texture(fx_rhi_device *device, const fx_rhi_outside_texture_desc *desc, fx_rhi_texture *out);

/* A picture that two programs on one card share, on Windows: one draws into
 * it, the other shows it, and nothing is copied. It is made on Direct3D 12
 * and opened on Direct3D 11, 12 and Vulkan, by a device on the same card
 * (fx_rhi_device_desc.adapter_luid). handle is a Windows handle without a
 * name, good in the program that made it: it is given to another by
 * DuplicateHandle, and each program closes its own, which it may do as soon as
 * the picture is opened; the picture lives until both have destroyed it.
 *
 * It is D2, one level, one sample, in a colour format that is not compressed,
 * without data and drawn into, sampled or both (usage zero is both). Both
 * programs say the same width, height and format. Beyond that it is a texture
 * as any other, back at rest after every submit as an outside one is. Nothing
 * keeps the two programs off it at once: that is what a shared fence is for.
 * Opening it may lose what it held, so it is opened before it is drawn into.
 *
 * Refused as fx_rhi_create_texture refuses the description, under the call's
 * own name, and with INVALID_ARGUMENT for one that is not such a picture, for
 * no handle, and for a picture of another shape (which Vulkan cannot tell);
 * UNSUPPORTED without FX_RHI_FEATURE_MAKES_SHARED or
 * FX_RHI_FEATURE_OPENS_SHARED; FAILED where the driver does not take the
 * handle, as when it is of another card. */
FX_RHI_API fx_rhi_result fx_rhi_create_shared_texture(fx_rhi_device *device, const fx_rhi_texture_desc *desc, fx_rhi_texture *out, uintptr_t *handle);
FX_RHI_API fx_rhi_result fx_rhi_open_shared_texture(fx_rhi_device *device, uintptr_t handle, const fx_rhi_texture_desc *desc, fx_rhi_texture *out);

/* A number that grows, which two programs see: one signals a value behind the
 * work it has submitted, the other asks how far that is. It starts at zero.
 * With handle NULL it is one device's alone and has no handle.
 *
 * Signalling hands everything submitted so far to the queue; the value is
 * there once the card has done it. A value is larger than the last this
 * device signalled (INVALID_ARGUMENT); DEVICE_LOST where this device has
 * stopped. Asking never waits, so a program that hangs holds up nobody. It
 * answers UINT64_MAX once either program's device has stopped, whose work is
 * then not done, whatever it said, and zero for a fence that is none.
 * Destroying one waits for the last value this device signalled. */
FX_RHI_API fx_rhi_result fx_rhi_create_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence *out, uintptr_t *handle);
FX_RHI_API fx_rhi_result fx_rhi_open_shared_fence(fx_rhi_device *device, uintptr_t handle, fx_rhi_shared_fence *out);
FX_RHI_API void fx_rhi_destroy_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence fence);
FX_RHI_API fx_rhi_result fx_rhi_signal_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence fence, uint64_t value);
FX_RHI_API uint64_t fx_rhi_shared_fence_value(fx_rhi_device *device, fx_rhi_shared_fence fence);

FX_RHI_API fx_rhi_result fx_rhi_create_sampler(fx_rhi_device *device, const fx_rhi_sampler_desc *desc, fx_rhi_sampler *out);
FX_RHI_API void fx_rhi_destroy_sampler(fx_rhi_device *device, fx_rhi_sampler sampler);
/* Compiles and links; on failure the driver's log is the diagnostics. */
FX_RHI_API fx_rhi_result fx_rhi_create_shader(fx_rhi_device *device, const fx_rhi_shader_desc *desc, fx_rhi_shader *out);
FX_RHI_API void fx_rhi_destroy_shader(fx_rhi_device *device, fx_rhi_shader shader);
FX_RHI_API fx_rhi_result fx_rhi_create_pipeline(fx_rhi_device *device, const fx_rhi_pipeline_desc *desc, fx_rhi_pipeline *out);
FX_RHI_API fx_rhi_result fx_rhi_create_compute_pipeline(fx_rhi_device *device, const fx_rhi_compute_pipeline_desc *desc, fx_rhi_pipeline *out);
FX_RHI_API void fx_rhi_destroy_pipeline(fx_rhi_device *device, fx_rhi_pipeline pipeline);

/* A pipeline made beside the frames, where a driver takes tens of
 * milliseconds for a large shader's, or several at once.
 * fx_rhi_begin_pipeline and fx_rhi_begin_compute_pipeline refuse what their
 * create calls do, and copy what they need of the description;
 * fx_rhi_make_pipeline then does the slow part, on any one thread, while the
 * device is used on its own; fx_rhi_finish_pipeline, back on the device's
 * thread and once that has returned, gives the pipeline or why there is none,
 * and frees the work. Every work begun is finished, and before its shader is
 * destroyed or the device closed. Direct3D 12 and Vulkan make it where they
 * are asked to; the others already as it is begun. */
typedef struct fx_rhi_pipeline_work fx_rhi_pipeline_work;
FX_RHI_API fx_rhi_result fx_rhi_begin_pipeline(fx_rhi_device *device, const fx_rhi_pipeline_desc *desc, fx_rhi_pipeline_work **out);
FX_RHI_API fx_rhi_result fx_rhi_begin_compute_pipeline(fx_rhi_device *device, const fx_rhi_compute_pipeline_desc *desc, fx_rhi_pipeline_work **out);
FX_RHI_API void fx_rhi_make_pipeline(fx_rhi_pipeline_work *work);
FX_RHI_API fx_rhi_result fx_rhi_finish_pipeline(fx_rhi_device *device, fx_rhi_pipeline_work *work, fx_rhi_pipeline *out);

/* A buffer or a texture made beside the frames, where a driver takes tens of
 * milliseconds for the memory of a large one. fx_rhi_begin_buffer and
 * fx_rhi_begin_texture refuse what their create calls do, and any data: what
 * is made is written once it is finished. fx_rhi_make_store then does the
 * slow part, on any one thread, while the device is used on its own;
 * fx_rhi_finish_buffer or fx_rhi_finish_texture, whichever was begun, back on
 * the device's thread and once that has returned, gives it or why there is
 * none, and frees the work. Every work begun is finished, and before the
 * device is closed. Direct3D 11, 12 and Vulkan make it where they are asked
 * to; OpenGL and WebGL, whose context is one thread's, and the backend that
 * draws nothing when it is finished. */
typedef struct fx_rhi_store_work fx_rhi_store_work;
FX_RHI_API fx_rhi_result fx_rhi_begin_buffer(fx_rhi_device *device, const fx_rhi_buffer_desc *desc, fx_rhi_store_work **out);
FX_RHI_API fx_rhi_result fx_rhi_begin_texture(fx_rhi_device *device, const fx_rhi_texture_desc *desc, fx_rhi_store_work **out);
FX_RHI_API void fx_rhi_make_store(fx_rhi_store_work *work);
FX_RHI_API fx_rhi_result fx_rhi_finish_buffer(fx_rhi_device *device, fx_rhi_store_work *work, fx_rhi_buffer *out);
FX_RHI_API fx_rhi_result fx_rhi_finish_texture(fx_rhi_device *device, fx_rhi_store_work *work, fx_rhi_texture *out);

FX_RHI_API fx_rhi_result fx_rhi_create_bindless(fx_rhi_device *device, const fx_rhi_bindless_desc *desc, fx_rhi_bindless *out);
FX_RHI_API void fx_rhi_destroy_bindless(fx_rhi_device *device, fx_rhi_bindless table);
/* Put a sampled texture (or none) at an index; a texture destroyed later
 * must not be read through it. Refused with INVALID_ARGUMENT for a texture
 * not made with FX_RHI_USAGE_SAMPLED and an outside texture handed back as
 * RENDER_TARGET or DEPTH_WRITE, which is never sampled. */
FX_RHI_API fx_rhi_result fx_rhi_bindless_texture(fx_rhi_device *device, fx_rhi_bindless table, uint32_t index, fx_rhi_texture texture);
FX_RHI_API fx_rhi_result fx_rhi_bindless_sampler(fx_rhi_device *device, fx_rhi_bindless table, uint32_t index, fx_rhi_sampler sampler);

/* A ray mesh or scene of its shape's full size, holding nothing until a list
 * builds it; its address is good at once. A mesh destroyed must be in no
 * scene traced after. */
FX_RHI_API fx_rhi_result fx_rhi_create_ray_mesh(fx_rhi_device *device, const fx_rhi_ray_mesh_desc *desc, fx_rhi_ray_mesh *out);
FX_RHI_API void fx_rhi_destroy_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh);
FX_RHI_API fx_rhi_result fx_rhi_create_ray_scene(fx_rhi_device *device, const fx_rhi_ray_scene_desc *desc, fx_rhi_ray_scene *out);
FX_RHI_API void fx_rhi_destroy_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene);
/* Where a mesh or scene is and its size, never waiting. */
FX_RHI_API fx_rhi_result fx_rhi_ray_mesh_info_of(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_ray_info *out);
FX_RHI_API fx_rhi_result fx_rhi_ray_scene_info_of(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_ray_info *out);

FX_RHI_API fx_rhi_result fx_rhi_create_surface(fx_rhi_device *device, const fx_rhi_surface_desc *desc, fx_rhi_surface *out);
FX_RHI_API void fx_rhi_destroy_surface(fx_rhi_device *device, fx_rhi_surface surface);
/* The window changed size; nothing may be drawing. Zero (minimised) is ignored. */
FX_RHI_API fx_rhi_result fx_rhi_resize_surface(fx_rhi_device *device, fx_rhi_surface surface, uint32_t width, uint32_t height);
FX_RHI_API fx_rhi_result fx_rhi_surface_size(fx_rhi_device *device, fx_rhi_surface surface, uint32_t *width, uint32_t *height);
FX_RHI_API fx_rhi_result fx_rhi_set_present_mode(fx_rhi_device *device, fx_rhi_surface surface, fx_rhi_present_mode mode);
FX_RHI_API fx_rhi_result fx_rhi_present(fx_rhi_device *device, fx_rhi_surface surface);
/* A bit (1 << fx_rhi_color_space) per colour space the surface's display
 * takes now; SRGB always. 0 for a surface not alive. */
FX_RHI_API uint32_t fx_rhi_surface_color_spaces(fx_rhi_device *device, fx_rhi_surface surface);
/* Remakes the surface's buffers in that colour space; nothing may be drawing.
 * FX_RHI_UNSUPPORTED where the display turns it down after all, the surface
 * back in SRGB. */
FX_RHI_API fx_rhi_result fx_rhi_set_color_space(fx_rhi_device *device, fx_rhi_surface surface, fx_rhi_color_space space);
/* The format a pass draws into the surface in, for its pipelines. */
FX_RHI_API fx_rhi_format fx_rhi_surface_format(fx_rhi_device *device, fx_rhi_surface surface);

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
    FX_RHI_CMD_SET_STORAGE_BUFFER,
    FX_RHI_CMD_SET_STORAGE_TEXTURE,
    FX_RHI_CMD_SET_BINDLESS,
    FX_RHI_CMD_DISPATCH,
    FX_RHI_CMD_DISPATCH_INDIRECT,
    FX_RHI_CMD_DRAW_INDIRECT,
    FX_RHI_CMD_DRAW_INDEXED_INDIRECT,
    FX_RHI_CMD_DRAW_MESH,
    FX_RHI_CMD_DRAW_MESH_INDIRECT,
    FX_RHI_CMD_BARRIER,
    FX_RHI_CMD_UPSCALE,
    FX_RHI_CMD_BUILD_RAY_MESH,
    FX_RHI_CMD_COMPACT_RAY_MESH,
    FX_RHI_CMD_BUILD_RAY_SCENE,
    FX_RHI_CMD_SET_RAY_SCENE,
    FX_RHI_CMD_NAME,
} fx_rhi_command_kind;

/* What a resource shaders write is open to: READ by draws, dispatches,
 * copies and indirect arguments, or STORAGE, bound for shaders to write. A
 * barrier moves it from one to the other, or from STORAGE to STORAGE so the
 * writes before are seen after. Every such resource starts in READ. */
typedef enum fx_rhi_access { FX_RHI_ACCESS_READ = 0, FX_RHI_ACCESS_STORAGE } fx_rhi_access;

/* What a barrier's handle is: a buffer, a texture, or nothing (slot ALL: the
 * storage writes so far, before the reads and writes after). */
enum { FX_RHI_BARRIER_BUFFER = 0, FX_RHI_BARRIER_TEXTURE, FX_RHI_BARRIER_ALL };

/* How a ray mesh is built: from nothing, or refitted, which moves the
 * triangles it was built with to where their vertices are now. */
typedef enum fx_rhi_ray_build { FX_RHI_RAY_BUILD = 0, FX_RHI_RAY_REFIT } fx_rhi_ray_build;

/* Where a submit goes: the queue that draws, or one that dispatches beside it. */
typedef enum fx_rhi_queue { FX_RHI_QUEUE_GRAPHICS = 0, FX_RHI_QUEUE_COMPUTE } fx_rhi_queue;

/* The arguments an indirect command reads from its buffer, each four bytes. */
typedef struct fx_rhi_draw_arguments { uint32_t vertex_count, instance_count, first_vertex, first_instance; } fx_rhi_draw_arguments;
typedef struct fx_rhi_draw_indexed_arguments {
    uint32_t index_count, instance_count, first_index;
    int32_t base_vertex;
    uint32_t first_instance;
} fx_rhi_draw_indexed_arguments;
typedef struct fx_rhi_dispatch_arguments { uint32_t x, y, z; } fx_rhi_dispatch_arguments;

/* One command, 48 bytes, for fx_rhi_record.
 *   slot     the vertex, uniform, texture or storage slot; an index buffer's
 *            format; a timestamp's mark; a scissor's 1 (rect) or 0 (none);
 *            a barrier's FX_RHI_BARRIER_*; a ray mesh's fx_rhi_ray_build; the
 *            bytes of a name, which are where handle, sampler and u would be
 *   handle   the pipeline, buffer, texture, bindless table, ray mesh or scene
 *   sampler  set_texture's sampler; the buffer a ray mesh's vertices or a
 *            ray scene's instances are in
 * A recorded begin_pass keeps a copy of *pass, and an upscale of *upscale.
 * Outside a pass, pipelines and bindings are a dispatch's, to the end of the
 * list; inside, a draw's, to the end of the pass. A barrier lets go of the
 * dispatch slots holding its resource for what it is no longer open to:
 * storage slots when it moves to READ, texture slots when it moves to
 * STORAGE. A storage slot nothing was bound to is empty: a shader reads zeros
 * there and writes nowhere (on Vulkan where the device has
 * VK_EXT_robustness2, else what one shader writes there another may read), and
 * an empty uniform slot reads as zeros. An empty ray scene is not to be read
 * at all: Direct3D 12 keeps an address there with no way to say none, and a
 * card may stop at it. */
typedef struct fx_rhi_command {
    uint32_t kind;
    uint32_t slot;
    uint64_t handle;
    uint64_t sampler;
    union {
        struct { uint32_t offset, size; } range; /* vertex: offset; uniform, storage: offset, size (0, 0 is all) */
        struct { uint32_t count, instances, first; int32_t base_vertex; } draw;
        struct { uint32_t x, y, z; } groups;     /* dispatch, draw_mesh */
        /* draw_count commands stride bytes apart from offset; with a count
         * buffer, as many as the uint32 at count_offset says, up to draw_count. */
        struct { uint32_t offset, draw_count, stride, count_offset; uint64_t count_buffer; } indirect;
        struct { uint32_t mip; } level;          /* set_storage_texture */
        struct { uint32_t after, before; } barrier; /* before: the core's, as it was */
        struct { uint32_t vertex_offset, index_offset; uint64_t index_buffer; } ray_mesh;
        struct { uint32_t offset, count; } ray_instances;
        fx_rhi_viewport viewport;
        fx_rhi_rect scissor;
        const fx_rhi_pass_desc *pass;
        const struct fx_rhi_upscale_desc *upscale;
        uint64_t reserved[3];
    } u;
} fx_rhi_command;

/* Start a frame's list (emptying the last); submit checks it, hands it to the
 * backend and empties it, refused or not. */
FX_RHI_API void fx_rhi_begin(fx_rhi_device *device);
FX_RHI_API void fx_rhi_record(fx_rhi_device *device, const fx_rhi_command *commands, size_t count);
FX_RHI_API fx_rhi_result fx_rhi_submit(fx_rhi_device *device);
/* The list to a queue, after the GPU reaches wait (or none); *done (may be
 * NULL) is the fence of its end. Fences need FX_RHI_FEATURE_ASYNC_COMPUTE. */
FX_RHI_API fx_rhi_result fx_rhi_submit_to(fx_rhi_device *device, fx_rhi_queue queue, fx_rhi_fence wait, fx_rhi_fence *done);
/* Whether the GPU is past a fence, never waiting; and waiting for it. */
FX_RHI_API bool fx_rhi_fence_reached(fx_rhi_device *device, fx_rhi_fence fence);
FX_RHI_API fx_rhi_result fx_rhi_wait_fence(fx_rhi_device *device, fx_rhi_fence fence);
/* How far the device was given work, on every queue: everything submitted
 * before fx_rhi_point_now, handed to the GPU already or not. A number is
 * all it is, on every device and with nothing recorded for it, so one may be
 * taken for each thing that has to outlive what reads it: a place in a
 * bindless table is another texture's once a point is passed that was taken
 * after the last list that names it was submitted. Asking never waits, and
 * hands nothing over (a present or a flush does); a point of zeros is always
 * passed. */
typedef struct fx_rhi_point { uint64_t values[2]; } fx_rhi_point;
FX_RHI_API fx_rhi_point fx_rhi_point_now(fx_rhi_device *device);
FX_RHI_API bool fx_rhi_point_passed(fx_rhi_device *device, fx_rhi_point point);
/* Hands everything submitted so far to the GPU's queue now, without waiting
 * for it and without a surface: what an XR runtime needs before a swapchain
 * image goes back to it. Nothing is recorded or left open; the next submit
 * starts afresh. As a present does, it counts toward keeping the pipelines
 * compiled so far in the shader cache. OK on a backend that hands work over
 * as it is submitted. */
FX_RHI_API fx_rhi_result fx_rhi_flush(fx_rhi_device *device);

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

/* ---- Upscaling ---------------------------------------------------------- */

/* A frame drawn smaller made into a larger one from it and the frames before,
 * by AMD FidelityFX Super Resolution 3.1 (MIT): amd_fidelityfx_dx12.dll or
 * amd_fidelityfx_vk.dll, as AMD builds and signs them, in the folder of the
 * module this library is in. Where caps.features has FX_RHI_FEATURE_UPSCALE.
 * The frames before are the output's: each texture written keeps its own,
 * made the first time and again when the flags change or a size grows past
 * the one it was made for, and gone with the texture.
 *
 * Outside a pass, on the graphics queue. Colour, depth and motion are
 * sampled textures in READ, as large as the drawn frame or larger; the
 * output is a storage texture in STORAGE, at least as large as the drawn
 * frame. The upscaler binds its own pipelines and tables: what a later
 * draw or dispatch uses is bound again by the backend. */
enum {
    FX_RHI_UPSCALE_HDR = 1,            /* colour is linear light past one */
    FX_RHI_UPSCALE_DEPTH_REVERSED = 2, /* the near plane's depth is one */
    FX_RHI_UPSCALE_DEPTH_INFINITE = 4, /* and there is no far plane */
    FX_RHI_UPSCALE_RESET = 8,          /* the frames before are dropped: a cut */
};

typedef struct fx_rhi_upscale_desc {
    fx_rhi_texture color, depth, motion, output;
    /* Where the frame was drawn in color, depth and motion, from their corner. */
    uint32_t render_width, render_height;
    /* The projection's offset this frame, in the drawn frame's pixels: x to
     * the right, y down. */
    float jitter_x, jitter_y;
    /* What motion's first two channels are multiplied by to be, in the drawn
     * frame's pixels, the way from where a pixel is to where it was a frame
     * before: x to the right, y down. */
    float motion_scale_x, motion_scale_y;
    float sharpness; /* 0 (none) to 1 */
    float frame_seconds;
    float near_plane, far_plane, vertical_fov; /* metres, and radians */
    uint32_t flags; /* FX_RHI_UPSCALE_* */
} fx_rhi_upscale_desc;

FX_RHI_API void fx_rhi_cmd_upscale(fx_rhi_device *device, const fx_rhi_upscale_desc *desc);
FX_RHI_API void fx_rhi_cmd_timestamp(fx_rhi_device *device, uint32_t mark);
/* What the commands after it are for, up to the next name or the end of the
 * list, in or outside a pass and on either queue: UTF-8, copied, and cut to
 * FX_RHI_MAX_NAME bytes. Should the card stop or not answer, Direct3D 12 says
 * by these names what it was at, on any device and at next to no cost: name
 * a frame's few dozen parts, not its draws. The others let it by. */
FX_RHI_API void fx_rhi_cmd_name(fx_rhi_device *device, const char *name);
FX_RHI_API void fx_rhi_cmd_set_storage_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size);
FX_RHI_API void fx_rhi_cmd_set_storage_texture(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, uint32_t mip);
FX_RHI_API void fx_rhi_cmd_set_bindless(fx_rhi_device *device, fx_rhi_bindless table);
FX_RHI_API void fx_rhi_cmd_dispatch(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z);
FX_RHI_API void fx_rhi_cmd_dispatch_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset);
/* count_buffer none: draw_count draws. */
FX_RHI_API void fx_rhi_cmd_draw_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                         fx_rhi_buffer count_buffer, uint32_t count_offset);
FX_RHI_API void fx_rhi_cmd_draw_indexed_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                                 fx_rhi_buffer count_buffer, uint32_t count_offset);
FX_RHI_API void fx_rhi_cmd_draw_mesh(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z);
FX_RHI_API void fx_rhi_cmd_draw_mesh_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                              fx_rhi_buffer count_buffer, uint32_t count_offset);
FX_RHI_API void fx_rhi_cmd_barrier_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_access after);
FX_RHI_API void fx_rhi_cmd_barrier_texture(fx_rhi_device *device, fx_rhi_texture texture, fx_rhi_access after);
FX_RHI_API void fx_rhi_cmd_barrier_all(fx_rhi_device *device);

/* A ray mesh built, or one built before with FX_RHI_RAY_REFITTABLE refitted,
 * from buffers made with FX_RHI_BUFFER_RAYS and in READ: a refit is given
 * the same indices, and is quicker than a build, though the further the
 * vertices went from where they were built the slower it is traced. Building,
 * compacting and refitting are outside a pass, on the graphics queue. */
FX_RHI_API void fx_rhi_cmd_build_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_buffer vertices, uint32_t vertex_offset,
                                          fx_rhi_buffer indices, uint32_t index_offset, fx_rhi_ray_build how);
/* A compactable mesh moved into the memory it needs, once
 * fx_rhi_ray_mesh_info_of says how much (compacted_bytes): its address is
 * then another, which the instance records are given and the scenes it is in
 * built with before they are traced again. The old memory goes once the GPU
 * is done with what was submitted before. Compacted already, it stays as it
 * is; built anew, it has its full size again, and may have another address. */
FX_RHI_API void fx_rhi_cmd_compact_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh);
/* A scene built of count fx_rhi_ray_instance from offset (a multiple of 16)
 * in a buffer made with FX_RHI_BUFFER_RAYS and in READ, up to the scene's
 * capacity; of none, it is empty. It is built after its meshes, and again
 * after any of them is built, refitted or compacted, before it is traced. */
FX_RHI_API void fx_rhi_cmd_build_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_buffer instances, uint32_t offset, uint32_t count);
/* The scene shaders trace: a dispatch's outside a pass, a draw's inside one.
 * A list whose shaders trace sets one, built before. */
FX_RHI_API void fx_rhi_cmd_set_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene);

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
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_storage_buffer(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_STORAGE_BUFFER, slot);
    c->handle = buffer.bits, c->u.range.offset = offset, c->u.range.size = size;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_storage_texture(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, uint32_t mip) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_SET_STORAGE_TEXTURE, slot);
    c->handle = texture.bits, c->u.level.mip = mip;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_bindless(fx_rhi_device *device, fx_rhi_bindless table) {
    fx_rhi__push(device, FX_RHI_CMD_SET_BINDLESS, 0)->handle = table.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_groups(fx_rhi_device *device, uint32_t kind, uint32_t x, uint32_t y, uint32_t z) {
    fx_rhi_command *c = fx_rhi__push(device, kind, 0);
    c->u.groups.x = x, c->u.groups.y = y, c->u.groups.z = z;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_indirect(fx_rhi_device *device, uint32_t kind, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count,
                                                  uint32_t stride, fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi_command *c = fx_rhi__push(device, kind, 0);
    c->handle = buffer.bits, c->u.indirect.offset = offset, c->u.indirect.draw_count = draw_count, c->u.indirect.stride = stride;
    c->u.indirect.count_offset = count_offset, c->u.indirect.count_buffer = count_buffer.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_barrier(fx_rhi_device *device, uint32_t what, uint64_t handle, fx_rhi_access after) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_BARRIER, what);
    c->handle = handle, c->u.barrier.after = (uint32_t)after, c->u.barrier.before = (uint32_t)after;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_dispatch(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z) {
    fx_rhi__cmd_groups(device, FX_RHI_CMD_DISPATCH, x, y, z);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_dispatch_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset) {
    fx_rhi_buffer none = {0};
    fx_rhi__cmd_indirect(device, FX_RHI_CMD_DISPATCH_INDIRECT, buffer, offset, 1, 0, none, 0);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                                       fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_indirect(device, FX_RHI_CMD_DRAW_INDIRECT, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw_indexed_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count,
                                                               uint32_t stride, fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_indirect(device, FX_RHI_CMD_DRAW_INDEXED_INDIRECT, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw_mesh(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z) {
    fx_rhi__cmd_groups(device, FX_RHI_CMD_DRAW_MESH, x, y, z);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_draw_mesh_indirect(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count,
                                                            uint32_t stride, fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_indirect(device, FX_RHI_CMD_DRAW_MESH_INDIRECT, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_barrier_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_access after) {
    fx_rhi__cmd_barrier(device, FX_RHI_BARRIER_BUFFER, buffer.bits, after);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_barrier_texture(fx_rhi_device *device, fx_rhi_texture texture, fx_rhi_access after) {
    fx_rhi__cmd_barrier(device, FX_RHI_BARRIER_TEXTURE, texture.bits, after);
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_barrier_all(fx_rhi_device *device) { fx_rhi__cmd_barrier(device, FX_RHI_BARRIER_ALL, 0, FX_RHI_ACCESS_STORAGE); }
static FX_ALWAYS_INLINE void fx_rhi__cmd_build_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_buffer vertices, uint32_t vertex_offset,
                                                        fx_rhi_buffer indices, uint32_t index_offset, fx_rhi_ray_build how) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_BUILD_RAY_MESH, (uint32_t)how);
    c->handle = mesh.bits, c->sampler = vertices.bits, c->u.ray_mesh.vertex_offset = vertex_offset;
    c->u.ray_mesh.index_offset = index_offset, c->u.ray_mesh.index_buffer = indices.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_compact_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh) {
    fx_rhi__push(device, FX_RHI_CMD_COMPACT_RAY_MESH, 0)->handle = mesh.bits;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_build_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_buffer instances, uint32_t offset,
                                                         uint32_t count) {
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_BUILD_RAY_SCENE, 0);
    c->handle = scene.bits, c->sampler = instances.bits, c->u.ray_instances.offset = offset, c->u.ray_instances.count = count;
}
static FX_ALWAYS_INLINE void fx_rhi__cmd_set_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene) {
    fx_rhi__push(device, FX_RHI_CMD_SET_RAY_SCENE, 0)->handle = scene.bits;
}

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
#define fx_rhi_cmd_set_storage_buffer(...) fx_rhi__cmd_set_storage_buffer(__VA_ARGS__)
#define fx_rhi_cmd_set_storage_texture(...) fx_rhi__cmd_set_storage_texture(__VA_ARGS__)
#define fx_rhi_cmd_set_bindless(...) fx_rhi__cmd_set_bindless(__VA_ARGS__)
#define fx_rhi_cmd_dispatch(...) fx_rhi__cmd_dispatch(__VA_ARGS__)
#define fx_rhi_cmd_dispatch_indirect(...) fx_rhi__cmd_dispatch_indirect(__VA_ARGS__)
#define fx_rhi_cmd_draw_indirect(...) fx_rhi__cmd_draw_indirect(__VA_ARGS__)
#define fx_rhi_cmd_draw_indexed_indirect(...) fx_rhi__cmd_draw_indexed_indirect(__VA_ARGS__)
#define fx_rhi_cmd_draw_mesh(...) fx_rhi__cmd_draw_mesh(__VA_ARGS__)
#define fx_rhi_cmd_draw_mesh_indirect(...) fx_rhi__cmd_draw_mesh_indirect(__VA_ARGS__)
#define fx_rhi_cmd_barrier_buffer(...) fx_rhi__cmd_barrier_buffer(__VA_ARGS__)
#define fx_rhi_cmd_barrier_texture(...) fx_rhi__cmd_barrier_texture(__VA_ARGS__)
#define fx_rhi_cmd_barrier_all(...) fx_rhi__cmd_barrier_all(__VA_ARGS__)
#define fx_rhi_cmd_build_ray_mesh(...) fx_rhi__cmd_build_ray_mesh(__VA_ARGS__)
#define fx_rhi_cmd_compact_ray_mesh(...) fx_rhi__cmd_compact_ray_mesh(__VA_ARGS__)
#define fx_rhi_cmd_build_ray_scene(...) fx_rhi__cmd_build_ray_scene(__VA_ARGS__)
#define fx_rhi_cmd_set_ray_scene(...) fx_rhi__cmd_set_ray_scene(__VA_ARGS__)

#ifdef __cplusplus
}
#endif

#endif
