/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Each backend this machine has, on its GPU: what a pass clears and draws, a
 * write, more written at once than the upload arenas hold, a resolve, a chain
 * of levels, the GPU's clock, images made outside the device and the work a
 * flush, or destroying a wrapper, hands the queue, read back. A backend that
 * cannot open here is passed over and said so. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fluxion_rhi.h"
#include "fluxion_test.h"
#include "fluxion_vulkan.h"
#include "rhi_d3d12_messages.h"
#include "rhi_gl_window.h"

#if defined(_WIN32)
# include <d3d11.h>
#endif

enum {
    SIDE = 64,
    RAMP = 16,              /* the level ramp writes */
    RAMP_GROUPS = RAMP / 8, /* its 8x8 groups across it */
};

/* ramp, a shader of the tests beyond drawing: red across and green down a
 * RAMP-square level of the RGBA8 storage texture in slot 0, blue a half. */
static _Alignas(4) const unsigned char ramp_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/ramp.spv"
};

static const char glsl_vertex[] =
    "#version 330 core\n"
    "layout(location = 0) in vec2 position;\n"
    "void main() { gl_Position = vec4(position, 0.0, 1.0); }\n";
static const char glsl_fragment[] =
    "#version 330 core\n"
    "layout(std140) uniform Tint { vec4 color; };\n"
    "out vec4 result;\n"
    "void main() { result = color; }\n";

static const char hlsl_vertex[] = "float4 main(float2 position : ATTR0) : SV_Position { return float4(position, 0, 1); }\n";
static const char hlsl_fragment[] =
    "cbuffer Tint : register(b0) { float4 color; };\n"
    "float4 main() : SV_Target { return color; }\n";

/* The same pair as SPIR-V. The vertex stage by hand:
 *     layout(location = 0) in vec2 position;
 *     void main() { gl_Position = vec4(position, 0, 1); }
 * the fragment stage glslang's, of
 *     layout(set = 0, binding = 0) uniform Look { vec4 colour; };
 *     layout(location = 0) out vec4 target;
 *     void main() { target = colour; } */
static const uint32_t spirv_vertex[] = {
    0x07230203, 0x00010000, 0, 18, 0,
    0x00020011, 1,                                      /* OpCapability Shader */
    0x0003000E, 0, 1,                                   /* OpMemoryModel Logical GLSL450 */
    0x0007000F, 0, 12, 0x6E69616D, 0, 7, 9,             /* OpEntryPoint Vertex %12 "main" %7 %9 */
    0x00040047, 7, 30, 0,                               /* OpDecorate %7 Location 0 */
    0x00040047, 9, 11, 0,                               /* OpDecorate %9 BuiltIn Position */
    0x00020013, 1,                                      /* %1 void */
    0x00030021, 2, 1,                                   /* %2 fn() void */
    0x00030016, 3, 32,                                  /* %3 float */
    0x00040017, 4, 3, 4,                                /* %4 vec4 */
    0x00040017, 5, 3, 2,                                /* %5 vec2 */
    0x00040020, 6, 1, 5,                                /* %6 Input vec2* */
    0x0004003B, 6, 7, 1,                                /* %7 position */
    0x00040020, 8, 3, 4,                                /* %8 Output vec4* */
    0x0004003B, 8, 9, 3,                                /* %9 gl_Position */
    0x0004002B, 3, 10, 0,                               /* %10 0.0 */
    0x0004002B, 3, 11, 0x3F800000,                      /* %11 1.0 */
    0x00050036, 1, 12, 0, 2,                            /* %12 main */
    0x000200F8, 13,                                     /* %13 label */
    0x0004003D, 5, 14, 7,                               /* %14 load position */
    0x00050051, 3, 15, 14, 0,                           /* %15 x */
    0x00050051, 3, 16, 14, 1,                           /* %16 y */
    0x00070050, 4, 17, 15, 16, 10, 11,                  /* %17 vec4(x, y, 0, 1) */
    0x0003003E, 9, 17,                                  /* store */
    0x000100FD, 0x00010038,                             /* return, end */
};
static const uint32_t spirv_fragment[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x67726174, 0x00007465, 0x00040005, 0x0000000a, 0x6b6f6f4c, 0x00000000,
    0x00050006, 0x0000000a, 0x00000000, 0x6f6c6f63, 0x00007275, 0x00030005, 0x0000000c, 0x00000000,
    0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a, 0x00000002, 0x00050048,
    0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000c, 0x00000021, 0x00000000,
    0x00040047, 0x0000000c, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000002, 0x0000000a, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000002, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000002, 0x00000007, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f,
    0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011, 0x00000010, 0x0003003e,
    0x00000009, 0x00000011, 0x000100fd, 0x00010038,
};

/* The pair in each language: a float2 position, and the colour of the uniform block Tint. */
static const fx_rhi_shader_desc tint_stages = {.glsl = {.vertex = glsl_vertex, .fragment = glsl_fragment},
                                               .hlsl = {.vertex = hlsl_vertex, .fragment = hlsl_fragment},
                                               .spirv = {.vertex = spirv_vertex, .vertex_count = sizeof spirv_vertex / 4,
                                                         .fragment = spirv_fragment, .fragment_count = sizeof spirv_fragment / 4}};
static const fx_rhi_vertex_attribute position_attribute = {0, FX_RHI_FLOAT2, 0, 0};
static const fx_rhi_vertex_buffer_layout position_layout = {8, FX_RHI_PER_VERTEX};
static const char *const tint_block[] = {"Tint"};

typedef struct rgba { uint8_t r, g, b, a; } rgba;
static uint8_t pixels[SIDE * SIDE * 4];

static rgba at(uint32_t x, uint32_t y, uint32_t width) {
    const uint8_t *p = pixels + ((size_t)y * width + x) * 4;
    return (rgba){p[0], p[1], p[2], p[3]};
}
static bool is(rgba c, uint8_t r, uint8_t g, uint8_t b) { return c.r == r && c.g == g && c.b == b && c.a == 255; }

static fx_rhi_texture target(fx_rhi_device *device, uint32_t samples, uint32_t mips) {
    fx_rhi_texture_desc desc = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .samples = samples, .mip_levels = mips,
                                .usage = FX_RHI_USAGE_RENDER_TARGET | (samples > 1 ? 0 : FX_RHI_USAGE_SAMPLED)};
    fx_rhi_texture t = {0};
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    return t;
}

static bool read(fx_rhi_device *device, fx_rhi_texture t, uint32_t mip) {
    fx_rhi_subresource sub = {mip, 0};
    fx_rhi_result r = fx_rhi_read_texture(device, t, &sub, pixels, sizeof pixels);
    if (r != FX_RHI_OK) fprintf(stderr, "read: %s\n", fx_rhi_device_diagnostics(device));
    return r == FX_RHI_OK;
}

static fx_rhi_pass_desc clear_to(fx_rhi_texture t, float r, float g, float b) {
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_texture(t);
    pass.colors[0].clear_color[0] = r, pass.colors[0].clear_color[1] = g, pass.colors[0].clear_color[2] = b;
    return pass;
}

static void a_pass_clears(fx_rhi_device *device) {
    fx_rhi_texture t = target(device, 1, 1);
    fx_rhi_pass_desc pass = clear_to(t, 1, 0, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    FX_REQUIRE(read(device, t, 0));
    FX_CHECK(is(at(0, 0, SIDE), 255, 0, 0) && is(at(SIDE - 1, SIDE - 1, SIDE), 255, 0, 0));
    fx_rhi_destroy_texture(device, t);
}

/* A texture and a buffer made in the steps another thread takes its part in:
 * drawn into, written and read as those made at once are, and refused where
 * those are, or with data. */
static void stores_are_made_in_steps(fx_rhi_device *device) {
    static const uint8_t yellow[4] = {255, 255, 0, 255};
    fx_rhi_texture_desc td = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_SAMPLED};
    fx_rhi_buffer_desc bd = {.size = 64};
    fx_rhi_store_work *texture_work, *buffer_work;
    fx_rhi_texture texture;
    fx_rhi_buffer buffer;
    td.data = yellow, td.data_size = sizeof yellow, bd.data = yellow, bd.data_size = sizeof yellow;
    FX_CHECK(fx_rhi_begin_texture(device, &td, &texture_work) == FX_RHI_INVALID_ARGUMENT && !texture_work);
    FX_CHECK(fx_rhi_begin_buffer(device, &bd, &buffer_work) == FX_RHI_INVALID_ARGUMENT && !buffer_work);
    td.data = bd.data = NULL, td.data_size = bd.data_size = 0;
    bd.size = 0, td.width = 0;
    FX_CHECK(fx_rhi_begin_buffer(device, &bd, &buffer_work) == FX_RHI_INVALID_ARGUMENT && !buffer_work);
    FX_CHECK(fx_rhi_begin_texture(device, &td, &texture_work) == FX_RHI_INVALID_ARGUMENT && !texture_work);
    bd.size = 64, td.width = SIDE;
    FX_REQUIRE(fx_rhi_begin_texture(device, &td, &texture_work) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_begin_buffer(device, &bd, &buffer_work) == FX_RHI_OK);
    fx_rhi_make_store(texture_work);
    fx_rhi_make_store(buffer_work);
    FX_REQUIRE(fx_rhi_finish_buffer(device, buffer_work, &buffer) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_finish_texture(device, texture_work, &texture) == FX_RHI_OK);
    FX_CHECK(fx_rhi_update_buffer(device, buffer, 60, yellow, sizeof yellow) == FX_RHI_OK);
    fx_rhi_pass_desc pass = clear_to(texture, 1, 0, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_texture_region corner = {.width = 1, .height = 1, .depth = 1};
    FX_CHECK(fx_rhi_write_texture(device, texture, &corner, yellow, sizeof yellow, 0, 0) == FX_RHI_OK);
    FX_REQUIRE(read(device, texture, 0));
    FX_CHECK(is(at(0, 0, SIDE), 255, 255, 0) && is(at(1, 0, SIDE), 255, 0, 0) && is(at(SIDE - 1, SIDE - 1, SIDE), 255, 0, 0));
    fx_rhi_destroy_buffer(device, buffer);
    fx_rhi_destroy_texture(device, texture);
}

/* A green triangle over the top-left quarter of a blue target, by viewport,
 * drawn plainly and by index: the picture's top row is read back first. */
static void a_draw_lands_where_the_viewport_says(fx_rhi_device *device) {
    fx_rhi_shader shader;
    FX_REQUIRE(fx_rhi_create_shader(device, &tint_stages, &shader) == FX_RHI_OK);
    fx_rhi_pipeline_desc pd = {.shader = shader, .attributes = &position_attribute, .attribute_count = 1, .buffers = &position_layout, .buffer_count = 1,
                               .uniform_blocks = tint_block, .uniform_block_count = 1, .color_formats = {FX_RHI_RGBA8_UNORM}};
    fx_rhi_pipeline pipeline, plain;
    FX_REQUIRE(fx_rhi_create_pipeline(device, &pd, &plain) == FX_RHI_OK);
    fx_rhi_destroy_pipeline(device, plain);
    /* The same, in the steps another thread takes its part in. */
    fx_rhi_pipeline_work *work;
    FX_REQUIRE(fx_rhi_begin_pipeline(device, &pd, &work) == FX_RHI_OK);
    fx_rhi_make_pipeline(work);
    FX_REQUIRE(fx_rhi_finish_pipeline(device, work, &pipeline) == FX_RHI_OK);
    static const float corners[] = {9, 9, -1, -1, 3, -1, -1, 3}; /* one vertex not drawn, then one big triangle */
    static const float green[4] = {0, 1, 0, 1};
    static const uint16_t indices[] = {0, 1, 2};
    fx_rhi_buffer vertices, tint, index;
    FX_REQUIRE(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.size = sizeof corners, .data = corners, .data_size = sizeof corners}, &vertices) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_UNIFORM_BUFFER, .size = 16, .data = green, .data_size = 16}, &tint) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_INDEX_BUFFER, .size = 6, .data = indices, .data_size = 6}, &index) == FX_RHI_OK);
    fx_rhi_texture t = target(device, 1, 1);
    for (int indexed = 0; indexed < 2; indexed++) {
        fx_rhi_pass_desc pass = clear_to(t, 0, 0, 1);
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, pipeline);
        fx_rhi_cmd_set_viewport(device, (fx_rhi_viewport){0, 0, SIDE / 2, SIDE / 2, 0, 1});
        fx_rhi_cmd_set_vertex_buffer(device, 0, vertices, 0);
        fx_rhi_cmd_set_uniform_buffer(device, 0, tint, 0, 0);
        if (indexed) {
            fx_rhi_cmd_set_index_buffer(device, index, FX_RHI_INDEX_U16);
            fx_rhi_cmd_draw_indexed(device, 3, 1, 0, 1);
        } else {
            fx_rhi_cmd_draw(device, 3, 1, 1);
        }
        fx_rhi_cmd_end_pass(device);
        fx_rhi_result r = fx_rhi_submit(device);
        if (r != FX_RHI_OK) fprintf(stderr, "draw: %s\n", fx_rhi_device_diagnostics(device));
        FX_CHECK(r == FX_RHI_OK);
        FX_REQUIRE(read(device, t, 0));
        FX_CHECK(is(at(1, 1, SIDE), 0, 255, 0) && is(at(SIDE / 2 - 2, SIDE / 2 - 2, SIDE), 0, 255, 0));
        FX_CHECK(is(at(SIDE - 2, 1, SIDE), 0, 0, 255) && is(at(1, SIDE - 2, SIDE), 0, 0, 255) && is(at(SIDE - 1, SIDE - 1, SIDE), 0, 0, 255));
    }
    fx_rhi_destroy_texture(device, t);
    fx_rhi_destroy_buffer(device, vertices);
    fx_rhi_destroy_buffer(device, tint);
    fx_rhi_destroy_buffer(device, index);
    fx_rhi_destroy_pipeline(device, pipeline);
    fx_rhi_destroy_shader(device, shader);
}

/* Written from memory, read back as given, BGRA and a pitch included. */
static void a_write_reads_back_as_given(fx_rhi_device *device) {
    uint8_t image[2][12] = {{1, 2, 3, 4, 5, 6, 7, 8, 0xEE, 0xEE, 0xEE, 0xEE}, {9, 10, 11, 12, 13, 14, 15, 16, 0xEE, 0xEE, 0xEE, 0xEE}};
    for (int bgra = 0; bgra < 2; bgra++) {
        fx_rhi_texture_desc desc = {.width = 2, .height = 2, .format = bgra ? FX_RHI_BGRA8_UNORM : FX_RHI_RGBA8_UNORM,
                                    .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET, .data = image, .data_size = sizeof image, .row_pitch = 12};
        fx_rhi_texture t;
        FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
        FX_REQUIRE(read(device, t, 0));
        static const uint8_t rgba_order[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        static const uint8_t bgra_order[16] = {3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16};
        FX_CHECK(!memcmp(pixels, bgra ? bgra_order : rgba_order, 16));
        fx_rhi_destroy_texture(device, t);
    }
}

/* More written between two submits than the slots' upload arenas hold, and a
 * picture larger than an arena, which is staged on its own: each lands as
 * given, however the uploads were handed over on the way. */
static void many_writes_land_as_given(fx_rhi_device *device) {
    enum { SMALL = 512, SMALLS = 72, LARGE = 2304 };
    fx_rhi_texture textures[SMALLS + 1];
    uint8_t *bytes = malloc((size_t)LARGE * LARGE * 4);
    FX_REQUIRE(bytes != NULL);
    for (int i = 0; i <= SMALLS; i++) {
        size_t side = i < SMALLS ? SMALL : LARGE;
        fx_rhi_texture_desc desc = {.width = (uint32_t)side, .height = (uint32_t)side, .format = FX_RHI_RGBA8_UNORM,
                                    .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
        FX_REQUIRE(fx_rhi_create_texture(device, &desc, &textures[i]) == FX_RHI_OK);
        for (size_t at = 0; at < side * side; at++)
            bytes[at * 4] = (uint8_t)i, bytes[at * 4 + 1] = (uint8_t)(at >> 8), bytes[at * 4 + 2] = (uint8_t)at, bytes[at * 4 + 3] = 255;
        FX_REQUIRE(fx_rhi_write_texture(device, textures[i], NULL, bytes, side * side * 4, 0, 0) == FX_RHI_OK);
    }
    for (int i = 0; i <= SMALLS; i++) {
        size_t side = i < SMALLS ? SMALL : LARGE;
        FX_REQUIRE(fx_rhi_read_texture(device, textures[i], NULL, bytes, side * side * 4) == FX_RHI_OK);
        bool same = true;
        for (size_t at = 0; at < side * side && same; at++)
            same = bytes[at * 4] == (uint8_t)i && bytes[at * 4 + 1] == (uint8_t)(at >> 8) && bytes[at * 4 + 2] == (uint8_t)at && bytes[at * 4 + 3] == 255;
        FX_CHECK(same);
        fx_rhi_destroy_texture(device, textures[i]);
    }
    free(bytes);
}

static void a_multisampled_pass_resolves(fx_rhi_device *device) {
    if (!(fx_rhi_device_caps(device)->formats[FX_RHI_RGBA8_UNORM].sample_counts & 4)) return;
    fx_rhi_texture many = target(device, 4, 1), one = target(device, 1, 1);
    fx_rhi_pass_desc pass = clear_to(many, 0, 1, 0);
    pass.colors[0].resolve_texture = one;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    FX_REQUIRE(read(device, one, 0));
    FX_CHECK(is(at(3, 3, SIDE), 0, 255, 0));
    fx_rhi_destroy_texture(device, many);
    fx_rhi_destroy_texture(device, one);
}

static void a_chain_of_levels_is_made(fx_rhi_device *device) {
    fx_rhi_texture t = target(device, 1, FX_RHI_FULL_MIPS);
    fx_rhi_pass_desc pass = clear_to(t, 1, 1, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_generate_mips(device, t);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    FX_REQUIRE(read(device, t, 2));
    FX_CHECK(is(at(0, 0, SIDE >> 2), 255, 255, 0));
    fx_rhi_destroy_texture(device, t);
}

/* Two marks around a pass, given back in order and nothing else, once done. */
static void the_gpu_clock_marks(fx_rhi_device *device) {
    if (!(fx_rhi_device_caps(device)->features & FX_RHI_FEATURE_TIMESTAMPS)) return;
    fx_rhi_texture t = target(device, 1, 1);
    fx_rhi_pass_desc pass = clear_to(t, 1, 0, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_timestamp(device, 2);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_timestamp(device, 5);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_timings timings;
    bool got = fx_rhi_device_timings(device, &timings);
    for (int tries = 0; !got && tries < 20; tries++) {
        read(device, t, 0);
        got = fx_rhi_device_timings(device, &timings);
    }
    FX_CHECK(got && timings.kept == (1u << 2 | 1u << 5) && timings.marks[2] == 0);
    FX_CHECK(!fx_rhi_device_timings(device, &timings)); /* read once: nothing more */
    fx_rhi_destroy_texture(device, t);
}

/* Marks come a few frames late, and say which frame's they are: each frame here
 * has a mark of its own beside the first. */
static void the_gpu_clock_says_whose_marks(fx_rhi_device *device) {
    if (!(fx_rhi_device_caps(device)->features & FX_RHI_FEATURE_TIMESTAMPS)) return;
    enum { FRAMES = 24 };
    fx_rhi_texture t = target(device, 1, 1);
    fx_rhi_pass_desc pass = clear_to(t, 1, 0, 0);
    uint32_t answers = 0;
    for (uint32_t frame = 0; frame < FRAMES; frame++) {
        fx_rhi_begin(device);
        fx_rhi_cmd_timestamp(device, 0);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_timestamp(device, 1 + frame);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
        if (frame == FRAMES - 1) read(device, t, 0); /* the last is waited for */
        fx_rhi_timings timings;
        if (!fx_rhi_device_timings(device, &timings)) continue;
        answers++;
        FX_CHECK(timings.frames_since <= frame && timings.kept == (1u | 1u << (1 + frame - timings.frames_since)));
    }
    FX_CHECK(answers > 0);
    fx_rhi_destroy_texture(device, t);
}

#if defined(_WIN32)
/* A shader cache in memory: what a second device finds is not compiled again. */
typedef struct memory_cache {
    uint8_t keys[4][32];
    uint8_t *bytes[4];
    size_t sizes[4];
    int count, hits, stores, sources;
} memory_cache;

static bool cache_load(void *context, const uint8_t key[32], const void **bytes, size_t *size) {
    memory_cache *c = context;
    for (int i = 0; i < c->count; i++)
        if (!memcmp(c->keys[i], key, 32)) return c->hits++, *bytes = c->bytes[i], *size = c->sizes[i], true;
    return false;
}
static void cache_store(void *context, const uint8_t key[32], const void *bytes, size_t size) {
    memory_cache *c = context;
    if (c->count == 4) return;
    memcpy(c->keys[c->count], key, 32);
    c->bytes[c->count] = malloc(size);
    memcpy(c->bytes[c->count], bytes, size);
    c->sizes[c->count++] = size;
    c->stores++;
}
static void cache_keep(void *context, const uint8_t key[32], const char *target, const char *source, size_t size) {
    (void)key, (void)target, (void)source, (void)size;
    ((memory_cache *)context)->sources++;
}

/* Compiled by Direct3D 11 and found by it and by Direct3D 12: one key. */
static void hlsl_is_kept_and_found(bool software) {
    memory_cache kept = {0};
    fx_rhi_shader_cache cache = {.context = &kept, .load = cache_load, .store = cache_store, .keep_source = cache_keep};
    fx_rhi_shader_desc sd = {.hlsl = {.vertex = hlsl_vertex, .fragment = hlsl_fragment}};
    static const fx_rhi_backend backends[] = {FX_RHI_D3D11, FX_RHI_D3D11, FX_RHI_D3D12};
    for (int round = 0; round < 3; round++) {
        fx_rhi_device_desc desc = {.backend = backends[round], .software = software, .shader_cache = &cache};
        fx_rhi_device *device;
        if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
            FX_CHECK(round == 2); /* a machine may have 11 and not 12 */
            kept.hits += 2, kept.sources += 2;
            break;
        }
        fx_rhi_shader shader;
        FX_CHECK(fx_rhi_create_shader(device, &sd, &shader) == FX_RHI_OK);
        fx_rhi_device_close(device);
    }
    FX_CHECK(kept.stores == 2 && kept.hits == 4 && kept.sources == 6);
    for (int i = 0; i < kept.count; i++) free(kept.bytes[i]);
}

/* A program that never presents, as one shown only in a headset does not,
 * still keeps the pipelines it compiled before it closes. */
static void a_flush_keeps_the_pipeline_cache(fx_rhi_backend backend) {
    enum { MORE_FLUSHES_THAN_ARE_QUIET = 200 };
    memory_cache kept = {0};
    fx_rhi_shader_cache cache = {.context = &kept, .load = cache_load, .store = cache_store};
    fx_rhi_device_desc desc = {.backend = backend, .shader_cache = &cache};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) return;
    fx_rhi_shader shader;
    fx_rhi_pipeline pipeline;
    FX_REQUIRE(fx_rhi_create_shader(device, &tint_stages, &shader) == FX_RHI_OK);
    fx_rhi_pipeline_desc pd = {.shader = shader, .attributes = &position_attribute, .attribute_count = 1, .buffers = &position_layout, .buffer_count = 1,
                               .uniform_blocks = tint_block, .uniform_block_count = 1, .color_formats = {FX_RHI_RGBA8_UNORM}};
    FX_REQUIRE(fx_rhi_create_pipeline(device, &pd, &pipeline) == FX_RHI_OK);
    int before = kept.stores;
    for (int i = 0; i < MORE_FLUSHES_THAN_ARE_QUIET; i++) FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    FX_CHECK(kept.stores > before);
    fx_rhi_device_close(device);
    for (int i = 0; i < kept.count; i++) free(kept.bytes[i]);
}

/* Compiled ahead with no device, and found there by Direct3D 11: nothing is
 * compiled again. */
static void hlsl_compiled_ahead_is_found(bool software) {
    memory_cache kept = {0};
    fx_rhi_shader_cache cache = {.context = &kept, .load = cache_load, .store = cache_store};
    FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FULL, "vs_5_0", hlsl_vertex) == FX_RHI_OK);
    FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FULL, "ps_5_0", hlsl_fragment) == FX_RHI_OK);
    FX_CHECK(kept.stores == 2 && kept.hits == 0);
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D11, .software = software, .shader_cache = &cache};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) == FX_RHI_OK) {
        fx_rhi_shader_desc sd = {.hlsl = {.vertex = hlsl_vertex, .fragment = hlsl_fragment}};
        fx_rhi_shader shader;
        FX_CHECK(fx_rhi_create_shader(device, &sd, &shader) == FX_RHI_OK);
        FX_CHECK(kept.stores == 2 && kept.hits == 2);
        /* A quick one is a stage of its own, found the same way. */
        FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FAST_COMPILE, "ps_5_0", hlsl_fragment) == FX_RHI_OK && kept.stores == 3);
        sd.hlsl_optimization = FX_RHI_HLSL_FAST_COMPILE;
        FX_CHECK(fx_rhi_create_shader(device, &sd, &shader) == FX_RHI_OK);
        FX_CHECK(kept.stores == 4 && kept.hits == 3);
        fx_rhi_device_close(device);
    }
    for (int i = 0; i < kept.count; i++) free(kept.bytes[i]);
}
#endif

#if defined(_WIN32)
/* A window of its own, never shown, for a swap chain: cleared, presented,
 * resized. Borderless, so the client area is the size asked; the window is
 * resized first, as a Vulkan swap chain follows the window. */
static void a_surface_presents_and_resizes(fx_rhi_device *device) {
    HWND window = CreateWindowExA(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, NULL, NULL, NULL, NULL);
    FX_REQUIRE(window != NULL);
    fx_rhi_surface_desc sd = {.native_window = (uintptr_t)window, .width = SIDE, .height = SIDE};
    fx_rhi_surface surface;
    FX_REQUIRE(fx_rhi_create_surface(device, &sd, &surface) == FX_RHI_OK);
    for (int frame = 0; frame < 2; frame++) {
        fx_rhi_pass_desc pass = {.color_count = 1};
        pass.colors[0] = fx_rhi_color_to_surface(surface);
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
        FX_CHECK(fx_rhi_present(device, surface) == FX_RHI_OK);
    }
    SetWindowPos(window, NULL, 0, 0, SIDE / 2, SIDE / 4, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    FX_CHECK(fx_rhi_resize_surface(device, surface, SIDE / 2, SIDE / 4) == FX_RHI_OK);
    uint32_t w = 0, h = 0;
    FX_CHECK(fx_rhi_surface_size(device, surface, &w, &h) == FX_RHI_OK && w == SIDE / 2 && h == SIDE / 4);
    fx_rhi_destroy_surface(device, surface);
    DestroyWindow(window);
}
#endif

/* ---- Handing out the device's own handles ------------------------------- */

typedef struct queue_family_properties { uint32_t flags, count, timestamp_bits, granularity[3]; } queue_family_properties;
typedef void *(*get_proc)(uintptr_t instance, const char *name);
typedef void (*get_families)(uintptr_t physical_device, uint32_t *count, queue_family_properties *families);
enum { VULKAN_GRAPHICS = 1, VULKAN_COMPUTE = 2, MOST_FAMILIES = 32 };

static bool is_vulkan(const fx_rhi_device *device) { return fx_rhi_device_backend(device) == FX_RHI_VULKAN; }
static bool has_native_handles(fx_rhi_backend backend) { return backend == FX_RHI_D3D11 || backend == FX_RHI_D3D12 || backend == FX_RHI_VULKAN; }

/* Whether the family draws and dispatches, asked of Vulkan itself. */
static bool family_draws(fx_rhi_device *device, const fx_rhi_native_device *native) {
    uintptr_t instance;
    const void *proc;
    FX_REQUIRE(fx_rhi_vulkan_instance(device, &instance, &proc));
    get_families families_of = (get_families)((get_proc)proc)(instance, "vkGetPhysicalDeviceQueueFamilyProperties");
    queue_family_properties families[MOST_FAMILIES];
    uint32_t count = MOST_FAMILIES;
    families_of(native->physical_device, &count, families);
    return native->queue_family < count && (families[native->queue_family].flags & (VULKAN_GRAPHICS | VULKAN_COMPUTE)) == (VULKAN_GRAPHICS | VULKAN_COMPUTE);
}

static void the_device_names_its_handles(fx_rhi_device *device, fx_rhi_backend backend) {
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    FX_CHECK(native.device != 0);
    if (backend != FX_RHI_D3D11) FX_CHECK(native.queue != 0);
    else FX_CHECK(native.queue == 0);
    if (is_vulkan(device)) {
        FX_CHECK(native.instance != 0 && native.physical_device != 0);
        FX_CHECK(family_draws(device, &native));
    } else {
        FX_CHECK(native.instance == 0 && native.physical_device == 0);
    }
    fx_rhi_texture t = target(device, 1, 1);
    FX_CHECK(fx_rhi_texture_native(device, t) != 0);
    fx_rhi_destroy_texture(device, t);
    FX_CHECK(fx_rhi_texture_native(device, t) == 0);
}

static void formats_have_native_names(fx_rhi_device *device, fx_rhi_backend backend) {
    bool vulkan = backend == FX_RHI_VULKAN;
    FX_CHECK(fx_rhi_native_format(device, FX_RHI_RGBA8_UNORM) == (vulkan ? 37 : 28));
    FX_CHECK(fx_rhi_native_format(device, FX_RHI_RGBA8_UNORM_SRGB) == (vulkan ? 43 : 29));
    FX_CHECK(fx_rhi_native_format(device, FX_RHI_BGRA8_UNORM_SRGB) == (vulkan ? 50 : 91));
    FX_CHECK(fx_rhi_native_format(device, FX_RHI_DEPTH32_FLOAT) == (vulkan ? 126 : 40));
}

/* ---- Images made outside the device ------------------------------------- */

/* The device's own image stands in for one an XR runtime made: each test
 * wraps the image of a texture it made, as a second texture. */

static fx_rhi_texture made(fx_rhi_device *device, const fx_rhi_texture_desc *desc) {
    fx_rhi_texture t = {0};
    FX_REQUIRE(fx_rhi_create_texture(device, desc, &t) == FX_RHI_OK);
    return t;
}

static fx_rhi_texture wrap_image(fx_rhi_device *device, uintptr_t image, fx_rhi_texture_desc shape, fx_rhi_outside_state state) {
    fx_rhi_outside_texture_desc desc = {.image = image, .texture = shape, .state = state};
    fx_rhi_texture t = {0};
    fx_rhi_result r = fx_rhi_wrap_texture(device, &desc, &t);
    if (r != FX_RHI_OK) fprintf(stderr, "wrap: %s\n", fx_rhi_device_diagnostics(device));
    FX_REQUIRE(r == FX_RHI_OK);
    return t;
}

static fx_rhi_texture wrap(fx_rhi_device *device, fx_rhi_texture own, fx_rhi_texture_desc shape, fx_rhi_outside_state state) {
    return wrap_image(device, fx_rhi_texture_native(device, own), shape, state);
}

/* A green triangle over the target's centre and short of its corners, at
 * depth zero, into an RGBA8 target of so many samples and, with depth, a
 * DEPTH32_FLOAT one tested LESS. */
typedef struct triangle {
    fx_rhi_shader shader;
    fx_rhi_pipeline pipeline;
    fx_rhi_buffer vertices, tint;
} triangle;

static triangle triangle_for(fx_rhi_device *device, uint32_t samples, bool depth) {
    static const float corners[] = {-0.5f, -0.5f, 0.5f, -0.5f, 0, 0.5f};
    static const float green[4] = {0, 1, 0, 1};
    triangle t;
    FX_REQUIRE(fx_rhi_create_shader(device, &tint_stages, &t.shader) == FX_RHI_OK);
    fx_rhi_pipeline_desc pd = {.shader = t.shader, .attributes = &position_attribute, .attribute_count = 1, .buffers = &position_layout,
                               .buffer_count = 1, .uniform_blocks = tint_block, .uniform_block_count = 1,
                               .color_formats = {FX_RHI_RGBA8_UNORM}, .samples = samples};
    if (depth) {
        pd.depth = (fx_rhi_depth_state){.test = true, .write = true, .compare = FX_RHI_LESS};
        pd.depth_format = FX_RHI_DEPTH32_FLOAT;
    }
    FX_REQUIRE(fx_rhi_create_pipeline(device, &pd, &t.pipeline) == FX_RHI_OK);
    fx_rhi_buffer_desc vertices = {.size = sizeof corners, .data = corners, .data_size = sizeof corners};
    fx_rhi_buffer_desc tint = {.kind = FX_RHI_UNIFORM_BUFFER, .size = sizeof green, .data = green, .data_size = sizeof green};
    FX_REQUIRE(fx_rhi_create_buffer(device, &vertices, &t.vertices) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_buffer(device, &tint, &t.tint) == FX_RHI_OK);
    return t;
}

static void draw_triangle(fx_rhi_device *device, const triangle *t) {
    fx_rhi_cmd_set_pipeline(device, t->pipeline);
    fx_rhi_cmd_set_viewport(device, fx_rhi_viewport_of(SIDE, SIDE));
    fx_rhi_cmd_set_vertex_buffer(device, 0, t->vertices, 0);
    fx_rhi_cmd_set_uniform_buffer(device, 0, t->tint, 0, 0);
    fx_rhi_cmd_draw(device, 3, 1, 0);
}

static void drop_triangle(fx_rhi_device *device, const triangle *t) {
    fx_rhi_destroy_buffer(device, t->vertices);
    fx_rhi_destroy_buffer(device, t->tint);
    fx_rhi_destroy_pipeline(device, t->pipeline);
    fx_rhi_destroy_shader(device, t->shader);
}

static bool submitted(fx_rhi_device *device) {
    fx_rhi_result r = fx_rhi_submit(device);
    if (r != FX_RHI_OK) fprintf(stderr, "submit: %s\n", fx_rhi_device_diagnostics(device));
    return r == FX_RHI_OK;
}

/* A uniform slot nothing was bound to in a submit holds zeros, and not what
 * the submit before it had there: the triangle is green, then nothing. */
static void a_uniform_slot_of_nobody_is_zero(fx_rhi_device *device) {
    triangle t = triangle_for(device, 1, false);
    fx_rhi_texture picture = target(device, 1, 1);
    for (int bound = 1; bound >= 0; bound--) {
        fx_rhi_pass_desc pass = clear_to(picture, 0, 0, 1);
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, t.pipeline);
        fx_rhi_cmd_set_viewport(device, fx_rhi_viewport_of(SIDE, SIDE));
        fx_rhi_cmd_set_vertex_buffer(device, 0, t.vertices, 0);
        if (bound) fx_rhi_cmd_set_uniform_buffer(device, 0, t.tint, 0, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(submitted(device));
    }
    FX_REQUIRE(read(device, picture, 0));
    rgba seen = at(SIDE / 2, SIDE / 2, SIDE);
    printf("  a uniform slot nothing was bound to: %u %u %u\n", seen.r, seen.g, seen.b);
    FX_CHECK(!seen.r && !seen.g && !seen.b && !seen.a);
    fx_rhi_destroy_texture(device, picture);
    drop_triangle(device, &t);
}

/* Cleared through the wrapper, read back through it and through the owner;
 * the owner, the wrapper gone, is its own again. */
static void a_wrapped_image_is_drawn_into(fx_rhi_device *device) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
    fx_rhi_pass_desc pass = clear_to(wrapped, 1, 128 / 255.0f, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, wrapped, 0));
    FX_CHECK(is(at(0, 0, SIDE), 255, 128, 0) && is(at(SIDE - 1, SIDE - 1, SIDE), 255, 128, 0));
    FX_REQUIRE(read(device, own, 0));
    FX_CHECK(is(at(0, 0, SIDE), 255, 128, 0) && is(at(SIDE - 1, SIDE - 1, SIDE), 255, 128, 0));
    fx_rhi_destroy_texture(device, wrapped);
    pass = clear_to(own, 0, 0, 1);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, own, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 0, 255));
    fx_rhi_destroy_texture(device, own);
}

/* A multisampled target that arrives and is handed back as a render target:
 * cleared in one submit, drawn into over what it kept in the next, resolved
 * after each. */
static void a_wrapped_target_hands_back(fx_rhi_device *device) {
    if (!(fx_rhi_device_caps(device)->formats[FX_RHI_RGBA8_UNORM].sample_counts & 4)) return;
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .samples = 4, .usage = FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_RENDER_TARGET), resolved = target(device, 1, 1);
    triangle drawn = triangle_for(device, 4, false);
    fx_rhi_pass_desc pass = clear_to(wrapped, 0, 0, 1);
    pass.colors[0].resolve_texture = resolved;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    pass.colors[0].load = FX_RHI_LOAD_KEEP;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    draw_triangle(device, &drawn);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, resolved, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 255, 0) && is(at(0, 0, SIDE), 0, 0, 255));
    drop_triangle(device, &drawn);
    fx_rhi_destroy_texture(device, wrapped);
    fx_rhi_destroy_texture(device, own);
    fx_rhi_destroy_texture(device, resolved);
}

/* A depth image that arrives and is handed back for depth writes keeps the
 * depth one submit cleared it to into the next: the triangle, at zero, is
 * hidden behind a depth of zero and seen in front of a quarter. The image is
 * made for depth alone, with no shader access; wrapped with no usage, it is
 * used as its state implies and gets no shader view, so on Direct3D 11 the
 * wrap goes through and on Direct3D 12 the debug layer finds nothing wrong. */
static void a_wrapped_depth_keeps_its_depth(fx_rhi_device *device, uint32_t wrapped_usage) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_DEPTH32_FLOAT, .usage = FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape);
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    shape.usage = wrapped_usage;
    fx_rhi_texture wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_DEPTH_WRITE), colour = target(device, 1, 1);
    triangle drawn = triangle_for(device, 1, true);
    fx_rhi_pass_desc pass = clear_to(colour, 0, 0, 1);
    pass.depth = fx_rhi_depth_to(wrapped);
    pass.depth.clear_depth = 0;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    pass.depth.load = FX_RHI_LOAD_KEEP;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    draw_triangle(device, &drawn);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, colour, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 0, 255));
    pass.depth.load = FX_RHI_LOAD_CLEAR;
    pass.depth.clear_depth = 0.25f;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    draw_triangle(device, &drawn);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, colour, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 255, 0) && is(at(0, 0, SIDE), 0, 0, 255));
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
    drop_triangle(device, &drawn);
    fx_rhi_destroy_texture(device, wrapped);
    fx_rhi_destroy_texture(device, own);
    fx_rhi_destroy_texture(device, colour);
}

/* A submit of nothing but a barrier that opens a wrapped image to storage
 * still hands it back as it came: its owner clears it next, and Direct3D
 * 12's debug layer finds nothing wrong. */
static void a_barrier_hands_back(fx_rhi_device *device) {
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    if (!(caps->features & FX_RHI_FEATURE_COMPUTE) || !(caps->formats[FX_RHI_RGBA8_UNORM].flags & FX_RHI_FORMAT_STORAGE)) return;
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape);
    shape.usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_STORAGE;
    fx_rhi_texture wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_texture(device, wrapped, FX_RHI_ACCESS_STORAGE);
    FX_CHECK(submitted(device));
    fx_rhi_pass_desc pass = clear_to(own, 1, 0, 0);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, own, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 255, 0, 0));
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
    fx_rhi_destroy_texture(device, wrapped);
    fx_rhi_destroy_texture(device, own);
}

/* One array texture attached twice in a pass, a layer each, cleared to two
 * colours: each layer keeps its own, and the texture ends the pass where it
 * rests. Its image, wrapped as resting there too, is read through the
 * wrapper, so on Direct3D 12 a texture left as a render target is a debug
 * layer error. */
static void a_texture_attached_twice_ends_at_rest(fx_rhi_device *device) {
    enum { LAYERS = 2 };
    fx_rhi_texture_desc shape = {.dimension = FX_RHI_D2_ARRAY, .width = SIDE, .height = SIDE, .depth_or_layers = LAYERS,
                                 .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    fx_rhi_pass_desc pass = clear_to(own, 1, 0, 0);
    pass.colors[1] = clear_to(own, 0, 0, 1).colors[0];
    pass.colors[1].layer = 1;
    pass.color_count = LAYERS;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    for (uint32_t layer = 0; layer < LAYERS; layer++) {
        fx_rhi_subresource sub = {0, layer};
        fx_rhi_result result = fx_rhi_read_texture(device, wrapped, &sub, pixels, sizeof pixels);
        if (result != FX_RHI_OK) fprintf(stderr, "read: %s\n", fx_rhi_device_diagnostics(device));
        FX_REQUIRE(result == FX_RHI_OK);
        FX_CHECK(layer ? is(at(SIDE / 2, SIDE / 2, SIDE), 0, 0, 255) : is(at(SIDE / 2, SIDE / 2, SIDE), 255, 0, 0));
    }
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
    fx_rhi_destroy_texture(device, wrapped);
    fx_rhi_destroy_texture(device, own);
}

/* An image that arrives as a render target is drawn into, never sampled:
 * binding it for sampling is refused, in a list and in a bindless table,
 * and one that arrives sampled binds. The refusals come before anything is
 * recorded, so the image, the device's own and resting sampled, never meets
 * the state its wrapper says. */
static void an_outside_target_is_never_sampled(fx_rhi_device *device) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), canvas = target(device, 1, 1);
    fx_rhi_texture drawn = wrap(device, own, shape, FX_RHI_OUTSIDE_RENDER_TARGET), sampled = wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
    fx_rhi_sampler sampler = {0};
    FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &sampler) == FX_RHI_OK);
    fx_rhi_pass_desc pass = clear_to(canvas, 0, 0, 1);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_texture(device, 0, drawn, sampler);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && strstr(fx_rhi_device_diagnostics(device), "outside texture"));
    if (fx_rhi_device_caps(device)->features & FX_RHI_FEATURE_BINDLESS) {
        fx_rhi_bindless table = {0};
        FX_REQUIRE(fx_rhi_create_bindless(device, &(fx_rhi_bindless_desc){.textures = 1, .samplers = 1}, &table) == FX_RHI_OK);
        FX_CHECK(fx_rhi_bindless_texture(device, table, 0, drawn) == FX_RHI_INVALID_ARGUMENT);
        FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "outside texture"));
        FX_CHECK(fx_rhi_bindless_texture(device, table, 0, sampled) == FX_RHI_OK);
        fx_rhi_destroy_bindless(device, table);
    }
    fx_rhi_destroy_sampler(device, sampler);
    fx_rhi_destroy_texture(device, sampled);
    fx_rhi_destroy_texture(device, drawn);
    fx_rhi_destroy_texture(device, canvas);
    fx_rhi_destroy_texture(device, own);
}

/* On Direct3D, which can ask an image its shape, an image described as
 * another shape is refused. */
static void a_wrong_shape_is_refused(fx_rhi_device *device) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), wrapped = {0};
    shape.width = SIDE / 2;
    fx_rhi_outside_texture_desc desc = {.image = fx_rhi_texture_native(device, own), .texture = shape, .state = FX_RHI_OUTSIDE_SAMPLED};
    FX_CHECK(fx_rhi_wrap_texture(device, &desc, &wrapped) == FX_RHI_INVALID_ARGUMENT && wrapped.bits == 0);
    fx_rhi_destroy_texture(device, own);
}

/* A device closed while it wraps an image, the image's owner alive too:
 * closing leaves the image, and on Direct3D drops only the wrapper's own
 * reference, so the one taken before wrapping is the last. */
static void closing_leaves_the_image(fx_rhi_backend backend, bool software) {
    fx_rhi_device_desc desc = {.backend = backend, .debug = true, .software = software};
    fx_rhi_device *device;
    FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape);
#if defined(_WIN32)
    uintptr_t image = fx_rhi_texture_native(device, own);
    if (backend != FX_RHI_VULKAN) IUnknown_AddRef((IUnknown *)image);
#endif
    wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
    fx_rhi_device_close(device);
#if defined(_WIN32)
    if (backend != FX_RHI_VULKAN) FX_CHECK(IUnknown_Release((IUnknown *)image) == 0);
#endif
}

/* ---- Handing the work to the queue -------------------------------------- */

/* An XR runtime reads a swapchain image on the device's own queue, behind
 * what the device has handed that queue. Each backend's stand-in here does the
 * same after a flush: a copy of its own into memory the CPU reads, into
 * pixels, waited for. Nothing in it hands the device's work over, so the copy
 * finds the frame only if the flush handed it to the queue first. The image
 * rests SAMPLED. */

#if defined(_WIN32)
enum { MOST_WAIT_MS = 2000 };

static const GUID iid_allocator = {0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}};
static const GUID iid_list = {0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}};
static const GUID iid_resource = {0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}};
static const GUID iid_fence = {0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}};

/* Direct3D 11's context is its queue: the copy and a query behind it go in
 * after the frame and before the flush, which hands them over with it. The
 * query is asked without flushing, for no more than two seconds. */
static bool flushed_on_d3d11(fx_rhi_device *device, uintptr_t image) {
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    ID3D11Device *d3d = (ID3D11Device *)native.device;
    ID3D11DeviceContext *context;
    ID3D11Device_GetImmediateContext(d3d, &context);
    D3D11_TEXTURE2D_DESC desc = {.Width = SIDE, .Height = SIDE, .MipLevels = 1, .ArraySize = 1, .Format = DXGI_FORMAT_R8G8B8A8_UNORM,
                                 .SampleDesc = {1, 0}, .Usage = D3D11_USAGE_STAGING, .CPUAccessFlags = D3D11_CPU_ACCESS_READ};
    D3D11_QUERY_DESC event = {.Query = D3D11_QUERY_EVENT};
    ID3D11Texture2D *landing = NULL;
    ID3D11Query *done = NULL;
    BOOL reached = FALSE;
    bool found = SUCCEEDED(ID3D11Device_CreateTexture2D(d3d, &desc, NULL, &landing)) && SUCCEEDED(ID3D11Device_CreateQuery(d3d, &event, &done));
    if (found) {
        ID3D11DeviceContext_CopyResource(context, (ID3D11Resource *)landing, (ID3D11Resource *)image);
        ID3D11DeviceContext_End(context, (ID3D11Asynchronous *)done);
        found = fx_rhi_flush(device) == FX_RHI_OK;
        for (ULONGLONG until = GetTickCount64() + MOST_WAIT_MS; found && GetTickCount64() < until; Sleep(1))
            if (ID3D11DeviceContext_GetData(context, (ID3D11Asynchronous *)done, &reached, sizeof reached, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK) break;
        found = found && reached;
    }
    D3D11_MAPPED_SUBRESOURCE mapped;
    if (found && (found = SUCCEEDED(ID3D11DeviceContext_Map(context, (ID3D11Resource *)landing, 0, D3D11_MAP_READ, 0, &mapped)))) {
        for (uint32_t row = 0; row < SIDE; row++) memcpy(pixels + row * SIDE * 4, (const uint8_t *)mapped.pData + row * mapped.RowPitch, SIDE * 4);
        ID3D11DeviceContext_Unmap(context, (ID3D11Resource *)landing, 0);
    }
    if (done) ID3D11Query_Release(done);
    if (landing) ID3D11Texture2D_Release(landing);
    ID3D11DeviceContext_Release(context);
    return found;
}

/* Direct3D 12: a list of the test's own, executed on the device's queue after
 * the flush, its fence waited for. Its rows land in the readback buffer one
 * after another, which Direct3D 12 takes only at the pitch it aligns to. */
_Static_assert(SIDE * 4 % D3D12_TEXTURE_DATA_PITCH_ALIGNMENT == 0, "a row of the image is a pitch Direct3D 12 copies at");

static bool flushed_on_d3d12(fx_rhi_device *device, uintptr_t image) {
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    ID3D12Device *d3d = (ID3D12Device *)native.device;
    ID3D12CommandQueue *queue = (ID3D12CommandQueue *)native.queue;
    ID3D12Resource *source = (ID3D12Resource *)image, *landing = NULL;
    ID3D12CommandAllocator *allocator = NULL;
    ID3D12GraphicsCommandList *list = NULL;
    ID3D12Fence *fence = NULL;
    D3D12_HEAP_PROPERTIES readback = {.Type = D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bytes = {.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER, .Width = sizeof pixels, .Height = 1, .DepthOrArraySize = 1,
                                 .MipLevels = 1, .SampleDesc = {1, 0}, .Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    bool found = fx_rhi_flush(device) == FX_RHI_OK &&
                 SUCCEEDED(ID3D12Device_CreateCommandAllocator(d3d, D3D12_COMMAND_LIST_TYPE_DIRECT, &iid_allocator, (void **)&allocator)) &&
                 SUCCEEDED(ID3D12Device_CreateCommandList(d3d, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, NULL, &iid_list, (void **)&list)) &&
                 SUCCEEDED(ID3D12Device_CreateCommittedResource(d3d, &readback, D3D12_HEAP_FLAG_NONE, &bytes, D3D12_RESOURCE_STATE_COPY_DEST, NULL,
                                                                &iid_resource, (void **)&landing)) &&
                 SUCCEEDED(ID3D12Device_CreateFence(d3d, 0, D3D12_FENCE_FLAG_NONE, &iid_fence, (void **)&fence));
    if (found) {
        D3D12_RESOURCE_STATES sampled = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        D3D12_RESOURCE_BARRIER out = {.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                                      .Transition = {source, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, sampled, D3D12_RESOURCE_STATE_COPY_SOURCE}};
        D3D12_RESOURCE_BARRIER back = out;
        back.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE, back.Transition.StateAfter = sampled;
        D3D12_TEXTURE_COPY_LOCATION to = {landing, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                                          .PlacedFootprint = {0, {DXGI_FORMAT_R8G8B8A8_UNORM, SIDE, SIDE, 1, SIDE * 4}}};
        D3D12_TEXTURE_COPY_LOCATION from = {source, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, .SubresourceIndex = 0};
        ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &out);
        ID3D12GraphicsCommandList_CopyTextureRegion(list, &to, 0, 0, 0, &from, NULL);
        ID3D12GraphicsCommandList_ResourceBarrier(list, 1, &back);
        found = SUCCEEDED(ID3D12GraphicsCommandList_Close(list));
    }
    if (found) {
        ID3D12CommandList *lists[1] = {(ID3D12CommandList *)list};
        ID3D12CommandQueue_ExecuteCommandLists(queue, 1, lists);
        found = SUCCEEDED(ID3D12CommandQueue_Signal(queue, fence, 1)) && SUCCEEDED(ID3D12Fence_SetEventOnCompletion(fence, 1, NULL));
    }
    D3D12_RANGE whole = {0, sizeof pixels}, none = {0, 0};
    void *mapped;
    if (found && (found = SUCCEEDED(ID3D12Resource_Map(landing, 0, &whole, &mapped)))) {
        memcpy(pixels, mapped, sizeof pixels);
        ID3D12Resource_Unmap(landing, 0, &none);
    }
    if (fence) ID3D12Fence_Release(fence);
    if (landing) ID3D12Resource_Release(landing);
    if (list) ID3D12GraphicsCommandList_Release(list);
    if (allocator) ID3D12CommandAllocator_Release(allocator);
    return found;
}

/* Why a card stopped, once it has: taken out here on purpose, on the software
 * device, which nobody else draws on. */
static void a_stopped_card_says_why(bool debug) {
    static const GUID iid_device5 = {0x8b4f173b, 0x2fea, 0x4b80, {0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d}};
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D12, .debug = debug, .software = true};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) return;
    a_pass_clears(device);
    FX_CHECK(!strcmp(fx_rhi_device_diagnostics(device), ""));
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    ID3D12Device5 *d3d = NULL;
    if (SUCCEEDED(ID3D12Device_QueryInterface((ID3D12Device *)native.device, &iid_device5, (void **)&d3d))) {
        ID3D12Device5_RemoveDevice(d3d);
        ID3D12Device5_Release(d3d);
        const char *why = fx_rhi_device_diagnostics(device);
        FX_CHECK(strstr(why, "the graphics card stopped: it was taken out") == why);
        FX_CHECK(fx_rhi_device_diagnostics(device) == why && strlen(why) < 1000); /* said once, however often it is asked */
    }
    fx_rhi_device_close(device);
}
#endif

/* Vulkan: the device's own instance, device and queue, with the commands of
 * each loaded for the test's own code beside the device. */
typedef struct vulkan_side {
    fx_vk_instance in;
    fx_vk_device vk;
    VkDevice device;
    VkPhysicalDevice physical;
    VkQueue queue;
    uint32_t family;
} vulkan_side;

static vulkan_side vulkan_of(fx_rhi_device *device) {
    fx_rhi_native_device native;
    uintptr_t instance;
    const void *proc;
    FX_REQUIRE(fx_rhi_device_native(device, &native) && fx_rhi_vulkan_instance(device, &instance, &proc));
    vulkan_side v = {.device = (VkDevice)native.device, .physical = (VkPhysicalDevice)native.physical_device, .queue = (VkQueue)native.queue,
                     .family = native.queue_family};
    FX_REQUIRE(fx_vk_load_instance(&v.in, (PFN_vkGetInstanceProcAddr)proc, (VkInstance)instance, NULL) == VK_SUCCESS);
    FX_REQUIRE(fx_vk_load_device(&v.vk, v.in.getDeviceProcAddr, v.device, NULL) == VK_SUCCESS);
    return v;
}

/* Memory of a kind the requirements allow, with what is wanted of it; false where there is none. */
static bool memory_of(const vulkan_side *v, VkMemoryRequirements needs, VkMemoryPropertyFlags wanted, VkDeviceMemory *out) {
    VkPhysicalDeviceMemoryProperties kinds;
    v->in.getPhysicalDeviceMemoryProperties(v->physical, &kinds);
    uint32_t kind = 0;
    while (kind < kinds.memoryTypeCount && !((needs.memoryTypeBits >> kind & 1) && (kinds.memoryTypes[kind].propertyFlags & wanted) == wanted)) kind++;
    VkMemoryAllocateInfo memory_info = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = needs.size, .memoryTypeIndex = kind};
    return kind < kinds.memoryTypeCount && !v->vk.allocateMemory(v->device, &memory_info, NULL, out);
}

/* A command buffer of the test's own, from a pool of its own on the device's
 * queue family, begun; false, with nothing left made, where it cannot be. */
static bool begun(const vulkan_side *v, VkCommandPool *pool, VkCommandBuffer *commands) {
    VkCommandPoolCreateInfo pool_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = v->family};
    if (v->vk.createCommandPool(v->device, &pool_info, NULL, pool)) return false;
    VkCommandBufferAllocateInfo commands_info = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = *pool,
                                                 .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (!v->vk.allocateCommandBuffers(v->device, &commands_info, commands) && !v->vk.beginCommandBuffer(*commands, &begin)) return true;
    v->vk.destroyCommandPool(v->device, *pool, NULL);
    return false;
}

/* Ended, submitted to the device's queue behind what the device handed it,
 * and waited for; the pool goes with it. */
static bool ran(const vulkan_side *v, VkCommandPool pool, VkCommandBuffer commands) {
    VkFenceCreateInfo fence_info = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &commands};
    VkFence fence = VK_NULL_HANDLE;
    bool done = !v->vk.endCommandBuffer(commands) && !v->vk.createFence(v->device, &fence_info, NULL, &fence) &&
                !v->vk.queueSubmit(v->queue, 1, &submit, fence) && !v->vk.waitForFences(v->device, 1, &fence, VK_TRUE, UINT64_MAX);
    v->vk.destroyFence(v->device, fence, NULL);
    v->vk.destroyCommandPool(v->device, pool, NULL);
    return done;
}

/* What the device's queue finds in an image waiting in a layout: a copy of
 * the test's own into memory the CPU reads, into pixels, the image back
 * where it waits after. Its commands are recorded only into a command
 * buffer that began. */
static bool found_on_vulkan(const vulkan_side *v, VkImage image, VkImageLayout rest) {
    VkBufferCreateInfo buffer_info = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sizeof pixels, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer landing = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkMemoryRequirements needs = {0};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commands = NULL;
    bool found = !v->vk.createBuffer(v->device, &buffer_info, NULL, &landing);
    if (found) v->vk.getBufferMemoryRequirements(v->device, landing, &needs);
    found = found && memory_of(v, needs, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memory) &&
            !v->vk.bindBufferMemory(v->device, landing, memory, 0) && begun(v, &pool, &commands);
    if (found) {
        VkImageMemoryBarrier out = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                    .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT, .oldLayout = rest, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = image,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkImageMemoryBarrier back = out;
        back.srcAccessMask = 0, back.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        back.oldLayout = out.newLayout, back.newLayout = rest;
        VkBufferMemoryBarrier seen = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                      .dstAccessMask = VK_ACCESS_HOST_READ_BIT, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .buffer = landing, .size = VK_WHOLE_SIZE};
        VkBufferImageCopy copy = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {SIDE, SIDE, 1}};
        v->vk.cmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &out);
        v->vk.cmdCopyImageToBuffer(commands, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, landing, 1, &copy);
        v->vk.cmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1,
                                 &seen, 1, &back);
        found = ran(v, pool, commands);
    }
    void *mapped;
    if (found && (found = !v->vk.mapMemory(v->device, memory, 0, VK_WHOLE_SIZE, 0, &mapped))) {
        memcpy(pixels, mapped, sizeof pixels);
        v->vk.unmapMemory(v->device, memory);
    }
    v->vk.destroyBuffer(v->device, landing, NULL);
    v->vk.freeMemory(v->device, memory, NULL);
    return found;
}

/* Vulkan: that copy, after the flush. */
static bool flushed_on_vulkan(fx_rhi_device *device, uintptr_t image) {
    vulkan_side v = vulkan_of(device);
    return fx_rhi_flush(device) == FX_RHI_OK && found_on_vulkan(&v, (VkImage)image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

/* The device flushed, and what a runtime sharing its queue then finds in the image, in pixels. */
static bool flushed_and_found(fx_rhi_device *device, uintptr_t image) {
    switch (fx_rhi_device_backend(device)) {
#if defined(_WIN32)
    case FX_RHI_D3D11: return flushed_on_d3d11(device, image);
    case FX_RHI_D3D12: return flushed_on_d3d12(device, image);
#endif
    case FX_RHI_VULKAN: return flushed_on_vulkan(device, image);
    default: return false;
    }
}

static bool cleared(fx_rhi_device *device, fx_rhi_texture t, float r, float g, float b) {
    fx_rhi_pass_desc pass = clear_to(t, r, g, b);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    return submitted(device);
}

/* A frame drawn into a wrapped image reaches the GPU's queue when the device
 * is flushed, with no present and no read: the runtime's copy finds it red,
 * not the blue every earlier submit left. The image is handed back as it
 * came, so on Direct3D 12 the runtime's own list finds it where it says and
 * the debug layer finds nothing wrong. A flush with nothing open is OK, and a
 * frame after it goes through. */
static void flushing_hands_the_work_over(fx_rhi_device *device) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM,
                                 .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture own = made(device, &shape), wrapped = wrap(device, own, shape, FX_RHI_OUTSIDE_SAMPLED);
    uintptr_t image = fx_rhi_texture_native(device, own);
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    FX_CHECK(cleared(device, wrapped, 0, 0, 1));
    FX_REQUIRE(read(device, own, 0)); /* waits: everything so far is done */
    FX_CHECK(cleared(device, wrapped, 1, 0, 0));
    bool found = flushed_and_found(device, image);
    rgba centre = at(SIDE / 2, SIDE / 2, SIDE);
    if (found && !is(centre, 255, 0, 0))
        fprintf(stderr, "flush: %s's queue found %d %d %d, not the frame\n", fx_rhi_device_info(device).name, centre.r, centre.g, centre.b);
    FX_CHECK(found && is(centre, 255, 0, 0));
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    FX_CHECK(cleared(device, wrapped, 0, 1, 0));
    FX_REQUIRE(read(device, own, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 255, 0));
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
    fx_rhi_destroy_texture(device, wrapped);
    fx_rhi_destroy_texture(device, own);
}

/* An image of the test's own on the device's Vulkan device, as an XR runtime
 * makes a swapchain's: RGBA8, SIDE square, one level, in memory of its own,
 * moved to where it rests before the device is given it. */
typedef struct outside_image {
    VkImage image;
    VkDeviceMemory memory;
} outside_image;

static outside_image outside_image_of(const vulkan_side *v, VkImageUsageFlags usage, VkImageLayout rest) {
    VkImageCreateInfo image_info = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
                                    .extent = {SIDE, SIDE, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                    .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    outside_image made = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkMemoryRequirements needs;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer commands = NULL;
    FX_REQUIRE(!v->vk.createImage(v->device, &image_info, NULL, &made.image));
    v->vk.getImageMemoryRequirements(v->device, made.image, &needs);
    FX_REQUIRE(memory_of(v, needs, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &made.memory) || memory_of(v, needs, 0, &made.memory));
    FX_REQUIRE(!v->vk.bindImageMemory(v->device, made.image, made.memory, 0) && begun(v, &pool, &commands));
    VkImageMemoryBarrier move = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                                 .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = rest, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = made.image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    v->vk.cmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &move);
    FX_REQUIRE(ran(v, pool, commands));
    return made;
}

static void outside_image_dropped(const vulkan_side *v, outside_image made) {
    v->vk.destroyImage(v->device, made.image, NULL);
    v->vk.freeMemory(v->device, made.memory, NULL);
}

/* An XR runtime may destroy its swapchain once the wrapper of its image is
 * gone, and OpenXR wants the work that used it done by then: on Vulkan,
 * destroying the wrapper alone hands what was drawn into it to the queue and
 * waits for the GPU. The image is the test's own, resting as a render target:
 * cleared blue and read back, which waits, then cleared red and the wrapper
 * destroyed with no flush, present or read that waits. The test's own copy on
 * the device's queue finds it red, the image goes at once, and a frame after
 * goes through. */
static void destroying_a_wrapper_hands_the_work_over(fx_rhi_device *device) {
    vulkan_side v = vulkan_of(device);
    outside_image made = outside_image_of(&v, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture wrapped = wrap_image(device, (uintptr_t)made.image, shape, FX_RHI_OUTSIDE_RENDER_TARGET);
    FX_CHECK(cleared(device, wrapped, 0, 0, 1));
    FX_REQUIRE(read(device, wrapped, 0)); /* waits: everything so far is done */
    FX_CHECK(cleared(device, wrapped, 1, 0, 0));
    fx_rhi_destroy_texture(device, wrapped);
    bool found = found_on_vulkan(&v, made.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    rgba centre = at(SIDE / 2, SIDE / 2, SIDE);
    bool handed = found && is(centre, 255, 0, 0);
    if (!handed) {
        fprintf(stderr, "destroy: the queue found %d %d %d, not the frame\n", centre.r, centre.g, centre.b);
        /* The device may still draw into the image: it is kept until the queue is idle. */
        fx_rhi_flush(device);
        v.vk.queueWaitIdle(v.queue);
    }
    FX_CHECK(handed);
    outside_image_dropped(&v, made);
    fx_rhi_texture canvas = target(device, 1, 1);
    FX_CHECK(cleared(device, canvas, 0, 1, 0));
    FX_REQUIRE(read(device, canvas, 0));
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 255, 0));
    fx_rhi_destroy_texture(device, canvas);
}

/* An image that rests as a render target, cleared by a pass and opened to
 * storage in the same submit: the barrier waits for the pass's writes before
 * it moves the image to the general layout, and ramp writes over a corner of
 * what the pass cleared. The image is the test's own. A barrier that did not
 * wait for the pass would race it, and that race shows only under Vulkan's
 * synchronization validation, which is not installed on this machine: this
 * test runs the path, not the race. */
static void a_drawn_outside_target_opens_to_storage(fx_rhi_device *device) {
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    if (!(caps->features & FX_RHI_FEATURE_COMPUTE) || !caps->limits.max_storage_textures || !(caps->formats[FX_RHI_RGBA8_UNORM].flags & FX_RHI_FORMAT_STORAGE))
        return;
    vulkan_side v = vulkan_of(device);
    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    outside_image made = outside_image_of(&v, usage, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_STORAGE};
    fx_rhi_texture wrapped = wrap_image(device, (uintptr_t)made.image, shape, FX_RHI_OUTSIDE_RENDER_TARGET);
    fx_rhi_shader_desc stages = {.spirv = {.compute = (const uint32_t *)(const void *)ramp_spv, .compute_count = sizeof ramp_spv / 4}};
    fx_rhi_shader shader;
    fx_rhi_pipeline ramp;
    FX_REQUIRE(fx_rhi_create_shader(device, &stages, &shader) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &ramp) == FX_RHI_OK);
    fx_rhi_pass_desc pass = clear_to(wrapped, 0, 0, 1);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_barrier_texture(device, wrapped, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, ramp);
    fx_rhi_cmd_set_storage_texture(device, 0, wrapped, 0);
    fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
    FX_CHECK(submitted(device));
    FX_REQUIRE(read(device, wrapped, 0));
    rgba across = at(RAMP - 1, 0, SIDE), down = at(0, RAMP - 1, SIDE);
    FX_CHECK(across.r == 255 && across.g == 0 && (across.b == 127 || across.b == 128) && across.a == 255);
    FX_CHECK(down.r == 0 && down.g == 255 && (down.b == 127 || down.b == 128) && down.a == 255);
    FX_CHECK(is(at(RAMP, RAMP, SIDE), 0, 0, 255) && is(at(SIDE - 1, SIDE - 1, SIDE), 0, 0, 255));
    fx_rhi_destroy_pipeline(device, ramp);
    fx_rhi_destroy_shader(device, shader);
    fx_rhi_destroy_texture(device, wrapped);
    outside_image_dropped(&v, made);
}

/* The LUID of the card a device opened by preference runs on; false where there is none to say. */
static bool luid_of(fx_rhi_backend backend, fx_rhi_adapter adapter, uint64_t *luid) {
    fx_rhi_device_desc desc = {.backend = backend, .debug = true, .adapter = adapter};
    fx_rhi_device *device;
    fx_rhi_native_device native;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) return false;
    bool known = fx_rhi_device_native(device, &native) && native.adapter_luid != 0;
    *luid = native.adapter_luid;
    fx_rhi_device_close(device);
    return known;
}

static uint64_t luid_when_opened_by(fx_rhi_backend backend, fx_rhi_adapter adapter, uint64_t luid) {
    fx_rhi_device_desc desc = {.backend = backend, .debug = true, .adapter = adapter, .adapter_luid = luid};
    fx_rhi_device *device;
    fx_rhi_native_device native = {0};
    FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    fx_rhi_device_close(device);
    return native.adapter_luid;
}

static void the_luid_opens_the_card(fx_rhi_backend backend) {
    uint64_t luid;
    if (!luid_of(backend, FX_RHI_ADAPTER_HIGH_PERFORMANCE, &luid)) {
        printf("gpu: backend %d says no LUID, the LUID checks passed over\n", (int)backend);
        return;
    }
    FX_CHECK(luid_when_opened_by(backend, FX_RHI_ADAPTER_HIGH_PERFORMANCE, luid) == luid);
    fx_rhi_device_desc nobody = {.backend = backend, .debug = true, .adapter_luid = UINT64_MAX};
    fx_rhi_device *device;
    FX_CHECK(fx_rhi_device_open(&nobody, &device) == FX_RHI_NO_DEVICE);
}

/* Asked for the card that saves power, and told the other's LUID, a device is on the other. */
static void the_luid_wins(fx_rhi_backend backend) {
    uint64_t low_power, high_performance;
    if (!luid_of(backend, FX_RHI_ADAPTER_LOW_POWER, &low_power) || !luid_of(backend, FX_RHI_ADAPTER_HIGH_PERFORMANCE, &high_performance)) {
        printf("gpu: backend %d says no LUID, the LUID that wins passed over\n", (int)backend);
        return;
    }
    if (low_power == high_performance) {
        printf("gpu: backend %d has one card here, the LUID that wins passed over\n", (int)backend);
        return;
    }
    FX_CHECK(luid_when_opened_by(backend, FX_RHI_ADAPTER_HIGH_PERFORMANCE, low_power) == low_power);
    FX_CHECK(luid_when_opened_by(backend, FX_RHI_ADAPTER_LOW_POWER, high_performance) == high_performance);
    printf("gpu: backend %d opened on card %llx and %llx by LUID against the adapter asked for\n", (int)backend, (unsigned long long)low_power,
           (unsigned long long)high_performance);
}

/* A stand-in for an XR runtime's Vulkan hooks, given the loader's vkGetInstanceProcAddr: it makes the instance and the device with
 * Vulkan's own calls, names the first card that is not a CPU, and counts what it was asked and whether the instance asked for
 * VK_KHR_surface. */
typedef struct instance_create_info {
    int32_t type;
    const void *next;
    uint32_t flags;
    const void *application;
    uint32_t layer_count;
    const char *const *layers;
    uint32_t extension_count;
    const char *const *extensions;
} instance_create_info;
typedef int32_t (*create_instance_fn)(const instance_create_info *info, const void *allocator, uintptr_t *instance);
typedef int32_t (*list_devices_fn)(uintptr_t instance, uint32_t *count, uintptr_t *devices);
typedef void (*device_properties_fn)(uintptr_t physical_device, void *properties);
typedef int32_t (*create_device_fn)(uintptr_t physical_device, const void *info, const void *allocator, uintptr_t *device);
enum { VULKAN_DEVICE_TYPE_CPU = 4, VULKAN_DEVICE_TYPE_OFFSET = 16, VULKAN_PROPERTIES_BYTES = 1024, VULKAN_INITIALIZATION_FAILED = -3 };

typedef struct hook_log {
    int instances, physical_devices, devices;
    bool asked_for_surface;
    uintptr_t instance, physical_device;
    const void *proc; /* the loader's vkGetInstanceProcAddr, kept from the instance's hook */
    int32_t device_result;
    bool makes_no_device; /* the device's hook says VK_SUCCESS and leaves the device 0 */
} hook_log;

static int32_t hook_create_instance(void *context, const void *proc, const void *info, uintptr_t *instance) {
    hook_log *log = context;
    const instance_create_info *ci = info;
    log->instances++;
    log->proc = proc;
    for (uint32_t i = 0; i < ci->extension_count; i++)
        if (!strcmp(ci->extensions[i], "VK_KHR_surface")) log->asked_for_surface = true;
    create_instance_fn create = (create_instance_fn)((get_proc)proc)(0, "vkCreateInstance");
    int32_t result = create(ci, NULL, instance);
    log->instance = *instance;
    return result;
}

static int32_t hook_physical_device(void *context, uintptr_t instance, uintptr_t *physical_device) {
    hook_log *log = context;
    log->physical_devices++;
    list_devices_fn list = (list_devices_fn)((get_proc)log->proc)(instance, "vkEnumeratePhysicalDevices");
    device_properties_fn properties = (device_properties_fn)((get_proc)log->proc)(instance, "vkGetPhysicalDeviceProperties");
    uintptr_t devices[MOST_FAMILIES];
    uint32_t count = MOST_FAMILIES;
    if (list(instance, &count, devices) < 0) return VULKAN_INITIALIZATION_FAILED;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t bytes[VULKAN_PROPERTIES_BYTES];
        properties(devices[i], bytes);
        uint32_t type;
        memcpy(&type, bytes + VULKAN_DEVICE_TYPE_OFFSET, sizeof type);
        if (type == VULKAN_DEVICE_TYPE_CPU) continue;
        *physical_device = log->physical_device = devices[i];
        return 0;
    }
    return VULKAN_INITIALIZATION_FAILED;
}

static int32_t hook_create_device(void *context, const void *proc, uintptr_t physical_device, const void *info, uintptr_t *device) {
    hook_log *log = context;
    log->devices++;
    if (log->device_result || log->makes_no_device) return log->device_result;
    create_device_fn create = (create_device_fn)((get_proc)proc)(log->instance, "vkCreateDevice");
    return create ? create(physical_device, info, NULL, device) : VULKAN_INITIALIZATION_FAILED;
}

static void vulkan_through_hooks(void) {
    if (!fx_rhi_vulkan_loader_available()) {
        printf("gpu: no Vulkan loader here, vulkan through hooks passed over\n");
        return;
    }
    hook_log log = {0};
    fx_rhi_vulkan_hooks hooks = {&log, hook_create_instance, hook_physical_device, hook_create_device};
    fx_rhi_device_desc desc = {.backend = FX_RHI_VULKAN, .debug = true, .vulkan = &hooks};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
        printf("gpu: no Vulkan device through hooks here, passed over\n");
        return;
    }
    FX_CHECK(log.instances == 1 && log.physical_devices == 1 && log.devices == 1);
    FX_CHECK(log.asked_for_surface);
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(device, &native));
    FX_CHECK(native.physical_device == log.physical_device);
    a_pass_clears(device);
    fx_rhi_device_close(device);
    /* A device the hook cannot make is NO_DEVICE, and the instance it made is destroyed with the half-open device. */
    hook_log refused = {.device_result = VULKAN_INITIALIZATION_FAILED};
    hooks.context = &refused;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_NO_DEVICE);
    FX_CHECK(refused.instances == 1 && refused.devices == 1);
    /* So is one the hook says it made and did not hand back. */
    hook_log nothing = {.makes_no_device = true};
    hooks.context = &nothing;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_NO_DEVICE);
    FX_CHECK(nothing.instances == 1 && nothing.devices == 1);
    printf("gpu: vulkan through hooks on card %llx\n", (unsigned long long)log.physical_device);
}

/* How full the card is, and that a large texture of this program's leaves less of it. */
static void the_card_says_how_full_it_is(fx_rhi_device *device) {
    enum { LARGE_SIDE = 4096, LARGE_KIB = LARGE_SIDE * LARGE_SIDE / 1024 * 8 };
    fx_rhi_memory before, with;
    FX_REQUIRE(fx_rhi_device_memory(device, &before));
    FX_CHECK(before.total_kib > 64 * 1024 && before.available_kib > 0 && before.available_kib <= before.total_kib);
    fx_rhi_texture_desc shape = {.format = FX_RHI_RGBA16_FLOAT, .width = LARGE_SIDE, .height = LARGE_SIDE, .usage = FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture large = made(device, &shape);
    FX_CHECK(cleared(device, large, 1, 0, 0) && fx_rhi_flush(device) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_device_memory(device, &with));
    printf("gpu: %llu of %llu MB are free, %llu with a texture of %d MB\n", (unsigned long long)before.available_kib / 1024,
           (unsigned long long)before.total_kib / 1024, (unsigned long long)with.available_kib / 1024, LARGE_KIB / 1024);
    FX_CHECK(with.available_kib + LARGE_KIB / 2 < before.available_kib);
    fx_rhi_destroy_texture(device, large);
}

/* ---- Shared with another program ---------------------------------------- */

#if defined(_WIN32)
enum { SHARED_PATIENCE_MS = 5000, SHARED_TURNS = 24 };

/* Whether the fence gets as far as value, as a device sees it. */
static bool gets_to(fx_rhi_device *device, fx_rhi_shared_fence fence, uint64_t value) {
    for (int waited = 0; waited < SHARED_PATIENCE_MS; waited++) {
        if (fx_rhi_shared_fence_value(device, fence) >= value) return fx_rhi_shared_fence_value(device, fence) != UINT64_MAX;
        Sleep(1);
    }
    return false;
}

static bool shows(fx_rhi_device *device, fx_rhi_texture t, uint8_t r, uint8_t g, uint8_t b) {
    return read(device, t, 0) && is(at(0, 0, SIDE), r, g, b) && is(at(SIDE / 2, SIDE / 2, SIDE), r, g, b) && is(at(SIDE - 1, SIDE - 1, SIDE), r, g, b);
}

/* One device's picture opened by another on the same card, as a game's window
 * is by the program that shows it: each draws in turn, says so by the fence,
 * and the other finds it, its handles closed long since. */
static void a_picture_goes_between(fx_rhi_device *maker, fx_rhi_device *opener, uint32_t usage) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = usage};
    uintptr_t picture_handle, fence_handle;
    fx_rhi_texture own, theirs;
    fx_rhi_shared_fence fence, their_fence;
    FX_REQUIRE(fx_rhi_create_shared_texture(maker, &shape, &own, &picture_handle) == FX_RHI_OK && picture_handle);
    FX_REQUIRE(fx_rhi_create_shared_fence(maker, &fence, &fence_handle) == FX_RHI_OK && fence_handle);
    fx_rhi_result opened = fx_rhi_open_shared_texture(opener, picture_handle, &shape, &theirs);
    if (opened) fprintf(stderr, "open_shared_texture: %s\n", fx_rhi_device_diagnostics(opener));
    FX_REQUIRE(opened == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_open_shared_fence(opener, fence_handle, &their_fence) == FX_RHI_OK);
    fx_rhi_texture none = {0};
    fx_rhi_shared_fence no_fence = {0};
    fx_rhi_backend opened_by = fx_rhi_device_backend(opener);
    if (opened_by != FX_RHI_VULKAN) { /* a driver of Vulkan's may take any handle for what it is told it is */
        fx_rhi_texture_desc larger = shape;
        larger.width *= 2;
        FX_CHECK(fx_rhi_open_shared_texture(opener, picture_handle, &larger, &none) == FX_RHI_INVALID_ARGUMENT && !none.bits);
        fx_rhi_texture_desc other = shape;
        other.format = FX_RHI_BGRA8_UNORM;
        FX_CHECK(fx_rhi_open_shared_texture(opener, picture_handle, &other, &none) == FX_RHI_INVALID_ARGUMENT);
        FX_CHECK(fx_rhi_open_shared_texture(opener, fence_handle, &shape, &none) == FX_RHI_FAILED);
        FX_CHECK(fx_rhi_open_shared_fence(opener, picture_handle, &no_fence) == FX_RHI_FAILED && !no_fence.bits);
    }
    CloseHandle((HANDLE)picture_handle);
    CloseHandle((HANDLE)fence_handle);
    FX_CHECK(fx_rhi_shared_fence_value(opener, their_fence) == 0);
    bool goes = true;
    for (uint64_t turn = 1; goes && turn < SHARED_TURNS; turn += 2) {
        uint8_t shade = (uint8_t)(turn * 10);
        goes = cleared(opener, theirs, shade / 255.0f, 0, 1) && fx_rhi_signal_shared_fence(opener, their_fence, turn) == FX_RHI_OK &&
               gets_to(maker, fence, turn) && shows(maker, own, shade, 0, 255) &&
               cleared(maker, own, 0, shade / 255.0f, 0) && fx_rhi_signal_shared_fence(maker, fence, turn + 1) == FX_RHI_OK &&
               gets_to(opener, their_fence, turn + 1) && shows(opener, theirs, 0, shade, 0);
        if (!goes) fprintf(stderr, "turn %d: maker says %s; opener says %s\n", (int)turn, fx_rhi_device_diagnostics(maker), fx_rhi_device_diagnostics(opener));
    }
    FX_CHECK(goes);
    FX_CHECK(fx_rhi_signal_shared_fence(maker, fence, SHARED_TURNS) == FX_RHI_INVALID_ARGUMENT); /* not twice */
    /* The other's picture outlives its maker's, and is destroyed in the middle of its work. */
    fx_rhi_destroy_texture(maker, own);
    FX_CHECK(cleared(opener, theirs, 1, 0, 0) && shows(opener, theirs, 255, 0, 0));
    FX_CHECK(cleared(opener, theirs, 0, 0, 0) && fx_rhi_signal_shared_fence(opener, their_fence, SHARED_TURNS + 1) == FX_RHI_OK);
    fx_rhi_destroy_texture(opener, theirs);
    fx_rhi_destroy_shared_fence(opener, their_fence);
    FX_CHECK(gets_to(maker, fence, SHARED_TURNS + 1));
    fx_rhi_destroy_shared_fence(maker, fence);
}

/* What one draws with a shader the other samples, both where shaders read it. */
static void a_shared_picture_is_drawn(fx_rhi_device *maker, fx_rhi_device *opener) {
    fx_rhi_texture_desc shape = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM};
    uintptr_t handle;
    fx_rhi_texture own, theirs;
    FX_REQUIRE(fx_rhi_create_shared_texture(maker, &shape, &own, &handle) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_open_shared_texture(opener, handle, &shape, &theirs) == FX_RHI_OK);
    CloseHandle((HANDLE)handle);
    triangle drawn = triangle_for(opener, 1, false);
    fx_rhi_pass_desc pass = clear_to(theirs, 0, 0, 1);
    fx_rhi_begin(opener);
    fx_rhi_cmd_begin_pass(opener, &pass);
    draw_triangle(opener, &drawn);
    fx_rhi_cmd_end_pass(opener);
    FX_CHECK(submitted(opener));
    FX_CHECK(read(opener, theirs, 0) && read(maker, own, 0)); /* reading waits, so the maker finds it done */
    FX_CHECK(is(at(SIDE / 2, SIDE / 2, SIDE), 0, 255, 0) && is(at(0, 0, SIDE), 0, 0, 255));
    drop_triangle(opener, &drawn);
    fx_rhi_destroy_texture(maker, own);
    fx_rhi_destroy_texture(opener, theirs);
}

/* A device that stops says so as it signals, and whoever asks sees that
 * nothing will come any more. In one program all devices on a card are one to
 * Direct3D 12, so this is the software one, and the maker's last. */
static void a_stopped_sharer_is_seen(fx_rhi_device *device) {
    static const GUID iid_device5 = {0x8b4f173b, 0x2fea, 0x4b80, {0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d}};
    fx_rhi_shared_fence fence;
    FX_REQUIRE(fx_rhi_create_shared_fence(device, &fence, NULL) == FX_RHI_OK);
    FX_CHECK(fx_rhi_signal_shared_fence(device, fence, 1) == FX_RHI_OK && gets_to(device, fence, 1));
    fx_rhi_native_device native;
    ID3D12Device5 *d3d = NULL;
    if (fx_rhi_device_native(device, &native) && SUCCEEDED(ID3D12Device_QueryInterface((ID3D12Device *)native.device, &iid_device5, (void **)&d3d))) {
        ID3D12Device5_RemoveDevice(d3d);
        ID3D12Device5_Release(d3d);
        FX_CHECK(fx_rhi_signal_shared_fence(device, fence, 2) == FX_RHI_DEVICE_LOST);
        FX_CHECK(fx_rhi_shared_fence_value(device, fence) == UINT64_MAX);
    }
    fx_rhi_destroy_shared_fence(device, fence);
}

static void pictures_are_shared(bool software) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_D3D12, .debug = true, .software = software};
    fx_rhi_device *maker;
    if (fx_rhi_device_open(&desc, &maker) != FX_RHI_OK) return;
    FX_CHECK(fx_rhi_device_caps(maker)->features & FX_RHI_FEATURE_MAKES_SHARED);
    fx_rhi_native_device native;
    FX_REQUIRE(fx_rhi_device_native(maker, &native));
    fx_rhi_shared_fence alone;
    FX_CHECK(fx_rhi_create_shared_fence(maker, &alone, NULL) == FX_RHI_OK && fx_rhi_signal_shared_fence(maker, alone, 7) == FX_RHI_OK && gets_to(maker, alone, 7));
    static const fx_rhi_backend openers[] = {FX_RHI_D3D12, FX_RHI_D3D11, FX_RHI_VULKAN};
    for (size_t i = 0; i < sizeof openers / sizeof *openers; i++) {
        fx_rhi_device_desc other = {.backend = openers[i], .debug = true, .software = software, .adapter_luid = software ? 0 : native.adapter_luid};
        fx_rhi_device *opener;
        if (fx_rhi_device_open(&other, &opener) != FX_RHI_OK) continue;
        bool opens = fx_rhi_device_caps(opener)->features & FX_RHI_FEATURE_OPENS_SHARED;
        printf("gpu: %s %s Direct3D 12's pictures%s\n", fx_rhi_device_info(opener).name, opens ? "opens" : "does not open", software ? ", in software" : "");
        if (opens) {
            a_picture_goes_between(maker, opener, 0);
            a_picture_goes_between(maker, opener, FX_RHI_USAGE_RENDER_TARGET);
            a_shared_picture_is_drawn(maker, opener);
        }
        fx_rhi_device_close(opener);
        FX_CHECK(fx_rhi_shared_fence_value(maker, alone) == 7);
    }
    if (software) a_stopped_sharer_is_seen(maker);
    fx_rhi_device_close(maker); /* and the fence with it */
}
#endif

static void on(fx_rhi_backend backend, const fx_rhi_gl_hooks *gl, bool software) {
    fx_rhi_device_desc desc = {.backend = backend, .gl = gl, .debug = true, .software = software};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
        printf("gpu: no %d device here, passed over\n", (int)backend);
        return;
    }
    printf("gpu: %s on %s\n", fx_rhi_device_info(device).name, fx_rhi_device_info(device).renderer);
    a_pass_clears(device);
    stores_are_made_in_steps(device);
    a_draw_lands_where_the_viewport_says(device);
    if (backend != FX_RHI_GL) a_uniform_slot_of_nobody_is_zero(device);
    a_write_reads_back_as_given(device);
    many_writes_land_as_given(device);
    a_multisampled_pass_resolves(device);
    a_chain_of_levels_is_made(device);
    the_gpu_clock_marks(device);
    the_gpu_clock_says_whose_marks(device);
    if (has_native_handles(backend)) {
        the_device_names_its_handles(device, backend);
        formats_have_native_names(device, backend);
        a_wrapped_image_is_drawn_into(device);
        a_wrapped_target_hands_back(device);
        a_wrapped_depth_keeps_its_depth(device, FX_RHI_USAGE_RENDER_TARGET);
        a_wrapped_depth_keeps_its_depth(device, 0);
        a_barrier_hands_back(device);
        a_texture_attached_twice_ends_at_rest(device);
        an_outside_target_is_never_sampled(device);
        if (backend != FX_RHI_VULKAN) a_wrong_shape_is_refused(device);
        flushing_hands_the_work_over(device);
        if (!software) the_card_says_how_full_it_is(device);
    }
    if (backend == FX_RHI_VULKAN) {
        destroying_a_wrapper_hands_the_work_over(device);
        a_drawn_outside_target_opens_to_storage(device);
    }
#if defined(_WIN32)
    if (backend != FX_RHI_GL) a_surface_presents_and_resizes(device);
#endif
    fx_rhi_device_close(device);
    if (has_native_handles(backend)) closing_leaves_the_image(backend, software);
    if (has_native_handles(backend) && !software) {
        the_luid_opens_the_card(backend);
        the_luid_wins(backend);
    }
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); /* what ran is known when a driver crashes */
    rhi_gl_window window;
    if (rhi_gl_window_open(&window, SIDE, false)) {
        on(FX_RHI_GL, &window.hooks, false);
        rhi_gl_window_close(&window);
    } else {
        printf("gpu: no OpenGL context here, passed over\n");
    }
    on(FX_RHI_D3D11, NULL, false);
    on(FX_RHI_D3D11, NULL, true); /* WARP */
    on(FX_RHI_D3D12, NULL, false);
    on(FX_RHI_D3D12, NULL, true);
    on(FX_RHI_VULKAN, NULL, false);
    on(FX_RHI_VULKAN, NULL, true); /* a CPU device: lavapipe, SwiftShader */
    vulkan_through_hooks();
#if defined(_WIN32)
    hlsl_is_kept_and_found(false);
    hlsl_is_kept_and_found(true);
    hlsl_compiled_ahead_is_found(false);
    hlsl_compiled_ahead_is_found(true);
    a_flush_keeps_the_pipeline_cache(FX_RHI_D3D12);
    a_flush_keeps_the_pipeline_cache(FX_RHI_VULKAN);
    pictures_are_shared(false);
    pictures_are_shared(true);
    a_stopped_card_says_why(false);
    a_stopped_card_says_why(true);
#endif
    return fx_test_result("fluxion_rhi on the GPU");
}
