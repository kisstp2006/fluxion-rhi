/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What a device does beyond drawing, on each backend and card this machine
 * has: dispatches and storage, indirect and mesh draws, bindless tables, the
 * compute queue, shading rates from a picture, the pipeline cache and HDR
 * surfaces, each read back where the caps say the device has it, and refused
 * as FX_RHI_UNSUPPORTED where they say it has not. The shaders are the files
 * in Data/Base/Shaders/Tests, their SPIR-V and DXIL built by
 * Tools/Shaders/compile-test-shaders.ps1. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fluxion_rhi.h"
#include "fluxion_test.h"
#include "rhi_d3d12_messages.h"
#include "rhi_gl_window.h"

enum {
    SIDE = 64,                       /* the targets drawn into */
    COLUMNS = 4,                     /* columns-vertex's and columns-mesh's, across SIDE */
    COLUMN_WIDTH = SIDE / COLUMNS,
    GROUP = 64,                      /* the threads of fill's and scale's workgroups */
    RAMP = 16,                       /* ramp's and texel's level, 8x8 groups of it */
    RAMP_GROUPS = RAMP / 8,
    BIAS = 7,                        /* fill's uniform */
    WHITE = 0xFF,
};

static const char fill_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/fill.hlsl"
    , 0};
static _Alignas(4) const unsigned char fill_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/fill.spv"
};
static const unsigned char fill_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/fill.dxil"
};
static const char scale_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/scale.hlsl"
    , 0};
static _Alignas(4) const unsigned char scale_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/scale.spv"
};
static const char arguments_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/arguments.hlsl"
    , 0};
static _Alignas(4) const unsigned char arguments_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/arguments.spv"
};
static const char ramp_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/ramp.hlsl"
    , 0};
static _Alignas(4) const unsigned char ramp_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/ramp.spv"
};
static const char texel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/texel.hlsl"
    , 0};
static _Alignas(4) const unsigned char texel_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/texel.spv"
};
static const char position_vertex_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/position-vertex.hlsl"
    , 0};
static _Alignas(4) const unsigned char position_vertex_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/position-vertex.spv"
};
static const char fullscreen_vertex_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/fullscreen-vertex.hlsl"
    , 0};
static _Alignas(4) const unsigned char fullscreen_vertex_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/fullscreen-vertex.spv"
};
static const char white_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/white-pixel.hlsl"
    , 0};
static _Alignas(4) const unsigned char white_pixel_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/white-pixel.spv"
};
static const unsigned char white_pixel_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/white-pixel.dxil"
};
static const char count_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/count-pixel.hlsl"
    , 0};
static _Alignas(4) const unsigned char count_pixel_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/count-pixel.spv"
};
static const unsigned char count_pixel_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/count-pixel.dxil"
};
static const char bindless_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/bindless-pixel.hlsl"
    , 0};
static _Alignas(4) const unsigned char bindless_pixel_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/bindless-pixel.spv"
};
static _Alignas(4) const unsigned char columns_mesh_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-mesh.spv"
};
static const unsigned char columns_mesh_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-mesh.dxil"
};
static _Alignas(4) const unsigned char columns_task_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-task.spv"
};
static const unsigned char columns_task_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-task.dxil"
};
static _Alignas(4) const unsigned char columns_mesh_task_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-mesh-task.spv"
};
static const unsigned char columns_mesh_task_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/columns-mesh-task.dxil"
};

static const char coarse_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/coarse-pixel.hlsl"
    , 0};
static const char rates_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/rates.hlsl"
    , 0};
static const char slope_vertex_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/slope-vertex.hlsl"
    , 0};
static const unsigned char rated_vertex_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/rated-vertex.dxil"
};
static const char discard_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/discard-pixel.hlsl"
    , 0};
static const char depth_pixel_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/depth-pixel.hlsl"
    , 0};

#define WORDS(a) (const uint32_t *)(const void *)(a), sizeof(a) / 4
#define BYTES(a) (const void *)(a), sizeof(a)

static const fx_rhi_dispatch_arguments no_groups;

/* ---- Helpers ------------------------------------------------------------ */

static bool has(fx_rhi_device *device, uint32_t feature) { return (fx_rhi_device_caps(device)->features & feature) != 0; }

static fx_rhi_result said(fx_rhi_device *device, fx_rhi_result r, const char *what) {
    if (r != FX_RHI_OK) fprintf(stderr, "%s: %d %s\n", what, (int)r, fx_rhi_device_diagnostics(device));
    return r;
}

static fx_rhi_result submit(fx_rhi_device *device) { return said(device, fx_rhi_submit(device), "submit"); }

static fx_rhi_shader shader_of(fx_rhi_device *device, const fx_rhi_shader_desc *desc) {
    fx_rhi_shader shader = {0};
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, desc, &shader), "create_shader") == FX_RHI_OK);
    return shader;
}

static fx_rhi_pipeline compute_pipeline(fx_rhi_device *device, const char *hlsl, const uint32_t *spirv, size_t words) {
    fx_rhi_shader_desc sd = {.hlsl = {.compute = hlsl}, .spirv = {.compute = spirv, .compute_count = words}};
    fx_rhi_shader shader = shader_of(device, &sd);
    fx_rhi_pipeline pipeline = {0};
    fx_rhi_compute_pipeline_desc pd = {.shader = shader};
    FX_REQUIRE(said(device, fx_rhi_create_compute_pipeline(device, &pd, &pipeline), "create_compute_pipeline") == FX_RHI_OK);
    fx_rhi_destroy_shader(device, shader); /* the pipeline keeps what it needs */
    return pipeline;
}

/* One RGBA8 target; no vertex buffers, or with positions a float2 position
 * from slot 0. */
static fx_rhi_pipeline draw_pipeline(fx_rhi_device *device, const fx_rhi_shader_desc *sd, bool positions) {
    static const fx_rhi_vertex_attribute position = {0, FX_RHI_FLOAT2, 0, 0};
    static const fx_rhi_vertex_buffer_layout layout = {sizeof(float) * 2, FX_RHI_PER_VERTEX};
    fx_rhi_shader shader = shader_of(device, sd);
    fx_rhi_pipeline_desc pd = {.shader = shader, .color_formats = {FX_RHI_RGBA8_UNORM}};
    if (positions) pd.attributes = &position, pd.attribute_count = 1, pd.buffers = &layout, pd.buffer_count = 1;
    fx_rhi_pipeline pipeline = {0};
    FX_REQUIRE(said(device, fx_rhi_create_pipeline(device, &pd, &pipeline), "create_pipeline") == FX_RHI_OK);
    fx_rhi_destroy_shader(device, shader);
    return pipeline;
}

static fx_rhi_buffer buffer_of(fx_rhi_device *device, fx_rhi_buffer_kind kind, uint32_t usage, size_t size, const void *data) {
    fx_rhi_buffer_desc desc = {.kind = kind, .usage = usage, .size = size, .data = data, .data_size = data ? size : 0};
    fx_rhi_buffer buffer = {0};
    FX_REQUIRE(said(device, fx_rhi_create_buffer(device, &desc, &buffer), "create_buffer") == FX_RHI_OK);
    return buffer;
}

static fx_rhi_buffer storage(fx_rhi_device *device, uint32_t usage, size_t size, const void *data) {
    return buffer_of(device, FX_RHI_STORAGE_BUFFER, usage, size, data);
}

static fx_rhi_texture target(fx_rhi_device *device) {
    fx_rhi_texture_desc desc = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_SAMPLED};
    fx_rhi_texture t = {0};
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    return t;
}

static fx_rhi_pass_desc clear_to_black(fx_rhi_texture t) {
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_texture(t);
    return pass;
}

static uint8_t pixels[SIDE * SIDE * 4];

static bool read_back(fx_rhi_device *device, fx_rhi_texture t) {
    fx_rhi_subresource sub = {0, 0};
    return said(device, fx_rhi_read_texture(device, t, &sub, pixels, sizeof pixels), "read_texture") == FX_RHI_OK;
}

static const uint8_t *pixel(uint32_t x, uint32_t y, uint32_t width) { return pixels + ((size_t)y * width + x) * 4; }

/* A bit per column of the target drawn white, halfway down. */
static uint32_t white_columns(fx_rhi_device *device, fx_rhi_texture t) {
    if (!read_back(device, t)) return ~0u;
    uint32_t bits = 0;
    for (uint32_t column = 0; column < COLUMNS; column++) {
        const uint8_t *p = pixel(column * COLUMN_WIDTH + COLUMN_WIDTH / 2, SIDE / 2, SIDE);
        if (p[0] == WHITE && p[1] == WHITE && p[2] == WHITE) bits |= 1u << column;
    }
    return bits;
}

static uint32_t read_word(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset) {
    uint32_t word = 0xDEADBEEF;
    said(device, fx_rhi_read_buffer(device, buffer, offset, &word, sizeof word), "read_buffer");
    return word;
}

/* ---- Compute ------------------------------------------------------------ */

/* Two groups store index * 3 + bias and count themselves with an atomic. A
 * write to a buffer still in READ is refused, and the list with it. */
static void a_dispatch_fills_a_buffer(fx_rhi_device *device) {
    enum { GROUPS = 2, FILLED = GROUPS * GROUP };
    static const uint32_t zero[4], bias[4] = {BIAS};
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    fx_rhi_buffer values = storage(device, 0, FILLED * 4, NULL), counter = storage(device, 0, 4, zero);
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof bias, bias);

    fx_rhi_begin(device);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch(device, GROUPS, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch(device, GROUPS, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);

    /* The same bytes copied behind the dispatch without waiting, one let go
     * unread, and a uniform buffer's, which are read at once. */
    fx_rhi_readback later, dropped, uniform;
    FX_CHECK(fx_rhi_read_buffer_later(device, values, 0, FILLED * 4, &later) == FX_RHI_OK);
    FX_CHECK(fx_rhi_read_buffer_later(device, values, 4, 4, &dropped) == FX_RHI_OK);
    FX_CHECK(fx_rhi_read_buffer_later(device, look, 0, sizeof bias, &uniform) == FX_RHI_OK);
    FX_CHECK(fx_rhi_read_buffer_later(device, values, 0, 0, &dropped) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_read_buffer_later(device, values, 4, FILLED * 4, &dropped) == FX_RHI_INVALID_ARGUMENT);
    static uint32_t got[FILLED];
    FX_CHECK(fx_rhi_read_buffer(device, values, 0, got, sizeof got) == FX_RHI_OK);
    bool right = true;
    for (uint32_t i = 0; i < FILLED; i++) right = right && got[i] == i * 3 + BIAS;
    FX_CHECK(right);
    FX_CHECK(read_word(device, counter, 0) == FILLED);
    /* read_buffer waited for everything: the copies are made. */
    static uint32_t taken[FILLED];
    uint32_t bias_back[4] = {0};
    FX_CHECK(fx_rhi_take_readback(device, later, taken) && memcmp(taken, got, sizeof got) == 0);
    FX_CHECK(!fx_rhi_take_readback(device, later, taken));
    FX_CHECK(fx_rhi_take_readback(device, uniform, bias_back) && bias_back[0] == BIAS);
    fx_rhi_drop_readback(device, dropped);
    fx_rhi_destroy_buffer(device, values);
    fx_rhi_destroy_buffer(device, counter);
    fx_rhi_destroy_buffer(device, look);
    fx_rhi_destroy_pipeline(device, fill);
}

/* A buffer an earlier dispatch left bound in a slot its pipeline does not
 * use, bound by the next in another, is written by the next: no backend
 * keeps it in both slots, which Direct3D 11 would not bind at all. */
static void a_buffer_bound_in_another_slot_is_written(fx_rhi_device *device) {
    enum { GROUPS = 2, FILLED = GROUPS * GROUP };
    static const uint32_t zero[FILLED], bias[4] = {BIAS};
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    fx_rhi_buffer first = storage(device, 0, FILLED * 4, zero), moved = storage(device, 0, FILLED * 4, zero);
    fx_rhi_buffer counter = storage(device, 0, 4, zero), spare = storage(device, 0, FILLED * 4, zero);
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof bias, bias);
    fx_rhi_begin(device);
    fx_rhi_buffer used[] = {first, moved, counter, spare};
    for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) fx_rhi_cmd_barrier_buffer(device, used[i], FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, first, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, spare, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 2, moved, 0, 0);
    fx_rhi_cmd_dispatch(device, GROUPS, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, first, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_storage_buffer(device, 0, moved, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch(device, GROUPS, 1, 1);
    for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) fx_rhi_cmd_barrier_buffer(device, used[i], FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);
    static uint32_t got[FILLED];
    FX_CHECK(fx_rhi_read_buffer(device, moved, 0, got, sizeof got) == FX_RHI_OK);
    bool right = true;
    for (uint32_t i = 0; i < FILLED; i++) right = right && got[i] == i * 3 + BIAS;
    FX_CHECK(right);
    FX_CHECK(read_word(device, counter, 0) == FILLED);
    for (size_t i = 0; i < sizeof used / sizeof used[0]; i++) fx_rhi_destroy_buffer(device, used[i]);
    fx_rhi_destroy_buffer(device, look);
    fx_rhi_destroy_pipeline(device, fill);
}

/* Part of a buffer bound from an offset: scale doubles the second half. */
static void a_dispatch_reads_part_of_a_buffer(fx_rhi_device *device) {
    static uint32_t words[2 * GROUP];
    for (uint32_t i = 0; i < 2 * GROUP; i++) words[i] = i;
    const uint32_t offset = GROUP * 4;
    if (offset % fx_rhi_device_caps(device)->limits.storage_offset_alignment) return;
    fx_rhi_pipeline scale = compute_pipeline(device, scale_hlsl, WORDS(scale_spv));
    fx_rhi_buffer source = storage(device, 0, sizeof words, words), doubled = storage(device, 0, GROUP * 4, NULL);
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, source, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, scale);
    fx_rhi_cmd_set_storage_buffer(device, 0, source, offset, GROUP * 4);
    fx_rhi_cmd_set_storage_buffer(device, 1, doubled, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, source, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(read_word(device, doubled, 0) == 2 * GROUP && read_word(device, doubled, (GROUP - 1) * 4) == 2 * (2 * GROUP - 1));
    fx_rhi_destroy_buffer(device, source);
    fx_rhi_destroy_buffer(device, doubled);
    fx_rhi_destroy_pipeline(device, scale);
}

/* What the core refuses of a list that uses compute wrongly, on any device
 * that has it: the same answer from every backend. */
static void the_core_refuses_compute_misused(fx_rhi_device *device) {
    static const uint32_t zero[4];
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    fx_rhi_pipeline scale = compute_pipeline(device, scale_hlsl, WORDS(scale_spv));
    fx_rhi_buffer values = storage(device, 0, GROUP * 4, NULL), plain = buffer_of(device, FX_RHI_VERTEX_BUFFER, 0, 16, zero);
    fx_rhi_buffer source = storage(device, 0, GROUP * 4, NULL), doubled = storage(device, 0, GROUP * 4, NULL);
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);

    fx_rhi_begin(device); /* a dispatch inside a pass */
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device); /* storage that is not a storage buffer */
    fx_rhi_cmd_set_storage_buffer(device, 0, plain, 0, 0);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device); /* an offset off the alignment (half of it: AMD's Vulkan aligns to a word) */
    fx_rhi_cmd_set_storage_buffer(device, 0, values, fx_rhi_device_caps(device)->limits.storage_offset_alignment / 2, 0);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device); /* no compute pipeline set */
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device); /* a barrier on what nothing writes */
    fx_rhi_cmd_barrier_buffer(device, plain, FX_RHI_ACCESS_STORAGE);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_begin(device); /* a refused list moves nothing: values is still in READ */
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_begin(device);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    /* A barrier lets go of the slot that held it for writing: values in slot
     * 2, which scale does not read, moved to READ, is not held against it. */
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, source, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, scale);
    fx_rhi_cmd_set_storage_buffer(device, 0, source, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, doubled, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 2, values, 0, 0);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, source, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);

    fx_rhi_destroy_texture(device, t);
    fx_rhi_buffer gone[] = {values, plain, source, doubled};
    for (size_t i = 0; i < sizeof gone / sizeof gone[0]; i++) fx_rhi_destroy_buffer(device, gone[i]);
    fx_rhi_destroy_pipeline(device, fill);
    fx_rhi_destroy_pipeline(device, scale);
}

/* ramp writes a level as a storage texture; texel reads it back sampled, in
 * a dispatch, into a buffer: the two agree with what read_texture gives. */
static void a_dispatch_writes_and_reads_a_texture(fx_rhi_device *device) {
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    if (!caps->limits.max_storage_textures || !(caps->formats[FX_RHI_RGBA8_UNORM].flags & FX_RHI_FORMAT_STORAGE)) return;
    fx_rhi_pipeline ramp = compute_pipeline(device, ramp_hlsl, WORDS(ramp_spv));
    fx_rhi_pipeline texel = compute_pipeline(device, texel_hlsl, WORDS(texel_spv));
    fx_rhi_texture_desc td = {.width = RAMP, .height = RAMP, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_SAMPLED};
    fx_rhi_texture image;
    FX_REQUIRE(said(device, fx_rhi_create_texture(device, &td, &image), "create_texture") == FX_RHI_OK);
    fx_rhi_sampler sampler;
    FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &sampler) == FX_RHI_OK);
    fx_rhi_buffer texels = storage(device, 0, RAMP * RAMP * 4, NULL);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_texture(device, image, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, ramp);
    fx_rhi_cmd_set_storage_texture(device, 0, image, 0);
    fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
    fx_rhi_cmd_barrier_texture(device, image, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, texels, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, texel);
    fx_rhi_cmd_set_texture(device, 0, image, sampler);
    fx_rhi_cmd_set_storage_buffer(device, 0, texels, 0, 0);
    fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
    fx_rhi_cmd_barrier_buffer(device, texels, FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);

    fx_rhi_subresource sub = {0, 0};
    FX_REQUIRE(fx_rhi_read_texture(device, image, &sub, pixels, RAMP * RAMP * 4) == FX_RHI_OK);
    const uint8_t *right = pixel(RAMP - 1, 0, RAMP), *low = pixel(0, RAMP - 1, RAMP);
    FX_CHECK(right[0] == WHITE && right[1] == 0 && (right[2] == 127 || right[2] == 128) && right[3] == WHITE);
    FX_CHECK(low[0] == 0 && low[1] == WHITE);
    static uint8_t packed[RAMP * RAMP * 4];
    FX_CHECK(fx_rhi_read_buffer(device, texels, 0, packed, sizeof packed) == FX_RHI_OK);
    FX_CHECK(!memcmp(packed, pixels, sizeof packed));

    fx_rhi_destroy_buffer(device, texels);
    fx_rhi_destroy_sampler(device, sampler);
    fx_rhi_destroy_texture(device, image);
    fx_rhi_destroy_pipeline(device, ramp);
    fx_rhi_destroy_pipeline(device, texel);
}

/* count-pixel counts the pixels of a full-screen triangle into a storage
 * buffer bound inside the pass: every one of them, once. */
static void a_draw_writes_storage(fx_rhi_device *device) {
    static const uint32_t zero[4];
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    fx_rhi_buffer counter = storage(device, 0, 4, zero);
    if (!has(device, FX_RHI_FEATURE_GRAPHICS_STORAGE)) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    } else {
        fx_rhi_shader_desc sd = {.hlsl = {.vertex = fullscreen_vertex_hlsl, .fragment = count_pixel_hlsl},
                                 .spirv = {.vertex = WORDS(fullscreen_vertex_spv), .fragment = WORDS(count_pixel_spv)}};
        fx_rhi_pipeline count = draw_pipeline(device, &sd, false);
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, count);
        fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
        FX_CHECK(submit(device) == FX_RHI_OK);
        FX_CHECK(read_word(device, counter, 0) == SIDE * SIDE);
        FX_CHECK(read_back(device, t) && pixel(SIDE / 2, SIDE / 2, SIDE)[2] == WHITE);

        fx_rhi_begin(device); /* bound to be written while in READ */
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, count);
        fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

        /* A vertex buffer the GPU writes is read in READ alone; one that is
         * not takes its slot, and with it what it held against the draw. */
        fx_rhi_buffer written = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_STORAGE, sizeof zero, zero);
        fx_rhi_buffer plain = buffer_of(device, FX_RHI_VERTEX_BUFFER, 0, sizeof zero, zero);
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_buffer(device, written, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, count);
        fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
        fx_rhi_cmd_set_vertex_buffer(device, 0, written, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_buffer(device, written, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, count);
        fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
        fx_rhi_cmd_set_vertex_buffer(device, 0, written, 0);
        fx_rhi_cmd_set_vertex_buffer(device, 0, plain, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
        fx_rhi_cmd_barrier_buffer(device, written, FX_RHI_ACCESS_READ);
        FX_CHECK(submit(device) == FX_RHI_OK);
        FX_CHECK(read_word(device, counter, 0) == 3 * SIDE * SIDE);
        fx_rhi_destroy_buffer(device, written);
        fx_rhi_destroy_buffer(device, plain);
        fx_rhi_destroy_pipeline(device, count);
    }
    fx_rhi_destroy_buffer(device, counter);
    fx_rhi_destroy_texture(device, t);
}

/* ---- Indirect ----------------------------------------------------------- */

/* Six vertices a column, the columns one after another: a draw's first
 * vertex picks its column. */
static fx_rhi_buffer columns_of(fx_rhi_device *device) {
    enum { CORNERS = 6 };
    static const float corners[CORNERS][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
    static float positions[COLUMNS * CORNERS][2];
    for (uint32_t column = 0; column < COLUMNS; column++)
        for (uint32_t corner = 0; corner < CORNERS; corner++) {
            positions[column * CORNERS + corner][0] = (column + corners[corner][0]) / COLUMNS * 2.0f - 1.0f;
            positions[column * CORNERS + corner][1] = corners[corner][1] * 2.0f - 1.0f;
        }
    return buffer_of(device, FX_RHI_VERTEX_BUFFER, 0, sizeof positions, positions);
}

/* arguments writes four draws (a column each), a count of two and a dispatch
 * of three groups. Drawn all, drawn as many as the count says, drawn from
 * arguments the CPU wrote by index, and dispatched. */
static void indirect_draws_read_their_arguments(fx_rhi_device *device) {
    enum { DRAW_BYTES = sizeof(fx_rhi_draw_arguments), INDEXED_GROUPS = 3 };
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    static const fx_rhi_draw_indexed_arguments third = {6, 1, 12, 0, 0}; /* indices 12..17: column 2 */
    fx_rhi_buffer typed = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_INDIRECT, sizeof third, &third);
    if (!has(device, FX_RHI_FEATURE_INDIRECT)) {
        fx_rhi_begin(device);
        fx_rhi_cmd_draw_indirect(device, typed, 0, 1, 0, (fx_rhi_buffer){0}, 0);
        fx_rhi_result r = fx_rhi_submit(device);
        FX_CHECK(r == FX_RHI_UNSUPPORTED || r == FX_RHI_INVALID_ARGUMENT);
        fx_rhi_destroy_buffer(device, typed);
        fx_rhi_destroy_texture(device, t);
        return;
    }
    static const uint32_t zero[4];
    fx_rhi_pipeline arguments = compute_pipeline(device, arguments_hlsl, WORDS(arguments_spv));
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    fx_rhi_shader_desc sd = {.hlsl = {.vertex = position_vertex_hlsl, .fragment = white_pixel_hlsl},
                             .spirv = {.vertex = WORDS(position_vertex_spv), .fragment = WORDS(white_pixel_spv)}};
    fx_rhi_pipeline columns = draw_pipeline(device, &sd, true);
    fx_rhi_buffer corners = columns_of(device);
    fx_rhi_buffer draws = storage(device, FX_RHI_BUFFER_INDIRECT, COLUMNS * DRAW_BYTES, NULL);
    fx_rhi_buffer count = storage(device, FX_RHI_BUFFER_INDIRECT, 4, NULL);
    fx_rhi_buffer dispatch = storage(device, FX_RHI_BUFFER_INDIRECT, sizeof(fx_rhi_dispatch_arguments), &no_groups);
    fx_rhi_buffer values = storage(device, 0, INDEXED_GROUPS * GROUP * 4, NULL), counter = storage(device, 0, 4, zero);
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof zero, zero); /* fill's bias: every slot it reads is bound */
    static uint16_t indices[COLUMNS * 6];
    for (uint16_t i = 0; i < COLUMNS * 6; i++) indices[i] = i;
    fx_rhi_buffer index = buffer_of(device, FX_RHI_INDEX_BUFFER, 0, sizeof indices, indices);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, draws, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, count, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, dispatch, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, arguments);
    fx_rhi_cmd_set_storage_buffer(device, 0, draws, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, count, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 2, dispatch, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, draws, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, count, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, dispatch, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, columns);
    fx_rhi_cmd_set_vertex_buffer(device, 0, corners, 0);
    fx_rhi_cmd_draw_indirect(device, draws, 0, COLUMNS, DRAW_BYTES, (fx_rhi_buffer){0}, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(white_columns(device, t) == 0xF);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, columns);
    fx_rhi_cmd_set_vertex_buffer(device, 0, corners, 0);
    fx_rhi_cmd_draw_indirect(device, draws, 0, COLUMNS, DRAW_BYTES, count, 0);
    fx_rhi_cmd_end_pass(device);
    if (has(device, FX_RHI_FEATURE_INDIRECT_COUNT)) {
        FX_CHECK(submit(device) == FX_RHI_OK);
        FX_CHECK(white_columns(device, t) == 0x3);
    } else {
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    }

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, columns);
    fx_rhi_cmd_set_vertex_buffer(device, 0, corners, 0);
    fx_rhi_cmd_set_index_buffer(device, index, FX_RHI_INDEX_U16);
    fx_rhi_cmd_draw_indexed_indirect(device, typed, 0, 1, 0, (fx_rhi_buffer){0}, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(white_columns(device, t) == 0x4);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch_indirect(device, dispatch, 0);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(read_word(device, counter, 0) == INDEXED_GROUPS * GROUP);

    fx_rhi_buffer gone[] = {typed, draws, count, dispatch, values, counter, index, corners, look};
    for (size_t i = 0; i < sizeof gone / sizeof gone[0]; i++) fx_rhi_destroy_buffer(device, gone[i]);
    fx_rhi_destroy_pipeline(device, arguments);
    fx_rhi_destroy_pipeline(device, fill);
    fx_rhi_destroy_pipeline(device, columns);
    fx_rhi_destroy_texture(device, t);
}

/* ---- Mesh shaders ------------------------------------------------------- */

/* columns-mesh draws a column a workgroup; behind columns-task, two from the
 * third on; and indirectly, as many groups as a buffer says. */
static void meshlets_draw(fx_rhi_device *device) {
    fx_rhi_shader_desc mesh = {.spirv = {.fragment = WORDS(white_pixel_spv), .mesh = WORDS(columns_mesh_spv)},
                               .dxil = {.fragment = BYTES(white_pixel_dxil), .mesh = BYTES(columns_mesh_dxil)}};
    if (!has(device, FX_RHI_FEATURE_MESH_SHADERS)) {
        fx_rhi_shader shader;
        FX_CHECK(fx_rhi_create_shader(device, &mesh, &shader) == FX_RHI_UNSUPPORTED);
        return;
    }
    fx_rhi_shader_desc tasked = {.spirv = {.fragment = WORDS(white_pixel_spv), .task = WORDS(columns_task_spv), .mesh = WORDS(columns_mesh_task_spv)},
                                 .dxil = {.fragment = BYTES(white_pixel_dxil), .task = BYTES(columns_task_dxil), .mesh = BYTES(columns_mesh_task_dxil)}};
    fx_rhi_pipeline plain = draw_pipeline(device, &mesh, false), behind = draw_pipeline(device, &tasked, false);
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    static const fx_rhi_dispatch_arguments two = {2, 1, 1};
    fx_rhi_buffer groups = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_INDIRECT, sizeof two, &two);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, plain);
    fx_rhi_cmd_draw_mesh(device, COLUMNS, 1, 1);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(white_columns(device, t) == 0xF);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, behind);
    fx_rhi_cmd_draw_mesh(device, 1, 1, 1);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(white_columns(device, t) == 0xC);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, plain);
    fx_rhi_cmd_draw_mesh_indirect(device, groups, 0, 1, 0, (fx_rhi_buffer){0}, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(white_columns(device, t) == 0x3);

    fx_rhi_begin(device); /* a mesh pipeline does not draw vertices */
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, plain);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_destroy_buffer(device, groups);
    fx_rhi_destroy_texture(device, t);
    fx_rhi_destroy_pipeline(device, plain);
    fx_rhi_destroy_pipeline(device, behind);
}

/* ---- Bindless ----------------------------------------------------------- */

/* Four one-texel textures in a table; the uniform picks which is drawn. */
static void a_table_picks_by_index(fx_rhi_device *device) {
    enum { TEXTURES = 4, SAMPLERS = 2 };
    fx_rhi_bindless_desc bd = {.textures = TEXTURES, .samplers = SAMPLERS};
    fx_rhi_bindless table = {0};
    if (!has(device, FX_RHI_FEATURE_BINDLESS)) {
        FX_CHECK(fx_rhi_create_bindless(device, &bd, &table) == FX_RHI_UNSUPPORTED);
        return;
    }
    FX_REQUIRE(said(device, fx_rhi_create_bindless(device, &bd, &table), "create_bindless") == FX_RHI_OK);
    static const uint8_t colors[TEXTURES][4] = {{WHITE, 0, 0, WHITE}, {0, WHITE, 0, WHITE}, {0, 0, WHITE, WHITE}, {WHITE, WHITE, WHITE, WHITE}};
    fx_rhi_texture textures[TEXTURES];
    for (uint32_t i = 0; i < TEXTURES; i++) {
        fx_rhi_texture_desc td = {.width = 1, .height = 1, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_SAMPLED, .data = colors[i], .data_size = 4, .row_pitch = 4};
        FX_REQUIRE(said(device, fx_rhi_create_texture(device, &td, &textures[i]), "create_texture") == FX_RHI_OK);
        FX_CHECK(fx_rhi_bindless_texture(device, table, i, textures[i]) == FX_RHI_OK);
    }
    fx_rhi_sampler samplers[SAMPLERS];
    for (uint32_t i = 0; i < SAMPLERS; i++) {
        FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &samplers[i]) == FX_RHI_OK);
        FX_CHECK(fx_rhi_bindless_sampler(device, table, i, samplers[i]) == FX_RHI_OK);
    }
    FX_CHECK(fx_rhi_bindless_texture(device, table, TEXTURES, textures[0]) == FX_RHI_INVALID_ARGUMENT);

    fx_rhi_shader_desc sd = {.hlsl = {.vertex = fullscreen_vertex_hlsl, .fragment = bindless_pixel_hlsl},
                             .spirv = {.vertex = WORDS(fullscreen_vertex_spv), .fragment = WORDS(bindless_pixel_spv)}};
    fx_rhi_pipeline picked = draw_pipeline(device, &sd, false);
    uint32_t pick[4] = {2, 1};
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof pick, pick);
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    for (int round = 0; round < 2; round++) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, picked);
        fx_rhi_cmd_set_bindless(device, table);
        fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
        fx_rhi_cmd_draw(device, 3, 1, 0);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(submit(device) == FX_RHI_OK);
        FX_REQUIRE(read_back(device, t));
        const uint8_t *p = pixel(SIDE / 2, SIDE / 2, SIDE);
        FX_CHECK(!memcmp(p, colors[pick[0]], 4));
        pick[0] = 0, pick[1] = 0;
        FX_CHECK(fx_rhi_update_buffer(device, look, 0, pick, sizeof pick) == FX_RHI_OK);
    }

    /* What is submitted reads the table it was given: one made in its place
     * once it is gone, and filled before the card has got to it, is another. */
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, picked);
    fx_rhi_cmd_set_bindless(device, table);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submit(device) == FX_RHI_OK);
    fx_rhi_destroy_bindless(device, table);
    FX_REQUIRE(said(device, fx_rhi_create_bindless(device, &bd, &table), "create_bindless") == FX_RHI_OK);
    for (uint32_t i = 0; i < TEXTURES; i++) FX_CHECK(fx_rhi_bindless_texture(device, table, i, textures[1]) == FX_RHI_OK);
    FX_REQUIRE(read_back(device, t));
    const uint8_t *p = pixel(SIDE / 2, SIDE / 2, SIDE);
    printf("  drawn from a table destroyed since: %u %u %u\n", p[0], p[1], p[2]);
    FX_CHECK(!memcmp(p, colors[0], 4));

    fx_rhi_destroy_texture(device, t);
    fx_rhi_destroy_buffer(device, look);
    fx_rhi_destroy_pipeline(device, picked);
    fx_rhi_destroy_bindless(device, table);
    for (uint32_t i = 0; i < SAMPLERS; i++) fx_rhi_destroy_sampler(device, samplers[i]);
    for (uint32_t i = 0; i < TEXTURES; i++) fx_rhi_destroy_texture(device, textures[i]);
}

/* ---- The compute queue -------------------------------------------------- */

/* fill on the compute queue; scale on the graphics queue after its fence;
 * the CPU waits for the second fence and reads what both did. */
static void the_compute_queue_runs_beside(fx_rhi_device *device) {
    static const uint32_t zero[4], bias[4] = {BIAS};
    fx_rhi_fence filled = {0}, scaled = {0};
    if (!has(device, FX_RHI_FEATURE_ASYNC_COMPUTE)) {
        fx_rhi_begin(device);
        FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, &filled) == FX_RHI_UNSUPPORTED);
        return;
    }
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    fx_rhi_pipeline scale = compute_pipeline(device, scale_hlsl, WORDS(scale_spv));
    fx_rhi_buffer values = storage(device, 0, GROUP * 4, NULL), counter = storage(device, 0, 4, zero), doubled = storage(device, 0, GROUP * 4, NULL);
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof bias, bias);

    fx_rhi_begin(device); /* the compute queue takes no pass */
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, NULL) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_destroy_texture(device, t);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
    FX_CHECK(said(device, fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, &filled), "submit_to compute") == FX_RHI_OK);
    FX_CHECK(filled.bits != 0);

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, scale);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, doubled, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_READ);
    FX_CHECK(said(device, fx_rhi_submit_to(device, FX_RHI_QUEUE_GRAPHICS, filled, &scaled), "submit_to graphics") == FX_RHI_OK);
    FX_CHECK(fx_rhi_wait_fence(device, scaled) == FX_RHI_OK);
    FX_CHECK(fx_rhi_fence_reached(device, scaled) && fx_rhi_fence_reached(device, filled));
    FX_CHECK(read_word(device, doubled, 0) == 2 * BIAS && read_word(device, doubled, (GROUP - 1) * 4) == 2 * ((GROUP - 1) * 3 + BIAS));
    FX_CHECK(read_word(device, counter, 0) == GROUP);

    fx_rhi_buffer gone[] = {values, counter, doubled, look};
    for (size_t i = 0; i < sizeof gone / sizeof gone[0]; i++) fx_rhi_destroy_buffer(device, gone[i]);
    fx_rhi_destroy_pipeline(device, fill);
    fx_rhi_destroy_pipeline(device, scale);
}

/* ---- Shading rates ------------------------------------------------------ */

enum { MOST_TILES = SIDE / 8, REPEATS = 64, SAMPLES = 4 }; /* tiles are 8, 16 or 32 pixels a side */

/* How many pixels a rate's run colours, across or down. */
static uint32_t rate_width(uint32_t rate) { return 1u << (rate >> 2); }
static uint32_t rate_height(uint32_t rate) { return 1u << (rate & 3); }

/* A picture over the whole target, every texel the same rate. */
static fx_rhi_texture picture_of(fx_rhi_device *device, uint32_t tiles, fx_rhi_shading_rate rate) {
    uint8_t texels[MOST_TILES * MOST_TILES];
    memset(texels, (int)rate, sizeof texels);
    fx_rhi_texture_desc desc = {.width = tiles, .height = tiles, .format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE, .data = texels, .data_size = (size_t)tiles * tiles};
    fx_rhi_texture picture = {0};
    FX_REQUIRE(said(device, fx_rhi_create_texture(device, &desc, &picture), "create_texture") == FX_RHI_OK);
    return picture;
}

static fx_rhi_pipeline rate_pipeline(fx_rhi_device *device, const char *vertex, const char *fragment, fx_rhi_depth_state depth, uint32_t samples) {
    fx_rhi_shader shader = shader_of(device, &(fx_rhi_shader_desc){.hlsl = {.vertex = vertex, .fragment = fragment}});
    fx_rhi_pipeline_desc pd = {.shader = shader, .color_formats = {FX_RHI_RGBA8_UNORM}, .depth = depth, .depth_format = depth.test ? FX_RHI_DEPTH32_FLOAT : FX_RHI_FORMAT_NONE,
                               .samples = samples};
    fx_rhi_pipeline pipeline = {0};
    FX_REQUIRE(said(device, fx_rhi_create_pipeline(device, &pd, &pipeline), "create_pipeline") == FX_RHI_OK);
    fx_rhi_destroy_shader(device, shader);
    return pipeline;
}

/* One draw of three vertices in a pass of its own; the runs a shader that
 * counts them took, and the target, or what it resolves into, in pixels. */
static uint32_t runs_of(fx_rhi_device *device, const fx_rhi_pass_desc *pass, fx_rhi_pipeline pipeline) {
    static const uint32_t zero;
    fx_rhi_buffer counter = storage(device, 0, sizeof zero, &zero);
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_begin_pass(device, pass);
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_set_storage_buffer(device, 0, counter, 0, 0);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
    const fx_rhi_color_attachment *a = &pass->colors[0];
    FX_CHECK(submit(device) == FX_RHI_OK && read_back(device, a->resolve_texture.bits ? a->resolve_texture : a->texture));
    uint32_t runs = read_word(device, counter, 0);
    fx_rhi_destroy_buffer(device, counter);
    return runs;
}

static uint32_t drawn_pixels(void) {
    uint32_t count = 0;
    for (uint32_t i = 0; i < SIDE * SIDE; i++) count += pixels[i * 4 + 3] != 0;
    return count;
}

/* Each tile of a picture written by a dispatch is shaded at its own rate,
 * draw after draw, sampled by the same draws; the passes before and after it
 * in the list, which name no picture, shade every pixel and come out the same
 * to the bit. */
static void a_tile_has_its_own_rate(fx_rhi_device *device, uint32_t tile, uint32_t tiles) {
    static const uint8_t every_rate[] = {FX_RHI_SHADE_1X1, FX_RHI_SHADE_1X2, FX_RHI_SHADE_2X1, FX_RHI_SHADE_2X2, FX_RHI_SHADE_2X4, FX_RHI_SHADE_4X2, FX_RHI_SHADE_4X4};
    static const uint32_t zero[3];
    uint32_t had = fx_rhi_device_caps(device)->limits.shading_rates, texels[MOST_TILES * MOST_TILES], runs = 0;
    for (uint32_t i = 0, at = 0; i < tiles * tiles; i++) {
        while (!(had & 1u << every_rate[at % sizeof every_rate])) at++;
        texels[i] = every_rate[at++ % sizeof every_rate];
        runs += tile * tile / (rate_width(texels[i]) * rate_height(texels[i]));
    }
    fx_rhi_texture_desc desc = {.width = tiles, .height = tiles, .format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE | FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_SAMPLED};
    fx_rhi_texture picture;
    FX_REQUIRE(said(device, fx_rhi_create_texture(device, &desc, &picture), "create_texture") == FX_RHI_OK);
    fx_rhi_buffer wanted = storage(device, 0, sizeof texels, texels), counters[3];
    for (int i = 0; i < 3; i++) counters[i] = storage(device, 0, 4, zero);
    fx_rhi_pipeline write = compute_pipeline(device, rates_hlsl, NULL, 0);
    fx_rhi_pipeline coarse = rate_pipeline(device, fullscreen_vertex_hlsl, coarse_pixel_hlsl, (fx_rhi_depth_state){0}, 1);
    fx_rhi_sampler samplers[2];
    for (int i = 0; i < 2; i++) FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){.wrap_u = i ? FX_RHI_REPEAT : FX_RHI_CLAMP}, &samplers[i]) == FX_RHI_OK);
    fx_rhi_texture targets[3] = {target(device), target(device), target(device)};

    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, wanted, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, write);
    fx_rhi_cmd_set_storage_buffer(device, 0, wanted, 0, 0);
    fx_rhi_cmd_set_storage_texture(device, 0, picture, 0);
    fx_rhi_cmd_dispatch(device, tiles, tiles, 1);
    fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_READ);
    for (int i = 0; i < 3; i++) {
        fx_rhi_pass_desc pass = clear_to_black(targets[i]);
        if (i == 1) pass.shading_rate = picture;
        fx_rhi_cmd_barrier_buffer(device, counters[i], FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_pipeline(device, coarse);
        fx_rhi_cmd_set_storage_buffer(device, 0, counters[i], 0, 0);
        /* Tables enough that a backend with a ring of them starts another list in the pass. */
        for (int repeat = 0; repeat < REPEATS; repeat++) {
            fx_rhi_cmd_set_texture(device, 0, picture, samplers[repeat % 2]);
            fx_rhi_cmd_draw(device, 3, 1, 0);
        }
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_barrier_buffer(device, counters[i], FX_RHI_ACCESS_READ);
    }
    FX_CHECK(submit(device) == FX_RHI_OK);
    FX_CHECK(read_word(device, counters[0], 0) == SIDE * SIDE * REPEATS);
    FX_CHECK(read_word(device, counters[1], 0) == runs * REPEATS);
    FX_CHECK(read_word(device, counters[2], 0) == SIDE * SIDE * REPEATS);

    static uint8_t before[sizeof pixels];
    FX_CHECK(read_back(device, targets[0]));
    memcpy(before, pixels, sizeof pixels);
    FX_CHECK(read_back(device, targets[2]) && !memcmp(before, pixels, sizeof pixels));
    FX_CHECK(read_back(device, targets[1]));
    int fine = 0, coarser = 0;
    for (uint32_t y = 0; y < SIDE; y++)
        for (uint32_t x = 0; x < SIDE; x++) {
            uint32_t rate = texels[y / tile * tiles + x / tile], w = rate_width(rate), h = rate_height(rate);
            const uint8_t *full = before + (y * SIDE + x) * 4, *p = pixel(x, y, SIDE);
            fine += full[0] == 2 * x + 1 && full[1] == 2 * y + 1 && full[2] == rate;
            coarser += p[0] == 2 * (x & ~(w - 1)) + w && p[1] == 2 * (y & ~(h - 1)) + h && p[2] == rate;
        }
    FX_CHECK(fine == SIDE * SIDE);
    FX_CHECK(coarser == SIDE * SIDE);

    /* The picture as the dispatch left it, a byte a tile. */
    static uint8_t left[MOST_TILES * MOST_TILES * 4];
    FX_CHECK(said(device, fx_rhi_read_texture(device, picture, NULL, left, sizeof left), "read_texture") == FX_RHI_OK);
    for (uint32_t i = 0; i < tiles * tiles; i++) FX_CHECK(left[i * 4] == texels[i]);

    fx_rhi_destroy_pipeline(device, write);
    fx_rhi_destroy_pipeline(device, coarse);
    fx_rhi_destroy_buffer(device, wanted);
    fx_rhi_destroy_texture(device, picture);
    for (int i = 0; i < 2; i++) fx_rhi_destroy_sampler(device, samplers[i]);
    for (int i = 0; i < 3; i++) fx_rhi_destroy_buffer(device, counters[i]), fx_rhi_destroy_texture(device, targets[i]);
}

/* A triangle's edges and the depth it leaves are a pixel's own (a sample's,
 * multisampled) at a coarse rate: drawn again at the full one, only where the
 * depth is the same, it covers what it did. full_rate is what names the full rate:
 * no picture, or multisampled one of 1x1, as a device may round depth in
 * another way once there is a picture. */
static void a_coarse_rate_keeps_edges_and_depth(fx_rhi_device *device, fx_rhi_texture picture, fx_rhi_texture full_rate, uint32_t samples) {
    fx_rhi_depth_state writes = {.test = true, .write = true, .compare = FX_RHI_LESS}, equals = {.test = true, .compare = FX_RHI_EQUAL};
    fx_rhi_pipeline draw = rate_pipeline(device, slope_vertex_hlsl, count_pixel_hlsl, writes, samples);
    fx_rhi_pipeline again = rate_pipeline(device, slope_vertex_hlsl, count_pixel_hlsl, equals, samples);
    fx_rhi_texture_desc cd = {.width = SIDE, .height = SIDE, .samples = samples, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET}, dd = cd;
    dd.format = FX_RHI_DEPTH32_FLOAT;
    fx_rhi_texture t = target(device), color, depth;
    FX_REQUIRE(fx_rhi_create_texture(device, &cd, &color) == FX_RHI_OK && fx_rhi_create_texture(device, &dd, &depth) == FX_RHI_OK);
    fx_rhi_pass_desc pass = clear_to_black(samples > 1 ? color : t);
    if (samples > 1) pass.colors[0].resolve_texture = t;
    pass.colors[0].clear_color[3] = 0;
    pass.depth = fx_rhi_depth_to(depth);
    static uint8_t full[sizeof pixels];
    uint32_t runs = runs_of(device, &pass, draw), covered = drawn_pixels();
    memcpy(full, pixels, sizeof full);
    FX_CHECK(runs == covered && covered > SIDE * SIDE / 4 && covered < SIDE * SIDE);
    pass.shading_rate = picture;
    FX_CHECK(runs_of(device, &pass, draw) < runs / 2 && !memcmp(full, pixels, sizeof full));
    pass.shading_rate = full_rate;
    pass.depth.load = FX_RHI_LOAD_KEEP;
    FX_CHECK(runs_of(device, &pass, again) == runs && !memcmp(full, pixels, sizeof full));
    fx_rhi_destroy_pipeline(device, draw);
    fx_rhi_destroy_pipeline(device, again);
    fx_rhi_destroy_texture(device, depth);
    fx_rhi_destroy_texture(device, color);
    fx_rhi_destroy_texture(device, t);
}

/* A discard throws a whole run's pixels away. A depth the shader writes
 * turns coarse rates off, or is one for them all. */
static void a_coarse_run_discards_and_writes_depth_as_one(fx_rhi_device *device, fx_rhi_texture picture) {
    fx_rhi_pipeline discards = rate_pipeline(device, fullscreen_vertex_hlsl, discard_pixel_hlsl, (fx_rhi_depth_state){0}, 1);
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    pass.colors[0].clear_color[3] = 0;
    runs_of(device, &pass, discards);
    FX_CHECK(drawn_pixels() == SIDE * SIDE * 3 / 4 && !pixel(0, 0, SIDE)[3] && pixel(1, 0, SIDE)[3]);
    pass.shading_rate = picture;
    runs_of(device, &pass, discards);
    FX_CHECK(drawn_pixels() == SIDE * SIDE / 2 && !pixel(0, 0, SIDE)[3] && !pixel(1, 0, SIDE)[3] && pixel(2, 0, SIDE)[3]);

    fx_rhi_depth_state writes = {.test = true, .write = true, .compare = FX_RHI_ALWAYS};
    fx_rhi_pipeline deep = rate_pipeline(device, fullscreen_vertex_hlsl, depth_pixel_hlsl, writes, 1);
    fx_rhi_texture_desc dd = {.width = SIDE, .height = SIDE, .format = FX_RHI_DEPTH32_FLOAT, .usage = FX_RHI_USAGE_RENDER_TARGET};
    fx_rhi_texture depth;
    FX_REQUIRE(fx_rhi_create_texture(device, &dd, &depth) == FX_RHI_OK);
    pass.depth = fx_rhi_depth_to(depth);
    uint32_t runs = runs_of(device, &pass, deep);
    printf("    a shader that writes depth ran %u times over %u pixels at 2x2\n", (unsigned)runs, (unsigned)(SIDE * SIDE));
    FX_CHECK(runs == SIDE * SIDE || runs == SIDE * SIDE / 4);
    fx_rhi_destroy_pipeline(device, discards);
    fx_rhi_destroy_pipeline(device, deep);
    fx_rhi_destroy_texture(device, depth);
    fx_rhi_destroy_texture(device, t);
}

/* A rate the vertex stage gives is not heard: a picture of 1x1 has every pixel
 * shaded, and so has a pass that names none. */
static void a_vertex_stage_does_not_set_the_rate(fx_rhi_device *device, fx_rhi_texture ones) {
    fx_rhi_shader_desc sd = {.dxil = {.vertex = BYTES(rated_vertex_dxil), .fragment = BYTES(count_pixel_dxil)}};
    fx_rhi_pipeline asks = draw_pipeline(device, &sd, false);
    fx_rhi_texture t = target(device);
    fx_rhi_pass_desc pass = clear_to_black(t);
    FX_CHECK(runs_of(device, &pass, asks) == SIDE * SIDE);
    pass.shading_rate = ones;
    FX_CHECK(runs_of(device, &pass, asks) == SIDE * SIDE);
    fx_rhi_destroy_pipeline(device, asks);
    fx_rhi_destroy_texture(device, t);
}

static void a_picture_sets_the_shading_rate(fx_rhi_device *device) {
    const fx_rhi_limits *limits = &fx_rhi_device_caps(device)->limits;
    if (!has(device, FX_RHI_FEATURE_SHADING_RATE)) {
        fx_rhi_texture_desc desc = {.width = 1, .height = 1, .format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE};
        fx_rhi_texture picture;
        FX_CHECK(fx_rhi_create_texture(device, &desc, &picture) == FX_RHI_UNSUPPORTED);
        FX_CHECK(!limits->shading_rate_tile && !limits->shading_rates);
        return;
    }
    static const uint32_t always = 1u << FX_RHI_SHADE_1X1 | 1u << FX_RHI_SHADE_1X2 | 1u << FX_RHI_SHADE_2X1 | 1u << FX_RHI_SHADE_2X2;
    uint32_t tile = limits->shading_rate_tile;
    printf("    shading rates 0x%x, a tile of %u\n", (unsigned)limits->shading_rates, (unsigned)tile);
    FX_CHECK((limits->shading_rates & always) == always);
    FX_REQUIRE(tile && SIDE % tile == 0 && SIDE / tile <= MOST_TILES);
    uint32_t tiles = SIDE / tile;
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    a_tile_has_its_own_rate(device, tile, tiles);
    fx_rhi_texture halves = picture_of(device, tiles, FX_RHI_SHADE_2X2), ones = picture_of(device, tiles, FX_RHI_SHADE_1X1), none = {0};
    a_coarse_rate_keeps_edges_and_depth(device, halves, none, 1);
    a_coarse_rate_keeps_edges_and_depth(device, halves, ones, SAMPLES);
    a_vertex_stage_does_not_set_the_rate(device, ones);
    a_coarse_run_discards_and_writes_depth_as_one(device, halves);
    fx_rhi_destroy_texture(device, halves);
    fx_rhi_destroy_texture(device, ones);
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
}

/* ---- The pipeline cache ------------------------------------------------- */

/* A cache in memory, which tells what the backend keeps there of its own
 * (a pipeline cache, under a magic of "FX") from compiled shaders. */
enum { KEPT = 16, KEY = 32 };
typedef struct memory_cache {
    uint8_t keys[KEPT][KEY];
    uint8_t *bytes[KEPT];
    size_t sizes[KEPT];
    int count, pipeline_hits, pipeline_stores;
} memory_cache;

static bool is_pipelines(const void *bytes, size_t size) { return size > 2 && !memcmp(bytes, "FX", 2); }

static bool cache_load(void *context, const uint8_t key[KEY], const void **bytes, size_t *size) {
    memory_cache *c = context;
    for (int i = 0; i < c->count; i++) {
        if (memcmp(c->keys[i], key, KEY)) continue;
        if (is_pipelines(c->bytes[i], c->sizes[i])) c->pipeline_hits++;
        *bytes = c->bytes[i], *size = c->sizes[i];
        return true;
    }
    return false;
}

static void cache_store(void *context, const uint8_t key[KEY], const void *bytes, size_t size) {
    memory_cache *c = context;
    int slot = 0;
    while (slot < c->count && memcmp(c->keys[slot], key, KEY)) slot++;
    if (slot == KEPT) return;
    if (slot == c->count) c->count++;
    else free(c->bytes[slot]);
    memcpy(c->keys[slot], key, KEY);
    c->bytes[slot] = malloc(size);
    memcpy(c->bytes[slot], bytes, size);
    c->sizes[slot] = size;
    if (is_pipelines(bytes, size)) c->pipeline_stores++;
}

/* A pipeline made, kept at close and found by the next device: shaders given
 * as SPIR-V and DXIL, so nothing else is compiled into the cache. */
static void pipelines_are_kept(const fx_rhi_device_desc *opened) {
    memory_cache kept = {0};
    fx_rhi_shader_cache cache = {.context = &kept, .load = cache_load, .store = cache_store};
    fx_rhi_device_desc desc = *opened;
    desc.shader_cache = &cache;
    for (int round = 0; round < 2; round++) {
        fx_rhi_device *device;
        FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
        fx_rhi_shader_desc sd = {.spirv = {.compute = WORDS(fill_spv)}, .dxil = {.compute = BYTES(fill_dxil)}};
        fx_rhi_shader shader = shader_of(device, &sd);
        fx_rhi_pipeline pipeline;
        FX_CHECK(said(device, fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &pipeline), "pipeline") == FX_RHI_OK);
        fx_rhi_device_close(device);
        if (round == 0) FX_CHECK(kept.pipeline_hits == 0 && kept.pipeline_stores >= 1);
        else FX_CHECK(kept.pipeline_hits >= 1);
    }
    for (int i = 0; i < kept.count; i++) free(kept.bytes[i]);
}

/* ---- HDR surfaces ------------------------------------------------------- */

#if defined(_WIN32)
/* sRGB always; each colour space the display takes now, set, cleared into
 * and presented, in the format it says. */
static void a_surface_changes_colour_space(fx_rhi_device *device) {
    HWND window = CreateWindowExA(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, NULL, NULL, NULL, NULL);
    FX_REQUIRE(window != NULL);
    fx_rhi_surface_desc sd = {.native_window = (uintptr_t)window, .width = SIDE, .height = SIDE};
    fx_rhi_surface surface;
    FX_REQUIRE(fx_rhi_create_surface(device, &sd, &surface) == FX_RHI_OK);
    uint32_t spaces = fx_rhi_surface_color_spaces(device, surface);
    FX_CHECK(spaces & 1u << FX_RHI_COLOR_SPACE_SRGB);
    FX_CHECK(fx_rhi_surface_format(device, surface) == FX_RHI_RGBA8_UNORM || fx_rhi_surface_format(device, surface) == FX_RHI_BGRA8_UNORM);
    if (!has(device, FX_RHI_FEATURE_HDR)) FX_CHECK(spaces == 1u << FX_RHI_COLOR_SPACE_SRGB);
    static const fx_rhi_format formats[] = {[FX_RHI_COLOR_SPACE_SCRGB] = FX_RHI_RGBA16_FLOAT, [FX_RHI_COLOR_SPACE_HDR10] = FX_RHI_RGB10A2_UNORM};
    static const char *const names[] = {"sRGB", "scRGB", "HDR10"};
    printf("    colour spaces:");
    for (uint32_t space = FX_RHI_COLOR_SPACE_SRGB; space <= FX_RHI_COLOR_SPACE_HDR10; space++)
        if (spaces & 1u << space) printf(" %s", names[space]);
    printf("\n");
    for (uint32_t space = FX_RHI_COLOR_SPACE_SCRGB; space <= FX_RHI_COLOR_SPACE_HDR10; space++) {
        if (!(spaces & 1u << space)) {
            FX_CHECK(fx_rhi_set_color_space(device, surface, (fx_rhi_color_space)space) == FX_RHI_UNSUPPORTED);
            continue;
        }
        FX_CHECK(said(device, fx_rhi_set_color_space(device, surface, (fx_rhi_color_space)space), "set_color_space") == FX_RHI_OK);
        FX_CHECK(fx_rhi_surface_format(device, surface) == formats[space]);
        fx_rhi_pass_desc pass = {.color_count = 1};
        pass.colors[0] = fx_rhi_color_to_surface(surface);
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(submit(device) == FX_RHI_OK);
        FX_CHECK(fx_rhi_present(device, surface) == FX_RHI_OK);
    }
    FX_CHECK(fx_rhi_set_color_space(device, surface, FX_RHI_COLOR_SPACE_SRGB) == FX_RHI_OK);
    fx_rhi_destroy_surface(device, surface);
    DestroyWindow(window);
}

/* A device that made a surface and never drew into it closes, its surface's
 * size following the window. The Direct3D 12 debug layer is on in this
 * process since the Direct3D 12 devices, and NVIDIA's Vulkan driver leaves
 * work behind for it to find in vkDestroyDevice where a device made a swap
 * chain and never presented. */
static void a_surface_never_drawn_into_closes(const fx_rhi_device_desc *desc) {
    fx_rhi_device *device;
    FX_REQUIRE(fx_rhi_device_open(desc, &device) == FX_RHI_OK);
    HWND window = CreateWindowExA(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, NULL, NULL, NULL, NULL);
    FX_REQUIRE(window != NULL);
    fx_rhi_surface_desc sd = {.native_window = (uintptr_t)window, .width = SIDE, .height = SIDE};
    fx_rhi_surface surface;
    FX_REQUIRE(fx_rhi_create_surface(device, &sd, &surface) == FX_RHI_OK);
    uint32_t width = 0, height = 0;
    FX_CHECK(fx_rhi_surface_size(device, surface, &width, &height) == FX_RHI_OK && width == SIDE && height == SIDE);
    FX_CHECK(fx_rhi_surface_format(device, surface) == FX_RHI_RGBA8_UNORM || fx_rhi_surface_format(device, surface) == FX_RHI_BGRA8_UNORM);
    enum { HALF = SIDE / 2 };
    FX_CHECK(SetWindowPos(window, NULL, 0, 0, HALF, HALF, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE));
    FX_CHECK(fx_rhi_resize_surface(device, surface, HALF, HALF) == FX_RHI_OK);
    FX_CHECK(fx_rhi_surface_size(device, surface, &width, &height) == FX_RHI_OK && width == HALF && height == HALF);
    fx_rhi_destroy_surface(device, surface);
    DestroyWindow(window);
    fx_rhi_device_close(device);
}
#endif

/* ---- Points ------------------------------------------------------------- */

/* Nothing is passed before it was handed over, on either queue, and asking
 * does not hand it over; a device that keeps no count is past everything. */
static void a_point_is_passed_once_the_card_is(fx_rhi_device *device) {
    fx_rhi_backend backend = fx_rhi_device_info(device).backend;
    bool counts = backend == FX_RHI_D3D12 || backend == FX_RHI_VULKAN;
    FX_CHECK(fx_rhi_point_passed(device, (fx_rhi_point){{0}}));
    fx_rhi_begin(device);
    FX_CHECK(submit(device) == FX_RHI_OK); /* an empty list is a list */
    fx_rhi_point point = fx_rhi_point_now(device);
    bool before = fx_rhi_point_passed(device, point), again = fx_rhi_point_passed(device, point);
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    fx_rhi_point after = fx_rhi_point_now(device);
    if (has(device, FX_RHI_FEATURE_ASYNC_COMPUTE)) {
        fx_rhi_fence done;
        fx_rhi_begin(device);
        FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, &done) == FX_RHI_OK);
        fx_rhi_point beside = fx_rhi_point_now(device);
        FX_CHECK(beside.values[FX_RHI_QUEUE_COMPUTE] == after.values[FX_RHI_QUEUE_COMPUTE] + 1);
        FX_CHECK(fx_rhi_wait_fence(device, done) == FX_RHI_OK);
    }
    fx_rhi_buffer word = storage(device, 0, 4, NULL);
    read_word(device, word, 0); /* waits for everything before it */
    bool passed = fx_rhi_point_passed(device, point);
    printf("  a point: %s while its list is open, %s once its bytes are back\n", before || again ? "passed" : "not passed", passed ? "passed" : "not passed");
    FX_CHECK(before == !counts && again == !counts && passed);
    FX_CHECK(!memcmp(&point, &after, sizeof point)); /* handing it over is no more work */
    fx_rhi_destroy_buffer(device, word);
}

/* ---- What is not bound -------------------------------------------------- */

/* What a submit binds is bound for it alone: the same shader in the next one
 * writes nowhere until that binds something too. */
static void what_is_not_bound_is_nothing(fx_rhi_device *device) {
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    if (!caps->limits.max_storage_textures || !(caps->formats[FX_RHI_RGBA8_UNORM].flags & FX_RHI_FORMAT_STORAGE)) return;
    static const uint32_t zero[GROUP], look_of[4] = {BIAS};
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof look_of, look_of);
    fx_rhi_buffer values = storage(device, 0, sizeof zero, zero), counter = storage(device, 0, 4, zero), drawn = storage(device, 0, 4, zero);
    fx_rhi_texture_desc desc = {.width = RAMP, .height = RAMP, .format = FX_RHI_RGBA8_UNORM,
                                .usage = FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_SAMPLED};
    fx_rhi_texture picture, t = target(device);
    FX_REQUIRE(said(device, fx_rhi_create_texture(device, &desc, &picture), "create_texture") == FX_RHI_OK);
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv)), ramp = compute_pipeline(device, ramp_hlsl, WORDS(ramp_spv)), count = {0};
    fx_rhi_shader_desc sd = {.hlsl = {.vertex = fullscreen_vertex_hlsl, .fragment = count_pixel_hlsl},
                             .spirv = {.vertex = WORDS(fullscreen_vertex_spv), .fragment = WORDS(count_pixel_spv)}};
    bool drawing = has(device, FX_RHI_FEATURE_GRAPHICS_STORAGE);
    if (drawing) count = draw_pipeline(device, &sd, false);
    fx_rhi_pass_desc pass = clear_to_black(t), wipe = clear_to_black(picture);
    for (int bound = 1; bound >= 0; bound--) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &wipe);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_buffer(device, drawn, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_set_pipeline(device, fill);
        fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
        if (bound) fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0), fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
        fx_rhi_cmd_dispatch(device, 1, 1, 1);
        fx_rhi_cmd_set_pipeline(device, ramp);
        if (bound) fx_rhi_cmd_set_storage_texture(device, 0, picture, 0);
        fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
        if (drawing) {
            fx_rhi_cmd_begin_pass(device, &pass);
            fx_rhi_cmd_set_pipeline(device, count);
            if (bound) fx_rhi_cmd_set_storage_buffer(device, 0, drawn, 0, 0);
            fx_rhi_cmd_draw(device, 3, 1, 0);
            fx_rhi_cmd_end_pass(device);
        }
        fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_READ);
        FX_CHECK(submit(device) == FX_RHI_OK);
    }
    uint32_t threads = read_word(device, counter, 0), fragments = read_word(device, drawn, 0);
    fx_rhi_subresource sub = {0, 0};
    FX_CHECK(said(device, fx_rhi_read_texture(device, picture, &sub, pixels, RAMP * RAMP * 4), "read_texture") == FX_RHI_OK);
    const uint8_t *last = pixel(RAMP - 1, RAMP - 1, RAMP);
    printf("  with nothing bound after: %u of %u threads counted, %u of %u pixels, %u drawn into the picture\n", threads, (unsigned)GROUP, fragments,
           (unsigned)(drawing ? SIDE * SIDE : 0), last[0]);
    FX_CHECK(threads == GROUP && fragments == (drawing ? SIDE * SIDE : 0) && last[0] == 0);
    fx_rhi_destroy_pipeline(device, fill), fx_rhi_destroy_pipeline(device, ramp);
    if (drawing) fx_rhi_destroy_pipeline(device, count);
    fx_rhi_destroy_texture(device, picture), fx_rhi_destroy_texture(device, t);
    fx_rhi_destroy_buffer(device, look), fx_rhi_destroy_buffer(device, values), fx_rhi_destroy_buffer(device, counter), fx_rhi_destroy_buffer(device, drawn);
}

/* And a uniform slot reads as zeros: fill adds what it reads there. */
static void a_uniform_slot_of_nobody_is_zero(fx_rhi_device *device) {
    static const uint32_t zero[GROUP], look_of[4] = {BIAS};
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof look_of, look_of);
    fx_rhi_buffer values = storage(device, 0, sizeof zero, zero), counter = storage(device, 0, 4, zero);
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv));
    uint32_t added[2];
    for (int bound = 1; bound >= 0; bound--) {
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_set_pipeline(device, fill);
        if (bound) fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
        fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
        fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
        fx_rhi_cmd_dispatch(device, 1, 1, 1);
        fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
        fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
        FX_CHECK(submit(device) == FX_RHI_OK);
        added[bound] = read_word(device, values, 0);
    }
    printf("  a uniform slot adds %u bound and %u with nothing there\n", added[1], added[0]);
    FX_CHECK(added[1] == BIAS && added[0] == 0);
    fx_rhi_destroy_pipeline(device, fill);
    fx_rhi_destroy_buffer(device, look), fx_rhi_destroy_buffer(device, values), fx_rhi_destroy_buffer(device, counter);
}

/* And within a submit: a binding ends with its pass, and a barrier lets go of
 * the slots that hold its resource for what it is no longer open to. The same
 * shaders then write nowhere, which reads as zero after it too, and read
 * another texture than that one. */
static void what_is_let_go_of_is_nothing(fx_rhi_device *device) {
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    static const uint32_t zero[GROUP], look_of[4] = {BIAS};
    fx_rhi_buffer look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof look_of, look_of);
    fx_rhi_buffer values = storage(device, 0, sizeof zero, zero), counter = storage(device, 0, 4, zero), drawn = storage(device, 0, 4, zero);
    fx_rhi_buffer doubled = storage(device, 0, sizeof zero, NULL);
    fx_rhi_pipeline fill = compute_pipeline(device, fill_hlsl, WORDS(fill_spv)), scale = compute_pipeline(device, scale_hlsl, WORDS(scale_spv));
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, fill);
    fx_rhi_cmd_set_uniform_buffer(device, 0, look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, values, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, counter, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, values, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_barrier_buffer(device, counter, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, doubled, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, scale); /* slot 0, which fill wrote into with nothing there, into slot 1 */
    fx_rhi_cmd_set_storage_buffer(device, 1, doubled, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(submit(device) == FX_RHI_OK);
    uint32_t threads = read_word(device, counter, 0), nothing[GROUP];
    FX_CHECK(said(device, fx_rhi_read_buffer(device, doubled, 0, nothing, sizeof nothing), "read_buffer") == FX_RHI_OK);
    uint32_t kept = 0;
    for (uint32_t i = 0; i < GROUP; i++) kept += nothing[i] != 0;
    printf("  a buffer after its barrier to READ: %u of %u threads counted, %u words written to nothing read back\n", threads, (unsigned)GROUP, kept);
    FX_CHECK(threads == GROUP && read_word(device, values, 4) == 3 + BIAS && !kept);
    fx_rhi_destroy_pipeline(device, fill), fx_rhi_destroy_pipeline(device, scale), fx_rhi_destroy_buffer(device, doubled);

    if (has(device, FX_RHI_FEATURE_GRAPHICS_STORAGE)) {
        fx_rhi_shader_desc sd = {.hlsl = {.vertex = fullscreen_vertex_hlsl, .fragment = count_pixel_hlsl},
                                 .spirv = {.vertex = WORDS(fullscreen_vertex_spv), .fragment = WORDS(count_pixel_spv)}};
        fx_rhi_pipeline count = draw_pipeline(device, &sd, false);
        fx_rhi_texture t = target(device);
        fx_rhi_pass_desc pass = clear_to_black(t);
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_buffer(device, drawn, FX_RHI_ACCESS_STORAGE);
        for (int bound = 1; bound >= 0; bound--) {
            fx_rhi_cmd_begin_pass(device, &pass);
            fx_rhi_cmd_set_pipeline(device, count);
            if (bound) fx_rhi_cmd_set_storage_buffer(device, 0, drawn, 0, 0);
            fx_rhi_cmd_draw(device, 3, 1, 0);
            fx_rhi_cmd_end_pass(device);
        }
        FX_CHECK(submit(device) == FX_RHI_OK);
        uint32_t fragments = read_word(device, drawn, 0);
        printf("  a buffer after its pass: %u of %u pixels\n", fragments, (unsigned)(SIDE * SIDE));
        FX_CHECK(fragments == SIDE * SIDE);
        fx_rhi_destroy_pipeline(device, count), fx_rhi_destroy_texture(device, t);
    }

    if (caps->limits.max_storage_textures && caps->formats[FX_RHI_RGBA8_UNORM].flags & FX_RHI_FORMAT_STORAGE) {
        enum { BLUE = 2 }; /* ramp's is a half in every texel, which neither black nor white is */
        fx_rhi_pipeline ramp = compute_pipeline(device, ramp_hlsl, WORDS(ramp_spv)), texel = compute_pipeline(device, texel_hlsl, WORDS(texel_spv));
        fx_rhi_texture_desc desc = {.width = RAMP, .height = RAMP, .format = FX_RHI_RGBA8_UNORM,
                                    .usage = FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_SAMPLED};
        fx_rhi_texture picture;
        fx_rhi_sampler sampler;
        fx_rhi_buffer texels[2] = {storage(device, 0, RAMP * RAMP * 4, NULL), storage(device, 0, RAMP * RAMP * 4, NULL)};
        FX_REQUIRE(said(device, fx_rhi_create_texture(device, &desc, &picture), "create_texture") == FX_RHI_OK);
        FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &sampler) == FX_RHI_OK);
        fx_rhi_pass_desc wipe = clear_to_black(picture);
        fx_rhi_begin(device);
        fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_STORAGE);
        fx_rhi_cmd_set_pipeline(device, ramp);
        fx_rhi_cmd_set_storage_texture(device, 0, picture, 0);
        fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
        fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_READ);
        fx_rhi_cmd_set_pipeline(device, texel);
        for (int i = 0; i < 2; i++) {
            fx_rhi_cmd_barrier_buffer(device, texels[i], FX_RHI_ACCESS_STORAGE);
            if (!i) fx_rhi_cmd_set_texture(device, 0, picture, sampler);
            else fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_STORAGE);
            fx_rhi_cmd_set_storage_buffer(device, 0, texels[i], 0, 0);
            fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
            fx_rhi_cmd_barrier_buffer(device, texels[i], FX_RHI_ACCESS_READ);
        }
        fx_rhi_cmd_barrier_texture(device, picture, FX_RHI_ACCESS_READ);
        fx_rhi_cmd_begin_pass(device, &wipe);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_cmd_set_pipeline(device, ramp);
        fx_rhi_cmd_dispatch(device, RAMP_GROUPS, RAMP_GROUPS, 1);
        FX_CHECK(submit(device) == FX_RHI_OK);
        uint32_t last = (RAMP * RAMP - 1) * 4, read[2] = {read_word(device, texels[0], last), read_word(device, texels[1], last)};
        fx_rhi_subresource sub = {0, 0};
        FX_CHECK(said(device, fx_rhi_read_texture(device, picture, &sub, pixels, RAMP * RAMP * 4), "read_texture") == FX_RHI_OK);
        const uint8_t *drawn_last = pixel(RAMP - 1, RAMP - 1, RAMP);
        printf("  a texture after its barrier to STORAGE is read as %08x, not %08x; after one to READ %u is drawn into it\n", read[1], read[0], drawn_last[0]);
        uint8_t half = (uint8_t)(read[0] >> 8 * BLUE), other = (uint8_t)(read[1] >> 8 * BLUE);
        FX_CHECK((half == 127 || half == 128) && (other == 0 || other == WHITE) && drawn_last[0] == 0);
        fx_rhi_destroy_pipeline(device, ramp), fx_rhi_destroy_pipeline(device, texel);
        fx_rhi_destroy_texture(device, picture), fx_rhi_destroy_sampler(device, sampler);
        fx_rhi_destroy_buffer(device, texels[0]), fx_rhi_destroy_buffer(device, texels[1]);
    }
    fx_rhi_destroy_buffer(device, look), fx_rhi_destroy_buffer(device, values), fx_rhi_destroy_buffer(device, counter), fx_rhi_destroy_buffer(device, drawn);
}

/* ---- Each device -------------------------------------------------------- */

static void features_line(fx_rhi_device *device) {
    static const char *const names[] = {"compute", "graphics-storage", "indirect", "indirect-count", "mesh", "bindless", "async-compute", "pipeline-cache", "hdr",
                                        "upscale", "shading-rate"};
    printf("    has:");
    for (uint32_t bit = 0; bit < sizeof names / sizeof names[0]; bit++)
        if (has(device, FX_RHI_FEATURE_COMPUTE << bit)) printf(" %s", names[bit]);
    printf("\n");
}

/* A device without compute refuses all of it, and makes nothing for it. */
static void none_of_it(fx_rhi_device *device) {
    fx_rhi_shader shader;
    fx_rhi_shader_desc sd = {.hlsl = {.compute = fill_hlsl}, .spirv = {.compute = WORDS(fill_spv)}};
    FX_CHECK(fx_rhi_create_shader(device, &sd, &shader) == FX_RHI_UNSUPPORTED);
    fx_rhi_buffer buffer;
    FX_CHECK(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_STORAGE_BUFFER, .size = 16}, &buffer) == FX_RHI_UNSUPPORTED);
    fx_rhi_begin(device);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    fx_rhi_bindless table;
    FX_CHECK(fx_rhi_create_bindless(device, &(fx_rhi_bindless_desc){.textures = 1}, &table) == FX_RHI_UNSUPPORTED);
}

static void on(fx_rhi_backend backend, const fx_rhi_gl_hooks *gl, bool software, fx_rhi_adapter adapter) {
    fx_rhi_device_desc desc = {.backend = backend, .gl = gl, .debug = true, .software = software, .adapter = adapter};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
        printf("compute: no %d device here, passed over\n", (int)backend);
        return;
    }
    printf("compute: %s on %s\n", fx_rhi_device_info(device).name, fx_rhi_device_info(device).renderer);
    features_line(device);
    if (!has(device, FX_RHI_FEATURE_COMPUTE)) {
        none_of_it(device);
        fx_rhi_device_close(device);
        return;
    }
    a_dispatch_fills_a_buffer(device);
    a_dispatch_reads_part_of_a_buffer(device);
    a_buffer_bound_in_another_slot_is_written(device);
    the_core_refuses_compute_misused(device);
    a_dispatch_writes_and_reads_a_texture(device);
    a_draw_writes_storage(device);
    what_is_not_bound_is_nothing(device);
    a_uniform_slot_of_nobody_is_zero(device);
    what_is_let_go_of_is_nothing(device);
    a_point_is_passed_once_the_card_is(device);
    indirect_draws_read_their_arguments(device);
    meshlets_draw(device);
    a_table_picks_by_index(device);
    the_compute_queue_runs_beside(device);
    a_picture_sets_the_shading_rate(device);
#if defined(_WIN32)
    a_surface_changes_colour_space(device);
#endif
    bool caches = has(device, FX_RHI_FEATURE_PIPELINE_CACHE);
    fx_rhi_device_close(device);
    if (caches) pipelines_are_kept(&desc);
#if defined(_WIN32)
    a_surface_never_drawn_into_closes(&desc);
#endif
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0); /* in order with the failures on stderr */
    rhi_gl_window window;
    if (rhi_gl_window_open(&window, SIDE, false)) {
        on(FX_RHI_GL, &window.hooks, false, FX_RHI_ADAPTER_HIGH_PERFORMANCE);
        rhi_gl_window_close(&window);
    } else {
        printf("compute: no OpenGL context here, passed over\n");
    }
    static const fx_rhi_backend backends[] = {FX_RHI_D3D11, FX_RHI_D3D12, FX_RHI_VULKAN};
    for (size_t i = 0; i < sizeof backends / sizeof backends[0]; i++) {
        on(backends[i], NULL, false, FX_RHI_ADAPTER_HIGH_PERFORMANCE);
        on(backends[i], NULL, false, FX_RHI_ADAPTER_LOW_POWER);
        on(backends[i], NULL, true, FX_RHI_ADAPTER_HIGH_PERFORMANCE); /* WARP; a CPU Vulkan where there is one */
    }
    return fx_test_result("fluxion_rhi beyond drawing");
}
