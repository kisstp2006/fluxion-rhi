/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The WebGL backend against Fluxion WebGL's recording stub: what it said to
 * the page, which way it flipped each rectangle, what it gave back, and the
 * values it works out before it calls (caps, sampler state, pointers moved
 * for a base vertex). Whether the picture is right is a browser's question. */
#include <string.h>

#include "WebGL/fluxion_rhi_webgl.h"
#include "fluxion_test.h"
#include "fluxion_webgl_stub.h"

#define S (fx_webgl_stub())

static fx_rhi_device *open_device(bool debug) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_WEBGL, .debug = debug};
    fx_rhi_device *device = NULL;
    FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
    return device;
}

static fx_rhi_texture texture(fx_rhi_device *device, fx_rhi_format format, uint32_t width, uint32_t height, uint32_t mips, uint32_t usage) {
    fx_rhi_texture_desc desc = {.width = width, .height = height, .mip_levels = mips, .format = format, .usage = usage};
    fx_rhi_texture t;
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    return t;
}
#define TARGET (FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET)

static const fx_rhi_shader_desc glsl_es = {.glsl_es = {.vertex = "#version 300 es\nvoid main(){}", .fragment = "#version 300 es\nvoid main(){}"}};

static fx_rhi_shader shader(fx_rhi_device *device) {
    fx_rhi_shader s;
    FX_REQUIRE(fx_rhi_create_shader(device, &glsl_es, &s) == FX_RHI_OK);
    return s;
}

/* Position from slot 0 a vertex at a time, a colour from slot 1 an instance at a time. */
static const fx_rhi_vertex_buffer_layout two_slots[] = {{12, FX_RHI_PER_VERTEX}, {16, FX_RHI_PER_INSTANCE}};
static const fx_rhi_vertex_attribute two_attributes[] = {{0, FX_RHI_FLOAT3, 0, 0}, {1, FX_RHI_FLOAT4, 0, 1}};

static fx_rhi_pipeline pipeline(fx_rhi_device *device, fx_rhi_shader s, fx_rhi_format color, fx_rhi_format depth) {
    fx_rhi_pipeline_desc desc = {.shader = s, .attributes = two_attributes, .attribute_count = 2, .buffers = two_slots, .buffer_count = 2,
                                 .color_formats = {color}, .depth_format = depth};
    fx_rhi_pipeline p;
    FX_REQUIRE(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_OK);
    return p;
}

static fx_rhi_buffer buffer(fx_rhi_device *device, fx_rhi_buffer_kind kind, size_t size) {
    fx_rhi_buffer_desc desc = {.kind = kind, .size = size};
    fx_rhi_buffer b;
    FX_REQUIRE(fx_rhi_create_buffer(device, &desc, &b) == FX_RHI_OK);
    return b;
}

static fx_rhi_pass_desc into(fx_rhi_texture color, fx_rhi_texture depth) {
    fx_rhi_pass_desc pass = {0};
    if (color.bits) pass.color_count = 1, pass.colors[0] = fx_rhi_color_to_texture(color);
    if (depth.bits) pass.depth = fx_rhi_depth_to(depth);
    return pass;
}

static bool flags(fx_rhi_format_support s, uint8_t want) { return s.flags == want; }

/* ---- Opening and caps ---------------------------------------------------- */

static void a_device_opens_on_webgl_2_and_says_what_it_is(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_info info = fx_rhi_device_info(device);
    FX_CHECK(info.backend == FX_RHI_WEBGL);
    FX_CHECK(!strcmp(info.renderer, "Fluxion WebGL stub"));
    fx_rhi_device_close(device);
    /* The probes gave back what they made. */
    FX_CHECK(S->live_objects == 0);
}

static void the_caps_are_the_contexts_and_what_the_binding_lacks(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(caps->limits.max_texture_2d == 2048 && caps->limits.max_texture_cube == 2048);
    FX_CHECK(caps->limits.max_texture_3d == 256 && caps->limits.max_texture_layers == 256);
    /* No drawBuffers, and the anisotropy extension is not on. */
    FX_CHECK(caps->limits.max_color_attachments == 1 && caps->limits.max_anisotropy == 1);
    FX_CHECK(caps->limits.uniform_offset_alignment == 256);
    FX_CHECK(caps->features == FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT);

    /* The stub calls every framebuffer complete and multisamples 1, 2 and 4. */
    fx_rhi_format_support rgba8 = caps->formats[FX_RHI_RGBA8_UNORM];
    FX_CHECK(flags(rgba8, 31) && rgba8.sample_counts == 7 && rgba8.dimensions == 0xF);
    FX_CHECK(!memcmp(&rgba8, &caps->formats[FX_RHI_BGRA8_UNORM_SRGB], sizeof rgba8));
    /* 32-bit float reads and draws, is not filtered or blended, so has no chain. */
    FX_CHECK(flags(caps->formats[FX_RHI_RGBA32_FLOAT], FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_RENDER_TARGET));
    FX_CHECK(flags(caps->formats[FX_RHI_RGBA16_FLOAT], 31));
    /* Depth is filtered by a sampler that compares, and is never a volume. */
    fx_rhi_format_support depth = caps->formats[FX_RHI_DEPTH32_FLOAT];
    FX_CHECK(flags(depth, FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE | FX_RHI_FORMAT_RENDER_TARGET));
    FX_CHECK(!(depth.dimensions >> FX_RHI_D3 & 1) && depth.dimensions >> FX_RHI_D2_ARRAY & 1);
    /* No extension switched on: no compressed format; no whole numbers at all. */
    FX_CHECK(caps->formats[FX_RHI_R8_UINT].flags == 0 && caps->formats[FX_RHI_R8_UINT].dimensions == 0);
    FX_CHECK(caps->formats[FX_RHI_BC1_RGBA_UNORM].flags == 0 && caps->formats[FX_RHI_ASTC_4X4_UNORM].flags == 0);
    fx_rhi_device_close(device);
}

static void a_format_that_does_not_draw_takes_its_chain_and_samples_with_it(void) {
    fx_rhi_format_support yes = fx_rhi__webgl_support_for(FX_RHI_RGBA16_FLOAT, false, true, 5);
    fx_rhi_format_support no = fx_rhi__webgl_support_for(FX_RHI_RGBA16_FLOAT, false, false, 0);
    FX_CHECK(flags(yes, 31) && yes.sample_counts == 5);
    FX_CHECK(flags(no, FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE) && no.sample_counts == 0);
    /* Every compressed format is in an extension, and nothing else is. */
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++)
        FX_CHECK(!fx_rhi__webgl_extension_of((fx_rhi_format)f) == !fx_rhi_format_is_compressed((fx_rhi_format)f));
}

static void with_its_extension_on_bc1_is_sampled_and_goes_over_as_blocks(void) {
    fx_webgl_stub_reset();
    static const char *const on[] = {"WEBGL_compressed_texture_s3tc"};
    S->extensions = on, S->extension_count = 1;
    fx_rhi_device *device = open_device(false);
    fx_rhi_format_support bc1 = fx_rhi_device_caps(device)->formats[FX_RHI_BC1_RGBA_UNORM];
    FX_CHECK(flags(bc1, FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE) && bc1.dimensions == (1 << FX_RHI_D2 | 1 << FX_RHI_CUBE));
    FX_CHECK(fx_rhi_device_caps(device)->formats[FX_RHI_BC1_RGBA_UNORM_SRGB].flags == 0);

    /* An 8 x 8 with its two levels: level zero given, level one made of zeros. */
    uint8_t blocks[32];
    memset(blocks, 0x5a, sizeof blocks);
    fx_rhi_texture_desc desc = {.width = 8, .height = 8, .mip_levels = 2, .format = FX_RHI_BC1_RGBA_UNORM, .data = blocks, .data_size = 32};
    fx_rhi_texture t;
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    FX_CHECK(S->image.internal_format == 0x83F1 && S->image.width == 4 && S->image.len == 8 && S->image.first[0] == 0);
    fx_rhi_texture_region region = {0, 4, 4, 0, 4, 4, 1};
    FX_CHECK(fx_rhi_write_texture(device, t, &region, blocks, 8, 0, 0) == FX_RHI_OK);
    FX_CHECK(S->image.len == 8 && S->image.first[0] == 0x5a);
    fx_rhi_device_close(device);
}

/* ---- What is made and given back ----------------------------------------- */

static void everything_made_is_given_back(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_shader s = shader(device);
    fx_rhi_pipeline_desc four = {.shader = s, .attributes = two_attributes, .attribute_count = 2, .buffers = two_slots, .buffer_count = 2,
                                 .color_formats = {FX_RHI_RGBA8_UNORM}, .samples = 4};
    fx_rhi_pipeline p;
    FX_REQUIRE(fx_rhi_create_pipeline(device, &four, &p) == FX_RHI_OK);
    fx_rhi_texture color = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    fx_rhi_texture msaa_color;
    fx_rhi_texture_desc msaa = {.width = 8, .height = 8, .samples = 4, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET};
    FX_REQUIRE(fx_rhi_create_texture(device, &msaa, &msaa_color) == FX_RHI_OK);
    fx_rhi_sampler sampler;
    FX_REQUIRE(fx_rhi_create_sampler(device, &(fx_rhi_sampler_desc){0}, &sampler) == FX_RHI_OK);
    fx_rhi_buffer vertices = buffer(device, FX_RHI_VERTEX_BUFFER, 64), instances = buffer(device, FX_RHI_VERTEX_BUFFER, 64);
    fx_rhi_surface surface;
    FX_REQUIRE(fx_rhi_create_surface(device, &(fx_rhi_surface_desc){0}, &surface) == FX_RHI_OK);
    /* The canvas is one: a second is refused. */
    fx_rhi_surface again;
    FX_CHECK(fx_rhi_create_surface(device, &(fx_rhi_surface_desc){0}, &again) == FX_RHI_UNSUPPORTED);

    fx_rhi_pass_desc pass = into(msaa_color, (fx_rhi_texture){0});
    pass.colors[0].resolve_texture = color;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, p);
    fx_rhi_cmd_set_vertex_buffer(device, 0, vertices, 0);
    fx_rhi_cmd_set_vertex_buffer(device, 1, instances, 0);
    fx_rhi_cmd_set_texture(device, 0, color, sampler);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_device_close(device);
    FX_CHECK(S->live_objects == 0);
}

static void a_buffer_is_given_its_size_and_a_uniform_one_is_rounded_to_sixteen(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    buffer(device, FX_RHI_VERTEX_BUFFER, 20);
    FX_CHECK(S->buffer_size == 20);
    buffer(device, FX_RHI_UNIFORM_BUFFER, 20);
    FX_CHECK(S->buffer_size == 32);
    /* Data for the whole of it goes over with it. */
    const uint8_t data[4] = {9, 8, 7, 6};
    fx_rhi_buffer b;
    FX_REQUIRE(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.size = 4, .data = data, .data_size = 4}, &b) == FX_RHI_OK);
    FX_CHECK(S->upload_len == 4 && S->upload[0] == 9);
    fx_rhi_device_close(device);
}

static void a_shader_destroyed_before_its_pipeline_is_kept_until_the_pipeline_goes(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    uint32_t before = S->live_objects;
    fx_rhi_shader s = shader(device);
    fx_rhi_pipeline p = pipeline(device, s, FX_RHI_RGBA8_UNORM, FX_RHI_FORMAT_NONE);
    fx_rhi_destroy_shader(device, s);
    FX_CHECK(S->live_objects == before + 2); /* the program and the vertex array */
    fx_rhi_destroy_pipeline(device, p);
    FX_CHECK(S->live_objects == before);
    fx_rhi_device_close(device);
}

/* ---- Shaders and pipelines ----------------------------------------------- */

static void a_shader_needs_glsl_es_and_a_failed_one_is_the_drivers_words(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_shader s;
    fx_rhi_shader_desc desktop = {.glsl = glsl_es.glsl_es};
    FX_CHECK(fx_rhi_create_shader(device, &desktop, &s) == FX_RHI_SHADER_FAILED);
    FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "glsl_es") != NULL);
    uint32_t live = S->live_objects;
    S->fail_compile = true;
    FX_CHECK(fx_rhi_create_shader(device, &glsl_es, &s) == FX_RHI_SHADER_FAILED);
    FX_CHECK(strstr(fx_rhi_device_diagnostics(device), "syntax error") != NULL);
    FX_CHECK(S->live_objects == live);
    fx_rhi_device_close(device);
}

static void blocks_and_samplers_are_bound_by_name_when_the_pipeline_is_made(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_shader s = shader(device);
    /* A name starting with an underscore the stub's program has not got. */
    const char *const blocks[] = {"_Dropped", "Tint"};
    fx_rhi_pipeline_desc desc = {.shader = s, .uniform_blocks = blocks, .uniform_block_count = 2, .color_formats = {FX_RHI_RGBA8_UNORM}};
    fx_rhi_pipeline p;
    FX_REQUIRE(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_OK);
    FX_CHECK(S->block_binding.binding == 1);
    /* Two colours is what WebGL here cannot write. */
    desc.color_formats[1] = FX_RHI_RGBA8_UNORM;
    FX_CHECK(fx_rhi_create_pipeline(device, &desc, &p) != FX_RHI_OK);
    fx_rhi_device_close(device);
}

/* ---- Submitting ---------------------------------------------------------- */

static void rectangles_count_from_the_top_left_of_what_is_drawn(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    /* Level one of a 128 x 64 is 64 x 32. */
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 128, 64, 2, TARGET);
    fx_rhi_pass_desc pass = into(t, (fx_rhi_texture){0});
    pass.colors[0].mip_level = 1;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->viewport[2] == 64 && S->viewport[3] == 32);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_viewport(device, (fx_rhi_viewport){8, 4, 16, 8, 0.25f, 0.75f});
    fx_rhi_cmd_set_scissor(device, &(fx_rhi_rect){2, 3, 10, 5});
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->viewport[0] == 8 && S->viewport[1] == 20 && S->viewport[2] == 16 && S->viewport[3] == 8);
    FX_CHECK(S->depth_range[0] == 0.25f && S->depth_range[1] == 0.75f);
    FX_CHECK(S->scissor[0] == 2 && S->scissor[1] == 24 && S->scissor[2] == 10 && S->scissor[3] == 5);
    fx_rhi_device_close(device);
}

static void a_depth_only_pass_is_as_big_as_its_depth_image(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture depth = texture(device, FX_RHI_DEPTH32_FLOAT, 32, 16, 1, FX_RHI_USAGE_RENDER_TARGET);
    fx_rhi_pass_desc pass = into((fx_rhi_texture){0}, depth);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->viewport[2] == 32 && S->viewport[3] == 16);
    fx_rhi_device_close(device);
}

/* A pass into t with p bound, its two slots set, and n indexed draws at the given base vertices. */
static void record_draws(fx_rhi_device *device, fx_rhi_texture t, fx_rhi_pipeline p, fx_rhi_buffer vertices, fx_rhi_buffer instances,
                         fx_rhi_buffer indices, const int32_t *bases, int n) {
    fx_rhi_pass_desc pass = into(t, (fx_rhi_texture){0});
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_vertex_buffer(device, 0, vertices, 0);
    fx_rhi_cmd_set_vertex_buffer(device, 1, instances, 0);
    fx_rhi_cmd_set_index_buffer(device, indices, FX_RHI_INDEX_U16);
    for (int i = 0; i < n; i++) {
        fx_rhi_cmd_set_pipeline(device, p);
        fx_rhi_cmd_draw_indexed(device, 3, 2, 1, bases[i]);
    }
    fx_rhi_cmd_end_pass(device);
}

static void a_base_vertex_moves_the_per_vertex_pointers_and_not_the_others(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    fx_rhi_pipeline p = pipeline(device, shader(device), FX_RHI_RGBA8_UNORM, FX_RHI_FORMAT_NONE);
    fx_rhi_buffer vertices = buffer(device, FX_RHI_VERTEX_BUFFER, 1024), instances = buffer(device, FX_RHI_VERTEX_BUFFER, 64);
    fx_rhi_buffer indices = buffer(device, FX_RHI_INDEX_BUFFER, 64);

    /* The second draw points slot 0 five vertices on, and slot 1 not again. */
    record_draws(device, t, p, vertices, instances, indices, (const int32_t[]){0, 5}, 2);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->attribute.index == 0 && S->attribute.offset == 60 && S->attribute.stride == 12 && S->attribute.size == 3);
    /* With instancing, too, and the first index in bytes. */
    FX_CHECK(S->draw.instances == 2 && S->draw.offset == 2 && S->draw_calls == 2);

    /* What has no pointer to become is refused. */
    record_draws(device, t, p, vertices, instances, indices, (const int32_t[]){-1}, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    fx_rhi_device_close(device);
}

static void what_the_context_already_has_is_not_said_again(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    fx_rhi_pipeline p = pipeline(device, shader(device), FX_RHI_RGBA8_UNORM, FX_RHI_FORMAT_NONE);
    fx_rhi_buffer vertices = buffer(device, FX_RHI_VERTEX_BUFFER, 256), instances = buffer(device, FX_RHI_VERTEX_BUFFER, 64);
    fx_rhi_buffer indices = buffer(device, FX_RHI_INDEX_BUFFER, 64);

    /* Once for the vertex array to be set up, once to count. */
    record_draws(device, t, p, vertices, instances, indices, (const int32_t[]){0}, 1);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    record_draws(device, t, p, vertices, instances, indices, (const int32_t[]){0}, 1);
    uint32_t start = S->calls;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    uint32_t one = S->calls - start;
    /* The same pipeline and buffers again: the draw is the only call more. */
    record_draws(device, t, p, vertices, instances, indices, (const int32_t[]){0, 0, 0}, 3);
    start = S->calls;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->calls - start == one + 2);
    fx_rhi_device_close(device);
}

static void an_integer_attribute_is_read_as_integers(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    const fx_rhi_vertex_attribute ids = {3, FX_RHI_UINT, 4, 0};
    const fx_rhi_vertex_buffer_layout slot = {8, FX_RHI_PER_VERTEX};
    fx_rhi_pipeline_desc desc = {.shader = shader(device), .attributes = &ids, .attribute_count = 1, .buffers = &slot, .buffer_count = 1,
                                 .color_formats = {FX_RHI_RGBA8_UNORM}};
    fx_rhi_pipeline p;
    FX_REQUIRE(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_OK);
    fx_rhi_pass_desc pass = into(t, (fx_rhi_texture){0});
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, p);
    fx_rhi_cmd_set_vertex_buffer(device, 0, buffer(device, FX_RHI_VERTEX_BUFFER, 64), 16);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->attribute.integer && S->attribute.index == 3 && S->attribute.size == 1 && S->attribute.type == FX_WEBGL_UNSIGNED_INT);
    FX_CHECK(S->attribute.offset == 20 && S->attribute.stride == 8);
    fx_rhi_device_close(device);
}

static void a_uniform_buffer_is_bound_whole_as_the_base_and_a_part_as_a_range(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    fx_rhi_buffer u = buffer(device, FX_RHI_UNIFORM_BUFFER, 1024);
    fx_rhi_pass_desc pass = into(t, (fx_rhi_texture){0});
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_uniform_buffer(device, 2, u, 0, 0);
    fx_rhi_cmd_set_uniform_buffer(device, 3, u, 256, 64);
    fx_rhi_cmd_set_uniform_buffer(device, 4, u, 512, 0);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->uniform_buffers[2] && S->uniform_ranges[2][0] == 0 && S->uniform_ranges[2][1] == 0);
    FX_CHECK(S->uniform_ranges[3][0] == 256 && S->uniform_ranges[3][1] == 64);
    FX_CHECK(S->uniform_ranges[4][0] == 512 && S->uniform_ranges[4][1] == 512);
    fx_rhi_device_close(device);
}

static void a_readback_is_what_the_pass_cleared_to(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 2, 2, 1, TARGET);
    fx_rhi_pass_desc pass = into(t, (fx_rhi_texture){0});
    pass.colors[0].clear_color[0] = 1, pass.colors[0].clear_color[1] = 0.5f;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    uint8_t pixels[16];
    FX_REQUIRE(fx_rhi_read_texture(device, t, &(fx_rhi_subresource){0, 0}, pixels, sizeof pixels) == FX_RHI_OK);
    for (int i = 0; i < 4; i++) FX_CHECK(pixels[i * 4] == 255 && pixels[i * 4 + 1] == 128 && pixels[i * 4 + 2] == 0 && pixels[i * 4 + 3] == 255);
    /* One channel reads back as a grey. */
    fx_rhi_texture r = texture(device, FX_RHI_R8_UNORM, 2, 2, 1, TARGET);
    FX_REQUIRE(fx_rhi_read_texture(device, r, &(fx_rhi_subresource){0, 0}, pixels, sizeof pixels) == FX_RHI_OK);
    FX_CHECK(pixels[0] == 255 && pixels[1] == 255 && pixels[2] == 255);
    fx_rhi_device_close(device);
}

static void debug_drains_the_error_queue_after_a_submit(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(true);
    fx_rhi_begin(device);
    S->pending_error = FX_WEBGL_INVALID_OPERATION;
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_FAILED);
    fx_rhi_begin(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void the_shared_framebuffer_is_made_once_and_lets_a_texture_go(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture a = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET), b = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET);
    uint32_t before = S->live_objects;
    fx_rhi_pass_desc first = into(a, (fx_rhi_texture){0}), second = into(b, (fx_rhi_texture){0});
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &first);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_begin_pass(device, &second);
    fx_rhi_cmd_end_pass(device);
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->live_objects == before + 1);
    /* The same image again is attached already: nothing but the pass's own calls. */
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &second);
    fx_rhi_cmd_end_pass(device);
    uint32_t start = S->calls;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    uint32_t again = S->calls - start;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &first);
    fx_rhi_cmd_end_pass(device);
    start = S->calls;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->calls - start == again + 2); /* attached, and checked */
    fx_rhi_destroy_texture(device, a);
    fx_rhi_destroy_texture(device, b);
    fx_rhi_device_close(device);
    FX_CHECK(S->live_objects == 0);
}

/* ---- Textures ------------------------------------------------------------ */

static void a_bgra_texture_goes_in_as_rgba(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    const uint8_t texel[4] = {1, 2, 3, 4};
    fx_rhi_texture_desc desc = {.width = 1, .height = 1, .format = FX_RHI_BGRA8_UNORM, .data = texel, .data_size = 4};
    fx_rhi_texture t;
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    FX_CHECK(S->image.internal_format == 0x8058 && S->image.format == FX_WEBGL_RGBA);
    FX_CHECK(!memcmp(S->image.first, (uint8_t[]){3, 2, 1, 4}, 4));
    fx_rhi_device_close(device);
}

static void a_texture_is_made_with_every_level_and_a_write_goes_with_its_pitch(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    uint8_t data[8 * 4 * 4] = {7};
    fx_rhi_texture_desc desc = {.width = 4, .height = 4, .mip_levels = 3, .format = FX_RHI_RGBA8_UNORM, .data = data, .data_size = 64};
    fx_rhi_texture t;
    uint32_t start = S->calls;
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    /* Made, bound, three levels, and its three parameters. */
    FX_CHECK(S->calls - start == 1 + 1 + 3 + 3);
    FX_CHECK(S->image.width == 1 && S->image.len == 0); /* the last level, empty */
    /* A corner of level zero from rows 32 bytes apart: eight texels, so a row length, not a copy. */
    fx_rhi_texture_region corner = {0, 1, 1, 0, 2, 2, 1};
    FX_CHECK(fx_rhi_write_texture(device, t, &corner, data, sizeof data, 32, 0) == FX_RHI_OK);
    FX_CHECK(S->image.width == 2 && S->image.len == 32 + 8);
    /* A pitch not whole texels is gathered tight. */
    FX_CHECK(fx_rhi_write_texture(device, t, &corner, data, sizeof data, 10, 0) == FX_RHI_OK);
    FX_CHECK(S->image.len == 16);
    fx_rhi_device_close(device);
}

static void a_cube_goes_a_face_at_a_time_and_a_volume_all_at_once(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    uint8_t data[6 * 16] = {0};
    fx_rhi_texture_desc cube = {.dimension = FX_RHI_CUBE, .width = 2, .height = 2, .format = FX_RHI_RGBA8_UNORM, .data = data, .data_size = sizeof data};
    fx_rhi_texture t;
    uint32_t start = S->calls;
    FX_REQUIRE(fx_rhi_create_texture(device, &cube, &t) == FX_RHI_OK);
    FX_CHECK(S->calls - start == 1 + 1 + 6 + 3);
    fx_rhi_texture_region faces = {0, 0, 0, 2, 2, 2, 3};
    start = S->calls;
    FX_CHECK(fx_rhi_write_texture(device, t, &faces, data, 48, 0, 0) == FX_RHI_OK);
    FX_CHECK(S->calls - start == 1 + 3);

    fx_rhi_texture_desc array = {.dimension = FX_RHI_D2_ARRAY, .width = 2, .height = 2, .depth_or_layers = 3, .format = FX_RHI_RGBA8_UNORM,
                                 .data = data, .data_size = 48};
    start = S->calls;
    FX_REQUIRE(fx_rhi_create_texture(device, &array, &t) == FX_RHI_OK);
    /* Made, bound, its level, all three slices in one call, and its three parameters. */
    FX_CHECK(S->calls - start == 1 + 1 + 1 + 1 + 3);
    FX_CHECK(S->image.len == 48);
    fx_rhi_device_close(device);
}

static void generating_mips_is_a_bind_and_a_call(void) {
    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture t = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, FX_RHI_FULL_MIPS, TARGET);
    fx_rhi_begin(device);
    fx_rhi_cmd_generate_mips(device, t);
    uint32_t start = S->calls;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->calls - start == 2 + 1); /* and the canvas bound back after */
    fx_rhi_device_close(device);
}

/* ---- Samplers ------------------------------------------------------------ */

static void a_sampler_is_the_state_its_description_turns_into(void) {
    fx_rhi_sampler_desc desc = {FX_RHI_LINEAR, FX_RHI_NEAREST, FX_RHI_MIP_LINEAR, FX_RHI_REPEAT, FX_RHI_CLAMP, FX_RHI_MIRROR, 8, FX_RHI_LESS,
                                FX_RHI_OPAQUE_BLACK, 0.5f, 3.2f, 0};
    int32_t params[WEBGL_SAMPLER_PARAMS][2];
    uint32_t n = fx_rhi__webgl_sampler_params(&desc, 4, params);
    const int32_t want[][2] = {
        {FX_WEBGL_TEXTURE_MIN_FILTER, FX_WEBGL_LINEAR_MIPMAP_LINEAR}, {FX_WEBGL_TEXTURE_MAG_FILTER, FX_WEBGL_NEAREST},
        {FX_WEBGL_TEXTURE_WRAP_S, FX_WEBGL_REPEAT}, {FX_WEBGL_TEXTURE_WRAP_T, FX_WEBGL_CLAMP_TO_EDGE}, {FX_WEBGL_TEXTURE_WRAP_R, FX_WEBGL_MIRRORED_REPEAT},
        {WEBGL_TEXTURE_MIN_LOD, 0}, {WEBGL_TEXTURE_MAX_LOD, 4}, {WEBGL_TEXTURE_COMPARE_MODE, WEBGL_COMPARE_REF_TO_TEXTURE},
        {WEBGL_TEXTURE_COMPARE_FUNC, FX_WEBGL_LESS}, {WEBGL_TEXTURE_MAX_ANISOTROPY, 4},
    };
    FX_REQUIRE(n == sizeof want / sizeof want[0]);
    FX_CHECK(!memcmp(params, want, sizeof want));
    /* No comparison and no anisotropy: neither is said. */
    desc.compare = FX_RHI_COMPARE_DEFAULT;
    FX_CHECK(fx_rhi__webgl_sampler_params(&desc, 1, params) == 7);
}

static void a_level_range_is_whole_levels_never_narrower_than_asked(void) {
    FX_CHECK(fx_rhi__webgl_lod_param(0.5f, false) == 0 && fx_rhi__webgl_lod_param(0.5f, true) == 1);
    FX_CHECK(fx_rhi__webgl_lod_param(-2.5f, false) == -3 && fx_rhi__webgl_lod_param(3, true) == 3);
    FX_CHECK(fx_rhi__webgl_lod_param(5000, true) == WEBGL_LOD_LIMIT && fx_rhi__webgl_lod_param(-5000, false) == -WEBGL_LOD_LIMIT);
}

static void a_texture_a_linear_read_would_blacken_gets_the_nearest_twin(void) {
    fx_rhi_sampler_desc linear = {0}, compares = {.compare = FX_RHI_LESS}, nearest = {.min_filter = FX_RHI_NEAREST, .mag_filter = FX_RHI_NEAREST, .mip_filter = FX_RHI_MIP_NEAREST};
    FX_CHECK(fx_rhi__webgl_needs_unfiltered(&linear, false) && !fx_rhi__webgl_needs_unfiltered(&linear, true));
    FX_CHECK(!fx_rhi__webgl_needs_unfiltered(&compares, false) && !fx_rhi__webgl_needs_unfiltered(&nearest, false));

    fx_webgl_stub_reset();
    fx_rhi_device *device = open_device(false);
    fx_rhi_texture color = texture(device, FX_RHI_RGBA8_UNORM, 8, 8, 1, TARGET), depth = texture(device, FX_RHI_DEPTH32_FLOAT, 8, 8, 1, TARGET);
    fx_rhi_sampler s;
    FX_REQUIRE(fx_rhi_create_sampler(device, &linear, &s) == FX_RHI_OK);
    fx_rhi_pass_desc pass = into(color, (fx_rhi_texture){0});
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_texture(device, 0, color, s);
    fx_rhi_cmd_set_texture(device, 1, depth, s);
    fx_rhi_cmd_set_texture(device, 2, depth, s);
    fx_rhi_cmd_end_pass(device);
    uint32_t live = S->live_objects;
    FX_REQUIRE(fx_rhi_submit(device) == FX_RHI_OK);
    FX_CHECK(S->samplers[0] && S->samplers[1] && S->samplers[1] != S->samplers[0] && S->samplers[2] == S->samplers[1]);
    FX_CHECK(S->live_objects == live + 2); /* the pass's framebuffer, and the twin made once */
    fx_rhi_device_close(device);
    FX_CHECK(S->live_objects == 0);
}

int main(void) {
    a_device_opens_on_webgl_2_and_says_what_it_is();
    the_caps_are_the_contexts_and_what_the_binding_lacks();
    a_format_that_does_not_draw_takes_its_chain_and_samples_with_it();
    with_its_extension_on_bc1_is_sampled_and_goes_over_as_blocks();
    everything_made_is_given_back();
    a_buffer_is_given_its_size_and_a_uniform_one_is_rounded_to_sixteen();
    a_shader_destroyed_before_its_pipeline_is_kept_until_the_pipeline_goes();
    a_shader_needs_glsl_es_and_a_failed_one_is_the_drivers_words();
    blocks_and_samplers_are_bound_by_name_when_the_pipeline_is_made();
    rectangles_count_from_the_top_left_of_what_is_drawn();
    a_depth_only_pass_is_as_big_as_its_depth_image();
    a_base_vertex_moves_the_per_vertex_pointers_and_not_the_others();
    what_the_context_already_has_is_not_said_again();
    an_integer_attribute_is_read_as_integers();
    a_uniform_buffer_is_bound_whole_as_the_base_and_a_part_as_a_range();
    a_readback_is_what_the_pass_cleared_to();
    debug_drains_the_error_queue_after_a_submit();
    the_shared_framebuffer_is_made_once_and_lets_a_texture_go();
    a_bgra_texture_goes_in_as_rgba();
    a_texture_is_made_with_every_level_and_a_write_goes_with_its_pitch();
    a_cube_goes_a_face_at_a_time_and_a_volume_all_at_once();
    generating_mips_is_a_bind_and_a_call();
    a_sampler_is_the_state_its_description_turns_into();
    a_level_range_is_whole_levels_never_narrower_than_asked();
    a_texture_a_linear_read_would_blacken_gets_the_nearest_twin();
    return fx_test_result("fluxion_rhi WebGL");
}
