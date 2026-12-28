/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The C API on the backend that needs no GPU: the books it keeps, and every
 * request and frame it refuses, with the reason. */
#include <string.h>

#include "fluxion_rhi_backend.h"
#include "fluxion_test.h"

static fx_rhi_device *nothing(void) {
    fx_rhi_device_desc desc = {0};
    desc.backend = FX_RHI_NONE;
    fx_rhi_device *device;
    FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
    return device;
}

static bool says(fx_rhi_device *device, const char *what) { return strstr(fx_rhi_device_diagnostics(device), what) != NULL; }

/* ---- Descriptions, as the tests write them ------------------------------ */

static fx_rhi_texture texture(fx_rhi_device *device, fx_rhi_texture_desc desc) {
    fx_rhi_texture t;
    if (!desc.format) desc.format = FX_RHI_RGBA8_UNORM;
    FX_REQUIRE(fx_rhi_create_texture(device, &desc, &t) == FX_RHI_OK);
    return t;
}

static fx_rhi_result try_texture(fx_rhi_device *device, fx_rhi_texture_desc desc) {
    fx_rhi_texture t;
    if (!desc.format) desc.format = FX_RHI_RGBA8_UNORM;
    return fx_rhi_create_texture(device, &desc, &t);
}

#define TEX(...) ((fx_rhi_texture_desc){__VA_ARGS__})
#define RT FX_RHI_USAGE_RENDER_TARGET
#define BOTH (FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET)

static fx_rhi_buffer buffer(fx_rhi_device *device, fx_rhi_buffer_kind kind, size_t size) {
    fx_rhi_buffer_desc desc = {0};
    desc.kind = kind;
    desc.size = size;
    fx_rhi_buffer b;
    FX_REQUIRE(fx_rhi_create_buffer(device, &desc, &b) == FX_RHI_OK);
    return b;
}

static fx_rhi_shader shader(fx_rhi_device *device) {
    fx_rhi_shader_desc desc = {0};
    fx_rhi_shader s;
    FX_REQUIRE(fx_rhi_create_shader(device, &desc, &s) == FX_RHI_OK);
    return s;
}

static fx_rhi_surface surface(fx_rhi_device *device, uint32_t width, uint32_t height) {
    fx_rhi_surface_desc desc = {0};
    desc.width = width;
    desc.height = height;
    fx_rhi_surface s;
    FX_REQUIRE(fx_rhi_create_surface(device, &desc, &s) == FX_RHI_OK);
    return s;
}

/* A pipeline reading float2/float3 from one buffer, or no vertices at all. */
static fx_rhi_result try_pipeline(fx_rhi_device *device, fx_rhi_shader s, uint32_t stride, fx_rhi_format color, fx_rhi_format depth,
                                  uint32_t samples, fx_rhi_pipeline *out) {
    fx_rhi_vertex_attribute attribute = {0, stride == 12 ? FX_RHI_FLOAT3 : FX_RHI_FLOAT2, 0, 0};
    fx_rhi_vertex_buffer_layout layout = {stride, FX_RHI_PER_VERTEX};
    fx_rhi_pipeline_desc desc = {0};
    desc.shader = s;
    if (stride) desc.attributes = &attribute, desc.attribute_count = 1, desc.buffers = &layout, desc.buffer_count = 1;
    desc.color_formats[0] = color;
    desc.depth_format = depth;
    desc.samples = samples;
    return fx_rhi_create_pipeline(device, &desc, out);
}

static fx_rhi_pass_desc to_texture(fx_rhi_texture t) {
    fx_rhi_pass_desc pass = {0};
    pass.color_count = 1;
    pass.colors[0] = fx_rhi_color_to_texture(t);
    return pass;
}

static fx_rhi_pass_desc to_surface(fx_rhi_surface s) {
    fx_rhi_pass_desc pass = {0};
    pass.color_count = 1;
    pass.colors[0] = fx_rhi_color_to_surface(s);
    return pass;
}

/* An empty pass, submitted. */
static fx_rhi_result pass_alone(fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, pass);
    fx_rhi_cmd_end_pass(device);
    return fx_rhi_submit(device);
}

/* ---- A none device that says it can do less ----------------------------- */

static void (*none_caps)(void *, fx_rhi_caps *);
static void (*tweak)(fx_rhi_caps *);
static fx_rhi_backend_vtable tweaked_vtable;

static void tweaked_caps(void *impl, fx_rhi_caps *out) {
    none_caps(impl, out);
    tweak(out);
}

static fx_rhi_result tweaked_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable) {
    fx_rhi_opener none;
    fx_rhi_opener_of(FX_RHI_NONE, &none);
    fx_rhi_result r = none.open(desc, impl, vtable);
    tweaked_vtable = **vtable;
    none_caps = tweaked_vtable.caps;
    tweaked_vtable.caps = tweaked_caps;
    *vtable = &tweaked_vtable;
    return r;
}

static fx_rhi_device *tweaked(void (*change)(fx_rhi_caps *)) {
    tweak = change;
    fx_rhi_opener opener = {"tweaked", FX_RHI_OTHER, FX_RHI_CLIP_GL, tweaked_open};
    fx_rhi_device *device;
    FX_REQUIRE(fx_rhi_device_open_with(NULL, &opener, &device) == FX_RHI_OK);
    return device;
}

/* Nothing compressed, no border wrap, no sampler bias, and multisampling only
 * on colour at four samples: a real device that is not the best one. */
static void modest_caps(fx_rhi_caps *caps) {
    caps->features = 0;
    caps->limits.max_texture_2d = 1024;
    caps->limits.max_anisotropy = 4;
    caps->limits.max_color_attachments = 2;
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        fx_rhi_format_support *s = &caps->formats[f];
        bool compressed = fx_rhi_format_is_compressed((fx_rhi_format)f);
        if (compressed) memset(s, 0, sizeof *s), s->dimensions = 0xF; /* every shape, none of the uses */
        if (s->sample_counts) s->sample_counts = fx_rhi_format_describe((fx_rhi_format)f)->depth || compressed ? 1 : 5;
    }
}

static void no_volumes(fx_rhi_caps *caps) {
    caps->formats[FX_RHI_DEPTH32_FLOAT].dimensions &= (uint8_t)~(1u << FX_RHI_D3);
    caps->limits.max_texture_3d = 0;
}

static void whole_blocks(fx_rhi_caps *caps) { caps->features &= ~(uint32_t)FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS; }

/* ---- The tests ---------------------------------------------------------- */

static void keeps_its_books(void) {
    fx_rhi_device *device = nothing();
    FX_CHECK(fx_rhi_device_info(device).backend == FX_RHI_NONE);
    FX_CHECK(strcmp(fx_rhi_device_info(device).name, "none") == 0);
    fx_rhi_buffer vertices = buffer(device, FX_RHI_VERTEX_BUFFER, 64);
    fx_rhi_texture t = texture(device, TEX(.width = 4, .height = 4));
    fx_rhi_texture_info info;
    FX_CHECK(fx_rhi_texture_info_of(device, t, &info) == FX_RHI_OK && info.width == 4);
    /* A read comes back the right size, and black. */
    uint8_t pixels[64];
    memset(pixels, 7, sizeof pixels);
    FX_CHECK(fx_rhi_read_texture(device, t, NULL, pixels, sizeof pixels) == FX_RHI_OK && pixels[7] == 0);
    FX_CHECK(fx_rhi_read_texture(device, t, NULL, pixels, 63) == FX_RHI_INVALID_ARGUMENT);
    /* A destroyed handle is refused, not followed, and none is never alive. */
    fx_rhi_destroy_buffer(device, vertices);
    FX_CHECK(fx_rhi_update_buffer(device, vertices, 0, "abcd", 4) == FX_RHI_INVALID_HANDLE);
    fx_rhi_buffer none = {0};
    FX_CHECK(fx_rhi_update_buffer(device, none, 0, "abcd", 4) == FX_RHI_INVALID_HANDLE);
    /* A slot used again is a new handle; the old one stays dead. */
    fx_rhi_buffer again = buffer(device, FX_RHI_VERTEX_BUFFER, 64);
    FX_CHECK(again.bits != vertices.bits && (uint32_t)again.bits == (uint32_t)vertices.bits);
    FX_CHECK(fx_rhi_update_buffer(device, vertices, 0, "abcd", 4) == FX_RHI_INVALID_HANDLE);
    FX_CHECK(fx_rhi_update_buffer(device, again, 60, "abcd", 4) == FX_RHI_OK);
    FX_CHECK(fx_rhi_update_buffer(device, again, 61, "abcd", 4) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_memory memory;
    FX_CHECK(!fx_rhi_device_memory(device, &memory));
    fx_rhi_timings timings;
    FX_CHECK(!fx_rhi_device_timings(device, &timings));
    uintptr_t instance;
    const void *proc;
    FX_CHECK(!fx_rhi_vulkan_instance(device, &instance, &proc));
    fx_rhi_device_close(device);
}

/* A card by its LUID is Direct3D's and Vulkan's: nowhere else, and never with WARP. */
static void a_luid_needs_cards(void) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_NONE, .adapter_luid = 0x1234};
    fx_rhi_device *device;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_UNSUPPORTED);
    desc.software = true;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device *none = nothing();
    fx_rhi_native_device native;
    FX_CHECK(!fx_rhi_device_native(none, &native));
    FX_CHECK(fx_rhi_native_format(none, FX_RHI_RGBA8_UNORM) == 0);
    FX_CHECK(fx_rhi_texture_native(none, (fx_rhi_texture){0}) == 0);
    fx_rhi_device_close(none);
}

/* An outside image is refused for what no backend could wrap, then, on the
 * device that draws nothing, for having no images to wrap. */
static void nothing_wraps_an_outside_image(void) {
    fx_rhi_device *device = nothing();
    static const uint8_t bytes[4];
    fx_rhi_outside_texture_desc desc = {.image = 1, .texture = {.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM}, .state = FX_RHI_OUTSIDE_SAMPLED};
    fx_rhi_texture t = {0};
    fx_rhi_outside_texture_desc wrong = desc;
    wrong.image = 0;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT && says(device, "image"));
    wrong = desc;
    wrong.texture.mip_levels = 2;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT);
    wrong = desc;
    wrong.texture.data = bytes, wrong.texture.data_size = sizeof bytes;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT);
    wrong = desc;
    wrong.texture.dimension = FX_RHI_CUBE;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT);
    /* A description refused as fx_rhi_create_texture refuses one says which call it was handed to. */
    wrong = desc;
    wrong.texture.width = 0;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT && says(device, "wrap_texture: a texture with no area"));
    FX_CHECK(fx_rhi_create_texture(device, &wrong.texture, &t) == FX_RHI_INVALID_ARGUMENT && says(device, "create_texture: a texture with no area"));
    /* No usage is the state's: an image resting as a render target is drawn into, which a compressed format cannot be. */
    wrong = desc;
    wrong.texture.format = FX_RHI_BC1_RGBA_UNORM, wrong.state = FX_RHI_OUTSIDE_RENDER_TARGET;
    FX_CHECK(fx_rhi_wrap_texture(device, &wrong, &t) == FX_RHI_INVALID_ARGUMENT && says(device, "wrap_texture: a compressed format cannot be drawn into"));
    FX_CHECK(fx_rhi_wrap_texture(device, &desc, &t) == FX_RHI_UNSUPPORTED && t.bits == 0);
    fx_rhi_device_close(device);
}

/* A picture to share is refused for what no two programs could share, then,
 * on the device that draws nothing, for its making none. */
static void nothing_is_shared(void) {
    fx_rhi_device *device = nothing();
    static const uint8_t bytes[256];
    fx_rhi_texture_desc desc = {.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM};
    fx_rhi_texture t = {1};
    fx_rhi_shared_fence fence = {1};
    uintptr_t handle = 1;
    FX_CHECK(fx_rhi_create_shared_texture(device, &desc, &t, &handle) == FX_RHI_UNSUPPORTED && !t.bits && !handle);
    FX_CHECK(fx_rhi_open_shared_texture(device, 1, &desc, &t) == FX_RHI_UNSUPPORTED && !t.bits);
    FX_CHECK(fx_rhi_open_shared_texture(device, 0, &desc, &t) == FX_RHI_INVALID_ARGUMENT && says(device, "open_shared_texture: no handle"));
    handle = 1;
    FX_CHECK(fx_rhi_create_shared_fence(device, &fence, &handle) == FX_RHI_UNSUPPORTED && !fence.bits && !handle);
    FX_CHECK(fx_rhi_open_shared_fence(device, 1, &fence) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_open_shared_fence(device, 0, &fence) == FX_RHI_INVALID_ARGUMENT && says(device, "open_shared_fence: no handle"));
    FX_CHECK(fx_rhi_signal_shared_fence(device, fence, 1) == FX_RHI_INVALID_ARGUMENT && says(device, "no such fence"));
    FX_CHECK(fx_rhi_shared_fence_value(device, fence) == 0);
    fx_rhi_destroy_shared_fence(device, fence);
    const struct { fx_rhi_texture_desc desc; const char *why; } wrong[] = {
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .data = bytes, .data_size = sizeof bytes}, "takes no data"},
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .dimension = FX_RHI_D2_ARRAY, .depth_or_layers = 2}, "is D2"},
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .mip_levels = 2}, "one mip level"},
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .mip_levels = FX_RHI_FULL_MIPS}, "one mip level"},
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .samples = 4, .usage = FX_RHI_USAGE_RENDER_TARGET}, "not multisampled"},
        {{.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_STORAGE}, "drawn into and sampled only"},
        {{.width = 8, .height = 8, .format = FX_RHI_DEPTH32_FLOAT}, "of colours"},
        {{.width = 8, .height = 8, .format = FX_RHI_BC1_RGBA_UNORM, .usage = FX_RHI_USAGE_SAMPLED}, "not compressed"},
        {{.height = 8, .format = FX_RHI_RGBA8_UNORM}, "create_shared_texture: a texture with no area"},
    };
    for (size_t i = 0; i < sizeof wrong / sizeof *wrong; i++) {
        bool refused = fx_rhi_create_shared_texture(device, &wrong[i].desc, &t, &handle) == FX_RHI_INVALID_ARGUMENT && says(device, wrong[i].why);
        if (!refused) fprintf(stderr, "shared picture %zu: %s\n", i, fx_rhi_device_diagnostics(device));
        FX_CHECK(refused);
    }
    fx_rhi_device_close(device);
}

/* The device that draws nothing hands its work over as it is submitted: a
 * flush is OK with nothing submitted, and after a frame, and the next frame
 * goes through. */
static void a_flush_is_ok_where_work_goes_at_once(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_pass_desc pass = to_texture(texture(device, TEX(.width = 8, .height = 8, .usage = RT)));
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK);
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void creation_refuses_what_no_backend_could_do(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_buffer_desc empty = {0};
    fx_rhi_buffer b;
    FX_CHECK(fx_rhi_create_buffer(device, &empty, &b) == FX_RHI_INVALID_ARGUMENT && b.bits == 0);
    FX_CHECK(try_texture(device, TEX(.width = 0, .height = 1)) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(try_texture(device, TEX(.width = 2, .height = 2, .data = "short", .data_size = 5)) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(says(device, "fewer bytes"));
    fx_rhi_shader s = shader(device);
    fx_rhi_vertex_attribute far = {0, FX_RHI_FLOAT4, 0, 1}, past = {0, FX_RHI_FLOAT4, 8, 0};
    fx_rhi_vertex_buffer_layout layout = {16, FX_RHI_PER_VERTEX};
    fx_rhi_pipeline_desc desc = {0};
    desc.shader = s;
    desc.color_formats[0] = FX_RHI_RGBA8_UNORM;
    desc.buffers = &layout, desc.buffer_count = 1, desc.attribute_count = 1;
    fx_rhi_pipeline p;
    desc.attributes = &far;
    FX_CHECK(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_INVALID_ARGUMENT);
    desc.attributes = &past;
    FX_CHECK(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_INVALID_ARGUMENT);
    desc.shader.bits = 0;
    FX_CHECK(fx_rhi_create_pipeline(device, &desc, &p) == FX_RHI_INVALID_HANDLE);
    fx_rhi_device_close(device);
}

static void a_surface_keeps_its_present_mode(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_surface_desc desc = {0};
    desc.width = desc.height = 8;
    desc.present_mode = FX_RHI_PRESENT_MAILBOX;
    fx_rhi_surface s;
    FX_REQUIRE(fx_rhi_create_surface(device, &desc, &s) == FX_RHI_OK);
    for (int mode = 0; mode <= FX_RHI_PRESENT_MAILBOX; mode++) {
        FX_CHECK(fx_rhi_set_present_mode(device, s, (fx_rhi_present_mode)mode) == FX_RHI_OK);
        FX_CHECK(fx_rhi_present(device, s) == FX_RHI_OK);
    }
    uint32_t width, height;
    FX_CHECK(fx_rhi_resize_surface(device, s, 0, 5) == FX_RHI_OK); /* minimised: kept */
    FX_CHECK(fx_rhi_surface_size(device, s, &width, &height) == FX_RHI_OK && width == 8 && height == 8);
    FX_CHECK(fx_rhi_resize_surface(device, s, 20, 10) == FX_RHI_OK);
    FX_CHECK(fx_rhi_surface_size(device, s, &width, &height) == FX_RHI_OK && width == 20 && height == 10);
    fx_rhi_destroy_surface(device, s);
    FX_CHECK(fx_rhi_present(device, s) == FX_RHI_INVALID_HANDLE);
    fx_rhi_device_close(device);
}

static void a_uniform_range_is_aligned_and_inside(void) {
    fx_rhi_device *device = nothing();
    uint32_t step = fx_rhi_device_caps(device)->limits.uniform_offset_alignment;
    FX_CHECK(step == 256);
    fx_rhi_texture target = texture(device, TEX(.width = 8, .height = 8, .usage = RT));
    fx_rhi_buffer blocks = buffer(device, FX_RHI_UNIFORM_BUFFER, step * 2);
    struct { uint32_t offset, size; const char *wrong; } cases[] = {
        {0, 16, NULL}, {step, 0, NULL}, {step, step, NULL},
        {16, 16, "not a multiple"}, {step, step + 16, "past the end"}, {step * 2, 16, "past the end"},
    };
    fx_rhi_pass_desc pass = to_texture(target);
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_set_uniform_buffer(device, 0, blocks, cases[i].offset, cases[i].size);
        fx_rhi_cmd_end_pass(device);
        fx_rhi_result r = fx_rhi_submit(device);
        if (cases[i].wrong) FX_CHECK(r == FX_RHI_INVALID_ARGUMENT && says(device, cases[i].wrong));
        else FX_CHECK(r == FX_RHI_OK);
    }
    fx_rhi_device_close(device);
}

static void a_frame_goes_through_or_is_named(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_surface window = surface(device, 64, 64);
    fx_rhi_pipeline pipeline;
    FX_REQUIRE(try_pipeline(device, shader(device), 8, FX_RHI_RGBA8_UNORM, 0, 0, &pipeline) == FX_RHI_OK);
    fx_rhi_buffer quad = buffer(device, FX_RHI_VERTEX_BUFFER, 32), indices = buffer(device, FX_RHI_INDEX_BUFFER, 12);
    fx_rhi_texture target = texture(device, TEX(.width = 8, .height = 8, .usage = RT));
    fx_rhi_texture plain = texture(device, TEX(.width = 8, .height = 8));
    fx_rhi_pass_desc on_window = to_surface(window), on_target = to_texture(target), on_plain = to_texture(plain);

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &on_window);
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_set_vertex_buffer(device, 0, quad, 0);
    fx_rhi_cmd_draw(device, 4, 1, 0);
    fx_rhi_cmd_set_index_buffer(device, indices, FX_RHI_INDEX_U16);
    fx_rhi_cmd_draw_indexed(device, 6, 1, 0, 0);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_begin_pass(device, &on_target);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK && fx_rhi_device_diagnostics(device)[0] == 0);

    /* Draw with nothing bound. */
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &on_window);
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_draw(device, 4, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "command 2") && says(device, "vertex buffer slot"));

    /* Draw outside a pass. */
    fx_rhi_begin(device);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    /* A texture past the sixteenth slot. */
    fx_rhi_texture picture = texture(device, TEX(.width = 1, .height = 1));
    fx_rhi_sampler_desc nearest = {.min_filter = FX_RHI_NEAREST, .mag_filter = FX_RHI_NEAREST};
    fx_rhi_sampler sampler;
    FX_REQUIRE(fx_rhi_create_sampler(device, &nearest, &sampler) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &on_window);
    fx_rhi_cmd_set_texture(device, FX_RHI_MAX_TEXTURE_SLOTS - 1, picture, sampler);
    fx_rhi_cmd_set_texture(device, FX_RHI_MAX_TEXTURE_SLOTS, picture, sampler);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "command 2") && says(device, "last slot"));

    /* A pass into a texture that cannot be drawn into, and one never ended. */
    FX_CHECK(pass_alone(device, &on_plain) == FX_RHI_INVALID_ARGUMENT && says(device, "RENDER_TARGET"));
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &on_window);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "never ended"));

    /* The wrong kind of buffer in the wrong slot. */
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &on_window);
    fx_rhi_cmd_set_index_buffer(device, quad, FX_RHI_INDEX_U16);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);

    /* And after all that a good frame still goes through, recorded in one call. */
    fx_rhi_command frame[2] = {{.kind = FX_RHI_CMD_BEGIN_PASS}, {.kind = FX_RHI_CMD_END_PASS}};
    frame[0].u.pass = &on_window;
    fx_rhi_begin(device);
    fx_rhi_record(device, frame, 2);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void every_colour_attachment_is_checked(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_texture color = texture(device, TEX(.width = 8, .height = 8, .usage = RT));
    fx_rhi_texture normal = texture(device, TEX(.width = 8, .height = 8, .usage = RT));
    fx_rhi_texture not_a_target = texture(device, TEX(.width = 8, .height = 8));
    fx_rhi_surface window = surface(device, 8, 8);
    fx_rhi_pass_desc pass = to_texture(color);
    pass.color_count = 2;
    pass.colors[1] = fx_rhi_color_to_texture(normal);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK && fx_rhi_device_diagnostics(device)[0] == 0);
    pass.colors[1] = fx_rhi_color_to_texture(not_a_target);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "RENDER_TARGET"));
    /* A multi-attachment pass cannot target the surface, first or not. */
    pass.colors[1] = fx_rhi_color_to_surface(window);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "surface"));
    pass.colors[0] = fx_rhi_color_to_surface(window);
    pass.colors[1] = fx_rhi_color_to_texture(normal);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "surface"));
    /* Both or neither of a texture and a surface. */
    pass = to_texture(color);
    pass.colors[0].surface = window;
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "one of them"));
    fx_rhi_device_close(device);
}

static void a_shape_a_format_lacks_is_unsupported_first(void) {
    fx_rhi_device *device = tweaked(no_volumes);
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(caps->formats[FX_RHI_RGBA8_UNORM].dimensions & 1u << FX_RHI_D3);
    FX_CHECK(!(caps->formats[FX_RHI_DEPTH32_FLOAT].dimensions & 1u << FX_RHI_D3));
    FX_CHECK(try_texture(device, TEX(.dimension = FX_RHI_D3, .width = 4, .height = 4, .depth_or_layers = 4, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT)) == FX_RHI_UNSUPPORTED);
    FX_CHECK(says(device, "shape"));
    /* The colour volume has its shape, and is past this device's limit of none. */
    FX_CHECK(try_texture(device, TEX(.dimension = FX_RHI_D3, .width = 4, .height = 4, .depth_or_layers = 4)) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(try_texture(device, TEX(.width = 4, .height = 4, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT)) == FX_RHI_OK);
    FX_CHECK(fx_rhi_device_info(device).backend == FX_RHI_OTHER && strcmp(fx_rhi_device_info(device).name, "tweaked") == 0);
    fx_rhi_device_close(device);
}

static void whole_blocks_where_the_device_wants_them(void) {
    fx_rhi_device *whole = tweaked(whole_blocks), *any = nothing();
    /* 10 by 10 is two and a half BC1 blocks each way. */
    FX_CHECK(try_texture(whole, TEX(.width = 10, .height = 10, .format = FX_RHI_BC1_RGBA_UNORM)) == FX_RHI_UNSUPPORTED && says(whole, "whole blocks"));
    FX_CHECK(try_texture(whole, TEX(.width = 12, .height = 8, .format = FX_RHI_BC1_RGBA_UNORM)) == FX_RHI_OK);
    /* Levels below the first may end in a partial block anywhere. */
    FX_CHECK(try_texture(whole, TEX(.width = 12, .height = 8, .format = FX_RHI_BC1_RGBA_UNORM, .mip_levels = FX_RHI_FULL_MIPS)) == FX_RHI_OK);
    FX_CHECK(try_texture(any, TEX(.width = 10, .height = 10, .format = FX_RHI_BC1_RGBA_UNORM)) == FX_RHI_OK);
    fx_rhi_device_close(whole);
    fx_rhi_device_close(any);
}

static void a_texture_is_a_shape(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_texture_info info;
    fx_rhi_texture_info_of(device, texture(device, TEX(.width = 16, .height = 8)), &info);
    FX_CHECK(info.dimension == FX_RHI_D2 && info.mip_levels == 1 && info.depth_or_layers == 1 && info.samples == 1 && info.usage == FX_RHI_USAGE_SAMPLED);
    fx_rhi_texture_info_of(device, texture(device, TEX(.width = 16, .height = 8, .mip_levels = FX_RHI_FULL_MIPS)), &info);
    FX_CHECK(info.mip_levels == 5);
    fx_rhi_texture_info_of(device, texture(device, TEX(.dimension = FX_RHI_CUBE, .width = 32, .height = 32, .mip_levels = FX_RHI_FULL_MIPS)), &info);
    FX_CHECK(info.depth_or_layers == 6 && info.mip_levels == 6);
    fx_rhi_texture_info_of(device, texture(device, TEX(.dimension = FX_RHI_D3, .width = 8, .height = 8, .depth_or_layers = 16, .mip_levels = FX_RHI_FULL_MIPS)), &info);
    FX_CHECK(info.depth_or_layers == 16 && info.mip_levels == 5);
    fx_rhi_texture_info_of(device, texture(device, TEX(.dimension = FX_RHI_D2_ARRAY, .width = 8, .height = 8, .depth_or_layers = 4)), &info);
    FX_CHECK(info.depth_or_layers == 4);
    fx_rhi_device_close(device);
}

static void a_texture_that_does_not_add_up_is_named(void) {
    fx_rhi_device *device = nothing();
    struct { fx_rhi_texture_desc desc; const char *why; } cases[] = {
        {TEX(.dimension = FX_RHI_CUBE, .width = 8, .height = 4), "square"},
        {TEX(.width = 8, .height = 8, .depth_or_layers = 3), "D2_ARRAY"},
        {TEX(.width = 8, .height = 8, .mip_levels = 5), "more mip levels"},
        {TEX(.width = 8, .height = 8, .format = FX_RHI_BC1_RGBA_UNORM, .usage = RT), "compressed"},
        {TEX(.width = 8, .height = 8, .samples = 4), "USAGE_RENDER_TARGET"},
        {TEX(.width = 8, .height = 8, .samples = 4, .usage = BOTH), "cannot be sampled"},
        {TEX(.dimension = FX_RHI_D3, .width = 8, .height = 8, .depth_or_layers = 8, .samples = 4, .usage = RT), "only a D2"},
        {TEX(.width = 8, .height = 8, .samples = 4, .mip_levels = 2, .usage = RT), "one mip level"},
        {TEX(.width = 99999, .height = 8), "max_texture_2d"},
        {TEX(.width = 8, .height = 8, .usage = 16), "no such usage"},
        {TEX(.width = 8, .height = 8, .format = FX_RHI_DEPTH32_FLOAT, .usage = FX_RHI_USAGE_STORAGE), "storage texture"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        FX_CHECK(try_texture(device, cases[i].desc) == FX_RHI_INVALID_ARGUMENT);
        FX_CHECK(says(device, cases[i].why));
    }
    /* Data for a cube is six faces, and a short one is named. */
    static const uint8_t faces[8 * 8 * 4 * 6];
    FX_CHECK(try_texture(device, TEX(.dimension = FX_RHI_CUBE, .width = 8, .height = 8, .data = faces, .data_size = 8 * 8 * 4)) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(try_texture(device, TEX(.dimension = FX_RHI_CUBE, .width = 8, .height = 8, .data = faces, .data_size = sizeof faces)) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void what_the_device_lacks_is_unsupported(void) {
    fx_rhi_device *device = tweaked(modest_caps);
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(!(caps->formats[FX_RHI_BC7_RGBA_UNORM].flags & FX_RHI_FORMAT_SAMPLED));
    FX_CHECK(caps->formats[FX_RHI_RGBA8_UNORM].sample_counts & 4 && !(caps->formats[FX_RHI_RGBA8_UNORM].sample_counts & 8));
    FX_CHECK(try_texture(device, TEX(.width = 8, .height = 8, .format = FX_RHI_BC7_RGBA_UNORM)) == FX_RHI_UNSUPPORTED && says(device, "cannot sample"));
    FX_CHECK(try_texture(device, TEX(.width = 8, .height = 8, .samples = 8, .usage = RT)) == FX_RHI_UNSUPPORTED);
    FX_CHECK(try_texture(device, TEX(.width = 8, .height = 8, .samples = 4, .usage = RT)) == FX_RHI_OK);
    /* Beyond a limit is a mistake in the request, against what the device said. */
    FX_CHECK(try_texture(device, TEX(.width = 2048, .height = 8)) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_sampler s;
    fx_rhi_sampler_desc border = {0}, bias = {0}, taps = {0}, backwards = {0};
    border.wrap_u = FX_RHI_BORDER;
    bias.lod_bias = 0.5f;
    taps.max_anisotropy = 16, taps.mip_filter = FX_RHI_MIP_LINEAR;
    backwards.lod_min = 4, backwards.lod_max = 2;
    FX_CHECK(fx_rhi_create_sampler(device, &border, &s) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_create_sampler(device, &bias, &s) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_create_sampler(device, &taps, &s) == FX_RHI_OK); /* clamped, not refused */
    FX_CHECK(fx_rhi_create_sampler(device, &backwards, &s) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device_close(device);
}

static void a_region_is_checked_against_its_level(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_texture t = texture(device, TEX(.width = 8, .height = 8, .mip_levels = FX_RHI_FULL_MIPS));
    static const uint8_t level1[4 * 4 * 4], padded[32 * 3 + 16];
    fx_rhi_texture_region whole1 = {.mip = 1}, corner = {.mip = 1, .x = 2, .y = 2, .width = 2, .height = 2};
    fx_rhi_texture_region too_deep = {.mip = 9}, too_wide = {.mip = 1, .x = 3, .width = 2};
    FX_CHECK(fx_rhi_write_texture(device, t, &whole1, level1, sizeof level1, 0, 0) == FX_RHI_OK);
    FX_CHECK(fx_rhi_write_texture(device, t, &corner, level1, 2 * 2 * 4, 0, 0) == FX_RHI_OK);
    FX_CHECK(fx_rhi_write_texture(device, t, &too_deep, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT && says(device, "mip level"));
    FX_CHECK(fx_rhi_write_texture(device, t, &too_wide, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT && says(device, "past the level"));
    FX_CHECK(fx_rhi_write_texture(device, t, &whole1, level1, 8, 0, 0) == FX_RHI_INVALID_ARGUMENT && says(device, "fewer bytes"));
    FX_CHECK(fx_rhi_write_texture(device, t, &whole1, level1, sizeof level1, 8, 0) == FX_RHI_INVALID_ARGUMENT && says(device, "narrower"));
    /* A padded row is fine, and needs the padding in the bytes. */
    FX_CHECK(fx_rhi_write_texture(device, t, &whole1, padded, sizeof padded, 32, 0) == FX_RHI_OK);
    /* A cube is written a face at a time, or all six. */
    fx_rhi_texture cube = texture(device, TEX(.dimension = FX_RHI_CUBE, .width = 4, .height = 4));
    static const uint8_t all[4 * 4 * 4 * 6];
    fx_rhi_texture_region face3 = {.z = 3, .depth = 1}, face6 = {.z = 6}, two = {.z = 5, .depth = 2};
    FX_CHECK(fx_rhi_write_texture(device, cube, &face3, level1, sizeof level1, 0, 0) == FX_RHI_OK);
    FX_CHECK(fx_rhi_write_texture(device, cube, &face6, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_write_texture(device, cube, &two, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_write_texture(device, cube, NULL, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_write_texture(device, cube, NULL, all, sizeof all, 0, 0) == FX_RHI_OK);
    /* A depth texture takes nothing from memory. */
    fx_rhi_texture depth = texture(device, TEX(.width = 4, .height = 4, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT));
    FX_CHECK(fx_rhi_write_texture(device, depth, NULL, level1, sizeof level1, 0, 0) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device_close(device);
}

static void a_compressed_texture_is_whole_blocks(void) {
    fx_rhi_device *device = nothing();
    /* 8 by 8 of BC1 is four blocks of eight bytes. */
    fx_rhi_texture t = texture(device, TEX(.width = 8, .height = 8, .format = FX_RHI_BC1_RGBA_UNORM, .mip_levels = FX_RHI_FULL_MIPS));
    static const uint8_t blocks[32];
    fx_rhi_texture_region block = {.x = 4, .y = 4, .width = 4, .height = 4}, half = {.x = 2, .width = 4, .height = 4}, last = {.mip = 3};
    FX_CHECK(fx_rhi_write_texture(device, t, NULL, blocks, sizeof blocks, 0, 0) == FX_RHI_OK);
    FX_CHECK(fx_rhi_write_texture(device, t, &block, blocks, 8, 0, 0) == FX_RHI_OK);
    FX_CHECK(fx_rhi_write_texture(device, t, &half, blocks, 8, 0, 0) == FX_RHI_INVALID_ARGUMENT && says(device, "whole blocks"));
    FX_CHECK(fx_rhi_write_texture(device, t, &last, blocks, 8, 0, 0) == FX_RHI_OK); /* one texel, one block */
    uint8_t pixels[256];
    FX_CHECK(fx_rhi_read_texture(device, t, NULL, pixels, sizeof pixels) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device_close(device);
}

static void a_read_names_its_image(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_texture array = texture(device, TEX(.dimension = FX_RHI_D2_ARRAY, .width = 8, .height = 4, .depth_or_layers = 3, .mip_levels = FX_RHI_FULL_MIPS));
    uint8_t pixels[8 * 8 * 4];
    fx_rhi_subresource level = {2, 2}, deep = {4, 0}, layer = {0, 3};
    FX_CHECK(fx_rhi_read_texture(device, array, &level, pixels, 2 * 1 * 4) == FX_RHI_OK);
    FX_CHECK(fx_rhi_read_texture(device, array, &deep, pixels, sizeof pixels) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_read_texture(device, array, &layer, pixels, sizeof pixels) == FX_RHI_INVALID_ARGUMENT);
    /* A volume's slices shrink with its levels; an array's layers do not. */
    fx_rhi_texture volume = texture(device, TEX(.dimension = FX_RHI_D3, .width = 8, .height = 8, .depth_or_layers = 8, .mip_levels = FX_RHI_FULL_MIPS));
    fx_rhi_subresource slice = {1, 3}, gone = {1, 4}, last = {3, 2};
    FX_CHECK(fx_rhi_read_texture(device, volume, &slice, pixels, sizeof pixels) == FX_RHI_OK);
    FX_CHECK(fx_rhi_read_texture(device, volume, &gone, pixels, sizeof pixels) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_read_texture(device, array, &last, pixels, sizeof pixels) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void depth_alone_a_level_or_a_face(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_pipeline shadow;
    FX_REQUIRE(try_pipeline(device, shader(device), 12, 0, FX_RHI_DEPTH32_FLOAT, 0, &shadow) == FX_RHI_OK);
    fx_rhi_buffer vertices = buffer(device, FX_RHI_VERTEX_BUFFER, 36);
    fx_rhi_texture shadow_map = texture(device, TEX(.width = 16, .height = 16, .format = FX_RHI_DEPTH32_FLOAT, .usage = BOTH));
    fx_rhi_texture shadow_cube = texture(device, TEX(.dimension = FX_RHI_CUBE, .width = 16, .height = 16, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT));
    fx_rhi_texture atlas = texture(device, TEX(.width = 16, .height = 16, .mip_levels = FX_RHI_FULL_MIPS, .usage = BOTH));
    fx_rhi_pass_desc depth_only = {0}, face = {0}, level2 = to_texture(atlas);
    depth_only.depth = fx_rhi_depth_to(shadow_map);
    face.depth = fx_rhi_depth_to(shadow_cube);
    face.depth.layer = 4;
    level2.colors[0].mip_level = 2;

    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &depth_only);
    fx_rhi_cmd_set_pipeline(device, shadow);
    fx_rhi_cmd_set_vertex_buffer(device, 0, vertices, 0);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_begin_pass(device, &face);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_begin_pass(device, &level2);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_generate_mips(device, atlas);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);

    fx_rhi_pass_desc empty = {0};
    FX_CHECK(pass_alone(device, &empty) == FX_RHI_INVALID_ARGUMENT && says(device, "nothing to draw into"));
    level2.colors[0].mip_level = 5;
    FX_CHECK(pass_alone(device, &level2) == FX_RHI_INVALID_ARGUMENT && says(device, "mip level"));
    face.depth.layer = 6;
    FX_CHECK(pass_alone(device, &face) == FX_RHI_INVALID_ARGUMENT);
    /* A depth buffer for the wrong level, then the right one: level one of 16 is 8. */
    fx_rhi_pass_desc level1 = to_texture(atlas);
    level1.colors[0].mip_level = 1;
    level1.depth = fx_rhi_depth_to(shadow_map);
    FX_CHECK(pass_alone(device, &level1) == FX_RHI_INVALID_ARGUMENT && says(device, "different sizes"));
    level1.depth = fx_rhi_depth_to(texture(device, TEX(.width = 8, .height = 8, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT)));
    FX_CHECK(pass_alone(device, &level1) == FX_RHI_OK);
    fx_rhi_device_close(device);
}

static void multisampled_passes_resolve(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_surface window = surface(device, 16, 16), small = surface(device, 8, 16);
    fx_rhi_shader s = shader(device);
    fx_rhi_pipeline single, multi, p;
    FX_REQUIRE(try_pipeline(device, s, 0, FX_RHI_RGBA8_UNORM, 0, 0, &single) == FX_RHI_OK);
    FX_REQUIRE(try_pipeline(device, s, 0, FX_RHI_RGBA8_UNORM, 0, 4, &multi) == FX_RHI_OK);
    FX_CHECK(try_pipeline(device, s, 0, FX_RHI_RGBA8_UNORM, 0, 3, &p) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(try_pipeline(device, s, 0, 0, 0, 0, &p) == FX_RHI_INVALID_ARGUMENT && says(device, "draws into nothing"));
    fx_rhi_texture msaa = texture(device, TEX(.width = 16, .height = 16, .samples = 4, .usage = RT));
    fx_rhi_texture resolved = texture(device, TEX(.width = 16, .height = 16, .usage = RT));
    fx_rhi_texture other_size = texture(device, TEX(.width = 8, .height = 8, .usage = RT));
    fx_rhi_texture other_format = texture(device, TEX(.width = 16, .height = 16, .format = FX_RHI_RGBA16_FLOAT, .usage = RT));

    fx_rhi_pass_desc into_texture = to_texture(msaa), into_window = to_texture(msaa), plain = to_texture(msaa);
    into_texture.colors[0].resolve_texture = resolved;
    into_window.colors[0].resolve_surface = window;
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &into_texture);
    fx_rhi_cmd_set_pipeline(device, multi);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_begin_pass(device, &into_window);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    into_window.colors[0].resolve_surface = small;
    FX_CHECK(pass_alone(device, &into_window) == FX_RHI_INVALID_ARGUMENT && says(device, "another size"));

    /* A pipeline for one sample in a pass of four. */
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &plain);
    fx_rhi_cmd_set_pipeline(device, single);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "samples"));

    /* Resolving what is not multisampled, or into what does not match. */
    fx_rhi_pass_desc bad[5] = {to_texture(resolved), to_surface(window), to_texture(msaa), to_texture(msaa), to_texture(msaa)};
    bad[0].colors[0].resolve_texture = other_size;
    bad[1].colors[0].resolve_texture = resolved;
    bad[2].colors[0].resolve_texture = other_size;
    bad[3].colors[0].resolve_texture = other_format;
    bad[4].colors[0].resolve_texture = msaa;
    for (int i = 0; i < 5; i++) FX_CHECK(pass_alone(device, &bad[i]) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device_close(device);
}

static void generate_mips_outside_a_pass(void) {
    fx_rhi_device *device = tweaked(modest_caps);
    fx_rhi_texture chain = texture(device, TEX(.width = 16, .height = 16, .mip_levels = FX_RHI_FULL_MIPS));
    fx_rhi_texture flat = texture(device, TEX(.width = 16, .height = 16));
    fx_rhi_texture depth = texture(device, TEX(.width = 16, .height = 16, .format = FX_RHI_DEPTH32_FLOAT, .mip_levels = FX_RHI_FULL_MIPS, .usage = RT));
    fx_rhi_texture target = texture(device, TEX(.width = 16, .height = 16, .usage = RT));
    fx_rhi_texture none = {0};
    fx_rhi_begin(device);
    fx_rhi_cmd_generate_mips(device, chain);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_generate_mips(device, flat);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "nothing below it"));
    fx_rhi_begin(device);
    fx_rhi_cmd_generate_mips(device, depth);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_pass_desc pass = to_texture(target);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_generate_mips(device, chain);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "inside a pass"));
    fx_rhi_begin(device);
    fx_rhi_cmd_generate_mips(device, none);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT);
    fx_rhi_device_close(device);
}

/* An upscaler, and the compute that writes its output: what a Direct3D 12 or
 * Vulkan device beside AMD's library says. */
static void upscaling_caps(fx_rhi_caps *caps) {
    caps->features |= FX_RHI_FEATURE_UPSCALE | FX_RHI_FEATURE_COMPUTE;
    caps->formats[FX_RHI_RGBA16_FLOAT].flags |= FX_RHI_FORMAT_STORAGE;
}

static void an_upscale_is_checked_and_copied(void) {
    fx_rhi_device *plain = nothing();
    FX_CHECK(!(fx_rhi_device_caps(plain)->features & FX_RHI_FEATURE_UPSCALE));
    fx_rhi_upscale_desc lacked = {.render_width = 8, .render_height = 8};
    fx_rhi_begin(plain);
    fx_rhi_cmd_upscale(plain, &lacked);
    FX_CHECK(fx_rhi_submit(plain) == FX_RHI_UNSUPPORTED && says(plain, "no upscaler"));
    fx_rhi_device_close(plain);

    fx_rhi_device *device = tweaked(upscaling_caps);
    enum { DRAWN = 8, SHOWN = 16 };
    fx_rhi_upscale_desc u = {
        .color = texture(device, TEX(.width = DRAWN, .height = DRAWN, .format = FX_RHI_RGBA16_FLOAT, .usage = BOTH)),
        .depth = texture(device, TEX(.width = DRAWN, .height = DRAWN, .format = FX_RHI_DEPTH32_FLOAT, .usage = BOTH)),
        .motion = texture(device, TEX(.width = DRAWN, .height = DRAWN, .format = FX_RHI_RG16_FLOAT, .usage = BOTH)),
        .output = texture(device, TEX(.width = SHOWN, .height = SHOWN, .format = FX_RHI_RGBA16_FLOAT, .usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_STORAGE)),
        .render_width = DRAWN, .render_height = DRAWN, .frame_seconds = 1.0f / 60, .near_plane = 0.1f, .vertical_fov = 1,
        .flags = FX_RHI_UPSCALE_HDR | FX_RHI_UPSCALE_DEPTH_REVERSED | FX_RHI_UPSCALE_DEPTH_INFINITE,
    };
    fx_rhi_begin(device);
    fx_rhi_cmd_upscale(device, &u);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "barrier to STORAGE"));

    /* The list keeps its own copy: a description changed after it is recorded changes nothing. */
    fx_rhi_upscale_desc later = u;
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_texture(device, u.output, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_upscale(device, &later);
    later.render_width = 0;
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);

    fx_rhi_upscale_desc wrong = u;
    wrong.render_width = SHOWN;
    fx_rhi_begin(device);
    fx_rhi_cmd_upscale(device, &wrong);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "as large as the drawn frame"));
    wrong = u;
    wrong.motion = u.color;
    wrong.depth = u.motion;
    fx_rhi_begin(device);
    fx_rhi_cmd_upscale(device, &wrong);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "depth is DEPTH32_FLOAT"));
    wrong = u;
    wrong.output = u.color;
    fx_rhi_begin(device);
    fx_rhi_cmd_upscale(device, &wrong);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "FX_RHI_USAGE_STORAGE"));
    fx_rhi_pass_desc pass = to_texture(u.color);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_upscale(device, &u);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "inside a pass"));
    fx_rhi_device_close(device);
}

/* ---- A picture of shading rates ------------------------------------------ */

enum { TILE = 16, TARGET_SIDE = 40, TILES = 3 }; /* the last tile of a row or column hangs over the target's edge */

/* The rates and tile of a Direct3D 12 device of tier 2. */
static void shading_rate_caps(fx_rhi_caps *caps) {
    caps->features |= FX_RHI_FEATURE_SHADING_RATE | FX_RHI_FEATURE_COMPUTE;
    caps->limits.shading_rate_tile = TILE;
    caps->formats[FX_RHI_R8_UINT].flags |= FX_RHI_FORMAT_STORAGE;
}

#define RATE(...) TEX(.format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE, __VA_ARGS__)

static void a_shading_rate_picture_is_checked(void) {
    /* A texel is the API's own: the height's power of two, and the width's two bits up. */
    FX_CHECK(FX_RHI_SHADE_1X2 == (0 << 2 | 1) && FX_RHI_SHADE_2X1 == (1 << 2 | 0) && FX_RHI_SHADE_2X2 == (1 << 2 | 1));
    FX_CHECK(FX_RHI_SHADE_2X4 == (1 << 2 | 2) && FX_RHI_SHADE_4X2 == (2 << 2 | 1) && FX_RHI_SHADE_4X4 == (2 << 2 | 2));

    fx_rhi_device *device = tweaked(shading_rate_caps);
    /* Whole numbers are read and written, and nothing else. */
    fx_rhi_format_support whole = fx_rhi_device_caps(device)->formats[FX_RHI_R8_UINT];
    FX_CHECK(whole.flags == (FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_STORAGE) && whole.sample_counts == 1);
    struct { fx_rhi_texture_desc desc; const char *why; } cases[] = {
        {TEX(.width = 8, .height = 8, .usage = FX_RHI_USAGE_SHADING_RATE), "R8_UINT"},
        {RATE(.dimension = FX_RHI_D2_ARRAY, .width = 8, .height = 8, .depth_or_layers = 2), "D2"},
        {RATE(.width = 8, .height = 8, .mip_levels = 2), "one mip level"},
        {TEX(.width = 8, .height = 8, .format = FX_RHI_R8_UINT, .usage = FX_RHI_USAGE_SHADING_RATE | RT), "not drawn into"},
        {RATE(.width = 8, .height = 8, .samples = 4), "USAGE_RENDER_TARGET"},
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        FX_CHECK(try_texture(device, cases[i].desc) == FX_RHI_INVALID_ARGUMENT);
        FX_CHECK(says(device, cases[i].why));
    }

    fx_rhi_texture color = texture(device, TEX(.width = TARGET_SIDE, .height = TARGET_SIDE, .usage = RT));
    fx_rhi_texture rates = texture(device, TEX(.width = TILES, .height = TILES, .format = FX_RHI_R8_UINT,
                                               .usage = FX_RHI_USAGE_SHADING_RATE | FX_RHI_USAGE_STORAGE));
    fx_rhi_pass_desc pass = to_texture(color);
    pass.shading_rate = rates;
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK);
    /* A tile short, across and down; more than there are tiles is no harm. */
    pass.shading_rate = texture(device, RATE(.width = TILES - 1, .height = TILES));
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "shading_rate_tile"));
    pass.shading_rate = texture(device, RATE(.width = TILES, .height = TILES - 1));
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "shading_rate_tile"));
    pass.shading_rate = texture(device, RATE(.width = TILES * 2, .height = TILES * 2));
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK);
    /* A surface's tiles are counted by the size it has now. */
    fx_rhi_pass_desc shown = to_surface(surface(device, TARGET_SIDE, TARGET_SIDE)), larger = to_surface(surface(device, TARGET_SIDE, TARGET_SIDE * 2));
    shown.shading_rate = larger.shading_rate = rates;
    FX_CHECK(pass_alone(device, &shown) == FX_RHI_OK);
    FX_CHECK(pass_alone(device, &larger) == FX_RHI_INVALID_ARGUMENT && says(device, "shading_rate_tile"));
    /* A pass of depth alone has a size too. */
    fx_rhi_pass_desc deep = {.depth = fx_rhi_depth_to(texture(device, TEX(.width = TARGET_SIDE, .height = TARGET_SIDE * 2, .format = FX_RHI_DEPTH32_FLOAT, .usage = RT)))};
    deep.shading_rate = rates;
    FX_CHECK(pass_alone(device, &deep) == FX_RHI_INVALID_ARGUMENT && says(device, "shading_rate_tile"));

    /* Not made for it, still being written, and gone. */
    pass.shading_rate = texture(device, TEX(.width = TILES, .height = TILES, .format = FX_RHI_R8_UINT));
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "USAGE_SHADING_RATE"));
    pass.shading_rate = rates;
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_texture(device, rates, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "STORAGE"));
    fx_rhi_destroy_texture(device, rates);
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "not alive"));
    fx_rhi_device_close(device);

    /* Where the device takes no rates neither the picture nor its pass is had. */
    device = nothing();
    FX_CHECK(!fx_rhi_device_caps(device)->limits.shading_rate_tile && !fx_rhi_device_caps(device)->limits.shading_rates);
    FX_CHECK(try_texture(device, RATE(.width = 8, .height = 8)) == FX_RHI_UNSUPPORTED && says(device, "shading rate"));
    pass = to_texture(texture(device, TEX(.width = 8, .height = 8, .usage = RT)));
    pass.shading_rate = texture(device, TEX(.width = 8, .height = 8, .format = FX_RHI_R8_UINT));
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_UNSUPPORTED && says(device, "shading rate"));
    fx_rhi_device_close(device);
}

static void fewer_colour_attachments(void) {
    fx_rhi_device *device = tweaked(modest_caps);
    fx_rhi_pass_desc pass = to_texture(texture(device, TEX(.width = 8, .height = 8, .usage = RT)));
    pass.colors[1] = fx_rhi_color_to_texture(texture(device, TEX(.width = 8, .height = 8, .usage = RT)));
    pass.colors[2] = fx_rhi_color_to_texture(texture(device, TEX(.width = 8, .height = 8, .usage = RT)));
    pass.color_count = 2;
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_OK);
    pass.color_count = 3;
    FX_CHECK(pass_alone(device, &pass) == FX_RHI_INVALID_ARGUMENT && says(device, "max_color_attachments"));
    fx_rhi_device_close(device);
}

static fx_rhi_result refuses(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable) {
    (void)desc, (void)impl, (void)vtable;
    return FX_RHI_NO_DEVICE;
}

/* ---- Rays --------------------------------------------------------------- */

static void ray_caps(fx_rhi_caps *caps) {
    caps->features |= FX_RHI_FEATURE_RAY_STRUCTURES | FX_RHI_FEATURE_RAY_QUERIES | FX_RHI_FEATURE_COMPUTE | FX_RHI_FEATURE_ASYNC_COMPUTE;
}

static void building_caps(fx_rhi_caps *caps) { caps->features |= FX_RHI_FEATURE_RAY_STRUCTURES; }

/* A ray mesh or scene that is only its address; what a compaction needs is
 * known when the test says so. */
enum { RAY_ADDRESS = 0x1000, RAY_BYTES = 65536 };
static uint64_t ray_compacted;
static uint32_t rays_alive, ray_stride;

static fx_rhi_result stub_ray_mesh(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native) {
    (void)impl;
    ray_stride = desc->vertex_stride;
    rays_alive++;
    *native = &rays_alive;
    return FX_RHI_OK;
}
static fx_rhi_result stub_ray_scene(void *impl, const fx_rhi_ray_scene_desc *desc, void **native) {
    (void)impl, (void)desc;
    rays_alive++;
    *native = &rays_alive;
    return FX_RHI_OK;
}
static void stub_ray_gone(void *impl, void *native) { (void)impl, (void)native, rays_alive--; }
static void stub_ray_info(void *impl, void *native, fx_rhi_ray_info *out) {
    (void)impl, (void)native;
    *out = (fx_rhi_ray_info){RAY_ADDRESS, RAY_BYTES, ray_compacted};
}
static fx_rhi_result stub_submit_to(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                                    fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done) {
    (void)impl, (void)device, (void)commands, (void)count, (void)passes, (void)queue, (void)wait_queue, (void)wait_value;
    *done = 1;
    return FX_RHI_OK;
}

static fx_rhi_device *tracing(void (*caps)(fx_rhi_caps *)) {
    fx_rhi_device *device = tweaked(caps);
    tweaked_vtable.create_ray_mesh = stub_ray_mesh, tweaked_vtable.destroy_ray_mesh = stub_ray_gone, tweaked_vtable.ray_mesh_info = stub_ray_info;
    tweaked_vtable.create_ray_scene = stub_ray_scene, tweaked_vtable.destroy_ray_scene = stub_ray_gone, tweaked_vtable.ray_scene_info = stub_ray_info;
    tweaked_vtable.submit_to = stub_submit_to;
    return device;
}

static fx_rhi_buffer ray_input(fx_rhi_device *device, fx_rhi_buffer_kind kind, uint32_t usage, size_t size) {
    fx_rhi_buffer out = {0};
    FX_REQUIRE(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = kind, .usage = usage, .size = size}, &out) == FX_RHI_OK);
    return out;
}

/* A quad: four positions, two triangles. */
enum { QUAD_VERTICES = 4, QUAD_INDICES = 6 };
static const fx_rhi_ray_range quad_range = {.index_count = QUAD_INDICES};
#define QUAD(...) (&(fx_rhi_ray_mesh_desc){.ranges = &quad_range, .range_count = 1, .vertex_count = QUAD_VERTICES, __VA_ARGS__})

static fx_rhi_result mesh_built(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_buffer vertices, uint32_t vertex_offset, fx_rhi_buffer indices,
                                uint32_t index_offset, fx_rhi_ray_build how) {
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, vertex_offset, indices, index_offset, how);
    return fx_rhi_submit(device);
}

static fx_rhi_result scene_built(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_buffer instances, uint32_t offset, uint32_t count) {
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, instances, offset, count);
    return fx_rhi_submit(device);
}

static void a_ray_mesh_is_whole_triangles(void) {
    FX_CHECK(sizeof(fx_rhi_ray_instance) == 64 && sizeof(fx_rhi_command) == 48);
    fx_rhi_device *device = tracing(ray_caps);
    fx_rhi_ray_mesh mesh;
    FX_CHECK(fx_rhi_create_ray_mesh(device, QUAD(.label = "quad"), &mesh) == FX_RHI_OK && ray_stride == 12 && rays_alive == 1);
    fx_rhi_ray_info info;
    FX_CHECK(fx_rhi_ray_mesh_info_of(device, mesh, &info) == FX_RHI_OK && info.address == RAY_ADDRESS && info.bytes == RAY_BYTES);
    fx_rhi_destroy_ray_mesh(device, mesh);
    FX_CHECK(rays_alive == 0 && fx_rhi_ray_mesh_info_of(device, mesh, &info) == FX_RHI_INVALID_HANDLE);
#define REFUSED(desc, why) FX_CHECK(fx_rhi_create_ray_mesh(device, desc, &mesh) == FX_RHI_INVALID_ARGUMENT && says(device, why) && !mesh.bits)
    REFUSED(QUAD(.vertex_stride = 8), "vertex stride");
    REFUSED(QUAD(.vertex_stride = 14), "vertex stride");
    REFUSED(QUAD(.flags = 8), "no such flag");
    REFUSED(QUAD(.index_format = (fx_rhi_index_format)2), "index format");
    REFUSED((&(fx_rhi_ray_mesh_desc){.ranges = &quad_range, .range_count = 1}), "no vertices");
    REFUSED((&(fx_rhi_ray_mesh_desc){.vertex_count = 3}), "from one range");
    static const fx_rhi_ray_range half = {.index_count = 4}, none = {0}, past = {.index_count = 3, .first_vertex = QUAD_VERTICES};
    static const fx_rhi_ray_range wraps = {.first_index = UINT32_MAX, .index_count = 3};
    REFUSED((&(fx_rhi_ray_mesh_desc){.ranges = &half, .range_count = 1, .vertex_count = 4}), "whole triangles");
    REFUSED((&(fx_rhi_ray_mesh_desc){.ranges = &none, .range_count = 1, .vertex_count = 4}), "whole triangles");
    REFUSED((&(fx_rhi_ray_mesh_desc){.ranges = &past, .range_count = 1, .vertex_count = 4}), "first_vertex");
    REFUSED((&(fx_rhi_ray_mesh_desc){.ranges = &wraps, .range_count = 1, .vertex_count = 4}), "FX_RHI_MAX_RAY_TRIANGLES");
#undef REFUSED
    fx_rhi_ray_scene scene;
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){0}, &scene) == FX_RHI_INVALID_ARGUMENT && says(device, "capacity"));
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = FX_RHI_MAX_RAY_INSTANCES + 1}, &scene) == FX_RHI_INVALID_ARGUMENT);
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = 1, .flags = FX_RHI_RAY_REFITTABLE}, &scene) == FX_RHI_INVALID_ARGUMENT);
    /* What is left alive goes with the device. */
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = 1}, &scene) == FX_RHI_OK);
    FX_CHECK(fx_rhi_create_ray_mesh(device, QUAD(.vertex_stride = 32), &mesh) == FX_RHI_OK && ray_stride == 32);
    fx_rhi_device_close(device);
    FX_CHECK(rays_alive == 0);
}

static void a_ray_mesh_is_built_from_what_it_was_made_for(void) {
    enum { STRIDE = 16, OFFSET = 8, VERTEX_BYTES = OFFSET + (QUAD_VERTICES - 1) * STRIDE + 12, INDEX_BYTES = 4 + QUAD_INDICES * 2 };
    fx_rhi_device *device = tracing(ray_caps);
    fx_rhi_buffer vertices = ray_input(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS | FX_RHI_BUFFER_STORAGE, VERTEX_BYTES);
    fx_rhi_buffer indices = ray_input(device, FX_RHI_INDEX_BUFFER, FX_RHI_BUFFER_RAYS, INDEX_BYTES);
    fx_rhi_buffer plain = buffer(device, FX_RHI_VERTEX_BUFFER, 256);
    fx_rhi_ray_mesh mesh, still;
    FX_REQUIRE(fx_rhi_create_ray_mesh(device, QUAD(.vertex_stride = STRIDE, .flags = FX_RHI_RAY_REFITTABLE | FX_RHI_RAY_COMPACTABLE), &mesh) == FX_RHI_OK);
    FX_REQUIRE(fx_rhi_create_ray_mesh(device, QUAD(.vertex_stride = STRIDE), &still) == FX_RHI_OK);
#define REFUSED(r, why) FX_CHECK((r) == FX_RHI_INVALID_ARGUMENT && says(device, why))
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_REFIT), "never built");
    REFUSED(mesh_built(device, mesh, plain, 0, indices, 4, FX_RHI_RAY_BUILD), "FX_RHI_BUFFER_RAYS");
    REFUSED(mesh_built(device, mesh, vertices, OFFSET + 4, indices, 4, FX_RHI_RAY_BUILD), "past the end");
    REFUSED(mesh_built(device, mesh, vertices, 2, indices, 4, FX_RHI_RAY_BUILD), "not a multiple");
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, indices, 6, FX_RHI_RAY_BUILD), "past the end");
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, indices, 1, FX_RHI_RAY_BUILD), "not a multiple");
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, (fx_rhi_buffer){0}, 4, FX_RHI_RAY_BUILD), "not alive");
    REFUSED(mesh_built(device, (fx_rhi_ray_mesh){0}, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD), "not alive");
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, indices, 4, (fx_rhi_ray_build)2), "nothing else");
    fx_rhi_begin(device);
    fx_rhi_cmd_barrier_buffer(device, vertices, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD);
    REFUSED(fx_rhi_submit(device), "in STORAGE");

    /* None of those lists went through: it is still not built. */
    REFUSED(mesh_built(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_REFIT), "never built");
    FX_CHECK(mesh_built(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD) == FX_RHI_OK);
    FX_CHECK(mesh_built(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_REFIT) == FX_RHI_OK);
    FX_CHECK(mesh_built(device, still, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD) == FX_RHI_OK);
    REFUSED(mesh_built(device, still, vertices, OFFSET, indices, 4, FX_RHI_RAY_REFIT), "FX_RHI_RAY_REFITTABLE");

    ray_compacted = 0;
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, mesh);
    REFUSED(fx_rhi_submit(device), "not said yet");
    ray_compacted = RAY_BYTES / 2;
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, mesh);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_begin(device); /* the size known is the build's before this one */
    fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_compact_ray_mesh(device, mesh);
    REFUSED(fx_rhi_submit(device), "not said yet");
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, still);
    REFUSED(fx_rhi_submit(device), "FX_RHI_RAY_COMPACTABLE");

    fx_rhi_texture t = texture(device, TEX(.width = 4, .height = 4, .usage = BOTH));
    fx_rhi_pass_desc pass = to_texture(t);
    fx_rhi_begin(device);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_end_pass(device);
    REFUSED(fx_rhi_submit(device), "inside a pass");
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_mesh(device, mesh, vertices, OFFSET, indices, 4, FX_RHI_RAY_BUILD);
    REFUSED(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, NULL), "graphics queue");
    fx_rhi_device_close(device);
}

static void a_ray_scene_is_built_before_it_is_traced(void) {
    enum { CAPACITY = 3, RECORD = sizeof(fx_rhi_ray_instance) };
    fx_rhi_device *device = tracing(ray_caps);
    fx_rhi_buffer records = ray_input(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, 16 + CAPACITY * RECORD);
    fx_rhi_ray_scene scene;
    FX_REQUIRE(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = CAPACITY}, &scene) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_set_ray_scene(device, scene);
    REFUSED(fx_rhi_submit(device), "never built");
    REFUSED(scene_built(device, scene, records, 0, CAPACITY + 1), "capacity");
    REFUSED(scene_built(device, scene, records, 32, CAPACITY), "past the end");
    REFUSED(scene_built(device, scene, records, 8, 1), "not a multiple");
    REFUSED(scene_built(device, (fx_rhi_ray_scene){0}, records, 0, 1), "not alive");
    fx_rhi_begin(device);
    fx_rhi_cmd_set_ray_scene(device, (fx_rhi_ray_scene){0});
    REFUSED(fx_rhi_submit(device), "not alive");
    /* Of no instances it needs no buffer. */
    FX_CHECK(scene_built(device, scene, (fx_rhi_buffer){0}, 0, 0) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 16, CAPACITY);
    fx_rhi_cmd_set_ray_scene(device, scene);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_begin(device); /* either queue traces one */
    fx_rhi_cmd_set_ray_scene(device, scene);
    FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, NULL) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    REFUSED(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, NULL), "graphics queue");
#undef REFUSED
    fx_rhi_device_close(device);

    /* A card may build what its shaders cannot trace. */
    device = tracing(building_caps);
    FX_REQUIRE(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = CAPACITY}, &scene) == FX_RHI_OK);
    FX_CHECK(scene_built(device, scene, (fx_rhi_buffer){0}, 0, 0) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_set_ray_scene(device, scene);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED && says(device, "FX_RHI_FEATURE_RAY_QUERIES"));
    fx_rhi_device_close(device);
}

static void choosing_a_backend(void) {
    static const char *const names[] = {"auto", "none", "gl", "gles", "d3d11", "d3d12", "webgl", "vulkan", "other"};
    size_t count;
    const fx_rhi_backend *available = fx_rhi_available(&count);
    FX_CHECK(count >= 1 && available[count - 1] == FX_RHI_NONE);
    for (size_t i = 0; i < count; i++) {
        fx_rhi_opener opener;
        FX_CHECK(fx_rhi_opener_of(available[i], &opener));
        FX_CHECK(strcmp(opener.name, names[available[i]]) == 0 && opener.tag == available[i]);
        bool d3d = available[i] == FX_RHI_D3D11 || available[i] == FX_RHI_D3D12 || available[i] == FX_RHI_VULKAN;
        FX_CHECK(opener.clip == (d3d ? FX_RHI_CLIP_D3D : FX_RHI_CLIP_GL));
    }
    fx_rhi_opener opener;
    FX_CHECK(!fx_rhi_opener_of(FX_RHI_OTHER, &opener) && !fx_rhi_opener_of(FX_RHI_AUTO, &opener));
    (void)fx_rhi_vulkan_loader_available(); /* safe with or without a loader */

    /* A caller's backend under its own name and clip space, and working. */
    fx_rhi_opener none;
    fx_rhi_opener_of(FX_RHI_NONE, &none);
    fx_rhi_opener mine = {"mine", FX_RHI_OTHER, FX_RHI_CLIP_D3D, none.open};
    fx_rhi_device *device;
    FX_REQUIRE(fx_rhi_device_open_with(NULL, &mine, &device) == FX_RHI_OK);
    FX_CHECK(fx_rhi_device_backend(device) == FX_RHI_OTHER && fx_rhi_device_clip(device) == FX_RHI_CLIP_D3D);
    FX_CHECK(strcmp(fx_rhi_device_info(device).name, "mine") == 0 && strcmp(fx_rhi_device_info(device).renderer, "nothing at all") == 0);
    fx_rhi_buffer b = buffer(device, FX_RHI_VERTEX_BUFFER, 16);
    fx_rhi_destroy_buffer(device, b);
    FX_CHECK(fx_rhi_update_buffer(device, b, 0, "1234", 4) == FX_RHI_INVALID_HANDLE);
    fx_rhi_device_close(device);

    fx_rhi_opener absent = {"absent", FX_RHI_OTHER, FX_RHI_CLIP_GL, refuses};
    FX_CHECK(fx_rhi_device_open_with(NULL, &absent, &device) == FX_RHI_NO_DEVICE && device == NULL);
    FX_CHECK(fx_rhi_abi_version() == FX_RHI_ABI_VERSION);
}

static void formats_know_their_sizes(void) {
    FX_CHECK(fx_rhi_format_describe(FX_RHI_RGBA8_UNORM)->block_bytes == 4);
    FX_CHECK(fx_rhi_format_describe(FX_RHI_RGBA32_FLOAT)->block_bytes == 16 && fx_rhi_format_describe(FX_RHI_RGBA32_FLOAT)->is_float);
    FX_CHECK(fx_rhi_format_describe(FX_RHI_DEPTH24_STENCIL8)->depth && fx_rhi_format_describe(FX_RHI_DEPTH24_STENCIL8)->stencil);
    FX_CHECK(fx_rhi_format_describe(FX_RHI_BGRA8_UNORM_SRGB)->srgb && !fx_rhi_format_describe(FX_RHI_BGRA8_UNORM)->srgb);
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        const fx_rhi_format_info *i = fx_rhi_format_describe((fx_rhi_format)f);
        FX_CHECK(i->block_bytes && i->channels && i->block_width == i->block_height);
        FX_CHECK(fx_rhi_format_is_compressed((fx_rhi_format)f) == (i->block_width > 1));
        FX_CHECK(!(i->stencil && !i->depth));
    }
    /* A compressed format counts blocks, and the last one counts whole. */
    FX_CHECK(fx_rhi_format_row_bytes(FX_RHI_BC1_RGBA_UNORM, 10) == 24 && fx_rhi_format_row_count(FX_RHI_BC1_RGBA_UNORM, 10) == 3);
    FX_CHECK(fx_rhi_format_image_bytes(FX_RHI_BC7_RGBA_UNORM, 1, 1) == 16);
    FX_CHECK(fx_rhi_format_row_bytes(FX_RHI_ASTC_6X6_UNORM, 13) == 48);
    FX_CHECK(fx_rhi_format_image_bytes(FX_RHI_RGBA16_FLOAT, 3, 2) == 48);
    /* Mip levels halve down to one texel. */
    FX_CHECK(fx_rhi_mip_extent(16, 0) == 16 && fx_rhi_mip_extent(16, 3) == 2 && fx_rhi_mip_extent(16, 9) == 1 && fx_rhi_mip_extent(5, 40) == 1);
    FX_CHECK(fx_rhi_full_mip_count(1, 1, 1) == 1 && fx_rhi_full_mip_count(16, 8, 1) == 5 && fx_rhi_full_mip_count(1, 1, 300) == 9);
    FX_CHECK(fx_rhi_vertex_format_size(FX_RHI_FLOAT3) == 12 && fx_rhi_vertex_format_size(FX_RHI_UBYTE4_NORM) == 4);
    FX_CHECK(sizeof(fx_rhi_command) == 48 && sizeof(fx_rhi_buffer) == 8);
    FX_CHECK(FX_RHI_BLEND_ALPHA.enabled && FX_RHI_BLEND_ALPHA.src_rgb == FX_RHI_SRC_ALPHA && FX_RHI_BLEND_ALPHA.dst_alpha == FX_RHI_ONE_MINUS_SRC_ALPHA);
}

static void the_log_prints_without_a_c_library(void) {
    char text[32];
    fx_rhi_log log = {text, 0, sizeof text};
    fx_rhi_log_print(&log, "%s %d %u %x %zu %lld%%", "a", -12, 34u, 255u, (size_t)56, -7ll);
    FX_CHECK(strcmp(text, "a -12 34 ff 56 -7%") == 0);
    fx_rhi_log_print(&log, " and much more than will fit in it");
    FX_CHECK(log.length == sizeof text - 1 && text[sizeof text - 1] == 0);
    /* A width, made up with zeros after the sign or spaces before it: an
     * HRESULT is 0x%08lx. */
    char padded[64];
    fx_rhi_log widths = {padded, 0, sizeof padded};
    fx_rhi_log_print(&widths, "0x%08lx 0x%08lx|%5d|%03d|%4s|%02x", 0x80070057ul, 0x57ul, -12, -7, "ab", 255u);
    FX_CHECK(strcmp(padded, "0x80070057 0x00000057|  -12|-07|  ab|ff") == 0);
}

static void a_long_list_grows_once(void) {
    fx_rhi_device *device = nothing();
    fx_rhi_surface window = surface(device, 8, 8);
    fx_rhi_pass_desc pass = to_surface(window);
    /* Many frames grow the list once and keep it. */
    for (int frame = 0; frame < 3; frame++) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        for (int i = 0; i < 1000; i++) fx_rhi_cmd_set_viewport(device, fx_rhi_viewport_of(8, 8));
        fx_rhi_cmd_end_pass(device);
        FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    }
    fx_rhi_device_close(device);
}

/* ---- What a frame's parts are called ------------------------------------ */

static void all_caps(fx_rhi_caps *out) { (void)out; }

static char name_seen[FX_RHI_MAX_NAME + 1];
static fx_rhi_result keep_name(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    (void)impl, (void)device, (void)passes;
    FX_REQUIRE(count == 1 && commands->kind == FX_RHI_CMD_NAME);
    memcpy(name_seen, fx_rhi_name_of(commands), commands->slot);
    name_seen[commands->slot] = 0;
    return FX_RHI_OK;
}

static const char *kept_of(fx_rhi_device *device, const char *name) {
    fx_rhi_begin(device);
    fx_rhi_cmd_name(device, name);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    return name_seen;
}

/* A name comes to the backend whole, or as many whole letters of it as there
 * is room for; one recorded by hand may not say it is longer. */
static void a_name_is_cut_between_letters(void) {
#define TEN "0123456789"
    fx_rhi_device *device = tweaked(all_caps);
    tweaked_vtable.submit = keep_name;
    FX_CHECK(strcmp(kept_of(device, ""), "") == 0);
    FX_CHECK(strcmp(kept_of(device, "the sun's shadows"), "the sun's shadows") == 0);
    FX_CHECK(strcmp(kept_of(device, TEN TEN TEN TEN), TEN TEN TEN TEN) == 0);
    FX_CHECK(strcmp(kept_of(device, TEN TEN TEN TEN "."), TEN TEN TEN TEN) == 0);
    FX_CHECK(strcmp(kept_of(device, TEN TEN TEN "012345678\xC3\xA9"), TEN TEN TEN "012345678") == 0);     /* two bytes, room for one */
    FX_CHECK(strcmp(kept_of(device, TEN TEN TEN "01234567\xC3\xA9."), TEN TEN TEN "01234567\xC3\xA9") == 0); /* and for both */
    fx_rhi_device_close(device);

    /* In and outside a pass, where nothing draws too. */
    device = nothing();
    fx_rhi_pass_desc pass = to_surface(surface(device, 8, 8));
    fx_rhi_begin(device);
    fx_rhi_cmd_name(device, "outside");
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_name(device, "inside");
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_OK);
    fx_rhi_command name = {.kind = FX_RHI_CMD_NAME, .slot = FX_RHI_MAX_NAME + 1};
    fx_rhi_begin(device);
    fx_rhi_record(device, &name, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_INVALID_ARGUMENT && says(device, "command 0") && says(device, "name"));

    /* What is done as it is handed over is behind as soon. */
    FX_CHECK(fx_rhi_point_passed(device, (fx_rhi_point){0}) && fx_rhi_point_passed(device, fx_rhi_point_now(device)));
    fx_rhi_device_close(device);
}

/* ---- A device that is lost ---------------------------------------------- */

static bool stopped;
static bool say_stopped(void *impl) { return (void)impl, stopped; }
static fx_rhi_result fail_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) { return (void)impl, (void)desc, (void)native, FX_RHI_FAILED; }
static fx_rhi_result fail_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    return (void)impl, (void)desc, (void)native, FX_RHI_OUT_OF_MEMORY;
}
static fx_rhi_result fail_wrap(void *impl, const fx_rhi_outside_texture_desc *desc, void **native) {
    return (void)impl, (void)desc, (void)native, FX_RHI_INVALID_ARGUMENT;
}
static fx_rhi_result fail_present(void *impl, void *native, fx_rhi_present_mode mode) { return (void)impl, (void)native, (void)mode, FX_RHI_FAILED; }
static fx_rhi_result fail_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    return (void)impl, (void)device, (void)commands, (void)count, (void)passes, FX_RHI_FAILED;
}

/* What a backend's call fails of is told as it says while the device is
 * there, and as the device's loss once it is lost. */
static void what_fails_on_a_lost_device_fails_for_that(void) {
    fx_rhi_device *device = tweaked(all_caps);
    fx_rhi_surface surface;
    FX_REQUIRE(!fx_rhi_create_surface(device, &(fx_rhi_surface_desc){.width = 8, .height = 8}, &surface));
    tweaked_vtable.lost = say_stopped;
    tweaked_vtable.create_buffer = fail_buffer, tweaked_vtable.create_texture = fail_texture, tweaked_vtable.wrap_texture = fail_wrap;
    tweaked_vtable.present = fail_present, tweaked_vtable.submit = fail_submit;
    fx_rhi_buffer_desc bytes = {.kind = FX_RHI_VERTEX_BUFFER, .size = 64};
    fx_rhi_outside_texture_desc outside = {.image = 1, .texture = {.width = 8, .height = 8, .format = FX_RHI_RGBA8_UNORM}, .state = FX_RHI_OUTSIDE_SAMPLED};
    for (int lost = 0; lost < 2; lost++) {
        stopped = lost;
        fx_rhi_buffer b;
        fx_rhi_texture t;
        fx_rhi_store_work *work;
        FX_CHECK(fx_rhi_create_buffer(device, &bytes, &b) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_FAILED));
        FX_REQUIRE(!fx_rhi_begin_buffer(device, &bytes, &work));
        FX_CHECK(fx_rhi_finish_buffer(device, work, &b) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_FAILED));
        FX_CHECK(fx_rhi_create_texture(device, &outside.texture, &t) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_OUT_OF_MEMORY));
        FX_CHECK(fx_rhi_wrap_texture(device, &outside, &t) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_INVALID_ARGUMENT));
        fx_rhi_begin(device);
        FX_CHECK(fx_rhi_submit(device) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_FAILED));
        FX_CHECK(fx_rhi_present(device, surface) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_FAILED));
        /* These also where nothing failed: a program asks no more of a device than to show its frames. */
        FX_CHECK(fx_rhi_flush(device) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK));
        FX_CHECK(fx_rhi_resize_surface(device, surface, 4, 4) == (lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK));
        /* A mistake of the program's is one on any device. */
        FX_CHECK(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_VERTEX_BUFFER}, &b) == FX_RHI_INVALID_ARGUMENT);
    }
    stopped = false;
    fx_rhi_device_close(device);
}

/* ---- What nothing has --------------------------------------------------- */

/* The device that draws nothing has none of what lies beyond drawing, and
 * says so: storage, dispatches, indirect and mesh draws, bindless tables, the
 * compute queue, HDR and ray structures. */
static void beyond_drawing_is_unsupported(void) {
    fx_rhi_device *device = nothing();
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(caps->features < FX_RHI_FEATURE_COMPUTE && !caps->limits.max_storage_buffers && !caps->limits.max_bindless_textures);
    fx_rhi_buffer buffer;
    FX_CHECK(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_STORAGE_BUFFER, .size = 16}, &buffer) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_VERTEX_BUFFER, .usage = FX_RHI_BUFFER_INDIRECT, .size = 16}, &buffer) == FX_RHI_UNSUPPORTED);
    FX_CHECK(try_texture(device, TEX(.width = 8, .height = 8, .usage = FX_RHI_USAGE_STORAGE)) == FX_RHI_UNSUPPORTED);
    fx_rhi_shader shader;
    FX_CHECK(fx_rhi_create_shader(device, &(fx_rhi_shader_desc){.hlsl = {.compute = "[numthreads(1, 1, 1)] void main() {}"}}, &shader) == FX_RHI_UNSUPPORTED);
    fx_rhi_bindless table;
    FX_CHECK(fx_rhi_create_bindless(device, &(fx_rhi_bindless_desc){.textures = 1}, &table) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_create_buffer(device, &(fx_rhi_buffer_desc){.kind = FX_RHI_VERTEX_BUFFER, .usage = FX_RHI_BUFFER_RAYS, .size = 16}, &buffer) == FX_RHI_UNSUPPORTED);
    fx_rhi_ray_mesh mesh;
    FX_CHECK(fx_rhi_create_ray_mesh(device, QUAD(.flags = 0), &mesh) == FX_RHI_UNSUPPORTED && says(device, "no ray structures"));
    fx_rhi_ray_scene scene;
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = 1}, &scene) == FX_RHI_UNSUPPORTED);
    FX_CHECK(mesh_built(device, mesh, buffer, 0, buffer, 0, FX_RHI_RAY_BUILD) == FX_RHI_UNSUPPORTED);
    FX_CHECK(scene_built(device, scene, buffer, 0, 1) == FX_RHI_UNSUPPORTED);
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, mesh);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    fx_rhi_begin(device);
    fx_rhi_cmd_set_ray_scene(device, scene);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    fx_rhi_begin(device);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
    fx_rhi_fence done;
    fx_rhi_begin(device);
    FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, (fx_rhi_fence){0}, &done) == FX_RHI_UNSUPPORTED && done.bits == 0);
    fx_rhi_begin(device); /* one queue, no fences: the graphics queue without either is a plain submit */
    FX_CHECK(fx_rhi_submit_to(device, FX_RHI_QUEUE_GRAPHICS, (fx_rhi_fence){0}, NULL) == FX_RHI_OK);
    fx_rhi_surface surface;
    FX_CHECK(fx_rhi_create_surface(device, &(fx_rhi_surface_desc){.width = 8, .height = 8, .color_space = FX_RHI_COLOR_SPACE_HDR10}, &surface) == FX_RHI_UNSUPPORTED);
    FX_CHECK(fx_rhi_create_surface(device, &(fx_rhi_surface_desc){.width = 8, .height = 8}, &surface) == FX_RHI_OK);
    FX_CHECK(fx_rhi_surface_color_spaces(device, surface) == 1u << FX_RHI_COLOR_SPACE_SRGB);
    FX_CHECK(fx_rhi_set_color_space(device, surface, FX_RHI_COLOR_SPACE_SCRGB) == FX_RHI_UNSUPPORTED);
    fx_rhi_device_close(device);
}

int main(void) {
    keeps_its_books();
    a_luid_needs_cards();
    nothing_wraps_an_outside_image();
    nothing_is_shared();
    a_flush_is_ok_where_work_goes_at_once();
    creation_refuses_what_no_backend_could_do();
    a_surface_keeps_its_present_mode();
    a_uniform_range_is_aligned_and_inside();
    a_frame_goes_through_or_is_named();
    every_colour_attachment_is_checked();
    a_shape_a_format_lacks_is_unsupported_first();
    whole_blocks_where_the_device_wants_them();
    a_texture_is_a_shape();
    a_texture_that_does_not_add_up_is_named();
    what_the_device_lacks_is_unsupported();
    a_region_is_checked_against_its_level();
    a_compressed_texture_is_whole_blocks();
    a_read_names_its_image();
    depth_alone_a_level_or_a_face();
    multisampled_passes_resolve();
    generate_mips_outside_a_pass();
    fewer_colour_attachments();
    an_upscale_is_checked_and_copied();
    a_ray_mesh_is_whole_triangles();
    a_ray_mesh_is_built_from_what_it_was_made_for();
    a_ray_scene_is_built_before_it_is_traced();
    a_shading_rate_picture_is_checked();
    choosing_a_backend();
    formats_know_their_sizes();
    the_log_prints_without_a_c_library();
    a_long_list_grows_once();
    a_name_is_cut_between_letters();
    what_fails_on_a_lost_device_fails_for_that();
    beyond_drawing_is_unsupported();
    return fx_test_result("fluxion_rhi.h");
}
