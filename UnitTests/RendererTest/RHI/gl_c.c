/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The OpenGL backend without a GPU: the rules of both APIs, the books kept of
 * which images a pass drew, the byte shuffling, and caps from a driver that
 * is only a script. Anything that draws needs a window and lives in the
 * samples. */
#include <math.h>
#include <string.h>

#include "GL/fluxion_rhi_gl_rules.h"
#include "GLCommon/fluxion_rhi_glcommon.h"
#include "fluxion_test.h"

static fx_rhi_gl_context context(const char *version, const char *const *names, size_t count) {
    fx_rhi_gl_context ctx;
    FX_REQUIRE(fx_rhi_gl_context_of(&ctx, version, names, count));
    return ctx;
}
#define CTX(version, ...) context(version, (const char *const[]){NULL, __VA_ARGS__} + 1, sizeof((const char *const[]){NULL, __VA_ARGS__}) / sizeof(char *) - 1)

static const fx_rhi_gl_probe accepted = {true, true, 0, 0xF};

static fx_rhi_format_support support(fx_rhi_format format, fx_rhi_gl_context ctx, fx_rhi_gl_probe probe) {
    return fx_rhi_gl_format_support(format, &ctx, &probe);
}
static bool sampled(fx_rhi_format_support s) { return s.flags & FX_RHI_FORMAT_SAMPLED; }
static bool has(fx_rhi_format_support s, uint8_t flag) { return (s.flags & flag) != 0; }
static bool shape(fx_rhi_format_support s, fx_rhi_dimension d) { return s.dimensions >> d & 1; }

static void every_format_has_a_row_gl_can_be_given(void) {
    for (int f = 1; f < FX_RHI_R8_UINT; f++) {
        const fx_rhi_gl_format *row = fx_rhi_gl_format_of((fx_rhi_format)f);
        FX_REQUIRE(row && row->internal);
        if (fx_rhi_format_is_compressed((fx_rhi_format)f)) FX_CHECK(row->format == 0 && row->kind == 0);
        else FX_CHECK(row->format && row->kind);
        if (row->swap_rb) FX_CHECK(fx_rhi_format_describe((fx_rhi_format)f)->block_bytes == 4);
    }
    FX_CHECK(fx_rhi_gl_format_of(FX_RHI_FORMAT_NONE) == NULL && fx_rhi_gl_format_of(FX_RHI_R8_UINT) == NULL);
    /* The two BGRA formats are stored as their RGBA twin. */
    FX_CHECK(fx_rhi_gl_format_of(FX_RHI_BGRA8_UNORM)->swap_rb);
    FX_CHECK(fx_rhi_gl_format_of(FX_RHI_BGRA8_UNORM)->internal == fx_rhi_gl_format_of(FX_RHI_RGBA8_UNORM)->internal);
    FX_CHECK(fx_rhi_gl_format_of(FX_RHI_BGRA8_UNORM_SRGB)->internal == fx_rhi_gl_format_of(FX_RHI_RGBA8_UNORM_SRGB)->internal);
}

static void a_texture_is_gathered_tight_and_swapped(void) {
    /* Two BGRA texels a row, three bytes of padding after each, two rows. */
    const uint8_t bytes[] = {1, 2, 3, 4, 5, 6, 7, 8, 0, 0, 0, 9, 10, 11, 12, 13, 14, 15, 16, 0, 0, 0};
    uint8_t out[16];
    fx_rhi_gl_gather(out, bytes, 8, 2, 1, 11, 22, true);
    FX_CHECK(!memcmp(out, (uint8_t[]){3, 2, 1, 4, 7, 6, 5, 8, 11, 10, 9, 12, 15, 14, 13, 16}, 16));
    fx_rhi_gl_gather(out, bytes, 8, 2, 1, 11, 22, false);
    FX_CHECK(!memcmp(out, (uint8_t[]){1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 16));
}

static void floats_come_back_as_bytes_clamped_and_rows_turn_over(void) {
    FX_CHECK(fx_rhi_gl_unorm(-1) == 0 && fx_rhi_gl_unorm(NAN) == 0);
    FX_CHECK(fx_rhi_gl_unorm(7) == 255 && fx_rhi_gl_unorm(0.5f) == 128);
    uint8_t image[] = {1, 1, 2, 2, 3, 3};
    fx_rhi_gl_flip_rows(image, 3, 2);
    FX_CHECK(!memcmp(image, (uint8_t[]){3, 3, 2, 2, 1, 1}, 6));
    uint8_t one[] = {9, 8};
    fx_rhi_gl_flip_rows(one, 1, 2);
    FX_CHECK(one[0] == 9 && one[1] == 8);
    uint8_t grey[] = {7, 0, 0, 1, 9, 0, 0, 1};
    fx_rhi_gl_grey_from_red(grey, 2);
    FX_CHECK(!memcmp(grey, (uint8_t[]){7, 7, 7, 1, 9, 9, 9, 1}, 8));
}

static void a_compressed_format_needs_differ_by_api(void) {
    fx_rhi_gl_context gl = CTX("3.3.0 Fluxion"), es = CTX("OpenGL ES 3.0 Fluxion"), newer = CTX("4.6.0 Fluxion");
    /* ETC2 is ES 3.0's own and a desktop 4.3 thing; BC the other way about. */
    FX_CHECK(!sampled(support(FX_RHI_ETC2_RGB8_UNORM, gl, accepted)));
    FX_CHECK(sampled(support(FX_RHI_ETC2_RGB8_UNORM, es, accepted)));
    FX_CHECK(!sampled(support(FX_RHI_BC7_RGBA_UNORM, es, accepted)));
    FX_CHECK(!sampled(support(FX_RHI_BC7_RGBA_UNORM, gl, accepted)));
    FX_CHECK(sampled(support(FX_RHI_BC7_RGBA_UNORM, newer, accepted)));
    FX_CHECK(sampled(support(FX_RHI_ETC2_RGB8_UNORM, newer, accepted)));
    /* Or by an extension, with a version that is not enough. */
    FX_CHECK(sampled(support(FX_RHI_BC7_RGBA_UNORM, CTX("3.3.0 Fluxion", "GL_ARB_texture_compression_bptc"), accepted)));
    FX_CHECK(sampled(support(FX_RHI_BC7_RGBA_UNORM, CTX("OpenGL ES 3.0 Fluxion", "GL_EXT_texture_compression_bptc"), accepted)));
    /* A driver that says no is believed. */
    FX_CHECK(!sampled(support(FX_RHI_BC7_RGBA_UNORM, newer, (fx_rhi_gl_probe){0})));
    /* A compressed format is never drawn into, whatever a probe said. */
    fx_rhi_format_support s = support(FX_RHI_BC7_RGBA_UNORM, newer, accepted);
    FX_CHECK(!has(s, FX_RHI_FORMAT_RENDER_TARGET | FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS));
    FX_CHECK(has(s, FX_RHI_FORMAT_FILTERABLE) && s.sample_counts == 1);
}

static void es_filters_and_blends_float32_only_when_told(void) {
    fx_rhi_gl_context plain = CTX("OpenGL ES 3.0 Fluxion"), desktop = CTX("3.3.0 Fluxion");
    fx_rhi_gl_context told = CTX("OpenGL ES 3.0 Fluxion", "GL_OES_texture_float_linear", "GL_EXT_float_blend");
    fx_rhi_format_support s = support(FX_RHI_RGBA32_FLOAT, plain, accepted);
    FX_CHECK(sampled(s) && has(s, FX_RHI_FORMAT_RENDER_TARGET));
    FX_CHECK(!has(s, FX_RHI_FORMAT_FILTERABLE | FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS));
    s = support(FX_RHI_RGBA32_FLOAT, told, accepted);
    FX_CHECK(has(s, FX_RHI_FORMAT_FILTERABLE) && has(s, FX_RHI_FORMAT_BLENDABLE) && has(s, FX_RHI_FORMAT_GENERATE_MIPS));
    s = support(FX_RHI_RGBA32_FLOAT, desktop, accepted);
    FX_CHECK(has(s, FX_RHI_FORMAT_FILTERABLE) && has(s, FX_RHI_FORMAT_BLENDABLE) && has(s, FX_RHI_FORMAT_GENERATE_MIPS));
    /* Depth: not blended, no levels made, filtered by a comparing sampler on both. */
    for (int i = 0; i < 2; i++) {
        s = support(FX_RHI_DEPTH32_FLOAT, i ? desktop : plain, accepted);
        FX_CHECK(has(s, FX_RHI_FORMAT_RENDER_TARGET) && has(s, FX_RHI_FORMAT_FILTERABLE));
        FX_CHECK(!has(s, FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS));
    }
}

static void a_format_not_drawn_into_claims_one_sample(void) {
    fx_rhi_format_support s = support(FX_RHI_RGBA8_UNORM, CTX("3.3.0 Fluxion"), (fx_rhi_gl_probe){true, false, 6, 0xF});
    FX_CHECK(!has(s, FX_RHI_FORMAT_RENDER_TARGET | FX_RHI_FORMAT_GENERATE_MIPS | FX_RHI_FORMAT_BLENDABLE));
    FX_CHECK(s.sample_counts == 1);
}

static void samplers_differ_by_api(void) {
    const uint32_t always = FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS | FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT;
    const uint32_t border = FX_RHI_FEATURE_SAMPLER_BORDER, bias = FX_RHI_FEATURE_SAMPLER_LOD_BIAS;
    fx_rhi_gl_context desktop = CTX("3.3.0 Fluxion"), es30 = CTX("OpenGL ES 3.0 Fluxion"), es32 = CTX("OpenGL ES 3.2 Fluxion");
    fx_rhi_gl_context es_border = CTX("OpenGL ES 3.0 Fluxion", "GL_EXT_texture_border_clamp");
    FX_CHECK(fx_rhi_gl_features(&desktop, true) == (always | border | bias));
    FX_CHECK(!fx_rhi_gl_has_anisotropy(&desktop));
    FX_CHECK(fx_rhi_gl_features(&es30, true) == always);
    FX_CHECK(!fx_rhi_gl_has_anisotropy(&es30));
    FX_CHECK(fx_rhi_gl_features(&es32, true) == (always | border));
    FX_CHECK(fx_rhi_gl_features(&es_border, true) == (always | border));
    /* A border colour is a vector: without the command there is no border. */
    FX_CHECK(!(fx_rhi_gl_features(&desktop, false) & border) && !(fx_rhi_gl_features(&es_border, false) & border));
    fx_rhi_gl_context a46 = CTX("4.6.0 Fluxion"), ext = CTX("3.3.0 Fluxion", "GL_EXT_texture_filter_anisotropic");
    fx_rhi_gl_context arb = CTX("3.3.0 Fluxion", "GL_ARB_texture_filter_anisotropic");
    fx_rhi_gl_context es_ext = CTX("OpenGL ES 3.0 Fluxion", "GL_EXT_texture_filter_anisotropic");
    FX_CHECK(fx_rhi_gl_has_anisotropy(&a46) && fx_rhi_gl_has_anisotropy(&ext) && fx_rhi_gl_has_anisotropy(&arb));
    FX_CHECK(fx_rhi_gl_has_anisotropy(&es_ext));
    /* ES 3.2 has none of it in the core: an ES version is not a desktop one. */
    FX_CHECK(!fx_rhi_gl_has_anisotropy(&es32));
}

static void shapes_are_the_drivers_and_compressed_is_never_a_volume(void) {
    fx_rhi_gl_context desktop = CTX("4.6.0 Fluxion", "GL_EXT_texture_compression_s3tc"), es = CTX("OpenGL ES 3.0 Fluxion");
    fx_rhi_gl_probe no_volume = accepted;
    no_volume.dimensions &= (uint8_t)~(1u << FX_RHI_D3);
    fx_rhi_format_support s = support(FX_RHI_DEPTH32_FLOAT, desktop, no_volume);
    FX_CHECK(shape(s, FX_RHI_D2) && shape(s, FX_RHI_D2_ARRAY) && shape(s, FX_RHI_CUBE) && !shape(s, FX_RHI_D3));
    const uint8_t flat = 1u << FX_RHI_D2 | 1u << FX_RHI_CUBE;
    s = support(FX_RHI_RGBA8_UNORM, desktop, (fx_rhi_gl_probe){true, true, 0, flat});
    FX_CHECK(s.dimensions == flat);
    s = support(FX_RHI_BC1_RGBA_UNORM, desktop, accepted);
    FX_CHECK(!shape(s, FX_RHI_D3) && shape(s, FX_RHI_D2_ARRAY) && shape(s, FX_RHI_CUBE) && shape(s, FX_RHI_D2));
    s = support(FX_RHI_ETC2_RGB8_UNORM, es, accepted);
    FX_CHECK(!shape(s, FX_RHI_D3) && shape(s, FX_RHI_D2_ARRAY));
    fx_rhi_gl_probe no_stack = accepted;
    no_stack.dimensions &= (uint8_t)~(1u << FX_RHI_D2_ARRAY);
    s = support(FX_RHI_BC1_RGBA_UNORM, desktop, no_stack);
    FX_CHECK(!shape(s, FX_RHI_D2_ARRAY) && shape(s, FX_RHI_CUBE));
    /* Nothing is claimed of a format that is not there at all. */
    FX_CHECK(support(FX_RHI_BC1_RGBA_UNORM, CTX("3.3.0 Fluxion"), accepted).dimensions == 0);
}

static fx_rhi_gl_images books(fx_rhi_dimension dimension, uint32_t depth_or_layers, uint32_t mips) {
    fx_rhi_gl_images images;
    FX_REQUIRE(fx_rhi_gl_images_init(&images, dimension, dimension == FX_RHI_CUBE ? 6 : depth_or_layers, mips));
    return images;
}

static void an_image_is_a_level_of_a_layer(void) {
    /* A volume of four: four slices, then two, then one. */
    fx_rhi_gl_images volume = books(FX_RHI_D3, 4, 3), array = books(FX_RHI_D2_ARRAY, 3, 3), cube = books(FX_RHI_CUBE, 1, 2);
    FX_CHECK(volume.count == 7 && array.count == 9 && cube.count == 12);
    fx_rhi_gl_mark_drawn(&volume, 2, 0);
    FX_CHECK(volume.drawn[0] == 1u << 6);
    fx_rhi_gl_mark_drawn(&cube, 1, 5);
    FX_CHECK(cube.drawn[1] == 1u << 3);
    /* Not images at all: taken as drawn, and marking them does nothing. */
    FX_CHECK(fx_rhi_gl_is_drawn(&volume, 1, 2) && fx_rhi_gl_is_drawn(&volume, 3, 0));
    fx_rhi_gl_mark_drawn(&array, 5, 0);
    fx_rhi_gl_mark_written(&array, &(fx_rhi_texture_region){.mip = 5, .depth = 1});
    for (uint32_t mip = 0; mip < 3; mip++)
        for (uint32_t layer = 0; layer < 3; layer++) FX_CHECK(!fx_rhi_gl_is_drawn(&array, mip, layer));
    fx_rhi_gl_images_free(&volume);
    fx_rhi_gl_images_free(&array);
    fx_rhi_gl_images_free(&cube);
}

static void a_pass_draws_a_write_undoes_a_chain_takes_after_its_first(void) {
    fx_rhi_gl_images a = books(FX_RHI_D2_ARRAY, 3, 3);
    fx_rhi_gl_mark_drawn(&a, 0, 1);
    fx_rhi_gl_mark_drawn(&a, 1, 2);
    FX_CHECK(fx_rhi_gl_is_drawn(&a, 0, 1) && fx_rhi_gl_is_drawn(&a, 1, 2));
    FX_CHECK(!fx_rhi_gl_is_drawn(&a, 0, 0) && !fx_rhi_gl_is_drawn(&a, 0, 2) && !fx_rhi_gl_is_drawn(&a, 1, 1));
    /* A write to an image is to all of it; the neighbours do not notice. */
    fx_rhi_gl_mark_written(&a, &(fx_rhi_texture_region){.z = 1, .depth = 1, .width = 2, .height = 2});
    FX_CHECK(!fx_rhi_gl_is_drawn(&a, 0, 1) && fx_rhi_gl_is_drawn(&a, 1, 2));
    fx_rhi_gl_mark_drawn(&a, 0, 0);
    fx_rhi_gl_mark_drawn(&a, 0, 2);
    fx_rhi_gl_mark_written(&a, &(fx_rhi_texture_region){.depth = 3});
    FX_CHECK(!fx_rhi_gl_is_drawn(&a, 0, 0) && !fx_rhi_gl_is_drawn(&a, 0, 2) && fx_rhi_gl_is_drawn(&a, 1, 2));
    /* A chain from level zero is, in each layer, the way up its first level is. */
    fx_rhi_gl_mark_drawn(&a, 0, 0);
    fx_rhi_gl_inherit_drawn(&a);
    for (uint32_t mip = 1; mip < 3; mip++)
        FX_CHECK(fx_rhi_gl_is_drawn(&a, mip, 0) && !fx_rhi_gl_is_drawn(&a, mip, 1) && !fx_rhi_gl_is_drawn(&a, mip, 2));
    fx_rhi_gl_images_free(&a);

    /* A volume's slice of a level is the way up of the first slice going into it. */
    fx_rhi_gl_images v = books(FX_RHI_D3, 4, 3);
    fx_rhi_gl_mark_drawn(&v, 0, 2);
    fx_rhi_gl_mark_drawn(&v, 0, 3);
    fx_rhi_gl_inherit_drawn(&v);
    FX_CHECK(!fx_rhi_gl_is_drawn(&v, 1, 0) && fx_rhi_gl_is_drawn(&v, 1, 1) && !fx_rhi_gl_is_drawn(&v, 2, 0));
    fx_rhi_gl_mark_drawn(&v, 0, 0);
    fx_rhi_gl_inherit_drawn(&v);
    FX_CHECK(fx_rhi_gl_is_drawn(&v, 1, 0) && fx_rhi_gl_is_drawn(&v, 1, 1) && fx_rhi_gl_is_drawn(&v, 2, 0));
    fx_rhi_gl_images_free(&v);
}

/* ---- A driver that is only a script -------------------------------------- */

static const char *fake_version = "3.3.0 Fluxion";
static const char *const *fake_names;
static GLint fake_name_count, fake_last_samples;
static float fake_anisotropy = 1;

static const GLchar *FX_GL_APIENTRY fake_get_string(GLenum name) {
    return name == FX_GL_VERSION ? fake_version : name == FX_GL_RENDERER ? "A Script" : NULL;
}
static const GLchar *FX_GL_APIENTRY fake_get_stringi(GLenum name, GLuint index) {
    return name == FX_GL_EXTENSIONS && (GLint)index < fake_name_count ? fake_names[index] : NULL;
}
static void FX_GL_APIENTRY fake_get_integerv(GLenum pname, GLint *data) {
    switch (pname) {
    case FX_GL_NUM_EXTENSIONS: *data = fake_name_count; break;
    case FX_GL_MAX_TEXTURE_SIZE: *data = 8192; break;
    case FX_GL_MAX_3D_TEXTURE_SIZE: *data = 512; break;
    case FX_GL_MAX_CUBE_MAP_TEXTURE_SIZE: *data = 4096; break;
    case FX_GL_MAX_ARRAY_TEXTURE_LAYERS: *data = 256; break;
    case FX_GL_MAX_COLOR_ATTACHMENTS: *data = 8; break;
    case FX_GL_MAX_DRAW_BUFFERS: *data = 6; break;
    case FX_GL_MAX_RENDERBUFFER_SIZE: *data = 8192; break;
    case FX_GL_MAX_SAMPLES: *data = 8; break;
    default: *data = 0;
    }
}
static void FX_GL_APIENTRY fake_get_floatv(GLenum pname, GLfloat *data) { *data = pname == FX_GL_MAX_TEXTURE_MAX_ANISOTROPY ? fake_anisotropy : 0; }
static GLenum FX_GL_APIENTRY fake_get_error(void) { return FX_GL_NO_ERROR; }
static GLenum FX_GL_APIENTRY fake_status(GLenum target) { return (void)target, FX_GL_FRAMEBUFFER_COMPLETE; }
static void FX_GL_APIENTRY fake_storage(GLenum target, GLsizei samples, GLenum format, GLsizei w, GLsizei h) {
    (void)target, (void)format, (void)w, (void)h;
    fake_last_samples = samples;
}
static void FX_GL_APIENTRY fake_renderbuffer_parameter(GLenum target, GLenum pname, GLint *out) {
    (void)target;
    *out = pname == FX_GL_RENDERBUFFER_SAMPLES ? fake_last_samples : 0;
}
static void stub(void) {}

static void *fake_get(void *context, const char *name) {
    (void)context;
    static const struct { const char *name; void (*fn)(void); } known[] = {
        {"glGetString", (void (*)(void))fake_get_string},
        {"glGetStringi", (void (*)(void))fake_get_stringi},
        {"glGetIntegerv", (void (*)(void))fake_get_integerv},
        {"glGetFloatv", (void (*)(void))fake_get_floatv},
        {"glGetError", (void (*)(void))fake_get_error},
        {"glCheckFramebufferStatus", (void (*)(void))fake_status},
        {"glRenderbufferStorageMultisample", (void (*)(void))fake_storage},
        {"glGetRenderbufferParameteriv", (void (*)(void))fake_renderbuffer_parameter},
    };
    for (size_t i = 0; i < sizeof known / sizeof known[0]; i++)
        if (!strcmp(known[i].name, name)) return (void *)known[i].fn;
    return (void *)stub;
}
static void fake_swap(void *context) { (void)context; }
static void fake_size(void *context, uint32_t size[2]) { (void)context, size[0] = size[1] = 64; }

static fx_rhi_device *open_fake(const char *version, const char *const *names, GLint count) {
    fake_version = version, fake_names = names, fake_name_count = count;
    static int anchor;
    fx_rhi_gl_hooks hooks = {&anchor, fake_get, fake_swap, fake_size, NULL};
    fx_rhi_device_desc desc = {.backend = FX_RHI_GL, .gl = &hooks};
    fx_rhi_device *device = NULL;
    FX_REQUIRE(fx_rhi_device_open(&desc, &device) == FX_RHI_OK);
    return device;
}

static bool samples(fx_rhi_format_support s, uint32_t count) {
    for (uint32_t bit = 0; bit < 8; bit++)
        if (1u << bit == count) return s.sample_counts >> bit & 1;
    return false;
}

static void caps_come_from_the_driver(void) {
    static const char *const s3tc[] = {"GL_EXT_texture_compression_s3tc"};
    fx_rhi_device *device = open_fake("3.3.0 Fluxion", s3tc, 1);
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(caps->limits.max_texture_2d == 8192 && caps->limits.max_texture_3d == 512);
    FX_CHECK(caps->limits.max_texture_cube == 4096 && caps->limits.max_texture_layers == 256);
    /* The fewer of the framebuffer's places and the draw buffers. */
    FX_CHECK(caps->limits.max_color_attachments == 6);
    FX_CHECK(caps->limits.max_anisotropy == 1);
    FX_CHECK(caps->features & FX_RHI_FEATURE_SAMPLER_BORDER && caps->features & FX_RHI_FEATURE_SAMPLER_LOD_BIAS);
    FX_CHECK(caps->features & FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS && caps->features & FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT);
    FX_CHECK(has(caps->formats[FX_RHI_RGBA8_UNORM], FX_RHI_FORMAT_RENDER_TARGET));
    FX_CHECK(sampled(caps->formats[FX_RHI_BC4_R_UNORM]) && sampled(caps->formats[FX_RHI_BC1_RGBA_UNORM]));
    FX_CHECK(sampled(caps->formats[FX_RHI_BC3_RGBA_UNORM]) && !sampled(caps->formats[FX_RHI_BC1_RGBA_UNORM_SRGB]));
    FX_CHECK(!sampled(caps->formats[FX_RHI_BC7_RGBA_UNORM]) && !sampled(caps->formats[FX_RHI_ETC2_RGB8_UNORM]));
    FX_CHECK(!sampled(caps->formats[FX_RHI_ASTC_4X4_UNORM]));
    /* A count the driver gave is claimed, and one it did not is not. */
    FX_CHECK(samples(caps->formats[FX_RHI_RGBA8_UNORM], 4) && samples(caps->formats[FX_RHI_RGBA8_UNORM], 8));
    FX_CHECK(!samples(caps->formats[FX_RHI_RGBA8_UNORM], 16));
    FX_CHECK(!strcmp(fx_rhi_device_info(device).renderer, "A Script"));
    fx_rhi_device_close(device);
}

static void a_newer_driver_has_more(void) {
    static const char *const aniso[] = {"GL_EXT_texture_filter_anisotropic"};
    fake_anisotropy = 16;
    fx_rhi_device *device = open_fake("4.6.0 Fluxion", aniso, 1);
    fake_anisotropy = 1;
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    FX_CHECK(caps->limits.max_anisotropy == 16);
    FX_CHECK(sampled(caps->formats[FX_RHI_BC7_RGBA_UNORM]) && sampled(caps->formats[FX_RHI_ETC2_RGBA8_UNORM]));
    /* Still no S3TC: an extension on every version. */
    FX_CHECK(!sampled(caps->formats[FX_RHI_BC1_RGBA_UNORM]) && !sampled(caps->formats[FX_RHI_ASTC_6X6_UNORM]));
    fx_rhi_device_close(device);
}

static void caps_hold_together(void) {
    static const char *const all[] = {"GL_EXT_texture_compression_s3tc", "GL_EXT_texture_sRGB", "GL_KHR_texture_compression_astc_ldr"};
    fx_rhi_device *device = open_fake("4.6.0 Fluxion", all, 3);
    const fx_rhi_caps *caps = fx_rhi_device_caps(device);
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        fx_rhi_format_support s = caps->formats[f];
        const fx_rhi_format_info *info = fx_rhi_format_describe((fx_rhi_format)f);
        /* With those three and a 4.6 core every format is here but the one GL is not given. */
        FX_CHECK(sampled(s) == (f != FX_RHI_R8_UINT));
        if (!sampled(s)) continue;
        if (has(s, FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS)) FX_CHECK(has(s, FX_RHI_FORMAT_RENDER_TARGET));
        if (fx_rhi_format_is_compressed((fx_rhi_format)f)) FX_CHECK(!has(s, FX_RHI_FORMAT_RENDER_TARGET));
        if (info->depth) FX_CHECK(!has(s, FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS));
        FX_CHECK(s.sample_counts & 1);
        if (s.sample_counts > 1) FX_CHECK(has(s, FX_RHI_FORMAT_RENDER_TARGET));
    }
    fx_rhi_device_close(device);
}

static void no_hooks_no_device(void) {
    fx_rhi_device_desc desc = {.backend = FX_RHI_GL};
    fx_rhi_device *device = NULL;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_NO_DEVICE);
    /* A desktop context is no ES device, nor an old one a device at all. */
    static int anchor;
    fx_rhi_gl_hooks hooks = {&anchor, fake_get, fake_swap, fake_size, NULL};
    desc.gl = &hooks;
    desc.backend = FX_RHI_GLES;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_NO_DEVICE);
    fake_version = "3.2.0 Fluxion", fake_name_count = 0;
    desc.backend = FX_RHI_GL;
    FX_CHECK(fx_rhi_device_open(&desc, &device) == FX_RHI_NO_DEVICE);
}

int main(void) {
    every_format_has_a_row_gl_can_be_given();
    a_texture_is_gathered_tight_and_swapped();
    floats_come_back_as_bytes_clamped_and_rows_turn_over();
    a_compressed_format_needs_differ_by_api();
    es_filters_and_blends_float32_only_when_told();
    a_format_not_drawn_into_claims_one_sample();
    samplers_differ_by_api();
    shapes_are_the_drivers_and_compressed_is_never_a_volume();
    an_image_is_a_level_of_a_layer();
    a_pass_draws_a_write_undoes_a_chain_takes_after_its_first();
    caps_come_from_the_driver();
    a_newer_driver_has_more();
    caps_hold_together();
    no_hooks_no_device();
    return fx_test_result("fluxion_rhi GL");
}
