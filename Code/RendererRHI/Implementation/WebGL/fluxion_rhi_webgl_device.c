/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening on the page's context, what it can do, and the canvas. */
#include "fluxion_rhi_webgl.h"

/* ---- The rules ----------------------------------------------------------- */

const char *fx_rhi__webgl_extension_of(fx_rhi_format format) {
    switch (format) {
    case FX_RHI_BC1_RGBA_UNORM: case FX_RHI_BC3_RGBA_UNORM: return "WEBGL_compressed_texture_s3tc";
    case FX_RHI_BC1_RGBA_UNORM_SRGB: case FX_RHI_BC3_RGBA_UNORM_SRGB: return "WEBGL_compressed_texture_s3tc_srgb";
    case FX_RHI_BC4_R_UNORM: case FX_RHI_BC5_RG_UNORM: return "EXT_texture_compression_rgtc";
    case FX_RHI_BC6H_RGB_UFLOAT: case FX_RHI_BC7_RGBA_UNORM: case FX_RHI_BC7_RGBA_UNORM_SRGB: return "EXT_texture_compression_bptc";
    case FX_RHI_ETC2_RGB8_UNORM: case FX_RHI_ETC2_RGB8_UNORM_SRGB: case FX_RHI_ETC2_RGBA8_UNORM: case FX_RHI_ETC2_RGBA8_UNORM_SRGB:
        return "WEBGL_compressed_texture_etc";
    case FX_RHI_ASTC_4X4_UNORM: case FX_RHI_ASTC_4X4_UNORM_SRGB: case FX_RHI_ASTC_6X6_UNORM: case FX_RHI_ASTC_6X6_UNORM_SRGB:
    case FX_RHI_ASTC_8X8_UNORM: case FX_RHI_ASTC_8X8_UNORM_SRGB: return "WEBGL_compressed_texture_astc";
    default: return NULL;
    }
}

/* 32-bit float wants OES_texture_float_linear and EXT_float_blend, which no
 * query reveals; depth is filtered only by a sampler that compares. */
bool fx_rhi__webgl_plain_filter(fx_rhi_format format) {
    return !fx_rhi_format_describe(format)->depth && format != FX_RHI_R32_FLOAT && format != FX_RHI_RG32_FLOAT && format != FX_RHI_RGBA32_FLOAT;
}

fx_rhi_format_support fx_rhi__webgl_support_for(fx_rhi_format format, bool extension_on, bool renders, uint8_t samples) {
    fx_rhi_format_support s = {0};
    if (fx_rhi_format_is_compressed(format)) {
        /* Sampled once its extension is on; never drawn into or resampled, and
         * flat or a cube: there is no compressedTexImage3D. */
        if (!extension_on) return s;
        s.flags = FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE;
        s.sample_counts = 1;
        s.dimensions = 1u << FX_RHI_D2 | 1u << FX_RHI_CUBE;
        return s;
    }
    bool depth = fx_rhi_format_describe(format)->depth, plain = fx_rhi__webgl_plain_filter(format);
    s.flags = FX_RHI_FORMAT_SAMPLED | (plain || depth ? FX_RHI_FORMAT_FILTERABLE : 0);
    /* generateMipmap wants a format both drawn into and filtered. */
    if (renders) s.flags |= FX_RHI_FORMAT_RENDER_TARGET | (plain ? FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS : 0);
    s.sample_counts = renders ? samples : 0;
    /* ES 3.0 has no depth volume. */
    s.dimensions = depth ? 1u << FX_RHI_D2 | 1u << FX_RHI_CUBE | 1u << FX_RHI_D2_ARRAY : 0xF;
    return s;
}

/* ---- Asking the context -------------------------------------------------- */

static uint32_t positive(fx_webgl_enum pname) {
    int32_t v = fx_webgl_get_parameter_int(pname);
    return v > 0 ? (uint32_t)v : 0;
}

static uint8_t sample_counts(uint32_t internal) {
    int32_t values[8] = {0};
    uint32_t count = fx_webgl_get_internalformat_samples(FX_WEBGL_RENDERBUFFER, internal, values, 8);
    uint8_t mask = 1;
    for (uint32_t i = 0; i < count && i < 8; i++) {
        int32_t v = values[i];
        if (v <= 1 || (v & (v - 1))) continue;
        uint32_t bit = 0;
        while ((1 << bit) != v) bit++;
        if (bit < 8) mask |= (uint8_t)(1u << bit);
    }
    return mask;
}

/* The context's own word on "can this be drawn into", which holds whatever
 * the page switched on: a framebuffer around one texel, complete or not. One
 * texture and one framebuffer serve every format. */
static bool renders(fx_rhi_format format, const fx_rhi_gl_format *n, uint32_t texture) {
    uint32_t point = fx_rhi_gl_attachment_point(format);
    fx_webgl_tex_image_2d(FX_WEBGL_TEXTURE_2D, 0, (int32_t)n->internal, 1, 1, 0, n->format, n->kind, NULL, 0);
    fx_webgl_framebuffer_texture_2d(FX_WEBGL_FRAMEBUFFER, point, FX_WEBGL_TEXTURE_2D, texture, 0);
    bool complete = fx_webgl_check_framebuffer_status(FX_WEBGL_FRAMEBUFFER) == FX_WEBGL_FRAMEBUFFER_COMPLETE;
    fx_webgl_framebuffer_texture_2d(FX_WEBGL_FRAMEBUFFER, point, FX_WEBGL_TEXTURE_2D, 0, 0);
    return complete;
}

static void compute_caps(webgl_device *wgl, const fx_webgl_context *ctx) {
    fx_rhi_caps *caps = &wgl->caps;
    /* Anisotropy answers once the page switched its extension on; before, the token is refused. */
    uint32_t taps = positive(WEBGL_MAX_TEXTURE_MAX_ANISOTROPY);
    caps->limits = (fx_rhi_limits){
        .max_texture_2d = ctx->limits.max_texture_size,
        .max_texture_3d = positive(FX_WEBGL_MAX_3D_TEXTURE_SIZE),
        .max_texture_cube = ctx->limits.max_cube_map_texture_size,
        .max_texture_layers = positive(FX_WEBGL_MAX_ARRAY_TEXTURE_LAYERS),
        .max_anisotropy = taps > 1 ? taps : 1,
        .max_color_attachments = 1, /* no drawBuffers */
        .uniform_offset_alignment = ctx->limits.uniform_buffer_offset_alignment ? ctx->limits.uniform_buffer_offset_alignment : 1,
    };
    /* ES 3.0 has no border colour and no sampler bias; the framebuffer is bottom-up. */
    caps->features = FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT;

    uint32_t texture = fx_webgl_create_texture(), fbo = fx_webgl_create_framebuffer();
    fx_webgl_bind_texture(FX_WEBGL_TEXTURE_2D, texture);
    fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, fbo);
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        fx_rhi_format format = (fx_rhi_format)f;
        const fx_rhi_gl_format *n = fx_rhi_gl_format_of(format);
        if (!n) continue;
        const char *extension = fx_rhi__webgl_extension_of(format);
        bool on = extension && fx_webgl_extension(extension);
        bool draws = !extension && texture && fbo && renders(format, n, texture);
        caps->formats[f] = fx_rhi__webgl_support_for(format, on, draws, draws ? sample_counts(n->internal) : 0);
    }
    fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, 0);
    fx_webgl_bind_texture(FX_WEBGL_TEXTURE_2D, 0);
    fx_webgl_delete_framebuffer(fbo);
    fx_webgl_delete_texture(texture);
    /* A probe that failed and a token refused both queued errors that are not the program's. */
    fx_webgl_check_error();
}

/* ---- The device ---------------------------------------------------------- */

static void close_device(void *impl) {
    webgl_device *wgl = impl;
    if (wgl->fbo) fx_webgl_delete_framebuffer(wgl->fbo);
    if (wgl->resolve_fbo) fx_webgl_delete_framebuffer(wgl->resolve_fbo);
    free(wgl);
}

static const char *renderer(void *impl) { return ((webgl_device *)impl)->renderer; }
static void caps_of(void *impl, fx_rhi_caps *out) { *out = ((webgl_device *)impl)->caps; }

/* ---- The canvas ---------------------------------------------------------- */

/* The canvas the page made the context on: a second would be a second context. */
static fx_rhi_result create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    (void)desc;
    webgl_device *wgl = impl;
    if (wgl->surface_claimed) return FX_RHI_UNSUPPORTED;
    wgl->surface_claimed = true;
    *native = &wgl->surface_claimed;
    return FX_RHI_OK;
}

static void destroy_surface(void *impl, void *native) {
    (void)native;
    ((webgl_device *)impl)->surface_claimed = false;
}

/* The page sizes the canvas, and the drawing buffer follows it. */
static fx_rhi_result resize_surface(void *impl, void *native, uint32_t width, uint32_t height) {
    (void)impl, (void)native, (void)width, (void)height;
    return FX_RHI_OK;
}

static void surface_size(void *impl, void *native, uint32_t size[2]) {
    (void)impl, (void)native;
    int32_t w = fx_webgl_canvas_width(), h = fx_webgl_canvas_height();
    size[0] = w > 0 ? (uint32_t)w : 0;
    size[1] = h > 0 ? (uint32_t)h : 0;
}

/* The browser shows the drawing buffer when the frame callback returns, at
 * the display's rate: there is nothing to do. */
static fx_rhi_result present(void *impl, void *native, fx_rhi_present_mode mode) {
    (void)impl, (void)native, (void)mode;
    return FX_RHI_OK;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps_of,
    .create_buffer = fx_rhi__webgl_create_buffer,
    .destroy_buffer = fx_rhi__webgl_destroy_buffer,
    .update_buffer = fx_rhi__webgl_update_buffer,
    .create_texture = fx_rhi__webgl_create_texture,
    .destroy_texture = fx_rhi__webgl_destroy_texture,
    .write_texture = fx_rhi__webgl_write_texture,
    .read_texture = fx_rhi__webgl_read_texture,
    .create_sampler = fx_rhi__webgl_create_sampler,
    .destroy_sampler = fx_rhi__webgl_destroy_sampler,
    .create_shader = fx_rhi__webgl_create_shader,
    .destroy_shader = fx_rhi__webgl_destroy_shader,
    .create_pipeline = fx_rhi__webgl_create_pipeline,
    .destroy_pipeline = fx_rhi__webgl_destroy_pipeline,
    .create_surface = create_surface,
    .destroy_surface = destroy_surface,
    .resize_surface = resize_surface,
    .surface_size = surface_size,
    .present = present,
    .submit = fx_rhi__webgl_submit,
};

fx_rhi_result fx_rhi__webgl_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **out) {
    /* Everything here is WebGL 2's: uniform blocks and samplers are in WebGL 1 in no form. */
    fx_webgl_context ctx = fx_webgl_context_init();
    if (ctx.version < FX_WEBGL_2) return FX_RHI_NO_DEVICE;
    webgl_device *wgl = calloc(1, sizeof *wgl);
    if (!wgl) return FX_RHI_OUT_OF_MEMORY;
    wgl->debug = desc->debug;
    fx_webgl_string(FX_WEBGL_RENDERER, wgl->renderer, sizeof wgl->renderer);
    /* State that never changes under this backend. */
    fx_webgl_pixel_storei(FX_WEBGL_PACK_ALIGNMENT, 1);
    fx_webgl_pixel_storei(FX_WEBGL_UNPACK_ALIGNMENT, 1);
    fx_webgl_enable(FX_WEBGL_SCISSOR_TEST);
    compute_caps(wgl, &ctx);
    *impl = wgl;
    *out = &vtable;
    return FX_RHI_OK;
}
