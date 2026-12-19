/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include "fluxion_rhi_gl_rules.h"

/* Core from a version (major * 10 + minor; 0 always, -1 never), or any one of
 * some extensions (NULL-terminated, or NULL). */
typedef struct need { int16_t since; const char *const *extensions; } need;
/* The desktop's need and ES's. */
typedef struct api_need { need gl, es; } api_need;

#define ALWAYS {0, NULL}
#define NEVER {-1, NULL}
#define BY(list) {-1, list}
#define SINCE_OR(v, list) {v, list}
#define BOTH_ALWAYS {ALWAYS, ALWAYS}

static const char *const s3tc_ext[] = {"EXT_texture_compression_s3tc", NULL};
static const char *const dxt1_ext[] = {"EXT_texture_compression_s3tc", "EXT_texture_compression_dxt1", NULL};
static const char *const s3tc_srgb_ext[] = {"EXT_texture_sRGB", "EXT_texture_compression_s3tc_srgb", NULL};
static const char *const rgtc_ext[] = {"EXT_texture_compression_rgtc", "ARB_texture_compression_rgtc", NULL};
static const char *const bptc_ext[] = {"ARB_texture_compression_bptc", "EXT_texture_compression_bptc", NULL};
static const char *const etc2_ext[] = {"ARB_ES3_compatibility", NULL};
static const char *const astc_ext[] = {"KHR_texture_compression_astc_ldr", NULL};
static const char *const float_linear_ext[] = {"OES_texture_float_linear", NULL};
static const char *const float_blend_ext[] = {"EXT_float_blend", NULL};
static const char *const border_ext[] = {"EXT_texture_border_clamp", "OES_texture_border_clamp", "NV_texture_border_clamp", NULL};
static const char *const anisotropy_gl_ext[] = {"ARB_texture_filter_anisotropic", "EXT_texture_filter_anisotropic", NULL};
static const char *const anisotropy_es_ext[] = {"EXT_texture_filter_anisotropic", NULL};

static const api_need S3TC = {BY(s3tc_ext), BY(s3tc_ext)};
static const api_need DXT1 = {BY(dxt1_ext), BY(dxt1_ext)};
static const api_need S3TC_SRGB = {BY(s3tc_srgb_ext), BY(s3tc_srgb_ext)};
static const api_need RGTC = {{30, NULL}, BY(rgtc_ext)};
static const api_need BPTC = {SINCE_OR(42, bptc_ext), BY(bptc_ext)};
static const api_need ETC2 = {SINCE_OR(43, etc2_ext), ALWAYS};
static const api_need ASTC = {BY(astc_ext), SINCE_OR(32, astc_ext)};
/* A 32-bit float is filtered and blended everywhere on the desktop, with an extension on ES. */
static const api_need FLOAT_FILTER = {ALWAYS, BY(float_linear_ext)};
static const api_need FLOAT_BLEND = {ALWAYS, BY(float_blend_ext)};

static const api_need SAMPLER_BORDER = {ALWAYS, SINCE_OR(32, border_ext)};
/* A sampler's bias is a desktop thing: ES 3.2 has it only in the shader. */
static const api_need SAMPLER_LOD_BIAS = {ALWAYS, NEVER};
static const api_need ANISOTROPY = {SINCE_OR(46, anisotropy_gl_ext), BY(anisotropy_es_ext)};

/* What a format needs to be made, filtered and blended into; NULL is always. */
typedef struct format_needs { const api_need *make, *filter, *blend; } format_needs;

static const format_needs needs[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_R32_FLOAT] = {.filter = &FLOAT_FILTER, .blend = &FLOAT_BLEND},
    [FX_RHI_RG32_FLOAT] = {.filter = &FLOAT_FILTER, .blend = &FLOAT_BLEND},
    [FX_RHI_RGBA32_FLOAT] = {.filter = &FLOAT_FILTER, .blend = &FLOAT_BLEND},
    [FX_RHI_BC1_RGBA_UNORM] = {.make = &DXT1},
    [FX_RHI_BC1_RGBA_UNORM_SRGB] = {.make = &S3TC_SRGB},
    [FX_RHI_BC3_RGBA_UNORM] = {.make = &S3TC},
    [FX_RHI_BC3_RGBA_UNORM_SRGB] = {.make = &S3TC_SRGB},
    [FX_RHI_BC4_R_UNORM] = {.make = &RGTC},
    [FX_RHI_BC5_RG_UNORM] = {.make = &RGTC},
    [FX_RHI_BC6H_RGB_UFLOAT] = {.make = &BPTC},
    [FX_RHI_BC7_RGBA_UNORM] = {.make = &BPTC},
    [FX_RHI_BC7_RGBA_UNORM_SRGB] = {.make = &BPTC},
    [FX_RHI_ETC2_RGB8_UNORM] = {.make = &ETC2},
    [FX_RHI_ETC2_RGB8_UNORM_SRGB] = {.make = &ETC2},
    [FX_RHI_ETC2_RGBA8_UNORM] = {.make = &ETC2},
    [FX_RHI_ETC2_RGBA8_UNORM_SRGB] = {.make = &ETC2},
    [FX_RHI_ASTC_4X4_UNORM] = {.make = &ASTC},
    [FX_RHI_ASTC_4X4_UNORM_SRGB] = {.make = &ASTC},
    [FX_RHI_ASTC_6X6_UNORM] = {.make = &ASTC},
    [FX_RHI_ASTC_6X6_UNORM_SRGB] = {.make = &ASTC},
    [FX_RHI_ASTC_8X8_UNORM] = {.make = &ASTC},
    [FX_RHI_ASTC_8X8_UNORM_SRGB] = {.make = &ASTC},
};

bool fx_rhi_gl_context_of(fx_rhi_gl_context *ctx, const char *version, const char *const *extensions, size_t count) {
    fx_gl_version v;
    if (!version || !fx_gl_version_parse(version, strlen(version), &v)) return false;
    ctx->kind = (fx_gl_api_kind)v.api;
    ctx->major = v.major;
    ctx->minor = v.minor;
    ctx->extensions = extensions;
    ctx->extension_count = count;
    return true;
}

bool fx_rhi_gl_has_extension(const fx_rhi_gl_context *ctx, const char *name) {
    size_t length = strlen(name);
    for (size_t i = 0; i < ctx->extension_count; i++) {
        const char *token = ctx->extensions[i];
        if (token && fx_gl_extension_matches(token, strlen(token), name, length)) return true;
    }
    return false;
}

static bool satisfies(const fx_rhi_gl_context *ctx, const api_need *both) {
    if (!both) return true;
    const need *n = ctx->kind == FX_GL_ES ? &both->es : &both->gl;
    if (n->since >= 0 && ctx->major * 10 + ctx->minor >= n->since) return true;
    for (const char *const *e = n->extensions; e && *e; e++)
        if (fx_rhi_gl_has_extension(ctx, *e)) return true;
    return false;
}

bool fx_rhi_gl_format_possible(fx_rhi_format format, const fx_rhi_gl_context *ctx) {
    return format > FX_RHI_FORMAT_NONE && format < FX_RHI_FORMAT_COUNT && satisfies(ctx, needs[format].make);
}

fx_rhi_format_support fx_rhi_gl_format_support(fx_rhi_format format, const fx_rhi_gl_context *ctx, const fx_rhi_gl_probe *probe) {
    fx_rhi_format_support s = {0};
    if (!fx_rhi_gl_format_possible(format, ctx) || !probe->accepted) return s;
    const fx_rhi_format_info *info = fx_rhi_format_describe(format);
    s.flags = FX_RHI_FORMAT_SAMPLED | (satisfies(ctx, needs[format].filter) ? FX_RHI_FORMAT_FILTERABLE : 0);
    s.sample_counts = 1;
    s.dimensions = probe->dimensions;
    if (fx_rhi_format_is_compressed(format)) {
        /* A compressed volume is nobody's: ES 3.0 refuses ETC2 in one, and for
         * the others it is an extension of an extension. Said here, so it is
         * the same on every driver. */
        s.dimensions &= (uint8_t)~(1u << FX_RHI_D3);
        return s;
    }
    if (!probe->renderable) return s;
    s.flags |= FX_RHI_FORMAT_RENDER_TARGET;
    s.sample_counts |= probe->sample_counts;
    if (info->depth) return s;
    if (satisfies(ctx, needs[format].blend)) s.flags |= FX_RHI_FORMAT_BLENDABLE;
    /* ES makes levels of a format it can both draw into and filter, and the
     * desktop of every such format here. */
    if (s.flags & FX_RHI_FORMAT_FILTERABLE) s.flags |= FX_RHI_FORMAT_GENERATE_MIPS;
    return s;
}

uint32_t fx_rhi_gl_features(const fx_rhi_gl_context *ctx, bool has_sampler_vector) {
    /* Both APIs size a compressed image by its own width and height, and the
     * framebuffer is bottom-up in both. */
    uint32_t f = FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS | FX_RHI_FEATURE_RENDER_TARGET_ORIGIN_BOTTOM_LEFT;
    if (has_sampler_vector && satisfies(ctx, &SAMPLER_BORDER)) f |= FX_RHI_FEATURE_SAMPLER_BORDER;
    if (satisfies(ctx, &SAMPLER_LOD_BIAS)) f |= FX_RHI_FEATURE_SAMPLER_LOD_BIAS;
    return f;
}

bool fx_rhi_gl_has_anisotropy(const fx_rhi_gl_context *ctx) { return satisfies(ctx, &ANISOTROPY); }
