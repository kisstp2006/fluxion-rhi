/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What the device can do: each format tried on the driver, the rules of
 * fluxion_rhi_gl_rules.c applied to what it said. */
#include "fluxion_rhi_gl.h"

enum { TOKEN_MAX_TEXTURE_LOD_BIAS = 0x84FD };

static float real(gl_device *gl, GLenum pname) {
    GLfloat v[4] = {0};
    gl->api.getFloatv(pname, v);
    return v[0];
}

/* Which sample counts a renderbuffer of the format really gets: a driver may
 * round a count up, and a count met only by rounding is not one a texture and
 * a depth buffer could agree on. */
static uint8_t probe_samples(gl_device *gl, const fx_rhi_gl_format *native) {
    uint8_t mask = 0;
    GLuint renderbuffer = 0;
    gl->api.genRenderbuffers(1, &renderbuffer);
    gl->api.bindRenderbuffer(FX_GL_RENDERBUFFER, renderbuffer);
    for (int bit = 1; bit < 8; bit++) {
        GLsizei count = 1 << bit;
        if (count > gl->max_samples) break;
        gl->api.renderbufferStorageMultisample(FX_GL_RENDERBUFFER, count, native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE);
        if (gl_check(gl)) continue;
        GLint got = 0;
        gl->api.getRenderbufferParameteriv(FX_GL_RENDERBUFFER, FX_GL_RENDERBUFFER_SAMPLES, &got);
        if (got == count) mask |= (uint8_t)(1u << bit);
    }
    gl->api.bindRenderbuffer(FX_GL_RENDERBUFFER, 0);
    gl->api.deleteRenderbuffers(1, &renderbuffer);
    return mask;
}

/* Whether the driver makes the format as a cube, a stack of two layers or a
 * volume of two slices, and takes texels into it. A compressed volume is not
 * asked, being refused as a rule. */
static bool probe_shape(gl_device *gl, fx_rhi_format format, const fx_rhi_gl_format *native, fx_rhi_dimension shape) {
    bool compressed = fx_rhi_format_is_compressed(format);
    if (compressed && shape == FX_RHI_D3) return false;
    gl_check(gl);
    static const uint8_t zeros[GL_PROBE_BYTES * 2];
    const fx_rhi_format_info *block = fx_rhi_format_describe(format);
    GLsizei image_bytes = (GLsizei)fx_rhi_format_image_bytes(format, GL_PROBE_SIZE, GL_PROBE_SIZE), layers = 2;
    GLenum target = fx_rhi_gl_texture_target(shape);
    GLuint texture = 0;
    gl->api.genTextures(1, &texture);
    gl->api.bindTexture(target, texture);
    bool supported = true;
    if (shape == FX_RHI_CUBE) {
        for (uint32_t face = 0; face < 6; face++) {
            if (compressed)
                gl->api.compressedTexImage2D(fx_rhi_gl_cube_face(face), 0, native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, 0, image_bytes, zeros);
            else
                gl->api.texImage2D(fx_rhi_gl_cube_face(face), 0, (GLint)native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, 0, native->format, native->kind, NULL);
        }
        if (compressed)
            gl->api.compressedTexSubImage2D(fx_rhi_gl_cube_face(5), 0, 0, 0, block->block_width, block->block_height, native->internal,
                                            block->block_bytes, zeros);
    } else if (compressed) {
        supported = gl->extra.compressedTexImage3D && gl->extra.compressedTexSubImage3D;
        if (supported) {
            gl->extra.compressedTexImage3D(target, 0, native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, layers, 0, image_bytes * layers, zeros);
            /* Into the last layer: an image that could be made and not written is no use. */
            gl->extra.compressedTexSubImage3D(target, 0, 0, 0, layers - 1, block->block_width, block->block_height, 1, native->internal,
                                              block->block_bytes, zeros);
        }
    } else {
        gl->api.texImage3D(target, 0, (GLint)native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, layers, 0, native->format, native->kind, NULL);
    }
    supported = supported && !gl_check(gl);
    gl->api.bindTexture(target, 0);
    gl->api.deleteTextures(1, &texture);
    return supported;
}

/* A texture of the format, then a framebuffer with it in, then renderbuffers
 * of each sample count. Leaves nothing bound and nothing in the error queue. */
static fx_rhi_gl_probe probe_format(gl_device *gl, fx_rhi_format format, const fx_rhi_gl_format *native) {
    fx_rhi_gl_probe probe = {0};
    bool compressed = fx_rhi_format_is_compressed(format);
    gl_check(gl);
    GLuint texture = 0;
    gl->api.genTextures(1, &texture);
    gl->api.bindTexture(FX_GL_TEXTURE_2D, texture);
    if (compressed) {
        static const uint8_t zeros[GL_PROBE_BYTES];
        gl->api.compressedTexImage2D(FX_GL_TEXTURE_2D, 0, native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, 0,
                                     (GLsizei)fx_rhi_format_image_bytes(format, GL_PROBE_SIZE, GL_PROBE_SIZE), zeros);
    } else {
        gl->api.texImage2D(FX_GL_TEXTURE_2D, 0, (GLint)native->internal, GL_PROBE_SIZE, GL_PROBE_SIZE, 0, native->format, native->kind, NULL);
    }
    probe.accepted = !gl_check(gl);
    if (probe.accepted) probe.dimensions = 1u << FX_RHI_D2;
    if (probe.accepted && !compressed) {
        GLuint framebuffer = 0;
        gl->api.genFramebuffers(1, &framebuffer);
        gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, framebuffer);
        gl->api.framebufferTexture2D(FX_GL_FRAMEBUFFER, fx_rhi_gl_attachment_point(format), FX_GL_TEXTURE_2D, texture, 0);
        GLFN(set_draw_buffers)(gl, fx_rhi_format_describe(format)->depth ? 0 : 1);
        probe.renderable = gl->api.checkFramebufferStatus(FX_GL_FRAMEBUFFER) == FX_GL_FRAMEBUFFER_COMPLETE;
        gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, 0);
        gl->api.deleteFramebuffers(1, &framebuffer);
        gl_check(gl);
    }
    gl->api.bindTexture(FX_GL_TEXTURE_2D, 0);
    gl->api.deleteTextures(1, &texture);
    if (probe.renderable) probe.sample_counts = probe_samples(gl, native);
    if (probe.accepted) {
        static const fx_rhi_dimension shapes[] = {FX_RHI_CUBE, FX_RHI_D3, FX_RHI_D2_ARRAY};
        for (int i = 0; i < 3; i++)
            if (probe_shape(gl, format, native, shapes[i])) probe.dimensions |= (uint8_t)(1u << shapes[i]);
    }
    gl_check(gl);
    return probe;
}

void GLFN(build_caps)(gl_device *gl, const fx_rhi_gl_context *ctx) {
    fx_rhi_caps *caps = &gl->caps;
    memset(caps, 0, sizeof *caps);
    gl->max_renderbuffer = gl_positive(gl, FX_GL_MAX_RENDERBUFFER_SIZE);
    gl->max_samples = gl_integer(gl, FX_GL_MAX_SAMPLES);
    gl->max_anisotropy = 1;
    caps->features = fx_rhi_gl_features(ctx, gl->extra.samplerParameterfv != NULL);
    if (fx_rhi_gl_has_anisotropy(ctx)) {
        float most = real(gl, FX_GL_MAX_TEXTURE_MAX_ANISOTROPY);
        gl->max_anisotropy = most > 1 ? most : 1;
    }
    if (caps->features & FX_RHI_FEATURE_SAMPLER_LOD_BIAS) {
        float most = real(gl, TOKEN_MAX_TEXTURE_LOD_BIAS);
        gl->max_lod_bias = most > 0 ? most : 0;
    }

    fx_rhi_limits *l = &caps->limits;
    l->max_texture_2d = gl_positive(gl, FX_GL_MAX_TEXTURE_SIZE);
    l->max_texture_3d = gl_positive(gl, FX_GL_MAX_3D_TEXTURE_SIZE);
    l->max_texture_cube = gl_positive(gl, FX_GL_MAX_CUBE_MAP_TEXTURE_SIZE);
    l->max_texture_layers = gl_positive(gl, FX_GL_MAX_ARRAY_TEXTURE_LAYERS);
    l->max_anisotropy = (uint32_t)gl->max_anisotropy;
    /* A pass writes as many colours as the framebuffer has places for and the
     * fragment stage has outputs: the smaller is what can be drawn. */
    uint32_t colors = gl_positive(gl, FX_GL_MAX_COLOR_ATTACHMENTS), buffers = gl_positive(gl, FX_GL_MAX_DRAW_BUFFERS);
    if (buffers < colors) colors = buffers;
    l->max_color_attachments = colors < FX_RHI_MAX_COLOR_ATTACHMENTS ? colors : FX_RHI_MAX_COLOR_ATTACHMENTS;
    uint32_t alignment = gl_positive(gl, FX_GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT);
    l->uniform_offset_alignment = alignment ? alignment : 1;

    for (int f = FX_RHI_FORMAT_NONE + 1; f < FX_RHI_FORMAT_COUNT; f++) {
        const fx_rhi_gl_format *native = fx_rhi_gl_format_of((fx_rhi_format)f);
        fx_rhi_gl_probe probe = {0};
        if (native && fx_rhi_gl_format_possible((fx_rhi_format)f, ctx)) probe = probe_format(gl, (fx_rhi_format)f, native);
        caps->formats[f] = fx_rhi_gl_format_support((fx_rhi_format)f, ctx, &probe);
    }
}
