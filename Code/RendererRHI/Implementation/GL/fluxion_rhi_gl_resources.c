/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers, textures (their uploads, framebuffers and readback) and samplers. */
#include "fluxion_rhi_gl.h"

enum { TOKEN_TEXTURE_LOD_BIAS = 0x8501 };

/* ---- Buffers ------------------------------------------------------------- */

fx_rhi_result GLFN(create_buffer)(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    gl_device *gl = impl;
    gl_buffer *b = malloc(sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    static const GLenum targets[] = {FX_GL_ARRAY_BUFFER, FX_GL_ELEMENT_ARRAY_BUFFER, FX_GL_UNIFORM_BUFFER};
    b->target = targets[desc->kind];
    /* A uniform buffer is rounded up to sixteen, as std140 and Direct3D want. */
    b->size = desc->kind == FX_RHI_UNIFORM_BUFFER ? (desc->size + 15) & ~(size_t)15 : desc->size;
    gl->api.genBuffers(1, &b->name);
    gl->api.bindBuffer(b->target, b->name);
    /* The vertex array bound holds this one as its element buffer now. */
    if (b->target == FX_GL_ELEMENT_ARRAY_BUFFER) GLFN(forget_pointers)(gl);
    GLenum usage = desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER ? FX_GL_DYNAMIC_DRAW : FX_GL_STATIC_DRAW;
    bool whole = desc->data && desc->data_size == b->size;
    gl->api.bufferData(b->target, (GLsizeiptr)b->size, whole ? desc->data : NULL, usage);
    if (desc->data && !whole) gl->api.bufferSubData(b->target, 0, (GLsizeiptr)desc->data_size, desc->data);
    *native = b;
    return FX_RHI_OK;
}

void GLFN(destroy_buffer)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_buffer *b = native;
    gl->api.deleteBuffers(1, &b->name);
    /* Let go of by the vertex array bound, its name maybe the next buffer's. */
    GLFN(forget_pointers)(gl);
    free(b);
}

fx_rhi_result GLFN(update_buffer)(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    gl_device *gl = impl;
    gl_buffer *b = native;
    gl->api.bindBuffer(b->target, b->name);
    gl->api.bufferSubData(b->target, (GLintptr)offset, (GLsizeiptr)size, bytes);
    /* A vertex array keeps the element buffer it last saw: this bind is not it. */
    if (b->target == FX_GL_ELEMENT_ARRAY_BUFFER) gl->has_index = false, gl->pointed_index = 0;
    gl->bindings_dirty = true;
    return FX_RHI_OK;
}

/* ---- Textures ------------------------------------------------------------ */

static uint32_t slices_at(const gl_texture *t, uint32_t mip) {
    return t->dimension == FX_RHI_D3 ? fx_rhi_mip_extent(t->depth_or_layers, mip) : t->depth_or_layers;
}

/* Every level of every face, layer and slice given its size: 3.3 has no
 * glTexStorage. A compressed level is given zeros, which every driver takes. */
static fx_rhi_result allocate_levels(gl_device *gl, gl_texture *t) {
    bool compressed = fx_rhi_format_is_compressed(t->format);
    uint8_t *zeros = NULL;
    if (compressed && !(zeros = calloc(fx_rhi_format_image_bytes(t->format, t->width, t->height) * slices_at(t, 0), 1)))
        return FX_RHI_OUT_OF_MEMORY;
    gl->api.bindTexture(t->target, t->name);
    fx_rhi_result result = FX_RHI_OK;
    for (uint32_t mip = 0; mip < t->mip_levels && result == FX_RHI_OK; mip++) {
        GLsizei w = (GLsizei)fx_rhi_mip_extent(t->width, mip), h = (GLsizei)fx_rhi_mip_extent(t->height, mip);
        GLsizei depth = (GLsizei)slices_at(t, mip), bytes = (GLsizei)fx_rhi_format_image_bytes(t->format, (uint32_t)w, (uint32_t)h);
        const fx_rhi_gl_format *n = t->native;
        if (t->dimension == FX_RHI_D2 || t->dimension == FX_RHI_CUBE) {
            for (uint32_t face = 0; face < (t->dimension == FX_RHI_CUBE ? 6u : 1u); face++) {
                GLenum target = t->dimension == FX_RHI_CUBE ? fx_rhi_gl_cube_face(face) : t->target;
                if (compressed) gl->api.compressedTexImage2D(target, (GLint)mip, n->internal, w, h, 0, bytes, zeros);
                else gl->api.texImage2D(target, (GLint)mip, (GLint)n->internal, w, h, 0, n->format, n->kind, NULL);
            }
        } else if (compressed) {
            if (!gl->extra.compressedTexImage3D) result = FX_RHI_UNSUPPORTED;
            else gl->extra.compressedTexImage3D(t->target, (GLint)mip, n->internal, w, h, depth, 0, bytes * depth, zeros);
        } else {
            gl->api.texImage3D(t->target, (GLint)mip, (GLint)n->internal, w, h, depth, 0, n->format, n->kind, NULL);
        }
    }
    free(zeros);
    return result;
}

/* count slices of the box from z on in one command: a face of a cube is a 2D
 * image of its own, everything else is one call. */
static fx_rhi_result upload_slices(gl_device *gl, gl_texture *t, const fx_rhi_texture_region *r, uint32_t z, uint32_t count,
                                   const uint8_t *bytes, size_t slice_bytes) {
    const fx_rhi_gl_format *n = t->native;
    GLint level = (GLint)r->mip, x = (GLint)r->x, y = (GLint)r->y;
    GLsizei w = (GLsizei)r->width, h = (GLsizei)r->height, size = (GLsizei)(slice_bytes * count);
    bool compressed = fx_rhi_format_is_compressed(t->format);
    if (t->dimension == FX_RHI_D2 || t->dimension == FX_RHI_CUBE) {
        GLenum target = t->dimension == FX_RHI_CUBE ? fx_rhi_gl_cube_face(z) : t->target;
        if (compressed) gl->api.compressedTexSubImage2D(target, level, x, y, w, h, n->internal, size, bytes);
        else gl->api.texSubImage2D(target, level, x, y, w, h, n->format, n->kind, bytes);
    } else if (compressed) {
        if (!gl->extra.compressedTexSubImage3D) return FX_RHI_UNSUPPORTED;
        gl->extra.compressedTexSubImage3D(t->target, level, x, y, (GLint)z, w, h, (GLsizei)count, n->internal, size, bytes);
    } else {
        gl->api.texSubImage3D(t->target, level, x, y, (GLint)z, w, h, (GLsizei)count, n->format, n->kind, bytes);
    }
    return FX_RHI_OK;
}

/* A box of texels into a level: the one path for creating with data and for
 * writing. Bytes GL cannot read as they lie - a pitch not whole texels, rows
 * of blocks, red and blue to swap - are gathered into a tight copy. Faces of
 * a cube, and slices whose pitch is not tight, go a call at a time. */
static fx_rhi_result upload_region(gl_device *gl, gl_texture *t, const fx_rhi_texture_region *r, const uint8_t *bytes,
                                   size_t row_pitch, size_t slice_pitch) {
    bool compressed = fx_rhi_format_is_compressed(t->format);
    size_t texel = compressed ? 1 : fx_rhi_format_describe(t->format)->block_bytes;
    size_t rows = fx_rhi_format_row_count(t->format, r->height), row_bytes = fx_rhi_format_row_bytes(t->format, r->width);
    uint8_t *staged = NULL;
    bool ragged = row_pitch != row_bytes && (compressed || row_pitch % texel != 0);
    if (ragged || t->native->swap_rb) {
        if (!(staged = malloc(row_bytes * rows * r->depth))) return FX_RHI_OUT_OF_MEMORY;
        fx_rhi_gl_gather(staged, bytes, row_bytes, rows, r->depth, row_pitch, slice_pitch, t->native->swap_rb);
        bytes = staged, row_pitch = row_bytes, slice_pitch = row_bytes * rows;
    }
    gl->api.bindTexture(t->target, t->name);
    gl->api.pixelStorei(FX_GL_UNPACK_ROW_LENGTH, compressed || row_pitch == row_bytes ? 0 : (GLint)(row_pitch / texel));
    fx_rhi_result result = FX_RHI_OK;
    if (r->depth == 1 || (t->dimension != FX_RHI_CUBE && slice_pitch == row_pitch * rows)) {
        result = upload_slices(gl, t, r, r->z, r->depth, bytes, row_bytes * rows);
    } else {
        for (uint32_t i = 0; i < r->depth && result == FX_RHI_OK; i++)
            result = upload_slices(gl, t, r, r->z + i, 1, bytes + i * slice_pitch, row_bytes * rows);
    }
    gl->api.pixelStorei(FX_GL_UNPACK_ROW_LENGTH, 0);
    free(staged);
    return result;
}

static void delete_texture_name(gl_device *gl, gl_texture *t) {
    if (t->samples > 1) gl->api.deleteRenderbuffers(1, &t->name);
    else gl->api.deleteTextures(1, &t->name);
}

fx_rhi_result GLFN(create_texture)(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    gl_device *gl = impl;
    const fx_rhi_gl_format *n = fx_rhi_gl_format_of(desc->format);
    /* The core checked this against caps; here for a caller opening the backend by hand. */
    if (!n || !(gl->caps.formats[desc->format].dimensions >> desc->dimension & 1)) return FX_RHI_UNSUPPORTED;
    if (desc->samples > 1 && (desc->width > gl->max_renderbuffer || desc->height > gl->max_renderbuffer)) return FX_RHI_UNSUPPORTED;
    gl_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (gl_texture){
        .serial = ++gl->next_serial,
        .target = desc->samples > 1 ? FX_GL_RENDERBUFFER : fx_rhi_gl_texture_target(desc->dimension),
        .dimension = desc->dimension,
        .width = desc->width,
        .height = desc->height,
        .depth_or_layers = desc->dimension == FX_RHI_D2 ? 1 : desc->depth_or_layers,
        .mip_levels = desc->mip_levels,
        .samples = desc->samples,
        .format = desc->format,
        .native = n,
    };
    if (!fx_rhi_gl_images_init(&t->images, t->dimension, t->depth_or_layers, t->mip_levels)) {
        free(t);
        return FX_RHI_OUT_OF_MEMORY;
    }
    gl_check(gl); /* somebody else's mistake is not blamed on this */
    fx_rhi_result result = FX_RHI_OK;
    if (t->samples > 1) {
        gl->api.genRenderbuffers(1, &t->name);
        gl->api.bindRenderbuffer(FX_GL_RENDERBUFFER, t->name);
        gl->api.renderbufferStorageMultisample(FX_GL_RENDERBUFFER, (GLsizei)t->samples, n->internal, (GLsizei)t->width, (GLsizei)t->height);
        gl->api.bindRenderbuffer(FX_GL_RENDERBUFFER, 0);
    } else {
        gl->api.genTextures(1, &t->name);
        result = allocate_levels(gl, t);
        /* The levels it has and no more, so it is complete whatever a sampler
         * asks; one plain filter, the default wanting a whole chain. */
        gl->api.texParameteri(t->target, FX_GL_TEXTURE_MAX_LEVEL, (GLint)t->mip_levels - 1);
        gl->api.texParameteri(t->target, FX_GL_TEXTURE_MIN_FILTER, FX_GL_LINEAR);
        gl->api.texParameteri(t->target, FX_GL_TEXTURE_MAG_FILTER, FX_GL_LINEAR);
    }
    GLenum code = gl_refused(gl);
    if (result == FX_RHI_OK && code) result = gl_failure(code);
    if (result == FX_RHI_OK && desc->data) {
        fx_rhi_texture_region whole = {0, 0, 0, 0, t->width, t->height, slices_at(t, 0)};
        result = upload_region(gl, t, &whole, desc->data, desc->row_pitch, desc->row_pitch * fx_rhi_format_row_count(t->format, t->height));
    }
    if (result != FX_RHI_OK) {
        delete_texture_name(gl, t);
        fx_rhi_gl_images_free(&t->images);
        free(t);
        return result;
    }
    *native = t;
    return FX_RHI_OK;
}

void GLFN(destroy_texture)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_texture *t = native;
    for (int i = 0; i < GL_FRAMEBUFFER_CACHE; i++) {
        gl_framebuffer *f = &gl->framebuffers[i];
        if (!f->name) continue;
        bool touches = f->depth.serial == t->serial;
        for (int c = 0; c < FX_RHI_MAX_COLOR_ATTACHMENTS; c++) touches |= f->colors[c].serial == t->serial;
        if (touches) GLFN(forget_framebuffer)(gl, f);
    }
    delete_texture_name(gl, t);
    fx_rhi_gl_images_free(&t->images);
    free(t);
}

fx_rhi_result GLFN(write_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                  const void *bytes, size_t row_pitch, size_t slice_pitch) {
    (void)entry;
    gl_texture *t = native;
    fx_rhi_result result = upload_region(impl, t, region, bytes, row_pitch, slice_pitch);
    if (result == FX_RHI_OK) fx_rhi_gl_mark_written(&t->images, region);
    return result;
}

/* ---- Framebuffers -------------------------------------------------------- */

void GLFN(forget_framebuffer)(gl_device *gl, gl_framebuffer *entry) {
    if (entry->name) gl->api.deleteFramebuffers(1, &entry->name);
    memset(entry, 0, sizeof *entry);
}

/* The first count colour attachments drawn into, or none for depth alone:
 * part of the framebuffer's state, said once when it is made. */
void GLFN(set_draw_buffers)(gl_device *gl, uint32_t count) {
    GLenum buffers[FX_RHI_MAX_COLOR_ATTACHMENTS] = {FX_GL_NONE};
    for (uint32_t i = 0; i < count; i++) buffers[i] = FX_GL_COLOR_ATTACHMENT0 + i;
    gl->api.drawBuffers(count ? (GLsizei)count : 1, buffers);
    gl->api.readBuffer(count ? FX_GL_COLOR_ATTACHMENT0 : FX_GL_NONE);
}

static void attach_image(gl_device *gl, GLenum point, const gl_attachment *a) {
    const gl_texture *t = a->texture;
    if (t->samples > 1) gl->api.framebufferRenderbuffer(FX_GL_FRAMEBUFFER, point, FX_GL_RENDERBUFFER, t->name);
    else if (t->dimension == FX_RHI_D2) gl->api.framebufferTexture2D(FX_GL_FRAMEBUFFER, point, FX_GL_TEXTURE_2D, t->name, (GLint)a->mip);
    /* A cube's faces are 2D images to a framebuffer until 4.5. */
    else if (t->dimension == FX_RHI_CUBE)
        gl->api.framebufferTexture2D(FX_GL_FRAMEBUFFER, point, fx_rhi_gl_cube_face(a->layer), t->name, (GLint)a->mip);
    else gl->api.framebufferTextureLayer(FX_GL_FRAMEBUFFER, point, t->name, (GLint)a->mip, (GLint)a->layer);
}

static gl_attach_id id_of(const gl_attachment *a) { return (gl_attach_id){a->texture->serial, a->mip, a->layer}; }
static bool same_id(gl_attach_id a, gl_attach_id b) { return a.serial == b.serial && a.mip == b.mip && a.layer == b.layer; }

/* The framebuffer with exactly these images attached, made the first time and
 * kept, the one used longest ago making room. Left bound. */
fx_rhi_result GLFN(framebuffer_for)(gl_device *gl, const gl_attachment *colors, uint32_t count, const gl_attachment *depth, GLuint *out) {
    gl_framebuffer key = {0};
    for (uint32_t i = 0; i < count; i++) key.colors[i] = id_of(&colors[i]);
    if (depth) key.depth = id_of(depth);
    gl->clock++;
    gl_framebuffer *victim = &gl->framebuffers[0];
    for (int i = 0; i < GL_FRAMEBUFFER_CACHE; i++) {
        gl_framebuffer *e = &gl->framebuffers[i];
        if (e->name) {
            bool same = same_id(e->depth, key.depth);
            for (int c = 0; same && c < FX_RHI_MAX_COLOR_ATTACHMENTS; c++) same = same_id(e->colors[c], key.colors[c]);
            if (same) {
                e->used = gl->clock;
                gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, e->name);
                *out = e->name;
                return FX_RHI_OK;
            }
        }
        if ((e->name ? e->used : 0) < (victim->name ? victim->used : 0)) victim = e;
    }
    GLFN(forget_framebuffer)(gl, victim);
    GLuint name = 0;
    gl->api.genFramebuffers(1, &name);
    gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, name);
    for (uint32_t i = 0; i < count; i++) attach_image(gl, FX_GL_COLOR_ATTACHMENT0 + i, &colors[i]);
    if (depth) attach_image(gl, fx_rhi_gl_attachment_point(depth->texture->format), depth);
    GLFN(set_draw_buffers)(gl, count);
    if (gl->api.checkFramebufferStatus(FX_GL_FRAMEBUFFER) != FX_GL_FRAMEBUFFER_COMPLETE) {
        gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, 0);
        gl->api.deleteFramebuffers(1, &name);
        return FX_RHI_FAILED;
    }
    key.name = name;
    key.used = gl->clock;
    *victim = key;
    *out = name;
    return FX_RHI_OK;
}

/* ---- Readback ------------------------------------------------------------ */

fx_rhi_result GLFN(read_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)entry;
    gl_device *gl = impl;
    gl_texture *t = native;
    const fx_rhi_format_info *info = fx_rhi_format_describe(t->format);
    uint32_t width = fx_rhi_mip_extent(t->width, sub.mip), height = fx_rhi_mip_extent(t->height, sub.mip);
    size_t texels = (size_t)width * height;
    uint8_t *pixels = out;
    gl_attachment image = {t, sub.mip, sub.layer};
    GLuint framebuffer;
    fx_rhi_result result = GLFN(framebuffer_for)(gl, &image, 1, NULL, &framebuffer);
    if (result != FX_RHI_OK) return result;
    if (info->is_float) {
        /* A float attachment is read as floats: ES will not give one as bytes. */
        float *values = malloc(texels * 4 * sizeof *values);
        if (!values) result = FX_RHI_OUT_OF_MEMORY;
        else {
            gl->api.readPixels(0, 0, (GLsizei)width, (GLsizei)height, FX_GL_RGBA, FX_GL_FLOAT, values);
            for (size_t i = 0; i < texels * 4; i++) pixels[i] = fx_rhi_gl_unorm(values[i]);
            free(values);
        }
    } else {
        gl->api.readPixels(0, 0, (GLsizei)width, (GLsizei)height, FX_GL_RGBA, FX_GL_UNSIGNED_BYTE, pixels);
    }
    gl->api.bindFramebuffer(FX_GL_FRAMEBUFFER, 0);
    if (result != FX_RHI_OK) return result;
    /* One channel is a grey, as on Direct3D. */
    if (info->channels == 1) fx_rhi_gl_grey_from_red(pixels, texels);
    /* What a pass drew came back bottom row first; what was written, as given. */
    if (fx_rhi_gl_is_drawn(&t->images, sub.mip, sub.layer)) fx_rhi_gl_flip_rows(pixels, height, (size_t)width * 4);
    return FX_RHI_OK;
}

/* ---- Samplers ------------------------------------------------------------ */

fx_rhi_result GLFN(create_sampler)(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    gl_device *gl = impl;
    gl_sampler *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    GLuint name = 0;
    gl->api.genSamplers(1, &name);
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_MIN_FILTER, (GLint)fx_rhi_gl_min_filter(desc->min_filter, desc->mip_filter));
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_MAG_FILTER, (GLint)fx_rhi_gl_mag_filter(desc->mag_filter));
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_WRAP_S, (GLint)fx_rhi_gl_wrap(desc->wrap_u));
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_WRAP_T, (GLint)fx_rhi_gl_wrap(desc->wrap_v));
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_WRAP_R, (GLint)fx_rhi_gl_wrap(desc->wrap_w));
    gl->api.samplerParameterf(name, FX_GL_TEXTURE_MIN_LOD, desc->lod_min);
    gl->api.samplerParameterf(name, FX_GL_TEXTURE_MAX_LOD, desc->lod_max);
    /* Said either way, so a depth texture read with a plain sampler never compares. */
    bool compares = desc->compare != FX_RHI_COMPARE_DEFAULT;
    gl->api.samplerParameteri(name, FX_GL_TEXTURE_COMPARE_MODE, compares ? FX_GL_COMPARE_REF_TO_TEXTURE : FX_GL_NONE);
    if (compares) gl->api.samplerParameteri(name, FX_GL_TEXTURE_COMPARE_FUNC, (GLint)fx_rhi_gl_compare(desc->compare));
    /* What the driver has no state for is left unset, not sent to be an error. */
    if (desc->max_anisotropy > 1 && gl->max_anisotropy > 1) {
        float most = (float)desc->max_anisotropy;
        gl->api.samplerParameterf(name, FX_GL_TEXTURE_MAX_ANISOTROPY, most < gl->max_anisotropy ? most : gl->max_anisotropy);
    }
    if (desc->lod_bias != 0 && gl->caps.features & FX_RHI_FEATURE_SAMPLER_LOD_BIAS) {
        float bias = desc->lod_bias;
        bias = bias < -gl->max_lod_bias ? -gl->max_lod_bias : bias > gl->max_lod_bias ? gl->max_lod_bias : bias;
        gl->api.samplerParameterf(name, TOKEN_TEXTURE_LOD_BIAS, bias);
    }
    bool border = desc->wrap_u == FX_RHI_BORDER || desc->wrap_v == FX_RHI_BORDER || desc->wrap_w == FX_RHI_BORDER;
    if (border && gl->extra.samplerParameterfv)
        gl->extra.samplerParameterfv(name, FX_GL_TEXTURE_BORDER_COLOR, fx_rhi_gl_border_color(desc->border));
    s->name = name;
    *native = s;
    return FX_RHI_OK;
}

void GLFN(destroy_sampler)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_sampler *s = native;
    gl->api.deleteSamplers(1, &s->name);
    free(s);
}
