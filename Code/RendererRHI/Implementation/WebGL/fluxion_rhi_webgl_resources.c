/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers, textures (their uploads, the shared framebuffer and readback) and samplers. */
#include "fluxion_rhi_webgl.h"

/* ---- Buffers ------------------------------------------------------------- */

void fx_rhi__webgl_forget_pointers(webgl_device *wgl) {
    for (int i = 0; i < WEBGL_MAX_VERTEX_SLOTS; i++) wgl->pointed[i].known = false;
    wgl->pointed_index = 0;
    wgl->bindings_dirty = true;
}

/* An element buffer bound while a vertex array is becomes that array's, so
 * none is bound for one to be made or written. */
static void unbind_vertex_array(webgl_device *wgl) {
    fx_webgl_bind_vertex_array(0);
    wgl->said.known |= FX_RHI_SAID_VAO, wgl->said.vao = 0;
    fx_rhi__webgl_forget_pointers(wgl);
}

fx_rhi_result fx_rhi__webgl_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    webgl_device *wgl = impl;
    webgl_buffer *b = malloc(sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    static const uint32_t targets[] = {FX_WEBGL_ARRAY_BUFFER, FX_WEBGL_ELEMENT_ARRAY_BUFFER, FX_WEBGL_UNIFORM_BUFFER};
    b->target = targets[desc->kind];
    /* A uniform buffer is rounded up to sixteen, as std140 and Direct3D want. */
    b->size = desc->kind == FX_RHI_UNIFORM_BUFFER ? (desc->size + 15) & ~(size_t)15 : desc->size;
    if (!(b->name = fx_webgl_create_buffer())) {
        free(b);
        return FX_RHI_OUT_OF_MEMORY;
    }
    if (b->target == FX_WEBGL_ELEMENT_ARRAY_BUFFER) unbind_vertex_array(wgl);
    fx_webgl_bind_buffer(b->target, b->name);
    uint32_t usage = desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER ? FX_WEBGL_DYNAMIC_DRAW : FX_WEBGL_STATIC_DRAW;
    if (desc->data && desc->data_size == b->size) {
        fx_webgl_buffer_data(b->target, desc->data, (uint32_t)b->size, usage);
    } else {
        fx_webgl_buffer_data_size(b->target, (uint32_t)b->size, usage);
        if (desc->data) fx_webgl_buffer_sub_data(b->target, 0, desc->data, (uint32_t)desc->data_size);
    }
    *native = b;
    return FX_RHI_OK;
}

void fx_rhi__webgl_destroy_buffer(void *impl, void *native) {
    webgl_buffer *b = native;
    fx_webgl_delete_buffer(b->name);
    /* What pointed into it points nowhere, and its name may be the next buffer's. */
    fx_rhi__webgl_forget_pointers(impl);
    free(b);
}

fx_rhi_result fx_rhi__webgl_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    webgl_device *wgl = impl;
    webgl_buffer *b = native;
    if (b->target == FX_WEBGL_ELEMENT_ARRAY_BUFFER) unbind_vertex_array(wgl);
    fx_webgl_bind_buffer(b->target, b->name);
    fx_webgl_buffer_sub_data(b->target, (int32_t)offset, bytes, (uint32_t)size);
    return FX_RHI_OK;
}

/* ---- Textures ------------------------------------------------------------ */

static bool layered(const webgl_texture *t) { return t->dimension == FX_RHI_D3 || t->dimension == FX_RHI_D2_ARRAY; }
static uint32_t face_target(const webgl_texture *t, uint32_t face) {
    return t->dimension == FX_RHI_CUBE ? fx_webgl_cube_face(face) : t->target;
}

/* Bytes as WebGL can read them: as they lie, with UNPACK_ROW_LENGTH saying a
 * pitch of whole texels; or a tight copy - red and blue to swap, a pitch that
 * is not whole texels, rows of blocks, slices apart. NULL bytes of a
 * compressed image are zeros, which compressedTexImage2D wants in place of none. */
typedef struct staged { const uint8_t *bytes; uint8_t *owned; uint32_t len; int32_t row_length; } staged;

static fx_rhi_result stage(const webgl_texture *t, const uint8_t *bytes, size_t row_pitch, size_t slice_pitch, uint32_t width,
                           uint32_t height, uint32_t slices, staged *out) {
    bool compressed = fx_rhi_format_is_compressed(t->format);
    size_t tight = fx_rhi_format_row_bytes(t->format, width), rows = fx_rhi_format_row_count(t->format, height);
    size_t texel = compressed ? 1 : fx_rhi_format_describe(t->format)->block_bytes;
    *out = (staged){bytes, NULL, 0, 0};
    if (!bytes && !compressed) return FX_RHI_OK;
    bool contiguous = slices == 1 || slice_pitch == row_pitch * rows;
    if (bytes && !t->native->swap_rb && contiguous && (row_pitch == tight || (!compressed && row_pitch % texel == 0))) {
        out->row_length = row_pitch == tight ? 0 : (int32_t)(row_pitch / texel);
        out->len = (uint32_t)(row_pitch * (rows * slices - 1) + tight);
        return FX_RHI_OK;
    }
    out->len = (uint32_t)(tight * rows * slices);
    if (!(out->owned = bytes ? malloc(out->len) : calloc(out->len, 1))) return FX_RHI_OUT_OF_MEMORY;
    if (bytes) fx_rhi_gl_gather(out->owned, bytes, tight, rows, slices, row_pitch, slice_pitch, t->native->swap_rb);
    out->bytes = out->owned;
    return FX_RHI_OK;
}

static void row_length(int32_t texels) {
    if (texels) fx_webgl_pixel_storei(FX_WEBGL_UNPACK_ROW_LENGTH, texels);
}

/* One image of a flat texture or a cube made, with what is given or empty. */
static fx_rhi_result make_image(const webgl_texture *t, uint32_t face, uint32_t level, const uint8_t *bytes, size_t row_pitch) {
    uint32_t w = fx_rhi_mip_extent(t->width, level), h = fx_rhi_mip_extent(t->height, level);
    staged s;
    fx_rhi_result result = stage(t, bytes, row_pitch, 0, w, h, 1, &s);
    if (result != FX_RHI_OK) return result;
    const fx_rhi_gl_format *n = t->native;
    if (fx_rhi_format_is_compressed(t->format)) {
        fx_webgl_compressed_tex_image_2d(face_target(t, face), (int32_t)level, n->internal, (int32_t)w, (int32_t)h, 0, s.bytes, s.len);
    } else {
        row_length(s.row_length);
        fx_webgl_tex_image_2d(face_target(t, face), (int32_t)level, (int32_t)n->internal, (int32_t)w, (int32_t)h, 0, n->format, n->kind, s.bytes, s.len);
        if (s.row_length) fx_webgl_pixel_storei(FX_WEBGL_UNPACK_ROW_LENGTH, 0);
    }
    free(s.owned);
    return FX_RHI_OK;
}

/* A box of a level written: a slice of a volume or an array is a third
 * coordinate and all of them one call, a face of a cube a call each. The
 * texture is bound. */
static fx_rhi_result write_region(const webgl_texture *t, const fx_rhi_texture_region *r, const uint8_t *bytes, size_t row_pitch, size_t slice_pitch) {
    const fx_rhi_gl_format *n = t->native;
    bool compressed = fx_rhi_format_is_compressed(t->format);
    int32_t level = (int32_t)r->mip, x = (int32_t)r->x, y = (int32_t)r->y, w = (int32_t)r->width, h = (int32_t)r->height;
    uint32_t calls = layered(t) ? 1 : r->depth, slices = layered(t) ? r->depth : 1;
    for (uint32_t i = 0; i < calls; i++) {
        staged s;
        fx_rhi_result result = stage(t, bytes + i * slice_pitch, row_pitch, slice_pitch, r->width, r->height, slices, &s);
        if (result != FX_RHI_OK) return result;
        row_length(s.row_length);
        if (compressed) fx_webgl_compressed_tex_sub_image_2d(face_target(t, r->z + i), level, x, y, w, h, n->internal, s.bytes, s.len);
        else if (layered(t)) fx_webgl_tex_sub_image_3d(t->target, level, x, y, (int32_t)r->z, w, h, (int32_t)slices, n->format, n->kind, s.bytes, s.len);
        else fx_webgl_tex_sub_image_2d(face_target(t, r->z + i), level, x, y, w, h, n->format, n->kind, s.bytes, s.len);
        if (s.row_length) fx_webgl_pixel_storei(FX_WEBGL_UNPACK_ROW_LENGTH, 0);
        free(s.owned);
    }
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__webgl_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    webgl_device *wgl = impl;
    const fx_rhi_gl_format *n = fx_rhi_gl_format_of(desc->format);
    /* The core checked this against caps; here for a caller opening the backend by hand. */
    if (!n || !(wgl->caps.formats[desc->format].dimensions >> desc->dimension & 1)) return FX_RHI_UNSUPPORTED;
    webgl_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (webgl_texture){
        .target = desc->samples > 1 ? FX_WEBGL_RENDERBUFFER : fx_rhi_gl_texture_target(desc->dimension),
        .dimension = desc->dimension,
        .width = desc->width,
        .height = desc->height,
        .depth_or_layers = desc->dimension == FX_RHI_D2 ? 1 : desc->depth_or_layers,
        .mip_levels = desc->mip_levels,
        .samples = desc->samples,
        .format = desc->format,
        .native = n,
        .filterable = fx_rhi__webgl_plain_filter(desc->format),
    };
    if (!fx_rhi_gl_images_init(&t->images, t->dimension, t->depth_or_layers, t->mip_levels)) {
        free(t);
        return FX_RHI_OUT_OF_MEMORY;
    }
    fx_rhi_result result = FX_RHI_OK;
    if (t->samples > 1) {
        if ((t->name = fx_webgl_create_renderbuffer())) {
            fx_webgl_bind_renderbuffer(FX_WEBGL_RENDERBUFFER, t->name);
            fx_webgl_renderbuffer_storage_multisample(FX_WEBGL_RENDERBUFFER, (int32_t)t->samples, n->internal, (int32_t)t->width, (int32_t)t->height);
            fx_webgl_bind_renderbuffer(FX_WEBGL_RENDERBUFFER, 0);
        }
    } else if ((t->name = fx_webgl_create_texture())) {
        fx_webgl_bind_texture(t->target, t->name);
        fx_rhi_gl_forget_active_unit(&wgl->said);
        size_t face_bytes = desc->row_pitch * fx_rhi_format_row_count(t->format, t->height);
        if (layered(t)) {
            /* Each level made empty, all its slices at once; level zero's filled in one call. */
            for (uint32_t mip = 0; mip < t->mip_levels; mip++) {
                uint32_t deep = t->dimension == FX_RHI_D3 ? fx_rhi_mip_extent(t->depth_or_layers, mip) : t->depth_or_layers;
                fx_webgl_tex_image_3d(t->target, (int32_t)mip, (int32_t)n->internal, (int32_t)fx_rhi_mip_extent(t->width, mip),
                                      (int32_t)fx_rhi_mip_extent(t->height, mip), (int32_t)deep, 0, n->format, n->kind, NULL, 0);
            }
            if (desc->data) {
                fx_rhi_texture_region whole = {0, 0, 0, 0, t->width, t->height, t->depth_or_layers};
                result = write_region(t, &whole, desc->data, desc->row_pitch, face_bytes);
            }
        } else {
            /* There is no texStorage: every level of every face, what was given going to level zero. */
            uint32_t faces = t->dimension == FX_RHI_CUBE ? 6 : 1;
            for (uint32_t face = 0; face < faces && result == FX_RHI_OK; face++)
                for (uint32_t mip = 0; mip < t->mip_levels && result == FX_RHI_OK; mip++)
                    result = make_image(t, face, mip, mip == 0 && desc->data ? (const uint8_t *)desc->data + face * face_bytes : NULL, desc->row_pitch);
        }
        /* Every level is stored, and the default wants a chain down to one
         * texel; read without a sampler as filtered as the format allows. */
        uint32_t filter = t->filterable ? FX_WEBGL_LINEAR : FX_WEBGL_NEAREST;
        fx_webgl_tex_parameteri(t->target, FX_WEBGL_TEXTURE_MAX_LEVEL, (int32_t)t->mip_levels - 1);
        fx_webgl_tex_parameteri(t->target, FX_WEBGL_TEXTURE_MIN_FILTER, (int32_t)filter);
        fx_webgl_tex_parameteri(t->target, FX_WEBGL_TEXTURE_MAG_FILTER, (int32_t)filter);
    }
    if (!t->name || result != FX_RHI_OK) {
        if (t->name) fx_rhi__webgl_destroy_texture(wgl, t);
        else fx_rhi_gl_images_free(&t->images), free(t);
        return result != FX_RHI_OK ? result : FX_RHI_OUT_OF_MEMORY;
    }
    *native = t;
    return FX_RHI_OK;
}

void fx_rhi__webgl_destroy_texture(void *impl, void *native) {
    webgl_texture *t = native;
    fx_rhi__webgl_detach_texture(impl, t);
    if (t->samples > 1) fx_webgl_delete_renderbuffer(t->name);
    else fx_webgl_delete_texture(t->name);
    fx_rhi_gl_images_free(&t->images);
    free(t);
}

fx_rhi_result fx_rhi__webgl_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch) {
    (void)entry;
    webgl_device *wgl = impl;
    webgl_texture *t = native;
    fx_webgl_bind_texture(t->target, t->name);
    fx_rhi_gl_forget_active_unit(&wgl->said);
    fx_rhi_result result = write_region(t, region, bytes, row_pitch, slice_pitch);
    if (result == FX_RHI_OK) fx_rhi_gl_mark_written(&t->images, region);
    return result;
}

/* ---- The shared framebuffer ---------------------------------------------- */

void fx_rhi__webgl_attach_to(uint32_t target, uint32_t point, const webgl_texture *t, uint32_t mip, uint32_t layer) {
    if (!t) {
        /* Whichever kind was there comes off: a texture call takes either off. */
        fx_webgl_framebuffer_texture_2d(target, point, FX_WEBGL_TEXTURE_2D, 0, 0);
    } else if (t->samples > 1) {
        fx_webgl_framebuffer_renderbuffer(target, point, FX_WEBGL_RENDERBUFFER, t->name);
    } else if (layered(t)) {
        fx_webgl_framebuffer_texture_layer(target, point, t->name, (int32_t)mip, (int32_t)layer);
    } else {
        fx_webgl_framebuffer_texture_2d(target, point, face_target(t, layer), t->name, (int32_t)mip);
    }
}

/* One attachment made what is wanted, said only where it is not. A depth
 * point is the format's (with or without stencil), and one left behind at the
 * other would make the framebuffer incomplete. */
static void set_attached(webgl_device *wgl, webgl_attached *held, const webgl_texture *t, uint32_t mip, uint32_t layer, bool depth) {
    uint32_t point = !t ? held->point : depth ? fx_rhi_gl_attachment_point(t->format) : FX_WEBGL_COLOR_ATTACHMENT0;
    if (held->texture == t && (!t || (held->mip == mip && held->layer == layer && held->point == point))) return;
    if (held->texture && held->point != point) fx_rhi__webgl_attach_to(FX_WEBGL_FRAMEBUFFER, held->point, NULL, 0, 0);
    fx_rhi__webgl_attach_to(FX_WEBGL_FRAMEBUFFER, point, t, mip, layer);
    *held = (webgl_attached){t, mip, layer, point};
    wgl->complete = false;
}

bool fx_rhi__webgl_attach(webgl_device *wgl, const webgl_texture *color, uint32_t color_mip, uint32_t color_layer,
                          const webgl_texture *depth, uint32_t depth_mip, uint32_t depth_layer) {
    if (!wgl->fbo && !(wgl->fbo = fx_webgl_create_framebuffer())) return false;
    fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, wgl->fbo);
    set_attached(wgl, &wgl->color, color, color_mip, color_layer, false);
    set_attached(wgl, &wgl->depth, depth, depth_mip, depth_layer, true);
    if (!wgl->complete) wgl->complete = fx_webgl_check_framebuffer_status(FX_WEBGL_FRAMEBUFFER) == FX_WEBGL_FRAMEBUFFER_COMPLETE;
    return wgl->complete;
}

/* A texture a framebuffer holds outlives its delete, unless that framebuffer
 * is bound: so it comes off every one first. */
void fx_rhi__webgl_detach_texture(webgl_device *wgl, const webgl_texture *t) {
    if (wgl->color.texture == t || wgl->depth.texture == t) {
        fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, wgl->fbo);
        if (wgl->color.texture == t) set_attached(wgl, &wgl->color, NULL, 0, 0, false);
        if (wgl->depth.texture == t) set_attached(wgl, &wgl->depth, NULL, 0, 0, true);
        fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, 0);
    }
    if (wgl->resolve.texture == t) {
        fx_webgl_bind_framebuffer(FX_WEBGL_DRAW_FRAMEBUFFER, wgl->resolve_fbo);
        fx_rhi__webgl_attach_to(FX_WEBGL_DRAW_FRAMEBUFFER, FX_WEBGL_COLOR_ATTACHMENT0, NULL, 0, 0);
        fx_webgl_bind_framebuffer(FX_WEBGL_DRAW_FRAMEBUFFER, 0);
        wgl->resolve.texture = NULL;
    }
}

/* ---- Readback ------------------------------------------------------------ */

fx_rhi_result fx_rhi__webgl_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)entry;
    webgl_device *wgl = impl;
    webgl_texture *t = native;
    const fx_rhi_format_info *info = fx_rhi_format_describe(t->format);
    uint32_t width = fx_rhi_mip_extent(t->width, sub.mip), height = fx_rhi_mip_extent(t->height, sub.mip);
    size_t texels = (size_t)width * height;
    uint8_t *pixels = out;
    /* What cannot be attached - a format nothing draws into - cannot be read. */
    bool complete = info->depth ? fx_rhi__webgl_attach(wgl, NULL, 0, 0, t, sub.mip, sub.layer) : fx_rhi__webgl_attach(wgl, t, sub.mip, sub.layer, NULL, 0, 0);
    fx_rhi_result result = FX_RHI_OK;
    if (!complete) {
        result = FX_RHI_UNSUPPORTED;
    } else if (info->is_float) {
        /* A float attachment is read as floats and nothing else; zeroed, as a refused read leaves it. */
        float *values = calloc(texels * 4, sizeof *values);
        if (!values) result = FX_RHI_OUT_OF_MEMORY;
        else {
            fx_webgl_read_pixels(0, 0, (int32_t)width, (int32_t)height, FX_WEBGL_RGBA, FX_WEBGL_FLOAT, values, (uint32_t)(texels * 16));
            for (size_t i = 0; i < texels * 4; i++) pixels[i] = fx_rhi_gl_unorm(values[i]);
            free(values);
        }
    } else {
        fx_webgl_read_pixels(0, 0, (int32_t)width, (int32_t)height, FX_WEBGL_RGBA, FX_WEBGL_UNSIGNED_BYTE, pixels, (uint32_t)(texels * 4));
    }
    fx_webgl_bind_framebuffer(FX_WEBGL_FRAMEBUFFER, 0);
    if (result != FX_RHI_OK) return result;
    if (info->channels == 1) fx_rhi_gl_grey_from_red(pixels, texels);
    /* What a pass drew came back bottom row first; what was written, as given. */
    if (fx_rhi_gl_is_drawn(&t->images, sub.mip, sub.layer)) fx_rhi_gl_flip_rows(pixels, height, (size_t)width * 4);
    return FX_RHI_OK;
}

/* ---- Samplers ------------------------------------------------------------ */

int32_t fx_rhi__webgl_lod_param(float value, bool upper) {
    /* Widened to the whole level around it, so the range is never narrower than asked. */
    float whole = (float)(int32_t)value;
    if (upper && whole < value) whole += 1;
    if (!upper && whole > value) whole -= 1;
    if (!(whole >= -WEBGL_LOD_LIMIT)) return -WEBGL_LOD_LIMIT;
    return whole > WEBGL_LOD_LIMIT ? WEBGL_LOD_LIMIT : (int32_t)whole;
}

uint32_t fx_rhi__webgl_sampler_params(const fx_rhi_sampler_desc *d, uint32_t max_anisotropy, int32_t out[WEBGL_SAMPLER_PARAMS][2]) {
    uint32_t n = 0;
#define PARAM(pname, value) (out[n][0] = (int32_t)(pname), out[n][1] = (int32_t)(value), n++)
    PARAM(FX_WEBGL_TEXTURE_MIN_FILTER, fx_rhi_gl_min_filter(d->min_filter, d->mip_filter));
    PARAM(FX_WEBGL_TEXTURE_MAG_FILTER, fx_rhi_gl_mag_filter(d->mag_filter));
    PARAM(FX_WEBGL_TEXTURE_WRAP_S, fx_rhi_gl_wrap(d->wrap_u));
    PARAM(FX_WEBGL_TEXTURE_WRAP_T, fx_rhi_gl_wrap(d->wrap_v));
    PARAM(FX_WEBGL_TEXTURE_WRAP_R, fx_rhi_gl_wrap(d->wrap_w));
    PARAM(WEBGL_TEXTURE_MIN_LOD, fx_rhi__webgl_lod_param(d->lod_min, false));
    PARAM(WEBGL_TEXTURE_MAX_LOD, fx_rhi__webgl_lod_param(d->lod_max, true));
    if (d->compare != FX_RHI_COMPARE_DEFAULT) {
        PARAM(WEBGL_TEXTURE_COMPARE_MODE, WEBGL_COMPARE_REF_TO_TEXTURE);
        PARAM(WEBGL_TEXTURE_COMPARE_FUNC, fx_rhi_gl_compare(d->compare));
    }
    if (d->max_anisotropy > 1 && max_anisotropy > 1)
        PARAM(WEBGL_TEXTURE_MAX_ANISOTROPY, d->max_anisotropy < max_anisotropy ? d->max_anisotropy : max_anisotropy);
#undef PARAM
    return n;
}

static uint32_t make_sampler(const fx_rhi_sampler_desc *desc, uint32_t max_anisotropy) {
    int32_t params[WEBGL_SAMPLER_PARAMS][2];
    uint32_t count = fx_rhi__webgl_sampler_params(desc, max_anisotropy, params);
    uint32_t name = fx_webgl_create_sampler();
    for (uint32_t i = 0; name && i < count; i++) fx_webgl_sampler_parameteri(name, (uint32_t)params[i][0], params[i][1]);
    return name;
}

bool fx_rhi__webgl_needs_unfiltered(const fx_rhi_sampler_desc *d, bool filterable) {
    if (filterable || d->compare != FX_RHI_COMPARE_DEFAULT) return false;
    return d->min_filter == FX_RHI_LINEAR || d->mag_filter == FX_RHI_LINEAR || d->mip_filter == FX_RHI_MIP_LINEAR;
}

/* The sampler's own, or its nearest twin for a texture a linear read would leave black. */
uint32_t fx_rhi__webgl_sampler_for(webgl_sampler *s, const webgl_texture *t, uint32_t max_anisotropy) {
    if (!fx_rhi__webgl_needs_unfiltered(&s->desc, t->filterable)) return s->name;
    if (!s->unfiltered) {
        fx_rhi_sampler_desc nearest = s->desc;
        nearest.min_filter = nearest.mag_filter = FX_RHI_NEAREST;
        if (nearest.mip_filter == FX_RHI_MIP_LINEAR) nearest.mip_filter = FX_RHI_MIP_NEAREST;
        nearest.max_anisotropy = 1;
        s->unfiltered = make_sampler(&nearest, max_anisotropy);
    }
    return s->unfiltered;
}

fx_rhi_result fx_rhi__webgl_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    webgl_device *wgl = impl;
    webgl_sampler *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    *s = (webgl_sampler){make_sampler(desc, wgl->caps.limits.max_anisotropy), 0, *desc};
    if (!s->name) {
        free(s);
        return FX_RHI_OUT_OF_MEMORY;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__webgl_destroy_sampler(void *impl, void *native) {
    (void)impl;
    webgl_sampler *s = native;
    fx_webgl_delete_sampler(s->name);
    if (s->unfiltered) fx_webgl_delete_sampler(s->unfiltered);
    free(s);
}
