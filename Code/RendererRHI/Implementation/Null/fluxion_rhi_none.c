/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The backend that draws nothing: everything the device checks, with no GPU
 * behind it, so render code and its tests run anywhere. It says it can do all
 * the drawing a real device could be asked, so a test that passes here means
 * the same on every backend that says yes; compute, indirect draws and the
 * rest beyond drawing it says it has not. Readback is zeros. */
#include "../fluxion_rhi_internal.h"

/* Every object is one of these, so that native points at something. */
typedef struct none_object { uint32_t width, height; } none_object;

static char none_device; /* the device keeps nothing */

static fx_rhi_result make(uint32_t width, uint32_t height, void **native) {
    none_object *o = malloc(sizeof *o);
    if (!o) return FX_RHI_OUT_OF_MEMORY;
    o->width = width;
    o->height = height;
    *native = o;
    return FX_RHI_OK;
}

static void destroy(void *impl, void *native) {
    (void)impl;
    free(native);
}

static void close_device(void *impl) { (void)impl; }
static const char *renderer(void *impl) { return (void)impl, "nothing at all"; }

static void caps(void *impl, fx_rhi_caps *out) {
    (void)impl;
    memset(out, 0, sizeof *out);
    fx_rhi_limits limits = {16384, 2048, 16384, 2048, 16, 8, 256, 0, 0, 0, 0, 0, 0, 0, 0};
    out->limits = limits;
    out->features = FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS;
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        bool plain = !fx_rhi_format_is_compressed((fx_rhi_format)f), depth = fx_rhi_format_describe((fx_rhi_format)f)->depth;
        fx_rhi_format_support *s = &out->formats[f];
        s->flags = FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_FILTERABLE;
        if (plain) s->flags |= FX_RHI_FORMAT_RENDER_TARGET;
        if (plain && !depth) s->flags |= FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS;
        s->sample_counts = plain ? 0xF : 1;
        s->dimensions = 0xF;
    }
}

static fx_rhi_result create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    (void)impl, (void)desc;
    return make(0, 0, native);
}

static fx_rhi_result update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    (void)impl, (void)native, (void)offset, (void)bytes, (void)size;
    return FX_RHI_OK;
}

static fx_rhi_result create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    (void)impl;
    return make(desc->width, desc->height, native);
}

static fx_rhi_result write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                   const void *bytes, size_t row_pitch, size_t slice_pitch) {
    (void)impl, (void)native, (void)entry, (void)region, (void)bytes, (void)row_pitch, (void)slice_pitch;
    return FX_RHI_OK;
}

static fx_rhi_result read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)impl, (void)native;
    memset(out, 0, (size_t)fx_rhi_mip_extent(entry->width, sub.mip) * fx_rhi_mip_extent(entry->height, sub.mip) * 4);
    return FX_RHI_OK;
}

static fx_rhi_result create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    (void)impl, (void)desc;
    return make(0, 0, native);
}

static fx_rhi_result create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    (void)impl, (void)desc, (void)log;
    return make(0, 0, native);
}

static fx_rhi_result create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    (void)impl, (void)desc, (void)shader, (void)log;
    return make(0, 0, native);
}

static fx_rhi_result create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    (void)impl;
    return make(desc->width, desc->height, native);
}

static fx_rhi_result resize_surface(void *impl, void *native, uint32_t width, uint32_t height) {
    (void)impl;
    none_object *o = native;
    o->width = width;
    o->height = height;
    return FX_RHI_OK;
}

static void surface_size(void *impl, void *native, uint32_t size[2]) {
    (void)impl;
    const none_object *o = native;
    size[0] = o->width;
    size[1] = o->height;
}

static fx_rhi_result present(void *impl, void *native, fx_rhi_present_mode mode) {
    (void)impl, (void)native, (void)mode;
    return FX_RHI_OK;
}

static fx_rhi_result submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    (void)impl, (void)device, (void)commands, (void)count, (void)passes;
    return FX_RHI_OK;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps,
    .create_buffer = create_buffer,
    .destroy_buffer = destroy,
    .update_buffer = update_buffer,
    .create_texture = create_texture,
    .destroy_texture = destroy,
    .write_texture = write_texture,
    .read_texture = read_texture,
    .create_sampler = create_sampler,
    .destroy_sampler = destroy,
    .create_shader = create_shader,
    .destroy_shader = destroy,
    .create_pipeline = create_pipeline,
    .destroy_pipeline = destroy,
    .create_surface = create_surface,
    .destroy_surface = destroy,
    .resize_surface = resize_surface,
    .surface_size = surface_size,
    .present = present,
    .submit = submit,
};

fx_rhi_result fx_rhi__none_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vt) {
    (void)desc;
    *impl = &none_device;
    *vt = &vtable;
    return FX_RHI_OK;
}
