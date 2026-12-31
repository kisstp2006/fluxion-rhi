/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers, textures, samplers, shaders, pipelines, ray structures and surfaces: each request
 * checked against what is wrong everywhere (INVALID_ARGUMENT), then against
 * what this device lacks (UNSUPPORTED), before its backend is asked. */
#include "fluxion_rhi_internal.h"

/* The entry into its pool; out of memory, the native object goes again. */
static fx_rhi_result keep(fx_rhi_device *device, fx_rhi__pool *pool, const void *entry, void (*destroy)(void *, void *), uint64_t *out) {
    uint64_t handle = fx_rhi__pool_add(pool, entry);
    if (!handle) {
        destroy(device->impl, *(void *const *)entry);
        return FX_RHI_OUT_OF_MEMORY;
    }
    *out = handle;
    return FX_RHI_OK;
}

static fx_rhi_format_support support_of(const fx_rhi_device *device, fx_rhi_format format) {
    return device->caps.formats[(unsigned)format < FX_RHI_FORMAT_COUNT ? format : 0];
}

/* ---- Buffers ------------------------------------------------------------ */

static bool has(const fx_rhi_device *device, uint32_t feature) { return (device->caps.features & feature) != 0; }

/* A buffer's description resolved in place, and what the core keeps of it but the native object. */
static fx_rhi_result check_buffer(fx_rhi_device *device, fx_rhi_buffer_desc *resolved, fx_rhi_buffer_entry *entry) {
    fx_rhi_buffer_desc desc = *resolved;
    if (desc.size == 0) return FX_RHI_REFUSE(device, "create_buffer: a buffer of zero bytes");
    if (desc.data && desc.data_size > desc.size) return FX_RHI_REFUSE(device, "create_buffer: more data than size");
    if ((unsigned)desc.kind > FX_RHI_STORAGE_BUFFER) return FX_RHI_REFUSE(device, "create_buffer: no such kind");
    if (desc.usage & ~(uint32_t)(FX_RHI_BUFFER_STORAGE | FX_RHI_BUFFER_INDIRECT | FX_RHI_BUFFER_RAYS)) return FX_RHI_REFUSE(device, "create_buffer: no such usage");
    if (desc.kind == FX_RHI_STORAGE_BUFFER) desc.usage |= FX_RHI_BUFFER_STORAGE;
    if (desc.kind == FX_RHI_UNIFORM_BUFFER && desc.usage) return FX_RHI_REFUSE(device, "create_buffer: a uniform buffer is for uniforms alone");
    bool storage = desc.usage & FX_RHI_BUFFER_STORAGE;
    if (storage && desc.dynamic) return FX_RHI_REFUSE(device, "create_buffer: a buffer shaders write cannot be dynamic");
    if (storage && !has(device, FX_RHI_FEATURE_COMPUTE)) return FX_RHI_LACKS(device, "create_buffer: this device has no storage buffers");
    if ((desc.usage & FX_RHI_BUFFER_INDIRECT) && !has(device, FX_RHI_FEATURE_COMPUTE | FX_RHI_FEATURE_INDIRECT))
        return FX_RHI_LACKS(device, "create_buffer: this device has no indirect draws or dispatches");
    if ((desc.usage & FX_RHI_BUFFER_RAYS) && !has(device, FX_RHI_FEATURE_RAY_STRUCTURES))
        return FX_RHI_LACKS(device, "create_buffer: this device has no ray structures");
    memset(entry, 0, sizeof *entry);
    entry->kind = desc.kind;
    entry->usage = desc.usage;
    entry->size = desc.size;
    entry->dynamic = desc.dynamic || desc.kind == FX_RHI_UNIFORM_BUFFER;
    *resolved = desc;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_create_buffer(fx_rhi_device *device, const fx_rhi_buffer_desc *in, fx_rhi_buffer *out) {
    out->bits = 0;
    fx_rhi_buffer_desc desc = *in;
    fx_rhi_buffer_entry entry;
    fx_rhi_result r = check_buffer(device, &desc, &entry);
    if (r) return r;
    if ((r = fx_rhi__outcome(device, device->vt->create_buffer(device->impl, &desc, &entry.native)))) return r;
    return keep(device, &device->buffers, &entry, device->vt->destroy_buffer, &out->bits);
}

fx_rhi_result fx_rhi_read_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, void *out, size_t size) {
    fx_rhi_buffer_entry *entry = fx_rhi__pool_get(&device->buffers, buffer.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (offset > entry->size || size > entry->size - offset) return FX_RHI_REFUSE(device, "read_buffer: past the end of the buffer");
    if (!device->vt->read_buffer) return FX_RHI_LACKS(device, "read_buffer: this device cannot read buffers back");
    if (!size) return FX_RHI_OK;
    return fx_rhi__outcome(device, device->vt->read_buffer(device->impl, entry->native, offset, out, size));
}

/* A storage buffer's bytes copied behind the GPU's work where the backend can; any other's, and every buffer's on a
 * backend that cannot, read at once into the core's own copy. */
fx_rhi_result fx_rhi_read_buffer_later(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, size_t size, fx_rhi_readback *out) {
    out->bits = 0;
    fx_rhi_buffer_entry *entry = fx_rhi__pool_get(&device->buffers, buffer.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (!size) return FX_RHI_REFUSE(device, "read_buffer_later: no bytes to read");
    if (offset > entry->size || size > entry->size - offset) return FX_RHI_REFUSE(device, "read_buffer_later: past the end of the buffer");
    if (!device->vt->read_buffer) return FX_RHI_LACKS(device, "read_buffer_later: this device cannot read buffers back");
    fx_rhi__readback_entry later = {NULL, NULL, size};
    fx_rhi_result r;
    if ((entry->usage & FX_RHI_BUFFER_STORAGE) && device->vt->read_later) {
        r = fx_rhi__outcome(device, device->vt->read_later(device->impl, entry->native, offset, size, &later.native));
    } else {
        if (!(later.copy = malloc(size))) return FX_RHI_OUT_OF_MEMORY;
        if ((r = fx_rhi__outcome(device, device->vt->read_buffer(device->impl, entry->native, offset, later.copy, size)))) free(later.copy);
    }
    if (r) return r;
    if ((out->bits = fx_rhi__pool_add(&device->readbacks, &later))) return FX_RHI_OK;
    if (later.copy) free(later.copy);
    else device->vt->drop_later(device->impl, later.native);
    return FX_RHI_OUT_OF_MEMORY;
}

bool fx_rhi_take_readback(fx_rhi_device *device, fx_rhi_readback readback, void *out) {
    fx_rhi__readback_entry *entry = fx_rhi__pool_get(&device->readbacks, readback.bits);
    if (!entry) return false;
    if (entry->copy) {
        memcpy(out, entry->copy, entry->size);
        free(entry->copy);
    } else if (!device->vt->take_later(device->impl, entry->native, out, entry->size)) {
        return false;
    }
    fx_rhi__pool_remove(&device->readbacks, readback.bits);
    return true;
}

void fx_rhi_drop_readback(fx_rhi_device *device, fx_rhi_readback readback) {
    fx_rhi__readback_entry *entry = fx_rhi__pool_remove(&device->readbacks, readback.bits);
    if (!entry) return;
    if (entry->copy) free(entry->copy);
    else device->vt->drop_later(device->impl, entry->native);
}

void fx_rhi_destroy_buffer(fx_rhi_device *device, fx_rhi_buffer buffer) {
    fx_rhi_buffer_entry *entry = fx_rhi__pool_remove(&device->buffers, buffer.bits);
    if (entry) device->vt->destroy_buffer(device->impl, entry->native);
}

fx_rhi_result fx_rhi_update_buffer(fx_rhi_device *device, fx_rhi_buffer buffer, size_t offset, const void *bytes, size_t size) {
    fx_rhi_buffer_entry *entry = fx_rhi__pool_get(&device->buffers, buffer.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (offset > entry->size || size > entry->size - offset) return FX_RHI_REFUSE(device, "update_buffer: past the end of the buffer");
    return fx_rhi__outcome(device, device->vt->update_buffer(device->impl, entry->native, offset, bytes, size));
}

/* ---- Textures ----------------------------------------------------------- */

static uint32_t max_u32(uint32_t a, uint32_t b) { return a > b ? a : b; }

/* A description refused, or lacking on this device, under the name of the
 * call it was handed to. */
static fx_rhi_result texture_refusal(fx_rhi_device *device, fx_rhi_result result, const char *call, const char *message) {
    fx_rhi__refuse(device, result, SIZE_MAX, call);
    fx_rhi_log_print(&device->log, ": %s", message);
    return result;
}
#define REFUSE_TEXTURE(message) texture_refusal(device, FX_RHI_INVALID_ARGUMENT, call, message)
#define TEXTURE_LACKS(message) texture_refusal(device, FX_RHI_UNSUPPORTED, call, message)

/* A texture's description resolved in place, as a backend is handed it, or
 * refused as call: a wrapped image's is checked as a made texture's. */
static fx_rhi_result resolve_texture(fx_rhi_device *device, fx_rhi_texture_desc *resolved, const char *call) {
    const fx_rhi_limits *limits = &device->caps.limits;
    fx_rhi_texture_desc desc = *resolved;
    if (!desc.usage) desc.usage = FX_RHI_USAGE_SAMPLED;
    if (!desc.samples) desc.samples = 1;
    if (!desc.depth_or_layers) desc.depth_or_layers = 1;
    if ((unsigned)desc.dimension > FX_RHI_D2_ARRAY) return REFUSE_TEXTURE("no such dimension");
    if (desc.format == FX_RHI_FORMAT_NONE || (unsigned)desc.format >= FX_RHI_FORMAT_COUNT) return REFUSE_TEXTURE("no format");
    if (desc.width == 0 || desc.height == 0) return REFUSE_TEXTURE("a texture with no area");
    /* Which shapes a format comes in is asked before its sizes: a device with
     * no volumes has no limit worth quoting. */
    fx_rhi_format_support support = support_of(device, desc.format);
    if (!(support.dimensions & 1u << desc.dimension))
        return TEXTURE_LACKS("this device cannot make that shape of texture in that format");

    uint32_t largest = max_u32(desc.width, desc.height);
    switch (desc.dimension) {
    case FX_RHI_D2:
        if (desc.depth_or_layers != 1) return REFUSE_TEXTURE("a D2 texture has one layer - D2_ARRAY has more");
        if (largest > limits->max_texture_2d) return REFUSE_TEXTURE("larger than the device's max_texture_2d");
        break;
    case FX_RHI_D2_ARRAY:
        if (largest > limits->max_texture_2d) return REFUSE_TEXTURE("larger than the device's max_texture_2d");
        if (desc.depth_or_layers > limits->max_texture_layers) return REFUSE_TEXTURE("more layers than the device's max_texture_layers");
        break;
    case FX_RHI_CUBE:
        if (desc.width != desc.height) return REFUSE_TEXTURE("the faces of a cube are square");
        if (largest > limits->max_texture_cube) return REFUSE_TEXTURE("larger than the device's max_texture_cube");
        desc.depth_or_layers = 6;
        break;
    case FX_RHI_D3:
        largest = max_u32(largest, desc.depth_or_layers);
        if (largest > limits->max_texture_3d) return REFUSE_TEXTURE("larger than the device's max_texture_3d");
        break;
    }

    uint32_t depth = desc.dimension == FX_RHI_D3 ? desc.depth_or_layers : 1;
    uint32_t full = fx_rhi_full_mip_count(desc.width, desc.height, depth);
    if (desc.mip_levels == FX_RHI_FULL_MIPS) desc.mip_levels = full;
    else if (!desc.mip_levels) desc.mip_levels = 1;
    else if (desc.mip_levels > full) return REFUSE_TEXTURE("more mip levels than the size has");

    /* Mistakes first, then what this device happens to lack. */
    const fx_rhi_format_info *f = fx_rhi_format_describe(desc.format);
    bool compressed = f->block_width > 1, target = desc.usage & FX_RHI_USAGE_RENDER_TARGET, sampled = desc.usage & FX_RHI_USAGE_SAMPLED;
    bool storage = desc.usage & FX_RHI_USAGE_STORAGE;
    bool rate = desc.usage & FX_RHI_USAGE_SHADING_RATE;
    if (desc.usage & ~(uint32_t)(FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_STORAGE | FX_RHI_USAGE_SHADING_RATE))
        return REFUSE_TEXTURE("no such usage");
    if (rate) {
        if (desc.format != FX_RHI_R8_UINT) return REFUSE_TEXTURE("a shading rate picture is FX_RHI_R8_UINT");
        if (desc.dimension != FX_RHI_D2 || desc.mip_levels != 1) return REFUSE_TEXTURE("a shading rate picture is D2, with one mip level");
        if (target) return REFUSE_TEXTURE("a shading rate picture is filled from memory or by shaders, not drawn into");
        if (!has(device, FX_RHI_FEATURE_SHADING_RATE)) return TEXTURE_LACKS("this device takes no shading rate from a picture");
    }
    if (!sampled && !target && !storage && !rate) return REFUSE_TEXTURE("a texture that is not sampled, drawn into or written");
    if (storage) {
        if (compressed || f->depth) return REFUSE_TEXTURE("a compressed or depth format cannot be a storage texture");
        if (desc.samples != 1) return REFUSE_TEXTURE("a storage texture is not multisampled");
        if (!has(device, FX_RHI_FEATURE_COMPUTE)) return TEXTURE_LACKS("this device has no storage textures");
        if (!(support.flags & FX_RHI_FORMAT_STORAGE)) return TEXTURE_LACKS("this device cannot write that format from shaders");
    }
    if (compressed && target) return REFUSE_TEXTURE("a compressed format cannot be drawn into");
    if (sampled && !(support.flags & FX_RHI_FORMAT_SAMPLED)) return TEXTURE_LACKS("this device cannot sample that format");
    if (target && !(support.flags & FX_RHI_FORMAT_RENDER_TARGET)) return TEXTURE_LACKS("this device cannot draw into that format");
    if (compressed && !(device->caps.features & FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS) &&
        (desc.width % f->block_width || desc.height % f->block_height))
        return TEXTURE_LACKS("this device wants a compressed texture whose size is whole blocks");

    if (desc.samples != 1) {
        if (!target) return REFUSE_TEXTURE("samples above one need FX_RHI_USAGE_RENDER_TARGET");
        if (sampled) return REFUSE_TEXTURE("a multisampled texture cannot be sampled - resolve it into one that can");
        if (desc.dimension != FX_RHI_D2) return REFUSE_TEXTURE("only a D2 texture can be multisampled");
        if (desc.mip_levels != 1) return REFUSE_TEXTURE("a multisampled texture has one mip level");
        if (desc.data) return REFUSE_TEXTURE("a multisampled texture cannot be filled from memory");
        bool power = (desc.samples & (desc.samples - 1)) == 0;
        uint32_t bit = 0;
        while (bit < 8 && (1u << bit) != desc.samples) bit++;
        if (!power || bit >= 8 || !(support.sample_counts & 1u << bit))
            return TEXTURE_LACKS("this device cannot multisample that format that many times");
    }

    if (f->depth && desc.data) return REFUSE_TEXTURE("a depth texture cannot be filled from memory");
    if (desc.data) {
        size_t tight = fx_rhi_format_row_bytes(desc.format, desc.width);
        size_t pitch = desc.row_pitch ? desc.row_pitch : tight;
        if (pitch < tight) return REFUSE_TEXTURE("a row pitch narrower than a row");
        size_t rows = fx_rhi_format_row_count(desc.format, desc.height);
        size_t slices = (size_t)(desc.dimension == FX_RHI_D3 ? 1 : desc.depth_or_layers) * depth;
        size_t needed = pitch * rows * (slices - 1) + pitch * (rows - 1) + tight;
        if (desc.data_size < needed) return REFUSE_TEXTURE("fewer bytes than the size and pitch need");
        desc.row_pitch = pitch;
    }
    *resolved = desc;
    return FX_RHI_OK;
}

/* The backend's texture of a resolved description, kept under a handle;
 * outside is the description of the image it wraps, NULL for its own. */
static fx_rhi_result keep_texture(fx_rhi_device *device, const fx_rhi_texture_desc *desc, void *native, const fx_rhi_outside_texture_desc *outside,
                                  fx_rhi_texture *out) {
    fx_rhi_texture_entry entry = {.native = native, .dimension = desc->dimension, .width = desc->width, .height = desc->height,
                                  .depth_or_layers = desc->depth_or_layers, .mip_levels = desc->mip_levels, .samples = desc->samples,
                                  .format = desc->format, .usage = desc->usage, .outside = outside != NULL,
                                  .outside_state = outside ? (uint8_t)outside->state : 0};
    return keep(device, &device->textures, &entry, device->vt->destroy_texture, &out->bits);
}

fx_rhi_result fx_rhi_create_texture(fx_rhi_device *device, const fx_rhi_texture_desc *in, fx_rhi_texture *out) {
    out->bits = 0;
    fx_rhi_texture_desc desc = *in;
    fx_rhi_result r = resolve_texture(device, &desc, "create_texture");
    if (r) return r;
    void *native = NULL;
    if ((r = fx_rhi__outcome(device, device->vt->create_texture(device->impl, &desc, &native)))) return r;
    return keep_texture(device, &desc, native, NULL, out);
}

/* ---- Buffers and textures made on another thread ------------------------ */

struct fx_rhi_store_work {
    const fx_rhi_backend_vtable *vt;
    void *impl, *native;
    bool is_texture, done;
    fx_rhi_buffer_desc buffer;
    fx_rhi_buffer_entry entry;
    fx_rhi_texture_desc texture;
    fx_rhi_result result;
};

static fx_rhi_store_work *begin_store(fx_rhi_device *device) {
    fx_rhi_store_work *work = calloc(1, sizeof *work);
    if (work) work->vt = device->vt, work->impl = device->impl;
    return work;
}

fx_rhi_result fx_rhi_begin_buffer(fx_rhi_device *device, const fx_rhi_buffer_desc *in, fx_rhi_store_work **out) {
    *out = NULL;
    if (in->data) return FX_RHI_REFUSE(device, "begin_buffer: a buffer made beside the frames is written once it is finished");
    fx_rhi_buffer_desc desc = *in;
    fx_rhi_buffer_entry entry;
    fx_rhi_result r = check_buffer(device, &desc, &entry);
    if (r) return r;
    fx_rhi_store_work *work = begin_store(device);
    if (!work) return FX_RHI_OUT_OF_MEMORY;
    work->buffer = desc, work->buffer.label = NULL, work->entry = entry;
    *out = work;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_begin_texture(fx_rhi_device *device, const fx_rhi_texture_desc *in, fx_rhi_store_work **out) {
    *out = NULL;
    if (in->data) return FX_RHI_REFUSE(device, "begin_texture: a texture made beside the frames is written once it is finished");
    fx_rhi_texture_desc desc = *in;
    fx_rhi_result r = resolve_texture(device, &desc, "begin_texture");
    if (r) return r;
    fx_rhi_store_work *work = begin_store(device);
    if (!work) return FX_RHI_OUT_OF_MEMORY;
    work->texture = desc, work->texture.label = NULL, work->is_texture = true;
    *out = work;
    return FX_RHI_OK;
}

void fx_rhi_make_store(fx_rhi_store_work *work) {
    if (work->done) return;
    if (work->is_texture ? !work->vt->allocate_texture : !work->vt->buffers_on_any_thread) return;
    work->result = work->is_texture ? work->vt->allocate_texture(work->impl, &work->texture, &work->native)
                                    : work->vt->create_buffer(work->impl, &work->buffer, &work->native);
    work->done = true;
}

fx_rhi_result fx_rhi_finish_buffer(fx_rhi_device *device, fx_rhi_store_work *work, fx_rhi_buffer *out) {
    out->bits = 0;
    if (work->is_texture) return FX_RHI_REFUSE(device, "finish_buffer: a texture was begun");
    fx_rhi_make_store(work);
    if (!work->done) work->result = work->vt->create_buffer(work->impl, &work->buffer, &work->native);
    fx_rhi_result r = fx_rhi__outcome(device, work->result);
    work->entry.native = work->native;
    if (!r) r = keep(device, &device->buffers, &work->entry, device->vt->destroy_buffer, &out->bits);
    free(work);
    return r;
}

fx_rhi_result fx_rhi_finish_texture(fx_rhi_device *device, fx_rhi_store_work *work, fx_rhi_texture *out) {
    out->bits = 0;
    if (!work->is_texture) return FX_RHI_REFUSE(device, "finish_texture: a buffer was begun");
    fx_rhi_make_store(work);
    if (!work->done) {
        work->result = work->vt->create_texture(work->impl, &work->texture, &work->native);
    } else if (!work->result && work->vt->settle_texture) {
        work->result = work->vt->settle_texture(work->impl, work->native, &work->texture);
        if (work->result) work->vt->destroy_texture(work->impl, work->native);
    }
    fx_rhi_result r = fx_rhi__outcome(device, work->result);
    if (!r) r = keep_texture(device, &work->texture, work->native, NULL, out);
    free(work);
    return r;
}

fx_rhi_result fx_rhi_wrap_texture(fx_rhi_device *device, const fx_rhi_outside_texture_desc *in, fx_rhi_texture *out) {
    out->bits = 0;
    fx_rhi_outside_texture_desc desc = *in;
    fx_rhi_texture_desc *shape = &desc.texture;
    if (!desc.image) return FX_RHI_REFUSE(device, "wrap_texture: no image");
    if (shape->data) return FX_RHI_REFUSE(device, "wrap_texture: an outside image holds what it holds - it takes no data");
    if (shape->mip_levels > 1) return FX_RHI_REFUSE(device, "wrap_texture: an outside image has one mip level");
    if (shape->dimension != FX_RHI_D2 && shape->dimension != FX_RHI_D2_ARRAY) return FX_RHI_REFUSE(device, "wrap_texture: an outside image is D2 or D2_ARRAY");
    if ((unsigned)desc.state > FX_RHI_OUTSIDE_SAMPLED) return FX_RHI_REFUSE(device, "wrap_texture: no such state");
    /* No usage is what the state it rests in implies: an image made without
     * shader access gets no shader view. */
    if (!shape->usage) shape->usage = desc.state == FX_RHI_OUTSIDE_SAMPLED ? FX_RHI_USAGE_SAMPLED : FX_RHI_USAGE_RENDER_TARGET;
    fx_rhi_result r = resolve_texture(device, shape, "wrap_texture");
    if (r) return r;
    bool depth = fx_rhi_format_describe(shape->format)->depth;
    if (desc.state == (depth ? FX_RHI_OUTSIDE_RENDER_TARGET : FX_RHI_OUTSIDE_DEPTH_WRITE))
        return FX_RHI_REFUSE(device, "wrap_texture: a depth image rests in DEPTH_WRITE or SAMPLED, a colour one in RENDER_TARGET or SAMPLED");
    if (!device->vt->wrap_texture) return FX_RHI_LACKS(device, "wrap_texture: this device has no images to wrap");
    void *native = NULL;
    r = fx_rhi__outcome(device, device->vt->wrap_texture(device->impl, &desc, &native));
    if (r == FX_RHI_INVALID_ARGUMENT)
        return FX_RHI_REFUSE(device, "wrap_texture: the image is not the shape described - its width, height, layers, samples or levels differ");
    if (r) return r;
    return keep_texture(device, shape, native, &desc, out);
}

/* ---- Shared with another program ---------------------------------------- */

/* The description of a picture that can be shared, resolved, as an outside
 * texture's: it rests as one does, and is sampled where its usage says so. */
static fx_rhi_result resolve_shared(fx_rhi_device *device, const fx_rhi_texture_desc *in, fx_rhi_outside_texture_desc *out, const char *call) {
    fx_rhi_texture_desc desc = *in;
    if (desc.data) return REFUSE_TEXTURE("a shared picture takes no data");
    if (desc.dimension != FX_RHI_D2) return REFUSE_TEXTURE("a shared picture is D2");
    if (desc.mip_levels > 1) return REFUSE_TEXTURE("a shared picture has one mip level");
    if (desc.samples > 1) return REFUSE_TEXTURE("a shared picture is not multisampled");
    if (!desc.usage) desc.usage = FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET;
    if (desc.usage & ~(uint32_t)(FX_RHI_USAGE_SAMPLED | FX_RHI_USAGE_RENDER_TARGET)) return REFUSE_TEXTURE("a shared picture is drawn into and sampled only");
    fx_rhi_result r = resolve_texture(device, &desc, call);
    if (r) return r;
    if (fx_rhi_format_describe(desc.format)->depth || fx_rhi_format_is_compressed(desc.format)) return REFUSE_TEXTURE("a shared picture is of colours, not compressed");
    *out = (fx_rhi_outside_texture_desc){.texture = desc, .state = desc.usage & FX_RHI_USAGE_SAMPLED ? FX_RHI_OUTSIDE_SAMPLED : FX_RHI_OUTSIDE_RENDER_TARGET};
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_create_shared_texture(fx_rhi_device *device, const fx_rhi_texture_desc *in, fx_rhi_texture *out, uintptr_t *handle) {
    out->bits = 0, *handle = 0;
    fx_rhi_outside_texture_desc desc;
    fx_rhi_result r = resolve_shared(device, in, &desc, "create_shared_texture");
    if (r) return r;
    if (!has(device, FX_RHI_FEATURE_MAKES_SHARED)) return FX_RHI_LACKS(device, "create_shared_texture: this device makes no pictures to share");
    void *native = NULL;
    uintptr_t made = 0;
    if ((r = fx_rhi__outcome(device, device->vt->create_shared_texture(device->impl, &desc.texture, &native, &made)))) return r;
    *handle = made;
    return keep_texture(device, &desc.texture, native, &desc, out);
}

fx_rhi_result fx_rhi_open_shared_texture(fx_rhi_device *device, uintptr_t handle, const fx_rhi_texture_desc *in, fx_rhi_texture *out) {
    out->bits = 0;
    if (!handle) return FX_RHI_REFUSE(device, "open_shared_texture: no handle");
    fx_rhi_outside_texture_desc desc;
    fx_rhi_result r = resolve_shared(device, in, &desc, "open_shared_texture");
    if (r) return r;
    if (!has(device, FX_RHI_FEATURE_OPENS_SHARED)) return FX_RHI_LACKS(device, "open_shared_texture: this device opens no shared pictures");
    void *native = NULL;
    r = fx_rhi__outcome(device, device->vt->open_shared_texture(device->impl, handle, &desc.texture, &native));
    if (r == FX_RHI_INVALID_ARGUMENT) return FX_RHI_REFUSE(device, "open_shared_texture: the picture is not one to share, or not of the shape described");
    if (r) return r;
    return keep_texture(device, &desc.texture, native, &desc, out);
}

static fx_rhi_result keep_shared_fence(fx_rhi_device *device, void *native, fx_rhi_shared_fence *out) {
    fx_rhi__shared_fence_entry entry = {.native = native};
    return keep(device, &device->shared_fences, &entry, device->vt->destroy_shared_fence, &out->bits);
}

fx_rhi_result fx_rhi_create_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence *out, uintptr_t *handle) {
    out->bits = 0;
    if (handle) *handle = 0;
    if (!has(device, FX_RHI_FEATURE_MAKES_SHARED)) return FX_RHI_LACKS(device, "create_shared_fence: this device makes no fences to share");
    void *native = NULL;
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_shared_fence(device->impl, &native, handle));
    return r ? r : keep_shared_fence(device, native, out);
}

fx_rhi_result fx_rhi_open_shared_fence(fx_rhi_device *device, uintptr_t handle, fx_rhi_shared_fence *out) {
    out->bits = 0;
    if (!handle) return FX_RHI_REFUSE(device, "open_shared_fence: no handle");
    if (!has(device, FX_RHI_FEATURE_OPENS_SHARED)) return FX_RHI_LACKS(device, "open_shared_fence: this device opens no shared fences");
    void *native = NULL;
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->open_shared_fence(device->impl, handle, &native));
    return r ? r : keep_shared_fence(device, native, out);
}

void fx_rhi_destroy_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence fence) {
    fx_rhi__shared_fence_entry *entry = fx_rhi__pool_remove(&device->shared_fences, fence.bits);
    if (entry) device->vt->destroy_shared_fence(device->impl, entry->native);
}

fx_rhi_result fx_rhi_signal_shared_fence(fx_rhi_device *device, fx_rhi_shared_fence fence, uint64_t value) {
    fx_rhi__shared_fence_entry *entry = fx_rhi__pool_get(&device->shared_fences, fence.bits);
    if (!entry) return FX_RHI_REFUSE(device, "signal_shared_fence: no such fence");
    if (value <= entry->signalled) return FX_RHI_REFUSE(device, "signal_shared_fence: a value is larger than the last");
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->signal_shared_fence(device->impl, entry->native, value));
    if (!r) entry->signalled = value;
    return r;
}

uint64_t fx_rhi_shared_fence_value(fx_rhi_device *device, fx_rhi_shared_fence fence) {
    fx_rhi__shared_fence_entry *entry = fx_rhi__pool_get(&device->shared_fences, fence.bits);
    return entry ? device->vt->shared_fence_value(device->impl, entry->native) : 0;
}

void fx_rhi_destroy_texture(fx_rhi_device *device, fx_rhi_texture texture) {
    fx_rhi_texture_entry *entry = fx_rhi__pool_remove(&device->textures, texture.bits);
    if (entry) device->vt->destroy_texture(device->impl, entry->native);
}

fx_rhi_result fx_rhi_write_texture(fx_rhi_device *device, fx_rhi_texture texture, const fx_rhi_texture_region *region,
                                   const void *bytes, size_t size, size_t row_pitch, size_t slice_pitch) {
    fx_rhi_texture_entry *entry = fx_rhi__pool_get(&device->textures, texture.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    const fx_rhi_format_info *f = fx_rhi_format_describe(entry->format);
    if (f->depth) return FX_RHI_REFUSE(device, "write_texture: a depth texture cannot be filled from memory");
    if (entry->samples != 1) return FX_RHI_REFUSE(device, "write_texture: a multisampled texture cannot be filled from memory");

    static const fx_rhi_texture_region all;
    fx_rhi_texture_region box = region ? *region : all;
    if (box.mip >= entry->mip_levels) return FX_RHI_REFUSE(device, "write_texture: a mip level the texture does not have");
    uint32_t width = fx_rhi_mip_extent(entry->width, box.mip), height = fx_rhi_mip_extent(entry->height, box.mip);
    uint32_t slices = fx_rhi_texture_slices(entry, box.mip);
    if (box.x >= width || box.y >= height || box.z >= slices) return FX_RHI_REFUSE(device, "write_texture: the region starts outside the level");
    if (!box.width) box.width = width - box.x;
    if (!box.height) box.height = height - box.y;
    if (!box.depth) box.depth = slices - box.z;
    if (box.width > width - box.x || box.height > height - box.y || box.depth > slices - box.z)
        return FX_RHI_REFUSE(device, "write_texture: the region reaches past the level");

    /* A compressed format is written in whole blocks: a box that starts inside
     * one, or stops inside one short of the edge, has no bytes to say. */
    if (f->block_width > 1 && (box.x % f->block_width || box.y % f->block_height ||
                               (box.width % f->block_width && box.x + box.width != width) ||
                               (box.height % f->block_height && box.y + box.height != height)))
        return FX_RHI_REFUSE(device, "write_texture: a region of a compressed texture must be whole blocks");

    size_t tight = fx_rhi_format_row_bytes(entry->format, box.width);
    size_t pitch = row_pitch ? row_pitch : tight;
    if (pitch < tight) return FX_RHI_REFUSE(device, "write_texture: a row pitch narrower than a row");
    size_t rows = fx_rhi_format_row_count(entry->format, box.height);
    size_t slice = slice_pitch ? slice_pitch : pitch * rows;
    if (box.depth > 1 && slice < pitch * rows) return FX_RHI_REFUSE(device, "write_texture: a slice pitch smaller than a slice");
    if (size < slice * (box.depth - 1) + pitch * (rows - 1) + tight) return FX_RHI_REFUSE(device, "write_texture: fewer bytes than the region needs");
    return fx_rhi__outcome(device, device->vt->write_texture(device->impl, entry->native, entry, &box, bytes, pitch, slice));
}

fx_rhi_result fx_rhi_read_texture(fx_rhi_device *device, fx_rhi_texture texture, const fx_rhi_subresource *sub, void *out, size_t capacity) {
    fx_rhi_texture_entry *entry = fx_rhi__pool_get(&device->textures, texture.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    fx_rhi_subresource at = {0, 0};
    if (sub) at = *sub;
    const fx_rhi_format_info *f = fx_rhi_format_describe(entry->format);
    if (f->depth) return FX_RHI_REFUSE(device, "read_texture: a depth texture cannot be read as colour");
    if (f->block_width > 1) return FX_RHI_REFUSE(device, "read_texture: a compressed texture cannot be read as colour");
    if (entry->samples != 1) return FX_RHI_REFUSE(device, "read_texture: a multisampled texture cannot be read - resolve it first");
    if (at.mip >= entry->mip_levels) return FX_RHI_REFUSE(device, "read_texture: a mip level the texture does not have");
    if (at.layer >= fx_rhi_texture_slices(entry, at.mip)) return FX_RHI_REFUSE(device, "read_texture: a layer, face or slice the texture does not have");
    if (capacity < (size_t)fx_rhi_mip_extent(entry->width, at.mip) * fx_rhi_mip_extent(entry->height, at.mip) * 4)
        return FX_RHI_REFUSE(device, "read_texture: out holds fewer than width * height * 4 bytes");
    return fx_rhi__outcome(device, device->vt->read_texture(device->impl, entry->native, entry, at, out));
}

fx_rhi_result fx_rhi_texture_info_of(fx_rhi_device *device, fx_rhi_texture texture, fx_rhi_texture_info *out) {
    fx_rhi_texture_entry *e = fx_rhi__pool_get(&device->textures, texture.bits);
    if (!e) return FX_RHI_INVALID_HANDLE;
    fx_rhi_texture_info info = {e->dimension, e->width, e->height, e->depth_or_layers, e->mip_levels, e->samples, e->format, e->usage};
    *out = info;
    return FX_RHI_OK;
}

uintptr_t fx_rhi_texture_native(fx_rhi_device *device, fx_rhi_texture texture) {
    fx_rhi_texture_entry *entry = fx_rhi__pool_get(&device->textures, texture.bits);
    return entry && device->vt->texture_native ? device->vt->texture_native(device->impl, entry->native) : 0;
}

/* ---- Samplers, shaders, pipelines --------------------------------------- */

fx_rhi_result fx_rhi_create_sampler(fx_rhi_device *device, const fx_rhi_sampler_desc *in, fx_rhi_sampler *out) {
    out->bits = 0;
    fx_rhi_sampler_desc desc = *in;
    uint32_t features = device->caps.features;
    if (desc.lod_min == 0 && desc.lod_max == 0) desc.lod_max = 1000;
    if (desc.lod_min > desc.lod_max) return FX_RHI_REFUSE(device, "create_sampler: lod_min above lod_max");
    bool border = desc.wrap_u == FX_RHI_BORDER || desc.wrap_v == FX_RHI_BORDER || desc.wrap_w == FX_RHI_BORDER;
    if (border && !(features & FX_RHI_FEATURE_SAMPLER_BORDER)) return FX_RHI_LACKS(device, "create_sampler: this device has no border wrap");
    if (desc.lod_bias != 0 && !(features & FX_RHI_FEATURE_SAMPLER_LOD_BIAS)) return FX_RHI_LACKS(device, "create_sampler: this device has no sampler lod bias");
    /* More taps than the hardware has is not an error, just the most it has. */
    uint32_t most = device->caps.limits.max_anisotropy ? device->caps.limits.max_anisotropy : 1;
    if (desc.max_anisotropy < 1) desc.max_anisotropy = 1;
    if (desc.max_anisotropy > most) desc.max_anisotropy = most;
    fx_rhi__native entry;
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_sampler(device->impl, &desc, &entry.native));
    return r ? r : keep(device, &device->samplers, &entry, device->vt->destroy_sampler, &out->bits);
}

void fx_rhi_destroy_sampler(fx_rhi_device *device, fx_rhi_sampler sampler) {
    fx_rhi__native *entry = fx_rhi__pool_remove(&device->samplers, sampler.bits);
    if (entry) device->vt->destroy_sampler(device->impl, entry->native);
}

static uint32_t stage_bits(const void *vertex, const void *fragment, const void *compute, const void *task, const void *mesh) {
    return (vertex ? FX_RHI_STAGE_VERTEX : 0u) | (fragment ? FX_RHI_STAGE_FRAGMENT : 0u) | (compute ? FX_RHI_STAGE_COMPUTE : 0u) |
           (task ? FX_RHI_STAGE_TASK : 0u) | (mesh ? FX_RHI_STAGE_MESH : 0u);
}

uint32_t fx_rhi_shader_stages(const fx_rhi_shader_desc *d) {
    const fx_rhi_shader_source *sources[] = {&d->glsl, &d->glsl_es, &d->hlsl};
    uint32_t stages = stage_bits(d->spirv.vertex, d->spirv.fragment, d->spirv.compute, d->spirv.task, d->spirv.mesh) |
                      stage_bits(d->dxil.vertex, d->dxil.fragment, d->dxil.compute, d->dxil.task, d->dxil.mesh);
    for (size_t i = 0; i < sizeof sources / sizeof sources[0]; i++)
        stages |= stage_bits(sources[i]->vertex, sources[i]->fragment, sources[i]->compute, sources[i]->task, sources[i]->mesh);
    return stages;
}

fx_rhi_result fx_rhi_create_shader(fx_rhi_device *device, const fx_rhi_shader_desc *desc, fx_rhi_shader *out) {
    out->bits = 0;
    uint32_t stages = fx_rhi_shader_stages(desc);
    if ((stages & FX_RHI_STAGE_COMPUTE) && stages != FX_RHI_STAGE_COMPUTE) return FX_RHI_REFUSE(device, "create_shader: a compute stage is a shader alone");
    if ((stages & FX_RHI_STAGE_MESH) && (stages & FX_RHI_STAGE_VERTEX)) return FX_RHI_REFUSE(device, "create_shader: a mesh stage takes the vertex stage's place");
    if ((stages & FX_RHI_STAGE_TASK) && !(stages & FX_RHI_STAGE_MESH)) return FX_RHI_REFUSE(device, "create_shader: a task stage feeds a mesh stage");
    if ((stages & FX_RHI_STAGE_COMPUTE) && !has(device, FX_RHI_FEATURE_COMPUTE)) return FX_RHI_LACKS(device, "create_shader: this device has no compute");
    if ((stages & FX_RHI_STAGE_MESH) && !has(device, FX_RHI_FEATURE_MESH_SHADERS)) return FX_RHI_LACKS(device, "create_shader: this device has no mesh shaders");
    fx_rhi__clear_log(device);
    fx_rhi__shader_entry entry = {NULL, stages};
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_shader(device->impl, desc, &device->log, &entry.native));
    return r ? r : keep(device, &device->shaders, &entry, device->vt->destroy_shader, &out->bits);
}

void fx_rhi_destroy_shader(fx_rhi_device *device, fx_rhi_shader shader) {
    fx_rhi__shader_entry *entry = fx_rhi__pool_remove(&device->shaders, shader.bits);
    if (entry) device->vt->destroy_shader(device->impl, entry->native);
}

/* A description looked over, its defaults filled in, and what is kept of its pipeline but the native one. */
static fx_rhi_result check_pipeline(fx_rhi_device *device, fx_rhi_pipeline_desc *out, void **shader_native, fx_rhi_pipeline_entry *entry) {
    fx_rhi_pipeline_desc desc = *out;
    fx_rhi__shader_entry *shader = fx_rhi__pool_get(&device->shaders, desc.shader.bits);
    if (!shader) return FX_RHI_INVALID_HANDLE;
    if (!desc.samples) desc.samples = 1;
    if (shader->stages & FX_RHI_STAGE_COMPUTE) return FX_RHI_REFUSE(device, "create_pipeline: a compute shader's pipeline is made by create_compute_pipeline");
    if (shader->stages & FX_RHI_STAGE_MESH) {
        if (desc.attribute_count || desc.buffer_count) return FX_RHI_REFUSE(device, "create_pipeline: a mesh stage reads no vertex buffers");
        if (desc.topology != FX_RHI_TRIANGLES) return FX_RHI_REFUSE(device, "create_pipeline: a mesh stage draws triangles");
    }
    uint32_t slots = 0;
    for (uint32_t i = 0; i < desc.attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &desc.attributes[i];
        if (a->buffer >= desc.buffer_count) return FX_RHI_REFUSE(device, "create_pipeline: an attribute reads a buffer slot the pipeline has not got");
        if (a->offset + fx_rhi_vertex_format_size(a->format) > desc.buffers[a->buffer].stride)
            return FX_RHI_REFUSE(device, "create_pipeline: an attribute reaches past its vertex stride");
        if (a->buffer + 1 > slots) slots = a->buffer + 1;
    }
    uint32_t colors = 0;
    while (colors < FX_RHI_MAX_COLOR_ATTACHMENTS && desc.color_formats[colors] != FX_RHI_FORMAT_NONE) {
        if ((unsigned)desc.color_formats[colors] >= FX_RHI_FORMAT_COUNT) return FX_RHI_REFUSE(device, "create_pipeline: no such colour format");
        if (fx_rhi_format_describe(desc.color_formats[colors])->depth) return FX_RHI_REFUSE(device, "create_pipeline: a colour format is a depth format");
        colors++;
    }
    for (uint32_t i = colors; i < FX_RHI_MAX_COLOR_ATTACHMENTS; i++)
        if (desc.color_formats[i] != FX_RHI_FORMAT_NONE) return FX_RHI_REFUSE(device, "create_pipeline: a colour format after a NONE");
    if (desc.depth_format != FX_RHI_FORMAT_NONE &&
        ((unsigned)desc.depth_format >= FX_RHI_FORMAT_COUNT || !fx_rhi_format_describe(desc.depth_format)->depth))
        return FX_RHI_REFUSE(device, "create_pipeline: depth_format is not a depth format");
    if (!colors && desc.depth_format == FX_RHI_FORMAT_NONE) return FX_RHI_REFUSE(device, "create_pipeline: a pipeline that draws into nothing");
    if (desc.samples & (desc.samples - 1)) return FX_RHI_REFUSE(device, "create_pipeline: samples must be a power of two");
    if (desc.depth.compare == FX_RHI_COMPARE_DEFAULT) desc.depth.compare = FX_RHI_LESS;

    memset(entry, 0, sizeof *entry);
    entry->stages = shader->stages;
    entry->topology = desc.topology;
    entry->buffer_slots = slots;
    entry->color_count = colors;
    memcpy(entry->color_formats, desc.color_formats, sizeof entry->color_formats);
    entry->depth_format = desc.depth_format;
    entry->samples = desc.samples;
    *shader_native = shader->native;
    *out = desc;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_create_pipeline(fx_rhi_device *device, const fx_rhi_pipeline_desc *in, fx_rhi_pipeline *out) {
    out->bits = 0;
    fx_rhi_pipeline_desc desc = *in;
    void *shader;
    fx_rhi_pipeline_entry entry;
    fx_rhi_result r = check_pipeline(device, &desc, &shader, &entry);
    if (r) return r;
    fx_rhi__clear_log(device);
    if ((r = fx_rhi__outcome(device, device->vt->create_pipeline(device->impl, &desc, shader, &device->log, &entry.native)))) return r;
    return keep(device, &device->pipelines, &entry, device->vt->destroy_pipeline, &out->bits);
}

/* ---- Pipelines made on another thread ----------------------------------- */

enum { WORK_LOG = 512 };

/* What the backend reads is copied: the caller's is gone by then. */
struct fx_rhi_pipeline_work {
    const fx_rhi_backend_vtable *vt;
    void *impl, *shader;
    fx_rhi_pipeline_desc desc;
    fx_rhi_compute_pipeline_desc compute; /* in its place, where the shader is one */
    fx_rhi_vertex_attribute *attributes;
    fx_rhi_vertex_buffer_layout *buffers;
    fx_rhi_pipeline_entry entry;
    fx_rhi_result result;
    bool done;
    fx_rhi_log log;
    char log_text[WORK_LOG];
};

static void free_work(fx_rhi_pipeline_work *work) {
    free(work->attributes);
    free(work->buffers);
    free(work);
}

static bool copy_array(void **out, const void *from, size_t count, size_t size) {
    if (!count) return true;
    if ((*out = malloc(count * size))) memcpy(*out, from, count * size);
    return *out != NULL;
}

static fx_rhi_pipeline_work *new_work(const fx_rhi_device *device) {
    fx_rhi_pipeline_work *work = calloc(1, sizeof *work);
    if (!work) return NULL;
    work->vt = device->vt, work->impl = device->impl;
    work->log = (fx_rhi_log){work->log_text, 0, sizeof work->log_text};
    return work;
}

fx_rhi_result fx_rhi_begin_pipeline(fx_rhi_device *device, const fx_rhi_pipeline_desc *in, fx_rhi_pipeline_work **out) {
    *out = NULL;
    fx_rhi_pipeline_work *work = new_work(device);
    if (!work) return FX_RHI_OUT_OF_MEMORY;
    work->desc = *in;
    fx_rhi_result r = check_pipeline(device, &work->desc, &work->shader, &work->entry);
    if (!r && !device->vt->pipelines_on_any_thread) fx_rhi_make_pipeline(work);
    else if (!r) {
        if (copy_array((void **)&work->attributes, in->attributes, in->attribute_count, sizeof *in->attributes) &&
            copy_array((void **)&work->buffers, in->buffers, in->buffer_count, sizeof *in->buffers)) {
            work->desc.attributes = work->attributes, work->desc.buffers = work->buffers;
            work->desc.uniform_blocks = work->desc.textures = NULL, work->desc.label = NULL;
            work->desc.uniform_block_count = work->desc.texture_count = 0;
        } else r = FX_RHI_OUT_OF_MEMORY;
    }
    if (r) free_work(work);
    else *out = work;
    return r;
}

static fx_rhi_result check_compute_pipeline(fx_rhi_device *device, const fx_rhi_compute_pipeline_desc *desc, void **shader, fx_rhi_pipeline_entry *entry) {
    if (!has(device, FX_RHI_FEATURE_COMPUTE)) return FX_RHI_LACKS(device, "create_compute_pipeline: this device has no compute");
    fx_rhi__shader_entry *from = fx_rhi__pool_get(&device->shaders, desc->shader.bits);
    if (!from) return FX_RHI_INVALID_HANDLE;
    if (!(from->stages & FX_RHI_STAGE_COMPUTE)) return FX_RHI_REFUSE(device, "create_compute_pipeline: the shader has no compute stage");
    *shader = from->native;
    entry->stages = FX_RHI_STAGE_COMPUTE;
    entry->samples = 1;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_begin_compute_pipeline(fx_rhi_device *device, const fx_rhi_compute_pipeline_desc *in, fx_rhi_pipeline_work **out) {
    *out = NULL;
    fx_rhi_pipeline_work *work = new_work(device);
    if (!work) return FX_RHI_OUT_OF_MEMORY;
    work->compute.shader = in->shader;
    fx_rhi_result r = check_compute_pipeline(device, in, &work->shader, &work->entry);
    if (r) free_work(work);
    else {
        if (!device->vt->pipelines_on_any_thread) fx_rhi_make_pipeline(work);
        *out = work;
    }
    return r;
}

void fx_rhi_make_pipeline(fx_rhi_pipeline_work *work) {
    if (work->done) return;
    if (work->compute.shader.bits) work->result = work->vt->create_compute_pipeline(work->impl, &work->compute, work->shader, &work->log, &work->entry.native);
    else work->result = work->vt->create_pipeline(work->impl, &work->desc, work->shader, &work->log, &work->entry.native);
    work->done = true;
}

fx_rhi_result fx_rhi_finish_pipeline(fx_rhi_device *device, fx_rhi_pipeline_work *work, fx_rhi_pipeline *out) {
    out->bits = 0;
    fx_rhi_make_pipeline(work);
    fx_rhi__clear_log(device);
    fx_rhi_result r = fx_rhi__outcome(device, work->result);
    if (r) fx_rhi_log_print(&device->log, "%s", work->log_text);
    else r = keep(device, &device->pipelines, &work->entry, device->vt->destroy_pipeline, &out->bits);
    free_work(work);
    return r;
}

fx_rhi_result fx_rhi_create_compute_pipeline(fx_rhi_device *device, const fx_rhi_compute_pipeline_desc *desc, fx_rhi_pipeline *out) {
    out->bits = 0;
    void *shader;
    fx_rhi_pipeline_entry entry = {0};
    fx_rhi_result r = check_compute_pipeline(device, desc, &shader, &entry);
    if (r) return r;
    fx_rhi__clear_log(device);
    r = fx_rhi__outcome(device, device->vt->create_compute_pipeline(device->impl, desc, shader, &device->log, &entry.native));
    return r ? r : keep(device, &device->pipelines, &entry, device->vt->destroy_pipeline, &out->bits);
}

void fx_rhi_destroy_pipeline(fx_rhi_device *device, fx_rhi_pipeline pipeline) {
    fx_rhi_pipeline_entry *entry = fx_rhi__pool_remove(&device->pipelines, pipeline.bits);
    if (entry) device->vt->destroy_pipeline(device->impl, entry->native);
}

/* ---- Bindless tables ---------------------------------------------------- */

fx_rhi_result fx_rhi_create_bindless(fx_rhi_device *device, const fx_rhi_bindless_desc *desc, fx_rhi_bindless *out) {
    out->bits = 0;
    if (!has(device, FX_RHI_FEATURE_BINDLESS)) return FX_RHI_LACKS(device, "create_bindless: this device has no bindless tables");
    if (!desc->textures && !desc->samplers) return FX_RHI_REFUSE(device, "create_bindless: a table of nothing");
    if (desc->textures > device->caps.limits.max_bindless_textures) return FX_RHI_REFUSE(device, "create_bindless: more textures than the device's max_bindless_textures");
    if (desc->samplers > device->caps.limits.max_bindless_samplers) return FX_RHI_REFUSE(device, "create_bindless: more samplers than the device's max_bindless_samplers");
    fx_rhi_bindless_entry entry = {NULL, desc->textures, desc->samplers};
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_bindless(device->impl, desc, &entry.native));
    return r ? r : keep(device, &device->bindless, &entry, device->vt->destroy_bindless, &out->bits);
}

void fx_rhi_destroy_bindless(fx_rhi_device *device, fx_rhi_bindless table) {
    fx_rhi_bindless_entry *entry = fx_rhi__pool_remove(&device->bindless, table.bits);
    if (entry) device->vt->destroy_bindless(device->impl, entry->native);
}

fx_rhi_result fx_rhi_bindless_texture(fx_rhi_device *device, fx_rhi_bindless table, uint32_t index, fx_rhi_texture texture) {
    fx_rhi_bindless_entry *entry = fx_rhi__pool_get(&device->bindless, table.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (index >= entry->textures) return FX_RHI_REFUSE(device, "bindless_texture: past the table's last texture");
    fx_rhi_texture_entry *t = NULL;
    if (texture.bits) {
        if (!(t = fx_rhi__pool_get(&device->textures, texture.bits))) return FX_RHI_INVALID_HANDLE;
        if (!(t->usage & FX_RHI_USAGE_SAMPLED)) return FX_RHI_REFUSE(device, "bindless_texture: the texture was not made with FX_RHI_USAGE_SAMPLED");
        if (fx_rhi__never_sampled(t))
            return FX_RHI_REFUSE(device, "bindless_texture: an outside texture handed back as a render target or for depth writes is never sampled");
    }
    return fx_rhi__outcome(device, device->vt->bindless_texture(device->impl, entry->native, index, t ? t->native : NULL));
}

fx_rhi_result fx_rhi_bindless_sampler(fx_rhi_device *device, fx_rhi_bindless table, uint32_t index, fx_rhi_sampler sampler) {
    fx_rhi_bindless_entry *entry = fx_rhi__pool_get(&device->bindless, table.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (index >= entry->samplers) return FX_RHI_REFUSE(device, "bindless_sampler: past the table's last sampler");
    fx_rhi__native *s = fx_rhi__pool_get(&device->samplers, sampler.bits);
    if (!s) return FX_RHI_INVALID_HANDLE;
    return fx_rhi__outcome(device, device->vt->bindless_sampler(device->impl, entry->native, index, s->native));
}

/* ---- Ray structures ----------------------------------------------------- */

fx_rhi_result fx_rhi_create_ray_mesh(fx_rhi_device *device, const fx_rhi_ray_mesh_desc *in, fx_rhi_ray_mesh *out) {
    enum { POSITION = 3 * sizeof(float), WORD = 4, MAX_RANGES = 1 << 24 };
    out->bits = 0;
    if (!has(device, FX_RHI_FEATURE_RAY_STRUCTURES)) return FX_RHI_LACKS(device, "create_ray_mesh: this device has no ray structures");
    fx_rhi_ray_mesh_desc desc = *in;
    if (!desc.vertex_stride) desc.vertex_stride = POSITION;
    if (!desc.ranges || !desc.range_count || desc.range_count > MAX_RANGES) return FX_RHI_REFUSE(device, "create_ray_mesh: a ray mesh has from one range to 2^24");
    if (desc.flags & ~(uint32_t)(FX_RHI_RAY_REFITTABLE | FX_RHI_RAY_FAST_BUILD | FX_RHI_RAY_COMPACTABLE)) return FX_RHI_REFUSE(device, "create_ray_mesh: no such flag");
    if ((unsigned)desc.index_format > FX_RHI_INDEX_U32) return FX_RHI_REFUSE(device, "create_ray_mesh: no such index format");
    if (desc.vertex_stride < POSITION || desc.vertex_stride % WORD)
        return FX_RHI_REFUSE(device, "create_ray_mesh: the vertex stride is a multiple of four that holds three floats");
    if (!desc.vertex_count) return FX_RHI_REFUSE(device, "create_ray_mesh: a ray mesh of no vertices");
    uint64_t indices = 0, end = 0;
    for (uint32_t i = 0; i < desc.range_count; i++) {
        const fx_rhi_ray_range *range = &desc.ranges[i];
        if (!range->index_count || range->index_count % 3) return FX_RHI_REFUSE(device, "create_ray_mesh: a range is whole triangles, three indices each, and one at least");
        if (range->first_vertex >= desc.vertex_count) return FX_RHI_REFUSE(device, "create_ray_mesh: a range's first_vertex is past the last vertex");
        indices += range->index_count;
        uint64_t last = (uint64_t)range->first_index + range->index_count;
        if (last > end) end = last;
    }
    if (end > UINT32_MAX || indices / 3 > FX_RHI_MAX_RAY_TRIANGLES) return FX_RHI_REFUSE(device, "create_ray_mesh: more than FX_RHI_MAX_RAY_TRIANGLES");
    fx_rhi_ray_mesh_entry entry = {.vertex_stride = desc.vertex_stride, .vertex_count = desc.vertex_count, .index_end = (uint32_t)end,
                                   .index_format = desc.index_format, .flags = desc.flags};
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_ray_mesh(device->impl, &desc, &entry.native));
    return r ? r : keep(device, &device->ray_meshes, &entry, device->vt->destroy_ray_mesh, &out->bits);
}

void fx_rhi_destroy_ray_mesh(fx_rhi_device *device, fx_rhi_ray_mesh mesh) {
    fx_rhi_ray_mesh_entry *entry = fx_rhi__pool_remove(&device->ray_meshes, mesh.bits);
    if (entry) device->vt->destroy_ray_mesh(device->impl, entry->native);
}

fx_rhi_result fx_rhi_create_ray_scene(fx_rhi_device *device, const fx_rhi_ray_scene_desc *desc, fx_rhi_ray_scene *out) {
    out->bits = 0;
    if (!has(device, FX_RHI_FEATURE_RAY_STRUCTURES)) return FX_RHI_LACKS(device, "create_ray_scene: this device has no ray structures");
    if (!desc->capacity || desc->capacity > FX_RHI_MAX_RAY_INSTANCES) return FX_RHI_REFUSE(device, "create_ray_scene: a capacity from one to FX_RHI_MAX_RAY_INSTANCES");
    if (desc->flags & ~(uint32_t)FX_RHI_RAY_FAST_BUILD) return FX_RHI_REFUSE(device, "create_ray_scene: a scene's flags are FX_RHI_RAY_FAST_BUILD or none");
    fx_rhi_ray_scene_entry entry = {.capacity = desc->capacity};
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_ray_scene(device->impl, desc, &entry.native));
    return r ? r : keep(device, &device->ray_scenes, &entry, device->vt->destroy_ray_scene, &out->bits);
}

void fx_rhi_destroy_ray_scene(fx_rhi_device *device, fx_rhi_ray_scene scene) {
    fx_rhi_ray_scene_entry *entry = fx_rhi__pool_remove(&device->ray_scenes, scene.bits);
    if (entry) device->vt->destroy_ray_scene(device->impl, entry->native);
}

fx_rhi_result fx_rhi_ray_mesh_info_of(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_ray_info *out) {
    fx_rhi_ray_mesh_entry *entry = fx_rhi__pool_get(&device->ray_meshes, mesh.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    device->vt->ray_mesh_info(device->impl, entry->native, out);
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_ray_scene_info_of(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_ray_info *out) {
    fx_rhi_ray_scene_entry *entry = fx_rhi__pool_get(&device->ray_scenes, scene.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    device->vt->ray_scene_info(device->impl, entry->native, out);
    return FX_RHI_OK;
}

/* ---- Surfaces ----------------------------------------------------------- */

static uint32_t color_spaces_of(fx_rhi_device *device, void *native) {
    uint32_t spaces = 1u << FX_RHI_COLOR_SPACE_SRGB;
    if (has(device, FX_RHI_FEATURE_HDR) && device->vt->color_spaces) spaces |= device->vt->color_spaces(device->impl, native);
    return spaces;
}

/* A colour space the surface's display takes, set; SRGB is where a surface starts. */
static fx_rhi_result change_color_space(fx_rhi_device *device, fx_rhi_surface_entry *entry, fx_rhi_color_space space) {
    if ((unsigned)space > FX_RHI_COLOR_SPACE_HDR10) return FX_RHI_REFUSE(device, "set_color_space: no such colour space");
    if (space == entry->color_space) return FX_RHI_OK;
    if (!(color_spaces_of(device, entry->native) & 1u << space)) return FX_RHI_LACKS(device, "set_color_space: the surface's display does not take that colour space now");
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->set_color_space(device->impl, entry->native, space));
    if (r == FX_RHI_OK) entry->color_space = space;
    else if (r == FX_RHI_UNSUPPORTED) entry->color_space = FX_RHI_COLOR_SPACE_SRGB; /* the backend went back to it */
    return r;
}

fx_rhi_result fx_rhi_create_surface(fx_rhi_device *device, const fx_rhi_surface_desc *in, fx_rhi_surface *out) {
    out->bits = 0;
    fx_rhi_surface_desc desc = *in;
    desc.color_space = FX_RHI_COLOR_SPACE_SRGB;
    if ((unsigned)in->color_space > FX_RHI_COLOR_SPACE_HDR10) return FX_RHI_REFUSE(device, "create_surface: no such colour space");
    fx_rhi_surface_entry entry = {0};
    fx_rhi_result r = fx_rhi__outcome(device, device->vt->create_surface(device->impl, &desc, &entry.native));
    if (r) return r;
    entry.present_mode = desc.present_mode;
    if (in->color_space != FX_RHI_COLOR_SPACE_SRGB && (r = change_color_space(device, &entry, in->color_space))) {
        device->vt->destroy_surface(device->impl, entry.native);
        return r;
    }
    return keep(device, &device->surfaces, &entry, device->vt->destroy_surface, &out->bits);
}

uint32_t fx_rhi_surface_color_spaces(fx_rhi_device *device, fx_rhi_surface surface) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    return entry ? color_spaces_of(device, entry->native) : 0;
}

fx_rhi_result fx_rhi_set_color_space(fx_rhi_device *device, fx_rhi_surface surface, fx_rhi_color_space space) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    return change_color_space(device, entry, space);
}

fx_rhi_format fx_rhi_surface_format(fx_rhi_device *device, fx_rhi_surface surface) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_FORMAT_NONE;
    return device->vt->surface_format ? device->vt->surface_format(device->impl, entry->native) : FX_RHI_RGBA8_UNORM;
}

void fx_rhi_destroy_surface(fx_rhi_device *device, fx_rhi_surface surface) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_remove(&device->surfaces, surface.bits);
    if (entry) device->vt->destroy_surface(device->impl, entry->native);
}

fx_rhi_result fx_rhi_resize_surface(fx_rhi_device *device, fx_rhi_surface surface, uint32_t width, uint32_t height) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    if (!width || !height) return FX_RHI_OK; /* minimised: nothing to resize to */
    fx_rhi_result r = device->vt->resize_surface(device->impl, entry->native, width, height);
    return fx_rhi__lost(device) ? FX_RHI_DEVICE_LOST : r; /* new buffers alone need no card */
}

fx_rhi_result fx_rhi_surface_size(fx_rhi_device *device, fx_rhi_surface surface, uint32_t *width, uint32_t *height) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    uint32_t size[2];
    device->vt->surface_size(device->impl, entry->native, size);
    *width = size[0];
    *height = size[1];
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_set_present_mode(fx_rhi_device *device, fx_rhi_surface surface, fx_rhi_present_mode mode) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    entry->present_mode = mode;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_present(fx_rhi_device *device, fx_rhi_surface surface) {
    fx_rhi_surface_entry *entry = fx_rhi__pool_get(&device->surfaces, surface.bits);
    if (!entry) return FX_RHI_INVALID_HANDLE;
    return fx_rhi__outcome(device, device->vt->present(device->impl, entry->native, entry->present_mode));
}
