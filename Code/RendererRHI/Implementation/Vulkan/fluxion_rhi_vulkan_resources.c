/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Buffers (on the card and copied into, or renamed in host memory; read
 * back where shaders write them), textures (their views, uploads, readback
 * and chains of levels), samplers, bindless tables, and what an unbound slot
 * reads. */
#include "fluxion_rhi_vulkan.h"

static const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

/* ---- Buffers ------------------------------------------------------------ */

/* Bytes copied in through the open recording, after whatever read it (or
 * wrote it, from a shader) and before whatever reads or writes it next. The
 * compute queue waits for the recording before it uses the buffer. */
static fx_rhi_result copy_local(vkr_device *d, vkr_buffer *b, size_t offset, const void *bytes, size_t size) {
    VkBuffer from;
    VkDeviceSize at;
    uint8_t *mapped;
    fx_rhi_result r = fx_rhi__vk_staging(d, size, &from, &at, &mapped);
    if (r) return r;
    fx_vk_copy_to_mapped(mapped, bytes, size);
    const vkr_masks *m = &d->masks[VKR_GRAPHICS];
    VkAccessFlags written = b->storage ? VK_ACCESS_SHADER_WRITE_BIT : 0;
    VkBufferMemoryBarrier around = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, written, VK_ACCESS_TRANSFER_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED,
                                    VK_QUEUE_FAMILY_IGNORED, b->current.buffer, offset, size};
    if (!fx_rhi__vk_idle(d, &b->current)) d->vk.cmdPipelineBarrier(d->cmd, m->reads, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &around, 0, NULL);
    VkBufferCopy copy = {at, offset, size};
    d->vk.cmdCopyBuffer(d->cmd, from, b->current.buffer, 1, &copy);
    around.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    around.dstAccessMask = m->read_access | written;
    d->vk.cmdPipelineBarrier(d->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, m->reads, 0, 0, NULL, 1, &around, 0, NULL);
    b->current.busy[VKR_GRAPHICS] = d->uploaded = vkr_serial(d);
    d->has_work = true;
    return FX_RHI_OK;
}

/* Written too often to stay on the card: into host memory for good. */
static fx_rhi_result unsettle(vkr_device *d, vkr_buffer *b) {
    vkr_version v;
    fx_rhi_result r = fx_rhi__vk_buffer(d, b->size, b->usage, host, 0, &v);
    if (r) return r;
    fx_vk_copy_to_mapped(v.mapped, b->shadow, b->written);
    fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = b->current});
    b->current = v;
    b->local = false;
    return FX_RHI_OK;
}

/* In place where the GPU is done with it; else into a version it is done
 * with, or a new one, which starts as the CPU copy. */
static fx_rhi_result write_version(vkr_device *d, vkr_buffer *b, size_t offset, size_t size) {
    if (fx_rhi__vk_idle(d, &b->current)) {
        fx_vk_copy_to_mapped(b->current.mapped + offset, b->shadow + offset, size);
        return FX_RHI_OK;
    }
    uint32_t i = 0;
    while (i < b->spare_count && !fx_rhi__vk_idle(d, &b->spare[i])) i++;
    vkr_version next;
    if (i < b->spare_count) {
        next = b->spare[i];
        b->spare[i] = b->current;
    } else {
        if (b->spare_count == b->spare_capacity) {
            uint32_t capacity = b->spare_capacity ? b->spare_capacity * 2 : 2;
            vkr_version *grown = realloc(b->spare, capacity * sizeof *grown);
            if (!grown) return FX_RHI_OUT_OF_MEMORY;
            b->spare = grown, b->spare_capacity = capacity;
        }
        fx_rhi_result r = fx_rhi__vk_buffer(d, b->size, b->usage, host, 0, &next);
        if (r) return r;
        b->spare[b->spare_count++] = b->current;
    }
    fx_vk_copy_to_mapped(next.mapped, b->shadow, b->written);
    b->current = next;
    return FX_RHI_OK;
}

static void release_buffer(vkr_device *d, vkr_buffer *b) {
    if (b->current.buffer) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = b->current});
    for (uint32_t i = 0; i < b->spare_count; i++) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = b->spare[i]});
    free(b->spare);
    free(b->shadow);
    free(b);
}

/* A mesh on the card (mapped where the card's memory is the CPU's); what is
 * rewritten often, and uniforms, in host memory; what shaders write on the
 * card always, copied into and out of. Whole words; uniform blocks whole
 * vec4s. A vertex buffer may stand in for an empty uniform slot and the
 * other way round. */
fx_rhi_result fx_rhi__vk_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native) {
    vkr_device *d = impl;
    static const VkBufferUsageFlags usages[] = {VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                                                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
    bool storage = desc->kind == FX_RHI_STORAGE_BUFFER || (desc->usage & FX_RHI_BUFFER_STORAGE);
    bool hosted = !storage && (desc->dynamic || desc->kind == FX_RHI_UNIFORM_BUFFER);
    size_t align = desc->kind == FX_RHI_UNIFORM_BUFFER ? 16 : 4, size = desc->size ? (desc->size + align - 1) & ~(align - 1) : align;
    vkr_buffer *b = calloc(1, sizeof *b);
    if (!b) return FX_RHI_OUT_OF_MEMORY;
    /* A storage buffer's bytes are the GPU's, read back from it, and it is
     * never renamed: it keeps no copy. */
    if (!storage && !(b->shadow = calloc(1, size))) return free(b), FX_RHI_OUT_OF_MEMORY;
    b->size = size, b->storage = storage;
    static const VkBufferUsageFlags for_rays = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    b->usage = usages[desc->kind] | (storage ? VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0) |
               (desc->usage & FX_RHI_BUFFER_INDIRECT ? VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT : 0) | (hosted ? 0 : VK_BUFFER_USAGE_TRANSFER_DST_BIT) |
               (desc->usage & FX_RHI_BUFFER_RAYS ? for_rays : 0);
    size_t initial = desc->data ? (desc->data_size < size ? desc->data_size : size) : 0;
    if (initial && b->shadow) memcpy(b->shadow, desc->data, initial);
    b->written = initial;
    fx_rhi_result r;
    if (hosted || (d->unified && !storage)) {
        r = fx_rhi__vk_buffer(d, size, b->usage, host, hosted ? 0 : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &b->current);
        if (!r && initial) fx_vk_copy_to_mapped(b->current.mapped, b->shadow, initial);
    } else {
        r = fx_rhi__vk_buffer(d, size, b->usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &b->current);
        b->local = true;
        if (!r && initial) r = copy_local(d, b, 0, desc->data, initial);
    }
    if (r) {
        release_buffer(d, b);
        return r;
    }
    *native = b;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_buffer(void *impl, void *native) { release_buffer(impl, native); }

fx_rhi_result fx_rhi__vk_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size) {
    vkr_device *d = impl;
    vkr_buffer *b = native;
    if (b->shadow) memcpy(b->shadow + offset, bytes, size);
    if (offset + size > b->written) b->written = offset + size;
    if (!b->local) return write_version(d, b, offset, size);
    return b->storage || ++b->rewrites < VKR_RESTLESS ? copy_local(d, b, offset, bytes, size) : unsettle(d, b);
}

/* Bytes only the CPU wrote are its own copy's; what shaders write is copied
 * into the landing buffer behind everything submitted to either queue, and
 * waited for. */
fx_rhi_result fx_rhi__vk_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size) {
    vkr_device *d = impl;
    vkr_buffer *b = native;
    if (!b->storage) {
        memcpy(out, b->shadow + offset, size);
        return FX_RHI_OK;
    }
    fx_rhi_result r;
    if ((r = fx_rhi__vk_land(d, size)) || (r = fx_rhi__vk_ensure(d))) return r;
    const vkr_masks *m = &d->masks[VKR_GRAPHICS];
    fx_rhi__vk_memory_barrier(d, m->shaders, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy copy = {offset, 0, size};
    d->vk.cmdCopyBuffer(d->cmd, b->current.buffer, d->landing.buffer, 1, &copy);
    fx_rhi__vk_memory_barrier(d, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    b->current.busy[VKR_GRAPHICS] = vkr_serial(d);
    fx_rhi__vk_poll(d);
    d->wait_compute = d->compute.submitted;
    r = fx_rhi__vk_finish(d);
    d->wait_compute = 0;
    if (r || (r = fx_rhi__vk_wait_for(d, d->submitted))) return r;
    memcpy(out, d->landing.mapped, size);
    return FX_RHI_OK;
}

/* Copied as read_buffer copies, into a landing buffer of its own that is busy until the recording handed over now is
 * done, and not waited for. */
fx_rhi_result fx_rhi__vk_read_later(void *impl, void *native, size_t offset, size_t size, void **out) {
    vkr_device *d = impl;
    vkr_buffer *b = native;
    vkr_version *landing = calloc(1, sizeof *landing);
    if (!landing) return FX_RHI_OUT_OF_MEMORY;
    VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    fx_rhi_result r = fx_rhi__vk_buffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, landing);
    if (r || (r = fx_rhi__vk_ensure(d))) {
        if (landing->buffer) fx_rhi__vk_free_version(d, landing);
        free(landing);
        return r;
    }
    const vkr_masks *m = &d->masks[VKR_GRAPHICS];
    fx_rhi__vk_memory_barrier(d, m->shaders, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy copy = {offset, 0, size};
    d->vk.cmdCopyBuffer(d->cmd, b->current.buffer, landing->buffer, 1, &copy);
    fx_rhi__vk_memory_barrier(d, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    b->current.busy[VKR_GRAPHICS] = landing->busy[VKR_GRAPHICS] = vkr_serial(d);
    fx_rhi__vk_poll(d);
    d->wait_compute = d->compute.submitted;
    r = fx_rhi__vk_finish(d);
    d->wait_compute = 0;
    if (r) {
        fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = *landing});
        free(landing);
        return r;
    }
    *out = landing;
    return FX_RHI_OK;
}

bool fx_rhi__vk_take_later(void *impl, void *pending, void *out, size_t size) {
    vkr_device *d = impl;
    vkr_version *landing = pending;
    if (!fx_rhi__vk_idle(d, landing) || d->lost) return false; /* a lost device's fences pass, whatever was copied */
    memcpy(out, landing->mapped, size);
    fx_rhi__vk_free_version(d, landing);
    free(landing);
    return true;
}

void fx_rhi__vk_drop_later(void *impl, void *pending) {
    vkr_version *landing = pending;
    fx_rhi__vk_bury(impl, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = *landing});
    free(landing);
}

/* ---- Textures ----------------------------------------------------------- */

static VkImageAspectFlags aspect_of(fx_rhi_format format) {
    const fx_rhi_format_info *info = fx_rhi_format_describe(format);
    return !info->depth ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT | (info->stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
}

static fx_rhi_result make_view(vkr_device *d, const vkr_texture *t, VkImageViewType type, VkImageSubresourceRange range, VkImageView *out) {
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, t->image, type, t->vk_format, {0}, range};
    return fx_rhi__vk_result(d->vk.createImageView(d->device, &vi, NULL, out));
}

/* A level as a shader writes it: every layer of it, or the whole of a
 * volume's level; made the first time and kept. */
fx_rhi_result fx_rhi__vk_storage_view(vkr_device *d, vkr_texture *t, uint32_t mip, VkImageView *out) {
    if (t->storage_views[mip]) return *out = t->storage_views[mip], FX_RHI_OK;
    VkImageViewType type = t->volume ? VK_IMAGE_VIEW_TYPE_3D : t->layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    fx_rhi_result r = make_view(d, t, type, vkr_range(t->aspect, mip, 1, 0, t->layers), &t->storage_views[mip]);
    *out = t->storage_views[mip];
    return r;
}

/* A level of a layer (a volume's slice, through a 2D view of the 3D image)
 * as a pass draws into it: the texture's own view where that is all it has,
 * else made the first time and kept. */
fx_rhi_result fx_rhi__vk_target_view(vkr_device *d, vkr_texture *t, uint32_t mip, uint32_t layer, VkImageView *out) {
    if (!t->volume && t->layers == 1 && t->mip_levels == 1) return *out = t->view, FX_RHI_OK;
    for (uint32_t i = 0; i < t->target_count; i++)
        if (t->targets[i].mip == mip && t->targets[i].layer == layer) return *out = t->targets[i].view, FX_RHI_OK;
    if (t->target_count == t->target_capacity) {
        uint32_t capacity = t->target_capacity ? t->target_capacity * 2 : 4;
        vkr_target *grown = realloc(t->targets, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        t->targets = grown, t->target_capacity = capacity;
    }
    fx_rhi_result r = make_view(d, t, VK_IMAGE_VIEW_TYPE_2D, vkr_range(t->aspect, mip, 1, layer, 1), out);
    if (!r) t->targets[t->target_count++] = (vkr_target){mip, layer, *out};
    return r;
}

void fx_rhi__vk_free_texture(vkr_device *d, vkr_texture *t) {
    fx_rhi__ffx_forget(d->upscaler, t->history);
    for (uint32_t i = 0; i < t->target_count; i++) d->vk.destroyImageView(d->device, t->targets[i].view, NULL);
    for (uint32_t i = 0; t->storage_views && i < t->mip_levels; i++)
        if (t->storage_views[i]) d->vk.destroyImageView(d->device, t->storage_views[i], NULL);
    free(t->storage_views);
    if (t->read_view != t->view) d->vk.destroyImageView(d->device, t->read_view, NULL);
    if (t->view) d->vk.destroyImageView(d->device, t->view, NULL);
    if (t->image && (!t->outside || t->opened)) d->vk.destroyImage(d->device, t->image, NULL);
    if (t->memory) d->vk.freeMemory(d->device, t->memory, NULL);
    free(t->targets);
    free(t);
}

/* Its views go once the GPU is done with them. An outside texture comes off
 * the outside list at once, so no submit hands it back any more, and its
 * image is its owner's, who may destroy it as soon as this returns: what is
 * recorded is handed to the queue first and both queues are waited for, so
 * nothing still in flight uses the image. */
void fx_rhi__vk_destroy_texture(void *impl, void *native) {
    vkr_device *d = impl;
    vkr_texture *t = native;
    if (t->outside) {
        for (uint32_t i = 0; i < d->outside_count; i++)
            if (d->outside[i] == t) {
                d->outside[i] = d->outside[--d->outside_count];
                break;
            }
        fx_rhi__vk_flush(d);
        fx_rhi__vk_wait_for(d, d->submitted);
        fx_rhi__vk_wait_compute(d, d->compute.submitted);
    }
    fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_TEXTURE, .u.texture = t});
}

/* The part of a texture a level of the region covers: its layers, or the
 * whole of a volume's level. */
static VkImageSubresourceRange level_range(const vkr_texture *t, uint32_t mip, uint32_t z, uint32_t depth) {
    return t->volume ? vkr_range(t->aspect, mip, 1, 0, 1) : vkr_range(t->aspect, mip, 1, z, depth);
}

/* Rows packed tight into staging, one copy for every layer or slice. */
static fx_rhi_result write_region(vkr_device *d, vkr_texture *t, const fx_rhi_texture_region *g, const uint8_t *bytes, size_t row_pitch,
                                  size_t slice_pitch) {
    size_t row_bytes = fx_rhi_format_row_bytes(t->format, g->width);
    uint32_t rows = fx_rhi_format_row_count(t->format, g->height), depth = g->depth ? g->depth : 1;
    size_t slice = row_bytes * rows;
    VkBuffer from;
    VkDeviceSize at;
    uint8_t *mapped;
    fx_rhi_result r = fx_rhi__vk_staging(d, slice * depth, &from, &at, &mapped);
    if (r) return r;
    if (row_pitch == row_bytes && slice_pitch == slice) fx_vk_copy_to_mapped(mapped, bytes, slice * depth);
    else
        for (uint32_t z = 0; z < depth; z++)
            for (uint32_t y = 0; y < rows; y++) memcpy(mapped + z * slice + y * row_bytes, bytes + z * slice_pitch + y * row_pitch, row_bytes);
    VkImageSubresourceRange range = level_range(t, g->mip, g->z, depth);
    vkr_barriers b = {0};
    fx_rhi__vk_move(&b, t->image, range, t->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, false);
    fx_rhi__vk_barrier(d, &b);
    VkBufferImageCopy copy = {
        at, 0, 0, {t->aspect, g->mip, range.baseArrayLayer, range.layerCount}, {(int32_t)g->x, (int32_t)g->y, t->volume ? (int32_t)g->z : 0},
        {g->width, g->height, t->volume ? depth : 1},
    };
    d->vk.cmdCopyBufferToImage(d->cmd, from, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    fx_rhi__vk_move(&b, t->image, range, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t->layout, false);
    fx_rhi__vk_barrier(d, &b);
    d->has_work = true;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region, const void *bytes,
                                       size_t row_pitch, size_t slice_pitch) {
    (void)entry;
    vkr_texture *t = native;
    if (t->is_depth || t->samples > 1) return FX_RHI_UNSUPPORTED;
    return write_region(impl, t, region, bytes, row_pitch, slice_pitch);
}

/* Waiting where shaders read it, every level of it: a multisampled one where
 * colour is written, an unread depth one where depth is. */
/* The image, its memory, which takes the driver long, and its views: on any thread, as nothing of the device's own is
 * written. */
fx_rhi_result fx_rhi__vk_allocate_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    vkr_device *d = impl;
    VkFormat format = fx_rhi__vk_format(desc->format);
    if (!format || !(d->caps.formats[desc->format].dimensions >> desc->dimension & 1)) return FX_RHI_UNSUPPORTED;
    bool depth = fx_rhi_format_describe(desc->format)->depth, sampled = desc->usage & FX_RHI_USAGE_SAMPLED,
         drawn = desc->usage & FX_RHI_USAGE_RENDER_TARGET, volume = desc->dimension == FX_RHI_D3, multisampled = desc->samples > 1,
         written = desc->usage & FX_RHI_USAGE_STORAGE;
    vkr_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (vkr_texture){
        .dimension = desc->dimension, .width = desc->width, .height = desc->height, .depth = volume ? desc->depth_or_layers : 1,
        .layers = volume ? 1 : desc->depth_or_layers, .mip_levels = desc->mip_levels, .samples = desc->samples, .format = desc->format,
        .vk_format = format, .aspect = aspect_of(desc->format), .volume = volume, .is_depth = depth,
    };
    VkImageUsageFlags usage;
    if (depth) {
        usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0);
        t->rest = sampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    } else if (multisampled) {
        usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        t->rest = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    } else {
        usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | (drawn ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0) |
                (written ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
        t->rest = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (written && !(t->storage_views = calloc(desc->mip_levels, sizeof *t->storage_views))) {
            free(t);
            return FX_RHI_OUT_OF_MEMORY;
        }
    }
    t->layout = t->rest;
    VkImageCreateFlags flags = (desc->dimension == FX_RHI_CUBE ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0) |
                               (volume && drawn ? VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT : 0);
    VkImageCreateInfo ii = {
        VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, NULL, flags, volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, format, {desc->width, desc->height, t->depth},
        desc->mip_levels, t->layers, fx_rhi__vk_samples(desc->samples), VK_IMAGE_TILING_OPTIMAL, usage, VK_SHARING_MODE_EXCLUSIVE, 0, NULL,
        VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkResult vr = d->vk.createImage(d->device, &ii, NULL, &t->image);
    if (!vr) {
        VkMemoryRequirements need;
        d->vk.getImageMemoryRequirements(d->device, t->image, &need);
        int32_t type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (type < 0) type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, 0);
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, need.size, (uint32_t)type};
        if (!(vr = d->vk.allocateMemory(d->device, &ai, NULL, &t->memory))) vr = d->vk.bindImageMemory(d->device, t->image, t->memory, 0);
    }
    static const VkImageViewType types[] = {VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_2D_ARRAY};
    fx_rhi_result r = fx_rhi__vk_result(vr);
    if (!r) r = make_view(d, t, types[desc->dimension], vkr_range(t->aspect, 0, t->mip_levels, 0, t->layers), &t->view);
    t->read_view = t->view;
    /* A sampler reads the depth of a depth and stencil format alone. */
    if (!r && depth && sampled && (t->aspect & VK_IMAGE_ASPECT_STENCIL_BIT)) {
        VkImageView alone;
        r = make_view(d, t, types[desc->dimension], vkr_range(VK_IMAGE_ASPECT_DEPTH_BIT, 0, t->mip_levels, 0, t->layers), &alone);
        if (!r) t->read_view = alone;
    }
    if (r) {
        fx_rhi__vk_free_texture(d, t);
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

/* Into the layout it rests in, by the list being recorded. */
fx_rhi_result fx_rhi__vk_settle_texture(void *impl, void *native, const fx_rhi_texture_desc *desc) {
    (void)desc;
    vkr_device *d = impl;
    vkr_texture *t = native;
    fx_rhi_result r = fx_rhi__vk_ensure(d);
    if (r) return r;
    vkr_barriers b = {0};
    fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 0, t->mip_levels, 0, t->layers), VK_IMAGE_LAYOUT_UNDEFINED, t->rest, true);
    fx_rhi__vk_barrier(d, &b);
    d->has_work = true;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native) {
    vkr_device *d = impl;
    vkr_texture *t = NULL;
    fx_rhi_result r = fx_rhi__vk_allocate_texture(impl, desc, (void **)&t);
    if (r) return r;
    r = fx_rhi__vk_settle_texture(impl, t, desc);
    if (!r && desc->data) {
        fx_rhi_texture_region whole = {0, 0, 0, 0, desc->width, desc->height, desc->depth_or_layers};
        size_t pitch = desc->row_pitch ? desc->row_pitch : fx_rhi_format_row_bytes(desc->format, desc->width);
        r = t->is_depth || desc->samples > 1 ? FX_RHI_UNSUPPORTED : write_region(d, t, &whole, desc->data, pitch, pitch * fx_rhi_format_row_count(desc->format, desc->height));
    }
    if (r) {
        fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_TEXTURE, .u.texture = t});
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

/* An image made outside the device, which Vulkan cannot be asked the shape
 * of: views for the description as a texture of its own has, waiting where
 * the description says, and listed for the hand-back each submit ends with;
 * the list grows here, never in a submit. */
fx_rhi_result fx_rhi__vk_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native) {
    static const VkImageLayout rests[] = {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    vkr_texture *t = NULL;
    fx_rhi_result r = fx_rhi__vk_adopt(impl, (VkImage)desc->image, &desc->texture, rests[desc->state], &t);
    *native = t;
    return r;
}

fx_rhi_result fx_rhi__vk_adopt(vkr_device *d, VkImage image, const fx_rhi_texture_desc *shape, VkImageLayout rest, vkr_texture **out) {
    VkFormat format = fx_rhi__vk_format(shape->format);
    if (!format) return FX_RHI_UNSUPPORTED;
    if (d->outside_count == d->outside_capacity) {
        uint32_t capacity = d->outside_capacity ? d->outside_capacity * 2 : 4;
        vkr_texture **grown = realloc(d->outside, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        d->outside = grown, d->outside_capacity = capacity;
    }

    bool depth = fx_rhi_format_describe(shape->format)->depth, sampled = shape->usage & FX_RHI_USAGE_SAMPLED;
    vkr_texture *t = calloc(1, sizeof *t);
    if (!t) return FX_RHI_OUT_OF_MEMORY;
    *t = (vkr_texture){
        .image = image, .dimension = shape->dimension, .width = shape->width, .height = shape->height, .depth = 1,
        .layers = shape->depth_or_layers, .mip_levels = 1, .samples = shape->samples, .format = shape->format, .vk_format = format,
        .aspect = aspect_of(shape->format), .is_depth = depth, .outside = true, .rest = rest, .layout = rest,
    };
    if ((shape->usage & FX_RHI_USAGE_STORAGE) && !(t->storage_views = calloc(1, sizeof *t->storage_views))) {
        free(t);
        return FX_RHI_OUT_OF_MEMORY;
    }
    VkImageViewType type = shape->dimension == FX_RHI_D2_ARRAY ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    fx_rhi_result r = make_view(d, t, type, vkr_range(t->aspect, 0, 1, 0, t->layers), &t->view);
    t->read_view = t->view;
    if (!r && depth && sampled && (t->aspect & VK_IMAGE_ASPECT_STENCIL_BIT)) {
        VkImageView alone;
        r = make_view(d, t, type, vkr_range(VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, t->layers), &alone);
        if (!r) t->read_view = alone;
    }
    if (r) {
        fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_TEXTURE, .u.texture = t});
        return r;
    }
    d->outside[d->outside_count++] = t;
    *out = t;
    return FX_RHI_OK;
}

/* Copied into the kept landing buffer, handed over and waited for (a
 * readback waits by what it is), turned into RGBA8. */
fx_rhi_result fx_rhi__vk_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out) {
    (void)entry;
    vkr_device *d = impl;
    vkr_texture *t = native;
    if (fx_rhi_decode_of(t->format) == FX_RHI_DECODE_NONE || t->samples > 1) return FX_RHI_UNSUPPORTED;
    uint32_t w = fx_rhi_mip_extent(t->width, sub.mip), h = fx_rhi_mip_extent(t->height, sub.mip);
    size_t row_bytes = fx_rhi_format_row_bytes(t->format, w);
    VkDeviceSize size = (VkDeviceSize)row_bytes * h;
    fx_rhi_result r;
    if ((r = fx_rhi__vk_land(d, size)) || (r = fx_rhi__vk_ensure(d))) return r;
    VkImageSubresourceRange range = level_range(t, sub.mip, sub.layer, 1);
    vkr_barriers b = {0};
    fx_rhi__vk_move(&b, t->image, range, t->layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false);
    fx_rhi__vk_barrier(d, &b);
    VkBufferImageCopy copy = {0, 0, 0, {t->aspect, sub.mip, range.baseArrayLayer, 1}, {0, 0, t->volume ? (int32_t)sub.layer : 0}, {w, h, 1}};
    d->vk.cmdCopyImageToBuffer(d->cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, d->landing.buffer, 1, &copy);
    fx_rhi__vk_move(&b, t->image, range, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->layout, false);
    fx_rhi__vk_barrier(d, &b);
    VkBufferMemoryBarrier to_host = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER, NULL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, d->landing.buffer, 0, VK_WHOLE_SIZE};
    d->vk.cmdPipelineBarrier(d->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, NULL, 1, &to_host, 0, NULL);
    if ((r = fx_rhi__vk_finish(d)) || (r = fx_rhi__vk_wait_for(d, d->submitted))) return r;
    fx_rhi_readback_convert(t->format, d->landing.mapped, row_bytes, w, h, out);
    return FX_RHI_OK;
}

/* Each level blitted from the one above, filtered, every layer at once: the
 * levels below moved for writing together first, each moved for reading once
 * written, and all of them back together at the end. */
void fx_rhi__vk_generate_mips(vkr_device *d, vkr_texture *t) {
    vkr_barriers b = {0};
    uint32_t n = t->mip_levels;
    fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 0, 1, 0, t->layers), t->layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false);
    fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 1, n - 1, 0, t->layers), t->layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true);
    fx_rhi__vk_barrier(d, &b);
    for (uint32_t level = 1; level < n; level++) {
        VkImageBlit blit = {
            {t->aspect, level - 1, 0, t->layers},
            {{0, 0, 0},
             {(int32_t)fx_rhi_mip_extent(t->width, level - 1), (int32_t)fx_rhi_mip_extent(t->height, level - 1), (int32_t)fx_rhi_mip_extent(t->depth, level - 1)}},
            {t->aspect, level, 0, t->layers},
            {{0, 0, 0}, {(int32_t)fx_rhi_mip_extent(t->width, level), (int32_t)fx_rhi_mip_extent(t->height, level), (int32_t)fx_rhi_mip_extent(t->depth, level)}},
        };
        d->vk.cmdBlitImage(d->cmd, t->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        if (level + 1 == n) break;
        fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, level, 1, 0, t->layers), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        false);
        fx_rhi__vk_barrier(d, &b);
    }
    fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 0, n - 1, 0, t->layers), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->layout, false);
    fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, n - 1, 1, 0, t->layers), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, t->layout, false);
    fx_rhi__vk_barrier(d, &b);
}

/* ---- Samplers ----------------------------------------------------------- */

static const VkCompareOp compares[] = {VK_COMPARE_OP_LESS, VK_COMPARE_OP_NEVER, VK_COMPARE_OP_LESS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_LESS_OR_EQUAL,
                                       VK_COMPARE_OP_GREATER, VK_COMPARE_OP_NOT_EQUAL, VK_COMPARE_OP_GREATER_OR_EQUAL, VK_COMPARE_OP_ALWAYS};

VkCompareOp fx_rhi__vk_compare(fx_rhi_compare compare) { return compares[compare]; }

static fx_rhi_result make_sampler(vkr_device *d, const fx_rhi_sampler_desc *desc, VkSampler *out) {
    static const VkSamplerAddressMode wraps[] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
                                                 VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER};
    static const VkBorderColor borders[] = {VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK, VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK, VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE};
    bool top_only = desc->mip_filter == FX_RHI_MIP_NONE;
    bool anisotropic = desc->max_anisotropy > 1 && desc->min_filter == FX_RHI_LINEAR && desc->mag_filter == FX_RHI_LINEAR;
    VkSamplerCreateInfo si = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, NULL, 0, desc->mag_filter == FX_RHI_NEAREST ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
        desc->min_filter == FX_RHI_NEAREST ? VK_FILTER_NEAREST : VK_FILTER_LINEAR,
        desc->mip_filter == FX_RHI_MIP_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST, wraps[desc->wrap_u], wraps[desc->wrap_v],
        wraps[desc->wrap_w], desc->lod_bias, anisotropic, anisotropic ? (float)desc->max_anisotropy : 1, desc->compare != FX_RHI_COMPARE_DEFAULT,
        compares[desc->compare], top_only ? 0 : desc->lod_min, top_only ? 0 : desc->lod_max, borders[desc->border], VK_FALSE,
    };
    return fx_rhi__vk_result(d->vk.createSampler(d->device, &si, NULL, out));
}

fx_rhi_result fx_rhi__vk_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native) {
    vkr_sampler *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = make_sampler(impl, desc, &s->sampler);
    if (r) free(s);
    else *native = s;
    return r;
}

void fx_rhi__vk_destroy_sampler(void *impl, void *native) {
    vkr_sampler *s = native;
    fx_rhi__vk_bury(impl, (vkr_grave){.kind = VKR_GRAVE_SAMPLER, .u.sampler = s->sampler});
    free(s);
}

/* ---- Bindless tables ---------------------------------------------------- */

/* A pool of its own and one set, its textures as many as it has (the
 * binding's count is variable); every index reads the dummy texture and
 * sampler until it is written. Written in place, after the set is bound. */
fx_rhi_result fx_rhi__vk_create_bindless(void *impl, const fx_rhi_bindless_desc *desc, void **native) {
    vkr_device *d = impl;
    uint32_t textures = desc->textures ? desc->textures : 1;
    vkr_bindless *t = calloc(1, sizeof *t);
    VkDescriptorImageInfo *infos = calloc(textures > VKR_BINDLESS_SAMPLERS ? textures : VKR_BINDLESS_SAMPLERS, sizeof *infos);
    fx_rhi_result r = t && infos ? FX_RHI_OK : FX_RHI_OUT_OF_MEMORY;
    VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_SAMPLER, VKR_BINDLESS_SAMPLERS}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, textures}};
    VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, 1, 2, sizes};
    if (!r) r = fx_rhi__vk_result(d->vk.createDescriptorPool(d->device, &pi, NULL, &t->pool));
    VkDescriptorSetVariableDescriptorCountAllocateInfo variable = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO, NULL, 1, &textures};
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, &variable, t ? t->pool : VK_NULL_HANDLE, 1, &d->layouts[VKR_SET_BINDLESS]};
    if (!r) r = fx_rhi__vk_result(d->vk.allocateDescriptorSets(d->device, &ai, &t->set));
    if (!r) {
        for (uint32_t i = 0; i < VKR_BINDLESS_SAMPLERS; i++) infos[i] = (VkDescriptorImageInfo){d->dummy_sampler.sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, t->set, 0, 0, VKR_BINDLESS_SAMPLERS, VK_DESCRIPTOR_TYPE_SAMPLER, infos, NULL, NULL};
        d->vk.updateDescriptorSets(d->device, 1, &write, 0, NULL);
        for (uint32_t i = 0; i < textures; i++)
            infos[i] = (VkDescriptorImageInfo){VK_NULL_HANDLE, d->dummy_texture->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        write = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, t->set, 1, 0, textures, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, infos, NULL, NULL};
        d->vk.updateDescriptorSets(d->device, 1, &write, 0, NULL);
    }
    free(infos);
    if (r) {
        if (t && t->pool) d->vk.destroyDescriptorPool(d->device, t->pool, NULL);
        free(t);
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_bindless(void *impl, void *native) {
    vkr_bindless *t = native;
    fx_rhi__vk_bury(impl, (vkr_grave){.kind = VKR_GRAVE_POOL, .u.pool = t->pool});
    free(t);
}

fx_rhi_result fx_rhi__vk_bindless_texture(void *impl, void *table, uint32_t index, void *texture) {
    vkr_device *d = impl;
    const vkr_texture *t = texture ? texture : d->dummy_texture;
    VkDescriptorImageInfo info = {VK_NULL_HANDLE, t->read_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ((vkr_bindless *)table)->set, 1, index, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &info,
                                  NULL, NULL};
    d->vk.updateDescriptorSets(d->device, 1, &write, 0, NULL);
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_bindless_sampler(void *impl, void *table, uint32_t index, void *sampler) {
    vkr_device *d = impl;
    VkDescriptorImageInfo info = {((vkr_sampler *)sampler)->sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    VkWriteDescriptorSet write = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, ((vkr_bindless *)table)->set, 0, index, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &info, NULL, NULL};
    d->vk.updateDescriptorSets(d->device, 1, &write, 0, NULL);
    return FX_RHI_OK;
}

/* ---- What an unbound slot reads ----------------------------------------- */

/* A buffer of zeros on the card that stands for any kind and is as long as a
 * uniform binding may be, for a shader reads its whole block, a white texture,
 * a plain sampler, and an image open to storage (in the general layout for
 * good). */
fx_rhi_result fx_rhi__vk_make_dummies(vkr_device *d) {
    static const uint8_t white[4] = {255, 255, 255, 255}, zero[FX_RHI_MAX_UNIFORM_RANGE] = {0};
    fx_rhi_buffer_desc bd = {.kind = FX_RHI_UNIFORM_BUFFER, .usage = FX_RHI_BUFFER_STORAGE, .size = sizeof zero, .data = zero, .data_size = sizeof zero};
    fx_rhi_texture_desc td = {FX_RHI_D2, 1, 1, 1, 1, 1, FX_RHI_RGBA8_UNORM, FX_RHI_USAGE_SAMPLED, white, 4, 0, {0}, NULL};
    fx_rhi_texture_desc image = td;
    image.usage = FX_RHI_USAGE_STORAGE, image.data = NULL;
    fx_rhi_sampler_desc sd = {0};
    fx_rhi_result r = fx_rhi__vk_create_buffer(d, &bd, (void **)&d->dummy_buffer);
    if (!r) r = fx_rhi__vk_create_texture(d, &td, (void **)&d->dummy_texture);
    if (!r) r = fx_rhi__vk_create_texture(d, &image, (void **)&d->dummy_image);
    if (!r) r = make_sampler(d, &sd, &d->dummy_sampler.sampler);
    if (!r) {
        vkr_texture *t = d->dummy_image;
        vkr_barriers b = {0};
        fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 0, 1, 0, 1), t->rest, VK_IMAGE_LAYOUT_GENERAL, true);
        fx_rhi__vk_barrier(d, &b);
        t->rest = t->layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    return r;
}

void fx_rhi__vk_free_dummies(vkr_device *d) {
    if (d->dummy_buffer) fx_rhi__vk_destroy_buffer(d, d->dummy_buffer);
    if (d->dummy_texture) fx_rhi__vk_destroy_texture(d, d->dummy_texture);
    if (d->dummy_image) fx_rhi__vk_destroy_texture(d, d->dummy_image);
    if (d->dummy_sampler.sampler) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_SAMPLER, .u.sampler = d->dummy_sampler.sampler});
    d->dummy_buffer = NULL, d->dummy_texture = NULL, d->dummy_image = NULL, d->dummy_sampler.sampler = VK_NULL_HANDLE;
}
