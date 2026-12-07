/* SPDX-License-Identifier: BSL-1.0 */
/* Recording and waiting, what every submit, upload and readback is built
 * from; what is freed once the GPU is done with it; memory; staging; layout
 * moves. */
#include "fluxion_rhi_vulkan.h"

fx_rhi_result fx_rhi__vk_result(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return FX_RHI_OK;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return FX_RHI_OUT_OF_MEMORY;
    case VK_ERROR_DEVICE_LOST: return FX_RHI_DEVICE_LOST;
    default: return FX_RHI_FAILED;
    }
}

/* ---- The ring ----------------------------------------------------------- */

void fx_rhi__vk_poll(vkr_device *d) {
    for (uint32_t i = 0; i < VKR_SLOTS; i++) {
        const vkr_slot *s = &d->slots[i];
        if (s->serial > d->completed && d->vk.getFenceStatus(d->device, s->fence) == VK_SUCCESS) d->completed = s->serial;
    }
}

/* A serial no slot holds any more was waited for when its slot came round:
 * the queue does them in order. */
fx_rhi_result fx_rhi__vk_wait_for(vkr_device *d, uint64_t serial) {
    if (serial <= d->completed) return FX_RHI_OK;
    for (uint32_t i = 0; i < VKR_SLOTS; i++) {
        if (d->slots[i].serial != serial) continue;
        VkResult r = d->vk.waitForFences(d->device, 1, &d->slots[i].fence, VK_TRUE, UINT64_MAX);
        if (r) return fx_rhi__vk_result(r);
        break;
    }
    d->completed = serial;
    return FX_RHI_OK;
}

void fx_rhi__vk_wait_idle(vkr_device *d) {
    d->vk.deviceWaitIdle(d->device);
    d->completed = d->submitted;
    fx_rhi__vk_collect(d);
}

static void free_grave(vkr_device *d, const vkr_grave *g) {
    switch (g->kind) {
    case VKR_GRAVE_VERSION: fx_rhi__vk_free_version(d, &g->u.version); break;
    case VKR_GRAVE_TEXTURE: fx_rhi__vk_free_texture(d, g->u.texture); break;
    case VKR_GRAVE_SAMPLER: d->vk.destroySampler(d->device, g->u.sampler, NULL); break;
    case VKR_GRAVE_PIPELINE: fx_rhi__vk_free_pipeline(d, g->u.pipeline); break;
    }
}

void fx_rhi__vk_collect(vkr_device *d) {
    for (uint32_t i = 0; i < d->grave_count;) {
        if (d->graves[i].serial > d->completed) {
            i++;
            continue;
        }
        vkr_grave g = d->graves[i];
        d->graves[i] = d->graves[--d->grave_count];
        free_grave(d, &g);
    }
}

void fx_rhi__vk_bury(vkr_device *d, vkr_grave grave) {
    if (!d->recording && d->completed >= d->submitted) {
        free_grave(d, &grave);
        return;
    }
    if (d->grave_count == d->grave_capacity) {
        uint32_t capacity = d->grave_capacity ? d->grave_capacity * 2 : 64;
        vkr_grave *grown = realloc(d->graves, capacity * sizeof *grown);
        if (!grown) {
            /* No room to wait: wait now instead. */
            fx_rhi__vk_flush(d);
            fx_rhi__vk_wait_idle(d);
            free_grave(d, &grave);
            return;
        }
        d->graves = grown, d->grave_capacity = capacity;
    }
    grave.serial = d->recording ? vkr_serial(d) : d->submitted;
    d->graves[d->grave_count++] = grave;
}

/* The next slot, once the GPU is done with what was recorded there last. A
 * new command buffer has nothing bound. */
fx_rhi_result fx_rhi__vk_record(vkr_device *d) {
    d->at = (d->at + 1) % VKR_SLOTS;
    vkr_slot *s = &d->slots[d->at];
    fx_rhi_result r = fx_rhi__vk_wait_for(d, s->serial);
    if (r) return r;
    for (uint32_t i = 0; i < s->pool_count; i++) d->vk.resetDescriptorPool(d->device, s->pools[i], 0);
    s->pool_at = 0, s->arena_used = 0;
    fx_rhi__vk_poll(d);
    fx_rhi__vk_collect(d);
    d->cmd = s->cmd;
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    if ((r = fx_rhi__vk_result(d->vk.beginCommandBuffer(d->cmd, &begin)))) return r;
    d->recording = true, d->in_pass = false, d->has_work = false;
    d->acquired_count = 0, d->lists = 0;
    d->bound = VK_NULL_HANDLE;
    d->pipeline_dirty = d->pipeline != NULL;
    memset(d->vertex_buffers, 0, sizeof d->vertex_buffers);
    d->vertex_low = VKR_VERTEX_SLOTS, d->vertex_high = 0;
    d->index_buffer = VK_NULL_HANDLE, d->index_dirty = false;
    d->uniforms_dirty = d->textures_dirty = true;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_ensure(vkr_device *d) { return d->recording ? FX_RHI_OK : fx_rhi__vk_record(d); }

/* Handed to the queue, waiting there for every image this recording
 * acquired, without waiting for the GPU. The fence is reset only right
 * before the submit that signals it. */
fx_rhi_result fx_rhi__vk_finish(vkr_device *d) {
    vkr_slot *s = &d->slots[d->at];
    d->recording = false;
    VkResult vr = d->vk.endCommandBuffer(d->cmd);
    if (vr) return fx_rhi__vk_result(vr);
    VkPipelineStageFlags stages[VKR_SURFACES];
    for (uint32_t i = 0; i < VKR_SURFACES; i++) stages[i] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, d->acquired_count, s->acquires, stages, 1, &d->cmd, 0, NULL};
    d->acquired_count = 0;
    if ((vr = d->vk.resetFences(d->device, 1, &s->fence)) || (vr = d->vk.queueSubmit(d->queue, 1, &submit, s->fence))) return fx_rhi__vk_result(vr);
    s->serial = ++d->submitted;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_flush(vkr_device *d) { return d->recording ? fx_rhi__vk_finish(d) : FX_RHI_OK; }

/* A submit that failed part-way: its pass ended (every texture back where it
 * waits) and what was recorded handed over, so every acquired image is
 * waited for and the next recording starts clean. */
void fx_rhi__vk_abandon(vkr_device *d) {
    if (!d->recording) return;
    fx_rhi__vk_end_pass(d);
    fx_rhi__vk_finish(d);
}

/* ---- Memory ------------------------------------------------------------- */

int32_t fx_rhi__vk_memory_type(const vkr_device *d, uint32_t allowed, VkMemoryPropertyFlags wanted) {
    for (uint32_t i = 0; i < d->memory.memoryTypeCount; i++)
        if ((allowed >> i & 1) && (d->memory.memoryTypes[i].propertyFlags & wanted) == wanted) return (int32_t)i;
    return -1;
}

/* With extra where there is memory that has it, without where not. */
fx_rhi_result fx_rhi__vk_buffer(vkr_device *d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags extra,
                                vkr_version *out) {
    memset(out, 0, sizeof *out);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size ? size : 4, usage, VK_SHARING_MODE_EXCLUSIVE, 0, NULL};
    VkResult vr = d->vk.createBuffer(d->device, &bi, NULL, &out->buffer);
    if (vr) return fx_rhi__vk_result(vr);
    VkMemoryRequirements need;
    d->vk.getBufferMemoryRequirements(d->device, out->buffer, &need);
    int32_t type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, wanted | extra);
    if (type < 0) type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, wanted);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, need.size, (uint32_t)type};
    if (type < 0) vr = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    else if (!(vr = d->vk.allocateMemory(d->device, &ai, NULL, &out->memory)) && !(vr = d->vk.bindBufferMemory(d->device, out->buffer, out->memory, 0)) &&
             (wanted & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
        vr = d->vk.mapMemory(d->device, out->memory, 0, VK_WHOLE_SIZE, 0, (void **)&out->mapped);
    if (vr) {
        out->mapped = NULL;
        fx_rhi__vk_free_version(d, out);
        memset(out, 0, sizeof *out);
        return fx_rhi__vk_result(vr);
    }
    return FX_RHI_OK;
}

void fx_rhi__vk_free_version(vkr_device *d, const vkr_version *v) {
    if (v->mapped) d->vk.unmapMemory(d->device, v->memory);
    if (v->buffer) d->vk.destroyBuffer(d->device, v->buffer, NULL);
    if (v->memory) d->vk.freeMemory(d->device, v->memory, NULL);
}

/* Memory a copy in the open recording reads: the slot's arena, which starts
 * over when the slot records again, grown when short. One at its most and
 * full hands the recording over and goes on in the next slot's; an upload
 * bigger than that has a buffer of its own, freed once read. Never in a
 * pass: uploads are recorded between submits. */
fx_rhi_result fx_rhi__vk_staging(vkr_device *d, VkDeviceSize size, VkBuffer *buffer, VkDeviceSize *offset, uint8_t **mapped) {
    fx_rhi_result r = fx_rhi__vk_ensure(d);
    if (r) return r;
    if (size > VKR_ARENA_MOST) {
        vkr_version own;
        if ((r = fx_rhi__vk_buffer(d, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                                   &own)))
            return r;
        fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = own});
        *buffer = own.buffer, *offset = 0, *mapped = own.mapped;
        return FX_RHI_OK;
    }
    vkr_slot *s = &d->slots[d->at];
    VkDeviceSize at = (s->arena_used + 15) & ~(VkDeviceSize)15;
    if (at + size > s->arena_size && s->arena_size == VKR_ARENA_MOST && s->arena_used) {
        if ((r = fx_rhi__vk_finish(d)) || (r = fx_rhi__vk_record(d))) return r;
        s = &d->slots[d->at];
        at = 0;
    }
    if (at + size > s->arena_size) {
        VkDeviceSize grown = s->arena_size ? s->arena_size * 2 : VKR_ARENA;
        while (grown < size) grown *= 2;
        if (grown > VKR_ARENA_MOST) grown = VKR_ARENA_MOST;
        vkr_version arena;
        if ((r = fx_rhi__vk_buffer(d, grown, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                                   &arena)))
            return r;
        /* The open recording may read the old one still. */
        if (s->arena.buffer) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = s->arena});
        s->arena = arena, s->arena_size = grown;
        at = 0;
    }
    s->arena_used = at + size;
    *buffer = s->arena.buffer, *offset = at, *mapped = s->arena.mapped + at;
    return FX_RHI_OK;
}

/* ---- Layouts ------------------------------------------------------------ */

typedef struct vkr_use { VkPipelineStageFlags stages; VkAccessFlags reads, writes; } vkr_use;

static vkr_use use_of(VkImageLayout layout) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return (vkr_use){VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT, 0};
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return (vkr_use){VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return (vkr_use){VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return (vkr_use){VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, 0};
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return (vkr_use){VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT};
    /* An acquired image: after the acquire's semaphore, waited for there. */
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return (vkr_use){VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0};
    default: return (vkr_use){VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0};
    }
}

void fx_rhi__vk_move(vkr_barriers *b, VkImage image, VkImageSubresourceRange range, VkImageLayout from, VkImageLayout to, bool discard) {
    vkr_use before = use_of(from), after = use_of(to);
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) after.stages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    b->src |= before.stages, b->dst |= after.stages;
    b->moves[b->count++] = (VkImageMemoryBarrier){
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, before.writes, after.reads | after.writes, discard ? VK_IMAGE_LAYOUT_UNDEFINED : from, to,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, range,
    };
}

void fx_rhi__vk_barrier(vkr_device *d, vkr_barriers *b) {
    if (b->count) d->vk.cmdPipelineBarrier(d->cmd, b->src, b->dst, 0, 0, NULL, 0, NULL, b->count, b->moves);
    b->count = 0, b->src = b->dst = 0;
}
