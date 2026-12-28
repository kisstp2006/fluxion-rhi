/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Recording and waiting, what every submit, upload and readback is built
 * from; what is freed once the GPU is done with it, on both queues; memory;
 * staging; layout moves and barriers. */
#include "fluxion_rhi_vulkan.h"

#include <stdio.h>

fx_rhi_result fx_rhi__vk_result(VkResult r) {
    switch (r) {
    case VK_SUCCESS: return FX_RHI_OK;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return FX_RHI_OUT_OF_MEMORY;
    case VK_ERROR_DEVICE_LOST: return FX_RHI_DEVICE_LOST;
    default: return FX_RHI_FAILED;
    }
}

/* The same, and a device the driver calls lost stays so. */
fx_rhi_result fx_rhi__vk_told(vkr_device *d, VkResult r) {
    if (r == VK_ERROR_DEVICE_LOST) d->lost = d->gone = true;
    return fx_rhi__vk_result(r);
}

/* A list that was not taken leaves the layouts kept for its pictures untrue:
 * nothing more is recorded, as on a device that is lost. What the card was
 * given before it does all the same, and is waited for. */
fx_rhi_result fx_rhi__vk_refused(vkr_device *d, VkResult r) {
    if (fx_rhi__vk_told(d, r) != FX_RHI_DEVICE_LOST && !d->fault[0])
        snprintf(d->fault, sizeof d->fault, "the graphics card's driver refused a list of commands (%d): the device is lost with it", (int)r);
    d->lost = true;
    return FX_RHI_DEVICE_LOST;
}

/* ---- The ring ----------------------------------------------------------- */

void fx_rhi__vk_poll(vkr_device *d) {
    for (uint32_t i = 0; i < VKR_SLOTS; i++) {
        const vkr_slot *s = &d->slots[i];
        if (s->serial > d->completed && fx_rhi__vk_told(d, d->vk.getFenceStatus(d->device, s->fence)) == FX_RHI_OK) d->completed = s->serial;
    }
    vkr_compute *c = &d->compute;
    uint64_t value;
    if (c->submitted > c->completed && !fx_rhi__vk_told(d, d->more.getSemaphoreCounterValue(d->device, c->timeline, &value)) && value > c->completed)
        c->completed = value;
}

static bool all_done(const vkr_device *d) { return d->completed >= d->submitted && d->compute.completed >= d->compute.submitted; }

bool fx_rhi__vk_idle(vkr_device *d, const vkr_version *v) {
    if (v->busy[VKR_GRAPHICS] > d->completed || v->busy[VKR_COMPUTE] > d->compute.completed) fx_rhi__vk_poll(d);
    return v->busy[VKR_GRAPHICS] <= d->completed && v->busy[VKR_COMPUTE] <= d->compute.completed;
}

/* Every wait for the card there is goes in steps, so that one that stopped
 * or does not answer holds nobody for ever: whether to wait another, after
 * one that ended with r. With all that was handed over done it is not the
 * card that is waited for, but the screen: a window nobody sees may be shown
 * nothing for as long as it is hidden. */
bool fx_rhi__vk_goes_on(vkr_device *d, fx_rhi__stall *stall, VkResult r) {
    if (fx_rhi__vk_told(d, r) == FX_RHI_OK || r != VK_TIMEOUT) return false;
    fx_rhi__vk_poll(d);
    if (d->gone) return false;
    if (all_done(d)) return *stall = (fx_rhi__stall){0}, true;
    char still[sizeof d->fault];
    switch (fx_rhi__stalled(&d->patience, stall, d->completed + d->compute.completed)) {
    case FX_RHI__WAIT_ON: break;
    case FX_RHI__TELL:
        snprintf(still, sizeof still, FX_RHI__STILL, stall->still_ms / 1000);
        fx_rhi__tell(&d->teller, still);
        break;
    case FX_RHI__GIVE_UP:
        d->lost = d->gone = d->given_up = true;
        snprintf(d->fault, sizeof d->fault, FX_RHI__GIVEN_UP, stall->still_ms / 1000);
        fx_rhi__tell(&d->teller, d->fault);
        return false;
    }
    return true;
}

/* A serial no slot holds any more was waited for when its slot came round:
 * the queue does them in order. OK only where the device is not lost. */
fx_rhi_result fx_rhi__vk_wait_for(vkr_device *d, uint64_t serial) {
    if (serial <= d->completed || d->gone) return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
    VkResult r = VK_SUCCESS;
    for (uint32_t i = 0; i < VKR_SLOTS; i++) {
        if (d->slots[i].serial != serial) continue;
        fx_rhi__stall stall = {0};
        do r = d->vk.waitForFences(d->device, 1, &d->slots[i].fence, VK_TRUE, vkr_step(d));
        while (fx_rhi__vk_goes_on(d, &stall, r));
        break;
    }
    if (!r && serial > d->completed) d->completed = serial;
    return d->lost ? FX_RHI_DEVICE_LOST : fx_rhi__vk_result(r);
}

fx_rhi_result fx_rhi__vk_wait_semaphore(vkr_device *d, VkSemaphore semaphore, uint64_t value) {
    if (d->gone) return FX_RHI_DEVICE_LOST;
    VkSemaphoreWaitInfo wi = {VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, NULL, 0, 1, &semaphore, &value};
    fx_rhi__stall stall = {0};
    VkResult r;
    do r = d->more.waitSemaphores(d->device, &wi, vkr_step(d));
    while (fx_rhi__vk_goes_on(d, &stall, r));
    return d->lost ? FX_RHI_DEVICE_LOST : fx_rhi__vk_result(r);
}

fx_rhi_result fx_rhi__vk_wait_compute(vkr_device *d, uint64_t value) {
    vkr_compute *c = &d->compute;
    if (value <= c->completed) return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
    fx_rhi_result r = fx_rhi__vk_wait_semaphore(d, c->timeline, value);
    if (!r && value > c->completed) c->completed = value;
    return r;
}

/* What was handed over first, and then what no serial counts, a present and
 * the signal it waits for. Whether anything may be freed now: not while a
 * card that was given up may be at it still. */
bool fx_rhi__vk_wait_idle(vkr_device *d) {
    fx_rhi__vk_wait_for(d, d->submitted);
    fx_rhi__vk_wait_compute(d, d->compute.submitted);
    fx_rhi__vk_poll(d);
    if (d->given_up && !all_done(d)) return false;
    d->vk.deviceWaitIdle(d->device);
    d->completed = d->submitted;
    d->compute.completed = d->compute.submitted;
    fx_rhi__vk_collect(d);
    return true;
}

static void free_grave(vkr_device *d, const vkr_grave *g) {
    switch (g->kind) {
    case VKR_GRAVE_VERSION: fx_rhi__vk_free_version(d, &g->u.version); break;
    case VKR_GRAVE_TEXTURE: fx_rhi__vk_free_texture(d, g->u.texture); break;
    case VKR_GRAVE_SAMPLER: d->vk.destroySampler(d->device, g->u.sampler, NULL); break;
    case VKR_GRAVE_PIPELINE: fx_rhi__vk_free_pipeline(d, g->u.pipeline); break;
    case VKR_GRAVE_POOL: d->vk.destroyDescriptorPool(d->device, g->u.pool, NULL); break;
    case VKR_GRAVE_PLACED: fx_rhi__vk_free_placed(d, &g->u.placed); break;
    case VKR_GRAVE_SURFACE: fx_rhi__vk_free_surface(d, g->u.surface); break;
    }
}

void fx_rhi__vk_collect(vkr_device *d) {
    for (uint32_t i = 0; i < d->grave_count;) {
        if (d->graves[i].serial[VKR_GRAPHICS] > d->completed || d->graves[i].serial[VKR_COMPUTE] > d->compute.completed) {
            i++;
            continue;
        }
        vkr_grave g = d->graves[i];
        d->graves[i] = d->graves[--d->grave_count];
        free_grave(d, &g);
    }
}

void fx_rhi__vk_bury(vkr_device *d, vkr_grave grave) {
    if (!d->recording && d->completed >= d->submitted && d->compute.completed >= d->compute.submitted) {
        free_grave(d, &grave);
        return;
    }
    if (d->grave_count == d->grave_capacity) {
        uint32_t capacity = d->grave_capacity ? d->grave_capacity * 2 : 64;
        vkr_grave *grown = realloc(d->graves, capacity * sizeof *grown);
        if (!grown) {
            /* No room to wait: wait now instead. */
            fx_rhi__vk_flush(d);
            if (fx_rhi__vk_wait_idle(d)) free_grave(d, &grave);
            return;
        }
        d->graves = grown, d->grave_capacity = capacity;
    }
    const fx_rhi_point now = fx_rhi__vk_point_now(d);
    memcpy(grave.serial, now.values, sizeof grave.serial);
    d->graves[d->grave_count++] = grave;
}

/* Everything handed over so far, and the open recording. */
fx_rhi_point fx_rhi__vk_point_now(void *impl) {
    const vkr_device *d = impl;
    return (fx_rhi_point){{[VKR_GRAPHICS] = d->recording ? vkr_serial(d) : d->submitted, [VKR_COMPUTE] = d->compute.submitted}};
}

bool fx_rhi__vk_point_passed(void *impl, fx_rhi_point point) {
    vkr_device *d = impl;
    if (point.values[VKR_GRAPHICS] > d->completed || point.values[VKR_COMPUTE] > d->compute.completed) fx_rhi__vk_poll(d);
    return point.values[VKR_GRAPHICS] <= d->completed && point.values[VKR_COMPUTE] <= d->compute.completed;
}

/* A new command buffer has nothing bound: both points' pipelines and every
 * set are said again at the next draw or dispatch that reads them. */
void fx_rhi__vk_unbind(vkr_device *d) {
    d->bound[VKR_DRAWING] = d->bound[VKR_DISPATCHING] = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < 2; i++) {
        vkr_side *side = &d->sides[i];
        side->pipeline_dirty = side->pipeline != NULL;
        side->dirty = VKR_ALL_SETS;
    }
}

/* The next slot, once the GPU is done with what was recorded there last. */
fx_rhi_result fx_rhi__vk_record(vkr_device *d) {
    d->at = (d->at + 1) % VKR_SLOTS;
    vkr_slot *s = &d->slots[d->at];
    fx_rhi_result r = fx_rhi__vk_wait_for(d, s->serial);
    if (r) return r;
    for (uint32_t i = 0; i < s->pool_count; i++) d->vk.resetDescriptorPool(d->device, s->pools[i], 0);
    /* An arena grown for a load is let go once so much is not needed for a while. */
    s->arena_quiet = s->arena_size > VKR_ARENA && s->arena_used <= VKR_ARENA && !s->own ? s->arena_quiet + 1 : 0;
    if (s->arena_quiet == VKR_QUIET_RECORDINGS) {
        fx_rhi__vk_free_version(d, &s->arena); /* the GPU is done with it */
        s->arena = (vkr_version){0}, s->arena_size = 0, s->arena_quiet = 0;
    }
    s->pool_at = 0, s->arena_used = 0, s->own = false;
    fx_rhi__vk_poll(d);
    fx_rhi__vk_collect(d);
    d->cmd = s->cmd, d->slot = s;
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    if ((r = fx_rhi__vk_result(d->vk.beginCommandBuffer(d->cmd, &begin)))) return r;
    d->recording = true, d->in_pass = false, d->has_work = false;
    d->acquired_count = 0, d->lists = 0;
    fx_rhi__vk_unbind(d);
    memset(d->vertex_buffers, 0, sizeof d->vertex_buffers);
    d->vertex_low = VKR_VERTEX_SLOTS, d->vertex_high = 0;
    d->index_buffer = VK_NULL_HANDLE, d->index_dirty = false;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_ensure(vkr_device *d) { return d->lost ? FX_RHI_DEVICE_LOST : d->recording ? FX_RHI_OK : fx_rhi__vk_record(d); }

/* Handed to the queue, waiting there for every image this recording
 * acquired and for the compute queue's value it was told to, and counted on
 * the timeline the compute queue waits on, without waiting for the GPU. The
 * fence is reset only right before the submit that signals it. */
fx_rhi_result fx_rhi__vk_finish(vkr_device *d) {
    vkr_slot *s = &d->slots[d->at];
    d->recording = false;
    if (d->lost) return FX_RHI_DEVICE_LOST;
    VkResult vr = d->vk.endCommandBuffer(d->cmd);
    if (vr) return fx_rhi__vk_refused(d, vr);
    VkSemaphore waits[VKR_SURFACES + 1];
    uint64_t values[VKR_SURFACES + 1] = {0}, serial = vkr_serial(d);
    VkPipelineStageFlags stages[VKR_SURFACES + 1];
    uint32_t count = d->acquired_count;
    for (uint32_t i = 0; i < count; i++) waits[i] = s->acquires[i], stages[i] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (d->wait_compute > d->compute.completed)
        waits[count] = d->compute.timeline, values[count] = d->wait_compute, stages[count++] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    bool counted = d->timeline != VK_NULL_HANDLE;
    VkTimelineSemaphoreSubmitInfo values_info = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, count, values, 1, &serial};
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, counted ? &values_info : NULL, count, waits, stages, 1, &d->cmd, counted, &d->timeline};
    d->acquired_count = 0;
    if ((vr = d->vk.resetFences(d->device, 1, &s->fence)) || (vr = d->vk.queueSubmit(d->queue, 1, &submit, s->fence))) return fx_rhi__vk_refused(d, vr);
    s->serial = ++d->submitted;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__vk_flush(vkr_device *d) { return d->recording ? fx_rhi__vk_finish(d) : d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK; }

/* A submit that failed part-way: its pass ended (every texture back where it
 * waits), what the ray meshes it built need asked, its outside textures
 * handed back, and what was recorded handed over, so every acquired image is
 * waited for and the next recording starts clean. */
void fx_rhi__vk_abandon(vkr_device *d) {
    if (!d->recording) return;
    fx_rhi__vk_end_pass(d);
    fx_rhi__vk_ask_sizes(d);
    fx_rhi__vk_hand_back(d);
    fx_rhi__vk_finish(d);
}

/* ---- Memory ------------------------------------------------------------- */

int32_t fx_rhi__vk_memory_type(const vkr_device *d, uint32_t allowed, VkMemoryPropertyFlags wanted) {
    for (uint32_t i = 0; i < d->memory.memoryTypeCount; i++)
        if ((allowed >> i & 1) && (d->memory.memoryTypes[i].propertyFlags & wanted) == wanted) return (int32_t)i;
    return -1;
}

/* With extra where there is memory that has it, without where not; shared
 * by both queues' families where they are two, so either may use it. One
 * whose usage asks for an address has memory that gives it one. */
fx_rhi_result fx_rhi__vk_buffer(vkr_device *d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags extra,
                                vkr_version *out) {
    memset(out, 0, sizeof *out);
    bool shared = d->family_count > 1;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size ? size : 4, usage,
                             shared ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE, shared ? d->family_count : 0, d->families};
    VkResult vr = d->vk.createBuffer(d->device, &bi, NULL, &out->buffer);
    if (vr) return fx_rhi__vk_result(vr);
    VkMemoryRequirements need;
    d->vk.getBufferMemoryRequirements(d->device, out->buffer, &need);
    int32_t type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, wanted | extra);
    if (type < 0) type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, wanted);
    bool addressed = usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateFlagsInfo flags = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, NULL, VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, addressed ? &flags : NULL, need.size, (uint32_t)type};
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
    VkBufferDeviceAddressInfo at = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, NULL, out->buffer};
    if (addressed) out->address = d->more.getBufferDeviceAddress(d->device, &at);
    return FX_RHI_OK;
}

void fx_rhi__vk_free_version(vkr_device *d, const vkr_version *v) {
    if (v->mapped) d->vk.unmapMemory(d->device, v->memory);
    if (v->buffer) d->vk.destroyBuffer(d->device, v->buffer, NULL);
    if (v->memory) d->vk.freeMemory(d->device, v->memory, NULL);
}

/* Memory a copy in the open recording reads: the slot's arena, which starts
 * over when the slot records again, grown when short; an upload bigger than
 * its most has a buffer of its own, freed once read. One at its most and
 * full, or a buffer of its own staged already, hands the recording over and
 * goes on in the next slot's: so no more than the slots' arenas and an
 * upload each are staged at once. Never in a pass: uploads are recorded
 * between submits. */
fx_rhi_result fx_rhi__vk_staging(vkr_device *d, VkDeviceSize size, VkBuffer *buffer, VkDeviceSize *offset, uint8_t **mapped) {
    fx_rhi_result r = fx_rhi__vk_ensure(d);
    if (r) return r;
    vkr_slot *s = &d->slots[d->at];
    VkDeviceSize at = (s->arena_used + 15) & ~(VkDeviceSize)15;
    if (s->own || (at + size > s->arena_size && s->arena_size == VKR_ARENA_MOST && s->arena_used)) {
        if ((r = fx_rhi__vk_finish(d)) || (r = fx_rhi__vk_record(d))) return r;
        s = &d->slots[d->at];
        at = 0;
    }
    if (size > VKR_ARENA_MOST) {
        vkr_version own;
        if ((r = fx_rhi__vk_buffer(d, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                                   &own)))
            return r;
        fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = own});
        s->own = true;
        *buffer = own.buffer, *offset = 0, *mapped = own.mapped;
        return FX_RHI_OK;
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

/* Kept between readbacks, grown when one needs more. */
fx_rhi_result fx_rhi__vk_land(vkr_device *d, VkDeviceSize size) {
    if (size <= d->landing_size) return FX_RHI_OK;
    vkr_version landing;
    VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    fx_rhi_result r = fx_rhi__vk_buffer(d, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &landing);
    if (r) return r;
    if (d->landing.buffer) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = d->landing});
    d->landing = landing, d->landing_size = size;
    return FX_RHI_OK;
}

/* ---- Layouts and barriers ----------------------------------------------- */

vkr_layout_use fx_rhi__vk_use_of(VkImageLayout layout) {
    switch (layout) {
    case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        return (vkr_layout_use){VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT, 0};
    /* Open to storage: read and written by shaders. */
    case VK_IMAGE_LAYOUT_GENERAL:
        return (vkr_layout_use){VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT};
    case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
        return (vkr_layout_use){VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        return (vkr_layout_use){VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                         VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
    case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: return (vkr_layout_use){VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT, 0};
    case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: return (vkr_layout_use){VK_PIPELINE_STAGE_TRANSFER_BIT, 0, VK_ACCESS_TRANSFER_WRITE_BIT};
    /* An acquired image: after the acquire's semaphore, waited for there. */
    case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: return (vkr_layout_use){VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0};
    default: return (vkr_layout_use){VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, 0};
    }
}

void fx_rhi__vk_move(vkr_barriers *b, VkImage image, VkImageSubresourceRange range, VkImageLayout from, VkImageLayout to, bool discard) {
    vkr_layout_use before = fx_rhi__vk_use_of(from), after = fx_rhi__vk_use_of(to);
    if (to == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) after.stages = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
    b->src |= before.stages, b->dst |= after.stages;
    b->moves[b->count++] = (VkImageMemoryBarrier){
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, before.writes, after.reads | after.writes, discard ? VK_IMAGE_LAYOUT_UNDEFINED : from, to,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, image, range,
    };
}

/* Where the vertex stage reads, the task and mesh stages read too. */
static VkPipelineStageFlags with_meshes(const vkr_device *d, VkPipelineStageFlags stages) {
    return stages & VK_PIPELINE_STAGE_VERTEX_SHADER_BIT ? stages | d->mesh_stages : stages;
}

void fx_rhi__vk_barrier(vkr_device *d, vkr_barriers *b) {
    if (b->count) d->vk.cmdPipelineBarrier(d->cmd, with_meshes(d, b->src), with_meshes(d, b->dst), 0, 0, NULL, 0, NULL, b->count, b->moves);
    b->count = 0, b->src = b->dst = 0;
}

void fx_rhi__vk_memory_barrier(vkr_device *d, VkPipelineStageFlags src, VkAccessFlags src_access, VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier m = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, src_access, dst_access};
    d->vk.cmdPipelineBarrier(d->cmd, src, dst, 0, 1, &m, 0, NULL, 0, NULL);
}
