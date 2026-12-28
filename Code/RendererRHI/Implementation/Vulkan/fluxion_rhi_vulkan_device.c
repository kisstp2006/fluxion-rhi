/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening: the loader, an instance with every surface extension the loader
 * has (HDR colour spaces too), the device that draws best with dynamic
 * rendering (or uses least power, where asked), its graphics queue and a
 * compute queue beside it, the rings, the one pipeline layout, the pipeline
 * cache and the clock. What the device can do, its timings, closing. */
#include "fluxion_rhi_vulkan.h"

#include <math.h>
#include <stdio.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

static const VkFormat formats[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_R8_UNORM] = VK_FORMAT_R8_UNORM,
    [FX_RHI_R8_UINT] = VK_FORMAT_R8_UINT,
    [FX_RHI_RG8_UNORM] = VK_FORMAT_R8G8_UNORM,
    [FX_RHI_RGBA8_UNORM] = VK_FORMAT_R8G8B8A8_UNORM,
    [FX_RHI_RGBA8_UNORM_SRGB] = VK_FORMAT_R8G8B8A8_SRGB,
    [FX_RHI_BGRA8_UNORM] = VK_FORMAT_B8G8R8A8_UNORM,
    [FX_RHI_BGRA8_UNORM_SRGB] = VK_FORMAT_B8G8R8A8_SRGB,
    [FX_RHI_R16_FLOAT] = VK_FORMAT_R16_SFLOAT,
    [FX_RHI_RG16_FLOAT] = VK_FORMAT_R16G16_SFLOAT,
    [FX_RHI_RGBA16_FLOAT] = VK_FORMAT_R16G16B16A16_SFLOAT,
    [FX_RHI_R32_FLOAT] = VK_FORMAT_R32_SFLOAT,
    [FX_RHI_RG32_FLOAT] = VK_FORMAT_R32G32_SFLOAT,
    [FX_RHI_RGBA32_FLOAT] = VK_FORMAT_R32G32B32A32_SFLOAT,
    [FX_RHI_RGB10A2_UNORM] = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
    [FX_RHI_RG11B10_FLOAT] = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
    [FX_RHI_DEPTH16_UNORM] = VK_FORMAT_D16_UNORM,
    [FX_RHI_DEPTH24_STENCIL8] = VK_FORMAT_D24_UNORM_S8_UINT,
    [FX_RHI_DEPTH32_FLOAT] = VK_FORMAT_D32_SFLOAT,
    [FX_RHI_DEPTH32_FLOAT_STENCIL8] = VK_FORMAT_D32_SFLOAT_S8_UINT,
    [FX_RHI_BC1_RGBA_UNORM] = VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
    [FX_RHI_BC1_RGBA_UNORM_SRGB] = VK_FORMAT_BC1_RGBA_SRGB_BLOCK,
    [FX_RHI_BC3_RGBA_UNORM] = VK_FORMAT_BC3_UNORM_BLOCK,
    [FX_RHI_BC3_RGBA_UNORM_SRGB] = VK_FORMAT_BC3_SRGB_BLOCK,
    [FX_RHI_BC4_R_UNORM] = VK_FORMAT_BC4_UNORM_BLOCK,
    [FX_RHI_BC5_RG_UNORM] = VK_FORMAT_BC5_UNORM_BLOCK,
    [FX_RHI_BC6H_RGB_UFLOAT] = VK_FORMAT_BC6H_UFLOAT_BLOCK,
    [FX_RHI_BC7_RGBA_UNORM] = VK_FORMAT_BC7_UNORM_BLOCK,
    [FX_RHI_BC7_RGBA_UNORM_SRGB] = VK_FORMAT_BC7_SRGB_BLOCK,
    [FX_RHI_ETC2_RGB8_UNORM] = VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK,
    [FX_RHI_ETC2_RGB8_UNORM_SRGB] = VK_FORMAT_ETC2_R8G8B8_SRGB_BLOCK,
    [FX_RHI_ETC2_RGBA8_UNORM] = VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK,
    [FX_RHI_ETC2_RGBA8_UNORM_SRGB] = VK_FORMAT_ETC2_R8G8B8A8_SRGB_BLOCK,
    [FX_RHI_ASTC_4X4_UNORM] = VK_FORMAT_ASTC_4x4_UNORM_BLOCK,
    [FX_RHI_ASTC_4X4_UNORM_SRGB] = VK_FORMAT_ASTC_4x4_SRGB_BLOCK,
    [FX_RHI_ASTC_6X6_UNORM] = VK_FORMAT_ASTC_6x6_UNORM_BLOCK,
    [FX_RHI_ASTC_6X6_UNORM_SRGB] = VK_FORMAT_ASTC_6x6_SRGB_BLOCK,
    [FX_RHI_ASTC_8X8_UNORM] = VK_FORMAT_ASTC_8x8_UNORM_BLOCK,
    [FX_RHI_ASTC_8X8_UNORM_SRGB] = VK_FORMAT_ASTC_8x8_SRGB_BLOCK,
};

VkFormat fx_rhi__vk_format(fx_rhi_format format) { return (unsigned)format < FX_RHI_FORMAT_COUNT ? formats[format] : VK_FORMAT_UNDEFINED; }

VkSampleCountFlagBits fx_rhi__vk_samples(uint32_t count) { return count >= 1 && count <= 64 ? (VkSampleCountFlagBits)count : VK_SAMPLE_COUNT_1_BIT; }

/* ---- What it can do ----------------------------------------------------- */

/* What the device was opened with beyond Vulkan 1.0, and what it says of
 * descriptors that are written after they are bound, of meshlets and of ray
 * structures. */
typedef struct vkr_enabled {
    VkPhysicalDeviceFeatures core;
    VkPhysicalDeviceVulkan11Features v11;
    VkPhysicalDeviceVulkan12Features v12;
    VkPhysicalDeviceSubgroupSizeControlFeatures subgroups;
    VkPhysicalDeviceMeshShaderFeaturesEXT mesh;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR rays;
    VkPhysicalDeviceRobustness2FeaturesEXT robust;
    VkPhysicalDeviceDynamicRenderingFeatures dynamic;
    VkPhysicalDeviceVulkan12Properties v12_limits;
    VkPhysicalDeviceMeshShaderPropertiesEXT mesh_limits;
} vkr_enabled;

static uint32_t least(uint32_t a, uint32_t b) { return a < b ? a : b; }

/* Bindless where a texture and a sampler can be written into a table the
 * GPU is reading other indices of; as many textures as one set takes, past
 * the slots' own. */
static uint32_t bindless_textures(const vkr_enabled *on) {
    const VkPhysicalDeviceVulkan12Features *f = &on->v12;
    const VkPhysicalDeviceVulkan12Properties *l = &on->v12_limits;
    if (!f->runtimeDescriptorArray || !f->descriptorBindingPartiallyBound || !f->descriptorBindingVariableDescriptorCount ||
        !f->descriptorBindingSampledImageUpdateAfterBind || !f->descriptorBindingUpdateUnusedWhilePending ||
        least(l->maxPerStageDescriptorUpdateAfterBindSamplers, l->maxDescriptorSetUpdateAfterBindSamplers) < VKR_BINDLESS_SAMPLERS + VKR_TEXTURE_SLOTS)
        return 0;
    uint32_t room = least(l->maxPerStageDescriptorUpdateAfterBindSampledImages, l->maxDescriptorSetUpdateAfterBindSampledImages);
    return room > VKR_TEXTURE_SLOTS ? least(room - VKR_TEXTURE_SLOTS, VKR_BINDLESS_TEXTURES) : 0;
}

/* Each format as the device says it is sampled, filtered, drawn into,
 * blended and written by shaders; a chain of levels blitted down where it
 * blits both ways, filtered. A compressed format is sampled only, where its
 * family was turned on; depth is drawn into and read where it can be: a
 * shadow map. Compute always, as the graphics queue's family dispatches. */
static void compute_caps(vkr_device *d, const vkr_enabled *enabled, uint32_t bindless) {
    const VkPhysicalDeviceLimits *l = &d->properties.limits;
    const VkPhysicalDeviceFeatures *on = &enabled->core;
    fx_rhi_caps *c = &d->caps;
    uint32_t colors = l->maxColorAttachments < FX_RHI_MAX_COLOR_ATTACHMENTS ? l->maxColorAttachments : FX_RHI_MAX_COLOR_ATTACHMENTS;
    uint32_t dispatch = least(least(l->maxComputeWorkGroupCount[0], l->maxComputeWorkGroupCount[1]), l->maxComputeWorkGroupCount[2]);
    bool mesh = d->mesh_stages != 0, indirect = on->multiDrawIndirect && on->drawIndirectFirstInstance;
    if (mesh) {
        const VkPhysicalDeviceMeshShaderPropertiesEXT *m = &enabled->mesh_limits;
        for (uint32_t axis = 0; axis < 3; axis++) dispatch = least(dispatch, least(m->maxTaskWorkGroupCount[axis], m->maxMeshWorkGroupCount[axis]));
    }
    c->limits = (fx_rhi_limits){
        .max_texture_2d = l->maxImageDimension2D,
        .max_texture_3d = l->maxImageDimension3D,
        .max_texture_cube = l->maxImageDimensionCube,
        .max_texture_layers = l->maxImageArrayLayers,
        .max_anisotropy = on->samplerAnisotropy ? (uint32_t)floorf(l->maxSamplerAnisotropy) : 1,
        .max_color_attachments = colors,
        .uniform_offset_alignment = l->minUniformBufferOffsetAlignment ? (uint32_t)l->minUniformBufferOffsetAlignment : 1,
        .storage_offset_alignment = l->minStorageBufferOffsetAlignment ? (uint32_t)l->minStorageBufferOffsetAlignment : 1,
        .max_storage_buffers = VKR_STORAGE_BUFFERS,
        .max_storage_textures = VKR_STORAGE_TEXTURES,
        .max_dispatch = dispatch,
        .max_bindless_textures = bindless,
        .max_bindless_samplers = bindless ? VKR_BINDLESS_SAMPLERS : 0,
    };
    c->features = FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS | FX_RHI_FEATURE_COMPUTE |
                  (d->queries ? FX_RHI_FEATURE_TIMESTAMPS : 0) |
                  (on->fragmentStoresAndAtomics && on->vertexPipelineStoresAndAtomics ? FX_RHI_FEATURE_GRAPHICS_STORAGE : 0) |
                  (indirect ? FX_RHI_FEATURE_INDIRECT : 0) | (indirect && enabled->v12.drawIndirectCount ? FX_RHI_FEATURE_INDIRECT_COUNT : 0) |
                  (mesh ? FX_RHI_FEATURE_MESH_SHADERS : 0) | (bindless ? FX_RHI_FEATURE_BINDLESS : 0) |
                  (d->compute.queue ? FX_RHI_FEATURE_ASYNC_COMPUTE : 0) | (d->pipeline_cache ? FX_RHI_FEATURE_PIPELINE_CACHE : 0) |
                  (d->hdr ? FX_RHI_FEATURE_HDR : 0) | (d->upscaler ? FX_RHI_FEATURE_UPSCALE : 0) | (d->rays.on ? FX_RHI_FEATURE_RAY_STRUCTURES : 0) |
                  (d->opens_shared ? FX_RHI_FEATURE_OPENS_SHARED : 0);
    uint8_t color_counts = (uint8_t)(l->framebufferColorSampleCounts & 0xF) | 1, depth_counts = (uint8_t)(l->framebufferDepthSampleCounts & 0xF) | 1;
    for (uint32_t f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        if (!formats[f]) continue;
        const fx_rhi_format_info *info = fx_rhi_format_describe((fx_rhi_format)f);
        VkFormatProperties fp;
        d->in.getPhysicalDeviceFormatProperties(d->physical, formats[f], &fp);
        VkFormatFeatureFlags has = fp.optimalTilingFeatures;
        fx_rhi_format_support *s = &c->formats[f];
        bool sampled = has & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT, filtered = has & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        if (fx_rhi_format_is_compressed((fx_rhi_format)f)) {
            bool family = f <= FX_RHI_BC7_RGBA_UNORM_SRGB ? on->textureCompressionBC : f <= FX_RHI_ETC2_RGBA8_UNORM_SRGB ? on->textureCompressionETC2
                                                                                                                         : on->textureCompressionASTC_LDR;
            if (family && sampled)
                *s = (fx_rhi_format_support){FX_RHI_FORMAT_SAMPLED | (filtered ? FX_RHI_FORMAT_FILTERABLE : 0), 1,
                                             1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | 1 << FX_RHI_CUBE, 0};
            continue;
        }
        if (info->depth) {
            if (!(has & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) continue;
            *s = (fx_rhi_format_support){
                (uint8_t)(FX_RHI_FORMAT_RENDER_TARGET | (sampled ? FX_RHI_FORMAT_SAMPLED : 0) | (filtered ? FX_RHI_FORMAT_FILTERABLE : 0)), depth_counts,
                1 << FX_RHI_D2, 0};
            continue;
        }
        if (!sampled) continue;
        bool drawn = has & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        bool blits = (has & VK_FORMAT_FEATURE_BLIT_SRC_BIT) && (has & VK_FORMAT_FEATURE_BLIT_DST_BIT) && filtered;
        s->flags = (uint8_t)(FX_RHI_FORMAT_SAMPLED | (filtered ? FX_RHI_FORMAT_FILTERABLE : 0) | (drawn ? FX_RHI_FORMAT_RENDER_TARGET : 0) |
                             (has & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT ? FX_RHI_FORMAT_BLENDABLE : 0) | (blits ? FX_RHI_FORMAT_GENERATE_MIPS : 0) |
                             (has & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT ? FX_RHI_FORMAT_STORAGE : 0));
        s->sample_counts = drawn ? color_counts : 1;
        s->dimensions = 1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | 1 << FX_RHI_CUBE | 1 << FX_RHI_D3;
    }
}

static const char *renderer(void *impl) { return ((vkr_device *)impl)->renderer; }
static void caps(void *impl, fx_rhi_caps *out) { *out = ((vkr_device *)impl)->caps; }

static bool lost(void *impl) { return ((vkr_device *)impl)->lost; }

static const char *fault(void *impl) {
    vkr_device *d = impl;
    if (d->lost && !d->fault[0]) snprintf(d->fault, sizeof d->fault, "the graphics card stopped: its driver says that the device is lost");
    return d->fault;
}

static bool vulkan_instance(void *impl, uintptr_t *instance, const void **gipa) {
    vkr_device *d = impl;
    *instance = (uintptr_t)d->instance;
    *gipa = (const void *)d->loader.get_instance_proc_addr;
    return true;
}

static bool native(void *impl, fx_rhi_native_device *out) {
    vkr_device *d = impl;
    *out = (fx_rhi_native_device){.device = (uintptr_t)d->device, .queue = (uintptr_t)d->queue, .instance = (uintptr_t)d->instance,
                                  .physical_device = (uintptr_t)d->physical, .queue_family = d->family, .adapter_luid = d->luid};
    return true;
}

static int64_t native_format(void *impl, fx_rhi_format format) {
    (void)impl;
    return fx_rhi__vk_format(format);
}

static uintptr_t texture_native(void *impl, void *texture) {
    (void)impl;
    return (uintptr_t)((vkr_texture *)texture)->image;
}

/* The open recording handed to the queue, as a present does first, and the
 * next submit records into the next slot. Every submit ended by handing its
 * outside textures back, so the recording leaves them as they came. */
static fx_rhi_result flush(void *impl) {
    fx_rhi__vk_frame_shown(impl);
    return fx_rhi__vk_flush(impl);
}

/* The frame being recorded closed and handed over, and the newest done read
 * back, without waiting. A set's queries are reset at its first mark. */
static bool timings(void *impl, fx_rhi_timings *out) {
    vkr_device *d = impl;
    if (!d->queries) return false;
    if (fx_rhi_timing_close(&d->timing) != FX_RHI_TIMING_NONE && fx_rhi__vk_flush(d)) return false;
    uint32_t order[FX_RHI_TIMING_SETS], n = fx_rhi_timing_oldest_first(&d->timing, order);
    bool found = false;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t set = order[i], kept = d->timing.kept[set];
        uint64_t pairs[FX_RHI_MAX_TIMESTAMPS][2], ticks[FX_RHI_MAX_TIMESTAMPS] = {0};
        VkResult r = d->vk.getQueryPoolResults(d->device, d->queries, fx_rhi_timing_base(set), FX_RHI_MAX_TIMESTAMPS, sizeof pairs, pairs, sizeof pairs[0],
                                               VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (fx_rhi__vk_told(d, r) && r != VK_NOT_READY) break;
        bool done = true;
        for (uint32_t m = 0; m < FX_RHI_MAX_TIMESTAMPS; m++)
            if (kept >> m & 1) done &= pairs[m][1] != 0, ticks[m] = pairs[m][0];
        if (!done) break;
        fx_rhi_timings_of_ticks(out, ticks, kept, d->ns_per_tick, fx_rhi_timing_read(&d->timing, set));
        found = true;
    }
    return found;
}

/* ---- The pipeline cache ------------------------------------------------- */

static const char cache_magic[8] = {'F', 'X', 'V', 'K', 'P', 'C', '0', '1'};

/* Under a key of the card, its driver and the cache's UUID: a driver handed
 * another's data ignores it, and one that cannot be made leaves pipelines
 * made without one. */
static void open_pipeline_cache(vkr_device *d, const fx_rhi_shader_cache *cache) {
    fx_rhi_sha256 h;
    fx_rhi_sha256_init(&h);
    static const char tag[] = "fluxion-rhi vulkan pipeline cache FXVKPC01";
    fx_rhi_sha256_update(&h, tag, sizeof tag); /* the NUL too */
    const VkPhysicalDeviceProperties *p = &d->properties;
    fx_rhi_sha256_update(&h, &p->vendorID, 4);
    fx_rhi_sha256_update(&h, &p->deviceID, 4);
    fx_rhi_sha256_update(&h, &p->driverVersion, 4);
    fx_rhi_sha256_update(&h, p->pipelineCacheUUID, VK_UUID_SIZE);
    fx_rhi_sha256_final(&h, d->cache_key);
    const void *kept = NULL;
    size_t size = 0;
    if (cache && cache->load) {
        d->cache = *cache, d->has_cache = true;
        if (!cache->load(cache->context, d->cache_key, &kept, &size)) kept = NULL;
    }
    bool ours = kept && size > sizeof cache_magic && !memcmp(kept, cache_magic, sizeof cache_magic);
    VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0, ours ? size - sizeof cache_magic : 0,
                                    ours ? (const uint8_t *)kept + sizeof cache_magic : NULL};
    if (d->vk.createPipelineCache(d->device, &ci, NULL, &d->pipeline_cache) && ours) {
        ci.initialDataSize = 0, ci.pInitialData = NULL;
        if (d->vk.createPipelineCache(d->device, &ci, NULL, &d->pipeline_cache)) d->pipeline_cache = VK_NULL_HANDLE;
    }
    if (kept && cache->release) cache->release(cache->context, kept);
}

/* The driver keeps threads apart in its cache. What could not be read, as
 * where a pipeline came in between, stays unsaved, for the next time. */
void fx_rhi__vk_save_pipeline_cache(vkr_device *d) {
    uint32_t saved = d->pipelines_unsaved;
    if (!saved || !d->pipeline_cache || !d->has_cache || !d->cache.store) return;
    size_t size = 0;
    if (d->vk.getPipelineCacheData(d->device, d->pipeline_cache, &size, NULL) || !size) return;
    uint8_t *bytes = malloc(sizeof cache_magic + size);
    if (!bytes) return;
    memcpy(bytes, cache_magic, sizeof cache_magic);
    if (!d->vk.getPipelineCacheData(d->device, d->pipeline_cache, &size, bytes + sizeof cache_magic)) {
        d->cache.store(d->cache.context, d->cache_key, bytes, sizeof cache_magic + size);
        d->pipelines_unsaved -= saved;
    }
    free(bytes);
}

/* Kept once enough frames go by with no new pipeline: an app on a phone is
 * often stopped without being closed. */
void fx_rhi__vk_frame_shown(vkr_device *d) {
    if (!d->pipelines_unsaved || ++d->quiet_frames < VKR_QUIET_FRAMES) return;
    d->quiet_frames = 0;
    fx_rhi__vk_save_pipeline_cache(d);
}

/* ---- Closing ------------------------------------------------------------ */

/* A card that was given up may be at it still: then only the program's side
 * goes, and what the driver made is left, its library loaded. */
static void close_device(void *impl) {
    vkr_device *d = impl;
    if (d->device) {
        fx_rhi__vk_flush(d);
        bool idle = fx_rhi__vk_wait_idle(d);
        fx_rhi__vk_save_pipeline_cache(d);
        if (!idle) {
            free(d->graves);
            free(d->outside);
            free(d);
            return;
        }
        d->completed = d->compute.completed = UINT64_MAX; /* what only a list never handed over named goes too */
        fx_rhi__vk_free_dummies(d);
        fx_rhi__vk_collect(d);
        fx_rhi__vk_close_rays(d);
        fx_rhi__ffx_close(d->upscaler);
        fx_rhi__vk_free_version(d, &d->landing);
        for (uint32_t i = 0; i < 2 * VKR_SLOTS; i++) {
            vkr_slot *s = i < VKR_SLOTS ? &d->slots[i] : &d->compute.slots[i - VKR_SLOTS];
            for (uint32_t p = 0; p < s->pool_count; p++) d->vk.destroyDescriptorPool(d->device, s->pools[p], NULL);
            free(s->pools);
            fx_rhi__vk_free_version(d, &s->arena);
            if (s->fence) d->vk.destroyFence(d->device, s->fence, NULL);
            for (uint32_t a = 0; a < VKR_SURFACES; a++)
                if (s->acquires[a]) d->vk.destroySemaphore(d->device, s->acquires[a], NULL);
        }
        if (d->queries) d->vk.destroyQueryPool(d->device, d->queries, NULL);
        if (d->layout) d->vk.destroyPipelineLayout(d->device, d->layout, NULL);
        for (uint32_t i = 0; i < VKR_SETS; i++)
            if (d->layouts[i]) d->vk.destroyDescriptorSetLayout(d->device, d->layouts[i], NULL);
        if (d->command_pool) d->vk.destroyCommandPool(d->device, d->command_pool, NULL);
        if (d->compute.pool) d->vk.destroyCommandPool(d->device, d->compute.pool, NULL);
        if (d->timeline) d->vk.destroySemaphore(d->device, d->timeline, NULL);
        if (d->compute.timeline) d->vk.destroySemaphore(d->device, d->compute.timeline, NULL);
        if (d->pipeline_cache) d->vk.destroyPipelineCache(d->device, d->pipeline_cache, NULL);
        d->vk.destroyDevice(d->device, NULL);
    }
    free(d->graves);
    free(d->outside);
    if (d->instance) d->in.destroyInstance(d->instance, NULL);
    if (d->loader.library) fx_vk_close(&d->loader);
    free(d);
}

static bool memory_of(void *impl, fx_rhi_memory *out) {
    vkr_device *d = impl;
    memset(out, 0, sizeof *out);
    if (!d->tells_memory) return false;
    /* The largest of the card's own heaps: beside it there may be a small one that the processor reaches. */
    uint32_t heap = d->memory.memoryHeapCount;
    for (uint32_t i = 0; i < d->memory.memoryHeapCount; i++)
        if ((d->memory.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            (heap == d->memory.memoryHeapCount || d->memory.memoryHeaps[i].size > d->memory.memoryHeaps[heap].size)) heap = i;
    if (heap == d->memory.memoryHeapCount) return false;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT now = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 asked = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &now};
    d->in.getPhysicalDeviceMemoryProperties2(d->physical, &asked);
    out->total_kib = d->memory.memoryHeaps[heap].size / 1024;
    out->available_kib = now.heapBudget[heap] > now.heapUsage[heap] ? (now.heapBudget[heap] - now.heapUsage[heap]) / 1024 : 0;
    return true;
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps,
    .fault = fault,
    .lost = lost,
    .create_buffer = fx_rhi__vk_create_buffer,
    .destroy_buffer = fx_rhi__vk_destroy_buffer,
    .update_buffer = fx_rhi__vk_update_buffer,
    .read_buffer = fx_rhi__vk_read_buffer,
    .create_texture = fx_rhi__vk_create_texture,
    .allocate_texture = fx_rhi__vk_allocate_texture,
    .settle_texture = fx_rhi__vk_settle_texture,
    .buffers_on_any_thread = true,
    .destroy_texture = fx_rhi__vk_destroy_texture,
    .write_texture = fx_rhi__vk_write_texture,
    .read_texture = fx_rhi__vk_read_texture,
    .create_sampler = fx_rhi__vk_create_sampler,
    .destroy_sampler = fx_rhi__vk_destroy_sampler,
    .create_shader = fx_rhi__vk_create_shader,
    .destroy_shader = fx_rhi__vk_destroy_shader,
    .create_pipeline = fx_rhi__vk_create_pipeline,
    .pipelines_on_any_thread = true,
    .create_compute_pipeline = fx_rhi__vk_create_compute_pipeline,
    .destroy_pipeline = fx_rhi__vk_destroy_pipeline,
    .create_ray_mesh = fx_rhi__vk_create_ray_mesh,
    .destroy_ray_mesh = fx_rhi__vk_destroy_ray_mesh,
    .ray_mesh_info = fx_rhi__vk_ray_mesh_info,
    .create_ray_scene = fx_rhi__vk_create_ray_scene,
    .destroy_ray_scene = fx_rhi__vk_destroy_ray_scene,
    .ray_scene_info = fx_rhi__vk_ray_scene_info,
    .create_bindless = fx_rhi__vk_create_bindless,
    .destroy_bindless = fx_rhi__vk_destroy_bindless,
    .bindless_texture = fx_rhi__vk_bindless_texture,
    .bindless_sampler = fx_rhi__vk_bindless_sampler,
    .create_surface = fx_rhi__vk_create_surface,
    .destroy_surface = fx_rhi__vk_destroy_surface,
    .resize_surface = fx_rhi__vk_resize_surface,
    .surface_size = fx_rhi__vk_surface_size,
    .present = fx_rhi__vk_present,
    .color_spaces = fx_rhi__vk_color_spaces,
    .set_color_space = fx_rhi__vk_set_color_space,
    .surface_format = fx_rhi__vk_surface_format,
    .read_later = fx_rhi__vk_read_later,
    .take_later = fx_rhi__vk_take_later,
    .drop_later = fx_rhi__vk_drop_later,
    .submit = fx_rhi__vk_submit,
    .submit_to = fx_rhi__vk_submit_to,
    .point_now = fx_rhi__vk_point_now,
    .point_passed = fx_rhi__vk_point_passed,
    .fence_reached = fx_rhi__vk_fence_reached,
    .wait_fence = fx_rhi__vk_wait_fence,
    .memory = memory_of,
    .timings = timings,
    .vulkan_instance = vulkan_instance,
    .native = native,
    .native_format = native_format,
    .texture_native = texture_native,
    .wrap_texture = fx_rhi__vk_wrap_texture,
#if FX_PLATFORM_WINDOWS
    .open_shared_texture = fx_rhi__vk_open_shared_texture,
    .open_shared_fence = fx_rhi__vk_open_shared_fence,
    .destroy_shared_fence = fx_rhi__vk_destroy_shared_fence,
    .signal_shared_fence = fx_rhi__vk_signal_shared_fence,
    .shared_fence_value = fx_rhi__vk_shared_fence_value,
#endif
    .flush = flush,
};

/* ---- Opening ------------------------------------------------------------ */

enum { MOST_EXTENSIONS = 512, MOST_DEVICES = 16 };

/* AMD's layer for laptops with two cards hides one of them from a program,
 * and in some drivers names cards that are not there. The device is picked
 * here, so the layer is turned off by its own switch while an instance is
 * made, unless the program or the player has set that switch. */
#if defined(_WIN32)
static const char amd_layer_switch[] = "DISABLE_LAYER_AMD_SWITCHABLE_GRAPHICS_1";
static bool turn_amd_layer_off(void) {
    return !GetEnvironmentVariableA(amd_layer_switch, NULL, 0) && SetEnvironmentVariableA(amd_layer_switch, "1");
}
static void turn_amd_layer_back(bool off) {
    if (off) SetEnvironmentVariableA(amd_layer_switch, NULL);
}
#else
static bool turn_amd_layer_off(void) { return false; }
static void turn_amd_layer_back(bool off) { (void)off; }
#endif

/* VK_KHR_surface and every VK_KHR_*_surface the loader has (so no platform
 * of its own here), the colour spaces past sRGB, portability enumeration
 * where there is one (MoltenVK), and the validation layer when asked for
 * and installed. */
static fx_rhi_result make_instance(vkr_device *d, bool debug, const fx_rhi_vulkan_hooks *hooks) {
    uint32_t version = VK_API_VERSION_1_0;
    if (d->g.enumerateInstanceVersion) d->g.enumerateInstanceVersion(&version);
    if (version < VK_API_VERSION_1_2) return FX_RHI_UNSUPPORTED;
    uint32_t count = 0;
    d->g.enumerateInstanceExtensionProperties(NULL, &count, NULL);
    VkExtensionProperties *have = calloc(count ? count : 1, sizeof *have);
    if (!have) return FX_RHI_OUT_OF_MEMORY;
    d->g.enumerateInstanceExtensionProperties(NULL, &count, have);
    const char *names[16];
    uint32_t n = 0;
    VkInstanceCreateFlags flags = 0;
    for (uint32_t i = 0; i < count && n < 15; i++) {
        const char *e = have[i].extensionName;
        size_t len = strlen(e);
        if (!strcmp(e, "VK_KHR_surface") || (!strncmp(e, "VK_KHR_", 7) && len > 8 && !strcmp(e + len - 8, "_surface")) || !strcmp(e, "VK_EXT_metal_surface"))
            names[n++] = e;
        else if (!strcmp(e, "VK_KHR_portability_enumeration")) names[n++] = e, flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        else if (!strcmp(e, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME)) names[n++] = e, d->hdr = true;
    }
    const char *layer = "VK_LAYER_KHRONOS_validation";
    bool validate = false;
    if (debug) {
        uint32_t lc = 0;
        d->g.enumerateInstanceLayerProperties(&lc, NULL);
        VkLayerProperties *layers = calloc(lc ? lc : 1, sizeof *layers);
        if (layers && !d->g.enumerateInstanceLayerProperties(&lc, layers)) validate = fx_vk_has_layer(layers, lc, layer);
        free(layers);
    }
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, NULL, "fluxion-rhi", 1, "fluxion", 1,
                             version < VK_API_VERSION_1_3 ? version : VK_API_VERSION_1_3};
    VkInstanceCreateInfo ci = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, NULL, flags, &app, validate, &layer, n, names};
    VkResult r;
    bool layer_off = turn_amd_layer_off();
    if (hooks && hooks->create_instance) {
        uintptr_t made = 0;
        r = hooks->create_instance(hooks->context, (const void *)d->loader.get_instance_proc_addr, &ci, &made);
        if (r || !made) r = VK_ERROR_INCOMPATIBLE_DRIVER;
        else d->instance = (VkInstance)made;
    } else {
        r = d->g.createInstance(&ci, NULL, &d->instance);
    }
    turn_amd_layer_back(layer_off);
    free(have);
    if (r) return r == VK_ERROR_INCOMPATIBLE_DRIVER ? FX_RHI_NO_DEVICE : fx_rhi__vk_result(r);
    return fx_vk_load_instance(&d->in, d->loader.get_instance_proc_addr, d->instance, NULL) ? FX_RHI_NO_DEVICE : FX_RHI_OK;
}

/* compute_family: UINT32_MAX where there is no queue beside the graphics
 * one; the graphics family's second queue where compute_index is 1. */
typedef struct vkr_candidate {
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties properties;
    uint32_t family, compute_family, compute_index;
    uint64_t luid; /* 0 where the driver has none valid */
    bool needs_extension, swapchain, portability, mesh, rays, robust, subgroup_extension, memory_requirements2, dedicated, budget;
    bool shared; /* Windows' handles to memory and semaphores */
} vkr_candidate;

/* Dynamic rendering, a queue that draws and dispatches: Vulkan 1.3, or 1.2
 * with the extension. A family that only dispatches is the compute queue's,
 * or else the graphics family's second queue. */
static bool usable(vkr_device *d, VkPhysicalDevice pd, vkr_candidate *out) {
    *out = (vkr_candidate){.physical = pd};
    d->in.getPhysicalDeviceProperties(pd, &out->properties);
    if (out->properties.apiVersion < VK_API_VERSION_1_2 || !d->in.getPhysicalDeviceFeatures2) return false;
    uint32_t count = 0;
    d->in.enumerateDeviceExtensionProperties(pd, NULL, &count, NULL);
    VkExtensionProperties *have = calloc(count ? count : 1, sizeof *have);
    if (!have) return false;
    d->in.enumerateDeviceExtensionProperties(pd, NULL, &count, have);
    out->needs_extension = out->properties.apiVersion < VK_API_VERSION_1_3;
    bool dynamic = !out->needs_extension || fx_vk_has_extension(have, count, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    out->swapchain = fx_vk_has_extension(have, count, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    out->portability = fx_vk_has_extension(have, count, "VK_KHR_portability_subset");
    out->mesh = fx_vk_has_extension(have, count, VK_EXT_MESH_SHADER_EXTENSION_NAME);
    out->rays = fx_vk_has_extension(have, count, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                fx_vk_has_extension(have, count, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    out->robust = fx_vk_has_extension(have, count, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
    out->subgroup_extension = out->needs_extension && fx_vk_has_extension(have, count, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
    out->memory_requirements2 = fx_vk_has_extension(have, count, VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME);
    out->dedicated = fx_vk_has_extension(have, count, VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME);
    out->shared = FX_PLATFORM_WINDOWS && fx_vk_has_extension(have, count, "VK_KHR_external_memory_win32") &&
                  fx_vk_has_extension(have, count, "VK_KHR_external_semaphore_win32");
    out->budget = d->in.getPhysicalDeviceMemoryProperties2 && fx_vk_has_extension(have, count, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    free(have);
    if (d->in.getPhysicalDeviceProperties2) {
        VkPhysicalDeviceIDProperties id = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &id};
        d->in.getPhysicalDeviceProperties2(pd, &p2);
        if (id.deviceLUIDValid) memcpy(&out->luid, id.deviceLUID, sizeof out->luid);
    }
    VkPhysicalDeviceDynamicRenderingFeatures dr = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &dr};
    if (dynamic) d->in.getPhysicalDeviceFeatures2(pd, &f2);
    if (!dr.dynamicRendering) return false;
    VkQueueFamilyProperties families[32];
    uint32_t fc = 32;
    d->in.getPhysicalDeviceQueueFamilyProperties(pd, &fc, families);
    out->family = fx_vk_queue_family(families, fc, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
    if (out->family == UINT32_MAX) return false;
    uint32_t compute = fx_vk_queue_family(families, fc, VK_QUEUE_COMPUTE_BIT);
    out->compute_family = UINT32_MAX;
    if (compute != out->family) out->compute_family = compute;
    else if (families[out->family].queueCount > 1) out->compute_family = out->family, out->compute_index = 1;
    return true;
}

/* A discrete card first, then integrated, virtual, anything (integrated
 * first where the least power is asked for); software asks for a CPU one
 * alone. */
static fx_rhi_result pick_device(vkr_device *d, const fx_rhi_device_desc *desc, vkr_candidate *chosen) {
    const fx_rhi_vulkan_hooks *hooks = desc->vulkan;
    if (hooks && hooks->physical_device) {
        uintptr_t named = 0;
        if (hooks->physical_device(hooks->context, (uintptr_t)d->instance, &named) || !named) return FX_RHI_NO_DEVICE;
        return usable(d, (VkPhysicalDevice)named, chosen) ? FX_RHI_OK : FX_RHI_NO_DEVICE;
    }
    VkPhysicalDevice all[MOST_DEVICES];
    /* The count first: a layer that breaks the list says so here (AMD's
     * answers VK_INCOMPLETE to a count alone), before a card is touched. */
    uint32_t count = 0;
    VkResult r = d->in.enumeratePhysicalDevices(d->instance, &count, NULL);
    if (r || !count) return FX_RHI_NO_DEVICE;
    if (count > MOST_DEVICES) count = MOST_DEVICES;
    r = d->in.enumeratePhysicalDevices(d->instance, &count, all);
    if (r && r != VK_INCOMPLETE) return fx_rhi__vk_result(r);
    static const int rank[] = {[VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU] = 4, [VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU] = 3,
                               [VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU] = 2, [VK_PHYSICAL_DEVICE_TYPE_CPU] = 1, [VK_PHYSICAL_DEVICE_TYPE_OTHER] = 1};
    static const int low_power_rank[] = {[VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU] = 3, [VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU] = 4,
                                         [VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU] = 2, [VK_PHYSICAL_DEVICE_TYPE_CPU] = 1, [VK_PHYSICAL_DEVICE_TYPE_OTHER] = 1};
    const int *ranks = desc->adapter == FX_RHI_ADAPTER_LOW_POWER ? low_power_rank : rank;
    int best = 0;
    for (uint32_t i = 0; i < count; i++) {
        vkr_candidate c;
        if (!usable(d, all[i], &c)) continue;
        VkPhysicalDeviceType type = c.properties.deviceType;
        if (desc->adapter_luid && c.luid != desc->adapter_luid) continue;
        if (desc->software != (type == VK_PHYSICAL_DEVICE_TYPE_CPU)) continue;
        int score = type <= VK_PHYSICAL_DEVICE_TYPE_CPU ? ranks[type] : 1;
        if (score > best) best = score, *chosen = c;
    }
    return best ? FX_RHI_OK : FX_RHI_NO_DEVICE;
}

/* What the device offers of what fluxion-rhi uses, turned on: storage in
 * every stage, indirect draws (counted too), meshlets, bindless tables,
 * timeline semaphores for the compute queue, ray structures and the buffer
 * addresses they are built from, descriptors of nothing, dynamic rendering;
 * and what the upscaler's shaders take wherever the device lists it, half
 * floats, 16-bit integers and storage, and a chosen subgroup size. */
static void choose_features(vkr_device *d, const vkr_candidate *c, vkr_enabled *on) {
    bool sized = c->properties.apiVersion >= VK_API_VERSION_1_3 || c->subgroup_extension;
    vkr_enabled offered = {
        .v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES},
        .v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES},
        .subgroups = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES},
        .mesh = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT},
        .rays = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR},
        .robust = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT},
    };
    offered.v11.pNext = &offered.v12;
    void **end = &offered.v12.pNext; /* of the chain, where its next structure goes */
    if (sized) *end = &offered.subgroups, end = &offered.subgroups.pNext;
    if (c->mesh) *end = &offered.mesh, end = &offered.mesh.pNext;
    if (c->rays) *end = &offered.rays, end = &offered.rays.pNext;
    if (c->robust) *end = &offered.robust;
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &offered.v11};
    d->in.getPhysicalDeviceFeatures2(d->physical, &f2);
    const VkPhysicalDeviceFeatures *has = &f2.features;
    const VkPhysicalDeviceVulkan12Features *v12 = &offered.v12;
    bool meshlets = offered.mesh.taskShader && offered.mesh.meshShader, rays = offered.rays.accelerationStructure && v12->bufferDeviceAddress;
    *on = (vkr_enabled){
        .core = {
            .samplerAnisotropy = has->samplerAnisotropy,
            .textureCompressionBC = has->textureCompressionBC,
            .textureCompressionETC2 = has->textureCompressionETC2,
            .textureCompressionASTC_LDR = has->textureCompressionASTC_LDR,
            .fragmentStoresAndAtomics = has->fragmentStoresAndAtomics,
            .vertexPipelineStoresAndAtomics = has->vertexPipelineStoresAndAtomics,
            .shaderStorageImageExtendedFormats = has->shaderStorageImageExtendedFormats, /* AMD's upscaler stores into them */
            .shaderStorageImageReadWithoutFormat = has->shaderStorageImageReadWithoutFormat,
            .shaderStorageImageWriteWithoutFormat = has->shaderStorageImageWriteWithoutFormat,
            .shaderInt16 = has->shaderInt16,
            .multiDrawIndirect = has->multiDrawIndirect,
            .drawIndirectFirstInstance = has->drawIndirectFirstInstance,
        },
        .v11 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = offered.v11.storageBuffer16BitAccess,
            .uniformAndStorageBuffer16BitAccess = offered.v11.uniformAndStorageBuffer16BitAccess,
        },
        .v12 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = v12->shaderFloat16,
            .drawIndirectCount = v12->drawIndirectCount,
            .timelineSemaphore = v12->timelineSemaphore,
            .runtimeDescriptorArray = v12->runtimeDescriptorArray,
            .shaderSampledImageArrayNonUniformIndexing = v12->shaderSampledImageArrayNonUniformIndexing,
            .descriptorBindingPartiallyBound = v12->descriptorBindingPartiallyBound,
            .descriptorBindingVariableDescriptorCount = v12->descriptorBindingVariableDescriptorCount,
            .descriptorBindingSampledImageUpdateAfterBind = v12->descriptorBindingSampledImageUpdateAfterBind,
            .descriptorBindingUpdateUnusedWhilePending = v12->descriptorBindingUpdateUnusedWhilePending,
            .bufferDeviceAddress = rays,
        },
        .subgroups = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            .subgroupSizeControl = offered.subgroups.subgroupSizeControl,
            .computeFullSubgroups = offered.subgroups.computeFullSubgroups,
        },
        .mesh = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT, .taskShader = meshlets, .meshShader = meshlets},
        .rays = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, .accelerationStructure = rays},
        .robust = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT, .nullDescriptor = offered.robust.nullDescriptor},
        .dynamic = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, NULL, VK_TRUE},
        .v12_limits = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES},
        .mesh_limits = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT},
    };
    d->rays.limits.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
    /* On Vulkan 1.2 the subgroups' structure needs its extension, which is turned on only where the feature is offered. */
    sized = c->properties.apiVersion >= VK_API_VERSION_1_3 || on->subgroups.subgroupSizeControl;
    on->v11.pNext = &on->v12;
    end = &on->v12.pNext;
    if (sized) *end = &on->subgroups, end = &on->subgroups.pNext;
    if (meshlets) *end = &on->mesh, end = &on->mesh.pNext;
    if (rays) *end = &on->rays, end = &on->rays.pNext;
    if (on->robust.nullDescriptor) *end = &on->robust, end = &on->robust.pNext;
    *end = &on->dynamic;
    if (d->in.getPhysicalDeviceProperties2) {
        end = &on->v12_limits.pNext;
        if (meshlets) *end = &on->mesh_limits, end = &on->mesh_limits.pNext;
        if (rays) *end = &d->rays.limits;
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &on->v12_limits};
        d->in.getPhysicalDeviceProperties2(d->physical, &p2);
    }
}

/* A command Fluxion Vulkan's table has not got, NULL where the device has not got it. */
#define VKR_COMMAND(name) ((PFN_##name)d->in.getDeviceProcAddr(d->device, #name))

static fx_rhi_result make_device(vkr_device *d, const vkr_candidate *c, vkr_enabled *on, const fx_rhi_vulkan_hooks *hooks) {
    d->physical = c->physical, d->properties = c->properties, d->family = c->family, d->luid = c->luid;
    choose_features(d, c, on);
    const char *extensions[12];
    uint32_t n = 0;
    if (c->swapchain) extensions[n++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    if (c->needs_extension) extensions[n++] = VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME;
    if (c->portability) extensions[n++] = "VK_KHR_portability_subset";
    if (on->mesh.meshShader) extensions[n++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
    if (on->rays.accelerationStructure)
        extensions[n++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, extensions[n++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
    if (on->robust.nullDescriptor) extensions[n++] = VK_EXT_ROBUSTNESS_2_EXTENSION_NAME;
    if (c->subgroup_extension && on->subgroups.subgroupSizeControl) extensions[n++] = VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME;
    /* Core since Vulkan 1.1, and turned on by their old names too, which the upscaler looks their commands up by. */
    if (c->memory_requirements2) extensions[n++] = VK_KHR_GET_MEMORY_REQUIREMENTS_2_EXTENSION_NAME;
    if (c->dedicated) extensions[n++] = VK_KHR_DEDICATED_ALLOCATION_EXTENSION_NAME;
    bool shared = c->shared && on->v12.timelineSemaphore;
    if (shared) extensions[n++] = "VK_KHR_external_memory_win32", extensions[n++] = "VK_KHR_external_semaphore_win32";
    /* The compute queue is waited on through timelines: none without them. */
    bool beside = c->compute_family != UINT32_MAX && on->v12.timelineSemaphore, shares = beside && c->compute_family == c->family;
    static const float priorities[2] = {1, 1};
    VkDeviceQueueCreateInfo queues[2] = {{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, d->family, shares ? 2 : 1, priorities},
                                         {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, c->compute_family, 1, priorities}};
    VkDeviceCreateInfo ci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &on->v11, 0, beside && !shares ? 2 : 1, queues, 0, NULL, n, extensions, &on->core};
    if (hooks && hooks->create_device) {
        uintptr_t made = 0;
        if (hooks->create_device(hooks->context, (const void *)d->loader.get_instance_proc_addr, (uintptr_t)d->physical, &ci, &made) || !made)
            return FX_RHI_NO_DEVICE;
        d->device = (VkDevice)made;
    } else {
        VkResult r = d->in.createDevice(d->physical, &ci, NULL, &d->device);
        if (r) return fx_rhi__vk_result(r);
    }
    if (fx_vk_load_device(&d->vk, d->in.getDeviceProcAddr, d->device, NULL) || !d->vk.cmdBeginRendering || !d->vk.cmdEndRendering) return FX_RHI_NO_DEVICE;
    d->vk.getDeviceQueue(d->device, d->family, 0, &d->queue);
    d->families[0] = d->family, d->family_count = 1;
    d->more = (vkr_commands){
        .drawIndirectCount = VKR_COMMAND(vkCmdDrawIndirectCount),
        .drawIndexedIndirectCount = VKR_COMMAND(vkCmdDrawIndexedIndirectCount),
        .waitSemaphores = VKR_COMMAND(vkWaitSemaphores),
        .getSemaphoreCounterValue = VKR_COMMAND(vkGetSemaphoreCounterValue),
    };
#if FX_PLATFORM_WINDOWS
    d->opens_shared = shared && fx_rhi__vk_opens_shared(d);
#endif
    if (!d->more.drawIndirectCount || !d->more.drawIndexedIndirectCount) on->v12.drawIndirectCount = VK_FALSE;
    if (beside && d->more.waitSemaphores && d->more.getSemaphoreCounterValue) {
        d->compute.family = c->compute_family;
        d->vk.getDeviceQueue(d->device, c->compute_family, c->compute_index, &d->compute.queue);
        if (!shares) d->families[d->family_count++] = c->compute_family;
    }
    if (on->mesh.meshShader) {
        d->more.drawMeshTasks = VKR_COMMAND(vkCmdDrawMeshTasksEXT);
        d->more.drawMeshTasksIndirect = VKR_COMMAND(vkCmdDrawMeshTasksIndirectEXT);
        d->more.drawMeshTasksIndirectCount = VKR_COMMAND(vkCmdDrawMeshTasksIndirectCountEXT);
        if (d->more.drawMeshTasks && d->more.drawMeshTasksIndirect && (d->more.drawMeshTasksIndirectCount || !on->v12.drawIndirectCount))
            d->mesh_stages = VK_PIPELINE_STAGE_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT;
    }
    if (on->rays.accelerationStructure) {
        d->more.getBufferDeviceAddress = VKR_COMMAND(vkGetBufferDeviceAddress);
        d->more.createAccelerationStructure = VKR_COMMAND(vkCreateAccelerationStructureKHR);
        d->more.destroyAccelerationStructure = VKR_COMMAND(vkDestroyAccelerationStructureKHR);
        d->more.getAccelerationStructureBuildSizes = VKR_COMMAND(vkGetAccelerationStructureBuildSizesKHR);
        d->more.getAccelerationStructureDeviceAddress = VKR_COMMAND(vkGetAccelerationStructureDeviceAddressKHR);
        d->more.cmdBuildAccelerationStructures = VKR_COMMAND(vkCmdBuildAccelerationStructuresKHR);
        d->more.cmdCopyAccelerationStructure = VKR_COMMAND(vkCmdCopyAccelerationStructureKHR);
        d->more.cmdWriteAccelerationStructuresProperties = VKR_COMMAND(vkCmdWriteAccelerationStructuresPropertiesKHR);
    }
    fx_rhi__vk_open_rays(d);
    d->in.getPhysicalDeviceMemoryProperties(d->physical, &d->memory);
    d->tells_memory = c->budget;
    d->nulls = on->robust.nullDescriptor;
    d->unified = d->properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    d->uniform_range = d->properties.limits.maxUniformBufferRange;
    memcpy(d->renderer, d->properties.deviceName, sizeof d->renderer);
    return FX_RHI_OK;
}

/* The stages and accesses that read what a queue reads, and the shaders
 * that write: the compute queue's are compute and indirect arguments alone.
 * A ray structure's build reads its buffers as a shader does. */
static void make_masks(vkr_device *d) {
    VkPipelineStageFlags shaders = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | d->mesh_stages;
    VkAccessFlags reads = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    VkPipelineStageFlags builds = d->rays.on ? VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR : 0;
    d->masks[VKR_GRAPHICS] = (vkr_masks){shaders | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | builds, shaders,
                                         reads | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT};
    d->masks[VKR_COMPUTE] = (vkr_masks){VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, reads};
}

/* A ring's command buffers, and fences and acquire semaphores where it is
 * the graphics queue's. */
static VkResult make_slots(vkr_device *d, uint32_t family, VkCommandPool *pool, vkr_slot *slots, bool graphics) {
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, family};
    VkResult r = d->vk.createCommandPool(d->device, &pi, NULL, pool);
    VkCommandBuffer cmds[VKR_SLOTS];
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, *pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VKR_SLOTS};
    if (!r) r = d->vk.allocateCommandBuffers(d->device, &ai, cmds);
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < VKR_SLOTS && !r; i++) {
        slots[i].cmd = cmds[i];
        if (!graphics) continue;
        r = d->vk.createFence(d->device, &fi, NULL, &slots[i].fence);
        for (uint32_t a = 0; a < VKR_SURFACES && !r; a++) r = d->vk.createSemaphore(d->device, &si, NULL, &slots[i].acquires[a]);
    }
    return r;
}

/* The rings; where there is a compute queue, its ring and both queues'
 * timelines. One pipeline layout, every stage seeing every set: 0 a uniform
 * buffer a slot, 1 a combined image sampler a slot, 2 the storage buffers
 * and after them the storage textures, 3 a bindless table (samplers, then as
 * many textures as a table has), written after it is bound and while the GPU
 * reads other indices of it; empty where there is no bindless. */
static fx_rhi_result make_ring(vkr_device *d, uint32_t bindless) {
    VkResult r = make_slots(d, d->family, &d->command_pool, d->slots, true);
    if (!r && d->compute.queue) {
        VkSemaphoreTypeCreateInfo type = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
        VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type, 0};
        r = make_slots(d, d->compute.family, &d->compute.pool, d->compute.slots, false);
        if (!r) r = d->vk.createSemaphore(d->device, &si, NULL, &d->timeline);
        if (!r) r = d->vk.createSemaphore(d->device, &si, NULL, &d->compute.timeline);
    }
    enum { MOST_BINDINGS = VKR_STORAGE_BUFFERS + VKR_STORAGE_TEXTURES > VKR_TEXTURE_SLOTS ? VKR_STORAGE_BUFFERS + VKR_STORAGE_TEXTURES : VKR_TEXTURE_SLOTS };
    VkDescriptorSetLayoutBinding bindings[MOST_BINDINGS];
    for (uint32_t set = 0; set < VKR_SETS && !r; set++) {
        uint32_t count = 0;
        VkDescriptorSetLayoutCreateFlags flags = 0;
        VkDescriptorBindingFlags binding_flags[2] = {0};
        VkDescriptorSetLayoutBindingFlagsCreateInfo flagged = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, NULL, 0, binding_flags};
        if (set == VKR_SET_UNIFORMS || set == VKR_SET_TEXTURES) {
            VkDescriptorType type = set == VKR_SET_UNIFORMS ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            count = set == VKR_SET_UNIFORMS ? VKR_UNIFORM_SLOTS : VKR_TEXTURE_SLOTS;
            for (uint32_t i = 0; i < count; i++) bindings[i] = (VkDescriptorSetLayoutBinding){i, type, 1, VK_SHADER_STAGE_ALL, NULL};
        } else if (set == VKR_SET_STORAGE) {
            for (; count < VKR_STORAGE_BUFFERS + VKR_STORAGE_TEXTURES; count++)
                bindings[count] = (VkDescriptorSetLayoutBinding){
                    count, count < VKR_STORAGE_BUFFERS ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_ALL, NULL};
        } else if (bindless) {
            VkDescriptorBindingFlags written = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                                               VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;
            bindings[0] = (VkDescriptorSetLayoutBinding){0, VK_DESCRIPTOR_TYPE_SAMPLER, VKR_BINDLESS_SAMPLERS, VK_SHADER_STAGE_ALL, NULL};
            bindings[1] = (VkDescriptorSetLayoutBinding){1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, bindless, VK_SHADER_STAGE_ALL, NULL};
            binding_flags[0] = written, binding_flags[1] = written | VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
            flagged.bindingCount = count = 2, flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        }
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, flagged.bindingCount ? &flagged : NULL, flags, count, bindings};
        r = d->vk.createDescriptorSetLayout(d->device, &li, NULL, &d->layouts[set]);
    }
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, VKR_SETS, d->layouts, 0, NULL};
    if (!r) r = d->vk.createPipelineLayout(d->device, &li, NULL, &d->layout);
    return fx_rhi__vk_result(r);
}

/* Where the queue keeps time: a ring of sets of marks. */
static void make_clock(vkr_device *d) {
    VkQueueFamilyProperties families[32];
    uint32_t fc = 32;
    d->in.getPhysicalDeviceQueueFamilyProperties(d->physical, &fc, families);
    const VkPhysicalDeviceLimits *l = &d->properties.limits;
    if (!l->timestampComputeAndGraphics || l->timestampPeriod <= 0 || d->family >= fc || !families[d->family].timestampValidBits) return;
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP, FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS, 0};
    if (d->vk.createQueryPool(d->device, &qi, NULL, &d->queries)) d->queries = VK_NULL_HANDLE;
    d->ns_per_tick = l->timestampPeriod;
}

bool fx_rhi__vulkan_loader_available(void) {
    fx_vk_loader loader;
    if (fx_vk_open(&loader) != VK_SUCCESS) return false;
    fx_vk_close(&loader);
    return true;
}

fx_rhi_result fx_rhi__vulkan_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **out) {
    vkr_device *d = calloc(1, sizeof *d);
    if (!d) return FX_RHI_OUT_OF_MEMORY;
    d->patience = fx_rhi__patience_of(desc->software);
    if (desc->teller) d->teller = *desc->teller;
    fx_rhi_result r = FX_RHI_NO_DEVICE;
    vkr_candidate chosen;
    vkr_enabled on;
    uint32_t bindless = 0;
    if (fx_vk_open(&d->loader) == VK_SUCCESS && !fx_vk_load_global(&d->g, d->loader.get_instance_proc_addr, NULL) && !(r = make_instance(d, desc->debug, desc->vulkan)) &&
        !(r = pick_device(d, desc, &chosen)) && !(r = make_device(d, &chosen, &on, desc->vulkan)) && !(r = make_ring(d, bindless = bindless_textures(&on)))) {
        d->storage_range = d->properties.limits.maxStorageBufferRange;
        make_masks(d);
        open_pipeline_cache(d, desc->shader_cache);
        make_clock(d);
        d->upscaler = fx_rhi__ffx_open(FX_RHI__FFX_VULKAN);
        compute_caps(d, &on, bindless);
        r = fx_rhi__vk_make_dummies(d);
    }
    if (r) {
        close_device(d);
        return r;
    }
    *impl = d;
    *out = &vtable;
    return FX_RHI_OK;
}
