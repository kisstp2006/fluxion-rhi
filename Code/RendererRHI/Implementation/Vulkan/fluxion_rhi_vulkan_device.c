/* SPDX-License-Identifier: BSL-1.0 */
/* Opening: the loader, an instance with every surface extension the loader
 * has, the device that draws best with dynamic rendering, its one graphics
 * queue, the ring, the one pipeline layout, the pipeline cache and the clock.
 * What the device can do, its timings, closing. */
#include "fluxion_rhi_vulkan.h"

#include <math.h>

static const VkFormat formats[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_R8_UNORM] = VK_FORMAT_R8_UNORM,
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

/* Each format as the device says it is sampled, filtered, drawn into and
 * blended; a chain of levels blitted down where it blits both ways,
 * filtered. A compressed format is sampled only, where its family was
 * turned on; depth is drawn into and read where it can be: a shadow map. */
static void compute_caps(vkr_device *d, const VkPhysicalDeviceFeatures *on) {
    const VkPhysicalDeviceLimits *l = &d->properties.limits;
    fx_rhi_caps *c = &d->caps;
    uint32_t colors = l->maxColorAttachments < FX_RHI_MAX_COLOR_ATTACHMENTS ? l->maxColorAttachments : FX_RHI_MAX_COLOR_ATTACHMENTS;
    c->limits = (fx_rhi_limits){
        l->maxImageDimension2D, l->maxImageDimension3D, l->maxImageDimensionCube, l->maxImageArrayLayers,
        on->samplerAnisotropy ? (uint32_t)floorf(l->maxSamplerAnisotropy) : 1, colors,
        l->minUniformBufferOffsetAlignment ? (uint32_t)l->minUniformBufferOffsetAlignment : 1,
    };
    c->features = FX_RHI_FEATURE_SAMPLER_BORDER | FX_RHI_FEATURE_SAMPLER_LOD_BIAS | FX_RHI_FEATURE_COMPRESSED_PARTIAL_BLOCKS |
                  (d->queries ? FX_RHI_FEATURE_TIMESTAMPS : 0);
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
                             (has & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT ? FX_RHI_FORMAT_BLENDABLE : 0) | (blits ? FX_RHI_FORMAT_GENERATE_MIPS : 0));
        s->sample_counts = drawn ? color_counts : 1;
        s->dimensions = 1 << FX_RHI_D2 | 1 << FX_RHI_D2_ARRAY | 1 << FX_RHI_CUBE | 1 << FX_RHI_D3;
    }
}

static const char *renderer(void *impl) { return ((vkr_device *)impl)->renderer; }
static void caps(void *impl, fx_rhi_caps *out) { *out = ((vkr_device *)impl)->caps; }

static bool vulkan_instance(void *impl, uintptr_t *instance, const void **gipa) {
    vkr_device *d = impl;
    *instance = (uintptr_t)d->instance;
    *gipa = (const void *)d->loader.get_instance_proc_addr;
    return true;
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
        if (r != VK_SUCCESS && r != VK_NOT_READY) break;
        bool done = true;
        for (uint32_t m = 0; m < FX_RHI_MAX_TIMESTAMPS; m++)
            if (kept >> m & 1) done &= pairs[m][1] != 0, ticks[m] = pairs[m][0];
        if (!done) break;
        fx_rhi_timing_read(&d->timing, set);
        fx_rhi_timings_of_ticks(out, ticks, kept, d->ns_per_tick);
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

void fx_rhi__vk_save_pipeline_cache(vkr_device *d) {
    if (!d->pipelines_unsaved || !d->pipeline_cache || !d->has_cache || !d->cache.store) return;
    d->pipelines_unsaved = 0;
    size_t size = 0;
    if (d->vk.getPipelineCacheData(d->device, d->pipeline_cache, &size, NULL) || !size) return;
    uint8_t *bytes = malloc(sizeof cache_magic + size);
    if (!bytes) return;
    memcpy(bytes, cache_magic, sizeof cache_magic);
    if (!d->vk.getPipelineCacheData(d->device, d->pipeline_cache, &size, bytes + sizeof cache_magic))
        d->cache.store(d->cache.context, d->cache_key, bytes, sizeof cache_magic + size);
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

static void close_device(void *impl) {
    vkr_device *d = impl;
    if (d->device) {
        fx_rhi__vk_flush(d);
        fx_rhi__vk_wait_idle(d);
        fx_rhi__vk_save_pipeline_cache(d);
        fx_rhi__vk_free_dummies(d);
        fx_rhi__vk_collect(d);
        fx_rhi__vk_free_version(d, &d->landing);
        for (uint32_t i = 0; i < VKR_SLOTS; i++) {
            vkr_slot *s = &d->slots[i];
            for (uint32_t p = 0; p < s->pool_count; p++) d->vk.destroyDescriptorPool(d->device, s->pools[p], NULL);
            free(s->pools);
            fx_rhi__vk_free_version(d, &s->arena);
            if (s->fence) d->vk.destroyFence(d->device, s->fence, NULL);
            for (uint32_t a = 0; a < VKR_SURFACES; a++)
                if (s->acquires[a]) d->vk.destroySemaphore(d->device, s->acquires[a], NULL);
        }
        if (d->queries) d->vk.destroyQueryPool(d->device, d->queries, NULL);
        if (d->layout) d->vk.destroyPipelineLayout(d->device, d->layout, NULL);
        if (d->uniform_layout) d->vk.destroyDescriptorSetLayout(d->device, d->uniform_layout, NULL);
        if (d->texture_layout) d->vk.destroyDescriptorSetLayout(d->device, d->texture_layout, NULL);
        if (d->command_pool) d->vk.destroyCommandPool(d->device, d->command_pool, NULL);
        if (d->pipeline_cache) d->vk.destroyPipelineCache(d->device, d->pipeline_cache, NULL);
        d->vk.destroyDevice(d->device, NULL);
    }
    free(d->graves);
    if (d->instance) d->in.destroyInstance(d->instance, NULL);
    if (d->loader.library) fx_vk_close(&d->loader);
    free(d);
}

static const fx_rhi_backend_vtable vtable = {
    .close = close_device,
    .renderer = renderer,
    .caps = caps,
    .create_buffer = fx_rhi__vk_create_buffer,
    .destroy_buffer = fx_rhi__vk_destroy_buffer,
    .update_buffer = fx_rhi__vk_update_buffer,
    .create_texture = fx_rhi__vk_create_texture,
    .destroy_texture = fx_rhi__vk_destroy_texture,
    .write_texture = fx_rhi__vk_write_texture,
    .read_texture = fx_rhi__vk_read_texture,
    .create_sampler = fx_rhi__vk_create_sampler,
    .destroy_sampler = fx_rhi__vk_destroy_sampler,
    .create_shader = fx_rhi__vk_create_shader,
    .destroy_shader = fx_rhi__vk_destroy_shader,
    .create_pipeline = fx_rhi__vk_create_pipeline,
    .destroy_pipeline = fx_rhi__vk_destroy_pipeline,
    .create_surface = fx_rhi__vk_create_surface,
    .destroy_surface = fx_rhi__vk_destroy_surface,
    .resize_surface = fx_rhi__vk_resize_surface,
    .surface_size = fx_rhi__vk_surface_size,
    .present = fx_rhi__vk_present,
    .submit = fx_rhi__vk_submit,
    .timings = timings,
    .vulkan_instance = vulkan_instance,
};

/* ---- Opening ------------------------------------------------------------ */

enum { MOST_EXTENSIONS = 512, MOST_DEVICES = 16 };

/* VK_KHR_surface and every VK_KHR_*_surface the loader has (so no platform
 * of its own here), portability enumeration where there is one (MoltenVK),
 * and the validation layer when asked for and installed. */
static fx_rhi_result make_instance(vkr_device *d, bool debug) {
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
    VkResult r = d->g.createInstance(&ci, NULL, &d->instance);
    free(have);
    if (r) return r == VK_ERROR_INCOMPATIBLE_DRIVER ? FX_RHI_NO_DEVICE : fx_rhi__vk_result(r);
    return fx_vk_load_instance(&d->in, d->loader.get_instance_proc_addr, d->instance, NULL) ? FX_RHI_NO_DEVICE : FX_RHI_OK;
}

typedef struct vkr_candidate {
    VkPhysicalDevice physical;
    VkPhysicalDeviceProperties properties;
    uint32_t family;
    bool needs_extension, swapchain, portability;
} vkr_candidate;

/* Dynamic rendering, a graphics queue: Vulkan 1.3, or 1.2 with the extension. */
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
    free(have);
    VkPhysicalDeviceDynamicRenderingFeatures dr = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &dr};
    if (dynamic) d->in.getPhysicalDeviceFeatures2(pd, &f2);
    if (!dr.dynamicRendering) return false;
    VkQueueFamilyProperties families[32];
    uint32_t fc = 32;
    d->in.getPhysicalDeviceQueueFamilyProperties(pd, &fc, families);
    out->family = fx_vk_queue_family(families, fc, VK_QUEUE_GRAPHICS_BIT);
    return out->family != UINT32_MAX;
}

/* A discrete card first, then integrated, virtual, anything; software asks
 * for a CPU one alone. */
static fx_rhi_result pick_device(vkr_device *d, bool software, vkr_candidate *chosen) {
    VkPhysicalDevice all[MOST_DEVICES];
    uint32_t count = MOST_DEVICES;
    VkResult r = d->in.enumeratePhysicalDevices(d->instance, &count, all);
    if (r && r != VK_INCOMPLETE) return fx_rhi__vk_result(r);
    static const int rank[] = {[VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU] = 4, [VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU] = 3,
                               [VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU] = 2, [VK_PHYSICAL_DEVICE_TYPE_CPU] = 1, [VK_PHYSICAL_DEVICE_TYPE_OTHER] = 1};
    int best = 0;
    for (uint32_t i = 0; i < count; i++) {
        vkr_candidate c;
        if (!usable(d, all[i], &c)) continue;
        bool cpu = c.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
        if (software != cpu) continue;
        int score = c.properties.deviceType <= VK_PHYSICAL_DEVICE_TYPE_CPU ? rank[c.properties.deviceType] : 1;
        if (score > best) best = score, *chosen = c;
    }
    return best ? FX_RHI_OK : FX_RHI_NO_DEVICE;
}

static fx_rhi_result make_device(vkr_device *d, const vkr_candidate *c, VkPhysicalDeviceFeatures *on) {
    d->physical = c->physical, d->properties = c->properties, d->family = c->family;
    VkPhysicalDeviceFeatures offered;
    d->in.getPhysicalDeviceFeatures(d->physical, &offered);
    *on = (VkPhysicalDeviceFeatures){0};
    on->samplerAnisotropy = offered.samplerAnisotropy;
    on->textureCompressionBC = offered.textureCompressionBC;
    on->textureCompressionETC2 = offered.textureCompressionETC2;
    on->textureCompressionASTC_LDR = offered.textureCompressionASTC_LDR;
    const char *extensions[3];
    uint32_t n = 0;
    if (c->swapchain) extensions[n++] = VK_KHR_SWAPCHAIN_EXTENSION_NAME;
    if (c->needs_extension) extensions[n++] = VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME;
    if (c->portability) extensions[n++] = "VK_KHR_portability_subset";
    float priority = 1;
    VkDeviceQueueCreateInfo queue = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, d->family, 1, &priority};
    VkPhysicalDeviceDynamicRenderingFeatures dr = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES, NULL, VK_TRUE};
    VkDeviceCreateInfo ci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &dr, 0, 1, &queue, 0, NULL, n, extensions, on};
    VkResult r = d->in.createDevice(d->physical, &ci, NULL, &d->device);
    if (r) return fx_rhi__vk_result(r);
    if (fx_vk_load_device(&d->vk, d->in.getDeviceProcAddr, d->device, NULL) || !d->vk.cmdBeginRendering || !d->vk.cmdEndRendering) return FX_RHI_NO_DEVICE;
    d->vk.getDeviceQueue(d->device, d->family, 0, &d->queue);
    d->in.getPhysicalDeviceMemoryProperties(d->physical, &d->memory);
    d->unified = d->properties.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
    d->uniform_range = d->properties.limits.maxUniformBufferRange;
    memcpy(d->renderer, d->properties.deviceName, sizeof d->renderer);
    return FX_RHI_OK;
}

/* The ring's command buffers, fences and semaphores; set 0 a uniform buffer
 * a slot, set 1 a combined image sampler a slot, every stage seeing each. */
static fx_rhi_result make_ring(vkr_device *d) {
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, NULL, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, d->family};
    VkResult r = d->vk.createCommandPool(d->device, &pi, NULL, &d->command_pool);
    VkCommandBuffer cmds[VKR_SLOTS];
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, d->command_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VKR_SLOTS};
    if (!r) r = d->vk.allocateCommandBuffers(d->device, &ai, cmds);
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkSemaphoreCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (uint32_t i = 0; i < VKR_SLOTS && !r; i++) {
        d->slots[i].cmd = cmds[i];
        r = d->vk.createFence(d->device, &fi, NULL, &d->slots[i].fence);
        for (uint32_t a = 0; a < VKR_SURFACES && !r; a++) r = d->vk.createSemaphore(d->device, &si, NULL, &d->slots[i].acquires[a]);
    }
    VkDescriptorSetLayoutBinding bindings[VKR_TEXTURE_SLOTS];
    for (uint32_t kind = 0; kind < 2 && !r; kind++) {
        uint32_t count = kind ? VKR_TEXTURE_SLOTS : VKR_UNIFORM_SLOTS;
        for (uint32_t i = 0; i < count; i++)
            bindings[i] = (VkDescriptorSetLayoutBinding){
                i, kind ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, count, bindings};
        r = d->vk.createDescriptorSetLayout(d->device, &li, NULL, kind ? &d->texture_layout : &d->uniform_layout);
    }
    VkDescriptorSetLayout sets[2] = {d->uniform_layout, d->texture_layout};
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 2, sets, 0, NULL};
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
    fx_rhi_result r = FX_RHI_NO_DEVICE;
    vkr_candidate chosen;
    VkPhysicalDeviceFeatures on;
    if (fx_vk_open(&d->loader) == VK_SUCCESS && !fx_vk_load_global(&d->g, d->loader.get_instance_proc_addr, NULL) && !(r = make_instance(d, desc->debug)) &&
        !(r = pick_device(d, desc->software, &chosen)) && !(r = make_device(d, &chosen, &on)) && !(r = make_ring(d))) {
        open_pipeline_cache(d, desc->shader_cache);
        make_clock(d);
        compute_caps(d, &on);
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
