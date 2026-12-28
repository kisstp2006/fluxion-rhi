/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Pictures and fences another program shares, opened: they are made on
 * Direct3D 12, whose image is this device's memory and whose fence is a
 * timeline semaphore here. Windows alone has them. */
#include "fluxion_rhi_vulkan.h"

#if FX_PLATFORM_WINDOWS
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# include <windows.h>
# include <vulkan/vulkan_win32.h>

#define VKR_OF_DEVICE(name) ((PFN_##name)d->in.getDeviceProcAddr(d->device, #name))
#define VKR_OF_INSTANCE(name) ((PFN_##name)d->loader.get_instance_proc_addr(d->instance, #name))

bool fx_rhi__vk_opens_shared(const vkr_device *d) {
    PFN_vkGetPhysicalDeviceExternalSemaphoreProperties semaphore_properties = VKR_OF_INSTANCE(vkGetPhysicalDeviceExternalSemaphoreProperties);
    if (!semaphore_properties || !d->more.getSemaphoreCounterValue || !d->more.waitSemaphores || !VKR_OF_DEVICE(vkImportSemaphoreWin32HandleKHR)) return false;
    VkSemaphoreTypeCreateInfo timeline = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkPhysicalDeviceExternalSemaphoreInfo asked = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, &timeline,
                                                   VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT};
    VkExternalSemaphoreProperties has = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    semaphore_properties(d->physical, &asked, &has);
    return has.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
}

/* Whether the driver opens Direct3D 12's images of this description. */
static bool opens(const vkr_device *d, const VkImageCreateInfo *image) {
    PFN_vkGetPhysicalDeviceImageFormatProperties2 image_properties = VKR_OF_INSTANCE(vkGetPhysicalDeviceImageFormatProperties2);
    if (!image_properties) return false;
    VkPhysicalDeviceExternalImageFormatInfo outside = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO, NULL,
                                                       VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT};
    VkPhysicalDeviceImageFormatInfo2 asked = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &outside, image->format,
                                              image->imageType, image->tiling, image->usage, image->flags};
    VkExternalImageFormatProperties has = {.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 found = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, .pNext = &has};
    return !image_properties(d->physical, &asked, &found) &&
           (has.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);
}

/* The other program's memory under the image, which has it for itself. */
static fx_rhi_result import_memory(vkr_device *d, VkImage image, HANDLE handle, VkDeviceMemory *out) {
    VkMemoryRequirements need;
    d->vk.getImageMemoryRequirements(d->device, image, &need);
    /* A driver that does not say which memory the handle is of lets the image say. */
    PFN_vkGetMemoryWin32HandlePropertiesKHR handle_properties = VKR_OF_DEVICE(vkGetMemoryWin32HandlePropertiesKHR);
    VkMemoryWin32HandlePropertiesKHR of = {.sType = VK_STRUCTURE_TYPE_MEMORY_WIN32_HANDLE_PROPERTIES_KHR};
    if (handle_properties && !handle_properties(d->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, handle, &of) &&
        (need.memoryTypeBits & of.memoryTypeBits))
        need.memoryTypeBits &= of.memoryTypeBits;
    int32_t type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0) type = fx_rhi__vk_memory_type(d, need.memoryTypeBits, 0);
    if (type < 0) return FX_RHI_FAILED;
    VkMemoryDedicatedAllocateInfo alone = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, NULL, image, VK_NULL_HANDLE};
    VkImportMemoryWin32HandleInfoKHR taken = {VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR, &alone,
                                              VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT, handle, NULL};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &taken, need.size, (uint32_t)type};
    if (d->vk.allocateMemory(d->device, &ai, NULL, out)) return FX_RHI_FAILED;
    return fx_rhi__vk_result(d->vk.bindImageMemory(d->device, image, *out, 0));
}

/* It waits where shaders read it, or, drawn into alone, in the general
 * layout: the one that is Direct3D's common state. */
fx_rhi_result fx_rhi__vk_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native) {
    vkr_device *d = impl;
    bool sampled = desc->usage & FX_RHI_USAGE_SAMPLED, drawn = desc->usage & FX_RHI_USAGE_RENDER_TARGET;
    VkExternalMemoryImageCreateInfo outside = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, NULL, VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT};
    VkImageCreateInfo ii = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &outside, .imageType = VK_IMAGE_TYPE_2D, .format = fx_rhi__vk_format(desc->format),
        .extent = {desc->width, desc->height, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (sampled ? VK_IMAGE_USAGE_SAMPLED_BIT : 0) |
                 (drawn ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0),
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (!ii.format || !opens(d, &ii)) return FX_RHI_UNSUPPORTED;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    vkr_texture *t = NULL;
    fx_rhi_result r = fx_rhi__vk_result(d->vk.createImage(d->device, &ii, NULL, &image));
    if (!r) r = import_memory(d, image, (HANDLE)handle, &memory);
    if (!r) r = fx_rhi__vk_adopt(d, image, desc, sampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL, &t);
    if (r) {
        if (image) d->vk.destroyImage(d->device, image, NULL);
        if (memory) d->vk.freeMemory(d->device, memory, NULL);
        return r;
    }
    t->opened = true, t->memory = memory;
    if ((r = fx_rhi__vk_settle_texture(d, t, desc))) {
        fx_rhi__vk_destroy_texture(d, t);
        return r;
    }
    *native = t;
    return FX_RHI_OK;
}

/* ---- Fences ------------------------------------------------------------- */

typedef struct vkr_shared_fence {
    VkSemaphore semaphore;
    uint64_t signalled; /* the last value this device's queue was told to signal */
} vkr_shared_fence;

fx_rhi_result fx_rhi__vk_open_shared_fence(void *impl, uintptr_t handle, void **native) {
    vkr_device *d = impl;
    vkr_shared_fence *kept = calloc(1, sizeof *kept);
    if (!kept) return FX_RHI_OUT_OF_MEMORY;
    VkSemaphoreTypeCreateInfo timeline = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, NULL, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &timeline, 0};
    VkResult vr = d->vk.createSemaphore(d->device, &si, NULL, &kept->semaphore);
    if (!vr) {
        VkImportSemaphoreWin32HandleInfoKHR taken = {VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR, NULL, kept->semaphore, 0,
                                                     VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT, (HANDLE)handle, NULL};
        vr = VKR_OF_DEVICE(vkImportSemaphoreWin32HandleKHR)(d->device, &taken);
    }
    if (vr) {
        fx_rhi__vk_destroy_shared_fence(d, kept);
        return FX_RHI_FAILED;
    }
    *native = kept;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_shared_fence(void *impl, void *native) {
    vkr_device *d = impl;
    vkr_shared_fence *kept = native;
    if (kept->signalled) fx_rhi__vk_wait_semaphore(d, kept->semaphore, kept->signalled);
    if (kept->semaphore && !d->given_up) d->vk.destroySemaphore(d->device, kept->semaphore, NULL); /* a card given up may signal it yet */
    free(kept);
}

fx_rhi_result fx_rhi__vk_signal_shared_fence(void *impl, void *native, uint64_t value) {
    vkr_device *d = impl;
    vkr_shared_fence *kept = native;
    fx_rhi_result r = fx_rhi__vk_flush(d);
    if (r) return r;
    /* A submit of nothing signals behind everything submitted before it. */
    VkTimelineSemaphoreSubmitInfo values = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, 0, NULL, 1, &value};
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &values, 0, NULL, NULL, 0, NULL, 1, &kept->semaphore};
    VkResult vr = d->vk.queueSubmit(d->queue, 1, &submit, VK_NULL_HANDLE);
    if (vr) return fx_rhi__vk_told(d, vr);
    kept->signalled = value;
    return FX_RHI_OK;
}

uint64_t fx_rhi__vk_shared_fence_value(void *impl, void *native) {
    vkr_device *d = impl;
    uint64_t value = 0;
    return d->more.getSemaphoreCounterValue(d->device, ((vkr_shared_fence *)native)->semaphore, &value) ? UINT64_MAX : value;
}
#endif
