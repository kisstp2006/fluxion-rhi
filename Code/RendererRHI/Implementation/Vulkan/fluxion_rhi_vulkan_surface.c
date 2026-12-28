/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A window's swap chain: made for its size, present mode and colour space
 * when a pass first draws into the surface, made again when it no longer
 * fits; an image acquired by the first pass into it in a frame, shown by
 * present once what was drawn into it is done. Until that first pass only
 * its format and size are known. NVIDIA's driver presents through a Direct3D
 * 12 queue of its own and leaves work there that only the device's first
 * present finishes: with the Direct3D 12 debug layer on in the process, a
 * device that made a chain and never presented dies in vkDestroyDevice. */
#include "fluxion_rhi_vulkan.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan_win32.h>
#endif

enum { MOST_FORMATS = 64, MOST_MODES = 8 };

static void free_images(vkr_device *d, vkr_surface *s) {
    for (uint32_t i = 0; i < s->image_count; i++) {
        if (s->views[i]) d->vk.destroyImageView(d->device, s->views[i], NULL);
        if (s->rendered[i]) d->vk.destroySemaphore(d->device, s->rendered[i], NULL);
        s->views[i] = VK_NULL_HANDLE, s->rendered[i] = VK_NULL_HANDLE;
    }
    s->image_count = 0;
}

static uint32_t clamp(uint32_t v, uint32_t lo, uint32_t hi) { return v < lo ? lo : v > hi ? hi : v; }

/* The mode a wish comes to on this surface: FIFO, which every one has and
 * which waits for the display, where it has none of the wish's. */
static VkPresentModeKHR mode_for(vkr_device *d, VkSurfaceKHR surface, fx_rhi_present_mode want) {
    static const VkPresentModeKHR wishes[][2] = {
        [FX_RHI_PRESENT_ENABLED] = {VK_PRESENT_MODE_FIFO_KHR, VK_PRESENT_MODE_FIFO_KHR},
        [FX_RHI_PRESENT_DISABLED] = {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR},
        [FX_RHI_PRESENT_ADAPTIVE] = {VK_PRESENT_MODE_FIFO_RELAXED_KHR, VK_PRESENT_MODE_FIFO_RELAXED_KHR},
        [FX_RHI_PRESENT_MAILBOX] = {VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_MAILBOX_KHR},
    };
    VkPresentModeKHR modes[MOST_MODES];
    uint32_t count = MOST_MODES;
    if (want == FX_RHI_PRESENT_ENABLED || !d->in.getPhysicalDeviceSurfacePresentModesKHR ||
        d->in.getPhysicalDeviceSurfacePresentModesKHR(d->physical, surface, &count, modes) < 0)
        return VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t w = 0; w < 2; w++)
        for (uint32_t i = 0; i < count; i++)
            if (modes[i] == wishes[want][w]) return modes[i];
    return VK_PRESENT_MODE_FIFO_KHR;
}

/* The surface's format in a colour space: sRGB in RGBA where it has it and
 * BGRA where not; scRGB in half floats, linear; HDR10 in ten bits a channel,
 * PQ-encoded. NULL where it has none. */
static const VkSurfaceFormatKHR *format_in(const VkSurfaceFormatKHR *formats, uint32_t count, fx_rhi_color_space space) {
    static const VkSurfaceFormatKHR wanted[][2] = {
        [FX_RHI_COLOR_SPACE_SRGB] = {{VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}, {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}},
        [FX_RHI_COLOR_SPACE_SCRGB] = {{VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT},
                                      {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT}},
        [FX_RHI_COLOR_SPACE_HDR10] = {{VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT},
                                      {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT}},
    };
    for (uint32_t w = 0; w < 2; w++)
        for (uint32_t i = 0; i < count; i++)
            if (formats[i].format == wanted[space][w].format && formats[i].colorSpace == wanted[space][w].colorSpace) return &formats[i];
    return NULL;
}

/* Made (or made again in place of old) for the window's size, in its colour
 * space's format: a pipeline meets another than its own with a variant. A
 * phone held sideways is drawn upright and turned by the system. Without
 * make, only the format and size it would be made in. */
static fx_rhi_result build(vkr_device *d, vkr_surface *s, uint32_t want_width, uint32_t want_height, bool make) {
    if (!d->vk.createSwapchainKHR || !d->in.getPhysicalDeviceSurfaceCapabilitiesKHR || !d->in.getPhysicalDeviceSurfaceFormatsKHR) return FX_RHI_UNSUPPORTED;
    VkBool32 presents = VK_FALSE;
    if (d->in.getPhysicalDeviceSurfaceSupportKHR) d->in.getPhysicalDeviceSurfaceSupportKHR(d->physical, d->family, s->surface, &presents);
    if (!presents) return FX_RHI_UNSUPPORTED;
    VkSurfaceCapabilitiesKHR caps;
    VkResult vr = d->in.getPhysicalDeviceSurfaceCapabilitiesKHR(d->physical, s->surface, &caps);
    if (vr) return fx_rhi__vk_result(vr);
    VkSurfaceFormatKHR formats[MOST_FORMATS];
    uint32_t count = MOST_FORMATS;
    if (d->in.getPhysicalDeviceSurfaceFormatsKHR(d->physical, s->surface, &count, formats) < 0) return FX_RHI_FAILED;
    const VkSurfaceFormatKHR *chosen = format_in(formats, count, s->space);
    if (!chosen || !(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) return FX_RHI_UNSUPPORTED;

    bool turned = caps.currentTransform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
    bool upright = turned && (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
    uint32_t most_w = caps.maxImageExtent.width ? caps.maxImageExtent.width : 1, most_h = caps.maxImageExtent.height ? caps.maxImageExtent.height : 1;
    VkExtent2D extent;
    if (upright && want_width && want_height)
        extent = (VkExtent2D){clamp(want_width, caps.minImageExtent.width, most_w), clamp(want_height, caps.minImageExtent.height, most_h)};
    else if (upright && caps.currentExtent.width != UINT32_MAX)
        extent = (VkExtent2D){caps.currentExtent.height, caps.currentExtent.width};
    else if (caps.currentExtent.width != UINT32_MAX)
        extent = caps.currentExtent;
    else
        extent = (VkExtent2D){clamp(want_width ? want_width : 1, caps.minImageExtent.width, most_w), clamp(want_height ? want_height : 1, caps.minImageExtent.height, most_h)};
    if (!extent.width || !extent.height) return FX_RHI_UNSUPPORTED;
    if (!make) {
        s->format = chosen->format, s->width = extent.width, s->height = extent.height;
        return FX_RHI_OK;
    }
    uint32_t images = caps.minImageCount + 1;
    if (caps.maxImageCount && images > caps.maxImageCount) images = caps.maxImageCount;

    VkSwapchainKHR old = s->swapchain;
    VkSwapchainCreateInfoKHR ci = {
        VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR, NULL, 0, s->surface, images, chosen->format, chosen->colorSpace, extent, 1,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, NULL,
        upright ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR : caps.currentTransform,
        caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                                                                         : (VkCompositeAlphaFlagBitsKHR)(caps.supportedCompositeAlpha & -caps.supportedCompositeAlpha),
        mode_for(d, s->surface, s->want_mode), VK_TRUE, old,
    };
    vr = d->vk.createSwapchainKHR(d->device, &ci, NULL, &s->swapchain);
    /* The old one is retired by the new taking it, and only then destroyed. */
    if (old) d->vk.destroySwapchainKHR(d->device, old, NULL);
    if (vr) {
        s->swapchain = VK_NULL_HANDLE;
        return fx_rhi__vk_told(d, vr);
    }
    VkImage got[VKR_SWAP_IMAGES];
    count = VKR_SWAP_IMAGES;
    if ((vr = d->vk.getSwapchainImagesKHR(d->device, s->swapchain, &count, got)) < 0) return fx_rhi__vk_result(vr);
    VkSemaphoreCreateInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, NULL, 0};
    for (uint32_t i = 0; i < count; i++) {
        s->images[i] = got[i], s->drawn[i] = false;
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, NULL, 0, got[i], VK_IMAGE_VIEW_TYPE_2D, chosen->format, {0},
                                    vkr_range(VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1)};
        s->image_count = i + 1;
        if ((vr = d->vk.createImageView(d->device, &vi, NULL, &s->views[i])) || (vr = d->vk.createSemaphore(d->device, &si, NULL, &s->rendered[i])))
            return fx_rhi__vk_result(vr);
    }
    s->format = chosen->format, s->width = extent.width, s->height = extent.height;
    s->acquired = -1, s->mode = s->want_mode, s->stale = false;
    return FX_RHI_OK;
}

/* For a new size or mode, once nothing handed over uses it: an image acquired
 * and not yet shown is given up. The open recording is not handed over: no
 * acquired image is in it. Where no chain is made, nothing waits. */
static fx_rhi_result rebuild(vkr_device *d, vkr_surface *s, uint32_t width, uint32_t height, bool make) {
    if (s->swapchain) {
        if (!fx_rhi__vk_wait_idle(d)) return FX_RHI_DEVICE_LOST;
        free_images(d, s);
    }
    s->acquired = -1;
    return build(d, s, width, height, make);
}

/* For a new size or colour space: a chain made already is made again now, so
 * a failure shows here; one not made yet is left for the first pass. */
static fx_rhi_result refit(vkr_device *d, vkr_surface *s, uint32_t width, uint32_t height) {
    return rebuild(d, s, width, height, s->swapchain != VK_NULL_HANDLE);
}

static void release_surface(vkr_device *d, vkr_surface *s) {
    fx_rhi__vk_flush(d);
    if (fx_rhi__vk_wait_idle(d)) fx_rhi__vk_free_surface(d, s);
    else fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_SURFACE, .u.surface = s});
}

void fx_rhi__vk_free_surface(vkr_device *d, vkr_surface *s) {
    free_images(d, s);
    if (s->swapchain) d->vk.destroySwapchainKHR(d->device, s->swapchain, NULL);
    if (s->surface && d->in.destroySurfaceKHR) d->in.destroySurfaceKHR(d->instance, s->surface, NULL);
    free(s);
}

/* A window the platform names: an HWND on Windows. */
static VkSurfaceKHR native_surface(vkr_device *d, const fx_rhi_surface_desc *desc) {
    VkSurfaceKHR made = VK_NULL_HANDLE;
#if defined(_WIN32)
    PFN_vkCreateWin32SurfaceKHR create = (PFN_vkCreateWin32SurfaceKHR)d->in.createWin32SurfaceKHR;
    HINSTANCE instance = desc->native_instance ? (HINSTANCE)desc->native_instance : GetModuleHandleW(NULL);
    VkWin32SurfaceCreateInfoKHR ci = {VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR, NULL, 0, instance, (HWND)desc->native_window};
    if (create && desc->native_window && create(d->instance, &ci, NULL, &made)) made = VK_NULL_HANDLE;
#else
    (void)d, (void)desc;
#endif
    return made;
}

/* The caller's own surface, one the window makes from this instance, or one
 * of a native window. */
fx_rhi_result fx_rhi__vk_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native) {
    vkr_device *d = impl;
    VkSurfaceKHR made = VK_NULL_HANDLE;
    uint64_t given = desc->vulkan_surface;
    if (!given && desc->window && desc->window->make_vulkan_surface)
        given = desc->window->make_vulkan_surface(desc->window->context, (uintptr_t)d->instance, (const void *)d->loader.get_instance_proc_addr);
#if VK_USE_64_BIT_PTR_DEFINES
    made = (VkSurfaceKHR)(uintptr_t)given;
#else
    made = given;
#endif
    if (!made) made = native_surface(d, desc);
    if (!made) return desc->window || desc->native_window ? FX_RHI_UNSUPPORTED : FX_RHI_INVALID_ARGUMENT;
    vkr_surface *s = calloc(1, sizeof *s);
    if (!s) {
        d->in.destroySurfaceKHR(d->instance, made, NULL);
        return FX_RHI_OUT_OF_MEMORY;
    }
    s->surface = made;
    s->mode = s->want_mode = desc->present_mode;
    s->acquired = -1;
    fx_rhi_result r = build(d, s, desc->width, desc->height, false);
    if (r) {
        release_surface(d, s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_surface(void *impl, void *native) { release_surface(impl, native); }

/* What was drawn into it is handed over first. */
fx_rhi_result fx_rhi__vk_resize_surface(void *impl, void *native, uint32_t width, uint32_t height) {
    fx_rhi_result r = fx_rhi__vk_flush(impl);
    return r ? r : refit(impl, native, width, height);
}

void fx_rhi__vk_surface_size(void *impl, void *native, uint32_t size[2]) {
    (void)impl;
    const vkr_surface *s = native;
    size[0] = s->width, size[1] = s->height;
}

/* Made first where there is none yet, it no longer fits or another mode was
 * asked for; once more if the acquire finds it out of date. */
fx_rhi_result fx_rhi__vk_acquire(vkr_device *d, vkr_surface *s, VkSemaphore signal, bool *acquired) {
    *acquired = false;
    if (s->acquired >= 0) return FX_RHI_OK;
    fx_rhi_result r;
    if ((!s->swapchain || s->stale || s->mode != s->want_mode) && (r = rebuild(d, s, s->width, s->height, true))) return r;
    for (uint32_t tries = 0;; tries++) {
        uint32_t index;
        VkResult vr;
        fx_rhi__stall stall = {0};
        do vr = d->vk.acquireNextImageKHR(d->device, s->swapchain, vkr_step(d), signal, VK_NULL_HANDLE, &index);
        while (fx_rhi__vk_goes_on(d, &stall, vr));
        if (d->lost) return FX_RHI_DEVICE_LOST;
        if (vr == VK_ERROR_OUT_OF_DATE_KHR && !tries) {
            if ((r = rebuild(d, s, s->width, s->height, true))) return r;
            continue;
        }
        if (vr < 0) return fx_rhi__vk_result(vr);
        if (vr == VK_SUBOPTIMAL_KHR) s->stale = true;
        s->acquired = (int32_t)index;
        *acquired = true;
        return FX_RHI_OK;
    }
}

/* sRGB always; the others where the display takes them now (the instance
 * has VK_EXT_swapchain_colorspace, and the surface lists the format). */
uint32_t fx_rhi__vk_color_spaces(void *impl, void *native) {
    vkr_device *d = impl;
    const vkr_surface *s = native;
    VkSurfaceFormatKHR formats[MOST_FORMATS];
    uint32_t count = MOST_FORMATS, spaces = 1u << FX_RHI_COLOR_SPACE_SRGB;
    if (!d->hdr || d->in.getPhysicalDeviceSurfaceFormatsKHR(d->physical, s->surface, &count, formats) < 0) return spaces;
    for (uint32_t space = FX_RHI_COLOR_SPACE_SCRGB; space <= FX_RHI_COLOR_SPACE_HDR10; space++)
        if (format_in(formats, count, (fx_rhi_color_space)space)) spaces |= 1u << space;
    return spaces;
}

/* The chain made again in the space's format, after what was drawn into it;
 * back in sRGB where that cannot be made after all. */
fx_rhi_result fx_rhi__vk_set_color_space(void *impl, void *native, fx_rhi_color_space space) {
    vkr_device *d = impl;
    vkr_surface *s = native;
    fx_rhi_result r = fx_rhi__vk_flush(d);
    if (r) return r;
    s->space = space;
    if (!(r = refit(d, s, s->width, s->height))) return FX_RHI_OK;
    s->space = FX_RHI_COLOR_SPACE_SRGB;
    fx_rhi_result back = refit(d, s, s->width, s->height);
    return back ? back : FX_RHI_UNSUPPORTED;
}

fx_rhi_format fx_rhi__vk_surface_format(void *impl, void *native) {
    (void)impl;
    switch (((const vkr_surface *)native)->format) {
    case VK_FORMAT_B8G8R8A8_UNORM: return FX_RHI_BGRA8_UNORM;
    case VK_FORMAT_R16G16B16A16_SFLOAT: return FX_RHI_RGBA16_FLOAT;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return FX_RHI_RGB10A2_UNORM;
    default: return FX_RHI_RGBA8_UNORM;
    }
}

/* What was drawn into the image goes to the queue, an empty submission
 * signals after it, and the present waits for that. A frame that drew
 * nothing into the surface shows nothing. The mode is the next acquire's. */
fx_rhi_result fx_rhi__vk_present(void *impl, void *native, fx_rhi_present_mode mode) {
    vkr_device *d = impl;
    vkr_surface *s = native;
    s->want_mode = mode;
    fx_rhi__vk_frame_shown(d);
    if (s->acquired < 0) return d->lost ? FX_RHI_DEVICE_LOST : FX_RHI_OK;
    uint32_t index = (uint32_t)s->acquired;
    s->acquired = -1;
    fx_rhi_result r = fx_rhi__vk_flush(d);
    if (r) return r;
    VkSubmitInfo signal = {VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 0, NULL, 1, &s->rendered[index]};
    VkResult vr = d->vk.queueSubmit(d->queue, 1, &signal, VK_NULL_HANDLE);
    if (vr) return fx_rhi__vk_told(d, vr);
    VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, NULL, 1, &s->rendered[index], 1, &s->swapchain, &index, NULL};
    vr = d->vk.queuePresentKHR(d->queue, &pi);
    if (vr == VK_ERROR_OUT_OF_DATE_KHR || vr == VK_SUBOPTIMAL_KHR) s->stale = true;
    else if (vr) return fx_rhi__vk_told(d, vr);
    return FX_RHI_OK;
}
