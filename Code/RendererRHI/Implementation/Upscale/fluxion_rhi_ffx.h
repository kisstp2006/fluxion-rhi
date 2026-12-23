/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* AMD FidelityFX Super Resolution 3.1 for the Direct3D 12 and Vulkan
 * backends, through the API the signed libraries of AMD's FidelityFX SDK
 * 1.1.4 (MIT) export: opened from the folder of the module this library is
 * in, never from the current directory, and asked for an upscale into a
 * backend's own command list with its own resources. */
#ifndef FLUXION_RHI_FFX_H
#define FLUXION_RHI_FFX_H

#include "fluxion_rhi_backend.h"

/* Which of AMD's libraries: the one for Direct3D 12, or for Vulkan. */
typedef enum fx_rhi__ffx_api { FX_RHI__FFX_D3D12 = 0, FX_RHI__FFX_VULKAN } fx_rhi__ffx_api;

typedef struct fx_rhi__ffx fx_rhi__ffx;

/* The device as the library is told it: Direct3D 12's ID3D12Device; or
 * Vulkan's VkDevice, VkPhysicalDevice and vkGetDeviceProcAddr. */
typedef struct fx_rhi__ffx_device {
    void *device, *physical_device;
    void (*(*get_device_proc_addr)(void *device, const char *name))(void);
} fx_rhi__ffx_device;

/* One of an upscale's textures: the ID3D12Resource or VkImage, and what it
 * is. The backend has it where a shader reads it (colour, depth, motion) or
 * writes it (the output) when it asks, and it is there again afterwards. */
typedef struct fx_rhi__ffx_image {
    void *resource;
    fx_rhi_format format;
    uint32_t width, height;
} fx_rhi__ffx_image;

enum { FX_RHI__FFX_COLOR = 0, FX_RHI__FFX_DEPTH, FX_RHI__FFX_MOTION, FX_RHI__FFX_OUTPUT, FX_RHI__FFX_IMAGES };

/* How many upscales of one history the library bears unfinished, the one
 * being recorded among them. It never waits: on Vulkan, recording one lets go
 * of the views the third before it reads, and a little later writes over the
 * descriptors and constants of older ones. */
enum { FX_RHI__FFX_AHEAD = 3 };

/* An output's frames before: the library's context, what it was made for,
 * and the serials of the recordings its last upscales went into, which a
 * backend that batches submits keeps here, the oldest of them next. */
typedef struct fx_rhi__ffx_history {
    void *context;
    uint32_t flags, render_width, render_height, output_width, output_height;
    uint64_t serials[FX_RHI__FFX_AHEAD];
    uint32_t next;
} fx_rhi__ffx_history;

/* The library for the API, or NULL where it is not beside this module, lacks
 * an entry point, or this platform has none. */
fx_rhi__ffx *fx_rhi__ffx_open(fx_rhi__ffx_api api);
void fx_rhi__ffx_close(fx_rhi__ffx *ffx);

/* The upscale recorded into command_list (an ID3D12GraphicsCommandList or a
 * VkCommandBuffer), its history made the first time: *history is the
 * output's, NULL until its first upscale. */
fx_rhi_result fx_rhi__ffx_upscale(fx_rhi__ffx *ffx, const fx_rhi__ffx_device *device, fx_rhi__ffx_history **history, void *command_list,
                                  const fx_rhi_upscale_desc *desc, const fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES]);

/* Whether a history can take this upscale: none yet, or one made for its
 * flags and the sizes of its textures. One that cannot is let go first. */
bool fx_rhi__ffx_fits(const fx_rhi__ffx_history *history, const fx_rhi_upscale_desc *desc, const fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES]);

/* A history let go, once the GPU is done with what it recorded. */
void fx_rhi__ffx_forget(fx_rhi__ffx *ffx, fx_rhi__ffx_history *history);

#endif
