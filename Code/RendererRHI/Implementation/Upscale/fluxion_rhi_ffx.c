/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* AMD FidelityFX Super Resolution 3.1 through its libraries' C API: the
 * declarations here are this library's own, laid out as the API's headers
 * lay them out, with the numbers they give. */
#include "fluxion_rhi_ffx.h"

#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# include <windows.h>
#endif

/* ---- The API's pieces --------------------------------------------------- */

/* What starts every description: its kind, and the next one chained to it. */
typedef struct ffx_header {
    uint64_t type;
    struct ffx_header *next;
} ffx_header;

typedef struct ffx_size { uint32_t width, height; } ffx_size;
typedef struct ffx_point { float x, y; } ffx_point;

typedef struct ffx_resource_description {
    uint32_t type, format, width, height, depth, mip_count, flags, usage;
} ffx_resource_description;

typedef struct ffx_resource {
    void *resource;
    ffx_resource_description description;
    uint32_t state;
} ffx_resource;

typedef struct ffx_create_upscale {
    ffx_header header;
    uint32_t flags;
    ffx_size most_render, most_output;
    void (*message)(uint32_t type, const wchar_t *text);
} ffx_create_upscale;

typedef struct ffx_create_d3d12 {
    ffx_header header;
    void *device;
} ffx_create_d3d12;

typedef struct ffx_create_vulkan {
    ffx_header header;
    void *device, *physical_device;
    void (*(*get_device_proc_addr)(void *device, const char *name))(void);
} ffx_create_vulkan;

typedef struct ffx_dispatch_upscale {
    ffx_header header;
    void *command_list;
    ffx_resource color, depth, motion, exposure, reactive, transparency, output;
    ffx_point jitter, motion_scale;
    ffx_size render, output_size;
    bool sharpen;
    float sharpness, frame_milliseconds, pre_exposure;
    bool reset;
    float near_plane, far_plane, vertical_fov, metres_per_unit;
    uint32_t flags;
} ffx_dispatch_upscale;

typedef uint32_t (*ffx_create_context_fn)(void **context, ffx_header *desc, const void *allocation);
typedef uint32_t (*ffx_destroy_context_fn)(void **context, const void *allocation);
typedef uint32_t (*ffx_dispatch_fn)(void **context, const ffx_header *desc);

enum {
    FFX_RETURN_OK = 0,
    FFX_CREATE_UPSCALE = 0x00010000u,
    FFX_DISPATCH_UPSCALE = 0x00010001u,
    FFX_CREATE_BACKEND_D3D12 = 0x2u,
    FFX_CREATE_BACKEND_VULKAN = 0x3u,
    /* The context's flags. */
    FFX_UPSCALE_HIGH_DYNAMIC_RANGE = 1u << 0,
    FFX_UPSCALE_DEPTH_INVERTED = 1u << 3,
    FFX_UPSCALE_DEPTH_INFINITE = 1u << 4,
    FFX_UPSCALE_AUTO_EXPOSURE = 1u << 5,
    FFX_UPSCALE_DYNAMIC_RESOLUTION = 1u << 6,
    /* A resource's kind, use and state. */
    FFX_RESOURCE_TEXTURE2D = 2,
    FFX_USAGE_READ_ONLY = 0,
    FFX_USAGE_UAV = 1u << 1,
    FFX_USAGE_DEPTH_TARGET = 1u << 2,
    FFX_STATE_UNORDERED_ACCESS = 1u << 1,
    FFX_STATE_PIXEL_COMPUTE_READ = (1u << 2) | (1u << 3),
    /* Formats. */
    FFX_FORMAT_UNKNOWN = 0,
    FFX_FORMAT_RGBA32_FLOAT = 3,
    FFX_FORMAT_RGBA16_FLOAT = 4,
    FFX_FORMAT_RG32_FLOAT = 6,
    FFX_FORMAT_RGBA8_UNORM = 10,
    FFX_FORMAT_RG11B10_FLOAT = 16,
    FFX_FORMAT_RGB10A2_UNORM = 17,
    FFX_FORMAT_RG16_FLOAT = 18,
    FFX_FORMAT_R32_FLOAT = 28,
};

/* ---- The library -------------------------------------------------------- */

struct fx_rhi__ffx {
    void *library;
    fx_rhi__ffx_api api;
    ffx_create_context_fn create_context;
    ffx_destroy_context_fn destroy_context;
    ffx_dispatch_fn dispatch;
};

#ifdef _WIN32

/* The library by its full path in the folder of the module this code is in,
 * so neither the current directory nor PATH can put another in its place; its
 * own dependencies are looked for beside it. */
static void *open_beside(const wchar_t *name) {
    HMODULE self = NULL;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCWSTR)(void *)&open_beside, &self))
        return NULL;
    wchar_t path[MAX_PATH + 64];
    DWORD length = GetModuleFileNameW(self, path, MAX_PATH);
    if (length == 0 || length >= MAX_PATH) return NULL;
    while (length > 0 && path[length - 1] != L'\\' && path[length - 1] != L'/') length--;
    size_t name_length = wcslen(name);
    if (length + name_length + 1 > sizeof path / sizeof *path) return NULL;
    memcpy(path + length, name, (name_length + 1) * sizeof *name);
    return LoadLibraryExW(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
}

static void *symbol(void *library, const char *name) { return (void *)GetProcAddress((HMODULE)library, name); }
static void close_library(void *library) { FreeLibrary((HMODULE)library); }

#else

static void *open_beside(const wchar_t *name) {
    (void)name;
    return NULL;
}
static void *symbol(void *library, const char *name) {
    (void)library, (void)name;
    return NULL;
}
static void close_library(void *library) { (void)library; }

#endif

fx_rhi__ffx *fx_rhi__ffx_open(fx_rhi__ffx_api api) {
    void *library = open_beside(api == FX_RHI__FFX_D3D12 ? L"amd_fidelityfx_dx12.dll" : L"amd_fidelityfx_vk.dll");
    if (!library) return NULL;
    fx_rhi__ffx *ffx = calloc(1, sizeof *ffx);
    if (ffx) {
        ffx->library = library;
        ffx->api = api;
        ffx->create_context = (ffx_create_context_fn)symbol(library, "ffxCreateContext");
        ffx->destroy_context = (ffx_destroy_context_fn)symbol(library, "ffxDestroyContext");
        ffx->dispatch = (ffx_dispatch_fn)symbol(library, "ffxDispatch");
    }
    if (!ffx || !ffx->create_context || !ffx->destroy_context || !ffx->dispatch) {
        free(ffx);
        close_library(library);
        return NULL;
    }
    return ffx;
}

void fx_rhi__ffx_close(fx_rhi__ffx *ffx) {
    if (!ffx) return;
    close_library(ffx->library);
    free(ffx);
}

/* ---- Upscaling ---------------------------------------------------------- */

static uint32_t format_of(fx_rhi_format format) {
    switch (format) {
    case FX_RHI_RGBA32_FLOAT: return FFX_FORMAT_RGBA32_FLOAT;
    case FX_RHI_RGBA16_FLOAT: return FFX_FORMAT_RGBA16_FLOAT;
    case FX_RHI_RG32_FLOAT: return FFX_FORMAT_RG32_FLOAT;
    case FX_RHI_RGBA8_UNORM: return FFX_FORMAT_RGBA8_UNORM;
    case FX_RHI_RG11B10_FLOAT: return FFX_FORMAT_RG11B10_FLOAT;
    case FX_RHI_RGB10A2_UNORM: return FFX_FORMAT_RGB10A2_UNORM;
    case FX_RHI_RG16_FLOAT: return FFX_FORMAT_RG16_FLOAT;
    case FX_RHI_R32_FLOAT:
    case FX_RHI_DEPTH32_FLOAT: return FFX_FORMAT_R32_FLOAT;
    default: return FFX_FORMAT_UNKNOWN;
    }
}

static ffx_resource resource_of(const fx_rhi__ffx_image *image, bool written) {
    bool depth = image->format == FX_RHI_DEPTH32_FLOAT;
    ffx_resource r = {image->resource, {FFX_RESOURCE_TEXTURE2D, format_of(image->format), image->width, image->height, 1, 1, 0, 0}, 0};
    r.description.usage = written ? FFX_USAGE_UAV : depth ? FFX_USAGE_DEPTH_TARGET : FFX_USAGE_READ_ONLY;
    r.state = written ? FFX_STATE_UNORDERED_ACCESS : FFX_STATE_PIXEL_COMPUTE_READ;
    return r;
}

/* The context's flags from the upscale's: the library finds the exposure
 * itself, and the drawn frame may be any size up to the one it was made for. */
static uint32_t context_flags(uint32_t flags) {
    return (flags & FX_RHI_UPSCALE_HDR ? FFX_UPSCALE_HIGH_DYNAMIC_RANGE : 0) | (flags & FX_RHI_UPSCALE_DEPTH_REVERSED ? FFX_UPSCALE_DEPTH_INVERTED : 0) |
           (flags & FX_RHI_UPSCALE_DEPTH_INFINITE ? FFX_UPSCALE_DEPTH_INFINITE : 0) | FFX_UPSCALE_AUTO_EXPOSURE | FFX_UPSCALE_DYNAMIC_RESOLUTION;
}

void fx_rhi__ffx_forget(fx_rhi__ffx *ffx, fx_rhi__ffx_history *history) {
    if (!history) return;
    if (ffx && history->context) ffx->destroy_context(&history->context, NULL);
    free(history);
}

bool fx_rhi__ffx_fits(const fx_rhi__ffx_history *history, const fx_rhi_upscale_desc *desc, const fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES]) {
    return !history || (history->flags == context_flags(desc->flags) && history->render_width >= images[FX_RHI__FFX_COLOR].width &&
                        history->render_height >= images[FX_RHI__FFX_COLOR].height && history->output_width == images[FX_RHI__FFX_OUTPUT].width &&
                        history->output_height == images[FX_RHI__FFX_OUTPUT].height);
}

/* The history for this upscale, made the first time: the frames before
 * dropped. */
static fx_rhi_result history_for(fx_rhi__ffx *ffx, const fx_rhi__ffx_device *device, fx_rhi__ffx_history **history, const fx_rhi_upscale_desc *desc,
                                 const fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES], bool *made) {
    uint32_t flags = context_flags(desc->flags);
    uint32_t render_width = images[FX_RHI__FFX_COLOR].width, render_height = images[FX_RHI__FFX_COLOR].height;
    uint32_t output_width = images[FX_RHI__FFX_OUTPUT].width, output_height = images[FX_RHI__FFX_OUTPUT].height;
    fx_rhi__ffx_history *h = *history;
    *made = false;
    if (h && h->context) return FX_RHI_OK;
    if (!h && !(h = *history = calloc(1, sizeof *h))) return FX_RHI_OUT_OF_MEMORY;
    ffx_create_d3d12 d3d12 = {{FFX_CREATE_BACKEND_D3D12, NULL}, device->device};
    ffx_create_vulkan vulkan = {{FFX_CREATE_BACKEND_VULKAN, NULL}, device->device, device->physical_device, device->get_device_proc_addr};
    ffx_create_upscale create = {{FFX_CREATE_UPSCALE, ffx->api == FX_RHI__FFX_D3D12 ? &d3d12.header : &vulkan.header}, flags,
                                 {render_width, render_height}, {output_width, output_height}, NULL};
    if (ffx->create_context(&h->context, &create.header, NULL) != FFX_RETURN_OK) {
        h->context = NULL;
        return FX_RHI_FAILED;
    }
    *h = (fx_rhi__ffx_history){.context = h->context, .flags = flags, .render_width = render_width, .render_height = render_height,
                                .output_width = output_width, .output_height = output_height};
    *made = true;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__ffx_upscale(fx_rhi__ffx *ffx, const fx_rhi__ffx_device *device, fx_rhi__ffx_history **history, void *command_list,
                                  const fx_rhi_upscale_desc *desc, const fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES]) {
    enum { MILLISECONDS_PER_SECOND = 1000 };
    bool made;
    fx_rhi_result r = history_for(ffx, device, history, desc, images, &made);
    if (r) return r;
    ffx_dispatch_upscale d = {.header = {FFX_DISPATCH_UPSCALE, NULL}, .command_list = command_list};
    d.color = resource_of(&images[FX_RHI__FFX_COLOR], false);
    d.depth = resource_of(&images[FX_RHI__FFX_DEPTH], false);
    d.motion = resource_of(&images[FX_RHI__FFX_MOTION], false);
    d.output = resource_of(&images[FX_RHI__FFX_OUTPUT], true);
    d.jitter = (ffx_point){desc->jitter_x, desc->jitter_y};
    d.motion_scale = (ffx_point){desc->motion_scale_x, desc->motion_scale_y};
    d.render = (ffx_size){desc->render_width, desc->render_height};
    d.output_size = (ffx_size){images[FX_RHI__FFX_OUTPUT].width, images[FX_RHI__FFX_OUTPUT].height};
    d.sharpen = desc->sharpness > 0;
    d.sharpness = desc->sharpness < 0 ? 0 : desc->sharpness > 1 ? 1 : desc->sharpness;
    d.frame_milliseconds = desc->frame_seconds * MILLISECONDS_PER_SECOND;
    d.pre_exposure = 1;
    d.reset = made || (desc->flags & FX_RHI_UPSCALE_RESET);
    d.near_plane = desc->near_plane;
    d.far_plane = desc->far_plane;
    d.vertical_fov = desc->vertical_fov;
    d.metres_per_unit = 1;
    return ffx->dispatch(&(*history)->context, &d.header) == FFX_RETURN_OK ? FX_RHI_OK : FX_RHI_FAILED;
}
