/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Opening a device on a backend, and what it says about itself. */
#include "fluxion_rhi_internal.h"

uint32_t fx_rhi_abi_version(void) { return FX_RHI_ABI_VERSION; }

/* Vulkan and Direct3D 12 are here but not AUTO's pick: a program gets either
 * only by naming it. */
static const fx_rhi_backend available[] = {
#if FX_PLATFORM_WEB
    FX_RHI_WEBGL,
#else
# if defined(FX_RHI_WITH_D3D11)
    FX_RHI_D3D11,
# endif
# if defined(FX_RHI_WITH_D3D12)
    FX_RHI_D3D12,
# endif
# if defined(FX_RHI_WITH_VULKAN)
    FX_RHI_VULKAN,
# endif
# if defined(FX_RHI_WITH_GL)
    FX_RHI_GL,
#  if !FX_PLATFORM_ANDROID
    FX_RHI_GLES,
#  endif
# endif
#endif
    FX_RHI_NONE,
};

const fx_rhi_backend *fx_rhi_available(size_t *count) {
    if (count) *count = sizeof available / sizeof available[0];
    return available;
}

bool fx_rhi_vulkan_loader_available(void) {
#if defined(FX_RHI_WITH_VULKAN)
    return fx_rhi__vulkan_loader_available();
#else
    return false;
#endif
}

fx_rhi_result fx_rhi_hlsl_precompile(const fx_rhi_shader_cache *cache, fx_rhi_hlsl_optimization optimization, const char *target,
                                     const char *source) {
    if (!cache || !target || !source) return FX_RHI_INVALID_ARGUMENT;
#if defined(FX_RHI_WITH_D3D11)
    return fx_rhi__hlsl_precompile(cache, optimization, target, source);
#else
    (void)optimization;
    return FX_RHI_UNSUPPORTED;
#endif
}

bool fx_rhi_opener_of(fx_rhi_backend which, fx_rhi_opener *out) {
    fx_rhi_opener o = {0};
    o.tag = which;
    switch (which) {
    case FX_RHI_NONE: o.name = "none", o.open = fx_rhi__none_open; break;
#if defined(FX_RHI_WITH_GL)
    case FX_RHI_GL: o.name = "gl", o.open = fx_rhi__gl_open; break;
# if !FX_PLATFORM_ANDROID
    case FX_RHI_GLES: o.name = "gles", o.open = fx_rhi__gles_open; break;
# endif
#endif
#if defined(FX_RHI_WITH_D3D11)
    case FX_RHI_D3D11: o.name = "d3d11", o.clip = FX_RHI_CLIP_D3D, o.open = fx_rhi__d3d11_open; break;
#endif
#if defined(FX_RHI_WITH_D3D12)
    case FX_RHI_D3D12: o.name = "d3d12", o.clip = FX_RHI_CLIP_D3D, o.open = fx_rhi__d3d12_open; break;
#endif
#if defined(FX_RHI_WITH_WEBGL)
    case FX_RHI_WEBGL: o.name = "webgl", o.open = fx_rhi__webgl_open; break;
#endif
#if defined(FX_RHI_WITH_VULKAN)
    case FX_RHI_VULKAN: o.name = "vulkan", o.clip = FX_RHI_CLIP_D3D, o.open = fx_rhi__vulkan_open; break;
#endif
    default: return false;
    }
    *out = o;
    return true;
}

/* Only Direct3D and Vulkan have cards a LUID can name. */
static bool has_cards(fx_rhi_backend tag) { return tag == FX_RHI_D3D11 || tag == FX_RHI_D3D12 || tag == FX_RHI_VULKAN || tag == FX_RHI_OTHER; }

fx_rhi_result fx_rhi_device_open_with(const fx_rhi_device_desc *desc, const fx_rhi_opener *opener, fx_rhi_device **out) {
    static const fx_rhi_device_desc zero;
    *out = NULL;
    if (desc && desc->adapter_luid) {
        if (desc->software) return FX_RHI_INVALID_ARGUMENT;
        if (!has_cards(opener->tag)) return FX_RHI_UNSUPPORTED;
    }
    fx_rhi_device *device = calloc(1, sizeof *device);
    if (!device) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = opener->open(desc ? desc : &zero, &device->impl, &device->vt);
    if (r) {
        free(device);
        return r;
    }
    device->tag = opener->tag;
    device->name = opener->name;
    device->clip = opener->clip;
    device->vt->caps(device->impl, &device->caps);
    /* Whole numbers are not filtered or blended, and a clear colour is not one. */
    fx_rhi_format_support *whole = &device->caps.formats[FX_RHI_R8_UINT];
    whole->flags &= FX_RHI_FORMAT_SAMPLED | FX_RHI_FORMAT_STORAGE;
    whole->sample_counts &= 1;
    fx_rhi__pool_init(&device->buffers, sizeof(fx_rhi_buffer_entry));
    fx_rhi__pool_init(&device->textures, sizeof(fx_rhi_texture_entry));
    fx_rhi__pool_init(&device->samplers, sizeof(fx_rhi__native));
    fx_rhi__pool_init(&device->shaders, sizeof(fx_rhi__shader_entry));
    fx_rhi__pool_init(&device->pipelines, sizeof(fx_rhi_pipeline_entry));
    fx_rhi__pool_init(&device->surfaces, sizeof(fx_rhi_surface_entry));
    fx_rhi__pool_init(&device->bindless, sizeof(fx_rhi_bindless_entry));
    fx_rhi__pool_init(&device->ray_meshes, sizeof(fx_rhi_ray_mesh_entry));
    fx_rhi__pool_init(&device->ray_scenes, sizeof(fx_rhi_ray_scene_entry));
    fx_rhi__pool_init(&device->readbacks, sizeof(fx_rhi__readback_entry));
    fx_rhi__pool_init(&device->shared_fences, sizeof(fx_rhi__shared_fence_entry));
    device->log.text = device->log_text;
    device->log.capacity = sizeof device->log_text;
    *out = device;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi_device_open(const fx_rhi_device_desc *desc, fx_rhi_device **out) {
    fx_rhi_backend which = desc ? desc->backend : FX_RHI_AUTO;
    if (which == FX_RHI_AUTO) {
        if (desc && desc->gl) which = FX_RHI_GL;
        else if (FX_PLATFORM_WINDOWS) which = FX_RHI_D3D11;
        else if (FX_PLATFORM_WEB) which = FX_RHI_WEBGL;
        else return *out = NULL, FX_RHI_UNSUPPORTED;
    }
    fx_rhi_opener opener;
    if (!fx_rhi_opener_of(which, &opener)) return *out = NULL, FX_RHI_UNSUPPORTED;
    return fx_rhi_device_open_with(desc, &opener, out);
}

/* Pipelines before shaders, tables before what they hold, everything before surfaces. */
#define DESTROY_ALL(pool, type, destroy)                                              \
    for (uint32_t at = 0; (entry = fx_rhi__pool_next(&device->pool, &at)) != NULL;)   \
        device->vt->destroy(device->impl, ((type *)entry)->native);                   \
    fx_rhi__pool_free(&device->pool)

void fx_rhi_device_close(fx_rhi_device *device) {
    if (!device) return;
    void *entry;
    for (uint32_t at = 0; (entry = fx_rhi__pool_next(&device->readbacks, &at)) != NULL;) {
        fx_rhi__readback_entry *readback = entry;
        if (readback->copy) free(readback->copy);
        else device->vt->drop_later(device->impl, readback->native);
    }
    fx_rhi__pool_free(&device->readbacks);
    DESTROY_ALL(pipelines, fx_rhi_pipeline_entry, destroy_pipeline);
    DESTROY_ALL(shaders, fx_rhi__shader_entry, destroy_shader);
    DESTROY_ALL(bindless, fx_rhi_bindless_entry, destroy_bindless);
    DESTROY_ALL(ray_scenes, fx_rhi_ray_scene_entry, destroy_ray_scene);
    DESTROY_ALL(ray_meshes, fx_rhi_ray_mesh_entry, destroy_ray_mesh);
    DESTROY_ALL(samplers, fx_rhi__native, destroy_sampler);
    DESTROY_ALL(textures, fx_rhi_texture_entry, destroy_texture);
    DESTROY_ALL(shared_fences, fx_rhi__shared_fence_entry, destroy_shared_fence);
    DESTROY_ALL(buffers, fx_rhi_buffer_entry, destroy_buffer);
    DESTROY_ALL(surfaces, fx_rhi_surface_entry, destroy_surface);
    device->vt->close(device->impl);
    free(device->list.commands);
    free(device->passes);
    free(device->upscales);
    free(device->moved);
    free(device);
}

fx_rhi_backend fx_rhi_device_backend(const fx_rhi_device *device) { return device->tag; }

fx_rhi_info fx_rhi_device_info(const fx_rhi_device *device) {
    fx_rhi_info info = {device->tag, device->vt->renderer(device->impl), device->name};
    return info;
}

fx_rhi_clip fx_rhi_device_clip(const fx_rhi_device *device) { return device->clip; }
const fx_rhi_caps *fx_rhi_device_caps(const fx_rhi_device *device) { return &device->caps; }
const char *fx_rhi_device_diagnostics(const fx_rhi_device *device) {
    const char *fault = device->vt->fault ? device->vt->fault(device->impl) : "";
    return fault[0] ? fault : device->log_text;
}

bool fx_rhi_device_memory(fx_rhi_device *device, fx_rhi_memory *out) {
    return device->vt->memory && device->vt->memory(device->impl, out);
}

bool fx_rhi_device_timings(fx_rhi_device *device, fx_rhi_timings *out) {
    if (!(device->caps.features & FX_RHI_FEATURE_TIMESTAMPS) || !device->vt->timings) return false;
    return device->vt->timings(device->impl, out);
}

bool fx_rhi_device_native(fx_rhi_device *device, fx_rhi_native_device *out) {
    return device->vt->native && device->vt->native(device->impl, out);
}

int64_t fx_rhi_native_format(const fx_rhi_device *device, fx_rhi_format format) {
    return device->vt->native_format ? device->vt->native_format(device->impl, format) : 0;
}

bool fx_rhi_vulkan_instance(fx_rhi_device *device, uintptr_t *instance, const void **get_instance_proc_addr) {
    return device->vt->vulkan_instance && device->vt->vulkan_instance(device->impl, instance, get_instance_proc_addr);
}

fx_rhi_buffer_entry *fx_rhi_buffer_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->buffers, handle); }
fx_rhi_texture_entry *fx_rhi_texture_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->textures, handle); }
fx_rhi_pipeline_entry *fx_rhi_pipeline_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->pipelines, handle); }
fx_rhi_surface_entry *fx_rhi_surface_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->surfaces, handle); }
fx_rhi_bindless_entry *fx_rhi_bindless_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->bindless, handle); }
fx_rhi_ray_mesh_entry *fx_rhi_ray_mesh_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->ray_meshes, handle); }
fx_rhi_ray_scene_entry *fx_rhi_ray_scene_of(fx_rhi_device *device, uint64_t handle) { return fx_rhi__pool_get(&device->ray_scenes, handle); }

void *fx_rhi_sampler_of(fx_rhi_device *device, uint64_t handle) {
    fx_rhi__native *entry = fx_rhi__pool_get(&device->samplers, handle);
    return entry ? entry->native : NULL;
}
