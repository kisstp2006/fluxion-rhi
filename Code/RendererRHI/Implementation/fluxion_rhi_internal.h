/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The device as the core keeps it: the backend, the handle pools, the list
 * being recorded and the last thing worth reading. */
#ifndef FLUXION_RHI_INTERNAL_H
#define FLUXION_RHI_INTERNAL_H

#include <stdlib.h>
#include <string.h>

#include "fluxion_rhi_backend.h"

/* Generational handles: index in the low half, generation in the high. A
 * slot's generation is odd while it is alive, so a handle of zero, or of any
 * slot since freed, matches nothing. */
typedef struct fx_rhi__pool {
    uint8_t *items;
    uint32_t *generations;
    uint32_t *free;
    uint32_t count, capacity, free_count, item_size;
} fx_rhi__pool;

static FX_ALWAYS_INLINE void *fx_rhi__pool_get(const fx_rhi__pool *pool, uint64_t handle) {
    uint32_t index = (uint32_t)handle, generation = (uint32_t)(handle >> 32);
    if (index >= pool->count || pool->generations[index] != generation || !(generation & 1)) return NULL;
    return pool->items + (size_t)index * pool->item_size;
}

void fx_rhi__pool_init(fx_rhi__pool *pool, uint32_t item_size);
void fx_rhi__pool_free(fx_rhi__pool *pool);
/* A new slot holding a copy of item: its handle, or 0 out of memory. */
uint64_t fx_rhi__pool_add(fx_rhi__pool *pool, const void *item);
/* The slot's item (still readable until the next add), or NULL if not alive. */
void *fx_rhi__pool_remove(fx_rhi__pool *pool, uint64_t handle);
/* The next live item from *cursor on, or NULL. */
void *fx_rhi__pool_next(const fx_rhi__pool *pool, uint32_t *cursor);

/* Which places of something of a fixed size are free: from next up to limit,
 * never taken, and those given back. */
typedef struct fx_rhi__slots {
    uint32_t next, limit, free_count;
    uint32_t *free;
} fx_rhi__slots;

/* The places from first up to limit, all free; false out of memory. */
bool fx_rhi__make_slots(fx_rhi__slots *slots, uint32_t first, uint32_t limit);
/* A free place, or false when each is taken. */
bool fx_rhi__take(fx_rhi__slots *slots, uint32_t *index);
void fx_rhi__give(fx_rhi__slots *slots, uint32_t index);

/* What every backend that builds ray structures keeps for them. */
enum {
    FX_RHI__RAY_SCRATCH_LEAST = 8 << 20, /* the block of scratch memory kept from the first build on */
    FX_RHI__RAY_SCRATCH_MOST = 64 << 20, /* larger builds have a buffer of their own */
    FX_RHI__COMPACT_SIZES = 65536,       /* compactable ray meshes alive at once: at a 64 KiB page each, 4 GiB of them */
};

typedef struct fx_rhi__native { void *native; } fx_rhi__native;
typedef struct fx_rhi__shader_entry { void *native; uint32_t stages; } fx_rhi__shader_entry;
/* A buffer's bytes on their way back: the backend's copy, or the core's own where they were read at once. */
typedef struct fx_rhi__readback_entry { void *native; uint8_t *copy; size_t size; } fx_rhi__readback_entry;
typedef struct fx_rhi__shared_fence_entry { void *native; uint64_t signalled; } fx_rhi__shared_fence_entry;

struct fx_rhi_device {
    fx_rhi_list list; /* first: fluxion_rhi.h's inline recording writes it */
    fx_rhi_command scratch;
    void *impl;
    const fx_rhi_backend_vtable *vt;
    fx_rhi_backend tag;
    const char *name;
    fx_rhi_clip clip;
    fx_rhi_caps caps;

    fx_rhi__pool buffers, textures, samplers, shaders, pipelines, surfaces, bindless, ray_meshes, ray_scenes, readbacks, shared_fences;

    fx_rhi_pass_desc *passes;
    uint32_t pass_count, pass_capacity;
    fx_rhi_upscale_desc *upscales; /* each recorded upscale's copy, which an UPSCALE command's slot indexes */
    uint32_t upscale_count, upscale_capacity;
    bool out_of_memory;

    /* The storage resources a list being checked moves and the ray meshes
     * and scenes it builds, and its number: their access, and that they are
     * built, is theirs once the backend has taken the list. */
    uint32_t list_number;
    void **moved;
    uint32_t moved_count, moved_capacity;

    fx_rhi_log log;
    char log_text[8192];
};

/* Refusals: the message (with "command N: " before it when at is not
 * SIZE_MAX) becomes the diagnostics, and the result is returned. */
fx_rhi_result fx_rhi__refuse(fx_rhi_device *device, fx_rhi_result result, size_t at, const char *message);
#define FX_RHI_REFUSE(device, message) fx_rhi__refuse(device, FX_RHI_INVALID_ARGUMENT, SIZE_MAX, message)
#define FX_RHI_LACKS(device, message) fx_rhi__refuse(device, FX_RHI_UNSUPPORTED, SIZE_MAX, message)
static inline void fx_rhi__clear_log(fx_rhi_device *device) {
    device->log.length = 0;
    device->log_text[0] = 0;
}

static inline bool fx_rhi__lost(const fx_rhi_device *device) { return device->vt->lost && device->vt->lost(device->impl); }
/* What a backend's call came to: one that fails on a lost device fails for that, whatever it ran into. */
static inline fx_rhi_result fx_rhi__outcome(const fx_rhi_device *device, fx_rhi_result r) { return r && fx_rhi__lost(device) ? FX_RHI_DEVICE_LOST : r; }

/* An outside texture handed back as a render target or for depth writes:
 * drawn into and copied, never sampled. */
static inline bool fx_rhi__never_sampled(const fx_rhi_texture_entry *texture) {
    return texture->outside && texture->outside_state != FX_RHI_OUTSIDE_SAMPLED;
}

/* The list's checks, before the backend sees it, for a queue; then, once it
 * has taken the list, the access its barriers left resources in. */
fx_rhi_result fx_rhi__validate(fx_rhi_device *device, fx_rhi_queue queue);
void fx_rhi__settle(fx_rhi_device *device);

/* The built-in backends' openers. */
fx_rhi_result fx_rhi__none_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__gl_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__gles_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__webgl_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__d3d11_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__d3d12_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
fx_rhi_result fx_rhi__vulkan_open(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
bool fx_rhi__vulkan_loader_available(void);
/* fx_rhi_hlsl_precompile where the Direct3D backends are built. */
fx_rhi_result fx_rhi__hlsl_precompile(const fx_rhi_shader_cache *cache, fx_rhi_hlsl_optimization optimization, const char *target, const char *source);

#endif
