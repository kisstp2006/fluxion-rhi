/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Fluxion RHI's side for a backend: what one implements, and what it may ask
 * the device. The built-in backends are written against this, and a program
 * can bring its own through fx_rhi_device_open_with.
 *
 * A backend is handed only what the device has already checked: a live
 * handle's entry, a description within the device's caps, a command list in
 * which every draw has a pass, a pipeline and its buffers, every dispatch a
 * compute pipeline, and every barrier the access its resource was in. */
#ifndef FLUXION_RHI_BACKEND_H
#define FLUXION_RHI_BACKEND_H

#include "fluxion_rhi.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Where a shader or pipeline says what went wrong. */
typedef struct fx_rhi_log {
    char *text;
    size_t length, capacity;
} fx_rhi_log;

/* printf into the log, cut at its end. */
FX_RHI_API void fx_rhi_log_print(fx_rhi_log *log, const char *format, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;
FX_RHI_API void fx_rhi_log_write(fx_rhi_log *log, const char *text, size_t length);

/* What the device keeps per handle; native is the backend's. access is what
 * the last list the device took left a storage resource open to; pending and
 * listed are the core's while it checks a list. An outside texture wraps an
 * image made outside the device, handed back after every submit, so every
 * list finds it in READ; outside_state is the fx_rhi_outside_state it is
 * handed back in, and one that is not SAMPLED is never sampled. */
typedef struct fx_rhi_buffer_entry {
    void *native;
    fx_rhi_buffer_kind kind;
    uint32_t usage;        /* FX_RHI_BUFFER_*; a storage buffer's has STORAGE */
    bool dynamic;
    uint8_t access, pending;
    uint32_t listed;
    size_t size;
} fx_rhi_buffer_entry;

typedef struct fx_rhi_texture_entry {
    void *native;
    fx_rhi_dimension dimension;
    uint32_t width, height, depth_or_layers, mip_levels, samples;
    fx_rhi_format format;
    uint32_t usage;
    uint8_t access, pending;
    bool outside;
    uint8_t outside_state;
    uint32_t listed;
} fx_rhi_texture_entry;

typedef struct fx_rhi_pipeline_entry {
    void *native;
    uint32_t stages;       /* its shader's FX_RHI_STAGE_*: COMPUTE, MESH or neither */
    fx_rhi_topology topology;
    uint32_t buffer_slots; /* how many vertex buffer slots it reads */
    uint32_t color_count;
    fx_rhi_format color_formats[FX_RHI_MAX_COLOR_ATTACHMENTS];
    fx_rhi_format depth_format;
    uint32_t samples;
} fx_rhi_pipeline_entry;

typedef struct fx_rhi_surface_entry {
    void *native;
    fx_rhi_present_mode present_mode;
    fx_rhi_color_space color_space;
} fx_rhi_surface_entry;

typedef struct fx_rhi_bindless_entry {
    void *native;
    uint32_t textures, samplers;
} fx_rhi_bindless_entry;

/* A ray mesh or scene: built is whether a list the device took built it;
 * pending and listed are the core's, as a storage resource's are. */
typedef struct fx_rhi_ray_mesh_entry {
    void *native;
    uint32_t vertex_stride, vertex_count, index_end; /* index_end: one past the last index a range reads */
    fx_rhi_index_format index_format;
    uint32_t flags;        /* FX_RHI_RAY_* */
    uint8_t built, pending;
    uint32_t listed;
} fx_rhi_ray_mesh_entry;

typedef struct fx_rhi_ray_scene_entry {
    void *native;
    uint32_t capacity;
    uint8_t built, pending;
    uint32_t listed;
} fx_rhi_ray_scene_entry;

/* A live handle's entry, or NULL. */
FX_RHI_API fx_rhi_buffer_entry *fx_rhi_buffer_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_texture_entry *fx_rhi_texture_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API void *fx_rhi_sampler_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_pipeline_entry *fx_rhi_pipeline_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_surface_entry *fx_rhi_surface_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_bindless_entry *fx_rhi_bindless_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_ray_mesh_entry *fx_rhi_ray_mesh_of(fx_rhi_device *device, uint64_t handle);
FX_RHI_API fx_rhi_ray_scene_entry *fx_rhi_ray_scene_of(fx_rhi_device *device, uint64_t handle);
/* FX_RHI_CMD_NAME's bytes, as many as its slot says and no zero after them. */
static inline const char *fx_rhi_name_of(const fx_rhi_command *c) { return (const char *)c + offsetof(fx_rhi_command, handle); }
/* An upscale command's description: its slot indexes the copies the list keeps. */
FX_RHI_API const fx_rhi_upscale_desc *fx_rhi_upscale_of(fx_rhi_device *device, uint32_t slot);

/* A submit that fails at a command says so (count: after them all): those
 * before it run all the same, so what they moved is agreed to be moved. */
FX_RHI_API void fx_rhi_stopped_at(fx_rhi_device *device, size_t at);

/* A volume's slices at a level, or an array's layers (a cube's six faces). */
static inline uint32_t fx_rhi_texture_slices(const fx_rhi_texture_entry *t, uint32_t mip) {
    return t->dimension == FX_RHI_D3 ? fx_rhi_mip_extent(t->depth_or_layers, mip) : t->depth_or_layers;
}

/* Descriptions arrive resolved: a texture's mip_levels, depth_or_layers and
 * samples are the real counts and usage is not zero; a sampler's
 * max_anisotropy is between one and the device's most and its lod_max is
 * real; a pipeline's samples is not zero; a ray mesh's vertex_stride is not
 * zero. */
typedef struct fx_rhi_backend_vtable {
    void (*close)(void *impl);
    const char *(*renderer)(void *impl);
    void (*caps)(void *impl, fx_rhi_caps *out);

    fx_rhi_result (*create_buffer)(void *impl, const fx_rhi_buffer_desc *desc, void **native);
    void (*destroy_buffer)(void *impl, void *native);
    fx_rhi_result (*update_buffer)(void *impl, void *native, size_t offset, const void *bytes, size_t size);

    fx_rhi_result (*create_texture)(void *impl, const fx_rhi_texture_desc *desc, void **native);
    void (*destroy_texture)(void *impl, void *native);
    /* region is whole and inside the level; pitches are real. */
    fx_rhi_result (*write_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                   const void *bytes, size_t row_pitch, size_t slice_pitch);
    /* out holds the level's width * height * 4. */
    fx_rhi_result (*read_texture)(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);

    fx_rhi_result (*create_sampler)(void *impl, const fx_rhi_sampler_desc *desc, void **native);
    void (*destroy_sampler)(void *impl, void *native);
    fx_rhi_result (*create_shader)(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
    void (*destroy_shader)(void *impl, void *native);
    fx_rhi_result (*create_pipeline)(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
    void (*destroy_pipeline)(void *impl, void *native);

    fx_rhi_result (*create_surface)(void *impl, const fx_rhi_surface_desc *desc, void **native);
    void (*destroy_surface)(void *impl, void *native);
    fx_rhi_result (*resize_surface)(void *impl, void *native, uint32_t width, uint32_t height);
    void (*surface_size)(void *impl, void *native, uint32_t size[2]);
    fx_rhi_result (*present)(void *impl, void *native, fx_rhi_present_mode mode);

    /* A begin_pass's slot indexes passes. */
    fx_rhi_result (*submit)(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);

    /* May be NULL. */
    bool (*memory)(void *impl, fx_rhi_memory *out);
    bool (*timings)(void *impl, fx_rhi_timings *out);
    bool (*vulkan_instance)(void *impl, uintptr_t *instance, const void **get_instance_proc_addr);

    /* May be NULL where the caps say the device has none of it. */
    fx_rhi_result (*read_buffer)(void *impl, void *native, size_t offset, void *out, size_t size);
    fx_rhi_result (*create_compute_pipeline)(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
    fx_rhi_result (*create_bindless)(void *impl, const fx_rhi_bindless_desc *desc, void **native);
    void (*destroy_bindless)(void *impl, void *native);
    /* texture NULL: the index reads nothing. */
    fx_rhi_result (*bindless_texture)(void *impl, void *table, uint32_t index, void *texture);
    fx_rhi_result (*bindless_sampler)(void *impl, void *table, uint32_t index, void *sampler);
    /* submit to a queue after another queue's value (wait_value 0: none);
     * *done is this one's value at the list's end. */
    fx_rhi_result (*submit_to)(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                               fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done);
    bool (*fence_reached)(void *impl, fx_rhi_queue queue, uint64_t value);
    fx_rhi_result (*wait_fence)(void *impl, fx_rhi_queue queue, uint64_t value);
    uint32_t (*color_spaces)(void *impl, void *surface);
    fx_rhi_result (*set_color_space)(void *impl, void *surface, fx_rhi_color_space space);
    fx_rhi_format (*surface_format)(void *impl, void *surface);
    /* May be NULL: a storage buffer's bytes are then read at once. A copy of
     * them behind everything submitted, not waited for; whether it is made,
     * and then its bytes, the copy let go; and one let go unread. */
    fx_rhi_result (*read_later)(void *impl, void *native, size_t offset, size_t size, void **later);
    bool (*take_later)(void *impl, void *later, void *out, size_t size);
    void (*drop_later)(void *impl, void *later);
    /* May be NULL: no native handles. The device's own handles; the API's name for a format
     * (0: none); the image behind a texture (0: none). */
    bool (*native)(void *impl, fx_rhi_native_device *out);
    int64_t (*native_format)(void *impl, fx_rhi_format format);
    uintptr_t (*texture_native)(void *impl, void *texture);
    /* May be NULL: no images to wrap. A texture over an image made outside the
     * device, its description resolved as create_texture's is, and its usage
     * not zero. INVALID_ARGUMENT where the image is not the shape described,
     * which the device reports as such; anything else is passed on. A backend
     * that wraps hands every outside texture back to its state at the end of
     * every submit, and when it abandons one half recorded. destroy_texture
     * leaves the image and drops only what the wrap took, having waited for
     * the GPU where it must, so the image's owner may destroy it as soon as
     * destroy_texture returns. */
    fx_rhi_result (*wrap_texture)(void *impl, const fx_rhi_outside_texture_desc *desc, void **native);
    /* May be NULL: the backend hands work over as it is submitted. Hands
     * everything submitted so far to the queue now, not waiting for it. */
    fx_rhi_result (*flush)(void *impl);
    /* May be NULL where the caps have no ray structures. A mesh or scene is
     * made at its full size with an address; its info is asked without
     * waiting, compacted_bytes zero until it is known. What holds an address
     * a build or a compaction left goes once the GPU is done with it. */
    fx_rhi_result (*create_ray_mesh)(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native);
    void (*destroy_ray_mesh)(void *impl, void *native);
    void (*ray_mesh_info)(void *impl, void *native, fx_rhi_ray_info *out);
    fx_rhi_result (*create_ray_scene)(void *impl, const fx_rhi_ray_scene_desc *desc, void **native);
    void (*destroy_ray_scene)(void *impl, void *native);
    void (*ray_scene_info)(void *impl, void *native, fx_rhi_ray_info *out);

    bool pipelines_on_any_thread; /* create_pipeline may be called from any, while the device is used from its own */
    bool buffers_on_any_thread;   /* and create_buffer, for a buffer without data */
    /* May be NULL: textures are made on the device's thread alone. The part of
     * create_texture that takes the driver long, its memory, for a texture
     * without data, on any thread; and then the rest of it on the device's
     * (NULL: there is none). Refused, destroy_texture is called. */
    fx_rhi_result (*allocate_texture)(void *impl, const fx_rhi_texture_desc *desc, void **native);
    fx_rhi_result (*settle_texture)(void *impl, void *native, const fx_rhi_texture_desc *desc);
    const char *(*fault)(void *impl); /* why the card stopped, "" while it goes; NULL where it is not known */
    /* Whether the device is lost, asked on its thread and never waiting; NULL
     * where that is not known. What fails on a lost device, whatever result
     * the backend has for it, is told as DEVICE_LOST. */
    bool (*lost)(void *impl);
    /* May be NULL where the driver itself keeps what is written over: every
     * point is then passed at once. */
    fx_rhi_point (*point_now)(void *impl);
    bool (*point_passed)(void *impl, fx_rhi_point point);
    /* May be NULL where the caps have no FX_RHI_FEATURE_MAKES_SHARED, or no
     * FX_RHI_FEATURE_OPENS_SHARED. The description is resolved, and one of a
     * picture that can be shared; its texture is handed back after every
     * submit as an outside one is. A handle is the caller's; handle NULL:
     * none is asked for. A value signalled is larger than the last. */
    fx_rhi_result (*create_shared_texture)(void *impl, const fx_rhi_texture_desc *desc, void **native, uintptr_t *handle);
    fx_rhi_result (*open_shared_texture)(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native);
    fx_rhi_result (*create_shared_fence)(void *impl, void **native, uintptr_t *handle);
    fx_rhi_result (*open_shared_fence)(void *impl, uintptr_t handle, void **native);
    void (*destroy_shared_fence)(void *impl, void *native);
    fx_rhi_result (*signal_shared_fence)(void *impl, void *native, uint64_t value);
    uint64_t (*shared_fence_value)(void *impl, void *native);
} fx_rhi_backend_vtable;

struct fx_rhi_opener {
    const char *name;
    fx_rhi_backend tag; /* OTHER for a caller's own */
    fx_rhi_clip clip;
    /* Opens on the card desc->adapter_luid names, when it is not zero and no
     * Vulkan hooks pick the card, or refuses: UNSUPPORTED where the backend
     * cannot pick a card by its LUID, NO_DEVICE where no card has it. The
     * device has already refused a LUID with software, and one for a backend
     * whose tag has no cards. */
    fx_rhi_result (*open)(const fx_rhi_device_desc *desc, void **impl, const fx_rhi_backend_vtable **vtable);
};

/* How to open one of the backends this build brings; false if it does not. */
FX_RHI_API bool fx_rhi_opener_of(fx_rhi_backend which, fx_rhi_opener *out);

#ifdef __cplusplus
}
#endif

#endif
