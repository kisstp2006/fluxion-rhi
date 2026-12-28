/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Vulkan backend, inside: Vulkan 1.3, or 1.2 with VK_KHR_dynamic_rendering,
 * a graphics queue and, where there is one, a queue for compute beside it,
 * the loader opened at run time through Fluxion Vulkan.
 *
 * Passes are dynamic rendering: no render pass or framebuffer objects, and a
 * pipeline made once, for the formats its description names. One a surface's
 * swap chain draws into in another format (BGRA where it said RGBA) gets a
 * variant the first time.
 *
 * Up is up, as on Direct3D: every viewport goes to Vulkan from its bottom
 * edge with a negative height, so a pass draws the top of the picture into
 * the first row of its target.
 *
 * Recordings in flight: a submit, an upload or a readback records into the
 * next of VKR_SLOTS slots (a command buffer, its fence, descriptor pools,
 * acquire semaphores and an upload arena), is handed to the queue without
 * waiting, and its slot is waited for only when it comes round again. Each
 * submission's serial is one more than the last; completed is the last the
 * GPU is known to have done, and what the GPU may still use is freed once it
 * passes. One recording a frame: handed over when something needs it done (a
 * present, a flush, a readback, an outside texture destroyed, which waits for
 * the GPU too, a first draw into a surface after other work) or after
 * VKR_MAX_LISTS submits. The compute queue records each submit into
 * a slot of its own ring and hands it over at once; the two queues' timeline
 * semaphores count their submissions, and each waits on the other's there.
 *
 * A mesh lives on the card and is copied into in place, a barrier on each
 * side; one written too often (VKR_RESTLESS times) moves to host memory. A
 * host buffer the GPU may still read is written into another version that
 * starts as its CPU copy. A buffer shaders write stays on the card and is
 * only ever copied into. A texture rests where a shader reads it, every level
 * of it (a multisampled one where colour is written, an unsampled depth one
 * where depth is, one open to storage in the general layout); a pass, a
 * write or a read moves what it touches and moves it back. Barriers between
 * reading and storage are the core's, recorded: memory barriers, and a
 * texture's layout moved with them.
 *
 * One pipeline layout of four sets: 0 a uniform buffer a slot, 1 a combined
 * image sampler a slot, 2 the storage buffers and then the storage textures,
 * 3 a bindless table. A draw and a dispatch keep sets of their own (they are
 * bound at two points); one whose pipeline reads a set that changed takes a
 * fresh one from the slot's pools, written whole: unbound uniform and texture
 * slots read the dummies, unbound storage slots hold nothing, by
 * VK_EXT_robustness2, or a dummy where the device has none of it. A pipeline
 * binds only the sets its SPIR-V names.
 *
 * A ray mesh or scene is an acceleration structure in a buffer of its own.
 * The open recording builds them, in scratch memory that is kept and used
 * over; what one build leaves for the next is a memory barrier, put in only
 * where something written is about to be read or something read written. What
 * a compactable mesh needs is a query, written by the submit that built it.
 * Shaders trace none of them: no set binds a scene, which would take
 * VK_KHR_ray_query, and no card it could be tried on had that. */
#ifndef FLUXION_RHI_VULKAN_H
#define FLUXION_RHI_VULKAN_H

#include "fluxion_vulkan.h"
#include "../fluxion_rhi_internal.h"
#include "../fluxion_rhi_patience.h"
#include "../fluxion_rhi_readback.h"
#include "../fluxion_rhi_timing.h"
#include "../Upscale/fluxion_rhi_ffx.h"

enum {
    VKR_SLOTS = 4,
    VKR_MAX_LISTS = 64,
    VKR_UNIFORM_SLOTS = 12,
    VKR_TEXTURE_SLOTS = FX_RHI_MAX_TEXTURE_SLOTS,
    VKR_STORAGE_BUFFERS = FX_RHI_MAX_STORAGE_BUFFERS,
    VKR_STORAGE_TEXTURES = FX_RHI_MAX_STORAGE_TEXTURES, /* set 2, after the storage buffers */
    VKR_BINDLESS_TEXTURES = 16384,
    VKR_BINDLESS_SAMPLERS = 256,
    VKR_VERTEX_SLOTS = 8,
    VKR_ATTRIBUTES = 16,
    VKR_SETS_PER_POOL = 256,
    VKR_SURFACES = 4,          /* acquired by one recording */
    VKR_VARIANTS = 4,          /* formats one pipeline draws into */
    VKR_SWAP_IMAGES = 16,
    VKR_RESTLESS = 8,
    VKR_ARENA = 1 << 20,       /* a slot's upload arena, at least */
    VKR_QUIET_RECORDINGS = 60, /* a slot's recordings that upload little before a grown arena is let go */
    VKR_ARENA_MOST = 16 << 20, /* past it a recording is handed over, and a bigger upload has its own */
    VKR_QUIET_FRAMES = 120,    /* presents with no new pipeline before the cache is kept */
};

/* The pipeline layout's sets, a bit each in a dirty or wanted mask. */
enum { VKR_SET_UNIFORMS, VKR_SET_TEXTURES, VKR_SET_STORAGE, VKR_SET_BINDLESS, VKR_SETS };
enum { VKR_ALL_SETS = (1 << VKR_SETS) - 1 };
/* The two queues, and the two places bindings are bound. */
enum { VKR_GRAPHICS, VKR_COMPUTE, VKR_QUEUES };
enum { VKR_DRAWING, VKR_DISPATCHING };
/* A shader's stages, in the order a pipeline lists them. */
enum { VKR_VERTEX, VKR_TASK, VKR_MESH, VKR_FRAGMENT, VKR_KERNEL, VKR_STAGES };

/* A buffer's memory, mapped for its life where the CPU writes it, its
 * address where its usage asks for one, and the last submission of each queue
 * that used it. */
typedef struct vkr_version {
    VkBuffer buffer;
    VkDeviceMemory memory;
    uint8_t *mapped;
    VkDeviceAddress address;
    uint64_t busy[VKR_QUEUES];
} vkr_version;

typedef struct vkr_buffer {
    vkr_version current;
    vkr_version *spare;
    uint32_t spare_count, spare_capacity;
    uint8_t *shadow;           /* its bytes on the CPU; a storage one has none */
    size_t written;            /* how far anything was written: a version copies no further */
    size_t size;
    VkBufferUsageFlags usage;
    uint32_t rewrites;
    bool local;                /* on the card, copied into */
    bool storage;              /* written by shaders: on the card for good */
} vkr_buffer;

/* A view of one level of one layer or slice, for a pass to draw into. */
typedef struct vkr_target { uint32_t mip, layer; VkImageView view; } vkr_target;

typedef struct vkr_texture {
    VkImage image;
    VkDeviceMemory memory;
    VkImageView view;          /* the whole of it, as a shader reads it */
    VkImageView read_view;     /* depth with stencil: the depth alone, which a sampler reads; else view */
    VkImageView *storage_views; /* a level each, as a shader writes it; made the first time */
    fx_rhi_dimension dimension;
    uint32_t width, height, depth, layers, mip_levels, samples; /* depth: a volume's; layers: the image's */
    fx_rhi_format format;
    VkFormat vk_format;
    VkImageAspectFlags aspect;
    bool volume, is_depth;
    bool outside;              /* an image made outside the device: neither the image nor any memory is the texture's */
    bool opened;               /* an outside one another program shares: this device's image over its memory, and the texture's */
    VkImageLayout rest;        /* where it waits between submits; an outside one's is where it came in, never moved */
    VkImageLayout layout;      /* where it waits between commands: rest, or where a barrier of this submit put an outside one */
    vkr_target *targets;
    uint32_t target_count, target_capacity;
    fx_rhi__ffx_history *history; /* an upscale's output's frames before, once it has been one */
} vkr_texture;

typedef struct vkr_sampler { VkSampler sampler; } vkr_sampler;

/* The SPIR-V, kept: a pipeline makes modules of its own from it. sets: a bit
 * per descriptor set its stages name. */
typedef struct vkr_shader {
    uint32_t *words[VKR_STAGES];
    size_t sizes[VKR_STAGES]; /* bytes */
    uint32_t sets;
} vkr_shader;

typedef struct vkr_variant { VkFormat color; VkPipeline pipeline; } vkr_variant;

/* What a pipeline is made from, kept for a variant into another format; a
 * compute pipeline's one variant draws into nothing. */
typedef struct vkr_pipeline {
    VkShaderModule modules[VKR_STAGES];
    VkVertexInputBindingDescription bindings[VKR_VERTEX_SLOTS];
    VkVertexInputAttributeDescription attributes[VKR_ATTRIBUTES];
    uint32_t binding_count, attribute_count;
    VkPrimitiveTopology topology;
    VkCullModeFlags cull;
    VkFrontFace front_face;
    VkPipelineColorBlendAttachmentState blend;
    fx_rhi_depth_state depth;
    uint32_t samples, color_count;
    VkFormat colors[FX_RHI_MAX_COLOR_ATTACHMENTS], depth_format;
    vkr_variant variants[VKR_VARIANTS]; /* [0] the formats it named */
    uint32_t variant_count;
    uint32_t sets;             /* the descriptor sets its shaders read */
    bool compute, mesh;
} vkr_pipeline;

/* A bindless table: its own pool and its one set, written in place. */
typedef struct vkr_bindless {
    VkDescriptorPool pool;
    VkDescriptorSet set;
} vkr_bindless;

typedef struct vkr_surface {
    VkSurfaceKHR surface;
    VkSwapchainKHR swapchain; /* none until a pass first draws into the surface */
    VkFormat format;
    fx_rhi_color_space space;
    uint32_t width, height, image_count;
    VkImage images[VKR_SWAP_IMAGES];
    VkImageView views[VKR_SWAP_IMAGES];
    VkSemaphore rendered[VKR_SWAP_IMAGES]; /* signalled after what was drawn, waited for by the present */
    bool drawn[VKR_SWAP_IMAGES];           /* since the chain was made: until then its layout is undefined */
    int32_t acquired;                      /* this frame's image, -1 for none */
    fx_rhi_present_mode mode, want_mode;
    bool stale;                            /* no longer fits: made again at the next acquire */
} vkr_surface;

/* One recording on its way: its command buffer, the fence it signals, its
 * serial (0: none), its descriptor pools, its acquires' semaphores, the
 * upload arena its copies read from, and whether one of them reads a staging
 * buffer of its own. A compute slot has the command buffer, serial and pools
 * alone: its queue's timeline says when it is done. */
typedef struct vkr_slot {
    VkCommandBuffer cmd;
    VkFence fence;
    uint64_t serial;
    VkDescriptorPool *pools;
    uint32_t pool_count, pool_capacity, pool_at;
    VkSemaphore acquires[VKR_SURFACES];
    vkr_version arena;
    uint64_t arena_size, arena_used;
    uint32_t arena_quiet; /* recordings in a row that needed no more than VKR_ARENA of it */
    bool own;
} vkr_slot;

/* The queue that dispatches beside drawing: its ring and its timeline,
 * which counts its submissions. */
typedef struct vkr_compute {
    VkQueue queue;
    uint32_t family;
    VkCommandPool pool;
    vkr_slot slots[VKR_SLOTS];
    uint32_t at;
    VkSemaphore timeline;
    uint64_t submitted, completed;
} vkr_compute;

/* An acceleration structure and the buffer it is in. */
typedef struct vkr_placed { VkAccelerationStructureKHR handle; vkr_version memory; } vkr_placed;

enum { VKR_GRAVE_VERSION, VKR_GRAVE_TEXTURE, VKR_GRAVE_SAMPLER, VKR_GRAVE_PIPELINE, VKR_GRAVE_POOL, VKR_GRAVE_PLACED, VKR_GRAVE_SURFACE };
typedef struct vkr_grave {
    uint64_t serial[VKR_QUEUES];
    uint32_t kind;
    union {
        vkr_version version;
        vkr_texture *texture;
        VkSampler sampler;
        vkr_pipeline *pipeline;
        VkDescriptorPool pool;
        vkr_placed placed;
        vkr_surface *surface;
    } u;
} vkr_grave;

/* A ray mesh's or scene's structure, and what a build of its shape takes. */
typedef struct vkr_structure {
    vkr_placed placed;
    VkDeviceAddress address;
    uint64_t bytes;
    uint64_t full;             /* what a build of its shape needs */
    uint64_t build_scratch, refit_scratch;
    VkAccelerationStructureTypeKHR type;
    VkBuildAccelerationStructureFlagsKHR flags;
    uint64_t written;          /* the run of builds, vkr_rays' run, that wrote it last; 0: its memory holds nothing */
} vkr_structure;

typedef struct vkr_ray_mesh {
    vkr_structure structure;
    VkAccelerationStructureGeometryKHR *geometry; /* a range each, its buffers' addresses filled in by a build */
    VkAccelerationStructureBuildRangeInfoKHR *counts; /* and its triangles */
    fx_rhi_ray_range *ranges;
    uint32_t range_count, vertex_stride, index_size;
    bool compactable;
    uint32_t size_index;       /* a compactable one's query */
    uint64_t size_told;        /* the serial its size is written by; 0: none asked */
    uint64_t compacted;        /* that size, once read */
    bool moved;                /* into it, since its last build */
    bool listed;               /* among those this submit built */
    struct vkr_ray_mesh *next_built;
} vkr_ray_mesh;

typedef struct vkr_ray_scene { vkr_structure structure; } vkr_ray_scene;

/* What builds share: scratch memory, what the recordings so far have written
 * and read of structures with no barrier after, and the compactable meshes'
 * sizes. */
typedef struct vkr_rays {
    bool on;                   /* the device builds structures */
    VkPhysicalDeviceAccelerationStructurePropertiesKHR limits;
    vkr_version scratch;
    uint64_t scratch_size, scratch_used;
    bool wrote, read;
    uint64_t run;              /* the builds since the last barrier, numbered from 1 */
    VkQueryPool sizes;
    fx_rhi__slots size_slots;
    vkr_ray_mesh *built;       /* the first of the compactable meshes this submit built */
} vkr_rays;

/* Layout moves gathered into one vkCmdPipelineBarrier. */
enum { VKR_MOVES = 2 * FX_RHI_MAX_COLOR_ATTACHMENTS + 2 };
typedef struct vkr_barriers {
    VkImageMemoryBarrier moves[VKR_MOVES];
    uint32_t count;
    VkPipelineStageFlags src, dst;
} vkr_barriers;

/* A subresource a pass moved, and where it waits after. */
typedef struct vkr_moved {
    VkImage image;
    VkImageSubresourceRange range;
    VkImageLayout during, after;
} vkr_moved;

/* What a draw or a dispatch reads, said at the draw or dispatch when it
 * changed: a command buffer keeps the sets bound at each point from submit
 * to submit. dirty: a bit per set the bound one no longer says. */
typedef struct vkr_side {
    vkr_pipeline *pipeline;
    bool pipeline_dirty;
    uint32_t dirty;
    VkDescriptorSet sets[VKR_SETS];
    vkr_buffer *uniform_buffers[VKR_UNIFORM_SLOTS], *storage_buffers[VKR_STORAGE_BUFFERS];
    VkDescriptorBufferInfo uniforms[VKR_UNIFORM_SLOTS];
    VkDescriptorImageInfo textures[VKR_TEXTURE_SLOTS];
    VkDescriptorBufferInfo storage[VKR_STORAGE_BUFFERS];
    VkDescriptorImageInfo images[VKR_STORAGE_TEXTURES];
} vkr_side;

/* The stages and accesses of everything that reads a resource on a queue,
 * and of the shaders that write one. */
typedef struct vkr_masks {
    VkPipelineStageFlags reads, shaders;
    VkAccessFlags read_access;
} vkr_masks;

/* Commands Fluxion Vulkan's table has not got: Vulkan 1.2's,
 * VK_EXT_mesh_shader's and VK_KHR_acceleration_structure's. NULL where the
 * device has not got them. */
typedef struct vkr_commands {
    PFN_vkCmdDrawIndirectCount drawIndirectCount;
    PFN_vkCmdDrawIndexedIndirectCount drawIndexedIndirectCount;
    PFN_vkCmdDrawMeshTasksEXT drawMeshTasks;
    PFN_vkCmdDrawMeshTasksIndirectEXT drawMeshTasksIndirect;
    PFN_vkCmdDrawMeshTasksIndirectCountEXT drawMeshTasksIndirectCount;
    PFN_vkWaitSemaphores waitSemaphores;
    PFN_vkGetSemaphoreCounterValue getSemaphoreCounterValue;
    PFN_vkGetBufferDeviceAddress getBufferDeviceAddress;
    PFN_vkCreateAccelerationStructureKHR createAccelerationStructure;
    PFN_vkDestroyAccelerationStructureKHR destroyAccelerationStructure;
    PFN_vkGetAccelerationStructureBuildSizesKHR getAccelerationStructureBuildSizes;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getAccelerationStructureDeviceAddress;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAccelerationStructures;
    PFN_vkCmdCopyAccelerationStructureKHR cmdCopyAccelerationStructure;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR cmdWriteAccelerationStructuresProperties;
} vkr_commands;

typedef struct vkr_device {
    fx_vk_loader loader;
    fx_vk_global g;
    fx_vk_instance in;
    fx_vk_device vk;
    vkr_commands more;
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    uint32_t family;
    uint32_t families[VKR_QUEUES], family_count; /* a buffer is shared by these where both queues use it */
    VkPhysicalDeviceMemoryProperties memory;
    bool tells_memory; /* the driver says how much of each heap this program has and may have */
    VkPhysicalDeviceProperties properties;
    uint64_t luid;             /* the card's, where the driver says it is valid; else 0 */
    bool unified;              /* static geometry mapped where the card's memory is the CPU's */
    bool hdr;                  /* the instance has VK_EXT_swapchain_colorspace */
    bool opens_shared;         /* what another program shares: the device's extensions are on, and the driver takes Direct3D 12's */
    char renderer[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    fx_rhi_caps caps;
    VkPipelineStageFlags mesh_stages; /* task and mesh, where the device has them: beside the vertex stage */
    vkr_masks masks[VKR_QUEUES];

    VkCommandPool command_pool;
    vkr_slot slots[VKR_SLOTS];
    uint32_t at;
    uint64_t submitted, completed;
    fx_rhi__patience patience;
    fx_rhi_teller teller;
    bool lost;                 /* the card stopped or was given up, or a list was refused: nothing more is recorded */
    bool gone;                 /* and there is nothing left to wait for */
    bool given_up;             /* yet the card may be at it still: nothing it uses is freed */
    char fault[256];           /* what was told of it; "" while it goes */
    VkSemaphore timeline;      /* the graphics queue's submissions, for the compute queue to wait on */
    uint64_t wait_compute;     /* a compute value the graphics queue's next submissions wait for */
    uint64_t uploaded;         /* the serial of the last recording that copied into a buffer */
    vkr_compute compute;
    vkr_rays rays;
    vkr_grave *graves;
    uint32_t grave_count, grave_capacity;
    vkr_texture **outside;     /* the outside textures, handed back at the end of every submit */
    uint32_t outside_count, outside_capacity;

    VkDescriptorSetLayout layouts[VKR_SETS];
    VkPipelineLayout layout;
    bool nulls;                /* a storage slot can hold nothing; else it holds a dummy, which keeps what is written there */
    vkr_buffer *dummy_buffer;
    vkr_texture *dummy_texture, *dummy_image;
    vkr_sampler dummy_sampler;

    VkQueryPool queries;
    double ns_per_tick;
    fx_rhi_timing_ring timing;

    VkPipelineCache pipeline_cache;
    fx_rhi_shader_cache cache;
    bool has_cache;
    uint8_t cache_key[32];
    _Atomic uint32_t pipelines_unsaved, quiet_frames; /* a pipeline may be made on any thread */

    vkr_version landing;       /* readbacks land here, kept and grown */
    uint64_t landing_size;

    /* The open recording, and the one commands go into now: the compute
     * queue's for a moment while a submit to it is recorded. */
    VkCommandBuffer cmd;
    vkr_slot *slot;
    uint32_t list_queue;
    bool recording, has_work, in_pass;
    uint32_t acquired_count, lists;

    /* The open pass. */
    VkFormat pass_colors[FX_RHI_MAX_COLOR_ATTACHMENTS], pass_depth;
    uint32_t pass_color_count, pass_samples, pass_extent[2];
    vkr_moved moved[VKR_MOVES];
    uint32_t moved_count;

    /* What draws and dispatches read. */
    vkr_side sides[2];
    VkPipeline bound[2];       /* at the graphics and compute points */
    VkBuffer vertex_buffers[VKR_VERTEX_SLOTS];
    VkDeviceSize vertex_offsets[VKR_VERTEX_SLOTS];
    uint32_t vertex_low, vertex_high; /* the run of slots changed */
    VkBuffer index_buffer;
    VkIndexType index_type;
    bool index_dirty;
    VkDeviceSize uniform_range, storage_range; /* the most one binding reads */
    fx_rhi__ffx *upscaler;     /* AMD's library, where it is beside this one */
} vkr_device;

/* Queue (fluxion_rhi_vulkan_queue.c). */
static inline uint64_t vkr_serial(const vkr_device *d) { return d->submitted + 1; }
/* The value the list being recorded will have on its queue. */
static inline uint64_t vkr_next(const vkr_device *d) { return d->list_queue == VKR_COMPUTE ? d->compute.submitted + 1 : d->submitted + 1; }
static inline void vkr_use(vkr_device *d, vkr_version *v) { v->busy[d->list_queue] = vkr_next(d); }
fx_rhi_result fx_rhi__vk_record(vkr_device *d);
fx_rhi_result fx_rhi__vk_ensure(vkr_device *d);
fx_rhi_result fx_rhi__vk_finish(vkr_device *d);
fx_rhi_result fx_rhi__vk_flush(vkr_device *d);
void fx_rhi__vk_poll(vkr_device *d);
/* Whether neither queue may still use a version. */
bool fx_rhi__vk_idle(vkr_device *d, const vkr_version *v);
fx_rhi_result fx_rhi__vk_wait_for(vkr_device *d, uint64_t serial);
fx_rhi_result fx_rhi__vk_wait_compute(vkr_device *d, uint64_t value);
bool fx_rhi__vk_wait_idle(vkr_device *d);
fx_rhi_result fx_rhi__vk_told(vkr_device *d, VkResult r);
fx_rhi_result fx_rhi__vk_refused(vkr_device *d, VkResult r);
bool fx_rhi__vk_goes_on(vkr_device *d, fx_rhi__stall *stall, VkResult r);
static inline uint64_t vkr_step(const vkr_device *d) { return d->patience.step_ms * 1000000ull; } /* in ns, as Vulkan counts */
fx_rhi_result fx_rhi__vk_wait_semaphore(vkr_device *d, VkSemaphore semaphore, uint64_t value);
void fx_rhi__vk_collect(vkr_device *d);
/* Freed once the GPU is past everything recorded so far on both queues, the open recording too. */
void fx_rhi__vk_bury(vkr_device *d, vkr_grave grave);
void fx_rhi__vk_abandon(vkr_device *d);
fx_rhi_result fx_rhi__vk_result(VkResult r);
/* Memory: a buffer bound to its own allocation, mapped where host. */
fx_rhi_result fx_rhi__vk_buffer(vkr_device *d, VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags wanted, VkMemoryPropertyFlags extra,
                                vkr_version *out);
void fx_rhi__vk_free_version(vkr_device *d, const vkr_version *v);
int32_t fx_rhi__vk_memory_type(const vkr_device *d, uint32_t allowed, VkMemoryPropertyFlags wanted);
/* Room in the open recording's arena: where to write, and its buffer and offset. */
fx_rhi_result fx_rhi__vk_staging(vkr_device *d, VkDeviceSize size, VkBuffer *buffer, VkDeviceSize *offset, uint8_t **mapped);
/* The landing buffer, at least size bytes. */
fx_rhi_result fx_rhi__vk_land(vkr_device *d, VkDeviceSize size);
/* The stages that use a subresource waiting in a layout, and what they read
 * and write of it there. */
typedef struct vkr_layout_use { VkPipelineStageFlags stages; VkAccessFlags reads, writes; } vkr_layout_use;
vkr_layout_use fx_rhi__vk_use_of(VkImageLayout layout);
/* A move from where a subresource waits to where it is used, the stages and
 * accesses read off the two layouts; discard starts it from nothing (what
 * was in it is not kept), still after what used it last. */
void fx_rhi__vk_move(vkr_barriers *b, VkImage image, VkImageSubresourceRange range, VkImageLayout from, VkImageLayout to, bool discard);
void fx_rhi__vk_barrier(vkr_device *d, vkr_barriers *b);
/* A memory barrier between two kinds of use, on the queue being recorded. */
void fx_rhi__vk_memory_barrier(vkr_device *d, VkPipelineStageFlags src, VkAccessFlags src_access, VkPipelineStageFlags dst, VkAccessFlags dst_access);
static inline VkImageSubresourceRange vkr_range(VkImageAspectFlags aspect, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers) {
    return (VkImageSubresourceRange){aspect, mip, mips, layer, layers};
}

/* Rays (fluxion_rhi_vulkan_rays.c). */
void fx_rhi__vk_open_rays(vkr_device *d);
void fx_rhi__vk_close_rays(vkr_device *d);
void fx_rhi__vk_free_placed(vkr_device *d, const vkr_placed *p);
fx_rhi_result fx_rhi__vk_build_ray_mesh(vkr_device *d, vkr_ray_mesh *m, vkr_buffer *vertices, vkr_buffer *indices, const fx_rhi_command *c);
fx_rhi_result fx_rhi__vk_compact_ray_mesh(vkr_device *d, vkr_ray_mesh *m);
fx_rhi_result fx_rhi__vk_build_ray_scene(vkr_device *d, vkr_ray_scene *s, vkr_buffer *instances, const fx_rhi_command *c);
/* The end of every submit on the graphics queue, and of one given up. */
void fx_rhi__vk_ask_sizes(vkr_device *d);

/* Across the other files. */
VkFormat fx_rhi__vk_format(fx_rhi_format format);
VkSampleCountFlagBits fx_rhi__vk_samples(uint32_t count);
VkCompareOp fx_rhi__vk_compare(fx_rhi_compare compare);
fx_rhi_result fx_rhi__vk_target_view(vkr_device *d, vkr_texture *t, uint32_t mip, uint32_t layer, VkImageView *out);
fx_rhi_result fx_rhi__vk_storage_view(vkr_device *d, vkr_texture *t, uint32_t mip, VkImageView *out);
fx_rhi_result fx_rhi__vk_pipeline_for(vkr_device *d, vkr_pipeline *p, VkFormat color, VkPipeline *out);
void fx_rhi__vk_free_texture(vkr_device *d, vkr_texture *t);
void fx_rhi__vk_free_pipeline(vkr_device *d, vkr_pipeline *p);
void fx_rhi__vk_generate_mips(vkr_device *d, vkr_texture *t);
void fx_rhi__vk_end_pass(vkr_device *d);
void fx_rhi__vk_hand_back(vkr_device *d);
/* The swap chain's image for the frame, acquired the first time a pass asks. */
void fx_rhi__vk_free_surface(vkr_device *d, vkr_surface *s);
fx_rhi_result fx_rhi__vk_acquire(vkr_device *d, vkr_surface *s, VkSemaphore signal, bool *acquired);
void fx_rhi__vk_save_pipeline_cache(vkr_device *d);
void fx_rhi__vk_frame_shown(vkr_device *d);
fx_rhi_result fx_rhi__vk_make_dummies(vkr_device *d);
void fx_rhi__vk_free_dummies(vkr_device *d);

/* The vtable's. */
fx_rhi_result fx_rhi__vk_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native);
void fx_rhi__vk_destroy_buffer(void *impl, void *native);
fx_rhi_result fx_rhi__vk_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size);
fx_rhi_result fx_rhi__vk_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size);
fx_rhi_result fx_rhi__vk_read_later(void *impl, void *native, size_t offset, size_t size, void **out);
bool fx_rhi__vk_take_later(void *impl, void *pending, void *out, size_t size);
void fx_rhi__vk_drop_later(void *impl, void *pending);
fx_rhi_result fx_rhi__vk_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__vk_allocate_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__vk_settle_texture(void *impl, void *native, const fx_rhi_texture_desc *desc);
void fx_rhi__vk_destroy_texture(void *impl, void *native);
fx_rhi_result fx_rhi__vk_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native);
/* A texture over an image the device did not make alone, which waits in rest between submits. */
fx_rhi_result fx_rhi__vk_adopt(vkr_device *d, VkImage image, const fx_rhi_texture_desc *shape, VkImageLayout rest, vkr_texture **out);
#if FX_PLATFORM_WINDOWS
bool fx_rhi__vk_opens_shared(const vkr_device *d);
fx_rhi_result fx_rhi__vk_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__vk_open_shared_fence(void *impl, uintptr_t handle, void **native);
void fx_rhi__vk_destroy_shared_fence(void *impl, void *native);
fx_rhi_result fx_rhi__vk_signal_shared_fence(void *impl, void *native, uint64_t value);
uint64_t fx_rhi__vk_shared_fence_value(void *impl, void *native);
#endif
fx_rhi_result fx_rhi__vk_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region, const void *bytes,
                                       size_t row_pitch, size_t slice_pitch);
fx_rhi_result fx_rhi__vk_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);
fx_rhi_result fx_rhi__vk_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native);
void fx_rhi__vk_destroy_sampler(void *impl, void *native);
fx_rhi_result fx_rhi__vk_create_bindless(void *impl, const fx_rhi_bindless_desc *desc, void **native);
void fx_rhi__vk_destroy_bindless(void *impl, void *native);
fx_rhi_result fx_rhi__vk_bindless_texture(void *impl, void *table, uint32_t index, void *texture);
fx_rhi_result fx_rhi__vk_bindless_sampler(void *impl, void *table, uint32_t index, void *sampler);
fx_rhi_result fx_rhi__vk_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
void fx_rhi__vk_destroy_shader(void *impl, void *native);
fx_rhi_result fx_rhi__vk_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
fx_rhi_result fx_rhi__vk_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
void fx_rhi__vk_destroy_pipeline(void *impl, void *native);
fx_rhi_result fx_rhi__vk_create_ray_mesh(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native);
void fx_rhi__vk_destroy_ray_mesh(void *impl, void *native);
void fx_rhi__vk_ray_mesh_info(void *impl, void *native, fx_rhi_ray_info *out);
fx_rhi_result fx_rhi__vk_create_ray_scene(void *impl, const fx_rhi_ray_scene_desc *desc, void **native);
void fx_rhi__vk_destroy_ray_scene(void *impl, void *native);
void fx_rhi__vk_ray_scene_info(void *impl, void *native, fx_rhi_ray_info *out);
fx_rhi_result fx_rhi__vk_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native);
void fx_rhi__vk_destroy_surface(void *impl, void *native);
fx_rhi_result fx_rhi__vk_resize_surface(void *impl, void *native, uint32_t width, uint32_t height);
void fx_rhi__vk_surface_size(void *impl, void *native, uint32_t size[2]);
fx_rhi_result fx_rhi__vk_present(void *impl, void *native, fx_rhi_present_mode mode);
uint32_t fx_rhi__vk_color_spaces(void *impl, void *native);
fx_rhi_result fx_rhi__vk_set_color_space(void *impl, void *native, fx_rhi_color_space space);
fx_rhi_format fx_rhi__vk_surface_format(void *impl, void *native);
fx_rhi_result fx_rhi__vk_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);
fx_rhi_result fx_rhi__vk_submit_to(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                                   fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done);
bool fx_rhi__vk_fence_reached(void *impl, fx_rhi_queue queue, uint64_t value);
fx_rhi_point fx_rhi__vk_point_now(void *impl);
bool fx_rhi__vk_point_passed(void *impl, fx_rhi_point point);
fx_rhi_result fx_rhi__vk_wait_fence(void *impl, fx_rhi_queue queue, uint64_t value);

#endif
