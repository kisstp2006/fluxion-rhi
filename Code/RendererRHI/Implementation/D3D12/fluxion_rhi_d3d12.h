/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Direct3D 12 backend, inside: feature level 11.0, a direct queue and,
 * beside it, a compute queue.
 *
 * A mesh lives on the card, what is written every frame in upload heap. A
 * buffer that is not dynamic is copied into a default-heap buffer through the
 * open list; one written too often (RESTLESS times) moves to upload heap. An
 * upload-heap buffer is mapped for its life, and one the GPU may still read
 * is written into another version that starts as its CPU copy, the way a
 * Direct3D 11 driver renames a buffer written with discard.
 *
 * One root signature for every pipeline, drawing or dispatching: a root CBV
 * per uniform slot, a table of textures and one of samplers, a root UAV per
 * storage buffer (an address: nothing checks a shader against the range
 * bound), a table of storage textures and, where the binding tier is 2 or
 * more, a bindless table of textures and one of samplers in space 1. A list
 * keeps the graphics and the compute root arguments apart, as the core keeps
 * a draw's bindings and a dispatch's. Every texture's view and sampler's
 * descriptor is written once into a heap shaders do not see; a draw or
 * dispatch whose tables changed copies each, in one call, into the next part
 * of a shader-visible ring. Bindless tables live past the rings, in the same
 * heaps, and are written in place.
 *
 * Recordings in flight: a submit, an upload or a readback records into the
 * next of D3D12_SLOTS slots (an allocator, its part of the rings and an
 * upload arena), executes and signals without waiting; a slot is waited for
 * only when it comes round again. What the GPU may still use is released once
 * both queues' fences pass it. One list a frame: it is executed when
 * something needs it done (a present, a flush, a readback, a surface's end, a
 * fence) or after D3D12_MAX_LISTS submits. A texture's state is kept on the
 * CPU, as the queue runs lists in order: sampled between submits, and a pass,
 * a write or a read moves it and moves it back. A storage or indirect buffer on
 * the card has its state kept too, per queue, for the list being recorded:
 * it decays to COMMON when that list ends, and is never left to be promoted,
 * as a barrier would then have to know what to. Chains of levels are drawn,
 * each from the one above.
 *
 * The compute queue records a submit into a list of its own and executes it
 * at once, behind the other queue's fence where it is told to wait, and
 * behind the list that last copied a buffer's bytes up. It binds buffers
 * only. Pipelines are made through a pipeline library kept in the
 * shader cache under a key of the card.
 *
 * A ray mesh or scene is a buffer of its own in the one state a structure
 * has. The open list builds them, in scratch memory that is kept and used
 * over; what one build or trace leaves for the next is a UAV barrier, put in
 * only where something written is about to be read or something read written.
 * What a compactable mesh needs is copied where the CPU reads it by the
 * submit that built it. The scene traced is a root SRV, there only where
 * shaders can trace. */
#ifndef FLUXION_RHI_D3D12_H
#define FLUXION_RHI_D3D12_H

/* Methods that return a struct (a heap's first handle) as inline functions,
 * which pass it back the way the Windows ABI does. */
#define WIDL_C_INLINE_WRAPPERS
#include "../D3DCommon/fluxion_rhi_d3d.h"
#include <d3d12.h>
#include <dxgi1_4.h>

#include "../fluxion_rhi_patience.h"
#include "../fluxion_rhi_readback.h"
#include "../fluxion_rhi_timing.h"
#include "../Upscale/fluxion_rhi_ffx.h"

static const GUID fx_rhi_iid_d3d12_resource = {0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}};
static const GUID fx_rhi_iid_d3d12_allocator = {0x6102dee4, 0xaf59, 0x4b09, {0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24}};
static const GUID fx_rhi_iid_d3d12_list = {0x5b160d0f, 0xac1b, 0x4185, {0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55}};
static const GUID fx_rhi_iid_d3d12_list5 = {0x55050859, 0x4024, 0x474c, {0x87, 0xf5, 0x64, 0x72, 0xea, 0xee, 0x44, 0xea}};
static const GUID fx_rhi_iid_d3d12_list2 = {0x38c3e585, 0xff17, 0x412c, {0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28}};
static const GUID fx_rhi_iid_d3d12_list6 = {0xc3827890, 0xe548, 0x4cfa, {0x96, 0xcf, 0x56, 0x89, 0xa9, 0x37, 0x0f, 0x80}};
static const GUID fx_rhi_iid_d3d12_memory = {0x6b3b2502, 0x6e51, 0x45b3, {0x90, 0xee, 0x98, 0x84, 0x26, 0x5e, 0x8d, 0xf3}};
static const GUID fx_rhi_iid_d3d12_device3 = {0x81dadc15, 0x2bad, 0x4392, {0x93, 0xc5, 0x10, 0x13, 0x45, 0xc4, 0xaa, 0x98}};
static const GUID fx_rhi_iid_d3d12_fence = {0x0a753dcf, 0xc4d8, 0x4b91, {0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76}};
static const GUID fx_rhi_iid_d3d12_root_signature = {0xc54a6b66, 0x72df, 0x4ee8, {0x8b, 0xe5, 0xa9, 0x46, 0xa1, 0x42, 0x92, 0x14}};
static const GUID fx_rhi_iid_d3d12_heap = {0x8efb471d, 0x616c, 0x4f49, {0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51}};
static const GUID fx_rhi_iid_d3d12_pipeline = {0x765a30f3, 0xf624, 0x4c6f, {0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45}};
static const GUID fx_rhi_iid_d3d12_query_heap = {0x0d9658ae, 0xed45, 0x469e, {0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4}};
static const GUID fx_rhi_iid_d3d12_signature = {0xc36a797c, 0xec80, 0x4f0a, {0x89, 0x85, 0xa7, 0xb2, 0x47, 0x50, 0x82, 0xd1}};
static const GUID fx_rhi_iid_d3d12_device1 = {0x77acce80, 0x638e, 0x4e65, {0x88, 0x95, 0xc1, 0xf2, 0x33, 0x86, 0x86, 0x3e}};
static const GUID fx_rhi_iid_d3d12_device2 = {0x30baa41e, 0xb15b, 0x475c, {0xa0, 0xbb, 0x1a, 0xf5, 0xc5, 0xb6, 0x43, 0x28}};
static const GUID fx_rhi_iid_d3d12_library = {0xc64226a8, 0x9201, 0x46af, {0xb4, 0xcc, 0x53, 0xfb, 0x9f, 0xf7, 0x41, 0x4f}};
static const GUID fx_rhi_iid_d3d12_library1 = {0x80eabf42, 0x2568, 0x4e5e, {0xbd, 0x82, 0xc3, 0x7f, 0x86, 0x96, 0x1d, 0xc3}};
static const GUID fx_rhi_iid_d3d12_device5 = {0x8b4f173b, 0x2fea, 0x4b80, {0x8f, 0x58, 0x43, 0x07, 0x19, 0x1a, 0xb9, 0x5d}};
static const GUID fx_rhi_iid_d3d12_list4 = {0x8754318e, 0xd3a9, 0x4541, {0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74}};

enum {
    D3D12_VERTEX_SLOTS = 8,
    D3D12_ATTRIBUTES = 16,
    D3D12_UNIFORM_SLOTS = 12,              /* b0..b11: two words each of the root's 64 */
    D3D12_TEXTURE_SLOTS = FX_RHI_MAX_TEXTURE_SLOTS,
    D3D12_STORAGE_BUFFERS = FX_RHI_MAX_STORAGE_BUFFERS,   /* u0..u7, a table of one raw view each */
    D3D12_STORAGE_TEXTURES = FX_RHI_MAX_STORAGE_TEXTURES, /* u8..u11, a table */
    /* The root's parameters, those a binding tier of 1 has not got last. */
    D3D12_ROOT_TEXTURES = D3D12_UNIFORM_SLOTS,
    D3D12_ROOT_SAMPLERS = D3D12_ROOT_TEXTURES + 1,
    D3D12_ROOT_STORAGE = D3D12_ROOT_SAMPLERS + 1,
    D3D12_ROOT_IMAGES = D3D12_ROOT_STORAGE + D3D12_STORAGE_BUFFERS,
    D3D12_ROOT_BINDLESS_TEXTURES = D3D12_ROOT_IMAGES + 1,
    D3D12_ROOT_BINDLESS_SAMPLERS = D3D12_ROOT_BINDLESS_TEXTURES + 1,
    D3D12_ROOT_TIER1 = D3D12_ROOT_IMAGES,
    D3D12_ROOT_PARAMETERS = D3D12_ROOT_BINDLESS_SAMPLERS + 1,
    D3D12_ROOT_RAY_SCENE = D3D12_ROOT_PARAMETERS, /* after them all, where shaders trace rays */
    D3D12_ROOT_WITH_RAYS = D3D12_ROOT_RAY_SCENE + 1,
    D3D12_RAY_SPACE = 2,                   /* the traced scene is its t0 */
    D3D12_SRV_DESCRIPTORS = 16384,         /* a heap cannot grow: textures and their storage levels alive at once */
    D3D12_SAMPLER_DESCRIPTORS = 256,
    D3D12_RTV_DESCRIPTORS = 256,
    D3D12_DSV_DESCRIPTORS = 64,
    D3D12_PASS_RTVS = FX_RHI_MAX_COLOR_ATTACHMENTS, /* the first RTVs: a pass's other levels and layers */
    D3D12_MIP_RTV = D3D12_PASS_RTVS,       /* then the one a level of a chain is drawn into */
    D3D12_FIRST_RTV = D3D12_MIP_RTV + 1,
    D3D12_PASS_DSV = 0,                    /* a pass's depth at another level or layer */
    D3D12_FIRST_DSV = 1,
    D3D12_NULL_SRV = 0,                    /* what an empty table slot reads */
    D3D12_SCRATCH_SRV = 1,                 /* the level a chain is drawn from */
    D3D12_NULL_UAV = 2,                    /* what an empty storage texture slot is */
    D3D12_FIRST_SRV = 3,
    D3D12_PLAIN_SAMPLER = 0,
    D3D12_MIP_SAMPLER = 1,                 /* linear, clamped: what a level is filtered down with */
    D3D12_FIRST_SAMPLER = 2,
    D3D12_SLOTS = 4,
    /* The shader-visible heaps: the rings, a slot's part each; a table of
     * null storage textures; the bindless tables. A visible sampler heap
     * holds 2048. */
    D3D12_BINDLESS_TEXTURES = 16384,
    D3D12_BINDLESS_SAMPLERS = 256,
    D3D12_RING_SRVS = 65536 / D3D12_SLOTS,
    D3D12_RING_SAMPLERS = (2048 - D3D12_BINDLESS_SAMPLERS) / D3D12_SLOTS,
    D3D12_NULL_IMAGES = D3D12_RING_SRVS * D3D12_SLOTS,
    D3D12_NULL_STORAGE = D3D12_NULL_IMAGES + D3D12_STORAGE_TEXTURES, /* an empty storage buffer slot */
    /* The raw views storage buffers are bound through, a buffer's or a
     * part's each: a root UAV carries no size, and a shader asks a buffer
     * its length. */
    D3D12_STORAGE_VIEWS = 16384,
    D3D12_VISIBLE_STORAGE = D3D12_NULL_STORAGE + 1,
    D3D12_VISIBLE_BINDLESS = D3D12_VISIBLE_STORAGE + D3D12_STORAGE_VIEWS,
    D3D12_VISIBLE_SRVS = D3D12_VISIBLE_BINDLESS + D3D12_BINDLESS_TEXTURES,
    D3D12_VISIBLE_SAMPLERS = D3D12_RING_SAMPLERS * D3D12_SLOTS + D3D12_BINDLESS_SAMPLERS,
    D3D12_LOADING_LOCKS = 16,              /* a pipeline's is the first digit of its name in the library */
    D3D12_KEPT_LANDINGS = 8,               /* readbacks' landing buffers kept for the next ones */
    D3D12_TABLES = 64,                     /* bindless tables alive at once */
    D3D12_MAX_LISTS = 64,
    D3D12_RESTLESS = 8,
    D3D12_ARENA = 1 << 20,                 /* a slot's upload arena, at least */
    D3D12_QUIET_FRAMES = 120,              /* presents with no new pipeline before the library is kept */
    D3D12_PARTS = 1024,                    /* the names kept of what a queue was given last */
    D3D12_QUIET_RECORDINGS = 60,           /* a slot's recordings that upload little before a grown arena is let go */
};

/* What a binding goes to: the core's draws, inside passes, and dispatches. */
enum { D3D12_DRAWING = 0, D3D12_DISPATCHING = 1 };
/* The queues, as fx_rhi_queue numbers them. */
enum { D3D12_GRAPHICS = 0, D3D12_COMPUTE = 1, D3D12_QUEUES = 2 };

/* One copy of an upload-heap buffer's memory, mapped for its life, and the
 * fence values, a queue's each, of the last lists that read it. */
typedef struct d3d12_version {
    ID3D12Resource *resource;
    uint8_t *mapped;
    D3D12_GPU_VIRTUAL_ADDRESS address;
    uint64_t busy[D3D12_QUEUES];
} d3d12_version;

/* A storage buffer's part as a shader writes it: a raw view at index of
 * the visible heap's storage views, made the first time the part is bound. */
typedef struct d3d12_view { uint32_t offset, size, index; } d3d12_view;

/* The state a list being recorded left a buffer in; another list's is gone. */
typedef struct d3d12_held { uint64_t list; D3D12_RESOURCE_STATES state; } d3d12_held;

typedef struct d3d12_buffer {
    d3d12_version current;       /* a local buffer's is the local resource */
    d3d12_version *spare;
    uint32_t spare_count, spare_capacity;
    uint8_t *shadow;             /* its bytes on the CPU, which a new version starts as; a storage one has none */
    size_t written;              /* how far anything was written: a version copies no further */
    uint32_t size;
    ID3D12Resource *local;       /* in the card's memory, or NULL */
    D3D12_RESOURCE_STATES reading; /* what a draw reads a local one as */
    uint32_t rewrites;
    bool storage;                /* written by shaders: on the card, its bytes the GPU's */
    bool tracked;                /* local and storage, indirect or for rays: its states are said, never promoted */
    fx_rhi_access access;
    d3d12_held held[D3D12_QUEUES];
    uint64_t entered;            /* the last submit it was entered among the used of */
    d3d12_view *views;           /* a storage buffer's, kept until it goes */
    uint32_t view_count;
} d3d12_buffer;

typedef struct d3d12_texture {
    ID3D12Resource *resource;
    fx_rhi_dimension dimension;
    uint32_t width, height, layers, mip_levels, samples; /* layers: an array's, a cube's six, a volume's slices */
    fx_rhi_format format;
    DXGI_FORMAT view;            /* what its views and copies say: colour, or depth's own */
    bool volume, arrayed;        /* arrayed: an array or a cube */
    bool readable;               /* a depth texture sampled too */
    bool outside;                /* an image made outside the device: its rest is the state it came in, never moved */
    uint32_t srv_index;
    D3D12_CPU_DESCRIPTOR_HANDLE srv;
    int32_t rtv_index, dsv_index; /* -1: none */
    D3D12_CPU_DESCRIPTOR_HANDLE rtv, dsv;
    D3D12_RESOURCE_STATES state, rest; /* where the open list left it; where it waits */
    fx_rhi__ffx_history *history; /* an upscale's output's frames before, once it has been one */
} d3d12_texture;

typedef struct d3d12_sampler { uint32_t index; D3D12_CPU_DESCRIPTOR_HANDLE cpu; } d3d12_sampler;

/* A shader's stages as a pipeline state reads them while it is made. */
enum { D3D12_VS = 0, D3D12_PS, D3D12_CS, D3D12_AS, D3D12_MS, D3D12_STAGES };
typedef struct d3d12_shader {
    fx_rhi_hlsl_code code[D3D12_STAGES];
    void *dxil[D3D12_STAGES]; /* DXIL given, copied: the caller's goes after create_shader */
} d3d12_shader;

typedef struct d3d12_pipeline {
    ID3D12PipelineState *pso;
    D3D_PRIMITIVE_TOPOLOGY topology;
    UINT strides[D3D12_VERTEX_SLOTS];
    uint32_t buffer_count;
    bool mesh;
    char *label; /* for debugging alone */
} d3d12_pipeline;

/* Where a bindless table's textures and samplers start in the visible heaps,
 * and how many. */
typedef struct d3d12_bindless { uint32_t texture_first, textures, sampler_first, samplers; } d3d12_bindless;

/* What the card is at (fluxion_rhi_d3d12_marks.c). A part of a list: what a
 * name in it says, else a pass, else a submit. */
typedef struct d3d12_part {
    uint64_t submit;
    uint32_t pass;             /* the submit's first is 1; 0: what is before it */
    uint32_t size;             /* of the name; 0: none */
    char name[FX_RHI_MAX_NAME];
} d3d12_part;

/* The parts of a queue are numbered from 1: the last begun and the last
 * ended, as the card writes them. */
typedef struct d3d12_seen { uint32_t begun, ended; } d3d12_seen;

typedef struct d3d12_marks {
    ID3D12GraphicsCommandList2 *lists[D3D12_QUEUES]; /* NULL where the queue's cannot write a number */
    void *memory;              /* the process's own, NULL where it is a readback buffer's */
    ID3D12Heap *heap;          /* made of it */
    ID3D12Resource *buffer;
    D3D12_GPU_VIRTUAL_ADDRESS address;
    volatile d3d12_seen *seen; /* one a queue */
    uint32_t last[D3D12_QUEUES];  /* the last part recorded */
    uint32_t given[D3D12_QUEUES]; /* and the last handed to the queue */
    uint32_t pass;             /* of the submit being recorded */
    bool named;                /* what is recorded now has a name */
    d3d12_part parts[D3D12_QUEUES][D3D12_PARTS]; /* by their numbers, going round */
} d3d12_marks;

/* A run of a visible heap's bindless region a table holds. */
typedef struct d3d12_span { uint32_t first, count; } d3d12_span;
typedef struct d3d12_spans { d3d12_span used[D3D12_TABLES]; uint32_t count, limit; } d3d12_spans;

typedef struct d3d12_surface {
    IDXGISwapChain3 *chain;
    ID3D12Resource *back_buffers[FX_RHI_BACK_BUFFERS];
    int32_t rtv_index[FX_RHI_BACK_BUFFERS]; /* in the device's RTV heap; -1: none */
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs[FX_RHI_BACK_BUFFERS];
    uint32_t width, height, flags;
    fx_rhi_color_space space;
} d3d12_surface;

/* Where a colour attachment's samples go when its pass ends. */
typedef struct d3d12_resolve { d3d12_texture *texture; ID3D12Resource *resource; DXGI_FORMAT format; } d3d12_resolve;

/* What the open pass draws into. A colour's resource is its back buffer's
 * (texture NULL) or its texture's. */
typedef struct d3d12_target {
    uint32_t count;
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs[FX_RHI_MAX_COLOR_ATTACHMENTS];
    ID3D12Resource *resources[FX_RHI_MAX_COLOR_ATTACHMENTS];
    d3d12_texture *textures[FX_RHI_MAX_COLOR_ATTACHMENTS];
    d3d12_resolve resolves[FX_RHI_MAX_COLOR_ATTACHMENTS];
    bool has_dsv;
    D3D12_CPU_DESCRIPTOR_HANDLE dsv;
    d3d12_texture *depth;
    d3d12_texture *rate; /* its shading rate picture, or NULL */
    D3D12_RESOURCE_STATES states[FX_RHI_MAX_COLOR_ATTACHMENTS], depth_state, rate_state; /* where each texture was before, and goes back to */
    uint32_t width, height;
} d3d12_target;

/* One recording on its way: its allocator, the fence value its execute
 * signalled (0: none), the upload arena its copies read from, and whether one
 * of them reads a staging buffer of its own. */
typedef struct d3d12_slot {
    ID3D12CommandAllocator *allocator;
    uint64_t value;
    ID3D12Resource *arena;
    uint8_t *arena_mapped;
    uint64_t arena_size, arena_used;
    uint32_t arena_quiet; /* recordings in a row that needed no more than D3D12_ARENA of it */
    bool own;
} d3d12_slot;

/* What waits for both queues to be past it: an object to release, or (what
 * NULL) a place to give back, a run of spans or (NULL too) a storage view. */
typedef struct d3d12_grave { fx_rhi_point until; IUnknown *what; d3d12_spans *spans; uint32_t place; } d3d12_grave;

/* A part of the slot's arena, or a staging buffer of its own. */
typedef struct d3d12_staging { ID3D12Resource *resource; uint64_t offset; uint8_t *mapped; } d3d12_staging;

/* What a draw or a dispatch has bound in the submit being recorded, as said
 * to the list: an address 0 is nothing said. */
typedef struct d3d12_side {
    d3d12_pipeline *pipeline;
    D3D12_GPU_VIRTUAL_ADDRESS uniforms[D3D12_UNIFORM_SLOTS];
    D3D12_GPU_DESCRIPTOR_HANDLE storage[D3D12_STORAGE_BUFFERS]; /* a raw view's table; 0: the null one */
    const d3d12_buffer *storage_of[D3D12_STORAGE_BUFFERS];      /* whose view it is */
    D3D12_CPU_DESCRIPTOR_HANDLE textures[D3D12_TEXTURE_SLOTS], samplers[D3D12_TEXTURE_SLOTS];
    d3d12_texture *images[D3D12_STORAGE_TEXTURES]; /* storage textures, a UAV each written at the dispatch or draw */
    uint32_t image_mips[D3D12_STORAGE_TEXTURES];
    bool textures_dirty, samplers_dirty, images_dirty;
    const d3d12_bindless *bindless;
    D3D12_GPU_VIRTUAL_ADDRESS scene; /* the ray scene its shaders trace */
} d3d12_side;

/* A ray mesh's or scene's memory: in the one state a structure has, from its
 * making on. */
typedef struct d3d12_structure {
    ID3D12Resource *resource;
    D3D12_GPU_VIRTUAL_ADDRESS address;
    uint64_t bytes;
    uint64_t full;               /* what a build of its shape needs */
    uint64_t build_scratch, refit_scratch;
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags;
    uint64_t written;            /* the run of builds, d3d12_rays' run, that wrote it last; 0: its memory holds nothing */
} d3d12_structure;

typedef struct d3d12_ray_mesh {
    d3d12_structure structure;
    D3D12_RAYTRACING_GEOMETRY_DESC *geometry; /* a range each, its buffers' addresses filled in by a build */
    fx_rhi_ray_range *ranges;
    uint32_t range_count, vertex_stride, index_size;
    bool compactable;
    uint32_t size_index;         /* a compactable one's among the sizes */
    uint64_t size_told;          /* the fence value its size is copied by; 0: none asked */
    uint64_t compacted;          /* that size, once read */
    bool moved;                  /* into it, since its last build */
} d3d12_ray_mesh;

typedef struct d3d12_ray_scene { d3d12_structure structure; } d3d12_ray_scene;

/* What builds share: the newer interfaces they are made with, scratch
 * memory, what the lists so far have written and read of structures with no
 * barrier after, and the compactable meshes' sizes. */
typedef struct d3d12_rays {
    ID3D12Device5 *device;       /* NULL: no structures */
    ID3D12GraphicsCommandList4 *list; /* the graphics list's */
    bool queries;                /* shaders trace */
    ID3D12Resource *scratch;
    uint64_t scratch_size, scratch_used;
    bool wrote, read;
    uint64_t run;                /* the builds since the last barrier, numbered from 1 */
    ID3D12Resource *sizes, *sizes_landing; /* a uint64 a compactable mesh, on the card and where the CPU reads it */
    uint64_t sizes_list;         /* the last list that copied them, by its fence value */
    const uint64_t *sizes_mapped;
    fx_rhi__slots size_slots;
    d3d12_ray_mesh **built;      /* the compactable meshes this submit built */
    uint32_t built_count, built_capacity;
} d3d12_rays;

/* An ExecuteIndirect signature, made the first time a kind and stride is. */
typedef struct d3d12_signature { D3D12_INDIRECT_ARGUMENT_TYPE kind; uint32_t stride; ID3D12CommandSignature *signature; } d3d12_signature;

/* The compute queue: a list of its own, its allocators taken in turn, a fence. */
typedef struct d3d12_compute {
    ID3D12CommandQueue *queue;
    ID3D12GraphicsCommandList *list;
    ID3D12CommandAllocator *allocators[D3D12_SLOTS];
    uint64_t values[D3D12_SLOTS];
    uint32_t at;
    ID3D12Fence *fence;
    uint64_t fence_value, completed;
} d3d12_compute;

/* A buffer in memory a readback lands in, and the fence value once its copy is made. */
typedef struct d3d12_landing {
    ID3D12Resource *buffer;
    uint64_t size, done;
} d3d12_landing;

typedef struct d3d12_device {
    fx_rhi_dxgi dxgi;
    fx_d3d_d3d12 lib;
    fx_rhi_hlsl hlsl;
    ID3D12Device *device;
    ID3D12Device2 *device2;      /* where there are mesh shaders */
    ID3D12CommandQueue *queue;
    ID3D12GraphicsCommandList *list; /* the compute queue's while one of its submits is recorded */
    ID3D12GraphicsCommandList *graphics_list;
    ID3D12GraphicsCommandList5 *list5; /* the graphics list's, where a picture sets the shading rate */
    ID3D12GraphicsCommandList6 *list6; /* the graphics list's, where there are mesh shaders */
    uint32_t rate_tile, rates;         /* the caps' shading_rate_tile and shading_rates */
    d3d12_slot slots[D3D12_SLOTS];
    uint32_t at;
    ID3D12Fence *fence;
    uint64_t fence_value, completed;
    uint64_t uploaded;           /* the value of the last list a buffer's bytes were copied by */
    d3d12_compute compute;
    d3d12_marks marks;
    HANDLE waiting;              /* what a wait for either queue sleeps on */
    fx_rhi__patience patience;
    fx_rhi_teller teller;
    bool lost;                   /* the card stopped or was given up, or a list was refused: nothing more is recorded */
    bool gone;                   /* and there is nothing left to wait for */
    uint32_t list_queue;         /* which queue's list d->list is */
    d3d12_grave *graves;
    uint32_t grave_count, grave_capacity;
    uint64_t submit;             /* the submit being recorded, numbered from 1 */
    d3d12_buffer **used;         /* bound by it */
    uint32_t used_count, used_capacity;
    d3d12_texture **outside;     /* the outside textures, handed back at the end of every submit */
    uint32_t outside_count, outside_capacity;
    uint32_t lists;
    bool recording, debug;
    char fault[4096];            /* what was told of a card that stopped; "" while it goes */
    char renderer[128];
    fx_rhi_caps caps;
    D3D12_RESOURCE_BINDING_TIER tier;
    D3D_SHADER_MODEL shader_model; /* the highest DXIL it takes; 5.1: none */
    bool keeps_pipelines;        /* a pipeline library can be made */
    fx_rhi__ffx *upscaler;       /* AMD's library, where it is beside this one */
    d3d12_rays rays;

    ID3D12RootSignature *root;
    ID3D12DescriptorHeap *srv_heap, *sampler_heap, *rtv_heap, *dsv_heap, *ring_srv_heap, *ring_sampler_heap;
    UINT srv_step, sampler_step, rtv_step, dsv_step;
    D3D12_CPU_DESCRIPTOR_HANDLE srv_start, sampler_start, rtv_start, dsv_start, ring_srv_cpu, ring_sampler_cpu;
    D3D12_GPU_DESCRIPTOR_HANDLE ring_srv_gpu, ring_sampler_gpu;
    fx_rhi__slots srv_slots, sampler_slots, rtv_slots, dsv_slots, storage_views;
    d3d12_spans bindless_textures, bindless_samplers;
    uint32_t ring_srv_used, ring_sampler_used;

    /* Chains of levels: the shader made the first time, a pipeline a format. */
    fx_rhi_hlsl_code mip_vertex, mip_pixel, mip_layered;
    ID3D12PipelineState *mip_pipelines[FX_RHI_FORMAT_COUNT][2];

    d3d12_signature *signatures;
    uint32_t signature_count;

    /* Pipelines kept between runs: the library, the cache's bytes it was
     * opened from (which it reads for its life), the cache's key for it. */
    ID3D12PipelineLibrary *library;
    ID3D12PipelineLibrary1 *library1;
    const void *library_kept;
    bool has_cache;
    fx_rhi_shader_cache cache;
    uint8_t library_key[32];
    /* A pipeline may be made on any thread. Direct3D keeps its library in
     * order itself, but for one pipeline loaded by two threads at once: a
     * name's is loaded under a lock its like share. Who stores holds storing
     * with the others who do, and who writes the library out alone. */
    SRWLOCK loading[D3D12_LOADING_LOCKS], storing;
    _Atomic uint32_t pipelines_unsaved, quiet_frames;

    /* What readbacks land in, kept and grown: one at a time, as each waits. */
    ID3D12Resource *landing;
    uint64_t landing_size;
    d3d12_landing landings[D3D12_KEPT_LANDINGS]; /* those of readbacks taken or dropped */
    uint32_t kept_landings;

    ID3D12QueryHeap *query_heap;
    ID3D12Resource *query_landing;
    ID3D12Resource *zeros;                 /* what a uniform slot nothing was bound to reads: as much as a binding covers */
    D3D12_GPU_VIRTUAL_ADDRESS no_uniforms; /* and where it is */
    double ns_per_tick;
    fx_rhi_timing_ring timing;
    uint64_t timing_done[FX_RHI_TIMING_SETS];

    /* Per submit, kept so a recording that runs out of ring goes on. */
    d3d12_side sides[2];
    uint32_t said_storage[2];    /* each side's tables from D3D12_ROOT_STORAGE to _IMAGES that the open list was told, a bit each */
    uint32_t said_uniforms[2];   /* and each side's uniform slots that it was told of another buffer than zeros */
    ID3D12PipelineState *said_pso;
    D3D_PRIMITIVE_TOPOLOGY said_topology;
    D3D12_VERTEX_BUFFER_VIEW vertex_views[D3D12_VERTEX_SLOTS];
    D3D12_VERTEX_BUFFER_VIEW said_views[D3D12_VERTEX_SLOTS];
    bool bindings_dirty;
    D3D12_INDEX_BUFFER_VIEW index_view;
    bool in_pass;
    d3d12_target target;
    D3D12_VIEWPORT viewport;
    D3D12_RECT scissor;
} d3d12_device;

#define D3D12_RELEASE(object) ((object) ? (void)IUnknown_Release((IUnknown *)(object)) : (void)0)

/* D3D12CalcSubresource: a volume is one array element whatever its depth. */
static inline UINT d3d12_subresource(const d3d12_texture *t, uint32_t mip, uint32_t layer) { return mip + (t->volume ? 0 : layer * t->mip_levels); }

static inline D3D12_CPU_DESCRIPTOR_HANDLE d3d12_at(D3D12_CPU_DESCRIPTOR_HANDLE start, uint32_t index, UINT step) {
    start.ptr += (SIZE_T)index * step;
    return start;
}

static inline D3D12_GPU_DESCRIPTOR_HANDLE d3d12_gpu_at(D3D12_GPU_DESCRIPTOR_HANDLE start, uint32_t index, UINT step) {
    start.ptr += (UINT64)index * step;
    return start;
}

/* The value the list being recorded on a queue will signal. */
static inline uint64_t d3d12_next(const d3d12_device *d, uint32_t queue) {
    return (queue == D3D12_COMPUTE ? d->compute.fence_value : d->fence_value) + 1;
}

/* Queue (fluxion_rhi_d3d12_queue.c). */
void fx_rhi__d3d12_open_list(d3d12_device *d, ID3D12GraphicsCommandList *list, bool graphics);
fx_rhi_result fx_rhi__d3d12_begin_recording(d3d12_device *d);
fx_rhi_result fx_rhi__d3d12_execute(d3d12_device *d);
fx_rhi_result fx_rhi__d3d12_flush(d3d12_device *d);
bool fx_rhi__d3d12_done(d3d12_device *d, uint32_t queue, uint64_t value);
bool fx_rhi__d3d12_lost(void *impl);
fx_rhi_result fx_rhi__d3d12_wait(d3d12_device *d, uint32_t queue, uint64_t value);
static inline fx_rhi_result fx_rhi__d3d12_wait_for(d3d12_device *d, uint64_t value) { return fx_rhi__d3d12_wait(d, D3D12_GRAPHICS, value); }
void fx_rhi__d3d12_wait_idle(d3d12_device *d);
void fx_rhi__d3d12_collect(d3d12_device *d);
void fx_rhi__d3d12_bury(d3d12_device *d, void *what);
void fx_rhi__d3d12_bury_view(d3d12_device *d, uint32_t view);
void fx_rhi__d3d12_bury_span(d3d12_device *d, d3d12_spans *spans, uint32_t first);
fx_rhi_point fx_rhi__d3d12_point_now(void *impl);
bool fx_rhi__d3d12_point_passed(void *impl, fx_rhi_point point);
fx_rhi_result fx_rhi__d3d12_storage_view(d3d12_device *d, d3d12_buffer *b, uint32_t offset, uint32_t size, D3D12_GPU_DESCRIPTOR_HANDLE *out);
void fx_rhi__d3d12_transition(d3d12_device *d, d3d12_texture *t, D3D12_RESOURCE_STATES to);
void fx_rhi__d3d12_barrier(d3d12_device *d, ID3D12Resource *resource, UINT subresource, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to);
void fx_rhi__d3d12_uav_barrier(d3d12_device *d, ID3D12Resource *resource);
void fx_rhi__d3d12_abandon(d3d12_device *d);
fx_rhi_result fx_rhi__d3d12_staging(d3d12_device *d, uint64_t size, uint64_t alignment, d3d12_staging *out);
fx_rhi_result fx_rhi__d3d12_mapped_upload(d3d12_device *d, uint64_t size, ID3D12Resource **out, uint8_t **mapped);
fx_rhi_result fx_rhi__d3d12_committed_buffer(d3d12_device *d, D3D12_HEAP_TYPE heap, uint64_t size, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                                             ID3D12Resource **out);
fx_rhi_result fx_rhi__d3d12_land(d3d12_device *d, uint64_t size);

/* Across the other files. */
void fx_rhi__d3d12_end_target(d3d12_device *d);
void fx_rhi__d3d12_hand_back(d3d12_device *d);
void fx_rhi__d3d12_write_rtv(d3d12_device *d, const d3d12_texture *t, uint32_t mip, uint32_t layer, D3D12_CPU_DESCRIPTOR_HANDLE at);
void fx_rhi__d3d12_write_dsv(d3d12_device *d, const d3d12_texture *t, uint32_t mip, uint32_t layer, D3D12_CPU_DESCRIPTOR_HANDLE at);
void fx_rhi__d3d12_use(d3d12_device *d, d3d12_buffer *b);
void fx_rhi__d3d12_move_buffer(d3d12_device *d, d3d12_buffer *b, D3D12_RESOURCE_STATES to);
D3D12_RESOURCE_STATES fx_rhi__d3d12_wanted(const d3d12_device *d, const d3d12_buffer *b);
fx_rhi_result fx_rhi__d3d12_mip_pipeline(d3d12_device *d, fx_rhi_format format, bool layered, ID3D12PipelineState **out);
UINT fx_rhi__d3d12_format_bits(ID3D12Device *device, DXGI_FORMAT format);
void fx_rhi__d3d12_open_library(d3d12_device *d, const fx_rhi_shader_cache *cache);
void fx_rhi__d3d12_save_library(d3d12_device *d);
void fx_rhi__d3d12_frame_shown(d3d12_device *d);

/* Rays (fluxion_rhi_d3d12_rays.c). */
void fx_rhi__d3d12_open_rays(d3d12_device *d);
void fx_rhi__d3d12_close_rays(d3d12_device *d);
fx_rhi_result fx_rhi__d3d12_build_ray_mesh(d3d12_device *d, d3d12_ray_mesh *m, d3d12_buffer *vertices, d3d12_buffer *indices, const fx_rhi_command *c);
fx_rhi_result fx_rhi__d3d12_compact_ray_mesh(d3d12_device *d, d3d12_ray_mesh *m);
fx_rhi_result fx_rhi__d3d12_build_ray_scene(d3d12_device *d, d3d12_ray_scene *s, d3d12_buffer *instances, const fx_rhi_command *c);
void fx_rhi__d3d12_before_tracing(d3d12_device *d);
fx_rhi_result fx_rhi__d3d12_ask_sizes(d3d12_device *d);

#define D3D12_SAMPLED (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
/* What a tracked buffer is read as between its writes: all a
 * queue's lists can read it as at once. */
#define D3D12_READS_GRAPHICS                                                                                                                   \
    (D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER | D3D12_SAMPLED |                                     \
     D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_COPY_SOURCE)
#define D3D12_READS_COMPUTE                                                                                                                    \
    (D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | \
     D3D12_RESOURCE_STATE_COPY_SOURCE)

/* The vtable's. */
fx_rhi_result fx_rhi__d3d12_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native);
void fx_rhi__d3d12_destroy_buffer(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size);
fx_rhi_result fx_rhi__d3d12_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size);
fx_rhi_result fx_rhi__d3d12_read_later(void *impl, void *native, size_t offset, size_t size, void **out);
bool fx_rhi__d3d12_take_later(void *impl, void *pending, void *out, size_t size);
void fx_rhi__d3d12_drop_later(void *impl, void *pending);
fx_rhi_result fx_rhi__d3d12_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__d3d12_allocate_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__d3d12_settle_texture(void *impl, void *native, const fx_rhi_texture_desc *desc);
void fx_rhi__d3d12_destroy_texture(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native);
/* A texture over an image the device did not make alone, which waits in rest between submits. */
fx_rhi_result fx_rhi__d3d12_adopt(d3d12_device *d, ID3D12Resource *resource, const fx_rhi_texture_desc *shape, D3D12_RESOURCE_STATES rest, void **native);
fx_rhi_result fx_rhi__d3d12_create_shared_texture(void *impl, const fx_rhi_texture_desc *desc, void **native, uintptr_t *handle);
fx_rhi_result fx_rhi__d3d12_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__d3d12_create_shared_fence(void *impl, void **native, uintptr_t *handle);
fx_rhi_result fx_rhi__d3d12_open_shared_fence(void *impl, uintptr_t handle, void **native);
void fx_rhi__d3d12_destroy_shared_fence(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_signal_shared_fence(void *impl, void *native, uint64_t value);
uint64_t fx_rhi__d3d12_shared_fence_value(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch);
fx_rhi_result fx_rhi__d3d12_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);
fx_rhi_result fx_rhi__d3d12_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native);
void fx_rhi__d3d12_destroy_sampler(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_create_bindless(void *impl, const fx_rhi_bindless_desc *desc, void **native);
void fx_rhi__d3d12_destroy_bindless(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_bindless_texture(void *impl, void *table, uint32_t index, void *texture);
fx_rhi_result fx_rhi__d3d12_bindless_sampler(void *impl, void *table, uint32_t index, void *sampler);
fx_rhi_result fx_rhi__d3d12_create_ray_mesh(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native);
void fx_rhi__d3d12_destroy_ray_mesh(void *impl, void *native);
void fx_rhi__d3d12_ray_mesh_info(void *impl, void *native, fx_rhi_ray_info *out);
fx_rhi_result fx_rhi__d3d12_create_ray_scene(void *impl, const fx_rhi_ray_scene_desc *desc, void **native);
void fx_rhi__d3d12_destroy_ray_scene(void *impl, void *native);
void fx_rhi__d3d12_ray_scene_info(void *impl, void *native, fx_rhi_ray_info *out);
fx_rhi_result fx_rhi__d3d12_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
void fx_rhi__d3d12_destroy_shader(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
fx_rhi_result fx_rhi__d3d12_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
void fx_rhi__d3d12_destroy_pipeline(void *impl, void *native);

enum { D3D12_NAME = 128 }; /* the most letters of one that is told */
void fx_rhi__d3d12_watch(d3d12_device *d);
void fx_rhi__d3d12_name(d3d12_device *d, void *object, const char *label);
void fx_rhi__d3d12_say(d3d12_device *d, const char *label);
void fx_rhi__d3d12_open_marks(d3d12_device *d, bool own_memory);
void fx_rhi__d3d12_close_marks(d3d12_device *d);
void fx_rhi__d3d12_mark_submit(d3d12_device *d, fx_rhi_command_kind first);
void fx_rhi__d3d12_mark_name(d3d12_device *d, const char *name, uint32_t size);
void fx_rhi__d3d12_mark_pass(d3d12_device *d);
void fx_rhi__d3d12_mark_again(d3d12_device *d);
void fx_rhi__d3d12_mark_end(d3d12_device *d);
uint64_t fx_rhi__d3d12_progress(const d3d12_device *d);
void fx_rhi__d3d12_tell_parts(const d3d12_device *d, fx_rhi_log *out);
const char *fx_rhi__d3d12_fault(void *impl);
void fx_rhi__d3d12_tell_still(d3d12_device *d, uint32_t still_ms);
void fx_rhi__d3d12_give_up(d3d12_device *d, uint32_t still_ms);
fx_rhi_result fx_rhi__d3d12_refused(d3d12_device *d, HRESULT why, bool running);
bool fx_rhi__d3d12_memory(void *impl, fx_rhi_memory *out);
fx_rhi_result fx_rhi__d3d12_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native);
void fx_rhi__d3d12_destroy_surface(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_resize_surface(void *impl, void *native, uint32_t width, uint32_t height);
void fx_rhi__d3d12_surface_size(void *impl, void *native, uint32_t size[2]);
fx_rhi_result fx_rhi__d3d12_present(void *impl, void *native, fx_rhi_present_mode mode);
uint32_t fx_rhi__d3d12_color_spaces(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_set_color_space(void *impl, void *native, fx_rhi_color_space space);
fx_rhi_format fx_rhi__d3d12_surface_format(void *impl, void *native);
fx_rhi_result fx_rhi__d3d12_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);
fx_rhi_result fx_rhi__d3d12_submit_to(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                                      fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done);
bool fx_rhi__d3d12_fence_reached(void *impl, fx_rhi_queue queue, uint64_t value);
fx_rhi_result fx_rhi__d3d12_wait_fence(void *impl, fx_rhi_queue queue, uint64_t value);

#endif
