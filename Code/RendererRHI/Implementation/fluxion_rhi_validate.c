/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Everything about a list that is wrong on every backend, found before any
 * backend sees it, and what this device lacks for it. */
#include "fluxion_rhi_internal.h"

#define REFUSE_AT(message) return fx_rhi__refuse(device, FX_RHI_INVALID_ARGUMENT, at, message)
#define LACKS_AT(message) return fx_rhi__refuse(device, FX_RHI_UNSUPPORTED, at, message)

/* What the attachments of one pass have in common, gathered as they are
 * looked at. Zero is "not known yet", and stays that for a surface, whose
 * size the platform owns and may have changed a moment ago. */
typedef struct shape { uint32_t width, height, samples; } shape;

static fx_rhi_result join(fx_rhi_device *device, size_t at, shape *s, uint32_t width, uint32_t height, uint32_t samples) {
    if (s->samples && s->samples != samples) REFUSE_AT("begin_pass: attachments with different sample counts");
    s->samples = samples;
    if (!width || !height) return FX_RHI_OK;
    if (s->width && (s->width != width || s->height != height)) REFUSE_AT("begin_pass: attachments of different sizes");
    s->width = width;
    s->height = height;
    return FX_RHI_OK;
}

/* A texture attachment's level and layer are inside it, and its size and
 * sample count are the rest of the pass's. */
static fx_rhi_result subresource(fx_rhi_device *device, size_t at, const fx_rhi_texture_entry *t, uint32_t mip, uint32_t layer, shape *s) {
    if (mip >= t->mip_levels) REFUSE_AT("begin_pass: an attachment names a mip level the texture does not have");
    if (layer >= fx_rhi_texture_slices(t, mip)) REFUSE_AT("begin_pass: an attachment names a layer, face or slice the texture does not have");
    return join(device, at, s, fx_rhi_mip_extent(t->width, mip), fx_rhi_mip_extent(t->height, mip), t->samples);
}

/* ---- Access ------------------------------------------------------------- */

/* A storage resource's access as the list so far leaves it. */
static FX_ALWAYS_INLINE uint8_t access_now(const fx_rhi_device *device, uint8_t access, uint8_t pending, uint32_t listed) {
    return listed == device->list_number ? pending : access;
}

/* The access a barrier leaves; the entry is remembered so it keeps it once
 * the backend has taken the list. */
static bool move_access(fx_rhi_device *device, uint8_t *access, uint8_t *pending, uint32_t *listed, uint8_t to) {
    if (*listed != device->list_number) {
        if (device->moved_count == device->moved_capacity) {
            uint32_t capacity = device->moved_capacity ? device->moved_capacity * 2 : 32;
            void **moved = realloc(device->moved, capacity * sizeof *moved);
            if (!moved) return false;
            device->moved = moved;
            device->moved_capacity = capacity;
        }
        device->moved[device->moved_count++] = access;
        *listed = device->list_number;
    }
    *pending = to;
    return true;
}

void fx_rhi__settle(fx_rhi_device *device) {
    /* access and pending, or built and pending, sit side by side in every kind of entry. */
    for (uint32_t i = 0; i < device->moved_count; i++) {
        uint8_t *access = device->moved[i];
        access[0] = access[1];
    }
    device->moved_count = 0;
}

void fx_rhi_stopped_at(fx_rhi_device *device, size_t at) {
    for (size_t i = 0; i < at; i++) {
        const fx_rhi_command *c = &device->list.commands[i];
        switch (c->kind) {
        case FX_RHI_CMD_BARRIER: {
            fx_rhi_buffer_entry *b = c->slot == FX_RHI_BARRIER_BUFFER ? fx_rhi__pool_get(&device->buffers, c->handle) : NULL;
            fx_rhi_texture_entry *t = c->slot == FX_RHI_BARRIER_TEXTURE ? fx_rhi__pool_get(&device->textures, c->handle) : NULL;
            if (b) b->access = (uint8_t)c->u.barrier.after;
            if (t && !t->outside) t->access = (uint8_t)c->u.barrier.after;
            break;
        }
        case FX_RHI_CMD_BUILD_RAY_MESH: fx_rhi_ray_mesh_of(device, c->handle)->built = true; break;
        case FX_RHI_CMD_BUILD_RAY_SCENE: fx_rhi_ray_scene_of(device, c->handle)->built = true; break;
        default: break;
        }
    }
}

static uint8_t buffer_access(const fx_rhi_device *device, const fx_rhi_buffer_entry *b) { return access_now(device, b->access, b->pending, b->listed); }
static uint8_t texture_access(const fx_rhi_device *device, const fx_rhi_texture_entry *t) { return access_now(device, t->access, t->pending, t->listed); }

/* The storage resources one side (dispatches, or the open pass's draws) has
 * bound: those to write, which must be in STORAGE when used, and those to
 * read, in READ. A read slot is a vertex slot (0..31), the index buffer (32)
 * or a texture slot (33..48); a uniform buffer is never a storage one. */
enum { READ_INDEX = FX_RHI_MAX_VERTEX_BUFFERS, READ_TEXTURE = READ_INDEX + 1 };
typedef struct bound {
    uint64_t writes[FX_RHI_MAX_STORAGE_BUFFERS + FX_RHI_MAX_STORAGE_TEXTURES];
    uint64_t reads[READ_TEXTURE + FX_RHI_MAX_TEXTURE_SLOTS];
    uint32_t write_bits;
    uint64_t read_bits;
} bound;

/* A storage resource bound to be read by what follows, or a slot that no
 * longer holds one. */
static FX_ALWAYS_INLINE void bind_read(bound *b, uint32_t slot, uint64_t handle) {
    b->reads[slot] = handle;
    b->read_bits |= 1ull << slot;
}
static FX_ALWAYS_INLINE void unbind_read(bound *b, uint32_t slot) { b->read_bits &= ~(1ull << slot); }

/* A barrier lets go of the dispatch slots that hold its resource for what it
 * is no longer open to: storage slots when it moves to READ, texture slots
 * when it moves to STORAGE. The backends let go of the same. */
static void let_go(bound *b, uint64_t handle, uint32_t after, bool texture) {
    if (after == FX_RHI_ACCESS_READ) {
        uint32_t first = texture ? FX_RHI_MAX_STORAGE_BUFFERS : 0, end = texture ? FX_RHI_MAX_STORAGE_BUFFERS + FX_RHI_MAX_STORAGE_TEXTURES : FX_RHI_MAX_STORAGE_BUFFERS;
        for (uint32_t slot = first; slot < end; slot++)
            if ((b->write_bits >> slot & 1) && b->writes[slot] == handle) b->write_bits &= ~(1u << slot);
    } else if (texture) {
        for (uint32_t slot = READ_TEXTURE; slot < READ_TEXTURE + FX_RHI_MAX_TEXTURE_SLOTS; slot++)
            if ((b->read_bits >> slot & 1) && b->reads[slot] == handle) b->read_bits &= ~(1ull << slot);
    }
}

/* Every storage resource bound for a draw or dispatch is in the access it is
 * used with. */
static fx_rhi_result check_bound(fx_rhi_device *device, size_t at, const bound *b) {
    for (uint32_t bits = b->write_bits; bits; bits &= bits - 1) {
        uint32_t slot = (uint32_t)__builtin_ctz(bits);
        if (slot < FX_RHI_MAX_STORAGE_BUFFERS) {
            const fx_rhi_buffer_entry *e = fx_rhi__pool_get(&device->buffers, b->writes[slot]);
            if (e && buffer_access(device, e) != FX_RHI_ACCESS_STORAGE) REFUSE_AT("a storage buffer bound for it is in READ since a barrier - it must be STORAGE");
        } else {
            const fx_rhi_texture_entry *e = fx_rhi__pool_get(&device->textures, b->writes[slot]);
            if (e && texture_access(device, e) != FX_RHI_ACCESS_STORAGE) REFUSE_AT("a storage texture bound for it is in READ since a barrier - it must be STORAGE");
        }
    }
    for (uint64_t bits = b->read_bits; bits; bits &= bits - 1) {
        uint32_t slot = (uint32_t)__builtin_ctzll(bits);
        if (slot >= READ_TEXTURE) {
            const fx_rhi_texture_entry *e = fx_rhi__pool_get(&device->textures, b->reads[slot]);
            if (e && texture_access(device, e) != FX_RHI_ACCESS_READ) REFUSE_AT("a texture bound for it is in STORAGE - put a barrier to READ before");
        } else {
            const fx_rhi_buffer_entry *e = fx_rhi__pool_get(&device->buffers, b->reads[slot]);
            if (e && buffer_access(device, e) != FX_RHI_ACCESS_READ) REFUSE_AT("a buffer bound for it is in STORAGE - put a barrier to READ before");
        }
    }
    return FX_RHI_OK;
}

/* The formats the upscaler reads colour in and writes its output in. */
static bool upscaled_light(fx_rhi_format format) {
    return format == FX_RHI_RGBA16_FLOAT || format == FX_RHI_RGBA32_FLOAT || format == FX_RHI_RG11B10_FLOAT || format == FX_RHI_RGBA8_UNORM ||
           format == FX_RHI_RGB10A2_UNORM;
}

/* An upscale: its textures alive, two-dimensional, single-sampled and made for
 * what it does with them, colour, depth and motion in READ and as large as
 * the drawn frame, the output in STORAGE and no smaller. */
static fx_rhi_result check_upscale(fx_rhi_device *device, size_t at, const fx_rhi_upscale_desc *u, fx_rhi_queue queue, bool in_pass) {
    if (!(device->caps.features & FX_RHI_FEATURE_UPSCALE)) LACKS_AT("upscale: this device has no upscaler (FX_RHI_FEATURE_UPSCALE)");
    if (queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("upscale on the compute queue - it goes on the graphics queue's list");
    if (in_pass) REFUSE_AT("upscale inside a pass");
    if (!u) REFUSE_AT("upscale: the list lost its description");
    if (!u->render_width || !u->render_height) REFUSE_AT("upscale: a drawn frame of no size");
    const fx_rhi_texture_entry *inputs[3] = {fx_rhi__pool_get(&device->textures, u->color.bits), fx_rhi__pool_get(&device->textures, u->depth.bits),
                                             fx_rhi__pool_get(&device->textures, u->motion.bits)};
    const fx_rhi_texture_entry *output = fx_rhi__pool_get(&device->textures, u->output.bits);
    if (!inputs[0] || !inputs[1] || !inputs[2] || !output) REFUSE_AT("upscale: colour, depth, motion and output are live textures");
    for (uint32_t i = 0; i < 3; i++) {
        const fx_rhi_texture_entry *t = inputs[i];
        if (t->dimension != FX_RHI_D2 || t->samples != 1) REFUSE_AT("upscale: its textures are two-dimensional and single-sampled");
        if (!(t->usage & FX_RHI_USAGE_SAMPLED)) REFUSE_AT("upscale: colour, depth and motion are made with FX_RHI_USAGE_SAMPLED");
        if (t->width < u->render_width || t->height < u->render_height) REFUSE_AT("upscale: colour, depth and motion are as large as the drawn frame");
        if (texture_access(device, t) != FX_RHI_ACCESS_READ) REFUSE_AT("upscale: colour, depth and motion are in STORAGE - put a barrier to READ before");
    }
    if (!upscaled_light(inputs[0]->format) || !upscaled_light(output->format))
        REFUSE_AT("upscale: colour and output are RGBA16_FLOAT, RGBA32_FLOAT, RG11B10_FLOAT, RGBA8_UNORM or RGB10A2_UNORM");
    if (inputs[1]->format != FX_RHI_DEPTH32_FLOAT && inputs[1]->format != FX_RHI_R32_FLOAT) REFUSE_AT("upscale: depth is DEPTH32_FLOAT or R32_FLOAT");
    fx_rhi_format motion = inputs[2]->format;
    if (motion != FX_RHI_RG16_FLOAT && motion != FX_RHI_RG32_FLOAT && motion != FX_RHI_RGBA16_FLOAT && motion != FX_RHI_RGBA32_FLOAT)
        REFUSE_AT("upscale: motion is RG16_FLOAT, RG32_FLOAT, RGBA16_FLOAT or RGBA32_FLOAT");
    if (output->dimension != FX_RHI_D2 || output->samples != 1) REFUSE_AT("upscale: its textures are two-dimensional and single-sampled");
    if (!(output->usage & FX_RHI_USAGE_STORAGE)) REFUSE_AT("upscale: the output is made with FX_RHI_USAGE_STORAGE");
    if (output->width < u->render_width || output->height < u->render_height) REFUSE_AT("upscale: the output is smaller than the drawn frame");
    if (texture_access(device, output) != FX_RHI_ACCESS_STORAGE) REFUSE_AT("upscale: the output is in READ - put a barrier to STORAGE before");
    if (u->output.bits == u->color.bits || u->output.bits == u->depth.bits || u->output.bits == u->motion.bits) REFUSE_AT("upscale: the output is a texture of its own");
    return FX_RHI_OK;
}

/* An indirect command's buffers: made for it, holding every command it reads, in READ. */
static fx_rhi_result check_indirect(fx_rhi_device *device, size_t at, const fx_rhi_command *c, uint32_t size) {
    const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
    if (!b) REFUSE_AT("indirect: the argument buffer is not alive");
    if (!(b->usage & FX_RHI_BUFFER_INDIRECT)) REFUSE_AT("indirect: the argument buffer was not made with FX_RHI_BUFFER_INDIRECT");
    if (buffer_access(device, b) != FX_RHI_ACCESS_READ) REFUSE_AT("indirect: the argument buffer is in STORAGE - put a barrier to READ before");
    uint32_t count = c->u.indirect.draw_count, stride = count > 1 ? c->u.indirect.stride : size;
    if (!count) REFUSE_AT("indirect: a draw_count of zero draws nothing");
    if (c->u.indirect.offset % 4 || stride % 4) REFUSE_AT("indirect: the offset and stride are multiples of four");
    if (stride < size) REFUSE_AT("indirect: a stride shorter than the arguments");
    if ((uint64_t)c->u.indirect.offset + (uint64_t)stride * (count - 1) + size > b->size) REFUSE_AT("indirect: the commands reach past the end of the buffer");
    if (!c->u.indirect.count_buffer) return FX_RHI_OK;
    if (!(device->caps.features & FX_RHI_FEATURE_INDIRECT_COUNT))
        return fx_rhi__refuse(device, FX_RHI_UNSUPPORTED, at, "indirect: this device cannot read how many draws from a buffer");
    const fx_rhi_buffer_entry *n = fx_rhi__pool_get(&device->buffers, c->u.indirect.count_buffer);
    if (!n) REFUSE_AT("indirect: the count buffer is not alive");
    if (!(n->usage & FX_RHI_BUFFER_INDIRECT)) REFUSE_AT("indirect: the count buffer was not made with FX_RHI_BUFFER_INDIRECT");
    if (buffer_access(device, n) != FX_RHI_ACCESS_READ) REFUSE_AT("indirect: the count buffer is in STORAGE - put a barrier to READ before");
    if (c->u.indirect.count_offset % 4 || (uint64_t)c->u.indirect.count_offset + 4 > n->size) REFUSE_AT("indirect: the count is four bytes inside its buffer, at a multiple of four");
    return FX_RHI_OK;
}

/* What a build reads from a buffer: size bytes from offset, a multiple of alignment, of one made for it and in READ. */
static fx_rhi_result check_build_input(fx_rhi_device *device, size_t at, uint64_t handle, uint32_t offset, uint32_t alignment, uint64_t size) {
    const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, handle);
    if (!b) REFUSE_AT("ray build: a buffer it reads is not alive");
    if (!(b->usage & FX_RHI_BUFFER_RAYS)) REFUSE_AT("ray build: a buffer it reads was not made with FX_RHI_BUFFER_RAYS");
    if (buffer_access(device, b) != FX_RHI_ACCESS_READ) REFUSE_AT("ray build: a buffer it reads is in STORAGE - put a barrier to READ before");
    if (offset % alignment) REFUSE_AT("ray build: an offset is not a multiple of four for vertices, an index for indices, sixteen for instances");
    if (offset + size > b->size) REFUSE_AT("ray build: it reads past the end of a buffer");
    return FX_RHI_OK;
}

/* A build of a ray mesh or scene, or a compaction: its structure alive and
 * its buffers holding all it reads. */
static fx_rhi_result check_ray_build(fx_rhi_device *device, size_t at, const fx_rhi_command *c, fx_rhi_queue queue, bool in_pass) {
    enum { WORD = 4, RECORD_ALIGNMENT = 16, POSITION = 3 * sizeof(float) };
    if (!(device->caps.features & FX_RHI_FEATURE_RAY_STRUCTURES)) LACKS_AT("ray build: this device has no ray structures (FX_RHI_FEATURE_RAY_STRUCTURES)");
    if (queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("ray build on the compute queue - it goes on the graphics queue's list");
    if (in_pass) REFUSE_AT("ray build inside a pass");
    if (c->kind == FX_RHI_CMD_BUILD_RAY_SCENE) {
        fx_rhi_ray_scene_entry *s = fx_rhi__pool_get(&device->ray_scenes, c->handle);
        if (!s) REFUSE_AT("build_ray_scene: the scene is not alive");
        uint32_t count = c->u.ray_instances.count;
        if (count > s->capacity) REFUSE_AT("build_ray_scene: more instances than the scene's capacity");
        fx_rhi_result r = FX_RHI_OK; /* of no instances, no buffer is read */
        if (count) r = check_build_input(device, at, c->sampler, c->u.ray_instances.offset, RECORD_ALIGNMENT, (uint64_t)count * sizeof(fx_rhi_ray_instance));
        if (r) return r;
        if (!move_access(device, &s->built, &s->pending, &s->listed, true)) return fx_rhi__refuse(device, FX_RHI_OUT_OF_MEMORY, at, "build_ray_scene: out of memory");
        return FX_RHI_OK;
    }
    fx_rhi_ray_mesh_entry *m = fx_rhi__pool_get(&device->ray_meshes, c->handle);
    if (!m) REFUSE_AT("ray build: the ray mesh is not alive");
    bool built = access_now(device, m->built, m->pending, m->listed);
    if (c->kind == FX_RHI_CMD_COMPACT_RAY_MESH) {
        if (!(m->flags & FX_RHI_RAY_COMPACTABLE)) REFUSE_AT("compact_ray_mesh: the mesh was not made with FX_RHI_RAY_COMPACTABLE");
        fx_rhi_ray_info info;
        device->vt->ray_mesh_info(device->impl, m->native, &info);
        if (m->listed == device->list_number || !info.compacted_bytes)
            REFUSE_AT("compact_ray_mesh: the GPU has not said yet what the mesh needs - ask fx_rhi_ray_mesh_info_of for compacted_bytes first");
        return FX_RHI_OK;
    }
    if (c->slot > FX_RHI_RAY_REFIT) REFUSE_AT("build_ray_mesh: built or refitted, and nothing else");
    if (c->slot == FX_RHI_RAY_REFIT) {
        if (!(m->flags & FX_RHI_RAY_REFITTABLE)) REFUSE_AT("build_ray_mesh: a refit of a mesh not made with FX_RHI_RAY_REFITTABLE");
        if (!built) REFUSE_AT("build_ray_mesh: a refit of a mesh never built");
    }
    uint32_t index_size = m->index_format == FX_RHI_INDEX_U16 ? sizeof(uint16_t) : sizeof(uint32_t);
    fx_rhi_result r = check_build_input(device, at, c->sampler, c->u.ray_mesh.vertex_offset, WORD, (uint64_t)(m->vertex_count - 1) * m->vertex_stride + POSITION);
    if (!r) r = check_build_input(device, at, c->u.ray_mesh.index_buffer, c->u.ray_mesh.index_offset, index_size, (uint64_t)m->index_end * index_size);
    if (r || c->slot == FX_RHI_RAY_REFIT) return r;
    if (!move_access(device, &m->built, &m->pending, &m->listed, true)) return fx_rhi__refuse(device, FX_RHI_OUT_OF_MEMORY, at, "build_ray_mesh: out of memory");
    return FX_RHI_OK;
}

/* What an indirect draw of vertices needs beyond a direct one: the feature,
 * and its arguments' buffers. Out of line, so a plain draw does not carry it. */
static FX_NOINLINE fx_rhi_result indirect_draw(fx_rhi_device *device, size_t at, fx_rhi_command *c) {
    if (!(device->caps.features & FX_RHI_FEATURE_INDIRECT)) LACKS_AT("draw_indirect: this device has no indirect draws");
    bool indexed = c->kind == FX_RHI_CMD_DRAW_INDEXED_INDIRECT;
    return check_indirect(device, at, c, indexed ? sizeof(fx_rhi_draw_indexed_arguments) : sizeof(fx_rhi_draw_arguments));
}

/* Why a draw cannot use the pass's pipeline, once a draw has found it cannot. */
static FX_NOINLINE fx_rhi_result pipeline_fault(fx_rhi_device *device, size_t at, const fx_rhi_pipeline_entry *pipeline, bool meshlets) {
    if (!meshlets) {
        if (!pipeline) REFUSE_AT("draw with no pipeline set in this pass");
        if (pipeline->stages & FX_RHI_STAGE_MESH) REFUSE_AT("draw: the pipeline draws meshlets - draw_mesh draws with it");
        REFUSE_AT("draw: the pipeline's samples are not the pass's");
    }
    if (!pipeline) REFUSE_AT("draw_mesh with no pipeline set in this pass");
    if (!(pipeline->stages & FX_RHI_STAGE_MESH)) REFUSE_AT("draw_mesh: the pipeline has no mesh stage");
    REFUSE_AT("draw_mesh: the pipeline's samples are not the pass's");
}

static fx_rhi_result color_attachment(fx_rhi_device *device, size_t at, const fx_rhi_color_attachment *c, bool only, shape *s) {
    fx_rhi_result r;
    if (!c->texture.bits == !c->surface.bits) REFUSE_AT("begin_pass: a colour attachment names a texture or a surface, and one of them");
    if (c->surface.bits) {
        if (!only) REFUSE_AT("begin_pass: a multi-attachment pass cannot target the surface");
        if (!fx_rhi__pool_get(&device->surfaces, c->surface.bits)) REFUSE_AT("begin_pass: the surface is not alive");
        if (c->mip_level || c->layer) REFUSE_AT("begin_pass: a surface has one level and one layer");
        if ((r = join(device, at, s, 0, 0, 1))) return r;
        if (c->resolve_texture.bits || c->resolve_surface.bits) REFUSE_AT("begin_pass: a surface is not multisampled, so there is nothing to resolve");
        return FX_RHI_OK;
    }
    const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->texture.bits);
    if (!t) REFUSE_AT("begin_pass: the colour texture is not alive");
    if (!(t->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the colour texture was not made with FX_RHI_USAGE_RENDER_TARGET");
    if (fx_rhi_format_describe(t->format)->depth) REFUSE_AT("begin_pass: a depth texture as a colour attachment");
    if (texture_access(device, t) != FX_RHI_ACCESS_READ) REFUSE_AT("begin_pass: the colour texture is in STORAGE - put a barrier to READ before");
    if ((r = subresource(device, at, t, c->mip_level, c->layer, s))) return r;

    if (!c->resolve_texture.bits && !c->resolve_surface.bits) return FX_RHI_OK;
    if (c->resolve_texture.bits && c->resolve_surface.bits) REFUSE_AT("begin_pass: resolve into a texture or a surface, not both");
    if (t->samples == 1) REFUSE_AT("begin_pass: resolve on an attachment that is not multisampled");
    if (c->resolve_surface.bits) {
        const fx_rhi_surface_entry *into = fx_rhi__pool_get(&device->surfaces, c->resolve_surface.bits);
        if (!into) REFUSE_AT("begin_pass: the surface to resolve into is not alive");
        uint32_t size[2];
        device->vt->surface_size(device->impl, into->native, size);
        if (size[0] != t->width || size[1] != t->height) REFUSE_AT("begin_pass: the surface to resolve into has another size");
        return FX_RHI_OK;
    }
    const fx_rhi_texture_entry *into = fx_rhi__pool_get(&device->textures, c->resolve_texture.bits);
    if (!into) REFUSE_AT("begin_pass: the texture to resolve into is not alive");
    if (into->samples != 1) REFUSE_AT("begin_pass: the texture to resolve into is itself multisampled");
    if (!(into->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the texture to resolve into was not made with FX_RHI_USAGE_RENDER_TARGET");
    if (into->format != t->format) REFUSE_AT("begin_pass: the texture to resolve into has another format");
    if (into->width != t->width || into->height != t->height) REFUSE_AT("begin_pass: the texture to resolve into has another size");
    return FX_RHI_OK;
}

/* A shading rate picture has a texel for every tile of what the pass draws
 * into; a surface, which leaves the shape empty, is asked for its size. */
static fx_rhi_result shading_rate(fx_rhi_device *device, size_t at, const fx_rhi_pass_desc *pass, const shape *s) {
    uint32_t tile = device->caps.limits.shading_rate_tile, size[2] = {s->width, s->height};
    if (!(device->caps.features & FX_RHI_FEATURE_SHADING_RATE)) LACKS_AT("begin_pass: this device takes no shading rate from a picture");
    const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, pass->shading_rate.bits);
    if (!t) REFUSE_AT("begin_pass: the shading rate picture is not alive");
    if (!(t->usage & FX_RHI_USAGE_SHADING_RATE)) REFUSE_AT("begin_pass: the shading rate picture was not made with FX_RHI_USAGE_SHADING_RATE");
    if (texture_access(device, t) != FX_RHI_ACCESS_READ) REFUSE_AT("begin_pass: the shading rate picture is in STORAGE - put a barrier to READ before");
    if (!size[0]) {
        const fx_rhi_surface_entry *into = fx_rhi__pool_get(&device->surfaces, pass->colors[0].surface.bits);
        device->vt->surface_size(device->impl, into->native, size);
    }
    if ((uint64_t)t->width * tile < size[0] || (uint64_t)t->height * tile < size[1])
        REFUSE_AT("begin_pass: the shading rate picture has fewer texels than the target has tiles of the device's shading_rate_tile");
    return FX_RHI_OK;
}

static fx_rhi_result begin_pass(fx_rhi_device *device, size_t at, const fx_rhi_pass_desc *pass, uint32_t *samples) {
    fx_rhi_result r;
    if (!pass->color_count && !pass->depth.texture.bits) REFUSE_AT("begin_pass: a pass with nothing to draw into");
    if (pass->color_count > FX_RHI_MAX_COLOR_ATTACHMENTS || pass->color_count > device->caps.limits.max_color_attachments)
        REFUSE_AT("begin_pass: more colour attachments than the device's max_color_attachments");
    shape s = {0, 0, 0};
    for (uint32_t i = 0; i < pass->color_count; i++)
        if ((r = color_attachment(device, at, &pass->colors[i], pass->color_count == 1, &s))) return r;
    if (pass->depth.texture.bits) {
        const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, pass->depth.texture.bits);
        if (!t) REFUSE_AT("begin_pass: the depth texture is not alive");
        if (!(t->usage & FX_RHI_USAGE_RENDER_TARGET)) REFUSE_AT("begin_pass: the depth texture was not made with FX_RHI_USAGE_RENDER_TARGET");
        if (!fx_rhi_format_describe(t->format)->depth) REFUSE_AT("begin_pass: the depth attachment is not a depth format");
        if ((r = subresource(device, at, t, pass->depth.mip_level, pass->depth.layer, &s))) return r;
    }
    if (pass->shading_rate.bits && (r = shading_rate(device, at, pass, &s))) return r;
    *samples = s.samples;
    return FX_RHI_OK;
}

static FX_ALWAYS_INLINE bool has_compute(const fx_rhi_device *device) { return device->caps.features & FX_RHI_FEATURE_COMPUTE; }

/* What a list's checks carry from one command to the next that a draw of
 * vertices does not look at while all is well: the storage resources each side
 * has bound, the compute pipeline and the queue. Kept in memory and checked out
 * of line, so that the drawing checks keep theirs in registers. */
typedef struct beyond {
    bound drawing, dispatches; /* their slots are read only where their bits say */
    const fx_rhi_pipeline_entry *dispatching;
    fx_rhi_queue queue;
} beyond;

/* A draw of vertices goes ahead when every bit it needs is in what the pass
 * has: a bit per vertex buffer slot, one for the index buffer. Two bits no pass
 * ever has hold every draw up until one looks at why: a pipeline that cannot
 * draw vertices with this pass (none, one of meshlets, or of other samples),
 * and storage bound since a draw last checked it - within a pass no barrier
 * changes a resource's access, so once is enough. One more says whether a slot
 * let go of may have held storage. */
#define VERTEX_SLOTS 0xffffffffull
#define INDEX_BOUND (1ull << 32)
#define PASS_HAS_STORAGE (1ull << 33)
#define PIPELINE_UNFIT (1ull << 34)
#define STORAGE_UNCHECKED (1ull << 35)

/* A pipeline that is not one for vertex draws in this pass: a compute one
 * between passes is what dispatches use; in a pass, one that draws meshlets
 * or has other samples is set, and refused by the draws it does not fit. */
static FX_NOINLINE fx_rhi_result set_other_pipeline(fx_rhi_device *device, size_t at, const fx_rhi_pipeline_entry *pipeline, bool in_pass,
                                                    beyond *state) {
    if (pipeline->stages & FX_RHI_STAGE_COMPUTE) {
        if (in_pass) REFUSE_AT("set_pipeline: a compute pipeline inside a pass - dispatches go between passes");
        state->dispatching = pipeline;
        return FX_RHI_OK;
    }
    if (!in_pass) REFUSE_AT("set_pipeline outside a pass");
    return FX_RHI_OK;
}

/* Why a draw is held up: refused, or with nothing wrong but storage that had
 * not been looked at, which now has, so the draw goes ahead. */
static FX_NOINLINE fx_rhi_result draw_held(fx_rhi_device *device, size_t at, const beyond *state, const fx_rhi_pipeline_entry *pipeline,
                                           uint64_t has, uint64_t wanted) {
    if (wanted & PIPELINE_UNFIT) return pipeline_fault(device, at, pipeline, false);
    if ((has & wanted & VERTEX_SLOTS) != (wanted & VERTEX_SLOTS)) REFUSE_AT("draw: the pipeline reads a vertex buffer slot nothing is bound to");
    if ((wanted & INDEX_BOUND) && !(has & INDEX_BOUND)) REFUSE_AT("draw_indexed: no index buffer bound in this pass");
    return check_bound(device, at, &state->drawing);
}

/* A buffer bound at a read slot of the pass's draws: one for storage is
 * remembered for its access and holds the next draw up until it is checked;
 * any other takes the place of the storage the slot may have held. */
static FX_ALWAYS_INLINE void bind_for_draws(beyond *state, uint32_t slot, uint64_t handle, bool storage, uint64_t *has, uint64_t *needs) {
    if (FX_LIKELY(!((uint64_t)storage | (*has & PASS_HAS_STORAGE)))) return;
    if (storage) {
        bind_read(&state->drawing, slot, handle);
        *has |= PASS_HAS_STORAGE, *needs |= STORAGE_UNCHECKED;
    } else {
        unbind_read(&state->drawing, slot);
    }
}

/* Whether a draw of vertices may go ahead with what the pass has; a hold-up is
 * looked at out of line. */
static FX_ALWAYS_INLINE fx_rhi_result draw_ready(fx_rhi_device *device, size_t at, const beyond *state, const fx_rhi_pipeline_entry *pipeline,
                                                 uint64_t has, uint64_t *needs, bool indexed) {
    uint64_t wanted = *needs | (indexed ? INDEX_BOUND : 0);
    if (FX_LIKELY((has & wanted) == wanted)) return FX_RHI_OK;
    fx_rhi_result r = draw_held(device, at, state, pipeline, has, wanted);
    if (!r) *needs &= ~STORAGE_UNCHECKED;
    return r;
}

/* The commands beyond drawing: storage, bindless tables, meshlets, dispatches,
 * barriers and rays. */
static FX_NOINLINE fx_rhi_result beyond_drawing(fx_rhi_device *device, size_t at, fx_rhi_command *c, bool in_pass,
                                                const fx_rhi_pipeline_entry *pipeline, uint32_t pass_samples, beyond *state) {
    const fx_rhi_caps *caps = &device->caps;
    const bool compute = has_compute(device), beside = state->queue == FX_RHI_QUEUE_COMPUTE;
    /* Outside a pass, bindings are a dispatch's: there only with compute. */
    bound *side = in_pass ? &state->drawing : &state->dispatches;
    fx_rhi_result r;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_SET_STORAGE_BUFFER: {
        if (!compute) LACKS_AT("set_storage_buffer: this device has no compute, so no storage");
        if (in_pass && !(caps->features & FX_RHI_FEATURE_GRAPHICS_STORAGE)) LACKS_AT("set_storage_buffer: this device has storage in compute shaders alone");
        if (c->slot >= caps->limits.max_storage_buffers) REFUSE_AT("set_storage_buffer: past the device's max_storage_buffers");
        const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
        if (!b) REFUSE_AT("set_storage_buffer: the buffer is not alive");
        if (!(b->usage & FX_RHI_BUFFER_STORAGE)) REFUSE_AT("set_storage_buffer: the buffer was not made for storage");
        const uint32_t alignment = caps->limits.storage_offset_alignment ? caps->limits.storage_offset_alignment : 4;
        uint32_t offset = c->u.range.offset, size = c->u.range.size;
        if (offset % alignment) REFUSE_AT("set_storage_buffer: the offset is not a multiple of storage_offset_alignment");
        if (offset >= b->size || size > b->size - offset) REFUSE_AT("set_storage_buffer: past the end of the buffer");
        if (size % 4) REFUSE_AT("set_storage_buffer: a size that is not whole words");
        side->writes[c->slot] = c->handle;
        side->write_bits |= 1u << c->slot;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_STORAGE_TEXTURE: {
        if (!compute) LACKS_AT("set_storage_texture: this device has no compute, so no storage");
        if (beside) REFUSE_AT("set_storage_texture on the compute queue, which takes buffers alone");
        if (in_pass && !(caps->features & FX_RHI_FEATURE_GRAPHICS_STORAGE)) LACKS_AT("set_storage_texture: this device has storage in compute shaders alone");
        if (c->slot >= caps->limits.max_storage_textures) REFUSE_AT("set_storage_texture: past the device's max_storage_textures");
        const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
        if (!t) REFUSE_AT("set_storage_texture: the texture is not alive");
        if (!(t->usage & FX_RHI_USAGE_STORAGE)) REFUSE_AT("set_storage_texture: the texture was not made with FX_RHI_USAGE_STORAGE");
        if (c->u.level.mip >= t->mip_levels) REFUSE_AT("set_storage_texture: a mip level the texture does not have");
        side->writes[FX_RHI_MAX_STORAGE_BUFFERS + c->slot] = c->handle;
        side->write_bits |= 1u << (FX_RHI_MAX_STORAGE_BUFFERS + c->slot);
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_BINDLESS:
        if (beside) REFUSE_AT("set_bindless on the compute queue, which takes buffers alone");
        if (!(caps->features & FX_RHI_FEATURE_BINDLESS)) LACKS_AT("set_bindless: this device has no bindless tables");
        if (!fx_rhi__pool_get(&device->bindless, c->handle)) REFUSE_AT("set_bindless: the table is not alive");
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_MESH:
    case FX_RHI_CMD_DRAW_MESH_INDIRECT:
        if (!(caps->features & FX_RHI_FEATURE_MESH_SHADERS)) LACKS_AT("draw_mesh: this device has no mesh shaders");
        if (!in_pass) REFUSE_AT("draw_mesh outside a pass");
        if (!pipeline || pipeline->samples != pass_samples || !(pipeline->stages & FX_RHI_STAGE_MESH))
            return pipeline_fault(device, at, pipeline, true);
        if (c->kind == FX_RHI_CMD_DRAW_MESH) {
            if (!c->u.groups.x || !c->u.groups.y || !c->u.groups.z) REFUSE_AT("draw_mesh: no workgroups");
            if (c->u.groups.x > caps->limits.max_dispatch || c->u.groups.y > caps->limits.max_dispatch || c->u.groups.z > caps->limits.max_dispatch)
                REFUSE_AT("draw_mesh: more workgroups than the device's max_dispatch");
        } else {
            if (!(caps->features & FX_RHI_FEATURE_INDIRECT)) LACKS_AT("draw_mesh_indirect: this device has no indirect draws");
            if ((r = check_indirect(device, at, c, sizeof(fx_rhi_dispatch_arguments)))) return r;
        }
        return state->drawing.read_bits || state->drawing.write_bits ? check_bound(device, at, &state->drawing) : FX_RHI_OK;
    case FX_RHI_CMD_DISPATCH:
    case FX_RHI_CMD_DISPATCH_INDIRECT:
        if (!compute) LACKS_AT("dispatch: this device has no compute");
        if (in_pass) REFUSE_AT("dispatch inside a pass");
        if (!state->dispatching) REFUSE_AT("dispatch with no compute pipeline set");
        if (c->kind == FX_RHI_CMD_DISPATCH) {
            if (!c->u.groups.x || !c->u.groups.y || !c->u.groups.z) REFUSE_AT("dispatch: no workgroups");
            if (c->u.groups.x > caps->limits.max_dispatch || c->u.groups.y > caps->limits.max_dispatch || c->u.groups.z > caps->limits.max_dispatch)
                REFUSE_AT("dispatch: more workgroups than the device's max_dispatch");
        } else {
            c->u.indirect.draw_count = 1;
            c->u.indirect.count_buffer = 0;
            if ((r = check_indirect(device, at, c, sizeof(fx_rhi_dispatch_arguments)))) return r;
        }
        return check_bound(device, at, &state->dispatches);
    case FX_RHI_CMD_BARRIER: {
        if (!compute) LACKS_AT("barrier: this device has no compute, so nothing to put a barrier between");
        if (in_pass) REFUSE_AT("barrier inside a pass");
        uint32_t after = c->u.barrier.after;
        if (after > FX_RHI_ACCESS_STORAGE) REFUSE_AT("barrier: no such access");
        if (c->slot == FX_RHI_BARRIER_ALL) {
            if (after != FX_RHI_ACCESS_STORAGE) REFUSE_AT("barrier: a barrier on everything moves nothing to READ - name the resource");
            c->u.barrier.before = FX_RHI_ACCESS_STORAGE;
            return FX_RHI_OK;
        }
        bool moved;
        if (c->slot == FX_RHI_BARRIER_BUFFER) {
            fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("barrier: the buffer is not alive");
            if (!(b->usage & FX_RHI_BUFFER_STORAGE)) REFUSE_AT("barrier: the buffer was not made for storage, so nothing writes it");
            c->u.barrier.before = buffer_access(device, b);
            moved = move_access(device, &b->access, &b->pending, &b->listed, (uint8_t)after);
            let_go(&state->dispatches, c->handle, after, false);
        } else if (c->slot == FX_RHI_BARRIER_TEXTURE) {
            if (beside) REFUSE_AT("barrier: a texture on the compute queue, which takes buffers alone");
            fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
            if (!t) REFUSE_AT("barrier: the texture is not alive");
            if (!(t->usage & FX_RHI_USAGE_STORAGE)) REFUSE_AT("barrier: the texture was not made with FX_RHI_USAGE_STORAGE, so nothing writes it");
            c->u.barrier.before = texture_access(device, t);
            /* An outside texture is handed back in READ after every submit:
             * what a barrier opens it to holds for this list alone. */
            if (t->outside) t->listed = device->list_number, t->pending = (uint8_t)after, moved = true;
            else moved = move_access(device, &t->access, &t->pending, &t->listed, (uint8_t)after);
            let_go(&state->dispatches, c->handle, after, true);
        } else REFUSE_AT("barrier: on a buffer, a texture or everything");
        if (!moved) return fx_rhi__refuse(device, FX_RHI_OUT_OF_MEMORY, at, "barrier: out of memory");
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_BUILD_RAY_MESH:
    case FX_RHI_CMD_COMPACT_RAY_MESH:
    case FX_RHI_CMD_BUILD_RAY_SCENE: return check_ray_build(device, at, c, state->queue, in_pass);
    case FX_RHI_CMD_SET_RAY_SCENE: {
        if (!(caps->features & FX_RHI_FEATURE_RAY_QUERIES)) LACKS_AT("set_ray_scene: this device's shaders trace no rays (FX_RHI_FEATURE_RAY_QUERIES)");
        const fx_rhi_ray_scene_entry *s = fx_rhi__pool_get(&device->ray_scenes, c->handle);
        if (!s) REFUSE_AT("set_ray_scene: the scene is not alive");
        if (!access_now(device, s->built, s->pending, s->listed)) REFUSE_AT("set_ray_scene: the scene was never built");
        return FX_RHI_OK;
    }
    default: REFUSE_AT("no such command");
    }
}

fx_rhi_result fx_rhi__validate(fx_rhi_device *device, fx_rhi_queue queue) {
    bool in_pass = false;
    uint64_t has = 0, needs = PIPELINE_UNFIT; /* inside a pass: what it has bound, what a draw of vertices needs */
    const fx_rhi_pipeline_entry *pipeline = NULL; /* the pass's */
    uint32_t pass_samples = 1;
    beyond state;
    state.drawing.read_bits = state.dispatches.read_bits = 0;
    state.drawing.write_bits = state.dispatches.write_bits = 0;
    state.dispatching = NULL;
    state.queue = queue;
    fx_rhi_result r;
    device->list_number++;
    device->moved_count = 0;

    for (size_t at = 0; at < device->list.count; at++) {
        fx_rhi_command *c = &device->list.commands[at];
        switch ((fx_rhi_command_kind)c->kind) {
        case FX_RHI_CMD_BEGIN_PASS:
            if (state.queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("begin_pass on the compute queue, which does not draw");
            if (in_pass) REFUSE_AT("begin_pass inside a pass");
            if ((r = begin_pass(device, at, &device->passes[c->slot], &pass_samples))) return r;
            in_pass = true;
            has = 0, needs = PIPELINE_UNFIT;
            pipeline = NULL;
            state.drawing.read_bits = 0, state.drawing.write_bits = 0;
            break;
        case FX_RHI_CMD_END_PASS:
            if (!in_pass) REFUSE_AT("end_pass outside a pass");
            in_pass = false;
            break;
        case FX_RHI_CMD_SET_PIPELINE: {
            const fx_rhi_pipeline_entry *p = fx_rhi__pool_get(&device->pipelines, c->handle);
            if (!p) REFUSE_AT("set_pipeline: the pipeline is not alive");
            /* A draw of vertices needs the slots the pipeline reads, worked out here. */
            bool for_vertices = in_pass & !(p->stages & (FX_RHI_STAGE_COMPUTE | FX_RHI_STAGE_MESH)) & (p->samples == pass_samples);
            if (FX_LIKELY(for_vertices)) {
                pipeline = p;
                needs = ((1ull << p->buffer_slots) - 1) | (needs & STORAGE_UNCHECKED);
                break;
            }
            if ((r = set_other_pipeline(device, at, p, in_pass, &state))) return r;
            if (in_pass) pipeline = p, needs = PIPELINE_UNFIT | (needs & STORAGE_UNCHECKED);
            break;
        }
        case FX_RHI_CMD_SET_VIEWPORT:
        case FX_RHI_CMD_SET_SCISSOR:
            if (!in_pass) REFUSE_AT("viewport or scissor outside a pass");
            break;
        case FX_RHI_CMD_SET_VERTEX_BUFFER: {
            if (!in_pass) REFUSE_AT("set_vertex_buffer outside a pass");
            if (c->slot >= FX_RHI_MAX_VERTEX_BUFFERS) REFUSE_AT("set_vertex_buffer: slot too high");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_vertex_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_VERTEX_BUFFER) REFUSE_AT("set_vertex_buffer: not a vertex buffer");
            if (c->u.range.offset >= b->size) REFUSE_AT("set_vertex_buffer: offset past the end");
            has |= 1ull << c->slot;
            bind_for_draws(&state, c->slot, c->handle, b->usage & FX_RHI_BUFFER_STORAGE, &has, &needs);
            break;
        }
        case FX_RHI_CMD_SET_INDEX_BUFFER: {
            if (!in_pass) REFUSE_AT("set_index_buffer outside a pass");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_index_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_INDEX_BUFFER) REFUSE_AT("set_index_buffer: not an index buffer");
            if (c->slot > FX_RHI_INDEX_U32) REFUSE_AT("set_index_buffer: no such index format");
            has |= INDEX_BOUND;
            bind_for_draws(&state, READ_INDEX, c->handle, b->usage & FX_RHI_BUFFER_STORAGE, &has, &needs);
            break;
        }
        case FX_RHI_CMD_SET_UNIFORM_BUFFER: {
            if (!in_pass && !has_compute(device)) REFUSE_AT("set_uniform_buffer outside a pass");
            const fx_rhi_buffer_entry *b = fx_rhi__pool_get(&device->buffers, c->handle);
            if (!b) REFUSE_AT("set_uniform_buffer: the buffer is not alive");
            if (b->kind != FX_RHI_UNIFORM_BUFFER) REFUSE_AT("set_uniform_buffer: not a uniform buffer");
            uint32_t offset = c->u.range.offset, size = c->u.range.size;
            if (offset || size) {
                const uint32_t alignment = device->caps.limits.uniform_offset_alignment ? device->caps.limits.uniform_offset_alignment : 1;
                if (offset % alignment) REFUSE_AT("set_uniform_buffer: the offset is not a multiple of uniform_offset_alignment");
                if (offset >= b->size) REFUSE_AT("set_uniform_buffer: the offset is past the end of the buffer");
                if (size > b->size - offset) REFUSE_AT("set_uniform_buffer: past the end of the buffer");
                if ((size ? size : b->size - offset) > FX_RHI_MAX_UNIFORM_RANGE) REFUSE_AT("set_uniform_buffer: more than 65536 bytes");
            }
            break;
        }
        case FX_RHI_CMD_SET_TEXTURE: {
            /* Outside a pass, bindings are a dispatch's: there only with compute. */
            if (!in_pass) {
                if (!has_compute(device)) REFUSE_AT("set_texture outside a pass");
                if (state.queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("set_texture on the compute queue, which takes buffers alone");
            }
            if (c->slot >= FX_RHI_MAX_TEXTURE_SLOTS) REFUSE_AT("set_texture: past the last slot, 15");
            const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
            if (!t) REFUSE_AT("set_texture: the texture is not alive");
            if (!(t->usage & FX_RHI_USAGE_SAMPLED)) REFUSE_AT("set_texture: the texture was not made with FX_RHI_USAGE_SAMPLED");
            if (fx_rhi__never_sampled(t)) REFUSE_AT("set_texture: an outside texture handed back as a render target or for depth writes is never sampled");
            if (!fx_rhi__pool_get(&device->samplers, c->sampler)) REFUSE_AT("set_texture: the sampler is not alive");
            bound *side = in_pass ? &state.drawing : &state.dispatches;
            if (t->usage & FX_RHI_USAGE_STORAGE) {
                bind_read(side, READ_TEXTURE + c->slot, c->handle);
                if (in_pass) has |= PASS_HAS_STORAGE, needs |= STORAGE_UNCHECKED;
            } else if (!in_pass || (has & PASS_HAS_STORAGE)) {
                unbind_read(side, READ_TEXTURE + c->slot);
            }
            break;
        }
        case FX_RHI_CMD_DRAW:
        case FX_RHI_CMD_DRAW_INDEXED:
            if (!in_pass) REFUSE_AT("draw outside a pass");
            if ((r = draw_ready(device, at, &state, pipeline, has, &needs, c->kind == FX_RHI_CMD_DRAW_INDEXED))) return r;
            if (!c->u.draw.count || !c->u.draw.instances) REFUSE_AT("draw: nothing to draw");
            break;
        case FX_RHI_CMD_DRAW_INDIRECT:
        case FX_RHI_CMD_DRAW_INDEXED_INDIRECT:
            if (!in_pass) REFUSE_AT("draw outside a pass");
            if ((r = draw_ready(device, at, &state, pipeline, has, &needs, c->kind == FX_RHI_CMD_DRAW_INDEXED_INDIRECT))) return r;
            if ((r = indirect_draw(device, at, c))) return r;
            break;
        case FX_RHI_CMD_TIMESTAMP:
            if (state.queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("timestamp on the compute queue - mark the graphics queue's list");
            if (in_pass) REFUSE_AT("timestamp inside a pass");
            if (c->slot >= FX_RHI_MAX_TIMESTAMPS) REFUSE_AT("timestamp: past the last mark, 31");
            break;
        case FX_RHI_CMD_NAME:
            if (c->slot > FX_RHI_MAX_NAME) REFUSE_AT("name: longer than 40 bytes");
            break;
        case FX_RHI_CMD_UPSCALE:
            if ((r = check_upscale(device, at, fx_rhi_upscale_of(device, c->slot), state.queue, in_pass))) return r;
            break;
        case FX_RHI_CMD_GENERATE_MIPS: {
            if (state.queue == FX_RHI_QUEUE_COMPUTE) REFUSE_AT("generate_mips on the compute queue, which takes buffers alone");
            if (in_pass) REFUSE_AT("generate_mips inside a pass");
            const fx_rhi_texture_entry *t = fx_rhi__pool_get(&device->textures, c->handle);
            if (!t) REFUSE_AT("generate_mips: the texture is not alive");
            if (t->mip_levels < 2) REFUSE_AT("generate_mips: the texture has one mip level, so there is nothing below it to fill");
            if (t->samples != 1) REFUSE_AT("generate_mips: a multisampled texture has no levels");
            const fx_rhi_format_info *f = fx_rhi_format_describe(t->format);
            if (f->depth || f->block_width > 1) REFUSE_AT("generate_mips: not for a depth or a compressed format");
            if (!(device->caps.formats[t->format].flags & FX_RHI_FORMAT_GENERATE_MIPS))
                LACKS_AT("generate_mips: this device cannot generate levels of that format");
            if (texture_access(device, t) != FX_RHI_ACCESS_READ) REFUSE_AT("generate_mips: the texture is in STORAGE - put a barrier to READ before");
            break;
        }
        default:
            if ((r = beyond_drawing(device, at, c, in_pass, pipeline, pass_samples, &state))) return r;
            /* Storage bound in a pass holds its next draw up until it is looked at. */
            if (in_pass && (c->kind == FX_RHI_CMD_SET_STORAGE_BUFFER || c->kind == FX_RHI_CMD_SET_STORAGE_TEXTURE))
                has |= PASS_HAS_STORAGE, needs |= STORAGE_UNCHECKED;
        }
    }
    if (in_pass) return FX_RHI_REFUSE(device, "submit: a pass was begun and never ended");
    return FX_RHI_OK;
}
