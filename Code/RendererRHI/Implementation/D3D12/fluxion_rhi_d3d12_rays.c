/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Ray meshes and scenes: their memory, the scratch memory they are built in,
 * builds, refits and compaction in the open list with the UAV barriers they
 * need, and the sizes compactable meshes could have. */
#include "fluxion_rhi_d3d12.h"

enum {
    SCRATCH_ALIGNMENT = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT,
    SCRATCH_LEAST = 8 << 20,  /* the kept block, from the first build on */
    SCRATCH_MOST = 64 << 20,  /* larger builds have a buffer of their own */
};

/* Builds where the device has them, tier 1.0 up; tracing in compute and
 * fragment shaders from tier 1.1, with shader model 6.5 to write it in and
 * the binding tier the root signature's last parameters are for. */
void fx_rhi__d3d12_open_rays(d3d12_device *d) {
    d3d12_rays *rays = &d->rays;
    rays->run = 1;
    D3D12_FEATURE_DATA_D3D12_OPTIONS5 options = {0};
    if (FAILED(ID3D12Device_CheckFeatureSupport(d->device, D3D12_FEATURE_D3D12_OPTIONS5, &options, sizeof options)) ||
        options.RaytracingTier < D3D12_RAYTRACING_TIER_1_0)
        return;
    if (FAILED(ID3D12GraphicsCommandList_QueryInterface(d->graphics_list, &fx_rhi_iid_d3d12_list4, (void **)&rays->list))) {
        rays->list = NULL;
        return;
    }
    if (FAILED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device5, (void **)&rays->device))) rays->device = NULL;
    rays->queries = rays->device && options.RaytracingTier >= D3D12_RAYTRACING_TIER_1_1 && d->shader_model >= D3D_SHADER_MODEL_6_5 &&
                    d->tier >= D3D12_RESOURCE_BINDING_TIER_2;
}

void fx_rhi__d3d12_close_rays(d3d12_device *d) {
    d3d12_rays *rays = &d->rays;
    D3D12_RELEASE(rays->scratch);
    D3D12_RELEASE(rays->sizes);
    D3D12_RELEASE(rays->sizes_landing);
    free(rays->size_slots.free);
    free(rays->built);
    D3D12_RELEASE(rays->list);
    D3D12_RELEASE(rays->device);
}

/* ---- Barriers and scratch ----------------------------------------------- */

/* Every build so far done before what comes after, and every trace before
 * what is written after; the scratch memory is free again. */
static void settle(d3d12_device *d) {
    fx_rhi__d3d12_uav_barrier(d, NULL);
    d->rays.wrote = d->rays.read = false;
    d->rays.scratch_used = 0;
    d->rays.run++;
}

/* The compute queue's lists come after the builds by their fence. */
void fx_rhi__d3d12_before_tracing(d3d12_device *d) {
    if (d->list_queue != D3D12_GRAPHICS) return;
    if (d->rays.wrote) settle(d);
    d->rays.read = true;
}

/* Before a structure is written: behind what read any, and behind the build
 * that wrote this one. */
static void before_writing(d3d12_device *d, d3d12_structure *s) {
    if (d->rays.read || s->written == d->rays.run) settle(d);
}

static void wrote(d3d12_device *d, d3d12_structure *s) {
    s->written = d->rays.run;
    d->rays.wrote = true;
}

/* Memory a build works in: the next part of the kept block, from its start
 * again behind a barrier once it is full, grown when one build needs more. */
static fx_rhi_result scratch(d3d12_device *d, uint64_t size, D3D12_GPU_VIRTUAL_ADDRESS *out) {
    d3d12_rays *rays = &d->rays;
    size = (size + SCRATCH_ALIGNMENT - 1) / SCRATCH_ALIGNMENT * SCRATCH_ALIGNMENT;
    if (size > rays->scratch_size || !rays->scratch) { /* a refit may need none, and still wants an address */
        bool own = size > SCRATCH_MOST;
        uint64_t grown = SCRATCH_LEAST;
        while (grown < size) grown *= 2;
        ID3D12Resource *made;
        fx_rhi_result r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, own ? size : grown, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                                         D3D12_RESOURCE_STATE_COMMON, &made);
        if (r) return r;
        *out = ID3D12Resource_GetGPUVirtualAddress(made);
        fx_rhi__d3d12_bury(d, own ? made : rays->scratch);
        if (!own) rays->scratch = made, rays->scratch_size = grown, rays->scratch_used = size;
        return FX_RHI_OK;
    }
    if (rays->scratch_used + size > rays->scratch_size) settle(d);
    *out = ID3D12Resource_GetGPUVirtualAddress(rays->scratch) + rays->scratch_used;
    rays->scratch_used += size;
    return FX_RHI_OK;
}

/* ---- Structures --------------------------------------------------------- */

static fx_rhi_result structure_memory(d3d12_device *d, uint64_t bytes, d3d12_structure *s) {
    ID3D12Resource *made;
    fx_rhi_result r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                                     D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, &made);
    if (r) return r;
    fx_rhi__d3d12_bury(d, s->resource);
    s->resource = made, s->address = ID3D12Resource_GetGPUVirtualAddress(made), s->bytes = bytes, s->written = 0;
    return FX_RHI_OK;
}

/* What a build of these inputs takes, asked once, and memory for it. */
static fx_rhi_result make_structure(d3d12_device *d, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *inputs, d3d12_structure *s) {
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO info = {0};
    ID3D12Device5_GetRaytracingAccelerationStructurePrebuildInfo(d->rays.device, inputs, &info);
    if (!info.ResultDataMaxSizeInBytes) return FX_RHI_FAILED;
    s->flags = inputs->Flags;
    s->full = info.ResultDataMaxSizeInBytes;
    s->build_scratch = info.ScratchDataSizeInBytes, s->refit_scratch = info.UpdateScratchDataSizeInBytes;
    return structure_memory(d, s->full, s);
}

static fx_rhi_result build(d3d12_device *d, d3d12_structure *s, const D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS *inputs, bool refit) {
    before_writing(d, s);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC desc = {.DestAccelerationStructureData = s->address, .Inputs = *inputs};
    if (refit) {
        desc.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE;
        desc.SourceAccelerationStructureData = s->address;
    }
    fx_rhi_result r = scratch(d, refit ? s->refit_scratch : s->build_scratch, &desc.ScratchAccelerationStructureData);
    if (r) return r;
    ID3D12GraphicsCommandList4_BuildRaytracingAccelerationStructure(d->rays.list, &desc, 0, NULL);
    wrote(d, s);
    return FX_RHI_OK;
}

static D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags_of(uint32_t flags) {
    return (flags & FX_RHI_RAY_FAST_BUILD ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD
                                          : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE) |
           (flags & FX_RHI_RAY_REFITTABLE ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE : 0) |
           (flags & FX_RHI_RAY_COMPACTABLE ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION : 0);
}

static void info_of(const d3d12_structure *s, uint64_t compacted, fx_rhi_ray_info *out) {
    *out = (fx_rhi_ray_info){.address = s->address, .bytes = s->bytes, .compacted_bytes = compacted};
}

/* ---- Meshes ------------------------------------------------------------- */

static D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS mesh_inputs(const d3d12_ray_mesh *m, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags) {
    return (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS){.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL, .Flags = flags,
                                                                  .NumDescs = m->range_count, .DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY,
                                                                  .pGeometryDescs = m->geometry};
}

/* The sizes compactable meshes are told, made with the first of them. */
static fx_rhi_result open_sizes(d3d12_device *d) {
    d3d12_rays *rays = &d->rays;
    enum { BYTES = D3D12_COMPACT_SIZES * sizeof(uint64_t) };
    if (rays->sizes_mapped) return FX_RHI_OK;
    if (!rays->size_slots.free && !(rays->size_slots.free = malloc(D3D12_COMPACT_SIZES * sizeof *rays->size_slots.free))) return FX_RHI_OUT_OF_MEMORY;
    rays->size_slots.limit = D3D12_COMPACT_SIZES;
    fx_rhi_result r = FX_RHI_OK;
    if (!rays->sizes)
        r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_DEFAULT, BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, &rays->sizes);
    if (!r && !rays->sizes_landing)
        r = fx_rhi__d3d12_committed_buffer(d, D3D12_HEAP_TYPE_READBACK, BYTES, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, &rays->sizes_landing);
    if (r) return r;
    return FAILED(ID3D12Resource_Map(rays->sizes_landing, 0, NULL, (void **)&rays->sizes_mapped)) ? FX_RHI_FAILED : FX_RHI_OK;
}

static void release_mesh(d3d12_device *d, d3d12_ray_mesh *m) {
    fx_rhi__d3d12_bury(d, m->structure.resource);
    if (m->compactable) fx_rhi__d3d12_give(&d->rays.size_slots, m->size_index);
    free(m->geometry);
    free(m->ranges);
    free(m);
}

fx_rhi_result fx_rhi__d3d12_create_ray_mesh(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native) {
    d3d12_device *d = impl;
    d3d12_ray_mesh *m = calloc(1, sizeof *m);
    if (!m) return FX_RHI_OUT_OF_MEMORY;
    m->range_count = desc->range_count, m->vertex_stride = desc->vertex_stride;
    m->index_size = desc->index_format == FX_RHI_INDEX_U16 ? sizeof(uint16_t) : sizeof(uint32_t);
    m->geometry = calloc(desc->range_count, sizeof *m->geometry);
    m->ranges = malloc(desc->range_count * sizeof *m->ranges);
    fx_rhi_result r = m->geometry && m->ranges ? FX_RHI_OK : FX_RHI_OUT_OF_MEMORY;
    for (uint32_t i = 0; !r && i < desc->range_count; i++) {
        const fx_rhi_ray_range *range = &desc->ranges[i];
        m->ranges[i] = *range;
        /* A shader that decides on a triangle cut out is asked about it once. */
        m->geometry[i] = (D3D12_RAYTRACING_GEOMETRY_DESC){
            .Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            .Flags = range->cut_out ? D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION : D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            .Triangles = {.IndexFormat = desc->index_format == FX_RHI_INDEX_U16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT,
                          .VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT, .IndexCount = range->index_count,
                          .VertexCount = desc->vertex_count - range->first_vertex, .VertexBuffer = {.StrideInBytes = desc->vertex_stride}},
        };
    }
    if (!r && (desc->flags & FX_RHI_RAY_COMPACTABLE) && !(r = open_sizes(d))) {
        m->compactable = fx_rhi__d3d12_take(&d->rays.size_slots, &m->size_index);
        if (!m->compactable) r = FX_RHI_OUT_OF_MEMORY;
    }
    if (!r) {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = mesh_inputs(m, flags_of(desc->flags));
        r = make_structure(d, &inputs, &m->structure);
    }
    if (r) {
        release_mesh(d, m);
        return r;
    }
    *native = m;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_ray_mesh(void *impl, void *native) { release_mesh(impl, native); }

void fx_rhi__d3d12_ray_mesh_info(void *impl, void *native, fx_rhi_ray_info *out) {
    d3d12_device *d = impl;
    d3d12_ray_mesh *m = native;
    if (m->size_told && !m->compacted && fx_rhi__d3d12_fence_reached(d, FX_RHI_QUEUE_GRAPHICS, m->size_told)) m->compacted = d->rays.sizes_mapped[m->size_index];
    info_of(&m->structure, m->compacted, out);
}

/* A compactable mesh built by this submit, whose size its end asks. */
static fx_rhi_result remember_built(d3d12_rays *rays, d3d12_ray_mesh *m) {
    if (rays->built_count == rays->built_capacity) {
        uint32_t capacity = rays->built_capacity ? rays->built_capacity * 2 : 32;
        d3d12_ray_mesh **grown = realloc(rays->built, capacity * sizeof *grown);
        if (!grown) return FX_RHI_OUT_OF_MEMORY;
        rays->built = grown, rays->built_capacity = capacity;
    }
    rays->built[rays->built_count++] = m;
    return FX_RHI_OK;
}

/* From nothing, a mesh compacted before has its full size again; refitted, in
 * place. A refit leaves the size a compaction needs as it was. Memory left
 * empty by a build that failed after it was made holds nothing to refit: it
 * is built. */
fx_rhi_result fx_rhi__d3d12_build_ray_mesh(d3d12_device *d, d3d12_ray_mesh *m, d3d12_buffer *vertices, d3d12_buffer *indices, const fx_rhi_command *c) {
    bool refit = c->slot == FX_RHI_RAY_REFIT && m->structure.written;
    fx_rhi_result r = FX_RHI_OK;
    if (!refit && m->structure.bytes < m->structure.full) r = structure_memory(d, m->structure.full, &m->structure);
    if (!r && !refit && m->compactable) m->size_told = m->compacted = 0, m->moved = false, r = remember_built(&d->rays, m);
    if (r) return r;
    fx_rhi__d3d12_use(d, vertices);
    fx_rhi__d3d12_use(d, indices);
    for (uint32_t i = 0; i < m->range_count; i++) {
        D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC *t = &m->geometry[i].Triangles;
        t->IndexBuffer = indices->current.address + c->u.ray_mesh.index_offset + (uint64_t)m->ranges[i].first_index * m->index_size;
        t->VertexBuffer.StartAddress = vertices->current.address + c->u.ray_mesh.vertex_offset + (uint64_t)m->ranges[i].first_vertex * m->vertex_stride;
    }
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = mesh_inputs(m, m->structure.flags);
    return build(d, &m->structure, &inputs, refit);
}

/* Copied into memory of the size it was told; the old goes once the GPU is
 * done with the lists that may read it. */
fx_rhi_result fx_rhi__d3d12_compact_ray_mesh(d3d12_device *d, d3d12_ray_mesh *m) {
    if (!m->compacted || m->moved) return FX_RHI_OK;
    D3D12_GPU_VIRTUAL_ADDRESS from = m->structure.address;
    fx_rhi_result r = structure_memory(d, m->compacted, &m->structure);
    if (r) return r;
    if (d->rays.wrote) settle(d);
    ID3D12GraphicsCommandList4_CopyRaytracingAccelerationStructure(d->rays.list, m->structure.address, from, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT);
    wrote(d, &m->structure);
    m->moved = true;
    return FX_RHI_OK;
}

/* The sizes the meshes this submit built could have, worked out on the GPU
 * and copied where the CPU reads them once the list is done. The sizes'
 * buffer is where this list's last copy left it, or else COMMON, as every
 * buffer is once its list is done. */
fx_rhi_result fx_rhi__d3d12_ask_sizes(d3d12_device *d) {
    d3d12_rays *rays = &d->rays;
    if (!rays->built_count) return FX_RHI_OK;
    if (rays->wrote) settle(d);
    uint64_t list = d3d12_next(d, D3D12_GRAPHICS);
    D3D12_RESOURCE_STATES from = rays->sizes_list == list ? D3D12_RESOURCE_STATE_COPY_SOURCE : D3D12_RESOURCE_STATE_COMMON;
    fx_rhi__d3d12_barrier(d, rays->sizes, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, from, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    D3D12_GPU_VIRTUAL_ADDRESS sizes = ID3D12Resource_GetGPUVirtualAddress(rays->sizes);
    for (uint32_t i = 0; i < rays->built_count; i++) {
        const d3d12_ray_mesh *m = rays->built[i];
        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC desc = {sizes + m->size_index * sizeof(uint64_t),
                                                                            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE};
        ID3D12GraphicsCommandList4_EmitRaytracingAccelerationStructurePostbuildInfo(rays->list, &desc, 1, &m->structure.address);
    }
    rays->read = true;
    fx_rhi__d3d12_barrier(d, rays->sizes, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    for (uint32_t i = 0; i < rays->built_count; i++) {
        d3d12_ray_mesh *m = rays->built[i];
        uint64_t at = m->size_index * sizeof(uint64_t);
        ID3D12GraphicsCommandList_CopyBufferRegion(d->list, rays->sizes_landing, at, rays->sizes, at, sizeof(uint64_t));
        m->size_told = list;
    }
    rays->sizes_list = list;
    rays->built_count = 0;
    return FX_RHI_OK;
}

/* ---- Scenes ------------------------------------------------------------- */

static D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS scene_inputs(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS flags, uint32_t count,
                                                                         D3D12_GPU_VIRTUAL_ADDRESS instances) {
    return (D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS){.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, .Flags = flags,
                                                                  .NumDescs = count, .DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY, .InstanceDescs = instances};
}

fx_rhi_result fx_rhi__d3d12_create_ray_scene(void *impl, const fx_rhi_ray_scene_desc *desc, void **native) {
    d3d12_ray_scene *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs = scene_inputs(flags_of(desc->flags), desc->capacity, 0);
    fx_rhi_result r = make_structure(impl, &inputs, &s->structure);
    if (r) return free(s), r;
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_ray_scene(void *impl, void *native) {
    d3d12_ray_scene *s = native;
    fx_rhi__d3d12_bury(impl, s->structure.resource);
    free(s);
}

void fx_rhi__d3d12_ray_scene_info(void *impl, void *native, fx_rhi_ray_info *out) {
    (void)impl;
    info_of(&((d3d12_ray_scene *)native)->structure, 0, out);
}

/* It reads every mesh in it: behind their builds, and they are not written
 * again before a barrier. */
fx_rhi_result fx_rhi__d3d12_build_ray_scene(d3d12_device *d, d3d12_ray_scene *s, d3d12_buffer *instances, const fx_rhi_command *c) {
    if (instances) fx_rhi__d3d12_use(d, instances);
    if (d->rays.wrote) settle(d);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS inputs =
        scene_inputs(s->structure.flags, c->u.ray_instances.count, instances ? instances->current.address + c->u.ray_instances.offset : 0);
    fx_rhi_result r = build(d, &s->structure, &inputs, false);
    d->rays.read = true;
    return r;
}
