/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Ray meshes and scenes: their memory, the scratch memory they are built in,
 * builds, refits and compaction in the open recording with the barriers they
 * need, and the sizes compactable meshes could have. */
#include "fluxion_rhi_vulkan.h"

/* Every command of theirs, or no rays; a device made without them has none. */
void fx_rhi__vk_open_rays(vkr_device *d) {
    const vkr_commands *more = &d->more;
    d->rays.run = 1;
    d->rays.on = more->getBufferDeviceAddress && more->createAccelerationStructure && more->destroyAccelerationStructure &&
                 more->getAccelerationStructureBuildSizes && more->getAccelerationStructureDeviceAddress && more->cmdBuildAccelerationStructures &&
                 more->cmdCopyAccelerationStructure && more->cmdWriteAccelerationStructuresProperties;
}

void fx_rhi__vk_close_rays(vkr_device *d) {
    vkr_rays *rays = &d->rays;
    fx_rhi__vk_free_version(d, &rays->scratch);
    if (rays->sizes) d->vk.destroyQueryPool(d->device, rays->sizes, NULL);
    free(rays->size_slots.free);
}

/* ---- Barriers and scratch ----------------------------------------------- */

/* Every build so far done before what comes after, and all they read read
 * before it is written again; the scratch memory is free again. */
static void settle(vkr_device *d) {
    const VkPipelineStageFlags builds = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    fx_rhi__vk_memory_barrier(d, builds, VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR, builds,
                              VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR);
    d->rays.wrote = d->rays.read = false;
    d->rays.scratch_used = 0;
    d->rays.run++;
}

/* Before a structure is written: behind what read any, and behind the build
 * that wrote this one. */
static void before_writing(vkr_device *d, const vkr_structure *s) {
    if (d->rays.read || s->written == d->rays.run) settle(d);
}

static void wrote(vkr_device *d, vkr_structure *s) {
    s->written = d->rays.run;
    d->rays.wrote = true;
}

/* Memory a build works in: the next part of the kept block, from its start
 * again behind a barrier once it is full, grown when one build needs more. */
static fx_rhi_result scratch(vkr_device *d, VkDeviceSize size, VkDeviceAddress *out) {
    vkr_rays *rays = &d->rays;
    VkDeviceSize alignment = rays->limits.minAccelerationStructureScratchOffsetAlignment;
    size = (size + alignment - 1) / alignment * alignment;
    if (size > rays->scratch_size || !rays->scratch.buffer) { /* a refit may need none, and still wants an address */
        bool own = size > FX_RHI__RAY_SCRATCH_MOST;
        VkDeviceSize grown = FX_RHI__RAY_SCRATCH_LEAST;
        while (grown < size) grown *= 2;
        vkr_version made;
        fx_rhi_result r = fx_rhi__vk_buffer(d, own ? size : grown, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &made);
        if (r) return r;
        *out = made.address;
        vkr_version done = own ? made : rays->scratch;
        if (done.buffer) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_VERSION, .u.version = done});
        if (!own) rays->scratch = made, rays->scratch_size = grown, rays->scratch_used = size;
        return FX_RHI_OK;
    }
    if (rays->scratch_used + size > rays->scratch_size) settle(d);
    *out = rays->scratch.address + rays->scratch_used;
    rays->scratch_used += size;
    return FX_RHI_OK;
}

/* ---- Structures --------------------------------------------------------- */

void fx_rhi__vk_free_placed(vkr_device *d, const vkr_placed *p) {
    if (p->handle) d->more.destroyAccelerationStructure(d->device, p->handle, NULL);
    fx_rhi__vk_free_version(d, &p->memory);
}

static void bury_placed(vkr_device *d, const vkr_structure *s) {
    if (s->placed.handle) fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_PLACED, .u.placed = s->placed});
}

/* The structure in new memory, holding nothing; what it was in goes once the
 * GPU is done with it. */
static fx_rhi_result place(vkr_device *d, VkDeviceSize bytes, vkr_structure *s) {
    vkr_placed made = {0};
    fx_rhi_result r = fx_rhi__vk_buffer(d, bytes, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &made.memory);
    if (r) return r;
    VkAccelerationStructureCreateInfoKHR ci = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR, .buffer = made.memory.buffer, .size = bytes,
                                               .type = s->type};
    if ((r = fx_rhi__vk_result(d->more.createAccelerationStructure(d->device, &ci, NULL, &made.handle)))) {
        fx_rhi__vk_free_version(d, &made.memory);
        return r;
    }
    bury_placed(d, s);
    VkAccelerationStructureDeviceAddressInfoKHR ai = {VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR, NULL, made.handle};
    s->placed = made, s->address = d->more.getAccelerationStructureDeviceAddress(d->device, &ai), s->bytes = bytes, s->written = 0;
    return FX_RHI_OK;
}

static VkAccelerationStructureBuildGeometryInfoKHR inputs_of(const vkr_structure *s, const VkAccelerationStructureGeometryKHR *geometry, uint32_t count) {
    return (VkAccelerationStructureBuildGeometryInfoKHR){.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR, .type = s->type,
                                                         .flags = s->flags, .geometryCount = count, .pGeometries = geometry};
}

/* What a build of these inputs takes, asked once, and memory for it. most:
 * the triangles of each geometry, or the instances. */
static fx_rhi_result make_structure(vkr_device *d, const VkAccelerationStructureBuildGeometryInfoKHR *inputs, const uint32_t *most, vkr_structure *s) {
    VkAccelerationStructureBuildSizesInfoKHR sizes = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    d->more.getAccelerationStructureBuildSizes(d->device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, inputs, most, &sizes);
    if (!sizes.accelerationStructureSize) return FX_RHI_FAILED;
    s->full = sizes.accelerationStructureSize;
    s->build_scratch = sizes.buildScratchSize, s->refit_scratch = sizes.updateScratchSize;
    return place(d, s->full, s);
}

static fx_rhi_result build(vkr_device *d, vkr_structure *s, const VkAccelerationStructureGeometryKHR *geometry, uint32_t count,
                           const VkAccelerationStructureBuildRangeInfoKHR *ranges, bool refit) {
    before_writing(d, s);
    VkAccelerationStructureBuildGeometryInfoKHR info = inputs_of(s, geometry, count);
    info.dstAccelerationStructure = s->placed.handle;
    if (refit) info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR, info.srcAccelerationStructure = s->placed.handle;
    fx_rhi_result r = scratch(d, refit ? s->refit_scratch : s->build_scratch, &info.scratchData.deviceAddress);
    if (r) return r;
    d->more.cmdBuildAccelerationStructures(d->cmd, 1, &info, &ranges);
    wrote(d, s);
    return FX_RHI_OK;
}

static VkBuildAccelerationStructureFlagsKHR flags_of(uint32_t flags) {
    return (flags & FX_RHI_RAY_FAST_BUILD ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR) |
           (flags & FX_RHI_RAY_REFITTABLE ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0) |
           (flags & FX_RHI_RAY_COMPACTABLE ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR : 0);
}

static void info_of(const vkr_structure *s, uint64_t compacted, fx_rhi_ray_info *out) {
    *out = (fx_rhi_ray_info){.address = s->address, .bytes = s->bytes, .compacted_bytes = compacted};
}

/* ---- Meshes ------------------------------------------------------------- */

/* The sizes compactable meshes are told, a query each, made with the first
 * of them. */
static fx_rhi_result open_sizes(vkr_device *d) {
    vkr_rays *rays = &d->rays;
    if (!rays->size_slots.free && !fx_rhi__make_slots(&rays->size_slots, 0, FX_RHI__COMPACT_SIZES)) return FX_RHI_OUT_OF_MEMORY;
    if (rays->sizes) return FX_RHI_OK;
    VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, FX_RHI__COMPACT_SIZES, 0};
    return fx_rhi__vk_result(d->vk.createQueryPool(d->device, &qi, NULL, &rays->sizes));
}

/* One is still listed where the submit that built it lost its recording
 * part-way, and with it the place to ask for sizes. */
static void release_mesh(vkr_device *d, vkr_ray_mesh *m) {
    if (m->listed) {
        vkr_ray_mesh **at = &d->rays.built;
        while (*at != m) at = &(*at)->next_built;
        *at = m->next_built;
    }
    bury_placed(d, &m->structure);
    if (m->compactable) fx_rhi__give(&d->rays.size_slots, m->size_index);
    free(m->geometry);
    free(m->counts);
    free(m->ranges);
    free(m);
}

fx_rhi_result fx_rhi__vk_create_ray_mesh(void *impl, const fx_rhi_ray_mesh_desc *desc, void **native) {
    vkr_device *d = impl;
    vkr_ray_mesh *m = calloc(1, sizeof *m);
    if (!m) return FX_RHI_OUT_OF_MEMORY;
    bool words = desc->index_format == FX_RHI_INDEX_U32;
    m->range_count = desc->range_count, m->vertex_stride = desc->vertex_stride, m->index_size = words ? sizeof(uint32_t) : sizeof(uint16_t);
    m->structure.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, m->structure.flags = flags_of(desc->flags);
    m->geometry = calloc(desc->range_count, sizeof *m->geometry);
    m->counts = calloc(desc->range_count, sizeof *m->counts);
    m->ranges = malloc(desc->range_count * sizeof *m->ranges);
    uint32_t *triangles = malloc(desc->range_count * sizeof *triangles);
    fx_rhi_result r = m->geometry && m->counts && m->ranges && triangles ? FX_RHI_OK : FX_RHI_OUT_OF_MEMORY;
    uint64_t total = 0;
    for (uint32_t i = 0; !r && i < desc->range_count; i++) {
        const fx_rhi_ray_range *range = &desc->ranges[i];
        m->ranges[i] = *range;
        total += m->counts[i].primitiveCount = triangles[i] = range->index_count / 3;
        /* A shader that decides on a triangle cut out is asked about it once. */
        m->geometry[i] = (VkAccelerationStructureGeometryKHR){
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .flags = range->cut_out ? VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR : VK_GEOMETRY_OPAQUE_BIT_KHR,
            .geometry.triangles = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR, .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                   .vertexStride = desc->vertex_stride, .maxVertex = desc->vertex_count - range->first_vertex - 1,
                                   .indexType = words ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16},
        };
    }
    /* The core's most may be one more than the device's. */
    if (!r && (desc->range_count > d->rays.limits.maxGeometryCount || total > d->rays.limits.maxPrimitiveCount)) r = FX_RHI_UNSUPPORTED;
    if (!r && (desc->flags & FX_RHI_RAY_COMPACTABLE) && !(r = open_sizes(d))) {
        m->compactable = fx_rhi__take(&d->rays.size_slots, &m->size_index);
        if (!m->compactable) r = FX_RHI_OUT_OF_MEMORY;
    }
    if (!r) {
        VkAccelerationStructureBuildGeometryInfoKHR inputs = inputs_of(&m->structure, m->geometry, m->range_count);
        r = make_structure(d, &inputs, triangles, &m->structure);
    }
    free(triangles);
    if (r) {
        release_mesh(d, m);
        return r;
    }
    *native = m;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_ray_mesh(void *impl, void *native) { release_mesh(impl, native); }

void fx_rhi__vk_ray_mesh_info(void *impl, void *native, fx_rhi_ray_info *out) {
    vkr_device *d = impl;
    vkr_ray_mesh *m = native;
    if (m->size_told && !m->compacted && fx_rhi__vk_fence_reached(d, FX_RHI_QUEUE_GRAPHICS, m->size_told)) {
        uint64_t size;
        if (!d->vk.getQueryPoolResults(d->device, d->rays.sizes, m->size_index, 1, sizeof size, &size, sizeof size, VK_QUERY_RESULT_64_BIT)) m->compacted = size;
    }
    info_of(&m->structure, m->compacted, out);
}

/* From nothing, a mesh compacted before has its full size again; refitted, in
 * place. A refit leaves the size a compaction needs as it was. Memory left
 * empty by a build that failed after it was made holds nothing to refit: it
 * is built. */
fx_rhi_result fx_rhi__vk_build_ray_mesh(vkr_device *d, vkr_ray_mesh *m, vkr_buffer *vertices, vkr_buffer *indices, const fx_rhi_command *c) {
    bool refit = c->slot == FX_RHI_RAY_REFIT && m->structure.written;
    fx_rhi_result r = FX_RHI_OK;
    if (!refit && m->structure.bytes < m->structure.full) r = place(d, m->structure.full, &m->structure);
    if (r) return r;
    if (!refit) m->size_told = m->compacted = 0, m->moved = false;
    vkr_use(d, &vertices->current);
    vkr_use(d, &indices->current);
    for (uint32_t i = 0; i < m->range_count; i++) {
        VkAccelerationStructureGeometryTrianglesDataKHR *t = &m->geometry[i].geometry.triangles;
        t->indexData.deviceAddress = indices->current.address + c->u.ray_mesh.index_offset + (uint64_t)m->ranges[i].first_index * m->index_size;
        t->vertexData.deviceAddress = vertices->current.address + c->u.ray_mesh.vertex_offset + (uint64_t)m->ranges[i].first_vertex * m->vertex_stride;
    }
    if ((r = build(d, &m->structure, m->geometry, m->range_count, m->counts, refit))) return r;
    if (!refit && m->compactable && !m->listed) m->listed = true, m->next_built = d->rays.built, d->rays.built = m;
    return FX_RHI_OK;
}

/* Copied into memory of the size it was told; the old goes once the GPU is
 * done with the recordings that may read it. */
fx_rhi_result fx_rhi__vk_compact_ray_mesh(vkr_device *d, vkr_ray_mesh *m) {
    if (!m->compacted || m->moved) return FX_RHI_OK;
    VkAccelerationStructureKHR from = m->structure.placed.handle;
    fx_rhi_result r = place(d, m->compacted, &m->structure);
    if (r) return r;
    if (d->rays.wrote) settle(d);
    VkCopyAccelerationStructureInfoKHR copy = {VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR, NULL, from, m->structure.placed.handle,
                                               VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR};
    d->more.cmdCopyAccelerationStructure(d->cmd, &copy);
    wrote(d, &m->structure);
    m->moved = true;
    return FX_RHI_OK;
}

/* The sizes the compactable meshes this submit built could have, a query
 * each that the CPU reads once the recording is done. */
void fx_rhi__vk_ask_sizes(vkr_device *d) {
    vkr_rays *rays = &d->rays;
    if (!rays->built) return;
    if (rays->wrote) settle(d);
    for (vkr_ray_mesh *m = rays->built; m; m = m->next_built) {
        d->vk.cmdResetQueryPool(d->cmd, rays->sizes, m->size_index, 1);
        d->more.cmdWriteAccelerationStructuresProperties(d->cmd, 1, &m->structure.placed.handle, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                         rays->sizes, m->size_index);
        m->size_told = vkr_serial(d), m->listed = false;
    }
    rays->built = NULL;
    rays->read = true;
}

/* ---- Scenes ------------------------------------------------------------- */

static VkAccelerationStructureGeometryKHR records_at(VkDeviceAddress address) {
    return (VkAccelerationStructureGeometryKHR){
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR, .data.deviceAddress = address},
    };
}

fx_rhi_result fx_rhi__vk_create_ray_scene(void *impl, const fx_rhi_ray_scene_desc *desc, void **native) {
    vkr_device *d = impl;
    if (desc->capacity > d->rays.limits.maxInstanceCount) return FX_RHI_UNSUPPORTED; /* the core's most may be one more */
    vkr_ray_scene *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    s->structure.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, s->structure.flags = flags_of(desc->flags);
    VkAccelerationStructureGeometryKHR records = records_at(0);
    VkAccelerationStructureBuildGeometryInfoKHR inputs = inputs_of(&s->structure, &records, 1);
    fx_rhi_result r = make_structure(d, &inputs, &desc->capacity, &s->structure);
    if (r) return free(s), r;
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_ray_scene(void *impl, void *native) {
    vkr_ray_scene *s = native;
    bury_placed(impl, &s->structure);
    free(s);
}

void fx_rhi__vk_ray_scene_info(void *impl, void *native, fx_rhi_ray_info *out) {
    (void)impl;
    info_of(&((vkr_ray_scene *)native)->structure, 0, out);
}

/* It reads every mesh in it: behind their builds, and they are not written
 * again before a barrier. */
fx_rhi_result fx_rhi__vk_build_ray_scene(vkr_device *d, vkr_ray_scene *s, vkr_buffer *instances, const fx_rhi_command *c) {
    if (instances) vkr_use(d, &instances->current);
    if (d->rays.wrote) settle(d);
    VkAccelerationStructureGeometryKHR records = records_at(instances ? instances->current.address + c->u.ray_instances.offset : 0);
    VkAccelerationStructureBuildRangeInfoKHR count = {.primitiveCount = c->u.ray_instances.count};
    fx_rhi_result r = build(d, &s->structure, &records, 1, &count, false);
    d->rays.read = true;
    return r;
}
