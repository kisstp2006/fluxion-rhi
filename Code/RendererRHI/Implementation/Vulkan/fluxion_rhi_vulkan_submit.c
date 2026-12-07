/* SPDX-License-Identifier: BSL-1.0 */
/* A frame's commands, recorded onto the end of the open recording: passes
 * as dynamic rendering with their attachments' layouts moved around them in
 * one barrier each side, bindings said at the draw that needs them and only
 * when they changed, descriptor sets taken fresh for what changed. */
#include "fluxion_rhi_vulkan.h"

static vkr_texture *texture_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_texture_of(device, handle)->native; }
static vkr_surface *surface_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_surface_of(device, handle)->native; }
static vkr_buffer *buffer_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_buffer_of(device, handle)->native; }

static bool same_buffer(const VkDescriptorBufferInfo *a, const VkDescriptorBufferInfo *b) {
    return a->buffer == b->buffer && a->offset == b->offset && a->range == b->range;
}
static bool same_image(const VkDescriptorImageInfo *a, const VkDescriptorImageInfo *b) {
    return a->sampler == b->sampler && a->imageView == b->imageView;
}

/* What every slot says at the start of a submit: the dummy buffer and
 * texture, which read as zero and white. Sets are taken again only where
 * that is not what they say already. */
static void reset_bindings(vkr_device *d) {
    d->pipeline = NULL, d->pipeline_dirty = false;
    VkDescriptorBufferInfo none = {d->dummy_buffer->current.buffer, 0, 16};
    VkDescriptorImageInfo white = {d->dummy_sampler.sampler, d->dummy_texture->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    for (uint32_t i = 0; i < VKR_UNIFORM_SLOTS; i++) {
        d->uniform_buffers[i] = NULL;
        if (!same_buffer(&d->uniforms[i], &none)) d->uniforms[i] = none, d->uniforms_dirty = true;
    }
    for (uint32_t i = 0; i < VKR_TEXTURE_SLOTS; i++)
        if (!same_image(&d->textures[i], &white)) d->textures[i] = white, d->textures_dirty = true;
}

/* The recording was handed over mid-submit: the next one uses what is bound
 * too. */
static fx_rhi_result restart(vkr_device *d) {
    fx_rhi_result r = fx_rhi__vk_finish(d);
    if (!r) r = fx_rhi__vk_record(d);
    for (uint32_t i = 0; i < VKR_UNIFORM_SLOTS && !r; i++)
        if (d->uniform_buffers[i]) d->uniform_buffers[i]->current.busy = vkr_serial(d);
    return r;
}

/* ---- Passes ------------------------------------------------------------- */

/* The image of a surface this recording draws into, acquired the first time:
 * what came before goes first, with no need to wait for it. */
static fx_rhi_result surface_image(vkr_device *d, vkr_surface *s) {
    if (s->acquired >= 0) return FX_RHI_OK;
    fx_rhi_result r;
    if (d->has_work && (r = restart(d))) return r;
    if (d->acquired_count >= VKR_SURFACES) return FX_RHI_UNSUPPORTED;
    bool acquired;
    if ((r = fx_rhi__vk_acquire(d, s, d->slots[d->at].acquires[d->acquired_count], &acquired))) return r;
    d->acquired_count += acquired;
    return FX_RHI_OK;
}

/* An attachment moved from where it waits to where the pass uses it, and
 * kept to move back when the pass ends. */
static void attach(vkr_device *d, vkr_barriers *b, VkImage image, VkImageSubresourceRange range, VkImageLayout rest, VkImageLayout during, bool discard) {
    fx_rhi__vk_move(b, image, range, rest, during, discard);
    d->moved[d->moved_count++] = (vkr_moved){image, range, during, rest};
}

static void set_viewport(vkr_device *d, const fx_rhi_viewport *v) {
    VkViewport vp = {v->x, v->y + v->height, v->width, -v->height, v->min_depth, v->max_depth};
    d->vk.cmdSetViewport(d->cmd, 0, 1, &vp);
}

/* NULL is the whole target; Vulkan takes no negative offset, so a rectangle
 * starting outside is cut to what is inside. */
static void set_scissor(vkr_device *d, const fx_rhi_rect *r) {
    VkRect2D rect = {{0, 0}, {d->pass_extent[0], d->pass_extent[1]}};
    if (r) {
        int32_t left = r->x > 0 ? r->x : 0, top = r->y > 0 ? r->y : 0;
        int64_t right = (int64_t)r->x + r->width, bottom = (int64_t)r->y + r->height;
        rect = (VkRect2D){{left, top}, {right > left ? (uint32_t)(right - left) : 0, bottom > top ? (uint32_t)(bottom - top) : 0}};
    }
    d->vk.cmdSetScissor(d->cmd, 0, 1, &rect);
}

static fx_rhi_result begin_pass(vkr_device *d, fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    static const VkAttachmentLoadOp loads[] = {VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_DONT_CARE};
    fx_rhi_result r;
    /* Acquires first: one may hand the recording over. */
    for (uint32_t i = 0; i < pass->color_count; i++) {
        const fx_rhi_color_attachment *a = &pass->colors[i];
        if (a->surface.bits && (r = surface_image(d, surface_native(device, a->surface.bits)))) return r;
        if (a->resolve_surface.bits && (r = surface_image(d, surface_native(device, a->resolve_surface.bits)))) return r;
    }
    VkRenderingAttachmentInfo colors[FX_RHI_MAX_COLOR_ATTACHMENTS], depth = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    vkr_barriers b = {0};
    uint32_t extent[2] = {0, 0}, samples = 1;
    d->moved_count = 0;
    for (uint32_t i = 0; i < pass->color_count; i++) {
        const fx_rhi_color_attachment *a = &pass->colors[i];
        VkRenderingAttachmentInfo *c = &colors[i];
        *c = (VkRenderingAttachmentInfo){.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        c->imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, c->loadOp = loads[a->load], c->storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        memcpy(c->clearValue.color.float32, a->clear_color, sizeof a->clear_color);
        bool discard = a->load != FX_RHI_LOAD_KEEP;
        uint32_t w, h;
        if (a->surface.bits) {
            vkr_surface *s = surface_native(device, a->surface.bits);
            uint32_t at = (uint32_t)s->acquired;
            c->imageView = s->views[at];
            attach(d, &b, s->images[at], vkr_range(VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, c->imageLayout,
                   discard || !s->drawn[at]);
            s->drawn[at] = true;
            d->pass_colors[i] = s->format, w = s->width, h = s->height;
        } else {
            vkr_texture *t = texture_native(device, a->texture.bits);
            if ((r = fx_rhi__vk_target_view(d, t, a->mip_level, a->layer, &c->imageView))) return r;
            VkImageSubresourceRange range = t->volume ? vkr_range(t->aspect, a->mip_level, 1, 0, 1) : vkr_range(t->aspect, a->mip_level, 1, a->layer, 1);
            /* A volume's slice is part of a level whose other slices are kept. */
            attach(d, &b, t->image, range, t->rest, c->imageLayout, discard && !t->volume);
            d->pass_colors[i] = t->vk_format, samples = t->samples;
            w = fx_rhi_mip_extent(t->width, a->mip_level), h = fx_rhi_mip_extent(t->height, a->mip_level);
            if (a->resolve_texture.bits) {
                vkr_texture *into = texture_native(device, a->resolve_texture.bits);
                if ((r = fx_rhi__vk_target_view(d, into, 0, 0, &c->resolveImageView))) return r;
                attach(d, &b, into->image, vkr_range(into->aspect, 0, 1, 0, 1), into->rest, c->imageLayout, true);
            } else if (a->resolve_surface.bits) {
                /* A resolve converts no format. */
                vkr_surface *s = surface_native(device, a->resolve_surface.bits);
                if (s->format != t->vk_format) return FX_RHI_UNSUPPORTED;
                uint32_t at = (uint32_t)s->acquired;
                c->resolveImageView = s->views[at];
                attach(d, &b, s->images[at], vkr_range(VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1), VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, c->imageLayout, true);
                s->drawn[at] = true;
            }
            if (c->resolveImageView) c->resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT, c->resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        }
        if (!extent[0]) extent[0] = w, extent[1] = h;
    }
    bool has_depth = pass->depth.texture.bits, stencil = false;
    d->pass_depth = VK_FORMAT_UNDEFINED;
    if (has_depth) {
        const fx_rhi_depth_attachment *a = &pass->depth;
        vkr_texture *t = texture_native(device, a->texture.bits);
        if ((r = fx_rhi__vk_target_view(d, t, a->mip_level, a->layer, &depth.imageView))) return r;
        depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, depth.loadOp = loads[a->load], depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.clearValue.depthStencil = (VkClearDepthStencilValue){a->clear_depth, a->clear_stencil};
        attach(d, &b, t->image, vkr_range(t->aspect, a->mip_level, 1, a->layer, 1), t->rest, depth.imageLayout, a->load != FX_RHI_LOAD_KEEP);
        stencil = t->aspect & VK_IMAGE_ASPECT_STENCIL_BIT;
        d->pass_depth = t->vk_format, samples = t->samples;
        if (!extent[0]) extent[0] = fx_rhi_mip_extent(t->width, a->mip_level), extent[1] = fx_rhi_mip_extent(t->height, a->mip_level);
    }
    fx_rhi__vk_barrier(d, &b);
    VkRenderingInfo ri = {
        VK_STRUCTURE_TYPE_RENDERING_INFO, NULL, 0, {{0, 0}, {extent[0], extent[1]}}, 1, 0, pass->color_count, colors, has_depth ? &depth : NULL,
        stencil ? &depth : NULL,
    };
    d->vk.cmdBeginRendering(d->cmd, &ri);
    d->in_pass = true;
    d->pass_color_count = pass->color_count, d->pass_samples = samples;
    d->pass_extent[0] = extent[0], d->pass_extent[1] = extent[1];
    fx_rhi_viewport whole = fx_rhi_viewport_of((float)extent[0], (float)extent[1]);
    set_viewport(d, &whole);
    set_scissor(d, NULL);
    d->pipeline = NULL, d->pipeline_dirty = false;
    return FX_RHI_OK;
}

/* Every attachment back where it waits, in one barrier; one that waits
 * where it was drawn is left, and the next pass orders itself after it. */
void fx_rhi__vk_end_pass(vkr_device *d) {
    if (!d->in_pass) return;
    d->vk.cmdEndRendering(d->cmd);
    vkr_barriers b = {0};
    for (uint32_t i = 0; i < d->moved_count; i++) {
        const vkr_moved *m = &d->moved[i];
        if (m->during != m->after) fx_rhi__vk_move(&b, m->image, m->range, m->during, m->after, false);
    }
    fx_rhi__vk_barrier(d, &b);
    d->in_pass = false, d->moved_count = 0;
}

/* ---- Bindings ----------------------------------------------------------- */

static void set_vertex_buffer(vkr_device *d, vkr_buffer *b, uint32_t slot, VkDeviceSize offset) {
    b->current.busy = vkr_serial(d);
    if (d->vertex_buffers[slot] == b->current.buffer && d->vertex_offsets[slot] == offset) return;
    d->vertex_buffers[slot] = b->current.buffer, d->vertex_offsets[slot] = offset;
    if (slot < d->vertex_low) d->vertex_low = slot;
    if (slot + 1 > d->vertex_high) d->vertex_high = slot + 1;
}

static void set_index_buffer(vkr_device *d, vkr_buffer *b, uint32_t format) {
    b->current.busy = vkr_serial(d);
    VkIndexType type = format == FX_RHI_INDEX_U16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    if (d->index_buffer == b->current.buffer && d->index_type == type) return;
    d->index_buffer = b->current.buffer, d->index_type = type, d->index_dirty = true;
}

/* offset and size 0: all of it; never more than one binding reads. */
static fx_rhi_result set_uniform_buffer(vkr_device *d, vkr_buffer *b, const fx_rhi_command *c) {
    if (c->slot >= VKR_UNIFORM_SLOTS) return FX_RHI_UNSUPPORTED;
    b->current.busy = vkr_serial(d);
    d->uniform_buffers[c->slot] = b;
    VkDeviceSize range = c->u.range.size ? c->u.range.size : b->size - c->u.range.offset;
    VkDescriptorBufferInfo info = {b->current.buffer, c->u.range.offset, range < d->uniform_range ? range : d->uniform_range};
    if (!same_buffer(&d->uniforms[c->slot], &info)) d->uniforms[c->slot] = info, d->uniforms_dirty = true;
    return FX_RHI_OK;
}

static void set_texture(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    const vkr_texture *t = texture_native(device, c->handle);
    const vkr_sampler *s = fx_rhi_sampler_of(device, c->sampler);
    VkDescriptorImageInfo info = {s->sampler, t->read_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    if (!same_image(&d->textures[c->slot], &info)) d->textures[c->slot] = info, d->textures_dirty = true;
}

/* A set from the slot's pools, another pool after one that is full. */
static fx_rhi_result take_set(vkr_device *d, VkDescriptorSetLayout layout, VkDescriptorSet *out) {
    vkr_slot *s = &d->slots[d->at];
    for (;;) {
        if (s->pool_at == s->pool_count) {
            if (s->pool_count == s->pool_capacity) {
                uint32_t capacity = s->pool_capacity ? s->pool_capacity * 2 : 4;
                VkDescriptorPool *grown = realloc(s->pools, capacity * sizeof *grown);
                if (!grown) return FX_RHI_OUT_OF_MEMORY;
                s->pools = grown, s->pool_capacity = capacity;
            }
            VkDescriptorPoolSize sizes[2] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VKR_UNIFORM_SLOTS * VKR_SETS_PER_POOL},
                                             {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_TEXTURE_SLOTS * VKR_SETS_PER_POOL}};
            VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, VKR_SETS_PER_POOL, 2, sizes};
            VkResult vr = d->vk.createDescriptorPool(d->device, &pi, NULL, &s->pools[s->pool_count]);
            if (vr) return fx_rhi__vk_result(vr);
            s->pool_count++;
        }
        VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, s->pools[s->pool_at], 1, &layout};
        VkResult vr = d->vk.allocateDescriptorSets(d->device, &ai, out);
        if (vr == VK_SUCCESS) return FX_RHI_OK;
        if (vr != VK_ERROR_OUT_OF_POOL_MEMORY && vr != VK_ERROR_FRAGMENTED_POOL) return fx_rhi__vk_result(vr);
        s->pool_at++;
    }
}

/* A fresh set of each kind that changed, written whole in one write (a
 * write runs on into the bindings after its first), bound in one call. */
static fx_rhi_result flush_sets(vkr_device *d) {
    VkDescriptorSet sets[2];
    VkWriteDescriptorSet writes[2];
    uint32_t n = 0, first = d->uniforms_dirty ? 0 : 1, last = d->textures_dirty ? 1 : 0;
    fx_rhi_result r;
    if (d->uniforms_dirty) {
        if ((r = take_set(d, d->uniform_layout, &sets[0]))) return r;
        writes[n++] = (VkWriteDescriptorSet){
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, sets[0], 0, 0, VKR_UNIFORM_SLOTS, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NULL, d->uniforms, NULL};
    }
    if (d->textures_dirty) {
        if ((r = take_set(d, d->texture_layout, &sets[1]))) return r;
        writes[n++] = (VkWriteDescriptorSet){
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, sets[1], 0, 0, VKR_TEXTURE_SLOTS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, d->textures, NULL, NULL};
    }
    d->vk.updateDescriptorSets(d->device, n, writes, 0, NULL);
    d->vk.cmdBindDescriptorSets(d->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d->layout, first, last - first + 1, sets + first, 0, NULL);
    d->uniforms_dirty = d->textures_dirty = false;
    return FX_RHI_OK;
}

/* The pipeline made for this pass's first format, the run of vertex slots
 * changed (a gap reads the dummy buffer), the index buffer, the sets. */
static fx_rhi_result prepare_draw(vkr_device *d) {
    fx_rhi_result r;
    if (d->pipeline_dirty) {
        VkPipeline p;
        if ((r = fx_rhi__vk_pipeline_for(d, d->pipeline, d->pass_color_count ? d->pass_colors[0] : VK_FORMAT_UNDEFINED, &p))) return r;
        if (p != d->bound) d->vk.cmdBindPipeline(d->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p), d->bound = p;
        d->pipeline_dirty = false;
    }
    if (d->vertex_low < d->vertex_high) {
        VkBuffer buffers[VKR_VERTEX_SLOTS];
        for (uint32_t i = d->vertex_low; i < d->vertex_high; i++)
            buffers[i] = d->vertex_buffers[i] ? d->vertex_buffers[i] : d->dummy_buffer->current.buffer;
        d->vk.cmdBindVertexBuffers(d->cmd, d->vertex_low, d->vertex_high - d->vertex_low, buffers + d->vertex_low, d->vertex_offsets + d->vertex_low);
        d->vertex_low = VKR_VERTEX_SLOTS, d->vertex_high = 0;
    }
    if (d->index_dirty) d->vk.cmdBindIndexBuffer(d->cmd, d->index_buffer, 0, d->index_type), d->index_dirty = false;
    return d->uniforms_dirty || d->textures_dirty ? flush_sets(d) : FX_RHI_OK;
}

/* ---- Submit ------------------------------------------------------------- */

static fx_rhi_result run(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    fx_rhi_result r;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(d, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: fx_rhi__vk_end_pass(d); return FX_RHI_OK;
    case FX_RHI_CMD_SET_PIPELINE: {
        vkr_pipeline *p = fx_rhi_pipeline_of(device, c->handle)->native;
        if (d->pipeline != p) d->pipeline = p, d->pipeline_dirty = true;
        return FX_RHI_OK;
    }
    case FX_RHI_CMD_SET_VIEWPORT: set_viewport(d, &c->u.viewport); return FX_RHI_OK;
    case FX_RHI_CMD_SET_SCISSOR: set_scissor(d, c->slot ? &c->u.scissor : NULL); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VERTEX_BUFFER:
        if (c->slot >= VKR_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        set_vertex_buffer(d, buffer_native(device, c->handle), c->slot, c->u.range.offset);
        return FX_RHI_OK;
    case FX_RHI_CMD_SET_INDEX_BUFFER: set_index_buffer(d, buffer_native(device, c->handle), c->slot); return FX_RHI_OK;
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: return set_uniform_buffer(d, buffer_native(device, c->handle), c);
    case FX_RHI_CMD_SET_TEXTURE: set_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_DRAW:
        if ((r = prepare_draw(d))) return r;
        d->vk.cmdDraw(d->cmd, c->u.draw.count, c->u.draw.instances, c->u.draw.first, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_INDEXED:
        if ((r = prepare_draw(d))) return r;
        d->vk.cmdDrawIndexed(d->cmd, c->u.draw.count, c->u.draw.instances, c->u.draw.first, c->u.draw.base_vertex, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_GENERATE_MIPS: fx_rhi__vk_generate_mips(d, texture_native(device, c->handle)); return FX_RHI_OK;
    case FX_RHI_CMD_TIMESTAMP: {
        if (!d->queries) return FX_RHI_OK;
        bool first;
        uint32_t query = fx_rhi_timing_write(&d->timing, c->slot, &first);
        /* A set's queries start over at its first mark; marks are never in a pass. */
        if (first) d->vk.cmdResetQueryPool(d->cmd, d->queries, fx_rhi_timing_base(d->timing.at), FX_RHI_MAX_TIMESTAMPS);
        d->vk.cmdWriteTimestamp(d->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, d->queries, query);
        return FX_RHI_OK;
    }
    }
    return FX_RHI_INVALID_ARGUMENT;
}

/* Onto the open recording; handed over every VKR_MAX_LISTS submits so a
 * program that never presents or reads back still gets its work done. */
fx_rhi_result fx_rhi__vk_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    vkr_device *d = impl;
    fx_rhi_result r = fx_rhi__vk_ensure(d);
    if (r) return r;
    reset_bindings(d);
    for (size_t i = 0; i < count && !r; i++) {
        r = run(d, device, &commands[i], passes);
        d->has_work = true;
    }
    if (r) {
        fx_rhi__vk_abandon(d);
        return r;
    }
    return ++d->lists >= VKR_MAX_LISTS ? fx_rhi__vk_finish(d) : FX_RHI_OK;
}
