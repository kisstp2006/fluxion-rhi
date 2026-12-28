/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* A frame's commands, recorded onto the end of the open recording (or into
 * the compute queue's next one): passes as dynamic rendering with their
 * attachments' layouts moved around them in one barrier each side, bindings
 * said at the draw or dispatch that needs them and only when they changed,
 * descriptor sets taken fresh for what changed and bound where the pipeline
 * reads them, indirect commands, barriers; the queues' fences. */
#include "fluxion_rhi_vulkan.h"

void fx_rhi__vk_unbind(vkr_device *d);

static vkr_texture *texture_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_texture_of(device, handle)->native; }
static vkr_surface *surface_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_surface_of(device, handle)->native; }
static vkr_buffer *buffer_native(fx_rhi_device *device, uint64_t handle) { return fx_rhi_buffer_of(device, handle)->native; }

static const VkPipelineBindPoint points[2] = {VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_BIND_POINT_COMPUTE};

/* Inside a pass, a binding is a draw's; outside, a dispatch's. */
static vkr_side *side_now(vkr_device *d) { return &d->sides[d->in_pass ? VKR_DRAWING : VKR_DISPATCHING]; }

static bool same_buffer(const VkDescriptorBufferInfo *a, const VkDescriptorBufferInfo *b) {
    return a->buffer == b->buffer && a->offset == b->offset && a->range == b->range;
}
static bool same_image(const VkDescriptorImageInfo *a, const VkDescriptorImageInfo *b) {
    return a->sampler == b->sampler && a->imageView == b->imageView;
}

/* Nothing in a slot: a white texture, and for storage a descriptor of
 * nothing, or where the device has none the dummy buffer and image. Sets are
 * taken again only where that is not what they say. */
static void no_storage(vkr_device *d, vkr_side *side, uint32_t i) {
    VkDescriptorBufferInfo none = {VK_NULL_HANDLE, 0, VK_WHOLE_SIZE};
    if (!d->nulls) none = (VkDescriptorBufferInfo){d->dummy_buffer->current.buffer, 0, 16};
    side->storage_buffers[i] = NULL;
    if (!same_buffer(&side->storage[i], &none)) side->storage[i] = none, side->dirty |= 1u << VKR_SET_STORAGE;
}
static void no_image(vkr_device *d, vkr_side *side, uint32_t i) {
    VkDescriptorImageInfo blank = {VK_NULL_HANDLE, d->nulls ? VK_NULL_HANDLE : d->dummy_image->view, VK_IMAGE_LAYOUT_GENERAL};
    if (!same_image(&side->images[i], &blank)) side->images[i] = blank, side->dirty |= 1u << VKR_SET_STORAGE;
}
static void no_texture(vkr_device *d, vkr_side *side, uint32_t i) {
    VkDescriptorImageInfo white = {d->dummy_sampler.sampler, d->dummy_texture->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    if (!same_image(&side->textures[i], &white)) side->textures[i] = white, side->dirty |= 1u << VKR_SET_TEXTURES;
}

/* The start of a pass: a draw's textures and storage end with theirs. */
static void empty_side(vkr_device *d, vkr_side *side) {
    for (uint32_t i = 0; i < VKR_TEXTURE_SLOTS; i++) no_texture(d, side, i);
    for (uint32_t i = 0; i < VKR_STORAGE_BUFFERS; i++) no_storage(d, side, i);
    for (uint32_t i = 0; i < VKR_STORAGE_TEXTURES; i++) no_image(d, side, i);
}

/* And of a submit: the uniform buffers and the bindless table too. */
static void reset_side(vkr_device *d, vkr_side *side) {
    side->pipeline = NULL, side->pipeline_dirty = false;
    side->sets[VKR_SET_BINDLESS] = VK_NULL_HANDLE;
    VkDeviceSize most = d->uniform_range < FX_RHI_MAX_UNIFORM_RANGE ? d->uniform_range : FX_RHI_MAX_UNIFORM_RANGE;
    VkDescriptorBufferInfo none = {d->dummy_buffer->current.buffer, 0, most};
    for (uint32_t i = 0; i < VKR_UNIFORM_SLOTS; i++) {
        side->uniform_buffers[i] = NULL;
        if (!same_buffer(&side->uniforms[i], &none)) side->uniforms[i] = none, side->dirty |= 1u << VKR_SET_UNIFORMS;
    }
    empty_side(d, side);
}

static void reset_bindings(vkr_device *d) {
    reset_side(d, &d->sides[VKR_DRAWING]);
    reset_side(d, &d->sides[VKR_DISPATCHING]);
}

/* The recording was handed over mid-submit: the next one uses what is bound
 * too. */
static fx_rhi_result restart(vkr_device *d) {
    fx_rhi_result r = fx_rhi__vk_finish(d);
    if (!r) r = fx_rhi__vk_record(d);
    for (uint32_t which = 0; which < 2 && !r; which++) {
        vkr_side *side = &d->sides[which];
        for (uint32_t i = 0; i < VKR_UNIFORM_SLOTS; i++)
            if (side->uniform_buffers[i]) vkr_use(d, &side->uniform_buffers[i]->current);
        for (uint32_t i = 0; i < VKR_STORAGE_BUFFERS; i++)
            if (side->storage_buffers[i]) vkr_use(d, &side->storage_buffers[i]->current);
    }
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
            attach(d, &b, t->image, range, t->layout, c->imageLayout, discard && !t->volume);
            d->pass_colors[i] = t->vk_format, samples = t->samples;
            w = fx_rhi_mip_extent(t->width, a->mip_level), h = fx_rhi_mip_extent(t->height, a->mip_level);
            if (a->resolve_texture.bits) {
                vkr_texture *into = texture_native(device, a->resolve_texture.bits);
                if ((r = fx_rhi__vk_target_view(d, into, 0, 0, &c->resolveImageView))) return r;
                attach(d, &b, into->image, vkr_range(into->aspect, 0, 1, 0, 1), into->layout, c->imageLayout, true);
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
        attach(d, &b, t->image, vkr_range(t->aspect, a->mip_level, 1, a->layer, 1), t->layout, depth.imageLayout, a->load != FX_RHI_LOAD_KEEP);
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
    d->sides[VKR_DRAWING].pipeline = NULL, d->sides[VKR_DRAWING].pipeline_dirty = false;
    empty_side(d, &d->sides[VKR_DRAWING]);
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

/* Every outside texture back where it came in, wherever a barrier of this
 * submit left it: the end of every submit on the graphics queue, and of one
 * given up. */
void fx_rhi__vk_hand_back(vkr_device *d) {
    vkr_barriers b = {0};
    for (uint32_t i = 0; i < d->outside_count; i++) {
        vkr_texture *t = d->outside[i];
        if (t->layout == t->rest) continue;
        if (b.count == VKR_MOVES) fx_rhi__vk_barrier(d, &b);
        fx_rhi__vk_move(&b, t->image, vkr_range(t->aspect, 0, 1, 0, t->layers), t->layout, t->rest, false);
        t->layout = t->rest;
    }
    fx_rhi__vk_barrier(d, &b);
}

/* ---- Bindings ----------------------------------------------------------- */

static void set_pipeline(vkr_device *d, vkr_pipeline *p) {
    vkr_side *side = side_now(d);
    if (side->pipeline != p) side->pipeline = p, side->pipeline_dirty = true;
}

static void set_vertex_buffer(vkr_device *d, vkr_buffer *b, uint32_t slot, VkDeviceSize offset) {
    vkr_use(d, &b->current);
    if (d->vertex_buffers[slot] == b->current.buffer && d->vertex_offsets[slot] == offset) return;
    d->vertex_buffers[slot] = b->current.buffer, d->vertex_offsets[slot] = offset;
    if (slot < d->vertex_low) d->vertex_low = slot;
    if (slot + 1 > d->vertex_high) d->vertex_high = slot + 1;
}

static void set_index_buffer(vkr_device *d, vkr_buffer *b, uint32_t format) {
    vkr_use(d, &b->current);
    VkIndexType type = format == FX_RHI_INDEX_U16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    if (d->index_buffer == b->current.buffer && d->index_type == type) return;
    d->index_buffer = b->current.buffer, d->index_type = type, d->index_dirty = true;
}

/* offset and size 0: all of it; never more than one binding reads. */
static fx_rhi_result set_buffer(vkr_device *d, vkr_buffer *b, const fx_rhi_command *c, bool storage) {
    if (c->slot >= (storage ? VKR_STORAGE_BUFFERS : VKR_UNIFORM_SLOTS)) return FX_RHI_UNSUPPORTED;
    vkr_side *side = side_now(d);
    vkr_use(d, &b->current);
    VkDeviceSize range = c->u.range.size ? c->u.range.size : b->size - c->u.range.offset, most = storage ? d->storage_range : d->uniform_range;
    VkDescriptorBufferInfo info = {b->current.buffer, c->u.range.offset, range < most ? range : most};
    VkDescriptorBufferInfo *said = storage ? &side->storage[c->slot] : &side->uniforms[c->slot];
    if (storage) side->storage_buffers[c->slot] = b;
    else side->uniform_buffers[c->slot] = b;
    if (!same_buffer(said, &info)) *said = info, side->dirty |= 1u << (storage ? VKR_SET_STORAGE : VKR_SET_UNIFORMS);
    return FX_RHI_OK;
}

static void set_texture(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    vkr_side *side = side_now(d);
    const vkr_texture *t = texture_native(device, c->handle);
    const vkr_sampler *s = fx_rhi_sampler_of(device, c->sampler);
    VkDescriptorImageInfo info = {s->sampler, t->read_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    if (!same_image(&side->textures[c->slot], &info)) side->textures[c->slot] = info, side->dirty |= 1u << VKR_SET_TEXTURES;
}

static fx_rhi_result set_storage_texture(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    if (c->slot >= VKR_STORAGE_TEXTURES) return FX_RHI_UNSUPPORTED;
    vkr_side *side = side_now(d);
    VkDescriptorImageInfo info = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_GENERAL};
    fx_rhi_result r = fx_rhi__vk_storage_view(d, texture_native(device, c->handle), c->u.level.mip, &info.imageView);
    if (r) return r;
    if (!same_image(&side->images[c->slot], &info)) side->images[c->slot] = info, side->dirty |= 1u << VKR_SET_STORAGE;
    return FX_RHI_OK;
}

static void set_bindless(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    vkr_side *side = side_now(d);
    VkDescriptorSet set = ((vkr_bindless *)fx_rhi_bindless_of(device, c->handle)->native)->set;
    if (side->sets[VKR_SET_BINDLESS] != set) side->sets[VKR_SET_BINDLESS] = set, side->dirty |= 1u << VKR_SET_BINDLESS;
}

/* A set from the recording slot's pools, another pool after one that is full. */
static fx_rhi_result take_set(vkr_device *d, VkDescriptorSetLayout layout, VkDescriptorSet *out) {
    vkr_slot *s = d->slot;
    for (;;) {
        if (s->pool_at == s->pool_count) {
            if (s->pool_count == s->pool_capacity) {
                uint32_t capacity = s->pool_capacity ? s->pool_capacity * 2 : 4;
                VkDescriptorPool *grown = realloc(s->pools, capacity * sizeof *grown);
                if (!grown) return FX_RHI_OUT_OF_MEMORY;
                s->pools = grown, s->pool_capacity = capacity;
            }
            VkDescriptorPoolSize sizes[4] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VKR_UNIFORM_SLOTS * VKR_SETS_PER_POOL},
                                             {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VKR_TEXTURE_SLOTS * VKR_SETS_PER_POOL},
                                             {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VKR_STORAGE_BUFFERS * VKR_SETS_PER_POOL},
                                             {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VKR_STORAGE_TEXTURES * VKR_SETS_PER_POOL}};
            VkDescriptorPoolCreateInfo pi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, VKR_SETS_PER_POOL, 4, sizes};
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

/* A fresh set of each kind that changed and the pipeline reads, written
 * whole (a write runs on into the bindings after its first), and each run
 * of them bound in one call. A set the pipeline does not read stays as it
 * is, to be said when one does. */
static fx_rhi_result flush_sets(vkr_device *d, uint32_t which) {
    vkr_side *side = &d->sides[which];
    uint32_t wanted = side->dirty & side->pipeline->sets;
    if (!side->sets[VKR_SET_BINDLESS]) wanted &= ~(1u << VKR_SET_BINDLESS);
    if (!wanted) return FX_RHI_OK;
    VkWriteDescriptorSet writes[VKR_SETS];
    uint32_t n = 0;
    fx_rhi_result r;
    for (uint32_t set = 0; set < VKR_SET_BINDLESS; set++) {
        if (!(wanted >> set & 1)) continue;
        if ((r = take_set(d, d->layouts[set], &side->sets[set]))) return r;
        VkDescriptorSet to = side->sets[set];
        if (set == VKR_SET_UNIFORMS)
            writes[n++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, to, 0, 0, VKR_UNIFORM_SLOTS, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                                 NULL, side->uniforms, NULL};
        else if (set == VKR_SET_TEXTURES)
            writes[n++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, to, 0, 0, VKR_TEXTURE_SLOTS, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                 side->textures, NULL, NULL};
        else {
            writes[n++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, to, 0, 0, VKR_STORAGE_BUFFERS, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                                 NULL, side->storage, NULL};
            writes[n++] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, to, VKR_STORAGE_BUFFERS, 0, VKR_STORAGE_TEXTURES,
                                                 VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, side->images, NULL, NULL};
        }
    }
    if (n) d->vk.updateDescriptorSets(d->device, n, writes, 0, NULL);
    for (uint32_t set = 0; set < VKR_SETS;) {
        if (!(wanted >> set & 1)) {
            set++;
            continue;
        }
        uint32_t end = set;
        while (end < VKR_SETS && wanted >> end & 1) end++;
        d->vk.cmdBindDescriptorSets(d->cmd, points[which], d->layout, set, end - set, side->sets + set, 0, NULL);
        set = end;
    }
    side->dirty &= ~wanted;
    return FX_RHI_OK;
}

/* The pipeline bound where it is bound: a draw's made for this pass's first
 * format. */
static fx_rhi_result bind_pipeline(vkr_device *d, uint32_t which) {
    vkr_side *side = &d->sides[which];
    if (!side->pipeline_dirty) return FX_RHI_OK;
    VkPipeline p = side->pipeline->variants[0].pipeline;
    fx_rhi_result r;
    if (which == VKR_DRAWING && (r = fx_rhi__vk_pipeline_for(d, side->pipeline, d->pass_color_count ? d->pass_colors[0] : VK_FORMAT_UNDEFINED, &p))) return r;
    if (p != d->bound[which]) d->vk.cmdBindPipeline(d->cmd, points[which], p), d->bound[which] = p;
    side->pipeline_dirty = false;
    return FX_RHI_OK;
}

/* The pipeline, the run of vertex slots changed (a gap reads the dummy
 * buffer), the index buffer, the sets. Meshlets read no vertices. */
static FX_NOINLINE fx_rhi_result prepare_draw_changed(vkr_device *d) {
    fx_rhi_result r = bind_pipeline(d, VKR_DRAWING);
    if (r) return r;
    if (!d->sides[VKR_DRAWING].pipeline->mesh) {
        if (d->vertex_low < d->vertex_high) {
            VkBuffer buffers[VKR_VERTEX_SLOTS];
            for (uint32_t i = d->vertex_low; i < d->vertex_high; i++)
                buffers[i] = d->vertex_buffers[i] ? d->vertex_buffers[i] : d->dummy_buffer->current.buffer;
            d->vk.cmdBindVertexBuffers(d->cmd, d->vertex_low, d->vertex_high - d->vertex_low, buffers + d->vertex_low, d->vertex_offsets + d->vertex_low);
            d->vertex_low = VKR_VERTEX_SLOTS, d->vertex_high = 0;
        }
        if (d->index_dirty) d->vk.cmdBindIndexBuffer(d->cmd, d->index_buffer, 0, d->index_type), d->index_dirty = false;
    }
    return flush_sets(d, VKR_DRAWING);
}

/* What a draw binds before it, looked at in line: for most, nothing has
 * changed since the last. */
static FX_ALWAYS_INLINE fx_rhi_result prepare_draw(vkr_device *d) {
    const vkr_side *side = &d->sides[VKR_DRAWING];
    uint32_t sets = side->pipeline->sets;
    if (!side->sets[VKR_SET_BINDLESS]) sets &= ~(1u << VKR_SET_BINDLESS);
    bool unchanged = !side->pipeline_dirty && !(side->dirty & sets) && d->vertex_low >= d->vertex_high && !d->index_dirty;
    return FX_LIKELY(unchanged) ? FX_RHI_OK : prepare_draw_changed(d);
}

static fx_rhi_result prepare_dispatch(vkr_device *d) {
    fx_rhi_result r = bind_pipeline(d, VKR_DISPATCHING);
    return r ? r : flush_sets(d, VKR_DISPATCHING);
}

/* ---- Indirect ----------------------------------------------------------- */

/* As many commands as draw_count, or as the count buffer says up to it,
 * stride bytes apart (one command's size at least). */
static fx_rhi_result run_indirect(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c, uint32_t size) {
    vkr_buffer *arguments = buffer_native(device, c->handle);
    vkr_buffer *count = c->u.indirect.count_buffer ? buffer_native(device, c->u.indirect.count_buffer) : NULL;
    vkr_use(d, &arguments->current);
    if (count) vkr_use(d, &count->current);
    fx_rhi_result r = c->kind == FX_RHI_CMD_DISPATCH_INDIRECT ? prepare_dispatch(d) : prepare_draw(d);
    if (r) return r;
    VkBuffer from = arguments->current.buffer, counted = count ? count->current.buffer : VK_NULL_HANDLE;
    VkDeviceSize offset = c->u.indirect.offset, count_offset = c->u.indirect.count_offset;
    uint32_t most = c->u.indirect.draw_count, stride = c->u.indirect.stride > size ? c->u.indirect.stride : size;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_DRAW_INDIRECT:
        if (count) d->more.drawIndirectCount(d->cmd, from, offset, counted, count_offset, most, stride);
        else d->vk.cmdDrawIndirect(d->cmd, from, offset, most, stride);
        break;
    case FX_RHI_CMD_DRAW_INDEXED_INDIRECT:
        if (count) d->more.drawIndexedIndirectCount(d->cmd, from, offset, counted, count_offset, most, stride);
        else d->vk.cmdDrawIndexedIndirect(d->cmd, from, offset, most, stride);
        break;
    case FX_RHI_CMD_DRAW_MESH_INDIRECT:
        if (count) d->more.drawMeshTasksIndirectCount(d->cmd, from, offset, counted, count_offset, most, stride);
        else d->more.drawMeshTasksIndirect(d->cmd, from, offset, most, stride);
        break;
    default: d->vk.cmdDispatchIndirect(d->cmd, from, offset); break;
    }
    return FX_RHI_OK;
}

/* ---- Barriers ----------------------------------------------------------- */

/* The dispatches' slots that hold a barrier's resource for what it is no
 * longer open to, let go of as the core did. */
static void let_go(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    vkr_side *side = &d->sides[VKR_DISPATCHING];
    if (c->slot == FX_RHI_BARRIER_BUFFER) {
        const vkr_buffer *b = buffer_native(device, c->handle);
        for (uint32_t i = 0; i < VKR_STORAGE_BUFFERS && c->u.barrier.after == FX_RHI_ACCESS_READ; i++)
            if (side->storage_buffers[i] == b) no_storage(d, side, i);
        return;
    }
    const vkr_texture *t = texture_native(device, c->handle);
    if (c->u.barrier.after == FX_RHI_ACCESS_STORAGE) {
        for (uint32_t i = 0; i < VKR_TEXTURE_SLOTS; i++)
            if (side->textures[i].imageView == t->read_view) no_texture(d, side, i);
        return;
    }
    for (uint32_t i = 0; i < VKR_STORAGE_TEXTURES; i++)
        for (uint32_t mip = 0; mip < t->mip_levels; mip++)
            if (side->images[i].imageView == t->storage_views[mip]) no_image(d, side, i);
}

/* Between reading and storage, on the queue being recorded: a storage write
 * seen by what reads or writes after, or a read done before shaders write.
 * A texture's layout moves with it, between where shaders read it and the
 * general layout; it waits in the new one, an outside one until its submit
 * ends. An outside one opened to storage from where a pass draws was last
 * written there, by the pass: the move waits for that write. */
static void barrier(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    const vkr_masks *m = &d->masks[d->list_queue];
    bool from_storage = c->slot == FX_RHI_BARRIER_ALL || c->u.barrier.before == FX_RHI_ACCESS_STORAGE, to_storage = c->u.barrier.after == FX_RHI_ACCESS_STORAGE;
    VkPipelineStageFlags src = from_storage ? m->shaders : m->reads, dst = to_storage ? m->shaders : m->reads;
    VkAccessFlags src_access = from_storage ? VK_ACCESS_SHADER_WRITE_BIT : 0;
    VkAccessFlags dst_access = to_storage ? VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT : m->read_access;
    if (c->slot == FX_RHI_BARRIER_ALL) dst = m->reads | m->shaders, dst_access = m->read_access | VK_ACCESS_SHADER_WRITE_BIT;
    else let_go(d, device, c);
    if (c->slot != FX_RHI_BARRIER_TEXTURE || from_storage == to_storage) {
        fx_rhi__vk_memory_barrier(d, src, src_access, dst, dst_access);
        return;
    }
    vkr_texture *t = texture_native(device, c->handle);
    if (!from_storage && t->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        vkr_layout_use last = fx_rhi__vk_use_of(t->layout);
        src = last.stages, src_access = last.writes;
    }
    VkImageLayout to = to_storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier move = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, NULL, src_access, dst_access, t->layout, to, VK_QUEUE_FAMILY_IGNORED,
                                 VK_QUEUE_FAMILY_IGNORED, t->image, vkr_range(t->aspect, 0, t->mip_levels, 0, t->layers)};
    d->vk.cmdPipelineBarrier(d->cmd, src, dst, 0, 0, NULL, 0, NULL, 1, &move);
    t->layout = to;
    if (!t->outside) t->rest = to;
}

/* ---- Upscaling ---------------------------------------------------------- */

/* Room for one more upscale of a history: each in a recording of its own,
 * so the GPU has the ones before while this one is recorded, and the oldest
 * the library still bears unfinished waited for. */
static fx_rhi_result keep_near(vkr_device *d, const fx_rhi__ffx_history *h) {
    if (!h) return FX_RHI_OK;
    uint64_t latest = h->serials[(h->next + FX_RHI__FFX_AHEAD - 1) % FX_RHI__FFX_AHEAD];
    fx_rhi_result r = latest == vkr_serial(d) ? restart(d) : FX_RHI_OK;
    return r ? r : fx_rhi__vk_wait_for(d, h->serials[h->next]);
}

/* AMD's library records into the open recording with pipelines and sets of
 * its own, colour, depth and motion where shaders read them and the output
 * in the general layout, as they wait; it leaves them there again. What was
 * written before is made visible to it, and what it writes to what comes
 * after; then every pipeline and set is bound again. A history made for other
 * sizes or flags goes once the GPU is done with what was submitted. */
static fx_rhi_result upscale(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c) {
    const fx_rhi_upscale_desc *u = fx_rhi_upscale_of(device, c->slot);
    if (!u || !d->upscaler || d->list_queue != VKR_GRAPHICS) return FX_RHI_UNSUPPORTED;
    vkr_texture *textures[FX_RHI__FFX_IMAGES] = {texture_native(device, u->color.bits), texture_native(device, u->depth.bits),
                                                 texture_native(device, u->motion.bits), texture_native(device, u->output.bits)};
    fx_rhi__ffx_image images[FX_RHI__FFX_IMAGES];
    for (uint32_t i = 0; i < FX_RHI__FFX_IMAGES; i++) {
        vkr_texture *t = textures[i];
        VkImageLayout wanted = i == FX_RHI__FFX_OUTPUT ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        if (t->layout != wanted) return FX_RHI_UNSUPPORTED;
        images[i] = (fx_rhi__ffx_image){(void *)t->image, t->format, t->width, t->height};
    }
    vkr_texture *output = textures[FX_RHI__FFX_OUTPUT];
    fx_rhi_result r = keep_near(d, output->history);
    if (r) return r;
    if (!fx_rhi__ffx_fits(output->history, u, images)) {
        if (!fx_rhi__vk_wait_idle(d)) return FX_RHI_DEVICE_LOST;
        fx_rhi__ffx_forget(d->upscaler, output->history);
        output->history = NULL;
    }
    const VkAccessFlags written = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    fx_rhi__vk_memory_barrier(d, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, written, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    fx_rhi__ffx_device told = {(void *)d->device, (void *)d->physical, (void (*(*)(void *, const char *))(void))d->in.getDeviceProcAddr};
    r = fx_rhi__ffx_upscale(d->upscaler, &told, &output->history, (void *)d->cmd, u, images);
    if (output->history) {
        fx_rhi__ffx_history *h = output->history;
        h->serials[h->next] = vkr_serial(d);
        h->next = (h->next + 1) % FX_RHI__FFX_AHEAD;
    }
    fx_rhi__vk_memory_barrier(d, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    for (uint32_t which = 0; which < 2; which++) {
        vkr_side *side = &d->sides[which];
        d->bound[which] = VK_NULL_HANDLE;
        side->pipeline_dirty = side->pipeline != NULL;
        side->dirty = VKR_ALL_SETS;
    }
    return r;
}

/* ---- Submit ------------------------------------------------------------- */

static fx_rhi_result run(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *c, const fx_rhi_pass_desc *passes) {
    fx_rhi_result r;
    switch ((fx_rhi_command_kind)c->kind) {
    case FX_RHI_CMD_BEGIN_PASS: return begin_pass(d, device, &passes[c->slot]);
    case FX_RHI_CMD_END_PASS: fx_rhi__vk_end_pass(d); return FX_RHI_OK;
    case FX_RHI_CMD_SET_PIPELINE: set_pipeline(d, fx_rhi_pipeline_of(device, c->handle)->native); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VIEWPORT: set_viewport(d, &c->u.viewport); return FX_RHI_OK;
    case FX_RHI_CMD_SET_SCISSOR: set_scissor(d, c->slot ? &c->u.scissor : NULL); return FX_RHI_OK;
    case FX_RHI_CMD_SET_VERTEX_BUFFER:
        if (c->slot >= VKR_VERTEX_SLOTS) return FX_RHI_UNSUPPORTED;
        set_vertex_buffer(d, buffer_native(device, c->handle), c->slot, c->u.range.offset);
        return FX_RHI_OK;
    case FX_RHI_CMD_SET_INDEX_BUFFER: set_index_buffer(d, buffer_native(device, c->handle), c->slot); return FX_RHI_OK;
    case FX_RHI_CMD_SET_UNIFORM_BUFFER: return set_buffer(d, buffer_native(device, c->handle), c, false);
    case FX_RHI_CMD_SET_STORAGE_BUFFER: return set_buffer(d, buffer_native(device, c->handle), c, true);
    case FX_RHI_CMD_SET_TEXTURE: set_texture(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_SET_STORAGE_TEXTURE: return set_storage_texture(d, device, c);
    case FX_RHI_CMD_SET_BINDLESS: set_bindless(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_DRAW:
        if ((r = prepare_draw(d))) return r;
        d->vk.cmdDraw(d->cmd, c->u.draw.count, c->u.draw.instances, c->u.draw.first, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_INDEXED:
        if ((r = prepare_draw(d))) return r;
        d->vk.cmdDrawIndexed(d->cmd, c->u.draw.count, c->u.draw.instances, c->u.draw.first, c->u.draw.base_vertex, 0);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_INDIRECT: return run_indirect(d, device, c, sizeof(fx_rhi_draw_arguments));
    case FX_RHI_CMD_DRAW_INDEXED_INDIRECT: return run_indirect(d, device, c, sizeof(fx_rhi_draw_indexed_arguments));
    case FX_RHI_CMD_DRAW_MESH:
        if ((r = prepare_draw(d))) return r;
        d->more.drawMeshTasks(d->cmd, c->u.groups.x, c->u.groups.y, c->u.groups.z);
        return FX_RHI_OK;
    case FX_RHI_CMD_DRAW_MESH_INDIRECT: return run_indirect(d, device, c, sizeof(fx_rhi_dispatch_arguments));
    case FX_RHI_CMD_DISPATCH:
        if ((r = prepare_dispatch(d))) return r;
        d->vk.cmdDispatch(d->cmd, c->u.groups.x, c->u.groups.y, c->u.groups.z);
        return FX_RHI_OK;
    case FX_RHI_CMD_DISPATCH_INDIRECT: return run_indirect(d, device, c, sizeof(fx_rhi_dispatch_arguments));
    case FX_RHI_CMD_BARRIER: barrier(d, device, c); return FX_RHI_OK;
    case FX_RHI_CMD_GENERATE_MIPS: fx_rhi__vk_generate_mips(d, texture_native(device, c->handle)); return FX_RHI_OK;
    case FX_RHI_CMD_UPSCALE: return upscale(d, device, c);
    case FX_RHI_CMD_BUILD_RAY_MESH:
        return fx_rhi__vk_build_ray_mesh(d, fx_rhi_ray_mesh_of(device, c->handle)->native, buffer_native(device, c->sampler),
                                         buffer_native(device, c->u.ray_mesh.index_buffer), c);
    case FX_RHI_CMD_COMPACT_RAY_MESH: return fx_rhi__vk_compact_ray_mesh(d, fx_rhi_ray_mesh_of(device, c->handle)->native);
    case FX_RHI_CMD_BUILD_RAY_SCENE:
        return fx_rhi__vk_build_ray_scene(d, fx_rhi_ray_scene_of(device, c->handle)->native,
                                          c->u.ray_instances.count ? buffer_native(device, c->sampler) : NULL, c);
    case FX_RHI_CMD_SET_RAY_SCENE: return FX_RHI_UNSUPPORTED; /* the caps say no shader traces: the core refused it */
    case FX_RHI_CMD_NAME: return FX_RHI_OK;
    case FX_RHI_CMD_TIMESTAMP: {
        /* The marks are the graphics queue's: its clock is the one they read. */
        if (!d->queries || d->list_queue != VKR_GRAPHICS) return FX_RHI_OK;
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

/* Onto the open recording, what the ray meshes it built need asked and the
 * outside textures handed back after it; handed over every VKR_MAX_LISTS
 * submits so a program that never presents or reads back still gets its work
 * done. */
fx_rhi_result fx_rhi__vk_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes) {
    vkr_device *d = impl;
    fx_rhi_result r = fx_rhi__vk_ensure(d);
    if (r) return r;
    reset_bindings(d);
    for (size_t i = 0; i < count && !r; i++) {
        if ((r = run(d, device, &commands[i], passes))) fx_rhi_stopped_at(device, i);
        d->has_work = true;
    }
    if (r) {
        fx_rhi__vk_abandon(d);
        return r;
    }
    fx_rhi__vk_ask_sizes(d);
    fx_rhi__vk_hand_back(d);
    return ++d->lists >= VKR_MAX_LISTS ? fx_rhi__vk_finish(d) : FX_RHI_OK;
}

/* Recorded into the compute queue's next slot and handed over at once,
 * whatever happened, so its timeline counts every slot; behind the graphics
 * queue's value where there is one, and behind the recording that last
 * copied into a buffer, handed over first where it is the open one. The
 * open recording's bindings are put back as they were. */
static fx_rhi_result submit_compute(vkr_device *d, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, uint64_t wait_value,
                                    uint64_t *done) {
    vkr_compute *q = &d->compute;
    fx_rhi_result r = d->recording && d->uploaded > d->submitted ? fx_rhi__vk_finish(d) : FX_RHI_OK;
    if (r) return r;
    fx_rhi__vk_poll(d);
    if (d->uploaded > wait_value && d->uploaded > d->completed) wait_value = d->uploaded;
    q->at = (q->at + 1) % VKR_SLOTS;
    vkr_slot *s = &q->slots[q->at];
    if ((r = fx_rhi__vk_wait_compute(d, s->serial))) return r;
    for (uint32_t i = 0; i < s->pool_count; i++) d->vk.resetDescriptorPool(d->device, s->pools[i], 0);
    s->pool_at = 0;
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL};
    if ((r = fx_rhi__vk_result(d->vk.beginCommandBuffer(s->cmd, &begin)))) return r;
    vkr_side kept[2];
    memcpy(kept, d->sides, sizeof kept);
    VkPipeline kept_bound[2] = {d->bound[0], d->bound[1]};
    VkCommandBuffer kept_cmd = d->cmd;
    vkr_slot *kept_slot = d->slot;
    d->cmd = s->cmd, d->slot = s, d->list_queue = VKR_COMPUTE;
    reset_bindings(d);
    fx_rhi__vk_unbind(d);
    for (size_t i = 0; i < count && !r; i++)
        if ((r = run(d, device, &commands[i], NULL))) fx_rhi_stopped_at(device, i);
    memcpy(d->sides, kept, sizeof kept);
    d->bound[0] = kept_bound[0], d->bound[1] = kept_bound[1];
    d->cmd = kept_cmd, d->slot = kept_slot, d->list_queue = VKR_GRAPHICS;
    VkResult vr = d->vk.endCommandBuffer(s->cmd);
    if (vr) return fx_rhi__vk_refused(d, vr);
    uint64_t value = q->submitted + 1;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    uint32_t waits = wait_value > d->completed;
    VkTimelineSemaphoreSubmitInfo values = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, NULL, waits, &wait_value, 1, &value};
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO, &values, waits, &d->timeline, &stage, 1, &s->cmd, 1, &q->timeline};
    if ((vr = d->vk.queueSubmit(q->queue, 1, &submit, VK_NULL_HANDLE))) return fx_rhi__vk_refused(d, vr);
    s->serial = *done = q->submitted = value;
    return r;
}

/* On the graphics queue: what is recorded so far goes ahead of a wait for
 * the compute queue, this list behind it (every part of it, should an
 * acquire hand it over part-way); handed over, so its value is counted. */
fx_rhi_result fx_rhi__vk_submit_to(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes,
                                   fx_rhi_queue queue, fx_rhi_queue wait_queue, uint64_t wait_value, uint64_t *done) {
    vkr_device *d = impl;
    if (queue == FX_RHI_QUEUE_COMPUTE) return submit_compute(d, device, commands, count, wait_queue == FX_RHI_QUEUE_GRAPHICS ? wait_value : 0, done);
    fx_rhi_result r;
    if (wait_value && wait_queue == FX_RHI_QUEUE_COMPUTE) {
        if ((r = fx_rhi__vk_flush(d))) return r;
        d->wait_compute = wait_value;
    }
    r = fx_rhi__vk_submit(d, device, commands, count, passes);
    if (!r) r = fx_rhi__vk_flush(d);
    d->wait_compute = 0;
    *done = d->submitted;
    return r;
}

bool fx_rhi__vk_fence_reached(void *impl, fx_rhi_queue queue, uint64_t value) {
    vkr_device *d = impl;
    if (value > (queue == FX_RHI_QUEUE_COMPUTE ? d->compute.completed : d->completed)) fx_rhi__vk_poll(d);
    return value <= (queue == FX_RHI_QUEUE_COMPUTE ? d->compute.completed : d->completed);
}

/* A value no submission signals is never reached: refused rather than waited for. */
fx_rhi_result fx_rhi__vk_wait_fence(void *impl, fx_rhi_queue queue, uint64_t value) {
    vkr_device *d = impl;
    if (queue == FX_RHI_QUEUE_COMPUTE) return value > d->compute.submitted ? FX_RHI_INVALID_ARGUMENT : fx_rhi__vk_wait_compute(d, value);
    return value > d->submitted ? FX_RHI_INVALID_ARGUMENT : fx_rhi__vk_wait_for(d, value);
}
