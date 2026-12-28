/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The frame's list: recorded here and in place (fluxion_rhi.h), checked by
 * fx_rhi__validate, handed to the backend by submit. */
#include "fluxion_rhi_internal.h"

#include <string.h>

/* Room for at least more commands past count; false out of memory. */
static FX_NOINLINE bool reserve(fx_rhi_device *device, size_t more) {
    fx_rhi_list *list = &device->list;
    if (list->capacity - list->count >= more) return true;
    size_t capacity = list->capacity ? list->capacity * 2 : 256;
    while (capacity - list->count < more) capacity *= 2;
    fx_rhi_command *commands = realloc(list->commands, capacity * sizeof *commands);
    if (!commands) return device->out_of_memory = true, false;
    list->commands = commands;
    list->capacity = capacity;
    return true;
}

fx_rhi_command *fx_rhi_grow_list(fx_rhi_device *device) {
    if (!reserve(device, 1)) return &device->scratch;
    return &device->list.commands[device->list.count++];
}

/* A pass is copied beside the list, and its command says where. */
static void push_pass(fx_rhi_device *device, const fx_rhi_pass_desc *pass) {
    if (device->pass_count == device->pass_capacity) {
        uint32_t capacity = device->pass_capacity ? device->pass_capacity * 2 : 8;
        fx_rhi_pass_desc *passes = realloc(device->passes, capacity * sizeof *passes);
        if (!passes) {
            device->out_of_memory = true;
            return;
        }
        device->passes = passes;
        device->pass_capacity = capacity;
    }
    fx_rhi__push(device, FX_RHI_CMD_BEGIN_PASS, device->pass_count);
    device->passes[device->pass_count++] = *pass;
}

/* So is an upscale's description. */
static void push_upscale(fx_rhi_device *device, const fx_rhi_upscale_desc *desc) {
    if (device->upscale_count == device->upscale_capacity) {
        uint32_t capacity = device->upscale_capacity ? device->upscale_capacity * 2 : 2;
        fx_rhi_upscale_desc *upscales = realloc(device->upscales, capacity * sizeof *upscales);
        if (!upscales) {
            device->out_of_memory = true;
            return;
        }
        device->upscales = upscales;
        device->upscale_capacity = capacity;
    }
    fx_rhi__push(device, FX_RHI_CMD_UPSCALE, device->upscale_count);
    device->upscales[device->upscale_count++] = *desc;
}

const fx_rhi_upscale_desc *fx_rhi_upscale_of(fx_rhi_device *device, uint32_t slot) { return slot < device->upscale_count ? &device->upscales[slot] : NULL; }

void fx_rhi_begin(fx_rhi_device *device) {
    device->list.count = 0;
    device->pass_count = device->upscale_count = 0;
    device->out_of_memory = false;
}

/* Copied in runs between the passes and upscales, the room made once. */
void fx_rhi_record(fx_rhi_device *device, const fx_rhi_command *commands, size_t count) {
    if (!reserve(device, count)) return;
    for (size_t i = 0; i < count;) {
        size_t run = i;
        while (run < count && commands[run].kind != FX_RHI_CMD_BEGIN_PASS && commands[run].kind != FX_RHI_CMD_UPSCALE) run++;
        memcpy(device->list.commands + device->list.count, commands + i, (run - i) * sizeof *commands);
        device->list.count += run - i;
        if (run < count && commands[run].kind == FX_RHI_CMD_BEGIN_PASS) push_pass(device, commands[run].u.pass);
        else if (run < count) push_upscale(device, commands[run].u.upscale);
        i = run + 1;
    }
}

/* The exported calls, for other languages: the inline ones, out of line. */
void fx_rhi_cmd_begin_pass(fx_rhi_device *device, const fx_rhi_pass_desc *pass) { push_pass(device, pass); }
void fx_rhi_cmd_upscale(fx_rhi_device *device, const fx_rhi_upscale_desc *desc) { push_upscale(device, desc); }
void fx_rhi_cmd_name(fx_rhi_device *device, const char *name) {
    size_t size = strlen(name);
    if (size > FX_RHI_MAX_NAME)
        for (size = FX_RHI_MAX_NAME; size && ((uint8_t)name[size] & 0xC0) == 0x80;) size--; /* not in the middle of a letter */
    fx_rhi_command *c = fx_rhi__push(device, FX_RHI_CMD_NAME, (uint32_t)size);
    memcpy((char *)c + offsetof(fx_rhi_command, handle), name, size);
}
void (fx_rhi_cmd_end_pass)(fx_rhi_device *device) { fx_rhi__cmd_end_pass(device); }
void (fx_rhi_cmd_set_pipeline)(fx_rhi_device *device, fx_rhi_pipeline pipeline) { fx_rhi__cmd_set_pipeline(device, pipeline); }
void (fx_rhi_cmd_set_viewport)(fx_rhi_device *device, fx_rhi_viewport viewport) { fx_rhi__cmd_set_viewport(device, viewport); }
void (fx_rhi_cmd_set_scissor)(fx_rhi_device *device, const fx_rhi_rect *rect) { fx_rhi__cmd_set_scissor(device, rect); }
void (fx_rhi_cmd_set_vertex_buffer)(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset) {
    fx_rhi__cmd_set_vertex_buffer(device, slot, buffer, offset);
}
void (fx_rhi_cmd_set_index_buffer)(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_index_format format) {
    fx_rhi__cmd_set_index_buffer(device, buffer, format);
}
void (fx_rhi_cmd_set_uniform_buffer)(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size) {
    fx_rhi__cmd_set_uniform_buffer(device, slot, buffer, offset, size);
}
void (fx_rhi_cmd_set_texture)(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, fx_rhi_sampler sampler) {
    fx_rhi__cmd_set_texture(device, slot, texture, sampler);
}
void (fx_rhi_cmd_draw)(fx_rhi_device *device, uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex) {
    fx_rhi__cmd_draw(device, vertex_count, instance_count, first_vertex);
}
void (fx_rhi_cmd_draw_indexed)(fx_rhi_device *device, uint32_t index_count, uint32_t instance_count, uint32_t first_index, int32_t base_vertex) {
    fx_rhi__cmd_draw_indexed(device, index_count, instance_count, first_index, base_vertex);
}
void (fx_rhi_cmd_generate_mips)(fx_rhi_device *device, fx_rhi_texture texture) { fx_rhi__cmd_generate_mips(device, texture); }
void (fx_rhi_cmd_timestamp)(fx_rhi_device *device, uint32_t mark) { fx_rhi__cmd_timestamp(device, mark); }
void (fx_rhi_cmd_set_storage_buffer)(fx_rhi_device *device, uint32_t slot, fx_rhi_buffer buffer, uint32_t offset, uint32_t size) {
    fx_rhi__cmd_set_storage_buffer(device, slot, buffer, offset, size);
}
void (fx_rhi_cmd_set_storage_texture)(fx_rhi_device *device, uint32_t slot, fx_rhi_texture texture, uint32_t mip) {
    fx_rhi__cmd_set_storage_texture(device, slot, texture, mip);
}
void (fx_rhi_cmd_set_bindless)(fx_rhi_device *device, fx_rhi_bindless table) { fx_rhi__cmd_set_bindless(device, table); }
void (fx_rhi_cmd_dispatch)(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z) { fx_rhi__cmd_dispatch(device, x, y, z); }
void (fx_rhi_cmd_dispatch_indirect)(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset) { fx_rhi__cmd_dispatch_indirect(device, buffer, offset); }
void (fx_rhi_cmd_draw_indirect)(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_draw_indirect(device, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
void (fx_rhi_cmd_draw_indexed_indirect)(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                        fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_draw_indexed_indirect(device, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
void (fx_rhi_cmd_draw_mesh)(fx_rhi_device *device, uint32_t x, uint32_t y, uint32_t z) { fx_rhi__cmd_draw_mesh(device, x, y, z); }
void (fx_rhi_cmd_draw_mesh_indirect)(fx_rhi_device *device, fx_rhi_buffer buffer, uint32_t offset, uint32_t draw_count, uint32_t stride,
                                     fx_rhi_buffer count_buffer, uint32_t count_offset) {
    fx_rhi__cmd_draw_mesh_indirect(device, buffer, offset, draw_count, stride, count_buffer, count_offset);
}
void (fx_rhi_cmd_barrier_buffer)(fx_rhi_device *device, fx_rhi_buffer buffer, fx_rhi_access after) { fx_rhi__cmd_barrier_buffer(device, buffer, after); }
void (fx_rhi_cmd_barrier_texture)(fx_rhi_device *device, fx_rhi_texture texture, fx_rhi_access after) { fx_rhi__cmd_barrier_texture(device, texture, after); }
void (fx_rhi_cmd_barrier_all)(fx_rhi_device *device) { fx_rhi__cmd_barrier_all(device); }
void (fx_rhi_cmd_build_ray_mesh)(fx_rhi_device *device, fx_rhi_ray_mesh mesh, fx_rhi_buffer vertices, uint32_t vertex_offset, fx_rhi_buffer indices,
                                 uint32_t index_offset, fx_rhi_ray_build how) {
    fx_rhi__cmd_build_ray_mesh(device, mesh, vertices, vertex_offset, indices, index_offset, how);
}
void (fx_rhi_cmd_compact_ray_mesh)(fx_rhi_device *device, fx_rhi_ray_mesh mesh) { fx_rhi__cmd_compact_ray_mesh(device, mesh); }
void (fx_rhi_cmd_build_ray_scene)(fx_rhi_device *device, fx_rhi_ray_scene scene, fx_rhi_buffer instances, uint32_t offset, uint32_t count) {
    fx_rhi__cmd_build_ray_scene(device, scene, instances, offset, count);
}
void (fx_rhi_cmd_set_ray_scene)(fx_rhi_device *device, fx_rhi_ray_scene scene) { fx_rhi__cmd_set_ray_scene(device, scene); }

/* A fence is its queue in the top byte and the queue's value below. */
enum { FENCE_QUEUE_SHIFT = 56 };
#define FENCE_VALUE_MASK ((1ull << FENCE_QUEUE_SHIFT) - 1)

static bool async(const fx_rhi_device *device) { return device->caps.features & FX_RHI_FEATURE_ASYNC_COMPUTE; }

fx_rhi_result fx_rhi_submit_to(fx_rhi_device *device, fx_rhi_queue queue, fx_rhi_fence wait, fx_rhi_fence *done) {
    fx_rhi_result r;
    uint64_t value = 0;
    fx_rhi_queue wait_queue = (fx_rhi_queue)(wait.bits >> FENCE_QUEUE_SHIFT);
    if (done) done->bits = 0;
    if (device->out_of_memory) r = fx_rhi__refuse(device, FX_RHI_OUT_OF_MEMORY, SIZE_MAX, "submit: the list ran out of memory while it was recorded");
    else if ((unsigned)queue > FX_RHI_QUEUE_COMPUTE || (unsigned)wait_queue > FX_RHI_QUEUE_COMPUTE) r = FX_RHI_REFUSE(device, "submit_to: no such queue");
    else if ((queue != FX_RHI_QUEUE_GRAPHICS || wait.bits || done) && !async(device))
        r = FX_RHI_LACKS(device, "submit_to: this device has one queue and no fences");
    else if ((r = fx_rhi__validate(device, queue)) == FX_RHI_OK) {
        if (queue == FX_RHI_QUEUE_GRAPHICS && !wait.bits && !done)
            r = device->vt->submit(device->impl, device, device->list.commands, device->list.count, device->passes);
        else
            r = device->vt->submit_to(device->impl, device, device->list.commands, device->list.count, device->passes, queue, wait_queue,
                                      wait.bits & FENCE_VALUE_MASK, &value);
        r = fx_rhi__outcome(device, r);
        if (r == FX_RHI_OK) fx_rhi__settle(device);
        if (done && r == FX_RHI_OK) done->bits = (uint64_t)queue << FENCE_QUEUE_SHIFT | value;
    }
    /* Emptied whether or not it was taken, so a refused frame does not poison the next. */
    fx_rhi_begin(device);
    return r;
}

fx_rhi_result fx_rhi_submit(fx_rhi_device *device) {
    static const fx_rhi_fence none;
    return fx_rhi_submit_to(device, FX_RHI_QUEUE_GRAPHICS, none, NULL);
}

/* The list being recorded is the caller's, not submitted yet: it stays. A
 * device that was lost with nothing to do is told of here too. */
fx_rhi_result fx_rhi_flush(fx_rhi_device *device) {
    fx_rhi_result r = device->vt->flush ? device->vt->flush(device->impl) : FX_RHI_OK;
    return fx_rhi__lost(device) ? FX_RHI_DEVICE_LOST : r;
}

fx_rhi_point fx_rhi_point_now(fx_rhi_device *device) { return device->vt->point_now ? device->vt->point_now(device->impl) : (fx_rhi_point){{0}}; }
bool fx_rhi_point_passed(fx_rhi_device *device, fx_rhi_point point) { return !device->vt->point_passed || device->vt->point_passed(device->impl, point); }

bool fx_rhi_fence_reached(fx_rhi_device *device, fx_rhi_fence fence) {
    if (!fence.bits) return true;
    if (!async(device)) return false;
    return device->vt->fence_reached(device->impl, (fx_rhi_queue)(fence.bits >> FENCE_QUEUE_SHIFT), fence.bits & FENCE_VALUE_MASK);
}

fx_rhi_result fx_rhi_wait_fence(fx_rhi_device *device, fx_rhi_fence fence) {
    if (!fence.bits) return FX_RHI_OK;
    if (!async(device)) return FX_RHI_LACKS(device, "wait_fence: this device has no fences");
    if ((fence.bits >> FENCE_QUEUE_SHIFT) > FX_RHI_QUEUE_COMPUTE) return FX_RHI_REFUSE(device, "wait_fence: no such queue");
    return fx_rhi__outcome(device, device->vt->wait_fence(device->impl, (fx_rhi_queue)(fence.bits >> FENCE_QUEUE_SHIFT), fence.bits & FENCE_VALUE_MASK));
}
