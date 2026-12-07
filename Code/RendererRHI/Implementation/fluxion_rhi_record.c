/* SPDX-License-Identifier: BSL-1.0 */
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

void fx_rhi_begin(fx_rhi_device *device) {
    device->list.count = 0;
    device->pass_count = 0;
    device->out_of_memory = false;
}

/* Copied in runs between the passes, the room made once. */
void fx_rhi_record(fx_rhi_device *device, const fx_rhi_command *commands, size_t count) {
    if (!reserve(device, count)) return;
    for (size_t i = 0; i < count;) {
        size_t run = i;
        while (run < count && commands[run].kind != FX_RHI_CMD_BEGIN_PASS) run++;
        memcpy(device->list.commands + device->list.count, commands + i, (run - i) * sizeof *commands);
        device->list.count += run - i;
        if (run < count) push_pass(device, commands[run].u.pass);
        i = run + 1;
    }
}

/* The exported calls, for other languages: the inline ones, out of line. */
void fx_rhi_cmd_begin_pass(fx_rhi_device *device, const fx_rhi_pass_desc *pass) { push_pass(device, pass); }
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

fx_rhi_result fx_rhi_submit(fx_rhi_device *device) {
    fx_rhi_result r;
    if (device->out_of_memory) r = fx_rhi__refuse(device, FX_RHI_OUT_OF_MEMORY, SIZE_MAX, "submit: the list ran out of memory while it was recorded");
    else if ((r = fx_rhi__validate(device)) == FX_RHI_OK)
        r = device->vt->submit(device->impl, device, device->list.commands, device->list.count, device->passes);
    /* Emptied whether or not it was taken, so a refused frame does not poison the next. */
    fx_rhi_begin(device);
    return r;
}
