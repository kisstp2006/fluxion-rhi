/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Shaders from SPIR-V, and pipelines over them: drawing (from vertices or
 * meshlets), made for the formats their description names and again for a
 * swap chain's when it is not one; and dispatching. */
#include "fluxion_rhi_vulkan.h"

enum { SPIRV_HEADER = 5, OP_FUNCTION = 54, OP_DECORATE = 71, DECORATION_DESCRIPTOR_SET = 34 };

static fx_rhi_result make_module(vkr_device *d, const uint32_t *words, size_t size, VkShaderModule *out) {
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, size, words};
    return d->vk.createShaderModule(d->device, &mi, NULL, out) ? FX_RHI_SHADER_FAILED : FX_RHI_OK;
}

static uint32_t *copy_words(const uint32_t *words, size_t count) {
    uint32_t *kept = malloc(count * sizeof *kept);
    if (kept) memcpy(kept, words, count * sizeof *kept);
    return kept;
}

/* A bit for each descriptor set a module's decorations name, which come
 * before its first function. */
static uint32_t sets_of(const uint32_t *words, size_t count) {
    uint32_t sets = 0;
    for (size_t i = SPIRV_HEADER; i < count;) {
        uint32_t op = words[i] & 0xFFFF, length = words[i] >> 16;
        if (!length || op == OP_FUNCTION) break;
        if (op == OP_DECORATE && length >= 4 && i + 3 < count && words[i + 2] == DECORATION_DESCRIPTOR_SET && words[i + 3] < VKR_SETS) sets |= 1u << words[i + 3];
        i += length;
    }
    return sets;
}

/* Every stage the program has, as SPIR-V: kept as words, each tried as a
 * module once so a broken one fails here. */
fx_rhi_result fx_rhi__vk_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    static const char *const names[VKR_STAGES] = {"vertex", "task", "mesh", "fragment", "compute"};
    static const uint32_t bits[VKR_STAGES] = {FX_RHI_STAGE_VERTEX, FX_RHI_STAGE_TASK, FX_RHI_STAGE_MESH, FX_RHI_STAGE_FRAGMENT, FX_RHI_STAGE_COMPUTE};
    vkr_device *d = impl;
    const fx_rhi_shader_words *w = &desc->spirv;
    const uint32_t *words[VKR_STAGES] = {w->vertex, w->task, w->mesh, w->fragment, w->compute};
    const size_t counts[VKR_STAGES] = {w->vertex_count, w->task_count, w->mesh_count, w->fragment_count, w->compute_count};
    uint32_t stages = fx_rhi_shader_stages(desc);
    vkr_shader *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = FX_RHI_OK;
    for (uint32_t i = 0; i < VKR_STAGES && !r; i++) {
        if (!(stages & bits[i])) continue;
        VkShaderModule module;
        if (!words[i] || !counts[i]) {
            fx_rhi_log_print(log, "fluxion-rhi: the Vulkan backend needs fx_rhi_shader_desc.spirv for the %s stage, and none was given", names[i]);
            r = FX_RHI_SHADER_FAILED;
        } else if (make_module(d, words[i], counts[i] * 4, &module)) {
            fx_rhi_log_print(log, "fluxion-rhi: vkCreateShaderModule failed for the %s stage", names[i]);
            r = FX_RHI_SHADER_FAILED;
        } else {
            d->vk.destroyShaderModule(d->device, module, NULL);
            s->sets |= sets_of(words[i], counts[i]);
            s->sizes[i] = counts[i] * 4;
            if (!(s->words[i] = copy_words(words[i], counts[i]))) r = FX_RHI_OUT_OF_MEMORY;
        }
    }
    if (r) {
        fx_rhi__vk_destroy_shader(d, s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_shader(void *impl, void *native) {
    (void)impl;
    vkr_shader *s = native;
    for (uint32_t i = 0; i < VKR_STAGES; i++) free(s->words[i]);
    free(s);
}

static VkBlendFactor blend_factor(fx_rhi_blend_factor f) {
    static const VkBlendFactor factors[] = {
        VK_BLEND_FACTOR_ZERO,      VK_BLEND_FACTOR_ONE,       VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_FACTOR_SRC_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_DST_ALPHA,
        VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
    };
    return factors[f];
}

static VkBlendOp blend_op(fx_rhi_blend_op o) {
    static const VkBlendOp ops[] = {VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN, VK_BLEND_OP_MAX};
    return ops[o];
}

/* The pipeline drawing into color (its first target) and the rest as it
 * said: the one made already, or a new one through the cache. Meshlets have
 * no vertex input. */
fx_rhi_result fx_rhi__vk_pipeline_for(vkr_device *d, vkr_pipeline *p, VkFormat color, VkPipeline *out) {
    static const VkShaderStageFlagBits stage_bits[VKR_STAGES] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT,
                                                                 VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT};
    for (uint32_t i = 0; i < p->variant_count; i++)
        if (p->variants[i].color == color) return *out = p->variants[i].pipeline, FX_RHI_OK;
    if (p->variant_count == VKR_VARIANTS) return FX_RHI_UNSUPPORTED;
    VkFormat colors[FX_RHI_MAX_COLOR_ATTACHMENTS];
    VkPipelineColorBlendAttachmentState blends[FX_RHI_MAX_COLOR_ATTACHMENTS];
    for (uint32_t i = 0; i < p->color_count; i++) colors[i] = p->colors[i], blends[i] = p->blend;
    if (p->color_count) colors[0] = color;
    bool stencil = p->depth_format == VK_FORMAT_D24_UNORM_S8_UINT || p->depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT;
    VkPipelineRenderingCreateInfo rendering = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, NULL, 0, p->color_count, colors, p->depth_format,
                                               stencil ? p->depth_format : VK_FORMAT_UNDEFINED};
    VkPipelineShaderStageCreateInfo stages[VKR_STAGES];
    uint32_t stage_count = 0;
    for (uint32_t i = 0; i < VKR_KERNEL; i++)
        if (p->modules[i])
            stages[stage_count++] = (VkPipelineShaderStageCreateInfo){VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, stage_bits[i], p->modules[i], "main",
                                                                      NULL};
    VkPipelineVertexInputStateCreateInfo input = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, NULL, 0, p->binding_count, p->bindings,
                                                  p->attribute_count, p->attributes};
    VkPipelineInputAssemblyStateCreateInfo assembly = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, NULL, 0, p->topology, VK_FALSE};
    VkPipelineViewportStateCreateInfo viewport = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, NULL, 0, 1, NULL, 1, NULL};
    bool biased = p->depth.bias || p->depth.slope_bias != 0;
    VkPipelineRasterizationStateCreateInfo raster = {
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, NULL, 0, VK_FALSE, VK_FALSE, VK_POLYGON_MODE_FILL, p->cull, p->front_face, biased,
        (float)p->depth.bias, 0, p->depth.slope_bias, 1,
    };
    VkPipelineMultisampleStateCreateInfo multisample = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                                        .rasterizationSamples = fx_rhi__vk_samples(p->samples)};
    bool depth = p->depth_format != VK_FORMAT_UNDEFINED;
    VkStencilOpState keep = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0, 0, 0};
    VkPipelineDepthStencilStateCreateInfo depth_state = {
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, NULL, 0, depth && p->depth.test, depth && p->depth.write,
        fx_rhi__vk_compare(p->depth.compare), VK_FALSE, VK_FALSE, keep, keep, 0, 1,
    };
    VkPipelineColorBlendStateCreateInfo blend = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, NULL, 0, VK_FALSE, VK_LOGIC_OP_COPY, p->color_count,
                                                 blends, {0}};
    static const VkDynamicState dynamics[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, NULL, 0, 2, dynamics};
    VkGraphicsPipelineCreateInfo pi = {
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &rendering, 0, stage_count, stages, p->mesh ? NULL : &input, p->mesh ? NULL : &assembly, NULL,
        &viewport, &raster, &multisample, depth ? &depth_state : NULL, &blend, &dynamic, d->layout, VK_NULL_HANDLE, 0, VK_NULL_HANDLE, -1,
    };
    VkPipeline made;
    VkResult r = d->vk.createGraphicsPipelines(d->device, d->pipeline_cache, 1, &pi, NULL, &made);
    if (r) return r == VK_ERROR_OUT_OF_HOST_MEMORY || r == VK_ERROR_OUT_OF_DEVICE_MEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_PIPELINE_FAILED;
    d->pipelines_unsaved++, d->quiet_frames = 0;
    p->variants[p->variant_count++] = (vkr_variant){color, made};
    *out = made;
    return FX_RHI_OK;
}

void fx_rhi__vk_free_pipeline(vkr_device *d, vkr_pipeline *p) {
    for (uint32_t i = 0; i < p->variant_count; i++) d->vk.destroyPipeline(d->device, p->variants[i].pipeline, NULL);
    for (uint32_t i = 0; i < VKR_STAGES; i++)
        if (p->modules[i]) d->vk.destroyShaderModule(d->device, p->modules[i], NULL);
    free(p);
}

/* A module of each stage the shader has. */
static fx_rhi_result make_modules(vkr_device *d, vkr_pipeline *p, const vkr_shader *s) {
    fx_rhi_result r = FX_RHI_OK;
    for (uint32_t i = 0; i < VKR_STAGES && !r; i++)
        if (s->words[i]) r = make_module(d, s->words[i], s->sizes[i], &p->modules[i]);
    p->sets = s->sets;
    return r;
}

/* Made at once for what it said it draws into, so a frame does not wait on
 * the driver. */
fx_rhi_result fx_rhi__vk_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    vkr_device *d = impl;
    const vkr_shader *s = shader;
    if (desc->buffer_count > VKR_VERTEX_SLOTS || desc->attribute_count > VKR_ATTRIBUTES) {
        fx_rhi_log_print(log, "fluxion-rhi: the Vulkan backend binds at most %d vertex buffers and %d attributes", VKR_VERTEX_SLOTS, VKR_ATTRIBUTES);
        return FX_RHI_PIPELINE_FAILED;
    }
    vkr_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    static const VkFormat attribute_formats[] = {VK_FORMAT_R32_SFLOAT,     VK_FORMAT_R32G32_SFLOAT,   VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT,
                                                 VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UINT,   VK_FORMAT_R32_UINT,         VK_FORMAT_R32_SINT};
    static const VkPrimitiveTopology topologies[] = {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
                                                     VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_POINT_LIST};
    static const VkCullModeFlags culls[] = {VK_CULL_MODE_NONE, VK_CULL_MODE_BACK_BIT, VK_CULL_MODE_FRONT_BIT};
    p->binding_count = desc->buffer_count, p->attribute_count = desc->attribute_count;
    for (uint32_t i = 0; i < desc->buffer_count; i++)
        p->bindings[i] = (VkVertexInputBindingDescription){i, desc->buffers[i].stride,
                                                           desc->buffers[i].step == FX_RHI_PER_INSTANCE ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
    for (uint32_t i = 0; i < desc->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &desc->attributes[i];
        p->attributes[i] = (VkVertexInputAttributeDescription){a->location, a->buffer, attribute_formats[a->format], a->offset};
    }
    p->topology = topologies[desc->topology], p->cull = culls[desc->cull];
    p->front_face = desc->front_face == FX_RHI_CCW ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    const fx_rhi_blend_state *b = &desc->blend;
    p->blend = (VkPipelineColorBlendAttachmentState){
        b->enabled, blend_factor(b->src_rgb), blend_factor(b->dst_rgb), blend_op(b->op_rgb), blend_factor(b->src_alpha), blend_factor(b->dst_alpha),
        blend_op(b->op_alpha), VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    p->depth = desc->depth, p->samples = desc->samples, p->mesh = s->words[VKR_MESH] != NULL;
    while (p->color_count < FX_RHI_MAX_COLOR_ATTACHMENTS && desc->color_formats[p->color_count] != FX_RHI_FORMAT_NONE)
        p->colors[p->color_count] = fx_rhi__vk_format(desc->color_formats[p->color_count]), p->color_count++;
    p->depth_format = fx_rhi__vk_format(desc->depth_format);
    VkPipeline first;
    fx_rhi_result r = make_modules(d, p, s);
    if (!r) r = fx_rhi__vk_pipeline_for(d, p, p->color_count ? p->colors[0] : VK_FORMAT_UNDEFINED, &first);
    if (r) {
        fx_rhi_log_print(log, "fluxion-rhi: vkCreateGraphicsPipelines failed (an attribute the shader has no input for is the usual reason)");
        fx_rhi__vk_free_pipeline(d, p);
        return r == FX_RHI_OUT_OF_MEMORY ? r : FX_RHI_PIPELINE_FAILED;
    }
    *native = p;
    return FX_RHI_OK;
}

/* One pipeline, through the cache, bound where dispatches are. */
fx_rhi_result fx_rhi__vk_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    (void)desc;
    vkr_device *d = impl;
    vkr_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    p->compute = true;
    fx_rhi_result r = make_modules(d, p, shader);
    if (!r) {
        VkComputePipelineCreateInfo pi = {
            VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, p->modules[VKR_KERNEL], "main", NULL},
            d->layout, VK_NULL_HANDLE, -1,
        };
        VkResult vr = d->vk.createComputePipelines(d->device, d->pipeline_cache, 1, &pi, NULL, &p->variants[0].pipeline);
        if (vr) r = vr == VK_ERROR_OUT_OF_HOST_MEMORY || vr == VK_ERROR_OUT_OF_DEVICE_MEMORY ? FX_RHI_OUT_OF_MEMORY : FX_RHI_PIPELINE_FAILED;
        else p->variant_count = 1, d->pipelines_unsaved++, d->quiet_frames = 0;
    }
    if (r) {
        fx_rhi_log_print(log, "fluxion-rhi: vkCreateComputePipelines failed");
        fx_rhi__vk_free_pipeline(d, p);
        return r;
    }
    *native = p;
    return FX_RHI_OK;
}

void fx_rhi__vk_destroy_pipeline(void *impl, void *native) {
    vkr_device *d = impl;
    for (uint32_t i = 0; i < 2; i++)
        if (d->sides[i].pipeline == native) d->sides[i].pipeline = NULL;
    fx_rhi__vk_bury(d, (vkr_grave){.kind = VKR_GRAVE_PIPELINE, .u.pipeline = native});
}
