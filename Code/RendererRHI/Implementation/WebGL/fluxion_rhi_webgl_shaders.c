/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Programs from GLSL ES 3.00, and the pipelines that draw with them. */
#include "fluxion_rhi_webgl.h"

fx_rhi_result fx_rhi__webgl_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    (void)impl;
    const fx_rhi_shader_source *src = &desc->glsl_es;
    if (!src->vertex || !src->fragment) {
        fx_rhi_log_print(log, "fluxion-rhi: the WebGL backend needs fx_rhi_shader_desc.glsl_es, and none was given");
        return FX_RHI_SHADER_FAILED;
    }
    webgl_shader *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    /* Both stages and the link, the page's own words in the log on failure. */
    char words[2048] = "";
    fx_webgl_result built = fx_webgl_build_program(src->vertex, strlen(src->vertex), src->fragment, strlen(src->fragment), words, sizeof words, &s->program);
    if (built != FX_WEBGL_OK) {
        fx_rhi_log_write(log, words, strlen(words));
        free(s);
        return built == FX_WEBGL_OUT_OF_OBJECTS ? FX_RHI_OUT_OF_MEMORY : FX_RHI_SHADER_FAILED;
    }
    *native = s;
    return FX_RHI_OK;
}

static void release_shader(webgl_shader *s) {
    fx_webgl_delete_program(s->program);
    free(s);
}

void fx_rhi__webgl_destroy_shader(void *impl, void *native) {
    (void)impl;
    webgl_shader *s = native;
    s->destroyed = true;
    if (!s->pipelines) release_shader(s);
}

fx_rhi_result fx_rhi__webgl_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    webgl_device *wgl = impl;
    webgl_shader *s = shader;
    if (desc->buffer_count > WEBGL_MAX_VERTEX_SLOTS) {
        fx_rhi_log_print(log, "fluxion-rhi: the WebGL backend binds at most %d vertex buffers", WEBGL_MAX_VERTEX_SLOTS);
        return FX_RHI_PIPELINE_FAILED;
    }
    uint32_t colors = 0;
    while (colors < FX_RHI_MAX_COLOR_ATTACHMENTS && desc->color_formats[colors] != FX_RHI_FORMAT_NONE) colors++;
    if (colors > wgl->caps.limits.max_color_attachments) {
        fx_rhi_log_print(log, "fluxion-rhi: %u colour attachments, and the device writes %u", colors, wgl->caps.limits.max_color_attachments);
        return FX_RHI_PIPELINE_FAILED;
    }
    webgl_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    if (desc->attribute_count && !(p->attributes = malloc(desc->attribute_count * sizeof *p->attributes))) {
        free(p);
        return FX_RHI_OUT_OF_MEMORY;
    }
    if (!(p->vao = fx_webgl_create_vertex_array())) {
        free(p->attributes);
        free(p);
        return FX_RHI_OUT_OF_MEMORY;
    }
    if (desc->attribute_count) memcpy(p->attributes, desc->attributes, desc->attribute_count * sizeof *p->attributes);
    if (desc->buffer_count) memcpy(p->buffers, desc->buffers, desc->buffer_count * sizeof *p->buffers);
    p->attribute_count = desc->attribute_count;
    p->buffer_count = desc->buffer_count;

    /* The bindings GLSL ES 3.00 cannot state in the source, stated once; the
     * program keeps them. A name it has not got is one its compiler dropped,
     * and what is bound to that slot is read by nothing. */
    fx_webgl_use_program(s->program);
    wgl->said.known |= FX_RHI_SAID_PROGRAM, wgl->said.program = s->program;
    for (uint32_t slot = 0; slot < desc->uniform_block_count; slot++) {
        uint32_t index = fx_webgl_uniform_block_index(s->program, desc->uniform_blocks[slot]);
        if (index != FX_WEBGL_INVALID_INDEX) fx_webgl_uniform_block_binding(s->program, index, slot);
    }
    for (uint32_t slot = 0; slot < desc->texture_count; slot++) {
        uint32_t location = fx_webgl_uniform_location(s->program, desc->textures[slot]);
        if (location) fx_webgl_uniform1i(location, (int32_t)slot);
    }

    s->pipelines++;
    p->shader = s;
    p->program = s->program;
    p->topology = fx_rhi_gl_topology(desc->topology);
    p->blend = desc->blend;
    p->depth = desc->depth;
    p->cull = desc->cull;
    p->front_face = desc->front_face;
    p->writes_color = colors != 0; /* none: a depth-only pipeline */
    *native = p;
    return FX_RHI_OK;
}

void fx_rhi__webgl_destroy_pipeline(void *impl, void *native) {
    webgl_device *wgl = impl;
    webgl_pipeline *p = native;
    fx_webgl_delete_vertex_array(p->vao);
    if (wgl->said.vao == p->vao) wgl->said.known &= ~(uint32_t)FX_RHI_SAID_VAO;
    if (wgl->pipeline == p) wgl->pipeline = NULL;
    webgl_shader *s = p->shader;
    free(p->attributes);
    free(p);
    if (--s->pipelines == 0 && s->destroyed) release_shader(s);
}
