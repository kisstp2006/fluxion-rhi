/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Shaders from HLSL (or the cache's bytecode) and the pipelines over them. */
#include "fluxion_rhi_d3d11.h"

/* A compute stage alone, in cs_5_0. */
static fx_rhi_result create_compute(d3d11_device *d, const fx_rhi_shader_desc *desc, fx_rhi_log *log, d3d11_shader *s) {
    if (!desc->hlsl.compute) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 11 backend needs fx_rhi_shader_desc.hlsl.compute, and none was given");
        return FX_RHI_SHADER_FAILED;
    }
    fx_rhi_hlsl_code code = {0};
    fx_rhi_result r = fx_rhi_hlsl_stage(&d->hlsl, desc->hlsl.compute, "cs_5_0", desc->hlsl_optimization, log, &code);
    if (!r && FAILED(ID3D11Device_CreateComputeShader(d->device, code.bytes, code.size, NULL, &s->compute))) r = FX_RHI_SHADER_FAILED;
    fx_rhi_hlsl_release(&d->hlsl, &code);
    return r;
}

fx_rhi_result fx_rhi__d3d11_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    d3d11_device *d = impl;
    if (fx_rhi_shader_stages(desc) & FX_RHI_STAGE_COMPUTE) {
        d3d11_shader *s = calloc(1, sizeof *s);
        if (!s) return FX_RHI_OUT_OF_MEMORY;
        fx_rhi_result r = create_compute(d, desc, log, s);
        if (r) return fx_rhi__d3d11_destroy_shader(d, s), r;
        *native = s;
        return FX_RHI_OK;
    }
    if (!desc->hlsl.vertex || !desc->hlsl.fragment) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 11 backend needs fx_rhi_shader_desc.hlsl, and none was given");
        return FX_RHI_SHADER_FAILED;
    }
    d3d11_shader *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_hlsl_code pixel = {0};
    fx_rhi_result r = fx_rhi_hlsl_stage(&d->hlsl, desc->hlsl.vertex, "vs_5_0", desc->hlsl_optimization, log, &s->vertex_code);
    if (!r) r = fx_rhi_hlsl_stage(&d->hlsl, desc->hlsl.fragment, "ps_5_0", desc->hlsl_optimization, log, &pixel);
    if (!r && FAILED(ID3D11Device_CreateVertexShader(d->device, s->vertex_code.bytes, s->vertex_code.size, NULL, &s->vertex))) r = FX_RHI_SHADER_FAILED;
    if (!r && FAILED(ID3D11Device_CreatePixelShader(d->device, pixel.bytes, pixel.size, NULL, &s->pixel))) r = FX_RHI_SHADER_FAILED;
    fx_rhi_hlsl_release(&d->hlsl, &pixel);
    if (r) {
        fx_rhi__d3d11_destroy_shader(d, s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d11_destroy_shader(void *impl, void *native) {
    d3d11_device *d = impl;
    d3d11_shader *s = native;
    D3D11_RELEASE(s->compute);
    D3D11_RELEASE(s->pixel);
    D3D11_RELEASE(s->vertex);
    fx_rhi_hlsl_release(&d->hlsl, &s->vertex_code);
    free(s);
}

static void release_pipeline(d3d11_pipeline *p) {
    D3D11_RELEASE(p->layout);
    D3D11_RELEASE(p->blend);
    D3D11_RELEASE(p->rasterizer);
    D3D11_RELEASE(p->depth);
    D3D11_RELEASE(p->vertex);
    D3D11_RELEASE(p->pixel);
    D3D11_RELEASE(p->compute);
    free(p);
}

/* The semantic is ATTR with the location as its index: what lets a GLSL
 * layout(location = n) and an HLSL input agree without reflection. */
static fx_rhi_result make_layout(d3d11_device *d, const fx_rhi_pipeline_desc *desc, const d3d11_shader *s, fx_rhi_log *log, ID3D11InputLayout **out) {
    if (!desc->attribute_count) return FX_RHI_OK;
    if (desc->attribute_count > D3D11_ELEMENTS) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 11 backend reads at most %d attributes", D3D11_ELEMENTS);
        return FX_RHI_PIPELINE_FAILED;
    }
    D3D11_INPUT_ELEMENT_DESC elements[D3D11_ELEMENTS];
    for (uint32_t i = 0; i < desc->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &desc->attributes[i];
        bool instanced = desc->buffers[a->buffer].step == FX_RHI_PER_INSTANCE;
        elements[i] = (D3D11_INPUT_ELEMENT_DESC){"ATTR", a->location, fx_rhi_d3d_vertex_format(a->format), a->buffer, a->offset,
                                                 instanced ? D3D11_INPUT_PER_INSTANCE_DATA : D3D11_INPUT_PER_VERTEX_DATA, instanced};
    }
    if (FAILED(ID3D11Device_CreateInputLayout(d->device, elements, desc->attribute_count, s->vertex_code.bytes, s->vertex_code.size, out))) {
        fx_rhi_log_print(log, "the vertex layout does not match the shader's inputs (every attribute needs an ATTRn the shader reads)");
        return FX_RHI_PIPELINE_FAILED;
    }
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d11_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    d3d11_device *d = impl;
    d3d11_shader *s = shader;
    if (desc->buffer_count > D3D11_VERTEX_SLOTS) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 11 backend binds at most %d vertex buffers", D3D11_VERTEX_SLOTS);
        return FX_RHI_PIPELINE_FAILED;
    }
    d3d11_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = make_layout(d, desc, s, log, &p->layout);
    if (r) return release_pipeline(p), r;

    const fx_rhi_blend_state *b = &desc->blend;
    D3D11_BLEND_DESC bd = {0};
    bd.RenderTarget[0] = (D3D11_RENDER_TARGET_BLEND_DESC){
        b->enabled, fx_rhi_d3d_blend(b->src_rgb), fx_rhi_d3d_blend(b->dst_rgb), fx_rhi_d3d_blend_op(b->op_rgb),
        fx_rhi_d3d_blend(b->src_alpha), fx_rhi_d3d_blend(b->dst_alpha), fx_rhi_d3d_blend_op(b->op_alpha),
        /* A pipeline for a pass with no colour writes none, whatever its shader outputs. */
        desc->color_formats[0] == FX_RHI_FORMAT_NONE ? 0 : D3D11_COLOR_WRITE_ENABLE_ALL,
    };
    static const D3D11_CULL_MODE culls[] = {D3D11_CULL_NONE, D3D11_CULL_BACK, D3D11_CULL_FRONT};
    D3D11_RASTERIZER_DESC rd = {
        .FillMode = D3D11_FILL_SOLID,
        .CullMode = culls[desc->cull],
        .FrontCounterClockwise = desc->front_face == FX_RHI_CCW,
        .DepthBias = desc->depth.bias,
        .SlopeScaledDepthBias = desc->depth.slope_bias,
        .DepthClipEnable = TRUE,
        .ScissorEnable = TRUE,
        .MultisampleEnable = desc->samples > 1,
    };
    D3D11_DEPTH_STENCILOP_DESC keep = {D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_STENCIL_OP_KEEP, D3D11_COMPARISON_ALWAYS};
    D3D11_DEPTH_STENCIL_DESC dd = {
        desc->depth.test, desc->depth.write ? D3D11_DEPTH_WRITE_MASK_ALL : D3D11_DEPTH_WRITE_MASK_ZERO,
        (D3D11_COMPARISON_FUNC)fx_rhi_d3d_compare(desc->depth.compare), FALSE, 0xFF, 0xFF, keep, keep,
    };
    if (FAILED(ID3D11Device_CreateBlendState(d->device, &bd, &p->blend)) || FAILED(ID3D11Device_CreateRasterizerState(d->device, &rd, &p->rasterizer)) ||
        FAILED(ID3D11Device_CreateDepthStencilState(d->device, &dd, &p->depth))) {
        release_pipeline(p);
        return FX_RHI_PIPELINE_FAILED;
    }
    /* Its own hold on the stages: a shader may go before its pipelines. */
    ID3D11VertexShader_AddRef(p->vertex = s->vertex);
    ID3D11PixelShader_AddRef(p->pixel = s->pixel);
    p->topology = fx_rhi_d3d_topology(desc->topology);
    for (uint32_t i = 0; i < desc->buffer_count; i++) p->strides[i] = desc->buffers[i].stride;
    *native = p;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d11_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    (void)impl, (void)desc, (void)log;
    d3d11_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    ID3D11ComputeShader_AddRef(p->compute = ((d3d11_shader *)shader)->compute);
    *native = p;
    return FX_RHI_OK;
}

void fx_rhi__d3d11_destroy_pipeline(void *impl, void *native) {
    d3d11_device *d = impl;
    if (d->pipeline == native) d->pipeline = NULL;
    release_pipeline(native);
}
