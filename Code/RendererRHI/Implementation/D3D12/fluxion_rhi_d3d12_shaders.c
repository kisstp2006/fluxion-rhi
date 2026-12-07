/* SPDX-License-Identifier: BSL-1.0 */
/* Shaders from HLSL (or the cache's bytecode), pipeline states over them,
 * and the one that draws a level of a chain from the level above. */
#include "fluxion_rhi_d3d12.h"

#include <limits.h>

fx_rhi_result fx_rhi__d3d12_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    d3d12_device *d = impl;
    if (!desc->hlsl.vertex || !desc->hlsl.fragment) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 12 backend needs fx_rhi_shader_desc.hlsl, and none was given");
        return FX_RHI_SHADER_FAILED;
    }
    d3d12_shader *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = fx_rhi_hlsl_stage(&d->hlsl, desc->hlsl.vertex, "vs_5_0", log, &s->vertex);
    if (!r) r = fx_rhi_hlsl_stage(&d->hlsl, desc->hlsl.fragment, "ps_5_0", log, &s->pixel);
    if (r) {
        fx_rhi__d3d12_destroy_shader(d, s);
        return r;
    }
    *native = s;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_shader(void *impl, void *native) {
    d3d12_device *d = impl;
    d3d12_shader *s = native;
    fx_rhi_hlsl_release(&d->hlsl, &s->vertex);
    fx_rhi_hlsl_release(&d->hlsl, &s->pixel);
    free(s);
}

static D3D12_PRIMITIVE_TOPOLOGY_TYPE topology_type(fx_rhi_topology topology) {
    static const D3D12_PRIMITIVE_TOPOLOGY_TYPE types[] = {
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
        D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE, D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT};
    return types[topology];
}

/* What every pipeline state here starts as: the one root signature, solid
 * fill, no depth, all of the first target written. */
static void plain_state(d3d12_device *d, D3D12_GRAPHICS_PIPELINE_STATE_DESC *pd, const fx_rhi_hlsl_code *vertex, const fx_rhi_hlsl_code *pixel) {
    memset(pd, 0, sizeof *pd);
    pd->pRootSignature = d->root;
    pd->VS = (D3D12_SHADER_BYTECODE){vertex->bytes, vertex->size};
    pd->PS = (D3D12_SHADER_BYTECODE){pixel->bytes, pixel->size};
    pd->BlendState.RenderTarget[0] = (D3D12_RENDER_TARGET_BLEND_DESC){FALSE, FALSE, D3D12_BLEND_ONE, D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD, D3D12_BLEND_ONE,
                                                                      D3D12_BLEND_ZERO, D3D12_BLEND_OP_ADD, D3D12_LOGIC_OP_NOOP, D3D12_COLOR_WRITE_ENABLE_ALL};
    pd->SampleMask = UINT_MAX;
    pd->RasterizerState = (D3D12_RASTERIZER_DESC){.FillMode = D3D12_FILL_MODE_SOLID, .CullMode = D3D12_CULL_MODE_NONE, .DepthClipEnable = TRUE};
    pd->PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd->SampleDesc.Count = 1;
}

fx_rhi_result fx_rhi__d3d12_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    d3d12_device *d = impl;
    const d3d12_shader *s = shader;
    if (desc->buffer_count > D3D12_VERTEX_SLOTS || desc->attribute_count > D3D12_ATTRIBUTES) {
        fx_rhi_log_print(log, "fluxion-rhi: the Direct3D 12 backend binds at most %d vertex buffers and %d attributes", D3D12_VERTEX_SLOTS, D3D12_ATTRIBUTES);
        return FX_RHI_PIPELINE_FAILED;
    }
    /* The semantic is ATTR with the location as its index, as on Direct3D 11. */
    D3D12_INPUT_ELEMENT_DESC elements[D3D12_ATTRIBUTES];
    for (uint32_t i = 0; i < desc->attribute_count; i++) {
        const fx_rhi_vertex_attribute *a = &desc->attributes[i];
        bool instanced = desc->buffers[a->buffer].step == FX_RHI_PER_INSTANCE;
        elements[i] = (D3D12_INPUT_ELEMENT_DESC){"ATTR", a->location, fx_rhi_d3d_vertex_format(a->format), a->buffer, a->offset,
                                                 instanced ? D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA : D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, instanced};
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd;
    plain_state(d, &pd, &s->vertex, &s->pixel);
    const fx_rhi_blend_state *b = &desc->blend;
    /* One blend for every target: independent blending is not asked for. */
    pd.BlendState.RenderTarget[0] = (D3D12_RENDER_TARGET_BLEND_DESC){
        b->enabled, FALSE, fx_rhi_d3d_blend(b->src_rgb), fx_rhi_d3d_blend(b->dst_rgb), fx_rhi_d3d_blend_op(b->op_rgb),
        fx_rhi_d3d_blend(b->src_alpha), fx_rhi_d3d_blend(b->dst_alpha), fx_rhi_d3d_blend_op(b->op_alpha), D3D12_LOGIC_OP_NOOP,
        desc->color_formats[0] == FX_RHI_FORMAT_NONE ? 0 : D3D12_COLOR_WRITE_ENABLE_ALL,
    };
    static const D3D12_CULL_MODE culls[] = {D3D12_CULL_MODE_NONE, D3D12_CULL_MODE_BACK, D3D12_CULL_MODE_FRONT};
    pd.RasterizerState.CullMode = culls[desc->cull];
    pd.RasterizerState.FrontCounterClockwise = desc->front_face == FX_RHI_CCW;
    pd.RasterizerState.DepthBias = desc->depth.bias;
    pd.RasterizerState.SlopeScaledDepthBias = desc->depth.slope_bias;
    pd.RasterizerState.MultisampleEnable = desc->samples > 1;
    bool depth = desc->depth_format != FX_RHI_FORMAT_NONE;
    D3D12_DEPTH_STENCILOP_DESC keep = {D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_ALWAYS};
    pd.DepthStencilState = (D3D12_DEPTH_STENCIL_DESC){
        depth && desc->depth.test, depth && desc->depth.write ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO,
        (D3D12_COMPARISON_FUNC)fx_rhi_d3d_compare(desc->depth.compare), FALSE, 0xFF, 0xFF, keep, keep,
    };
    pd.InputLayout = (D3D12_INPUT_LAYOUT_DESC){elements, desc->attribute_count};
    pd.PrimitiveTopologyType = topology_type(desc->topology);
    while (pd.NumRenderTargets < FX_RHI_MAX_COLOR_ATTACHMENTS && desc->color_formats[pd.NumRenderTargets] != FX_RHI_FORMAT_NONE) {
        pd.RTVFormats[pd.NumRenderTargets] = fx_rhi_d3d_format_of(desc->color_formats[pd.NumRenderTargets])->target;
        pd.NumRenderTargets++;
    }
    if (depth) pd.DSVFormat = fx_rhi_d3d_format_of(desc->depth_format)->target;
    pd.SampleDesc.Count = desc->samples;

    d3d12_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    if (FAILED(ID3D12Device_CreateGraphicsPipelineState(d->device, &pd, &fx_rhi_iid_d3d12_pipeline, (void **)&p->pso))) {
        fx_rhi_log_print(log, "fluxion-rhi: CreateGraphicsPipelineState failed (an attribute the shader has no ATTRn input for is the usual reason)");
        free(p);
        return FX_RHI_PIPELINE_FAILED;
    }
    p->topology = fx_rhi_d3d_topology(desc->topology);
    p->buffer_count = desc->buffer_count;
    for (uint32_t i = 0; i < desc->buffer_count; i++) p->strides[i] = desc->buffers[i].stride;
    *native = p;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_pipeline(void *impl, void *native) {
    d3d12_device *d = impl;
    d3d12_pipeline *p = native;
    fx_rhi__d3d12_bury(d, p->pso);
    free(p);
}

/* A triangle over the target from three vertex ids, and the level above
 * read at the same place, filtered. */
static const char mip_vertex_source[] =
    "struct Corner { float4 position : SV_Position; float2 uv : UV; };\n"
    "Corner main(uint id : SV_VertexID) {\n"
    "    Corner o;\n"
    "    o.uv = float2((id << 1) & 2, id & 2);\n"
    "    o.position = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);\n"
    "    return o;\n"
    "}\n";
static const char mip_pixel_source[] =
    "Texture2D above : register(t0);\n"
    "SamplerState linear_clamp : register(s0);\n"
    "float4 main(float4 position : SV_Position, float2 uv : UV) : SV_Target { return above.SampleLevel(linear_clamp, uv, 0); }\n";
static const char mip_layered_source[] =
    "Texture2DArray above : register(t0);\n"
    "SamplerState linear_clamp : register(s0);\n"
    "float4 main(float4 position : SV_Position, float2 uv : UV) : SV_Target { return above.SampleLevel(linear_clamp, float3(uv, 0), 0); }\n";

/* Made the first time a format's chain is: its shaders through the cache. */
fx_rhi_result fx_rhi__d3d12_mip_pipeline(d3d12_device *d, fx_rhi_format format, bool layered, ID3D12PipelineState **out) {
    ID3D12PipelineState **kept = &d->mip_pipelines[format][layered];
    if (*kept) return *out = *kept, FX_RHI_OK;
    fx_rhi_log quiet = {0};
    fx_rhi_hlsl_code *pixel = layered ? &d->mip_layered : &d->mip_pixel;
    fx_rhi_result r = FX_RHI_OK;
    if (!d->mip_vertex.bytes) r = fx_rhi_hlsl_stage(&d->hlsl, mip_vertex_source, "vs_5_0", &quiet, &d->mip_vertex);
    if (!r && !pixel->bytes) r = fx_rhi_hlsl_stage(&d->hlsl, layered ? mip_layered_source : mip_pixel_source, "ps_5_0", &quiet, pixel);
    if (r) return r;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd;
    plain_state(d, &pd, &d->mip_vertex, pixel);
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = fx_rhi_d3d_format_of(format)->target;
    if (FAILED(ID3D12Device_CreateGraphicsPipelineState(d->device, &pd, &fx_rhi_iid_d3d12_pipeline, (void **)kept))) return FX_RHI_FAILED;
    *out = *kept;
    return FX_RHI_OK;
}
