/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Shaders from DXIL, or HLSL (or the cache's bytecode); pipeline states over
 * them, drawing, drawing meshlets or dispatching, kept in the pipeline
 * library between runs; and the one that draws a level of a chain from the
 * level above. */
#include "fluxion_rhi_d3d12.h"

#include <limits.h>

/* HLSL in shader model 5.0, the bytes Direct3D 11 compiles too and finds in
 * the cache under the same key; 5.1 where 5.0 cannot say it: a register
 * space (the bindless tables'), or a pixel shader's read-write resource,
 * which 5.0 puts in the render targets' slots. fxc has no task or mesh
 * stage. */
static const char *target_of(uint32_t stage, const char *source) {
    static const char *const plain[D3D12_STAGES] = {"vs_5_0", "ps_5_0", "cs_5_0", NULL, NULL};
    static const char *const spaced[D3D12_STAGES] = {"vs_5_1", "ps_5_1", "cs_5_1", NULL, NULL};
    bool needs_5_1 = strstr(source, "space") || (stage == D3D12_PS && strstr(source, "RW"));
    return (needs_5_1 ? spaced : plain)[stage];
}

/* A program's stages are all DXIL or all HLSL: DXIL where any is given.
 * Task and mesh stages are DXIL only. */
fx_rhi_result fx_rhi__d3d12_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    static const uint32_t stage_bits[D3D12_STAGES] = {FX_RHI_STAGE_VERTEX, FX_RHI_STAGE_FRAGMENT, FX_RHI_STAGE_COMPUTE, FX_RHI_STAGE_TASK, FX_RHI_STAGE_MESH};
    d3d12_device *d = impl;
    const fx_rhi_shader_bytes *x = &desc->dxil;
    const void *dxil[D3D12_STAGES] = {x->vertex, x->fragment, x->compute, x->task, x->mesh};
    const size_t sizes[D3D12_STAGES] = {x->vertex_size, x->fragment_size, x->compute_size, x->task_size, x->mesh_size};
    const char *hlsl[D3D12_STAGES] = {desc->hlsl.vertex, desc->hlsl.fragment, desc->hlsl.compute, desc->hlsl.task, desc->hlsl.mesh};
    uint32_t stages = fx_rhi_shader_stages(desc);
    bool by_dxil = false;
    for (uint32_t i = 0; i < D3D12_STAGES; i++) by_dxil |= dxil[i] != NULL;
    if (by_dxil && d->shader_model < D3D_SHADER_MODEL_6_0) {
        fx_rhi_log_print(log, "fluxion-rhi: this Direct3D 12 device takes no DXIL (shader model 6)");
        return FX_RHI_SHADER_FAILED;
    }
    d3d12_shader *s = calloc(1, sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    fx_rhi_result r = FX_RHI_OK;
    for (uint32_t i = 0; i < D3D12_STAGES && !r; i++) {
        if (!(stages & stage_bits[i])) continue;
        if (by_dxil && dxil[i]) {
            if (!(s->dxil[i] = malloc(sizes[i]))) r = FX_RHI_OUT_OF_MEMORY;
            else memcpy(s->dxil[i], dxil[i], sizes[i]), s->code[i] = (fx_rhi_hlsl_code){s->dxil[i], sizes[i], NULL, NULL};
        } else if (by_dxil || !hlsl[i] || !target_of(i, hlsl[i])) {
            fx_rhi_log_print(log, by_dxil  ? "fluxion-rhi: a program's stages are all DXIL or all HLSL, and one has no DXIL"
                                  : !hlsl[i] ? "fluxion-rhi: the Direct3D 12 backend needs fx_rhi_shader_desc.dxil or .hlsl, and neither was given"
                                             : "fluxion-rhi: the Direct3D 12 backend takes task and mesh stages as DXIL only");
            r = FX_RHI_SHADER_FAILED;
        } else {
            r = fx_rhi_hlsl_stage(&d->hlsl, hlsl[i], target_of(i, hlsl[i]), desc->hlsl_optimization, log, &s->code[i]);
        }
    }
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
    for (uint32_t i = 0; i < D3D12_STAGES; i++) {
        if (!s->dxil[i]) fx_rhi_hlsl_release(&d->hlsl, &s->code[i]);
        free(s->dxil[i]);
    }
    free(s);
}

/* ---- The pipeline library ----------------------------------------------- */

static const char library_magic[8] = {'F', 'X', 'D', '3', 'P', 'L', '0', '2'};
/* What stands before the library's own bytes, the magic and then nothing: so
 * long that they start as straight as the cache's memory does. */
enum { LIBRARY_HEADER = 64 };

static bool make_library(d3d12_device *d, ID3D12Device1 *device1, const void *bytes, size_t size) {
    if (SUCCEEDED(ID3D12Device1_CreatePipelineLibrary(device1, bytes, size, &fx_rhi_iid_d3d12_library, (void **)&d->library))) return true;
    d->library = NULL;
    return false;
}

/* Under a key of the card: one another card or driver wrote is turned down
 * as it is opened, and an empty one made instead. The cache's bytes are
 * read as long as the library lives, and not copied. Without a cache to keep
 * it in there is none, only the knowing that one can be made. */
void fx_rhi__d3d12_open_library(d3d12_device *d, const fx_rhi_shader_cache *cache) {
    ID3D12Device1 *device1 = NULL;
    if (FAILED(ID3D12Device_QueryInterface(d->device, &fx_rhi_iid_d3d12_device1, (void **)&device1))) return;
    fx_rhi_sha256 h;
    fx_rhi_sha256_init(&h);
    static const char tag[] = "fluxion-rhi d3d12 pipeline library FXD3PL02";
    fx_rhi_sha256_update(&h, tag, sizeof tag); /* the NUL too */
    fx_rhi_sha256_update(&h, d->renderer, strlen(d->renderer));
    /* The root signature with a ray scene in it is another: so are its pipelines. */
    static const char with_rays[] = "with a ray scene";
    if (d->rays.queries) fx_rhi_sha256_update(&h, with_rays, sizeof with_rays);
    fx_rhi_sha256_final(&h, d->library_key);
    const void *kept = NULL;
    size_t size = 0;
    if (cache && cache->load && cache->store) {
        d->cache = *cache, d->has_cache = true;
        if (!cache->load(cache->context, d->library_key, &kept, &size)) kept = NULL;
    }
    if (kept && size > LIBRARY_HEADER && !memcmp(kept, library_magic, sizeof library_magic) &&
        make_library(d, device1, (const uint8_t *)kept + LIBRARY_HEADER, size - LIBRARY_HEADER))
        d->library_kept = kept;
    else if (kept && cache->release) cache->release(cache->context, kept);
    d->keeps_pipelines = d->library || make_library(d, device1, NULL, 0);
    if (d->library && !d->has_cache) D3D12_RELEASE(d->library), d->library = NULL;
    if (d->library && FAILED(ID3D12PipelineLibrary_QueryInterface(d->library, &fx_rhi_iid_d3d12_library1, (void **)&d->library1))) d->library1 = NULL;
    ID3D12Device1_Release(device1);
}

/* Nothing is stored between the asking of its size and its writing out. What
 * could not be written out stays unsaved, for the next time. */
void fx_rhi__d3d12_save_library(d3d12_device *d) {
    if (!d->pipelines_unsaved || !d->library) return;
    AcquireSRWLockExclusive(&d->storing);
    uint32_t saved = d->pipelines_unsaved;
    SIZE_T size = ID3D12PipelineLibrary_GetSerializedSize(d->library);
    uint8_t *bytes = size ? calloc(1, LIBRARY_HEADER + size) : NULL;
    bool written = bytes && SUCCEEDED(ID3D12PipelineLibrary_Serialize(d->library, bytes + LIBRARY_HEADER, size));
    ReleaseSRWLockExclusive(&d->storing);
    if (written) {
        memcpy(bytes, library_magic, sizeof library_magic);
        d->cache.store(d->cache.context, d->library_key, bytes, LIBRARY_HEADER + size);
        d->pipelines_unsaved -= saved;
    }
    free(bytes);
}

/* A pipeline's name in the library: a hash of what makes it, in hex. */
typedef struct d3d12_name { WCHAR text[65]; } d3d12_name;

static void hash_word(fx_rhi_sha256 *h, uint32_t word) { fx_rhi_sha256_update(h, &word, sizeof word); }

static void hash_code(fx_rhi_sha256 *h, D3D12_SHADER_BYTECODE code) {
    hash_word(h, (uint32_t)code.BytecodeLength);
    if (code.BytecodeLength) fx_rhi_sha256_update(h, code.pShaderBytecode, code.BytecodeLength);
}

static const char digits[] = "0123456789abcdef";
static uint32_t digit_of(WCHAR c) { return c <= '9' ? c - '0' : c - 'a' + 10u; }

static d3d12_name name_of(fx_rhi_sha256 *h) {
    uint8_t key[32];
    fx_rhi_sha256_final(h, key);
    d3d12_name name;
    for (uint32_t i = 0; i < sizeof key; i++) name.text[2 * i] = (WCHAR)digits[key[i] >> 4], name.text[2 * i + 1] = (WCHAR)digits[key[i] & 15];
    name.text[2 * sizeof key] = 0;
    return name;
}

/* What a drawing pipeline state is made of, field by field: its structs
 * have padding a hash of their bytes would read. */
static d3d12_name graphics_name(const D3D12_GRAPHICS_PIPELINE_STATE_DESC *pd, D3D12_SHADER_BYTECODE task, D3D12_SHADER_BYTECODE mesh) {
    fx_rhi_sha256 h;
    fx_rhi_sha256_init(&h);
    static const char tag[] = "graphics";
    fx_rhi_sha256_update(&h, tag, sizeof tag);
    D3D12_SHADER_BYTECODE stages[] = {pd->VS, pd->PS, task, mesh};
    for (size_t i = 0; i < sizeof stages / sizeof stages[0]; i++) hash_code(&h, stages[i]);
    const D3D12_RENDER_TARGET_BLEND_DESC *b = &pd->BlendState.RenderTarget[0];
    const uint32_t words[] = {b->BlendEnable, b->SrcBlend, b->DestBlend, b->BlendOp, b->SrcBlendAlpha, b->DestBlendAlpha, b->BlendOpAlpha,
                              b->RenderTargetWriteMask, pd->DepthStencilState.DepthEnable, pd->DepthStencilState.DepthWriteMask,
                              pd->DepthStencilState.DepthFunc, pd->PrimitiveTopologyType, pd->NumRenderTargets, pd->DSVFormat, pd->SampleDesc.Count,
                              pd->SampleMask, pd->InputLayout.NumElements};
    fx_rhi_sha256_update(&h, words, sizeof words);
    fx_rhi_sha256_update(&h, &pd->RasterizerState, sizeof pd->RasterizerState); /* words throughout */
    fx_rhi_sha256_update(&h, pd->RTVFormats, sizeof pd->RTVFormats);
    for (UINT i = 0; i < pd->InputLayout.NumElements; i++) {
        const D3D12_INPUT_ELEMENT_DESC *e = &pd->InputLayout.pInputElementDescs[i];
        const uint32_t element[] = {e->SemanticIndex, e->Format, e->InputSlot, e->AlignedByteOffset, e->InputSlotClass, e->InstanceDataStepRate};
        fx_rhi_sha256_update(&h, element, sizeof element);
    }
    return name_of(&h);
}

/* Meshlets' state as a stream, every subobject aligned as a pointer is. */
#define D3D12_SUBOBJECT(type)                                                                                                                  \
    struct {                                                                                                                                   \
        _Alignas(void *) D3D12_PIPELINE_STATE_SUBOBJECT_TYPE kind;                                                                             \
        type value;                                                                                                                            \
    }
typedef struct d3d12_mesh_stream {
    D3D12_SUBOBJECT(ID3D12RootSignature *) root;
    D3D12_SUBOBJECT(D3D12_SHADER_BYTECODE) task, mesh, pixel;
    D3D12_SUBOBJECT(D3D12_BLEND_DESC) blend;
    D3D12_SUBOBJECT(UINT) sample_mask;
    D3D12_SUBOBJECT(D3D12_RASTERIZER_DESC) rasterizer;
    D3D12_SUBOBJECT(D3D12_DEPTH_STENCIL_DESC) depth;
    D3D12_SUBOBJECT(D3D12_PRIMITIVE_TOPOLOGY_TYPE) topology;
    D3D12_SUBOBJECT(struct D3D12_RT_FORMAT_ARRAY) targets;
    D3D12_SUBOBJECT(DXGI_FORMAT) depth_format;
    D3D12_SUBOBJECT(DXGI_SAMPLE_DESC) samples;
} d3d12_mesh_stream;

enum { MADE_GRAPHICS, MADE_COMPUTE, MADE_STREAM };

static HRESULT load_state(d3d12_device *d, const d3d12_name *name, int kind, const void *desc, ID3D12PipelineState **out) {
    const GUID *iid = &fx_rhi_iid_d3d12_pipeline;
    SRWLOCK *lock = &d->loading[digit_of(name->text[0])];
    HRESULT hr = E_FAIL;
    AcquireSRWLockExclusive(lock);
    if (kind == MADE_GRAPHICS) hr = ID3D12PipelineLibrary_LoadGraphicsPipeline(d->library, name->text, desc, iid, (void **)out);
    if (kind == MADE_COMPUTE) hr = ID3D12PipelineLibrary_LoadComputePipeline(d->library, name->text, desc, iid, (void **)out);
    if (kind == MADE_STREAM && d->library1) hr = ID3D12PipelineLibrary1_LoadPipeline(d->library1, name->text, desc, iid, (void **)out);
    ReleaseSRWLockExclusive(lock);
    return hr;
}

static void store_state(d3d12_device *d, const d3d12_name *name, ID3D12PipelineState *state) {
    AcquireSRWLockShared(&d->storing);
    if (SUCCEEDED(ID3D12PipelineLibrary_StorePipeline(d->library, name->text, state))) d->pipelines_unsaved++, d->quiet_frames = 0;
    ReleaseSRWLockShared(&d->storing);
}

/* From the library where it is there; else made, beside whatever other
 * threads make, and put there. */
static HRESULT make_state(d3d12_device *d, const d3d12_name *name, int kind, const void *desc, ID3D12PipelineState **out) {
    const GUID *iid = &fx_rhi_iid_d3d12_pipeline;
    HRESULT hr = name ? load_state(d, name, kind, desc, out) : E_FAIL;
    if (SUCCEEDED(hr)) return hr;
    if (kind == MADE_GRAPHICS) hr = ID3D12Device_CreateGraphicsPipelineState(d->device, desc, iid, (void **)out);
    if (kind == MADE_COMPUTE) hr = ID3D12Device_CreateComputePipelineState(d->device, desc, iid, (void **)out);
    if (kind == MADE_STREAM) hr = ID3D12Device2_CreatePipelineState(d->device2, desc, iid, (void **)out);
    if (SUCCEEDED(hr) && name && (kind != MADE_STREAM || d->library1)) store_state(d, name, *out);
    return hr;
}

static HRESULT make_mesh_state(d3d12_device *d, const d3d12_name *name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC *pd, const d3d12_shader *s,
                               ID3D12PipelineState **out) {
    const fx_rhi_hlsl_code *task = &s->code[D3D12_AS], *mesh = &s->code[D3D12_MS];
    d3d12_mesh_stream stream = {
        .root = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, pd->pRootSignature},
        .task = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_AS, {task->bytes, task->size}},
        .mesh = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, {mesh->bytes, mesh->size}},
        .pixel = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, pd->PS},
        .blend = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, pd->BlendState},
        .sample_mask = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, pd->SampleMask},
        .rasterizer = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, pd->RasterizerState},
        .depth = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL, pd->DepthStencilState},
        .topology = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, pd->PrimitiveTopologyType},
        .targets = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, {.NumRenderTargets = pd->NumRenderTargets}},
        .depth_format = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, pd->DSVFormat},
        .samples = {D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, pd->SampleDesc},
    };
    memcpy(stream.targets.value.RTFormats, pd->RTVFormats, sizeof pd->RTVFormats);
    D3D12_PIPELINE_STATE_STREAM_DESC sd = {sizeof stream, &stream};
    return make_state(d, name, MADE_STREAM, &sd, out);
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
    bool mesh = s->code[D3D12_MS].bytes != NULL;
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
    plain_state(d, &pd, &s->code[D3D12_VS], &s->code[D3D12_PS]);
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
    pd.InputLayout = (D3D12_INPUT_LAYOUT_DESC){desc->attribute_count ? elements : NULL, desc->attribute_count};
    pd.PrimitiveTopologyType = topology_type(desc->topology);
    while (pd.NumRenderTargets < FX_RHI_MAX_COLOR_ATTACHMENTS && desc->color_formats[pd.NumRenderTargets] != FX_RHI_FORMAT_NONE) {
        pd.RTVFormats[pd.NumRenderTargets] = fx_rhi_d3d_format_of(desc->color_formats[pd.NumRenderTargets])->target;
        pd.NumRenderTargets++;
    }
    if (depth) pd.DSVFormat = fx_rhi_d3d_format_of(desc->depth_format)->target;
    pd.SampleDesc.Count = desc->samples;

    d3d12_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    D3D12_SHADER_BYTECODE task = {s->code[D3D12_AS].bytes, s->code[D3D12_AS].size}, meshes = {s->code[D3D12_MS].bytes, s->code[D3D12_MS].size};
    d3d12_name name;
    if (d->library) name = graphics_name(&pd, task, meshes);
    const d3d12_name *named = d->library ? &name : NULL;
    HRESULT hr = mesh ? make_mesh_state(d, named, &pd, s, &p->pso) : make_state(d, named, MADE_GRAPHICS, &pd, &p->pso);
    if (FAILED(hr)) {
        fx_rhi_log_print(log, mesh ? "fluxion-rhi: CreatePipelineState failed for a mesh pipeline (0x%08lx)"
                                   : "fluxion-rhi: CreateGraphicsPipelineState failed (0x%08lx; an attribute the shader has no ATTRn input for is the usual reason)",
                         (unsigned long)hr);
        free(p);
        return FX_RHI_PIPELINE_FAILED;
    }
    p->mesh = mesh;
    p->topology = fx_rhi_d3d_topology(desc->topology);
    p->buffer_count = desc->buffer_count;
    for (uint32_t i = 0; i < desc->buffer_count; i++) p->strides[i] = desc->buffers[i].stride;
    if (d->debug && desc->label) p->label = _strdup(desc->label);
    *native = p;
    return FX_RHI_OK;
}

fx_rhi_result fx_rhi__d3d12_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    d3d12_device *d = impl;
    const fx_rhi_hlsl_code *cs = &((const d3d12_shader *)shader)->code[D3D12_CS];
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {d->root, {cs->bytes, cs->size}, 0, {NULL, 0}, D3D12_PIPELINE_STATE_FLAG_NONE};
    d3d12_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    d3d12_name name;
    if (d->library) {
        fx_rhi_sha256 h;
        fx_rhi_sha256_init(&h);
        static const char tag[] = "compute";
        fx_rhi_sha256_update(&h, tag, sizeof tag);
        hash_code(&h, pd.CS);
        name = name_of(&h);
    }
    HRESULT hr = make_state(d, d->library ? &name : NULL, MADE_COMPUTE, &pd, &p->pso);
    if (FAILED(hr)) {
        fx_rhi_log_print(log, "fluxion-rhi: CreateComputePipelineState failed (0x%08lx)", (unsigned long)hr);
        free(p);
        return FX_RHI_PIPELINE_FAILED;
    }
    if (d->debug && desc->label) p->label = _strdup(desc->label);
    *native = p;
    return FX_RHI_OK;
}

void fx_rhi__d3d12_destroy_pipeline(void *impl, void *native) {
    d3d12_device *d = impl;
    d3d12_pipeline *p = native;
    fx_rhi__d3d12_bury(d, p->pso);
    free(p->label);
    free(p);
}

/* A triangle over the target from three vertex ids, and the level above
 * read at the same place, filtered: Data/Base/Shaders/D3D12/, each closed with
 * the NUL the HLSL compiler's call looks for. */
static const char mip_vertex_source[] = {
#embed "../../../../Data/Base/Shaders/D3D12/mip-vertex.hlsl"
    , 0 };
static const char mip_pixel_source[] = {
#embed "../../../../Data/Base/Shaders/D3D12/mip-pixel.hlsl"
    , 0 };
static const char mip_layered_source[] = {
#embed "../../../../Data/Base/Shaders/D3D12/mip-pixel-layered.hlsl"
    , 0 };

/* Made the first time a format's chain is: its shaders through the cache. */
fx_rhi_result fx_rhi__d3d12_mip_pipeline(d3d12_device *d, fx_rhi_format format, bool layered, ID3D12PipelineState **out) {
    ID3D12PipelineState **kept = &d->mip_pipelines[format][layered];
    if (*kept) return *out = *kept, FX_RHI_OK;
    fx_rhi_log quiet = {0};
    fx_rhi_hlsl_code *pixel = layered ? &d->mip_layered : &d->mip_pixel;
    fx_rhi_result r = FX_RHI_OK;
    if (!d->mip_vertex.bytes) r = fx_rhi_hlsl_stage(&d->hlsl, mip_vertex_source, "vs_5_0", FX_RHI_HLSL_FULL, &quiet, &d->mip_vertex);
    if (!r && !pixel->bytes) r = fx_rhi_hlsl_stage(&d->hlsl, layered ? mip_layered_source : mip_pixel_source, "ps_5_0", FX_RHI_HLSL_FULL, &quiet, pixel);
    if (r) return r;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd;
    plain_state(d, &pd, &d->mip_vertex, pixel);
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = fx_rhi_d3d_format_of(format)->target;
    if (FAILED(ID3D12Device_CreateGraphicsPipelineState(d->device, &pd, &fx_rhi_iid_d3d12_pipeline, (void **)kept))) return FX_RHI_FAILED;
    *out = *kept;
    return FX_RHI_OK;
}
