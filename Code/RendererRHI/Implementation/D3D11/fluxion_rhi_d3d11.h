/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Direct3D 11 backend, inside: feature level 11.0 and up, on the fastest
 * card or on WARP.
 *
 * Every format is asked about once, when the device opens, and the caps are
 * worked out from what the runtime said. A depth texture is typeless, so the
 * pass that writes it and the one that samples it see it in their own format.
 * A dynamic or uniform buffer keeps a CPU copy and is rewritten whole with
 * WRITE_DISCARD, so a partial update never waits on the GPU. A part of a
 * uniform buffer is bound from its offset where the runtime is 11.1, and
 * copied into a slot buffer of its own where it is not. The context's state
 * is remembered between commands, so nothing is said twice in one submit.
 *
 * Compute is the context's CS stage. A storage buffer is a raw view (a
 * RWByteAddressBuffer), a storage texture a typed one, both bound only when a
 * dispatch runs: the runtime takes a view out of a stage when its resource is
 * bound for writing elsewhere, so a barrier and a pass take them out first
 * and the next dispatch puts them back. An indirect draw of many is as many
 * calls: 11 has no draw count. */
#ifndef FLUXION_RHI_D3D11_H
#define FLUXION_RHI_D3D11_H

#include "../D3DCommon/fluxion_rhi_d3d.h"
#include <d3d11_1.h>

#include "../fluxion_rhi_patience.h"
#include "../fluxion_rhi_readback.h"
#include "../fluxion_rhi_timing.h"

enum {
    D3D11_VERTEX_SLOTS = 8,
    D3D11_UNIFORM_SLOTS = D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT,
    D3D11_ELEMENTS = 32,
    D3D11_STORAGE_SLOTS = FX_RHI_MAX_STORAGE_BUFFERS + FX_RHI_MAX_STORAGE_TEXTURES,
};

/* The stages a uniform buffer is bound to: vertex and pixel, or compute. */
enum { D3D11_GRAPHICS = 0, D3D11_COMPUTE = 1 };

/* What CheckFormatSupport said of a format's view and target formats, and a
 * bit per power of two of samples it has a quality level for. */
typedef struct d3d11_probe { UINT srv, target; uint8_t multisample; } d3d11_probe;

/* A storage view of part of a buffer, made the first time it is bound. */
typedef struct d3d11_range { uint32_t offset, size; ID3D11UnorderedAccessView *view; } d3d11_range;

typedef struct d3d11_buffer {
    ID3D11Buffer *buffer;
    size_t size;
    uint8_t *shadow; /* the CPU's copy of a dynamic buffer */
    ID3D11UnorderedAccessView *uav; /* all of a storage buffer, raw */
    d3d11_range *ranges;
    uint32_t range_count, range_capacity;
} d3d11_buffer;

/* A view a pass draws through (a render target, or depth-stencil for depth),
 * or a level a dispatch writes. */
typedef struct d3d11_target { uint32_t mip, layer; ID3D11View *view; } d3d11_target;

typedef struct d3d11_texture {
    ID3D11Resource *resource; /* a Texture2D (also a cube or array) or a Texture3D */
    fx_rhi_dimension dimension;
    uint32_t width, height, depth_or_layers, mip_levels, samples;
    fx_rhi_format format;
    const fx_rhi_d3d_format *native;
    ID3D11ShaderResourceView *srv; /* sampled, or filled by GenerateMips */
    d3d11_target *targets;
    uint32_t target_count, target_capacity;
    d3d11_target *storage; /* unordered access views, a level each */
    uint32_t storage_count, storage_capacity;
} d3d11_texture;

typedef struct d3d11_sampler { ID3D11SamplerState *state; } d3d11_sampler;

typedef struct d3d11_shader {
    ID3D11VertexShader *vertex;
    ID3D11PixelShader *pixel;
    ID3D11ComputeShader *compute;
    fx_rhi_hlsl_code vertex_code; /* CreateInputLayout checks a layout against it */
} d3d11_shader;

typedef struct d3d11_pipeline {
    ID3D11InputLayout *layout; /* NULL: no attributes */
    ID3D11VertexShader *vertex;
    ID3D11PixelShader *pixel;
    ID3D11BlendState *blend;
    ID3D11RasterizerState *rasterizer;
    ID3D11DepthStencilState *depth;
    D3D_PRIMITIVE_TOPOLOGY topology;
    UINT strides[D3D11_VERTEX_SLOTS];
    ID3D11ComputeShader *compute; /* a compute pipeline's, with nothing else */
} d3d11_pipeline;

typedef struct d3d11_surface {
    IDXGISwapChain1 *chain;
    ID3D11Texture2D *back_buffer; /* buffer zero, what a flip chain draws into */
    ID3D11RenderTargetView *rtv;
    uint32_t width, height;
    uint32_t flags; /* the chain's, which every resize says again */
    fx_rhi_color_space space;
} d3d11_surface;

/* What the context was last told in this submit; a bit of known for what has
 * no pointer to be zero. */
enum { SAID_LAYOUT = 1, SAID_TOPOLOGY = 2, SAID_INDEX = 4 };
typedef struct d3d11_vertex_said { ID3D11Buffer *buffer; UINT stride, offset; } d3d11_vertex_said;
typedef struct d3d11_uniform_said { ID3D11Buffer *buffer; UINT first, count; } d3d11_uniform_said;
typedef struct d3d11_said {
    uint32_t known;
    uint32_t vertex_known; /* a bit per slot */
    ID3D11InputLayout *layout;
    ID3D11VertexShader *vertex;
    ID3D11PixelShader *pixel;
    ID3D11BlendState *blend;
    ID3D11RasterizerState *rasterizer;
    ID3D11DepthStencilState *depth;
    D3D_PRIMITIVE_TOPOLOGY topology;
    ID3D11Buffer *index;
    DXGI_FORMAT index_format;
    d3d11_vertex_said vertex_slots[D3D11_VERTEX_SLOTS];
    d3d11_uniform_said uniforms[D3D11_UNIFORM_SLOTS];
    ID3D11ShaderResourceView *views[FX_RHI_MAX_TEXTURE_SLOTS];
    ID3D11SamplerState *samplers[FX_RHI_MAX_TEXTURE_SLOTS];
} d3d11_said;

/* What dispatches have bound: the uniforms and samplers as said, the views
 * as asked for, set into the context at a dispatch (a barrier or a pass may
 * have taken them out), and the resource each view is of. */
typedef struct d3d11_dispatching {
    ID3D11ComputeShader *shader;
    d3d11_uniform_said uniforms[D3D11_UNIFORM_SLOTS];
    ID3D11SamplerState *samplers[FX_RHI_MAX_TEXTURE_SLOTS];
    ID3D11ShaderResourceView *views[FX_RHI_MAX_TEXTURE_SLOTS];
    ID3D11UnorderedAccessView *storage[D3D11_STORAGE_SLOTS];
    const void *view_of[FX_RHI_MAX_TEXTURE_SLOTS];
    const void *storage_of[D3D11_STORAGE_SLOTS];
    bool views_set, storage_set; /* the context holds some */
    bool views_dirty, storage_dirty;
} d3d11_dispatching;

typedef struct d3d11_resolve { ID3D11Resource *source, *destination; DXGI_FORMAT format; } d3d11_resolve;
typedef struct d3d11_binding { ID3D11Buffer *buffer; UINT offset; } d3d11_binding;

typedef struct d3d11_device {
    fx_rhi_dxgi dxgi;
    fx_d3d_d3d11 lib;
    fx_rhi_hlsl hlsl;
    ID3D11Device *device;
    ID3D11DeviceContext *context;
    ID3D11DeviceContext1 *context1; /* NULL before 11.1 */
    ID3D11Buffer *range_buffers[2][D3D11_UNIFORM_SLOTS]; /* without 11.1: a part copied in, per stage */
    uint32_t level;     /* the feature level */
    uint32_t uav_slots; /* 8 at 11.0; 11.1 has room for storage textures too */
    bool debug;
    char renderer[128];
    char fault[256]; /* what was told of a card that stopped; "" while it goes */
    IDXGIDevice2 *dxgi_device; /* says when the card has done what it was given; NULL before Windows 8 */
    HANDLE waiting;            /* what a wait for that sleeps on */
    fx_rhi__patience patience;
    fx_rhi_teller teller;
    d3d11_probe probes[FX_RHI_FORMAT_COUNT];
    fx_rhi_caps caps;

    /* Per submit. */
    bool in_pass;
    d3d11_dispatching dispatching;
    d3d11_pipeline *pipeline;
    uint32_t target_width, target_height;
    d3d11_binding vertex_bindings[D3D11_VERTEX_SLOTS];
    bool bindings_dirty;
    d3d11_said said;
    uint32_t views_bound; /* the slots below which a view may be bound */
    d3d11_resolve resolves[FX_RHI_MAX_COLOR_ATTACHMENTS];
    uint32_t resolve_count;

    bool timed;
    ID3D11Query *stamps[FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS];
    ID3D11Query *disjoint[FX_RHI_TIMING_SETS];
    fx_rhi_timing_ring timing;
} d3d11_device;

/* A COM object's IUnknown, for the calls every one of them answers. */
#define D3D11_RELEASE(object) ((object) ? (void)IUnknown_Release((IUnknown *)(object)) : (void)0)

/* Across files. */
fx_rhi_format_support fx_rhi__d3d11_support(fx_rhi_format format, const d3d11_probe *probe);
bool fx_rhi__d3d11_dimension_ok(const d3d11_probe *probe, fx_rhi_dimension dimension);
fx_rhi_result fx_rhi__d3d11_target_view(d3d11_device *d, d3d11_texture *t, uint32_t mip, uint32_t layer, ID3D11View **out);
fx_rhi_result fx_rhi__d3d11_storage_view(d3d11_device *d, d3d11_texture *t, uint32_t mip, ID3D11UnorderedAccessView **out);
fx_rhi_result fx_rhi__d3d11_range_view(d3d11_device *d, d3d11_buffer *b, uint32_t offset, uint32_t size, ID3D11UnorderedAccessView **out);

/* The vtable's. */
fx_rhi_result fx_rhi__d3d11_create_buffer(void *impl, const fx_rhi_buffer_desc *desc, void **native);
void fx_rhi__d3d11_destroy_buffer(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_update_buffer(void *impl, void *native, size_t offset, const void *bytes, size_t size);
fx_rhi_result fx_rhi__d3d11_read_buffer(void *impl, void *native, size_t offset, void *out, size_t size);
fx_rhi_result fx_rhi__d3d11_read_later(void *impl, void *native, size_t offset, size_t size, void **out);
bool fx_rhi__d3d11_take_later(void *impl, void *pending, void *out, size_t size);
void fx_rhi__d3d11_drop_later(void *impl, void *pending);
fx_rhi_result fx_rhi__d3d11_create_texture(void *impl, const fx_rhi_texture_desc *desc, void **native);
void fx_rhi__d3d11_destroy_texture(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_wrap_texture(void *impl, const fx_rhi_outside_texture_desc *desc, void **native);
bool fx_rhi__d3d11_opens_shared(const d3d11_device *d);
fx_rhi_result fx_rhi__d3d11_open_shared_texture(void *impl, uintptr_t handle, const fx_rhi_texture_desc *desc, void **native);
fx_rhi_result fx_rhi__d3d11_open_shared_fence(void *impl, uintptr_t handle, void **native);
void fx_rhi__d3d11_destroy_shared_fence(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_signal_shared_fence(void *impl, void *native, uint64_t value);
uint64_t fx_rhi__d3d11_shared_fence_value(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_write_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, const fx_rhi_texture_region *region,
                                          const void *bytes, size_t row_pitch, size_t slice_pitch);
fx_rhi_result fx_rhi__d3d11_read_texture(void *impl, void *native, const fx_rhi_texture_entry *entry, fx_rhi_subresource sub, void *out);
fx_rhi_result fx_rhi__d3d11_create_sampler(void *impl, const fx_rhi_sampler_desc *desc, void **native);
void fx_rhi__d3d11_destroy_sampler(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_create_shader(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native);
void fx_rhi__d3d11_destroy_shader(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_create_pipeline(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
fx_rhi_result fx_rhi__d3d11_create_compute_pipeline(void *impl, const fx_rhi_compute_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native);
void fx_rhi__d3d11_destroy_pipeline(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_create_surface(void *impl, const fx_rhi_surface_desc *desc, void **native);
void fx_rhi__d3d11_destroy_surface(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_resize_surface(void *impl, void *native, uint32_t width, uint32_t height);
void fx_rhi__d3d11_surface_size(void *impl, void *native, uint32_t size[2]);
fx_rhi_result fx_rhi__d3d11_present(void *impl, void *native, fx_rhi_present_mode mode);
uint32_t fx_rhi__d3d11_color_spaces(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_set_color_space(void *impl, void *native, fx_rhi_color_space space);
fx_rhi_format fx_rhi__d3d11_surface_format(void *impl, void *native);
fx_rhi_result fx_rhi__d3d11_submit(void *impl, fx_rhi_device *device, const fx_rhi_command *commands, size_t count, const fx_rhi_pass_desc *passes);

#endif
