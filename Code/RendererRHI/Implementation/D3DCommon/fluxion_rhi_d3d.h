/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What the Direct3D 11 and 12 backends share: DXGI (the factory, the card,
 * its name, presenting), the format table, the state enums both APIs number
 * alike, and HLSL compiled once and kept in the device's shader cache.
 *
 * The DLLs are opened through Fluxion D3D, from System32 only; the COM calls
 * are the Windows SDK's C macros. The interface ids are this library's own
 * copies, so nothing links dxguid. */
#ifndef FLUXION_RHI_D3D_H
#define FLUXION_RHI_D3D_H

#ifndef COBJMACROS
# define COBJMACROS
#endif
#ifndef WIN32_LEAN_AND_MEAN
# define WIN32_LEAN_AND_MEAN
#endif
#include <dxgi1_6.h>
#include <d3dcommon.h>

#include "fluxion_d3d.h"
#include "../fluxion_rhi_internal.h"

/* The interface ids asked for by name. */
static const GUID fx_rhi_iid_texture2d = {0x6f15aaf2, 0xd208, 0x4e89, {0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c}};
static const GUID fx_rhi_iid_context1 = {0xbb2c6faa, 0xb5fb, 0x4082, {0x8e, 0x6b, 0x38, 0x8b, 0x8c, 0xfa, 0x90, 0xe1}};
static const GUID fx_rhi_iid_factory2 = {0x50c83a1c, 0xe072, 0x4c48, {0x87, 0xb0, 0x36, 0x30, 0xfa, 0x36, 0xa6, 0xd0}};
static const GUID fx_rhi_iid_swap_chain3 = {0x94d99bdb, 0xf1f8, 0x4ab0, {0xb2, 0x36, 0x7d, 0xa0, 0x17, 0x0e, 0xda, 0xb1}};
static const GUID fx_rhi_iid_output6 = {0x068346e8, 0xaaec, 0x4b84, {0xad, 0xd7, 0x13, 0x7f, 0x51, 0x3f, 0x77, 0xa1}};

#define FX_RHI_D3D_UNIFORM_ALIGNMENT 256
/* D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, which a raw view in 11 keeps too. */
#define FX_RHI_D3D_STORAGE_ALIGNMENT 16

/* ---- DXGI --------------------------------------------------------------- */

typedef struct fx_rhi_dxgi {
    fx_d3d_dxgi lib;
    IDXGIFactory1 *factory;
    IDXGIAdapter3 *card; /* the one the device runs on, once its memory was asked for */
    bool tearing; /* the system lets a frame go up without waiting */
} fx_rhi_dxgi;

fx_rhi_result fx_rhi_dxgi_open(fx_rhi_dxgi *dxgi, bool debug);
void fx_rhi_dxgi_close(fx_rhi_dxgi *dxgi);
/* The card asked for where a machine has two (by preference, Windows 10
 * 1803 on): the fastest or the one that saves power; NULL for the default. */
IDXGIAdapter1 *fx_rhi_dxgi_preferred(fx_rhi_dxgi *dxgi, fx_rhi_adapter adapter);
/* The card whose LUID is luid (LowPart in the low 32 bits); NULL where none has it. */
IDXGIAdapter1 *fx_rhi_dxgi_by_luid(fx_rhi_dxgi *dxgi, uint64_t luid);
/* How full the card whose LUID is luid is, and what the system lets this program still take of it. */
bool fx_rhi_dxgi_memory(fx_rhi_dxgi *dxgi, uint64_t luid, fx_rhi_memory *out);
/* The card's name for the log line: adapter's, the first one's where NULL. */
void fx_rhi_dxgi_name(fx_rhi_dxgi *dxgi, IDXGIAdapter1 *adapter, bool software, char out[128]);
/* A swap chain's buffers: one on the screen, one waiting to be and one to draw
 * into, so that the card begins a frame without waiting for the screen to let
 * go of the one before. */
enum { FX_RHI_BACK_BUFFERS = 3 };
/* A flip-model swap chain of RGBA8 buffers on hwnd, for device (11) or
 * queue (12). */
fx_rhi_result fx_rhi_dxgi_swap_chain(fx_rhi_dxgi *dxgi, IUnknown *device, uintptr_t hwnd, uint32_t width, uint32_t height,
                                     IDXGISwapChain1 **out, uint32_t *flags);
fx_rhi_result fx_rhi_dxgi_present(IDXGISwapChain1 *chain, uint32_t flags, fx_rhi_present_mode mode);
/* DEVICE_LOST for each of the ways DXGI says that the card stopped. */
fx_rhi_result fx_rhi_dxgi_result(HRESULT hr);
/* Why a card stopped, in words, and how much of it was free; `left` may be NULL. */
void fx_rhi_d3d_tell_stopped(HRESULT reason, const fx_rhi_memory *left, char *out, size_t size);
/* The colour spaces besides sRGB the chain presents in where it is now, a bit
 * each; what a surface in a space is drawn in. */
uint32_t fx_rhi_dxgi_color_spaces(IDXGISwapChain1 *chain);
fx_rhi_format fx_rhi_dxgi_surface_format(fx_rhi_color_space space);
/* The chain's buffers remade in the space's format, and the space said: the
 * caller has let go of every buffer first. UNSUPPORTED, back in sRGB, where
 * the chain does not present in it after all. */
fx_rhi_result fx_rhi_dxgi_set_color_space(IDXGISwapChain1 *chain, uint32_t flags, fx_rhi_color_space space);

/* ---- Formats and state -------------------------------------------------- */

/* The resource is typeless for depth, written as one format and read as another. */
typedef struct fx_rhi_d3d_format { DXGI_FORMAT resource, srv, target; } fx_rhi_d3d_format;

/* NULL for what Direct3D has not got: ETC2 and ASTC. */
const fx_rhi_d3d_format *fx_rhi_d3d_format_of(fx_rhi_format format);
DXGI_FORMAT fx_rhi_d3d_vertex_format(fx_rhi_vertex_format format);
D3D_PRIMITIVE_TOPOLOGY fx_rhi_d3d_topology(fx_rhi_topology topology);
/* D3D11_ and D3D12_ numbers alike. */
uint32_t fx_rhi_d3d_blend(fx_rhi_blend_factor factor);
uint32_t fx_rhi_d3d_blend_op(fx_rhi_blend_op op);
uint32_t fx_rhi_d3d_compare(fx_rhi_compare compare); /* DEFAULT: LESS */
uint32_t fx_rhi_d3d_address(fx_rhi_wrap wrap);
uint32_t fx_rhi_d3d_filter(const fx_rhi_sampler_desc *desc);
void fx_rhi_d3d_border(fx_rhi_border_color border, float out[4]);
/* round_up(size, block). */
static inline uint32_t fx_rhi_d3d_round_up(uint32_t size, uint32_t block) { return (size + block - 1) / block * block; }

/* ---- HLSL --------------------------------------------------------------- */

typedef struct fx_rhi_hlsl {
    fx_d3d_compiler compiler; /* loaded the first time a stage is compiled */
    bool compiler_loaded;
    bool has_cache;
    fx_rhi_shader_cache cache;
    fx_rhi_hlsl_optimization optimization;
} fx_rhi_hlsl;

/* A stage's bytecode, held where it came from: the cache's bytes or a blob. */
typedef struct fx_rhi_hlsl_code {
    const void *bytes;
    size_t size;
    void *blob;          /* the compiler's, or NULL */
    const void *cached;  /* the cache's, or NULL */
} fx_rhi_hlsl_code;

void fx_rhi_hlsl_init(fx_rhi_hlsl *hlsl, const fx_rhi_device_desc *desc);
void fx_rhi_hlsl_close(fx_rhi_hlsl *hlsl);
/* SHA-256 of what is compiled and how: both backends read each other's. */
void fx_rhi_hlsl_key(const char *source, size_t size, const char *target, fx_rhi_hlsl_optimization optimization, uint8_t key[32]);
/* A DXBC container as far as its header goes: "DXBC" and its own length. */
bool fx_rhi_hlsl_is_dxbc(const void *bytes, size_t size);
/* source for target ("vs_5_0"), from the cache or compiled and kept there. */
fx_rhi_result fx_rhi_hlsl_stage(fx_rhi_hlsl *hlsl, const char *source, const char *target, fx_rhi_hlsl_optimization optimization,
                                fx_rhi_log *log, fx_rhi_hlsl_code *out);
void fx_rhi_hlsl_release(fx_rhi_hlsl *hlsl, fx_rhi_hlsl_code *code);

#endif
