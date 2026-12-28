/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include "fluxion_rhi_d3d.h"
#include "../fluxion_rhi_timing.h"

#include <stdio.h>

/* ---- DXGI --------------------------------------------------------------- */

fx_rhi_result fx_rhi_dxgi_open(fx_rhi_dxgi *dxgi, bool debug) {
    memset(dxgi, 0, sizeof *dxgi);
    if (FX_D3D_FAILED(fx_d3d_dxgi_load(&dxgi->lib))) return FX_RHI_NO_DEVICE;
    void *factory = NULL;
    /* The debug factory is Graphics Tools', an optional Windows feature. */
    if ((!debug || FX_D3D_FAILED(fx_d3d_dxgi_create_factory(&dxgi->lib, 1, &factory))) &&
        FX_D3D_FAILED(fx_d3d_dxgi_create_factory(&dxgi->lib, 0, &factory))) {
        fx_d3d_dxgi_unload(&dxgi->lib);
        return FX_RHI_NO_DEVICE;
    }
    dxgi->factory = factory;
    dxgi->tearing = fx_d3d_dxgi_allows_tearing(factory) != 0;
    return FX_RHI_OK;
}

void fx_rhi_dxgi_close(fx_rhi_dxgi *dxgi) {
    fx_d3d_release(dxgi->card);
    fx_d3d_release(dxgi->factory);
    fx_d3d_dxgi_unload(&dxgi->lib);
}

/* What Windows calls the default card is, for a program it was told nothing
 * of, the one that saves power: on a laptop, the one in the processor. So it
 * is asked by name: DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE or MINIMUM_POWER. */
IDXGIAdapter1 *fx_rhi_dxgi_preferred(fx_rhi_dxgi *dxgi, fx_rhi_adapter adapter) {
    enum { MINIMUM_POWER = 1, HIGH_PERFORMANCE = 2 };
    uint32_t preference = adapter == FX_RHI_ADAPTER_LOW_POWER ? MINIMUM_POWER : HIGH_PERFORMANCE;
    void *found = NULL;
    return FX_D3D_SUCCEEDED(fx_d3d_dxgi_adapter_by_preference(dxgi->factory, 0, preference, &found)) ? found : NULL;
}

/* The cards are walked by index, as adapters are never many, and each one's LUID read. */
IDXGIAdapter1 *fx_rhi_dxgi_by_luid(fx_rhi_dxgi *dxgi, uint64_t luid) {
    void *adapter;
    for (uint32_t index = 0; FX_D3D_SUCCEEDED(fx_d3d_dxgi_adapter(dxgi->factory, index, &adapter)); index++) {
        fx_d3d_adapter_info info;
        if (FX_D3D_SUCCEEDED(fx_d3d_dxgi_describe(adapter, &info)) && (uint64_t)info.luid == luid) return adapter;
        fx_d3d_release(adapter);
    }
    return NULL;
}

bool fx_rhi_dxgi_memory(fx_rhi_dxgi *dxgi, uint64_t luid, fx_rhi_memory *out) {
    static const GUID iid_adapter3 = {0x645967a4, 0x1392, 0x4310, {0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd}};
    memset(out, 0, sizeof *out);
    if (!dxgi->card) {
        IDXGIAdapter1 *found = fx_rhi_dxgi_by_luid(dxgi, luid);
        if (!found) return false;
        if (FAILED(IDXGIAdapter1_QueryInterface(found, &iid_adapter3, (void **)&dxgi->card))) dxgi->card = NULL;
        fx_d3d_release(found);
        if (!dxgi->card) return false;
    }
    DXGI_ADAPTER_DESC card;
    DXGI_QUERY_VIDEO_MEMORY_INFO now;
    if (FAILED(IDXGIAdapter3_GetDesc(dxgi->card, &card)) ||
        FAILED(IDXGIAdapter3_QueryVideoMemoryInfo(dxgi->card, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &now)) || !now.Budget) return false;
    /* A card in the processor has next to none of its own and takes the machine's. */
    out->total_kib = (card.DedicatedVideoMemory > now.Budget ? card.DedicatedVideoMemory : now.Budget) / 1024;
    out->available_kib = now.Budget > now.CurrentUsage ? (now.Budget - now.CurrentUsage) / 1024 : 0;
    return true;
}

void fx_rhi_dxgi_name(fx_rhi_dxgi *dxgi, IDXGIAdapter1 *adapter, bool software, char out[128]) {
    out[0] = 0;
    if (software) {
        snprintf(out, 128, "Microsoft Basic Render Driver (WARP)");
        return;
    }
    void *first = NULL;
    if (!adapter && FX_D3D_SUCCEEDED(fx_d3d_dxgi_adapter(dxgi->factory, 0, &first))) adapter = first;
    fx_d3d_adapter_info info;
    if (adapter && FX_D3D_SUCCEEDED(fx_d3d_dxgi_describe(adapter, &info))) snprintf(out, 128, "%s", info.name);
    fx_d3d_release(first);
}

fx_rhi_result fx_rhi_dxgi_swap_chain(fx_rhi_dxgi *dxgi, IUnknown *device, uintptr_t hwnd, uint32_t width, uint32_t height,
                                     IDXGISwapChain1 **out, uint32_t *flags) {
    if (!hwnd) return FX_RHI_INVALID_ARGUMENT;
    IDXGIFactory2 *factory2 = NULL;
    if (FAILED(IDXGIFactory1_QueryInterface(dxgi->factory, &fx_rhi_iid_factory2, (void **)&factory2))) return FX_RHI_UNSUPPORTED;
    *flags = dxgi->tearing ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    DXGI_SWAP_CHAIN_DESC1 desc = {
        .Width = width,
        .Height = height,
        .Format = DXGI_FORMAT_R8G8B8A8_UNORM,
        .SampleDesc = {1, 0},
        .BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT,
        .BufferCount = FX_RHI_BACK_BUFFERS,
        .Scaling = DXGI_SCALING_NONE,
        .SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD,
        .Flags = *flags,
    };
    HRESULT hr = IDXGIFactory2_CreateSwapChainForHwnd(factory2, device, (HWND)hwnd, &desc, NULL, NULL, out);
    IDXGIFactory2_Release(factory2);
    return SUCCEEDED(hr) ? FX_RHI_OK : FX_RHI_FAILED;
}

/* One waits for the refresh, nought does not. A flip-model chain shows whole
 * frames, the newest at each refresh, unless DISABLED tears where the system
 * lets it. */
fx_rhi_result fx_rhi_dxgi_present(IDXGISwapChain1 *chain, uint32_t flags, fx_rhi_present_mode mode) {
    bool waits = mode == FX_RHI_PRESENT_ENABLED || mode == FX_RHI_PRESENT_ADAPTIVE;
    uint32_t present = mode == FX_RHI_PRESENT_DISABLED && (flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) ? DXGI_PRESENT_ALLOW_TEARING : 0;
    HRESULT hr = IDXGISwapChain1_Present(chain, waits, present);
    return fx_rhi_dxgi_result(hr);
}

fx_rhi_result fx_rhi_dxgi_result(HRESULT hr) {
    if (SUCCEEDED(hr)) return FX_RHI_OK;
    switch (hr) {
    case DXGI_ERROR_DEVICE_HUNG:
    case DXGI_ERROR_DEVICE_REMOVED:
    case DXGI_ERROR_DEVICE_RESET:
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return FX_RHI_DEVICE_LOST;
    default: return FX_RHI_FAILED;
    }
}

/* HUNG is said to the program whose work it was. RESET is said to every one
 * that had the card, and most often to one that did nothing wrong. */
static const char *reason_of(HRESULT hr) {
    switch (hr) {
    case DXGI_ERROR_DEVICE_HUNG: return "it could not do what it was told, or took too long";
    case DXGI_ERROR_DEVICE_REMOVED: return "it was taken out, or its driver was made anew";
    case DXGI_ERROR_DEVICE_RESET: return "the card was made anew, because of this program or of another one";
    case DXGI_ERROR_DRIVER_INTERNAL_ERROR: return "its driver had an error of its own";
    case DXGI_ERROR_INVALID_CALL: return "it was called in a wrong way";
    default: return "for a reason not known here";
    }
}

void fx_rhi_d3d_tell_stopped(HRESULT reason, const fx_rhi_memory *left, char *out, size_t size) {
    int told = snprintf(out, size, "the graphics card stopped: %s (0x%08lx)", reason_of(reason), (unsigned long)reason);
    if (left && told > 0 && (size_t)told < size)
        snprintf(out + told, size - (size_t)told, "; %llu of its %llu MB were free for this program", (unsigned long long)left->available_kib / 1024, (unsigned long long)left->total_kib / 1024);
}

/* scRGB is linear and wide in half floats, HDR10 is PQ over BT.2020 in ten
 * bits: what DXGI calls them and what their buffers are. */
static const DXGI_COLOR_SPACE_TYPE native_spaces[] = {
    [FX_RHI_COLOR_SPACE_SRGB] = DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709,
    [FX_RHI_COLOR_SPACE_SCRGB] = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709,
    [FX_RHI_COLOR_SPACE_HDR10] = DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
};
static const DXGI_FORMAT space_formats[] = {
    [FX_RHI_COLOR_SPACE_SRGB] = DXGI_FORMAT_R8G8B8A8_UNORM,
    [FX_RHI_COLOR_SPACE_SCRGB] = DXGI_FORMAT_R16G16B16A16_FLOAT,
    [FX_RHI_COLOR_SPACE_HDR10] = DXGI_FORMAT_R10G10B10A2_UNORM,
};

/* scRGB on any display, which the compositor takes half floats to; HDR10
 * where Windows drives the display the chain is on in HDR now. What a chain
 * says it presents in hangs on its buffers' format, so it is asked when the
 * space is set, in that format. */
uint32_t fx_rhi_dxgi_color_spaces(IDXGISwapChain1 *chain) {
    uint32_t spaces = 1u << FX_RHI_COLOR_SPACE_SCRGB;
    IDXGIOutput *output = NULL;
    IDXGIOutput6 *output6 = NULL;
    DXGI_OUTPUT_DESC1 desc;
    if (SUCCEEDED(IDXGISwapChain1_GetContainingOutput(chain, &output)) &&
        SUCCEEDED(IDXGIOutput_QueryInterface(output, &fx_rhi_iid_output6, (void **)&output6)) &&
        SUCCEEDED(IDXGIOutput6_GetDesc1(output6, &desc)) && desc.ColorSpace == native_spaces[FX_RHI_COLOR_SPACE_HDR10])
        spaces |= 1u << FX_RHI_COLOR_SPACE_HDR10;
    if (output6) IDXGIOutput6_Release(output6);
    if (output) IDXGIOutput_Release(output);
    return spaces;
}

fx_rhi_format fx_rhi_dxgi_surface_format(fx_rhi_color_space space) {
    static const fx_rhi_format formats_of[] = {
        [FX_RHI_COLOR_SPACE_SRGB] = FX_RHI_RGBA8_UNORM,
        [FX_RHI_COLOR_SPACE_SCRGB] = FX_RHI_RGBA16_FLOAT,
        [FX_RHI_COLOR_SPACE_HDR10] = FX_RHI_RGB10A2_UNORM,
    };
    return formats_of[space];
}

fx_rhi_result fx_rhi_dxgi_set_color_space(IDXGISwapChain1 *chain, uint32_t flags, fx_rhi_color_space space) {
    IDXGISwapChain3 *chain3 = NULL;
    if (FAILED(IDXGISwapChain1_QueryInterface(chain, &fx_rhi_iid_swap_chain3, (void **)&chain3))) return FX_RHI_UNSUPPORTED;
    /* The size it has, not the window's now: a resize is the caller's to say. */
    DXGI_SWAP_CHAIN_DESC1 desc;
    HRESULT hr = IDXGISwapChain3_GetDesc1(chain3, &desc);
    if (SUCCEEDED(hr)) hr = IDXGISwapChain3_ResizeBuffers(chain3, 0, desc.Width, desc.Height, space_formats[space], flags);
    UINT support = 0;
    bool presents = SUCCEEDED(hr) && SUCCEEDED(IDXGISwapChain3_CheckColorSpaceSupport(chain3, native_spaces[space], &support)) &&
                    (support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT);
    fx_rhi_result result = FX_RHI_OK;
    /* Not taken after all: back to sRGB, which every chain presents in. */
    if (SUCCEEDED(hr) && !presents) {
        result = FX_RHI_UNSUPPORTED;
        space = FX_RHI_COLOR_SPACE_SRGB;
        hr = IDXGISwapChain3_ResizeBuffers(chain3, 0, desc.Width, desc.Height, space_formats[space], flags);
    }
    if (SUCCEEDED(hr)) hr = IDXGISwapChain3_SetColorSpace1(chain3, native_spaces[space]);
    IDXGISwapChain3_Release(chain3);
    return FAILED(hr) ? FX_RHI_FAILED : result;
}

/* ---- Formats and state -------------------------------------------------- */

#define PLAIN(f) {f, f, f}
static const fx_rhi_d3d_format formats[FX_RHI_FORMAT_COUNT] = {
    [FX_RHI_R8_UNORM] = PLAIN(DXGI_FORMAT_R8_UNORM),
    [FX_RHI_R8_UINT] = PLAIN(DXGI_FORMAT_R8_UINT),
    [FX_RHI_RG8_UNORM] = PLAIN(DXGI_FORMAT_R8G8_UNORM),
    [FX_RHI_RGBA8_UNORM] = PLAIN(DXGI_FORMAT_R8G8B8A8_UNORM),
    [FX_RHI_RGBA8_UNORM_SRGB] = PLAIN(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB),
    [FX_RHI_BGRA8_UNORM] = PLAIN(DXGI_FORMAT_B8G8R8A8_UNORM),
    [FX_RHI_BGRA8_UNORM_SRGB] = PLAIN(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB),
    [FX_RHI_R16_FLOAT] = PLAIN(DXGI_FORMAT_R16_FLOAT),
    [FX_RHI_RG16_FLOAT] = PLAIN(DXGI_FORMAT_R16G16_FLOAT),
    [FX_RHI_RGBA16_FLOAT] = PLAIN(DXGI_FORMAT_R16G16B16A16_FLOAT),
    [FX_RHI_R32_FLOAT] = PLAIN(DXGI_FORMAT_R32_FLOAT),
    [FX_RHI_RG32_FLOAT] = PLAIN(DXGI_FORMAT_R32G32_FLOAT),
    [FX_RHI_RGBA32_FLOAT] = PLAIN(DXGI_FORMAT_R32G32B32A32_FLOAT),
    [FX_RHI_RGB10A2_UNORM] = PLAIN(DXGI_FORMAT_R10G10B10A2_UNORM),
    [FX_RHI_RG11B10_FLOAT] = PLAIN(DXGI_FORMAT_R11G11B10_FLOAT),
    [FX_RHI_DEPTH16_UNORM] = {DXGI_FORMAT_R16_TYPELESS, DXGI_FORMAT_R16_UNORM, DXGI_FORMAT_D16_UNORM},
    [FX_RHI_DEPTH24_STENCIL8] = {DXGI_FORMAT_R24G8_TYPELESS, DXGI_FORMAT_R24_UNORM_X8_TYPELESS, DXGI_FORMAT_D24_UNORM_S8_UINT},
    [FX_RHI_DEPTH32_FLOAT] = {DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_D32_FLOAT},
    [FX_RHI_DEPTH32_FLOAT_STENCIL8] = {DXGI_FORMAT_R32G8X24_TYPELESS, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS, DXGI_FORMAT_D32_FLOAT_S8X24_UINT},
    [FX_RHI_BC1_RGBA_UNORM] = PLAIN(DXGI_FORMAT_BC1_UNORM),
    [FX_RHI_BC1_RGBA_UNORM_SRGB] = PLAIN(DXGI_FORMAT_BC1_UNORM_SRGB),
    [FX_RHI_BC3_RGBA_UNORM] = PLAIN(DXGI_FORMAT_BC3_UNORM),
    [FX_RHI_BC3_RGBA_UNORM_SRGB] = PLAIN(DXGI_FORMAT_BC3_UNORM_SRGB),
    [FX_RHI_BC4_R_UNORM] = PLAIN(DXGI_FORMAT_BC4_UNORM),
    [FX_RHI_BC5_RG_UNORM] = PLAIN(DXGI_FORMAT_BC5_UNORM),
    [FX_RHI_BC6H_RGB_UFLOAT] = PLAIN(DXGI_FORMAT_BC6H_UF16),
    [FX_RHI_BC7_RGBA_UNORM] = PLAIN(DXGI_FORMAT_BC7_UNORM),
    [FX_RHI_BC7_RGBA_UNORM_SRGB] = PLAIN(DXGI_FORMAT_BC7_UNORM_SRGB),
};
#undef PLAIN

const fx_rhi_d3d_format *fx_rhi_d3d_format_of(fx_rhi_format format) {
    return (unsigned)format < FX_RHI_FORMAT_COUNT && formats[format].resource ? &formats[format] : NULL;
}

DXGI_FORMAT fx_rhi_d3d_vertex_format(fx_rhi_vertex_format format) {
    static const DXGI_FORMAT table[] = {
        DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32G32_FLOAT, DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_R32G32B32A32_FLOAT,
        DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UINT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32_SINT,
    };
    return table[format];
}

D3D_PRIMITIVE_TOPOLOGY fx_rhi_d3d_topology(fx_rhi_topology topology) {
    static const D3D_PRIMITIVE_TOPOLOGY table[] = {
        D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP, D3D_PRIMITIVE_TOPOLOGY_LINELIST,
        D3D_PRIMITIVE_TOPOLOGY_LINESTRIP, D3D_PRIMITIVE_TOPOLOGY_POINTLIST,
    };
    return table[topology];
}

/* D3D11_BLEND: ZERO 1, ONE 2, SRC_COLOR 3, INV_SRC_COLOR 4, SRC_ALPHA 5,
 * INV_SRC_ALPHA 6, DEST_ALPHA 7, INV_DEST_ALPHA 8, DEST_COLOR 9, INV_DEST_COLOR 10. */
uint32_t fx_rhi_d3d_blend(fx_rhi_blend_factor factor) {
    static const uint8_t table[] = {1, 2, 3, 4, 5, 6, 9, 10, 7, 8};
    return table[factor];
}

uint32_t fx_rhi_d3d_blend_op(fx_rhi_blend_op op) { return (uint32_t)op + 1; }

/* NEVER 1 .. ALWAYS 8, in fx_rhi_compare's own order. */
uint32_t fx_rhi_d3d_compare(fx_rhi_compare compare) { return compare == FX_RHI_COMPARE_DEFAULT ? 2 : (uint32_t)compare; }

/* WRAP 1, MIRROR 2, CLAMP 3, BORDER 4. */
uint32_t fx_rhi_d3d_address(fx_rhi_wrap wrap) {
    static const uint8_t table[] = {3, 1, 2, 4};
    return table[wrap];
}

/* D3D11_ENCODE_BASIC_FILTER and its comparison and anisotropic kin.
 * Anisotropy is a way of filtering linearly along a stretched footprint: one
 * who asked for NEAREST gets NEAREST. */
uint32_t fx_rhi_d3d_filter(const fx_rhi_sampler_desc *desc) {
    enum { MIP_LINEAR = 0x1, MAG_LINEAR = 0x4, MIN_LINEAR = 0x10, ANISOTROPIC = 0x55, COMPARISON = 0x80 };
    uint32_t comparison = desc->compare != FX_RHI_COMPARE_DEFAULT ? COMPARISON : 0;
    bool linear = desc->min_filter == FX_RHI_LINEAR && desc->mag_filter == FX_RHI_LINEAR;
    if (desc->max_anisotropy > 1 && linear) return ANISOTROPIC | comparison;
    return (desc->min_filter == FX_RHI_LINEAR ? MIN_LINEAR : 0) | (desc->mag_filter == FX_RHI_LINEAR ? MAG_LINEAR : 0) |
           (desc->mip_filter == FX_RHI_MIP_LINEAR ? MIP_LINEAR : 0) | comparison;
}

void fx_rhi_d3d_border(fx_rhi_border_color border, float out[4]) {
    float rgb = border == FX_RHI_OPAQUE_WHITE ? 1.0f : 0.0f;
    out[0] = out[1] = out[2] = rgb;
    out[3] = border == FX_RHI_TRANSPARENT_BLACK ? 0.0f : 1.0f;
}

/* ---- HLSL --------------------------------------------------------------- */

void fx_rhi_hlsl_init(fx_rhi_hlsl *hlsl, const fx_rhi_device_desc *desc) {
    memset(hlsl, 0, sizeof *hlsl);
    hlsl->optimization = desc->hlsl_optimization;
    if (desc->shader_cache) hlsl->has_cache = true, hlsl->cache = *desc->shader_cache;
}

void fx_rhi_hlsl_close(fx_rhi_hlsl *hlsl) {
    if (hlsl->compiler_loaded) fx_d3d_compiler_unload(&hlsl->compiler);
    hlsl->compiler_loaded = false;
}

/* The version changes whenever the way stages are compiled does, so nothing
 * kept before is read as what is made now. A quick compile has its own. */
void fx_rhi_hlsl_key(const char *source, size_t size, const char *target, fx_rhi_hlsl_optimization optimization, uint8_t key[32]) {
    static const char full[] = "fluxion-rhi hlsl 1", fast[] = "fluxion-rhi hlsl 1 fast";
    fx_rhi_sha256 h;
    fx_rhi_sha256_init(&h);
    if (optimization == FX_RHI_HLSL_FULL) fx_rhi_sha256_update(&h, full, sizeof full);
    else fx_rhi_sha256_update(&h, fast, sizeof fast);
    fx_rhi_sha256_update(&h, target, strlen(target));
    fx_rhi_sha256_update(&h, "\0main", 6);
    fx_rhi_sha256_update(&h, source, size);
    fx_rhi_sha256_final(&h, key);
}

bool fx_rhi_hlsl_is_dxbc(const void *bytes, size_t size) {
    if (size < 32 || memcmp(bytes, "DXBC", 4) != 0) return false;
    uint32_t length;
    memcpy(&length, (const uint8_t *)bytes + 24, 4);
    return length == size;
}

/* source compiled for target as a device compiles it: fxc's own flags, or no
 * optimising for a quick compile. */
static fx_d3d_output compile_stage(const fx_d3d_compiler *compiler, const char *source, size_t size, const char *target,
                                   fx_rhi_hlsl_optimization optimization) {
    uint32_t flags = optimization == FX_RHI_HLSL_FAST_COMPILE ? FX_D3D_COMPILE_SKIP_OPTIMIZATION : 0;
    return fx_d3d_compile(compiler, source, size, "fluxion-rhi.hlsl", NULL, "main", target, flags);
}

/* The compiler's words, without the NUL it ends them with. */
static void log_blob(fx_rhi_log *log, void *blob) {
    if (!blob) return;
    const char *text = fx_d3d_blob_data(blob);
    size_t size = fx_d3d_blob_size(blob);
    while (size && !text[size - 1]) size--;
    fx_rhi_log_write(log, text, size);
}

fx_rhi_result fx_rhi_hlsl_stage(fx_rhi_hlsl *hlsl, const char *source, const char *target, fx_rhi_hlsl_optimization optimization,
                                fx_rhi_log *log, fx_rhi_hlsl_code *out) {
    if (hlsl->optimization == FX_RHI_HLSL_FAST_COMPILE) optimization = FX_RHI_HLSL_FAST_COMPILE;
    memset(out, 0, sizeof *out);
    size_t size = strlen(source);
    uint8_t key[32];
    fx_rhi_shader_cache *cache = hlsl->has_cache ? &hlsl->cache : NULL;
    if (cache) {
        fx_rhi_hlsl_key(source, size, target, optimization, key);
        /* What it was made from, beside it: what a warm-up compiles ahead. */
        if (cache->keep_source) cache->keep_source(cache->context, key, target, source, size);
        const void *bytes;
        size_t length;
        if (cache->load && cache->load(cache->context, key, &bytes, &length)) {
            if (fx_rhi_hlsl_is_dxbc(bytes, length)) {
                *out = (fx_rhi_hlsl_code){bytes, length, NULL, bytes};
                return FX_RHI_OK;
            }
            if (cache->release) cache->release(cache->context, bytes);
        }
    }
    if (!hlsl->compiler_loaded) {
        if (FX_D3D_FAILED(fx_d3d_compiler_load(&hlsl->compiler))) {
            fx_rhi_log_print(log, "fluxion-rhi: d3dcompiler_47.dll is not on this machine, so HLSL source cannot be compiled");
            return FX_RHI_SHADER_FAILED;
        }
        hlsl->compiler_loaded = true;
    }
    fx_d3d_output o = compile_stage(&hlsl->compiler, source, size, target, optimization);
    if (FX_D3D_FAILED(o.result) || !o.code) {
        fx_rhi_log_print(log, "%s did not compile:\n", target);
        log_blob(log, o.messages);
        fx_d3d_output_release(&o);
        return FX_RHI_SHADER_FAILED;
    }
    if (o.messages && fx_d3d_blob_size(o.messages) > 1) {
        fx_rhi_log_print(log, "%s:\n", target);
        log_blob(log, o.messages);
    }
    fx_d3d_release(o.messages);
    *out = (fx_rhi_hlsl_code){fx_d3d_blob_data(o.code), fx_d3d_blob_size(o.code), o.code, NULL};
    if (cache && cache->store) cache->store(cache->context, key, out->bytes, out->size);
    return FX_RHI_OK;
}

/* Its own compiler each call, so threads share nothing but the cache; the
 * system keeps one copy of the DLL however many load it. */
fx_rhi_result fx_rhi__hlsl_precompile(const fx_rhi_shader_cache *cache, fx_rhi_hlsl_optimization optimization, const char *target, const char *source) {
    size_t size = strlen(source);
    uint8_t key[32];
    fx_rhi_hlsl_key(source, size, target, optimization, key);
    const void *bytes;
    size_t length;
    if (cache->load && cache->load(cache->context, key, &bytes, &length)) {
        bool found = fx_rhi_hlsl_is_dxbc(bytes, length);
        if (cache->release) cache->release(cache->context, bytes);
        if (found) return FX_RHI_OK;
    }
    fx_d3d_compiler compiler;
    if (FX_D3D_FAILED(fx_d3d_compiler_load(&compiler))) return FX_RHI_UNSUPPORTED;
    fx_d3d_output o = compile_stage(&compiler, source, size, target, optimization);
    fx_rhi_result r = FX_D3D_FAILED(o.result) || !o.code ? FX_RHI_SHADER_FAILED : FX_RHI_OK;
    if (!r && cache->store) cache->store(cache->context, key, fx_d3d_blob_data(o.code), fx_d3d_blob_size(o.code));
    fx_d3d_output_release(&o);
    fx_d3d_compiler_unload(&compiler);
    return r;
}

void fx_rhi_hlsl_release(fx_rhi_hlsl *hlsl, fx_rhi_hlsl_code *code) {
    fx_d3d_release(code->blob);
    if (code->cached && hlsl->cache.release) hlsl->cache.release(hlsl->cache.context, code->cached);
    memset(code, 0, sizeof *code);
}
