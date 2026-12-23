/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* The Direct3D backends without a GPU: the readback kernels, the format
 * table, the state numbers, the HLSL cache's key, stages compiled ahead with
 * no device, and caps worked out from what a runtime might say. What draws is
 * in gpu_c.c. */
#include <string.h>

#include "D3D11/fluxion_rhi_d3d11.h"
#include "fluxion_test.h"

static void texel(fx_rhi_format format, const void *bytes, uint8_t out[4]) { fx_rhi_readback_convert(format, bytes, 0, 1, 1, out); }
static bool same(const uint8_t got[4], uint8_t r, uint8_t g, uint8_t b, uint8_t a) { return got[0] == r && got[1] == g && got[2] == b && got[3] == a; }

static void a_texel_of_each_packing_reads_as_rgba8(void) {
    uint8_t out[4];
    texel(FX_RHI_R8_UNORM, (uint8_t[]){77}, out);
    FX_CHECK(same(out, 77, 77, 77, 255)); /* one channel is grey */
    texel(FX_RHI_R8_UINT, (uint8_t[]){10}, out);
    FX_CHECK(same(out, 10, 10, 10, 255));
    texel(FX_RHI_RG8_UNORM, (uint8_t[]){1, 2}, out);
    FX_CHECK(same(out, 1, 2, 0, 255));
    texel(FX_RHI_BGRA8_UNORM, (uint8_t[]){1, 2, 3, 4}, out);
    FX_CHECK(same(out, 3, 2, 1, 4));
    /* Halves: one, a half, a negative, infinity, NaN. */
    uint16_t halves[4] = {0x3C00, 0x3800, 0xBC00, 0x7C00};
    texel(FX_RHI_RGBA16_FLOAT, halves, out);
    FX_CHECK(same(out, 255, 128, 0, 255));
    uint16_t nan = 0x7E00;
    texel(FX_RHI_R16_FLOAT, &nan, out);
    FX_CHECK(out[0] == 0);
    float floats[2] = {0.25f, 2.0f};
    texel(FX_RHI_RG32_FLOAT, floats, out);
    FX_CHECK(same(out, 64, 255, 0, 255));
    uint32_t ten = 1023u | 0u << 10 | 512u << 20 | 2u << 30;
    texel(FX_RHI_RGB10A2_UNORM, &ten, out);
    FX_CHECK(same(out, 255, 0, 128, 170));
    /* R11G11B10: one (exponent 15) in red, a half in green, zero in blue. */
    uint32_t small = (15u << 6) | (14u << 6) << 11 | 0u << 22;
    texel(FX_RHI_RG11B10_FLOAT, &small, out);
    FX_CHECK(same(out, 255, 128, 0, 255));
    FX_CHECK(fx_rhi_decode_of(FX_RHI_DEPTH32_FLOAT) == FX_RHI_DECODE_NONE && fx_rhi_decode_of(FX_RHI_BC1_RGBA_UNORM) == FX_RHI_DECODE_NONE);
}

static void rows_are_read_at_their_pitch(void) {
    uint8_t rows[2][12] = {{1, 2, 3, 4, 5, 6, 7, 8, 0xEE}, {9, 10, 11, 12, 13, 14, 15, 16, 0xEE}};
    uint8_t out[16];
    fx_rhi_readback_convert(FX_RHI_RGBA8_UNORM, rows, 12, 2, 2, out);
    FX_CHECK(out[8] == 9 && out[15] == 16 && out[7] == 8);
}

static void every_format_direct3d_has_has_a_row(void) {
    for (int f = 1; f < FX_RHI_FORMAT_COUNT; f++) {
        const fx_rhi_d3d_format *n = fx_rhi_d3d_format_of((fx_rhi_format)f);
        bool phone_only = f >= FX_RHI_ETC2_RGB8_UNORM && f <= FX_RHI_ASTC_8X8_UNORM_SRGB;
        FX_CHECK(phone_only ? n == NULL : n && n->resource && n->srv && n->target);
        if (n && fx_rhi_format_describe((fx_rhi_format)f)->depth) FX_CHECK(n->resource != n->srv && n->srv != n->target);
    }
    FX_CHECK(fx_rhi_d3d_format_of(FX_RHI_FORMAT_NONE) == NULL);
}

static void state_numbers_are_the_sdks(void) {
    FX_CHECK(fx_rhi_d3d_blend(FX_RHI_ONE_MINUS_DST_COLOR) == D3D11_BLEND_INV_DEST_COLOR);
    FX_CHECK(fx_rhi_d3d_blend(FX_RHI_DST_ALPHA) == D3D11_BLEND_DEST_ALPHA);
    FX_CHECK(fx_rhi_d3d_blend_op(FX_RHI_REVERSE_SUBTRACT) == D3D11_BLEND_OP_REV_SUBTRACT);
    FX_CHECK(fx_rhi_d3d_compare(FX_RHI_COMPARE_DEFAULT) == D3D11_COMPARISON_LESS);
    FX_CHECK(fx_rhi_d3d_compare(FX_RHI_GREATER_EQUAL) == D3D11_COMPARISON_GREATER_EQUAL);
    FX_CHECK(fx_rhi_d3d_address(FX_RHI_CLAMP) == D3D11_TEXTURE_ADDRESS_CLAMP && fx_rhi_d3d_address(FX_RHI_BORDER) == D3D11_TEXTURE_ADDRESS_BORDER);
    FX_CHECK(fx_rhi_d3d_topology(FX_RHI_LINE_STRIP) == D3D_PRIMITIVE_TOPOLOGY_LINESTRIP);
    fx_rhi_sampler_desc s = {0};
    FX_CHECK(fx_rhi_d3d_filter(&s) == D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT); /* linear min and mag, no mip */
    s.mip_filter = FX_RHI_MIP_LINEAR, s.compare = FX_RHI_LESS;
    FX_CHECK(fx_rhi_d3d_filter(&s) == D3D11_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR);
    s.max_anisotropy = 8;
    FX_CHECK(fx_rhi_d3d_filter(&s) == D3D11_FILTER_COMPARISON_ANISOTROPIC);
    s.mag_filter = FX_RHI_NEAREST, s.compare = FX_RHI_COMPARE_DEFAULT; /* asked nearest: no anisotropy */
    FX_CHECK(fx_rhi_d3d_filter(&s) == D3D11_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR);
    float border[4];
    fx_rhi_d3d_border(FX_RHI_OPAQUE_WHITE, border);
    FX_CHECK(border[0] == 1 && border[3] == 1);
    fx_rhi_d3d_border(FX_RHI_TRANSPARENT_BLACK, border);
    FX_CHECK(border[0] == 0 && border[3] == 0);
}

static void the_hlsl_key_follows_source_target_and_speed(void) {
    static const char source[] = "float4 main() : SV_Position { return 0; }";
    uint8_t a[32], b[32];
    fx_rhi_hlsl_key(source, sizeof source - 1, "vs_5_0", FX_RHI_HLSL_FULL, a);
    fx_rhi_hlsl_key(source, sizeof source - 1, "vs_5_0", FX_RHI_HLSL_FULL, b);
    FX_CHECK(!memcmp(a, b, 32));
    fx_rhi_hlsl_key(source, sizeof source - 1, "ps_5_0", FX_RHI_HLSL_FULL, b);
    FX_CHECK(memcmp(a, b, 32));
    fx_rhi_hlsl_key(source, sizeof source - 1, "vs_5_0", FX_RHI_HLSL_FAST_COMPILE, b);
    FX_CHECK(memcmp(a, b, 32));
    fx_rhi_hlsl_key(source, sizeof source - 2, "vs_5_0", FX_RHI_HLSL_FULL, b);
    FX_CHECK(memcmp(a, b, 32));
    uint8_t dxbc[40] = "DXBC";
    dxbc[24] = sizeof dxbc;
    FX_CHECK(fx_rhi_hlsl_is_dxbc(dxbc, sizeof dxbc));
    FX_CHECK(!fx_rhi_hlsl_is_dxbc(dxbc, 36) && !fx_rhi_hlsl_is_dxbc("DXBC", 4));
    memcpy(dxbc, "SPV!", 4);
    FX_CHECK(!fx_rhi_hlsl_is_dxbc(dxbc, sizeof dxbc));
}

/* A cache several threads may use at once, as compiling ahead on every core
 * needs; what it holds stays until the test frees it. */
enum { LOCKED_CACHE_ROOM = 8 };
typedef struct locked_cache {
    SRWLOCK lock;
    uint8_t keys[LOCKED_CACHE_ROOM][32];
    uint8_t *bytes[LOCKED_CACHE_ROOM];
    size_t sizes[LOCKED_CACHE_ROOM];
    int count, stores;
} locked_cache;

static bool locked_load(void *context, const uint8_t key[32], const void **bytes, size_t *size) {
    locked_cache *c = context;
    bool found = false;
    AcquireSRWLockShared(&c->lock);
    for (int i = 0; i < c->count && !found; i++)
        if (!memcmp(c->keys[i], key, 32)) found = true, *bytes = c->bytes[i], *size = c->sizes[i];
    ReleaseSRWLockShared(&c->lock);
    return found;
}

static void locked_store(void *context, const uint8_t key[32], const void *bytes, size_t size) {
    locked_cache *c = context;
    AcquireSRWLockExclusive(&c->lock);
    if (c->count < LOCKED_CACHE_ROOM && (c->bytes[c->count] = malloc(size))) {
        memcpy(c->keys[c->count], key, 32);
        memcpy(c->bytes[c->count], bytes, size);
        c->sizes[c->count++] = size;
    }
    c->stores++;
    ReleaseSRWLockExclusive(&c->lock);
}

static void locked_free(locked_cache *c) {
    for (int i = 0; i < c->count; i++) free(c->bytes[i]);
}

static const char ahead_vertex[] = "float4 main(uint id : SV_VertexID) : SV_Position { return float4(id, 0, 0, 1); }";
static const char ahead_pixel[] = "float4 main() : SV_Target { return float4(1, 0, 0, 1); }";
static const char ahead_other_vertex[] = "float4 main(uint id : SV_VertexID) : SV_Position { return float4(0, id, 0, 1); }";
static const char ahead_other_pixel[] = "float4 main() : SV_Target { return float4(0, 1, 0, 1); }";

/* Compiled ahead with no device: kept once, under the key a device looks it
 * up by, as DXBC; a quick compile is a stage of its own; what does not
 * compile keeps nothing. */
static void a_stage_compiled_ahead_is_kept_once_under_the_device_key(void) {
    locked_cache kept = {.lock = SRWLOCK_INIT};
    fx_rhi_shader_cache cache = {.context = &kept, .load = locked_load, .store = locked_store};
    fx_rhi_result first = fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FULL, "vs_5_0", ahead_vertex);
    if (first == FX_RHI_UNSUPPORTED) return; /* no d3dcompiler_47 on this machine */
    FX_CHECK(first == FX_RHI_OK && kept.stores == 1);
    FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FULL, "vs_5_0", ahead_vertex) == FX_RHI_OK && kept.stores == 1);
    uint8_t key[32];
    fx_rhi_hlsl_key(ahead_vertex, sizeof ahead_vertex - 1, "vs_5_0", FX_RHI_HLSL_FULL, key);
    FX_CHECK(kept.count == 1 && !memcmp(kept.keys[0], key, 32) && fx_rhi_hlsl_is_dxbc(kept.bytes[0], kept.sizes[0]));
    FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FAST_COMPILE, "vs_5_0", ahead_vertex) == FX_RHI_OK && kept.stores == 2);
    FX_CHECK(fx_rhi_hlsl_precompile(&cache, FX_RHI_HLSL_FULL, "ps_5_0", "this is not hlsl") == FX_RHI_SHADER_FAILED && kept.stores == 2);
    FX_CHECK(fx_rhi_hlsl_precompile(NULL, FX_RHI_HLSL_FULL, "ps_5_0", ahead_pixel) == FX_RHI_INVALID_ARGUMENT);
    locked_free(&kept);
}

typedef struct ahead_job {
    const fx_rhi_shader_cache *cache;
    const char *target, *source;
    fx_rhi_result result;
} ahead_job;

static DWORD WINAPI compile_ahead(void *argument) {
    ahead_job *job = argument;
    job->result = fx_rhi_hlsl_precompile(job->cache, FX_RHI_HLSL_FULL, job->target, job->source);
    return 0;
}

static void several_threads_compile_ahead_into_one_cache(void) {
    enum { JOBS = 4 };
    locked_cache kept = {.lock = SRWLOCK_INIT};
    fx_rhi_shader_cache cache = {.context = &kept, .load = locked_load, .store = locked_store};
    ahead_job jobs[JOBS] = {
        {&cache, "vs_5_0", ahead_vertex, FX_RHI_FAILED},
        {&cache, "ps_5_0", ahead_pixel, FX_RHI_FAILED},
        {&cache, "vs_5_0", ahead_other_vertex, FX_RHI_FAILED},
        {&cache, "ps_5_0", ahead_other_pixel, FX_RHI_FAILED},
    };
    HANDLE threads[JOBS];
    for (int i = 0; i < JOBS; i++) FX_REQUIRE((threads[i] = CreateThread(NULL, 0, compile_ahead, &jobs[i], 0, NULL)) != NULL);
    WaitForMultipleObjects(JOBS, threads, TRUE, INFINITE);
    for (int i = 0; i < JOBS; i++) CloseHandle(threads[i]);
    if (jobs[0].result != FX_RHI_UNSUPPORTED) {
        for (int i = 0; i < JOBS; i++) FX_CHECK(jobs[i].result == FX_RHI_OK);
        FX_CHECK(kept.stores == JOBS && kept.count == JOBS);
    }
    locked_free(&kept);
}

static void caps_are_only_what_the_runtime_said(void) {
    enum { ALL = 0x7FFFFFFF };
    const UINT no_3d = ALL & ~(UINT)D3D11_FORMAT_SUPPORT_TEXTURE3D;
    d3d11_probe depth = {ALL, no_3d, 1 << 2};
    fx_rhi_format_support s = fx_rhi__d3d11_support(FX_RHI_DEPTH32_FLOAT, &depth);
    FX_CHECK((s.flags & FX_RHI_FORMAT_RENDER_TARGET) && !(s.flags & (FX_RHI_FORMAT_BLENDABLE | FX_RHI_FORMAT_GENERATE_MIPS)));
    FX_CHECK(s.sample_counts == (1 | 4) && !(s.dimensions >> FX_RHI_D3 & 1) && (s.dimensions >> FX_RHI_CUBE & 1));
    FX_CHECK(!fx_rhi__d3d11_dimension_ok(&depth, FX_RHI_D3) && fx_rhi__d3d11_dimension_ok(&depth, FX_RHI_D2_ARRAY));
    /* A colour target that cannot be resolved is not offered multisampled. */
    d3d11_probe unresolved = {ALL, ALL & ~(UINT)D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE, 1 << 2};
    s = fx_rhi__d3d11_support(FX_RHI_RGBA8_UNORM, &unresolved);
    FX_CHECK(s.sample_counts == 1 && (s.flags & FX_RHI_FORMAT_GENERATE_MIPS));
    /* Load-only is not sampled, though shaders may still write it. */
    d3d11_probe load_only = {ALL & ~(UINT)D3D11_FORMAT_SUPPORT_SHADER_SAMPLE, 0, 0};
    s = fx_rhi__d3d11_support(FX_RHI_R32_FLOAT, &load_only);
    FX_CHECK(s.flags == FX_RHI_FORMAT_STORAGE && s.sample_counts == 0);
    d3d11_probe unwritten = {ALL & ~(UINT)D3D11_FORMAT_SUPPORT_TYPED_UNORDERED_ACCESS_VIEW, 0, 0};
    FX_CHECK(!(fx_rhi__d3d11_support(FX_RHI_R32_FLOAT, &unwritten).flags & FX_RHI_FORMAT_STORAGE));
    s = fx_rhi__d3d11_support(FX_RHI_ASTC_4X4_UNORM, &unresolved);
    FX_CHECK(s.flags == 0 && s.dimensions == 0);
}

int main(void) {
    a_texel_of_each_packing_reads_as_rgba8();
    rows_are_read_at_their_pitch();
    every_format_direct3d_has_has_a_row();
    state_numbers_are_the_sdks();
    the_hlsl_key_follows_source_target_and_speed();
    a_stage_compiled_ahead_is_kept_once_under_the_device_key();
    several_threads_compile_ahead_into_one_cache();
    caps_are_only_what_the_runtime_said();
    return fx_test_result("fluxion_rhi Direct3D rules");
}
