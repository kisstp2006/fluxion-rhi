/* SPDX-License-Identifier: BSL-1.0 */
/* Draw calls, state changes, recording and uploads, timed on every backend
 * this machine opens.
 *
 *   zig build bench                                  timings, printed
 *   zig build bench -- --out rhi.json                and written as fluxion-bench-v1
 *   zig build bench -- --backend d3d12,vulkan        some backends only
 *   zig build bench -- --only state --quick          some cases, five rounds
 *
 * Every device draws into a 64x64 texture and never presents, so no window is
 * shown and nothing waits for a display. OpenGL needs a context, which this
 * program makes on a hidden window of its own (Windows only).
 *
 * Two times are taken where they differ:
 *   -submit  the CPU's side: recording, validation and handing the list to the
 *            backend. A queue may still be working when it returns.
 *   -finish  the same, then the 64x64 target read back: a copy the device must
 *            wait for, after everything before it, so the time until the GPU
 *            has done the work, plus the readback readback-64x64 times alone.
 * Uploads are timed the CPU's side only, and once with that readback after
 * them (-finish), which on an in-order queue waits for the copy too.
 *
 * Each round repeats the operation until it has taken at least 30 ms; the
 * median and the 95th percentile of the rounds are kept, per operation. */
#include "fluxion_rhi.h"
#include "rhi_gl_window.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
static uint64_t now_ns(void) {
    static LARGE_INTEGER f;
    LARGE_INTEGER t;
    if (!f.QuadPart) QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (uint64_t)((double)t.QuadPart * 1e9 / (double)f.QuadPart);
}
#else
#include <time.h>
static uint64_t now_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
}
#endif

enum { DRAWS = 2000, TARGET = 64, UPLOAD_BYTES = 4 << 20, UPLOAD_SIDE = 1024, MAX_ROUNDS = 64, MAX_RESULTS = 128 };
#define MS 1000000ull

/* ---- What is drawn ------------------------------------------------------- */

static const char glsl_vertex[] =
    "#version 330 core\n"
    "layout(location = 0) in vec3 position;\n"
    "layout(location = 1) in vec4 colour;\n"
    "out vec4 shade;\n"
    "void main() { gl_Position = vec4(position, 1.0); shade = colour; }";
static const char glsl_shaded[] =
    "#version 330 core\n"
    "in vec4 shade;\n"
    "out vec4 target;\n"
    "void main() { target = shade; }";
static const char glsl_look[] =
    "#version 330 core\n"
    "layout(std140) uniform Look { vec4 colour; };\n"
    "out vec4 target;\n"
    "void main() { target = colour; }";
static const char hlsl_vertex[] =
    "struct In { float3 position : ATTR0; float4 colour : ATTR1; };\n"
    "struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };\n"
    "Out main(In i) { Out o; o.position = float4(i.position, 1); o.colour = i.colour; return o; }";
static const char hlsl_shaded[] =
    "struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };\n"
    "float4 main(Out i) : SV_TARGET { return i.colour; }";
static const char hlsl_look[] =
    "cbuffer Look : register(b0) { float4 colour; };\n"
    "struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };\n"
    "float4 main(Out i) : SV_TARGET { return colour; }";

/* glslangValidator's output for the GLSL above, Vulkan 1.0. */
static const uint32_t spirv_vertex[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000001f, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0009000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x0000001b,
    0x0000001d, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b,
    0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b,
    0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004,
    0x00040047, 0x00000012, 0x0000001e, 0x00000000, 0x00040047, 0x0000001b, 0x0000001e, 0x00000000,
    0x00040047, 0x0000001d, 0x0000001e, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001,
    0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006,
    0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c,
    0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e,
    0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006, 0x00000003, 0x00040020, 0x00000011,
    0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000001, 0x0004002b, 0x00000006,
    0x00000014, 0x3f800000, 0x00040020, 0x00000019, 0x00000003, 0x00000007, 0x0004003b, 0x00000019,
    0x0000001b, 0x00000003, 0x00040020, 0x0000001c, 0x00000001, 0x00000007, 0x0004003b, 0x0000001c,
    0x0000001d, 0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003d, 0x00000010, 0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000015,
    0x00000013, 0x00000000, 0x00050051, 0x00000006, 0x00000016, 0x00000013, 0x00000001, 0x00050051,
    0x00000006, 0x00000017, 0x00000013, 0x00000002, 0x00070050, 0x00000007, 0x00000018, 0x00000015,
    0x00000016, 0x00000017, 0x00000014, 0x00050041, 0x00000019, 0x0000001a, 0x0000000d, 0x0000000f,
    0x0003003e, 0x0000001a, 0x00000018, 0x0004003d, 0x00000007, 0x0000001e, 0x0000001d, 0x0003003e,
    0x0000001b, 0x0000001e, 0x000100fd, 0x00010038,
};
static const uint32_t spirv_shaded[] = {
    0x07230203, 0x00010000, 0x000d000b, 0x0000000d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040020, 0x0000000a,
    0x00000001, 0x00000007, 0x0004003b, 0x0000000a, 0x0000000b, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007, 0x0000000c,
    0x0000000b, 0x0003003e, 0x00000009, 0x0000000c, 0x000100fd, 0x00010038,
};
static const uint32_t spirv_look[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0006000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00030010, 0x00000004,
    0x00000007, 0x00030003, 0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000,
    0x00040005, 0x00000009, 0x67726174, 0x00007465, 0x00040005, 0x0000000a, 0x6b6f6f4c, 0x00000000,
    0x00050006, 0x0000000a, 0x00000000, 0x6f6c6f63, 0x00007275, 0x00030005, 0x0000000c, 0x00000000,
    0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000a, 0x00000002, 0x00050048,
    0x0000000a, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000c, 0x00000021, 0x00000000,
    0x00040047, 0x0000000c, 0x00000022, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003,
    0x0003001e, 0x0000000a, 0x00000007, 0x00040020, 0x0000000b, 0x00000002, 0x0000000a, 0x0004003b,
    0x0000000b, 0x0000000c, 0x00000002, 0x00040015, 0x0000000d, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000d, 0x0000000e, 0x00000000, 0x00040020, 0x0000000f, 0x00000002, 0x00000007, 0x00050036,
    0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000f,
    0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000007, 0x00000011, 0x00000010, 0x0003003e,
    0x00000009, 0x00000011, 0x000100fd, 0x00010038,
};

#define WORDS(a) (a), sizeof(a) / sizeof(a)[0]

typedef struct vertex { float position[3], colour[4]; } vertex;

/* Everything a case draws with, made once per device. plain: colour per
 * vertex; look: colour from a uniform block, blended - a different shader,
 * blend state and binding. */
typedef struct scene {
    fx_rhi_device *device;
    fx_rhi_texture target, upload_texture;
    fx_rhi_pipeline plain, look;
    fx_rhi_buffer triangles, looks[2], dynamic_buffer, static_buffer;
    fx_rhi_pass_desc pass;
    const uint8_t *data;
    uint64_t bytes;
} scene;

static uint8_t pixels[TARGET * TARGET * 4];
static volatile uint64_t sink;

#define TRY(call) do { if ((call) != FX_RHI_OK) return false; } while (0)

static bool scene_make(scene *s, fx_rhi_device *device) {
    memset(s, 0, sizeof *s);
    s->device = device;
    fx_rhi_texture_desc td = {.width = TARGET, .height = TARGET, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET};
    TRY(fx_rhi_create_texture(device, &td, &s->target));
    fx_rhi_vertex_attribute attributes[] = {{0, FX_RHI_FLOAT3, 0, 0}, {1, FX_RHI_FLOAT4, 12, 0}};
    fx_rhi_vertex_buffer_layout layout = {sizeof(vertex), FX_RHI_PER_VERTEX};
    fx_rhi_shader_desc plain_sd = {.glsl = {glsl_vertex, glsl_shaded}, .hlsl = {hlsl_vertex, hlsl_shaded}, .spirv = {WORDS(spirv_vertex), WORDS(spirv_shaded)}};
    fx_rhi_shader_desc look_sd = {.glsl = {glsl_vertex, glsl_look}, .hlsl = {hlsl_vertex, hlsl_look}, .spirv = {WORDS(spirv_vertex), WORDS(spirv_look)}};
    fx_rhi_shader plain_shader, look_shader;
    TRY(fx_rhi_create_shader(device, &plain_sd, &plain_shader));
    TRY(fx_rhi_create_shader(device, &look_sd, &look_shader));
    fx_rhi_pipeline_desc pd = {.shader = plain_shader, .attributes = attributes, .attribute_count = 2, .buffers = &layout, .buffer_count = 1};
    pd.color_formats[0] = FX_RHI_RGBA8_UNORM;
    TRY(fx_rhi_create_pipeline(device, &pd, &s->plain));
    static const char *const blocks[] = {"Look"};
    pd.shader = look_shader, pd.blend = FX_RHI_BLEND_ALPHA, pd.uniform_blocks = blocks, pd.uniform_block_count = 1;
    TRY(fx_rhi_create_pipeline(device, &pd, &s->look));

    /* Small triangles in a grid across the target, each its own draw. */
    static vertex vertices[DRAWS * 3];
    for (int k = 0; k < DRAWS; k++) {
        float x = (float)(k % 50) / 25 - 1, y = (float)(k / 50) / 20 - 1, shade = (float)(k % 7) / 7;
        vertex *v = &vertices[k * 3];
        v[0] = (vertex){{x, y, 0}, {shade, 0.5f, 1, 1}};
        v[1] = (vertex){{x + 0.04f, y, 0}, {shade, 0.5f, 1, 1}};
        v[2] = (vertex){{x, y + 0.05f, 0}, {shade, 0.5f, 1, 1}};
    }
    fx_rhi_buffer_desc bd = {.kind = FX_RHI_VERTEX_BUFFER, .size = sizeof vertices, .data = vertices, .data_size = sizeof vertices};
    TRY(fx_rhi_create_buffer(device, &bd, &s->triangles));
    for (int k = 0; k < 2; k++) {
        float block[64] = {k ? 0 : 1, 0.5f, k ? 1 : 0, 0.5f};
        fx_rhi_buffer_desc ud = {.kind = FX_RHI_UNIFORM_BUFFER, .size = sizeof block, .data = block, .data_size = sizeof block};
        TRY(fx_rhi_create_buffer(device, &ud, &s->looks[k]));
    }
    fx_rhi_buffer_desc dyn = {.kind = FX_RHI_VERTEX_BUFFER, .size = UPLOAD_BYTES, .dynamic = true}, fixed = {.kind = FX_RHI_VERTEX_BUFFER, .size = UPLOAD_BYTES};
    TRY(fx_rhi_create_buffer(device, &dyn, &s->dynamic_buffer));
    TRY(fx_rhi_create_buffer(device, &fixed, &s->static_buffer));
    fx_rhi_texture_desc up = {.width = UPLOAD_SIDE, .height = UPLOAD_SIDE, .format = FX_RHI_RGBA8_UNORM};
    TRY(fx_rhi_create_texture(device, &up, &s->upload_texture));
    s->pass.color_count = 1;
    s->pass.colors[0] = fx_rhi_color_to_texture(s->target);
    return true;
}

/* One pass into the target, every triangle its own draw; with state changes,
 * a different pipeline, uniform block and vertex binding before every draw:
 * what an unsorted scene costs. */
static void scene_record(const scene *s, bool state_changes) {
    fx_rhi_device *d = s->device;
    fx_rhi_cmd_begin_pass(d, &s->pass);
    fx_rhi_cmd_set_pipeline(d, s->plain);
    fx_rhi_cmd_set_vertex_buffer(d, 0, s->triangles, 0);
    for (uint32_t k = 0; k < DRAWS; k++) {
        if (state_changes) {
            fx_rhi_cmd_set_pipeline(d, k % 2 ? s->look : s->plain);
            fx_rhi_cmd_set_uniform_buffer(d, 0, s->looks[k % 2], 0, 0);
            fx_rhi_cmd_set_vertex_buffer(d, 0, s->triangles, 0);
        }
        fx_rhi_cmd_draw(d, 3, 1, k * 3);
    }
    fx_rhi_cmd_end_pass(d);
}

/* Wait for the device: read the target back. */
static bool scene_finish(const scene *s) {
    TRY(fx_rhi_read_texture(s->device, s->target, NULL, pixels, sizeof pixels));
    sink += pixels[sizeof pixels / 2];
    return true;
}

typedef bool (*op_fn)(scene *);

static bool frame(scene *s, bool state_changes, bool finish) {
    fx_rhi_begin(s->device);
    scene_record(s, state_changes);
    TRY(fx_rhi_submit(s->device));
    return !finish || scene_finish(s);
}
static bool draws_submit(scene *s) { return frame(s, false, false); }
static bool draws_finish(scene *s) { return frame(s, false, true); }
static bool states_submit(scene *s) { return frame(s, true, false); }
static bool states_finish(scene *s) { return frame(s, true, true); }

/* Recording only: the list is emptied by the next begin, never submitted. */
static bool recording(scene *s) {
    fx_rhi_begin(s->device);
    scene_record(s, false);
    s->bytes = (DRAWS + 4) * sizeof(fx_rhi_command);
    return true;
}

static bool readback(scene *s) { return scene_finish(s); }
static bool upload_dynamic(scene *s) { return fx_rhi_update_buffer(s->device, s->dynamic_buffer, 0, s->data, UPLOAD_BYTES) == FX_RHI_OK; }
static bool upload_static(scene *s) { return fx_rhi_update_buffer(s->device, s->static_buffer, 0, s->data, UPLOAD_BYTES) == FX_RHI_OK; }
static bool upload_static_finish(scene *s) { return upload_static(s) && scene_finish(s); }
static bool upload_texture(scene *s) { return fx_rhi_write_texture(s->device, s->upload_texture, NULL, s->data, UPLOAD_BYTES, 0, 0) == FX_RHI_OK; }
static bool upload_texture_finish(scene *s) { return upload_texture(s) && scene_finish(s); }

/* ---- Timing and the fluxion-bench-v1 file -------------------------------- */

typedef struct result {
    char name[64];
    uint64_t median, p95, iters, bytes, units;
    const char *unit_name;
    double state_change_ns; /* negative: none */
} result;

static result results[MAX_RESULTS];
static int result_count, rounds = 9;
static const char *only;
static char gpus[8][160], skipped[8][96];
static int gpu_count, skipped_count;

static int compare(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return x < y ? -1 : x > y;
}

static double rate(const result *r) { return (double)r->units / ((double)r->median / 1e9); }
static double spread(const result *r) { return 100.0 * ((double)r->p95 - (double)r->median) / (double)r->median; }

/* Once to warm up, then as many runs as make a round of 30 ms, rounds times. */
static result *run(const char *backend, const char *name, op_fn op, scene *s, uint64_t units, const char *unit_name) {
    char full[64];
    snprintf(full, sizeof full, "%s/%s", backend, name);
    if (only && !strstr(full, only)) return NULL;
    uint64_t start = now_ns();
    if (!op(s)) return fprintf(stderr, "%s: %s\n", full, fx_rhi_device_diagnostics(s->device)), NULL;
    uint64_t once = now_ns() - start, reps = 30 * MS / (once ? once : 1), samples[MAX_ROUNDS];
    if (!reps) reps = 1;
    for (int r = 0; r < rounds; r++) {
        uint64_t t = now_ns();
        for (uint64_t i = 0; i < reps; i++)
            if (!op(s)) return fprintf(stderr, "%s: %s\n", full, fx_rhi_device_diagnostics(s->device)), NULL;
        samples[r] = (now_ns() - t) / reps;
    }
    qsort(samples, (size_t)rounds, sizeof *samples, compare);
    int p95 = (rounds * 95 + 99) / 100 - 1;
    if (p95 > rounds - 1) p95 = rounds - 1;
    result *r = &results[result_count++];
    snprintf(r->name, sizeof r->name, "%s", full);
    r->median = samples[rounds / 2] ? samples[rounds / 2] : 1, r->p95 = samples[p95], r->iters = reps * (uint64_t)rounds;
    r->bytes = s->bytes, r->units = units, r->unit_name = unit_name, r->state_change_ns = -1;
    printf("%-44s%9.3f ms%9.3f ms%7.1f%%", r->name, (double)r->median / 1e6, (double)r->p95 / 1e6, spread(r));
    if (units) printf("%14.0f %s", rate(r), unit_name);
    else if (r->bytes) printf("%14.3f GB/s", (double)r->bytes / (double)r->median);
    printf("\n");
    fflush(stdout);
    return r;
}

/* A state-change case against its plain one: what one change cost. */
static void state_change_cost(result *changed, const char *backend, const char *plain) {
    char full[64];
    snprintf(full, sizeof full, "%s/%s", backend, plain);
    for (int i = 0; changed && i < result_count; i++)
        if (!strcmp(results[i].name, full)) changed->state_change_ns = ((double)changed->median - (double)results[i].median) / DRAWS;
}

static void json_string(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fprintf(f, "\\%c", *s);
        else if ((unsigned char)*s < 0x20) fprintf(f, "\\u%04x", *s);
        else fputc(*s, f);
    }
    fputc('"', f);
}

static bool write_json(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
#if defined(__x86_64__) || defined(_M_X64)
    const char *arch = "x86_64";
#elif defined(__aarch64__)
    const char *arch = "aarch64";
#else
    const char *arch = "other";
#endif
#ifdef _WIN32
    const char *os = "windows";
#elif defined(__APPLE__)
    const char *os = "macos";
#else
    const char *os = "linux";
#endif
    fprintf(f, "{\"schema\": \"fluxion-bench-v1\", \"lib\": \"rhi\", \"machine\": {\"cpu\": \"native\", \"arch\": \"%s\", \"os\": \"%s\", \"gpus\": [", arch, os);
    for (int i = 0; i < gpu_count; i++) fputs(i ? ", " : "", f), json_string(f, gpus[i]);
    fputs("], \"skipped\": [", f);
    for (int i = 0; i < skipped_count; i++) fputs(i ? ", " : "", f), json_string(f, skipped[i]);
    fprintf(f, "]}, \"optimize\": \"ReleaseFast\", \"rounds\": %d,\n \"results\": [\n", rounds);
    for (int i = 0; i < result_count; i++) {
        const result *r = &results[i];
        fprintf(f, "  {\"lib\": \"rhi\", \"case\": \"%s\", \"better\": \"lower\", \"ns_median\": %llu, \"ns_p95\": %llu, \"bytes\": %llu, \"iters\": %llu, \"extra\": {\"spread_pct\": %.2f",
                r->name, (unsigned long long)r->median, (unsigned long long)r->p95, (unsigned long long)r->bytes, (unsigned long long)r->iters, spread(r));
        if (r->units) fprintf(f, ", \"%s\": %.0f, \"ns_per_unit\": %.1f", r->unit_name, rate(r), (double)r->median / (double)r->units);
        if (r->bytes) fprintf(f, ", \"gb_s\": %.3f", (double)r->bytes / (double)r->median);
        if (r->state_change_ns >= 0) fprintf(f, ", \"state_change_ns\": %.1f", r->state_change_ns);
        fprintf(f, "}}%s\n", i + 1 < result_count ? "," : "");
    }
    fputs(" ]}\n", f);
    fclose(f);
    printf("wrote %s\n", path);
    return true;
}

/* ---- Each backend -------------------------------------------------------- */

static const struct { const char *name; fx_rhi_backend backend; } names[] = {
    {"none", FX_RHI_NONE}, {"gl", FX_RHI_GL}, {"d3d11", FX_RHI_D3D11}, {"d3d12", FX_RHI_D3D12}, {"vulkan", FX_RHI_VULKAN},
};

static void skip(const char *name, const char *why) {
    printf("%s: skipped, %s\n", name, why);
    if (skipped_count < 8) snprintf(skipped[skipped_count++], sizeof skipped[0], "%s: %s", name, why);
}

static void bench_backend(const char *b, fx_rhi_backend backend, const uint8_t *data) {
    rhi_gl_window window;
    fx_rhi_device_desc desc = {.backend = backend};
    if (backend == FX_RHI_GL) {
        if (!rhi_gl_window_open(&window, TARGET)) return skip(b, "no OpenGL context");
        desc.gl = &window.hooks;
    }
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
        if (backend == FX_RHI_GL) rhi_gl_window_close(&window);
        return skip(b, "no device");
    }
    fx_rhi_info info = fx_rhi_device_info(device);
    if (gpu_count < 8) snprintf(gpus[gpu_count++], sizeof gpus[0], "%s: %s", b, info.renderer);
    printf("-- %s on %s\n", info.name, info.renderer);
    scene s;
    if (!scene_make(&s, device)) {
        skip(b, fx_rhi_device_diagnostics(device));
    } else {
        s.data = data;
        run(b, "draws-2000-submit", draws_submit, &s, DRAWS, "draws_s");
        run(b, "draws-2000-finish", draws_finish, &s, DRAWS, "draws_s");
        state_change_cost(run(b, "state-changes-2000-submit", states_submit, &s, DRAWS, "draws_s"), b, "draws-2000-submit");
        state_change_cost(run(b, "state-changes-2000-finish", states_finish, &s, DRAWS, "draws_s"), b, "draws-2000-finish");
        /* none keeps no bytes: an upload to it is a function call, not a copy. */
        if (backend != FX_RHI_NONE) {
            s.bytes = TARGET * TARGET * 4;
            run(b, "readback-64x64", readback, &s, 0, "");
            s.bytes = UPLOAD_BYTES;
            run(b, "upload-buffer-dynamic-4mib", upload_dynamic, &s, 0, "");
            run(b, "upload-buffer-static-4mib", upload_static, &s, 0, "");
            run(b, "upload-buffer-static-4mib-finish", upload_static_finish, &s, 0, "");
            run(b, "upload-texture-1024-rgba8", upload_texture, &s, 0, "");
            run(b, "upload-texture-1024-rgba8-finish", upload_texture_finish, &s, 0, "");
        }
    }
    fx_rhi_device_close(device);
    if (backend == FX_RHI_GL) rhi_gl_window_close(&window);
}

int main(int argc, char **argv) {
    const char *out_path = NULL, *backends = "none,d3d11,d3d12,vulkan,gl";
    for (int i = 1; i < argc; i++) {
        const char *value = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(argv[i], "--out")) out_path = value, i++;
        else if (!strcmp(argv[i], "--only")) only = value, i++;
        else if (!strcmp(argv[i], "--backend")) backends = value, i++;
        else if (!strcmp(argv[i], "--rounds")) rounds = atoi(value), i++;
        else if (!strcmp(argv[i], "--quick")) rounds = 5;
        else return fprintf(stderr, "unknown argument: %s\n", argv[i]), 1;
    }
    rounds = rounds < 1 ? 1 : rounds > MAX_ROUNDS ? MAX_ROUNDS : rounds;
    printf("%-44s%12s%12s%8s%16s\n", "case", "median", "p95", "spread", "rate");

    /* What is uploaded: the same bytes every run, on a page of their own as
     * an allocation of this size would be. */
    static _Alignas(4096) uint8_t data[UPLOAD_BYTES];
    uint64_t x = 0x0b1ec7ed;
    for (size_t i = 0; i < sizeof data; i++) x ^= x << 13, x ^= x >> 7, x ^= x << 17, data[i] = (uint8_t)x;

    /* Recording alone, the same on every backend. */
    {
        fx_rhi_device_desc desc = {.backend = FX_RHI_NONE};
        fx_rhi_device *device;
        scene s;
        if (fx_rhi_device_open(&desc, &device) || !scene_make(&s, device)) return fprintf(stderr, "no none device\n"), 1;
        run("cpu", "record-2000-draws", recording, &s, DRAWS + 4, "commands_s");
        fx_rhi_device_close(device);
    }

    for (const char *at = backends; *at;) {
        size_t len = strcspn(at, ",");
        bool known = false;
        for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
            if (strlen(names[i].name) == len && !strncmp(names[i].name, at, len)) bench_backend(names[i].name, names[i].backend, data), known = true;
        if (!known) return fprintf(stderr, "unknown backend: %.*s\n", (int)len, at), 1;
        at += len + (at[len] == ',');
    }
    if (out_path && !write_json(out_path)) return fprintf(stderr, "%s could not be written\n", out_path), 1;
    return 0;
}
