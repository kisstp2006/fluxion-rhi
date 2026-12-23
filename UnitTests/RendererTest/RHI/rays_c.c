/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Ray meshes and scenes on Direct3D 12, on the software device (with
 * "software" as its argument, on that one alone) and each card, and on
 * Vulkan: what a ray traced by a shader meets is what trying every triangle
 * here says it should, and builds, refits and compactions change nothing they
 * should not. A card whose shaders trace no rays, and every one on Vulkan,
 * builds, refits and compacts all the same; a device that does neither
 * refuses. The shaders are the files in Data/Base/Shaders/Tests, their DXIL
 * and SPIR-V built by Tools/Shaders/compile-test-shaders.ps1. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fluxion_rhi.h"
#include "fluxion_test.h"
#if defined(_WIN32)
# include "rhi_d3d12_messages.h"
#endif

static const unsigned char ray_query_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/ray-query.dxil"
};
static const unsigned char ray_query_pixel_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/ray-query-pixel.dxil"
};
static const unsigned char fullscreen_vertex_dxil[] = {
#embed "../../../Data/Base/Shaders/Tests/fullscreen-vertex.dxil"
};
static const char ray_instances_hlsl[] = {
#embed "../../../Data/Base/Shaders/Tests/ray-instances.hlsl"
    , 0};

static _Alignas(4) const unsigned char ray_instances_spv[] = {
#embed "../../../Data/Base/Shaders/Tests/ray-instances.spv"
};

#define BYTES(a) (const void *)(a), sizeof(a)
#define WORDS(a) (const uint32_t *)(const void *)(a), sizeof(a) / 4
#define COUNT(a) (uint32_t)(sizeof(a) / sizeof *(a))

enum {
    SIDE = 64,       /* ray-query-pixel's target */
    GROUP = 64,      /* the threads of ray-query's workgroups */
    EVERY_RAY = 0xFF,
    WHITE = 0xFF,
    PATIENCE = 1000, /* flushes a size is waited for */
};

static const float FAR_AWAY = 1000, CLOSE = 1e-4f;

/* As ray-query.hlsl reads and writes them. */
typedef struct ray { float origin[3], nearest, direction[3], farthest; } ray;
typedef struct hit {
    float distance, second, third; /* -1: nothing met; the second and third corners' shares */
    uint32_t number, triangle, range, front, instance;
} hit;

/* ---- Helpers ------------------------------------------------------------ */

static bool has(fx_rhi_device *device, uint32_t feature) { return (fx_rhi_device_caps(device)->features & feature) != 0; }

static fx_rhi_result said(fx_rhi_device *device, fx_rhi_result r, const char *what) {
    if (r != FX_RHI_OK) fprintf(stderr, "%s: %d %s\n", what, (int)r, fx_rhi_device_diagnostics(device));
    return r;
}

static bool submitted(fx_rhi_device *device) { return said(device, fx_rhi_submit(device), "submit") == FX_RHI_OK; }

static fx_rhi_buffer buffer_of(fx_rhi_device *device, fx_rhi_buffer_kind kind, uint32_t usage, size_t size, const void *data) {
    fx_rhi_buffer buffer = {0};
    fx_rhi_buffer_desc desc = {.kind = kind, .usage = usage, .size = size, .data = data, .data_size = data ? size : 0};
    FX_REQUIRE(said(device, fx_rhi_create_buffer(device, &desc, &buffer), "create_buffer") == FX_RHI_OK);
    return buffer;
}

/* What a ray mesh is made of, on the CPU. */
typedef struct shape {
    const float *positions; /* three floats a vertex, tight */
    const uint32_t *indices;
    uint32_t vertex_count, index_count;
    const fx_rhi_ray_range *ranges; /* NULL: one solid range of it all */
    uint32_t range_count;
} shape;

typedef struct built {
    fx_rhi_ray_mesh mesh;
    fx_rhi_buffer vertices, indices;
} built;

/* A shape's buffers and its mesh, not built yet. */
static built mesh_of(fx_rhi_device *device, const shape *s, uint32_t flags) {
    fx_rhi_ray_range whole = {.index_count = s->index_count};
    built b = {.vertices = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS, s->vertex_count * 3 * sizeof(float), s->positions),
               .indices = buffer_of(device, FX_RHI_INDEX_BUFFER, FX_RHI_BUFFER_RAYS, s->index_count * sizeof(uint32_t), s->indices)};
    fx_rhi_ray_mesh_desc desc = {.ranges = s->ranges ? s->ranges : &whole, .range_count = s->ranges ? s->range_count : 1, .vertex_count = s->vertex_count,
                                 .index_format = FX_RHI_INDEX_U32, .flags = flags};
    FX_REQUIRE(said(device, fx_rhi_create_ray_mesh(device, &desc, &b.mesh), "create_ray_mesh") == FX_RHI_OK);
    return b;
}

static void build(fx_rhi_device *device, const built *b, fx_rhi_ray_build how) { fx_rhi_cmd_build_ray_mesh(device, b->mesh, b->vertices, 0, b->indices, 0, how); }

static void destroy(fx_rhi_device *device, const built *b) {
    fx_rhi_destroy_ray_mesh(device, b->mesh);
    fx_rhi_destroy_buffer(device, b->vertices);
    fx_rhi_destroy_buffer(device, b->indices);
}

static fx_rhi_ray_info info_of(fx_rhi_device *device, fx_rhi_ray_mesh mesh) {
    fx_rhi_ray_info info = {0};
    FX_CHECK(fx_rhi_ray_mesh_info_of(device, mesh, &info) == FX_RHI_OK);
    return info;
}

static fx_rhi_ray_scene scene_for(fx_rhi_device *device, uint32_t capacity) {
    fx_rhi_ray_scene scene = {0};
    FX_REQUIRE(said(device, fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = capacity}, &scene), "create_ray_scene") == FX_RHI_OK);
    return scene;
}

/* A mesh where it is, met by every ray. */
static fx_rhi_ray_instance standing(fx_rhi_device *device, fx_rhi_ray_mesh mesh) {
    return (fx_rhi_ray_instance){.transform = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}, .mask = EVERY_RAY, .mesh = info_of(device, mesh).address};
}

/* The scene built of these records in the list being recorded. */
static void place(fx_rhi_device *device, fx_rhi_ray_scene scene, const fx_rhi_ray_instance *instances, uint32_t count) {
    fx_rhi_buffer records = buffer_of(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, count * sizeof *instances, instances);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, count);
    FX_CHECK(submitted(device));
    fx_rhi_destroy_buffer(device, records);
}

/* A scene of its own of these records, with meshes built before. */
static fx_rhi_ray_scene scene_of(fx_rhi_device *device, const fx_rhi_ray_instance *instances, uint32_t count) {
    fx_rhi_ray_scene scene = scene_for(device, count);
    fx_rhi_begin(device);
    place(device, scene, instances, count);
    return scene;
}

/* A mesh built and alone in a scene. */
static fx_rhi_ray_scene scene_alone(fx_rhi_device *device, const built *b) {
    fx_rhi_begin(device);
    build(device, b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_instance one = standing(device, b->mesh);
    return scene_of(device, &one, 1);
}

/* ---- Tracing ------------------------------------------------------------ */

static fx_rhi_pipeline tracer; /* ray-query's */

typedef struct tracing {
    fx_rhi_buffer look, rays, hits;
    uint32_t count;
} tracing;

static tracing tracing_of(fx_rhi_device *device, uint32_t mask, const ray *rays, uint32_t count) {
    uint32_t look[4] = {mask, count};
    return (tracing){.look = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof look, look),
                     .rays = buffer_of(device, FX_RHI_STORAGE_BUFFER, 0, count * sizeof *rays, rays),
                     .hits = buffer_of(device, FX_RHI_STORAGE_BUFFER, 0, count * sizeof(hit), NULL), .count = count};
}

static void record_tracing(fx_rhi_device *device, const tracing *t, fx_rhi_ray_scene scene) {
    fx_rhi_cmd_barrier_buffer(device, t->rays, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_barrier_buffer(device, t->hits, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, tracer);
    fx_rhi_cmd_set_ray_scene(device, scene);
    fx_rhi_cmd_set_uniform_buffer(device, 0, t->look, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, t->rays, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 1, t->hits, 0, 0);
    fx_rhi_cmd_dispatch(device, (t->count + GROUP - 1) / GROUP, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, t->hits, FX_RHI_ACCESS_READ);
}

static void take_hits(fx_rhi_device *device, tracing *t, hit *out) {
    FX_CHECK(said(device, fx_rhi_read_buffer(device, t->hits, 0, out, t->count * sizeof *out), "read_buffer") == FX_RHI_OK);
    fx_rhi_destroy_buffer(device, t->look);
    fx_rhi_destroy_buffer(device, t->rays);
    fx_rhi_destroy_buffer(device, t->hits);
}

static void trace(fx_rhi_device *device, fx_rhi_ray_scene scene, uint32_t mask, const ray *rays, uint32_t count, hit *out) {
    tracing t = tracing_of(device, mask, rays, count);
    fx_rhi_begin(device);
    record_tracing(device, &t, scene);
    FX_CHECK(submitted(device));
    take_hits(device, &t, out);
}

static hit trace_one(fx_rhi_device *device, fx_rhi_ray_scene scene, uint32_t mask, ray r) {
    hit h = {0};
    trace(device, scene, mask, &r, 1, &h);
    return h;
}

/* Along z from the plane z = 0. */
static ray ahead(float x, float y) { return (ray){{x, y, 0}, 0, {0, 0, 1}, FAR_AWAY}; }

static bool near_to(float a, float b) { return fabsf(a - b) <= CLOSE * (1 + fabsf(b)); }

static bool missed(hit h) { return h.distance == -1; }

/* ---- What is met -------------------------------------------------------- */

/* A right triangle two in front of the origin, its corners the origin's, up
 * and right: a ray along z sees them go round clockwise. */
static const float corner_positions[] = {0, 0, 2, 0, 1, 2, 1, 0, 2};
static const uint32_t corner_indices[] = {0, 1, 2};
static const shape corner = {.positions = corner_positions, .indices = corner_indices, .vertex_count = 3, .index_count = 3};
static const fx_rhi_ray_range corner_cut_out = {.index_count = 3, .cut_out = true};
static const shape leaf = {.positions = corner_positions, .indices = corner_indices, .vertex_count = 3, .index_count = 3, .ranges = &corner_cut_out, .range_count = 1};

static void a_ray_meets_a_triangle(fx_rhi_device *device) {
    built b = mesh_of(device, &corner, 0);
    fx_rhi_ray_scene scene = scene_alone(device, &b);
    ray behind = {{0.25f, 0.5f, 5}, 0, {0, 0, -1}, FAR_AWAY}, longer = {{0.25f, 0.5f, 0}, 0, {0, 0, 0.5f}, FAR_AWAY};
    ray short_of = ahead(0.25f, 0.5f), past = short_of;
    short_of.farthest = 1.5f, past.nearest = 2.5f;
    ray rays[] = {ahead(0.25f, 0.5f), ahead(0.75f, 0.75f), ahead(-0.25f, 0.5f), behind, longer, short_of, past};
    hit hits[COUNT(rays)];
    trace(device, scene, EVERY_RAY, rays, COUNT(rays), hits);
    FX_CHECK(near_to(hits[0].distance, 2) && near_to(hits[0].second, 0.5f) && near_to(hits[0].third, 0.25f) && hits[0].front);
    FX_CHECK(missed(hits[1]) && missed(hits[2]));
    FX_CHECK(near_to(hits[3].distance, 3) && !hits[3].front);
    FX_CHECK(near_to(hits[4].distance, 4)); /* in lengths of the ray's direction */
    FX_CHECK(missed(hits[5]) && missed(hits[6]));
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &b);
}

/* A mask shares a bit or is passed by, as an instance of no mesh is. */
static void a_mask_picks_instances(fx_rhi_device *device) {
    built b = mesh_of(device, &corner, 0);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_instance near_one = standing(device, b.mesh), far_one = near_one, never = near_one, none = near_one;
    near_one.number = 7, near_one.mask = 1;
    far_one.number = 0xABCDEF, far_one.mask = 2 | 4, far_one.transform[2][3] = 3;
    never.mask = 0, never.transform[2][3] = -1;
    none.mesh = 0, none.transform[2][3] = -1;
    fx_rhi_ray_instance all[] = {never, near_one, none, far_one};
    fx_rhi_ray_scene scene = scene_of(device, all, COUNT(all));
    ray r = ahead(0.25f, 0.25f);
    hit h = trace_one(device, scene, EVERY_RAY, r);
    FX_CHECK(h.number == 7 && h.instance == 1 && near_to(h.distance, 2));
    h = trace_one(device, scene, 4, r);
    FX_CHECK(h.number == 0xABCDEF && h.instance == 3 && near_to(h.distance, 5));
    FX_CHECK(missed(trace_one(device, scene, 8, r)));
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &b);
}

/* Turned over by a transform a triangle keeps its front, the mesh's own;
 * the flag turns it. */
static void a_mirrored_instance_keeps_its_front(fx_rhi_device *device) {
    built b = mesh_of(device, &corner, 0);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_instance mirrored = standing(device, b.mesh), turned = mirrored;
    mirrored.transform[0][0] = -1;
    turned.transform[0][3] = 2, turned.flags = FX_RHI_RAY_FRONT_CCW;
    fx_rhi_ray_instance both[] = {mirrored, turned};
    fx_rhi_ray_scene scene = scene_of(device, both, COUNT(both));
    ray rays[] = {ahead(-0.25f, 0.5f), ahead(0.25f, 0.5f), ahead(2.25f, 0.5f)};
    hit hits[COUNT(rays)];
    trace(device, scene, EVERY_RAY, rays, COUNT(rays), hits);
    FX_CHECK(near_to(hits[0].distance, 2) && near_to(hits[0].second, 0.5f) && near_to(hits[0].third, 0.25f) && hits[0].front);
    FX_CHECK(missed(hits[1]));
    FX_CHECK(near_to(hits[2].distance, 2) && !hits[2].front);
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &b);
}

/* The shader keeps the half of a cut-out triangle towards its first corner,
 * and sees through the rest to what is behind; an instance's flags say
 * otherwise than its ranges. */
static void a_cut_out_triangle_asks(fx_rhi_device *device) {
    built cut = mesh_of(device, &leaf, 0), solid = mesh_of(device, &corner, 0);
    fx_rhi_begin(device);
    build(device, &cut, FX_RHI_RAY_BUILD);
    build(device, &solid, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_instance front = standing(device, cut.mesh), back = standing(device, solid.mesh);
    back.transform[2][3] = 1, back.number = 1;
    fx_rhi_ray_instance both[] = {front, back};
    fx_rhi_ray_scene scene = scene_of(device, both, COUNT(both));
    ray rays[] = {ahead(0.1f, 0.1f), ahead(0.4f, 0.4f)};
    hit hits[COUNT(rays)];
    trace(device, scene, EVERY_RAY, rays, COUNT(rays), hits);
    FX_CHECK(hits[0].number == 0 && near_to(hits[0].distance, 2));
    FX_CHECK(hits[1].number == 1 && near_to(hits[1].distance, 3));
    both[0].flags = FX_RHI_RAY_SOLID, both[1].flags = FX_RHI_RAY_CUT_OUT;
    fx_rhi_begin(device);
    place(device, scene, both, COUNT(both));
    trace(device, scene, EVERY_RAY, rays, COUNT(rays), hits);
    FX_CHECK(hits[0].number == 0 && hits[1].number == 0 && near_to(hits[1].distance, 2));
    fx_rhi_begin(device);
    place(device, scene, &both[1], 1);
    trace(device, scene, EVERY_RAY, rays, COUNT(rays), hits);
    FX_CHECK(near_to(hits[0].distance, 3) && missed(hits[1]));
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &cut);
    destroy(device, &solid);
}

static void an_empty_scene_is_missed(fx_rhi_device *device) {
    fx_rhi_ray_scene scene = scene_for(device, 4);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, (fx_rhi_buffer){0}, 0, 0);
    FX_CHECK(submitted(device));
    FX_CHECK(missed(trace_one(device, scene, EVERY_RAY, ahead(0, 0))));
    fx_rhi_destroy_ray_scene(device, scene);
}

/* ---- Every triangle tried ----------------------------------------------- */

static uint32_t random_state = 0x9E3779B9;

/* From low up to high, the same row of numbers every run. */
static float random_from(float low, float high) {
    random_state ^= random_state << 13, random_state ^= random_state >> 17, random_state ^= random_state << 5;
    return low + (high - low) * ((float)(random_state >> 8) / (float)(1 << 24));
}

typedef struct vec { double x, y, z; } vec;
static vec minus(vec a, vec b) { return (vec){a.x - b.x, a.y - b.y, a.z - b.z}; }
static double dot(vec a, vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static vec cross(vec a, vec b) { return (vec){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static vec vec_of(const float *p) { return (vec){p[0], p[1], p[2]}; }

static vec through(const float m[3][4], vec p) {
    return (vec){m[0][0] * p.x + m[0][1] * p.y + m[0][2] * p.z + m[0][3], m[1][0] * p.x + m[1][1] * p.y + m[1][2] * p.z + m[1][3],
                 m[2][0] * p.x + m[2][1] * p.y + m[2][2] * p.z + m[2][3]};
}

/* A mesh as the GPU reads it, for the CPU to read the same. */
typedef struct soup {
    const uint8_t *vertices, *indices;
    uint32_t vertex_stride, index_size;
    const fx_rhi_ray_range *ranges;
    uint32_t range_count;
} soup;

static vec corner_of(const soup *s, const fx_rhi_ray_range *range, uint32_t at) {
    const uint8_t *from = s->indices + (size_t)(range->first_index + at) * s->index_size;
    uint32_t index = 0;
    memcpy(&index, from, s->index_size); /* the low half first: every machine this runs on */
    float p[3];
    memcpy(p, s->vertices + (size_t)(index + range->first_vertex) * s->vertex_stride, sizeof p);
    return vec_of(p);
}

/* The nearest of every triangle of every instance; false where the ray
 * passes so near an edge, a cut or two triangles as near as each other that
 * rounding decides. */
static bool try_every_triangle(const soup *meshes, const fx_rhi_ray_instance *instances, const uint32_t *mesh_of_instance, uint32_t count, uint32_t mask,
                               const ray *r, hit *out) {
    const double MARGIN = 1e-4;
    vec from = vec_of(r->origin), along = vec_of(r->direction);
    double best = r->farthest, second_best = r->farthest;
    bool clear = true;
    *out = (hit){.distance = -1};
    for (uint32_t i = 0; i < count; i++) {
        if (!(instances[i].mask & mask)) continue;
        const soup *s = &meshes[mesh_of_instance[i]];
        for (uint32_t g = 0; g < s->range_count; g++) {
            for (uint32_t t = 0; t < s->ranges[g].index_count / 3; t++) {
                vec own[3], at[3];
                for (uint32_t k = 0; k < 3; k++) own[k] = corner_of(s, &s->ranges[g], t * 3 + k), at[k] = through(instances[i].transform, own[k]);
                vec e1 = minus(at[1], at[0]), e2 = minus(at[2], at[0]), p = cross(along, e2);
                double det = dot(e1, p);
                if (det == 0) continue;
                vec off = minus(from, at[0]), q = cross(off, e1);
                double u = dot(off, p) / det, v = dot(along, q) / det, distance = dot(e2, q) / det;
                if (distance < r->nearest || distance > r->farthest || u < -MARGIN || v < -MARGIN || u + v > 1 + MARGIN) continue;
                bool cut_out = s->ranges[g].cut_out;
                double edge = fmin(fmin(fabs(u), fabs(v)), fabs(1 - u - v));
                if (cut_out) edge = fmin(edge, fabs(u + v - 0.5));
                if (edge < MARGIN && distance < best) clear = false;
                if (u < 0 || v < 0 || u + v > 1 || (cut_out && u + v >= 0.5)) continue;
                if (distance >= best) {
                    second_best = fmin(second_best, distance);
                    continue;
                }
                second_best = best, best = distance;
                /* Which way it faces is the mesh's own to say: a mirror turns det over with it. */
                const float(*m)[4] = instances[i].transform;
                vec rows[3] = {{m[0][0], m[0][1], m[0][2]}, {m[1][0], m[1][1], m[1][2]}, {m[2][0], m[2][1], m[2][2]}};
                bool mirrored = dot(rows[0], cross(rows[1], rows[2])) < 0;
                *out = (hit){(float)distance, (float)u, (float)v, instances[i].number, t, g, (det > 0) != mirrored, i};
            }
        }
    }
    return clear && (second_best - best > MARGIN || second_best == r->farthest);
}

/* Meshes of loose triangles: one of 16-bit indices, in ranges with their own
 * first vertex, some cut out; one of 32-bit, its positions among other
 * things and both its buffers read from further in. Instances of them
 * anywhere, turned, stretched and mirrored. */
static void random_rays_meet_what_every_triangle_says(fx_rhi_device *device) {
    enum { TRIANGLES = 40, VERTICES = TRIANGLES * 3, STRIDE = 20, WORDS_EACH = STRIDE / 4, SKIPPED = 8, INSTANCES = 12, RAYS = 2000, MASK = 1 };
    static float tight[VERTICES * 3], among[SKIPPED + VERTICES * WORDS_EACH];
    static uint16_t shorts[VERTICES];
    static uint32_t longs[SKIPPED + VERTICES];
    static const fx_rhi_ray_range parts[] = {{.first_index = 0, .index_count = 30}, {.first_index = 30, .index_count = 45, .first_vertex = 30, .cut_out = true},
                                             {.first_index = 75, .index_count = 45, .first_vertex = 75}};
    static const fx_rhi_ray_range whole = {.index_count = VERTICES};
    for (uint32_t t = 0; t < TRIANGLES; t++) {
        for (uint32_t m = 0; m < 2; m++) {
            float middle[3] = {random_from(-1, 1), random_from(-1, 1), random_from(-1, 1)};
            for (uint32_t k = 0; k < 9; k++) {
                float value = middle[k % 3] + random_from(-0.5f, 0.5f);
                if (m) among[SKIPPED + (t * 3 + k / 3) * WORDS_EACH + k % 3] = value;
                else tight[t * 9 + k] = value;
            }
        }
    }
    for (uint32_t p = 0; p < COUNT(parts); p++)
        for (uint32_t i = 0; i < parts[p].index_count; i++) shorts[parts[p].first_index + i] = (uint16_t)i;
    for (uint32_t i = 0; i < VERTICES; i++) longs[SKIPPED + i] = VERTICES - 1 - i;

    fx_rhi_buffer buffers[] = {buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS, sizeof tight, tight),
                               buffer_of(device, FX_RHI_INDEX_BUFFER, FX_RHI_BUFFER_RAYS, sizeof shorts, shorts),
                               buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS, sizeof among, among),
                               buffer_of(device, FX_RHI_INDEX_BUFFER, FX_RHI_BUFFER_RAYS, sizeof longs, longs)};
    fx_rhi_ray_mesh meshes[2];
    fx_rhi_ray_mesh_desc first = {.ranges = parts, .range_count = COUNT(parts), .vertex_count = VERTICES, .index_format = FX_RHI_INDEX_U16};
    fx_rhi_ray_mesh_desc second = {.ranges = &whole, .range_count = 1, .vertex_stride = STRIDE, .vertex_count = VERTICES, .index_format = FX_RHI_INDEX_U32,
                                   .flags = FX_RHI_RAY_FAST_BUILD};
    FX_REQUIRE(fx_rhi_create_ray_mesh(device, &first, &meshes[0]) == FX_RHI_OK && fx_rhi_create_ray_mesh(device, &second, &meshes[1]) == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_mesh(device, meshes[0], buffers[0], 0, buffers[1], 0, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_build_ray_mesh(device, meshes[1], buffers[2], SKIPPED * sizeof(float), buffers[3], SKIPPED * sizeof(uint32_t), FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));

    const soup soups[] = {{(const uint8_t *)tight, (const uint8_t *)shorts, 3 * sizeof(float), sizeof(uint16_t), parts, COUNT(parts)},
                          {(const uint8_t *)(among + SKIPPED), (const uint8_t *)(longs + SKIPPED), STRIDE, sizeof(uint32_t), &whole, 1}};
    fx_rhi_ray_instance instances[INSTANCES];
    uint32_t which[INSTANCES];
    for (uint32_t i = 0; i < INSTANCES; i++) {
        which[i] = i % 2;
        instances[i] = (fx_rhi_ray_instance){.number = 1000 + i, .mask = i % 6 == 5 ? 2 : 3, .mesh = info_of(device, meshes[which[i]]).address};
        for (uint32_t row = 0; row < 3; row++) {
            for (uint32_t column = 0; column < 3; column++) instances[i].transform[row][column] = random_from(-0.8f, 0.8f) + (row == column ? 1.0f : 0.0f);
            instances[i].transform[row][3] = random_from(-4, 4);
        }
        if (i % 3 == 2) /* mirrored */
            for (uint32_t row = 0; row < 3; row++) instances[i].transform[row][0] = -instances[i].transform[row][0];
    }
    fx_rhi_ray_scene scene = scene_of(device, instances, INSTANCES);
    static ray rays[RAYS];
    static hit hits[RAYS];
    for (uint32_t i = 0; i < RAYS; i++) {
        vec from = {random_from(-8, 8), random_from(-8, 8), random_from(-8, 8)}, to = {random_from(-4, 4), random_from(-4, 4), random_from(-4, 4)};
        vec along = minus(to, from);
        rays[i] = (ray){{(float)from.x, (float)from.y, (float)from.z}, 0.01f, {(float)along.x, (float)along.y, (float)along.z}, 4};
    }
    trace(device, scene, MASK, rays, RAYS, hits);
    uint32_t met = 0, too_close = 0, wrong = 0;
    for (uint32_t i = 0; i < RAYS; i++) {
        hit expected;
        if (!try_every_triangle(soups, instances, which, INSTANCES, MASK, &rays[i], &expected)) {
            too_close++;
            continue;
        }
        const hit *h = &hits[i];
        bool same = missed(expected) ? missed(*h)
                                     : fabsf(h->distance - expected.distance) < 1e-3f && fabsf(h->second - expected.second) < 1e-2f &&
                                           fabsf(h->third - expected.third) < 1e-2f && h->number == expected.number && h->triangle == expected.triangle &&
                                           h->range == expected.range && h->front == expected.front && h->instance == expected.instance;
        met += !missed(expected);
        if (!same && !wrong++)
            fprintf(stderr, "ray %u: %f (%f %f) of %u triangle %u range %u front %u, not %f (%f %f) of %u triangle %u range %u front %u\n", i, h->distance, h->second,
                    h->third, h->number, h->triangle, h->range, h->front, expected.distance, expected.second, expected.third, expected.number, expected.triangle,
                    expected.range, expected.front);
    }
    printf("    %d rays: %u met something, %u too close to an edge to say, %u wrong\n", RAYS, met, too_close, wrong);
    FX_CHECK(wrong == 0 && met > RAYS / 5 && met < RAYS && too_close < RAYS / 20);
    fx_rhi_destroy_ray_scene(device, scene);
    for (uint32_t i = 0; i < COUNT(meshes); i++) fx_rhi_destroy_ray_mesh(device, meshes[i]);
    for (uint32_t i = 0; i < COUNT(buffers); i++) fx_rhi_destroy_buffer(device, buffers[i]);
}

/* ---- Refits and compaction ---------------------------------------------- */

enum { GRID = 48, GRID_CORNERS = GRID + 1, GRID_VERTICES = GRID_CORNERS * GRID_CORNERS, GRID_INDICES = GRID * GRID * 6, GRID_RAYS = 1024 };

/* A sheet over the unit square two away, in waves as deep as told. */
static shape sheet(float depth) {
    static float positions[GRID_VERTICES * 3];
    static uint32_t indices[GRID_INDICES];
    for (uint32_t i = 0; i < GRID_VERTICES; i++) {
        float x = (float)(i % GRID_CORNERS) / GRID, y = (float)(i / GRID_CORNERS) / GRID;
        positions[i * 3] = x, positions[i * 3 + 1] = y, positions[i * 3 + 2] = 2 + depth * sinf(9 * x) * cosf(7 * y);
    }
    uint32_t *at = indices;
    for (uint32_t cell = 0; cell < GRID * GRID; cell++) {
        uint32_t a = cell / GRID * GRID_CORNERS + cell % GRID, b = a + 1, c = a + GRID_CORNERS, d = c + 1;
        const uint32_t two[] = {a, c, b, b, c, d};
        memcpy(at, two, sizeof two);
        at += COUNT(two);
    }
    return (shape){.positions = positions, .indices = indices, .vertex_count = GRID_VERTICES, .index_count = GRID_INDICES};
}

/* Slanting, over and past the sheet: enough of them miss. */
static const ray *sheet_rays(void) {
    static ray rays[GRID_RAYS];
    if (rays[0].farthest) return rays;
    for (uint32_t i = 0; i < GRID_RAYS; i++)
        rays[i] = (ray){{random_from(-0.2f, 1.2f), random_from(-0.2f, 1.2f), 0}, 0, {random_from(-0.2f, 0.2f), random_from(-0.2f, 0.2f), 1}, FAR_AWAY};
    return rays;
}

/* Rays that meet the same: up to rounding, which picks either side of an
 * edge two triangles share. */
static bool same_hits(const hit *a, const hit *b) {
    uint32_t met = 0, other_side = 0;
    for (uint32_t i = 0; i < GRID_RAYS; i++) {
        if (missed(a[i]) != missed(b[i]) || (!missed(a[i]) && fabsf(a[i].distance - b[i].distance) > 1e-3f)) return false;
        met += !missed(a[i]);
        other_side += a[i].triangle != b[i].triangle;
    }
    return met > GRID_RAYS / 4 && met < GRID_RAYS && other_side < GRID_RAYS / 100;
}

/* The size a compaction needs, asked between submits as a game would. */
static uint64_t compacted_size(fx_rhi_device *device, fx_rhi_ray_mesh mesh) {
    for (int i = 0; i < PATIENCE; i++) {
        uint64_t bytes = info_of(device, mesh).compacted_bytes;
        if (bytes) return bytes;
        FX_REQUIRE(fx_rhi_flush(device) == FX_RHI_OK);
#if defined(_WIN32)
        Sleep(1);
#endif
    }
    return 0;
}

static void a_refit_is_a_rebuild(fx_rhi_device *device) {
    static hit before[GRID_RAYS], refitted[GRID_RAYS], rebuilt[GRID_RAYS];
    shape flat = sheet(0.02f);
    built moving = mesh_of(device, &flat, FX_RHI_RAY_REFITTABLE);
    fx_rhi_ray_scene scene = scene_alone(device, &moving);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, before);
    shape waves = sheet(0.4f);
    built anew = mesh_of(device, &waves, 0);
    fx_rhi_ray_scene other = scene_alone(device, &anew);
    trace(device, other, EVERY_RAY, sheet_rays(), GRID_RAYS, rebuilt);
    uint64_t address = info_of(device, moving.mesh).address;
    FX_CHECK(fx_rhi_update_buffer(device, moving.vertices, 0, waves.positions, GRID_VERTICES * 3 * sizeof(float)) == FX_RHI_OK);
    fx_rhi_begin(device);
    build(device, &moving, FX_RHI_RAY_REFIT);
    fx_rhi_ray_instance one = standing(device, moving.mesh);
    place(device, scene, &one, 1);
    FX_CHECK(info_of(device, moving.mesh).address == address);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, refitted);
    FX_CHECK(same_hits(refitted, rebuilt) && !same_hits(refitted, before));
    fx_rhi_destroy_ray_scene(device, scene);
    fx_rhi_destroy_ray_scene(device, other);
    destroy(device, &moving);
    destroy(device, &anew);
}

/* Smaller, elsewhere, and met the same; then refitted where it is, and
 * built anew at its full size. */
static void compaction_changes_no_hit(fx_rhi_device *device) {
    static hit full[GRID_RAYS], compacted[GRID_RAYS], again[GRID_RAYS];
    shape waves = sheet(0.4f);
    built b = mesh_of(device, &waves, FX_RHI_RAY_REFITTABLE | FX_RHI_RAY_COMPACTABLE);
    fx_rhi_ray_info before = info_of(device, b.mesh);
    FX_CHECK(before.address && before.bytes && !before.compacted_bytes);
    fx_rhi_ray_scene scene = scene_alone(device, &b);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, full);
    uint64_t needed = compacted_size(device, b.mesh);
    FX_CHECK(needed && needed <= before.bytes); /* the software device never gains */
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, b.mesh);
    FX_CHECK(submitted(device));
    fx_rhi_ray_info after = info_of(device, b.mesh);
    FX_CHECK(after.address != before.address && after.bytes == needed && after.compacted_bytes == needed);
    fx_rhi_ray_instance one = standing(device, b.mesh);
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, b.mesh); /* already */
    place(device, scene, &one, 1);
    FX_CHECK(info_of(device, b.mesh).address == after.address);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, compacted);
    FX_CHECK(memcmp(full, compacted, sizeof full) == 0);

    shape flat = sheet(0.02f);
    FX_CHECK(fx_rhi_update_buffer(device, b.vertices, 0, flat.positions, GRID_VERTICES * 3 * sizeof(float)) == FX_RHI_OK);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_REFIT);
    place(device, scene, &one, 1);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, compacted);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_info anew = info_of(device, b.mesh);
    FX_CHECK(anew.bytes == before.bytes);
    one = standing(device, b.mesh);
    fx_rhi_begin(device);
    place(device, scene, &one, 1);
    trace(device, scene, EVERY_RAY, sheet_rays(), GRID_RAYS, again);
    FX_CHECK(same_hits(compacted, again) && !same_hits(compacted, full));
    FX_CHECK(compacted_size(device, b.mesh) != 0);
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &b);
}

/* ---- Orders ------------------------------------------------------------- */

/* Built, traced, moved and traced again in one list: each sees what the one
 * before it left, and none what comes after. */
static void one_list_builds_and_traces(fx_rhi_device *device) {
    built b = mesh_of(device, &corner, FX_RHI_RAY_REFITTABLE);
    float nearer[COUNT(corner_positions)];
    memcpy(nearer, corner_positions, sizeof nearer);
    for (uint32_t i = 2; i < COUNT(nearer); i += 3) nearer[i] = 1;
    fx_rhi_buffer moved = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS, sizeof nearer, nearer);
    fx_rhi_ray_instance one = standing(device, b.mesh);
    fx_rhi_buffer records = buffer_of(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, sizeof one, &one);
    fx_rhi_ray_scene scene = scene_for(device, 1);
    ray r = ahead(0.25f, 0.25f);
    tracing first = tracing_of(device, EVERY_RAY, &r, 1), second = tracing_of(device, EVERY_RAY, &r, 1);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    record_tracing(device, &first, scene);
    fx_rhi_cmd_build_ray_mesh(device, b.mesh, moved, 0, b.indices, 0, FX_RHI_RAY_REFIT);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    record_tracing(device, &second, scene);
    FX_CHECK(submitted(device));
    hit hits[2];
    take_hits(device, &first, &hits[0]);
    take_hits(device, &second, &hits[1]);
    FX_CHECK(near_to(hits[0].distance, 2) && near_to(hits[1].distance, 1));
    fx_rhi_destroy_ray_scene(device, scene);
    fx_rhi_destroy_buffer(device, records);
    fx_rhi_destroy_buffer(device, moved);
    destroy(device, &b);
}

/* The records a dispatch wrote, built from in the same list. */
static void a_shader_writes_the_instances(fx_rhi_device *device) {
    enum { WRITTEN = 4, SPACING = 2 }; /* ray-instances' threads */
    fx_rhi_shader shader;
    fx_rhi_shader_desc sd = {.hlsl = {.compute = ray_instances_hlsl}, .spirv = {.compute = WORDS(ray_instances_spv)}};
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, &sd, &shader), "create_shader") == FX_RHI_OK);
    fx_rhi_pipeline writer;
    FX_REQUIRE(fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &writer) == FX_RHI_OK);
    built b = mesh_of(device, &corner, 0);
    struct { uint64_t mesh; float spacing, unused; } look = {info_of(device, b.mesh).address, SPACING, 0};
    fx_rhi_buffer uniforms = buffer_of(device, FX_RHI_UNIFORM_BUFFER, 0, sizeof look, &look);
    fx_rhi_buffer records = buffer_of(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, WRITTEN * sizeof(fx_rhi_ray_instance), NULL);
    fx_rhi_ray_scene scene = scene_for(device, WRITTEN);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_barrier_buffer(device, records, FX_RHI_ACCESS_STORAGE);
    fx_rhi_cmd_set_pipeline(device, writer);
    fx_rhi_cmd_set_uniform_buffer(device, 0, uniforms, 0, 0);
    fx_rhi_cmd_set_storage_buffer(device, 0, records, 0, 0);
    fx_rhi_cmd_dispatch(device, 1, 1, 1);
    fx_rhi_cmd_barrier_buffer(device, records, FX_RHI_ACCESS_READ);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, WRITTEN);
    FX_CHECK(submitted(device));
    fx_rhi_ray_instance got[WRITTEN];
    FX_CHECK(fx_rhi_read_buffer(device, records, 0, got, sizeof got) == FX_RHI_OK);
    FX_CHECK(got[3].mesh == look.mesh && got[3].number == 30 && got[3].mask == EVERY_RAY && got[3].transform[0][3] == 3 * SPACING);
    if (has(device, FX_RHI_FEATURE_RAY_QUERIES)) {
        ray rays[WRITTEN];
        hit hits[WRITTEN];
        for (uint32_t i = 0; i < WRITTEN; i++) rays[i] = ahead(0.25f + (float)(i * SPACING), 0.25f);
        trace(device, scene, EVERY_RAY, rays, WRITTEN, hits);
        for (uint32_t i = 0; i < WRITTEN; i++) FX_CHECK(near_to(hits[i].distance, 2) && hits[i].number == i * 10);
    }
    fx_rhi_destroy_ray_scene(device, scene);
    fx_rhi_destroy_buffer(device, records);
    fx_rhi_destroy_buffer(device, uniforms);
    fx_rhi_destroy_pipeline(device, writer);
    fx_rhi_destroy_shader(device, shader);
    destroy(device, &b);
}

/* A pass's draws trace: white where the triangle is, black where it is not. */
static void a_fragment_shader_traces(fx_rhi_device *device) {
    fx_rhi_shader shader;
    fx_rhi_shader_desc sd = {.dxil = {.vertex = BYTES(fullscreen_vertex_dxil), .fragment = BYTES(ray_query_pixel_dxil)}};
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, &sd, &shader), "create_shader") == FX_RHI_OK);
    fx_rhi_pipeline pipeline;
    fx_rhi_pipeline_desc pd = {.shader = shader, .color_formats = {FX_RHI_RGBA8_UNORM}};
    FX_REQUIRE(said(device, fx_rhi_create_pipeline(device, &pd, &pipeline), "create_pipeline") == FX_RHI_OK);
    fx_rhi_texture target;
    fx_rhi_texture_desc td = {.width = SIDE, .height = SIDE, .format = FX_RHI_RGBA8_UNORM, .usage = FX_RHI_USAGE_RENDER_TARGET | FX_RHI_USAGE_SAMPLED};
    FX_REQUIRE(fx_rhi_create_texture(device, &td, &target) == FX_RHI_OK);
    built b = mesh_of(device, &corner, 0);
    fx_rhi_ray_instance one = standing(device, b.mesh);
    fx_rhi_buffer records = buffer_of(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, sizeof one, &one);
    fx_rhi_ray_scene scene = scene_for(device, 1);
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_texture(target);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    fx_rhi_cmd_begin_pass(device, &pass);
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_set_ray_scene(device, scene);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    fx_rhi_cmd_begin_pass(device, &pass); /* the scene set stays set */
    fx_rhi_cmd_set_pipeline(device, pipeline);
    fx_rhi_cmd_draw(device, 3, 1, 0);
    fx_rhi_cmd_end_pass(device);
    FX_CHECK(submitted(device));
    static uint8_t pixels[SIDE * SIDE * 4];
    FX_CHECK(fx_rhi_read_texture(device, target, &(fx_rhi_subresource){0, 0}, pixels, sizeof pixels) == FX_RHI_OK);
    const uint8_t *inside = pixels + (SIDE / 4 * SIDE + SIDE / 4) * 4, *outside = pixels + (SIDE * 3 / 4 * SIDE + SIDE * 3 / 4) * 4;
    FX_CHECK(inside[0] == WHITE && inside[1] == WHITE && outside[0] == 0 && outside[3] == WHITE);
    fx_rhi_destroy_ray_scene(device, scene);
    fx_rhi_destroy_buffer(device, records);
    fx_rhi_destroy_texture(device, target);
    fx_rhi_destroy_pipeline(device, pipeline);
    fx_rhi_destroy_shader(device, shader);
    destroy(device, &b);
}

/* Built on the graphics queue and traced beside it, behind its fence. */
static void the_compute_queue_traces(fx_rhi_device *device) {
    if (!has(device, FX_RHI_FEATURE_ASYNC_COMPUTE)) return;
    built b = mesh_of(device, &corner, 0);
    fx_rhi_ray_instance one = standing(device, b.mesh);
    fx_rhi_buffer records = buffer_of(device, FX_RHI_STORAGE_BUFFER, FX_RHI_BUFFER_RAYS, sizeof one, &one);
    fx_rhi_ray_scene scene = scene_for(device, 1);
    fx_rhi_fence made, traced;
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    fx_rhi_cmd_build_ray_scene(device, scene, records, 0, 1);
    FX_CHECK(said(device, fx_rhi_submit_to(device, FX_RHI_QUEUE_GRAPHICS, (fx_rhi_fence){0}, &made), "submit_to graphics") == FX_RHI_OK);
    ray r = ahead(0.25f, 0.25f);
    tracing t = tracing_of(device, EVERY_RAY, &r, 1);
    fx_rhi_begin(device);
    record_tracing(device, &t, scene);
    FX_CHECK(said(device, fx_rhi_submit_to(device, FX_RHI_QUEUE_COMPUTE, made, &traced), "submit_to compute") == FX_RHI_OK);
    FX_CHECK(fx_rhi_wait_fence(device, traced) == FX_RHI_OK);
    hit h;
    take_hits(device, &t, &h);
    FX_CHECK(near_to(h.distance, 2));
    fx_rhi_destroy_ray_scene(device, scene);
    fx_rhi_destroy_buffer(device, records);
    destroy(device, &b);
}

/* ---- Builds alone ------------------------------------------------------- */

/* A mesh stays where it was made through builds and refits, is told what it
 * needs only once the GPU has built it, goes to another address compacted,
 * stays there refitted, and has its full size again built anew. */
static void a_mesh_moves_only_when_compacted(fx_rhi_device *device) {
    shape waves = sheet(0.4f);
    built b = mesh_of(device, &waves, FX_RHI_RAY_REFITTABLE | FX_RHI_RAY_COMPACTABLE);
    fx_rhi_ray_info made = info_of(device, b.mesh);
    FX_CHECK(made.address && made.bytes && !made.compacted_bytes);
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    build(device, &b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    fx_rhi_ray_info now = info_of(device, b.mesh);
    FX_CHECK(now.address == made.address && now.bytes == made.bytes && !now.compacted_bytes); /* not handed to the GPU yet */
    uint64_t needed = compacted_size(device, b.mesh);
    FX_CHECK(needed && needed <= made.bytes);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_REFIT);
    FX_CHECK(submitted(device));
    now = info_of(device, b.mesh);
    FX_CHECK(now.address == made.address && now.compacted_bytes == needed);
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, b.mesh);
    FX_CHECK(submitted(device));
    fx_rhi_ray_info compacted = info_of(device, b.mesh);
    printf("    a sheet of %d triangles: %llu bytes, compacted %llu\n", GRID_INDICES / 3, (unsigned long long)made.bytes, (unsigned long long)compacted.bytes);
    FX_CHECK(compacted.address != made.address && compacted.bytes == needed && compacted.compacted_bytes == needed);
    fx_rhi_begin(device);
    fx_rhi_cmd_compact_ray_mesh(device, b.mesh); /* already */
    build(device, &b, FX_RHI_RAY_REFIT);
    FX_CHECK(submitted(device));
    now = info_of(device, b.mesh);
    FX_CHECK(now.address == compacted.address && now.bytes == needed);
    fx_rhi_begin(device);
    build(device, &b, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    now = info_of(device, b.mesh);
    FX_CHECK(now.bytes == made.bytes && !now.compacted_bytes);
    FX_CHECK(compacted_size(device, b.mesh) == needed);
    destroy(device, &b);
}

/* What a mesh built of these buffers would take compacted. */
static uint64_t size_built_of(fx_rhi_device *device, const fx_rhi_ray_mesh_desc *desc, const float *vertices, size_t vertex_bytes, uint32_t vertex_offset,
                              const uint16_t *indices, size_t index_bytes, uint32_t index_offset) {
    built b = {.vertices = buffer_of(device, FX_RHI_VERTEX_BUFFER, FX_RHI_BUFFER_RAYS, vertex_bytes, vertices),
               .indices = buffer_of(device, FX_RHI_INDEX_BUFFER, FX_RHI_BUFFER_RAYS, index_bytes, indices)};
    FX_REQUIRE(said(device, fx_rhi_create_ray_mesh(device, desc, &b.mesh), "create_ray_mesh") == FX_RHI_OK);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_mesh(device, b.mesh, b.vertices, vertex_offset, b.indices, index_offset, FX_RHI_RAY_BUILD);
    FX_CHECK(submitted(device));
    uint64_t bytes = compacted_size(device, b.mesh);
    destroy(device, &b);
    return bytes;
}

/* A build reads what its ranges, stride and offsets say and nothing beside:
 * a triangle with a corner that is no number is none, so where compaction
 * gains, a mesh that read one takes another size than the same sheet laid out
 * plainly. The sheet's halves are scattered here, each with its own copy of
 * the vertices, and all that no range reads is no number. */
static void a_build_reads_what_its_ranges_say(fx_rhi_device *device) {
    enum { HALF = GRID_INDICES / 2, SKIPPED = 5, STRIDE = 5, ALL = SKIPPED + 2 * GRID_VERTICES };
    static uint16_t plain[GRID_INDICES], scattered[SKIPPED + GRID_INDICES];
    static float nowhere[GRID_VERTICES * 3], among[ALL * STRIDE];
    shape waves = sheet(0.4f);
    for (uint32_t i = 0; i < COUNT(nowhere); i++) nowhere[i] = NAN;
    for (uint32_t i = 0; i < COUNT(among); i++) among[i] = NAN;
    for (uint32_t i = 0; i < GRID_INDICES; i++) {
        uint32_t vertex = waves.indices[i], half = i / HALF, copy = 1 - half;
        plain[i] = (uint16_t)vertex;
        scattered[SKIPPED + copy * HALF + i % HALF] = (uint16_t)vertex;
        memcpy(&among[(SKIPPED + copy * GRID_VERTICES + vertex) * STRIDE], &waves.positions[vertex * 3], 3 * sizeof(float));
    }
    const fx_rhi_ray_range halves[] = {{.index_count = HALF}, {.first_index = HALF, .index_count = HALF}};
    const fx_rhi_ray_range apart[] = {{.first_index = HALF, .index_count = HALF, .first_vertex = GRID_VERTICES}, {.index_count = HALF}};
    fx_rhi_ray_mesh_desc desc = {.ranges = halves, .range_count = COUNT(halves), .vertex_count = GRID_VERTICES, .flags = FX_RHI_RAY_COMPACTABLE};
    uint64_t together = size_built_of(device, &desc, waves.positions, sizeof nowhere, 0, plain, sizeof plain, 0);
    uint64_t none = size_built_of(device, &desc, nowhere, sizeof nowhere, 0, plain, sizeof plain, 0);
    desc.ranges = apart, desc.vertex_count = 2 * GRID_VERTICES, desc.vertex_stride = STRIDE * sizeof(float);
    uint64_t read = size_built_of(device, &desc, among, sizeof among, SKIPPED * STRIDE * sizeof(float), scattered, sizeof scattered, SKIPPED * sizeof(uint16_t));
    printf("    in two ranges %llu bytes compacted, scattered %llu, of no triangles %llu\n", (unsigned long long)together, (unsigned long long)read,
           (unsigned long long)none);
    FX_CHECK(read == together);
}

/* More builds in a list than the scratch memory holds at once, each right:
 * and refitted, compacted and refitted again over a few lists. */
static void many_meshes_are_built_at_once(fx_rhi_device *device) {
    enum { MESHES = 96 };
    static built all[MESHES];
    static fx_rhi_ray_instance instances[MESHES];
    shape waves = sheet(0.4f);
    for (uint32_t i = 0; i < MESHES; i++) all[i] = mesh_of(device, &waves, FX_RHI_RAY_REFITTABLE | FX_RHI_RAY_COMPACTABLE);
    fx_rhi_begin(device);
    for (uint32_t i = 0; i < MESHES; i++) build(device, &all[i], FX_RHI_RAY_BUILD);
    for (uint32_t i = 0; i < MESHES; i++) build(device, &all[i], FX_RHI_RAY_REFIT);
    FX_CHECK(submitted(device));
    uint64_t bytes = 0, compacted = 0;
    for (uint32_t i = 0; i < MESHES; i++) {
        bytes += info_of(device, all[i].mesh).bytes;
        FX_CHECK(compacted_size(device, all[i].mesh) == compacted_size(device, all[0].mesh));
    }
    fx_rhi_begin(device);
    for (uint32_t i = 0; i < MESHES; i++) fx_rhi_cmd_compact_ray_mesh(device, all[i].mesh);
    for (uint32_t i = 0; i < MESHES; i++) build(device, &all[i], FX_RHI_RAY_REFIT);
    FX_CHECK(submitted(device));
    for (uint32_t i = 0; i < MESHES; i++) {
        compacted += info_of(device, all[i].mesh).bytes;
        instances[i] = standing(device, all[i].mesh);
        instances[i].number = i, instances[i].transform[0][3] = (float)(i * 2);
    }
    FX_CHECK(compacted && compacted <= bytes);
    fx_rhi_ray_scene scene = scene_of(device, instances, MESHES);
    fx_rhi_ray_info info;
    FX_CHECK(fx_rhi_ray_scene_info_of(device, scene, &info) == FX_RHI_OK && info.address && info.bytes);
    printf("    %d of them: %llu bytes, compacted %llu; a scene of them %llu\n", MESHES, (unsigned long long)bytes, (unsigned long long)compacted,
           (unsigned long long)info.bytes);
    if (has(device, FX_RHI_FEATURE_RAY_QUERIES)) {
        ray rays[MESHES];
        hit hits[MESHES];
        for (uint32_t i = 0; i < MESHES; i++) rays[i] = ahead(0.3f + (float)(i * 2), 0.6f);
        trace(device, scene, EVERY_RAY, rays, MESHES, hits);
        uint32_t right = 0;
        for (uint32_t i = 0; i < MESHES; i++) right += !missed(hits[i]) && hits[i].number == i && near_to(hits[i].distance, hits[0].distance);
        FX_CHECK(right == MESHES);
    }
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    fx_rhi_destroy_ray_scene(device, scene);
    for (uint32_t i = 0; i < MESHES; i++) destroy(device, &all[i]);
}

/* A mesh whose build needs more scratch memory than is kept. */
static void a_large_mesh_is_built(fx_rhi_device *device) {
    enum { SQUARES = 1100, ACROSS = SQUARES + 1, CORNERS = ACROSS * ACROSS, INDICES = SQUARES * SQUARES * 6 };
    float *positions = malloc(CORNERS * 3 * sizeof *positions);
    uint32_t *indices = malloc(INDICES * sizeof *indices);
    FX_REQUIRE(positions && indices);
    for (uint32_t i = 0; i < CORNERS; i++) positions[i * 3] = (float)(i % ACROSS), positions[i * 3 + 1] = (float)(i / ACROSS), positions[i * 3 + 2] = 2;
    for (uint32_t cell = 0; cell < SQUARES * SQUARES; cell++) {
        uint32_t a = cell / SQUARES * ACROSS + cell % SQUARES;
        const uint32_t two[] = {a, a + ACROSS, a + 1, a + 1, a + ACROSS, a + ACROSS + 1};
        memcpy(indices + cell * COUNT(two), two, sizeof two);
    }
    built b = mesh_of(device, &(shape){.positions = positions, .indices = indices, .vertex_count = CORNERS, .index_count = INDICES}, FX_RHI_RAY_FAST_BUILD);
    free(positions);
    free(indices);
    fx_rhi_ray_scene scene = scene_alone(device, &b);
    if (has(device, FX_RHI_FEATURE_RAY_QUERIES)) {
        hit h = trace_one(device, scene, EVERY_RAY, ahead(SQUARES - 0.75f, SQUARES - 0.75f));
        FX_CHECK(near_to(h.distance, 2) && h.triangle == (SQUARES * SQUARES - 1) * 2);
    }
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    fx_rhi_destroy_ray_scene(device, scene);
    destroy(device, &b);
}

/* ---- Devices ------------------------------------------------------------ */

static void none_of_it(fx_rhi_device *device) {
    fx_rhi_ray_mesh mesh;
    fx_rhi_ray_mesh_desc desc = {.ranges = &corner_cut_out, .range_count = 1, .vertex_count = 3};
    FX_CHECK(fx_rhi_create_ray_mesh(device, &desc, &mesh) == FX_RHI_UNSUPPORTED);
    fx_rhi_ray_scene scene;
    FX_CHECK(fx_rhi_create_ray_scene(device, &(fx_rhi_ray_scene_desc){.capacity = 1}, &scene) == FX_RHI_UNSUPPORTED);
    fx_rhi_buffer buffer;
    fx_rhi_buffer_desc bd = {.kind = FX_RHI_VERTEX_BUFFER, .usage = FX_RHI_BUFFER_RAYS, .size = 36};
    FX_CHECK(fx_rhi_create_buffer(device, &bd, &buffer) == FX_RHI_UNSUPPORTED);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, buffer, 0, 0);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED);
}

/* What is built is not traced where no shader can. */
static void no_shader_traces(fx_rhi_device *device) {
    fx_rhi_ray_scene scene = scene_for(device, 1);
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, (fx_rhi_buffer){0}, 0, 0);
    fx_rhi_cmd_set_ray_scene(device, scene);
    FX_CHECK(fx_rhi_submit(device) == FX_RHI_UNSUPPORTED && strstr(fx_rhi_device_diagnostics(device), "FX_RHI_FEATURE_RAY_QUERIES"));
    fx_rhi_begin(device);
    fx_rhi_cmd_build_ray_scene(device, scene, (fx_rhi_buffer){0}, 0, 0);
    FX_CHECK(submitted(device));
    FX_CHECK(fx_rhi_flush(device) == FX_RHI_OK);
    fx_rhi_destroy_ray_scene(device, scene);
}

static void builds_alone(fx_rhi_device *device) {
    a_mesh_moves_only_when_compacted(device);
    a_build_reads_what_its_ranges_say(device);
    a_shader_writes_the_instances(device);
    many_meshes_are_built_at_once(device);
    a_large_mesh_is_built(device);
}

static void traces(fx_rhi_device *device) {
    fx_rhi_shader shader;
    fx_rhi_shader_desc sd = {.dxil = {.compute = BYTES(ray_query_dxil)}};
    FX_REQUIRE(said(device, fx_rhi_create_shader(device, &sd, &shader), "create_shader") == FX_RHI_OK);
    FX_REQUIRE(said(device, fx_rhi_create_compute_pipeline(device, &(fx_rhi_compute_pipeline_desc){.shader = shader}, &tracer), "create_compute_pipeline") == FX_RHI_OK);
    a_ray_meets_a_triangle(device);
    a_mask_picks_instances(device);
    a_mirrored_instance_keeps_its_front(device);
    a_cut_out_triangle_asks(device);
    an_empty_scene_is_missed(device);
    random_rays_meet_what_every_triangle_says(device);
    a_refit_is_a_rebuild(device);
    compaction_changes_no_hit(device);
    one_list_builds_and_traces(device);
    a_fragment_shader_traces(device);
    the_compute_queue_traces(device);
    builds_alone(device);
    fx_rhi_destroy_pipeline(device, tracer);
    fx_rhi_destroy_shader(device, shader);
}

static bool must_trace; /* asked for the software device alone, which can */

static void on(fx_rhi_backend backend, bool software, fx_rhi_adapter adapter) {
    fx_rhi_device_desc desc = {.backend = backend, .debug = true, .software = software, .adapter = adapter};
    fx_rhi_device *device;
    if (fx_rhi_device_open(&desc, &device) != FX_RHI_OK) {
        printf("rays: no %d device here, passed over\n", (int)backend);
#if defined(_WIN32)
        FX_CHECK(!must_trace); /* every Windows has it */
#endif
        return;
    }
    bool builds = has(device, FX_RHI_FEATURE_RAY_STRUCTURES), queries = has(device, FX_RHI_FEATURE_RAY_QUERIES);
    printf("rays: %s on %s: %s\n", fx_rhi_device_info(device).name, fx_rhi_device_info(device).renderer,
           queries ? "built and traced" : builds ? "built, not traced" : "none");
    FX_CHECK((builds || !queries) && (queries || !must_trace));
    FX_CHECK(backend == FX_RHI_D3D12 || (backend == FX_RHI_VULKAN && !queries) || !builds);
#if defined(_WIN32)
    ID3D12InfoQueue *messages = messages_of(device);
#endif
    if (!builds) none_of_it(device);
    else if (queries) traces(device);
    else no_shader_traces(device), builds_alone(device);
#if defined(_WIN32)
    if (messages) FX_CHECK(errors_among(messages) == 0);
#endif
    fx_rhi_device_close(device);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0); /* in order with the failures on stderr */
    must_trace = argc > 1 && strcmp(argv[1], "software") == 0;
    on(FX_RHI_D3D12, true, FX_RHI_ADAPTER_HIGH_PERFORMANCE);
    if (must_trace) return fx_test_result("fluxion_rhi rays on the software device");
    static const fx_rhi_backend backends[] = {FX_RHI_D3D11, FX_RHI_D3D12, FX_RHI_VULKAN};
    for (size_t i = 0; i < COUNT(backends); i++) {
        on(backends[i], false, FX_RHI_ADAPTER_HIGH_PERFORMANCE);
        on(backends[i], false, FX_RHI_ADAPTER_LOW_POWER);
    }
    return fx_test_result("fluxion_rhi rays");
}
