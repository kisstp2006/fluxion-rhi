/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What the OpenGL and the WebGL backends share: the GL tokens of each format
 * and state, the byte shuffling of an upload and a readback, and which images
 * of a texture a pass drew (stored bottom row first) rather than a write
 * (stored as given). The two APIs give every token the same number, so these
 * are numbers here, needing neither binding. */
#ifndef FLUXION_RHI_GLCOMMON_H
#define FLUXION_RHI_GLCOMMON_H

#include "../fluxion_rhi_internal.h"

/* A format as GL takes it: the sized internal format (a compressed one's own
 * token), and the format and type its texels travel as (0 when compressed).
 * swap_rb: stored as RGBA, red and blue swapped on the way in - GLES and
 * WebGL have no BGRA upload. */
typedef struct fx_rhi_gl_format {
    uint32_t internal, format, kind;
    bool swap_rb;
} fx_rhi_gl_format;

const fx_rhi_gl_format *fx_rhi_gl_format_of(fx_rhi_format format);

uint32_t fx_rhi_gl_texture_target(fx_rhi_dimension dimension);
uint32_t fx_rhi_gl_cube_face(uint32_t face);
uint32_t fx_rhi_gl_attachment_point(fx_rhi_format format);
uint32_t fx_rhi_gl_topology(fx_rhi_topology topology);
uint32_t fx_rhi_gl_blend_factor(fx_rhi_blend_factor factor);
uint32_t fx_rhi_gl_blend_op(fx_rhi_blend_op op);
uint32_t fx_rhi_gl_compare(fx_rhi_compare compare);
uint32_t fx_rhi_gl_wrap(fx_rhi_wrap wrap);
uint32_t fx_rhi_gl_mag_filter(fx_rhi_filter filter);
uint32_t fx_rhi_gl_min_filter(fx_rhi_filter filter, fx_rhi_mip_filter mip);
const float *fx_rhi_gl_border_color(fx_rhi_border_color color);

/* images of rows rows each, row_bytes of every row, into out tightly; red
 * and blue swapped in each four-byte texel when swap_rb. */
void fx_rhi_gl_gather(uint8_t *out, const uint8_t *bytes, size_t row_bytes, size_t rows, size_t images, size_t row_pitch,
                      size_t image_pitch, bool swap_rb);
/* The rows of an image of height rows, each row bytes, turned over. */
void fx_rhi_gl_flip_rows(uint8_t *pixels, size_t height, size_t row);
/* A float channel as a byte: clamped to 0..1, rounded. */
uint8_t fx_rhi_gl_unorm(float value);
/* A one-channel readback is a grey: red copied into green and blue. */
void fx_rhi_gl_grey_from_red(uint8_t *pixels, size_t texels);

/* Which images of a texture a pass drew: a bit for every slice of every
 * level, the levels one after another. */
typedef struct fx_rhi_gl_images {
    fx_rhi_dimension dimension;
    uint32_t depth_or_layers, mip_levels, count;
    uint8_t *drawn;
} fx_rhi_gl_images;

bool fx_rhi_gl_images_init(fx_rhi_gl_images *images, fx_rhi_dimension dimension, uint32_t depth_or_layers, uint32_t mip_levels);
void fx_rhi_gl_images_free(fx_rhi_gl_images *images);
void fx_rhi_gl_mark_drawn(fx_rhi_gl_images *images, uint32_t mip, uint32_t layer);
/* What cannot be told is taken as drawn: a readback is far oftener of what was drawn. */
bool fx_rhi_gl_is_drawn(const fx_rhi_gl_images *images, uint32_t mip, uint32_t layer);
/* A write puts whole images back to the order given: a box in a drawn image makes all of it written. */
void fx_rhi_gl_mark_written(fx_rhi_gl_images *images, const fx_rhi_texture_region *region);
/* generate_mips filters each level from the first of its layer, and comes out that way up. */
void fx_rhi_gl_inherit_drawn(fx_rhi_gl_images *images);

/* What the context was last told, so a call saying it again is not made;
 * known has a bit per FX_RHI_SAID_* field that holds it. */
typedef struct fx_rhi_gl_unit { uint32_t target, texture, sampler; bool known; } fx_rhi_gl_unit;
typedef struct fx_rhi_gl_said {
    uint32_t known;
    uint32_t program, vao;
    bool color_write, blend_on, depth_on, depth_write, offset_on, cull_on;
    uint32_t blend_func[4], blend_equation[2], depth_func, cull_face, front_face;
    float offset[2];
    uint32_t active_unit;
    fx_rhi_gl_unit units[FX_RHI_MAX_TEXTURE_SLOTS];
} fx_rhi_gl_said;

enum {
    FX_RHI_SAID_PROGRAM = 1 << 0, FX_RHI_SAID_COLOR_WRITE = 1 << 1, FX_RHI_SAID_BLEND_ON = 1 << 2, FX_RHI_SAID_BLEND_FUNC = 1 << 3,
    FX_RHI_SAID_BLEND_EQUATION = 1 << 4, FX_RHI_SAID_DEPTH_ON = 1 << 5, FX_RHI_SAID_DEPTH_FUNC = 1 << 6, FX_RHI_SAID_DEPTH_WRITE = 1 << 7,
    FX_RHI_SAID_OFFSET_ON = 1 << 8, FX_RHI_SAID_OFFSET = 1 << 9, FX_RHI_SAID_CULL_ON = 1 << 10, FX_RHI_SAID_CULL_FACE = 1 << 11,
    FX_RHI_SAID_FRONT_FACE = 1 << 12, FX_RHI_SAID_ACTIVE_UNIT = 1 << 13, FX_RHI_SAID_VAO = 1 << 14,
};

/* Whether a value is other than what the context was last told, keeping it as
 * what the context has from now on: true means say it. */
#define FX_RHI_DIFFERS(said, bit, field, value)     (!((said)->known & (bit)) || (said)->field != (value) ? ((said)->known |= (bit), (said)->field = (value), true) : false)

static inline bool fx_rhi_gl_differs_bytes(fx_rhi_gl_said *said, uint32_t bit, void *held, const void *value, size_t size) {
    if (said->known & bit && !memcmp(held, value, size)) return false;
    said->known |= bit;
    memcpy(held, value, size);
    return true;
}

/* What a unit lacks to hold a texture and a sampler: FX_RHI_UNIT_* bits, the
 * calls to make, and the unit taken to hold them from now on. */
enum { FX_RHI_UNIT_ACTIVE = 1, FX_RHI_UNIT_TEXTURE = 2, FX_RHI_UNIT_SAMPLER = 4 };
static inline uint32_t fx_rhi_gl_unit_wants(fx_rhi_gl_said *said, uint32_t slot, uint32_t target, uint32_t texture, uint32_t sampler) {
    fx_rhi_gl_unit *had = slot < FX_RHI_MAX_TEXTURE_SLOTS ? &said->units[slot] : NULL;
    bool known = had && had->known;
    if (known && had->target == target && had->texture == texture && had->sampler == sampler) return 0;
    uint32_t wants = FX_RHI_DIFFERS(said, FX_RHI_SAID_ACTIVE_UNIT, active_unit, slot) ? FX_RHI_UNIT_ACTIVE : 0;
    if (!known || had->target != target || had->texture != texture) wants |= FX_RHI_UNIT_TEXTURE;
    if (!known || had->sampler != sampler) wants |= FX_RHI_UNIT_SAMPLER;
    if (had) *had = (fx_rhi_gl_unit){target, texture, sampler, true};
    return wants;
}

/* A texture bound outside bind_texture lands on the active unit, which no
 * longer has what it was said to: every unit, if which is active is not known. */
static inline void fx_rhi_gl_forget_active_unit(fx_rhi_gl_said *said) {
    if (!(said->known & FX_RHI_SAID_ACTIVE_UNIT)) {
        for (int i = 0; i < FX_RHI_MAX_TEXTURE_SLOTS; i++) said->units[i].known = false;
    } else if (said->active_unit < FX_RHI_MAX_TEXTURE_SLOTS) {
        said->units[said->active_unit].known = false;
    }
}

#endif
