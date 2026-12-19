/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What each of the two APIs needs before it does something: a version that
 * has it in its core, or one of some extensions. Data for both, compiled
 * once, so the one test checks the desktop's rules and ES's whichever API a
 * build talks to; ETC2 is ES 3.0's own and a desktop 4.3 thing, BC the other
 * way round. */
#ifndef FLUXION_RHI_GL_RULES_H
#define FLUXION_RHI_GL_RULES_H

#include "../fluxion_rhi_internal.h"
#include "fluxion_gl.h"

/* What a context is, for asking it a need. */
typedef struct fx_rhi_gl_context {
    fx_gl_api_kind kind;
    uint16_t major, minor;
    const char *const *extensions; /* as glGetStringi gives them */
    size_t extension_count;
} fx_rhi_gl_context;

/* GL_VERSION and the extension names as a context; false: no version in it. */
bool fx_rhi_gl_context_of(fx_rhi_gl_context *ctx, const char *version, const char *const *extensions, size_t count);
bool fx_rhi_gl_has_extension(const fx_rhi_gl_context *ctx, const char *name);

/* What the driver said of a format when tried. */
typedef struct fx_rhi_gl_probe {
    bool accepted;          /* it made a texture of it */
    bool renderable;        /* a framebuffer with one in was complete */
    uint8_t sample_counts;  /* what a renderbuffer of it really had */
    uint8_t dimensions;     /* the shapes it was made in, a bit per fx_rhi_dimension */
} fx_rhi_gl_probe;

/* Whether the API can make a texture of format at all: worth trying. */
bool fx_rhi_gl_format_possible(fx_rhi_format format, const fx_rhi_gl_context *ctx);
/* What caps says of a format: the API's needs, the probe, what follows. */
fx_rhi_format_support fx_rhi_gl_format_support(fx_rhi_format format, const fx_rhi_gl_context *ctx, const fx_rhi_gl_probe *probe);
/* The features the API brings; a border colour also needs the vector command. */
uint32_t fx_rhi_gl_features(const fx_rhi_gl_context *ctx, bool has_sampler_vector);
bool fx_rhi_gl_has_anisotropy(const fx_rhi_gl_context *ctx);

#endif
