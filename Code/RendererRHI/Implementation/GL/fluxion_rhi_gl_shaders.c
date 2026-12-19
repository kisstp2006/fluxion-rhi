/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Programs, the binaries of them kept between runs, and pipelines. */
#include "fluxion_rhi_gl.h"

enum {
    TOKEN_PROGRAM_BINARY_RETRIEVABLE_HINT = 0x8257,
    INFO_LOG = 4096,
    MOST_RELATIVE_OFFSET = 2047, /* the furthest into a vertex every 4.3 driver binds by slot */
};

#define BINARY_MAGIC "FXGLBIN1"
#define BINARY_HEADER (sizeof BINARY_MAGIC - 1 + 4)

static void log_info(fx_rhi_log *log, const char *what, const char *text, GLsizei length) {
    fx_rhi_log_print(log, "%s:\n", what);
    fx_rhi_log_write(log, text, length > 0 ? (size_t)length : 0);
}

static GLuint compile_stage(gl_device *gl, GLenum kind, const char *source, fx_rhi_log *log) {
    GLuint name = gl->api.createShader(kind);
    gl->api.shaderSource(name, 1, &source, NULL);
    gl->api.compileShader(name);
    GLint compiled = 0;
    gl->api.getShaderiv(name, FX_GL_COMPILE_STATUS, &compiled);
    if (compiled) return name;
    char text[INFO_LOG];
    GLsizei length = 0;
    gl->api.getShaderInfoLog(name, INFO_LOG, &length, text);
    log_info(log, kind == FX_GL_VERTEX_SHADER ? "the vertex shader did not compile" : "the fragment shader did not compile", text, length);
    gl->api.deleteShader(name);
    return 0;
}

/* The key of a program linked from these sources by this driver: its maker,
 * name and version are in it, so another card's binary is never asked for. */
static void binary_key(gl_device *gl, const char *vertex, const char *fragment, uint8_t key[32]) {
#if FX_RHI_GL_ES
    static const char head[] = "fluxion-rhi glsl binary " BINARY_MAGIC " es";
#else
    static const char head[] = "fluxion-rhi glsl binary " BINARY_MAGIC " gl";
#endif
    fx_rhi_sha256 h;
    fx_rhi_sha256_init(&h);
    fx_rhi_sha256_update(&h, head, sizeof head); /* with its terminator */
    static const GLenum names[] = {FX_GL_VENDOR, FX_GL_RENDERER, FX_GL_VERSION};
    for (int i = 0; i < 3; i++) {
        const char *s = gl->api.getString(names[i]);
        if (s) fx_rhi_sha256_update(&h, s, strlen(s));
        fx_rhi_sha256_update(&h, "", 1);
    }
    fx_rhi_sha256_update(&h, vertex, strlen(vertex));
    fx_rhi_sha256_update(&h, "", 1);
    fx_rhi_sha256_update(&h, fragment, strlen(fragment));
    fx_rhi_sha256_final(&h, key);
}

/* Errors a refused binary left in the queue are no later call's. */
static void drain(gl_device *gl) {
    for (int i = 0; i < 8 && gl->api.getError() != FX_GL_NO_ERROR; i++) {}
}

/* The program from the binary kept under key, linked; 0 where none is kept
 * or the driver turns it down - its own update, another card's binary. */
static GLuint load_binary(gl_device *gl, const uint8_t key[32]) {
    const void *kept;
    size_t size;
    if (!gl->api.programBinary || !gl->shader_cache.load(gl->shader_cache.context, key, &kept, &size)) return 0;
    const uint8_t *bytes = kept;
    GLuint program = 0;
    if (size > BINARY_HEADER && !memcmp(bytes, BINARY_MAGIC, BINARY_HEADER - 4)) {
        const uint8_t *f = bytes + BINARY_HEADER - 4;
        GLenum format = (GLenum)f[0] | (GLenum)f[1] << 8 | (GLenum)f[2] << 16 | (GLenum)f[3] << 24;
        program = gl->api.createProgram();
        gl->api.programBinary(program, format, bytes + BINARY_HEADER, (GLsizei)(size - BINARY_HEADER));
        GLint linked = 0;
        gl->api.getProgramiv(program, FX_GL_LINK_STATUS, &linked);
        if (!linked) {
            gl->api.deleteProgram(program);
            drain(gl);
            program = 0;
        }
    }
    if (gl->shader_cache.release) gl->shader_cache.release(gl->shader_cache.context, kept);
    return program;
}

static void store_binary(gl_device *gl, const uint8_t key[32], GLuint program) {
    if (!gl->api.getProgramBinary || !gl->shader_cache.store) return;
    GLint length = 0;
    gl->api.getProgramiv(program, FX_GL_PROGRAM_BINARY_LENGTH, &length);
    if (length <= 0) return;
    uint8_t *bytes = malloc(BINARY_HEADER + (size_t)length);
    if (!bytes) return;
    GLsizei written = 0;
    GLenum format = 0;
    gl->api.getProgramBinary(program, length, &written, &format, bytes + BINARY_HEADER);
    if (written > 0 && written <= length) {
        memcpy(bytes, BINARY_MAGIC, BINARY_HEADER - 4);
        for (int i = 0; i < 4; i++) bytes[BINARY_HEADER - 4 + i] = (uint8_t)(format >> 8 * i);
        gl->shader_cache.store(gl->shader_cache.context, key, bytes, BINARY_HEADER + (size_t)written);
    } else {
        drain(gl);
    }
    free(bytes);
}

fx_rhi_result GLFN(create_shader)(void *impl, const fx_rhi_shader_desc *desc, fx_rhi_log *log, void **native) {
    gl_device *gl = impl;
    const fx_rhi_shader_source *src = FX_RHI_GL_ES ? &desc->glsl_es : &desc->glsl;
    if (!src->vertex || !src->fragment) {
        fx_rhi_log_print(log, "fluxion-rhi: the %s backend needs its GLSL source, and none was given", FX_RHI_GL_ES ? "OpenGL ES" : "OpenGL");
        return FX_RHI_SHADER_FAILED;
    }
    gl_shader *s = malloc(sizeof *s);
    if (!s) return FX_RHI_OUT_OF_MEMORY;
    /* What this driver linked from these sources before, put back as it was:
     * no compiling, which on a phone is most of a start. */
    uint8_t key[32];
    bool cached = gl->has_cache && gl->shader_cache.load;
    if (cached) {
        binary_key(gl, src->vertex, src->fragment, key);
        if ((s->program = load_binary(gl, key))) {
            *native = s;
            return FX_RHI_OK;
        }
    }
    GLuint vertex = compile_stage(gl, FX_GL_VERTEX_SHADER, src->vertex, log);
    GLuint fragment = vertex ? compile_stage(gl, FX_GL_FRAGMENT_SHADER, src->fragment, log) : 0;
    if (!fragment) {
        if (vertex) gl->api.deleteShader(vertex);
        free(s);
        return FX_RHI_SHADER_FAILED;
    }
    GLuint program = gl->api.createProgram();
    gl->api.attachShader(program, vertex);
    gl->api.attachShader(program, fragment);
    if (cached && gl->extra.programParameteri) gl->extra.programParameteri(program, TOKEN_PROGRAM_BINARY_RETRIEVABLE_HINT, 1);
    gl->api.linkProgram(program);
    gl->api.deleteShader(vertex);
    gl->api.deleteShader(fragment);
    GLint linked = 0;
    gl->api.getProgramiv(program, FX_GL_LINK_STATUS, &linked);
    if (!linked) {
        char text[INFO_LOG];
        GLsizei length = 0;
        gl->api.getProgramInfoLog(program, INFO_LOG, &length, text);
        log_info(log, "the program did not link", text, length);
        gl->api.deleteProgram(program);
        free(s);
        return FX_RHI_SHADER_FAILED;
    }
    if (cached) store_binary(gl, key, program);
    s->program = program;
    *native = s;
    return FX_RHI_OK;
}

void GLFN(destroy_shader)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_shader *s = native;
    gl->api.deleteProgram(s->program);
    free(s);
}

/* Buffers bound by slot where the driver can, every slot says how far apart
 * its vertices are (nought reads one vertex for all), and no attribute starts
 * further into a vertex than a slot's format can say. */
bool GLFN(by_slot)(const gl_device *gl, const fx_rhi_vertex_attribute *attributes, uint32_t attribute_count,
                   const fx_rhi_vertex_buffer_layout *buffers, uint32_t buffer_count) {
    if (!gl->slot_bindings) return false;
    for (uint32_t i = 0; i < buffer_count; i++)
        if (!buffers[i].stride) return false;
    for (uint32_t i = 0; i < attribute_count; i++)
        if (attributes[i].offset > MOST_RELATIVE_OFFSET) return false;
    return true;
}

fx_rhi_result GLFN(create_pipeline)(void *impl, const fx_rhi_pipeline_desc *desc, void *shader, fx_rhi_log *log, void **native) {
    gl_device *gl = impl;
    GLuint program = ((gl_shader *)shader)->program;
    if (desc->buffer_count > GL_MAX_VERTEX_SLOTS) {
        fx_rhi_log_print(log, "fluxion-rhi: the OpenGL backend binds at most %d vertex buffers", GL_MAX_VERTEX_SLOTS);
        return FX_RHI_PIPELINE_FAILED;
    }
    gl_pipeline *p = calloc(1, sizeof *p);
    if (!p) return FX_RHI_OUT_OF_MEMORY;
    if (desc->attribute_count && !(p->attributes = malloc(desc->attribute_count * sizeof *p->attributes))) {
        free(p);
        return FX_RHI_OUT_OF_MEMORY;
    }
    if (desc->attribute_count) memcpy(p->attributes, desc->attributes, desc->attribute_count * sizeof *p->attributes);
    if (desc->buffer_count) memcpy(p->buffers, desc->buffers, desc->buffer_count * sizeof *p->buffers);
    p->attribute_count = desc->attribute_count;
    p->buffer_count = desc->buffer_count;

    /* The bindings GLSL 330 cannot state in the source, stated once. A name
     * the program has not got is one its compiler dropped, and what is bound
     * to its slot is read by nothing, as on every other backend. */
    gl->api.useProgram(program);
    gl->said.known |= FX_RHI_SAID_PROGRAM, gl->said.program = program;
    for (uint32_t slot = 0; slot < desc->uniform_block_count; slot++) {
        GLuint index = gl->api.getUniformBlockIndex(program, desc->uniform_blocks[slot]);
        if (index != 0xFFFFFFFFu) gl->api.uniformBlockBinding(program, index, slot);
    }
    for (uint32_t slot = 0; slot < desc->texture_count; slot++) {
        GLint location = gl->api.getUniformLocation(program, desc->textures[slot]);
        if (location >= 0) gl->api.uniform1i(location, (GLint)slot);
    }
    gl->api.genVertexArrays(1, &p->vao);

    /* The sample count of a draw is what it draws into's, checked by the core. */
    p->program = program;
    p->by_slot = GLFN(by_slot)(gl, p->attributes, p->attribute_count, p->buffers, p->buffer_count);
    p->topology = fx_rhi_gl_topology(desc->topology);
    p->blend = desc->blend;
    p->depth = desc->depth;
    p->cull = desc->cull;
    p->front_face = desc->front_face;
    p->color_write = desc->color_formats[0] != FX_RHI_FORMAT_NONE; /* none: a depth-only pipeline */
    *native = p;
    return FX_RHI_OK;
}

void GLFN(destroy_pipeline)(void *impl, void *native) {
    gl_device *gl = impl;
    gl_pipeline *p = native;
    /* Its vertex arrays in other windows' contexts, each in its own. */
    for (uint32_t i = 0; i < gl->other_count; i++) {
        gl_surface *s = gl->others[i];
        for (uint32_t v = 0; v < s->vao_count; v++) {
            if (s->vaos[v].pipeline != p) continue;
            GLFN(use_context)(gl, s);
            gl->api.deleteVertexArrays(1, &s->vaos[v].name);
            s->vaos[v] = s->vaos[--s->vao_count];
            break;
        }
    }
    GLFN(use_context)(gl, NULL);
    gl->api.deleteVertexArrays(1, &p->vao);
    if (gl->pipeline == p) gl->pipeline = NULL;
    if (gl->vao_of == p) gl->vao_of = NULL;
    free(p->attributes);
    free(p);
}
