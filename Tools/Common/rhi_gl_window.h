/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* An OpenGL context on a hidden window, for the GPU tests and the benchmark
 * (Windows only): the hooks the GL backend opens with, or with es an OpenGL
 * ES 3.0 one (WGL_EXT_create_context_es2_profile) for the GLES backend.
 * rhi_gl_window_open returns false where there is no context to be had. */
#ifndef RHI_GL_WINDOW_H
#define RHI_GL_WINDOW_H

#include <stdbool.h>
#include <stdint.h>

#include "fluxion_rhi.h"

#if defined(_WIN32)
# define WIN32_LEAN_AND_MEAN
# include <windows.h>

typedef struct rhi_gl_window {
    HWND window;
    HDC dc;
    HGLRC context;
    HMODULE opengl32;
    uint32_t size;
    fx_rhi_gl_hooks hooks;
} rhi_gl_window;

/* wglGetProcAddress answers for what came after 1.1, and some drivers answer
 * 1, 2, 3 or -1 for "not mine": those come from opengl32.dll. */
static void *rhi_gl_window_proc(void *context, const char *name) {
    rhi_gl_window *w = context;
    PROC found = wglGetProcAddress(name);
    uintptr_t at = (uintptr_t)found;
    if (at <= 3 || at == UINTPTR_MAX) found = GetProcAddress(w->opengl32, name);
    return (void *)found;
}
static void rhi_gl_window_swap(void *context) { SwapBuffers(((rhi_gl_window *)context)->dc); }
static void rhi_gl_window_size(void *context, uint32_t size[2]) { size[0] = size[1] = ((rhi_gl_window *)context)->size; }
static void rhi_gl_window_current(void *context) {
    rhi_gl_window *w = context;
    wglMakeCurrent(w->dc, w->context);
}

typedef HGLRC(WINAPI *rhi_gl_make_context)(HDC dc, HGLRC share, const int *attributes);

static bool rhi_gl_window_open(rhi_gl_window *w, uint32_t size, bool es) {
    /* A system class, so there is none to register; never shown. */
    w->context = NULL;
    w->window = CreateWindowExW(0, L"STATIC", L"", WS_POPUP, 0, 0, (int)size, (int)size, NULL, NULL, NULL, NULL);
    if (!w->window) return false;
    w->dc = GetDC(w->window);
    PIXELFORMATDESCRIPTOR format = {0};
    format.nSize = sizeof format, format.nVersion = 1;
    format.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    format.cColorBits = 32, format.cAlphaBits = 8, format.cDepthBits = 24, format.cStencilBits = 8;
    int index = w->dc ? ChoosePixelFormat(w->dc, &format) : 0;
    bool made = index && SetPixelFormat(w->dc, index, &format) && (w->context = wglCreateContext(w->dc)) && wglMakeCurrent(w->dc, w->context);
    /* An ES context comes from wglCreateContextAttribsARB, which only a
     * current context can look up: the one above, put away after. Major 3,
     * minor 0, the ES profile. */
    if (made && es) {
        static const int attributes[] = {0x2091, 3, 0x2092, 0, 0x9126, 0x4, 0};
        rhi_gl_make_context make = (rhi_gl_make_context)(void *)wglGetProcAddress("wglCreateContextAttribsARB");
        HGLRC desktop = w->context;
        w->context = make ? make(w->dc, NULL, attributes) : NULL;
        wglMakeCurrent(NULL, NULL);
        wglDeleteContext(desktop);
        made = w->context && wglMakeCurrent(w->dc, w->context);
    }
    if (!made) {
        if (w->context) wglDeleteContext(w->context);
        if (w->dc) ReleaseDC(w->window, w->dc);
        DestroyWindow(w->window);
        return false;
    }
    w->opengl32 = GetModuleHandleA("opengl32.dll");
    w->size = size;
    w->hooks = (fx_rhi_gl_hooks){w, rhi_gl_window_proc, rhi_gl_window_swap, rhi_gl_window_size, rhi_gl_window_current};
    return true;
}

static void rhi_gl_window_close(rhi_gl_window *w) {
    wglMakeCurrent(NULL, NULL);
    wglDeleteContext(w->context);
    ReleaseDC(w->window, w->dc);
    DestroyWindow(w->window);
}

#else

typedef struct rhi_gl_window { fx_rhi_gl_hooks hooks; } rhi_gl_window;
static inline bool rhi_gl_window_open(rhi_gl_window *w, uint32_t size, bool es) { return (void)w, (void)size, (void)es, false; }
static inline void rhi_gl_window_close(rhi_gl_window *w) { (void)w; }

#endif
#endif
