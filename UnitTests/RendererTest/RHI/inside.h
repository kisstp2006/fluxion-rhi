/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What the tests that look at a backend from the inside share: a patience
 * short enough for a test, an ear for what the program is told, and the kinds
 * of waits there are for a card. */
#ifndef FLUXION_RHI_TESTS_INSIDE_H
#define FLUXION_RHI_TESTS_INSIDE_H

#include <stdio.h>
#include <string.h>

#include "fluxion_rhi.h"

#if FX_PLATFORM_WINDOWS
# define WIN32_LEAN_AND_MEAN
# include <windows.h>
#endif

enum { STEP_MS = 5, TELL_MS = 50, GIVE_UP_MS = 200 };

/* How often the program was told something, and what last; then: what else is done at it. */
typedef struct told { volatile int count; void (*then)(const char *sentence); char last[1024]; } told;

static inline void tell(void *context, const char *sentence) {
    told *t = context;
    t->count++;
    snprintf(t->last, sizeof t->last, "%s", sentence);
    if (t->then) t->then(sentence);
}

/* A shader cache's load that finds nothing. */
static inline bool never_kept(void *context, const uint8_t key[32], const void **bytes, size_t *size) {
    (void)context, (void)key, (void)bytes, (void)size;
    return false;
}

/* What waits for the card. */
enum { FOR_THE_FENCE, FOR_THE_COMPUTE_FENCE, FOR_A_BUFFER, FOR_A_SLOT, FOR_THE_SCREEN, TO_CLOSE, WAITS };
static const char *const waits[] = {"a fence", "a fence of the compute queue", "a buffer read back", "a place to record", "the screen", "closing"};

/* Frame after frame into a window of the test's own; where there are none, a fence. */
static inline fx_rhi_result show_frames(fx_rhi_device *device) {
#if FX_PLATFORM_WINDOWS
    enum { SIDE = 64, FRAMES = 8 };
    HWND window = CreateWindowExA(0, "STATIC", "fluxion-rhi", WS_POPUP, 0, 0, SIDE, SIDE, NULL, NULL, NULL, NULL);
    fx_rhi_surface surface;
    fx_rhi_result r = fx_rhi_create_surface(device, &(fx_rhi_surface_desc){.native_window = (uintptr_t)window, .width = SIDE, .height = SIDE}, &surface);
    fx_rhi_pass_desc pass = {.color_count = 1};
    pass.colors[0] = fx_rhi_color_to_surface(surface);
    for (int i = 0; i < FRAMES && !r; i++) {
        fx_rhi_begin(device);
        fx_rhi_cmd_begin_pass(device, &pass);
        fx_rhi_cmd_end_pass(device);
        if (!(r = fx_rhi_submit(device))) r = fx_rhi_present(device, surface);
    }
    fx_rhi_destroy_surface(device, surface);
    DestroyWindow(window);
    return r;
#else
    fx_rhi_fence done;
    fx_rhi_begin(device);
    fx_rhi_result r = fx_rhi_submit_to(device, FX_RHI_QUEUE_GRAPHICS, (fx_rhi_fence){0}, &done);
    return r ? r : fx_rhi_wait_fence(device, done);
#endif
}

#endif
