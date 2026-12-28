/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* How long a backend waits for a card that gets nothing done, before it says
 * so and before it gives the device up. */
#ifndef FLUXION_RHI_PATIENCE_H
#define FLUXION_RHI_PATIENCE_H

#include "fluxion_rhi.h"

typedef struct fx_rhi__patience {
    uint32_t step_ms;    /* a wait looks up so often, to see whether the device is still there */
    uint32_t tell_ms;    /* with nothing done for so long it is told, once a wait */
    uint32_t give_up_ms; /* with nothing done for so long the device is given up; 0: never */
} fx_rhi__patience;

/* What a device starts with; a test shortens its own device's. A software
 * device is never given up: it is as slow as the computer is busy. */
fx_rhi__patience fx_rhi__patience_of(bool software);

/* A wait under way: what the card had done when it was looked at last, and
 * how long that has not changed. */
typedef struct fx_rhi__stall {
    uint64_t done;
    uint32_t still_ms;
    bool told;
} fx_rhi__stall;

typedef enum fx_rhi__verdict { FX_RHI__WAIT_ON, FX_RHI__TELL, FX_RHI__GIVE_UP } fx_rhi__verdict;

/* What to do after a step of a wait that brought nothing. done is any number
 * that changes as the card gets something done, and each change starts the
 * time anew: a card that is only slow is waited for as long as it takes. How
 * fine that is seen is the backend's: a part of a list begun or ended on
 * Direct3D 12, a whole submission on Vulkan. The steps are counted, not the clock read, so that a computer that slept has
 * not been waiting; and with a debugger attached nothing is given up. */
fx_rhi__verdict fx_rhi__stalled(const fx_rhi__patience *patience, fx_rhi__stall *stall, uint64_t done);

/* What is told of it, with the seconds. */
#define FX_RHI__STILL "the graphics card has got nothing done for %u s"
#define FX_RHI__GIVEN_UP "the graphics card got nothing done for %u s and was given up"

static inline void fx_rhi__tell(const fx_rhi_teller *teller, const char *sentence) {
    if (teller->tell) teller->tell(teller->context, sentence);
}

#endif
