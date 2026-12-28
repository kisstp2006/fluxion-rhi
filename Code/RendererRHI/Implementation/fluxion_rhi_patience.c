/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* When a card that gets nothing done is told of, and when it is given up. */
#include "fluxion_rhi_patience.h"

#if FX_PLATFORM_WINDOWS
# define WIN32_LEAN_AND_MEAN
# include <windows.h>
static bool debugged(void) { return IsDebuggerPresent(); }
#else
static bool debugged(void) { return false; }
#endif

enum { STEP_MS = 1000, TELL_MS = 10 * 1000, GIVE_UP_MS = 60 * 1000 };

fx_rhi__patience fx_rhi__patience_of(bool software) { return (fx_rhi__patience){STEP_MS, TELL_MS, software ? 0 : GIVE_UP_MS}; }

fx_rhi__verdict fx_rhi__stalled(const fx_rhi__patience *patience, fx_rhi__stall *stall, uint64_t done) {
    if (done != stall->done) {
        stall->done = done, stall->still_ms = 0;
        return FX_RHI__WAIT_ON;
    }
    stall->still_ms += patience->step_ms;
    if (!stall->told && stall->still_ms >= patience->tell_ms) return stall->told = true, FX_RHI__TELL;
    return patience->give_up_ms && stall->still_ms >= patience->give_up_ms && !debugged() ? FX_RHI__GIVE_UP : FX_RHI__WAIT_ON;
}
