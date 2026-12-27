/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* What every backend's GPU timings keep the same way: a few frames' worth of
 * marks in a ring, so the one being recorded never waits on one the GPU has
 * not got to.
 *
 * A backend has FX_RHI_TIMING_SETS * FX_RHI_MAX_TIMESTAMPS queries, set s's
 * mark m at s * FX_RHI_MAX_TIMESTAMPS + m. It writes the mark a timestamp
 * command names, and when timings are asked closes the set being recorded,
 * then reads the waiting ones oldest first until one is not done: the newest
 * done is the answer. A set still waiting when the ring comes round to it is
 * forgotten - a GPU that far behind is not timed. */
#ifndef FLUXION_RHI_TIMING_H
#define FLUXION_RHI_TIMING_H

#include "fluxion_rhi_backend.h"

#define FX_RHI_TIMING_SETS 4
#define FX_RHI_TIMING_NONE UINT32_MAX

typedef struct fx_rhi_timing_ring {
    uint32_t at;                          /* the set being recorded into */
    uint32_t kept[FX_RHI_TIMING_SETS];    /* a bit for each mark written */
    uint64_t waiting[FX_RHI_TIMING_SETS]; /* when closed and not read yet; 0 for none */
    uint64_t closings;
} fx_rhi_timing_ring;

/* The query of mark in the set being recorded; *first says it is the set's
 * first, where a backend starts what a set needs. */
static inline uint32_t fx_rhi_timing_write(fx_rhi_timing_ring *ring, uint32_t mark, bool *first) {
    *first = ring->kept[ring->at] == 0;
    ring->kept[ring->at] |= 1u << mark;
    return ring->at * FX_RHI_MAX_TIMESTAMPS + mark;
}

/* Closes the set being recorded and starts the next, empty: the set closed if
 * it kept a mark, else FX_RHI_TIMING_NONE. */
uint32_t fx_rhi_timing_close(fx_rhi_timing_ring *ring);
/* The sets closed and not read, oldest first: how many. */
uint32_t fx_rhi_timing_oldest_first(const fx_rhi_timing_ring *ring, uint32_t into[FX_RHI_TIMING_SETS]);
/* Set needs not be read again: how many were closed after it. */
static inline uint32_t fx_rhi_timing_read(fx_rhi_timing_ring *ring, uint32_t set) {
    uint32_t since = (uint32_t)(ring->closings - ring->waiting[set]);
    ring->waiting[set] = 0;
    return since;
}
static inline uint32_t fx_rhi_timing_base(uint32_t set) { return set * FX_RHI_MAX_TIMESTAMPS; }
/* Ticks as nanoseconds from the earliest mark kept. */
void fx_rhi_timings_of_ticks(fx_rhi_timings *out, const uint64_t ticks[FX_RHI_MAX_TIMESTAMPS], uint32_t kept, double ns_per_tick, uint32_t frames_since);

/* SHA-256, for the keys of cached shader binaries. */
typedef struct fx_rhi_sha256 {
    uint32_t state[8];
    uint64_t length;
    uint8_t block[64];
    uint32_t used;
} fx_rhi_sha256;

void fx_rhi_sha256_init(fx_rhi_sha256 *h);
void fx_rhi_sha256_update(fx_rhi_sha256 *h, const void *bytes, size_t size);
void fx_rhi_sha256_final(fx_rhi_sha256 *h, uint8_t digest[32]);

#endif
