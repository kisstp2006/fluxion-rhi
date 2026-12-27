/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#include "fluxion_rhi_timing.h"

#include <string.h>

uint32_t fx_rhi_timing_close(fx_rhi_timing_ring *ring) {
    uint32_t closed = ring->at;
    bool kept = ring->kept[closed] != 0;
    if (kept) ring->waiting[closed] = ++ring->closings;
    ring->at = (ring->at + 1) % FX_RHI_TIMING_SETS;
    ring->waiting[ring->at] = 0;
    ring->kept[ring->at] = 0;
    return kept ? closed : FX_RHI_TIMING_NONE;
}

uint32_t fx_rhi_timing_oldest_first(const fx_rhi_timing_ring *ring, uint32_t into[FX_RHI_TIMING_SETS]) {
    uint32_t n = 0;
    for (uint32_t s = 0; s < FX_RHI_TIMING_SETS; s++) {
        if (!ring->waiting[s]) continue;
        uint32_t i = n++;
        for (; i > 0 && ring->waiting[into[i - 1]] > ring->waiting[s]; i--) into[i] = into[i - 1];
        into[i] = s;
    }
    return n;
}

void fx_rhi_timings_of_ticks(fx_rhi_timings *out, const uint64_t ticks[FX_RHI_MAX_TIMESTAMPS], uint32_t kept, double ns_per_tick, uint32_t frames_since) {
    memset(out, 0, sizeof *out);
    out->kept = kept;
    out->frames_since = frames_since;
    uint64_t first = UINT64_MAX;
    for (uint32_t i = 0; i < FX_RHI_MAX_TIMESTAMPS; i++)
        if (kept >> i & 1 && ticks[i] < first) first = ticks[i];
    for (uint32_t i = 0; i < FX_RHI_MAX_TIMESTAMPS; i++)
        if (kept >> i & 1) out->marks[i] = (uint64_t)((double)(ticks[i] - first) * ns_per_tick);
}

/* ---- SHA-256 (FIPS 180-4) ------------------------------------------------ */

static const uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

#define ROR(x, n) ((x) >> (n) | (x) << (32 - (n)))

static void compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64], s[8];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)block[i * 4] << 24 | (uint32_t)block[i * 4 + 1] << 16 | (uint32_t)block[i * 4 + 2] << 8 | block[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ w[i - 15] >> 3;
        uint32_t s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ w[i - 2] >> 10;
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    memcpy(s, state, sizeof s);
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = s[7] + (ROR(s[4], 6) ^ ROR(s[4], 11) ^ ROR(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + K[i] + w[i];
        uint32_t t2 = (ROR(s[0], 2) ^ ROR(s[0], 13) ^ ROR(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
        memmove(s + 1, s, 7 * sizeof *s);
        s[4] += t1;
        s[0] = t1 + t2;
    }
    for (int i = 0; i < 8; i++) state[i] += s[i];
}

void fx_rhi_sha256_init(fx_rhi_sha256 *h) {
    static const uint32_t start[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(h->state, start, sizeof start);
    h->length = 0;
    h->used = 0;
}

void fx_rhi_sha256_update(fx_rhi_sha256 *h, const void *bytes, size_t size) {
    const uint8_t *p = bytes;
    h->length += size;
    while (size) {
        size_t take = 64 - h->used < size ? 64 - h->used : size;
        memcpy(h->block + h->used, p, take);
        h->used += (uint32_t)take;
        p += take;
        size -= take;
        if (h->used == 64) {
            compress(h->state, h->block);
            h->used = 0;
        }
    }
}

void fx_rhi_sha256_final(fx_rhi_sha256 *h, uint8_t digest[32]) {
    uint64_t bits = h->length * 8;
    uint8_t pad = 0x80;
    fx_rhi_sha256_update(h, &pad, 1);
    pad = 0;
    while (h->used != 56) fx_rhi_sha256_update(h, &pad, 1);
    uint8_t tail[8];
    for (int i = 0; i < 8; i++) tail[i] = (uint8_t)(bits >> (56 - 8 * i));
    fx_rhi_sha256_update(h, tail, 8);
    for (int i = 0; i < 8; i++)
        for (int b = 0; b < 4; b++) digest[i * 4 + b] = (uint8_t)(h->state[i] >> (24 - 8 * b));
}
