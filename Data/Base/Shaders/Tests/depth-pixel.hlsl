// SPDX-License-Identifier: MIT OR Apache-2.0
// Counts its runs in a storage buffer's first word, and writes a depth of
// its own that grows across a 64 pixel target.
RWByteAddressBuffer counter : register(u0);

static const float TARGET = 64.0;

float4 main(float4 position : SV_POSITION, out float depth : SV_DEPTH) : SV_TARGET {
    uint before;
    counter.InterlockedAdd(0, 1, before);
    depth = position.x / TARGET;
    return float4(1.0, 1.0, 1.0, 1.0);
}
