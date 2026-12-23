// SPDX-License-Identifier: MIT OR Apache-2.0
// Counts its runs in a storage buffer's first word and says where each one
// was: twice the middle of the pixels it colours in red and green, which are
// whole numbers for one pixel and for more, and the texel of the shading rate
// picture (texture slot 0) over a 64 pixel target there in blue.
RWByteAddressBuffer counter : register(u0);
Texture2D<uint> rates : register(t0);

static const float TARGET = 64.0;
static const float BYTE = 255.0;

float4 main(float4 position : SV_POSITION) : SV_TARGET {
    uint before, width, height;
    counter.InterlockedAdd(0, 1, before);
    rates.GetDimensions(width, height);
    uint rate = rates.Load(int3(position.xy * width / TARGET, 0));
    return float4(position.xy * 2.0 / BYTE, rate / BYTE, 1.0);
}
