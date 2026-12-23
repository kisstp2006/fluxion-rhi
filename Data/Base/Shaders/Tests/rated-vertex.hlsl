// SPDX-License-Identifier: MIT OR Apache-2.0
// One triangle over the whole target, no buffers, that asks to be shaded two
// by two pixels at a time.
static const uint TWO_BY_TWO = 5;

void main(uint id : SV_VertexID, out float4 position : SV_POSITION, out uint rate : SV_ShadingRate) {
    float2 corner = float2((id << 1) & 2, id & 2);
    position = float4(corner * 2.0 - 1.0, 0.0, 1.0);
    rate = TWO_BY_TWO;
}
