// SPDX-License-Identifier: MIT OR Apache-2.0
// One triangle with slanted sides and a depth of its own at each corner, no
// buffers.
float4 main(uint id : SV_VertexID) : SV_POSITION {
    static const float3 corners[3] = {float3(-0.95, -0.9, 0.1), float3(0.9, -0.7, 0.9), float3(-0.6, 0.95, 0.5)};
    return float4(corners[id], 1.0);
}
