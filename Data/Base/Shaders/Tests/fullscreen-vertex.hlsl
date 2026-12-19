// SPDX-License-Identifier: MIT OR Apache-2.0
// One triangle over the whole target, no buffers.
float4 main(uint id : SV_VertexID) : SV_POSITION {
    float2 corner = float2((id << 1) & 2, id & 2);
    return float4(corner * 2.0 - 1.0, 0.0, 1.0);
}
