// SPDX-License-Identifier: MIT OR Apache-2.0
// A triangle over the target from three vertex ids, for drawing a level of a chain from the level above.
struct Corner { float4 position : SV_Position; float2 uv : UV; };
Corner main(uint id : SV_VertexID) {
    Corner o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.position = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
