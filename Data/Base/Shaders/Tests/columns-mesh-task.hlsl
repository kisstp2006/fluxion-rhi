// SPDX-License-Identifier: MIT OR Apache-2.0
// columns-mesh.hlsl behind a task stage: group n draws column first + n.
struct Vertex { float4 position : SV_POSITION; };
struct Payload { uint first; };

static const float COLUMNS = 4.0;

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID, in payload Payload sent, out vertices Vertex corners[4], out indices uint3 triangles[2]) {
    SetMeshOutputCounts(4, 2);
    float column = (float)(sent.first + group.x);
    float left = column / COLUMNS * 2.0 - 1.0, right = (column + 1.0) / COLUMNS * 2.0 - 1.0;
    corners[0].position = float4(left, -1.0, 0.0, 1.0);
    corners[1].position = float4(right, -1.0, 0.0, 1.0);
    corners[2].position = float4(left, 1.0, 0.0, 1.0);
    corners[3].position = float4(right, 1.0, 0.0, 1.0);
    triangles[0] = uint3(0, 1, 2);
    triangles[1] = uint3(1, 3, 2);
}
