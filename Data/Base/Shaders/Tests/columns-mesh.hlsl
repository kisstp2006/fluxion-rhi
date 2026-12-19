// SPDX-License-Identifier: MIT OR Apache-2.0
// A meshlet a workgroup: group n draws column n of four as two triangles.
struct Vertex { float4 position : SV_POSITION; };

static const float COLUMNS = 4.0;

[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void main(uint3 group : SV_GroupID, out vertices Vertex corners[4], out indices uint3 triangles[2]) {
    SetMeshOutputCounts(4, 2);
    float left = group.x / COLUMNS * 2.0 - 1.0, right = (group.x + 1) / COLUMNS * 2.0 - 1.0;
    corners[0].position = float4(left, -1.0, 0.0, 1.0);
    corners[1].position = float4(right, -1.0, 0.0, 1.0);
    corners[2].position = float4(left, 1.0, 0.0, 1.0);
    corners[3].position = float4(right, 1.0, 0.0, 1.0);
    triangles[0] = uint3(0, 1, 2);
    triangles[1] = uint3(1, 3, 2);
}
