#version 460
// SPDX-License-Identifier: MIT OR Apache-2.0
#extension GL_EXT_mesh_shader : require
// columns-mesh-task.hlsl for SPIR-V: group n draws column first + n.
layout(local_size_x = 1) in;
layout(triangles, max_vertices = 4, max_primitives = 2) out;

struct Payload { uint first; };
taskPayloadSharedEXT Payload payload;

const float COLUMNS = 4.0;

void main() {
    SetMeshOutputsEXT(4, 2);
    float column = float(payload.first + gl_WorkGroupID.x);
    float left = column / COLUMNS * 2.0 - 1.0, right = (column + 1.0) / COLUMNS * 2.0 - 1.0;
    gl_MeshVerticesEXT[0].gl_Position = vec4(left, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[1].gl_Position = vec4(right, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[2].gl_Position = vec4(left, 1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[3].gl_Position = vec4(right, 1.0, 0.0, 1.0);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    gl_PrimitiveTriangleIndicesEXT[1] = uvec3(1, 3, 2);
}
