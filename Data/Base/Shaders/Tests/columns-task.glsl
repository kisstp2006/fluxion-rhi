#version 460
// SPDX-License-Identifier: MIT OR Apache-2.0
#extension GL_EXT_mesh_shader : require
// columns-task.hlsl for SPIR-V: two meshlets from column 2.
layout(local_size_x = 1) in;

struct Payload { uint first; };
taskPayloadSharedEXT Payload payload;

void main() {
    payload.first = 2;
    EmitMeshTasksEXT(2, 1, 1);
}
