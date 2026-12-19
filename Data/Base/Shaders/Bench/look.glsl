#version 330 core
// SPDX-License-Identifier: MIT OR Apache-2.0
layout(std140) uniform Look { vec4 colour; };
out vec4 target;
void main() { target = colour; }
