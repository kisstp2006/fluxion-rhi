#version 300 es
// SPDX-License-Identifier: MIT OR Apache-2.0
precision highp float;
layout(std140) uniform Look { vec4 colour; };
out vec4 target;
void main() { target = colour; }
