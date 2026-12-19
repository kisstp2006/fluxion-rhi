#version 300 es
// SPDX-License-Identifier: MIT OR Apache-2.0
precision highp float;
layout(location = 0) in vec3 position;
layout(location = 1) in vec4 colour;
out vec4 shade;
void main() { gl_Position = vec4(position, 1.0); shade = colour; }
