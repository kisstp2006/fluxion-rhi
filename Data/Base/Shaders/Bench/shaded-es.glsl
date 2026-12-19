#version 300 es
// SPDX-License-Identifier: MIT OR Apache-2.0
precision highp float;
in vec4 shade;
out vec4 target;
void main() { target = shade; }
