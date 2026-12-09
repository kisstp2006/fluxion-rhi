#version 300 es
precision highp float;
in vec4 shade;
out vec4 target;
void main() { target = shade; }
