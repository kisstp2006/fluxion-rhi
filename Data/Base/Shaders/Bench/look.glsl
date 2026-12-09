#version 330 core
layout(std140) uniform Look { vec4 colour; };
out vec4 target;
void main() { target = colour; }
