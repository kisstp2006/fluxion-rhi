// SPDX-License-Identifier: MIT OR Apache-2.0
// Writes the 64-byte records a ray scene is built from: one instance a
// thread of the ray mesh at the address given, each spacing further along x,
// numbered from ten times its index.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 0) cbuffer Instances : register(b0) { uint2 mesh; float spacing; };
VK_BINDING(0, 2) RWByteAddressBuffer records : register(u0);

static const uint BYTES = 64;
static const uint EVERY_RAY = 0xFFu << 24; // the mask, over the number

[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint at = id.x * BYTES;
    records.Store4(at, asuint(float4(1.0, 0.0, 0.0, id.x * spacing)));
    records.Store4(at + 16, asuint(float4(0.0, 1.0, 0.0, 0.0)));
    records.Store4(at + 32, asuint(float4(0.0, 0.0, 1.0, 0.0)));
    records.Store4(at + 48, uint4(id.x * 10 | EVERY_RAY, 0, mesh));
}
