// SPDX-License-Identifier: MIT OR Apache-2.0
// Copies a sampled texture's texels, packed as RGBA8, into a storage buffer,
// row after row of a 16x16 level: a texture read by a dispatch.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

// Texture slot n is a combined image sampler in SPIR-V: the texture's binding
// takes the sampler in (glslang's --auto-sampled-textures).
VK_BINDING(0, 1) Texture2D<float4> source : register(t0);
SamplerState source_sampler : register(s0);
VK_BINDING(0, 2) RWByteAddressBuffer texels : register(u0);

static const uint WIDTH = 16;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint4 bytes = uint4(round(saturate(source.Load(int3(id.xy, 0))) * 255.0));
    texels.Store((id.y * WIDTH + id.x) * 4, bytes.r | bytes.g << 8 | bytes.b << 16 | bytes.a << 24);
}
