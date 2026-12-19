// SPDX-License-Identifier: MIT OR Apache-2.0
// Samples the texture and sampler a uniform picks from the bound bindless
// table: space 1 in HLSL, set 3 in SPIR-V (samplers binding 0, textures 1).
// The index is the same for the whole draw, so no NonUniformResourceIndex;
// the arrays are sized, as glslang makes an unsized one a single element.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 0) cbuffer Pick : register(b0) { uint texture_index; uint sampler_index; };
VK_BINDING(1, 3) Texture2D<float4> textures[256] : register(t0, space1);
VK_BINDING(0, 3) SamplerState samplers[16] : register(s0, space1);

float4 main(float4 position : SV_POSITION) : SV_TARGET {
    return textures[texture_index].SampleLevel(samplers[sampler_index], float2(0.5, 0.5), 0.0);
}
