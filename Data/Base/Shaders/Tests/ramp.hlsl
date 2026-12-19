// SPDX-License-Identifier: MIT OR Apache-2.0
// Writes a ramp into a storage texture (storage slot 0 is u8): red across,
// green down, over a 16x16 level. In SPIR-V a storage texture names its
// format, which the texture's has to be: RGBA8 here.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#define VK_RGBA8 [[spv::format_rgba8]]
#else
#define VK_BINDING(index, set)
#define VK_RGBA8
#endif

VK_RGBA8 VK_BINDING(8, 2) RWTexture2D<float4> image : register(u8);

static const float LAST = 15.0;

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) { image[id.xy] = float4(id.x / LAST, id.y / LAST, 0.5, 1.0); }
