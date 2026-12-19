// SPDX-License-Identifier: MIT OR Apache-2.0
// A position from vertex buffer slot 0, as it is: a draw's first vertex picks
// which. (Not SV_VertexID, which counts from the first vertex on Vulkan and
// from zero on Direct3D.)
#ifdef __spirv__
#define VK_LOCATION(index) [[vk::location(index)]]
#else
#define VK_LOCATION(index)
#endif

float4 main(VK_LOCATION(0) float2 position : ATTR0) : SV_POSITION {
    return float4(position, 0.0, 1.0);
}
