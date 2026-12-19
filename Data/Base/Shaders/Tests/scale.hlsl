// SPDX-License-Identifier: MIT OR Apache-2.0
// Doubles every word of source into target.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 2) RWByteAddressBuffer source : register(u0);
VK_BINDING(1, 2) RWByteAddressBuffer target : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { target.Store(id.x * 4, source.Load(id.x * 4) * 2); }
