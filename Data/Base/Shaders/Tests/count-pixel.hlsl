// SPDX-License-Identifier: MIT OR Apache-2.0
// Counts the pixels drawn into a storage buffer's first word: storage in a
// fragment shader, with an atomic.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 2) RWByteAddressBuffer counter : register(u0);

float4 main() : SV_TARGET {
    uint before;
    counter.InterlockedAdd(0, 1, before);
    return float4(0.0, 0.0, 1.0, 1.0);
}
