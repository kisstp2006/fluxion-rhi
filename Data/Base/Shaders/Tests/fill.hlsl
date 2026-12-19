// SPDX-License-Identifier: MIT OR Apache-2.0
// Stores index * 3 + bias at every thread's word of values and counts the
// threads into counter's first word with an atomic add. Storage buffers are
// raw (ByteAddressBuffer) on every backend.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 0) cbuffer Fill : register(b0) { uint bias; };
VK_BINDING(0, 2) RWByteAddressBuffer values : register(u0);
VK_BINDING(1, 2) RWByteAddressBuffer counter : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    values.Store(id.x * 4, id.x * 3 + bias);
    uint before;
    counter.InterlockedAdd(0, 1, before);
}
