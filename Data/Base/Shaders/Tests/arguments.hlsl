// SPDX-License-Identifier: MIT OR Apache-2.0
// Writes the arguments of four draws (column n of columns-vertex.hlsl each),
// how many of them to draw (two), and a dispatch of three groups.
#ifdef __spirv__
#define VK_BINDING(index, set) [[vk::binding(index, set)]]
#else
#define VK_BINDING(index, set)
#endif

VK_BINDING(0, 2) RWByteAddressBuffer draws : register(u0);
VK_BINDING(1, 2) RWByteAddressBuffer count : register(u1);
VK_BINDING(2, 2) RWByteAddressBuffer dispatch : register(u2);

static const uint VERTICES_PER_COLUMN = 6;
static const uint DRAW_BYTES = 16;

[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    draws.Store4(id.x * DRAW_BYTES, uint4(VERTICES_PER_COLUMN, 1, id.x * VERTICES_PER_COLUMN, 0));
    if (id.x == 0) {
        count.Store(0, 2);
        dispatch.Store3(0, uint3(3, 1, 1));
    }
}
