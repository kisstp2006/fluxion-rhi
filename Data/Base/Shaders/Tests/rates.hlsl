// SPDX-License-Identifier: MIT OR Apache-2.0
// Writes a shading rate picture (storage slot 0 is u8), a texel a thread,
// from the words of a storage buffer, row after row.
RWByteAddressBuffer wanted : register(u0);
RWTexture2D<uint> picture : register(u8);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    picture.GetDimensions(width, height);
    picture[id.xy] = wanted.Load((id.y * width + id.x) * 4);
}
