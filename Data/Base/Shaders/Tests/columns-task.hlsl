// SPDX-License-Identifier: MIT OR Apache-2.0
// Sends two meshlets on, from the column its payload names: columns 2 and 3.
struct Payload { uint first; };

groupshared Payload payload;

[numthreads(1, 1, 1)]
void main() {
    payload.first = 2;
    DispatchMesh(2, 1, 1, payload);
}
