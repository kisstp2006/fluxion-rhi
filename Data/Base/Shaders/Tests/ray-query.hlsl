// SPDX-License-Identifier: MIT OR Apache-2.0
// A ray a thread, traced through the ray scene of t0 in space 2. Rays are 32
// bytes, origin, nearest, direction, farthest; what the nearest hit was goes
// into hits, 32 bytes too: its distance (-1: none), the second and third
// corners' shares, the instance's number, the triangle, its range, whether
// its front was met, and the instance's place in the scene. A triangle cut
// out is met on the half towards its first corner.
RaytracingAccelerationStructure scene : register(t0, space2);
cbuffer Trace : register(b0) { uint mask; uint count; };
RWByteAddressBuffer rays : register(u0);
RWByteAddressBuffer hits : register(u1);

static const uint BYTES = 32;

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    float4 from = asfloat(rays.Load4(id.x * BYTES));
    float4 along = asfloat(rays.Load4(id.x * BYTES + 16));
    RayDesc ray = {from.xyz, from.w, along.xyz, along.w};
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, mask, ray);
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
        float2 shares = query.CandidateTriangleBarycentrics();
        if (shares.x + shares.y < 0.5) query.CommitNonOpaqueTriangleHit();
    }
    uint4 first = uint4(asuint(-1.0), 0, 0, 0), second = 0;
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        first = uint4(asuint(query.CommittedRayT()), asuint(query.CommittedTriangleBarycentrics()), query.CommittedInstanceID());
        second = uint4(query.CommittedPrimitiveIndex(), query.CommittedGeometryIndex(), query.CommittedTriangleFrontFace(), query.CommittedInstanceIndex());
    }
    hits.Store4(id.x * BYTES, first);
    hits.Store4(id.x * BYTES + 16, second);
}
