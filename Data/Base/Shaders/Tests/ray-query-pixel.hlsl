// SPDX-License-Identifier: MIT OR Apache-2.0
// White where a ray along z, from the pixel's place in the unit square, meets
// anything in the ray scene of t0 in space 2; black elsewhere.
RaytracingAccelerationStructure scene : register(t0, space2);

static const float SIDE = 64.0; // the target's
static const float FAR = 100.0;

float4 main(float4 position : SV_POSITION) : SV_TARGET {
    RayDesc ray = {float3(position.xy / SIDE, 0.0), 0.0, float3(0.0, 0.0, 1.0), FAR};
    RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, 0xFF, ray);
    query.Proceed();
    float met = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? 1.0 : 0.0;
    return float4(met, met, met, 1.0);
}
