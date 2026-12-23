// SPDX-License-Identifier: MIT OR Apache-2.0
// White, with what is nearest the left of every four pixels thrown away: one
// column where each pixel is shaded, two where two share a run.
static const float PERIOD = 4.0;
static const float THROWN = 1.25;

float4 main(float4 position : SV_POSITION) : SV_TARGET {
    if (fmod(position.x, PERIOD) < THROWN) discard;
    return float4(1.0, 1.0, 1.0, 1.0);
}
