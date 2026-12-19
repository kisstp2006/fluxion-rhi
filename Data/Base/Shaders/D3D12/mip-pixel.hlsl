// SPDX-License-Identifier: MIT OR Apache-2.0
// The level above, read at the same place, filtered.
Texture2D above : register(t0);
SamplerState linear_clamp : register(s0);
float4 main(float4 position : SV_Position, float2 uv : UV) : SV_Target { return above.SampleLevel(linear_clamp, uv, 0); }
