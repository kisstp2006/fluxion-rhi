// SPDX-License-Identifier: MIT OR Apache-2.0
cbuffer Look : register(b0) { float4 colour; };
struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };
float4 main(Out i) : SV_TARGET { return colour; }
