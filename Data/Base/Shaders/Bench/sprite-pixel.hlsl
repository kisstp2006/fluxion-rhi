// SPDX-License-Identifier: MIT OR Apache-2.0
Texture2D image : register(t0);
SamplerState image_sampler : register(s0);
struct Out { float4 position : SV_POSITION; float2 uv : TEXCOORD0; float4 colour : COLOR0; };
float4 main(Out i) : SV_TARGET { return image.Sample(image_sampler, i.uv) * i.colour; }
