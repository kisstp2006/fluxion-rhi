// SPDX-License-Identifier: MIT OR Apache-2.0
struct In { float3 position : ATTR0; float4 colour : ATTR1; };
struct Out { float4 position : SV_POSITION; float4 colour : COLOR0; };
Out main(In i) { Out o; o.position = float4(i.position, 1); o.colour = i.colour; return o; }
