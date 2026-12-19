// SPDX-License-Identifier: MIT OR Apache-2.0
cbuffer Frame : register(b0) { float4 scale_offset; float4 tint; };
struct In { float2 corner : ATTR0; float4 place : ATTR1; float4 colour : ATTR2; };
struct Out { float4 position : SV_POSITION; float2 uv : TEXCOORD0; float4 colour : COLOR0; };
Out main(In i) {
    Out o;
    o.position = float4((i.place.xy + i.corner * i.place.zw) * scale_offset.xy + scale_offset.zw, 0, 1);
    o.uv = i.corner;
    o.colour = i.colour * tint;
    return o;
}
