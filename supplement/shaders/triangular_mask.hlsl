// CESAA Reference Shader — Native 1x Clip-Mask Replay & Optional 4-Tap Triangular Kernel (SM 6.6 / HLSL)
// Released under the MIT License (see ../LICENSE).
//
// Evaluates subpixel clip-mask coverage from the native 1x pre-rasterized screen-space mask atlas
// during Pass 2 RGSS re-evaluation:
//   1) Shifts top-left-origin viewport-normalized framebuffer UVs (y down) by
//      (-delta_k.x / W_vp, -delta_k.y / H_vp) prior to affine atlas-slot remapping into (W_m, H_m).
//   2) Computes screen-space mask derivatives prior to dynamic branching (uniform quad control flow).
//   3) Defaults to single-tap bilinear atlas lookup in crisp contours and optionally applies a
//      centered 4-tap triangular coverage filter when softer clip feathering is requested.

Texture2D<float> tMaskAtlas  : register(t0);
SamplerState     sMaskLinear : register(s0);

cbuffer MaskParams : register(b0) {
    float2 uMaskAtlasDims;   // (W_m, H_m)
    float2 uInvMaskAtlasDims;
    float2 uMaskJitterUv;    // (-delta_k.x / W_vp, -delta_k.y / H_vp) in viewport-normalized UV prior to atlas remapping
    float  uInvertedMask;    // 0.0 or 1.0
    float  uEnableTriKernel; // 0.0 (accuracy-optimal single-tap default) or 1.0 (optional feathering)
    float2 uSlotOrigin;      // Packed slot origin in (W_m, H_m) normalized UV
    float2 uSlotScale;       // Packed slot scale in (W_m, H_m) normalized UV
    float4 uSlotClamp;       // [min_u, min_v, max_u, max_v] before half-texel inset
};

// Table 2 & Section 3.4 parameters
static const float kEpsMaskSolid = 1.0f / 255.0f;
static const float kMaskRadMax   = 0.5f;

float EvaluateClipMaskCoverage(float2 framebufferUv) {
    float2 halfTexel = 0.5f / max(uMaskAtlasDims, float2(1.0f, 1.0f));
    float2 slotMin = uSlotClamp.xy + halfTexel;
    float2 slotMax = max(slotMin, uSlotClamp.zw - halfTexel);

    // Offset in viewport-normalized UV prior to affine atlas-slot remapping
    float2 maskUv = uSlotOrigin + (framebufferUv + uMaskJitterUv) * uSlotScale;
    float2 safeUv = clamp(maskUv, slotMin, slotMax);

    if (uEnableTriKernel <= 0.5f) {
        float c0 = tMaskAtlas.SampleLevel(sMaskLinear, safeUv, 0.0f).r;
        return saturate((uInvertedMask > 0.5f) ? (1.0f - c0) : c0);
    }

    // Evaluate derivatives unconditionally before dynamic coverage branching
    float footprintX = abs(ddx(maskUv.x)) * uMaskAtlasDims.x;
    float footprintY = abs(ddy(maskUv.y)) * uMaskAtlasDims.y;
    float radius = clamp(max(footprintX, footprintY) - 0.5f, 0.0f, kMaskRadMax);

    float center = tMaskAtlas.SampleLevel(sMaskLinear, safeUv, 0.0f).r;
    if (radius > 1e-6f && center > kEpsMaskSolid && center < (1.0f - kEpsMaskSolid)) {
        float2 off = radius * uInvMaskAtlasDims;
        float halfCos = 0.5f;
        float triSin  = 0.8660254f;
        float s0 = tMaskAtlas.SampleLevel(sMaskLinear, clamp(maskUv + float2(off.x, 0.0f), slotMin, slotMax), 0.0f).r;
        float s1 = tMaskAtlas.SampleLevel(sMaskLinear, clamp(maskUv + float2(-off.x * halfCos,  off.y * triSin), slotMin, slotMax), 0.0f).r;
        float s2 = tMaskAtlas.SampleLevel(sMaskLinear, clamp(maskUv + float2(-off.x * halfCos, -off.y * triSin), slotMin, slotMax), 0.0f).r;
        center = 0.25f * (center + s0 + s1 + s2);
    }

    float m = (uInvertedMask > 0.5f) ? (1.0f - center) : center;
    return saturate(m);
}

float PsTriangularMaskDemo(float2 framebufferUv : TEXCOORD0) : SV_Target0 {
    return EvaluateClipMaskCoverage(framebufferUv);
}
