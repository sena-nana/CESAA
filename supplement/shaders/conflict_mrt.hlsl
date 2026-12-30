// CESAA Reference Shader — Occlusion-Aware 4-Channel Conflict MRT (Shader Model 6.6 / HLSL)
// Released under the MIT License (see ../LICENSE).
//
// Target format: DXGI_FORMAT_R8G8B8A8_UNORM (4 bytes/pixel).
// Required Direct3D 12 Fixed-Function Blend State (single D3D12_RENDER_TARGET_BLEND_DESC for MRT slot 1):
//   BlendEnable           = TRUE;
//   SrcBlend              = D3D12_BLEND_ONE;
//   DestBlend             = D3D12_BLEND_INV_SRC_ALPHA;
//   BlendOp               = D3D12_BLEND_OP_ADD;
//   SrcBlendAlpha         = D3D12_BLEND_ONE;
//   DestBlendAlpha        = D3D12_BLEND_INV_SRC_ALPHA;
//   BlendOpAlpha          = D3D12_BLEND_OP_ADD;
//   RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

cbuffer ConflictMrtParams : register(b0) {
    uint uBlendMode;       // 0 = Normal, 1 = Additive, 2 = Multiply, 3 = Screen/Custom
    uint uHasClipMask;     // 0 or 1
    float2 _pad0;
};

// Table 2 Constants
static const float kTauAlpha     = 0.08f;
static const float kTauLuma      = 0.14f;
static const float kTauSmooth    = 0.025f;
static const float kTauLSmooth   = 0.045f;
static const float kAlphaOpaque  = 0.995f;
static const float kEpsMask      = 0.005f;

// Piecewise HDR perceptual luminance curve (Eq. 2), C^1-continuous on (0, +inf)
// with P'(1^-) = P'(1^+) = 0.5 and HDR compression into [1, 1.5).
float HdrPerceptualLuma(float3 premulLinear) {
    float y = max(dot(premulLinear, float3(0.2126f, 0.7152f, 0.0722f)), 0.0f);
    float clamped = min(y, 1.0f);
    float excess = max(y - 1.0f, 0.0f);
    return sqrt(clamped) + 0.5f * excess / (1.0f + excess);
}

float4 ComputeConflictMrtOutput(
    float3 premulRgb,
    float alpha,
    float unmaskedAlpha,
    uint blendMode,
    bool hasClipMask
) {
    float pLuma = HdrPerceptualLuma(premulRgb);
    float dAlpha = abs(ddx(alpha)) + abs(ddy(alpha));
    float dLuma  = abs(ddx(pLuma)) + abs(ddy(pLuma));

    float maskRatio = (hasClipMask && unmaskedAlpha > 1e-5f) ? saturate(alpha / unmaskedAlpha) : 1.0f;
    bool maskEdge = hasClipMask && (maskRatio > kEpsMask) && (maskRatio < (1.0f - kEpsMask));

    bool hardAlphaEdge = (dAlpha >= kTauAlpha);
    bool lumaEdge      = (dLuma >= kTauLuma);

    bool isSmooth = (dAlpha < kTauSmooth) && (dLuma < kTauLSmooth) && (!maskEdge);
    bool isSmoothOpaque = (alpha >= kAlphaOpaque) && isSmooth;

    // Only source-over / source-occluding modes may clear occluded edge history
    bool occludes = (blendMode == 0u);
    if (isSmoothOpaque && occludes) {
        // Blend (1, 1 - A_src) multiplies prior R,G,B by (1 - 1) = 0 -> atomic reset
        return float4(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if (isSmooth) {
        // Smooth translucent veil: preserve underlying conflict energy untouched
        return float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    // Hysteresis intermediate band (tau_smooth <= |grad| < tau_edge) still increments R = 1/16
    // with G = B = 0: isolated faint layers defer to halo/curvature while >=2 overlapping
    // moderate-gradient layers accumulate K_R >= 2/16 (exceeding 1.5/16) and trigger Pass 2.
    float eAlpha = (hardAlphaEdge || maskEdge) ? (1.0f / 16.0f) : 0.0f;
    float eLuma  = lumaEdge ? (1.0f / 16.0f) : 0.0f;
    return float4(1.0f / 16.0f, eAlpha, eLuma, 0.0f);
}

struct PsIn {
    float4 pos : SV_Position;
    float4 premulRgba : COLOR0;
    float  unmaskedAlpha : TEXCOORD0;
};

float4 PsMainConflictMrt(PsIn input) : SV_Target1 {
    // Evaluate finite-difference derivatives across all 2x2 quad lanes BEFORE discard
    // so helper-lane ddx/ddy values remain well-defined at silhouette boundaries.
    float4 mrt = ComputeConflictMrtOutput(
        input.premulRgba.rgb,
        input.premulRgba.a,
        input.unmaskedAlpha,
        uBlendMode,
        uHasClipMask != 0u
    );
    if (input.premulRgba.a <= 0.0001f) {
        discard;
    }
    return mrt;
}
