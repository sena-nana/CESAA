// CESAA Reference Shader — Pass 2A Stencil Classifier (Shader Model 6.6 / HLSL)
// Released under the MIT License (see ../LICENSE).
//
// Reads the 4-channel Conflict MRT (t0, DXGI_FORMAT_R8G8B8A8_UNORM) and Pass 1 linear color target (t1).
// Non-discarded fragments write stencil bit s = 1 (StencilPassOp = D3D12_STENCIL_OP_REPLACE, StencilRef = 1).
// Pipeline sets ColorWriteMask = 0 so this pass touches only hardware 1-bit stencil.

Texture2D<float4> tConflictMrt  : register(t0);
Texture2D<float4> tPass1Color   : register(t1);

cbuffer ClassifyParams : register(b0) {
    int2  uViewportDims;
    int2  uCropOriginPx;
};

static const float kTauHalo    = 0.15f;
static const float kTauKappa   = 0.14f;
static const float kLumaReject = 0.0049f;

float LinearLuma(float4 c) {
    return dot(max(c.rgb, 0.0f), float3(0.2126f, 0.7152f, 0.0722f));
}

// Piecewise Eq. (2) perceptual luminance curve on linear RGB luminance y >= 0
float PerceptualCurvatureLuma(float y) {
    float clamped = min(max(y, 0.0f), 1.0f);
    float excess = max(y - 1.0f, 0.0f);
    return sqrt(clamped) + 0.5f * excess / (1.0f + excess);
}

float4 LoadClamped(Texture2D<float4> tex, int2 coord, int2 dims) {
    int2 c = clamp(coord, int2(0, 0), max(dims - 1, int2(0, 0)));
    return tex.Load(int3(c, 0));
}

bool ClassifyPixel(int2 p, out float importance) {
    importance = 0.0f;
    float4 k = LoadClamped(tConflictMrt, p, uViewportDims);

    // 1. Direct hit for multi-overlap (>=2 layers -> K.r >= 1.5/16), strong alpha/mask edge
    //    (K.g >= 0.5/16), or confirmed conflict luma edge (K.r >= 0.5/16 && K.b >= 0.5/16).
    if (k.r >= (1.5f / 16.0f)
        || k.g >= (0.5f / 16.0f)
        || (k.r >= (0.5f / 16.0f) && k.b >= (0.5f / 16.0f)))
    {
        importance = 1.0f;
        return true; // Keep -> Stencil = 1
    }

    // 2. 4-connected opaque/background silhouette boundaries
    float4 kR = LoadClamped(tConflictMrt, p + int2( 1,  0), uViewportDims);
    float4 kL = LoadClamped(tConflictMrt, p + int2(-1,  0), uViewportDims);
    float4 kD = LoadClamped(tConflictMrt, p + int2( 0,  1), uViewportDims);
    float4 kU = LoadClamped(tConflictMrt, p + int2( 0, -1), uViewportDims);

    bool isOpaque = (k.a >= 0.5f);
    bool isBg     = (k.r < (0.5f / 16.0f)) && !isOpaque;

    bool nxBg = ((kR.r < (0.5f / 16.0f)) && (kR.a < 0.5f))
             || ((kL.r < (0.5f / 16.0f)) && (kL.a < 0.5f))
             || ((kD.r < (0.5f / 16.0f)) && (kD.a < 0.5f))
             || ((kU.r < (0.5f / 16.0f)) && (kU.a < 0.5f));
    bool nxOpaque    = (kR.a >= 0.5f) || (kL.a >= 0.5f) || (kD.a >= 0.5f) || (kU.a >= 0.5f);
    bool allNxOpaque = (kR.a >= 0.5f) && (kL.a >= 0.5f) && (kD.a >= 0.5f) && (kU.a >= 0.5f);

    if ((isOpaque && nxBg) || (isBg && nxOpaque)) {
        importance = 1.0f;
        return true;
    }

    float4 cC = LoadClamped(tPass1Color, p, uViewportDims);
    float4 cR = LoadClamped(tPass1Color, p + int2( 1,  0), uViewportDims);
    float4 cL = LoadClamped(tPass1Color, p + int2(-1,  0), uViewportDims);
    float4 cD = LoadClamped(tPass1Color, p + int2( 0,  1), uViewportDims);
    float4 cU = LoadClamped(tPass1Color, p + int2( 0, -1), uViewportDims);

    // 3. Pass 1 alpha-step halo (skipped inside strictly opaque interiors)
    if (!(isOpaque && allNxOpaque)) {
        float maxDAlpha = max(
            max(abs(cC.a - cR.a), abs(cC.a - cL.a)),
            max(abs(cC.a - cD.a), abs(cC.a - cU.a))
        );
        importance = max(importance, maxDAlpha);
        if (maxDAlpha >= kTauHalo) {
            importance = 1.0f;
            return true;
        }
    }

    // Reject pixels with no active layer hit and non-opaque reset status before luma curvature
    if (k.r < (0.5f / 16.0f) && !isOpaque) {
        return false;
    }

    // 4. Fast linear reject before axis-maximum 1D second-difference curvature kappa(p) (Eq. 10)
    float yC = LinearLuma(cC);
    float yR = LinearLuma(cR);
    float yL = LinearLuma(cL);
    float yD = LinearLuma(cD);
    float yU = LinearLuma(cU);
    float maxDY = max(max(abs(yR - yC), abs(yL - yC)), max(abs(yD - yC), abs(yU - yC)));
    importance = max(importance, maxDY);
    if (maxDY < kLumaReject) {
        return false;
    }

    float pC = PerceptualCurvatureLuma(yC);
    float pR = PerceptualCurvatureLuma(yR);
    float pL = PerceptualCurvatureLuma(yL);
    float pD = PerceptualCurvatureLuma(yD);
    float pU = PerceptualCurvatureLuma(yU);
    float kappa = max(abs(pR + pL - 2.0f * pC), abs(pD + pU - 2.0f * pC));
    importance = max(importance, kappa);
    if (kappa >= kTauKappa) {
        return true;
    }

    return false; // Leaves stencil bit = 0; pixel retains Pass 1 EWA result untouched
}

bool ClassifyPixel(int2 p) {
    float unused;
    return ClassifyPixel(p, unused);
}

void PsStencilClassify(float4 svPos : SV_Position) {
    if (!ClassifyPixel(int2(svPos.xy) + uCropOriginPx)) discard;
}
