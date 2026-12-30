// CESAA Reference Shader — Calibrated-EWA Sampling (Shader Model 6.6 / HLSL)
// Released under the MIT License (see ../LICENSE).
//
// Evaluates variance-calibrated Elliptical Weighted Average (EWA) filtering using
// folded symmetric tap pairs (exact on axis-aligned texel-centered integer-mip offsets;
// hardware approximation for oblique orientations and fractional trilinear LODs) calibrated
// via a unit-texel box variance reference v_box = 1/12 (bounded iso->aniso transition
// < 0.06015 raw and < 0.10559 remapped mip levels with defaults at tau_iso = 0.0064) and strict per-draw safe UV-island bounds B.

cbuffer CesaaEwaParams : register(b0) {
    float2 uTexelDims;       // (W_tex, H_tex)
    float2 uInvTexelDims;    // (1 / W_tex, 1 / H_tex)
    float  uMaxLod;          // ell_max = floor(log2(max(W_tex, H_tex)))
    float  uSoftnessScale;   // Optional sharpness scaling (default 1.0)
    float  uLodBias;         // 0.0 in Pass 1
    float  uStudy; // 0 default, 1 linear LOD, 2 tent proxy, 3 zero proxy, 4 host mask test
    float4 uIslandBounds;    // [u_min, v_min, u_max, v_max] padded safe island allocation bounds
};

// Note on Atlas Gutters: uIslandBounds is assumed to include a mip-safe transparent gutter around
// the painted island; if an engine supplies tight unpadded UV island bounds instead, inset
// uIslandBounds inward by 0.5 * exp2(ceil(plan.effLod)) * uInvTexelDims prior to clamping.

// Table 2 Reference Constants (v_box = 1/12 unit-texel box schedule, distinct from 1D tent 1/6)
static const float kTauIso     = 0.0064f;
static const float kSigmaR     = 0.35f;
static const float kVBox       = 1.0f / 12.0f;
static const float kTauV       = 0.04f;
static const float kSigmaMax1D = 2.0f;
static const float kTau3Tap    = 0.75f;
static const float kSoftMin    = 0.265f;
static const float kSoftMax    = 0.295f;

float2 ClampToIsland(float2 uv, float4 bounds) {
    return clamp(uv, bounds.xy, bounds.zw);
}

// Experimental exact second-moment model for the Mitchell mip chain.
// A Mitchell downsample has 1/9 texel^2 variance per axis. The recurrence
// V_l = 4 V_(l-1) + 1/9 gives (4^l - 1)/27. Bilinear phase adds
// t(1-t) * 4^l, then trilinear blending linearly mixes adjacent moments.
float MitchellMipMoment(float2 uv, float level, float2 axis) {
    float scale = exp2(level);
    float2 phase = frac(uv * (uTexelDims / scale) - 0.5f);
    float scale2 = scale * scale;
    float varianceX = (scale2 - 1.0f) / 27.0f + phase.x * (1.0f - phase.x) * scale2;
    float varianceY = (scale2 - 1.0f) / 27.0f + phase.y * (1.0f - phase.y) * scale2;
    return axis.x * axis.x * varianceX + axis.y * axis.y * varianceY;
}

float TrilinearMitchellMoment(float2 uv, float level, float2 axis) {
    float l0 = floor(level);
    float l1 = min(l0 + 1.0f, uMaxLod);
    return lerp(MitchellMipMoment(uv, l0, axis), MitchellMipMoment(uv, l1, axis), level - l0);
}

float ExactMitchellMomentLod(float2 uv, float2 axis, float targetMoment) {
    float lo = 0.0f;
    [unroll] for (uint i = 0; i < 15; ++i) {
        float hi = min((float)(i + 1), uMaxLod);
        float v0 = MitchellMipMoment(uv, lo, axis);
        float v1 = MitchellMipMoment(uv, hi, axis);
        if (targetMoment <= v1 || hi >= uMaxLod) {
            return lo + (hi - lo) * saturate((targetMoment - v0) / max(v1 - v0, 1e-8f));
        }
        lo = hi;
    }
    return uMaxLod;
}

// Endpoint-constrained cubic g(f) ~ (4^f - 1)/3 for trilinear
// variance matching (exact at f in {0, 1}; max error 9.09e-3 mip levels at f ~ 0.764).
float TrilinearVarianceRemap(float f) {
    if (uStudy == 1.0f) return f;
    float g = f * (0.4621f + f * (0.3203f + 0.2176f * f));
    return clamp(g, 0.0f, 1.0f);
}

struct EwaPlan {
    float2 lo;
    float2 hi;
    float2 stepUv;   // 2^{ell} * e_max / (W_tex, H_tex)
    float  effLod;
    float  var1D;
    float  off12;
    float  w12;
    float  w3;
    bool   wide;
    bool   useBilinFast;
};

EwaPlan BuildEwaPlan(float2 uv, float2 duvdx, float2 duvdy) {
    EwaPlan plan;
    plan.lo = min(uv, uIslandBounds.xy);
    plan.hi = max(uv, uIslandBounds.zw);
    plan.stepUv = float2(0.0f, 0.0f);
    plan.effLod = 0.0f;
    plan.var1D = 0.0f;
    plan.off12 = 1.0f;
    plan.w12 = 0.0f;
    plan.w3 = 0.0f;
    plan.wide = false;
    plan.useBilinFast = false;

    float biasScale = (uLodBias != 0.0f) ? exp2(uLodBias) : 1.0f;
    float2 jx = duvdx * uTexelDims * biasScale;
    float2 jy = duvdy * uTexelDims * biasScale;

    // Texture-space metric tensor M = J * J^T = [a b; b c]:
    //   a = (W_tex du/dx)^2 + (W_tex du/dy)^2
    //   c = (H_tex dv/dx)^2 + (H_tex dv/dy)^2
    //   b = W_tex * H_tex * (du/dx * dv/dx + du/dy * dv/dy)
    float a = jx.x * jx.x + jy.x * jy.x;
    float c = jx.y * jx.y + jy.y * jy.y;
    float b = jx.x * jx.y + jy.x * jy.y;

    // 1. Sub-unit bilinear fast guard (I - M >= 0 <=> mu_max <= 1)
    if (a <= 1.0f && c <= 1.0f && ((1.0f - a) * (1.0f - c)) >= (b * b)) {
        plan.useBilinFast = true;
        return plan;
    }

    float jm = 0.5f * (a + c);
    float jhd = 0.5f * (a - c);
    float jrad2 = jhd * jhd + b * b;

    float r2 = kSigmaR * kSigmaR;
    float proxy = uStudy == 2.0f ? 1.0f / 6.0f : (uStudy == 3.0f ? 0.0f : kVBox);
    float rEff2 = r2 + proxy;

    // 2. Isotropic trilinear fast guard: (a - c)^2 + 4b^2 <= tau_iso * (a + c)^2
    //    Bounded continuity: < 0.06015 raw and < 0.10559 remapped mip levels with defaults jump across the tau_iso boundary.
    if (jrad2 <= kTauIso * jm * jm) {
        float sMin = sqrt(max(jm, 0.0f));
        float sigmaS = lerp(kSoftMin, kSoftMax, smoothstep(1.0f, 3.0f, sMin)) * uSoftnessScale;
        float lamMin = (sigmaS * sigmaS) * max(jm, 0.0f);
        float ellRaw = (uStudy == 5.0f || uStudy == 6.0f || uStudy == 8.0f)
            ? ExactMitchellMomentLod(uv, float2(0.70710678f, 0.70710678f), lamMin + r2)
            : clamp(0.5f * log2(max((lamMin + r2) / rEff2, 1.0f)), 0.0f, uMaxLod);
        float ell0 = floor(ellRaw);
        plan.effLod = (uStudy == 5.0f || uStudy == 6.0f || uStudy == 8.0f) ? ellRaw : min(ell0 + TrilinearVarianceRemap(ellRaw - ell0), uMaxLod);
        return plan;
    }

    // 3. Analytical 2x2 Jacobian eigendecomposition
    float jrad = sqrt(jrad2);
    float muMax = jm + jrad;
    float muMin = max(jm - jrad, 0.0f);

    float2 rawVec = (a >= c) ? float2(jrad + jhd, b) : float2(b, jrad - jhd);
    float vLen2 = dot(rawVec, rawVec);
    float2 eMax = (vLen2 > 1e-20f) ? (rawVec * rsqrt(max(vLen2, 1e-24f))) : float2(1.0f, 0.0f);

    float sMin = sqrt(muMin);
    float sigmaS = lerp(kSoftMin, kSoftMax, smoothstep(1.0f, 3.0f, sMin)) * uSoftnessScale;
    float s2 = sigmaS * sigmaS;

    float lamMin = s2 * muMin;
    float lamMax = s2 * muMax;
    float ellRaw = (uStudy == 5.0f || uStudy == 6.0f || uStudy == 8.0f)
        ? ExactMitchellMomentLod(uv, float2(-eMax.y, eMax.x), lamMin + r2)
        : clamp(0.5f * log2(max((lamMin + r2) / rEff2, 1.0f)), 0.0f, uMaxLod);
    float ell0 = floor(ellRaw);
    plan.effLod = (uStudy == 5.0f || uStudy == 6.0f || uStudy == 8.0f) ? ellRaw : min(ell0 + TrilinearVarianceRemap(ellRaw - ell0), uMaxLod);

    float oldRaw = clamp(0.5f * log2(max((lamMin + r2) / rEff2, 1.0f)), 0.0f, uMaxLod);
    float mipScale = exp2(uStudy == 6.0f ? oldRaw : ellRaw);
    float vIso = max(lamMin, proxy);
    if (uStudy == 5.0f) vIso = MitchellMipMoment(uv, ellRaw, float2(-eMax.y, eMax.x));
    if (uStudy == 7.0f || uStudy == 8.0f)
        vIso = TrilinearMitchellMoment(uv, plan.effLod, eMax);
    float targetMajor = (uStudy == 7.0f || uStudy == 8.0f) ? lamMax + r2 : lamMax;
    float var1D = max(targetMajor - vIso, 0.0f) / (mipScale * mipScale);

    plan.var1D = var1D;
    plan.stepUv = eMax * (mipScale * uInvTexelDims);

    if (var1D > kTauV) {
        float sigma1D = min(sqrt(var1D), kSigmaMax1D);
        float w1 = exp(-0.5f / (sigma1D * sigma1D));
        float w2 = w1 * w1 * w1 * w1;
        float w12 = w1 + w2;
        plan.w12 = w12;
        plan.off12 = 1.0f + w2 / max(w12, 1e-6f);
        plan.wide = (sigma1D > kTau3Tap);
        plan.w3 = plan.wide ? (w2 * w2 * w1) : 0.0f;
    }
    return plan;
}

// Reuses the exact EwaPlan across paired texture-space color and alpha maps (I_color, I_alpha).
float4 SampleEwaWithPlan(Texture2D<float4> tex, SamplerState linearSamp, float2 uv, EwaPlan plan) {
    if (plan.useBilinFast) {
        return tex.SampleLevel(linearSamp, clamp(uv, plan.lo, plan.hi), 0.0f);
    }
    if (plan.var1D <= kTauV) {
        return tex.SampleLevel(linearSamp, clamp(uv, plan.lo, plan.hi), plan.effLod);
    }

    float4 acc = tex.SampleLevel(linearSamp, clamp(uv, plan.lo, plan.hi), plan.effLod);
    float wSum = 1.0f;

    float2 tp12 = clamp(uv + plan.stepUv * plan.off12, plan.lo, plan.hi);
    float2 tn12 = clamp(uv - plan.stepUv * plan.off12, plan.lo, plan.hi);
    acc += (tex.SampleLevel(linearSamp, tp12, plan.effLod)
          + tex.SampleLevel(linearSamp, tn12, plan.effLod)) * plan.w12;
    wSum += 2.0f * plan.w12;

    if (plan.wide) {
        float2 tp3 = clamp(uv + plan.stepUv * 3.0f, plan.lo, plan.hi);
        float2 tn3 = clamp(uv - plan.stepUv * 3.0f, plan.lo, plan.hi);
        acc += (tex.SampleLevel(linearSamp, tp3, plan.effLod)
              + tex.SampleLevel(linearSamp, tn3, plan.effLod)) * plan.w3;
        wSum += 2.0f * plan.w3;
    }
    return acc / max(wSum, 1e-6f);
}
