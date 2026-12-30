// CESAA Reference Shader — Pass 2B Jittered Replay & Pass 2C Sparse RGSS Resolve (SM 6.6 / HLSL)
// Released under the MIT License (see ../LICENSE).
//
// Canonical 4-tap RGSS subpixel offsets in raster pixel coordinates (+x right, +y down):
//   k = 0: (+1/8, +3/8)
//   k = 1: (-3/8, +1/8)
//   k = 2: (+3/8, -1/8)
//   k = 3: (-1/8, -3/8)
//
// During Pass 2B, visible drawables replay under hardware stencil == 1:
//   - Assuming Y-up NDC (D3D12 / OpenGL / wgpu), vertex clip positions shift by
//     delta_ndc = (+2 * delta_k.x / W_vp, -2 * delta_k.y / H_vp).
//     (In default Y-down Vulkan NDC without a negative-height viewport flip, negate Y to +2 * delta_k.y / H_vp.)
//   - Fragment texture derivatives remain native-sized (quad-space ddx/ddy unchanged).
//   - Pass 2B reuses the shared Mitchell-Netravali premultiplied mipmap pyramid via a single
//     hardware 8x anisotropic sample at uLodBiasDelta = -1.0 (avoiding 4x software EWA cost
//     while keeping thin strokes sharp), pairing with the 1x screen-space R8_UNORM clip-mask
//     atlas (triangular_mask.hlsl) at negative subpixel offset.

cbuffer SparseRgssParams : register(b0) {
    float2 uJitterNdc;       // (+2 * delta_k.x / W_vp, -2 * delta_k.y / H_vp)
    float  uLodBiasDelta;    // -1.0f = log2(1/2)
    uint   uFlags;
    float2 uWindowOriginPx;  // Crop origin in full viewport pixels
    float2 uMaskJitterUv;    // (-delta_k.x / W_vp, -delta_k.y / H_vp) in viewport-normalized UV prior to atlas remapping
    float2 uJitterPx;        // (delta_k.x, delta_k.y)
    float2 _pad0;
};

struct VsIn {
    float2 position : POSITION;
    float2 uv       : TEXCOORD0;
};

struct VsOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

cbuffer DrawParams : register(b1) {
    float4x4 uModelToClip;
    float4   uInstancedJitterNdc[4]; // .xy = (+2*delta_k.x/W_vp, -2*delta_k.y/H_vp) for single-draw 4-instance Cropped Array
};

VsOut VsSparseRgss(VsIn input) {
    VsOut o;
    o.pos = mul(uModelToClip, float4(input.position, 0.0f, 1.0f));
    if ((uFlags & 1u) != 0u) {
        o.pos.x += uJitterNdc.x * o.pos.w;
        o.pos.y += uJitterNdc.y * o.pos.w;
    }
    o.uv = float2(input.uv.x, 1.0f - input.uv.y);
    return o;
}

struct VsOutInstanced {
    float4 pos     : SV_Position;
    float2 uv      : TEXCOORD0;
    uint   rtSlice : SV_RenderTargetArrayIndex;
};

// Optional single-draw instanced variant targeting the W_c x H_c x 4 cropped array
// to eliminate 4x per-pass CPU draw-call replay overhead.
VsOutInstanced VsSparseRgssInstanced(VsIn input, uint instanceId : SV_InstanceID) {
    VsOutInstanced o;
    o.pos = mul(uModelToClip, float4(input.position, 0.0f, 1.0f));
    float2 jit = uInstancedJitterNdc[instanceId & 3u].xy;
    o.pos.x += jit.x * o.pos.w;
    o.pos.y += jit.y * o.pos.w;
    o.uv = float2(input.uv.x, 1.0f - input.uv.y);
    o.rtSlice = instanceId & 3u;
    return o;
}

// Pass 2C Resolve (Full-Size single accumulation buffer with blend weight 0.25 per tap, or Cropped 4-tap Array).
// Note: Pass 2B uses hardware 8x anisotropic sampling (sPass2Aniso8x) at uLodBiasDelta = -1.0 rather than
// re-evaluating Calibrated-EWA per tap (1 hardware fetch per tap vs. multi-tap software EWA).
SamplerState           sPass2Aniso8x : register(s0); // D3D12_FILTER_ANISOTROPIC, MaxAnisotropy = 8
Texture2D<float4>      tAccumFull    : register(t0);
Texture2DArray<float4> tTapArray     : register(t1);

// Full-Size mode executes under hardware stencil == 1: copy weighted sparse average back to working buffer.
float4 PsSparseResolveFull(float4 svPos : SV_Position) : SV_Target0 {
    return tAccumFull.Load(int3(int2(svPos.xy), 0));
}

// Cropped 4-Tap Array mode executes under hardware stencil == 1 inside the tile-aligned actor bounding box:
float4 PsSparseResolveCropped(float4 svPos : SV_Position) : SV_Target0 {
    int2 localPx = int2(svPos.xy) - int2(uWindowOriginPx);
    float4 s0 = tTapArray.Load(int4(localPx, 0, 0));
    float4 s1 = tTapArray.Load(int4(localPx, 1, 0));
    float4 s2 = tTapArray.Load(int4(localPx, 2, 0));
    float4 s3 = tTapArray.Load(int4(localPx, 3, 0));
    return 0.25f * (s0 + s1 + s2 + s3);
}

// Single-Pass 4x MSAA Cropped Mode (HDR RGBA16F working target):
//   - Cropped 4x MSAA RGBA16F color target is cleared to sentinel (-1, -1, -1, -1).
//   - Draw 0 inside the same MSAA pass emits clear/backdrop seed under stencil == 1.
//   - Visible meshes replay ONCE using sample-rate interpolation (SV_SampleIndex / sample)
//     at native centroids with uLodBiasDelta = -1.0 and 8x anisotropic filtering.
cbuffer SparseMsaaSeedParams : register(b2) {
    int2   uMsaaCropOriginPx;
    int2   _padMsaa;
    float4 uMsaaClearColor;
};

struct VsOutMsaa {
    float4 pos : SV_Position;
    sample float2 uv : TEXCOORD0;
};

VsOutMsaa VsSparseMsaa(VsIn input) {
    VsOutMsaa o;
    o.pos = mul(uModelToClip, float4(input.position, 0.0f, 1.0f));
    o.uv = float2(input.uv.x, 1.0f - input.uv.y);
    return o;
}

float4 PsSparseMsaaSeedClear() : SV_Target0 {
    return uMsaaClearColor;
}

Texture2D<float4>   tWorkingColor   : register(t2);
Texture2DMS<float4> tCropMsaaColor  : register(t3);

// FusedResolve: combines 4-sample MSAA resolve directly into the working-to-output Resolve pass.
// Sample 0 sentinel alpha (s0.a < -0.5) identifies untouched stencil == 0 pixels without binding MSAA stencil.
float4 PsSparseMsaaFusedResolve(float4 svPos : SV_Position) : SV_Target0 {
    int2 px = int2(svPos.xy);
    int2 cropPx = px - uMsaaCropOriginPx;
    uint w, h, samples;
    tCropMsaaColor.GetDimensions(w, h, samples);
    if (cropPx.x >= 0 && cropPx.y >= 0 && cropPx.x < int(w) && cropPx.y < int(h)) {
        float4 s0 = tCropMsaaColor.Load(cropPx, 0);
        if (s0.a >= -0.5f) {
            float4 s1 = tCropMsaaColor.Load(cropPx, 1);
            float4 s2 = tCropMsaaColor.Load(cropPx, 2);
            float4 s3 = tCropMsaaColor.Load(cropPx, 3);
            return 0.25f * (s0 + s1 + s2 + s3);
        }
    }
    return tWorkingColor.Load(int3(px, 0));
}
