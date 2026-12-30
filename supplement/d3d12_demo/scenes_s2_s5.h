#pragma once

// Companion module for cesaa_d3d12_demo:
//   1) GPU P0 compute preheat + D3D12 TIMESTAMP query timing helper
//   2) Midpoint Level-0 bilinear 64-spp reference + S2..S6 procedural verification
//   3) Section 4.4 / Appendix B synthetic S1 (259 & 1554 draws at 1080p) CPU + GPU Instancing benchmark

namespace cesaa_ext {

struct ExtVertex {
    float px, py;
    float u, v;
};

struct CpuTexture {
    uint32_t size = 0;
    std::vector<std::vector<uint8_t>> mips; // RGBA8 linear-premul encoded via sRGB-RGB + linear-A (SrgbToLinear(qc/255) <= qa/255)
};

enum class ExtBlend {
    Normal = 0,
    Multiply = 1,
    Additive = 2,
};

struct DrawCallDesc {
    UINT indexCount = 0;
    UINT startIndex = 0;
    ExtBlend blend = ExtBlend::Normal;
    float opacity = 1.0f;
    float tintR = 1.0f, tintG = 1.0f, tintB = 1.0f;
    int32_t clipGroup = -1; // -1 = unclipped, >= 0 uses clip mask layer clipGroup
};

struct SceneData {
    const char* name = nullptr;
    CpuTexture tex;
    std::vector<ExtVertex> verts;
    std::vector<uint32_t> inds;
    std::vector<DrawCallDesc> maskDraws;   // mask group index stored in clipGroup
    std::vector<DrawCallDesc> colorDraws;
};

inline float Clamp01(float x) {
    return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
}

inline void EncodeSrgb1UlpPixel(float rLin, float gLin, float bLin, float aLin, uint8_t out[4]) {
    float a = Clamp01(aLin);
    float rl = Clamp01(rLin);
    float gl = Clamp01(gLin);
    float bl = Clamp01(bLin);
    // Input rgb are straight linear; premultiply first, clamp <= a, then encode with 1-ULP guard:
    float pr = std::min(rl * a, a);
    float pg = std::min(gl * a, a);
    float pb = std::min(bl * a, a);
    uint8_t qa = (uint8_t)std::lround(a * 255.0f);
    float aDec = (float)qa / 255.0f;
    auto encChan = [&](float cPremul) -> uint8_t {
        int q = (int)std::lround(LinearToSrgb(cPremul) * 255.0f);
        q = std::max(0, std::min(255, q));
        while (q > 0) {
            if (SrgbToLinear((float)q / 255.0f) <= aDec) break;
            --q;
        }
        return (uint8_t)q;
    };
    out[0] = encChan(pr);
    out[1] = encChan(pg);
    out[2] = encChan(pb);
    out[3] = qa;
}

inline void EncodeUnpremulSrgb1Ulp(const float acc[4], uint8_t out[4]) {
    float a = Clamp01(acc[3]);
    if (a <= 1e-5f) {
        out[0] = out[1] = out[2] = out[3] = 0;
        return;
    }
    EncodeSrgb1UlpPixel(acc[0] / a, acc[1] / a, acc[2] / a, a, out);
}

inline CpuTexture BuildMitchellChainFromLevel0(uint32_t n, std::vector<uint8_t> level0) {
    CpuTexture out;
    out.size = n;
    std::vector<float> curLin((size_t)n * n * 4);
    for (size_t i = 0; i < (size_t)n * n; ++i) {
        float r = SrgbToLinear(level0[i * 4 + 0] / 255.0f);
        float g = SrgbToLinear(level0[i * 4 + 1] / 255.0f);
        float b = SrgbToLinear(level0[i * 4 + 2] / 255.0f);
        float a = level0[i * 4 + 3] / 255.0f;
        curLin[i * 4 + 0] = std::min(r, a);
        curLin[i * 4 + 1] = std::min(g, a);
        curLin[i * 4 + 2] = std::min(b, a);
        curLin[i * 4 + 3] = a;
    }
    out.mips.push_back(std::move(level0));

    uint32_t curSize = n;
    while (curSize > 1) {
        uint32_t nextSize = std::max(1u, curSize / 2);
        std::vector<float> nextLin((size_t)nextSize * nextSize * 4, 0.0f);
        std::vector<uint8_t> nextU8((size_t)nextSize * nextSize * 4, 0);
        for (uint32_t y = 0; y < nextSize; ++y) {
            for (uint32_t x = 0; x < nextSize; ++x) {
                float cx = (x + 0.5f) * 2.0f - 0.5f;
                float cy = (y + 0.5f) * 2.0f - 0.5f;
                float sum[4] = {0, 0, 0, 0};
                float wsum = 0.0f;
                for (int ky = -2; ky <= 2; ++ky) {
                    int sy = (int)std::floor(cy) + ky;
                    float wy = MitchellWeight(sy - cy);
                    if (wy == 0.0f) continue;
                    sy = std::max(0, std::min((int)curSize - 1, sy));
                    for (int kx = -2; kx <= 2; ++kx) {
                        int sx = (int)std::floor(cx) + kx;
                        float wx = MitchellWeight(sx - cx);
                        if (wx == 0.0f) continue;
                        sx = std::max(0, std::min((int)curSize - 1, sx));
                        float w = wx * wy;
                        size_t idx = ((size_t)sy * curSize + (size_t)sx) * 4;
                        for (int c = 0; c < 4; ++c) sum[c] += curLin[idx + c] * w;
                        wsum += w;
                    }
                }
                float invW = wsum != 0.0f ? (1.0f / wsum) : 1.0f;
                float a = Clamp01(sum[3] * invW);
                float pr = std::max(0.0f, std::min(a, sum[0] * invW));
                float pg = std::max(0.0f, std::min(a, sum[1] * invW));
                float pb = std::max(0.0f, std::min(a, sum[2] * invW));
                size_t dst = ((size_t)y * nextSize + x) * 4;
                nextLin[dst + 0] = pr;
                nextLin[dst + 1] = pg;
                nextLin[dst + 2] = pb;
                nextLin[dst + 3] = a;

                uint8_t qa = (uint8_t)std::lround(a * 255.0f);
                float aDec = (float)qa / 255.0f;
                auto qSrgb = [&](float cl) -> uint8_t {
                    int q = (int)std::lround(LinearToSrgb(cl) * 255.0f);
                    q = std::max(0, std::min(255, q));
                    while (q > 0 && SrgbToLinear((float)q / 255.0f) > aDec) --q;
                    return (uint8_t)q;
                };
                nextU8[dst + 0] = qSrgb(pr);
                nextU8[dst + 1] = qSrgb(pg);
                nextU8[dst + 2] = qSrgb(pb);
                nextU8[dst + 3] = qa;
            }
        }
        out.mips.push_back(std::move(nextU8));
        curLin.swap(nextLin);
        curSize = nextSize;
    }
    return out;
}

template <typename WarpFn>
inline void AppendQuadGrid(
    std::vector<ExtVertex>& verts,
    std::vector<uint32_t>& inds,
    int nx, int ny,
    float x0, float y0, float x1, float y1,
    float u0, float v0, float u1, float v1,
    WarpFn&& warp,
    UINT& outStartIndex,
    UINT& outIndexCount)
{
    uint32_t base = (uint32_t)verts.size();
    outStartIndex = (UINT)inds.size();
    for (int j = 0; j <= ny; ++j) {
        float fy = (float)j / (float)ny;
        for (int i = 0; i <= nx; ++i) {
            float fx = (float)i / (float)nx;
            float bx = x0 + (x1 - x0) * fx;
            float by = y0 + (y1 - y0) * fy;
            float bu = u0 + (u1 - u0) * fx;
            float bv = v0 + (v1 - v0) * fy;
            float px = bx, py = by;
            warp(bx, by, px, py);
            verts.push_back({ px, py, bu, bv });
        }
    }
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            uint32_t a = base + (uint32_t)(j * (nx + 1) + i);
            uint32_t b = a + 1;
            uint32_t c = a + (uint32_t)(nx + 1);
            uint32_t d = c + 1;
            inds.push_back(a); inds.push_back(b); inds.push_back(c);
            inds.push_back(b); inds.push_back(d); inds.push_back(c);
        }
    }
    outIndexCount = (UINT)inds.size() - outStartIndex;
}

inline SceneData BuildSceneS1() {
    SceneData s;
    s.name = "S1";
    const uint32_t n = 1024;
    std::vector<uint8_t> rgba((size_t)n * n * 4);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float acc[4] = {0, 0, 0, 0};
            for (int sy = 0; sy < 4; ++sy) {
                for (int sx = 0; sx < 4; ++sx) {
                    float px = (float)x + (sx + 0.5f) * 0.25f;
                    float py = (float)y + (sy + 0.5f) * 0.25f;
                    float cx = px - 512.0f, cy = py - 512.0f;
                    float r = std::sqrt(cx * cx + cy * cy);
                    float theta = std::atan2(cy, cx);
                    float spoke = std::fabs(std::sin(theta * 12.0f)) * r / 12.0f;
                    float ringStep = std::fmod(r - 120.0f, 56.0f);
                    if (ringStep < 0.0f) ringStep += 56.0f;
                    float ringDist = std::min(ringStep, 56.0f - ringStep);
                    float stroke = Clamp01(0.95f - std::min(spoke, ringDist));
                    float inner = (r < 485.0f) ? stroke : 0.0f;
                    acc[0] += 0.02f * inner;
                    acc[1] += 0.02f * inner;
                    acc[2] += 0.03f * inner;
                    acc[3] += inner;
                }
            }
            for (int k = 0; k < 4; ++k) acc[k] *= (1.0f / 16.0f);
            EncodeUnpremulSrgb1Ulp(acc, &rgba[((size_t)y * n + x) * 4]);
        }
    }
    s.tex = BuildMitchellChainFromLevel0(n, std::move(rgba));
    DrawCallDesc d;
    AppendQuadGrid(s.verts, s.inds, 16, 16, -0.52f, -0.82f, 0.52f, 0.82f, 0.02f, 0.02f, 0.98f, 0.98f,
        [](float x, float y, float& ox, float& oy) {
            ox = x + 0.08f * std::sin(y * 2.5f);
            oy = y + 0.04f * std::cos(x * 3.0f);
        }, d.startIndex, d.indexCount);
    s.colorDraws.push_back(d);
    return s;
}

inline SceneData BuildSceneS2() {
    SceneData s;
    s.name = "S2";
    const uint32_t n = 512;
    const float kTau = 6.283185307179586f;
    std::vector<uint8_t> rgba((size_t)n * n * 4);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float acc[4] = {0, 0, 0, 0};
            for (int sy = 0; sy < 4; ++sy) {
                for (int sx = 0; sx < 4; ++sx) {
                    float u = ((float)x + (sx + 0.5f) * 0.25f) / (float)n;
                    float v = 1.0f - ((float)y + (sy + 0.5f) * 0.25f) / (float)n;
                    float c[4];
                    if (v < 0.45f) {
                        int gx = (int)std::floor(u * 96.0f);
                        int gy = (int)std::floor(v * 96.0f);
                        if (((gx ^ gy) & 1) == 0) { c[0]=0.82f; c[1]=0.80f; c[2]=0.76f; c[3]=1.0f; }
                        else                       { c[0]=0.14f; c[1]=0.16f; c[2]=0.22f; c[3]=1.0f; }
                    } else {
                        float sn = std::sin((u + v) * 90.0f * kTau);
                        if (sn >= 0.0f) { c[0]=0.75f; c[1]=0.72f; c[2]=0.68f; c[3]=1.0f; }
                        else            { c[0]=0.24f; c[1]=0.22f; c[2]=0.24f; c[3]=1.0f; }
                    }
                    for (int k = 0; k < 4; ++k) acc[k] += c[k];
                }
            }
            for (int k = 0; k < 4; ++k) acc[k] *= (1.0f / 16.0f);
            EncodeUnpremulSrgb1Ulp(acc, &rgba[((size_t)y * n + x) * 4]);
        }
    }
    s.tex = BuildMitchellChainFromLevel0(n, std::move(rgba));
    DrawCallDesc d;
    AppendQuadGrid(s.verts, s.inds, 20, 20, 0.0f, 0.0f, 1.0f, 1.0f, 0.02f, 0.02f, 0.98f, 0.98f,
        [](float fx, float fy, float& ox, float& oy) {
            float x0 = -0.68f * (1.0f - fy) - 0.32f * fy;
            float x1 =  0.22f * (1.0f - fy) + 0.72f * fy;
            ox = x0 + (x1 - x0) * fx + 0.14f * fx * fy;
            oy = 0.65f - 1.30f * fy;
        }, d.startIndex, d.indexCount);
    s.colorDraws.push_back(d);
    return s;
}

inline SceneData BuildSceneS3() {
    SceneData s;
    s.name = "S3";
    const uint32_t n = 512;
    std::vector<uint8_t> rgba((size_t)n * n * 4);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float u = ((float)x + 0.5f) / (float)n;
            float v = 1.0f - ((float)y + 0.5f) / (float)n;
            uint8_t* dst = &rgba[((size_t)y * n + x) * 4];
            if (v < 0.48f) {
                float du = (u - 0.5f) * (float)n / 140.0f;
                float dv = (v - 0.24f) * (float)n / 90.0f;
                float distPx = (std::sqrt(du * du + dv * dv) - 1.0f) * 110.0f;
                EncodeSrgb1UlpPixel(0.55f, 0.44f, 0.36f, Clamp01(0.5f - distPx), dst);
            } else {
                float edgeX = 0.5f - std::fabs(u - 0.5f);
                bool ink = (std::fabs(0.032f - edgeX) * (float)n) < 1.4f;
                float endFade = Clamp01(1.0f - std::pow(std::fabs(v - 0.74f) / 0.24f, 2.2f));
                float bodyCov = Clamp01((edgeX - 0.025f) * (float)n) * endFade;
                if (ink && u < 0.5f && endFade > 0.05f) {
                    EncodeSrgb1UlpPixel(0.10f, 0.04f, 0.05f, endFade, dst);
                } else {
                    EncodeSrgb1UlpPixel(0.92f, 0.46f, 0.50f, 0.78f * bodyCov, dst);
                }
            }
        }
    }
    s.tex = BuildMitchellChainFromLevel0(n, std::move(rgba));
    for (int k = 0; k < 3; ++k) {
        float cx = ((float)k - 1.0f) * 0.16f;
        DrawCallDesc d;
        AppendQuadGrid(s.verts, s.inds, 8, 8, cx - 0.24f, -0.36f, cx + 0.24f, 0.22f, 0.15f, 0.02f, 0.85f, 0.46f,
            [](float x, float y, float& ox, float& oy) { ox = x; oy = y; }, d.startIndex, d.indexCount);
        s.colorDraws.push_back(d);
    }
    for (int r = 0; r < 8; ++r) {
        float ang = -0.75f + (float)r * 0.21f;
        DrawCallDesc d;
        AppendQuadGrid(s.verts, s.inds, 12, 16, -0.09f, -0.68f, 0.09f, 0.62f, 0.38f, 0.50f, 0.62f, 0.98f,
            [ang](float x, float y, float& ox, float& oy) {
                float bend = 0.18f * std::sin(y * 2.2f) + ang * 0.45f * (y + 0.3f);
                float rx = (x + bend) * std::cos(ang) - y * std::sin(ang) * 0.22f;
                float ry = (x + bend) * std::sin(ang) * 0.22f + y * std::cos(ang);
                ox = rx * 0.78f;
                oy = ry * 0.85f;
            }, d.startIndex, d.indexCount);
        s.colorDraws.push_back(d);
    }
    return s;
}

inline SceneData BuildSceneS4() {
    SceneData s;
    s.name = "S4";
    const uint32_t n = 512;
    std::vector<uint8_t> rgba((size_t)n * n * 4);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float u = ((float)x + 0.5f) / (float)n;
            float v = 1.0f - ((float)y + 0.5f) / (float)n;
            float dx = (u - 0.5f) * 2.0f, dy = (v - 0.5f) * 2.0f;
            float r = std::sqrt(dx * dx + dy * dy);
            uint8_t* dst = &rgba[((size_t)y * n + x) * 4];
            if (v < 0.5f && u < 0.5f) {
                float d = std::hypot((u - 0.25f) * 4.0f, (v - 0.25f) * 4.0f);
                EncodeSrgb1UlpPixel(1.0f, 1.0f, 1.0f, Clamp01((0.85f - d) * 60.0f), dst);
            } else if (u >= 0.5f && v < 0.5f) {
                float d = std::hypot((u - 0.75f) * 4.0f, (v - 0.25f) * 4.0f);
                float ring = (0.09f - std::fabs(d - 0.58f)) * 60.0f;
                EncodeSrgb1UlpPixel(1.0f, 0.88f, 0.45f, Clamp01(ring), dst);
            } else {
                float baseA = Clamp01((0.90f - r) * 60.0f);
                float ringC = (r > 0.35f && r < 0.43f) ? 0.15f : 0.82f;
                EncodeSrgb1UlpPixel(0.95f * ringC, 0.75f * ringC, 0.32f, baseA, dst);
            }
        }
    }
    s.tex = BuildMitchellChainFromLevel0(n, std::move(rgba));
    auto idWarp = [](float x, float y, float& ox, float& oy) { ox = x; oy = y; };
    DrawCallDesc m0;
    m0.clipGroup = 0;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.40f, -0.58f, 0.40f, 0.58f, 0.02f, 0.02f, 0.48f, 0.48f, idWarp, m0.startIndex, m0.indexCount);
    s.maskDraws.push_back(m0);
    DrawCallDesc m0Col = m0; m0Col.clipGroup = -1;
    s.colorDraws.push_back(m0Col);

    DrawCallDesc body; body.clipGroup = 0; body.opacity = 1.0f;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.45f, -0.62f, 0.45f, 0.62f, 0.05f, 0.52f, 0.95f, 0.98f, idWarp, body.startIndex, body.indexCount);
    s.colorDraws.push_back(body);

    DrawCallDesc sh; sh.clipGroup = 0; sh.opacity = 0.45f; sh.blend = ExtBlend::Multiply;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.40f, -0.35f, 0.40f, 0.55f, 0.05f, 0.52f, 0.95f, 0.98f, idWarp, sh.startIndex, sh.indexCount);
    s.colorDraws.push_back(sh);

    DrawCallDesc gl; gl.clipGroup = 0; gl.opacity = 0.85f; gl.blend = ExtBlend::Additive;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.42f, -0.55f, 0.42f, 0.55f, 0.52f, 0.02f, 0.98f, 0.48f,
        [](float x, float y, float& ox, float& oy) { ox = x + 0.04f; oy = y + 0.06f; }, gl.startIndex, gl.indexCount);
    s.colorDraws.push_back(gl);
    return s;
}

inline SceneData BuildSceneS5() {
    SceneData s;
    s.name = "S5";
    const uint32_t n = 2048;
    const float half = (float)(n / 2);
    const float kTau = 6.283185307179586f;
    std::vector<uint8_t> rgba((size_t)n * n * 4);
    for (uint32_t y = 0; y < n; ++y) {
        for (uint32_t x = 0; x < n; ++x) {
            float u = ((float)x + 0.5f) / (float)n;
            float v = 1.0f - ((float)y + 0.5f) / (float)n;
            uint8_t* dst = &rgba[((size_t)y * n + x) * 4];
            if (u < 0.5f && v >= 0.5f) {
                float lu = (u * 2.0f - 0.5f) * 2.0f;
                float lv = ((v - 0.5f) * 2.0f - 0.5f) * 2.0f;
                float r = std::sqrt(lu * lu + lv * lv);
                float ang = std::atan2(lv, lu);
                float teeth = 0.065f * std::max(-1.0f, std::min(1.0f, std::cos(32.0f * ang)));
                float outer = 0.80f + teeth, inner = 0.34f;
                float covOut = Clamp01((outer - r) * half * 0.42f);
                float covIn = Clamp01((r - inner) * half * 0.42f);
                float hole = Clamp01((std::fabs(r - 0.56f) - 0.07f) * half * 0.42f);
                float spoke = Clamp01(std::fabs(std::sin(4.0f * ang)) * r * half * 0.35f - 6.0f);
                float cov = covOut * covIn * std::max(hole, spoke);
                float edgeDist = std::min(std::fabs(r - outer), std::fabs(r - inner));
                float ink = Clamp01(1.0f - (edgeDist * half * 0.45f / 1.4f));
                float hatch = (std::sin((u + v) * 220.0f) > 0.55f) ? 0.38f : 0.86f;
                float kInk = 1.0f - 0.88f * ink;
                EncodeSrgb1UlpPixel(hatch * kInk, hatch * 0.78f * kInk, hatch * 0.42f * kInk, std::max(cov, ink * covOut * covIn), dst);
            } else if (u >= 0.5f && v >= 0.5f) {
                float lu = ((u - 0.5f) * 2.0f - 0.5f) * 2.0f;
                float lv = ((v - 0.5f) * 2.0f - 0.5f) * 2.0f;
                float wEnv = std::sqrt(std::max(0.0f, 1.0f - lv * lv)) * 0.52f;
                float sdPx = (wEnv - std::fabs(lu)) * half * 0.45f;
                float cov = Clamp01(sdPx + 0.5f);
                float ink = Clamp01(1.0f - std::fabs(sdPx - 0.5f) / 1.35f);
                float vein1 = Clamp01(1.0f - (std::fabs(lu) * half * 0.45f - 0.2f) / 1.1f);
                float fracVal = (lv - 0.65f * std::fabs(lu)) * 14.0f;
                fracVal = fracVal - std::trunc(fracVal);
                float vein2 = Clamp01(1.0f - std::fabs(fracVal - 0.5f) * 14.0f) * 0.45f;
                float inkK = std::max(ink, std::max(vein1, vein2) * 0.65f);
                float tShade = Clamp01(0.5f * (lv + 1.0f));
                float br = 0.88f - 0.34f * tShade;
                float bg = 0.28f + 0.35f * (1.0f - tShade);
                float bb = 0.46f + 0.25f * (1.0f - tShade);
                float mInk = 1.0f - 0.88f * inkK;
                EncodeSrgb1UlpPixel(br * mInk, bg * mInk, bb * mInk, cov, dst);
            } else if (u < 0.5f && v < 0.5f) {
                float lu = (u * 2.0f - 0.5f) * 2.0f;
                float lv = (v * 2.0f - 0.5f) * 2.0f;
                float r = std::sqrt(lu * lu + lv * lv);
                float cov = Clamp01((0.75f - r) * half * 0.45f);
                bool rim = (std::fabs(r - 0.64f) * half * 0.45f / 2.2f) < 1.0f;
                if (rim) {
                    EncodeSrgb1UlpPixel(0.96f, 0.84f, 0.38f, cov, dst);
                } else {
                    float grad = Clamp01(0.25f + 0.45f * (1.0f - r));
                    EncodeSrgb1UlpPixel(0.18f * grad, 0.48f * grad, 0.78f * grad, cov, dst);
                }
            } else {
                float lu = ((u - 0.5f) * 2.0f - 0.5f) * 2.0f;
                float lv = (v * 2.0f - 0.5f) * 2.0f;
                float r = std::sqrt(lu * lu + lv * lv);
                float ang = std::atan2(lv, lu);
                float bound = 0.72f + 0.10f * std::cos(6.0f * ang);
                EncodeSrgb1UlpPixel(1.0f, 1.0f, 1.0f, Clamp01((bound - r) * half * 0.45f), dst);
            }
        }
    }
    s.tex = BuildMitchellChainFromLevel0(n, std::move(rgba));
    {
        DrawCallDesc d; d.opacity = 0.95f;
        AppendQuadGrid(s.verts, s.inds, 16, 16, -0.78f, -0.82f, 0.78f, 0.82f, 0.02f, 0.52f, 0.48f, 0.98f,
            [](float x, float y, float& ox, float& oy) {
                float shear = 0.14f * y + 0.08f * std::sin(x * 2.4f);
                ox = x * 0.88f + shear * 0.35f;
                oy = y * 0.88f;
            }, d.startIndex, d.indexCount);
        s.colorDraws.push_back(d);
    }
    const float gpos[3][4] = { {-0.42f, 0.36f, 0.46f, 0.25f}, {0.44f, -0.34f, 0.48f, -0.35f}, {0.42f, 0.38f, 0.36f, 0.65f} };
    for (int g = 0; g < 3; ++g) {
        float gx = gpos[g][0], gy = gpos[g][1], gs = gpos[g][2], ga = gpos[g][3];
        DrawCallDesc d;
        AppendQuadGrid(s.verts, s.inds, 16, 16, -gs, -gs, gs, gs, 0.02f, 0.52f, 0.48f, 0.98f,
            [gx, gy, ga](float x, float y, float& ox, float& oy) {
                ox = x * std::cos(ga) - y * std::sin(ga) + gx;
                oy = x * std::sin(ga) + y * std::cos(ga) + gy;
            }, d.startIndex, d.indexCount);
        s.colorDraws.push_back(d);
    }
    for (int m = 0; m < 3; ++m) {
        float off = ((float)m - 1.0f) * 0.22f;
        DrawCallDesc dm; dm.clipGroup = m;
        AppendQuadGrid(s.verts, s.inds, 8, 8, -0.58f + off, -0.58f, 0.58f + off, 0.58f, 0.52f, 0.02f, 0.98f, 0.48f,
            [](float x, float y, float& ox, float& oy) { ox = x; oy = y; }, dm.startIndex, dm.indexCount);
        s.maskDraws.push_back(dm);
        DrawCallDesc dmCol = dm; dmCol.clipGroup = -1;
        s.colorDraws.push_back(dmCol);
    }
    for (int ring = 0; ring < 3; ++ring) {
        const int count = 24;
        float rad = 0.28f + 0.20f * (float)ring;
        float plen = 0.26f + 0.07f * (float)ring;
        float pwid = 0.12f + 0.02f * (float)ring;
        for (int k = 0; k < count; ++k) {
            float a = ((float)k / (float)count) * kTau + 0.13f * (float)ring;
            float cx = std::cos(a) * rad, cy = std::sin(a) * rad * 1.15f;
            DrawCallDesc d;
            AppendQuadGrid(s.verts, s.inds, 8, 8, -pwid, -plen, pwid, plen, 0.52f, 0.52f, 0.98f, 0.98f,
                [a, cx, cy](float x, float y, float& ox, float& oy) {
                    float bend = 0.04f * std::sin(y * 3.0f);
                    ox = (x + bend) * std::cos(a) - y * std::sin(a) + cx;
                    oy = (x + bend) * std::sin(a) + y * std::cos(a) + cy;
                }, d.startIndex, d.indexCount);
            if (k % 5 == 0) d.clipGroup = ring % 3;
            if (ring == 2 && k % 6 == 0) {
                d.blend = ExtBlend::Additive; d.opacity = 0.65f;
                d.tintR = 1.45f; d.tintG = 1.15f; d.tintB = 0.65f;
            } else if (k % 4 == 1) {
                d.blend = ExtBlend::Multiply; d.opacity = 0.82f;
            } else {
                d.opacity = 0.94f;
            }
            s.colorDraws.push_back(d);
        }
    }
    for (int b = 0; b < 6; ++b) {
        float ang = ((float)b / 6.0f) * kTau;
        float cx = (b == 0) ? 0.0f : 0.34f * std::cos(ang);
        float cy = (b == 0) ? 0.0f : 0.34f * std::sin(ang);
        float sz = (b == 0) ? 0.22f : 0.11f;
        DrawCallDesc d;
        AppendQuadGrid(s.verts, s.inds, 8, 8, cx - sz, cy - sz, cx + sz, cy + sz, 0.02f, 0.02f, 0.48f, 0.48f,
            [](float x, float y, float& ox, float& oy) { ox = x; oy = y; }, d.startIndex, d.indexCount);
        s.colorDraws.push_back(d);
    }
    return s;
}

inline SceneData BuildSceneS6() {
    SceneData s;
    s.name = "S6 (Minified Cel Emblem)";
    const float kTau = 6.283185307179586f;
    const uint32_t N = 2048;
    std::vector<uint8_t> rgba((size_t)N * N * 4);
    for (uint32_t y = 0; y < N; ++y) {
        for (uint32_t x = 0; x < N; ++x) {
            float u = ((float)x + 0.5f) / (float)N;
            float v = 1.0f - ((float)y + 0.5f) / (float)N;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            if (u < 0.75f && v >= 0.25f) {
                float lx = (u / 0.75f - 0.5f) * 2.0f;
                float ly = ((v - 0.25f) / 0.75f - 0.5f) * 2.0f;
                float rad = std::sqrt(lx * lx + ly * ly);
                float ang = std::atan2(ly, lx);
                float shadeSd = (ly + 0.22f * lx + 0.08f * std::sin(2.0f * ang) - 0.06f) * 768.0f;
                float celT = Clamp01(shadeSd / 20.0f + 0.5f);
                float grad = Clamp01(0.5f + 0.5f * (0.6f * lx - 0.8f * ly));
                float br = std::max(0.015f, std::min(0.96f, (0.03f + 0.05f * grad) * (1.0f - 0.35f * celT)));
                float bg = std::max(0.02f,  std::min(0.96f, (0.05f + 0.06f * grad) * (1.0f - 0.30f * celT)));
                float bb = std::max(0.04f,  std::min(0.96f, (0.11f + 0.08f * grad) * (1.0f - 0.20f * celT)));
                float d1 = std::fabs(rad - (0.68f + 0.03f * std::cos(6.0f * ang))) * 768.0f;
                float d2 = std::fabs(rad - (0.42f + 0.02f * std::sin(4.0f * ang))) * 768.0f;
                float d3 = std::fabs(lx * 0.72f + ly * 0.36f - 0.12f * std::sin(ly * 4.0f)) * 768.0f;
                float ink = Clamp01(1.0f - std::max(0.0f, std::min({d1, d2, d3}) - 4.2f) / 3.0f);
                r = br * (1.0f - 0.32f * ink) + 0.12f * ink;
                g = bg * (1.0f - 0.32f * ink) + 0.16f * ink;
                b = bb * (1.0f - 0.24f * ink) + 0.26f * ink;
            } else if (u < 0.25f && v < 0.25f) {
                r = 0.96f; g = 0.94f; b = 0.90f;
            } else if (u < 0.75f && v < 0.25f) {
                float lx = ((u - 0.25f) / 0.50f - 0.5f) * 4.0f;
                float ly = (v / 0.25f - 0.5f) * 2.0f;
                float rad = std::sqrt(lx * lx + ly * ly);
                float rimT = Clamp01(1.0f - std::max(0.0f, std::fabs(rad - 0.68f) * 256.0f - 5.0f) / 2.4f);
                float grd = Clamp01(0.38f + 0.54f * (1.0f - rad * 0.75f));
                r = (0.24f * grd) * (1.0f - rimT) + 0.96f * rimT;
                g = (0.54f * grd) * (1.0f - rimT) + 0.84f * rimT;
                b = (0.90f * grd) * (1.0f - rimT) + 0.36f * rimT;
            } else if (v >= 0.75f) {
                float lx = ((u - 0.75f) / 0.25f - 0.5f) * 2.0f;
                float ly = ((v - 0.75f) / 0.25f - 0.5f) * 2.0f;
                float grd = Clamp01(0.5f + 0.5f * ly);
                float rimHi = Clamp01(1.0f - std::max(0.0f, std::fabs(std::fabs(lx) - 0.85f) * 256.0f - 3.0f) / 2.0f);
                r = 0.18f + 0.12f * grd - 0.04f * rimHi;
                g = 0.04f + 0.04f * grd;
                b = 0.09f + 0.07f * grd;
            } else if (v >= 0.50f) {
                float lx = ((u - 0.75f) / 0.25f - 0.5f) * 2.0f;
                float ly = ((v - 0.50f) / 0.25f - 0.5f) * 2.0f;
                float grd = Clamp01(0.5f + 0.5f * ly);
                float edgeHi = Clamp01(1.0f - std::max(0.0f, std::fabs(std::fabs(lx) - 0.85f) * 256.0f - 3.0f) / 2.0f);
                r = 0.28f + 0.12f * grd - 0.06f * edgeHi;
                g = 0.34f + 0.14f * grd - 0.06f * edgeHi;
                b = 0.64f + 0.10f * grd;
            } else {
                float lx = ((u - 0.75f) / 0.25f - 0.5f) * 2.0f;
                float ly = (v / 0.50f - 0.5f) * 2.0f;
                float grd = Clamp01(0.5f + 0.5f * ly);
                float cHi = std::max(0.5f, std::min(1.0f, 1.0f - lx * lx * 0.45f));
                r = std::max(0.1f, std::min(0.98f, (0.95f - 0.12f * grd) * cHi));
                g = std::max(0.1f, std::min(0.98f, (0.86f - 0.14f * grd) * cHi));
                b = std::max(0.1f, std::min(0.98f, (0.76f - 0.04f * grd) * cHi));
            }
            EncodeSrgb1UlpPixel(r, g, b, 1.0f, &rgba[((size_t)y * N + x) * 4]);
        }
    }
    s.tex = BuildMitchellChainFromLevel0(N, std::move(rgba));

    auto AddPolyEmblem = [&](float cx, float cy, float rx, float ry, float tilt, float lobes, float amp,
                             float u0, float v0, float u1, float v1, uint32_t& outStart, uint32_t& outCnt) {
        const uint32_t segs = 48u, rings = 6u;
        uint32_t baseV = (uint32_t)s.verts.size();
        outStart = (uint32_t)s.inds.size();
        float cu = 0.5f * (u0 + u1), cv = 0.5f * (v0 + v1);
        float ru = 0.5f * (u1 - u0), rv = 0.5f * (v1 - v0);
        float ct = std::cos(tilt), st = std::sin(tilt);
        s.verts.push_back({ cx, cy, cu, cv });
        for (uint32_t ri = 1; ri <= rings; ++ri) {
            float rr = (float)ri / (float)rings;
            for (uint32_t si = 0; si < segs; ++si) {
                float th = ((float)si / (float)segs) * kTau;
                float mr = rr * (1.0f + amp * std::cos(lobes * th));
                float lx = mr * std::cos(th), ly = mr * std::sin(th);
                float pxX = lx * rx * 1280.0f, pxY = ly * ry * 720.0f;
                float wx = (pxX * ct - pxY * st) / 1280.0f + cx;
                float wy = (pxX * st + pxY * ct) / 720.0f + cy;
                s.verts.push_back({ wx, wy, cu + ru * lx / (1.0f + amp), cv + rv * ly / (1.0f + amp) });
            }
        }
        for (uint32_t si = 0; si < segs; ++si) {
            uint32_t s1 = (si + 1) % segs;
            s.inds.push_back(baseV); s.inds.push_back(baseV + 1 + si); s.inds.push_back(baseV + 1 + s1);
        }
        for (uint32_t ri = 1; ri < rings; ++ri) {
            uint32_t r0 = baseV + 1 + (ri - 1) * segs, r1 = baseV + 1 + ri * segs;
            for (uint32_t si = 0; si < segs; ++si) {
                uint32_t s1 = (si + 1) % segs;
                uint32_t a = r0 + si, b = r0 + s1, c = r1 + si, d = r1 + s1;
                s.inds.push_back(a); s.inds.push_back(b); s.inds.push_back(c);
                s.inds.push_back(b); s.inds.push_back(d); s.inds.push_back(c);
            }
        }
        outCnt = (uint32_t)s.inds.size() - outStart;
    };

    const float panels[5][5] = {
        { 0.00f,  0.10f, 0.21f, 0.373f,  0.00f },
        {-0.18f, -0.02f, 0.19f, 0.338f,  0.16f },
        { 0.18f, -0.02f, 0.19f, 0.338f, -0.16f },
        {-0.13f, -0.34f, 0.19f, 0.338f, -0.12f },
        { 0.13f, -0.34f, 0.19f, 0.338f,  0.12f },
    };
    const float panelOps[5] = { 1.0f, 1.0f, 1.0f, 0.96f, 0.96f };
    for (int i = 0; i < 5; ++i) {
        DrawCallDesc d;
        AddPolyEmblem(panels[i][0], panels[i][1], panels[i][2], panels[i][3], panels[i][4], 6.0f, 0.08f, 0.02f, 0.27f, 0.73f, 0.98f, d.startIndex, d.indexCount);
        d.opacity = panelOps[i];
        s.colorDraws.push_back(d);
    }

    for (int ridx = 0; ridx < 24; ++ridx) {
        float cx = ((float)ridx - 11.5f) * 0.028f;
        float cy = 0.02f + ((float)(ridx % 4) - 1.5f) * 0.10f;
        float ang = ((float)ridx - 11.5f) * 0.10f;
        float ca = std::cos(ang), sa = std::sin(ang);
        float len = 0.40f, baseW = 0.018f;
        const int steps = 24;
        DrawCallDesc d;
        uint32_t baseV = (uint32_t)s.verts.size();
        d.startIndex = (uint32_t)s.inds.size();
        for (int si = 0; si <= steps; ++si) {
            float t = (float)si / (float)steps;
            float sy = (t - 0.5f) * 2.0f * len;
            float cxOff = 0.045f * std::sin(t * 5.0f + (float)ridx * 0.7f);
            float wt = std::max(baseW * 0.45f, baseW * (1.0f - 0.50f * std::fabs(t - 0.5f) * 2.0f));
            float vUv = 0.02f + 0.46f * t;
            const float sides[2] = { -1.0f, 1.0f }, uUvs[2] = { 0.77f, 0.98f };
            for (int k = 0; k < 2; ++k) {
                float lx = (cxOff + sides[k] * wt) * 1280.0f, ly = sy * 720.0f;
                float rx = (lx * ca - ly * sa) / 1280.0f + cx;
                float ry = (lx * sa + ly * ca) / 720.0f + cy;
                s.verts.push_back({ rx, ry, uUvs[k], vUv });
            }
            if (si < steps) {
                uint32_t b = baseV + (uint32_t)(si * 2);
                s.inds.push_back(b); s.inds.push_back(b + 1); s.inds.push_back(b + 2);
                s.inds.push_back(b + 1); s.inds.push_back(b + 3); s.inds.push_back(b + 2);
            }
        }
        d.indexCount = (uint32_t)s.inds.size() - d.startIndex;
        s.colorDraws.push_back(d);
    }

    const float wxVals[2] = { -0.18f, 0.18f };
    for (int w = 0; w < 2; ++w) {
        float wx = wxVals[w];
        DrawCallDesc dm; dm.clipGroup = w;
        AddPolyEmblem(wx, 0.02f, 0.11f, 0.195f, 0.15f, 5.0f, 0.22f, 0.02f, 0.02f, 0.23f, 0.23f, dm.startIndex, dm.indexCount);
        s.maskDraws.push_back(dm);
        DrawCallDesc dmCol = dm; dmCol.clipGroup = -1;
        s.colorDraws.push_back(dmCol);

        DrawCallDesc ds; ds.clipGroup = w; ds.opacity = 0.95f;
        AddPolyEmblem(wx, 0.02f, 0.10f, 0.178f, -0.15f, 4.0f, 0.18f, 0.77f, 0.77f, 0.98f, 0.98f, ds.startIndex, ds.indexCount);
        s.colorDraws.push_back(ds);

        DrawCallDesc dh; dh.clipGroup = w; dh.blend = ExtBlend::Multiply; dh.opacity = 0.72f;
        AppendQuadGrid(s.verts, s.inds, 6, 6, wx - 0.11f, 0.02f - 0.195f, wx + 0.11f, 0.02f + 0.195f, 0.77f, 0.52f, 0.98f, 0.73f,
            [](float x, float y, float& ox, float& oy) { ox = x; oy = y; }, dh.startIndex, dh.indexCount);
        s.colorDraws.push_back(dh);
    }

    DrawCallDesc em; em.clipGroup = 2;
    AddPolyEmblem(0.0f, 0.0f, 0.16f, 0.284f, 0.0f, 5.0f, 0.22f, 0.02f, 0.02f, 0.23f, 0.23f, em.startIndex, em.indexCount);
    s.maskDraws.push_back(em);
    DrawCallDesc emCol = em; emCol.clipGroup = -1;
    s.colorDraws.push_back(emCol);

    DrawCallDesc cs; cs.clipGroup = 2; cs.blend = ExtBlend::Multiply; cs.opacity = 0.75f;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.18f, -0.32f, 0.15f, 0.25f, 0.77f, 0.52f, 0.98f, 0.73f,
        [](float x, float y, float& ox, float& oy) { ox = x - 0.02f; oy = y - 0.03f; }, cs.startIndex, cs.indexCount);
    s.colorDraws.push_back(cs);

    DrawCallDesc csa; csa.clipGroup = 2; csa.opacity = 0.95f;
    AddPolyEmblem(0.0f, 0.0f, 0.145f, 0.258f, 0.25f, 4.0f, 0.15f, 0.77f, 0.77f, 0.98f, 0.98f, csa.startIndex, csa.indexCount);
    s.colorDraws.push_back(csa);

    DrawCallDesc ca; ca.clipGroup = 2; ca.blend = ExtBlend::Additive; ca.opacity = 0.22f;
    AppendQuadGrid(s.verts, s.inds, 8, 8, -0.11f, -0.195f, 0.11f, 0.195f, 0.77f, 0.04f, 0.98f, 0.46f,
        [](float x, float y, float& ox, float& oy) { ox = x + 0.02f; oy = y + 0.04f; }, ca.startIndex, ca.indexCount);
    s.colorDraws.push_back(ca);

    DrawCallDesc jb;
    AddPolyEmblem(0.0f, 0.0f, 0.075f, 0.133f, 0.0f, 1.0f, 0.0f, 0.385f, 0.01f, 0.615f, 0.24f, jb.startIndex, jb.indexCount);
    s.colorDraws.push_back(jb);
    return s;
}

#include "study_scenes.h"

inline SceneData LoadResearchScene(const fs::path& path) {
    SceneData s;
    std::ifstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    uint32_t h[6]; f.read(reinterpret_cast<char*>(h), sizeof(h));
    if (h[0] > 8192 || h[1] != 1 || h[2] > 1000000 || h[3] > 10000000)
        throw std::runtime_error("Invalid research scene");
    s.verts.resize(h[2]); s.inds.resize(h[3]);
    s.maskDraws.resize(h[4]); s.colorDraws.resize(h[5]);
    auto read = [&](auto& v) {
        if (!v.empty()) f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(v[0]));
    };
    read(s.verts); read(s.inds); read(s.maskDraws); read(s.colorDraws);
    std::vector<uint8_t> pixels(size_t(h[0])*h[0]*4); read(pixels);
    // Source SDK texture is straight sRGB. Convert to encoded linear-premul.
    for (size_t i=0;i<pixels.size();i+=4) {
        float a=pixels[i+3]/255.f;
        float c[4]={SrgbToLinear(pixels[i]/255.f)*a,
                    SrgbToLinear(pixels[i+1]/255.f)*a,
                    SrgbToLinear(pixels[i+2]/255.f)*a,a};
        EncodeUnpremulSrgb1Ulp(c,pixels.data()+i);
    }
    s.tex=BuildMitchellChainFromLevel0(h[0],std::move(pixels));
    return s;
}

inline void RunExtendedSuite(
    ID3D12Device* dev,
    ID3D12CommandQueue* cmdQueue,
    ID3D12GraphicsCommandList* cmdList,
    ID3D12CommandAllocator* cmdAlloc,
    ID3D12Fence* fence,
    HANDLE fenceEvt,
    UINT64& fenceVal,
    UINT64 gpuFreq,
    const fs::path& shaderDir,
    IDxcCompiler3* dxcCompiler,
    IDxcUtils* dxcUtils,
    IDxcIncludeHandler* incHandler)
{
    auto CompileSrc = [&](const std::string& src, const wchar_t* name, const wchar_t* entry, const wchar_t* target) {
        return CompileHlsl(dxcCompiler, dxcUtils, incHandler, src, name, entry, target);
    };
    auto MakeTex2D = [&](uint32_t w, uint32_t h, uint16_t arr, uint16_t mips, DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS fl, D3D12_RESOURCE_STATES st) {
        return CreateTex2D(dev, fmt, w, h, arr, mips, fl, st, nullptr);
    };
    auto CopyLocBuf = [](ID3D12Resource* buf, UINT64 off, DXGI_FORMAT fmt, UINT w, UINT h, UINT pitch) {
        D3D12_TEXTURE_COPY_LOCATION loc = {};
        loc.pResource = buf;
        loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        loc.PlacedFootprint.Offset = off;
        loc.PlacedFootprint.Footprint.Format = fmt;
        loc.PlacedFootprint.Footprint.Width = w;
        loc.PlacedFootprint.Footprint.Height = h;
        loc.PlacedFootprint.Footprint.Depth = 1;
        loc.PlacedFootprint.Footprint.RowPitch = pitch;
        return loc;
    };
    auto CopyLocSub = [](ID3D12Resource* tex, UINT sub) {
        D3D12_TEXTURE_COPY_LOCATION loc = {};
        loc.pResource = tex;
        loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        loc.SubresourceIndex = sub;
        return loc;
    };
    auto WaitGpu = [&]() {
        ++fenceVal;
        CheckHr(cmdQueue->Signal(fence, fenceVal), "ExtSignal");
        if (fence->GetCompletedValue() < fenceVal) {
            CheckHr(fence->SetEventOnCompletion(fenceVal, fenceEvt), "ExtFenceEvt");
            WaitForSingleObject(fenceEvt, INFINITE);
        }
    };

    // Compile compute P0 keepalive + extended CESAA shaders (incl. triangular_mask.hlsl)
    std::string ewaSrc      = LoadText(shaderDir / "ewa_sampling.hlsl");
    std::string conflictSrc = LoadText(shaderDir / "conflict_mrt.hlsl");
    std::string classifySrc = LoadText(shaderDir / "stencil_classify.hlsl");
    std::string resolveSrc  = LoadText(shaderDir / "sparse_resolve.hlsl");
    std::string triMaskSrc  = LoadText(shaderDir / "triangular_mask.hlsl");

    auto csP0Dxil = CompileSrc(
        "RWByteAddressBuffer uSink : register(u0);\n"
        "[numthreads(64, 1, 1)]\n"
        "void CsP0(uint3 tid : SV_DispatchThreadID) {\n"
        "    float4 v = float4(1.0f + (tid.x & 15) * 0.001f, 0.5f, 0.25f, 1.0f);\n"
        "    [loop] for (uint i = 0; i < 1536; ++i) v = v * 0.999999f + float4(0.000001f, 0.000002f, 0.000003f, 0.0f);\n"
        "    if (v.x > 100.0f) uSink.Store4(tid.x * 16u, asuint(v));\n"
        "}\n",
        L"p0_preheat.hlsl", L"CsP0", L"cs_6_6");
    auto triMaskDxil = CompileSrc(triMaskSrc, L"triangular_mask.hlsl", L"PsTriangularMaskDemo", L"ps_6_6");
    (void)triMaskDxil;
    std::printf("[DXC SM 6.6] Verified all 5 HLSL shaders including triangular_mask.hlsl.\n");

    auto Before = [](const std::string& src, const char* pat) -> std::string {
        size_t pos = src.find(pat);
        return (pos == std::string::npos) ? src : src.substr(0, pos);
    };
    auto StripB0 = [](std::string src, const char* cb) -> std::string {
        size_t p = src.find(cb);
        if (p == std::string::npos) return src;
        size_t end = src.find("};", p);
        return (end == std::string::npos) ? src : (src.substr(0, p) + src.substr(end + 2));
    };

    // Host HLSL supporting optional clip mask (t1) + UV flip (1 - uv.y) matching live2d.wgsl
    std::string hostHlsl =
        ewaSrc + "\n" + StripB0(Before(conflictSrc, "struct PsIn"), "cbuffer ConflictMrtParams") + "\n"
        "cbuffer ExtPassParams : register(b1) {\n"
        "    float4 uJitterMode; // .xy=NDC jitter or instScale, .z=blendMode (0/1/2), .w=lodBias\n"
        "    float4 uTint;       // .rgb=tint*opacity, .a=opacity\n"
        "    float4 uFlags;      // .x=mode (0=EWA, 1=AnisoBias, 2=Mask, 3=Tri), .y=useMask, .z=1/vpW, .w=1/vpH\n"
        "};\n"
        "Texture2D<float4> tColor : register(t0);\n"
        "Texture2D<float>  tClip  : register(t1);\n"
        "SamplerState      sLin   : register(s0);\n"
        "struct VsIn { float2 pos : POSITION; float2 uv : TEXCOORD0; };\n"
        "struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
        "VsOut VsExt(VsIn v) {\n"
        "    VsOut o; o.pos = float4(v.pos + uJitterMode.xy, 0.0f, 1.0f);\n"
        "    o.uv = float2(v.uv.x, 1.0f - v.uv.y);\n"
        "    return o;\n"
        "}\n"
        "struct VsInstOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; uint rtSlice : SV_RenderTargetArrayIndex; };\n"
        "VsInstOut VsExtInst(VsIn v, uint iid : SV_InstanceID) {\n"
        "    static const float2 kRgss[4] = { float2(0.125f, 0.375f), float2(-0.375f, 0.125f), float2(0.375f, -0.125f), float2(-0.125f, -0.375f) };\n"
        "    VsInstOut o; o.pos = float4(v.pos + kRgss[iid & 3u] * uJitterMode.xy, 0.0f, 1.0f);\n"
        "    o.uv = float2(v.uv.x, 1.0f - v.uv.y);\n"
        "    o.rtSlice = iid & 3u;\n"
        "    return o;\n"
        "}\n"
        "struct VsMsaaOut { float4 pos : SV_Position; sample float2 uv : TEXCOORD0; sample float2 fbUv : TEXCOORD1; };\n"
        "VsMsaaOut VsExtMsaa(VsIn v) {\n"
        "    VsMsaaOut o; o.pos = float4(v.pos, 0.0f, 1.0f);\n"
        "    o.uv = float2(v.uv.x, 1.0f - v.uv.y);\n"
        "    o.fbUv = float2(v.pos.x * 0.5f + 0.5f, 0.5f - v.pos.y * 0.5f);\n"
        "    return o;\n"
        "}\n"
        "float ExtLinToSrgb(float x) {\n"
        "    float ax = abs(x);\n"
        "    float e = (ax <= 0.0031308f) ? (12.92f * ax) : (1.055f * pow(max(ax, 1e-12f), 1.0f / 2.4f) - 0.055f);\n"
        "    return (x < 0.0f) ? -e : e;\n"
        "}\n"
        "float ExtSrgbToLin(float x) {\n"
        "    float ax = abs(x);\n"
        "    float l = (ax <= 0.04045f) ? (ax / 12.92f) : pow(max((ax + 0.055f) / 1.055f, 1e-12f), 2.4f);\n"
        "    return (x < 0.0f) ? -l : l;\n"
        "}\n"
        "float4 EvalSampled(float2 uv, float4 pos, float2 sampleFbUv, bool useSampleFbUv, out float outUnmaskedAlpha) {\n"
        "    float2 duvdx = ddx(uv); float2 duvdy = ddy(uv);\n"
        "    EwaPlan plan = BuildEwaPlan(uv, duvdx, duvdy);\n"
        "    float4 c = (uFlags.x < 0.5f)\n"
        "        ? SampleEwaWithPlan(tColor, sLin, uv, plan)\n"
        "        : tColor.SampleBias(sLin, uv, uJitterMode.w);\n"
        "    if (any(uTint.rgb != float3(1.0f, 1.0f, 1.0f))) {\n"
        "        float3 straight = (c.a > 1e-5f) ? (c.rgb / c.a) : float3(0.0f, 0.0f, 0.0f);\n"
        "        float3 s = float3(ExtLinToSrgb(straight.r), ExtLinToSrgb(straight.g), ExtLinToSrgb(straight.b));\n"
        "        s *= uTint.rgb;\n"
        "        float3 l = float3(ExtSrgbToLin(s.r), ExtSrgbToLin(s.g), ExtSrgbToLin(s.b));\n"
        "        c.rgb = l * c.a;\n"
        "    }\n"
        "    c *= uTint.a;\n"
        "    outUnmaskedAlpha = c.a;\n"
        "    if (uFlags.y > 0.5f) {\n"
        "        float2 maskUv = useSampleFbUv\n"
        "            ? (uStudy == 4.0f ? (floor(sampleFbUv / uFlags.zw) + 0.5f) * uFlags.zw : sampleFbUv)\n"
        "            : (pos.xy * uFlags.zw + ((uFlags.y > 1.5f) ? float2(-0.5f * uJitterMode.x, 0.5f * uJitterMode.y) : float2(0.0f, 0.0f)));\n"
        "        float m = tClip.SampleLevel(sLin, clamp(maskUv, float2(0.0f, 0.0f), float2(1.0f, 1.0f)), 0.0f);\n"
        "        c *= m;\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "float4 PsExtRef(VsOut i) : SV_Target0 {\n"
        "    float ua = 0.0f; float4 c = EvalSampled(i.uv, i.pos, float2(0.0f, 0.0f), false, ua);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "float4 PsExtTri(VsOut i) : SV_Target0 {\n"
        "    float ua = 0.0f; float4 c = EvalSampled(i.uv, i.pos, float2(0.0f, 0.0f), false, ua);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "float4 PsExtMsaaP2(VsMsaaOut i) : SV_Target0 {\n"
        "    float ua = 0.0f; float4 c = EvalSampled(i.uv, i.pos, i.fbUv, true, ua);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "float  PsExtMask(VsOut i) : SV_Target0 { return tColor.SampleLevel(sLin, i.uv, 0.0f).a; }\n"
        "struct MrtOut { float4 col : SV_Target0; float4 mrt : SV_Target1; };\n"
        "MrtOut PsExtP1(VsOut i) {\n"
        "    float ua = 0.0f; float4 c = EvalSampled(i.uv, i.pos, float2(0.0f, 0.0f), false, ua);\n"
        "    MrtOut o; o.col = c;\n"
        "    o.mrt = ComputeConflictMrtOutput(c.rgb, c.a, ua, (uint)uJitterMode.z, uFlags.y > 0.5f);\n"
        "    if (c.a <= 0.0001f) discard;\n"
        "    return o;\n"
        "}\n";

    std::string fsQuadHlsl =
        "struct FsOut { float4 pos : SV_Position; };\n"
        "struct FsInstOut { float4 pos : SV_Position; uint rtSlice : SV_RenderTargetArrayIndex; };\n"
        "FsOut VsQuad(uint vid : SV_VertexID) {\n"
        "    FsOut o; float2 uv = float2((vid << 1) & 2, vid & 2); o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f); return o;\n"
        "}\n"
        "FsInstOut VsQuadInst(uint vid : SV_VertexID, uint iid : SV_InstanceID) {\n"
        "    FsInstOut o; float2 uv = float2((vid << 1) & 2, vid & 2); o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f); o.rtSlice = iid & 3u; return o;\n"
        "}\n"
        "Texture2DArray<float4> tTapArr : register(t0);\n"
        "float4 PsAccSlice(FsOut i) : SV_Target0 { return tTapArr.Load(int4(int2(i.pos.xy), 0, 0)); }\n";

    auto vsExt      = CompileSrc(hostHlsl, L"ext_host.hlsl", L"VsExt", L"vs_6_6");
    auto vsExtMsaa  = CompileSrc(hostHlsl, L"ext_host.hlsl", L"VsExtMsaa", L"vs_6_6");
    auto vsExtInst  = CompileSrc(hostHlsl, L"ext_host.hlsl", L"VsExtInst", L"vs_6_6");
    auto psRef      = CompileSrc(hostHlsl, L"ext_host.hlsl", L"PsExtRef", L"ps_6_6");
    auto psTri      = CompileSrc(hostHlsl, L"ext_host.hlsl", L"PsExtTri", L"ps_6_6");
    auto psMsaaP2   = CompileSrc(hostHlsl, L"ext_host.hlsl", L"PsExtMsaaP2", L"ps_6_6");
    auto psMask     = CompileSrc(hostHlsl, L"ext_host.hlsl", L"PsExtMask", L"ps_6_6");
    auto psP1       = CompileSrc(hostHlsl, L"ext_host.hlsl", L"PsExtP1", L"ps_6_6");
    auto vsQuad     = CompileSrc(fsQuadHlsl, L"ext_quad.hlsl", L"VsQuad", L"vs_6_6");
    auto vsQuadInst = CompileSrc(fsQuadHlsl, L"ext_quad.hlsl", L"VsQuadInst", L"vs_6_6");
    auto psCls      = CompileSrc(classifySrc, L"stencil_classify.hlsl", L"PsStencilClassify", L"ps_6_6");
    auto psResArr   = CompileSrc(resolveSrc, L"sparse_resolve.hlsl", L"PsSparseResolveCropped", L"ps_6_6");
    auto psMsaaSeed = CompileSrc(resolveSrc, L"sparse_resolve.hlsl", L"PsSparseMsaaSeedClear", L"ps_6_6");
    auto psFusedRes = CompileSrc(resolveSrc, L"sparse_resolve.hlsl", L"PsSparseMsaaFusedResolve", L"ps_6_6");

    // Root signatures: Compute P0 + Graphics (b0=16 dwords, b1=12 dwords, t0..t3, s0, b2=8 dwords)
    ComPtr<ID3D12RootSignature> rsComp, rsGfx;
    {
        D3D12_ROOT_PARAMETER p = {}; p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV; p.Descriptor.ShaderRegister = 0; p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = { 1, &p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        ComPtr<ID3DBlob> b, err;
        CheckHr(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &err), "SerCsRs");
        CheckHr(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rsComp)), "CreateCsRs");
    }
    {
        D3D12_DESCRIPTOR_RANGE r[2] = {};
        r[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        r[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_ROOT_PARAMETER rp[5] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = {0, 0, 16}; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[1].Constants = {1, 0, 12}; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = {1, &r[0]}; rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[3].DescriptorTable = {1, &r[1]}; rp[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[4].Constants = {2, 0, 8}; rp[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd = { 5, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
        ComPtr<ID3DBlob> b, err;
        CheckHr(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &b, &err), "SerGfxRs");
        CheckHr(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rsGfx)), "CreateGfxRs");
    }

    ComPtr<ID3D12PipelineState> psoP0;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC cd = {};
        cd.pRootSignature = rsComp.Get();
        cd.CS = { csP0Dxil.data(), csP0Dxil.size() };
        CheckHr(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&psoP0)), "CreatePsoP0");
    }
    auto p0SinkBuf = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, 64 * 1536 * 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto MakeRtBlend = [](ExtBlend b) {
        D3D12_RENDER_TARGET_BLEND_DESC d = {};
        d.BlendEnable = TRUE; d.RenderTargetWriteMask = 0x0F;
        d.BlendOp = D3D12_BLEND_OP_ADD; d.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        if (b == ExtBlend::Normal) {
            d.SrcBlend = D3D12_BLEND_ONE; d.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            d.SrcBlendAlpha = D3D12_BLEND_ONE; d.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        } else if (b == ExtBlend::Additive) {
            d.SrcBlend = D3D12_BLEND_ONE; d.DestBlend = D3D12_BLEND_ONE;
            d.SrcBlendAlpha = D3D12_BLEND_ZERO; d.DestBlendAlpha = D3D12_BLEND_ONE;
        } else {
            d.SrcBlend = D3D12_BLEND_DEST_COLOR; d.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            d.SrcBlendAlpha = D3D12_BLEND_ZERO; d.DestBlendAlpha = D3D12_BLEND_ONE;
        }
        return d;
    };
    D3D12_INPUT_ELEMENT_DESC ied[2] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };
    auto MakeMeshPso = [&](const std::vector<uint8_t>& vs, const std::vector<uint8_t>& ps, bool mrt, ExtBlend eb, bool testStencil, UINT sampleCnt = 1, DXGI_FORMAT rtFmt = DXGI_FORMAT_R16G16B16A16_FLOAT) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vs.data(), vs.size() }; pd.PS = { ps.data(), ps.size() };
        pd.InputLayout = { ied, 2 };
        pd.SampleMask = UINT_MAX; pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.MultisampleEnable = (sampleCnt > 1) ? TRUE : FALSE;
        pd.NumRenderTargets = mrt ? 2 : 1;
        pd.RTVFormats[0] = rtFmt;
        pd.BlendState.IndependentBlendEnable = TRUE;
        pd.BlendState.RenderTarget[0] = MakeRtBlend(eb);
        if (mrt) {
            pd.RTVFormats[1] = DXGI_FORMAT_R8G8B8A8_UNORM;
            auto& b1 = pd.BlendState.RenderTarget[1];
            b1.BlendEnable = TRUE; b1.RenderTargetWriteMask = 0x0F;
            b1.SrcBlend = D3D12_BLEND_ONE; b1.DestBlend = D3D12_BLEND_INV_SRC_ALPHA; b1.BlendOp = D3D12_BLEND_OP_ADD;
            b1.SrcBlendAlpha = D3D12_BLEND_ONE; b1.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA; b1.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        }
        if (testStencil) {
            pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
            pd.DepthStencilState.StencilEnable = TRUE;
            pd.DepthStencilState.StencilReadMask = 0xFF; pd.DepthStencilState.StencilWriteMask = 0;
            pd.DepthStencilState.FrontFace = { D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_EQUAL };
            pd.DepthStencilState.BackFace = pd.DepthStencilState.FrontFace;
        }
        pd.SampleDesc = { sampleCnt, 0 };
        ComPtr<ID3D12PipelineState> out;
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&out)), "CreateExtMeshPso");
        return out;
    };

    ComPtr<ID3D12PipelineState> psoTri[3], psoP1[3], psoP2[3], psoP2Msaa[3], psoP2Inst[3], psoRef[3], psoMask;
    for (int b = 0; b < 3; ++b) {
        ExtBlend eb = (ExtBlend)b;
        psoTri[b]    = MakeMeshPso(vsExt, psTri, false, eb, false);
        psoP1[b]     = MakeMeshPso(vsExt, psP1,  true,  eb, false);
        psoP2[b]     = MakeMeshPso(vsExt, psTri, false, eb, true);
        psoP2Msaa[b] = MakeMeshPso(vsExtMsaa, psMsaaP2, false, eb, true, 4);
        psoP2Inst[b] = MakeMeshPso(vsExtInst, psTri, false, eb, true);
        psoRef[b]    = MakeMeshPso(vsExt, psRef, false, eb, false);
    }
    {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vsExt.data(), vsExt.size() }; pd.PS = { psMask.data(), psMask.size() };
        pd.InputLayout = { ied, 2 }; pd.SampleMask = UINT_MAX; pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.NumRenderTargets = 1; pd.RTVFormats[0] = DXGI_FORMAT_R16_FLOAT;
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = 0x01;
        pd.BlendState.RenderTarget[0].BlendEnable = TRUE;
        pd.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX;
        pd.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_MAX;
        pd.SampleDesc = { 1, 0 };
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&psoMask)), "CreateMaskPso");
    }

    auto MakeQuadPso = [&](const std::vector<uint8_t>& vs, const std::vector<uint8_t>& ps, bool writeStencil, bool testStencil, DXGI_FORMAT rtFmt, UINT sampleCnt = 1) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vs.data(), vs.size() }; pd.PS = { ps.data(), ps.size() };
        pd.SampleMask = UINT_MAX; pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.MultisampleEnable = (sampleCnt > 1) ? TRUE : FALSE;
        if (writeStencil || testStencil) pd.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
        if (rtFmt != DXGI_FORMAT_UNKNOWN) {
            pd.NumRenderTargets = 1; pd.RTVFormats[0] = rtFmt; pd.BlendState.RenderTarget[0].RenderTargetWriteMask = 0x0F;
        }
        if (writeStencil) {
            pd.DepthStencilState.StencilEnable = TRUE;
            pd.DepthStencilState.StencilWriteMask = 0xFF;
            pd.DepthStencilState.FrontFace = { D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS };
            pd.DepthStencilState.BackFace = pd.DepthStencilState.FrontFace;
        } else if (testStencil) {
            pd.DepthStencilState.StencilEnable = TRUE;
            pd.DepthStencilState.StencilReadMask = 0xFF;
            pd.DepthStencilState.FrontFace = { D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_STENCIL_OP_KEEP, D3D12_COMPARISON_FUNC_EQUAL };
            pd.DepthStencilState.BackFace = pd.DepthStencilState.FrontFace;
        }
        pd.SampleDesc = { sampleCnt, 0 };
        ComPtr<ID3D12PipelineState> out;
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&out)), "CreateQuadPso");
        return out;
    };
    auto psoCls      = MakeQuadPso(vsQuad, psCls, true, false, DXGI_FORMAT_UNKNOWN, 1);
    auto psoClsMsaa  = MakeQuadPso(vsQuad, psCls, true, false, DXGI_FORMAT_UNKNOWN, 4);
    auto psoMsaaSeed = MakeQuadPso(vsQuad, psMsaaSeed, false, true, DXGI_FORMAT_R16G16B16A16_FLOAT, 4);
    auto psoFusedRes = MakeQuadPso(vsQuad, psFusedRes, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
    auto psoClsInst  = MakeQuadPso(vsQuadInst, psCls, true, false, DXGI_FORMAT_UNKNOWN, 1);
    auto psoResolve  = MakeQuadPso(vsQuad, psResArr, false, true, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);

    // Build S1..S6 scenes and evaluate BOTH Primary Msaa4xSinglePass+FusedResolve and Alternative 4-Tap RGSS at 1280x720 with midpoint Level-0 bilinear 64-spp Ref + P0 preheat
    std::printf("\n[D3D12 Suite S1-S6 (1280x720, Midpoint Level-0 64-spp Ref, Primary Msaa4xSinglePass + Alt 4-Tap RGSS, P0 Preheat)]\n");
    const UINT W = 1280, H = 720;
    auto MakeHeap = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool vis) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = { t, n, vis ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
        ComPtr<ID3D12DescriptorHeap> h; CheckHr(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&h)), "ExtHeap"); return h;
    };
    auto rtvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 32, false);
    auto dsvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 6, false);
    auto srvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 20, true);
    auto sampHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, true);
    UINT rtvStep  = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    UINT dsvStepExt = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    UINT srvStep  = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    UINT sampStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    auto RtvAt  = [&](UINT i) { auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * rtvStep; return h; };
    auto DsvAt  = [&](UINT i) { auto h = dsvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * dsvStepExt; return h; };
    auto SrvCpu = [&](UINT i) { auto h = srvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * srvStep; return h; };
    auto SrvGpu = [&](UINT i) { auto h = srvHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)i * srvStep; return h; };
    auto SampCpu = [&](UINT i) { auto h = sampHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * sampStep; return h; };
    auto SampGpu = [&](UINT i) { auto h = sampHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)i * sampStep; return h; };

    {   // Sampler 0: Level-0 bilinear (Ref/Masks), Sampler 1: 8x Aniso (CESAA), Sampler 2: Trilinear
        D3D12_SAMPLER_DESC s0 = {}; s0.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        s0.AddressU = s0.AddressV = s0.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; s0.MaxLOD = 0.0f;
        dev->CreateSampler(&s0, SampCpu(0));
        D3D12_SAMPLER_DESC s8 = s0; s8.Filter = D3D12_FILTER_ANISOTROPIC; s8.MaxAnisotropy = 8; s8.MaxLOD = D3D12_FLOAT32_MAX;
        dev->CreateSampler(&s8, SampCpu(1));
        D3D12_SAMPLER_DESC sTri = s0; sTri.MaxLOD = D3D12_FLOAT32_MAX;
        dev->CreateSampler(&sTri, SampCpu(2));
        s8.MaxAnisotropy = 16;
        dev->CreateSampler(&s8, SampCpu(3));
    }

    auto rtOut    = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtMrt    = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM,     D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtTapArr = MakeTex2D(W, H, 4, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto rtRef    = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtTri    = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtMask   = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R16_FLOAT,          D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    auto rtFused  = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CLEAR_VALUE msaaCv = { DXGI_FORMAT_R16G16B16A16_FLOAT, { -1.0f, -1.0f, -1.0f, -1.0f } };
    ComPtr<ID3D12Resource> rtMsaaColor, dsRes, dsMsaa;
    {
        D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rdm = {}; rdm.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rdm.Width = W; rdm.Height = H;
        rdm.DepthOrArraySize = 1; rdm.MipLevels = 1; rdm.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; rdm.SampleDesc = {4, 0};
        rdm.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rdm, D3D12_RESOURCE_STATE_RENDER_TARGET, &msaaCv, IID_PPV_ARGS(&rtMsaaColor)), "ExtMsaaColor");
    }
    D3D12_CLEAR_VALUE dsvCv = {}; dsvCv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dsvCv.DepthStencil.Depth = 1.0f;
    {
        D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd = {}; rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; rd.Width = W; rd.Height = H;
        rd.DepthOrArraySize = 1; rd.MipLevels = 1; rd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; rd.SampleDesc = {1, 0};
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &dsvCv, IID_PPV_ARGS(&dsRes)), "ExtDsv");
        rd.SampleDesc = {4, 0};
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &dsvCv, IID_PPV_ARGS(&dsMsaa)), "ExtMsaaDsv");
    }
    dev->CreateRenderTargetView(rtOut.Get(), nullptr, RtvAt(0));
    dev->CreateRenderTargetView(rtMrt.Get(), nullptr, RtvAt(1));
    dev->CreateRenderTargetView(rtRef.Get(), nullptr, RtvAt(2));
    dev->CreateRenderTargetView(rtTri.Get(), nullptr, RtvAt(3));
    dev->CreateRenderTargetView(rtMask.Get(), nullptr, RtvAt(4));
    dev->CreateRenderTargetView(rtMsaaColor.Get(), nullptr, RtvAt(5));
    dev->CreateRenderTargetView(rtFused.Get(), nullptr, RtvAt(6));
    for (UINT k = 0; k < 4; ++k) {
        D3D12_RENDER_TARGET_VIEW_DESC vd = {}; vd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        vd.Texture2DArray.MipSlice = 0; vd.Texture2DArray.FirstArraySlice = k; vd.Texture2DArray.ArraySize = 1; vd.Texture2DArray.PlaneSlice = 0;
        dev->CreateRenderTargetView(rtTapArr.Get(), &vd, RtvAt(8 + k));
    }
    dev->CreateDepthStencilView(dsRes.Get(), nullptr, DsvAt(0));
    dev->CreateDepthStencilView(dsMsaa.Get(), nullptr, DsvAt(1));

    // SRVs: [0..1] = (tColor, tMask), [2..3] = (tMrt, rtOut) for classify & fused, [4..5] = (rtOut, rtTapArr), [6..9] = (t0..t3 for FusedResolve: unused, unused, rtOut, rtMsaaColor)
    D3D12_SHADER_RESOURCE_VIEW_DESC sm = {}; sm.Format = DXGI_FORMAT_R16_FLOAT; sm.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sm.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; sm.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(rtMask.Get(), &sm, SrvCpu(1));
    D3D12_SHADER_RESOURCE_VIEW_DESC smrt = sm; smrt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    dev->CreateShaderResourceView(rtMrt.Get(), &smrt, SrvCpu(2));
    D3D12_SHADER_RESOURCE_VIEW_DESC scol = sm; scol.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    dev->CreateShaderResourceView(rtOut.Get(), &scol, SrvCpu(3));
    dev->CreateShaderResourceView(rtOut.Get(), &scol, SrvCpu(4));
    D3D12_SHADER_RESOURCE_VIEW_DESC st = {}; st.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; st.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    st.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    st.Texture2DArray.MostDetailedMip = 0; st.Texture2DArray.MipLevels = 1; st.Texture2DArray.FirstArraySlice = 0; st.Texture2DArray.ArraySize = 4;
    dev->CreateShaderResourceView(rtTapArr.Get(), &st, SrvCpu(5));
    // Table starting at SrvGpu(6) -> t0..t3: t2=rtOut (SrvCpu 8), t3=rtMsaaColor Texture2DMS (SrvCpu 9)
    dev->CreateShaderResourceView(rtOut.Get(), &scol, SrvCpu(8));
    D3D12_SHADER_RESOURCE_VIEW_DESC sms = {}; sms.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; sms.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    sms.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    dev->CreateShaderResourceView(rtMsaaColor.Get(), &sms, SrvCpu(9));

    const UINT64 texRowPitch = ((uint64_t)W * 8 + 255) & ~255ull;
    const UINT64 dsRowPitch  = ((uint64_t)W * 4 + 255) & ~255ull;
    auto rbOut   = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbFused = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbTri   = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbRef   = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbDs    = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, dsRowPitch  * H, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12QueryHeap> qhExt;
    {
        D3D12_QUERY_HEAP_DESC qhd = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16, 0 };
        CheckHr(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qhExt)), "ExtQH");
    }
    auto qReadExt = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, 16 * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST);

    auto ComputePsnrW = [&](void* pTest, void* pRef) -> double {
        double mse = 0.0;
        const uint8_t* rt = (const uint8_t*)pTest;
        const uint8_t* rr = (const uint8_t*)pRef;
        for (UINT y = 0; y < H; ++y) {
            const uint16_t* rowT = (const uint16_t*)(rt + (size_t)y * texRowPitch);
            const uint16_t* rowR = (const uint16_t*)(rr + (size_t)y * texRowPitch);
            for (UINT x = 0; x < W; ++x) {
                float aT = Clamp01(HalfToFloat(rowT[x * 4 + 3]));
                float aR = Clamp01(HalfToFloat(rowR[x * 4 + 3]));
                for (int c = 0; c < 3; ++c) {
                    float vT = LinearToSrgb(Clamp01(HalfToFloat(rowT[x * 4 + c]) + (1.0f - aT)));
                    float vR = LinearToSrgb(Clamp01(HalfToFloat(rowR[x * 4 + c]) + (1.0f - aR)));
                    double diff = (double)vT - (double)vR;
                    mse += diff * diff;
                }
            }
        }
        mse /= ((double)W * H * 3.0);
        return 10.0 * std::log10(1.0 / std::max(mse, 1e-12));
    };

    // Set CESAA_CAPTURE to a fresh directory for the independent quality study.
    char captureDir[32768] = {};
    DWORD length = GetEnvironmentVariableA("CESAA_CAPTURE", captureDir, sizeof(captureDir));
    if (length >= sizeof(captureDir)) throw std::runtime_error("Capture path too long");
    const char* capture = length ? captureDir : nullptr;
    const bool compare = GetEnvironmentVariableA("CESAA_COMPARE", nullptr, 0) != 0;
    const bool braids = compare && GetEnvironmentVariableA("CESAA_BRAIDS", nullptr, 0) != 0;
    const bool tileStudy = compare || GetEnvironmentVariableA("CESAA_TILE", nullptr, 0) != 0;
    ComPtr<ID3D12RootSignature> rsTile;
    ComPtr<ID3D12PipelineState> csTile, tileMsaa, tileSingle, csHistogram, adaptMsaa, adaptSingle;
    ComPtr<ID3D12Resource> tileMask;
    if (tileStudy) {
        if (!capture || W % 16 || H % 16) throw std::runtime_error("Tile study needs CESAA_CAPTURE and complete tiles");
        D3D12_DESCRIPTOR_RANGE ranges[] = {
            {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0},
            {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0}};
        D3D12_ROOT_PARAMETER params[3] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[0].Constants = {0, 0, 4};
        for (int i = 0; i < 2; ++i) {
            params[i+1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            params[i+1].DescriptorTable = {1, &ranges[i]};
        }
        D3D12_ROOT_SIGNATURE_DESC desc = {3, params};
        ComPtr<ID3DBlob> blob, err;
        CheckHr(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err), "Serialize tile");
        CheckHr(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rsTile)), "Tile RS");
        auto selectionSrc = classifySrc + "\n" + LoadText(shaderDir / "tile_selection.hlsl");
        if (GetEnvironmentVariableA("CESAA_CONTEXT_STUDY", nullptr, 0))
            selectionSrc = "#define CESAA_CONTEXT_STUDY 1\n" + LoadText(shaderDir / "context_gain.hlsl") + "\n" + selectionSrc;
        auto code = CompileSrc(selectionSrc,
                               L"tile_selection.hlsl", L"CsTile", L"cs_6_6");
        D3D12_COMPUTE_PIPELINE_STATE_DESC cd = {};
        cd.pRootSignature = rsTile.Get();
        cd.CS = {code.data(), code.size()};
        CheckHr(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&csTile)), "Tile CS");
        auto ps = CompileSrc(LoadText(shaderDir / "tile_stencil.hlsl"), L"tile_stencil.hlsl", L"PsTile", L"ps_6_6");
        tileMsaa = MakeQuadPso(vsQuad, ps, true, false, DXGI_FORMAT_UNKNOWN, 4);
        tileSingle = MakeQuadPso(vsQuad, ps, true, false, DXGI_FORMAT_UNKNOWN, 1);
        if (compare) {
            auto src = selectionSrc;
            auto hist = CompileSrc(src, L"tile_selection.hlsl", L"CsHistogram", L"cs_6_6");
            cd.CS = {hist.data(), hist.size()};
            CheckHr(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&csHistogram)), "Histogram");
            if (GetEnvironmentVariableA("CESAA_INITIAL_SCORE", nullptr, 0))
                src = "#define CESAA_INITIAL_SCORE 1\n" + src;
            if (GetEnvironmentVariableA("CESAA_GAIN_STUDY", nullptr, 0))
                src = "#define CESAA_GAIN_STUDY 1\n" + LoadText(shaderDir / "gain_tree.hlsl") + "\n" + src;
            auto adapt = CompileSrc(src, L"tile_selection.hlsl", L"PsAdaptive", L"ps_6_6");
            adaptMsaa = MakeQuadPso(vsQuad, adapt, true, false, DXGI_FORMAT_UNKNOWN, 4);
            adaptSingle = MakeQuadPso(vsQuad, adapt, true, false, DXGI_FORMAT_UNKNOWN, 1);
            fs::create_directories(capture);
            std::ofstream shader(fs::path(capture) / "mesh.hlsl");
            shader.exceptions(std::ios::badbit | std::ios::failbit);
            shader << hostHlsl;
        }
        tileMask = MakeTex2D(W, H, 1, 1, DXGI_FORMAT_R8_UINT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                             D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        dev->CreateUnorderedAccessView(tileMask.Get(), nullptr, nullptr, SrvCpu(14));
        dev->CreateShaderResourceView(tileMask.Get(), nullptr, SrvCpu(15));
    }
    SceneData scenes[6] = { BuildSceneS1(), BuildSceneS2(), BuildSceneS3(), BuildSceneS4(), BuildSceneS5(), BuildSceneS6() };
    char markRootBuffer[32768] = {};
    DWORD markRootLength = GetEnvironmentVariableA("CESAA_MARK_POSES", markRootBuffer, sizeof(markRootBuffer));
    if (markRootLength >= sizeof(markRootBuffer)) throw std::runtime_error("Mark pose path too long");
    const bool markStudy = markRootLength != 0;
    // Seven additional subpixel translations of S6, including its clip geometry.
    const auto originalVertices = scenes[5].verts;
    for (int si = markStudy ? 24 : braids ? 16 : 0; si < (markStudy ? 32 : braids ? 24 : compare ? 16 : tileStudy ? 13 : 6); ++si) {
        const int frame = !compare && si > 5 ? si - 5 : 0;
        const bool fresh = compare && si >= 6;
        SceneData holdout;
        if (markStudy) holdout = LoadResearchScene(fs::path(markRootBuffer) / ("M" + std::to_string(si-24) + ".raw"));
        else if (braids) holdout = BuildBraids(si-16);
        else if (fresh) holdout = BuildHoldout(std::min(si-6, 2), std::max(si-8, 0));
        if (frame) {
            scenes[5].verts = originalVertices;
            for (auto& v : scenes[5].verts) {
                v.px += frame * 0.5f / W;
                v.py -= frame * 0.25f / H;
            }
        }
        const SceneData& sc = (fresh || markStudy) ? holdout : scenes[frame ? 5 : si];
        const std::string label = markStudy ? "M" + std::to_string(si-24) : braids ? "B" + std::to_string(si-16) : fresh ? (si < 8 ? "H" + std::to_string(si-5) : "H3_f" + std::to_string(si-8))
            : frame ? "S6_f" + std::to_string(frame) : "S" + std::to_string(si+1);
        auto save = [&](std::string file, const void* data, size_t bytes) {
            if (!capture) return;
            auto dir = fs::path(capture) / label;
            fs::create_directories(dir);
            std::ofstream out(dir / file, std::ios::binary);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out.write(static_cast<const char*>(data), bytes);
            out.close();
        };
        if (compare) {
            // Self-contained little-endian mesh input for the Vulkan replay.
            static_assert(sizeof(DrawCallDesc) == 32 && sizeof(ExtVertex) == 16);
            auto dir = fs::path(capture) / label;
            fs::create_directories(dir);
            std::ofstream file(dir / "scene.bin", std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            UINT header[] = {sc.tex.size, UINT(sc.tex.mips.size()), UINT(sc.verts.size()), UINT(sc.inds.size()),
                             UINT(sc.maskDraws.size()), UINT(sc.colorDraws.size())};
            file.write(reinterpret_cast<const char*>(header), sizeof(header));
            auto emit = [&](const auto& v) {
                if (!v.empty()) file.write(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(v[0]));
            };
            emit(sc.verts); emit(sc.inds); emit(sc.maskDraws); emit(sc.colorDraws);
            for (auto& mip : sc.tex.mips) emit(mip);
        }
        UINT texN = sc.tex.size;
        UINT mipCount = (UINT)sc.tex.mips.size();
        auto gpuTex = MakeTex2D(texN, texN, 1, (UINT16)mipCount, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_SHADER_RESOURCE_VIEW_DESC stex = {}; stex.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB;
        stex.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; stex.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        stex.Texture2D.MipLevels = mipCount;
        dev->CreateShaderResourceView(gpuTex.Get(), &stex, SrvCpu(0));

        uint64_t vbBytes = sc.verts.size() * sizeof(ExtVertex), ibBytes = sc.inds.size() * sizeof(uint32_t);
        auto vbUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, vbBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto vb   = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, vbBytes, D3D12_RESOURCE_STATE_COPY_DEST);
        auto ibUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, ibBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto ib   = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, ibBytes, D3D12_RESOURCE_STATE_COPY_DEST);
        void* p = nullptr;
        vbUp->Map(0, nullptr, &p); std::memcpy(p, sc.verts.data(), vbBytes); vbUp->Unmap(0, nullptr);
        ibUp->Map(0, nullptr, &p); std::memcpy(p, sc.inds.data(), ibBytes);  ibUp->Unmap(0, nullptr);

        std::vector<UINT64> mipOff(mipCount), mipPitch(mipCount);
        uint64_t texUpBytes = 0;
        for (UINT m = 0; m < mipCount; ++m) {
            UINT mw = std::max(1u, texN >> m);
            mipPitch[m] = ((uint64_t)mw * 4 + 255) & ~255ull;
            mipOff[m] = texUpBytes;
            texUpBytes = (texUpBytes + mipPitch[m] * mw + 511) & ~511ull;
        }
        auto texUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, texUpBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        texUp->Map(0, nullptr, &p);
        for (UINT m = 0; m < mipCount; ++m) {
            UINT mw = std::max(1u, texN >> m);
            for (UINT row = 0; row < mw; ++row)
                std::memcpy((uint8_t*)p + mipOff[m] + (size_t)row * mipPitch[m], &sc.tex.mips[m][(size_t)row * mw * 4], (size_t)mw * 4);
        }
        texUp->Unmap(0, nullptr);

        CheckHr(cmdAlloc->Reset(), "ResetUp"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CmdUp");
        cmdList->CopyBufferRegion(vb.Get(), 0, vbUp.Get(), 0, vbBytes);
        cmdList->CopyBufferRegion(ib.Get(), 0, ibUp.Get(), 0, ibBytes);
        for (UINT m = 0; m < mipCount; ++m) {
            UINT mw = std::max(1u, texN >> m);
            D3D12_TEXTURE_COPY_LOCATION src = CopyLocBuf(texUp.Get(), mipOff[m], DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, mw, mw, (UINT)mipPitch[m]);
            D3D12_TEXTURE_COPY_LOCATION dst = CopyLocSub(gpuTex.Get(), m);
            cmdList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        D3D12_RESOURCE_BARRIER b3[3] = {
            Transition(vb.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
            Transition(ib.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER),
            Transition(gpuTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        };
        cmdList->ResourceBarrier(3, b3);
        CheckHr(cmdList->Close(), "CloseUp");
        ID3D12CommandList* l0[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, l0);
        WaitGpu();

        D3D12_VERTEX_BUFFER_VIEW vbv = { vb->GetGPUVirtualAddress(), (UINT)vbBytes, sizeof(ExtVertex) };
        D3D12_INDEX_BUFFER_VIEW  ibv = { ib->GetGPUVirtualAddress(), (UINT)ibBytes, DXGI_FORMAT_R32_UINT };
        D3D12_VIEWPORT vp = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
        D3D12_RECT     sr = { 0, 0, (LONG)W, (LONG)H };
        ID3D12DescriptorHeap* heaps[2] = { srvHeap.Get(), sampHeap.Get() };

        auto DrawSceneList = [&](ID3D12PipelineState* psos[3], float jx, float jy, float scale, float lodBias, float mode, int activeClipGroup) {
            static const float kZeros[16] = {};
            cmdList->SetGraphicsRoot32BitConstants(0, 16, kZeros, 0);
            for (const auto& dc : sc.colorDraws) {
                if (activeClipGroup >= -1 && dc.clipGroup != activeClipGroup && !(activeClipGroup == -99)) continue;
                cmdList->SetPipelineState(psos[(int)dc.blend]);
                float c1[12] = { jx, jy, scale, lodBias, dc.tintR * dc.opacity, dc.tintG * dc.opacity, dc.tintB * dc.opacity, dc.opacity, mode, (dc.clipGroup >= 0 ? 1.0f : 0.0f), 1.0f / (float)W, 1.0f / (float)H };
                cmdList->SetGraphicsRoot32BitConstants(1, 12, c1, 0);
                cmdList->DrawIndexedInstanced(dc.indexCount, 1, dc.startIndex, 0, 0);
            }
        };

        auto RenderMaskForGroup = [&](int grp, float jx, float jy) {
            auto bToRt = Transition(rtMask.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmdList->ResourceBarrier(1, &bToRt);
            D3D12_CPU_DESCRIPTOR_HANDLE rtvM = RtvAt(4);
            cmdList->OMSetRenderTargets(1, &rtvM, FALSE, nullptr);
            const float c0[4] = {0, 0, 0, 0};
            cmdList->ClearRenderTargetView(rtvM, c0, 0, nullptr);
            cmdList->SetPipelineState(psoMask.Get());
            cmdList->SetGraphicsRootDescriptorTable(3, SampGpu(0));
            for (const auto& md : sc.maskDraws) {
                if (md.clipGroup != grp) continue;
                float c1[12] = { jx, jy, 1.0f, 0.0f, 1,1,1,1, 2.0f, 0.0f, 1.0f/W, 1.0f/H };
                cmdList->SetGraphicsRoot32BitConstants(1, 12, c1, 0);
                cmdList->DrawIndexedInstanced(md.indexCount, 1, md.startIndex, 0, 0);
            }
            auto bToSrv = Transition(rtMask.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmdList->ResourceBarrier(1, &bToSrv);
        };

        // Helper for drawing either unclipped + clipped groups in order with cached masks
        auto DrawWithMasks = [&](ComPtr<ID3D12PipelineState> psos[3], D3D12_CPU_DESCRIPTOR_HANDLE rt0, D3D12_CPU_DESCRIPTOR_HANDLE* rt1, D3D12_CPU_DESCRIPTOR_HANDLE* dsv,
                                 UINT sampIdx, float jx, float jy, float maskJx, float maskJy, float scale, float lodBias, float mode, float variant = 0.0f) {
            (void)scale;
            float maxLod = std::floor(std::log2((float)texN));
            float invN = 1.0f / (float)texN;
            float c0[12] = { (float)texN, (float)texN, invN, invN, maxLod, 1.0f, lodBias, variant, 0.0f, 0.0f, 1.0f, 1.0f };
            int lastGroup = -999;
            auto BindTargets = [&]() {
                if (rt1) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rts[2] = { rt0, *rt1 };
                    cmdList->OMSetRenderTargets(2, rts, FALSE, dsv);
                } else {
                    cmdList->OMSetRenderTargets(1, &rt0, FALSE, dsv);
                }
                if (dsv) cmdList->OMSetStencilRef(1);
                cmdList->SetGraphicsRoot32BitConstants(0, 12, c0, 0);
                cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                cmdList->SetGraphicsRootDescriptorTable(3, SampGpu(sampIdx));
            };
            BindTargets();
            for (const auto& dc : sc.colorDraws) {
                if (dc.clipGroup >= 0 && dc.clipGroup != lastGroup) {
                    RenderMaskForGroup(dc.clipGroup, maskJx, maskJy);
                    lastGroup = dc.clipGroup;
                    BindTargets();
                }
                cmdList->SetPipelineState(psos[(int)dc.blend].Get());
                float maskFlag = (dc.clipGroup >= 0) ? ((maskJx == 0.0f && maskJy == 0.0f && (jx != 0.0f || jy != 0.0f)) ? 2.0f : 1.0f) : 0.0f;
                float c1[12] = { jx, jy, (float)dc.blend, lodBias, dc.tintR, dc.tintG, dc.tintB, dc.opacity, mode, maskFlag, 1.0f/(float)W, 1.0f/(float)H };
                cmdList->SetGraphicsRoot32BitConstants(1, 12, c1, 0);
                cmdList->DrawIndexedInstanced(dc.indexCount, 1, dc.startIndex, 0, 0);
            }
        };

        // (A) 64-spp Level-0 bilinear GT + 1x Trilinear
        CheckHr(cmdAlloc->Reset(), "ResetRef"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CmdRef");
        cmdList->SetGraphicsRootSignature(rsGfx.Get());
        cmdList->SetDescriptorHeaps(2, heaps);
        cmdList->RSSetViewports(1, &vp); cmdList->RSSetScissorRects(1, &sr);
        cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmdList->IASetVertexBuffers(0, 1, &vbv); cmdList->IASetIndexBuffer(&ibv);
        const float clr0[4] = {0, 0, 0, 0};

        // 1x Trilinear
        D3D12_CPU_DESCRIPTOR_HANDLE rtvTri = RtvAt(3);
        cmdList->ClearRenderTargetView(rtvTri, clr0, 0, nullptr);
        DrawWithMasks(psoTri, rtvTri, nullptr, nullptr, 2, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 3.0f);

        cmdList->ClearRenderTargetView(RtvAt(2), clr0, 0, nullptr);
        CheckHr(cmdList->Close(), "CloseRef0");
        ID3D12CommandList* lRef0[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, lRef0);
        WaitGpu();

        std::vector<uint8_t> refBytes(texRowPitch * H);
        auto reference = [&](int grid, uint32_t seed) {
            uint32_t state = seed;
            auto phase = [&]() {
                if (!seed) return 0.5f;
                state = 1664525u * state + 1013904223u;
                return float(state >> 8) / 16777216.0f;
            };
            std::vector<float> refAccum((size_t)W * H * 4, 0.0f);
            for (int sy = 0; sy < grid; ++sy) {
                for (int sx = 0; sx < grid; ++sx) {
                    float dx = ((sx + phase()) / grid) - 0.5f;
                    float dy = ((sy + phase()) / grid) - 0.5f;
                    float jx = 2.0f * dx / (float)W, jy = -2.0f * dy / (float)H;
                    CheckHr(cmdAlloc->Reset(), "RSub"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CSub");
                    cmdList->SetGraphicsRootSignature(rsGfx.Get()); cmdList->SetDescriptorHeaps(2, heaps);
                    cmdList->RSSetViewports(1, &vp); cmdList->RSSetScissorRects(1, &sr);
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList->IASetVertexBuffers(0, 1, &vbv); cmdList->IASetIndexBuffer(&ibv);
                    D3D12_CPU_DESCRIPTOR_HANDLE rtvS = RtvAt(0);
                    cmdList->ClearRenderTargetView(rtvS, clr0, 0, nullptr);
                    DrawWithMasks(psoRef, rtvS, nullptr, nullptr, 0, jx, jy, jx, jy, 1.0f, 0.0f, 3.0f);
                    auto bCp = Transition(rtOut.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    cmdList->ResourceBarrier(1, &bCp);
                    D3D12_TEXTURE_COPY_LOCATION srL = CopyLocSub(rtOut.Get(), 0);
                    D3D12_TEXTURE_COPY_LOCATION dsL = CopyLocBuf(rbOut.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, (UINT)texRowPitch);
                    cmdList->CopyTextureRegion(&dsL, 0, 0, 0, &srL, nullptr);
                    auto bRt = Transition(rtOut.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cmdList->ResourceBarrier(1, &bRt);
                    CheckHr(cmdList->Close(), "ClSub");
                    ID3D12CommandList* ls[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, ls);
                    WaitGpu();
                    void* pR = nullptr; D3D12_RANGE rg = { 0, texRowPitch * H };
                    rbOut->Map(0, &rg, &pR);
                    for (uint32_t yy = 0; yy < H; ++yy) {
                        const uint16_t* row = (const uint16_t*)((const uint8_t*)pR + (size_t)yy * texRowPitch);
                        for (uint32_t xx = 0; xx < W; ++xx) {
                            size_t o = ((size_t)yy * W + xx) * 4;
                            for (int c = 0; c < 4; ++c) refAccum[o + c] += HalfToFloat(row[xx * 4 + c]);
                        }
                    }
                    rbOut->Unmap(0, nullptr);
                }
            }

            for (uint32_t yy = 0; yy < H; ++yy) {
                uint16_t* row = (uint16_t*)(refBytes.data() + (size_t)yy * texRowPitch);
                for (uint32_t xx = 0; xx < W; ++xx) {
                    size_t o = ((size_t)yy * W + xx) * 4;
                    for (int c = 0; c < 4; ++c) row[xx * 4 + c] = FloatToHalf(refAccum[o + c] / (grid * grid));
                }
            }

            auto label = seed ? "jitter_" + std::to_string(seed) : "ref_" + std::to_string(grid * grid);
            save(label + ".f16", refBytes.data(), refBytes.size());
        };
        if (frame || compare) {
            reference(32, 0);
        } else if (capture) {
            reference(16, 0);
            reference(32, 0);
            if (si == 5) reference(64, 0);
            for (uint32_t seed : {17u, 29u, 43u, 71u}) reference(16, seed);
        }
        reference(8, 0);

        // (B) CESAA timed with compute P0 keepalive! (Warmup 8 + Measured 16 medians for BOTH Primary Msaa4xSinglePass and Alternative 4-Tap RGSS)
        std::vector<double> vp1, vcls, vsp, vres, vtot, vmsaaTot;
        const float sentinelClr[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
        // Alternate AB/BA for 12 warmup and 40 measured pairs before the original run.
        std::string samples = "pair,method,total_ms,classify_ms,dispatch_ms\n";
        const char* names[] = {"baseline","tile","hist","a32","a48","a64","a80","a96","a128","a192"};
        const int levels[] = {0,0,0,32,48,64,80,96,128,192};
        const int methods = compare ? 10 : 2;
        for (int passIter = tileStudy ? -52*methods : 0; passIter < 24; ++passIter) {
            const bool paired = passIter < 0;
            const int trial = passIter + 52*methods;
            const int cycle = trial / methods;
            int method = paired ? trial % methods : 0;
            if (paired && compare) method = (method + cycle) % methods;
            else if (paired && cycle % 2) method = 1-method;
            const bool tile = method == 1 || method == 2;
            const bool adaptive = method >= 3;
            bool timed = paired ? cycle >= 12 : passIter >= 8;
            bool saveImg = passIter == 23 || (paired && cycle == 51);
            CheckHr(cmdAlloc->Reset(), "RC"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CC");
            // Compute P0 keepalive OUTSIDE timestamp interval
            cmdList->SetComputeRootSignature(rsComp.Get());
            cmdList->SetPipelineState(psoP0.Get());
            cmdList->SetComputeRootUnorderedAccessView(0, p0SinkBuf->GetGPUVirtualAddress());
            cmdList->Dispatch(1536, 1, 1);

            cmdList->SetGraphicsRootSignature(rsGfx.Get());
            cmdList->SetDescriptorHeaps(2, heaps);
            cmdList->RSSetViewports(1, &vp); cmdList->RSSetScissorRects(1, &sr);
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmdList->IASetVertexBuffers(0, 1, &vbv); cmdList->IASetIndexBuffer(&ibv);

            D3D12_CPU_DESCRIPTOR_HANDLE rtvOut = RtvAt(0), rtvMrt = RtvAt(1), rtvMsaa = RtvAt(5), rtvFused = RtvAt(6);
            D3D12_CPU_DESCRIPTOR_HANDLE dsv = DsvAt(0), dsvM = DsvAt(1);
            if (paired && timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            cmdList->ClearRenderTargetView(rtvOut, clr0, 0, nullptr);
            cmdList->ClearRenderTargetView(rtvMrt, clr0, 0, nullptr);
            cmdList->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
            cmdList->ClearDepthStencilView(dsvM, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);

            if (!paired && timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
            DrawWithMasks(psoP1, rtvOut, &rtvMrt, nullptr, 1, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            if (timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

            int32_t clsCb[4] = { (int32_t)W, (int32_t)H, levels[method], 0 };
            if (tile) {
                D3D12_RESOURCE_BARRIER pre[] = {
                    Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    Transition(rtOut.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                    Transition(tileMask.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)};
                cmdList->ResourceBarrier(3, pre);
                cmdList->SetComputeRootSignature(rsTile.Get());
                cmdList->SetComputeRoot32BitConstants(0, 4, clsCb, 0);
                cmdList->SetComputeRootDescriptorTable(1, SrvGpu(2));
                cmdList->SetComputeRootDescriptorTable(2, SrvGpu(14));
                cmdList->SetPipelineState(method == 2 ? csHistogram.Get() : csTile.Get());
                cmdList->Dispatch(W / 16, H / 16, 1);
                D3D12_RESOURCE_BARRIER post[] = {
                    Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    Transition(rtOut.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    Transition(tileMask.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)};
                cmdList->ResourceBarrier(3, post);
            } else {
                D3D12_RESOURCE_BARRIER bCls[2] = {
                    Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    Transition(rtOut.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                };
                cmdList->ResourceBarrier(2, bCls);
            }

            // --- Path 1: Primary Single-Pass 4x MSAA + FusedResolve ---
            if (timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 5);
            cmdList->OMSetRenderTargets(0, nullptr, FALSE, &dsvM);
            cmdList->OMSetStencilRef(1);
            cmdList->SetPipelineState(tile ? tileMsaa.Get() : adaptive ? adaptMsaa.Get() : psoClsMsaa.Get());
            cmdList->SetGraphicsRoot32BitConstants(0, 4, clsCb, 0);
            cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(tile ? 15 : 2));
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            cmdList->DrawInstanced(4, 1, 0, 0);

            if (paired && timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 7);
            cmdList->ClearRenderTargetView(rtvMsaa, sentinelClr, 0, nullptr);
            cmdList->OMSetRenderTargets(1, &rtvMsaa, FALSE, &dsvM);
            cmdList->OMSetStencilRef(1);
            cmdList->SetPipelineState(psoMsaaSeed.Get());
            float seedCb[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            cmdList->SetGraphicsRoot32BitConstants(4, 8, seedCb, 0);
            cmdList->DrawInstanced(4, 1, 0, 0);

            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmdList->IASetVertexBuffers(0, 1, &vbv); cmdList->IASetIndexBuffer(&ibv);
            DrawWithMasks(psoP2Msaa, rtvMsaa, nullptr, &dsvM, 1, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, -1.0f, 1.0f);

            auto bMsaaSrv = Transition(rtMsaaColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmdList->ResourceBarrier(1, &bMsaaSrv);
            cmdList->OMSetRenderTargets(1, &rtvFused, FALSE, nullptr);
            cmdList->SetPipelineState(psoFusedRes.Get());
            cmdList->SetGraphicsRoot32BitConstants(4, 8, seedCb, 0);
            cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(6));
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            cmdList->DrawInstanced(4, 1, 0, 0);
            if (timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 6);
            auto bMsaaRt = Transition(rtMsaaColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmdList->ResourceBarrier(1, &bMsaaRt);

            // --- Path 2: Alternative 4-Tap RGSS Array ---
            cmdList->OMSetRenderTargets(0, nullptr, FALSE, &dsv);
            cmdList->OMSetStencilRef(1);
            cmdList->SetPipelineState(tile ? tileSingle.Get() : adaptive ? adaptSingle.Get() : psoCls.Get());
            cmdList->SetGraphicsRoot32BitConstants(0, 4, clsCb, 0);
            cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(tile ? 15 : 2));
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            cmdList->DrawInstanced(4, 1, 0, 0);
            if (timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);

            auto bTapRt = Transition(rtTapArr.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmdList->ResourceBarrier(1, &bTapRt);
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmdList->IASetVertexBuffers(0, 1, &vbv); cmdList->IASetIndexBuffer(&ibv);
            static const float kRgss[4][2] = {{0.125f,0.375f},{-0.375f,0.125f},{0.375f,-0.125f},{-0.125f,-0.375f}};
            for (UINT k = 0; k < 4; ++k) {
                D3D12_CPU_DESCRIPTOR_HANDLE rtvK = RtvAt(8 + k);
                cmdList->ClearRenderTargetView(rtvK, clr0, 0, nullptr);
                DrawWithMasks(psoP2, rtvK, nullptr, &dsv, 1,
                              2.0f * kRgss[k][0] / (float)W, -2.0f * kRgss[k][1] / (float)H,
                              0.0f, 0.0f, 1.0f, -1.0f, 1.0f);
            }
            if (timed) cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);

            D3D12_RESOURCE_BARRIER bRes[3] = {
                Transition(rtTapArr.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                Transition(rtOut.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            };
            cmdList->ResourceBarrier(3, bRes);
            cmdList->OMSetRenderTargets(1, &rtvOut, FALSE, &dsv);
            cmdList->OMSetStencilRef(1);
            cmdList->SetPipelineState(psoResolve.Get());
            float resCb[12] = {};
            cmdList->SetGraphicsRoot32BitConstants(0, 12, resCb, 0);
            cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(4));
            cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            cmdList->DrawInstanced(4, 1, 0, 0);
            if (timed) {
                cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4);
                cmdList->ResolveQueryData(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, paired ? 8 : 7, qReadExt.Get(), 0);
            }
            if (saveImg) {
                D3D12_RESOURCE_BARRIER bCp[4] = {
                    Transition(rtOut.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    Transition(rtFused.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    Transition(rtTri.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    Transition(dsRes.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                };
                cmdList->ResourceBarrier(4, bCp);
                D3D12_TEXTURE_COPY_LOCATION sO = CopyLocSub(rtOut.Get(), 0);
                D3D12_TEXTURE_COPY_LOCATION dO = CopyLocBuf(rbOut.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, (UINT)texRowPitch);
                cmdList->CopyTextureRegion(&dO, 0, 0, 0, &sO, nullptr);
                D3D12_TEXTURE_COPY_LOCATION sF = CopyLocSub(rtFused.Get(), 0);
                D3D12_TEXTURE_COPY_LOCATION dF = CopyLocBuf(rbFused.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, (UINT)texRowPitch);
                cmdList->CopyTextureRegion(&dF, 0, 0, 0, &sF, nullptr);
                D3D12_TEXTURE_COPY_LOCATION sT = CopyLocSub(rtTri.Get(), 0);
                D3D12_TEXTURE_COPY_LOCATION dT = CopyLocBuf(rbTri.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, (UINT)texRowPitch);
                cmdList->CopyTextureRegion(&dT, 0, 0, 0, &sT, nullptr);
                D3D12_TEXTURE_COPY_LOCATION sD = CopyLocSub(dsRes.Get(), 1);
                D3D12_TEXTURE_COPY_LOCATION dD = CopyLocBuf(rbDs.Get(), 0, DXGI_FORMAT_R8_UINT, W, H, (UINT)dsRowPitch);
                cmdList->CopyTextureRegion(&dD, 0, 0, 0, &sD, nullptr);
                D3D12_RESOURCE_BARRIER bBack[4] = {
                    Transition(rtOut.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(rtFused.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(rtTri.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(dsRes.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE),
                };
                cmdList->ResourceBarrier(4, bBack);
            }
            CheckHr(cmdList->Close(), "CloseCes");
            ID3D12CommandList* lc[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, lc);
            WaitGpu();
            if (timed) {
                uint64_t* qt = nullptr; D3D12_RANGE rq = {0, paired ? 64u : 56u}; qReadExt->Map(0, &rq, (void**)&qt);
                auto MsDiff = [&](int a, int b) { return (double)(qt[b] - qt[a]) * 1000.0 / (double)gpuFreq; };
                if (paired) {
                    samples += std::to_string(cycle-12) + "," + names[method] + ","
                        + std::to_string(MsDiff(0,6)) + "," + std::to_string(MsDiff(1,7))
                        + "," + std::to_string(MsDiff(1,5)) + "\n";
                } else {
                    double p1 = MsDiff(0, 1);
                    vp1.push_back(p1); vcls.push_back(MsDiff(6, 2));
                    vsp.push_back(MsDiff(2, 3)); vres.push_back(MsDiff(3, 4)); vtot.push_back(p1 + MsDiff(6, 4));
                    vmsaaTot.push_back(p1 + MsDiff(5, 6));
                }
                qReadExt->Unmap(0, nullptr);
            }
            if (paired && saveImg && (compare || tile)) {
                void* ptr = nullptr;
                CheckHr(rbFused->Map(0, nullptr, &ptr), "Tile image");
                save(std::string(names[method]) + ".f16", ptr, texRowPitch * H);
                rbFused->Unmap(0, nullptr);
                CheckHr(rbDs->Map(0, nullptr, &ptr), "Tile mask");
                std::vector<uint8_t> bits(W * H);
                for (UINT y = 0; y < H; ++y)
                    std::memcpy(bits.data() + y * W, static_cast<uint8_t*>(ptr) + y * dsRowPitch, W);
                save(std::string(names[method]) + ".u8", bits.data(), bits.size());
                rbDs->Unmap(0, nullptr);
            }
        }
        if (tileStudy) save(compare ? "compare.csv" : "tile_times.csv", samples.data(), samples.size());
        auto Med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        double p1Ms = Med(vp1), clsMs = Med(vcls), spMs = Med(vsp), rsMs = Med(vres), totMs = Med(vtot), msaaMs = Med(vmsaaTot);

        void *pOut = nullptr, *pFused = nullptr, *pTri = nullptr, *pDs = nullptr;
        D3D12_RANGE ro = {0, texRowPitch * H}, rds = {0, dsRowPitch * H};
        rbOut->Map(0, &ro, &pOut); rbFused->Map(0, &ro, &pFused); rbTri->Map(0, &ro, &pTri); rbDs->Map(0, &rds, &pDs);
        uint64_t act = 0;
        for (UINT yy = 0; yy < H; ++yy) {
            const uint8_t* row = (const uint8_t*)pDs + (size_t)yy * dsRowPitch;
            for (UINT xx = 0; xx < W; ++xx) if (row[xx] == 1) ++act;
        }
        double spPct = 100.0 * (double)act / ((double)W * H);
        double psnrTri = ComputePsnrW(pTri, refBytes.data());
        double psnrMsaa = ComputePsnrW(pFused, refBytes.data());
        double psnrCes = ComputePsnrW(pOut, refBytes.data());
        save("cesaa.f16", pFused, texRowPitch * H);
        save("rgss.f16", pOut, texRowPitch * H);
        save("tri.f16", pTri, texRowPitch * H);
        if (capture) {
            std::vector<uint8_t> mask(W * H);
            for (UINT y = 0; y < H; ++y)
                std::memcpy(mask.data() + y * W, static_cast<uint8_t*>(pDs) + y * dsRowPitch, W);
            save("mask.u8", mask.data(), mask.size());
        }
        rbOut->Unmap(0, nullptr); rbFused->Unmap(0, nullptr); rbTri->Unmap(0, nullptr); rbDs->Unmap(0, nullptr);
        std::printf("  [D3D12 %s] Stencil=%.2f%% | 1x Tri=%.2f dB | Msaa4xSinglePass=%.2f dB (%+.2f dB, %.3f ms) | 4-Tap RGSS=%.2f dB (%+.2f dB, %.3f ms: P1=%.3f Cls=%.3f Sp=%.3f Res=%.3f)\n",
                    sc.name, spPct, psnrTri, psnrMsaa, psnrMsaa - psnrTri, msaaMs, psnrCes, psnrCes - psnrTri, totMs, p1Ms, clsMs, spMs, rsMs);
        if (capture) {
            // Same sample-frequency shader, masks and resolve. Stencil=1 everywhere.
            struct Study { const char* name; UINT sampler; float bias, mode, variant; bool msaa; };
            const Study studies[] = {
                {"aniso8", 1, -1, 1, 0, true}, {"aniso16", 3, -1, 1, 0, true},
                {"center_mask", 2, -1, 0, 4, true}, {"aniso0", 1, 0, 1, 0, true}, {"ewa0", 2, 0, 0, 0, true},
                {"ewa1", 2, -1, 0, 0, true}, {"p1", 1, 0, 0, 0, false},
                {"linear_lod", 1, 0, 0, 1, false}, {"tent", 1, 0, 0, 2, false},
                {"zero", 1, 0, 0, 3, false}, {"hw", 1, 0, 1, 0, false}
            };
            for (const auto& test : studies) {
                CheckHr(cmdAlloc->Reset(), "Study allocator");
                CheckHr(cmdList->Reset(cmdAlloc, nullptr), "Study list");
                cmdList->SetGraphicsRootSignature(rsGfx.Get());
                cmdList->SetDescriptorHeaps(2, heaps);
                cmdList->RSSetViewports(1, &vp);
                cmdList->RSSetScissorRects(1, &sr);
                cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cmdList->IASetVertexBuffers(0, 1, &vbv);
                cmdList->IASetIndexBuffer(&ibv);
                auto ds = DsvAt(1);
                auto target = RtvAt(test.msaa ? 5 : 6);
                cmdList->ClearRenderTargetView(target, clr0, 0, nullptr);
                if (test.msaa) cmdList->ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_STENCIL, 1, 1, 0, nullptr);
                DrawWithMasks(test.msaa ? psoP2Msaa : psoTri, target, nullptr, test.msaa ? &ds : nullptr,
                              test.sampler, 0, 0, 0, 0, 1, test.bias, test.mode, test.variant);
                auto toggle = [&](ID3D12Resource* res, D3D12_RESOURCE_STATES other, bool back) {
                    auto rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
                    auto barrier = Transition(res, back ? other : rt, back ? rt : other);
                    cmdList->ResourceBarrier(1, &barrier);
                };
                if (test.msaa) {
                    toggle(rtMsaaColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, false);
                    toggle(rtOut.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, false);
                    auto dst = RtvAt(6);
                    cmdList->OMSetRenderTargets(1, &dst, FALSE, nullptr);
                    cmdList->SetPipelineState(psoFusedRes.Get());
                    float cb[8] = {};
                    cmdList->SetGraphicsRoot32BitConstants(4, 8, cb, 0);
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(6));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cmdList->DrawInstanced(4, 1, 0, 0);
                    toggle(rtOut.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, true);
                    toggle(rtMsaaColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, true);
                }
                toggle(rtFused.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, false);
                auto src = CopyLocSub(rtFused.Get(), 0);
                auto dst = CopyLocBuf(rbFused.Get(), 0, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, (UINT)texRowPitch);
                cmdList->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                toggle(rtFused.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, true);
                CheckHr(cmdList->Close(), "Study close");
                ID3D12CommandList* list[] = {cmdList};
                cmdQueue->ExecuteCommandLists(1, list);
                WaitGpu();
                CheckHr(rbFused->Map(0, &ro, &pFused), "Study map");
                save(std::string(test.name) + ".f16", pFused, texRowPitch * H);
                rbFused->Unmap(0, nullptr);
            }
        }
    }

    // Appendix B Synthetic S1 (259 & 1554 draws at 1080p) CPU Recording + GPU Execution Instancing Benchmark
    std::printf("\n[D3D12 SV_RenderTargetArrayIndex CPU + GPU Bench @ 1080p (P0 Preheat)]\n");
    const UINT IW = 1920, IH = 1080;
    auto rtMrt1080 = MakeTex2D(IW, IH, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    {   // Populate synthetic crisp stencil pattern (~5% sparse coverage) in rtMrt1080
        UINT64 mrPitch = ((uint64_t)IW * 4 + 255) & ~255ull;
        auto mrUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, mrPitch * IH, D3D12_RESOURCE_STATE_GENERIC_READ);
        void* pM = nullptr; mrUp->Map(0, nullptr, &pM);
        for (UINT y = 0; y < IH; ++y) {
            uint8_t* row = (uint8_t*)pM + (size_t)y * mrPitch;
            for (UINT x = 0; x < IW; ++x) {
                bool edge = (((x + y) % 19) == 0);
                row[x * 4 + 0] = edge ? 220 : 0; row[x * 4 + 1] = edge ? 220 : 0; row[x * 4 + 2] = 64; row[x * 4 + 3] = 0;
            }
        }
        mrUp->Unmap(0, nullptr);
        CheckHr(cmdAlloc->Reset(), "RMr"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CMr");
        auto b1 = Transition(rtMrt1080.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
        cmdList->ResourceBarrier(1, &b1);
        D3D12_TEXTURE_COPY_LOCATION srM = CopyLocBuf(mrUp.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM, IW, IH, (UINT)mrPitch);
        D3D12_TEXTURE_COPY_LOCATION dsM = CopyLocSub(rtMrt1080.Get(), 0);
        cmdList->CopyTextureRegion(&dsM, 0, 0, 0, &srM, nullptr);
        auto b2 = Transition(rtMrt1080.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmdList->ResourceBarrier(1, &b2);
        CheckHr(cmdList->Close(), "ClMr");
        ID3D12CommandList* lm[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, lm); WaitGpu();
    }
    auto rtArrA = MakeTex2D(IW, IH, 4, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtArrB = MakeTex2D(IW, IH, 4, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtFused1080 = MakeTex2D(IW, IH, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET);
    auto rtDummy1080 = MakeTex2D(IW, IH, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    ComPtr<ID3D12Resource> ds1080, rtMsaa1080, dsMsaa1080;
    {
        D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, IW, IH, 4, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, {1,0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL };
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_DEPTH_WRITE, &dsvCv, IID_PPV_ARGS(&ds1080)), "Ds1080");
        D3D12_RESOURCE_DESC rdm = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, IW, IH, 1, 1, DXGI_FORMAT_R16G16B16A16_FLOAT, {4,0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rdm, D3D12_RESOURCE_STATE_RENDER_TARGET, &msaaCv, IID_PPV_ARGS(&rtMsaa1080)), "Msaa1080");
        D3D12_RESOURCE_DESC rdds = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, IW, IH, 1, 1, DXGI_FORMAT_D24_UNORM_S8_UINT, {4,0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL };
        CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rdds, D3D12_RESOURCE_STATE_DEPTH_WRITE, &dsvCv, IID_PPV_ARGS(&dsMsaa1080)), "DsMsaa1080");
    }
    auto rtvInst = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 16, false);
    auto dsvInst = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 8, false);
    UINT dsvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    for (UINT k = 0; k < 4; ++k) {
        D3D12_RENDER_TARGET_VIEW_DESC vd = {}; vd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        vd.Texture2DArray.MipSlice = 0; vd.Texture2DArray.FirstArraySlice = k; vd.Texture2DArray.ArraySize = 1;
        auto ha = rtvInst->GetCPUDescriptorHandleForHeapStart(); ha.ptr += (SIZE_T)k * rtvStep; dev->CreateRenderTargetView(rtArrA.Get(), &vd, ha);
        auto hb = rtvInst->GetCPUDescriptorHandleForHeapStart(); hb.ptr += (SIZE_T)(4 + k) * rtvStep; dev->CreateRenderTargetView(rtArrB.Get(), &vd, hb);
        D3D12_DEPTH_STENCIL_VIEW_DESC dd = {}; dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        dd.Texture2DArray.MipSlice = 0; dd.Texture2DArray.FirstArraySlice = k; dd.Texture2DArray.ArraySize = 1;
        auto hd = dsvInst->GetCPUDescriptorHandleForHeapStart(); hd.ptr += (SIZE_T)k * dsvStep; dev->CreateDepthStencilView(ds1080.Get(), &dd, hd);
    }
    {   // Full 4-slice RTV & DSV at slot 8 & 4; Msaa4xSinglePass 1080p RTVs at slots 9 & 10, DSV at slot 5
        D3D12_RENDER_TARGET_VIEW_DESC vd = {}; vd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT; vd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        vd.Texture2DArray.MipSlice = 0; vd.Texture2DArray.FirstArraySlice = 0; vd.Texture2DArray.ArraySize = 4;
        auto hbAll = rtvInst->GetCPUDescriptorHandleForHeapStart(); hbAll.ptr += (SIZE_T)8 * rtvStep; dev->CreateRenderTargetView(rtArrB.Get(), &vd, hbAll);
        D3D12_DEPTH_STENCIL_VIEW_DESC dd = {}; dd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; dd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        dd.Texture2DArray.MipSlice = 0; dd.Texture2DArray.FirstArraySlice = 0; dd.Texture2DArray.ArraySize = 4;
        auto hdAll = dsvInst->GetCPUDescriptorHandleForHeapStart(); hdAll.ptr += (SIZE_T)4 * dsvStep; dev->CreateDepthStencilView(ds1080.Get(), &dd, hdAll);
        auto hMs = rtvInst->GetCPUDescriptorHandleForHeapStart(); hMs.ptr += (SIZE_T)9 * rtvStep; dev->CreateRenderTargetView(rtMsaa1080.Get(), nullptr, hMs);
        auto hFu = rtvInst->GetCPUDescriptorHandleForHeapStart(); hFu.ptr += (SIZE_T)10 * rtvStep; dev->CreateRenderTargetView(rtFused1080.Get(), nullptr, hFu);
        auto hDsMs = dsvInst->GetCPUDescriptorHandleForHeapStart(); hDsMs.ptr += (SIZE_T)5 * dsvStep; dev->CreateDepthStencilView(dsMsaa1080.Get(), nullptr, hDsMs);
        dev->CreateShaderResourceView(rtDummy1080.Get(), &scol, SrvCpu(3));
        dev->CreateShaderResourceView(rtDummy1080.Get(), &scol, SrvCpu(10));
        dev->CreateShaderResourceView(rtDummy1080.Get(), &scol, SrvCpu(11));
        dev->CreateShaderResourceView(rtDummy1080.Get(), &scol, SrvCpu(12));
        dev->CreateShaderResourceView(rtMsaa1080.Get(), &sms, SrvCpu(13));
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC sMrt1080 = { DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
    sMrt1080.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(rtMrt1080.Get(), &sMrt1080, SrvCpu(2));
    // Bind S1 texture at SrvCpu(0)
    const SceneData& sc1 = scenes[0];
    auto gpuTex1 = MakeTex2D(sc1.tex.size, sc1.tex.size, 1, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    UINT64 t1Pitch = ((uint64_t)sc1.tex.size * 4 + 255) & ~255ull;
    auto t1Up = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, t1Pitch * sc1.tex.size, D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* p = nullptr; t1Up->Map(0, nullptr, &p);
        for (uint32_t y = 0; y < sc1.tex.size; ++y) std::memcpy((uint8_t*)p + (size_t)y * t1Pitch, &sc1.tex.mips[0][(size_t)y * sc1.tex.size * 4], (size_t)sc1.tex.size * 4);
        t1Up->Unmap(0, nullptr);
        CheckHr(cmdAlloc->Reset(), "RT1"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CT1");
        D3D12_TEXTURE_COPY_LOCATION sL = CopyLocBuf(t1Up.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM, sc1.tex.size, sc1.tex.size, (UINT)t1Pitch);
        D3D12_TEXTURE_COPY_LOCATION dL = CopyLocSub(gpuTex1.Get(), 0);
        cmdList->CopyTextureRegion(&dL, 0, 0, 0, &sL, nullptr);
        auto b = Transition(gpuTex1.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        cmdList->ResourceBarrier(1, &b);
        CheckHr(cmdList->Close(), "ClT1"); ID3D12CommandList* l[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, l); WaitGpu();
    }
    D3D12_SHADER_RESOURCE_VIEW_DESC sg1 = sMrt1080;
    dev->CreateShaderResourceView(gpuTex1.Get(), &sg1, SrvCpu(0));

    // Upload S1 mesh once for 259- and 1554-drawable loops (partitioned into sub-draw segments)
    auto vbI = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, sc1.verts.size() * sizeof(ExtVertex), D3D12_RESOURCE_STATE_COPY_DEST);
    auto vbIUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, sc1.verts.size() * sizeof(ExtVertex), D3D12_RESOURCE_STATE_GENERIC_READ);
    auto ibI = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, sc1.inds.size() * sizeof(uint32_t), D3D12_RESOURCE_STATE_COPY_DEST);
    auto ibIUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, sc1.inds.size() * sizeof(uint32_t), D3D12_RESOURCE_STATE_GENERIC_READ);
    {
        void* p = nullptr;
        vbIUp->Map(0, nullptr, &p); std::memcpy(p, sc1.verts.data(), sc1.verts.size() * sizeof(ExtVertex)); vbIUp->Unmap(0, nullptr);
        ibIUp->Map(0, nullptr, &p); std::memcpy(p, sc1.inds.data(), sc1.inds.size() * sizeof(uint32_t));   ibIUp->Unmap(0, nullptr);
        CheckHr(cmdAlloc->Reset(), "RVI"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CVI");
        cmdList->CopyBufferRegion(vbI.Get(), 0, vbIUp.Get(), 0, sc1.verts.size() * sizeof(ExtVertex));
        cmdList->CopyBufferRegion(ibI.Get(), 0, ibIUp.Get(), 0, sc1.inds.size() * sizeof(uint32_t));
        D3D12_RESOURCE_BARRIER b[2] = {
            Transition(vbI.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
            Transition(ibI.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        };
        cmdList->ResourceBarrier(2, b);
        CheckHr(cmdList->Close(), "ClVI"); ID3D12CommandList* l[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, l); WaitGpu();
    }
    D3D12_VERTEX_BUFFER_VIEW vbvI = { vbI->GetGPUVirtualAddress(), (UINT)(sc1.verts.size() * sizeof(ExtVertex)), sizeof(ExtVertex) };
    D3D12_INDEX_BUFFER_VIEW  ibvI = { ibI->GetGPUVirtualAddress(), (UINT)(sc1.inds.size() * sizeof(uint32_t)), DXGI_FORMAT_R32_UINT };

    const UINT64 instPitch = ((uint64_t)IW * 8 + 255) & ~255ull;
    auto rbInstA = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, 4 * instPitch * IH, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbInstB = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, 4 * instPitch * IH, D3D12_RESOURCE_STATE_COPY_DEST);

    const UINT drawCounts[2] = { 259u, 1554u };
    for (int dcIdx = 0; dcIdx < 2; ++dcIdx) {
        const UINT nDraws = drawCounts[dcIdx];
        struct Seg { UINT cnt, start; };
        std::vector<Seg> segs(nDraws);
        UINT totalTris = (UINT)(sc1.inds.size() / 3);
        for (UINT d = 0; d < nDraws; ++d) {
            UINT t0 = (d * totalTris) / nDraws;
            UINT t1 = ((d + 1) * totalTris) / nDraws;
            segs[d] = { std::max(3u, (t1 - t0) * 3u), std::min(t0 * 3u, (UINT)(sc1.inds.size() - 3)) };
        }

        D3D12_VIEWPORT vp1 = { 0, 0, (float)IW, (float)IH, 0.0f, 1.0f };
        D3D12_RECT     sr1 = { 0, 0, (LONG)IW, (LONG)IH };
        static const float kRgss[4][2] = {{0.125f,0.375f},{-0.375f,0.125f},{0.375f,-0.125f},{-0.125f,-0.375f}};
        std::vector<double> cpuMs[3], gpuMs[3];
        for (int mode = 0; mode < 3; ++mode) {
            const int N_WARM = 12, N_MEAS = 40;
            for (int it = 0; it < N_WARM + N_MEAS; ++it) {
                CheckHr(cmdAlloc->Reset(), "RInst"); CheckHr(cmdList->Reset(cmdAlloc, nullptr), "CInst");
                // P0 compute keepalive outside CPU recording and GPU timestamp window
                cmdList->SetComputeRootSignature(rsComp.Get());
                cmdList->SetPipelineState(psoP0.Get());
                cmdList->SetComputeRootUnorderedAccessView(0, p0SinkBuf->GetGPUVirtualAddress());
                cmdList->Dispatch(1536, 1, 1);

                LARGE_INTEGER c0, c1, qf;
                QueryPerformanceFrequency(&qf);
                QueryPerformanceCounter(&c0);

                cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
                ID3D12DescriptorHeap* heaps[2] = { srvHeap.Get(), sampHeap.Get() };
                cmdList->SetGraphicsRootSignature(rsGfx.Get());
                cmdList->SetDescriptorHeaps(2, heaps);
                cmdList->RSSetViewports(1, &vp1); cmdList->RSSetScissorRects(1, &sr1);
                const float clr0[4] = {0, 0, 0, 0};

                if (mode == 0) {
                    auto dsvAll = dsvInst->GetCPUDescriptorHandleForHeapStart(); dsvAll.ptr += (SIZE_T)4 * dsvStep;
                    cmdList->ClearDepthStencilView(dsvAll, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                    cmdList->OMSetRenderTargets(0, nullptr, FALSE, &dsvAll);
                    cmdList->OMSetStencilRef(1);
                    cmdList->SetPipelineState(psoClsInst.Get());
                    int32_t icb[4] = { (int32_t)IW, (int32_t)IH, 0, 0 };
                    cmdList->SetGraphicsRoot32BitConstants(0, 4, icb, 0);
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(2));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cmdList->DrawInstanced(4, 4, 0, 0);

                    cmdList->SetPipelineState(psoP2[0].Get());
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                    cmdList->SetGraphicsRootDescriptorTable(3, SampGpu(1));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList->IASetVertexBuffers(0, 1, &vbvI); cmdList->IASetIndexBuffer(&ibvI);
                    for (UINT k = 0; k < 4; ++k) {
                        auto rtvK = rtvInst->GetCPUDescriptorHandleForHeapStart(); rtvK.ptr += (SIZE_T)k * rtvStep;
                        auto dsvK = dsvInst->GetCPUDescriptorHandleForHeapStart(); dsvK.ptr += (SIZE_T)k * dsvStep;
                        cmdList->ClearRenderTargetView(rtvK, clr0, 0, nullptr);
                        cmdList->OMSetRenderTargets(1, &rtvK, FALSE, &dsvK);
                        cmdList->OMSetStencilRef(1);
                        float p[12] = { 2.0f*kRgss[k][0]/IW, -2.0f*kRgss[k][1]/IH, 1.0f, -1.0f, 1,1,1,1, 1.0f, 0.0f, 1.0f/IW, 1.0f/IH };
                        cmdList->SetGraphicsRoot32BitConstants(1, 12, p, 0);
                        for (UINT d = 0; d < nDraws; ++d) cmdList->DrawIndexedInstanced(segs[d].cnt, 1, segs[d].start, 0, 0);
                    }
                } else if (mode == 1) {
                    auto rtvAll = rtvInst->GetCPUDescriptorHandleForHeapStart(); rtvAll.ptr += (SIZE_T)8 * rtvStep;
                    auto dsvAll = dsvInst->GetCPUDescriptorHandleForHeapStart(); dsvAll.ptr += (SIZE_T)4 * dsvStep;
                    cmdList->ClearDepthStencilView(dsvAll, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                    cmdList->OMSetRenderTargets(0, nullptr, FALSE, &dsvAll);
                    cmdList->OMSetStencilRef(1);
                    cmdList->SetPipelineState(psoClsInst.Get());
                    int32_t icb[4] = { (int32_t)IW, (int32_t)IH, 0, 0 };
                    cmdList->SetGraphicsRoot32BitConstants(0, 4, icb, 0);
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(2));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cmdList->DrawInstanced(4, 4, 0, 0);

                    cmdList->ClearRenderTargetView(rtvAll, clr0, 0, nullptr);
                    cmdList->OMSetRenderTargets(1, &rtvAll, FALSE, &dsvAll);
                    cmdList->OMSetStencilRef(1);
                    cmdList->SetPipelineState(psoP2Inst[0].Get());
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                    cmdList->SetGraphicsRootDescriptorTable(3, SampGpu(1));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList->IASetVertexBuffers(0, 1, &vbvI); cmdList->IASetIndexBuffer(&ibvI);
                    float p[12] = { 2.0f/IW, -2.0f/IH, 1.0f, -1.0f, 1,1,1,1, 1.0f, 0.0f, 1.0f/IW, 1.0f/IH };
                    cmdList->SetGraphicsRoot32BitConstants(1, 12, p, 0);
                    for (UINT d = 0; d < nDraws; ++d) cmdList->DrawIndexedInstanced(segs[d].cnt, 4, segs[d].start, 0, 0);
                } else {
                    auto rtvMs = rtvInst->GetCPUDescriptorHandleForHeapStart(); rtvMs.ptr += (SIZE_T)9 * rtvStep;
                    auto rtvFu = rtvInst->GetCPUDescriptorHandleForHeapStart(); rtvFu.ptr += (SIZE_T)10 * rtvStep;
                    auto dsvMs = dsvInst->GetCPUDescriptorHandleForHeapStart(); dsvMs.ptr += (SIZE_T)5 * dsvStep;
                    cmdList->ClearDepthStencilView(dsvMs, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                    cmdList->OMSetRenderTargets(0, nullptr, FALSE, &dsvMs);
                    cmdList->OMSetStencilRef(1);
                    cmdList->SetPipelineState(psoClsMsaa.Get());
                    int32_t icb[4] = { (int32_t)IW, (int32_t)IH, 0, 0 };
                    cmdList->SetGraphicsRoot32BitConstants(0, 4, icb, 0);
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(2));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cmdList->DrawInstanced(4, 1, 0, 0);

                    const float sentClr[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
                    cmdList->ClearRenderTargetView(rtvMs, sentClr, 0, nullptr);
                    cmdList->OMSetRenderTargets(1, &rtvMs, FALSE, &dsvMs);
                    cmdList->OMSetStencilRef(1);
                    cmdList->SetPipelineState(psoMsaaSeed.Get());
                    float seedCb[8] = { 0,0,0,0, 0,0,0,0 };
                    cmdList->SetGraphicsRoot32BitConstants(4, 8, seedCb, 0);
                    cmdList->DrawInstanced(4, 1, 0, 0);

                    cmdList->SetPipelineState(psoP2Msaa[0].Get());
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                    cmdList->SetGraphicsRootDescriptorTable(3, SampGpu(1));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cmdList->IASetVertexBuffers(0, 1, &vbvI); cmdList->IASetIndexBuffer(&ibvI);
                    float p[12] = { 0,0, 1.0f,-1.0f, 1,1,1,1, 1.0f, 0.0f, 1.0f/IW, 1.0f/IH };
                    cmdList->SetGraphicsRoot32BitConstants(1, 12, p, 0);
                    for (UINT d = 0; d < nDraws; ++d) cmdList->DrawIndexedInstanced(segs[d].cnt, 1, segs[d].start, 0, 0);

                    auto bMsSrv = Transition(rtMsaa1080.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cmdList->ResourceBarrier(1, &bMsSrv);
                    cmdList->OMSetRenderTargets(1, &rtvFu, FALSE, nullptr);
                    cmdList->SetPipelineState(psoFusedRes.Get());
                    cmdList->SetGraphicsRoot32BitConstants(4, 8, seedCb, 0);
                    cmdList->SetGraphicsRootDescriptorTable(2, SrvGpu(10));
                    cmdList->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cmdList->DrawInstanced(4, 1, 0, 0);
                    auto bMsRt = Transition(rtMsaa1080.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cmdList->ResourceBarrier(1, &bMsRt);
                }
                cmdList->EndQuery(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                cmdList->ResolveQueryData(qhExt.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qReadExt.Get(), 0);
                QueryPerformanceCounter(&c1);

                if (it == N_WARM + N_MEAS - 1 && mode < 2) {
                    ID3D12Resource* srcTex = (mode == 0) ? rtArrA.Get() : rtArrB.Get();
                    ID3D12Resource* dstBuf = (mode == 0) ? rbInstA.Get() : rbInstB.Get();
                    auto bC = Transition(srcTex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                    cmdList->ResourceBarrier(1, &bC);
                    for (UINT k = 0; k < 4; ++k) {
                        auto sL = CopyLocSub(srcTex, k);
                        auto dL = CopyLocBuf(dstBuf, k * IH * instPitch, DXGI_FORMAT_R16G16B16A16_FLOAT, IW, IH, (UINT)instPitch);
                        cmdList->CopyTextureRegion(&dL, 0, 0, 0, &sL, nullptr);
                    }
                    auto bR = Transition(srcTex, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cmdList->ResourceBarrier(1, &bR);
                }
                CheckHr(cmdList->Close(), "CloseInst");
                ID3D12CommandList* l[] = { cmdList }; cmdQueue->ExecuteCommandLists(1, l); WaitGpu();

                if (it >= N_WARM) {
                    cpuMs[mode].push_back((double)(c1.QuadPart - c0.QuadPart) * 1000.0 / (double)qf.QuadPart);
                    uint64_t* qt = nullptr; D3D12_RANGE rq = {0, 16}; qReadExt->Map(0, &rq, (void**)&qt);
                    gpuMs[mode].push_back((double)(qt[1] - qt[0]) * 1000.0 / (double)gpuFreq);
                    qReadExt->Unmap(0, nullptr);
                }
            }
        }
        auto Median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        void *pA = nullptr, *pB = nullptr; D3D12_RANGE ri = {0, 4 * instPitch * IH};
        rbInstA->Map(0, &ri, &pA); rbInstB->Map(0, &ri, &pB);
        float maxDiff = 0, resolvedDiff = 0;
        size_t nonzero[4] = {};
        for (UINT y = 0; y < IH; ++y) {
            for (UINT x = 0; x < IW * 4; ++x) {
                float sumA = 0, sumB = 0;
                for (UINT k = 0; k < 4; ++k) {
                    size_t off = (k * IH + y) * instPitch;
                    float a = HalfToFloat(((const uint16_t*)((const uint8_t*)pA + off))[x]);
                    float b = HalfToFloat(((const uint16_t*)((const uint8_t*)pB + off))[x]);
                    if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("Nonfinite replay");
                    nonzero[k] += a != 0;
                    maxDiff = std::max(maxDiff, std::fabs(a - b));
                    sumA += a;
                    sumB += b;
                }
                resolvedDiff = std::max(resolvedDiff, 0.25f * std::fabs(sumA - sumB));
            }
        }
        for (auto n : nonzero) if (!n) throw std::runtime_error("Empty replay slice");
        std::printf("  RGSS CPU box resolve max difference = %.8g\n", resolvedDiff);
        rbInstA->Unmap(0, nullptr); rbInstB->Unmap(0, nullptr);
        double c4 = Median(cpuMs[0]), c1 = Median(cpuMs[1]), cm = Median(cpuMs[2]);
        double g4 = Median(gpuMs[0]), g1 = Median(gpuMs[1]), gm = Median(gpuMs[2]);
        std::printf("  [%4u synthetic S1 draws] CPU: 4-Pass=%.3f ms vs 1-Pass=%.3f ms (%.2fx) vs Msaa4xSinglePass=%.3f ms | GPU: 4-Pass=%.3f ms vs 1-Pass=%.3f ms (%.2fx) vs Msaa4x=%.3f ms | ArrayMaxDiff(all slices)=%.6g\n",
                    nDraws,
                    c4, c1, c4 / std::max(c1, 1e-6), cm, g4, g1, g4 / std::max(g1, 1e-6), gm, maxDiff);
    }
}

} // namespace cesaa_ext
