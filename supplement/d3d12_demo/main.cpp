// Standalone Headless Direct3D 12 + SM 6.6 HLSL Verification Host for CESAA.
// Released under the MIT License (see ../../LICENSE).
//
// Zero third-party dependencies (Windows SDK d3d12.lib + dxgi.lib + dxcompiler.lib only).
// Directly compiles the supplemental HLSL files in ../shaders/ at runtime via IDxcCompiler3,
// executes Pass 1 (Calibrated-EWA + Conflict MRT) plus BOTH the Primary single-pass 4x MSAA
// FusedResolve pipeline (VsExtMsaa + PsSparseMsaaSeedClear + PsSparseMsaaFusedResolve) and
// the alternative Eq. (14) 4-tap RGSS array / SV_RenderTargetArrayIndex instancing path
// across procedural suites S1-S6 (1280x720 linear RGBA16F), measuring hardware GPU timestamps
// and verifying active stencil % + PSNR-W against midpoint 64-spp (8x8) Level-0 references.

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <dxcapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
namespace fs = std::filesystem;

static void CheckHr(HRESULT hr, const char* what) {
    if (FAILED(hr)) {
        std::fprintf(stderr, "FATAL HRESULT 0x%08X at %s\n", (unsigned)hr, what);
        std::exit(1);
    }
}

static uint16_t FloatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | (exp << 10) | mant);
}

static float HalfToFloat(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = (float)mant / 1024.0f * (1.0f / 16384.0f);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

static float LinearToSrgb(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    return (x <= 0.0031308f) ? (12.92f * x) : (1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f);
}

static float SrgbToLinear(float x) {
    x = std::clamp(x, 0.0f, 1.0f);
    return (x <= 0.04045f) ? (x / 12.92f) : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

static float MitchellWeight(float x) {
    float ax = std::abs(x);
    const float b = 1.0f / 3.0f, c = 1.0f / 3.0f;
    if (ax < 1.0f) {
        return ((12.0f - 9.0f * b - 6.0f * c) * ax * ax * ax
              + (-18.0f + 12.0f * b + 6.0f * c) * ax * ax
              + (6.0f - 2.0f * b)) / 6.0f;
    }
    if (ax < 2.0f) {
        return ((-b - 6.0f * c) * ax * ax * ax
              + (6.0f * b + 30.0f * c) * ax * ax
              + (-12.0f * b - 48.0f * c) * ax
              + (8.0f * b + 24.0f * c)) / 6.0f;
    }
    return 0.0f;
}

static D3D12_RESOURCE_BARRIER Transition(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    return b;
}

static std::string LoadText(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "Missing shader file: %s\n", p.string().c_str());
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

static std::vector<uint8_t> CompileHlsl(
    IDxcCompiler3* compiler,
    IDxcUtils* utils,
    IDxcIncludeHandler* incHandler,
    const std::string& source,
    const wchar_t* name,
    const wchar_t* entry,
    const wchar_t* target
) {
    DxcBuffer buf = { source.data(), source.size(), DXC_CP_UTF8 };
    const wchar_t* args[] = {
        name, L"-E", entry, L"-T", target, L"-HV", L"2021", L"-O3"
    };
    ComPtr<IDxcResult> res;
    CheckHr(compiler->Compile(&buf, args, _countof(args), incHandler, IID_PPV_ARGS(&res)), "IDxcCompiler3::Compile");
    ComPtr<IDxcBlobUtf8> errs;
    res->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&errs), nullptr);
    HRESULT status = S_OK;
    res->GetStatus(&status);
    if (FAILED(status)) {
        std::fprintf(stderr, "DXC error [%ls:%ls]:\n%s\n", name, entry, errs ? errs->GetStringPointer() : "(unknown)");
        std::exit(1);
    }
    ComPtr<IDxcBlob> obj;
    CheckHr(res->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&obj), nullptr), "DXC_OUT_OBJECT");
    std::vector<uint8_t> out(obj->GetBufferSize());
    std::memcpy(out.data(), obj->GetBufferPointer(), out.size());
    return out;
}

struct Vertex {
    float pos[2];
    float uv[2];
};

// Generates procedural S1 (Radial Lineart) 1024x1024 premultiplied Mitchell-Netravali RGBA8_SRGB mipmap chain
static std::vector<std::vector<uint8_t>> BuildS1MipChain(uint32_t& texSize) {
    texSize = 1024;
    const uint32_t ss = 4;
    std::vector<float> lin(texSize * texSize * 4, 0.0f);
    for (uint32_t y = 0; y < texSize; ++y) {
        for (uint32_t x = 0; x < texSize; ++x) {
            float acc[4] = {0, 0, 0, 0};
            for (uint32_t sy = 0; sy < ss; ++sy) {
                for (uint32_t sx = 0; sx < ss; ++sx) {
                    float px = (float)x + ((float)sx + 0.5f) * 0.25f;
                    float py = (float)y + ((float)sy + 0.5f) * 0.25f;
                    float cx = px - 512.0f;
                    float cy = py - 512.0f;
                    float r = std::sqrt(cx * cx + cy * cy);
                    float theta = std::atan2(cy, cx);
                    float spoke = std::abs(std::sin(theta * 12.0f)) * r / 12.0f;
                    float ringStep = std::fmod(r - 120.0f, 56.0f);
                    if (ringStep < 0.0f) ringStep += 56.0f;
                    float ringDist = std::min(ringStep, 56.0f - ringStep);
                    float stroke = std::clamp(0.95f - std::min(spoke, ringDist), 0.0f, 1.0f);
                    float inner = (r < 485.0f) ? stroke : 0.0f;
                    acc[0] += 0.02f * inner;
                    acc[1] += 0.02f * inner;
                    acc[2] += 0.03f * inner;
                    acc[3] += inner;
                }
            }
            size_t idx = (y * texSize + x) * 4;
            for (int c = 0; c < 4; ++c) lin[idx + c] = acc[c] * (1.0f / 16.0f);
        }
    }

    const float offs[4] = { -1.5f, -0.5f, 0.5f, 1.5f };
    float w1d[4] = { MitchellWeight(offs[0]), MitchellWeight(offs[1]), MitchellWeight(offs[2]), MitchellWeight(offs[3]) };
    float wSum = w1d[0] + w1d[1] + w1d[2] + w1d[3];
    for (int k = 0; k < 4; ++k) w1d[k] /= wSum;

    std::vector<std::vector<uint8_t>> mips;
    uint32_t w = texSize;
    std::vector<float> cur = std::move(lin);
    while (w >= 1) {
        std::vector<uint8_t> u8(w * w * 4);
        for (size_t i = 0; i < (size_t)w * w; ++i) {
            float a = std::clamp(cur[i * 4 + 3], 0.0f, 1.0f);
            uint8_t qa = (uint8_t)std::lround(a * 255.0f);
            float qaLin = (float)qa / 255.0f;
            for (int c = 0; c < 3; ++c) {
                float cl = std::clamp(cur[i * 4 + c], 0.0f, a);
                uint8_t qc = (uint8_t)std::lround(LinearToSrgb(cl) * 255.0f);
                // Exact Sec. 3.1 1-ULP guard: compare hardware-decoded sRGB RGB against linear alpha q_a / 255
                while (qc > 0 && SrgbToLinear((float)qc / 255.0f) > qaLin) {
                    --qc;
                }
                u8[i * 4 + c] = qc;
            }
            u8[i * 4 + 3] = qa;
        }
        mips.push_back(std::move(u8));
        if (w == 1) break;
        uint32_t nw = w / 2;
        std::vector<float> nxt(nw * nw * 4, 0.0f);
        if (nw >= 4) {
            std::vector<float> tmp(w * nw * 4, 0.0f);
            const int dk[4] = { -1, 0, 1, 2 };
            for (uint32_t y = 0; y < w; ++y) {
                for (uint32_t x = 0; x < nw; ++x) {
                    int base = (int)(x * 2);
                    for (int k = 0; k < 4; ++k) {
                        uint32_t sx = (uint32_t)std::clamp(base + dk[k], 0, (int)w - 1);
                        size_t si = (y * w + sx) * 4;
                        size_t di = (y * nw + x) * 4;
                        for (int c = 0; c < 4; ++c) tmp[di + c] += cur[si + c] * w1d[k];
                    }
                }
            }
            for (uint32_t y = 0; y < nw; ++y) {
                int base = (int)(y * 2);
                for (uint32_t x = 0; x < nw; ++x) {
                    for (int k = 0; k < 4; ++k) {
                        uint32_t sy = (uint32_t)std::clamp(base + dk[k], 0, (int)w - 1);
                        size_t si = (sy * nw + x) * 4;
                        size_t di = (y * nw + x) * 4;
                        for (int c = 0; c < 4; ++c) nxt[di + c] += tmp[si + c] * w1d[k];
                    }
                }
            }
        } else {
            for (uint32_t y = 0; y < nw; ++y) {
                for (uint32_t x = 0; x < nw; ++x) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            size_t si = ((2 * y + dy) * w + (2 * x + dx)) * 4;
                            size_t di = (y * nw + x) * 4;
                            for (int c = 0; c < 4; ++c) nxt[di + c] += 0.25f * cur[si + c];
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < (size_t)nw * nw; ++i) {
            float a = std::clamp(nxt[i * 4 + 3], 0.0f, 1.0f);
            nxt[i * 4 + 3] = a;
            for (int c = 0; c < 3; ++c) nxt[i * 4 + c] = std::clamp(nxt[i * 4 + c], 0.0f, a);
        }
        cur = std::move(nxt);
        w = nw;
    }
    return mips;
}

static ComPtr<ID3D12Resource> CreateTex2D(
    ID3D12Device* dev, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint16_t arraySize,
    uint16_t mips, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState,
    const D3D12_CLEAR_VALUE* clearVal = nullptr
) {
    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = arraySize;
    rd.MipLevels = mips;
    rd.Format = fmt;
    rd.SampleDesc.Count = 1;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, clearVal, IID_PPV_ARGS(&res)), "CreateTex2D");
    return res;
}

static ComPtr<ID3D12Resource> CreateBuffer(ID3D12Device* dev, D3D12_HEAP_TYPE heap, uint64_t bytes, D3D12_RESOURCE_STATES initState) {
    D3D12_HEAP_PROPERTIES hp = { heap };
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    ComPtr<ID3D12Resource> res;
    CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, nullptr, IID_PPV_ARGS(&res)), "CreateBuffer");
    return res;
}

#include "scenes_s2_s5.h"

namespace cesaa_perf {

struct Stats {
    double median = 0.0;
    double p25 = 0.0;
    double p75 = 0.0;
    double iqr = 0.0;
};

static Stats ComputeStats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    auto Quantile = [&](double q) {
        if (v.size() == 1) return v[0];
        double idx = q * (double)(v.size() - 1);
        size_t lo = (size_t)std::floor(idx);
        size_t hi = (size_t)std::ceil(idx);
        double frac = idx - (double)lo;
        return v[lo] * (1.0 - frac) + v[hi] * frac;
    };
    s.p25 = Quantile(0.25);
    s.median = Quantile(0.50);
    s.p75 = Quantile(0.75);
    s.iqr = s.p75 - s.p25;
    return s;
}

struct CropBox {
    int32_t x = 0;
    int32_t y = 0;
    uint32_t w = 0;
    uint32_t h = 0;
    double pct = 100.0;
};

static CropBox ComputeAlignedCrop(const cesaa_ext::SceneData& sc, uint32_t vpW, uint32_t vpH, uint32_t tile = 64) {
    double minX = (double)vpW, minY = (double)vpH;
    double maxX = 0.0, maxY = 0.0;
    for (const auto& dc : sc.colorDraws) {
        for (uint32_t i = 0; i < dc.indexCount; ++i) {
            uint32_t idx = sc.inds[dc.startIndex + i];
            const auto& v = sc.verts[idx];
            double px = (v.px * 0.5 + 0.5) * (double)vpW;
            double py = (0.5 - v.py * 0.5) * (double)vpH;
            minX = std::min(minX, px);
            maxX = std::max(maxX, px);
            minY = std::min(minY, py);
            maxY = std::max(maxY, py);
        }
    }
    if (minX >= maxX || minY >= maxY) {
        return { 0, 0, vpW, vpH, 100.0 };
    }
    // Pad by 2 px for derivative/stencil halo, clamp to viewport, align outward to tile.
    int32_t x0 = std::max(0, (int32_t)std::floor(minX) - 2);
    int32_t y0 = std::max(0, (int32_t)std::floor(minY) - 2);
    int32_t x1 = std::min((int32_t)vpW, (int32_t)std::ceil(maxX) + 2);
    int32_t y1 = std::min((int32_t)vpH, (int32_t)std::ceil(maxY) + 2);
    x0 = (x0 / (int32_t)tile) * (int32_t)tile;
    y0 = (y0 / (int32_t)tile) * (int32_t)tile;
    x1 = std::min((int32_t)vpW, ((x1 + (int32_t)tile - 1) / (int32_t)tile) * (int32_t)tile);
    y1 = std::min((int32_t)vpH, ((y1 + (int32_t)tile - 1) / (int32_t)tile) * (int32_t)tile);
    uint32_t cw = (uint32_t)std::max(1, x1 - x0);
    uint32_t ch = (uint32_t)std::max(1, y1 - y0);
    double pct = 100.0 * ((double)cw * (double)ch) / ((double)vpW * (double)vpH);
    return { x0, y0, cw, ch, pct };
}

static ComPtr<ID3D12Resource> CreateTex2DMs(
    ID3D12Device* dev, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t samples,
    D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES initState,
    const D3D12_CLEAR_VALUE* clearVal = nullptr
) {
    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = fmt;
    rd.SampleDesc = { samples, 0 };
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    CheckHr(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, initState, clearVal, IID_PPV_ARGS(&res)), "CreateTex2DMs");
    return res;
}

static uint64_t QueryPhysBytes(
    ID3D12Device* dev, DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint32_t samples, D3D12_RESOURCE_FLAGS flags
) {
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = w;
    rd.Height = h;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = fmt;
    rd.SampleDesc = { samples, 0 };
    rd.Flags = flags;
    return dev->GetResourceAllocationInfo(0, 1, &rd).SizeInBytes;
}

static std::string EscapeCsv(const std::string& s) {
    if (s.find_first_of(",\"\r\n") == std::string::npos) return s;
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"') out += "\"\"";
        else out += ch;
    }
    out += '"';
    return out;
}

static std::string WideToUtf8(const wchar_t* ws) {
    if (!ws) return {};
    int len = WideCharToMultiByte(CP_UTF8, 0, ws, -1, nullptr, 0, nullptr, nullptr);
    if (len <= 1) return {};
    std::string s((size_t)len - 1, '\0');
    WideCharToMultiByte(CP_UTF8, 0, ws, -1, s.data(), len, nullptr, nullptr);
    return s;
}

static int RunPerfStudy(
    ID3D12Device* dev,
    IDXGIAdapter1* adapter,
    ID3D12CommandQueue* queue,
    ID3D12CommandAllocator* initAlloc,
    ID3D12GraphicsCommandList* initCmd,
    ID3D12Fence* fence,
    HANDLE fenceEvt,
    UINT64& fenceVal,
    UINT64 gpuFreq,
    const fs::path& shaderDir,
    IDxcCompiler3* compiler,
    IDxcUtils* utils,
    IDxcIncludeHandler* incHandler
) {
    DXGI_ADAPTER_DESC1 ad = {};
    adapter->GetDesc1(&ad);
    std::string adapterName = WideToUtf8(ad.Description);
    double vramGib = (double)ad.DedicatedVideoMemory / (1024.0 * 1024.0 * 1024.0);

    char outEnv[32768] = {};
    DWORD outLen = GetEnvironmentVariableA("CESAA_PERF_OUT", outEnv, sizeof(outEnv));
    fs::path csvPath = (outLen > 0 && outLen < sizeof(outEnv))
        ? fs::path(outEnv)
        : (shaderDir.parent_path() / "results" / "d3d12_s5_s6_perf.csv");
    if (csvPath.has_parent_path()) fs::create_directories(csvPath.parent_path());

    std::printf("\n[CESAA_PERF_STUDY=1] Adapter: %s (%.2f GiB VRAM) | Output: %s\n",
                adapterName.c_str(), vramGib, csvPath.filename().string().c_str());

    auto WaitFence = [&](UINT64 target) {
        if (fence->GetCompletedValue() < target) {
            CheckHr(fence->SetEventOnCompletion(target, fenceEvt), "PerfFenceEvt");
            WaitForSingleObject(fenceEvt, INFINITE);
        }
    };
    auto SignalAndWait = [&]() {
        CheckHr(queue->Signal(fence, ++fenceVal), "PerfSignal");
        WaitFence(fenceVal);
    };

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

    std::string ewaSrc      = LoadText(shaderDir / "ewa_sampling.hlsl");
    std::string conflictSrc = LoadText(shaderDir / "conflict_mrt.hlsl");
    std::string classifySrc = LoadText(shaderDir / "stencil_classify.hlsl");
    std::string resolveSrc  = LoadText(shaderDir / "sparse_resolve.hlsl");

    auto csP0Dxil = CompileHlsl(compiler, utils, incHandler,
        "RWByteAddressBuffer uSink : register(u0);\n"
        "[numthreads(64, 1, 1)]\n"
        "void CsP0(uint3 tid : SV_DispatchThreadID) {\n"
        "    float4 v = float4(1.0f + (tid.x & 15) * 0.001f, 0.5f, 0.25f, 1.0f);\n"
        "    [loop] for (uint i = 0; i < 1536; ++i) v = v * 0.999999f + float4(0.000001f, 0.000002f, 0.000003f, 0.0f);\n"
        "    if (v.x > 100.0f) uSink.Store4(tid.x * 16u, asuint(v));\n"
        "}\n",
        L"perf_p0.hlsl", L"CsP0", L"cs_6_6");

    std::string hostHlsl =
        ewaSrc + "\n" + StripB0(Before(conflictSrc, "struct PsIn"), "cbuffer ConflictMrtParams") + "\n"
        "cbuffer PerfPassParams : register(b1) {\n"
        "    float4 uJitterMode;    // .xy=unused, .z=blendMode (0/1/2), .w=lodBias\n"
        "    float4 uTint;          // .rgb=tint, .a=opacity\n"
        "    float4 uFlags;         // .x=mode (0=EWA, 1=HW SampleBias), .y=useMask, .z=1/vpW, .w=1/vpH\n"
        "    float4 uCropTransform; // .xy=ndcScale, .zw=ndcBias (identity = 1,1,0,0)\n"
        "};\n"
        "Texture2D<float4> tColor : register(t0);\n"
        "Texture2D<float>  tClip  : register(t1);\n"
        "SamplerState      sLin   : register(s0);\n"
        "struct VsIn { float2 pos : POSITION; float2 uv : TEXCOORD0; };\n"
        "struct VsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; float2 fbUv : TEXCOORD1; };\n"
        "VsOut VsPerf(VsIn v) {\n"
        "    VsOut o;\n"
        "    o.pos = float4(v.pos * uCropTransform.xy + uCropTransform.zw, 0.0f, 1.0f);\n"
        "    o.uv = float2(v.uv.x, 1.0f - v.uv.y);\n"
        "    o.fbUv = float2(v.pos.x * 0.5f + 0.5f, 0.5f - v.pos.y * 0.5f);\n"
        "    return o;\n"
        "}\n"
        "struct VsMsaaOut { float4 pos : SV_Position; sample float2 uv : TEXCOORD0; sample float2 fbUv : TEXCOORD1; };\n"
        "VsMsaaOut VsPerfMsaa(VsIn v) {\n"
        "    VsMsaaOut o;\n"
        "    o.pos = float4(v.pos * uCropTransform.xy + uCropTransform.zw, 0.0f, 1.0f);\n"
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
        "float4 EvalPerfSample(float2 uv, float2 fbUv, out float outUnmaskedAlpha) {\n"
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
        "        float m = tClip.SampleLevel(sLin, clamp(fbUv, float2(0.0f, 0.0f), float2(1.0f, 1.0f)), 0.0f);\n"
        "        c *= m;\n"
        "    }\n"
        "    return c;\n"
        "}\n"
        "float4 PsPerfColor(VsOut i) : SV_Target0 {\n"
        "    float ua = 0.0f; float4 c = EvalPerfSample(i.uv, i.fbUv, ua);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "float4 PsPerfMsaa(VsMsaaOut i) : SV_Target0 {\n"
        "    float ua = 0.0f; float4 c = EvalPerfSample(i.uv, i.fbUv, ua);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "float PsPerfMask(VsOut i) : SV_Target0 {\n"
        "    return tColor.SampleLevel(sLin, i.uv, 0.0f).a;\n"
        "}\n"
        "struct MrtOut { float4 col : SV_Target0; float4 mrt : SV_Target1; };\n"
        "MrtOut PsPerfP1Mrt(VsOut i) {\n"
        "    float ua = 0.0f; float4 c = EvalPerfSample(i.uv, i.fbUv, ua);\n"
        "    MrtOut o; o.col = c;\n"
        "    o.mrt = ComputeConflictMrtOutput(c.rgb, c.a, ua, (uint)uJitterMode.z, uFlags.y > 0.5f);\n"
        "    if (c.a <= 0.0001f) discard;\n"
        "    return o;\n"
        "}\n";

    std::string quadHlsl =
        "cbuffer ResolveCb : register(b2) {\n"
        "    int2   uOriginPx;\n"
        "    int2   uPad;\n"
        "    float4 uClearClr;\n"
        "};\n"
        "struct FsOut { float4 pos : SV_Position; };\n"
        "FsOut VsQuad(uint vid : SV_VertexID) {\n"
        "    FsOut o;\n"
        "    float2 uv = float2((vid << 1) & 2, vid & 2);\n"
        "    o.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);\n"
        "    return o;\n"
        "}\n"
        "Texture2D<float4>   tSrc2D   : register(t0);\n"
        "Texture2DMS<float4> tSrcMsaa : register(t1);\n"
        "float4 PsBlit1x(FsOut i) : SV_Target0 {\n"
        "    return tSrc2D.Load(int3(int2(i.pos.xy), 0));\n"
        "}\n"
        "float4 PsResolveMsaaFull(FsOut i) : SV_Target0 {\n"
        "    int2 px = int2(i.pos.xy);\n"
        "    return 0.25f * (tSrcMsaa.Load(px, 0) + tSrcMsaa.Load(px, 1) + tSrcMsaa.Load(px, 2) + tSrcMsaa.Load(px, 3));\n"
        "}\n"
        "float4 PsResolveMsaaCrop(FsOut i) : SV_Target0 {\n"
        "    int2 cp = int2(i.pos.xy) - uOriginPx;\n"
        "    uint w, h, samples;\n"
        "    tSrcMsaa.GetDimensions(w, h, samples);\n"
        "    if (cp.x >= 0 && cp.y >= 0 && cp.x < int(w) && cp.y < int(h)) {\n"
        "        return 0.25f * (tSrcMsaa.Load(cp, 0) + tSrcMsaa.Load(cp, 1) + tSrcMsaa.Load(cp, 2) + tSrcMsaa.Load(cp, 3));\n"
        "    }\n"
        "    return float4(0.0f, 0.0f, 0.0f, 0.0f);\n"
        "}\n"
        "float4 PsDownsample2x2(FsOut i) : SV_Target0 {\n"
        "    int2 p = int2(i.pos.xy) * 2;\n"
        "    return 0.25f * (tSrc2D.Load(int3(p, 0)) + tSrc2D.Load(int3(p + int2(1, 0), 0))\n"
        "                  + tSrc2D.Load(int3(p + int2(0, 1), 0)) + tSrc2D.Load(int3(p + int2(1, 1), 0)));\n"
        "}\n";

    auto vsPerf     = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"VsPerf", L"vs_6_6");
    auto vsPerfMsaa = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"VsPerfMsaa", L"vs_6_6");
    auto psColor    = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"PsPerfColor", L"ps_6_6");
    auto psMsaa     = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"PsPerfMsaa", L"ps_6_6");
    auto psMask     = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"PsPerfMask", L"ps_6_6");
    auto psP1Mrt    = CompileHlsl(compiler, utils, incHandler, hostHlsl, L"perf_host.hlsl", L"PsPerfP1Mrt", L"ps_6_6");
    auto vsQuad     = CompileHlsl(compiler, utils, incHandler, quadHlsl, L"perf_quad.hlsl", L"VsQuad", L"vs_6_6");
    auto psBlit1x   = CompileHlsl(compiler, utils, incHandler, quadHlsl, L"perf_quad.hlsl", L"PsBlit1x", L"ps_6_6");
    auto psResFull  = CompileHlsl(compiler, utils, incHandler, quadHlsl, L"perf_quad.hlsl", L"PsResolveMsaaFull", L"ps_6_6");
    auto psResCrop  = CompileHlsl(compiler, utils, incHandler, quadHlsl, L"perf_quad.hlsl", L"PsResolveMsaaCrop", L"ps_6_6");
    auto psDown2x2  = CompileHlsl(compiler, utils, incHandler, quadHlsl, L"perf_quad.hlsl", L"PsDownsample2x2", L"ps_6_6");
    auto psCls      = CompileHlsl(compiler, utils, incHandler, classifySrc, L"stencil_classify.hlsl", L"PsStencilClassify", L"ps_6_6");
    auto psSeed     = CompileHlsl(compiler, utils, incHandler, resolveSrc, L"sparse_resolve.hlsl", L"PsSparseMsaaSeedClear", L"ps_6_6");
    auto psFused    = CompileHlsl(compiler, utils, incHandler, resolveSrc, L"sparse_resolve.hlsl", L"PsSparseMsaaFusedResolve", L"ps_6_6");

    ComPtr<ID3D12RootSignature> rsComp, rsGfx;
    {
        D3D12_ROOT_PARAMETER p = {};
        p.ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        p.Descriptor.ShaderRegister = 0;
        p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC d = { 1, &p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        ComPtr<ID3DBlob> b, err;
        CheckHr(D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &b, &err), "PerfSerCsRs");
        CheckHr(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rsComp)), "PerfCsRs");
    }
    {
        D3D12_DESCRIPTOR_RANGE r[2] = {};
        r[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        r[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
        D3D12_ROOT_PARAMETER rp[5] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[0].Constants = { 0, 0, 12 }; rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[1].Constants = { 1, 0, 16 }; rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[2].DescriptorTable = { 1, &r[0] }; rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rp[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE; rp[3].DescriptorTable = { 1, &r[1] }; rp[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
        rp[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS; rp[4].Constants = { 2, 0, 8 }; rp[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd = { 5, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
        ComPtr<ID3DBlob> b, err;
        CheckHr(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &b, &err), "PerfSerGfxRs");
        CheckHr(dev->CreateRootSignature(0, b->GetBufferPointer(), b->GetBufferSize(), IID_PPV_ARGS(&rsGfx)), "PerfGfxRs");
    }

    ComPtr<ID3D12PipelineState> psoP0;
    {
        D3D12_COMPUTE_PIPELINE_STATE_DESC cd = {};
        cd.pRootSignature = rsComp.Get();
        cd.CS = { csP0Dxil.data(), csP0Dxil.size() };
        CheckHr(dev->CreateComputePipelineState(&cd, IID_PPV_ARGS(&psoP0)), "PerfPsoP0");
    }
    auto p0Sink = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, 64 * 1536 * 16, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    auto MakeRtBlend = [](cesaa_ext::ExtBlend b) {
        D3D12_RENDER_TARGET_BLEND_DESC d = {};
        d.BlendEnable = TRUE; d.RenderTargetWriteMask = 0x0F;
        d.BlendOp = D3D12_BLEND_OP_ADD; d.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        if (b == cesaa_ext::ExtBlend::Normal) {
            d.SrcBlend = D3D12_BLEND_ONE; d.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
            d.SrcBlendAlpha = D3D12_BLEND_ONE; d.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        } else if (b == cesaa_ext::ExtBlend::Additive) {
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
    auto MakeMeshPso = [&](const std::vector<uint8_t>& vs, const std::vector<uint8_t>& ps,
                           bool mrt, cesaa_ext::ExtBlend eb, bool testStencil, UINT sampleCnt) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vs.data(), vs.size() }; pd.PS = { ps.data(), ps.size() };
        pd.InputLayout = { ied, 2 };
        pd.SampleMask = UINT_MAX; pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.RasterizerState.MultisampleEnable = (sampleCnt > 1) ? TRUE : FALSE;
        pd.NumRenderTargets = mrt ? 2 : 1;
        pd.RTVFormats[0] = DXGI_FORMAT_R16G16B16A16_FLOAT;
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
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&out)), "PerfMeshPso");
        return out;
    };
    auto MakeQuadPso = [&](const std::vector<uint8_t>& ps, bool writeStencil, bool testStencil, DXGI_FORMAT rtFmt, UINT sampleCnt) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vsQuad.data(), vsQuad.size() }; pd.PS = { ps.data(), ps.size() };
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
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&out)), "PerfQuadPso");
        return out;
    };

    ComPtr<ID3D12PipelineState> pso1x[3], psoP1Mrt[3], psoMsaaSt[3], psoMsaaNoSt[3], psoMask;
    for (int b = 0; b < 3; ++b) {
        auto eb = (cesaa_ext::ExtBlend)b;
        pso1x[b]       = MakeMeshPso(vsPerf, psColor, false, eb, false, 1);
        psoP1Mrt[b]    = MakeMeshPso(vsPerf, psP1Mrt, true,  eb, false, 1);
        psoMsaaSt[b]   = MakeMeshPso(vsPerfMsaa, psMsaa, false, eb, true, 4);
        psoMsaaNoSt[b] = MakeMeshPso(vsPerfMsaa, psMsaa, false, eb, false, 4);
    }
    {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = rsGfx.Get();
        pd.VS = { vsPerf.data(), vsPerf.size() }; pd.PS = { psMask.data(), psMask.size() };
        pd.InputLayout = { ied, 2 }; pd.SampleMask = UINT_MAX; pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID; pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        pd.NumRenderTargets = 1; pd.RTVFormats[0] = DXGI_FORMAT_R16_FLOAT;
        pd.BlendState.RenderTarget[0].RenderTargetWriteMask = 0x01;
        pd.BlendState.RenderTarget[0].BlendEnable = TRUE;
        pd.BlendState.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].DestBlend = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].BlendOp = D3D12_BLEND_OP_MAX;
        pd.BlendState.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE; pd.BlendState.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_MAX;
        pd.SampleDesc = { 1, 0 };
        CheckHr(dev->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&psoMask)), "PerfMaskPso");
    }
    auto psoClsMsaa  = MakeQuadPso(psCls, true, false, DXGI_FORMAT_UNKNOWN, 4);
    auto psoMsaaSeed = MakeQuadPso(psSeed, false, true, DXGI_FORMAT_R16G16B16A16_FLOAT, 4);
    auto psoFused    = MakeQuadPso(psFused, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
    auto psoBlit     = MakeQuadPso(psBlit1x, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
    auto psoResFull  = MakeQuadPso(psResFull, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
    auto psoResCrop  = MakeQuadPso(psResCrop, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
    auto psoDown2x2  = MakeQuadPso(psDown2x2, false, false, DXGI_FORMAT_R16G16B16A16_FLOAT, 1);

    // 2-in-flight command allocators & lists for true pipelined End-to-End Wall-Clock timing
    ComPtr<ID3D12CommandAllocator> allocPipe[2];
    ComPtr<ID3D12GraphicsCommandList> cmdPipe[2];
    for (int i = 0; i < 2; ++i) {
        CheckHr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocPipe[i])), "PerfPipeAlloc");
        CheckHr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocPipe[i].Get(), nullptr, IID_PPV_ARGS(&cmdPipe[i])), "PerfPipeCmd");
        CheckHr(cmdPipe[i]->Close(), "PerfPipeCloseInit");
    }

    D3D12_QUERY_HEAP_DESC qhd = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8, 0 };
    ComPtr<ID3D12QueryHeap> qHeap;
    CheckHr(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qHeap)), "PerfQH");
    auto qReadback = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, 8 * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST);

    auto MakeHeap = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool vis) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = { t, n, vis ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE, 0 };
        ComPtr<ID3D12DescriptorHeap> h;
        CheckHr(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&h)), "PerfHeap");
        return h;
    };
    auto sampHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 4, true);
    UINT sampStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    auto SampCpu = [&](UINT i) { auto h = sampHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * sampStep; return h; };
    auto SampGpu = [&](UINT i) { auto h = sampHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)i * sampStep; return h; };
    {
        D3D12_SAMPLER_DESC s0 = {}; s0.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        s0.AddressU = s0.AddressV = s0.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP; s0.MaxLOD = 0.0f;
        dev->CreateSampler(&s0, SampCpu(0)); // 0: Level-0 bilinear (clip masks)
        D3D12_SAMPLER_DESC s8 = s0; s8.Filter = D3D12_FILTER_ANISOTROPIC; s8.MaxAnisotropy = 8; s8.MaxLOD = D3D12_FLOAT32_MAX;
        dev->CreateSampler(&s8, SampCpu(1)); // 1: 8x HW Aniso (CESAA Pass 2B)
        D3D12_SAMPLER_DESC sTri = s0; sTri.MaxLOD = D3D12_FLOAT32_MAX;
        dev->CreateSampler(&sTri, SampCpu(2)); // 2: Trilinear (EWA / 2x2 SSAA)
        s8.MaxAnisotropy = 16;
        dev->CreateSampler(&s8, SampCpu(3)); // 3: 16x HW Aniso (PS MSAA baselines)
    }

    struct PerfRes { const char* label; uint32_t w; uint32_t h; };
    const PerfRes resolutions[] = {
        { "1920x1080", 1920, 1080 },
        { "2560x1440", 2560, 1440 },
        { "3840x2160", 3840, 2160 },
    };

    enum class PerfMethod {
        Ewa1x = 0,
        CesaaCropMsaa4x = 1,
        Msaa4xFullPs16x = 2,
        Msaa4xCropPs16x = 3,
        Msaa4xFullPsEwa = 4,
        Ssaa2x2 = 5,
    };
    const char* methodNames[] = {
        "1x EWA-Only",
        "CESAA (Cropped MSAA4x + FusedResolve)",
        "4x MSAA (Full PS, dLOD=-1, 16x)",
        "4x MSAA (Cropped PS, dLOD=-1, 16x)",
        "4x MSAA (Full PS, dLOD=-1, EWA)",
        "2x2 SSAA (4-spp, Bilin.)",
    };

    std::ofstream csv(csvPath, std::ios::binary);
    if (!csv) {
        std::fprintf(stderr, "Failed to open CSV output: %s\n", csvPath.string().c_str());
        return 1;
    }
    csv << "adapter,scene,resolution,width,height,method,gpu_median_ms,gpu_p25_ms,gpu_p75_ms,gpu_iqr_ms,"
           "cpu_rec_median_ms,wall_clock_ms_per_frame,aux_vram_d24s8_phys_mib,aux_vram_logical_mib,"
           "dsv_4x_crop_phys_mib,mask_phys_mib,sparse_pct,crop_x,crop_y,crop_w,crop_h,crop_pct,warmup_frames,timed_frames\n";

    CheckHr(initCmd->Close(), "PerfInitCmdClose");

    const char* sceneTags[] = { "S5", "S6" };
    cesaa_ext::SceneData scenes[2] = { cesaa_ext::BuildSceneS5(), cesaa_ext::BuildSceneS6() };
    // Short printable names in console logs
    scenes[0].name = "S5";
    scenes[1].name = "S6";

    const int kWarm = 40;
    const int kTimed = 120;
    const float clr0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float sentinelClr[4] = { -1.0f, -1.0f, -1.0f, -1.0f };

    for (int si = 0; si < 2; ++si) {
        const auto& sc = scenes[si];
        UINT texN = sc.tex.size;
        UINT mipCount = (UINT)sc.tex.mips.size();

        auto gpuTex = CreateTex2D(dev, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, texN, texN, 1, (UINT16)mipCount, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
        uint64_t vbBytes = sc.verts.size() * sizeof(cesaa_ext::ExtVertex);
        uint64_t ibBytes = sc.inds.size() * sizeof(uint32_t);
        auto vbUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, vbBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto vb   = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, vbBytes, D3D12_RESOURCE_STATE_COPY_DEST);
        auto ibUp = CreateBuffer(dev, D3D12_HEAP_TYPE_UPLOAD, ibBytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        auto ib   = CreateBuffer(dev, D3D12_HEAP_TYPE_DEFAULT, ibBytes, D3D12_RESOURCE_STATE_COPY_DEST);
        void* p = nullptr;
        vbUp->Map(0, nullptr, &p); std::memcpy(p, sc.verts.data(), vbBytes); vbUp->Unmap(0, nullptr);
        ibUp->Map(0, nullptr, &p); std::memcpy(p, sc.inds.data(), ibBytes); ibUp->Unmap(0, nullptr);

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

        CheckHr(initAlloc->Reset(), "PerfUpAlloc");
        CheckHr(initCmd->Reset(initAlloc, nullptr), "PerfUpCmd");
        initCmd->CopyBufferRegion(vb.Get(), 0, vbUp.Get(), 0, vbBytes);
        initCmd->CopyBufferRegion(ib.Get(), 0, ibUp.Get(), 0, ibBytes);
        for (UINT m = 0; m < mipCount; ++m) {
            UINT mw = std::max(1u, texN >> m);
            D3D12_TEXTURE_COPY_LOCATION src = {};
            src.pResource = texUp.Get(); src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            src.PlacedFootprint.Offset = mipOff[m];
            src.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, mw, mw, 1, (UINT)mipPitch[m] };
            D3D12_TEXTURE_COPY_LOCATION dst = { gpuTex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { m } };
            initCmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        D3D12_RESOURCE_BARRIER upBars[3] = {
            Transition(vb.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
            Transition(ib.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER),
            Transition(gpuTex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        };
        initCmd->ResourceBarrier(3, upBars);
        CheckHr(initCmd->Close(), "PerfUpClose");
        ID3D12CommandList* upLists[] = { initCmd };
        queue->ExecuteCommandLists(1, upLists);
        SignalAndWait();

        D3D12_VERTEX_BUFFER_VIEW vbv = { vb->GetGPUVirtualAddress(), (UINT)vbBytes, sizeof(cesaa_ext::ExtVertex) };
        D3D12_INDEX_BUFFER_VIEW  ibv = { ib->GetGPUVirtualAddress(), (UINT)ibBytes, DXGI_FORMAT_R32_UINT };
        float maxLod = std::floor(std::log2((float)texN));
        float invN = 1.0f / (float)texN;

        for (const auto& rs : resolutions) {
            const uint32_t W = rs.w, H = rs.h;
            const uint32_t SW = W * 2, SH = H * 2;
            const CropBox crop = ComputeAlignedCrop(sc, W, H, 64);
            const double aFull = (double)W * (double)H;
            const double aCrop = (double)crop.w * (double)crop.h;

            D3D12_CLEAR_VALUE cvF16 = { DXGI_FORMAT_R16G16B16A16_FLOAT, { 0, 0, 0, 0 } };
            D3D12_CLEAR_VALUE cvMsaa = { DXGI_FORMAT_R16G16B16A16_FLOAT, { -1.0f, -1.0f, -1.0f, -1.0f } };
            D3D12_CLEAR_VALUE cvZeroMsaa = { DXGI_FORMAT_R16G16B16A16_FLOAT, { 0, 0, 0, 0 } };
            D3D12_CLEAR_VALUE cvMrt = { DXGI_FORMAT_R8G8B8A8_UNORM, { 0, 0, 0, 0 } };
            D3D12_CLEAR_VALUE cvMask = { DXGI_FORMAT_R16_FLOAT, { 0, 0, 0, 0 } };
            D3D12_CLEAR_VALUE cvDs = {}; cvDs.Format = DXGI_FORMAT_D24_UNORM_S8_UINT; cvDs.DepthStencil.Depth = 1.0f;

            auto rtColor     = CreateTex2D(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvF16);
            auto rtMrt       = CreateTex2D(dev, DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvMrt);
            auto rtFinal     = CreateTex2D(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvF16);
            auto rtMask      = CreateTex2D(dev, DXGI_FORMAT_R16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &cvMask);
            auto rtMsaaCrop  = CreateTex2DMs(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, crop.w, crop.h, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvMsaa);
            auto rtMsaaCrop0 = CreateTex2DMs(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, crop.w, crop.h, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvZeroMsaa);
            auto dsMsaaCrop  = CreateTex2DMs(dev, DXGI_FORMAT_D24_UNORM_S8_UINT, crop.w, crop.h, 4, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cvDs);
            auto rtMsaaFull  = CreateTex2DMs(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvZeroMsaa);
            auto rtSsaa      = CreateTex2D(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, SW, SH, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &cvF16);
            auto rtMaskSsaa  = CreateTex2D(dev, DXGI_FORMAT_R16_FLOAT, SW, SH, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &cvMask);

            // Physical VRAM via ID3D12Device::GetResourceAllocationInfo
            uint64_t physMrt      = QueryPhysBytes(dev, DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            uint64_t physDsvCrop4 = QueryPhysBytes(dev, DXGI_FORMAT_D24_UNORM_S8_UINT, crop.w, crop.h, 4, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
            uint64_t physMsaaCrop = QueryPhysBytes(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, crop.w, crop.h, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            uint64_t physMsaaFull = QueryPhysBytes(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            uint64_t physSsaa     = QueryPhysBytes(dev, DXGI_FORMAT_R16G16B16A16_FLOAT, SW, SH, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            uint64_t physMask1x   = QueryPhysBytes(dev, DXGI_FORMAT_R16_FLOAT, W, H, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
            uint64_t physMask2x   = QueryPhysBytes(dev, DXGI_FORMAT_R16_FLOAT, SW, SH, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);

            auto rtvHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 12, false);
            auto dsvHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 4, false);
            auto srvHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 24, true);
            UINT rtvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
            UINT dsvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
            UINT srvStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            auto RtvAt  = [&](UINT i) { auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * rtvStep; return h; };
            auto DsvAt  = [&](UINT i) { auto h = dsvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * dsvStep; return h; };
            auto SrvCpu = [&](UINT i) { auto h = srvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * srvStep; return h; };
            auto SrvGpu = [&](UINT i) { auto h = srvHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)i * srvStep; return h; };

            dev->CreateRenderTargetView(rtColor.Get(), nullptr, RtvAt(0));
            dev->CreateRenderTargetView(rtMrt.Get(), nullptr, RtvAt(1));
            dev->CreateRenderTargetView(rtFinal.Get(), nullptr, RtvAt(2));
            dev->CreateRenderTargetView(rtMask.Get(), nullptr, RtvAt(3));
            dev->CreateRenderTargetView(rtMsaaCrop.Get(), nullptr, RtvAt(4));
            dev->CreateRenderTargetView(rtMsaaCrop0.Get(), nullptr, RtvAt(5));
            dev->CreateRenderTargetView(rtMsaaFull.Get(), nullptr, RtvAt(6));
            dev->CreateRenderTargetView(rtSsaa.Get(), nullptr, RtvAt(7));
            dev->CreateRenderTargetView(rtMaskSsaa.Get(), nullptr, RtvAt(8));
            dev->CreateDepthStencilView(dsMsaaCrop.Get(), nullptr, DsvAt(0));

            D3D12_SHADER_RESOURCE_VIEW_DESC stex = {};
            stex.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            stex.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            stex.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB; stex.Texture2D.MipLevels = mipCount;

            D3D12_SHADER_RESOURCE_VIEW_DESC sm1 = stex; sm1.Format = DXGI_FORMAT_R16_FLOAT; sm1.Texture2D.MipLevels = 1;
            D3D12_SHADER_RESOURCE_VIEW_DESC smrt = sm1; smrt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
            D3D12_SHADER_RESOURCE_VIEW_DESC sf16 = sm1; sf16.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
            D3D12_SHADER_RESOURCE_VIEW_DESC sms = {};
            sms.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            sms.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
            sms.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;

            // Table 0..1: (gpuTex, rtMask)
            dev->CreateShaderResourceView(gpuTex.Get(), &stex, SrvCpu(0));
            dev->CreateShaderResourceView(rtMask.Get(), &sm1, SrvCpu(1));
            // Table 4..5: (rtMrt, rtColor) for classify
            dev->CreateShaderResourceView(rtMrt.Get(), &smrt, SrvCpu(4));
            dev->CreateShaderResourceView(rtColor.Get(), &sf16, SrvCpu(5));
            // Table 8..11: (unused, unused, rtColor, rtMsaaCrop) for PsSparseMsaaFusedResolve
            dev->CreateShaderResourceView(rtColor.Get(), &sf16, SrvCpu(10));
            dev->CreateShaderResourceView(rtMsaaCrop.Get(), &sms, SrvCpu(11));
            // Table 12..13: (rtColor, rtMsaaFull) for 1x blit / full MSAA resolve
            dev->CreateShaderResourceView(rtColor.Get(), &sf16, SrvCpu(12));
            dev->CreateShaderResourceView(rtMsaaFull.Get(), &sms, SrvCpu(13));
            // Table 14..15: (rtColor, rtMsaaCrop0) for cropped PS MSAA resolve
            dev->CreateShaderResourceView(rtColor.Get(), &sf16, SrvCpu(14));
            dev->CreateShaderResourceView(rtMsaaCrop0.Get(), &sms, SrvCpu(15));
            // Table 16..17: (gpuTex, rtMaskSsaa) for 2x2 SSAA draw
            dev->CreateShaderResourceView(gpuTex.Get(), &stex, SrvCpu(16));
            dev->CreateShaderResourceView(rtMaskSsaa.Get(), &sm1, SrvCpu(17));
            // Table 20: (rtSsaa) for 2x2 downsample
            dev->CreateShaderResourceView(rtSsaa.Get(), &sf16, SrvCpu(20));

            // Crop NDC transform mapping [crop.x, crop.x+crop.w] x [crop.y, crop.y+crop.h] -> [-1,1]
            float cropTransform[4] = {
                (float)W / (float)crop.w,
                (float)H / (float)crop.h,
                ((float)W - 2.0f * (float)crop.x - (float)crop.w) / (float)crop.w,
                (2.0f * (float)crop.y + (float)crop.h - (float)H) / (float)crop.h
            };
            float idTransform[4] = { 1.0f, 1.0f, 0.0f, 0.0f };

            D3D12_VIEWPORT vpFull = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
            D3D12_RECT     srFull = { 0, 0, (LONG)W, (LONG)H };
            D3D12_VIEWPORT vpCrop = { 0, 0, (float)crop.w, (float)crop.h, 0.0f, 1.0f };
            D3D12_RECT     srCrop = { 0, 0, (LONG)crop.w, (LONG)crop.h };
            D3D12_VIEWPORT vpSsaa = { 0, 0, (float)SW, (float)SH, 0.0f, 1.0f };
            D3D12_RECT     srSsaa = { 0, 0, (LONG)SW, (LONG)SH };
            ID3D12DescriptorHeap* heaps[2] = { srvHeap.Get(), sampHeap.Get() };

            auto RecordSceneDraws = [&](ID3D12GraphicsCommandList* cl,
                                        ComPtr<ID3D12PipelineState> psos[3],
                                        D3D12_CPU_DESCRIPTOR_HANDLE rt0,
                                        D3D12_CPU_DESCRIPTOR_HANDLE* rt1,
                                        D3D12_CPU_DESCRIPTOR_HANDLE* dsv,
                                        ID3D12Resource* maskRes,
                                        D3D12_CPU_DESCRIPTOR_HANDLE maskRtv,
                                        D3D12_GPU_DESCRIPTOR_HANDLE drawSrvTbl,
                                        UINT sampIdx,
                                        float lodBias,
                                        float mode,
                                        const float xform[4],
                                        uint32_t vpW, uint32_t vpH) {
                float c0[12] = { (float)texN, (float)texN, invN, invN, maxLod, 1.0f, lodBias, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f };
                int lastGroup = -999;
                auto BindTargets = [&]() {
                    if (rt1) {
                        D3D12_CPU_DESCRIPTOR_HANDLE rts[2] = { rt0, *rt1 };
                        cl->OMSetRenderTargets(2, rts, FALSE, dsv);
                    } else {
                        cl->OMSetRenderTargets(1, &rt0, FALSE, dsv);
                    }
                    if (dsv) cl->OMSetStencilRef(1);
                    cl->SetGraphicsRoot32BitConstants(0, 12, c0, 0);
                    cl->SetGraphicsRootDescriptorTable(2, drawSrvTbl);
                    cl->SetGraphicsRootDescriptorTable(3, SampGpu(sampIdx));
                };
                BindTargets();
                for (const auto& dc : sc.colorDraws) {
                    if (dc.clipGroup >= 0 && dc.clipGroup != lastGroup) {
                        auto bToRt = Transition(maskRes, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                        cl->ResourceBarrier(1, &bToRt);
                        D3D12_VIEWPORT vpM = { 0, 0, (float)vpW, (float)vpH, 0.0f, 1.0f };
                        D3D12_RECT     srM = { 0, 0, (LONG)vpW, (LONG)vpH };
                        cl->RSSetViewports(1, &vpM);
                        cl->RSSetScissorRects(1, &srM);
                        cl->OMSetRenderTargets(1, &maskRtv, FALSE, nullptr);
                        cl->ClearRenderTargetView(maskRtv, clr0, 0, nullptr);
                        cl->SetPipelineState(psoMask.Get());
                        cl->SetGraphicsRootDescriptorTable(2, drawSrvTbl);
                        cl->SetGraphicsRootDescriptorTable(3, SampGpu(0));
                        for (const auto& md : sc.maskDraws) {
                            if (md.clipGroup != dc.clipGroup) continue;
                            float cm[16] = { 0, 0, 1.0f, 0.0f, 1,1,1,1, 2.0f, 0.0f, 1.0f / (float)vpW, 1.0f / (float)vpH, 1,1,0,0 };
                            cl->SetGraphicsRoot32BitConstants(1, 16, cm, 0);
                            cl->DrawIndexedInstanced(md.indexCount, 1, md.startIndex, 0, 0);
                        }
                        auto bToSrv = Transition(maskRes, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                        cl->ResourceBarrier(1, &bToSrv);
                        // Restore viewport to color target (cropped or full)
                        if (xform[0] != 1.0f || xform[1] != 1.0f) {
                            cl->RSSetViewports(1, &vpCrop);
                            cl->RSSetScissorRects(1, &srCrop);
                        }
                        lastGroup = dc.clipGroup;
                        BindTargets();
                    }
                    cl->SetPipelineState(psos[(int)dc.blend].Get());
                    float c1[16] = {
                        0.0f, 0.0f, (float)dc.blend, lodBias,
                        dc.tintR, dc.tintG, dc.tintB, dc.opacity,
                        mode, (dc.clipGroup >= 0 ? 1.0f : 0.0f), 1.0f / (float)vpW, 1.0f / (float)vpH,
                        xform[0], xform[1], xform[2], xform[3]
                    };
                    cl->SetGraphicsRoot32BitConstants(1, 16, c1, 0);
                    cl->DrawIndexedInstanced(dc.indexCount, 1, dc.startIndex, 0, 0);
                }
            };

            auto RecordMethodFrame = [&](ID3D12GraphicsCommandList* cl, PerfMethod m, bool withTimestamps) {
                cl->SetGraphicsRootSignature(rsGfx.Get());
                cl->SetDescriptorHeaps(2, heaps);
                cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                cl->IASetVertexBuffers(0, 1, &vbv);
                cl->IASetIndexBuffer(&ibv);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvColor = RtvAt(0), rtvMrt = RtvAt(1), rtvFinal = RtvAt(2);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvMask = RtvAt(3), rtvCropMsaa = RtvAt(4), rtvCropMsaa0 = RtvAt(5);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvFullMsaa = RtvAt(6), rtvSsaa = RtvAt(7), rtvMaskSsaa = RtvAt(8);
                D3D12_CPU_DESCRIPTOR_HANDLE dsvCrop = DsvAt(0);

                if (withTimestamps) cl->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

                switch (m) {
                case PerfMethod::Ewa1x: {
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->ClearRenderTargetView(rtvColor, clr0, 0, nullptr);
                    RecordSceneDraws(cl, pso1x, rtvColor, nullptr, nullptr, rtMask.Get(), rtvMask, SrvGpu(0), 2, 0.0f, 0.0f, idTransform, W, H);
                    auto bSrv = Transition(rtColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cl->ResourceBarrier(1, &bSrv);
                    cl->OMSetRenderTargets(1, &rtvFinal, FALSE, nullptr);
                    cl->SetPipelineState(psoBlit.Get());
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(12));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);
                    auto bRt = Transition(rtColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cl->ResourceBarrier(1, &bRt);
                    break;
                }
                case PerfMethod::CesaaCropMsaa4x: {
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->ClearRenderTargetView(rtvColor, clr0, 0, nullptr);
                    cl->ClearRenderTargetView(rtvMrt, clr0, 0, nullptr);
                    RecordSceneDraws(cl, psoP1Mrt, rtvColor, &rtvMrt, nullptr, rtMask.Get(), rtvMask, SrvGpu(0), 1, 0.0f, 0.0f, idTransform, W, H);

                    D3D12_RESOURCE_BARRIER bCls[2] = {
                        Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                        Transition(rtColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    };
                    cl->ResourceBarrier(2, bCls);

                    // Pass 2A: Classify directly into cropped 4x D24S8
                    cl->RSSetViewports(1, &vpCrop); cl->RSSetScissorRects(1, &srCrop);
                    cl->ClearDepthStencilView(dsvCrop, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                    cl->OMSetRenderTargets(0, nullptr, FALSE, &dsvCrop);
                    cl->OMSetStencilRef(1);
                    cl->SetPipelineState(psoClsMsaa.Get());
                    int32_t clsCb[4] = { (int32_t)W, (int32_t)H, crop.x, crop.y };
                    cl->SetGraphicsRoot32BitConstants(0, 4, clsCb, 0);
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(4));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);

                    // Pass 2B: Seed + sample-frequency replay into cropped 4x RGBA16F
                    cl->ClearRenderTargetView(rtvCropMsaa, sentinelClr, 0, nullptr);
                    cl->OMSetRenderTargets(1, &rtvCropMsaa, FALSE, &dsvCrop);
                    cl->OMSetStencilRef(1);
                    cl->SetPipelineState(psoMsaaSeed.Get());
                    int32_t msaaCb[8] = { crop.x, crop.y, 0, 0, 0, 0, 0, 0 };
                    cl->SetGraphicsRoot32BitConstants(4, 8, msaaCb, 0);
                    cl->DrawInstanced(4, 1, 0, 0);

                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                    cl->IASetVertexBuffers(0, 1, &vbv);
                    cl->IASetIndexBuffer(&ibv);
                    RecordSceneDraws(cl, psoMsaaSt, rtvCropMsaa, nullptr, &dsvCrop, rtMask.Get(), rtvMask, SrvGpu(0), 1, -1.0f, 1.0f, cropTransform, W, H);

                    // Pass 2C: FusedResolve into full-viewport rtFinal
                    auto bMsaaSrv = Transition(rtMsaaCrop.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cl->ResourceBarrier(1, &bMsaaSrv);
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->OMSetRenderTargets(1, &rtvFinal, FALSE, nullptr);
                    cl->SetPipelineState(psoFused.Get());
                    cl->SetGraphicsRoot32BitConstants(4, 8, msaaCb, 0);
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(8));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);

                    D3D12_RESOURCE_BARRIER bBack[3] = {
                        Transition(rtMsaaCrop.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                        Transition(rtColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    };
                    cl->ResourceBarrier(3, bBack);
                    break;
                }
                case PerfMethod::Msaa4xFullPs16x:
                case PerfMethod::Msaa4xFullPsEwa: {
                    bool useEwa = (m == PerfMethod::Msaa4xFullPsEwa);
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->ClearRenderTargetView(rtvFullMsaa, clr0, 0, nullptr);
                    RecordSceneDraws(cl, psoMsaaNoSt, rtvFullMsaa, nullptr, nullptr, rtMask.Get(), rtvMask, SrvGpu(0), useEwa ? 2 : 3, -1.0f, useEwa ? 0.0f : 1.0f, idTransform, W, H);
                    auto bSrv = Transition(rtMsaaFull.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cl->ResourceBarrier(1, &bSrv);
                    cl->OMSetRenderTargets(1, &rtvFinal, FALSE, nullptr);
                    cl->SetPipelineState(psoResFull.Get());
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(12));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);
                    auto bRt = Transition(rtMsaaFull.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cl->ResourceBarrier(1, &bRt);
                    break;
                }
                case PerfMethod::Msaa4xCropPs16x: {
                    cl->RSSetViewports(1, &vpCrop); cl->RSSetScissorRects(1, &srCrop);
                    cl->ClearRenderTargetView(rtvCropMsaa0, clr0, 0, nullptr);
                    RecordSceneDraws(cl, psoMsaaNoSt, rtvCropMsaa0, nullptr, nullptr, rtMask.Get(), rtvMask, SrvGpu(0), 3, -1.0f, 1.0f, cropTransform, W, H);
                    auto bSrv = Transition(rtMsaaCrop0.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cl->ResourceBarrier(1, &bSrv);
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->OMSetRenderTargets(1, &rtvFinal, FALSE, nullptr);
                    cl->SetPipelineState(psoResCrop.Get());
                    int32_t resCb[8] = { crop.x, crop.y, 0, 0, 0, 0, 0, 0 };
                    cl->SetGraphicsRoot32BitConstants(4, 8, resCb, 0);
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(14));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);
                    auto bRt = Transition(rtMsaaCrop0.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cl->ResourceBarrier(1, &bRt);
                    break;
                }
                case PerfMethod::Ssaa2x2: {
                    cl->RSSetViewports(1, &vpSsaa); cl->RSSetScissorRects(1, &srSsaa);
                    cl->ClearRenderTargetView(rtvSsaa, clr0, 0, nullptr);
                    RecordSceneDraws(cl, pso1x, rtvSsaa, nullptr, nullptr, rtMaskSsaa.Get(), rtvMaskSsaa, SrvGpu(16), 2, 0.0f, 1.0f, idTransform, SW, SH);
                    auto bSrv = Transition(rtSsaa.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                    cl->ResourceBarrier(1, &bSrv);
                    cl->RSSetViewports(1, &vpFull); cl->RSSetScissorRects(1, &srFull);
                    cl->OMSetRenderTargets(1, &rtvFinal, FALSE, nullptr);
                    cl->SetPipelineState(psoDown2x2.Get());
                    cl->SetGraphicsRootDescriptorTable(2, SrvGpu(20));
                    cl->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                    cl->DrawInstanced(4, 1, 0, 0);
                    auto bRt = Transition(rtSsaa.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
                    cl->ResourceBarrier(1, &bRt);
                    break;
                }
                }

                if (withTimestamps) {
                    cl->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    cl->ResolveQueryData(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, qReadback.Get(), 0);
                }
            };

            // Measure exact full-viewport active stencil % once per (scene, res) to verify crop containment
            double sparsePct = 0.0;
            {
                auto dsFull = CreateTex2D(dev, DXGI_FORMAT_D24_UNORM_S8_UINT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &cvDs);
                auto dsvFullHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1, false);
                dev->CreateDepthStencilView(dsFull.Get(), nullptr, dsvFullHeap->GetCPUDescriptorHandleForHeapStart());
                auto psoCls1x = MakeQuadPso(psCls, true, false, DXGI_FORMAT_UNKNOWN, 1);
                uint64_t dsPitch = ((uint64_t)W + 255) & ~255ull;
                auto rbSt = CreateBuffer(dev, D3D12_HEAP_TYPE_READBACK, dsPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);

                CheckHr(initAlloc->Reset(), "PerfStAlloc");
                CheckHr(initCmd->Reset(initAlloc, nullptr), "PerfStCmd");
                initCmd->SetGraphicsRootSignature(rsGfx.Get());
                initCmd->SetDescriptorHeaps(2, heaps);
                initCmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                initCmd->IASetVertexBuffers(0, 1, &vbv);
                initCmd->IASetIndexBuffer(&ibv);
                initCmd->RSSetViewports(1, &vpFull); initCmd->RSSetScissorRects(1, &srFull);
                initCmd->ClearRenderTargetView(RtvAt(0), clr0, 0, nullptr);
                initCmd->ClearRenderTargetView(RtvAt(1), clr0, 0, nullptr);
                RecordSceneDraws(initCmd, psoP1Mrt, RtvAt(0), &RtvAt(1), nullptr, rtMask.Get(), RtvAt(3), SrvGpu(0), 1, 0.0f, 0.0f, idTransform, W, H);
                D3D12_RESOURCE_BARRIER bCls[2] = {
                    Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                    Transition(rtColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
                };
                initCmd->ResourceBarrier(2, bCls);
                auto dsvFull = dsvFullHeap->GetCPUDescriptorHandleForHeapStart();
                initCmd->ClearDepthStencilView(dsvFull, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                initCmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvFull);
                initCmd->OMSetStencilRef(1);
                initCmd->SetPipelineState(psoCls1x.Get());
                int32_t clsCb[4] = { (int32_t)W, (int32_t)H, 0, 0 };
                initCmd->SetGraphicsRoot32BitConstants(0, 4, clsCb, 0);
                initCmd->SetGraphicsRootDescriptorTable(2, SrvGpu(4));
                initCmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                initCmd->DrawInstanced(4, 1, 0, 0);
                D3D12_RESOURCE_BARRIER bCp[3] = {
                    Transition(dsFull.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE),
                    Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(rtColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                };
                initCmd->ResourceBarrier(3, bCp);
                D3D12_TEXTURE_COPY_LOCATION srcS = { dsFull.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, { 1 } };
                D3D12_TEXTURE_COPY_LOCATION dstS = { rbSt.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
                dstS.PlacedFootprint.Footprint = { DXGI_FORMAT_R8_UINT, W, H, 1, (UINT)dsPitch };
                initCmd->CopyTextureRegion(&dstS, 0, 0, 0, &srcS, nullptr);
                CheckHr(initCmd->Close(), "PerfStClose");
                ID3D12CommandList* lSt[] = { initCmd };
                queue->ExecuteCommandLists(1, lSt);
                SignalAndWait();

                uint8_t* stPtr = nullptr;
                D3D12_RANGE stRng = { 0, dsPitch * H };
                CheckHr(rbSt->Map(0, &stRng, (void**)&stPtr), "PerfStMap");
                uint64_t act = 0, outside = 0;
                for (uint32_t y = 0; y < H; ++y) {
                    const uint8_t* row = stPtr + (size_t)y * dsPitch;
                    bool inY = ((int32_t)y >= crop.y && (int32_t)y < crop.y + (int32_t)crop.h);
                    for (uint32_t x = 0; x < W; ++x) {
                        if ((row[x] & 1u) != 0) {
                            ++act;
                            if (!inY || (int32_t)x < crop.x || (int32_t)x >= crop.x + (int32_t)crop.w) ++outside;
                        }
                    }
                }
                rbSt->Unmap(0, nullptr);
                sparsePct = 100.0 * (double)act / aFull;
                if (outside > 0) {
                    std::fprintf(stderr, "FATAL: %llu active stencil pixels outside crop on %s %s!\n",
                                 (unsigned long long)outside, sceneTags[si], rs.label);
                    csv.close();
                    return 1;
                }
            }

            std::printf("\n--- %s @ %s | sparse=%.2f%% | crop=%dx%d at (%d,%d) (%.1f%% vp) ---\n",
                        sceneTags[si], rs.label, sparsePct, crop.w, crop.h, crop.x, crop.y, crop.pct);

            for (int mi = 0; mi < 6; ++mi) {
                PerfMethod m = (PerfMethod)mi;

                // Pass A: Isolated resident GPU timestamps (with P0 preheat outside timestamp interval) + CPU rec ms
                std::vector<double> gpuMs, cpuRecMs;
                gpuMs.reserve(kTimed);
                cpuRecMs.reserve(kTimed);
                for (int it = 0; it < kWarm + kTimed; ++it) {
                    bool timed = (it >= kWarm);
                    CheckHr(initAlloc->Reset(), "PerfAllocRst");
                    CheckHr(initCmd->Reset(initAlloc, nullptr), "PerfCmdRst");
                    // Compute P0 keepalive OUTSIDE timestamp interval
                    initCmd->SetComputeRootSignature(rsComp.Get());
                    initCmd->SetPipelineState(psoP0.Get());
                    initCmd->SetComputeRootUnorderedAccessView(0, p0Sink->GetGPUVirtualAddress());
                    initCmd->Dispatch(1536, 1, 1);

                    auto t0 = std::chrono::steady_clock::now();
                    RecordMethodFrame(initCmd, m, timed);
                    CheckHr(initCmd->Close(), "PerfCmdClose");
                    auto t1 = std::chrono::steady_clock::now();

                    ID3D12CommandList* lists[] = { initCmd };
                    queue->ExecuteCommandLists(1, lists);
                    SignalAndWait();

                    if (timed) {
                        uint64_t* qt = nullptr;
                        D3D12_RANGE rq = { 0, 16 };
                        CheckHr(qReadback->Map(0, &rq, (void**)&qt), "PerfQMap");
                        gpuMs.push_back((double)(qt[1] - qt[0]) * 1000.0 / (double)gpuFreq);
                        qReadback->Unmap(0, nullptr);
                        cpuRecMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    }
                }
                Stats gSt = ComputeStats(std::move(gpuMs));
                Stats cSt = ComputeStats(std::move(cpuRecMs));

                // Pass B: True pipelined 2-in-flight End-to-End Wall-Clock ms/frame (no P0, no queries, no readback)
                UINT64 slotFence[2] = { 0, 0 };
                for (int it = 0; it < kWarm; ++it) {
                    int s = it & 1;
                    WaitFence(slotFence[s]);
                    CheckHr(allocPipe[s]->Reset(), "PerfPipeWarmAlloc");
                    CheckHr(cmdPipe[s]->Reset(allocPipe[s].Get(), nullptr), "PerfPipeWarmCmd");
                    RecordMethodFrame(cmdPipe[s].Get(), m, false);
                    CheckHr(cmdPipe[s]->Close(), "PerfPipeWarmClose");
                    ID3D12CommandList* lists[] = { cmdPipe[s].Get() };
                    queue->ExecuteCommandLists(1, lists);
                    CheckHr(queue->Signal(fence, ++fenceVal), "PerfPipeWarmSig");
                    slotFence[s] = fenceVal;
                }
                WaitFence(fenceVal);

                slotFence[0] = slotFence[1] = 0;
                auto wStart = std::chrono::steady_clock::now();
                for (int it = 0; it < kTimed; ++it) {
                    int s = it & 1;
                    WaitFence(slotFence[s]);
                    CheckHr(allocPipe[s]->Reset(), "PerfPipeAllocRst");
                    CheckHr(cmdPipe[s]->Reset(allocPipe[s].Get(), nullptr), "PerfPipeCmdRst");
                    RecordMethodFrame(cmdPipe[s].Get(), m, false);
                    CheckHr(cmdPipe[s]->Close(), "PerfPipeCmdClose");
                    ID3D12CommandList* lists[] = { cmdPipe[s].Get() };
                    queue->ExecuteCommandLists(1, lists);
                    CheckHr(queue->Signal(fence, ++fenceVal), "PerfPipeSig");
                    slotFence[s] = fenceVal;
                }
                WaitFence(fenceVal);
                auto wEnd = std::chrono::steady_clock::now();
                double wallMs = std::chrono::duration<double, std::milli>(wEnd - wStart).count() / (double)kTimed;

                // Exact physical & logical Aux VRAM (MiB)
                uint64_t auxPhys = 0, dsvCropPhys = 0, maskPhys = physMask1x;
                double auxLogical = 0.0;
                const double kMiB = 1024.0 * 1024.0;
                switch (m) {
                case PerfMethod::Ewa1x:
                    auxPhys = 0; auxLogical = 0.0; break;
                case PerfMethod::CesaaCropMsaa4x:
                    auxPhys = physMrt + physDsvCrop4 + physMsaaCrop;
                    dsvCropPhys = physDsvCrop4;
                    auxLogical = (4.0 * aFull + 48.0 * aCrop) / kMiB;
                    break;
                case PerfMethod::Msaa4xFullPs16x:
                case PerfMethod::Msaa4xFullPsEwa:
                    auxPhys = physMsaaFull;
                    auxLogical = (32.0 * aFull) / kMiB;
                    break;
                case PerfMethod::Msaa4xCropPs16x:
                    auxPhys = physMsaaCrop;
                    auxLogical = (32.0 * aCrop) / kMiB;
                    break;
                case PerfMethod::Ssaa2x2:
                    auxPhys = physSsaa;
                    maskPhys = physMask2x;
                    auxLogical = (32.0 * aFull) / kMiB;
                    break;
                }
                double auxPhysMib = (double)auxPhys / kMiB;
                double dsvPhysMib = (double)dsvCropPhys / kMiB;
                double maskPhysMib = (double)maskPhys / kMiB;

                std::printf("  %-38s | GPU %.3f (IQR %.3f) | CPU %.3f | Wall %.3f ms/f | AuxPhys %.2f (Log %.2f) | Mask %.2f MiB\n",
                            methodNames[mi], gSt.median, gSt.iqr, cSt.median, wallMs, auxPhysMib, auxLogical, maskPhysMib);
                char line[1024];
                std::snprintf(line, sizeof(line),
                    "%s,%s,%s,%u,%u,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.2f,%.2f,%.4f,%d,%d,%u,%u,%.2f,%d,%d\n",
                    EscapeCsv(adapterName).c_str(), sceneTags[si], rs.label, W, H, EscapeCsv(methodNames[mi]).c_str(),
                    gSt.median, gSt.p25, gSt.p75, gSt.iqr, cSt.median, wallMs,
                    auxPhysMib, auxLogical, dsvPhysMib, maskPhysMib,
                    sparsePct, crop.x, crop.y, crop.w, crop.h, crop.pct, kWarm, kTimed);
                csv << line;
                csv.flush();
            }
        }
    }

    csv.close();
    std::printf("\n[CESAA_PERF_STUDY=1] Complete. Wrote %s\n", csvPath.filename().string().c_str());
    return 0;
}

} // namespace cesaa_perf

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    fs::path shaderDir = (argc > 1) ? fs::path(argv[1]) : (fs::current_path() / "shaders");
    if (!fs::exists(shaderDir / "ewa_sampling.hlsl")) {
        std::fprintf(stderr, "Cannot locate HLSL directory at: %s\n", shaderDir.string().c_str());
        return 1;
    }

    // 1. Create DXGI + D3D12 hardware device
    ComPtr<IDXGIFactory6> factory;
    CheckHr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "CreateDXGIFactory1");
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> dev;
    for (UINT i = 0; factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 desc;
        adapter->GetDesc1(&desc);
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
        if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) {
            std::printf("[D3D12 Device] %ls\n", desc.Description);
            break;
        }
    }
    if (!dev) { std::fprintf(stderr, "No hardware D3D12 adapter found.\n"); return 1; }

    D3D12_COMMAND_QUEUE_DESC qd = { D3D12_COMMAND_LIST_TYPE_DIRECT };
    ComPtr<ID3D12CommandQueue> queue;
    CheckHr(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
    uint64_t gpuFreq = 0;
    CheckHr(queue->GetTimestampFrequency(&gpuFreq), "GetTimestampFrequency");

    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> cmd;
    CheckHr(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)), "CreateCommandAllocator");
    CheckHr(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd)), "CreateCommandList");

    ComPtr<ID3D12Fence> fence;
    CheckHr(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "CreateFence");
    uint64_t fenceVal = 0;
    HANDLE fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    auto WaitGpu = [&]() {
        CheckHr(queue->Signal(fence.Get(), ++fenceVal), "Signal");
        if (fence->GetCompletedValue() < fenceVal) {
            CheckHr(fence->SetEventOnCompletion(fenceVal, fenceEvent), "SetEventOnCompletion");
            WaitForSingleObject(fenceEvent, INFINITE);
        }
    };

    // 2. Compile the real published HLSL shaders cleanly via DXC
    ComPtr<IDxcCompiler3> compiler;
    ComPtr<IDxcUtils> utils;
    ComPtr<IDxcIncludeHandler> incHandler;
    CheckHr(DxcCreateInstance(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler)), "DxcCompiler");
    CheckHr(DxcCreateInstance(CLSID_DxcUtils, IID_PPV_ARGS(&utils)), "DxcUtils");
    CheckHr(utils->CreateDefaultIncludeHandler(&incHandler), "IncludeHandler");

    if (GetEnvironmentVariableA("CESAA_PERF_STUDY", nullptr, 0) != 0) {
        return cesaa_perf::RunPerfStudy(
            dev.Get(), adapter.Get(), queue.Get(), alloc.Get(), cmd.Get(),
            fence.Get(), fenceEvent, fenceVal, gpuFreq,
            shaderDir, compiler.Get(), utils.Get(), incHandler.Get());
    }

    std::string ewaSrc      = LoadText(shaderDir / "ewa_sampling.hlsl");
    std::string conflictSrc = LoadText(shaderDir / "conflict_mrt.hlsl");
    std::string classifySrc = LoadText(shaderDir / "stencil_classify.hlsl");
    std::string resolveSrc  = LoadText(shaderDir / "sparse_resolve.hlsl");

    // Strip PsMainConflictMrt / cbuffer b0 conflict cleanly by composing a thin host PS entry
    // that literally invokes the unchanged published functions (BuildEwaPlan, SampleEwaWithPlan,
    // ComputeConflictMrtOutput) from the supplement HLSL files.
    auto StripCbufferB0 = [](const std::string& src, const char* cbName) {
        std::string out = src;
        size_t pos = out.find(cbName);
        if (pos != std::string::npos) {
            size_t end = out.find("};", pos);
            if (end != std::string::npos) out.erase(pos, end - pos + 2);
        }
        return out;
    };
    auto BeforePsMain = [](const std::string& src, const char* marker) {
        size_t pos = src.find(marker);
        return (pos != std::string::npos) ? src.substr(0, pos) : src;
    };

    std::string hostMeshHlsl =
        ewaSrc + "\n"
        + StripCbufferB0(BeforePsMain(conflictSrc, "struct PsIn"), "cbuffer ConflictMrtParams") + "\n"
        "cbuffer HostPassParams : register(b1) {\n"
        "    float4 uJitterMode; // .xy = NDC jitter or invViewport (2/W, -2/H) in instanced mode, .z = scale, .w = lodBias\n"
        "};\n"
        "Texture2D<float4> tColor : register(t0);\n"
        "SamplerState sLin : register(s0);\n"
        "struct HostVsIn { float2 pos : POSITION; float2 uv : TEXCOORD0; };\n"
        "struct HostVsOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };\n"
        "HostVsOut VsHost(HostVsIn v) {\n"
        "    HostVsOut o; o.pos = float4(v.pos + uJitterMode.xy, 0.0f, 1.0f); o.uv = v.uv; return o;\n"
        "}\n"
        "struct HostVsInstOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; uint rtSlice : SV_RenderTargetArrayIndex; };\n"
        "HostVsInstOut VsHostInstanced(HostVsIn v, uint iid : SV_InstanceID) {\n"
        "    static const float2 kRgss[4] = {\n"
        "        float2(+0.125f, +0.375f), float2(-0.375f, +0.125f),\n"
        "        float2(+0.375f, -0.125f), float2(-0.125f, -0.375f)\n"
        "    };\n"
        "    uint slice = iid & 3u;\n"
        "    HostVsInstOut o;\n"
        "    o.pos = float4(v.pos + kRgss[slice] * uJitterMode.xy, 0.0f, 1.0f);\n"
        "    o.uv = v.uv;\n"
        "    o.rtSlice = slice;\n"
        "    return o;\n"
        "}\n"
        "float4 PsTriOnly(HostVsOut i) : SV_Target0 {\n"
        "    float4 c = tColor.SampleBias(sLin, i.uv, uJitterMode.w);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n"
        "struct MrtOut { float4 col : SV_Target0; float4 mrt : SV_Target1; };\n"
        "MrtOut PsPass1EwaMrt(HostVsOut i) {\n"
        "    float2 duvdx = ddx(i.uv); float2 duvdy = ddy(i.uv);\n"
        "    EwaPlan plan = BuildEwaPlan(i.uv, duvdx, duvdy);\n"
        "    float4 c = SampleEwaWithPlan(tColor, sLin, i.uv, plan);\n"
        "    MrtOut o; o.col = c;\n"
        "    // Compute Conflict MRT BEFORE discard so 2x2 quad helper-lane ddx/ddy stays well-defined:\n"
        "    o.mrt = ComputeConflictMrtOutput(c.rgb, c.a, c.a, 0u, false);\n"
        "    if (c.a <= 0.0001f) discard;\n"
        "    return o;\n"
        "}\n"
        "float4 PsPass2Rgss(HostVsOut i) : SV_Target0 {\n"
        "    float4 c = tColor.SampleBias(sLin, i.uv, uLodBias);\n"
        "    if (c.a <= 0.0001f) discard; return c;\n"
        "}\n";

    std::string hostFsVs =
        "cbuffer HostPassParams : register(b1) { float4 uJitterMode; };\n"
        "Texture2D<float4> tSrc : register(t0);\n"
        "Texture2DArray<float4> tTapArray : register(t0);\n"
        "struct FsOut { float4 pos : SV_Position; };\n"
        "struct FsInstOut { float4 pos : SV_Position; uint rtSlice : SV_RenderTargetArrayIndex; };\n"
        "FsOut VsQuad(uint vid : SV_VertexID) {\n"
        "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
        "    FsOut o; o.pos = float4(p * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f); return o;\n"
        "}\n"
        "FsInstOut VsQuadInstanced(uint vid : SV_VertexID, uint iid : SV_InstanceID) {\n"
        "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
        "    FsInstOut o;\n"
        "    o.pos = float4(p * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);\n"
        "    o.rtSlice = iid & 3u;\n"
        "    return o;\n"
        "}\n"
        "float4 PsAccumScaled(FsOut i) : SV_Target0 {\n"
        "    return tSrc.Load(int3(int2(i.pos.xy), 0)) * uJitterMode.z;\n"
        "}\n"
        "float4 PsResolveTapArray(FsOut i) : SV_Target0 {\n"
        "    int2 px = int2(i.pos.xy);\n"
        "    float4 s0 = tTapArray.Load(int4(px, 0, 0));\n"
        "    float4 s1 = tTapArray.Load(int4(px, 1, 0));\n"
        "    float4 s2 = tTapArray.Load(int4(px, 2, 0));\n"
        "    float4 s3 = tTapArray.Load(int4(px, 3, 0));\n"
        "    return 0.25f * (s0 + s1 + s2 + s3);\n"
        "}\n";

    auto vsHostByte     = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostMeshHlsl, L"host_mesh.hlsl", L"VsHost", L"vs_6_6");
    auto vsHostInstByte = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostMeshHlsl, L"host_mesh.hlsl", L"VsHostInstanced", L"vs_6_6");
    auto psTriByte      = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostMeshHlsl, L"host_mesh.hlsl", L"PsTriOnly", L"ps_6_6");
    auto psP1Byte       = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostMeshHlsl, L"host_mesh.hlsl", L"PsPass1EwaMrt", L"ps_6_6");
    auto psP2Byte       = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostMeshHlsl, L"host_mesh.hlsl", L"PsPass2Rgss", L"ps_6_6");
    auto vsQuadByte     = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostFsVs, L"fs_quad.hlsl", L"VsQuad", L"vs_6_6");
    auto vsQuadInstByte = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostFsVs, L"fs_quad.hlsl", L"VsQuadInstanced", L"vs_6_6");
    auto psScaleByte    = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostFsVs, L"fs_quad.hlsl", L"PsAccumScaled", L"ps_6_6");
    auto psResArrByte   = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), hostFsVs, L"fs_quad.hlsl", L"PsResolveTapArray", L"ps_6_6");
    auto psClsByte      = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), classifySrc, L"stencil_classify.hlsl", L"PsStencilClassify", L"ps_6_6");
    auto psResByte      = CompileHlsl(compiler.Get(), utils.Get(), incHandler.Get(), resolveSrc, L"sparse_resolve.hlsl", L"PsSparseResolveFull", L"ps_6_6");
    std::printf("[DXC SM 6.6] All published CESAA HLSL shaders compiled cleanly into DXIL.\n");

    // 2B. Query D3D12 physical memory footprint via GetResourceAllocationInfo (4 B/px D24_UNORM_S8_UINT)
    struct AuditRes { const char* name; uint32_t w; uint32_t h; };
    const AuditRes auditRes[] = {
        {"720p ", 1280, 720}, {"1080p", 1920, 1080}, {"1440p", 2560, 1440}, {"4K   ", 3840, 2160}
    };
    std::printf("[D3D12 GetResourceAllocationInfo] Physical transient footprint (DXGI D24_UNORM_S8_UINT = 4 B/px vs Vulkan S8_UINT 1 B/px):\n");
    for (const auto& ar : auditRes) {
        auto QueryMiB = [&](DXGI_FORMAT fmt, uint32_t w, uint32_t h, uint16_t slices, D3D12_RESOURCE_FLAGS flags) {
            D3D12_RESOURCE_DESC d = {};
            d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
            d.Width = w; d.Height = h; d.DepthOrArraySize = slices; d.MipLevels = 1;
            d.Format = fmt; d.SampleDesc.Count = 1; d.Flags = flags;
            D3D12_RESOURCE_ALLOCATION_INFO ai = dev->GetResourceAllocationInfo(0, 1, &d);
            return (double)ai.SizeInBytes / (1024.0 * 1024.0);
        };
        double dsvMib  = QueryMiB(DXGI_FORMAT_D24_UNORM_S8_UINT, ar.w, ar.h, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        double mrtMib  = QueryMiB(DXGI_FORMAT_R8G8B8A8_UNORM, ar.w, ar.h, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        double f16Mib  = QueryMiB(DXGI_FORMAT_R16G16B16A16_FLOAT, ar.w, ar.h, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        double arr4Mib = QueryMiB(DXGI_FORMAT_R16G16B16A16_FLOAT, ar.w, ar.h, 4, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
        double fullTot = dsvMib + mrtMib + 2.0 * f16Mib; // DSV(4) + MRT(4) + Tap(8) + Accum(8) = 24 B/px logical
        std::printf("  %s: D24S8=%.2f MiB (%.2f B/px) | MRT=%.2f MiB | 1xF16=%.2f MiB | 4xArrayF16=%.2f MiB | D3D12 FullSize Aux=%.2f MiB\n",
                    ar.name, dsvMib, (dsvMib * 1048576.0) / ((double)ar.w * ar.h), mrtMib, f16Mib, arr4Mib, fullTot);
    }
    D3D12_FEATURE_DATA_D3D12_OPTIONS opts0 = {};
    dev->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts0, sizeof(opts0));
    std::printf("[D3D12 Options] SV_RenderTargetArrayIndex from VS without GS = %s\n",
                opts0.VPAndRTArrayIndexFromAnyShaderFeedingRasterizerSupportedWithoutGSEmulation ? "SUPPORTED" : "UNSUPPORTED");

    // 3. Build S1 GPU texture & oblique mesh
    const uint32_t W = 1280, H = 720;
    uint32_t texW = 0;
    auto mips = BuildS1MipChain(texW);
    ComPtr<ID3D12Resource> s1Tex = CreateTex2D(dev.Get(), DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, texW, texW, 1, (uint16_t)mips.size(), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);

    std::vector<Vertex> verts;
    std::vector<uint32_t> inds;
    // Canonical 16x16 warped S1 radial lineart quad (256 quads -> split 3 quads into 2 sub-triangles or keep exact S1 grid)
    const uint32_t N = 16;
    for (uint32_t iy = 0; iy <= N; ++iy) {
        float fy = (float)iy / (float)N;
        for (uint32_t ix = 0; ix <= N; ++ix) {
            float fx = (float)ix / (float)N;
            float bx = -0.52f + 1.04f * fx;
            float by = -0.82f + 1.64f * fy;
            float u = 0.02f + 0.96f * fx;
            float v = 0.02f + 0.96f * fy;
            float x = bx + 0.08f * std::sin(by * 2.5f);
            float y = by + 0.04f * std::cos(bx * 3.0f);
            verts.push_back({ {x, y}, {u, v} });
        }
    }
    for (uint32_t iy = 0; iy < N; ++iy) {
        for (uint32_t ix = 0; ix < N; ++ix) {
            uint32_t a = iy * (N + 1) + ix;
            uint32_t b = a + 1;
            uint32_t c = a + (N + 1);
            uint32_t d = c + 1;
            inds.push_back(a); inds.push_back(b); inds.push_back(c);
            inds.push_back(b); inds.push_back(d); inds.push_back(c);
        }
    }

    // Upload VB, IB, and all S1 mip levels
    uint64_t vbBytes = verts.size() * sizeof(Vertex);
    uint64_t ibBytes = inds.size() * sizeof(uint32_t);
    ComPtr<ID3D12Resource> vb = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_DEFAULT, vbBytes, D3D12_RESOURCE_STATE_COPY_DEST);
    ComPtr<ID3D12Resource> ib = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_DEFAULT, ibBytes, D3D12_RESOURCE_STATE_COPY_DEST);
    uint64_t totalTexUpload = 0;
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(mips.size());
    std::vector<UINT> rows(mips.size());
    std::vector<UINT64> rowBytes(mips.size());
    D3D12_RESOURCE_DESC texDesc = s1Tex->GetDesc();
    dev->GetCopyableFootprints(&texDesc, 0, (UINT)mips.size(), 0, fp.data(), rows.data(), rowBytes.data(), &totalTexUpload);

    ComPtr<ID3D12Resource> uploadBuf = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_UPLOAD, vbBytes + ibBytes + totalTexUpload, D3D12_RESOURCE_STATE_GENERIC_READ);
    uint8_t* uPtr = nullptr;
    CheckHr(uploadBuf->Map(0, nullptr, (void**)&uPtr), "Map upload");
    std::memcpy(uPtr, verts.data(), vbBytes);
    std::memcpy(uPtr + vbBytes, inds.data(), ibBytes);
    uint8_t* texUp = uPtr + vbBytes + ibBytes;
    for (size_t m = 0; m < mips.size(); ++m) {
        uint32_t mw = texW >> m;
        for (uint32_t r = 0; r < rows[m]; ++r) {
            std::memcpy(texUp + fp[m].Offset + r * fp[m].Footprint.RowPitch, mips[m].data() + r * mw * 4, mw * 4);
        }
    }
    uploadBuf->Unmap(0, nullptr);

    cmd->CopyBufferRegion(vb.Get(), 0, uploadBuf.Get(), 0, vbBytes);
    cmd->CopyBufferRegion(ib.Get(), 0, uploadBuf.Get(), vbBytes, ibBytes);
    for (UINT m = 0; m < (UINT)mips.size(); ++m) {
        D3D12_TEXTURE_COPY_LOCATION dst = { s1Tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {m} };
        D3D12_TEXTURE_COPY_LOCATION src = { uploadBuf.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
        src.PlacedFootprint = fp[m];
        src.PlacedFootprint.Offset += vbBytes + ibBytes;
        cmd->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    D3D12_RESOURCE_BARRIER initBarriers[3] = {
        Transition(vb.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
        Transition(ib.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_INDEX_BUFFER),
        Transition(s1Tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
    };
    cmd->ResourceBarrier(3, initBarriers);

    // 4. Eq. (14) Selector: Check full vs cropped S1 bounds before Pass 2A Stencil Classify
    // Direct3D 12 lacks a standalone S8_UINT DSV format and therefore uses D24_UNORM_S8_UINT (b_s = 4 B/px).
    // S1 covers almost the entire 1280x720 canvas (crop > 55.6%), so Eq. (14) selects Full-Size.
    const float bTap = 8.0f, bAcc = 8.0f, bConf = 4.0f, bStencil = 4.0f;
    const uint64_t aFull = (uint64_t)W * H;
    const uint64_t aCrop = (uint64_t)W * H;
    bool useCropped = (4.0 * aFull + aCrop * (bStencil + 4.0 * bTap)) <= (bConf + bStencil + bTap + bAcc) * aFull;
    std::printf("[Eq. (14) Selector] S1 active crop=100.0%% (D3D12 b_s=4, threshold 20/36=55.6%%) -> Strategy: %s\n", useCropped ? "Cropped-4Tap" : "FullSize");

    // 5. Render targets & descriptors
    D3D12_CLEAR_VALUE clrF16 = {}; clrF16.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    D3D12_CLEAR_VALUE clrMrt = {}; clrMrt.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    D3D12_CLEAR_VALUE clrDs  = {}; clrDs.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
    auto rtColor   = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtTri     = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtRef     = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtAccum      = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtScratchTap = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtMrt        = CreateTex2D(dev.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrMrt);
    auto dsStencil    = CreateTex2D(dev.Get(), DXGI_FORMAT_D24_UNORM_S8_UINT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &clrDs);
    auto rtTapArray   = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 4, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto dsArray      = CreateTex2D(dev.Get(), DXGI_FORMAT_D24_UNORM_S8_UINT, W, H, 4, 1, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, &clrDs);
    auto rtRes4Pass   = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);
    auto rtResInst    = CreateTex2D(dev.Get(), DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, 1, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_STATE_RENDER_TARGET, &clrF16);

    auto MakeHeap = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool vis) {
        D3D12_DESCRIPTOR_HEAP_DESC d = { t, n, vis ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE };
        ComPtr<ID3D12DescriptorHeap> h;
        CheckHr(dev->CreateDescriptorHeap(&d, IID_PPV_ARGS(&h)), "CreateDescriptorHeap");
        return h;
    };
    auto rtvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 14, false);
    auto dsvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 6, false);
    auto srvHeap  = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 10, true);
    auto sampHeap = MakeHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, 3, true);

    UINT rtvStep  = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    UINT dsvStep  = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    UINT srvStep  = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    UINT sampStep = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    auto RtvH = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = rtvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * rtvStep; return h; };
    auto DsvH = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = dsvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * dsvStep; return h; };
    auto SrvCpu = [&](UINT i) { D3D12_CPU_DESCRIPTOR_HANDLE h = srvHeap->GetCPUDescriptorHandleForHeapStart(); h.ptr += (SIZE_T)i * srvStep; return h; };
    auto SrvGpu = [&](UINT i) { D3D12_GPU_DESCRIPTOR_HANDLE h = srvHeap->GetGPUDescriptorHandleForHeapStart(); h.ptr += (UINT64)i * srvStep; return h; };

    dev->CreateRenderTargetView(rtColor.Get(), nullptr, RtvH(0));
    dev->CreateRenderTargetView(rtMrt.Get(), nullptr, RtvH(1));
    dev->CreateRenderTargetView(rtAccum.Get(), nullptr, RtvH(2));
    dev->CreateRenderTargetView(rtTri.Get(), nullptr, RtvH(3));
    dev->CreateRenderTargetView(rtRef.Get(), nullptr, RtvH(4));
    dev->CreateRenderTargetView(rtScratchTap.Get(), nullptr, RtvH(5));
    for (UINT k = 0; k < 4; ++k) {
        D3D12_RENDER_TARGET_VIEW_DESC rvd = {};
        rvd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        rvd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        rvd.Texture2DArray.FirstArraySlice = k;
        rvd.Texture2DArray.ArraySize = 1;
        dev->CreateRenderTargetView(rtTapArray.Get(), &rvd, RtvH(6 + k));
    }
    {
        D3D12_RENDER_TARGET_VIEW_DESC rvd = {};
        rvd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        rvd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
        rvd.Texture2DArray.FirstArraySlice = 0;
        rvd.Texture2DArray.ArraySize = 4;
        dev->CreateRenderTargetView(rtTapArray.Get(), &rvd, RtvH(10));
    }
    dev->CreateRenderTargetView(rtRes4Pass.Get(), nullptr, RtvH(11));
    dev->CreateRenderTargetView(rtResInst.Get(), nullptr, RtvH(12));

    dev->CreateDepthStencilView(dsStencil.Get(), nullptr, DsvH(0));
    for (UINT k = 0; k < 4; ++k) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dsd = {};
        dsd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dsd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        dsd.Texture2DArray.FirstArraySlice = k;
        dsd.Texture2DArray.ArraySize = 1;
        dev->CreateDepthStencilView(dsArray.Get(), &dsd, DsvH(1 + k));
    }
    {
        D3D12_DEPTH_STENCIL_VIEW_DESC dsd = {};
        dsd.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dsd.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
        dsd.Texture2DArray.FirstArraySlice = 0;
        dsd.Texture2DArray.ArraySize = 4;
        dev->CreateDepthStencilView(dsArray.Get(), &dsd, DsvH(5));
    }

    D3D12_SHADER_RESOURCE_VIEW_DESC srvd = {};
    srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    srvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM_SRGB; srvd.Texture2D.MipLevels = (UINT)mips.size();
    dev->CreateShaderResourceView(s1Tex.Get(), &srvd, SrvCpu(0)); // t0: s1Tex
    srvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM; srvd.Texture2D.MipLevels = 1;
    dev->CreateShaderResourceView(rtMrt.Get(), &srvd, SrvCpu(1)); // t0 for classify
    srvd.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
    dev->CreateShaderResourceView(rtColor.Get(), &srvd, SrvCpu(2)); // t1 for classify
    dev->CreateShaderResourceView(rtAccum.Get(), &srvd, SrvCpu(3)); // t0 for resolve
    dev->CreateShaderResourceView(rtScratchTap.Get(), &srvd, SrvCpu(4)); // t0 for tap accum
    dev->CreateShaderResourceView(rtColor.Get(), &srvd, SrvCpu(5)); // t0 for ref accum
    {
        D3D12_SHADER_RESOURCE_VIEW_DESC asrv = {};
        asrv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        asrv.Format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        asrv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        asrv.Texture2DArray.MipLevels = 1;
        asrv.Texture2DArray.FirstArraySlice = 0;
        asrv.Texture2DArray.ArraySize = 4;
        dev->CreateShaderResourceView(rtTapArray.Get(), &asrv, SrvCpu(6)); // t0 for tap array resolve
    }

    D3D12_SAMPLER_DESC sd = {};
    sd.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sd.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_CPU_DESCRIPTOR_HANDLE sampLinCpu = sampHeap->GetCPUDescriptorHandleForHeapStart();
    dev->CreateSampler(&sd, sampLinCpu);

    D3D12_SAMPLER_DESC sdAniso = {};
    sdAniso.Filter = D3D12_FILTER_ANISOTROPIC;
    sdAniso.AddressU = sdAniso.AddressV = sdAniso.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    sdAniso.MaxAnisotropy = 16;
    sdAniso.MaxLOD = D3D12_FLOAT32_MAX;
    D3D12_CPU_DESCRIPTOR_HANDLE sampAnisoCpu = sampLinCpu;
    sampAnisoCpu.ptr += sampStep;
    dev->CreateSampler(&sdAniso, sampAnisoCpu);

    D3D12_SAMPLER_DESC sdAniso8 = sdAniso;
    sdAniso8.MaxAnisotropy = 8;
    D3D12_CPU_DESCRIPTOR_HANDLE sampAniso8Cpu = sampAnisoCpu;
    sampAniso8Cpu.ptr += sampStep;
    dev->CreateSampler(&sdAniso8, sampAniso8Cpu);

    // 6. Root signature: b0 = 12 uint32s (CesaaEwaParams / ClassifyParams / SparseRgssParams),
    //    b1 = 4 uint32s (HostPassParams), t0..t1 SRVs, s0 Sampler
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    ranges[1] = { D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, 1, 0, 0, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
    D3D12_ROOT_PARAMETER rps[4] = {};
    rps[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rps[0].Constants = { 0, 0, 12 };
    rps[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    rps[1].Constants = { 1, 0, 4 };
    rps[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rps[2].DescriptorTable = { 1, &ranges[0] };
    rps[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rps[3].DescriptorTable = { 1, &ranges[1] };

    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 4;
    rsd.pParameters = rps;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rsBlob, rsErr;
    CheckHr(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsBlob, &rsErr), "SerializeRS");
    ComPtr<ID3D12RootSignature> rs;
    CheckHr(dev->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&rs)), "CreateRS");

    D3D12_INPUT_ELEMENT_DESC ied[2] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
    };

    auto MakePso = [&](const std::vector<uint8_t>& vs, const std::vector<uint8_t>& ps,
                       UINT numRt, DXGI_FORMAT rt0, DXGI_FORMAT rt1, DXGI_FORMAT dsFmt,
                       const D3D12_BLEND_DESC& blend, const D3D12_DEPTH_STENCIL_DESC& ds, bool hasInput) {
        D3D12_GRAPHICS_PIPELINE_STATE_DESC p = {};
        p.pRootSignature = rs.Get();
        p.VS = { vs.data(), vs.size() };
        p.PS = { ps.data(), ps.size() };
        p.BlendState = blend;
        p.SampleMask = UINT_MAX;
        p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        p.DepthStencilState = ds;
        if (hasInput) p.InputLayout = { ied, 2 };
        p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        p.NumRenderTargets = numRt;
        p.RTVFormats[0] = rt0;
        if (numRt > 1) p.RTVFormats[1] = rt1;
        p.DSVFormat = dsFmt;
        p.SampleDesc.Count = 1;
        ComPtr<ID3D12PipelineState> pso;
        CheckHr(dev->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&pso)), "CreatePSO");
        return pso;
    };

    D3D12_BLEND_DESC blendPremul = {};
    blendPremul.RenderTarget[0].BlendEnable = TRUE;
    blendPremul.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
    blendPremul.RenderTarget[0].DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    blendPremul.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    blendPremul.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
    blendPremul.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
    blendPremul.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blendPremul.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

    // Pass 1 Dual MRT blend: slot 0 premul color, slot 1 EXACT Table 1 Conflict MRT ROP blend
    D3D12_BLEND_DESC blendP1Mrt = blendPremul;
    blendP1Mrt.IndependentBlendEnable = TRUE;
    blendP1Mrt.RenderTarget[1] = blendPremul.RenderTarget[0];

    D3D12_BLEND_DESC blendAdd = {};
    blendAdd.RenderTarget[0].BlendEnable = TRUE;
    blendAdd.RenderTarget[0].SrcBlend = D3D12_BLEND_ONE;
    blendAdd.RenderTarget[0].DestBlend = D3D12_BLEND_ONE;
    blendAdd.RenderTarget[0].BlendOp = D3D12_BLEND_OP_ADD;
    blendAdd.RenderTarget[0].SrcBlendAlpha = D3D12_BLEND_ONE;
    blendAdd.RenderTarget[0].DestBlendAlpha = D3D12_BLEND_ONE;
    blendAdd.RenderTarget[0].BlendOpAlpha = D3D12_BLEND_OP_ADD;
    blendAdd.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

    D3D12_BLEND_DESC blendReplace = {};
    blendReplace.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;

    D3D12_DEPTH_STENCIL_DESC dsOff = {};
    D3D12_DEPTH_STENCIL_DESC dsWriteStencil = {};
    dsWriteStencil.StencilEnable = TRUE;
    dsWriteStencil.StencilWriteMask = 0xFF;
    dsWriteStencil.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    dsWriteStencil.FrontFace.StencilPassOp = D3D12_STENCIL_OP_REPLACE;
    dsWriteStencil.FrontFace.StencilFailOp = D3D12_STENCIL_OP_KEEP;
    dsWriteStencil.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_KEEP;
    dsWriteStencil.BackFace = dsWriteStencil.FrontFace;

    D3D12_DEPTH_STENCIL_DESC dsTestStencil = {};
    dsTestStencil.StencilEnable = TRUE;
    dsTestStencil.StencilReadMask = 0xFF;
    dsTestStencil.FrontFace.StencilFunc = D3D12_COMPARISON_FUNC_EQUAL;
    dsTestStencil.FrontFace.StencilPassOp = D3D12_STENCIL_OP_KEEP;
    dsTestStencil.FrontFace.StencilFailOp = D3D12_STENCIL_OP_KEEP;
    dsTestStencil.FrontFace.StencilDepthFailOp = D3D12_STENCIL_OP_KEEP;
    dsTestStencil.BackFace = dsTestStencil.FrontFace;

    auto psoTri     = MakePso(vsHostByte, psTriByte,  1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, blendPremul, dsOff, true);
    auto psoP1Mrt   = MakePso(vsHostByte, psP1Byte,   2, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, blendP1Mrt, dsOff, true);
    auto psoCls     = MakePso(vsQuadByte, psClsByte,  0, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendReplace, dsWriteStencil, false);
    auto psoP2Rgss  = MakePso(vsHostByte, psP2Byte,   1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendPremul, dsTestStencil, true);
    auto psoAccumDs = MakePso(vsQuadByte, psScaleByte,1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendAdd, dsTestStencil, false);
    auto psoAccumNo  = MakePso(vsQuadByte, psScaleByte,1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, blendAdd, dsOff, false);
    auto psoResolve  = MakePso(vsQuadByte, psResByte,  1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendReplace, dsTestStencil, false);
    auto psoClsInst  = MakePso(vsQuadInstByte, psClsByte, 0, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendReplace, dsWriteStencil, false);
    auto psoP2Inst   = MakePso(vsHostInstByte, psP2Byte,  1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendPremul, dsTestStencil, true);
    auto psoResArr   = MakePso(vsQuadByte, psResArrByte,  1, DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_D24_UNORM_S8_UINT, blendReplace, dsTestStencil, false);

    // Timestamp query heap & readback buffers
    D3D12_QUERY_HEAP_DESC qhd = { D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 16 };
    ComPtr<ID3D12QueryHeap> qHeap;
    CheckHr(dev->CreateQueryHeap(&qhd, IID_PPV_ARGS(&qHeap)), "CreateQueryHeap");
    auto qReadback = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, 16 * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST);

    const UINT64 texRowPitch = ((uint64_t)W * 8 + 255) & ~255ull;
    const UINT64 dsRowPitch  = ((uint64_t)W * 4 + 255) & ~255ull;
    auto rbColor = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbTri   = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbRef   = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbSten  = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, dsRowPitch * H,  D3D12_RESOURCE_STATE_COPY_DEST);
    auto rb4Pass = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);
    auto rbInst  = CreateBuffer(dev.Get(), D3D12_HEAP_TYPE_READBACK, texRowPitch * H, D3D12_RESOURCE_STATE_COPY_DEST);

    D3D12_VIEWPORT vp = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
    D3D12_RECT sc = { 0, 0, (LONG)W, (LONG)H };
    D3D12_VERTEX_BUFFER_VIEW vbv = { vb->GetGPUVirtualAddress(), (UINT)vbBytes, sizeof(Vertex) };
    D3D12_INDEX_BUFFER_VIEW  ibv = { ib->GetGPUVirtualAddress(), (UINT)ibBytes, DXGI_FORMAT_R32_UINT };

    float ewaP1[12] = { (float)texW, (float)texW, 1.0f / (float)texW, 1.0f / (float)texW, (float)(mips.size() - 1), 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f };
    float ewaP2[12] = { (float)texW, (float)texW, 1.0f / (float)texW, 1.0f / (float)texW, (float)(mips.size() - 1), 1.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f };
    int32_t clsParams[4] = { (int32_t)W, (int32_t)H, 0, 0 };
    const float zeroClr[4] = { 0, 0, 0, 0 };

    auto BindCommon = [&]() {
        ID3D12DescriptorHeap* heaps[2] = { srvHeap.Get(), sampHeap.Get() };
        cmd->SetDescriptorHeaps(2, heaps);
        cmd->SetGraphicsRootSignature(rs.Get());
        cmd->SetGraphicsRootDescriptorTable(3, sampHeap->GetGPUDescriptorHandleForHeapStart());
        cmd->RSSetViewports(1, &vp);
        cmd->RSSetScissorRects(1, &sc);
        cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    };

    // 7. Execute: (A) 1x Trilinear, (B) 64-spp 8x8 D3D12 Reference, (C) Warmup + Measured CESAA
    BindCommon();
    D3D12_CPU_DESCRIPTOR_HANDLE dsvH = dsvHeap->GetCPUDescriptorHandleForHeapStart();

    // (A) 1x Trilinear baseline
    cmd->ClearRenderTargetView(RtvH(3), zeroClr, 0, nullptr);
    D3D12_CPU_DESCRIPTOR_HANDLE triRtv = RtvH(3);
    cmd->OMSetRenderTargets(1, &triRtv, FALSE, nullptr);
    cmd->SetPipelineState(psoTri.Get());
    cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
    float jit0[4] = { 0, 0, 0, 0 };
    cmd->SetGraphicsRoot32BitConstants(1, 4, jit0, 0);
    cmd->IASetVertexBuffers(0, 1, &vbv);
    cmd->IASetIndexBuffer(&ibv);
    cmd->DrawIndexedInstanced((UINT)inds.size(), 1, 0, 0, 0);

    // (B) 64-spp Stratified 8x8 D3D12 Reference accumulated in rtRef (Level-0 Bilinear via Min/Max LOD clamp)
    D3D12_GPU_DESCRIPTOR_HANDLE sampLinGpu = sampHeap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE sampAnisoGpu = sampLinGpu;
    sampAnisoGpu.ptr += sampStep;
    D3D12_GPU_DESCRIPTOR_HANDLE sampAniso8Gpu = sampAnisoGpu;
    sampAniso8Gpu.ptr += sampStep;
    cmd->ClearRenderTargetView(RtvH(4), zeroClr, 0, nullptr);
    for (int sy = 0; sy < 8; ++sy) {
        for (int sx = 0; sx < 8; ++sx) {
            float dxPx = ((float)sx + 0.5f) / 8.0f - 0.5f;
            float dyPx = ((float)sy + 0.5f) / 8.0f - 0.5f;
            float jit[4] = { 2.0f * dxPx / (float)W, -2.0f * dyPx / (float)H, 1.0f / 64.0f, -16.0f };
            cmd->ClearRenderTargetView(RtvH(0), zeroClr, 0, nullptr);
            D3D12_CPU_DESCRIPTOR_HANDLE cRtv = RtvH(0);
            cmd->OMSetRenderTargets(1, &cRtv, FALSE, nullptr);
            cmd->SetPipelineState(psoTri.Get());
            cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
            cmd->SetGraphicsRootDescriptorTable(3, sampLinGpu);
            cmd->SetGraphicsRoot32BitConstants(1, 4, jit, 0);
            cmd->DrawIndexedInstanced((UINT)inds.size(), 1, 0, 0, 0);

            D3D12_RESOURCE_BARRIER b1 = Transition(rtColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(1, &b1);
            D3D12_CPU_DESCRIPTOR_HANDLE refRtv = RtvH(4);
            cmd->OMSetRenderTargets(1, &refRtv, FALSE, nullptr);
            cmd->SetPipelineState(psoAccumNo.Get());
            cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(5));
            cmd->SetGraphicsRootDescriptorTable(3, sampLinGpu);
            cmd->SetGraphicsRoot32BitConstants(1, 4, jit, 0);
            cmd->DrawInstanced(3, 1, 0, 0);
            D3D12_RESOURCE_BARRIER b2 = Transition(rtColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmd->ResourceBarrier(1, &b2);
        }
    }
    cmd->Close();
    ID3D12CommandList* initLists[] = { cmd.Get() };
    queue->ExecuteCommandLists(1, initLists);
    WaitGpu();

    // (C) CESAA full pass sequence: 10 warmup + 1 measured iteration with D3D12 hardware timestamps
    const float rgss[4][2] = { {+0.125f, +0.375f}, {-0.375f, +0.125f}, {+0.375f, -0.125f}, {-0.125f, -0.375f} };
    uint64_t ts[5] = {};
    for (int iter = 0; iter < 11; ++iter) {
        bool measure = (iter == 10);
        CheckHr(alloc->Reset(), "alloc->Reset");
        CheckHr(cmd->Reset(alloc.Get(), nullptr), "cmd->Reset");
        BindCommon();
        cmd->IASetVertexBuffers(0, 1, &vbv);
        cmd->IASetIndexBuffer(&ibv);

        if (measure) cmd->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

        // Pass 1: Calibrated-EWA + Conflict MRT (single unified blend state)
        cmd->ClearRenderTargetView(RtvH(0), zeroClr, 0, nullptr);
        cmd->ClearRenderTargetView(RtvH(1), zeroClr, 0, nullptr);
        D3D12_CPU_DESCRIPTOR_HANDLE p1Rtvs[2] = { RtvH(0), RtvH(1) };
        cmd->OMSetRenderTargets(2, p1Rtvs, FALSE, nullptr);
        cmd->SetPipelineState(psoP1Mrt.Get());
        cmd->SetGraphicsRoot32BitConstants(0, 12, ewaP1, 0);
        cmd->SetGraphicsRoot32BitConstants(1, 4, jit0, 0);
        cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
        cmd->SetGraphicsRootDescriptorTable(3, sampLinGpu);
        cmd->DrawIndexedInstanced((UINT)inds.size(), 1, 0, 0, 0);

        D3D12_RESOURCE_BARRIER p1ToCls[2] = {
            Transition(rtColor.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
            Transition(rtMrt.Get(),   D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        };
        cmd->ResourceBarrier(2, p1ToCls);
        if (measure) cmd->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

        // Pass 2A: Stencil Classifier (stencil_classify.hlsl)
        cmd->ClearDepthStencilView(dsvH, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
        cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvH);
        cmd->OMSetStencilRef(1);
        cmd->SetPipelineState(psoCls.Get());
        cmd->SetGraphicsRoot32BitConstants(0, 4, clsParams, 0);
        cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(1));
        cmd->DrawInstanced(3, 1, 0, 0);

        D3D12_RESOURCE_BARRIER dsRead = Transition(dsStencil.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_DEPTH_READ);
        cmd->ResourceBarrier(1, &dsRead);
        if (measure) cmd->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 2);

        // Pass 2B: Sparse 4-Tap RGSS (8x HW Aniso at DeltaLOD = -1) under HW Stencil == 1
        cmd->ClearRenderTargetView(RtvH(2), zeroClr, 0, nullptr);
        for (int k = 0; k < 4; ++k) {
            cmd->ClearRenderTargetView(RtvH(5), zeroClr, 0, nullptr);
            D3D12_CPU_DESCRIPTOR_HANDLE tapRtv = RtvH(5);
            cmd->OMSetRenderTargets(1, &tapRtv, FALSE, &dsvH);
            cmd->OMSetStencilRef(1);
            cmd->SetPipelineState(psoP2Rgss.Get());
            float jitK[4] = { 2.0f * rgss[k][0] / (float)W, -2.0f * rgss[k][1] / (float)H, 0.25f, 0.0f };
            cmd->SetGraphicsRoot32BitConstants(0, 12, ewaP2, 0);
            cmd->SetGraphicsRoot32BitConstants(1, 4, jitK, 0);
            cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
            cmd->SetGraphicsRootDescriptorTable(3, sampAniso8Gpu);
            cmd->DrawIndexedInstanced((UINT)inds.size(), 1, 0, 0, 0);

            D3D12_RESOURCE_BARRIER tapRdy = Transition(rtScratchTap.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
            cmd->ResourceBarrier(1, &tapRdy);
            D3D12_CPU_DESCRIPTOR_HANDLE accRtv = RtvH(2);
            cmd->OMSetRenderTargets(1, &accRtv, FALSE, &dsvH);
            cmd->OMSetStencilRef(1);
            cmd->SetPipelineState(psoAccumDs.Get());
            cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(4));
            cmd->SetGraphicsRootDescriptorTable(3, sampLinGpu);
            cmd->SetGraphicsRoot32BitConstants(1, 4, jitK, 0);
            cmd->DrawInstanced(3, 1, 0, 0);
            D3D12_RESOURCE_BARRIER tapBack = Transition(rtScratchTap.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            cmd->ResourceBarrier(1, &tapBack);
        }
        if (measure) cmd->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 3);

        // Pass 2C: Stencil-masked Sparse Resolve (sparse_resolve.hlsl PsSparseResolveFull)
        D3D12_RESOURCE_BARRIER resBarriers[2] = {
            Transition(rtColor.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            Transition(rtAccum.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        };
        cmd->ResourceBarrier(2, resBarriers);
        D3D12_CPU_DESCRIPTOR_HANDLE finalRtv = RtvH(0);
        cmd->OMSetRenderTargets(1, &finalRtv, FALSE, &dsvH);
        cmd->OMSetStencilRef(1);
        cmd->SetPipelineState(psoResolve.Get());
        cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(3));
        cmd->DrawInstanced(3, 1, 0, 0);
        if (measure) cmd->EndQuery(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 4);

        D3D12_RESOURCE_BARRIER restore[3] = {
            Transition(rtMrt.Get(),   D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            Transition(rtAccum.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
            Transition(dsStencil.Get(), D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE),
        };
        cmd->ResourceBarrier(3, restore);

        if (measure) {
            cmd->ResolveQueryData(qHeap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 5, qReadback.Get(), 0);
            D3D12_RESOURCE_BARRIER copyB[4] = {
                Transition(rtColor.Get(),   D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                Transition(rtTri.Get(),     D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                Transition(rtRef.Get(),     D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE),
                Transition(dsStencil.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE,   D3D12_RESOURCE_STATE_COPY_SOURCE),
            };
            cmd->ResourceBarrier(4, copyB);
            auto CopyTexRb = [&](ID3D12Resource* src, UINT sub, UINT64 pitch, DXGI_FORMAT fmt, ID3D12Resource* dst) {
                D3D12_TEXTURE_COPY_LOCATION d = { dst, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
                d.PlacedFootprint.Footprint = { fmt, W, H, 1, (UINT)pitch };
                D3D12_TEXTURE_COPY_LOCATION s = { src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {sub} };
                cmd->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
            };
            CopyTexRb(rtColor.Get(), 0, texRowPitch, DXGI_FORMAT_R16G16B16A16_FLOAT, rbColor.Get());
            CopyTexRb(rtTri.Get(),   0, texRowPitch, DXGI_FORMAT_R16G16B16A16_FLOAT, rbTri.Get());
            CopyTexRb(rtRef.Get(),   0, texRowPitch, DXGI_FORMAT_R16G16B16A16_FLOAT, rbRef.Get());
            CopyTexRb(dsStencil.Get(), 1, dsRowPitch, DXGI_FORMAT_R8_UINT, rbSten.Get());
        }
        cmd->Close();
        ID3D12CommandList* runList[] = { cmd.Get() };
        queue->ExecuteCommandLists(1, runList);
        WaitGpu();
    }

    uint64_t* qPtr = nullptr;
    CheckHr(qReadback->Map(0, nullptr, (void**)&qPtr), "Map query");
    std::memcpy(ts, qPtr, sizeof(ts));
    qReadback->Unmap(0, nullptr);
    double toMs = 1000.0 / (double)gpuFreq;
    double p1Ms = (ts[1] - ts[0]) * toMs;
    double clMs = (ts[2] - ts[1]) * toMs;
    double spMs = (ts[3] - ts[2]) * toMs;
    double rsMs = (ts[4] - ts[3]) * toMs;
    std::printf("[D3D12 Timings S1 720p] Pass1=%.3f ms | Classify=%.3f ms | Sparse=%.3f ms | Resolve=%.3f ms | Total=%.3f ms\n",
                p1Ms, clMs, spMs, rsMs, p1Ms + clMs + spMs + rsMs);

    uint8_t *pCol = nullptr, *pTri = nullptr, *pRef = nullptr, *pSt = nullptr;
    CheckHr(rbColor->Map(0, nullptr, (void**)&pCol), "Map rbColor");
    CheckHr(rbTri->Map(0, nullptr, (void**)&pTri), "Map rbTri");
    CheckHr(rbRef->Map(0, nullptr, (void**)&pRef), "Map rbRef");
    CheckHr(rbSten->Map(0, nullptr, (void**)&pSt), "Map rbSten");

    uint64_t activeStencil = 0;
    double mseTri = 0.0, mseCesaa = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        const uint16_t* rCol = (const uint16_t*)(pCol + y * texRowPitch);
        const uint16_t* rTri = (const uint16_t*)(pTri + y * texRowPitch);
        const uint16_t* rRef = (const uint16_t*)(pRef + y * texRowPitch);
        const uint8_t*  rSt  = pSt + y * dsRowPitch;
        for (uint32_t x = 0; x < W; ++x) {
            if ((rSt[x] & 1u) != 0) activeStencil++;
            double aRef = std::clamp((double)HalfToFloat(rRef[x * 4 + 3]), 0.0, 1.0);
            double aTri = std::clamp((double)HalfToFloat(rTri[x * 4 + 3]), 0.0, 1.0);
            double aCes = std::clamp((double)HalfToFloat(rCol[x * 4 + 3]), 0.0, 1.0);
            for (int c = 0; c < 3; ++c) {
                double wRef = LinearToSrgb((float)(std::max(0.0f, HalfToFloat(rRef[x * 4 + c])) + (1.0 - aRef)));
                double wTri = LinearToSrgb((float)(std::max(0.0f, HalfToFloat(rTri[x * 4 + c])) + (1.0 - aTri)));
                double wCes = LinearToSrgb((float)(std::max(0.0f, HalfToFloat(rCol[x * 4 + c])) + (1.0 - aCes)));
                mseTri   += (wTri - wRef) * (wTri - wRef);
                mseCesaa += (wCes - wRef) * (wCes - wRef);
            }
        }
    }
    double denom = 3.0 * (double)W * (double)H;
    double psnrTri   = -10.0 * std::log10(std::max(mseTri / denom, 1e-12));
    double psnrCesaa = -10.0 * std::log10(std::max(mseCesaa / denom, 1e-12));
    std::printf("[D3D12 S1 Quality] Active Stencil: %.2f%% | 1x Trilinear PSNR-W=%.2f dB | CESAA PSNR-W=%.2f dB (+%.2f dB)\n",
                100.0 * (double)activeStencil / ((double)W * H), psnrTri, psnrCesaa, psnrCesaa - psnrTri);

    // 8. 259-Drawable CPU Recording Benchmark: 4-Pass Replay vs 1-Pass 4-Instance SV_RenderTargetArrayIndex
    struct DrawSeg { UINT count; UINT start; };
    std::vector<DrawSeg> drawSegs;
    drawSegs.reserve(259);
    for (UINT q = 0; q < 253; ++q) drawSegs.push_back({6u, q * 6u});
    for (UINT q = 253; q < 256; ++q) {
        drawSegs.push_back({3u, q * 6u});
        drawSegs.push_back({3u, q * 6u + 3u});
    } // Exact 259 indexed draw calls covering the identical 16x16 S1 mesh

    auto MedianMs = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    const int kWarm = 60, kTimed = 120;
    std::vector<double> rec4PassMs, recInstMs;
    rec4PassMs.reserve(kTimed);
    recInstMs.reserve(kTimed);
    float invVpConst[4] = { 2.0f / (float)W, -2.0f / (float)H, 1.0f, 0.0f };

    // Ensure rtMrt is PIXEL_SHADER_RESOURCE (left in RENDER_TARGET after restore[] above)
    {
        CheckHr(alloc->Reset(), "alloc->Reset prep");
        CheckHr(cmd->Reset(alloc.Get(), nullptr), "cmd->Reset prep");
        D3D12_RESOURCE_BARRIER bPrep[1] = {
            Transition(rtMrt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
        };
        cmd->ResourceBarrier(1, bPrep);
        cmd->Close();
        ID3D12CommandList* l[] = { cmd.Get() };
        queue->ExecuteCommandLists(1, l);
        WaitGpu();
    }

    for (int mode = 0; mode < 2; ++mode) {
        for (int iter = 0; iter < kWarm + kTimed; ++iter) {
            bool isLast = (iter == kWarm + kTimed - 1);
            auto t0 = std::chrono::steady_clock::now();
            CheckHr(alloc->Reset(), "alloc->Reset bench");
            CheckHr(cmd->Reset(alloc.Get(), nullptr), "cmd->Reset bench");
            BindCommon();
            cmd->IASetVertexBuffers(0, 1, &vbv);
            cmd->IASetIndexBuffer(&ibv);

            if (mode == 0) {
                // 4-Pass Replay: classify each slice (or copy) + 4 passes x 259 draws + resolve
                for (UINT k = 0; k < 4; ++k) {
                    D3D12_CPU_DESCRIPTOR_HANDLE dsvK = DsvH(1 + k);
                    cmd->ClearDepthStencilView(dsvK, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                    cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvK);
                    cmd->OMSetStencilRef(1);
                    cmd->SetPipelineState(psoCls.Get());
                    cmd->SetGraphicsRoot32BitConstants(0, 4, clsParams, 0);
                    cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(1));
                    cmd->DrawInstanced(3, 1, 0, 0);
                }
                D3D12_RESOURCE_BARRIER dsReadArr = Transition(dsArray.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_DEPTH_READ);
                cmd->ResourceBarrier(1, &dsReadArr);
                for (UINT k = 0; k < 4; ++k) {
                    D3D12_CPU_DESCRIPTOR_HANDLE rtvK = RtvH(6 + k);
                    D3D12_CPU_DESCRIPTOR_HANDLE dsvK = DsvH(1 + k);
                    cmd->ClearRenderTargetView(rtvK, zeroClr, 0, nullptr);
                    cmd->OMSetRenderTargets(1, &rtvK, FALSE, &dsvK);
                    cmd->OMSetStencilRef(1);
                    cmd->SetPipelineState(psoP2Rgss.Get());
                    cmd->SetGraphicsRoot32BitConstants(0, 12, ewaP2, 0);
                    cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                    cmd->SetGraphicsRootDescriptorTable(3, sampAniso8Gpu);
                    float jitK[4] = { 2.0f * rgss[k][0] / (float)W, -2.0f * rgss[k][1] / (float)H, 0.25f, 0.0f };
                    for (const auto& sg : drawSegs) {
                        cmd->SetGraphicsRoot32BitConstants(1, 4, jitK, 0);
                        cmd->DrawIndexedInstanced(sg.count, 1, sg.start, 0, 0);
                    }
                }
                D3D12_RESOURCE_BARRIER arrSrv = Transition(rtTapArray.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd->ResourceBarrier(1, &arrSrv);
                D3D12_CPU_DESCRIPTOR_HANDLE resRtv = RtvH(11);
                D3D12_CPU_DESCRIPTOR_HANDLE dsv0 = DsvH(1);
                cmd->ClearRenderTargetView(resRtv, zeroClr, 0, nullptr);
                cmd->OMSetRenderTargets(1, &resRtv, FALSE, &dsv0);
                cmd->OMSetStencilRef(1);
                cmd->SetPipelineState(psoResArr.Get());
                cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(6));
                cmd->DrawInstanced(3, 1, 0, 0);
                D3D12_RESOURCE_BARRIER restoreArr[2] = {
                    Transition(rtTapArray.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(dsArray.Get(), D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE),
                };
                cmd->ResourceBarrier(2, restoreArr);
            } else {
                // 1-Pass 4-Instance SV_RenderTargetArrayIndex: 1x Classify (4 instances) + 259 x DrawIndexedInstanced(..., 4) + Resolve
                D3D12_CPU_DESCRIPTOR_HANDLE dsvAll = DsvH(5);
                cmd->ClearDepthStencilView(dsvAll, D3D12_CLEAR_FLAG_STENCIL, 1.0f, 0, 0, nullptr);
                cmd->OMSetRenderTargets(0, nullptr, FALSE, &dsvAll);
                cmd->OMSetStencilRef(1);
                cmd->SetPipelineState(psoClsInst.Get());
                cmd->SetGraphicsRoot32BitConstants(0, 4, clsParams, 0);
                cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(1));
                cmd->DrawInstanced(3, 4, 0, 0);

                D3D12_RESOURCE_BARRIER dsReadArr = Transition(dsArray.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_DEPTH_READ);
                cmd->ResourceBarrier(1, &dsReadArr);
                D3D12_CPU_DESCRIPTOR_HANDLE rtvAll = RtvH(10);
                cmd->ClearRenderTargetView(rtvAll, zeroClr, 0, nullptr);
                cmd->OMSetRenderTargets(1, &rtvAll, FALSE, &dsvAll);
                cmd->OMSetStencilRef(1);
                cmd->SetPipelineState(psoP2Inst.Get());
                cmd->SetGraphicsRoot32BitConstants(0, 12, ewaP2, 0);
                cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(0));
                cmd->SetGraphicsRootDescriptorTable(3, sampAniso8Gpu);
                for (const auto& sg : drawSegs) {
                    cmd->SetGraphicsRoot32BitConstants(1, 4, invVpConst, 0);
                    cmd->DrawIndexedInstanced(sg.count, 4, sg.start, 0, 0);
                }
                D3D12_RESOURCE_BARRIER arrSrv = Transition(rtTapArray.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
                cmd->ResourceBarrier(1, &arrSrv);
                D3D12_CPU_DESCRIPTOR_HANDLE resRtv = RtvH(12);
                D3D12_CPU_DESCRIPTOR_HANDLE dsv0 = DsvH(1);
                cmd->ClearRenderTargetView(resRtv, zeroClr, 0, nullptr);
                cmd->OMSetRenderTargets(1, &resRtv, FALSE, &dsv0);
                cmd->OMSetStencilRef(1);
                cmd->SetPipelineState(psoResArr.Get());
                cmd->SetGraphicsRootDescriptorTable(2, SrvGpu(6));
                cmd->DrawInstanced(3, 1, 0, 0);
                D3D12_RESOURCE_BARRIER restoreArr[2] = {
                    Transition(rtTapArray.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET),
                    Transition(dsArray.Get(), D3D12_RESOURCE_STATE_DEPTH_READ, D3D12_RESOURCE_STATE_DEPTH_WRITE),
                };
                cmd->ResourceBarrier(2, restoreArr);
            }

            if (isLast) {
                ID3D12Resource* srcRes = (mode == 0) ? rtRes4Pass.Get() : rtResInst.Get();
                ID3D12Resource* dstRb  = (mode == 0) ? rb4Pass.Get() : rbInst.Get();
                D3D12_RESOURCE_BARRIER cb = Transition(srcRes, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
                cmd->ResourceBarrier(1, &cb);
                D3D12_TEXTURE_COPY_LOCATION d = { dstRb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT, {} };
                d.PlacedFootprint.Footprint = { DXGI_FORMAT_R16G16B16A16_FLOAT, W, H, 1, (UINT)texRowPitch };
                D3D12_TEXTURE_COPY_LOCATION s = { srcRes, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX, {0} };
                cmd->CopyTextureRegion(&d, 0, 0, 0, &s, nullptr);
            }
            CheckHr(cmd->Close(), "cmd->Close bench");
            auto t1 = std::chrono::steady_clock::now();
            if (iter >= kWarm && !isLast) {
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                if (mode == 0) rec4PassMs.push_back(ms); else recInstMs.push_back(ms);
            }
            ID3D12CommandList* l[] = { cmd.Get() };
            queue->ExecuteCommandLists(1, l);
            WaitGpu();
        }
    }

    uint8_t *p4p = nullptr, *pIns = nullptr;
    CheckHr(rb4Pass->Map(0, nullptr, (void**)&p4p), "Map rb4Pass");
    CheckHr(rbInst->Map(0, nullptr, (void**)&pIns), "Map rbInst");
    double maxAbsDiff = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        const uint16_t* r4 = (const uint16_t*)(p4p + y * texRowPitch);
        const uint16_t* ri = (const uint16_t*)(pIns + y * texRowPitch);
        for (uint32_t x = 0; x < W * 4; ++x) {
            maxAbsDiff = std::max(maxAbsDiff, std::abs((double)HalfToFloat(r4[x]) - (double)HalfToFloat(ri[x])));
        }
    }
    double med4p = MedianMs(rec4PassMs);
    double medIn = MedianMs(recInstMs);
    std::printf("[D3D12 Instanced 259-Draw CPU Bench] 4-Pass Replay=%.3f ms | 1-Pass 4-Instance (SV_RenderTargetArrayIndex)=%.3f ms (%.2fx speedup) | MaxPixelDiff=%.6g\n",
                med4p, medIn, med4p / std::max(medIn, 1e-6), maxAbsDiff);
    cesaa_ext::RunExtendedSuite(
        dev.Get(), queue.Get(), cmd.Get(), alloc.Get(),
        fence.Get(), fenceEvent, fenceVal, gpuFreq,
        shaderDir, compiler.Get(), utils.Get(), incHandler.Get());
    return 0;
}
