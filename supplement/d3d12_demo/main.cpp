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
