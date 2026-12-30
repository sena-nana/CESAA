# CESAA Supplemental Materials

This archive provides the standalone reference shaders, synthetic 2D rig scene generators, pure-CPU/NumPy reference pipeline, and native Windows Direct3D 12 (SM 6.6) verification host for **CESAA (Calibrated-EWA and Sparse Anti-Aliasing)** (`jcgt.org` manuscript; public repository: <https://github.com/sena-nana/CESAA>).

## Directory Layout

- `shaders/`: Complete reference Shader Model 6.6 (HLSL) implementations matching Algorithms 1–2 and Table 2:
  - `ewa_sampling.hlsl`: Smooth-isometric Calibrated-EWA sampler (`SampleEwaWithPlan`) with `ClampToIsland` UV-island guard and division-free eigenvector branch (`a >= c`).
  - `conflict_mrt.hlsl`: Pass 1 4-channel Conflict MRT encoder (`ComputeConflictMrtOutput`) with perceptual HDR luma and smooth opaque occlusion reset (`A=1`).
  - `stencil_classify.hlsl`: Pass 2A full-screen conservative 5-tap stencil classifier (`PsStencilClassify`).
  - `sparse_resolve.hlsl`: Pass 2B vertex-instanced (`SV_RenderTargetArrayIndex`) jittered replay (`VsSparseRgssInstanced`), single-pass 4x MSAA Pass 2 (`VsSparseMsaa` / `PsSparseMsaaSeedClear`), Pass 2C resolve (`PsSparseResolveFull` / `PsSparseResolveCropped`), and fused MSAA working-to-output resolve (`PsSparseMsaaFusedResolve` using `s0.a < -0.5` sentinel check).
  - `triangular_mask.hlsl`: Pass 2 native 1x clip-mask evaluator (`EvaluateClipMaskCoverage` / `PsTriangularMaskDemo`) supporting both single-tap bilinear and optional 4-tap triangular kernel.
- `d3d12_demo/`: Zero-dependency C++17 / Direct3D 12 verification host (`main.cpp`, `scenes_s2_s5.h`, `build.bat`):
  - Compiles all five `.hlsl` shaders via DXC SM 6.6 (`dxcompiler.dll`).
  - Queries `ID3D12Device::GetResourceAllocationInfo` across `720p`–`4K` (reporting physical `DXGI_FORMAT_D24_UNORM_S8_UINT` vs Vulkan `S8_UINT` footprints).
  - Executes Pass 1 EWA+MRT -> Pass 2A Stencil Classify -> Pass 2B/2C for **both** the Primary single-pass `4x MSAA` + `FusedResolve` pipeline (`VsSparseMsaa` / `PsSparseMsaaSeedClear` / `PsSparseMsaaFusedResolve`) and the alternative `4-tap RGSS` array path across **all six procedural scenes `S1`–`S6`** (`1280x720`, midpoint Level-0 bilinear 64-spp reference—a finite quadrature, not an unbiased ground truth—with P0 compute preheat and clip-mask/blend-mode support).
  - Benchmarks **`SV_RenderTargetArrayIndex` Instancing** (`4-Pass Replay` vs. `1-Pass 4-Instance` vs. `Msaa4xSinglePass`) at `1920x1080` by partitioning `S1`'s 512 triangles into 259 or 1,554 synthetic draws (command-volume microbenchmark only, not full production rigs), reporting CPU recording times, GPU timestamp execution times (MSAA includes fused resolve; array timings end before resolve), and `MaxPixelDiff = 0` between 4-pass replay and 1-pass array instancing (excluding hardware MSAA).
  - Supports opt-in **`CESAA_PERF_STUDY=1`** (`CESAA_PERF_OUT=<path>` optional) to run the public `S5` and `S6` `1080p`–`4K` scaling benchmark (`1x EWA-Only`, `CESAA`, full/cropped `4x MSAA PS-16x`, full `4x MSAA PS-EWA`, `2x2 SSAA`), recording resident GPU median/IQR, CPU recording time, 2-in-flight pipelined end-to-end wall-clock frame time, and physical `DXGI_FORMAT_D24_UNORM_S8_UINT` allocation sizes (`results/d3d12_s5_s6_perf.csv`).
- `demo/`:
  - `cesaa_reference_demo.py`: Self-contained pure-CPU Python/NumPy/Pillow pipeline executing Mitchell-Netravali linear premultiplied mipmaps (`SrgbToLinear(q_rgb/255) <= q_alpha/255`), Calibrated-EWA, Conflict MRT, and sparse RGSS cleanly across **all six fixtures `S1`–`S6`**.
- `scripts/`:
  - `generate_s1_s4_scenes.py`: Procedural generators for `S1`–`S6` & `S3-Stripe` atlases/meshes.
  - `evaluate_metrics.py`: Objective metric evaluator (`PSNR-W/B/C`, `Alpha RMSE`, `Edge-RMSE`, temporal `Shimmer RMSE`).
- `video/`:
  - `m1_temporal_shimmer_30f.mp4`: Animated 30-frame 2×2 comparison strip (`1280×788`, H.264 MP4, `avc1`, `yuv420p`, `libx264 -crf 14`) on production rig `M1` (`0.90×→1.15×` zoom, `±4°`, sway) generated from the controlled `v14` linear-resolved sweep with fresh per-frame clip-mask atlas slots, comparing `4x MSAA PS-16x` (`44.92` dB, `7.59e-3`), `4x MSAA PS-EWA` (`48.67` dB, `4.81e-3`), `CESAA (Ours)` (`44.92` dB, `7.61e-3`), and `2x2 SSAA 4-spp` (`48.18` dB, `5.27e-3`).

## Reproduction Scope Matrix

| Paper Table / Figure | Reproduced By | Notes |
| --- | --- | --- |
| Algorithms 1–2 & Table 2 | `shaders/*.hlsl` + `demo/cesaa_reference_demo.py` | Direct HLSL SM 6.6 and pure-CPU NumPy reference (`S1`–`S6`). |
| Scenes `S1`–`S6` quality + Eq. (14) + Allocation sizes + Section 4.5 study (Tables 7–8) | `d3d12_demo/` (`build.bat`) + `scripts/generate_s1_s4_scenes.py` + `results/convergence.csv`, `results/selection.csv`, `results/seams.csv` | Runs all 6 procedural scenes on D3D12 (both `Msaa4xSinglePass` + `FusedResolve` and `4-Tap RGSS`) against finite midpoint Level-0 bilinear references (64–4096 spp). With matched sample-position mask lookups, full per-sample shading beats CESAA on all six fixtures in D3D12—including `S6` by `0.86` dB at 1024 spp (`0.84` dB at 64 spp), matching the controlled Vulkan `S6` ordering (`-1.05` dB; reversing only the pre-`v14` hardware-resolved baseline); shifting only the D3D12 full-EWA mask coordinate to pixel center drops `S6` to `43.93` dB (`center_mask`). |
| Appendix B D3D12 synthetic submission microbenchmark (`259` & `1554` draws) | `d3d12_demo/` (`scenes_s2_s5.h`) + `results/submission.csv` | Partitions `S1`'s 512 triangles into 259 or 1,554 draws with a synthetic diagonal conflict pattern (`1/19` px) at `1080p`. Compares submission patterns only (`Msaa4xSinglePass` includes fused resolve; array timings end before resolve; `MaxPixelDiff = 0` checks replay vs. instancing only, excluding hardware MSAA). |
| Public D3D12 `S5` & `S6` `1080p`–`4K` GPU, wall-clock & `D24S8` VRAM study (Fig. 8 & Table 13) | `d3d12_demo/` (`CESAA_PERF_STUDY=1`) + `results/d3d12_s5_s6_perf.csv` | 36-row sweep (`40` warmup, `120` timed) on RTX 5060 measuring GPU median/IQR, CPU recording, 2-in-flight pipelined wall-clock ms/frame, and `GetResourceAllocationInfo` physical `D24S8` VRAM. |
| Figs. 5–7, Tables 3–6, Table 9 (Appendix B), & Tables 10–12 (Appendix C) on `M1` / `wgpu` HAL | Internal Rust `wgpu` harness (proprietary `M1` Live2D asset) | Main paper Vulkan HAL timings and `M1` production rig numbers derive from the RTX 5060 `wgpu` harness (`M1` textures excluded for third-party licensing). In the controlled `v14` Vulkan study (linear per-sample MSAA resolve + fresh per-frame clip-mask atlas slots), Vulkan agrees with D3D12 across all scenes: full per-sample `EWA dLOD=-1` wins every static frame (`S6` `45.00` vs. `43.95` dB; `M1` `48.62` vs. `45.38` dB, FLIP-W `2.51` vs. `3.77 ×10⁻³`), while `CESAA` matches full per-sample `16x`-Aniso `4x MSAA` across static (`45.38` vs. `45.38` dB), `2.75×` close-up (`50.66` vs. `50.71` dB), and 30-frame motion (`44.92` vs. `44.92` dB, shimmer `7.606` vs. `7.594 ×10⁻³`) at `4.91%` sparse coverage (`1.36×–1.51×` faster at 4K, `2.09×` less Aux VRAM than full-frame MSAA). A 2×2 gamma-resolve ablation confirms custom linear resolve eliminates `1.38` (`S6`) / `4.72` (`M1`) dB of Jensen darkening at `-0.057` to `+0.010` ms net GPU delta (`720p`–`4K`). `M1` `256`-spp reference checks shift scores `+0.05` to `+0.14` dB with identical rankings. |

## Quick Verification

### 1A. Pure-CPU Reference Pipeline (Zero GPU Required)
```bash
python demo/cesaa_reference_demo.py --scenes all --width 320 --out-dir ./out_cpu
```

### 1B. Native Direct3D 12 GPU Verification Host (Windows 10/11 + Windows SDK)
```bat
d3d12_demo\build.bat
```

To run the optional `S5`/`S6` `1080p`–`4K` GPU, 2-in-flight wall-clock, and physical `D24S8` VRAM sweep (matching `results/d3d12_s5_s6_perf.csv`):
```powershell
$env:CESAA_PERF_STUDY = "1"
$env:CESAA_PERF_OUT = ".\out_perf\d3d12_s5_s6_perf.csv"
.\d3d12_demo\build.bat
Remove-Item Env:CESAA_PERF_STUDY, Env:CESAA_PERF_OUT
```

### 2. Generate Synthetic Scenes & Evaluate Metrics
```bash
python scripts/generate_s1_s4_scenes.py --out-dir ./out_scenes
python scripts/evaluate_metrics.py --help
```

## Independent reference and selection study

From this directory in PowerShell, use Windows with a D3D12 SM 6.6 device,
Visual Studio 2022 C++ tools, Windows SDK with DXC on PATH, and Python with
NumPy and Pillow. Use a fresh directory for each 133-file capture (0.94 GB).
Leave CESAA_COMPARE and CESAA_TILE unset for the original study.

```powershell
$env:CESAA_CAPTURE = Join-Path $env:TEMP ("cesaa-" + [guid]::NewGuid())
.\d3d12_demo\build.bat
if ($LASTEXITCODE -ne 0) { throw "D3D12 study failed" }
python -B scripts/quality_study.py $env:CESAA_CAPTURE ./out_study
python -B scripts/selection_study.py $env:CESAA_CAPTURE ./out_study
python -B scripts/check_selection.py ./out_study
python -B scripts/moment_study.py ./out_study
Remove-Item Env:CESAA_CAPTURE
```

- convergence.csv reports white-composite PSNR in dB. aniso8 and aniso16 use bias -1, aniso0 uses 8x at bias 0, ewa0 and ewa1 use 0 and -1. All five shade all samples. center_mask changes only the EWA -1 clip coordinates to pixel centers and is excluded from best. delta equals CESAA minus best. Each randomized grid uses the upper 24 bits of successive unsigned 32-bit LCG states (multiplier 1664525, increment 1013904223), x then y in row-major stratum order. Seeds are recorded in row names.
- selection.csv uses exactly K replacements, including for the oracle. random is PSNR of the expected MSE. The oracle and fixed columns use a full-frame aniso8 image and Pass 1. actual uses the executed sparse path. FG uses reference alpha above 0.01.
- selection_loso.csv contains 465 scene/reference/seed/method records. See the [research notes](../RESEARCH.md) for scoring, cost and omission definitions. The two fields ending in _1024 always use the regular 1024-spp reference, including on jitter and 4096-spp rows. Alpha RMSE is scaled by 1000.
- selection_summary.csv averages the three tie seeds on ref_1024. jitter_min and jitter_max span all 12 paired PSNR changes across seeds and randomized grids per scene and method. Run `python -B scripts/check_selection.py results` here to verify the published tables without a GPU.
- seams.csv uses four-connected cross-stencil pairs and reports absolute residual gradients averaged over channels in thousandths. For exterior filter changes, measured CESAA pixels are kept inside the stencil. For full-rate shading alternatives, measured Pass 1 pixels are kept outside. linear.csv reports unclipped RGB RMSE in thousandths and leaves empty HDR subsets blank.
- moments.csv uses unclipped polynomial probes with signed linear filtering. It does not emulate GPU quantization. The script also checks the switch bounds and premultiplied quantization.
- submission.csv transcribes three independent invocations of the extended synthetic S1 microbenchmark (12 warmups, upper median of 40 timed iterations). Run the executable twice more after clearing CESAA_CAPTURE to repeat the protocol. Array timing excludes resolve. The hardware path includes it.
- archived_vulkan.csv summarizes retained earlier pre-`v14` archived Vulkan frames (prior to the controlled `v14` linear-resolve rerun). The optional --archive argument accepts an internal frame root with M1 and S6 directories. The licensed assets and internal Vulkan harness are excluded. Public runs do not need that argument.

## Tile replay study

Use the same Windows prerequisites and working directory as above. The
optional study runs the original six captures and seven translated S6 frames.
Use a fresh directory for each invocation. Leave CESAA_COMPARE unset.

```powershell
$env:CESAA_CAPTURE = Join-Path $env:TEMP ("cesaa-tile-" + [guid]::NewGuid())
$env:CESAA_TILE = "1"
try {
    .\d3d12_demo\build.bat
    if ($LASTEXITCODE -ne 0) { throw "Tile capture failed" }
    python -B scripts/tile_study.py $env:CESAA_CAPTURE ./out_tile
    if ($LASTEXITCODE -ne 0) { throw "Tile analysis failed" }
} finally {
    Remove-Item Env:CESAA_TILE, Env:CESAA_CAPTURE
}
```

The [study notes](../RESEARCH.md) specify the score, tuning and timing
windows. In tile_summary.csv, mask_diff counts CPU/GPU disagreements.
Check for zero before comparing quality. Timings are in ms. classify_ms
includes transitions through stencil generation. dispatch_ms covers
transitions and optional compute before stencil generation. Baseline has
only transitions in that interval. Alpha and linear RGB RMSE and boundary
p95 are in thousandths. Predicted gaps, negative cost and missed gain use
fixed-image substitution. PSNR, black, alpha, linear and seam columns use
actual sparse rendering. Empty fields denote unavailable references.
tile_samples.csv contains the original pairs, tile_sweep.csv the offline
bonus sweep and tile_motion.csv the screen-space residual differences.

## Matched-time selector study

See the [D3D12 and Vulkan instructions](d3d12_demo/README_SELECTOR.md) and
[protocol and revisions](ROUND3.md). Run `python -B scripts/check_selector.py results`
from this directory to check the published measurements without a GPU.


## Failed and incomplete phase variants

The moment-phase supplement also records three variants that were tested and
not adopted as replacements (note: `H3`, `B`, `Mark`, and `M7` are supplemental
sequence identifiers defined in `TRANSFER.md`, separate from `S1`–`S6` and `M1`).
Full phase correction improves `H3` and `B` but
regresses `S1` black quality. The uniform-phase approximation reduces arithmetic
while shrinking the `S2` and `B` gains. A positive-LOD alpha50 gate removes the
measured `S1` regression and preserves most `H3`/`B` gains, but the `Mark` sequence
contains a reproducible `M7` regression and the independent timestamp audit
measures additional cost. These variants are included as negative evidence.
They show why the current method remains the default and why the alpha gate is
not promoted as a scene-independent algorithm.

The detailed results are in
[TRANSFER.md](experiments/moment_phase/TRANSFER.md),
[phase_alpha_positive_mark.csv](results/phase_alpha_positive_mark.csv),
and [phase_alpha_isolated_groups.csv](results/phase_alpha_isolated_groups.csv).
