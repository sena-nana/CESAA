# CESAA: Calibrated-EWA and Sparse Anti-Aliasing for Layered Deformable 2D Mesh Rendering

**Author:** Nana Sena ([ORCID: 0009-0004-0003-9607](https://orcid.org/0009-0004-0003-9607)) — Independent Researcher  
**Repository:** <https://github.com/sena-nana/CESAA>

This repository hosts the chart-first manuscript (`Figs. 5–8` vector PGFPlots Pareto/FLIP/ablation/scaling/D3D12 charts + compact headline `Table 5`, with complete raw benchmark tables in Appendix C), GPU-rendered figures, HLSL Shader Model 6.6 reference shaders, Windows Direct3D 12 verification host, pure-CPU Python reference implementation, CSV measurement datasets, and supplemental 30-frame H.264 comparison video for **CESAA**.

## Manuscripts

- **Two-column preprint (arXiv `cs.GR`):** [`main.pdf`](main.pdf) ([`main.tex`](main.tex))
- **Official single-column JCGT layout (`jcgt.cls`):** [`jcgt/main_jcgt.pdf`](jcgt/main_jcgt.pdf) ([`jcgt/main_jcgt.tex`](jcgt/main_jcgt.tex))
- **Bibliography:** [`references.bib`](references.bib)
- **Research & selector notes:** [`RESEARCH.md`](RESEARCH.md)

## Repository Layout

- `figures/` — High-resolution comparison figures:
  - `fig_teaser_portrait.png`: `M1` portrait teaser (midpoint Level-0 64-spp ref, `1x` Trilinear, `4x` MSAA Atlas, `4x` MSAA PS `dLOD=-1`, FXAA 3.11, `CESAA`).
  - `fig_visual_main.png`: `S1`, `S2`, `S6`, and `M1` high-readability crops and `5x` residual error heatmaps under controlled linear MSAA resolve.
  - `fig_visual_appendix.png`: `S3`, `S4`, and `S5` crops and `5x` error heatmaps (Appendix A).
  - `fig_sparse_mask.png`: Conflict MRT and 1-bit hardware stencil mask visualization on `S3` and `M1`.
- `jcgt/` — Official 2025-08-06 JCGT LaTeX template package (`jcgt.cls`, `jcgt.bst`, `ORCIDlogo.pdf`, `CC-BY-ND.png`) plus `main_jcgt.tex` and `main_jcgt.pdf`. Line 127 of `jcgt.cls` uses a minimal `\ifx\XeTeXrevision\undefined` guard so both `pdflatex` and `tectonic` compile without altering layout.
- `scripts/` — Paper hygiene/consistency audit (`audit_paper.py`) and standalone arXiv tarball builder (`build_arxiv_bundle.py`).
- `supplement/` — MIT-licensed shaders, Direct3D 12 verification host (`S1`–`S6`), pure-CPU NumPy reference (`S1`–`S6`), analysis scripts, CSV measurement tables, and `video/m1_temporal_shimmer_30f.mp4`. See [`supplement/README.md`](supplement/README.md) for full reproduction commands.

## Key Empirical Summary

Under controlled per-sample linear MSAA resolve across both APIs, Vulkan and D3D12 agree across all seven scenes (`S1`–`S6` + `M1`):

- Full per-sample `4x MSAA (EWA, dLOD=-1)` wins every static frame (including `S6` by `1.05` dB on Vulkan and `0.86` dB on D3D12 at `1024` spp, and `M1` at `48.62` vs. `45.38` dB, LDR-FLIP-W `2.51` vs. `3.77 ×10⁻³`).
- On `M1` (`4.91%` sparse coverage), **CESAA** matches full per-sample `16x`-Aniso `4x MSAA` across static (`45.38` vs. `45.38` dB, Edge `21.53` vs. `21.53`, FLIP-W `3.77` vs. `3.59 ×10⁻³`), `2.75×` close-up (`50.66` vs. `50.71` dB), and 30-frame motion (`meanW 44.92` vs. `44.92` dB, shimmer `7.606` vs. `7.594 ×10⁻³`), while running `1.36×–1.51×` faster at `4K` (`0.968` vs. `1.317` cropped / `1.466` full ms) and using `2.09×` less Aux VRAM than full-frame MSAA.
- A controlled `2×2` gamma-resolve ablation isolates why custom linear per-sample resolve (`FusedResolve`) matters on gamma-blended 2D rigs: hardware sRGB-encoded MSAA resolve loses `1.38` dB on `S6` and `4.72` dB on `M1` via Jensen darkening, eliminated at near-zero net GPU overhead (`-0.057` to `+0.010` ms across `720p`–`4K`).
- `M1` `256`-spp reference checks shift scores by `+0.05` to `+0.14` dB without altering rankings.

## Building & Reproducing

### Compile the Manuscripts
```bash
# Two-column arXiv preprint (pure-ASCII, TeX Live 2025 pdflatex-safe)
tectonic --keep-logs main.tex

# Official single-column JCGT layout
cd jcgt && tectonic --keep-logs main_jcgt.tex
```

### Build Standalone arXiv Upload Bundles
```bash
python -B scripts/build_arxiv_bundle.py
```
Outputs `dist/cesaa_arxiv_paper_only.tar.gz` (primary recommended upload matching the GitHub-linked manuscript) and `dist/cesaa_arxiv_submission.tar.gz` (optional bundle with `anc/` supplement), then extracts and compiles both standalone to verify zero errors and zero undefined references/citations. When submitting to arXiv, select arXiv's default **perpetual, non-exclusive license** (do **not** select CC BY, to keep rendered `M1` figures/video under Copyright Nana Sena).

### Run Pure-CPU / D3D12 / Verification Scripts
```bash
# Pure-CPU Python/NumPy reference pipeline across S1-S6 (no GPU required)
python -B supplement/demo/cesaa_reference_demo.py --scenes all --width 320 --out-dir ./out_cpu

# Verify published CSV studies without a GPU
python -B supplement/scripts/check_selection.py supplement/results
python -B supplement/scripts/check_selector.py supplement/results

# Native Direct3D 12 (SM 6.6) verification host (Windows 10/11 + VS 2022 + Windows SDK)
supplement\d3d12_demo\build.bat

# Optional public D3D12 S5/S6 1080p-4K GPU, 2-in-flight wall-clock, & D24S8 VRAM sweep
$env:CESAA_PERF_STUDY = "1"; supplement\d3d12_demo\build.bat; Remove-Item Env:CESAA_PERF_STUDY
```

## Licensing & Excluded Assets

Code, HLSL shaders, verification hosts, scripts, and CSV results in `scripts/` and `supplement/` are licensed under the **MIT License** (see [`LICENSE`](LICENSE) and [`supplement/LICENSE`](supplement/LICENSE)). Manuscript text, figures, and video are Copyright (c) 2026 Nana Sena.

**No third-party Live2D character models, textures, or PSD source files are included in this repository.** Production rig `M1` assets and the internal Rust/Vulkan harness remain private due to third-party licensing; only rendered evaluation figures, video, and summary metrics are distributed.
