# Reproducing the selector study

Prerequisites are Windows, NVIDIA Vulkan 1.3, Visual Studio 2022 C++ tools,
Windows SDK DXC on PATH, Python 3.14 with NumPy and Pillow, Git, and network
access to pinned compiler and headers. Run from `paper/supplement`:

```powershell
.\d3d12_demo\run_selector_study.ps1 -OutputRoot "$env:TEMP\cesaa-selector-repeat" -Runs 3
```

The acquisition script serializes the vertices, indices, drawable metadata
and atlas mips from the procedural D3D12 scenes, then runs the independent
Vulkan 1.3 offscreen replay. Vulkan-Headers commit
`b379292b2ab6df5771ba9870d53cf8b2c9295daf` and DXC 1.8.2505.1 are pinned.
The DXC archive is checked against its SHA-256 digest. A loader import
library is created from the Vulkan loader's exports. Third-party files and
build products stay under the capture root or `target/selector-tools`.

Each of 16 cases uses 12 warmup cycles and 40 measured cycles. Method
ordering rotates to limit fixed-order bias. Threshold methods use the first
20 measured cycles to tune and the last 20 to evaluate. The eight-pose
transfer experiment selects from training timings on poses 0–3 and applies
that fixed threshold to poses 4–7.

The analysis checks all masks and their tile budgets across three runs. It
verifies exact histogram/ranking equivalence and 38,400 individual time
measurements, preserving quality, timing, missed-gain, Oracle-gap, alpha,
linear RGB, seam, and temporal-proxy outputs. These checks concern the
provided procedural workloads. They do not demonstrate perceptual flicker
or production suitability. See `paper/RESEARCH.md` for current findings.

Reference images, meshes and profiles take several GB per run and are not
committed. Regenerate them with the acquisition command above.

For the independent final asset, use a separate directory.

```powershell
.\d3d12_demo\run_selector_study.ps1 -OutputRoot "$env:TEMP\cesaa-braid" -Braids
```

This runs eight poses once on both APIs and writes braid_samples.csv
and braid_summary.csv. Leave CESAA_INITIAL_SCORE unset. To reproduce
the earlier exploratory threshold separately, set CESAA_INITIAL_SCORE=1
in the environment of both compilers and run the normal study with
-Runs 1. Its archived selector_initial_threshold.csv contains the last
20-cycle median, ratio and white delta for each method.

Raw sample times are milliseconds. Other time columns are microseconds.
All reference images are from D3D12. Quality is measured on the last
cycle, with no per-cycle quality sampling. The frozen tables use only
run one's first 20 cycles for tuning and aggregate its remaining 20 plus
all 40 cycles of each later run. Image metrics are averaged across runs.
The frozen transfer table pools poses 0–3 for tuning. The per-run matched
and transfer tables independently recalibrate on each run. Within 5%
means the absolute deviation of the ratio of test medians from one does
not exceed 0.05. Mask swaps count new hits, not removals. Boundary p95
uses the original mask edges for every policy. See the [protocol](../ROUND3.md).

## Corrected R8 context model

The audit on December 19, 2026 withdrew the initial R8 results because of
an incorrect feature input and reversed PSNR differences. See
[the corrected findings](../../RESEARCH.md#r8-context-aware-gain-prediction).
The frozen corrected model is in ../results/context_tree.json and its
generated function is in ../shaders/context_gain.hlsl. Positive gain means
candidate PSNR minus baseline PSNR.

Run the scalar feature regression tests from the repository root.

```powershell
python -B paper/supplement/scripts/check_context.py
```

To evaluate the frozen model on existing local captures, supply directories
containing the original S/H cases, B poses and Mark poses. The final path
is a fresh output directory.

```powershell
python -B paper/supplement/scripts/gain_model_context.py `
  <S-and-H-captures> <B-captures> <Mark-captures> <offline-output> `
  --model paper/supplement/results/context_tree.json
```

Omitting --model retrains only on S1–S6 and writes a new shader. Keep the
existing model frozen when reproducing the reported results. Acquisition
requires Mark exports previously created by scripts/export_mark.py.

```powershell
$env:CESAA_MARK_POSES = (Resolve-Path target/cesaa-mark-input).Path
$env:CESAA_CONTEXT_STUDY = '1'
Remove-Item Env:CESAA_GAIN_STUDY -ErrorAction SilentlyContinue
Remove-Item Env:CESAA_INITIAL_SCORE -ErrorAction SilentlyContinue
try {
  & paper/supplement/d3d12_demo/run_selector_study.ps1 `
    -OutputRoot target/cesaa-r8-new-capture -Runs 1
  python -B paper/supplement/scripts/check_context.py `
    --gpu target/cesaa-r8-new-capture/run1 `
    --model paper/supplement/results/context_tree.json `
    --out target/cesaa-r8-new-capture/audit
} finally {
  Remove-Item Env:CESAA_CONTEXT_STUDY -ErrorAction SilentlyContinue
  Remove-Item Env:CESAA_MARK_POSES -ErrorAction SilentlyContinue
}
```

Under CESAA_CONTEXT_STUDY, tile and hist are the two fixed-budget context
methods. The a32 through a192 entries all use the same direct gain > 0
diagnostic and have no threshold sweep interpretation. Exclude those
entries from fixed-budget model claims. Other environment modes retain
their earlier meanings.

The audit checks frozen shader content, CPU/GPU masks, every tile budget,
full-ranking/histogram agreement, matching output images and untouched
pixels outside the mask. It records numerical differences from fixed-image
substitution. All quality gates use actual GPU images.

The archived R8 timing run shared its GPU with another training process.
Its timings are exploratory. Independent repeated timing validation still
requires a free GPU. No production integration or multi-GPU validation
was performed. Further tuning on these evaluated poses requires new
independent assets for confirmatory claims.
