# Residual filtering across APIs

## Question and methods

Can the major-axis residual correction retain its gain with less arithmetic
or fewer changes to the sparse mask? The [study shader](residual.hlsl)
only affects Pass 1. All live methods recompute classification. No reference
or scene label is supplied to the filter.

For effective LOD l+f with integer l, set h=2^l and let t and u be the
two componentwise interpolation phases at levels l and l+1. Write
P(t)=t(1−t) and a=(e_x²,e_y²) for the unit major direction e. In the
linear interior Mitchell model the adjacent moments are
(h²−1)/27+h²P(t) and (4h²−1)/27+4h²P(u). Taking their convex combination
and using a_x+a_y=1 gives the compact projection

    M = h² [(1+3f)/27 + a · ((1−f)P(t)+4fP(u))] − 1/27.

The exact variant evaluates the two levels separately. The compact variant
uses this identity. Across 64 input/API pairs it changes four mask bits
relative to exact, with peak output channel difference 0.03100586.
Finite precision matters near thresholds. The mean variant substitutes
E[P(t)]=integral from 0 to 1 of t(1−t) dt=1/6 for both phases. This
assumes uniform marginal phases and requires no independence. The gated
variant keeps the baseline width if compact would cross either the one
to three tap or three to five tap threshold. It retains the baseline
tap count per fragment, not the final stencil.

## Observations

All quality changes compare live output against live baseline. Each
group mean weights frames equally. Time is the mean of per-input ratios
of median GPU timestamps. The B repeat is a separate run.

| Sequence | API | Method | White dB | Black dB | White residual step ×1000 | Time change |
|---|---|---|---:|---:|---:|---:|
| B | D3D12 | baseline | 0 | 0 | 4.64987 | 0 |
| B | D3D12 | exact | +0.73500 | +0.42076 | 4.27348 | +4.88% |
| B | D3D12 | compact | +0.73501 | +0.42075 | 4.27348 | +3.80% |
| B | D3D12 | mean | +0.51312 | +0.31592 | 4.38570 | +2.98% |
| B | Vulkan | baseline | 0 | 0 | 3.40780 | 0 |
| B | Vulkan | exact | +0.83701 | +0.33275 | 3.09304 | +2.30% |
| B | Vulkan | compact | +0.83702 | +0.33275 | 3.09304 | +2.19% |
| B | Vulkan | mean | +0.57205 | +0.23341 | 3.19067 | +0.79% |
| H3 | D3D12 | exact | +0.11457 | +0.21444 | 1.99049 | +7.24% |
| H3 | Vulkan | exact | +0.10276 | +0.21789 | 1.98621 | +5.18% |
| Mark | D3D12 | exact | +0.00465 | +0.00050 | 2.32101 | −0.13% |
| Mark | Vulkan | exact | +0.00279 | +0.00017 | 2.53221 | +0.77% |

The B repeat reproduced all 80 images and masks bit for bit. Exact B
time increases were 4.92% and 2.18% in the repeat. Compact recorded
3.98% and 2.07%. With the original sparse interior held fixed and only
the exterior Pass 1 replaced, exact still gains 0.73588 and 0.83610 dB
white, 0.40999 and 0.33448 dB black. The measured B gain therefore
largely survives without changing classification. Gated B white gains
were 0.71688 and 0.81130 dB. Extra filter taps are not necessary for
most of this effect.

In D3D12 S1 the 48 lost pixels add 0.30566% of baseline black SSE.
The 494 additions recover 0.06159% and the common exterior recovers
0.08321%. The common interior has zero change. The net loss is
0.00698 dB. Gating worsens it to 0.00768 dB. Mean gains 0.00672 dB
there and loses 0.00027 dB on Vulkan S1 black. Mean has the best
worst-case gain across 320 input/API/background comparisons (−0.000384
dB on Vulkan S3). It also cuts S2 white gains from 0.28379/0.28813
to 0.05820/0.05840. S6 is effectively unchanged. Retain compact for
quality experiments and mean as the lower-cost control.

These are exploratory results from an RTX 5060 with other GPU activity.
Timing includes shared shader branches and changing stencil workloads.
No isolated speedup is claimed. H3, Mark and B comprise eight related
poses each. All families were examined previously. The residual step
measures changes in screen-space error, including motion. Both APIs use
the same archived 1024-spp reference after bytewise mesh, mip and 64-spp
checks. D3D12 exports its single-sample diagnostic stencil and Vulkan
exports the MSAA sentinel mask. Outside each mask live colors were
checked against the corresponding Pass 1. The first run contains 12,800
timing samples and the B repeat adds 3,200. Each method has 12 warmup
and 40 measured cycles, with rotating order.

## Reproduction

From the supplement directory use Windows, the selector study prerequisites,
and fresh output paths. Set $vc, $include and $dxc to vcvars64.bat, Vulkan
headers include directory and standalone x64 DXC respectively. The three
archive roots contain the original selector, Mark and braid captures.
Mark requires local licensed pose data. Omit the Mark command and its
capture/archive pair when unavailable.

```powershell
$run = 'experiments/moment_phase/run_transfer.py'
python -B $run sh $vc $include $dxc
python -B $run mark $vc $include $dxc $markPoses
python -B $run b1 $vc $include $dxc braids
python -B $run b2 $vc $include $dxc braids
python -B scripts/phase_transfer.py sh/capture $selectorRoot mark/capture $markRoot b1/capture $braidRoot out
python -B scripts/phase_transfer.py b2/capture $braidRoot repeat
python -B scripts/phase_braid_fixed.py b1/capture b2/capture $braidRoot out
```

[Quality](../../results/phase_transfer_quality.csv) ·
[Timing samples](../../results/phase_transfer_samples.csv) ·
[S1 attribution](../../results/phase_transfer_s1.csv) ·
[Fixed mask](../../results/phase_braid_fixed.csv) ·
[Repeat quality](../../results/phase_braid_repeat.csv) ·
[Repeat samples](../../results/phase_braid_repeat_samples.csv)
## Raw LOD ablation and stencil interventions

The fast capture names are historical slots. In fast order, exact uses
PhaseResidual mode 2 (compact algebra), compact adds a zero-LOD shortcut,
mean averages the positive-LOD phase, and gated truncates small weights.
The first two disagree on eight mask pixels per API across 32 inputs.
For unit axis e the compact mip constant follows by factoring
(e.x² + e.y²) [(1-f)(h²-1)+f(4h²-1)]/27 = [h²(1+3f)-1]/27.
This identity in real arithmetic does not establish bitwise agreement.

The split run reuses those four capture slots in order for full, zero,
higher and weight. The latter three apply the correction at raw LOD equal
to zero, strictly positive, and nowhere respectively. All four use the
same simplified Gaussian weight arithmetic. At zero LOD, h=1 and f=0,
so the mip constant vanishes and only the projected bilinear phase remains.
Positive LOD includes fractional values below one.

| Live white gain in dB, D3D12 / Vulkan | Full | Zero only | Positive only |
|---|---|---|---|
| S2 | .28385 / .28828 | .28388 / .28825 | .00000 / .00000 |
| H3 mean | .11458 / .10276 | .10682 / .09922 | .00774 / .00354 |
| B mean | .73517 / .83692 | -.00002 / -.00005 | .73503 / .83701 |

S1 black loses .00698 / .00161 dB with positive LOD alone or full.
Zero alone and the weight control stay within .00001 dB there. S6
changes by less than .000001 dB. Retain zero as a low-cost candidate
and full as the B quality candidate. Median across inputs of per-input
median time ratios is 1.0031 / 1.0027 for zero and 1.0275 / 1.0172
for full. This is one rotating-order run on one RTX 5060, with correlated
poses and no held-out families.

Fixed copies baseline color inside the old mask and variant Pass 1 elsewhere.
Union restores baseline only on old-minus-new pixels. Its SSE change relative
to live is exactly the sum of baseline minus live squared errors there.
On S1 black this yields +.00629 / -.00159 dB relative to baseline.
These are offline composites. Full has 107 D3D12 shared-mask pixels with
different RGBA across 32 inputs and zero on Vulkan. D3D12 diagnostic
masks therefore cannot certify identical resolved colors. No union runtime
was measured.

Repeat the three capture commands above (sh, mark, b1) in fresh directories
once per setting of $env:CESAA_SPECIALIZED ('fast', 'split'). Score each
set separately with assertions enabled, then remove the environment variable.

~~~powershell
python -B scripts/phase_union.py sh/capture $selectorRoot mark/capture $markRoot b1/capture $braidRoot out
Remove-Item Env:CESAA_SPECIALIZED
~~~

[Fast data](../../results/phase_fast_union.csv) · [Split data](../../results/phase_split_union.csv)
## Fine raw-LOD sweep

A four-way sweep separated the full correction into raw LOD bands. The
bands were exactly zero, (0,0.5], (0.5,1], and >1. The zero band is
implemented separately in the prior split experiment. The fine sweep
therefore uses the latter three bands plus the full correction.

On B, the (0,0.5] band carries almost all of the positive-LOD benefit.

| B white gain, D3D12 / Vulkan | Full | (0,0.5] | (0.5,1] | >1 |
|---|---:|---:|---:|---:|
| mean | .7352 / .8370 | .7265 / .8310 | .0072 / .0052 | -.00002 / -.00005 |

The same (0,0.5] band also carries the S1 black regression. The (0.5,1]
and >1 bands are neutral on S1.

| S1 black gain, D3D12 / Vulkan | Full | (0,0.5] | (0.5,1] | >1 |
|---|---:|---:|---:|---:|
| gain | -.00698 / -.00161 | -.00698 / -.00161 | 0 / 0 | 0 / 0 |

The timing ratio for the (0,0.5] band is about 1.036 / 1.016 on B.
This is a single RTX 5060 capture and is not a final performance claim.

This rules out a high-mip explanation. The useful signal is concentrated
in the first fractional LOD interval, while S1 and B remain separable by
scene content or projected edge structure. The next evidence-producing
experiment is to export a raw-LOD histogram and per-pixel projected
variance/error attribution for this interval. A scene-independent LOD
threshold alone cannot be promoted because it keeps the S1 regression.
## Coverage coupling result

The earlier fixed-mask audit gives a stronger explanation for S1. For the
residual-only correction, the corrected Pass 1 reduces error inside the
old sparse mask on S1, but the sparse pass replaces that region with its
old color. The live result is therefore controlled by the interaction
between the new classifier mask and the old sparse colors.

An offline policy that keeps baseline colors inside the old mask and uses
the corrected Pass 1 outside it gives S1 black +0.0049 dB on D3D12, but
-0.0046 dB on Vulkan. It preserves the B white gain (+0.7358 / +0.8361
dB) and most of the H3 gain (+0.0959 / +0.0818 dB). Since its sign is
API-dependent, this coverage policy cannot be promoted as a universal
algorithm.

The evidence now separates three effects:
1. the moment correction improves the continuous Pass 1 estimate;
2. the first fractional LOD interval contains nearly all B benefit and
   all S1 regression;
3. sparse coverage and API-specific mask/color behavior determine whether
   that continuous improvement survives in the final image.

No scene-independent LOD threshold or old-mask coverage rule has passed
both APIs. The next justified experiment is diagnostic export of the
first-fractional-LOD pixels, including raw LOD, projected phase moment,
mask membership, and per-background error delta. Until that export exists,
adding a content gate would be speculation.
## Direct evidence from capture-only attribution

I added `scripts/phase_error_attribution.py` and generated
`phase_error_regions.csv` plus `phase_error_top_pixels.csv` from the existing
paired captures. The analysis uses measured RGBA and masks with the archived
1024-spp reference. It does not infer raw LOD from images.

For all B poses, white-background improvement is concentrated on opaque
reference pixels. In B0, D3D12, 2.0855 total SSE units are recovered on white,
with 2.0854 from alpha >= .9 pixels. In B7 the corresponding figures are
1.1214 and 1.1214. Vulkan gives the same pattern, with opaque-pixel shares
above 0.999 for every B pose. Edge pixels carry about 0.987--0.995 of the
white gain.

S1 contains no reference pixels with alpha >= .9. Its visible area is
partially transparent or transparent. This is the first measured separator
between S1 and B. On black, S1's total correction is tiny and API-dependent.
The D3D12 S1 loss is concentrated in partial-alpha pixels and mask changes,
while the B gains are dominated by opaque edge pixels.

An offline alpha gate was evaluated on Vulkan captures. Selecting correction
only where baseline output alpha >= 0.5 leaves S1 black at +0.000509 dB and
retains B white at +0.83692 dB on average, with the worst B pose +0.66670 dB.
At alpha >= .9, S1 is unchanged and B remains +0.83692 dB average, but this
selects no S1 pixels. This is an offline composition result, not a runtime
algorithm result. BuildEwaPlan currently runs before the filtered alpha is
available, so implementing this gate would require an additional alpha
sample or a dataflow change.

The initial D3D12 diagnostic replay was invalid. The shared capture path
reset uStudy to zero for all variant IDs >=11, including diagnostics 20
and 21. The exported files contained color, so the previously reported raw
LOD quantiles are withdrawn. export_diagnostics.py now preserves diagnostic
IDs, but the corrected data still requires replay and independent audit.

The evidence now supports a concrete hypothesis: the useful correction is
associated with opaque, high-contrast edge samples, while S1's harmful cases
are partial-alpha samples. A runtime alpha gate is feasible only after
restructuring the plan/sample dataflow. I have not promoted it as an algorithm
until that extra-sample cost and Vulkan equivalence are measured.
## Runtime alpha probe and positive-LOD gate

Actual D3D12 and Vulkan PSOs now test a level-zero texture-alpha probe
multiplied by draw opacity. This differs from the offline final-output
alpha gate. Clip alpha and destination alpha are not part of the probe.
The candidate applies the full phase correction at raw LOD zero. At positive
raw LOD it applies the correction only if probeAlpha >= .5. The .9 setting
is retained as a second exploratory threshold. Both thresholds were selected
using these same scene families and therefore are not held-out validation.

Run from repository root, using the run_transfer.py arguments and fresh
output paths, with ALPHA_POSITIVE=1. run_alpha.py builds independent
compile-time PSOs. Historical slots exact, compact, mean, gated represent
full, alpha50, alpha90, control. Score with score_alpha_runtime.py using
capture/archive pairs and a CSV output filename. Unset ALPHA_POSITIVE for
the control that gates all LODs. CESAA_GENERATE_ONLY is used internally to
reuse host generation without executing the unmodified study.

| White / black dB gain | D3D12 | Vulkan |
|---|---|---|
| S1 alpha50 | +.005489 / +.000956 | +.002877 / +.000509 |
| H3 alpha50 mean | +.108851 / +.210437 | +.100863 / +.215257 |
| B alpha50 mean | +.730466 / +.387668 | +.835600 / +.332819 |

Across these 24 inputs and both APIs, alpha50's worst white change is
-.00000011 dB (S6 Vulkan) and worst black change is -.00010985 dB
(S3 Vulkan). B worst white is +.598456 and worst black +.275918 dB.
S2 and S6 retain the zero-only behavior. We revisit the previously examined Mark poses below.

The three variants below are retained as failed or incomplete attempts rather than replacement algorithms. They are useful because they separate quality gains from scene-dependent regressions and measure the cost of the complete variants.

| Attempt | Evidence | Decision |
|---|---|---|
| Full phase correction | H3 and B improve, but S1 black regresses and timing increases | Not adopted |
| Uniform-phase approximation | Lower arithmetic cost, but S2 and B gains shrink | Not adopted |
| Positive-LOD alpha50 gate | S1 regression is removed and H3/B gains mostly remain | Experimental only, Mark exposes M7 regression |

The all-LOD alpha gate reduced H3 black gain to about .011 dB. Preserving
the zero-LOD correction recovers .210--.215 dB. Thus this combination is
supported by a direct ablation, including recomputed live classifier masks.
It is not an offline image splice.

H3 screen-space error-step RMSE x1000, mean of seven transitions:

| API/background | Baseline | Full | Positive-LOD alpha50 |
|---|---:|---:|---:|
| D3D12 black | 4.696856 | 4.578746 | 4.580337 |
| D3D12 white | 2.017629 | 1.990465 | 1.991810 |
| Vulkan black | 4.673233 | 4.554297 | 4.555842 |
| Vulkan white | 2.010532 | 1.986190 | 1.986691 |

Mean per-frame median timing ratios versus baseline are 1.0482 / 1.0344
on H3 and 1.0431 / 1.0286 on B for D3D12 / Vulkan. Full correction is
1.0360 / 1.0247 on H3 and 1.0359 / 1.0188 on B in the same captures.
These are exploratory single-device runs with varying GPU load. No equal-time
or isolated extra-fetch cost is established. The nominal control can have
its probe optimized away, so it cannot establish the price of one alpha fetch.

The corrected D3D12 diagnostic replay has also been run. Moment and geometry
exports differ, axes have squared norm within .002 of one, and scene.bin
and ref_64 match the archived inputs bytewise. Among last-visible anisotropic
fragments, S1 raw LOD ranges .1106--.2233 with median .1531. B medians range
.2314--.2900. These supersede all initial invalid diagnostic numbers.
Overlapping transparent layers mean last-fragment diagnostics cannot represent
every contributor to final color. Diagnostics are FP16 and D3D12-only.

Evidence files are phase_alpha_runtime_sh.csv, phase_alpha_runtime_b.csv,
phase_alpha_positive_sh.csv, phase_alpha_positive_b.csv,
phase_alpha_positive_temporal.csv and phase_diagnostic_validated.csv in
supplement/results. The verified candidate remains supplement-only.


## Additional Mark pose evaluation and isolated timing audit

The eight local SDK Mark poses were replayed with the same positive-LOD alpha50 shader. These poses were used in earlier experiments. M7 tests whether a positive mean conceals a loss on an individual pose. D3D12 gains average +0.00454 dB white and +0.00042 dB black, while M7 changes by −0.00113 dB white and −0.00259 dB black. Vulkan gains average +0.00276 dB white and +0.00016 dB black, with M7 at −0.00099 dB white and −0.00208 dB black. Alpha50 therefore does not pass as a scene-independent quality gate.

The Mark score is in phase_alpha_positive_mark.csv. Temporal recomputation for H3, B and Mark is in phase_alpha_positive_sequence_temporal.csv.

An independent-process timestamp audit used two ABBA/BAAB blocks, 50 warmup cycles and 200 measured cycles per process. It covers 16 S/H inputs, eight B inputs and eight Mark inputs on both APIs. The measured alpha50 timing ratios are 1.0501 / 1.0485 for S/H, 1.0434 / 1.0239 for B, and 1.0429 / 1.0646 for Mark on D3D12 / Vulkan. This is one RTX 5060 system and does not establish a cross-device performance bound.

Inputs and masks were audited bitwise. D3D12 S5 has a small FP16 tail difference up to 0.00048828125 in a few color channels. It is recorded in phase_alpha_isolated_audit.csv and excluded from any bitwise identity claim. The CPU validation suite test_alpha_validation.py passes five tests. The numerical moment audit passes 12 configurations with maximum absolute error 2.38e-7. The trilinear covariance audit reports maximum projected error 1.72e-4.
