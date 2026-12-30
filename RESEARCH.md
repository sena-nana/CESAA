# Gain-aware pixel selection for CESAA

## Objective and decision

Can Pass 1 predict where spending the existing sparse shading budget reduces
image error most? Keep the current classifier as the control. Test whether
recovering high-gain omissions improves quality across scenes, and measure
what the displaced pixels cost.

Round one supports testing a tile-local curvature score on the GPU. Keep
global ranking as a quality comparison and retain the shipping stencil.
Both rankings improve five scenes but regress on S1. The learned lookup
table fails to transfer reliably. These are exploratory offline results.

## Protocol

Follow the [capture and analysis instructions](supplement/README.md#independent-reference-and-selection-study).
The rerun used Python 3.14.3 and NumPy 2.5.2. For each 1280 × 720 D3D12
capture, take exactly K pixels from full-rate Aniso8 at LOD bias −1 and
the rest from Pass 1. K is the original stencil population, including
background. With the original mask this reconstructs the fixed column of
[selection.csv](supplement/results/selection.csv). Its white PSNR differs
from actual sparse rendering by under 0.001 dB on each scene. New masks
may change shading behavior and have no such measured bound.

For pixel i, let aᵢ and bᵢ be the channel-mean squared errors of the two
images (Pass 1 and Aniso8 respectively) against the reference after linear
white compositing, clipping and sRGB encoding. Write gᵢ = aᵢ − bᵢ. For N
pixels and selected set A, MSE = (Σᵢ aᵢ − Σᵢ∈A gᵢ) / N. Replacing a selected
gain with a larger unselected gain reduces MSE by their difference divided
by N. Repeating this exchange proves that the K largest gains maximize
PSNR for these fixed images, even when exact K forces nonpositive gains.
The Oracle uses the reference and has no tile constraint. Its gap in dB
is Oracle PSNR minus measured PSNR for the same reference and budget.

- **baseline** keeps the original stencil.
- **edge** takes the global top K by the maximum of absolute RGB second
  differences and absolute alpha first differences. Use horizontal and
  vertical neighbors, clamp at image boundaries and take the square root
  of nonnegative premultiplied linear RGB before differencing.
- **local** ranks by the same score within each 16 × 16 tile and preserves
  its original count. This exploratory control was added after seeing
  global results. Neither curvature score requires training.
- **lut** pools five scenes and holds one out, rotating over all six. The
  old bit and three maxima (RGB first differences, RGB second differences,
  alpha first differences) index 8192 bins. Each magnitude x maps to
  min(15, floor(2 log₂(1 + 128x))). Rank by sum of training gains divided
  by bin count plus 32, using only regular 1024-spp training references.
- **bounded** pairs the lowest predicted gains inside the stencil with
  the highest outside. Swap only strictly improving pairs up to floor(K/20).

Tie priorities use NumPy permutations with seeds 0, 1 and 2. Freeze each
mask before evaluating it against regular 1024 spp, four randomized grids
(17, 29, 43, 71) and, for S6, regular 4096 spp. The grids and ties probe
sensitivity on the same frames. They provide no independent scene samples.
Only LUT fitting uses leave-one-scene-out training. All six scenes informed
exploration, so fresh scenes are required for confirmation.

## Results

Mean white PSNR over tie seeds at 1024 spp, in dB. The four middle
strategy columns give changes from baseline. The last column gives the
remaining global Oracle gap for baseline, edge and local in that order.

|Scene|K|Baseline|Δ edge|Δ local|Δ lut|Δ bounded|Oracle gap|
|---|---:|---:|---:|---:|---:|---:|---:|
|S1|48,147|60.218|−0.063|−0.043|−15.793|−6.193|0.561 / 0.624 / 0.605|
|S2|201,077|50.006|+2.549|+2.674|−1.142|−0.335|5.816 / 3.266 / 3.141|
|S3|5,763|63.724|+3.390|+0.372|−0.964|−0.868|4.344 / 0.953 / 3.972|
|S4|27,491|71.405|+3.350|+2.747|+3.960|+1.297|7.969 / 4.619 / 5.222|
|S5|124,849|49.681|+0.343|+0.244|−0.153|+0.162|4.090 / 3.748 / 3.846|
|S6|20,251|44.023|+0.951|+0.761|−1.853|−1.661|2.028 / 1.078 / 1.267|

The sign of each curvature variant's gain holds across all randomized
grids and tie seeds. S6 gains are +0.949 and +0.759 dB at 4096 spp.
Black PSNR at 1024 spp also improves on S2–S6 and declines on S1.
S6 black PSNR rises from 42.236 to 43.101 and 42.945 dB, while raw alpha
RMSE × 1000 increases slightly from 5.90084 to 5.90130 and 5.90174.
Tile budgets preserve much less of the global improvement on S3 than S6.

### What changed on S6?

|1024-spp measure|Baseline|Global edge|Local|
|---|---:|---:|---:|
|Pixels added (same number removed)|0|3,022|2,812.7|
|Selected with g < 0 (%)|22.068|21.964|22.852|
|Sum of absolute selected negative gains|3.738|5.618|4.860|
|Unselected with g > 0|80,572|80,649|80,813.7|
|Unselected share of total positive gain (%)|6.285|0.531|1.845|

Fractional counts are seed averages. Total error equals the sum of
per-pixel minimum errors plus missed positive gain plus selected negative
cost. The two penalties have the same units before division by N. Global
ranking misses more positive pixels and incurs greater negative cost, yet
recovers enough large gains to reduce total error. S5 similarly gains
0.343 dB while its negative fraction rises from 31.02% to 36.24%.
On S1 the baseline misses just 0.0175% of positive gain. The LUT misses
66.21%, and even its 5% exchange cap leaves a 6.193 dB regression.
Limiting swaps alone cannot protect expensive pixels.

See [all paired measurements](supplement/results/selection_loso.csv)
and [scene summaries](supplement/results/selection_summary.csv).

## Round two · D3D12 tile replay

**Decision.** Keep this as an experimental option. Every static frame gains
white and black PSNR at equal K, but every median GPU time increases.
S1 is essentially flat. No equal-time win has been established.

For each complete 16 × 16 tile use the original classifier to compute K.
Rank by round-to-nearest-even(1024 × edge) + 64 × original bit, breaking
ties in raster order. The bonus makes displacing a previously selected
pixel harder. An [offline sweep](supplement/results/tile_sweep.csv) tried
0, 32, 64, 128, 256, 512, 768 and 1024. We chose 64 after inspecting all
six scenes. It is the smallest tested bonus with nonnegative white PSNR
changes on all six. This tuning precludes a held-out generalization claim.
At zero bonus S1 loses 0.035 dB with the new quantization and tie rule.

The compute shader counts original hits, skips ranking for empty or full
tiles and compares each remaining key with all 256 shared keys. A pixel
shader transfers the R8_UINT mask into hardware stencil. The extra mask
has 921,600 bytes of payload before alignment. Each group declares 1,028
bytes of shared data. The primary path uses sparse 4× MSAA and fused resolve.
The exported mask comes from the single-sample stencil replay of the same
texture. It matches the CPU prediction on every pixel of all 13 frames.
All 46,800 tile budgets match. Measured and predicted PSNR differ by less
than 0.001 dB for both methods. All original masks match round one. The S5
baseline image differs at 25 pixels (maximum channel difference 0.000489
rounded up). We use within-run comparisons throughout.

One RTX 5060 run, driver 616.92, 1280 × 720, 12 warmup pairs followed by
40 measured pairs per frame, alternating AB and BA. GPU timestamps span
initial clears through the primary fused resolve, including transitions and
classification. They exclude preheat, CPU work, readback and subsequent
RGSS replay. Times below are microseconds. Δ time is the median of paired
differences. PSNR uses measured images and regular 1024-spp references.

|Scene|Swaps|Baseline dB|Tile dB|Δ dB|Median µs baseline / tile|p95 µs baseline / tile|Δ µs|
|---|---:|---:|---:|---:|---:|---:|---:|
|S1|48|60.218|60.224|+0.005|70.2 / 99.5|72.0 / 100.7|+29.6|
|S2|24,914|50.006|52.081|+2.075|99.0 / 136.8|101.9 / 138.0|+38.4|
|S3|325|63.724|64.128|+0.403|66.0 / 81.1|66.8 / 81.8|+15.1|
|S4|1,642|71.405|73.350|+1.945|87.9 / 108.0|94.5 / 111.2|+20.1|
|S5|14,635|49.681|49.937|+0.255|470.1 / 534.6|673.4 / 562.1|+65.1|
|S6|1,500|44.023|44.603|+0.580|110.3 / 133.2|114.7 / 142.9|+22.9|

All four randomized references preserve the positive sign on each scene.
S6 gains 0.580 dB at 4096 spp. Its tile result still trails the prior
full-rate EWA figure of 44.880 dB. The predicted global Oracle gap falls
from 2.028 to 1.449 dB and missed gain falls from 6.285% to 2.802%, while
negative cost rises from 3.738 to 4.660. Classification including barriers
and stencil writes rises from 16.8 to 41.7 µs on S6. This motivates
testing a cheaper rank selection before changing the replay shader.

S3 cross-stencil residual-gradient p95 rises from 6.245 to 6.935 in
thousandths, measured on each mask's own boundaries. S6 alpha RMSE × 1000
rises from 5.90083 to 5.90107. S5 baseline p95 is noisy. A single run
cannot establish a tail-latency improvement.

**Motion probe.** Translate all S6 geometry by (0.25, 0.125) screen pixels
per step for seven steps. All eight frames gain 0.544–0.645 dB. For each
transition compute the screen-space RMS change of the white sRGB residual
relative to each frame's own 1024-spp reference. The seven-step mean × 1000
falls from 8.075 to 7.914. This short translation includes moving edges.
It cannot isolate perceptual flicker or establish stability on deforming rigs.

[Measurements](supplement/results/tile_summary.csv) ·
[GPU samples](supplement/results/tile_samples.csv) ·
[Motion](supplement/results/tile_motion.csv) ·
[Reproduction](supplement/README.md#tile-replay-study)

## Round three · matched time on two APIs

**Decision.** Keep the original stencil. Histogram ranking saves time on
most original inputs but still exceeds the baseline budget. A direct
threshold can approach the budget. The quality advantage depends on the
background, backend and scene. None of the primary candidates clears
all [screens](supplement/ROUND3.md).

### Methods and controls

Run the [standalone experiment](supplement/d3d12_demo/README_SELECTOR.md)
on an RTX 5060, driver 616.92, at 1280 × 720. Both hosts render the same
serialized geometry and mip levels with hardware stencil, sparse 4× MSAA
and fused resolve. Vulkan uses SPIR-V compiled from the same mesh and
classification HLSL, dynamic rendering and S8. D3D12 uses D24S8. Use the
same D3D12 1024-spp image for both APIs. Differences in sample positions,
hardware filtering, blending and clipping can affect the absolute results.
Compare each method to its own API control. Vulkan is an experimental host
using conservative barriers. These timings do not rank the two APIs.

- **tile** uses the previous exact key. **hist** groups scores by
  min(31, floor(q/8)). Descending bin counts partition the sorted keys.
  For 0 < K < 256, there is a unique nonempty bin whose preceding
  population h satisfies h < K ≤ h + count. Keep all higher bins, then
  the first K − h keys by exact rank in that bin. Unique raster suffixes
  make the result independent of atomic insertion order. Empty and full
  tiles bypass ranking. Worst-case work remains quadratic when all keys
  fall in one bin. Histogram storage adds 35 shared uints (140 bytes) to
  the 1,028-byte tile design. Both use a 921,600-byte mask before alignment.
- **aT** reuses the original classifier's intermediate magnitudes. Direct
  conflict, silhouette and halo accepts get importance one. Other paths
  take the maximum computed alpha step, linear luminance difference and
  perceptual curvature, retaining the available subset on early exits.
  Accept if round(1024 × importance) + 64 × old ≥ T. No extra mask or
  sorting is needed. All tested T ≤ 192 preserve every original hit
  because soft accepts have curvature ≥ 0.14. Gains can therefore reflect
  additional shading. Only tile and hist enforce the original K.
- The [initial threshold](supplement/results/selector_initial_threshold.csv)
  used separate RGB curvature reads and an alpha-dependent cutoff. Its
  cost prompted the shared-read revision. H1 lace, H2 mosaic and eight
  deforming H3 fabric poses were already seen during this revision. H3
  includes moving clips, multiply and additive HDR. H3 pose 0 has 108,103
  reference pixels with a linear channel above one. Only the later B
  sequence was unseen for the revised score.

Each run rotates ten methods over 12 warmup and 40 measured cycles.
Timestamps span clears through fused output, excluding uploads, CPU work,
preheat, readback and the D3D12 RGSS replay. Classification includes
transitions and stencil writes. Dispatch covers transitions and optional
compute. Vulkan also clears the MSAA attachment in the classification
interval. Use median and p95 GPU times. The ratio screen uses ±5% of
baseline median, not a hard per-frame deadline. Quality uses the final
cycle. Three runs yield 38,400 timings and 960 output images. Mask checks
passed on all 345,600 original tile budgets across the three runs and
both APIs. Hist and tile masks agree exactly within each API, including
CPU predictions. Maximum same-mask channel discrepancy was 0.0004883
on D3D12 and zero on Vulkan. S1–S6 D3D12 baseline masks match round one.

### Results on S1–S6 and H1–H3

Histogram outran full ranking on 46/48 D3D12 and 48/48 Vulkan case-runs.
The median of test-half time ratios fell from 1.221 to 1.169 and 1.166
to 1.129 respectively. Neither exact method met the time screen on any
case-run. T = 64 met it on 29/48 and 47/48. On S6 it lost 0.102 and
0.112 dB, beyond the 0.05 dB limit. Exact ranking improved S6 by 0.580
and 0.624 dB, but regressed on H1 by 0.022 and 0.018 dB.

**Timing-only calibration.** Choose T closest to baseline median on the
first 20 cycles of run one, independently per API and input. Freeze it
for 100 observations (20 remaining plus both subsequent runs). All 32
cases passed the time screen. The following white PSNR changes use mean
quality over the three runs. A different T on each input requires prior
profiling and cannot be assumed available on a new frame.

|Input|D3D12 T|Δ dB|Vulkan T|Δ dB|
|---|---:|---:|---:|---:|
|S1|128|+0.014|32|+0.033|
|S2|48|+5.782|192|+0.741|
|S3|80|+2.036|48|+3.799|
|S4|192|+0.344|192|+0.286|
|S5|192|+0.048|192|+0.015|
|S6|192|+0.018|192|+0.018|
|H1|80|+0.056|64|+0.097|
|H2|96|+0.014|128|+0.007|

The ten H inputs average only +0.014 and +0.015 dB with each pose
weighted equally. Recalibrating every run instead yields 96/96 time
matches but includes a D3D12 S6 regression of 0.102 dB. Pooling only
run one's training timings on H3 poses 0–3 selects T = 192 on both APIs.
All eight later pose/API comparisons meet time with average gains of
0.0024 and 0.0008 dB respectively. These tiny gains do not establish
practical superiority.

[Raw samples](supplement/results/selector_samples.csv) ·
[Quality and Oracle](supplement/results/selector_quality.csv) ·
[Stage times](supplement/results/selector_timings.csv) ·
[Frozen choices](supplement/results/selector_frozen.csv) ·
[Transfer](supplement/results/selector_frozen_transfer.csv) ·
[Per-run recalibration](supplement/results/selector_matched.csv) ·
[Residual motion](supplement/results/selector_temporal.csv)

### Final independent sequence

Freeze the revised methods before generating eight poses of a new braided
graphic with thin diagonal hatching, deforming layers, clipping and additive
shading. One further acquisition yields 6,400 timings and 160 images.
Report mean paired PSNR differences and mean ratios of per-pose test
medians. T = 96 was designated secondary before rendering this asset.
No B frame selected a threshold.

|API|Method|White Δ dB|Black Δ dB|Time ratio|Within ±5%|
|---|---|---:|---:|---:|---:|
|D3D12|hist|+1.897|+0.875|1.261|0/8|
|Vulkan|hist|+0.669|−0.100|1.143|0/8|
|D3D12|64|+3.863|+1.445|1.102|0/8|
|Vulkan|64|+1.675|+0.299|1.069|0/8|
|D3D12|96|+0.645|+0.267|1.033|8/8|
|Vulkan|96|+0.150|−0.099|1.021|8/8|
|D3D12|192|+0.022|+0.013|1.007|8/8|
|Vulkan|192|+0.003|+0.001|1.004|8/8|

At T = 96 the maximum relative increase in alpha RMSE is below 0.36%.
Unclipped RGB RMSE and boundary p95 decrease on every pose. The mean
screen-space RMS change of the white residual × 1000 falls from 4.650
to 4.316 and 3.408 to 3.347 respectively. This includes edge motion
and cannot isolate perceptual flicker. Vulkan black PSNR fails the
background screen. T = 192 transfers at matched time but delivers very
small gains. One new synthetic sequence, eight correlated poses and a
single GPU do not justify promotion. Next test background-sensitive
losses and more independent rigs on additional hardware before deployment.

[Independent measurements](supplement/results/braid_summary.csv) ·
[Independent timings](supplement/results/braid_samples.csv)


## R8 context-aware gain prediction

### Audit correction on December 19, 2026

The previous R8 table is withdrawn. Its extractor received the old
ten-feature tensor in place of the RGBA pass-one image. Its PSNR differences
also used the reversed sign. Earlier gain_holdout.csv and
gain_robust_holdout.csv share the sign error and remain invalid until
recomputed. Negating their worst_gain column cannot recover the correct
minimum. These files cannot support comparisons between model families.
The invalid R8 table is preserved as gain_context_holdout.invalid.csv.

The corrected extractor rejects non-RGBA input. The model was retrained
only on S1–S6 D3D12 and frozen in context_tree.json. H and B were already
examined in earlier rounds, and Mark was already examined before this
correction. These evaluations therefore provide exploratory transfer
evidence. No model parameter was selected from their corrected outcomes.

The 27 features comprise the old hit, RGBA, six directional first
differences and alpha differences, three second-difference radii and
alpha curvatures, and four statistics from the 24 neighboring luminances.
The scalar curvature feature takes the maximum across all RGBA channels
and both axes. Both implementations round features to multiples of 1/256
with nearest-even ties and clamp integer values to [-511, 511]. The
depth-four tree predicts the per-pixel minimum gain across five gray
backgrounds. This is a heuristic training target with no guarantee of
nonnegative image-level gain on every background.

### Corrected offline evaluation

Positive values mean higher PSNR than baseline. Mean gain averages the
five backgrounds and then the inputs. Minimum gain is the lowest
input/background difference within the group. Every 16×16 tile retains
its original selected-pixel count. Equal tree scores favor later raster
positions, matching stable ascending sorting followed by the final K.

| API | Set | Mean gain | Minimum gain | White gain | Black gain |
|---|---|---:|---:|---:|---:|
| D3D12 | H | −1.988 | −8.313 | −2.314 | −1.655 |
| D3D12 | B | +0.965 | −0.731 | +1.202 | −0.622 |
| D3D12 | Mark | −0.087 | −0.671 | −0.003 | −0.347 |
| Vulkan | H | −2.012 | −8.275 | −2.338 | −1.684 |
| Vulkan | B | +0.376 | −0.617 | +0.544 | −0.442 |
| Vulkan | Mark | +0.650 | +0.112 | +0.831 | +0.412 |

All 52 input/API rows are in
[gain_context_holdout.csv](supplement/results/gain_context_holdout.csv).

### GPU implementation and validation

The initial direct-threshold captures and the capture using the invalid
model are diagnostic artifacts only. The corrected GPU acquisition is
target/cesaa-r8-corrected-gpu. It contains eight Mark poses on D3D12 and
Vulkan, 6,400 timing samples, 160 method images and 140 within-API temporal
comparisons. Each method has 12 warmups and 40 measured cycles. No tuning
was performed on the measured timings.

CsTile and CsHistogram both use the frozen context score with exact
original per-tile budgets. The prior direct gain > 0 pixel-shader method
remains a separately labeled diagnostic and is excluded from the R8
fixed-budget result. The histogram uses ordered float bins and exact
ranking in the crossing bin. Its tie handling matches full ranking.

Four regression tests pass, covering all 27 features against an
independent scalar implementation, clamped image borders, rejected
ten-channel inputs, quantization, stable ties, empty/full tiles and PSNR
gain sign. The captured Vulkan shader contains the frozen tree. On all
16 input/API cases, both GPU masks equal CPU predictions pixel for pixel
and preserve all 57,600 tile budgets per method. The two methods also
produce identical images. Pixels outside the selected mask equal pass one.
This validates the operative model and mask behavior on these captures.
It does not export and compare every intermediate GPU feature separately.

| API | Method | White gain | Black gain | Minimum five-background gain | Recorded time ratio |
|---|---|---:|---:|---:|---:|
| D3D12 | Full ranking | −0.003 | −0.347 | −0.671 | 1.300 |
| D3D12 | Histogram | −0.003 | −0.347 | −0.671 | 1.265 |
| Vulkan | Full ranking | +0.831 | +0.412 | +0.112 | 1.151 |
| Vulkan | Histogram | +0.831 | +0.412 | +0.112 | 1.142 |

Recorded time ratios are averages of per-pose last-20-cycle median ratios.
Another Python training process occupied the same RTX 5060 and was left
running. These single-run times cannot establish isolated performance or
pass/fail a performance gate.

D3D12's worst per-pose relative increases are 6.07% for alpha RMSE, 7.54%
for linear RGB RMSE and 4.61% for boundary p95. Vulkan reduces alpha RMSE
on every pose, but its worst linear RGB and boundary increases are 2.44%
and 0.98%. Mean white residual change over seven transitions rises from
2.321 to 2.572 on D3D12 and from 2.533 to 2.697 on Vulkan, in thousandths.
This screen-space measure includes motion and does not isolate flicker.

Actual D3D12 sparse images differ from fixed-image substitution by up to
0.00231934 in a channel. Pixels selected by both baseline and the new mask
can differ by up to 0.00073242. The cause of these small rendering
differences is unproven. Vulkan substitution is exact on these captures.
Quality gates therefore use actual GPU outputs. The analysis now records
same-mask differences and substitution PSNR differences instead of filling
those fields with zeros. Its temporal history is maintained independently
for each API and sequence, correcting a cross-API comparison bug.

**Decision.** Reject promotion of this R8 model on quality grounds.
Correct input, sign and GPU/CPU parity do not yield background-safe or
temporal improvements. The result does not establish an algorithmic
optimization limit. Further candidates need a new frozen protocol and
fresh assets after the observed H/B/Mark failures. Isolated repeated
timings, new S6 GPU measurements, other GPUs and production integration
remain untested. No production rendering files were changed.

[GPU audit](supplement/results/context_gpu_audit.csv) ·
[GPU quality](supplement/results/context_gpu_quality.csv) ·
[GPU timings](supplement/results/context_gpu_timings.csv) ·
[Temporal comparisons](supplement/results/context_gpu_temporal.csv) ·
[Reproduction](supplement/d3d12_demo/README_SELECTOR.md)

## Phase-aware residual study

The corrected D3D12 study identifies an interaction between LOD and
major-axis residual width on S5. Keeping the baseline LOD and changing
only the residual improves S5 and S2. With live classification H3 gains
0.115 dB white and 0.214 dB black on average at 5.1% higher recorded GPU
time. S1 loses 0.007 dB black. The candidate remains experimental.

[Derivation, ablations and reproduction](supplement/results/moment_phase_experiment.md)

## Cross-API residual filtering and braid replication

On eight braid poses the compact major-axis correction gains 0.735 dB
white on D3D12 and 0.837 dB on Vulkan. Holding the sparse interior fixed
preserves most of this gain. Both runs reproduce all B images and masks.
The compact variant costs approximately 4% and 2% more on this sequence.
Mark gains are small and S6 is unchanged. The uniform-phase approximation
reduces worst-case loss at the expense of S2 and braid gains.

[Derivation, controls, transfer results and reproduction](supplement/experiments/moment_phase/TRANSFER.md)


The positive-LOD alpha50 gate was replayed on eight previously examined local Mark poses. It remains useful on average but fails a scene-independent quality criterion. D3D12 averages +0.00454 dB white and +0.00042 dB black, with M7 at −0.00113 dB white and −0.00259 dB black. Vulkan averages +0.00276 dB white and +0.00016 dB black, with M7 at −0.00099 dB white and −0.00208 dB black. Independent ABBA/BAAB timestamp blocks confirm additional cost for the complete variant on the RTX 5060, with alpha50 ratios of 1.0501, 1.0434 and 1.0429 on D3D12, and 1.0485, 1.0239 and 1.0646 on Vulkan for S/H, B and Mark. The candidate remains supplement-only.


### Failed and incomplete replacement attempts

The supplement records the full phase correction, uniform-phase approximation
and positive-LOD alpha50 gate as failed or incomplete replacement attempts.
They provide useful ablations, but none passes the combined quality and timing
criterion across the tested families. The alpha50 gate is the strongest
experimental candidate, while Mark M7 remains a reproducible counterexample.
