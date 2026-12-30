# Phase-aware mip variance experiment

## Correction and result

The original six-scene rejection applies to the legacy shader (mode 5).
It evaluated the integer-level moment at fractional LOD and subtracted
the minor-axis contribution from a major-axis target. The original CPU
test exercised neither operation. The earlier LOD experiment changed both
isotropic and anisotropic branches, including the step size.

The strongest fixed-mask candidate (mode 7) preserves the published raw
LOD, warped LOD, tap spacing and classification code. It changes the
major-axis residual parameter. It was selected on S1–S6, then evaluated
in actual D3D12 sparse rendering on S1–S6 and the previously seen H set.

## Model and tests

For the linear interior Mitchell pyramid the symmetric taps at ±0.5
and ±1.5 have weights 77/144 and −5/144 respectively. Their second
moment is 1/9. Level l adds 4^l/9 base-texel squared units to the previous
moment when downsampling to level l+1. Summation gives (4^l−1)/27.
For axis j, add 4^l t_j(1−t_j) with t_j = frac(uv_j N_j / 2^l − 0.5).
The bilinear means coincide across levels, so interpolate the two
integer-level moments using the fractional part of the effective LOD.
Project the diagonal result onto the unit major axis e using squared
components to obtain M. Mode 7 uses

    var1D = max(lambdaMax + sigmaR^2 − M, 0) / 4^rawLOD.

This estimates the center tap contribution. Offset taps can have other
phases. Signed weights, mip quantization, clamping and the hardware
sampler limit the interpretation as physical variance. Mode 7 changes
both the subtracted moment and the target relative to baseline.

The 12 isotropic polynomial probes agree within 2.38e−7. In 4096 random
fractional-LOD and directional probes the CPU projection agrees within
0.000173. Applying the integer formula directly at fractional LOD differs
from interpolation by up to 55.81 in this test. See [isotropic](moment_phase_audit.csv)
and [directional](moment_phase_covariance_audit.csv) measurements.

## S5 diagnosis

White PSNR changes in dB relative to the same Mitchell baseline, using
the regular 1024-spp reference. Fixed means retaining measured baseline
sparse colors inside the baseline mask and substituting Pass 1 outside.

| Variant | Pass 1 | Fixed |
|---|---:|---:|
| Legacy mode 5 | −0.14190 | −0.04262 |
| Only change LOD, retain baseline spacing and weights | +0.20147 | +0.01184 |
| Only change residual, mode 7 | +0.25054 | +0.01614 |
| Change both and recompute spacing, mode 8 | +0.13612 | −0.01381 |
| Mode 8 with original spacing and corresponding variance scale | +0.11898 | +0.00411 |
| Mode 8 with minor projection | +0.25740 | −0.00535 |
| Mode 8 without target sigmaR squared | −0.34347 | −0.05746 |
| Legacy with interpolation corrected alone | −0.29550 | −0.05054 |

Correcting interpolation alone worsened the legacy result. Along the
ordered path from legacy to interpolation, then major projection, then
restoring sigmaR squared, the fixed changes between steps are −0.00792,
−0.00693 and +0.04366 dB. These are conditional effects. The largest
recovery on this path comes from matching the major target convention.
Keeping original spacing in mode 8 recovers another 0.01792 dB.
With spacing held constant the LOD/residual interaction in fixed PSNR
is 0.00411 − 0.01184 − 0.01614 = −0.02387 dB.

In mode 8 the sum of per-pixel mean squared errors changes by −0.76555
inside the mask and +0.03158 outside. The sparse pass overwrites the
inside improvement. Mode 7 also reduces outside error (−0.03678).
This directly explains the sign reversal in mode 8.

Replacing Mitchell with box mips, holding the Mitchell sparse interior
fixed, raises baseline S5 PSNR by 0.04108 dB. The box model uses
(4^l−1)/12. Relative to its own box baseline, the residual change loses
0.02400 dB and the combined variant loses 0.05616 dB. The kernel matters
and the combined regression persists without signed Mitchell weights.
See [kernel controls](moment_phase_controls.csv).

## Fixed-mask and live comparisons

The legacy output and mask matched the old captures bit for bit on all
six scenes. Two scoring implementations agreed on all 240 [fixed rows](moment_phase_ablation.csv).
The fields delta_mse_inside and delta_mse_outside sum pixelwise RGB MSE
changes over each region. For mode 7 the mean across six scenes and five
gray backgrounds is +0.06558 dB at 1024 spp and +0.06540 at 256 spp.
Most of the gain comes from S2. S6 changes by less than 0.000001 dB.

The [live run](moment_phase_paired.csv) recomputes the classifier and
therefore changes the budget. The exported mask is the host's separate
single-sample stencil diagnostic. Pixels outside it match the respective
Pass 1 exactly on all 16 inputs. S5 changes 1629 mask bits and adds 411
selected pixels. S5 gains +0.00789 white and +0.00510 black, with a paired
median cost of +9.408 microseconds. S2 gains +0.28379 white and +0.13829
black. S1 loses 0.00698 black. H1, H2 and all eight H3 frames improve
on each of five backgrounds. H3 averages +0.11457 white and +0.21444
black. White screen-space residual step ×1000 falls from 2.01763 to
1.99049 across seven transitions, improving on each transition.

[Timing pairs](moment_phase_samples.csv) use 12 warmup and 40 measured
AB/BA pairs per input on one RTX 5060 at 1280×720. GPU timestamps span
clears through fused resolve in the study shader. H3 averages +7.524
microseconds in paired medians and +5.10% in per-frame median ratios.
This is an exploratory single run with a shared multi-variant shader.
The live comparison uses archived 1024-spp images after checking the
64-spp reference bitwise. H3 frames are correlated. Retain mode 7 as a
quality/cost candidate. Keep the default unchanged.

## Reproduction

From the supplement directory on Windows with the D3D12 demo prerequisites,
use fresh output folders and a selector capture root containing S and H
with ref_64 and ref_1024. The original mode runs the six-scene ablations.
The paired and box modes add step, axis and target controls.

```powershell
python -B scripts/check_moment_phase.py out
python -B experiments/moment_phase/run.py phase-original original
python -B scripts/analyze_moment_phase.py phase-original/capture out
python -B experiments/moment_phase/run.py phase-paired paired
python -B experiments/moment_phase/run.py phase-box box
python -B scripts/score_phase_paired.py phase-paired/capture phase-box/capture $selectorRoot out
```
