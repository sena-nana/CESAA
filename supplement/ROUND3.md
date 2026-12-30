# Round three protocol

Initial protocol. Preserve the original classifier and round-two
tile shader. Compare exact 32-bin selection with the same score, budget
and raster ties. For the direct pixel shader use the same quantized score
and old-bit bonus and accept scores at least T + round(16 × saturated
center alpha). Sweep T = 32, 48, 64, 80, 96, 128, 192. No per-frame
threshold tuning for the fixed-policy claim. Use T = 64 as the fixed
candidate. Also report a timing-only choice from the sweep, trained on
the first 20 timed cycles and evaluated on the last 20. Choose the closest
median time to baseline, breaking ties by smaller T. Require held-out
median time within ±5% for matched-time comparisons. Report misses.

Use six existing scenes, two fresh procedural assets and eight poses of
a layered deforming rig including a clip and additive shading. Use paired
1024-spp D3D12 references for both APIs. Report all outcomes. For promotion
require matched time and positive mean white PSNR gain on fresh content
on both APIs, no static white or black regression above 0.05 dB, no
increase above 1% for alpha or unclipped linear RMSE, or above 5% for
boundary p95 or mean temporal residual change. These are engineering
screens, not perceptual thresholds. Also require exact tile budgets and
agreement between histogram and full ranking. No production changes.

## Revision used for acquisition two

The first threshold duplicates stencil-classifier neighborhood reads and fails
to match time on most scenes. Preserve that run separately. For the second
acquisition share classifier intermediates. Set importance to 1 on direct
conflict, silhouette and alpha-halo hard accepts. Otherwise take the maximum
of available alpha step, maximum linear luminance first difference and
perceptual luminance curvature. Early rejections retain the value computed
so far. Use q = round(1024 × importance) + 64 × old and select q >= T.
The original classifier's Boolean decision is unchanged. Retain the same
seven T values, fixed T = 64, timing train/test split and thresholds.
The revision uses timing and failure evidence from H1–H3, so these inputs
remain exploratory, with no claim of fully untouched validation.

Also evaluate transfer by selecting a single T from training-half timings
pooled over H3 poses 0–3 and freezing it for test-half timings and quality
on poses 4–7. The quality itself is never used to select T.

## Final holdout lock

B0 through B7 are eight deformations of an additional braided graphic.
Before rendering, fix the revised thresholds at 64 (primary), 96 (secondary
exploratory candidate) and 192 (H3 transfer choice on both APIs). Retain
the same histogram, ranking, original stencil, timing windows and screens.
Report all seven thresholds. Do not select a new threshold using B.
