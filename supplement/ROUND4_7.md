# CESAA rounds 4–7 protocol

Use existing S1–S6 for design and calibration. H and B have already been
examined. Reserve eight new Mark poses from the local SDK for transfer.
Freeze shader candidates before capturing Mark. Do not tune on Mark.
Use both APIs, one acquisition per input, the existing 12 warmups and 40
rotating measurement cycles. Use D3D12 1024-spp references throughout.
Keep all assets and raw captures local.

R4 compares binary, continuous and multiple-kernel choices under the same
global maximum count K as baseline, minimizing expected linear error over
uniform gray backgrounds. Also recompute local and global white bounds.
R5 tests bidirectional single-pass decisions and ablations. R6 uses timing
and changed pixel counts on S1–S6 to estimate costs and freeze one policy
per API before transfer. R7 reports every pose and the mean screen-space
white residual change over seven transitions.

Require each API to achieve S6 white gain >= 1 dB and Mark mean white
gain >= 0.5 dB. Require white and black losses <= 0.05 dB, median time
ratio <= 1.05 and no increase in alpha RMSE, linear RGB RMSE, boundary
p95 or mean temporal error. Also report the earlier relaxed R3 screens.
Use the last 20 cycles for timing tests. No production changes.
