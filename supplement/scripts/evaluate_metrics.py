#!/usr/bin/env python3
"""
Objective Quality & Temporal Shimmer Evaluator for CESAA Benchmarks.
Released under the MIT License (see ../LICENSE).

Implements exact equations matching Section 4.1:
  - PSNR-W (white canvas sRGB), PSNR-B (black canvas sRGB), PSNR-C (16x16 linear checkerboard sRGB)
  - Alpha RMSE (linear straight/premultiplied alpha channel)
  - Edge-RMSE (masked over pixels where reference white-composited luminance |dL| > 0.02)
  - Shimmer RMSE (Eq. 13: mean_{t=1..T-1} RMSE((I_t - I_t^ref) - (I_{t-1} - I_{t-1}^ref)))
"""

import argparse
import json
import os
import numpy as np


def load_f16(path, width=1280, height=720):
    arr = np.fromfile(path, dtype=np.float16).reshape(height, width, 4)
    return arr.astype(np.float32)


def load_u8(path, width=1280, height=720, channels=4):
    return np.fromfile(path, dtype=np.uint8).reshape(height, width, channels).astype(np.float32) / 255.0


def linear_to_srgb(x):
    c = np.clip(x, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)


def make_checkerboard(height, width, block=16, c0=0.55, c1=0.18):
    yy, xx = np.mgrid[0:height, 0:width]
    pick = (((xx // block) ^ (yy // block)) & 1) == 0
    bg = np.where(pick[..., None], c0, c1).astype(np.float32)
    return np.repeat(bg, 3, axis=-1)


def composite_over(premul_linear_rgba, bg_linear_rgb):
    a = np.clip(premul_linear_rgba[..., 3:4], 0.0, 1.0)
    lin = np.clip(np.maximum(premul_linear_rgba[..., :3], 0.0) + bg_linear_rgb * (1.0 - a), 0.0, 1.0)
    return linear_to_srgb(lin)


def psnr(img, ref):
    mse = float(np.mean((img - ref) ** 2))
    if mse <= 1e-12:
        return 99.99
    return float(10.0 * np.log10(1.0 / mse))


def compute_edge_mask(ref_white_srgb):
    luma = 0.2126 * ref_white_srgb[..., 0] + 0.7152 * ref_white_srgb[..., 1] + 0.0722 * ref_white_srgb[..., 2]
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    return np.maximum(gx, gy) > 0.02


def evaluate_scene(scene_dir, width=1280, height=720):
    ref = load_f16(os.path.join(scene_dir, "ref_64spp.f16"), width, height)
    bg_w = np.ones((height, width, 3), dtype=np.float32)
    bg_b = np.zeros((height, width, 3), dtype=np.float32)
    bg_c = make_checkerboard(height, width)

    ref_w = composite_over(ref, bg_w)
    ref_b = composite_over(ref, bg_b)
    ref_c = composite_over(ref, bg_c)
    edges = compute_edge_mask(ref_w)

    candidates = [
        ("1x Trilinear", "trilinear_1x.f16", "f16"),
        ("8x HW Aniso", "hw_aniso_8x.f16", "f16"),
        ("1x EWA-Only", "ewa_only.f16", "f16"),
        ("4x MSAA (HW)", "msaa_4x.f16", "f16"),
        ("FXAA 3.11", "fxaa_white.u8", "u8_white"),
        ("2x SSAA", "ssaa_2x.f16", "f16"),
        ("CESAA", "cesaa_mitchell.f16", "f16"),
    ]
    results = {}
    for label, fname, kind in candidates:
        fpath = os.path.join(scene_dir, fname)
        if not os.path.exists(fpath):
            continue
        if kind == "f16":
            tst = load_f16(fpath, width, height)
            tst_w = composite_over(tst, bg_w)
            tst_b = composite_over(tst, bg_b)
            tst_c = composite_over(tst, bg_c)
            alpha_rmse = float(np.sqrt(np.mean((tst[..., 3] - ref[..., 3]) ** 2))) * 1e3
            edge_rmse = float(np.sqrt(np.mean((tst_w[edges] - ref_w[edges]) ** 2))) * 1e3
            results[label] = {
                "psnr_w": round(psnr(tst_w, ref_w), 2),
                "psnr_b": round(psnr(tst_b, ref_b), 2),
                "psnr_c": round(psnr(tst_c, ref_c), 2),
                "alpha_rmse_x1e3": round(alpha_rmse, 2),
                "edge_rmse_x1e3": round(edge_rmse, 2),
            }
        else:
            tst_w = load_u8(fpath, width, height, 4)[..., :3]
            edge_rmse = float(np.sqrt(np.mean((tst_w[edges] - ref_w[edges]) ** 2))) * 1e3
            results[label] = {
                "psnr_w": round(psnr(tst_w, ref_w), 2),
                "edge_rmse_x1e3": round(edge_rmse, 2),
            }
    return results


def evaluate_temporal(temporal_dir, width=1280, height=720, num_frames=30):
    bg_w = np.ones((height, width, 3), dtype=np.float32)
    methods = [
        ("1x Trilinear", "trilinear_1x.f16", "f16"),
        ("8x HW Aniso", "hw_aniso_8x.f16", "f16"),
        ("1x EWA-Only", "ewa_only.f16", "f16"),
        ("4x MSAA (HW)", "msaa_4x.f16", "f16"),
        ("FXAA 3.11", "fxaa_white.u8", "u8_white"),
        ("2x SSAA", "ssaa_2x.f16", "f16"),
        ("CESAA", "cesaa_mitchell.f16", "f16"),
    ]
    out = {}
    for label, fname, kind in methods:
        diffs = []
        for f in range(num_frames):
            fdir = os.path.join(temporal_dir, f"f{f:02d}")
            ref_path = os.path.join(fdir, "ref_64spp.f16")
            tst_path = os.path.join(fdir, fname)
            if not (os.path.exists(ref_path) and os.path.exists(tst_path)):
                continue
            ref_w = composite_over(load_f16(ref_path, width, height), bg_w)
            if kind == "f16":
                tst_w = composite_over(load_f16(tst_path, width, height), bg_w)
            else:
                tst_w = load_u8(tst_path, width, height, 4)[..., :3]
            diffs.append(tst_w - ref_w)
        if len(diffs) >= 2:
            shimmers = [float(np.sqrt(np.mean((diffs[t] - diffs[t - 1]) ** 2))) for t in range(1, len(diffs))]
            out[label] = round(float(np.mean(shimmers)) * 1e3, 3)
    return out


def main():
    parser = argparse.ArgumentParser(description="Evaluate CESAA static quality and temporal shimmer metrics.")
    parser.add_argument("--bench-dir", required=False, help="Root benchmark output directory.")
    parser.add_argument("--scene", required=False, help="Scene subdirectory name (e.g. m1_character_rig).")
    parser.add_argument("--temporal-dir", required=False, help="Temporal frame directory containing f00..f29.")
    parser.add_argument("--num-frames", type=int, default=30, help="Number of temporal frames (default 30).")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    payload = {}
    if args.bench_dir and args.scene:
        payload["static"] = evaluate_scene(os.path.join(args.bench_dir, args.scene), args.width, args.height)
    if args.temporal_dir:
        payload["temporal_shimmer_rmse_x1e3"] = evaluate_temporal(args.temporal_dir, args.width, args.height, args.num_frames)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
