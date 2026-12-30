#!/usr/bin/env python3
"""
Standalone Runnable Reference Pipeline for CESAA (Python 3 + NumPy + Pillow).
Released under the MIT License (see ../../LICENSE).

Executes the complete end-to-end CESAA pipeline on synthetic scenes S1-S6
without requiring any D3D12/GPU SDK:
  1) Linear premultiplied Mitchell-Netravali (B=1/3, C=1/3) mipmap pyramid
     with encode-time 1-ULP floor clamping (SrgbToLinear(q_rgb/255) <= q_alpha/255).
  2) Pass 1: Calibrated-EWA dual-pair sampling + 4-channel Conflict MRT
     with unified fixed-function (1, 1 - A_src) blending and opaque reset.
  3) Pass 2A: Conservative Stencil Classification (Eq. 10 & Algorithm 2).
  4) Pass 2B/C: Sparse 4-tap RGSS at DeltaLOD = -1.0 with 1x Mask Replay.
  5) Comparison against 1x Trilinear, 1x EWA-Only, and a 16-spp midpoint reference.
"""

import argparse
import os
import sys
import time
import numpy as np
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "scripts"))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import generate_s1_s4_scenes as gen  # noqa: E402
import evaluate_metrics as metrics    # noqa: E402


# Exact Table 2 hyperparameters
TAU_ISO = 0.0064
SIGMA_R = 0.35
V_BOX = 1.0 / 12.0
R_EFF_SQ = SIGMA_R * SIGMA_R + V_BOX
TAU_V = 0.04
SIGMA_MAX_1D = 2.0
TAU_3TAP = 0.75
TAU_ALPHA = 0.08
TAU_LUMA = 0.14
TAU_SMOOTH = 0.025
TAU_L_SMOOTH = 0.045
ALPHA_OPAQUE = 0.995
EPS_MASK = 0.005
TAU_HALO = 0.15
TAU_KAPPA = 0.14
LUMA_REJECT = 0.0049

RGSS_OFFSETS = [
    (+0.125, +0.375),
    (-0.375, +0.125),
    (+0.375, -0.125),
    (-0.125, -0.375),
]


def srgb_u8_to_linear(u8_img):
    x = u8_img.astype(np.float32) / 255.0
    rgb = np.where(x[..., :3] <= 0.04045, x[..., :3] / 12.92, np.power((x[..., :3] + 0.055) / 1.055, 2.4))
    a = x[..., 3:4]
    return np.concatenate([rgb * a, a], axis=-1).astype(np.float32)


def mitchell_weight(x, b=1.0 / 3.0, c=1.0 / 3.0):
    ax = np.abs(x)
    w = np.zeros_like(ax, dtype=np.float32)
    m1 = ax < 1.0
    m2 = (ax >= 1.0) & (ax < 2.0)
    x1 = ax[m1]
    w[m1] = ((12 - 9 * b - 6 * c) * x1 ** 3 + (-18 + 12 * b + 6 * c) * x1 ** 2 + (6 - 2 * b)) / 6.0
    x2 = ax[m2]
    w[m2] = ((-b - 6 * c) * x2 ** 3 + (6 * b + 30 * c) * x2 ** 2 + (-12 * b - 48 * c) * x2 + (8 * b + 24 * c)) / 6.0
    return w


def quantize_premul_srgb_1ulp(lin):
    """Quantize linear premul RGBA into sRGB-RGB + linear-A bytes with SrgbToLinear(qc/255) <= qa/255."""
    a = np.clip(lin[..., 3:4], 0.0, 1.0)
    rgb = np.clip(lin[..., :3], 0.0, a)
    q_a = np.rint(a * 255.0).astype(np.int32)
    q_rgb = np.rint(metrics.linear_to_srgb(rgb) * 255.0).astype(np.int32)
    a_dec = q_a.astype(np.float32) / 255.0
    while True:
        x = q_rgb.astype(np.float32) / 255.0
        rgb_dec = np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))
        bad = (q_rgb > 0) & (rgb_dec > a_dec)
        if not np.any(bad):
            break
        q_rgb = np.where(bad, q_rgb - 1, q_rgb)
    return np.concatenate([q_rgb, q_a], axis=-1).astype(np.uint8)


def decode_premul_srgb_u8(u8_img):
    """Decode premultiplied sRGB RGB + linear alpha bytes back to linear premultiplied float."""
    x = u8_img.astype(np.float32) / 255.0
    rgb = np.where(x[..., :3] <= 0.04045, x[..., :3] / 12.92, np.power((x[..., :3] + 0.055) / 1.055, 2.4))
    a = x[..., 3:4]
    return np.concatenate([rgb, a], axis=-1).astype(np.float32)


def ext_linear_to_srgb(x):
    ax = np.abs(x)
    s = np.where(ax <= 0.0031308, ax * 12.92, 1.055 * np.power(np.maximum(ax, 1e-12), 1.0 / 2.4) - 0.055)
    return np.where(x < 0.0, -s, s)


def ext_srgb_to_linear(x):
    ax = np.abs(x)
    lin = np.where(ax <= 0.04045, ax / 12.92, np.power(np.maximum((ax + 0.055) / 1.055, 1e-12), 2.4))
    return np.where(x < 0.0, -lin, lin)


def build_mitchell_premul_pyramid(atlas_u8):
    """Linear premultiplied Mitchell-Netravali (B=1/3, C=1/3) mipmaps with float clamp & 1-ULP guard."""
    lin0 = srgb_u8_to_linear(atlas_u8)
    # Clamp float premultiplied RGB <= alpha and store quantized 8-bit sRGB + linear-A 1-ULP mip levels
    lin0[..., :3] = np.minimum(lin0[..., :3], lin0[..., 3:4])
    pyramid = [decode_premul_srgb_u8(quantize_premul_srgb_1ulp(lin0))]
    offs = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float32)
    w1d = mitchell_weight(offs)
    w1d /= np.sum(w1d)

    cur = lin0
    while cur.shape[0] > 1 or cur.shape[1] > 1:
        h, w, _ = cur.shape
        nw, nh = max(w // 2, 1), max(h // 2, 1)
        if w == w // 2 * 2 and h == h // 2 * 2 and nw >= 4 and nh >= 4:
            xs = np.arange(nw) * 2
            ys = np.arange(nh) * 2
            tmp = np.zeros((h, nw, 4), dtype=np.float32)
            for k, dk in enumerate([-1, 0, 1, 2]):
                sx = np.clip(xs + dk, 0, w - 1)
                tmp += cur[:, sx, :] * w1d[k]
            nxt = np.zeros((nh, nw, 4), dtype=np.float32)
            for k, dk in enumerate([-1, 0, 1, 2]):
                sy = np.clip(ys + dk, 0, h - 1)
                nxt += tmp[sy, :, :] * w1d[k]
        else:
            nxt = 0.25 * (
                cur[0::2, 0::2] + cur[0::2, min(1, w - 1)::2]
                + cur[min(1, h - 1)::2, 0::2] + cur[min(1, h - 1)::2, min(1, w - 1)::2]
            )
        nxt = np.clip(nxt, 0.0, 1.0)
        nxt[..., :3] = np.minimum(nxt[..., :3], nxt[..., 3:4])
        pyramid.append(decode_premul_srgb_u8(quantize_premul_srgb_1ulp(nxt)))
        cur = nxt
    return pyramid


def sample_bilinear_level(tex, u, v):
    h, w, _ = tex.shape
    fx = np.clip(u, 0.0, 1.0) * w - 0.5
    fy = np.clip(v, 0.0, 1.0) * h - 0.5
    x0 = np.floor(fx).astype(np.int32)
    y0 = np.floor(fy).astype(np.int32)
    tx = (fx - x0)[..., None]
    ty = (fy - y0)[..., None]
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty


def sample_trilinear(pyramid, u, v, lod):
    max_lod = len(pyramid) - 1
    lc = np.clip(lod, 0.0, float(max_lod))
    l0 = np.floor(lc).astype(np.int32)
    l1 = np.minimum(l0 + 1, max_lod)
    f = (lc - l0)[..., None]
    out = np.zeros((*u.shape, 4), dtype=np.float32)
    for lvl in np.unique(l0):
        m = (l0 == lvl)
        c0 = sample_bilinear_level(pyramid[int(lvl)], u[m], v[m])
        nl = min(int(lvl) + 1, max_lod)
        c1 = sample_bilinear_level(pyramid[nl], u[m], v[m])
        fm = f[m]
        out[m] = c0 * (1.0 - fm) + c1 * fm
    return out


def eval_ewa(pyramid, u, v, dudx, dudy, dvdx, dvdy, lod_bias=0.0, *, clip_output=True):
    """Exact Algorithm 1 vectorized evaluation."""
    h0, w0, _ = pyramid[0].shape
    max_lod = float(len(pyramid) - 1)
    scale = 2.0 ** lod_bias
    jxx = dudx * w0 * scale
    jxy = dvdx * h0 * scale
    jyx = dudy * w0 * scale
    jyy = dvdy * h0 * scale

    a = jxx * jxx + jyx * jyx
    c = jxy * jxy + jyy * jyy
    b = jxx * jxy + jyx * jyy

    no_mini = (a <= 1.0) & (c <= 1.0) & ((1.0 - a) * (1.0 - c) >= b * b)
    jm = 0.5 * (a + c)
    jhd = 0.5 * (a - c)
    jrad2 = np.maximum(jhd * jhd + b * b, 0.0)
    jrad = np.sqrt(jrad2)

    iso_fast = (~no_mini) & (jrad2 <= TAU_ISO * jm * jm)
    mu_max = jm + jrad
    mu_min = np.maximum(jm - jrad, 0.0)
    mu_for_smin = np.where(iso_fast, np.maximum(jm, 0.0), mu_min)
    s_min = np.sqrt(mu_for_smin)
    ss = np.clip((s_min - 1.0) / 2.0, 0.0, 1.0)
    ss = ss * ss * (3.0 - 2.0 * ss)
    sigma_s = 0.265 + 0.030 * ss

    lam_min = (sigma_s * sigma_s) * mu_for_smin
    lam_max = (sigma_s * sigma_s) * mu_max
    r2 = SIGMA_R * SIGMA_R
    ell_raw = np.where(
        no_mini,
        0.0,
        np.clip(0.5 * np.log2(np.maximum((lam_min + r2) / R_EFF_SQ, 1.0)), 0.0, max_lod),
    )
    ell0 = np.floor(ell_raw)
    f = ell_raw - ell0
    g_f = np.clip(f * (0.4621 + f * (0.3203 + 0.2176 * f)), 0.0, 1.0)
    ell_eff = np.where(no_mini, 0.0, np.minimum(ell0 + g_f, max_lod))

    mip_scale = np.power(2.0, ell_raw)
    v_iso = np.maximum(lam_min, V_BOX)
    v_res = np.where(no_mini | iso_fast, 0.0, np.maximum(lam_max - v_iso, 0.0) / np.maximum(mip_scale * mip_scale, 1e-12))

    # Eigenvector along major axis
    ex_raw = np.where(a >= c, jrad + jhd, b)
    ey_raw = np.where(a >= c, b, jrad - jhd)
    elen = np.hypot(ex_raw, ey_raw)
    ex = np.where(elen > 1e-10, ex_raw / np.maximum(elen, 1e-10), 1.0)
    ey = np.where(elen > 1e-10, ey_raw / np.maximum(elen, 1e-10), 0.0)

    out = sample_trilinear(pyramid, u, v, ell_eff)
    aniso = v_res > TAU_V
    if np.any(aniso):
        s1d = np.minimum(np.sqrt(np.maximum(v_res[aniso], 1e-8)), SIGMA_MAX_1D)
        w1 = np.exp(-0.5 / (s1d * s1d))
        w2 = w1 ** 4
        w12 = w1 + w2
        d12 = 1.0 + w2 / np.maximum(w12, 1e-6)
        step_u = (ex[aniso] * mip_scale[aniso]) / w0
        step_v = (ey[aniso] * mip_scale[aniso]) / h0
        l_an = ell_eff[aniso]

        c_center = out[aniso]
        cp12 = sample_trilinear(pyramid, u[aniso] + step_u * d12, v[aniso] + step_v * d12, l_an)
        cn12 = sample_trilinear(pyramid, u[aniso] - step_u * d12, v[aniso] - step_v * d12, l_an)
        acc = c_center + (cp12 + cn12) * w12[..., None]
        wsum = 1.0 + 2.0 * w12

        wide = s1d > TAU_3TAP
        if np.any(wide):
            w3 = np.where(wide, (w2 * w2) * w1, 0.0)
            cp3 = sample_trilinear(pyramid, u[aniso][wide] + step_u[wide] * 3.0, v[aniso][wide] + step_v[wide] * 3.0, l_an[wide])
            cn3 = sample_trilinear(pyramid, u[aniso][wide] - step_u[wide] * 3.0, v[aniso][wide] - step_v[wide] * 3.0, l_an[wide])
            acc[wide] += (cp3 + cn3) * w3[wide, None]
            wsum += 2.0 * w3
        out[aniso] = acc / wsum[..., None]
    return np.clip(out, 0.0, 1.0) if clip_output else out


def eval_trilinear_only(pyramid, u, v, dudx, dudy, dvdx, dvdy, lod_bias=0.0):
    h0, w0, _ = pyramid[0].shape
    max_lod = float(len(pyramid) - 1)
    jxx, jxy = dudx * w0, dvdx * h0
    jyx, jyy = dudy * w0, dvdy * h0
    rho_sq = np.maximum(jxx * jxx + jxy * jxy, jyx * jyx + jyy * jyy)
    lod = np.clip(0.5 * np.log2(np.maximum(rho_sq, 1.0)) + lod_bias, 0.0, max_lod)
    return sample_trilinear(pyramid, u, v, lod)


def perceptual_luma(premul_rgb):
    y = np.maximum(0.2126 * premul_rgb[..., 0] + 0.7152 * premul_rgb[..., 1] + 0.0722 * premul_rgb[..., 2], 0.0)
    clamped = np.minimum(y, 1.0)
    excess = np.maximum(y - 1.0, 0.0)
    return np.sqrt(clamped) + 0.5 * excess / (1.0 + excess)


def rasterize_drawable(W, H, verts, indices, offset_x=0.0, offset_y=0.0):
    """Vectorized rasterizer returning mask + barycentric-interpolated UV & constant triangle derivatives."""
    pts = np.array([v["pos"] for v in verts], dtype=np.float32)
    uvs = np.array([[v["uv"][0], 1.0 - v["uv"][1]] for v in verts], dtype=np.float32)
    sx = (pts[:, 0] * 0.5 + 0.5) * W + offset_x
    sy = (0.5 - pts[:, 1] * 0.5) * H + offset_y

    hit = np.zeros((H, W), dtype=bool)
    u_img = np.zeros((H, W), dtype=np.float32)
    v_img = np.zeros((H, W), dtype=np.float32)
    dudx = np.zeros((H, W), dtype=np.float32)
    dudy = np.zeros((H, W), dtype=np.float32)
    dvdx = np.zeros((H, W), dtype=np.float32)
    dvdy = np.zeros((H, W), dtype=np.float32)

    for k in range(0, len(indices), 3):
        i0, i1, i2 = indices[k], indices[k + 1], indices[k + 2]
        x0, y0 = sx[i0], sy[i0]
        x1, y1 = sx[i1], sy[i1]
        x2, y2 = sx[i2], sy[i2]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-6:
            continue
        bx0 = max(int(np.floor(min(x0, x1, x2))), 0)
        bx1 = min(int(np.ceil(max(x0, x1, x2))), W)
        by0 = max(int(np.floor(min(y0, y1, y2))), 0)
        by1 = min(int(np.ceil(max(y0, y1, y2))), H)
        if bx1 <= bx0 or by1 <= by0:
            continue
        yy, xx = np.mgrid[by0:by1, bx0:bx1]
        px = xx.astype(np.float32) + 0.5
        py = yy.astype(np.float32) + 0.5
        w0 = ((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) / area
        w1 = ((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
        if not np.any(inside):
            continue

        uu = w0[inside] * uvs[i0, 0] + w1[inside] * uvs[i1, 0] + w2[inside] * uvs[i2, 0]
        vv = w0[inside] * uvs[i0, 1] + w1[inside] * uvs[i1, 1] + w2[inside] * uvs[i2, 1]

        # Exact screen-space partial derivatives over barycentric weights
        dw0dx, dw0dy = (y1 - y2) / area, (x2 - x1) / area
        dw1dx, dw1dy = (y2 - y0) / area, (x0 - x2) / area
        dw2dx, dw2dy = (y0 - y1) / area, (x1 - x0) / area
        du_dx = dw0dx * uvs[i0, 0] + dw1dx * uvs[i1, 0] + dw2dx * uvs[i2, 0]
        du_dy = dw0dy * uvs[i0, 0] + dw1dy * uvs[i1, 0] + dw2dy * uvs[i2, 0]
        dv_dx = dw0dx * uvs[i0, 1] + dw1dx * uvs[i1, 1] + dw2dx * uvs[i2, 1]
        dv_dy = dw0dy * uvs[i0, 1] + dw1dy * uvs[i1, 1] + dw2dy * uvs[i2, 1]

        sub_h = hit[by0:by1, bx0:bx1]
        sub_h[inside] = True
        u_img[by0:by1, bx0:bx1][inside] = uu
        v_img[by0:by1, bx0:bx1][inside] = vv
        dudx[by0:by1, bx0:bx1][inside] = du_dx
        dudy[by0:by1, bx0:bx1][inside] = du_dy
        dvdx[by0:by1, bx0:bx1][inside] = dv_dx
        dvdy[by0:by1, bx0:bx1][inside] = dv_dy

    return hit, u_img, v_img, dudx, dudy, dvdx, dvdy


def blend_layer(dst, src, blend_mode):
    if blend_mode == "additive":
        # AdditiveAlpha::KeepDestination: adds RGB without modifying destination alpha
        out_rgb = dst[..., :3] + src[..., :3]
        out_a = dst[..., 3:4]
    elif blend_mode == "multiply":
        a = src[..., 3:4]
        out_rgb = src[..., :3] * dst[..., :3] + dst[..., :3] * (1.0 - a)
        out_a = dst[..., 3:4]
    else:
        a = src[..., 3:4]
        out_rgb = src[..., :3] + dst[..., :3] * (1.0 - a)
        out_a = a + dst[..., 3:4] * (1.0 - a)
    return np.concatenate([out_rgb, out_a], axis=-1)


def render_scene_pipeline(pyramid, meta, W, H, mode, offset_x=0.0, offset_y=0.0, mask_override=None, record_conflict=False, ref_lod_bias=-2.0):
    color_buf = np.zeros((H, W, 4), dtype=np.float32)
    conflict_buf = np.zeros((H, W, 4), dtype=np.float32) if record_conflict else None
    mask_cache = {}
    if mask_override is not None:
        mask_cache = mask_override
    gamma_mode = meta.get("blend_space", "linear") == "gamma"
    mask_ids = {cid for dr in meta["drawables"] for cid in dr.get("clip", [])}

    for d in sorted(meta["drawables"], key=lambda item: item["order"]):
        did = d["id"]
        hit, u, v, dudx, dudy, dvdx, dvdy = rasterize_drawable(W, H, d["vertices"], d["indices"], offset_x, offset_y)
        if not np.any(hit):
            continue
        is_mask_draw = (did in mask_ids) or did.startswith("mask_")
        if is_mask_draw and did not in mask_cache:
            # Cache 1x mask coverage before also compositing mask silhouette into colorDraws (matching S4/S5)
            tex_m = eval_trilinear_only(pyramid, u[hit], v[hit], dudx[hit], dudy[hit], dvdx[hit], dvdy[hit], 0.0)
            m = np.zeros((H, W), dtype=np.float32)
            m[hit] = np.clip(tex_m[..., 3] * d["opacity"], 0.0, 1.0)
            mask_cache[did] = m

        if mode in ("ewa_only", "cesaa_pass1"):
            tex = eval_ewa(pyramid, u[hit], v[hit], dudx[hit], dudy[hit], dvdx[hit], dvdy[hit], 0.0)
        elif mode == "cesaa_pass2":
            tex = eval_ewa(pyramid, u[hit], v[hit], dudx[hit], dudy[hit], dvdx[hit], dvdy[hit], -1.0)
        elif mode == "ref_ss":
            # Midpoint Level-0 bilinear reference matching MaxLOD=0.0 in Section 4.1
            tex = sample_bilinear_level(pyramid[0], u[hit], v[hit])
        else:
            tex = eval_trilinear_only(pyramid, u[hit], v[hit], dudx[hit], dudy[hit], dvdx[hit], dvdy[hit], 0.0)

        unmasked_a = tex[..., 3] * d["opacity"]
        # Reconstruct straight color then apply optional gamma/odd-extended sRGB blend_color tint and mask * opacity
        straight_rgb = np.where(tex[..., 3:4] > 1e-5, tex[..., :3] / np.maximum(tex[..., 3:4], 1e-5), 0.0)
        if gamma_mode:
            straight_rgb = ext_linear_to_srgb(straight_rgb)
            if "blend_color" in d:
                tint = np.array(d["blend_color"], dtype=np.float32)[None, :]
                straight_rgb = straight_rgb * tint
        elif "blend_color" in d:
            tint = np.array(d["blend_color"], dtype=np.float32)[None, :]
            straight_rgb = ext_srgb_to_linear(ext_linear_to_srgb(straight_rgb) * tint)
        eff_a = unmasked_a.copy()
        has_clip = "clip" in d and len(d["clip"]) > 0
        if has_clip:
            m_tex = mask_cache[d["clip"][0]]
            # Viewport-normalized UV offset (-offset_x/W, -offset_y/H) prior to atlas sampling
            if abs(offset_x) > 1e-6 or abs(offset_y) > 1e-6:
                yy, xx = np.nonzero(hit)
                fx = np.clip(xx.astype(np.float32) - offset_x, 0.0, W - 1.0)
                fy = np.clip(yy.astype(np.float32) - offset_y, 0.0, H - 1.0)
                x0 = np.floor(fx).astype(np.int32)
                y0 = np.floor(fy).astype(np.int32)
                x1 = np.minimum(x0 + 1, W - 1)
                y1 = np.minimum(y0 + 1, H - 1)
                tx, ty = fx - x0, fy - y0
                m_val = (
                    (m_tex[y0, x0] * (1 - tx) + m_tex[y0, x1] * tx) * (1 - ty)
                    + (m_tex[y1, x0] * (1 - tx) + m_tex[y1, x1] * tx) * ty
                )
            else:
                m_val = m_tex[hit]
            eff_a *= m_val

        src_layer = np.zeros((H, W, 4), dtype=np.float32)
        src_layer[hit, :3] = straight_rgb * eff_a[..., None]
        src_layer[hit, 3] = eff_a
        color_buf = blend_layer(color_buf, src_layer, d["blend"])

        if record_conflict:
            a_grid = np.zeros((H, W), dtype=np.float32)
            a_grid[hit] = eff_a
            p_src = (ext_srgb_to_linear(straight_rgb) * eff_a[..., None]) if gamma_mode else src_layer[hit, :3]
            lin_buf = np.zeros((H, W, 3), dtype=np.float32)
            lin_buf[hit] = p_src
            p_grid = perceptual_luma(lin_buf)
            da = np.abs(np.diff(a_grid, axis=1, append=a_grid[:, -1:])) + np.abs(np.diff(a_grid, axis=0, append=a_grid[-1:, :]))
            dl = np.abs(np.diff(p_grid, axis=1, append=p_grid[:, -1:])) + np.abs(np.diff(p_grid, axis=0, append=p_grid[-1:, :]))

            m_ratio = np.where(has_clip & (unmasked_a > 1e-5), np.clip(eff_a / np.maximum(unmasked_a, 1e-5), 0.0, 1.0), 1.0)
            mask_edge = has_clip & (m_ratio > EPS_MASK) & (m_ratio < 1.0 - EPS_MASK)
            da_h, dl_h = da[hit], dl[hit]
            active = hit.copy()
            active[hit] = eff_a > 1e-4

            is_smooth = (da_h < TAU_SMOOTH) & (dl_h < TAU_L_SMOOTH) & (~mask_edge)
            is_smooth_opaque = (eff_a >= ALPHA_OPAQUE) & is_smooth & (d["blend"] == "normal")
            e_alpha = np.where((da_h >= TAU_ALPHA) | mask_edge, 1.0 / 16.0, 0.0)
            e_luma = np.where(dl_h >= TAU_LUMA, 1.0 / 16.0, 0.0)

            kr = np.where(is_smooth, 0.0, 1.0 / 16.0)
            kg = np.where(is_smooth, 0.0, e_alpha)
            kb = np.where(is_smooth, 0.0, e_luma)
            ka = np.where(is_smooth_opaque, 1.0, 0.0)

            src_k = np.zeros((H, W, 4), dtype=np.float32)
            src_k[hit, 0] = kr
            src_k[hit, 1] = kg
            src_k[hit, 2] = kb
            src_k[hit, 3] = ka
            inv_a = 1.0 - src_k[..., 3:4]
            conflict_buf[active] = np.clip(src_k[active] + inv_a[active] * conflict_buf[active], 0.0, 1.0)

    if gamma_mode:
        a_out = np.clip(color_buf[..., 3:4], 0.0, 1.0)
        srgb_out = np.where(a_out > 1e-6, color_buf[..., :3] / np.maximum(a_out, 1e-6), 0.0)
        color_buf[..., :3] = ext_srgb_to_linear(srgb_out) * a_out

    return color_buf, conflict_buf, mask_cache


def classify_stencil(color1, conflict):
    """Exact Algorithm 2 Stencil Classifier (Pass 2A)."""
    kr, kg, kb, ka = conflict[..., 0], conflict[..., 1], conflict[..., 2], conflict[..., 3]
    direct = (kr >= 1.5 / 16.0) | (kg >= 0.5 / 16.0) | ((kr >= 0.5 / 16.0) & (kb >= 0.5 / 16.0))

    is_opaque = ka >= 0.5
    is_bg = (kr < 0.5 / 16.0) & (~is_opaque)

    def shift(arr, dy, dx):
        h, w = arr.shape
        out = np.empty_like(arr)
        ys = np.clip(np.arange(h) + dy, 0, h - 1)
        xs = np.clip(np.arange(w) + dx, 0, w - 1)
        return arr[ys[:, None], xs[None, :]]

    nx_bg = False
    nx_op = False
    all_nx_op = True
    max_da = np.zeros_like(kr)
    a = color1[..., 3]
    y = np.maximum(0.2126 * color1[..., 0] + 0.7152 * color1[..., 1] + 0.0722 * color1[..., 2], 0.0)
    p = perceptual_luma(color1[..., :3])
    max_dy = np.zeros_like(kr)

    for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        n_kr = shift(kr, dy, dx)
        n_ka = shift(ka, dy, dx)
        nx_bg = nx_bg | ((n_kr < 0.5 / 16.0) & (n_ka < 0.5))
        n_op = n_ka >= 0.5
        nx_op = nx_op | n_op
        all_nx_op = all_nx_op & n_op
        max_da = np.maximum(max_da, np.abs(a - shift(a, dy, dx)))
        max_dy = np.maximum(max_dy, np.abs(y - shift(y, dy, dx)))

    bnd_hit = (is_opaque & nx_bg) | (is_bg & nx_op)
    halo_hit = (~(is_opaque & all_nx_op)) & (max_da >= TAU_HALO)
    kappa_x = np.abs(shift(p, 0, 1) + shift(p, 0, -1) - 2.0 * p)
    kappa_y = np.abs(shift(p, 1, 0) + shift(p, -1, 0) - 2.0 * p)
    curv_hit = (~((kr < 0.5 / 16.0) & (~is_opaque))) & (max_dy >= LUMA_REJECT) & (np.maximum(kappa_x, kappa_y) >= TAU_KAPPA)
    return direct | bnd_hit | halo_hit | curv_hit


def main():
    parser = argparse.ArgumentParser(description="Standalone CESAA reference pipeline demo (S1-S6).")
    parser.add_argument("--out-dir", default="./demo_out", help="Directory to write comparison PNGs and summary JSON.")
    parser.add_argument("--width", type=int, default=320, help="Viewport width (default 320; 1280 for full-res).")
    parser.add_argument("--height", type=int, default=180, help="Viewport height (default 180; 720 for full-res).")
    parser.add_argument("--ref-grid", type=int, default=4, help="Midpoint NxN reference grid (default 4 => 16-spp; 8 => 64-spp).")
    parser.add_argument("--scenes", default="all", help="Comma-separated scenes from s1,s2,s3,s4,s5,s6 or 'all'.")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    W, H = args.width, args.height

    all_builders = [
        ("s1", "s1_radial_lineart", gen.generate_s1_radial_lineart),
        ("s2", "s2_aniso_warp", gen.generate_s2_aniso_warp),
        ("s3", "s3_layered_overlap", lambda: gen.generate_s3_layered_overlap(False)),
        ("s4", "s4_mask_and_blend", gen.generate_s4_mask_and_blend),
        ("s5", "s5_clockwork_botanical", gen.generate_s5_clockwork_botanical),
        ("s6", "s6_minified_cel_emblem", gen.generate_s6_minified_cel_emblem),
    ]
    if args.scenes.strip().lower() == "all":
        builders = [(name, fn) for _, name, fn in all_builders]
    else:
        wanted = {s.strip().lower() for s in args.scenes.split(",") if s.strip()}
        builders = [(name, fn) for key, name, fn in all_builders if key in wanted or name in wanted]
    bg_w = np.ones((H, W, 3), dtype=np.float32)

    print(f"CESAA Standalone Reference Demo ({W}x{H}, {args.ref_grid}x{args.ref_grid}={args.ref_grid**2}-spp Ref)")
    print(f"{'Scene':20s} | {'Sparse%':>7s} | {'1x Tri PSNR':>11s} | {'1x EWA PSNR':>11s} | {'CESAA PSNR':>10s} | {'Gain vs 1x':>10s}")
    print("-" * 82)

    t_start = time.time()
    for name, fn in builders:
        atlas_u8, meta = fn()
        pyramid = build_mitchell_premul_pyramid(atlas_u8)

        # Midpoint reference
        ref = np.zeros((H, W, 4), dtype=np.float32)
        n_ref = args.ref_grid
        ref_lod_bias = -float(np.log2(max(1, n_ref)))
        for gy in range(n_ref):
            for gx in range(n_ref):
                ox = (gx + 0.5) / n_ref - 0.5
                oy = (gy + 0.5) / n_ref - 0.5
                sub, _, _ = render_scene_pipeline(pyramid, meta, W, H, "ref_ss", -ox, -oy, ref_lod_bias=ref_lod_bias)
                ref += sub
        ref /= float(n_ref * n_ref)
        ref_w = metrics.composite_over(ref, bg_w)

        tri, _, _ = render_scene_pipeline(pyramid, meta, W, H, "trilinear")
        ewa, _, _ = render_scene_pipeline(pyramid, meta, W, H, "ewa_only")
        p1, conflict, mask_cache = render_scene_pipeline(pyramid, meta, W, H, "cesaa_pass1", record_conflict=True)
        stencil = classify_stencil(p1, conflict)

        # Pass 2: sparse 4-tap RGSS replay exclusively on stencil == True
        rgss_acc = np.zeros_like(p1)
        for ox, oy in RGSS_OFFSETS:
            tap, _, _ = render_scene_pipeline(pyramid, meta, W, H, "cesaa_pass2", -ox, -oy, mask_override=mask_cache)
            rgss_acc += tap
        cesaa = np.where(stencil[..., None], 0.25 * rgss_acc, p1)

        tri_p = metrics.psnr(metrics.composite_over(tri, bg_w), ref_w)
        ewa_p = metrics.psnr(metrics.composite_over(ewa, bg_w), ref_w)
        ces_p = metrics.psnr(metrics.composite_over(cesaa, bg_w), ref_w)
        sp_pct = float(np.mean(stencil) * 100.0)
        print(f"{name:20s} | {sp_pct:6.2f}% | {tri_p:9.2f}dB | {ewa_p:9.2f}dB | {ces_p:8.2f}dB | {ces_p - tri_p:+8.2f}dB")

        # Save side-by-side PNG: [1x Trilinear | CESAA | 16-spp Ref | Stencil]
        to_u8 = lambda x: np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)
        st_rgb = np.repeat((stencil[..., None].astype(np.uint8) * 255), 3, axis=-1)
        strip = np.concatenate([
            to_u8(metrics.composite_over(tri, bg_w)),
            to_u8(metrics.composite_over(cesaa, bg_w)),
            to_u8(ref_w),
            st_rgb,
        ], axis=1)
        Image.fromarray(strip, mode="RGB").save(os.path.join(args.out_dir, f"{name}_demo.png"))

    print(f"Done in {time.time() - t_start:.2f}s. Saved visual strips to {args.out_dir}")


if __name__ == "__main__":
    main()
